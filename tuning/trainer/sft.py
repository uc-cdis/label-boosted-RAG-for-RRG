"""SFT on a vision LLM, LoRA or full: the study's own report as the completion, TRL's
SFTTrainer (the first stage of CXRMate-2's recipe; GRPO, grpo.py, follows).

Run as ``sft.py /work`` on the job's GPUs: one process per GPU (launch.py; DDP).
/work holds:
- config.json: model (dir under /models), lora (peft.LoraConfig kwargs; null = full
  fine-tuning in fp32 under bf16 autocast, the parameters matching freeze, a regex,
  kept frozen), sft (SFTConfig kwargs), chat_template_kwargs (the sampler's: the
  thinking switch);
- train.jsonl: one row per study: study_id, prompt (chat messages, the image as
  {"type": "image"}), image (PNG path relative to /work, the pixels generate sends),
  completion (the target report, written as the prompt's examples show reports);
and gets out/ (SFTConfig.output_dir): checkpoints (LoRA adapters or full weights) and
trainer_state.json.

The loss covers the completion only. Each row goes to TRL as text: the prompt exactly as
generate's vLLM renders it (the generation prompt, which with thinking off ends with the
empty thinking block), the completion as the rest of the template's rendering of the
whole turn (the report and the turn's end).
"""

import json
import re
import sys
from pathlib import Path

from launch import as_workers

as_workers(__file__)

WORK = Path(sys.argv[-1])

import torch  # noqa: E402
from datasets import Dataset, Image  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from trl.data_utils import apply_chat_template  # noqa: E402

config = json.loads((WORK / "config.json").read_text())
processor = AutoProcessor.from_pretrained(config["model"])


def as_text(prompt: list[dict], report: str) -> tuple[str, str]:
    """The served prompt and the completion after it. TRL's own split (the common
    prefix of the generation prompt and the whole turn) loses Gemma 4's empty thought
    block, which its template drops from a rendered reply."""
    kwargs = config["chat_template_kwargs"]
    served = processor.apply_chat_template(
        prompt, add_generation_prompt=True, tokenize=False, **kwargs
    )
    turn = apply_chat_template(
        {
            "prompt": prompt,
            "completion": [{"role": "assistant", "content": report}],
            "chat_template_kwargs": kwargs,
        },
        processor,
    )
    if not served.startswith(turn["prompt"]):
        sys.exit("sft.py: the generation prompt doesn't extend the turn's prompt")
    return served, turn["completion"]


rows = []
for line in open(WORK / "train.jsonl"):
    r = json.loads(line)
    prompt, completion = as_text(r["prompt"], r["completion"])
    rows.append(
        {"prompt": prompt, "completion": completion, "image": str(WORK / r["image"])}
    )
dataset = Dataset.from_list(rows).cast_column("image", Image())

lora = config["lora"]
model = AutoModelForImageTextToText.from_pretrained(
    config["model"],
    # full fine-tuning keeps fp32 weights: bf16 ones lose updates at small lr
    dtype=torch.bfloat16 if lora else torch.float32,
    attn_implementation="sdpa",
)
if lora is None:
    frozen = [
        p for n, p in model.named_parameters() if re.fullmatch(config["freeze"], n)
    ]
    if not frozen:
        sys.exit(f"sft.py: freeze {config['freeze']!r} matches no parameter")
    for p in frozen:
        p.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"full fine-tuning: {n_train:,} trainable parameters", flush=True)
args = SFTConfig(
    output_dir=str(WORK / "out"),
    **config["sft"],
)
if args.max_length is not None:
    sys.exit("sft.py: max_length must be null (TRL's 1024 cuts prompts, then reports)")
trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=processor,
    peft_config=LoraConfig(**lora) if lora else None,
)
trainer.train()
if lora:  # tune publishes the checkpoints; full weights are too big to copy unused
    trainer.save_model(str(WORK / "out" / "final"))
