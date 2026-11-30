"""SFT with LoRA on a vision LLM: the study's own report as the completion, TRL's
SFTTrainer (the first stage of CXRMate-2's recipe; GRPO, grpo.py, follows).

Run as ``sft.py /work`` on the job's GPUs: one process per GPU (launch.py; DDP).
/work holds:
- config.json: model (dir under /models), lora (peft.LoraConfig kwargs), sft
  (SFTConfig kwargs), chat_template_kwargs (the sampler's: the thinking switch);
- train.jsonl: one row per study: study_id, prompt (chat messages, the image as
  {"type": "image"}), image (PNG path relative to /work, the pixels generate sends),
  completion (the target report, written as the prompt's examples show reports);
and gets out/ (SFTConfig.output_dir): LoRA checkpoints and trainer_state.json.

The loss covers the completion only: with thinking off the template ends the prompt
with the empty thinking block, so the completion is the report and the turn's end.
"""

import json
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

config = json.loads((WORK / "config.json").read_text())

rows = []
for line in open(WORK / "train.jsonl"):
    r = json.loads(line)
    rows.append(
        {
            "prompt": r["prompt"],
            "completion": [{"role": "assistant", "content": r["completion"]}],
            "image": str(WORK / r["image"]),
            "chat_template_kwargs": config["chat_template_kwargs"],
        }
    )
dataset = Dataset.from_list(rows).cast_column("image", Image())

processor = AutoProcessor.from_pretrained(config["model"])
model = AutoModelForImageTextToText.from_pretrained(
    config["model"], dtype=torch.bfloat16, attn_implementation="sdpa"
)
args = SFTConfig(
    output_dir=str(WORK / "out"),
    # the collator reads each row's chat_template_kwargs, which TRL drops otherwise
    remove_unused_columns=False,
    **config["sft"],
)
if args.max_length is not None:
    sys.exit("sft.py: max_length must be null (TRL's 1024 cuts prompts, then reports)")
trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=processor,
    peft_config=LoraConfig(**config["lora"]),
)
trainer.train()
trainer.save_model(str(WORK / "out" / "final"))
