"""DPO with LoRA on a vision LLM: TRL's DPOTrainer on preference pairs (labrag's pairs
stage: the generator's own reports, chosen and rejected by their labels).

Run as ``dpo.py /work`` on the job's GPUs: one process per GPU (launch.py; DDP).
/work holds:
- config.json: model (dir under /models), lora (peft.LoraConfig kwargs), dpo
  (DPOConfig kwargs), chat_template_kwargs (the sampler's: the thinking switch);
- train.jsonl: one row per pair: study_id, prompt (chat messages, the image as
  {"type": "image"}), image (PNG path relative to /work, the pixels generate sends),
  chosen and rejected (reports as the generator wrote them);
and gets out/ (DPOConfig.output_dir): LoRA checkpoints and trainer_state.json.

Each row goes to TRL as text, the prompt as generate serves it and each report as the
rest of its turn (chat.as_text), so both are scored under the prompt DPO trains on. The
reference is the frozen model: the adapter off (TRL's default with PEFT). A pair's
chosen and rejected reports share one forward pass (TRL's collator).
"""

import json
import sys
from pathlib import Path

from launch import as_workers

as_workers(__file__)

WORK = Path(sys.argv[-1])

import torch  # noqa: E402
from chat import as_text  # noqa: E402
from datasets import Dataset, Image  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402

config = json.loads((WORK / "config.json").read_text())
processor = AutoProcessor.from_pretrained(config["model"])
kwargs = config["chat_template_kwargs"]

rows = []
for line in open(WORK / "train.jsonl"):
    r = json.loads(line)
    prompt, chosen = as_text(processor, r["prompt"], r["chosen"], kwargs)
    again, rejected = as_text(processor, r["prompt"], r["rejected"], kwargs)
    assert again == prompt
    rows.append(
        {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "image": str(WORK / r["image"]),
        }
    )
dataset = Dataset.from_list(rows).cast_column("image", Image())

model = AutoModelForImageTextToText.from_pretrained(
    config["model"], dtype=torch.bfloat16, attn_implementation="sdpa"
)
args = DPOConfig(output_dir=str(WORK / "out"), **config["dpo"])
if args.max_length is not None:
    sys.exit("dpo.py: max_length must be null (TRL's 1024 cuts the prompt's image)")
trainer = DPOTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=processor,
    peft_config=LoraConfig(**config["lora"]),
)
trainer.train()
trainer.save_model(str(WORK / "out" / "final"))
