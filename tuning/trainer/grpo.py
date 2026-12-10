"""GRPO with LoRA on a vision LLM, CXRMate-2's reward, TRL's GRPOTrainer.

Run as ``grpo.py /work`` on the job's GPUs: one process per GPU (launch.py; DDP, each
holds the frozen model), vLLM colocated on each.
/work holds:
- config.json: model (dir under /models), lora (peft.LoraConfig kwargs), grpo
  (GRPOConfig kwargs), reward_url, reward_weights {ratescore, cxrbert, bertscore, arn};
- train.jsonl: one row per study: study_id, prompt (chat messages, the image as
  {"type": "image"}), image (PNG path relative to /work, the pixels generate sends),
  reference (the report text scored);
and gets out/ (GRPOConfig.output_dir): LoRA checkpoints and trainer_state.json.

The reward scores the report after the last </think> as evaluate scores it (reports.py,
copied from labrag): headers removed, EMPTY if none. A completion cut by the length cap
scores as EMPTY (a runaway must cost reward, not just be masked). With thinking off the
whole completion is the report (the template puts the empty thinking block in the
prompt).
Rank 0 prints each weight sync's and rollout's time and the device memory in use after
it (vLLM awake); each log entry gets the trainer's peak reserved memory.
The four rewards come from the reward service, once per batch; the trainer z-scores
each per group and sums them with the weights, unscaled (trl.patch), as upstream.
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from launch import as_workers

as_workers(__file__)

WORK = Path(sys.argv[-1])
REWARDS = ("ratescore", "cxrbert", "bertscore", "arn")  # upstream's order

import torch  # noqa: E402
from datasets import Dataset, Image  # noqa: E402
from peft import LoraConfig  # noqa: E402
from reports import EMPTY_REPORT, format_joint  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForImageTextToText,
    AutoProcessor,
    TrainerCallback,
)
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

config = json.loads((WORK / "config.json").read_text())
THINK_END = "</think>"
THINKING = config["grpo"]["chat_template_kwargs"]["enable_thinking"]


def report_text(completion: list[dict]) -> str:
    """The text the reward scores: the report after the thinking, as evaluate scores."""
    content = completion[0]["content"]
    if not THINKING:
        report = content
    else:
        report = content.rsplit(THINK_END, 1)[1] if THINK_END in content else ""
    return format_joint(report)[0] or EMPTY_REPORT


class Rewards:
    """The reward service's four rewards, fetched once for a batch of completions."""

    def __init__(self, url: str, group_size: int):
        self.url, self.group_size = url, group_size
        self.key, self.scores = None, None

    def get(
        self, name: str, completions: list, completion_ids: list, reference: list[str]
    ) -> list[float]:
        # truncated as TRL counts it: the last token is neither an eos nor padding
        ends = {*trainer.eos_token_ids, trainer.processing_class.tokenizer.pad_token_id}
        predictions = [
            report_text(c) if ids and ids[-1] in ends else EMPTY_REPORT
            for c, ids in zip(completions, completion_ids)
        ]
        references = [" ".join(r.split()) for r in reference]
        key = (tuple(predictions), tuple(references))
        if key != self.key:
            body = json.dumps(
                {
                    "predictions": predictions,
                    "references": references,
                    "group_size": self.group_size,
                }
            ).encode()
            request = urllib.request.Request(
                f"{self.url}/score", body, {"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=3600) as r:
                self.scores = json.loads(r.read())
            self.key = key
        return self.scores[name]


rewards = Rewards(config["reward_url"], config["grpo"]["num_generations"])


def reward_func(name: str):
    def f(prompts, completions, completion_ids, reference, **kwargs):
        return rewards.get(name, completions, completion_ids, reference)

    f.__name__ = name  # TRL logs rewards/<name>/mean
    return f


rows = [json.loads(line) for line in open(WORK / "train.jsonl")]
for r in rows:
    r["image"] = str(WORK / r["image"])
dataset = Dataset.from_list(rows).cast_column("image", Image())

# Left padding, as TRL's own default processor: TRL left-pads the prompt ids, and the
# image-token mask comes from this processor, so other sides misplace the image.
processor = AutoProcessor.from_pretrained(
    config["model"], padding_side="left", truncation_side="left"
)
model = AutoModelForImageTextToText.from_pretrained(
    config["model"], dtype=torch.bfloat16, attn_implementation="sdpa"
)
args = GRPOConfig(
    output_dir=str(WORK / "out"),
    reward_weights=[config["reward_weights"][k] for k in REWARDS],
    **config["grpo"],
)


def used_gib() -> float:
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**30


def timed(obj, name: str) -> None:
    """Rank 0 prints the call's time and the device memory in use after it."""
    f = getattr(obj, name)

    def g(*args, **kwargs):
        t = time.perf_counter()
        out = f(*args, **kwargs)
        if os.environ.get("RANK", "0") == "0":
            s = time.perf_counter() - t
            print(f"grpo: {name} {s:.1f} s, device {used_gib():.1f} GiB", flush=True)
        return out

    setattr(obj, name, g)


class Memory(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs["memory/peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30


trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_func(k) for k in REWARDS],
    args=args,
    train_dataset=dataset,
    processing_class=processor,
    peft_config=LoraConfig(**config["lora"]),
    callbacks=[Memory()],
)
for name in ("sync_weights", "generate"):  # generate's own syncs go through the wrapper
    timed(trainer.vllm_generation, name)
trainer.train(resume_from_checkpoint=config.get("resume"))
trainer.save_model(str(WORK / "out" / "final"))
