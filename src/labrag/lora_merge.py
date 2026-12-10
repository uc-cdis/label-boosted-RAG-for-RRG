"""Merge a PEFT LoRA adapter into a copy of its base model's weights.

For adapters vLLM can't serve as LoRA: vLLM 0.32's tower/connector LoRA sizes its
buffers for one image while the encoder batches several (assert in lora_shrink at
startup; vllm-project/vllm#61608, unfixed through v0.35.0). Each adapted weight becomes
W + (lora_alpha / r) * B @ A, summed in fp32 and cast back to W's dtype; every other
tensor and every non-weight file of the model is copied unchanged, in the base's shard
layout (its index stays valid).
"""

import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")
# Plain LoRA only: anything else changes what W + scale * B @ A means.
PLAIN = {
    "peft_type": "LORA",
    "use_dora": False,
    "use_rslora": False,
    "fan_in_fan_out": False,
    "bias": "none",
    "lora_bias": False,
}
UNSET = (
    "rank_pattern",
    "alpha_pattern",
    "modules_to_save",
    "target_parameters",
    "trainable_token_indices",
    "layer_replication",
)


def adapter_keys(adapter: Path) -> list[str]:
    with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
        return list(f.keys())


def adapts_image_side(adapter: Path) -> bool:
    """Any LoRA weight outside the language model (vision tower or connector)."""
    return any(".language_model." not in k for k in adapter_keys(adapter))


def _deltas(adapter: Path) -> tuple[dict[str, tuple[str, str]], float]:
    """Base weight name -> (A key, B key), and the LoRA scale."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    bad = {k: config.get(k) for k, v in PLAIN.items() if config.get(k, v) != v}
    bad |= {k: config[k] for k in UNSET if config.get(k)}
    if bad:
        raise SystemExit(f"{adapter}: not a plain LoRA adapter, can't merge: {bad}")
    pairs: dict[str, dict[str, str]] = {}
    for key in adapter_keys(adapter):
        m = KEY.fullmatch(key)
        if m is None:
            raise SystemExit(f"{adapter}: unexpected tensor {key}")
        pairs.setdefault(f"{m[1]}.weight", {})[m[2]] = key
    if missing := [w for w, p in pairs.items() if set(p) != {"A", "B"}]:
        raise SystemExit(f"{adapter}: LoRA A or B missing for {missing[:3]}")
    scale = config["lora_alpha"] / config["r"]
    return {w: (p["A"], p["B"]) for w, p in pairs.items()}, scale


def merge(model_dir: Path, adapter: Path, dest: Path) -> Path:
    """Write the merged model to ``dest`` (created); returns ``dest``."""
    deltas, scale = _deltas(adapter)
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"{model_dir}: no .safetensors weights")
    dest.mkdir(parents=True)
    for f in model_dir.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, dest / f.name)
    done = set()
    with safe_open(adapter / "adapter_model.safetensors", "pt") as lora:
        for shard in shards:
            with safe_open(shard, "pt") as f:
                metadata = f.metadata()
                tensors = {k: f.get_tensor(k) for k in f.keys()}
            for name in deltas.keys() & tensors.keys():
                a_key, b_key = deltas[name]
                w, a, b = tensors[name], lora.get_tensor(a_key), lora.get_tensor(b_key)
                if w.shape != (b.shape[0], a.shape[1]):
                    raise SystemExit(f"{name}: {tuple(w.shape)} vs LoRA B@A shape")
                delta = scale * (b.float() @ a.float())
                tensors[name] = (w.float() + delta).to(w.dtype)
                done.add(name)
            save_file(tensors, dest / shard.name, metadata=metadata)
            del tensors
    if missing := sorted(deltas.keys() - done):
        shutil.rmtree(dest)
        raise SystemExit(f"{adapter}: adapts weights the model lacks: {missing[:3]}")
    return dest
