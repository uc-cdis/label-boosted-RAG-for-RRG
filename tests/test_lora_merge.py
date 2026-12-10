import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from labrag import lora_merge

P = "base_model.model."
CONFIG = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}


def _model(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    g = torch.Generator().manual_seed(0)
    w = {
        "model.language_model.layers.0.q_proj.weight": torch.randn(4, 3, generator=g),
        "model.vision_tower.encoder.layers.0.q_proj.linear.weight": torch.randn(
            5, 3, generator=g
        ),
        "model.language_model.embed_tokens.weight": torch.randn(7, 3, generator=g),
    }
    w = {k: v.to(torch.bfloat16) for k, v in w.items()}
    names = list(w)
    save_file(
        {k: w[k] for k in names[:1]},
        d / "model-00001-of-00002.safetensors",
        metadata={"format": "pt"},
    )
    save_file(
        {k: w[k] for k in names[1:]},
        d / "model-00002-of-00002.safetensors",
        metadata={"format": "pt"},
    )
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text("{}")
    return d, w


def _adapter(tmp_path, weights, config=CONFIG, drop=None):
    d = tmp_path / "adapter"
    d.mkdir()
    g = torch.Generator().manual_seed(1)
    t = {}
    for name in weights:
        out, inp = (4, 3) if "language_model" in name else (5, 3)
        stem = P + name.removesuffix(".weight")
        t[f"{stem}.lora_A.weight"] = torch.randn(2, inp, generator=g)
        t[f"{stem}.lora_B.weight"] = torch.randn(out, 2, generator=g)
    t.pop(drop, None)
    save_file(t, d / "adapter_model.safetensors")
    (d / "adapter_config.json").write_text(json.dumps(config))
    return d, t


ADAPTED = [
    "model.language_model.layers.0.q_proj.weight",
    "model.vision_tower.encoder.layers.0.q_proj.linear.weight",
]


def test_merge_adds_scaled_lora_and_copies_the_rest(tmp_path):
    model, w = _model(tmp_path)
    adapter, t = _adapter(tmp_path, ADAPTED)
    dest = lora_merge.merge(model, adapter, tmp_path / "out")
    assert sorted(f.name for f in dest.iterdir()) == sorted(
        f.name for f in model.iterdir()
    )
    merged = {}
    for shard in dest.glob("*.safetensors"):
        with safe_open(shard, "pt") as f:
            assert f.metadata() == {"format": "pt"}
            merged |= {k: f.get_tensor(k) for k in f.keys()}
    assert merged.keys() == w.keys()
    for name in ADAPTED:
        stem = P + name.removesuffix(".weight")
        delta = 2.0 * t[f"{stem}.lora_B.weight"] @ t[f"{stem}.lora_A.weight"]
        expected = (w[name].float() + delta).to(torch.bfloat16)
        assert merged[name].dtype == torch.bfloat16
        assert torch.equal(merged[name], expected)
    name = "model.language_model.embed_tokens.weight"
    assert torch.equal(merged[name], w[name])


def test_adapts_image_side(tmp_path):
    _model(tmp_path)
    lm, _ = _adapter(tmp_path, ADAPTED[:1])
    assert not lora_merge.adapts_image_side(lm)
    (tmp_path / "x").mkdir()
    both, _ = _adapter(tmp_path / "x", ADAPTED)
    assert lora_merge.adapts_image_side(both)


@pytest.mark.parametrize(
    "config, names, drop, match",
    [
        ({**CONFIG, "use_dora": True}, ADAPTED, None, "not a plain LoRA"),
        ({**CONFIG, "modules_to_save": ["lm_head"]}, ADAPTED, None, "not a plain LoRA"),
        (
            CONFIG,
            ADAPTED,
            P + ADAPTED[0].removesuffix(".weight") + ".lora_B.weight",
            "A or B missing",
        ),
        (CONFIG, ["model.language_model.layers.9.q_proj.weight"], None, "lacks"),
    ],
)
def test_merge_refuses(tmp_path, config, names, drop, match):
    model, _ = _model(tmp_path)
    adapter, _ = _adapter(tmp_path, names, config, drop)
    with pytest.raises(SystemExit, match=match):
        lora_merge.merge(model, adapter, tmp_path / "out")
    assert not (tmp_path / "out").exists()
