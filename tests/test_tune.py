"""tune stage: recipes and inputs (no GPU, no Docker)."""

import json

import pandas as pd
import pytest
import torch
from safetensors.torch import load_file, save_file

from labrag import serving
from labrag.stages import tune


@pytest.mark.parametrize("name", sorted(tune.load_config()))
def test_recipe_names_known_entries(name):
    recipe = tune.load_config()[name]
    assert "vision" in serving.load_config("models")[recipe["model"]]
    assert recipe["sampling"] in serving.load_config("sampling")
    assert ("sft" in recipe) != ("grpo" in recipe)
    assert (recipe["lora"] is None) == ("freeze" in recipe)
    if "sft" in recipe:
        assert recipe["sft"]["max_length"] is None
        assert recipe["sft"]["completion_only_loss"]
        return
    assert set(recipe["reward_weights"]) == {"ratescore", "cxrbert", "bertscore", "arn"}
    grpo = recipe["grpo"]
    assert grpo["max_completion_length"] < grpo["vllm_max_model_length"]


class FakeAdapter:
    @staticmethod
    def load_studies(cxr_root):
        return pd.DataFrame(
            {
                "study_id": ["1", "2"],
                "findings": ["  Heart\n normal. ", "Lungs clear."],
                "impression": ["No acute\nprocess.", "Normal."],
            }
        )


def test_sft_target_is_the_report_as_examples_show_it(monkeypatch):
    monkeypatch.setitem(tune.DATASETS, "fake", FakeAdapter)
    rows = [
        {"study_id": "2", "reference": "Lungs clear. Normal."},
        {"study_id": "1", "reference": "Heart\n normal. No acute\nprocess."},
    ]
    tune.add_targets(rows, "fake", "findings+impression")
    assert [r["target"] for r in rows] == [
        "Findings: Lungs clear. Impression: Normal.",
        "Findings: Heart normal. Impression: No acute process.",
    ]
    rows = [{"study_id": "1", "reference": "Lungs clear. Normal."}]
    with pytest.raises(SystemExit, match="report != reference"):
        tune.add_targets(rows, "fake", "findings+impression")


def test_prompts_must_be_one_train_artifact_per_dataset():
    a = "train/mimic/findings+impression/labrag.x/joint-simple"
    with pytest.raises(SystemExit, match="one prompt artifact per dataset"):
        tune.run([a, a], "grpo-thinking-smoke")
    with pytest.raises(SystemExit, match="prompts/train"):
        tune.run(
            ["val/mimic/findings+impression/labrag.x/joint-simple"],
            "grpo-thinking-smoke",
        )


def test_full_checkpoints_publish_bf16_weights_with_the_models_own_files(tmp_path):
    trained, model_dir, out = tmp_path / "out", tmp_path / "model", tmp_path / "pub"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"dtype": "bfloat16"}')
    (model_dir / "tokenizer.json").write_text("{}")
    for step in (4, 8):
        d = trained / f"checkpoint-{step}"
        d.mkdir(parents=True)
        # the trainer's fp32 shards, plus files tune must not publish
        save_file(
            {"a": torch.full((2,), step + 0.1)}, d / "model-00001-of-00002.safetensors"
        )
        save_file({"b": torch.arange(3)}, d / "model-00002-of-00002.safetensors")
        (d / "config.json").write_text('{"dtype": "float32"}')
    (trained / "checkpoint-8" / "trainer_state.json").write_text(
        json.dumps({"log_history": [{"loss": 1.0}], "global_step": 8})
    )
    extra = tune.publish_outputs(
        trained, out, {}, 32, ["0"], model_dir, ["config.json", "tokenizer.json"]
    )
    assert extra["checkpoints"] == [4, 8]
    for step in (4, 8):
        dest = out / "checkpoints" / str(step)
        assert sorted(p.name for p in dest.iterdir()) == [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
        ]
        assert (dest / "config.json").read_text() == '{"dtype": "bfloat16"}'
        assert (dest / "model.safetensors").stat().st_mode & 0o044  # group/other read
        w = load_file(dest / "model.safetensors")
        assert w["a"].dtype == torch.bfloat16
        assert torch.equal(w["a"], torch.full((2,), step + 0.1).to(torch.bfloat16))
        assert w["b"].dtype == torch.int64


def test_base_files_are_the_models_files_but_its_weights():
    files = tune.base_files("medgemma-1.5-4b")
    assert "config.json" in files and "tokenizer.json" in files
    assert not [f for f in files if "safetensors" in f]


def test_full_fine_tuning_is_sft_with_a_freeze_regex(monkeypatch):
    recipe = {**tune.load_config()["grpo-thinking-smoke"], "lora": None}
    monkeypatch.setattr(tune, "load_config", lambda: {"x": recipe})
    with pytest.raises(SystemExit, match="full fine-tuning"):
        tune.run(["train/mimic/findings+impression/labrag.x/joint-simple"], "x")
