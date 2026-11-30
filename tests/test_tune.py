"""tune stage: recipes and inputs (no GPU, no Docker)."""

import pandas as pd
import pytest

from labrag import serving
from labrag.stages import tune


@pytest.mark.parametrize("name", sorted(tune.load_config()))
def test_recipe_names_known_entries(name):
    recipe = tune.load_config()[name]
    assert "vision" in serving.load_config("models")[recipe["model"]]
    assert recipe["sampling"] in serving.load_config("sampling")
    assert ("sft" in recipe) != ("grpo" in recipe)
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
