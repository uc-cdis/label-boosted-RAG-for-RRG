"""tune stage: recipes and inputs (no GPU, no Docker)."""

import importlib.util
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

from labrag import serving
from labrag.stages import tune


@pytest.mark.parametrize("name", sorted(tune.load_config()))
def test_recipe_names_known_entries(name):
    recipe = tune.load_config()[name]
    assert "vision" in serving.load_config("models")[recipe["model"]]
    assert recipe["sampling"] in serving.load_config("sampling")
    assert sum(m in recipe for m in tune.METHODS) == 1
    assert (recipe["lora"] is None) == ("freeze" in recipe)
    if "sft" in recipe:
        assert recipe["sft"]["max_length"] is None
        assert recipe["sft"]["completion_only_loss"]
        return
    if "dpo" in recipe:
        assert recipe["dpo"]["max_length"] is None
        assert recipe["dpo"]["per_device_train_batch_size"] == 1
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
        tune.run("grpo-thinking-smoke", [a, a])
    b = "train-sample/rexgradient/findings+impression/labrag.x/joint-simple"
    with pytest.raises(SystemExit, match="one prompt artifact per dataset"):
        tune.run("grpo-thinking-smoke", [a, b])  # two experiments
    with pytest.raises(SystemExit, match="experiment of train targets"):
        tune.run(
            "grpo-thinking-smoke",
            ["val/mimic/findings+impression/labrag.x/joint-simple"],
        )


def test_dpo_takes_pairs_and_names_the_adapter_by_their_prompts(monkeypatch):
    a = "train-sample/mimic/findings+impression/labrag.x/joint-simple"
    with pytest.raises(SystemExit, match="DPO takes --pairs"):
        tune.run("medgemma2-26b-dpo-pilot", [a])
    with pytest.raises(SystemExit, match="DPO takes --pairs"):
        tune.run("grpo-thinking-smoke", pairs="pairs/x")
    manifest = {"config": {"prompts": [f"prompts/{a}"]}}
    monkeypatch.setattr(tune.artifacts, "read_manifest", lambda d: manifest)
    p = tune.plan(None, "medgemma2-26b-dpo-pilot", "pairs/train-sample/mimic/x")
    assert p["method"] == "dpo" and p["services"] == (tune.TRAINER,)
    assert p["rel"] == (
        "adapters/train-sample/mimic/findings+impression/labrag.x/joint-simple/"
        "medgemma-2-26b-a4b-vision.medgemma2-26b-dpo-pilot"
    )
    assert p["record"]["pairs"] == "pairs/train-sample/mimic/x"


def test_dpo_rows_carry_both_reports():
    rows = [
        {
            "study_id": "1",
            "messages": [],
            "image": "d/a.png",
            "chosen": {"report": "Findings: a. Impression: b."},
            "rejected": {"report": "Findings: c. Impression: d."},
        }
    ]
    (record,) = map(json.loads, tune.train_jsonl(rows, "dpo").splitlines())
    assert record["chosen"] == "Findings: a. Impression: b."
    assert record["rejected"] == "Findings: c. Impression: d."
    assert record["image"] == "images/0.png"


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
        tune.run("x", ["train/mimic/findings+impression/labrag.x/joint-simple"])


@pytest.mark.parametrize(
    "recipe, kwargs",
    [
        ("grpo-no-thinking-pilot", {"presence_penalty": 0.0}),
        ("medgemma2-26b-grpo-smoke", {}),  # its card sampler sets no vLLM-only params
    ],
)
def test_grpo_rollouts_use_the_recipes_sampler(tmp_path, monkeypatch, recipe, kwargs):
    monkeypatch.setattr(tune, "write_inputs", lambda *a: None)
    r = tune.load_config()[recipe]
    sampling = serving.load_config("sampling")[r["sampling"]]
    plan = {
        "recipe": r,
        "method": "grpo",
        "sampling": sampling,
        "model_cfg": {"vision": {"short_edge": 1}},
    }
    tune.prepare(plan, [], tune.paths.MODELS_ROOT / "org" / "m", tmp_path, 1)
    grpo = json.loads((tmp_path / "config.json").read_text())["grpo"]
    assert grpo["generation_kwargs"] == kwargs
    for k, v in sampling["params"].items():
        if k not in ("max_tokens", *kwargs):
            assert grpo[k] == v
    assert grpo["chat_template_kwargs"] == sampling["chat_template_kwargs"]


def test_a_multi_node_job_needs_one_rails_pair():
    assert tune.rail_nic(["0", "1"]) == "rocep80s0"
    assert tune.rail_nic(["3", "2"]) == "rocep203s0"
    with pytest.raises(SystemExit, match="aren't on one rail"):
        tune.rail_nic(["1", "2"])


def test_trainer_nodes_is_the_trainer_on_the_hosts_network():
    services = yaml.safe_load(tune.COMPOSE_FILE.read_text())["services"]
    trainer, nodes = services[tune.TRAINER], services[tune.TRAINER_NODES]
    for key in ("image", "gpus", "volumes", "environment", "ipc", "init"):
        assert nodes[key] == trainer[key]
    assert nodes["network_mode"] == "host"
    assert "networks" not in nodes and "depends_on" not in nodes


def test_launch_spans_the_nodes_of_nodes_json(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "launch", tune.COMPOSE_FILE.parent / "trainer" / "launch.py"
    )
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    cmds = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        launch.subprocess,
        "run",
        lambda cmd: cmds.append(cmd) or SimpleNamespace(returncode=0),
    )
    for nodes in (None, {"count": 2, "rank": 1, "main": "10.0.0.1", "port": 31000}):
        if nodes:
            (tmp_path / "nodes.json").write_text(json.dumps(nodes))
        monkeypatch.setattr(sys, "argv", ["sft.py", str(tmp_path)])
        with pytest.raises(SystemExit):
            launch.as_workers("sft.py")
    single, multi = (" ".join(c) for c in cmds)
    assert "--num_processes 2 --num_machines 1 " in single
    assert (
        "--num_processes 4 --num_machines 2 --machine_rank 1 "
        "--main_process_ip 10.0.0.1 --main_process_port 31000 "
    ) in multi


def test_train_images_are_hard_links_to_the_nodes_cache(tmp_path, monkeypatch):
    from PIL import Image

    from labrag import paths
    from labrag.stages.generate import image_png

    cxr = tmp_path / "cxr"
    (cxr / "d").mkdir(parents=True)
    Image.new("L", (40, 20), 7).save(cxr / "d" / "a.png")
    Image.linear_gradient("L").save(cxr / "d" / "b.png")
    monkeypatch.setattr(paths, "CXR_ROOT", cxr)
    monkeypatch.setattr(tune, "IMAGE_CACHE", tmp_path / "cache")
    rows = [
        {"study_id": s, "messages": [], "image": f"d/{s}.png", "target": "t"}
        for s in ("a", "b", "a")
    ]
    for run in ("w1", "w2"):
        (tmp_path / run).mkdir()
        tune.write_inputs(tmp_path / run, rows, 16, 2, "sft")
        if run == "w1":  # the second run reads the cache only
            monkeypatch.setattr(tune, "image_png", None)
    for i, r in enumerate(rows):
        cached = tune.cached_png(r["image"], 16)
        assert cached.read_bytes() == image_png(cxr / r["image"], 16)
        for run in ("w1", "w2"):
            assert (tmp_path / run / "images" / f"{i}.png").samefile(cached)
    assert len(list((tmp_path / "cache").rglob("*.png"))) == 2
