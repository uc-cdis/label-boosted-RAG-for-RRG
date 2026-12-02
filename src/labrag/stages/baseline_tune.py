"""Stage ``baseline-tune``: continue a report generator's training with prompt context.

A published report generator's own training, continued from its released weights with
prompt artifacts' context (configs/baseline-tuning.yaml).

Writes ``adapters/train/<datasets>/<section>/<condition>/<prompt>/<model>.<config>/``
(datasets joined by ``-``, the prompt artifacts' path otherwise, as tune's):
checkpoints/<step>/model.safetensors (the full weights at every checkpoint upstream
saved, step = optimizer steps; ``labrag baseline --checkpoint`` generates from one) and
upstream's logs (its CSV tracker's files).

``--prompts``: one train prompt artifact per dataset (build-prompts --experiment
train), the same section, condition and prompt version. Their train targets, pooled,
are the studies (the recipe's ``studies``: n drawn with the seed from the pooled
(dataset, study id) list, so prompt artifacts with the same targets give the same
studies); each study's context is write_context's: a labrag prompt's labels and
retrieved reports as the model's two labrag sections (labrag.patch), none for a
no-context prompt (the control arm, same studies, same recipe).

CXRMate-2: upstream's SFT stages (stages_cxrmate2.py, patched) in its image
(baselines/compose.yaml ``cxrmate-2-train``) on every GPU of the job, one DDP process
each, from the released weights, config/sft_public.yaml with the recipe's ``upstream``
settings; each dataset's train split prepared by upstream's script first (CPU, node-
local disk). Work happens on node-local disk; the artifact is published once at the
end. No resume across jobs.
"""

import gzip
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import yaml

from labrag import artifacts, paths, serving, weights
from labrag.stages import baseline

CONFIG_YAML = paths.CONFIGS_DIR / "baseline-tuning.yaml"
LOADER_WORKERS = 8  # upstream's DataLoader workers per process (data wait ~0 at 8)


def load_config() -> dict:
    return yaml.safe_load(CONFIG_YAML.read_text())


def run(model: str, prompts: list[str], config: str, overwrite: bool = False) -> Path:
    recipe = load_config()[config]
    if recipe["model"] != model:
        raise SystemExit(
            f"baseline-tune: {config} tunes {recipe['model']}, not {model}"
        )
    spec = baseline.MODELS[model]
    rels = [p.strip("/").removeprefix("prompts/") for p in prompts]
    parts = [r.split("/") for r in rels]
    if any(len(p) != 5 or p[0] != "train" for p in parts):
        raise SystemExit(
            "baseline-tune: --prompts are prompts/train/<dataset>/<section>/..."
        )
    datasets = [p[1] for p in parts]
    if len({tuple(p[2:]) for p in parts}) != 1 or len(set(datasets)) != len(parts):
        raise SystemExit(
            "baseline-tune: one prompt artifact per dataset, the same otherwise"
        )
    if missing := set(datasets) - set(spec["train_datasets"]):
        raise SystemExit(f"baseline-tune: {model} has no train pipeline for {missing}")
    section, condition, prompt = parts[0][2:]
    if section != baseline.JOINT:
        raise SystemExit(f"baseline-tune: {model} writes {baseline.JOINT}")
    rel = (
        f"adapters/train/{'-'.join(sorted(datasets))}/{section}/{condition}/{prompt}/"
        f"{model}.{config}"
    )
    config_record = {
        "stage": "baseline-tune",
        "prompts": [f"prompts/{r}" for r in sorted(rels)],
        "recipe": {"name": config, **recipe},
        "model": {"name": model},
        "image": baseline.image_source(spec),
    }
    if artifacts.is_built(rel, config_record, overwrite):
        return paths.SHARED_ROOT / rel

    # Check every input before taking the GPUs.
    inputs = {"prompts": {}, "weights": {}}
    pooled = []
    for r in sorted(rels):
        prompt_dir = paths.SHARED_ROOT / "prompts" / r
        inputs["prompts"][r] = artifacts.artifact_record(prompt_dir)
        with gzip.open(prompt_dir / "prompts.jsonl.gz", "rt") as f:
            ids = [
                x["study_id"] for line in f if (x := json.loads(line))["set"] == "train"
            ]
        pooled += [(r.split("/")[1], i) for i in ids]
    studies = draw(pooled, recipe["studies"]["n"], recipe["studies"]["seed"])
    for name in (spec["weights"], *spec["sft_weights"]):
        inputs["weights"][name] = weights.resolve(name)[1]
    devices = serving.gpu_devices()

    def build(out: Path) -> dict:
        image = baseline.build_image(spec)
        serving.raise_on_sigterm()
        ncpu = int(
            os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0))
        )
        paths.RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=paths.RUN_ROOT, prefix="labrag-baseline-tune-"
        ) as work:
            work = Path(work)
            upstream = dict(recipe["upstream"])
            upstream.update(
                train_datasets=[], labrag_context={}, num_workers=LOADER_WORKERS
            )
            n_studies = {}
            try:
                for r in sorted(rels):
                    dataset = r.split("/")[1]
                    baseline.run_service(
                        spec["prepare"], image, work, ncpu,
                        "prepare", dataset, str(work / "db"), "train",
                    )  # fmt: skip
                    context = work / f"context-{dataset}.jsonl"
                    n_studies[dataset] = baseline.write_context(
                        paths.SHARED_ROOT / "prompts" / r,
                        model,
                        dataset,
                        context,
                        studies.get(dataset, set()),
                    )
                    name = spec["train_datasets"][dataset]
                    upstream["train_datasets"].append(name)
                    upstream["labrag_context"][name] = str(context)
                (work / "config.json").write_text(
                    json.dumps({"upstream": upstream}, indent=2)
                )
                baseline.run_service(
                    spec["train"],
                    image,
                    work,
                    max(1, ncpu // (2 * len(devices))),
                    "train",
                    str(work),
                    device=",".join(devices),
                )
            finally:
                baseline.compose(
                    "down", "--timeout", "30", tag=image["tag"], check=False
                )
            steps = publish_checkpoints(work / "exp", out)
        return {
            "n_studies": n_studies,
            "devices": devices,
            "gpus": serving.gpu_names(devices),
            "checkpoints": steps,
            "image": image,
        }

    return artifacts.publish(rel, config_record, inputs, build, overwrite)


def draw(pooled: list[tuple[str, str]], n: int, seed: int) -> dict[str, set[str]]:
    """n of the pooled (dataset, study id) pairs, drawn with the seed from their sorted
    list; the drawn ids per dataset."""
    if n > len(pooled):
        raise SystemExit(
            f"baseline-tune: {n} studies asked, {len(pooled)} train targets"
        )
    drawn = random.Random(seed).sample(sorted(pooled), n)
    out: dict[str, set[str]] = {}
    for dataset, study in drawn:
        out.setdefault(dataset, set()).add(study)
    return out


def publish_checkpoints(exp: Path, out: Path) -> list[int]:
    """Each checkpoint upstream saved (<trial>/{partial,completed}_epoch_<e>_step_<i>,
    i = the process's last step, from 0) as checkpoints/<i + 1>/model.safetensors, and
    the trial's logs (metrics.csv)."""
    trials = list(exp.glob("*/*/trial_*"))
    if len(trials) != 1:
        raise SystemExit(f"baseline-tune: {len(trials)} trial dirs under {exp}")
    saved = {}  # an epoch's last step saved twice: its completed checkpoint
    for kind in ("partial", "completed"):
        for d in trials[0].glob(f"{kind}_epoch_*_step_*"):
            saved[int(d.name.rsplit("_", 1)[1]) + 1] = d
    if not saved:
        raise SystemExit("baseline-tune: upstream saved no checkpoint")
    for step, d in sorted(saved.items()):
        dest = out / "checkpoints" / str(step)
        dest.mkdir(parents=True)
        shutil.copyfile(
            d / "resumable" / baseline.CHECKPOINT_FILE, dest / baseline.CHECKPOINT_FILE
        )
    for log in trials[0].glob("*.csv"):
        shutil.copyfile(log, out / log.name)
    return sorted(saved)
