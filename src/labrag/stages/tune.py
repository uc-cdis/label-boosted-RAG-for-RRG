"""Stage ``tune``: a LoRA adapter for a generator, by SFT on the reports or GRPO with
CXRMate-2's reward (the recipe's ``sft`` or ``grpo`` settings); or, for SFT with
``lora: null``, its full weights (the parameters matching the recipe's ``freeze``
regex kept frozen).

Writes ``adapters/train/<datasets>/<section>/<condition>/<prompt>/<model>.<config>/``
(datasets joined by ``-``, the prompt artifacts' path otherwise, as generations' depth):
checkpoints/<step>/ (every saved step, for choosing one on val:
adapter_model.safetensors + adapter_config.json, or for full fine-tuning the model's
own files with the trained weights as one bf16 model.safetensors), log_history.jsonl
(TRL's per-step log: rewards, KL, clip ratios, lengths).

``--prompts``: one train prompt artifact per dataset (build-prompts --experiment
train), the same section, condition and prompt version; their train targets are the
studies (``configs/tuning.yaml``'s ``studies``: all, or n drawn with the seed), each
with its prompt, its reference and its image prepared as generate sends it (the model
entry's short_edge, PNG bytes of generate.image_png). SFT's target is the study's own
report as the prompts' examples show reports (prompts.joint_example, clean_report),
from the dataset's adapter.

The trainer and the reward service are tuning/compose.yaml's services, built from this
checkout and tagged with the commit: TRL's GRPOTrainer on every GPU of the job (DDP,
vLLM colocated), CXRMate-2's rewards next to it; SFT runs TRL's SFTTrainer from the
trainer's image alone. Work happens on node-local disk; the artifact is published once
at the end. No resume across jobs.
"""

import concurrent.futures
import fcntl
import gzip
import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from labrag import artifacts, paths, serving, weights
from labrag.data import DATASETS, JOINT, add_joint
from labrag.prompts import clean_report, joint_example
from labrag.stages.generate import image_png

COMPOSE_FILE = paths.REPO_ROOT / "tuning" / "compose.yaml"
TRAINER = "trainer"  # runs /opt/labrag/<method>.py
SERVICES = {"grpo": (TRAINER, "grpo-reward"), "sft": (TRAINER,)}
REWARD_PORT = 8000  # compose.yaml's grpo-reward command
# what the reward service loads: upstream's models by hub id (server.py) + the ARN
# tokenizer
REWARD_WEIGHTS = (
    "grpo-reward.roberta-large",
    "grpo-reward.cxr-bert",
    "ratescore.rate-ner-deberta",
    "ratescore.biolord-2023-c",
    "grpo-reward.cxrmate-2-tokenizer",
)


def load_config() -> dict:
    return yaml.safe_load((paths.CONFIGS_DIR / "tuning.yaml").read_text())


def run(prompts: list[str], config: str, overwrite: bool = False) -> Path:
    recipe = load_config()[config]
    method = "sft" if "sft" in recipe else "grpo"
    services = SERVICES[method]
    model_cfg = serving.load_config("models")[recipe["model"]]
    sampling = serving.load_config("sampling")[recipe["sampling"]]
    rels = [p.strip("/").removeprefix("prompts/") for p in prompts]
    parts = [r.split("/") for r in rels]
    if any(len(p) != 5 or p[0] != "train" for p in parts):
        raise SystemExit("tune: --prompts are prompts/train/<dataset>/<section>/...")
    datasets = [p[1] for p in parts]
    if len({tuple(p[2:]) for p in parts}) != 1 or len(set(datasets)) != len(parts):
        raise SystemExit("tune: one prompt artifact per dataset, the same otherwise")
    if "vision" not in model_cfg:
        raise SystemExit(
            f"tune: {recipe['model']} has no vision (the prompts show images)"
        )
    if recipe["lora"] is None and (method != "sft" or not recipe.get("freeze")):
        raise SystemExit(
            "tune: full fine-tuning (lora: null) is SFT with a freeze regex"
        )
    section, condition, prompt = parts[0][2:]
    rel = (
        f"adapters/train/{'-'.join(sorted(datasets))}/{section}/{condition}/{prompt}/"
        f"{recipe['model']}.{config}"
    )
    params = {k: v for k, v in sampling["params"].items() if k != "max_tokens"}
    config_record = {
        "stage": "tune",
        "prompts": [f"prompts/{r}" for r in sorted(rels)],
        "recipe": {"name": config, **recipe},
        "model": {"name": recipe["model"], **model_cfg},
        "sampling": {"name": recipe["sampling"], **sampling},
        "image": {"short_edge": model_cfg["vision"]["short_edge"], "as": "generate"},
        "images": image_sources(services),
    }
    if artifacts.is_built(rel, config_record, overwrite):
        return paths.SHARED_ROOT / rel

    # Check every input before taking the GPUs.
    inputs = {"prompts": {}, "weights": {}}
    rows = []
    for r in sorted(rels):
        prompt_dir = paths.SHARED_ROOT / "prompts" / r
        inputs["prompts"][r] = artifacts.artifact_record(prompt_dir)
        with gzip.open(prompt_dir / "prompts.jsonl.gz", "rt") as f:
            train = [x for line in f if (x := json.loads(line))["set"] == "train"]
        if method == "sft":
            add_targets(train, r.split("/")[1], section)
        rows += train
    if recipe["studies"]:
        rng = random.Random(recipe["studies"]["seed"])
        rows = rng.sample(rows, recipe["studies"]["n"])
    model_dir, inputs["weights"]["model"] = weights.resolve(model_cfg["weights"])
    for name in REWARD_WEIGHTS if method == "grpo" else ():
        inputs["weights"][name] = weights.resolve(name)[1]
    missing = [x["image"] for x in rows if not (paths.CXR_ROOT / x["image"]).is_file()]
    if missing:
        raise SystemExit(f"tune: {len(missing)} images missing: {missing[:3]}")
    devices = serving.gpu_devices()

    def build(out: Path) -> dict:
        images = build_images(services)
        serving.raise_on_sigterm()
        ncpu = int(
            os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0))
        )
        paths.RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=paths.RUN_ROOT, prefix="labrag-tune-"
        ) as work:
            work = Path(work)
            write_inputs(work, rows, model_cfg["vision"]["short_edge"], ncpu, method)
            trainer = {
                "model": f"/models/{model_dir.relative_to(paths.MODELS_ROOT)}",
                "lora": recipe["lora"],
                "freeze": recipe.get("freeze"),
            }
            if method == "sft":
                trainer["sft"] = recipe["sft"]
                trainer["chat_template_kwargs"] = sampling["chat_template_kwargs"]
                run_args = ["--no-deps"]  # no reward service
            else:
                grpo = {
                    **recipe["grpo"],
                    **params,
                    "chat_template_kwargs": sampling["chat_template_kwargs"],
                }
                # vLLM's own sampling parameters go in generation_kwargs
                grpo["generation_kwargs"] = {
                    "presence_penalty": grpo.pop("presence_penalty")
                }
                trainer["grpo"] = grpo
                trainer["reward_url"] = f"http://grpo-reward:{REWARD_PORT}"
                trainer["reward_weights"] = recipe["reward_weights"]
                run_args = []
            (work / "config.json").write_text(json.dumps(trainer, indent=2))
            try:
                compose(
                    "run", "--rm", "--no-TTY", "--pull", "never",
                    "--user", f"{os.getuid()}:{os.getgid()}",
                    "--volume", f"{work}:/work",
                    "--env", f"OMP_NUM_THREADS={max(1, ncpu // (2 * len(devices)))}",
                    *run_args, TRAINER, f"/opt/labrag/{method}.py", "/work",
                    tag=images["tag"],
                )  # fmt: skip
            finally:
                if method == "grpo":
                    compose("logs", "grpo-reward", tag=images["tag"], check=False)
                compose("down", "--timeout", "30", tag=images["tag"], check=False)
            base = None if recipe["lora"] else base_files(model_cfg["weights"])
            return publish_outputs(
                work / "out", out, images, len(rows), devices, model_dir, base
            )

    return artifacts.publish(rel, config_record, inputs, build, overwrite)


def add_targets(rows: list[dict], dataset: str, section: str) -> None:
    """Each train row's SFT target: its report as the prompts' examples show reports
    (build-prompts), checked against the row's reference (the same text)."""
    if section != JOINT:
        for r in rows:
            r["target"] = clean_report(r["reference"])
        return
    studies = add_joint(DATASETS[dataset].load_studies(paths.CXR_ROOT))
    studies = studies.set_index("study_id").loc[[r["study_id"] for r in rows]]
    texts = joint_example(studies.findings, studies.impression)
    for r, text, joint in zip(rows, texts, studies[JOINT]):
        if clean_report(joint) != clean_report(r["reference"]):
            raise SystemExit(f"tune: {dataset} {r['study_id']}: report != reference")
        r["target"] = clean_report(text)


def write_inputs(
    work: Path, rows: list[dict], short_edge: int, ncpu: int, method: str
) -> None:
    """train.jsonl and images/<i>.png (generate's bytes) under ``work``."""
    (work / "images").mkdir()

    def one(i: int) -> None:
        png = image_png(paths.CXR_ROOT / rows[i]["image"], short_edge)
        (work / "images" / f"{i}.png").write_bytes(png)

    with concurrent.futures.ThreadPoolExecutor(ncpu) as pool:
        list(pool.map(one, range(len(rows))))
    with open(work / "train.jsonl", "w") as f:
        for i, r in enumerate(rows):
            record = {
                "study_id": r["study_id"],
                "prompt": r["messages"],
                "image": f"images/{i}.png",
            }
            if method == "sft":
                record["completion"] = r["target"]
            else:
                record["reference"] = r["reference"]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def base_files(weights_name: str) -> list[str]:
    """The model's files a full checkpoint copies: all but its weights."""
    return [
        f
        for f in weights.load_config()[weights_name]["files"]
        if not f.endswith(".safetensors") and f != "model.safetensors.index.json"
    ]


def publish_outputs(
    trained: Path,
    out: Path,
    images: dict,
    n_studies: int,
    devices: list[str],
    model_dir: Path | None = None,
    base: list[str] | None = None,
) -> dict:
    """Every checkpoint and the trainer's log into ``out``: the adapter files, or with
    ``base`` (full fine-tuning) the trained weights in bf16, the model's dtype, as one
    model.safetensors next to ``base``'s files from ``model_dir`` (config, tokenizer,
    processor, chat template: served exactly as the model is)."""
    steps = sorted(
        (int(d.name.rsplit("-", 1)[1]), d) for d in trained.glob("checkpoint-*")
    )
    if not steps:
        raise SystemExit("tune: the trainer saved no checkpoint")
    for step, d in steps:
        dest = out / "checkpoints" / str(step)
        dest.mkdir(parents=True)
        if base is None:
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                (dest / name).write_bytes((d / name).read_bytes())
            continue
        tensors = {}
        for shard in sorted(d.glob("*.safetensors")):
            tensors.update(load_file(shard))
        if not tensors:
            raise SystemExit(f"tune: {d} has no weights")
        tensors = {
            k: v.to(torch.bfloat16) if v.is_floating_point() else v
            for k, v in tensors.items()
        }
        save_file(tensors, dest / "model.safetensors", metadata={"format": "pt"})
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(dest / "model.safetensors", 0o666 & ~umask)  # save_file makes it 0600
        del tensors
        for name in base:
            shutil.copyfile(model_dir / name, dest / name)
    state = json.loads((steps[-1][1] / "trainer_state.json").read_text())
    with open(out / "log_history.jsonl", "w") as f:
        for entry in state["log_history"]:
            f.write(json.dumps(entry) + "\n")
    return {
        "n_studies": n_studies,
        "devices": devices,
        "gpus": serving.gpu_names(devices),
        "checkpoints": [s for s, _ in steps],
        "global_step": state["global_step"],
        "images": images,
    }


def compose_service(name: str) -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text())["services"][name]


def image_sources(services: tuple[str, ...]) -> dict:
    """The git ids each image is built from (and the compose file it runs by)."""
    out = {
        "compose_blob": _git(
            "rev-parse", f"HEAD:{COMPOSE_FILE.relative_to(paths.REPO_ROOT)}"
        )
    }
    for name in services:
        context = COMPOSE_FILE.parent / compose_service(name)["build"]["context"]
        out[name] = _git(
            "rev-parse", f"HEAD:{context.resolve().relative_to(paths.REPO_ROOT)}"
        )
    out["upstream_commit"] = _git("rev-parse", "HEAD:external/cxrmate-2")
    out["reports_blob"] = _git("rev-parse", "HEAD:src/labrag/reports.py")
    return out


def build_images(services: tuple[str, ...]) -> dict:
    """Build the images from this checkout; their tag and image ids."""
    commit = artifacts.git_commit()
    tag = (
        "dev" if commit["dirty"] else commit["sha"]
    )  # a dirty tree builds what's on disk
    paths.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    with open(paths.RUN_ROOT / "docker-build.lock", "w") as lock:  # one build per node
        fcntl.flock(lock, fcntl.LOCK_EX)
        compose("build", *services, tag=tag)
        ids = {}
        for name in services:
            ref = f"{compose_service(name)['image'].split(':')[0]}:{tag}"
            ids[name] = serving.image_id(ref)
            if ids[name] is None:
                raise SystemExit(f"{ref}: not found after the build")
    return {"tag": tag, "image_ids": ids}


def compose(*args: str, tag: str, check: bool = True) -> None:
    """docker compose as this job's own project, on the job's GPUs."""
    env = {
        **os.environ,
        "LABRAG_COMMIT": tag,
        "LABRAG_MODELS_ROOT": str(paths.MODELS_ROOT),
    }
    project = f"labrag-tuning-{os.environ.get('SLURM_JOB_ID') or os.getpid()}"
    cmd = ["docker", "compose", "-f", str(COMPOSE_FILE), "-p", project, *args]
    print("+", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env=env)
    if check and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, cmd)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(paths.REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
