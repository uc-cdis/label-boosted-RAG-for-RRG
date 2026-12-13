"""Stage ``tune``: a LoRA adapter for a generator, by SFT on the reports, GRPO with
CXRMate-2's reward or DPO on preference pairs (the recipe's ``sft``, ``grpo`` or ``dpo``
settings); or, for SFT with ``lora: null``, its full weights (the parameters matching
the recipe's ``freeze`` regex kept frozen).

Writes ``adapters/<experiment>/<datasets>/<section>/<condition>/<prompt>/``
``<model>.<config>/`` (the train prompts' experiment; datasets joined by ``-``, the
prompt artifacts' path otherwise, as generations' depth): checkpoints/<step>/ (every
saved step, for choosing one on val: adapter_model.safetensors + adapter_config.json,
or for full fine-tuning the model's own files with the trained weights as one bf16
model.safetensors), log_history.jsonl (TRL's per-step log: rewards, KL, clip ratios,
lengths).

``--prompts`` (SFT, GRPO): one train prompt artifact per dataset (build-prompts, an
experiment of train targets), the same section, condition and prompt version; their
train targets are the studies (``configs/tuning.yaml``'s ``studies``: all, or n drawn
with the seed), each with its prompt, its reference and its image prepared as generate
sends it (the model entry's short_edge, PNG bytes of generate.image_png). SFT's target
is the study's own report as the prompts' examples show reports
(prompts.joint_example, clean_report), from the dataset's adapter. ``--pairs`` (DPO):
a pairs artifact (the pairs stage, from such prompts), one row per pair: its prompt
and image, the chosen and the rejected report (``studies`` draws pairs).

The trainer and the reward service are tuning/compose.yaml's services, built from this
checkout and tagged with the commit: TRL's GRPOTrainer on every GPU of the job (DDP,
vLLM colocated), CXRMate-2's rewards next to it; SFT and DPO run TRL's SFTTrainer and
DPOTrainer from the trainer's image alone. Work happens on node-local disk; the
artifact is published once at the end. No resume across jobs. The prepared images
persist in a node-local cache (<run root>/image-cache), hard-linked into each job's
work dir.

SFT also runs on several nodes (sbatch -N<n> --ntasks-per-node=1 with one rail's pair
on each, --gres=gpu:h200_rail<0|1>:2): one DDP run over all their GPUs, NCCL on that
rail's NIC; each node prepares its own /work (build_on_nodes).
"""

import concurrent.futures
import fcntl
import functools
import gzip
import hashlib
import inspect
import json
import multiprocessing
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import PIL
import torch
import yaml
from safetensors.torch import load_file, save_file

from labrag import artifacts, paths, serving, weights
from labrag.data import DATASETS, JOINT, add_joint
from labrag.encoders import images as images_module
from labrag.prompts import clean_report, joint_example
from labrag.stages.build_prompts import EXPERIMENTS
from labrag.stages.generate import image_png

COMPOSE_FILE = paths.REPO_ROOT / "tuning" / "compose.yaml"
TRAINER = "trainer"  # runs /opt/labrag/<method>.py
TRAINER_NODES = "trainer-nodes"  # the same image, one node of a multi-node run
# Cluster topology (temp/cluster-notes.md §3): each rail's NIC and its NVLink pair.
RAIL_NICS = {"rocep80s0": {"0", "1"}, "rocep203s0": {"2", "3"}}
SERVICES = {"grpo": (TRAINER, "grpo-reward"), "sft": (TRAINER,), "dpo": (TRAINER,)}
METHODS = tuple(SERVICES)  # a recipe has the settings of exactly one
# node-local, kept across jobs: preparing the train images is most of a run's prep
IMAGE_CACHE = paths.RUN_ROOT / "image-cache"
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


def plan(prompts: list[str] | None, config: str, pairs: str | None = None) -> dict:
    """The recipe, its checks and the artifact's path and config (no data read but
    the pairs' manifest)."""
    recipe = load_config()[config]
    (method,) = [m for m in METHODS if m in recipe]
    services = SERVICES[method]
    model_cfg = serving.load_config("models")[recipe["model"]]
    sampling = serving.load_config("sampling")[recipe["sampling"]]
    if (method == "dpo") != (pairs is not None) or (pairs is None) == (prompts is None):
        raise SystemExit("tune: DPO takes --pairs, SFT and GRPO --prompts")
    if pairs is not None:
        pairs = pairs.strip("/").removeprefix("pairs/")
        manifest = artifacts.read_manifest(paths.SHARED_ROOT / "pairs" / pairs)
        if manifest is None:
            raise SystemExit(f"MISSING: pairs/{pairs}; build it first")
        prompts = manifest["config"]["prompts"]
    rels = [p.strip("/").removeprefix("prompts/") for p in prompts]
    parts = [r.split("/") for r in rels]
    if any(
        len(p) != 5
        or p[1] not in EXPERIMENTS.get(p[0], {})
        or EXPERIMENTS[p[0]][p[1]]["targets"] != ("train",)
        for p in parts
    ):
        raise SystemExit(
            "tune: --prompts are prompts/<experiment>/<dataset>/<section>/... of an "
            "experiment of train targets"
        )
    datasets = [p[1] for p in parts]
    if len({(p[0], *p[2:]) for p in parts}) != 1 or len(set(datasets)) != len(parts):
        raise SystemExit("tune: one prompt artifact per dataset, the same otherwise")
    if "vision" not in model_cfg:
        raise SystemExit(
            f"tune: {recipe['model']} has no vision (the prompts show images)"
        )
    if recipe["lora"] is None and (method != "sft" or not recipe.get("freeze")):
        raise SystemExit(
            "tune: full fine-tuning (lora: null) is SFT with a freeze regex"
        )
    experiment, (section, condition, prompt) = parts[0][0], parts[0][2:]
    rel = (
        f"adapters/{experiment}/{'-'.join(sorted(datasets))}/{section}/{condition}/"
        f"{prompt}/{recipe['model']}.{config}"
    )
    record = {
        "stage": "tune",
        "prompts": [f"prompts/{r}" for r in sorted(rels)],
        **({"pairs": f"pairs/{pairs}"} if pairs else {}),
        "recipe": {"name": config, **recipe},
        "model": {"name": recipe["model"], **model_cfg},
        "sampling": {"name": recipe["sampling"], **sampling},
        "image": {"short_edge": model_cfg["vision"]["short_edge"], "as": "generate"},
        "images": image_sources(services),
    }
    return {
        "recipe": recipe,
        "method": method,
        "services": services,
        "model_cfg": model_cfg,
        "sampling": sampling,
        "rels": sorted(rels),
        "pairs": pairs,
        "section": section,
        "rel": rel,
        "record": record,
    }


def gather(plan: dict) -> tuple[dict, list[dict], Path]:
    """The inputs' provenance, the train rows (prompt, image, target) and the model's
    weights dir; SystemExit on anything missing."""
    recipe, method = plan["recipe"], plan["method"]
    inputs, rows = {"weights": {}}, []
    if method == "dpo":  # the pairs bring their prompts
        pairs_dir = paths.SHARED_ROOT / "pairs" / plan["pairs"]
        inputs["pairs"] = artifacts.artifact_record(pairs_dir)
        with gzip.open(pairs_dir / "pairs.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
    else:
        inputs["prompts"] = {}
    for r in plan["rels"] if method != "dpo" else ():
        prompt_dir = paths.SHARED_ROOT / "prompts" / r
        inputs["prompts"][r] = artifacts.artifact_record(prompt_dir)
        with gzip.open(prompt_dir / "prompts.jsonl.gz", "rt") as f:
            train = [x for line in f if (x := json.loads(line))["set"] == "train"]
        if method == "sft":
            add_targets(train, r.split("/")[1], plan["section"])
        rows += train
    if recipe["studies"]:
        rng = random.Random(recipe["studies"]["seed"])
        rows = rng.sample(rows, recipe["studies"]["n"])
    model_dir, inputs["weights"]["model"] = weights.resolve(
        plan["model_cfg"]["weights"]
    )
    for name in REWARD_WEIGHTS if method == "grpo" else ():
        inputs["weights"][name] = weights.resolve(name)[1]
    missing = [x["image"] for x in rows if not (paths.CXR_ROOT / x["image"]).is_file()]
    if missing:
        raise SystemExit(f"tune: {len(missing)} images missing: {missing[:3]}")
    return inputs, rows, model_dir


def run(
    config: str,
    prompts: list[str] | None = None,
    pairs: str | None = None,
    overwrite: bool = False,
) -> Path:
    p = plan(prompts, config, pairs)
    if artifacts.is_built(p["rel"], p["record"], overwrite):
        return paths.SHARED_ROOT / p["rel"]

    # Check every input before taking the GPUs.
    inputs, rows, model_dir = gather(p)
    devices = serving.gpu_devices()
    nodes = job_nodes()
    if len(nodes) > 1 and p["method"] != "sft":
        raise SystemExit("tune: only SFT runs on several nodes")
    base = None if p["recipe"]["lora"] else base_files(p["model_cfg"]["weights"])
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0)))

    def build(out: Path) -> dict:
        if len(nodes) > 1:
            return build_on_nodes(
                prompts, config, p, rows, devices, nodes, ncpu, model_dir, base, out
            )
        images = build_images(p["services"])
        serving.raise_on_sigterm()
        paths.RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=paths.RUN_ROOT, prefix="labrag-tune-"
        ) as work:
            work = Path(work)
            prepare(p, rows, model_dir, work, ncpu)
            train(p, work, images["tag"], devices, ncpu)
            return publish_outputs(
                work / "out", out, images, len(rows), devices, model_dir, base
            )

    return artifacts.publish(p["rel"], p["record"], inputs, build, overwrite)


def prepare(plan: dict, rows: list[dict], model_dir: Path, work: Path, ncpu: int):
    """The trainer's /work: its inputs and config.json."""
    recipe, method, sampling = plan["recipe"], plan["method"], plan["sampling"]
    write_inputs(work, rows, plan["model_cfg"]["vision"]["short_edge"], ncpu, method)
    trainer = {
        "model": f"/models/{model_dir.relative_to(paths.MODELS_ROOT)}",
        "lora": recipe["lora"],
        "freeze": recipe.get("freeze"),
    }
    if method in ("sft", "dpo"):
        trainer[method] = recipe[method]
        trainer["chat_template_kwargs"] = sampling["chat_template_kwargs"]
    else:
        params = {k: v for k, v in sampling["params"].items() if k != "max_tokens"}
        grpo = {
            **recipe["grpo"],
            **params,
            "chat_template_kwargs": sampling["chat_template_kwargs"],
        }
        # the vLLM-only sampling parameters the sampler sets go in generation_kwargs
        grpo["generation_kwargs"] = {
            k: grpo.pop(k) for k in ("presence_penalty",) if k in grpo
        }
        trainer["grpo"] = grpo
        trainer["reward_url"] = f"http://grpo-reward:{REWARD_PORT}"
        trainer["reward_weights"] = recipe["reward_weights"]
    (work / "config.json").write_text(json.dumps(trainer, indent=2))


def train(
    plan: dict,
    work: Path,
    tag: str,
    devices: list[str],
    ncpu: int,
    nccl: dict | None = None,
) -> None:
    """The trainer container on this node's GPUs, until it exits. ``nccl``: one node of
    a multi-node job (TRAINER_NODES, with these NCCL settings)."""
    grpo = plan["method"] == "grpo"
    service = TRAINER_NODES if nccl else TRAINER
    env = [f"OMP_NUM_THREADS={max(1, ncpu // (2 * len(devices)))}"]
    env += [f"{k}={v}" for k, v in (nccl or {}).items()]
    try:
        compose(
            "run", "--rm", "--no-TTY", "--pull", "never",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--volume", f"{work}:/work",
            *(x for e in env for x in ("--env", e)),
            *([] if grpo else ["--no-deps"]),  # the reward service is GRPO's
            service, f"/opt/labrag/{plan['method']}.py", "/work",
            tag=tag,
        )  # fmt: skip
    finally:
        if grpo:
            compose("logs", "grpo-reward", tag=tag, check=False)
        compose("down", "--timeout", "30", tag=tag, check=False)


def job_nodes() -> list[str]:
    """The job's hosts, its batch host (node 0) first; this host outside Slurm."""
    if int(os.environ.get("SLURM_JOB_NUM_NODES", "1")) == 1:
        return [socket.gethostname()]
    out = subprocess.run(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
        capture_output=True,
        text=True,
        check=True,
    )
    nodes = out.stdout.split()
    if nodes[0] != socket.gethostname():
        raise SystemExit(f"tune: the batch host isn't the job's first node {nodes[0]}")
    return nodes


def rail_nic(devices: list[str]) -> str:
    """The NIC of the rail ``devices`` sit on; SystemExit unless they're one pair."""
    for nic, pair in RAIL_NICS.items():
        if set(devices) <= pair:
            return nic
    raise SystemExit(
        f"tune: GPUs {devices} aren't on one rail; a multi-node job takes "
        "--gres=gpu:h200_rail<0|1>:2 on each node"
    )


def build_on_nodes(
    prompts: list[str],
    config: str,
    plan: dict,
    rows: list[dict],
    devices: list[str],
    nodes: list[str],
    ncpu: int,
    model_dir: Path,
    base: list[str] | None,
    out: Path,
) -> dict:
    """SFT on every node of the job, one DDP run: node_step's prep, train and clean
    on each node (srun), the checkpoints published from node 0's (rank 0's) /work."""
    job = os.environ["SLURM_JOB_ID"]
    work = paths.RUN_ROOT / f"labrag-tune-{job}"
    spec = {
        "prompts": prompts,
        "config": config,
        "work": str(work),
        "ncpu": ncpu,
        "inputs_sha256": hashlib.sha256(train_jsonl(rows, plan["method"])).hexdigest(),
        "nodes": len(nodes),
        "main": nodes[0],
        # a port per job: two jobs may share node 0 (host network)
        "port": 29500 + int(job) % 10000,
    }
    rail_nic(devices)  # fail before srun
    serving.raise_on_sigterm()
    try:
        on_nodes("prep", spec)
        on_nodes("train", spec, gpus=len(devices))
        images = json.loads((work / "images.json").read_text())
        return {
            **publish_outputs(
                work / "out", out, images, len(rows), devices, model_dir, base
            ),
            "nodes": nodes,
        }
    finally:
        on_nodes("clean", spec, check=False)


def on_nodes(step: str, spec: dict, gpus: int | None = None, check: bool = True):
    """node_step ``step`` once on each of the job's nodes."""
    cmd = [
        "srun", f"--nodes={spec['nodes']}", "--ntasks-per-node=1",
        f"--cpus-per-task={spec['ncpu']}", "--overlap", "--kill-on-bad-exit=1",
        *([f"--gres=gpu:{gpus}"] if gpus else []),
        sys.executable, "-m", "labrag.stages.tune", step, json.dumps(spec),
    ]  # fmt: skip
    print("+", " ".join(cmd[:-1]), flush=True)
    result = subprocess.run(cmd)
    if check and result.returncode:
        raise SystemExit(
            f"tune: {step} failed on a node (srun exit {result.returncode})"
        )


def node_step(step: str, spec: dict) -> None:
    """One node's part of build_on_nodes. prep: the trainer's image and /work (rows
    recomputed here, checked against node 0's by hash); train: this node's trainer,
    rank SLURM_NODEID, on its rail's NIC; clean: /work removed."""
    work = Path(spec["work"])
    serving.raise_on_sigterm()
    if step == "clean":
        shutil.rmtree(work, ignore_errors=True)
        return
    p = plan(spec["prompts"], spec["config"])
    rank = int(os.environ["SLURM_NODEID"])
    if step == "prep":
        try:
            _, rows, model_dir = gather(p)
            images = build_images(p["services"])
            work.mkdir(parents=True)
            prepare(p, rows, model_dir, work, spec["ncpu"])
            if artifacts.sha256_file(work / "train.jsonl") != spec["inputs_sha256"]:
                raise SystemExit(f"tune: {socket.gethostname()}'s rows aren't node 0's")
            (work / "images.json").write_text(json.dumps(images))
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        return
    if (rank == 0) != (socket.gethostname() == spec["main"]):
        raise SystemExit(f"tune: rank {rank} on {socket.gethostname()}")
    devices = serving.gpu_devices()
    nodes = {
        "count": spec["nodes"],
        "rank": rank,
        # resolved here: the container may not resolve host names
        "main": socket.gethostbyname(spec["main"]),
        "port": spec["port"],
    }
    (work / "nodes.json").write_text(json.dumps(nodes))
    nccl = {
        "NCCL_IB_HCA": f"={rail_nic(devices)}",  # exact name: this rail's NIC only
        # bootstrap off loopback and Docker's bridges (unreachable from other nodes)
        "NCCL_SOCKET_IFNAME": "^lo,docker,br-,veth",
        "NCCL_DEBUG": "INFO",  # transport per connection, in the log
    }
    images = json.loads((work / "images.json").read_text())
    try:
        train(p, work, images["tag"], devices, spec["ncpu"], nccl)
    finally:
        if rank:  # node 0's checkpoints are published from it
            shutil.rmtree(work, ignore_errors=True)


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
    """train.jsonl and images/<i>.png (generate's bytes) under ``work``, each a hard
    link to this node's cached copy (the missing ones prepared first)."""
    cached = [cached_png(r["image"], short_edge) for r in rows]
    missing = sorted({(r["image"], c) for r, c in zip(rows, cached) if not c.is_file()})
    if missing:
        print(f"tune: preparing {len(missing):,} images into the cache", flush=True)
        # processes, as threads share the GIL; forked: workers inherit what's loaded
        fork = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(ncpu, mp_context=fork) as pool:
            images, dests = zip(*missing)
            edges = [short_edge] * len(missing)
            list(pool.map(write_png, images, dests, edges, chunksize=64))
    (work / "images").mkdir()
    for i, c in enumerate(cached):
        os.link(c, work / "images" / f"{i}.png")
    (work / "train.jsonl").write_bytes(train_jsonl(rows, method))


@functools.cache
def png_code_key() -> str:
    """A hash of the code that makes generate.image_png's bytes, so a change to it
    starts a new cache instead of reusing stale images."""
    code = inspect.getsource(images_module) + inspect.getsource(image_png)
    return hashlib.sha256(f"{code}\0{PIL.__version__}".encode()).hexdigest()[:16]


def cached_png(image: str, short_edge: int) -> Path:
    """Where this node's cache under the run root keeps generate.image_png's bytes for
    ``image`` (relative to CXR_ROOT). The released images never change, so the path
    is the key."""
    return IMAGE_CACHE / png_code_key() / str(short_edge) / f"{image}.png"


def write_png(image: str, dest: Path, short_edge: int) -> None:
    """generate.image_png's bytes for ``image`` at ``dest``, renamed into place:
    concurrent jobs may fill the same entry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}")
    tmp.write_bytes(image_png(paths.CXR_ROOT / image, short_edge))
    os.replace(tmp, dest)


def train_jsonl(rows: list[dict], method: str) -> bytes:
    """train.jsonl's bytes: one record per row, its image by index."""
    lines = []
    for i, r in enumerate(rows):
        record = {
            "study_id": r["study_id"],
            "prompt": r["messages"],
            "image": f"images/{i}.png",
        }
        if method == "sft":
            record["completion"] = r["target"]
        elif method == "dpo":
            record["chosen"] = r["chosen"]["report"]
            record["rejected"] = r["rejected"]["report"]
        else:
            record["reference"] = r["reference"]
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")
    return "".join(lines).encode()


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


if __name__ == "__main__":  # build_on_nodes' srun: <step> <spec json>
    node_step(sys.argv[1], json.loads(sys.argv[2]))
