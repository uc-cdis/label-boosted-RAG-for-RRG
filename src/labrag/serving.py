"""`vllm serve` in Docker for the length of one job.

``vllm_server`` runs the pinned image (configs/containers.yaml) on the job's GPUs
(CUDA_VISIBLE_DEVICES), tensor-parallel across them, as the job's user with HOME on a
node-local cache dir (compile caches survive jobs), weights read-only, offline, on a
free localhost port, its log streamed into the job log. Always stopped on exit.
"""

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import yaml
from safetensors import safe_open

from labrag import paths

STARTUP_TIMEOUT_S = 3600  # first start on a node compiles kernels
STOP_TIMEOUT_S = 30


def load_config(kind: str) -> dict:
    """One of configs/{models,containers,sampling}.yaml."""
    return yaml.safe_load((paths.CONFIGS_DIR / f"{kind}.yaml").read_text())


def image_id(ref: str) -> str | None:
    """The local image id of ``ref``, None if this node doesn't have it. Any other
    docker failure (e.g. no access to the daemon socket) exits with docker's error."""
    if shutil.which("docker") is None:
        raise SystemExit(f"docker not found on {socket.gethostname()}")
    out = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", ref],
        capture_output=True,
        text=True,
    )
    if out.returncode == 0:
        return out.stdout.strip()
    # Only this error means a missing image; others aren't fixed by pulling.
    if "No such image" in out.stderr:
        return None
    raise SystemExit(
        f"docker image inspect {ref} failed on {socket.gethostname()}:\n"
        f"{out.stderr.strip()}"
    )


def image_record(name: str) -> dict:
    """The pinned image, after checking this node has it (jobs never pull)."""
    entry = load_config("containers")[name]
    ref = f"{entry['image']}@{entry['digest']}"
    pulled = image_id(ref)
    if pulled is None:
        raise SystemExit(
            f"container {name}: {ref} not on {socket.gethostname()}; pre-pull it with\n"
            f"  docker pull {entry['image']}:{entry['tag']}@{entry['digest']}"
        )
    return {**entry, "ref": ref, "image_id": pulled}


def gpu_devices() -> list[str]:
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not devices:
        raise SystemExit(
            "CUDA_VISIBLE_DEVICES is not set: set it to the host GPU indices to use "
            "(a Slurm job with --gres sets it)"
        )
    return devices.split(",")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get_json(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return json.loads(r.read() or b"{}")
    except OSError:
        return None


def gpu_names(devices: list[str]) -> list[str] | None:
    """Host GPU model of each device (for cost per GPU-second); None without nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    names = dict(line.split(", ", 1) for line in out.stdout.strip().splitlines())
    return [names.get(d) for d in devices]


def metrics_text(base_url: str) -> str | None:
    """The server's Prometheus metrics (/metrics), as text."""
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=30) as r:
            return r.read().decode()
    except OSError:
        return None


def counter_totals(text: str) -> dict[str, float]:
    """Every ``vllm:*_total`` counter in a /metrics text, summed over its labels."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith("vllm:"):
            continue
        name, value = line.split("{", 1)[0].split(" ", 1)[0], line.rsplit(" ", 1)[1]
        if name.endswith("_total"):
            totals[name] = totals.get(name, 0.0) + float(value)
    return dict(sorted(totals.items()))


def _running(name: str) -> bool:
    out = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", name],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip() == "true"


def raise_on_sigterm() -> None:
    """Turn Slurm's SIGTERM (scancel, time limit) into SystemExit, so cleanup runs."""

    def handler(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)


@contextlib.contextmanager
def vllm_server(
    served_name: str,
    model_dir: Path,
    image: dict,
    serve_args: list[str],
    lora: tuple[str, Path] | None = None,
) -> Iterator[dict]:
    """Yield the server's URLs, vLLM version, devices and GPU models while it runs.
    ``lora``: (name, dir) of a PEFT LoRA adapter served next to the model; requests
    ask for that name."""
    raise_on_sigterm()
    devices = gpu_devices()
    port = _free_port()
    name = f"labrag-{os.environ.get('SLURM_JOB_ID', 'local')}-{port}"
    cache = paths.RUN_ROOT / "vllm-cache"
    cache.mkdir(parents=True, exist_ok=True)
    mounts, lora_args = [], []
    if lora:
        name_, adapter = lora
        rank = json.loads((adapter / "adapter_config.json").read_text())["r"]
        mounts = ["-v", f"{adapter}:{adapter}:ro"]
        lora_args = [
            "--enable-lora", "--max-lora-rank", str(rank),
            "--lora-modules", f"{name_}={adapter}",
        ]  # fmt: skip
        # vision tower / connector LoRA needs vLLM's flag; only then, as the flag also
        # changes the image encoder's path (every image padded to the most patches)
        with safe_open(adapter / "adapter_model.safetensors", "numpy") as f:
            if any(".language_model." not in k for k in f.keys()):
                lora_args.append("--enable-tower-connector-lora")
    cmd = [
        "docker", "run", "--rm", "--detach", "--name", name,
        "--gpus", f'"device={",".join(devices)}"',
        "--ipc=host", "--network=host",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/cache", "-e", "USER=labrag",
        "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_NO_USAGE_STATS=1", "-e", "DO_NOT_TRACK=1",
        "-v", f"{model_dir}:{model_dir}:ro",
        "-v", f"{cache}:/cache",
        *mounts,
        image["ref"],
        str(model_dir),
        "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--tensor-parallel-size", str(len(devices)),
        *serve_args,
        *lora_args,
    ]  # fmt: skip
    print("starting:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    logs = subprocess.Popen(["docker", "logs", "--follow", name])
    base = f"http://127.0.0.1:{port}"
    try:
        start = time.monotonic()
        while _get_json(f"{base}/health") is None:
            if not _running(name):
                raise SystemExit(f"vLLM container {name} exited during startup")
            if time.monotonic() - start > STARTUP_TIMEOUT_S:
                raise SystemExit(f"vLLM not healthy after {STARTUP_TIMEOUT_S} s")
            time.sleep(5)
        version = (_get_json(f"{base}/version") or {}).get("version")
        print(
            f"vLLM {version} ready after {time.monotonic() - start:.0f} s", flush=True
        )
        yield {
            "base_url": f"{base}/v1",
            "root_url": base,
            "gpus": gpu_names(devices),
            "version": version,
            "container": name,
            "devices": devices,
            "startup_s": round(time.monotonic() - start),
        }
    finally:
        subprocess.run(
            ["docker", "stop", "--time", str(STOP_TIMEOUT_S), name],
            capture_output=True,
        )
        logs.terminate()
        print(f"stopped {name}", flush=True)
