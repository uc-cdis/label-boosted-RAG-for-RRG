"""One training process per visible GPU (DDP): a trainer script calls ``as_workers``
first; run as ``<script> /work``, it re-launches itself under accelerate as
``<script> --worker /work`` and exits with accelerate's code. With /work/nodes.json
(count, rank, main address, port: one node of a multi-node run, tune's
build_on_nodes), the run spans every node's GPUs."""

import json
import subprocess
import sys
from pathlib import Path

WORKER = (
    "--worker"  # a training process (accelerate's single-process launch sets no rank)
)


def as_workers(script: str) -> None:
    work = sys.argv[-1]
    if sys.argv[1:] == [WORKER, work]:
        return
    import torch

    n = torch.cuda.device_count()
    machines = ["--num_machines", "1"]
    if (nodes_file := Path(work) / "nodes.json").exists():
        nodes = json.loads(nodes_file.read_text())
        n *= nodes["count"]  # accelerate counts the processes of all machines
        machines = [
            "--num_machines", str(nodes["count"]), "--machine_rank", str(nodes["rank"]),
            "--main_process_ip", nodes["main"], "--main_process_port", str(nodes["port"]),
        ]  # fmt: skip
    cmd = [
        "accelerate", "launch", "--num_processes", str(n), *machines,
        "--mixed_precision", "bf16", "--dynamo_backend", "no",
        script, WORKER, work,
    ]  # fmt: skip
    print("launching:", " ".join(cmd), flush=True)
    sys.exit(subprocess.run(cmd).returncode)
