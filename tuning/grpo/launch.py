"""One training process per visible GPU (DDP): a trainer script calls ``as_workers``
first; run as ``<script> /work``, it re-launches itself under accelerate as
``<script> --worker /work`` and exits with accelerate's code."""

import subprocess
import sys

WORKER = (
    "--worker"  # a training process (accelerate's single-process launch sets no rank)
)


def as_workers(script: str) -> None:
    work = sys.argv[-1]
    if sys.argv[1:] == [WORKER, work]:
        return
    import torch

    n = torch.cuda.device_count()
    cmd = [
        "accelerate", "launch", "--num_processes", str(n), "--num_machines", "1",
        "--mixed_precision", "bf16", "--dynamo_backend", "no",
        script, WORKER, work,
    ]  # fmt: skip
    print("launching:", " ".join(cmd), flush=True)
    sys.exit(subprocess.run(cmd).returncode)
