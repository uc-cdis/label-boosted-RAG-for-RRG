# LLM fine-tuning

A LoRA adapter (or, for SFT, full weights) for a generator with the image (Qwen3.5-27B, MedGemma 1.5 4B, MedGemma 2 26B-A4B), trained by CXRMate-2's
recipe (Nicolson et al. 2026): SFT on the reports, then GRPO with its reward, so a tuned
LaB-RAG can be compared with CXRMate-2 trained the same way. Recipes: [configs/tuning.yaml](../configs/tuning.yaml)
(which upstream settings we keep and which differ, and why).

## Services
- `trainer`: TRL with PEFT LoRA on the pinned vLLM image
  ([trainer/Dockerfile](trainer/Dockerfile)); tune names the script.
  [trainer/sft.py](trainer/sft.py): SFTTrainer, the loss on the study's own report after
  its prompt. [trainer/dpo.py](trainer/dpo.py): DPOTrainer on the pairs stage's
  preference pairs (the generator's own reports; reference = the adapter off).
  [trainer/grpo.py](trainer/grpo.py): GRPOTrainer, vLLM colocated for the
  rollouts; [trainer/trl.patch](trainer/trl.patch) adds `normalize_then_sum_unscaled`:
  CXRMate-2's advantage (each reward z-scored within its group, weighted, summed, not
  rescaled over the batch), and makes each forward pass drop the columns that are
  padding in all its rows (TRL pads every completion to the generation batch's
  longest). The reward scores the report after the thinking exactly as evaluate does
  (`src/labrag/reports.py`, copied into the image).
- `grpo-reward`: CXRMate-2's four rewards (RaTEScore, CXR-BERT, BERTScore, repeated
  3-grams) from upstream's own `rewards.py` and RaTEScore, unpatched, in CXRMate-2's
  env ([reward/requirements.txt](reward/requirements.txt)), over HTTP on a network only
  the trainer shares ([reward/server.py](reward/server.py)).
- `trainer-nodes`: the trainer's image as one node of a multi-node SFT run, on the
  host's network with its RDMA devices.

## How they run
`labrag tune --prompts <train prompt artifacts> --config <recipe>` checks the inputs
(weights by sha256), writes each study's image as generate sends it and the prompts to
node-local disk, builds both images from the checkout (tagged with the commit), runs
the trainer on every GPU of the job (one process each, [trainer/launch.py](trainer/launch.py))
and publishes the adapter checkpoints to
`adapters/train/<datasets>/<section>/<condition>/<prompt>/<model>.<recipe>/`.
SFT also spans nodes (`sbatch -N<n> --ntasks-per-node=1 --gres=gpu:h200_rail<0|1>:2`):
each node prepares its own inputs and runs `trainer-nodes`, one DDP run with NCCL on
that rail's NIC; node 0 publishes.
Containers need Docker, so they run in Slurm jobs, never in the dev container.

## Rules
As in eval/ and baselines/: upstream code is never forked or reimplemented. Weights come
from `/models`; with no network, the reward service maps upstream's hub ids to those
clones in an offline HF cache instead of changing upstream's code.
