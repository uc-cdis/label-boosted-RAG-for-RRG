#!/usr/bin/env bash
# MedGemma 2 26B-A4B GRPO smoke (configs/tuning.yaml medgemma2-26b-grpo-smoke, the
# pilot's path) on one node's 4 GPUs: 32 labrag train studies = 2 rollout rounds = 24
# steps, a checkpoint at the end. Does the 26B fit with vLLM colocated, how long are a
# step, a weight sync and a rollout (grpo.py's rank-0 lines), does the vLLM-trainer
# ratio stay near 1 in round 2 (log_history.jsonl). Prompts exist. Any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
RECIPE=medgemma2-26b-grpo-smoke
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image

train=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
t=$(s --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $RECIPE)
echo "train $t"
