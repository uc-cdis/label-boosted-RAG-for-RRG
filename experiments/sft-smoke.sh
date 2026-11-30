#!/usr/bin/env bash
# SFT with thinking off, smoke run: the labrag core cell's train prompts (CheXpert Plus,
# MIMIC-CXR, ReXGradient; built by grpo-smoke.sh, skipped here), then the trainer image
# built and 32 studies trained for 4 steps on one node's 4 GPUs, a checkpoint each
# (configs/tuning.yaml sft-no-thinking-smoke): does it run, and how long is a step.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image

ids=""
dep=""
prompts=""
for dataset in chexpertplus mimic rexgradient; do
  j=$(s --cpus-per-task=8 --mem=96G -- labrag build-prompts --experiment train --dataset $dataset --section $JOINT --condition labrag --prompt $PSC --predictions $MI --devices --incidentals)
  ids+=" prompts.$dataset $j"
  dep+=":$j"
  prompts+=" train/$dataset/$JOINT/$MIL/$PSC"
done
j=$(s -d afterok$dep --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$prompts --config sft-no-thinking-smoke)
ids+=" tune $j"
echo "$ids"
