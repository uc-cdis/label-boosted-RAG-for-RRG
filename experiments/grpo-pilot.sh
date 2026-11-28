#!/usr/bin/env bash
# GRPO with thinking, labrag pilot: the labrag core cell's train prompts (as
# grpo-smoke.sh; skipped once built), then 6,000 studies trained on kg35-nvl01's 4 GPUs
# (configs/tuning.yaml grpo-thinking-pilot, ~48 h; on nvl01 so its live log, with the
# per-step train rewards, is readable). Its checkpoints are scored on val afterwards.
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
j=$(s -d afterok$dep -w kg35-nvl01 --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$prompts --config grpo-thinking-pilot)
ids+=" tune $j"
echo "$ids"
