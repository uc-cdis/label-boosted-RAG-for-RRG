#!/usr/bin/env bash
# GRPO with thinking, overfit learning-rate sweep: the labrag core cell's train prompts
# (as grpo-pilot.sh; skipped once built), then grpo-overfit.sh's 16 studies x 40 epochs
# at lr 3e-5 on kg35-nvl02 and 1e-4 on kg35-nvl03 (configs/tuning.yaml
# grpo-thinking-overfit-lr*, ~5 h each; grpo-overfit.sh = 1e-5): reward slope per round,
# and KL and entropy for where it turns unstable.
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
for arm in "lr3e-5 kg35-nvl02" "lr1e-4 kg35-nvl03"; do
  set -- $arm
  j=$(s -d afterok$dep -w $2 --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$prompts --config grpo-thinking-overfit-$1)
  ids+=" tune.$1 $j"
done
echo "$ids"
