#!/usr/bin/env bash
# GRPO overfit check with thinking off: the labrag core cell's train prompts (as
# grpo-pilot.sh; skipped once built), then grpo-overfit.sh's 16 studies x 40 epochs at
# lr 3e-5 with the thinking switch off, on kg35-nvl04 (configs/tuning.yaml
# grpo-no-thinking-overfit-lr3e-5; the thinking arm = grpo-overfit-lr.sh's lr3e-5):
# reward gain per round and per-group reward spread against the thinking arm.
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
j=$(s -d afterok$dep --gres=gpu:4 --cpus-per-task=144 --mem=512G -w kg35-nvl04 -- labrag tune --prompts$prompts --config grpo-no-thinking-overfit-lr3e-5)
ids+=" tune $j"
echo "$ids"
