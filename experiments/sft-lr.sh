#!/usr/bin/env bash
# SFT with thinking off, lr check: the recipe on the same 24,000 train studies (labrag
# core cell's train prompts) at lr 5e-5, 1e-4 and 3e-4 (configs/tuning.yaml
# sft-no-thinking-lr*; 3,000 steps each, ~6 h on 4 GPUs), then each checkpoint
# (every 500 steps) generated on the selection set with the thinking-off sampler and
# scored by RaTEScore; step 0 = the frozen model (no-thinking-selection.sh). Everything
# on kg35-nvl01, so the arms run one after another (~18 h) and leave the other nodes free.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=qwen3.5-27b-vision
SAMPLING=qwen3.5-no-thinking-no-penalty
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image
ADAPTERS=adapters/train/$POOL/$JOINT/$MIL/$PSC
RECIPES="sft-no-thinking-lr5e-5 sft-no-thinking-lr1e-4 sft-no-thinking-lr3e-4"
STEPS="500 1000 1500 2000 2500 3000"

ids=""
train_dep=""
train=""
sel_dep=""
selection=""
for dataset in chexpertplus mimic rexgradient; do
  j=$(s --cpus-per-task=8 --mem=96G -- labrag build-prompts --experiment train --dataset $dataset --section $JOINT --condition labrag --prompt $PSC --predictions $MI --devices --incidentals)
  ids+=" prompts.train.$dataset $j"
  train_dep+=":$j"
  train+=" train/$dataset/$JOINT/$MIL/$PSC"
done
for dataset in mimic rexgradient; do
  j=$(s --cpus-per-task=8 -- labrag build-prompts --experiment selection --dataset $dataset --section $JOINT --condition labrag --prompt $PSC --predictions $MI --devices --incidentals)
  ids+=" prompts.selection.$dataset $j"
  sel_dep+=":$j"
  selection+=" selection/$dataset/$JOINT/$MIL/$PSC"
done
# run <dependency> <name> [generate args]: one generate (both datasets) + RaTEScore
run() {
  local dep=$1 name=$2 g e gens=""
  shift 2
  for p in $selection; do gens+=" $p/$name.$SAMPLING/$SET"; done
  g=$(s -d afterok$dep --gres=gpu:1 -- labrag generate --prompts$selection --set $SET --model $MODEL --sampling $SAMPLING "$@")
  e=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  ids+=" $name $g $e"
}
for recipe in $RECIPES; do
  t=$(s -d afterok$train_dep --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $recipe)
  ids+=" tune.$recipe $t"
  for step in $STEPS; do
    run "$sel_dep:$t" $MODEL.$recipe-step$step --adapter $ADAPTERS/$MODEL.$recipe/checkpoints/$step
  done
done
echo "$ids"
