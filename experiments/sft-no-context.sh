#!/usr/bin/env bash
# SFT with thinking off on no-context prompts (image, indication, prior report; no
# examples, no labels): does SFT itself lower val RaTEScore, or only with labrag's
# context (sft-lr.sh)? The sft-lr.sh recipe at lr 1e-4 on the same 24,000 train
# studies, each checkpoint (every 500 steps) generated on the selection set with the
# thinking-off sampler and scored by RaTEScore; step 0 = the frozen model on the same
# no-context selection prompts. Everything on kg35-nvl01.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=qwen3.5-27b-vision
SAMPLING=qwen3.5-no-thinking-no-penalty
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
PNO=joint-no-context-negatives-indication-prior-changes-image
ADAPTERS=adapters/train/$POOL/$JOINT/no-context/$PNO
RECIPE=sft-no-thinking-lr1e-4
STEPS="500 1000 1500 2000 2500 3000"

ids=""
train_dep=""
train=""
sel_dep=""
selection=""
for dataset in chexpertplus mimic rexgradient; do
  j=$(s --cpus-per-task=8 --mem=96G -- labrag build-prompts --experiment train --dataset $dataset --section $JOINT --condition no-context --prompt $PNO)
  ids+=" prompts.train.$dataset $j"
  train_dep+=":$j"
  train+=" train/$dataset/$JOINT/no-context/$PNO"
done
for dataset in mimic rexgradient; do
  j=$(s --cpus-per-task=8 -- labrag build-prompts --experiment selection --dataset $dataset --section $JOINT --condition no-context --prompt $PNO)
  ids+=" prompts.selection.$dataset $j"
  sel_dep+=":$j"
  selection+=" selection/$dataset/$JOINT/no-context/$PNO"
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
run "$sel_dep" $MODEL
t=$(s -d afterok$train_dep --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $RECIPE)
ids+=" tune.$RECIPE $t"
for step in $STEPS; do
  run "$sel_dep:$t" $MODEL.$RECIPE-step$step --adapter $ADAPTERS/$MODEL.$RECIPE/checkpoints/$step
done
echo "$ids"
