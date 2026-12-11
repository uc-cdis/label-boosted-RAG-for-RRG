#!/usr/bin/env bash
# MedGemma 2 26B-A4B GRPO, no-context arm (configs/tuning.yaml medgemma2-26b-grpo-2k):
# is the labrag GRPO pilot's gain specific to the labrag context? The pilot's recipe cut
# at 2,000 steps, on the no-context prompts: the same studies in the same order as the
# pilot's first 2,000 steps (one node's 4 GPUs). Checkpoints 1000 and 2000 (the pilot's
# scored ones) generated on the selection set (MIMIC + ReXGradient, 400 each), scored by
# RaTEScore and GREEN, card sampling (seed 1). Read against the frozen no-context card
# run (medgemma2-sampling-val.sh) and the labrag pilot at the same steps
# (medgemma2-26b-grpo-pilot.sh). Prompts exist. Any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-card
RECIPE=medgemma2-26b-grpo-2k
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
NC=no-context/joint-no-context-negatives-indication-prior-changes-image
STEPS="1000 2000"

train="" prompts=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$NC"; done
for dataset in mimic rexgradient; do prompts+=" selection/$dataset/$JOINT/$NC"; done
t=$(s --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $RECIPE)
ids="train $t"
for step in $STEPS; do
  name=$MODEL.$RECIPE-step$step
  gens=""
  for p in $prompts; do gens+=" $p/$name.$SAMPLING/$SET"; done
  g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$NC/$MODEL.$RECIPE/checkpoints/$step)
  r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" step$step $g $r $e"
done
echo "$ids"
