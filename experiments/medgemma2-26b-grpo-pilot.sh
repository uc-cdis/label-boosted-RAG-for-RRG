#!/usr/bin/env bash
# MedGemma 2 26B-A4B GRPO pilot (configs/tuning.yaml medgemma2-26b-grpo-pilot), labrag
# arm: does GRPO on labrag prompts beat frozen labrag? CXRMate-2's reward, from the
# frozen model, LoRA on attention + the dense MLP, lr 3e-5, 8,000 train studies = 6,000
# steps on one node's 4 GPUs (~14 h, the smoke's ~100 s per 12-step round). Every
# 1,000th step's checkpoint (of the 500-step ones) generated on the selection set (MIMIC
# + ReXGradient, 400 each), scored by RaTEScore and GREEN, card sampling (seed 1).
# Step 0 = the frozen model with card sampling, medgemma2-sampling-val.sh. The
# no-context and retrieval-only arms (the same recipe) run only if this one beats
# frozen. Prompts exist. Any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-card
RECIPE=medgemma2-26b-grpo-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image
STEPS="1000 2000 3000 4000 5000 6000"

train="" prompts=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
for dataset in mimic rexgradient; do prompts+=" selection/$dataset/$JOINT/$LB"; done
t=$(s --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $RECIPE)
ids="train $t"
for step in $STEPS; do
  name=$MODEL.$RECIPE-step$step
  gens=""
  for p in $prompts; do gens+=" $p/$name.$SAMPLING/$SET"; done
  g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$LB/$MODEL.$RECIPE/checkpoints/$step)
  r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" step$step $g $r $e"
done
echo "$ids"
