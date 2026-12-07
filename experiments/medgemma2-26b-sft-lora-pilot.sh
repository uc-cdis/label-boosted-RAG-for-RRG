#!/usr/bin/env bash
# MedGemma 2 26B-A4B LoRA SFT pilot (configs/tuning.yaml medgemma2-26b-sft-lora-pilot),
# labrag arm: does SFT on labrag prompts beat the frozen model? LoRA on attention + the
# dense MLP, lr 1e-4, on the CXRMate-2 pilot's 67,784 train studies; 4 GPUs, one DDP
# run over kg35-nvl01 + kg35-nvl04 (rail 0's NVLink pair on each, Steven). Each
# checkpoint (each quarter: 4237 ... 16946) generated on the selection set (MIMIC +
# ReXGradient, 400 each), scored by RaTEScore and GREEN, card sampling (seed 1).
# Step 0 = the frozen model with card sampling, medgemma2-sampling-val.sh. The
# no-context arm (the same recipe on no-context prompts) runs only if this one beats
# frozen (Steven 2026-12-07). Prompts exist. Generate/evaluate on any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-card
RECIPE=medgemma2-26b-sft-lora-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image
STEPS="4237 8474 12711 16946"

train="" prompts=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
for dataset in mimic rexgradient; do prompts+=" selection/$dataset/$JOINT/$LB"; done
t=$(s -N2 -w kg35-nvl01,kg35-nvl04 --ntasks-per-node=1 --gres=gpu:h200_rail0:2 --cpus-per-task=144 --mem=256G -- labrag tune --prompts$train --config $RECIPE)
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
