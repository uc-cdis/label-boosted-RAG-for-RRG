#!/usr/bin/env bash
# MedGemma 2 26B-A4B LoRA SFT pilot's checkpoints (medgemma2-26b-sft-lora-pilot.sh,
# labrag arm) decoded greedily: does card sampling (temperature 1) cost the tuned model
# what it didn't cost the frozen one? Each checkpoint generated on the selection set
# (MIMIC + ReXGradient, 400 each) with medgemma2-greedy, scored by RaTEScore and GREEN.
# Step 0 = the frozen model with medgemma2-greedy (medgemma2-selection.sh). Adapters
# exist. Any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-greedy
RECIPE=medgemma2-26b-sft-lora-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image
STEPS="4237 8474 12711 16946"

prompts=""
for dataset in mimic rexgradient; do prompts+=" selection/$dataset/$JOINT/$LB"; done
ids=""
for step in $STEPS; do
  name=$MODEL.$RECIPE-step$step
  gens=""
  for p in $prompts; do gens+=" $p/$name.$SAMPLING/$SET"; done
  g=$(s --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$LB/$MODEL.$RECIPE/checkpoints/$step)
  r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" step$step $g $r $e"
done
echo "$ids"
