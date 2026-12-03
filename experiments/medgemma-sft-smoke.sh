#!/usr/bin/env bash
# MedGemma 1.5 4B SFT smoke, full (configs/tuning.yaml medgemma-sft-smoke, the pilot's
# path) and LoRA (medgemma-sft-lora-smoke) at once, each on 2 GPUs (one NVLink pair,
# as each pilot arm: rail 0 full, rail 1 LoRA): 32 labrag train studies, 8 steps, a
# checkpoint every 4; then vLLM serves each last checkpoint on the MIMIC selection
# prompts (not scored). Does Gemma 3 train in the trainer image, does vLLM serve a full
# checkpoint and a LoRA adapter, how long is a step. Prompts exist. Everything on
# kg35-nvl01.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=medgemma-1.5-4b-vision
SAMPLING=medgemma-greedy
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image

ids=""
train=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
rail=0
for recipe in medgemma-sft-smoke medgemma-sft-lora-smoke; do
  t=$(s --gres=gpu:h200_rail$rail:2 --cpus-per-task=72 --mem=256G -- labrag tune --prompts$train --config $recipe)
  g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts selection/mimic/$JOINT/$LB --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$LB/$MODEL.$recipe/checkpoints/8)
  ids+=" $recipe $t $g"
  rail=1
done
echo "$ids"
