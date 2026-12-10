#!/usr/bin/env bash
# MedGemma 2 26B-A4B tower LoRA SFT smoke (configs/tuning.yaml
# medgemma2-26b-sft-lora-tower-smoke: medgemma2-26b-sft-lora-smoke with the LoRA also on
# the vision tower's encoder and the connector) on 2 GPUs (one NVLink pair): 32 labrag
# train studies, 8 steps, a checkpoint every 4; then vLLM serves the last adapter (merged
# into the weights, generate's path for tower adapters) on the MIMIC selection prompts
# (not scored). Does the tower's backward fit, how long is a step, does the merge serve.
# Prompts exist. Any node (weights on all four).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-greedy
RECIPE=medgemma2-26b-sft-lora-tower-smoke
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image

train=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
t=$(s --gres=gpu:h200_rail0:2 --cpus-per-task=72 --mem=256G -- labrag tune --prompts$train --config $RECIPE)
g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts selection/mimic/$JOINT/$LB --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$LB/$MODEL.$RECIPE/checkpoints/8)
echo "train $t generate $g"
