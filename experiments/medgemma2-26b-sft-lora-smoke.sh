#!/usr/bin/env bash
# MedGemma 2 26B-A4B LoRA SFT smoke (configs/tuning.yaml medgemma2-26b-sft-lora-smoke,
# the pilot's path) on 2 GPUs (one NVLink pair, as each pilot arm): 32 labrag train
# studies, 8 steps, a checkpoint every 4; then vLLM serves the last adapter on the
# MIMIC selection prompts (not scored). Does Gemma 4's MoE train in the trainer image,
# does vLLM serve the adapter, how long is a step. Prompts exist. Any node (weights on
# all four).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-greedy
RECIPE=medgemma2-26b-sft-lora-smoke
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image

train=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
t=$(s --gres=gpu:h200_rail0:2 --cpus-per-task=72 --mem=256G -- labrag tune --prompts$train --config $RECIPE)
g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts selection/mimic/$JOINT/$LB --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$LB/$MODEL.$RECIPE/checkpoints/8)
echo "train $t generate $g"
