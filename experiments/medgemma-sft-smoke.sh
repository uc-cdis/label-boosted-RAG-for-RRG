#!/usr/bin/env bash
# MedGemma 1.5 4B SFT smoke (configs/tuning.yaml medgemma-sft-smoke): the trainer on
# 32 labrag train studies, 2 GPUs (one NVLink pair, as each pilot arm), 8 steps, a
# checkpoint every 4; then vLLM serves the last checkpoint on the MIMIC selection
# prompts (not scored). Does Gemma 3 train in the trainer image, does vLLM load its
# adapter, how long is a step. Prompts exist. Everything on kg35-nvl01.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=medgemma-1.5-4b-vision
SAMPLING=medgemma-greedy
RECIPE=medgemma-sft-smoke
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image

train=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
t=$(s --gres=gpu:h200_rail0:2 --cpus-per-task=72 --mem=256G -- labrag tune --prompts$train --config $RECIPE)
g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts selection/mimic/$JOINT/$LB --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$LB/$MODEL.$RECIPE/checkpoints/8)
echo "tune $t generate $g"
