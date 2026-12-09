#!/usr/bin/env bash
# MedGemma 2 26B-A4B tower LoRA SFT pilot (configs/tuning.yaml
# medgemma2-26b-sft-lora-tower-pilot), no-context arm: medgemma2-26b-sft-lora-pilot-no-
# context.sh (the recipe control, whose LM-only LoRA fell below frozen) with the LoRA
# also on the vision tower's encoder and the connector. Does adapting the image side
# lift the tuned model over frozen without labrag's context (Steven 2026-12-09)? The LM
# pilot's studies (the same seeded draw), lr and steps; 4 GPUs as the LM pilot, but on
# one node, kg35-nvl01 (both NVLink pairs; no rail's pair was free on two nodes, Steven
# 2026-12-09): the same global batch, so the same 16,946 steps. Each checkpoint (each
# quarter: 4237 ... 16946) generated on the selection set (MIMIC + ReXGradient, 400
# each) with no-context prompts, scored by RaTEScore and GREEN, card sampling (seed 1).
# Step 0 = the frozen model's no-context prompts with card sampling,
# medgemma2-sampling-val.sh. Prompts exist. Generate/evaluate on any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-card
RECIPE=medgemma2-26b-sft-lora-tower-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
NC=no-context/joint-no-context-negatives-indication-prior-changes-image
STEPS="4237 8474 12711 16946"

train="" prompts=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$NC"; done
for dataset in mimic rexgradient; do prompts+=" selection/$dataset/$JOINT/$NC"; done
t=$(s -w kg35-nvl01 --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $RECIPE)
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
