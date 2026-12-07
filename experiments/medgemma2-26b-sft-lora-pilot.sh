#!/usr/bin/env bash
# MedGemma 2 26B-A4B LoRA SFT pilot (configs/tuning.yaml medgemma2-26b-sft-lora-pilot):
# does labrag's context help a tuned VLM, on the best frozen MedGemma? LoRA on
# attention + the dense MLP, lr 1e-4, on the CXRMate-2 pilot's 67,784 train studies,
# the same for both arms; 4 GPUs per arm, one DDP run over 2 nodes x one rail's NVLink
# pair (rail 0 labrag, rail 1 no-context: both arms fit on the same 2 nodes). Each
# checkpoint (each quarter: 4237 ... 16946) generated on the selection set (MIMIC +
# ReXGradient, 400 each) with the arm's own prompts, scored by RaTEScore and GREEN,
# card sampling (seed 1). Step 0 = the frozen model with card sampling,
# medgemma2-sampling-val.sh. Prompts exist. Any nodes (weights on all four).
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
NC=no-context/joint-no-context-negatives-indication-prior-changes-image
STEPS="4237 8474 12711 16946"

ids=""
rail=0
for item in labrag=$LB no-context=$NC; do
  cond=${item%%=*} dir=${item#*=}
  train="" prompts=""
  for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$dir"; done
  for dataset in mimic rexgradient; do prompts+=" selection/$dataset/$JOINT/$dir"; done
  t=$(s -N2 --ntasks-per-node=1 --gres=gpu:h200_rail$rail:2 --cpus-per-task=144 --mem=256G -- labrag tune --prompts$train --config $RECIPE)
  ids+=" $cond.train $t"
  for step in $STEPS; do
    name=$MODEL.$RECIPE-step$step
    gens=""
    for p in $prompts; do gens+=" $p/$name.$SAMPLING/$SET"; done
    g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $SAMPLING --adapter adapters/train/$POOL/$JOINT/$dir/$MODEL.$RECIPE/checkpoints/$step)
    r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
    e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
    ids+=" $cond.step$step $g $r $e"
  done
  rail=1
done
echo "$ids"
