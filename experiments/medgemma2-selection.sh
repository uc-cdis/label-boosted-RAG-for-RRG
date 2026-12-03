#!/usr/bin/env bash
# Frozen MedGemma 2 (E4B and 26B-A4B; greedy, thinking off, the image at 1,120 tokens)
# on the checkpoint-selection set (400 val studies each, MIMIC + ReXGradient), labrag
# and no-context prompts, scored by RaTEScore and GREEN: the same run as
# medgemma-selection.sh (MedGemma 1.5), to compare the generations and pick a model to
# tune. Prompts exist. Any node (weights on all four).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
SAMPLING=medgemma2-greedy
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image
NC=no-context/joint-no-context-negatives-indication-prior-changes-image

ids=""
for model in medgemma-2-e4b-vision medgemma-2-26b-a4b-vision; do
  prompts=""
  gens=""
  for dir in $LB $NC; do
    for dataset in mimic rexgradient; do
      prompts+=" selection/$dataset/$JOINT/$dir"
      gens+=" selection/$dataset/$JOINT/$dir/$model.$SAMPLING/$SET"
    done
  done
  g=$(s --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $model --sampling $SAMPLING)
  r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" $model generate $g ratescore $r green $e"
done
echo "$ids"
