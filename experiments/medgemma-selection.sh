#!/usr/bin/env bash
# Frozen MedGemma 1.5 4B (greedy, the image at 896) on the checkpoint-selection set
# (400 val studies each, MIMIC + ReXGradient), labrag and no-context prompts, scored by
# RaTEScore and GREEN: step 0 of the MedGemma SFT pilot (medgemma-sft-pilot.sh) and
# the frozen labrag - no-context gap for this model. Prompts exist. Everything on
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
NC=no-context/joint-no-context-negatives-indication-prior-changes-image

ids=""
prompts=""
gens=""
for dir in $LB $NC; do
  for dataset in mimic rexgradient; do
    prompts+=" selection/$dataset/$JOINT/$dir"
    gens+=" selection/$dataset/$JOINT/$dir/$MODEL.$SAMPLING/$SET"
  done
done
g=$(s --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $SAMPLING)
r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
ids+=" generate $g ratescore $r green $e"
echo "$ids"
