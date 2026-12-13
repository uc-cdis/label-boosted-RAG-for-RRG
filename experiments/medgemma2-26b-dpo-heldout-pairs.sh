#!/usr/bin/env bash
# Held-out pairs for the MedGemma 2 26B-A4B DPO pilot (medgemma2-26b-dpo-pilot.sh):
# the pilot's pair pipeline on 1,000 other train patients per dataset (build-prompts
# train-heldout: none of train-sample's patients), so its adapter can be scored on
# pairs it never trained on, wrong and correct pairs apart.
# 1. Prompts: labrag, labrag-drop-fp, labrag-drop-tp per dataset; CPU.
# 2. The frozen model's reports for each, card sampling, seeds 1 and 2 (6 jobs, 1 GPU).
# 3. Pairs (the pairs stage, as the pilot's; 1 GPU).
# The adapter's scores on them: temp/pair-rank-check (not part of this script). Any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
MODEL=medgemma-2-26b-a4b-vision
CANDIDATES="medgemma2-card medgemma2-card-seed2"
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
NAME=$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image
LB=labrag.$NAME/$PSC

ids=""
declare -A prompt_dep
for condition in labrag labrag-drop-fp labrag-drop-tp; do
  dep=""
  for dataset in chexpertplus mimic rexgradient; do
    j=$(s --cpus-per-task=8 --mem=96G -- labrag build-prompts --experiment train-heldout --dataset $dataset --section $JOINT --condition $condition --prompt $PSC --predictions $MI --devices --incidentals)
    ids+=" prompts.$condition.$dataset $j"
    dep+=":$j"
  done
  prompt_dep[$condition]=$dep
done

gen_dep=""
labrag_prompts=""
for dataset in chexpertplus mimic rexgradient; do labrag_prompts+=" train-heldout/$dataset/$JOINT/$LB"; done
for condition in labrag labrag-drop-fp labrag-drop-tp; do
  prompts=""
  for dataset in chexpertplus mimic rexgradient; do prompts+=" train-heldout/$dataset/$JOINT/$condition.$NAME/$PSC"; done
  for sampling in $CANDIDATES; do
    g=$(s -d afterok${prompt_dep[$condition]} --gres=gpu:1 -- labrag generate --prompts$prompts --set train --model $MODEL --sampling $sampling)
    ids+=" gen.$condition.$sampling $g"
    gen_dep+=":$g"
  done
done

p=$(s -d afterok$gen_dep --gres=gpu:1 --cpus-per-task=16 --mem=128G -- labrag pairs --prompts$labrag_prompts --model $MODEL --sampling $CANDIDATES)
ids+=" pairs $p"
echo "$ids"
