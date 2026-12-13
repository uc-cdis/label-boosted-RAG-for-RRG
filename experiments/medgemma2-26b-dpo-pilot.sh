#!/usr/bin/env bash
# MedGemma 2 26B-A4B DPO pilot (configs/tuning.yaml medgemma2-26b-dpo-pilot), labrag
# arm: can preference pairs of the frozen model's own reports teach it to drop a wrong
# shown label and keep a correct one, instead of copying the labels?
# 1. Prompts for 4,000 train patients per dataset (build-prompts train-sample): labrag,
#    labrag-drop-fp (the shown labels without the wrong ones) and labrag-drop-tp
#    (without the correct ones); CPU.
# 2. The frozen model's reports for each, card sampling, seeds 1 and 2 (6 jobs, 1 GPU).
# 3. Pairs (the pairs stage: labels each report, balanced wrong/correct pairs; 1 GPU).
# 4. DPO on one node's 4 GPUs, 600 steps (~2 h, rough), a checkpoint every 150.
# 5. Each checkpoint generated on the selection set (MIMIC + ReXGradient, 400 each),
#    card sampling (seed 1), scored by RaTEScore and GREEN.
# Read against frozen labrag card (step 0, medgemma2-sampling-val.sh) with
# temp/label-reward-check/check.py (kept-correct, kept-wrong, recovered) and the
# scores. The no-context and retrieval-only arms only if this one beats frozen. Any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-card
CANDIDATES="medgemma2-card medgemma2-card-seed2"
RECIPE=medgemma2-26b-dpo-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
NAME=$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image
LB=labrag.$NAME/$PSC
PAIRS=pairs/train-sample/$POOL/$JOINT/$LB/$MODEL.${CANDIDATES// /+}
ADAPTER=adapters/train-sample/$POOL/$JOINT/$LB/$MODEL.$RECIPE
STEPS="150 300 450 600"

ids=""
declare -A prompt_dep
for condition in labrag labrag-drop-fp labrag-drop-tp; do
  dep=""
  for dataset in chexpertplus mimic rexgradient; do
    j=$(s --cpus-per-task=8 --mem=96G -- labrag build-prompts --experiment train-sample --dataset $dataset --section $JOINT --condition $condition --prompt $PSC --predictions $MI --devices --incidentals)
    ids+=" prompts.$condition.$dataset $j"
    dep+=":$j"
  done
  prompt_dep[$condition]=$dep
done

gen_dep=""
labrag_prompts=""
for dataset in chexpertplus mimic rexgradient; do labrag_prompts+=" train-sample/$dataset/$JOINT/$LB"; done
for condition in labrag labrag-drop-fp labrag-drop-tp; do
  prompts=""
  for dataset in chexpertplus mimic rexgradient; do prompts+=" train-sample/$dataset/$JOINT/$condition.$NAME/$PSC"; done
  for sampling in $CANDIDATES; do
    g=$(s -d afterok${prompt_dep[$condition]} --gres=gpu:1 -- labrag generate --prompts$prompts --set train --model $MODEL --sampling $sampling)
    ids+=" gen.$condition.$sampling $g"
    gen_dep+=":$g"
  done
done

p=$(s -d afterok$gen_dep --gres=gpu:1 --cpus-per-task=16 --mem=128G -- labrag pairs --prompts$labrag_prompts --model $MODEL --sampling $CANDIDATES)
t=$(s -d afterok:$p --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --pairs $PAIRS --config $RECIPE)
ids+=" pairs $p train $t"

selection=""
for dataset in mimic rexgradient; do selection+=" selection/$dataset/$JOINT/$LB"; done
for step in $STEPS; do
  gens=""
  for q in $selection; do gens+=" $q/$MODEL.$RECIPE-step$step.$SAMPLING/$SET"; done
  g=$(s -d afterok:$t --gres=gpu:1 -- labrag generate --prompts$selection --set $SET --model $MODEL --sampling $SAMPLING --adapter $ADAPTER/checkpoints/$step)
  r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" step$step $g $r $e"
done
echo "$ids"
