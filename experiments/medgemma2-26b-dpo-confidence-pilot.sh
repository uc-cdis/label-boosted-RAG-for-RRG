#!/usr/bin/env bash
# MedGemma 2 26B-A4B DPO pilot on the confidence prompts (configs/tuning.yaml
# medgemma2-26b-dpo-confidence-pilot), labrag arm: medgemma2-26b-dpo-pilot.sh learned
# only "write the shown labels" (which shown label is wrong isn't in the prompt text,
# and the model barely uses the image for it); here each shown label carries the
# classifier's probability (it separates wrong labels from correct ones), and a
# likelihood term on the chosen report.
# 1. Prompts for 4,000 train patients per dataset (build-prompts train-sample, as the
#    plain pilot): labrag, labrag-drop-fp and labrag-drop-tp, --confidence; CPU.
# 2. The frozen model's reports for each, card sampling, seeds 1 and 2 (6 jobs, 1 GPU).
# 3. Pairs (the pairs stage; 1 GPU).
# 4. DPO on one node's 4 GPUs, 600 steps, a checkpoint every 150.
# 5. Selection set (MIMIC + ReXGradient, 400 each), card sampling (seed 1), RaTEScore
#    and GREEN: each checkpoint and the frozen model on the confidence prompts (step 0),
#    and the threshold control: frozen labrag (plain prompt) without the shown labels
#    below probability .5, .6 or .7 (build-prompts --min-probability), what a model that
#    learned "drop low-probability labels" would reach without tuning.
# Read against frozen labrag card (medgemma2-sampling-val.sh) with
# temp/label-reward-check/check.py (kept-correct, kept-wrong, recovered) and the
# scores. The no-context and retrieval-only arms only if this one beats frozen and the
# threshold control. Everything on kg35-nvl01 (live logs).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-card
CANDIDATES="medgemma2-card medgemma2-card-seed2"
RECIPE=medgemma2-26b-dpo-confidence-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
NAME=$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image
CONF="--confidence --prompt $PSC-confidence"
LB=labrag.$NAME.confidence/$PSC-confidence
PAIRS=pairs/train-sample/$POOL/$JOINT/$LB/$MODEL.${CANDIDATES// /+}
ADAPTER=adapters/train-sample/$POOL/$JOINT/$LB/$MODEL.$RECIPE
STEPS="150 300 450 600"
CUTOFFS="50 60 70"
BP="labrag build-prompts --section $JOINT --predictions $MI --devices --incidentals"

ids=""
declare -A prompt_dep
for condition in labrag labrag-drop-fp labrag-drop-tp; do
  dep=""
  for dataset in chexpertplus mimic rexgradient; do
    j=$(s --cpus-per-task=8 --mem=96G -- $BP --experiment train-sample --dataset $dataset --condition $condition $CONF)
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
  for dataset in chexpertplus mimic rexgradient; do prompts+=" train-sample/$dataset/$JOINT/$condition.$NAME.confidence/$PSC-confidence"; done
  for sampling in $CANDIDATES; do
    g=$(s -d afterok${prompt_dep[$condition]} --gres=gpu:1 -- labrag generate --prompts$prompts --set train --model $MODEL --sampling $sampling)
    ids+=" gen.$condition.$sampling $g"
    gen_dep+=":$g"
  done
done

p=$(s -d afterok$gen_dep --gres=gpu:1 --cpus-per-task=16 --mem=128G -- labrag pairs --prompts$labrag_prompts --model $MODEL --sampling $CANDIDATES)
t=$(s -d afterok:$p --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --pairs $PAIRS --config $RECIPE)
ids+=" pairs $p train $t"

# Selection prompts: confidence (the checkpoints and step 0) and the threshold control.
sel_dep=""
selection=""
frozen=""
for dataset in mimic rexgradient; do
  j=$(s --cpus-per-task=8 --mem=96G -- $BP --experiment selection --dataset $dataset --condition labrag $CONF)
  ids+=" prompts.selection.$dataset $j"
  sel_dep+=":$j"
  selection+=" selection/$dataset/$JOINT/$LB"
  frozen+=" selection/$dataset/$JOINT/$LB"
  for cutoff in $CUTOFFS; do
    j=$(s --cpus-per-task=8 --mem=96G -- $BP --experiment selection --dataset $dataset --condition labrag --prompt $PSC --min-probability 0.$cutoff)
    ids+=" prompts.min-p$cutoff.$dataset $j"
    sel_dep+=":$j"
    frozen+=" selection/$dataset/$JOINT/labrag.$NAME.min-p$cutoff/$PSC"
  done
done

# score <generate job> <prompt dirs> <model dir>: RaTEScore and GREEN of its generations
score() {
  local gens=""
  for q in $2; do gens+=" $q/$3/$SET"; done
  r=$(s -d afterok:$1 --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$1 --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" $r $e"
}

g=$(s -d afterok$sel_dep --gres=gpu:1 -- labrag generate --prompts$frozen --set $SET --model $MODEL --sampling $SAMPLING)
ids+=" frozen $g"
score $g "$frozen" $MODEL.$SAMPLING

for step in $STEPS; do
  g=$(s -d afterok:$t$sel_dep --gres=gpu:1 -- labrag generate --prompts$selection --set $SET --model $MODEL --sampling $SAMPLING --adapter $ADAPTER/checkpoints/$step)
  ids+=" step$step $g"
  score $g "$selection" $MODEL.$RECIPE-step$step.$SAMPLING
done
echo "$ids"
