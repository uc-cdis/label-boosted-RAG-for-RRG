#!/usr/bin/env bash
# Frozen MedGemma 2 26B-A4B: greedy (medgemma2-greedy, the test run's) vs its model
# card's sampling (medgemma2-card, 3 seeds) on the checkpoint-selection set (400 val
# studies each, MIMIC + ReXGradient), no-context, retrieval-only and labrag prompts,
# the full metric suite, one compare per dataset (card cells pool their seeds).
# Greedy no-context/labrag generations exist (medgemma2-selection.sh): skipped, only
# their missing metrics are scored. Any node (weights on all four).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=medgemma-2-26b-a4b-vision
CARD="medgemma2-card medgemma2-card-seed2 medgemma2-card-seed3"
JOINT=findings+impression
MIL=labrag.chexpertplus-mimic-rexgradient.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PNO=joint-no-context-negatives-indication-prior-changes-image
PNC=joint-naive-negatives-indication-prior-changes-image
PSC=joint-simple-negatives-indication-prior-changes-image
declare -A DIR=(
  [no-context]=no-context/$PNO
  [retrieval-only]=retrieval-only/$PNC
  [labrag]=$MIL/$PSC
)

ids=""
dep=""
prompts=""
for dataset in mimic rexgradient; do
  j=$(s --cpus-per-task=8 -- labrag build-prompts --experiment selection --dataset $dataset --section $JOINT --condition retrieval-only --prompt $PNC)
  ids+=" prompts.$dataset $j"
  dep+=":$j"
  for c in no-context retrieval-only labrag; do
    prompts+=" selection/$dataset/$JOINT/${DIR[$c]}"
  done
done

evals=""
for sampling in medgemma2-greedy $CARD; do
  gens=""
  for p in $prompts; do gens+=" $p/$MODEL.$sampling/$SET"; done
  g=$(s -d afterok$dep --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $sampling)
  e=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --generations$gens)
  ids+=" $sampling generate $g evaluate $e"
  evals+=":$e"
done

for dataset in mimic rexgradient; do
  F=selection/$dataset/$JOINT
  cells=""
  for c in no-context retrieval-only labrag; do
    cells+="$c.greedy=$F/${DIR[$c]}/$MODEL.medgemma2-greedy/$SET "
    runs=""
    for sampling in $CARD; do runs+=",$F/${DIR[$c]}/$MODEL.$sampling/$SET"; done
    cells+="$c.card=${runs#,} "
  done
  cmp=$(s -d afterok$evals -- labrag compare --generations $cells --out $F/medgemma-2-26b-a4b.sampling/$SET)
  ids+=" $dataset compare $cmp"
done
echo "$ids"
