#!/usr/bin/env bash
# The core experiment (core-test.sh) on TEST with frozen MedGemma 2 26B-A4B (greedy,
# thinking off, the image at 1,120 tokens; medgemma2-selection.sh picked it): every
# LLM cell of core-test.sh on its prompts, one greedy run per cell, the full metric
# suite, one compare per dataset. Prompts exist (core-test.sh) except MIMIC
# labrag-shuffled (not built yet), so that cell is RexG only. The templates are
# model-free: their existing scores are shown in the compare, not rerun. All jobs on
# kg35-nvl01.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=test
MODEL=medgemma-2-26b-a4b-vision
SAMPLING=medgemma2-greedy
JOINT=findings+impression
MIL=labrag.chexpertplus-mimic-rexgradient.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc
SHL=labrag-shuffled.chexpertplus-mimic-rexgradient.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc
ORL=labrag-oracle.chexbert14.devices.incidentals
PNO=joint-no-context-negatives-indication-prior-changes-image
PNC=joint-naive-negatives-indication-prior-changes-image
PLO=joint-labels-only-negatives-indication-prior-changes-image
PSC=joint-simple-negatives-indication-prior-changes-image

ids=""
for dataset in mimic rexgradient; do
  F=$SET/$dataset/$JOINT
  dep=""
  cells=""
  # cell <name> <prompt dir>: generate + evaluate
  cell() {
    local gen=$F/$2/$MODEL.$SAMPLING/$SET g e
    g=$(s --gres=gpu:1 -- labrag generate --prompts $F/$2 --set $SET --model $MODEL --sampling $SAMPLING)
    e=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --generations $gen)
    ids+=" $dataset $1 $g $e"
    dep+=":$e"
    cells+="$1=$gen "
  }
  cell no-context no-context/$PNO
  cell retrieval-only retrieval-only/$PNC
  cell filter-only $MIL.devices.incidentals/$PNC
  cell labels-only $MIL.devices.incidentals/$PLO
  cell labrag $MIL.devices.incidentals/$PSC
  if [ $dataset = rexgradient ]; then
    cell labrag-shuffled $SHL.devices.incidentals/$PSC
  fi
  cell oracle $ORL/$PSC
  cell labrag-chexbert14 $MIL/$PSC
  cell labrag-devices $MIL.devices/$PSC
  if [ $dataset = mimic ]; then
    cell retrieval-only.same-reader retrieval-only.same-reader/$PNC
    cell labrag.same-reader $MIL.devices.incidentals.same-reader/$PSC
  fi
  cells+="template=$F/$MIL.devices.incidentals/$PSC/template/$SET "
  cells+="template-oracle=$F/$ORL/$PSC/template/$SET "
  cmp=$(s -d afterok$dep -- labrag compare --generations $cells --out $F/medgemma-2-26b-a4b.core/$SET)
  ids+=" $dataset compare $cmp"
done
echo "$ids"
