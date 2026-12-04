#!/usr/bin/env bash
# medgemma2-26b-test.sh with the model card's sampling (medgemma2-card, 3 seeds, as
# the Qwen core) instead of greedy: every LLM cell of core-test.sh on its test prompts
# with frozen MedGemma 2 26B-A4B (thinking off, the image at 1,120 tokens), generate +
# evaluate (full suite) per seed, one compare per dataset pooling each cell's seeds.
# Prompts exist (core-test.sh) except MIMIC labrag-shuffled, so that cell is RexG
# only. The templates are model-free: their existing scores are shown, not rerun. GPU
# jobs on rail-1 GPUs (2-3) only, any node.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=test
MODEL=medgemma-2-26b-a4b-vision
SAMPLING="medgemma2-card medgemma2-card-seed2 medgemma2-card-seed3"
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
  # cell <name> <prompt dir>: generate + evaluate per seed; NAME=run,run,run
  cell() {
    local runs="" gen g e
    for sampling in $SAMPLING; do
      gen=$F/$2/$MODEL.$sampling/$SET
      g=$(s --gres=gpu:h200_rail1:1 -- labrag generate --prompts $F/$2 --set $SET --model $MODEL --sampling $sampling)
      e=$(s -d afterok:$g --gres=gpu:h200_rail1:1 -- labrag evaluate --generations $gen)
      ids+=" $dataset $1 $sampling $g $e"
      dep+=":$e"
      runs+=",$gen"
    done
    cells+="$1=${runs#,} "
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
  cmp=$(s -d afterok$dep -- labrag compare --generations $cells --out $F/medgemma-2-26b-a4b.card.core/$SET)
  ids+=" $dataset compare $cmp"
done
echo "$ids"
