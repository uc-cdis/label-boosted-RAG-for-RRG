#!/usr/bin/env bash
# GREEN on the frozen model (step 0) and the step-3000 SFT checkpoint, labrag and
# no-context prompts, MIMIC and ReXGradient selection sets: is SFT's RaTEScore drop
# (sft-lr.sh, sft-no-context.sh; mostly recall) also a drop in GREEN, which counts
# missing findings? Generations exist; one evaluate job (GREEN only) per cell, both
# datasets. Everything on kg35-nvl01.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable -w kg35-nvl01 "$@"; }
SET=val
MODEL=qwen3.5-27b-vision
SAMPLING=qwen3.5-no-thinking-no-penalty
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
LB=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals/joint-simple-negatives-indication-prior-changes-image
NC=no-context/joint-no-context-negatives-indication-prior-changes-image
RECIPE=sft-no-thinking-lr1e-4

ids=""
for item in labrag=$LB no-context=$NC; do
  cond=${item%%=*} dir=${item#*=}
  for name in $MODEL $MODEL.$RECIPE-step3000; do
    gens=""
    for dataset in mimic rexgradient; do
      gens+=" selection/$dataset/$JOINT/$dir/$name.$SAMPLING/$SET"
    done
    e=$(s --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
    ids+=" $cond.$name $e"
  done
done
echo "$ids"
