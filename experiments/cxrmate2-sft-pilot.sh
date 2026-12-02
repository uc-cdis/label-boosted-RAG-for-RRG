#!/usr/bin/env bash
# CXRMate-2 + labrag pilot (configs/baseline-tuning.yaml cxrmate-2-sft-pilot):
# upstream's SFT continued from the released weights on a quarter of our train set
# (67,784 studies, the same for both arms), lr 1e-5, 2 GPUs per arm (one NVLink pair
# each, both arms at once on kg35-nvl01: rail 0 labrag, rail 1 no-context). labrag =
# its labels and retrieved reports as two new sections; no-context = upstream's inputs
# only. Each checkpoint (each half: steps 8473 and 16946 per process) generated on the
# selection set (MIMIC + ReXGradient, 400 each) and scored by RaTEScore and GREEN;
# step 0 = the released model. Prompts exist.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=cxrmate-2
RECIPE=cxrmate-2-sft-pilot
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image
NC=no-context/joint-no-context-negatives-indication-prior-changes-image
STEPS="8473 16946"

# score <name> <job> <generations...>
score() {
  local name=$1 dep=$2
  shift 2
  r=$(s -d afterok:$dep --gres=gpu:1 -- labrag evaluate --metric ratescore --generations "$@")
  e=$(s -d afterok:$dep --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations "$@")
  ids+=" $name.score $r $e"
}

ids=""
# step 0: the released model, upstream's inputs
deps="" gens=""
for dataset in mimic rexgradient; do
  b=$(s --gres=gpu:1 --cpus-per-task=16 --mem=64G -- labrag baseline --model $MODEL --dataset $dataset --set $SET --prompts selection/$dataset/$JOINT/$NC)
  deps+=":$b"
  gens+=" selection/$dataset/$JOINT/baseline/upstream/$MODEL/$SET"
done
ids+=" step0$deps"
score step0 "${deps#:}" $gens

rail=0
for item in labrag=$LB no-context=$NC; do
  cond=${item%%=*} dir=${item#*=}
  train=""
  for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$dir"; done
  t=$(s --gres=gpu:h200_rail$rail:2 --cpus-per-task=72 --mem=384G -- labrag baseline-tune --model $MODEL --prompts$train --config $RECIPE)
  ids+=" $cond.train $t"
  adapter=adapters/train/$POOL/$JOINT/$dir/$MODEL.$RECIPE
  for step in $STEPS; do
    deps="" gens=""
    for dataset in mimic rexgradient; do
      b=$(s -d afterok:$t --gres=gpu:1 --cpus-per-task=16 --mem=64G -- labrag baseline --model $MODEL --dataset $dataset --set $SET --prompts selection/$dataset/$JOINT/$dir --checkpoint $adapter/checkpoints/$step)
      deps+=":$b"
      gens+=" selection/$dataset/$JOINT/$dir/$MODEL.$RECIPE-step$step/$SET"
    done
    ids+=" $cond.step$step$deps"
    score $cond.step$step "${deps#:}" $gens
  done
  rail=1
done
echo "$ids"
