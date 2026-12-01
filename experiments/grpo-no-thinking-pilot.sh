#!/usr/bin/env bash
# GRPO with thinking off, labrag pilot (configs/tuning.yaml grpo-no-thinking-pilot):
# 8,000 of the labrag core cell's train studies, 6,000 steps on 4 GPUs (~22 h), then
# each checkpoint (every 1,000 steps) generated on the selection set with the
# thinking-off sampler and scored by RaTEScore (CXRMate-2's monitor) and GREEN. Step 0
# = the frozen model (no-thinking-selection.sh, sft-green.sh). Prompts exist (SKIP).
# Everything on kg35-nvl01, whose live log shows the per-step train rewards.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes -w kg35-nvl01 "$@"; }
SET=val
MODEL=qwen3.5-27b-vision
SAMPLING=qwen3.5-no-thinking-no-penalty
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image
RECIPE=grpo-no-thinking-pilot
ADAPTER=adapters/train/$POOL/$JOINT/$MIL/$PSC/$MODEL.$RECIPE
STEPS="1000 2000 3000 4000 5000 6000"

ids=""
train_dep=""
train=""
sel_dep=""
selection=""
for dataset in chexpertplus mimic rexgradient; do
  j=$(s --cpus-per-task=8 --mem=96G -- labrag build-prompts --experiment train --dataset $dataset --section $JOINT --condition labrag --prompt $PSC --predictions $MI --devices --incidentals)
  ids+=" prompts.train.$dataset $j"
  train_dep+=":$j"
  train+=" train/$dataset/$JOINT/$MIL/$PSC"
done
for dataset in mimic rexgradient; do
  j=$(s --cpus-per-task=8 -- labrag build-prompts --experiment selection --dataset $dataset --section $JOINT --condition labrag --prompt $PSC --predictions $MI --devices --incidentals)
  ids+=" prompts.selection.$dataset $j"
  sel_dep+=":$j"
  selection+=" selection/$dataset/$JOINT/$MIL/$PSC"
done
t=$(s -d afterok$train_dep --gres=gpu:4 --cpus-per-task=144 --mem=512G -- labrag tune --prompts$train --config $RECIPE)
ids+=" tune $t"
for step in $STEPS; do
  name=$MODEL.$RECIPE-step$step
  gens=""
  for p in $selection; do gens+=" $p/$name.$SAMPLING/$SET"; done
  g=$(s -d afterok$sel_dep:$t --gres=gpu:1 -- labrag generate --prompts$selection --set $SET --model $MODEL --sampling $SAMPLING --adapter $ADAPTER/checkpoints/$step)
  r=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
  e=$(s -d afterok:$g --gres=gpu:1 --cpus-per-task=16 -- labrag evaluate --metric green --generations$gens)
  ids+=" $name $g $r $e"
done
echo "$ids"
