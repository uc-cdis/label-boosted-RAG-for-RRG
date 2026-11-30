#!/usr/bin/env bash
# Frozen labrag with thinking off on the checkpoint-selection set (build-prompts'
# selection experiment, 400 val patients per dataset, one study each), scored by
# RaTEScore: the step-0 baseline for thinking-off SFT checkpoints, and the frozen
# non-thinking control next to the frozen thinking cell (grpo-pilot-selection.sh).
# Sampler = the GRPO thinking sampler with enable_thinking false.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SET=val
MODEL=qwen3.5-27b-vision
SAMPLING=qwen3.5-no-thinking-no-penalty
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MI=$POOL/raddino.ft-attn-seed1/findings-impression/chexbert14.devices.incidentals.mc
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
PSC=joint-simple-negatives-indication-prior-changes-image

ids=""
dep=""
prompts=""
gens=""
for dataset in mimic rexgradient; do
  j=$(s --cpus-per-task=8 -- labrag build-prompts --experiment selection --dataset $dataset --section $JOINT --condition labrag --prompt $PSC --predictions $MI --devices --incidentals)
  ids+=" prompts.$dataset $j"
  dep+=":$j"
  prompts+=" selection/$dataset/$JOINT/$MIL/$PSC"
  gens+=" selection/$dataset/$JOINT/$MIL/$PSC/$MODEL.$SAMPLING/$SET"
done
g=$(s -d afterok$dep --gres=gpu:1 -- labrag generate --prompts$prompts --set $SET --model $MODEL --sampling $SAMPLING)
e=$(s -d afterok:$g --gres=gpu:1 -- labrag evaluate --metric ratescore --generations$gens)
ids+=" generate $g evaluate $e"
echo "$ids"
