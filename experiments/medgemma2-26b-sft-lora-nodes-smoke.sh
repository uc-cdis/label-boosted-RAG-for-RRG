#!/usr/bin/env bash
# Multi-node SFT smoke (configs/tuning.yaml medgemma2-26b-sft-lora-nodes-smoke, the
# pilot's recipe and layout): 2 nodes x rail 0's NVLink pair = 4 GPUs, one DDP run, 128
# labrag train studies, 32 steps, a checkpoint every 16. Does the run span both nodes,
# does NCCL use the rail's NIC (the log's "NET/IB" lines, NCCL_DEBUG=INFO), how long is
# a step. Prompts exist. On kg35-nvl03 + kg35-nvl04 (Steven).
set -euo pipefail
cd "$(dirname "$0")/.."

RECIPE=medgemma2-26b-sft-lora-nodes-smoke
JOINT=findings+impression
POOL=chexpertplus-mimic-rexgradient
MIL=labrag.$POOL.ft-attn-seed1.findings-impression.chexbert14.devices.incidentals.mc.devices.incidentals
LB=$MIL/joint-simple-negatives-indication-prior-changes-image

train=""
for dataset in chexpertplus mimic rexgradient; do train+=" train/$dataset/$JOINT/$LB"; done
t=$(slurm/submit.sh --parsable -N2 -w kg35-nvl03,kg35-nvl04 --ntasks-per-node=1 --gres=gpu:h200_rail0:2 --cpus-per-task=144 --mem=256G -- labrag tune --prompts$train --config $RECIPE)
echo "train $t"
