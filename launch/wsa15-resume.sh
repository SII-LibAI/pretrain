#!/usr/bin/env bash
set -euo pipefail

export RESUME_CONFIG="${RESUME_CONFIG:-/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/outputs/wsa1_5_midtrain_from-humanwam/2026_12_15_16_59_59/checkpoints/020000/pretrained_model/train_config.json}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/wsa_1_5_midtrain.sh" "$@"
