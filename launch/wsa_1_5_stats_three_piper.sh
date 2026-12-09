#!/usr/bin/env bash
set -euo pipefail

# DATA_ROOT=/path/to/active bash launch/wsa_1_5_stats_three_piper.sh
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export PYTHONPATH="$PROJ_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# DATA_ROOT 指向 active 父目录。统计窗口和微调脚本使用相同的三个参数。
DATA_ROOT="$(cd "${DATA_ROOT:?Set DATA_ROOT to the active dataset parent directory}" && pwd)"
ACTION_MODE="${ACTION_MODE:-delta}"
ACTION_CHUNK_SIZE="${ACTION_CHUNK_SIZE:-32}"
ACTION_FRAME_STRIDE="${ACTION_FRAME_STRIDE:-1}"
EXTERNAL_STATS_PATH="${EXTERNAL_STATS_PATH:-$PROJ_ROOT/data/stats/three_piper_active_perception/${ACTION_MODE}_h${ACTION_CHUNK_SIZE}_s${ACTION_FRAME_STRIDE}/stats.json}"

repo_ids="$(bash util_scripts/discover_wsa1_5_datasets.sh "$DATA_ROOT")"
read -ra REPOS <<< "$repo_ids"
export HF_LEROBOT_HOME="$DATA_ROOT"
exec python util_scripts/compute_norm_stats_multi.py \
    --repo_ids "${REPOS[@]}" --action-space unified72 \
    --action_mode "$ACTION_MODE" --chunk_size "$ACTION_CHUNK_SIZE" --stride "$ACTION_FRAME_STRIDE" \
    --num_workers "${STATS_NUM_WORKERS:-8}" --output_file "$EXTERNAL_STATS_PATH"
