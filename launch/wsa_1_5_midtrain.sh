#!/usr/bin/env bash
set -euo pipefail
export -n DATASET_REPO_ID  # Keep the potentially large list out of child environments.

PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export PYTHONPATH="$PROJ_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_HOME="$CONDA_PREFIX" CUDA_PATH="$CONDA_PREFIX" CUDAToolkit_ROOT="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export HF_LEROBOT_HOME="$PROJ_ROOT/data"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
if [[ ! -v NCCL_NET_PLUGIN && -f /inspire/hdd/global_public/libnccl-net.so ]]; then
    export NCCL_NET_PLUGIN=/inspire/hdd/global_public/libnccl-net.so
fi

if [[ -n "${RESUME_CONFIG:-}" ]]; then
    TRAIN_ARGS=(--config_path="$RESUME_CONFIG" --resume=true)
else
    INIT_CHECKPOINT_PATH="${INIT_CHECKPOINT_PATH:-null}"
    if [[ "$INIT_CHECKPOINT_PATH" == null ]]; then
        INIT_VIDEO_CHECKPOINT="${INIT_VIDEO_CHECKPOINT-/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/human-wam/pretrained/step_040000.pt}"
    fi
    if [[ -n "${INIT_VIDEO_CHECKPOINT:-}" ]]; then
        ACTION_INIT_CHECKPOINT_PATH="${ACTION_INIT_CHECKPOINT_PATH-/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/outputs/wsa1_5_midtrain/2026_11_30_08_55_33/checkpoints/030000/pretrained_model}"
        RGB_VIEW_MODE="${RGB_VIEW_MODE:-multi_view_condition}"
        USE_SUBTASK="${USE_SUBTASK:-true}"
        FRAME_STRIDE="${FRAME_STRIDE:-4}"
        if [[ "$RGB_VIEW_MODE" == single_view ]]; then
            RGB_HEIGHT="${RGB_HEIGHT:-256}"
        fi
        if [[ "$RGB_VIEW_MODE" == single_view || "$RGB_VIEW_MODE" == multi_view_condition ]]; then
            RGB_WIDTH="${RGB_WIDTH:-352}"
        fi
    fi
    RETARGET_STATS_DIR="${RETARGET_STATS_DIR:-/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/stats/midtrain_delta_h32_s3_r1_active}"
    DATA_ROOT="${DATA_ROOT:-/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/data/pre-train}"
    DATASET_REPO_ID="${DATASET_REPO_ID:-}"
    if [[ -z "$DATASET_REPO_ID" ]]; then
        DATASET_REPO_ID="$(bash util_scripts/discover_wsa1_5_datasets.sh "$DATA_ROOT")"
    fi
    export -n DATASET_REPO_ID
    DATASET_CONFIG_PATH="$(mktemp "${TMPDIR:-/tmp}/wsa1_5-datasets.XXXXXX.yaml")"
    printf '%s' "$DATASET_REPO_ID" | python -c '
import json, sys
with open(sys.argv[1], "w", encoding="utf-8") as output:
    json.dump({"dataset": {"repo_id": sys.stdin.read().strip()}}, output)
' "$DATASET_CONFIG_PATH"
    unset DATASET_REPO_ID
    WAN_MODEL_PATH="${WAN_MODEL_PATH:-/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/wan}"
    TRAIN_ARGS=(
        --policy.type=WSA_1_5 --policy.push_to_hub=false
        --policy.enable_action=true
        --policy.init_checkpoint_path="$INIT_CHECKPOINT_PATH"
        --policy.wan_model_path="$WAN_MODEL_PATH" --policy.vae_path="${VAE_PATH:-$WAN_MODEL_PATH/Wan2.2_VAE.pth}"
        --policy.load_text_encoder="${LOAD_TEXT_ENCODER:-true}"
        --policy.text_encoder_path="${TEXT_ENCODER_PATH:-$WAN_MODEL_PATH/models_t5_umt5-xxl-enc-bf16.pth}"
        --policy.tokenizer_path="${TOKENIZER_PATH:-$WAN_MODEL_PATH/google/umt5-xxl}"
        --policy.omega_checkpoint_path="${OMEGA_CHECKPOINT_PATH:-/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/vggt_omega_1b_256_text.pt}"
        --policy.rgb_finetune_mode="${RGB_FINETUNE_MODE:-full}"
        --policy.action_chunk_size="${ACTION_CHUNK_SIZE:-32}" --policy.action_frame_stride="${ACTION_FRAME_STRIDE:-1}"
        --policy.action_sampler_steps="${ACTION_SAMPLER_STEPS:-12}"
        --policy.max_text_length="${MAX_TEXT_LENGTH:-128}"
        --policy.num_history_frame="${NUM_HISTORY_FRAME:-0}" --policy.history_frame_stride="${HISTORY_FRAME_STRIDE:-1}"
        --policy.sparse_frame_encoding="${SPARSE_FRAME_ENCODING:-joint}"
        --policy.action_mode="${ACTION_MODE:-delta}"
        --policy.rgb_view_mode="${RGB_VIEW_MODE:-multi_view_condition}"
        --policy.packed_wrist_encode_separately="${PACKED_WRIST_ENCODE_SEPARATELY:-false}"
        --policy.future_frames="${FUTURE_FRAMES:-8}"
        --policy.rgb_height="${RGB_HEIGHT:-384}" --policy.rgb_width="${RGB_WIDTH:-320}"
        --policy.enable_motion=false
        --policy.motion_height="${MOTION_HEIGHT:-192}" --policy.motion_width="${MOTION_WIDTH:-160}"
        --policy.lambda_rgb="${LAMBDA_RGB:-1.0}" --policy.lambda_motion="${LAMBDA_MOTION:-0.00}"
        --policy.lambda_3d="${LAMBDA_3D:-1.0}" --policy.lambda_action="${LAMBDA_ACTION:-1.0}"
        --policy.rgb_lr="${RGB_LR:-1e-4}" --policy.motion_lr="${MOTION_LR:-1e-4}"
        --policy.goal_lr="${GOAL_LR:-1e-4}" --policy.heads_lr="${HEADS_LR:-1e-4}"
        --policy.action_lr="${ACTION_LR:-1e-4}"
        --policy.action_scheduler_decay_lr_ratio="${ACTION_SCHEDULER_DECAY_LR_RATIO:-0.01}"
        --policy.scheduler_warmup_steps="${SCHEDULER_WARMUP_STEPS:-2000}"
        --policy.scheduler_decay_steps="${SCHEDULER_DECAY_STEPS:-40000}"
        --policy.scheduler_decay_lr_ratio="${SCHEDULER_DECAY_LR_RATIO:-0.01}"
        --policy.gradient_checkpointing="${GRADIENT_CHECKPOINTING:-true}"
        --policy.gradient_accumulation_steps="${GRAD_ACCUM_STEPS:-1}"
        --dataset.type=wsa1_5 --dataset.root="$DATA_ROOT" --yaml_path="$DATASET_CONFIG_PATH"
        --dataset.use_external_stats=true
        --dataset.retarget_stats_dir="$RETARGET_STATS_DIR"
        --dataset.annotation_row_group_cache_size="${ANNOTATION_ROW_GROUP_CACHE_SIZE:-3}"
        --dataset.future_frames="${FUTURE_FRAMES:-8}" --dataset.frame_stride="${FRAME_STRIDE:-4}"
        --dataset.rgb_height="${RGB_HEIGHT:-384}" --dataset.rgb_width="${RGB_WIDTH:-320}"
        --dataset.motion_height="${MOTION_HEIGHT:-192}" --dataset.motion_width="${MOTION_WIDTH:-160}"
        --dataset.use_subtask="${USE_SUBTASK:-false}"
        --dataset.video_backend="${VIDEO_BACKEND:-pyav}" --dataset.video_decode_threads="${VIDEO_DECODE_THREADS:-1}"
        --dataset.dist_loading="${DIST_LOADING:-true}"
        --dataset.idle_motion_threshold="${IDLE_MOTION_THRESHOLD:-0.03}"
        --dataset.idle_rotation_threshold="${IDLE_ROTATION_THRESHOLD:-0.1}"
        --output_dir="${OUTPUT_DIR:-outputs/wsa1_5_midtrain_from-humanwam/$(date +%Y_%m_%d_%H_%M_%S)}"
        --steps="${STEPS:-40000}" --batch_size="${BATCH_SIZE:-64}" --num_workers="${NUM_WORKERS:-10}"
        --log_freq="${LOG_FREQ:-20}" --save_freq="${SAVE_FREQ:-5000}" --eval_freq="${EVAL_FREQ:-5000}"
        --wandb.enable="${WANDB_ENABLE:-true}" --wandb.mode="${WANDB_MODE:-offline}"
    )
    [[ -z "${INIT_VIDEO_CHECKPOINT:-}" ]] || TRAIN_ARGS+=(--policy.openhuman_video_checkpoint="$INIT_VIDEO_CHECKPOINT")
    [[ -z "${ACTION_INIT_CHECKPOINT_PATH:-}" ]] || TRAIN_ARGS+=(--policy.action_init_checkpoint_path="$ACTION_INIT_CHECKPOINT_PATH")
    [[ -z "${ACTION_SCHEDULER_WARMUP_STEPS:-}" ]] || TRAIN_ARGS+=(--policy.action_scheduler_warmup_steps="$ACTION_SCHEDULER_WARMUP_STEPS")
    [[ -z "${ACTION_SCHEDULER_DECAY_STEPS:-}" ]] || TRAIN_ARGS+=(--policy.action_scheduler_decay_steps="$ACTION_SCHEDULER_DECAY_STEPS")
    [[ -z "${WEIGHT_RULES_PATH:-}" ]] || TRAIN_ARGS+=(--dataset.weight_rules_path="$WEIGHT_RULES_PATH")
    [[ -z "${EXTERNAL_STATS_PATH:-}" ]] || TRAIN_ARGS+=(--dataset.external_stats_path="$EXTERNAL_STATS_PATH")
fi
NODE_COUNT="${PET_NNODES:-${NODE_COUNT:-1}}"
NODE_RANK="${PET_NODE_RANK:-${NODE_RANK:-0}}"
PROC_PER_NODE="${PET_NPROC_PER_NODE:-${PROC_PER_NODE:-8}}"
ACCEL_ARGS=(--num_machines="$NODE_COUNT" --num_processes="$((NODE_COUNT * PROC_PER_NODE))"
            --machine_rank="$NODE_RANK" --mixed_precision=bf16)
if (( NODE_COUNT * PROC_PER_NODE > 1 )); then ACCEL_ARGS+=(--multi_gpu); fi
if (( NODE_COUNT > 1 )); then
    : "${PET_MASTER_ADDR:=${MASTER_ADDR:?Set MASTER_ADDR for multiple nodes}}"
    ACCEL_ARGS+=(--main_process_ip="$PET_MASTER_ADDR" --main_process_port="${PET_MASTER_PORT:-${MASTER_PORT:-29500}}" --same_network)
fi
COMMAND=(accelerate launch "${ACCEL_ARGS[@]}" src/lerobot/scripts/lerobot_train.py "${TRAIN_ARGS[@]}" "$@")
if [[ "${WSA_DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; else exec "${COMMAND[@]}"; fi
