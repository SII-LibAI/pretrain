#!/usr/bin/env bash
set -euo pipefail

PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export PYTHONPATH="$PROJ_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export CUDA_HOME="$CONDA_PREFIX"
export CUDA_PATH="$CONDA_PREFIX"
export CUDAToolkit_ROOT="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_LEROBOT_HOME="$PWD/data"
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_NET_PLUGIN=/inspire/hdd/global_public/libnccl-net.so


if [[ -n "${RESUME_CONFIG:-}" ]]; then
    TRAIN_ARGS=(--config_path="$RESUME_CONFIG" --resume=true)
else
    DATA_ROOT="${DATA_ROOT:-/inspire/hdd/global_user/zhangjianing-253108140206/dataset/RoboTwin-LeRobot-v30-eef}"
    INIT_CHECKPOINT_PATH="${INIT_CHECKPOINT_PATH:-/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/midtrain-fromhumanwam/2w}"
    ENABLE_ACTION="${ENABLE_ACTION:-true}"
    ACTION_MODE="${ACTION_MODE:-delta}"
    ACTION_CHUNK_SIZE="${ACTION_CHUNK_SIZE:-32}"
    WAN_MODEL_PATH="${WAN_MODEL_PATH:-/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/wan}"
    # 只发现 Clean 数据集
    DATASET_REPO_ID="$(
        find -L "${DATA_ROOT}" \
            -mindepth 2 -maxdepth 2 \
            -type d \
            -name "aloha-agilex_clean_*" \
            | while IFS= read -r d; do
                if [[ -f "$d/meta/info.json" && -d "$d/data" && -d "$d/videos" ]]; then
                    echo "$d"
                fi
            done \
            | LC_ALL=C sort \
            | tr '\n' ' ' \
            | xargs
    )"

    echo "DATASET_REPO_ID=${DATASET_REPO_ID}"
    if [[ -z "${DATASET_REPO_ID}" ]]; then
        echo "No annotated LeRobotV3 datasets found under ${DATA_ROOT}" >&2
        exit 1
    fi
    TRAIN_ARGS=(
        --policy.type=WSA_1_5
        --policy.push_to_hub=false
        --policy.enable_action="$ENABLE_ACTION"
        --policy.init_checkpoint_path="$INIT_CHECKPOINT_PATH"
        --policy.wan_model_path="$WAN_MODEL_PATH"
        --policy.vae_path="${VAE_PATH:-$WAN_MODEL_PATH/Wan2.2_VAE.pth}"
        --policy.text_encoder_path="${TEXT_ENCODER_PATH:-$WAN_MODEL_PATH/models_t5_umt5-xxl-enc-bf16.pth}"
        --policy.tokenizer_path="${TOKENIZER_PATH:-$WAN_MODEL_PATH/google/umt5-xxl}"
        --policy.future_frames="${FUTURE_FRAMES:-8}"
        --policy.rgb_view_mode=multi_view_condition
        --policy.packed_wrist_encode_separately="${PACKED_WRIST_ENCODE_SEPARATELY:-true}"
        --policy.rgb_height="${RGB_HEIGHT:-384}"
        --policy.rgb_width="${RGB_WIDTH:-352}"
        --policy.enable_rgb="${ENABLE_RGB:-true}"
        --policy.enable_motion="${ENABLE_MOTION:-false}"
        --policy.enable_3d_queries="${ENABLE_3D_QUERIES:-true}"
        --policy.action_hidden_dim="${ACTION_HIDDEN_DIM:-1024}"
        --policy.action_ffn_dim="${ACTION_FFN_DIM:-4096}"
        --policy.action_chunk_size="$ACTION_CHUNK_SIZE"
        --policy.action_frame_stride="${ACTION_FRAME_STRIDE:-1}"
        --policy.action_sampler_steps="${ACTION_SAMPLER_STEPS:-12}"
        --policy.num_history_frame=0
        --policy.action_mode="$ACTION_MODE"
        --policy.rgb_finetune_mode="${RGB_FINETUNE_MODE:-full}"
        --policy.lambda_rgb="${LAMBDA_RGB:-1}"
        --policy.lambda_motion="${LAMBDA_MOTION:-0}"
        --policy.lambda_3d="${LAMBDA_3D:-1}"
        --policy.lambda_action="${LAMBDA_ACTION:-1}"
        --policy.rgb_lr="${RGB_LR:-1e-4}"
        --policy.motion_lr="${MOTION_LR:-1e-4}"
        --policy.goal_lr="${GOAL_LR:-1e-4}"
        --policy.heads_lr="${HEADS_LR:-1e-4}"
        --policy.action_lr="${ACTION_LR:-1e-4}"
        --policy.optimizer_weight_decay="${WEIGHT_DECAY:-0.01}"
        --policy.scheduler_warmup_steps="${SCHEDULER_WARMUP_STEPS:-600}"
        --policy.scheduler_decay_steps="${SCHEDULER_DECAY_STEPS:-10742}"
        --policy.scheduler_decay_lr_ratio="${SCHEDULER_DECAY_LR_RATIO:-0.01}"
        --policy.omega_checkpoint_path="${OMEGA_CHECKPOINT_PATH:-/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/DATASET/model/vggt-omega/vggt_omega_1b_256_text.pt}"
        --policy.load_text_encoder="${LOAD_TEXT_ENCODER:-false}"
        --policy.trainable_weights_fp32="${TRAINABLE_WEIGHTS_FP32:-false}"
        --policy.gradient_checkpointing="${GRADIENT_CHECKPOINTING:-true}"
        --policy.gradient_accumulation_steps="${GRAD_ACCUM_STEPS:-1}"
        --dataset.type=wsa1_5
        --dataset.root="$DATA_ROOT"
        --dataset.repo_id="$DATASET_REPO_ID"
        --dataset.future_frames="${FUTURE_FRAMES:-8}"
        --dataset.frame_stride="${FRAME_STRIDE:-4}"
        --dataset.rgb_height="${RGB_HEIGHT:-384}"
        --dataset.rgb_width="${RGB_WIDTH:-352}"
        --dataset.motion_height="${MOTION_HEIGHT:-192}"
        --dataset.motion_width="${MOTION_WIDTH:-160}"
        --dataset.video_backend="${VIDEO_BACKEND:-pyav}"
        --dataset.use_external_stats="${USE_EXTERNAL_STATS:-$ENABLE_ACTION}"
        --dataset.use_subtask="${USE_SUBTASK:-false}"
        --dataset.image_augment="${IMAGE_AUGMENT:-false}"
        --dataset.object_paste="${OBJECT_PASTE:-false}"
        --dataset.text_embedding_dir="${TEXT_EMBEDDING_DIR:-meta/wsa15-eef72-$ACTION_MODE}"
        --dataset.external_stats_path="${EXTERNAL_STATS_PATH:-/inspire/hdd/global_user/zhangjianing-253108140206/stats/robotwin/clean-h$ACTION_CHUNK_SIZE-$ACTION_MODE/stats.json}"
        --dataset.image_augmentation_config="${IMAGE_AUGMENTATION_CONFIG:-configs/augmentation/robotwin_conservative.yaml}"
        --dataset.dist_loading="${DIST_LOADING:-true}"
        --output_dir="${OUTPUT_DIR:-outputs/wsa1_5_robotwin-from2w/$(date +%Y_%m_%d_%H_%M_%S)}"
        --batch_size="${BATCH_SIZE:-16}"
        --num_workers="${NUM_WORKERS:-12}"
        --steps="${STEPS:-10742}"
        --seed="${SEED:-42}"
        --log_freq="${LOG_FREQ:-50}"
        --save_freq="${SAVE_FREQ:-6000}"
        --eval_freq="${EVAL_FREQ:-2000}"
        --wandb.enable="${WANDB_ENABLE:-true}"
        --wandb.mode="${WANDB_MODE:-offline}"
    )
    [[ -z "${ACTION_INIT_CHECKPOINT_PATH:-}" ]] || TRAIN_ARGS+=(--policy.action_init_checkpoint_path="$ACTION_INIT_CHECKPOINT_PATH")
fi
NODE_COUNT="${PET_NNODES:-${NODE_COUNT:-1}}"
NODE_RANK="${PET_NODE_RANK:-${NODE_RANK:-0}}"
PROC_PER_NODE="${PET_NPROC_PER_NODE:-${PROC_PER_NODE:-8}}"
ACCEL_ARGS=(--num_machines="$NODE_COUNT" --num_processes="$((NODE_COUNT * PROC_PER_NODE))"
            --machine_rank="$NODE_RANK" --mixed_precision=bf16)
if (( NODE_COUNT * PROC_PER_NODE > 1 )); then
    ACCEL_ARGS+=(--multi_gpu)
fi
if (( NODE_COUNT > 1 )); then
    : "${PET_MASTER_ADDR:=${MASTER_ADDR:?Set MASTER_ADDR for multiple nodes}}"
    : "${PET_MASTER_PORT:=${MASTER_PORT:-29500}}"
    ACCEL_ARGS+=(--main_process_ip="$PET_MASTER_ADDR" --main_process_port="$PET_MASTER_PORT" --same_network)
fi
COMMAND=(accelerate launch "${ACCEL_ARGS[@]}" src/lerobot/scripts/lerobot_train.py "${TRAIN_ARGS[@]}" "$@")
if [[ "${WSA_DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
else
    exec "${COMMAND[@]}"
fi
