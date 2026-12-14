#!/usr/bin/env bash
set -euo pipefail

# 从仓库根目录执行。先计算归一化统计，再生成离线文本缓存。
# export DATA_ROOT=/path/to/active ACTION_MODE=delta
# WAN_MODEL_PATH=/path/to/Wan2.2-TI2V-5B
# bash launch/wsa_1_5_stats_three_piper.sh
# PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=0,1,2,3 \
# torchrun --standalone --nnodes=1 --nproc_per_node=4 util_scripts/precompute_wsa1_5_text_embeddings.py \
#   --data-root "$DATA_ROOT" --text-encoder-path "$WAN_MODEL_PATH/models_t5_umt5-xxl-enc-bf16.pth" \
#   --tokenizer-path "$WAN_MODEL_PATH/google/umt5-xxl" \
#   --batch-size 8
# 如果 checkpoint 的 max_text_length 不是 128，预计算时加 --max-text-length 并使用同一个值。
#
# INIT_CHECKPOINT_PATH=/path/to/pretrained_model \
# OUTPUT_DIR=outputs/wsa1_5_three_piper/run1 PROC_PER_NODE=8 \
# bash launch/wsa_1_5_posttrain_three_piper.sh
#
# 可选峰值：RGB_LR、MOTION_LR、GOAL_LR、HEADS_LR、ACTION_LR。
# 衰减终值 = 峰值 × SCHEDULER_DECAY_LR_RATIO；Action 可用 ACTION_SCHEDULER_DECAY_LR_RATIO 单独设置。
# SCHEDULER_WARMUP_STEPS 是预热步数，SCHEDULER_DECAY_STEPS 是到达衰减终值的全局优化步。
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"
export PYTHONPATH="$PROJ_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export CUDA_HOME="$CONDA_PREFIX" CUDA_PATH="$CONDA_PREFIX" CUDAToolkit_ROOT="$CONDA_PREFIX"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ -n "${RESUME_CONFIG:-}" ]]; then
    TRAIN_ARGS=(--config_path="$RESUME_CONFIG" --resume=true)
else
    DATA_ROOT="$(cd "${DATA_ROOT:?Set DATA_ROOT to the active dataset parent directory}" && pwd)"
    export ACTION_MODE="${ACTION_MODE:-delta}"
    export ACTION_CHUNK_SIZE="${ACTION_CHUNK_SIZE:-32}"
    export ACTION_FRAME_STRIDE="${ACTION_FRAME_STRIDE:-1}"
    [[ "$ACTION_MODE" == delta || "$ACTION_MODE" == abs ]] || { echo 'ACTION_MODE must be abs or delta' >&2; exit 2; }
    EXTERNAL_STATS_PATH="${EXTERNAL_STATS_PATH:-$PROJ_ROOT/data/stats/three_piper_active_perception/${ACTION_MODE}_h${ACTION_CHUNK_SIZE}_s${ACTION_FRAME_STRIDE}/stats.json}"
    repo_ids="$(bash util_scripts/discover_wsa1_5_datasets.sh "$DATA_ROOT")"
    read -ra REPOS <<< "$repo_ids"

    : "${INIT_CHECKPOINT_PATH:?Set INIT_CHECKPOINT_PATH to a WSA1.5 pretrained_model directory}"
    : "${OUTPUT_DIR:?Set OUTPUT_DIR to a new output path shared by the training ranks}"
    export OUTPUT_DIR
    TRAIN_CONFIG="$(mktemp --suffix=.json)"
    trap 'rm -f -- "$TRAIN_CONFIG"' EXIT
    python - "$TRAIN_CONFIG" "$DATA_ROOT" "$EXTERNAL_STATS_PATH" "$INIT_CHECKPOINT_PATH" "${REPOS[@]}" <<'PY'
import json
import math
import os
import sys
from pathlib import Path

config_path, data_root, stats_path, source_dir, *repos = sys.argv[1:]
source_dir = Path(source_dir).resolve()
policy = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
if not (source_dir / "model.safetensors").is_file():
    sys.exit(f"Missing {source_dir / 'model.safetensors'}")
queries = policy.get("enable_3d_queries", True)
if policy.get("type") != "WSA_1_5" or not policy.get("enable_rgb", True) or not queries:
    sys.exit("Use a WSA1.5 checkpoint with RGB and Goal 3D queries enabled")
if policy.get("enable_action", False) and (
    (policy.get("max_state_dim"), policy.get("max_action_dim")) != (79, 79)
    or policy.get("action_mode", "delta") != os.environ["ACTION_MODE"]
):
    sys.exit("Use current Stage-1 weights or a 79D Action checkpoint with the same action mode")

stats_path = Path(stats_path).resolve()
if not stats_path.is_file():
    sys.exit(f"Missing {stats_path}. Run launch/wsa_1_5_stats_three_piper.sh first.")
stats = json.loads(stats_path.read_text(encoding="utf-8"))
for key in ("observation.state", "action"):
    entry = stats.get(key, {})
    for field in ("mean", "std"):
        values = entry.get(field, [])
        if len(values) != 20 or not all(math.isfinite(value) for value in values):
            sys.exit(f"{stats_path}: expected 20 finite values in {key}.{field}")
    if any(value < 0 for value in entry["std"]):
        sys.exit(f"{stats_path}: negative values in {key}.std")
for repo in repos:
    info_path = Path(data_root) / repo / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("robot_type") != "three_piper_active_perception":
        sys.exit(f"{info_path}: expected robot_type=three_piper_active_perception")
    features = info["features"]
    for key in ("observation.state", "action"):
        if features.get(key, {}).get("shape") != [20]:
            sys.exit(f"{info_path}: expected {key} with shape [20]")
    if features.get("observation.images.head.active_view", {}).get("dtype") != "video":
        sys.exit(f"{info_path}: missing active head view video")

steps = int(os.getenv("STEPS", "10000"))
rgb_mode = os.getenv("RGB_FINETUNE_MODE", "full")
lambda_3d = float(os.getenv("LAMBDA_3D", "0"))
omega_path = os.getenv("OMEGA_CHECKPOINT_PATH", policy.get("omega_checkpoint_path", ""))
if lambda_3d > 0 and not Path(omega_path).is_file():
    sys.exit("Set OMEGA_CHECKPOINT_PATH to a VGGT-Omega checkpoint when LAMBDA_3D > 0")
policy.update(
    init_checkpoint_path=str(source_dir), pretrained_path=None, push_to_hub=False,
    openhuman_video_checkpoint=None, action_init_checkpoint_path=None,
    packed_wrist_encode_separately={"true": True, "false": False}[os.getenv("PACKED_WRIST_ENCODE_SEPARATELY", "true")],
    enable_action=True, max_state_dim=79, max_action_dim=79,
    action_mode=os.environ["ACTION_MODE"], action_chunk_size=int(os.environ["ACTION_CHUNK_SIZE"]),
    action_frame_stride=int(os.environ["ACTION_FRAME_STRIDE"]), load_text_encoder=False,
    rgb_finetune_mode=rgb_mode, freeze_rgb=rgb_mode == "frozen", lambda_rgb=float(os.getenv("LAMBDA_RGB", "1")),
    freeze_motion=True, lambda_motion=0.0, lambda_3d=lambda_3d, omega_checkpoint_path=omega_path,
    lambda_action=1.0, gradient_accumulation_steps=int(os.getenv("GRAD_ACCUM_STEPS", "1")),
    scheduler_warmup_steps=int(os.getenv("SCHEDULER_WARMUP_STEPS", str(min(500, steps - 1)))),
    scheduler_decay_steps=int(os.getenv("SCHEDULER_DECAY_STEPS", str(steps))),
    action_scheduler_warmup_steps=None, action_scheduler_decay_steps=None,
)
for key in ("rgb_lr", "motion_lr", "goal_lr", "heads_lr", "action_lr",
            "scheduler_decay_lr_ratio", "action_scheduler_decay_lr_ratio"):
    value = os.getenv(key.upper())
    if value is not None:
        policy[key] = float(value)
dataset = dict(
    type="wsa1_5", root=data_root, repo_id=" ".join(sorted(repos)), video_backend="pyav",
    use_external_stats=True, external_stats_path=str(stats_path),
    use_subtask=False, frame_stride=int(os.getenv("FRAME_STRIDE", "4")),
    **{key: policy[key] for key in ("future_frames", "rgb_height", "rgb_width", "motion_height", "motion_width")},
)
config = dict(
    policy=policy, dataset=dataset, output_dir=os.environ["OUTPUT_DIR"], job_name="wsa1_5_three_piper",
    steps=steps, batch_size=int(os.getenv("BATCH_SIZE", "8")), num_workers=int(os.getenv("NUM_WORKERS", "8")),
    log_freq=int(os.getenv("LOG_FREQ", "20")), save_freq=int(os.getenv("SAVE_FREQ", "2000")), eval_freq=0,
)
Path(config_path).write_text(json.dumps(config, indent=2), encoding="utf-8")
PY
    TRAIN_ARGS=(--config_path="$TRAIN_CONFIG")
fi

NODE_COUNT="${PET_NNODES:-${NODE_COUNT:-1}}"
NODE_RANK="${PET_NODE_RANK:-${NODE_RANK:-0}}"
PROC_PER_NODE="${PET_NPROC_PER_NODE:-${PROC_PER_NODE:-1}}"
NUM_PROCESSES="$((NODE_COUNT * PROC_PER_NODE))"
ACCEL_ARGS=(--num_machines="$NODE_COUNT" --num_processes="$NUM_PROCESSES"
            --machine_rank="$NODE_RANK" --mixed_precision=bf16)
if (( NUM_PROCESSES > 1 )); then
    ACCEL_ARGS+=(--multi_gpu)
fi
if (( NODE_COUNT > 1 )); then
    ACCEL_ARGS+=(--main_process_ip="${PET_MASTER_ADDR:-${MASTER_ADDR:?Set MASTER_ADDR for multiple nodes}}"
                 --main_process_port="${PET_MASTER_PORT:-${MASTER_PORT:-29500}}" --same_network)
fi

COMMAND=(accelerate launch "${ACCEL_ARGS[@]}" src/lerobot/scripts/lerobot_train.py "${TRAIN_ARGS[@]}" "$@")
if [[ "${WSA_DRY_RUN:-0}" == 1 ]]; then
    cat -- "${TRAIN_CONFIG:-$RESUME_CONFIG}"
    printf '\n'
else
    "${COMMAND[@]}"
fi
