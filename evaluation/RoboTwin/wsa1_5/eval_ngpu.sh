#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SINGLE_EVAL_SCRIPT="${SCRIPT_DIR}/eval.sh"

GPUS="${GPUS:-0,1}"
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NUM_GPUS=${#GPU_ARR[@]}
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"

if [[ ${NUM_GPUS} -lt 1 || -z "${GPU_ARR[0]}" ]]; then
    echo "ERROR: GPUS cannot be empty" >&2
    exit 2
fi

if [[ ! "${JOBS_PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: JOBS_PER_GPU must be a positive integer; got ${JOBS_PER_GPU}" >&2
    exit 2
fi

# ============================================================
# Project paths
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="$(dirname "${REPO_ROOT}")"

# ============================================================
# Checkpoint & output
# ============================================================
PRETRAINED_CKPT="${PRETRAINED_CKPT:-}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/evaluation/RoboTwin/output/eval_10000_demo_randomized}"

# ============================================================
# Evaluation settings
# ============================================================
TASK_CONFIG="${TASK_CONFIG:-demo_randomized}"
TASK_START="${TASK_START:-0}"
TASK_END="${TASK_END:-49}"
NUM_EPISODES="${NUM_EPISODES:-100}"

# ============================================================
# Wan2.2 text encoder & tokenizer
# ============================================================
WAN_MODEL_ROOT="${WAN_MODEL_ROOT:-${WORKSPACE_ROOT}/DATASET/model/Wan2.2-TI2V-5B}"

TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-${WAN_MODEL_ROOT}/models_t5_umt5-xxl-enc-bf16.pth}"

TOKENIZER_PATH="${TOKENIZER_PATH:-${WAN_MODEL_ROOT}/google/umt5-xxl}"

ACTION_MODE="${ACTION_MODE:-delta}"
ACTION_SPACE="${ACTION_SPACE:-auto}"
CONTROL="${CONTROL:-auto}"
INFER_HORIZON="${INFER_HORIZON:-24}"
INFERENCE_BACKEND="${INFERENCE_BACKEND:-standard}"
DTYPE="${DTYPE:-bfloat16}"
BURNER_ENABLED="${BURNER_ENABLED:-false}"
BURNER_COMMAND="${BURNER_COMMAND:-python \"${SCRIPT_DIR}/../gpu_burner.py\"}"
BURNER_TRIGGER_UTIL="${BURNER_TRIGGER_UTIL:-60}"
BURNER_GRACE_SECONDS="${BURNER_GRACE_SECONDS:-120}"
BURNER_POLL_SECONDS="${BURNER_POLL_SECONDS:-30}"
BURNER_LOW_SAMPLES="${BURNER_LOW_SAMPLES:-4}"

if (( TASK_START < 0 || TASK_END < TASK_START || TASK_END > 49 )); then
    echo "ERROR: invalid task range ${TASK_START}..${TASK_END}; valid range is 0..49" >&2
    exit 2
fi

if (( NUM_EPISODES < 1 )); then
    echo "ERROR: NUM_EPISODES must be positive; got ${NUM_EPISODES}" >&2
    exit 2
fi

if [[ -d "${PRETRAINED_CKPT}" ]]; then
    PRETRAINED_CKPT="$(cd "${PRETRAINED_CKPT}" && pwd)"
fi

task_names=(
    "adjust_bottle"
    "beat_block_hammer"
    "blocks_ranking_rgb"
    "blocks_ranking_size"
    "click_alarmclock"
    "click_bell"
    "dump_bin_bigbin"
    "grab_roller"
    "handover_block"
    "handover_mic"
    "hanging_mug"
    "lift_pot"
    "move_can_pot"
    "move_pillbottle_pad"
    "move_playingcard_away"
    "move_stapler_pad"
    "open_laptop"
    "open_microwave"
    "pick_diverse_bottles"
    "pick_dual_bottles"
    "place_a2b_left"
    "place_a2b_right"
    "place_bread_basket"
    "place_bread_skillet"
    "place_burger_fries"
    "place_can_basket"
    "place_cans_plasticbox"
    "place_container_plate"
    "place_dual_shoes"
    "place_empty_cup"
    "place_fan"
    "place_mouse_pad"
    "place_object_basket"
    "place_object_scale"
    "place_object_stand"
    "place_phone_stand"
    "place_shoe"
    "press_stapler"
    "put_bottles_dustbin"
    "put_object_cabinet"
    "rotate_qrcode"
    "scan_object"
    "shake_bottle"
    "shake_bottle_horizontally"
    "stack_blocks_three"
    "stack_blocks_two"
    "stack_bowls_three"
    "stack_bowls_two"
    "stamp_seal"
    "turn_switch"
)

case "$ACTION_SPACE" in auto|legacy|unified72) ;; *) echo "Invalid ACTION_SPACE: $ACTION_SPACE" >&2; exit 2 ;; esac
case "$CONTROL" in auto|eef|joint) ;; *) echo "Invalid CONTROL: $CONTROL" >&2; exit 2 ;; esac
if [[ "$CONTROL" != auto ]]; then
    OUTPUT_ROOT="$OUTPUT_ROOT/$CONTROL"
fi
mkdir -p "${OUTPUT_ROOT}"
OUTPUT_ROOT="$(cd "${OUTPUT_ROOT}" && pwd)"

LOG_ROOT="${OUTPUT_ROOT}/logs/${TASK_CONFIG}"
mkdir -p "${LOG_ROOT}"

SCHED_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/robotwin_eval.XXXXXX")"
NEXT_TASK_FILE="${SCHED_ROOT}/next_task"
LOCK_DIR="${SCHED_ROOT}/lock"
FAIL_FILE="${SCHED_ROOT}/failed"
printf '%s\n' "${TASK_START}" >"${NEXT_TASK_FILE}"

PIDS=()

cleanup() {
    for pid in "${PIDS[@]:-}"; do
        kill "${pid}" >/dev/null 2>&1 || true
    done
    rm -rf -- "${SCHED_ROOT}"
}
trap cleanup EXIT INT TERM

claim_task() {
    local task_idx
    while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
        sleep 0.1
    done

    task_idx="$(<"${NEXT_TASK_FILE}")"
    if [[ ! "${task_idx}" =~ ^[0-9]+$ ]] || (( task_idx > TASK_END )); then
        rmdir "${LOCK_DIR}"
        return 1
    fi

    printf '%s\n' "$((task_idx + 1))" >"${NEXT_TASK_FILE}"
    rmdir "${LOCK_DIR}"
    printf '%s\n' "${task_idx}"
}

completed_episode_count() {
    local output_path="$1"
    local episode_idx
    local count=0

    for ((episode_idx = 1; episode_idx <= NUM_EPISODES; episode_idx++)); do
        if [[ -s "${output_path}/success_${episode_idx}.mp4" || -s "${output_path}/failure_${episode_idx}.mp4" ]]; then
            count=$((count + 1))
        fi
    done

    printf '%s\n' "${count}"
}

task_is_complete() {
    local output_path="$1"
    local marker="${output_path}/.complete_${NUM_EPISODES}"
    local count

    count="$(completed_episode_count "${output_path}")"
    if (( count >= NUM_EPISODES )); then
        touch "${marker}"
        return 0
    fi

    return 1
}

monitor_gpu_and_run_burner() {
    local gpu="$1"
    shift
    local worker_pids=("$@")
    local burner_log="${LOG_ROOT}/gpu_${gpu}_burner.log"
    local burner_pid=""
    local low_samples=0
    local utilization
    local grace_deadline=$((SECONDS + BURNER_GRACE_SECONDS))

    any_worker_is_running() {
        local pid
        for pid in "${worker_pids[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                return 0
            fi
        done
        return 1
    }

    burner_is_running() {
        [[ -n "${burner_pid}" ]] && {
            kill -0 -- "-${burner_pid}" 2>/dev/null || kill -0 "${burner_pid}" 2>/dev/null
        }
    }

    stop_burner() {
        if burner_is_running; then
            kill -- "-${burner_pid}" >/dev/null 2>&1 || kill "${burner_pid}" >/dev/null 2>&1 || true
            wait "${burner_pid}" 2>/dev/null || true
        fi
    }

    trap 'stop_burner; exit 0' INT TERM
    trap stop_burner EXIT

    while (( SECONDS < grace_deadline )); do
        if ! any_worker_is_running; then
            return
        fi
        sleep "${BURNER_POLL_SECONDS}"
    done

    while any_worker_is_running; do
        if [[ -n "${burner_pid}" ]]; then
            if burner_is_running; then
                sleep "${BURNER_POLL_SECONDS}"
                continue
            fi
            wait "${burner_pid}" 2>/dev/null || true
            printf '%s burner exited; monitoring gpu=%s again\n' "$(date -Is)" "${gpu}" >>"${burner_log}"
            burner_pid=""
            low_samples=0
        fi

        if utilization="$(nvidia-smi --id="${gpu}" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null)"; then
            utilization="${utilization//[[:space:]]/}"
            if [[ "${utilization}" =~ ^[0-9]+$ ]] && (( utilization < BURNER_TRIGGER_UTIL )); then
                low_samples=$((low_samples + 1))
            else
                low_samples=0
            fi
        else
            low_samples=0
        fi

        if (( low_samples >= BURNER_LOW_SAMPLES )); then
            printf '%s starting burner gpu=%s utilization=%s%% command=%q\n' \
                "$(date -Is)" "${gpu}" "${utilization}" "${BURNER_COMMAND}" | tee -a "${burner_log}"
            CUDA_VISIBLE_DEVICES="${gpu}" setsid bash -c "exec ${BURNER_COMMAND}" >>"${burner_log}" 2>&1 &
            burner_pid="$!"
            low_samples=0
        fi

        sleep "${BURNER_POLL_SECONDS}"
    done
}

worker_loop() {
    local worker_idx="$1"
    local gpu="$2"
    local task_idx
    local task_name
    local output_path
    local log_file
    local existing_count

    while task_idx="$(claim_task)"; do
        task_name="${task_names[$task_idx]}"
        output_path="${OUTPUT_ROOT}/robotwin/${TASK_CONFIG}/${task_name}"
        log_file="${LOG_ROOT}/${task_name}.log"

        if task_is_complete "${output_path}"; then
            echo "SKIP worker=${worker_idx} gpu=${gpu} task=${task_idx}:${task_name} status=complete"
            continue
        fi

        existing_count="$(completed_episode_count "${output_path}")"
        echo "RUN  worker=${worker_idx} gpu=${gpu} task=${task_idx}:${task_name} existing=${existing_count}/${NUM_EPISODES} log=${log_file}"

        if CUDA_VISIBLE_DEVICES="${gpu}" \
            ACTION_SPACE="${ACTION_SPACE}" CONTROL="${CONTROL}" \
            INFERENCE_BACKEND="${INFERENCE_BACKEND}" \
            bash "${SINGLE_EVAL_SCRIPT}" \
                "${PRETRAINED_CKPT}" \
                "${output_path}" \
                "${TASK_CONFIG}" \
                "${task_idx}" \
                "${ACTION_MODE}" \
                "${INFER_HORIZON}" \
                "${NUM_EPISODES}" \
                "${DTYPE}" \
                "${TEXT_ENCODER_PATH}" \
                "${TOKENIZER_PATH}" \
                >"${log_file}" 2>&1; then
            if task_is_complete "${output_path}"; then
                echo "DONE worker=${worker_idx} gpu=${gpu} task=${task_idx}:${task_name}"
            else
                echo "ERROR: task exited successfully but produced fewer than ${NUM_EPISODES} results: ${task_name}" >&2
                printf '%s\n' "task=${task_idx}:${task_name} log=${log_file} reason=incomplete_output" >>"${FAIL_FILE}"
            fi
        else
            echo "ERROR: task failed: ${task_idx}:${task_name}; log=${log_file}" >&2
            printf '%s\n' "task=${task_idx}:${task_name} log=${log_file} reason=process_failed" >>"${FAIL_FILE}"
        fi
    done
}

echo "CHECKPOINT        = ${PRETRAINED_CKPT}"
echo "OUTPUT_ROOT       = ${OUTPUT_ROOT}"
echo "TASK_CONFIG       = ${TASK_CONFIG}"
echo "TASK_RANGE        = ${TASK_START}..${TASK_END}"
echo "NUM_EPISODES      = ${NUM_EPISODES}"
echo "GPUS              = ${GPUS}"
echo "JOBS_PER_GPU      = ${JOBS_PER_GPU}"
echo "TOTAL_WORKERS     = $((NUM_GPUS * JOBS_PER_GPU))"
echo "ACTION_MODE       = ${ACTION_MODE}"
echo "ACTION_SPACE      = ${ACTION_SPACE}"
echo "CONTROL           = ${CONTROL}"
echo "INFER_HORIZON     = ${INFER_HORIZON}"
echo "INFERENCE_BACKEND = ${INFERENCE_BACKEND}"
echo "DTYPE             = ${DTYPE}"
echo "BURNER_ENABLED    = ${BURNER_ENABLED}"
if [[ "${BURNER_ENABLED}" == "true" ]]; then
    echo "BURNER_TRIGGER    = <${BURNER_TRIGGER_UTIL}% for ${BURNER_LOW_SAMPLES} samples"
    echo "BURNER_TIMING     = grace=${BURNER_GRACE_SECONDS}s poll=${BURNER_POLL_SECONDS}s"
fi

worker_idx=0
for gpu in "${GPU_ARR[@]}"; do
    gpu_worker_pids=()
    for ((job_slot = 0; job_slot < JOBS_PER_GPU; job_slot++)); do
        worker_loop "${worker_idx}" "${gpu}" &
        worker_pid="$!"
        PIDS+=("${worker_pid}")
        gpu_worker_pids+=("${worker_pid}")
        worker_idx=$((worker_idx + 1))
    done
    if [[ "${BURNER_ENABLED}" == "true" ]]; then
        monitor_gpu_and_run_burner "${gpu}" "${gpu_worker_pids[@]}" &
        PIDS+=("$!")
    fi
done

for pid in "${PIDS[@]}"; do
    wait "${pid}"
done

if [[ -f "${FAIL_FILE}" ]]; then
    echo "Some RoboTwin tasks failed or remained incomplete:" >&2
    cat "${FAIL_FILE}" >&2
    exit 1
fi

echo "All requested RoboTwin tasks are complete. Logs: ${LOG_ROOT}"

