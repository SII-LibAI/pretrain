# WSA1.5 基于 OpenHuman-WAM 的多视角中训练

这条训练路径从 OpenHuman-WAM Vanilla 的单视角预训练权重出发，在自己的 LeRobot V3 数据上做 `multi_view_condition` 中训练。代码从 OpenHuman-WAM 导入完整 Wan 视频 DiT，从已有 WSA1.5 中训练权重导入 Action Expert 和 state 投影，使用新一轮的优化器和步数。 [OpenHuman-WAM 论文 §4.1](https://arxiv.org/html/2611.06817v3#S4.SS1) · [官方权重](https://huggingface.co/DAGroup-PKU/HumanWAM-Vanilla-Base)

## 1. 启动

在已安装 WSA1.5、Wan 和 VGGT-Omega 依赖的服务器环境里，从仓库根目录执行。脚本默认使用下面的两个初始化权重和上一次中训练的数据路径。

```bash
export PROJECT=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series
export MODELS=/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model
export INIT_VIDEO_CHECKPOINT="$MODELS/human-wam/pretrained/step_040000.pt"
export ACTION_INIT_CHECKPOINT_PATH="$PROJECT/outputs/wsa1_5_midtrain/2026_11_30_08_55_33/checkpoints/030000/pretrained_model"
export WAN_MODEL_PATH="$MODELS/wan"
export OMEGA_CHECKPOINT_PATH="$MODELS/vggt_omega_1b_256_text.pt"
export DATA_ROOT="/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/data/pre-train"
export RETARGET_STATS_DIR="$PROJECT/stats/midtrain_delta_h32_s3_r1_active"
export IDLE_MOTION_THRESHOLD=0.03 IDLE_ROTATION_THRESHOLD=0.1

export RGB_VIEW_MODE=multi_view_condition
export ACTION_MODE=delta ACTION_CHUNK_SIZE=32 ACTION_FRAME_STRIDE=1
export FUTURE_FRAMES=8 FRAME_STRIDE=4 NUM_HISTORY_FRAME=0
export BATCH_SIZE=64 PROC_PER_NODE=8

WSA_DRY_RUN=1 bash launch/wsa_1_5_midtrain.sh
bash launch/wsa_1_5_midtrain.sh
```

- `WAN_MODEL_PATH` 默认提供 `Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth`、`google/umt5-xxl`。独立存放时用 `VAE_PATH`、`TEXT_ENCODER_PATH`、`TOKENIZER_PATH` 覆盖。
- `DATA_ROOT` 可传父目录，脚本递归发现 LeRobot V3 数据集。主视角由 schema 映射到 `image0`，两路腕图由 `image1/image2` 映射。缺失腕部视角时屏蔽对应 token。主视角 motion 视频列默认是 `observation.motion`。
- 默认复用旧脚本的 batch、各组学习率、调度和 loss 权重。若做 10k 步对照，把 `STEPS` 和 `SCHEDULER_DECAY_STEPS` 都设为 `10000`。想让已有 Action 低学习率适配，可额外设 `ACTION_LR=3e-5`。
- 新任务使用 `INIT_VIDEO_CHECKPOINT` 和 `ACTION_INIT_CHECKPOINT_PATH`。恢复此次任务的优化器和步数时，用 `RESUME_CONFIG=/path/to/checkpoints/last/pretrained_model/train_config.json`。

## 2. 数据和监督

| 分支 | 输入与监督 |
| --- | --- |
| RGB | 头部当前帧与未来 8 帧一起经过因果 Wan VAE。双腕只取当前帧，默认先横向拼成条带再编码，再与头部当前 latent 拼为观测。未来 token 只为头部生成。 |
| Motion | 用主视角 motion 视频作为目标，时间窗与 RGB 一致。缺失与越界位置按掩码处理。 |
| 3D | 用真实未来末帧的主视角 RGB 提取冻结的 Omega 特征，默认目标时刻为 `t+32`。末帧是 padding 时屏蔽 3D 损失。 |
| Action | 合成数据按完整有效窗口随机选一个 IK 本体，读取该本体动作并拼接双腕 `human_eef` 位姿。按本体归一化后映射到原有 79 维布局。有有效的 `action.head_eef` 时监督末尾 7 维。 |

默认 RGB 画布高 384、宽 352。主视角高 256、宽 352。每个腕视角高 128、宽 176。Wan DiT 沿用 30 层、隐藏维 3072、FFN 14336、24 个注意力头、48 通道和 `1×2×2` patch。当前 RGB token 的 timestep 为 0，未来 RGB 使用 Flow Matching timestep。RGB 的 cross-attention 使用 task 文本，Action 保留 WSA1.5 的 state 投影和 MoT 路由。 [OpenHuman-WAM 视频参数](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/configs/_base_/model_ia.yaml) · [多视角编码](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/src/humanwam/models/wan22/fastwam.py)

中训练默认 `PACKED_WRIST_ENCODE_SEPARATELY=false`，对应公开 W0 配置的双腕横拼编码。RoboTwin 后训练默认 `true`，对应官方 RoboTwin 的左右腕各自编码后再拼 latent。两个脚本都可用同一个变量覆盖默认值，checkpoint 保存实际采用的设置。 [W0 中训练配置](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/configs/midtrain.yaml) · [RoboTwin 后训练配置](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/configs/robotwin.yaml#L387-L394)

沿用旧版按 IK 本体保存的统计目录。训练会核对动作表示、动作窗、stride 和 idle filtering 配置。如果统计与训练配置一致，可直接使用原文件。新增本体或更改配置时用以下命令重算。混入原生数据时使用相应的原生统计。

```bash
ROOTS_FILE="$(mktemp)"
find -L "$DATA_ROOT" -type f -path '*/meta/annotations/action.parquet' -print |
  while IFS= read -r path; do
    printf '%s\n' "${path%/meta/annotations/action.parquet}"
  done > "$ROOTS_FILE"

export RETARGET_STATS_DIR="$PROJECT/stats/midtrain_abs_h32_s3_r1_active"
PYTHONPATH="$PROJECT/src${PYTHONPATH:+:$PYTHONPATH}" \
python util_scripts/compute_synthetic_embodiment_stats.py \
  --dataset-roots-file "$ROOTS_FILE" --output-dir "$RETARGET_STATS_DIR" \
  --action-space unified72 --active-head --action-mode abs --chunk-size 32 --stride 1 \
  --idle-motion-threshold 0.03 --idle-rotation-threshold 0.1 --num-workers 100
```

## 3. Prompt 与离线缓存

固定使用 OpenHuman-WAM 模板和原始 task，UMT5 默认最大长度 128。训练设 `USE_SUBTASK=true` 时会追加真实标注的 Subtask、Hand、Scene，预计算相应加 `--use-subtask`。旧模板的缓存文件可以留在原目录，训练按完整 prompt 查找新模板对应的缓存。 [官方任务模板](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/src/humanwam/datasets/lerobot/robot_video_dataset.py)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PROJECT/src${PYTHONPATH:+:$PYTHONPATH}" \
torchrun --standalone --nproc_per_node=4 util_scripts/precompute_wsa1_5_text_embeddings.py \
  --data-root "$DATA_ROOT" \
  --text-encoder-path "$WAN_MODEL_PATH/models_t5_umt5-xxl-enc-bf16.pth" \
  --tokenizer-path "$WAN_MODEL_PATH/google/umt5-xxl" --batch-size 8 \
  --action-mode "${ACTION_MODE:-delta}" --use-subtask

export LOAD_TEXT_ENCODER=false
bash launch/wsa_1_5_midtrain.sh
```

服务器首跑时核对日志中 `OpenHuman-WAM RGB Wan DiT` 的路径，以及 Action 与 proprio 的加载结果。服务器权重和原有统计目录的实际内容需要在训练环境核验。
