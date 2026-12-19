# WSA1.5 中文使用说明

本文适用于单视角 3D、固定 79 维动作空间的 WSA1.5。安装、下载、预计算和训练命令均从仓库根目录在 Linux GPU 服务器执行。

## 模型与数据约定

- RGB 和 motion 预测未来 `FUTURE_FRAMES` 个采样时刻。第 `i` 个时刻为 `t + i × FRAME_STRIDE`，`FUTURE_FRAMES` 必须是正的 4 的倍数。
- 3D 只预测 schema 的主视角 `image0`。未来窗口最后一帧的主视角经双线性缩放到 `256×256`，对应 VGGT-Omega 输出的 273 个特征 token。设置 `FUTURE_FRAMES=8 FRAME_STRIDE=4` 即监督 `t+32`。窗口可跨子任务，末帧超出有效范围时屏蔽该样本的 3D 损失。`USE_SUBTASK` 只控制提示词。
- MoT 的 Action 分支可以读取当前图像 O、未来 RGB R、motion M、3D G 和 Action A。关闭一个分支时，Action 读取其余可用分支。
- State 和 action 固定为 79 维。前 72 维按 Unified72 schema 布局，末尾 `[72:79]` 为主动视角 EEF 的 `xyz + xyzw`。训练只监督有标注且有效的维度。RoboTwin 默认只使用双臂 EEF 和夹爪标注，选择哪些原始列由 schema 决定。
- `delta` 模式以当前 state 为锚点，RoboTwin EEF 的位置相减，旋转和夹爪保持绝对值。夹爪 `0` 为闭合，`1` 为打开。其他原生四元数 EEF 数据也需要在 schema 中声明 `eef_quaternion_order`。

使用本版 79 维 Action checkpoint，或从世界模型初始化 Action。RoboTwin 的归一化统计和离线文本缓存需与当前 schema 一致。

## 1. 安装

示例为 Linux x86_64、Python 3.11、CUDA 12.4 版 PyTorch 和支持 BF16 的 NVIDIA GPU。服务器需有 Git 和 FFmpeg，切换 CUDA/PyTorch 组合时同步调整 [依赖版本约束](configs/wsa1_5_constraints.txt)。

```bash
conda create -n wsa15 python=3.11 -y
conda activate wsa15
cd /path/to/InternVLA-A-series

python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124 \
  --extra-index-url https://pypi.org/simple
python -m pip install -c configs/wsa1_5_constraints.txt -e '.[wsa1_5,wsa1_5_download]'
python -m pip install --no-deps \
  'vggt-omega @ git+https://github.com/facebookresearch/vggt-omega.git@48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6'
```

VGGT-Omega 依赖用于启用 3D 教师或解码深度图。 [VGGT-Omega 固定版本](https://github.com/facebookresearch/vggt-omega/commit/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6)

## 2. 下载 Wan 和 VGGT-Omega 权重

使用仓库内置的 [ModelScope 下载脚本](util_scripts/download_wsa1_5_weights.py)。Wan 包含原始 DiT 分片及索引、VAE、UMT5 和 tokenizer。Omega 使用 `vggt_omega_1b_256_text.pt`。 [Wan2.2-TI2V-5B](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) · [VGGT-Omega](https://modelscope.cn/models/facebook/VGGT-Omega)

```bash
python util_scripts/download_wsa1_5_weights.py --output-root weights --dry-run
python util_scripts/download_wsa1_5_weights.py --output-root weights
python util_scripts/download_wsa1_5_weights.py --output-root weights --verify-only
source weights/wsa1_5_weights.env
```

`--dry-run` 只显示下载计划，`--verify-only` 离线校验本地文件。下载脚本按文件大小和 SHA256 校验并复用完整文件。环境文件导出 `WAN_MODEL_PATH`、`VAE_PATH`、`TEXT_ENCODER_PATH`、`TOKENIZER_PATH` 和 `OMEGA_CHECKPOINT_PATH`。只进行无 3D 监督的训练时，可用 `--components wan` 下载 Wan，并在启动时设 `LAMBDA_3D=0`。

## 3. 准备 LeRobot V3 数据

```text
DATA_ROOT/
└── collection/task/                    # repo_id 为 collection/task
    ├── meta/
    │   ├── info.json
    │   ├── tasks.parquet
    │   ├── episodes/chunk-000/file-000.parquet
    │   ├── sidecar.json                # 可选，任务与子任务文本
    │   └── annotations/action.parquet  # 人类/UMI 合成动作数据使用
    ├── data/chunk-000/file-000.parquet
    └── videos/
```

`DATA_ROOT` 可指向数据集或合集父目录。[发现脚本](util_scripts/discover_wsa1_5_datasets.sh) 递归寻找同时具备 `meta/info.json`、`data/` 和 `videos/` 的数据集。训练用相对 repo ID，单个数据集根目录对应 `.`。相对 repo ID 不能含空白字符。

- 帧表需有 `episode_index`、`frame_index` 和 `timestamp`，同一 episode 的行必须连续。视频文件、FPS 和 episode 元数据的时间偏移须对应。可执行 `bash util_scripts/discover_wsa1_5_datasets.sh "$DATA_ROOT"` 检查发现结果。
- `meta/info.json` 的 `robot_type` 决定 [schema](src/lerobot/dataset_schemas/configs)。主相机必须映射到 `observation.images.image0`。`image1`、`image2` 和 `observation.motion` 可缺少，缺失区域归一化后为 `-1` 并带无效 mask。RGB 和 motion 视频均需为三通道。
- 每个样本需要原始任务文本。没有可用子任务时，提示词仍含前缀和原始 task。启用子任务时，标注的 `start_frame`、`end_frame` 是 episode 内的包含式索引；`subtask_text`、`hand_used` 和 `scene` 可选。
- 合成动作 Parquet 需要 `index`、`episode_index`、`frame_index`，以及左右两侧的 `human_eef.<side>.{pos,rot,grasp,valid}`。原始姿态旋转用 `xyzw`，两臂在同一参考系。锚点和采样动作帧都需双臂有效。可选的 `action.head_eef` 或 `head.eef` 提供 7D 主动视角位姿，缺列或无效时间点对应的 head 动作维度会被屏蔽。动作未来首帧是 `t+ACTION_FRAME_STRIDE`，原生动作列的窗口从 `t` 开始。
- RoboTwin Clean 用 `robot_type=robotwin`。默认读取 `observation.state.endpose` 和 `observation.action.endpose` 的 16D 末端向量。原始数据、模型槽位和评测输出的双臂 EEF 四元数均为 `wxyz`。用旧 `xyzw` schema 训练的完整动作 checkpoint 需要配套的旧 schema 做推理或续训。关节及 head 动作槽位默认掩蔽。目录组织为 `$ROBOTWIN_ROOT/<task>/aloha-agilex_clean_*`。 [RoboTwin schema](src/lerobot/dataset_schemas/configs/robotwin.yaml)
- 原生动作数据的 schema 需要声明 Unified72 映射。现有 Three Piper 的原始 20D 关节 schema 需要重新映射，主动视角的 7D 槽位需要 EEF 位姿标注。

## 4. 提前计算文本 embedding

每个数据集的缓存位于 `meta/wsa1_5_text_embeddings/`。重复运行会校验并复用现有缓存，只计算缺少的提示词。训练通过 `LOAD_TEXT_ENCODER=false` 读取缓存。

```bash
# 世界模型预训练。DATA_ROOT 可包含多级数据集。
export DATA_ROOT=/path/to/world_data
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  util_scripts/precompute_wsa1_5_text_embeddings.py \
  --data-root "$DATA_ROOT" \
  --text-encoder-path "$TEXT_ENCODER_PATH" --tokenizer-path "$TOKENIZER_PATH" \
  --use-subtask --batch-size 8
```

各阶段使用同一个 OpenHuman-WAM 文本模板。`--data-root` 指向本阶段训练集，训练开启子任务时加 `--use-subtask`，默认只用任务文本。单卡可直接运行同一 Python 脚本。若训练修改了默认的 128 token 上限，预计算同步设置 `--max-text-length`。

## 5. 启动训练

示例的 `BATCH_SIZE` 为每张卡的 batch，`GRAD_ACCUM_STEPS` 为梯度累积次数。有效 batch 为三者的乘积 `BATCH_SIZE × GPU 总数 × GRAD_ACCUM_STEPS`。在任意训练命令前加 `WSA_DRY_RUN=1` 可打印实际命令。

### 世界模型预训练

```bash
# DATA_ROOT 和权重环境沿用前面的设置。
PET_NNODES=1 PET_NODE_RANK=0 PET_NPROC_PER_NODE=4 \
PET_MASTER_ADDR=127.0.0.1 PET_MASTER_PORT=29500 \
FUTURE_FRAMES=8 FRAME_STRIDE=4 USE_SUBTASK=true LOAD_TEXT_ENCODER=false \
bash launch/wsa_1_5_pretrain.sh
```

多节点训练的各节点使用相同的节点数、每节点进程数和主节点地址，`PET_NODE_RANK` 从 0 开始分别设置。如果希望在线编码，设置 `LOAD_TEXT_ENCODER=true`。设置 `LAMBDA_3D=0` 可保留 G 并停用教师和 3D 损失，预训练和 RoboTwin 启动脚本的 `ENABLE_3D_QUERIES=false` 可进一步关闭 G。

### 人类/UMI 中训练

先为合成数据计算逐本体统计。训练按窗口选择有效的 IK 本体，并拼接双腕 `human_eef` 位姿。动作模式、动作窗、步长和静止过滤阈值需与训练一致。

```bash
export HUMAN_ROOT=/path/to/human_and_umi_data
export RETARGET_STATS_DIR="$PWD/stats/wsa1_5_retarget_delta"
export ACTION_MODE=delta ACTION_CHUNK_SIZE=32 ACTION_FRAME_STRIDE=1
export IDLE_MOTION_THRESHOLD=0.03 IDLE_ROTATION_THRESHOLD=0.1

repo_ids="$(bash util_scripts/discover_wsa1_5_datasets.sh "$HUMAN_ROOT")"
read -r -a repos <<< "$repo_ids"
for repo in "${repos[@]}"; do
  if [[ -f "$HUMAN_ROOT/$repo/meta/annotations/action.parquet" ]]; then
    printf '%s\n' "$HUMAN_ROOT/$repo"
  fi
done > retarget_roots.txt

python util_scripts/compute_synthetic_embodiment_stats.py \
  --dataset-roots-file retarget_roots.txt --output-dir "$RETARGET_STATS_DIR" \
  --action-space unified72 --active-head \
  --action-mode "$ACTION_MODE" --chunk-size "$ACTION_CHUNK_SIZE" --stride "$ACTION_FRAME_STRIDE" \
  --idle-motion-threshold "$IDLE_MOTION_THRESHOLD" --idle-rotation-threshold "$IDLE_ROTATION_THRESHOLD" \
  --num-workers 8

DATA_ROOT="$HUMAN_ROOT" PROC_PER_NODE=4 \
LOAD_TEXT_ENCODER=false USE_SUBTASK=true FUTURE_FRAMES=8 FRAME_STRIDE=4 \
bash launch/wsa_1_5_midtrain.sh
```

OpenHuman-WAM 初始化和完整的中训练配置见 [中训练 README](README_WSA1_5_MIDTRAIN.md)。混入原生动作数据时，原生数据集使用自己的 schema 和配套统计。

### RoboTwin Clean 微调

可以从现有 WSA1.5 中训练权重直接后训练。把 `INIT_CHECKPOINT_PATH` 指向包含 `config.json` 和 `model.safetensors` 的目录，后训练会从第 0 步创建优化器和调度器。下面以 `delta` 为例，统计量、离线文本缓存和训练共用对应的动作模式。

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin-Clean
export ACTION_MODE=delta ACTION_CHUNK_SIZE=32 ACTION_FRAME_STRIDE=1
export EXTERNAL_STATS_PATH="$PWD/stats/robotwin_eef_${ACTION_MODE}/stats.json"
export TEXT_EMBEDDING_DIR="meta/wsa15-eef72-${ACTION_MODE}"
export INIT_CHECKPOINT_PATH=/path/to/midtrain/checkpoints/last/pretrained_model

mapfile -t clean_repos < <(
  find -L "$ROBOTWIN_ROOT" -mindepth 2 -maxdepth 2 -type d -name 'aloha-agilex_clean_*' | sort
)
python util_scripts/compute_norm_stats_multi.py \
  --repo_ids "${clean_repos[@]}" --action_mode "$ACTION_MODE" \
  --chunk_size "$ACTION_CHUNK_SIZE" --stride "$ACTION_FRAME_STRIDE" \
  --num_workers 8 --output_file "$EXTERNAL_STATS_PATH"

python util_scripts/precompute_wsa1_5_text_embeddings.py \
  --data-root "$ROBOTWIN_ROOT" --action-mode "$ACTION_MODE" --no-use-subtask \
  --text-encoder-path "$TEXT_ENCODER_PATH" --tokenizer-path "$TOKENIZER_PATH" \
  --embedding-dir "$TEXT_EMBEDDING_DIR"

unset RESUME_CONFIG
export DATA_ROOT="$ROBOTWIN_ROOT" PROC_PER_NODE=4
export LOAD_TEXT_ENCODER=false USE_SUBTASK=false
WSA_DRY_RUN=1 bash launch/wsa_1_5_posttrain_robotwin_clean.sh
bash launch/wsa_1_5_posttrain_robotwin_clean.sh
```

`ENABLE_ACTION=false` 可用于 RoboTwin 视频适配。预计算视频适配的文本缓存时使用 `--action-mode none`。切换到绝对动作后训练时，在生成统计量和缓存前设置 `ACTION_MODE=abs`。RoboTwin 后训练默认逐腕编码，可用 `PACKED_WRIST_ENCODE_SEPARATELY=false` 切换为双腕横拼编码。

统计脚本按 schema 选取原始列。已有 EEF 统计必须使用同样的四元数约定和 `abs` / `delta` 动作表示，并与训练的动作窗口和步幅一致。原始列为 `wxyz`、动作定义与训练一致的 RoboTwin 统计可继续使用。

如果需要同时监督 EEF 和关节，在 `robotwin.yaml` 中替换以下字段。原始 EEF 仍放在关节列之前，四元数起点沿用 `[3, 11]`，夹爪槽位采用关节向量中的值。

```yaml
action_mode: joint_and_endpose_effector
action_mask_spec: [3, -5, 3, -5, 6, -1, 6, -1]
feature_mapping:
  observation.state: [observation.state.endpose, observation.state]
  action: [observation.action.endpose, action]
unified_action_reorder: &unified_robotwin
  - [0, 7, 0, 7]
  - [8, 15, 7, 14]
  - [22, 23, 14, 15]
  - [29, 30, 16, 17]
  - [16, 22, 58, 64]
  - [23, 29, 65, 71]
unified_state_reorder: *unified_robotwin
```

切换后重新计算动作统计和文本缓存，并在评测时使用训练所用的 schema。两种策略的模型宽度都是 79。

### 断点恢复

使用原阶段的启动脚本，把 `RESUME_CONFIG` 指向 checkpoint 的 `pretrained_model/train_config.json`，并保留与 `pretrained_model/` 同级的 `training_state/`。脚本沿用保存的配置并恢复 step、optimizer 和 scheduler。`INIT_CHECKPOINT_PATH` 用于开启新的实验并初始化模型权重。

```bash
PROC_PER_NODE=4 \
RESUME_CONFIG=/path/to/midtrain/checkpoints/last/pretrained_model/train_config.json \
bash launch/wsa_1_5_midtrain.sh
```

## 6. 未来帧可视化和 RoboTwin 评测

### 未来帧及 3D 深度

从 LeRobot V3 抽取样本，按 checkpoint 的未来帧数生成预测，输出当前图、逐时刻的 RGB/motion 预测和 GT 对比，以及主视角的 3D 深度对比。该脚本要求 checkpoint 启用 RGB 和 G。

```bash
python util_scripts/infer_wsa1_5_future.py \
  --checkpoint /path/to/checkpoint/pretrained_model \
  --dataset-root /path/to/lerobot_dataset \
  --episode-index 0 --frame-index 8 \
  --omega-checkpoint "$OMEGA_CHECKPOINT_PATH" \
  --text-encoder-path "$TEXT_ENCODER_PATH" --tokenizer-path "$TOKENIZER_PATH" \
  --output outputs/wsa1_5_future_preview
```

使用已有同模板缓存时，可用 `--text-cache /path/to/meta/wsa1_5_text_embeddings` 替代 UMT5 路径参数。对有原生 state 的 Action checkpoint 做联合 rollout 时加 `--with-action`，统计来自 checkpoint 或 `--external-stats-path`。

### RoboTwin Clean 评测

在配置好 `third_party/RoboTwin` 仿真环境和任务资产后运行。该子模块可用 `git submodule update --init third_party/RoboTwin` 获取。下面显式使用 seen 指令和 16D EEF 控制，动作模式从 checkpoint 读取。

```bash
unset STATS_PATH EXTERNAL_STATS_PATH  # 使用 checkpoint 自带的统计
GPUS=0,1 TASK_CONFIG=demo_clean INSTRUCTION_TYPE=seen \
ROBOT_TYPE=robotwin CONTROL=eef ACTION_MODE=auto INFER_HORIZON=0 \
PRETRAINED_CKPT=/path/to/robotwin_run/checkpoints/last/pretrained_model \
OUTPUT_ROOT="$PWD/outputs/robotwin_clean_eval" \
TEXT_ENCODER_PATH="$TEXT_ENCODER_PATH" TOKENIZER_PATH="$TOKENIZER_PATH" \
bash evaluation/RoboTwin/wsa1_5/eval_ngpu.sh
```

默认读取 checkpoint 内按 `robot_type` 保存的 `stats.json`，可以通过 `STATS_PATH` 指定同一表示和动作模式的统计。评测要求 `action_frame_stride=1`。默认 schema 对应 `CONTROL=eef`。用 EEF 和关节共同监督的 schema 训练后，可选 `CONTROL=eef` 或 `CONTROL=joint`。
