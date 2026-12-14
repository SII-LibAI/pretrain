# WSA1.5 中训练的模型、数据流和监督目标

## 初始化与训练对象

当前方案用 Vanilla 单视角预训练权重 `pretrained/step_040000.pt` 初始化视频专家，从现有 WSA1.5 中训练 checkpoint 加载动作专家。新一轮训练采用 OpenHuman-WAM 的 W0 视角设计，引入当前的双腕观测并只监督主视角未来。 [论文 §4.1](https://arxiv.org/html/2611.06817v3#S4.SS1) · [官方权重](https://huggingface.co/DAGroup-PKU/HumanWAM-Vanilla-Base)

| 模块 | 初始权重和训练方式 |
| --- | --- |
| 观测 O 和 RGB R | 共用 Wan DiT。读取官方 `.pt` 的 `mot` 中 `mixtures.video.*` 参数，逐键核对形状和数值后加载。默认训练整套 RGB DiT。 |
| Motion M | 保留 WSA1.5 小宽度 DiT。默认在视频 DiT 权重基础上做 WSA 宽度插值。 |
| 3D G | 保留 WSA1.5 单主视角查询和各层投影头。默认用带 Alpha Scaling 的 Wan 宽度插值初始化 3D 主干。 |
| Action A 与 proprio | 从已有 WSA1.5 checkpoint 读取 `action_expert.*` 与 `proprio_encoder.*`，继续训练。未提供供体时使用 WSA1.5 原有的 Wan 主干插值初始化。 |
| Wan VAE、UMT5 和 VGGT-Omega | 来自各自独立资产。VAE 和加载的 UMT5 冻结。有 3D 监督时才创建冻结的 Omega 教师。 |

## 数据流

1. 数据适配器从 LeRobot V3 取一条以 `t` 为当前时刻的样本，按 schema 把主摄像头映射到 `image0`。默认取 `t, t+4, …, t+32`。视频窗可跨子任务，episode 边界与配置的静止裁剪边界决定哪些帧有效。
2. `single_view` 对主视角 RGB 等比例放大或缩小，再做中心裁剪。多视角使用 WSA1.5 的 T 字画布，上方为主视角，下方左、右各一个腕部视角。`multi_view_condition` 只解码腕部当前帧和配置了的历史帧，未来画布中的腕部区域无效。`multi_view_predict` 为存在的腕部视角同时读取未来 RGB。Wan 输入统一用 `img * 2 - 1` 转为 `[-1, 1]`，缺失区域随有效性掩码传下去。
3. O 的 token 只由图像构成。主视角的当前和未来帧一起经过冻结的因果 Wan VAE，O 复用首个干净 latent。中训练把双腕当前帧横拼后过 VAE。RoboTwin 后训练沿 batch 维合批独立编码两路腕图，再横拼 latent。两者都把腕部 latent 拼到主视角观察 latent 下方。主视角 9 帧经 VAE 变成 3 个 latent 时刻，空间网格为 `16×22`、通道数为 48。Wan 的 `1×2×2` patch 为 O 生成主视角 88 个与双腕合计 44 个槽位。R 只处理两个未来头部 latent 时刻，共 176 个槽位。头部与腕部使用虚拟全局空间 RoPE，腕部 observation 的时间位置和 timestep 为 0。
4. M 读取同一组未来时刻的主视角 motion 图。时间开头使用一个固定占位 latent 来保持因果 VAE 的 `4n+1` 对齐。占位不作为 motion token，也不参与 loss。默认 motion 分辨率为高 192×宽 160，两个未来 latent 时刻各有 `6×5` 个 patch，共 60 个 motion token。没有腕部 motion 输入、标签或生成头。多视角模式下 M 仍按 WSA1.5 的 MoT 规则读取共享的 O，`video_enhance` 下也读取 G，因此它可以获得腕部 RGB 带来的上下文。
5. 文本使用 OpenHuman-WAM 的 task 模板，UMT5 默认上限为 128 token。原始 task 优先从 sidecar 读取，缺失时用 LeRobot 元数据。启用 `USE_SUBTASK` 可追加 Subtask、Hand、Scene。O 和 R 的 cross-attention 读取文本，M 和 A 继续使用文本和投影后的当前 state，G 从 MoT 读取相关表示。
6. 动作读取统一到 79 个坐标槽位。原生动作按 schema 选列和重排。合成数据从有效本体中随机选择一个，使用其动作字段与双腕 `human_eef` 位姿，由该本体的统计归一化。有有效的 `action.head_eef` 时监督末尾 7 维。合成数据的 `delta` 保持旧版定义，即 schema 指定坐标取相对量，追加的 EEF 四元数保持绝对值。原生 EEF 仍按 schema 转为 `xyzw` 并采用相对四元数。无效坐标由掩码处理。

## MoT 的可见性

每一行是发起 attention 的分支，表格中的分组是可读取的 key/value。实际张量还会应用有效性掩码。

| 查询 | `causual` | `video_enhance` |
| --- | --- | --- |
| O | O | O |
| R | O、R | O、R、G |
| M | O、M | O、M、G |
| G | O、R、M、G | O、G |
| A | O、R、M、G、A | O、R、M、G、A |

## 监督目标和推理

| 分支 | 训练目标 | 有效性 |
| --- | --- | --- |
| RGB | 未来 RGB latent 的 Flow Matching velocity。 | 当前 latent 不计入 RGB loss。整组 4 帧均无效时，相应 latent 时间组被屏蔽。多视角下同时使用空间掩码。 |
| Motion | 未来主视角 motion latent 的 Flow Matching velocity。 | 缺失 motion、越界和占位均有掩码。 |
| 3D | G 对齐目标末帧主视角的 VGGT-Omega 特征。真实目标 RGB 缩放到 `256×256`，取教师的第 `4/11/17/23` 层，每层 273 个 token、2048 维。损失为逐 token 的 LayerNorm 后 MSE 加 cosine distance，再汇总各层。 | 目标固定为当前采样窗的最后一帧。默认是 `t+32`。该帧若越界，即使取到了填充像素，也屏蔽整个样本的 3D 监督。 |
| 动作 | 归一化动作 chunk 的 Flow Matching velocity。 | 使用时间与坐标有效性，原生数据和合成数据均沿用 WSA1.5 对齐。 |

训练总损失为四项损失分别乘 `lambda_rgb`、`lambda_motion`、`lambda_3d`、`lambda_action` 后求和。3D 教师看真实末帧，G 的输入是学习到的查询，经 MoT 预测特征。推理沿用 WSA1.5 的联合去噪。RGB 只去噪和解码头部 latent。返回的未来画布在腕部槽位补黑并附带无效掩码，便于与训练数据和现有可视化接口对齐。
