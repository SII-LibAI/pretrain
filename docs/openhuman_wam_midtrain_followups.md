# 中训练边界与待确认事项

| 事项 | 当前依据或处理 | 需要跟进的内容 |
| --- | --- | --- |
| OpenHuman-WAM checkpoint | 本次指定初始化是官方 Vanilla `pretrained/step_040000.pt`。 | 在服务器首次启动时，确认 `OpenHuman-WAM RGB Wan DiT` 日志中的文件路径和匹配结果。 |
| 输入分辨率 | WSA1.5 的默认画布是高 384×宽 352，主视角和腕视角尺寸参照公开 W0 参考配置。 | 若能拿到该 checkpoint 对应的完整数据配置，核对裁剪、颜色增强和有效帧采样。 |
| 多视角编码 | 主视角视频与两个腕部当前帧分别编码，未来去噪只保留主视角 token。 | 整体模型沿用 WSA1.5 的 MoT 和联合去噪。复现官方的 IDM teacher forcing 和分阶段去噪需要单独对齐训练和推理过程。 |
| 主视角 motion | 只读取由 `MOTION_KEY` 指定的单条视频。默认 `observation.motion`。缺失的 motion 样本按无标签处理。 | 确认各数据源该列确实来自 `image0`，时间戳和 RGB 对齐，视角顺序及图像编码一致。多视角模式保留共享 O，若要求 M 的表示与腕部 RGB 严格隔离，还需确定是否修改 MoT 的上下文路由。 |
| 动作供体 | 使用现有的 `2026_11_30_08_55_33/checkpoints/030000/pretrained_model`。检查类型、动作有效状态、79 维宽度、绝对/相对模式及权重形状。 | 核对供体和新数据的槽位、左右臂、四元数定义、夹爪开闭和归一化统计。相同的张量形状无法验证这些约定。 |
| 动作和视频的实际时间跨度 | 合成动作默认 32 步、stride 1，RGB 默认 8 张未来图像、stride 4。二者使用数据集各自的帧索引。 | 核对不同数据集的帧率、动作采样率及行对齐。固定的 `t+32` 在不同 FPS 下代表不同的秒数。 |
| 末帧 3D 有效率 | G 只对齐真实有效的末帧主视角。padding 或缺失时屏蔽。 | 在真实数据抽样核对 `goal_timestamp`、`frame_timestamps[-1]` 和 `goal_view_valid`。尤其关注短 episode 和裁剪后不足 32 帧的数据。 |

官方参考。 [Vanilla 发布页](https://huggingface.co/DAGroup-PKU/HumanWAM-Vanilla-Base) · [单视角预训练配置](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/configs/pretrain.yaml) · [EgoPro W0 配置](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_vanilla/configs/midtrain.yaml)

本地验证使用配置解析、合成张量和模拟视频读取。公开权重、动作供体、服务器数据以及 CUDA 训练吞吐需要在训练环境中核验。
