# OpenHuman-WAM 初始化的 WSA1.5 中训练

当前训练从 **OpenHuman-WAM 单视角预训练权重 `pretrained/step_040000.pt`** 起步，在自己的数据上做 **多视角条件训练**。完整的服务器路径、启动命令、归一化和离线文本缓存见 [中文中训练 README](../README_WSA1_5_MIDTRAIN.md)。

运行 `WSA_DRY_RUN=1 bash launch/wsa_1_5_midtrain.sh` 检查解析出的命令。正式运行时调用 `bash launch/wsa_1_5_midtrain.sh`。脚本使用两个独立初始化路径。

| 变量 | 用途 |
| --- | --- |
| `INIT_VIDEO_CHECKPOINT` | OpenHuman-WAM `.pt` 中的 Wan 视频专家。 |
| `ACTION_INIT_CHECKPOINT_PATH` | 现有 WSA1.5 的 `pretrained_model` 目录，提供动作专家和 state 投影。 |
| `RESUME_CONFIG` | 恢复同一次 WSA1.5 训练时使用保存的训练配置和状态。 |

使用 OpenHuman-WAM 初始化时的可选图像模式如下。

| `RGB_VIEW_MODE` | 观测 | 未来 RGB | 默认高×宽 |
| --- | --- | --- | --- |
| `multi_view_condition` | 主视角与存在的双腕 | 主视角 | 384×352 |
| `single_view` | 主视角 | 主视角 | 256×352 |
| `multi_view_predict` | 主视角与存在的双腕 | 主视角与存在的双腕 | 384×320 |

`multi_view_condition` 分开编码主视角视频和当前腕部观测。`PACKED_WRIST_ENCODE_SEPARATELY` 默认中训练为 `false`，即双腕横拼后编码，RoboTwin 后训练为 `true`，即逐腕编码后拼 latent。文本固定使用 OpenHuman-WAM 模板，默认最大长度 128，需追加子任务时设置 `USE_SUBTASK=true`。

[模型与数据流](openhuman_wam_midtrain_architecture.md) · [边界与服务器检查](openhuman_wam_midtrain_followups.md)
