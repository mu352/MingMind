# MingMind 数据说明

训练入口读取 UTF-8 JSONL，每行对应一个 JSON 对象。通过训练脚本的 `--data-path` 传入已经准备好的文件。下表记录 MingMind 项目使用过的本地版本，独立发布的数据版本以所在平台的数据卡为准。

| 用途 | 本地文件名 | 本地记录数 | 文件大小 |
| --- | --- | ---: | ---: |
| 预训练 | `pre_mingmind_datasets.jsonl` | 7,012,002 篇 | 10.45 GiB |
| 预训练子集 | `pre_mingmind_mini_datasets.jsonl` | 1,342,379 篇 | 2.00 GiB |
| 通用 SFT | `sft_mingmind_datasets.jsonl` | 16,851,563 条 | 27.74 GiB |
| 通用 SFT 子集 | `sft_mingmind_mini_datasets.jsonl` | 1,685,156 条 | 2.78 GiB |
| 身份 SFT | `sft_mingsi_identity.jsonl` | 随版本更新 | — |
| DPO、奖励模型 | `dpo.jsonl` | 17,166 对 | 51.17 MiB |
| PPO、GRPO、CISPO | `rlaif.jsonl` | 19,502 条 | 22.65 MiB |

记录数按项目本地文件的行数统计。子集与完整集有重叠。编码、截断和过滤可能改变训练时的有效记录数。

## 字段与训练目标

| 类型 | 每条记录的字段 | 用法 |
| --- | --- | --- |
| 预训练 | `text: string` | 每条记录是一个独立文档，模型预测后续 token。 |
| 通用和身份 SFT | `conversations: Message[]` | 按顺序保存对话，每条消息有 `role` 和 `content`。助手回复提供训练目标。身份数据用于身份表述适配，包含带思考标签与普通回答。 |
| 偏好对 | `chosen: Message[]`、`rejected: Message[]` | 两边共享同一段对话历史，以不同的助手回复结束。单轮样本也支持 `prompt`、`chosen`、`rejected` 三个字符串。DPO 使用偏好顺序对齐策略，奖励模型据此学习标量评分。 |
| 在线强化学习 | `conversations: Message[]` | 最后一条是 `role=assistant`、`content=""` 的占位消息。加载器移除占位，策略生成候选，奖励模型评分。 |

通用 SFT 含多轮问答，部分样本含思考文本和工具调用相关消息。消息模板支持预先保存的 `reasoning_content`，或者内容中的 `<think>` 和 `</think>` 标签。

训练时使用的读取、模板与编码逻辑位于 [utiles/mm_datasets.py](../utiles/mm_datasets.py)、[utiles/chat_format.py](../utiles/chat_format.py) 和 [utiles/reward_format.py](../utiles/reward_format.py)。数据集由项目维护者在独立平台发布，下载地址与各数据版本的来源和许可将在数据卡中维护。
