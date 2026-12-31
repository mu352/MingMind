<div align="center">
  <img src="./app/web/logo.svg" alt="MingMind 标志" width="124">
  <h1>明心致思· 明思 · MingMind</h1>
  <h3>心有所明，思有所至。</h3>
</div>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10-2C4363)](#setup)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C)](https://pytorch.org/)
[![Dense](https://img.shields.io/badge/Dense-26M%20%7C%2081M-3F9388)](#model)
[![MoE](https://img.shields.io/badge/MoE-251M%20%7C%20Top--2-B38134)](#model)
[![Loop Transformer](https://img.shields.io/badge/Loop_Transformer-Inference-2C4363)](#loop)

[项目特点](#intro) · [快速开始](#start) · [数据集](#data) · [模型结构](#model) · [Loop Transformer](#loop) · [模型训练](#training) · [强化学习与偏好对齐](#alignment) · [实验结果](#evaluation) · [推理与部署](#api)

</div>

**MingMind 是一套基于 PyTorch 构建的LLM。** 项目实现了 26M 和 81M 两种稠密模型、251M 混合专家模型，以及在已有模型上复用指定层的 **Loop Transformer**。从语料分词到逐 token 生成，训练和推理都使用同一套解码器实现。

**摘要**　模型容量、单次前向的计算量与生成质量之间有什么关系？MingMind 从两个方向研究这个问题。混合专家（Mixture of Experts，MoE）允许不同 token 在同一层选择不同的前馈网络。Loop Transformer 则在权重固定的条件下改变每个 token 经过的计算深度。我们在同一份 251M 对话权重上比较了循环位置、迭代次数和专家路由方式。实验中，部分中间层循环降低了参考回答的困惑度，但没有同时改善算术、顺序判断和自由生成。第 7 节给出了逐项结果、样本范围与复现方法。

> 已有权重可直接[发起对话](#inference)。只有源码和内置词表时，可用[每阶段两条样本跑通 CPU 训练](#demo)。研究推理深度时，可直接阅读[循环更新和缓存设计](#loop)及[十组对照实验](#loop-evaluation)。

<div align="center">
  <a href="#web"><img src="./assets/readme/web-home.png" alt="明心致思网页首页" width="740"></a>
  <p><a href="#web">本地网页</a> · <a href="./assets/readme/web-chat.png">对话示例</a> · <a href="./INFERENCE.md">推理说明</a></p>
</div>

---

<a id="intro"></a>

# 1　项目特点

## 1.1　从参数容量到推理深度

以 12 层、隐藏维度 768 的模型为例。81M Dense 模型的每一层都使用一套前馈网络。251M MoE 保留相同的注意力结构，将每层的前馈网络扩展为四个专家，路由器为每个 token 选出两个。按公共参数与选中专家之和估算，单个 token 经过约 138M 个参数。这个数值有助于理解专家选择的范围，实际延迟还取决于分派、访存与批处理效率。

在上述模型上，MingMind 还可以改变层的执行次数。让第 6、7 层各执行两次，一次前向便会经过 14 次完整的 Transformer 块计算，仍使用原来的 12 组层参数。这个设计可以在同一份权重和同一组问题上独立考察推理深度，也可以进一步比较迭代时复用或重新计算专家路由的影响。

| 研究对象 | 项目实现 | 可观察的变化 |
| --- | --- | --- |
| 模型规模 | [26M、81M、251M 配置](./model/configs/) | 层数、隐藏维度、参数量和显存 |
| 单层计算 | [Dense / Top-2 MoE](./model/mingmind_modules.py) | 专家选择、混合权重与路由辅助损失 |
| 推理深度 | [Loop Transformer](./model/loop_mingmind.py) | 残差迭代、缓存数量、生成速度与重复率 |
| 学习目标 | [训练脚本](./trainer/) | 预测正文、模仿回答、比较偏好或优化在线奖励 |
| 对话与评估 | [统一推理](./inference.py) · [对照评估](./eval_loop.py) | 同一权重在不同推理条件下的输出 |

## 1.2　模型如何从续写过渡到对话

预训练从文档中学习条件语言分布。监督微调（Supervised Fine-Tuning，SFT）把多轮对话渲染为一条序列，保留对话上下文，只在助手回复上计算语言模型损失。偏好对齐进一步利用“同一个问题下，哪条回答更好”的信息。

项目实现了两条对齐路径。直接偏好优化（DPO）从离线回答对更新策略。在线强化学习先在偏好对上拟合奖励模型，再让当前策略生成候选回答，由奖励模型评分。LoRA 和白盒蒸馏适合分别研究参数高效适配与小模型迁移，可以独立开展。

```mermaid
flowchart LR
    A["预训练文本"] --> B["预训练模型"]
    B --> C["全参数 SFT"]
    C --> D["DPO"]
    P["偏好对"] --> D
    P --> R["奖励模型"]
    C --> R
    R --> O["PPO 或 GRPO / CISPO"]
    C --> O
    Q["RL 对话提示"] --> O
    C --> L["LoRA 适配"]
    C -->|教师| K["白盒蒸馏"]
    B -->|学生| K
```

*图 1　训练阶段的依赖关系。箭头表示数据或权重依赖。DPO、在线强化学习、LoRA 和蒸馏各自产生独立的模型文件。*

---

<a id="start"></a>

# 2　快速开始

<a id="setup"></a>

## 2.1　准备环境

以下命令都在 **MingMind 项目根目录** 执行。建议使用独立的 Python 3.10 环境。先按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v260) 选择适合本机的版本。下面以 CPU 环境为例。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6 datasets==3.6.0
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

最后一项输出 `False` 时可以继续使用 CPU。使用 NVIDIA GPU 时，将第一条命令换成对应的 CUDA 版本。运行网页和 API 客户端还需要以下依赖。

```bash
python -m pip install "fastapi>=0.115,<1" "uvicorn>=0.30,<1" "httpx>=0.27,<1" "anyio>=4,<5" pydantic==2.11.5 openai==1.59.6
```

数据处理等其他依赖见 [requirements.txt](./requirements.txt)。其中 `torch` 一行已被注释，需要单独安装。

<a id="inference"></a>

## 2.2　使用已有权重

### 1. 向默认模型提问

[统一推理脚本](./inference.py)默认读取 `checkpoints/dpo_moe_251m_identity_thinking_4gpu_20261206/dpo_model.pt` 和旁边的 `tokenizer/`，不会自动下载权重。

```bash
python inference.py --prompt "请用一句话介绍自己。" --greedy --max-new-tokens 96
```

加载成功后，终端会显示参数量 `251,145,984`、模型类型 `MoE` 和对话模式。用下列命令可以在相同的提示、解码方式和生成上限下对照常规推理与循环推理。

```bash
python inference.py --prompt "为什么冰能浮在水面上？" --greedy --max-new-tokens 128
python inference.py --prompt "为什么冰能浮在水面上？" --greedy --max-new-tokens 128 --loop-layers 6 7 --loop-steps 2 --loop-routing fixed
```

完整的 `--checkpoint` 路径可以换成自己导出的 `full_sft_model.pt` 或 `dpo_model.pt`。可用模型及权重对应关系见[模型配置](#configs)。

### 2. 多轮对话与文本续写

```bash
# 交互对话，保留最近两轮完整问答
python inference.py --mode manual --history-turns 2 --max-new-tokens 384

# 切换到 26M 预训练模型，观察它如何接着写
python inference.py --checkpoint checkpoints/pretrain_mini_20261015/pretrain_model.pt --task pretrain --prompt "人工智能是" --greedy --max-new-tokens 48
```

- 手动模式输入 `/clear` 清空历史，输入 `/exit` 或空行退出。默认 `--history-turns 0`，每次提问相互独立。
- `--greedy` 每步选择概率最大的 token。省略时默认使用 `temperature=0.85`、`top_p=0.9`、`top_k=50` 采样。
- CUDA 默认使用 FP16。要在 CPU 上运行，追加 `--device cpu`，此时使用 FP32。
- `--checkpoint` 指向目录时会查找 `latest.pt`。要加载最终导出模型，请写出具体文件名。仅对自己生成的可信完整断点使用 `--trust-checkpoint`。

<a id="web"></a>

### 3. 打开网页对话

在两个终端中分别运行下面的命令。第一个进程加载模型，第二个进程提供网页。

```bash
# 终端 1
python app/serve_api.py
```

```bash
# 终端 2
python app/web_demo.py --no-uds
```

打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。页面显示“服务就绪”后即可提问。网页支持中英文界面、流式回答、停止生成和重新生成。对话保存在当前浏览器，可以在生成设置中调整历史轮数和回复长度。

<details>
<summary>查看网页对话截图</summary>

![明心致思对话页，展示真实模型的一次自我介绍](./assets/readme/web-chat.png)

</details>

<a id="demo"></a>

## 2.3　在 CPU 上跑通三步训练

只需项目自带的 [分词器](./model/mingmind_tokenizer/) 和 [三份示例数据](./assets/readme/)。每份数据只有两条记录，使用 26M Dense 模型，每个阶段各更新一次。三个目录会同时保存模型和优化器状态，请预留约 2 GB 磁盘空间。

### 1. 从随机初始化开始预训练

```bash
python trainer/train_pretrain.py --model-config model/configs/mingmind_26m.json --data-path assets/readme/pretrain.jsonl --output-dir checkpoints/demo_pre --device cpu --dtype float32 --seq-len 128 --batch-size 2 --accumulation-steps 1 --epochs 1 --log-interval 1
```

### 2. 用上一步导出的权重做全参数微调

```bash
python trainer/train_full_sft.py --from-weight checkpoints/demo_pre/pretrain_model.pt --data-path assets/readme/sft.jsonl --output-dir checkpoints/demo_sft --device cpu --dtype float32 --seq-len 128 --batch-size 2 --accumulation-steps 1 --epochs 1 --add-system-ratio 0 --log-interval 1
```

### 3. 用两组候选回答做 DPO，再加载对话模型

```bash
python trainer/train_dpo.py --from-weight checkpoints/demo_sft/full_sft_model.pt --data-path assets/readme/dpo.jsonl --output-dir checkpoints/demo_dpo --device cpu --dtype float32 --seq-len 128 --batch-size 2 --accumulation-steps 1 --epochs 1 --log-interval 1

python inference.py --checkpoint checkpoints/demo_dpo/dpo_model.pt --device cpu --prompt "月光从哪里来？" --greedy --max-new-tokens 16
```

每个阶段的日志都应出现 `step 1`。最后看到 `参数 26,368,512`、`SFT 对话模式` 和 `Dense`，说明导出与重载成功。只训练三步时，模型很可能反复输出同一个字。想了解正式训练使用的样本规模和更新方式，请继续阅读[模型训练](#training)。

> 重跑时请换用新输出目录，并同步修改下一步的输入路径。已有 `latest.pt` 的目录受保护，脚本会提示更换目录或续训。

---

<a id="data"></a>

# 3　数据集介绍

四类数据的区别在于模型从哪里获得监督信号。预训练以文档后续内容为目标，SFT 以已有回答为目标，在线强化学习（RL）在采样之后才得到回答和分数，DPO 则直接读取两条回答的相对偏好。相同的对话历史可以用于多种目标，但每种目标对最后一条消息、截断方式和损失掩码有不同要求。

下表列出本地文件，路径相对于 `Dataset/datasets/mingmind/`。数量按 JSONL 文件的记录行统计，读取时还可能剔除无效样本。小规模文件与完整文件有重叠，不能把两者相加计算独立样本数。

| 类别 | 文件 | 记录数 | 规模 |
| --- | --- | ---: | ---: |
| 预训练 | `pre_mingmind_datasets.jsonl` | 7,012,002 篇 | 10.45 GiB |
| 预训练子集 | `pre_mingmind_mini_datasets.jsonl` | 1,342,379 篇 | 2.00 GiB |
| SFT | `sft_datasets/sft_mingmind_datasets.jsonl` | 16,851,563 条 | 27.74 GiB |
| SFT 子集 | `sft_datasets/sft_mingmind_mini_datasets.jsonl` | 1,685,156 条 | 2.78 GiB |
| RL | `rl_datasets/rlaif.jsonl` | 19,502 条 | 22.65 MiB |
| DPO | `rl_datasets/dpo.jsonl` | 17,166 对 | 51.17 MiB |

## 3.1　预训练数据

[预训练样本](./assets/readme/pretrain.jsonl)每行保存一个 `text` 字段，正文可以包含多个句子。文档边界决定了训练时哪些前文可以参与预测。

```json
{"text":"月球绕地球公转，地球绕太阳公转。月球本身不发光，我们看到的月光来自月球表面反射的太阳光。"}
```

[`PretrainDataset`](./utiles/mm_datasets.py) 按文档独立编码。给定最大长度 $L$，正文保留前 $L-2$ 个 token，首尾分别添加 BOS 和 EOS，再在右侧补齐。当前实现每条样本只使用一个文档，文档之间不拼接。长度为 512 时，一篇长文最多提供 510 个正文 token，短文则会产生较多填充位置。估算实际训练量时，应读取日志中的 `target_tokens`。

预训练小文件来自原始文件前缀，适合检查训练流程。用于正式对照时，应考虑文件原有排列对主题和语言分布的影响。另有 [合并脚本](./Dataset/merge_pretrain_datasets.py) 处理多来源文本。`pre_datasets/` 子目录中的同名合并文件与表中的 701 万篇语料对应不同版本，下面的训练命令使用表中第一份文件。

## 3.2　监督微调数据（SFT）

SFT 以完整对话为单位。项目将不同来源的指令与历史问答统一为 `conversations` 列表，例如 [匠数数据转换](./Dataset/convert_jiangshu_sft.py)会依次保留 `history` 中的问答，再将当前指令与输入合成最后一条用户消息。[Firefly](./Dataset/convert_firefly_sft.py) 的输入、目标分别映射为一轮问答，[ShareGPT](./Dataset/convert_sharegpt_sft.py) 则需要保留消息顺序和角色。

```json
{"conversations":[{"role":"user","content":"月球绕着谁转？"},{"role":"assistant","content":"月球绕着地球公转。"},{"role":"user","content":"那地球呢？"},{"role":"assistant","content":"地球绕着太阳公转。"}]}
```

在这条[多轮样本](./assets/readme/sft.jsonl)中，第二个问题省略了“绕着谁转”。模型预测第二个回答时，需要利用前一轮确定问题指向。两轮助手回复都提供监督信号，而用户问题只作为上下文。若对话在第二轮助手开始前被截断，第一轮的有效回答仍可参与训练。

**部分 Agent 样本和思考（Think）样本已混入 SFT。** 它们与普通问答共享相同的训练入口和样本统计。对于独立保存的 `reasoning_content` 字段，[模板适配代码](./utiles/chat_format.py)会根据模板能力渲染思考文本。模型在这些位置学习生成相应文本，推理时内部循环的次数则由 [Loop Transformer](#loop) 配置控制。两者可以分开研究。当前项目没有独立的工具调用训练集。

[抽样脚本](./Dataset/sample_sft_mingmind.py)以完整对话为单位，使用固定随机种子 `20261024` 无放回抽取约 10% 的记录，保留入选记录的原始顺序。将子集用于第一轮训练、之后继续使用完整集时，应把子集样本的重复曝光计入训练计划。格式细节见 [SFT 数据规范](./Dataset/SFT_FORMAT.md)。

## 3.3　在线强化学习数据（RL）

`rl_datasets/rlaif.jsonl` 记录已有对话和一个空的助手占位。`RLAIFDataset` 检查并移除最后的占位消息，随后由当前策略对同一历史生成一条或多条候选回答。

```json
{"conversations":[{"role":"user","content":"月光从哪里来？"},{"role":"assistant","content":""}]}
```

一条 RL 记录只定义生成的起点。PPO 默认从它采样一个回答，GRPO 默认采样四个。每次更新都会改变后续可能生成的回答，因而统计训练量时需同时记录提示数、采样批次、有效回答 token 数和优化器更新次数。当前两个脚本都默认使用 `rlaif.jsonl`，自备数据也要保留空的末条助手消息。

## 3.4　偏好数据（DPO）

偏好样本由相同的上下文 $x$ 和两条候选回答 $y^+$、$y^-$ 构成。`chosen` 表示标注中更受偏好的回答，`rejected` 表示用于比较的另一条回答。下面给出[简写格式](./assets/readme/dpo.jsonl)。

```json
{"prompt":"月光从哪里来？","chosen":"月光是月球表面反射的太阳光。","rejected":"月球像太阳一样，自己发出可见光。"}
```

[偏好编码器](./utiles/reward_format.py)也接受两个完整的消息列表，要求最后一条助手回答之前的历史完全相同。这个约束保证模型在相同条件下比较两个回答。若历史过长，编码器保留靠近回答的末尾部分。历史预算默认是最大序列长度的一半。

DPO 与奖励模型共享偏好对，但对超长回答的处理略有差别。DPO 保留预算内真实出现的 token，奖励模型为结尾 EOS 预留位置，便于从统一的结束位置读取分数。两种加载器都会剔除编码后完全相同的候选。划分训练集与验证集时，需先按对话历史分组，同一个问题下的所有候选回答都应归入同一集合。

<details>
<summary>本地读取、缓存与路径检查</summary>

所有示例均使用 UTF-8 JSONL。[数据加载器](./utiles/mm_datasets.py)首次读取文件时建立 Arrow 缓存，默认位于 `.cache/huggingface/datasets/`，环境变量 `HF_DATASETS_CACHE` 可用于指定磁盘。`--max-steps` 只限制更新次数，首次建立缓存仍需读取文件。若要检查格式，建议先运行第 2.3 节的小样本。

分词器训练和预训练脚本当前默认指向 `Dataset/datasets/mingmind/sft_mingmind_datasets.jsonl`。本地预训练语料的文件名带 `pre_` 前缀，下文统一显式传入 `--data-path`。SFT、LoRA 和蒸馏示例也显式指定通用 SFT 数据。

</details>

---

<a id="model"></a>

# 4　模型结构

<a id="configs"></a>

## 4.1　架构与参数配置

MingMind 采用仅解码器（Decoder-only）Transformer。设输入为长度 $T$ 的 token 序列 $x_1,\dots,x_T$，模型将联合概率分解为条件概率的乘积。

$$
p_\theta(x_1,\ldots,x_T)=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t})
$$

因果注意力使第 $t$ 个位置的隐状态只能读取当前与先前的有效位置，模型据此预测 $x_{t+1}$。训练时一次前向即可对多个位置计算监督损失。生成时只能逐步确定后续 token，因而缓存已计算的键和值能够减少重复工作。

| 配置文件 | 总参数量 | 层数 | 隐藏维度 | Q / KV 头 | 前馈中间维度 | 每 token 激活参数量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dense 26M](./model/configs/mingmind_26m.json) | 26,368,512 | 8 | 512 | 8 / 2 | 1,408 | 26.37M |
| [Dense 81M](./model/configs/mingmind_81m.json) | 81,239,808 | 12 | 768 | 12 / 4 | 2,048 | 81.24M |
| [MoE 251M](./model/configs/mingmind_moe_251m.json) | 251,145,984 | 12 | 768 | 12 / 4 | 每专家 2,048 | 137.90M |

三个配置都使用 64 维注意力头、7,450 项词表和共享输入输出嵌入。`max_position_embeddings=20480` 定义了位置编码表的容量。预训练与 SFT 常用长度分别为 512 和 1,024，位置表的容量不能直接用来推断长文本效果。

<details>
<summary>本地权重与阶段对应关系</summary>

以下路径相对于 `checkpoints/`。推理时需要同次训练保存的 `tokenizer/`。目录名沿用已有训练记录。

| 结构 | 阶段 | 导出文件 |
| --- | --- | --- |
| Dense 26M | 预训练 | `pretrain_mini_20261015/pretrain_model.pt` |
| Dense 81M | 预训练 | `pretrain_81m_full_4gpu_20261015/pretrain_model.pt` |
| MoE 251M | 预训练 | `pretrain_moe_251m_full_4gpu_20261016/pretrain_model.pt` |
| MoE 251M | 通用 SFT | `full_sft_moe_251m_mini_4gpu_20261024/full_sft_model.pt` |
| MoE 251M | DPO，默认对话模型 | `dpo_moe_251m_identity_thinking_4gpu_20261206/dpo_model.pt` |
| MoE 主干与评分头 | 奖励模型 | `reward_model_sft_head_20261130/reward_model.pt` |

</details>

## 4.2　词嵌入、残差与归一化

[`MingMindModel`](./model/model_mingmind.py) 将输入 ID 映射为 $B\times T\times d$ 的隐状态，其中 $B$ 是批大小，$d$ 是隐藏维度。每层先计算注意力，再计算前馈网络。记第 $\ell$ 层完整变换为 $F_\ell$，它包含两条残差连接。

$$
u = h + \operatorname{Attention}_\ell(\operatorname{RMSNorm}_1(h))
$$

$$
F_\ell(h) = u + \operatorname{FFN}_\ell(\operatorname{RMSNorm}_2(u))
$$

每个子层在输入端进行 RMSNorm。对末维为 $d$ 的向量 $v$，归一化使用其均方根缩放各分量，再乘以可学习的向量 $g$。

$$
\operatorname{RMSNorm}(v)=g\odot v\left(\frac{1}{d}\sum_{j=1}^d v_j^2+\varepsilon\right)^{-1/2},
\qquad \varepsilon=10^{-6}
$$

[实现](./model/mingmind_modules.py)在 FP32 下计算均方值与缩放，随后转回输入精度。全部层执行结束后，模型再做一次 RMSNorm，通过语言模型头投影到词表。设嵌入矩阵为 $E\in\mathbb{R}^{V\times d}$，输出为 $hE^\top$。对于 $V=7450,d=768$，共享权重可省去一份 5,721,600 参数的矩阵。

## 4.3　分组查询注意力与旋转位置编码

### 分组查询注意力（GQA）

查询（Q）决定当前位置要从历史中读取什么，键（K）参与计算相关性，值（V）提供实际聚合的内容。在 251M 模型中，12 个查询头共用 4 组键值，每 3 个查询头对应 1 组键值。三个投影的输出宽度分别为 768、256、256。

| 步骤 | 张量形状，按 251M 模型列出 | 计算细节 |
| --- | --- | --- |
| 查询投影 | `[B, T, 12, 64]` | 按头归一化后施加 RoPE |
| 键投影 | `[B, T, 4, 64]` | 按头归一化并旋转，写入缓存 |
| 值投影 | `[B, T, 4, 64]` | 直接写入缓存 |
| 注意力输出 | `[B, T, 768]` | 拼接 12 个头，再经过输出投影 |

对单个查询头，设对应的共享键值为 $K,V$，因果掩码与填充掩码合并为 $M$。允许读取的位置取 0，被屏蔽的位置取负无穷。

$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{64}}+M\right)V
$$

训练时没有历史缓存，序列从位置 0 开始。增量解码时若已缓存 $P$ 个 token，当前第 $i$ 个查询可访问的最大键位置为 $P+i$，这里的下标从 0 开始。代码显式计算这个偏移，避免将一个新查询错误地对齐到历史开头。`flash_attn=True` 时优先调用 PyTorch SDPA，具体内核由运行环境选择。

### 旋转位置编码（RoPE）

每个头的 Q 和 K 先沿 64 维做 RMSNorm，再将向量的前后两半按维度配对旋转。设旋转矩阵为 $R_m$，位置为 $m,n$ 的查询和键经过旋转后的内积满足

$$
(R_m q)^\top(R_n k)=q^\top R_{n-m}k.
$$

这样，相对位置差可以直接影响注意力分数。默认频率基数为 $10^6$，三个配置均未启用额外的位置缩放。V 保持原始投影值。KV Cache 保存旋转后的 K 和未旋转的 V，按 4 个 KV 头存储，只在注意力计算时扩展到查询头数。

## 4.4　Dense、SwiGLU 与混合专家

### 稠密前馈层

[`FeedForward`](./model/mingmind_modules.py) 使用三组无偏置投影。两条输入分支将隐藏向量映射到中间维度，一条经过 SiLU 后作为门控信号，另一条保留线性投影。两者逐元素相乘后映射回模型宽度。

$$
\operatorname{FFN}(h)=W_{\rm down}\left[
\operatorname{SiLU}(W_{\rm gate}h)\odot (W_{\rm up}h)\right]
$$

在 81M Dense 模型中，每层为所有位置使用同一套前馈参数。251M MoE 中每个专家都使用这个结构，中间维度同为 2,048。

### Top-2 路由与加权合并

设第 $t$ 个位置输入为 $h_t$。路由器以 FP32 计算四个专家的概率 $p_t$，选择概率最大的两个专家组成集合 $S_t$，再对入选概率做一次归一化。

$$
p_t=\operatorname{softmax}(W_rh_t),\qquad
w_{t,i}=\frac{p_{t,i}}{\sum_{j\in S_t} p_{t,j}},\qquad
y_t=\sum_{i\in S_t}w_{t,i}E_i(h_t)
$$

例如，路由概率为 $(0.48,0.32,0.15,0.05)$ 时，前两个专家分别以 0.60、0.40 参与输出。代码先收集分给各专家的位置，再把计算结果按原位置加回。一个微批内不同 token 可能合计触发全部专家。

### 负载均衡与参数量

若大量位置持续集中到少数专家上，其他专家得到的训练信号就会减少。设 $f_i$ 是分配给专家 $i$ 的槽位数占全部 Top-2 槽位的比例，$\bar p_i$ 是筛选前该专家在所有位置上的平均概率。每层使用以下辅助项。

$$
\mathcal L_{\rm aux}^{(\ell)}=\lambda E\sum_{i=1}^{E} f_i\bar p_i,
\qquad E=4,\quad\lambda=0.0005
$$

主干将各层辅助项求和。当前实现按本次前向展平后的全部位置统计路由，包含填充位置。语言模型标签中的 `-100` 只控制监督损失。因此，在比较不同长度分布下的路由统计时，也要关注填充比例。

以 251M 为例，单个专家有 $3\times768\times2048=4{,}718{,}592$ 个参数。嵌入、注意力、归一化与路由器合计 24,653,568 个公共参数。加上 12 层各 4 个专家得到 251,145,984 个总参数，仅计入每层选中的两个专家则为 137,899,776。DDP 的每张卡仍然存放完整模型。

<a id="loop"></a>

## 4.5　Loop Transformer 与逐层循环推理

### 4.5.1　计算次序与残差步长

标准前向中，第 $\ell$ 层将输出直接交给第 $\ell+1$ 层。MingMind 的 [`LoopConfig.run`](./model/loop_mingmind.py) 允许把指定层的输出重新送入本层。一次迭代包含注意力、前馈网络以及两次残差相加。循环次数由调用者指定，不依赖模型生成的文字或结束标记。

设 $S$ 为选中的层集合，$K$ 为每个选中层的总执行次数。进入该层时的状态为 $h^{(0)}$，一次更新为

$$
h^{(j+1)}=h^{(j)}+\alpha\left[F_\ell(h^{(j)})-h^{(j)}\right],
\qquad j=0,\ldots,K-1.
$$

代码用 `torch.lerp` 在原状态与完整块输出之间做线性插值。默认 $\alpha=1/K$。以 $K=2$ 为例，第一次只加入一半残差，第二次在更新后的状态上重新计算注意力和前馈增量。由于 $F_\ell$ 是非线性变换，两次半步通常与一次完整计算得到不同的结果。

![以第六、七层各计算两次为例，展示前向执行顺序、共享参数和独立缓存](./assets/readme/loop-architecture.svg)

*图 2　12 层模型的一次前向。第 6 层连续执行两次，完成后第 7 层再连续执行两次。相同层的两次执行共享权重，分别读取自己的历史 KV。*

层号从 1 开始计数，$K$ 包含第一次执行。给定原始层数 $L$，实际执行的 Transformer 块次数为

$$
D=L+|S|(K-1).
$$

当 $L=12$、$S=\{6,7\}$、$K=2$ 时，实际顺序为 `1 … 5 → 6 → 6 → 7 → 7 → 8 … 12`，总计 14 次块计算。最后的 RMSNorm 和词表投影仍各执行一次。`--loop-steps 1` 直接使用原有计算路径。

### 4.5.2　固定路由与动态路由

对 MoE 模型而言，同一位置再次进入某层时，隐状态已经改变。此时是否更换专家，构成了第二个可独立控制的实验变量。

| 选项 | 第一次迭代 | 同层后续迭代 | 新生成的 token |
| --- | --- | --- | --- |
| `fixed` | 计算并保存 Top-2 专家编号与归一化权重 | 复用编号和权重，按新隐状态重新计算专家输出 | 重新路由 |
| `dynamic` | 计算 Top-2 路由 | 每次根据新隐状态重新计算路由和权重 | 重新路由 |

固定路由的生命周期限于同一层、同一次前向。它只复用路由结果，注意力和专家网络仍参与每次计算。Dense 层没有专家选择，两种设置对其前馈计算没有影响。

### 4.5.3　为何每次迭代需要独立缓存

考虑第 6 层在历史位置 $t$ 的两次迭代。第一次的 K、V 来自第 5 层输出，第二次的 K、V 来自第 6 层更新后的状态。解码位置 $t+1$ 时，若两次迭代共用一个缓存，其中一次就会读取与完整序列前向不同的历史表示。

因此，预填充和逐 token 解码采用同一执行顺序。每次迭代使用独立缓存，所有迭代共享 token 的位置编号。增加循环会增加缓存组数，每组的序列长度仍等于实际上下文长度。切换层号、次数、步长或路由模式时，需要重新处理提示词。

设每个缓存元素占 $b$ 字节，批大小为 $B$，已缓存 $T$ 个 token，KV 头数为 $H_{\rm kv}$，头维度为 $d_h$。只计 K、V 两个张量的理论存储量为

$$
M_{\rm KV}=2BDTH_{\rm kv}d_h b.
$$

对于 251M 模型、单条 1,024 token 序列、每元素 2 字节的缓存，原模型为 12 MiB，第 6、7 层各执行两次为 14 MiB，全部层执行两次为 24 MiB。这里不含权重、临时张量和运行时开销。

### 4.5.4　调用方式与实现边界

```bash
python inference.py --mode manual --greedy --loop-layers 6 7 --loop-steps 2 --loop-alpha 0.5
python inference.py --prompt "甲比乙高，乙比丙高。丙比甲高吗？" --greedy --max-new-tokens 64 --loop-layers 5 6 7 8 --loop-steps 2 --loop-routing dynamic
```

当前循环实现仅在推理时启用。直接调用模型前向时需同时设置 `model.eval()` 并关闭梯度。训练与网页服务默认沿用常规路径。循环次数和层集合由外部参数确定，模型没有训练独立的停止判别器。`--no-cache` 可用于检查完整重算与增量解码的一致性，具体测试见 [test_loop_mingmind.py](./tests/test_loop_mingmind.py)。

---

<a id="training"></a>

# 5　模型训练

下文按训练依赖组织。使用现有分词器时可以从预训练开始，已有预训练权重时可以直接进入 SFT。示例中的 `run_*` 表示新实验的输出目录。第 7 节单独报告历史实验使用的数据划分和指标，示例命令用于说明如何组织一次新训练。

## 5.1　分词器训练与词表约束

[分词器训练脚本](./trainer/train_tokenizer.py)使用字节级 BPE。初始符号覆盖完整字节表，训练过程反复将高频相邻符号对合并为更长的符号。对于相同的序列长度上限，切分方式决定了模型一次能看到的正文范围。词表扩大会增加输入嵌入与输出投影的规模，因此比较不同词表时还要控制模型参数预算。

脚本以流式方式扫描语料，按正文哈希划出检查候选，再依据语料体积抽样。默认目标为约 256 MiB 正文，最低合并频次为 2，目标词表大小为 7,450。训练分词器时的字符分块只控制 BPE 处理粒度。语言模型训练的序列长度由 `--seq-len` 单独指定。

| 标记 | ID | 用途 |
| --- | ---: | --- |
| `<&#124;endoftext&#124;>` | 0 | 文档结束标记 |
| `<&#124;im_start&#124;>` | 1 | BOS，消息开始 |
| `<&#124;im_end&#124;>` | 2 | EOS，消息结束 |
| `<&#124;pad&#124;>` | 3 | 补齐序列，训练时忽略 |

```bash
python trainer/train_tokenizer.py --data-path Dataset/datasets/mingmind/pre_mingmind_datasets.jsonl --output-dir model/tokenizer_experiment --sample-mb 256 --vocab-size 7450
```

这条命令使用独立目录，保留[已有词表](./model/mingmind_tokenizer/)。如果要用新词表训练，请在预训练和后续 SFT 中同时指定 `--tokenizer-dir model/tokenizer_experiment`。词表长度相同不能保证 ID 语义一致。推理会核对 `tokenizer.json` 哈希、特殊标记 ID，以及对话权重中记录的模板哈希。

## 5.2　预训练目标与批次构造

[`train_pretrain.py`](./trainer/train_pretrain.py) 从随机初始化出发，使用因果语言建模目标。设 $\mathcal I$ 为移位后有效的监督位置集合，模型最小化

$$
\mathcal L_{\rm LM}=-\frac{1}{|\mathcal I|}
\sum_{(b,t)\in\mathcal I}\log p_\theta(x_{b,t+1}\mid x_{b,\le t}).
$$

数据集返回等长的输入和标签，填充位置的标签为 `-100`。模型内部用 `logits[:, :-1]` 对齐 `labels[:, 1:]`。例如，输入 `[BOS, 月, 光, EOS, PAD]` 时，前三个有效预测目标依次为“月”“光”和 EOS。这里按字符示意，真实边界由分词器决定。若在数据集中再次移位，目标就会错开一位。

Dense 模型直接优化该损失。MoE 训练将第 4.4 节的各层辅助项加入总损失，验证时仅汇总有效目标的语言模型交叉熵，困惑度由其指数得到。日志里的训练损失与验证困惑度需按各自的定义解释。

以下多行命令采用 Linux Bash 语法，使用单机四卡 DDP。单卡运行可将 `torchrun --standalone --nproc_per_node=4` 替换为 `python`，再按显存调整批次。

```bash
torchrun --standalone --nproc_per_node=4 trainer/train_pretrain.py \
  --model-config model/configs/mingmind_moe_251m.json \
  --data-path Dataset/datasets/mingmind/pre_mingmind_datasets.jsonl \
  --output-dir checkpoints/run_pretrain \
  --epochs 2 --seq-len 512 --batch-size 4 --accumulation-steps 32 \
  --dtype float16 --learning-rate 3e-4
```

这组参数每次完整更新处理 $4\times4\times32=512$ 篇文档。长度上限为 512，单条序列移位后最多有 511 个目标，因而完整更新的有效目标数最多为 261,632。实际数量由正文长度决定。训练完成后生成 `checkpoints/run_pretrain/pretrain_model.pt`，可用 `--task pretrain` 进行续写。

## 5.3　全参数监督微调

[`train_full_sft.py`](./trainer/train_full_sft.py) 根据前一阶段权重内的配置重建模型，严格加载参数，重新创建优化器。SFT 沿用语言模型交叉熵，改变的是有效目标集合 $\mathcal I$。下表用一轮问答说明哪些位置对损失有贡献。

| 模板中的位置 | 作为后文上下文 | 作为预测目标 |
| --- | --- | --- |
| 系统提示、用户问题及其边界 | 是 | 否 |
| 助手消息头 | 是 | 否 |
| 助手正文以及样本中已有的思考文本 | 是 | 是 |
| 助手回复末尾的真实 EOS 与紧随的换行 | 是 | 是 |
| 右侧填充 | 否 | 否 |

训练先对整段对话渲染模板，再按长度截断。如果真实回答尚未结束就达到长度上限，数据集不会在截断处补造 EOS。长问题可能占满序列，导致一个样本没有有效回答。如果整个梯度累积窗口都没有有效目标，脚本会报错，此时应检查渲染后的对话长度和助手位置。

```bash
torchrun --standalone --nproc_per_node=4 trainer/train_full_sft.py \
  --from-weight checkpoints/run_pretrain/pretrain_model.pt \
  --data-path Dataset/datasets/mingmind/sft_datasets/sft_mingmind_mini_datasets.jsonl \
  --output-dir checkpoints/run_sft \
  --epochs 2 --seq-len 1024 --batch-size 2 --accumulation-steps 64 \
  --dtype float16 --learning-rate 1e-5
```

在上述设置下，长度从 512 增至 1,024，每卡微批次从 4 减至 2，累积次数升至 64。每次完整更新仍包含 512 条样本，但每条对话只有部分位置贡献监督，不能仅凭相同的样本数判断两个阶段获得了相同数量的训练信号。

默认 `--add-system-ratio 0.2` 允许对符合条件且缺少系统消息的训练样本随机补入提示。`--empty-think-ratio 0.2` 控制已有特定空思考块的保留概率。若希望保留原始消息分布，可设置 `--add-system-ratio 0 --empty-think-ratio 1`。验证集使用后一组确定性设置。

完成后可使用下列命令直接检查模型是否能按对话模板生成并正常结束。

```bash
python inference.py --checkpoint checkpoints/run_sft/full_sft_model.pt --prompt "月光从哪里来？" --greedy --max-new-tokens 128
```

### 从子集扩展到完整 SFT 语料

项目还保留了从 168 万条子集切换到约 1,685 万条完整对话的训练配置。此时训练数据和学习率日程都发生变化。下面从子集阶段导出的模型初始化，把全量阶段写入独立目录，重新建立优化器与数据采样器。

```bash
torchrun --standalone --nproc_per_node=4 trainer/train_full_sft.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --tokenizer-dir checkpoints/run_sft/tokenizer \
  --data-path Dataset/datasets/mingmind/sft_datasets/sft_mingmind_datasets.jsonl \
  --output-dir checkpoints/run_sft_full \
  --epochs 2 --seq-len 1024 --batch-size 2 --accumulation-steps 64 \
  --dtype float16 --learning-rate 1e-5
```

为了让后续实验能分别运行，下文统一引用 `run_sft`。若选用完整语料阶段的模型，请将对应的对话权重路径改为 `checkpoints/run_sft_full/full_sft_model.pt`。若需比较两轮训练效果，应在抽取子集之前留出一组独立验证对话。

## 5.4　LoRA 低秩适配

[LoRA 实现](./model/model_mingmind_lora.py)冻结原模型的线性投影 $W$，并行增加两个低秩矩阵。对于输入 $x$，实际前向计算为

$$
y=Wx+B(Ax),\qquad A\in\mathbb R^{r\times d_{\rm in}},\quad
B\in\mathbb R^{d_{\rm out}\times r}.
$$

$A$ 从标准差 0.02 的正态分布初始化，$B$ 从零开始，所以挂载适配器时输出保持不变。当前实现直接叠加 $BA$，没有额外的秩缩放项。默认只适配 `q_proj` 和 `v_proj`。在 12 层 768 维的 GQA 模型上，V 投影的输出宽度为 256。取 $r=16$ 时，新增可训练参数为

$$
12\times16\times[(768+768)+(768+256)]=491{,}520.
$$

[训练脚本](./trainer/train_lora.py)复用 SFT 数据和监督掩码。下面以通用对话权重为基础，执行两次更新以检查挂载、训练与合并。

```bash
python trainer/train_lora.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --data-path Dataset/datasets/mingmind/sft_datasets/sft_mingmind_mini_datasets.jsonl \
  --output-dir checkpoints/run_lora --rank 16 --target-modules q_proj v_proj \
  --epochs 1 --seq-len 1024 --batch-size 2 --accumulation-steps 4 \
  --learning-rate 1e-4 --max-steps 2
```

`lora.pt` 只保存适配器矩阵，需要配套的基础模型、目标层和秩。导出时以 FP32 计算 $W+BA$，生成可直接推理的 `full_sft_model.pt`。低秩适配减少需要梯度和优化器状态的参数量，前向过程仍要加载基础模型并计算相应的激活。

## 5.5　白盒知识蒸馏

蒸馏利用教师在词表上的完整预测分布。两个候选词即使都没有出现在标注中，教师也可能给它们分配截然不同的概率。学生在拟合真实答案的同时，可以学习这些相对偏好。

[`train_distillation.py`](./trainer/train_distillation.py)要求学生模型参数量小于教师，双方使用相同的 `tokenizer.json`。输入按教师模板统一渲染。教师处于评估模式且不参与反向传播，只有学生参数加入优化器。设 $p_T,q_T$ 分别为教师与学生 logits 除以温度 $T$ 后的 softmax 分布，目标为

$$
\mathcal L_{\rm KD}=
\alpha\mathcal L_{\rm CE}+
(1-\alpha)T^2D_{\rm KL}(p_T\Vert q_T)+
\mathcal L_{\rm aux}^{\rm student}.
$$

交叉熵与 KL 均只在有效的助手目标上计算。温度越高，分布越平缓，$T^2$ 用于补偿温度对梯度尺度的影响。KL 方向为教师到学生，使用完整词表和 FP32 对数概率。Dense 学生的辅助项为零。教师的路由损失不进入训练目标。

```bash
python trainer/train_distillation.py \
  --teacher-weight checkpoints/run_sft/full_sft_model.pt \
  --student-weight checkpoints/pretrain_81m_full_4gpu_20261015/pretrain_model.pt \
  --data-path Dataset/datasets/mingmind/sft_datasets/sft_mingmind_mini_datasets.jsonl \
  --output-dir checkpoints/run_distill --alpha 0.5 --temperature 1.5 \
  --epochs 1 --seq-len 384 --batch-size 2 --accumulation-steps 4 \
  --learning-rate 5e-6 --max-steps 2
```

该示例假定 `run_sft` 为 251M MoE，并使用与 81M 学生相同的内置词表。训练输出 `distillation_model.pt` 和教师模板。验证日志中的 `val_loss` 是学生对真实标签的交叉熵，另有 KL 与混合目标指标。LoRA 和蒸馏示例都限制为两步，正式训练时移除 `--max-steps 2` 并更换输出目录。历史蒸馏短测及模板校验细节见[蒸馏记录](./trainer/README_distillation.md)。

## 5.6　优化器、多卡同步与断点恢复

[训练公共函数](./trainer/trainer_utils.py)使用 AdamW，动量系数为 $(0.9,0.95)$。预训练和全参数 SFT 默认对矩阵参数采用 0.1 的权重衰减，一维参数免衰减。学习率按计划更新次数安排，默认预热比例为 3%，随后按余弦曲线衰减至峰值的 10%。FP16 训练先解除梯度缩放，再按默认范数阈值 1.0 裁剪。若发生梯度溢出，优化器跳过该次更新，学习率日程也不向前推进。

**不同微批次应当如何加权？** 假设一批对话只有 20 个有效回答 token，另一批有 180 个。若直接平均两个批次的平均损失，第一个批次中每个 token 的权重将是第二个批次的 9 倍。MingMind 在预训练、SFT 等阶段先统计整个梯度累积窗口的有效目标数，再按 token 数归一化。

设进程数为 $W$，当前微批次有效目标数为 $n_i$，所有进程在该次更新中共有 $N$ 个有效目标。每个微批次的平均损失乘以 $Wn_i/N$ 后反向传播，DDP 在同步时再除以 $W$。这样得到全局 token 平均梯度，最后不足完整累积次数的窗口也使用实际计数。偏好对与在线强化学习的归一化单位另见第 6 节。

| 文件 | 用途 |
| --- | --- |
| `pretrain_model.pt`、`full_sft_model.pt`、`dpo_model.pt` | 各阶段的导出模型，可直接推理或作为下一阶段的初始化权重 |
| `latest.pt` | 同阶段续训所需的模型、优化器、训练位置和随机数状态 |
| `tokenizer/` | 本次训练所用的词表与模板 |
| `model_config.json`、`run_config.json` | 模型结构和启动参数 |
| `metrics.jsonl` | 逐步记录损失、学习率、梯度范数、吞吐和可选验证指标 |

跨阶段使用 `--from-weight` 初始化新任务。恢复同一阶段时，在原命令末尾追加 `--resume` 和断点路径，例如 `--resume checkpoints/run_sft/latest.pt`。模型结构、语料、进程数、梯度累积和学习率日程都参与恢复校验。DPO 和在线训练还需要原始参考策略等依赖。完整断点含优化器与随机状态，只应加载可信来源的文件。

---

<a id="alignment"></a>

# 6　强化学习与偏好对齐

偏好对齐需要回答两个问题。第一，如何从候选回答的排序中获得训练信号？第二，如何让这种信号影响模型下一次生成？DPO 将两个问题合并为一个离线优化目标。在线训练则先拟合评分函数，再用当前模型采样获得新回答，根据评分更新生成策略。

| 方法 | 监督来源 | 更新对象 | 归一化单位 | 导出物 |
| --- | --- | --- | --- | --- |
| DPO | 固定偏好对 | 对话模型 | 偏好对 | `dpo_model.pt` |
| 奖励建模 | 固定偏好对 | 线性评分头 | 偏好对 | `reward_model.pt` |
| PPO | 每个提示采样一条回答并评分 | 策略与价值模型 | 有效回答 token | `ppo_model.pt` |
| GRPO | 同一提示下多条回答的相对得分 | 策略 | 先按回答内 token，再按回答 | `grpo_model.pt` |
| CISPO | 与 GRPO 共用采样和优势估计 | 策略 | 与 GRPO 相同 | `grpo_model.pt` |

## 6.1　直接偏好优化（DPO）

设 $x$ 是历史对话，$y$ 是最后一条助手回复，$\pi_\theta$ 是正在更新的策略，$\pi_{\rm ref}$ 是训练开始时冻结的参考模型。[DPO 脚本](./trainer/train_dpo.py)只在最后一条回答的有效位置求和，得到序列对数概率。

$$
s_\theta(x,y)=\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t})
$$

这里对每条回答求和，不做长度平均。历史只作为条件输入。给定参考模型后，定义隐式奖励及偏好间隔

$$
r_\theta(x,y)=\beta[s_\theta(x,y)-s_{\rm ref}(x,y)],\qquad
m=r_\theta(x,y^+)-r_\theta(x,y^-).
$$

项目默认 $\beta=0.1$。偏好损失鼓励 $m$ 增大，MoE 策略另加路由辅助项。

$$
\mathcal L_{\rm DPO}=-\mathbb E_{(x,y^+,y^-)}\log\sigma(m).
$$

相对于初始模型，策略既可以提高优选回答的概率，也可以降低另一条回答的概率。假设两个序列的对数概率相对参考分别变化 $+2$ 和 $-1$，则 $m=0.3$，该对的损失约为 0.554。策略与参考完全一致时，间隔为零，单对损失为 $\log 2\approx0.693$。代码用严格大于零统计偏好命中，所以此时平局也会记作未命中。

[`DPODataset`](./utiles/mm_datasets.py) 将一个微批中的优选回答排在前半部，其他回答排在后半部，动态补齐到批内最长序列。参考模型在无梯度模式下计算两类候选的分数。策略模型计算同一批候选，并按全卡实际偏好对数累计梯度。`--batch-size 1` 表示每卡一对，前向实际有两条序列。

```bash
torchrun --standalone --nproc_per_node=4 trainer/train_dpo.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --data-path Dataset/datasets/mingmind/rl_datasets/dpo.jsonl \
  --output-dir checkpoints/run_dpo \
  --epochs 1 --seq-len 1024 --batch-size 1 --accumulation-steps 8 \
  --dtype float16 --learning-rate 5e-7 --beta 0.1

python inference.py --checkpoint checkpoints/run_dpo/dpo_model.pt --mode manual --history-turns 2
```

示例直接使用本地偏好文件。若需要报告验证指标，请按第 3.4 节先划分互斥的历史集合，再同时传入 `--data-path` 与 `--val-data-path`。示例从第 5 节的通用 SFT 接续，历史 DPO 实验使用了进一步微调的对话权重和单独划分的数据集。

## 6.2　奖励模型与成对排序

在线强化学习需要为新生成的回答打分。[`MingMindForRewardModel`](./model/model_reward_mingmind.py)从全参数 SFT 权重复制语言模型主干，用带偏置的标量头替换词表输出头。设 $h_{\rm last}$ 为候选序列最后一个有效 token 的隐状态，则评分为

$$
R_\phi(x,y)=w^\top h_{\rm last}+b.
$$

[奖励训练脚本](./trainer/train_reward_model.py)冻结整个主干并保持评估模式，只更新 $w,b$。当隐藏维度为 768 时，评分头有 769 个可训练参数。训练数据在回答末尾保留 EOS，评分位置通过注意力掩码确定，填充位置不参与取值。

对于同一历史下的两个候选，训练使用 Bradley–Terry 成对排序目标

$$
\mathcal L_{\rm RM}=-\mathbb E\log\sigma\left(R_\phi(x,y^+)-R_\phi(x,y^-)\right).
$$

训练时使用原始分数。这个损失约束同一问题下的分数差，无法将某个分数直接解释为回答正确的概率。在线训练时，[评分封装](./trainer/trainer_utils.py)使用奖励模型自己的词表和长度预算重新编码候选，默认将返回值截到 $[-3,3]$，限制极端分数的影响。

```bash
python trainer/train_reward_model.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --data-path Dataset/datasets/mingmind/rl_datasets/dpo.jsonl \
  --output-dir checkpoints/run_reward --seq-len 1024 --max-prompt-length 512 \
  --batch-size 2 --accumulation-steps 4 --epochs 1 --learning-rate 1e-5
```

## 6.3　在线采样、策略比率与参考约束

PPO、GRPO 和 CISPO 共享 [`TorchRolloutEngine`](./trainer/rollout_engine.py)。一次 rollout 表示当前策略对一批提示生成候选回答，并保留随后更新所需的 token、掩码和旧策略对数概率。它可能对应多次优化器更新。

1. **编码提示。** 对话模板保留等待生成的助手消息头。历史超出预算时从左侧截断，同批提示从左侧补齐，使每条提示的最后一个位置都能预测第一个回答 token。
2. **生成候选。** 策略暂时切到评估模式。默认温度为 0.8，`top_k=0`、`top_p=1`，在完整词表上采样。旧策略、参考模型和更新中的策略使用相同温度计算动作概率。
3. **确定有效动作。** 生成出的首个 EOS 也属于动作。它之后的填充位置由 `completion_mask` 排除。若回答达到长度上限，则保留实际生成的整段内容。
4. **评分与更新。** 冻结的奖励模型为每个回答提供一个分数。策略在同一条采样轨迹上重新计算动作概率，用当前策略与旧策略的比率控制更新幅度。

这里有两种比较。$\pi_{\rm old}$ 表示本批采样时的策略，训练只需保留它在已采样动作上的对数概率。$\pi_{\rm ref}$ 则在整个实验中保持初始权重，用于衡量策略相对训练起点的偏移。记动作 $a_t$ 为下一个 token，状态 $s_t$ 为其之前的全部上下文。

$$
\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\rm old}(a_t\mid s_t)},\qquad
d_t=\log\pi_{\rm ref}(a_t\mid s_t)-\log\pi_\theta(a_t\mid s_t).
$$

代码对 $d_t$ 的上界取 20，并使用 $k_t=\exp(d_t)-1-d_t$ 作为逐 token 的参考 KL 估计项。该项直接加入损失。PPO 与 GRPO 的概率比也在对数域施加上界 20，以控制指数运算的数值范围。默认提示上限为 384，最多生成 128 个 token，两者共同决定策略所需的上下文容量。

## 6.4　PPO 与价值估计

[近端策略优化（PPO）](./trainer/train_ppo.py)对每个提示采样一个回答。奖励模型只给完整回答一个分数，而策略必须学习每一步应该如何调整。这就需要价值模型（Critic）估计从当前前缀继续生成能获得的回报。项目从初始策略深拷贝一份独立主干，附加零初始化的线性价值头，与生成策略（Actor）共同训练。

### 终局奖励与广义优势估计

设本次回答有 $T$ 个有效动作。最后一个动作获得奖励 $r_T=R_\phi(x,y)$，其余 $r_t=0$。EOS 和长度上限都结束本次轨迹，终止状态价值取零。旧价值预测在每个动作发生前读取。广义优势估计（GAE）由末尾向前递推。

$$
\delta_t=r_t+\gamma V_{\rm old}(s_{t+1})-V_{\rm old}(s_t),\qquad
A_t=\delta_t+\gamma\lambda A_{t+1}.
$$

默认 $\gamma=1$、$\lambda=0.95$。先用未标准化的优势构造回归目标 $G_t=A_t+V_{\rm old}(s_t)$，再在全卡本批有效回答位置上标准化策略使用的优势。这样可以保留价值目标的原始分数尺度。

### 策略约束、价值裁剪与早停

给定策略优势 $\hat A_t$，PPO 使用以下裁剪目标，默认 $\epsilon=0.2$。

$$
\ell_{\rm clip}(t)=-\min\left[
\rho_t\hat A_t,\,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\right].
$$

价值预测也限制相对于旧价值的变化。令 $\tilde V_t=V_{\rm old}+\operatorname{clip}(V_t-V_{\rm old},-0.2,0.2)$，价值损失取两个平方误差中较大的一项。

$$
\ell_V(t)=\frac12\max\left[(V_t-G_t)^2,(\tilde V_t-G_t)^2\right].
$$

项目按有效回答 token 平均 $\ell_{\rm clip}+0.5\ell_V+0.02k_t$，再计入 Actor 与 Critic 的 MoE 辅助损失。两者峰值学习率分别为 $3\times10^{-7}$ 和 $5\times10^{-7}$。同一批样本默认打乱后更新两轮。

训练另行监控 $\frac12\operatorname{mean}[(\log\rho_t)^2]$，它比较当前策略和本批旧策略。当该近似量超过默认阈值 0.25 时，脚本丢弃当前累积组梯度并结束这批样本的后续更新。日志中的 `reference_kl` 衡量相对初始模型的偏移，`approx_kl` 用于判断单批更新是否过大。

```bash
python trainer/train_ppo.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --reward-model-path checkpoints/run_reward/reward_model.pt \
  --data-path Dataset/datasets/mingmind/rl_datasets/rlaif.jsonl \
  --output-dir checkpoints/run_ppo --ppo-update-iters 2 --max-rollouts 1
```

完整断点保留 Actor 与 Critic。推理文件 `ppo_model.pt` 只导出生成策略。

## 6.5　GRPO 与组内相对优势

[组相对策略优化（GRPO）](./trainer/train_grpo.py)对同一提示独立采样 $G$ 个回答，默认 $G=4$。同组候选共享问题，可以用组内平均分作为基线，省去独立的 Critic。设组内奖励为 $R_1,\ldots,R_G$，程序按总体标准差计算

$$
A_i=\frac{R_i-\bar R}{\sqrt{\frac1G\sum_{j=1}^G(R_j-\bar R)^2}+10^{-4}}.
$$

例如四条回答得分为 $(0,1,1,2)$，优势约为 $(-1.414,0,0,1.414)$。同一回答的每个有效 token 使用同一个优势。组内全部同分时，策略项的优势为零，参考 KL 和路由辅助项仍可能产生梯度。因此，观察平均奖励时也要检查 `reward_spread` 和 `tied_group_fraction`。

GRPO 复用第 6.4 节的裁剪策略项，默认参考 KL 系数为 0.1。设第 $i$ 个回答有 $T_i$ 个有效 token，则每个问题的损失可写成

$$
\mathcal L_{\rm GRPO}=
\frac1G\sum_{i=1}^G\frac1{T_i}\sum_{t=1}^{T_i}
[\ell_{\rm clip}(i,t)+0.1k_{i,t}]+\mathcal L_{\rm aux}.
$$

每个回答先在内部取平均，每条回答对总体目标的权重相同。PPO 使用全批有效 token 平均，较长回答会贡献更多位置。比较两者的损失时应同时报告回答长度。

```bash
python trainer/train_grpo.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --reward-model-path checkpoints/run_reward/reward_model.pt \
  --data-path Dataset/datasets/mingmind/rl_datasets/rlaif.jsonl \
  --output-dir checkpoints/run_grpo --loss-type grpo \
  --num-generations 4 --max-rollouts 1
```

## 6.6　CISPO 的重要性权重裁剪

MingMind 在同一训练脚本中通过 `--loss-type cispo` 切换策略损失。CISPO 使用与 GRPO 相同的采样组、奖励标准化、参考约束和回答级平均方式。区别在于重要性比率如何参与反向传播。

$$
w_t=\operatorname{stopgrad}(\min(\rho_t,c)),\qquad
\ell_{\rm CISPO}(t)=-w_t A_i\log\pi_\theta(a_t\mid s_t).
$$

默认上限 $c=5$，由 `--epsilon-high` 设置。当前实现只限制权重上界，并将该权重从计算图中分离。即使比率超过上限，损失仍通过当前策略的对数概率传递梯度。GRPO 则对两个候选目标取较小值，在部分越界区域会停止继续增大策略更新。

```bash
python trainer/train_grpo.py \
  --from-weight checkpoints/run_sft/full_sft_model.pt \
  --reward-model-path checkpoints/run_reward/reward_model.pt \
  --data-path Dataset/datasets/mingmind/rl_datasets/rlaif.jsonl \
  --output-dir checkpoints/run_cispo --loss-type cispo \
  --num-generations 4 --epsilon-high 5 --max-rollouts 1
```

两种损失均由 GRPO 脚本导出 `grpo_model.pt`，需用不同输出目录保存。三个在线示例都将 `--max-rollouts` 限制为 1，便于检查采样、评分和权重导出。正式训练时可删除此参数并使用新目录。显存紧张时可通过 `--reward-device cpu` 将评分移到 CPU。

---

<a id="evaluation"></a>

# 7　实验记录与分析

## 7.1　训练规模与计算开销

下表汇总 251M MoE 各项历史实验。不同实验使用的目标函数和数据划分各不相同。预训练与 SFT 的末次训练损失只表示该次更新的观察值，不能将差值解释为同一任务上的提升。

| 训练任务 | 样本规模 | 训练轮数 | 成功更新次数 | 记录说明 |
| --- | ---: | ---: | ---: | --- |
| 预训练 | 7,012,002 篇 | 2 | 27,384 | 末次训练损失 2.190 |
| 通用 SFT 子集 | 1,685,156 条 | 2 | 6,584 | 末次训练损失 1.479 |
| 奖励模型 | 17,145 个有效偏好对 | 1 | 2,143 | 冻结主干，仅更新 769 个评分头参数 |
| DPO | 15,426 个有效训练对 | 1 | 479 | 最后一次有验证记录的更新是第 400 步 |

奖励模型训练使用整份偏好语料，编码后剔除 21 对。DPO 实验先按对话历史划分数据。原始 17,166 对中有 17,050 个不同历史，训练和验证各有 15,345 和 1,705 个历史，二者无交集。两种实验使用了同一来源，评估在线强化学习时还需检查奖励模型是否接触过评测数据。

下表另列项目在 RTX 2080 Ti 上的短测。数值为 PyTorch 记录的峰值已分配显存，多卡时列出单卡数值。实际还要为 CUDA 上下文、通信和显存分配器预留空间。

| 实验 | GPU 数 | 序列长度 | 每卡微批次 | 梯度累积 | 峰值已分配显存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 81M Dense 预训练 | 1 | 512 | 8 | 16 | 4.23 GiB |
| 251M MoE Top-2 预训练测试 | 1 | 512 | 8 | 2 | 8.51 GiB |
| 251M MoE Top-2 DDP 测试 | 4 | 512 | 8 | 2 | 最大 9.45 GiB |
| 251M MoE 全参数 SFT | 4 | 1,024 | 2 | 64 | 主卡 7.41 GiB |

详见 [预训练记录](./trainer/PRETRAIN.md)、[MoE 测试](./tests/MOE_TEST.md) 和 [SFT 记录](./trainer/FULL_SFT.md)。显存紧张时，可以先减小每卡微批次，再增加累积次数以保持每次更新的样本量。

## 7.2　DPO 验证结果

DPO 划分产生 15,444 个原始训练对和 1,722 个原始验证对。编码后分别过滤 18 对和 3 对，得到 15,426 个训练对和 1,719 个验证对。该次四卡训练对每个进程最多评估 20 个批次、每批 1 对，因此每次记录都来自同一批 80 个验证对。

| 更新步 | 验证偏好损失 ↓ | 偏好命中率 ↑ | 平均隐式奖励间隔 ↑ |
| ---: | ---: | ---: | ---: |
| 100 | 0.6252 | 63.75% | 0.2314 |
| 200 | 0.6064 | 67.50% | 0.3321 |
| 300 | 0.5883 | 72.50% | 0.3832 |
| 400 | 0.5867 | 68.75% | 0.4025 |

第 300 步到第 400 步，平均间隔增大，但命中数从 58 对降到 55 对。命中率只计间隔的正负，损失还受间隔大小影响，二者可以向不同方向变化。记录不足以给出最终导出权重在全部 1,719 对上的准确率。偏好排序也不能替代自由问答的正确性评测。

<a id="loop-evaluation"></a>

## 7.3　Loop Transformer 对照实验

### 实验设计

使用同一份 12 层 251M DPO 权重，在 RTX 3050 Laptop GPU 上启用 FP16 自动混合精度和 KV Cache。固定路由与动态路由分别运行一次完整对照，各自测量原模型基线。四种循环方案覆盖中间两层、中间四层和全部十二层。其中第 5–8 层各执行两次与第 6–7 层各执行三次都需要 16 次块计算，可在相同执行深度下考察不同分配方式。

| 观察量 | 计算方法 | 解释范围 |
| --- | --- | --- |
| 回答困惑度（PPL） | 12 条手写参考回答，共 153 个目标 token，排除提示与 EOS，按总负对数似然除以总目标数后取指数 | 对指定参考文本的拟合程度 |
| 加减法 | 110 题，在数字 0–9 的下一 token 分数中选最大项 | 限定候选的单步选择 |
| 顺序判断 | 48 题，比较“是”和“否”的下一 token 分数 | 正反方向判断，正确选项均衡 |
| 重复四元组比例 | 每条回答去掉末尾 EOS，统计连续四个 token 的窗口总数减去不同窗口数，再跨回答求和并除以总窗口数 | 生成文本内部的重复 |
| 吞吐量 | 4 个固定问题贪心生成，每题最多 128 个新 token，生成 token 总数除以含提示处理的用时 | 当前硬件及该组问题的端到端速度 |

![固定路由与动态路由的顺序题、重复率和推理速度对照](./assets/readme/loop-results.svg)

*图 3　按相同层设置配对展示两种路由。两个基线都只运行原模型，分别计时。*

| 路由组 | 层号 × 总执行次数 | 块计算次数 | 回答 PPL ↓ | 加减法 / 110 | 顺序题 / 48 | 重复率 ↓ | token/s ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定 | 不循环 | 12 | 4.626 | 20 | 25 | 7.37% | 17.79 |
| 固定 | 6–7 × 2 | 14 | 4.526 | 20 | 21 | 18.03% | 15.33 |
| 固定 | 5–8 × 2 | 16 | 4.760 | 20 | 28 | 17.13% | 14.57 |
| 固定 | 6–7 × 3 | 16 | 4.484 | 20 | 20 | 12.65% | 14.76 |
| 固定 | 1–12 × 2 | 24 | 9.137 | 14 | 23 | 80.40% | 9.13 |
| 动态 | 不循环 | 12 | 4.626 | 20 | 25 | 7.37% | 17.19 |
| 动态 | 6–7 × 2 | 14 | 4.525 | 20 | 21 | 23.05% | 14.31 |
| 动态 | 5–8 × 2 | 16 | 4.774 | 20 | 29 | 23.94% | 13.07 |
| 动态 | 6–7 × 3 | 16 | 4.481 | 20 | 24 | 24.51% | 12.99 |
| 动态 | 1–12 × 2 | 24 | 8.548 | 17 | 24 | 60.81% | 8.46 |

### 结果与局限

**相同的块计算次数可以产生不同的结果。** 在固定路由下，两种深度均为 16 的方案中，集中重复第 6、7 层的 PPL 较低（4.484 对 4.760），但只答对 20 道顺序题，分散到第 5–8 层则答对 28 道。比较时还应注意默认步长会随迭代次数变化。要分离循环位置和步长的影响，需要额外固定 `--loop-alpha`。

**顺序题的净增益掩盖了部分退步。** 动态路由下第 5–8 层各执行两次时，顺序题从 25 道提升至 29 道。逐题比对发现 9 道由错转对，5 道由对转错。将相同前提下交换结论方向的两道题配成一组，原模型在 24 组中有 2 组两题均正确，循环后有 5 组。这个补充统计由逐题预测复算。全层动态循环则对所有顺序题都选“是”，仍能在选项均衡的题集上得到 24/48。

**生成质量与速度需要同时考察。** 中间层方案均未改善这组加减法成绩。两种全层循环的重复四元组比例都超过 60%。原模型在两组中均为 7.37%。目前建议日常对话保留默认的单次前向，在受控问题上单独测试循环位置和次数。样本数量、题型、单一模型和单次计时限制了结论的外推范围。

### 复现实验

```bash
python inference.py --compare-loops --max-new-tokens 128
python inference.py --compare-loops --max-new-tokens 128 --loop-routing dynamic
```

[评估脚本](./eval_loop.py)将题目、参考答案、逐题预测、自由回答与耗时保存在 `.server_training/loop_eval_*.json`。更详细的运行参数见 [INFERENCE.md](./INFERENCE.md)。

## 7.4　功能验证的范围

[测试目录](./tests/)覆盖模型前向、缓存、标签掩码、断点恢复、适配器合并、蒸馏、奖励模型、DPO 和网页交互。另用两层小型 MoE 与临时语料完成了 PPO、GRPO 和 CISPO 各一个采样批次的 CPU 检查，验证采样、评分、反向更新与导出流程。上述在线训练检查没有衡量 251M 模型的回答质量，本报告不据此给出三种算法的优劣排序。

---

<a id="api"></a>

# 8　推理与部署

## 8.1　本地对话 API

按[网页启动步骤](#web)运行 `python app/serve_api.py` 后，已有模型进程可直接供其他客户端使用。只使用 API 时可以省略网页进程。

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | [`/health`](http://127.0.0.1:11434/health) | 查看模型是否就绪 |
| GET | [`/v1/models`](http://127.0.0.1:11434/v1/models) | 查询模型 ID |
| POST | `/v1/chat/completions` | 请求普通或流式文本回答 |

使用[命令行客户端](./app/chat_api.py)发送单条问题，或通过 OpenAI Python SDK 调用本地地址。

```bash
python app/chat_api.py --prompt "月光从哪里来？" --no-stream --max-new-tokens 128
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="mingmind-local")
stream = client.chat.completions.create(
    model="mingmind-local:latest",
    messages=[{"role": "user", "content": "月光从哪里来？"}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

服务端支持 OpenAI 风格的文本对话接口，接受 `system`、`user`、`assistant` 消息，最后一条必须来自 `user`。每次生成一个回答，目前不执行工具调用。默认上下文预算为 4,096 个 token，单次最多生成 2,048 个。

`mingmind-local` 是本地 SDK 的占位密钥。服务默认监听 `127.0.0.1`，没有内置访问鉴权。局域网部署请先配置访问控制，网页与 Nginx 的连接方式见[部署说明](./app/deploy/README.md)。

## 8.2　常见问题

| 现象 | 先检查什么 |
| --- | --- |
| 提示找不到模型 | 确认 `--checkpoint` 指向本机实际存在的导出文件。只有源码时可先跑 [CPU 示例](#demo) |
| Tokenizer 或模板不匹配 | 恢复该次训练保存的 `tokenizer/`，必要时通过 `--tokenizer-dir` 指定 |
| 提示输入与生成预算超限 | 缩短问题、清空历史，或减小 `--max-new-tokens`。输入和生成共用上下文预算 |
| 网页可打开但显示“暂未连接” | 检查模型服务的 `/health`，并核对网页端的 `MINGMIND_API_BASE` 与 `MINGMIND_API_MODEL` |

## 8.3　功能测试

以下测试使用小模型或模拟接口，分别检查推理加载、循环推理与缓存、网页流式传输和停止生成。

```bash
python -m unittest discover -s tests -p "test_inference.py"
python -m unittest discover -s tests -p "test_loop_mingmind.py"
python -m unittest discover -s tests -p "test_web_demo.py"
```

---

## 方法参考

下列论文给出对应方法的原始定义。本文中的路由范围、损失权重、缓存结构和训练日程均按 MingMind 的代码描述。

- **注意力与位置编码**　[Transformer](https://arxiv.org/abs/1706.03762) · [RoPE](https://arxiv.org/abs/2104.09864) · [GQA](https://arxiv.org/abs/2305.13245)
- **稀疏与循环计算**　[Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) · [Universal Transformers](https://arxiv.org/abs/1807.03819)
- **模型适配**　[LoRA](https://arxiv.org/abs/2106.09685) · [Knowledge Distillation](https://arxiv.org/abs/1503.02531)
- **偏好与在线学习**　[DPO](https://arxiv.org/abs/2305.18290) · [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438) · [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) · [MiniMax-M1 / CISPO](https://arxiv.org/abs/2506.13585)

## 致谢

感谢 MiniMind、vllm、build-transformer 等等开源项目中在模型组件、训练脚本组织和项目文档方面提供的参考。MingMind 使用 [PyTorch](https://pytorch.org/) 实现模型和训练，借助 Hugging Face 的 [Tokenizers](https://github.com/huggingface/tokenizers)、[Transformers](https://github.com/huggingface/transformers) 和 [Datasets](https://github.com/huggingface/datasets) 处理分词与数据，使用 [FastAPI](https://fastapi.tiangolo.com/) 提供本地服务。

## 写在最后

当前项目整理还待继续完善，有很多准备工作仍然没有完成，虽然仓促发布，但我会持续更新和完善 明思·MingMind。希望在 LLM 快速发展迈向 AGI 的今天，明思·MingMind也能够贡献一份力量。虽然明思受限与硬件资源的制约但是我们仍然致力于下一代更大规模版本的研发！！！
<div align="center">
  <a href="#intro">项目特点</a> · <a href="#start">快速开始</a> · <a href="#demo">训练示例</a>
</div>

> （注：部分内容由豆包 AI 生成）

> （注：部分内容由豆包 AI 生成）