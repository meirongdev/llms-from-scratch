# Ch07 · 微调以遵循指令（Finetuning to Follow Instructions）

## 参考

- [ch07.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb)
- [gpt_instruction_finetuning.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/gpt_instruction_finetuning.py)
- [ollama_evaluate.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ollama_evaluate.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch07.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch07.py)
- 本章全部材料（含 bonus）：[ch07](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07)
- 现代实现对照：HF 的 chat template（[`tokenizer.apply_chat_template`](https://huggingface.co/docs/transformers/chat_templating)）；评估可换成任何本地模型。
- 原论文与文档：指令数据：[Stanford Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html)（[提示模板](https://github.com/tatsu-lab/stanford_alpaca)）、[Wang et al. 2022 · Self-Instruct](https://arxiv.org/abs/2212.10560)、[Ouyang et al. 2022 · InstructGPT](https://arxiv.org/abs/2203.02155)；只对回复算损失（练习 7.2）：[Shi et al. 2024](https://arxiv.org/abs/2405.14394)；少样本与上下文学习（in-context learning）：[Brown et al. 2020](https://arxiv.org/abs/2005.14165)；评委（LLM-as-a-judge）：[Zheng et al. 2023](https://arxiv.org/abs/2306.05685)；偏好微调（bonus）：[Rafailov et al. 2023 · DPO](https://arxiv.org/abs/2305.18290)；[`nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)（`ignore_index`）；[HF · 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)（`eos_token_id`、`max_new_tokens`）。

## 本章内容

Alpaca 格式 prompt → 自定义 collate（padding、`-100` 忽略 token）→ 微调 GPT-2 medium（355M）→ 请本地的大模型当评委给回复打分（书里用 Ollama 的 Llama 3 8B；这里用 oMLX 运行的 Gemma 4 26B-A4B）。

GPT-2 权重：`llm_lab.download_gpt2(...)` 下载 safetensors 到 `models/`，不用书里依赖 TensorFlow 的 `gpt_download.py`。 官方 bonus 的 [weight-loading-hf-safetensors.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/02_alternative_weight_loading/weight-loading-hf-safetensors.ipynb) 里有一行注释，说 `openai-community/gpt2-medium` 的这个文件 “seems to have issues via `generate`”（没有说明原因）；遇到时改用 HF 上 `rasbt/gpt2-from-scratch-pytorch` 的 `gpt2-medium-355M.safetensors`（已是书中 GPTModel 的 key 命名）。**步骤 3 验证过，在本仓库的实现里没有这个问题**：用这个文件，和 HF 的 logits 最大差约 2e-4，贪心生成和书里的输出逐字相同（`tests/test_ch05.py` 里也有这条测试）。

## 原理总览：模型为什么会停、怎么知道任务

先读这一屏；数字都来自下面各步骤的实验。模型从头到尾只做一件事：根据前面所有 token 预测下一个 token。「输出多长」「做什么任务」都是从这件事里间接冒出来的。

**1. 输出长度和输入长度不挂钩**：一次前向算出每个位置的 logits，生成时只取最后一个位置（`logits[:, -1, :]`，ch04 4.7）选出下一个 token，接到末尾，再来一次。读进去的长输入是「条件」：注意力把有用的信息一层层汇到最后一个位置（ch06 只看这个位置就能分类）。输入一次前向并行算完（预填充，prefill），输出只能一个个串行生成（解码，decode），所以很多 API 的输出 token 比输入贵。输入也不能无限长，受上下文窗口（context window）限制，输出的 token 也算在里面（GPT-2 是 1024）。反过来，输出短不代表想得少：推理模型会先生成一长串思考再作答，本机的 Inkling-2-Mini 调到最低也要先想约 200 个 token（见「本机注意」）。

**2. 什么时候停，是模型自己预测的**：停下有三种情况：模型生成了结束符（GPT-2 是 `<|endoftext|>`，今天的聊天模型是模板里的回合结束符，如 `<|im_end|>`）；到了 `max_new_tokens` 上限；碰到调用方设的停止字符串。`llm_lab.ch05.generate` 的 `eos_id`、`max_new_tokens` 就是前两种。结束符是词表里的普通 token，每一步都和其他 token 竞争概率；collate 给每条数据补的那个 `<|endoftext|>` 是训练目标之一（步骤 2），模型因此学会「答完就停」，数据里的回复多长，它就学多长：

| | 微调前 | 微调后 |
| --- | --- | --- |
| 结束符的损失（验证集，逐个 token） | 4.269（步骤 3） | 0.117（步骤 4） |
| 停下来了吗 | 验证集前 5 条，35 个 token 内 0 条（步骤 3） | 测试集 110 条，256 个 token 内 108 条（步骤 5） |

微调前的第 5 条已经写出了和期望一字不差的答案，接着又写了一个新的 `### Instruction:`：不是不会，是不知道该停。数据里回复的中位数只有 11 个 token（步骤 1），所以微调后的模型也答得短。今天的大模型，回答长短的风格是在指令微调和偏好对齐（RLHF、DPO）里塑造的，系统提示词（system prompt）里的要求也会影响它。

**3. 没有「任务选择器」，任务写在输入文本里**：「知道要做什么」，意思是这段上下文让某一类续写变得最可能。分三种情况：

- **只预训练过的基础模型只会续写**，任务只能靠格式暗示，比如先给几个例子再留空（少样本提示，few-shot prompting），靠的是上下文学习（in-context learning）。[ch03 步骤 6 补充](../ch03/README.md)里，GPT-2 small 看到重复的随机序列，第二遍的损失从 12.302 降到 0.196，归纳头就是这种「照着前文往下写」的能力。微调前的 GPT-2 medium 能模仿 `### …` 的格式，自己编出 `### Verb:`、`### Answer:`，但不知道这是要它回答（步骤 3）。
- **指令微调（本章）**让模型学到：`### Response:` 后面是满足上面那条指令的回答，答完输出结束符。今天的模型用带角色的聊天模板（system / user / assistant，用特殊 token 分隔），之后还会做偏好对齐。
- **分类微调（ch06）把任务写死在结构里**：输出头只有 2 个类别，模型只能输出这两种。任务写进结构，一个模型只能做一件事；写进文本，同一个模型能做很多事，今天的大模型走的是后一条路。

**4. 「知道任务」很依赖格式和训练时一致**：模板部分的损失从 3.449 降到 0.014，几乎是背下来的（步骤 4）；提示词里带上 `### Response:` 时，验证集前 5 条全部停下，不带时只有 4 条（步骤 4）；只对回复算损失训练出来的模型，用不带标题的提示词时，110 条里 94 条是空回复，在指令后面直接输出了结束符（步骤 5）。模型并没有一个单独「理解任务」的步骤：最后一个位置通过注意力读到指令里的词，输出的只是统计上最可能的续写。所以指令含糊时，它会按训练数据里最常见的理解去猜。

## 前置知识与学习材料

本章的重点在**数据怎么组织成训练批次**（自定义 `collate_fn`），训练本身沿用 ch05。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | 指令微调：把（指令、输入、回复）拼成一个提示词，让模型学会照指令回答（Alpaca 风格，7.2）；用另一个更强的 LLM 给回复打分来评估（7.8） |
| 编程 | 自定义 `collate_fn`（按批动态填充，构造 inputs 和 targets，7.3）；`functools.partial` 把参数绑定给 collate；JSON 读写；`ignore_index=-100`（把填充位置的目标设为 `-100`，让交叉熵忽略它们）；调用本地 OpenAI 兼容服务的接口（`/v1/chat/completions`，评估用） |
| 数学 | 同 ch05：交叉熵 |

### 来自前面章节的什么

- **ch05**：`train_model_simple`、`plot_losses`、`load_weights_into_gpt`，以及 `generate` 生成函数。没做完 ch05 的 5.5，这里没法加载 GPT-2。本仓库已沉淀为 `llm_lab.ch05`，`from llm_lab.ch05 import train_model_simple, generate, load_pretrained_gpt2` 等；`gpt2-medium` 用同一套映射，步骤 3 和 HF 对照过（logits、贪心生成）。
- **ch06**：微调的整体流程和 `DataLoader` 的使用思路。
- **ch02 步骤 3**：`<|endoftext|>`（ID 50256）作填充 token。注意本章**不再用** `create_dataloader_v1`，因为指令数据是一条条长度不等的样本，要用自定义 collate 填充。

### 本机注意

评估要一个本地的大模型当「评委」，给微调模型的回复打 0 ~ 100 分。书里 7.8 用 Ollama 运行 Llama 3 8B Instruct（4.7 GB），`query_model` 向 Ollama 的 `/api/chat` 发 HTTP 请求（`temperature: 0`、`seed: 123`、`num_ctx: 2048`）。这台机器没装 Ollama，但已经有 oMLX（Homebrew 安装的 MLX 推理服务，OpenAI 兼容的接口）和几个比 Llama 3 8B 新、大的模型。步骤 6 用的评委是其中的 **Gemma 4 26B-A4B**（Google，指令微调版，4 bit，约 15 GB）：混合专家（MoE）模型，总参数约 260 亿，每个 token 约 40 亿；默认不思考，和书里的 Llama 3 一样直接回一个整数，每条约 0.3 秒。换评委只要改地址、模型 ID 和请求的设置（`llm_lab.ch07` 的 `JUDGE_URL`、`JUDGE_MODEL`、`JUDGE_OPTIONS`）。

- **分数只能和同一个评委打的分比较**：书里的 49.45 是 Llama 3 8B 打的，换了评委，宽严就不同（书里也说 Ollama 在不同系统上不完全确定）。评估的目的是比较不同的模型或训练设置，用同一个评委就是公平的。想对上书里的数字，要用同一个评委（MLX 版是 `mlx-community/Meta-Llama-3-8B-Instruct-4bit`，估计约 4.5 GB）。
- **温度**：oMLX 的默认温度是 1.0，请求里要写 `temperature: 0`，否则每次打分都不一样。
- **推理模型太慢**：一开始试的是本机的 Inkling-2-Mini（推理模型，总参数 264 亿、每个 token 34 亿）。它的思考强度默认 0.9，`chat_template_kwargs: {"reasoning_effort": 0}` 降到最低仍会先想约 200 个 token，每条 6.6 秒，步骤 6 要一个小时；`enable_thinking: false` 对它不起作用；加上 oMLX 的 `thinking_budget: 0` 才完全不想，但这时把空回复判成 100 分。所以换成了 Gemma 4。
- **一次只发一个请求**：同时发两个，服务会拼成一批计算，数值有细微差别（用 Inkling 试的：10 条里 3 条分数变了），而且只快 17%。
- **转不成整数**：评委偶尔不只回一个整数，书里的 `generate_model_scores` 用 `try ... except ValueError` 跳过，这个处理要保留。
- **内存**：评委约 15 GB，GPU 能用的上限设成了 26 GB；步骤 4 训练时 PyTorch 要 22 GB 以上，两者不能同时放在内存里。所以步骤 6 设计成可以单独运行：从磁盘读回步骤 5 存的回复和模型，不重新训练。

### 本机性能（Apple M5，32 GB 统一内存，MPS；2026-12-01 实测）

**做完步骤 4、5 后的实测**：GPT-2 medium 全量微调 2 个 epoch（含每 5 步的评估）4.63 ~ 4.76 分钟；MPS 的 `driver_allocated_memory` 约 22 ~ 23 GB（含缓存，比下面用随机权重估的 10 ~ 15 GB 多不少，32 GB 的机器还够）；给测试集 110 条生成回复（最多 256 个 token），每种 80 ~ 125 秒。整本 notebook（步骤 1–5，两次训练、440 次生成）从头执行约 18 分钟。**步骤 6**（单独执行，不重新训练）：Gemma 4 26B-A4B 当评委，不思考时每条约 0.4 秒（第一次请求加载模型，约 12 秒），四种组合加两组对照题约 490 个请求用了不到 3 分钟；打开思考每条 3 ~ 85 秒；步骤 6 一共 9.5 分钟。评委约 15 GB，和 PyTorch 训练（22 GB 以上）不能同时在内存里。下面是做本章之前的估计。

跑得动，内存也有富余。用随机初始化的权重实测（只测算力）；书里的指令数据 1100 条（训练 935 / 验证 55 / 测试 110），按书里的格式编码，**token 数很短：中位数 55、最长 91**，batch 补齐后平均每步 8 × 70 ≈ 560 个 token，所以比「355M 的模型、上下文 1024」听起来轻得多：

| 环节 | 实测 | 估计的总耗时 |
| --- | --- | --- |
| GPT-2 medium（355M）全量微调，`batch_size = 8` | 序列 70：每步 0.82 秒、占用约 9.4 GB；序列 91（最长）：0.99 秒、约 10.4 GB；序列 256（长 3 倍的余量测试）：2.48 秒、约 15.5 GB | 2 个 epoch × 116 步 = 232 步，**纯训练约 3.2 分钟**；加上每 5 步一次的评估（估算），约 5 ~ 6 分钟 |
| 给 110 条测试样本逐条生成回复（`batch = 1`，没有 KV cache） | 每个新 token 约 66 毫秒；数据集里的回复平均只有 12 个 token（最长 50） | 约 1.5 分钟；如果模型不输出结束符，每条要生成满 256 个 token，最坏约 30 分钟 |
| 用 Llama 3 8B（Ollama）给回复打分 | 没有测（实际用的是 Gemma 4，见上面的实测）；模型 4.7 GB，加载后约 5 ~ 6 GB | 估计几分钟 |

对照书里的表：M3 MacBook Air 的 GPU 上 `gpt2-medium` 微调约 10.8 分钟。注意：上面实测的是纯训练，和书里含评估的数字不能直接比。内存：训练时 10 ~ 15 GB，Ollama 约 6 GB，加起来远低于 32 GB；稳妥起见，评估前可以先把微调好的模型存盘、释放内存。`gpt2-medium` 的权重约 1.4 GB，要下载（`llm_lab.download_gpt2("gpt2-medium")`）。

上面的显存数字是 MPS 的 `driver_allocated_memory`，包含缓存，而且在同一个进程里依次测三个序列长度时是累加的，所以后两个是上界。

### 补法

- [Appendix A](../appendix-A/README.md) 的 A.6（数据加载器）。
- PyTorch 文档 [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)：看 `ignore_index` 参数的说明。

## 进度

实验都在 [ch07.ipynb](ch07.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 指令微调是什么；准备数据集：下载、格式化、划分（7.1–7.2）
- [x] 步骤 2 · 组织成训练批次：自定义 collate（填充、错位、`-100`）；数据加载器（7.3–7.4）
- [x] 步骤 3 · 加载预训练的 GPT-2 medium（355M）（7.5）
- [x] 步骤 4 · 在指令数据上微调（7.6）
- [x] 步骤 5 · 生成测试集的回复，保存（7.7）
- [x] 步骤 6 · 用本地的大模型给回复打分；回顾；沉淀（7.8–7.9）

## 笔记

**步骤 1 · 指令微调是什么；准备数据集**

- **三种训练的区别**：预训练只会续写；分类微调（ch06）换输出层，只能输出几个类别；指令微调**不换输出层**，目标仍是「预测下一个 token」，训练文本换成「模板 + 指令 + 输入 + 回复」。模型学到的是「看到 `### Response:` 就写出合适的回复」。
- **数据**：书的作者准备的 1100 条，字段 `instruction` / `input` / `output`；325 条有 `input`，775 条为空。下载到 `data/instruction-data.json`（书里用 `requests`，这里用标准库 `urllib`）。
- **Alpaca 模板**：`format_input` 只拼「说明 + `### Instruction:` + 指令（+ `### Input:` + 输入）」，`### Response:` 和回复另外拼，因为推理时只给前半段。另一种是 Phi-3 的 `<|user|>` / `<|assistant|>`；今天一般用各模型自己的聊天模板（HF 的 `apply_chat_template`）。格式只是约定，训练和推理必须一致（和 ch06 步骤 6「推理时的填充长度要等于训练时的」是同一个道理）。
- **划分**：书里不打乱，按顺序切 85% / 10% / 5%：训练 935、测试 110、验证 55（与书一致）。三个集合里有 `input` 的比例 29.7% / 30.9% / 27.3%，说明数据本身的顺序是随机的；如果数据按任务类型排过序，不打乱就切会有问题。
- **长度和模板（书里没做）**：格式化后每条中位数 55 个 token、平均 56.4、最短 40、最长 91；回复中位数 11、平均 12.1、最长 50。模板的几段固定文字分开编码再相加等于整段编码（1100 条全部成立），所以可以精确地拆开：开头的说明 18 个 token，`### Instruction:` / `### Input:` / `### Response:` 各 6 个；**模板占全部 token 的 56.3%，指令和输入 22.1%，回复只占 21.5%**。书里默认对每个 token 算损失，大部分损失项花在每条都一样的模板上（书里的练习 7.2：只对回复算损失）。
- **重复和重叠（书里没做）**：整份数据里（指令, 输入）完全相同的重复 25 条；只看指令重复 146 条（「用比喻 / 明喻 / 习语改写句子」分别 17 / 16 / 6 次，配不同的句子）。测试集 110 条：（指令, 输入）在训练集出现过 2 条（开放式的「用 'innovative' 造句」，回复不同）；指令原文出现过 18 条；**回复原文出现过 0 条**。TF-IDF（指令 + 输入，`token_pattern` 保留单个字符，否则 `7` 和 `8` 会被丢掉、被当成一样）：和最像的训练题相似度中位数 0.68，≥ 0.9 的 6 条、≥ 0.8 的 16 条，大多是「同一句式换了内容」（50 对 20 英里 / 小时）。测试集比 ch06 干净，分数不会被「背答案」抬高。
- **任务类型**：指令的第一个词 `what` 300（27.3%）、`convert` 99、`rewrite` 97、`generate` 84、`translate` 59、`name` 53、`classify` 47、`identify` 41、`provide` 40……都是短小的任务。换算和计算（`Convert 50 miles per hour …`、`Calculate the volume …`）对 GPT-2 medium 会很难：句式学得会，数字要自己算。

**步骤 2 · 组织成训练批次：自定义 collate**

- **`InstructionDataset`**：预先编码整段文字（`format_input` + `### Response:` + 回复），不填充；另外记下提示词（到 `### Response:` 为止）的 token 数 `prompt_lengths`，因为分开编码相加等于整段编码，它正好是回复开始的位置。
- **`custom_collate_fn`**（书里的最终版）：每条补一个 `<|endoftext|>`，填充到「批内最长 + 1」→ `inputs = padded[:-1]`、`targets = padded[1:]`（错一位）→ `targets` 里除了第一个 `<|endoftext|>`，其余换成 `-100` → 可选按 `allowed_max_length` 截断 → 搬到 `device`。玩具例子 `[0..4]`、`[5, 6]`、`[7, 8, 9]` 的结果与书一致。每一条样本的目标里**恰好有一个结束符**（935 条全部验证），它教模型「回复写完就停」。
- **`-100`**：`F.cross_entropy` 的 `ignore_index` 默认就是 `-100`，这些位置既不算损失、也不算分母。书里的玩具例子：`loss_1 = 1.1269`、`loss_2 = 0.7936`、`loss_3 = loss_1`（与书一致）。真实 batch（验证集第一个，`(8, 74)`，118 / 592 个位置被忽略）配随机 logits：`cross_entropy` = 只对没被忽略的位置手算的平均 = 11.258277。
- **DataLoader**：`functools.partial` 绑定 `device` 和 `allowed_max_length=1024`；batch 8，训练 `shuffle=True` + `drop_last=True`。训练 116 个 batch、验证 7 个、测试 14 个；每个 batch 的长度不同（57 ~ 91，平均 70.1），`manual_seed(123)` 之后前 10 个 `[61, 76, 73, 68, 65, 72, 80, 67, 62, 75]` 与书一致；最后一个 batch 的第一条（明喻改写，69 个位置、9 个填充，目标结尾 `4936, 13, 50256, -100 …`）也一致。
- **在 collate 里搬到设备**：书里说这样能在后台进行；但 `num_workers = 0` 时 collate 就在主进程里，谈不上后台；`num_workers > 0` 时 PyTorch 文档不建议在 worker 里返回 CUDA 张量，推荐 collate 留在 CPU、`pin_memory=True`、训练循环里 `.to(device, non_blocking=True)`。我们的训练函数本来也会 `.to(device)`，照书里写没问题。
- **损失花在哪里（书里没做）**：训练集 935 条共 52,760 个目标 token：模板 28,783（54.6%）、指令和输入 11,711（22.2%）、回复 11,331（21.5%）、结束符 935（1.8%）。一半以上的损失项在预测每条都一样的模板。
- **练习 7.2：只对回复算损失**：`WithPromptLength` 包一层数据集，`__getitem__` 返回 `(prompt_length, ids)`；`collate_mask_prompt` 在书里的 collate 之后把 `targets[:prompt_length - 1]` 设成 `-100`（`targets[t]` 是第 `t + 1` 个 token，回复的第一个 token 对应 `targets[prompt_length - 1]`，保留）。第 0 条剩下的目标解码出来正好是「回复 + `<|endoftext|>`」。一个 epoch 的目标 token 从 52,335 减到 12,185（23.3%）；每步的计算量不变，只是梯度只来自回复。效果不一定更好：2024 年的论文 *Instruction Tuning With Loss Over Instructions* 发现回复很短时，对指令也算损失反而更好；步骤 4 训练时可以比较。
- **按批填充（书里没做）**：一个 epoch 65,080 个位置，其中 80.4% 算损失；全部填充到 91 是 84,448 个位置，按批填充只用 77.1%。没有 ch06 省得多，因为这里的长度集中在 40 ~ 91（ch06 的短信 1 ~ 120）。

**步骤 3 · 加载预训练的 GPT-2 medium**

- **为什么是 medium**：书里说 124M 太小，指令微调后效果不行。配置：1024 维、24 层、16 个头、上下文 1024、`qkv_bias=True`，`drop_rate=0.0`。我们的 `GPTModel` 有 406,286,336 个参数（输出层不共享），去掉输出层是 354,823,168，就是「355M」，也正好等于 HF `GPT2LMHeadModel` 的参数量；float32 的权重约 1.63 GB。下载的 safetensors 是 1.52 GB（25 秒）。
- **加载**：`load_pretrained_gpt2("gpt2-medium", drop_rate=0.0)`（ch05 沉淀），返回 `eval()` 模式、在 CPU 上。
- **和 HF 对照**：同一个文件装进 HF 的 `GPT2LMHeadModel`（`strict=False`）：缺少 0 个 key，多出 24 个 `h.N.attn.bias`，是旧版 transformers 存进文件的因果掩码，可以忽略。书里例子（41 个 token）上 logits 最大差 1.8e-4（logits 平均绝对值约 110）。
- **微调之前的回复**：书里的例子（`Convert the active sentence to passive …`）贪心生成 35 个 token，回复和书里**逐字相同**，和 HF 的贪心解码也逐个 token 相同；所以书的附加材料里那句「这个文件用 `generate` 好像有问题」，在我们的实现里不存在。按字符数切掉输入（`generated_text[len(input_text):]`）可行，因为 GPT-2 的分词无损。
- **验证集前 5 条（书里没做）**：没有一条在 35 个 token 以内生成 `<|endoftext|>`；模型会模仿格式，自己编 `### Verb:`、`### Output:`、`### Answer:` 这类标题，或者重复输入和指令。第 5 条（`run` 的过去分词）其实写出了和期望一字不差的答案，但接着又写了新的 `### Instruction:`：不是不会，是不知道该停。
- **微调之前各部分的损失（书里没做）**：验证集 55 条，逐个 token 的交叉熵：模板 3.449（1697 个目标）、指令和输入 5.609（700）、回复 2.780（664）、结束符 4.269（55），全部 3.807。回复最好预测（经常重复指令里的词），指令和输入最难（新信息）；步骤 4 训练后再量一次。书里 7.6 开头用前 5 个 batch 算的初始验证损失是 3.762，量级一致。
- **顺带更新了 `llm_lab.ch05`**：`load_pretrained_gpt2` 的文档改成「验证过 gpt2 和 gpt2-medium」，`tests/test_ch05.py` 加了 gpt2-medium 的对照测试（本地没有权重时跳过）。

**步骤 4 · 在指令数据上微调**

- **什么都不用新写**：`llm_lab.ch05` 的 `calc_loss_loader`、`train_model_simple` 一行不改；`-100` 由步骤 2 的 collate 标好，`cross_entropy` 默认忽略。和 ch06 不同，全部参数都交给 `AdamW(lr=5e-5, weight_decay=0.1)`。
- **训练前的损失**（`manual_seed(123)`，各 5 个 batch）：训练 3.8259096、验证 3.7619338，书里 3.8259106 / 3.7619349，差在小数点后第 6 位。
- **训练过程**：前几次评估和书里一样（3 位小数），之后有千分之几的差别（第 70 步 0.532 / 0.729，书里 0.535 / 0.732），最后第 230 步 0.295 / 0.656（书里 0.299 / 0.657），本机三次执行都是这个数。第 1 个 epoch 结束续写出 `The meal is prepared every day by the chef.<|endoftext|>`（与书一致）：会用被动语态，也会输出结束符了；第 2 个 epoch 结束是 `cooked every day`（书里 `cooked everyday`）。验证损失在第 1 个 epoch 左右停在 0.65 附近，训练损失降到 0.3 左右，第 2 个 epoch 开始轻微过拟合（与书一致）。
- **各部分的损失（书里没做）**：验证集逐个 token 的平均交叉熵，微调前 → 后：模板 3.449 → 0.014、指令和输入 5.609 → 1.728、回复 2.780 → 1.122、结束符 4.269 → 0.117。损失曲线的骤降主要来自背下模板、学会结束符；真正要学的回复降得最少。
- **判断「停了吗」的坑**：`llm_lab.ch05.generate` 遇到结束符时先 `break`，**不把结束符放进输出**；我第一次在输出里找 50256，永远找不到，所有回复都显示「没停」。正确的判断是「生成的 token 数少于上限」。步骤 3 的实验 A 也改成了这种判断（结论不变：5 条都生成满了 35 个 token）。
- **提示词要不要包含 `### Response:`（书里没做）**：书里 7.5、7.7 的提示词只到指令 / 输入，`### Response:` 要模型自己写。验证集前 5 条：微调后的模型用书里的提示词，4 条正常、1 条（`Generate a question with the keyword “bacteria”`，结尾没有标点）先补了个句号、没写出标题，接着就乱了；把标题放进提示词（和训练格式一致），5 条都停了，回复干净。
- **练习 7.2：只对回复算损失（书里的练习）**：同样的起点、种子、数据顺序、超参数，再训练一个模型（4.8 ~ 8.3 分钟，三次执行不稳定）。验证集各部分的损失：回复 1.093、结束符 0.084，比对整段算的（1.122、0.117）略低；但**模板 5.851，比微调之前（3.449）还高**：它从没在模板上训练过，全量微调又改动了所有参数。用书里的提示词时回复几乎全空（指令后面直接输出结束符）；加上标题后回复不错（`The book is a treasure.` 是真正的暗喻、`How do bacteria form?` 是问句、`run` 那条一字不差），但也有答非所问的（`An input string is 'Dance'.`）。结论：提示词部分不训练，推理时就一定要把它完整给出。这一组每次执行略有不同（最后的损失 0.176 / 1.058、0.175 / 1.052、0.188 / 1.063）。

**步骤 5 · 生成测试集的回复，保存**

- **前 3 条（书里打印的）**：明喻 `as fast as a cheetah`（书里 `as a bullet`，标准答案 `as lightning`，都对）；积云 `cumulus`（应为积雨云 `cumulonimbus`，和书里的回复一样）；`Pride and Prejudice` 的作者，对，但比标准答案啰嗦。自由文本的回复没法简单地比对字符串，所以步骤 6 要请评委打分（书里提到的其他办法：MMLU 这类选择题基准、Chatbot Arena 这类人工比较、AlpacaEval 这类模型打分）。
- **四种组合各生成 110 条**（最多 256 个 token）：对整段算 / 只对回复算 × 书里的提示词 / 加上标题。用时 125 / 102 / 82 / 98 秒；256 个 token 内停下的 108 / 108 / 107 / 108 条。
- **粗略统计（书里没做）**：期望的回复平均 48 个字符。对整段算 + 书里的提示词：空回复 0、含 `###` 2、和期望一字不差 17、平均 69 个字符；对整段算 + 加上标题：0 / 2 / 17 / 71；**只对回复算 + 书里的提示词：空回复 94** / 0 / 1 / 28；只对回复算 + 加上标题：0 / 0 / 18 / 61。对整段算的模型，换不换标题差别不大，但能看到书里的提示词让模型先补句号再换行的例子。
- **保存**：回复存进 `data/instruction-data-with-response.json`（字段 `model_response` 是书里的做法，另外三个是对比组）；模型存成 `models/ch07/gpt2-medium355M-sft.pth`（1.65 GB，只存对整段算的模型，和书里一样）。

**步骤 6 · 请本地的大模型给回复打分；回顾；沉淀**

- **评委**：Gemma 4 26B-A4B（oMLX，OpenAI 兼容的 `/v1/chat/completions`），`temperature: 0`、`seed: 123`、`chat_template_kwargs: {"enable_thinking": false}`。和书里的 `query_model` 比，只改了地址、请求和响应的格式；检查服务改成请求 `/v1/models`（书里用 `psutil` 查进程）。`generate_model_scores` 返回和数据一一对应的列表，转不成整数的位置是 `None`。
- **先试过 Inkling-2-Mini**：推理模型，`reasoning_effort: 0` 仍要先想约 200 个 token（每条 6.6 秒，步骤 6 估计要一个小时）；`enable_thinking: false` 不起作用；`thinking_budget: 0` 能完全不想，但把空回复判成 100 分。换成默认不思考的 Gemma 4，每条约 0.4 秒。
- **单独运行**：评委和训练抢内存（15 GB + 22 GB 以上），所以步骤 6 第一个 cell 从磁盘读回步骤 5 存的回复（书里 7.8 开头也这样），沉淀部分再读回存盘的模型。notebook 里步骤 6 是在新的 kernel 里执行的，cell 编号从 1 重新开始。
- **可复现**：温度 0、一次一个请求时，同一个提示词问两次，分数一样，所以 `query_model` 可以缓存（四种组合 440 次打分，命中 150 次）。同时发两个请求，服务拼成一批计算，分数会变。
- **带解释的 3 条**：明喻 100、积云 60、Jane Austen 100（书里 Llama 3：85、40、95）。积云那条，理由里说回复不准确，却给了 60 分。
- **平均分**：对整段算 + 书里的提示词 37.50（110 / 110 条转成整数；书里 49.45 是 Llama 3 打的，不能比）。分数几乎只有 0 和 100（0 分 61 条、90 分以上 34 条），平均分接近答对的比例；和期望一字不差的 17 条全是 100 分。
- **四种组合**：37.5 / 38.4 / 34.9 / 35.2（顺序同步骤 5）。对整段算的模型加不加标题，只有 1 条分数变了（罗马数字 IX，错的回复得了 100 分，是评委的错）。只对回复算 + 加上标题 vs 对整段算 + 加上标题：逐条高 13 条、低 18 条、一样 79 条，分不出好坏，练习 7.2 在这份数据上没有更好。
- **对照题（书里没做）**：标准答案本身 110 / 110 条 100 分；别的题的标准答案 108 条 0 分、2 条 100 分（都是分类题）；**94 条空回复：60 条 0 分、30 条 100 分、4 条没给整数**。评委自己的解释：提示词里的回复是空的反引号，它以为没给回复，转去给标准答案打分。只看平均分（34.9）发现不了「只对回复算 + 书里的提示词」几乎全是空回复。
- **让评委先思考（书里没做）**：34 条判错的空回复全部改判 0 分（每条 3.4 秒）；正常回复前 10 条，6 条分数不变、3 条变了（60 → 40、100 → 85、0 → 20），1 条想满 4096 个 token 也没给分（85 秒），每条平均约 24 秒，是不思考的 60 倍左右。
- **空回复直接记 0 分**：只影响「只对回复算 + 书里的提示词」，34.9 → 6.4。规则能判的先用规则判，剩下的交给评委，又快又准。
- **沉淀**：`src/llm_lab/ch07.py`（数据、collate、`generate_response`、评委）和 `tests/test_ch07.py`（18 个，其中 `-100` 的约定和 HF `GPT2LMHeadModel` 的 labels 对照）；notebook 里读回存盘的模型，`generate_response` 重现了步骤 5 的回复（前 5 条，两种提示词），`generate_model_scores` 重现了分数。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-12-01 | 步骤 1：下载并读取 `instruction-data.json` | 1100 条，与书一致；`data[50]`（拼写纠正，有 input）、`data[999]`（反义词，input 为空）与书一致；325 条有 input、775 条没有 |
| 2026-12-01 | 步骤 1：按顺序 85% / 10% / 5% 划分 | 训练 935、验证 55、测试 110，与书一致；有 input 的比例 29.7% / 30.9% / 27.3% |
| 2026-12-01 | 步骤 1：实验 A，token 数（tiktoken GPT-2） | 每条：中位数 55、平均 56.4、最短 40、最长 91；回复：中位数 11、平均 12.1、最长 50；说明 18 个 token，三个标题各 6 个；分开编码相加 = 整段编码（1100 / 1100）；模板 56.3%、指令和输入 22.1%、回复 21.5% |
| 2026-12-01 | 步骤 1：实验 B，重复和重叠 | （指令, 输入）重复 25 条，指令重复 146 条；测试集：（指令, 输入）在训练集出现过 2 条、指令原文 18 条、回复原文 0 条；TF-IDF 最像的训练题：中位数 0.68，≥ 0.9 的 6 条、≥ 0.8 的 16 条 |
| 2026-12-01 | 步骤 1：实验 C，指令的第一个词 | what 300（27.3%）、convert 99、rewrite 97、generate 84、translate 59、name 53、classify 47、identify 41、provide 40、define 22、edit 19、calculate 19 |
| 2026-12-01 | 步骤 2：`custom_collate_fn` 处理玩具 batch `[0..4]`、`[5, 6]`、`[7, 8, 9]` | inputs、targets（`-100`）与书一致；`allowed_max_length=3` 时截断成 3 列 |
| 2026-12-01 | 步骤 2：书里的 `-100` 玩具例子 | `loss_1 = 1.1269`、`loss_2 = 0.7936`、`loss_3 = 1.1269 = loss_1`，与书一致 |
| 2026-12-01 | 步骤 2：三个 DataLoader（batch 8，`manual_seed(123)`，`allowed_max_length=1024`，MPS） | 训练 116、验证 7、测试 14 个 batch；训练 batch 的长度 57 ~ 91（平均 70.1），前 10 个 `[61, 76, 73, 68, 65, 72, 80, 67, 62, 75]` 与书一致；最后一个 batch 的第一条 69 个位置、9 个填充，与书一致 |
| 2026-12-01 | 步骤 2：实验 A，验证集第一个 batch（`(8, 74)`）配随机 logits（`manual_seed(0)`） | 被忽略 118 / 592；`cross_entropy` = 手算 = 11.258277 |
| 2026-12-01 | 步骤 2：实验 B，训练集目标 token 的构成 | 共 52,760：模板 28,783（54.6%）、指令和输入 11,711（22.2%）、回复 11,331（21.5%）、结束符 935（1.8%）；每条恰好一个结束符目标（935 / 935） |
| 2026-12-01 | 步骤 2：实验 B，只对回复算损失（练习 7.2） | 一个 epoch 的目标 token：整段 52,335 → 只算回复 12,185（23.3%）；第 0 条剩下的目标 = 回复 + `<\|endoftext\|>` |
| 2026-12-01 | 步骤 2：实验 C，按批填充 vs 全部填充到 91 | 一个 epoch：按批 65,080 个位置（算损失的 52,335，80.4%）；全部填充到 91 是 84,448，按批只用 77.1% |
| 2026-12-01 | 步骤 3：`load_pretrained_gpt2("gpt2-medium", drop_rate=0.0)` | 参数 406,286,336，去掉输出层 354,823,168（= HF 的参数量）；float32 权重约 1.63 GB；safetensors 1.52 GB |
| 2026-12-01 | 步骤 3：同一个文件装进 HF 的 `GPT2LMHeadModel`，书里例子的 41 个 token | 缺少 0 个 key，多出 24 个 `h.N.attn.bias`；logits 最大差 1.8e-4（平均绝对值约 110） |
| 2026-12-01 | 步骤 3：书里的例子，贪心生成 35 个 token（`eos_id=50256`） | 回复 `The chef cooks the meal every day.\n\n### Instruction:\n\nConvert the active sentence to passive: 'The chef cooks the`，与书逐字相同；和 HF 的贪心解码逐个 token 相同 |
| 2026-12-01 | 步骤 3：实验 A，验证集前 5 条，贪心生成 35 个 token | 0 / 5 在 35 个 token 内生成结束符；编出 `### Verb:`、`### Output:`、`### Answer:` 等标题，重复输入；第 5 条写出了和期望一字不差的答案，但没停 |
| 2026-12-01 | 步骤 3：实验 B，微调之前各部分的损失（验证集 55 条，逐个 token） | 模板 3.449（1697）、指令和输入 5.609（700）、回复 2.780（664）、结束符 4.269（55）；全部 3.807（3116） |
| 2026-12-02 | 步骤 4：训练前的损失（`manual_seed(123)`，各 5 个 batch，MPS） | 训练 3.8259096、验证 3.7619338；书里 3.8259106 / 3.7619349 |
| 2026-12-02 | 步骤 4：全量微调 2 个 epoch（`AdamW(lr=5e-5, weight_decay=0.1)`，`eval_freq=5`，`eval_iter=5`） | 第 0 步 2.637 / 2.626、第 5 步 1.174 / 1.102（书里 1.103）、第 70 步 0.532 / 0.729（书里 0.535 / 0.732）、第 230 步 0.295 / 0.656（书里 0.299 / 0.657），三次执行相同；第 1 个 epoch 的续写与书一致，第 2 个是 `cooked every day`（书里 `everyday`）；用时 4.76 / 4.75 / 4.63 分钟，`driver_allocated_memory` 23.0 / 23.0 / 21.9 GB |
| 2026-12-02 | 步骤 4：实验 A，验证集各部分的损失，微调前 → 后 | 模板 3.449 → 0.014、指令和输入 5.609 → 1.728、回复 2.780 → 1.122、结束符 4.269 → 0.117 |
| 2026-12-02 | 步骤 4：实验 B，验证集前 5 条，两种提示词（35 个 token） | 加上 `### Response:`：5 / 5 停下；书里的提示词：4 / 5，`bacteria` 那条先补句号、没写出标题、没停 |
| 2026-12-02 | 步骤 4：实验 C，只对回复算损失（练习 7.2），三次执行 | 最后的损失 0.176 / 1.058、0.175 / 1.052、0.188 / 1.063；用时 4.97 / 8.34 / 4.82 分钟；验证集各部分：模板 6.065 / 6.036 / 5.851、指令和输入 3.917 / 3.855 / 3.879、回复 1.085 / 1.080 / 1.093、结束符 0.100 / 0.092 / 0.084；书里的提示词：前 5 条回复为空或只有标点；加上标题：3 条好、1 条一字不差、1 条答非所问 |
| 2026-12-02 | 步骤 5：测试集前 3 条（书里的提示词，256 个 token） | `as fast as a cheetah`（书里 `as a bullet`）、`cumulus cloud`（与书一致，应为 cumulonimbus）、`… is Jane Austen.`（与书一致） |
| 2026-12-02 | 步骤 5：四种组合各生成 110 条 | 用时 125.3 / 102.1 / 81.5 / 98.1 秒；停下 108 / 108 / 107 / 108；空回复 0 / 0 / 94 / 0；含 `###` 2 / 2 / 0 / 0；一字不差 17 / 17 / 1 / 18；平均字符 69.5 / 70.7 / 27.9 / 60.9（期望 48）；顺序：对整段算 + 书里的提示词、对整段算 + 加上标题、只对回复算 + 书里的提示词、只对回复算 + 加上标题 |
| 2026-12-02 | 步骤 5：保存 | `data/instruction-data-with-response.json`（110 条，4 个回复字段）；`models/ch07/gpt2-medium355M-sft.pth` 1.65 GB |
| 2026-12-02 | 步骤 6：试探 Inkling-2-Mini 当评委（oMLX） | `reasoning_effort: 0`：仍先思考（`What do Llamas eat?` 175 个 token 里 108 个是思考）；`enable_thinking: false`（顶层或放进 `chat_template_kwargs`）不起作用；只加 `thinking_budget: 0` 仍先想 25 个 token；`reasoning_effort: 0` + `thinking_budget: 0`：5 个 token、不思考 |
| 2026-12-02 | 步骤 6：Inkling 试 22 条（前 10 条回复 + 前 4 条 × 3 种对照题） | 不思考：4 条空回复里 3 条给 100；先思考：标准答案本身 100、空回复 0、别的题的标准答案 0；先思考每条 8.7 秒，不思考 1.4 秒；正式执行时 69 个请求平均生成 200 个 token、6.6 秒（30 token/秒），估计步骤 6 要一个小时，改用 Gemma 4 |
| 2026-12-02 | 步骤 6：同时发两个请求（Inkling，先思考，10 条） | 3 条分数变了（10 → 20、20 → 30、50 → 40），吞吐只快 17%；一次一个请求时，重问的分数完全相同 |
| 2026-12-02 | 步骤 6：Gemma 4 26B-A4B 试 22 条（同上） | 不思考：每条约 0.3 秒，对照题 12 条全对；先思考：每条约 12 秒，1 条想满 4096 个 token 没给分 |
| 2026-12-02 | 步骤 6：带解释的 3 条（Gemma 4，不思考） | 明喻 100、积云 60、Jane Austen 100（书里 Llama 3：85、40、95） |
| 2026-12-02 | 步骤 6：110 条打分（对整段算 + 书里的提示词） | 110 / 110 转成整数，平均 37.50（书里 49.45，Llama 3 打的）；0 分 61、1–49 分 7、50–89 分 8、90–100 分 34；一字不差的 17 条全是 100；0.7 分钟；前 5 条重问分数相同 |
| 2026-12-02 | 步骤 6：四种组合（顺序同步骤 5） | 平均 37.5 / 38.4 / 34.9（106 条转成整数）/ 35.2；加不加标题只有 1 条分数变了；只对回复算 + 加上标题 vs 对整段算 + 加上标题：高 13、低 18、一样 79 |
| 2026-12-02 | 步骤 6：实验 A，对照题 | 标准答案本身 110 条全是 100；别的题的标准答案 108 条 0、2 条 100；空回复 94 条：60 条 0、30 条 100、4 条转不成整数 |
| 2026-12-02 | 步骤 6：实验 B，让评委先思考 | 判错的 34 条空回复全部改判 0（每条 3.4 秒）；前 10 条回复：6 条不变、3 条变了（60 → 40、100 → 85、0 → 20）、1 条想满 4096 个 token 没给分；每条 4.2 ~ 85.0 秒 |
| 2026-12-02 | 步骤 6：空回复直接记 0 分 | 只对回复算 + 书里的提示词 34.9 → 6.4，其他三种不变 |
| 2026-12-02 | 步骤 6：沉淀 `llm_lab.ch07` | 18 个测试通过（全部 152 个）；读回存盘的模型，`generate_response` 重现步骤 5 的回复（前 5 条 × 2 种提示词），`generate_model_scores` 重现前 5 条的分数 |

## 疑问
