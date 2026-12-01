# Ch07 · 微调以遵循指令（Finetuning to Follow Instructions）

## 参考

- [ch07.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb)
- [gpt_instruction_finetuning.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/gpt_instruction_finetuning.py)
- [ollama_evaluate.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ollama_evaluate.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch07.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch07.py)
- 本章全部材料（含 bonus）：[ch07](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07)
- 现代实现对照：HF 的 chat template（`tokenizer.apply_chat_template`）；评估可换成任何本地模型。

## 本章内容

Alpaca 格式 prompt → 自定义 collate（padding、`-100` 忽略 token）→ 微调 GPT-2 medium（355M）→ 用 Ollama 里的 Llama 3 给回复打分（需 `brew install ollama && ollama pull llama3`）。

GPT-2 权重：`llm_lab.download_gpt2(...)` 下载 safetensors 到 `models/`，不用书里依赖 TensorFlow 的 `gpt_download.py`。 官方 bonus 的 [weight-loading-hf-safetensors.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/02_alternative_weight_loading/weight-loading-hf-safetensors.ipynb) 里有一行注释，说 `openai-community/gpt2-medium` 的这个文件 “seems to have issues via `generate`”（没有说明原因）；遇到时改用 HF 上 `rasbt/gpt2-from-scratch-pytorch` 的 `gpt2-medium-355M.safetensors`（已是书中 GPTModel 的 key 命名）。

## 前置知识与学习材料

本章的重点在**数据怎么组织成训练批次**（自定义 `collate_fn`），训练本身沿用 ch05。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | 指令微调：把（指令、输入、回复）拼成一个提示词，让模型学会照指令回答（Alpaca 风格，7.2）；用另一个更强的 LLM 给回复打分来评估（7.8） |
| 编程 | 自定义 `collate_fn`（按批动态填充，构造 inputs 和 targets，7.3）；`functools.partial` 把参数绑定给 collate；JSON 读写；`ignore_index=-100`（把填充位置的目标设为 `-100`，让交叉熵忽略它们）；调用本地 Ollama 的接口（可选，评估用） |
| 数学 | 同 ch05：交叉熵 |

### 来自前面章节的什么

- **ch05**：`train_model_simple`、`plot_losses`、`load_weights_into_gpt`，以及 `generate` 生成函数。没做完 ch05 的 5.5，这里没法加载 GPT-2。本仓库已沉淀为 `llm_lab.ch05`，`from llm_lab.ch05 import train_model_simple, generate, load_pretrained_gpt2` 等；`gpt2-medium` 用同一套映射，但还没有逐个对照过，用到时先和 HF 对比 logits。
- **ch06**：微调的整体流程和 `DataLoader` 的使用思路。
- **ch02 步骤 3**：`<|endoftext|>`（ID 50256）作填充 token。注意本章**不再用** `create_dataloader_v1`，因为指令数据是一条条长度不等的样本，要用自定义 collate 填充。

### 本机注意

评估部分需要 Ollama，是可选的。这台机器**还没有安装 Ollama**（`brew install ollama`，再 `ollama pull llama3`，约 4.7 GB；磁盘还剩 300 多 GB，够用）。

### 本机性能（Apple M5，32 GB 统一内存，MPS；2026-12-01 实测）

跑得动，内存也有富余。用随机初始化的权重实测（只测算力）；书里的指令数据 1100 条（训练 935 / 验证 55 / 测试 110），按书里的格式编码，**token 数很短：中位数 55、最长 91**，batch 补齐后平均每步 8 × 70 ≈ 560 个 token，所以比「355M 的模型、上下文 1024」听起来轻得多：

| 环节 | 实测 | 估计的总耗时 |
| --- | --- | --- |
| GPT-2 medium（355M）全量微调，`batch_size = 8` | 序列 70：每步 0.82 秒、占用约 9.4 GB；序列 91（最长）：0.99 秒、约 10.4 GB；序列 256（长 3 倍的余量测试）：2.48 秒、约 15.5 GB | 2 个 epoch × 116 步 = 232 步，**纯训练约 3.2 分钟**；加上每 5 步一次的评估（估算），约 5 ~ 6 分钟 |
| 给 110 条测试样本逐条生成回复（`batch = 1`，没有 KV cache） | 每个新 token 约 66 毫秒；数据集里的回复平均只有 12 个 token（最长 50） | 约 1.5 分钟；如果模型不输出结束符，每条要生成满 256 个 token，最坏约 30 分钟 |
| 用 Llama 3 8B（Ollama）给回复打分 | **没有测**（还没安装 Ollama）；模型 4.7 GB，加载后约 5 ~ 6 GB | 估计几分钟 |

对照书里的表：M3 MacBook Air 的 GPU 上 `gpt2-medium` 微调约 10.8 分钟。注意：上面实测的是纯训练，和书里含评估的数字不能直接比。内存：训练时 10 ~ 15 GB，Ollama 约 6 GB，加起来远低于 32 GB；稳妥起见，评估前可以先把微调好的模型存盘、释放内存。`gpt2-medium` 的权重约 1.4 GB，要下载（`llm_lab.download_gpt2("gpt2-medium")`）。

上面的显存数字是 MPS 的 `driver_allocated_memory`，包含缓存，而且在同一个进程里依次测三个序列长度时是累加的，所以后两个是上界。

### 补法

- [Appendix A](../appendix-A/README.md) 的 A.6（数据加载器）。
- PyTorch 文档 [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)：看 `ignore_index` 参数的说明。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
