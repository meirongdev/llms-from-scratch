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

- **ch05**：`train_model_simple`、`plot_losses`、`load_weights_into_gpt`，以及 `generate` 生成函数。没做完 ch05 的 5.5，这里没法加载 GPT-2。
- **ch06**：微调的整体流程和 `DataLoader` 的使用思路。
- **ch02 步骤 3**：`<|endoftext|>`（ID 50256）作填充 token。注意本章**不再用** `create_dataloader_v1`，因为指令数据是一条条长度不等的样本，要用自定义 collate 填充。

### 本机注意

评估部分需要 Ollama，是可选的。

### 补法

- [Appendix A](../appendix-A/README.md) 的 A.6（数据加载器）。
- PyTorch 文档 [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)：看 `ignore_index` 参数的说明。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
