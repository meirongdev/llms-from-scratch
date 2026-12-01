# Ch06 · 微调做文本分类（Finetuning for Text Classification）

## 参考

- [ch06.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb)
- [gpt_class_finetune.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/gpt_class_finetune.py)
- [load-finetuned-model.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/load-finetuned-model.ipynb)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch06.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch06.py)
- 本章全部材料（含 bonus）：[ch06](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06)
- 现代实现对照：HF `GPT2ForSequenceClassification`；`sklearn.metrics`（ref 组）算 precision/recall。

## 本章内容

SMS 垃圾短信数据集 → 把输出层换成分类头 → 冻结大部分层 → 微调并评估准确率。

GPT-2 权重：`llm_lab.download_gpt2(...)` 下载 safetensors 到 `models/`，不用书里依赖 TensorFlow 的 `gpt_download.py`。

## 前置知识与学习材料

本章在 ch05 预训练好的模型上做**微调**，新东西不多，关键是别漏掉 ch05 的内容。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | 微调 vs 预训练；分类微调就是把输出层从「词表大小」换成「类别数」，只训练一小部分参数；为什么用**最后一个 token** 的输出做分类（因果注意力下，只有最后一个位置看过整个序列）；填充（padding）与 `<|endoftext|>` 作填充 token |
| PyTorch / 工具 | pandas 读 CSV、DataFrame 基本操作（本章用它平衡数据集）；自定义 `Dataset`（编码后填充到等长）；`nn.Linear` 替换输出层；`requires_grad=False` 冻结参数；`logits[:, -1, :]` 取最后位置 |
| 数学 | 分类损失（交叉熵，和 ch05 一样）；准确率 |

### 来自前面章节的什么

- **ch04**：`GPTModel`，本仓库已沉淀为 `llm_lab.ch04`，直接 `from llm_lab.ch04 import GPTModel`。
- **ch05**：`load_weights_into_gpt`（加载预训练权重）。ch05 的 5.5 没做完，这一章没法开始。本仓库已沉淀为 `llm_lab.ch05`：`load_pretrained_gpt2("gpt2")` 一步得到加载好预训练权重的模型。
- **ch04、ch05 的工具函数**：`generate_text_simple`（ch04）、`text_to_token_ids`、`token_ids_to_text`（ch05），都在 `llm_lab.ch04`、`llm_lab.ch05` 里。分类用的损失和准确率函数是本章自己定义的，不是从 ch05 搬来的。
- **ch02**：步骤 3 的特殊 token（填充用 `<|endoftext|>`）、步骤 5 的 `Dataset` / `DataLoader`。

### 本机性能（Apple M5，32 GB 统一内存，MPS；2026-12-01 实测）

跑得动，而且很轻松。用随机初始化的权重实测（只测算力，和真实权重的计算量一样）：GPT-2 small（124M）换成 2 分类头、只训练最后一个块 + `final_norm` + 分类头（约 709 万个参数），`batch_size = 8`、序列 120 个 token：**每步约 0.11 秒，占用约 1 GB**；书里的设置是 5 个 epoch、训练集 1045 条，约 650 步，**纯训练约 1.2 分钟**（不含评估）。书里写的是在 M3 MacBook Air 上约 5 分钟。

### 补法

- pandas 官方的 [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)：够本章用。
- [Appendix A](../appendix-A/README.md) 的 A.6（数据加载器）和 A.7（训练循环）。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
