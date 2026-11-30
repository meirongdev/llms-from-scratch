# Appendix E · 用 LoRA 做参数高效微调（Parameter-efficient Finetuning with LoRA）

## 参考

- [appendix-E.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb)
- 书的参考实现：[llms_from_scratch/appendix_e.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_e.py)
- 本章全部材料（含 bonus）：[appendix-E](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-E)
- 现代实现对照：HF `peft` 的 `LoraConfig`（需要时 `uv add --group ref peft`）。

## 本章内容

`LoRALayer` / `LinearWithLoRA` / `replace_linear_with_lora`，在 ch06 分类任务上和全量微调对比可训练参数量与效果。

GPT-2 权重：`llm_lab.download_gpt2(...)` 下载 safetensors 到 `models/`，不用书里依赖 TensorFlow 的 `gpt_download.py`。

## 前置知识与学习材料

本附录建立在 **ch06 的整套分类微调**之上，先做完 ch06 再读。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | 参数高效微调（PEFT）：冻结原模型的权重，只训练少量新增参数；LoRA：用两个小矩阵的乘积来近似权重的更新量，只训练这两个小矩阵；`rank`（小矩阵的宽度）和 `alpha`（缩放系数） |
| 数学 | 矩阵乘法；低秩的直观含义：`d × d` 的更新量换成 `d × r` 和 `r × d` 两个矩阵（`r` 远小于 `d`），参数量从 `d²` 降到 `2dr`；可训练参数量怎么数 |
| PyTorch | 自定义 `nn.Module`（`LoRALayer`、`LinearWithLoRA` 包装原来的 `nn.Linear`）；`requires_grad=False` 冻结参数；遍历模型并把 `nn.Linear` 替换成带 LoRA 的版本（`replace_linear_with_lora`） |

### 来自前面章节的什么

- **ch06**：官方 notebook 直接 `import` 了 `SpamDataset`、`calc_accuracy_loader`、`train_classifier_simple`，以及下载、平衡垃圾短信数据集的函数（`download_and_unzip_spam_data`、`create_balanced_dataset`、`random_split`）。整个实验就是在 ch06 的分类任务上做对比。
- **ch04、ch05**：`GPTModel`、`load_weights_into_gpt`（加载预训练权重）。

### 补法

- LoRA 原论文：[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)。
- [Appendix A](../appendix-A/README.md) 的 A.5（`nn.Module`）。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
