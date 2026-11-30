# Appendix A · PyTorch 入门（Introduction to PyTorch）

## 参考

- [code-part1.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/code-part1.ipynb)
- [code-part2.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/code-part2.ipynb)
- [DDP-script.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/DDP-script.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/appendix_a.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_a.py)
- 本章全部材料（含 bonus）：[appendix-A](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-A)
- 现代实现对照：`torch.compile`、`torch.autocast`（bf16 混合精度）、`torch.accelerator`（统一的设备 API）。

## 本章内容

张量、autograd、`nn.Module`、`Dataset`/`DataLoader`、训练循环、GPU/MPS。DDP 需要多张 NVIDIA 卡，Mac 上了解即可。

## 学什么、先读哪几节

官方 notebook（`code-part1.ipynb`）的小节：A.1 PyTorch 是什么 · A.2 张量 · A.3 计算图 · A.4 自动求导 · A.5 多层神经网络（`nn.Module`）· A.6 数据加载器 · A.7 训练循环 · A.8 保存与加载模型 · A.9 GPU 加速。

后面的章节会在这些地方用到它：

| 小节 | 什么时候会用到 |
| --- | --- |
| A.2 张量 | ch02 步骤 5–6：形状 `(batch, seq, dim)`、切片、`stack`、广播 |
| A.4 自动求导 | ch02 步骤 6.4（embedding 只有出现过的行有梯度）；ch05 训练 |
| A.5 `nn.Module` | ch03 起：自己写注意力层、GPT 模型 |
| A.6 数据加载器 | ch02 步骤 5：`Dataset` / `DataLoader` |
| A.7 训练循环 | ch05 预训练，ch06 / ch07 微调 |
| A.9 GPU 加速 | 本机用 MPS，见根 README 的技术栈 |

**时间紧的话，先读 A.2、A.4、A.6**，其余的用到时再回头查。

补充材料：

- PyTorch 官方教程 [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)：和 A.6 互补，讲 `Dataset` 的两个必备方法
- PyTorch 文档 [`torch.nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)：ch02 步骤 6 用到

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
