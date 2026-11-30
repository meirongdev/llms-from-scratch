# Appendix D · 训练循环的进阶技巧（Adding Bells and Whistles to the Training Loop）

## 参考

- [appendix-D.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-D/01_main-chapter-code/appendix-D.ipynb)
- 书的参考实现：[llms_from_scratch/appendix_d.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_d.py)
- 本章全部材料（含 bonus）：[appendix-D](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-D)
- 现代实现对照：`torch.optim.lr_scheduler.SequentialLR(LinearLR, CosineAnnealingLR)`、`torch.nn.utils.clip_grad_norm_`。

## 本章内容

学习率 warmup、cosine 衰减、梯度裁剪，替换 ch05 的 `train_model_simple`。

## 前置知识与学习材料

本附录是对 ch05 训练循环的**改进**，先做完 ch05 再读。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | 学习率 warmup（开始用很小的学习率，避免一上来训练不稳定）；余弦衰减（后期把学习率逐渐降下来）；梯度裁剪（梯度范数超过阈值时整体缩放，防止梯度爆炸） |
| PyTorch | 在训练循环里手动修改优化器的学习率（官方 notebook 通过 `optimizer.param_groups` 做，出现 6 处）；`torch.nn.utils.clip_grad_norm_`；`math.cos` |
| 数学 | 余弦函数（学习率曲线的形状） |

### 来自前面章节的什么

- **ch05**：训练循环 `train_model_simple`（本附录就是改写它），以及 `calc_loss_batch`、`evaluate_model`、`generate_and_print_sample`、`plot_losses`。
- **ch04**：`GPTModel`。
- **ch02 步骤 5**：`create_dataloader_v1`。

### 补法

- PyTorch 文档 [`clip_grad_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)。
- [Appendix A](../appendix-A/README.md) 的 A.7（训练循环）。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
