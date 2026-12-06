# Appendix D · 训练循环的进阶技巧（Adding Bells and Whistles to the Training Loop）

## 参考

- [appendix-D.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-D/01_main-chapter-code/appendix-D.ipynb)
- 书的参考实现：[llms_from_scratch/appendix_d.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_d.py)
- 本章全部材料（含 bonus）：[appendix-D](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-D)
- 现代实现对照：[`torch.optim.lr_scheduler`](https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate)（[`LinearLR`](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LinearLR.html)、[`CosineAnnealingLR`](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)、[`SequentialLR`](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.SequentialLR.html)、[`LambdaLR`](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html)）、[`torch.nn.utils.clip_grad_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)、[`get_total_norm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.get_total_norm.html)、[`clip_grads_with_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grads_with_norm_.html)。
- 原论文与文档：warmup：[Goyal et al. 2017](https://arxiv.org/abs/1706.02677)；Adam 和 AdamW：[Kingma & Ba 2014](https://arxiv.org/abs/1412.6980)、[Loshchilov & Hutter 2017](https://arxiv.org/abs/1711.05101)；余弦衰减（cosine decay）：[Loshchilov & Hutter 2016 · SGDR](https://arxiv.org/abs/1608.03983)；梯度裁剪（gradient clipping）：[Pascanu et al. 2012](https://arxiv.org/abs/1211.5063)；checkpoint：[PyTorch · Saving & Loading a General Checkpoint](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)、[Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html)；MPS 上训练不确定：[PyTorch · Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)、[MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)；教程：[D2L 9.5 Adam 与 AdamW](https://zh.d2l.ai/chapter_optimization/adam.html)、[9.7 学习率调度](https://zh.d2l.ai/chapter_optimization/lr-scheduler.html)。

## 本章内容

学习率 warmup、余弦衰减、梯度裁剪，替换 ch05 的 `train_model_simple`。

**用最新的稳定版做**：PyTorch **2.15.0** + Python 3.15，模型、数据、损失都用前面章节沉淀的 `llm_lab.ch02` / `ch04` / `ch05`。书里的代码手动改 `optimizer.param_groups` 的学习率、自己判断 warmup 阶段；这里换成 `torch.optim.lr_scheduler` 和 `torch.nn.utils` 的现成工具，并和书里的手写版逐位对照。

**书里的数字只能对上开头**：官方 notebook 的输出是 2025-11 用 PyTorch 2.9 在 MPS 上跑的。在 2.15 的 MPS 上，第 1 次评估一致（10.969 / 10.938），第 2 次起出现千分位的差别，之后越差越大；CPU 上从第 1 次就不同（dropout 用的是另一个随机数生成器）。而且 MPS 上的训练**本身就不是确定的**：同一个种子跑两次，结果也不一样（词嵌入的反向传播没有确定性的实现，见实验记录）。所以 D.4 只比较走势（训练损失一路下降、验证损失降到约 6.1 后回升，即过拟合），步骤 5 详细说明。

**书里没有的**：步骤 6 做了保存和恢复训练（checkpoint 里要有什么、少存一样会怎样）。整个附录稳定下来的代码沉淀为 `llm_lab.appendix_d`，有对照测试（`tests/test_appendix_d.py`）。

### 新旧写法对照（都在本机的 2.15 上验证过）

| 书里的写法 | PyTorch 2.15 下 | 步骤 |
| --- | --- | --- |
| 拆版本号字符串，MPS 只在 PyTorch ≥ 2.9 时使用 | `get_device()`（`torch.accelerator`）；版本比较直接写 `torch.__version__ >= (2, 9)` | 1 |
| `from previous_chapters import ...`（或 `llms_from_scratch` 包） | `from llm_lab.ch02 / ch04 / ch05 import ...`（本仓库沉淀的实现） | 1 |
| 每一步手动算学习率，再写进 `optimizer.param_groups` | `torch.optim.lr_scheduler`：只 warmup 用 `LinearLR(start_factor=initial/peak, total_iters=warmup)`，和 D.1 的手写版最大差 3.5e-18；warmup + 余弦用 `SequentialLR(LinearLR, CosineAnnealingLR)`（D.2 的设置最大差 3.5e-18，切换点没有跳变）或 `LambdaLR` 套用书里的公式（最大差 1.7e-18；「峰值 × (公式 ÷ 峰值)」不一定能还原到最后一位，D.4 的设置下 135 步逐位相同，D.2 的设置下 108 步）。`OneCycleLR` 不能直接替换：warmup 是余弦形的，默认还让 AdamW 的 `beta1` 在 0.85 ~ 0.95 之间变化。两个调度器各自 `step()` 会让学习率相乘（最高只到 0.0085）。每步在 `optimizer.step()` 之后调用 `scheduler.step()`，反了会警告；调度器有 `state_dict()`，恢复训练时学习率能接着走 | 2、3 |
| `clip_grad_norm_(..., max_norm=1.0)` 的返回值没有用 | 它返回裁剪**前**的总范数，可以用来监控训练；也可以拆成两步：`get_total_norm` 算范数，`clip_grads_with_norm_` 缩放，结果逐位相同。梯度里有 `inf` / `nan` 时默认不报错，梯度悄悄变成 0 和 `nan`；`error_if_nonfinite=True` 会报错 | 4 |
| `find_highest_gradient`：`param.grad.data.flatten().max()` | 取的是最大值，不是绝对值最大，会漏掉最大的负梯度（这里 0.0529 vs 绝对值最大 0.0674）；不用 `.data`，直接用 `p.grad` 或 `.detach()` | 4 |
| 书里没有（ch05 的 5.4 存「模型 + 优化器」） | checkpoint 存模型、优化器、调度器的 `state_dict()`、随机数状态（`torch.get_rng_state()`，MPS 上还有 `torch.get_device_module(device).get_rng_state()`；2.15 的 `torch.accelerator.random` 只有 `get_rng_state`，没有 `set`）和进度；恢复时先创建调度器、再载入优化器状态。只含张量和基本类型，`torch.load` 默认的 `weights_only=True` 能直接读 | 6 |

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
- **附录 A**：步骤 2（`.backward()` 累加、`zero_grad`）、步骤 5（训练循环、保存和加载）、步骤 6（MPS 和 CPU 的结果为什么不同）。

### 补法

- [神经网络与优化直觉](../docs/neural-networks-and-optimization.md)（3Blue1Brown Ch2–Ch3 归档）：损失地形、学习率步长与震荡的几何直觉（对应步骤 2 warmup 实验）。
- PyTorch 文档 [`clip_grad_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)、[How to adjust learning rate](https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate)。
- [Appendix A](../appendix-A/README.md) 的 A.7（训练循环）。

## 进度

实验都在 [appendix-D.ipynb](appendix-D.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 准备：设备、数据、模型；训练要多少步（附录 D 开头）
- [x] 步骤 2 · 学习率 warmup：为什么要从小学习率开始；`LinearLR`（D.1）
- [x] 步骤 3 · 余弦衰减：`CosineAnnealingLR`、`SequentialLR`、`LambdaLR`（D.2）
- [x] 步骤 4 · 梯度裁剪：L2 范数；`clip_grad_norm_`、`get_total_norm`（D.3）
- [x] 步骤 5 · 改进后的训练函数；为什么和书里的数字对不上（D.4）
- [x] 步骤 6 · 保存和恢复训练；回顾；沉淀为 `llm_lab.appendix_d`

## 笔记

**步骤 1 · 准备：设备、数据、模型**

- **设备**：书里拆版本号字符串，MPS 可用且 PyTorch ≥ 2.9 才用 MPS（注释说更早的版本在 MPS 上结果不稳定）。`torch.__version__` 是 `TorchVersion`，可以直接和元组比较；选设备用 `get_device()`，这台机器是 `mps`。
- **数据**：the-verdict 20479 个字符、5145 个 token；前 90% 做训练集，窗口长度和步长都是 256：训练集 9 个 batch × 2 × 256 = 4608 个 token / epoch，验证集 1 个 batch（512 个 token）。很小，容易过拟合。
- **模型**：`GPT_CONFIG_124M` 把上下文改成 256，162.4 M 个参数（输出层不和词嵌入共享权重）。种子 123 下初始损失：训练集 10.988、验证集 10.981，略高于 `ln(50257) = 10.825`。初始 logits 的标准差 σ = 0.577；交叉熵 = `logsumexp(logits) - 正确 token 的 logit`，logits 是独立随机数时约为 `ln(V) + σ²/2 = 10.991`，和实测只差千分之几。初始损失约 11 是「瞎猜」的水平：训练中损失如果高过它，说明更新把模型弄得比瞎猜还差。
- **规模**：15 个 epoch × 9 步 = 135 步，warmup 取 20% = 27 步（书里说一般占 0.1% ~ 20%）。MPS 上训练一步约 0.29 秒（第一步约 1 秒，含预热），135 步约 39 秒，不含评估和生成。

**步骤 2 · 学习率 warmup**

- **AdamW 的第一步（书里没讲）**：第 1 步时 `m̂ = g`、`v̂ = g²`，`m̂ / √v̂ = ±1`，每个参数都移动约一个学习率，和梯度大小无关。学习率 0.01、新模型、一个 batch：`trf_blocks.0.att.W_query.weight` 移动量中位数 0.00999，98.0% 的元素和 0.01 相差不到 2%（前馈层 99.6%、输出层 91.2%），而它们的初始标准差只有 0.0208，一步移动了自身大小的一半。同样的学习率用 SGD，移动量中位数只有 7.5e-08。LayerNorm 的 `scale`（初始全 1）中位数 0.009：权重衰减 `0.01 × 0.1 × 1 = 0.001` 抵掉了一部分。词嵌入 99.5% 的元素这一步梯度为 0（batch 里没出现的 token），只有权重衰减的移动（中位数 0.00068）。所以 warmup 对 Adam 特别重要：步长基本由学习率决定。
- **书里的手写版（D.1）**：`initial_lr = 1e-4`、`peak_lr = 0.01`、27 步，每步 `initial + step × 增量` 写进 `param_groups`；第 26 步 0.009633，第 27 步起 0.01。
- **`LinearLR`**：`start_factor = initial / peak = 0.01`、`total_iters = 27`；创建时就把优化器的学习率改成 0.0001。和手写版最大差 3.5e-18，135 步里 4 步逐位相同（它用递推：上一步 × 比例）。`get_last_lr()` 是下一步要用的学习率。`scheduler.step()` 在 `optimizer.step()` 之前调用会警告 `Detected call of lr_scheduler.step() before optimizer.step()`。
- **实验（书里没做，前 18 步，种子 123 / 124）**：峰值 1e-2 不 warmup，第 1 步降到 9.3 / 9.7，第 2 步起冲到 12.2 / 12.5，最高 14.2 / 13.2，高过初始的 11；warmup 时平稳降到约 6.4（第 10 步前后），学习率升到约 0.005（第 14 步前后）后又回升到 7.1 / 7.2，峰值本身太高。峰值 1e-3 不 warmup 时第 18 步已到 6.1，但种子 124 在第 13 步跳到 14.8（尖峰）；warmup 时第 18 步 6.4 / 6.3，曲线平滑。8 次训练共 79 秒；和写这一步前的原型输出逐个相同。

**步骤 3 · 余弦衰减**

- **书里的手写版（D.2）**：warmup 后 `lr = min + (peak - min) · ½ · (1 + cos(π · progress))`，`min_lr = 0.1 × initial_lr = 1e-5`。第 0 步 0.0001、第 27 步 0.01、第 81 步（衰减过半）0.005005、最后一步 1.21e-05：最后一步 `progress = 107/108`，还差一步才到 `min_lr`。
- **余弦 vs 线性衰减**：衰减阶段的平均学习率都是 0.005051（余弦关于中点对称，正好抵消）；余弦有 23 步高于峰值的 90%、22 步低于 10%，线性只有 11 步、10 步。区别只在分配：余弦在高位和低位停留更久，中间走得快。
- **`SequentialLR(LinearLR, CosineAnnealingLR, milestones=[27])`**：和手写版最大差 3.5e-18（39 / 135 步逐位相同）；第 26 ~ 28 步 0.009633、0.010000、0.009998，切换点没有跳变。**`LambdaLR(书里的公式 / peak)`**：最大差 1.7e-18（108 / 135）。
- **`OneCycleLR`**（`pct_start`、`div_factor`、`final_div_factor` 配成同样的起点、峰值和终点）：和手写版最大差 1.3e-03；上升段是余弦形的（第 1、2 步 0.000136、0.000244，线性 warmup 是 0.000467、0.000833）；默认 `cycle_momentum=True`，AdamW 的 `beta1` 在 0.85 ~ 0.95 之间变化，`cycle_momentum=False` 才保持 0.9。
- **陷阱**：`LinearLR` 和 `CosineAnnealingLR` 都直接作用在同一个优化器上、每步各 `step()` 一次：学习率最高只到 0.008538，最后一步 0.001372（应该约 0.000012）。它们都是「当前学习率 × 比例」的递推，两个同时作用就相乘了；`SequentialLR` 任何时刻只让一个起作用。

**步骤 4 · 梯度裁剪**

- **书里的例子**：`G = [[1, 2], [2, 4]]`，`‖G‖₂ = 5`；`clip_grad_norm_` 返回 5（裁剪**前**的范数），裁剪后和 `G / 5` 差 1.8e-07、范数 0.9999998：缩放系数是 `max_norm / (范数 + 1e-6)`。多个参数时总范数 = 拼成一个向量再算（`[3, 0]` 和 `[4]` → 5）；没超过 `max_norm` 时不动。
- **新版本**：`get_total_norm`（只算，不改梯度）+ `clip_grads_with_norm_`（用给定的范数缩放），和 `clip_grad_norm_` 逐位相同；拆开后中间可以记录日志或在进程间汇总范数。
- **`inf` / `nan`**：有 `inf` 时范数是 `inf`，系数 0，梯度变成 `[0, nan, 0]`；有 `nan` 时全部变成 `nan`；默认不报错也不警告。`error_if_nonfinite=True` 报 `The total norm of order 2.0 for gradients from parameters is non-finite`。所以值得检查返回值（`GradScaler` 遇到非有限梯度就跳过这一步）。
- **书里的 `find_highest_gradient`**（种子 123 的新模型、训练集第一个 batch）：返回 0.0529，但最小值是 -0.0674，绝对值最大的是它；书里的函数取最大值而不是绝对值最大。裁剪前总范数 2.2866，最大值 0.0529 → 0.0231，比例 0.4373 正好等于 `1 / 2.2866`：每个梯度都乘了同一个系数。裁剪后梯度范数最大的是 `out_head.weight`（0.623，总范数 1）。
- **按值裁剪 vs 按范数裁剪**（在总范数 1 的梯度上）：`clip_grad_value_(0.001)` 只截断了 0.04% 的分量，和原梯度的余弦相似度就降到 0.9147；`clip_grad_norm_(0.5)` 余弦相似度 1.0000、范数 0.5。
- **训练中的梯度范数（书里 D.4 的设置，warmup 后才裁剪）**：41 秒。warmup 的 27 步范数全都大于 1（中位数 2.02，最大 12.29，出现在快到峰值时），但不裁剪；之后 108 步里 63 步大于 1 被裁剪（中位数 1.27 ~ 1.28，最大 5.37）。每个 epoch 的中位数 2.42、1.88、1.70、1.98、2.65、2.43、1.69 … 0.49：warmup 结束后先升，之后随着模型背下训练集一路下降，第 11 个 epoch 起低于 1。用 Adam 时，所有步乘同一个数不改变步长；裁剪只缩小范数大的步，限制它们在 `m`、`v` 里的分量。很多代码从第一步就裁剪（如 nanoGPT 的 `grad_clip = 1.0`）。

**步骤 5 · 改进后的训练函数**

- **`train_model`**：书里 D.4 的结构不变（峰值取自优化器、warmup 后才裁剪且用 `>=`、每 `eval_freq` 步评估、每个 epoch 续写），学习率交给 `make_warmup_cosine`（`SequentialLR(LinearLR, CosineAnnealingLR)`），裁剪用 `get_total_norm` + `clip_grads_with_norm_`，多返回每一步的 `grad_norms`。
- **换成调度器不改变训练**：CPU 上（确定的），上下文 64、同样的 batch，书里的手写学习率 vs `make_warmup_cosine` 各训练 10 步：损失和参数逐位相同（最大差 0），9 秒。
- **完整训练（书里 D.4 的设置，MPS）**：56.5 秒。27 次评估里只有第 1 次和书里相同（10.969 / 10.938）；第 2 ~ 6 次只差千分位（9.336 / 9.458 vs 9.337 / 9.460 …），第 11 次起明显不同；最后 0.480 / 6.296（书里 1.312 / 6.158）。最低验证损失 6.116（第 16 次），书里 6.122（第 20 次）。走势一样：训练损失一路下降，验证损失降到 6.1 左右后回升。
- **为什么对不上**：版本不同（2.9 vs 2.15，MPS 的 kernel 每个版本都有大量改动），微小的数值差别被训练放大；而且 MPS 上训练本身不确定：`torch.use_deterministic_algorithms(True)` 报 `embedding_dense_backward_mps does not have a deterministic implementation`（2.13 起 MPS 会提醒，2.15 起报错）。同一个种子训练两次（54 步）：第 6 步损失差 9.5e-07，第 11、16 步又完全相同（差别可能只在算损失的求和顺序上），第 53 步差 1.3e-04。CPU 上确定，但 dropout 用的是 CPU 的随机数生成器，和 MPS 是两条路。所以和书里只能比走势。
- **背下了训练集**：训练完续写 `Every effort moves you`（贪心 50 个 token），续写 184 个字符里最长的一段原文有 141 个字符（`"Yes--quite insensible to the irony. She wanted him vindicated--and by me!" He laughed again, and threw back his head to look up at the`），在训练集的第 13236 个字符处。

**步骤 6 · 保存和恢复训练（书里没有）**

- **设置**：小模型（`GPTModel`，嵌入 128、2 层、4 头、上下文 64，13.27 M 个参数），the-verdict 训练集，batch 8，一个 epoch 9 步；6 个 epoch（54 步），warmup 10 步，峰值 5e-3，`initial_lr = min_lr = 1e-5`，warmup 后裁剪到 1.0。第 3 个 epoch 结束（第 27 步）保存，都在 CPU 上（确定的）。不中断时 5.8 秒，损失 10.990 → 6.157（保存时）→ 5.565。
- **checkpoint 的内容**：AdamW 每个参数存 `step`、`exp_avg`（m）、`exp_avg_sq`（v），m、v 和参数同形状，优化器 106.2 MB 是模型 53.1 MB 的两倍，文件 159.3 MB。步骤 5 的模型（162.4 M）存一次约 1.95 GB。`param_groups[0]` 里有当前学习率 0.003377 和 `initial_lr` 0.005（峰值）。`SequentialLR` 的 `last_epoch` 27 = 走过的步数；`LinearLR` 的 `last_epoch` 停在 9，`CosineAnnealingLR` 走了 17 步。CPU 随机数状态 5056 字节。
- **全部恢复**（种子 999 新建模型和优化器 → 先创建调度器 → 载入模型、优化器、调度器、随机数，从第 27 步接着训练）：后 27 步的损失、学习率、最后的参数和一口气训练完的**逐位相同**。
- **少存一样**（最后 9 步的平均损失，不中断时 5.667）：
  - 只存模型：4.720。学习率从 1e-5 重新 warmup，又升到峰值 5e-3，后半段多了很多大学习率的步，这个没训练够的小模型的训练损失反而更低，但已经不是同一次训练。
  - 不存调度器（ch05 的做法）：32.201，最高 43.7。新调度器在恢复出来的 3.4e-3 上乘 `LinearLR` 第 1 步的比例（约 51）→ 0.17、0.34……最高 1.5；新调度器第 10 步（第 37 步）切换到余弦时从 `base_lrs` 重算，学习率才回到 5e-3，模型已经坏了。
  - 不存随机数：5.688。从第一步起不同（dropout 掩码、每个 epoch 的打乱顺序），学习率完全一样。
  - 不存步数：完全相同。前 10 步以为还在 warmup、不裁剪，但这段时间梯度范数都不到 1，本来就不裁剪。峰值 1e-3 的准备实验里就不同了（见实验记录）。步数也能从调度器的 `last_epoch` 推出来。
  - 先载入优化器、再创建调度器：5.990。`make_warmup_cosine` 读到的「峰值」是恢复出来的 3.4e-3，构造函数又把学习率改成 5e-3 × 1e-5 / 3.4e-3 ≈ 1.5e-5；载入调度器状态不改优化器的学习率，余弦在这个值上递推，一直停在 1e-5 附近。
  - 都不报错。根本原因：`LinearLR`、`CosineAnnealingLR` 在优化器的**当前学习率**上按比例递推，调度器的状态里只有计数和比例（`_last_lr` 只是记录）。
- **`state_dict()` 是引用**：第 27 步留在内存里的 `state_dict()`，训练结束后变成了第 54 步的值（和模型共用内存，AdamW 的 `step` 也变成 54）；`copy.deepcopy` 后才是独立的。`torch.save` 立刻写文件，不受影响。
- **沉淀 `llm_lab.appendix_d`**：`warmup_cosine_lr`（书里的公式）、`make_warmup_cosine`、`find_highest_gradient`（绝对值最大）、`train_model`、`save_checkpoint` / `load_checkpoint`（CPU 和加速器的随机数、`extra` 进度）。用沉淀的函数重做一遍保存和恢复，结果和不中断的逐位相同。15 个对照测试；变异检验 25 种抓到 24 种，漏掉的是「公式里 warmup 的判断 `<` 改成 `<=`」，第 `warmup_steps` 步两个分支都是峰值（等价变异）。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-12-02 | 准备：书里 D.4 的训练（`peak_lr=1e-3`、`initial_lr=min_lr=1e-5`、warmup 27 步、warmup 后裁剪到 1.0），用 `llm_lab` 的实现在 2.15 上各跑一次 MPS 和 CPU，和书里 27 次评估对照 | MPS：第 1 次评估一致（10.969 / 10.938），第 2 次 9.336 / 9.458（书里 9.337 / 9.460），之后越差越大，最后一次训练 0.327 / 验证 6.358（书里 1.312 / 6.158），用时 56.8 秒；CPU：第 1 次就不同（10.934 / 10.939），最后 0.035 / 6.937，用时 111.4 秒。走势一样：验证损失降到约 6.1 后回升 |
| 2026-12-02 | 准备：MPS 上同一个种子跑两次、换种子（123、123、124、125），同样的设置 | 同一个种子：前 6 次评估相同，之后分岔，最后整个训练集的损失 0.462 / 0.386；不同种子：训练集 0.146 ~ 0.473，验证集 6.324 ~ 6.666。每次约 47 秒 |
| 2026-12-02 | 准备：`torch.use_deterministic_algorithms(True)` 后在 MPS 上训练 `GPTModel` | 反向传播报 `embedding_dense_backward_mps does not have a deterministic implementation`：MPS 上训练不确定的来源是词嵌入的反向传播（ch06 笔记里「全部参数这一组每次结果不同」的推测得到证实） |
| 2026-12-02 | 准备：书里的手写学习率公式 vs `LambdaLR` vs `SequentialLR(LinearLR, CosineAnnealingLR)`（135 步，D.4 的设置：峰值 1e-3、`initial_lr = min_lr = 1e-5`） | `LambdaLR` 逐位相同；`SequentialLR` 最大差 3e-19，135 步里 52 步逐位相同；都没有警告 |
| 2026-12-02 | 准备：峰值 1e-3 下 5 种设置 × 2 个种子（恒定 4e-4、恒定 1e-3、只 warmup、warmup + 余弦、warmup + 余弦 + 裁剪），15 个 epoch | 看不出稳定的差别：最低验证损失 6.13 ~ 6.57，种子之间的差别和设置之间的差别一样大；ch05 的恒定 4e-4 反而最低（6.129 / 6.207）。数据太小，这几个技巧的作用被噪声盖住了 |
| 2026-12-02 | 准备：峰值 3e-3、1e-2，有没有 warmup × 有没有裁剪，5 个 epoch，2 个种子 | 1e-2 不 warmup：两个种子的损失都在第 2 ~ 4 步从 9.3 跳到 12 ~ 14（高过初始的 11）；有 warmup：10.9 → 9.4 → 8.8 → 8.2 平稳下降。裁剪的影响不明显。3e-3 时差别小 |
| 2026-12-02 | 步骤 1：设备、数据、模型、初始损失、一步的用时 | 见笔记 |
| 2026-12-02 | 步骤 2：AdamW 第一步（lr = 0.01）各类参数的移动量 | 线性层的权重 91 ~ 100% 的元素移动约 0.01（初始标准差 0.0208）；SGD 同样的学习率中位数 7.5e-08 |
| 2026-12-02 | 步骤 2：D.1 的手写 warmup vs `LinearLR` | 最大差 3.5e-18，4 / 135 步逐位相同 |
| 2026-12-02 | 步骤 2：峰值 1e-3 / 1e-2 × 有没有 warmup × 种子 123 / 124，前 18 步 | 1e-2 不 warmup 第 2 步起高过初始损失（最高 14.2 / 13.2）；1e-2 warmup 平稳起步，学习率到约 0.005 后回升；1e-3 不 warmup 更快，种子 124 在第 13 步有一次尖峰（14.8） |
| 2026-12-02 | 步骤 3：D.2 的手写版 vs `SequentialLR` / `LambdaLR` / `OneCycleLR`；余弦 vs 线性衰减；两个调度器各自 `step()` | 最大差 3.5e-18 / 1.7e-18 / 1.3e-03；`OneCycleLR` 默认改 `beta1`（0.85 ~ 0.95）；余弦和线性的平均学习率相同（0.005051）；各自 `step()` 时最高只到 0.008538 |
| 2026-12-02 | 步骤 4：书里 D.3 的例子、`inf` / `nan` 梯度、`find_highest_gradient`、按值 vs 按范数裁剪 | 见笔记；`get_total_norm` + `clip_grads_with_norm_` 和 `clip_grad_norm_` 逐位相同 |
| 2026-12-02 | 步骤 4：D.4 的设置训练一次，记录每一步裁剪前的总范数（两次运行） | warmup 27 / 27 步大于 1（最大 12.29，不裁剪）；之后 63 / 108 步被裁剪；范数从约 2.4 降到 0.49；最后 9 步平均训练损失 0.254 ~ 0.255 |
| 2026-12-02 | 步骤 5：CPU 上书里的手写学习率 vs `make_warmup_cosine`，各训练 10 步 | 损失和参数逐位相同 |
| 2026-12-02 | 步骤 5：新的 `train_model` 按书里 D.4 的设置完整训练（MPS） | 第 1 次评估一致，之后越差越大；最后 0.480 / 6.296（书里 1.312 / 6.158）；最低验证 6.116；56.5 秒 |
| 2026-12-02 | 步骤 5：MPS 上同一个种子训练两次（54 步） | 第 6 步起出现 1e-6 量级的差，第 53 步差 1.3e-04 |
| 2026-12-02 | 步骤 5：训练后的续写里，最长的训练集原文 | 184 个字符里 141 个是连续的原文 |
| 2026-12-03 | 准备：小模型（13.27 M）、峰值 1e-3、4 个 epoch（36 步，warmup 7），第 2 个 epoch 后保存，CPU 上各种恢复方式 | 全部恢复逐位相同；不存步数：恢复后第 2 步的损失起不同，最大差 9.5e-03（warmup 后 29 步里 19 步梯度范数大于 1，前几步漏了裁剪）；只换新的优化器（其余都恢复）：学习率一直是 1e-5（调度器的构造函数改了学习率，载入调度器状态不改回来）；不存调度器：学习率在恢复后的前 4 步就升到 3e-2 |
| 2026-12-03 | 步骤 6：峰值 5e-3、6 个 epoch（54 步），第 27 步保存，CPU；全部恢复 vs 一口气训练完 | 后 27 步的损失、学习率、最后的参数逐位相同；checkpoint 159.3 MB（模型 53.1 + 优化器 106.2） |
| 2026-12-03 | 步骤 6：只存模型 / 不存调度器 / 不存随机数 / 不存步数 / 先载入优化器再创建调度器 | 最后 9 步平均损失 4.720 / 32.201 / 5.688 / 5.667 / 5.990（不中断 5.667）；不存调度器时学习率最高 1.5、损失最高 43.7；顺序反了学习率约 1.5e-5；不存步数这一次逐位相同 |
| 2026-12-03 | 步骤 6：内存里的 `state_dict()`（第 27 步） | 训练结束后和模型共用内存，AdamW 的 `step` 变成 54；`deepcopy` 后独立 |
| 2026-12-03 | 沉淀：`tests/test_appendix_d.py`（15 个）和变异检验 | 全部通过；25 种变异抓到 24 种（漏掉的是等价变异） |

## 疑问
