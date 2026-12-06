# Appendix E · 用 LoRA 做参数高效微调（Parameter-efficient Finetuning with LoRA）

## 参考

- [appendix-E.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb)
- 书的参考实现：[llms_from_scratch/appendix_e.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_e.py)
- 本章全部材料（含 bonus）：[appendix-E](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-E)
- 现代实现对照：HF `peft` 的 [`LoraConfig`](https://huggingface.co/docs/peft/package_reference/lora#peft.LoraConfig) / [`get_peft_model`](https://huggingface.co/docs/peft/package_reference/peft_model#peft.get_peft_model)（需要时 `uv add --group ref peft`）；PyTorch 的 [`torch.nn.utils.parametrize`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.parametrize.register_parametrization.html)（把 LoRA 写成权重的参数化，[教程](https://docs.pytorch.org/tutorials/intermediate/parametrizations.html)）。
- 原论文与文档：[Hu et al. 2021 · LoRA](https://arxiv.org/abs/2106.09685)；低秩的证据：[Aghajanyan et al. 2020](https://arxiv.org/abs/2012.13255)；全量微调的内存账（优化器状态，optimizer state）：[Rajbhandari et al. 2019 · ZeRO](https://arxiv.org/abs/1910.02054)、[Kingma & Ba 2014](https://arxiv.org/abs/1412.6980)；PEFT：[LoRA 概念](https://huggingface.co/docs/peft/conceptual_guides/lora)、[LoRA 开发指南（含合并）](https://huggingface.co/docs/peft/developer_guides/lora)；[`torch.linalg.svd`](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html)（奇异值）；[PyTorch · Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)（冻结）。

## 本章内容

`LoRALayer` / `LinearWithLoRA` / `replace_linear_with_lora`，在 ch06 分类任务上和全量微调对比可训练参数量与效果。

**用最新的稳定版做**：PyTorch **2.15.0** + Python 3.15。数据、模型、训练函数用前面章节沉淀的 `llm_lab.ch05` / `ch06`；GPT-2 权重用 `llm_lab.download_gpt2(...)` 下载 safetensors 到 `models/`，不用书里依赖 TensorFlow 的 `gpt_download.py`。书里手写的 LoRA 照着写一遍，再和 HF 的 `peft`、PyTorch 的 `torch.nn.utils.parametrize` 对照。

**书里的数字**：官方 notebook 的输出是 PyTorch 2.9 在 MPS 上跑的。在 2.15 的 MPS 上，训练前的一切（续写、准确率）逐个相同；LoRA 训练的前 200 步（5 次评估）的损失也逐个相同，之后开始有小的差别（见实验记录）。

### 新旧写法对照（都在本机的 2.15 上验证过）

| 书里的写法 | PyTorch 2.15 下 | 步骤 |
| --- | --- | --- |
| E.2、E.3 把 ch06 的数据准备和模型加载重复一遍（`previous_chapters`、`requests` 下载、TensorFlow 的 `gpt_download`） | `llm_lab.ch06.prepare_sms_spam` / `SpamDataset`、`llm_lab.ch05.load_pretrained_gpt2`（safetensors）；batch 数、续写、训练前的准确率都和书里相同 | 1 |
| 拆版本号字符串，MPS 只在 PyTorch ≥ 2.9 时使用 | `get_device()`（`torch.accelerator`） | 1 |
| `LoRALayer` 的 A 形状 `(d_in, r)`，用 `kaiming_uniform_(a=√5)` 初始化（注释：类似标准初始化） | PyTorch 把第 1 维当 fan_in，按 r = 16 算，上界 0.25；PEFT / 微软 loralib 的 `lora_A` 是 `nn.Linear(d_in, r)` 的权重 `(r, d_in)`，按 d_in 算，上界 0.036，差约 7 倍。作者最早写的是 `randn / √r`，按 r 定大小是有意的约定 | 2 |
| `replace_linear_with_lora`：递归 `named_children` + `setattr`；冻结用循环 `param.requires_grad = False` | `named_modules()` 收集名字 + `set_submodule(名字, 新模块)`（2.3 起），和递归写法逐位相同（参数名、每个 A）；冻结用 `model.requires_grad_(False)` | 3 |
| 手写的 `LoRALayer` / `LinearWithLoRA` | HF `peft`：`get_peft_model(model, LoraConfig(r=16, lora_alpha=16, target_modules=[...]))`，普通 `nn.Module` 也能用，自动冻结其余参数。可训练参数相同（2,666,528）；拷入同样的 A、B（转置）后输出逐位相同。`lora_A` / `lora_B` 是 `nn.Linear`，权重是书里 A、B 的转置；`target_modules="all-linear"` 只在 `PreTrainedModel` 上排除输出层；`modules_to_save=["out_head"]` 让新分类头整个可训练 | 3 |
| 印刷版 `alpha · x A B`、lr 5e-5 | 官方 2025-09 改成 `(alpha / r) · x A B`、lr 8e-4。Adam 下第一步完全等价（只有 B 在动，效果看 `s × lr`），之后 A 的学习率大 16 倍，不是严格的换算。PEFT 默认 `r = lora_alpha = 8`（缩放 1）；`use_rslora=True` 用 `alpha / √r` | 2 |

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
- [冻结参数是什么意思](freezing.md)：`requires_grad=False` 做了什么、省了什么（LoRA 省内存不省计算）、冻结和换层的顺序、和 `eval()` / `no_grad` / `detach` 的区别。
- [Appendix A](../appendix-A/README.md) 的 A.5（`nn.Module`）。

## 进度

实验都在 [appendix-E.ipynb](appendix-E.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 准备：LoRA 要解决什么；数据和模型；ΔW 真的是低秩的吗（E.1 ~ E.3）
- [x] 步骤 2 · `LoRALayer`：A、B、rank、alpha；初始化；缩放和学习率（E.4）
- [x] 步骤 3 · 换上 LoRA：`LinearWithLoRA`、`replace_linear_with_lora`；冻结；和 PEFT 对照（E.4）
- [ ] 步骤 4 · 训练：书里的设置，和书里的数字对照；和 ch06 的三种训练范围比较（E.4）
- [ ] 步骤 5 · 实验：rank、加在哪些层、初始化
- [ ] 步骤 6 · 合并、只存 adapter；回顾；沉淀

## 笔记

**步骤 1 · 准备**

- **数据和模型**：`prepare_sms_spam` + `SpamDataset`（最长 120 个 token），`DataLoader` 和书里一样（batch 8，`manual_seed(123)`）：130 / 19 / 38 个 batch。`load_pretrained_gpt2("gpt2", drop_rate=0.0)` 续写 15 个 token 和书里逐字相同；种子 123 换上 `Linear(768, 2)` 后，训练前的准确率 46.25% / 45.00% / 48.75%（各 10 个 batch），和书里相同。
- **全量微调的账（E.1 没有代码，这里算出来）**：124,441,346 个参数；训练一个参数要多存梯度（4 字节）和 AdamW 的 m、v（8 字节），全量多出 1,493 MB。LoRA（rank 16，加在全部 73 个线性层上）2,666,528 个可训练参数（2.14%），多出 32 MB；每个任务只存 10.7 MB（ch06 存一个完整模型 510 MB）。每层 `r · (d_in + d_out)`：768 × 768 的层 589,824 → 24,576；分类头 768 × 2 只有 1,536 个参数，LoRA 却有 12,320 个。
- **ΔW 真的低秩吗（书里没做）**：拿 ch06 训练过的模型（最后一块 + `final_norm` + 头，`models/ch06/review_classifier.pth`）和预训练权重相减。最后一块 6 个线性层的 `|ΔW| / |W|` 是 0.85% ~ 3.7%；扣掉 AdamW 权重衰减那部分（每步乘 `1 - 5e-5 × 0.1`，650 步共缩小 0.32%，和 `W` 成正比、满秩）后，占 90% 能量只要 1 ~ 5 个奇异方向（满秩 768），前 16 个方向占 98.0% ~ 100.0%；同样形状的随机矩阵要 392 ~ 585 个方向，前 16 个只占 4.5% ~ 7.7%。`ff.layers.2` 不扣衰减要 92 个方向，扣掉后只要 1 个（它的更新量小，衰减占比就显得大）。但低秩有一部分是任务决定的：只看最后一个位置、2 类、batch 8，最后一块的前馈层每一步的梯度秩不超过 8；生成任务的更新量会高秩得多，这个结果不能直接推广。

**步骤 2 · `LoRALayer`**

- **形状和参数**：A `(768, 16)`、B `(16, 768)`，24,576 个参数（原层 589,824）；输出 `(alpha / r) · x A B`。输入取 GPT-2 第 0 块 `W_query` 的真实输入（前向预钩子记下 `norm1` 的输出，`(8, 120, 768)`，每个 token 范数中位数 3.0）。
- **B = 0**：输出恰好全是 0（`torch.equal`），换上 LoRA 不改变模型。给输出随机梯度：A 的梯度全 0（`s · xᵀ g Bᵀ`），B 有梯度；AdamW（lr 8e-4、wd 0.1）走一步，A 逐位等于 `A × (1 - 8e-5)`（只有解耦的权重衰减），B 每个元素移动 8.00e-04（Adam 第一步 `±lr`）。A、B 都为 0 时两者梯度都是 0，永远学不动。
- **A 的初始化**：`_calculate_fan_in_and_fan_out` 对书里的 A `(768, 16)` 返回 `(16, 768)`，上界 0.2500、标准差 0.1445；`nn.Linear(768, 16)` 的权重 `(16, 768)` 返回 `(768, 16)`，上界 0.0361、标准差 0.0208。真实输入上 `x A` 的标准差 0.404 对 0.059，6.8 倍。Adam 让 B 每步移动约 lr，但对输出的影响正比于 `x A`，所以书里的初始化相当于 B 这条路学习率大约 7 倍。官方仓库的历史：最早是 `torch.randn(in_dim, rank) / √rank`，2024-05「update lora init」换成 `kaiming_uniform_`，上界仍是 `1/√r`，是有意按 r 定大小。
- **缩放和学习率**：官方 2025-09「Add LoRA scaling (#823)」把 `alpha · x A B` 改成 `(alpha / r) · x A B`，lr 5e-5 → 8e-4（16 倍）。合成任务（64 → 32，目标秩 4，rank 16，全量 batch，300 步）：第 1 步两者损失相同（3.6940），之后现在的设置快得多（第 299 步 0.1252 对 2.2685），A 的相对变化 1.234 对 0.138；只改缩放不改 lr（`s × lr` 小 16 倍）300 步只到 3.5164。Adam 的步长只看 lr：B 这条路 `s × lr` 相同，A 这条路的学习率大了 16 倍。印刷版的真实结果 100.00% / 96.64% / 97.33%（M1 CPU，12.1 分钟），现在 99.81% / 97.99% / 96.67%，但设备、版本都不同，不是对照实验。

**步骤 3 · 换上 LoRA**

- **替换（书里的顺序）**：`manual_seed(123)` 算一次训练前的准确率 → `requires_grad_(False)`（可训练 124,441,346 → 0）→ `replace_linear_with_lora(rank=16, alpha=16)` → 2,666,528，和书里一样。原来的 `Linear` 是同一个对象（`is` 为真），被原样包进 `LinearWithLoRA`。新建的 A、B 在 CPU 上，要再 `.to(device)`。替换后准确率 46.25% / 45.00% / 48.75%，和替换前逐个相同（B = 0）。
- **可训练参数分布**：注意力 1,179,648（4 × 24,576 × 12）、前馈网络 1,474,560（2 × 61,440 × 12）、分类头 12,320。分类头本身 1,538 个参数，随机初始化后被冻结（偏置永远是随机值）；`A B` 是 768 × 2、秩 ≤ 2，rank 16 能表示任何权重更新，等于绕了一圈让分类头的权重可训练。
- **新写法**：`named_modules()` 收集 73 个线性层的名字，`set_submodule` 逐个替换；同一个种子下和书里的递归写法参数名、每个 A 都逐位相同（都按注册顺序深度优先）。不能边遍历边替换。顺序反了（先替换再冻结）可训练参数为 0，不报错。
- **和 PEFT 0.22 对照**：`get_peft_model(…, LoraConfig(r=16, lora_alpha=16, target_modules=["W_query", "W_key", "W_value", "out_proj", "ff.layers.0", "ff.layers.2", "out_head"]))` 直接用在 `GPTModel` 上，没有警告；可训练 2,666,528，总参数 127,107,874。给书里写法的 B 填随机数，把 73 层的 A、B 转置后拷进 PEFT：4 条测试短信的 logits 最大差 0.0（和原模型差 3.58）。PEFT 的 A 初始化上界 0.0361。`target_modules="all-linear"` 在普通 `nn.Module` 上也会套上分类头（2,666,528）；`modules_to_save=["out_head"]` 时 2,655,746 = 2,666,528 − 12,320 + 1,538。导入 `peft` 时 `torch.distributed.elastic` 会打一条「macOS 不支持重定向」的日志，无关，可以关掉。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-12-03 | 准备：书里 E.4 的 LoRA 训练（rank 16、alpha 16、`AdamW(lr=8e-4, weight_decay=0.1)`、5 个 epoch、每 50 步评估），MPS | 第 0 ~ 200 步的 5 次评估损失和书里逐个相同；第 250 步起差 0.001 左右（0.040 vs 0.041），第 500 步起明显不同（0.157 / 0.066 vs 书里 0.117 / 0.222）。最终训练 / 验证 / 测试 99.52% / 97.99% / 97.00%（书里 99.81% / 97.99% / 96.67%）；190.8 秒（同时在跑别的程序，步骤 4 重测），峰值内存 1.70 GB |
| 2026-12-03 | 准备：书里 `LoRALayer` 的 `A`（形状 `(768, 16)`）用 `kaiming_uniform_(a=√5)` 初始化 | PyTorch 把第 1 维当 fan_in，所以 fan_in = 16，均匀分布的上界 0.25；`nn.Linear(768, 16)` 的权重（形状 `(16, 768)`，fan_in = 768）上界 1/√768 = 0.036，差约 7 倍。步骤 2、5 再看 |
| 2026-12-03 | 步骤 1：数据、续写、训练前的准确率 | 130 / 19 / 38 个 batch；续写逐字相同；46.25% / 45.00% / 48.75%，与书一致 |
| 2026-12-03 | 步骤 1：ch06 训练过的最后一块的 ΔW 的奇异值 | 扣掉权重衰减后，90% 能量要 2 / 5 / 4 / 2 / 3 / 1 个方向（`W_query`、`W_key`、`W_value`、`out_proj`、`ff.layers.0`、`ff.layers.2`）；随机矩阵 392 / 585 |
| 2026-12-03 | 步骤 2：B = 0 时的输出、梯度和 AdamW 第一步 | 输出全 0；A 梯度全 0、只被权重衰减缩小（逐位）；B 每个元素移动 8.00e-04；A、B 全 0 时梯度全 0 |
| 2026-12-03 | 步骤 2：书里的 A vs `nn.Linear(768, 16)` 式的 A，真实输入上的 `x A` | fan_in 16 vs 768；标准差 0.1445 vs 0.0208；`x A` 标准差 0.404 vs 0.059（6.8 倍） |
| 2026-12-03 | [freezing.md](freezing.md)：GPT-2 small、batch 8 × 120，四种训练范围为反向保存的激活值（`saved_tensors_hooks`，不算参数）和每步用时（MPS，10 步中位数） | 只训练头 2.9 MB / 0.146 s；最后一块 + 头 105.8 MB / 0.163 s；LoRA（所有线性层）1,135.7 MB / 0.390 s；全部 1,210.9 MB / 0.500 s。LoRA 省梯度和优化器状态，不省计算。另：冻结中间层后，前面的层照样有梯度；`eval()` 照算梯度；先换 LoRA 再冻结，可训练参数为 0 |
| 2026-12-03 | 步骤 2：合成任务上印刷版（`s = 16`、lr 5e-5）/ 现在（`s = 1`、lr 8e-4）/ 只改缩放（`s = 1`、lr 5e-5），300 步 | 第 1 步 3.6940 / 3.6940 / 3.6996；第 299 步 2.2685 / 0.1252 / 3.5164；A 的相对变化 0.138 / 1.234 / 0.156 |
| 2026-12-03 | 步骤 3：冻结 → 替换（书里的顺序和种子） | 可训练 124,441,346 → 0 → 2,666,528；替换后准确率 46.25% / 45.00% / 48.75% 不变 |
| 2026-12-03 | 步骤 3：递归 + `setattr` vs `named_modules` + `set_submodule`；先替换再冻结 | 参数名、每个 A 逐位相同；顺序反了可训练 0 |
| 2026-12-03 | 步骤 3：书里的写法 vs PEFT 0.22（拷入同样的 A、B，B 随机） | 可训练参数相同；logits 最大差 0.0；`all-linear` 2,666,528；`modules_to_save=["out_head"]` 2,655,746 |

## 疑问
