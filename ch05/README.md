# Ch05 · 在无标注数据上预训练（Pretraining on Unlabeled Data）

## 参考

- [ch05.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [gpt_train.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_train.py)
- [gpt_generate.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_generate.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch05.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch05.py)
- 本章全部材料（含 bonus）：[ch05](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05)
- 现代实现对照：加载权重后和 HF [`GPT2LMHeadModel.from_pretrained("openai-community/gpt2")`](https://huggingface.co/docs/transformers/model_doc/gpt2#transformers.GPT2LMHeadModel) 对比 logits（[权重仓库](https://huggingface.co/openai-community/gpt2)）；训练加速：[`torch.autocast("mps", dtype=torch.bfloat16)`](https://docs.pytorch.org/docs/stable/amp.html)、[`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。
- 原论文与文档：[GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)；采样：[Fan et al. 2018](https://arxiv.org/abs/1805.04833)（top-k）、[Holtzman et al. 2019](https://arxiv.org/abs/1904.09751)（temperature 与截断采样）、[Hinton et al. 2015](https://arxiv.org/abs/1503.02531)（softmax 里的 temperature）、[HF · 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)；困惑度（perplexity）：[HF · Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)、[Jurafsky & Martin · SLP3 第 3 章](https://web.stanford.edu/~jurafsky/slp3/3.pdf)；权重：[safetensors 文档](https://huggingface.co/docs/safetensors/index)、[huggingface_hub 文档](https://huggingface.co/docs/huggingface_hub/index)、[openai/gpt-2](https://github.com/openai/gpt-2)；保存与加载：[PyTorch · Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)、[Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html)。

## 本章内容

交叉熵与困惑度 → `train_model_simple` → temperature + top-k 解码 → 保存/加载权重 → 加载 OpenAI GPT-2 预训练权重。

GPT-2 权重：`llm_lab.download_gpt2(...)` 下载 safetensors 到 `models/`，不用书里依赖 TensorFlow 的 `gpt_download.py`。 权重映射参考 [weight-loading-hf-safetensors.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/02_alternative_weight_loading/weight-loading-hf-safetensors.ipynb)。

## 前置知识与学习材料

ch05 是全书第一次真正**训练**模型，会用到完整的训练循环。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | 语言模型的损失：对「下一个 token」的预测算交叉熵；困惑度（交叉熵取指数，5.1.2）；训练集与验证集、过拟合；解码策略：贪心、温度缩放、top-k 采样（5.3） |
| PyTorch | 训练循环（前向 → 损失 → `backward()` → `optimizer.step()`）；`AdamW`；`torch.softmax`、`argmax`、`multinomial`、`topk`；`torch.save` / `load_state_dict` 保存和恢复模型；matplotlib 画 loss 曲线 |
| 数学 | 对数与交叉熵；softmax；温度（logits 除以 T）对概率分布的影响 |

### 来自前面章节的什么

- **ch04**：`GPTModel`、`generate_text_simple`。
- **ch02 步骤 5**：`create_dataloader_v1`，训练用的 `(x, y)` 就是步骤 5 的输入和错开一位的目标；还有 tiktoken。

### 本仓库的注意事项

5.5 加载 OpenAI 预训练权重是本章最费劲的部分。官方 notebook 里用来逐层赋值的 `assign` 在这一部分出现了 22 处，也就是把外部权重的 key 对应到自己的 `GPTModel`。本仓库用 safetensors 加 `download_gpt2()`（见上面「本章内容」），不用官方依赖 TensorFlow 的 `gpt_download.py`，但**映射这一步仍然要自己做**。用 `download_gpt2()` 下到的 `model.safetensors` 实测，和书里的 `GPTModel` 有三处差异：

- **`(in, out)` 布局**：HF 的 GPT-2 用 `Conv1D`，`c_attn`、`c_proj`、`mlp.c_fc`、`mlp.c_proj` 的 `weight` 都是 `(in, out)`（如 `h.0.attn.c_attn.weight` 是 `(768, 2304)`），和 `nn.Linear` 的 `(out, in)` 相反，赋值前要转置。
- **Q / K / V 是融合的**：`c_attn.weight` 沿最后一维是 `[Wq | Wk | Wv]`，要先拆成三份（各 `(768, 768)`）再转置；`c_attn.bias`（`(2304,)`）也要拆成三段。
- **没有 `lm_head.weight`**：HF 的 GPT-2 把输出层和 `wte` 共享权重。书里的 `GPTModel` 有独立的 `out_head`，所以要把 `wte` 也赋给它。

文件里另有每层一个 `h.N.attn.bias`，是掩码缓冲区，不是参数，不用加载。数参数个数时过滤要匹配 `.attn.bias`（带点）：`c_attn.bias` 也以 `attn.bias` 结尾，是真参数，ch02 notebook 的 6.8 就在这里踩过坑。

### 补法

- [交叉熵、压缩与 KL 散度](../docs/cross-entropy-and-compression.md)（3Blue1Brown *But what is Cross-Entropy?* 归档）：从编码长度与信息压缩率理解交叉熵、困惑度与 KL 散度。
- PyTorch 文档 [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)：看清它接收什么形状的 logits 和 targets，这是本章最容易出形状错误的地方。
- [Appendix A](../appendix-A/README.md) 的 A.4（自动求导）、A.7（训练循环）、A.8（保存与加载模型）。
- Andrej Karpathy 的 [Zero to Hero](https://karpathy.ai/zero-to-hero.html)：看他怎么写训练循环、怎么采样生成。

## 进度

实验都在 [ch05.ipynb](ch05.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 评估生成模型：文本生成、交叉熵与困惑度（5.1.1–5.1.2）
- [x] 步骤 2 · 训练集和验证集的损失（5.1.3）
- [x] 步骤 3 · 训练循环 `train_model_simple`（5.2）
- [x] 步骤 4 · 解码策略：temperature 与 top-k（5.3）
- [x] 步骤 5 · 保存和加载模型（5.4）
- [x] 步骤 6 · 加载 OpenAI 的预训练权重，safetensors（5.5）
- [x] 沉淀：`src/llm_lab/ch05.py` + 对照测试 `tests/test_ch05.py`

**ch02、ch04、ch05 都已沉淀进 `llm_lab`。** 本章用到 ch04 的 `GPTModel`、`generate_text_simple` 和 ch02 的 `create_dataloader_v1`，notebook 里直接 `import`（之前它们还在各自的 notebook 里，那时用 `ast` 按名字原样提取过来，沉淀之后换成了 `import`，整个 notebook 重新执行过，行为不变）。本章自己写的训练循环、`generate`、权重转换等沉淀在 `llm_lab.ch05`，notebook 里保留的是它们的「学习版」。

## 笔记

**步骤 1 · 评估生成模型：生成、交叉熵与困惑度**

- 本章的配置和 ch04 基本一样，只有 `context_length` 缩短成 256（原版 1024），让笔记本也能训练；位置表因此少了 `(1024 - 256) × 768 = 589,824` 个参数，模型共 162,419,712。`drop_rate = 0.1` 在今天的 LLM 里不常用；`qkv_bias = False`，本章 5.5 加载预训练权重时要改回 `True`。
- 损失把「生成得好不好」变成一个数：`inputs` 过模型得 logits → softmax 得概率 → 取出每个位置上**目标 token**的概率（花式索引 `probas[i, [0, 1, 2], targets[i]]`）→ 取对数 → 平均 → 取负，就是**交叉熵**。用对数是因为概率连乘会下溢，取对数后变成连加；「最大化概率」等价于「最小化负对数概率」。
- `F.cross_entropy(logits, targets)` 一步完成，要求 logits 展平成 `(b·n, vocab)`、targets 展平成 `(b·n,)`，并且传**未经 softmax 的 logits**。
  - **坑 1**：传了 softmax 之后的概率**不报错**，损失约等于 `ln(V)`（这里 10.8250 对 10.8249），与模型几乎无关，训练时永远降不下来，是很难发现的 bug。
  - **坑 2**：手写 `-log(softmax(x))` 在 logits 极端时会下溢成 `inf`，`F.cross_entropy` 内部用 `log_softmax`（log-sum-exp 技巧）所以稳定。ch07 还会用到它的 `ignore_index=-100`。
- 困惑度 = `exp(损失)`，可以读成「有效词表大小」：在 `k` 个等可能的候选里犹豫，困惑度恰好是 `k`（实验验证了 `k = 1, 2, 100, 50257`）。
- sanity check：未训练模型的损失应约等于 `ln(V) = ln(50257) = 10.8249`，困惑度约 5 万。训练开始时第一步的损失不是这个量级，说明模型输出、目标对齐或损失函数有问题，别急着调学习率。
- 书里 5.1.2 有一处文字和输出不一致：文字写 `10.7722`，代码输出是 `10.7940`，以输出为准。

**步骤 2 · 训练集和验证集的损失**

- 训练集更新参数；验证集**不参与更新**，只用来检查模型在没见过的文本上表现如何，用来发现过拟合（步骤 3 看两条曲线怎么分开）。
- 切分：按**字符**，前 90% 训练、后 10% 验证，**先切文本再分别编码**（`split_idx = int(0.9 * len(text))` = 18431）。验证集是故事的结尾，不是随机抽的；只有 512 个 token，验证损失会有明显波动。
- DataLoader：`max_length = stride = context_length = 256`（窗口不重叠，每个 token 一个 epoch 里只当一次输入），`batch_size = 2`。训练集 `shuffle=True`、`drop_last=True`；验证集 `shuffle=False`、`drop_last=False`。训练 18 个窗口 / 9 个 batch，验证 2 个窗口 / 1 个 batch，每个 batch `(2, 256)`。
- token 账（5145 → 5120）：① 切点落在单词 `technique` 中间，整词编码是 `techn` + `ique`（2 个），切开后是 `techn` + `iq` 和 `ue`（3 个），两段分别编码共 4612 + 534 = 5146，多 1 个；② 窗口不重叠，训练 4612 → 4608（丢 4）、验证 534 → 512（丢 22），共丢 26。`5145 + 1 - 26 = 5120`。
- `calc_loss_batch`：把 `input_batch`、`target_batch` 搬到和模型相同的设备（否则设备不一致报错）、展平、`F.cross_entropy`。`calc_loss_loader`：前 `num_batches` 个 batch 的平均损失，训练中评估时用少量 batch 估计，比跑完整个集合快，但波动更大。
- 设备用 `llm_lab.get_device()`（这台机器是 MPS）。`model.to(device)` 对 `nn.Module` 是原地的；张量的 `.to(device)` 返回新张量，必须接收返回值。
- DataLoader 的打乱用全局随机数，要在**开始迭代之前**固定种子（书里在算损失前又 `manual_seed(123)` 了一次，和 ch02 步骤 5.8 的结论一致）。
- 训练前的损失约 10.99（训练 10.9876、验证 10.9811），比 `ln V = 10.8249` 高约 0.16，可以精确算出：随机 logits 的方差 `σ² = 1/3`（`out_head` 默认权重方差 `1/(3×768)`，输入是 `final_norm` 的输出、每维方差约 1，768 维相加），而交叉熵 `≈ ln V + σ²/2`，所以 `≈ ln V + 1/6 = 10.9916`。这细化了步骤 1.9 的 sanity check：第一步的损失应约 10.99，而不是正好 10.82。

**步骤 3 · 训练循环 `train_model_simple`**

- 训练循环的五件事：`optimizer.zero_grad()` → 前向算损失 → `loss.backward()` → `optimizer.step()` → 每隔 `eval_freq` 步评估；每个 epoch 结束续写一段。
- **梯度默认累加**：`backward()` 把梯度**加到** `.grad` 上而不是覆盖。不清零，每一步用的是之前所有步的梯度之和（演示：真实梯度 3，累加成 `3 → 6 → 9`），**不报错**，训练会越来越不稳定。
- `evaluate_model`：`model.eval()` + `torch.no_grad()`，在训练集和验证集各取 `eval_iter` 个 batch 算平均损失，**最后要切回 `model.train()`**，忘了的话之后的训练悄悄没有 dropout。
- AdamW：Adam + 解耦的权重衰减（每步把参数向 0 轻轻收缩，力度由 `weight_decay` 控制）；`lr = 4e-4`、`weight_decay = 0.1`。warmup、余弦衰减、梯度裁剪是附录 D 的内容，这里用最简版。
- 训练设置：10 个 epoch × 9 个 batch = 90 步，`eval_freq=5`、`eval_iter=5`，每个 epoch 结束续写 `Every effort moves you`（50 个 token）。**MPS 上约 40 秒**，每步约 0.3 秒（首步含预热约 1.2 秒）。
- 第一步之后损失就从 10.99 掉到 9.8：AdamW 的第一步，把几乎所有参数各推了约 `lr` 那么大的一步。
- 续写一步步变好：`,,,,`（最常见的符号）→ `and, the, of`（高频功能词）→ `I had been`、`Gisburn`、`his pictures`（人名、短语）→ 第 9 ~ 10 个 epoch 的 `"Yes--quite insensible to the irony. She wanted him vindicated--and by me!"`（整段通顺，但是**背的**）。
- **过拟合**：训练损失 `9.8 → 0.45`，验证损失在第 3 个 epoch 左右就基本不降，最低 `6.184`（step 50，第 6 个 epoch），之后回升到 `6.474`。验证集困惑度 `exp(6.2) ≈ 500`，训练集 `exp(0.45) ≈ 1.6`。
- **模型在背书**：1.6 亿个参数、训练集 4608 个 token（每个 token 摊 35,247 个参数）、10 个 epoch。让训练好的模型续写 50 个 token（208 个字符），**91%（190 个字符）是训练文本里连续出现的原文**，和验证文本的最长重合只有 14 个字符（`' back his head'`）。书里「模型把训练集背下来了」这个说法，用数字验证了。真正会写字的模型，要靠 5.5 加载预训练权重。
- 复现：前两次评估和书里几乎逐位相同（`9.817 / 9.924`、`8.067 / 8.333`，书是 `8.066 / 8.332`），之后逐渐分开；最终训练损失 `0.447`（书 `0.569`）、验证损失 `6.474`（书 `6.373`），形状一致，满足书里的判断标准（训练损失 < 1，验证损失 < 7）。最后一个 epoch 的续写和书里逐字相同。在 MPS 上用同一个种子重复运行，个别评估点会差 0.001（如 `1.851` / `1.852`），是 MPS 的微小非确定性。
- 画图时不要用书里的 `plt.savefig("loss-plot.pdf")`，会在当前目录留下一个 PDF；notebook 里去掉了。

**步骤 4 · 解码策略：temperature 与 top-k**

- 贪心解码（每次取最大的）是确定的：同一个提示跑两次结果完全相同；对「背书」的模型，就是每次背出同一段原文。注意：`train_model_simple` 结束时模型还在 `train()` 模式（`generate_and_print_sample` 最后切回了 `train()`），生成前要手动 `model.eval()`。
- 采样：`torch.multinomial(probas, num_samples=1)` 按概率抽；玩具词表（9 个词）抽 1000 次，次数与「概率 × 1000」基本吻合。
- **temperature**：`softmax(logits / T)`。`T < 1` 更尖（`T → 0` 等于贪心），`T > 1` 更平（`T → ∞` 趋近均匀）；和 ch03 里 `√d_k` 缩放注意力分数是同一个道理。「等效候选数」`exp(熵)` 和困惑度是同一个量：`T = 0.1 / 1 / 5` 时是 1.05 / 2.49 / 7.38（词表共 9 个）。
- **top-k**：保留最大的 `k` 个 logits，其余设成 `-inf` 再 softmax（`exp(-inf) = 0`，所以是 `-inf` 而不是 0）；砍掉长尾，可以和高温度搭配。先 top-k 再除温度，还是反过来，结果一样。`top_k = 1` 等价于贪心；并列的 logit 会都保留，候选数可能略多于 `k`。
- `generate`：`temperature = 0` 贪心，`> 0` 采样；加 `top_k`、`eos_id`；减去每行最大值再 softmax 是数值稳定的小技巧。**书里 `top_logits[:, -1]` 作阈值只适用于 batch = 1**：batch = 2 时 `(2, 10)` 对 `(2,)` 直接报错；batch 恰好等于词表大小时**不报错**，但变成按列比较，结果是错的。改成 `top_logits[:, -1:]`（保留维度）即可，每行用自己的阈值，才能批量生成。
- 用训练好的模型扫描 `(top_k, temperature)`，每个设置生成 32 段（同一个提示，一次批量）、每段 50 个新 token，**只统计续写部分**（不含提示词）。指标：复述度 = 续写与训练文本的最长公共子串占续写长度的比例；新词率 = 续写里在整篇小说中从没出现过的词的比例（粗略，测不出「真词用错」）；不同结果数 = 多样性。结论：
  - 低温救不了「背书」：`T = 0` 复述度 100%，`T = 0.5` 仍约 88%（32 段只有 8 种不同的结果）。
  - 高温不加 top-k 就是乱码：`T = 1.0` 复述度掉到约 18%，但新词率约 16%；`T = 3.0` 新词率约 91%，样例是 `Moramotohealthrehend ... Prague electromagnetic`。长尾是原因：`T = 1` 时 top-25 之外的 token 合计约 26%，`T = 3` 时约 99%。
  - top-k 压住乱码：`T = 3.0` 时，`k = 25` 新词率约 10%，`k = 5` 约 3%。代价：`k` 越小复述度越高（`T = 1.0`：不加 / `k = 25` / `k = 5` 分别约 18% / 33% / 46%）。折中的例子：`k = 25`、`T = 1.0`，复述度约 33%，新词率约 1%。
  - **解码策略只控制「怎么选」，不会让模型变好**，只是在「背」和「乱」之间挪动；要会写字，得靠 5.5 的预训练权重。
- 实验里踩过的坑：最初没把提示词排除在统计之外，贪心样本的「新词率」是 5.1%，原因是 `effort`、`moves` 在小说里没出现过，它们来自提示词。改成只统计续写部分后，贪心是 100% / 0%。
- 同一个提示、同一个种子，不同次训练得到的模型「背」的程度不一样：用另一种训练顺序（训练循环里不做评估，随机数的消耗不同），贪心复述度只有约 42%，而不是 100%。所以「背书」的程度本身依赖具体的训练过程，不要把某一次的数字当成通则。

**步骤 5 · 保存和加载模型**

- `state_dict`：参数 + buffer 的有序字典。本章的模型有 173 个 key（`tok_emb`、`pos_emb`，每个块 14 个，12 个块 168 个，`final_norm` 2 个，`out_head` 1 个；`qkv_bias=False` 所以没有 Q / K / V 的偏置）。因果掩码是 buffer、不是参数，但会进 `state_dict`：元素数比参数多 12 × 256 × 256 = 786,432。保存 `state_dict`，而不是 `torch.save(model, ...)` 整个模型对象（pickle 记的是类的位置，类改名或挪文件，加载就失败）。
- 保存：`torch.save(model.state_dict(), 路径)`，约 620 MB（1.62 亿个 float32 ≈ 619.6 MB，加上掩码和文件头）。加载：新建同结构的模型 → `load_state_dict(torch.load(路径, map_location=设备, weights_only=True))`；加载后 logits 与原模型逐位相同。
- **坑：`map_location` 指定了 MPS，加载之后新模型还在 CPU**：`load_state_dict` 是把值复制进新模型已有的参数，新模型在哪个设备，加载完还在哪个设备；新建的模型默认在 CPU，要用 MPS / GPU 得再 `.to(device)`，否则输入在 MPS、模型在 CPU，报设备不一致。`map_location` 只决定读文件时张量先放哪。
- `map_location`：文件里的张量记着保存时的设备；在没有那种设备的机器上读（如 CPU-only 机器读 GPU 上存的文件），不指定会报错，指定 `"cpu"` 总能读。不指定时张量在保存时的设备（`mps:0`）。
- `weights_only=True`：`torch.save` 底层是 pickle，**加载 pickle 可以执行任意代码**，所以不能随便加载不可信来源的 `.pth`。`weights_only=True` 只允许张量和少量普通数据，其他对象一律拒绝（实验：文件里放一个自定义类 `Payload` 的对象，报 `UnpicklingError`，不支持 `__main__.Payload`）。PyTorch 2.6 起它是默认行为，显式写出来是好习惯。
- `safetensors`：文件里只有张量（外加描述它们的文件头），不执行代码；大小（620.3 MB）和内容与 `torch.save` 一致（含 bool 的掩码）；可以只读其中一部分张量。要求张量在 CPU、连续、**互不共享内存**，所以做了 weight tying 的模型要先去掉重复的那份（如 `out_head.weight`）；这也是 HF 的 GPT-2 文件里没有 `lm_head.weight` 的原因。
- 优化器状态：AdamW 为每个参数存 `exp_avg`、`exp_avg_sq`（形状与参数相同）和 `step`（这里是 90），共 **2 × 参数量** = 324,839,424 个数；超参数（`lr`、`betas`、`eps`、`weight_decay` 等）也在 `param_groups` 里。所以「模型 + 优化器」的检查点 1859.7 MB，是只存模型（620.4 MB）的 3 倍。只推理只存模型就够，要继续训练才需要存优化器。
- **继续训练要恢复优化器**：从检查点再训练 1 个 epoch（9 步，相同的种子），不中断（A）与恢复模型 + 优化器（B）几乎逐位相同（最大差 6.0e-08）；只恢复模型、新建 AdamW（C）：第 1 步损失一样（0.526），第 2 步从 0.370 跳到 1.400，之后一直在 1.0 ~ 1.4，而 A、B 都在 0.4 ~ 0.5（最大差 1.03）。原因：新 AdamW 的动量都是 0，头几步每个参数各走约 `lr` 那么大的一步，和梯度大小无关（步骤 3 第一步损失从 10.99 掉到 9.8 就是这么来的），对已经训练到位的参数是一次不小的扰动。
- **坑：`optimizer.load_state_dict` 悄悄覆盖学习率**。书里新建 AdamW 时写 `lr=0.0005`，加载之后 `lr` 变回保存时的 `0.0004`，不报错，因为超参数也存在 `state_dict` 里。想用新学习率继续训练，要在加载**之后**改：`for g in optimizer.param_groups: g["lr"] = 新值`。
- 检查点写在临时目录（共约 2.5 GB），用完删除，不在仓库里留文件；实际使用时写到 `models/`（`.gitignore` 里已忽略 `models/*`、`*.pth`、`*.safetensors`）。

**步骤 6 · 加载 OpenAI 的预训练权重**

- 权重文件：`models/gpt2/model.safetensors`（ch02 的 6.8 已下载；没有的话 `llm_lab.download_gpt2("gpt2")` 下载，约 550 MB）。160 个张量 = 148 个参数 + 12 个因果掩码（`h.N.attn.bias`，`(1, 1, 1024, 1024)`，float32）。配置从形状读出：vocab 50257、context 1024、`emb_dim` 768、12 层。
- **三处差异**（HF 的 safetensors 和我们的 `GPTModel`）：① HF 用 `Conv1D`，权重存成 `(in, out)`，和 `nn.Linear` 的 `(out, in)` 相反，要**转置**；② Q / K / V 融合在 `c_attn`（`(768, 2304) = [Wq | Wk | Wv]`），要先沿最后一维拆成三份（偏置拆成三段）；③ 没有 `lm_head.weight`（和 `wte` 共享），要把 `wte` 也给 `out_head`。另外：`qkv_bias=True`（OpenAI 原版带偏置）、`context_length=1024`。
- 映射：`wte` → `tok_emb`、`out_head`；`wpe` → `pos_emb`；`h.N.ln_1 / ln_2` 的 `weight / bias` → `norm1 / norm2` 的 `scale / shift`；`c_attn` → `W_query / W_key / W_value`；`attn.c_proj` → `out_proj`；`mlp.c_fc` → `ff.layers.0`；`mlp.c_proj` → `ff.layers.2`；`ln_f` → `final_norm`。
- **做法**（和书里不同）：书里用 TensorFlow 读 OpenAI 原始 checkpoint，再逐层 `assign`（还会替换整个 `nn.Parameter` 对象）；这里先把 HF 的 `state_dict` **转换**成我们的 `state_dict`，再 `load_state_dict(converted, strict=False)`，不依赖 TensorFlow，也不替换参数对象。形状不对会直接报错（不受 `strict` 影响）；加载完要检查 `missing_keys` 只能是 12 个 `att.mask`、`unexpected_keys` 必须为空，并且转换出的 key 恰好覆盖模型的每一个参数。
- **验证**：把同一个文件加载进 HF 的 `GPT2LMHeadModel`（`hf_model.transformer.load_state_dict(hf_sd, strict=False)`，不用 `from_pretrained`，免得再下载一份），logits 最大差 1.4e-4（提示词和 `(2, 300)` 的随机 token 都是；GPT-2 的 logits 平均绝对值约 103，相对误差约 10⁻⁶），贪心 20 个 token 与 HF 完全相同。在 **CPU** 上用 `seed 123`、`top_k=50`、`T=1.5`，逐字复现了书里的 `Every effort moves you toward finding an ideal new way to practice something! What makes us want to be on top of that?`。采样要在 CPU 上才能复现，MPS 的随机数流不同（书里也这么要求）。
- **坑 1：注意力权重忘了转置，不报错。** `W_query / W_key / W_value / out_proj` 的权重都是方阵 `(768, 768)`，转置前后形状一样，形状检查什么也发现不了；实测与正确版本的 logits 差 146，生成 `Every effort moves you,,, the, the the the ...`。这是 ch03、ch04 里「形状对、结果错」的又一例，所以**必须**拿结果去验证。
- **坑 2：前馈网络忘了转置，会报错。** `c_fc.weight` 是 `(768, 3072)`，我们的是 `(3072, 768)`，报 `size mismatch`。
- **坑 3：`strict=False` 不会告诉你漏了参数**（那个参数保持随机初始化）。漏掉 `out_head.weight`，`missing_keys` 里除了 12 个掩码还有它，必须检查返回值。
- weight tying：`tied.out_head.weight = tied.tok_emb.weight` 之后 logits 与没绑定时逐位相同，参数量 124,439,808，与 HF 的 `GPT2LMHeadModel` 相同。没绑定的模型是 163,037,184（= 124,439,808 + 38,597,376）。
- **预训练 vs 从零训练**（同一份验证集：《The Verdict》的后 10%）：从零训练（步骤 3）训练集损失 0.334（困惑度 1.4）、验证集 6.486（困惑度 656.1）；预训练 GPT-2 small 训练集 3.755（42.7）、验证集 3.560（35.2），与书里练习的答案一致。预训练模型在训练集和验证集上差不多，说明没有过拟合；它没有专门在这篇小说上训练，学到的是更通用的语言规律。续写：从零训练的模型不管提示是什么，写出的都是小说里的人名和句子（`Gisburn`、`Miss Croft`、`arm-chairs`），和提示无关；预训练模型给出通顺且相关的续写（如 `In 1969, the first man to walk on the moon was Neil Armstrong.`），但贪心解码让它在第 2、3 个提示上出现了重复。
- 四个规模：`model_configs` 只改 `emb_dim`、`n_layers`、`n_heads`（`gpt2-medium`：1024 / 24 / 16，ch07 用它）。书的 bonus 里有一行注释说 `openai-community/gpt2-medium` 的 safetensors「seems to have issues via `generate`」，到 ch07 用 medium 时再验证。

**沉淀到 `src/llm_lab/ch05.py`**

- 后面的章节直接 `from llm_lab.ch05 import ...`（ch06、ch07 起要用）。收了：`text_to_token_ids` / `token_ids_to_text`、`calc_loss_batch` / `calc_loss_loader`、`train_model_simple` / `evaluate_model` / `generate_and_print_sample`、`plot_losses`、`generate`（temperature + top-k）、`convert_gpt2_state_dict` / `load_weights_into_gpt`，以及新增的 `gpt2_config`、`load_pretrained_gpt2`（`load_pretrained_gpt2("gpt2")` 一步得到加载好预训练权重的 `eval()` 模型）。notebook 里的玩具实验（玩具词表采样、梯度累加演示、保存 / 加载的对比等）没有收，保存和加载直接用 PyTorch 自带的。
- 9 个函数与 notebook 的逻辑逐字一致（去掉注释和文档字符串后比较 AST，完全相同）。**三处有意的不同**：① `load_weights_into_gpt` 用 `ValueError` 检查多出来的 key 和漏掉的参数，而不是 `assert`（`python -O` 会去掉 `assert`）；② `plot_losses` 不再调用 `plt.show()`，而是返回 `fig`，matplotlib 只在调用时才导入，这样脚本和测试里也能用；③ 新增 `gpt2_config`、`load_pretrained_gpt2`（名字和 `llm_lab.hub.GPT2_REPOS` 一致，测试里检查）。
- 对照测试 `tests/test_ch05.py`（27 个）：① **权重转换对照 HF 的 `GPT2LMHeadModel`**：用随机初始化的小 GPT-2，**不需要下载**真实权重，logits 一致（`atol=1e-4`）、贪心生成与 HF 的 `generate` 相同、转换出的 key 恰好覆盖模型的每个参数；这里有个关键细节：HF 默认把偏置和 LayerNorm 的 bias 设成 0、weight 设成 1，**必须把所有参数都随机化**，否则偏置、`scale` / `shift` 的映射错了也测不出来。再加上三个坑：注意力权重忘了转置**不报错**（但 logits 差很多）、前馈网络忘了转置报 `size mismatch`、`load_weights_into_gpt` 拒绝漏掉和多出来的 key、形状不对时报错；绑定 weight tying 后输出不变、参数量与 HF 一致。② 有 `models/gpt2/model.safetensors` 时（没有就跳过）再和真实的 GPT-2 对照：logits 差 < 1e-3、贪心 20 个 token、CPU 上 `seed 123`、`top_k=50`、`T=1.5` **逐字复现书里的句子**；测试不联网（用 `monkeypatch` 让 `download_gpt2` 直接返回本地文件）。③ 性质：`calc_loss_batch` 与手算的 `-log_softmax` 一致、随机初始化的损失 ≈ `ln V + 1/6` 且 logits 标准差 ≈ `1/√3`（步骤 2 的推导）、`calc_loss_loader` 的平均和 `num_batches`、空 DataLoader 返回 `nan`、`evaluate_model` 里没有随机性且评估完切回 `train()`；训练循环：`zero_grad` 和 `step` 各调用 90 次（用计数的 `AdamW` 子类）、训练损失下降、每个 epoch 结束续写一段、结束时在 `train()` 模式；`generate`：按 softmax 的概率抽样（2 万次，频率与概率相差 < 0.02）、温度调节尖锐程度、top-k 之外一次都抽不到、**batch > 1 时每一行用自己的阈值**、`temperature=0` 和 `top_k=1` 等于贪心、固定种子可复现、`eos_id` 要所有行都遇到才停、上下文裁剪。
- 用「变异」检验测试本身：故意把实现改错 13 种（把概率当成 logits 传给 `F.cross_entropy`、`calc_loss_loader` 除以 `len` 而不是 `num_batches`、`evaluate_model` 忘了 `eval()` / 忘了切回 `train()`、训练循环漏了 `zero_grad`、top-k 用书里的 `[:, -1]`、把除以温度写成乘以、top-k 用 `<=`、query 权重忘了转置、key 用了 value 的权重、`norm1` 的 `shift` 用了 `weight`、不检查漏掉的参数、`gpt2_config` 的 `qkv_bias` 改成 `False`），13 / 13 都被测试抓到。
- `gpt2-medium`、`large`、`xl` 用同一套映射和同一个 `load_pretrained_gpt2`，但**还没有逐个对照过**（只验证了 `gpt2`）。ch07 用 medium，用到时先和 HF 对比 logits。书的 bonus 里有一行注释说 `openai-community/gpt2-medium` 的 safetensors「seems to have issues via `generate`」，到时一并验证。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-12-01 | 步骤 1：`GPTModel(GPT_CONFIG_124M)`，`context_length=256`（`manual_seed(123)`，`eval()`） | 参数量 162,419,712 = 163,009,536 - 589,824；`Every effort moves you` 生成 10 个 token：`Every effort moves you rentingetic wasnم refres RexMeCHicular stren`，与官方一致 |
| 2026-12-01 | 步骤 1：手写的两个样本 `inputs` / `targets`，过模型 | logits `(2, 3, 50257)`；`targets[:, :-1] == inputs[:, 1:]`；预测的 token ID `[16657, 339, 42826, 49906, 29669, 41751]`，解码成 `Armed heNetflix`，与目标 `effort moves you` 不沾边，与官方一致 |
| 2026-12-01 | 步骤 1：六个目标 token 的概率、log、平均 | 概率 `7.4541e-05, 3.1061e-05, 1.1563e-05 / 1.0337e-05, 5.6776e-05, 4.7559e-06`（均匀分布是 `1.99e-05`）；log `-9.5042, -10.3796, -11.3677, -11.4798, -9.7764, -12.2561`，平均 `-10.7940`，取负 `10.7940`，与官方一致 |
| 2026-12-01 | 步骤 1：`F.cross_entropy` 与两个坑 | 展平后 logits `(6, 50257)`、targets `(6,)`，损失 `10.7940`，与手算一致；传 `probas` 得 `10.8250`（`ln(50257) = 10.8249`）；极端 logits `[1000, 0, -1000]`、目标最后一个：手写 `-log(softmax)` 得 `inf`，`F.cross_entropy` 得精确的 `2000` |
| 2026-12-01 | 步骤 1：困惑度，以及「在 `k` 个候选里犹豫」 | 困惑度 `48725.8203`，与官方一致；`k = 1 / 2 / 100 / 50257`：损失 `0 / 0.6931 / 4.6052 / 10.8249`，困惑度 `1 / 2 / 100 / 50257` |
| 2026-12-01 | 步骤 1：不同随机种子的未训练模型，同一批 6 个 token 的损失 | seed 123 / 0 / 1 / 2：`10.7940 / 10.7357 / 10.6318 / 11.3953`，都在 `ln(V) = 10.8249` 附近（只有 6 个 token，波动较大） |
| 2026-12-01 | 步骤 2：读 `the-verdict.txt`，按 90% / 10% 切 | 20479 字符、5145 个 token，与官方一致；切点 18431，训练文本 18431 字符、验证文本 2048 字符；切点附近 `my 'technique' collapsed`，落在 `technique` 中间 |
| 2026-12-01 | 步骤 2：两个 DataLoader（`batch_size=2`，窗口 = `stride` = 256） | 训练 18 个窗口 → 9 个 batch，验证 2 个窗口 → 1 个 batch，每个 batch `(2, 256)`；训练 4608 个 token、验证 512 个，合计 5120，与官方一致 |
| 2026-12-01 | 步骤 2：token 账 | 两段分别编码 4612 + 534 = 5146，比全文多 1 个（`techn` + `ique` 变成 `techn` + `iq` 和 `ue`）；窗口取整训练丢 4、验证丢 22，共丢 26；5145 + 1 - 26 = 5120 |
| 2026-12-01 | 步骤 2：训练前的损失（`manual_seed(123)`，MPS） | 训练 `10.987583054436577`、验证 `10.98110580444336`，与官方（也是 MPS）逐位相同；CPU 上 `10.987583372…` / `10.981106758…`，差 1e-7 量级 |
| 2026-12-01 | 步骤 2：为什么初始损失是 10.99 而不是 10.82 | logits 标准差实测 0.5772、理论 `1/√3 = 0.5774`；`ln V + σ²/2 = 10.9915`（实测 σ）/ `ln V + 1/6 = 10.9916`（理论），实测训练损失 10.9876 |
| 2026-12-01 | 步骤 2：`num_batches = 1 / 3 / 9` 估计训练损失（每次先 `manual_seed(123)`） | `11.0140 / 11.0070 / 10.9876`；全部 9 个 batch 是 `10.9876`，用的 batch 越少，估计越粗糙 |
| 2026-12-01 | 步骤 3：梯度累加（`w = 2`，`loss = 3·w`，连续三次 `backward()` 不清零） | `w.grad` = 3.0 → 6.0 → 9.0；`.zero_()` 之后 0.0 |
| 2026-12-01 | 步骤 3：训练速度（MPS，162,419,712 参数，`batch_size=2`、256 token，另行实测） | 每个训练步约 0.3 秒（首步 1.16 秒，含预热）；一次评估（5 个训练 batch + 1 个验证 batch）约 0.4 秒 |
| 2026-12-01 | 步骤 3：完整训练，10 个 epoch × 9 步 = 90 步，AdamW（`lr=4e-4`、`weight_decay=0.1`），`manual_seed(123)` | 用时约 40 秒（MPS）。18 次评估，训练损失 `9.817 / 8.067 / 6.620 / 6.040 / 5.796 / 5.141 / 4.924 / 4.374 / 3.615 / 3.232 / 2.660 / 2.548 / 1.852 / 1.424 / 1.144 / 0.863 / 0.634 / 0.447`；验证损失 `9.924 / 8.333 / 7.045 / 6.597 / 6.950 / 6.404 / 6.393 / 6.264 / 6.203 / 6.213 / 6.184 / 6.254 / 6.210 / 6.245 / 6.270 / 6.353 / 6.372 / 6.474`；第 1 次评估与官方一致（`9.817 / 9.924`） |
| 2026-12-01 | 步骤 3：每个 epoch 结束的续写（`Every effort moves you` + 50 个 token） | 第 1 个 epoch `,,,,,,,,,,,,.`；第 3 个 `, and to the of the of the …`；第 4 ~ 6 个出现 `I had been`、`Gisburn`、`his pictures`；第 9、10 个：`?" "Yes--quite insensible to the irony. She wanted him vindicated--and by me!" He laughed again, and threw back his head to look up at the sketch of the donkey. "There were days when I`，与官方逐字相同 |
| 2026-12-01 | 步骤 3：验证损失的最低点和之后 | 最低 `6.184`，在 step 50（第 6 个 epoch）；之后训练损失降到 `0.447`、验证损失回升到 `6.474`，过拟合 |
| 2026-12-01 | 步骤 3：训练好的模型续写 50 个 token，与训练文本、验证文本的最长公共子串 | 生成文本 208 个字符；与训练文本：190 个字符（91%），几乎整段原文；与验证文本：14 个字符（7%，`' back his head'`）；参数 162,419,712，训练集 4608 个 token（每个摊 35,247 个参数），10 个 epoch 共看 46,080 个 token |
| 2026-12-01 | 步骤 4：玩具词表（9 个词）的 logits `[4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]`，抽 1000 次（`manual_seed(123)`，CPU） | 概率 `forward 0.5721`、`toward 0.3576`、`closer 0.0609`；实际次数 `73 x closer / 582 x forward / 2 x inches / 343 x toward`，与官方一致 |
| 2026-12-01 | 步骤 4：temperature `T = 1 / 0.1 / 5` | `forward` 的概率 `0.5721 / 0.9910 / 0.2421`；等效候选数 `2.49 / 1.05 / 7.38`；`T = 0.1` 抽 1000 次：`985 x forward、15 x toward`；`T = 5`：`pizza` 32 次（3.2%），与官方一致 |
| 2026-12-01 | 步骤 4：top-3（最大的 3 个是 `forward 6.75`、`toward 6.28`、`closer 4.51`） | top-3 之后的概率 `[0.0615, 0, 0, 0.5775, 0, 0, 0, 0.3610, 0]`，与官方一致；叠加 `T = 5`：`pizza` 0 次（不加 top-k 时 32 次），`closer 258 / forward 385 / toward 357` |
| 2026-12-01 | 步骤 4：`top_logits[:, -1]` 在 batch > 1 时的后果 | batch = 2：`(2, 10)` 对 `(2,)` 报 `The size of tensor a (10) must match the size of tensor b (2)`；batch = 词表大小 = 3：不报错，但与按行比较的结果不同（`torch.equal` 为 False） |
| 2026-12-01 | 步骤 4：`generate` 的等价性 | `temperature=0` 与 `generate_text_simple` 相同；`top_k=1`（`T = 1`）与贪心相同；`T=1.4, top_k=25` 续写 15 个 token：`Every effort moves you like him, and in the Mrs. Gisburn--as such--`（与书里的不同，模型不同）；`batch=4` 生成形状 `(4, 14)` |
| 2026-12-01 | 步骤 4：提示 `Every effort moves you` 后第一个 token 的分布（训练好的模型） | `T = 1`：`'?"'` 47.3%、`' know'` 12.7%、`' in'` 2.8%；最大的 25 个合计 73.8%，长尾 26.2%；`T = 3`：最大的 25 个合计 0.9%，长尾 99.1% |
| 2026-12-01 | 步骤 4：扫描 `(top_k, T)`，每个设置 32 段 × 50 个新 token，复述度 / 新词率 / 不同结果数 | `None`：`T = 0 / 0.5 / 1.0 / 1.5 / 3.0` → `100% / 0% / 1`，`88.1% / 0% / 8`，`18.5% / 15.8% / 32`，`4.1% / 69.1% / 32`，`2.9% / 90.9% / 32`；`k = 25`：`T = 1.0 / 1.5 / 3.0` → `33.0% / 1.3%`，`16.3% / 4.8%`，`8.2% / 10.3%`；`k = 5`：`T = 1.0 / 1.5 / 3.0` → `46.2% / 0.7%`，`23.6% / 2.1%`，`14.6% / 3.4%`（`T = 0` 对所有 `k` 都是 `100% / 0% / 1`；`T = 0.5` 时 `k = 25` 与不加 top-k 相同，`k = 5` 为 `86.5% / 0% / 8`） |
| 2026-12-01 | 步骤 5：`state_dict` 的内容 | 173 个 key；参数 162,419,712，`state_dict` 共 163,206,144 个元素，多出 786,432 = 12 × 256 × 256（因果掩码 buffer） |
| 2026-12-01 | 步骤 5：`torch.save(model.state_dict())` 再加载进新模型（MPS） | `model.pth` 620.4 MB（162,419,712 个 float32 ≈ 619.6 MB）；`map_location` 指定 `mps`，加载后新模型的设备仍是 `cpu`，`.to(device)` 之后 logits 与原模型逐位相同（`torch.equal` 为 True） |
| 2026-12-01 | 步骤 5：`map_location`、`weights_only=True` | `map_location='cpu'` 张量在 `cpu`，不指定在 `mps:0`；文件里放自定义类 `Payload` 的对象，`weights_only=True` 报 `UnpicklingError`，不支持 `__main__.Payload` |
| 2026-12-01 | 步骤 5：`safetensors` 保存和读回 | `model.safetensors` 620.3 MB，读回的每个张量与原来逐位相同 |
| 2026-12-01 | 步骤 5：AdamW 的 `state_dict` | key 为 `state`、`param_groups`；超参数 `lr 0.0004、betas (0.9, 0.999)、eps 1e-08、weight_decay 0.1`；第 0 个参数（`tok_emb.weight`）的状态：`step 90.0`、`exp_avg (50257, 768)`、`exp_avg_sq (50257, 768)`；共 324,839,424 个数 = 2 × 162,419,712；`model_and_optimizer.pth` 1859.7 MB |
| 2026-12-01 | 步骤 5：再训练 1 个 epoch（9 步，`manual_seed(999)`）：A 不中断 / B 恢复模型 + 优化器 / C 只恢复模型 | A、B 都是 `0.526 0.370 0.450 0.458 0.495 0.411 0.442 0.423 0.501`，最大差 6.0e-08；C 是 `0.526 1.400 1.434 1.325 1.325 1.004 1.246 1.179 1.421`，与 A 的最大差 1.03 |
| 2026-12-01 | 步骤 5：`optimizer.load_state_dict` 对学习率的影响 | 新建 AdamW 时 `lr = 0.0005`，加载优化器状态之后 `lr = 0.0004` |
| 2026-12-01 | 步骤 6：读 `models/gpt2/model.safetensors` | 160 个张量 = 148 个参数 + 12 个掩码；`wte (50257, 768)`、`wpe (1024, 768)`、`h.0.attn.c_attn.weight (768, 2304)`、`c_attn.bias (2304,)`、`c_proj.weight (768, 768)`、`mlp.c_fc.weight (768, 3072)`、`mlp.c_proj.weight (3072, 768)`、`h.0.attn.bias (1, 1, 1024, 1024)`；float32；读出 vocab 50257、context 1024、`emb_dim` 768、12 层 |
| 2026-12-01 | 步骤 6：`GPTModel`（`qkv_bias=True`、`context_length=1024`，不绑定） | 参数量 163,037,184 = 124,439,808 + 38,597,376 |
| 2026-12-01 | 步骤 6：转换 + `load_state_dict(strict=False)` | `missing_keys` 12 个，全是 `att.mask`；`unexpected_keys` 空；转换出的 key 与模型的参数名集合完全相同 |
| 2026-12-01 | 步骤 6：与 HF `GPT2LMHeadModel`（同一个文件）对比 | HF 加载 missing 0、unexpected 12（`attn.bias`）；logits 最大差 1.4e-4（提示词 `(1, 4)`）、1.4e-4（随机 token `(2, 300)`），平均绝对 logit 约 103；`allclose(atol=1e-3)` 为 True；贪心 20 个 token 与 HF 完全相同：`Every effort moves you forward.\n\nThe first step is to understand the importance of your work.\n\nThe second` |
| 2026-12-01 | 步骤 6：CPU，`seed 123`，`top_k=50`，`T=1.5`，25 个 token | `Every effort moves you toward finding an ideal new way to practice something!\n\nWhat makes us want to be on top of that?`，与书里一致（MPS 上同样设置得到不同的文字） |
| 2026-12-01 | 步骤 6：注意力的权重忘了转置 | 不报错；与正确版本的 logits 最大差 146；贪心生成 `Every effort moves you,,, the, the the the the the the the` |
| 2026-12-01 | 步骤 6：`c_fc.weight` 忘了转置；漏了 `out_head.weight` | 前者 `size mismatch ... copying a param with shape torch.Size([768, 3072])`；后者不报错，`missing_keys` 里除了 12 个掩码还有 `out_head.weight` |
| 2026-12-01 | 步骤 6：weight tying | `out_head.weight = tok_emb.weight` 之后参数量 124,439,808，与 HF 相同；logits 与没绑定时逐位相同 |
| 2026-12-01 | 步骤 6：同一份验证集上，从零训练 vs 预训练 GPT-2 small（全部 batch 的平均损失，`eval()`） | 从零训练：训练集 0.334（困惑度 1.4）、验证集 6.486（656.1）；预训练：训练集 3.755（42.7）、验证集 3.560（35.2） |
| 2026-12-01 | 步骤 6：贪心续写 20 个 token，三个提示 | 从零训练：`Every effort moves you?" "Yes--quite insensible to the irony. ...`、`The meaning of life is the inevitable garlanded frame. The mere outline of the frame called up all Gisburn's`、`In 1969, the first man to walk on the moon of the deep arm-chairs forward. I could have given Miss Croft ...`；预训练：`... moves you forward. The first step is to understand the importance of your work.`、`The meaning of life is not the same as the meaning of death. The meaning of life is not the same as`、`In 1969, the first man to walk on the moon was Neil Armstrong. The first man to walk on the moon was Neil Armstrong. The first` |
| 2026-12-01 | 沉淀：`llm_lab.ch02`、`ch04`、`ch05` + `tests/test_ch02.py`、`test_ch04.py`、`test_ch05.py`；变异检验；ch05 notebook 换成 `import` 后整本重跑 | 全部测试 105 个通过（ch02 15、ch03 26、ch04 32、ch05 27、环境 5），约 6 秒；沉淀的 21 个类和函数里，17 个与 notebook 逻辑逐字一致，2 个是有意的改动（`plot_losses`、`load_weights_into_gpt`），2 个是新增（`gpt2_config`、`load_pretrained_gpt2`）；变异 28 种（ch02 5、ch04 10、ch05 13）全部被测试抓到；`ruff check` 和 `ruff format --check` 通过 |

## 疑问
