# Ch04 · 从零实现 GPT 模型（Implementing a GPT Model from Scratch）

## 参考

- [ch04.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb)
- [gpt.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/gpt.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch04.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch04.py)
- 本章全部材料（含 bonus）：[ch04](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04)
- 现代实现对照：[`nn.LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)（书里的 LayerNorm 与它等价）、[`nn.GELU(approximate="tanh")`](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html)；HF [`transformers.GPT2Model`](https://huggingface.co/docs/transformers/model_doc/gpt2#transformers.GPT2Model)。
- 原论文与文档：[Ba et al. 2016](https://arxiv.org/abs/1607.06450)（层归一化，LayerNorm）；[Hendrycks & Gimpel 2016](https://arxiv.org/abs/1606.08415)（GELU）；[He et al. 2015](https://arxiv.org/abs/1512.03385)（残差连接，residual connection）；[Xiong et al. 2020](https://arxiv.org/abs/2002.04745)（Pre-LN）；[Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)（Transformer 块）；[GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)；[Press & Wolf 2016](https://arxiv.org/abs/1608.05859)（输出层与词嵌入共享权重，weight tying）；教程：[D2L 11.1 Transformer 块](https://zh.d2l.ai/chapter_transformers/transformer-block.html)、[11.2 GPT](https://zh.d2l.ai/chapter_transformers/gpt.html)。

## 本章内容

LayerNorm、GELU、FeedForward、残差连接 → `TransformerBlock` → `GPTModel`（124M 配置，163,009,536 参数）+ `generate_text_simple`。

## 前置知识与学习材料

ch04 是第一次把前面的零件**组装成完整的模型**，代码量大，但每个零件本身不难。

### 需要先会什么

| 类别 | 内容 |
| --- | --- |
| 概念 | Transformer 块的结构（层归一化 → 注意力 → 残差连接 → 层归一化 → 前馈网络 → 残差连接，对应 4.2–4.5）；GPT 的整体结构；自回归生成（每次预测下一个 token，追加到输入末尾，对应 4.7） |
| PyTorch | 把多个模块组合成更大的 `nn.Module`（官方 notebook 里用到 `nn.Sequential`、`nn.ModuleList`）；`nn.Embedding`；`torch.no_grad()` 与 `model.eval()`；`.numel()` 统计参数量；`.backward()` 与 `.grad`（4.4 用梯度对比演示残差连接） |
| 数学 | 均值与方差（层归一化）；GELU 激活函数（平滑的非线性，和 ReLU 对比）；残差连接为什么能缓解梯度消失 |

### 来自前面章节的什么

- **ch03**：`MultiHeadAttention`，官方 notebook 直接 `import`。ch03 没做完，这一章写不动。本仓库已沉淀为 `llm_lab.ch03`，直接 `from llm_lab.ch03 import MultiHeadAttention`。
- **ch02 步骤 6**：token embedding 加位置 embedding，`GPTModel` 一上来就是它们；以及用 tiktoken 编码一批文本。

### 本仓库的注意事项

- **模块属性名尽量和书里一致**：想直接加载 HF 上 [`rasbt/gpt2-from-scratch-pytorch`](https://huggingface.co/rasbt/gpt2-from-scratch-pytorch) 的 safetensors（ch05、ch07 都可以用）时，key 是按书里的 `GPTModel` 命名的：`tok_emb`、`pos_emb`、`trf_blocks.N.{att, ff.layers.0, ff.layers.2, norm1, norm2}`、`final_norm`（`scale` / `shift`）、`out_head`。`att` 下是 `W_query` / `W_key` / `W_value` / `out_proj` / `mask`，`llm_lab.ch03` 里的命名已经对上了（文件里的 `mask` 是 float32，我们的是 bool，`load_state_dict` 会自动转换，已验证）。

### 补法

- Jay Alammar 的 [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)：图解 GPT-2 的结构和生成过程，读完再看 4.5–4.7 会顺很多。
- [Transformer 几何直觉与残差流](../docs/transformer-geometry-and-residual-stream.md)（3Blue1Brown 第 5–7 集归档）：补充了「残差流（Residual Stream）」心智模型、FFN 作为键值记忆与 AND 门、以及高维空间中的叠加假设（Superposition）。
- [Appendix A](../appendix-A/README.md) 的 A.4（自动求导，理解 4.4 的梯度对比）和 A.5（`nn.Module`）。

## 进度

实验都在 [ch04.ipynb](ch04.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 整体架构与配置：`GPT_CONFIG_124M`、占位的 `DummyGPTModel`、形状（4.1）
- [x] 步骤 2 · 层归一化 `LayerNorm`（4.2）
- [x] 步骤 3 · GELU 与前馈网络 `FeedForward`（4.3）
- [x] 步骤 4 · 残差连接（4.4）
- [x] 步骤 5 · `TransformerBlock`（4.5）
- [x] 步骤 6 · `GPTModel`、参数量、`generate_text_simple`（4.6–4.7）
- [x] 沉淀：`src/llm_lab/ch04.py` + 对照测试 `tests/test_ch04.py`

## 笔记

**步骤 1 · 整体架构与配置**

- 数据流：token ID `(b, n)` → `tok_emb` + `pos_emb`（位置表 `(n, d)` 沿 batch 广播）→ dropout → `trf_blocks` × `n_layers` → `final_norm` → `out_head` → logits `(b, n, vocab)`。
- 只有进出口的形状变，中间的 dropout、Transformer 块、归一化都保持 `(b, n, d)`，所以能堆叠任意多层，层数只是配置项 `n_layers`。
- 配置项：`emb_dim` 是宽度，`n_layers` 是深度，`n_heads` 把宽度切成头（`head_dim = 768 / 12 = 64`；头数怎么选、现代模型的 Q 总维度可以不等于宽度，见 [ch03 步骤 6 补充](../ch03/README.md)）；`context_length` 是位置表的行数，`vocab_size` 决定 embedding 表和输出层的大小。`qkv_bias=False` 适合从头训练，但 OpenAI 原版 GPT-2 的 Q / K / V 带偏置，ch05 加载预训练权重时要改成 `True`。
- logits 是每个位置对词表里每个 token 的打分，还没经过 softmax；`logits[b, j]` 是读到前 `j+1` 个 token 之后对下一个 token 的打分。训练用所有位置，生成只用最后一个位置。
- 占位模块（`DummyTransformerBlock`、`DummyLayerNorm`）什么都不做，用来先验证数据流和形状，再逐个换成真零件。
- 未训练的模型对 5 万个 token 没有明确偏好（最大概率约 3×10⁻⁴），所以 ch04 的生成结果是乱码，要等 ch05。
- `out_head` 的权重形状 `(50257, 768)` 和 `tok_emb` 一样：一个把 ID 变成向量，一个把向量变回 5 万个分数。GPT-2 原版让两者共用同一份权重（weight tying），这是步骤 6 里「163M 和 124M 差在哪」的答案。
- 模型刚创建时是 train 模式，dropout 生效；官方的数字能对上，是因为种子和创建模块的顺序都相同。

**步骤 2 · 层归一化 LayerNorm**

- LayerNorm：对**每个 token 自己的** `emb_dim` 个数减均值、除以标准差，再 `scale * norm + shift`。`dim=-1`、`keepdim=True`；不跨 token、不跨 batch。
- 忘了 `keepdim=True`：`(2, 6)` 的情形会报错，但方阵（或碰巧形状对得上）时**不报错、结果是错的**（变成每一列减一个数），和 ch03 的 `dim`、`keepdim` 是同一类坑。
- 方差用**有偏**的（除以 `n`，`unbiased=False`），和 `nn.LayerNorm`、GPT-2 一致。`var()` 默认是无偏的（除以 `n-1`），两者差固定的 `n/(n-1)`：`n=6` 时 1.2 倍，`n=768` 时只有 1.0013。所以书里 4.2 的手算（无偏）和 `LayerNorm` 类的输出不会逐位相等。
- `eps = 1e-5` 加在根号里面：常数向量的方差是 0，没有 `eps` 得到 `nan`；加了之后输出的方差略小于 1（0.9995 / 0.9997）。
- `scale`、`shift`：各 `emb_dim` 个，初始 1 和 0（刚开始等于纯归一化），可训练；一个 LayerNorm 有 `2 × 768 = 1,536` 个参数。属性名和 rasbt 的 checkpoint 一致（`norm1.scale`、`final_norm.shift`）。
- 与 `nn.LayerNorm` 等价（参数名 `weight` / `bias` 对 `scale` / `shift`）。LayerNorm 不依赖 batch 里的其他样本，训练和推理行为一致，BatchNorm 则相反，所以 LLM 用前者。RMSNorm（Llama 等）不减均值、没有 shift，了解即可。
- 为什么需要：激活值的尺度会随层数漂移。12 层 `Linear` + ReLU 在默认初始化下，标准差从 0.34 缩到 1.9e-5；每层后面加 LayerNorm 则始终是 1（说明性实验，没有训练，换初始化也可能越来越大）。

**步骤 3 · GELU 与前馈网络**

- GELU = `x · Φ(x)`，`Φ` 是标准正态的累积分布函数，可以看成「软开关」的 ReLU：大正数原样通过，大负数几乎挡掉。常用 tanh 近似 `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`，**GPT-2 训练时用的就是它**，所以要用 `nn.GELU(approximate="tanh")` 或手写版；`nn.GELU()` 的默认值是精确版（`erf`），与 tanh 版最多差 `5×10⁻⁴`。
- 和 ReLU 的区别：ReLU 在 `x < 0` 时梯度恒为 0；GELU 负数处也有梯度，只在最小值处（`x ≈ -0.75`，值 `-0.17`）恰好为 0。GELU **不是单调的**（先降后升），正半边的梯度会略超过 1（最大约 1.13，在 `x ≈ 1.4`）。
- `FeedForward`：`Linear(d → 4d)` → GELU → `Linear(4d → d)`，输出形状和输入一样（`(b, n, d)`），这是残差连接和堆叠的前提。放大 4 倍是 GPT 的惯例，不是定律。属性 `layers` 和下标 `0`、`2`（GELU 在 `1`，没有参数）对应 rasbt checkpoint 里的 `ff.layers.0`、`ff.layers.2`。
- 没有激活函数，两层线性 `W₂(W₁x + b₁) + b₂` 可以合并成一层 `(W₂W₁)x + (W₂b₁ + b₂)`，再深也只是线性；这就是激活函数不能省的原因。
- 前馈网络**逐 token 独立**：改一个 token，只有它自己的输出变，其他位置不动；因果注意力则会连带影响能看到它的位置。所以一个块里分工是：注意力在 token 之间交换信息，前馈网络对每个 token 的向量做非线性加工。
- 参数量：前馈网络 4,722,432，是注意力（ch03，`qkv_bias=False`，2,360,064）的 2.001 倍，占一个块的 66.65%。一个块（前馈 + 注意力 + 2 个 LayerNorm）= 7,085,568，12 层 = 85,026,816；步骤 5 组装后用 `TransformerBlock` 的参数量验证。
- SwiGLU（Llama 等）：多一个门控分支，3 个矩阵，隐藏维度通常取约 `8/3 · d`；GPT-2 用普通的 GELU 前馈，了解即可。

**步骤 4 · 残差连接**

- 残差连接（shortcut / skip）：`y = x + F(x)`。反向传播时 `∂y/∂x = 1 + ∂F/∂x`，多了一条「直通」的路，梯度原样传回去；没有捷径时要连续乘上很多个 `F'`（通常小于 1），指数级变小，就是梯度消失。
- **为什么叫「残差」**：设这一层理想的映射是 `H(x)`，有了捷径，分支 `F` 只需要学 `H(x) − x`，也就是相对「原样输出」还差多少，这个差就是残差（residual，出自 ResNet，He et al. 2015）。所以有捷径时每层只学「增量」：分支最后一层置零，整个网络就是恒等函数（输出 == 输入）。和统计里「残差 = 真实值 − 预测值」的误差不是一回事，跟损失函数无关。
- **它是模型结构，不是训练步骤**：训练循环是「前向 → 算损失 → 反向 → 更新参数」（ch05），残差只是前向计算里的一次加法，训练和推理都一样走，推理时也不能去掉（模型是带着它训练出来的）。在 GPT 里，每个 Transformer 块有两处（注意力一处、前馈一处，见步骤 5），GPT-2 small 的 12 个块一共 24 次；从嵌入到 `final_norm` 的这条主线叫残差流（residual stream），每个子层经 LayerNorm 从上面读、用 `+` 写回（这个视角见 [Transformer 几何直觉与残差流](../docs/transformer-geometry-and-residual-stream.md)）。它的好处主要在训练时兑现：反向传播有直通路，刚初始化时每个块又接近恒等，深层网络才训得动。
- 书里的实验：5 层 `Linear + GELU`（宽度 3，最后一层 3 → 1），没有捷径时第 0 层梯度 `2.0e-4`，是最后一层（`5.0e-3`）的约 1/25；有捷径时各层都在 `0.2 ~ 1.3`。最后一层形状变了，没法加捷径，所以代码里要判断 `x.shape == layer_output.shape`。
- 形状不同时**不一定报错**：`(1, 3) + (1, 1)` 会悄悄广播，和 ch03、步骤 2 的 `dim`、`keepdim` 同一类「不报错但结果错」的坑。GPT 靠设计满足「形状相同」：注意力 `d_out = emb_dim`，前馈网络最后压回 `emb_dim`。
- **只有捷径不够**（补充实验，宽度 16、默认初始化、没有训练）：80 层时，没有捷径的第 0 层梯度下溢成 0；只有捷径时激活逐层变大（标准差 `2.6×10⁶`），梯度爆炸到 `9.7×10¹⁰`；捷径加分支里的 LayerNorm（`x + F(LayerNorm(x))`，Pre-LN）则稳定在 `10⁻²` 量级，激活只缓慢增长到 3。结论：**捷径管梯度不消失，LayerNorm 管尺度不失控**，这就是步骤 5 里 Transformer 块的结构。
- **初始化时缩小残差分支（书里没做）**：每次残差加法都往主线上叠一份方差，N 次叠下来，激活会随深度变大。GPT-2 论文的办法是初始化时把残差分支上的权重缩小 `1/√N`（N 是残差层数，每块 2 个，GPT-2 small 是 24），这样不管多深，叠加的总量都差不多。HF 的 `GPT2PreTrainedModel` 就这么做：注意力和 MLP 的 `c_proj` 用标准差 `0.02 / √(2 × n_layer)` 初始化。实测（GPT-2 small 随机初始化，seed 123）：书里的默认初始化下，残差流的标准差从嵌入后的 1.413 涨到第 12 块之后的 1.594；把注意力的 `out_proj` 和前馈的第二层乘上 `1/√24`，只涨到 1.423。12 层、嵌入初始化是 `N(0, 1)` 时影响不大，所以书里不做也能训；层数越多越重要（上一条 80 层「只有捷径」时，激活涨到 `2.6×10⁶`）。
- plain 网络的激活稳定在 0.08 左右（偏置撑住了前向的尺度），梯度却照样消失：前向的尺度和反向的梯度是两回事。
- 调试时踩过的坑：第一次让输出头也带 GELU，40 层有捷径时激活太大，最后一层 GELU 的输入是 -110，落进深负区，梯度恰好是 0，会被误认成梯度消失。所以补充实验里输出头用纯线性。

**步骤 5 · TransformerBlock**

- 块的结构（Pre-LN）：`x = x + Dropout(att(norm1(x)))`，再 `x = x + Dropout(ff(norm2(x)))`。LayerNorm 在分支里，捷径上没有，是步骤 4 的结论。原始 Transformer 是 Post-LN（相加之后再归一化）；GPT-2 把 LayerNorm 挪到子块输入处，并在最后一个块之后多加一个（`final_norm`）。据报告 Pre-LN 让深层模型更容易训练。现在的主流模型仍是「Pre-Norm + 残差」这个骨架，只是 LayerNorm 多半换成了 RMSNorm（步骤 2）；也有在子层前后都归一化的（Gemma 2，三明治式归一化，sandwich norm），或把归一化放到分支输出端的（OLMo 2）。研究前沿有超连接（hyper-connections），把一条残差流扩成几条、让模型自己学怎么混合，还没进入主流。
- 组装：注意力用 `llm_lab.ch03.MultiHeadAttention`，前馈是步骤 3 的 `FeedForward`，两个 `LayerNorm` 来自步骤 2，再加一个 `drop_shortcut`。属性名沿用书里的：`att`、`ff`、`norm1`、`norm2`、`drop_shortcut`。输入输出都是 `(b, n, emb_dim)`，所以能堆叠。
- dropout 有三处：注意力内部（对注意力权重）、两个子层输出加回捷径之前（共用同一个 `drop_shortcut`，没有参数）、再加上步骤 1 的 `drop_emb`。块里只有两个 `nn.Dropout` 模块（`att.dropout`、`drop_shortcut`）。`train()` 时同一输入两次结果不同，`eval()` 时相同；推理前忘了 `eval()` 不报错。
- 一个块 `7,085,568` = 注意力 2,360,064 + 前馈 4,722,432 + 2 个 LayerNorm 3,072，与步骤 3 的预告一致。`qkv_bias=True`（OpenAI 原版）时是 `7,087,872`；加上 `wte`（38,597,376）、`wpe`（786,432）、`ln_f`（1,536）正好是 ch02 里数到的 GPT-2 文件的 124,439,808。
- 整个块仍然是因果的：改最后一个位置，前面位置的输出严格不变；两个分支的最后一层置零则输出 == 输入（捷径上没有任何变换）。
- 现代对照：把权重拷进 `nn.TransformerEncoderLayer(norm_first=True, activation=GELU 的 tanh 版)`，加因果掩码，输出一致（最大差 9.5e-7 / 2.3e-6，`qkv_bias` 两种都对）。对应关系：`scale` / `shift` ↔ `weight` / `bias`；`W_query` / `W_key` / `W_value` 按行摞成 `in_proj_weight`；`ff.layers.0` / `ff.layers.2` ↔ `linear1` / `linear2`。PyTorch 的这一层 Q / K / V 总是带偏置，`qkv_bias=False` 时拷 0。
- 对齐 rasbt 的 checkpoint：`qkv_bias=True` 的 `TransformerBlock` 的 17 个 `state_dict` key 和形状，与 `gpt2-small-124M.safetensors` 里的 `trf_blocks.0.*` 完全相同，ch05 可以直接 `load_state_dict`（文件里的 `att.mask` 是 float32，我们的是 bool，会自动转换）。
- 把 12 个块堆进步骤 1 的骨架、换掉所有占位模块后，整个模型合计 163,009,536，与书里 4.6 的数字一致（它为什么不是 124M，见步骤 6）。

**步骤 6 · GPTModel 与文本生成**

- `GPTModel`：`tok_emb` + `pos_emb` → `drop_emb` → `trf_blocks`（12 个 `TransformerBlock`）→ `final_norm` → `out_head`（`bias=False`），输出 `(b, n, vocab)` 的 logits。属性按这个顺序创建，种子相同，数字就能和官方逐位对上。
- **「一层」= 一个 `TransformerBlock`**：说 GPT-2 small「12 层」，指的是 `trf_blocks` 里的 12 个块，也就是配置项 `n_layers`。三个容易混的地方：
  - **每层的 Q / K / V 权重各自独立，不共享**：`nn.Sequential(*[TransformerBlock(cfg) for _ in range(n_layers)])` 每次调用都新建一套参数，所以 12 层就有 12 套 `W_query` / `W_key` / `W_value`。参数量里的「12 层 = 12 × 7,085,568」（步骤 5）就是证据。只算这三个矩阵：不带偏置时每层 3 × 768² = 1,769,472 个，12 层 21,233,664 个，约占 124M 的 17%。
  - **同一个词在每层的 q / k / v 都不同**：不光权重不同，输入也不同。第 1 层的输入是 `tok_emb + pos_emb`（经过 `drop_emb`），第 l 层的输入是第 l−1 层的输出，也就是一路累加下来的残差流（residual stream，见 [Transformer 几何直觉与残差流](../docs/transformer-geometry-and-residual-stream.md)）；进注意力之前都先过 `norm1`。所以 KV cache 要每层各存一份。
  - **头不是层**：多头是在一层之内把 768 维切成 12 个 64 维的头（ch03 步骤 6），GPT-2 small 一共是 12 层 × 12 头。另外 PyTorch 里 `nn.Linear` 也叫「层（layer）」，`W_query` 本身就是一个；但讨论 Transformer 时，「第几层」「每层一份」说的都是块。
- 参数量：163,009,536（书里的写法）；去掉输出层 124,412,160（weight tying）；再加 12 × 2304 = 27,648 个 `qkv` 偏置，就是真实 GPT-2 的 124,439,808。内存 621.83 MB（float32）只是参数；训练还要梯度和 AdamW 的两份状态，大约 4 份。
- weight tying：`out_head.weight = tok_emb.weight`。`nn.Linear(768, 50257)` 的权重是 `(50257, 768)`，和 embedding 表同形状，所以可行。绑定后 `out_head(h) = h @ E.T`，每个 token 的分数 = 向量与它的 embedding 的点积。`state_dict()` 里仍有两个 key，指向同一块内存；HF 的 GPT-2 文件只存 `wte`、没有 `lm_head.weight`，所以 ch05 加载时要自己把 `wte` 也赋给 `out_head`。书里没有绑定（作者发现不绑定更容易训练）。
- 四个规模（只改 `emb_dim`、`n_layers`、`n_heads`）：用 `torch.device("meta")` 数参数，不占内存，1.5B 的模型也能数。「绑定 + `qkv_bias=True`」的参数量与 HF `GPT2LMHeadModel` 在四个规模上完全相同：124,439,808 / 354,823,168 / 774,030,080 / 1,557,611,200，也就是官方名字的 124M / 355M / 774M / 1558M。书的写法（不绑定、无 `qkv` 偏置）是 163,009,536 / 406,212,608 / 838,220,800 / 1,637,792,000。
- `generate_text_simple`：贪心解码，每步：裁剪到 `context_size` → 前向 → 只取最后一个位置 `logits[:, -1, :]` → 取最大的 token → 追加。`argmax(softmax(x)) == argmax(x)`，贪心其实可以省掉 softmax。
- 未训练的模型输出乱码：每步选中 token 的概率只有 `10⁻⁴` 量级，是均匀分布（`2.0×10⁻⁵`）的 7 ~ 14 倍，没有明确偏好。
- 细节：`context_size=4` 时从第 2 个新 token 起结果就不同（模型只能看到最后 4 个 token）；直接喂 1025 个 token 在 `pos_emb` 处 `IndexError`；对 batch 里每句同时生成；每步都重新过一遍整个序列（现代推理引擎用 KV cache 避免，本章不做）。
- 在 macOS 上导入 `transformers` 会让 torch 打印一条无关的 distributed 警告（带时间戳），notebook 里把对应的 logger 静音了，免得输出里混进噪声。

**沉淀到 `src/llm_lab/ch04.py`**

- 后面的章节直接 `from llm_lab.ch04 import GPTModel, generate_text_simple`（ch05 起要用）。收了：`GELU`、`LayerNorm`、`FeedForward`、`TransformerBlock`、`GPTModel`、`generate_text_simple`，以及书里的配置 `GPT_CONFIG_124M`。**没有收**占位的 `DummyGPTModel`、`DummyTransformerBlock`、`DummyLayerNorm`（只用来先把数据流跑通）和各种玩具实验。
- 与 notebook 的逻辑逐字一致（去掉注释和文档字符串后比较 AST，6 个类 / 函数完全相同）。属性名都沿用书里的，`state_dict` 的 key 和形状与 rasbt 的 checkpoint 完全相同，ch05 可以直接加载。和书里的写法只有一处有意的不同：`GELU` 用 `math.sqrt(2 / math.pi)`，书里用 `torch.sqrt(torch.tensor(2.0 / torch.pi))`，数学上一样，不用每次建一个张量。
- 对照测试 `tests/test_ch04.py`（32 个）：① 和 PyTorch 内置等价：`LayerNorm`（2 维和 `(b, n, d)`）对 `nn.LayerNorm`、`GELU` 对 `nn.GELU(approximate="tanh")`（与精确版最多差 5e-4）、`TransformerBlock` 对 `nn.TransformerEncoderLayer(norm_first=True)`（拷权重，`qkv_bias` 开和关，并把参数全部随机化，对应关系错了才会被发现）、四个规模的参数量对 HF 的 `GPT2LMHeadModel`（`meta` 设备，不占内存）；② 性质：`LayerNorm` 每个 token 各自归一化且不依赖 batch、用有偏方差、`eps` 防 `nan`、参数是 `scale` / `shift`；`GELU` 的最小值 -0.17 在 `x ≈ -0.75`；前馈网络逐 token 独立；块的因果性、分支置零则恒等、dropout 只在 `train()` 生效、两个 `Dropout` 模块；`GPTModel` 的因果性、超过 `context_length` 报 `IndexError`；`generate_text_simple` 等于手写的 `argmax` 循环、会裁剪上下文；③ rasbt checkpoint 的 17 个 key 和形状；④ 书里的数值：seed 123 下 `GPTModel(GPT_CONFIG_124M)` 的 logits、163,009,536 / 124,412,160 个参数、`Hello, I am` 生成的 10 个 token ID，一块 7,085,568 个参数。
- 用「变异」检验测试本身：故意把实现改错 10 种（`LayerNorm` 用无偏方差、去掉 `eps`、`GELU` 系数改动、前馈网络放大 2 倍、块里漏了一个捷径、漏了 `norm1`、`GPTModel` 漏了 `final_norm`、没有位置 embedding、`generate_text_simple` 不裁剪上下文、取 `argmin`），10 / 10 都被测试抓到。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-12-01 | 步骤 1：两句话编成 batch（`Every effort moves you` / `Every day holds a`） | `[[6109, 3626, 6100, 345], [6109, 1110, 6622, 257]]`，形状 `(2, 4)`，与官方 notebook 一致 |
| 2026-12-01 | 步骤 1：`DummyGPTModel`（`manual_seed(123)`，GPT-2 124M 配置） | logits 形状 `(2, 4, 50257)`；第 0 句第 0 个位置的前 3 个值 `-1.2034, 0.3201, -0.7130`，与官方一致 |
| 2026-12-01 | 步骤 1：形状一路怎么变（`eval()`） | `(2,4)` → token / 位置 / 相加 / dropout / 12 个块 / `final_norm` 都是 `(2,4,768)`（位置表 `(4,768)`）→ logits `(2,4,50257)` |
| 2026-12-01 | 步骤 1：未训练模型最后一个位置的 softmax | 概率之和 1.000000，最大概率 3.26e-4（均匀分布 1.99e-5），没有明确偏好 |
| 2026-12-01 | 步骤 1：占位版的参数量 | `tok_emb` 38,597,376、`pos_emb` 786,432、`out_head` 38,597,376，合计 77,981,184（还没有 Transformer 块）；`out_head.weight` 与 `tok_emb.weight` 形状相同，都是 `(50257, 768)` |
| 2026-12-01 | 步骤 2：`Linear(5, 6)` + ReLU 的输出（`manual_seed(123)`，2 个样本 × 5 个特征）；每个样本的均值和方差 | 输出 `[[0.2260, 0.3470, 0, 0.2216, 0, 0], [0.2133, 0.2394, 0, 0.5198, 0.3297, 0]]`；均值 0.1324 / 0.2170，无偏方差 0.0231 / 0.0398；归一化后均值约 0、方差 1，第 0 个样本前 3 个值 0.6159, 1.4126, -0.8719，均与官方一致 |
| 2026-12-01 | 步骤 2：忘了 `keepdim=True` | `(3, 3)` 方阵不报错，减完之后每行的均值是 -3 / 0 / 3（应该全是 0）；`(2, 6)` 报 size mismatch |
| 2026-12-01 | 步骤 2：有偏 vs 无偏方差 | `n=6`：有偏 0.0192 / 0.0332，无偏 0.0231 / 0.0398，之比 1.2 = n/(n-1)；`n=768` 时之比 1.0013，标准差之比 1.00065 |
| 2026-12-01 | 步骤 2：`LayerNorm` 类 | 输出的有偏方差 0.9995 / 0.9997，与官方一致；与 `nn.LayerNorm` 一致（2 维输入，以及放大平移后的 `(2, 4, 768)`）；`emb_dim=6` 时 `scale`、`shift` 共 12 个参数；常数向量：没有 `eps` 得到 `nan`，有 `eps` 得到 0 |
| 2026-12-01 | 步骤 2：LayerNorm vs BatchNorm（同一个 `x[0]` 放进不同的 batch） | LayerNorm 结果相同；BatchNorm（训练模式）结果不同 |
| 2026-12-01 | 步骤 2：RMSNorm | 手写版与 `nn.RMSNorm` 一致；输出每行的均值 0.6906 / 0.7659（没减均值），与 LayerNorm 的输出不同 |
| 2026-12-01 | 步骤 2：12 层 `Linear(768, 768)` + ReLU（`manual_seed(123)`）每层输出的标准差 | 没有 LayerNorm：第 1 / 2 / 4 / 6 / 9 / 12 层是 0.341 / 0.139 / 0.0234 / 4.02e-3 / 2.76e-4 / 1.90e-5；每层后加 LayerNorm：始终 1.000 |
| 2026-12-01 | 步骤 2：把 `LayerNorm` 换进 `DummyGPTModel` 的 `final_norm` | 形状 `(2, 4, 768)` → `(2, 4, 768)`；每个 token 向量的均值最大绝对值 1.4e-8，方差 1.0000；`final_norm` 参数量 1,536；logits 仍是 `(2, 4, 50257)` |
| 2026-12-01 | 步骤 3：手写 tanh 版 GELU 与 PyTorch、书里的写法对照 | 与 `nn.GELU(approximate="tanh")` 一致（`atol=1e-6`），与书里 `torch.sqrt(torch.tensor(2.0 / torch.pi))` 的写法一致；与精确版 `nn.GELU()` 最大差 4.7e-4（在 `x = 2.69`） |
| 2026-12-01 | 步骤 3：GELU 与 ReLU 的函数值和梯度 | `x = -3 / -1 / -0.75 / 0.5 / 3` 时 GELU 是 -0.0036 / -0.1588 / -0.1700 / 0.3457 / 2.9964，梯度 -0.0116 / -0.0830 / 0.0011 / 0.8674 / 1.0116；ReLU 在所有负数处梯度为 0。GELU 最小值 -0.1700 在 `x = -0.7526`；梯度最大值 1.1290 在 `x = 1.4182` |
| 2026-12-01 | 步骤 3：`FeedForward(GPT_CONFIG_124M)`，输入 `(2, 3, 768)` | 输出 `(2, 3, 768)`，与官方一致；第一层 `weight` `(3072, 768)`、第二层 `(768, 3072)`；`state_dict` 的 key 是 `layers.0.weight`、`layers.0.bias`、`layers.2.weight`、`layers.2.bias` |
| 2026-12-01 | 步骤 3：去掉激活函数，两层线性与手动合并的一层 `Linear`（`W = W₂W₁`） | 没有 GELU：最大差 1.4e-6（浮点误差）；中间加 GELU：最大差 0.40，不能合并 |
| 2026-12-01 | 步骤 3：只改位置 2 的向量，对比前馈网络与 ch03 的因果注意力 | 前馈网络各位置输出的变化量 `[0, 0, 0.28, 0]`，只有位置 2 变；因果注意力 `[0, 0, 0.15, 0.12]`，位置 2 和 3 变；前馈网络逐个 token 单独算与整体一起算一致 |
| 2026-12-01 | 步骤 3：一个块里各部分的参数量（`emb_dim=768`，`qkv_bias=False`） | 前馈 4,722,432；注意力 2,360,064；2 个 LayerNorm 3,072；合计 7,085,568，12 层 85,026,816；前馈是注意力的 2.001 倍，占块的 66.65% |
| 2026-12-01 | 步骤 4：书里的 5 层网络（`layer_sizes=[3, 3, 3, 3, 3, 1]`，输入 `[[1, 0, -1]]`，`manual_seed(123)`），每层权重梯度的平均绝对值 | 没有捷径 `2.0174e-04 / 1.2011e-04 / 7.1520e-04 / 1.3989e-03 / 5.0496e-03`；有捷径 `0.2217 / 0.2069 / 0.3290 / 0.2666 / 1.3259`，10 个值与官方在 `rtol=1e-4` 内一致；第 0 层 / 最后一层：0.040 对 0.167 |
| 2026-12-01 | 步骤 4：`F(x) = a·x` 叠 20 层，输出对输入的梯度 | `a = 0.1`：没有捷径 1.0e-20，有捷径 6.73；`a = 0.5`：9.5e-7 对 3325 |
| 2026-12-01 | 步骤 4：形状不同时做捷径，`x` `(1, 3)` 加 `layer(x)` `(1, 1)` | 不报错，广播成 `(1, 3)` |
| 2026-12-01 | 步骤 4：宽度 16，5 / 10 / 20 / 40 / 80 层，第 0 层权重梯度的中位数（5 个种子），plain / res / res_ln | plain `4.59e-05 / 4.67e-08 / 3.68e-13 / 6.57e-24 / 0`；res `3.14e-02 / 1.22e-01 / 7.24 / 8.11e+01 / 9.67e+10`；res_ln `6.73e-02 / 6.87e-02 / 7.83e-02 / 2.30e-02 / 1.53e-02` |
| 2026-12-01 | 步骤 4：同一组实验，进入输出头之前激活的标准差（中位数） | plain 约 0.08（各深度几乎不变）；res `1.05 / 1.41 / 5.24 / 521 / 2.63e+06`；res_ln `1.05 / 1.32 / 1.54 / 2.56 / 3.00` |
| 2026-12-01 | 步骤 4：12 个 `ResidualBlock`（宽度 8），分支最后一层置零前后 | 随机初始化：输出和输入的最大差 3.166；置零后 `torch.equal(输出, 输入)` 为 True |
| 2026-12-06 | 步骤 4：`GPTModel(GPT_CONFIG_124M)` 随机初始化（`manual_seed(123)`，`drop_rate=0`，`eval()`），4 × 256 个随机 token，每个块输出（残差流）的标准差；对照：每块的 `att.out_proj` 和 `ff.layers[2]` 的权重乘 `1/√24` | 嵌入后 1.413（tok + pos 两个 `N(0, 1)` 相加，约 √2）。默认初始化：块 1 / 3 / 6 / 9 / 12 之后 1.428 / 1.458 / 1.503 / 1.548 / 1.594；缩放后 1.414 / 1.415 / 1.418 / 1.420 / 1.423 |
| 2026-12-01 | 步骤 5：`TransformerBlock(GPT_CONFIG_124M)`，输入 `(2, 4, 768)`（`manual_seed(123)`） | 输出 `(2, 4, 768)`，与官方一致；块里只有 `att.dropout` 和 `drop_shortcut` 两个 `Dropout`（`p = 0.1`）；`train()` 同一输入两次结果不同，`eval()` 相同 |
| 2026-12-01 | 步骤 5：一个块的参数量 | 注意力 2,360,064、前馈 4,722,432、norm1 / norm2 各 1,536，合计 7,085,568，与步骤 3 的预告一致；`qkv_bias=True` 时 7,087,872（多 3 × 768 = 2,304）；`wte` + `wpe` + 12 × 7,087,872 + `ln_f` = 124,439,808，与 ch02 的 GPT-2 文件一致 |
| 2026-12-01 | 步骤 5：整个块的因果性（`eval()`，6 个 token） | 改位置 5：变化量 `[0, 0, 0, 0, 0, 1.6]`；改位置 2：`[0, 0, 1.8, 0.39, 0.34, 0.32]`，位置 0、1 严格为 0 |
| 2026-12-01 | 步骤 5：两个分支（`att.out_proj`、`ff.layers[2]`）的权重和偏置置零 | `torch.equal(输出, 输入)` 为 True |
| 2026-12-01 | 步骤 5：拷权重进 `nn.TransformerEncoderLayer(norm_first=True)`，加因果掩码，输入 `(2, 10, 768)` | `qkv_bias=False`：最大差 9.5e-7；`qkv_bias=True`（偏置再随机一次）：最大差 2.3e-6，均一致 |
| 2026-12-01 | 步骤 5：`state_dict` 对 rasbt checkpoint 的 `trf_blocks.0.*`（`qkv_bias=True`） | 17 个 key、形状完全相同，两边都没有多出来的 key |
| 2026-12-01 | 步骤 5：12 个块换进步骤 1 的骨架（`manual_seed(123)`） | logits `(2, 4, 50257)`；12 个块 85,026,816 = 12 × 7,085,568；`tok_emb` 38,597,376 + `pos_emb` 786,432 + `trf_blocks` 85,026,816 + `final_norm` 1,536 + `out_head` 38,597,376 = 163,009,536，与书里 4.6 一致 |
| 2026-12-01 | 步骤 6：`GPTModel(GPT_CONFIG_124M)`（`manual_seed(123)`，train 模式）输入 `batch` | logits `(2, 4, 50257)`；第 0 句第 0 个位置前 3 个 `0.3613, 0.4222, -0.0711`、后 3 个 `0.3483, 0.4661, -0.2838`，与官方一致 |
| 2026-12-01 | 步骤 6：参数量与内存 | 163,009,536；`tok_emb` 与 `out_head` 的 `weight` 都是 `(50257, 768)`；去掉输出层 124,412,160；float32 下 621.83 MB |
| 2026-12-01 | 步骤 6：weight tying（`out_head.weight = tok_emb.weight`） | 参数量 124,412,160；两者是同一个张量、同一块内存；`state_dict()` 仍有两个 key；`qkv_bias=True` + 绑定 = 124,439,808，与真实 GPT-2 一致；`out_head(h) == h @ tok_emb.weight.T` |
| 2026-12-01 | 步骤 6：四个规模在 `meta` 设备上的参数量，对照 HF `GPT2LMHeadModel` | 书的写法：163,009,536 / 406,212,608 / 838,220,800 / 1,637,792,000；绑定 + `qkv_bias`：124,439,808 / 354,823,168 / 774,030,080 / 1,557,611,200，四个规模都与 HF 完全相同 |
| 2026-12-01 | 步骤 6：`generate_text_simple`，`Hello, I am` 加 6 个 token（`eval()`） | 编码 `[15496, 11, 314, 716]`；输出 `[15496, 11, 314, 716, 27018, 24086, 47843, 30961, 42348, 7267]`，解码 `Hello, I am Featureiman Byeswickattribute argue`，与官方一致 |
| 2026-12-01 | 步骤 6：每步选中 token 的概率 | `2.05e-04 / 2.49e-04 / 2.11e-04 / 2.80e-04 / 1.39e-04 / 2.53e-04`，均匀分布 `1.99e-05`；`argmax(logits)` 与 `argmax(softmax(logits))` 相同 |
| 2026-12-01 | 步骤 6：`context_size` 1024 与 4；超长输入；批量 | `context_size=4` 的输出 `[…, 27018, 34305, 14838, 2694, 20485, 18702]` 从第 2 个新 token 起不同；1025 个 token 在 `pos_emb` 处 `IndexError: index out of range in self`；批量生成 `(2, 4)` → `(2, 7)` |

## 疑问
