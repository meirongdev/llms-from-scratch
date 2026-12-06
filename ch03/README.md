# Ch03 · 编码注意力机制（Coding Attention Mechanisms）

## 参考

- [ch03.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb)
- [multihead-attention.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch03.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch03.py)
- 本章全部材料（含 bonus）：[ch03](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03)
- 现代实现对照：`torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`（融合 kernel，生产代码都用它）；`nn.MultiheadAttention`。书的 bonus：[ch03/02_bonus_efficient-multihead-attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03/02_bonus_efficient-multihead-attention)。

## 本章内容

简化版自注意力 → 带可训练权重的自注意力（Q/K/V）→ 因果掩码 + dropout → `MultiHeadAttention`。

## 原理总览

先读这一屏；细节、数字和实验在下面各步骤的笔记和 [ch03.ipynb](ch03.ipynb) 里。

**要解决的问题**：经过 ch02，每个 token 是一个只和自己有关的向量。注意力让**每个词的新向量，从整句话里按需取信息**；输出的形状和输入一样，只是每个向量里融进了上下文。一条线索：每一步都在回答上一步留下的问题。

**1. 最朴素的版本（步骤 1–2）**：对一个 query 词，① 和每个词做点积，得到**注意力分数**；② softmax 变成和为 1 的**权重**；③ 用权重对所有词的向量**加权求和**，得到**上下文向量**。例：`journey` 的权重是 `[0.14, 0.24, 0.23, 0.12, 0.11, 0.16]`，上下文向量 `[0.44, 0.65, 0.57]`。所有词一起算就是 `softmax(X Xᵀ) X`，形状 `(n, d)` → `(n, n)` → `(n, n)` → `(n, d)`，softmax 对每一行归一化（`dim=-1`）。问题：没有可训练参数，只能度量向量本身的相似度，学不到「该关注什么」。

**2. Q / K / V（步骤 3–4）**：同一个输入乘三个可训练矩阵，拆出三个角色：Q 是要找什么，K 是供匹配的标签，V 是被选中时提供的内容，像一次**软的字典查询**。

```
Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V
```

分数用 Q、K 算，加权求和的对象是 V；分数矩阵不再对称（`q_i·k_j ≠ q_j·k_i`），模型才能学到有方向的关系。除以 `√d_k` 是因为：q、k 的分量独立、均值 0、方差 1 时，`q·k` 的标准差是 `√d`，不缩放的话 `d` 越大 softmax 越饱和（最大权重逼近 1），梯度趋近 0，Q 和 K 学不动。封装成 `nn.Module`（`SelfAttention`）时，可训练的参数要用 `nn.Linear` / `nn.Parameter` 登记。随机初始化的 Q / K / V 没有语义，要靠训练。

> **「可学习的权重」是什么**：权重就是矩阵里的一堆数字，「可学习」是说它们不是人定的：一开始随机，训练时反复做「算输出 → 和答案比出损失 → 反向传播得到梯度 → 把每个数往让损失变小的方向微调一点」。`W_query`、`W_key`、`W_value` 就是这样的数字（步骤 3 里 `3×2` 的矩阵各 6 个，共 18 个）；改它们，就是改「谁该关注谁」。步骤 4 的玩具训练里，只监督 `(one, step)` 一格，200 步后损失 1.8422 → 0.0022，说明梯度真的传回了这三个矩阵。真实模型里也没有任何信号直接规定 Q、K、V 该表示什么：预训练（pretraining，ch05）唯一的目标是「预测下一个词」的交叉熵（cross-entropy），三个角色的分工是被这个损失逼出来的。直接用 OpenAI 的 GPT-2 时，这三个矩阵来自权重文件里融合在一起的 `c_attn`（ch05，拆成三份再转置，见步骤 6）。
>
> 本章里「权重」有**两种**，中间还夹着 Q / K / V 本身，三样最容易混。平时说「QKV 矩阵」，可能指第一列，也可能指第二列：
>
> | | 可学习的权重（参数，parameter） | Q / K / V 本身（激活值，activation） | 注意力权重 |
> | --- | --- | --- | --- |
> | 是什么 | `W_query` / `W_key` / `W_value` 里的数 | 输入乘权重的结果：`queries`、`keys`、`values` | softmax 之后的 `(n, n)` 矩阵 |
> | 怎么来的 | 训练得到，推理时固定不变 | 每次由输入现算，换一句话就不同 | 由 Q、K 现算，每句话都不同 |
> | GPT-2 small 每层的形状 | 各 `(768, 768)` | 各 `(n, 768)`，拆成 12 头 × 64 维 | 每个头一张 `(n, n)` |
> | PyTorch 里 | `nn.Parameter` / `nn.Linear` 的 `weight` | 普通张量，不是参数 | 普通张量，不是参数 |
>
> 可学习的权重是「模型」本身，学一次一直用；后两列是「这句话」的结果，每次重算。生成时的键值缓存（KV cache）存的是中间这一列里的 K、V（每层、每个头各一份），不是权重，见 [注意力动画](../visualizations/attention-why.html) 第 5 幕第 7–8 步。忘了用 `nn.Parameter` 登记，参数个数是 0，不报错，权重悄悄不被训练（步骤 4）。

> **「QKV 只是在理解输入，还没在生成答案」**：对一半，但分界线画错了地方。模型里没有一个叫「生成」的部件跟注意力对置——整个模型是一个函数 `logits = model(in_idx)`，生成是 `ch04` 的 `generate_text_simple` 反复跑那几行：取最后一个位置的分数、softmax、`argmax`、把选中的 token 接回输入再算一遍。训练和生成跑同一段代码、同一份权重，没有开关；生成时 QKV 照旧算所有位置，只是只有最后一个位置的输出被用到。
>
> 成立的那半是**分工**：注意力负责搬信息，`out_head`（768 → 50,257）负责把向量翻译成词表上的分数，中间还隔着 `out_proj`、残差、前馈网络、`final_norm`。而且输出不是答案，是下一个 token 的概率分布——参数随机时它接近均匀，见 ch05 的实验记录。「理解 vs 生成」的二分来自 encoder-decoder 和 BERT；真按那个分法，QKV 恰恰是「理解」交给「生成」的接口：decoder 的 Q 去查 encoder 的 K、V（见 [Transformer 几何直觉与残差流](../docs/transformer-geometry-and-residual-stream.md)）。
>
> 一句话：QKV 是每一层的信息路由，产出的是表示；所谓生成，是把这个模型对越来越长的序列反复调用。

**3. 因果掩码和 dropout（步骤 5）**：GPT 在位置 `i` 只能看 `≤ i` 的词，否则训练时等于偷看答案，推理时又没有后面的词。做法是 softmax **之前**把上三角的分数填成 `-inf`，`exp(-inf) = 0`，所以每行的和仍是 1：

```
分数矩阵       掩码后（· 是 -inf，softmax 后权重为 0）
■ ■ ■           ■ · ·
■ ■ ■    →      ■ ■ ·       第 i 行只能看前 i+1 个词
■ ■ ■           ■ ■ ■
```

验收的性质是因果性：**改后面的词，前面位置的输出不变**。ch02 里「一个窗口是 `L` 个预测任务」，能在一次前向里同时训练，靠的就是它。dropout 放在 softmax 之后，只在 train 模式生效；掩码存成 `register_buffer`。

**4. 多头（步骤 6）**：把 `d_out` 拆成 `h` 个头，每个头在 `head_dim = d_out / h` 维里各做一遍完整的注意力，拼接后再过一个 `out_proj`。拆头版用 `view` + `transpose` 变成 `(b, h, n, head_dim)`，一次批量矩阵乘法算完所有头；缩放用 `head_dim`，不是 `d_out`。GPT-2 small 是 768 维 12 头，`head_dim = 64`。为什么要多头：softmax 每行和为 1，一个头对每个位置只能取一种加权平均；多头让每个位置同时按几种方式取信息。分工不是设计的，是训练中自发分化出来的；头数的惯例是先定 `head_dim`（早期 64，现在多为 128），头数随宽度走。详见步骤 6 补充。

**成本与局限**：每个头有一张 `n × n` 的分数矩阵，1024 个词就是 1,048,576 个数，所以长上下文很贵（生产代码用 SDPA 的融合 kernel）。「不同的头关注不同的关系」是设计的动机；拿 ch05 加载的 GPT-2 small 验证过，确实有专门化的头（前一个 token 头、归纳头），但多数头单独去掉影响很小，也没有干净的单一角色（步骤 6 补充）。

**不报错但结果错的坑**：softmax 的 `dim` 写成 0；归一化时忘了 `keepdim=True`；掩码用 `diagonal=0`（第 1 行全是 `-inf`，得到 `nan`）；合并头时漏掉 `transpose` 直接 `view`。

**对应的代码**：`SelfAttention`（步骤 3–4）→ `CausalAttention`（步骤 5）→ `MultiHeadAttention`（步骤 6），都在 [src/llm_lab/ch03.py](../src/llm_lab/ch03.py)，对照测试在 [tests/test_ch03.py](../tests/test_ch03.py)。

## 前置知识与学习材料

### 和 ch02 的关系

ch03 的代码**几乎不依赖 ch02**。官方 notebook 从一个手写的 6×3 张量开始（`Your journey starts with one step`，6 个词、每个词 3 维向量），不用 tiktoken、`DataLoader`，也不用 embedding 层。所以 ch02 里 BPE、滑动窗口没吃透，不会卡住 ch03 的代码。

各章对 ch02 的实际依赖（扫描官方 notebook 得到的）：

| 章 | tiktoken | `create_dataloader_v1` | token / 位置 embedding | 需要回头看 ch02 的哪里 |
| --- | --- | --- | --- | --- |
| ch03 | 否 | 否 | 否 | 无代码依赖；概念上需要步骤 5 的一句话（见下） |
| ch04 | 是 | 否 | 是（`GPTModel` 里的 `tok_emb`、`pos_emb`） | 步骤 6 |
| ch05 | 是 | 是 | 是 | 步骤 5、6 |

### 带进 ch03 的最低限度（能回答就够）

1. 进入 Transformer 的是形状 `(batch, seq, dim)` 的向量，每个 token 一个 `dim` 维向量。
2. 位置 embedding 是加到 token embedding 上的。
3. **`y` 比 `x` 错开一位（`y[j]` 是 `x[j]` 的下一个 token），一个窗口是 `L` 个预测任务，每个任务只能看前面的 token。** 3.5 的因果掩码，就是在保证这一点。
4. 整条流水线：文本 → token → ID → 向量。

哪条答不上来，回看 [ch02 的前置知识](../ch02/README.md)（「最小核心」两个例子）和 notebook 里的「补充 · 零基础版」。

可以先不管的：BPE 的细节、`stride` 与 `drop_last` 的取舍、ch02 的 6.4（梯度）和 6.8。

也**不需要**先弄懂 one-hot：ch03 的代码和数学都不涉及它。notebook 步骤 3 的 3.5 里说 softmax「接近 one-hot」，只是形容权重的形状（最大的接近 1、其余接近 0），那里有一段说明和延伸阅读。ch02 步骤 6.3 里的 one-hot（用来编码 token ID，「one-hot 乘矩阵 = 取一行」）是另一个用法，不用把两者联系起来。

### ch03 的真正门槛：张量运算和 `nn.Module`

比起 ch02 的数据管线，ch03 更吃 PyTorch 和线性代数。官方 notebook 里 `nn.Module` 子类到 3.4.2 才首次出现，3.3 和 3.4.1 主要是张量运算，是比较友好的入口。

| 小节 | 难点 | 缺的基础 | 补法 |
| --- | --- | --- | --- |
| 3.3 简化自注意力 | 点积、注意力分数、softmax 归一化 | 向量点积与相似度 | 3Blue1Brown [神经网络系列](https://www.3blue1brown.com/topics/neural-networks)；先回看 ch02 notebook 6.7 里那个三行的最简自注意力 |
| 3.3.2、3.4.1 | 矩阵乘法、转置、`(batch, tokens, dim)` 的形状变化 | 张量运算 | [Appendix A](../appendix-A/README.md) 的 A.2 |
| 3.4.1 为什么除以 `√d_k`（notebook 步骤 3 的 3.5） | softmax 饱和：权重接近 one-hot（最大的接近 1、其余接近 0），梯度趋近 0 | one-hot（只有一个 1 的向量）；softmax 的行为 | one-hot：[《动手学深度学习》§3.1 softmax 回归](https://zh.d2l.ai/chapter_linear-classification/softmax-regression.html)里的独热编码；`√d_k` 的推导：[§10.2.1.2 得分方差与 1/√d 因子](https://zh.d2l.ai/chapter_attention/attention-scoring.html)、[原论文](https://arxiv.org/abs/1706.03762) §3.2.1 |
| 3.4.2 起 | 用 `nn.Module`、`nn.Linear` 写网络层 | 自己写网络层 | Appendix A 的 A.5 |
| 3.5 因果注意力 | 为什么掩码、为什么不能看后面 | 语言模型的训练目标 | ch02 步骤 5 的「最小核心」和「零基础版」 |
| 3.6 多头注意力 | 张量的 reshape 与转置 | 张量运算 | Appendix A 的 A.2 |

### 推荐的学习路径

1. **读 3.3 之前**：回看 ch02 notebook 的 6.7，那里有一个没有可训练权重的最简自注意力（`softmax(x·xᵀ/√d)·x`），3.3 就是它的展开版。
2. **读 3.4.2 之前**：把 Appendix A 的 A.2、A.5 读完。
3. **配套材料**：
   - Jay Alammar 的 [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)：用图解讲 Q/K/V 和多头注意力，适合读完书里的代码后建立直觉。
   - Andrej Karpathy 的 [Zero to Hero](https://karpathy.ai/zero-to-hero.html) 里《Let's build GPT》的后半段：从零写单头、多头自注意力和因果掩码，和本章内容对应。
   - 3Blue1Brown 的 [Attention in transformers, step-by-step](https://www.3blue1brown.com/lessons/attention)：用动画讲 Q / K / V、softmax、掩码和多头，是上面几条的可视化版；配套文字归档（含上下文消歧、$W_V + W_{\text{out}}$ 低秩投影与 Cross-Attention 对照）见 [Transformer 几何直觉与残差流](../docs/transformer-geometry-and-residual-stream.md)。
   - 本仓库的 [注意力：四个设计决策为什么存在](../visualizations/attention-why.html)：7 幕分幕动画，先用三步搭出最简版注意力，再看它的四个毛病，每个毛病换来一个设计决策（Q / K / V、除以 √d_k、因果掩码（causal mask）、多头），用的是本章实验记录里的数字。适合读完代码、想确认「为什么非得这么设计」时看。
4. **读 3.5 之前**：再看一遍 ch02 步骤 5 的「最小核心」，确保能说清「一个窗口里的 `L` 个预测任务各自能看到什么」。

### 必须回头的节点

- **做 ch04 之前**：回看 ch02 步骤 6。`GPTModel` 一上来就是 token embedding 加位置 embedding。
- **做 ch05 之前**：回看 ch02 步骤 5。训练用的就是 `create_dataloader_v1` 和 `(x, y)` 的损失。
- **学完本章之后**：再回头读 ch02 的步骤 5–6 和 6.7，会比现在清晰很多。

## 进度

实验都在 [ch03.ipynb](ch03.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 简化自注意力：一个 query 的上下文向量（3.1–3.3.1）
- [x] 步骤 2 · 一次算出所有词的上下文向量（3.3.2）
- [x] 步骤 3 · 带可训练权重的自注意力：Q / K / V（3.4.1）
- [x] 步骤 4 · 封装成 `SelfAttention` 类（3.4.2）
- [x] 步骤 5 · 因果掩码与 dropout（3.5）
- [x] 步骤 6 · 多头注意力（3.6）
- [x] 沉淀：`src/llm_lab/ch03.py`（`SelfAttention`、`CausalAttention`、`MultiHeadAttentionWrapper`、`MultiHeadAttention`）+ 对照测试 `tests/test_ch03.py`

## 笔记

**步骤 1 · 简化自注意力**

- 注意力三步：点积得到**注意力分数** → softmax 得到**注意力权重**（和为 1）→ 加权求和得到**上下文向量**。
- 点积度量相似度，同时受方向和长度影响，所以 query 自己的分数不一定最大。
- softmax 恒为正、和为 1；朴素版的 `exp` 会溢出（`exp(1000)` 变 `inf`，结果 `nan`），实际代码用 `torch.softmax`。
- 上下文向量的形状和输入向量一样，是所有输入的加权平均；加权求和就是矩阵乘法 `weights @ inputs`。
- 分数整体放大，softmax 更尖（×0.1 时几乎均匀，×100 时 `journey` 占 0.877），这是步骤 3 里要除以 `√d` 的原因。
- 这一步没有可训练参数，只能度量输入向量本身的相似度；步骤 3 的 Q / K / V 才让模型能学习「该关注什么」。

**步骤 2 · 一次算出所有词的上下文向量**

- 从一个 query 推广到所有词，三步变成三次矩阵操作：`inputs @ inputs.T` → `softmax(dim=-1)` → `attn_weights @ inputs`。形状：`(6,3)` → `(6,6)` → `(6,6)` → `(6,3)`。
- 矩阵乘法的形状规则：左边的列数 = 右边的行数；结果取左边的行数和右边的列数。分数矩阵的第 `i` 行，是以第 `i` 个词为 query 的结果。
- `softmax` 的 `dim` 决定对谁归一化：`dim=-1` 是对每一行归一化。写成 `dim=0` 不会报错、形状也不变，只是结果错了（每行的和不再是 1）。
- 没有可训练权重时，分数矩阵是**对称**的（点积 `a·b = b·a`），加 Q / K 后就不再对称。
- 对角线（词和自己的点积）是向量长度的平方；词和自己的分数不一定是这一行最大的（`starts` 这行，自己 1.4570 < 和 `journey` 的 1.4754）。
- 没有可训练权重的注意力只反映输入向量本身的长度和方向：除了 `Your`，其余 5 个词最关注的都是 `journey` 或 `starts`（这两个向量最长）。这是引入 Q / K / V 的动机。
- 分数矩阵是 `n × n`：词数翻倍，元素个数变成 4 倍（1024 个词 = 1,048,576 个数），这是注意力成本随长度平方增长的来源。

**步骤 3 · 带可训练权重的自注意力：Q / K / V**

- Q / K / V 是同一个输入乘三个不同的权重矩阵 `W_query`、`W_key`、`W_value`（形状 `(d_in, d_out)`），把「提问」「被匹配」「提供内容」三个角色拆开，各自可训练。类比一次软的查字典：Q 是要查什么，K 是词条的标签，V 是词条的内容。
- 缩放点积注意力：`softmax(Q @ K.T / √d_k) @ V`。形状：`(6,3)` → Q、K、V `(6,2)` → `(6,6)` → `(6,6)` → `(6,2)`。分数用 Q、K 算，加权求和的对象是 V：K 决定从谁那里取，V 决定取走什么。
- 上下文向量的维度由 `d_out` 决定，不再自动等于输入维度（GPT 里 `d_out == d_in`，所以又一样）。
- 为什么除以 `√d_k`：q、k 的分量独立、均值 0、方差 1 时，`q · k` 的标准差是 `√d`。不缩放，`d` 越大 softmax 越饱和（接近 one-hot，即最大权重接近 1、其余接近 0），梯度趋近 0，Q 和 K 学不动；除以 `√d` 后标准差回到 1，和 `d` 无关。这回收了步骤 1 的伏笔。
- 分数矩阵不再对称（`q_i · k_j ≠ q_j · k_i`），模型才能学到有方向的关系。这回收了步骤 2 的伏笔。
- 随机初始化的 Q / K / V 没有语义：分数排序和步骤 1 完全一样，注意力模式由随机种子决定。Q / K / V 给的是可学习的自由度，要靠训练才有意义。

**步骤 4 · 封装成 `SelfAttention` 类**

- `nn.Module` = `__init__` 里登记参数 + `forward` 里写计算，`super().__init__()` 要先调用。调用实例（`sa(x)`）就是调用 `forward`，会经过 `__call__`。
- `nn.Parameter` 把张量登记成可训练参数：`.parameters()` 能找到、`requires_grad=True`、随 `state_dict()` 保存、随 `.to(device)` 移动。忘了包，参数个数是 0，不报错，权重悄悄不被训练。
- v1 用 `nn.Parameter(torch.rand(d_in, d_out))`，v2 用 `nn.Linear(d_in, d_out, bias=False)`：权重存成 `(d_out, d_in)`，算 `x @ W.T`。默认初始化 `U(-1/√d_in, 1/√d_in)`，比 `torch.rand` 的 `U(0, 1)` 小得多、以 0 为中心，所以未训练时分数很小，softmax 几乎均匀，各词的上下文向量几乎一样。
- v1 和 v2 计算相同，只差初始化和权重布局：把 v2 的权重转置后抄进 v1（`torch.no_grad()` + `copy_`），输出完全一致（书的练习 3.1）。原地修改需要梯度的叶子参数，必须在 `no_grad` 下。
- 手写版与 `F.scaled_dot_product_attention` 一致；生产代码用内置的（融合 kernel，不必完整存下 `(n, n)` 的分数矩阵）。
- 可训练：梯度能传回 `W_query`、`W_key`、`W_value`。玩具训练里只监督 `(one, step)` 一格，结果所有词都去看 `step`：W 是所有词共享的，改的是共享权重，不是一格一格改。真实训练的损失定义在所有位置上。
- 局限：`.T` 只适合 2 维，3 维输入会把所有维度反转；处理 batch 要用 `transpose(-2, -1)`。步骤 5 处理。

**步骤 5 · 因果掩码与 dropout**

- 为什么要掩码：没有掩码时，位置 `i` 能看到后面的词，训练时等于偷看答案，推理时又没有后面的词，训练和使用对不上。要的性质是**改后面的词，前面位置的输出不变**（因果性）。
- 掩码的两种做法数值相同：A 先 softmax、乘下三角（`torch.tril`）、再除以行和；B 在 softmax 之前把上三角的分数填成 `-inf`（`torch.triu(..., diagonal=1)` + `masked_fill`），`exp(-inf) = 0`，每行的和天然是 1。B 更直接，书采用。A 里 softmax 分母含未来词不会泄露：归一化后等价于只在过去的词上做 softmax。
- 两个坑：A 里 `sum(dim=-1, keepdim=True)` 忘了 `keepdim`，不报错，每行的和不再是 1（变成「每一列除以一个数」）；B 里 `diagonal=0` 会把对角线也遮住，第 1 行整行 `-inf`，softmax 得到 `nan`（`0/0`）。`diagonal=1` 保证每行至少有一个位置可看。
- dropout：训练时随机置 0，留下的放大 `1/(1-p)`，让期望不变；放在 softmax 之后；`eval()` 时恒等。0 的位置丢不丢都是 0，不破坏因果性。模块默认在 train 模式，推理前忘了 `eval()`，输出每次都不同。
- 对注意力权重做 dropout 是 GPT-2 的做法，今天的开源模型把它关掉了：Qwen3-8B 的 `config.json` 里是 `attention_dropout: 0.0`（2026-12-06 核）。本仓库保留它，是为了和 `GPT_CONFIG_124M` 的 `drop_rate = 0.1` 对得上。
- `CausalAttention`：`.T` 换成 `transpose(-2, -1)` 以支持 batch；掩码用 `register_buffer`（不是参数，不被训练，但随 `.to(device)` 移动、进 `state_dict()`）；序列更短时取 `mask[:n, :n]`。与 `F.scaled_dot_product_attention(..., is_causal=True)` 一致。SDPA 是函数、不知道 train / eval，用它的 `dropout_p` 要自己写 `self.p if self.training else 0.0`。
- 因果性的两种验证：只改最后一个词，前 5 个位置输出变化量为 0；只输入前 4 个词，输出等于完整序列的前 4 个位置。一次前向能同时训练 `L` 个预测任务，靠的就是这个性质（ch02 的「一个窗口是 `L` 个预测任务」）。

**步骤 6 · 多头注意力**

- 多头 = 并行做 `num_heads` 遍注意力，每个头在 `head_dim = d_out / num_heads` 维里各算各的，输出拼起来。「不同的头关注不同的关系」是动机，不是保证；训练好的 GPT-2 small 里确实有专门化的头，也有大量冗余，见下面的「步骤 6 补充」。
- 并排版：`nn.ModuleList` 放 `num_heads` 个 `CausalAttention`，`torch.cat` 拼接，直观但是 `for` 循环。只有放进 `ModuleList` 的模块才会被登记，普通 Python 列表不会（和忘了 `nn.Parameter` 同类）。
- 拆头版：一组大权重 `(d_out, d_in)`，按行切块就是各头的权重（把并排版的权重沿行摞进去、`out_proj` 设成恒等，输出完全一致）。形状：`(b, n, d_out)` → `view` → `(b, n, h, head_dim)` → `transpose(1, 2)` → `(b, h, n, head_dim)` → 分数 `(b, h, n, n)` → `(b, h, n, head_dim)` → `transpose` + `view` → `(b, n, d_out)`。缩放用 `head_dim`，不是 `d_out`。
- 拆头 = 把最后一维按连续的块切成 `num_heads` 份，头 `h` 拿通道 `[h·head_dim, (h+1)·head_dim)`。`transpose(1, 2)` 把头换到批量维，`@` 才会对每个头各算一遍。
- `transpose` 不挪数据，之后张量不连续：`view` 报错，用 `.contiguous().view(...)` 或 `.reshape(...)`。**漏掉 `transpose` 直接 `view` 不报错但结果错**（词与头的数据被搅在一起），和 `dim`、`keepdim` 是同一类「形状对、结果错」的坑。
- `out_proj`：拼接后再线性混合一次（`d_out → d_out`），拆头版比并排版多的参数就是它。书里说不是严格必需，但主流 LLM 实现里很常见。
- 对照内置：`nn.MultiheadAttention`（要求输入维度 = `embed_dim`；Q / K / V 权重摞成 `in_proj_weight` `(3·embed_dim, embed_dim)`；bool `attn_mask` 的 `True` = 不许看；`need_weights` 默认 `True`，对照时关掉）；SDPA 吃 4 维 `(b, h, n, head_dim)` + `is_causal=True`。都与手写版一致。现代代码的常见写法：投影 → 拆头 → SDPA → 合并头 → `out_proj`。
- GPT-2：small 是 768 维 12 头，XL 是 1600 维 25 头，`head_dim` 都是 64。ch04 的 Transformer block 直接用这个类。
- 和 GPT-2 权重的关系：切头的方式一样（每个头拿连续的 `head_dim` 个通道），但 HF 的 GPT-2 把 Q / K / V 融合成一个 `c_attn`，形状是 `(in, out)`（`(768, 2304)`），和 `nn.Linear` 的 `(out, in)` 相反；加载（ch05）时要先拆成三份再转置。
- 速度：CPU 上拆头版和并排版在同一量级，不能当作「快很多」的证据（测到过拆头版快 9% ~ 42%，也测到过慢 13%）。拆头版的价值在于一次批量矩阵乘法、能交给 SDPA 这样的融合 kernel、权重布局和 `nn.MultiheadAttention` 一致。

**步骤 6 补充 · 多头的现代认识**

书里只讲了多头怎么实现。这里补上「为什么要多头、分工从哪来、要几个头」：结论来自文献（本节末尾），本仓库用 ch05 加载的 GPT-2 small 做验证（[scripts/attention_heads_probe.py](../scripts/attention_heads_probe.py)，CPU 约 70 秒，数字见实验记录）。验证用均值消融（mean ablation）：把一个头在 `out_proj` 之前的 64 个通道换成它的平均值，看损失怎么变。

- **为什么需要**：softmax 每行和为 1，一个头对每个位置只能给出一种分布，结果是加权平均。一个词往往同时要好几种信息（前一个词、主语、配对的括号、前面出现过的同名词），单头只能把权重分摊，再把几种信息搅成一个平均向量。多头让每层每个位置有 h 次独立的「读取」，每次都可以很集中地只看一处，写进各自的子空间。原始 Transformer 的消融：总维度不变时，1 个头比最好的设置低 0.9 BLEU，头太多（每头 16 维）也会变差。
- **每个头是独立、可相加的部件**：拼接再过 `out_proj`，等价于每个头的输出各乘 `out_proj` 里属于自己的那一块，再相加。可解释性研究因此把每个头看成「从残差流读、往残差流写」的独立部件，内部又分两半：QK 决定看哪里，OV 决定搬什么。
- **分工从哪来**：没有人分配。所有头结构相同，区别只在随机初始化：起点不同 → 梯度不同 → 越走越远，叫对称性破缺（symmetry breaking）。初始化完全相同的头，梯度也完全相同，会永远一样（和 MLP 的神经元必须随机初始化同理）。推动分化的只有「预测下一个 token」这一个损失，是训练中自发涌现（emergence）的，不是设计的。
- **真实模型里确认过的几类头**：
  - 前一个 token 头 + 归纳头（induction head）：两者配合实现「[A][B] … [A] → [B]」的上下文照抄，在训练早期突然成形，同时上下文学习（in-context learning）能力跃升。**本仓库验证**：GPT-2 small 的 4.11 头几乎只看前一个 token（权重 0.99）；5.5、7.10、6.9、5.1、7.2 是归纳头（0.85 ~ 0.94），和 IOI 论文报告的 GPT-2 small 的头（前一个 token 头 4.11、2.2，归纳头 5.5、6.9）对得上。均值消融这 5 个归纳头，重复序列第二遍（本可以照抄）的损失从 0.196 升到 5.26；随机消融 5 个头只到 0.204。
  - 检索头（retrieval head）：长上下文里负责「大海捞针」，占全部头的不到 5%。
  - 位置头、句法头；GPT-2 small 的 IOI 回路里的重复 token 头、名字搬运头。
  - 「空转」的头：注意力压在第一个 token 上，叫注意力汇聚（attention sink）。softmax 必须和为 1，没事可做的头只能把权重停在一个无害的位置。**本仓库验证**：随机序列上 62 / 144 个头把一半以上的权重放在第一个 token，第 0 层平均 0.05，第 8 层 0.65。2025 年起的模型开始专门处理这个问题：Qwen3-Next 用门控注意力（gated attention），gpt-oss 给每个头加可学习的 sink，让头有「不输出」的选项。
- **边界**：多数头没有干净的单一角色，一个头常常一身多职（多义，polysemantic）；注意力图只说明「看了哪里」，不说明「搬了什么」。作用还看任务：上面 5 个归纳头在 the-verdict 上单独消融，损失变化都在 ±0.15% 以内。
- **冗余很普遍，但不等于多头没用**：剪枝（pruning）研究发现推理时能剪掉大量头，不少层剪到只剩 1 个头，损失也增加不多。但单独可删不等于一起可删，冗余的头互相兜底。**本仓库验证**：the-verdict 上 138 / 144 个头单独均值消融，损失变化都 < 0.5%；把单独影响最小的 108 个一起去掉，损失 3.895 → 4.919（随机 108 个是 5.148）。只有 2 个头单独影响 > 2%：0.1（+0.52）和 0.3（+0.11）。
- **训练和推理都要多头**：权重是按头训练的，推理必须同样算；训练完也不能把多个头合并成一个，因为每个头各做一次 softmax，是非线性的，h 张注意力图没法用 1 张代替（能合并的只有线性部分，比如每个头的 W_V 和 `out_proj` 里对应的那一块）。训练后减头都要再训练：结构化剪枝 + 蒸馏（distillation），如 NVIDIA 的 Minitron 把注意力头和 MLP 神经元一起剪；或者把多头模型的 K/V 头按组取平均，再用约原预训练 5% 的算力接着训，改造成 GQA（uptraining）。
- **业界的取舍：保留 Q 头，在 K/V 上省**：多查询注意力（multi-query attention, MQA，所有 Q 头共享 1 组 K/V）→ 分组查询注意力（grouped-query attention, GQA，Llama 3 全系、Qwen 等）→ 多头潜在注意力（multi-head latent attention, MLA，DeepSeek-V2 / V3，把 K/V 压成低秩的潜在向量）。动机是 KV cache：多种「查法」值得保留，被查的「资料库」在头之间高度重复（见 [注意力动画](../visualizations/attention-why.html) 第 6 幕第 6 步）。主流大模型仍然都是多头，没有回到单头。
- **要几个头：先定 `head_dim`，头数跟着宽度走**。`head_dim` 太小，每个头的 `q·k` 是秩不超过 `head_dim` 的双线性函数，能表达的注意力模式有限（低秩瓶颈，low-rank bottleneck）；太大则头少，又回到「只能取一种平均」；FlashAttention 一类 kernel 也针对 64 / 128 / 256 优化。实际配置（GPT-2 是本仓库加载的配置，最后两行读的是本机 oMLX 上模型的 `config.json`，其余是公开配置）：

| 模型 | 宽度 | Q 头 | KV 头 | `head_dim` | Q 总维度 |
| --- | --- | --- | --- | --- | --- |
| GPT-2 small | 768 | 12 | 12 | 64 | 768 |
| GPT-2 XL | 1600 | 25 | 25 | 64 | 1600 |
| GPT-3 175B | 12288 | 96 | 96 | 128 | 12288 |
| Llama 3 8B | 4096 | 32 | 8 | 128 | 4096 |
| Llama 3 70B | 8192 | 64 | 8 | 128 | 8192 |
| Inkling-2-Mini | 2304 | 24 | 8 | 128 | **3072** |
| Qwen4-35B-A3B | 2048 | 16 | 2 | 256 | **4096** |

- 从表里看：
  - `head_dim` 基本固定：早期 64，现在主流 128，也有 256，不会每个模型单独调。
  - 头数 × `head_dim` 不一定等于宽度：最后两行的 `q_proj` 先把维度升上去，`o_proj` 再降回宽度。书里要求 `d_out` 能被 `num_heads` 整除（`src/llm_lab/ch03.py` 沿用），是 GPT-2 一代的惯例，不是硬性规定。
  - KV 头很少：Llama 3 全系是 8 个，一是 KV cache 的内存预算，二是 8 卡张量并行（tensor parallelism）时每张卡正好放一组 K/V。
  - Qwen4-35B-A3B 的 40 层里只有 10 层是 softmax 注意力，其余 30 层是线性注意力（linear attention），也是多头的（16 个 key 头、32 个 value 头）；配置里有 `output_gate_type: sigmoid`，即注意力输出加门控。
- **这个超参数不敏感**：缩放定律（scaling laws）研究发现，参数量固定时，层数、宽度、每个头的维度这些「形状」参数在很宽的范围内对损失影响都很小。自己从零训：`head_dim` 取 64，头数 = 宽度 ÷ 64（384 维 → 6 头，nanoGPT 的莎士比亚字符级配置就是 6 层 6 头 384 维；768 维 → 12 头）；在乎推理速度或长上下文就加 GQA，KV 头取 Q 头的 1/4 ~ 1/8。用现成模型则不能改头数，除非重新训练。
- 延伸阅读：[Vaswani et al. 2017 *Attention Is All You Need*](https://arxiv.org/abs/1706.03762)（3.2.2 节和表 3 的消融）；[Elhage et al. 2021 *A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)（每个头是独立部件、QK / OV）；[Olsson et al. 2022 *In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)；[Wang et al. 2022 *Interpretability in the Wild*](https://arxiv.org/abs/2211.00593)（GPT-2 small 的 IOI 回路）；[Wu et al. 2024 *Retrieval Head Mechanistically Explains Long-Context Factuality*](https://arxiv.org/abs/2404.15574)；[Xiao et al. 2023 *Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453)；[Michel et al. 2019 *Are Sixteen Heads Really Better than One?*](https://arxiv.org/abs/1905.10650)；[Voita et al. 2019 *Analyzing Multi-Head Self-Attention*](https://arxiv.org/abs/1905.09418)；[Bhojanapalli et al. 2020 *Low-Rank Bottleneck in Multi-head Attention Models*](https://arxiv.org/abs/2002.07028)；[Kaplan et al. 2020 *Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361)；[Shazeer 2019（MQA）](https://arxiv.org/abs/1911.02150)；[Ainslie et al. 2023（GQA）](https://arxiv.org/abs/2305.13245)；[DeepSeek-V2 技术报告（MLA）](https://arxiv.org/abs/2405.04434)。

**沉淀到 `src/llm_lab/ch03.py`**

- 后面的章节直接 `from llm_lab.ch03 import MultiHeadAttention`（ch04 的 Transformer block 用它）。收了四个类：`SelfAttention`、`CausalAttention`、`MultiHeadAttentionWrapper`、`MultiHeadAttention`。notebook 里的 `SelfAttention_v1` 只用来演示 `nn.Parameter`，被 v2 取代，没有收；v2 改名为 `SelfAttention`。
- 和 notebook、书里的写法有两处有意的不同：① `SelfAttention` 用 `transpose(-2, -1)` 代替 `.T`，所以 `(n, d_in)` 和 `(b, n, d_in)` 都能处理（步骤 4 的 4.7）；② `MultiHeadAttention` 用 `ValueError` 代替 `assert` 检查 `d_out` 能否被 `num_heads` 整除（`python -O` 会去掉 `assert`）。其余与 notebook 一致，包括参数登记顺序（先 query、key、value），这决定了同一个随机种子能不能复现书里的数字。
- 对照测试 `tests/test_ch03.py`，三类：① 和 PyTorch 内置等价：`SelfAttention`（2 维和 batch）、`CausalAttention`（`is_causal=True`）、`MultiHeadAttention`（`nn.MultiheadAttention`，头数 1 / 2 / 4，带不带 qkv 偏置；以及 SDPA 的 4 维输入）；② 性质：因果性（改最后一个词，前面位置输出逐位不变）、短序列等于长序列的前缀、掩码是 buffer 不是参数、dropout 只在 train 模式生效、拆头版等于并排版、`d_out` 不能被 `num_heads` 整除时报错、GPT-2 small / XL 的参数量；③ 书里公布的数值（`SelfAttention` 种子 789、`MultiHeadAttentionWrapper` 种子 123）。
- 用「变异」检验测试本身：故意把实现改错 10 种（不缩放、`diagonal=0`、`SelfAttention` 用 `.T`、合并头漏掉 `transpose`、缩放用 `d_out`、不加掩码、去掉 `out_proj`、`Wrapper` 用普通 list、掩码写成普通属性、Q / K 的初始化顺序对调），看测试能不能发现。第一轮漏了「`Wrapper` 用普通 list」：测试都在直接访问 `wrapper.heads`，没人检查参数有没有被登记，补了 `test_multi_head_attention_wrapper_registers_every_head` 之后 10 / 10 都能抓到。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-11-28 | 步骤 1：以 `journey`（第 2 个词）为 query，6 个词的 3 维向量 | 注意力分数 `[0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865]`；softmax 权重 `[0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581]`；上下文向量 `[0.4419, 0.6515, 0.5683]`，均与官方 notebook 一致 |
| 2026-11-28 | 步骤 1：朴素 softmax vs `torch.softmax` | 小数值上结果相同；输入 `[1000, 1001, 1002]` 时朴素版得到 `nan`，`torch.softmax` 得到 `[0.0900, 0.2447, 0.6652]` |
| 2026-11-28 | 步骤 1：分数乘以 0.1 / 1 / 10 / 100 再做 softmax | 最大权重（`journey`）依次是 0.173 / 0.238 / 0.542 / 0.877，分数越大权重越集中 |
| 2026-11-28 | 步骤 2：`inputs @ inputs.T` 与两层循环算 6×6 分数矩阵 | 结果一致；第 2 行等于步骤 1 的 `attn_scores_2`；矩阵对称；对角线（长度²）：`journey` 1.4950 最大，`with` 0.4937 最小 |
| 2026-11-28 | 步骤 2：`softmax(dim=-1)` vs `dim=0` | `dim=-1`：每行和为 1；`dim=0`：每行的和是 0.92 / 1.30 / 1.28 / 0.80 / 0.75 / 0.95，每列的和才是 1，不报错但结果错 |
| 2026-11-28 | 步骤 2：`attn_weights @ inputs` 得到 6×3 的上下文向量 | 与官方 notebook 一致；第 2 行 `[0.4419, 0.6515, 0.5683]` 等于步骤 1 的结果 |
| 2026-11-28 | 步骤 2：每个词最关注谁 | `Your` 最关注自己（0.210）；其余 5 个词最关注 `journey`（4 个）或 `starts`（`one`，0.197 对 0.196）；query=`with` 时 `journey` 0.207、`starts` 0.205 |
| 2026-11-28 | 步骤 2：分数矩阵的规模 | 6 / 256 / 1024 / 8192 个词：36 / 65,536 / 1,048,576 / 67,108,864 个数，随词数平方增长 |
| 2026-11-29 | 步骤 3：`manual_seed(123)` 下 `journey` 的 q·k 分数、权重、上下文向量 | 分数 `[1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440]`，排序与步骤 1 的 x·x 完全相同；除以 √2 后权重 `[0.1500, 0.2264, 0.2199, 0.1311, 0.0906, 0.1820]`（不缩放时最大 0.2507、最小 0.0687）；上下文向量 `[0.3061, 0.8210]`，均与官方 notebook 一致 |
| 2026-11-29 | 步骤 3：随机 q、k 在 d = 4 / 64 / 1024 / 4096 下的点积标准差、最大权重、梯度 | `std(q·k)` = 1.98 / 8.01 / 31.90 / 64.18 ≈ √d；不缩放：最大权重 0.580 / 0.887 / 0.971 / 0.985，梯度 0.404 / 0.150 / 0.041 / 0.021；缩放后：最大权重 0.40–0.42，梯度 0.44–0.46，与 d 基本无关 |
| 2026-11-29 | 步骤 3：所有词的 `Q @ K.T`（6×6）与上下文向量（6×2） | 不对称：`Your` 看 `journey` 1.3545，`journey` 看 `Your` 1.2705；第 2 行与单个 query 的结果一致；6×2 上下文向量与官方 `SelfAttention_v1` 的输出一致 |
| 2026-11-29 | 步骤 3：随机种子 0–4，每个词最关注谁 | `torch.rand`（全是正数）：所有种子、所有词最关注的都是 `journey`；`torch.randn`：随种子变化（`step` / `one` 为主），同一种子下多数词看向同一个词。随机权重的注意力没有语义 |
| 2026-11-30 | 步骤 4：`SelfAttention_v1`（seed 123） | 输出与步骤 3 手写版、官方 notebook 一致；18 个参数；步骤 3 的 `W_query` 是普通张量（`requires_grad=False`），忘了 `nn.Parameter` 的版本登记 0 个参数 |
| 2026-11-30 | 步骤 4：`SelfAttention_v2`（seed 789）与两种初始化 | 输出 `[-0.0739, 0.0713] …` 与官方一致，各行几乎相同。权重：v1 为 0.0740 ~ 0.8665（均值 0.3768），v2 为 -0.5105 ~ 0.5191（均值 0.0248）；v2 的分数 -0.0511 ~ 0.4656，权重 0.148 ~ 0.204（接近均匀的 0.1667） |
| 2026-11-30 | 步骤 4：把 v2 的权重转置抄入 v1；对照 `F.scaled_dot_product_attention` | 抄入后 v1 与 v2 输出一致；SDPA 与 v2 输出一致（`allclose`，`atol=1e-6`） |
| 2026-11-30 | 步骤 4：玩具训练，Adam、`lr=0.05`、200 步，损失 `-log(w[one, step])` | 损失 1.8422 → 0.0022；`w[one, step]` 0.1585 → 0.9978；所有词对 `step` 的权重都 ≥ 0.9978（共享权重，一格监督带偏了所有词） |
| 2026-11-30 | 步骤 4：输入 `(3, 6, 3)` 的 batch | `keys` 为 `(3, 6, 2)`，`keys.T` 变成 `(2, 6, 3)`，`sa_v2(batch)` 报 `RuntimeError`；改用 `transpose(-2, -1)` 得到 `(3, 6, 6)` 的分数 |
| 2026-11-30 | 步骤 5：不加掩码，只改最后一个词 `step` 的向量 | 每个位置的输出都变了（变化量 0.1606 ~ 0.1641），包括第一个词 `Your`：后面的词泄露给了前面 |
| 2026-11-30 | 步骤 5：做法 A（`tril` + 重新归一化）vs 做法 B（`-inf` + softmax） | 两者的 6×6 权重 `allclose`；第 1 行 `[1, 0, …]`，第 2 行 `[0.5517, 0.4483, 0, …]`，最后一行与无掩码时相同；乘掩码后行和为 0.1921 / 0.3700 / 0.5357 / 0.6775 / 0.8415 / 1.0000；第 1 个词的上下文向量 == 它自己的 value |
| 2026-11-30 | 步骤 5：`keepdim` 忘了写；`diagonal=0` | 忘了 `keepdim=True`：不报错，行和变成 1.0000 / 1.5108 / 1.8183 / 1.9665 / 2.1468 / 2.3458；`diagonal=0`：第 1 行全是 `nan`，其余行和仍为 1 |
| 2026-11-30 | 步骤 5：`manual_seed(123)` 下 `Dropout(0.5)` 作用于 6×6 全 1 | 取值只有 0 和 2.0，15 / 36 个元素被置 0（41.7%，不是正好一半）；对因果权重做 dropout 10000 次，每行的和平均 0.9950 ~ 1.0050，期望保持为 1；`eval()` 后恒等 |
| 2026-11-30 | 步骤 5：`CausalAttention`（抄入 `sa_v2` 的权重，`dropout=0`）输入 `(2, 6, 3)` | 输出 `(2, 6, 2)`，与做法 B 手算一致；`parameters()` 只有 3 个 `weight`，`buffers()` 有 `mask`，`state_dict()` 的键含 `mask`；与 `F.scaled_dot_product_attention(..., is_causal=True)` 一致（`atol=1e-6`） |
| 2026-11-30 | 步骤 5：因果性验证与 train / eval | 只改最后一个词：前 5 个位置变化量 0.000000，`step` 变化 0.161579；只输入前 4 个词，输出等于完整输出的前 4 个位置；`dropout=0.5` 时 train 模式两次调用结果不同，`eval()` 后相同且等于无 dropout 的版本 |
| 2026-11-30 | 步骤 6：`MultiHeadAttentionWrapper`（`manual_seed(123)`，2 个头，每头 `d_out=2`）输入 `(2, 6, 3)` | 输出 `(2, 6, 4)`，与官方 notebook 一致（第 1 行 `[-0.4519, 0.2216, 0.4772, 0.1063]`）；36 个参数 |
| 2026-11-30 | 步骤 6：拆头小例子（`arange(16)`，2 个词 × 8 通道，2 个头） | 头 0 拿到每个词的前 4 个通道，头 1 拿后 4 个；`transpose` 后不连续，直接 `view` 报错；`contiguous().view` 与 `reshape` 都能还原；漏掉 `transpose` 直接 `view` 不报错，词 0 变成 `[0, 1, 2, 3, 8, 9, 10, 11]` |
| 2026-11-30 | 步骤 6：`MultiHeadAttention`（`d_out=4`，2 个头）形状走一遍 | `(2,6,4)` → `(2,6,2,2)` → `(2,2,6,2)` → 分数 `(2,2,6,6)` → `(2,2,6,2)` → `(2,6,4)`；56 个参数 = 36 + `out_proj` 的 20；把并排版的权重按行摞进来（`out_proj` 设为恒等）后输出一致 |
| 2026-11-30 | 步骤 6：对照 `nn.MultiheadAttention` 与 SDPA 的 4 维输入 | `in_proj_weight` 形状 `(12, 4)`；两者与手写 `MultiHeadAttention` 的输出均一致（`atol=1e-6`） |
| 2026-11-30 | 步骤 6：多头之后的因果性 | 只改最后一个词，前 5 个位置变化 0.000000，最后一个位置 0.257128 |
| 2026-11-30 | 步骤 6：GPT-2 规模 | small（768 维、12 头）与 XL（1600 维、25 头）的 `head_dim` 都是 64；单层注意力参数 2,360,064 / 10,241,600；small 的分数矩阵 12 × 1024 × 1024 = 12,582,912 个数 |
| 2026-12-06 | 步骤 6 补充：GPT-2 small（OpenAI 权重）的 144 个头，8 条 50 个随机 token 原样重复两遍（`scripts/attention_heads_probe.py`，CPU） | 每个位置的平均损失：第一遍 12.302，第二遍 0.196（能照抄）。前一个 token 头：4.11（0.99）、3.7（0.54）、6.8（0.51）、2.2（0.49）；归纳头：5.5（0.94）、7.10（0.92）、6.9（0.92）、5.1（0.91）、7.2（0.85）。62 / 144 个头放在第一个 token 上的平均权重 > 0.5，各层平均从第 0 层 0.05 升到第 8 层 0.65。均值消融这 5 个归纳头：第二遍损失 0.196 → 5.258；随机 5 个头：0.204 |
| 2026-12-06 | 步骤 6 补充：同一模型，the-verdict 前 1028 个 token（4 段 × 257），均值消融 | 基线损失 3.8947；逐个消融：138 / 144 个头变化 < 0.5%，> 2% 的只有 0.1（+0.52）、0.3（+0.11）；上面 5 个归纳头 +0.14% / −0.04% / +0.04% / +0.07% / −0.03%，4.11 +0.21%。同时消融单独影响最小的 36 / 72 / 108 个头：3.873 / 4.135 / 4.919；随机同样多：4.176 / 4.440 / 5.148 |
| 2026-11-30 | 步骤 6：并排版 vs 拆头版耗时（CPU，中位数） | `batch=4, n=256, d=768, 12 头`：6.15 ms vs 5.60 ms；`batch=2, n=128, d=256, 8 头`：0.71 ms vs 0.41 ms。同一量级，随机器和运行而变，不是「快很多」的证据 |
| 2026-11-30 | 沉淀：`tests/test_ch03.py` 对照 PyTorch 内置 | 26 个测试全部通过（含原有 5 个环境测试，共 31 个）；`ruff check` 与 `ruff format --check` 无问题 |
| 2026-11-30 | 沉淀：对 `ch03.py` 做 10 种变异，看测试能不能抓到 | 第一轮抓到 9 / 10，漏掉「`MultiHeadAttentionWrapper` 用普通 list 代替 `nn.ModuleList`」；补一个检查参数登记的测试后，10 / 10 全部抓到 |

## 疑问
