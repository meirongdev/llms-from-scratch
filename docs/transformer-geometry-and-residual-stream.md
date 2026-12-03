# Transformer 几何直觉与残差流

> 对应 3Blue1Brown：Ch5 *Transformers, the tech behind LLMs*、Ch6 *Attention in transformers, step-by-step*、Ch7 *How might LLMs store facts?*。
> 配合本仓库：[ch02](../ch02/README.md)、[ch03](../ch03/README.md)、[ch04](../ch04/README.md)、[appendix-E](../appendix-E/README.md) 阅读。

## 1. Embedding 空间：方向即语义

在 [ch02](../ch02/README.md) 步骤 6 中，我们看到 `nn.Embedding(vocab, dim)` 在代码上等价于「按 token ID 取表的一行」。3Blue1Brown 第 5 集强调了它的高维几何含义：

- **向量空间中的方向代表概念**：词嵌入不只是把词变成「彼此靠近的点」，更重要的是**向量之间的方向差承载着语义或语法关系**（经典例子：$\vec{\text{King}} - \vec{\text{Man}} + \vec{\text{Woman}} \approx \vec{\text{Queen}}$，或单复数、国家与首都的平行方向）。
- 这对应了 [ch02](../ch02/README.md) 步骤 6.8 对真实 GPT-2 `wte` 表的实测：`king` 的最近邻是 `kings`、`King`、`queen`、`prince`；`Paris` 的最近邻是 `France`、`French`、`London`；而随机初始化的向量则毫无关系。

### Unembedding（`out_head`）的几何意义

模型最后一步把 `final_norm` 输出的 `d` 维向量映射成 `vocab_size` 个 logits，实际上就是**拿最后一个位置更新后的向量，和词表里每个候选词的向量做点积**。

- 哪个词的方向和当前最终向量对齐得最好，点积就最大，softmax 后概率就最高。
- 这也从几何上解释了 [ch04](../ch04/README.md) 步骤 6 提到的 **weight tying**（`out_head.weight = tok_emb.weight`）：既然模型自始至终都在同一个高维语义空间里旋转、搬运和叠加向量，那么入口处的词表方向和出口处用来匹配的词表方向完全可以是同一张表。

## 2. 残差流（Residual Stream）心智模型

[ch04](../ch04/README.md) 步骤 4–5 从训练稳定性出发，得出了 `TransformerBlock` 的 Pre-LN 结构：

```text
x = x + Dropout(att(norm1(x)))
x = x + Dropout(ff(norm2(x)))
```

3Blue1Brown 给出了理解这套结构的统一心智模型——**残差流（Residual Stream）**：

- 不要把 Transformer 想象成「一层把数据彻底改造成另一层的新表示」，而要把贯穿全程的 `(b, n, emb_dim)` 张量看作一条**共享的信息高速公路（或公共草稿纸）**。
- 每个位置在刚进入网络时，上面只写着「我是哪个词 + 我在哪个位置」（`tok_emb + pos_emb`）。
- 每一个注意力子层和前馈子层，都是从这条流里**读出**当前信息，算出一份**补充修正量（$\Delta$）**，然后用 `+` **加回**到流里，原来的信息不会被擦除。
- 越往后的层，残差流里累积的上下文和语义属性就越丰富；到最后一层时，最后一个位置上的向量已经汇聚了前面所有 token 通过多轮读写汇总出的全部线索，所以 [ch06](../ch06/README.md) 的分类头只读取最后一个位置就能做判断。

## 3. 注意力机制：消歧、搬运与 Value 的低秩瓶颈

### 为什么静态 Embedding 不够：上下文消歧与特征搬运

在进注意力之前，同一个词（如 `bank`）在任何句子里对应的初始向量完全一样，无法区分「河岸（river bank）」还是「银行（financial bank）」。注意力的任务就是**根据上下文修改向量**：

- 3Blue1Brown 举的直观例子：`a fluffy blue creature`——形容词 `fluffy`、`blue` 通过注意力向名词 `creature` 的向量里写入「毛茸茸」「蓝色」的特征方向；而名词反过来用自己的 Query 去匹配修饰自己的形容词 Key，把对应 Value 加进自己的残差流中。
- 在工程代码里（[ch03](../ch03/README.md)），这就是 `softmax(Q Kᵀ / √d_k) V` 所做的事：Query 是「我在找什么修饰/指代关系」，Key 是「我能回应什么标签」，Value 是「如果我被选中，往对方残差流里写入什么增量」。

### $W_V + W_{\text{out}}$ 构成的低秩投影（与附录 E 的 LoRA 呼应）

在 [ch03](../ch03/README.md) 步骤 6 中，多头注意力把 `emb_dim` 拆成 `num_heads` 个更小的 `head_dim`（例如 GPT-2 small 是 768 维拆成 12 个 64 维头），最后所有头拼接后再过一层 `out_proj`。

3Blue1Brown 第 6 集指出了这一设计的线性代数本质：

- 对单个注意力头来说，它先用 $W_V$（`emb_dim → head_dim`）把巨大的嵌入向量**压低维度（Down-projection）**，完成加权混合后，再通过 `out_proj` 对应的切片（`head_dim → emb_dim`）**升维映射回残差流（Up-projection）**。
- 两步合起来等效于一个 `(emb_dim, emb_dim)` 的大矩阵 $W_V^{\text{full}} = W_{\text{up}} W_{\text{down}}$，但它的**秩（rank）至多只有 `head_dim`**！
- 这样做既把参数量和计算量从 $d^2$ 降到了 $2 \cdot d \cdot d_{\text{head}}$，也和 [appendix-E](../appendix-E/README.md) 里用 `A · B`（rank $r$）近似权重更新的 **LoRA** 在数学形式上完全同源。

### Self-Attention vs Cross-Attention

本仓库只实现了 GPT 用的因果自注意力（Self-Attention）。3Blue1Brown 在第 6 集结尾顺带区分了另一种常见变体：

| 类型 | Q 来自哪里 | K / V 来自哪里 | 常见用途 |
| --- | --- | --- | --- |
| **Self-Attention（自注意力）** | 同一条输入序列 | 同一条输入序列 | GPT 这类自回归语言模型 |
| **Cross-Attention（交叉注意力）** | 目标序列（如正在生成的译文） | 另一条序列（如源语言句子或图像特征） | 机器翻译（Encoder-Decoder）、多模态模型 |

## 4. 前馈网络（MLP / FFN）如何存储事实：键值记忆与 AND 门

在 [ch04](../ch04/README.md) 步骤 3 的实测中，我们发现单个 `TransformerBlock` 里 `FeedForward`（`Linear(d → 4d)` → `GELU` → `Linear(4d → d)`）占了 **66.65%** 的参数（4,722,432 vs 注意力的 2,360,064），而且它**逐 token 独立计算**，token 之间完全不交流。

为什么不互相交流的模块要占三分之二的参数？3Blue1Brown 第 7 集给出了解释：

- **分工**：**Attention 负责在 token 之间搬运信息**；**MLP（FFN）是模型存放世界知识与事实记忆的主仓库**。
- **把 MLP 看成「键值记忆（Key-Value Memory）」**：
  1. **第一层（上投影 `d → 4d` + 偏置 + 激活函数）充当模式检测器 / 逻辑 AND 门**：以 `"Michael Jordan plays the sport of ..."` 为例，经过前几层的注意力，最后一个位置的残差流里同时包含了 `"Michael"` 和 `"Jordan"` 两个特征方向。上投影矩阵中的某一行同时对齐这两个方向，再配上负偏置（阈值）：**只有当「Michael」和「Jordan」同时出现时**，点积加上偏置才大于 0，穿过 ReLU/GELU 激活函数「亮起」（逻辑 AND 门）。如果只出现其中之一，则被激活函数挡在 0 附近。
  2. **第二层（下投影 `4d → d`）充当记忆读取**：当上面那个神经元被触发后，下投影矩阵对应的那一列向量就被按激活强度乘上去，**往残差流里写入 `"basketball"` 相关的方向**。

## 5. 高维空间几何与叠加（Superposition）

一个自然的问题是：即便 MLP 中间层有 $4d$ 维，大语言模型要记的事实和概念也远远超过神经元的个数，维度够用吗？

3Blue1Brown 第 7 集用高维空间几何解释了这一点：

- **Johnson-Lindenstrauss 引理的直觉**：在二维平面里，只能放 2 个互相垂直的向量；在三维空间里只能放 3 个。但如果允许向量之间「**几乎垂直**」（比如夹角在 $89^\circ \sim 91^\circ$ 之间，点积接近 0 而不必严格等于 0），在 $d$ 维空间里能塞下的「几乎正交方向」数量会随着 $d$ **呈指数级增长**（远超 $d$ 本身）。
- **叠加（Superposition）**：模型利用高维空间的这种「宽裕」，把远远多于维度的概念打包进同一个向量空间里。代价是单个神经元不再只对应一个单一语义，而是同时参与多个不相关概念的编码（即**多义神经元，polysemanticity**），依靠整个向量的组合方向和激活阈值把微小的干扰压下去。
