# Ch02 · 处理文本数据（Working with Text Data）

## 参考

- [ch02.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
- [dataloader.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/dataloader.ipynb)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch02.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch02.py)
- 本章全部材料（含 bonus）：[ch02](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02)
- 现代实现对照：`tiktoken.get_encoding("gpt2")`；HF `tokenizers` / `transformers.AutoTokenizer`（同一套 GPT-2 BPE）。

## 本章内容

分词 → token ID → BPE（tiktoken）→ 滑动窗口采样 `GPTDatasetV1` / `create_dataloader_v1` → token embedding + 位置 embedding。数据：`the-verdict.txt`。

## 前置知识与学习材料

步骤 1–4 只用到 Python 的字符串、正则和字典。**步骤 5–6 开始依赖 PyTorch 基础**（张量与形状、`Dataset` / `DataLoader`、`nn.Embedding`），并且第一次出现「下一个 token 预测」这个训练目标。觉得难，多半是这些基础没铺好，不是 NLP 概念本身难。

### 哪里难，缺什么，怎么补

| 难点 | 缺的基础 | 补法 |
| --- | --- | --- |
| 步骤 5：`x` 为什么是 `(8, 4)`，`torch.stack` 在做什么 | 张量与形状 | [Appendix A](../appendix-A/README.md) 的 A.2 Understanding tensors |
| 步骤 5：`Dataset` 和 `DataLoader` 各管什么 | PyTorch 数据加载 | Appendix A 的 A.6；PyTorch 官方教程 [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) |
| 步骤 5：`y` 比 `x` 错开一位（`y[j]` 是 `x[j]` 的下一个 token），一个窗口是 `L` 个任务；随机采样 vs 顺序分区 | 语言模型的训练目标 | d2l 中文教程 [8.3 语言模型](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-model.html)，其中 8.3.3「划分序列数据」讲窗口、目标右移一位、每个窗口 `T` 个预测目标，以及训练和验证的窗口重叠会泄漏数据 |
| 步骤 6：embedding 为什么等于取行、等于 one-hot 乘矩阵 | 矩阵乘法 | 3Blue1Brown [神经网络系列](https://www.3blue1brown.com/topics/neural-networks) 第 5 集 *Transformers, the tech behind LLMs*（有 token 与高维语义空间的可视化）；文字归档见 [Transformer 几何直觉与残差流](../docs/transformer-geometry-and-residual-stream.md) |
| 步骤 6：词向量「相近」是什么意思 | 向量相似度的直觉 | Jay Alammar [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) |
| 步骤 6.4：只有出现过的行有梯度 | 反向传播 | Appendix A 的 A.4 Automatic differentiation made easy |
| 步骤 6：`nn.Embedding` 的参数和用法 | 官方文档 | [`torch.nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) |

### 推荐的学习路径

1. **Appendix A 的 A.2、A.4、A.6**（不必通读）。
2. **Andrej Karpathy 的 [Zero to Hero](https://karpathy.ai/zero-to-hero.html) 里《Let's build GPT》的前半段**：讲怎么把文本切成 `x` 和错开一位的 `y`、怎么组 batch、`nn.Embedding`、位置 embedding，和本章步骤 5–6 的内容对应，边写边讲，比读文字容易进入状态。
3. 回头做步骤 5–6 时，先看下面的「最小核心」，再把 notebook 里步骤 4 与步骤 5 之间的「补充 · 零基础版」从头跑一遍：用 9 个 token 的玩具序列（`the cat sat on the mat the cat ran`），把切窗口、`Dataset` / `DataLoader`、查 embedding 表、加位置 embedding 每一步的中间结果都打印出来，可以直接对着数。

### 最小核心：两个例子就能抓住步骤 5–6

**步骤 5：** 序列 `[a b c d e f g h i]`，`max_length=4`、`stride=4`：

```
x1 = [a b c d]   y1 = [b c d e]      ← y[j] 就是 x[j] 的下一个 token
x2 = [e f g h]   y2 = [f g h i]
```

一个 `x` 里藏着 4 个预测任务：`a→b`，`a b→c`，`a b c→d`，`a b c d→e`。`stride` 的取舍、`unfold` 对照，都是在这个例子上加参数。

**是「左移」还是「右移」？** 同一件事的两种看法：把 `x`、`y` 上下对齐写，`y[j] = x[j+1]`，内容向**左**挪了一格；但在原序列里，`y` 的窗口比 `x` 的窗口靠后一位，是向**右**错开的。所以文档统一说「错开一位」，不再用左或右。

**步骤 6：** `nn.Embedding(6, 3)` 就是一张 6 行 3 列的表。

```
ID 0 → [ 0.34, -0.18, -0.17]
ID 1 → [ 0.92,  1.58,  1.30]
ID 2 → [ 1.28, -0.20, -0.16]
ID 3 → [-0.40,  0.97, -1.15]    ← 输入 ID 3，就取这一行
...
```

前向计算只是「按 ID 取行」；训练是在不断修改这张表里的数。位置 embedding 是另一张表，按位置 0, 1, 2… 取行，再和 token 的行相加。

### 可以先跳过的小节

- **6.4（梯度）**：学完 Appendix A 的 A.4 再回头看。
- **6.7（用自注意力演示位置 embedding）**：用到 ch03 的内容，学完 ch03 再回来会清晰得多。
- **5.7（`unfold` 对照）**：只是验证手写版本对不对。
- **6.8（读取真实 GPT-2 的 embedding）**：是对「embedding 是训练出来的」的验证，主线可以不看。

### 数学知识点

**ch02 本身用到的数学很少**：主线只需要小学到初中水平的算术，加上「向量和矩阵是什么」。书里的 ch02 几乎没有公式。真正拉高要求的，是 notebook 里**额外加的几个实验**（梯度、余弦相似度、RoPE），它们在下面第二张表里，可以先跳过。以下是扫描 notebook 实际用到的运算后整理的。

#### 主线必需（前 6 项就够读完 ch02）

| # | 知识点 | 学到什么程度就够 | 用在哪里 |
| --- | --- | --- | --- |
| 1 | 比例与百分比 | 会算「部分占整体的几成」、平均每个 token 对应几个字符 | 步骤 1（字符数 ÷ token 数）、步骤 3（未知词占 12.7%）、步骤 4（13.0% vs 0） |
| 2 | 计数与频率分布 | 知道「统计每个东西出现几次」，并理解长尾：少数东西很常见，大多数只出现一两次 | 步骤 1（62% 的 token 只出现一次）、步骤 4（BPE 统计相邻对出现的次数） |
| 3 | 下标与区间运算 | 会读 `[i, i+L)` 这种区间；会算向上取整 `ceil((N−L)/stride)` | 步骤 5（滑动窗口的起点 `range(0, N−L, stride)`、样本数公式） |
| 4 | 向量与矩阵是什么 | 向量 = 一排数；矩阵 = 一张表；知道 `(行, 列)` 的形状写法，会数元素个数 | 步骤 6（embedding 表是 `词表大小 × 维度` 的矩阵；参数量 = 行数 × 列数，如 50257 × 256 = 12,865,792） |
| 5 | 向量相加与广播 | 形状相同的向量逐个元素相加；一个 `(4, 256)` 可以「复制」后加到 `(8, 4, 256)` 的每个样本上 | 步骤 6（token embedding + 位置 embedding） |
| 6 | one-hot 与矩阵乘法 | 会算矩阵乘法的形状（`(2,3) @ (3,4) → (2,4)`）；知道 one-hot 向量乘矩阵，等于**取出矩阵的某一行** | 步骤 6.3（embedding 等价于 one-hot 乘矩阵） |

#### 对应「可以先跳过的小节」，需要时再学

| # | 知识点 | 程度 | 用在哪里 |
| --- | --- | --- | --- |
| 7 | 点积与余弦相似度 | 点积 = 对应相乘再相加；余弦相似度 = 点积除以两个向量的长度，只看方向 | 步骤 6.8（最近邻）、零基础版 B5 |
| 8 | 导数与梯度（直觉） | 只需知道「梯度表示每个参数对损失的影响；没参与计算的参数，梯度为 0」 | 步骤 6.4 |
| 9 | softmax、开方缩放 | 知道 softmax 把一组数变成和为 1 的权重 | 步骤 6.7 的自注意力预告，ch03 正式学 |
| 10 | 三角函数与旋转 | `sin`、`cos`、弧度；一个点绕原点转一个角度 | 零基础版 B5（RoPE），纯预告，学完 ch03 再回来看 |
| 11 | 随机初始化与正态分布 | 知道 `nn.Embedding` 一开始填的是随机数（默认从标准正态分布抽取），训练才让它有意义 | 步骤 6.1、6.8 |
| 12 | 浮点精度 | 知道 float32 有舍入误差，比较两个数要用 `allclose` 而不是 `==` | 全篇的 `torch.allclose`；B5 里改用 float64 |

#### 不需要

概率论与统计推断、积分、特征值与矩阵分解、信息论（熵和交叉熵要到 ch05 才用）。

#### 自测：数学够用吗

1. 5145 个 token，`max_length = 4`，`stride = 4`，窗口起点是 `range(0, 5145 − 4, 4)`，一共有多少个窗口？
2. 词表 50257、向量 256 维的 embedding 表，有多少个参数？
3. 一个 4 维 one-hot 向量 `[0, 0, 1, 0]`，乘以一个 `4 × 3` 的矩阵，得到什么？
4. `(8, 4, 256)` 的张量加上 `(4, 256)` 的张量，结果是什么形状？
5. `[1, 2, 3]` 和 `[4, 5, 6]` 的点积是多少？

<details>
<summary>参考答案</summary>

1. `ceil(5141 / 4) = 1286` 个，和步骤 5.5 表里 `stride=4` 的样本数一致。
2. 50257 × 256 = 12,865,792，和步骤 6.6 打印的一致。
3. 矩阵的**第 3 行**（一个 3 维向量）。
4. `(8, 4, 256)`，`(4, 256)` 沿第一个维度广播。
5. 1×4 + 2×5 + 3×6 = 32。

</details>

答对前 4 题，就足够做完 ch02 的主线；第 5 题和第 7–12 项，到 ch03 之前补上即可。

## 数据准备

`the-verdict.txt` 下载自[官方仓库](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/01_main-chapter-code)，放在 `data/`（不进 git，20,479 字节）：

```bash
curl -L -o data/the-verdict.txt \
  https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt
```

## 进度

实验都在 [ch02.ipynb](ch02.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · 读文本与正则分词（书 2.1–2.2）
- [x] 步骤 2 · 词表与 encode / decode（2.3）
- [x] 步骤 3 · 特殊 token（2.4）
- [x] 步骤 4 · BPE / tiktoken（2.5）
- [x] 补充 · 零基础版：用 9 个 token 走通步骤 5–6（在 notebook 的步骤 4 与步骤 5 之间）
- [x] 步骤 5 · 滑动窗口 + DataLoader（2.6）
- [x] 步骤 6 · token / 位置 embedding（2.7–2.8）

ch02 的实验全部完成。稳定的代码已经沉淀：`src/llm_lab/ch02.py`（`GPTDatasetV1`、`create_dataloader_v1`）+ 对照测试 `tests/test_ch02.py`，见下面「笔记」末尾的「沉淀」一节。

## 笔记

**步骤 1 · 分词**

- 分词是流水线第一步：文本 → token → ID → embedding。
- `re.split` 的正则外层加**捕获括号**，分隔符（标点）才会留在结果里；结果里会有空串，用 `t.strip()` 一并过滤。
- token 数远少于字符数，后面的成本都按 token 算。
- 词频是长尾分布：这篇文本里 62% 的 token 只出现一次，所以「没见过的词怎么办」是后面几步的核心问题。
- 去空白、转小写没有对错，只有取舍：去空白会让 Python 缩进的语义丢失，转小写会丢掉句首和专有名词的信息。

**步骤 2 · 词表与 encode / decode**

- 词表 = 排序去重后的 token → ID 字典；tokenizer = 词表 + `encode` + `decode`，封装成类。排序只为结果可复现，没有语言学含义。
- 词表一变，同一个 ID 就指向另一个词，所以训练和推理必须共用同一个 tokenizer，保存模型时词表要一起存。
- ID 的数值没有语义，语义由后面的 embedding 学出来。
- encode 丢了空白，所以 decode 只能猜：token 级别可以往返（ID 序列一致），字符级别不行（`It's` 变成 `It' s`）。
- 词表外的词（如 `Hello`）直接 `KeyError`，这是步骤 3 和步骤 4（BPE）要解决的问题。

**步骤 3 · 特殊 token**

- `<|unk|>` 让 `encode` 不再崩溃，但有损：所有未知词变成同一个 ID，原词找不回来。它也不罕见：前 80% 建词表、后 20% 里有 12.7% 的 token 是未知的。
- `<|endoftext|>` 用来分隔文档：每篇 encode 后接一个，拼成一条训练流，免得模型把不相关的文本当连续的。
- 特殊 token 追加在词表末尾，旧 ID 不变。
- 现代 tokenizer 不靠 `<|unk|>`，而是用字节兜底：GPT-2 是字节级 BPE，Llama 2 / TinyLlama 是 SentencePiece 的 byte fallback（Llama 3 起换成了 tiktoken 系的字节级 BPE），所以词表外的词根本不存在。代价是中文、emoji 要用更多 token。
- 不同模型的特殊 token 设计不同：GPT-2 只有 `<|endoftext|>`（ID 50256，最后一个 ID）；TinyLlama（沿用 Llama 2 的 tokenizer）有 BOS / EOS / UNK，没有专门的 PAD（`pad_token` 借用 EOS），`encode` 会自动加 BOS。

**步骤 4 · BPE**

- BPE 的训练循环：每个词拆成符号 → 统计相邻对（按词频加权）→ 合并最多的一对 → 重复。编码新词时按学到的合并顺序依次应用，没见过的词只是合并得少、碎片多。
- GPT-2 的 50257 = 256 个单字节 + 50000 次合并 + 1 个特殊 token。基础符号是字节，所以没有词表外的词，不需要 `<|unk|>`，而且严格可逆。
- GPT-2 的 token 把前导空格算进词里：`tea` 和 ` tea` 是两个不同的 token，大小写也是。
- tokenizer 是训练出来的，和语料强相关。同样的文本，GPT-2 对中文和缩进代码都不划算；cl100k 把连续空格合成一个 token，代码缩进省得多。BPE 不丢空白，但压得好不好取决于语料。
- 特殊 token 默认不会被解析，必须 `allowed_special`，防止用户输入里的控制符被当真。
- 词级 vs 字节级 BPE：同样大小的词表，前者有 13.0% 的未知词，后者 0，代价是 token 数多约一半。

**步骤 5 · 滑动窗口与 DataLoader**

- 训练样本是 `(x, y)`，`y` 比 `x` 错开一位；一个长度 `L` 的窗口同时包含 `L` 个预测任务（每个位置用它及之前的上下文预测下一个 token）。
- 窗口起点是 `range(0, N - L, stride)`，样本数 = `ceil((N - L) / stride)`。`stride` 小则重叠多、浪费算力、易过拟合；`stride > L` 会丢数据（`L=4, stride=8` 时一半 token 从没当过输入，算上目标也有约 3/8 完全没出现）；`stride = L` 无重叠不丢数据。
- `Dataset` 管「第 i 个样本是什么」（`__len__` + `__getitem__`），`DataLoader` 管分批、打乱、`drop_last`；复现实验要在开始迭代（`iter(loader)` / `for` 循环）之前固定种子，并且中间不要消耗别的随机数：打乱的顺序是迭代开始时才抽的，创建 DataLoader 本身不消耗随机数。
- `Tensor.unfold(0, L + 1, stride)` 一步取出所有窗口，和手写 Dataset 逐元素一致，可以写进 `tests/` 当对照。
- HF 因果语言模型通常传 `labels = input_ids`，错位由模型算损失时完成；我们这里是在数据里提前错开，二者等价。
- GPT-2 的 5 万词表在这篇文本上只比词级多约 10% 的 token（5145 vs 4690），而 1015 的小词表多约一半。

**步骤 6 · token embedding 与位置 embedding**

- `nn.Embedding(vocab, dim)` = 一张 `vocab × dim` 的查找表，前向就是 `weight[ids]`，和「one-hot 乘矩阵」等价，但查表省掉了巨大的 one-hot。
- 权重是可训练参数，初始随机，ID 本身没有语义。一次反向传播里只有这批出现过的 token 对应的行有梯度，所以低频词的向量学得差。
- GPT-2 的输入 = token embedding + 绝对位置 embedding（可学习，`context_length × dim`），`(8, 4)` → `(8, 4, 256)`，位置表沿 batch 广播相加。位置表的行数就是最大上下文长度（GPT-2 是 1024）。
- 位置信息必须额外注入：用最简自注意力验证，只有 token embedding 时，倒序输入的输出恰好是正序输出的倒序（每个 token 的输出与位置无关）；加上位置 embedding 后不再成立。
- 用「平均池化」演示位置信息是错误的设计：`mean(token + pos) = mean(token) + mean(pos)`，仍与顺序无关；要用非线性的注意力才看得出来。
- 位置 embedding 是**固定行数的表**（`nn.Embedding(L, dim)`）：序列长度超过 `L` 时，`torch.arange(seq_len)` 本身不会报错，查表那一步才会 `IndexError`。GPT-2 因此最多处理 1024 个 token。
- 现代模型多用 **RoPE**：不查表，在注意力里对 Q、K 按位置旋转，点积只取决于**相对距离**（零基础版 B5 验证过：距离相同的位置，点积完全相同；相加式的绝对位置 embedding 则不满足）。但「没有表」不等于任意长度，超出训练长度仍要靠位置插值、YaRN 等方法。RoPE 作用在 Q、K 上，不是输入 embedding 上，学完 ch03 再回头看会更清楚。
- 参数量：token 表 = 词表 × 维度，是大头；真实 GPT-2 124M 的 token 表 3860 万、位置表 79 万，合计占总参数的 31.6%。
- embedding 的含义是训练塑造出来的：真实 GPT-2 的 token 最近邻是同词异写（大小写、复数、前导空格）和语义相关的词；随机初始化的最近邻毫无关系。位置向量随位置平滑变化（相邻位置相似度约 1.00，远处可以是负相关），随机初始化的则两两约为 0。
- 权重文件放在 `models/gpt2/model.safetensors`（约 548MB，不进 git），ch05 加载预训练权重时会复用。

**沉淀到 `src/llm_lab/ch02.py`**

- 后面的章节直接 `from llm_lab.ch02 import create_dataloader_v1`（ch05 起要用）。收了两个：`GPTDatasetV1`、`create_dataloader_v1`。**没有收**手写的词级 tokenizer（`SimpleTokenizerV1` / `V2`）：它们只用来理解词表和 `<|unk|>`，后面的章节不会再用。
- 与 notebook 的逻辑逐字一致（去掉注释和文档字符串后比较 AST，完全相同），只在文档字符串里补了两条行为说明：① `shuffle=True` 时打乱的顺序在 `iter(loader)` 时才抽，要在开始迭代之前固定种子；② 文本短到凑不够一个窗口时，数据集是空的：`shuffle=False` 得到空的 DataLoader，**`shuffle=True` 则直接报 `ValueError`（样本数为 0）**。第二条纠正了 ch05 notebook 里一处不准确的注释（原来写「DataLoader 会是空的」）。
- 对照测试 `tests/test_ch02.py`（15 个）：① 和 PyTorch 内置等价：窗口和 `Tensor.unfold(0, L + 1, stride)` 逐元素一致（`stride` 为 1 / 4 / 7）；第一个窗口和 tiktoken 的编码一致；② 性质：`y` 是 `x` 错开一位、样本数 = `ceil((N - L) / stride)`、`<|endoftext|>` 被当成特殊 token、`stride > L` 时窗口之间有缺口、短文本的两种行为、DataLoader 的形状和 `drop_last`、**打乱顺序在迭代时才抽**（设种子 → 创建 → 迭代可复现；创建之后再设种子、迭代前设也可复现；设了种子但迭代前消耗了随机数则顺序会变）；③ 书里的数值（需要 `data/the-verdict.txt`，没有就跳过）：5145 个 token、`stride=1` 的第一个 batch `[40, 367, 2885, 1464]`、5141 个窗口，以及 ch05 里训练 18 个窗口 / 9 个 batch / 4608 个 token、验证 2 个窗口 / 512 个 token。
- 用「变异」检验测试本身：故意把实现改错 5 种（目标错开两位、窗口起点多一个、`stride` 被忽略、去掉 `allowed_special`、`shuffle` 被忽略），5 / 5 都被测试抓到。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-11-28 | 步骤 1：用 `([,.:;?_!"()\']\|--\|\s)` 切分 `the-verdict.txt` | 20479 字符 → 4690 个 token（平均 4.37 字符/token），不同 token 共 1130 个，与官方 notebook 一致；只出现 1 次的占 62%；转小写后词表 1130 → 1076 |
| 2026-11-28 | 步骤 1：同一规则用在 4 行 Python 代码上 | 去空白：13 个 token，缩进语义丢失；保留空白：36 个 token，每个缩进空格单独成 token |
| 2026-11-28 | 步骤 2：建词表并实现 `SimpleTokenizerV1` | 词表 1130 个；整篇文本 4690 个 ID，`encode(decode(ids)) == ids` 成立；`decode(encode(s))` 与原文不同（`It's` → `It' s`）；`Hello` 报 `KeyError` |
| 2026-11-28 | 步骤 2：对照 `tiktoken` 的 GPT-2 | 词表 50257（我们的约 44 倍）；同一句话不报错，`decode(encode(s)) == s` 严格成立 |
| 2026-11-28 | 步骤 3：加 `<\|endoftext\|>`（1130）和 `<\|unk\|>`（1131），实现 `SimpleTokenizerV2` | 词表 1132，旧 ID 不变；`Hello`、`zebra`、`quantum` 都变成 ID 1131，decode 后原词丢失 |
| 2026-11-28 | 步骤 3：前 80% 建词表（1020 个不同 token），测后 20%（938 个 token） | 119 个 token（12.7%，110 个不同的词）变成 `<\|unk\|>` |
| 2026-11-28 | 步骤 3：对照 GPT-2 与 TinyLlama | GPT-2 只有 `<\|endoftext\|>`（50256），`你好 🦙` 严格往返，28 字符 → 15 token；TinyLlama 词表 32000，BOS 1 / EOS 2 / UNK 0 / PAD 2，`🦙` 拆成 4 个字节 token，没有出现 UNK |
| 2026-11-28 | 步骤 4：tiktoken 拆生僻词 | `someunknownPlace` → `some`+`unknown`+`Place`；`akwirw ier` → `ak`,`w`,`ir`,`w`,` `,`ier`；`tea` 是 `te`+`a`，` tea` 是 1 个 token |
| 2026-11-28 | 步骤 4：GPT-2 词表结构 | 256 个单字节占 ID 0–255（从 `!` 开始），50257 = 256 + 50000 次合并 + 1 个特殊 token |
| 2026-11-28 | 步骤 4：手写迷你 BPE（`low`/`lower`/`newest`/`widest`，10 次合并） | 先合并 `s`+`t`（9 次）、`e`+`st`；没见过的 `lowest` → `low`+`est`，`newer` → `ne`,`w`,`e`,`r` |
| 2026-11-28 | 步骤 4：同样 1015 的词表，词级 vs 字节级 BPE（HF `tokenizers`，前 80% 训练、后 20% 测试） | 词级未知词 129 个（13.0%），BPE 0 个；token 数 989 → 1462（多约一半）；BPE 严格往返成立 |
| 2026-11-28 | 步骤 4：同一文本在 GPT-2 / cl100k / TinyLlama 下的 token 数 | 英文 10/10/12；中文 18 字 34/22/31；Python 代码 28/17/20。GPT-2 缩进里每个空格一个 token，cl100k 合成一个 |
| 2026-11-28 | 步骤 4：HF `AutoTokenizer("gpt2")` vs tiktoken | 4 段文本编码结果完全一致 |
| 2026-11-28 | 步骤 5：GPT-2 BPE 编码全文；实现 `GPTDatasetV1` / `create_dataloader_v1` | 5145 个 token（词级 4690），与官方一致；`stride=1` 的第一个 batch 是 `[40, 367, 2885, 1464]`，与官方一致；`y[:-1] == x[1:]` 对全部 5141 个样本成立 |
| 2026-11-28 | 步骤 5：`max_length=4`，`stride` ∈ {1, 2, 4, 8} | 样本数 5141 / 2571 / 1286 / 643，与公式 `ceil((N-L)/stride)` 吻合；每个 token 平均当输入 4 / 2 / 1 / 0.5 次，`stride=8` 时一半 token 从未当过输入（算上目标，约 3/8 完全没出现） |
| 2026-11-28 | 步骤 5：`unfold` vs 手写 Dataset | `stride` 为 1 和 4 时输入、目标都逐元素一致 |
| 2026-11-28 | 步骤 5：`max_length=256, stride=128, batch_size=8` | 39 个样本、4 个批，`drop_last` 丢掉 7 个样本（约 18%）；固定种子后两次打乱结果相同 |
| 2026-11-28 | 步骤 6：`nn.Embedding(6, 3)`，种子 123 | 权重与官方 notebook 一致；`embedding(ids) == weight[ids] == one_hot @ weight`；反向传播后只有出现过的行 `[1, 2, 3, 5]` 有梯度 |
| 2026-11-28 | 步骤 6：`vocab=50257, dim=256, context=4`，一批 `(8, 4)` | token `(8, 4, 256)` + 位置 `(4, 256)` → 输入 `(8, 4, 256)`，与官方一致；token 表 12,865,792 参数，位置表 1,024；真实 GPT-2 124M：token 表 38,597,376，位置表 786,432 |
| 2026-11-28 | 步骤 6：同一 token 在位置 0 和 2；最简自注意力对倒序输入 | 无位置：两处向量相同，倒序输入的输出 == 正序输出倒过来（True）；有位置：向量不同，不再相等（False）。平均池化的版本加了位置后仍是 True，说明那个演示设计错了 |
| 2026-11-28 | 步骤 6：读取真实 GPT-2 的 `wte`(50257, 768) / `wpe`(1024, 768) 做最近邻和位置相似度（6.8） | token 表的最近邻有意义：` king` → ` kings`/` King`/` queen`/` prince`，` Monday` → 其余星期几，` Paris` → ` France`/` French`/` London`；随机初始化的则毫无关系。位置向量：`p` 与 `p+1` 相似度 1.00，相距 300 时 0.36 / −0.09 / −0.80（位置 10 / 100 / 500），随机初始化约 0。embedding 共 39,383,808 个参数，占 124,439,808 的 31.6% |
| 2026-11-28 | 步骤 6（零基础版 B4–B5）：位置表越界；迷你 RoPE 对比相加式绝对位置 embedding | 4 行位置表：长度 4 查表成功，长度 5 → `IndexError: index out of range in self`（`arange` 本身不报错）。RoPE：距离同为 3 的 `(2,5)`、`(10,13)`、`(1000,1003)` 点积全是 0.365282，距离 4 变成 0.526401；相加式绝对位置：距离同为 3 却是 2.12 / 4.40 / 2.29 |
| 2026-12-01 | 复核步骤 5：`stride=8, max_length=4` 的覆盖率；DataLoader 的随机种子 | 一半的 token 从没当过输入，`x` 和 `y` 都没出现的占 37.5%（旧写法「一半从没出现」不准确）；shuffle 顺序在 `iter()` 时才抽：「创建后再设种子、再迭代」可复现，「设种子、创建、消耗一次随机数、再迭代」不可复现 |
| 2026-12-01 | 复核步骤 6.8 的参数总数 | 过滤掩码缓冲区时用了 `endswith("attn.bias")`，误伤了 `c_attn.bias`（真参数，12 × 2304 = 27,648 个），总数少算成 124,412,160；改成 `endswith(".attn.bias")` 后是 124,439,808，与手算（wte + wpe + 12 × 7,087,872 + ln_f）一致，embedding 占比 31.6% |

## 疑问
