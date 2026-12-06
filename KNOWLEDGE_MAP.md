# 知识图谱

这个仓库学过的 LLM 知识点，以及它们之间的关系。四部分：训练的整体流程、章节全景图、知识点图、知识点清单（每个知识点在哪一章哪一步、对应 `llm_lab` 里的哪段代码）。还没做的事见 [TODO.md](TODO.md)；3Blue1Brown 神经网络系列的概念与几何直觉补充归档在 [docs/](docs/README.md)。

**动画版全景**：[一句话走完全书](visualizations/llm-journey.html)——11 幕、54 步，跟着 `Every effort moves you` 把下面第 4 节的知识点按顺序走一遍，数字来自各章笔记的实验记录。浏览器直接打开即可。

**图例**：绿色 ✅ 学过（有 notebook 和笔记）；黄色 ⏳ 正在学；灰色虚线框 ⬜ 还没学。

**怎么维护**：学完一步，把图里对应节点的 `class` 从 `doing` / `todo` 改成 `done`，清单里的状态也改掉；学到新的知识点就加一个节点、一行清单，顺手把「权威来源」一列填上。

最后更新：2026-12-06

## 1. 训练的整体流程

这本书的主线：**先让模型学会「预测下一个 token」（预训练，pretraining），再用少量带标签（labeled）的数据把它改造成有用的工具（微调，fine-tuning）。** 分三个阶段，附录 A 的 PyTorch 基础贯穿始终。

| 阶段 | 章节 | 做什么 | 得到什么 |
| --- | --- | --- | --- |
| 1 · 搭建模型 | ch02 ~ ch04 | 文本变 token（tokenization）；注意力（attention）；GPT 架构（architecture） | 能生成文字的模型，但参数（parameters）是随机的，输出是乱码 |
| 2 · 预训练（pretraining） | ch05、附录 D | 在每个位置预测下一个 token（next-token prediction）；加载 OpenAI 的 GPT-2 权重（weights） | 会续写文本的基础模型（base model） |
| 3 · 微调（fine-tuning） | ch06、ch07、附录 E | 用少量带标签的数据继续训练 | 分类器（classifier）、按指令作答的助手 |

### 所有阶段共用的「一步训练」（training step）

三个阶段的训练循环（training loop）是同一个，每一步做这几件事：

1. **取一批数据（batch）**：输入（input）的 token，以及希望模型给出的答案（目标，target）；
2. **前向（forward pass）**：模型对每个位置输出一组分数（logits）；
3. **损失（loss）**：用交叉熵（cross-entropy）衡量分数和目标差多远；
4. **反向（backward pass）**：先 `optimizer.zero_grad()` 清掉上一步的梯度（gradient）——梯度默认是累加（accumulate）的——再 `loss.backward()` 用反向传播（backpropagation）算出每个参数（parameter）该往哪个方向调；
5. **更新（update）**：`optimizer.step()` 让优化器（optimizer，这里是 AdamW）按梯度调整参数。

反复执行，每隔一段时间在验证集（validation set）上算一次损失。仓库里的几个版本：

- `ch05.train_model_simple`：最基本的循环，ch07 直接用它；
- `ch06.train_classifier_simple`：数样本（example）而不是数 token，每个 epoch 结束算准确率（accuracy）；
- `appendix_d.train_model`：加上学习率（learning rate）warmup、余弦衰减（cosine decay）、梯度裁剪（gradient clipping）。

### 阶段 1：搭建模型（ch02 ~ ch04）

- **文本变数字**（ch02）：用 BPE 分词器（tokenizer）把文本切成 token，转成编号（token ID）。训练样本用滑动窗口（sliding window）截取，目标是输入整体错开一位，所以每个位置都在练习「猜下一个 token」。
- **注意力（attention）**（ch03）：每个 token 根据前文的其他 token 更新自己的表示（representation）。因果掩码（causal mask）保证它只能看前面，不能偷看后面。
- **GPT 架构**（ch04）：词嵌入（token embedding）+ 位置嵌入（positional embedding），经过 12 个 Transformer 块（Transformer block），每块里有多头注意力（multi-head attention）、前馈网络（feed-forward network）、LayerNorm 和残差连接（residual connection）；最后由输出层（output layer）给出词表（vocabulary）里 50,257 个 token 各自的分数。

### 阶段 2：预训练（ch05、附录 D）

- **目标**：在每个位置预测下一个 token，损失是交叉熵（cross-entropy）。
- **书里没有真的预训练**：只在一篇短篇小说（the-verdict，约 5,000 个 token）上从零训练（train from scratch），演示训练循环能跑通。模型很快把训练集（training set）背了下来，也就是过拟合（overfitting），验证损失（validation loss）却降不下去。真正的预训练要海量文本和大量算力（compute），所以书里接着**加载 OpenAI 训练好的 GPT-2 权重（pretrained weights）**，作为后面微调的起点。
- **生成（generation）**：用 temperature、top-k 控制输出的随机程度。
- **附录 D**：给训练循环加上学习率 warmup、余弦衰减（cosine decay）、梯度裁剪（gradient clipping），让训练更稳；checkpoint 让训练可以中断后接着跑（resume）。

### 阶段 3：微调（ch06、ch07、附录 E）

训练循环相同，区别在**数据、目标和训练哪些参数**：

| | 数据 | 目标 | 训练哪些参数 | 输出 |
| --- | --- | --- | --- | --- |
| 预训练（pretraining，ch05） | 大量无标注文本（unlabeled text） | 每个位置的下一个 token | 全部 | 50,257 个 token 的分数 |
| 分类微调（classification fine-tuning，ch06） | 带标签的短信 | spam / ham，只看最后一个位置 | 最后一块（last block）、`final_norm` 和新的分类头（classification head），其余冻结（frozen） | 2 个类别（class）的分数 |
| 指令微调（instruction fine-tuning，ch07） | 指令（instruction）和回复（response），套上固定的提示模板（prompt template） | 下一个 token；填充（padding）的位置除第一个结束符（end-of-text）外都标成 `-100`，不算损失 | 全部 | 50,257 个 token 的分数 |
| LoRA（附录 E） | 同 ch06 | 同 ch06 | 只训练新加的小矩阵 A、B（约 2%），其余冻结 | 2 个类别的分数 |

- **分类微调**：把输出层从 50,257 个 token 换成 2 个类别，模型变成一个专门的分类器（classifier），用准确率（accuracy）评估。
- **指令微调**：模型学会按「指令 → 回复」的格式作答。输出是自由文本，没法用准确率衡量，所以请另一个更大的模型当评委（LLM-as-a-judge）打分。
- **LoRA（Low-Rank Adaptation，低秩适配）**：预训练权重全部冻结（freeze），只为每个线性层（linear layer）学一个低秩（low-rank）的修正量 ΔW = A·B。省下的是梯度和优化器状态（optimizer state）的内存，保存的文件也小得多；计算量省得不多，见 [冻结参数是什么意思](appendix-E/freezing.md)。

后训练（post-training）里再往后的部分，如推理时扩展（inference-time scaling）、带可验证奖励的强化学习（RLVR，GRPO）、蒸馏（distillation），这个仓库不做，在《[Build a Reasoning Model (From Scratch)](https://github.com/rasbt/reasoning-from-scratch)》里学。偏好微调（DPO）是本书 ch07 的 bonus，列在下面「还没学」里。

## 2. 章节全景

从文本数据到能用的模型。实线是「后一章用到前一章的东西」，虚线是概念上的铺垫或延伸。

```mermaid
flowchart LR
  classDef done fill:#d3f9d8,stroke:#2b8a3e,color:#1b4d2b
  classDef doing fill:#fff3bf,stroke:#e67700,color:#5c3c00
  classDef todo fill:#f1f3f5,stroke:#adb5bd,color:#868e96,stroke-dasharray: 5 3

  CH01["ch01 · LLM 是什么<br/>（概念）"]
  APA["附录 A · PyTorch 基础<br/>张量（tensor）、自动求导（autograd）<br/>训练循环（training loop）"]
  CH02["ch02 · 文本数据<br/>分词（tokenization）、BPE<br/>嵌入（embedding）"]
  CH03["ch03 · 注意力（attention）<br/>Q/K/V、因果掩码（causal mask）<br/>多头（multi-head）"]
  CH04["ch04 · GPT 模型<br/>LayerNorm、残差（residual）<br/>Transformer 块（block）"]
  CH05["ch05 · 预训练（pretraining）<br/>交叉熵（cross-entropy）、训练循环<br/>解码（decoding）、加载 GPT-2"]
  APD["附录 D · 训练技巧<br/>warmup、余弦衰减（cosine decay）<br/>梯度裁剪（clipping）、checkpoint"]
  CH06["ch06 · 分类微调<br/>（classification fine-tuning）<br/>换头（new head）、冻结（freeze）<br/>准确率（accuracy）"]
  CH07["ch07 · 指令微调<br/>（instruction fine-tuning）<br/>提示模板（prompt template）、-100<br/>LLM 评委（LLM-as-a-judge）"]
  APE["附录 E · LoRA<br/>低秩更新（low-rank update）<br/>只训练 A、B"]
  BONUS["bonus · 更进一步<br/>KV cache、FlashAttention、DPO……"]

  CH01 -.-> CH02
  APA --> CH02
  CH02 --> CH03 --> CH04 --> CH05
  CH05 --> APD
  CH05 --> CH06
  CH05 --> CH07
  CH06 --> APE
  CH07 -.-> BONUS
  CH04 -.-> BONUS

  class APA,CH02,CH03,CH04,CH05,APD,CH06,CH07 done
  class APE doing
  class CH01,BONUS todo
```

## 3. 知识点图

每一章一行，从左到右是学习顺序。章与章之间的连线上写的是：后一章具体用到了前一章的什么。更细的跨章关联在第 4 节的「关联」一列。

```mermaid
flowchart TB
  classDef done fill:#d3f9d8,stroke:#2b8a3e,color:#1b4d2b
  classDef doing fill:#fff3bf,stroke:#e67700,color:#5c3c00
  classDef todo fill:#f1f3f5,stroke:#adb5bd,color:#868e96,stroke-dasharray: 5 3

  subgraph PA["附录 A · PyTorch 基础"]
    direction LR
    a1["张量（tensor）<br/>形状（shape）、dtype<br/>设备（device）"] --> a2["计算图（computational graph）<br/>自动求导（autograd）"] --> a3["nn.Module、线性层（linear layer）<br/>参数初始化（initialization）"] --> a4["Dataset / DataLoader"] --> a5["训练循环（training loop）<br/>保存加载（save / load）"] --> a6["MPS、bf16、torch.compile"] --> a7["多进程训练<br/>（DistributedDataParallel，DDP）"]
  end

  subgraph C2["ch02 · 文本数据"]
    direction LR
    b1["分词（tokenization）<br/>词表（vocabulary）"] --> b2["特殊 token（special token）<br/>endoftext"] --> b3["BPE（byte pair encoding）<br/>tiktoken"] --> b4["滑动窗口（sliding window）<br/>目标 = 输入错一位"] --> b5["词嵌入（token embedding）<br/>+ 位置嵌入（positional embedding）"]
  end

  subgraph C3["ch03 · 注意力（attention）"]
    direction LR
    c1["简化自注意力（self-attention）<br/>点积（dot product）、softmax<br/>加权和（weighted sum）"] --> c2["Q / K / V（query / key / value）<br/>缩放点积（scaled dot-product）"] --> c3["因果掩码（causal mask）<br/>+ dropout"] --> c4["多头注意力<br/>（multi-head attention）"]
  end

  subgraph C4["ch04 · GPT 模型"]
    direction LR
    d1["LayerNorm"] --> d4["Transformer 块<br/>（Transformer block）"]
    d2["GELU + 前馈网络<br/>（feed-forward network）"] --> d4
    d3["残差连接（residual connection）<br/>Pre-LN"] --> d4
    d4 --> d5["GPTModel<br/>参数量（parameter count）"] --> d6["自回归生成（autoregressive generation）<br/>贪心解码（greedy decoding）"]
  end

  subgraph C5["ch05 · 预训练（pretraining）"]
    direction LR
    e1["交叉熵（cross-entropy）<br/>困惑度（perplexity）"] --> e2["训练 / 验证损失（training / validation loss）<br/>过拟合（overfitting）"] --> e3["训练循环（training loop）"]
    e4["解码（decoding）<br/>temperature、top-k"]
    e5["加载 GPT-2 权重（pretrained weights）<br/>safetensors"]
  end

  subgraph AD["附录 D · 训练技巧"]
    direction LR
    f1["学习率（learning rate）warmup<br/>AdamW 第一步"] --> f2["余弦衰减（cosine decay）<br/>lr_scheduler"] --> f3["梯度裁剪（gradient clipping）<br/>L2 范数（L2 norm）"] --> f4["checkpoint<br/>恢复训练（resume）"]
    f5["MPS 训练不确定（nondeterministic）<br/>词嵌入的反向传播"]
  end

  subgraph C6["ch06 · 分类微调（classification fine-tuning）"]
    direction LR
    g1["数据平衡（balancing）<br/>填充（padding）"] --> g2["换分类头<br/>（classification head）"] --> g3["冻结参数（freeze）"] --> g4["取哪个位置的输出"] --> g5["准确率（accuracy）<br/>训练范围对比"]
  end

  subgraph C7["ch07 · 指令微调（instruction fine-tuning）"]
    direction LR
    h1["提示模板（prompt template）<br/>Alpaca"] --> h2["collate：按批填充（padding）<br/>-100"] --> h3["只对回复（response）<br/>算损失"]
    h4["生成回复<br/>什么时候停"] --> h5["LLM 当评委<br/>（LLM-as-a-judge）"]
  end

  subgraph AE["附录 E · LoRA（Low-Rank Adaptation）"]
    direction LR
    i1["低秩（low-rank）假设<br/>ΔW 的奇异值（singular values）"] --> i2["LoRALayer：B = 0<br/>初始化（initialization）<br/>缩放（scaling）"] --> i3["替换线性层（linear layer）<br/>+ 冻结（freeze）"] --> i4["和 PEFT 对照"]
    i3 --> i5["LoRA 训练<br/>和 ch06 对比"] --> i6["合并（merge）<br/>只存 adapter"]
  end

  subgraph BX["还没学"]
    direction LR
    z1["ch01：LLM 的概念"]
    k1["KV cache"]
    k2["FlashAttention（SDPA）"]
    k3["更大数据上预训练"]
    k4["DPO 偏好微调<br/>（preference tuning）"]
  end

  PA -->|"DataLoader"| C2
  C2 -->|"embedding 是注意力的输入"| C3
  C3 -->|"多头注意力装进 Transformer 块"| C4
  C4 -->|"GPTModel、自回归生成"| C5
  C5 -->|"改进训练循环"| AD
  C5 -->|"预训练权重、训练循环"| C6
  C5 -->|"预训练权重、解码"| C7
  C6 -->|"冻结、换头、训练范围对比"| AE
  C7 -.-> BX

  class a1,a2,a3,a4,a5,a6,a7,b1,b2,b3,b4,b5,c1,c2,c3,c4,d1,d2,d3,d4,d5,d6,e1,e2,e3,e4,e5,f1,f2,f3,f4,f5,g1,g2,g3,g4,g5,h1,h2,h3,h4,h5,i1,i2,i3,i4 done
  class i5,i6 doing
  class z1,k1,k2,k3,k4 todo
```

## 4. 知识点清单

「学在哪」写的是章节和 notebook 里的步骤（如「ch03 · 5」是 [ch03/ch03.ipynb](ch03/ch03.ipynb) 的步骤 5），笔记在对应目录的 `README.md`。「代码」是沉淀在 `src/llm_lab/` 里的实现，有对照测试（`tests/`）。

「权威来源」一列的约定：

- **直接给链接**的是一手来源：论文（arXiv）和官方文档（PyTorch、Hugging Face）。
- **标「教程」**的是教材或教程（《动手学深度学习》、PyTorch 教程）：这些知识点是公认的做法，没有专门的论文可引，或者教材讲得更清楚。KV cache 就是例子，没有单独提出它的论文，Pope et al. 2022 是系统分析。
- **标「本仓库」**的是自己跑出来的结论（实验记录、脚本）。证据是 notebook 和脚本加版本号，不是外链；文档只给旁证。
- **标「书」**的指向书的官方仓库，不是论文。
- 链接在 2026-12-06 核对过：能打开，论文的编号和标题对得上；《动手学深度学习》中文版已经改版，章节号以新版为准（仓库原来引用的旧版链接已经 404，ch02、ch03 里换成了新版）。**没有逐篇核对原文是否支撑笔记里的每一句话**，引用具体说法时回原文确认。

### 附录 A · PyTorch 基础

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 张量（tensor）：形状（shape）、dtype、设备（device）；3 维以上转置（transpose）用 `.mT` | 附录 A · 1 | — | ✅ | ch03 多头注意力的形状变换 | [PyTorch · Tensors](https://docs.pytorch.org/docs/stable/tensors.html)；教程：[D2L 1.1 数据操作](https://zh.d2l.ai/chapter_preliminaries/ndarray.html) |
| 计算图（computational graph）与自动求导（autograd）；`.backward()` 会累加（accumulate）梯度（gradient） | 附录 A · 2 | — | ✅ | 冻结参数（freeze）就是 `requires_grad=False`（ch06、附录 E） | [PyTorch · Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)；教程：[D2L 1.5 自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html) |
| `nn.Module`；线性层（linear layer）`y = x @ W.T + b`，为什么 `x` 在前；参数个数、默认初始化（default initialization） | 附录 A · 3 | `appendix_a.NeuralNetwork` | ✅ | 附录 E 步骤 2：`kaiming_uniform_` 把第 1 维当 fan_in | [nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)、[nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)、[nn.init](https://docs.pytorch.org/docs/stable/nn.init.html)；[He et al. 2015](https://arxiv.org/abs/1502.01852)（Kaiming 初始化） |
| `Dataset` / `DataLoader`；遍历一次就用掉全局随机数（global RNG） | 附录 A · 4 | `appendix_a.ToyDataset`、`toy_data` | ✅ | ch02 的滑动窗口数据集；附录 D 的 checkpoint 要存随机数状态（RNG state） | [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)；[PyTorch · Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)（全局随机数） |
| 训练循环（training loop）、准确率（accuracy）；保存和加载（save / load）：`weights_only`、safetensors | 附录 A · 5 | `appendix_a.compute_accuracy` | ✅ | ch05 保存加载；附录 D checkpoint | [PyTorch · Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html)（`weights_only`）；[safetensors 文档](https://huggingface.co/docs/safetensors/index)；教程：[PyTorch · Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) |
| MPS；GPU 异步（asynchronous）、计时要同步（synchronize）；bf16 `autocast`、`torch.compile` | 附录 A · 6 | — | ✅ | bonus：训练提速 | [MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)、[AMP](https://docs.pytorch.org/docs/stable/amp.html)、[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)；[Micikevicius et al. 2017](https://arxiv.org/abs/1710.03740)（混合精度）、[Kalamkar et al. 2019](https://arxiv.org/abs/1905.12322)（bfloat16） |
| 多进程训练（DistributedDataParallel，DDP）：各进程算梯度、求平均（all-reduce） | 附录 A · 7 | — | ✅ | CUDA 分支没验证过（TODO） | [DDP 文档](https://docs.pytorch.org/docs/stable/notes/ddp.html)；[Li et al. 2020](https://arxiv.org/abs/2006.15704) |

### ch02 · 文本数据

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 分词（tokenization）、词表（vocabulary）、encode / decode | ch02 · 1、2 | — | ✅ | | 教程：[D2L 8.2 从文本到词元](https://zh.d2l.ai/chapter_recurrent-neural-networks/text-sequence.html) |
| 特殊 token（special token）：`<\|endoftext\|>`、未知词（unknown token） | ch02 · 3 | — | ✅ | ch06 用它填充（padding）；ch07 用它当结束符（end-of-text） | [tiktoken](https://github.com/openai/tiktoken)；教程：D2L 8.2「特殊词元」一节（同上） |
| BPE（byte pair encoding，`tiktoken`） | ch02 · 4 | — | ✅ | bonus：从零实现 BPE | [Sennrich et al. 2015](https://arxiv.org/abs/1508.07909)；[GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（字节级 BPE）；[tiktoken](https://github.com/openai/tiktoken) |
| 滑动窗口（sliding window）：目标 = 输入错一位 | ch02 · 5 | `ch02.GPTDatasetV1`、`create_dataloader_v1` | ✅ | ch05 的交叉熵就是「预测下一个 token」 | 教程：[D2L 8.3.3 划分序列数据](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-model.html)、[PyTorch · Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) |
| 词嵌入（token embedding）+ 位置嵌入（positional embedding） | ch02 · 6 | `ch04.GPTModel` 里 | ✅ | 注意力的输入 | [nn.Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)；[Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)（§3.4、§3.5：嵌入与位置编码）；[HF · GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2)（绝对位置嵌入） |

### ch03 · 注意力（attention）

动画版讲解：[注意力：四个设计决策为什么存在](visualizations/attention-why.html)——7 幕：先搭出最简版，再看它的四个毛病各换来哪个设计决策。

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 简化自注意力（self-attention）：点积（dot product）、softmax、加权和（weighted sum） | ch03 · 1、2 | — | ✅ | | [Bahdanau et al. 2014](https://arxiv.org/abs/1409.0473)（注意力的起源）；[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)；教程：[D2L 10.1 查询、键与值](https://zh.d2l.ai/chapter_attention/queries-keys-values.html) |
| Q / K / V（query / key / value）、缩放点积（scaled dot-product） | ch03 · 3、4 | `ch03.SelfAttention` | ✅ | 权重（参数）≠ Q / K / V 本身（激活值）：KV cache 存的是后者；ch05 从 `c_attn` 拆出三个权重 | [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)（§3.2.1）；教程：[D2L 10.2.1.2 得分方差与 1/√d 因子](https://zh.d2l.ai/chapter_attention/attention-scoring.html) |
| 因果掩码（causal mask）+ dropout | ch03 · 5 | `ch03.CausalAttention` | ✅ | ch04 自回归生成：每个位置只看前文 | [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)（decoder 的掩码）；[Srivastava et al. 2014](https://jmlr.org/papers/v15/srivastava14a.html)（dropout）；教程：[D2L 10.2 因果掩码](https://zh.d2l.ai/chapter_attention/attention-scoring.html)、[4.6 暂退法](https://zh.d2l.ai/chapter_multilayer-perceptrons/dropout.html) |
| 多头注意力（multi-head attention） | ch03 · 6 | `ch03.MultiHeadAttention` | ✅ | bonus：FlashAttention（`scaled_dot_product_attention`）；为什么多头、分工与冗余、头数怎么选、GQA / MLA 见 ch03 步骤 6 补充（GPT-2 small 实测：前一个 token 头、归纳头） | [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)；分工与冗余：[Michel et al. 2019](https://arxiv.org/abs/1905.10650)、[Voita et al. 2019](https://arxiv.org/abs/1905.09418)、[Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)；GQA：[Ainslie et al. 2023](https://arxiv.org/abs/2305.13245)；本仓库实测：[ch03 步骤 6 补充](ch03/README.md)（完整文献见那里） |

### ch04 · GPT 模型

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 整体架构（architecture）、配置（config）、形状（shape） | ch04 · 1 | `ch04.GPT_CONFIG_124M` | ✅ | | [GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)；[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)；教程：[D2L 11.2 GPT](https://zh.d2l.ai/chapter_transformers/gpt.html) |
| LayerNorm | ch04 · 2 | `ch04.LayerNorm` | ✅ | | [Ba et al. 2016](https://arxiv.org/abs/1607.06450)；[nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) |
| GELU、前馈网络（feed-forward network） | ch04 · 3 | `ch04.GELU`、`FeedForward` | ✅ | | [Hendrycks & Gimpel 2016](https://arxiv.org/abs/1606.08415)；[nn.GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html)；[Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)（逐位置前馈网络） |
| 残差连接（residual connection）；捷径（shortcut）防止梯度消失（vanishing gradient），LayerNorm 管尺度（scale）；Pre-LN | ch04 · 4 | — | ✅ | | [He et al. 2015](https://arxiv.org/abs/1512.03385)；Pre-LN：[Xiong et al. 2020](https://arxiv.org/abs/2002.04745)；教程：[D2L 4.4 数值稳定性与模型初始化](https://zh.d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html)、[D2L 11.1 Transformer 块](https://zh.d2l.ai/chapter_transformers/transformer-block.html)（pre-norm 的梯度） |
| Transformer 块（Transformer block） | ch04 · 5 | `ch04.TransformerBlock` | ✅ | 「一层」= 一个块；每层一套独立的 Q / K / V 权重，头不是层 | [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)；教程：[D2L 11.1 Transformer 块](https://zh.d2l.ai/chapter_transformers/transformer-block.html) |
| `GPTModel`、参数量（parameter count） | ch04 · 6 | `ch04.GPTModel` | ✅ | ch05 加载 GPT-2 权重 | [GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（四种规格的超参数）；[Press & Wolf 2016](https://arxiv.org/abs/1608.05859)（输出层与词嵌入共享权重）；[HF · GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2) |
| 自回归生成（autoregressive generation）、贪心解码（greedy decoding） | ch04 · 6 | `ch04.generate_text_simple` | ✅ | bonus：KV cache | 教程：[D2L 11.2 GPT](https://zh.d2l.ai/chapter_transformers/gpt.html)；[HF · 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies) |

### ch05 · 预训练（pretraining）

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 交叉熵（cross-entropy）、困惑度（perplexity） | ch05 · 1 | `ch05.calc_loss_batch` | ✅ | ch06 分类损失；ch07 `ignore_index=-100` | [F.cross_entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)；[HF · Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)；[Jurafsky & Martin · SLP3 第 3 章](https://web.stanford.edu/~jurafsky/slp3/3.pdf)；本仓库：[交叉熵、压缩与 KL 散度](docs/cross-entropy-and-compression.md) |
| 训练集（training set）、验证集（validation set）的损失；过拟合（overfitting） | ch05 · 2 | `ch05.calc_loss_loader`、`evaluate_model` | ✅ | | 教程：[D2L 2.6 泛化](https://zh.d2l.ai/chapter_linear-regression/generalization.html)；本仓库实验：[ch05 实验记录](ch05/README.md)（the-verdict 上的过拟合） |
| 训练循环（training loop） | ch05 · 3 | `ch05.train_model_simple` | ✅ | 附录 D 改进它；ch07 直接用它 | 教程：[PyTorch · Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)；本仓库：[附录 A](appendix-A/README.md)步骤 5 |
| 解码（decoding）：temperature、top-k | ch05 · 4 | `ch05.generate` | ✅ | ch07 生成回复 | [Fan et al. 2018](https://arxiv.org/abs/1805.04833)（top-k）；[Holtzman et al. 2019](https://arxiv.org/abs/1904.09751)（temperature 与截断采样）；[Hinton et al. 2015](https://arxiv.org/abs/1503.02531)（softmax 里的 temperature）；[HF · 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)；教程：D2L 3.1「校准与温度」（[D2L 3.1 softmax 回归](https://zh.d2l.ai/chapter_linear-classification/softmax-regression.html)） |
| 保存和加载模型（save / load） | ch05 · 5 | — | ✅ | | [PyTorch · Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)；[PyTorch · Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html) |
| 加载 OpenAI 的 GPT-2 权重（pretrained weights）：safetensors、HF 参数名映射（key mapping） | ch05 · 6 | `ch05.load_pretrained_gpt2`、`convert_gpt2_state_dict` | ✅ | ch06、ch07、附录 E 的起点；large / xl 还没对照（TODO） | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)；[safetensors 文档](https://huggingface.co/docs/safetensors/index)、[huggingface_hub 文档](https://huggingface.co/docs/huggingface_hub/index)；[openai/gpt-2](https://github.com/openai/gpt-2)；书：[02_alternative_weight_loading](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/02_alternative_weight_loading) |

### 附录 D · 训练技巧

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 学习率（learning rate）warmup；AdamW 第一步每个参数都移动约一个学习率 | 附录 D · 2 | `appendix_d.make_warmup_cosine` | ✅ | 附录 E 步骤 2：LoRA 的 B 第一步也是这样 | [Goyal et al. 2017](https://arxiv.org/abs/1706.02677)（warmup）；[Kingma & Ba 2014](https://arxiv.org/abs/1412.6980)（Adam）；[Loshchilov & Hutter 2017](https://arxiv.org/abs/1711.05101)（AdamW）；教程：[D2L 9.5 Adam 与 AdamW](https://zh.d2l.ai/chapter_optimization/adam.html)、[D2L 9.7 学习率调度](https://zh.d2l.ai/chapter_optimization/lr-scheduler.html) |
| 余弦衰减（cosine decay）；调度器（scheduler）在当前学习率上按比例递推 | 附录 D · 3 | `appendix_d.warmup_cosine_lr`、`make_warmup_cosine` | ✅ | checkpoint 要存调度器，而且顺序要对 | [Loshchilov & Hutter 2016（SGDR）](https://arxiv.org/abs/1608.03983)；[PyTorch · 调整学习率](https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate)；教程：[D2L 9.7 学习率调度](https://zh.d2l.ai/chapter_optimization/lr-scheduler.html) |
| 梯度裁剪（gradient clipping），按 L2 范数（L2 norm） | 附录 D · 4 | `appendix_d.train_model`、`find_highest_gradient` | ✅ | | [Pascanu et al. 2012](https://arxiv.org/abs/1211.5063)；[clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) |
| 改进后的训练函数；和书里只能比走势 | 附录 D · 5 | `appendix_d.train_model` | ✅ | | 本仓库实验：[附录 D 实验记录](appendix-D/README.md) |
| MPS 上训练不确定（nondeterministic）：词嵌入的反向传播（backward）没有确定性（deterministic）实现 | 附录 D · 5 | — | ✅ | 解释了 ch06 全量微调（full fine-tuning）每次结果不同 | [PyTorch · Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)；[MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)；本仓库实验：[附录 D 实验记录](appendix-D/README.md)（`embedding_dense_backward_mps` 的报错） |
| checkpoint 与恢复训练（resume）：模型、优化器（optimizer）、调度器（scheduler）、随机数状态（RNG state）、进度 | 附录 D · 6 | `appendix_d.save_checkpoint`、`load_checkpoint` | ✅ | bonus：在更大数据上长时间训练 | [PyTorch · Saving & Loading a General Checkpoint](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)；[PyTorch · Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html) |

### ch06 · 分类微调（classification fine-tuning）

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 分类微调 vs 指令微调（instruction fine-tuning）；数据平衡（balancing）、划分（train / validation / test split） | ch06 · 1 | `ch06.prepare_sms_spam` | ✅ | | [UCI · SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)；[Radford et al. 2018](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)（预训练 + 微调的范式）；书：[ch06](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06) |
| 填充（padding）到等长 | ch06 · 2 | `ch06.SpamDataset` | ✅ | ch07 改成按批填充 | 书：[ch06](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06) |
| 换分类头（classification head）、冻结参数（freeze） | ch06 · 3 | `ch06.prepare_for_classification` | ✅ | [冻结参数是什么意思](appendix-E/freezing.md)；附录 E | [Radford et al. 2018](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)（在预训练模型上接线性输出层）；[PyTorch · Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)（`requires_grad`）；本仓库：[冻结参数是什么意思](appendix-E/freezing.md) |
| 分类损失（classification loss）、准确率（accuracy） | ch06 · 4 | `ch06.calc_accuracy_loader` | ✅ | | [nn.CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)；教程：[D2L 3.1 softmax 回归](https://zh.d2l.ai/chapter_linear-classification/softmax-regression.html) |
| 取哪个位置的输出：最后一个 vs 最后一个真实 token | ch06 · 5 | `ch06.select_logits` | ✅ | | 因果掩码决定最后一个位置能看到全部前文（[Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)）；本仓库实验：[ch06 实验记录](ch06/README.md) |
| 训练范围对比：只训练头（head）/ 最后一块（last block）/ 全部 | ch06 · 5 | `ch06.train_classifier_simple` | ✅ | 附录 E 拿 LoRA 和它们比 | 本仓库实验：[ch06 实验记录](ch06/README.md)；对照：[Hu et al. 2021（LoRA）](https://arxiv.org/abs/2106.09685) |
| 只存训练过的参数 | ch06 · 6 | — | ✅ | 附录 E 的 adapter 是同一个思路 | [PyTorch · Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)（`state_dict`） |

### ch07 · 指令微调（instruction fine-tuning）

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 指令数据（instruction data）、提示模板（prompt template）：Alpaca 格式 | ch07 · 1 | `ch07.format_input` | ✅ | | [Stanford Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html)（[提示模板](https://github.com/tatsu-lab/stanford_alpaca)）；[Wang et al. 2022（Self-Instruct）](https://arxiv.org/abs/2212.10560)；[Ouyang et al. 2022（InstructGPT）](https://arxiv.org/abs/2203.02155) |
| collate：按批填充（padding）、目标错位（shifted target）、`-100` | ch07 · 2 | `ch07.InstructionDataset`、`custom_collate_fn` | ✅ | 交叉熵的 `ignore_index` | [nn.CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)（`ignore_index`）；书：[ch07](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07) |
| 只对回复（response）算损失（练习 7.2） | ch07 · 2、4 | `ch07.collate_mask_prompt` | ✅ | bonus：DPO | [Shi et al. 2024](https://arxiv.org/abs/2405.14394)（Instruction Tuning With Loss Over Instructions）；书：练习 7.2（[ch07](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07)） |
| 用 GPT-2 medium（355M）微调 | ch07 · 3、4 | — | ✅ | | [GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)；[openai-community/gpt2-medium](https://huggingface.co/openai-community/gpt2-medium) |
| 生成回复；模型不知道什么时候停 | ch07 · 5 | `ch07.generate_response` | ✅ | 结束符是训练目标，停不停是模型预测的；任务写在输入文本里：见 ch07「原理总览」 | [HF · 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)（`eos_token_id`、`max_new_tokens`）；[Brown et al. 2020](https://arxiv.org/abs/2005.14165)（少样本与上下文学习）；本仓库：[ch07「原理总览」](ch07/README.md) |
| 用本地大模型当评委（LLM-as-a-judge） | ch07 · 6 | `ch07.query_model`、`generate_model_scores` | ✅ | | [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)（LLM-as-a-judge）；本机评委模型没有外链，见 [ch07 笔记](ch07/README.md) |

### 附录 E · LoRA（Low-Rank Adaptation）

| 知识点 | 学在哪 | 代码 | 状态 | 关联 | 权威来源 |
| --- | --- | --- | --- | --- | --- |
| 全量微调（full fine-tuning）的内存账；ΔW 低秩（low-rank）的证据：奇异值（singular values） | 附录 E · 1 | — | ✅ | ch06 训练过的模型 | [Hu et al. 2021（LoRA）](https://arxiv.org/abs/2106.09685)；[Aghajanyan et al. 2020](https://arxiv.org/abs/2012.13255)（低秩的证据）；[Rajbhandari et al. 2019（ZeRO）](https://arxiv.org/abs/1910.02054)（优化器状态占的内存）；[torch.linalg.svd](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html) |
| `LoRALayer`：B = 0、A 的初始化（initialization）、`alpha / r` 和学习率 | 附录 E · 2 | — | ✅ | 附录 D 的 AdamW 第一步 | [Hu et al. 2021（LoRA）](https://arxiv.org/abs/2106.09685)（B 初始化为 0、`alpha / r` 缩放）；[Kingma & Ba 2014](https://arxiv.org/abs/1412.6980)（Adam 第一步的步长） |
| 冻结参数（freeze）：省内存、不一定省计算 | [freezing.md](appendix-E/freezing.md) | — | ✅ | ch06 步骤 3 | [PyTorch · Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)；本仓库：[冻结参数是什么意思](appendix-E/freezing.md) |
| 替换线性层（linear layer）+ 冻结；和 PEFT 对照：输出逐位相同（bitwise identical） | 附录 E · 3 | — | ✅ | ch06 冻结；`set_submodule` | [PEFT · LoRA 概念](https://huggingface.co/docs/peft/conceptual_guides/lora)、[PEFT · LoRA 开发指南](https://huggingface.co/docs/peft/developer_guides/lora) |
| LoRA 训练；和 ch06 的训练范围对比；rank、加在哪些层 | 附录 E · 4、5 | — | ⏳ | | [Hu et al. 2021（LoRA）](https://arxiv.org/abs/2106.09685)（rank、加在哪些权重上的消融）；本仓库实验：[附录 E 笔记](appendix-E/README.md)（进行中） |
| 合并（merge）、只存 adapter | 附录 E · 6 | 计划：`appendix_e` | ⏳ | ch06 只存训练过的参数 | [Hu et al. 2021（LoRA）](https://arxiv.org/abs/2106.09685)（合并后没有额外的推理延迟）；[PEFT · 合并 LoRA 权重](https://huggingface.co/docs/peft/developer_guides/lora) |

### 还没学

| 知识点 | 在哪 | 状态 | 权威来源 |
| --- | --- | --- | --- |
| LLM 的基本概念：自回归（autoregressive）、预训练 vs 微调、Transformer 的位置 | [ch01](ch01/README.md) | ⬜ | [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)、[BERT](https://arxiv.org/abs/1810.04805)、[GPT-3](https://arxiv.org/abs/2005.14165)、[Kaplan et al. 2020](https://arxiv.org/abs/2001.08361)；教程：[3Blue1Brown 神经网络系列](https://www.3blue1brown.com/topics/neural-networks)；本仓库：[docs/](docs/README.md) |
| KV cache | [bonus：ch04/03_kv-cache](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache) | ⬜ | [Pope et al. 2022](https://arxiv.org/abs/2211.05102)（系统分析，没有单独提出 KV cache 的论文）；[HF · KV cache](https://huggingface.co/docs/transformers/kv_cache)；教程：[D2L 11.3 KV 缓存与缓存缩减](https://zh.d2l.ai/chapter_transformers/kv-cache.html) |
| FlashAttention（`scaled_dot_product_attention`） | [bonus：ch03/02_bonus_efficient-multihead-attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03/02_bonus_efficient-multihead-attention) | ⬜ | [Dao et al. 2022](https://arxiv.org/abs/2205.14135)；[scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)；教程：[D2L 10.5 注意力的代价](https://zh.d2l.ai/chapter_attention/attention-at-scale.html) |
| 在更大数据上预训练 | [bonus：ch05/03_bonus_pretraining_on_gutenberg](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/03_bonus_pretraining_on_gutenberg) | ⬜ | [Kaplan et al. 2020](https://arxiv.org/abs/2001.08361)；教程：[D2L 11.6 缩放律](https://zh.d2l.ai/chapter_transformers/scaling-laws.html) |
| DPO 偏好微调（preference tuning） | [bonus：ch07/04_preference-tuning-with-dpo](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/04_preference-tuning-with-dpo) | ⬜ | [Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)；本仓库：[交叉熵、压缩与 KL 散度](docs/cross-entropy-and-compression.md) |

更多可选的 bonus 见 [TODO.md](TODO.md) 的最后一节。
