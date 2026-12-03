# 概念与直觉补充（3Blue1Brown 神经网络系列归档）

> 本目录归档 [3Blue1Brown · Neural Networks 系列](https://www.3blue1brown.com/?topic=neural-networks) 中的核心概念与几何直觉，作为各章代码实验和笔记的「心智模型」补充。
>
> 各章的工程实现、张量形状验证与实测数字仍在对应的 `chXX/README.md` 与 `appendix-*/README.md`；本目录重点回答「**为什么会这样设计**」以及「**背后直观的几何 / 信息论图像是什么**」。

## 怎么用这套笔记

- **零基础入门 / 读 ch01 时**：先看 [神经网络与优化直觉](neural-networks-and-optimization.md)，补齐权重、偏置、损失地形、Mini-batch SGD 与反向传播的直观图像，再回到 [ch01](../ch01/README.md) 回答三个自测问题。
- **写注意力与 GPT 架构（ch02 ~ ch04）时**：对照阅读 [Transformer 几何直觉与残差流](transformer-geometry-and-residual-stream.md)，把代码里的矩阵乘法和残差连接串成统一的「高维语义空间 + 残差流」模型。
- **做预训练与解码（ch05）时**：读 [交叉熵、压缩与 KL 散度](cross-entropy-and-compression.md)，理解为什么「预测下一个 token」等价于「压缩文本」，以及它如何连接到困惑度与后续的 DPO。

## 课程集数与本仓库章节对照

| 3Blue1Brown 集数 | 核心直觉与知识点 | 本仓库归档文档 | 对应的代码/章节 |
| --- | --- | --- | --- |
| Ch1 *But what is a Neural Network?* | 神经元激活、权重 = 模式匹配器、偏置 = 触发阈值 | [神经网络与优化直觉](neural-networks-and-optimization.md) | [ch01](../ch01/README.md)、[appendix-A](../appendix-A/README.md)（步骤 3） |
| 交互篇 *Analyzing our neural network* | 实际学到的权重 ≠ 人类直觉特征；分布外（OOD）输入下的高置信度误判 | [神经网络与优化直觉](neural-networks-and-optimization.md) | [ch06](../ch06/README.md)（步骤 4、6） |
| Ch2 *Gradient descent, how neural networks learn* | 高维损失地形（Cost Landscape）、局部极小值、学习率步长与震荡 | [神经网络与优化直觉](neural-networks-and-optimization.md) | [appendix-D](../appendix-D/README.md)（步骤 2） |
| Ch3–Ch4 *Backpropagation*（直觉与微积分） | 「期望改变方向（nudge）」的加权投票、Mini-batch SGD、链式法则 | [神经网络与优化直觉](neural-networks-and-optimization.md) | [appendix-A](../appendix-A/README.md)（步骤 2、4）、[ch05](../ch05/README.md)（步骤 3） |
| Ch5 *Transformers, the tech behind LLMs* | 高维语义方向、残差流（Residual Stream）、Unembedding 点积对齐、Temperature | [Transformer 几何直觉与残差流](transformer-geometry-and-residual-stream.md) | [ch02](../ch02/README.md)（步骤 6）、[ch04](../ch04/README.md)（步骤 4–6）、[ch05](../ch05/README.md)（步骤 4） |
| Ch6 *Attention in transformers, step-by-step* | 上下文消歧（如 `bank`）、Q/K/V、$W_V + W_O$ 的低秩瓶颈、Self vs Cross-Attention | [Transformer 几何直觉与残差流](transformer-geometry-and-residual-stream.md) | [ch03](../ch03/README.md)、[appendix-E](../appendix-E/README.md)（低秩关联） |
| Ch7 *How might LLMs store facts?* | MLP 作为键值记忆与逻辑 AND 门、高维空间与叠加（Superposition） | [Transformer 几何直觉与残差流](transformer-geometry-and-residual-stream.md) | [ch04](../ch04/README.md)（步骤 3 `FeedForward`） |
| *But what is Cross-Entropy?*（Compression is Intelligence, Part 2） | 平均编码长度与压缩率、信息熵 $H(P)$、交叉熵 $H(P, Q)$、KL 散度 $D_{\text{KL}}(P \| Q)$ | [交叉熵、压缩与 KL 散度](cross-entropy-and-compression.md) | [ch05](../ch05/README.md)（步骤 1）、[TODO（DPO bonus）](../TODO.md) |

## 目录

- [neural-networks-and-optimization.md](neural-networks-and-optimization.md) — 基础神经网络、损失地形、Mini-batch SGD 与反向传播直觉
- [transformer-geometry-and-residual-stream.md](transformer-geometry-and-residual-stream.md) — 嵌入几何、残差流、低秩注意力与 MLP 事实存储
- [cross-entropy-and-compression.md](cross-entropy-and-compression.md) — 交叉熵的信息论含义、压缩视角与 KL 散度
