# Ch04 · 从零实现 GPT 模型（Implementing a GPT Model from Scratch）

## 参考

- [ch04.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb)
- [gpt.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/gpt.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch04.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch04.py)
- 本章全部材料（含 bonus）：[ch04](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04)
- 现代实现对照：`nn.LayerNorm`（书里的 LayerNorm 与它等价）、`nn.GELU(approximate="tanh")`；HF `transformers.GPT2Model`。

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
- [Appendix A](../appendix-A/README.md) 的 A.4（自动求导，理解 4.4 的梯度对比）和 A.5（`nn.Module`）。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
