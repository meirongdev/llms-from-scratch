# Ch05 · 在无标注数据上预训练（Pretraining on Unlabeled Data）

## 参考

- [ch05.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [gpt_train.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_train.py)
- [gpt_generate.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_generate.py)
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/ch05.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch05.py)
- 本章全部材料（含 bonus）：[ch05](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05)
- 现代实现对照：加载权重后和 HF `GPT2LMHeadModel.from_pretrained("openai-community/gpt2")` 对比 logits；训练加速：`torch.autocast("mps", dtype=torch.bfloat16)`、`torch.compile`。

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

- PyTorch 文档 [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)：看清它接收什么形状的 logits 和 targets，这是本章最容易出形状错误的地方。
- [Appendix A](../appendix-A/README.md) 的 A.4（自动求导）、A.7（训练循环）、A.8（保存与加载模型）。
- Andrej Karpathy 的 [Zero to Hero](https://karpathy.ai/zero-to-hero.html)：看他怎么写训练循环、怎么采样生成。

## 笔记

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |

## 疑问
