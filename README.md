# llms-from-scratch 学习实验室

跟着 Sebastian Raschka 的《[Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch)》从零实现 GPT。**用最新的技术栈自己写，书的代码只作参考**，不作为依赖。

书的官方仓库：[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)

**范围**：这本书只到预训练（pretraining）和微调（finetuning，ch06 ~ ch07、附录 E）。后训练（post-training）里更进一步的内容，如推理时扩展（inference-time scaling）、带可验证奖励的强化学习（RLVR，GRPO）、蒸馏（distillation），不在这个仓库里，在作者的另一本书《[Build a Reasoning Model (From Scratch)](https://github.com/rasbt/reasoning-from-scratch)》里学。

## 技术栈

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| uv | ≥ 0.13.10 | 项目里有 `required-version` 约束；Python 用 uv 托管版，不受 `brew upgrade` 影响 |
| Python | 3.15 | |
| PyTorch | 2.15 | Apple Silicon 走 MPS，设备选择用 `torch.accelerator` |
| GPT-2 权重 | safetensors + `huggingface_hub` | 取代书里依赖 TensorFlow 的 `gpt_download.py` |
| 平台 | Apple Silicon macOS、Linux | `uv.lock` 只解析这两类，Intel Mac 和 Windows 不支持 |
| 对照实现 | PyTorch 内置模块、HF `transformers` 5 | 验证自己写的组件（`ref` 依赖组，默认安装） |

和书的配置相比：**没有 TensorFlow**，也**没有 `llms-from-scratch` 包**（它只支持 Python < 3.15）。书里的参考实现直接读 [pkg/llms_from_scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/pkg/llms_from_scratch)。

## 快速开始

```bash
uv sync                               # 安装依赖
curl -L -o data/the-verdict.txt \
  https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt   # ch02 起用的数据（不进 git）
uv run python scripts/check_env.py    # 自检：版本、MPS、bf16、SDPA、safetensors
uv run jupyter lab                    # 打开 JupyterLab
uv run pytest                         # 跑测试
uv run ruff check .                   # lint
```

VS Code：直接打开仓库，notebook 内核选 `.venv/bin/python`。

## 目录

```
ch01/ … ch07/, appendix-A|D|E/   每章的 notebook 和笔记（README.md），与书的目录一一对应
docs/                            概念与几何直觉补充归档（3Blue1Brown 神经网络系列，见 docs/README.md）
src/llm_lab/                     自己的实现，读完一章把稳定代码沉淀为 chXX.py
  ├── utils.py                   get_device()、DATA_DIR、MODELS_DIR
  ├── hub.py                     download_gpt2()：下载 GPT-2 safetensors 权重
  ├── ch02.py                    GPTDatasetV1、create_dataloader_v1：滑动窗口 + DataLoader
  ├── ch03.py                    注意力：SelfAttention、CausalAttention、MultiHeadAttention
  ├── ch04.py                    GPT 模型：LayerNorm、GELU、FeedForward、TransformerBlock、GPTModel、generate_text_simple
  ├── ch05.py                    损失、训练循环、generate（temperature + top-k）、加载 GPT-2 预训练权重
  ├── ch06.py                    分类微调：SMS 数据准备、SpamDataset、换头与冻结、取哪个位置分类、训练循环、classify_review
  ├── ch07.py                    指令微调：Alpaca 提示词、InstructionDataset、collate（-100、只对回复算损失）、generate_response、请评委打分
  ├── appendix_a.py              PyTorch 入门：NeuralNetwork、ToyDataset、toy_data、compute_accuracy
  └── appendix_d.py              训练循环进阶：warmup + 余弦衰减（调度器）、梯度裁剪、train_model、可接着训练的 checkpoint
tests/                           测试：拿自己的实现和 PyTorch/HF 的成熟实现对照
visualizations/                  动画讲解（浏览器直接打开）：llm-journey.html 全书全景，attention-why.html 注意力
scripts/check_env.py             环境自检
scripts/llm_journey_numbers.py   给全景动画取数（GPT-2 对 Every effort moves you 的预测）
scripts/attention_heads_probe.py GPT-2 small 的 144 个头：注意力模式 + 均值消融（ch03 步骤 6 补充的数字）
data/                            数据集（不进 git）
models/                          GPT-2 权重和训练出来的 checkpoint（不进 git）
```

## 学习流程

1. 读书，对照官方仓库里的 `chXX/01_main-chapter-code/chXX.ipynb`（每章 README 里有直达链接）
2. 在 `chXX/` 下建自己的 notebook **手敲一遍**，边敲边改参数做实验
3. 把本章最终代码整理进 `src/llm_lab/chXX.py`，后面的章节直接 `from llm_lab.chXX import ...`
4. 在 `tests/` 里和成熟实现对照，每章 README 的「现代实现对照」列了可以比的对象
5. 笔记和实验结论记在 `chXX/README.md`
6. 读不懂时：先看该章 README 的「前置知识与学习材料」（每章都有：这章需要先会什么、依赖前面哪几章），PyTorch 基础看 [appendix-A](appendix-A/README.md)；连基础概念都不熟的话，先看下面的「零基础学习路线」

对照测试的样子（以 ch04 为例：书里手写的 LayerNorm、GELU 和 PyTorch 内置模块等价，完整的在 [tests/test_ch04.py](tests/test_ch04.py)）：

```python
import torch
from torch import nn
from llm_lab.ch04 import GELU, LayerNorm


def test_layernorm_matches_pytorch():
    x = torch.randn(2, 4, 8)
    torch.testing.assert_close(LayerNorm(8)(x), nn.LayerNorm(8)(x))


def test_gelu_matches_pytorch():
    x = torch.linspace(-3, 3, 100)
    torch.testing.assert_close(GELU()(x), nn.GELU(approximate="tanh")(x))
```

## 零基础学习路线

没有数据科学或机器学习基础也可以学，**不需要先系统学完再开始**。这个仓库用到的基础，比「数据科学」听起来少得多，大部分只要「够用版」。下面按「什么时候需要」分层。各章具体要补什么，见每章 README 的「前置知识与学习材料」。

### 要先会什么

| 层 | 知识 | 学到什么程度就够 | 什么时候开始需要 |
| --- | --- | --- | --- |
| 必需 | Python 基础 | 变量、函数、列表和字典、循环、`class`（`__init__`、方法）、`import` | [ch02](ch02/README.md) 起 |
| 必需 | 张量与形状 | 形状 `(batch, seq, dim)`、索引切片、矩阵乘法 `@`、转置 | ch02 步骤 5–6；[ch03](ch03/README.md) 起大量使用 |
| 必需 | 线性代数（够用版） | 向量、**点积**、**矩阵乘法**、转置 | ch03（注意力 = 点积 + 矩阵乘法） |
| 用到再学 | 机器学习基本概念 | 监督学习、损失函数、训练集与验证集、过拟合、参数 vs 超参数、`batch` / `epoch` / 学习率 | [ch01](ch01/README.md) 读起来要；[ch05](ch05/README.md) 训练时必需 |
| 用到再学 | 概率（够用版） | 概率分布（softmax 的输出就是一个分布）、平均数与期望、交叉熵的直觉 | ch05 |
| 用到再学 | 微积分（够用版） | 导数 = 变化率；梯度 = 多变量的导数；梯度下降 = 沿着让损失变小的方向一步步改参数；反向传播 = 链式法则 | ch05 训练；ch02 步骤 6.4 |
| 用到再学 | 数据处理 | pandas 读 CSV、JSON、划分训练集和验证集 | [ch06](ch06/README.md)、[ch07](ch07/README.md) |
| 暂时不用 | 传统机器学习（决策树、SVM）、统计假设检验、复杂的数据可视化、分布式训练、特征值与矩阵分解 | | 这个仓库用不到 |

**最容易卡的不是统计学，而是张量形状**：能不能一眼看出 `(2, 3) @ (3, 4)` 的结果是 `(2, 4)`，能不能看懂 `(8, 4, 256)` 是什么意思。ch02 步骤 5–6 和 ch03 的绝大多数报错都出在这里，所以优先把形状练熟。

### 建议的补课路径

| 顺序 | 学什么 | 材料 |
| --- | --- | --- |
| 0 | Python 基础（已会可跳过） | [Python 官方中文教程](https://docs.python.org/zh-cn/3/tutorial/index.html)，重点看类和函数 |
| 1 | 神经网络的整体直觉：训练就是调参数让损失变小 | 3Blue1Brown [神经网络系列](https://www.3blue1brown.com/topics/neural-networks)；配套归档笔记见 [docs/](docs/README.md) |
| 2 | 向量、点积、矩阵乘法 | 3Blue1Brown [线性代数的本质](https://www.3blue1brown.com/topics/linear-algebra)，看前几集就够 |
| 3 | 数组和张量的操作 | [NumPy 快速入门](https://numpy.org/doc/stable/user/quickstart.html)；本仓库 [appendix-A](appendix-A/README.md) 的 A.2 |
| 4 | 自动求导、`nn.Module`、训练循环 | appendix-A 的 A.4、A.5、A.7；[PyTorch 官方入门教程](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) |
| 5 | 导数和梯度的直觉（做 ch05 前再学） | 3Blue1Brown [微积分的本质](https://www.3blue1brown.com/topics/calculus)，看前几集就够 |
| 6 | 概率直觉（做 ch05 前再学） | [Seeing Theory](https://seeing-theory.brown.edu/)（可视化的概率统计入门，英文） |

想要成体系的中文教材：[动手学深度学习](https://zh.d2l.ai/)。

各材料需要的学习时间因人而异，以通过下面的自测为准。

### 自测：补够了吗

1. `a` 的形状是 `(2, 3)`，`b` 是 `(3, 4)`，`a @ b` 的形状是什么？
2. 向量 `[1, 2, 3]` 和 `[4, 5, 6]` 的点积是多少？
3. softmax 的输出有什么性质？
4. 梯度下降的一步，是在做什么？
5. 训练集和验证集分别拿来干什么？为什么要分开？

<details>
<summary>参考答案</summary>

1. `(2, 4)`。规则：前一个矩阵的列数（3）要等于后一个的行数（3），结果取前一个的行数和后一个的列数。
2. 1×4 + 2×5 + 3×6 = 32。
3. 输出全是正数，并且加起来等于 1，所以可以当作概率分布。
4. 沿着让损失变小的方向（梯度的反方向），把参数改一点点；反复做，损失就一点点下降。
5. 训练集用来更新参数；验证集不参与更新，用来检查模型在没见过的数据上表现如何，判断有没有过拟合。要分开，是因为在训练过的数据上看，永远看不出过拟合。

</details>

能答出来，就可以放心往下学；答不上来的，回头看对应的那一行。

## 进度

剩下要做的事见 [TODO.md](TODO.md)；学过的知识点和它们之间的关系见 [KNOWLEDGE_MAP.md](KNOWLEDGE_MAP.md)。

- [x] Appendix A · PyTorch 入门（不熟 PyTorch 的话建议先读；用 PyTorch 2.15 的新写法重做，已沉淀为 `llm_lab.appendix_a`，有对照测试）
- [ ] Ch01 · 理解大语言模型
- [x] Ch02 · 处理文本数据（已沉淀为 `llm_lab.ch02`，有对照测试）
- [x] Ch03 · 编码注意力机制（已沉淀为 `llm_lab.ch03`，有对照测试）
- [x] Ch04 · 从零实现 GPT 模型（已沉淀为 `llm_lab.ch04`，有对照测试）
- [x] Ch05 · 在无标注数据上预训练（已沉淀为 `llm_lab.ch05`，有对照测试）
- [x] Ch06 · 微调做文本分类（已沉淀为 `llm_lab.ch06`，有对照测试）
- [x] Ch07 · 微调以遵循指令（已沉淀为 `llm_lab.ch07`，有对照测试）
- [x] Appendix D · 训练循环的进阶技巧（用 PyTorch 2.15 的调度器和裁剪 API 重做，和书里的手写版逐步对照；已沉淀为 `llm_lab.appendix_d`，有对照测试）
- [ ] Appendix E · 用 LoRA 做参数高效微调

## 注意事项

- **书的 notebook 不一定能在这个环境直接跑**：凡是 `from llms_from_scratch ...` 或用到 TensorFlow 的地方都会失败。它们是读的，不是跑的；自己的 notebook 里用自己的实现。
- **复现书里的数字**：用 CPU（`get_device(allow_mps=False)`）+ `torch.manual_seed(123)`。MPS 上同样的种子结果可能不同，见 [ch05/19_cpu_mps_differences](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/19_cpu_mps_differences)。新版 PyTorch 的数值也可能与书中略有出入，量级一致即可。
- **GPT-2 权重**（124M 约 550MB）：
  ```python
  from safetensors.torch import load_file
  from llm_lab import download_gpt2

  params = load_file(download_gpt2("gpt2"))  # 可选 gpt2 / gpt2-medium / gpt2-large / gpt2-xl
  ```
  key 是 HF 命名（`wte.weight`、`h.0.attn.c_attn.weight`…），把它们映射进自己的 `GPTModel` 是 ch05 的练习。
- **ch07 的评估**请本地的大模型当评委给回复打分。书里用 Ollama 跑 Llama 3 8B；本仓库用 oMLX（OpenAI 兼容的 MLX 推理服务）跑 Gemma 4 26B-A4B。换评委只要改 `llm_lab.ch07` 的 `JUDGE_URL`、`JUDGE_MODEL`、`JUDGE_OPTIONS`；分数只能和同一个评委打的分比较。
- 遇到问题先看官方的 [troubleshooting.md](https://github.com/rasbt/LLMs-from-scratch/blob/main/troubleshooting.md)。
