"""ch04：GPT 模型。

从 ch04/ch04.ipynb 沉淀下来的最终实现（笔记和实验记录见 ch04/README.md）：

- GELU：tanh 近似，GPT-2 训练时用的就是它（步骤 3）
- LayerNorm：对最后一维做层归一化，可训练的 scale / shift（步骤 2）
- FeedForward：放大 4 倍 → GELU → 压回（步骤 3）
- TransformerBlock：Pre-LN 的块，注意力用 llm_lab.ch03.MultiHeadAttention（步骤 5）
- GPTModel：embedding → dropout → n_layers 个块 → final_norm → 输出层（步骤 6）
- generate_text_simple：贪心解码（步骤 6）
- GPT_CONFIG_124M：书里的 124M 配置（context_length = 1024，qkv_bias = False）

属性名都沿用书里的（tok_emb、pos_emb、trf_blocks、att、ff、norm1、norm2、final_norm、out_head、scale / shift），
state_dict 的 key 和形状与 rasbt 的 checkpoint（HF 上的 rasbt/gpt2-from-scratch-pytorch）完全相同，
所以 ch05 起可以直接加载它。

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch04.py

对照测试在 tests/test_ch04.py：nn.LayerNorm、nn.GELU(approximate="tanh")、nn.TransformerEncoderLayer(norm_first=True)、
HF 的 GPT2LMHeadModel（参数量），以及书里公布的数值。

和书里的写法比，有一处有意的不同：
- GELU 用 math.sqrt(2 / math.pi)，书里用 torch.sqrt(torch.tensor(2.0 / torch.pi))，数学上一样，只是不用每次建一个张量。
"""

import math

import torch
from torch import nn

from llm_lab.ch03 import MultiHeadAttention

__all__ = [
    "GELU",
    "GPT_CONFIG_124M",
    "FeedForward",
    "GPTModel",
    "LayerNorm",
    "TransformerBlock",
    "generate_text_simple",
]

GPT_CONFIG_124M = {
    "vocab_size": 50257,  # GPT-2 的 BPE 词表
    "context_length": 1024,  # 最大上下文长度 = 位置 embedding 表的行数
    "emb_dim": 768,  # 每个 token 的向量维度
    "n_heads": 12,  # 多头注意力的头数
    "n_layers": 12,  # Transformer 块的个数
    "drop_rate": 0.1,  # dropout 的丢弃概率
    "qkv_bias": False,  # Q / K / V 的线性层要不要偏置（OpenAI 原版带偏置，加载预训练权重时要改成 True）
}


class LayerNorm(nn.Module):
    """对最后一维（emb_dim）做层归一化，再乘 scale 加 shift。

    方差用有偏的（除以 n），和 nn.LayerNorm、GPT-2 一致；eps 加在根号里面，防止方差为 0 时除以 0。
    """

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))  # 初始 1：一开始不改变尺度
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # 初始 0：一开始不平移

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # 有偏方差，和 nn.LayerNorm 一致
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """GELU 的 tanh 近似（GPT-2 训练时用的就是它）：和 nn.GELU(approximate="tanh") 一致，与精确版最多差 5e-4。"""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    """放大 4 倍 → GELU → 压回 emb_dim。输入输出形状相同：(b, n, emb_dim)。

    属性 layers 和下标 0、2（GELU 在 1，没有参数）对应 checkpoint 里的 ff.layers.0、ff.layers.2。
    """

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """GPT-2 的 Transformer 块（Pre-LN）：x = x + dropout(att(norm1(x)))，再 x = x + dropout(ff(norm2(x)))。

    LayerNorm 在分支里、捷径上没有：捷径是一条干净的恒等路径（ch04 步骤 4）。
    """

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # 子层 1：注意力
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # 子层 2：前馈网络
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


class GPTModel(nn.Module):
    """GPT-2：token + 位置 embedding → dropout → n_layers 个 TransformerBlock → final_norm → 输出层（logits）。

    输入 token ID (b, n)，n 不能超过 context_length；输出 logits (b, n, vocab_size)。
    输出层是独立的一份权重（没有 weight tying），所以 GPT_CONFIG_124M 的参数量是 163,009,536，不是名字里的 124M。
    """

    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        seq_len = in_idx.shape[1]
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len, device=in_idx.device))  # (b, n, d)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """贪心解码。idx: (batch, n_tokens) 的 token ID；返回 (batch, n_tokens + max_new_tokens)。

    生成前要 model.eval()（关掉 dropout）。每一步都把当前序列整个过一遍模型（没有 KV cache）。
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]  # 超出上下文长度时，只保留最后 context_size 个

        with torch.no_grad():
            logits = model(idx_cond)  # (b, n, vocab)

        logits = logits[:, -1, :]  # 只看最后一个位置：(b, vocab)
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # 概率最大的 token：(b, 1)
        idx = torch.cat((idx, idx_next), dim=1)  # 追加：(b, n + 1)

    return idx
