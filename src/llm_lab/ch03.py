"""ch03：注意力机制。

从 ch03/ch03.ipynb 沉淀下来的最终实现（笔记和实验记录见 ch03/README.md）：

- SelfAttention：带可训练 Q / K / V 的缩放点积自注意力，没有掩码（notebook 步骤 4）
- CausalAttention：加上因果掩码和 dropout，支持 batch（步骤 5）
- MultiHeadAttentionWrapper：把 CausalAttention 并排放 num_heads 份，用 for 循环，只用来理解多头（步骤 6）
- MultiHeadAttention：一组大权重 + 拆头 + out_proj，后面的章节（GPT 模型）用这个（步骤 6）

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch03.py

对照测试在 tests/test_ch03.py：F.scaled_dot_product_attention、nn.MultiheadAttention。

和书里的写法比，有两处有意的不同：
- SelfAttention 用 transpose(-2, -1) 而不是 .T，所以 (n, d_in) 和 (b, n, d_in) 的输入都能处理（notebook 步骤 4 的 4.7）。
- MultiHeadAttention 用 ValueError 而不是 assert 检查 d_out 能否被 num_heads 整除（assert 在 python -O 下会被去掉）。
"""

import torch
from torch import nn

__all__ = ["CausalAttention", "MultiHeadAttention", "MultiHeadAttentionWrapper", "SelfAttention"]


class SelfAttention(nn.Module):
    """带可训练 Q / K / V 的缩放点积自注意力，没有掩码：每个词能看到所有词。

    x: (n, d_in) 或 (b, n, d_in)；输出: (..., n, d_out)。
    """

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(-2, -1)  # (..., n, n)；不用 .T：它会把所有维度反过来，只适合 2 维
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        return attn_weights @ values


class CausalAttention(nn.Module):
    """因果自注意力：位置 i 只能看到位置 <= i，softmax 之后做 dropout。

    x: (b, n, d_in)，n 不能超过 context_length；输出: (b, n, d_out)。
    因果掩码存成 buffer：不是可训练参数，但会随 .to(device) 移动、进 state_dict()。
    dropout 只在 train 模式下生效，推理前要 .eval()。
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, qkv_bias: bool = False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        # True = 要遮住（对角线以上）。diagonal=1 保证对角线不被遮，每行至少有一个位置可看，否则整行 -inf 会得到 nan
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens = x.shape[-2]
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(-2, -1)  # (b, n, n)
        attn_scores = attn_scores.masked_fill(self.mask[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ values


class MultiHeadAttentionWrapper(nn.Module):
    """多头注意力的朴素版：num_heads 个 CausalAttention 并排，输出沿最后一维拼接。

    注意这里的 d_out 是每个头的输出维度，总输出是 (b, n, num_heads * d_out)。
    for 循环一个头一个头地算，只用来理解「多头是什么」，实际用 MultiHeadAttention。
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, num_heads: int, qkv_bias: bool = False):
        super().__init__()
        # 必须用 ModuleList：普通 Python 列表里的模块不会被登记，参数不会出现在 .parameters() 里
        self.heads = nn.ModuleList([CausalAttention(d_in, d_out, context_length, dropout, qkv_bias) for _ in range(num_heads)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(x) for head in self.heads], dim=-1)


class MultiHeadAttention(nn.Module):
    """多头因果注意力：一组大权重，用 view + transpose 拆头，一次批量矩阵乘法算完所有头。

    d_out 是所有头拼起来的总维度，必须能被 num_heads 整除；每个头的维度 head_dim = d_out // num_heads。
    x: (b, n, d_in)，n 不能超过 context_length；输出: (b, n, d_out)。

    形状：(b, n, d_out) -> (b, n, h, head_dim) -> (b, h, n, head_dim) -> 分数 (b, h, n, n)
    -> (b, h, n, head_dim) -> (b, n, d_out)。缩放用 head_dim，不是 d_out。
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, num_heads: int, qkv_bias: bool = False):
        super().__init__()
        if d_out % num_heads != 0:
            raise ValueError(f"d_out ({d_out}) 必须能被 num_heads ({num_heads}) 整除")
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # 把各头拼接后的结果再线性组合一次
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, _ = x.shape

        # 一次投影出所有头的 Q / K / V，再拆头
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)  # (b, h, n, n)：每个头一张分数矩阵
        attn_scores = attn_scores.masked_fill(self.mask[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 合并头：transpose 之后内存不连续，view 前要 contiguous()（或直接用 reshape）
        # 漏掉 transpose 直接 view 不会报错，但词和头的数据会被搅在一起
        context = (attn_weights @ values).transpose(1, 2)  # (b, n, h, head_dim)
        context = context.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)
