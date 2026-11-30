"""ch03：注意力的对照测试。

自己手写的注意力，和 PyTorch 内置的 F.scaled_dot_product_attention、nn.MultiheadAttention 等价；
再加上因果性这类「性质」的测试，以及书里公布的数值（来自 ch03/ch03.ipynb 的逐位核对）。
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_lab.ch03 import CausalAttention, MultiHeadAttention, MultiHeadAttentionWrapper, SelfAttention

# 书 3.3 节的 6 个词，每个词 3 维向量（Your journey starts with one step）
BOOK_INPUTS = torch.tensor(
    [
        [0.43, 0.15, 0.89],
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55],
    ]
)


def causal_mask(n: int) -> torch.Tensor:
    """True = 不许看（对角线以上），和 nn.MultiheadAttention 的 bool attn_mask 约定一致。"""
    return torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)


def split_heads(t: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(b, n, d) -> (b, h, n, d / h)"""
    b, n, d = t.shape
    return t.view(b, n, num_heads, d // num_heads).transpose(1, 2)


# ---------------------------------------------------------------- SelfAttention


@pytest.mark.parametrize("shape", [(6, 8), (2, 6, 8)], ids=["2d", "batched"])
def test_self_attention_matches_sdpa(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    sa = SelfAttention(d_in=8, d_out=4)
    expected = F.scaled_dot_product_attention(sa.W_query(x), sa.W_key(x), sa.W_value(x))
    torch.testing.assert_close(sa(x), expected)


@pytest.mark.parametrize("qkv_bias", [False, True])
def test_self_attention_parameter_count(qkv_bias):
    d_in, d_out = 8, 4
    n_params = sum(p.numel() for p in SelfAttention(d_in, d_out, qkv_bias=qkv_bias).parameters())
    assert n_params == 3 * d_in * d_out + (3 * d_out if qkv_bias else 0)


def test_self_attention_matches_book_values():
    # 书 3.4.2：torch.manual_seed(789)；sa_v2 = SelfAttention_v2(3, 2)；sa_v2(inputs)
    torch.manual_seed(789)
    out = SelfAttention(3, 2)(BOOK_INPUTS)
    expected = torch.tensor(
        [
            [-0.0739, 0.0713],
            [-0.0748, 0.0703],
            [-0.0749, 0.0702],
            [-0.0760, 0.0685],
            [-0.0763, 0.0679],
            [-0.0754, 0.0693],
        ]
    )
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=0)


# ---------------------------------------------------------------- CausalAttention


def test_causal_attention_matches_sdpa_is_causal():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    ca = CausalAttention(d_in=8, d_out=4, context_length=6, dropout=0.0)
    expected = F.scaled_dot_product_attention(ca.W_query(x), ca.W_key(x), ca.W_value(x), is_causal=True)
    torch.testing.assert_close(ca(x), expected)


def test_causal_attention_shorter_sequence_equals_prefix_of_longer_one():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    ca = CausalAttention(d_in=8, d_out=4, context_length=6, dropout=0.0)
    torch.testing.assert_close(ca(x[:, :4]), ca(x)[:, :4])


def test_causal_attention_future_tokens_do_not_leak():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    ca = CausalAttention(d_in=8, d_out=4, context_length=6, dropout=0.0)

    changed = x.clone()
    changed[:, 5] += 1.0  # 只改最后一个词
    before, after = ca(x), ca(changed)

    torch.testing.assert_close(after[:, :5], before[:, :5], rtol=0, atol=0)  # 前 5 个位置完全不变
    assert not torch.allclose(after[:, 5], before[:, 5])  # 最后一个位置变了


def test_causal_attention_mask_is_a_buffer_not_a_parameter():
    ca = CausalAttention(d_in=8, d_out=4, context_length=6, dropout=0.0)
    assert [name for name, _ in ca.named_parameters()] == ["W_query.weight", "W_key.weight", "W_value.weight"]
    assert [name for name, _ in ca.named_buffers()] == ["mask"]
    assert "mask" in ca.state_dict()
    torch.testing.assert_close(ca.mask, causal_mask(6))


def test_causal_attention_dropout_only_in_train_mode():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    no_dropout = CausalAttention(d_in=8, d_out=4, context_length=6, dropout=0.0)
    with_dropout = CausalAttention(d_in=8, d_out=4, context_length=6, dropout=0.5)
    with_dropout.load_state_dict(no_dropout.state_dict())

    assert not torch.allclose(with_dropout(x), with_dropout(x))  # train 模式：每次丢的位置不同
    with_dropout.eval()
    torch.testing.assert_close(with_dropout(x), with_dropout(x))  # eval 模式：确定
    torch.testing.assert_close(with_dropout(x), no_dropout(x))  # 且等于没有 dropout 的版本


# ---------------------------------------------------------------- MultiHeadAttention


def copy_into_nn_multihead_attention(mine: MultiHeadAttention, ref: nn.MultiheadAttention) -> None:
    """nn.MultiheadAttention 把 Q / K / V 的权重沿行摞成一个 in_proj_weight，顺序是 Q、K、V。"""
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.W_query.weight, mine.W_key.weight, mine.W_value.weight], dim=0))
        if mine.W_query.bias is None:
            ref.in_proj_bias.zero_()
        else:
            ref.in_proj_bias.copy_(torch.cat([mine.W_query.bias, mine.W_key.bias, mine.W_value.bias], dim=0))
        ref.out_proj.weight.copy_(mine.out_proj.weight)
        ref.out_proj.bias.copy_(mine.out_proj.bias)


@pytest.mark.parametrize("qkv_bias", [False, True])
@pytest.mark.parametrize("num_heads", [1, 2, 4])
def test_multi_head_attention_matches_nn_multihead_attention(num_heads, qkv_bias):
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)  # nn.MultiheadAttention 要求输入维度 == embed_dim，所以 d_in == d_out
    mine = MultiHeadAttention(d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=num_heads, qkv_bias=qkv_bias)
    # 默认权重的偏置是 0，换成随机值，才能真正检验偏置有没有对上
    if qkv_bias:
        with torch.no_grad():
            for linear in (mine.W_query, mine.W_key, mine.W_value, mine.out_proj):
                linear.bias.normal_()
    ref = nn.MultiheadAttention(embed_dim=8, num_heads=num_heads, dropout=0.0, batch_first=True)
    copy_into_nn_multihead_attention(mine, ref)

    expected, _ = ref(x, x, x, attn_mask=causal_mask(6), need_weights=False)
    torch.testing.assert_close(mine(x), expected)


@pytest.mark.parametrize("num_heads", [1, 2, 4])
def test_multi_head_attention_matches_sdpa_four_dim_input(num_heads):
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    mine = MultiHeadAttention(d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=num_heads)

    q, k, v = (split_heads(w(x), num_heads) for w in (mine.W_query, mine.W_key, mine.W_value))
    heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (b, h, n, head_dim)
    expected = mine.out_proj(heads.transpose(1, 2).reshape(2, 6, 8))
    torch.testing.assert_close(mine(x), expected)


def test_multi_head_attention_equals_wrapper_when_weights_are_stacked():
    """拆头版 = 并排版：并排版各头的权重沿行摞起来就是拆头版的大权重（out_proj 设成恒等映射）。"""
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    wrapper = MultiHeadAttentionWrapper(d_in=8, d_out=2, context_length=6, dropout=0.0, num_heads=4)
    fused = MultiHeadAttention(d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=4)

    with torch.no_grad():
        for name in ("W_query", "W_key", "W_value"):
            getattr(fused, name).weight.copy_(torch.cat([getattr(head, name).weight for head in wrapper.heads], dim=0))
        fused.out_proj.weight.copy_(torch.eye(8))
        fused.out_proj.bias.zero_()

    torch.testing.assert_close(fused(x), wrapper(x))


def test_multi_head_attention_wrapper_registers_every_head():
    """各头必须放进 nn.ModuleList：用普通 list 的话，参数不会出现在 .parameters() 里，优化器看不到，权重悄悄不被训练。"""
    d_in, d_out, num_heads = 8, 2, 4
    wrapper = MultiHeadAttentionWrapper(d_in, d_out, context_length=6, dropout=0.0, num_heads=num_heads)
    assert len(list(wrapper.parameters())) == 3 * num_heads
    assert sum(p.numel() for p in wrapper.parameters()) == num_heads * 3 * d_in * d_out
    assert {"heads.0.W_query.weight", f"heads.{num_heads - 1}.W_value.weight", "heads.3.mask"} <= set(wrapper.state_dict())


def test_multi_head_attention_future_tokens_do_not_leak():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8)
    mha = MultiHeadAttention(d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=4)

    changed = x.clone()
    changed[:, 5] += 1.0
    before, after = mha(x), mha(changed)

    torch.testing.assert_close(after[:, :5], before[:, :5], rtol=0, atol=0)
    assert not torch.allclose(after[:, 5], before[:, 5])


def test_multi_head_attention_rejects_d_out_not_divisible_by_num_heads():
    with pytest.raises(ValueError, match="整除"):
        MultiHeadAttention(d_in=8, d_out=10, context_length=6, dropout=0.0, num_heads=3)


@pytest.mark.parametrize(("d", "num_heads", "n_params"), [(768, 12, 2_360_064), (1600, 25, 10_241_600)], ids=["gpt2-small", "gpt2-xl"])
def test_multi_head_attention_parameter_count_matches_gpt2(d, num_heads, n_params):
    # q / k / v 各 d*d（没有偏置），out_proj 是 d*d + d
    mha = MultiHeadAttention(d_in=d, d_out=d, context_length=1024, dropout=0.0, num_heads=num_heads)
    assert mha.head_dim == 64
    assert sum(p.numel() for p in mha.parameters()) == n_params == 3 * d * d + d * d + d


# ---------------------------------------------------------------- 书里公布的数值


def test_multi_head_attention_wrapper_matches_book_values():
    # 书 3.6.1：torch.manual_seed(123)；MultiHeadAttentionWrapper(d_in=3, d_out=2, context_length=6, dropout=0.0, num_heads=2)
    batch = torch.stack((BOOK_INPUTS, BOOK_INPUTS), dim=0)
    torch.manual_seed(123)
    out = MultiHeadAttentionWrapper(d_in=3, d_out=2, context_length=6, dropout=0.0, num_heads=2)(batch)
    expected = torch.tensor(
        [
            [-0.4519, 0.2216, 0.4772, 0.1063],
            [-0.5874, 0.0058, 0.5891, 0.3257],
            [-0.6300, -0.0632, 0.6202, 0.3860],
            [-0.5675, -0.0843, 0.5478, 0.3589],
            [-0.5526, -0.0981, 0.5321, 0.3428],
            [-0.5299, -0.1081, 0.5077, 0.3493],
        ]
    )
    assert out.shape == (2, 6, 4)
    torch.testing.assert_close(out[0], expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(out[1], expected, atol=1e-4, rtol=0)  # batch 里两句话相同，输出也相同
