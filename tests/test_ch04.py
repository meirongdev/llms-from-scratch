"""ch04：GPT 模型的对照测试。

自己手写的零件，和 PyTorch 内置的 nn.LayerNorm、nn.GELU(approximate="tanh")、nn.TransformerEncoderLayer(norm_first=True)、
HF 的 GPT2LMHeadModel（参数量）等价；再加上「性质」的测试（因果性、逐 token 独立、分支置零则恒等），
rasbt 的 checkpoint 的 key 和形状，以及书里公布的数值（来自 ch04/ch04.ipynb 的逐位核对）。
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from llm_lab.ch04 import GELU, GPT_CONFIG_124M, FeedForward, GPTModel, LayerNorm, TransformerBlock, generate_text_simple

SMALL = {"vocab_size": 100, "context_length": 16, "emb_dim": 32, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ---------------------------------------------------------------- LayerNorm


@pytest.mark.parametrize("shape", [(5, 6), (2, 4, 32)], ids=["2d", "batched"])
def test_layer_norm_matches_nn_layer_norm(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape) * 5 + 3  # 故意放大并平移
    torch.testing.assert_close(LayerNorm(shape[-1])(x), nn.LayerNorm(shape[-1])(x))


def test_layer_norm_normalizes_each_token_independently():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 32) * 5 + 3
    y = LayerNorm(32)(x)
    torch.testing.assert_close(y.mean(dim=-1), torch.zeros(2, 4), atol=1e-5, rtol=0)
    torch.testing.assert_close(y.var(dim=-1, unbiased=False), torch.ones(2, 4), atol=1e-3, rtol=0)  # eps 让方差略小于 1

    # 一个样本的结果不依赖 batch 里的其他样本（和 BatchNorm 不同）
    torch.testing.assert_close(LayerNorm(32)(x[:1]), y[:1])


def test_layer_norm_uses_biased_variance():
    # 有偏（除以 n）和无偏（除以 n-1）差一个固定的倍数；n 小的时候很明显
    x = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    biased = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-5)
    unbiased = (x - x.mean()) / torch.sqrt(x.var(unbiased=True) + 1e-5)
    torch.testing.assert_close(LayerNorm(4)(x), biased)
    assert not torch.allclose(LayerNorm(4)(x), unbiased, atol=1e-3)


def test_layer_norm_eps_prevents_nan_for_constant_vectors():
    out = LayerNorm(4)(torch.full((1, 4), 3.0))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros(1, 4))


def test_layer_norm_parameters_are_scale_and_shift():
    ln = LayerNorm(768)
    assert [(name, tuple(p.shape)) for name, p in ln.named_parameters()] == [("scale", (768,)), ("shift", (768,))]
    assert n_params(ln) == 2 * 768
    torch.testing.assert_close(ln.scale, torch.ones(768))  # 初始是 1 和 0：一开始就是纯归一化
    torch.testing.assert_close(ln.shift, torch.zeros(768))


# ---------------------------------------------------------------- GELU


def test_gelu_matches_pytorch_tanh_approximation():
    x = torch.linspace(-6, 6, 1001)
    torch.testing.assert_close(GELU()(x), nn.GELU(approximate="tanh")(x))


def test_gelu_differs_from_exact_gelu_by_less_than_5e_4():
    x = torch.linspace(-6, 6, 100001)
    diff = (GELU()(x) - nn.GELU()(x)).abs()  # nn.GELU() 默认是精确版（erf）
    assert 0 < diff.max() < 5e-4


def test_gelu_shape_facts_from_the_book():
    # 非单调：最小值约 -0.17，在 x ≈ -0.75；大正数时 ≈ x，大负数时 → 0
    x = torch.linspace(-3, 3, 600001)
    y = GELU()(x)
    assert y.min().item() == pytest.approx(-0.17, abs=1e-3)
    assert x[y.argmin()].item() == pytest.approx(-0.75, abs=1e-2)
    torch.testing.assert_close(GELU()(torch.tensor([10.0, -10.0])), torch.tensor([10.0, 0.0]), atol=1e-6, rtol=0)


# ---------------------------------------------------------------- FeedForward


def test_feed_forward_shape_and_state_dict_keys():
    ffn = FeedForward(SMALL)
    assert ffn(torch.randn(2, 3, 32)).shape == (2, 3, 32)
    assert list(ffn.state_dict()) == ["layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias"]  # GELU 在下标 1，没有参数
    assert ffn.layers[0].weight.shape == (4 * 32, 32)
    assert ffn.layers[2].weight.shape == (32, 4 * 32)


def test_feed_forward_processes_every_token_independently():
    torch.manual_seed(0)
    ffn = FeedForward(SMALL)
    x1 = torch.randn(1, 4, 32)
    x2 = x1.clone()
    x2[0, 2] = torch.randn(32)  # 只改位置 2
    change = (ffn(x2) - ffn(x1)).abs().amax(dim=-1)[0]
    assert change[2] > 0
    assert torch.equal(change[[0, 1, 3]], torch.zeros(3))  # 其他位置完全不动


def test_feed_forward_parameter_count_matches_the_book():
    assert n_params(FeedForward(GPT_CONFIG_124M)) == 4_722_432  # (768×3072 + 3072) + (3072×768 + 768)


# ---------------------------------------------------------------- TransformerBlock

# rasbt/gpt2-from-scratch-pytorch 的 gpt2-small-124M.safetensors 里，第 0 个块（trf_blocks.0.*）的 key 和形状
RASBT_BLOCK_KEYS = {
    "att.W_key.bias": (768,),
    "att.W_key.weight": (768, 768),
    "att.W_query.bias": (768,),
    "att.W_query.weight": (768, 768),
    "att.W_value.bias": (768,),
    "att.W_value.weight": (768, 768),
    "att.mask": (1024, 1024),
    "att.out_proj.bias": (768,),
    "att.out_proj.weight": (768, 768),
    "ff.layers.0.bias": (3072,),
    "ff.layers.0.weight": (3072, 768),
    "ff.layers.2.bias": (768,),
    "ff.layers.2.weight": (768, 3072),
    "norm1.scale": (768,),
    "norm1.shift": (768,),
    "norm2.scale": (768,),
    "norm2.shift": (768,),
}


def to_pytorch_layer(block: TransformerBlock, cfg: dict) -> nn.TransformerEncoderLayer:
    """造一个 nn.TransformerEncoderLayer（Pre-LN），把我们块的权重按对应关系拷进去。"""
    d = cfg["emb_dim"]
    ref = nn.TransformerEncoderLayer(
        d_model=d,
        nhead=cfg["n_heads"],
        dim_feedforward=4 * d,
        dropout=0.0,
        activation=GELU(),
        layer_norm_eps=1e-5,
        batch_first=True,
        norm_first=True,
    )
    att, zeros = block.att, torch.zeros(d)
    with torch.no_grad():
        ref.norm1.weight.copy_(block.norm1.scale)
        ref.norm1.bias.copy_(block.norm1.shift)
        ref.norm2.weight.copy_(block.norm2.scale)
        ref.norm2.bias.copy_(block.norm2.shift)
        ref.self_attn.in_proj_weight.copy_(torch.cat([att.W_query.weight, att.W_key.weight, att.W_value.weight]))
        ref.self_attn.in_proj_bias.copy_(
            torch.cat([lin.bias if lin.bias is not None else zeros for lin in (att.W_query, att.W_key, att.W_value)])
        )
        ref.self_attn.out_proj.weight.copy_(att.out_proj.weight)
        ref.self_attn.out_proj.bias.copy_(att.out_proj.bias)
        ref.linear1.weight.copy_(block.ff.layers[0].weight)
        ref.linear1.bias.copy_(block.ff.layers[0].bias)
        ref.linear2.weight.copy_(block.ff.layers[2].weight)
        ref.linear2.bias.copy_(block.ff.layers[2].bias)
    return ref.eval()


@pytest.mark.parametrize("qkv_bias", [False, True])
def test_transformer_block_matches_pytorch_pre_ln_encoder_layer(qkv_bias):
    cfg = {**SMALL, "qkv_bias": qkv_bias}
    torch.manual_seed(1)
    block = TransformerBlock(cfg).eval()
    with torch.no_grad():  # 偏置、LayerNorm 的 scale / shift 默认是 0 / 1，随机一下，对应关系错了才会被发现
        for p in block.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    ref = to_pytorch_layer(block, cfg)

    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        expected = ref(x, src_mask=nn.Transformer.generate_square_subsequent_mask(10), is_causal=True)
        torch.testing.assert_close(block(x), expected, atol=1e-5, rtol=1e-4)


def test_transformer_block_future_tokens_do_not_leak():
    torch.manual_seed(0)
    block = TransformerBlock(SMALL).eval()
    x1 = torch.randn(1, 6, 32)
    x2 = x1.clone()
    x2[0, 5] = torch.randn(32)  # 只改最后一个 token
    with torch.no_grad():
        change = (block(x2) - block(x1)).abs().amax(dim=-1)[0]
    assert torch.equal(change[:5], torch.zeros(5))  # 前面位置的输出严格不变
    assert change[5] > 0


def test_transformer_block_branches_zeroed_is_identity():
    # LayerNorm 在分支里、捷径上没有变换：两个分支的最后一层置零，块就是恒等函数
    torch.manual_seed(0)
    block = TransformerBlock(SMALL).eval()
    with torch.no_grad():
        for p in (block.att.out_proj.weight, block.att.out_proj.bias, block.ff.layers[2].weight, block.ff.layers[2].bias):
            p.zero_()
        x = torch.randn(2, 5, 32)
        assert torch.equal(block(x), x)


def test_transformer_block_dropout_only_in_train_mode():
    torch.manual_seed(0)
    block = TransformerBlock({**SMALL, "drop_rate": 0.5})
    x = torch.randn(2, 5, 32)
    block.train()
    assert not torch.allclose(block(x), block(x))
    block.eval()
    assert torch.equal(block(x), block(x))
    assert [name for name, m in block.named_modules() if isinstance(m, nn.Dropout)] == ["att.dropout", "drop_shortcut"]


@pytest.mark.parametrize(("qkv_bias", "n"), [(False, 7_085_568), (True, 7_087_872)])
def test_transformer_block_parameter_count_matches_the_book(qkv_bias, n):
    assert n_params(TransformerBlock({**GPT_CONFIG_124M, "qkv_bias": qkv_bias})) == n


def test_transformer_block_state_dict_matches_rasbt_checkpoint():
    block = TransformerBlock({**GPT_CONFIG_124M, "qkv_bias": True})
    assert {k: tuple(v.shape) for k, v in block.state_dict().items()} == RASBT_BLOCK_KEYS


# ---------------------------------------------------------------- GPTModel


def test_gpt_model_output_shape_and_attribute_names():
    model = GPTModel(SMALL)
    assert model(torch.randint(0, 100, (2, 7))).shape == (2, 7, 100)
    top_level = {name for name, _ in model.named_children()}
    assert top_level == {"tok_emb", "pos_emb", "drop_emb", "trf_blocks", "final_norm", "out_head"}  # 和 rasbt 的 checkpoint 对得上


def test_gpt_model_rejects_sequences_longer_than_context_length():
    model = GPTModel(SMALL)
    with pytest.raises(IndexError):  # 位置 embedding 表只有 context_length 行
        model(torch.randint(0, 100, (1, SMALL["context_length"] + 1)))


def test_gpt_model_future_tokens_do_not_leak():
    torch.manual_seed(0)
    model = GPTModel(SMALL).eval()
    x1 = torch.randint(0, 100, (1, 8))
    x2 = x1.clone()
    x2[0, 7] = (x1[0, 7] + 1) % 100
    with torch.no_grad():
        change = (model(x2) - model(x1)).abs().amax(dim=-1)[0]
    assert torch.equal(change[:7], torch.zeros(7))
    assert change[7] > 0


def test_gpt_model_matches_book_values():
    # 书 4.6：torch.manual_seed(123)；GPTModel(GPT_CONFIG_124M)（train 模式，dropout 生效）；batch 是 "Every effort moves you" / "Every day holds a"
    batch = torch.tensor([[6109, 3626, 6100, 345], [6109, 1110, 6622, 257]])
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    logits = model(batch)
    assert logits.shape == (2, 4, 50257)
    torch.testing.assert_close(logits[0, 0, :3], torch.tensor([0.3613, 0.4222, -0.0711]), atol=1e-4, rtol=0)
    torch.testing.assert_close(logits[0, 0, -3:], torch.tensor([0.3483, 0.4661, -0.2838]), atol=1e-4, rtol=0)
    torch.testing.assert_close(logits[1, 3, :3], torch.tensor([-0.1565, 0.3926, 0.3288]), atol=1e-4, rtol=0)

    assert n_params(model) == 163_009_536  # 书里数出来的：比名字里的 124M 多一份输出层
    assert n_params(model) - n_params(model.out_head) == 124_412_160  # 去掉输出层（weight tying）

    # 书 4.7：eval()、贪心，Hello, I am 加 6 个 token（乱码，因为没训练）
    model.eval()
    out = generate_text_simple(model, torch.tensor([[15496, 11, 314, 716]]), max_new_tokens=6, context_size=1024)
    assert out.tolist() == [[15496, 11, 314, 716, 27018, 24086, 47843, 30961, 42348, 7267]]


GPT2_SIZES = {"gpt2": (768, 12, 12), "gpt2-medium": (1024, 24, 16), "gpt2-large": (1280, 36, 20), "gpt2-xl": (1600, 48, 25)}


@pytest.mark.parametrize("name", list(GPT2_SIZES))
def test_parameter_count_matches_hf_gpt2_lm_head_model(name):
    # 绑定 weight tying + Q/K/V 带偏置的 GPTModel，参数量和 HF 的 GPT2LMHeadModel 完全相同（meta 设备：只记录形状，不分配内存）
    d, n_layers, n_heads = GPT2_SIZES[name]
    cfg = {**GPT_CONFIG_124M, "emb_dim": d, "n_layers": n_layers, "n_heads": n_heads, "qkv_bias": True}
    with torch.device("meta"):
        ours = GPTModel(cfg)
        ours.out_head.weight = ours.tok_emb.weight
        hf = GPT2LMHeadModel(GPT2Config(n_embd=d, n_layer=n_layers, n_head=n_heads, n_positions=1024, vocab_size=50257))
    assert n_params(ours) == n_params(hf)


def test_parameter_count_without_weight_tying_is_one_output_layer_more():
    cfg = {**GPT_CONFIG_124M, "qkv_bias": True}
    with torch.device("meta"):
        untied = GPTModel(cfg)
    assert n_params(untied) == 124_439_808 + 50257 * 768  # GPT-2 的 124,439,808 加上独立的一份输出层


# ---------------------------------------------------------------- generate_text_simple


def test_generate_text_simple_is_greedy_argmax():
    torch.manual_seed(0)
    model = GPTModel(SMALL).eval()
    idx = torch.randint(0, 100, (2, 4))
    out = generate_text_simple(model, idx, max_new_tokens=5, context_size=16)
    assert out.shape == (2, 9)
    assert torch.equal(out[:, :4], idx)  # 提示词原样保留

    expected = idx
    with torch.no_grad():
        for _ in range(5):  # 手写一遍：每步取最后一个位置的 argmax
            expected = torch.cat([expected, model(expected)[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
    assert torch.equal(out, expected)
    assert torch.equal(out, generate_text_simple(model, idx, max_new_tokens=5, context_size=16))  # 确定的：没有随机性


def test_generate_text_simple_crops_the_context():
    torch.manual_seed(0)
    model = GPTModel(SMALL).eval()
    idx = torch.randint(0, 100, (1, 6))
    out = generate_text_simple(model, idx, max_new_tokens=4, context_size=4)  # 序列超过 4 之后，模型只看最后 4 个 token

    expected = idx
    with torch.no_grad():
        for _ in range(4):
            expected = torch.cat([expected, model(expected[:, -4:])[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
    assert torch.equal(out, expected)
    with torch.no_grad():  # 如果不裁剪，位置 embedding 越界：长度 17 > context_length 16
        long_idx = torch.randint(0, 100, (1, 16))
        assert generate_text_simple(model, long_idx, 1, context_size=16).shape == (1, 17)
        with pytest.raises(IndexError):
            model(torch.cat([long_idx, long_idx[:, :1]], dim=1))


def test_gelu_module_is_used_inside_the_feed_forward_and_matches_functional_gelu():
    ffn = FeedForward(SMALL)
    x = torch.randn(2, 3, 32)
    expected = ffn.layers[2](F.gelu(ffn.layers[0](x), approximate="tanh"))
    torch.testing.assert_close(ffn(x), expected)
    assert n_params(ffn) == (32 * 128 + 128) + (128 * 32 + 32)
