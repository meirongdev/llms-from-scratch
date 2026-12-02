"""ch05：预训练的对照测试。

- 权重转换：用 HF 的 GPT2LMHeadModel（随机初始化的小模型，不需要下载）验证 convert_gpt2_state_dict / load_weights_into_gpt；
  有 models/gpt2/model.safetensors 时，再和真实的 GPT-2 权重对照（logits、贪心生成、书里的采样结果）。
- 损失、训练循环、生成：「性质」的测试（和手算一致、训练损失会降、eval 里没有随机性、top-k 每一行用自己的阈值……），
  以及书里公布的数值（来自 ch05/ch05.ipynb 的逐位核对）。
"""

import math

import matplotlib
import pytest
import tiktoken
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import GPT2Config, GPT2LMHeadModel

import llm_lab.ch05 as ch05
from llm_lab.ch02 import create_dataloader_v1
from llm_lab.ch04 import GPTModel, generate_text_simple
from llm_lab.ch05 import (
    calc_loss_batch,
    calc_loss_loader,
    convert_gpt2_state_dict,
    evaluate_model,
    generate,
    gpt2_config,
    load_pretrained_gpt2,
    load_weights_into_gpt,
    plot_losses,
    text_to_token_ids,
    token_ids_to_text,
    train_model_simple,
)
from llm_lab.hub import GPT2_REPOS
from llm_lab.utils import MODELS_DIR

matplotlib.use("Agg")

ENC = tiktoken.get_encoding("gpt2")
TINY = {"vocab_size": 100, "context_length": 32, "emb_dim": 32, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}
GPT2_FILE = MODELS_DIR / "gpt2" / "model.safetensors"
needs_gpt2 = pytest.mark.skipif(not GPT2_FILE.exists(), reason="需要 models/gpt2/model.safetensors（llm_lab.download_gpt2('gpt2') 下载）")
GPT2_MEDIUM_FILE = MODELS_DIR / "gpt2-medium" / "model.safetensors"
needs_gpt2_medium = pytest.mark.skipif(
    not GPT2_MEDIUM_FILE.exists(), reason="需要 models/gpt2-medium/model.safetensors（llm_lab.download_gpt2('gpt2-medium') 下载）"
)


def make_hf_model(seed: int = 0) -> GPT2LMHeadModel:
    """随机初始化的小 GPT-2。HF 默认把偏置和 LayerNorm 的 bias 设成 0、weight 设成 1，这里全部随机，映射错了才会被发现。"""
    torch.manual_seed(seed)
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=100, n_positions=32, n_embd=32, n_layer=2, n_head=4, activation_function="gelu_new"))
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(0, 0.2)
    return hf.eval()


def make_loader(n_batches=5, batch_size=2, seq=6, vocab=100, seed=0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (n_batches * batch_size, seq), generator=g)
    y = torch.randint(0, vocab, (n_batches * batch_size, seq), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


# ---------------------------------------------------------------- 文本 <-> token ID


def test_text_token_ids_roundtrip():
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    ids = text_to_token_ids(text, ENC)
    assert ids.shape == (1, len(ENC.encode(text, allowed_special={"<|endoftext|>"})))  # 加上了 batch 维
    assert 50256 in ids[0].tolist()  # <|endoftext|> 被当成特殊 token
    assert token_ids_to_text(ids, ENC) == text


# ---------------------------------------------------------------- 损失


def test_calc_loss_batch_matches_manual_cross_entropy():
    torch.manual_seed(0)
    model = GPTModel(TINY).eval()
    x, y = torch.randint(0, 100, (2, 6)), torch.randint(0, 100, (2, 6))
    with torch.no_grad():
        log_probs = torch.log_softmax(model(x), dim=-1)
        manual = -log_probs.gather(-1, y.unsqueeze(-1)).mean()  # 目标 token 的 log 概率，平均，取负
        torch.testing.assert_close(calc_loss_batch(x, y, model, "cpu"), manual)


def test_initial_loss_is_ln_vocab_plus_one_sixth():
    # ch05 步骤 2：随机初始化的 logits 方差约 1/3（out_head 默认权重 + final_norm 的输出），损失 ≈ ln V + σ²/2 = ln V + 1/6
    cfg = {"vocab_size": 1000, "context_length": 32, "emb_dim": 64, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}
    losses = []
    for seed in range(4):
        torch.manual_seed(seed)
        model = GPTModel(cfg).eval()
        x, y = torch.randint(0, 1000, (16, 32)), torch.randint(0, 1000, (16, 32))
        with torch.no_grad():
            logits = model(x)
            losses.append(calc_loss_batch(x, y, model, "cpu").item())
        assert logits.std().item() == pytest.approx(1 / math.sqrt(3), abs=0.05)
    assert sum(losses) / len(losses) == pytest.approx(math.log(1000) + 1 / 6, abs=0.1)


def test_calc_loss_loader_averages_batches():
    torch.manual_seed(0)
    model = GPTModel(TINY).eval()
    loader = make_loader(n_batches=5)
    with torch.no_grad():
        per_batch = [calc_loss_batch(x, y, model, "cpu").item() for x, y in loader]
        assert calc_loss_loader(loader, model, "cpu") == pytest.approx(sum(per_batch) / 5)
        assert calc_loss_loader(loader, model, "cpu", num_batches=2) == pytest.approx(sum(per_batch[:2]) / 2)
        assert calc_loss_loader(loader, model, "cpu", num_batches=99) == pytest.approx(sum(per_batch) / 5)  # 超过就取全部


def test_calc_loss_loader_of_an_empty_loader_is_nan():
    empty = DataLoader(TensorDataset(torch.empty(0, 6, dtype=torch.long), torch.empty(0, 6, dtype=torch.long)), batch_size=2)
    assert math.isnan(calc_loss_loader(empty, GPTModel(TINY), "cpu"))


def test_evaluate_model_uses_eval_mode_and_switches_back_to_train():
    torch.manual_seed(0)
    model = GPTModel({**TINY, "drop_rate": 0.5})
    loader = make_loader()
    model.train()
    x, y = next(iter(loader))
    assert calc_loss_batch(x, y, model, "cpu").item() != calc_loss_batch(x, y, model, "cpu").item()  # train 模式有 dropout，两次不同

    first = evaluate_model(model, loader, loader, "cpu", eval_iter=3)
    second = evaluate_model(model, loader, loader, "cpu", eval_iter=3)
    assert first == second  # 评估时关掉了 dropout，结果是确定的
    assert model.training  # 评估完切回了 train()：忘了的话，后面的训练就悄悄没有 dropout 了
    assert all(p.grad is None for p in model.parameters())  # 评估不算梯度


# ---------------------------------------------------------------- 训练循环


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.zero_grad_calls = 0
        self.step_calls = 0

    def zero_grad(self, *args, **kwargs):
        self.zero_grad_calls += 1
        return super().zero_grad(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.step_calls += 1
        return super().step(*args, **kwargs)


def test_train_model_simple_learns_and_follows_the_protocol(capsys):
    cfg = {"vocab_size": 50257, "context_length": 16, "emb_dim": 16, "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
    text = "The cat sat on the mat. " * 80
    torch.manual_seed(123)
    train = create_dataloader_v1(text, batch_size=4, max_length=16, stride=16, shuffle=True, drop_last=True)
    val = create_dataloader_v1(text, batch_size=4, max_length=16, stride=16, shuffle=False, drop_last=False)
    model = GPTModel(cfg)
    optimizer = CountingAdamW(model.parameters(), lr=5e-3, weight_decay=0.1)

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train, val, optimizer, "cpu", num_epochs=4, eval_freq=3, eval_iter=2, start_context="The cat", tokenizer=ENC
    )

    n_steps = 4 * len(train)
    assert optimizer.zero_grad_calls == optimizer.step_calls == n_steps  # 每一步都清梯度（梯度默认是累加的）
    assert len(train_losses) == len(val_losses) == len(tokens_seen) == math.ceil(n_steps / 3)  # step 0、3、6、……各评估一次
    assert tokens_seen[0] == 4 * 16  # 第 0 步之后见过一个 batch
    assert tokens_seen == sorted(set(tokens_seen))  # 严格递增
    assert train_losses[-1] < 0.8 * train_losses[0]  # 训练损失在下降
    assert model.training  # 结束时模型在 train() 模式

    out = capsys.readouterr().out
    assert "Ep 1 (Step 000000)" in out
    assert sum(line.startswith("The cat") for line in out.splitlines()) == 4  # 每个 epoch 结束续写一段


def test_plot_losses_returns_a_figure_with_two_curves():
    import matplotlib.pyplot as plt

    fig = plot_losses(torch.linspace(0, 3, 4), [0, 1000, 2000, 3000], [9.0, 7.0, 5.0, 3.0], [9.5, 8.0, 7.0, 6.5])
    try:
        assert len(fig.axes) == 2  # 第二根横轴：见过的 token 数
        assert [line.get_label() for line in fig.axes[0].get_lines()] == ["Training loss", "Validation loss"]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------- generate


class FixedLogits(nn.Module):
    """不管输入是什么，下一个 token 的 logits 都一样（可以每一行不同），用来检查采样的统计性质。"""

    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", logits)
        self.seen_lengths = []

    def forward(self, idx):
        self.seen_lengths.append(idx.shape[1])
        b, n = idx.shape
        logits = self.logits if self.logits.dim() == 2 else self.logits.expand(b, -1)
        return logits[:, None, :].expand(b, n, -1)


LOGITS = torch.tensor([2.0, 1.0, 0.0, -1.0, -2.0, -3.0])


def sample_frequencies(model, n=20000, **kwargs):
    torch.manual_seed(0)
    idx = generate(model, torch.zeros(n, 1, dtype=torch.long), max_new_tokens=1, context_size=8, **kwargs)[:, -1]
    return torch.bincount(idx, minlength=6) / n


def test_generate_samples_from_the_softmax_distribution():
    freq = sample_frequencies(FixedLogits(LOGITS), temperature=1.0)
    torch.testing.assert_close(freq, torch.softmax(LOGITS, dim=0), atol=0.02, rtol=0)


def test_generate_temperature_sharpens_and_flattens():
    low = sample_frequencies(FixedLogits(LOGITS), temperature=0.1)
    high = sample_frequencies(FixedLogits(LOGITS), temperature=10.0)
    assert low[0] > 0.97  # T 很小：几乎总是取最大的
    assert high.max() < 0.3 and high.min() > 0.1  # T 很大：几乎均匀
    torch.testing.assert_close(high, torch.softmax(LOGITS / 10.0, dim=0), atol=0.02, rtol=0)


def test_generate_top_k_never_samples_outside_the_k_largest():
    freq = sample_frequencies(FixedLogits(LOGITS), temperature=1.0, top_k=2)
    assert freq[2:].sum() == 0
    torch.testing.assert_close(freq[:2], torch.softmax(LOGITS[:2], dim=0), atol=0.02, rtol=0)  # 剩下的两个重新归一化
    assert sample_frequencies(FixedLogits(LOGITS), temperature=5.0, top_k=1)[0] == 1.0  # top_k=1 是贪心，温度再高也一样


def test_generate_top_k_uses_each_rows_own_threshold_when_batch_is_larger_than_one():
    # 书里的 top_logits[:, -1]（形状 (b,)）在 batch > 1 时会报错，或者（batch == 词表大小时）悄悄按列比较；这里每一行用自己的阈值
    rows = torch.tensor([[5.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 5.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 1.0, 0.0, 0.0]])
    model = FixedLogits(rows)
    torch.manual_seed(0)
    out = generate(model, torch.zeros(3, 1, dtype=torch.long), max_new_tokens=5, context_size=8, temperature=1.0, top_k=1)
    assert out[:, 1:].tolist() == [[0] * 5, [1] * 5, [2] * 5]  # 每一行都选自己的最大值


def test_generate_temperature_zero_and_top_k_one_equal_greedy():
    torch.manual_seed(0)
    model = GPTModel(TINY).eval()
    idx = torch.randint(0, 100, (2, 4))
    greedy = generate_text_simple(model, idx, max_new_tokens=6, context_size=32)
    assert torch.equal(generate(model, idx, 6, 32, temperature=0.0), greedy)
    assert torch.equal(generate(model, idx, 6, 32, temperature=1.0, top_k=1), greedy)


def test_generate_is_reproducible_with_a_seed():
    torch.manual_seed(0)
    model = GPTModel(TINY).eval()
    idx = torch.randint(0, 100, (1, 4))

    def run(seed):
        torch.manual_seed(seed)
        return generate(model, idx, 12, 32, temperature=1.5, top_k=25)

    assert torch.equal(run(123), run(123))
    assert not torch.equal(run(123), run(124))


def test_generate_stops_at_eos_only_when_all_rows_hit_it():
    model = FixedLogits(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 9.0]))  # 贪心总是 token 5
    prompt = torch.zeros(2, 3, dtype=torch.long)
    assert generate(model, prompt, 10, 8).shape == (2, 13)  # 没有 eos_id：生成满
    assert generate(model, prompt, 10, 8, eos_id=3).shape == (2, 13)  # 别的 token 当结束符：不停
    assert torch.equal(generate(model, prompt, 10, 8, eos_id=5), prompt)  # 遇到结束符就停，结束符本身不追加


def test_generate_crops_the_context():
    model = FixedLogits(LOGITS)
    generate(model, torch.zeros(1, 6, dtype=torch.long), max_new_tokens=5, context_size=4, temperature=1.0)
    assert max(model.seen_lengths) == 4  # 模型从来没看到过超过 context_size 的输入


# ---------------------------------------------------------------- 加载 OpenAI 的 GPT-2 权重


def test_converted_weights_reproduce_hf_logits():
    hf = make_hf_model()
    gpt = GPTModel(TINY)
    converted, result = load_weights_into_gpt(gpt, hf.transformer.state_dict())
    gpt.eval()

    assert set(converted) == set(dict(gpt.named_parameters()))  # 转换出的 key 恰好覆盖模型的每一个参数
    assert all(k.endswith(".att.mask") for k in result.missing_keys)
    assert result.unexpected_keys == []

    x = torch.randint(0, 100, (2, 10))
    with torch.no_grad():
        torch.testing.assert_close(gpt(x), hf(x).logits, atol=1e-4, rtol=1e-4)


def test_converted_weights_reproduce_hf_greedy_generation():
    hf = make_hf_model(1)
    gpt = GPTModel(TINY)
    load_weights_into_gpt(gpt, hf.transformer.state_dict())
    gpt.eval()
    x = torch.randint(0, 100, (1, 5))
    with torch.no_grad():
        ours = generate_text_simple(gpt, x, max_new_tokens=10, context_size=32)
        theirs = hf.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=10, do_sample=False, pad_token_id=0)
    assert torch.equal(ours, theirs)


def test_forgetting_the_transpose_is_silent_for_square_attention_weights():
    # 注意力的权重是方阵：忘了转置，load_state_dict 的形状检查什么也发现不了，只有拿结果和 HF 对比才知道
    hf = make_hf_model()
    converted = convert_gpt2_state_dict(hf.transformer.state_dict(), n_layers=2)
    broken = dict(converted)
    for key in converted:
        if key.endswith(("W_query.weight", "W_key.weight", "W_value.weight", "out_proj.weight")):
            broken[key] = converted[key].T  # 把转置转回去 = 忘了转置

    gpt = GPTModel(TINY)
    gpt.load_state_dict(broken, strict=False)  # 不报错
    gpt.eval()
    x = torch.randint(0, 100, (2, 10))
    with torch.no_grad():
        assert (gpt(x) - hf(x).logits).abs().max() > 0.1


def test_forgetting_the_transpose_of_the_feed_forward_is_caught_by_the_shape_check():
    hf = make_hf_model()
    converted = convert_gpt2_state_dict(hf.transformer.state_dict(), n_layers=2)
    converted["trf_blocks.0.ff.layers.0.weight"] = hf.transformer.state_dict()["h.0.mlp.c_fc.weight"]  # (32, 128)，应该是 (128, 32)
    with pytest.raises(RuntimeError, match="size mismatch"):
        GPTModel(TINY).load_state_dict(converted, strict=False)


def test_load_weights_into_gpt_rejects_missing_and_unexpected_keys(monkeypatch):
    sd = make_hf_model().transformer.state_dict()
    real = convert_gpt2_state_dict

    monkeypatch.setattr(
        ch05, "convert_gpt2_state_dict", lambda hf_sd, n: {k: v for k, v in real(hf_sd, n).items() if k != "out_head.weight"}
    )
    with pytest.raises(ValueError, match="out_head.weight"):  # strict=False 放过了漏掉的参数，这里要显式检查
        load_weights_into_gpt(GPTModel(TINY), sd)

    monkeypatch.setattr(ch05, "convert_gpt2_state_dict", lambda hf_sd, n: {**real(hf_sd, n), "bogus.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="bogus.weight"):
        load_weights_into_gpt(GPTModel(TINY), sd)


def test_load_weights_into_gpt_rejects_a_model_with_the_wrong_shape():
    sd = make_hf_model().transformer.state_dict()
    with pytest.raises(RuntimeError, match="size mismatch"):  # emb_dim 不一致：形状不对会直接报错，不受 strict 影响
        load_weights_into_gpt(GPTModel({**TINY, "emb_dim": 64}), sd)


def test_weight_tying_after_loading_does_not_change_the_output():
    hf = make_hf_model()
    gpt = GPTModel(TINY)
    load_weights_into_gpt(gpt, hf.transformer.state_dict())
    gpt.eval()
    x = torch.randint(0, 100, (2, 10))
    with torch.no_grad():
        before = gpt(x)
        gpt.out_head.weight = gpt.tok_emb.weight  # 绑定：输出层和 token embedding 共用一份
        assert torch.equal(gpt(x), before)
    assert sum(p.numel() for p in gpt.parameters()) == sum(p.numel() for p in hf.parameters())


# ---------------------------------------------------------------- gpt2_config / load_pretrained_gpt2


def test_gpt2_config_values():
    shapes = {}
    for name in GPT2_REPOS:
        config = gpt2_config(name)
        shapes[name] = (config["emb_dim"], config["n_layers"], config["n_heads"])
    assert shapes == {"gpt2": (768, 12, 12), "gpt2-medium": (1024, 24, 16), "gpt2-large": (1280, 36, 20), "gpt2-xl": (1600, 48, 25)}
    config = gpt2_config("gpt2")
    assert config["context_length"] == 1024 and config["qkv_bias"] is True and config["vocab_size"] == 50257  # 加载权重要求
    assert gpt2_config("gpt2", drop_rate=0.0)["drop_rate"] == 0.0  # 可以覆盖
    with pytest.raises(ValueError, match="未知模型"):
        gpt2_config("gpt3")


def test_gpt2_config_names_match_the_download_helper():
    assert set(ch05._GPT2_SIZES) == set(GPT2_REPOS)


def test_load_pretrained_gpt2_rejects_unknown_names_before_downloading(monkeypatch):
    def fail(name):
        raise AssertionError("不该走到下载这一步")

    monkeypatch.setattr(ch05, "download_gpt2", fail)
    with pytest.raises(ValueError, match="未知模型"):
        load_pretrained_gpt2("gpt3")


@needs_gpt2
def test_real_gpt2_weights_reproduce_hf_and_the_book(monkeypatch):
    monkeypatch.setattr(ch05, "download_gpt2", lambda name: GPT2_FILE)  # 不联网：直接用本地已经下载的文件
    gpt = load_pretrained_gpt2("gpt2")
    assert not gpt.training  # 返回的是 eval() 模式

    from safetensors.torch import load_file

    hf = GPT2LMHeadModel(GPT2Config())
    hf.transformer.load_state_dict(load_file(GPT2_FILE), strict=False)
    hf.eval()

    ids = ENC.encode("Every effort moves you")
    x = torch.tensor([ids])
    with torch.no_grad():
        # logits 本身在 100 左右，最大差约 1.4e-4（两种实现之间 float32 的舍入）
        assert (gpt(x) - hf(x).logits).abs().max() < 1e-3
        greedy = generate_text_simple(gpt, x, max_new_tokens=20, context_size=1024)
    assert (
        token_ids_to_text(greedy, ENC)
        == "Every effort moves you forward.\n\nThe first step is to understand the importance of your work.\n\nThe second"
    )

    # 书 5.5：CPU、seed 123、top_k=50、temperature=1.5，25 个 token
    torch.manual_seed(123)
    sampled = generate(gpt, x, max_new_tokens=25, context_size=1024, top_k=50, temperature=1.5)
    assert token_ids_to_text(sampled, ENC).startswith(
        "Every effort moves you toward finding an ideal new way to practice something!\n\nWhat makes us want to be on top of that?"
    )


@needs_gpt2_medium
def test_real_gpt2_medium_weights_reproduce_hf_and_the_book(monkeypatch):
    """ch07 用的 355M。书的附加材料里有一行注释说 HF 上这个文件「用 generate 好像有问题」，这里验证在我们的实现里没有。"""
    monkeypatch.setattr(ch05, "download_gpt2", lambda name: GPT2_MEDIUM_FILE)
    gpt = load_pretrained_gpt2("gpt2-medium", drop_rate=0.0)
    assert sum(p.numel() for p in gpt.parameters()) - gpt.out_head.weight.numel() == 354_823_168  # 「355M」

    from safetensors.torch import load_file

    hf = GPT2LMHeadModel(GPT2Config(n_embd=1024, n_layer=24, n_head=16))
    result = hf.transformer.load_state_dict(load_file(GPT2_MEDIUM_FILE), strict=False)
    assert result.missing_keys == [] and all(k.endswith(".attn.bias") for k in result.unexpected_keys)  # 多出的只是旧版存的因果掩码
    hf.eval()

    # 书 7.5：验证集第一条的 Alpaca 提示词，贪心解码 35 个 token
    prompt = (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request."
        "\n\n### Instruction:\nConvert the active sentence to passive: 'The chef cooks the meal every day.'"
    )
    x = torch.tensor([ENC.encode(prompt)])
    with torch.no_grad():
        assert (gpt(x) - hf(x).logits).abs().max() < 1e-3  # logits 在 100 左右，实测最大差约 2e-4
    out = generate(gpt, x, max_new_tokens=35, context_size=1024, eos_id=50256)
    response = token_ids_to_text(out, ENC)[len(prompt) :].replace("### Response:", "").strip()
    assert (
        response == "The chef cooks the meal every day.\n\n### Instruction:\n\nConvert the active sentence to passive: 'The chef cooks the"
    )
