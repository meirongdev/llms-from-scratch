"""ch06：微调做文本分类的对照测试。

- 取哪个位置分类：readout="last_real" 和 HF 的 GPT2ForSequenceClassification（随机初始化的小模型，不需要下载）对照；
- 数据：平衡、划分、SpamDataset 的性质；下载用假的 urlopen，不联网；
- 冻结、损失、准确率、训练循环、classify_review 的性质；
- 有 data/sms_spam_collection/SMSSpamCollection.tsv、models/gpt2/model.safetensors 时，再和书里公布的数字对照
  （来自 ch06/ch06.ipynb 的逐个核对）。
"""

import io
import math
import zipfile
from urllib.error import URLError

import matplotlib
import pandas as pd
import pytest
import tiktoken
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import GPT2Config, GPT2ForSequenceClassification

import llm_lab.ch05 as ch05
import llm_lab.ch06 as ch06
from llm_lab.ch04 import GPTModel
from llm_lab.ch05 import gpt2_config, load_pretrained_gpt2, load_weights_into_gpt
from llm_lab.ch06 import (
    SpamDataset,
    calc_accuracy_loader,
    calc_loss_batch,
    calc_loss_loader,
    classify_review,
    create_balanced_dataset,
    download_sms_spam,
    evaluate_model,
    plot_values,
    prepare_for_classification,
    prepare_sms_spam,
    random_split,
    select_logits,
    train_classifier_simple,
)
from llm_lab.utils import DATA_DIR, MODELS_DIR

matplotlib.use("Agg")

ENC = tiktoken.get_encoding("gpt2")
TINY = {"vocab_size": 100, "context_length": 32, "emb_dim": 32, "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}
PAD = 99  # 小模型的词表只有 100 个 token，用最后一个当填充
SPAM_FILE = DATA_DIR / "sms_spam_collection" / "SMSSpamCollection.tsv"
GPT2_FILE = MODELS_DIR / "gpt2" / "model.safetensors"
needs_spam_data = pytest.mark.skipif(
    not SPAM_FILE.exists(), reason="需要 data/sms_spam_collection/SMSSpamCollection.tsv（llm_lab.ch06.download_sms_spam() 下载）"
)
needs_gpt2 = pytest.mark.skipif(not GPT2_FILE.exists(), reason="需要 models/gpt2/model.safetensors（llm_lab.download_gpt2('gpt2') 下载）")


def make_df(n_ham, n_spam):
    rows = [("ham", f"normal message {i}") for i in range(n_ham)] + [("spam", f"WIN a prize {i}") for i in range(n_spam)]
    return pd.DataFrame(rows, columns=["Label", "Text"])


def make_zip(content: bytes) -> bytes:
    """和 UCI 的压缩包一样的结构：数据文件 SMSSpamCollection（没有扩展名）+ readme。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("SMSSpamCollection", content)
        zf.writestr("readme", b"SMS Spam Collection")
    return buf.getvalue()


def write_csv(path, texts, labels):
    pd.DataFrame({"Label": labels, "Text": texts}).to_csv(path, index=False)
    return path


def make_loader(n_samples=12, batch_size=4, seq=6, seed=0):
    """随机 token，每条最后两个是填充（所以最后一个真实 token 在倒数第 3 个位置），随机标签。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, PAD, (n_samples, seq), generator=g)
    x[:, -2:] = PAD
    y = torch.randint(0, 2, (n_samples,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


class FixedClassifier(nn.Module):
    """不管输入是什么都预测 cls，并记下每次的输入。有 pos_emb，classify_review 靠它知道上下文长度。"""

    def __init__(self, cls=1, context_length=16):
        super().__init__()
        self.cls = cls
        self.pos_emb = nn.Embedding(context_length, 4)
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x)
        logits = torch.zeros(*x.shape, 2)
        logits[..., self.cls] = 1.0
        return logits


# ---------------------------------------------------------------- 数据：平衡、划分、下载


def test_create_balanced_dataset_keeps_every_spam_and_samples_as_many_ham():
    df = make_df(30, 7)
    balanced = create_balanced_dataset(df)

    assert balanced["Label"].tolist() == ["ham"] * 7 + ["spam"] * 7  # 先 ham 后 spam，没有打乱
    assert balanced[balanced["Label"] == "spam"].index.tolist() == df[df["Label"] == "spam"].index.tolist()  # 全部 spam
    assert balanced.index.is_unique  # 保留原来的行号，没有重复抽
    assert balanced.equals(create_balanced_dataset(df))  # 固定种子：结果是确定的
    assert not balanced.equals(create_balanced_dataset(df, random_state=0))


def test_random_split_sizes_follow_the_book_and_cover_every_row():
    df = pd.DataFrame({"Label": [0, 1] * 747, "Text": [f"t{i}" for i in range(1494)]})  # 和平衡后的数据一样大
    train, val, test = random_split(df, 0.7, 0.1)

    assert (len(train), len(val), len(test)) == (1045, 149, 300)  # int(1494·0.7) = 1045，int(1494·0.1) = 149，剩下 300
    texts = pd.concat([train, val, test])["Text"]
    assert texts.is_unique and sorted(texts) == sorted(df["Text"])  # 不重不漏
    assert texts.tolist() != df["Text"].tolist()  # 打乱过
    assert train.index.tolist() == list(range(1045))  # 重新编号
    assert all(a.equals(b) for a, b in zip(random_split(df, 0.7, 0.1), (train, val, test), strict=True))


def test_download_sms_spam_falls_back_to_the_second_url_and_skips_when_present(monkeypatch, tmp_path):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        if url == "https://first":
            raise URLError("down")
        return io.BytesIO(make_zip(b"ham\thello\nspam\tWIN\n"))

    monkeypatch.setattr(ch06, "urlopen", fake_urlopen)
    path = download_sms_spam(tmp_path / "sms", urls=("https://first", "https://second"))

    assert path == tmp_path / "sms" / "SMSSpamCollection.tsv"
    assert path.read_bytes() == b"ham\thello\nspam\tWIN\n"
    assert not (tmp_path / "sms" / "SMSSpamCollection").exists()  # 改名成了 .tsv
    assert calls == ["https://first", "https://second"]

    assert download_sms_spam(tmp_path / "sms", urls=("https://first", "https://second")) == path
    assert len(calls) == 2  # 文件已经存在：不再联网


def test_download_sms_spam_raises_when_every_url_fails(monkeypatch, tmp_path):
    def fake_urlopen(url, timeout):
        raise TimeoutError("timed out")  # OSError 的子类

    monkeypatch.setattr(ch06, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="下载失败"):
        download_sms_spam(tmp_path / "sms", urls=("https://first", "https://second"))
    assert not (tmp_path / "sms").exists()  # 失败时什么都不留下


def test_prepare_sms_spam_writes_balanced_numeric_splits(monkeypatch, tmp_path):
    rows = "".join(f"ham\tnormal text {i}\n" for i in range(50)) + "".join(f"spam\tWIN prize {i}\n" for i in range(10))
    monkeypatch.setattr(ch06, "urlopen", lambda url, timeout: io.BytesIO(make_zip(rows.encode())))
    paths = prepare_sms_spam(tmp_path)

    parts = {name: pd.read_csv(path) for name, path in paths.items()}
    assert {name: len(part) for name, part in parts.items()} == {"train": 14, "validation": 2, "test": 4}  # 平衡后 20 条
    everything = pd.concat(parts.values())
    assert everything.columns.tolist() == ["Label", "Text"]  # 没有多出一列行号
    assert sorted(everything["Label"].unique()) == [0, 1] and (everything["Label"] == 1).sum() == 10
    assert everything[everything["Label"] == 1]["Text"].str.startswith("WIN").all()  # spam → 1，ham → 0，没有对调
    assert everything["Text"].is_unique


# ---------------------------------------------------------------- SpamDataset


def test_spam_dataset_pads_on_the_right_with_endoftext_to_the_longest(tmp_path):
    texts = ["Hi", "Free entry in 2 a wkly comp to win FA Cup final tkts", "Ok lar... Joking wif u oni..."]
    ds = SpamDataset(write_csv(tmp_path / "d.csv", texts, [0, 1, 0]), ENC)
    encoded = [ENC.encode(t) for t in texts]

    assert len(ds) == 3
    assert ds.max_length == max(len(e) for e in encoded) and ds.n_truncated == 0
    assert ds.lengths == [len(e) for e in encoded]
    for i, e in enumerate(encoded):
        x, y = ds[i]
        assert x.dtype == y.dtype == torch.long  # cross_entropy 的标签要 long
        assert x.tolist() == e + [50256] * (ds.max_length - len(e))  # 右边补 <|endoftext|>
        assert y.item() == [0, 1, 0][i]


def test_spam_dataset_truncates_to_a_given_max_length(tmp_path):
    texts = ["one two three four five six seven", "hi"]
    ds = SpamDataset(write_csv(tmp_path / "d.csv", texts, [1, 0]), ENC, max_length=3, pad_token_id=PAD)

    assert ds.n_truncated == 1 and ds.lengths == [3, 1]
    assert ds[0][0].tolist() == ENC.encode(texts[0])[:3]
    assert ds[1][0].tolist() == ENC.encode("hi") + [PAD, PAD]


# ---------------------------------------------------------------- 换头、冻结


@pytest.mark.parametrize(("trainable", "expected"), [("head", 1_538), ("last_block", 7_090_946), ("all", 124_441_346)])
def test_prepare_for_classification_trainable_parameters_match_the_book(trainable, expected):
    with torch.device("meta"):  # 只数参数，不分配内存
        model = prepare_for_classification(GPTModel(gpt2_config("gpt2")), trainable=trainable)

    assert sum(p.numel() for p in model.parameters()) == 124_441_346  # = 124,439,808（真正的 GPT-2）+ 1,538（新头）
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected
    assert model.out_head.weight.shape == (2, 768) and model.out_head.bias is not None


def test_prepare_for_classification_unfreezes_exactly_the_last_block_and_final_norm():
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel(TINY), num_classes=3)

    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    expected = {name for name, _ in model.named_parameters() if name.startswith(("trf_blocks.1.", "final_norm.", "out_head."))}
    assert trainable == expected
    assert model.out_head.out_features == 3


def test_only_the_unfrozen_parameters_change_even_with_every_parameter_in_adamw():
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel(TINY))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)  # 故意把冻结的参数也交给优化器

    x, y = next(iter(make_loader()))
    calc_loss_batch(x, y, model, "cpu").backward()
    optimizer.step()

    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {name for name, p in model.named_parameters() if p.requires_grad}  # 权重衰减也不碰 grad 是 None 的参数


def test_prepare_for_classification_rejects_unknown_modes():
    with pytest.raises(ValueError, match="trainable"):
        prepare_for_classification(GPTModel(TINY), trainable="last_two_blocks")


# ---------------------------------------------------------------- 取哪个位置


def test_select_logits_last_and_last_real():
    logits = torch.arange(2 * 5 * 2, dtype=torch.float).reshape(2, 5, 2)
    ids = torch.tensor(
        [
            [7, 8, 9, PAD, PAD],  # 右填充：最后一个真实 token 在位置 2
            [PAD, PAD, 7, 8, 9],  # 左填充：最右边的非填充 token 在位置 4
        ]
    )
    assert torch.equal(select_logits(logits, ids, "last", PAD), logits[:, -1])
    assert torch.equal(select_logits(logits, ids, "last_real", PAD), torch.stack([logits[0, 2], logits[1, 4]]))
    assert torch.equal(select_logits(logits[:1], torch.full((1, 5), PAD), "last_real", PAD), logits[0, :1])  # 全是填充：位置 0
    with pytest.raises(ValueError, match="readout"):
        select_logits(logits, ids, "first", PAD)


def make_hf_classifier(seed: int = 0) -> GPT2ForSequenceClassification:
    """随机初始化的小 GPT-2 分类器，所有参数（包括 LayerNorm 和偏置）都随机，映射错了才会被发现。"""
    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=100, n_positions=32, n_embd=32, n_layer=2, n_head=4, activation_function="gelu_new", num_labels=2, pad_token_id=PAD
    )
    hf = GPT2ForSequenceClassification(config)
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(0, 0.2)
    return hf.eval()


def test_last_real_readout_matches_hf_gpt2_for_sequence_classification():
    hf = make_hf_classifier()
    ours = GPTModel(TINY)
    load_weights_into_gpt(ours, hf.transformer.state_dict())  # ch05 的权重转换
    ours.out_head = nn.Linear(32, 2)
    with torch.no_grad():
        ours.out_head.weight.copy_(hf.score.weight)
        ours.out_head.bias.zero_()  # HF 的分类头（score）没有偏置
    ours.eval()

    g = torch.Generator().manual_seed(1)
    x = torch.full((4, 10), PAD)
    for i, n in enumerate([3, 10, 7, 1]):  # 右填充，长短不一（包括没有填充、只有 1 个 token）
        x[i, :n] = torch.randint(0, PAD, (n,), generator=g)

    with torch.no_grad():
        expected = hf(x).logits  # (4, 2)
        logits = ours(x)
    torch.testing.assert_close(select_logits(logits, x, "last_real", PAD), expected, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(select_logits(logits, x, "last", PAD), expected, atol=1e-3)  # 书里的取法和 HF 不同


# ---------------------------------------------------------------- 损失和准确率


@pytest.mark.parametrize(("readout", "position"), [("last", -1), ("last_real", -3)])
def test_calc_loss_batch_is_the_cross_entropy_of_the_selected_position(readout, position):
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel(TINY)).eval()
    x, y = next(iter(make_loader()))
    with torch.no_grad():
        expected = nn.functional.cross_entropy(model(x)[:, position, :], y)
        got = calc_loss_batch(x, y, model, "cpu", readout=readout, pad_token_id=PAD)
    torch.testing.assert_close(got, expected)


def test_calc_loss_loader_averages_the_batch_means_of_the_first_num_batches():
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel(TINY)).eval()
    loader = make_loader(n_samples=12, batch_size=4)
    with torch.no_grad():
        per_batch = [calc_loss_batch(x, y, model, "cpu").item() for x, y in loader]
        assert calc_loss_loader(loader, model, "cpu") == pytest.approx(sum(per_batch) / 3)
        assert calc_loss_loader(loader, model, "cpu", num_batches=2) == pytest.approx(sum(per_batch[:2]) / 2)
        assert calc_loss_loader(loader, model, "cpu", num_batches=10) == pytest.approx(sum(per_batch) / 3)  # 超过总数就用全部
    assert math.isnan(calc_loss_loader([], model, "cpu"))


def test_calc_accuracy_loader_counts_examples_not_batches():
    x = torch.zeros(10, 4, dtype=torch.long)
    y = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 1, 1])  # batch 4、4、2：按条数是 6 / 10，按 batch 平均会是 (1 + 0 + 1) / 3
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    model = FixedClassifier(cls=1)

    assert calc_accuracy_loader(loader, model, "cpu") == pytest.approx(0.6)
    assert not model.training  # 切到了 eval()
    assert calc_accuracy_loader(loader, model, "cpu", num_batches=2) == pytest.approx(0.5)  # 只看前两个 batch
    empty = DataLoader(TensorDataset(x[:0], y[:0]), batch_size=4)
    assert math.isnan(calc_accuracy_loader(empty, model, "cpu"))


def test_evaluate_model_uses_eval_mode_and_switches_back_to_train():
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel({**TINY, "drop_rate": 0.5}))
    model.train()
    loader = make_loader()

    first = evaluate_model(model, loader, loader, "cpu", eval_iter=2)
    assert first == evaluate_model(model, loader, loader, "cpu", eval_iter=2)  # eval() 里 dropout 关掉了，没有随机性
    assert model.training  # 评估完切回 train()


def test_evaluate_model_passes_the_readout_through():
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel(TINY))
    loader = make_loader()
    train_loss, val_loss = evaluate_model(model, loader, loader, "cpu", eval_iter=2, readout="last_real", pad_token_id=PAD)

    model.eval()
    with torch.no_grad():
        expected = calc_loss_loader(loader, model, "cpu", num_batches=2, readout="last_real", pad_token_id=PAD)
        book_readout = calc_loss_loader(loader, model, "cpu", num_batches=2)  # 默认：最后一个位置
    assert train_loss == pytest.approx(expected) and val_loss == pytest.approx(expected)
    assert expected != pytest.approx(book_readout)  # 两种取法的损失确实不同，上面的比较才有意义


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


def first_token_task(n, seed):
    """第一个 token 决定标签（1 → 0 类，2 → 1 类），后面是随机 token 和两个填充：要靠注意力把信息传到后面的位置。"""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    x = torch.randint(3, PAD, (n, 8), generator=g)
    x[:, 0] = y + 1
    x[:, -2:] = PAD
    return TensorDataset(x, y)


@pytest.mark.parametrize("readout", ["last", "last_real"])
def test_train_classifier_simple_learns_and_follows_the_protocol(readout, capsys):
    torch.manual_seed(0)
    model = prepare_for_classification(GPTModel(TINY), trainable="all")
    train = DataLoader(first_token_task(48, seed=1), batch_size=8, shuffle=True)  # 6 个 batch
    val = DataLoader(first_token_task(16, seed=2), batch_size=8)
    optimizer = CountingAdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.1)

    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, train, val, optimizer, "cpu", num_epochs=8, eval_freq=5, eval_iter=2, readout=readout, pad_token_id=PAD
    )

    n_steps = 8 * len(train)
    assert optimizer.zero_grad_calls == optimizer.step_calls == n_steps
    assert len(train_losses) == len(val_losses) == math.ceil(n_steps / 5)  # 第 0、5、10……步之后各评估一次
    assert len(train_accs) == len(val_accs) == 8  # 每个 epoch 结束一次
    assert examples_seen == 8 * 48  # 数的是样本，不是 token
    assert train_losses[-1] < 0.1 * train_losses[0]
    assert calc_accuracy_loader(val, model, "cpu", readout=readout, pad_token_id=PAD) == 1.0  # 学会了

    out = capsys.readouterr().out
    assert "Ep 1 (Step 000000)" in out
    assert out.count("Training accuracy") == 8


def test_plot_values_returns_a_figure_with_two_curves_and_a_second_axis():
    import matplotlib.pyplot as plt

    fig = plot_values([1, 2, 3], [8, 16, 24], [0.5, 0.7, 0.9], [0.4, 0.6, 0.8], label="accuracy")
    ax1, ax2 = fig.axes
    assert [line.get_label() for line in ax1.get_lines()] == ["Training accuracy", "Validation accuracy"]
    assert ax1.get_ylabel() == "Accuracy" and ax1.get_xlabel() == "Epochs" and ax2.get_xlabel() == "Examples seen"
    plt.close(fig)


# ---------------------------------------------------------------- classify_review


def test_classify_review_pads_like_training_and_maps_the_labels():
    model = FixedClassifier(cls=1)
    assert classify_review("Hi there", model, ENC, "cpu", max_length=8) == "spam"
    ids = ENC.encode("Hi there")
    assert model.inputs[-1].tolist() == [ids + [50256] * (8 - len(ids))]  # 填充到训练时的长度
    assert not model.training

    long_text = "one two three four five six seven eight nine ten"
    classify_review(long_text, model, ENC, "cpu", max_length=4)
    assert model.inputs[-1].tolist() == [ENC.encode(long_text)[:4]]  # 太长的截断

    assert classify_review("Hi there", FixedClassifier(cls=0), ENC, "cpu", max_length=8) == "not spam"


def test_classify_review_last_real_does_not_pad_and_last_needs_max_length():
    model = FixedClassifier(context_length=16)
    classify_review("Hi there", model, ENC, "cpu", readout="last_real")
    assert model.inputs[-1].tolist() == [ENC.encode("Hi there")]  # 不填充

    with pytest.raises(ValueError, match="max_length"):
        classify_review("Hi there", model, ENC, "cpu")  # 书里这里会抛 TypeError：min(None, …)
    with pytest.raises(ValueError, match="上下文长度"):
        classify_review("Hi there", model, ENC, "cpu", max_length=17)
    with pytest.raises(ValueError, match="readout"):
        classify_review("Hi there", model, ENC, "cpu", max_length=8, readout="first")


# ---------------------------------------------------------------- 和书里公布的数字对照


@needs_spam_data
def test_real_data_reproduces_the_books_balance_split_and_padding_length(tmp_path):
    df = pd.read_csv(SPAM_FILE, sep="\t", header=None, names=["Label", "Text"])
    assert df["Label"].value_counts().to_dict() == {"ham": 4825, "spam": 747}

    balanced = create_balanced_dataset(df)
    assert balanced.index[:2].tolist() == [4307, 4138]
    assert balanced.index[-5:].tolist() == [5537, 5540, 5547, 5566, 5567]

    balanced["Label"] = balanced["Label"].map({"ham": 0, "spam": 1})
    parts = random_split(balanced, 0.7, 0.1)
    assert [len(p) for p in parts] == [1045, 149, 300]

    paths = [tmp_path / f"{name}.csv" for name in ("train", "validation", "test")]
    for part, path in zip(parts, paths, strict=True):
        part.to_csv(path, index=False)
    train = SpamDataset(paths[0], ENC)
    val, test = (SpamDataset(p, ENC, max_length=train.max_length) for p in paths[1:])
    assert train.max_length == 120
    assert (val.n_truncated, test.n_truncated) == (0, 0)
    assert (max(val.lengths), max(test.lengths)) == (71, 92)


@needs_gpt2
def test_real_gpt2_with_a_seed_123_head_reproduces_the_books_outputs(monkeypatch):
    monkeypatch.setattr(ch05, "download_gpt2", lambda name: GPT2_FILE)  # 不联网：直接用本地已经下载的文件
    model = load_pretrained_gpt2("gpt2", drop_rate=0.0)
    torch.manual_seed(123)
    prepare_for_classification(model)  # 冻结全部 → 新头（用 seed 123 初始化）→ 解冻最后一个块和 final_norm

    x = torch.tensor([ENC.encode("Do you have time")])
    with torch.no_grad():
        outputs = model(x)
    book = torch.tensor([[-1.5854, 0.9904], [-3.7235, 7.4548], [-2.2661, 6.6049], [-3.5983, 3.9902]])
    torch.testing.assert_close(outputs[0], book, atol=1e-4, rtol=0)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 7_090_946
