"""ch02：滑动窗口数据集和 DataLoader 的对照测试。

和 PyTorch 内置的 Tensor.unfold（一步取出所有窗口）、tiktoken 对照，再加上「性质」的测试：
y 是 x 错开一位、样本数公式、shuffle 的种子要在开始迭代之前固定；
以及书里公布的数值（来自 ch02/ch02.ipynb 的逐位核对，需要 data/the-verdict.txt）。
"""

import math

import pytest
import tiktoken
import torch

from llm_lab.ch02 import GPTDatasetV1, create_dataloader_v1
from llm_lab.utils import DATA_DIR

VERDICT = DATA_DIR / "the-verdict.txt"
needs_verdict = pytest.mark.skipif(not VERDICT.exists(), reason="需要 data/the-verdict.txt（见 ch02/README.md 的「数据准备」）")

TEXT = "The quick brown fox jumps over the lazy dog, and then it sleeps in the sun. " * 20
ENC = tiktoken.get_encoding("gpt2")
TOKEN_IDS = ENC.encode(TEXT)


def test_windows_match_tensor_unfold():
    # unfold(0, L + 1, stride) 一步取出所有窗口：前 L 个是输入，后 L 个是目标
    for stride in (1, 4, 7):
        dataset = GPTDatasetV1(TEXT, ENC, max_length=8, stride=stride)
        windows = torch.tensor(TOKEN_IDS).unfold(0, 8 + 1, stride)
        assert len(dataset) == len(windows)
        torch.testing.assert_close(torch.stack(dataset.input_ids), windows[:, :-1])
        torch.testing.assert_close(torch.stack(dataset.target_ids), windows[:, 1:])


def test_target_is_input_shifted_by_one():
    dataset = GPTDatasetV1(TEXT, ENC, max_length=8, stride=3)
    for x, y in dataset:
        assert torch.equal(x[1:], y[:-1])


@pytest.mark.parametrize(("max_length", "stride"), [(4, 1), (4, 4), (4, 8), (16, 16), (32, 5)])
def test_number_of_windows_matches_formula(max_length, stride):
    n = len(TOKEN_IDS)
    assert len(GPTDatasetV1(TEXT, ENC, max_length, stride)) == math.ceil((n - max_length) / stride)


def test_first_window_is_the_first_tokens():
    x, y = GPTDatasetV1(TEXT, ENC, max_length=8, stride=8)[0]
    assert x.tolist() == TOKEN_IDS[:8]
    assert y.tolist() == TOKEN_IDS[1:9]


def test_endoftext_is_encoded_as_a_special_token():
    dataset = GPTDatasetV1("Hello world. <|endoftext|> Hello again, friend of mine.", ENC, max_length=4, stride=1)
    assert any(50256 in x.tolist() for x in dataset.input_ids)  # 没有 allowed_special 的话，tiktoken 会直接报错


def test_stride_larger_than_window_skips_tokens():
    # stride > max_length：窗口之间有缺口，一些 token 从没当过输入（ch02 步骤 5.5）
    dataset = GPTDatasetV1(TEXT, ENC, max_length=4, stride=8)
    used_as_input = {i for s in range(0, len(TOKEN_IDS) - 4, 8) for i in range(s, s + 4)}
    assert len(used_as_input) < len(TOKEN_IDS) * 0.6
    assert len(dataset) == math.ceil((len(TOKEN_IDS) - 4) / 8)


def test_short_text_gives_empty_dataset():
    assert len(GPTDatasetV1("too short", ENC, max_length=256, stride=256)) == 0
    assert len(create_dataloader_v1("too short", batch_size=2, max_length=256, stride=256, shuffle=False, drop_last=False)) == 0
    with pytest.raises(ValueError, match="num_samples"):  # shuffle=True 时，PyTorch 直接报错，而不是得到空的 DataLoader
        create_dataloader_v1("too short", batch_size=2, max_length=256, stride=256, shuffle=True, drop_last=False)


def test_dataloader_batch_shapes_and_drop_last():
    n_windows = len(GPTDatasetV1(TEXT, ENC, 8, 8))
    batch_size = 4
    full = create_dataloader_v1(TEXT, batch_size=batch_size, max_length=8, stride=8, shuffle=False, drop_last=False)
    dropped = create_dataloader_v1(TEXT, batch_size=batch_size, max_length=8, stride=8, shuffle=False, drop_last=True)
    assert len(full) == math.ceil(n_windows / batch_size)
    assert len(dropped) == n_windows // batch_size
    assert all(x.shape == (batch_size, 8) and y.shape == (batch_size, 8) for x, y in dropped)
    assert sum(x.shape[0] for x, _ in full) == n_windows  # drop_last=False 一个样本都不丢


def test_unshuffled_loader_is_in_text_order():
    loader = create_dataloader_v1(TEXT, batch_size=3, max_length=8, stride=8, shuffle=False, drop_last=False)
    x, y = next(iter(loader))
    assert x[0].tolist() == TOKEN_IDS[:8]
    assert x[1].tolist() == TOKEN_IDS[8:16]
    assert torch.equal(x[:, 1:], y[:, :-1])


def first_batch(seed_before_create, consume_between):
    """seed → 创建 → （可能消耗一次随机数）→ 迭代，返回第一个 batch 的输入。"""
    if seed_before_create:
        torch.manual_seed(123)
    loader = create_dataloader_v1(TEXT, batch_size=4, max_length=8, stride=8, shuffle=True, drop_last=True)
    if consume_between:
        torch.rand(1)
    return next(iter(loader))[0]


def test_shuffle_order_is_drawn_when_iteration_starts():
    # ch02 步骤 5.8：打乱的顺序在 iter(loader) 时才抽；要复现，必须在开始迭代之前固定种子
    reference = first_batch(seed_before_create=True, consume_between=False)
    assert torch.equal(first_batch(True, False), reference)  # 同样的种子，同样的顺序

    torch.manual_seed(999)
    loader = create_dataloader_v1(TEXT, batch_size=4, max_length=8, stride=8, shuffle=True, drop_last=True)
    torch.manual_seed(123)  # 创建之后再设种子，只要在迭代之前，一样可以复现
    assert torch.equal(next(iter(loader))[0], reference)

    assert not torch.equal(first_batch(True, True), reference)  # 设了种子，但迭代之前又消耗了随机数，顺序就变了


@needs_verdict
def test_matches_book_values_on_the_verdict():
    text = VERDICT.read_text(encoding="utf-8")
    assert (len(text), len(ENC.encode(text))) == (20479, 5145)

    # 书 2.6：stride = 1、max_length = 4 的第一个 batch 是 [40, 367, 2885, 1464]，共 5141 个窗口
    loader = create_dataloader_v1(text, batch_size=1, max_length=4, stride=1, shuffle=False)
    x, y = next(iter(loader))
    assert x.tolist() == [[40, 367, 2885, 1464]]
    assert y.tolist() == [[367, 2885, 1464, 1807]]
    assert len(loader.dataset) == 5141

    # ch05 5.1.3：前 90% 的字符训练，窗口 256、stride 256：训练 4608 个 token（18 个窗口），验证 512 个
    split = int(0.9 * len(text))
    train = create_dataloader_v1(text[:split], batch_size=2, max_length=256, stride=256, shuffle=True, drop_last=True)
    val = create_dataloader_v1(text[split:], batch_size=2, max_length=256, stride=256, shuffle=False, drop_last=False)
    assert (len(train.dataset), len(train), len(val.dataset), len(val)) == (18, 9, 2, 1)
    assert sum(x.numel() for x, _ in train) == 4608
    assert sum(x.numel() for x, _ in val) == 512
