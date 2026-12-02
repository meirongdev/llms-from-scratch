"""附录 A：PyTorch 入门的对照测试。

- NeuralNetwork 和同样结构的 nn.Sequential 对照；参数个数、种子 123 下的权重和输出和书里对照；
- ToyDataset 和 TensorDataset 对照；用 spawn / forkserver 的 DataLoader worker 也能用（放进模块的原因）；
- compute_accuracy 和 scikit-learn 的 accuracy_score 对照；
- 书里 A.6 的 batch、A.7 每步的损失和训练后的输出（来自 appendix-A/appendix-A.ipynb 的逐个核对）。
"""

import math
import multiprocessing

import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from llm_lab.appendix_a import NeuralNetwork, ToyDataset, compute_accuracy, toy_data

BOOK_LOSSES = [0.75, 0.65, 0.44, 0.13, 0.03, 0.00]
BOOK_OUTPUTS = torch.tensor([[2.8569, -4.1618], [2.5382, -3.7548], [2.0944, -3.1820], [-1.4814, 1.4816], [-1.7176, 1.7342]])


def labels_order(loader):
    return [y.tolist() for _, y in loader]


# ---------- NeuralNetwork ----------


@pytest.mark.parametrize(("num_inputs", "num_outputs", "expected"), [(50, 3, 2213), (2, 2, 752)])
def test_parameter_count_matches_formula_and_book(num_inputs, num_outputs, expected):
    model = NeuralNetwork(num_inputs, num_outputs)
    by_formula = (num_inputs * 30 + 30) + (30 * 20 + 20) + (20 * num_outputs + num_outputs)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == by_formula == expected


def test_forward_equals_plain_sequential_with_same_weights():
    torch.manual_seed(0)
    model = NeuralNetwork(50, 3)
    plain = nn.Sequential(nn.Linear(50, 30), nn.ReLU(), nn.Linear(30, 20), nn.ReLU(), nn.Linear(20, 3))
    plain.load_state_dict({k.removeprefix("layers."): v for k, v in model.state_dict().items()})
    x = torch.randn(8, 50)
    torch.testing.assert_close(model(x), plain(x), rtol=0, atol=0)


def test_seeded_weights_and_output_match_book():
    torch.manual_seed(123)
    model = NeuralNetwork(50, 3)
    torch.testing.assert_close(model.layers[0].weight[0, :3], torch.tensor([-0.0577, 0.0047, -0.0702]), rtol=0, atol=1e-4)
    torch.manual_seed(123)
    X = torch.rand((1, 50))
    with torch.no_grad():
        out = model(X)
    torch.testing.assert_close(out, torch.tensor([[-0.1262, 0.1080, -0.1792]]), rtol=0, atol=1e-4)
    torch.testing.assert_close(torch.softmax(out, dim=1), torch.tensor([[0.3113, 0.3934, 0.2952]]), rtol=0, atol=1e-4)


def test_default_init_is_uniform_within_one_over_sqrt_fan_in():
    torch.manual_seed(123)
    model = NeuralNetwork(50, 3)
    for layer in (model.layers[0], model.layers[2], model.layers[4]):
        bound = 1 / math.sqrt(layer.in_features)
        assert layer.weight.abs().max() <= bound
        assert layer.bias.abs().max() <= bound


# ---------- ToyDataset / toy_data ----------


def test_toy_data_shapes():
    X_train, y_train, X_test, y_test = toy_data()
    assert X_train.shape == (5, 2) and y_train.tolist() == [0, 0, 0, 1, 1]
    assert X_test.shape == (2, 2) and y_test.tolist() == [0, 1]


def test_toy_dataset_equals_tensor_dataset():
    X_train, y_train, _, _ = toy_data()
    ours, builtin = ToyDataset(X_train, y_train), TensorDataset(X_train, y_train)
    assert len(ours) == len(builtin) == 5
    for i in range(len(ours)):
        for a, b in zip(ours[i], builtin[i], strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_toy_dataset_works_in_worker_processes(method):
    """步骤 4.5：notebook 里定义的 ToyDataset 在 spawn / forkserver 下报错；放进模块后子进程能 import 到。"""
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"这个平台没有 {method}")
    X_train, y_train, _, _ = toy_data()
    ds = ToyDataset(X_train, y_train)
    in_main = labels_order(DataLoader(ds, batch_size=2, num_workers=0))
    in_worker = labels_order(DataLoader(ds, batch_size=2, num_workers=1, multiprocessing_context=method))
    assert in_worker == in_main == [[0, 0], [0, 1], [1]]


def test_book_batches_a6():
    X_train, y_train, _, _ = toy_data()
    ds = ToyDataset(X_train, y_train)
    torch.manual_seed(123)
    first = labels_order(DataLoader(ds, batch_size=2, shuffle=True))
    second = labels_order(DataLoader(ds, batch_size=2, shuffle=True, drop_last=True))
    assert first == [[1, 0], [0, 0], [1]]
    assert second == [[0, 0], [1, 0]]


# ---------- compute_accuracy ----------


def test_compute_accuracy_matches_sklearn():
    torch.manual_seed(0)
    model = NeuralNetwork(2, 3)
    X, y = torch.randn(37, 2), torch.randint(0, 3, (37,))
    with torch.no_grad():
        predictions = model(X).argmax(dim=1)
    expected = accuracy_score(y.numpy(), predictions.numpy())
    assert 0 < expected < 1  # 随机模型，不会全对也不会全错
    assert compute_accuracy(model, DataLoader(TensorDataset(X, y), batch_size=5)) == pytest.approx(expected)


def test_compute_accuracy_sets_eval_and_does_not_track_gradients():
    model = NeuralNetwork(2, 2)
    model.train()
    grad_enabled_in_forward = []
    model.register_forward_hook(lambda module, inputs, output: grad_enabled_in_forward.append(torch.is_grad_enabled()))
    X_train, y_train, _, _ = toy_data()
    compute_accuracy(model, DataLoader(ToyDataset(X_train, y_train), batch_size=2))
    assert not model.training
    assert grad_enabled_in_forward == [False, False, False]  # 3 个 batch，前向时都没有记录计算图


def test_compute_accuracy_empty_loader_is_nan():
    empty = DataLoader(TensorDataset(torch.zeros(0, 2), torch.zeros(0, dtype=torch.long)), batch_size=2)
    assert math.isnan(compute_accuracy(NeuralNetwork(2, 2), empty))


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="没有加速器")
def test_compute_accuracy_on_accelerator_equals_cpu():
    torch.manual_seed(0)
    model = NeuralNetwork(2, 3)
    loader = DataLoader(TensorDataset(torch.randn(37, 2), torch.randint(0, 3, (37,))), batch_size=5)
    on_cpu = compute_accuracy(model, loader)
    device = torch.accelerator.current_accelerator()
    assert compute_accuracy(model.to(device), loader, device=device) == pytest.approx(on_cpu)


# ---------- 书里 A.7 的训练 ----------


def test_book_training_a7_reproduces_losses_and_outputs():
    X_train, y_train, X_test, y_test = toy_data()
    torch.manual_seed(123)
    train_loader = DataLoader(ToyDataset(X_train, y_train), batch_size=2, shuffle=True, drop_last=True)
    torch.manual_seed(123)
    model = NeuralNetwork(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    losses = []
    for _ in range(3):
        model.train()
        for features, labels in train_loader:
            loss = F.cross_entropy(model(features), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(round(loss.item(), 2))
    assert losses == BOOK_LOSSES
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(X_train), BOOK_OUTPUTS, rtol=0, atol=1e-4)
    assert compute_accuracy(model, DataLoader(ToyDataset(X_train, y_train), batch_size=2)) == 1.0
    assert compute_accuracy(model, DataLoader(ToyDataset(X_test, y_test), batch_size=2)) == 1.0
