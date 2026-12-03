"""附录 D：训练循环进阶技巧的对照测试。

- 学习率：make_warmup_cosine（PyTorch 的调度器）和书里 D.2 的公式 warmup_cosine_lr 逐步对照，
  公式再和书里的数字对照（来自 appendix-D/appendix-D.ipynb 的核对）；
- find_highest_gradient：取绝对值最大（书里的写法会漏掉负梯度）；
- train_model：和书里 D.4 的手写版（照抄在下面）逐步对照，包括 warmup 结束那一步也要裁剪；
- checkpoint：恢复后接着训练和不中断的训练逐位相同（CPU 上是确定的）；少存任何一样都会被发现。
"""

import copy
import math
import warnings

import pytest
import tiktoken
import torch
from torch.optim.lr_scheduler import LambdaLR

from llm_lab.appendix_d import (
    find_highest_gradient,
    load_checkpoint,
    make_warmup_cosine,
    save_checkpoint,
    train_model,
    warmup_cosine_lr,
)
from llm_lab.ch02 import create_dataloader_v1
from llm_lab.ch04 import GPTModel
from llm_lab.ch05 import calc_loss_batch, evaluate_model, generate_and_print_sample

ENC = tiktoken.get_encoding("gpt2")
TINY = {"vocab_size": 50257, "context_length": 16, "emb_dim": 16, "n_heads": 2, "n_layers": 1, "drop_rate": 0.1, "qkv_bias": False}
TEXT = "The cat sat on the mat. The dog sat on the log. " * 40
# 书里的两组设置：D.2（initial 1e-4、peak 1e-2、min 1e-5）和 D.4（initial = min = 1e-5、peak 1e-3），都是 27 步 warmup、135 步
D2 = {"warmup_steps": 27, "total_steps": 135, "initial_lr": 1e-4, "peak_lr": 1e-2, "min_lr": 1e-5}
D4 = {"warmup_steps": 27, "total_steps": 135, "initial_lr": 1e-5, "peak_lr": 1e-3, "min_lr": 1e-5}


def scheduler_lrs(make_scheduler, peak_lr, steps):
    """按训练时的顺序调用 optimizer.step()、scheduler.step()，记录每一步用的学习率。"""
    dummy = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([dummy], lr=peak_lr)
    scheduler = make_scheduler(optimizer)
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def loaders(seed=123):
    torch.manual_seed(seed)
    train = create_dataloader_v1(TEXT, batch_size=4, max_length=16, stride=16, shuffle=True, drop_last=True)
    val = create_dataloader_v1(TEXT[:400], batch_size=4, max_length=16, stride=16, shuffle=False, drop_last=False)
    return train, val


def flat_params(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


# ---------------------------------------------------------------- 学习率


def test_book_formula_reproduces_the_books_numbers():
    lr = [warmup_cosine_lr(step, **D2) for step in range(135)]
    assert lr[0] == pytest.approx(1e-4)
    assert lr[26] == pytest.approx(0.009633, abs=5e-7)  # warmup 的最后一步
    assert lr[27] == pytest.approx(1e-2)  # 正好到峰值
    assert lr[81] == pytest.approx(0.005005)  # 衰减过半：min + (peak - min) / 2
    assert lr[134] == pytest.approx(1.21e-5, abs=5e-8)  # 最后一步还差一步才到 min_lr
    assert all(a < b for a, b in zip(lr[:27], lr[1:28], strict=True))  # warmup 单调上升
    assert all(a > b for a, b in zip(lr[27:-1], lr[28:], strict=True))  # 之后单调下降


@pytest.mark.parametrize("settings", [D2, D4], ids=["D2", "D4"])
def test_make_warmup_cosine_matches_the_book_formula(settings):
    s = settings
    lrs = scheduler_lrs(
        lambda opt: make_warmup_cosine(opt, s["warmup_steps"], s["total_steps"], s["initial_lr"], s["min_lr"]), s["peak_lr"], 135
    )
    book = [warmup_cosine_lr(step, **s) for step in range(135)]
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(lrs, book, strict=True))


def test_lambda_lr_with_the_book_formula_is_the_same_curve():
    lrs = scheduler_lrs(lambda opt: LambdaLR(opt, lambda step: warmup_cosine_lr(step, **D4) / D4["peak_lr"]), D4["peak_lr"], 135)
    assert all(math.isclose(a, warmup_cosine_lr(step, **D4), rel_tol=1e-12) for step, a in enumerate(lrs))


def test_make_warmup_cosine_takes_the_peak_from_the_optimizer_and_does_not_warn():
    dummy = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([dummy], lr=0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 顺序对（先 optimizer.step()，再 scheduler.step()）就没有警告
        scheduler = make_warmup_cosine(optimizer, warmup_steps=4, total_steps=10, initial_lr=0.002, min_lr=0.0)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.002)  # 创建时就改成了 initial_lr
        for _ in range(4):
            optimizer.step()
            scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.02)


# ---------------------------------------------------------------- 梯度


def test_find_highest_gradient_takes_the_absolute_value():
    a = torch.nn.Parameter(torch.zeros(3))
    b = torch.nn.Parameter(torch.zeros(2))
    c = torch.nn.Parameter(torch.zeros(1))  # 没有梯度的参数跳过
    model = torch.nn.Module()
    model.a, model.b, model.c = a, b, c
    assert find_highest_gradient(model) is None
    a.grad = torch.tensor([0.1, 0.3, -0.2])
    b.grad = torch.tensor([-0.7, 0.05])
    assert find_highest_gradient(model).item() == pytest.approx(0.7)  # 书里的写法会返回 0.3


# ---------------------------------------------------------------- train_model 和书里的手写版对照


def book_train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    n_epochs,
    eval_freq,
    eval_iter,
    start_context,
    tokenizer,
    warmup_steps,
    initial_lr=3e-05,
    min_lr=1e-6,
    max_norm=1.0,
):
    """书里 D.4 的 train_model（llms_from_scratch/appendix_d.py，用 >= 的修正版）。

    只多了两处，方便对照：max_norm 作为参数（书里写死 1.0）；记录每一步裁剪前的总范数。
    """
    train_losses, val_losses, track_tokens_seen, track_lrs, norms = [], [], [], [], []
    tokens_seen, global_step = 0, -1
    peak_lr = optimizer.param_groups[0]["lr"]
    total_training_steps = len(train_loader) * n_epochs
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for _ in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1
            if global_step < warmup_steps:
                lr = initial_lr + global_step * lr_increment
            else:
                progress = (global_step - warmup_steps) / (total_training_steps - warmup_steps)
                lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            norms.append(torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None]).item())
            if global_step >= warmup_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()
            tokens_seen += input_batch.numel()
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen, track_lrs, norms


def run(train_fn, max_norm, n_epochs=4):
    train, val = loaders()
    torch.manual_seed(123)
    model = GPTModel(TINY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.1)
    warmup = int(0.2 * len(train) * n_epochs)
    out = train_fn(
        model,
        train,
        val,
        optimizer,
        "cpu",
        n_epochs=n_epochs,
        eval_freq=3,
        eval_iter=1,
        start_context="The cat",
        tokenizer=ENC,
        warmup_steps=warmup,
        initial_lr=1e-4,
        min_lr=1e-5,
        max_norm=max_norm,
    )
    return out, flat_params(model), warmup, model


def test_train_model_matches_the_books_version_step_by_step(capsys):
    max_norm = 0.6
    (train_l, val_l, seen, lrs, norms), params, warmup, model = run(train_model, max_norm)
    (b_train_l, b_val_l, b_seen, b_lrs, b_norms), b_params, _, _ = run(book_train_model, max_norm)

    # 前提：warmup 期间和之后都有超过 max_norm 的梯度，否则测不出「什么时候开始裁剪」
    assert max(norms[:warmup]) > max_norm and norms[warmup] > max_norm
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(lrs, b_lrs, strict=True))
    assert seen == b_seen
    torch.testing.assert_close(torch.tensor(norms), torch.tensor(b_norms), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(torch.tensor(train_l), torch.tensor(b_train_l), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(torch.tensor(val_l), torch.tensor(b_val_l), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(params, b_params, rtol=1e-5, atol=1e-7)

    n_steps = 4 * len(loaders()[0])
    assert len(lrs) == len(norms) == n_steps  # 每一步一个
    assert len(train_l) == len(val_l) == len(seen) == math.ceil(n_steps / 3)  # 第 0、3、6、……步各评估一次
    assert model.training
    out = capsys.readouterr().out
    assert "Ep 1 (Iter 000000)" in out
    assert sum(line.startswith("The cat") for line in out.splitlines()) == 2 * 4  # 两次运行，每个 epoch 续写一段


def test_train_model_learns():
    (train_l, val_l, *_), *_ = run(train_model, max_norm=1.0)
    assert train_l[-1] < 0.8 * train_l[0]  # 11.0 → 8.7


# ---------------------------------------------------------------- checkpoint


TOTAL = 4 * len(loaders()[0])  # 4 个 epoch


def build(seed):
    torch.manual_seed(seed)
    model = GPTModel(TINY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.1)
    scheduler = make_warmup_cosine(optimizer, warmup_steps=4, total_steps=TOTAL, initial_lr=1e-4, min_lr=1e-5)
    return model, optimizer, scheduler


def train_epochs(model, optimizer, scheduler, loader, n_epochs, step, warmup_steps=4, max_norm=0.6):
    """步骤 6 的循环：和 train_model 的每一步一样，但不评估、不生成，调度器从外面传进来。"""
    losses = []
    for _ in range(n_epochs):
        model.train()
        for input_batch, target_batch in loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, "cpu")
            loss.backward()
            total_norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
            if step >= warmup_steps:
                torch.nn.utils.clip_grads_with_norm_(model.parameters(), max_norm, total_norm)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            step += 1
    return losses, step


def test_resuming_from_a_checkpoint_equals_training_without_interruption(tmp_path):
    loader, _ = loaders()
    model, optimizer, scheduler = build(123)
    first, step = train_epochs(model, optimizer, scheduler, loader, 2, 0)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler, epoch=2, step=step)
    second, _ = train_epochs(model, optimizer, scheduler, loader, 2, step)

    model2, optimizer2, scheduler2 = build(999)  # 「新进程」：别的初始化、别的随机数状态
    extra = load_checkpoint(tmp_path / "ckpt.pt", model2, optimizer2, scheduler2)
    assert extra == {"epoch": 2, "step": TOTAL // 2}
    resumed, _ = train_epochs(model2, optimizer2, scheduler2, loader, 2, extra["step"])

    assert resumed == second  # 逐位相同
    assert torch.equal(flat_params(model2), flat_params(model))
    assert optimizer2.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]


def test_the_checkpoint_loads_with_weights_only(tmp_path):
    model, optimizer, scheduler = build(0)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler, epoch=1, history=[1.5, 2.5])
    state = torch.load(tmp_path / "ckpt.pt", weights_only=True)
    assert set(state) == {"model", "optimizer", "scheduler", "rng", "extra"}
    assert state["extra"] == {"epoch": 1, "history": [1.5, 2.5]}


def test_load_checkpoint_restores_the_random_number_generator(tmp_path):
    model, optimizer, scheduler = build(0)
    torch.manual_seed(7)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler)
    expected = torch.rand(5)
    torch.manual_seed(8)
    load_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler)
    assert torch.equal(torch.rand(5), expected)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="需要加速器（MPS / CUDA）")
def test_load_checkpoint_restores_the_accelerators_random_number_generator(tmp_path):
    device = torch.accelerator.current_accelerator()
    model, optimizer, scheduler = build(0)
    torch.get_device_module(device).manual_seed(7)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler)
    expected = torch.rand(5, device=device).cpu()
    torch.get_device_module(device).manual_seed(8)
    load_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler)
    assert torch.equal(torch.rand(5, device=device).cpu(), expected)


def test_load_checkpoint_without_a_saved_scheduler_state_is_an_error(tmp_path):
    model, optimizer, scheduler = build(0)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer)
    with pytest.raises(ValueError, match="调度器"):
        load_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler)


def test_creating_the_scheduler_after_loading_the_optimizer_breaks_the_learning_rate(tmp_path):
    """load_checkpoint 文档里说的顺序问题：调度器在「当前学习率」上递推，构造函数改掉的学习率会一直错下去。"""
    loader, _ = loaders()
    model, optimizer, scheduler = build(123)
    _, step = train_epochs(model, optimizer, scheduler, loader, 2, 0)
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, scheduler, step=step)
    right = optimizer.param_groups[0]["lr"]

    torch.manual_seed(0)
    model2 = GPTModel(TINY)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=5e-3, weight_decay=0.1)
    state = torch.load(tmp_path / "ckpt.pt")
    optimizer2.load_state_dict(state["optimizer"])  # 先载入优化器……
    scheduler2 = make_warmup_cosine(optimizer2, warmup_steps=4, total_steps=TOTAL, initial_lr=1e-4, min_lr=1e-5)  # ……再创建调度器
    scheduler2.load_state_dict(state["scheduler"])
    assert optimizer2.param_groups[0]["lr"] != pytest.approx(right, rel=0.1)


def test_state_dict_is_a_reference_not_a_copy():
    """save_checkpoint 文档里说的：留在内存里的 state_dict 会跟着训练变，要 deepcopy。"""
    loader, _ = loaders()
    model, optimizer, scheduler = build(123)
    _, step = train_epochs(model, optimizer, scheduler, loader, 1, 0)
    in_memory = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    copied = copy.deepcopy(in_memory)
    train_epochs(model, optimizer, scheduler, loader, 1, step)
    assert not torch.equal(in_memory["model"]["tok_emb.weight"], copied["model"]["tok_emb.weight"])
    assert in_memory["optimizer"]["state"][0]["step"].item() == 2 * step  # Adam 的步数也跟着走了
    assert copied["optimizer"]["state"][0]["step"].item() == step
