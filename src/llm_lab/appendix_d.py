"""附录 D：训练循环的进阶技巧（学习率 warmup、余弦衰减、梯度裁剪）。

从 appendix-D/appendix-D.ipynb 沉淀下来的最终实现（笔记和实验记录见 appendix-D/README.md）：

- warmup_cosine_lr：书里 D.2 的学习率公式，算第 step 步的学习率（步骤 3）
- make_warmup_cosine：同样的学习率曲线，用 SequentialLR(LinearLR, CosineAnnealingLR) 实现（步骤 3、5）
- find_highest_gradient：所有梯度里绝对值最大的一个（步骤 4）
- train_model：书里 D.4 的训练函数（步骤 5）
- save_checkpoint / load_checkpoint：能接着训练的 checkpoint（步骤 6）

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_d.py

对照测试在 tests/test_appendix_d.py：
- 学习率曲线和书里的公式、书里的数字对照；
- train_model 和书里的手写版（照抄在测试里）逐步对照；
- checkpoint 恢复后接着训练，和不中断的训练逐位对照（CPU）。

和书里的写法比，有意的不同：
- train_model 不再手动改 optimizer.param_groups 的学习率，交给 make_warmup_cosine。
- 裁剪拆成 get_total_norm + clip_grads_with_norm_，多返回每一步裁剪前的总范数 grad_norms。
- max_norm 可以调（书里写死 1.0）；去掉了 orig_book_version（书里 `>` 的旧写法，会漏掉 warmup 后的第一步）。
- find_highest_gradient 取绝对值最大：书里取最大值，会漏掉绝对值更大的负梯度；也不再用 .data。
- warmup_cosine_lr、save_checkpoint、load_checkpoint 是新增的。train_model 和书里一样不存 checkpoint；
  要中途保存、接着训练，按步骤 6 的写法自己写循环。
"""

import math

import torch
from torch.nn.utils import clip_grads_with_norm_, get_total_norm
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from llm_lab.ch05 import calc_loss_batch, evaluate_model, generate_and_print_sample

# ------------------------------------------------------------------ 学习率


def warmup_cosine_lr(step, warmup_steps, total_steps, initial_lr, peak_lr, min_lr):
    """书里 D.2 的公式：前 warmup_steps 步从 initial_lr 线性升向 peak_lr，之后沿半个余弦降向 min_lr。

    第 warmup_steps 步正好是 peak_lr；最后一步（total_steps - 1）还差一步才到 min_lr。
    """
    if step < warmup_steps:
        return initial_lr + step * (peak_lr - initial_lr) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def make_warmup_cosine(optimizer, warmup_steps, total_steps, initial_lr, min_lr):
    """和 warmup_cosine_lr 一样的曲线（只差浮点舍入），峰值取优化器当前的学习率。

    每一步在 optimizer.step() 之后调用 scheduler.step()。创建时会把优化器的学习率改成 initial_lr，
    所以要在创建优化器之后、载入优化器状态之前创建（见 load_checkpoint）。warmup_steps 至少是 1。
    """
    peak_lr = optimizer.param_groups[0]["lr"]
    return SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=initial_lr / peak_lr, end_factor=1.0, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=min_lr),
        ],
        milestones=[warmup_steps],
    )


# ------------------------------------------------------------------ 梯度


def find_highest_gradient(model):
    """所有参数的梯度里，绝对值最大的那个值（0 维张量）；还没有梯度时返回 None。"""
    grads = [p.grad.detach().abs().max() for p in model.parameters() if p.grad is not None]
    return torch.stack(grads).max() if grads else None


# ------------------------------------------------------------------ 训练


def train_model(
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
    """ch05 的训练循环，加上 warmup + 余弦衰减（峰值 = 优化器的学习率）和梯度裁剪（warmup 结束后才裁剪）。

    返回 (train_losses, val_losses, tokens_seen, lrs, grad_norms)：前三个每次评估记一个；
    lrs 是每一步用的学习率，grad_norms 是每一步裁剪前的总范数。
    """
    train_losses, val_losses, track_tokens_seen, track_lrs, grad_norms = [], [], [], [], []
    tokens_seen, global_step = 0, -1
    total_training_steps = len(train_loader) * n_epochs
    scheduler = make_warmup_cosine(optimizer, warmup_steps, total_training_steps, initial_lr, min_lr)

    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1
            track_lrs.append(optimizer.param_groups[0]["lr"])  # 这一步用的学习率

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            total_norm = get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
            if global_step >= warmup_steps:  # warmup 结束后才裁剪（书里原来写的 > 会漏掉一步）
                clip_grads_with_norm_(model.parameters(), max_norm=max_norm, total_norm=total_norm)

            optimizer.step()
            scheduler.step()
            grad_norms.append(total_norm.item())
            tokens_seen += input_batch.numel()

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Iter {global_step:06d}): Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen, track_lrs, grad_norms


# ------------------------------------------------------------------ checkpoint


def _accelerator_module():
    """当前加速器（mps、cuda……）对应的 torch 模块，用来读写它的随机数状态；没有加速器时返回 None。"""
    accelerator = torch.accelerator.current_accelerator()
    return None if accelerator is None else torch.get_device_module(accelerator)


def save_checkpoint(path, model, optimizer, scheduler=None, **extra):
    """保存接着训练要用的全部状态：模型、优化器、调度器、随机数状态，以及 extra（epoch、global_step 等）。

    state_dict() 返回的是参数的引用，不是拷贝：这里直接写进文件，所以没问题；如果想先留在内存里，要 copy.deepcopy。
    extra 只放 int、float、str、list、dict 这类基本类型，torch.load 默认的 weights_only=True 才能读回来。
    """
    rng = {"cpu": torch.get_rng_state()}
    module = _accelerator_module()
    if module is not None:  # dropout 在 MPS / CUDA 上用的是加速器自己的随机数生成器
        rng["accelerator"] = {"type": torch.accelerator.current_accelerator().type, "state": module.get_rng_state()}
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "rng": rng,
            "extra": extra,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler=None, map_location="cpu"):
    """把 save_checkpoint 存的状态载入已经创建好的 model、optimizer、scheduler，恢复随机数状态，返回 extra。

    顺序：先创建优化器和调度器，再调用这个函数。调度器创建时会改优化器的学习率；
    载入优化器状态时，学习率被改回保存时的值，调度器从那里接着走。反过来（先载入优化器、再创建调度器），
    学习率会被调度器的构造函数改掉，而调度器是在当前学习率上按比例递推的，之后每一步都会错。
    """
    state = torch.load(path, map_location=map_location)  # weights_only=True（2.6 起的默认）
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        if state["scheduler"] is None:
            raise ValueError("checkpoint 里没有调度器的状态")
        scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"]["cpu"])
    saved = state["rng"].get("accelerator")
    module = _accelerator_module()
    if saved is not None and module is not None and saved["type"] == torch.accelerator.current_accelerator().type:
        module.set_rng_state(saved["state"])
    return state["extra"]
