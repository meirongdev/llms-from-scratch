"""ch05：预训练，以及加载 OpenAI 的 GPT-2 权重。

从 ch05/ch05.ipynb 沉淀下来的最终实现（笔记和实验记录见 ch05/README.md）：

- text_to_token_ids / token_ids_to_text：文本和 token ID 互转，加 / 去掉 batch 维（步骤 1）
- calc_loss_batch / calc_loss_loader：一个 batch、一个 DataLoader 的交叉熵损失（步骤 2）
- train_model_simple / evaluate_model / generate_and_print_sample：最简单的训练循环（步骤 3）
- plot_losses：画训练损失和验证损失（步骤 3）
- generate：temperature + top-k 的生成，支持 batch > 1（步骤 4）
- convert_gpt2_state_dict / load_weights_into_gpt：把 HF 的 GPT-2 safetensors 转换并加载进我们的 GPTModel（步骤 6）
- gpt2_config / load_pretrained_gpt2：一步得到加载好预训练权重的模型（ch06、ch07 起用）

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch05.py

对照测试在 tests/test_ch05.py：用 HF 的 GPT2LMHeadModel（随机初始化的小模型）验证权重转换，
有 models/gpt2/model.safetensors 时再和真实的 GPT-2 权重对照；以及损失、训练循环、生成的性质测试。

和书里的写法比，有三处有意的不同：
- 权重转换：书里用 TensorFlow 读 OpenAI 的原始 checkpoint，再逐层 assign（还会替换整个 nn.Parameter 对象）；
  这里读 safetensors，先把 key 和布局转换成我们的 state_dict，再 load_state_dict(strict=False)，不依赖 TensorFlow，
  形状不对会直接报错；漏掉参数和多出 key 用 ValueError 检查（assert 在 python -O 下会被去掉）。
- generate 的 top-k 用 top_logits[:, -1:]（保留维度），书里的 top_logits[:, -1] 只适用于 batch = 1（ch05 步骤 4）。
- plot_losses 不再调用 plt.show()，而是返回 fig，这样在脚本和测试里也能用；matplotlib 只在调用时才导入。
"""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from llm_lab.ch04 import GPT_CONFIG_124M, GPTModel, generate_text_simple
from llm_lab.hub import download_gpt2

__all__ = [
    "calc_loss_batch",
    "calc_loss_loader",
    "convert_gpt2_state_dict",
    "evaluate_model",
    "generate",
    "generate_and_print_sample",
    "gpt2_config",
    "load_pretrained_gpt2",
    "load_weights_into_gpt",
    "plot_losses",
    "text_to_token_ids",
    "token_ids_to_text",
    "train_model_simple",
]

# OpenAI 的四个 GPT-2：(emb_dim, n_layers, n_heads)；名字和 llm_lab.hub.GPT2_REPOS 一致（tests/test_ch05.py 里检查）
_GPT2_SIZES = {
    "gpt2": (768, 12, 12),
    "gpt2-medium": (1024, 24, 16),
    "gpt2-large": (1280, 36, 20),
    "gpt2-xl": (1600, 48, 25),
}


# ------------------------------------------------------------------ 文本 <-> token ID


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)  # 加上 batch 维：(1, n)


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())  # 去掉 batch 维


# ------------------------------------------------------------------ 损失


def calc_loss_batch(input_batch, target_batch, model, device):
    """一个 batch 的交叉熵损失：把 batch 搬到模型所在的设备，logits 和 targets 展平后交给 F.cross_entropy（要传 logits，不是概率）。"""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """data_loader 里前 num_batches 个 batch 的平均损失（None = 全部；空的 DataLoader 返回 nan）。"""
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


# ------------------------------------------------------------------ 训练


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, start_context, tokenizer):
    """最简单的训练循环：清梯度 → 前向算损失 → 反向传播 → 更新参数；每隔 eval_freq 步评估，每个 epoch 结束续写一段。

    返回 (train_losses, val_losses, tokens_seen)，每次评估记一个。结束时模型在 train() 模式。
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()  # 训练模式：dropout 生效

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # ① 清掉上一步的梯度（梯度默认是累加的）
            loss = calc_loss_batch(input_batch, target_batch, model, device)  # ② 前向 + 损失
            loss.backward()  # ③ 反向传播
            optimizer.step()  # ④ 更新参数
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:  # ⑤ 定期评估
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)  # 每个 epoch 结束，续写一段看看

    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """在训练集和验证集上各取 eval_iter 个 batch 算平均损失。评估完切回 train()。"""
    model.eval()  # 评估模式：关掉 dropout
    with torch.no_grad():  # 不需要梯度
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()  # 切回训练模式
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    """用当前的模型贪心续写 start_context（50 个 token），打印在一行里。结束时模型在 train() 模式。"""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(model=model, idx=encoded, max_new_tokens=50, context_size=context_size)
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))  # 紧凑地打印在一行里
    model.train()


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    """画训练损失和验证损失（横轴：epoch，上方的第二根横轴：见过的 token 数）。返回 matplotlib 的 fig，不调用 plt.show()。"""
    import matplotlib.pyplot as plt  # 只在画图时才导入
    from matplotlib.ticker import MaxNLocator

    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # 横轴只显示整数

    ax2 = ax1.twiny()  # 第二根横轴：见过的 token 数
    ax2.plot(tokens_seen, train_losses, alpha=0)  # 不可见的线，只为对齐刻度
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 生成


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """在 generate_text_simple 的基础上加了 top-k 和 temperature。支持 batch > 1。

    - temperature = 0：贪心（argmax）；> 0：logits 除以温度，softmax，multinomial 抽样。
    - top_k：不是 None 时，第 k 大以外的 logits 设成 -inf；top_k = 1 等价于贪心。
    - eos_id：所有序列都遇到结束符才提前停止。
    要用 CPU 才能和书里的随机采样结果逐字一致（MPS 的随机数流不同）。
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < top_logits[:, -1:], float("-inf"))  # [:, -1:] 保留维度，每一行用自己的阈值
        if temperature > 0.0:
            logits = logits / temperature
            logits = logits - logits.max(dim=-1, keepdim=True).values  # 数值稳定
            idx_next = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None and (idx_next == eos_id).all():
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


# ------------------------------------------------------------------ 加载 OpenAI 的 GPT-2 权重


def convert_gpt2_state_dict(hf_sd, n_layers):
    """HF 的 GPT-2 state_dict → 我们 GPTModel 的 state_dict（改名、拆 c_attn、转置）。

    三处差异：HF 用 Conv1D，权重存成 (in, out)，和 nn.Linear 的 (out, in) 相反，要转置；
    Q / K / V 融合在 c_attn 里，要沿最后一维拆成三份；没有 lm_head.weight，要把 wte 也给 out_head。
    注意力的几个权重都是方阵，忘了转置不会报错，所以一定要拿结果去验证（和 HF 对比 logits）。
    """
    d = hf_sd["wte.weight"].shape[1]
    ours = {
        "tok_emb.weight": hf_sd["wte.weight"],
        "pos_emb.weight": hf_sd["wpe.weight"],
        "final_norm.scale": hf_sd["ln_f.weight"],
        "final_norm.shift": hf_sd["ln_f.bias"],
        "out_head.weight": hf_sd["wte.weight"],  # weight tying：输出层用同一份 wte（这里是复制了一份值）
    }
    for i in range(n_layers):
        h, b = f"h.{i}.", f"trf_blocks.{i}."
        q_w, k_w, v_w = hf_sd[h + "attn.c_attn.weight"].split(d, dim=1)  # (d, 3d) → 三个 (d, d)，布局 (in, out)
        q_b, k_b, v_b = hf_sd[h + "attn.c_attn.bias"].split(d, dim=0)
        ours.update(
            {
                b + "att.W_query.weight": q_w.T,  # (in, out) → (out, in)
                b + "att.W_key.weight": k_w.T,
                b + "att.W_value.weight": v_w.T,
                b + "att.W_query.bias": q_b,
                b + "att.W_key.bias": k_b,
                b + "att.W_value.bias": v_b,
                b + "att.out_proj.weight": hf_sd[h + "attn.c_proj.weight"].T,
                b + "att.out_proj.bias": hf_sd[h + "attn.c_proj.bias"],
                b + "ff.layers.0.weight": hf_sd[h + "mlp.c_fc.weight"].T,
                b + "ff.layers.0.bias": hf_sd[h + "mlp.c_fc.bias"],
                b + "ff.layers.2.weight": hf_sd[h + "mlp.c_proj.weight"].T,
                b + "ff.layers.2.bias": hf_sd[h + "mlp.c_proj.bias"],
                b + "norm1.scale": hf_sd[h + "ln_1.weight"],
                b + "norm1.shift": hf_sd[h + "ln_1.bias"],
                b + "norm2.scale": hf_sd[h + "ln_2.weight"],
                b + "norm2.shift": hf_sd[h + "ln_2.bias"],
            }
        )
    return ours


def load_weights_into_gpt(gpt, hf_sd):
    """把 HF 的 GPT-2 权重转换后加载进 gpt（qkv_bias=True，context_length 要和权重一致）。返回 (converted, load_state_dict 的结果)。

    用 strict=False，因为因果掩码是 buffer，创建模型时已经建好，所以 missing_keys 里只能是掩码；
    strict=False 会放过漏掉的参数，所以这里显式检查：多出来的 key、漏掉的非掩码 key 都会抛 ValueError。
    形状不对 load_state_dict 本身就会报错。
    """
    converted = convert_gpt2_state_dict(hf_sd, len(gpt.trf_blocks))
    result = gpt.load_state_dict(converted, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"转换出了模型里没有的 key: {result.unexpected_keys}")
    missing = [k for k in result.missing_keys if not k.endswith(".att.mask")]
    if missing:
        raise ValueError(f"这些参数没有被加载，会保持随机初始化: {missing}")
    return converted, result


def gpt2_config(name="gpt2", **overrides):
    """OpenAI 的 GPT-2 配置：上下文 1024、Q / K / V 带偏置、drop_rate 0.1（可以用 overrides 覆盖，比如微调时 drop_rate=0.0）。

    name 是 "gpt2"（124M）、"gpt2-medium"（355M）、"gpt2-large"（774M）、"gpt2-xl"（1558M）。
    """
    if name not in _GPT2_SIZES:
        raise ValueError(f"未知模型 {name!r}，可选：{', '.join(_GPT2_SIZES)}")
    emb_dim, n_layers, n_heads = _GPT2_SIZES[name]
    config = {**GPT_CONFIG_124M, "emb_dim": emb_dim, "n_layers": n_layers, "n_heads": n_heads, "context_length": 1024, "qkv_bias": True}
    return {**config, **overrides}


def load_pretrained_gpt2(name="gpt2", **config_overrides):
    """下载（已下载过就直接用）OpenAI 的 GPT-2 权重，加载进 GPTModel，返回 eval() 模式的模型。

    权重来自 HF 的 openai-community/<name> 的 model.safetensors，放在 models/<name>/。
    验证过 "gpt2" 和 "gpt2-medium"（和 HF 的 GPT2LMHeadModel 对比 logits、贪心生成和书里逐字相同，见 tests/test_ch05.py）；
    "gpt2-large"、"gpt2-xl" 用同一套映射，但还没有对照过。
    """
    config = gpt2_config(name, **config_overrides)
    hf_sd = load_file(download_gpt2(name))
    model = GPTModel(config)
    load_weights_into_gpt(model, hf_sd)
    return model.eval()
