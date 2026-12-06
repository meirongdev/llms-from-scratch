"""GPT-2 small 的 144 个注意力头：有没有分工、有多少冗余。ch03 笔记「步骤 6 补充」的数字由它打印。

CPU、确定性，约 70 秒；GPT-2 124M 权重要先下载到 models/gpt2/，the-verdict.txt 在 data/：

    uv run python scripts/attention_heads_probe.py

两部分：
1. 50 个随机 token 原样重复两遍，统计每个头的注意力：看前一个 token（前一个 token 头）、
   看「上次出现时的下一个 token」（归纳头）、看第一个 token（注意力汇聚）；再消融归纳头，看第二遍还能不能照抄。
2. the-verdict 前 1028 个 token 上逐个消融 144 个头，再一次消融一批，看损失怎么变。

消融用均值消融（mean ablation）：把一个头在 out_proj 之前的那 head_dim 个通道换成它在同一批数据上的平均值。
"""

import tiktoken
import torch
import torch.nn.functional as F

from llm_lab.ch05 import load_pretrained_gpt2
from llm_lab.utils import DATA_DIR

T = 50  # 随机序列的长度，重复两遍


def main():
    torch.manual_seed(0)
    model = load_pretrained_gpt2("gpt2")  # CPU，eval 模式
    blocks = list(model.trf_blocks)
    n_layers, n_heads = len(blocks), blocks[0].att.num_heads
    head_dim = blocks[0].att.head_dim

    def loss_per_pos(ids):
        with torch.no_grad():
            logits = model(ids[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="none").view(ids.shape[0], -1)

    def capture(module_of, store, fn):
        """在每层的某个子模块上挂 forward pre-hook，把 fn(输入) 存进 store[层号]。"""
        return [
            module_of(b).register_forward_pre_hook(lambda m, inp, layer=layer: store.__setitem__(layer, fn(inp[0])))
            for layer, b in enumerate(blocks)
        ]

    def head_means(ids):
        """每层 out_proj 输入的通道平均值（拼接后的各头输出），给均值消融用。"""
        means = {}
        hooks = capture(lambda b: b.att.out_proj, means, lambda x: x.mean(dim=(0, 1)))
        loss_per_pos(ids)
        for h in hooks:
            h.remove()
        return means

    def ablated_loss(ids, heads, means):
        """把 heads（[(层, 头), …]）在 out_proj 之前的通道换成平均值，返回每个位置的损失。"""
        by_layer = {}
        for layer, head in heads:
            by_layer.setdefault(layer, []).append(head)

        def make_pre(layer, hs):
            def pre(m, inp):
                x = inp[0].clone()
                for head in hs:
                    sl = slice(head * head_dim, (head + 1) * head_dim)
                    x[..., sl] = means[layer][sl]
                return (x,)

            return pre

        hooks = [blocks[layer].att.out_proj.register_forward_pre_hook(make_pre(layer, hs)) for layer, hs in by_layer.items()]
        out = loss_per_pos(ids)
        for h in hooks:
            h.remove()
        return out

    def as_heads(flat_idx):
        return [(int(j) // n_heads, int(j) % n_heads) for j in flat_idx]

    def top(mat, k=6):
        v, idx = mat.flatten().topk(k)
        return ", ".join(f"{layer}.{head}({float(x):.2f})" for x, (layer, head) in zip(v, as_heads(idx), strict=True))

    g = torch.Generator().manual_seed(0)

    # ---------- 1. 重复的随机 token 序列 ----------
    rand = torch.randint(1000, 20000, (8, T), generator=g)
    seq = torch.cat([rand, rand], dim=1)

    attn = {}  # att.dropout 的输入就是 softmax 之后的注意力权重 (b, h, n, n)
    hooks = capture(lambda b: b.att.dropout, attn, lambda x: x.detach())
    lp = loss_per_pos(seq)
    for h in hooks:
        h.remove()

    prev = torch.zeros(n_layers, n_heads)
    induction = torch.zeros(n_layers, n_heads)
    first = torch.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        a = attn[layer]
        i = torch.arange(1, a.shape[-1])
        prev[layer] = a[:, :, i, i - 1].mean(dim=(0, 2))
        i2 = torch.arange(T + 1, 2 * T - 1)  # 第二遍里的位置（模型输入只有前 2T-1 个 token）
        induction[layer] = a[:, :, i2, i2 - T + 1].mean(dim=(0, 2))
        first[layer] = a[:, :, 1:, 0].mean(dim=(0, 2))

    print("== 1. 重复的随机 token 序列（8 条 × 50 个 token × 2 遍）==")
    print(f"每个位置的平均损失：第一遍 {lp[:, : T - 1].mean():.3f}（没见过）  第二遍 {lp[:, T:].mean():.3f}（能照抄）")
    print("前一个 token 头：", top(prev))
    print("归纳头：        ", top(induction))
    print(f"第一个 token 平均权重 > 0.5 的头：{int((first > 0.5).sum())} / {n_layers * n_heads}")
    print("各层平均（第一个 token 的权重）：", " ".join(f"{float(x):.2f}" for x in first.mean(dim=1)))

    means_rep = head_means(seq)
    top_induction = as_heads(induction.flatten().topk(5).indices)
    random5 = as_heads(torch.randperm(n_layers * n_heads, generator=g)[:5])
    for name, heads in [("归纳分最高的 5 个头", top_induction), ("随机 5 个头", random5)]:
        lp2 = ablated_loss(seq, heads, means_rep)
        print(f"消融{name} {heads}：第二遍损失 {lp[:, T:].mean():.3f} → {lp2[:, T:].mean():.3f}")

    # ---------- 2. 自然文本上的消融 ----------
    tok = tiktoken.get_encoding("gpt2")
    ids = torch.tensor(tok.encode((DATA_DIR / "the-verdict.txt").read_text())[: 4 * 257]).view(4, 257)
    means_txt = head_means(ids)
    base = loss_per_pos(ids).mean().item()

    delta = torch.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        for head in range(n_heads):
            delta[layer, head] = ablated_loss(ids, [(layer, head)], means_txt).mean().item() - base
    rel = delta / base

    print("\n== 2. the-verdict 前 1028 个 token（4 段 × 257），逐个均值消融 ==")
    print(f"基线损失 {base:.4f}")
    print(f"损失变化 < 0.5% 的头：{int((rel.abs() < 0.005).sum())} / {n_layers * n_heads}；> 2% 的头：{int((rel > 0.02).sum())}")
    print("影响最大的 6 个头：", top(delta))
    print("第 1 部分的归纳头 / 前一个 token 头，在这里单独消融：", end="")
    print("，".join(f"{layer}.{head} {float(rel[layer, head]) * 100:+.2f}%" for layer, head in top_induction + [(4, 11)]))

    order = delta.flatten().argsort()  # 单独影响从小到大
    for k in (36, 72, 108):
        for name, idx in [("单独影响最小的", order[:k]), ("随机", torch.randperm(n_layers * n_heads, generator=g)[:k])]:
            loss_k = ablated_loss(ids, as_heads(idx), means_txt).mean().item()
            print(f"同时消融{name} {k} 个头：损失 {base:.3f} → {loss_k:.3f}")


if __name__ == "__main__":
    main()
