"""给 visualizations/llm-journey.html 取数：一句 "Every effort moves you" 走完整条流水线。

页面里 DATA.THREAD 的数字都由这个脚本打印出来（CPU、seed 123，GPT-2 124M 权重要先下载到 models/gpt2/）：

    uv run python scripts/llm_journey_numbers.py
"""

import json

import tiktoken
import torch
import torch.nn.functional as F

from llm_lab.ch04 import GPT_CONFIG_124M, GPTModel
from llm_lab.ch05 import generate, load_pretrained_gpt2

PROMPT = "Every effort moves you"
TARGET = "Every effort moves you forward"


def main():
    tok = tiktoken.get_encoding("gpt2")
    out = {}

    ids = tok.encode(PROMPT)
    out["ids"] = ids
    out["pieces"] = [tok.decode([i]) for i in ids]
    out["next"] = tok.encode(" forward")

    # 参数随机的 GPTModel：贪心续写 6 个 token
    torch.manual_seed(123)
    rand = GPTModel(GPT_CONFIG_124M).eval()
    x = torch.tensor([ids])
    out["randGen"] = tok.decode(generate(rand, x, 6, 1024)[0].tolist())

    # 加载 OpenAI 的 GPT-2：下一个 token 的分布、温度、top-k
    gpt = load_pretrained_gpt2("gpt2")
    with torch.no_grad():
        logits = gpt(x)[0, -1]
    top5 = torch.topk(logits, 5).indices
    out["nextLabels"] = [tok.decode([i]) for i in top5.tolist()]

    def top5_and_rest(probs):
        p = [round(probs[i].item(), 4) for i in top5]
        return p + [round(1 - sum(probs[i].item() for i in top5), 4)]

    out["temp"] = {str(t): top5_and_rest(torch.softmax(logits / t, -1)) for t in (0.1, 0.5, 1.0, 2.0, 5.0)}
    out["topk"] = {}
    for k in (1, 3, 5):
        kept = logits.masked_fill(logits < torch.topk(logits, k).values[-1], float("-inf"))
        out["topk"][str(k)] = top5_and_rest(torch.softmax(kept, -1))

    # 交叉熵：目标 = 输入错一位，逐个位置看正确答案的概率
    full = tok.encode(TARGET)
    inp, tgt = torch.tensor([full[:-1]]), torch.tensor(full[1:])
    with torch.no_grad():
        lp = torch.log_softmax(gpt(inp)[0], -1)
        lp_rand = torch.log_softmax(rand(inp)[0], -1)
    out["ce"] = [
        {"ctx": tok.decode(full[: i + 1]), "tgt": tok.decode([t]), "p": round(lp[i, t].exp().item(), 6), "nll": round(-lp[i, t].item(), 4)}
        for i, t in enumerate(tgt.tolist())
    ]
    out["lossPretrained"] = round(F.nll_loss(lp, tgt).item(), 4)
    out["lossRandom"] = round(F.nll_loss(lp_rand, tgt).item(), 4)

    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
