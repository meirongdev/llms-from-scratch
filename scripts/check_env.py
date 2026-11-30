"""环境自检：uv run python scripts/check_env.py"""

import platform
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQUIRED = ["torch", "tiktoken", "numpy", "pandas", "matplotlib", "tqdm", "safetensors", "huggingface-hub", "jupyterlab"]
OPTIONAL = ["transformers", "tokenizers", "scikit-learn"]  # ref 组


def ok(msg: str) -> None:
    print(f"[OK]   {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def main() -> int:
    failures = 0

    print(f"Python {platform.python_version()} on {platform.platform()}")  # 版本由 requires-python 保证

    for pkg in REQUIRED:
        try:
            ok(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            fail(f"{pkg} 未安装（uv sync）")
            failures += 1
    for pkg in OPTIONAL:
        try:
            ok(f"{pkg} {version(pkg)}（ref 组）")
        except PackageNotFoundError:
            print(f"[--]   {pkg} 未安装（可选：uv sync --group ref）")

    import torch
    import torch.nn.functional as F

    from llm_lab import get_device

    device = get_device()
    ok(f"device = {device}（MPS 可用: {torch.backends.mps.is_available()}）")

    def sync() -> None:  # GPU 是异步执行的，计时前后都要同步
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    for dtype in (torch.float32, torch.bfloat16):
        a = torch.randn(2048, 2048, device=device, dtype=dtype)
        a @ a  # 预热
        sync()
        start = time.perf_counter()
        for _ in range(10):
            a @ a
        sync()
        elapsed = time.perf_counter() - start
        ok(f"{dtype} matmul 2048²×10：{elapsed * 1000:.0f} ms（≈{10 * 2 * 2048**3 / elapsed / 1e12:.1f} TFLOPS）")

    q = k = v = torch.randn(2, 4, 16, 8, device=device)  # (batch, heads, seq, head_dim)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out.shape == q.shape
    ok("F.scaled_dot_product_attention(is_causal=True) 可用（ch03 的对照实现）")

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    ids = enc.encode(text, allowed_special={"<|endoftext|>"})
    assert enc.decode(ids) == text
    ok(f"tiktoken gpt2 编码/解码往返一致（{len(ids)} tokens）")

    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.safetensors"
        tensors = {"w": torch.randn(3, 4)}
        save_file(tensors, path)
        torch.testing.assert_close(load_file(path)["w"], tensors["w"])
    ok("safetensors 保存/读取往返一致（ch05 加载 GPT-2 权重用）")

    print()
    print("全部通过 ✅" if failures == 0 else f"{failures} 项失败 ❌")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
