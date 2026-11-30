"""环境冒烟测试。写自己的实现后，在这个目录下加对照测试（示例见 README）。"""

import pytest
import tiktoken
import torch
from safetensors.torch import load_file, save_file

from llm_lab import DATA_DIR, MODELS_DIR, download_gpt2, get_device


def test_project_dirs_exist():
    assert DATA_DIR.is_dir()
    assert MODELS_DIR.is_dir()


def test_get_device_returns_usable_device():
    device = get_device()
    x = torch.ones(2, 2, device=device)
    assert (x @ x).sum().item() == 8.0


def test_tiktoken_roundtrip():
    enc = tiktoken.get_encoding("gpt2")
    text = "Akwirw ier"
    assert enc.decode(enc.encode(text)) == text


def test_safetensors_roundtrip(tmp_path):
    tensors = {"wte.weight": torch.randn(10, 4)}
    save_file(tensors, tmp_path / "m.safetensors")
    torch.testing.assert_close(load_file(tmp_path / "m.safetensors")["wte.weight"], tensors["wte.weight"])


def test_download_gpt2_rejects_unknown_name():
    with pytest.raises(ValueError, match="未知模型"):
        download_gpt2("gpt3")
