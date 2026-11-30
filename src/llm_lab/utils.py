"""跨章节复用的小工具。"""

from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"  # 数据集（the-verdict.txt、SMS spam、instruction data…）
MODELS_DIR = PROJECT_ROOT / "models"  # GPT-2 权重、自己训练的 checkpoint


def get_device(allow_mps: bool = True) -> torch.device:
    """返回当前可用的加速器（CUDA / MPS…），没有就用 CPU。

    想和书里的数字逐位对上时用 allow_mps=False：同样的随机种子，
    MPS 和 CPU 的结果可能不同，见
    https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/19_cpu_mps_differences
    """
    device = torch.accelerator.current_accelerator(check_available=True)
    if device is None or (device.type == "mps" and not allow_mps):
        return torch.device("cpu")
    return device
