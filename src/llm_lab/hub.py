"""下载 GPT-2 预训练权重（safetensors），取代书里基于 TensorFlow 的 gpt_download.py。"""

from pathlib import Path

from huggingface_hub import hf_hub_download

from llm_lab.utils import MODELS_DIR

GPT2_REPOS = {
    "gpt2": "openai-community/gpt2",  # 124M
    "gpt2-medium": "openai-community/gpt2-medium",  # 355M
    "gpt2-large": "openai-community/gpt2-large",  # 774M
    "gpt2-xl": "openai-community/gpt2-xl",  # 1558M
}


def download_gpt2(name: str = "gpt2") -> Path:
    """把 model.safetensors 下载到 models/<name>/ 并返回路径；已下载过就直接返回。

    文件里的 key 是 HF 的命名（wte.weight、h.0.attn.c_attn.weight…），
    映射进自己的 GPTModel 是 ch05 的练习。注意三点：c_attn / c_proj / c_fc 的 weight 是 (in, out)（HF 用 Conv1D），
    赋给 nn.Linear 前要转置；c_attn 把 Q / K / V 融合在一起，要先拆开；没有 lm_head.weight（和 wte 共享）。参考
    https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/02_alternative_weight_loading/weight-loading-hf-safetensors.ipynb
    """
    if name not in GPT2_REPOS:
        raise ValueError(f"未知模型 {name!r}，可选：{', '.join(GPT2_REPOS)}")
    return Path(hf_hub_download(GPT2_REPOS[name], "model.safetensors", local_dir=MODELS_DIR / name))
