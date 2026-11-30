"""自己的实现：读完一章后，把稳定下来的代码沉淀到 llm_lab/chXX.py。

参考来源（都只用来对照，不直接依赖）：
- 书的代码：https://github.com/rasbt/LLMs-from-scratch/tree/main/pkg/llms_from_scratch
- PyTorch 内置：nn.LayerNorm、nn.GELU(approximate="tanh")、F.scaled_dot_product_attention…
- HF transformers：GPT2LMHeadModel 等
"""

from llm_lab.hub import download_gpt2
from llm_lab.utils import DATA_DIR, MODELS_DIR, PROJECT_ROOT, get_device

__all__ = ["DATA_DIR", "MODELS_DIR", "PROJECT_ROOT", "download_gpt2", "get_device"]
