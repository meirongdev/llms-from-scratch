# CLAUDE.md

学习《Build a Large Language Model (From Scratch)》的个人实验仓库。用户在这里一章章手写代码、做实验、记笔记。

- **用最新技术栈，书的代码只作参考**：uv ≥ 0.13 + Python 3.15 + PyTorch 2.15；不装 TensorFlow，不依赖 `llms-from-scratch` 包。书里过时的做法（如 TF 读 GPT-2 权重）要换成现代写法（safetensors + huggingface_hub），而不是把旧依赖加回来。
- 书的官方仓库（只读参考）：https://github.com/rasbt/LLMs-from-scratch ，参考实现在 `pkg/llms_from_scratch/`。
- 文档里引用书的代码一律用 GitHub 链接（`https://github.com/rasbt/LLMs-from-scratch/blob/main/<路径>`，目录用 `tree/main`），不写任何本机路径。
- 命令一律用 `uv run ...`，加依赖用 `uv add`。
- 目录：`chXX/` 放 notebook 和笔记；`src/llm_lab/` 放用户自己沉淀下来的实现；`tests/` 拿用户的实现和 PyTorch 内置 / HF transformers 对照；`data/`、`models/` 不进 git。
- 这是学习仓库：用户问问题时优先解释原理、指出书里对应位置，不要直接替用户把章节代码写完，除非用户明确要求。
- 笔记和对话用中文。
