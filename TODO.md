# 待办

跟踪这个仓库里还没做的事。完成一项就打勾，后面写上提交号；想到新的，加到对应的分组里。知识点的全貌见 [KNOWLEDGE_MAP.md](KNOWLEDGE_MAP.md)。

最后更新：2026-12-06

## 进行中：附录 E · 用 LoRA 做参数高效微调

步骤 1 ~ 3 已完成（notebook、笔记、[freezing.md](appendix-E/freezing.md)），还没有提交。

- [x] 步骤 1 · 准备：LoRA 要解决什么；数据和模型；ΔW 真的是低秩的吗
- [x] 步骤 2 · `LoRALayer`：A、B、rank、alpha；初始化；缩放和学习率
- [x] 步骤 3 · 换上 LoRA：`LinearWithLoRA`、`replace_linear_with_lora`；冻结；和 HF `peft` 对照
  - [x] `uv add --group ref peft`（0.22.0）
- [ ] 步骤 4 · 训练：书里的设置，和书里的数字对照；重新计时（准备阶段 191 秒时机器上还在跑别的程序）；和 ch06 的三种训练范围比较
- [ ] 步骤 5 · 实验：rank；只加在注意力上 vs 所有线性层；A 的初始化（书里按 r 定大小 vs PEFT 按 d_in）；印刷版的缩放（`alpha · xAB`、lr 5e-5）vs 现在（`alpha / r`、lr 8e-4）
- [ ] 步骤 6 · 合并（merge）、只存 adapter；回顾；沉淀
  - [ ] `src/llm_lab/appendix_e.py`
  - [ ] `tests/test_appendix_e.py`：和 `peft`、`torch.nn.utils.parametrize` 对照；变异检验
  - [ ] 根目录 README：目录树、进度

## 正文还没做的

- [ ] **Ch01 · 理解大语言模型**：没有代码。写笔记，用自己的话回答 [ch01/README.md](ch01/README.md) 里的三个自测问题（GPT 为什么叫自回归、预训练和微调的区别、注意力解决什么问题）。
- [ ] **书里的练习**：答案在每章的 `exercise-solutions.ipynb`（链接在各章 README 的「参考」里；附录 C 只是指向它们）。笔记里已经做过的：练习 3.1、7.2、A.4，以及 ch05 里「预训练的 GPT-2 在 the-verdict 上的损失」那道。其余的逐章过一遍：
  - [ ] ch02
  - [ ] ch03（3.1 已做）
  - [ ] ch04
  - [ ] ch05（预训练模型的损失已做）
  - [ ] ch06
  - [ ] ch07（7.2 已做）
  - [ ] 附录 A（A.4 已做）
- [ ] **附录 B · 参考文献和延伸阅读**：没有代码，[官方 README](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-B) 列了每章的延伸阅读，按兴趣挑着读。

## 笔记里留下的疑点

都是笔记里明确写了「没有验证」「没有深究」的地方。

- [ ] **`gpt2-large`、`gpt2-xl` 的权重映射还没和 HF 对照**：`gpt2` 和 `gpt2-medium` 已经对照过（logits、贪心生成和书里逐字相同）。见 `llm_lab.ch05.load_pretrained_gpt2` 的文档。
- [ ] **ch06：分类头看到的特征集中在 3 个维度**（496、430、703），只是实测，没有深究原因。预训练语言模型里常见的「离群维度」。
- [ ] **附录 A：DDP 的 CUDA 分支**（`nccl`、`device_ids`）只按文档写了，没在 NVIDIA 机器上运行过。
- [ ] **ch07：书里的评委（Llama 3 8B）没有测**，实际用的是本地的 Gemma 4。要和书里的分数直接比较，需要用同一个评委。

## 工程

- [ ] **推送**：本地 `main` 比 `origin/main` 多 5 个提交（ch06、ch05 补充、ch07、附录 A、附录 D），还没 push。

## 可选：书的 bonus 材料

按兴趣挑。每一项都链接到官方仓库的目录；「和本仓库的关系」说明它接着哪一步。

这张表是按「官方有什么」列的，不等于按本仓库的目标（理解训练、理清概念）排的。按那个目标筛，下面这些大多是**推理侧**的：KV cache、GQA、MLA、跨层 KV 共享，省的是显存和 cache，训练时用不上。**训练侧**的只有 RoPE（位置信息进 Q / K，训练长度和推理长度可以解耦，见 ch05 的 `07_gpt_to_llama`）、SWA（窗口宽度是训练超参），以及 `10_llm-training-speed`——SDPA 不必物化 `(b, h, n, n)` 的分数矩阵，显存不再随词数平方增长，直接决定训练时能开多长的序列、多大的 batch。

| 章 | bonus | 内容 | 和本仓库的关系 |
| --- | --- | --- | --- |
| ch02 | [05_bpe-from-scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/05_bpe-from-scratch) | 从零实现 BPE 分词器 | ch02 步骤 4 只用了 `tiktoken`；自己实现一遍再和它对照 |
| ch03 | [02_bonus_efficient-multihead-attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03/02_bonus_efficient-multihead-attention) | 多头注意力的各种实现，包括 `scaled_dot_product_attention`（FlashAttention） | `llm_lab.ch03` 是手写的；可以在 MPS 上比速度 |
| ch04 | [03_kv-cache](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache) | 生成时缓存 K、V，不重复计算 | `generate_text_simple` 每生成一个 token 都把整段重算一遍 |
| ch04 | [04_gqa](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/04_gqa)、[05_mla](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/05_mla)、[06_swa](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/06_swa)、[07_moe](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/07_moe)、[08_deltanet](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet)、[09_dsa](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/09_dsa)、[10_kv-sharing](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/10_kv-sharing) | 现代架构里的注意力、线性注意力和前馈网络变体（上游 README 里是一个 `## Attention Alternatives` 分组） | 在 ch04 的 `GPTModel` 上逐个替换 |
| ch05 | [03_bonus_pretraining_on_gutenberg](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/03_bonus_pretraining_on_gutenberg) | 在更大的数据上预训练 | ch05、附录 D 的数据太小，几个 epoch 就背下了训练集；配合附录 D 的 checkpoint |
| ch05 | [10_llm-training-speed](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/10_llm-training-speed) | 训练提速的一系列改动 | 接着附录 A 步骤 6（`autocast`、`torch.compile`） |
| ch05 | [18_muon](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/18_muon) | Muon 优化器 | 和附录 D 用的 AdamW 对比 |
| ch05 | [19_cpu_mps_differences](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/19_cpu_mps_differences) | CPU 和 MPS 结果的差别 | 附录 A 步骤 6、附录 D 步骤 5 都碰到过 |
| ch05 | [07_gpt_to_llama](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama)、[11_qwen3](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)、[17_gemma4](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/17_gemma4) | 从 GPT 改成 Llama，以及从零实现更新的开源模型 | 本机 ch07 的评委就是 Gemma 4 |
| ch06 | [02_bonus_additional-experiments](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06/02_bonus_additional-experiments) | 分类微调的各种对比（模型大小、训练范围、填充、LoRA） | ch06 步骤 5 做过其中几项；附录 E 之后可以补 LoRA 那一行 |
| ch07 | [04_preference-tuning-with-dpo](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/04_preference-tuning-with-dpo) | DPO 偏好微调 | 指令微调之后的下一步 |
| ch07 | [03_model-evaluation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/03_model-evaluation) | 用大模型评估回复 | ch07 步骤 6 的评委实验 |
