"""ch02：滑动窗口采样和 DataLoader。

从 ch02/ch02.ipynb 沉淀下来的最终实现（笔记和实验记录见 ch02/README.md）：

- GPTDatasetV1：把一段文本编码成 token ID，用滑动窗口切成 (x, y)，y 是 x 错开一位（步骤 5）
- create_dataloader_v1：用 GPT-2 的 BPE 编码，再包成 DataLoader（步骤 5）

没有收进来的：SimpleTokenizerV1 / V2（手写的词级 tokenizer，只用来理解词表和 <|unk|>，后面的章节不会再用）。

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch02.py

对照测试在 tests/test_ch02.py：Tensor.unfold（一步取出所有窗口）、tiktoken。
"""

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = ["GPTDatasetV1", "create_dataloader_v1"]


class GPTDatasetV1(Dataset):
    """滑动窗口数据集：第 i 个样本是 (x, y)，x = token_ids[s : s + L]，y = token_ids[s + 1 : s + L + 1]。

    窗口的起点是 range(0, N - L, stride)，样本数 = ceil((N - L) / stride)，其中 N 是 token 总数、L 是 max_length。
    减去 L 是为了保证最后一个窗口的目标 y 不越界。文本短到凑不够一个窗口（N <= L）时，数据集是空的。
    """

    def __init__(self, txt, tokenizer, max_length, stride):
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        self.input_ids = []
        self.target_ids = []
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i : i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1 : i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    """GPT-2 的 BPE（tiktoken）编码 txt，切窗口，包成 DataLoader。

    shuffle=True 时，打乱的顺序在每个 epoch 开始迭代（iter(loader)）时才从全局随机数里抽：
    要复现，必须在开始迭代之前固定种子，并保证中间没有别的代码消耗随机数（ch02 步骤 5.8）。

    文本短到凑不够一个窗口时，数据集是空的：shuffle=False 得到一个空的 DataLoader，shuffle=True 则直接报 ValueError（样本数为 0）。
    """
    dataset = GPTDatasetV1(txt, tiktoken.get_encoding("gpt2"), max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)
