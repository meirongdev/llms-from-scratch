"""附录 A：PyTorch 入门。

从 appendix-A/appendix-A.ipynb 沉淀下来的最终实现（笔记和实验记录见 appendix-A/README.md）：

- NeuralNetwork：两个隐藏层（30、20 个神经元，ReLU）的多层感知机，输出 logits（步骤 3）
- ToyDataset：最简单的 Dataset，和 torch 自带的 TensorDataset 等价（步骤 4）
- toy_data：书里的玩具数据，训练集 5 个、测试集 2 个样本，每个 2 个特征、标签 0 / 1（步骤 4）
- compute_accuracy：在一个 DataLoader 上算分类准确率（步骤 5、6）

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_a.py

为什么连 ToyDataset 这样简单的类也要放进模块：DataLoader 用 num_workers > 0 时，worker 子进程要 import 到
Dataset 的类。macOS 默认用 spawn、Python 3.14 起 Linux 默认用 forkserver，子进程里都找不到 notebook 里定义的类，
报 module '__main__' has no attribute 'ToyDataset'（步骤 4.5）。

对照测试在 tests/test_appendix_a.py：和 nn.Sequential、TensorDataset、scikit-learn 的 accuracy_score 对照；
再和书里公布的数字对照（参数个数、种子 123 下的输出、A.6 的 batch、A.7 每步的损失和训练后的输出）。

和书里的写法比，有意的不同：
- compute_accuracy 合并了书里 code-part1（没有 device 参数）和 code-part2（有 device 参数）的两个版本：
  device=None 时不搬数据。整个循环放在 no_grad 里；空的 DataLoader 返回 nan（书里会除以 0）。
- toy_data 是新增的：书里在 notebook 和 DDP 脚本里各写了一遍这些数据。
"""

import torch
from torch import nn
from torch.utils.data import Dataset


class NeuralNetwork(nn.Module):
    """书里 A.5 的网络：num_inputs → 30 → 20 → num_outputs，隐藏层用 ReLU，输出层不加激活（输出 logits）。"""

    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_inputs, 30),  # 第 1 个隐藏层
            nn.ReLU(),
            nn.Linear(30, 20),  # 第 2 个隐藏层
            nn.ReLU(),
            nn.Linear(20, num_outputs),  # 输出层
        )

    def forward(self, x):
        return self.layers(x)


class ToyDataset(Dataset):
    """第 index 个样本是 (features[index], labels[index])。"""

    def __init__(self, X, y):
        self.features = X
        self.labels = y

    def __getitem__(self, index):
        return self.features[index], self.labels[index]

    def __len__(self):
        return self.labels.shape[0]


def toy_data():
    """书里 A.6 的玩具数据，返回 (X_train, y_train, X_test, y_test)。"""
    X_train = torch.tensor([[-1.2, 3.1], [-0.9, 2.9], [-0.5, 2.6], [2.3, -1.1], [2.7, -1.5]])
    y_train = torch.tensor([0, 0, 0, 1, 1])
    X_test = torch.tensor([[-0.8, 2.8], [2.6, -1.6]])
    y_test = torch.tensor([0, 1])
    return X_train, y_train, X_test, y_test


def compute_accuracy(model, dataloader, device=None):
    """预测（logits 取 argmax）等于标签的比例。device 不为 None 时，把每个 batch 搬到 device 上。

    正确个数累加成一个张量，最后才 .item()：在 GPU 上，每个 batch 都 .item() 会让 CPU 停下来等 GPU。
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in dataloader:
            if device is not None:
                features, labels = features.to(device), labels.to(device)
            predictions = torch.argmax(model(features), dim=1)
            correct = correct + torch.sum(predictions == labels)
            total += labels.shape[0]
    if total == 0:
        return float("nan")
    return (correct / total).item()
