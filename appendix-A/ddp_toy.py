"""附录 A 步骤 7：用 DDP（DistributedDataParallel）训练书里的玩具网络，并检查它到底做了什么。

运行（在仓库根目录；起两个进程，CPU + gloo）：

    uv run torchrun --nproc_per_node=2 --master-addr=127.0.0.1 --master-port=29500 appendix-A/ddp_toy.py

对应书里的 DDP-script.py / DDP-script-torchrun.py：
https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/DDP-script-torchrun.py

和书里的不同（PyTorch 2.15，Mac 上验证过；CUDA 那条分支这台机器上没法验证）：
- 用 torchrun 启动，不用 mp.spawn，也不在代码里写 MASTER_ADDR、MASTER_PORT（由 torchrun 设好）。
  这台 Mac 上要同时写 --master-addr=127.0.0.1 和 --master-port：只写地址（2.12 起端口默认由系统分配）、
  --standalone、c10d rendezvous 都会一直重试解析主机名，卡住。
- 没有 NVIDIA 卡时用 CPU + gloo：Mac 上没有 NCCL，MPS 张量也不支持分布式通信。
  backend 要写明：init_process_group() 不写时，在这台机器上包装 DDP 会报 No backend type associated with device type cpu。
- 有 NVIDIA 卡时用 torch.accelerator.set_device_index + init_process_group(backend="nccl", device_id=...)，
  代替书里的 torch.cuda.set_device。
- 数据从 llm_lab.appendix_a 导入，不再在脚本里重写一遍。
- 多了三项检查（rank 0 打印）：
  1. 第一步：各进程只用自己的数据算出的梯度不同；DDP 反向传播后的梯度 = 它们的平均；
  2. 训练结束：各进程的参数逐位相同；
  3. 单进程训练、每一步把各进程的 batch 拼成一个大 batch：参数和 DDP 训练出的一致。
"""

import copy
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from llm_lab.appendix_a import NeuralNetwork, ToyDataset, compute_accuracy, toy_data

NUM_EPOCHS = 3
BATCH_SIZE = 2  # 每个进程的 batch 大小
LR = 0.5
SEED = 123


def setup():
    """初始化进程组。torchrun 已经设好了 RANK、WORLD_SIZE、LOCAL_RANK、MASTER_ADDR、MASTER_PORT 这些环境变量。"""
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():  # 多张 NVIDIA 卡：每个进程一张卡，用 NCCL（这台 Mac 上没有验证过）
        device = torch.device("cuda", local_rank)
        torch.accelerator.set_device_index(local_rank)
        dist.init_process_group(backend="nccl", device_id=device)
    else:  # Mac 或没有 GPU：CPU + gloo
        device = torch.device("cpu")
        dist.init_process_group(backend="gloo")
    return dist.get_rank(), dist.get_world_size(), device


def batches_of_each_rank(dataset, world_size, epoch):
    """不通信，算出每个进程在这个 epoch 会拿到哪些 batch（样本的索引）：DistributedSampler 只由 seed 和 epoch 决定。"""
    result = []
    for rank in range(world_size):
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED)
        sampler.set_epoch(epoch)
        indices = list(sampler)
        full = len(indices) // BATCH_SIZE * BATCH_SIZE  # DataLoader 的 drop_last=True：丢掉不满的最后一批
        result.append([indices[i : i + BATCH_SIZE] for i in range(0, full, BATCH_SIZE)])
    return result


def flat(tensors):
    return torch.cat([t.detach().flatten() for t in tensors])


def gather(vector, world_size):
    """把每个进程的一维张量收集起来，返回一个列表（第 i 个来自 rank i）。"""
    out = [torch.zeros_like(vector) for _ in range(world_size)]
    dist.all_gather(out, vector)
    return out


def single_process_reference(X_train, y_train, world_size):
    """单进程训练：初始参数相同，每一步把各进程的 batch 拼成一个大 batch，损失对大 batch 取平均。"""
    torch.manual_seed(SEED)
    model = NeuralNetwork(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    dataset = ToyDataset(X_train, y_train)
    for epoch in range(NUM_EPOCHS):
        per_rank = batches_of_each_rank(dataset, world_size, epoch)
        for step in range(len(per_rank[0])):
            indices = [i for rank_batches in per_rank for i in rank_batches[step]]
            loss = F.cross_entropy(model(X_train[indices]), y_train[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def main():
    rank, world_size, device = setup()
    X_train, y_train, X_test, y_test = toy_data()
    train_ds = ToyDataset(X_train, y_train)

    # 每个进程拿到互不重叠的一份索引；样本数不能整除进程数时，重复几个样本补齐
    sampler = DistributedSampler(train_ds, shuffle=True, seed=SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)  # 有 sampler 就不能再写 shuffle

    torch.manual_seed(SEED)  # 各进程初始参数相同（DDP 包装时还会从 rank 0 广播一次，保证一致）
    model = NeuralNetwork(2, 2).to(device)
    ddp_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=LR)

    for epoch in range(NUM_EPOCHS):
        sampler.set_epoch(epoch)  # 每个 epoch 换一种打乱方式；所有进程用同一个 seed + epoch，所以分得一致
        ddp_model.train()
        for step, (features, labels) in enumerate(train_loader):
            features, labels = features.to(device), labels.to(device)

            if epoch == 0 and step == 0:  # 检查 1 的准备：同样的参数，不经过 DDP，只用自己的数据算梯度
                plain = copy.deepcopy(model)
                local_loss = F.cross_entropy(plain(features), labels)
                local_grad = flat(torch.autograd.grad(local_loss, list(plain.parameters())))

            loss = F.cross_entropy(ddp_model(features), labels)
            optimizer.zero_grad()
            loss.backward()  # DDP 在这里把各进程的梯度 all-reduce，求平均

            if epoch == 0 and step == 0:
                synced_grad = flat(p.grad for p in model.parameters())
                local_grads = gather(local_grad, world_size)
                if rank == 0:
                    differ = not torch.equal(local_grads[0], local_grads[1])
                    is_mean = torch.allclose(synced_grad, torch.stack(local_grads).mean(dim=0), atol=1e-7)
                    print(f"检查 1 · 第一步，各进程只用自己的数据算出的梯度不同: {differ}", flush=True)
                    print(f"检查 1 · DDP 反向传播后的梯度 = 各进程梯度的平均: {is_mean}", flush=True)

            optimizer.step()
            print(
                f"[rank {rank}] epoch {epoch + 1} | 样本 {list(sampler)[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]} | 标签 {labels.tolist()} | 损失 {loss.item():.4f}",
                flush=True,
            )

    params = flat(model.parameters()).cpu()
    all_params = gather(params, world_size)
    if rank == 0:
        print(f"检查 2 · 训练结束，各进程的参数逐位相同: {all(torch.equal(all_params[0], p) for p in all_params)}", flush=True)
        reference = flat(single_process_reference(X_train, y_train, world_size).parameters())
        print(
            f"检查 3 · 单进程用拼起来的大 batch 训练，参数和 DDP 一致: {torch.allclose(params, reference, atol=1e-6)}（最大差 {(params - reference).abs().max().item():.1e}）",
            flush=True,
        )
        model.cpu()
        full_train = DataLoader(train_ds, batch_size=2)
        test = DataLoader(ToyDataset(X_test, y_test), batch_size=2)
        print(f"训练集（全部 5 个）准确率 {compute_accuracy(model, full_train)} | 测试集准确率 {compute_accuracy(model, test)}", flush=True)

    dist.destroy_process_group()  # 干净地退出分布式模式


if __name__ == "__main__":  # DataLoader 的 worker（spawn / forkserver）会 import 这个文件，没有这行保护就会在子进程里再训练一遍
    main()
