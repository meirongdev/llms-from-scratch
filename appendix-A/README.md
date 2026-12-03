# Appendix A · PyTorch 入门（Introduction to PyTorch）

## 参考

- [code-part1.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/code-part1.ipynb)（A.1–A.8）
- [code-part2.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/code-part2.ipynb)（A.9 的 GPU 部分）
- [DDP-script.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/DDP-script.py)、[DDP-script-torchrun.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/DDP-script-torchrun.py)（A.9.3 多 GPU）
- [exercise-solutions.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/exercise-solutions.ipynb)
- 书的参考实现：[llms_from_scratch/appendix_a.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/appendix_a.py)
- 本章全部材料（含 bonus）：[appendix-A](https://github.com/rasbt/LLMs-from-scratch/tree/main/appendix-A)
- 现代实现对照：`torch.accelerator`（统一的设备 API）、`torch.compile`、`torch.autocast`（bf16 混合精度）、`torch.utils.benchmark`（计时）、`torchrun`。

## 本章内容

张量、自动求导、`nn.Module`、`Dataset` / `DataLoader`、训练循环、保存和加载、GPU（这台机器是 MPS）。多 GPU 训练（DDP）原本要多张 NVIDIA 卡；在 Mac 上可以用 CPU + `gloo` 起两个进程，看清它是怎么同步梯度的（步骤 7）。

**用最新的稳定版做**：PyTorch **2.15.0**（2026-10-28 发布，写这一章时 PyPI 上的最新版）+ Python 3.15。书的代码写于更早的版本（code-part2 的输出是 2.4，code-part1 是 2.9）。逐段运行过：书里的数字在 2.15 上**全部能复现**，CPU 和 MPS 在书里显示的精度上一样（参数在最后几位上有差别，见步骤 6）。但有些写法已经有了更新的接口，或者在新版本、新 Python、Mac 上会出问题，见下表。

### 新旧写法对照（都在本机的 2.15 上验证过）

| 书里的写法 | PyTorch 2.15 / Python 3.15 下 | 步骤 |
| --- | --- | --- |
| `torch.cuda.is_available()`、`torch.device("cuda" if ... else "cpu")` | 在 Mac 上永远是 `False`，于是永远用 CPU。新接口 `torch.accelerator.current_accelerator()` 统一处理 CUDA、MPS 等，没有加速器时返回 `None`；本仓库封装成 `llm_lab.get_device()` | 1、6 |
| 3 维以上的张量用 `.T` | 发出弃用警告（以后会报错），而且它把所有维度倒过来，不是转置每个矩阵。转置每个矩阵用 `.mT` 或 `transpose(-2, -1)` | 1 |
| `torch.tensor(已有的张量)` | 警告，建议用 `.detach().clone()` | 1 |
| NumPy 浮点数组直接转张量 | 得到 `float64`；MPS 不支持 `float64`（`TypeError`），要先 `.to(torch.float32)` | 1 |
| 推理时 `with torch.no_grad():` | 仍然可用。确定只做推理时，可以用更严格的 `torch.inference_mode()`：在里面创建的张量连版本号也不记录，以后不能再参与需要梯度的计算（误用会直接报错）。两者省下的主要是内存，速度差别很小 | 3 |
| `torch.load(..., weights_only=True)` | 现在默认就是 `True`，不用写：整个模型对象（`torch.save(model)`）、加载时会调用函数的对象都被拒绝（`UnpicklingError: Unsupported global`）。`weights_only=False` 时 pickle 真的会在加载时执行文件里指定的函数。`torch.load` 还能直接读 `.safetensors` 文件（2.13 起） | 5 |
| 先建模型（随机初始化），再 `load_state_dict(torch.load(...))` | 大模型用 meta 设备 + `torch.load(..., map_location="cpu", mmap=True)` + `load_state_dict(..., assign=True)`：不初始化、不复制。忘了 `assign=True` 时显示 `All keys matched successfully`，参数却还在 meta 上（只有警告）。在 MPS 上保存的文件要写 `map_location`，否则 `assign` 后参数留在 MPS | 5 |
| notebook 里 `DataLoader(num_workers=1)`（code-part2） | macOS 用 spawn 启动子进程，子进程找不到 notebook 里定义的 `ToyDataset`，报 `DataLoader worker ... exited unexpectedly`。Python 3.14 起 Linux 的默认方式也从 fork 改成了 forkserver，在本机用 `multiprocessing_context="forkserver"` 试过，报同样的错；只有 fork 能跑（书里的代码当年就是靠它）。`Dataset` 要放进可以 import 的模块 | 4、6 |
| 靠 `torch.manual_seed(123)` 固定数据顺序 | 打乱用的是全局随机数，中间多用一次随机数（比如多建一个层），顺序就变了；每遍历一次 `DataLoader`（不打乱也一样）还会用掉全局随机数，影响后面的模型初始化。要固定顺序就传 `DataLoader(..., generator=torch.Generator().manual_seed(123))` | 4 |
| `pin_memory=True` | MPS 不支持，只给一个警告；它只对 CUDA 有用 | 6、7 |
| （书里没有）混合精度、编译 | `torch.autocast(device_type=..., dtype=torch.bfloat16)` 和 `torch.compile(model)` 在 MPS 上都能用，ch04 的 `GPTModel` 不用改。GPT-2 small 训练一步（batch 8 × 256）：约 900 ms → 320 ~ 350 ms（两者叠加，2.6 ~ 2.9 倍）。bfloat16 不需要 `GradScaler` | 6 |
| `%timeit a @ b`（练习 A.4，在 GPU 上） | GPU 是异步执行的，不同步就只量到「提交任务」的时间。用 `torch.utils.benchmark.Timer`，新版本会自动调用 `torch.accelerator.synchronize()` | 6 |
| DDP：`mp.spawn`、`backend="nccl"`、`torch.cuda.set_device(rank)`、`MASTER_PORT=12345` | 用 `torchrun` 启动（本目录的 `ddp_toy.py`）。Mac 上没有 NCCL，用 CPU + `gloo`；`init_process_group()` 不写 backend 时，在这台机器上包装 DDP 会报 `No backend type associated with device type cpu`。MPS 张量不支持分布式通信算子。有 NVIDIA 卡时用 `torch.accelerator.set_device_index(local_rank)` + `init_process_group(backend="nccl", device_id=...)`（没有验证）。2.12 起 `torchrun` 单机默认用系统分配的空闲端口，但这台机器上要同时写 `--master-addr=127.0.0.1` 和 `--master-port`：只写地址、`--standalone`、c10d rendezvous 都会一直重试解析主机名，卡住 | 7 |
| `torch.optim.SGD(model.parameters(), ...)` | 不变；但 2.15 起传入 `set` 会出 FutureWarning（集合的顺序每次运行可能不同，存档的优化器状态会和参数对不上） | 5 |

## 学什么、先读哪几节

官方 notebook（`code-part1.ipynb`）的小节：A.1 PyTorch 是什么 · A.2 张量 · A.3 计算图 · A.4 自动求导 · A.5 多层神经网络（`nn.Module`）· A.6 数据加载器 · A.7 训练循环 · A.8 保存与加载模型 · A.9 GPU 加速。

后面的章节会在这些地方用到它：

| 小节 | 什么时候会用到 |
| --- | --- |
| A.2 张量 | ch02 步骤 5–6：形状 `(batch, seq, dim)`、切片、`stack`、广播；ch03 的转置和批量矩阵乘法 |
| A.4 自动求导 | ch02 步骤 6.4（embedding 只有出现过的行有梯度）；ch05 训练 |
| A.5 `nn.Module` | ch03 起：自己写注意力层、GPT 模型 |
| A.6 数据加载器 | ch02 步骤 5：`Dataset` / `DataLoader` |
| A.7 训练循环 | ch05 预训练，ch06 / ch07 微调 |
| A.9 GPU 加速 | 本机用 MPS，见根 README 的技术栈 |

**时间紧的话，先读 A.2、A.4、A.6**，其余的用到时再回头查。

补充材料：

- [神经网络与优化直觉](../docs/neural-networks-and-optimization.md)（3Blue1Brown Ch1–Ch4 归档）：线性层的「模式匹配 + 阈值」直觉、反向传播投票与 Mini-batch SGD 的原因。
- PyTorch 官方教程 [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)：和 A.6 互补，讲 `Dataset` 的两个必备方法
- PyTorch 文档 [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)：公式写作 `y = xAᵀ + b`，权重形状 `(out_features, in_features)`；步骤 3 用到
- PyTorch 文档 [`torch.nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)：ch02 步骤 6 用到
- PyTorch 文档 [`torch.accelerator`](https://docs.pytorch.org/docs/stable/accelerator.html)：不分厂家的设备接口

## 进度

实验都在 [appendix-A.ipynb](appendix-A.ipynb) 里，按步骤推进，每步开头写了「这一步你能学到什么」。

- [x] 步骤 1 · PyTorch 是什么；张量：创建、dtype、形状操作（A.1–A.2）
- [x] 步骤 2 · 计算图；自动求导（A.3–A.4）
- [x] 步骤 3 · 多层神经网络：`nn.Module`（A.5）
- [x] 步骤 4 · 数据加载器：`Dataset`、`DataLoader`（A.6）
- [x] 步骤 5 · 训练循环；保存和加载模型（A.7–A.8）
- [x] 步骤 6 · 在 GPU（MPS）上计算和训练；计时；`torch.compile`、`autocast`（A.9.1–A.9.2）
- [x] 步骤 7 · 多进程训练（DDP）；回顾；沉淀（A.9.3）

已沉淀为 `llm_lab.appendix_a`（`NeuralNetwork`、`ToyDataset`、`toy_data`、`compute_accuracy`），对照测试在 `tests/test_appendix_a.py`；DDP 的脚本是本目录的 `ddp_toy.py`（`uv run torchrun --nproc_per_node=2 --master-addr=127.0.0.1 --master-port=29500 appendix-A/ddp_toy.py`）。整本 notebook 从头执行约 1.5 分钟。

## 笔记

**步骤 1 · PyTorch 是什么；张量**

- **设备**：书里的 `torch.cuda.is_available()` 在这台机器上是 `False`；`torch.accelerator.is_available()` 是 `True`，`current_accelerator()` 返回 `mps`，`device_count()` 是 1。后面的章节用的 `llm_lab.get_device()` 就是它；`allow_mps=False` 时返回 CPU，用来和书里的数字逐位对照。
- **维数**：`torch.tensor(1)` 的 `shape` 是 `()`（0 维），`.item()` 取出 Python 数字；1 / 2 / 3 维的形状是 `(3,)`、`(2, 2)`、`(2, 2, 2)`。
- **从 NumPy 创建**：改 NumPy 数组的一个元素，`torch.tensor` 的不变，`torch.from_numpy` 和 `torch.as_tensor` 的跟着变（`np.shares_memory` 为 `True`）。对已有的张量再调用 `torch.tensor(...)` 会出警告，建议 `.detach().clone()`。
- **dtype**：整数 `int64`，Python 浮点 `float32`，`get_default_dtype()` 是 `float32`；NumPy 浮点数组转过来是 `float64`。每个元素的字节数：`int64` / `float64` 8、`float32` 4、`bfloat16` / `float16` 2。`float64` 张量搬到 MPS 报 `TypeError: Cannot convert a MPS Tensor to float64 dtype ...`，先转 `float32` 就行。
- **stride（书里没讲）**：`(2, 3)` 的张量 stride 是 `(3, 1)`；`.T` 不复制数据，只把 stride 换成 `(1, 3)`，于是不连续。`t.T.view(6)` 报错（`view size is not compatible with input tensor's size and stride ...`），`t.T.reshape(6)` 得到 `[1, 4, 2, 5, 3, 6]`，复制了一份（`data_ptr` 不同）；`t.view(3, 2)` 和 `t` 共享内存。
- **`.T` 和 `.mT`**：`(2, 3, 4)` 的张量 `.T` 得到 `(4, 3, 2)`，所有维度倒过来，并发出弃用警告；`.mT` 得到 `(2, 4, 3)`，等于 `transpose(-2, -1)`。`(2, 3, 4) @ (2, 4, 3)` 得到 `(2, 3, 3)`，等于对每个矩阵分别相乘再 `stack`。这正是 `llm_lab.ch03` 计算注意力分数时用 `transpose(-2, -1)` 而不用 `.T` 的原因（ch03 步骤 4 的 4.7）。

**步骤 2 · 计算图；自动求导**

- **书里 A.3 的例子没有记录计算图**：几个张量都没有 `requires_grad`，`loss.grad_fn` 是 `None`。A.4 给 `w1`、`b` 加上之后，从 `loss.grad_fn` 沿 `next_functions` 往回走，实际的图是 `BinaryCrossEntropyBackward0 → SigmoidBackward0 → AddBackward0 →（MulBackward0 → AccumulateGrad(w1)）、AccumulateGrad(b)`；`x1`、`y` 不要梯度，没有节点。图是前向时边算边建的（动态图）。
- **手算**：`z = 2.42`、`a = 0.9183`、`L = 0.0852`；`sigmoid` + 二元交叉熵的导数相乘化简成 `dL/dz = a - y = -0.0817`，`dL/dw1 = -0.0898`、`dL/db = -0.0817`，和书里 `autograd.grad`、`.backward()` 的结果一致。`retain_grad()` 看到的中间梯度 `dL/da = -1.0889`（`= -y/a`）、`dL/dz = -0.0817` 也对上了。
- **`.backward()` 累加**：留着图再反向一次，`w1.grad` 从 `-0.0898` 变成 `-0.1797`；图释放后第三次反向报 `Trying to backward through the graph a second time`。所以训练循环每步要 `zero_grad()`；它默认 `set_to_none=True`，把 `.grad` 设成 `None`。累加是有意的：一个参数在图里用了多次，梯度要加起来；也可以用来做梯度累积。
- **叶子和中间结果**：`w1.is_leaf` 为 `True`，`z.is_leaf` 为 `False`；读 `z.grad` 得到 `None` 并出警告，要在反向之前 `retain_grad()`。
- **三种独立的检查（书里没做）**：有限差分（`float64`，`ε = 1e-6`）`-0.0898262810`，和公式差约 1e-11；`torch.autograd.gradcheck` 通过；`torch.func.grad(loss_fn)` 也是 `-0.0898`。`float64` 是为了让有限差分不被舍入误差淹没，MPS 不支持，所以在 CPU 上算。
- **数值稳定（书里没做）**：标签 `y = 0`、`z` 越来越大时，`sigmoid` + `binary_cross_entropy` 在 `z = 10` 已经不准（`9.999586`，正确值 `10.000045`），`z ≥ 17` 时 `sigmoid(z)` 在 `float32` 里等于 `1.0`，`log` 被截断在 -100，**损失卡在 100、梯度为 0**；`binary_cross_entropy_with_logits` 得到 17 / 20 / 50、梯度 1。所以模型输出 logits，激活和损失合在一起算（ch05 的 `F.cross_entropy` 内部用 `log_softmax`，同一个道理）。
- **不要梯度**：`a.detach()` 和 `a` 共享内存，但 `requires_grad` 为 `False`；`no_grad()` 里算的结果没有 `grad_fn`。

**步骤 3 · 多层神经网络：`nn.Module`**

- **写法**：`__init__` 里把层赋给属性，PyTorch 自动登记参数（`parameters()`、`.to()`、`state_dict()` 都靠它）；`forward` 只写前向；调用用 `model(x)`（会执行钩子），不直接调用 `forward`。
- **参数**：`NeuralNetwork(50, 3)` 共 2213 个 = `(50·30+30) + (30·20+20) + (20·3+3)`；`named_parameters()` 的名字是 `layers.0.weight` 这种「属性名 + `Sequential` 序号 + weight/bias」，也就是 `state_dict()` 的 key。冻结第 1 层（`requires_grad_(False)`）后可训练的剩 683 个（ch06 只训练最后几层就是这样做的）。
- **线性层（linear layer，`nn.Linear`）**：`y = x @ W.T + b`，和手算、`F.linear` 一致。也叫全连接层（fully connected layer）。
  - 各个符号：输入（input）`x` 是 `(…, d_in)`；权重（weight）`W` 是 `(d_out, d_in)`，即 `layer.weight`；偏置（bias）`b` 是 `(d_out,)`，即 `layer.bias`；输出（output）`y` 是 `(…, d_out)`。`@` 是矩阵乘法，`.T` 是转置。
  - 在算什么：每个输出都是 `W` 的一行和 `x` 的点积，再加上偏置，即 `y[j] = Σᵢ x[i]·W[j, i] + b[j]`。参数个数是 `d_in·d_out + d_out`，上面的 2213 个就是这样算的。
- **为什么 `x` 在前、`W` 要转置**：两种约定，算出来的数相同（`(W x)ᵀ = xᵀ Wᵀ`）。
  - 教材把向量当列向量（column vector），写成 `y = W x + b`；PyTorch 一个样本占一行，一批是 `(batch, d_in)`，只能右乘一个 `(d_in, d_out)` 的矩阵。
  - `nn.Linear` 按「一行对应一个输出」存 `W`，所以乘的时候用 `W.T`。
  - `@` 只在最后一维上乘，所以 `(batch, seq_len, d_in)` 也能直接用：每个 token 的向量各自乘同一个 `W`，位置之间互不影响。
  - HF 的 GPT-2 用 `Conv1D`，权重存成 `(d_in, d_out)`，算 `x @ W + b`，所以 `llm_lab.ch05` 映射权重时要转置。
- **为什么叫「线性」，层之间要有激活函数**：不看偏置，线性层就是一个线性映射，两层直接叠起来（`x W₁ᵀ W₂ᵀ`）还是一层。所以层之间要夹非线性的激活函数（activation function）：这一步的 `NeuralNetwork` 用 ReLU，ch04 的前馈网络（`Linear → GELU → Linear`）用 GELU。
- **后面哪里用到**：GPT-2 small 有 73 个线性层。每个 Transformer 块 6 个（ch03 的 `W_query`、`W_key`、`W_value`、`out_proj`，ch04 前馈网络的两层），12 块共 72 个，再加上输出层 `out_head`。附录 E 的 LoRA 就加在这些层上。
- **初始化（书里只说「小随机数」）**：`nn.Linear` 的权重和偏置都是 `U(-k, k)`，`k = 1/√输入数`。三层的 `k` 是 0.1414 / 0.1826 / 0.2236，权重的最大绝对值 0.1414 / 0.1823 / 0.2228 都不超过 `k`，标准差 0.0833 / 0.1040 / 0.1402 接近 `k/√3`（0.0816 / 0.1054 / 0.1291，最后一层只有 60 个数）。按 `1/√n` 缩放是为了让每层输出的大小和输入个数无关。ch04 的 `GPTModel` 没有自定义初始化；HF 的 GPT-2 用标准差 0.02 的正态分布，残差投影层再除以 `√(2·层数)`。
- **打破对称（书里没做）**：2 → 4 → 2 的网络全部参数设成 0.5，训练 100 步后第 1 层的权重变成了 `[0.2569, 0.7863]`，但 4 行完全相同。同一层的神经元算出的值相同、梯度也相同，永远分不开；随机初始化就是为了打破这种对称。
- **种子**：`manual_seed(123)` 后第 1 行前 3 个权重 `-0.0577, 0.0047, -0.0702`，输入 `torch.rand((1, 50))` 的输出 `[-0.1262, 0.1080, -0.1792]`，`softmax` 后 `[0.3113, 0.3934, 0.2952]`，都和书一致；同一个种子再建一次，权重完全相同。输出的 `grad_fn` 是 `AddmmBackward0`（矩阵乘法加偏置合成的一个运算）。
- **`no_grad` 和 `inference_mode`**：结果相同；`inference_mode` 的输出是推理张量（`is_inference()` 为 `True`），拿去和需要梯度的张量相乘再反向，报 `Inference tensors cannot be saved for backward`，`no_grad` 的输出可以。8 层 1024 → 1024 的网络、batch 256，在 MPS 上输出还在时：记录计算图多占 8.0 MiB（每层留一份 1 MiB 的激活值给反向传播），`no_grad` 和 `inference_mode` 都只有输出本身的 1.0 MiB。速度（batch 64）：CPU 上三者都约 1.36 ms；MPS 上记录计算图 653 µs，`no_grad` 598 µs，`inference_mode` 591 µs。

**步骤 4 · 数据加载器：`Dataset`、`DataLoader`**

- **`Dataset`**：`__getitem__` + `__len__`，只管「第 `i` 个样本是什么」；`TensorDataset(X_train, y_train)` 和书里的 `ToyDataset` 逐个样本相同。分批、打乱交给 `DataLoader`：sampler 给出索引顺序 → 按 `batch_size` 分组 → 逐个 `dataset[i]` → `collate_fn` 拼成 batch。
- **复现书里的 batch**：`manual_seed(123)` 后，`shuffle=True` 的三个 batch 标签 `[1, 0]`、`[0, 0]`、`[1]`，接着 `drop_last=True` 的 `[0, 0]`、`[1, 0]`，特征也逐个一致（`float32` 的 2.3 转成 Python 数是 2.299999952…，要保留 4 位小数再比较）。
- **collate**：`default_collate` 就是对每个字段 `torch.stack`，要求形状相同；ch07 长短不一，所以自己写 collate。
- **打乱用的随机数（书里没讲，读了 2.15 的源码）**：`shuffle=True` 时 `RandomSampler` 每遍历一次从全局生成器取一个种子；另外不论打不打乱，`DataLoader` 每遍历一次还取一个 worker 的基础种子（`num_workers=0` 也取）。传了 `generator` 就都从它取。实验：设种子后多建一个 `nn.Linear(2, 30)`，顺序从 `[1, 0]`、`[0, 0]`、`[1]` 变成 `[0, 0]`、`[1, 1]`、`[0]`；设种子后直接 `torch.rand(1)` 是 0.2961，先遍历一次（打乱）是 0.0740，先遍历一次（不打乱）是 0.2517；用 `generator` 时顺序不受全局种子影响，遍历后全局的 `torch.rand(1)` 仍是 0.2961，连续 3 个 epoch 顺序不同，重建 loader 后整个序列重复。所以书里 A.7 建模型前要再设一次种子。
- **`num_workers` 在 notebook 里**：三种启动方式都试了。`spawn`（macOS 默认）和 `forkserver`（Python 3.14 起 Linux 默认）都报 `DataLoader worker ... exited unexpectedly`，子进程里是 `AttributeError: module '__main__' has no attribute 'ToyDataset'`；只有 `fork` 能跑（复制了主进程的内存）。不要为此改用 `fork`：macOS 的系统库会开后台线程，`fork` 不安全。解决办法是把 `Dataset` 放进可以 import 的模块；`TensorDataset` 用 `spawn` 就没问题。子进程的 traceback 会写到 stderr（含本机路径），notebook 里用 `os.dup2` 临时把 fd 2 换成临时文件截下来，只打印最后一行。
- **值不值得**：每个 epoch 用时，`num_workers=0` 不到 1 ms；`num_workers=2` 每个 epoch 都要重新启动 worker，约 0.56 ~ 0.62 秒；`persistent_workers=True` 第一个 epoch 约 0.42 ~ 0.45 秒，之后约 0.6 ms。本仓库的数据都是内存里的张量，`num_workers=0` 是对的。脚本里用 worker 时，主程序要放在 `if __name__ == "__main__":` 下。

**步骤 5 · 训练循环；保存和加载模型**

- **训练循环**：种子 123、`NeuralNetwork(2, 2)`、SGD `lr=0.5`、3 个 epoch × 2 个 batch，每步损失 0.75 / 0.65 / 0.44 / 0.13 / 0.03 / 0.00，训练后的输出 `[[2.8569, -4.1618], …, [-1.7176, 1.7342]]`、概率、预测都和书一致；训练集、测试集准确率 1.0。书里的日志写 `Train/Val Loss`，其实只有训练损失。注意书里对 `drop_last=True` 的 `train_loader` 算准确率，只算了 5 个样本里的 4 个。
- **一步 SGD**：`optimizer.step()` 和「参数 - 0.5 × 梯度」逐位相同。2.15 起给优化器传 `set` 出 `FutureWarning`（优化器按顺序存状态，`set` 的顺序每次运行可能不同）。`train()` / `eval()` 只是设 `model.training`：带 `Dropout(0.5)` 的网络在 train 模式下同一个输入两次输出不同，eval 模式相同。
- **保存**：`state_dict` 是「参数名 → 张量」，没有代码和结构，加载前要建好同样结构的模型；存到 `models/appendix-A/`。`torch.load` 不写 `weights_only` 也能读 `state_dict`；`torch.save(model)` 存整个对象，默认加载时报 `Unsupported global: GLOBAL __main__.NeuralNetwork`。演示：存一个 `__reduce__` 返回 `(print, (...))` 的对象，默认加载报 `Unsupported global: GLOBAL print`，`weights_only=False` 时那行 `print` 在加载过程中真的执行了。可信的自定义类用 `torch.serialization.add_safe_globals` 单独放行。
- **safetensors**：JSON 头 + 原始字节，没有代码。`NeuralNetwork(2, 2)` 的 `.pth` 5885 字节、`.safetensors` 3456 字节（参数 3008 字节）；`load_file` 和 `torch.load` 读回来都一致。两个名字共享同一块内存时 `save_file` 报错（GPT-2 的 weight tying，HF 文件里只存 `wte`）。
- **meta + `assign` + `mmap`**：meta 上建的模型只有形状；`load_state_dict(state)` 不加 `assign` 时返回 `All keys matched successfully`，但参数还在 meta 上，6 条警告 `copying from a non-meta parameter ... is a no-op`；加 `assign=True` 后参数就是字典里的张量（同一块内存），仍是需要梯度的 `Parameter`。ch07 的 GPT-2 medium 微调模型（406.3 M 参数，本仓库的 `GPTModel` 输出层不共享权重）：文件里的张量记着 `mps:0`；普通方式加载 1.75 ~ 2.00 秒 + 第一次前向约 0.09 秒，meta + `mmap` + `assign`（`map_location="cpu"`）加载 0.04 秒 + 第一次前向约 0.11 秒（`mmap` 是用到才读，文件已在系统缓存里），logits 完全相同。不写 `map_location` 时，`assign` 后参数留在 MPS 上，CPU 输入报 `Passed CPU tensor to MPS op`。

**步骤 6 · 在 GPU（MPS）上计算和训练；计时；`torch.compile`、`autocast`**

- **设备**：`get_device()`（`torch.accelerator`）返回 `mps`；CPU 和 MPS 的张量相加报 `Expected all tensors to be on the same device ...`；0 维的 CPU 张量例外（`torch.tensor(2.0) * mps张量` 可以）。
- **在 MPS 上训练（code-part2）**：三处 `.to(device)`；`num_workers=1` 换成 `TensorDataset`；每步损失和书一致，准确率 1.0。CPU 上同样训练，损失也一致，但参数**不是逐位相同**，最大差 6.0e-08（不同的计算程序，舍入不同）。`pin_memory=True` 在 MPS 上只给警告（统一内存，没有锁页内存这一步）。书里的小网络训练 6 步：CPU 1.6 ms，MPS 7.1 ~ 8.2 ms，GPU 反而慢。
- **练习 A.4**：`100×200 @ 200×300`，CPU 10.5 µs；MPS 不同步 12.1 ~ 12.3 µs/次（只是提交），最后同步 30.0 ~ 30.1 µs/次，`benchmark.Timer`（自动同步）19.1 ~ 19.3 µs。书里 CUDA 13.8 µs、CPU 63.8 µs，用的 `%timeit` 没有同步。
- **矩阵大小**（`n × n @ n × n`，TFLOPS）：MPS 每次调用至少约 15 µs；`n ≤ 128` CPU 快，`n = 256` 持平，`n ≥ 1024` 时 CPU float32 约 2.0、MPS float32 约 3.6、MPS bfloat16 约 14 ~ 15.6。CPU 上 bfloat16 的 512 × 512 一次 72 ~ 91 ms，float32 约 0.17 ms。
- **`autocast`（GPT-2 small，预训练权重，the-verdict 的 8 × 256 个 token）**：前向 float32 257 ~ 269 ms，bfloat16 152 ~ 158 ms（约 1.7 倍）；输出 dtype `bfloat16`，参数仍是 `float32`。logits 最大差 19.0（范围约 -340 ~ 183），平均差 0.381；预测的下一个 token 85.21% 相同；变了的位置在 float32 下第一名和第二名的差距中位数 0.16，全部位置是 0.67（变的都是本来就拿不准的地方）；损失 3.8840 → 3.8933。
- **`torch.compile`**：GPT-2 small 前向 174 ~ 181 ms（约 1.5 倍），logits 最大差 1.4e-03，预测的 token 全部相同。第一次调用含编译：写这一步前在单独的进程里是 4.5 秒，notebook 里用上 Inductor 的磁盘缓存后 1.5 ~ 1.6 秒。
- **训练一步（前向 + 反向 + AdamW）**：eager float32 885 ~ 915 ms；eager bfloat16 560 ~ 609 ms（1.5 ~ 1.6 倍）；编译 float32 658 ~ 717 ms（1.3 ~ 1.4 倍）；编译 + bfloat16 318 ~ 349 ms（2.6 ~ 2.9 倍，比两者单独的倍数相乘还多，原因没有细查）。编译过的第一步：第一次运行 6.3 / 7.0 秒，有缓存后约 1 秒。

**步骤 7 · 多进程训练（DDP）；回顾；沉淀**

- **`DistributedSampler`**（`num_replicas=2`、`rank` 直接传入，在 notebook 里不用起进程）：5 个样本补成 6 个，每个进程 3 个，每个 epoch 有一个索引出现两次；epoch 1 rank 0 `[2, 1, 4]`、rank 1 `[0, 3, 2]`。打乱只由 `seed` + `epoch` 决定，各进程不用通信就分得一致（rank 0 取排列的第 0、2、4 个，rank 1 取第 1、3、5 个）。不调用 `set_epoch` 时，3 个 epoch 都是 `[2, 1, 4]`。
- **`ddp_toy.py`**（`torchrun`，2 个进程，CPU + `gloo`）：每个进程每个 epoch 一个 batch（3 个样本、`batch_size=2`、`drop_last=True`），拿到的样本和上面算的一致。三项检查都通过：第一步两个进程只用自己的数据算出的梯度不同，DDP 反向传播后的梯度是它们的平均；训练结束各进程参数逐位相同；单进程每一步用拼起来的 4 个样本训练，参数和 DDP 的最大差 4.5e-08。全部 5 个训练样本和测试集的准确率都是 1.0。两次运行输出完全相同。
- **和书里的脚本比**：`torchrun` 代替 `mp.spawn` 和写死的 `MASTER_PORT`；backend 按有没有 CUDA 选 `nccl` / `gloo`；`torch.accelerator.set_device_index(local_rank)` + `device_id` 代替 `torch.cuda.set_device(rank)`（CUDA 分支没有验证）；CPU 上 `DDP` 不传 `device_ids`；不写 `pin_memory`。
- **沉淀**：`llm_lab.appendix_a`。`compute_accuracy` 合并了 code-part1 和 code-part2 的两个版本（`device=None` 时不搬数据），整个循环在 `no_grad` 里，空的 `DataLoader` 返回 `nan`。放进模块后，`ToyDataset` 在 `spawn`、`forkserver` 的 worker 里都能用了。15 个对照测试（`nn.Sequential`、`TensorDataset`、scikit-learn 的 `accuracy_score`、书里的数字、两种 worker 启动方式），约 3 秒。变异检验 12 种全部抓到；一开始漏了「评估时不关梯度」（前向不反向时 `.grad` 一直是 `None`，看不出来），改成挂前向钩子记录 `torch.is_grad_enabled()` 后抓到。

## 实验记录

| 日期 | 实验 | 结论 |
| --- | --- | --- |
| 2026-12-02 | 准备：书的附录 A 代码在 PyTorch 2.15.0、Python 3.15.2 上逐段运行，CPU 和 MPS 各一次 | 全部与书一致：A.3 损失 0.0852，梯度 -0.0898 / -0.0817；A.5 参数 2213 个，种子 123 下的输出 `[-0.1262, 0.1080, -0.1792]`；A.6 第一个 epoch 的 batch 标签 `[1, 0]`、`[0, 0]`；A.7 每步的损失 0.75 / 0.65 / 0.44 / 0.13 / 0.03 / 0.00，训练后的输出（书里显示的 4 位小数）相同；CPU 和 MPS 在这个精度上相同（参数最大差 6e-08，见步骤 6） |
| 2026-12-02 | 准备：code-part2 的 `DataLoader(num_workers=1)` 放在 notebook 里运行（`ToyDataset` 定义在 notebook 里） | macOS 默认用 spawn 启动子进程，子进程报 `module '__main__' has no attribute 'ToyDataset'`，`DataLoader` 报 `worker ... exited unexpectedly`；Python 3.15 的 `multiprocessing` 源码注明 3.14 起 Linux 也默认不再用 fork |
| 2026-12-02 | 准备：DDP 两个进程（`torchrun --nproc_per_node=2`） | 不加 `--master-addr=127.0.0.1` 时一直重试解析主机名，卡住；`init_process_group()` 不写 backend 时 `get_backend()` 是 `undefined`，包装 DDP 报 `No backend type associated with device type cpu`；`backend="gloo"` + CPU 成功，反向传播后两个进程的梯度完全相同；`gloo` + MPS 张量在 `all_gather` 报 `NotImplementedError`；本机没有 NCCL |
| 2026-12-02 | 准备：查 2.10–2.15 的发布说明（不兼容的改动、弃用）里和入门内容有关的条目 | 2.12：`torchrun` 单机默认用系统分配的空闲端口；所有 MPS 张量放在统一内存里。2.13：`torch.load` 能读 safetensors。2.15：给优化器传 `set` 出 FutureWarning。其余多是分布式、编译器、ONNX、CUDA 线性代数的改动，与本附录无关 |
| 2026-12-02 | 步骤 1：设备、创建张量、dtype、形状操作 | 见笔记；书里 A.2 的输出全部一致 |
| 2026-12-02 | 步骤 2：同一个 `dL/dw1` 用 7 种方式求 | 手算、`autograd.grad`、`.backward()`、`retain_grad()` 的链式法则、有限差分、`gradcheck`、`torch.func.grad` 全部是 `-0.0898`（有限差分和公式差约 1e-11） |
| 2026-12-02 | 步骤 2：标签 0，`z` = 2.42 / 10 / 17 / 20 / 50，比较 `sigmoid` + `binary_cross_entropy` 和 `binary_cross_entropy_with_logits` | 前者 2.505188 / 9.999586 / 100 / 100 / 100，`z ≥ 17` 梯度为 0；后者 2.505188 / 10.000046 / 17 / 20 / 50，梯度约 1；正确值 2.505188 / 10.000045 / 17 / 20 / 50 |
| 2026-12-02 | 步骤 3：`nn.Linear` 默认初始化，三层各自的最大绝对值、标准差 | 都在 `U(-1/√输入数, 1/√输入数)` 内，标准差接近 `k/√3`（见笔记） |
| 2026-12-02 | 步骤 3：2 → 4 → 2 的网络全部参数设成 0.5，SGD（`lr=0.1`）训练 100 步 | 第 1 层 4 行权重完全相同（`[0.2569, 0.7863]`），对称没有被打破 |
| 2026-12-02 | 步骤 3：8 层 1024 → 1024 的网络，记录计算图 / `no_grad` / `inference_mode` | MPS 上输出还在时多占 8.0 / 1.0 / 1.0 MiB（batch 256）；前向的中位数（batch 64）CPU 1371 / 1361 / 1362 µs，MPS 653 / 598 / 591 µs |
| 2026-12-02 | 步骤 4：书里 A.6 的两次遍历（`shuffle=True`，再 `drop_last=True`） | 和书里逐个 batch 一致 |
| 2026-12-02 | 步骤 4：打乱和全局随机数（多建一个层 / 先遍历再 `torch.rand` / 传 `generator`） | 多建一个层后顺序变了；`torch.rand(1)` 直接取 0.2961，先遍历（打乱）0.0740，先遍历（不打乱）0.2517，用 `generator` 遍历后仍是 0.2961；`generator` 下顺序不受全局种子影响 |
| 2026-12-02 | 步骤 4：notebook 里定义的 `ToyDataset` + `num_workers=1`，`multiprocessing_context` 分别为 `spawn` / `forkserver` / `fork` | `spawn` 和 `forkserver` 都报 `module '__main__' has no attribute 'ToyDataset'`；`fork` 成功；`TensorDataset` + `spawn` 成功 |
| 2026-12-02 | 步骤 4：每个 epoch 的用时，`num_workers` 0 / 2 / 2 + `persistent_workers` | 0：不到 1 ms；2：每个 epoch 约 0.56 ~ 0.62 秒（重启 worker）；2 + persistent：第一个 epoch 约 0.42 ~ 0.45 秒，之后约 0.6 ms |
| 2026-12-02 | 步骤 5：书里 A.7 的训练和评估 | 每步损失、训练后的输出、概率、预测、准确率都和书一致 |
| 2026-12-02 | 步骤 5：`weights_only` 默认值（整个模型对象 / 加载时调用 `print` 的对象） | 默认都拒绝（`Unsupported global`）；`weights_only=False` 时 `print` 在加载时执行了 |
| 2026-12-02 | 步骤 5：ch07 的 GPT-2 medium 微调模型，普通方式 vs meta + `mmap` + `assign`（notebook 里） | 加载 1.75 ~ 2.00 秒 vs 0.04 秒，第一次前向约 0.09 vs 0.11 秒，logits 完全相同 |
| 2026-12-02 | 步骤 5：同上，每种方式在单独的进程里各跑两次，看进程内存（RSS）增量 | 普通方式加载 1.00 ~ 1.45 秒，RSS 多 2.22 ~ 2.27 GiB；meta 方式 0.35 ~ 0.47 秒，RSS 多 1.41 ~ 1.42 GiB（比 notebook 里的 0.04 秒慢，可能是新进程里第一次建模型的开销，没有细查）；不写 `map_location` 时 meta 方式的前向报 `Passed CPU tensor to MPS op` |
| 2026-12-02 | 步骤 6：code-part2 在 MPS 上训练（`TensorDataset`、`num_workers=1`），再在 CPU 上训练比较 | 两边每步损失都和书一致；参数最大差 6.0e-08，不是逐位相同 |
| 2026-12-02 | 步骤 6：练习 A.4 的三种计时；`n` = 64 ~ 4096 的矩阵乘法，CPU float32 / MPS float32 / MPS bfloat16 | 见笔记；MPS 的调用开销约 15 µs，`n = 256` 和 CPU 持平；大矩阵约 2.0 / 3.6 / 15 TFLOPS；CPU 上 bfloat16 极慢 |
| 2026-12-02 | 步骤 6：GPT-2 small 前向，float32 / `autocast` bfloat16 / `torch.compile` | 257 ~ 269 / 152 ~ 158 / 174 ~ 181 ms；bfloat16 的预测 85.21% 相同，损失 3.8840 → 3.8933；编译后预测全部相同 |
| 2026-12-02 | 步骤 6：GPT-2 small 训练一步，是否编译 × 是否 bfloat16 | 885 ~ 915 / 560 ~ 609 / 658 ~ 717 / 318 ~ 349 ms（eager fp32 / eager bf16 / 编译 fp32 / 编译 bf16） |
| 2026-12-02 | 步骤 7：`torchrun` 的几种启动参数（`ddp_toy.py`，2 个进程） | 只写 `--master-addr=127.0.0.1`（端口由系统分配）、`--standalone`、`--rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:29501` 都卡在解析主机名；`--master-addr=127.0.0.1 --master-port=29500` 成功 |
| 2026-12-02 | 步骤 7：`ddp_toy.py` 的三项检查 | 本地梯度不同、同步后是平均；参数逐位相同；和单进程大 batch 最大差 4.5e-08；运行两次输出相同 |
| 2026-12-02 | 步骤 7：沉淀 `llm_lab.appendix_a` + `tests/test_appendix_a.py`；变异检验 | 15 个测试通过；12 种变异全部抓到（「不关梯度」要用前向钩子才抓到） |

## 疑问
