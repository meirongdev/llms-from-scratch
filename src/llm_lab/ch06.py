"""ch06：微调做文本分类（垃圾短信）。

从 ch06/ch06.ipynb 沉淀下来的最终实现（笔记和实验记录见 ch06/README.md）：

- download_sms_spam：下载、解压 SMS Spam Collection，主地址失败时用书里的备用地址，已有就跳过（步骤 1）
- create_balanced_dataset / random_split / prepare_sms_spam：欠采样到两类一样多，打乱后按 70% / 10% / 20%
  划分，存成 train / validation / test 三个 CSV（步骤 1）
- SpamDataset：编码、截断、用 <|endoftext|> 在右边填充到同一长度，记下填充前的长度（步骤 2）
- prepare_for_classification：冻结全部 → 换分类头 → 解冻要训练的部分（步骤 3）
- select_logits：从 (b, n, 类别数) 里取出分类用的那个位置（步骤 3、5）
- calc_accuracy_loader / calc_loss_batch / calc_loss_loader：分类的准确率和损失（步骤 4）
- evaluate_model / train_classifier_simple：训练循环（步骤 5）
- plot_values：画损失或准确率曲线（步骤 5）
- classify_review：用微调好的模型给一条短信分类（步骤 6）

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch06.py

对照测试在 tests/test_ch06.py：readout="last_real" 和 HF 的 GPT2ForSequenceClassification 对照（随机初始化的小模型）；
有数据和 GPT-2 权重时，再和书里公布的数字对照（平衡后的行号、划分大小、最长 120 个 token、随机头的输出）。

和书里的写法比，有意的不同：
- readout 参数：书里固定取最后一个位置（readout="last"，这里的默认值）；readout="last_real" 取每一行最右边的非填充 token，
  和 HF 的 GPT2ForSequenceClassification 一样。本章步骤 5 的实验里，它在 3 个种子上的测试准确率平均 97.1%，
  书里的取法是 95.7%。两种取法训练出来的模型不能混用：用哪种训练，就用哪种评估和推理。
- download_sms_spam 用标准库的 urllib，依次尝试两个地址；书里用 requests，只有一个地址。
- SpamDataset 在初始化时一次取出标签（书里每次 __getitem__ 都做 df.iloc），另外记下 lengths 和 n_truncated。
- calc_accuracy_loader 遇到空的 DataLoader 返回 nan（和 calc_loss_loader 一样），书里会除以 0。
- classify_review：书里 max_length=None（默认值）时 min(None, …) 会抛 TypeError。这里 readout="last" 必须给 max_length，
  而且要和训练时的填充长度一致：最后一个位置的输出会随填充数量变化（步骤 2、6 的实验）；readout="last_real" 时不需要填充。
- plot_values 返回 fig，不调用 plt.show()、不存 PDF；matplotlib 只在调用时才导入。
"""

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from llm_lab.utils import DATA_DIR

__all__ = [
    "PAD_TOKEN_ID",
    "SMS_SPAM_URLS",
    "SpamDataset",
    "calc_accuracy_loader",
    "calc_loss_batch",
    "calc_loss_loader",
    "classify_review",
    "create_balanced_dataset",
    "download_sms_spam",
    "evaluate_model",
    "plot_values",
    "prepare_for_classification",
    "prepare_sms_spam",
    "random_split",
    "select_logits",
    "train_classifier_simple",
]

PAD_TOKEN_ID = 50256  # GPT-2 的 <|endoftext|>，本章用它做填充 token

SMS_SPAM_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip",  # 书里的备用地址
)

_READOUTS = ("last", "last_real")
_TRAINABLE = ("head", "last_block", "all")


# ------------------------------------------------------------------ 数据：下载、平衡、划分


def download_sms_spam(data_dir=None, urls=SMS_SPAM_URLS, timeout=60):
    """下载并解压 SMS Spam Collection，返回 SMSSpamCollection.tsv 的路径；文件已经存在就直接返回，不联网。

    依次尝试 urls 里的地址，网络错误（OSError 的子类：URLError、超时……）就换下一个，全部失败抛 RuntimeError。
    压缩包里的数据文件没有扩展名，解压后改名为 .tsv。
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR / "sms_spam_collection"
    data_file_path = data_dir / "SMSSpamCollection.tsv"
    if data_file_path.exists():
        return data_file_path

    errors = []
    for url in urls:
        try:
            with urlopen(url, timeout=timeout) as response:
                payload = response.read()
            break
        except OSError as e:
            errors.append(f"{url}: {e}")
    else:
        raise RuntimeError("SMS Spam Collection 下载失败：\n" + "\n".join(errors))

    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract("SMSSpamCollection", data_dir)
    (data_dir / "SMSSpamCollection").rename(data_file_path)
    return data_file_path


def create_balanced_dataset(df, random_state=123):
    """欠采样：从 ham 里随机抽和 spam 一样多的行，和全部 spam 合在一起（ham 在前）。不改标签，不打乱，保留原来的行号。"""
    spam = df[df["Label"] == "spam"]
    ham_subset = df[df["Label"] == "ham"].sample(len(spam), random_state=random_state)
    return pd.concat([ham_subset, spam])


def random_split(df, train_frac, validation_frac, random_state=123):
    """先打乱（重新编号），再按比例切成训练、验证、测试三份；比例乘出来的条数向下取整，剩下的都归测试集。"""
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    return df[:train_end], df[train_end:validation_end], df[validation_end:]


def prepare_sms_spam(data_dir=None, train_frac=0.7, validation_frac=0.1):
    """下载（需要时）→ 平衡 → 标签变成 ham = 0、spam = 1 → 划分 → 存成 train / validation / test.csv。

    返回 {"train": 路径, "validation": 路径, "test": 路径}。CSV 已经存在也会重新生成（结果是确定的）。
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR / "sms_spam_collection"
    data_file_path = download_sms_spam(data_dir)
    df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
    balanced = create_balanced_dataset(df)
    balanced["Label"] = balanced["Label"].map({"ham": 0, "spam": 1})
    splits = random_split(balanced, train_frac, validation_frac)
    paths = {}
    for name, part in zip(("train", "validation", "test"), splits, strict=True):
        paths[name] = data_dir / f"{name}.csv"
        part.to_csv(paths[name], index=False)
    return paths


class SpamDataset(Dataset):
    """一行一条短信：编码 → 截断到 max_length → 右边补 pad_token_id 到 max_length。

    max_length=None 时取这个文件里最长的那条（不会截断）；验证、测试集要传训练集的 max_length，三者的形状才一致。
    __getitem__ 返回 (token ID, 标签)，都是 long。lengths 是填充前（截断后）的长度，n_truncated 是被截断的条数。
    文本里如果有 <|endoftext|> 的字符串，tiktoken 默认会抛 ValueError，所以不会和填充混淆。
    """

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=PAD_TOKEN_ID):
        df = pd.read_csv(csv_file)
        self.labels = df["Label"].tolist()
        encoded = [tokenizer.encode(text) for text in df["Text"]]

        self.max_length = max_length if max_length is not None else max(len(e) for e in encoded)
        self.n_truncated = sum(len(e) > self.max_length for e in encoded)
        encoded = [e[: self.max_length] for e in encoded]
        self.lengths = [len(e) for e in encoded]
        self.encoded_texts = [e + [pad_token_id] * (self.max_length - len(e)) for e in encoded]

    def __getitem__(self, index):
        return (
            torch.tensor(self.encoded_texts[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long),
        )

    def __len__(self):
        return len(self.labels)


# ------------------------------------------------------------------ 模型：换头、冻结、取哪个位置


def prepare_for_classification(model, num_classes=2, trainable="last_block"):
    """把语言模型改成分类器（原地修改，并返回 model）：

    1. 冻结全部参数；
    2. 把 out_head 换成新的 Linear(emb_dim, num_classes)（新层默认可训练；它的初始化用全局随机数，要复现就先 manual_seed）；
    3. 按 trainable 解冻："head" 只训练新头；"last_block"（书里的做法）再加最后一个 Transformer 块和 final_norm；"all" 全部。
    """
    if trainable not in _TRAINABLE:
        raise ValueError(f"trainable 只能是 {_TRAINABLE}，收到 {trainable!r}")
    for param in model.parameters():
        param.requires_grad = trainable == "all"
    model.out_head = nn.Linear(model.out_head.in_features, num_classes)
    if trainable == "last_block":
        for param in [*model.trf_blocks[-1].parameters(), *model.final_norm.parameters()]:
            param.requires_grad = True
    return model


def select_logits(logits, input_ids, readout="last", pad_token_id=PAD_TOKEN_ID):
    """从 logits (b, n, 类别数) 里取出分类用的那个位置，返回 (b, 类别数)。

    readout="last"：最后一个位置（书里的做法），对多数短信那里是填充 token，它的输出会随填充数量变化；
    readout="last_real"：每一行最右边的非填充 token（和 HF 的 GPT2ForSequenceClassification 一样，左填充也适用），
    它的输出和填充数量无关；整行都是填充时取位置 0。
    """
    if readout == "last":
        return logits[:, -1, :]
    if readout == "last_real":
        non_pad = (input_ids != pad_token_id).long()
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        last_real = (positions * non_pad).argmax(dim=-1)  # 最右边的非填充位置；全是填充时，全 0 里取第一个 = 0
        return logits[torch.arange(len(logits), device=logits.device), last_real.to(logits.device)]
    raise ValueError(f"readout 只能是 {_READOUTS}，收到 {readout!r}")


# ------------------------------------------------------------------ 损失和准确率


def calc_loss_batch(input_batch, target_batch, model, device, *, readout="last", pad_token_id=PAD_TOKEN_ID):
    """一个 batch 的分类交叉熵：只看 select_logits 选出的那个位置，标签是 (b,) 的 long。"""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = select_logits(model(input_batch), input_batch, readout, pad_token_id)
    return nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None, *, readout="last", pad_token_id=PAD_TOKEN_ID):
    """前 num_batches 个 batch（默认全部）损失的平均：对每个 batch 的平均损失再取平均，最后一个小 batch 的权重偏大。

    不会自动切换 eval() / no_grad()，评估时由调用者负责（evaluate_model 会做）。空的 DataLoader 返回 nan。
    """
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device, readout=readout, pad_token_id=pad_token_id).item()
    return total_loss / num_batches


def calc_accuracy_loader(data_loader, model, device, num_batches=None, *, readout="last", pad_token_id=PAD_TOKEN_ID):
    """前 num_batches 个 batch（默认全部）里，argmax 等于标签的比例（按条数算）。

    和书里一样，会把模型切到 eval()，算完不切回去。空的 DataLoader 返回 nan。
    """
    model.eval()
    correct_predictions, num_examples = 0, 0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if num_batches is not None and i >= num_batches:
            break
        input_batch, target_batch = input_batch.to(device), target_batch.to(device)
        with torch.no_grad():
            logits = select_logits(model(input_batch), input_batch, readout, pad_token_id)
        predicted_labels = torch.argmax(logits, dim=-1)
        num_examples += predicted_labels.shape[0]
        correct_predictions += (predicted_labels == target_batch).sum().item()
    return correct_predictions / num_examples if num_examples else float("nan")


# ------------------------------------------------------------------ 训练


def evaluate_model(model, train_loader, val_loader, device, eval_iter, *, readout="last", pad_token_id=PAD_TOKEN_ID):
    """eval() + no_grad() 下，用前 eval_iter 个 batch 估计训练、验证损失，然后切回 train()。"""
    model.eval()
    with torch.no_grad():
        kwargs = {"num_batches": eval_iter, "readout": readout, "pad_token_id": pad_token_id}
        train_loss = calc_loss_loader(train_loader, model, device, **kwargs)
        val_loss = calc_loss_loader(val_loader, model, device, **kwargs)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, *, readout="last", pad_token_id=PAD_TOKEN_ID
):
    """和 ch05 的 train_model_simple 一样的循环，两处不同：数样本（examples_seen），不数 token；每个 epoch 结束
    用 eval_iter 个 batch 估计训练、验证准确率，而不是生成示例文本。

    第 0、eval_freq、2·eval_freq……步之后评估损失。返回 (train_losses, val_losses, train_accs, val_accs, examples_seen)。
    """
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1
    kwargs = {"readout": readout, "pad_token_id": pad_token_id}

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device, **kwargs)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter, **kwargs)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter, **kwargs)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter, **kwargs)
        print(f"Training accuracy: {train_accuracy * 100:.2f}% | Validation accuracy: {val_accuracy * 100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    """训练、验证两条曲线：下横轴是 epoch，上横轴是见过的样本数。返回 fig，不调用 plt.show()。

    横轴的位置由调用者给：评估发生在第 0、eval_freq、……步之后，准确率在每个 epoch 结束时，
    用 torch.linspace(0, num_epochs, n) 会把它们画偏（ch06 步骤 5）。
    """
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_values, marker=".", label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, marker=".", linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    ax2 = ax1.twiny()  # 第二条横轴：见过的样本数
    ax2.plot(examples_seen, train_values, alpha=0)  # 看不见的线，只为了让两条横轴的刻度对齐
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 推理


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=PAD_TOKEN_ID, *, readout="last"):
    """给一条短信分类，返回 "spam" 或 "not spam"。预处理必须和训练时一样：编码 → 截断 → 填充 → 取同一个位置。

    readout="last" 时 max_length 必须给，而且要等于训练时的填充长度（书里是训练集最长的 120），
    否则最后一个位置的输出会变；readout="last_real" 时 max_length 可以不给，不填充，只截断到模型的上下文长度。
    """
    if readout not in _READOUTS:
        raise ValueError(f"readout 只能是 {_READOUTS}，收到 {readout!r}")
    context_length = model.pos_emb.weight.shape[0]  # 模型支持的最大长度（书里一开始误写成 shape[1]）
    if max_length is None:
        if readout == "last":
            raise ValueError("readout='last' 时必须给 max_length，而且要等于训练时的填充长度")
        max_length = context_length
        pad = False
    else:
        pad = True
    if max_length > context_length:
        raise ValueError(f"max_length ({max_length}) 超过了模型的上下文长度 ({context_length})")

    input_ids = tokenizer.encode(text)[:max_length]
    if pad:
        input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)  # 加 batch 维

    model.eval()
    with torch.no_grad():
        logits = select_logits(model(input_tensor), input_tensor, readout, pad_token_id)
    return "spam" if torch.argmax(logits, dim=-1).item() == 1 else "not spam"
