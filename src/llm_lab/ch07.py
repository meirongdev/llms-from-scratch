"""ch07：微调以遵循指令（指令微调）。

从 ch07/ch07.ipynb 沉淀下来的最终实现（笔记和实验记录见 ch07/README.md）：

- download_and_load_file：下载书里的 1100 条指令数据，已有就跳过（步骤 1）
- split_data：不打乱，按顺序切成训练 85%、测试 10%、验证 5%（步骤 1）
- format_input：Alpaca 风格的提示词，不含 ### Response:（步骤 1）
- InstructionDataset：预先编码「提示词 + ### Response: + 回复」，另外记下提示词的 token 数（步骤 2）
- custom_collate_fn：按批填充、错一位，多余的填充目标换成 -100（书里的最终版，步骤 2）
- WithPromptLength / collate_mask_prompt：练习 7.2，只对回复和结束符算损失（步骤 2、4）
- generate_response：给一条数据生成回复，返回 (回复, 有没有在 max_new_tokens 以内停下)（步骤 4、5）
- list_models / query_model / score_prompt / generate_model_scores：请本地的大模型当评委打分（步骤 6）

书里对应的代码：
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch07.py

对照测试在 tests/test_ch07.py：targets + cross_entropy(ignore_index=-100) 和 HF GPT2LMHeadModel 自己错位、
忽略 -100 算出的损失对照（随机初始化的小模型）；有数据、GPT-2 medium 权重、评委服务时，再和书里公布的数字对照。

和书里的写法比，有意的不同：
- download_and_load_file 用标准库的 urllib（书里用 requests），文件默认放在 data/ 下。
- split_data 是书里三行切片的函数版，返回顺序是 (train, val, test)。
- InstructionDataset 另外记下 prompt_lengths（只对回复算损失时要用）。
- generate_response：书里按字符数切掉提示词（generated_text[len(input_text):]），这里按 token 切，结果一样（GPT-2 的分词
  无损）。另外返回「有没有停下」：llm_lab.ch05.generate 遇到结束符就停，但不把结束符放进输出，所以只能看生成了多少个
  token。add_response_header=True 时提示词里带上 ### Response:（和训练格式一致）；只对回复算损失训练出来的模型必须这样用，
  否则回复几乎全是空的（步骤 4、5 的实验）。
- query_model：书里调用 Ollama 的 /api/chat；这里调用 OpenAI 兼容的 /v1/chat/completions（本机用 oMLX），温度 0、seed 123，
  回复在 choices[0].message.content。默认的评委是 Gemma 4 26B-A4B，JUDGE_OPTIONS 显式关掉思考（它默认也不思考），
  和书里的 Llama 3 一样直接回一个整数，每条约 0.3 秒。THINKING 打开思考：每条要十几秒，偶尔想到 max_tokens 还没给出分数
  （步骤 6 的实验 B）。最初试过推理模型 Inkling-2-Mini：关不掉思考，每条 6.6 秒；强行不思考时把空回复判成 100 分
  （ch07/README.md 的实验记录）。
- generate_model_scores 返回和 json_data 一一对应的列表，转不成整数的位置是 None（书里直接跳过，就对不上是哪一条了）；
  可选的 cache（dict）让同样的请求只发一次：评委是确定的（温度 0，一次一个请求），缓存和重新问的结果一样。
"""

import json
from pathlib import Path
from urllib.request import Request, urlopen

import torch
from torch.utils.data import Dataset

from llm_lab.ch05 import generate, text_to_token_ids
from llm_lab.utils import DATA_DIR

__all__ = [
    "IGNORE_INDEX",
    "INSTRUCTION_DATA_URL",
    "JUDGE_MODEL",
    "JUDGE_OPTIONS",
    "JUDGE_URL",
    "PAD_TOKEN_ID",
    "PREAMBLE",
    "RESPONSE_HEADER",
    "THINKING",
    "InstructionDataset",
    "WithPromptLength",
    "collate_mask_prompt",
    "custom_collate_fn",
    "download_and_load_file",
    "format_input",
    "generate_model_scores",
    "generate_response",
    "list_models",
    "query_model",
    "score_prompt",
    "split_data",
]

INSTRUCTION_DATA_URL = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
PAD_TOKEN_ID = 50256  # <|endoftext|>，既当结束符也当填充
IGNORE_INDEX = -100  # F.cross_entropy 的 ignore_index 默认值
PREAMBLE = "Below is an instruction that describes a task. Write a response that appropriately completes the request."
RESPONSE_HEADER = "\n\n### Response:\n"

# 评委：本机的 oMLX（OpenAI 兼容），模型 ID 是它在模型目录里的文件夹名
JUDGE_URL = "http://127.0.0.1:8000/v1"
JUDGE_MODEL = "mlx-community__gemma-4-26B-A4B-it-qat-nvfp4"
JUDGE_OPTIONS = {"chat_template_kwargs": {"enable_thinking": False}}  # 不思考，直接回答（Gemma 4 的默认）
THINKING = {"chat_template_kwargs": {"enable_thinking": True}}  # 先思考再回答：慢得多，max_tokens 要留足


# ------------------------------------------------------------------ 数据


def download_and_load_file(file_path=None, url=INSTRUCTION_DATA_URL, timeout=30):
    """没有文件时下载（默认存到 data/instruction-data.json），然后读出 JSON 列表。"""
    file_path = DATA_DIR / "instruction-data.json" if file_path is None else Path(file_path)
    if not file_path.exists():
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=timeout) as response:
            file_path.write_bytes(response.read())
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


def split_data(data, train_frac=0.85, test_frac=0.1):
    """和书里一样不打乱：前 85% 训练，接着 10% 测试，剩下的验证。返回 (train, val, test)。"""
    train_portion = int(len(data) * train_frac)
    test_portion = int(len(data) * test_frac)
    train_data = data[:train_portion]
    test_data = data[train_portion : train_portion + test_portion]
    val_data = data[train_portion + test_portion :]
    return train_data, val_data, test_data


def format_input(entry):
    """Alpaca 风格：说明 + ### Instruction: + 指令（+ ### Input: + 输入，输入为空时整段省掉）。"""
    instruction_text = f"{PREAMBLE}\n\n### Instruction:\n{entry['instruction']}"
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class InstructionDataset(Dataset):
    """预先编码每一条的整段文字（不填充）；prompt_lengths 是「提示词 + ### Response:」的 token 数，也就是回复开始的位置。"""

    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        self.prompt_lengths = []
        for entry in data:
            prompt = format_input(entry) + RESPONSE_HEADER
            self.prompt_lengths.append(len(tokenizer.encode(prompt)))
            self.encoded_texts.append(tokenizer.encode(prompt + entry["output"]))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


class WithPromptLength(Dataset):
    """包一层 InstructionDataset：__getitem__ 返回 (提示词的 token 数, token ID)，给 collate_mask_prompt 用。"""

    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        return self.dataset.prompt_lengths[index], self.dataset[index]

    def __len__(self):
        return len(self.dataset)


def custom_collate_fn(batch, pad_token_id=PAD_TOKEN_ID, ignore_index=IGNORE_INDEX, allowed_max_length=None, device="cpu"):
    """书里的最终版：每条补一个结束符，填充到「批内最长 + 1」，inputs / targets 错一位；
    targets 里除了第一个结束符，其余的填充都换成 ignore_index；可选截断；搬到 device。"""
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)
    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


def collate_mask_prompt(batch, pad_token_id=PAD_TOKEN_ID, ignore_index=IGNORE_INDEX, allowed_max_length=None, device="cpu"):
    """练习 7.2：batch 里每一项是 (提示词的 token 数, token ID)。先和 custom_collate_fn 一样处理，
    再把提示词部分的目标也换成 ignore_index：targets[t] 是第 t + 1 个 token，所以屏蔽 targets[:提示词长度 - 1]，
    只对回复和结束符算损失。"""
    inputs, targets = custom_collate_fn([ids for _, ids in batch], pad_token_id, ignore_index, allowed_max_length, device="cpu")
    for row, (prompt_length, _) in enumerate(batch):
        targets[row, : prompt_length - 1] = ignore_index
    return inputs.to(device), targets.to(device)


# ------------------------------------------------------------------ 生成


def generate_response(
    model,
    entry,
    tokenizer,
    device,
    *,
    add_response_header=False,
    max_new_tokens=256,
    context_size=1024,
    eos_id=PAD_TOKEN_ID,
):
    """贪心生成一条回复，返回 (回复, 有没有在 max_new_tokens 以内停下)。

    书里的提示词只到指令 / 输入（add_response_header=False）；True 时带上 ### Response:。
    和书里一样，回复里的 "### Response:" 会被去掉，首尾空白也去掉。会把模型切到 eval()。
    """
    prompt = format_input(entry) + (RESPONSE_HEADER if add_response_header else "")
    prompt_ids = text_to_token_ids(prompt, tokenizer).to(device)
    model.eval()
    out = generate(model=model, idx=prompt_ids, max_new_tokens=max_new_tokens, context_size=context_size, eos_id=eos_id)
    new_ids = out[0, prompt_ids.shape[1] :].tolist()
    stopped = len(new_ids) < max_new_tokens  # 遇到结束符就停，结束符本身不在输出里
    return tokenizer.decode(new_ids).replace("### Response:", "").strip(), stopped


# ------------------------------------------------------------------ 评委


def list_models(url=JUDGE_URL, timeout=5):
    """GET {url}/models，返回服务里能用的模型 ID。服务没运行时抛 OSError（URLError 是它的子类）。"""
    with urlopen(f"{url}/models", timeout=timeout) as response:
        return [m["id"] for m in json.load(response)["data"]]


def query_model(prompt, model=JUDGE_MODEL, url=JUDGE_URL, *, options=None, max_tokens=4096, seed=123, timeout=600):
    """向 OpenAI 兼容的 {url}/chat/completions 发一条用户消息，返回回答（content，没有时返回空字符串）。

    温度 0 + seed，和书里一样为了可复现。options 合并进请求体，默认 JUDGE_OPTIONS；{} 表示不加。
    推理模型的思考过程在 reasoning_content 里，这里不返回。
    """
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        **(JUDGE_OPTIONS if options is None else options),
    }
    request = Request(f"{url}/chat/completions", data=json.dumps(data).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    return reply["choices"][0]["message"].get("content") or ""


def score_prompt(entry, response):
    """书里 generate_model_scores 用的提示词：给出输入、标准答案和模型的回复，要求只回一个 0 ~ 100 的整数。"""
    return (
        f"Given the input `{format_input(entry)}` "
        f"and correct output `{entry['output']}`, "
        f"score the model response `{response}`"
        f" on a scale from 0 to 100, where 100 is the best score. "
        f"Respond with the integer number only."
    )


def generate_model_scores(json_data, json_key, model=JUDGE_MODEL, url=JUDGE_URL, *, options=None, cache=None, query=query_model):
    """逐条请评委给 entry[json_key] 打分，返回和 json_data 一一对应的列表；回答转不成整数时打印出来，那一位是 None。

    cache：可选的 dict，键是 (模型, 地址, 选项, 提示词)，同样的请求只发一次。query：替换发请求的函数（测试用）。
    """
    scores = []
    for entry in json_data:
        prompt = score_prompt(entry, entry[json_key])
        key = (model, url, json.dumps(options, sort_keys=True), prompt)
        if cache is not None and key in cache:
            reply = cache[key]
        else:
            reply = query(prompt, model, url, options=options)
            if cache is not None:
                cache[key] = reply
        try:
            scores.append(int(reply))
        except ValueError:
            print(f"Could not convert score: {reply!r}")
            scores.append(None)
    return scores
