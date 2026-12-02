"""ch07：指令微调的对照测试。

- 提示词：format_input、score_prompt 和书里的提示词逐字相同；InstructionDataset 记下的提示词长度正好是回复开始的位置；
- collate：书里的玩具 batch；collate_mask_prompt 只留下回复和一个结束符；
- 损失：我们自己错一位、把不算的目标设成 -100，和 HF 的 GPT2LMHeadModel 在内部错位、忽略 -100 算出的损失相同
  （随机初始化的小模型，不需要下载）；
- 生成：generate_response 去掉提示词和 "### Response:"、在结束符处停下（假模型，不需要权重）；
- 评委：query_model 发出的请求、list_models、下载都用假的 urlopen，不联网；generate_model_scores 的解析、对齐和缓存；
- 有 data/instruction-data.json、models/gpt2-medium/model.safetensors、本地的评委服务时，再和书里公布的数字对照
  （来自 ch07/ch07.ipynb 的逐个核对）。
"""

import io
import itertools
import json
from functools import partial

import pytest
import tiktoken
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from transformers import GPT2Config, GPT2LMHeadModel

import llm_lab.ch05 as ch05
import llm_lab.ch07 as ch07
from llm_lab.ch05 import load_pretrained_gpt2
from llm_lab.ch07 import (
    IGNORE_INDEX,
    INSTRUCTION_DATA_URL,
    JUDGE_MODEL,
    JUDGE_URL,
    PAD_TOKEN_ID,
    RESPONSE_HEADER,
    THINKING,
    InstructionDataset,
    WithPromptLength,
    collate_mask_prompt,
    custom_collate_fn,
    download_and_load_file,
    format_input,
    generate_model_scores,
    generate_response,
    list_models,
    query_model,
    score_prompt,
    split_data,
)
from llm_lab.utils import DATA_DIR, MODELS_DIR

ENC = tiktoken.get_encoding("gpt2")
E = PAD_TOKEN_ID

# 书里打印过的几条数据
SPELLING = {  # data[50]
    "instruction": "Identify the correct spelling of the following word.",
    "input": "Ocassion",
    "output": "The correct spelling is 'Occasion.'",
}
ANTONYM = {  # data[999]
    "instruction": "What is an antonym of 'complicated'?",
    "input": "",
    "output": "An antonym of 'complicated' is 'simple'.",
}
PASSIVE = {  # val_data[0]
    "instruction": "Convert the active sentence to passive: 'The chef cooks the meal every day.'",
    "input": "",
    "output": "The meal is cooked by the chef every day.",
}
SIMILE = {  # test_data[0]
    "instruction": "Rewrite the sentence using a simile.",
    "input": "The car is very fast.",
    "output": "The car is as fast as lightning.",
}

DATA_FILE = DATA_DIR / "instruction-data.json"
needs_instruction_data = pytest.mark.skipif(
    not DATA_FILE.exists(), reason="需要 data/instruction-data.json（llm_lab.ch07.download_and_load_file() 下载）"
)
GPT2_MEDIUM_FILE = MODELS_DIR / "gpt2-medium" / "model.safetensors"
needs_gpt2_medium = pytest.mark.skipif(
    not GPT2_MEDIUM_FILE.exists(), reason="需要 models/gpt2-medium/model.safetensors（llm_lab.download_gpt2('gpt2-medium') 下载）"
)


def judge_available():
    try:
        return JUDGE_MODEL in list_models(timeout=1)
    except OSError, ValueError, KeyError:  # 没有服务；或者端口上是别的服务
        return False


needs_judge = pytest.mark.skipif(not judge_available(), reason=f"需要本地的评委服务（{JUDGE_URL}，模型 {JUDGE_MODEL}）")


def json_bytes(obj):
    return io.BytesIO(json.dumps(obj).encode("utf-8"))  # BytesIO 能当 with 语句里的响应用，json.load 也能读


# ------------------------------------------------------------------ 数据和提示词


def test_format_input_matches_the_book():
    assert format_input(SPELLING) == (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request."
        "\n\n### Instruction:\nIdentify the correct spelling of the following word."
        "\n\n### Input:\nOcassion"
    )
    assert format_input(ANTONYM) == (  # input 为空：### Input: 整段省掉
        "Below is an instruction that describes a task. Write a response that appropriately completes the request."
        "\n\n### Instruction:\nWhat is an antonym of 'complicated'?"
    )


def test_split_data_keeps_the_order_and_the_books_sizes():
    data = list(range(1100))
    train, val, test = split_data(data)
    assert (len(train), len(val), len(test)) == (935, 55, 110)
    assert train + test + val == data  # 不打乱；书里的顺序是训练、测试、验证


def test_download_and_load_file_downloads_only_once(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        return json_bytes([SPELLING])

    monkeypatch.setattr(ch07, "urlopen", fake_urlopen)
    path = tmp_path / "sub" / "instruction-data.json"
    assert download_and_load_file(path) == [SPELLING]
    assert download_and_load_file(path) == [SPELLING]  # 第二次直接读文件
    assert calls == [INSTRUCTION_DATA_URL]


def test_instruction_dataset_records_where_the_response_starts():
    entries = (SPELLING, ANTONYM)
    ds = InstructionDataset(entries, ENC)
    assert len(ds) == 2
    for i, entry in enumerate(entries):
        ids, n = ds[i], ds.prompt_lengths[i]
        assert ids[:n] == ENC.encode(format_input(entry) + RESPONSE_HEADER)
        assert ENC.decode(ids[n:]) == entry["output"]
    assert WithPromptLength(ds)[1] == (ds.prompt_lengths[1], ds[1])
    assert len(WithPromptLength(ds)) == 2


# ------------------------------------------------------------------ collate 和损失


def test_custom_collate_fn_matches_the_books_toy_batch():
    batch = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])
    inputs, targets = custom_collate_fn(batch)
    assert inputs.tolist() == [[0, 1, 2, 3, 4], [5, 6, E, E, E], [7, 8, 9, E, E]]
    assert targets.tolist() == [[1, 2, 3, 4, E], [6, E, -100, -100, -100], [8, 9, E, -100, -100]]
    assert batch[1] == [5, 6]  # 不改动传进来的列表

    inputs, targets = custom_collate_fn(batch, allowed_max_length=3)
    assert inputs.shape == targets.shape == (3, 3)
    assert targets.tolist() == [[1, 2, 3], [6, E, -100], [8, 9, E]]


def test_collate_mask_prompt_keeps_only_the_response_and_one_eos():
    entries = (SPELLING, ANTONYM, SIMILE)
    ds = InstructionDataset(entries, ENC)
    batch = [WithPromptLength(ds)[i] for i in range(3)]
    inputs, targets = collate_mask_prompt(batch)
    full_inputs, full_targets = custom_collate_fn([ids for _, ids in batch])
    assert torch.equal(inputs, full_inputs)  # 只改 targets
    for row, entry in enumerate(entries):
        keep = targets[row] != IGNORE_INDEX
        assert ENC.decode(targets[row][keep].tolist()) == entry["output"] + "<|endoftext|>"
        assert torch.equal(targets[row][keep], full_targets[row][keep])
        assert int(keep.sum()) == len(ds[row]) - ds.prompt_lengths[row] + 1  # 回复的 token 数 + 一个结束符


@pytest.mark.parametrize("mask_prompt", [False, True])
def test_targets_with_ignore_index_match_hf_label_shifting(mask_prompt):
    """我们的约定：targets 已经错了一位，不算的目标设成 -100，交给 F.cross_entropy。
    HF 的约定：labels 和 input_ids 对齐，模型内部用 logits[t] 预测 labels[t + 1]，同样忽略 -100。两种算出的损失应该相同。"""
    torch.manual_seed(0)
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=ENC.n_vocab, n_positions=128, n_embd=32, n_layer=2, n_head=4)).eval()
    ds = InstructionDataset((SPELLING, ANTONYM, SIMILE), ENC)
    if mask_prompt:
        inputs, targets = collate_mask_prompt([WithPromptLength(ds)[i] for i in range(3)])
    else:
        inputs, targets = custom_collate_fn([ds[i] for i in range(3)])
    with torch.no_grad():
        logits = hf(inputs).logits
        ours = F.cross_entropy(logits.flatten(0, 1), targets.flatten())  # ignore_index 默认就是 -100
        # 给 HF 的 input_ids 多接一列（它只影响最后一个位置的 logits，那个位置的 label 会被 HF 丢掉）
        last = torch.where(targets[:, -1:] == IGNORE_INDEX, PAD_TOKEN_ID, targets[:, -1:])
        labels = torch.cat([torch.full((len(inputs), 1), IGNORE_INDEX), targets], dim=1)
        theirs = hf(input_ids=torch.cat([inputs, last], dim=1), labels=labels).loss
    assert torch.allclose(ours, theirs, atol=1e-5)


# ------------------------------------------------------------------ 生成


class ScriptedLM(nn.Module):
    """假模型：第 k 次调用时，最后一个位置的 logits 在 script[k] 上最大；记下第一次调用时的输入。"""

    def __init__(self, script):
        super().__init__()
        self.script = list(script)
        self.calls = 0
        self.first_input = None

    def forward(self, idx):
        if self.first_input is None:
            self.first_input = idx.clone()
        logits = torch.zeros(idx.shape[0], idx.shape[1], ENC.n_vocab)
        logits[:, -1, self.script[self.calls]] = 1.0
        self.calls += 1
        return logits


def test_generate_response_strips_the_header_and_stops_at_eos():
    said = ENC.encode("### Response:\nOccasion.")
    model = ScriptedLM([*said, PAD_TOKEN_ID, *ENC.encode(" never reached")])
    assert generate_response(model, SPELLING, ENC, "cpu", max_new_tokens=50) == ("Occasion.", True)
    assert ENC.decode(model.first_input[0].tolist()) == format_input(SPELLING)  # 书里的提示词：不含 ### Response:
    assert model.calls == len(said) + 1  # 生成到结束符就停，结束符不在回复里


def test_generate_response_reports_when_it_hits_max_new_tokens():
    model = ScriptedLM(ENC.encode(" a b c d e f"))
    response = generate_response(model, ANTONYM, ENC, "cpu", add_response_header=True, max_new_tokens=3)
    assert response == ("a b c", False)
    assert ENC.decode(model.first_input[0].tolist()) == format_input(ANTONYM) + RESPONSE_HEADER


# ------------------------------------------------------------------ 评委


def test_query_model_sends_an_openai_style_request(monkeypatch):
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(request)
        return json_bytes({"choices": [{"message": {"role": "assistant", "content": "85", "reasoning_content": "…"}}]})

    monkeypatch.setattr(ch07, "urlopen", fake_urlopen)
    assert query_model("Score this.") == "85"  # 只返回回答，不返回思考过程
    request = sent[-1]
    assert request.full_url == f"{JUDGE_URL}/chat/completions" and request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": "Score this."}],
        "temperature": 0,
        "seed": 123,
        "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    query_model("x", options=THINKING, max_tokens=16)
    payload = json.loads(sent[-1].data)
    assert payload["chat_template_kwargs"] == {"enable_thinking": True} and payload["max_tokens"] == 16
    query_model("x", "other-model", "http://localhost:9999/v1", options={})
    assert sent[-1].full_url == "http://localhost:9999/v1/chat/completions"
    assert set(json.loads(sent[-1].data)) == {"model", "messages", "temperature", "seed", "max_tokens"}


def test_query_model_returns_an_empty_string_without_content(monkeypatch):
    monkeypatch.setattr(ch07, "urlopen", lambda request, timeout: json_bytes({"choices": [{"message": {"content": None}}]}))
    assert query_model("x") == ""


def test_list_models(monkeypatch):
    def fake_urlopen(url, timeout):
        assert url == f"{JUDGE_URL}/models"
        return json_bytes({"object": "list", "data": [{"id": "a", "object": "model"}, {"id": "b", "object": "model"}]})

    monkeypatch.setattr(ch07, "urlopen", fake_urlopen)
    assert list_models() == ["a", "b"]


def test_score_prompt_is_the_books_prompt():
    assert score_prompt(SIMILE, "The car is as fast as a bullet.") == (
        "Given the input `Below is an instruction that describes a task. Write a response that appropriately completes"
        " the request.\n\n### Instruction:\nRewrite the sentence using a simile.\n\n### Input:\nThe car is very fast.` "
        "and correct output `The car is as fast as lightning.`, "
        "score the model response `The car is as fast as a bullet.` on a scale from 0 to 100, where 100 is the best score. "
        "Respond with the integer number only."
    )


def test_generate_model_scores_parses_aligns_and_caches(capsys):
    replies = {"good": "90", "bad": "Score: 40", "padded": " 7\n"}
    calls = []

    def fake_query(prompt, model, url, *, options=None):
        calls.append(options)
        return next(reply for word, reply in replies.items() if f"`{word}`" in prompt)

    data = [{**ANTONYM, "r": r} for r in ("good", "bad", "padded", "good")]
    cache = {}
    assert generate_model_scores(data, "r", cache=cache, query=fake_query) == [90, None, 7, 90]  # 和 data 一一对应
    assert "Could not convert score: 'Score: 40'" in capsys.readouterr().out
    assert len(calls) == 3  # 第 4 条和第 1 条的请求一样，用缓存

    generate_model_scores(data[:1], "r", options=THINKING, cache=cache, query=fake_query)
    assert calls[-1] == THINKING and len(calls) == 4  # 选项不同就是不同的请求
    assert generate_model_scores(data, "r", query=fake_query) == [90, None, 7, 90]  # 不给 cache：每条都问
    assert len(calls) == 8


# ------------------------------------------------------------------ 真实的数据、权重和评委


@needs_instruction_data
def test_real_instruction_data_matches_the_book():
    data = download_and_load_file()
    assert len(data) == 1100
    assert data[50] == SPELLING and data[999] == ANTONYM
    train_data, val_data, test_data = split_data(data)
    assert (len(train_data), len(val_data), len(test_data)) == (935, 55, 110)
    assert val_data[0] == PASSIVE and test_data[0] == SIMILE

    collate = partial(custom_collate_fn, allowed_max_length=1024)
    torch.manual_seed(123)
    loader = DataLoader(InstructionDataset(train_data, ENC), batch_size=8, collate_fn=collate, shuffle=True, drop_last=True)
    assert len(loader) == 116
    assert [inputs.shape[1] for inputs, _ in itertools.islice(loader, 10)] == [61, 76, 73, 68, 65, 72, 80, 67, 62, 75]


@needs_gpt2_medium
def test_generate_response_reproduces_the_book_before_finetuning(monkeypatch):
    """书 7.5：微调之前，验证集第一条贪心生成 35 个 token。"""
    monkeypatch.setattr(ch05, "download_gpt2", lambda name: GPT2_MEDIUM_FILE)
    model = load_pretrained_gpt2("gpt2-medium", drop_rate=0.0)
    response, stopped = generate_response(model, PASSIVE, ENC, "cpu", max_new_tokens=35)
    assert response == (
        "The chef cooks the meal every day.\n\n### Instruction:\n\nConvert the active sentence to passive: 'The chef cooks the"
    )
    assert not stopped  # 微调之前不会输出结束符


@needs_judge
def test_real_judge_scores_the_reference_high_and_an_empty_answer_low_when_thinking():
    """步骤 6 的对照题：标准答案本身应接近满分。空回复应接近 0 分，但评委不思考时，这一条会被判成 100 分：
    提示词里是空的反引号，评委以为没给回复，转去给标准答案打分（实验 A）；打开思考就判对了（实验 B）。几秒钟。"""
    data = [{**ANTONYM, "r": ANTONYM["output"]}, {**ANTONYM, "r": ""}]
    assert generate_model_scores(data[:1], "r")[0] >= 90
    assert generate_model_scores(data[1:], "r", options=THINKING)[0] <= 10
