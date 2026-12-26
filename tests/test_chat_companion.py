"""Chat with a companion model that guesses ahead (#458). On the committed tiny Gemma 4, on the CPU, with guesses that are
right, wrong or both by plan, a reply is the one a chat without a companion gives. The tiny model's sliding window is 4
tokens, so every chat here runs past it, where a cache can only be cut back if it kept what fell out of the window."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from d1a.serving import chat_companion, openai_compat
from d1a.serving.openai_compat import ChatRequest, generate_chat, pieces_torch

FIXTURE = Path(__file__).resolve().parent / "golden" / "tiny-gemma4"
PROMPT = "Decide whether the parcel arrived damaged and say why"
PLANS = {"all right": lambda i: False, "all wrong": lambda i: True, "one right, then wrong": lambda i: i % 3 == 1,
         "two right, then wrong": lambda i: i % 4 == 2, "mixed": lambda i: i * i % 7 in (2, 4)}   # is the guess for the reply's token i wrong?
WRONG_ONES = [p for p in PLANS if p != "all right"]
SEED = {"temperature": 0.1, "top_p": 0.95}   # low, so a token depends on the logits as much as on the seed
CALL = '<|tool_call>call:scan{path:<|"|>src<|"|>}<tool_call|>'


@pytest.fixture(scope="module")
def loaded():
    from d1a.backends.checkpoint import Checkpoint, LoadOptions
    return Checkpoint(str(FIXTURE / "checkpoint")).load("cpu", LoadOptions(merge=False))


def tiny_companion(**config):
    """A random companion for the tiny base: its guesses are arbitrary, its interface is the real one's."""
    from transformers import Gemma4AssistantConfig, Gemma4AssistantForCausalLM
    torch.manual_seed(1)
    text = dict(model_type="gemma4_text", vocab_size=38, hidden_size=16, intermediate_size=32, num_hidden_layers=2, sliding_window=4,
                layer_types=["sliding_attention", "full_attention"], num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=32,
                hidden_size_per_layer_input=0, vocab_size_per_layer_input=0, num_kv_shared_layers=2)
    return Gemma4AssistantForCausalLM(Gemma4AssistantConfig(text_config=text, **{"backbone_hidden_size": 32} | config)).eval()


def reply(loaded, companion=None, limit=24, temperature=0.0, top_p=1.0, eos=frozenset(), seed=5, prompt=PROMPT, tok=None, **k):
    """-> pieces_torch's steps, and the tokens it drew."""
    model, drew = loaded[1], []
    sample = openai_compat.sample
    torch.manual_seed(seed)
    with pytest.MonkeyPatch.context() as m, model.adapter(False):
        m.setattr(openai_compat, "sample", lambda *a: drew.append(sample(*a)) or drew[-1])
        return list(pieces_torch(model, tok or loaded[0], prompt, limit, temperature, top_p, eos, companion=companion, **k)), drew


@pytest.fixture
def planned(monkeypatch):
    """planned(the reply's tokens, a plan of PLANS) replaces the companion's guesses with these."""
    def use(truth, plan):
        def guess(companion, embed, token, hidden, shared, at, count):
            i = use.at.setdefault("start", at) and at - use.at["start"] + 1   # the reply's token the first guess is for
            ahead = [*truth[i:i + count], *[0] * count][:count]
            return [(t + 1) % 38 if PLANS[plan](i + j) else t for j, t in enumerate(ahead)]
        use.at = {}
        monkeypatch.setattr(chat_companion, "guess", guess)
        return "a companion"
    return use


@pytest.fixture
def no_cut(monkeypatch):
    """The mistake these tests are there for: rejected guesses stay in the cache."""
    from transformers.cache_utils import DynamicCache
    crop = DynamicCache.crop
    return lambda: monkeypatch.setattr(DynamicCache, "crop", lambda self, n: crop(self, 0))


@pytest.mark.parametrize("sampling", [{}, SEED], ids=["temperature 0", "the same seed"])
@pytest.mark.parametrize("plan", PLANS)
def test_the_reply_is_the_same(loaded, planned, plan, sampling):
    for prompt in (PROMPT, "the parcel arrived", "why was it damaged and who decides"):
        for seed in (5, 6) if sampling else (5,):
            alone = reply(loaded, prompt=prompt, seed=seed, **sampling)
            stats = {}
            assert reply(loaded, planned(alone[1], plan), prompt=prompt, seed=seed, stats=stats, **sampling) == alone
            assert (stats["right"] == stats["guessed"]) if plan == "all right" else (stats["right"] == 0) if plan == "all wrong" else 0 < stats["right"] < stats["guessed"]


@pytest.mark.parametrize("sampling", [{}, SEED], ids=["temperature 0", "the same seed"])
@pytest.mark.parametrize("plan", WRONG_ONES)
def test_a_cache_that_is_not_cut_back_gives_another_reply(loaded, planned, no_cut, plan, sampling):
    alone = reply(loaded, **sampling)
    no_cut()
    assert reply(loaded, planned(alone[1], plan), **sampling) != alone


def test_right_guesses_save_steps_and_wrong_ones_cost_none(loaded, planned, monkeypatch):
    steps, forward = [], loaded[1].lm.forward
    monkeypatch.setattr(loaded[1].lm, "forward", lambda *a, **k: steps.append(k["input_ids"].shape[1]) or forward(*a, **k))
    _, truth = reply(loaded, limit=25)
    assert len(steps) == 25   # the prompt, then one step for each token but the last
    for plan, expected in (("all right", [4] * 6), ("all wrong", [4] * 21 + [3, 2, 1])):   # near the limit no guess goes past it
        steps.clear()
        reply(loaded, planned(truth, plan), limit=25)
        assert steps[1:] == expected


@pytest.mark.parametrize("plan", PLANS)
def test_the_end_token_and_the_limit_end_it_at_the_same_token(loaded, planned, plan):
    _, truth = reply(loaded)
    for limit in range(1, 10):
        alone = reply(loaded, limit=limit)
        assert reply(loaded, planned(truth, plan), limit=limit) == alone and alone[0][-1][1:] == (limit, "length")
    for i in (0, 1, 2, 3, 4, 7, 9):   # an end token anywhere in a round of guesses
        alone = reply(loaded, eos={truth[i]})
        assert reply(loaded, planned(truth, plan), eos={truth[i]}) == alone and alone[0][-1] == ("", truth.index(truth[i]), "stop")


def test_the_real_companion_interface(loaded):
    """Random guesses, from the library's own companion class: it reads the state the loop hands it."""
    for sampling in ({}, SEED):
        stats = {}
        assert reply(loaded, tiny_companion(), limit=40, stats=stats, **sampling) == reply(loaded, limit=40, **sampling)
        assert stats["guessed"] > stats["right"]


def test_a_companion_sees_the_state_of_the_tokens_kept(loaded, planned, monkeypatch):
    """After rejected guesses, the hidden state, the key/value states and the position handed on are those of a chat that
    never read them: a stale state would only make the guesses worse, which no reply shows."""
    _, truth = reply(loaded)
    lm, ids = loaded[1].lm, loaded[0].encode(PROMPT)
    by_plan, seen = planned(truth, "mixed") and chat_companion.guess, []

    def guess(companion, embed, token, hidden, shared, at, count):
        seen.append((token, hidden, shared, at))
        return by_plan(companion, embed, token, hidden, shared, at, count)
    monkeypatch.setattr(chat_companion, "guess", guess)
    reply(loaded, "a companion")
    assert len(seen) > 8
    for token, hidden, shared, at in seen:
        n = at - len(ids)
        assert token == truth[n]
        with torch.no_grad(), loaded[1].adapter(False):
            fresh = lm(input_ids=torch.tensor([ids + truth[:n]]), return_shared_kv_states=True, use_cache=True)
        assert torch.allclose(hidden[0, 0], fresh.last_hidden_state[0, -1], atol=1e-5)
        for kind, kv in fresh.shared_kv_states.items():
            last = min(4, at) if kind == "sliding_attention" else at   # the window is all that counts there
            assert kind == "sliding_attention" or shared[kind][0].shape[2] == at
            assert all(torch.allclose(a[:, :, -last:], b[:, :, -last:], atol=1e-5) for a, b in zip(shared[kind], kv))


def test_a_decision_in_the_middle_leaves_the_reply_alone(loaded, planned):
    model, (_, truth) = loaded[1], reply(loaded)
    alone, calls = reply(loaded), []

    def between():
        calls.append(1)
        with model.adapter(True):
            model.lm(input_ids=torch.tensor([[2, 10, 11, 12, 13, 14]]))
    stats = {}
    assert reply(loaded, planned(truth, "mixed"), between=between, stats=stats) == alone
    assert len(calls) > stats["guessed"] / chat_companion.AHEAD   # once for the prompt, then after each round's guesses


class ScriptTok:
    """A tokenizer that reads a reply's tokens as `text`, cut into one piece a token; from the first token that is not the
    script's on, as "?". Prompts are the messages' words, in the tiny vocabulary."""
    bos_token, eos_token_id, unk_token_id = None, None, None

    def __init__(self, tok, script, text):
        size = -(-len(text) // len(script))
        self.tok, self.script, self.parts = tok, script, [text[i * size:(i + 1) * size] for i in range(len(script))]

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False): return " ".join(m["content"] or "it" for m in messages)
    def encode(self, text, add_special_tokens=False): return self.tok.encode(text)
    def __call__(self, text, add_special_tokens=False): return {"input_ids": self.encode(text)}
    def convert_tokens_to_ids(self, token): return None
    def decode(self, ids): return "".join(part if a == b else "?" for a, b, part in zip(ids, self.script, self.parts))


def answer(loaded, tok, messages, companion=None, tools=None, stop=None, max_tokens=24, **k):
    """generate_chat's answer without its random ids and its time, and the text it streamed."""
    sent = []
    body = generate_chat(loaded[1], tok, ChatRequest(messages=messages, temperature=0, max_tokens=max_tokens, tools=tools, stop=stop), context=1000, on_text=sent.append, companion=companion, **k)
    choice = body["choices"][0]
    for call in choice["message"].get("tool_calls", []): call["id"] = None
    return choice, body["usage"], sent


TOOLS = [{"type": "function", "function": {"name": "scan", "parameters": {"type": "object"}}}]
USER = [{"role": "user", "content": PROMPT}]


@pytest.mark.parametrize("plan", PLANS)
def test_a_stop_string_ends_it_at_the_same_token(loaded, planned, plan):
    _, truth = reply(loaded)
    text = "The parcel was damaged on the way. STOP It is not said by whom."
    for stop in ("STOP", "damaged", "Th", "whom."):
        tok = ScriptTok(loaded[0], truth, text)
        alone = answer(loaded, tok, USER, stop=stop)
        assert alone[0]["finish_reason"] == "stop" and alone[0]["message"]["content"] == text[:text.index(stop)].strip()
        assert answer(loaded, tok, USER, planned(truth, plan), stop=stop) == alone


@pytest.mark.parametrize("plan", PLANS)
def test_a_tool_call_and_the_turn_after_it(loaded, planned, plan):
    _, truth = reply(loaded)
    tok = ScriptTok(loaded[0], truth, "Scanning. " + CALL)
    alone = answer(loaded, tok, USER, tools=TOOLS)
    assert alone[0]["finish_reason"] == "tool_calls" and json.loads(alone[0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"path": "src"}
    assert answer(loaded, tok, USER, planned(truth, plan), tools=TOOLS) == alone
    turn = [*USER, alone[0]["message"] | {"content": "it was the shipping team"}, {"role": "tool", "content": "the box is damaged"}]
    _, second = reply(loaded, prompt=" ".join(m["content"] for m in turn))
    tok = ScriptTok(loaded[0], second, "The box was damaged by the shipping team.")
    alone = answer(loaded, tok, turn, tools=TOOLS)
    assert alone[0]["message"]["content"] == "The box was damaged by the shipping team."
    assert answer(loaded, tok, turn, planned(second, plan), tools=TOOLS) == alone


def test_stops_and_tool_calls_notice_a_cache_that_is_not_cut_back(loaded, planned, no_cut):
    _, truth = reply(loaded)
    tok = ScriptTok(loaded[0], truth, "Scanning. " + CALL)
    call, stop = answer(loaded, tok, USER, tools=TOOLS), answer(loaded, tok, USER, stop="src")
    no_cut()
    for plan in WRONG_ONES:
        assert answer(loaded, tok, USER, planned(truth, plan), tools=TOOLS) != call
        assert answer(loaded, tok, USER, planned(truth, plan), stop="src") != stop


def test_loading_refuses_a_companion_that_does_not_fit(loaded, tmp_path):
    lm = loaded[1].lm
    tiny_companion().save_pretrained(tmp_path / "fits")
    companion = chat_companion.load_companion(str(tmp_path / "fits"), lm)
    assert companion.lm_head.weight.dtype == lm.get_input_embeddings().weight.dtype and not companion.training
    tiny_companion(backbone_hidden_size=48).save_pretrained(tmp_path / "other")
    with pytest.raises(ValueError, match="made for a model"):
        chat_companion.load_companion(str(tmp_path / "other"), lm)
    with pytest.raises(ValueError, match="revision"):   # before anything is fetched
        chat_companion.load_companion("someone/a-companion", lm)


def test_the_setting_turns_it_on_and_is_off_by_default(loaded, tmp_path, monkeypatch):
    from d1a.core.settings import SETTINGS
    from d1a.serving import serve
    assert SETTINGS["D1A_CHAT_COMPANION"].default is None
    model = loaded[1]
    monkeypatch.setattr(serve, "CHAT_COMPANION", None)
    assert serve.load_chat_companion(model) is None
    tiny_companion().save_pretrained(tmp_path / "fits")
    monkeypatch.setattr(serve, "CHAT_COMPANION", str(tmp_path / "fits"))
    assert serve.load_chat_companion(model).backbone_hidden_size == 32
    for other in (SimpleNamespace(backend="mlx", loras=["one"]), SimpleNamespace(backend="torch", loras=[])):   # MLX, a merged adapter
        with pytest.raises(SystemExit, match="chat on PyTorch"): serve.load_chat_companion(other)
    monkeypatch.setattr(serve, "CHAT_COMPANION", "someone/a-companion")
    with pytest.raises(SystemExit, match="revision"): serve.load_chat_companion(model)


def served(monkeypatch, caplog, companion):
    """d1a.serving.serve's own start on the tiny checkpoint, then one chat, unstreamed and streamed -> the two texts, the log's lines."""
    import sys
    import uvicorn
    from fastapi.testclient import TestClient
    from d1a.serving import serve
    monkeypatch.setattr(sys, "argv", ["serve", "--run", str(FIXTURE / "checkpoint"), "--device", "cpu"])
    monkeypatch.setenv("D1A_MERGE", "0")
    monkeypatch.setattr(serve, "CHAT_COMPANION", companion)
    monkeypatch.setattr(serve, "CHAT_LOG", False)
    texts = []

    def ask(app, **kw):
        with serve.app.state.models.use() as s:
            s.tok.apply_chat_template = lambda messages, **k: messages[-1]["content"]
        body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 24, "temperature": 0}
        with TestClient(app) as client, caplog.at_level("INFO", logger=openai_compat.log.name):
            texts.append(client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"])
            lines = [x.removeprefix("data: ") for x in client.post("/v1/chat/completions", json=body | {"stream": True}).text.splitlines() if x.startswith("data: {")]
            texts.append("".join(json.loads(x)["choices"][0]["delta"].get("content") or "" for x in lines))
    monkeypatch.setattr(uvicorn, "run", ask)
    monkeypatch.chdir(FIXTURE.parents[2])   # the checkpoint names its base by a path relative to the repo
    caplog.clear()
    try:
        serve.main()
    finally:
        with serve.app.state.models.use() as s: s.close()
        del serve.app.state.models, serve.app.state.card
    return texts, [m for m in caplog.messages if m.startswith("chat: ")]


def test_a_server_started_with_the_setting_answers_the_same(tmp_path, monkeypatch, caplog):
    tiny_companion().save_pretrained(tmp_path / "companion")
    alone, plain = served(monkeypatch, caplog, None)
    guessed, counted = served(monkeypatch, caplog, str(tmp_path / "companion"))
    assert guessed == alone and len(alone[0].split()) > 10 and alone[0] == alone[1].strip()
    assert [["guesses right" in line for line in lines] for lines in (plain, counted)] == [[False, False], [True, True]]


def test_the_log_line_counts_the_guesses(loaded, planned, caplog):
    _, truth = reply(loaded)
    tok = ScriptTok(loaded[0], truth, "a" * 24)
    with caplog.at_level("INFO", logger=openai_compat.log.name):
        answer(loaded, tok, USER)
        answer(loaded, tok, USER, planned(truth, "all right"))
    assert "guesses" not in caplog.messages[0] and "17 of 17 guesses right" in caplog.messages[1]
