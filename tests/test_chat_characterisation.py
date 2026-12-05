"""generate_chat pinned before d1a#444 splits it: over scripted steps (EOS, the limit, a stop string, a tool call, an empty
answer cut by max_tokens, Japanese text), the response body, the order of on_text pieces, between() calls and adapter
switches, and the log line equal tests/golden/generate_chat.json, written from main before the split. The MLX path runs
the same loop. Rebuild (only on purpose): D1A_WRITE_GOLDEN=1 python -m pytest tests/test_chat_characterisation.py"""
import contextlib
import json
import logging
import os
import re
from pathlib import Path

import pytest

from d1a.serving import openai_compat

GOLDEN = Path(__file__).resolve().parent / "golden" / "generate_chat.json"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
CASES = {
    "eos": ({}, ["Hello", " world", ""], "stop"),
    "limit": ({"max_tokens": 3}, ["one", " two", " three"], "length"),
    "stop_string": ({"stop": ["END"]}, ["abc", "dEN", "D more", " text"], None),
    "tools": ({"tools": TOOLS}, ["Let me ", "check<", '|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>', ""], "stop"),
    "empty": ({"max_tokens": 2}, ["", ""], "length"),
    "unicode": ({}, ["日本", "語の", "答え", ""], "stop"),
}


class FakeTok:
    eos_token_id, unk_token_id, bos_token = 1, 3, None

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + ("|tools" if tools else "") + ("|gen" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text) // 4 + 1))}

    def convert_tokens_to_ids(self, t):
        return 3


class FakeModel:
    backend = "torch"

    def __init__(self, events):
        self.events = events

    @contextlib.contextmanager
    def adapter(self, on=True):
        self.events.append(["adapter", on])
        yield
        self.events.append(["adapter_end", on])


def run_case(name, monkeypatch, caplog):
    extra, pieces, last = CASES[name]
    events = []

    def fake_pieces_torch(model, tok, prompt, limit, temperature, top_p, eos, between=None):
        events.append(["prefill", len(prompt), limit, temperature, top_p, sorted(eos)])
        (between or (lambda: None))()
        for n, piece in enumerate(pieces, 1):
            ended = last if n == len(pieces) else None
            yield piece, n, ended
            if ended:
                return
    monkeypatch.setattr(openai_compat, "pieces_torch", fake_pieces_torch)
    req = openai_compat.ChatRequest(model="d1a-chat", messages=[{"role": "system", "content": "Be brief."},
                                                                {"role": "user", "content": "Hi"}], **extra)
    caplog.set_level(logging.INFO, logger="d1a.chat")
    caplog.clear()
    body = openai_compat.generate_chat(FakeModel(events), FakeTok(), req, None, "d1a-chat", on_text=lambda t: events.append(["text", t]),
                                       between=lambda: events.append(["between"]), context=100000)
    body = {k: v for k, v in body.items() if k not in ("id", "created")}
    for ch in body.get("choices", []):
        for c in ch["message"].get("tool_calls") or []:
            c.pop("id", None)
    logs = [re.sub(r", [\d.]+ s", ", <t> s", r.getMessage()) for r in caplog.records if r.name == "d1a.chat"]
    return {"body": body, "events": events, "log": logs}


@pytest.mark.parametrize("name", list(CASES))
def test_generate_chat_is_pinned(name, monkeypatch, caplog):
    got = json.loads(json.dumps(run_case(name, monkeypatch, caplog)))
    if os.environ.get("D1A_WRITE_GOLDEN") == "1":
        golden = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
        golden[name] = got
        GOLDEN.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    assert got == json.loads(GOLDEN.read_text(encoding="utf-8"))[name]
