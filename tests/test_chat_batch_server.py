"""d1a#444 at the server: D1A_CHAT_BATCH > 1 routes chats through start_chat to the batcher, and the model thread ticks it.
On the committed tiny Gemma 4 in float64:
- chats sent together answer exactly as the one-at-a-time server answers each (text, finish reason, token counts);
- a decision sent while chats decode is answered before they end (between_tokens inside the tick);
- a stream whose client left (job.cancel) ends that chat only; the others answer as alone;
- close() resolves every chat still decoding or waiting, as it does for queued tasks."""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from d1a.serving import openai_compat as oc
from d1a.serving import serve

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "golden" / "tiny-gemma4"
PROMPTS = ["Decide whether the parcel arrived damaged", "Hi", "Summarise the week's incident reports for the team in two lines"]


class TemplTok:
    """the tiny checkpoint's tokenizer with a plain chat template (it ships none); everything else is the tokenizer's"""
    def __init__(self, tok):
        self.__dict__["t"] = tok

    def __getattr__(self, k):
        return getattr(self.t, k)

    def __call__(self, *a, **k):
        return self.t(*a, **k)

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + ("\nassistant:" if add_generation_prompt else "")


@pytest.fixture(scope="module")
def loaded():
    from d1a.backends.checkpoint import Checkpoint, LoadOptions
    tok, model = Checkpoint(str(FIXTURE / "checkpoint")).load("cpu", LoadOptions(merge=False))
    model.lm.double()
    return TemplTok(tok), model


def server(loaded, monkeypatch, n):
    monkeypatch.setattr(serve, "CHAT_BATCH", n)
    tok, model = loaded
    s = serve.Server(checkpoint=SimpleNamespace(), tok=tok, model=model, device="cpu", release_date="2026-01-01")
    assert (s.batcher is not None) == (n > 1)
    return s


def req(prompt, limit=24):
    return oc.ChatRequest(model="d1a-chat", messages=[{"role": "user", "content": prompt}], max_tokens=limit, temperature=0.0)


def answer(body):
    c = body["choices"][0]
    return c["message"]["content"], c["finish_reason"], body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]


def solo_answers(loaded, monkeypatch, limit=24):
    s = server(loaded, monkeypatch, 1)
    try:
        return {p: answer(serve.start_chat(s, req(p, limit), None, 100000)[0].result(timeout=120)) for p in PROMPTS}
    finally:
        s.close()


def test_chats_sent_together_answer_as_the_one_at_a_time_server(loaded, monkeypatch):
    solo = solo_answers(loaded, monkeypatch)
    s = server(loaded, monkeypatch, 3)
    try:
        futs = {p: serve.start_chat(s, req(p), None, 100000) for p in PROMPTS}
        assert all(job is not None for _, job in futs.values())        # the batcher took them, not run_task
        got = {p: answer(f.result(timeout=120)) for p, (f, _) in futs.items()}
    finally:
        s.close()
    assert got == solo


def test_a_decision_sent_while_chats_decode_is_answered_before_they_end(loaded, monkeypatch):
    from d1a.core.api import SystemOneRequest, to_record
    golden = json.loads((FIXTURE / "golden.json").read_text(encoding="utf-8"))
    rec, _ = to_record(SystemOneRequest.model_validate(golden["records"][0]["request"]))
    s = server(loaded, monkeypatch, 3)
    try:
        started = threading.Event()
        futs = [serve.start_chat(s, req(p, 200), None, 100000, on_text=lambda t: started.set())[0] for p in PROMPTS]
        assert started.wait(60)                                        # the chats are decoding
        probs, stats = s.submit(rec).result(timeout=60)
        still = sum(not f.done() for f in futs)
        for f in futs:
            f.result(timeout=300)
    finally:
        s.close()
    assert len(probs) == len(rec["questions"]) and still > 0


def test_a_chat_whose_client_left_ends_alone_and_the_others_answer_as_alone(loaded, monkeypatch):
    solo = solo_answers(loaded, monkeypatch)
    s = server(loaded, monkeypatch, 3)
    try:
        jobs = {}
        def leave(_):                                                 # chat_stream's finally on a client that left
            jobs["gone"].cancel.set()
        f0, jobs["gone"] = serve.start_chat(s, req(PROMPTS[0]), None, 100000, on_text=leave)
        others = {p: serve.start_chat(s, req(p), None, 100000)[0] for p in PROMPTS[1:]}
        gone = answer(f0.result(timeout=120))
        got = {p: answer(f.result(timeout=120)) for p, f in others.items()}
    finally:
        s.close()
    assert gone[3] < solo[PROMPTS[0]][3] and solo[PROMPTS[0]][0].startswith(gone[0])
    assert got == {p: solo[p] for p in PROMPTS[1:]}


def test_close_resolves_every_chat_still_decoding_or_waiting(loaded, monkeypatch):
    s = server(loaded, monkeypatch, 2)
    started = threading.Event()
    futs = [serve.start_chat(s, req(p, 400), None, 100000, on_text=lambda t: started.set())[0] for p in PROMPTS]   # 3 chats, 2 at once
    assert started.wait(60)
    s.close()
    for f in futs:
        with pytest.raises(RuntimeError, match="the server stopped"):
            f.result(timeout=30)
