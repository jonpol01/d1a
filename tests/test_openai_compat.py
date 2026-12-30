"""OpenAI-compatible chat and embeddings on D1A's server (#274): the model thread's task queue, the chat refusal for a
merged model, token-by-token streaming, Gemma 4 tool calls in OpenAI form, the embeddings endpoint and the OpenAI model
listing. No weights: stand-ins replace the model and the GGUF embedder (the MLX path runs in tests/test_conformance_mlx.py).
    uv run python -m pytest tests/test_openai_compat.py -v
"""
import json
import sys
import threading
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from d1a.backends.checkpoint import mlx_available
from d1a.serving import openai_compat, serve
from d1a.serving.serve import Server
from test_serving import StandInModel, packed

needs_mlx = pytest.mark.skipif(not mlx_available(), reason="mlx-lm is not installed")


def test_a_task_runs_alone_on_the_model_thread_between_decisions():
    """Chat generation must run on the model thread (MLX arrays belong to the thread that made them), never inside a
    decision batch, and leave decisions answering as before."""
    server = Server(SimpleNamespace(release_date=lambda: "2026-01-01"), "tok", StandInModel(), "cpu")
    try:
        before = server.probs(packed("abc", branch=1))
        seen = server.run_task(lambda model, tok: (threading.current_thread().name, tok)).result(timeout=10)
        after = server.probs(packed("abc", branch=1))
    finally:
        server.close()
    assert seen == ("d1a-model", "tok") and before[0] == after[0]


class SwitchedModel(StandInModel):
    """StandInModel with MLXDecisionModel's adapter switch; each pass records whether the adapter was on."""
    def __init__(self):
        super().__init__()
        self.on, self.passes_on = True, []

    @contextmanager
    def adapter(self, on=True):
        was, self.on = self.on, on
        try: yield
        finally: self.on = was

    def probs_batch(self, encs, cached, keep):
        self.passes_on.append(self.on)
        return super().probs_batch(encs, cached, keep)


def test_a_decision_during_a_chat_is_answered_between_its_tokens_with_the_adapter_on():
    """#289: a decision that arrives while a chat generates is answered at the chat's next token, with the adapter on,
    not after the whole answer; the chat then goes on with the adapter off."""
    model = SwitchedModel()
    server = Server(SimpleNamespace(release_date=lambda: "2026-01-01"), "tok", model, "cpu")
    started, decision = threading.Event(), {}

    def chat(model, tok):
        with model.adapter(False):
            started.set()
            for _ in range(200):   # a long answer: decision["future"] would wait for all of it without between_tokens
                if "future" in decision: break
                threading.Event().wait(0.01)
            server.between_tokens()
            return decision["future"].done(), model.on
    try:
        task = server.run_task(chat)
        assert started.wait(10)
        decision["future"] = server.submit(packed("abc", branch=1))
        answered_mid_chat, adapter_on_after = task.result(timeout=10)
        probs, _ = decision["future"].result(timeout=10)
    finally:
        server.close()
    assert answered_mid_chat and not adapter_on_after and model.passes_on == [True] and probs[0] == [0.25, 0.75]


def test_a_decision_taken_between_tokens_gets_the_error_when_the_adapter_switch_fails():
    """between_tokens takes the waiting decisions off the queue before switching the adapter on: if the switch raises,
    they must fail with its error, not wait forever, and the chat goes on."""
    class Broken(SwitchedModel):
        @contextmanager
        def adapter(self, on=True):
            if on: raise RuntimeError("switch failed")
            yield
    server = Server(SimpleNamespace(release_date=lambda: "2026-01-01"), "tok", Broken(), "cpu")
    try:
        pending = Future()
        def chat(model, tok):
            pending.set_result(server.submit(packed("abc", branch=1)))
            server.between_tokens()
            return "chat done"
        assert server.run_task(chat).result(timeout=10) == "chat done"
        with pytest.raises(RuntimeError, match="switch failed"):
            pending.result().result(timeout=10)
    finally:
        server.close()


def held(model, chat_prompts="the server's prompt cache", tok="tok"):
    """server_async stand-in: one Server-like object holding `model`, whose run_task runs fn at once."""
    def run_task(fn):
        f = Future()
        try: f.set_result(fn(model, tok))
        except Exception as e: f.set_exception(e)
        return f
    s = SimpleNamespace(model=model, checkpoint=SimpleNamespace(path="/nowhere"), run_task=run_task, between_tokens=lambda: None,
                        chat_prompts=chat_prompts, tok=tok)

    @asynccontextmanager
    async def server_async():
        yield s
    return server_async


def test_chat_on_a_merged_model_is_refused_with_501(monkeypatch):
    monkeypatch.setattr(serve, "server_async", held(SimpleNamespace(loras=[])))
    with TestClient(serve.app) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 501 and "--unmerged" in r.json()["detail"]


def test_a_stream_sends_each_piece_as_it_comes_then_the_finish_and_done(monkeypatch):
    def fake_generate(model, tok, req, model_dir=None, model_name="d1a", on_text=None, between=None, cache=None, context=None):
        assert cache == "the server's prompt cache"   # every chat of the server shares one, so a next step finds the last one's
        for piece in ("Hel", "lo"): on_text(piece)
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}]}
    monkeypatch.setattr(serve, "server_async", held(SimpleNamespace(loras=["one"])))
    monkeypatch.setattr(openai_compat, "generate_chat", fake_generate)
    with TestClient(serve.app) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    events = [line.removeprefix("data: ") for line in r.text.splitlines() if line.startswith("data: ")]
    chunks = [json.loads(e) for e in events[:-1]]
    assert r.headers["content-type"].startswith("text/event-stream") and events[-1] == "[DONE]"
    assert [c["choices"][0]["delta"] for c in chunks] == [{"role": "assistant", "content": ""}, {"content": "Hel"}, {"content": "lo"}, {}]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and all(c["object"] == "chat.completion.chunk" for c in chunks)


def test_a_stream_with_tools_sends_the_text_before_a_tool_call_as_it_comes_then_the_calls(monkeypatch):
    """A chat app that always sends tools (a calculator) got its whole answer in one chunk, after 24 s and 38 s of an empty
    screen. The text before the first <|tool_call> marker now streams as it comes; the calls follow once parsed."""
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}
    def fake_generate(model, tok, req, model_dir=None, model_name="d1a", on_text=None, between=None, cache=None, context=None):
        for piece in ("Let me ", "check<", '|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'): on_text(piece)
        return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "Let me check", "tool_calls": [call]}}]}
    monkeypatch.setattr(serve, "server_async", held(SimpleNamespace(loras=["one"])))
    monkeypatch.setattr(openai_compat, "generate_chat", fake_generate)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    with TestClient(serve.app) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "stream": True})
    events = [line.removeprefix("data: ") for line in r.text.splitlines() if line.startswith("data: ")]
    chunks = [json.loads(e) for e in events[:-1]]
    assert events[-1] == "[DONE]" and chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert [c["choices"][0]["delta"] for c in chunks] == [{"role": "assistant", "content": ""}, {"content": "Let me "}, {"content": "check"},
                                                          {"tool_calls": [call | {"index": 0}]}, {}]


@pytest.mark.parametrize("answer", ["a plain answer, 1 < 2", "an answer ending on a marker's start <|tool", "text then <|tool_call>call:f{}<tool_call|>",
                                    "<|tool_call>call:f{}<tool_call|>", "cut short <|tool_call>call:f{a:"])
def test_the_streamed_text_is_exactly_the_text_before_the_first_tool_call(answer):
    """However the answer is split into pieces, what streams is what an unstreamed answer gives as its text: nothing of a
    call's markup, nothing held back from an answer without one."""
    for size in (1, 2, 5, len(answer)):
        text = openai_compat.TextBeforeCalls()
        sent = "".join(text(answer[i:i + size]) for i in range(0, len(answer), size)) + text.rest()
        assert sent == openai_compat.tool_calls_of(answer)[0], size


THINKING = "<|channel>thought\nThe scan needs the diff first.<channel|>"
CALL = '<|tool_call>call:scan{path:<|"|>src<|"|>}<tool_call|>'


class ChatTok:
    """The tokenizer calls generate_chat makes on the PyTorch path, without a tokenizer."""
    bos_token, eos_token_id, unk_token_id = None, None, None
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False): return "prompt"
    def __call__(self, text, add_special_tokens=False): return {"input_ids": [0] * len(text)}
    def convert_tokens_to_ids(self, token): return None


@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "scan", "parameters": {"type": "object"}}}]])
def test_gemma_thinking_never_reaches_the_answer(monkeypatch, tools):
    """An agent's 16k-token tool chat got Gemma 4's raw thought channel (<|channel>thought ... <channel|>) in its answer,
    and the end user read it. The thinking goes to reasoning_content; a call written inside it is not a call."""
    model = SimpleNamespace(backend="torch", adapter=lambda on: contextmanager(lambda: (yield))())
    monkeypatch.setattr(openai_compat, "eos_ids", lambda tok, model_dir: set())
    def ask(*pieces):
        monkeypatch.setattr(openai_compat, "pieces_torch", lambda *a, **k: iter([(p, i + 1, None) for i, p in enumerate(pieces)] + [("", len(pieces), "stop")]))
        req = openai_compat.ChatRequest(messages=[{"role": "user", "content": "scan it"}], tools=tools)
        return openai_compat.generate_chat(model, ChatTok(), req, context=100_000)["choices"][0]["message"]
    message = ask("<|chan", "nel>thought\nThe scan needs ", "the diff first.<channel|>", "Two findings.")
    assert message["content"] == "Two findings." and message["reasoning_content"] == "The scan needs the diff first."
    message = ask(THINKING.replace("first.", "first. " + CALL), "No call was made.")   # a call inside the thinking
    assert message["content"] == "No call was made." and message.get("tool_calls", []) == []
    assert "<|channel>" not in str(ask("Partial answer then <|channel>thought\ncut off by max_tokens"))
    if tools:
        message = ask(THINKING, CALL)
        assert message["content"] is None and [c["function"]["name"] for c in message["tool_calls"]] == ["scan"]
    assert "reasoning_content" not in ask("A plain answer.")


def test_a_streamed_answer_never_streams_the_thinking(monkeypatch):
    """The thought channel streamed token by token as the answer's text; it now stays out of the content deltas and comes
    once as reasoning_content, before the tool calls."""
    call = {"id": "call_1", "type": "function", "function": {"name": "scan", "arguments": '{"path": "src"}'}}
    def fake_generate(model, tok, req, model_dir=None, model_name="d1a", on_text=None, between=None, cache=None, context=None):
        for piece in ("<|channel>thou", "ght\nThe scan needs the diff first.<chan", "nel|>Scanning <", "|tool_call>call:scan{}<tool_call|>"): on_text(piece)
        return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "Scanning",
                                                                         "reasoning_content": "The scan needs the diff first.", "tool_calls": [call]}}]}
    monkeypatch.setattr(serve, "server_async", held(SimpleNamespace(loras=["one"])))
    monkeypatch.setattr(openai_compat, "generate_chat", fake_generate)
    tools = [{"type": "function", "function": {"name": "scan", "parameters": {"type": "object"}}}]
    with TestClient(serve.app) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "scan"}], "tools": tools, "stream": True})
    deltas = [json.loads(e)["choices"][0]["delta"] for e in (line.removeprefix("data: ") for line in r.text.splitlines() if line.startswith("data: ")) if e != "[DONE]"]
    assert "".join(d.get("content", "") for d in deltas) == "Scanning "
    assert deltas[-3:] == [{"reasoning_content": "The scan needs the diff first."}, {"tool_calls": [call | {"index": 0}]}, {}]


@pytest.mark.parametrize("answer", ["plain, 1 < 2 and <|chan without the rest", THINKING + "The answer.", "Before. " + THINKING + "After.",
                                    THINKING + CALL, "<|channel>thought\ncut off", "a stray <channel|> marker", THINKING + THINKING + "x"])
def test_the_streamed_text_is_the_answer_without_the_thinking(answer):
    """However the answer is split into pieces, what streams is what an unstreamed answer gives as its content: none of
    the thinking or its markers, nothing held back, and with tools the text before the first call."""
    for size in (1, 2, 5, len(answer)):
        for tools in (False, True):
            thought, calls = openai_compat.TextWithoutThought(), openai_compat.TextBeforeCalls() if tools else None
            sent = ""
            for i in range(0, len(answer), size):
                piece = thought(answer[i:i + size])
                sent += calls(piece) if calls else piece
            rest = thought.rest()
            sent += (calls(rest) + calls.rest()) if calls else rest
            text = openai_compat.thought_of(answer)[1]
            assert sent == (openai_compat.tool_calls_of(text)[0] if tools else text), (size, tools)


def test_the_server_prints_each_chats_log_line(capsys, monkeypatch):
    """The chat's log line (prompt tokens, cached tokens, time) reaches the server's output, where the serving Mac's
    LaunchAgent log keeps it; without a handler Python dropped it."""
    import logging
    before = logging.getLogger("d1a.chat").handlers[:], logging.getLogger("d1a.chat").propagate, logging.getLogger("d1a.chat").level
    monkeypatch.setattr(serve, "CHAT_LOG", True)
    try:
        serve.log_chats()
        openai_compat.log.info("chat: %d prompt tokens (%d cached), %d completion tokens, %.1f s", 20511, 20489, 48, 1.4)
        assert "chat: 20511 prompt tokens (20489 cached), 48 completion tokens, 1.4 s" in capsys.readouterr().out
        chat = logging.getLogger("d1a.chat"); chat.handlers, chat.propagate = before[0], before[1]; chat.setLevel(before[2])
        serve.CHAT_LOG = False   # D1A_CHAT_LOG=0
        serve.log_chats()
        openai_compat.log.info("chat: a line that must not print")
        assert "must not print" not in capsys.readouterr().out
    finally:
        chat = logging.getLogger("d1a.chat"); chat.handlers, chat.propagate = before[0], before[1]; chat.setLevel(before[2])


def test_an_agents_next_step_sends_its_tool_calls_back_as_openai_strings():
    """OpenAI clients (Hermes, n8n) send an earlier tool call's arguments as a JSON string; Gemma 4's chat template takes
    only an object, so every step after a tool call failed with a 500. The request decodes them; arguments that are not
    a JSON object are refused with a 422."""
    from pydantic import ValidationError
    call = lambda args: {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": args}}]}
    history = lambda args: [{"role": "user", "content": "Run df -h /"}, call(args), {"role": "tool", "tool_call_id": "call_1", "content": "13Gi used"}]
    req = openai_compat.ChatRequest(messages=history('{"command": "df -h /"}'))
    assert req.messages[1]["tool_calls"][0]["function"]["arguments"] == {"command": "df -h /"}
    assert openai_compat.ChatRequest(messages=history({"command": "ls"})).messages[1]["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
    assert openai_compat.ChatRequest(messages=history("")).messages[1]["tool_calls"][0]["function"]["arguments"] == {}
    for bad in ("not json", "[1, 2]"):
        with pytest.raises(ValidationError, match="arguments"):
            openai_compat.ChatRequest(messages=history(bad))
    with TestClient(serve.app) as client:
        r = client.post("/v1/chat/completions", json={"messages": history("not json")})
    assert r.status_code == 422 and "arguments" in r.text


def test_an_empty_answer_is_logged_with_the_roles_before_it_never_their_text():
    """The d1a bot got 3 empty answers (0 completion tokens) in 23 Hermes steps; the log kept only counts, so their context
    was lost. last_roles names the last messages' roles, a tool-calling assistant marked, and nothing else."""
    history = [{"role": "system", "content": "secret system prompt"}, {"role": "user", "content": "check the disk"},
               {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "c", "content": "/dev/disk3s1s1 52%"}]
    assert openai_compat.last_roles(history) == "user > assistant(tool_calls) > tool"
    assert openai_compat.last_roles(history[:1]) == "system" and openai_compat.last_roles([{"content": "x"}]) == "other"
    forged = [{"role": "user\n2026-10-21 00:00:00 chat: forged line"}, {"role": ["user"]}, {"role": "my secret note"}]
    assert openai_compat.last_roles(forged) == "other > other > other"   # a client's role string never reaches the log as is


class WordTok:
    """A tokenizer stand-in: one token per word; the chat template joins the messages' text."""
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True):
        return " ".join(m.get("content") or "" for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


class GemmaTok(WordTok):
    """Gemma 4's chat template, the parts a tool turn meets: two assistant messages in a row share one model turn, a call
    is followed by its results, a message's text comes after both, and text after a result closes the turn."""
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True):
        out, last, open_turn = "", None, False
        talk = [m for m in messages if m["role"] != "tool"]
        for i, m in enumerate(talk):
            out += "" if m["role"] == last == "assistant" else f"<|turn>{'model' if m['role'] == 'assistant' else m['role']}\n"
            results = [r["content"] for r in messages if r["role"] == "tool" and r["tool_call_id"] in {c["id"] for c in m.get("tool_calls") or []}]
            out += f"<thought {m['reasoning_content']}>" if m.get("reasoning_content") else ""
            out += "".join(f"<call {c['function']['arguments']['city']}>" for c in m.get("tool_calls") or []) + "".join(f"<result {r}>" for r in results) + m["content"]
            open_turn = bool(results) and not m["content"] and m is talk[-1]
            joined = m["role"] == "assistant" and i + 1 < len(talk) and talk[i + 1]["role"] == "assistant"
            out, last = out + ("" if open_turn or joined else "<turn|>\n"), m["role"]
        return out + ("" if open_turn else "<|turn>model\n" if not (m.get("tool_calls") and results) else "")


def test_text_beside_a_tool_call_stays_before_the_call_and_the_turn_stays_open():
    """An agent's assistant message often has a sentence and a tool call. Gemma 4's template writes the sentence after the
    tool's result and ends the turn there, so the model could end at once: an empty answer."""
    call = lambda i, city: {"id": f"c{i}", "type": "function", "function": {"name": "weather", "arguments": json.dumps({"city": city})}}
    def prompt(*messages):
        req = openai_compat.ChatRequest(messages=[{"role": "user", "content": "Weather?"}, *messages])
        return GemmaTok().apply_chat_template(openai_compat.chat_messages(req)).split("Weather?<turn|>\n")[1]
    said = lambda text, *calls: {"role": "assistant", "content": text, "tool_calls": list(calls)}
    result = lambda i, text: {"role": "tool", "tool_call_id": f"c{i}", "content": text}
    assert prompt(said("I look it up.", call(1, "Osaka")), result(1, "18 C")) == "<|turn>model\nI look it up.<call Osaka><result 18 C>"
    assert prompt(said("First Osaka.", call(1, "Osaka")), result(1, "18 C"), said("Now Kobe.", call(2, "Kobe")), result(2, "17 C")) \
        == "<|turn>model\nFirst Osaka.<call Osaka><result 18 C>Now Kobe.<call Kobe><result 17 C>"
    assert prompt({**said("I look it up.", call(1, "Osaka")), "reasoning_content": "T"}, result(1, "18 C")) == "<|turn>model\n<thought T>I look it up.<call Osaka><result 18 C>"   # the thought once
    for nothing in (None, "", " \n", []):   # no text beside the call: the messages reach the template as they always did
        req = openai_compat.ChatRequest(messages=[said(nothing, call(1, "Osaka")), result(1, "18 C")])
        assert openai_compat.chat_messages(req) == [{**m, "content": openai_compat.text_of(m["content"])} for m in req.messages]


def test_a_prompt_past_the_models_context_is_refused_with_openais_error(tmp_path, monkeypatch):
    """A 237,592-token prompt held the model thread 16 minutes, 5 times (2026-10-21), while every other chat waited. A
    prompt whose tokens and asked-for completion exceed the context (config.json's max_position_embeddings) is refused
    before any prefill, with OpenAI's context_length_exceeded, which clients such as Hermes answer by compressing; both
    the plain and the streamed endpoint answer it with a 400 before any stream byte."""
    for d, cfg in (("gemma", {"text_config": {"max_position_embeddings": 131072}}), ("flat", {"max_position_embeddings": 4096}), ("none", {})):
        (tmp_path / d).mkdir(); (tmp_path / d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert [openai_compat.model_context(str(tmp_path / d)) for d in ("gemma", "flat", "none", "missing")] == [131072, 4096, None, None]
    req = lambda words, **kw: openai_compat.ChatRequest(messages=[{"role": "user", "content": " ".join(["w"] * words)}], **kw)
    assert openai_compat.check_context(WordTok(), req(90, max_tokens=10), 100) == 90           # exactly fits
    assert openai_compat.check_context(WordTok(), req(5000), None) == 5000                     # no context known: no limit
    with pytest.raises(openai_compat.ContextTooLong) as e:
        openai_compat.check_context(WordTok(), req(60), 100)                                   # 60 + the default 1024 > 100
    assert (e.value.prompt, e.value.completion, e.value.context) == (60, 1024, 100)
    body = e.value.body()["error"]
    assert body["code"] == "context_length_exceeded" and body["type"] == "invalid_request_error" and "maximum context length is 100 tokens" in body["message"]
    assert openai_compat.context_length(str(tmp_path / "gemma"), 32768) == 32768     # D1A_CHAT_CONTEXT caps below the model's
    assert openai_compat.context_length(str(tmp_path / "flat"), 200000) == 4096      # and never raises it
    assert openai_compat.context_length(str(tmp_path / "none"), 2048) == 2048 and openai_compat.context_length(str(tmp_path / "none")) is None
    monkeypatch.setattr(openai_compat, "context_length", lambda model_dir, cap=None: 100)
    monkeypatch.setattr(serve, "server_async", held(SimpleNamespace(loras=["one"]), tok=WordTok()))
    monkeypatch.setattr(openai_compat, "generate_chat", lambda *a, **k: pytest.fail("the model ran on a prompt past its context"))
    with TestClient(serve.app) as client:
        for stream in (False, True):
            r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": " ".join(["w"] * 200)}], "stream": stream})
            assert r.status_code == 400 and r.headers["content-type"].startswith("application/json")
            assert r.json()["error"]["code"] == "context_length_exceeded"


def test_d1a_chat_cache_mb_0_turns_the_chat_prompt_cache_off(monkeypatch):
    seen = []

    def fake_generate(model, tok, req, model_dir=None, model_name="d1a", on_text=None, between=None, cache=None, context=None):
        seen.append(cache)
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}]}
    monkeypatch.setattr(serve, "server_async", held(SimpleNamespace(loras=["one"]), chat_prompts=None))
    monkeypatch.setattr(serve, "CHAT_CACHE_MB", 0)
    monkeypatch.setattr(openai_compat, "generate_chat", fake_generate)
    with TestClient(serve.app) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and seen == [None]


@needs_mlx
def test_gemma_tool_calls_become_openai_tool_calls():
    text = 'Let me check.<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    head, calls = openai_compat.tool_calls_of(text)
    assert head == "Let me check." and len(calls) == 1
    assert calls[0]["type"] == "function" and calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert openai_compat.tool_calls_of("No tools needed.") == ("No tools needed.", [])


@needs_mlx
def test_a_tool_call_cut_off_by_max_tokens_leaves_no_markup_in_the_text():
    """#278: an answer that runs out of tokens inside a tool call came back as content holding the raw, half-written Gemma
    block. The client gets the text before it and no tool call (finish_reason is already "length"), so it can retry."""
    cut = 'Saving it now.<|tool_call>call:write_file{path:<|"|>/tmp/a.md<|"|>,content:<|"|>WHERE TO POINT'
    assert openai_compat.tool_calls_of(cut) == ("Saving it now.", [])
    head, calls = openai_compat.tool_calls_of('<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|><|tool_call>call:get_wea')
    assert head == "" and [c["function"]["name"] for c in calls] == ["get_weather"]   # the complete call survives, the cut one goes



def test_call_like_text_inside_a_cut_off_call_is_not_a_call():
    """Only a call that starts at a <|tool_call> marker is a call: a cut-off call whose string argument holds call-like text
    gives no call, as any cut-off call does."""
    cut = 'Saving it now.<|tool_call>call:write_file{path:<|"|>notes.md<|"|>,content:<|"|>The lookup syntax is call:lookup{id:7}'
    assert openai_compat.tool_calls_of(cut) == ("Saving it now.", [])


def test_a_complete_call_parses_and_call_like_text_outside_a_marker_does_not():
    head, calls = openai_compat.tool_calls_of('Use call:lookup{id:7} later.<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>')
    assert head == "Use call:lookup{id:7} later."
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [("get_weather", {"city": "Tokyo"})]

class StubLlama:
    def __init__(self): self.normalize = []

    def embed(self, text, normalize=False):
        self.normalize.append(normalize); return [0.6, 0.8]

    def tokenize(self, data): return list(data)


def test_embeddings_are_off_without_a_gguf_and_unit_length_with_one(monkeypatch):
    monkeypatch.setattr(serve, "EMBED_GGUF", None)
    with TestClient(serve.app) as client:
        assert client.post("/v1/embeddings", json={"input": "hi"}).status_code == 501
        monkeypatch.setattr(serve, "EMBED_GGUF", "/stub.gguf")
        embedder = openai_compat.Embedder("/stub.gguf", "text-embedding-nomic-embed-text-v1.5"); embedder.llm = StubLlama()
        serve.app.state.embedder = embedder
        try:
            r = client.post("/v1/embeddings", json={"input": ["a b", "c"], "model": "x", "dimensions": 768}).json()
        finally:
            serve.app.state.embedder = None
    assert r["object"] == "list" and [d["index"] for d in r["data"]] == [0, 1] and r["data"][0]["embedding"] == [0.6, 0.8]
    assert embedder.llm.normalize == [True, True]   # LM Studio served unit-length vectors; stored ones are compared by distance


def test_the_embedder_runs_every_layer_on_the_gpu(monkeypatch):
    """llama.cpp on the CPU (llama-cpp-python's default, n_gpu_layers=0) gives vectors ~0.99 cosine to the ones LM Studio
    stored with Metal; all layers offloaded gives the same vectors. Measured on the serving Mac (#274)."""
    made = {}
    class Llama(StubLlama):
        def __init__(self, **kw): super().__init__(); made.update(kw)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Llama))
    assert openai_compat.Embedder("/stub.gguf", "e").embed(["x"]) == [[0.6, 0.8]]
    assert made["n_gpu_layers"] == -1 and made["embedding"] is True


def test_embeddings_asked_for_in_base64_come_as_little_endian_float32(monkeypatch):
    """#282: the openai Node SDK (n8n's embeddings node) always sends encoding_format "base64" and decodes each embedding as
    base64 float32; a float list came out as 192 numbers instead of 768. Float, or no format, stays a list."""
    import base64, struct
    monkeypatch.setattr(serve, "EMBED_GGUF", "/stub.gguf")
    embedder = openai_compat.Embedder("/stub.gguf", "e"); embedder.llm = StubLlama()
    serve.app.state.embedder = embedder
    try:
        with TestClient(serve.app) as client:
            b64 = client.post("/v1/embeddings", json={"input": ["a", "b"], "encoding_format": "base64"}).json()["data"]
            flt = client.post("/v1/embeddings", json={"input": "a", "encoding_format": "float"}).json()["data"]
            none = client.post("/v1/embeddings", json={"input": "a"}).json()["data"]
    finally:
        serve.app.state.embedder = None
    decoded = [list(struct.unpack("<2f", base64.b64decode(d["embedding"]))) for d in b64]
    assert decoded == [pytest.approx([0.6, 0.8])] * 2 and flt[0]["embedding"] == none[0]["embedding"] == [0.6, 0.8]


def test_chat_stays_listed_while_the_model_is_unloaded(monkeypatch):
    """#280: with --idle-unload an idle server holds no model, and d1a-chat dropped out of /v1/models, so a client that picks
    its model from the list (n8n) could not find it. A chat-capable checkpoint lists it loaded or not; a merged one never."""
    monkeypatch.setattr(serve, "EMBED_GGUF", None)
    monkeypatch.setattr(serve.app.state, "models", SimpleNamespace(model=None, idle_s=600), raising=False)
    monkeypatch.setattr(serve.app.state, "card", {"description": "d"}, raising=False)
    for can_chat, listed in ((True, True), (False, False)):
        monkeypatch.setattr(serve.app.state, "chat", can_chat, raising=False)
        assert (serve.CHAT_NAME in [d["id"] for d in serve.models()["data"]]) is listed


def test_the_openai_model_list_rides_beside_the_typesafe_one(monkeypatch):
    monkeypatch.setattr(serve, "EMBED_GGUF", "/stub.gguf")
    serve.app.state.models, serve.app.state.card = SimpleNamespace(model=None, idle_s=0), {"description": "d"}
    body = serve.models()
    ids = [d["id"] for d in body["data"]]
    assert body["object"] == "list" and body["models"][0]["name"] in ids and serve.EMBED_NAME in ids
    assert all(m["description"] == "d" for m in body["models"])   # the TypeSafe listing the playground reads is unchanged
