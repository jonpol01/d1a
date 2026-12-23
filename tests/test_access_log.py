"""uvicorn's access line names the request's use case (#456): d1a.serving.serve.log_config on a real uvicorn server, with a
stand-in for the model."""
import io
import re
import sys
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from http import HTTPStatus
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import HTTPException

from d1a.serving import serve

QUESTIONS = {"ok": {"type": "noul", "instructions": "Is it fine?"}}
CHOICE = {"side": {"type": "choice", "criteria": {"left": "go left", "right": "go right"}}}


class Model:
    """A Server whose every answer is `outcome`: an exception to raise."""
    outcome = HTTPException(503, "no model in this test")

    def answer(self, *a, **k): raise self.outcome
    async def answer_async(self, *a, **k): raise self.outcome
    async def answer_media_async(self, *a, **k): raise self.outcome


@pytest.fixture
def access(monkeypatch):
    """(client, lines): a client on one kept-alive connection, and lines(), the access lines without the client's address."""
    @asynccontextmanager
    async def server_async(): yield Model()
    @contextmanager
    def server(): yield Model()
    monkeypatch.setattr(serve, "server_async", server_async)
    monkeypatch.setattr(serve, "server", server)
    config, out = serve.log_config(), io.StringIO()
    for handler in config["handlers"].values(): handler["stream"] = io.StringIO()
    config["handlers"]["access"]["stream"] = out
    web = uvicorn.Server(uvicorn.Config(serve.app, host="127.0.0.1", port=0, log_config=config, use_colors=False))
    thread = threading.Thread(target=web.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not web.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the test server did not start"
        time.sleep(0.01)

    def lines():
        """Each line whole, so one that broke in two, or a missing one, shows."""
        return [re.sub(r"^INFO: +127\.0\.0\.1:\d+ - ", "", line) for line in out.getvalue().split("\n")[:-1]]
    try:
        with httpx.Client(base_url="http://127.0.0.1:%d" % web.servers[0].sockets[0].getsockname()[1]) as client:
            yield client, lines
    finally:
        web.should_exit = True
        thread.join(timeout=30)


@pytest.mark.parametrize("path, body", [
    ("/v1/systemone", {"state": "s", "questions": QUESTIONS, "use_case": "routing"}),
    ("/v1/systemone/media", {"state": "s", "questions": QUESTIONS, "use_case": "routing", "media": {"type": "image", "data": ""}}),
    ("/v1/systemone/separate", {"state": "s", "questions": QUESTIONS, "use_case": "routing"}),
    ("/v1/systemone/permute", {"request": {"state": "s", "questions": CHOICE, "use_case": "routing"}, "question": "side"}),
])
def test_the_access_line_ends_with_the_use_case(access, path, body):
    client, lines = access
    assert client.post(path, json=body).status_code == 503
    assert lines() == [f'"POST {path} HTTP/1.1" 503 Service Unavailable use_case="routing"']


def test_a_request_without_a_use_case_keeps_uvicorns_line(access):
    """Right after a named request on the same connection too: a name never carries over."""
    client, lines = access
    client.post("/v1/systemone", json={"state": "s", "questions": QUESTIONS, "use_case": "game"})
    client.post("/v1/systemone", json={"state": "s", "questions": QUESTIONS})
    client.post("/v1/systemone", json={"state": "s", "questions": QUESTIONS, "use_case": " "})
    client.post("/v1/systemone", json={"use_case": "refused, never parsed"})
    client.get("/nowhere")
    unavailable = '"POST /v1/systemone HTTP/1.1" 503 Service Unavailable'
    assert lines() == [unavailable + ' use_case="game"', unavailable, unavailable,
                       f'"POST /v1/systemone HTTP/1.1" 422 {HTTPStatus(422).phrase}', '"GET /nowhere HTTP/1.1" 404 Not Found']


def test_a_use_case_cannot_forge_a_line_or_colour_the_terminal(access):
    client, lines = access
    name = 'x"\nINFO: 127.0.0.1:1 - "GET / HTTP/1.1" 200\x1b[31m\x7f\u202e'
    client.post("/v1/systemone", json={"state": "s", "questions": QUESTIONS, "use_case": name})
    (line,) = lines()
    assert line.endswith(r'use_case="x\"\nINFO: 127.0.0.1:1 - \"GET / HTTP/1.1\" 200\u001b[31m\u007f\u202e"')


def test_a_failed_request_is_named_too(access, monkeypatch):
    client, lines = access
    monkeypatch.setattr(Model, "outcome", RuntimeError("the model failed"))
    assert client.post("/v1/systemone", json={"state": "s", "questions": QUESTIONS, "use_case": "game"}).status_code == 500
    assert lines() == ['"POST /v1/systemone HTTP/1.1" 500 Internal Server Error use_case="game"']


def test_the_server_command_logs_with_this_config(monkeypatch):
    """serve.main, on the committed tiny checkpoint, up to the uvicorn.run call it ends with."""
    ran = {}
    monkeypatch.chdir(Path(__file__).resolve().parents[1])   # the checkpoint names its base by a path relative to the repo
    monkeypatch.setattr(sys, "argv", ["serve", "--run", "tests/golden/tiny-gemma4/checkpoint", "--device", "cpu"])
    monkeypatch.setattr(serve, "CHAT_LOG", False)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: ran.update(kw))
    try:
        serve.main()
    finally:
        with serve.app.state.models.use() as s: s.close()
        del serve.app.state.models, serve.app.state.card
    assert ran["log_config"]["formatters"]["access"]["fmt"].endswith("%(status_code)s%(use_case)s")
