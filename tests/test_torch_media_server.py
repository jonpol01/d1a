"""The PyTorch server answers photos, voice and video with the text model it has loaded (#460, D1A_TORCH_MEDIA). A tiny random
model with encoders, the real HTTP app and the real media process: the answers are transformers' own, text goes on while a
file hangs, crashes or fills its process, and without the setting the server is what it was."""
import asyncio
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import torch

import tiny_media
from test_media_worker import STAND_IN

TEXT = {"state": "a cab", "questions": {"q": {"type": "noul", "instructions": "a"}, "c": {"type": "choice", "instructions": "b", "criteria": {"x": "a", "y": "b", "z": "c"}}}}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """-> (the run's folder, transformers' whole model): the committed tiny checkpoint, on a tiny base with encoders."""
    from d1a.backends.checkpoint import read_meta, write_meta
    base, out = tmp_path_factory.mktemp("base"), tmp_path_factory.mktemp("run") / "run"
    full = tiny_media.build(base)
    shutil.copytree("tests/golden/tiny-gemma4/checkpoint", out)
    meta = read_meta(str(out)); meta.base = str(base); write_meta(str(out), meta)
    return out, base, full


@pytest.fixture
def served(run, monkeypatch):
    """-> start(**settings of d1a.serving.serve) -> (its URL, its Server)."""
    import uvicorn
    from d1a.backends.checkpoint import Checkpoint, LoadOptions
    from d1a.serving import serve
    from d1a.serving.media import OnDemand
    open_, webs = [], []

    def start(**settings):
        for k, v in settings.items(): monkeypatch.setattr(serve, k, v)
        checkpoint = Checkpoint(str(run[0]))
        tok, model = checkpoint.load("cpu", LoadOptions(dtype=torch.float32, backend="torch"))
        s = serve.Server(checkpoint, tok, model, "cpu"); open_.append(s)
        serve.app.state.models, serve.app.state.card = OnDemand(lambda: s, 0, "cpu"), serve.card(s)
        web = uvicorn.Server(uvicorn.Config(serve.app, host="127.0.0.1", port=0, log_level="warning"))
        thread = threading.Thread(target=web.run, daemon=True); thread.start(); webs.append((web, thread))
        while not web.started: assert thread.is_alive(); time.sleep(0.01)
        return "http://127.0.0.1:%d" % web.servers[0].sockets[0].getsockname()[1], s
    yield start
    for web, thread in webs: web.should_exit = True; thread.join(30)
    for s in open_: s.close()


def post(url, path, body):
    return httpx.post(url + path, json=body, timeout=60)


def with_file(kind, raw=None, **more):
    return {**TEXT, **more, "media": tiny_media.media(kind, raw).model_dump()}


def test_answers_match_the_media_server(run, served):
    """The same answers as d1a.serving.media, which loads the whole model a second time, for each kind of file; ask_if too."""
    from transformers import AutoModelForImageTextToText
    from d1a.serving.media import TOWERS, MediaModel, MediaRequest
    url, _ = served(TORCH_MEDIA=str(run[1] / "media"))
    beside = MediaModel(str(run[0]), "cpu", torch.float32)
    whole = AutoModelForImageTextToText.from_pretrained(run[1], dtype=torch.bfloat16).model   # the encoders run in bf16 on both sides
    for part in TOWERS: setattr(beside.model, part, getattr(whole, part))
    text = post(url, "/v1/systemone", TEXT).json()["answers"]
    asked = {**TEXT["questions"], "then": {"type": "noul", "instructions": "c", "ask_if": {"q": False}}}
    for kind in tiny_media.FILES:
        for body in (with_file(kind), with_file(kind, questions=asked)):
            r = post(url, "/v1/systemone/media", body); assert r.status_code == 200, r.text
            want = beside.answer(MediaRequest.model_validate(body))
            got, want = json.loads(json.dumps(r.json()["answers"])), json.loads(json.dumps(want["answers"]))
            assert got.keys() == want.keys() == body["questions"].keys()
            assert close(got, want), (kind, got, want)
            assert not close({k: got[k] for k in text}, text)   # the file counts
    assert post(url, "/v1/systemone", TEXT).json()["answers"] == text


def close(a, b, by=1.1e-4):
    if isinstance(a, dict): return a.keys() == b.keys() and all(close(a[k], b[k], by) for k in a)
    if isinstance(a, float): return abs(a - b) <= by
    return a == b


@pytest.mark.parametrize("what", ["hang", "crash", "memory"])
def test_text_goes_on_whatever_a_file_does(run, served, monkeypatch, what):
    from d1a.serving import media_worker, serve
    class Worker(media_worker.MediaWorker):
        def __init__(self, folder, **kw):
            super().__init__(folder, max_gb=0.5, timeout_s=3, **kw); self.command = [sys.executable, "-c", STAND_IN]
    monkeypatch.setattr(serve, "MediaWorker", Worker)
    url, s = served(TORCH_MEDIA="unused")
    alone = post(url, "/v1/systemone", TEXT).json()["answers"]
    got = {}
    # the stand-in reads the file's text as its orders; Media.data takes any string
    bad = threading.Thread(target=lambda: got.update(r=post(url, "/v1/systemone/media", {**TEXT, "media": {"type": "image", "data": what}})))
    bad.start(); times = []
    while bad.is_alive():
        t = time.perf_counter(); r = post(url, "/v1/systemone", TEXT); times.append(time.perf_counter() - t)
        assert r.status_code == 200 and r.json()["answers"] == alone
    assert got["r"].status_code == 503 and "media process" in got["r"].text
    assert len(times) >= 3 and max(times) < 0.5
    assert s.media.process is None   # ended, and its memory with it


def test_waiting_text_goes_between_the_pieces_of_a_media_pass(run, served, monkeypatch):
    """However long the state and the questions about a file are, no pass takes more tokens than a piece, and the decisions
    that arrive meanwhile are answered after the piece that runs. The answers are those of whole passes."""
    from d1a.core.api import SystemOneRequest, to_record
    from d1a.serving import serve
    url, s = served(TORCH_MEDIA=str(run[1] / "media"))
    many = {f"q{i}": {"type": "noul", "instructions": "a b c " * (i % 3 + 1)} for i in range(9)}
    body = with_file("image", state="a b c " * 60, questions=many)
    whole = post(url, "/v1/systemone/media", body).json()["answers"]
    monkeypatch.setattr(serve, "MEDIA_PIECE", 50)
    rec, _ = to_record(SystemOneRequest.model_validate(TEXT)); order, waiting, inside = [], [], [False]
    lm, batch = s.model.lm.forward, s.model.probs_batch

    def text(*a):
        inside[0] = True; order.append("text")
        try: return batch(*a)
        finally: inside[0] = False

    def media(*a, **kw):
        if not inside[0]: order.append(kw["position_ids"].shape[1]); waiting.append(s.submit(rec))
        return lm(*a, **kw)
    monkeypatch.setattr(s.model, "probs_batch", text); monkeypatch.setattr(s.model.lm, "forward", media)
    r = post(url, "/v1/systemone/media", body); assert r.status_code == 200, r.text
    assert close(r.json()["answers"], whole) and [w.result(5)[0] for w in waiting]
    pieces = [x for x in order if x != "text"]
    assert len(pieces) > 9 and max(pieces) <= 50
    assert order[:2 * len(pieces) - 1:2] == pieces and set(order[1::2]) == {"text"}   # a piece, the text that came during it, a piece, ...


def test_refusals(run, served):
    from d1a.serving import serve
    url, s = served(TORCH_MEDIA=str(run[1] / "media"))
    assert post(url, "/v1/systemone/media", with_file("image", b"not a picture")).status_code == 422
    r = post(url, "/v1/systemone/media", with_file("image", state="a b " * serve.MEDIA_MAX_STATE)); assert r.status_code == 422, r.text
    r = post(url, "/v1/systemone/media", with_file("image", questions={"q": {"type": "noul", "instructions": "a b " * serve.MEDIA_MAX_QUESTION}})); assert r.status_code == 422 and "question 1 has" in r.text
    async def many():
        async with httpx.AsyncClient(timeout=60) as c: return await asyncio.gather(*(c.post(url + "/v1/systemone/media", json=with_file("image")) for _ in range(serve.MEDIA_WAITING + 4)))
    codes = [r.status_code for r in asyncio.run(many())]
    assert codes.count(200) == serve.MEDIA_WAITING and codes.count(503) == 4 and s.media_held == 0


def test_short_of_memory_it_pauses(run, served):
    url, s = served(TORCH_MEDIA=str(run[1] / "media"), TORCH_MEDIA_NEEDS_GB=1e6)
    r = post(url, "/v1/systemone/media", with_file("image"))
    assert r.status_code == 503 and r.json()["paused"] is True and s.media is None
    assert post(url, "/v1/systemone", TEXT).status_code == 200


def test_without_the_setting_nothing_changes(served):
    url, s = served()
    r = post(url, "/v1/systemone/media", with_file("image"))
    assert r.status_code == 501 and "use python -m d1a.serving.media" in r.text and s.media is None and s.media_jobs.empty()
