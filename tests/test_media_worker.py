"""The media process (d1a.serving.media_worker) with a stand-in for the encoders: whatever a file does to it, the server gets an
answer or an error for that one request, within its time and memory, and the next request works again."""
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from d1a.serving.media_worker import MediaFailed, MediaWorker, memory_gb

STAND_IN = '''
import os, sys, time, struct
from d1a.serving.media_worker import receive, send
out = os.fdopen(os.dup(1), "wb"); send(out, {"ready": True})
while (m := receive(sys.stdin.buffer, 1 << 30)) is not None:
    what = m[1].decode()
    if what == "crash": os.abort()
    if what == "hang": time.sleep(600)
    if what == "memory":
        kept = []
        while True: kept.append(bytearray(os.urandom(1 << 20) * 64)); time.sleep(0.01)
    if what == "refuse": send(out, {"refused": "cannot decode the image"}); continue
    if what == "noise": out.write(b"Warning: something\\n" * 9); out.flush(); continue
    if what == "short": out.write(struct.pack(">I", 500) + b"{"); out.flush(); os._exit(0)
    good = {"ids": [9, 5, 5, 9], "at": [1, 2], "width": 3}
    soft = struct.pack("<6f", *range(6))
    if what == "nan": soft = struct.pack("<6f", *[float("nan")] * 6)
    if what == "outside": good["at"] = [1, 7]
    if what == "narrow": good["width"] = 2; soft = soft[:16]
    if what == "env": good["ids"] = [len([k for k in os.environ if "KEY" in k or "TOKEN" in k]), 5, 5, 9]
    send(out, good, soft)
'''
ask = lambda worker, what: worker.encode(SimpleNamespace(type="image", data=what))


@pytest.fixture
def worker():
    w = MediaWorker("unused", max_gb=0.5, timeout_s=3, start_s=30, width=3)
    w.command = [sys.executable, "-c", STAND_IN]
    yield w
    w.close()


def good(worker, what="photo"):
    ids, at, soft = ask(worker, what)
    assert (ids[1:], at) == ([5, 5, 9], [1, 2]) and np.array_equal(soft, np.arange(6, dtype="float32").reshape(2, 3))
    return ids


@pytest.mark.parametrize("what,reason", [("crash", "stopped"), ("hang", "longer than 3 s"), ("memory", "more than 0.5 GB"), ("noise", "stopped"), ("short", "stopped"),
                                         ("nan", "nonsense"), ("outside", "nonsense"), ("narrow", "nonsense")])
def test_a_bad_file_costs_its_own_request_only(worker, what, reason):
    good(worker); first = worker.process
    ticks, stop = [], threading.Event()
    def text():   # the server's other work, meanwhile
        while not stop.wait(0.01): ticks.append(time.monotonic())
    beside = threading.Thread(target=text); beside.start(); start = time.monotonic()
    with pytest.raises(MediaFailed, match=reason): ask(worker, what)
    took = time.monotonic() - start; stop.set(); beside.join()
    assert took < 5 and max(np.diff(ticks), default=0) < 0.5   # it went on all the while
    assert first.poll() is not None   # the process is gone, and with it its memory
    good(worker); assert worker.process.pid != first.pid


def test_a_refused_file_keeps_the_process(worker):
    good(worker); pid = worker.process.pid
    with pytest.raises(ValueError, match="cannot decode the image"): ask(worker, "refuse")
    good(worker); assert worker.process.pid == pid


def test_the_process_sees_no_keys_and_ends_with_the_server_or_when_idle(worker, monkeypatch):
    monkeypatch.setenv("D1A_API_KEY", "x"); monkeypatch.setenv("HF_TOKEN", "x")
    assert good(worker, "env")[0] == 0
    process = worker.process; process.stdin.close()   # what the server's end leaves behind
    assert process.wait(10) == 0
    worker.idle_s = 0.2; good(worker); process = worker.process
    assert process.wait(10) is not None and process.poll() is not None
    good(worker)


def test_memory_is_read_for_a_live_process_and_zero_once_it_is_gone(worker):
    good(worker); process = worker.process
    assert 0.001 < memory_gb(process.pid) < 1
    worker.close(); assert memory_gb(process.pid) == 0


def test_the_real_process_gives_the_encoders_own_tokens(tmp_path):
    """Its own program on a tiny random model's encoders: the same bits as MediaEncoder in this process, for each kind of file,
    and a file that does not decode is refused without ending it."""
    import tiny_media
    from d1a.serving.media import MediaEncoder
    tiny_media.build(tmp_path)
    here, worker = MediaEncoder(str(tmp_path / "media"), "cpu"), MediaWorker(tmp_path / "media", "cpu", width=32)
    try:
        for kind in tiny_media.FILES:
            media = tiny_media.media(kind)
            (ids, at, soft), (ids2, at2, soft2) = here.encode(media), worker.encode(media)
            assert ids == ids2 and at == at2 and len(at) > 20 and np.array_equal(soft, soft2)
        pid = worker.process.pid
        for raw in (b"not a picture", tiny_media.photo()[:200]):
            with pytest.raises(ValueError, match="image"): worker.encode(tiny_media.media("image", raw))
        assert worker.process.pid == pid
    finally: worker.close()
