"""The media server's --load-needs-gb: a request that would load the model while memory is short is refused at once."""
import threading
import pytest
from fastapi.testclient import TestClient
from d1a.serving import media

ASK = {"questions": {"q": {"type": "noul", "instructions": "Is the parcel damaged?"}}, "media": {"type": "image", "data": ""}}


class Model:
    def answer(self, req): return {"answers": {"q": {"type": "noul", "noul": 0.9}}}


@pytest.fixture
def server(monkeypatch):
    """-> (client, the memory available now, the loads so far, the OnDemand)."""
    free, loads = [60.0], []
    monkeypatch.setattr(media, "available_gb", lambda: free[0])
    od = media.OnDemand(media.with_room(lambda: loads.append(1) or Model(), 50), idle_s=60, device="cpu")
    monkeypatch.setattr(media.app.state, "models", od, raising=False)
    return TestClient(media.app), free, loads, od


def test_short_of_memory_it_refuses_without_loading_and_recovers(server):
    client, free, loads, od = server
    free[0] = 49.9
    r = client.post("/v1/systemone/media", json=ASK)
    assert r.status_code == 503 and r.json()["paused"] is True and r.headers["retry-after"] == "600"   # the playground reads "paused"
    assert not loads and od.model is None and od.busy == 0
    free[0] = 50.0
    assert client.post("/v1/systemone/media", json=ASK).status_code == 200 and len(loads) == 1


def test_a_loaded_model_answers_however_little_is_left(server):
    client, free, loads, _ = server
    assert client.post("/v1/systemone/media", json=ASK).status_code == 200
    free[0] = 1.0
    assert client.post("/v1/systemone/media", json=ASK).status_code == 200 and len(loads) == 1


def test_a_request_that_waits_for_a_load_is_answered_not_refused(monkeypatch):
    # the load itself takes the memory: whoever arrives meanwhile waits for it, and finds a loaded model
    free, started, go, got = [60.0], threading.Event(), threading.Event(), []
    monkeypatch.setattr(media, "available_gb", lambda: free[0])

    def load():
        free[0] = 5.0; started.set(); go.wait(10); return Model()
    od = media.OnDemand(media.with_room(load, 50), idle_s=60, device="cpu")

    def ask():
        with od.use() as m: got.append(m)
    threads = [threading.Thread(target=ask) for _ in range(3)]
    threads[0].start(); started.wait(10)
    for t in threads[1:]: t.start()
    go.set()
    for t in threads: t.join(10)
    assert len(got) == 3 and len(set(map(id, got))) == 1


def test_unknown_memory_refuses_and_zero_leaves_loading_as_it_was(monkeypatch):
    monkeypatch.setattr(media, "available_gb", lambda: None)
    with pytest.raises(media.LowMemory): media.with_room(Model, 50)()
    assert media.with_room(Model, 0) is Model


def test_available_gb_reads_mem_available_and_nothing_else(tmp_path):
    f = tmp_path / "meminfo"; f.write_text("MemTotal:       125829120 kB\nMemFree:         1048576 kB\nMemAvailable:   36700160 kB\n", encoding="utf-8")
    assert media.available_gb(f) == 35.0 and media.available_gb(tmp_path / "none") is None


def test_the_flag_reaches_the_loader_and_needs_a_system_that_can_tell(monkeypatch, capsys):
    import uvicorn
    monkeypatch.setattr(media, "Checkpoint", lambda run: object())
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr("sys.argv", ["media", "--device", "cpu", "--idle-unload", "0", "--load-needs-gb", "50"])
    monkeypatch.setattr(media, "MediaModel", lambda run, dev: pytest.fail("loaded"))
    for name in ("models", "checkpoint"): monkeypatch.setattr(media.app.state, name, None, raising=False)
    monkeypatch.setattr(media, "available_gb", lambda: None)
    with pytest.raises(SystemExit): media.main()
    assert "--load-needs-gb" in capsys.readouterr().err
    monkeypatch.setattr(media, "available_gb", lambda: 64.0)
    media.main()
    with pytest.raises(pytest.fail.Exception, match="loaded"): media.app.state.models.load()
    monkeypatch.setattr(media, "available_gb", lambda: 49.0)
    with pytest.raises(media.LowMemory): media.app.state.models.load()
