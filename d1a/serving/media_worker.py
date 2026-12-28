"""Photos, voice clips and videos decoded and encoded in a process of its own (#460), so that a file that crashes the decoder,
hangs it or fills the memory costs its own request and never the text server's.

The server keeps a MediaWorker. Its process starts with the first media request, answers one at a time and ends after
`idle_s` seconds without one:

    worker = MediaWorker("export/media", "cpu", max_gb=4, timeout_s=30)
    ids, at, embeds = worker.encode(media)       # as MediaEncoder.encode; ValueError: the file is refused (a 422)

A process past its time or memory is killed, and that request raises MediaFailed (a 503); the next one starts a new process.
Both sides speak length-prefixed JSON and raw bytes, never pickle: a reply comes from a process that has read a stranger's file.
"""
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

MAX_SPAN = 2048            # tokens of one media span; the longest today, a 16-frame video, has about 1,300
MAX_HEADER = 1 << 20       # bytes of a message's JSON
KEEP_ENV = ("PATH", "HOME", "TMPDIR", "LANG", "LD_LIBRARY_PATH", "HF_HOME", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SYSTEMROOT")   # no keys or tokens


class MediaFailed(RuntimeError):
    """The media process stopped on this request, or answered nonsense."""


def send(stream, header, body=b""):
    raw = json.dumps({**header, "bytes": len(body)}).encode()
    stream.write(struct.pack(">I", len(raw)) + raw); stream.write(body); stream.flush()


def receive(stream, max_body):
    """-> (header, body), or None at the end of the stream. ValueError for a message that is cut short or too large."""
    def exactly(n):
        data = stream.read(n)
        if len(data) != n: raise ValueError(f"{len(data)} of {n} bytes")
        return data
    size = stream.read(4)
    if not size: return None
    if len(size) < 4 or (n := struct.unpack(">I", size)[0]) > MAX_HEADER: raise ValueError("not a message")
    header = json.loads(exactly(n))
    if not isinstance(header, dict) or type(header.get("bytes")) is not int or not 0 <= header["bytes"] <= max_body: raise ValueError("not a message")
    return header, exactly(header["bytes"])


def memory_gb(pid):
    """The process's memory, swapped-out pages included; infinite when a live process cannot be read, 0 when it is gone."""
    try:
        if sys.platform == "linux":
            lines = Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines()
            if any(line.startswith("State:") and line.split()[1] in "ZX" for line in lines): return 0   # ended, not yet waited for
            return sum(int(line.split()[1]) for line in lines if line.startswith(("VmRSS:", "VmSwap:"))) / 2**20 or math.inf
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout   # macOS: resident pages only
        return int(out or 0) / 2**20
    except (FileNotFoundError, ProcessLookupError): return 0
    except (OSError, ValueError): return math.inf


class MediaWorker:
    def __init__(self, folder, device="cpu", max_gb=4.0, timeout_s=30.0, start_s=120.0, idle_s=600.0, threads=4, width=None):
        """folder: the encoders (d1a.serving.media.export_media). max_gb, timeout_s: what one request may take. start_s: how long the
        process may take to load them. width: the text model's hidden size, which every soft token must have."""
        self.command = [sys.executable, "-m", "d1a.serving.media_worker", str(folder), str(device), str(max_gb)]
        self.max_gb, self.timeout_s, self.start_s, self.idle_s, self.threads, self.width = max_gb, timeout_s, start_s, idle_s, threads, width
        self.process, self.last, self.lock = None, 0.0, threading.Lock()   # one request at a time

    def encode(self, media):
        """MediaEncoder.encode in the process. ValueError: it refused the file. MediaFailed: it stopped, or was stopped."""
        import numpy as np
        with self.lock:
            if self.process is None or self.process.poll() is not None: self._start()
            header, body = self._ask({"type": media.type}, media.data.encode("ascii", "replace"), self.timeout_s)
            if "refused" in header: raise ValueError(str(header["refused"])[:500])
            try: return self._checked(header, np.frombuffer(body, "<f4"))
            except (KeyError, TypeError, ValueError) as e:
                self._kill(); raise MediaFailed(f"the media process answered nonsense: {e}") from e

    def _checked(self, header, values):
        import numpy as np
        ids, at, width = header["ids"], header["at"], header["width"]
        if not all(isinstance(v, list) and all(type(i) is int for i in v) for v in (ids, at)) or type(width) is not int: raise ValueError("types")
        if not 0 < len(at) <= len(ids) <= MAX_SPAN or not all(0 <= i < 2**31 for i in ids): raise ValueError("token ids")
        if at[0] < 0 or at[-1] >= len(ids) or any(a >= b for a, b in zip(at, at[1:])): raise ValueError("positions")
        if width != (self.width or width) or values.size != len(at) * width or not np.isfinite(values).all(): raise ValueError("soft tokens")
        return ids, at, values.reshape(len(at), width)

    def _start(self):
        root = str(Path(__file__).resolve().parents[2])   # this very package, whichever one the interpreter has installed
        env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ} | {"PYTHONPATH": root, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": str(self.threads)}
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self._ask(None, b"", self.start_s)   # its first message: the encoders are loaded
        if self.idle_s > 0: threading.Thread(target=self._end_when_idle, args=(self.process,), daemon=True).start()

    def _ask(self, header, body, seconds):
        """Send a request (header None: only listen) and wait for the answer, with the process's time and memory watched."""
        process, done, killed = self.process, threading.Event(), []

        def watch():
            end = time.monotonic() + seconds
            while not done.wait(0.05):
                if time.monotonic() > end: killed.append(f"took longer than {seconds:g} s")
                elif memory_gb(process.pid) > self.max_gb: killed.append(f"needed more than {self.max_gb:g} GB")
                if killed: return process.kill()
        watcher = threading.Thread(target=watch, daemon=True); watcher.start()
        try:
            if header is not None: send(process.stdin, header, body)
            answer = receive(process.stdout, MAX_SPAN * 16384 * 4)
            if answer is None: raise ValueError("it ended")
            self.last = time.monotonic()
            return answer
        except (OSError, ValueError) as e:
            done.set(); watcher.join(); self._kill()
            raise MediaFailed(f"the media process {killed[0] if killed else f'stopped: {e}'}") from e
        finally: done.set()

    def _end_when_idle(self, process):
        while process.poll() is None:
            time.sleep(min(5.0, self.idle_s))
            with self.lock:
                if self.process is process and time.monotonic() - self.last > self.idle_s: self._kill()

    def _kill(self):
        process, self.process = self.process, None
        if process is None: return
        process.kill(); process.wait()
        for stream in (process.stdin, process.stdout):
            try: stream.close()
            except OSError: pass   # bytes it never read

    def close(self):
        with self.lock: self._kill()


def main(folder, device, max_gb):
    """The process: one answer per request, until the server closes its input."""
    out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1)   # whatever a library prints goes to the log, not between the messages
    os.nice(10)
    if sys.platform == "linux":
        Path("/proc/self/oom_score_adj").write_text("1000", encoding="utf-8")   # short of memory, the kernel ends this process first
        if device == "cpu":   # behind the server's own watch, which looks 20 times a second: twice its limit. A GPU driver maps far more than it uses
            import resource
            resource.setrlimit(resource.RLIMIT_DATA, (int(2 * float(max_gb) * 2**30),) * 2)
    from d1a.serving.media import Media, MediaEncoder
    encoder = MediaEncoder(folder, device)
    send(out, {"ready": True})
    while (message := receive(sys.stdin.buffer, math.inf)) is not None:
        header, body = message
        try: ids, at, soft = encoder.encode(Media(type=header["type"], data=body.decode("ascii")))
        except ValueError as e: send(out, {"refused": str(e)}); continue
        send(out, {"ids": ids, "at": at, "width": int(soft.shape[1])}, soft.astype("<f4").tobytes())


if __name__ == "__main__":
    main(*sys.argv[1:])
