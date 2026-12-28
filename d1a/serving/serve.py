# Modified from Kev (https://github.com/jaredpalmer/kev), Copyright 2026 Jared Palmer, Apache-2.0.
# Changes for D1A Copyright 2026 John Soliva: package renamed kev -> d1a (imports, module paths, KEV_* -> D1A_* environment variables); lists only d1a-latest and answers any model name; model cards name D1A; serves MLX export folders; --device with a GPU usability probe; a startup self-check of the readout and a warning when serving an uncalibrated checkpoint; recent batch latency in /v1/models; a 75 s keep-alive for proxies in front of it; --idle-unload; photos and voice clips through the same model (POST /v1/systemone/media); prefix cache keyed by state ids only (option isolation removed); self-learning hooks (decision log, POST /v1/feedback, outcome calibrator, the x-d1a-decision-log: off and x-d1a-replay-of request headers); GET /metrics; PrefixCache.make_room ported from later upstream Kev (1d77363); CORS only for the origins in D1A_CORS_ORIGINS, and POST /v1/feedback only for a logged decision (#320), never a replay (#399); chat routes in front of /v1/chat/completions (D1A_ROUTES, #419).
"""FastAPI sidecar for the playground: loads one checkpoint, exposes prefill-only decisions.

Run: uv run --extra serve python -m d1a.serving.serve --run runs/d1a --port 8008

OpenAI-compatible too (#274, d1a.serving.openai_compat): POST /v1/chat/completions answers with the model's adapter switched
off (an export made with --unmerged on an instruction-tuned base), POST /v1/embeddings from D1A_EMBED_GGUF, and /v1/models
also lists them in OpenAI form (the chat model whenever the checkpoint can chat, loaded or not: #280).

TypeSafe-compatible: POST /v1/systemone, GET /v1/models, the `x-typesafe-request-id` response header, and bearer auth
when D1A_API_KEY is set (unset = open server, the local default). Demo extras: POST /v1/systemone/permute (one Choice
under several option orders) and POST /v1/systemone/separate (each question in its own pass, for the packed-vs-separate
comparison), self-learning (D1A_FEEDBACK_LOG=<path>: every answer gets a decision_id and is logged, unless its request sends
`x-d1a-decision-log: off` (demo and test traffic, which no outcome will ever follow), POST /v1/feedback
{decision_id, labels} records what actually happened; D1A_OUTCOME_CALIBRATOR=<file>: yes/no and choice answers recalibrated by d1a.learning.feedback's
calibrator, re-read when the file changes), POST /v1/systemone/media (a /v1/systemone request plus a photo, voice clip or video, d1a.serving.media.MediaRequest,
answered by the same model: an MLX export with its media/ folder, scripts/export_mlx.py --media).

A request may name its use case ("use_case": "routing", d1a.core.api.SystemOneRequest): when the checkpoint carries a
temperature for it (d1a.training.calibrate --use-case; GET /v1/models lists them under use_case_temperatures), that
request's probabilities are read at it; otherwise, and for a request without one, at the checkpoint's temperature. Each
request in a batch keeps its own, and the prefix cache holds states only, so cached requests are read at theirs too.
The self-learning settings file (D1A_LEARNING, d1a.learning.settings) is re-read when it changes: its learned flags (#237)
are served beside the answers, and its decode rules (#252, d1a.learning.rules) change the served choice of requests that
send the rule's use case (the answer then carries "rule"); the log keeps the model's own answers either way.

--idle-unload N drops the model (and the media encoders) after N seconds without a request and loads it again on the
next one; GET /v1/models answers either way without loading it, and so does GET /metrics (Prometheus text: loaded, requests,
batches, queue depth, batch latency, prefix cache, memory). D1A_PREFIX_CACHE / D1A_PREFIX_MIN_TOKENS / D1A_PREFIX_MAX_TOKENS size the state-prefix cache; D1A_DATE_FACTS=1 opts into the
date preprocessing (api.with_date_facts), and D1A_JA_DATES=1 into rewriting Japanese dates as "Month D, YYYY" (core.ja_dates,
#410; a request's "ja_dates" overrides it). D1A_ROUTES=<file> routes each chat to the model that should answer it: a pull-request
review to a review service, a hard request to a larger model, the rest to D1A (d1a.serving.routes, #419). Backend and precision follow LoadOptions (D1A_BACKEND, D1A_DTYPE, ...): on Apple
Silicon the hybrid Qwen3.5 checkpoints run on MLX by default, elsewhere on torch in bf16.
"""
import argparse, asyncio, atexit, base64, copy, hashlib, hmac, json, logging, math, os, queue, random, re, subprocess, sys, threading, time, traceback, uuid
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from d1a.core.settings import get as setting
from collections import Counter, deque
from concurrent.futures import Future
import torch
from dataclasses import dataclass, field, replace
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from d1a.core.api import SystemOneRequest, answer_in_passes, conditional, in_request_order, render, to_record, to_answers, output_tokens, with_date_facts
from d1a.core.ja_dates import with_ja_dates
from d1a.backends.checkpoint import EXPORT_CONFIG, Checkpoint, LoadOptions, base_dir, fused_available, is_hub_id
from d1a.backends.device import allocated_bytes, default_device, empty_cache, out_of_memory, sync
from d1a.learning.feedback import FeedbackLog, OutcomeCalibrator, load_rewrite
from d1a.learning import flags, rules
from d1a.serving import openai_compat, routes
from d1a.agents import presets
from d1a.serving.media import MEDIA_DIR, PAUSED, LowMemory, MediaEncoder, MediaRequest, OnDemand, available_gb, with_media
from d1a.serving.media_worker import MediaFailed, MediaWorker
from d1a.core.encoding import SERVE_MAX_BRANCH, SERVE_MAX_STATE, layout

PREFIX_CACHE_SIZE = int(setting("D1A_PREFIX_CACHE"))          # states kept (KV + DeltaNet states); 0 disables
PREFIX_MIN_TOKENS = setting("D1A_PREFIX_MIN_TOKENS")               # states shorter than this are not cached; default = the model's prefix_min_tokens (0 for hybrid backbones and MLX, 384 for attention-only torch models)
PREFIX_MAX_TOKENS = int(setting("D1A_PREFIX_MAX_TOKENS"))  # state tokens the cache holds in all (least recently used evicted first); a longer state is not cached.
                                                                         # One 64k state (Kev-27B: ~1.3 GB of keys, values and DeltaNet states), or four 16k ones, not four 64k ones
DATE_FACTS = setting("D1A_DATE_FACTS") == "1"
JA_DATES = setting("D1A_JA_DATES") == "1"                           # rewrite Japanese dates as "Month D, YYYY" (#410); a request's ja_dates overrides it
FEEDBACK_LOG = setting("D1A_FEEDBACK_LOG")                         # set = log every decision (d1a.learning.feedback) and accept outcomes at POST /v1/feedback
OUTCOME_CALIBRATOR = setting("D1A_OUTCOME_CALIBRATOR")             # set = apply this d1a.learning.feedback calibrator to yes/no and choice answers, reloaded when the file changes
CHAT_LOG = setting("D1A_CHAT_LOG") == "1"                           # print a line per chat (log_chats); counts and time, never text
CHAT_CONTEXT = int(setting("D1A_CHAT_CONTEXT") or 0) or None       # a chat's prompt + completion cap below the model's context; unset: the model's
CHAT_CACHE_MB = int(setting("D1A_CHAT_CACHE_MB"))                   # the chat prompt cache's budget (openai_compat.PromptCache); 0 disables
CHAT_NAME = setting("D1A_CHAT_NAME")                                # the model id /v1/chat/completions answers as (#274)
ROUTES_FILE = setting("D1A_ROUTES")                                 # set = route chats to other models (d1a.serving.routes, #419); needs D1A_API_KEY
EMBED_GGUF, EMBED_NAME = setting("D1A_EMBED_GGUF"), setting("D1A_EMBED_NAME")   # /v1/embeddings: a GGUF embedder via llama.cpp; unset = off
API_KEY = setting("D1A_API_KEY")                                  # unset = open server; set = require Authorization: Bearer <key>, as the TypeSafe clients always send
CORS_ORIGINS = [o.strip() for o in setting("D1A_CORS_ORIGINS").split(",") if o.strip()]   # web origins a browser may call from ("*": any); none by default, so another site open in a browser here cannot (#320)
TORCH_MEDIA = setting("D1A_TORCH_MEDIA")                             # set = a PyTorch model answers photos, voice and video too (#460): the media/ folder scripts/export_mlx.py --media-only wrote
TORCH_MEDIA_NEEDS_GB = float(setting("D1A_TORCH_MEDIA_NEEDS_GB"))    # refuse them (503) while less memory than this is available; 0: never
MEDIA_MAX_STATE = 2048                                               # tokens of text beside a photo, clip or video there
MEDIA_MAX_QUESTION = 1024                                            # tokens of one question about it; it runs in one pass, which decisions wait for
MEDIA_PIECE = 512                                                    # tokens a pass of it takes at a time, with the waiting decisions in between: 0.15-0.3 s on D1A-E4B (bf16, DGX-class GPU)
MEDIA_WAITING = 8                                                    # media requests held at once there, the one being answered included; each may hold a 43 MB body
MAX_BATCH = 64                                                           # requests the model thread takes at once (d1a.backends.cuda_graphs splits them to fit its buffers)
KEEP_ALIVE_S = 75                                                        # idle keep-alive; above Node's pooled-socket reuse window, so a proxy (the playground's Next.js rewrite) never reuses a socket uvicorn just closed (ECONNRESET, #42); uvicorn's default is 5
MODEL_NAMES = ("d1a-latest",)   # what /v1/models lists; any model name is answered, so a client that sends another name (the TypeSafe SDK default, say) still works


@dataclass
class PrefixCache:
    """State prefixes kept across requests, least recently used first: state token ids -> prefix.
    At most `size` states and `max_tokens` state tokens in all; states shorter than min_tokens or longer than max_tokens
    are not cached. A batch keeps (copies) only the new states that will still be here after it, its last distinct ones
    within both bounds: the rest would be evicted by the batch itself."""
    size: int
    min_tokens: int
    max_tokens: int = PREFIX_MAX_TOKENS
    entries: dict = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    oom_retries: int = 0   # batches that ran out of device memory with states cached, dropped them and ran again (Server._run)

    def plan(self, encs):
        """-> (key per request, None when its state is not cached; its cached prefix or None; whether to keep a new one)."""
        lengths = [enc["seg"].count(0) for enc in encs]
        keys = [tuple(enc["ids"][:n]) if self.size and self.min_tokens <= n <= self.max_tokens and enc.get("media") is None and not enc.get("uncached") else None   # media: same placeholder ids for different photos
                for enc, n in zip(encs, lengths)]
        survivors, tokens = set(), 0
        for key in dict.fromkeys(k for k in reversed(keys) if k is not None):   # most recent first, as store() keeps them
            if len(survivors) == self.size or tokens + len(key) > self.max_tokens: break
            survivors.add(key); tokens += len(key)
        return keys, [self.entries.get(k) if k is not None else None for k in keys], [k in survivors for k in keys]

    def over(self, keys):
        """Whether these states exceed either bound: more than `size` of them, or more than `max_tokens` state tokens."""
        return len(keys) > self.size or sum(len(k) for k in keys) > self.max_tokens

    def make_room(self, keys, cached, keep):
        """Drop now, before the batch runs, the entries this batch's store() will evict anyway, so an old state does not
        stay resident through the passes of the new one that replaces it (Kev 1d77363: on MLX a 64k state's cache is
        2.2 GB). store() (re)inserts every hit (the model hands a hit's prefix back) and every kept new state as most
        recent, and evicts the least recently used while over a bound; evicting the same keys first leaves the same
        cache. A hit dropped here is still held by `cached` for this batch."""
        order = dict.fromkeys(self.entries)   # least recently used first, as store() evicts
        for key, old, k in zip(keys, cached, keep):
            if key is not None and (old is not None or k):
                order.pop(key, None); order[key] = None
        while self.over(order):
            key = next(iter(order)); del order[key]; self.entries.pop(key, None)

    def store(self, keys, cached, prefixes):
        """Record hits and misses, and (re)insert the batch's prefixes in order: most recently used last."""
        for key, old, new in zip(keys, cached, prefixes):
            if key is None: continue
            self.hits += old is not None; self.misses += old is None
            if new is None: continue
            self.entries.pop(key, None); self.entries[key] = new
            while self.over(self.entries): self.entries.pop(next(iter(self.entries)))

    def clear(self):
        self.entries.clear()


@dataclass
class Server:
    """The loaded checkpoint, the state-prefix cache (PrefixCache), and the one model thread that runs every forward pass.

    Request threads encode their record and queue it; the model thread takes everything queued when it becomes free and
    runs it as one batch (model.probs_batch: with CUDA graphs, shared state and row passes; otherwise one request at a
    time), then answers each request. It also captures pending CUDA graphs when the graphs say so (capture_due). `lock` is
    held around each batch and capture: hold it to use the model directly."""
    checkpoint: Checkpoint
    tok: object
    model: object
    device: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    batches: int = 0
    batched_requests: int = 0
    release_date: str = field(default="")   # for the TypeSafe model card; resolved once (may ask the Hub)
    batch_ms: deque = field(default_factory=lambda: deque(maxlen=512))   # model time of the most recent batches (latency_summary)
    chat_prompts: object = None   # the chat's openai_compat.PromptCache, made by the first chat; it goes with the server at an idle unload

    def __post_init__(self):
        self.release_date = self.release_date or self.checkpoint.release_date()
        # the device the model thread syncs and frees through torch: none for an MLX model (mx.eval already waits), so
        # torch's MPS stream is used by one thread only, the media encoder's; it is not thread-safe, and a sync here racing
        # an encode aborted the process with "commit an already committed command buffer" (#244)
        self.torch_device = "cpu" if getattr(self.model, "backend", None) == "mlx" else self.device
        self.prefix_cache = PrefixCache(PREFIX_CACHE_SIZE, int(PREFIX_MIN_TOKENS) if PREFIX_MIN_TOKENS else self.model.prefix_min_tokens)
        self.queue, self.stopping = queue.Queue(), threading.Event()
        self.media_jobs, self.media_turn, self.media_held = queue.Queue(), asyncio.Lock(), 0   # a PyTorch model's media requests (answer_media_torch)
        self.tasks = queue.Queue()   # run_task's jobs (a chat generation, #274): run between decision batches, and a chat answers decisions between its tokens (#289)
        # the model thread gives up the GIL at every CUDA sync and waits to get it back while the event loop parses and
        # answers requests; at Python's default 5 ms switch interval those waits stretched a batch's model time ~2x.
        # Process-wide, so close() puts it back.
        self.switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(0.0005)
        self.thread = threading.Thread(target=self._work, name="d1a-model", daemon=True)
        self.thread.start()
        atexit.register(self.close)   # a daemon thread killed inside a CUDA call at interpreter exit aborts the process
        self.media, self.media_lock = None, threading.Lock()

    def close(self):
        """Stop the model thread after its current batch; requests still queued fail, and so do later ones (submit)."""
        if self.stopping.is_set(): return
        atexit.unregister(self.close)   # the registration holds the server, and with it the model, alive
        self.stopping.set(); self.thread.join()
        if isinstance(self.media, MediaWorker): self.media.close()
        self.media = None
        while not self.queue.empty():
            self.queue.get_nowait()[1].set_exception(RuntimeError("the server stopped")); self.queue.task_done()
        for jobs in (self.tasks, self.media_jobs):
            while not jobs.empty(): jobs.get_nowait()[1].set_exception(RuntimeError("the server stopped"))
        sys.setswitchinterval(self.switch_interval)

    def submit(self, rec, media=None, use_case=None, cache=True):
        """Queue one record for the model thread. -> a Future of (probabilities, stats). The state prefix (tokens up to the
        first question) is cached across requests, so a repeated state only pays for its question rows. latency_ms is the
        model time of the batch the request ran in (not its wait in the queue). media: MediaEncoder.encode's output, put
        right after <state>. use_case: the request's (SystemOneRequest.use_case); the readout reads it off the encoding
        (d1a.backends.torch.temperature_of). cache=False: its state is neither read from nor kept in the prefix cache (a
        chat route's pass, #419)."""
        if self.stopping.is_set(): raise HTTPException(503, "the server is stopping")
        try:
            enc = self.model.encode(self.tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH)
            if media is not None: enc = with_media(enc, len(layout(self.tok)[0]) + 1, *media)
        except ValueError as e: raise HTTPException(422, str(e))
        if use_case is not None: enc["use_case"] = use_case
        if not cache: enc["uncached"] = True
        done = Future()
        self.queue.put((enc, done))
        return done

    def run_task(self, fn):
        """Queue fn(model, tok) for the model thread, run alone (never batched with decisions) with `lock` held: model
        work that is not a decision, such as a chat generation (#274), which answers waiting decisions between its tokens
        through between_tokens (#289). MLX arrays belong to the thread that made them,
        so it cannot run on the request's thread. -> a Future of fn's result."""
        if self.stopping.is_set(): raise HTTPException(503, "the server is stopping")
        done = Future()
        self.tasks.put((fn, done))
        return done

    def probs(self, rec, use_case=None):
        return self.submit(rec, use_case=use_case).result()

    def _work(self):
        graphs = getattr(self.model, "graphs", None)
        while not self.stopping.is_set():
            try: fn, done = self.tasks.get_nowait()
            except queue.Empty: pass
            else:
                try:
                    with self.lock: done.set_result(fn(self.model, self.tok))
                except Exception as e:
                    traceback.clear_frames(e.__traceback__); done.set_exception(e)
                continue
            if not self.media_jobs.empty():
                with self.lock: self.media_job()
            try: batch = [self.queue.get(timeout=0.05)]
            except queue.Empty:
                if graphs is not None and graphs.capture_due(idle=True):
                    with self.lock: graphs.capture_pending(limit=1)
                continue
            while len(batch) < MAX_BATCH:
                try: batch.append(self.queue.get_nowait())
                except queue.Empty: break
            with self.lock: results = self._results(batch)
            self._answer(batch, results)
            if graphs is not None and graphs.capture_due(idle=False):
                with self.lock: graphs.capture_pending(limit=1)

    def _results(self, batch):
        """self._run on a batch of queued (encoding, future) pairs, with `lock` held. -> per request its result, or the
        error every request of the batch gets (the thread lives on)."""
        try:
            return self._run([enc for enc, _ in batch])
        except Exception as e:
            traceback.clear_frames(e.__traceback__)   # the batch's futures keep the exception, and its frames held the failed pass's tensors (142 MiB, a 3,578-token state on Kev-0.8B); the traceback keeps its lines
            return [e] * len(batch)

    def _answer(self, batch, results):
        for (_, done), result in zip(batch, results):
            (done.set_exception if isinstance(result, Exception) else done.set_result)(result)
            self.queue.task_done()

    def between_tokens(self):
        """Answer the decisions waiting now, from inside a chat generation (generate_chat's `between`, on the model thread
        with `lock` already held by run_task): a decision waits about one chat token, not the whole answer (#289). One
        batch per call, so a stream of decisions slows a chat but never stops it. The adapter goes on for the batch and
        back off after; mlx-lm builds the chat's next token before it yields this one and the token after once this
        returns, both with the adapter off, so the chat's numbers do not change. A photo, clip or video waiting for a
        PyTorch model gets its turn here too (media_job)."""
        self.answer_waiting()
        if not self.media_jobs.empty(): self.media_job()

    def answer_waiting(self):
        """One batch of the decisions waiting now, on the model thread with `lock` held."""
        batch = []
        while len(batch) < MAX_BATCH:
            try: batch.append(self.queue.get_nowait())
            except queue.Empty: break
        if not batch: return
        try:
            with self.model.adapter(True):
                results = self._results(batch)
        except Exception as e:   # the switch itself failed: the batch is off the queue, so it gets the error, never silence
            traceback.clear_frames(e.__traceback__)
            results = [e] * len(batch)
        self._answer(batch, results)

    def media_job(self):
        """Run the media request that is waiting (media_pass), on the model thread with `lock` held. Its error is its own."""
        fn, done = self.media_jobs.get_nowait()
        try:
            with self.model.adapter(True): done.set_result(fn())
        except Exception as e:
            traceback.clear_frames(e.__traceback__); done.set_exception(e)
            if out_of_memory(e): empty_cache(self.torch_device)

    def media_pass(self, media, use_case=None):
        """-> run(rec) -> (probabilities, stats): a record's questions about one photo, clip or video (MediaWorker.encode's
        output) on a PyTorch model (#460), as a job of its own on the model thread, never in a batch of decisions and never
        in their prefix cache. It runs in pieces of MEDIA_PIECE tokens, the state's and then the questions', and the decisions
        waiting go before each. The state with the media runs once, also when ask_if asks in several passes."""
        kept, at = [], len(layout(self.tok)[0]) + 1

        def packed(rec):
            enc = with_media(self.model.encode(self.tok, rec, max_state=MEDIA_MAX_STATE, max_branch=SERVE_MAX_BRANCH, strict=True), at, *media)
            return enc if use_case is None else {**enc, "use_case": use_case}

        def run(rec):
            try: enc = packed(rec)
            except ValueError as e: raise HTTPException(422, str(e))
            sizes, groups = Counter(enc["seg"]), []
            for k, q in enumerate(rec["questions"], 1):
                if sizes[k] > MEDIA_MAX_QUESTION: raise HTTPException(422, f"question {k} has {sizes[k]} tokens, more than the {MEDIA_MAX_QUESTION} a question about a photo, clip or video may have")
                if not groups or groups[-1][0] + sizes[k] > MEDIA_PIECE: groups.append([0, []])
                groups[-1][0] += sizes[k]; groups[-1][1].append(q)
            encs = [enc] if len(groups) == 1 else [packed({**rec, "questions": qs}) for _, qs in groups]

            def job():
                ps, waited = [], 0.0

                def let_text_go():
                    nonlocal waited
                    sync(self.torch_device); t = time.perf_counter()
                    for _ in range(-(-self.queue.qsize() // MAX_BATCH)): self.answer_waiting()
                    waited += time.perf_counter() - t
                started = time.perf_counter()
                if not kept: let_text_go(); kept.append(self.model.prefix(enc, MEDIA_PIECE, let_text_go))
                for e in encs: let_text_go(); ps += [p.tolist() for p in self.model.probs_with_prefix(e, kept[0])]
                return ps, {"tokens": len(enc["ids"]), "state_tokens": sizes[0], "latency_ms": round((time.perf_counter() - started - waited) * 1000, 1), "prefix_cache_hit": False}
            if self.stopping.is_set(): raise HTTPException(503, "the server is stopping")
            done = Future(); self.media_jobs.put((job, done))
            return done.result()
        return run

    def _run(self, encs):
        """One batch through model.probs_batch, with the prefix cache. -> per request (probs, stats). A pass out of device
        memory while states are cached drops the cache and runs once more: the cache only saves time, and kept resident
        it failed every later batch of that size (#75, @vtxyer)."""
        sync(self.torch_device); t = time.time()
        for retry in (False, True):
            keys, cached, keep = self.prefix_cache.plan(encs)
            self.prefix_cache.make_room(keys, cached, keep)
            try: ps, prefixes = self.model.probs_batch(encs, cached, keep); break
            except Exception as e:   # states held: the cache's, and this batch's hits that make_room already dropped from it
                held = self.prefix_cache.entries or any(c is not None for c in cached)
                if retry or not held or not out_of_memory(e): raise
            cached = None; self.prefix_cache.clear(); self.prefix_cache.oom_retries += 1   # after the except: its traceback holds the failed pass's tensors
            empty_cache(self.torch_device)
        sync(self.torch_device); dt = round((time.time() - t) * 1000, 1)
        self.batch_ms.append(dt)
        self.prefix_cache.store(keys, cached, prefixes)
        self.batches += 1; self.batched_requests += len(encs)
        return [([q.tolist() for q in p], {"tokens": len(enc["ids"]), "state_tokens": enc["seg"].count(0), "latency_ms": dt, "prefix_cache_hit": c is not None})
                for enc, p, c in zip(encs, ps, cached)]

    def wait_idle(self):
        """Block until every submitted request is answered and no CUDA graph waits to be captured (benchmarks, warm-up)."""
        self.queue.join()
        graphs = getattr(self.model, "graphs", None)
        while graphs is not None and graphs.capture_due(idle=True): time.sleep(0.01)
        with self.lock: pass                                   # a capture in progress finishes

    def answer(self, req, log=True, audit=False):
        """The /v1/systemone response body for one request. log=False: the decision is not written to the decision log.
        audit=True: the body also carries an `audit` block (x-d1a-audit: on, Server.audit_block)."""
        if conditional(req): return self._in_passes(req, log, lambda rec: self.probs(rec, req.use_case), audit)
        rec, meta = to_record(prepare(req))
        ps, m = self.probs(rec, req.use_case)
        return self._body(req, meta, ps, m, log=log, audit={"state": rec["state"], "passes": [m]} if audit else None)

    async def answer_async(self, req, log=True, audit=False):
        """answer() for the event loop: a request waiting on the model thread holds no worker thread, so a container takes
        as many concurrent requests as its batches can absorb (FastAPI runs sync endpoints on a 40-thread pool)."""
        if conditional(req): return await asyncio.to_thread(self.answer, req, log, audit)   # one pass per ask_if level (#36)
        rec, meta = to_record(prepare(req))
        ps, m = await asyncio.wrap_future(self.submit(rec, use_case=req.use_case))
        return self._body(req, meta, ps, m, log=log, audit={"state": rec["state"], "passes": [m]} if audit else None)

    def _in_passes(self, req, log, run, audit=False, media_sha256=None):
        """A request with ask_if conditions (#36): one model pass per level of d1a.core.api.ask_order (the state prefix is
        cached, so a later pass pays for its question rows), one decision-log entry, usage and latency summed over the
        passes, and the answers in the request's order with the questions not asked reported as skipped."""
        def one(sub):
            rec, meta = to_record(prepare(sub)); ps, m = run(rec); return meta, ps, m
        meta, ps, stats = answer_in_passes(req, one)
        m = {"tokens": sum(x["tokens"] for x in stats), "latency_ms": sum(x["latency_ms"] for x in stats)}
        audit = {"state": render(prepare(req).state), "passes": stats, "media_sha256": media_sha256} if audit else None
        body = self._body(req, meta, ps, m, log=log, audit=audit)
        body["answers"] = in_request_order(req, body["answers"])
        return body

    def media_encoder(self):
        """Gemma 4's vision and audio encoders for this model, loaded on the first photo or voice request: the export's
        media/ folder, fetched from the Hub then if the run is a Hub id."""
        if self.model.backend == "torch" and TORCH_MEDIA:   # a process of its own: a bad file must not reach this one
            with self.media_lock:
                if self.media is None: self.media = MediaWorker(TORCH_MEDIA, width=self.model.lm.config.hidden_size)
                return self.media
        if self.model.backend != "mlx":
            raise HTTPException(501, "photos and voice run on an MLX export here; for a torch checkpoint use python -m d1a.serving.media")
        with self.media_lock:
            if self.media is None:
                folder = Path(self.checkpoint.path) / MEDIA_DIR
                if not folder.is_dir() and is_hub_id(self.checkpoint.requested):
                    from huggingface_hub import snapshot_download
                    repo, _, rev = self.checkpoint.requested.partition("@")
                    folder = Path(snapshot_download(repo, revision=rev or None, allow_patterns=[f"{MEDIA_DIR}/*"])) / MEDIA_DIR
                if not folder.is_dir():
                    raise HTTPException(501, f"{self.checkpoint.requested} has no {MEDIA_DIR}/ folder: export it with scripts/export_mlx.py --media")
                self.media = MediaEncoder(str(folder), self.device)
            return self.media

    async def answer_media_torch(self, req, log=True, audit=False):
        """answer_media_async() for a PyTorch model (#460): one request at a time, and a few waiting, so photos never use up
        the threads and the memory that text requests need."""
        if self.media_held >= MEDIA_WAITING: raise HTTPException(503, "too many photo, voice and video requests are waiting", {"Retry-After": "10"})
        self.media_held += 1
        try:
            async with self.media_turn: return await asyncio.to_thread(self._answer_media_torch, req, log, audit)
        finally: self.media_held -= 1

    def _answer_media_torch(self, req, log, audit):
        if TORCH_MEDIA_NEEDS_GB > 0 and ((free := available_gb()) is None or free < TORCH_MEDIA_NEEDS_GB):
            print(f"media request refused: {'unknown' if free is None else f'{free:.1f}'} GB available, D1A_TORCH_MEDIA_NEEDS_GB is {TORCH_MEDIA_NEEDS_GB:g}", flush=True)
            raise LowMemory
        try: media = self.media_encoder().encode(req.media)
        except ValueError as e: raise HTTPException(422, str(e))
        except MediaFailed as e:
            print(e, flush=True); raise HTTPException(503, str(e), {"Retry-After": "10"})
        run, media_sha256 = self.media_pass(media, req.use_case), hashlib.sha256(base64.b64decode(req.media.data)).hexdigest() if audit else None
        if conditional(req): return self._in_passes(req, log, run, audit, media_sha256)
        rec, meta = to_record(prepare(req)); ps, m = run(rec)
        return self._body(req, meta, ps, m, log=log, audit={"state": rec["state"], "passes": [m], "media_sha256": media_sha256} if audit else None)

    async def answer_media_async(self, req, log=True, audit=False):
        """answer_async() for a request with a photo or a voice clip: the encoders run on this request's thread, the
        language model on the model thread as for any request."""
        if self.model.backend == "torch" and TORCH_MEDIA: return await self.answer_media_torch(req, log, audit)
        rec, meta = to_record(prepare(req))
        try: media = await asyncio.to_thread(lambda: self.media_encoder().encode(req.media))
        except ValueError as e: raise HTTPException(422, str(e))
        media_sha256 = hashlib.sha256(base64.b64decode(req.media.data)).hexdigest() if audit else None
        if conditional(req): return await asyncio.to_thread(self._in_passes, req, log, lambda r: self.submit(r, media, req.use_case).result(), audit, media_sha256)
        ps, m = await asyncio.wrap_future(self.submit(rec, media, req.use_case))
        return self._body(req, meta, ps, m, log=log, audit={"state": rec["state"], "passes": [m], "media_sha256": media_sha256} if audit else None)

    def _body(self, req, meta, ps, m, log=True, audit=None):
        head = getattr(getattr(self, "model", None), "head", None)   # the temperature the readout used (PointerHead.temperature_for), for the log
        T = head.temperature_for(req.use_case) if hasattr(head, "temperature_for") else None
        raw = to_answers(ps, meta)
        fl = flags.compute(raw, FLAGS.current(), self.checkpoint.requested)   # learned flags (#237), on the model's own answers
        fired = rules.compute(raw, RULES.current(), self.checkpoint.requested, req.use_case)   # served decode rules (#252), likewise
        answers, did = LEARNING.decide(req, raw, self.checkpoint.requested, T, getattr(head, "temperature", None), log, flags=fl, fired=fired)
        if fl: answers = flags.attach(copy.deepcopy(answers), fl)   # served beside the answers; the log's answers stay the model's
        body = {"model": req.model, "answers": answers, "usage": {"input_tokens": m["tokens"], "output_tokens": output_tokens(self.tok, answers)}, "latency_ms": m["latency_ms"]}
        if did is not None: body["decision_id"] = did
        if audit is not None: body["audit"] = self.audit_block(req, audit, raw, T, getattr(head, "temperature", None), fl, fired, did)
        return body

    def audit_block(self, req, got, raw, T, own, fl, fired, did):
        """What produced an answer, for a port or a support ticket to prove it (#32): the code, the weights, the text the
        model read, the temperature and the self-learning steps applied, and the prefix cache per model pass. Asked for
        with x-d1a-audit: on; no request or answer text, only hashes."""
        cal = LEARNING.calibrator()
        calibrated = sorted(q for q in raw if cal is not None and isinstance(cal.at(T, own).params.get(q), (list, dict)))
        use_case_T = getattr(getattr(self.model, "head", None), "use_case_temperatures", None) or {}
        from d1a import __version__
        return {"d1a": __version__, "run": self.checkpoint.requested, "weights_sha256": self.weights_digest(),
                "backend": getattr(self.model, "backend", None), "dtype": str(getattr(self.model, "dtype", None)),
                "state_sha256": hashlib.sha256(got["state"].encode("utf-8")).hexdigest(),
                **({"media_sha256": got["media_sha256"]} if got.get("media_sha256") else {}),
                "temperature": T, "checkpoint_temperature": own,
                "temperature_source": f"use_case:{req.use_case}" if req.use_case in use_case_T else "checkpoint",
                "outcome_calibrator": calibrated,
                "rules": {q: sorted(v) for q, v in (fired or {}).items()},
                "flags": {q: sorted(n for n, f in v.items() if not f.get("shadow")) for q, v in (fl or {}).items()},
                "passes": [{"tokens": p["tokens"], "prefix_cache_hit": bool(p.get("prefix_cache_hit")),
                            "cached_tokens": p.get("state_tokens", 0) if p.get("prefix_cache_hit") else 0} for p in got["passes"]],
                "logged": did is not None}

    def weights_digest(self):
        """Checkpoint.weights_sha256, computed once per loaded model: an MLX export hashes every shard, seconds on the
        first audited request."""
        if getattr(self, "_weights_sha256", None) is None:
            self._weights_sha256 = self.checkpoint.weights_sha256()
        return self._weights_sha256


class Learning:
    """Self-learning hooks: the decision log and the outcome calibrator. The calibrator is re-read when its file changes, so
    `python -m d1a.learning.feedback calibrate <log> --out <file>` takes effect on the next request without a restart."""

    def __init__(self, log_path=None, calibrator_path=None):
        self.log = FeedbackLog(log_path, rewrite=load_rewrite()) if log_path else None   # D1A_LOG_REWRITE: the log keeps general wording
        self.calibrator_path, self._mtime, self._cal, self._lock = calibrator_path, None, None, threading.Lock()
        self._ids, self._read, self._file = {}, 0, None   # decision id in the log -> its replay_of, the bytes logged() has read, and which file

    def calibrator(self):
        if not self.calibrator_path: return None
        try: mtime = os.path.getmtime(self.calibrator_path)
        except FileNotFoundError:   # not written yet, or moved aside: no calibrator, so a rollback needs no restart
            with self._lock: self._cal, self._mtime = None, None
            return None
        except OSError: return self._cal   # a transient read error keeps the last one rather than silently dropping it
        with self._lock:
            if mtime != self._mtime: self._cal, self._mtime = OutcomeCalibrator.load(self.calibrator_path), mtime
            return self._cal

    def decide(self, req, answers, run, temperature=None, own=None, log=True, flags=None, fired=None):
        """Answers as served (recalibrated when a calibrator is set), and the decision id when logging is on and `log` is not False. The log keeps the
        model's own answers, which the next `d1a.learning.feedback calibrate` must fit; what was served is kept beside them in meta,
        and so are the request's use case and the temperature its probabilities were read at. The calibrator corrects them
        only with entries fitted at that temperature (OutcomeCalibrator.at; `own`: the checkpoint's). `fired`: the decode
        rules that fired on these answers (d1a.learning.rules.compute), applied after the calibrator, which never moves a choice."""
        cal = self.calibrator()
        served = rules.apply(cal.at(temperature, own).apply(answers) if cal is not None else answers, fired)
        if self.log is None or not log: return served, None
        questions = {qid: q.model_dump(exclude_none=True) for qid, q in req.questions.items()}
        replay_of = log.get("replay_of") if isinstance(log, dict) else None   # d1a.learning.loop.replay re-scoring an earlier decision
        meta = {**({"served": served} if served is not answers else {}), **({"flags": flags} if flags else {}),
                **({"rules": fired} if fired else {})} or None   # flags: #237; rules: #252
        with self._lock:
            did = self.log.decision(req.state, questions, answers, run=run, meta=meta,
                                    use_case=req.use_case, temperature=temperature, replay_of=replay_of, ja_dates=req.ja_dates)
            self._ids[did] = replay_of
        return served, did

    def logged(self, did):
        """Whether the log holds decision `did`. This server's own decisions are known as they are logged; any other id is
        looked up in the part of the log not read yet, and all of it is read again once the file was replaced or rotated."""
        with self._lock: return self._find(did)

    def _find(self, did):   # with the lock held
        try: st = self.log.path.stat()
        except FileNotFoundError: return False
        if (st.st_dev, st.st_ino) != self._file or st.st_size < self._read:
            self._ids, self._read, self._file = {}, 0, (st.st_dev, st.st_ino)
        if did in self._ids: return True
        with open(self.log.path, "rb") as f:
            f.seek(self._read)
            for line in f:
                if not line.endswith(b"\n"): break   # still being written: read it next time
                self._read += len(line)
                try: e = json.loads(line) if line.strip() else {}
                except ValueError: continue   # cut short by a crash mid-write and run into the next line: no decision to vouch for
                if e.get("kind") == "decision": self._ids[e["id"]] = e.get("replay_of")
        return did in self._ids

    def outcome(self, did, labels, meta=None):
        """Record an outcome for decision `did`, looked up and written in one hold of the lock. ValueError when the log holds
        no such decision (an outcome for none would only grow the log: what a forged or mistyped id sends, #320) or `did` is
        a replay, which takes its original's outcomes and is never read for its own (#399)."""
        with self._lock:
            if not self._find(did): raise ValueError("decision_id names no decision in the decision log")
            if original := self._ids.get(did):
                raise ValueError(f"decision_id is a replay of {original}: post the outcome to {original}, whose outcomes the replay takes")
            self.log.outcome(did, labels, meta, checked=True)

    def card(self):
        cal = self.calibrator()
        return {"log": self.log is not None, "outcome_calibrator": self.calibrator_path, "calibrated_questions": sorted(cal.params) if cal else [],
                "calibrated_at": {repr(t): sorted(c.params) for t, c in sorted(cal.temperatures.items()) if c.params} if cal else {}}


LEARNING = Learning(FEEDBACK_LOG, OUTCOME_CALIBRATOR)
FLAGS = flags.Configured()   # the learned flags (#237) in the D1A_LEARNING file, re-read when it changes
RULES = rules.Configured()   # the served decode rules (#252) in the same file
LOG_HEADER = "x-d1a-decision-log"   # "off": answer, but keep the decision out of the log (a demo, a smoke test: no outcome follows)
AUDIT_HEADER = "x-d1a-audit"        # "on": the answer carries an audit block (Server.audit_block, #32)
REPLAY_HEADER = "x-d1a-replay-of"   # <decision id>: d1a.learning.loop.replay re-scoring that decision with the model served now
DECISION_ID = re.compile(r"^[0-9a-f]{32}$")


def logged(request):
    """False when the request asks to stay out of the log; {"replay_of": id} for a replay; else True."""
    if request.headers.get(LOG_HEADER, "").strip().lower() == "off": return False
    replay_of = request.headers.get(REPLAY_HEADER, "").strip().lower()
    if not replay_of: return True
    if not DECISION_ID.match(replay_of): raise HTTPException(422, f"{REPLAY_HEADER} must be a 32-character hex decision id")
    return {"replay_of": replay_of}


def audited(request):
    return request.headers.get(AUDIT_HEADER, "").strip().lower() == "on"


def latency_summary(ms):
    """Model time of recent batches: count, p50, p95 and max in ms (nearest rank), or None before the first batch."""
    if not ms: return None
    xs = sorted(ms); rank = lambda q: xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]
    return {"recent": len(xs), "p50_ms": rank(0.5), "p95_ms": rank(0.95), "max_ms": xs[-1]}


def preprocessing():
    """What this server rewrites in every state before the model reads it, for GET /v1/models: {"ja_dates": D1A_JA_DATES,
    "date_facts": D1A_DATE_FACTS}, or None when it rewrites nothing, so the card of a server with both off is what it was. A
    request's own ja_dates still overrides the first for that request."""
    return {"ja_dates": JA_DATES, "date_facts": DATE_FACTS} if JA_DATES or DATE_FACTS else None


def prepare(req):
    """Opt-in preprocessing applied to every request before the model sees it: Japanese dates rewritten (D1A_JA_DATES or
    the request's ja_dates, #410), then date facts (D1A_DATE_FACTS). Off, the request itself comes back."""
    state = req.state
    if (JA_DATES if req.ja_dates is None else req.ja_dates): state = with_ja_dates(state)
    if DATE_FACTS: state = with_date_facts(state)
    return req if state is req.state else req.model_copy(update={"state": state})


app = FastAPI(title="d1a")
app.state.embedder = None   # /v1/embeddings: loaded on first use (D1A_EMBED_GGUF)
app.state.routes = None     # chat routes (D1A_ROUTES, set by main): None passes every chat straight to chat_completions
# added first, so it runs inside the CORS and auth middleware added after it: with D1A_API_KEY set, every chat it sees has
# passed the key check
app.add_middleware(routes.ChatRoutes, routes=lambda: app.state.routes, keyed=lambda: bool(API_KEY), p_review=lambda text: is_review_p(text),
                   tier=lambda text: route_tier(text), model_name=lambda: CHAT_NAME)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"], expose_headers=["x-typesafe-request-id", "server-timing"])


REQUEST_STATE = ContextVar("request_state", default=None)   # the running request's request.state, for its access line (name_use_case)
PROTECTED = ("/v1", "/metrics")   # paths that need the bearer key when D1A_API_KEY is set: the API and the operational metrics


@app.middleware("http")
async def typesafe(request, call_next):
    """Bearer auth (when API_KEY is set) and the request id every TypeSafe client reads off the response."""
    started = time.perf_counter()
    REQUEST_STATE.set(request.state)
    if API_KEY and request.url.path.startswith(PROTECTED) and not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {API_KEY}"):
        resp = JSONResponse({"detail": "missing or invalid API key; send Authorization: Bearer <D1A_API_KEY>"}, 401, {"www-authenticate": "Bearer"})
    else:
        resp = await call_next(request)
    resp.headers["x-typesafe-request-id"] = request.headers.get("x-typesafe-request-id") or uuid.uuid4().hex
    resp.headers["server-timing"] = f"app;dur={(time.perf_counter() - started) * 1000:.1f}"   # time inside this process, for telling it from the network
    return resp


@contextmanager
def server():
    """The Server for one request, loaded if it was unloaded (--idle-unload); it is not unloaded while a request holds it."""
    with app.state.models.use() as s:
        yield s


@asynccontextmanager
async def server_async():
    """server() for the event loop: a load (seconds) runs on a worker thread, not on the loop."""
    s = await asyncio.to_thread(app.state.models.acquire)
    try:
        yield s
    finally:
        app.state.models.release()


@app.post("/v1/systemone")
async def systemone(req: SystemOneRequest, request: Request):
    """TypeSafe-compatible endpoint: typed questions in, typed answers out, one prefill pass."""
    request.state.use_case = req.use_case
    async with server_async() as s:
        return await s.answer_async(req, logged(request), audited(request))


@app.post("/v1/systemone/media")
async def systemone_media(req: MediaRequest, request: Request):
    """/v1/systemone with a photo, a voice clip or a video (d1a.serving.media.MediaRequest), answered by the same model."""
    request.state.use_case = req.use_case
    async with server_async() as s:
        try: return await s.answer_media_async(req, logged(request), audited(request))
        except LowMemory: return JSONResponse(PAUSED, 503, {"Retry-After": "600"})


def chat_model_dir(s):
    """Where chat reads the model's context and end-of-turn ids: an MLX export or run folder, or for a PyTorch run the base's
    own snapshot (config.json, generation_config.json), which a LoRA run folder does not carry."""
    return base_dir(s.checkpoint.meta) if getattr(s.model, "backend", None) == "torch" else s.checkpoint.path


def chat_server_check(s):
    """A chat needs an unmerged adapter on an instruction-tuned base (export_mlx --unmerged): adapter(False) is that base."""
    if not getattr(s.model, "loras", None):
        raise HTTPException(501, "this model has no chat: serve an export made with `scripts/export_mlx.py --unmerged` on an instruction-tuned base, or on PyTorch a LoRA run of one with D1A_MERGE=0 (#274)")


def log_chats(stream=None):
    """Print each chat's log line (openai_compat's "chat: N prompt tokens (M cached), ...") with its time, beside uvicorn's
    request lines: nothing configures logging otherwise, and Python drops INFO lines by default. D1A_CHAT_LOG=0: none."""
    if not CHAT_LOG:
        return
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    chat = logging.getLogger(openai_compat.log.name)
    chat.handlers, chat.propagate = [handler], False
    chat.setLevel(logging.INFO)


def name_use_case(record):
    """Logging filter for uvicorn's access line: the use case the request named, so callers can be told apart (#456). Quoted
    and escaped (json.dumps: printable ASCII only), as it is the caller's own text; nothing for a request that named none."""
    name = getattr(REQUEST_STATE.get(), "use_case", None)
    record.use_case = f" use_case={json.dumps(name)}" if name else ""
    return True


def log_config():
    """uvicorn's own logging config, with name_use_case at the end of its access line."""
    from uvicorn.config import LOGGING_CONFIG
    config = copy.deepcopy(LOGGING_CONFIG)
    config["formatters"]["access"]["fmt"] += "%(use_case)s"
    config["filters"] = {"use_case": {"()": lambda: name_use_case}}
    config["handlers"]["access"]["filters"] = ["use_case"]
    return config


def chat_cache(s):
    """The server's chat prompt cache, made on the model thread by the first chat; None when D1A_CHAT_CACHE_MB is 0, and on
    PyTorch (the cache is mlx-lm's)."""
    if getattr(s.model, "backend", None) == "torch":
        return None
    if s.chat_prompts is None and CHAT_CACHE_MB > 0:
        s.chat_prompts = openai_compat.PromptCache(CHAT_CACHE_MB << 20)
    return s.chat_prompts


async def is_review_p(text):
    """P(yes) of routes.IS_REVIEW about a chat message (#419), read as its zero-shot check read it: the raw text as the state,
    no use case, no date rewriting, and no calibrator, flags or rules; kept out of the decision log and the prefix cache."""
    rec, meta = to_record(SystemOneRequest(state=text, questions={"is_review": {"type": "noul", "instructions": routes.IS_REVIEW}}))
    async with server_async() as s:
        ps, _ = await asyncio.wrap_future(s.submit(rec, cache=False))
    return to_answers(ps, meta)["is_review"]["noul"]


async def route_tier(text):
    """The route preset's tier for a chat message (#419): small, medium or large, by fail-up advice (presets.advise) on the
    answer a /v1/systemone client of the preset gets with its use case, read at the temperature that use case selects; never
    logged."""
    req = SystemOneRequest(state=text, questions=presets.PRESETS["route"], use_case=presets.USE_CASES["route"])
    async with server_async() as s:
        answers = (await s.answer_async(req, log=False))["answers"]
    return presets.advise("route", answers, temperatures=getattr(app.state, "card", None), use_case=req.use_case)["tier"]


def load_routes(path, api_key):
    """The Routes in the D1A_ROUTES file, or None when it is unset. Refuses to serve (SystemExit) a file that does not check
    out. With neither D1A_API_KEY nor a client_key_file every caller is routed, by design (#419): it says so at startup."""
    if not path: return None
    try: loaded = routes.load(path)
    except ValueError as e: raise SystemExit(str(e))
    if not api_key and not loaded.client_key:
        print("chat routes are open to every caller: anyone who can reach this server can send work to the routes' targets "
              "(set client_key_file in D1A_ROUTES, or D1A_API_KEY, to restrict them)", flush=True)
    return loaded


@app.post("/v1/chat/completions")
async def chat_completions(req: openai_compat.ChatRequest):
    """OpenAI-compatible chat, answered by the served model with its D1A adapter switched off (the instruction-tuned base
    exactly), on the model thread between decision batches; decisions that arrive meanwhile are answered between its
    tokens (Server.between_tokens, d1a.serving.openai_compat). stream=true sends the answer
    token by token; with tools, its text before the first tool call, then the tool calls once they can be parsed."""
    async with server_async() as s:   # a prompt past the context is refused at once, on this thread: not after the chats queued on the model, and before any stream byte
        chat_server_check(s)
        context = openai_compat.context_length(chat_model_dir(s), CHAT_CONTEXT)
        if context is not None:
            try: await asyncio.to_thread(openai_compat.check_context, s.tok, req, context)
            except openai_compat.ContextTooLong as e: return JSONResponse(e.body(), 400)
    if req.stream:
        return StreamingResponse(chat_stream(req), media_type="text/event-stream")
    async with server_async() as s:
        chat_server_check(s)
        model_dir = chat_model_dir(s)
        try: body = await asyncio.wrap_future(s.run_task(lambda model, tok: openai_compat.generate_chat(model, tok, req, model_dir, CHAT_NAME, between=s.between_tokens, cache=chat_cache(s), context=context)))
        except openai_compat.ContextTooLong as e: return JSONResponse(e.body(), 400)
    return body


async def chat_stream(req):
    """The token-by-token stream: the model thread puts each new piece on a queue, this generator sends it as a chunk.
    With tools, only the text before the first tool call is sent as it comes; the calls follow once the answer is whole.
    The server is held for the whole stream, so an idle unload never takes the model away mid-answer."""
    async with server_async() as s:
        chat_server_check(s)
        pieces, done = queue.Queue(), object()
        model_dir = chat_model_dir(s)
        context = openai_compat.context_length(model_dir, CHAT_CONTEXT)
        future = s.run_task(lambda model, tok: openai_compat.generate_chat(model, tok, req, model_dir, CHAT_NAME, on_text=pieces.put, between=s.between_tokens, cache=chat_cache(s), context=context))
        future.add_done_callback(lambda _: pieces.put(done))
        body_id, created, name = f"chatcmpl-{uuid.uuid4().hex}", int(time.time()), req.model or CHAT_NAME
        answer = openai_compat.TextWithoutThought()   # Gemma 4's thinking never streams as the answer
        text = openai_compat.TextBeforeCalls() if req.tools else None
        yield openai_compat.chunk(body_id, created, name, {"role": "assistant", "content": ""})
        while (piece := await asyncio.to_thread(pieces.get)) is not done:
            piece = answer(piece)
            if text is not None:
                piece = text(piece)
            if piece:
                yield openai_compat.chunk(body_id, created, name, {"content": piece})
        choice = future.result()["choices"][0]
        rest = answer.rest()
        if text is not None:
            rest = text(rest) + text.rest()
        if rest:
            yield openai_compat.chunk(body_id, created, name, {"content": rest})
        if thinking := choice["message"].get("reasoning_content"):
            yield openai_compat.chunk(body_id, created, name, {"reasoning_content": thinking})
        if text is not None:
            if calls := choice["message"].get("tool_calls"):
                yield openai_compat.chunk(body_id, created, name, {"tool_calls": [{**c, "index": i} for i, c in enumerate(calls)]})
        yield openai_compat.chunk(body_id, created, name, {}, choice["finish_reason"])
        yield "data: [DONE]\n\n"


@app.post("/v1/embeddings")
async def embeddings(req: openai_compat.EmbeddingRequest):
    """OpenAI-compatible embeddings from D1A_EMBED_GGUF (llama.cpp), the engine and file LM Studio served them with."""
    if not EMBED_GGUF:
        raise HTTPException(501, "embeddings are off: set D1A_EMBED_GGUF to a GGUF embedding model (#274)")
    if app.state.embedder is None:
        app.state.embedder = openai_compat.Embedder(EMBED_GGUF, EMBED_NAME)
    return await asyncio.to_thread(app.state.embedder.response, req)


class Feedback(BaseModel):
    decision_id: str
    labels: dict[str, bool | str | int]   # {question id: what actually happened}: bool for yes/no, the option key for choice
    src: str | None = None                # where the outcome came from (d1a.learning.feedback.PREFER: "human" beats e.g. "reviewer"; "judge" counts only where named)
    group: str | None = None              # what the decision belongs to (e.g. a pull request): `d1a.learning.feedback promote` holds out whole groups


@app.post("/v1/feedback")
def feedback(f: Feedback):
    """Report the real outcome of an earlier decision (its decision_id from /v1/systemone), for d1a.learning.feedback to learn from."""
    if LEARNING.log is None:
        raise HTTPException(404, "feedback is off: start d1a.serving.serve with D1A_FEEDBACK_LOG=<path>")
    try: LEARNING.outcome(f.decision_id, f.labels, {k: v for k, v in (("src", f.src), ("group", f.group)) if v} or None)
    except ValueError as e: raise HTTPException(422, str(e))   # no such decision (#320), or a replay (#399)
    return {"ok": True}


class PermuteSystemOne(BaseModel):
    request: SystemOneRequest
    question: str
    n_perm: int = Field(default=6, ge=1, le=64)   # each order is a forward pass; 0 divided by nothing, unbounded counts ran forever (#30)
    seed: int = 0


@app.post("/v1/systemone/permute")
def systemone_permute(r: PermuteSystemOne, request: Request):
    """Re-run one Choice question under n_perm option orders. Returns per-order probabilities keyed by option name."""
    request.state.use_case = r.request.use_case
    q = r.request.questions.get(r.question)
    if q is None or q.type != "choice": raise HTTPException(422, "question must be an existing choice question")
    if q.ask_if: raise HTTPException(422, "permute re-runs one question alone: drop its ask_if")
    rng = random.Random(r.seed); keys = list(q.criteria); runs = []
    with server() as s:
        for i in range(r.n_perm):
            order = list(keys)
            if i > 0: rng.shuffle(order)
            one = r.request.model_copy(update={"questions": {r.question: q.model_copy(update={"criteria": {k: q.criteria[k] for k in order}})}})
            resp = s.answer(one, logged(request) is not False); a = resp["answers"][r.question]   # a replay comes through /v1/systemone only
            runs.append({"order": order, "probabilities": a["probabilities"], "choice": a["choice"], "latency_ms": resp["latency_ms"]})
    spread = {k: max(x["probabilities"][k] for x in runs) - min(x["probabilities"][k] for x in runs) for k in keys}
    return {"runs": runs, "argmax_stable": len({x["choice"] for x in runs}) == 1, "spread": spread}


@app.post("/v1/systemone/separate")
def systemone_separate(req: SystemOneRequest, request: Request):
    """Answer each question in its own request against the same state (N passes). For packed-vs-separate comparison."""
    request.state.use_case = req.use_case
    if conditional(req): raise HTTPException(422, "separate answers each question alone: ask_if needs the questions it names")
    with server() as s:
        parts = [s.answer(req.model_copy(update={"questions": {qid: q}}), logged(request) is not False) for qid, q in req.questions.items()]
        answers = {qid: a for p in parts for qid, a in p["answers"].items()}
        out_tokens = output_tokens(s.tok, answers)
    return {"model": req.model, "answers": answers,
            "usage": {"input_tokens": sum(p["usage"]["input_tokens"] for p in parts), "output_tokens": out_tokens},
            "latency_ms": round(sum(p["latency_ms"] for p in parts), 1)}


@app.get("/v1/models")
def models():
    """One TypeSafe model card (name, description, release_date) per accepted model name, plus the D1A serving details
    a client may ignore: the run, the base, the device, the backend and precision, the temperature and the use-case
    temperatures a request may select (use_case_temperatures, {} for most checkpoints), where media positions read the
    pad id's per-layer embedding (media_pad_row: "export", "table", or null without per-layer embeddings), whether the model is
    in memory (--idle-unload), and while it is, prefix-cache and batch stats; and, only when the server rewrites a state before
    the model reads it, what it rewrites (preprocessing()); the route preset's fail-up thresholds at the routing temperature
    (route_rule); and with D1A_ROUTES, each route and its live state. Answers without loading the model, so a client polling
    it does not keep an idle model in memory."""
    od = app.state.models
    s, card = od.model, dict(app.state.card)
    card["loaded"], card["idle_unload_s"], card["learning"] = s is not None, od.idle_s, LEARNING.card()
    if pre := preprocessing(): card["preprocessing"] = pre
    card["route_rule"] = presets.route_rule(app.state.card)   # the thresholds route_tier applies (and a page shows)
    if app.state.routes is not None: card["routes"] = app.state.routes.card()
    if s is not None:
        card.update({"cuda_graphs": graphs.stats() if (graphs := getattr(s.model, "graphs", None)) else None,
                     "prefix_cache": {"size": s.prefix_cache.size, "min_state_tokens": s.prefix_cache.min_tokens, "max_tokens": s.prefix_cache.max_tokens, "hits": s.prefix_cache.hits,
                                      "misses": s.prefix_cache.misses, "cached_states": len(s.prefix_cache.entries), "oom_retries": s.prefix_cache.oom_retries},
                     "batches": {"count": s.batches, "requests": s.batched_requests, "queued": s.queue.qsize(), "latency": latency_summary(s.batch_ms)}})
    data = [{"id": name, "object": "model", "owned_by": "d1a"} for name in MODEL_NAMES]   # the OpenAI listing, for OpenAI clients (#274)
    # chat is listed whenever the served checkpoint can chat, loaded or not (#280): with --idle-unload an idle server holds no
    # model, and a client that picks its model from this list (n8n) must still find it; the first chat loads the model
    if getattr(app.state, "chat", False) or (s is not None and getattr(s.model, "loras", None)):
        data.append({"id": CHAT_NAME, "object": "model", "owned_by": "d1a"})
    if EMBED_GGUF: data.append({"id": EMBED_NAME, "object": "model", "owned_by": "d1a"})
    return {"models": [{"name": name, **card} for name in MODEL_NAMES], "object": "list", "data": data}


def peak_rss_bytes():
    """The process's peak resident memory (ru_maxrss is bytes on macOS, kilobytes on Linux)."""
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if sys.platform == "darwin" else v * 1024


def device_bytes(s):
    """Memory the loaded model holds on its device: MLX active memory, or torch's allocator (d1a.backends.device.allocated_bytes)."""
    if s.model.backend == "mlx":
        import mlx.core as mx
        return (mx.get_active_memory() if hasattr(mx, "get_active_memory") else mx.metal.get_active_memory())
    return allocated_bytes(s.device)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text format: whether the model is loaded, requests and batches served, the queue, recent batch latency,
    the prefix cache and memory. Answers without loading the model, like /v1/models."""
    s, lines = app.state.models.model, []
    def m(name, value, help_, kind="gauge", labels=""):
        if value is None: return
        if not any(l.startswith(f"# HELP {name} ") for l in lines): lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} {kind}"])
        lines.append(f"{name}{labels} {value}")
    m("d1a_loaded", int(s is not None), "1 when the model is in memory (--idle-unload frees it)")
    m("d1a_process_peak_rss_bytes", peak_rss_bytes(), "peak resident memory of the server process")
    if s is not None:
        m("d1a_requests_total", s.batched_requests, "requests answered", "counter")
        m("d1a_batches_total", s.batches, "batches (forward passes) run", "counter")
        m("d1a_queue_depth", s.queue.qsize(), "requests waiting for the model")
        lat = latency_summary(s.batch_ms)
        if lat:
            for q, key in (("0.5", "p50_ms"), ("0.95", "p95_ms"), ("1", "max_ms")):
                m("d1a_batch_latency_ms", lat[key], f"model time of the last {lat['recent']} batches", labels=f'{{quantile="{q}"}}')
        pc = s.prefix_cache
        m("d1a_prefix_cache_hits_total", pc.hits, "state-prefix cache hits", "counter")
        m("d1a_prefix_cache_misses_total", pc.misses, "state-prefix cache misses", "counter")
        m("d1a_prefix_cache_states", len(pc.entries), "states held in the prefix cache")
        try: m("d1a_device_memory_bytes", device_bytes(s), "memory the model holds on its device")
        except Exception: pass
    return "\n".join(lines) + "\n"


def card(s):
    """The parts of the model card that stay the same while the model is unloaded, from a loaded Server."""
    ck, meta, T = s.checkpoint, s.checkpoint.meta, s.model.head.temperature
    return {"description": f"D1A pointer head on {meta.base}, serving {ck.requested} at temperature {T:.2f}", "release_date": s.release_date,
            "run": ck.requested, "base": meta.base, "lora": meta.lora, "device": s.device, "backend": s.model.backend, "dtype": s.model.dtype,
            "temperature": T, "calibrated": T != 1.0, "use_case_temperatures": dict(s.model.head.use_case_temperatures),
            "media_pad_row": getattr(s.model, "media_pad_row_source", None)}


def usable(device):
    """Whether a real kernel runs on `device`, tried in a child process: a GPU whose driver or torch wheel lacks the local
    architecture can pass is_available() and then kill the process on its first kernel, which no try/except catches."""
    if device == "cpu": return True
    code = f"import torch; torch.ones(8, device={device!r}).mul(2).sum().item()"
    try: return subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=300).returncode == 0
    except subprocess.TimeoutExpired: return False


SELF_CHECK = SystemOneRequest(model="d1a-latest", state="Startup self-check: the order shipped late.",
                              questions={"c": {"type": "choice", "instructions": "Was the order late?", "criteria": {"yes": "Yes", "no": "No"}},
                                         "n": {"type": "noul", "instructions": "Did the order ship late?"}})


def self_check(probs):
    """Refuse to serve a model that would answer wrongly without an error: one request through the real encode and
    readout path must return finite probabilities that sum to 1 (a broken export or precision fails here, not on a
    user's request). `probs(rec) -> (probabilities per question, stats)`. Raises SystemExit naming the failure."""
    ps, _ = probs(to_record(SELF_CHECK)[0])
    for q, p in zip(SELF_CHECK.questions, ps):
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in p) or abs(sum(p) - 1) > 1e-3:
            raise SystemExit(f"self-check failed: question {q!r} got probabilities {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/d1a")
    ap.add_argument("--fallback", default="runs/smoke")
    ap.add_argument("--host", default="127.0.0.1", help="interface to bind; 0.0.0.0 to serve beyond this machine (a container, a VM behind a proxy)")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="accelerator; auto = cuda, then mps, then cpu, skipping one that cannot run a kernel")
    ap.add_argument("--idle-unload", type=int, default=0, help="seconds without a request before the model is dropped from memory and loaded again on the next one; 0 keeps it loaded")
    ap.add_argument("--show-config", action="store_true", help="print every D1A_* setting in force (secrets masked) and the self-learning file, then exit")
    a = ap.parse_args()
    if a.show_config:
        from d1a.core.settings import show
        from d1a.learning import settings as learning
        _, error, source = learning.load()
        print(show(extra=[("self-learning settings", source + (f" (ERROR: {error})" if error else "")),
                          ("flags", f"--run {a.run} --host {a.host} --port {a.port} --device {a.device} --idle-unload {a.idle_unload}")]))
        return
    app.state.routes = load_routes(ROUTES_FILE, API_KEY)   # before the model loads: a bad file fails at once
    run = a.run if is_hub_id(a.run) or os.path.exists(f"{a.run}/head.pt") or os.path.exists(f"{a.run}/{EXPORT_CONFIG}") else a.fallback
    if run != a.run: print(f"{a.run} not found, falling back to {run}")
    dev = default_device() if a.device == "auto" else a.device
    if not usable(dev):
        if a.device != "auto": raise SystemExit(f"--device {dev}: a test kernel failed on this machine")
        print(f"{dev} is available but a test kernel failed on it; serving on cpu (pass --device to insist)"); dev = "cpu"
    opts = LoadOptions.from_env()
    if dev == "mps" and opts.attn is None: opts = replace(opts, attn="sdpa")   # serving default on Apple GPUs (parity measured)
    if dev != "cpu" and opts.dtype is None: opts = replace(opts, dtype=torch.bfloat16)   # serving default: 2-4.5x faster than fp32 on an L4, same answers (LoadOptions.dtype); D1A_DTYPE=fp32 for the exact path
    if dev == "cuda" and opts.cuda_graphs is None: opts = replace(opts, cuda_graphs=True)   # serving default: a pass is ~2,000 kernel launches, so replaying graphs cuts warm latency several-fold (d1a.backends.cuda_graphs); D1A_CUDA_GRAPHS=0 to decline
    fused_default = dev == "cuda" and opts.fused is None
    if fused_default: opts = replace(opts, fused=fused_available())   # serving default: fused Qwen3.5 kernels, ~1/3 less GPU time per batch (d1a.backends.fused_qwen35), when fla is installed; D1A_FUSED=0 to decline, D1A_FUSED=1 to insist
    if opts.backend is None: opts = replace(opts, backend="auto")   # serving default: MLX for the hybrid Qwen3.5 checkpoints on Apple Silicon (LoadOptions.backend); D1A_BACKEND=torch to decline
    ck = Checkpoint(run)

    def load():
        t0 = time.time()
        tok, model = ck.load(dev, opts)
        s = Server(ck, tok, model, dev)
        try: self_check(s.probs)
        except BaseException: s.close(); raise
        print(f"loaded {ck.requested} in {time.time() - t0:.1f} s", flush=True)
        return s

    app.state.models = OnDemand(load, a.idle_unload, dev)
    with app.state.models.use() as s:   # loaded now, so a bad checkpoint fails at startup, not on a user's request
        model = s.model; app.state.card = card(s)
        app.state.chat = bool(getattr(model, "loras", None))   # an unmerged adapter: chat with it off (#274); known once, for /v1/models
    app.state.models.run_reaper()
    if fused_default and not opts.fused and model.hybrid: print("fused Qwen3.5 kernels off: install the flash-linear-attention version d1a/backends/fused_qwen35.py pins (FLA_VERSION) to turn them on")
    if model.head.temperature == 1.0:   # 1.0 = never calibrated: d1a.training.train and the study harness leave head.pt at 1.0 on purpose
        print("!!! serving an uncalibrated checkpoint (temperature 1.0): probabilities will be overconfident. Fit one with "
              "python -m d1a.training.calibrate before publishing; thresholds on probabilities assume it.", flush=True)
    print(f"serving {ck.requested} ({ck.path}) on {dev} via {model.backend} ({model.dtype}) {a.host}:{a.port}"   # /v1/models reports the run as given, not the resolved cache path
          + (f"; unloads after {a.idle_unload} s idle" if a.idle_unload > 0 else "")
          + (f"; chat routes: {', '.join(r.name for r in (app.state.routes.review, app.state.routes.large) if r)}" if app.state.routes else ""), flush=True)
    del model, s
    log_chats()
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, timeout_keep_alive=KEEP_ALIVE_S, log_config=log_config())


if __name__ == "__main__":
    main()
