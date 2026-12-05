"""Concurrent chats decoded together on the PyTorch path (d1a#444, D1A_CHAT_BATCH > 1).

Today a chat is one model-thread task, so a second chat waits for the whole first answer. With batching, the model thread
runs ticks: at most one prefill chunk of the next waiting chat, the decisions waiting meanwhile, then one decode step for
every active chat at once. Each chat keeps its own KV cache while it runs alone; when a second one joins, their caches are
merged, left-padded to one length:
- every sliding-window layer's cumulative_length is the padded length;
- the attention mask is exactly past + 1 wide (one column short masks the current token);
- each row's position_ids continue its own count (without them every shorter row is wrong);
- when rows leave, the padding no remaining row needs is trimmed, and a chat left alone continues on today's step only
  after its pads are stripped and its sliding layers' cumulative_length is reset to its own length.
Each of these fails silently, never with an error: tests/test_chat_batch.py has one sabotage test per invariant.

A chat that never shared a step takes today's exact arithmetic (pieces_torch's), so it is bit-identical. Rows that shared
steps differ from their solo runs by bf16 numerics only (the probe, d1a#444); the maintainer accepted that (2026-12-05).
A batched step that fails part-way leaves the caches half-advanced (they update in place, layer by layer), so it fails
every row of that step; it never retries a row on a half-advanced cache."""
import copy
import threading
import time
from collections import deque
from concurrent.futures import Future

import torch

from d1a.serving import openai_compat as oc


class ChatJob:
    """One chat in the batcher: its request, prepared prompt and Reply; the model thread owns everything below `future`."""

    def __init__(self, req, tok, prepared, eos, on_text, model_name):
        self.req, self.tok, self.p, self.eos, self.model_name = req, tok, prepared, eos, model_name
        self.reply, self.future, self.cancel = oc.Reply(req, on_text), Future(), threading.Event()
        self.t = time.time()
        add_special = tok.bos_token is None or not prepared.prompt.startswith(tok.bos_token)   # as pieces_torch decides BOS
        self.ids = tok.encode(prepared.prompt, add_special_tokens=add_special)
        self.fed, self.h, self.past, self.out, self.text, self.n = 0, None, None, [], "", 0
        self.cobatched, self.length = False, len(self.ids)


def lpad(x, n):
    return x if x.shape[-2] == n else torch.cat([x.new_zeros(*x.shape[:-2], n - x.shape[-2], x.shape[-1]), x], -2)


def merge(caches, total):
    """caches (each [b_i, ...] per layer) left-padded to a common length and stacked on the batch axis. total: the padded
    length every row's positions are counted against."""
    out = copy.deepcopy(caches[0])
    for i, layer in enumerate(out.layers):
        ls = [c.layers[i] for c in caches]
        if not getattr(ls[0], "is_initialized", False):
            continue
        n = max(l.keys.shape[-2] for l in ls)
        layer.keys = torch.cat([lpad(l.keys, n) for l in ls], 0)
        layer.values = torch.cat([lpad(l.values, n) for l in ls], 0)
        if layer.is_sliding:
            layer.cumulative_length = total
    return out


def unmerge(cache, keep, lens, window):
    """the rows `keep` of a merged cache, with the padding none of them needs trimmed. -> (cache, their lengths, total)"""
    c = copy.deepcopy(cache)
    c.batch_select_indices(torch.tensor(keep, device=c.layers[0].keys.device))
    lens = [lens[k] for k in keep]
    total = max(lens)
    for layer in c.layers:
        if not getattr(layer, "is_initialized", False):
            continue
        n = min(total, layer.keys.shape[-2]) if not layer.is_sliding else min(total, window - 1, layer.keys.shape[-2])
        layer.keys, layer.values = layer.keys[..., -n:, :].contiguous(), layer.values[..., -n:, :].contiguous()
        if layer.is_sliding:
            layer.cumulative_length = total
    return c, lens, total


def batched_step(lm, past, toks, lens, total):
    """one decode step of every row: [B, 1] tokens, the 2-D mask past + 1 wide, each row's own position."""
    dev = lm.get_input_embeddings().weight.device
    am = torch.zeros(len(toks), total + 1, dtype=torch.long, device=dev)
    for b, n in enumerate(lens):
        am[b, total - n:] = 1
    res = lm(input_ids=torch.tensor([[t] for t in toks], device=dev), past_key_values=past, use_cache=True,
             attention_mask=am, position_ids=torch.tensor([[n] for n in lens], device=dev))
    return res.last_hidden_state[:, -1], res.past_key_values


class Batcher:
    """The model thread's chats: submit() from any thread; tick() on the model thread with the server lock held."""

    def __init__(self, model, max_chats, max_tokens):
        self.model, self.max_chats, self.max_tokens = model, max_chats, max_tokens
        self.waiting, self.lock = deque(), threading.Lock()
        self.prefilling, self.active, self.past, self.lens, self.total = None, [], None, [], 0
        self.trace = None   # tests: trace(job, logits) for every row's every step

    def submit(self, job):
        with self.lock:
            self.waiting.append(job)
        return job.future

    def busy(self):
        return bool(self.waiting or self.prefilling or self.active)

    def close(self, err):
        """every waiting and active chat gets `err`; the batch cache is dropped"""
        with self.lock:
            jobs, self.waiting = list(self.waiting), deque()
        for j in jobs + ([self.prefilling] if self.prefilling else []) + self.active:
            if not j.future.done():
                j.future.set_exception(err)
        self.prefilling, self.active, self.past, self.lens, self.total = None, [], None, [], 0

    def _admit(self):
        if self.prefilling or not self.waiting or len(self.active) >= self.max_chats:
            return
        load = sum(j.length + oc.completion_limit(j.req) for j in self.active)
        with self.lock:
            j = self.waiting[0]
            if self.active and load + j.length + oc.completion_limit(j.req) > self.max_tokens:
                return                                    # it waits: the batch would hold too many tokens
            self.prefilling = self.waiting.popleft()

    def _prefill_chunk(self):
        """one PREFILL_STEP chunk of the chat being prefilled, as pieces_torch reads its prompt"""
        j, lm = self.prefilling, self.model.lm
        dev = lm.get_input_embeddings().weight.device
        res = lm(input_ids=torch.tensor([j.ids[j.fed:j.fed + oc.PREFILL_STEP]], device=dev), past_key_values=j.past, use_cache=True)
        j.past, j.fed = res.past_key_values, j.fed + oc.PREFILL_STEP
        if j.fed >= len(j.ids):
            j.h, self.prefilling = res.last_hidden_state[0, -1], None
            if not self.active:                           # alone: its own cache, today's step
                self.active, self.lens, self.total = [j], [j.length], j.length
            else:                                         # joins the batch: from now on every row shares steps
                for x in self.active + [j]:
                    x.cobatched = True
                total = max(self.total, j.length)
                base = self.past if self.past is not None else self.active[0].past
                self.past = merge([base, j.past], total)
                j.past = None
                if len(self.active) == 1:
                    self.active[0].past = None
                self.active, self.lens, self.total = self.active + [j], self.lens + [j.length], total

    def _emit(self, j, token):
        """pieces_torch's per-token arithmetic for one row -> (piece, "length" at the limit, else None)"""
        j.out.append(token)
        decoded = j.tok.decode(j.out)
        piece = "" if decoded.endswith("�") else decoded[len(j.text):]   # a character still incomplete waits for its next token
        j.text = j.text if decoded.endswith("�") else decoded
        return piece, ("length" if len(j.out) == oc.completion_limit(j.req) else None)

    def _step(self):
        lm, rows = self.model.lm, self.active
        logits = [oc.next_logits(lm, j.h) for j in rows]
        if self.trace is not None:
            for j, z in zip(rows, logits):
                self.trace(j, z)
        toks, done = [], []
        for j, z in zip(rows, logits):
            t = oc.sample(z, j.req.temperature, j.req.top_p)
            if t in j.eos:                                # pieces_torch: "", the count so far, "stop"
                j.reply.feed("", len(j.out), "stop")
                done.append(j); toks.append(None); continue
            piece, ended = self._emit(j, t)
            stop = j.reply.feed(piece, len(j.out), ended)
            if ended or stop or j.cancel.is_set():
                done.append(j); toks.append(None); continue
            toks.append(t)
        live = [(j, t) for j, t in zip(rows, toks) if j not in done]
        self._retire(done)
        if not live:
            return
        if len(self.active) == 1 and not self.active[0].cobatched:   # alone, never co-batched: today's exact step
            j, t = live[0]
            res = lm(input_ids=torch.tensor([[t]], device=j.h.device), past_key_values=j.past, use_cache=True)
            j.past, j.h = res.past_key_values, res.last_hidden_state[0, -1]
            self.lens = [self.lens[0] + 1]; self.total = self.lens[0]
            return
        if len(self.active) == 1:                         # alone again after sharing: its own trimmed cache, today's step
            j, t = live[0]
            res = lm(input_ids=torch.tensor([[t]], device=j.h.device), past_key_values=self.past, use_cache=True)
            self.past, j.h = res.past_key_values, res.last_hidden_state[0, -1]
            self.lens = [self.lens[0] + 1]; self.total = self.lens[0]
            return
        try:
            h, self.past = batched_step(lm, self.past, [t for _, t in live], self.lens, self.total)
        except Exception as e:                            # the caches may be half-advanced: no row continues on them
            self._fail(self.active, e)
            return
        for i, (j, _) in enumerate(live):
            j.h = h[i]
        self.lens, self.total = [n + 1 for n in self.lens], self.total + 1

    def _retire(self, done):
        if not done:
            return
        for j in done:
            if not j.future.done():
                j.future.set_result(oc.finish_chat(j.req, j.reply, j.p.prompt_tokens, 0, j.t, j.model_name))
        keep = [i for i, j in enumerate(self.active) if j not in done]
        if not keep:
            self.active, self.past, self.lens, self.total = [], None, [], 0
            return
        if self.past is not None:                         # a merged batch: keep the remaining rows, trim their padding
            self.past, self.lens, self.total = unmerge(self.past, keep, self.lens, self.model.lm.config.sliding_window)
        self.active = [self.active[i] for i in keep]

    def _fail(self, jobs, err):
        for j in jobs:
            if not j.future.done():
                j.future.set_exception(err)
        self.active, self.past, self.lens, self.total = [], None, [], 0

    def tick(self, between=lambda: None):
        """one model-thread tick, adapter off: admit, one prefill chunk, the waiting decisions, one decode step"""
        self._admit()
        with self.model.adapter(False):
            if self.prefilling is not None:
                try:
                    self._prefill_chunk()
                except Exception as e:                    # its own cache only: the batch is untouched
                    j, self.prefilling = self.prefilling, None
                    j.future.set_exception(e)
            between()
            if self.active:
                self._step()
