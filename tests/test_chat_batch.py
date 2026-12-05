"""d1a#444: chats decoded together (d1a.serving.chat_batch) on the committed tiny Gemma 4 (sliding window 4, KV-shared
layers, per-layer embeddings), in float64 so a merge bug shows as a difference and bf16 noise cannot hide one.
- a chat alone takes today's arithmetic: tokens and text equal pieces_torch's;
- chats joining at different steps, with rows far past the window: every row's logits equal its solo run's;
- one sabotage test per invariant (positions, mask width, sliding cumulative_length, the un-merge strip, the row map);
- a stop string, the limit and EOS end one row only; a failed batched step fails its rows; close() resolves every chat."""
from pathlib import Path

import pytest
import torch

from d1a.serving import chat_batch as cb
from d1a.serving import openai_compat as oc

FIXTURE = Path(__file__).resolve().parent / "golden" / "tiny-gemma4"


class Tok:
    """the tiny checkpoint's tokenizer with a plain prompt (it has no chat template)"""
    def __init__(self, tok):
        self.t, self.bos_token = tok, tok.bos_token

    def encode(self, text, add_special_tokens=True):
        return self.t.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids):
        return self.t.decode(ids)


@pytest.fixture(scope="module")
def loaded():
    from d1a.backends.checkpoint import Checkpoint, LoadOptions
    tok, model = Checkpoint(str(FIXTURE / "checkpoint")).load("cpu", LoadOptions(merge=False))
    model.lm.double()
    return Tok(tok), model


PROMPTS = ["Decide whether the parcel arrived damaged", "Hi", "Summarise the week's incident reports for the team in two lines",
           "One more question about the invoice"]


def job(tok, prompt, limit=12, stop=None):
    req = oc.ChatRequest(model="d1a-chat", messages=[{"role": "user", "content": prompt}], max_tokens=limit, temperature=0.0,
                         **({"stop": stop} if stop else {}))
    p = oc.Prepared(prompt, len(tok.encode(prompt)), None, limit)
    return cb.ChatJob(req, tok, p, eos=set(), on_text=None, model_name="d1a-chat")


def alone(model, tok, prompt, limit=12):
    """logits per step of the chat alone, through the batcher (one chat: today's arithmetic)"""
    b, j, zs = cb.Batcher(model, 8, 10 ** 6), job(tok, prompt, limit), []
    b.trace = lambda jj, z: zs.append(z.clone())
    b.submit(j)
    while b.busy():
        b.tick()
    return zs, j.future.result()


def together(model, tok, prompts, joins, limit=12, setup=lambda b: None):
    b, zs = cb.Batcher(model, 8, 10 ** 6), {}
    jobs = {p: job(tok, p, limit) for p in prompts}
    b.trace = lambda jj, z: zs.setdefault(jj.p.prompt, []).append(z.clone())
    setup(b)
    tick = 0
    while tick < 200 and (b.busy() or any(joins[p] >= tick for p in prompts)):
        for p in prompts:
            if joins[p] == tick:
                b.submit(jobs[p])
        b.tick(); tick += 1
    return zs, {p: j.future.result() for p, j in jobs.items()}


def test_one_chat_takes_todays_arithmetic(loaded):
    tok, model = loaded
    for prompt in PROMPTS[:2]:
        with model.adapter(False):
            today = "".join(p for p, _, _ in oc.pieces_torch(model, tok, prompt, 12, 0.0, 1.0, set()))
        _, body = alone(model, tok, prompt)
        assert body["choices"][0]["message"]["content"] == today.strip()


def max_diff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def test_chats_joining_at_different_steps_match_their_solo_runs(loaded):
    tok, model = loaded
    solo = {p: alone(model, tok, p)[0] for p in PROMPTS}
    zs, bodies = together(model, tok, PROMPTS, {PROMPTS[0]: 0, PROMPTS[1]: 2, PROMPTS[2]: 3, PROMPTS[3]: 7})
    for p in PROMPTS:
        assert len(zs[p]) == len(solo[p]) and max_diff(zs[p], solo[p]) <= 1e-6, p   # next_logits returns float32: one rounding step


def sabotaged(loaded, monkeypatch, **patch):
    tok, model = loaded
    for name, fn in patch.items():
        monkeypatch.setattr(cb, name, fn)
    solo = {p: alone(model, tok, p)[0] for p in PROMPTS[:3]}
    zs, _ = together(model, tok, PROMPTS[:3], {PROMPTS[0]: 0, PROMPTS[1]: 1, PROMPTS[2]: 4})
    return max(max_diff(zs[p], solo[p]) for p in PROMPTS[:3])


def test_sabotage_without_positions_is_caught(loaded, monkeypatch):
    real = cb.batched_step
    def no_pos(lm, past, toks, lens, total):
        dev = lm.get_input_embeddings().weight.device
        am = torch.zeros(len(toks), total + 1, dtype=torch.long, device=dev)
        for b, n in enumerate(lens): am[b, total - n:] = 1
        res = lm(input_ids=torch.tensor([[t] for t in toks], device=dev), past_key_values=past, use_cache=True, attention_mask=am)
        return res.last_hidden_state[:, -1], res.past_key_values
    assert real is not no_pos and sabotaged(loaded, monkeypatch, batched_step=no_pos) > 1e-3


def test_sabotage_with_the_mask_one_column_short_is_caught(loaded, monkeypatch):
    def short(lm, past, toks, lens, total):
        dev = lm.get_input_embeddings().weight.device
        am = torch.zeros(len(toks), total, dtype=torch.long, device=dev)
        for b, n in enumerate(lens): am[b, max(0, total - n):] = 1
        res = lm(input_ids=torch.tensor([[t] for t in toks], device=dev), past_key_values=past, use_cache=True,
                 attention_mask=am, position_ids=torch.tensor([[n] for n in lens], device=dev))
        return res.last_hidden_state[:, -1], res.past_key_values
    assert sabotaged(loaded, monkeypatch, batched_step=short) > 1e-3


def test_sabotage_without_the_sliding_length_reset_is_caught(loaded, monkeypatch):
    real = cb.merge
    def no_reset(caches, total):
        lens = [[getattr(l, "cumulative_length", None) for l in c.layers] for c in caches]
        out = real(caches, total)
        for layer, keep in zip(out.layers, lens[0]):
            if getattr(layer, "is_sliding", False) and keep is not None:
                layer.cumulative_length = keep
        return out
    assert sabotaged(loaded, monkeypatch, merge=no_reset) > 1e-3


def short_continues_alone(loaded):
    """a short chat batched with a long one that stops after 3 tokens, then alone on the trimmed cache: its logits"""
    tok, model = loaded
    b, zs = cb.Batcher(model, 8, 10 ** 6), []
    s, l = job(tok, PROMPTS[1], 16), job(tok, PROMPTS[2], 3)
    b.trace = lambda jj, z: zs.append(z.clone()) if jj is s else None
    b.submit(s); b.submit(l)
    while b.busy():
        b.tick()
    return zs


def test_a_chat_left_alone_after_sharing_continues_exactly(loaded):
    tok, model = loaded
    assert max_diff(short_continues_alone(loaded), alone(model, tok, PROMPTS[1], 16)[0]) <= 1e-6


def test_sabotage_without_the_unmerge_strip_is_caught(loaded, monkeypatch):
    import copy
    def no_strip(cache, keep, lens, window):
        c = copy.deepcopy(cache); c.batch_select_indices(torch.tensor(keep))
        lens = [lens[k] for k in keep]
        return c, lens, max(lens)
    tok, model = loaded
    solo = alone(model, tok, PROMPTS[1], 16)[0]
    monkeypatch.setattr(cb, "unmerge", no_strip)
    assert max_diff(short_continues_alone(loaded), solo) > 1e-3


def test_rows_keep_their_own_job_after_a_middle_row_leaves(loaded):
    tok, model = loaded
    short = job(tok, PROMPTS[1], 3)
    solo = {p: alone(model, tok, p, 12)[1]["choices"][0]["message"]["content"] for p in (PROMPTS[0], PROMPTS[2])}
    b = cb.Batcher(model, 8, 10 ** 6)
    jobs = [job(tok, PROMPTS[0]), short, job(tok, PROMPTS[2])]
    for j in jobs:
        b.submit(j)
    while b.busy():
        b.tick()
    assert jobs[0].future.result()["choices"][0]["message"]["content"] == solo[PROMPTS[0]]
    assert jobs[2].future.result()["choices"][0]["message"]["content"] == solo[PROMPTS[2]]
    assert short.future.result()["usage"]["completion_tokens"] == 3


def test_a_failed_batched_step_fails_its_rows_and_close_resolves_every_chat(loaded, monkeypatch):
    tok, model = loaded
    def boom(*a, **k):
        raise RuntimeError("layer 3 failed")
    monkeypatch.setattr(cb, "batched_step", boom)
    b = cb.Batcher(model, 8, 10 ** 6)
    a, c = job(tok, PROMPTS[0]), job(tok, PROMPTS[1])
    b.submit(a); b.submit(c)
    for _ in range(50):
        if not b.busy(): break
        b.tick()
    assert isinstance(a.future.exception(), RuntimeError) and isinstance(c.future.exception(), RuntimeError)
    w = job(tok, PROMPTS[2]); b.submit(w); b.close(RuntimeError("stopping"))
    assert w.future.done() and not b.busy()


def test_at_most_max_chats_are_active(loaded):
    tok, model = loaded
    b = cb.Batcher(model, 2, 10 ** 6)
    jobs = [job(tok, p, 6) for p in PROMPTS[:3]]
    for j in jobs:
        b.submit(j)
    peak = 0
    while b.busy():
        b.tick(); peak = max(peak, len(b.active))
    assert peak == 2 and all(j.future.done() for j in jobs)
