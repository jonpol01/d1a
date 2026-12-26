"""Chat on PyTorch with and without a companion model (d1a/serving/chat_companion.py, #458), on real weights: time, text, how
long a decision waits, and the decisions themselves. In a process of its own; it never talks to a running server.

  python scripts/equivalence/chat_companion.py <LoRA run> <companion: folder or repo@commit> [--words 200] [--out result.json]

Four parts, saved to --out as each one ends:
1. parts: what a round costs: the main model's step, the guesses, scoring one or several tokens against the vocabulary.
2. kinds: made-up chats, answered by the server's own generate_chat in three ways, in turns, after one answer that is not
   counted: "without" the companion, "with" it, and "together", which also scores a round's tokens in one go (only here:
   the server scores them one by one). For each kind, at temperature 0 and drawn with a seed:
   - time: the middle of three answers each way, and how far the three lie apart;
   - text: is every token the one drawn without the companion? If not, the first other token and, at that place, with the
     same text before it, how close the two tokens were and how far the scores of the two ways lie apart (rounding).
3. waits: made-up decisions that come in at random moments of a long chat, through the server's own queue and model thread
   (serve.Server), without and with the companion in turns: how long each waited for its pass, and is its answer the same?
4. suites: every record of the card suites' development partitions, once with no chat and no companion, once in the middle
   of a chat with it: are the probabilities the same?"""
import argparse
import json
import random
import statistics as st
import time
from dataclasses import replace

import torch

from d1a.backends.checkpoint import Checkpoint, LoadOptions
from d1a.backends.device import default_device, sync
from d1a.eval.suite import load_split, write_json
from d1a.serving import chat_companion, openai_compat as oc, serve
from d1a.training.data import materialize

TOOLS = [{"type": "function", "function": {"name": "find_stock", "description": "Look up how many pieces of an item are on the shelves",
                                           "parameters": {"type": "object", "properties": {"item": {"type": "string"}, "depot": {"type": "string"}}, "required": ["item"]}}}]
NOTE = "The depot opens at nine and closes at six. Parcels above twenty kilograms go to gate four, the others to gate two. 倉庫の棚は毎週金曜日に数え直します。 "
CRATES = "How many blue crates are left in the north depot?"
CALL = {"id": "call_1", "type": "function", "function": {"name": "find_stock", "arguments": '{"item": "blue crate", "depot": "north"}'}}
CARD_SUITES = ("v7/decision-v7", "v4/transfer-v4", "hard-v1", "devtools-v1", "documents-v1")
WAYS = ("without", "with", "together")
user = lambda text: {"role": "user", "content": text}
CHATS = {
    "short question": ([user("What does a pallet jack do?")], None),
    "long answer": ([user("Explain step by step how a small warehouse should organise a yearly stock count.")], None),
    "code": ([user("Write a Python function that merges two sorted lists of orders by due date, with a docstring and three asserts.")], None),
    "Japanese": ([user("小さな倉庫で在庫の数え間違いを減らす方法を、順番に説明してください。")], None),
    "tool call": ([user(CRATES)], TOOLS),
    "turn after a tool call": ([user(CRATES), {"role": "assistant", "content": None, "tool_calls": [CALL]}, {"role": "tool", "tool_call_id": "call_1", "content": '{"pieces": 14}'}], TOOLS),
    "long prompt": ([user(NOTE * 40 + "\nSummarise the rules above in five short points.")], None),
}


class Together:
    """next_logits for "together": the first token drawn of a step scores all of the step's tokens, the others read theirs."""
    def __init__(self): self.step, self.scores, self.one = None, None, oc.next_logits

    def __call__(self, lm, hidden):
        step = hidden._base   # the last hidden states of the step this token belongs to: (1, tokens, size)
        if step is None or not 1 < step.shape[1] <= chat_companion.AHEAD + 1: return self.one(lm, hidden)
        if self.step is not step: self.step, self.scores = step, self.one(lm, step[0])
        return self.scores[(hidden.storage_offset() - step.storage_offset()) // step.shape[2]]


def answer(model, tok, chat, words, temperature, way, companion, scores=None, seed=7):
    """One answer -> its tokens, seconds and end. scores: a list that receives each token's scores (slower: not for timing)."""
    messages, tools = chat
    drew, sample, one = [], oc.sample, oc.next_logits

    def keep(logits, *a):
        if scores is not None: scores.append(logits.float().cpu())
        drew.append(sample(logits, *a))
        return drew[-1]
    req = oc.ChatRequest(messages=messages, tools=tools, temperature=temperature, top_p=0.95 if temperature else 1.0, max_tokens=words)
    torch.manual_seed(seed)
    oc.sample = keep
    if way == "together": oc.next_logits = Together()
    try:
        t = time.perf_counter()
        body = oc.generate_chat(model, tok, req, companion=None if way == "without" else companion)
        seconds = time.perf_counter() - t
    finally:
        oc.sample, oc.next_logits = sample, one
    return {"tokens": drew, "seconds": seconds, "finish": body["choices"][0]["finish_reason"]}


def first_other(model, tok, chat, words, temperature, companion):
    """{way: None when it draws the tokens drawn without the companion, else where they part and how close the scores were}."""
    kept = {way: [] for way in WAYS}
    drew = {way: answer(model, tok, chat, words, temperature, way, companion, kept[way])["tokens"] for way in WAYS}
    off, a, out = drew["without"], kept["without"], {}
    for way in WAYS[1:]:
        on, b = drew[way], kept[way]
        i = next((i for i, (x, y) in enumerate(zip(off, on)) if x != y), None)
        same = [float((x - y).abs().max()) for x, y in zip(a[:i], b[:i])]   # up to there both read the same text
        out[way] = {"rounding before, largest": max(same, default=0.0), "other": None if i is None else {
            "token": i, "of": len(off), "without": off[i], way: on[i], "the two tokens' scores apart": float(a[i][off[i]] - a[i][on[i]]),
            "their scores apart in the two ways": float((a[i] - b[i])[[off[i], on[i]]].abs().max())}}
    return out


def kinds(model, tok, companion, words, chats=CHATS, say=print):
    out = {}
    for name, chat in chats.items():
        for how, temperature in (("temperature 0", 0.0), ("drawn", 1.0)):
            for way in WAYS[:2]: answer(model, tok, chat, words, temperature, way, companion)   # not counted
            got = {way: [] for way in WAYS}
            for turn in range(3):
                for way in WAYS[turn:] + WAYS[:turn]: got[way].append(answer(model, tok, chat, words, temperature, way, companion))
            r = {way: {"seconds": st.median(x["seconds"] for x in g), "apart": max(x["seconds"] for x in g) / min(x["seconds"] for x in g) - 1, "tokens": len(g[0]["tokens"]),
                       "finish": g[0]["finish"], "repeats the same": all(x["tokens"] == g[0]["tokens"] for x in g)} for way, g in got.items()}
            a_token = {way: r[way]["seconds"] / r[way]["tokens"] for way in WAYS}   # a reply that parts can be longer or shorter
            r["less time"] = {way: 1 - a_token[way] / a_token["without"] for way in WAYS[1:]}
            r["text"] = first_other(model, tok, chat, words, temperature, companion)
            out[f"{name}, {how}"] = r
            say(f"{name}, {how}: {r['without']['tokens']} tokens, {r['without']['seconds']:.2f} s; " + "; ".join(
                f"{way} {r['less time'][way]:.0%} less time, " + ("same text" if (o := r["text"][way]["other"]) is None else f"another token at {o['token']}, {o["the two tokens' scores apart"]:.3f} apart")
                for way in WAYS[1:]), flush=True)
    whole = {way: sum(r[way]["seconds"] / r[way]["tokens"] * r["without"]["tokens"] for r in out.values()) for way in WAYS}
    total = {way: {"less time": 1 - whole[way] / whole["without"], "worst kind": min(r["less time"][way] for r in out.values()), "same text": {
        how: f"{sum(r['text'][way]['other'] is None for k, r in out.items() if k.endswith(how))} of {sum(k.endswith(how) for k in out)}" for how in ("temperature 0", "drawn")}} for way in WAYS[1:]}
    say(json.dumps(total, indent=1), flush=True)
    return {"all": total, "each": out}


def parts(model, companion, times=30):
    """Milliseconds of the parts of a round, the middle of `times`: a step that reads 1 and AHEAD + 1 tokens after a prompt of 500,
    AHEAD guesses, scoring 1 token and AHEAD + 1 together, and whether scoring together gives the same scores."""
    lm = model.lm
    embed = lm.get_input_embeddings()
    dev, many = embed.weight.device, chat_companion.AHEAD + 1

    def ms(f):
        out = []
        for _ in range(times + 1):
            sync(dev.type); t = time.perf_counter(); f(); sync(dev.type); out.append((time.perf_counter() - t) * 1000)
        return round(st.median(out[1:]), 2)
    with torch.no_grad(), model.adapter(False):
        ids = torch.arange(500, device=dev)[None] % embed.weight.shape[0]
        res = lm(input_ids=ids, use_cache=True, return_shared_kv_states=True)
        past, hidden, shared = res.past_key_values, res.last_hidden_state[0, -many:], res.shared_kv_states
        step = {n: ms(lambda: lm(input_ids=ids[:, :n], past_key_values=past, use_cache=True)) for n in (1, many)}
        one, together = torch.stack([oc.next_logits(lm, h) for h in hidden]), oc.next_logits(lm, hidden)
        return {"step, 1 token": step[1], f"step, {many} tokens": step[many],
                f"{many - 1} guesses": ms(lambda: chat_companion.guess(companion, embed, 1, hidden[None, -1:], shared, 500, many - 1)),
                "scoring 1 token": ms(lambda: int(oc.next_logits(lm, hidden[0]).argmax())), f"scoring {many} one by one": ms(lambda: [int(oc.next_logits(lm, h).argmax()) for h in hidden]),
                f"scoring {many} together": ms(lambda: oc.next_logits(lm, hidden).argmax(-1).tolist()),
                "together: same best tokens": bool((one.argmax(-1) == together.argmax(-1)).all()), "together: scores apart, largest": float((one - together).abs().max())}


class Chatting:
    """A long chat after another on the server's model thread for as long as the block runs, as chat requests are run."""
    def __init__(self, server, companion, words): self.server, self.companion, self.words, self.on, self.chats = server, companion, words, True, 0

    def one(self):
        self.chats += 1
        req = oc.ChatRequest(messages=CHATS["long answer"][0], temperature=0, max_tokens=self.words)
        done = self.server.run_task(lambda model, tok: oc.generate_chat(model, tok, req, between=self.between, companion=self.companion))
        done.add_done_callback(lambda f: self.on and not f.exception() and self.one())
        return done

    def between(self):
        self.started = True
        self.server.between_tokens()

    def __enter__(self):
        self.started, first = False, self.one()
        while not self.started: time.sleep(0.01); first.done() and first.result()
        return self

    def __exit__(self, *_):
        self.on = False
        self.server.run_task(lambda model, tok: None).result()   # after the chat that is running
        self.server.run_task(lambda model, tok: None).result()   # and one it may just have queued


def decide(server, rec):
    """One decision -> its probabilities, and the milliseconds it waited before its pass."""
    t = time.perf_counter()
    probs, stats = server.submit(rec, cache=False).result()
    return probs, (time.perf_counter() - t) * 1000 - stats["latency_ms"]


def far(a, b): return max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q))


def waits(server, companion, words, each=150, turns=4, say=print):
    """each * turns / 2 decisions a way, at moments drawn with a seed."""
    from d1a.core.api import SystemOneRequest, to_record
    recs = [to_record(SystemOneRequest.model_validate({"model": "d1a-latest", "state": f"A parcel of {n} kg arrived at gate {n % 4 + 1} with a torn corner. The driver says it was dry on the way.",
                                                       "questions": {"damaged": {"type": "noul", "instructions": "Did the parcel arrive damaged?"},
                                                                     "next": {"type": "choice", "instructions": "What should happen to it next?", "criteria": {"accept": "Take it in", "inspect": "Open and check it", "return": "Send it back"}}}}))[0] for n in range(2, 2 + each)]
    alone, out, rng = [decide(server, r)[0] for r in recs], {way: {"ms": [], "far": 0.0} for way in WAYS[:2]}, random.Random(458)
    for turn in range(turns):
        way = WAYS[(turn + turn // 2) % 2]   # without, with, with, without
        with Chatting(server, companion if way == "with" else None, words):
            for r, quiet in zip(recs, alone):
                time.sleep(rng.uniform(0, 0.25))
                probs, ms = decide(server, r)
                out[way]["ms"].append(ms); out[way]["far"] = max(out[way]["far"], far(probs, quiet))
    res = {way: {"decisions": len(x["ms"]), "longest, ms": max(x["ms"]), "five longest, ms": [round(y, 1) for y in sorted(x["ms"])[-5:]], "99 in 100 under, ms": sorted(x["ms"])[int(len(x["ms"]) * .99) - 1], "middle, ms": st.median(x["ms"]), "largest change of a probability": x["far"]} for way, x in out.items()}
    res["longest wait, with against without"] = res["with"]["longest, ms"] / res["without"]["longest, ms"] - 1
    say(json.dumps(res, indent=1), flush=True)
    return res


def suites(server, companion, words, names=CARD_SUITES, most=None, say=print):
    """In a drawn order, so a part of it already says something about every suite."""
    recs = [(s, materialize(r)) for s in names for r in load_split(f"evals/{s}", "development")]
    random.Random(458).shuffle(recs)
    recs = recs[:most]
    quiet = [decide(server, r)[0] for _, r in recs]
    out = {s: {"records": 0, "largest change of a probability": 0.0, "other answers": 0} for s in names}
    with Chatting(server, companion, words) as chat:
        for (s, r), was in zip(recs, quiet):
            now, x = decide(server, r)[0], out[s]
            x["records"] += 1
            x["largest change of a probability"] = max(x["largest change of a probability"], far(now, was))
            x["other answers"] += any(max(range(len(p)), key=p.__getitem__) != max(range(len(q)), key=q.__getitem__) for p, q in zip(now, was))
    res = {"chats meanwhile": chat.chats, "each": out}
    say(json.dumps(res, indent=1), flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run"); p.add_argument("companion"); p.add_argument("--words", type=int, default=200); p.add_argument("--device", default=default_device()); p.add_argument("--out")
    a = p.parse_args()
    opts = replace(LoadOptions.from_env(), backend="torch", merge=False)
    if a.device != "cpu" and opts.dtype is None: opts = replace(opts, dtype=torch.bfloat16)   # as the server loads it
    ck = Checkpoint(a.run)
    tok, model = ck.load(a.device, opts)
    companion, out = chat_companion.load_companion(a.companion, model.lm), {}

    def keep(name, result):
        out[name] = result
        if a.out: write_json(a.out, out, atomic=True)
    keep("parts, ms", parts(model, companion))
    print(json.dumps(out["parts, ms"], indent=1), flush=True)
    keep("kinds", kinds(model, tok, companion, a.words))
    server = serve.Server(ck, tok, model, a.device, release_date="1970-01-01")   # no port: its queue and its model thread only
    try:
        keep("waits", waits(server, companion, a.words))
        keep("suites", suites(server, companion, a.words))
    finally:
        server.close()


if __name__ == "__main__":
    main()
