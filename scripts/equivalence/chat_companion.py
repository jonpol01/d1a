"""Chat on PyTorch with and without a companion model (d1a/serving/chat_companion.py, #458), on real weights: time, text and
the longest wait of a decision. In a process of its own; it never talks to a running server.

  python scripts/equivalence/chat_companion.py <LoRA run> <companion: folder or repo@commit> [--words 200] [--out result.json]

Made-up chats only. Each kind is answered by the server's own generate_chat, with and without the companion in turns
(off on, on off, off on), after one answer that is not counted. Reported for each kind, at temperature 0 and drawn with a seed:
- time: the middle of three answers each way, and how far the three lie apart;
- text: is every token the same? If not, the first other token, and at that place, with the same text before it, the two
  best scores without the companion and how far the scores of the two ways lie apart. Rounding shows as a small distance;
- wait: the longest and the middle time between two places where a waiting decision is answered, the prompt's reading left out.
Then the parts of a round: the main model's step, a guess, and scoring one or several tokens against the vocabulary."""
import argparse
import json
import statistics as st
import time
from dataclasses import replace

import torch

from d1a.backends.checkpoint import Checkpoint, LoadOptions
from d1a.backends.device import default_device, sync
from d1a.eval.suite import write_json
from d1a.serving import chat_companion, openai_compat as oc

TOOLS = [{"type": "function", "function": {"name": "find_stock", "description": "Look up how many pieces of an item are on the shelves",
                                           "parameters": {"type": "object", "properties": {"item": {"type": "string"}, "depot": {"type": "string"}}, "required": ["item"]}}}]
NOTE = "The depot opens at nine and closes at six. Parcels above twenty kilograms go to gate four, the others to gate two. 倉庫の棚は毎週金曜日に数え直します。 "
CRATES = "How many blue crates are left in the north depot?"
CALL = {"id": "call_1", "type": "function", "function": {"name": "find_stock", "arguments": '{"item": "blue crate", "depot": "north"}'}}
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


def answer(model, tok, chat, words, temperature, companion, scores=None, seed=7):
    """One answer -> its tokens, seconds, and the milliseconds between the places where a decision can come in. scores: a list
    that receives each token's scores (slower: not for timing)."""
    messages, tools = chat
    drew, at, sample = [], [], oc.sample

    def keep(logits, *a):
        if scores is not None: scores.append(logits.float().cpu())
        drew.append(sample(logits, *a))
        return drew[-1]
    req = oc.ChatRequest(messages=messages, tools=tools, temperature=temperature, top_p=0.95 if temperature else 1.0, max_tokens=words)
    torch.manual_seed(seed)
    oc.sample = keep
    try:
        t = time.perf_counter()
        body = oc.generate_chat(model, tok, req, between=lambda: drew and at.append(time.perf_counter()), companion=companion)
        seconds = time.perf_counter() - t
    finally:
        oc.sample = sample
    return {"tokens": drew, "seconds": seconds, "waits": [(b - a) * 1000 for a, b in zip(at, at[1:])], "finish": body["choices"][0]["finish_reason"]}


def first_other(model, tok, chat, words, temperature, companion):
    """None when both ways draw the same tokens, else where they part and how close the scores were there."""
    a, b = [], []
    off, on = (answer(model, tok, chat, words, temperature, c, s)["tokens"] for c, s in ((None, a), (companion, b)))
    i = next((i for i, (x, y) in enumerate(zip(off, on)) if x != y), None if len(off) == len(on) else min(len(off), len(on)))
    if i is None: return None
    best = a[i].topk(2)
    return {"token": i, "of": len(off), "without": off[i], "with": on[i], "best two without": best.indices.tolist(), "their distance": float(best.values[0] - best.values[1]),
            "distance of the two tokens": float(a[i][off[i]] - a[i][on[i]]), "scores apart, largest": float((a[i] - b[i]).abs().max()), "scores apart, at the best two": float((a[i] - b[i])[best.indices].abs().max())}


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
                "scoring 1 token": ms(lambda: int(oc.next_logits(lm, hidden[0]).argmax())), f"scoring {many} together": ms(lambda: oc.next_logits(lm, hidden).argmax(-1).tolist()),
                "together: same best tokens": bool((one.argmax(-1) == together.argmax(-1)).all()), "together: scores apart, largest": float((one - together).abs().max())}


def run(model, tok, companion, words=200, chats=CHATS, say=print):
    out = {"kinds": {}}
    for name, chat in chats.items():
        for way, temperature in (("temperature 0", 0.0), ("drawn", 1.0)):
            answer(model, tok, chat, words, temperature, companion)   # not counted
            got = {False: [], True: []}
            for on in (False, True, True, False, False, True):
                got[on].append(answer(model, tok, chat, words, temperature, companion if on else None))
            off, on = ({"seconds": st.median(x["seconds"] for x in g), "apart": max(x["seconds"] for x in g) / min(x["seconds"] for x in g) - 1, "tokens": len(g[0]["tokens"]), "finish": g[0]["finish"],
                        "longest wait, ms": max(max(x["waits"], default=0) for x in g), "middle wait, ms": st.median(w for x in g for w in x["waits"] or [0])} for g in (got[False], got[True]))
            r = out["kinds"][f"{name}, {way}"] = {"without": off, "with": on, "repeats give the same tokens": all(x["tokens"] == g[0]["tokens"] for g in got.values() for x in g),
                                                  "less time": 1 - (on["seconds"] / on["tokens"]) / (off["seconds"] / off["tokens"]), "first other token": first_other(model, tok, chat, words, temperature, companion)}
            other = r["first other token"]
            say(f"{name}, {way}: {off['tokens']} tokens, {off['seconds']:.2f} s -> {on['seconds']:.2f} s ({r['less time']:.0%} less a token), longest wait {off['longest wait, ms']:.0f} -> {on['longest wait, ms']:.0f} ms, "
                + ("the same text" if other is None else f"another token at {other['token']}: {other['distance of the two tokens']:.3f} apart, rounding {other['scores apart, largest']:.3f}"), flush=True)
    k = out["kinds"].values()
    a, b = (sum(r[w]["seconds"] / r[w]["tokens"] * r["without"]["tokens"] for r in k) for w in ("without", "with"))
    out["all"] = {"less time": 1 - b / a, "worst kind": min(r["less time"] for r in k), "same text": sum(r["first other token"] is None for r in k), "kinds": len(k),
                  "longest wait, ms": [max(r[w]["longest wait, ms"] for r in k) for w in ("without", "with")]}
    out["parts, ms"] = parts(model, companion)
    say(json.dumps({x: out[x] for x in ("all", "parts, ms")}, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run"); p.add_argument("companion"); p.add_argument("--words", type=int, default=200); p.add_argument("--device", default=default_device()); p.add_argument("--out")
    a = p.parse_args()
    opts = replace(LoadOptions.from_env(), backend="torch", merge=False)
    if a.device != "cpu" and opts.dtype is None: opts = replace(opts, dtype=torch.bfloat16)   # as the server loads it
    tok, model = Checkpoint(a.run).load(a.device, opts)
    out = run(model, tok, chat_companion.load_companion(a.companion, model.lm), a.words)
    if a.out: write_json(a.out, out)


if __name__ == "__main__":
    main()
