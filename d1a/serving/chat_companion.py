"""Faster chat on PyTorch with Gemma 4's companion model (#458), off unless D1A_CHAT_COMPANION names one. The companion
guesses the next AHEAD tokens of a reply from the main model's last hidden state and key/value cache, and the main model
reads all of them in one step, which takes about as long as reading one.

The main model still draws every token, from its own logits and in the same order as without a companion. A guess only
saves the step that would have read that token: once the drawn token is another one, the guesses from there on are cut out
of the cache. So a wrong guess costs time, not text. (On a GPU a step that reads several tokens can round differently from
one that reads a single token, so two tokens in a near-tie can swap.)"""
import os

AHEAD = 3   # tokens guessed a round: more gain almost nothing, and lose when scoring a token against the vocabulary is slow (#458)


def load_companion(where, lm):
    """The companion model `where` names, a folder or `<Hub repo>@<revision>` (a repo without one is refused: a new commit
    there must not change a running service), on lm's device and in its precision. ValueError when it was made for another
    model."""
    from transformers import Gemma4AssistantForCausalLM
    repo, _, revision = (where, "", None) if os.path.isdir(where) else where.partition("@")
    if revision == "":
        raise ValueError(f"D1A_CHAT_COMPANION={where}: name a folder, or a Hub repo with its revision (<repo>@<commit>)")
    embed = lm.get_input_embeddings().weight
    companion = Gemma4AssistantForCausalLM.from_pretrained(repo, revision=revision, dtype=embed.dtype).to(embed.device).eval()
    made_for, ours = (companion.vocab_size, companion.backbone_hidden_size), (lm.config.vocab_size, lm.config.hidden_size)
    if made_for != ours:
        raise ValueError(f"D1A_CHAT_COMPANION={where} was made for a model with (vocabulary, hidden size) {made_for}, this one has {ours}")
    return companion


def guess(companion, embed, token, hidden, shared, at, count):
    """`count` tokens after `token`, the reply's latest, at position `at`. hidden: the main model's last hidden state one
    position earlier (it drew `token`); shared: its key/value states up to there."""
    import torch
    out, last, position = [], torch.tensor([[token]], device=hidden.device), torch.tensor([[at]], device=hidden.device)
    for _ in range(count):
        r = companion(inputs_embeds=torch.cat([embed(last), hidden], -1), position_ids=position, shared_kv_states=shared)
        last, hidden = r.logits.argmax(-1), r.last_hidden_state
        out.append(last)
    return torch.cat(out, 1)[0].tolist() if out else []


def tokens(lm, companion, res, at, limit, draw, between, stats):
    """The reply's tokens one by one, at most `limit`. res: the pass that read the prompt's end, with return_shared_kv_states;
    at: the prompt's length; draw: a last hidden state (hidden size) -> the token drawn from it. between is also called
    after the guesses, so a waiting decision never waits for them and the main model's step together. stats["guessed"] and
    stats["right"] count the guesses."""
    import torch
    past, embed, hidden, shared = res.past_key_values, lm.get_input_embeddings(), res.last_hidden_state[:, -1:], res.shared_kv_states
    past.activate_past_recording()   # the sliding-window layers keep what falls out of the window until crop: a cut needs it back
    token, n = draw(hidden[0, -1]), 1
    yield token
    while n < limit:
        guesses = guess(companion, embed, token, hidden, shared, at + n - 1, min(AHEAD, limit - n - 1))
        between()
        res = lm(input_ids=torch.tensor([[token, *guesses]], device=hidden.device), past_key_values=past, use_cache=True, return_shared_kv_states=True)
        stats["guessed"] = stats.get("guessed", 0) + len(guesses)
        for i in range(len(guesses) + 1):
            token = draw(res.last_hidden_state[0, i])
            right = i < len(guesses) and token == guesses[i]
            if not right:   # the cache keeps what was read before this token: the guesses from here on go
                gone = len(guesses) - i
                past.crop(-gone)
                hidden, shared = res.last_hidden_state[:, i:i + 1], {k: tuple(x[:, :, :x.shape[2] - gone] for x in kv) for k, kv in res.shared_kv_states.items()}
            stats["right"] = stats.get("right", 0) + right
            n += 1
            yield token
            if not right:
                break
