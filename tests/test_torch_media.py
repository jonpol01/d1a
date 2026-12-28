"""The PyTorch text model reads a photo, a voice clip or a video as soft tokens in its state (#460), and answers as transformers'
own Gemma 4 does with the same weights and inputs. On a tiny random Gemma 4 with encoders, no download."""
import json
import shutil
from pathlib import Path

import pytest
import torch

GOLDEN = Path("tests/golden/tiny-gemma4/base")
IMAGE, VIDEO, AUDIO = 35, 36, 37   # placeholder ids: the last three of the tiny vocabulary, which no text below uses
RECORD = {"state": "abc abc", "questions": [{"instr": "a", "options": ["yes", "no"], "label": 0}, {"instr": "b", "options": ["a", "b", "c"], "label": 0}]}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """-> (transformers' whole model, the folder it is saved in)."""
    from transformers import AutoModelForImageTextToText, Gemma4Config
    text = json.loads((GOLDEN / "config.json").read_text(encoding="utf-8"))
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=16, position_embedding_size=64)
    audio = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, subsampling_conv_channels=(8, 4), output_proj_dims=32)
    config = Gemma4Config(text_config=text, vision_config=vision, audio_config=audio, image_token_id=IMAGE, video_token_id=VIDEO, audio_token_id=AUDIO)
    torch.manual_seed(0)
    full = AutoModelForImageTextToText.from_config(config, dtype=torch.float32, attn_implementation="eager").eval()
    out = tmp_path_factory.mktemp("tiny")
    full.save_pretrained(out)
    for f in GOLDEN.glob("tokenizer*"): shutil.copy(f, out)
    return full.model, out


def media(inner, kind):
    """-> (the encoder inputs, the span's token ids, its soft tokens), the soft tokens from transformers' own encoders."""
    g = torch.Generator().manual_seed(1)
    grid = torch.stack(torch.meshgrid(torch.arange(6), torch.arange(6), indexing="xy"), -1).reshape(1, 36, 2)
    if kind == "image":
        inputs = {"pixel_values": torch.rand(1, 36, 768, generator=g), "image_position_ids": grid}
        soft, ids = torch.cat(inner.get_image_features(**inputs, return_dict=True).pooler_output), lambda n: [9, *[IMAGE] * n, 9]
    elif kind == "video":
        inputs = {"pixel_values_videos": torch.rand(1, 2, 36, 768, generator=g), "video_position_ids": grid.expand(1, 2, 36, 2)}
        soft, ids = torch.cat(inner.get_video_features(**inputs, return_dict=True).pooler_output), lambda n: [9, *[VIDEO] * (n // 2), 9, 8, *[VIDEO] * (n - n // 2), 9]
    else:
        inputs = {"input_features": torch.rand(1, 32, 8, generator=g), "input_features_mask": torch.ones(1, 32, dtype=torch.bool)}
        out = inner.get_audio_features(**inputs, return_dict=True)
        soft, ids = out.pooler_output[out.attention_mask], lambda n: [9, *[AUDIO] * n, 9]
    return inputs, ids(len(soft)), soft


@pytest.mark.parametrize("lora", [None, 4])
@pytest.mark.parametrize("kind", ["image", "video", "audio"])
@torch.no_grad()
def test_media_answers_are_transformers_own(tiny, kind, lora):
    from d1a.backends.torch import DecisionModel
    from d1a.core.encoding import layout, load_tokenizer, rows_of
    from d1a.serving.media import with_media
    inner, folder = tiny
    tok = load_tokenizer(str(folder)); torch.manual_seed(2)
    model = DecisionModel(str(folder), tok, "cpu", lora=lora).eval()   # a fresh adapter adds nothing, so both have the base's answers
    inputs, ids, soft = media(inner, kind)
    enc = model.encode(tok, RECORD)
    text = enc
    assert not {IMAGE, VIDEO, AUDIO} & set(enc["ids"])
    at = [i for i, t in enumerate(ids) if t in (IMAGE, VIDEO, AUDIO)]
    enc = with_media(enc, len(layout(tok)[0]) + 1, ids, at, soft.numpy())
    state, _, rows = rows_of(enc)
    want = []
    for r in rows:   # each question alone behind the state, in one pass with no cache
        h = inner(input_ids=torch.tensor([state + r["ids"]]), **inputs).last_hidden_state[0][len(state):]
        want.append(torch.softmax(model.head(h[r["decide"]], h[torch.tensor(r["opts"])]), -1))
    got = {"probs": model.probs(enc), "probs_and_prefix": model.probs_and_prefix(enc)[0], "probs_batch": model.probs_batch([enc], [None], [False])[0][0]}
    calls = []
    for piece in (7, 64):   # the state in pieces, with other work on the same model in between
        prefix = model.prefix(enc, piece, lambda: calls.append(model.probs(text)))
        got[f"pieces of {piece}"] = model.probs_with_prefix(enc, prefix)
        assert prefix[0] == len(state) and len(calls) == -(-len(state) // piece) - 1; calls.clear()
    for path, ps in got.items():
        assert [len(p) for p in ps] == [2, 3]
        for p, w in zip(ps, want): torch.testing.assert_close(p, w, atol=2e-6, rtol=0, msg=lambda m: f"{path}: {m}")
