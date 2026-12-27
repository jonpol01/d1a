"""A media run on a QAT checkpoint never reads the base's weights: qat_weights sets every one of them, so the model is built
without them and ends up the same, tensor for tensor, as when the base was read first and overwritten. A tensor the QAT
checkpoint leaves unset is refused, since nothing else would set it. On a tiny random Gemma 4 with encoders, no download."""
import shutil
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from test_train_base_ct import ct_checkpoint


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """-> (the base's folder, the QAT checkpoint's): a random Gemma 4 with encoders, and one with other weights."""
    from transformers import AutoModelForImageTextToText, Gemma4Config
    text = dict(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                layer_types=["sliding_attention", "full_attention"] * 2, num_kv_shared_layers=2, vocab_size_per_layer_input=300, hidden_size_per_layer_input=8)
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=16, position_embedding_size=64)
    audio = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, subsampling_conv_channels=(8, 4), output_proj_dims=32)
    config = Gemma4Config(text_config=text, vision_config=vision, audio_config=audio)
    out = tmp_path_factory.mktemp("tiny")
    for seed, name in enumerate(("base", "other")):
        torch.manual_seed(seed)
        AutoModelForImageTextToText.from_config(config, dtype=torch.float32).save_pretrained(out / name)
    stored = load_file(str(out / "other" / "model.safetensors"))
    text_only = out / "text"; text_only.mkdir()
    save_file({k.replace("model.language_model.", "model."): v for k, v in stored.items() if k.startswith("model.language_model.")}, str(text_only / "model.safetensors"))
    ct_checkpoint(text_only, out / "ct")
    save_file({**load_file(str(out / "ct" / "model.safetensors")), **{k: v for k, v in stored.items() if k.startswith("model.") and "language_model" not in k}},
              str(out / "ct" / "model.safetensors"))
    return out / "base", out / "ct"


def loaded(base, ct, base_ct):
    from d1a.serving.media import base_model, qat_weights
    full = base_model(SimpleNamespace(base=str(base), base_revision=None, base_ct=base_ct), torch.bfloat16, "cpu")
    qat_weights(full.model, ct)
    return {n: t for n, t in [*full.model.named_parameters(), *full.model.named_buffers()]}


def test_the_model_is_the_same_without_reading_the_base(tiny, tmp_path):
    base, ct = tiny
    before = loaded(base, ct, None)   # as every run was loaded: the base's weights first
    shutil.copy(base / "config.json", tmp_path)   # no weights here at all
    now = loaded(tmp_path, ct, str(ct))
    assert before.keys() == now.keys() and len(now) > 50
    assert not [n for n, t in now.items() if t.dtype != before[n].dtype or not torch.equal(t, before[n])]


def test_a_tensor_nobody_sets_is_refused(tiny):
    from d1a.serving.media import base_model, qat_weights
    base, ct = tiny
    full = base_model(SimpleNamespace(base=str(base), base_revision=None, base_ct=str(ct)), torch.bfloat16, "cpu")
    full.model.new_part = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="new_part"):
        qat_weights(full.model, ct)
