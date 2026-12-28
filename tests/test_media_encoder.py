"""The photo, voice and video encoders on their own (d1a.serving.media.MediaEncoder) against transformers' whole model, on a tiny
random Gemma 4 built here."""
import numpy as np
import torch
from transformers import AutoModelForImageTextToText

import tiny_media
from d1a.serving.media import MediaEncoder, processor_inputs


def test_soft_tokens_are_transformers_own_bit_for_bit(tmp_path):
    """MediaEncoder against the whole model in bf16, as transformers loads and calls it: the vision encoder's position
    frequencies stay in fp32, and pixels are rounded after they are scaled, not before."""
    tiny_media.build(tmp_path)
    whole = AutoModelForImageTextToText.from_pretrained(tmp_path, dtype=torch.bfloat16).model
    ours = MediaEncoder(str(tmp_path / "media"), "cpu")
    theirs, mine = dict(whole.named_buffers()), dict(ours.towers.named_buffers())
    assert len(mine) > 40 and not [k for k in mine if mine[k].dtype != theirs[k].dtype or not torch.equal(mine[k], theirs[k])]
    for kind in tiny_media.FILES:
        media = tiny_media.media(kind); inputs = processor_inputs(ours.proc, media)
        with torch.no_grad():
            if kind == "audio":
                out = whole.get_audio_features(inputs["input_features"].to(torch.bfloat16), inputs["input_features_mask"]); want = out.pooler_output[out.attention_mask]
            else:
                call = whole.get_image_features if kind == "image" else whole.get_video_features
                want = torch.cat(call(**{k: v for k, v in inputs.items() if "pixel" in k or "position" in k or "num_frames" in k}).pooler_output)
        assert np.array_equal(want.float().numpy(), ours.encode(media)[2]), kind
