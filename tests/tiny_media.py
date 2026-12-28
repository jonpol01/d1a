"""A tiny random Gemma 4 with encoders and its processor, built here (no download), for the tests of photo, voice and video."""
import base64
import io
import json
from pathlib import Path

import numpy as np

GOLDEN = Path("tests/golden/tiny-gemma4/base")
SPECIAL = {"image_token": "<|image|>", "boi_token": "<|image>", "eoi_token": "<image|>", "audio_token": "<|audio|>", "boa_token": "<|audio>", "eoa_token": "<audio|>"}


def build(out):
    """Write the model and its processor to `out`, and its encoders alone to `out`/media (d1a.serving.media.export_media's layout).
    -> the model."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText, AutoTokenizer, Gemma4Config
    from transformers.models.gemma4 import Gemma4AudioFeatureExtractor, Gemma4ImageProcessor, Gemma4Processor, Gemma4VideoProcessor
    from d1a.serving.media import MEDIA_DIR, TOWERS
    tok = AutoTokenizer.from_pretrained(str(GOLDEN), extra_special_tokens=SPECIAL)
    tok.add_special_tokens({"additional_special_tokens": list(SPECIAL.values())})
    proc = Gemma4Processor(Gemma4AudioFeatureExtractor(), Gemma4ImageProcessor(), tok, Gemma4VideoProcessor())
    text = {**json.loads((GOLDEN / "config.json").read_text(encoding="utf-8")), "vocab_size": len(tok), "vocab_size_per_layer_input": len(tok)}
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=16, position_embedding_size=256)
    audio = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, subsampling_conv_channels=(128, 4), output_proj_dims=32)
    config = Gemma4Config(text_config=text, vision_config=vision, audio_config=audio, image_token_id=proc.image_token_id, video_token_id=proc.video_token_id,
                          audio_token_id=proc.audio_token_id)
    torch.manual_seed(0)
    full = AutoModelForImageTextToText.from_config(config, dtype=torch.float32, attn_implementation="eager").eval()
    full.save_pretrained(out); proc.save_pretrained(out)
    media = Path(out) / MEDIA_DIR; media.mkdir()
    config.save_pretrained(media); proc.save_pretrained(media)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in full.model.state_dict().items() if k.startswith(TOWERS)}, str(media / "model.safetensors"))
    return full


def photo(size=(120, 90)):
    from PIL import Image
    buf = io.BytesIO(); Image.fromarray(np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), np.uint8)).save(buf, "PNG"); return buf.getvalue()


def voice(seconds=1.0, rate=16_000):
    import soundfile as sf
    buf = io.BytesIO(); sf.write(buf, np.random.default_rng(0).uniform(-0.3, 0.3, int(seconds * rate)).astype("float32"), rate, format="WAV"); return buf.getvalue()


def video(frames=20):
    import av
    buf = io.BytesIO(); picture = np.random.default_rng(0).integers(0, 256, (96, 128, 3), np.uint8)
    with av.open(buf, "w", format="mp4") as out:
        s = out.add_stream("mpeg4", rate=8); s.width, s.height, s.pix_fmt = 128, 96, "yuv420p"
        for i in range(frames):
            for packet in s.encode(av.VideoFrame.from_ndarray(np.roll(picture, i, 1), format="rgb24")): out.mux(packet)
        for packet in s.encode(): out.mux(packet)
    return buf.getvalue()


FILES = {"image": photo, "audio": voice, "video": video}


def media(kind, raw=None):
    from d1a.serving.media import Media
    return Media(type=kind, data=base64.b64encode(FILES[kind]() if raw is None else raw).decode())
