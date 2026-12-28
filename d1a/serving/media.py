"""Decisions about a photo, a voice clip or a video, for the playground's Photo check and Voice triage demos.

POST /v1/systemone/media takes a /v1/systemone request plus {"media": {"type": "image" | "audio" | "video", "data": <base64>}} and
answers in the same shape. The checkpoint is the text-trained one: Gemma 4 keeps its vision and audio encoders, and the
media's soft tokens go between <state> and the state text. Zero-shot (issue #78) it read damage and drop-off place off
delivery photos and intent off EN/JA voice notes, no speech-to-text.

Two ways to serve it:
- d1a.serving.serve, the same model as every other request (MediaEncoder + with_media): the encoders alone (~1 GB for E4B, the
  media/ folder of an MLX export, export_media) turn the media into soft tokens, and the text model, MLX included, reads
  them in place of its placeholder tokens. Nothing else is loaded, and --idle-unload frees both.
- python -m d1a.serving.media, for a PyTorch checkpoint (MediaModel): the full multimodal base (bf16, ~10 GB for E2B) with the
  adapter merged, in its own process. The media is encoded once per request; each question then runs as its own row on a
  copy of that prefix cache (rows_of: the same tokens and positions the packed form gives a question).
    uv run --extra serve --extra media python -m d1a.serving.media --run JohnP1/d1a-e2b --port 8010
  It starts without the model, loads it on the first request (about 20-30 s) and drops it again after --idle-unload
  seconds without one (default 600; 0 keeps it loaded), so an idle server holds almost no memory. A load takes more for a
  moment than the model keeps: with --load-needs-gb N, a request that would load it while less is available gets a 503 at once.
"""
import argparse, base64, copy, functools, gc, io, itertools, logging, sys, threading, time
from contextlib import contextmanager
from pathlib import Path
import torch
from safetensors import safe_open
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
from d1a.core.settings import get as setting
from d1a.core.api import SystemOneRequest, answer_in_passes, conditional, in_request_order, output_tokens, to_answers, to_record
from d1a.core.ja_dates import with_ja_dates
from d1a.backends.checkpoint import Checkpoint, ct_dir, load_ct_base, weight_shards
from d1a.backends.device import default_device, empty_cache
from d1a.backends.embeddings import safe_embeddings
from d1a.backends.torch import attn_to_load
from d1a.core.encoding import encode, layout, rows_of
from d1a.core.head import PointerHead

SAMPLE_RATE = 16_000             # what Gemma 4's audio feature extractor expects
MAX_AUDIO_S = 30                 # Gemma 4's audio encoder limit
MAX_AUDIO_RATE = 384_000         # samples a second over all channels: 192 kHz stereo, or 48 kHz with 8 channels
MAX_IMAGE_PIXELS = 64_000_000    # decoding takes about 12 bytes a pixel
MAX_JPEG_PIXELS = 110_000_000    # a JPEG up to this is read at half its size (a phone's 108 megapixels); one saved in several scans still takes 6 bytes for each of its own pixels
MAX_FRAME_PIXELS = 4096 * 2304   # a 4K video's frame passes; decoding takes about 7 bytes a pixel of every sampled frame
MAX_MEDIA_BYTES = 12 * 1024 * 1024
MAX_VIDEO_BYTES = 32 * 1024 * 1024
MAX_VIDEO_FRAMES = 16            # sampled evenly over a clip, ~63 tokens each (Gemma 4's processor default is 32)


class Media(BaseModel):
    type: Literal["image", "audio", "video"]
    data: str = Field(description="base64 of the file: an image PIL reads (JPEG, PNG, WebP), a WAV/FLAC/OGG clip, or a video PyAV reads (MP4, MOV, WebM)")


JA_DATES = setting("D1A_JA_DATES") == "1"   # rewrite Japanese dates in the text beside the media (#410), as d1a.serving.serve does


class MediaRequest(SystemOneRequest):
    state: str | dict | list | None = None   # optional text next to the media (a driver's note, a caption)
    media: Media


def decode_audio(raw):
    """-> mono float32 samples at SAMPLE_RATE. Linear resampling: these clips are speech, and the feature extractor
    computes its own mel bins. ValueError (a 422) for a clip that does not decode or holds no samples; soundfile's own
    errors are RuntimeErrors, which would be 500s. Out of memory stays a 500."""
    import numpy as np, soundfile as sf
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f:
            sr = f.samplerate
            if sr * f.channels > MAX_AUDIO_RATE: raise ValueError(f"audio of more than {MAX_AUDIO_RATE} samples a second, all channels together")
            # one read, no further than a second past the limit: block after block repeats a stretch of a damaged OGG clip
            wav = f.read((MAX_AUDIO_S + 1) * sr, dtype="float32", always_2d=True)
    except sf.SoundFileError as e:   # libsndfile's reason; str(e) also names the buffer object
        raise ValueError(f"cannot decode the audio: {getattr(e, 'error_string', None) or e}") from e
    if not len(wav): raise ValueError("the audio holds no samples")
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = round(len(wav) * SAMPLE_RATE / sr)
        wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype("float32")
    if len(wav) > MAX_AUDIO_S * SAMPLE_RATE: raise ValueError(f"audio longer than {MAX_AUDIO_S} s")
    return wav


def decode_video(raw, num_frames=MAX_VIDEO_FRAMES):
    """-> (frames [n, H, W, 3] uint8, transformers VideoMetadata), at most num_frames sampled evenly over the clip. The
    frames only: Gemma 4 reads a video as timestamped images, and a clip's sound track is not used. The frames are those of
    transformers' load_video, which takes neither a pixel limit nor a WebM, whose header holds no frame count (#462)."""
    import av, numpy as np
    from transformers.video_utils import VideoMetadata

    def within(picture):   # the header, or a frame: a clip's frames may grow past what its header says
        if picture.width * picture.height > MAX_FRAME_PIXELS: raise ValueError(f"{picture.width} x {picture.height} pixels a frame, more than 4K")
        return picture
    try:
        with av.open(io.BytesIO(raw)) as clip:
            stream = within(clip.streams.video[0]); rate = float(stream.average_rate)
            stream.codec_context.options = {"max_pixels": str(2 * MAX_FRAME_PIXELS)}   # no buffer for a far larger frame; twice, since decoders pad theirs
            total = stream.frames or sum(1 for packet in clip.demux(stream) if packet.size)   # packets are counted without decoding them
            pick = np.linspace(0, total - 1, min(num_frames, total), dtype=int)
            clip.seek(0)
            frames = [within(f).to_ndarray(format="rgb24") for i, f in enumerate(itertools.islice(clip.decode(stream), int(pick[-1]) + 1)) if i in pick]
            meta = VideoMetadata(total_num_frames=total, fps=rate, duration=total / rate, video_backend="pyav", height=stream.height, width=stream.width, frames_indices=pick)
        return np.stack(frames), meta
    except Exception as e: raise ValueError(f"cannot decode the video: {e}") from e


def processor_inputs(proc, media):
    """The processor's output for one photo, voice clip or video: its token ids (a placeholder per soft token, Gemma 4's
    timestamps between a video's frames) and the encoder inputs."""
    raw = base64.b64decode(media.data, validate=True)
    limit = MAX_VIDEO_BYTES if media.type == "video" else MAX_MEDIA_BYTES
    if len(raw) > limit: raise ValueError(f"{media.type} larger than {limit // 2**20} MB")
    if media.type == "image":
        return proc(text=proc.image_token, images=decode_image(raw), return_tensors="pt")
    if media.type == "audio":
        return proc(text=proc.audio_token, audio=decode_audio(raw), sampling_rate=SAMPLE_RATE, return_tensors="pt")
    frames, meta = decode_video(raw)
    return proc(text=proc.video_token, videos=[frames], video_metadata=[meta], do_sample_frames=False, return_tensors="pt")


# The formats a photo may come in, as Media.data says. Image.open alone tries every decoder Pillow has (TIFF, GIF, BMP, PSD,
# JPEG 2000, EPS through Ghostscript, ...) on bytes from the network, and those decoders carry most of Pillow's advisories.
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")


def decode_image(raw):
    """-> the photo as RGB, upright by its EXIF orientation. ValueError (a 422) for anything but JPEG, PNG or WebP, before any
    other decoder sees it, and for one that does not decode. Out of memory stays a 500."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        image = Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS)
    except UnidentifiedImageError as e:
        raise ValueError("the image must be a JPEG, PNG or WebP file") from e
    except MemoryError:
        raise
    except Exception as e:
        raise _undecodable(e) from e
    if image.width * image.height > MAX_IMAGE_PIXELS:   # known from the header, before any pixel is decoded
        limit = MAX_JPEG_PIXELS if image.format == "JPEG" else MAX_IMAGE_PIXELS
        if image.width * image.height > limit: raise ValueError(f"the image has {image.width} x {image.height} pixels, more than {limit // 10**6} megapixels")
        image.draft(None, (image.width // 2, image.height // 2))
    try:
        return ImageOps.exif_transpose(image).convert("RGB")
    except MemoryError:
        raise
    except Exception as e:
        raise _undecodable(e) from e


def _undecodable(e):
    """The 422 for a photo whose decode failed. What 42,000 mutated JPEG, PNG, WebP and MPO files raised (OSError, SyntaxError
    for a bad PNG chunk or EXIF block, the bomb limit), and struct.error from a short header, say why. Any other failure is
    unexpected: its text stays out of the answer and goes to the log with its traceback, so a bug still shows."""
    import struct
    from PIL import Image
    if isinstance(e, (OSError, SyntaxError, struct.error, ValueError, Image.DecompressionBombError)):
        return ValueError(f"cannot decode the image: {e}")
    logging.getLogger(__name__).warning("decoding a photo raised %s", type(e).__name__, exc_info=e)
    return ValueError("cannot decode the image")


@contextmanager
def video_frame_count(model, extra):
    """transformers 5.20.2's Gemma4Model.forward takes num_frames_per_video but drops it before get_video_features, which then
    refuses to run (#325): for one forward, bind the processor's count to that call on this model (the caller holds the lock).
    Without a count in `extra` (transformers 5.17 sends none), nothing changes."""
    n = extra.pop("num_frames_per_video", None)
    if n is None:
        yield; return
    model.get_video_features = functools.partial(type(model).get_video_features, model, num_frames_per_video=n)
    try:
        yield
    finally:
        del model.get_video_features


def base_model(meta, dtype, device):
    """The base with its encoders, straight onto the device: loading on the CPU and moving it holds two copies at once (15 GB
    peak for E2B on a Mac). A run on a QAT checkpoint gets the same model with its weights not yet set: qat_weights sets
    every one of them, so reading the base's (15 GB for E4B) would only cost time and memory."""
    import transformers
    how = dict(dtype=dtype, attn_implementation=attn_to_load("sdpa"), device_map=device)
    if meta.base_ct:
        config = transformers.AutoConfig.from_pretrained(meta.base, revision=meta.base_revision)
        return getattr(transformers, config.architectures[0]).from_pretrained(None, config=config, state_dict={}, **how)
    return transformers.AutoModelForImageTextToText.from_pretrained(meta.base, revision=meta.base_revision, **how)


class MediaModel:
    """A LoRA checkpoint on a Gemma 4 base, loaded with the base's vision and audio encoders."""

    def __init__(self, run, device, dtype=torch.bfloat16):
        from peft import PeftModel
        from transformers import AutoProcessor
        self.checkpoint = ck = Checkpoint(run); meta = ck.meta
        if ck.export is not None:
            raise SystemExit(f"{run}: the media server needs a LoRA checkpoint (torch), not an MLX export")
        self.device = device
        self.proc = AutoProcessor.from_pretrained(meta.base, revision=meta.base_revision)
        self.tok = self.proc.tokenizer
        full = base_model(meta, dtype, device)
        inner = full.model
        safe_embeddings(full)   # Gemma 4's per-layer table is past what MPS's embedding kernel indexes right (#353)
        if not (hasattr(inner, "vision_tower") and hasattr(inner, "audio_tower")):
            raise SystemExit(f"{meta.base} has no vision and audio encoders; the media server is for Gemma 4 bases")
        if meta.base_ct:   # the trunk the adapter trained on, and the encoders that go with it (d1a#341)
            qat_weights(inner, ct_dir(meta.base_ct))
        inner.language_model = PeftModel.from_pretrained(inner.language_model, ck.path).merge_and_unload()
        self.model = inner.eval()
        self.head = PointerHead(full.config.get_text_config().hidden_size, dp=meta.head_dim).to(device).eval()
        self.head.load_state_dict(meta.head)
        self.head.temperature = meta.temperature
        self.head.use_case_temperatures = meta.use_case_temperatures
        self.lock = threading.Lock()   # one forward at a time on the device

    def media_inputs(self, media: Media):
        """-> (media token ids, mm_token_type_ids for them, the encoder inputs)."""
        mm = processor_inputs(self.proc, media)
        leading = layout(self.tok)[0]
        ids, types = mm["input_ids"][0].tolist(), mm["mm_token_type_ids"][0].tolist()
        if ids[:len(leading)] == leading: ids, types = ids[len(leading):], types[len(leading):]
        extra = {k: v.to(self.device) for k, v in mm.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids")}
        return ids, types, extra

    @torch.no_grad()
    def probs(self, rec, media: Media | None = None, use_case=None):
        """-> (probabilities per question, input token count) for one record whose state sits after the media, or a plain
        text record (media None) on the same weights, so one loaded model answers both. use_case: the request's (its
        temperature, PointerHead.temperature_for)."""
        media_ids, media_types, extra = self.media_inputs(media) if media is not None else ([], [], {})
        state_ids, _, rows = rows_of(encode(self.tok, rec))
        n_head = len(layout(self.tok)[0]) + 1                  # leading ids + <state>
        prefix = state_ids[:n_head] + media_ids + state_ids[n_head:]
        types = [0] * n_head + media_types + [0] * (len(state_ids) - n_head)
        with self.lock, video_frame_count(self.model, extra):
            out = self.model(input_ids=torch.tensor([prefix], device=self.device), mm_token_type_ids=torch.tensor([types], device=self.device),
                             use_cache=True, **extra)
            ps = []
            for row in rows:
                h = self.model(input_ids=torch.tensor([row["ids"]], device=self.device), past_key_values=copy.deepcopy(out.past_key_values),
                               use_cache=True).last_hidden_state[0].float()
                z = self.head(h[row["decide"]], h[torch.tensor(row["opts"], device=self.device)], self.head.temperature_for(use_case))
                ps.append(torch.softmax(z, -1).tolist())   # the head applies the temperature in eval mode
        return ps, len(prefix) + sum(len(r["ids"]) for r in rows)

    def answer(self, req: MediaRequest):
        t0 = time.perf_counter()
        if (JA_DATES if req.ja_dates is None else req.ja_dates):   # as d1a.serving.serve's prepare() (#410)
            req = req.model_copy(update={"state": with_ja_dates(req.state)})

        def run(sub):
            rec, meta = to_record(sub); ps, n = self.probs(rec, req.media, req.use_case); return meta, ps, n
        if conditional(req):   # ask_if (#36): one pass per level, as d1a.serving.serve does, the rest reported as skipped
            meta, ps, ns = answer_in_passes(req, run)
            answers, n_in = in_request_order(req, to_answers(ps, meta)), sum(ns)
        else:
            meta, ps, n_in = run(req)
            answers = to_answers(ps, meta)
        return {"model": req.model, "answers": answers, "usage": {"input_tokens": n_in, "output_tokens": output_tokens(self.tok, answers)},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


TOWERS = ("vision_tower", "audio_tower", "embed_vision", "embed_audio")   # Gemma 4's encoders and their projections into the text model


def qat_weights(inner, path):
    """Put a compressed-tensors QAT checkpoint (d1a#341) on a loaded Gemma 4 (`inner`, the model under its generation head):
    its text model through load_ct_base, and its vision and audio encoders with their projections as stored. They are bf16
    like the base's, but QAT retrained the vision projection for its int4 text model. Buffers count: the audio encoder keeps
    its clipping ranges (input_min, output_max, ...) as persistent buffers; the ones transformers computes at load are not
    stored, so not required. Refuses an encoder tensor the model lacks, or a stored one the checkpoint leaves unset.
    -> the number of encoder tensors written."""
    load_ct_base(inner.language_model, path)
    params = {n: p for n, p in [*inner.named_parameters(), *inner.named_buffers()] if n.startswith(TOWERS)}
    stored = {n for n in inner.state_dict() if not n.startswith("language_model.")}   # parameters and persistent buffers; load_ct_base checks the text model's
    done = set()
    with torch.no_grad():
        for shard in weight_shards(Path(path)):
            with safe_open(str(shard), "pt") as f:
                for k in f.keys():
                    name = k.removeprefix("model.")
                    if not name.startswith(TOWERS): continue
                    if name not in params: raise ValueError(f"{path}: {k} maps to no encoder parameter of the model")
                    params[name].copy_(f.get_tensor(k).to(params[name].dtype)); done.add(name)
    if unset := sorted(stored - done): raise ValueError(f"{path}: {len(unset)} encoder parameters not in the checkpoint (e.g. {unset[:3]})")
    return len(done)
MEDIA_DIR = "media"   # the encoders inside an MLX export folder (export_media)


def export_media(base, revision, out, weights=None):
    """Write Gemma 4's vision and audio encoders (~1 GB bf16 for E4B, of a 16 GB base) as `out`/media, a folder that
    MediaEncoder loads without the base: config.json, the processor files and model.safetensors with the encoder weights
    only. They are the base's own weights: the LoRA adapter only touches the text model. `weights`, a compressed-tensors
    QAT checkpoint's folder (d1a#341), supplies the encoder weights instead: its encoders are bf16 like the base's, but
    its vision projection was trained with its int4 text model."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoProcessor
    from d1a.backends.checkpoint import weight_shards
    import os, shutil
    folder = os.path.dirname(hf_hub_download(base, "config.json", revision=revision))
    dest = os.path.join(out, MEDIA_DIR); os.makedirs(dest, exist_ok=True)
    tensors = {}
    for shard in weight_shards(weights) if weights else weight_shards(folder) or [hf_hub_download(base, "model.safetensors", revision=revision)]:
        with safe_open(shard, "pt") as f:
            for k in f.keys():
                name = k.removeprefix("model.")
                if name.startswith(TOWERS): tensors[name] = f.get_tensor(k).to(torch.bfloat16)
    if not tensors: raise SystemExit(f"{weights or base} has no vision or audio encoders")
    save_file(tensors, os.path.join(dest, "model.safetensors"))
    shutil.copy(os.path.join(folder, "config.json"), dest)
    AutoProcessor.from_pretrained(base, revision=revision).save_pretrained(dest)
    return dest


class MediaEncoder:
    """Gemma 4's vision and audio encoders on their own (torch): media -> the soft tokens the text model reads in place of
    its image or audio placeholder tokens. With these the text model itself, MLX included, answers about a photo or a
    voice clip, so no second copy of the model is needed. Loaded from an export's media folder (export_media)."""

    def __init__(self, folder, device):
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoProcessor
        from transformers.initialization import no_init_weights
        from transformers.models.gemma4.modeling_gemma4 import Gemma4Model, Gemma4MultimodalEmbedder
        cfg = AutoConfig.from_pretrained(folder)
        self.proc = AutoProcessor.from_pretrained(folder)
        self.tok, self.device = self.proc.tokenizer, device
        with no_init_weights():   # every weight comes from the file
            towers = torch.nn.Module()
            towers.vision_tower, towers.audio_tower = AutoModel.from_config(cfg.vision_config), AutoModel.from_config(cfg.audio_config)
            towers.embed_vision = Gemma4MultimodalEmbedder(cfg.vision_config, cfg.text_config)
            towers.embed_audio = Gemma4MultimodalEmbedder(cfg.audio_config, cfg.text_config)
        towers.load_state_dict(load_file(f"{folder}/model.safetensors"), strict=True)
        towers.config = cfg
        exact = {name: b for name, b in towers.named_buffers() if name.endswith("inv_freq")}   # rotary frequencies: fp32 in transformers at any dtype
        self.towers = towers.to(device, torch.bfloat16).eval()
        for name, b in exact.items():
            module, _, key = name.rpartition("."); setattr(towers.get_submodule(module), key, b.to(device))
        # transformers' own feature code (pooling, padding removal, projection) on the towers alone, not a copy of it
        self._image = lambda **kw: Gemma4Model.get_image_features.__wrapped__(self.towers, **kw)
        self._audio = lambda **kw: Gemma4Model.get_audio_features.__wrapped__(self.towers, **kw)
        self._video = lambda **kw: Gemma4Model.get_video_features.__wrapped__(self.towers, **kw)
        self.placeholders = {cfg.image_token_id, cfg.audio_token_id, cfg.video_token_id}
        self.lock = threading.Lock()   # one encoder pass at a time on the device

    @torch.no_grad()
    def encode(self, media: Media):
        """-> (token ids of the media span, the indices within it that are placeholders, their soft tokens [n, d] fp32)."""
        mm = processor_inputs(self.proc, media)
        leading = layout(self.tok)[0]
        ids = mm["input_ids"][0].tolist()
        if ids[:len(leading)] == leading: ids = ids[len(leading):]
        at = [i for i, t in enumerate(ids) if t in self.placeholders]
        dev = lambda k: mm[k].to(self.device)
        with self.lock:   # pixels go in as fp32: transformers scales them first, and only then takes them to the weights' dtype
            if media.type == "image":
                out = self._image(pixel_values=dev("pixel_values"), image_position_ids=dev("image_position_ids"))
                feats = torch.cat(out.pooler_output, dim=0)
            elif media.type == "video":
                # transformers 5.20 passes a video's frames flat and needs their count back; 5.17 neither sends nor takes it (#322)
                frames = {"num_frames_per_video": dev("num_frames_per_video")} if "num_frames_per_video" in mm else {}
                out = self._video(pixel_values_videos=dev("pixel_values_videos"), video_position_ids=dev("video_position_ids"), **frames)
                feats = torch.cat(out.pooler_output, dim=0)
            else:
                out = self._audio(input_features=dev("input_features").to(torch.bfloat16), input_features_mask=dev("input_features_mask"))
                feats = out.pooler_output[out.attention_mask]
            feats = feats.float().cpu()   # under the lock: the copy runs a kernel and waits on torch's MPS stream (#244)
        if feats.shape[0] != len(at): raise ValueError(f"{len(at)} media placeholders but {feats.shape[0]} soft tokens")
        return ids, at, feats.numpy()


def with_media(enc, n_head, ids, at, embeds):
    """An encoding (d1a.core.encoding.encode) with a media span inserted at state index n_head (after <state>): the span's ids
    join the state and every later position and index shifts by its length. enc["media"] = (absolute placeholder
    indices, their soft tokens) for the backend's state pass."""
    n = len(ids)
    out = dict(enc)
    out["ids"] = enc["ids"][:n_head] + ids + enc["ids"][n_head:]
    out["seg"] = enc["seg"][:n_head] + [0] * n + enc["seg"][n_head:]
    out["pos"] = enc["pos"][:n_head] + list(range(n_head, n_head + n)) + [p + n for p in enc["pos"][n_head:]]
    out["decide_idx"] = [d + n for d in enc["decide_idx"]]
    out["opt_idx"] = [[o + n for o in oi] for oi in enc["opt_idx"]]
    out["media"] = ([n_head + i for i in at], embeds)
    return out


class OnDemand:
    """Builds a model on first use and drops it after `idle_s` seconds unused; never while a request holds it. A model
    with a close() method is closed when dropped."""

    def __init__(self, load, idle_s, device):
        self.load, self.idle_s, self.device = load, idle_s, device
        self.model, self.busy, self.last = None, 0, 0.0
        self.lock = threading.Lock()   # held while loading, so concurrent first requests wait for one load

    def acquire(self):
        """-> the model, loading it if needed; pair with release(). use() is the context-manager form."""
        with self.lock:
            if self.model is None: self.model = self.load()
            self.busy += 1
            return self.model

    def release(self):
        with self.lock:
            self.busy -= 1; self.last = time.monotonic()

    @contextmanager
    def use(self):
        model = self.acquire()
        try:
            yield model
        finally:
            self.release()

    def reap(self, now=None):
        """Drop the model when it has been idle for idle_s. Returns whether it did."""
        with self.lock:
            idle = (time.monotonic() if now is None else now) - self.last
            if self.model is None or self.busy or self.idle_s <= 0 or idle < self.idle_s: return False
            model, self.model = self.model, None
        if hasattr(model, "close"): model.close()
        del model
        gc.collect(); empty_cache(self.device)
        if "mlx.core" in sys.modules: sys.modules["mlx.core"].clear_cache()   # MLX keeps freed buffers for reuse until told otherwise
        return True

    def run_reaper(self):
        def loop():
            while True:
                time.sleep(min(30, self.idle_s)); self.reap()
        if self.idle_s > 0: threading.Thread(target=loop, daemon=True).start()


class LowMemory(RuntimeError):
    """Too little memory is available to load the model now."""


# "paused": the playground shows this 503 as a pause, not as a fault
PAUSED = {"paused": True, "detail": "Photo, voice and video are paused while this machine is short of memory. Text requests still work."}


def available_gb(meminfo="/proc/meminfo"):
    """The memory Linux can give a program without swapping, in GiB (the machine's, also inside a container); None elsewhere."""
    try: return next(int(line.split()[1]) for line in Path(meminfo).read_text(encoding="utf-8").splitlines() if line.startswith("MemAvailable:")) / 2**20
    except (OSError, StopIteration): return None


def with_room(load, need_gb):
    """`load`, refusing with LowMemory while less than need_gb is available. OnDemand calls it only when no model is loaded."""
    def checked():
        if (free := available_gb()) is None or free < need_gb:
            print(f"model not loaded: {'unknown' if free is None else f'{free:.1f}'} GB available, a load needs {need_gb:g}", flush=True)
            raise LowMemory
        return load()
    return checked if need_gb > 0 else load


app = FastAPI(title="d1a-media")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in setting("D1A_CORS_ORIGINS").split(",") if o.strip()],   # as d1a.serving.serve (#320)
                   allow_methods=["*"], allow_headers=["*"])


@app.post("/v1/systemone/media")
def systemone_media(req: MediaRequest):
    try:
        with app.state.models.use() as m:
            return m.answer(req)
    except LowMemory:
        return JSONResponse(PAUSED, 503, {"Retry-After": "600"})
    except ValueError as e:   # undecodable base64, image or audio; too long or too large
        raise HTTPException(422, str(e))


@app.get("/v1/models")
def models():
    od = app.state.models; meta = app.state.checkpoint.meta   # reports without loading the model
    return {"models": [{"name": "d1a-media", "run": app.state.checkpoint.requested, "base": meta.base, "device": od.device, "backend": "torch",
                        "dtype": "bfloat16", "temperature": meta.temperature, "calibrated": meta.temperature != 1.0, "use_case_temperatures": meta.use_case_temperatures, "media": ["image", "audio"],
                        "loaded": od.model is not None, "idle_unload_s": od.idle_s}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="JohnP1/d1a-e2b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument("--idle-unload", type=int, default=600, help="seconds without a request before the model is dropped from memory; 0 keeps it loaded")
    ap.add_argument("--load-needs-gb", type=float, default=0, help="refuse (503) a request that would load the model while less memory than this is available, in GB; Linux only; 0 always loads")
    a = ap.parse_args()
    if a.load_needs_gb > 0 and available_gb() is None: ap.error("--load-needs-gb reads /proc/meminfo, which this system doesn't have")
    dev = default_device() if a.device == "auto" else a.device
    app.state.checkpoint = Checkpoint(a.run)   # fetches the adapter and head now, so a bad --run fails at startup
    app.state.models = OnDemand(with_room(lambda: MediaModel(a.run, dev), a.load_needs_gb), a.idle_unload, dev)
    app.state.models.run_reaper()
    print(f"serving images and audio with {a.run} on {dev} at {a.host}:{a.port}; the model loads on the first request"
          + (f" and unloads after {a.idle_unload} s idle" if a.idle_unload > 0 else ""), flush=True)
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, timeout_keep_alive=75)


if __name__ == "__main__":
    main()
