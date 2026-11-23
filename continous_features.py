# Description: Script with experimental code for embedding video and audio into frame-level embeddings using AV-HuBERT.

# Author: Anton D. Lautrup 
# Date: 23-11-2026

"""
Continuous audio-visual embedder: frame-level AV-HuBERT (video) + HuBERT (audio).

It is NOT a pipeline Preprocessor: one input item (a ~10 s chunk) yields many vectors
(one per 25 fps video frame), all items are concatenated into one flat (M, D) array,
and an index table records which item / frame / time each row came from.

Expected layout:
    <project>/
        continuous_av_embedder.py
        external/avhubert/      <- git clone of nguyenvulebinh/AV-HuBERT-S2S (done automatically if missing)
        workspace/              <- Hugging Face cache for the AV-HuBERT weights (downloaded on first use)
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

VENDOR_URL = "https://github.com/nguyenvulebinh/AV-HuBERT-S2S.git"
AVHUBERT_REPO = "nguyenvulebinh/avhubert_encoder_large_noise_pt_noise_ft_433h"


# --------------------------------------------------------------------------- output containers
@dataclass
class FrameFeatures:
    flat: np.ndarray         # (M, D) float32, items concatenated in input order
    index: pd.DataFrame      # one row per feature row: item, frame, t_sec, t_global (+ id)
    fps: float

    def __array__(self, dtype=None, copy=None):          # np.asarray(ff) -> flat
        return self.flat if dtype is None else self.flat.astype(dtype)

    def __len__(self):
        return len(self.flat)

    @property
    def n_items(self) -> int:
        return int(self.index["item"].nunique())

    def per_item(self):
        """List of (T_i, D) arrays, one per item."""
        counts = self.index.groupby("item", sort=True).size().values
        return np.split(self.flat, np.cumsum(counts)[:-1])

    def select(self, items) -> "FrameFeatures":
        """Rows belonging to the given item numbers (e.g. the fit half)."""
        m = self.index["item"].isin(list(items)).values
        return FrameFeatures(self.flat[m], self.index[m].reset_index(drop=True), self.fps)


class FramePair(NamedTuple):
    video: FrameFeatures
    audio: Optional[FrameFeatures]


def _make_index(lengths, fps, ids=None) -> pd.DataFrame:
    lengths = np.asarray(lengths, dtype=int)
    item = np.repeat(np.arange(len(lengths)), lengths)
    frame = np.concatenate([np.arange(n) for n in lengths]) if len(lengths) else np.empty(0, int)
    df = pd.DataFrame({"item": item, "frame": frame})
    df["t_sec"] = frame / fps                              # time inside the item
    df["t_global"] = np.arange(len(df)) / fps              # only meaningful if items are contiguous in time
    if ids is not None:
        df["id"] = np.asarray(ids, dtype=object)[item]
    return df


# --------------------------------------------------------------------------- the embedder
class ContinuousAVEmbedder:
    """
    video item : grey mouth ROI stack (T, H, W) or (T, H, W, 1), uint8 (or float), 25 fps.
                 96x96 is centre-cropped to 88 as in the notebook; 88x88 is used as is.
    audio item : 1-D mono waveform at 16 kHz, int16 or float in [-1, 1].
    Output     : FrameFeatures, video (T, 1024) and audio (T, 768), audio pooled to the video frame count.
    """
    MEAN, STD, CROP = 0.421, 0.165, 88

    def __init__(self, av_model, hubert_model=None, device=None, fps=25.0, sr=16000,
                 audio_layer=-1, max_sec=None):
        self.av = av_model.eval()
        self.hubert = hubert_model.eval() if hubert_model is not None else None
        self.device = device or next(av_model.parameters()).device
        self.fps, self.sr, self.audio_layer = fps, sr, audio_layer
        self.max_frames = None if max_sec is None else int(max_sec * fps)      # sub-chunk long items
        self.max_samples = None if max_sec is None else int(max_sec * sr)

    # ---- construction --------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, vendor_dir="external/avhubert", model_bin="workspace",
                        device=None, with_audio=True, **kw):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        av = load_avhubert(vendor_dir, model_bin, device)
        hub = None
        if with_audio:
            import torchaudio
            hub = torchaudio.pipelines.HUBERT_BASE.get_model().to(device).eval()
        return cls(av, hub, device=device, **kw)

    # ---- video ---------------------------------------------------------------------------
    def _prep_video(self, v):
        v = np.asarray(v)
        if v.ndim == 4 and v.shape[-1] == 1:
            v = v[..., 0]
        _, H, W = v.shape
        c = self.CROP
        if H < c or W < c:
            raise ValueError(f"ROI {H}x{W} is smaller than the {c}x{c} AV-HuBERT input")
        y0, x0 = (H - c) // 2, (W - c) // 2
        x = v[:, y0:y0 + c, x0:x0 + c].astype(np.float32)
        if v.dtype == np.uint8 or x.max() > 1.0:
            x /= 255.0
        return (x - self.MEAN) / self.STD

    @torch.no_grad()
    def embed_video(self, rois, ids=None) -> FrameFeatures:
        items = [rois] if isinstance(rois, np.ndarray) and rois.ndim == 3 else list(rois)
        feats = []
        for v in items:
            x = self._prep_video(v)
            step = self.max_frames or len(x)
            out = []
            for s in range(0, len(x), step):                       # attention is quadratic in length
                t = torch.from_numpy(x[s:s + step])[None, None].to(self.device)   # (1,1,T,88,88)
                vf, _ = self.av.extract_finetune({"video": t, "audio": None})
                out.append(vf[0].float().cpu().numpy())
            feats.append(np.concatenate(out).astype(np.float32))
        return self._wrap(feats, self.fps, ids)

    # ---- audio ---------------------------------------------------------------------------
    @staticmethod
    def _to_float(w):
        w = np.asarray(w)
        if w.ndim == 2:                                            # (S, C) -> mono
            w = w.mean(1)
        if np.issubdtype(w.dtype, np.integer):
            return w.astype(np.float32) / (np.iinfo(w.dtype).max + 1)         # int16 -> /32768
        return w.astype(np.float32)

    @torch.no_grad()
    def embed_audio(self, wavs, ids=None, n_frames=None, pool=True) -> FrameFeatures:
        """pool=True: one vector per video frame (25 Hz); pool=False: native ~50 Hz."""
        if self.hubert is None:
            raise RuntimeError("no HuBERT model was given")
        items = [wavs] if isinstance(wavs, np.ndarray) and wavs.ndim == 1 else list(wavs)
        nf = list(n_frames) if n_frames is not None else [None] * len(items)
        rate = self.fps if pool else 50.0
        feats = []
        for w, n in zip(items, nf):
            w = self._to_float(w)
            S = len(w)
            edges = np.arange(0, S, self.max_samples) if self.max_samples else np.array([0])
            edges = np.append(edges, S)
            total = n if n is not None else int(round(S / self.sr * rate))
            cum = np.round(edges[1:] / S * total).astype(int)      # split target length over sub-chunks
            targets = np.diff(np.concatenate([[0], cum]))
            out = []
            for a, b, t in zip(edges[:-1], edges[1:], targets):
                x = torch.from_numpy(w[a:b])[None].to(self.device)
                layers, _ = self.hubert.extract_features(x)        # list of (1, T50, 768)
                h = layers[self.audio_layer][0].float()            # (T50, 768)
                if pool:
                    h = F.adaptive_avg_pool1d(h.T[None], int(t))[0].T
                out.append(h.cpu().numpy())
            feats.append(np.concatenate(out).astype(np.float32))
        return self._wrap(feats, rate, ids)

    # ---- both, aligned -------------------------------------------------------------------
    def embed(self, pairs, ids=None) -> FramePair:
        """pairs: iterable of (roi_stack, waveform). Row r of video and audio is the same frame."""
        pairs = list(pairs)
        V = self.embed_video([p[0] for p in pairs], ids=ids)
        if self.hubert is None:
            return FramePair(V, None)
        lens = V.index.groupby("item", sort=True).size().tolist()
        A = self.embed_audio([p[1] for p in pairs], ids=ids, n_frames=lens)   # forced to video length
        assert len(A) == len(V), "audio / video row counts differ"
        return FramePair(V, A)

    __call__ = embed

    @staticmethod
    def _wrap(feats, fps, ids):
        flat = np.concatenate(feats) if feats else np.empty((0, 0), np.float32)
        return FrameFeatures(flat, _make_index([len(f) for f in feats], fps, ids), fps)


# --------------------------------------------------------------------------- repo + checkpoint
def ensure_avhubert_repo(vendor_dir="external/avhubert") -> Path:
    """Clone the fairseq-free AV-HuBERT port into vendor_dir if it is not there yet."""
    vendor_dir = Path(vendor_dir).resolve()
    if not (vendor_dir / "src" / "model").is_dir():
        vendor_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", VENDOR_URL, str(vendor_dir)], check=True)
    return vendor_dir


def load_avhubert(vendor_dir="external/avhubert", model_bin="workspace", device=None,
                  repo=AVHUBERT_REPO):
    """
    Same shims as the notebook (transformers 5.x dropped WAV2VEC2_ATTENTION_CLASSES and needs
    post_init). The weights come from the Hugging Face Hub and are cached in `model_bin`.
    """
    vendor_dir = ensure_avhubert_repo(vendor_dir)

    # the vendored code is a top-level package called `src`; refuse to mix it with another `src`
    other = sys.modules.get("src")
    if other is not None and not any(str(vendor_dir) in str(p) for p in getattr(other, "__path__", [])):
        raise RuntimeError("a different top-level package named `src` is already imported; "
                           "the vendored AV-HuBERT code would clash with it (see notes)")
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    import transformers.models.wav2vec2.modeling_wav2vec2 as _w2v2
    from transformers import Wav2Vec2Config

    class _AttentionShim(dict):
        def __missing__(self, impl):
            cfg = Wav2Vec2Config()
            cfg._attn_implementation = impl
            return lambda **kw: _w2v2.Wav2Vec2Attention(config=cfg, **kw)

    _w2v2.WAV2VEC2_ATTENTION_CLASSES = _AttentionShim()
    from external.avhubert.src.model.avhubert import AVHubertModel

    class AVHubertEncoder(AVHubertModel):
        def __init__(self, config):
            super().__init__(config)
            self.post_init()

    Path(model_bin).mkdir(parents=True, exist_ok=True)
    cfg = Wav2Vec2Config.from_pretrained(repo, cache_dir=str(model_bin))
    cfg.encoder_hidden_size = cfg.encoder_embed_dim
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return AVHubertEncoder.from_pretrained(repo, config=cfg, cache_dir=str(model_bin)).to(device).eval()