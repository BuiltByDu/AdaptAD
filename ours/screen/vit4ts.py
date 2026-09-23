"""ViT4TS (VLM4TS stage 1): zero-shot CLIP ViT-B/16 screening of rendered windows.

The series is detrended and min-max scaled, every 240-point window (step 60) is drawn as a 224x224 line
plot and encoded by CLIP; patches are scored by their distance to a memory bank built from the series' own
windows, and the patch map is reduced to a point-wise score. No training, no labels, no threshold.
All numerics live in the vendored `_upstream` tree.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..config import CLIP_CHECKPOINT

CKPT_BYTES = 598_516_980
CKPT_SHA256 = "4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f"
PARAMS: dict[str, Any] = dict(window_size=240, window_step_ratio=4.0, agg_percent=0.25, patch_size=16, model_name="ViT-B-16",
              batch_size=20, image_size=(224, 224), dpi=100, standardize=True)

_MODELS: dict[tuple[str, str], object] = {}  # one loaded model per (checkpoint, device) and process


def _checkpoint(path: Path = CLIP_CHECKPOINT) -> Path:
    path = Path(path)
    if not path.is_file() or path.stat().st_size != CKPT_BYTES:
        raise FileNotFoundError(f"CLIP checkpoint missing or truncated: {path} (expected the {CKPT_BYTES}-byte "
                                "open_clip_model.safetensors of timm/vit_base_patch16_clip_224.openai)")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != CKPT_SHA256:
        raise ValueError(f"CLIP checkpoint {path} has an unexpected sha256")
    return path


def _model(device: str):
    key = (str(CLIP_CHECKPOINT), device)
    if key not in _MODELS:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from ._upstream.vit4ts import ViT4TS

        _MODELS[key] = ViT4TS(**PARAMS, device=device, verbose=False, pretrained=str(_checkpoint()))
    return _MODELS[key]


def score(values: np.ndarray, *, device: str = "cpu", threads: int = 4, seed: int = 2024) -> np.ndarray:
    """Point-wise ViT4TS score of a univariate series (n,) -> (n,) float64."""
    import threadpoolctl
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    x = np.array(values, dtype=np.float64).reshape(-1)
    with threadpoolctl.threadpool_limits(threads):
        raw, _ = _model(device).predict_scores_values(x, np.arange(len(x)))
    return np.asarray(raw, dtype=np.float64)
