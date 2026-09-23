"""The optional TSAD screener of AdaptAD: ViT4TS point-wise scores and the candidate regions derived from them."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from eval.contextual import gauss_intervals

from ..config import SEED

__all__ = ["extract_candidates", "vit4ts_score"]


def vit4ts_score(values: np.ndarray, *, device: str = "cpu", threads: int = 4,
                 cache_dir: Path | None = None) -> np.ndarray:
    """ViT4TS scores of one series; with `cache_dir`, cached on disk by the content of the series."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    key = hashlib.sha256(b"vit4ts|%d|" % SEED + np.ascontiguousarray(x).tobytes()).hexdigest()[:20]
    path = Path(cache_dir) / "vit4ts" / f"{key}.npy" if cache_dir is not None else None
    if path is not None and path.exists():
        return np.load(path)
    from .vit4ts import score

    s = score(x, device=device, threads=threads, seed=SEED)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, s)
    return s


def extract_candidates(score: np.ndarray, alpha: float = 0.01, k: int = 8) -> tuple[list[tuple[int, int]], list[int]]:
    """Candidate regions: the Gaussian-rule intervals of the smoothed score (as in VLM4TS), ranked by their
    peak raw score; the top k are returned in index order as half-open [s, e) with their peak rank."""
    s = np.asarray(score, dtype=float)
    segs = [(a, b + 1) for a, b in gauss_intervals(s, alpha)]
    ranked = sorted(segs, key=lambda se: -float(s[se[0]:se[1]].max()))
    rank_of = {se: r + 1 for r, se in enumerate(ranked)}
    top = sorted(ranked[:k])
    return top, [rank_of[se] for se in top]
