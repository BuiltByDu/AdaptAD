"""results.csv access and the Friedman + Nemenyi test (Demsar 2006) behind the CD diagram."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RESULTS_CSV

# critical values q_alpha of the Nemenyi test (studentized range / sqrt(2), df = inf), alpha = 0.05, by #methods
_Q005 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
         12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}
_Q010 = {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.460, 6: 2.589, 7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920}


def load_results(path: str | Path | None = None) -> pd.DataFrame:
    p = Path(path or RESULTS_CSV)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run python -m experiments.main.tables first")
    return pd.read_csv(p)


def metric_matrix(df: pd.DataFrame, metric: str, methods: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """(n_series, n_methods) matrix of one metric; methods without a column are dropped."""
    kept = [m for m in methods if f"{m}_{metric}" in df.columns]
    return df[[f"{m}_{metric}" for m in kept]].to_numpy(dtype=np.float64), kept


@dataclass
class NemenyiResult:
    methods: list[str]  # sorted by average rank (best first)
    avg_ranks: np.ndarray
    cd: float
    n_datasets: int
    n_methods: int
    alpha: float
    friedman_chi2: float
    friedman_p: float


def _ranks(mat: np.ndarray) -> np.ndarray:
    """Rank 1 = best (highest value) in every row; ties get the average rank."""
    ranks = np.empty_like(mat)
    for i, row in enumerate(mat):
        vals = -row
        order = np.argsort(vals, kind="stable")
        sv = vals[order]
        rk = np.empty(len(vals))
        i0 = 0
        for j in range(1, len(vals) + 1):
            if j == len(vals) or sv[j] != sv[i0]:
                rk[order[i0:j]] = (i0 + j + 1) / 2
                i0 = j
        ranks[i] = rk
    return ranks


def friedman_nemenyi(matrix: np.ndarray, methods: Sequence[str], alpha: float = 0.05) -> NemenyiResult:
    """Friedman test over the series (rows without NaN) and the Nemenyi critical difference."""
    from scipy.stats import friedmanchisquare

    mat = np.asarray(matrix, dtype=np.float64)
    mat = mat[~np.isnan(mat).any(axis=1)]
    n, m = mat.shape
    if n < 2 or m < 2:
        raise ValueError(f"need >= 2 series and >= 2 methods, got {n} x {m}")
    avg = _ranks(mat).mean(axis=0)
    chi2, p = friedmanchisquare(*[mat[:, j] for j in range(m)])
    q = (_Q005 if alpha == 0.05 else _Q010)[m]
    order = np.argsort(avg)
    return NemenyiResult(methods=[list(methods)[i] for i in order], avg_ranks=avg[order],
                         cd=float(q * np.sqrt(m * (m + 1) / (6.0 * n))), n_datasets=n, n_methods=m, alpha=alpha,
                         friedman_chi2=float(chi2), friedman_p=float(p))
