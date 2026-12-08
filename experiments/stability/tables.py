"""Stability tables -> output/results/tables/stability.csv and stability_consistency.csv.

    python -m experiments.stability.tables                 # the repeated runs
    python -m experiments.stability.tables --runs main     # one run: the paired test against the screener only

stability               per run: VUS-PR, F1-max and the paired VUS-PR test against the screener (ViT4TS) -- mean gain,
                        95% bootstrap CI, Wilcoxon signed-rank p, wins / ties / losses over files; then mean and std
stability_consistency   spread of the per-file VUS-PR over the runs, and agreement of the decisions: every candidate
                        is labelled down / keep / up in each run (the screener is deterministic, so the candidates
                        are the same) and compared across runs
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..common.config import RESULTS
from ..common.tables import OUT, by_dataset, load_run
from .run import NAME

DIRECTIONS = ("down", "keep", "up")


def paired_test(gain: pd.Series, n_boot: int = 1_000_000, seed: int = 0) -> dict:
    x = gain.to_numpy()
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[rng.integers(0, len(x), (10_000, len(x)))].mean(1) for _ in range(n_boot // 10_000)])
    nz = x[np.abs(x) > 1e-9]  # the signed-rank test drops zero differences
    return {"gain": x.mean(), "CI low": np.quantile(means, 0.025), "CI high": np.quantile(means, 0.975),
            "p": stats.wilcoxon(nz).pvalue, "wins": int((x > 1e-9).sum()), "ties": int(len(x) - len(nz)),
            "losses": int((x < -1e-9).sum())}


def direction(cand: tuple[int, int], proposals: list[dict]) -> int:
    hit = [p for p in proposals if p["start"] < cand[1] and cand[0] < p["end"]]
    if any(p["factor"] > 1 for p in hit):  # as in the score fusion: a raised sub-region decides the candidate
        return DIRECTIONS.index("up")
    if hit and all(p["factor"] < 1 for p in hit):
        return DIRECTIONS.index("down")
    return DIRECTIONS.index("keep")


def fleiss_kappa(labels: np.ndarray) -> float:
    """labels: (items, raters) category indices."""
    n_items, n_raters = labels.shape
    counts = np.stack([(labels == k).sum(1) for k in range(len(DIRECTIONS))], axis=1)
    p_item = ((counts ** 2).sum(1) - n_raters) / (n_raters * (n_raters - 1))
    p_cat = counts.sum(0) / (n_items * n_raters)
    pe = float((p_cat ** 2).sum())
    return float((p_item.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def _record(run: str, stem: str) -> dict:
    return json.loads((Path(RESULTS) / run / "cases" / stem / "transcript.json").read_text())["record"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="run names (default: the stability runs that exist)")
    args = ap.parse_args()
    runs = args.runs or [p.name for p in sorted(Path(RESULTS).glob(f"{NAME}-r*")) if (p / "per_file.csv").exists()]
    D = {r: load_run(r) for r in runs}
    if not D or any(d is None for d in D.values()):
        raise SystemExit("no stability run yet" if not D else f"missing run: {[r for r, d in D.items() if d is None]}")
    stems = list(D[runs[0]].index)
    if any(set(d.index) != set(stems) for d in D.values()):
        raise SystemExit("the runs cover different files")
    D = {r: d.loc[stems] for r, d in D.items()}

    rows = {r: {"files": len(d), "VUS-PR": d["agent:VUS-PR"].mean(),
                "F1-max": by_dataset(d, "agent:ctx_F1max", "datasets")["ALL"],
                **paired_test(d["agent:VUS-PR"] - d["screen:VUS-PR"])} for r, d in D.items()}
    T = pd.DataFrame(rows).T
    if len(runs) > 1:
        over_runs = ["VUS-PR", "F1-max", "gain"]
        T.loc["mean", over_runs], T.loc["std", over_runs] = T[over_runs].mean(), T[over_runs].std(ddof=1)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "stability.csv")
    counts = {c: (lambda v: "" if pd.isna(v) else f"{v:.0f}") for c in ("files", "wins", "ties", "losses")}
    print(T.to_string(formatters={**counts, "p": lambda v: "" if pd.isna(v) else f"{v:.1e}"},
                      float_format=lambda v: f"{v:.3f}", na_rep=""))
    if len(runs) < 2:
        return

    V = pd.DataFrame({r: d["agent:VUS-PR"] for r, d in D.items()})
    sd, spread = V.std(axis=1, ddof=1), V.max(axis=1) - V.min(axis=1)
    labels = []
    for stem in stems:
        recs = [_record(r, stem) for r in runs]
        cands = [tuple(c) for c in recs[0]["candidates"]]
        if any([tuple(c) for c in rec["candidates"]] != cands for rec in recs):
            raise SystemExit(f"{stem}: the runs have different candidates")
        labels += [[direction(c, rec["proposals"]) for rec in recs] for c in cands]
    L = np.array(labels)
    C = pd.Series({"per-file VUS-PR std (mean)": sd.mean(), "per-file VUS-PR std (median)": sd.median(),
                   "share of files with VUS-PR range < 0.05": float((spread < 0.05).mean()),
                   "same direction in all runs": float((L == L[:, :1]).all(1).mean()),
                   "pairwise agreement": float(np.mean([(L[:, i] == L[:, j]).mean()
                                                        for i, j in combinations(range(len(runs)), 2)])),
                   "Fleiss' kappa": fleiss_kappa(L)}, name="value")
    C.to_csv(OUT / "stability_consistency.csv")
    print(f"\n{len(L)} candidates in {len(stems)} files\n" + C.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
