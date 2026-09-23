"""Tables of the main experiment -> output/results/tables/, plus the per-file results.csv read by src_figure.

    python -m experiments.main.tables

main_by_dataset   VUS-PR and F1-max per dataset: TSB-AD published baselines (VUS-PR only), the LLM / VLM
                  baselines (baseline/, their runs are picked up when present), ViT4TS (the screener alone) and AdaptAD
main_metrics      all metrics over the files; for the TSB-AD detectors VUS-PR is the published value and the other
                  metrics come from the local rerun (baseline.tsb_ad)

Interval baselines are scored on their 0/1 detection mask (see eval.evaluate_mask); their F1-max is the
contextual F1 of their intervals (VLM4TS: the best of its three alphas).
"""

from __future__ import annotations

import pandas as pd

from baseline import published
from utils.data import DATASETS

from ..common.config import RESULTS
from ..common.tables import by_dataset, load_run, save
from .run import NAME

METRICS = ["AUC-ROC", "AUC-PR", "VUS-ROC", "VUS-PR", "Standard-F1", "PA-F1", "Event-based-F1", "Affiliation-F"]
# table row -> (run, per_file.csv prefix, method id in results.csv), in the order of the paper
ROWS = {"LLM-TSAD": ("baseline-llmtsad", "iv", "llmtsad"), "LLMAD": ("baseline-llmad", "iv", "llmad"),
        "VisualTimeAnomaly": ("baseline-vta", "iv", "vta"), "ViT4TS": (NAME, "screen", "vit4ts"),
        "VLM4TS": ("baseline-vlm4ts", "iv", "vlm4ts"), "AdaptAD": (NAME, "agent", "ours")}
TSB_AD_RUN = "baseline-tsb-ad"  # local rerun of the TSB-AD detectors: every metric except VUS-PR, and F1-max
RESULTS_CSV = RESULTS / "tables" / "results.csv"


def _vus_f1(df: pd.DataFrame, vus: str, f1: str) -> pd.Series:
    """VUS-PR (ALL over files) and F1-max (ALL over datasets) by dataset; F1-max only when the column exists."""
    parts = [by_dataset(df, vus, "files").rename(lambda c: f"VUS-PR {c}")]
    if f1 in df:
        parts.append(by_dataset(df, f1, "datasets").rename(lambda c: f"F1-max {c}"))
    return pd.concat(parts)


def _runs(stems) -> dict[str, tuple[pd.DataFrame, str, str]]:
    """Table rows whose run exists: name -> (per_file restricted to `stems`, prefix, method id)."""
    out = {}
    for name, (run, prefix, mid) in ROWS.items():
        df = load_run(run)
        if df is not None and f"{prefix}:VUS-PR" in df:
            out[name] = (df.reindex(stems).dropna(subset=[f"{prefix}:VUS-PR"]), prefix, mid)
    return out


def _tsb_ad(stems) -> dict[str, pd.DataFrame]:
    """Published name -> rerun metrics `<metric>` restricted to `stems`, VUS-PR replaced by the published value."""
    df = load_run(TSB_AD_RUN)
    pub = published.vus_pr(list(stems))
    out = {}
    for col in published.METHODS:
        cols = {f"{col}:{m}": m for m in [*METRICS, "ctx_F1max"]}
        if df is None or f"{col}:VUS-PR" not in df:
            out[col] = pd.DataFrame({"VUS-PR": pub[col]})
            continue
        d = df.reindex(stems)[list(cols)].rename(columns=cols)
        d["VUS-PR"] = pub[col]
        out[col] = d
    return out


def figure_results(df: pd.DataFrame, rows: dict) -> pd.DataFrame:
    """One row per file: dataset_id / collection / n_len and `<method id>_<metric>` columns."""
    out = pd.DataFrame({"dataset_id": df.index, "collection": df["dataset"].values, "n_len": df["n"].values})
    for col, d in _tsb_ad(df.index).items():
        for m in d.columns:
            out[f"{published.METHODS[col]}_{'F1-max' if m == 'ctx_F1max' else m}"] = d[m].values
    for d, prefix, mid in rows.values():
        d = d.reindex(df.index)
        for m in METRICS:
            out[f"{mid}_{m}"] = d[f"{prefix}:{m}"].values
        out[f"{mid}_F1-max"] = d[f"{prefix}:ctx_F1max"].values
    return out


def main() -> None:
    df = load_run(NAME)
    if df is None:
        raise SystemExit("no main run yet: python -m experiments.main.run")
    rows = _runs(list(df.index))
    tsb = {col: d.assign(dataset=df["dataset"]) for col, d in _tsb_ad(df.index).items()}
    by_ds = {col: _vus_f1(d, "VUS-PR", "ctx_F1max") for col, d in tsb.items()}
    by_ds.update({name: _vus_f1(d, f"{p}:VUS-PR", f"{p}:ctx_F1max") for name, (d, p, _) in rows.items()})
    cols = [f"{m} {d}" for m in ("VUS-PR", "F1-max") for d in [*DATASETS, "ALL"]]
    save("main_by_dataset", pd.DataFrame(by_ds).T.reindex(columns=cols), f"VUS-PR and F1-max by dataset ({len(df)} files)")

    agg = {}
    for col, d in tsb.items():
        if "ctx_F1max" in d:
            agg[col] = d[METRICS].mean()
            agg[col]["F1-max"] = by_dataset(d, "ctx_F1max", "datasets")["ALL"]
    for name, (d, prefix, _) in rows.items():
        r = d[[f"{prefix}:{m}" for m in METRICS]].mean().rename(lambda c: c.split(":", 1)[1])
        r["F1-max"] = by_dataset(d, f"{prefix}:ctx_F1max", "datasets")["ALL"]
        agg[name] = r
    save("main_metrics", pd.DataFrame(agg).T, f"All metrics over {len(df)} files")

    figure_results(df, rows).to_csv(RESULTS_CSV, index=False)
    print(f"\nper-file results for the figures: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
