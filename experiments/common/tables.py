"""Table helpers shared by the experiments.

Conventions: VUS-PR and the other TSB-AD metrics are averaged over files (ALL = mean over all files). F1-max follows
the VLM4TS protocol: per file the best contextual F1 over alpha in {0.1, 0.01, 0.001}, averaged over the files of a
dataset, ALL = mean over datasets. Token counts include the threshold phase.
"""

from __future__ import annotations

import pandas as pd

from utils import output

from .config import RESULTS

OUT = RESULTS / "tables"
by_dataset = output.by_dataset


def load_run(name: str) -> pd.DataFrame | None:
    return output.load_run(RESULTS / name)


def save(name: str, T: pd.DataFrame, title: str) -> None:
    output.save_table(OUT, name, T, title)


def harness_row(df: pd.DataFrame) -> dict:
    """Detection, inspection calls and tokens per file of one run."""
    thr_in = df["thr_prompt_tokens"].fillna(0) if "thr_prompt_tokens" in df else 0
    thr_out = df["thr_completion_tokens"].fillna(0) if "thr_completion_tokens" in df else 0
    return {"files": len(df), "VUS-PR": df["agent:VUS-PR"].mean(),
            "F1-max": by_dataset(df, "agent:ctx_F1max", "datasets")["ALL"],
            **{f"#{t}": df[f"calls:{t}"].mean() for t in ("render", "read_values", "find_similar_segments")},
            "in tok/file (k)": (df["prompt_tokens"] + thr_in).mean() / 1e3,
            "out tok/file (k)": (df["completion_tokens"] + thr_out).mean() / 1e3}
