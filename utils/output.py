"""Output files: run results (per_file.csv) in, tables (csv + Markdown) out."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import DATASETS


def load_run(run_dir: Path) -> pd.DataFrame | None:
    """per_file.csv of a run without failed files, indexed by stem; None when the run does not exist."""
    p = Path(run_dir) / "per_file.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "error" in df:
        df = df[df["error"].isna()]
    return df.set_index("stem")


def by_dataset(df: pd.DataFrame, col: str, all_over: str) -> pd.Series:
    """Per-dataset mean of a column; ALL = mean over files ("files") or over datasets ("datasets")."""
    s = df.groupby(df["dataset"])[col].mean().reindex([d for d in DATASETS if d in set(df["dataset"])])
    s["ALL"] = df[col].mean() if all_over == "files" else s.mean()
    return s


def save_table(out_dir: Path, name: str, T: pd.DataFrame, title: str) -> None:
    """Write <name>.csv and a Markdown <name>.md to out_dir and print the table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T.to_csv(out_dir / f"{name}.csv")
    fmt = T.apply(lambda c: c.astype(int).astype(str) if c.name == "files"
                  else c.map(lambda x: "--" if pd.isna(x) else f"{x:.3f}"))
    md = "| method | " + " | ".join(map(str, T.columns)) + " |\n|---|" + "---|" * len(T.columns) + "\n"
    md += "\n".join(f"| {i} | " + " | ".join(r) + " |" for i, r in fmt.iterrows())
    (out_dir / f"{name}.md").write_text(f"# {title}\n\n{md}\n")
    print(f"\n## {title}\n\n{md}")
