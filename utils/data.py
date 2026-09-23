"""TSB-AD-U data: file selection and loading.

Data source: the TSB-AD benchmark (Liu and Paparrizos, NeurIPS 2024), https://github.com/TheDatumOrg/TSB-AD.
Download and unpack the univariate archive so that the csv files sit directly in one directory:

    wget https://www.thedatum.org/datasets/TSB-AD-U.zip && unzip TSB-AD-U.zip

The default location is data/TSB-AD-U/ in the repository root; pass another directory with --data-root (or set
TSAD_DATA_ROOT). Each file is `<stem>.csv` with a value column and a `Label` column. We evaluate on the 147
NAB / YAHOO / UCR / SMAP / MSL files of the official evaluation split (TSB-AD-U-Eva), listed with their length
and sha256 in data/tsb_ad_u_eva147.tsv.

Labels are read only for evaluation. The detector side receives the values alone; file names are never
shown to the model (a TSB-AD stem ends in `_tr_<k>_1st_<first anomaly index>`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_DATA = Path(__file__).resolve().parents[1] / "data"
DATA_ROOT = Path(os.environ.get("TSAD_DATA_ROOT", _DATA / "TSB-AD-U"))
MANIFEST = _DATA / "tsb_ad_u_eva147.tsv"
TUNING_LIST = _DATA / "tsb_ad_u_tuning.csv"  # TSB-AD-U-Tuning: labelled files disjoint from the evaluation split
DATASETS = ["NAB", "YAHOO", "UCR", "SMAP", "MSL"]


@dataclass(frozen=True)
class Case:
    stem: str
    dataset: str
    values: np.ndarray  # (n,) float64
    labels: np.ndarray  # (n,) int64 in {0, 1}


def dataset_of(stem: str) -> str:
    return stem.split("_")[1]


def train_end(stem: str) -> int:
    """Length of the TSB-AD training prefix, `int(stem.split("_")[-3])` as TSB-AD computes it. Semi-supervised
    detectors train on values[:train_end]; it is never shown to a model."""
    return int(stem.split("_")[-3])


def load(stem: str, root: Path | None = None) -> Case:
    """Load one file the way TSB-AD's Run_Detector_U.py does: read_csv().dropna()."""
    path = Path(root or DATA_ROOT) / f"{stem}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; see utils/data.py for the download link")
    df = pd.read_csv(path).dropna()
    values = np.array(df.iloc[:, 0:-1].values.astype(float), dtype=np.float64)
    labels = df["Label" if "Label" in df.columns else df.columns[-1]].astype(int).to_numpy().astype(np.int64)
    if values.shape[1] != 1:
        raise ValueError(f"{stem}: univariate files only, got {values.shape[1]} channels")
    return Case(stem=stem, dataset=dataset_of(stem), values=values[:, 0], labels=labels)


def select(datasets: list[str] | None = None, per_dataset: int | None = None, max_n: int | None = None,
           stems: list[str] | None = None) -> list[str]:
    """Stems of the evaluation split in manifest order: the first `per_dataset` files of each dataset
    with at most `max_n` points (None = no limit). An explicit `stems` list overrides the filters."""
    if stems:
        return list(stems)
    m = pd.read_csv(MANIFEST, sep="\t")
    m["ds"] = m.stem.map(dataset_of)
    if max_n is not None:
        m = m[m.n <= max_n]
    out = []
    for ds in datasets or DATASETS:
        sub = m[m.ds == ds].stem
        out += list(sub if per_dataset is None else sub.head(per_dataset))
    return out


def tuning_stems(dataset: str) -> list[str]:
    """Stems of the TSB-AD-U-Tuning files of one dataset (baselines that need labelled examples use only these)."""
    names = pd.read_csv(TUNING_LIST).iloc[:, 0]
    return [n[:-4] for n in names if dataset_of(n) == dataset]
