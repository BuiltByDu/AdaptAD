"""Per-file VUS-PR published by the TSB-AD benchmark (uni_mergedTable_VUS-PR.csv of
https://github.com/TheDatumOrg/TSB-AD, Apache-2.0), for the detectors compared in the paper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CSV = Path(__file__).resolve().parent / "tsb_ad_u_vus_pr.csv"
# published column -> method id used in the tables and figures
METHODS = {"Sub-KNN": "subknn", "IForest": "iforest", "Sub-PCA": "sub_pca", "LSTMAD": "lstmad",
           "TimesNet": "timesnet", "OmniAnomaly": "omnianomaly", "TimesFM": "timesfm"}


def vus_pr(stems: list[str]) -> pd.DataFrame:
    """Published VUS-PR of METHODS on the given files (rows = stems, columns = published names)."""
    df = pd.read_csv(CSV)
    df.index = df.file.str.replace(".csv", "", regex=False)
    return df.reindex(stems)[list(METHODS)]
