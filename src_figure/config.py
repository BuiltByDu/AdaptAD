"""Method registry of the figures (display names, order, CD-diagram grouping) and paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "output" / "results" / "tables" / "results.csv"  # written by experiments.main.tables
FIGURES_DIR = ROOT / "output" / "figures"

PRIMARY_METRIC = "VUS-PR"

# method ids are the column prefixes of results.csv
METHOD_DISPLAY = {
    "subknn": "Sub-KNN", "iforest": "IForest", "sub_pca": "Sub-PCA", "lstmad": "LSTMAD", "timesnet": "TimesNet",
    "omnianomaly": "OmniAnomaly", "timesfm": "TimesFM", "llmtsad": "LLM-TSAD", "llmad": "LLMAD",
    "vta": "VisualTimeAnomaly", "vit4ts": "ViT4TS", "vlm4ts": "VLM4TS", "ours": "AdaptAD", "others": "Others",
}
METHOD_SHORT = {"vta": "VisualTimeAnom.", "ours": "Ours"}

# methods shown, in order; methods without a column in results.csv are skipped
METHOD_ORDER = ["subknn", "iforest", "sub_pca", "lstmad", "timesnet", "omnianomaly", "timesfm",
                "llmtsad", "llmad", "vta", "vit4ts", "vlm4ts", "ours"]

# CD diagram: these methods share one label (their rank range); statistics still use every method
CD_COLLAPSE = {"others": ["iforest", "lstmad", "timesnet", "omnianomaly", "sub_pca", "llmtsad", "llmad", "vta"]}


def short_label(method_id: str) -> str:
    return METHOD_SHORT.get(method_id, METHOD_DISPLAY.get(method_id, method_id))
