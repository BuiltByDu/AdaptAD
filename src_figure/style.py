"""Matplotlib style of the paper figures (ICASSP: all text >= 9 pt, Times-like serif, embedded fonts)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

COLUMN_WIDTH = {"icassp_single": 3.39, "icassp_double": 7.00}  # inches
CLIQUE_COLOR = "#5B8DBF"


def apply_style(font_size: float = 9) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": font_size, "axes.titlesize": font_size + 1, "axes.labelsize": font_size,
        "xtick.labelsize": font_size, "ytick.labelsize": font_size, "legend.fontsize": font_size,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.grid": True, "grid.linestyle": ":", "grid.linewidth": 0.4, "grid.alpha": 0.4,
        "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "#cccccc", "legend.fancybox": False,
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "figure.constrained_layout.use": True,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.transparent": True,
    })


def save_figure(fig, out_path: str | Path, formats: tuple[str, ...] = ("pdf",)) -> Path:
    out = Path(out_path).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_suffix(f".{fmt}") for fmt in formats]
    for p in paths:
        fig.savefig(p, transparent=True)
    plt.close(fig)
    return paths[0]
