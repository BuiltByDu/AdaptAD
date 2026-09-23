"""Critical-difference (CD) diagram in the style of Demsar (2006).

Layout, top to bottom: optional title, the rank axis (rank 1 on the right), the bars joining methods that are not
significantly different, then the method labels in two columns with leader lines. `collapse` merges the labels
of a group of methods into one (with their rank range); the statistics still use every method.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import short_label
from .stats import NemenyiResult, friedman_nemenyi, metric_matrix
from .style import CLIQUE_COLOR, COLUMN_WIDTH, apply_style, save_figure

_OURS = "ours"  # drawn in bold
_TITLE_Y, _AXIS_Y, _AXIS_Y_NOTITLE = 0.95, 0.72, 0.86
_CLIQUE_Y_TOP, _CLIQUE_STEP = 0.61, 0.08
_LABEL_Y_TOP, _LABEL_STEP, _LABEL_Y_BOTTOM = 0.48, 0.18, 0.03
_FS_TICK, _FS_LABEL, _FS_TITLE = 9, 9, 10


def _cliques(ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    """Maximal runs of methods whose rank differences are all within the critical difference."""
    raw = []
    for i in range(len(ranks)):
        j = max([k for k in range(i + 1, len(ranks)) if abs(ranks[k] - ranks[i]) <= cd + 1e-9], default=i)
        if j > i:
            raw.append((i, j))
    return [c for c in raw if not any(d != c and d[0] <= c[0] and d[1] >= c[1] for d in raw)]


def _draw(ax, res: NemenyiResult, metric: str, collapse: dict[str, list[str]], ranks: str, fs: float,
          show_title: bool) -> None:
    M, methods, avg = res.n_methods, res.methods, res.avg_ranks
    pad = 0.20
    ax.set_xlim(M + pad, 1.0 - pad)  # reversed: rank 1 on the right
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(False)

    axis_y = _AXIS_Y if show_title else _AXIS_Y_NOTITLE
    shift = axis_y - _AXIS_Y
    ax.plot([1.0, M], [axis_y, axis_y], color="black", linewidth=0.9 * fs, clip_on=False)
    for t in range(1, M + 1):
        ax.plot([t, t], [axis_y, axis_y + 0.016], color="black", linewidth=0.7 * fs, clip_on=False)
        ax.text(t, axis_y + 0.032, str(t), ha="center", va="bottom", fontsize=_FS_TICK * fs)
    if show_title:
        ax.text((1.0 + M) / 2, _TITLE_Y, f"{metric} Rank", ha="center", va="top", fontsize=_FS_TITLE * fs,
                weight="bold")

    # bars of non-significant differences; a bar entirely inside one collapsed group carries no information
    member_of = {m: g for g, ms in collapse.items() for m in ms}
    group_pos = {g: min(float(r) for m, r in zip(methods, avg) if member_of.get(m) == g) for g in collapse}
    shown = [group_pos[member_of[m]] if m in member_of else float(r) for m, r in zip(methods, avg)]
    occupied: list[tuple[float, float, float]] = []
    for i, j in _cliques(avg, res.cd):
        groups = {member_of.get(m) for m in methods[i:j + 1]}
        if len(groups) == 1 and None not in groups:
            continue
        lo, hi = sorted([shown[i], shown[j]])
        y = _CLIQUE_Y_TOP + shift
        while any(abs(yy - y) < _CLIQUE_STEP - 0.005 and not (b < lo - 0.05 or a > hi + 0.05) for a, b, yy in occupied):
            y -= _CLIQUE_STEP
        ax.plot([lo - 0.04, hi + 0.04], [y, y], color=CLIQUE_COLOR, linewidth=2.8 * fs, solid_capstyle="butt")
        occupied.append((lo, hi, y))
    clique_bottom = min([y for *_, y in occupied], default=_CLIQUE_Y_TOP + shift)

    def label(name: str, rank_txt: str) -> str:
        return {"inline": f"{name}  ({rank_txt})", "below": f"{name}\n({rank_txt})"}.get(ranks, name)

    entries: list[tuple[str, list[float], bool]] = []  # (label, ranks of the entry, bold)
    seen: set[str] = set()
    for m, r in zip(methods, avg):
        g = member_of.get(m)
        if g is None:
            entries.append((label(short_label(m), f"{r:.2f}"), [float(r)], m == _OURS))
        elif g not in seen:
            seen.add(g)
            rs = [float(rr) for mm, rr in zip(methods, avg) if member_of.get(mm) == g]
            entries.append((label(short_label(g), f"{min(rs):.1f}–{max(rs):.1f}"), rs, False))
    n_right = (len(entries) + 1) // 2  # the best ranks go to the right column
    n_levels = max(n_right, len(entries) - n_right)
    label_top = min(_LABEL_Y_TOP + shift, clique_bottom - 0.10)
    step_cap = _LABEL_STEP * (1.6 if ranks == "below" else 1.0)
    step = min(step_cap, (label_top - _LABEL_Y_BOTTOM) / max(n_levels - 1, 1))
    x_right, x_left, offset = 1.0 - pad * 0.85, M + pad * 0.85, 0.12
    for i, (text, rs, bold) in enumerate(entries):
        lvl, lx, ha = (i, x_right, "left") if i < n_right else (i - n_right, x_left, "right")
        y = label_top - lvl * step
        r = float(min(rs))
        ax.plot([r, r], [axis_y, y], color="black", linewidth=0.5 * fs, clip_on=False)
        ax.plot([r, lx], [y, y], color="black", linewidth=0.5 * fs, clip_on=False)
        ax.text(lx - offset if ha == "left" else lx + offset, y, text, va="center", ha=ha, multialignment=ha,
                fontsize=_FS_LABEL * fs, weight="bold" if bold else "normal", clip_on=False)


def plot_cd_panel(df, methods: Sequence[str], metric: str, *, alpha: float = 0.05, out_path: Path | None = None,
                  column: str = "icassp_double", formats: tuple[str, ...] = ("pdf",),
                  collapse: dict[str, list[str]] | None = None, ranks: str = "inline", font_scale: float = 1.0,
                  show_title: bool = True) -> tuple[Path | None, NemenyiResult]:
    """Draw the CD diagram of `metric` over the rows of results.csv. ranks: "inline" | "below" | "none"."""
    apply_style(9 * font_scale)
    mat, kept = metric_matrix(df, metric, methods)
    res = friedman_nemenyi(mat, kept, alpha=alpha)
    collapse = {g: [m for m in ms if m in kept] for g, ms in (collapse or {}).items()}
    collapse = {g: ms for g, ms in collapse.items() if ms}
    n_entries = res.n_methods - sum(len(ms) - 1 for ms in collapse.values())
    base_h = 0.32 + (0.30 if ranks == "below" else 0.18) * n_entries - (0.0 if show_title else 0.22)
    fig, ax = plt.subplots(1, 1, figsize=(COLUMN_WIDTH[column], max(1.15, base_h) * font_scale))
    _draw(ax, res, metric, collapse, ranks, font_scale, show_title)
    return (save_figure(fig, out_path, formats) if out_path else None), res
