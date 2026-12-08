"""AdaptAD on one univariate series: screener -> candidates -> agent investigation -> refined score (-> intervals).

The input is the values alone: no file name, no dataset name, no label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eval.window import eval_window

from .agent.fixed import run_fixed
from .agent.fuse import fuse
from .agent.loop import choose_threshold, run_agent
from .agent.tools import Toolbox
from .config import AdaptADConfig
from .screen import extract_candidates, vit4ts_score


@dataclass
class Screen:
    score: np.ndarray  # (n,) screener score; zeros without a screener
    candidates: list[tuple[int, int]]  # half-open candidate regions
    ranks: list[int]  # rank of each candidate's peak screener score


@dataclass
class Result:
    score: np.ndarray  # (n,) final anomaly score (the main output)
    screen: Screen
    period: int
    record: dict[str, Any]  # agent record: decisions, evidence, usage
    intervals: list[tuple[int, int]] | None  # half-open intervals of the threshold phase, if enabled


def screen(values: np.ndarray, cfg: AdaptADConfig, *, cache_dir: Path | None = None, device: str = "cpu",
           threads: int = 4) -> Screen:
    if not cfg.screener:
        return Screen(np.zeros(len(values)), [], [])
    score = vit4ts_score(values, cache_dir=cache_dir, device=device, threads=threads)
    cands, ranks = extract_candidates(score, cfg.alpha, cfg.max_candidates)
    return Screen(score, cands, ranks)


def detect(values: np.ndarray, client, cfg: AdaptADConfig, workdir: Path, *, scr: Screen | None = None,
           resume: bool = False, **screen_kw) -> Result:
    """Run AdaptAD. `workdir` receives transcript.json (the full conversation and record) and the images shown to
    the model. With `resume`, a finished transcript in `workdir` is reused instead of calling the model again."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    workdir = Path(workdir)
    period = eval_window(values)
    scr = scr or screen(values, cfg, **screen_kw)
    tb = Toolbox(values, scr.score, scr.candidates, period, workdir / "img", screener=cfg.screener)
    transcript = workdir / "transcript.json"
    rec = None
    if resume and transcript.exists():
        rec = json.loads(transcript.read_text())["record"]
        if rec["status"] != "ok":
            rec = None
    if rec is None:
        run = run_fixed if cfg.workflow == "fixed" else run_agent
        rec = run(client, tb, cfg, peak_ranks=scr.ranks, transcript_path=transcript)
    final = fuse(scr.score, rec["proposals"], scr.candidates)

    intervals = None
    if cfg.threshold_phase:
        if rec.get("threshold") is None:
            rec.update(choose_threshold(client, tb, cfg, final, rec["proposals"], rec.get("finish_summary", "")))
            tr = json.loads(transcript.read_text())
            tr["record"] = rec
            transcript.write_text(json.dumps(tr, ensure_ascii=False, indent=1))
        intervals = [tuple(iv) for iv in rec["threshold_intervals"]]
    return Result(final, scr, period, rec, intervals)
