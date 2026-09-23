"""The agent's toolbox for one univariate series.

The toolbox sees only the values (n,), the screener score (n,) and the candidate regions -- no file name,
no label, no dataset name. Every inspection call returns an evidence id (E1, E2, ...) that decisions cite.

  render                 plot a range with context (min/max envelope when points exceed pixels)
  read_values            values of a range (point values when short, 40-bin summary when long), z-scores
  find_similar_segments  search the series' own history for the same shape (z-normalised correlation distance)
  propose_adjustment     one of six score levels on a region (narrow, widen or add regions)
  finish                 end the investigation
  set_threshold          threshold phase: a threshold on the final score -> interval output
"""

from __future__ import annotations

import base64
import io
import json
import math
import threading
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

from ..config import INSPECTION_TOOLS  # noqa: E402

__all__ = ["INSPECTION_TOOLS", "LEVELS", "THRESHOLD_TOOL", "ToolError", "Toolbox", "strip_images", "tool_schemas"]

#: score multiplier of each decision level
LEVELS = {"remove": 0.1, "strong_down": 0.25, "down": 0.5, "keep": 1.0, "up": 2.0, "strong_up": 4.0}

_IMG_W, _DPI = 1000, 100
_plot_lock = threading.Lock()  # matplotlib is not thread-safe


class ToolError(ValueError):
    """Bad tool arguments; returned to the model so it can retry."""


def _png_b64(fig: Figure) -> str:
    buf = io.BytesIO()
    with _plot_lock:
        fig.savefig(buf, format="png", dpi=_DPI)
    return base64.b64encode(buf.getvalue()).decode()


class Toolbox:
    def __init__(self, values: np.ndarray, score: np.ndarray, candidates: list[tuple[int, int]], period: int,
                 img_dir: Path, *, screener: bool = True) -> None:
        self.x = np.asarray(values, dtype=np.float64).reshape(-1)
        self.n = self.x.shape[0]
        self.score = np.asarray(score, dtype=np.float64).reshape(-1)
        self.cands = [(int(s), int(e)) for s, e in candidates]  # half-open [s, e)
        self.period = int(period)
        self.screener = bool(screener)  # False: no screener input, decisions can only mark anomalies
        self.img_dir = Path(img_dir)
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.evidence: list[dict[str, Any]] = []
        self.proposals: list[dict[str, Any]] = []
        self.done = False
        self.finish_summary = ""
        self.max_new_len = max(4 * self.period, 100)  # length limit of a new region / of a widening
        self._mu = float(self.x.mean())
        self._sd = float(self.x.std()) or 1.0
        self.z = (self.x - self._mu) / self._sd  # everything shown to the model is a whole-series z-score
        self.runner_up_pct: list[float] = []
        self._ref_cache: dict[int, dict[str, Any]] = {}

    # ---- helpers -----------------------------------------------------------------------------------
    def _region(self, start: Any, end: Any) -> tuple[int, int]:
        try:
            s, e = int(start), int(end)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"start/end must be integers, got {start!r}, {end!r}") from exc
        if not (0 <= s < e <= self.n):
            raise ToolError(f"region [{s}, {e}) is outside [0, {self.n}) or empty")
        return s, e

    def _overlaps_candidate(self, s: int, e: int) -> bool:
        return any(cs < e and s < ce for cs, ce in self.cands)

    def call(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, str]] | None]:
        """Run one tool -> (JSON result for the model, optional [(caption, png base64)])."""
        fn = {"find_similar_segments": self.find_similar_segments, "read_values": self.read_values,
              "render": self.render, "propose_adjustment": self.propose_adjustment, "finish": self.finish}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}, None
        try:
            result = fn(**args)
        except ToolError as exc:
            return {"error": str(exc)}, None
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}, None
        imgs = result.pop("_images", None)
        eid = f"E{len(self.evidence) + 1}"
        self.evidence.append({"id": eid, "tool": name, "args": args, "result": result})
        result["evidence_id"] = eid
        return result, imgs

    def runner_ups(self, k: int, min_percentile: float) -> list[tuple[int, int]]:
        """Scan-phase hints: the k highest local peaks of the screener score outside the candidates (at least
        one period apart, each +-period/2 wide) whose score is above the `min_percentile` of the series."""
        w = max(1, self.period // 2)
        sm = np.convolve(self.score, np.ones(max(1, w // 4)) / max(1, w // 4), mode="same")
        ranks = sm.argsort().argsort() / max(1, self.n - 1)
        masked = sm.copy()
        for s, e in self.cands:
            masked[max(0, s - w):min(self.n, e + w)] = -np.inf
        out: list[tuple[int, int]] = []
        pct: list[float] = []
        for i in np.argsort(-masked):
            if not np.isfinite(masked[i]) or len(out) >= k or ranks[i] < min_percentile:
                break
            if any(abs(i - (s + e) // 2) < self.period for s, e in out):
                continue
            s, e = max(0, int(i) - w), min(self.n, int(i) + w)
            if e - s >= 2:
                out.append((s, e))
                pct.append(float(ranks[i]))
        order = np.argsort([s for s, _ in out])
        self.runner_up_pct = [pct[j] for j in order]
        return [out[j] for j in order]

    # ---- tool: find_similar_segments ---------------------------------------------------------------
    def _reference_best_distance(self, L: int, stride: int, n_ref: int = 40) -> dict[str, Any]:
        """Nearest-neighbour shape distance of up to n_ref ordinary (non-candidate) windows of length L, so the
        model can tell whether a distance is unusual for this series."""
        if L in self._ref_cache:
            return self._ref_cache[L]
        win = np.lib.stride_tricks.sliding_window_view(self.x, L)[::stride]
        starts = np.arange(0, self.n - L + 1, stride)
        sd = win.std(axis=1)
        cand_ok = np.array([not self._overlaps_candidate(int(ws), int(ws) + L) for ws in starts])
        pool = np.flatnonzero(cand_ok & (sd > 0))
        if pool.size < 4:
            self._ref_cache[L] = {"n_ref": 0}
            return self._ref_cache[L]
        refs = pool[np.linspace(0, pool.size - 1, min(n_ref, pool.size)).astype(int)]
        best = []
        for i in refs:
            qz = (win[i] - win[i].mean()) / sd[i]
            corr = np.where(sd > 0, (win @ qz) / (L * np.where(sd > 0, sd, 1.0)), -1.0)
            d = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr)))
            d[(starts > starts[i] - L) & (starts < starts[i] + L)] = np.inf
            best.append(float(d.min()))
        best = np.array(best)
        self._ref_cache[L] = {"n_ref": int(best.size), "median": round(float(np.median(best)), 3),
                              "p90": round(float(np.quantile(best, 0.9)), 3)}
        return self._ref_cache[L]

    def find_similar_segments(self, start: int, end: int, k: int = 5) -> dict[str, Any]:
        s, e = self._region(start, end)
        if e - s < 8:  # too short to have a shape: widen symmetrically to at least 8 points
            pad = (8 - (e - s) + 1) // 2
            s, e = max(0, s - pad), min(self.n, e + pad)
        L = e - s
        if L >= self.n // 2:
            raise ToolError("query is longer than half the series; narrow it")
        stride = max(1, math.ceil(self.n * L / 2e7))
        starts = np.arange(0, self.n - L + 1, stride)
        q = self.x[s:e]
        qsd = q.std()
        if qsd == 0:
            raise ToolError("the query is constant; nothing to match")
        qz = (q - q.mean()) / qsd
        win = np.lib.stride_tricks.sliding_window_view(self.x, L)[::stride]
        sd = win.std(axis=1)
        corr = np.where(sd > 0, (win @ qz) / (L * np.where(sd > 0, sd, 1.0)), -1.0)
        dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr)))  # 0 same shape, sqrt(2) unrelated, 2 mirrored
        amp = sd / qsd
        dist[(starts < e) & (starts + L > s)] = np.inf  # exclude windows overlapping the query

        picks: list[dict[str, Any]] = []
        for _ in range(int(min(max(1, k), 10))):
            i = int(np.argmin(dist))
            if not np.isfinite(dist[i]):
                break
            ws = int(starts[i])
            level = float((self.x[ws:ws + L].mean() - q.mean()) / self._sd)
            picks.append({"start": ws, "end": ws + L, "shape_distance": round(float(dist[i]), 3),
                          "amplitude_ratio": round(float(amp[i]), 3),
                          "level_shift_in_series_std": round(level, 3),
                          "in_candidate": self._overlaps_candidate(ws, ws + L)})
            dist[(starts > ws - L) & (starts < ws + L)] = np.inf  # non-maximum suppression
        # a match counts as recurrence only with a close shape, a comparable amplitude and outside the candidates
        strong = [m for m in picks if m["shape_distance"] < 0.5 and 0.5 <= m["amplitude_ratio"] <= 2.0
                  and not m["in_candidate"]]
        ref = self._reference_best_distance(L, stride)
        best = picks[0]["shape_distance"] if picks else None
        ctx = ""
        if ref.get("n_ref") and best is not None:
            if best <= ref["median"]:
                ctx = (f"For comparison, an ordinary window of this length in this series has a nearest-neighbour "
                       f"distance of about {ref['median']} (median; 90% below {ref['p90']}): the query is as easy to "
                       "match as ordinary data.")
            elif best > ref["p90"]:
                ctx = (f"For comparison, ordinary windows of this length in this series find a neighbour within "
                       f"{ref['median']} (median) and 90% within {ref['p90']}: the query is MORE unique than 90% of "
                       "ordinary windows.")
            else:
                ctx = (f"For comparison, ordinary windows of this length in this series find a neighbour within "
                       f"{ref['median']} (median) and 90% within {ref['p90']}: the query is somewhat harder to match "
                       "than ordinary data.")
        if strong:
            verdict = (f"RECURS: {len(strong)} comparable match(es) outside the candidates (same shape and amplitude) "
                       "-- the pattern is probably normal for this series. " + ctx)
        elif any(m["shape_distance"] < 0.5 for m in picks):
            verdict = ("NO comparable recurrence: the closest shapes have a very different amplitude or lie inside "
                       "another candidate. Treat the query as NOT recurring; do not hedge on this evidence. " + ctx)
        else:
            verdict = ("NO recurrence: best shape_distance >= 0.5 (0 = identical, ~1.4 = unrelated). The listed "
                       "windows are just the least dissimilar ones. Treat the query as NOT recurring; do not hedge "
                       "on this evidence. " + ctx)
        out = {"query": [s, e], "recurrence": "strong" if strong else "none", "verdict": verdict.strip(),
               "typical_best_distance_in_series": ref, "matches": picks,
               "note": ("shape_distance: 0 = identical shape, ~1.4 = unrelated, 2 = mirrored. "
                        "amplitude_ratio = match std / query std. in_candidate = the match lies inside "
                        "another flagged candidate.")}
        if L > 1.5 * self.period:
            # a query spanning several periods always matches the cycle itself, not the defect inside it
            out["warning"] = (f"the query spans {L / self.period:.1f} periods: a close match only says the "
                              "overall cycle recurs, NOT that the suspicious detail inside it does. Narrow the "
                              "query to the suspicious part (<= 1 period) before using this as evidence to remove.")
        return out

    # ---- tool: read_values -------------------------------------------------------------------------
    def read_values(self, start: int, end: int) -> dict[str, Any]:
        s, e = self._region(start, end)
        seg = self.z[s:e]
        out: dict[str, Any] = {
            "region": [s, e], "n": int(e - s),
            "mean": round(float(seg.mean()), 3), "std": round(float(seg.std()), 3),
            "min": {"value": round(float(seg.min()), 3), "at": int(s + seg.argmin())},
            "max": {"value": round(float(seg.max()), 3), "at": int(s + seg.argmax())},
            "max_abs_step": round(float(np.abs(np.diff(seg)).max()), 3) if e - s > 1 else 0.0,
            "whole_series_z": {"min": round(float(self.z.min()), 3), "max": round(float(self.z.max()), 3)},
            "raw_scale": {"mean": round(self._mu, 4), "std": round(self._sd, 4), "note": "raw = z * std + mean"},
            "units": "all values are z-scores (whole-series mean 0, std 1)",
        }
        if e - s <= 400:
            out["values_z"] = [round(float(v), 3) for v in seg]
        else:
            bins = np.array_split(np.arange(s, e), 40)
            out["bins_z"] = [{"start": int(b[0]), "end": int(b[-1]) + 1, "min": round(float(self.z[b].min()), 3),
                              "max": round(float(self.z[b].max()), 3), "mean": round(float(self.z[b].mean()), 3)}
                             for b in bins]
            out["note"] = "range too long for point values: 40 bins; narrow the range for exact values"
        return out

    # ---- tool: render ------------------------------------------------------------------------------
    def _draw(self, lo: int, hi: int, shade: list[tuple[int, int]], labels: bool) -> dict[str, Any]:
        pts = hi - lo
        envelope = pts > _IMG_W
        fig = Figure(figsize=(_IMG_W / _DPI, 3.2), dpi=_DPI)
        ax = fig.add_subplot(111)
        y = self.z[lo:hi]
        if envelope:
            # one bin per pixel column: min/max envelope + midline; a single-point spike keeps a vertical line
            edges = np.linspace(0, pts, _IMG_W + 1).astype(int)
            pairs = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
            bmin = np.array([y[a:b].min() for a, b in pairs])
            bmax = np.array([y[a:b].max() for a, b in pairs])
            bmid = np.array([(a + b) / 2 for a, b in pairs]) + lo
            ax.fill_between(bmid, bmin, bmax, color="k", alpha=0.35, linewidth=0)
            ax.plot(bmid, (bmin + bmax) / 2, color="k", linewidth=0.6)
        else:
            ax.plot(np.arange(lo, hi), y, color="k", linewidth=0.8, marker="." if pts <= 300 else None, markersize=2)
        for s, e in shade:
            ax.axvspan(s, e, color="red", alpha=0.25, linewidth=0)
            if labels:
                ax.text(s, ax.get_ylim()[1], f"{s}", fontsize=7, color="red", va="top")
        ax.set_xlim(lo, hi)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)
        ax.set_ylabel("z-score", fontsize=8)
        ax.set_xlabel("index", fontsize=8)
        fig.tight_layout()
        meta = {"n_panels": 1, "panels": [[lo, hi]], "points_per_pixel": round(pts / _IMG_W, 2),
                "envelope_used": envelope}
        return {"b64": _png_b64(fig), "meta": meta}

    def render(self, start: int, end: int, left: int = -1, right: int = -1) -> dict[str, Any]:
        s, e = self._region(start, end)
        default = max(e - s, 2 * self.period)  # at least left:target:right = 1:1:1 and two periods
        left = default if left is None or int(left) < 0 else int(left)
        right = default if right is None or int(right) < 0 else int(right)
        lo, hi = max(0, s - left), min(self.n, e + right)
        d = self._draw(lo, hi, [(s, e)], labels=False)
        eid = len(self.evidence) + 1
        path = self.img_dir / f"E{eid}_{lo}_{hi}.png"
        path.write_bytes(base64.b64decode(d["b64"]))
        note = "red shading = target; y axis = z-score. The image(s) follow in the next message."
        if d["meta"]["envelope_used"]:
            note += (" Still compressed (min/max envelope): single-point spikes survive as thin lines but shapes and "
                     f"small dips are lost; for full resolution ask for at most {_IMG_W} points per panel.")
        return {"target": [s, e], "shown": [lo, hi], "points_shown": hi - lo, **d["meta"], "note": note,
                "image_file": path.name, "_images": [(f"E{eid}: indices [{lo}, {hi})", d["b64"])]}

    def overview(self) -> tuple[dict[str, Any], list[tuple[str, str]]]:
        """The whole series with every candidate shaded (free: not a tool call)."""
        d = self._draw(0, self.n, self.cands, labels=True)
        (self.img_dir / "overview.png").write_bytes(base64.b64decode(d["b64"]))
        return {"points": self.n, **d["meta"]}, [("overview: the whole series", d["b64"])]

    # ---- decisions ---------------------------------------------------------------------------------
    def propose_adjustment(self, start: int, end: int, level: str, reason: str,
                           evidence: list[str] | None = None) -> dict[str, Any]:
        s, e = self._region(start, end)
        if level not in LEVELS:
            raise ToolError(f"level must be one of {list(LEVELS)}")
        if not self.screener and LEVELS[level] <= 1:
            raise ToolError("no screener in this mode: a proposal marks an anomalous region, use `strong_up` "
                            "(confident) or `up` (probable); a dip is also an anomaly, the level is not a direction")
        evidence = [str(v) for v in (evidence or [])]
        known = {rec["id"] for rec in self.evidence}
        bad = [v for v in evidence if v not in known]
        if bad:
            raise ToolError(f"unknown evidence ids {bad}; known: {sorted(known)}")
        if level != "keep" and not evidence:
            raise ToolError("this decision must cite at least one evidence id")
        if not self._overlaps_candidate(s, e):
            if e - s > self.max_new_len:
                raise ToolError(f"a new region (no overlap with any candidate) may span at most "
                                f"{self.max_new_len} points; got {e - s}")
        else:
            span = [(cs, ce) for cs, ce in self.cands if cs < e and s < ce]
            lo, hi = min(cs for cs, _ in span), max(ce for _, ce in span)
            if s < lo - self.max_new_len or e > hi + self.max_new_len:
                raise ToolError(f"a region may extend at most {self.max_new_len} points beyond the "
                                f"candidate(s) it overlaps ([{lo}, {hi}))")
        replaced = [p for p in self.proposals if p["start"] < e and s < p["end"]]
        self.proposals = [p for p in self.proposals if p not in replaced]
        self.proposals.append({"start": s, "end": e, "level": level, "factor": LEVELS[level],
                               "reason": str(reason)[:500], "evidence": evidence,
                               "is_new_region": not self._overlaps_candidate(s, e)})
        return {"accepted": True, "replaced": len(replaced),
                "proposals_so_far": [{k: p[k] for k in ("start", "end", "level")} for p in self.proposals]}

    def finish(self, summary: str = "") -> dict[str, Any]:
        self.done = True
        self.finish_summary = str(summary)[:1000]
        return {"ok": True, "n_decisions": len(self.proposals)}

    # ---- threshold phase (interval output) ---------------------------------------------------------
    @staticmethod
    def intervals_at(score: np.ndarray, thr: float, gap: int) -> list[tuple[int, int]]:
        """Maximal runs with score >= thr (half-open); runs closer than `gap` are merged."""
        mask = np.asarray(score) >= thr
        d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
        out: list[tuple[int, int]] = []
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if out and a - out[-1][1] < gap:
                out[-1] = (out[-1][0], int(b))
            else:
                out.append((int(a), int(b)))
        return out

    def threshold_options(self, final: np.ndarray, proposals: list[dict[str, Any]]) -> dict[str, Any]:
        """Quantile thresholds with the intervals each produces, and the final-score peak of every region."""
        gap = max(2, self.period // 4)
        rows = []
        for q in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999):
            thr = float(np.quantile(final, q))
            iv = self.intervals_at(final, thr, gap)
            rows.append({"quantile": q, "threshold": round(thr, 4), "n_intervals": len(iv),
                         "points_above": int(sum(e - s for s, e in iv)),
                         "longest": int(max((e - s for s, e in iv), default=0))})
        regions = [{"region": [p["start"], p["end"]], "level": p["level"],
                    "peak_score": round(float(final[p["start"]:p["end"]].max()), 4),
                    "min_score": round(float(final[p["start"]:p["end"]].min()), 4)} for p in proposals]
        cands = [{"candidate": i + 1, "region": [s, e], "peak_score": round(float(final[s:e].max()), 4)}
                 for i, (s, e) in enumerate(self.cands)]
        return {"score_max": round(float(final.max()), 4), "score_median": round(float(np.median(final)), 4),
                "merge_gap": gap, "quantile_table": rows, "decision_regions": regions, "candidates": cands}

    def score_plot(self, final: np.ndarray, thresholds: list[tuple[float, float]]) -> list[tuple[str, str]]:
        """Final score with shaded candidates and dashed quantile thresholds."""
        n = len(final)
        fig = Figure(figsize=(_IMG_W / _DPI, 3.2), dpi=_DPI)
        ax = fig.add_subplot(111)
        if n > _IMG_W:
            edges = np.linspace(0, n, _IMG_W + 1).astype(int)
            pairs = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
            ax.plot([(a + b) / 2 for a, b in pairs], [final[a:b].max() for a, b in pairs], color="k", linewidth=0.7)
        else:
            ax.plot(np.arange(n), final, color="k", linewidth=0.7)
        for s, e in self.cands:
            ax.axvspan(s, e, color="red", alpha=0.2, linewidth=0)
        for q, thr in thresholds:
            ax.axhline(thr, color="tab:blue", linestyle="--", linewidth=0.7)
            ax.text(n - n * 0.005, thr, f"q{q}", fontsize=7, color="tab:blue", ha="right", va="bottom")
        ax.set_xlim(0, n)
        ax.set_ylabel("final anomaly score", fontsize=8)
        ax.set_xlabel("index", fontsize=8)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        b64 = _png_b64(fig)
        (self.img_dir / "final_score.png").write_bytes(base64.b64decode(b64))
        return [("final score: the whole series", b64)]

    def dump(self) -> dict[str, Any]:
        return {"evidence": self.evidence, "proposals": self.proposals, "finish_summary": self.finish_summary,
                "candidates": self.cands}


def tool_schemas(include: set[str]) -> list[dict[str, Any]]:
    """OpenAI function-calling schemas of the given tools."""
    region = {"start": {"type": "integer", "description": "start index (inclusive)"},
              "end": {"type": "integer", "description": "end index (exclusive)"}}
    specs = {
        "find_similar_segments": (
            "Search this series' own history for segments whose SHAPE matches [start,end). "
            "Windows overlapping the query are excluded. Use it to test 'is this pattern recurring?'.",
            {**region, "k": {"type": "integer", "description": "number of matches, 1-10 (default 5)"}},
            ["start", "end"]),
        "read_values": (
            "Read the values of [start,end) with summary statistics (short ranges: every value; longer: 40 bins).",
            {**region}, ["start", "end"]),
        "render": (
            "Draw [start,end) (red shading) with `left` and `right` context points. Default context "
            "= max(target length, 2 periods) on each side. "
            "When points_per_pixel > 1 a min/max envelope is drawn and fine detail is lost.",
            {**region,
             "left": {"type": "integer", "description": "context points before start (-1 = default)"},
             "right": {"type": "integer", "description": "context points after end (-1 = default)"}},
            ["start", "end"]),
        "propose_adjustment": (
            "Submit a decision for a region. Levels: remove (false alarm), strong_down, down, keep, up, "
            "strong_up. The region may be a sub-range of a candidate (narrow it), extend beyond it "
            "(widen it), or be a short region no screener flagged (a new finding). Non-keep levels must "
            "cite evidence ids. A region overlapping an earlier proposal REPLACES it.",
            {**region, "level": {"type": "string", "enum": list(LEVELS)},
             "reason": {"type": "string", "description": "one or two sentences, concrete"},
             "evidence": {"type": "array", "items": {"type": "string"},
                          "description": "evidence ids such as [\"E2\", \"E3\"]"}},
            ["start", "end", "level", "reason"]),
        "finish": ("Stop investigating. Call it once every candidate has a decision.",
                   {"summary": {"type": "string"}}, []),
    }
    return [{"type": "function", "function": {"name": name, "description": desc,
                                              "parameters": {"type": "object", "properties": props, "required": req}}}
            for name, (desc, props, req) in specs.items() if name in include]


THRESHOLD_TOOL = {"type": "function", "function": {
    "name": "set_threshold",
    "description": "Set the detection threshold on the final anomaly score: every maximal run of points with "
                   "score >= threshold becomes one detected interval (runs closer than merge_gap are merged). "
                   "Choose it so that the intervals cover the anomalies you confirmed and as little else as "
                   "possible. Quote the number, e.g. a value from the quantile table or just below a region's "
                   "peak_score.",
    "parameters": {"type": "object", "properties": {
        "threshold": {"type": "number"},
        "reason": {"type": "string", "description": "one or two sentences"}},
        "required": ["threshold", "reason"]}}}


def strip_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace base64 images by a placeholder, for the saved transcript."""
    out = []
    for m in messages:
        m = dict(m) if isinstance(m, dict) else m.model_dump()
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [{"type": "image", "note": "<png omitted>"} if p.get("type") == "image_url" else p
                            for p in c]
        out.append(m)
    return json.loads(json.dumps(out, default=str))
