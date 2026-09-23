"""Prompts. They never contain a file name, a dataset name or a label.

One system prompt, specialised along two switches:
  screener  candidates from the TSAD screener are given (False: the agent searches the series itself)
  visual    the renderer is available (False: no overview, no plots; the agent reads values instead)
"""

from __future__ import annotations

import re

_INTRO = {
    True: "A cheap numeric screener has scored every point \
and flagged CANDIDATE regions. Your job is to turn those rough candidates into a precise verdict, using tools \
to gather evidence.",
    False: "There is no numeric screener in this run: no \
candidate regions are given. Your job is to find the anomalous regions yourself, using tools to gather evidence.",
}

_ACTIONS = {
    True: """You may do any of the following with `propose_adjustment`:
- REMOVE a candidate that is a false alarm (`remove`) -- the WHOLE candidate contains no anomaly.
- LOWER (`down`, `strong_down`) or RAISE (`up`, `strong_up`) a region's score, or KEEP it.
- NARROW: if the anomaly is only part of a candidate, propose `up`/`strong_up` on that sub-range and \
`keep` the rest. Never `remove` or lower the rest of a candidate that contains an anomaly: labels in \
this benchmark usually cover a whole disturbed segment (the run-up, the spike and the recovery), not \
just the sharpest point, and removing the surroundings of a real anomaly is the most costly mistake.
- WIDEN: if the anomaly clearly extends beyond the flagged range, propose on the larger range.
- ADD: if you notice a short region no screener flagged, propose on it.""",
    False: """Report every anomalous region with `propose_adjustment`: `strong_up` (confident) or `up` \
(probable). Nothing else in the series is flagged, so what you propose IS the detection. A region should cover \
the whole disturbed segment (the run-up, the spike and the recovery), not just the sharpest point: labels in \
this benchmark usually cover the whole segment.""",
}

_TARGET = {True: "the candidate", False: "a suspicious region"}

_RULES = {
    True: """- Every candidate needs at least one proposal (`keep` is allowed).
- Every non-`keep` proposal must cite evidence. "I cannot see it clearly" is NOT a reason to remove or \
lower; if unsure, `keep`.""",
    False: """- Every proposal must cite evidence. Propose only what the evidence supports; a false region costs \
as much as a missed one.""",
}

_FINISH = {True: "- Finish with `finish` once every candidate has a proposal.",
           False: "- Finish with `finish` once you have inspected the series (proposing nothing is allowed if \
nothing is anomalous)."}


def _system(screener: bool) -> str:
    return f"""You are an anomaly investigator for ONE time series. {_INTRO[screener]}

{_ACTIONS[screener]}

All plots and values are z-scores (whole-series mean 0, std 1). `read_values` also returns the raw mean/std.

You work by calling tools. Each call returns an evidence id (E1, E2, ...). Think in this order:
1. Look at {_TARGET[screener]} in context: `render` it with enough context to see at least two normal \
periods on each side (the overview may already show this).
2. Test whether the pattern recurs: `find_similar_segments`. Its `verdict` says whether a comparable \
match (same shape AND amplitude, outside any candidate) exists: RECURS is strong evidence the pattern is \
normal for this series; NO recurrence means the pattern is unique -- the listed windows are then NOT \
evidence of anything, do not soften a decision because of them. Keep the query to the suspicious part \
(about one period or less): a long query only tells you the cycle recurs.
3. When numbers matter (spike height, level shift size, step size), `read_values`.
4. Submit `propose_adjustment` with the evidence ids that support it.

What counts as anomalous: a single-point or short spike/dip far outside the local range; a level \
shift or trend break that does not recur; a distorted or missing cycle in an otherwise periodic \
series; a change of variance or frequency. What is usually NOT anomalous: a peak that recurs at the \
same amplitude elsewhere; a slow drift shared by the whole series; the first or last few points of \
the series (screener edge effects).

Rules:
{_RULES[screener]}
- Adjust only the points the evidence is about.
- Do not re-submit the same region without new evidence.
- You have a limited tool budget (stated in the first message). Plan calls; do not render the same \
range twice.
{_FINISH[screener]}"""


def _no_visual(text: str) -> str:
    """The renderer ablation: step 1 reads values instead of looking at a plot."""
    text = re.sub(r"1\. Look at (.*?) in context: `render` it .*?\(the overview may already show this\)\.",
                  r"1. Look at \1 in context: `read_values` it with enough context to cover at least two normal "
                  "periods on each side (there are no plots in this run).", text, flags=re.S)
    text = text.replace("All plots and values are z-scores", "All values are z-scores")
    text = re.sub(r"Plan calls; do not render the same \s*range twice\.", "Plan calls; do not read the same range twice.",
                  text)
    assert "render" not in text and "overview" not in text, text
    return text


def system_prompt(screener: bool = True, visual: bool = True) -> str:
    text = _system(screener)
    return text if visual else _no_visual(text)


# ---- scan phase: after the candidates, a few calls reserved for the screener's runner-up regions ----------
SCAN_NOTE = """SCAN FOR MISSED ANOMALIES. The screener misses things (slow level shifts, values at the wrong \
level, a missing cycle, a distorted cycle inside a dense region). After you have dealt with the candidates \
-- or before, if the overview already shows something -- look for anomalies the screener did NOT flag:
- Read the overview for anything that breaks the pattern of the rest of the series and is not shaded red.
- The runner-up regions listed below are where the screener score is highest OUTSIDE the candidates; they \
are hints, not candidates, and most of them are normal. Check the ones that also look odd in the overview.
- `render` a suspicious region with context, confirm with `find_similar_segments` / `read_values`, and \
propose `up` / `strong_up` on it as a new region. A new region is lifted to the score level of the top \
candidates (`strong_up` = as high as the best candidate, `up` = half of that), so only add what you are \
confident about: a false new region costs as much as a missed one.
- Do not add the first or last few points of the series, and do not add a region just because it is the \
largest peak of a normal cycle.
After you call `finish` on the candidates, a SCAN PHASE with extra reserved tool calls follows; you can \
also add regions earlier if the overview already shows something."""

SCAN_NOTE_NOVIS = """SCAN FOR MISSED ANOMALIES. The screener misses things (slow level shifts, values at the wrong \
level, a missing cycle, a distorted cycle inside a dense region). After you have dealt with the candidates, look for \
anomalies the screener did NOT flag:
- The runner-up regions listed below are where the screener score is highest OUTSIDE the candidates; they \
are hints, not candidates, and most of them are normal.
- `read_values` a suspicious region with context, confirm with `find_similar_segments`, and propose `up` / \
`strong_up` on it as a new region. A new region is lifted to the score level of the top candidates (`strong_up` = \
as high as the best candidate, `up` = half of that), so only add what you are confident about: a false new region \
costs as much as a missed one.
- Do not add the first or last few points of the series, and do not add a region just because it is the \
largest peak of a normal cycle.
After you call `finish` on the candidates, a SCAN PHASE with extra reserved tool calls follows."""

SCAN_PHASE = """Candidates done. SCAN PHASE (restricted): {k} extra tool calls, only for the runner-up regions \
R1-R{r} listed in the first message -- the places outside the candidates where the screener score is in the \
top percentiles. Calls elsewhere are rejected. Render them with context (adjacent ones can share one call), \
confirm anything suspicious with `find_similar_segments` / `read_values`, then propose `up` / `strong_up` on \
confirmed new regions -- or add nothing. Then call `finish` again with a one-line summary."""

SCAN_PHASE_NOVIS = """Candidates done. SCAN PHASE (restricted): {k} extra tool calls, only for the runner-up \
regions R1-R{r} listed in the first message -- the places outside the candidates where the screener score is in the \
top percentiles. Calls elsewhere are rejected. `read_values` them with context (adjacent ones can share one call), \
confirm anything suspicious with `find_similar_segments`, then propose `up` / `strong_up` on confirmed new regions \
-- or add nothing. Then call `finish` again with a one-line summary."""


# ---- first user message ---------------------------------------------------------------------------------
_TOOL_ROLE = {"render": "zoomed plots", "read_values": "exact numbers", "find_similar_segments": "recurrence checks"}


def disabled_note(missing: list[str]) -> str:
    """Tells the model which inspection tools are switched off in this run (tool ablations)."""
    if not missing:
        return ""
    if "render" in missing:  # no visual channel at all: not even the overview
        return ("NOTE: in this run there are NO plots at all -- no overview and no `render`"
                + (", and no " + ", ".join(f"`{m}`" for m in missing if m != "render") if len(missing) > 1 else "")
                + ". The series is available only as numbers: where the instructions say to look at a plot, use "
                "`read_values` (with enough context on both sides) instead"
                + (" and `find_similar_segments` for recurrence" if "find_similar_segments" not in missing else "")
                + ".\n\n")
    return ("NOTE: in this run the tool(s) " + ", ".join(f"`{m}`" for m in missing) + " are NOT available ("
            + "; ".join(f"no {_TOOL_ROLE.get(m, m)}" for m in missing)
            + "). Where the instructions mention them, use the remaining tools and the overview instead.\n\n")


def overview_note(meta: dict, screener: bool = True) -> str:
    env = (", min/max envelope: single-point spikes survive as thin lines, shapes and small dips are lost"
           if meta.get("envelope_used") else "")
    shaded = " with the candidates shaded red" if screener else ""
    return f"Attached: an overview plot of the whole series{shaded} ({meta['points_per_pixel']} points per pixel{env})."


def initial_message(n: int, period: int, cands: list[tuple[int, int]], peak_ranks: list[int], overview_meta: dict,
                    budget: int, runner_ups: list[tuple[int, int]] | None = None,
                    runner_up_pct: list[float] | None = None, missing_tools: list[str] | None = None,
                    screener: bool = True) -> str:
    if screener:
        rows = "\n".join(f"  C{i + 1}: [{s}, {e})  length {e - s}  screener rank {r}"
                         for i, ((s, e), r) in enumerate(zip(cands, peak_ranks)))
        head = (f"Series length: {n} points. Estimated dominant period: {period} points.\n"
                f"Candidates (half-open index ranges, rank 1 = highest screener score):\n{rows}\n")
    else:
        head = f"Series length: {n} points. Estimated dominant period: {period} points.\nCandidates: none.\n"
    visual = "render" not in (missing_tools or [])
    note = "\n" + disabled_note(missing_tools or [])
    if runner_ups is not None:
        pct = runner_up_pct or [None] * len(runner_ups)
        ru = "\n".join(f"  R{i + 1}: [{s}, {e})" + (f"  screener score at the {p * 100:.1f}th percentile" if p else "")
                       for i, ((s, e), p) in enumerate(zip(runner_ups, pct))) or "  (none)"
        note += (SCAN_NOTE if visual else SCAN_NOTE_NOVIS) + \
            f"\nRunner-up regions (screener score highest outside the candidates):\n{ru}\n\n"
    tail = overview_note(overview_meta, screener) + "\n" if visual else "No plot is attached (no visual channel in this run).\n"
    tail += f"Tool budget: {budget} calls (proposals and finish do not count). Begin."
    return head + note + tail


# ---- threshold phase: interval output -------------------------------------------------------------------
THRESHOLD_SYSTEM = """You are finishing an anomaly-detection job on ONE time series. An investigator (you, earlier) has \
already examined the screener's candidates and adjusted the anomaly score: confirmed anomalies were raised, false \
alarms lowered or removed. Now the final output must be a set of INTERVALS: every maximal run of points whose \
score is >= a threshold you choose becomes one detected interval.

How the result is judged: each detected interval that overlaps a true anomaly counts as a hit; each detected interval \
that overlaps none counts as a false alarm; each true anomaly not touched by any interval is a miss. Only "touched or \
not" matters -- not the length, not the score height. So: too low a threshold produces many small false-alarm \
intervals (each one costs as much as a miss); too high a threshold drops real anomalies whose score is modest.

You get: the final score plot (candidates shaded red, a few quantile thresholds as dashed lines), a table of what \
each quantile threshold would produce (number of intervals, points above, longest run), the peak/min score of every \
decision region and candidate, and the investigator's summary. Pick the threshold and call `set_threshold` once."""

THRESHOLD_SYSTEM_NOVIS = THRESHOLD_SYSTEM.replace(
    "You get: the final score plot (candidates shaded red, a few quantile thresholds as dashed lines), a table",
    "You get (no plot in this run): a table")


def threshold_message(opts: dict, decisions: list[dict], summary: str, visual: bool = True) -> str:
    dec = "\n".join(f"  [{p['start']}, {p['end']})  {p['level']}  peak {r['peak_score']}  min {r['min_score']}  -- "
                    f"{p['reason'][:120]}" for p, r in zip(decisions, opts["decision_regions"]))
    qt = "\n".join(f"  q{r['quantile']}: threshold {r['threshold']}  ->  {r['n_intervals']} intervals, "
                   f"{r['points_above']} points, longest {r['longest']}" for r in opts["quantile_table"])
    cs = "\n".join(f"  C{c['candidate']} {c['region']}  peak {c['peak_score']}" for c in opts["candidates"])
    return (f"Final score: max {opts['score_max']}, median {opts['score_median']}; runs closer than {opts['merge_gap']} "
            f"points are merged.\n\nQuantile thresholds:\n{qt}\n\nDecision regions (level, peak/min of the final score, "
            f"reason):\n{dec or '  (none)'}\n\nCandidates:\n{cs}\n\nInvestigator summary: {summary or '(none)'}\n\n"
            + ("Attached: the final score plot. " if visual else "No plot is attached. ")
            + "Call `set_threshold` with your threshold.")
