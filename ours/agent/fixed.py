"""Fixed workflow (ablation)."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ..config import AdaptADConfig
from ..screen.vit4ts import PARAMS
from . import prompts
from .llm import Usage, chat
from .loop import _images_message
from .tools import Toolbox, strip_images, tool_schemas

STEPS = ("render", "find_similar_segments", "read_values")
WINDOW = PARAMS["window_size"]

_WORK = """You do NOT gather evidence yourself in this run. A fixed pipeline has already inspected every region \
(each candidate, then each runner-up region) with the same three steps and default settings, and hands you the \
results one region at a time. Each result has an evidence id (E1, E2, ...):
1. `render`: the region in context (default context on each side).
2. `find_similar_segments`: does the region's shape recur elsewhere? Its `verdict` says whether a comparable \
match (same shape AND amplitude, outside any candidate) exists: RECURS is strong evidence the pattern is \
normal for this series; NO recurrence means the pattern is unique -- the listed windows are then NOT \
evidence of anything, do not soften a decision because of them.
3. `read_values`: the exact numbers of the region.
A step that failed is shown with its error and has no evidence id.
Your only action is `propose_adjustment`: submit your decision for the region just shown, citing the evidence \
ids that support it. You cannot request other plots, ranges or tools."""

_RULES = """- A runner-up region is a hint, not a candidate, and most of them are normal: `keep` it unless the \
evidence shows an anomaly; if it does, propose `up` / `strong_up` on it (a new region is lifted to the score level \
of the top candidates, so only add what you are confident about).
- When all regions are done you will be asked to call `finish` with a short summary."""


def system_prompt() -> str:
    """The reactive system prompt with the tool-use instructions and the budget rules replaced."""
    s = prompts.system_prompt(screener=True, visual=True)
    end = "4. Submit `propose_adjustment` with the evidence ids that support it."
    s = s[:s.index("You work by calling tools.")] + _WORK + s[s.index(end) + len(end):]
    s = s[:s.index("- You have a limited tool budget")] + _RULES
    return s.replace("using tools to gather evidence", "using the evidence gathered for you")


def _initial_message(tb: Toolbox, peak_ranks: list[int], meta: dict, runner_ups: list[tuple[int, int]]) -> str:
    rows = "\n".join(f"  C{i + 1}: [{s}, {e})  length {e - s}  screener rank {r}"
                     for i, ((s, e), r) in enumerate(zip(tb.cands, peak_ranks))) or "  (none)"
    ru = "\n".join(f"  R{i + 1}: [{s}, {e})" + (f"  screener score at the {p * 100:.1f}th percentile" if p else "")
                   for i, ((s, e), p) in enumerate(zip(runner_ups, tb.runner_up_pct))) or "  (none)"
    return (f"Series length: {tb.n} points. Estimated dominant period: {tb.period} points.\n"
            f"Candidates (half-open index ranges, rank 1 = highest screener score):\n{rows}\n"
            f"\nRunner-up regions (screener score highest outside the candidates):\n{ru}\n"
            "\n" + prompts.overview_note(meta) + "\nThe evidence for each region follows, one region per message. "
            "Decide each region when it is shown."
            f" All evidence is taken at ONE fixed scale: a {WINDOW}-point window placed on each region (centred on "
            "its highest screener score). The plot shows exactly that window, and the similarity search and the "
            "values use the same window; a longer region is only partly covered."
            " The pipeline has a limited evidence budget, spent in a fixed order (every region is rendered first, "
            "then similarity search, then values, higher-ranked regions first): a lower-ranked region may come "
            "with fewer steps, and a region with no evidence is not shown (leave it as is).")


def run_fixed(client, tb: Toolbox, cfg: AdaptADConfig, *, peak_ranks: list[int],
              transcript_path: Path | None = None, retries_per_region: int = 2) -> dict[str, Any]:
    t0 = time.time()
    meta, ov_images = tb.overview()
    runner_ups = tb.runner_ups(cfg.scan_top, cfg.scan_percentile) if cfg.scan_budget > 0 else []
    cand_regions = [(f"C{i + 1}", "candidate", s, e) for i, (s, e) in enumerate(tb.cands)]
    ru_regions = [(f"R{i + 1}", "runner-up region", s, e) for i, (s, e) in enumerate(runner_ups)]

    counts, rejected = Counter(), Counter()
    gathered: dict[str, list[tuple[str, dict[str, Any], list | None]]] = {}
    windows: dict[str, tuple[int, int]] = {}
    n_used = 0

    def step_args(label: str, step: str, s: int, e: int) -> dict[str, int]:
        if label not in windows:
            w = min(WINDOW, tb.n)
            centre = s + int(tb.score[s:e].argmax())
            w0 = min(max(0, centre - w // 2), tb.n - w)
            windows[label] = (w0, w0 + w)
        w0, w1 = windows[label]
        if step != "render":
            return {"start": w0, "end": w1}
        a, b = max(s, w0), min(e, w1)
        return {"start": a, "end": b, "left": a - w0, "right": w1 - b}

    def gather(regions: list[tuple[str, str, int, int]], priority: list[float], limit: int) -> None:
        """Spend at most `limit` successful calls; a call that returns an error does not count."""
        nonlocal n_used
        order = [regions[i] for i in sorted(range(len(regions)), key=lambda i: priority[i])]
        used = 0
        for step in STEPS:
            for label, _kind, s, e in order:
                if used >= limit:
                    return
                result, imgs = tb.call(step, step_args(label, step, s, e))
                counts[step] += 1
                if "error" in result:
                    rejected[step] += 1
                else:
                    used += 1
                    n_used += 1
                gathered.setdefault(label, []).append((step, result, imgs))

    gather(cand_regions, [float(r) for r in peak_ranks], cfg.budget)
    gather(ru_regions, [-p for p in tb.runner_up_pct], cfg.scan_budget)
    regions = [r for r in cand_regions + ru_regions if r[0] in gathered]
    skipped = [r[0] for r in cand_regions + ru_regions if r[0] not in gathered]

    messages: list[Any] = [{"role": "system", "content": system_prompt()},
                           _images_message(_initial_message(tb, peak_ranks, meta, runner_ups), ov_images)]
    usage = Usage()
    nudges, n_truncated, status = 0, 0, "ok"
    undecided: list[str] = []

    def ask(tools: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, int]]:
        t_call = time.time()
        msg, u = chat(client, stream=cfg.stream, model=cfg.model, messages=messages, tools=tools,
                      max_tokens=cfg.max_tokens, extra_body=cfg.extra_body or {}, tool_choice="required")
        usage.add("fixed", u, time.time() - t_call, msg)
        messages.append(msg)
        return msg, u

    def run_calls(msg: dict[str, Any], allowed: str) -> int:
        """Execute the tool calls of one reply; returns the number of accepted proposals."""
        accepted = 0
        for tc in msg["tool_calls"]:
            name = tc["function"]["name"]
            counts[name] += 1
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise json.JSONDecodeError("arguments must be a JSON object", "", 0)
                if not (tc["function"]["arguments"] or "").strip():
                    tc["function"]["arguments"] = "{}"
            except json.JSONDecodeError:
                result = {"error": "arguments were not valid JSON"}
                tc["function"]["arguments"] = "{}"
            else:
                if name != allowed:
                    result = {"error": f"tool {name} is not available in this run; the evidence is fixed"}
                else:
                    result, _ = tb.call(name, args)
            if "error" in result:
                rejected[name] += 1
            elif name == "propose_adjustment":
                accepted += 1
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result, ensure_ascii=False)})
        return accepted

    for label, kind, s, e in regions:
        parts, images = [], []
        for step, result, imgs in gathered[label]:
            parts.append(f"{step} -> {json.dumps(result, ensure_ascii=False)}")
            images.extend(imgs or [])
        missing = [st for st in STEPS if st not in {g[0] for g in gathered[label]}]
        w0, w1 = windows[label]
        text = (f"Evidence for {label} ({kind}) [{s}, {e}) -- fixed {WINDOW}-point window [{w0}, {w1}):\n\n"
                + "\n\n".join(parts)
                + (f"\n\n(The evidence budget did not cover {', '.join(f'`{m}`' for m in missing)} for this region.)"
                   if missing else "")
                + f"\n\nSubmit `propose_adjustment` for {label} now.")
        messages.append(_images_message(text, images) if images else {"role": "user", "content": text})

        for _ in range(1 + retries_per_region):
            msg, u = ask(tool_schemas({"propose_adjustment"}))
            if not msg.get("tool_calls"):
                nudges += 1
                if u["completion_tokens"] >= cfg.max_tokens - 16 and not (msg.get("content") or "").strip():
                    messages.pop()  # a reply spent entirely on deliberation carries no information
                    n_truncated += 1
                messages.append({"role": "user", "content":
                                 f"Do not deliberate further. Call `propose_adjustment` for {label} [{s}, {e}) now "
                                 "(`keep` if unsure)."})
                continue
            if run_calls(msg, "propose_adjustment"):
                break
        else:
            undecided.append(label)  # no accepted decision: the score of the region is unchanged

    if regions:  # a summary for the threshold phase
        messages.append({"role": "user", "content": "All regions are done. Call `finish` with a short summary of your decisions."})
        msg, _ = ask(tool_schemas({"finish"}))
        if msg.get("tool_calls"):
            run_calls(msg, "finish")
    if not tb.done:  # no region, or the model did not call `finish`
        tb.finish("")
        if regions:
            status = "finished_by_harness"

    record = {"status": status, "model": cfg.model, "workflow": "fixed", "tools_enabled": sorted(STEPS),
              "screener": True, "scan": True, "scan_phase_reached": bool(runner_ups), "runner_ups": runner_ups,
              "runner_up_pct": tb.runner_up_pct, "regions": [r[0] for r in regions], "regions_skipped": skipped,
              "regions_undecided": undecided, "windows": windows, "seconds": round(time.time() - t0, 1),
              "tool_calls_budgeted": n_used, "tool_counts": dict(counts), "tool_rejected": dict(rejected),
              "n_truncated": n_truncated, "nudges": nudges, "n_evidence": len(tb.evidence), **usage.summary(),
              "calls": usage.calls, **tb.dump()}
    if transcript_path is not None:
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(json.dumps({"record": record, "messages": strip_images(messages)},
                                              ensure_ascii=False, indent=1))
    return record
