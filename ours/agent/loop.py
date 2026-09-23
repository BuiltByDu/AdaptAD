"""The agent loop: the model calls tools, the harness executes them, counts the budget and records usage.

Candidate phase  inspect the candidates and decide on each; `budget` inspection calls, after which the model is
                 forced to wrap up (tool_choice="required").
Scan phase       (with a screener) after the first `finish`: `scan_budget` extra calls restricted to the runner-up
                 regions -- peaks of the screener score outside the candidates above the `scan_percentile`.
                 Skipped when there is no such region.
Threshold phase  a separate short conversation in which the model sets a threshold on the final score, giving the
                 interval output.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AdaptADConfig
from . import prompts
from .llm import Usage, chat
from .tools import INSPECTION_TOOLS, THRESHOLD_TOOL, Toolbox, strip_images, tool_schemas

CONTROL = {"propose_adjustment", "finish"}


def _images_message(text: str, images: list[tuple[str, str]]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for caption, b64 in images:
        content.append({"type": "text", "text": f"[{caption}]"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return {"role": "user", "content": content}


def _region(args: dict[str, Any]) -> tuple[int, int] | None:
    try:
        return int(args["start"]), int(args["end"])
    except (KeyError, TypeError, ValueError):
        return None


def _scan_rejection(tb: Toolbox, args: dict[str, Any], runner_ups: list[tuple[int, int]]) -> str | None:
    r = _region(args)
    if r is not None and any(cs <= r[0] and r[1] <= ce for cs, ce in tb.cands):
        return "scan phase: this call is entirely inside a candidate; look at regions outside the candidates"
    if r is not None and not any(rs - tb.period < r[1] and r[0] < re + tb.period for rs, re in runner_ups):
        return "restricted scan phase: only the listed runner-up regions (within one period) may be inspected"
    return None


def _nudge(tb: Toolbox, truncated: bool) -> str:
    if truncated:  # a reasoning model spent max_tokens on deliberation and never called a tool
        return ("Your previous reply used up its token budget on deliberation and never called a tool. "
                "Do NOT deliberate further. " + (
                    "Call `propose_adjustment` now for each candidate using the evidence you already have "
                    "(`keep` if unsure), then call `finish`." if tb.screener else
                    "Call `propose_adjustment` now for the regions you already have evidence for, then `finish`."))
    return ("Please continue by calling a tool. When every candidate has a decision, call `finish`." if tb.screener
            else "Please continue by calling a tool. Propose the regions you found, then call `finish`.")


def _budget_exhausted(tb: Toolbox, phase: int) -> str:
    if not tb.screener:
        return "Tool budget is exhausted. Propose the anomalous regions you confirmed (if any), then call `finish`."
    if phase == 1:
        return ("Tool budget is exhausted. Submit a decision for every remaining candidate now "
                "(`keep` is fine), then call `finish`.")
    return "Scan budget is exhausted. Propose on any confirmed new region now, then call `finish`."


def run_agent(client, tb: Toolbox, cfg: AdaptADConfig, *, peak_ranks: list[int],
              transcript_path: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    enabled = set(cfg.tools) & set(INSPECTION_TOOLS)
    missing = [t for t in INSPECTION_TOOLS if t not in enabled]
    meta, ov_images = tb.overview()
    runner_ups = tb.runner_ups(cfg.scan_top, cfg.scan_percentile) if tb.screener and cfg.scan_budget > 0 else []
    scan = bool(runner_ups)
    text = prompts.initial_message(tb.n, tb.period, tb.cands, peak_ranks, meta, cfg.budget,
                                   runner_ups=runner_ups if scan else None,
                                   runner_up_pct=tb.runner_up_pct if scan else None,
                                   missing_tools=missing, screener=tb.screener)
    messages: list[Any] = [{"role": "system", "content": prompts.system_prompt(tb.screener, cfg.visual)},
                           _images_message(text, ov_images) if cfg.visual else {"role": "user", "content": text}]
    usage, counts, rejected = Usage(), Counter(), Counter()
    full_tools = tool_schemas(enabled | CONTROL)
    tools_now = full_tools
    phase, limit, n_used = 1, cfg.budget, 0
    nudges, n_truncated, wrap_up, force_tool, status = 0, 0, False, False, "ok"

    for _ in range(cfg.budget + (cfg.scan_budget if scan else 0) + 8):  # >= one tool call per round, plus slack
        if tb.done:
            if not (scan and phase == 1):
                break
            phase, limit, wrap_up, tb.done, tools_now = 2, n_used + cfg.scan_budget, False, False, full_tools
            tmpl = prompts.SCAN_PHASE if cfg.visual else prompts.SCAN_PHASE_NOVIS
            messages.append({"role": "user", "content": tmpl.format(k=cfg.scan_budget, r=len(runner_ups))})
            continue
        t_call = time.time()
        msg, u = chat(client, stream=cfg.stream, model=cfg.model, messages=messages, tools=tools_now,
                      max_tokens=cfg.max_tokens, extra_body=cfg.extra_body or {},
                      **({"tool_choice": "required"} if wrap_up or force_tool else {}))
        usage.add(f"phase{phase}", u, time.time() - t_call, msg)
        messages.append(msg)

        if not msg.get("tool_calls"):
            if nudges >= 3:
                status = "stopped_without_finish"
                break
            nudges += 1
            truncated = u["completion_tokens"] >= cfg.max_tokens - 16 and not (msg.get("content") or "").strip()
            if truncated:  # the truncated message carries no information and would only repeat the loop
                messages.pop()
                n_truncated += 1
            messages.append({"role": "user", "content": _nudge(tb, truncated)})
            force_tool = True
            continue
        force_tool = False

        pending_images = []  # tool replies must directly follow the tool calls; images go after them
        for tc in msg["tool_calls"]:
            name = tc["function"]["name"]
            counts[name] += 1
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise json.JSONDecodeError("arguments must be a JSON object", "", 0)
                if not (tc["function"]["arguments"] or "").strip():
                    tc["function"]["arguments"] = "{}"  # an empty string sent back is rejected by some backends
            except json.JSONDecodeError:
                args, result, imgs = {}, {"error": "arguments were not valid JSON"}, None
                tc["function"]["arguments"] = "{}"
            else:
                reject = None
                if name in INSPECTION_TOOLS and name not in enabled:
                    reject = f"tool {name} is not available in this run"
                elif name in INSPECTION_TOOLS and n_used >= limit:
                    reject = "tool budget exhausted; submit proposals and finish"
                elif phase == 2 and name in INSPECTION_TOOLS:
                    reject = _scan_rejection(tb, args, runner_ups)
                if reject:
                    result, imgs = {"error": reject}, None
                else:
                    result, imgs = tb.call(name, args)
                    if name in INSPECTION_TOOLS and "error" not in result:
                        n_used += 1
            if "error" in result:
                rejected[name] += 1
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result, ensure_ascii=False)})
            if imgs:
                pending_images.append(_images_message(f"[image(s) for {result.get('evidence_id')}: {name} "
                                                      f"{result.get('shown')}]", imgs))
        messages.extend(pending_images)

        if n_used >= limit and not wrap_up:
            wrap_up, tools_now = True, tool_schemas(CONTROL)
            messages.append({"role": "user", "content": _budget_exhausted(tb, phase)})
    else:
        status = "round_limit"
    if not tb.done and status == "ok":
        status = "round_limit"

    record = {"status": status, "model": cfg.model, "tools_enabled": sorted(enabled), "screener": tb.screener,
              "scan": scan, "scan_phase_reached": phase == 2, "runner_ups": runner_ups,
              "runner_up_pct": tb.runner_up_pct, "seconds": round(time.time() - t0, 1), "tool_calls_budgeted": n_used,
              "tool_counts": dict(counts), "tool_rejected": dict(rejected), "n_truncated": n_truncated,
              "nudges": nudges, "n_evidence": len(tb.evidence), **usage.summary(), "calls": usage.calls, **tb.dump()}
    if transcript_path is not None:
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(json.dumps({"record": record, "messages": strip_images(messages)},
                                              ensure_ascii=False, indent=1))
    return record


def choose_threshold(client, tb: Toolbox, cfg: AdaptADConfig, final: np.ndarray, proposals: list[dict[str, Any]],
                     summary: str) -> dict[str, Any]:
    """Threshold phase: a fresh conversation in which the model sets a threshold on the final score."""
    final = np.asarray(final, dtype=float)
    opts = tb.threshold_options(final, proposals)
    if cfg.visual:
        images = tb.score_plot(final, [(r["quantile"], r["threshold"]) for r in opts["quantile_table"]])
        messages: list[Any] = [{"role": "system", "content": prompts.THRESHOLD_SYSTEM},
                               _images_message(prompts.threshold_message(opts, proposals, summary), images)]
    else:
        messages = [{"role": "system", "content": prompts.THRESHOLD_SYSTEM_NOVIS},
                    {"role": "user", "content": prompts.threshold_message(opts, proposals, summary, visual=False)}]
    usage, t0 = Usage(), time.time()
    thr, reason = None, ""
    for _ in range(3):
        t_call = time.time()
        msg, u = chat(client, stream=cfg.stream, model=cfg.model, messages=messages, tools=[THRESHOLD_TOOL],
                      tool_choice="required", max_tokens=cfg.max_tokens, extra_body=cfg.extra_body or {})
        usage.add("threshold", u, time.time() - t_call, msg)
        messages.append(msg)
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                thr, reason = float(args["threshold"]), str(args.get("reason", ""))[:500]
                content = {"accepted": True}
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                content = {"error": f"bad arguments: {exc!r}"}
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(content)})
        if thr is not None:
            break
        messages.append({"role": "user", "content": "Call `set_threshold` with a numeric threshold."})
    if thr is None:
        thr, reason = float(np.quantile(final, 0.99)), "fallback: model gave no threshold (q0.99)"
    return {"threshold": thr, "threshold_reason": reason,
            "threshold_intervals": tb.intervals_at(final, thr, opts["merge_gap"]), "threshold_options": opts,
            "threshold_usage": {**usage.summary(), "seconds": round(time.time() - t0, 1)},
            "threshold_messages": strip_images(messages)}
