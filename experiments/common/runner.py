"""Run AdaptAD with one configuration over the TSB-AD-U files and evaluate every file.

Outputs in output/results/<run>/:
  per_file.csv         one row per file: usage, decisions and metrics, columns `<output>:<metric>` for the screener
                       score `screen`, the final score `agent` and the threshold-phase intervals `agent_thr_pred`
  scores/<stem>.npy    final anomaly score
  cases/<stem>/        transcript.json (conversation + record) and img/ (every image the model saw)
A failed file leaves error_<stem>.txt with the traceback and an empty row, never a zero. --resume reuses finished
transcripts; screener scores and metrics are cached in output/cache/ and shared by all runs.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from utils import data
from eval import evaluate_pred, evaluate_score, f1_max, f1_of
from ours import AdaptADConfig, detect, screen
from ours.config import INSPECTION_TOOLS

from utils.env import load_env
from utils.llm import extra_body, make_client
from utils.paths import CACHE, RESULTS

CALL_COLS = [*INSPECTION_TOOLS, "propose_adjustment", "finish"]


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--run", help="run name (default: set by the experiment)")
    ap.add_argument("--model", help="model preset (utils/llm.py) or any model name served at --base-url "
                                    "(default: the experiment's model)")
    ap.add_argument("--base-url", help="OpenAI-compatible endpoint (default: the model's preset)")
    ap.add_argument("--api-key")
    ap.add_argument("--no-thinking", action="store_true", help="switch the reasoning mode off where supported")
    ap.add_argument("--data-root", type=Path, default=None, help="directory holding the TSB-AD-U csv files")
    ap.add_argument("--datasets", nargs="+", default=data.DATASETS)
    ap.add_argument("--per-dataset", type=int, default=None, help="first N files of each dataset (default: all)")
    ap.add_argument("--max-n", type=int, default=None, help="only files with at most this many points")
    ap.add_argument("--stems", nargs="*", help="explicit file stems (overrides the three options above)")
    ap.add_argument("--workers", type=int, default=6, help="files investigated concurrently")
    ap.add_argument("--device", default="cpu", help="device of the screener: cpu | cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=3600, help="timeout of one API call (s)")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse finished transcripts")


def process(stem: str, cfg: AdaptADConfig, client, run_dir: Path, args) -> dict:
    case = data.load(stem, args.data_root)
    scr = screen(case.values, cfg, cache_dir=CACHE, device=args.device, threads=args.threads)
    res = detect(case.values, client, cfg, run_dir / "cases" / stem, scr=scr, resume=args.resume)
    np.save(run_dir / "scores" / f"{stem}.npy", res.score)
    rec = res.record
    levels = [p["level"] for p in rec["proposals"]]
    row = {"stem": stem, "dataset": case.dataset, "n": len(case.values), "period": res.period, "model": cfg.model,
           "n_candidates": len(scr.candidates), "agent_status": rec["status"], "agent_s": rec["seconds"],
           "tool_calls": rec["tool_calls_budgeted"], "api_calls": rec["api_calls"],
           "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"],
           "reasoning_tokens": rec["reasoning_tokens"],
           **{f"calls:{t}": int(rec["tool_counts"].get(t, 0)) for t in CALL_COLS},
           "calls:rejected": int(sum(rec["tool_rejected"].values())),
           "n_proposals": len(levels), "n_up": sum(v.endswith("up") for v in levels),
           "n_down": sum(v.endswith("down") or v == "remove" for v in levels),
           "n_new_region": sum(p["is_new_region"] for p in rec["proposals"])}
    if res.intervals is not None:
        tu = rec["threshold_usage"]
        row.update({"threshold": rec["threshold"], "thr_n_intervals": len(res.intervals),
                    "thr_api_calls": tu["api_calls"], "thr_prompt_tokens": tu["prompt_tokens"],
                    "thr_completion_tokens": tu["completion_tokens"]})

    # evaluation: the only place the labels are used
    ecache = CACHE / "eval"
    for name, s in {"agent": res.score, **({"screen": scr.score} if cfg.screener else {})}.items():
        m = {**evaluate_score(case.labels, s, res.period, ecache), **f1_max(case.labels, s)}
        row.update({f"{name}:{k}": v for k, v in m.items()})
    if res.intervals is not None:
        pred = np.zeros(len(res.score), dtype=np.int8)
        for s, e in res.intervals:
            pred[s:e] = 1
        m = {**evaluate_pred(case.labels, pred, res.period, ecache),
             **f1_of(case.labels, [(s, e - 1) for s, e in res.intervals])}
        row.update({f"agent_thr_pred:{k}": v for k, v in m.items()})
    return row


def run(name: str, cfg: AdaptADConfig, args) -> Path:
    """Run one configuration over the selected files; returns the run directory."""
    load_env()
    cfg = replace(cfg, model=args.model or cfg.model)
    cfg = replace(cfg, extra_body=extra_body(cfg.model, not args.no_thinking), stream=not args.no_stream)
    run_dir = RESULTS / (args.run or name)
    (run_dir / "scores").mkdir(parents=True, exist_ok=True)
    stems = data.select(args.datasets, args.per_dataset, args.max_n, args.stems)
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "files": len(stems)}, indent=1))
    print(f"run={run_dir.name} model={cfg.model} screener={cfg.screener} tools={cfg.tools} files={len(stems)}",
          flush=True)
    client = make_client(cfg.model, args.base_url, args.api_key, args.timeout)

    if cfg.screener:  # screener scores first (CPU/GPU bound, cached), then the agents concurrently (I/O bound)
        for i, stem in enumerate(stems, 1):
            t = time.time()
            screen(data.load(stem, args.data_root).values, cfg, cache_dir=CACHE, device=args.device,
                   threads=args.threads)
            print(f"[screen {i}/{len(stems)}] {stem} {time.time() - t:.0f}s", flush=True)

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(process, s, cfg, client, run_dir, args): s for s in stems}
        for fut in as_completed(futs):
            stem = futs[fut]
            try:
                row = fut.result()
                (run_dir / f"error_{stem}.txt").unlink(missing_ok=True)
            except Exception as exc:  # a failure is a record, not a zero
                row = {"stem": stem, "error": repr(exc)}
                (run_dir / f"error_{stem}.txt").write_text(traceback.format_exc())
            rows.append(row)
            print(f"[done] {stem}: VUS-PR {row.get('agent:VUS-PR', float('nan')):.3f} "
                  f"({row.get('tool_calls', 0)} tools, {row.get('agent_status')})"
                  + (f" ERROR {row['error']}" if "error" in row else ""), flush=True)

    df = pd.DataFrame(rows).set_index("stem").loc[stems].reset_index()
    df.to_csv(run_dir / "per_file.csv", index=False)
    ok = df[df["error"].isna()] if "error" in df else df
    if not ok.empty:
        cols = [c for c in ("screen:VUS-PR", "agent:VUS-PR", "agent:ctx_F1max") if c in ok]
        print("\n" + ok.groupby("dataset")[cols].mean().reindex([d for d in data.DATASETS if d in set(ok.dataset)])
              .round(3).to_string())
    print(f"\nper-file results: {run_dir / 'per_file.csv'}")
    return run_dir
