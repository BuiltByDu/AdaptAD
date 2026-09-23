"""Shared by the LLM / VLM baselines: upstream checkouts, the LLM client, a resumable call log, evaluation.

The method logic of every baseline is imported from its upstream repository; this package only feeds the data,
parallelises the calls and collects the outputs. Clone the upstream repositories at the pinned commits into
baseline/upstream/ (or set BASELINE_UPSTREAM):

    git clone https://github.com/junwoopark92/LLM-TSAD         && git -C LLM-TSAD checkout 5409ac7
    git clone https://github.com/LJunius/LLMAD                  && git -C LLMAD checkout 95cba6b
    git clone https://github.com/mllm-ts/VisualTimeAnomaly     && git -C VisualTimeAnomaly checkout 7158c4f

Labelled examples (LLMAD's retrieval pool) come only from the TSB-AD-U-Tuning files, which are disjoint from the
147 evaluation files; the labels of the evaluation files are read only for evaluation. The DeepSeek models run with
reasoning switched off, as the original papers used non-reasoning models.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from eval import eval_window, evaluate_mask, f1_of, runs
from utils import data
from utils.llm import extra_body, make_client
from utils.paths import CACHE, RESULTS, ROOT

UPSTREAM = Path(os.environ.get("BASELINE_UPSTREAM", ROOT / "baseline" / "upstream"))
REPOS = {"LLM-TSAD": ("https://github.com/junwoopark92/LLM-TSAD", "5409ac7"),
         "LLMAD": ("https://github.com/LJunius/LLMAD", "95cba6b"),
         "VisualTimeAnomaly": ("https://github.com/mllm-ts/VisualTimeAnomaly", "7158c4f")}
DEFAULT_MODEL = "deepseek-flash"


def upstream(name: str) -> Path:
    path = UPSTREAM / name
    if not path.is_dir():
        url, commit = REPOS[name]
        raise SystemExit(f"{path} not found: git clone {url} {path} && git -C {path} checkout {commit}")
    return path


def import_upstream(name: str, subdir: str, *modules: str) -> list:
    """Import flat modules of an upstream checkout. Upstream repositories ship a top-level `utils.py`, which clashes
    with our `utils` package: ours is set aside while upstream is imported and restored afterwards (upstream modules
    keep the references they imported)."""
    src = str(upstream(name) / subdir)
    ours = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "utils" or k.startswith("utils.")}
    sys.path.insert(0, src)
    try:
        return [importlib.import_module(m) for m in modules]
    finally:
        sys.path.remove(src)
        for k in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
            sys.modules[f"{name}.{k}"] = sys.modules.pop(k)
        sys.modules.update(ours)


# ---- LLM --------------------------------------------------------------------------------------------------
class LLMClient:
    """Chat completions with retries and token accounting (thread-safe)."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, timeout: float = 600,
                 retries: int = 3):
        self.client = make_client(model, base_url, api_key, timeout)
        self.model, self.retries = model, retries
        self.extra = extra_body(model, thinking=False)
        self.lock = threading.Lock()
        self.n_calls = self.prompt_tokens = self.completion_tokens = 0
        self.last = threading.local()  # usage of the latest call of this thread

    def chat(self, messages: list[dict], **kw) -> dict:
        """-> dict(text, prompt_tokens, completion_tokens, seconds, error, finish_reason); never raises."""
        t0, err = time.time(), ""
        for attempt in range(1, self.retries + 1):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                        extra_body=self.extra or None, **kw)
                u = r.usage
                pt, ct = (int(u.prompt_tokens or 0), int(u.completion_tokens or 0)) if u else (0, 0)
                with self.lock:
                    self.n_calls += 1
                    self.prompt_tokens += pt
                    self.completion_tokens += ct
                out = dict(text=r.choices[0].message.content or "", prompt_tokens=pt, completion_tokens=ct,
                           seconds=time.time() - t0, error="", finish_reason=r.choices[0].finish_reason)
                self.last.usage = out
                return out
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:400]
                time.sleep(min(60, 2 ** attempt))
        out = dict(text="", prompt_tokens=0, completion_tokens=0, seconds=time.time() - t0, error=err,
                   finish_reason="")
        self.last.usage = out
        return out

    def stats(self) -> dict:
        return dict(model=self.model, n_calls=self.n_calls, prompt_tokens=self.prompt_tokens,
                    completion_tokens=self.completion_tokens)


class CallLog:
    """calls.jsonl, one line per call keyed by (stem, idx); a rerun skips the calls already done."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        self.rows: dict[tuple[str, int], dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[(r["stem"], int(r["idx"]))] = r

    def done(self, stem: str, idx: int, retry_errors: bool) -> bool:
        r = self.rows.get((stem, idx))
        return r is not None and not (retry_errors and r.get("error"))

    def append(self, row: dict) -> None:
        with self.lock:
            self.rows[(row["stem"], int(row["idx"]))] = row
            with open(self.path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def usage(self, stem: str) -> dict:
        rs = [r for (s, _), r in self.rows.items() if s == stem]
        return dict(n_calls=len(rs), n_errors=sum(1 for r in rs if r.get("error")),
                    prompt_tokens=sum(r.get("prompt_tokens") or 0 for r in rs),
                    completion_tokens=sum(r.get("completion_tokens") or 0 for r in rs))


def run_tasks(tasks: list, fn, workers: int, label: str = "") -> None:
    """Run fn(task) in a thread pool with a progress line every 20 tasks."""
    if not tasks:
        return
    t0, n = time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(fn, t) for t in tasks]):
            fut.result()
            n += 1
            if n % 20 == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"[{label}] {n}/{len(tasks)}  {el / 60:.1f} min  eta {el / n * (len(tasks) - n) / 60:.1f} min",
                      flush=True)


# ---- runs and evaluation ----------------------------------------------------------------------------------
def add_args(ap: argparse.ArgumentParser, run: str) -> None:
    ap.add_argument("--run", default=run, help=f"run name (default {run})")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model preset (utils/llm.py) or any name at --base-url")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key")
    ap.add_argument("--data-root", type=Path, default=None, help="directory holding the TSB-AD-U csv files")
    ap.add_argument("--datasets", nargs="+", default=data.DATASETS)
    ap.add_argument("--per-dataset", type=int, default=None, help="first N files of each dataset (default: all)")
    ap.add_argument("--workers", type=int, default=12, help="concurrent calls")
    ap.add_argument("--retry-errors", action="store_true", help="redo the calls that failed")
    ap.add_argument("--eval-only", action="store_true", help="only evaluate the saved predictions")


def run_dir(name: str) -> Path:
    d = RESULTS / name
    (d / "pred").mkdir(parents=True, exist_ok=True)
    return d


def save_pred(out: Path, stem: str, pred: np.ndarray) -> None:
    np.save(out / "pred" / f"{stem}.npy", np.asarray(pred))


def evaluate_run(out: Path, stems: list[str], root: Path | None = None, extra: dict[str, dict] | None = None,
                 f1_candidates: dict[str, list[list[tuple[int, int]]]] | None = None) -> pd.DataFrame:
    """Evaluate pred/<stem>.npy (a point is detected where the value is > 0) -> per_file.csv.

    Columns `iv:<metric>` (see eval.evaluate_mask) and `iv:ctx_F1max`, the contextual F1 of the detected
    intervals -- or, when `f1_candidates` lists several interval outputs of a file, the best of them.
    """
    rows = []
    for stem in stems:
        p = out / "pred" / f"{stem}.npy"
        if not p.exists():
            continue
        case = data.load(stem, root)
        mask = np.load(p) > 0
        assert len(mask) == len(case.labels), stem
        m = evaluate_mask(case.labels, mask, eval_window(case.values), CACHE / "eval")
        cands = (f1_candidates or {}).get(stem) or [runs(mask)]
        f1 = max(f1_of(case.labels, iv)["ctx_F1"] for iv in cands)
        rows.append({"stem": stem, "dataset": case.dataset, "n": len(mask), "n_pred_intervals": len(runs(mask)),
                     **{f"iv:{k}": v for k, v in m.items()}, "iv:ctx_F1max": f1, **(extra or {}).get(stem, {})})
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_file.csv", index=False)
    if not df.empty:
        print(df.groupby("dataset")[["iv:VUS-PR", "iv:ctx_F1max"]].mean()
              .reindex([d for d in data.DATASETS if d in set(df.dataset)]).round(3).to_string())
    print(f"per-file results: {out / 'per_file.csv'}")
    return df
