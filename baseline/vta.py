"""VisualTimeAnomaly (Xu et al., "Can Multimodal LLMs Perform Time Series Anomaly Detection?", WWW 2026).

Upstream benchmark (src/prompt.py, utils.py, result_agg.py): zero-shot, one 10x1.5 inch line plot per series, the
prompt "Detect ranges of anomalies in this time series, in terms of the x-axis coordinate ...", temperature 0.4,
reply [[start, end], ...]; parsed by upstream `parse_output` and turned into a 0/1 vector by `interval_to_vector`.
Upstream series have 400 points: every TSB-AD series is cut into consecutive 400-point windows (the last one is the
remainder), one plot and one call each, x coordinates relative to the window. Replies that put an analysis before
the list defeat upstream's parser (first "[" to last "]"); the last complete [[...]] block, then [a, b] pairs, are
tried as fallbacks.

    python -m baseline.vta [--model deepseek-flash] [--per-dataset 4]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
import time
import types

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval import runs  # noqa: E402
from utils import data  # noqa: E402

from .common import CallLog, LLMClient, add_args, evaluate_run, import_upstream, run_dir, run_tasks, save_pred  # noqa: E402

WINDOW = 400
STOP = ["’’’’", " – –", "<|endoftext|>", "<|eot_id|>"]  # upstream create_openai_request
_plot_lock = threading.Lock()
_LAST_BLOCK = re.compile(r"\[\s*\[[\d\s,\[\]]*\]\s*\]")
_PAIR = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]")


def load_upstream():
    """(PROMPT, parse_output, interval_to_vector, plot_series); `affiliation` is only used by upstream's own
    evaluation and is stubbed out."""
    for name in ("affiliation", "affiliation.generics", "affiliation.metrics"):
        m = types.ModuleType(name)
        m.convert_vector_to_events = m.pr_from_events = lambda *a, **k: None
        sys.modules[name] = m
    prompt, result_agg, utils = import_upstream("VisualTimeAnomaly", "src", "prompt", "result_agg", "utils")
    return prompt.PROMPT, result_agg.parse_output, utils.interval_to_vector, utils.plot_series


def parse_response(parse_output, text: str) -> list:
    try:
        return parse_output(text, "shapelet")
    except Exception:  # noqa: BLE001
        pass
    blocks = _LAST_BLOCK.findall(text)
    if blocks:
        try:
            return parse_output(blocks[-1], "shapelet")
        except Exception:  # noqa: BLE001
            pass
    pairs = [[int(a), int(b)] for a, b in _PAIR.findall(text)]
    if pairs:
        return pairs
    raise ValueError("no interval list in response")


def render(plot_series, x: np.ndarray) -> str:
    """Upstream generator: plot_series(..., figsize=(10, 1.5), train_eval='eval') saved as PNG."""
    with _plot_lock:
        fig = plot_series(series=x, single_series_figsize=(10, 1.5), gt_anomaly=None, train_eval="eval")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, "baseline-vta")
    args = ap.parse_args()
    out = run_dir(args.run)
    stems = data.select(args.datasets, args.per_dataset)
    log = CallLog(out / "calls.jsonl")
    if not args.eval_only:
        series = {s: data.load(s, args.data_root).values for s in stems}
        PROMPT, parse_output, interval_to_vector, plot_series = load_upstream()
        client = LLMClient(args.model, args.base_url, args.api_key)
        tasks = [(s, i) for s in stems for i in range(0, len(series[s]), WINDOW) if not log.done(s, i, args.retry_errors)]

        def one(task):
            stem, i = task
            t0 = time.time()
            x = series[stem][i:i + WINDOW]
            messages = [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{render(plot_series, x)}"}}]}]
            r = client.chat(messages, temperature=0.4, stop=STOP, max_tokens=8192)
            iv, err = [], r["error"]
            if not err:
                try:
                    vec = interval_to_vector(parse_response(parse_output, r["text"]), start=0, end=len(x), pred=True)
                    iv = runs(vec > 0)
                except Exception as e:  # noqa: BLE001
                    err = "parse_fail: " + repr(e)[:200]
            log.append(dict(stem=stem, idx=i, seconds=round(time.time() - t0, 1), prompt_tokens=r["prompt_tokens"],
                            completion_tokens=r["completion_tokens"], finish_reason=r["finish_reason"], error=err,
                            pred_intervals=iv, raw=r["text"]))

        run_tasks(tasks, one, args.workers, "vta")
        (out / "llm_stats.json").write_text(json.dumps(client.stats(), indent=1))
        for s in stems:
            pred = np.zeros(len(series[s]))
            for i in range(0, len(series[s]), WINDOW):
                r = log.rows.get((s, i))
                if r and not r.get("error"):
                    for s0, e0 in r["pred_intervals"]:
                        pred[i + s0:i + e0 + 1] = 1
            save_pred(out, s, pred)
    evaluate_run(out, stems, args.data_root, extra={s: log.usage(s) for s in stems})


if __name__ == "__main__":
    main()
