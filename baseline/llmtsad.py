"""LLM-TSAD (Park et al., "Delving into LLMs for Effective Time-Series Anomaly Detection", NeurIPS 2025).

Upstream AnoAgent (src/neurips_our, TSB-AD script settings): ACF period -> additive de-seasonalisation -> min-max
scaling to [0, 10] -> 2000-point windows, each given as "(index, value)" text plus a 20x3 inch line plot ->
"Assume up to max(3, 5% of len) anomalies" -> JSON ranges -> 0/1 per window; overlapping windows vote.
Only the request function is replaced by our client (upstream reads credentials.yml at import time and
whitelists model names); the windows are processed in parallel instead of file by file, with the same windowing
(stride 2000, last window right-aligned). Output pred/<stem>.npy = votes; a point is detected when votes > 0.

    python -m baseline.llmtsad [--model deepseek-flash] [--per-dataset 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import types

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from eval import runs  # noqa: E402
from utils import data  # noqa: E402

from .common import CallLog, LLMClient, add_args, evaluate_run, import_upstream, run_dir, run_tasks, save_pred  # noqa: E402

MAX_LEN = 2000
_client: LLMClient | None = None
_plot_lock = threading.Lock()


def _install_stubs() -> None:
    """Replace upstream's `openai_api` (reads credentials.yml) and `affiliation` (only its own evaluation) modules."""
    oa = types.ModuleType("openai_api")

    def send_openai_request(openai_request, model, api_key=None, base_url=None):
        r = _client.chat(openai_request["messages"], temperature=openai_request.get("temperature", 0.4),
                         stop=openai_request.get("stop"), max_tokens=8192)
        if r["error"]:
            raise RuntimeError(r["error"])
        return r["text"]

    oa.send_openai_request = send_openai_request
    sys.modules["openai_api"] = oa
    for name in ("affiliation", "affiliation.generics", "affiliation.metrics"):
        m = types.ModuleType(name)
        m.convert_vector_to_events = m.pr_from_events = lambda *a, **k: None
        sys.modules[name] = m


def make_agent(model: str):
    _install_stubs()
    (mod,) = import_upstream("LLM-TSAD", "src", "neurips_our.AnoAgent")

    seq2image = mod.seq2image

    def locked(*a, **k):  # upstream plots through the global pyplot state
        with _plot_lock:
            return seq2image(*a, **k)

    mod.seq2image = locked
    # "gpt-4o" only passes the constructor's whitelist; the model actually used is the client's
    agent = mod.AnoAgent(data_name="tsb-ad-u", llm_model="gpt-4o", max_ts_len=MAX_LEN, index_type="number",
                         min_acf_period=24, value_scale=10)
    agent.llm_model = model
    return agent


def windows(n: int, max_len: int = MAX_LEN) -> list[tuple[int, int]]:
    """AnoAgent.inference windowing: stride max_len, the last window right-aligned."""
    if n <= max_len:
        return [(0, n)]
    return [(st, st + max_len) if st + max_len <= n else (n - max_len, n) for st in range(0, n, max_len)]


def main() -> None:
    global _client
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, "baseline-llmtsad")
    ap.add_argument("--anomaly-ratio", type=float, default=0.05)
    args = ap.parse_args()
    out = run_dir(args.run)
    stems = data.select(args.datasets, args.per_dataset)
    log = CallLog(out / "calls.jsonl")
    if not args.eval_only:
        series = {s: data.load(s, args.data_root).values for s in stems}
        _client = LLMClient(args.model, args.base_url, args.api_key)
        agent = make_agent(args.model)
        tasks = [(s, i, st, ed) for s in stems for i, (st, ed) in enumerate(windows(len(series[s])))
                 if not log.done(s, i, args.retry_errors)]

        def one(task):
            stem, i, st, ed = task
            t0 = time.time()
            try:
                pred, _, response = agent.sample_inference(series[stem][st:ed], anomaly_ratio=args.anomaly_ratio,
                                                           use_deseasonal=True, use_image=True, return_all=True)
                err = ""
            except Exception as e:  # noqa: BLE001  (upstream returns zeros when parsing fails)
                pred, response, err = np.zeros(ed - st), "", repr(e)[:400]
            u = getattr(_client.last, "usage", {}) or {}
            log.append(dict(stem=stem, idx=i, start=st, end=ed, seconds=round(time.time() - t0, 1),
                            prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                            finish_reason=u.get("finish_reason"), error=err or u.get("error", ""), raw=str(response),
                            pred_intervals=runs(np.asarray(pred) > 0)))

        run_tasks(tasks, one, args.workers, "llmtsad")
        (out / "llm_stats.json").write_text(json.dumps(_client.stats(), indent=1))
        for stem in stems:  # stitch the windows: votes add up where windows overlap
            votes = np.zeros(len(series[stem]))
            for i, (st, _) in enumerate(windows(len(series[stem]))):
                r = log.rows.get((stem, i))
                if r and not r.get("error"):
                    for s0, e0 in r["pred_intervals"]:
                        votes[st + s0:st + e0 + 1] += 1
            save_pred(out, stem, votes)
    evaluate_run(out, stems, args.data_root, extra={s: log.usage(s) for s in stems})


if __name__ == "__main__":
    main()
