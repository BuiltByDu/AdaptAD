"""LLMAD (Liu et al., "Large Language Models can Deliver Accurate and Interpretable Time Series Anomaly Detection",
KDD 2025).

Upstream run.py / utils.py / Prompt_template.py: affine transform of the whole series (95th-percentile scaling,
x1000, integer) -> 400-point windows; per window, DTW retrieves the most similar normal sequence (length 800) and
the two most similar labelled anomaly segments -> AnoCoT prompt (template by dataset) -> JSON anomaly indices.
Transform, retrieval and templates are imported from upstream; settings follow its scripts (alpha 95 / beta 0,
temperature 0.7, max_tokens 2000; template 3 for real and 4 for synthetic Yahoo series, 2 otherwise).

Retrieval pools (upstream retrieves from the labelled first half of the test series itself, which TSB-AD does not
allow): anomaly examples come from the TSB-AD-U-Tuning files of the same dataset; normal references are 800-point
blocks of the file's own training prefix (`_tr_<k>` of the TSB-AD file name, halved as upstream does when too
short). The whole series is evaluated and no point is deleted (upstream drops zero values and scores only the tail).
For the 5 files whose values sit at the 0.1st percentile for >= 95 % of the points, upstream's divisor is zero; the
divisor falls back to max |shifted value|.

    python -m baseline.llmad [--model deepseek-flash] [--per-dataset 4]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from utils import data

from .common import CallLog, LLMClient, add_args, evaluate_run, import_upstream, run_dir, run_tasks, save_pred

TRANS_ALPHA, TRANS_BETA = 95, 0
WINDOW = 400
POS_NUM, NEG_NUM, NEG_LEN = 2, 1, 800


def _load_upstream():
    """Upstream `utils` (transform, retrieval) and `Prompt_template.PromptTemplate`."""
    up, tpl = import_upstream("LLMAD", ".", "utils", "Prompt_template")
    return up, tpl.PromptTemplate


def transform(up, values: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(values, nan=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = up.affine_transform(v, TRANS_ALPHA, TRANS_BETA)
    if not np.all(np.isfinite(t)):  # zero divisor: same formula with max |shifted| as the divisor
        sh = v - np.percentile(v, 0.1)
        t = sh / (np.max(np.abs(sh)) or 1.0)
        t[v == 0] = 0
    return (t * 1000).astype(int)


def prompt_mode(stem: str) -> int:
    if data.dataset_of(stem) == "YAHOO":
        return 4 if "_Synthetic_" in stem else 3
    return 2


def anomaly_pool(up, dataset: str, root) -> tuple[list, list]:
    arrays, texts = [], []
    for stem in data.tuning_stems(dataset):
        c = data.load(stem, root)
        a, s, _ = up.find_anomalies(pd.DataFrame({"value": transform(up, c.values), "label": c.labels}),
                                    pad_len=20, max_len=200)
        arrays += [np.squeeze(np.asarray(x)) for x in a]
        texts += s
    return arrays, texts


def normal_blocks(up, values_int: np.ndarray, k: int) -> list:
    train = pd.DataFrame({"value": values_int[:k], "label": 0})
    n = NEG_LEN
    t = up.find_zero_sequences(train, min_len=n, max_len=n, overlap=0)
    while len(t) == 0 and n > 1:
        n //= 2
        t = up.find_zero_sequences(train, min_len=n, max_len=n, overlap=0)
    return [np.squeeze(np.asarray(x)) for x in t]


def retrieve_file(task) -> dict:
    """DTW retrieval for every window of one file (fastdtw is pure Python: run in a process pool)."""
    stem, root = task
    up, _ = _load_upstream()
    pool, _ = anomaly_pool(up, data.dataset_of(stem), root)
    vi = transform(up, data.load(stem, root).values)
    blocks = normal_blocks(up, vi, data.train_end(stem))
    out = {}
    for i in range(0, len(vi), WINDOW):
        x = vi[i:i + WINDOW]
        _, sc, idx = up.find_most_similar_series_fast(x, blocks, top_k=min(NEG_NUM, len(blocks)))
        _, asc, aidx = up.find_most_similar_series_fast(x, pool, top_k=min(POS_NUM, len(pool)))
        out[str(i)] = dict(normal_idx=idx, normal_dtw=sc, anomaly_idx=aidx, anomaly_dtw=asc)
    return out


def retrieve_all(stems: list[str], out, root, workers: int) -> dict[str, dict]:
    """Retrieval results cached per file in <run>/retrieval/ (delete them after changing the pools)."""
    cache = out / "retrieval"
    cache.mkdir(exist_ok=True)
    res = {s: json.loads((cache / f"{s}.json").read_text()) for s in stems if (cache / f"{s}.json").exists()}
    todo = sorted((s for s in stems if s not in res), key=lambda s: -len(data.load(s, root).values))
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for s, r in zip(todo, ex.map(retrieve_file, [(s, root) for s in todo])):
                (cache / f"{s}.json").write_text(json.dumps(r))
                res[s] = r
                print(f"[llmad retrieval] {len(res)}/{len(stems)}", flush=True)
    return res


def parse(text: str) -> dict | None:
    """Upstream get_gpt_response: strip ``` and 'json', then json.loads."""
    try:
        return json.loads(text.replace("```", "").replace("json", ""))
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, "baseline-llmad")
    ap.add_argument("--dtw-workers", type=int, default=8, help="processes for the DTW retrieval")
    args = ap.parse_args()
    out = run_dir(args.run)
    stems = data.select(args.datasets, args.per_dataset)
    log = CallLog(out / "calls.jsonl")
    if not args.eval_only:
        up, PromptTemplate = _load_upstream()
        client = LLMClient(args.model, args.base_url, args.api_key)
        pools = {ds: anomaly_pool(up, ds, args.data_root) for ds in sorted({data.dataset_of(s) for s in stems})}
        files = {}
        for s in stems:
            vi = transform(up, data.load(s, args.data_root).values)
            files[s] = (vi, normal_blocks(up, vi, data.train_end(s)))
        retr = retrieve_all(stems, out, args.data_root, args.dtw_workers)
        tasks = [(s, i) for s in stems for i in range(0, len(files[s][0]), WINDOW) if not log.done(s, i, args.retry_errors)]

        def one(task):
            stem, i = task
            t0 = time.time()
            vi, blocks = files[stem]
            _, texts = pools[data.dataset_of(stem)]
            x = vi[i:i + WINDOW]
            rr = retr[stem][str(i)]
            sim = [blocks[j] for j in rr["normal_idx"]]
            normal = (",".join(sim[0].astype(int).astype(str)) if len(sim) == 1 else
                      "".join(f"series_{j + 1}:" + ",".join(s.astype(str)) + "\n" for j, s in enumerate(sim)))
            cur = "\n".join(f"{j + 1} {val}" for j, val in enumerate(x))
            prompt = PromptTemplate(prompt_mode=prompt_mode(stem)).get_template(
                normal_data=normal, data=cur, data_len=len(x), anomaly_datas=[texts[j] for j in rr["anomaly_idx"]])
            r = client.chat([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=2000)
            res = parse(r["text"]) if not r["error"] else None
            anomalies = []
            if isinstance(res, dict) and res.get("is_anomaly"):
                for a in res.get("anomalies") or []:  # 1-based window indices; 13.0 counts as 13 (as upstream)
                    try:
                        fa = float(a)
                    except (TypeError, ValueError):
                        continue
                    if fa.is_integer():
                        anomalies.append(int(fa))
            log.append(dict(stem=stem, idx=i, seconds=round(time.time() - t0, 1), prompt_tokens=r["prompt_tokens"],
                            completion_tokens=r["completion_tokens"], finish_reason=r["finish_reason"],
                            error=r["error"] or ("parse_fail" if res is None else ""), anomalies=anomalies,
                            raw=r["text"][:4000]))

        run_tasks(tasks, one, args.workers, "llmad")
        (out / "llm_stats.json").write_text(json.dumps(client.stats(), indent=1))
        for s in stems:
            n = len(files[s][0])
            pred = np.zeros(n)
            for i in range(0, n, WINDOW):
                r = log.rows.get((s, i))
                if r and not r.get("error"):
                    for a in r["anomalies"]:
                        if 1 <= a <= min(WINDOW, n - i):
                            pred[i + a - 1] = 1
            save_pred(out, s, pred)
    evaluate_run(out, stems, args.data_root, extra={s: log.usage(s) for s in stems})


if __name__ == "__main__":
    main()
