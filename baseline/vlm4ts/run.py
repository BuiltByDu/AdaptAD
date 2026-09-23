"""VLM4TS (He et al., AAAI 2026): ViT4TS screening, then one VLM call that verifies the proposals.

Stage 1 is ViT4TS -- the same scores (and cache) as our screener. Its proposals are the upstream Gaussian-rule
intervals at alpha in {0.1, 0.01, 0.001} (the grid of upstream run_experiment); for each alpha, upstream
`verify_intervals` sends one plot of the whole series with the proposals and returns JSON intervals. When the
reply cannot be used, upstream falls back to the ViT4TS proposals ("FALLBACK"); files without proposals are
"skipped" and keep the (empty) ViT4TS output. The prompt and parsing are upstream's; only the transport changes: the
OpenAI Responses API (upstream) or, for endpoints without it, chat completions with the same content.

Outputs pred/<stem>.npy = the intervals at alpha = 0.01 as a 0/1 mask (VUS and the F1 family); `iv:ctx_F1max` is the
best contextual F1 over the three alphas (F1-max of the VLM4TS protocol).

    python -m baseline.vlm4ts.run [--model deepseek-flash] [--per-dataset 4]
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")  # upstream plots through the pyplot state machine
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval import ALPHAS  # noqa: E402
from ours.screen import vit4ts_score  # noqa: E402
from ours.screen._upstream.data_utils import intervals_from_indices  # noqa: E402
from ours.screen._upstream.model_utils import compute_detection_intervals  # noqa: E402
from utils import data  # noqa: E402
from utils.llm import make_client  # noqa: E402
from utils.paths import CACHE  # noqa: E402

from ..common import add_args, evaluate_run, run_dir  # noqa: E402
from ._upstream.vlm4ts import VLM4TS  # noqa: E402

_plot_lock = threading.Lock()


class Recorder:
    """Stands in for `client.responses`: records the raw reply, usage and error of the latest call per thread."""

    def __init__(self, client, max_output_tokens: int, api: str):
        self._client, self._max_out, self._api = client, max_output_tokens, api
        self.local = threading.local()

    def _chat(self, **kw):
        """The Responses API payload sent through chat completions (prompt, image and parsing unchanged)."""
        msgs = [{"role": m["role"], "content": [
            {"type": "text", "text": p["text"]} if p["type"] == "input_text" else
            {"type": "image_url", "image_url": {"url": p["image_url"]}} for p in m["content"]]} for m in kw["input"]]
        resp = self._client.chat.completions.create(model=kw["model"], messages=msgs,
                                                    max_tokens=kw.get("max_output_tokens") or 16384)
        usage = SimpleNamespace(input_tokens=resp.usage.prompt_tokens, output_tokens=resp.usage.completion_tokens)
        return SimpleNamespace(output_text=resp.choices[0].message.content or "", usage=usage)

    def create(self, **kw):
        rec, t0 = self.local, time.time()
        kw["max_output_tokens"] = self._max_out  # upstream sets no limit; long reasoning replies get truncated
        try:
            resp = self._chat(**kw) if self._api == "chat" else self._client.responses.create(**kw)
            rec.raw, rec.usage, rec.error = resp.output_text, resp.usage, ""
            return resp
        except Exception as e:  # upstream swallows it and falls back to ViT4TS: keep the reason
            rec.error = repr(e)[:300]
            raise
        finally:
            rec.seconds = time.time() - t0


class Stage2(VLM4TS):
    """VLM4TS without its own CLIP model (stage-1 scores come from the shared screener cache)."""

    def __init__(self, model: str, client, max_output_tokens: int, api: str):
        self.vlm_model, self.verbose = model, False
        self.responses = Recorder(client, max_output_tokens, api)
        self.client = SimpleNamespace(responses=self.responses)

    def _generate_full_plot(self, values):
        with _plot_lock:
            img = super()._generate_full_plot(values)
        self.responses.local.img = img
        return img


def run_task(det: Stage2, stem: str, alpha: float, root, img_dir, device: str) -> dict:
    case = data.load(stem, root)
    score = vit4ts_score(case.values, cache_dir=CACHE, device=device)
    ts = np.arange(len(case.values), dtype=float)
    idx, _, _ = compute_detection_intervals(score, alpha=alpha)
    vit = intervals_from_indices(interval_indices=idx, timestamps=ts, scores=score)
    rec = det.responses.local
    rec.__dict__.clear()
    vlm = det.verify_intervals(pd.DataFrame({"timestamp": ts, "value": case.values}), vit)  # values only
    status = "skipped" if len(vit) == 0 else ("FALLBACK" if vlm is vit else "ok")
    img = getattr(rec, "img", None)
    if img and not (img_dir / f"{stem}.png").exists():
        (img_dir / f"{stem}.png").write_bytes(base64.b64decode(img))
    usage = getattr(rec, "usage", None)

    def as_list(iv):
        return [[int(s), int(e), float(v)] for s, e, v in iv[["start", "end", "severity"]].values]

    return {"stem": stem, "alpha": alpha, "status": status, "seconds": round(getattr(rec, "seconds", 0.0), 1),
            "input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None),
            "error": getattr(rec, "error", ""), "raw": getattr(rec, "raw", ""), "vit": as_list(vit),
            "vlm": as_list(vlm) if status == "ok" else None}


def load_calls(path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows[(r["stem"], r["alpha"])] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, "baseline-vlm4ts")
    ap.add_argument("--api", choices=["auto", "responses", "chat"], default="auto",
                    help="auto: the Responses API for OpenAI models, chat completions otherwise")
    ap.add_argument("--max-output-tokens", type=int, default=32768)
    ap.add_argument("--device", default="cpu", help="device of the ViT4TS stage")
    ap.add_argument("--retry-api-errors", action="store_true",
                    help="redo fallbacks caused by an API error (fallbacks after an unusable reply are part of the method)")
    args = ap.parse_args()
    out = run_dir(args.run)
    stems = data.select(args.datasets, args.per_dataset)
    calls = out / "calls.jsonl"
    if not args.eval_only:
        img_dir = out / "img"
        img_dir.mkdir(exist_ok=True)
        done = {k for k, r in load_calls(calls).items()
                if r["status"] in ("ok", "skipped") or (r["status"] == "FALLBACK" and not (args.retry_api_errors and r.get("error")))}
        tasks = [(s, al) for s in stems for al in ALPHAS if (s, al) not in done]
        api = args.api if args.api != "auto" else ("responses" if args.model.startswith("gpt") else "chat")
        det = Stage2(args.model, make_client(args.model, args.base_url, args.api_key, 900, max_retries=2),
                     args.max_output_tokens, api)
        lock = threading.Lock()
        with ThreadPoolExecutor(args.workers) as pool, open(calls, "a") as fh:
            futs = {pool.submit(run_task, det, s, al, args.data_root, img_dir, args.device): (s, al) for s, al in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                s, al = futs[fut]
                try:
                    row = fut.result()
                except Exception:  # a failure is a record
                    row = {"stem": s, "alpha": al, "status": "error", "error": traceback.format_exc()}
                with lock:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                print(f"[{i}/{len(tasks)}] {s} alpha={al}: {row['status']}", flush=True)

    # detections: the VLM's intervals, or ViT4TS's for FALLBACK / skipped (closed index ranges)
    by_alpha: dict[str, dict[float, list]] = {}
    for (stem, al), r in load_calls(calls).items():
        if stem in stems and r["status"] in ("ok", "FALLBACK", "skipped"):
            by_alpha.setdefault(stem, {})[al] = [tuple(iv[:2]) for iv in (r["vlm"] if r["status"] == "ok" else r["vit"])]
    for stem, ivs in by_alpha.items():
        if 0.01 in ivs:
            pred = np.zeros(len(data.load(stem, args.data_root).values), dtype=np.int8)
            for s, e in ivs[0.01]:
                pred[int(s):int(e) + 1] = 1
            np.save(out / "pred" / f"{stem}.npy", pred)
    evaluate_run(out, stems, args.data_root, f1_candidates={s: list(ivs.values()) for s, ivs in by_alpha.items()})


if __name__ == "__main__":
    main()
