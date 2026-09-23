"""Rerun the TSB-AD detectors locally (the protocol of TSB-AD's Run_Detector_U.py) and evaluate them.

Per file and detector: seed everything with 2024, train the semi-supervised detectors (LSTMAD, TimesNet,
OmniAnomaly) on the training prefix given by the TSB-AD file name, score the whole series. The paper reports the
VUS-PR that TSB-AD published (baseline/published) and takes the other metrics and F1-max from this rerun; the
per-file `<method>:published` column shows how close the rerun comes (tie-heavy files can move on 1e-16 noise).

    python -m baseline.tsb_ad.run                                    # the seven detectors, all 147 files
    python -m baseline.tsb_ad.run --methods Sub-KNN IForest --workers 4

Outputs in output/results/baseline-tsb-ad/: per_file.csv (`<method>:<metric>`), scores/<stem>.<method>.npy (reused
on a rerun), error_<stem>_<method>.txt for failures (never a zero). TimesFM needs timesfm==1.3.0 (Python < 3.12)
and its checkpoint (see methods.py).
"""

from __future__ import annotations

import argparse
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from eval import eval_window, evaluate_score, f1_max
from utils import data
from utils.paths import CACHE, RESULTS

from ..published import CSV as PUBLISHED_CSV
from .methods import METHODS, SEMI_SUPERVISED, score

SEED = 2024


def seed_everything(seed: int = SEED) -> None:
    """The seeding block at the top of TSB-AD's Run_Detector_U.py."""
    import random

    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def process_file(stem: str, methods: list[str], run_dir: Path, root, device: str, threads: int) -> dict:
    case = data.load(stem, root)
    window = eval_window(case.values)
    x = np.array(case.values.reshape(-1, 1), dtype=np.float64, order="K")  # (n, 1) copy, as TSB-AD loads it
    row = {"stem": stem, "dataset": case.dataset, "n": len(x), "period": window}
    for m in methods:
        t0 = time.time()
        path = run_dir / "scores" / f"{stem}.{m}.npy"
        try:
            if path.exists():
                s = np.load(path)
            else:
                seed_everything()
                train = np.array(x[:data.train_end(stem)], order="K") if m in SEMI_SUPERVISED else None
                s = score(m, x, train, device=device, threads=threads)
                np.save(path, s)
            res = {**evaluate_score(case.labels, s, window, CACHE / "eval"), **f1_max(case.labels, s)}
            row.update({f"{m}:{k}": v for k, v in res.items()})
            row[f"{m}:seconds"] = round(time.time() - t0, 1)
            print(f"{stem} {m}: VUS-PR {res['VUS-PR']:.3f} ({row[f'{m}:seconds']}s)", flush=True)
        except Exception as exc:  # a failure is a record, not a zero
            (run_dir / f"error_{stem}_{m}.txt").write_text(traceback.format_exc())
            row[f"{m}:error"] = repr(exc)[:200]
            print(f"{stem} {m}: ERROR {exc!r}", flush=True)
    return row


def _init_worker(threads: int) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = str(threads)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="baseline-tsb-ad")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--data-root", type=Path, default=None, help="directory holding the TSB-AD-U csv files")
    ap.add_argument("--datasets", nargs="+", default=data.DATASETS)
    ap.add_argument("--per-dataset", type=int, default=None)
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--device", default="cpu", help="device of the torch detectors: cpu | cuda")
    ap.add_argument("--threads", type=int, default=4, help="threads per worker")
    ap.add_argument("--workers", type=int, default=1, help="files scored in parallel processes")
    args = ap.parse_args()
    run_dir = RESULTS / args.run
    (run_dir / "scores").mkdir(parents=True, exist_ok=True)
    stems = data.select(args.datasets, args.per_dataset, None, args.stems)
    job = (args.methods, run_dir, args.data_root, args.device, args.threads)
    if args.workers <= 1:
        rows = [process_file(s, *job) for s in stems]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(args.threads,)) as pool:
            rows = list(pool.map(process_file, stems, *[[a] * len(stems) for a in job]))

    df = pd.DataFrame(rows)
    pub = pd.read_csv(PUBLISHED_CSV)
    pub["stem"] = pub.file.str.replace(".csv", "", regex=False)
    pub = pub[["stem", *args.methods]].rename(columns={m: f"{m}:published" for m in args.methods})
    df = df.merge(pub, on="stem", how="left")
    df.to_csv(run_dir / "per_file.csv", index=False)
    for m in args.methods:
        if f"{m}:VUS-PR" in df:
            d = (df[f"{m}:VUS-PR"] - df[f"{m}:published"]).abs()
            print(f"{m}: VUS-PR {df[f'{m}:VUS-PR'].mean():.3f} (published {df[f'{m}:published'].mean():.3f}), "
                  f"per-file |rerun - published| mean {d.mean():.4f}, max {d.max():.4f}")
    print(f"per-file results: {run_dir / 'per_file.csv'}")


if __name__ == "__main__":
    main()
