"""The seven TSB-AD detectors of the paper, called through the vendored TSB-AD 1.2 `run_*` functions with the
hyper-parameters of TSB-AD's published univariate recipe.

Every number is decided in _vendor/; this module only hands the legacy code a (n, 1) float64 copy of the series
with its layout untouched (no dtype change, no re-ordering: tie-heavy files move on 1e-16 differences), caps the
thread pools and the torch device, and widens a float32 score to float64 (exact, tie-neutral).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from utils.paths import ROOT

TIMESFM_CKPT = Path(os.environ.get("TIMESFM_CHECKPOINT",
                                   ROOT / "checkpoints" / "timesfm-1.0-200m-pytorch" / "torch_model.ckpt"))
TIMESFM_CKPT_BYTES = 814_370_168
TIMESFM_CKPT_SHA256 = "e6f83ebb8f448b66ad49d61b2f73aea0f68ffb20a83f1695c30badb1a5792eeb"
_TIMESFM: dict[tuple[str, str], object] = {}


@contextlib.contextmanager
def _legacy(threads: int, device: str | None = None):
    import threadpoolctl

    from ._vendor.utils import torch_utility

    token = None
    if device is not None:  # torch detectors: pin the device instead of the legacy "least used GPU" probe
        token = torch_utility.set_device_override(device)
    try:
        with threadpoolctl.threadpool_limits(threads):
            yield
    finally:
        if device is not None:
            torch_utility.set_device_override(token)


def _score(s) -> np.ndarray:
    s = np.asarray(s)
    return s.astype(np.float64) if s.dtype == np.float32 else s


def _timesfm_model(device: str):
    """TimesFM 1.0-200m (torch backend, mean point forecast, horizon 1, context 512), loaded once per process."""
    if sys.version_info >= (3, 12):
        raise RuntimeError("timesfm 1.3.0 requires Python < 3.12")
    from importlib.metadata import version

    if version("timesfm") != "1.3.0":
        raise RuntimeError("the published recipe needs timesfm==1.3.0 (the forecast API and defaults changed later)")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import timesfm

    if timesfm.TimesFm.__name__ != "TimesFmTorch":
        raise RuntimeError("timesfm resolved to its JAX backend; uninstall jax")
    backend = "gpu" if device.startswith("cuda") else "cpu"
    key = (str(TIMESFM_CKPT), backend)
    if key not in _TIMESFM:
        if not TIMESFM_CKPT.is_file() or TIMESFM_CKPT.stat().st_size != TIMESFM_CKPT_BYTES:
            raise FileNotFoundError(f"TimesFM checkpoint missing or truncated: {TIMESFM_CKPT} "
                                    "(torch_model.ckpt of google/timesfm-1.0-200m-pytorch)")
        h = hashlib.sha256()
        with TIMESFM_CKPT.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != TIMESFM_CKPT_SHA256:
            raise ValueError(f"TimesFM checkpoint {TIMESFM_CKPT} has an unexpected sha256")
        _TIMESFM[key] = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(backend=backend, per_core_batch_size=32, horizon_len=1,
                                           point_forecast_mode="mean"),
            checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch",
                                                 path=str(TIMESFM_CKPT)))
    return _TIMESFM[key], backend


def score(method: str, x: np.ndarray, train: np.ndarray | None, *, device: str = "cpu", threads: int = 4) -> np.ndarray:
    """Point-wise score of `x` ((n, 1) float64); `train` is the training prefix of the semi-supervised detectors."""
    from ._vendor import model_wrapper as mw

    if method == "Sub-KNN":
        with _legacy(threads):
            return _score(mw.run_Sub_KNN(x, periodicity=2, n_neighbors=50, n_jobs=1))
    if method == "IForest":  # point-wise IForest (the published TSB-AD-U column)
        with _legacy(threads):
            return _score(mw.run_IForest_raw(x, n_estimators=200, n_jobs=1))
    if method == "Sub-PCA":
        with _legacy(threads):
            return _score(mw.run_Sub_PCA(x, periodicity=1, n_components=None))
    if method == "LSTMAD":
        with _legacy(threads, device):
            return _score(mw.run_LSTMAD(train, x, window_size=100, lr=0.0008))
    if method == "TimesNet":
        with _legacy(threads, device):
            return _score(mw.run_TimesNet(train, x, win_size=32, lr=0.0001))
    if method == "OmniAnomaly":
        with _legacy(threads, device):
            return _score(mw.run_OmniAnomaly(train, x, win_size=5, lr=0.002))
    if method == "TimesFM":
        model, backend = _timesfm_model(device)
        with _legacy(threads, device):
            return _score(mw.run_TimesFM(x, win_size=96, checkpoint_path=str(TIMESFM_CKPT), batch_size=32,
                                         backend=backend, model=model))
    raise ValueError(f"unknown method {method!r}; known: {METHODS}")


METHODS = ("Sub-KNN", "IForest", "Sub-PCA", "LSTMAD", "TimesNet", "OmniAnomaly", "TimesFM")
SEMI_SUPERVISED = {"LSTMAD", "TimesNet", "OmniAnomaly"}  # trained on the TSB-AD training prefix
