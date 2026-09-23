"""AdaptAD: a frozen VLM investigates a univariate series through tool calls (render, read, retrieve), starting
from the candidate regions of an optional TSAD screener (ViT4TS), and refines the screener score with
evidence-linked decisions.

    from ours import AdaptADConfig, detect
    result = detect(values, openai_client, AdaptADConfig(model="deepseek-flash"), workdir)
    result.score       # (n,) final anomaly score

The series period and the Gaussian interval rule are shared with the evaluation code (eval.window,
eval.contextual); both are label-free.
"""

from .config import AdaptADConfig
from .pipeline import Result, Screen, detect, screen

__all__ = ["AdaptADConfig", "Result", "Screen", "detect", "screen"]
