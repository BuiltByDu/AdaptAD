"""Configuration of AdaptAD."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

INSPECTION_TOOLS = ("render", "read_values", "find_similar_segments")
SEED = 2024

# open_clip ViT-B-16 weights behind the "openai" pretrained tag (the single file that
# timm/vit_base_patch16_clip_224.openai resolves to), used by the ViT4TS screener.
CLIP_CHECKPOINT = Path(os.environ.get(
    "CLIP_CHECKPOINT",
    Path(__file__).resolve().parents[1] / "checkpoints" / "clip-vit-b16-openai" / "open_clip_model.safetensors"))


@dataclass(frozen=True)
class AdaptADConfig:
    model: str  # model name sent to the OpenAI-compatible endpoint
    screener: bool = True  # False: no TSAD screener input (zero initial score, no candidates)
    tools: tuple[str, ...] = INSPECTION_TOOLS  # inspection tools available to the agent
    workflow: str = "reactive"  # "reactive" | "fixed" (ablation)
    budget: int = 12  # inspection calls of the candidate phase
    scan_budget: int = 2  # extra inspection calls of the scan phase (0 = no scan phase)
    scan_top: int = 3  # at most this many runner-up regions
    scan_percentile: float = 0.95  # runner-up regions: screener score above this percentile
    alpha: float = 0.01  # candidate rule: smoothed score above mean + z(1 - alpha) * std
    max_candidates: int = 8
    threshold_phase: bool = True  # the model also sets a threshold on the final score -> interval output
    # decoding: max_tokens and the reasoning switch are the only request fields set; temperature and top_p are
    # left at the provider defaults
    max_tokens: int = 8192
    extra_body: dict | None = None  # provider-specific request fields (e.g. the reasoning switch)
    stream: bool = True

    @property
    def visual(self) -> bool:
        return "render" in self.tools
