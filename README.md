<div align="center">

# AdaptAD: Towards Agentic Time Series Anomaly Detection with Reactive Diagnosis

[![ICASSP 2027](https://img.shields.io/badge/ICASSP-2027-1f6feb)](https://2027.ieeeicassp.org/)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Benchmark: TSB-AD-U](https://img.shields.io/badge/benchmark-TSB--AD--U-6f42c1)](https://github.com/TheDatumOrg/TSB-AD)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[AdaptAD](#adaptad) | [Evaluation](#evaluation) | [Quick start](#quick-start) | [References](#references) | [Citation](#citation)

</div>

Code for *Towards Agentic Time Series Anomaly Detection with Reactive Diagnosis* (ICASSP 2027 submission).

![AdaptAD overview](assets/framework.png)

## AdaptAD

AdaptAD refines the score of a time series anomaly detector with a frozen vision-language model (VLM), without
training. It has three modules:

- **Screener**: ViT4TS gives an initial anomaly score and candidate regions.
- **ReAct agent**: inspects the candidates with three tools: rendering, value reading and similar-segment retrieval.
- **Score refinement**: raises or lowers the score of each inspected region.

**Main results** (147 series of TSB-AD-U: VUS-PR per dataset and on average, plus contextual F1-max; see
[Evaluation](#evaluation)). Best in `code`, second best <ins>underlined</ins>.

| Type | Method | NAB | Yahoo | UCR | SMAP | MSL | Avg. | F1-max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Traditional | Sub-KNN | .292 | .310 | `.366` | .515 | .326 | .358 | .478 |
|  | IForest | .223 | .435 | .024 | .247 | .288 | .177 | .425 |
|  | Sub-PCA | <ins>.436</ins> | .137 | .124 | .518 | .507 | .239 | .463 |
|  | LSTMAD | .182 | .451 | .023 | .257 | .317 | .176 | .438 |
|  | TimesNet | .203 | .290 | .023 | .385 | .309 | .161 | .517 |
|  | OmniAnomaly | .190 | .192 | .025 | .147 | .249 | .110 | .320 |
| TSFM | TimesFM | .183 | `.813` | .065 | .297 | .321 | .275 | <ins>.673</ins> |
| LLM | LLM-TSAD | .181 | .642 | .035 | .153 | .146 | .201 | .376 |
|  | LLMAD | .177 | .569 | .034 | .136 | .112 | .181 | .428 |
| Visual & VLM | VisualTimeAnomaly | .154 | .457 | .015 | .089 | .128 | .141 | .260 |
|  | ViT4TS | .435 | .571 | .229 | <ins>.754</ins> | <ins>.509</ins> | <ins>.405</ins> | .651 |
|  | VLM4TS | .263 | .364 | .086 | .471 | .259 | .223 | .639 |
|  | *AdaptAD (ours)* | `.475` | <ins>.678</ins> | <ins>.275</ins> | `.829` | `.559` | `.466` | `.730` |

**Ablation.** Tokens are per series.

| Variant | VUS-PR | F1-max | Input tokens (k) | Output tokens (k) |
| --- | --- | --- | --- | --- |
| AdaptAD (full) | `.466` | `.730` | 118.7 | 22.0 |
| w/o renderer | .452 | .706 | 143.8 | 26.7 |
| w/o reader | .455 | .707 | 108.4 | 21.9 |
| w/o retrieval | <ins>.463</ins> | .715 | 73.4 | 23.5 |
| w/o traditional TSAD | .451 | <ins>.728</ins> | 298.2 | 20.4 |
| w/ fixed workflow | .442 | .693 | 66.2 | 11.0 |

**Different VLMs.** Tool calls and tokens are per series.

| VLM | VUS-PR | F1-max | Render | Read | Retrieve | Input tokens (k) | Output tokens (k) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | `.466` | `.730` | 5.0 | 3.7 | 2.7 | 118.7 | 22.0 |
| Qwen3.8-27B (INT4) | <ins>.442</ins> | <ins>.695</ins> | 4.1 | 2.7 | 2.5 | 108.6 | 18.8 |
| GPT-4o | .386 | .600 | 5.4 | 0.4 | 4.3 | 79.3 | 1.5 |

## Evaluation

**Dataset.** [TSB-AD-U](https://github.com/TheDatumOrg/TSB-AD), the univariate part of TSB-AD (NeurIPS 2024).

- The paper uses the 147 files of its evaluation split TSB-AD-U-Eva that come from five datasets:

  | Dataset | NAB       | Yahoo      | UCR        | SMAP       | MSL        |
  | ------- | --------- | ---------- | ---------- | ---------- | ---------- |
  | Files   | 23        | 30         | 70         | 17         | 7          |
  | Length  | 1.0k–18k | 1.4k–1.7k | 6.7k–900k | 4.7k–8.6k | 2.3k–6.1k |

  The file list is `data/tsb_ad_u_eva147.tsv`.
- Labels are read only for evaluation. The detector sees the values alone, never the file name.
- Semi-supervised baselines train on the training prefix that TSB-AD defines for each file.
- Labelled examples for baselines that need them come from the disjoint TSB-AD-U-Tuning split
  (`data/tsb_ad_u_tuning.csv`).

Download and unzip to `data/TSB-AD-U/`, or pass `--data-root DIR` / set `TSAD_DATA_ROOT`:

```bash
wget https://www.thedatum.org/datasets/TSB-AD-U.zip && unzip TSB-AD-U.zip -d data/
```

**Metrics.** `eval/` computes:

- **The nine TSB-AD metrics.**
  - The metrics: AUC-ROC, AUC-PR, VUS-ROC, VUS-PR, Standard-F1, PA-F1, Event-based-F1, R-based-F1 and Affiliation-F.
  - They are computed with the vendored TSB-AD 1.2 code; the few changes are listed in `eval/_vendor/NOTICE`.
  - **VUS-PR is the primary metric.** Its sliding window is TSB-AD's `find_length_rank`.
  - Methods that output intervals are scored with their 0/1 mask as the score.
- **Contextual F1-max, from VLM4TS.**
  - The score is thresholded at mean + z(1 - alpha) std of its smoothed version, for alpha in {0.1, 0.01, 0.001}.
  - Each resulting interval is matched against the labelled anomaly intervals, and the best F1 of the three is kept.
- **Aggregation.** VUS-PR is averaged over files, and F1-max over the five datasets.

The metrics of one series:

```python
from eval import eval_window, evaluate_score, f1_max
from utils import data

case = data.load("001_NAB_id_1_Facility_tr_1007_1st_2014")
score = ...                                    # (n,) anomaly score of any detector, higher = more anomalous
window = eval_window(case.values)
metrics = {**evaluate_score(case.labels, score, window), **f1_max(case.labels, score)}
```

Each run writes its per-file metrics to `output/results/<run>/per_file.csv`. The tables are built from these files
with `python -m experiments.main.tables`, and likewise for `ablation` and `models`.

## Repository layout

```
ours/          the method: screener, tools, prompts, agent loop, score fusion (pipeline.py is the entry point)
eval/          TSB-AD metrics (vendored TSB-AD 1.2 code), VLM4TS contextual F1, the VUS window / period estimate
experiments/   main/, ablation/, models/, stability/: one runner and one table builder per experiment
baseline/      TSB-AD detectors (published values + local rerun), LLM-TSAD, LLMAD, VisualTimeAnomaly, VLM4TS
src_figure/    critical-difference diagram
utils/         data loading, output paths, model endpoints, table writing
data/          file lists: the 147 evaluation files and the TSB-AD-U-Tuning files
scripts/       one script per experiment
```

## Quick start

**Install.** Python 3.11 or 3.12. A GPU is optional; the screener runs on CPU.

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in DEEPSEEK_API_KEY (and OPENAI_API_KEY for GPT-4o)
```

**Data.** Download TSB-AD-U as described in [Evaluation](#evaluation). The data are subject to the licences of the
original datasets.

**Screener weights.** Download the OpenAI CLIP ViT-B/16 weights in open_clip format:

```bash
huggingface-cli download timm/vit_base_patch16_clip_224.openai open_clip_model.safetensors \
    --local-dir checkpoints/clip-vit-b16-openai
```

To keep the weights elsewhere, set `CLIP_CHECKPOINT`.

**Run.**

```bash
scripts/main.sh         # AdaptAD on the 147 files, main tables and the CD diagram
scripts/ablation.sh     # ablation
scripts/models.sh       # other VLMs
scripts/stability.sh    # repeated runs: variance and decision consistency
scripts/baselines.sh    # baselines (clone the upstream repositories first, see baseline/common.py)
```

- **Outputs.** Results go to `output/results/<run>/` and tables to `output/results/tables/`.
- **Resuming.** `--resume` reuses finished investigations.
- **Other models.** `--model NAME --base-url URL --api-key KEY` runs any OpenAI-compatible model. The presets are in
  `utils/llm.py`.

## References

Main reference works (benchmark, baselines, agent design).

**Benchmark and evaluation**

- Q. Liu and J. Paparrizos, "The Elephant in the Room: Towards a Reliable Time-Series Anomaly Detection Benchmark,"
  in *Proc. NeurIPS*, 2024. [[code]](https://github.com/TheDatumOrg/TSB-AD)
- P. Boniol *et al.*, "VUS: Effective and Efficient Accuracy Measures for Time-Series Anomaly Detection,"
  *VLDB J.*, vol. 34, no. 3, 2025.

**LLM-based detection**

- J. W. Park *et al.*, "Delving into Large Language Models for Effective Time-Series Anomaly Detection," in
  *Proc. NeurIPS*, 2025. (LLM-TSAD) [[code]](https://github.com/junwoopark92/LLM-TSAD)
- J. Liu *et al.*, "Large Language Models Can Deliver Accurate and Interpretable Time Series Anomaly Detection," in
  *Proc. KDD*, 2025. (LLMAD) [[code]](https://github.com/LJunius/LLMAD)

**Vision and VLM-based detection**

- Z. He, S. Alnegheimish, and M. Reimherr, "Harnessing Vision-Language Models for Time Series Anomaly Detection,"
  in *Proc. AAAI*, 2026. (ViT4TS, VLM4TS) [[code]](https://github.com/ZLHe0/VLM4TS)
- X. Xu *et al.*, "Can Multimodal LLMs Perform Time Series Anomaly Detection?," in *Proc. WWW*, 2026.
  (VisualTimeAnomaly) [[code]](https://github.com/mllm-ts/VisualTimeAnomaly)

**Agent**

- S. Yao *et al.*, "ReAct: Synergizing Reasoning and Acting in Language Models," in *Proc. ICLR*, 2023.

## Citation

```bibtex
@misc{du2027adaptad,
  title  = {Towards Agentic Time Series Anomaly Detection with Reactive Diagnosis},
  author = {Du, Yimin and Zhou, Tongqing and Cai, Zhiping and Yuan, Yuan},
  year   = {2027},
  note   = {Submitted to IEEE ICASSP 2027}
}
```

## License

Released under the [MIT License](LICENSE). Vendored third-party code keeps its own licence and a NOTICE listing our
changes:

- TSB-AD (Apache-2.0): `eval/_vendor/`, `baseline/tsb_ad/_vendor/`, `baseline/published/`.
- VLM4TS (MIT): `ours/screen/_upstream/`, `baseline/vlm4ts/_upstream/`.
