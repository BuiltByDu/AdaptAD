"""Baselines.

  published/   per-file VUS-PR published by TSB-AD for its traditional and foundation-model detectors
  tsb_ad/      the same seven TSB-AD detectors rerun locally (the other metrics)   python -m baseline.tsb_ad.run
  llmtsad.py   LLM-TSAD        python -m baseline.llmtsad
  llmad.py     LLMAD           python -m baseline.llmad
  vta.py       VisualTimeAnomaly  python -m baseline.vta
  vlm4ts/      VLM4TS          python -m baseline.vlm4ts.run
  common.py    upstream checkouts (clone instructions), LLM client, call log, evaluation

The LLM / VLM runs write output/results/baseline-<name>/: pred/<stem>.npy (the detection mask) and per_file.csv
(columns `iv:<metric>`); the TSB-AD rerun writes output/results/baseline-tsb-ad/. experiments.main.tables picks
them up.
"""
