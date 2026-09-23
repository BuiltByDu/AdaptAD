"""Paper figures from output/results/tables/results.csv -> output/figures/.

    python -m src_figure.build [--png] [--column icassp_single --ranks below --no-title]
"""

from __future__ import annotations

import argparse

from .cd_panel import plot_cd_panel
from .config import CD_COLLAPSE, FIGURES_DIR, METHOD_ORDER, PRIMARY_METRIC
from .stats import load_results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="results.csv (default: output/results/tables/results.csv)")
    ap.add_argument("--metric", default=PRIMARY_METRIC)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--column", default="icassp_double", choices=["icassp_double", "icassp_single"])
    ap.add_argument("--ranks", default="inline", choices=["inline", "below", "none"],
                    help="average rank in the labels: after the name, on the next line, or not at all")
    ap.add_argument("--no-title", action="store_true")
    ap.add_argument("--no-collapse", action="store_true")
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--png", action="store_true", help="also write a PNG preview")
    a = ap.parse_args()

    path, res = plot_cd_panel(load_results(a.results), METHOD_ORDER, a.metric, alpha=a.alpha,
                              out_path=FIGURES_DIR / "cd_panel.pdf", column=a.column,
                              formats=("pdf", "png") if a.png else ("pdf",),
                              collapse=None if a.no_collapse else CD_COLLAPSE, ranks=a.ranks,
                              font_scale=a.font_scale, show_title=not a.no_title)
    print(f"CD diagram of {a.metric} over {res.n_datasets} series, {res.n_methods} methods: Friedman "
          f"chi2 = {res.friedman_chi2:.2f}, p = {res.friedman_p:.1e}, Nemenyi alpha = {res.alpha}, CD = {res.cd:.2f}")
    for m, r in zip(res.methods, res.avg_ranks):
        print(f"  {m:<12s} {r:.3f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
