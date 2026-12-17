"""Show how far the experiments have got, based on which output files exist.

    python scripts/progress.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("Part 1 - reproduce the report", [
        ("EDA figures", "figures/01_eda_correlation.png"),
        ("Ridge (L2) cross-validation", "results/01_ridge_cv.csv"),
        ("Lasso (L1) cross-validation", "results/01_lasso_cv.csv"),
        ("coefficient paths", "figures/01_coef_paths.png"),
        ("polynomial features", "results/01_poly_cv.csv"),
        ("kNN tuning", "results/01_knn_cv.csv"),
        ("k-Means clustering", "results/01_kmeans_enrichment.csv"),
        ("PCA sweep", "results/01_pca_sweep.csv"),
        ("final ranking + comparison with report", "results/01_extras.json"),
    ]),
    ("Part 2 - beyond the report", [
        ("model zoo, threshold tuning, bootstrap CIs", "results/02_model_zoo.csv"),
        ("paired bootstrap tests", "results/02_paired_bootstrap.json"),
        ("out-of-time validation", "results/02_temporal.csv"),
    ]),
    ("Part 3 - risk analytics", [
        ("dollar-cost analysis", "results/03_cost.csv"),
        ("alert budget", "results/03_alert_budget.csv"),
        ("risk tiers", "results/03_risk_tiers.csv"),
        ("permutation importance + summary", "results/03_summary.json"),
    ]),
]


def main() -> None:
    total = sum(len(s) for _, s in STEPS)
    done = 0
    nxt = None
    for part, steps in STEPS:
        print(part)
        for label, path in steps:
            ok = (ROOT / path).exists()
            done += ok
            if not ok and nxt is None:
                nxt = label
            print(f"  [{'x' if ok else ' '}] {label}")
    width = 30
    filled = round(width * done / total)
    print(f"\n[{'#' * filled}{'.' * (width - filled)}] {done}/{total} steps ({100 * done / total:.0f}%)")
    if nxt:
        print(f"running / next: {nxt}")


if __name__ == "__main__":
    main()
