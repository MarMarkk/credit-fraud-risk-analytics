"""Part 2 - going beyond the report.

The report evaluated every model at the default threshold 0.5 and listed three limitations:
fixed threshold, kNN trained on a 30% subsample, and a single random split. This script removes
all three and adds stronger models plus honest uncertainty:

A. Model zoo (9 models, incl. Random Forest, gradient boosting, SMOTE, two anomaly detectors).
   Each gets 5-fold out-of-fold (OOF) scores on the training set; the F1-optimal threshold is
   chosen on OOF scores only, then applied once to the untouched test set.
B. 95% stratified-bootstrap CIs on every test metric (only 98 test frauds), plus paired bootstrap
   tests between the top models.
C. Out-of-time validation: train on the first 60% of the timeline, choose the threshold on the next
   20%, test on the last 20%.

Writes results/02_*.csv|json, results/02_scores.npz (consumed by Part 3) and figures/02_*.png.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import PrecisionRecallDisplay

from fraudlab import data as D
from fraudlab.metrics import at_threshold, best_f1_threshold, bootstrap_ci, paired_bootstrap_f1, ranking
from fraudlab.models import UNSUPERVISED, model_zoo, oof_and_test, score

sns.set_theme(style="whitegrid", context="notebook")
log = print


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(D.FIGURES / name, dpi=150)
    plt.close()


def part_a_b(df: pd.DataFrame, top10: list[str]) -> pd.DataFrame:
    sp = D.random_split(df)
    zoo = model_zoo(top10)
    rows, store = [], {"y_test": sp.y_test, "amount_test": sp.amount_test,
                       "y_train": sp.y_train, "amount_train": sp.amount_train, "time_test": sp.time_test}
    for name, make in zoo.items():
        t0 = time.perf_counter()
        oof, test, _, fit_s, pred_ms = oof_and_test(make, sp.X_train, sp.y_train, sp.X_test)
        t_star = best_f1_threshold(sp.y_train, oof)
        default = at_threshold(sp.y_test, test, 0.5) if name not in UNSUPERVISED else None
        tuned = at_threshold(sp.y_test, test, t_star)
        ci = bootstrap_ci(sp.y_test, test, t_star)
        row = {
            "model": name,
            "f1@0.5": default["f1"] if default else np.nan,
            "precision@0.5": default["precision"] if default else np.nan,
            "recall@0.5": default["recall"] if default else np.nan,
            "threshold*": t_star,
            "f1*": tuned["f1"], "f1*_lo": ci["f1"][0], "f1*_hi": ci["f1"][1],
            "precision*": tuned["precision"], "recall*": tuned["recall"],
            "tp*": tuned["tp"], "fp*": tuned["fp"], "fn*": tuned["fn"],
            "oof_f1*": at_threshold(sp.y_train, oof, t_star)["f1"],
            **ranking(sp.y_test, test),
            "fit_s": fit_s, "predict_ms_per_txn": pred_ms,
        }
        rows.append(row)
        key = name.replace(" ", "_")
        store[f"oof::{key}"], store[f"test::{key}"] = oof, test
        log(f"  {name:28s} F1@0.5={row['f1@0.5']:.3f}  F1*={row['f1*']:.3f} "
            f"[{row['f1*_lo']:.3f},{row['f1*_hi']:.3f}] (t*={t_star:.3g})  AP={row['ap']:.3f}  "
            f"{time.perf_counter() - t0:.0f}s")
    res = pd.DataFrame(rows).sort_values("f1*", ascending=False)
    res.to_csv(D.RESULTS / "02_model_zoo.csv", index=False)
    np.savez_compressed(D.RESULTS / "02_scores.npz", **store)

    # paired bootstrap: best model vs the others
    best = res.iloc[0].model
    tests = {}
    kb = best.replace(" ", "_")
    for other in res.model[1:]:
        ko = other.replace(" ", "_")
        t_b = float(res.set_index("model").loc[best, "threshold*"])
        t_o = float(res.set_index("model").loc[other, "threshold*"])
        tests[other] = paired_bootstrap_f1(sp.y_test, store[f"test::{kb}"], t_b, store[f"test::{ko}"], t_o)
    (D.RESULTS / "02_paired_bootstrap.json").write_text(json.dumps({"best": best, "vs": tests}, indent=2), encoding="utf8")

    # figures
    sup = res[~res.model.isin(UNSUPERVISED)].sort_values("f1*")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(sup))
    ax.barh(y - 0.2, sup["f1@0.5"], 0.4, label="threshold 0.5 (report)", color="#b0b7c3")
    ax.barh(y + 0.2, sup["f1*"], 0.4, label="threshold tuned on OOF", color="#2e86de",
            xerr=[sup["f1*"] - sup["f1*_lo"], sup["f1*_hi"] - sup["f1*"]], capsize=3)
    ax.set_yticks(y, sup.model); ax.set_xlabel("Test F1 (error bars: 95% bootstrap CI)")
    ax.set_title("Most of the linear/kNN gap was the threshold, not the model")
    ax.set_xlim(0, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    savefig("02_threshold_effect.png")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name in res.model:
        PrecisionRecallDisplay.from_predictions(sp.y_test, store[f"test::{name.replace(' ', '_')}"], ax=ax, name=name)
    ax.set_title("Precision-recall on the test set"); ax.legend(fontsize=7, loc="lower left")
    savefig("02_pr_curves.png")
    return res


def part_c(df: pd.DataFrame, top10: list[str]) -> pd.DataFrame:
    ts = D.temporal_split(df)
    log(f"out-of-time: train < {ts.cut_hours[0]:.1f}h, val < {ts.cut_hours[1]:.1f}h, test after "
        f"| fraud rate train {ts.y_train.mean():.4%} val {ts.y_val.mean():.4%} test {ts.y_test.mean():.4%}")
    zoo = model_zoo(top10)
    keep = ["LR balanced (Ridge C=0.001)", "Poly LR deg2 (top-10)", "kNN k=3 (full train)",
            "Random Forest", "HistGradientBoosting"]
    rows = []
    for name in keep:
        m = zoo[name]().fit(ts.X_train, ts.y_train)
        t_star = best_f1_threshold(ts.y_val, score(m, ts.X_val))
        s = score(m, ts.X_test)
        r_t, r_d = at_threshold(ts.y_test, s, t_star), at_threshold(ts.y_test, s, 0.5)
        ci = bootstrap_ci(ts.y_test, s, t_star)
        rows.append({"model": name, "f1@0.5": r_d["f1"], "f1*": r_t["f1"], "f1*_lo": ci["f1"][0], "f1*_hi": ci["f1"][1],
                     "precision*": r_t["precision"], "recall*": r_t["recall"], **ranking(ts.y_test, s),
                     "test_frauds": int(ts.y_test.sum())})
        log(f"  {name:28s} F1@0.5={r_d['f1']:.3f}  F1*={r_t['f1']:.3f} [{ci['f1'][0]:.3f},{ci['f1'][1]:.3f}]  AP={rows[-1]['ap']:.3f}")
    res = pd.DataFrame(rows).sort_values("f1*", ascending=False)
    res.to_csv(D.RESULTS / "02_temporal.csv", index=False)
    return res


def main() -> None:
    D.ensure_dirs()
    t0 = time.perf_counter()
    df = D.load()
    extras = json.loads((D.RESULTS / "01_extras.json").read_text(encoding="utf8"))
    top10 = extras["top10"]
    log("A/B: model zoo with OOF threshold tuning and bootstrap CIs (random split)")
    zoo = part_a_b(df, top10)
    log("C: out-of-time validation")
    tmp = part_c(df, top10)

    rnd = zoo.set_index("model")
    t = tmp.set_index("model")
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(t.index)
    x = np.arange(len(names))
    ax.bar(x - 0.2, rnd.loc[names, "f1*"], 0.4, label="random split", color="#2e86de")
    ax.bar(x + 0.2, t.loc[names, "f1*"], 0.4, label="out-of-time split", color="#f39c12",
           yerr=[t["f1*"] - t["f1*_lo"], t["f1*_hi"] - t["f1*"]], capsize=3)
    ax.set_xticks(x, [n.split(" (")[0] for n in names], rotation=15)
    ax.set_ylabel("Test F1 (tuned threshold)"); ax.set_title("Random vs out-of-time evaluation")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right", ncol=2, frameon=False)
    savefig("02_temporal.png")
    log(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
