"""Part 3 - risk analytics: turning scores into business decisions.

F1 treats every error as equal. A bank does not: a missed $2,000 fraud is a $2,000 chargeback, a
false alarm costs a few dollars of analyst time. This script uses the transaction Amount to ask
operational questions the report could not:

1. Dollar cost. Missed fraud costs its amount, every alert costs `review_cost`. Pick the
   cost-minimizing threshold on OOF scores, report test savings vs "no model" and vs the
   F1-optimal threshold, with a sensitivity sweep over review_cost.
2. Alert budget. If analysts can review only N alerts per day, how much fraud ($ and count) is
   caught? Ranking by probability vs by expected loss (p x amount).
3. Calibration. Are scores usable as probabilities? Reliability curves + Brier score, before and
   after isotonic calibration (fit on OOF scores only).
4. Risk tiers. Bucket calibrated probabilities into Low / Medium / High / Critical with each
   tier's volume, fraud rate and dollar exposure - the table a risk team actually uses.
5. Explainability. Permutation importance of the best model vs the Lasso-selected features.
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
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from fraudlab import data as D
from fraudlab.metrics import best_f1_threshold, cost_optimal_threshold, expected_cost
from fraudlab.models import model_zoo

sns.set_theme(style="whitegrid", context="notebook")
log = print
MODELS = ["HistGradientBoosting", "Random Forest", "LR balanced (Ridge C=0.001)"]
REVIEW_COSTS = [1, 2, 5, 10, 25, 50]
DEFAULT_REVIEW = 5.0


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(D.FIGURES / name, dpi=150)
    plt.close()


def reliability(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean predicted vs observed rate in log-spaced probability bins (fraud scores live near 0,
    so quantile or linear bins hide everything). Bins with no positives are dropped for log axes."""
    edges = np.array([0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 1.0001])
    idx = np.digitize(p, edges) - 1
    xs, ys = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= 20 and y[m].sum() > 0:
            xs.append(max(p[m].mean(), 1e-5))
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


def key(name: str) -> str:
    return name.replace(" ", "_")


def main() -> None:
    D.ensure_dirs()
    t0 = time.perf_counter()
    z = np.load(D.RESULTS / "02_scores.npz")
    zoo_res = pd.read_csv(D.RESULTS / "02_model_zoo.csv")
    best = zoo_res[zoo_res.model.isin(MODELS)].iloc[0].model
    log(f"best supervised model by tuned F1: {best}")
    y, amt, ytr, amt_tr = z["y_test"], z["amount_test"], z["y_train"], z["amount_train"]
    out: dict = {"best_model": best, "review_cost_default": DEFAULT_REVIEW}

    # ---------------- 1. dollar cost
    total_fraud = float(amt[y == 1].sum())
    cost_rows = []
    for m in MODELS:
        oof, te = z[f"oof::{key(m)}"], z[f"test::{key(m)}"]
        t_f1 = best_f1_threshold(ytr, oof)
        for rc in REVIEW_COSTS:
            t_cost = cost_optimal_threshold(ytr, oof, amt_tr, rc)
            c_cost = expected_cost(y, te, amt, t_cost, rc)
            c_f1 = expected_cost(y, te, amt, t_f1, rc)
            cost_rows.append({"model": m, "review_cost": rc, "t_cost": t_cost, "t_f1": t_f1,
                              "cost@cost_opt": c_cost["total_cost"], "cost@f1_opt": c_f1["total_cost"],
                              "alerts@cost_opt": c_cost["alerts"], "alerts@f1_opt": c_f1["alerts"],
                              "fraud_blocked@cost_opt": c_cost["fraud_blocked"],
                              "no_model_cost": total_fraud})
    cost = pd.DataFrame(cost_rows)
    cost["savings_vs_no_model"] = 1 - cost["cost@cost_opt"] / cost["no_model_cost"]
    cost.to_csv(D.RESULTS / "03_cost.csv", index=False)
    d = cost[cost.review_cost == DEFAULT_REVIEW].set_index("model")
    out["cost_at_review_5"] = d[["cost@cost_opt", "cost@f1_opt", "alerts@cost_opt", "alerts@f1_opt",
                                 "fraud_blocked@cost_opt", "no_model_cost", "savings_vs_no_model"]].to_dict("index")
    log(f"test fraud exposure ${total_fraud:,.0f}; at $5/review:\n{d[['cost@cost_opt', 'cost@f1_opt', 'alerts@cost_opt', 'alerts@f1_opt', 'savings_vs_no_model']]}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    te = z[f"test::{key(best)}"]
    # Cost of alerting on the top-k scored transactions, k = 1..2000.
    order = np.argsort(-te, kind="stable")
    caught = np.cumsum(np.where(y[order] == 1, amt[order], 0.0))
    k = np.arange(1, len(te) + 1)
    kmax = 2000
    for rc in [1, 5, 25]:
        ax[0].plot(k[:kmax], (rc * k + total_fraud - caught)[:kmax], label=f"${rc}/review")
    ax[0].axhline(total_fraud, color="k", ls=":", label="no model")
    ax[0].axvline(int(y.sum()), color="grey", ls="--", lw=0.8)
    ax[0].set_xscale("log"); ax[0].set_ylim(0, total_fraud * 1.6)
    ax[0].set_xlabel(f"alerts raised (top-k by {best} score)"); ax[0].set_ylabel("test cost ($)")
    ax[0].set_title("Total cost vs number of alerts"); ax[0].legend()
    for m in MODELS:
        dm = cost[cost.model == m]
        ax[1].plot(dm.review_cost, dm.savings_vs_no_model * 100, "o-", label=m)
    ax[1].set_xscale("log"); ax[1].set_xlabel("analyst cost per alert ($)"); ax[1].set_ylabel("% of fraud loss avoided (net)")
    ax[1].set_title("Net savings vs review cost"); ax[1].legend(fontsize=8)
    savefig("03_cost.png")

    # ---------------- 2. alert budget (test set spans ~2 days, scale to per-day)
    days = (z["time_test"].max() - z["time_test"].min()) / 86_400
    budgets = [10, 25, 50, 100, 200, 500]
    p_best = te
    rows = []
    for name, ranker in [("by probability", p_best), ("by expected loss (p x amount)", p_best * amt)]:
        order = np.argsort(-ranker, kind="stable")
        for b in budgets:
            k = int(round(b * days))
            pick = order[:k]
            rows.append({"ranking": name, "alerts_per_day": b, "alerts": k,
                         "frauds_caught": int(y[pick].sum()), "fraud_recall": y[pick].sum() / y.sum(),
                         "dollars_caught": float(amt[pick][y[pick] == 1].sum()),
                         "dollar_recall": float(amt[pick][y[pick] == 1].sum()) / total_fraud,
                         "precision": y[pick].mean()})
    budget = pd.DataFrame(rows)
    budget.to_csv(D.RESULTS / "03_alert_budget.csv", index=False)
    out["alert_budget"] = budget.to_dict("records")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, g in budget.groupby("ranking"):
        ax[0].plot(g.alerts_per_day, g.fraud_recall * 100, "o-", label=name)
        ax[1].plot(g.alerts_per_day, g.dollar_recall * 100, "o-", label=name)
    ax[0].set_title("% of fraud cases caught"); ax[1].set_title("% of fraud dollars caught")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("analyst alert budget per day"); a.legend()
    savefig("03_alert_budget.png")

    # ---------------- 3. calibration
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    cal = {}
    for m in MODELS:
        oof, raw = z[f"oof::{key(m)}"], z[f"test::{key(m)}"]
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof, ytr)
        calib = iso.predict(raw)
        cal[m] = {"brier_raw": brier_score_loss(y, np.clip(raw, 0, 1)), "brier_isotonic": brier_score_loss(y, calib)}
        for s, style, lab in [(raw, "--", "raw"), (calib, "-", "isotonic")]:
            fx, fy = reliability(y, np.clip(s, 0, 1))
            ax.plot(fx, fy, style, marker="o", ms=4, label=f"{m.split(' (')[0]} ({lab})")
        if m == best:
            best_cal = calib
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 1.2); ax.set_ylim(1e-5, 1.2)
    ax.set_xlabel("mean predicted probability (log bins)"); ax.set_ylabel("observed fraud rate")
    ax.set_title("Reliability (class-weighted LR is badly over-confident)"); ax.legend(fontsize=7)
    savefig("03_calibration.png")
    out["calibration"] = cal
    log(f"calibration (Brier): {cal}")

    # ---------------- 4. risk tiers on calibrated probability of the best model
    edges = [0, 0.01, 0.10, 0.50, 1.0001]
    labels = ["Low (<1%)", "Medium (1-10%)", "High (10-50%)", "Critical (>=50%)"]
    tier = pd.cut(best_cal, edges, labels=labels, right=False)
    tiers = (pd.DataFrame({"tier": tier, "fraud": y, "amount": amt})
             .groupby("tier", observed=False)
             .agg(transactions=("fraud", "size"), frauds=("fraud", "sum"),
                  amount_total=("amount", "sum"),
                  fraud_dollars=("amount", lambda a: float(a[y[a.index] == 1].sum()))))
    tiers["fraud_rate"] = tiers.frauds / tiers.transactions.clip(lower=1)
    tiers["share_of_all_fraud"] = tiers.frauds / y.sum()
    tiers.to_csv(D.RESULTS / "03_risk_tiers.csv")
    out["risk_tiers"] = tiers.reset_index().to_dict("records")
    log(f"risk tiers ({best}, isotonic-calibrated):\n{tiers}")

    # ---------------- 5. permutation importance of the best model vs Lasso
    df = D.load()
    sp = D.random_split(df)
    model = model_zoo([])[best]().fit(sp.X_train, sp.y_train)
    rng = np.random.default_rng(D.SEED)
    sub = np.r_[np.flatnonzero(sp.y_test == 1), rng.choice(np.flatnonzero(sp.y_test == 0), 15_000, replace=False)]
    pi = permutation_importance(model, sp.X_test.iloc[sub], sp.y_test[sub], scoring="average_precision",
                                n_repeats=10, random_state=D.SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": D.FEATURES, "ap_drop_mean": pi.importances_mean, "ap_drop_std": pi.importances_std})
    imp = imp.sort_values("ap_drop_mean", ascending=False)
    imp.to_csv(D.RESULTS / "03_permutation_importance.csv", index=False)
    out["top_features"] = imp.head(10).to_dict("records")
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(6, 5))
    plt.barh(top.feature, top.ap_drop_mean, xerr=top.ap_drop_std, color="#2e86de", capsize=2)
    plt.xlabel("drop in average precision when shuffled"); plt.title(f"Permutation importance ({best})")
    savefig("03_permutation_importance.png")

    out["runtime_s"] = round(time.perf_counter() - t0, 1)
    (D.RESULTS / "03_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf8")
    log(f"done in {out['runtime_s']}s")


if __name__ == "__main__":
    main()
