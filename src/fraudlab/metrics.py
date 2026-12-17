"""Metrics for extreme class imbalance: threshold-dependent scores, threshold tuning,
bootstrap confidence intervals, and dollar-cost evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def confusion(y: np.ndarray, score: np.ndarray, t: float) -> tuple[int, int, int, int]:
    pred = score >= t
    y = y.astype(bool)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    return tp, fp, fn, tn


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def at_threshold(y: np.ndarray, score: np.ndarray, t: float) -> dict:
    tp, fp, fn, tn = confusion(y, score, t)
    p, r, f = prf(tp, fp, fn)
    return {"threshold": t, "precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def ranking(y: np.ndarray, score: np.ndarray) -> dict:
    return {"ap": float(average_precision_score(y, score)), "auroc": float(roc_auc_score(y, score))}


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold that maximizes F1 on (y, score). Use it on out-of-fold / validation scores only,
    never on the test set."""
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)[:-1]
    i = int(np.argmax(f1))
    return float(thr[i])


def _stratified_resample(rng: np.random.Generator, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])


def bootstrap_ci(
    y: np.ndarray, score: np.ndarray, t: float, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CI for precision / recall / F1 at a fixed threshold.

    Resampling is stratified (positives and negatives separately) so every replicate has the same
    number of frauds as the test set: with only ~98 test frauds the CIs are wide, which is the point.
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pred = score >= t
    out = {"precision": [], "recall": [], "f1": []}
    for _ in range(n_boot):
        idx = _stratified_resample(rng, pos, neg)
        yy, pp = y[idx].astype(bool), pred[idx]
        tp = int(np.sum(pp & yy))
        fp = int(np.sum(pp & ~yy))
        fn = int(np.sum(~pp & yy))
        p, r, f = prf(tp, fp, fn)
        out["precision"].append(p)
        out["recall"].append(r)
        out["f1"].append(f)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in out.items()}


def paired_bootstrap_f1(
    y: np.ndarray, sa: np.ndarray, ta: float, sb: np.ndarray, tb: float, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Paired bootstrap of F1(a) - F1(b) on the same resampled test sets."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pa, pb = sa >= ta, sb >= tb
    diffs = []
    for _ in range(n_boot):
        idx = _stratified_resample(rng, pos, neg)
        yy = y[idx].astype(bool)
        fa = prf(*_tp_fp_fn(pa[idx], yy))[2]
        fb = prf(*_tp_fp_fn(pb[idx], yy))[2]
        diffs.append(fa - fb)
    d = np.asarray(diffs)
    return {
        "mean_diff": float(d.mean()),
        "ci": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
        "p_a_not_better": float(np.mean(d <= 0)),
    }


def _tp_fp_fn(pred: np.ndarray, y: np.ndarray) -> tuple[int, int, int]:
    return int(np.sum(pred & y)), int(np.sum(pred & ~y)), int(np.sum(~pred & y))


# ---------------------------------------------------------------- dollar costs

def expected_cost(
    y: np.ndarray, score: np.ndarray, amount: np.ndarray, t: float, review_cost: float
) -> dict:
    """Cost of operating a model at threshold t.

    - Every alert (TP or FP) costs `review_cost` dollars of analyst time.
    - A missed fraud (FN) costs its full transaction amount (chargeback).
    - A caught fraud (TP) is blocked: no loss beyond the review.
    """
    alert = score >= t
    fraud = y.astype(bool)
    review = review_cost * int(alert.sum())
    missed = float(amount[fraud & ~alert].sum())
    caught = float(amount[fraud & alert].sum())
    return {
        "threshold": t,
        "alerts": int(alert.sum()),
        "review_cost": review,
        "fraud_loss": missed,
        "fraud_blocked": caught,
        "total_cost": review + missed,
    }


def cost_optimal_threshold(
    y: np.ndarray, score: np.ndarray, amount: np.ndarray, review_cost: float
) -> float:
    """Threshold minimizing expected_cost over all distinct scores (vectorized)."""
    order = np.argsort(-score, kind="stable")
    s, yy, aa = score[order], y[order].astype(bool), amount[order]
    # Alerting on the top-k transactions: cost(k) = review*k + total fraud $ - fraud $ in top k.
    fraud_dollars_topk = np.cumsum(np.where(yy, aa, 0.0))
    k = np.arange(1, s.size + 1)
    cost = review_cost * k + (aa[yy].sum() - fraud_dollars_topk)
    # Only cut where the score changes (ties must be alerted together).
    valid = np.r_[s[1:] < s[:-1], True]
    cost = np.where(valid, cost, np.inf)
    best = int(np.argmin(cost))
    no_alert_cost = aa[yy].sum()
    if cost[best] >= no_alert_cost:
        return float(np.inf)
    return float(s[best])
