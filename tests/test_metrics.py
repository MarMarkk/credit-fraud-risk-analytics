import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraudlab.metrics import (  # noqa: E402
    at_threshold,
    best_f1_threshold,
    bootstrap_ci,
    cost_optimal_threshold,
    expected_cost,
    paired_bootstrap_f1,
)

Y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
S = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.4, 0.05, 0.9])


def test_at_threshold_counts():
    r = at_threshold(Y, S, 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 4)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_no_predictions_gives_zero_not_nan():
    r = at_threshold(Y, S, 2.0)
    assert r["precision"] == 0 and r["f1"] == 0


def test_best_f1_threshold_is_optimal():
    t = best_f1_threshold(Y, S)
    best = at_threshold(Y, S, t)["f1"]
    for c in np.unique(S):
        assert at_threshold(Y, S, c)["f1"] <= best + 1e-12


def test_bootstrap_ci_contains_point_estimate_and_keeps_class_counts():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.02).astype(int)
    s = np.clip(y * 0.6 + rng.random(5000) * 0.5, 0, 1)
    point = at_threshold(y, s, 0.5)["f1"]
    lo, hi = bootstrap_ci(y, s, 0.5, n_boot=300)["f1"]
    assert lo <= point <= hi


def test_paired_bootstrap_identical_models_has_zero_difference():
    r = paired_bootstrap_f1(Y, S, 0.5, S, 0.5, n_boot=50)
    assert r["mean_diff"] == 0 and r["ci"] == (0.0, 0.0)


def test_expected_cost_accounting():
    amount = np.array([10, 10, 10, 10, 100, 50, 10, 200.0])
    c = expected_cost(Y, S, amount, 0.5, review_cost=5)
    # alerts: idx 3 (FP), 4, 7 (TP) -> 3 reviews; missed fraud: idx 5 ($50)
    assert c["alerts"] == 3 and c["review_cost"] == 15
    assert c["fraud_loss"] == 50 and c["fraud_blocked"] == 300
    assert c["total_cost"] == 65


def test_cost_optimal_threshold_beats_every_other_cut():
    amount = np.array([10, 10, 10, 10, 100, 50, 10, 200.0])
    t = cost_optimal_threshold(Y, S, amount, review_cost=5)
    best = expected_cost(Y, S, amount, t, 5)["total_cost"]
    for c in [*np.unique(S), np.inf]:
        assert best <= expected_cost(Y, S, amount, c, 5)["total_cost"] + 1e-9


def test_cost_optimal_threshold_no_alerts_when_reviews_too_expensive():
    amount = np.array([1, 1, 1, 1, 1, 1, 1, 1.0])
    assert cost_optimal_threshold(Y, S, amount, review_cost=100) == np.inf
