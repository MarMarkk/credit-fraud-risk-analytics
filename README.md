# Credit Card Fraud Detection & Risk Analytics

A reproduction and extension of a PHYS 515 (USC, *Python for Data Science and Scientific Computing*) end-term project that asked: **which machine-learning method best detects credit card fraud under extreme class imbalance (578 : 1)?**

The project has three parts:

1. **Reproduce** the original report exactly: same split, preprocessing, models, grids and default 0.5 threshold. Almost every number matches to the third decimal.
2. **Go beyond it** by removing the three limitations the report itself listed (fixed threshold, kNN on a 30% subsample, one random split), adding stronger models, and putting 95% confidence intervals and paired significance tests on every claim.
3. **Turn scores into risk decisions**: dollar-cost-optimal thresholds, analyst alert budgets, calibrated probabilities, risk tiers and feature importance.

**Headline:** the report's central result, *"linear models F1 ≈ 0.12 vs kNN F1 = 0.78"*, is mostly an artifact of evaluating every model at threshold 0.5. Tune the threshold on out-of-fold predictions, never touching the test set, and logistic regression reaches F1 = 0.77. Training kNN on the full training set lifts it to 0.87. A Random Forest is best at **F1 = 0.88 [0.83, 0.93]**, though its lead over kNN is not statistically significant. On an honest out-of-time split, every model loses about 0.07 F1.

![threshold effect](figures/02_threshold_effect.png)

---

## Data

[ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 European card transactions over two days, 492 frauds (0.173%). The features are `Time`, `Amount` and `V1`–`V28` (PCA components released by the data provider to anonymize the originals). The original report calls this "IEEE-CIS"; that is a different Kaggle dataset, and this one is the ULB set.

```bash
pip install -r requirements.txt
python scripts/download_data.py      # ~150 MB, checksum-verified
```

## Run

```bash
python experiments/01_reproduce_report.py   # ~17 min  Part 1
python experiments/02_beyond_the_report.py  # ~4 min   Part 2 (needs Part 1's feature list)
python experiments/03_risk_analytics.py     # ~1 min   Part 3 (needs Part 2's scores)
python scripts/progress.py                  # which steps are done
python -m pytest tests                      # unit tests for the metric / cost code
```

Every table below is written to `results/`, and every figure to `figures/`. Everything is seeded (`random_state=42`) and deterministic.

```
src/fraudlab/   data.py     loading, stratified and out-of-time splits, leakage-free scaling
                metrics.py  threshold metrics, OOF threshold tuning, stratified bootstrap CIs,
                            paired bootstrap tests, dollar-cost evaluation and cost-optimal thresholds
                models.py   model zoo, out-of-fold prediction helper, anomaly-detector wrappers
experiments/    01_reproduce_report.py, 02_beyond_the_report.py, 03_risk_analytics.py
tests/          unit tests for metrics.py
```

---

## Part 1: Reproducing the report

Stratified 80/20 split (227,845 train with 394 frauds, 56,962 test with 98 frauds). `Time` and `Amount` are standardized on the training set only. All models are evaluated at threshold 0.5, as in the report.

Test-set results, reported value → reproduced value:

| Model | F1 (report → ours) | Recall | Precision | AP | AUROC |
|---|---|---|---|---|---|
| kNN (k=3) | 0.778 → **0.791** | 0.714 → 0.735 | 0.854 → 0.857 | 0.731 → 0.752 | 0.923 → 0.918 |
| Polynomial LR (C=0.001) | 0.135 → **0.135** | 0.918 → 0.918 | 0.073 → 0.073 | 0.743 → 0.743 | 0.980 → 0.980 |
| Lasso L1 (C=0.001) | 0.126 → **0.120** | 0.918 → 0.918 | 0.067 → 0.064 | 0.709 → 0.710 | 0.976 → 0.975 |
| Ridge L2 (C=0.001) | 0.122 → **0.122** | 0.918 → 0.918 | 0.066 → 0.066 | 0.730 → 0.730 | 0.973 → 0.973 |
| Ridge + k-Means (K=8) | 0.122 → **0.122** | 0.918 → 0.918 | 0.066 → 0.066 | 0.726 → 0.726 | 0.972 → 0.972 |
| Ridge on PCA (d=23) | 0.117 → **0.117** | 0.918 → 0.918 | 0.063 → 0.063 | 0.731 → 0.731 | 0.972 → 0.972 |
| Baseline LR (no reg.) | 0.114 → **0.114** | 0.918 → 0.918 | 0.061 → 0.061 | 0.719 → 0.719 | 0.972 → 0.972 |

**What matched exactly:** the Ridge, polynomial, Ridge + k-Means, PCA and baseline rows, Ridge's cross-validation table (Table 5, to 4 decimals), median amounts (fraud $9.25 vs normal $22.00), the top-5 correlated features, Lasso keeping 20/30 features, the PCA dimensions (d₉₅ = 23, d₉₉ = 27), and the k-Means "fraud cluster" at K = 8 (169 transactions, 142 frauds, **84.0% fraud rate, 486× enrichment**, two fraud-free clusters).

**What differed, and why:**

| Item | Report | Here | Explanation |
|---|---|---|---|
| kNN (k = 3), 30% subsample | CV F1 0.789, test F1 0.778 | CV F1 0.845, test F1 0.791 | Depends on which 30% subsample is drawn: it holds only ~118 frauds, and the CV std is 0.07. Best k = 3 in both. |
| Lasso CV F1 at C ≥ 0.01 | ≈ 0.083 | ≈ 0.118 | Solver: liblinear here, unspecified in the report. Best C = 0.001 and 20 surviving features in both; test F1 0.120 vs 0.126. |
| Polynomial LR at large C | Recall 0.77 | Recall 0.88 | A `StandardScaler` after `PolynomialFeatures` is needed for convergence. |
| k-Means K choice | K = 8 by silhouette | Sample silhouette picks K = 2 | Silhouette is nearly flat (0.08–0.11 for every K), so K selection is fragile. K = 8 is pinned here to match the report. |
| Sign of V17's correlation | "Positive" | **−0.326** | Report table typo: low V17 means more fraud, like V14, V12, V10 and V16. |

![ROC vs PR](figures/01_roc_pr.png)

---

## Part 2: Beyond the report

### A. Threshold tuning without leakage, nine models

For each model: 5-fold out-of-fold (OOF) scores on the training set, choose the F1-maximizing threshold `t*` on those OOF scores, refit on the full training set, and apply `t*` **once** to the untouched test set. The 95% CIs come from 2,000 stratified bootstrap resamples of the test set, so each replicate keeps 98 frauds.

| Model | F1 @ 0.5 (report's protocol) | **F1 @ t\*** [95% CI] | Precision | Recall | TP / FP / FN | AP | AUROC |
|---|---|---|---|---|---|---|---|
| **Random Forest** | 0.880 | **0.880** [0.828, 0.925] | 0.942 | 0.827 | 81 / 5 / 17 | **0.870** | 0.962 |
| kNN k = 3 (full train) | 0.871 | 0.871 [0.819, 0.917] | 0.920 | 0.827 | 81 / 7 / 17 | 0.808 | 0.928 |
| HistGradientBoosting | 0.847 | 0.846 [0.786, 0.897] | 0.917 | 0.786 | 77 / 7 / 21 | 0.864 | 0.974 |
| LR + SMOTE | 0.516 | 0.774 [0.712, 0.827] | 0.719 | 0.837 | 82 / 32 / 16 | 0.750 | 0.966 |
| LR balanced (report's Ridge) | 0.122 | 0.765 [0.704, 0.819] | 0.697 | 0.847 | 83 / 36 / 15 | 0.730 | 0.973 |
| Poly LR deg 2 (report's) | 0.135 | 0.759 [0.685, 0.819] | 0.763 | 0.755 | 74 / 23 / 24 | 0.743 | 0.980 |
| LR unweighted | 0.724 | 0.743 [0.677, 0.804] | 0.721 | 0.765 | 75 / 29 / 23 | 0.743 | 0.956 |
| LOF novelty (trained on normals only) | n/a | 0.687 [0.615, 0.756] | 0.670 | 0.704 | 69 / 34 / 29 | 0.636 | 0.954 |
| Isolation Forest (unsupervised) | n/a | 0.290 [0.212, 0.371] | 0.284 | 0.296 | 29 / 73 / 69 | 0.170 | 0.953 |

Findings:

- **The threshold, not linearity, caused the report's "bimodal" result.** `class_weight="balanced"` multiplies the fraud loss by about 289, which pushes every predicted probability up. At 0.5 the model flags about 1,300 transactions. The F1-optimal OOF threshold is about 0.997. After that one change, the report's Ridge goes from 0.12 to 0.77.
- **kNN's 30% subsample was holding it back.** With all training data, kNN reaches 0.871, up from 0.791.
- **Random Forest is the best single model, but not significantly better than kNN.** Paired bootstrap of the F1 difference:
  - vs kNN: +0.009 [−0.019, +0.037], P(RF not better) = 0.28
  - vs gradient boosting: +0.035 [+0.002, +0.070]
  - vs every logistic-regression variant: ≥ +0.10, P < 0.001
- **AUROC is still misleading, so rank by AP.** The highest AUROC belongs to polynomial LR (0.980), which has one of the lowest F1 scores. Average precision (area under the PR curve) tracks tuned F1 far more closely; the only swap is kNN vs gradient boosting, which sit inside each other's confidence intervals.
- **Pure anomaly detection is not enough.** Isolation Forest catches only 30% of fraud at its best threshold. LOF trained on normal transactions only (semi-supervised) reaches 0.69, useful when labels are scarce, but well behind supervised models.

### B. Out-of-time validation

A random split lets the model train on transactions from *after* the ones it is tested on. Here the model trains on the first 60% of the timeline (< 33.4 h), picks its threshold on the next 20%, and is tested on the last 20%, which holds 75 frauds.

| Model | Random split F1\* | **Out-of-time F1\*** [95% CI] | AP |
|---|---|---|---|
| Random Forest | 0.880 | **0.812** [0.736, 0.878] | 0.799 |
| kNN k = 3 | 0.871 | 0.797 [0.717, 0.868] | 0.764 |
| HistGradientBoosting | 0.846 | 0.794 [0.707, 0.864] | **0.812** |
| Poly LR deg 2 | 0.759 | 0.701 [0.608, 0.785] | 0.727 |
| LR balanced | 0.765 | 0.697 [0.615, 0.773] | 0.692 |

Every model loses about 0.05–0.08 F1. Random splits overstate deployed performance, even though this dataset spans only two days. The ranking is unchanged.

![temporal](figures/02_temporal.png)

---

## Part 3: Risk analytics

F1 treats a missed $2,000 fraud and a false alarm as equally bad; a bank does not. Using `Amount`, Part 3 asks operational questions. The test set holds 98 frauds worth **$10,645** in total.

### Dollar cost and the cost-optimal threshold

Cost model: every alert costs `review` dollars of analyst time, a missed fraud costs its full amount (chargeback), and a caught fraud is blocked. The threshold minimizing cost is chosen on OOF scores. At $5 per review:

| Model | Alerts | Total cost | Fraud loss avoided (net of review cost) |
|---|---|---|---|
| HistGradientBoosting (cost-optimal threshold) | 98 | $2,365 | **77.8%** |
| Random Forest (cost-optimal threshold) | 108 | $2,370 | 77.7% |
| LR balanced (cost-optimal threshold) | 240 | $3,027 | 71.6% |

When reviews are cheap ($1), the cost-optimal threshold raises about 650 alerts and avoids 82–87% of the loss; for gradient boosting it halves the total cost compared with the F1-optimal threshold ($1,423 vs $2,875). When reviews are expensive ($25–50), the two thresholds converge and net savings fall to 20–60%. One caveat: with only 98 test frauds, a threshold that is cost-optimal on OOF data is not always cost-optimal on the test set; for Random Forest at high review cost, the F1 threshold did slightly better.

![cost](figures/03_cost.png)

### Alert budgets: rank by expected loss, not probability

If analysts can review only N alerts a day (Random Forest scores):

| Alerts / day | Ranked by probability: frauds caught | Ranked by probability: fraud $ caught | Ranked by p × amount: frauds caught | Ranked by p × amount: fraud $ caught |
|---|---|---|---|---|
| 10 | 20% | 11% | 13% | **58%** |
| 25 | 50% | 34% | 33% | **78%** |
| 50 | 87% | 82% | 38% | 81% |
| 500 | 92% | 94% | 75% | 94% |

With a tight budget, ranking by **expected loss** (probability × amount) catches far more fraud *dollars* than ranking by probability (5× at 10 alerts a day, 2.3× at 25), at the price of catching fewer fraud *cases*. Which ranking is right depends on whether the bank optimizes dollars or customers affected.

![alert budget](figures/03_alert_budget.png)

### Calibration and risk tiers

Class-weighted logistic regression is badly over-confident: its Brier score is 0.0233, versus 0.0004 for Random Forest. Isotonic calibration fitted on OOF scores fixes it (0.00065). Random Forest probabilities, calibrated the same way, bucket into a tier table a risk team can act on:

| Tier (calibrated P(fraud)) | Transactions | Frauds | Fraud rate | Share of all fraud | Fraud $ |
|---|---|---|---|---|---|
| Low (< 1%) | 56,726 | 10 | 0.02% | 10.2% | $1,823 |
| Medium (1–10%) | 126 | 2 | 1.6% | 2.0% | $7 |
| High (10–50%) | 24 | 5 | 20.8% | 5.1% | $104 |
| **Critical (≥ 50%)** | **86** | **81** | **94.2%** | **82.7%** | **$8,711** |

Blocking only the 86 "Critical" transactions (0.15% of volume) would stop 83% of fraud cases and 82% of fraud dollars.

![calibration](figures/03_calibration.png)

### What drives the model

Permutation importance (drop in average precision when a feature is shuffled) for the Random Forest ranks **V14** far above everything else, followed by V17, V4, V10 and V12. These are the same features the report's Pearson correlation analysis and Lasso selected, so three independent methods agree on where the fraud signal lives.

![importance](figures/03_permutation_importance.png)

---

## Conclusions

1. **Evaluate imbalanced classifiers at a tuned threshold, chosen on out-of-fold data.** The 0.5 default made the report's linear models look 6× worse than they are.
2. **Report uncertainty.** With 98 test frauds, F1 CIs are about ±0.05 wide. "Random Forest beats kNN" is not supported; "tree ensembles and kNN beat logistic regression" is (P < 0.001).
3. **Rank models by AP, not AUROC.**
4. **Validate out of time.** Expect about 0.07 lower F1 in deployment than a random split suggests.
5. **Optimize what the business pays for.** Cost-optimal thresholds and expected-loss ranking move far more fraud dollars than F1-optimal ones when analyst capacity is limited.

### Limitations

Two days from one European bank. Anonymized features, so no domain-level explanation. Test-set fraud counts are small (98 random, 75 out-of-time). The cost model ignores customer friction from false declines and assumes a caught fraud is fully recovered.
