"""Part 1 - faithful reproduction of the original PHYS 515 report.

Same split (stratified 80/20), same preprocessing (scale Time and Amount), same methods, same
hyperparameter grids, same default threshold of 0.5. Writes results/reproduction.csv, a markdown
side-by-side with the numbers printed in the report, and figures/01_*.png.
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from fraudlab import data as D
from fraudlab.metrics import at_threshold, ranking
from fraudlab.models import logreg, poly_logreg

sns.set_theme(style="whitegrid", context="notebook")
RED, BLUE = "#d1495b", "#2e86de"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=D.SEED)
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]
log = print

# Numbers printed in the report (Table 17 and others), for the side-by-side.
REPORT = {
    "kNN (k=3)": dict(f1=0.7778, recall=0.7143, precision=0.8537, ap=0.7313, auroc=0.9233),
    "Polynomial LR (C=0.001)": dict(f1=0.1351, recall=0.9184, precision=0.0729, ap=0.7428, auroc=0.9795),
    "Lasso L1 (C=0.001)": dict(f1=0.1256, recall=0.9184, precision=0.0674, ap=0.7090, auroc=0.9755),
    "Ridge L2 (C=0.001)": dict(f1=0.1224, recall=0.9184, precision=0.0655, ap=0.7300, auroc=0.9732),
    "Ridge + k-Means (K=8)": dict(f1=0.1223, recall=0.9184, precision=0.0655, ap=0.7264, auroc=0.9721),
    "Ridge on PCA (d=23)": dict(f1=0.1175, recall=0.9184, precision=0.0628, ap=0.7311, auroc=0.9720),
    "Baseline LR (no reg.)": dict(f1=0.1141, recall=0.9184, precision=0.0609, ap=0.7189, auroc=0.9722),
}


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(D.FIGURES / name, dpi=150)
    plt.close()


def evaluate(name: str, model, Xte, yte, rows: list, scores: dict) -> None:
    s = model.predict_proba(Xte)[:, 1]
    r = {"model": name, **at_threshold(yte, s, 0.5), **ranking(yte, s)}
    rows.append(r)
    scores[name] = s
    log(f"  {name:28s} F1={r['f1']:.4f} R={r['recall']:.4f} P={r['precision']:.4f} "
        f"AP={r['ap']:.4f} AUROC={r['auroc']:.4f}  (TP={r['tp']} FP={r['fp']} FN={r['fn']})")


def cv_grid(make, Xtr, ytr, grid, extra=None) -> pd.DataFrame:
    out = []
    for c in grid:
        cv = cross_validate(make(c), Xtr, ytr, cv=CV, scoring=["f1", "recall", "roc_auc"], n_jobs=5)
        row = {"param": c, "cv_f1_mean": cv["test_f1"].mean(), "cv_f1_std": cv["test_f1"].std(),
               "cv_recall": cv["test_recall"].mean(), "cv_auroc": cv["test_roc_auc"].mean()}
        if extra:
            row.update(extra(c))
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    D.ensure_dirs()
    t_start = time.perf_counter()
    df = D.load()
    sp = D.random_split(df)
    Xtr, Xte, ytr, yte = sp.X_train, sp.X_test, sp.y_train, sp.y_test
    log(f"train {len(Xtr):,} ({ytr.sum()} fraud) | test {len(Xte):,} ({yte.sum()} fraud)")
    rows, scores, extras = [], {}, {}

    # ---------------- Problem 1: EDA
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    counts = df[D.TARGET].value_counts().sort_index()
    ax[0].bar(["Normal (0)", "Fraud (1)"], counts.values, color=[BLUE, RED])
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
    ax[0].set_title("Class distribution (578:1)")
    amt = df.assign(log_amount=np.log1p(df["Amount"]), label=df[D.TARGET].map({0: "Normal", 1: "Fraud"}))
    sns.boxplot(data=amt, x="label", y="log_amount", hue="label", palette={"Normal": BLUE, "Fraud": RED}, ax=ax[1], legend=False)
    ax[1].set_title("log(1 + Amount) by class")
    savefig("01_eda_class_amount.png")
    med = df.groupby(D.TARGET)["Amount"].median()
    extras["median_amount"] = {"normal": float(med[0]), "fraud": float(med[1])}

    corr = df[D.FEATURES + [D.TARGET]].corr()[D.TARGET].drop(D.TARGET)
    top = corr.abs().sort_values(ascending=False)
    extras["top5_corr"] = {k: float(corr[k]) for k in top.index[:5]}
    top10 = list(top.index[:10])
    plt.figure(figsize=(6, 7))
    corr.sort_values().plot.barh(color=[RED if v > 0 else BLUE for v in corr.sort_values()])
    plt.title("Pearson correlation with fraud label")
    savefig("01_eda_correlation.png")
    log(f"top-5 |r|: {extras['top5_corr']}")

    # ---------------- Problem 2: linear models
    log("Problem 2: linear models")
    base = logreg(np.inf).fit(Xtr, ytr)
    evaluate("Baseline LR (no reg.)", base, Xte, yte, rows, scores)

    ridge_cv = cv_grid(lambda c: logreg(c, 0.0), Xtr, ytr, C_GRID)
    ridge_cv.to_csv(D.RESULTS / "01_ridge_cv.csv", index=False)
    best_c_ridge = float(ridge_cv.loc[ridge_cv.cv_f1_mean.idxmax(), "param"])
    ridge = logreg(best_c_ridge, 0.0).fit(Xtr, ytr)
    evaluate("Ridge L2 (C=%g)" % best_c_ridge, ridge, Xte, yte, rows, scores)

    lasso_cv = cv_grid(
        lambda c: logreg(c, 1.0, solver="liblinear"), Xtr, ytr, C_GRID,
        extra=lambda c: {"nonzero": int(np.sum(logreg(c, 1.0, solver="liblinear").fit(Xtr, ytr).coef_ != 0))},
    )
    lasso_cv.to_csv(D.RESULTS / "01_lasso_cv.csv", index=False)
    best_c_lasso = float(lasso_cv.loc[lasso_cv.cv_f1_mean.idxmax(), "param"])
    lasso = logreg(best_c_lasso, 1.0, solver="liblinear").fit(Xtr, ytr)
    extras["lasso_nonzero"] = int(np.sum(lasso.coef_ != 0))
    evaluate("Lasso L1 (C=%g)" % best_c_lasso, lasso, Xte, yte, rows, scores)

    # coefficient paths
    path_c = np.logspace(-3, 2, 16)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for a, l1, title in [(ax[0], 0.0, "Ridge (L2)"), (ax[1], 1.0, "Lasso (L1)")]:
        coefs = np.array([logreg(c, l1, solver="liblinear" if l1 else "lbfgs").fit(Xtr, ytr).coef_[0] for c in path_c])
        a.plot(np.log10(path_c), coefs, lw=0.9)
        a.axvline(np.log10(best_c_ridge if l1 == 0 else best_c_lasso), color=RED, ls="--", lw=1)
        a.set_title(f"{title} coefficient path"); a.set_xlabel("log10(C)  (left = stronger penalty)")
    savefig("01_coef_paths.png")

    # ---------------- Problem 3: polynomial features
    log("Problem 3: polynomial features on top-10 correlated features " + str(top10))
    lin10 = logreg(0.001)
    lin10.fit(Xtr[top10], ytr)
    s = lin10.predict_proba(Xte[top10])[:, 1]
    lin10_row = {"model": "Linear LR (top-10)", **at_threshold(yte, s, 0.5), **ranking(yte, s)}
    poly_cv = cv_grid(lambda c: poly_logreg(top10, c), Xtr, ytr, C_GRID)
    poly_cv.to_csv(D.RESULTS / "01_poly_cv.csv", index=False)
    best_c_poly = float(poly_cv.loc[poly_cv.cv_f1_mean.idxmax(), "param"])
    poly = poly_logreg(top10, best_c_poly).fit(Xtr, ytr)
    evaluate("Polynomial LR (C=%g)" % best_c_poly, poly, Xte, yte, rows, scores)
    extras["linear_top10"] = {k: lin10_row[k] for k in ("f1", "recall", "precision", "ap")}

    # ---------------- Problem 4: kNN (30% stratified subsample, as in the report)
    log("Problem 4: kNN on a 30% stratified training subsample")
    Xs, _, ys, _ = train_test_split(Xtr, ytr, train_size=0.3, stratify=ytr, random_state=D.SEED)
    knn_cv = cv_grid(lambda k: KNeighborsClassifier(n_neighbors=k, n_jobs=4), Xs, ys, [1, 3, 5, 7, 9, 15, 21])
    knn_cv.to_csv(D.RESULTS / "01_knn_cv.csv", index=False)
    best_k = int(knn_cv.loc[knn_cv.cv_f1_mean.idxmax(), "param"])
    knn = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1).fit(Xs, ys)
    evaluate(f"kNN (k={best_k})", knn, Xte, yte, rows, scores)
    plt.figure(figsize=(6, 4))
    plt.errorbar(knn_cv.param, knn_cv.cv_f1_mean, knn_cv.cv_f1_std, marker="o", capsize=3)
    plt.axvline(best_k, color=RED, ls="--"); plt.xlabel("k"); plt.ylabel("CV F1"); plt.title("kNN: CV F1 vs k (30% subsample)")
    savefig("01_knn_cv.png")

    # ---------------- Problem 5: k-Means
    log("Problem 5: k-Means")
    km_rows = []
    rng = np.random.default_rng(D.SEED)
    sil_idx = rng.choice(len(Xtr), 10_000, replace=False)
    for k in [2, 4, 6, 8, 10, 12, 15]:
        km = KMeans(n_clusters=k, n_init=10, random_state=D.SEED).fit(Xtr)
        km_rows.append({"K": k, "inertia": km.inertia_,
                        "silhouette": silhouette_score(Xtr.iloc[sil_idx], km.labels_[sil_idx])})
    km_df = pd.DataFrame(km_rows)
    km_df.to_csv(D.RESULTS / "01_kmeans_selection.csv", index=False)
    # The report picked K=8 (its silhouette peak). Silhouette is nearly flat here (0.08-0.11 for every K)
    # and, computed on a 10k sample, can peak elsewhere, so we pin K=8 like the report and record the
    # sample-silhouette choice separately.
    silhouette_K = int(km_df.loc[km_df.silhouette.idxmax(), "K"])
    best_K = 8
    km = KMeans(n_clusters=best_K, n_init=10, random_state=D.SEED).fit(Xtr)
    enr = (pd.DataFrame({"cluster": km.labels_, "fraud": ytr}).groupby("cluster")
           .agg(size=("fraud", "size"), fraud_count=("fraud", "sum")))
    enr["fraud_rate"] = enr.fraud_count / enr["size"]
    enr["enrichment"] = enr.fraud_rate / ytr.mean()
    enr.to_csv(D.RESULTS / "01_kmeans_enrichment.csv")
    hot = enr.enrichment.idxmax()
    extras["kmeans"] = {"K": best_K, "hot_cluster_size": int(enr.loc[hot, "size"]),
                        "hot_cluster_fraud_rate": float(enr.loc[hot, "fraud_rate"]),
                        "hot_cluster_enrichment": float(enr.loc[hot, "enrichment"]),
                        "zero_fraud_clusters": int((enr.fraud_count == 0).sum()),
                        "silhouette_sample_choice": silhouette_K}
    log(f"  K={best_K} (as in the report); hottest cluster: {extras['kmeans']}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(km_df.K, km_df.inertia, "o-"); ax[0].set_title("Elbow"); ax[0].set_xlabel("K")
    ax[1].bar(enr.index.astype(str), enr.enrichment, color=[RED if c == hot else BLUE for c in enr.index])
    ax[1].set_yscale("symlog"); ax[1].set_title(f"Fraud enrichment per cluster (K={best_K})"); ax[1].set_xlabel("cluster")
    savefig("01_kmeans.png")

    onehot = lambda X: pd.concat([X.reset_index(drop=True),
                                  pd.get_dummies(km.predict(X), prefix="km").reindex(columns=[f"km_{i}" for i in range(best_K)], fill_value=0).astype(float)], axis=1)
    ridge_km = logreg(best_c_ridge, 0.0).fit(onehot(Xtr), ytr)
    evaluate(f"Ridge + k-Means (K={best_K})", ridge_km, onehot(Xte), yte, rows, scores)

    # ---------------- Problem 6: PCA
    log("Problem 6: PCA")
    pca_full = PCA().fit(Xtr)
    cvr = np.cumsum(pca_full.explained_variance_ratio_)
    d95, d99 = int(np.searchsorted(cvr, 0.95) + 1), int(np.searchsorted(cvr, 0.99) + 1)
    sweep = []
    for d in [5, 10, 15, 20, d95, d99, 30]:
        p = PCA(n_components=d).fit(Xtr)
        m = logreg(best_c_ridge, 0.0).fit(p.transform(Xtr), ytr)
        s = m.predict_proba(p.transform(Xte))[:, 1]
        sweep.append({"d": d, "cvr": float(cvr[d - 1]), **at_threshold(yte, s, 0.5), **ranking(yte, s)})
        if d == d95:
            rows.append({"model": f"Ridge on PCA (d={d95})", **at_threshold(yte, s, 0.5), **ranking(yte, s)})
            scores[f"Ridge on PCA (d={d95})"] = s
    pd.DataFrame(sweep).drop_duplicates("d").to_csv(D.RESULTS / "01_pca_sweep.csv", index=False)
    extras["pca"] = {"d95": d95, "d99": d99}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(range(1, 31), cvr * 100, "o-", ms=3); ax[0].axhline(95, color=RED, ls="--"); ax[0].set_title("Cumulative explained variance (%)")
    sw = pd.DataFrame(sweep).drop_duplicates("d").sort_values("d")
    ax[1].plot(sw.d, sw.f1, "o-"); ax[1].axvline(d95, color=RED, ls="--"); ax[1].set_title("Ridge F1 @0.5 vs PCA dims")
    savefig("01_pca.png")

    # ---------------- Final ranking + figures
    res = pd.DataFrame(rows).sort_values("f1", ascending=False)
    res.to_csv(D.RESULTS / "01_reproduction.csv", index=False)

    n = len(scores)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.2))
    for a, (name, s) in zip(axes, scores.items()):
        ConfusionMatrixDisplay.from_predictions(yte, s >= 0.5, ax=a, colorbar=False, display_labels=["N", "F"])
        a.set_title(name, fontsize=8)
    savefig("01_confusion_matrices.png")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, s in scores.items():
        RocCurveDisplay.from_predictions(yte, s, ax=ax[0], name=name)
        PrecisionRecallDisplay.from_predictions(yte, s, ax=ax[1], name=name)
    ax[0].set_title("ROC (looks similar for everyone)"); ax[1].set_title("Precision-Recall (the real differences)")
    for a in ax:
        a.legend(fontsize=7)
    savefig("01_roc_pr.png")

    # side-by-side with the report
    lines = ["| Model | F1 (report → ours) | Recall | Precision | AP | AUROC |", "|---|---|---|---|---|---|"]
    for name, rep in REPORT.items():
        key = name.split(" (")[0]
        match = res[res.model.str.startswith(key)]
        if match.empty:
            continue
        o = match.iloc[0]
        lines.append(f"| {o.model} | {rep['f1']:.3f} → **{o.f1:.3f}** | {rep['recall']:.3f} → {o.recall:.3f} | "
                     f"{rep['precision']:.3f} → {o.precision:.3f} | {rep['ap']:.3f} → {o.ap:.3f} | {rep['auroc']:.3f} → {o.auroc:.3f} |")
    (D.RESULTS / "01_vs_report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    extras.update({"best_C": {"ridge": best_c_ridge, "lasso": best_c_lasso, "poly": best_c_poly}, "best_k": best_k,
                   "top10": top10, "runtime_s": round(time.perf_counter() - t_start, 1)})
    (D.RESULTS / "01_extras.json").write_text(json.dumps(extras, indent=2), encoding="utf8")
    log("\n".join(lines))
    log(f"done in {extras['runtime_s']}s")


if __name__ == "__main__":
    main()
