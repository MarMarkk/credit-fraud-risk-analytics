"""Loading and splitting the ULB credit card fraud dataset (Kaggle `mlg-ulb/creditcardfraud`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "creditcard.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time", *V_COLS, "Amount"]
TARGET = "Class"
SEED = 42


def load() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python scripts/download_data.py` first."
        )
    df = pd.read_csv(DATA_PATH)
    assert df.shape == (284_807, 31), df.shape
    assert int(df[TARGET].sum()) == 492
    return df


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    amount_train: np.ndarray  # raw dollar amounts (before scaling), for cost analysis
    amount_test: np.ndarray
    time_train: np.ndarray
    time_test: np.ndarray


def _scale_time_amount(train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """Standardize Time and Amount (V1-V28 are already PCA outputs). Fit on train only."""
    cols = ["Time", "Amount"]
    scaler = StandardScaler().fit(train[cols])
    out = []
    for frame in (train, *others):
        f = frame.copy()
        f[cols] = scaler.transform(frame[cols])
        out.append(f)
    return out


def random_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED) -> Split:
    """Stratified 80/20 split, as in the original report."""
    tr, te = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    Xtr, Xte = _scale_time_amount(tr[FEATURES], te[FEATURES])
    return Split(
        Xtr, Xte,
        tr[TARGET].to_numpy(), te[TARGET].to_numpy(),
        tr["Amount"].to_numpy(), te["Amount"].to_numpy(),
        tr["Time"].to_numpy(), te["Time"].to_numpy(),
    )


@dataclass
class TemporalSplit:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    amount_test: np.ndarray
    cut_hours: tuple[float, float]


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> TemporalSplit:
    """Out-of-time split: train on the earliest transactions, tune on the next block, test on the
    latest. This is how a deployed model is actually used (it never sees the future)."""
    d = df.sort_values("Time", kind="stable")
    n = len(d)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    tr, va, te = d.iloc[:a], d.iloc[a:b], d.iloc[b:]
    Xtr, Xva, Xte = _scale_time_amount(tr[FEATURES], va[FEATURES], te[FEATURES])
    return TemporalSplit(
        Xtr, Xva, Xte,
        tr[TARGET].to_numpy(), va[TARGET].to_numpy(), te[TARGET].to_numpy(),
        te["Amount"].to_numpy(),
        (float(va["Time"].iloc[0]) / 3600, float(te["Time"].iloc[0]) / 3600),
    )


def ensure_dirs() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
