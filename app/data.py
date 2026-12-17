"""Dataset: UCI German Credit (OpenML 'credit-g'), real public data.

1000 applicants, 20 features, target good/bad (700/300).
Cached to data/german_credit.csv on first download so reruns work offline.
If the download fails entirely, falls back to a clearly-labelled synthetic
dataset with the same schema shape (never silently passed off as real).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "german_credit.csv"
TARGET = "bad"  # 1 = default / bad


def load_dataset() -> tuple[pd.DataFrame, pd.Series, str]:
    """Return (X, y, source_label).

    Preference order: cached CSV -> OpenML download (then cached)
    -> synthetic fallback. ``source_label`` always says which one
    was used, and the synthetic path is labelled SYNTHETIC so it
    can never be mistaken for the real dataset. ``y`` is 1 = bad.
    """
    if CACHE.exists():
        df = pd.read_csv(CACHE)
        source = "UCI German Credit via OpenML credit-g (cached CSV)"
    else:
        try:
            from sklearn.datasets import fetch_openml

            raw = fetch_openml("credit-g", version=1, as_frame=True).frame
            df = raw.copy()
            df[TARGET] = (df.pop("class").astype(str) == "bad").astype(int)
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(CACHE, index=False)
            source = "UCI German Credit via OpenML credit-g (downloaded)"
        except Exception:
            df = _synthetic()
            source = "SYNTHETIC fallback (download failed) - not real data"
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET])
    return X, y, source


def _synthetic(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Last-resort synthetic stand-in (download failed, no cache).

    Only 4 features with a hand-set logit, so the pipeline still
    runs end to end; metrics from this data mean nothing and the
    caller labels the source SYNTHETIC.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 75, n)
    duration = rng.choice([6, 12, 18, 24, 36, 48], n)
    amount = rng.integers(500, 15000, n)
    checking = rng.choice(["<0", "0<=X<200", ">=200", "no checking"], n,
                           p=[0.27, 0.27, 0.06, 0.40])
    logit = (-1.2 + 0.02 * duration + amount / 20000
             + np.where(checking == "<0", 0.9, 0)
             + np.where(checking == "no checking", -0.7, 0)
             - 0.01 * (age - 35))
    p = 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "checking_status": checking, "duration": duration,
        "credit_amount": amount, "age": age,
        TARGET: (rng.random(n) < p).astype(int),
    })
