"""Hand-written WOE (Weight of Evidence) binning + IV (Information Value).

WOE for a bin = ln( P(bin | good) / P(bin | bad) )
  - WOE > 0 : bin is safer than average (more good than bad, relatively)
  - WOE < 0 : bin is riskier than average
IV of a feature = sum over bins of (P(bin|good) - P(bin|bad)) * WOE
  - IV < 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, > 0.3 strong
    (rule of thumb; >0.5 on real data usually means leakage)

Laplace smoothing (+0.5 per bin) avoids ln(0) when a bin has no bad/good.
Numeric features: quantile bins (edges fitted on TRAIN only, no leakage).
Categorical features: one bin per category; unseen categories -> WOE 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FeatureBins:
    """Fitted binning for one feature.

    ``edges`` holds the inner quantile cut points for numeric
    features (empty for categorical ones); ``bins`` maps each bin
    label to its WOE value plus train count / bad count / bad rate,
    which is what makes every score traceable to a historical
    bad rate. ``iv`` is the feature's total Information Value.
    """

    name: str
    kind: str  # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)  # numeric bin edges (inner)
    # bin label -> {"woe": float, "count": int, "bad": int, "bad_rate": float}
    bins: dict[str, dict] = field(default_factory=dict)
    iv: float = 0.0


def _woe_iv(counts_good: np.ndarray, counts_bad: np.ndarray) -> tuple[np.ndarray, float]:
    """Core WOE/IV math with Laplace smoothing. Hand-written, no library."""
    g = counts_good.astype(float) + 0.5
    b = counts_bad.astype(float) + 0.5
    p_good = g / g.sum()
    p_bad = b / b.sum()
    woe = np.log(p_good / p_bad)
    iv = float(np.sum((p_good - p_bad) * woe))
    return woe, iv


class WOEEncoder:
    """Fit WOE bins per feature on train data, transform to WOE.

    Numeric features with more than ``max_bins`` distinct values get
    quantile bins; everything else is treated as categorical (one
    bin per category, categories below ``min_bin_frac`` of the
    train rows merged into ``__other__``). Unseen categories at
    transform time map to ``__other__`` if present, else WOE 0
    (neutral: no evidence either way).
    """

    def __init__(self, max_bins: int = 5, min_bin_frac: float = 0.05):
        """``max_bins`` caps numeric quantile bins; categorical bins
        below ``min_bin_frac`` of train rows merge into ``__other__``."""
        self.max_bins = max_bins
        self.min_bin_frac = min_bin_frac
        self.features: dict[str, FeatureBins] = {}

    # ---- bin assignment -------------------------------------------------
    def _numeric_labels(self, s: pd.Series, edges: list[float]) -> pd.Series:
        """Assign each value to ``bin{i}`` by the fitted edges.

        ``searchsorted(..., side='right')`` puts a value exactly on
        an edge into the higher bin, and values outside the train
        range clamp into the first/last bin (no out-of-range error).
        """
        idx = np.searchsorted(edges, s.astype(float).values, side="right")
        return pd.Series([f"bin{i}" for i in idx], index=s.index)

    def _labels(self, fb: FeatureBins, s: pd.Series) -> pd.Series:
        """Bin labels for a column: quantile bins if numeric, else
        the category strings themselves."""
        if fb.kind == "numeric":
            return self._numeric_labels(s, fb.edges)
        return s.astype(str)

    # ---- fit ------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WOEEncoder":
        """Fit bins/WOE/IV for every column of ``X``.

        Must be called on the training split only: bin edges and
        WOE values are statistics of the target, so fitting them
        on test data would leak the answer into the features.
        """
        y = np.asarray(y).astype(int)
        for col in X.columns:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > self.max_bins:
                # quantile edges from train only; drop duplicates
                qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
                edges = sorted(set(float(np.quantile(s.astype(float), q)) for q in qs))
                fb = FeatureBins(name=col, kind="numeric", edges=edges)
            else:
                fb = FeatureBins(name=col, kind="categorical")
            labels = self._labels(fb, s)
            table = pd.DataFrame({"bin": labels.values, "y": y})
            agg = table.groupby("bin")["y"].agg(["count", "sum"])
            # merge tiny categorical bins into __other__ to keep WOE stable
            if fb.kind == "categorical":
                tiny = agg[agg["count"] < self.min_bin_frac * len(y)].index
                if len(tiny) and len(tiny) < len(agg):
                    labels = labels.where(~labels.isin(tiny), "__other__")
                    table = pd.DataFrame({"bin": labels.values, "y": y})
                    agg = table.groupby("bin")["y"].agg(["count", "sum"])
            bad = agg["sum"].values.astype(float)
            good = agg["count"].values.astype(float) - bad
            woe, iv = _woe_iv(good, bad)
            fb.iv = iv
            for (label, row), w in zip(agg.iterrows(), woe):
                fb.bins[str(label)] = {
                    "woe": float(w),
                    "count": int(row["count"]),
                    "bad": int(row["sum"]),
                    "bad_rate": float(row["sum"] / row["count"]),
                }
            self.features[col] = fb
        return self

    # ---- transform ------------------------------------------------------
    def transform(self, X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Replace each requested column by its bin's WOE value.

        Returns a float DataFrame with the same index as ``X``;
        unseen categories get the ``__other__`` WOE if that bin
        exists, otherwise neutral 0.0.
        """
        out = {}
        for col in columns:
            fb = self.features[col]
            labels = self._labels(fb, X[col])
            # unseen category / merged tiny bin -> neutral WOE 0
            out[col] = labels.map(
                lambda v, fb=fb: fb.bins.get(str(v), fb.bins.get("__other__", {"woe": 0.0}))["woe"]
            ).astype(float)
        return pd.DataFrame(out, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        """Per-feature IV ranking (descending), for variable
        screening: feature / kind / iv / n_bins."""
        rows = [
            {"feature": fb.name, "kind": fb.kind, "iv": fb.iv, "n_bins": len(fb.bins)}
            for fb in self.features.values()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    # ---- (de)serialisation: plain JSON, no pickle -----------------------
    def to_dict(self) -> dict:
        """Serialise the fitted bins to plain JSON-able dicts
        (the model artifact stores this instead of a pickle)."""
        return {
            name: {"kind": fb.kind, "edges": fb.edges, "bins": fb.bins, "iv": fb.iv}
            for name, fb in self.features.items()
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WOEEncoder":
        """Rebuild an encoder from ``to_dict`` output (inference)."""
        enc = cls()
        for name, v in d.items():
            enc.features[name] = FeatureBins(
                name=name, kind=v["kind"], edges=v["edges"], bins=v["bins"], iv=v["iv"]
            )
        return enc


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """KS = max(TPR - FPR) over thresholds. Hand-written."""
    order = np.argsort(-y_score)
    y = np.asarray(y_true)[order]
    n_bad, n_good = y.sum(), len(y) - y.sum()
    tpr = np.cumsum(y) / n_bad
    fpr = np.cumsum(1 - y) / n_good
    return float(np.max(tpr - fpr))


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two distributions.

    Bins are deciles of ``expected`` (the reference, usually train);
    PSI = sum((a - e) * ln(a / e)) over bins, with a 1e-4 floor so
    empty bins stay finite. Rule of thumb: <0.1 stable,
    0.1-0.25 watch, >0.25 drift alert. PSI(expected, expected) = 0.
    """
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=edges)[0] / len(expected) + 1e-4
    a = np.histogram(actual, bins=edges)[0] / len(actual) + 1e-4
    return float(np.sum((a - e) * np.log(a / e)))


def score_from_logit(logit: float, base_score: float = 600.0,
                     base_odds: float = 50.0, pdo: float = 20.0) -> float:
    """Scorecard scaling: score doubles odds every PDO points.

    logit here = ln(P(bad)/P(good)). At odds good:bad = base_odds,
    score = base_score. Higher score = safer.
    """
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    return offset - factor * logit
