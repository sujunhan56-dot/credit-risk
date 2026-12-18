"""Scorecard training: WOE features -> logistic regression -> points.

Everything needed for inference is exported to artifacts/model.json
(WOE tables + coefficients + metrics), so the API needs no pickle and
every number in a prediction can be traced back to a bin.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from .data import load_dataset
from .woe import WOEEncoder, ks_statistic, psi, score_from_logit

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "artifacts" / "model.json"
IV_THRESHOLD = 0.02
# sensitive attributes excluded on compliance/fairness grounds even if IV passes
EXCLUDED = {"foreign_worker", "personal_status"}
BASE_SCORE, BASE_ODDS, PDO = 600.0, 50.0, 20.0


def _metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    """Discrimination + 0.5-threshold metrics for one split.

    AUC/Gini/KS are threshold-free; accuracy/precision/recall/F1
    and the confusion matrix use the default 0.5 cut (cost-based
    threshold choice lives in app/advanced.py). Values rounded
    to 4 decimals for the JSON artifact / README table.
    """
    pred = (prob >= 0.5).astype(int)
    auc = float(roc_auc_score(y, prob))
    return {
        "auc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks": round(ks_statistic(y, prob), 4),
        "accuracy@0.5": round(float(accuracy_score(y, pred)), 4),
        "precision@0.5": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall@0.5": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1@0.5": round(float(f1_score(y, pred, zero_division=0)), 4),
        "confusion@0.5": confusion_matrix(y, pred).tolist(),  # [[TN,FP],[FN,TP]]
        "bad_rate": round(float(y.mean()), 4),
        "n": int(len(y)),
    }


def train(seed: int = 42) -> dict:
    """Train the scorecard and write artifacts/model.json.

    Stratified 700/300 split; WOE bins and IV fitted on train only;
    features kept when IV >= IV_THRESHOLD and not in EXCLUDED
    (sensitive attributes); logistic regression on WOE features;
    per-bin points derived so base_points + sum(points) equals
    the PDO-scaled total score. Returns the artifact dict.
    """
    X, y, source = load_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y)

    enc = WOEEncoder(max_bins=5).fit(X_tr, y_tr)  # bins/IV on train only
    iv = enc.iv_table()
    selected = [f for f in iv[iv["iv"] >= IV_THRESHOLD]["feature"]
                if f not in EXCLUDED]

    Z_tr = enc.transform(X_tr, selected)
    Z_te = enc.transform(X_te, selected)
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(Z_tr, y_tr)

    prob_tr = clf.predict_proba(Z_tr)[:, 1]
    prob_te = clf.predict_proba(Z_te)[:, 1]
    factor = PDO / math.log(2)
    offset = BASE_SCORE - factor * math.log(BASE_ODDS)
    intercept = float(clf.intercept_[0])
    coef = {f: float(c) for f, c in zip(selected, clf.coef_[0])}

    # per-feature scorecard points: points = -(coef*woe)*factor, intercept
    # split evenly so sum(points) + base_points == total score exactly.
    base_points = offset - factor * intercept
    scorecard = {}
    for f in selected:
        scorecard[f] = {
            label: round(-coef[f] * b["woe"] * factor, 2)
            for label, b in enc.features[f].bins.items()
        }

    artifact = {
        "source": source,
        "features": selected,
        "all_feature_iv": iv.to_dict("records"),
        "woe": {f: enc.to_dict()[f] for f in selected},
        "coef": coef,
        "intercept": intercept,
        "scaling": {"base_score": BASE_SCORE, "base_odds": BASE_ODDS,
                    "pdo": PDO, "factor": factor, "offset": offset,
                    "base_points": base_points},
        "scorecard_points": scorecard,
        "metrics": {
            "train": _metrics(y_tr.values, prob_tr),
            "test": _metrics(y_te.values, prob_te),
            "psi_train_vs_test_score": round(psi(prob_tr, prob_te), 4),
        },
        "feature_defaults": {
            f: (float(X_tr[f].median()) if pd.api.types.is_numeric_dtype(X_tr[f])
                else str(X_tr[f].mode()[0]))
            for f in selected
        },
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(artifact, indent=2, ensure_ascii=False))
    return artifact


class Scorecard:
    """Inference from artifacts/model.json with per-feature explanation."""

    def __init__(self, artifact: dict):
        """Wrap a parsed model.json artifact; rebuilds the WOE
        encoder from its stored bin tables."""
        self.a = artifact
        self.enc = WOEEncoder.from_dict(artifact["woe"])

    @classmethod
    def load(cls) -> "Scorecard":
        """Load artifacts/model.json, training first if it is
        missing (so a fresh checkout can serve immediately)."""
        if not ARTIFACT.exists():
            train()
        return cls(json.loads(ARTIFACT.read_text()))

    def predict_one(self, record: dict) -> dict:
        """Score one applicant dict -> probability / score / decision
        plus per-feature contributions (riskiest first).

        Missing features fall back to train-set defaults (median /
        mode stored in the artifact); unseen categories get neutral
        WOE. ``decision`` uses the 0.5 cut, ``risk_level`` splits at
        0.3 / 0.5. Points are exact: base_points + sum(points)
        reproduces ``score`` up to rounding.
        """
        feats = self.a["features"]
        row = {f: record.get(f, self.a["feature_defaults"][f]) for f in feats}
        X = pd.DataFrame([row])
        Z = self.enc.transform(X, feats)
        factor = self.a["scaling"]["factor"]
        logit = self.a["intercept"]
        contributions = []
        for f in feats:
            woe = float(Z[f].iloc[0])
            logit += self.a["coef"][f] * woe
            contributions.append({
                "feature": f, "value": row[f], "woe": round(woe, 4),
                "coef": round(self.a["coef"][f], 4),
                "points": round(-self.a["coef"][f] * woe * factor, 2),
            })
        prob_bad = 1 / (1 + math.exp(-logit))
        score = score_from_logit(logit, BASE_SCORE, BASE_ODDS, PDO)
        contributions.sort(key=lambda c: c["points"])  # riskiest first
        return {
            "prob_default": round(prob_bad, 4),
            "score": round(score, 1),
            "decision": "reject" if prob_bad >= 0.5 else "approve",
            "risk_level": ("high" if prob_bad >= 0.5 else
                           "medium" if prob_bad >= 0.3 else "low"),
            "contributions": contributions,
        }

    def predict_batch(self, records: list[dict]) -> dict:
        """Score a list of applicant dicts, preserving input order.

        Each result is exactly what ``predict_one`` returns for that
        record (batch and single scoring can never diverge); the
        summary aggregates approval rate, mean probability / score
        and the risk-level distribution for portfolio-level checks.
        An empty list yields an empty result set and a zeroed summary
        (the API layer rejects empty batches before reaching here).
        """
        results = [self.predict_one(r) for r in records]
        n = len(results)
        levels = {"low": 0, "medium": 0, "high": 0}
        for r in results:
            levels[r["risk_level"]] += 1
        summary = {
            "n": n,
            "approval_rate": (round(sum(r["decision"] == "approve"
                                        for r in results) / n, 4)
                              if n else 0.0),
            "mean_prob_default": (round(sum(r["prob_default"]
                                            for r in results) / n, 4)
                                  if n else 0.0),
            "mean_score": (round(sum(r["score"] for r in results) / n, 1)
                           if n else 0.0),
            "risk_levels": levels,
        }
        return {"results": results, "summary": summary}
