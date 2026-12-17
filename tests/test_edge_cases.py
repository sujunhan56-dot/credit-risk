"""Edge-case tests: PSI properties, threshold monotonicity, boundary
inputs and API validation errors.

These complement test_core.py / test_advanced.py, which cover the main
modelling path. Everything here is deterministic (fixed seeds / fixed
arrays) and none of it retrains the challenger models, so it stays fast.
"""
import math

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.advanced import _cost_at, _psi_level
from app.main import app
from app.model import Scorecard
from app.woe import WOEEncoder, psi, score_from_logit

client = TestClient(app)


def test_psi_identity_and_shift_magnitude():
    """PSI of a distribution against itself is 0; a large mean shift
    must push PSI well past the 0.25 drift-alert line, a tiny shift
    must stay in the stable zone."""
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 2000)
    assert psi(base, base) == 0.0
    assert psi(base, rng.normal(0.1, 1, 2000)) < 0.1
    assert psi(base, rng.normal(1.5, 1, 2000)) > 0.25


def test_psi_level_boundaries():
    """Level cut-offs are <0.1 stable, 0.1-0.25 watch, >=0.25 alert;
    the boundary values themselves fall in the stricter bucket."""
    assert _psi_level(0.0) == "stable"
    assert _psi_level(0.0999) == "stable"
    assert _psi_level(0.1) == "watch"
    assert _psi_level(0.2499) == "watch"
    assert _psi_level(0.25) == "drift_alert"


def test_cost_threshold_monotonicity():
    """Raising the reject threshold can only approve more applicants
    and can only lose bad-client recall (never the reverse)."""
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.2, 0.6, 0.4, 0.7, 0.95])
    rows = [_cost_at(y, p, t, fn_cost=5)
            for t in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01)]
    approvals = [r["approval_rate"] for r in rows]
    recalls = [r["recall_bad"] for r in rows]
    assert approvals == sorted(approvals)          # non-decreasing
    assert recalls == sorted(recalls, reverse=True)  # non-increasing
    assert approvals[0] == 0.0 and recalls[0] == 1.0   # reject everyone
    assert approvals[-1] == 1.0 and recalls[-1] == 0.0  # approve everyone


def test_numeric_bin_boundaries_clamp_to_edge_bins():
    """Values far outside the training range fall into the first/last
    bin instead of erroring or producing NaN WOE."""
    x = np.arange(100, dtype=float)
    X = pd.DataFrame({"x": x})
    y = pd.Series((x >= 50).astype(int))  # high x = bad, so WOE decreases
    enc = WOEEncoder(max_bins=5).fit(X, y)
    bins = enc.features["x"].bins
    out = enc.transform(pd.DataFrame({"x": [-1e9, 0.0, 99.0, 1e9]}), ["x"])
    vals = out["x"].tolist()
    assert all(math.isfinite(v) for v in vals)
    assert vals[0] == vals[1] == bins["bin0"]["woe"] > 0
    assert vals[2] == vals[3] == bins["bin4"]["woe"] < 0


def test_predict_boundary_and_unseen_inputs():
    """Extreme / unseen / missing inputs still yield a valid
    probability and a finite score (defaults + edge bins + neutral
    WOE), never an exception or NaN."""
    card = Scorecard.load()
    records = [
        {},  # everything missing -> train-set defaults
        {"duration": 0, "credit_amount": 0, "age": 18},
        {"duration": 10000, "credit_amount": 10**9, "age": 120},
        {"duration": -5, "age": -1},  # nonsensical but must not crash
        {"checking_status": "???unseen-category"},
    ]
    for rec in records:
        pred = card.predict_one(rec)
        assert 0.0 < pred["prob_default"] < 1.0
        assert math.isfinite(pred["score"])
        assert len(pred["contributions"]) == len(card.a["features"])
        assert pred["decision"] in ("approve", "reject")
        assert pred["risk_level"] in ("low", "medium", "high")


def test_score_strictly_decreasing_in_logit():
    """Higher default log-odds must always mean a lower score."""
    scores = [score_from_logit(v) for v in (-4.0, -2.0, 0.0, 2.0, 4.0)]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)  # strictly, no ties


def test_api_rejects_invalid_input():
    """Wrong types / malformed JSON -> 422, unknown route -> 404,
    while an empty JSON object is valid (all defaults)."""
    r = client.post("/predict", json={"duration": "abc"})
    assert r.status_code == 422
    r = client.post("/predict", content="{not json",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert client.get("/no-such-route").status_code == 404
    r = client.post("/predict", json={})
    assert r.status_code == 200
    assert 0.0 < r.json()["prob_default"] < 1.0
