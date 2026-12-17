"""Core tests: WOE/IV direction, unseen categories, KS, PDO score
scaling, scorecard points summing to the total score, risky-vs-safe
ordering, and the main API endpoints."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import Scorecard
from app.woe import WOEEncoder, ks_statistic, score_from_logit

client = TestClient(app)


def test_woe_iv_direction():
    # category "safe" mostly good -> WOE>0; "risky" mostly bad -> WOE<0
    X = pd.DataFrame({"f": ["safe"] * 90 + ["risky"] * 90})
    y = pd.Series([0] * 80 + [1] * 10 + [0] * 30 + [1] * 60)
    enc = WOEEncoder().fit(X, y)
    assert enc.features["f"].bins["safe"]["woe"] > 0
    assert enc.features["f"].bins["risky"]["woe"] < 0
    assert enc.features["f"].iv > 0.3


def test_woe_unseen_category_is_neutral():
    X = pd.DataFrame({"f": ["a", "b"] * 50})
    y = pd.Series([0, 1] * 50)
    enc = WOEEncoder().fit(X, y)
    out = enc.transform(pd.DataFrame({"f": ["never-seen"]}), ["f"])
    assert out["f"].iloc[0] == 0.0


def test_ks_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ks_statistic(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.0


def test_score_scaling_pdo():
    # odds good:bad = 50 -> 600; doubling odds (logit -ln2) -> +20 points
    import math
    assert score_from_logit(-math.log(50)) == pytest.approx(600.0)
    assert score_from_logit(-math.log(100)) == pytest.approx(620.0)


def test_scorecard_points_sum_to_score():
    card = Scorecard.load()
    pred = card.predict_one({"checking_status": "<0", "duration": 48,
                             "credit_amount": 12000, "age": 24})
    total = card.a["scaling"]["base_points"] + sum(
        c["points"] for c in pred["contributions"])
    assert total == pytest.approx(pred["score"], abs=0.2)
    assert 0 < pred["prob_default"] < 1


def test_risky_applicant_scores_lower():
    card = Scorecard.load()
    risky = card.predict_one({"checking_status": "<0", "duration": 48,
                              "credit_amount": 15000, "savings_status": "<100"})
    safe = card.predict_one({"checking_status": "no checking", "duration": 6,
                             "credit_amount": 1000, "savings_status": ">=1000"})
    assert risky["prob_default"] > safe["prob_default"]
    assert risky["score"] < safe["score"]


def test_api_endpoints():
    assert client.get("/health").json()["status"] == "ok"
    m = client.get("/metrics").json()
    assert 0.5 < m["test"]["auc"] <= 1.0 and 0 < m["test"]["ks"] <= 1.0
    r = client.post("/report", json={"checking_status": "<0", "duration": 36})
    body = r.json()
    assert body["report"] and body["report_generator"] in ("template", "llm")
    assert body["contributions"]
