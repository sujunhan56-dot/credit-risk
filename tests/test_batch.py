"""Batch-scoring tests: order preservation, batch == single results,
summary aggregation, and request-size validation."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import Scorecard

client = TestClient(app)

RISKY = {"checking_status": "<0", "duration": 48,
         "credit_amount": 15000, "savings_status": "<100"}
SAFE = {"checking_status": "no checking", "duration": 6,
        "credit_amount": 1000, "savings_status": ">=1000"}


def test_batch_matches_single_and_preserves_order():
    card = Scorecard.load()
    records = [RISKY, SAFE, {}]  # {} -> train-set defaults
    out = card.predict_batch(records)
    assert out["results"] == [card.predict_one(r) for r in records]
    # riskiest first in the input stays first in the output
    probs = [r["prob_default"] for r in out["results"]]
    assert probs[0] > probs[1]


def test_batch_summary_aggregation():
    card = Scorecard.load()
    out = card.predict_batch([RISKY, SAFE, SAFE])
    s = out["summary"]
    assert s["n"] == 3
    assert sum(s["risk_levels"].values()) == 3
    expected_rate = sum(r["decision"] == "approve"
                        for r in out["results"]) / 3
    assert s["approval_rate"] == pytest.approx(expected_rate, abs=1e-4)
    assert s["mean_prob_default"] == pytest.approx(
        sum(r["prob_default"] for r in out["results"]) / 3, abs=1e-4)
    assert s["mean_score"] == pytest.approx(
        sum(r["score"] for r in out["results"]) / 3, abs=0.1)
    # empty batch at the model layer: zeroed summary, no crash
    empty = card.predict_batch([])
    assert empty["results"] == [] and empty["summary"]["n"] == 0


def test_batch_api_validation():
    r = client.post("/predict/batch", json={"applicants": [RISKY, SAFE]})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["n"] == 2 and len(body["results"]) == 2
    single = client.post("/predict", json=RISKY).json()
    assert body["results"][0] == single
    # empty batch, oversized batch and wrong types are all rejected
    assert client.post("/predict/batch",
                       json={"applicants": []}).status_code == 422
    assert client.post("/predict/batch", json={
        "applicants": [{}] * 1001}).status_code == 422
    assert client.post("/predict/batch", json={
        "applicants": [{"duration": "abc"}]}).status_code == 422
