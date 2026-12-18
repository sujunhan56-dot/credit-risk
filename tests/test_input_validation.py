"""API numeric-range validation.

Before this, nonsense values (negative duration/amount/age) were
scored as-is: a negative duration falls into the shortest WOE bin and
looks *safer* than a real short loan. The API now rejects them with
422. ``Scorecard.predict_one`` itself stays permissive (library-level
robustness is covered in test_edge_cases.py); validation lives at the
HTTP boundary, shared by /predict, /predict/batch and /report.
"""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

INVALID = [
    {"duration": 0},
    {"duration": -12},
    {"duration": 361},
    {"credit_amount": 0},
    {"credit_amount": -5000},
    {"age": 17},
    {"age": -1},
    {"age": 121},
    {"installment_commitment": 0},
    {"installment_commitment": 5},
    {"residence_since": 0},
    {"residence_since": 9},
    {"existing_credits": -1},
    {"num_dependents": -2},
]


def test_predict_rejects_nonsense_numerics():
    for payload in INVALID:
        r = client.post("/predict", json=payload)
        assert r.status_code == 422, payload


def test_batch_and_report_share_validation():
    r = client.post("/predict/batch",
                    json={"applicants": [{"duration": 24},
                                         {"duration": -1}]})
    assert r.status_code == 422
    r = client.post("/report", json={"age": 3})
    assert r.status_code == 422


def test_boundary_and_typical_values_still_score():
    # edges of the allowed ranges and the README example must pass
    for payload in ({"duration": 1}, {"duration": 360},
                    {"age": 18}, {"age": 120},
                    {"installment_commitment": 1},
                    {"installment_commitment": 4},
                    {"existing_credits": 0}, {"num_dependents": 0},
                    {"checking_status": "<0", "duration": 48,
                     "credit_amount": 12000, "age": 24}):
        r = client.post("/predict", json=payload)
        assert r.status_code == 200, payload
        assert 0.0 < r.json()["prob_default"] < 1.0


def test_readme_example_probability_unchanged():
    r = client.post("/predict", json={"checking_status": "<0",
                                      "duration": 48,
                                      "credit_amount": 12000, "age": 24})
    assert r.status_code == 200
    assert r.json()["prob_default"] == 0.5972
    assert r.json()["score"] == 475.8
