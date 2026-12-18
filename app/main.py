"""FastAPI service for the credit-risk scorecard.

Run: .venv/bin/uvicorn app.main:app --port 8001

Endpoints: GET /health, /model/info, /metrics, /compare,
/thresholds, /monitoring; POST /predict, /predict/batch, /report.
The scorecard
artifact is loaded once at import (training first if missing);
the advanced-analysis artifact is loaded lazily per request.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .model import Scorecard
from .report import llm_report

app = FastAPI(title="Credit Risk Scorecard", version="1.1")
card = Scorecard.load()
_ADVANCED = Path(__file__).resolve().parent.parent / "artifacts" / "advanced.json"


def _advanced() -> dict:
    """Load artifacts/advanced.json, running the challenger /
    threshold / drift analysis first if it does not exist yet.
    Read from disk on each call so a retrain is picked up without
    restarting the service."""
    if not _ADVANCED.exists():
        from .advanced import run
        return run()
    return json.loads(_ADVANCED.read_text())


class Applicant(BaseModel):
    """All fields optional; missing ones fall back to train-set defaults.

    Numeric fields carry sanity ranges: without them a negative
    duration/amount would fall into the lowest WOE bin and be scored
    as if it were a short, small loan. Nonsense values are rejected
    with 422 instead of silently producing a probability. Ranges are
    deliberately wider than the training data (duration 4-72 months,
    age 19-75) so plausible applicants are never turned away;
    installment_commitment / residence_since are 1-4 category codes
    in the source data.
    """
    checking_status: str | None = Field(None, examples=["<0"])
    duration: float | None = Field(
        None, gt=0, le=360, allow_inf_nan=False, examples=[24])
    credit_history: str | None = None
    purpose: str | None = None
    credit_amount: float | None = Field(
        None, gt=0, allow_inf_nan=False, examples=[5000])
    savings_status: str | None = None
    employment: str | None = None
    installment_commitment: float | None = Field(
        None, ge=1, le=4, allow_inf_nan=False)
    personal_status: str | None = None
    other_parties: str | None = None
    residence_since: float | None = Field(
        None, ge=1, le=4, allow_inf_nan=False)
    property_magnitude: str | None = None
    age: float | None = Field(
        None, ge=18, le=120, allow_inf_nan=False, examples=[35])
    other_payment_plans: str | None = None
    housing: str | None = None
    existing_credits: float | None = Field(
        None, ge=0, le=50, allow_inf_nan=False)
    job: str | None = None
    num_dependents: float | None = Field(
        None, ge=0, le=20, allow_inf_nan=False)
    own_telephone: str | None = None
    foreign_worker: str | None = None


@app.get("/health")
def health():
    """Liveness probe; also reports how many features are in use."""
    return {"status": "ok", "features": len(card.a["features"])}


@app.get("/model/info")
def model_info():
    """Data source, selected features, full IV table and the
    score-scaling parameters (base score / odds / PDO)."""
    return {"source": card.a["source"], "features": card.a["features"],
            "feature_iv": card.a["all_feature_iv"],
            "scaling": card.a["scaling"]}


@app.get("/metrics")
def metrics():
    """Train/test metrics stored in the artifact at train time
    (AUC, Gini, KS, 0.5-threshold metrics, score PSI)."""
    return card.a["metrics"]


@app.post("/predict")
def predict(applicant: Applicant):
    """Score one applicant: default probability, scorecard points,
    decision, risk level and per-feature contributions."""
    return card.predict_one(applicant.model_dump(exclude_none=True))


class BatchRequest(BaseModel):
    """1..1000 applicants per call; larger portfolios should page."""
    applicants: list[Applicant] = Field(..., min_length=1, max_length=1000)


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    """Score many applicants in one call, results in input order,
    plus a portfolio summary (approval rate, mean probability /
    score, risk-level counts). Each result matches /predict."""
    return card.predict_batch(
        [a.model_dump(exclude_none=True) for a in req.applicants])


@app.post("/report")
def report(applicant: Applicant):
    """Same as /predict plus a Chinese explainable report
    (LLM-polished if a key is configured, template otherwise)."""
    pred = card.predict_one(applicant.model_dump(exclude_none=True))
    text, generator = llm_report(pred)
    return {**pred, "report": text, "report_generator": generator}


@app.get("/compare")
def compare():
    """Scorecard vs XGBoost/LightGBM challengers + 5-fold CV + SHAP."""
    a = _advanced()
    return {"models": a["models"], "cv5_auc": a["cv5_auc"], "shap": a["shap"]}


@app.get("/thresholds")
def thresholds():
    """Cost-sensitive threshold analysis (chosen on train, costed on test)."""
    a = _advanced()
    return {"scorecard": a["thresholds_scorecard"],
            "xgboost": a["thresholds_xgboost"]}


@app.get("/monitoring")
def monitoring():
    """Score/feature PSI drift report incl. simulated scenarios."""
    return _advanced()["drift"]
