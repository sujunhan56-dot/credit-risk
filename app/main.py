"""FastAPI service for the credit-risk scorecard.

Run: .venv/bin/uvicorn app.main:app --port 8001

Endpoints: GET /health, /model/info, /metrics, /compare,
/thresholds, /monitoring; POST /predict, /report. The scorecard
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
    """All fields optional; missing ones fall back to train-set defaults."""
    checking_status: str | None = Field(None, examples=["<0"])
    duration: float | None = Field(None, examples=[24])
    credit_history: str | None = None
    purpose: str | None = None
    credit_amount: float | None = Field(None, examples=[5000])
    savings_status: str | None = None
    employment: str | None = None
    installment_commitment: float | None = None
    personal_status: str | None = None
    other_parties: str | None = None
    residence_since: float | None = None
    property_magnitude: str | None = None
    age: float | None = Field(None, examples=[35])
    other_payment_plans: str | None = None
    housing: str | None = None
    existing_credits: float | None = None
    job: str | None = None
    num_dependents: float | None = None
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
