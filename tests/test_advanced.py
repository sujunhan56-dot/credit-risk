"""Advanced-analysis tests: challengers on the shared split, SHAP
additivity, cost-threshold logic/monotonicity, drift report shape,
and the /compare, /thresholds, /monitoring endpoints."""
import pytest
from fastapi.testclient import TestClient

from app.advanced import _cost_at, run
from app.main import app

client = TestClient(app)


@pytest.fixture(scope="module")
def adv():
    return run()


def test_challengers_same_split(adv):
    assert adv["split"] == {"train_n": 700, "test_n": 300}
    for name in ("scorecard_lr", "xgboost", "lightgbm"):
        m = adv["models"][name]["test"]
        assert 0.5 < m["auc"] <= 1.0 and 0 < m["ks"] <= 1.0
        assert m["n"] == 300 and 0 < m["brier"] < 0.5
    for v in adv["cv5_auc"].values():
        assert len(v["folds"]) == 5 and 0.5 < v["mean"] <= 1.0


def test_shap_additivity(adv):
    r = adv["shap"]["riskiest_test_applicant"]
    # base + sum(SHAP) must reconstruct the model margin exactly
    assert r["sum_shap_plus_base"] == pytest.approx(r["model_margin_logodds"], abs=1e-3)
    ranking = adv["shap"]["mean_abs_shap_by_feature"]
    assert set(ranking) == set(adv["features"])
    assert all(v >= 0 for v in ranking.values())


def test_cost_threshold_logic(adv):
    import numpy as np
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.6, 0.4, 0.9])
    c = _cost_at(y, p, 0.5, fn_cost=5)  # FP=1, FN=1 -> cost 5+1
    assert c["total_cost"] == 6.0 and c["approval_rate"] == 0.5
    t = adv["thresholds_scorecard"]["by_cost_ratio"]
    # higher FN cost -> threshold chosen on train must not increase
    thrs = [t[f"fn_fp_{r}_1"]["chosen_on_train_threshold"] for r in (1, 3, 5, 10)]
    assert thrs == sorted(thrs, reverse=True)
    # at official 5:1, cost-chosen threshold beats default 0.5 on test cost
    assert (t["fn_fp_5_1"]["test"]["cost_per_applicant"]
            < t["fn_fp_5_1"]["test_cost_at_0.5"])


def test_drift_report(adv):
    d = adv["drift"]
    assert d["score_psi_train_vs_test"] >= 0
    assert set(d["feature_psi"]) == set(adv["features"])
    for s in d["simulated_scenarios"].values():
        assert s["score_psi_vs_train"] >= 0


def test_advanced_api():
    assert "xgboost" in client.get("/compare").json()["models"]
    assert "scorecard" in client.get("/thresholds").json()
    assert client.get("/monitoring").json()["score_psi_level"] in (
        "stable", "watch", "drift_alert")
