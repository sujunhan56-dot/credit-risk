"""Challenger models, SHAP explanation, cost-sensitive thresholds, drift.

Design choices:
- Same stratified split (seed=42, 700/300) and same 13 IV-selected,
  compliance-filtered features as the scorecard -> apples-to-apples.
- Challengers (XGBoost / LightGBM) get raw features: numeric as-is,
  categorical one-hot fitted on TRAIN only. The scorecard gets WOE.
- Thresholds are chosen on TRAIN (or by cost ratio), never on test;
  test is only used to report what that threshold would have cost.
- Cost matrix: German Credit's official cost matrix is FN:FP = 5:1
  (approving a bad client costs 5x rejecting a good one). Sensitivity
  over ratios 1/3/5/10 is reported too.
- Drift: score PSI + per-feature PSI (CSI) train-vs-test, plus two
  simulated drift scenarios so the monitoring logic is demonstrable
  even though this static dataset has no real time axis.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import load_dataset
from .model import EXCLUDED, IV_THRESHOLD, _metrics
from .woe import WOEEncoder, ks_statistic, psi

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "artifacts" / "advanced.json"
DRIFT_MD = ROOT / "artifacts" / "drift_report.md"
SEED = 42


# ---------------------------------------------------------------- helpers
def _split():
    """Reproduce the scorecard's exact split and feature selection
    (seed=42, stratified 700/300, IV>=0.02 minus sensitive attrs)
    so challenger numbers are directly comparable to it.
    """
    X, y, source = load_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y)
    enc = WOEEncoder(max_bins=5).fit(X_tr, y_tr)
    iv = enc.iv_table()
    selected = [f for f in iv[iv["iv"] >= IV_THRESHOLD]["feature"]
                if f not in EXCLUDED]
    return X, y, source, X_tr, X_te, y_tr, y_te, enc, selected


def _full_metrics(y, prob) -> dict:
    """Scorecard metric set plus Brier score and log-loss, which
    also punish badly calibrated probabilities (AUC/KS do not)."""
    m = _metrics(np.asarray(y), np.asarray(prob))
    m["brier"] = round(float(brier_score_loss(y, prob)), 4)
    m["logloss"] = round(float(log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6))), 4)
    return m


def _gbdt_pipeline(X_tr: pd.DataFrame, selected: list[str], kind: str) -> Pipeline:
    """Preprocessing + GBDT pipeline for a challenger model.

    Numeric: median imputation. Categorical: mode imputation +
    one-hot (unknown categories ignored). Imputers/encoder are
    inside the pipeline, so they refit per CV fold. ``kind`` is
    'xgboost' or 'lightgbm'; hyperparameters are deliberately
    small (300 trees, depth 3, lr 0.05) for n=700 train rows.
    """
    num = [c for c in selected if pd.api.types.is_numeric_dtype(X_tr[c])]
    cat = [c for c in selected if c not in num]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    if kind == "xgboost":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                            subsample=0.9, colsample_bytree=0.9,
                            reg_lambda=1.0, eval_metric="logloss",
                            random_state=SEED, n_jobs=2)
    else:
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9,
                             reg_lambda=1.0, random_state=SEED,
                             n_jobs=2, verbose=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def _feature_names(pipe: Pipeline, selected, X_tr) -> list[str]:
    """Encoded column names after preprocessing (numeric columns
    first, then one-hot columns), aligned with SHAP value columns
    so one-hot SHAP can be summed back per original feature."""
    num = [c for c in selected if pd.api.types.is_numeric_dtype(X_tr[c])]
    cat = [c for c in selected if c not in num]
    oh = pipe.named_steps["pre"].named_transformers_["cat"].named_steps["oh"]
    return num + list(oh.get_feature_names_out(cat))


# ------------------------------------------------------------------- CV
def _cv_auc(X, y, selected, enc_full) -> dict:
    """5-fold CV AUC (mean+-std). Scorecard refits WOE inside each fold
    (no leakage); challengers refit one-hot inside each fold."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    out = {"scorecard_lr": [], "xgboost": [], "lightgbm": []}
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        enc = WOEEncoder(max_bins=5).fit(X_tr, y_tr)
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(enc.transform(X_tr, selected), y_tr)
        out["scorecard_lr"].append(
            roc_auc_score(y_va, lr.predict_proba(enc.transform(X_va, selected))[:, 1]))
        for kind in ("xgboost", "lightgbm"):
            pipe = _gbdt_pipeline(X_tr, selected, kind)
            pipe.fit(X_tr[selected], y_tr)
            out[kind].append(
                roc_auc_score(y_va, pipe.predict_proba(X_va[selected])[:, 1]))
    return {k: {"mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v)), 4),
                "folds": [round(float(a), 4) for a in v]}
            for k, v in out.items()}


# ------------------------------------------------------------- thresholds
def _cost_at(y, prob, thr, fn_cost, fp_cost=1.0) -> dict:
    """Confusion/cost accounting at one reject threshold.

    ``prob >= thr`` means reject-as-bad. FN (approved bad client)
    costs ``fn_cost``, FP (rejected good client) costs ``fp_cost``.
    Also reports approval rate, bad rate among approved and
    bad-client recall - the three numbers a threshold trades off.
    """
    pred = (prob >= thr).astype(int)  # 1 = reject as bad
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    total = fn * fn_cost + fp * fp_cost
    approved = tn + fn
    return {
        "threshold": round(float(thr), 4),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "approval_rate": round(float(approved / len(y)), 4),
        "bad_rate_approved": round(float(fn / approved), 4) if approved else None,
        "recall_bad": round(float(tp / (tp + fn)), 4) if tp + fn else None,
        "precision_bad": round(float(tp / (tp + fp)), 4) if tp + fp else None,
        "total_cost": float(total),
        "cost_per_applicant": round(float(total / len(y)), 4),
    }


def threshold_analysis(y_tr, p_tr, y_te, p_te) -> dict:
    """Cost-sensitive threshold choice for FN:FP in {1,3,5,10}:1.

    For each ratio the threshold minimising total cost is picked
    on the TRAIN predictions over a 0.05-0.90 grid; the test set
    is only used to report what that threshold would have cost
    (picking it on test would leak). Youden-J / max-F1 / 0.5
    reference points and a descriptive test cost curve included.
    """
    grid = np.round(np.arange(0.05, 0.91, 0.01), 2)
    result = {"cost_matrix_note": "German Credit official FN:FP = 5:1",
              "by_cost_ratio": {}, "reference_points": {}}
    for ratio in (1, 3, 5, 10):
        costs_tr = [_cost_at(y_tr, p_tr, t, ratio)["total_cost"] for t in grid]
        best = float(grid[int(np.argmin(costs_tr))])
        result["by_cost_ratio"][f"fn_fp_{ratio}_1"] = {
            "chosen_on_train_threshold": best,
            "train": _cost_at(y_tr, p_tr, best, ratio),
            "test": _cost_at(y_te, p_te, best, ratio),
            "test_cost_at_0.5": _cost_at(y_te, p_te, 0.5, ratio)["cost_per_applicant"],
        }
    # Youden J and F1 thresholds, also chosen on train
    fpr, tpr, thr = roc_curve(y_tr, p_tr)
    youden = float(thr[int(np.argmax(tpr - fpr))])
    f1s = [f1_score(y_tr, (p_tr >= t).astype(int), zero_division=0) for t in grid]
    f1_thr = float(grid[int(np.argmax(f1s))])
    for name, t in (("youden_train", youden), ("max_f1_train", f1_thr),
                    ("default_0.5", 0.5)):
        result["reference_points"][name] = {
            "threshold": round(t, 4),
            "test_fn_fp_5_1": _cost_at(y_te, p_te, t, 5),
        }
    # cost curve on test at 5:1 for plotting/reporting (descriptive only)
    result["test_cost_curve_fn_fp_5_1"] = [
        {"threshold": float(t),
         "cost_per_applicant": _cost_at(y_te, p_te, t, 5)["cost_per_applicant"],
         "approval_rate": _cost_at(y_te, p_te, t, 5)["approval_rate"]}
        for t in np.round(np.arange(0.1, 0.81, 0.05), 2)]
    return result


# ------------------------------------------------------------------ drift
def _feature_psi(tr: pd.Series, te: pd.Series) -> float:
    """Per-feature PSI (CSI): decile-binned PSI for numeric
    features, category-share PSI for categorical ones. Both use
    a 1e-4 floor so empty bins/categories stay finite."""
    if pd.api.types.is_numeric_dtype(tr) and tr.nunique() > 5:
        return float(psi(tr.astype(float).values, te.astype(float).values))
    cats = sorted(set(tr.astype(str)) | set(te.astype(str)))
    e = np.array([(tr.astype(str) == c).mean() for c in cats]) + 1e-4
    a = np.array([(te.astype(str) == c).mean() for c in cats]) + 1e-4
    return float(np.sum((a - e) * np.log(a / e)))


def _psi_level(v: float) -> str:
    """Map a PSI value to stable (<0.1) / watch (0.1-0.25) /
    drift_alert (>=0.25); boundaries fall in the stricter bucket."""
    return "stable" if v < 0.1 else "watch" if v < 0.25 else "drift_alert"


def drift_analysis(X_tr, X_te, selected, p_tr, p_te, score_fn) -> dict:
    """Score PSI + per-feature PSI (train vs test) and two labelled
    simulated drift scenarios (downturn / channel-mix change)
    scored through ``score_fn``, since this static dataset has no
    real time axis to monitor. Includes the action policy per
    PSI level."""
    feat = {f: round(_feature_psi(X_tr[f], X_te[f]), 4) for f in selected}
    # simulated scenarios on the test set (monitoring demo, labelled as such)
    rng = np.random.default_rng(SEED)
    scen = {}
    # A: macro downturn - more overdrawn checking accounts, longer terms
    Xa = X_te.copy()
    mask = rng.random(len(Xa)) < 0.25
    Xa.loc[mask, "checking_status"] = "<0"
    if "duration" in Xa:
        Xa["duration"] = (Xa["duration"] * 1.3).round()
    pa = score_fn(Xa)
    scen["A_downturn_simulated"] = {
        "description": "25% of applicants shifted to overdrawn checking, duration x1.3",
        "score_psi_vs_train": round(float(psi(p_tr, pa)), 4),
        "mean_prob_default": round(float(pa.mean()), 4),
        "checking_status_psi": round(_feature_psi(X_tr["checking_status"],
                                                   Xa["checking_status"]), 4),
    }
    # B: channel mix change - younger, larger loans
    Xb = X_te.copy()
    if "age" in Xb:
        Xb["age"] = (Xb["age"] - 8).clip(lower=18)
    if "credit_amount" in Xb:
        Xb["credit_amount"] = (Xb["credit_amount"] * 1.6).round()
    pb = score_fn(Xb)
    scen["B_channel_mix_simulated"] = {
        "description": "age -8 years, credit_amount x1.6",
        "score_psi_vs_train": round(float(psi(p_tr, pb)), 4),
        "mean_prob_default": round(float(pb.mean()), 4),
    }
    score_psi = round(float(psi(p_tr, p_te)), 4)
    return {
        "score_psi_train_vs_test": score_psi,
        "score_psi_level": _psi_level(score_psi),
        "mean_prob_train": round(float(np.mean(p_tr)), 4),
        "mean_prob_test": round(float(np.mean(p_te)), 4),
        "feature_psi": dict(sorted(feat.items(), key=lambda kv: -kv[1])),
        "feature_psi_levels": {f: _psi_level(v) for f, v in feat.items()},
        "thresholds": {"stable": "<0.1", "watch": "0.1-0.25", "drift_alert": ">0.25"},
        "simulated_scenarios": scen,
        "action_policy": ("PSI<0.1 no action; 0.1-0.25 investigate feature/channel mix; "
                          ">0.25 freeze auto-approval, review/recalibrate or retrain"),
    }


# ------------------------------------------------------------------- main
def run() -> dict:
    """Run the full advanced analysis and persist its artifacts.

    Trains scorecard + XGBoost + LightGBM on the shared split,
    computes 5-fold CV AUC, SHAP explanations for XGBoost (with an
    additivity check), cost-threshold analysis for scorecard and
    XGBoost, and the PSI drift report. Writes
    artifacts/advanced.json + artifacts/drift_report.md and
    returns the result dict (also served by the API).
    """
    X, y, source, X_tr, X_te, y_tr, y_te, enc, selected = _split()

    # scorecard (identical recipe to app/model.py)
    Z_tr, Z_te = enc.transform(X_tr, selected), enc.transform(X_te, selected)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z_tr, y_tr)
    p_lr_tr = lr.predict_proba(Z_tr)[:, 1]
    p_lr_te = lr.predict_proba(Z_te)[:, 1]

    models = {"scorecard_lr": {"train": _full_metrics(y_tr, p_lr_tr),
                               "test": _full_metrics(y_te, p_lr_te)}}
    pipes, probs = {}, {}
    for kind in ("xgboost", "lightgbm"):
        pipe = _gbdt_pipeline(X_tr, selected, kind)
        pipe.fit(X_tr[selected], y_tr)
        pipes[kind] = pipe
        probs[kind] = (pipe.predict_proba(X_tr[selected])[:, 1],
                       pipe.predict_proba(X_te[selected])[:, 1])
        models[kind] = {"train": _full_metrics(y_tr, probs[kind][0]),
                        "test": _full_metrics(y_te, probs[kind][1])}

    # ---- SHAP on XGBoost (TreeExplainer, exact for trees) ----
    import shap
    xgb = pipes["xgboost"].named_steps["clf"]
    pre = pipes["xgboost"].named_steps["pre"]
    Xte_enc = pre.transform(X_te[selected])
    if hasattr(Xte_enc, "toarray"):
        Xte_enc = Xte_enc.toarray()
    names = _feature_names(pipes["xgboost"], selected, X_tr)
    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(Xte_enc)
    if isinstance(sv, list):  # older shap returns per-class list
        sv = sv[1]
    sv = np.asarray(sv)
    mean_abs = np.abs(sv).mean(axis=0)
    # aggregate one-hot columns back to original features: sum SHAP values
    # per applicant first, then mean|.| (summing mean|.| would inflate
    # many-category features like purpose)
    agg: dict[str, float] = {}
    for f in selected:
        cols = [j for j, n in enumerate(names)
                if n == f or n.startswith(f + "_")]
        agg[f] = float(np.abs(sv[:, cols].sum(axis=1)).mean())
    shap_rank = sorted(agg.items(), key=lambda kv: -kv[1])
    # riskiest test applicant: local explanation + additivity check
    i = int(np.argmax(probs["xgboost"][1]))
    local = sorted(zip(names, sv[i]), key=lambda kv: -abs(kv[1]))[:5]
    grouped_local = {}
    for f in selected:
        cols = [j for j, n in enumerate(names)
                if n == f or n.startswith(f + "_")]
        grouped_local[f] = float(sv[i, cols].sum())
    base = float(np.ravel(explainer.expected_value)[-1])
    margin = float(xgb.predict(Xte_enc[i:i + 1], output_margin=True)[0])
    shap_block = {
        "model": "xgboost", "explainer": "shap.TreeExplainer (exact)",
        "mean_abs_shap_by_feature": {k: round(v, 4) for k, v in shap_rank},
        "top_encoded_columns": {n: round(float(v), 4) for n, v in
                                sorted(zip(names, mean_abs),
                                       key=lambda kv: -kv[1])[:8]},
        "riskiest_test_applicant": {
            "prob_default_xgboost": round(float(probs["xgboost"][1][i]), 4),
            "base_value_logodds": round(base, 4),
            "sum_shap_plus_base": round(base + float(sv[i].sum()), 4),
            "model_margin_logodds": round(margin, 4),
            "top_contributions": [{"feature": n, "shap": round(float(v), 4)}
                                  for n, v in local],
            "grouped_contributions": {k: round(v, 4) for k, v in
                                      sorted(grouped_local.items(),
                                             key=lambda kv: -abs(kv[1]))[:6]},
            "note": ("one-hot SHAP includes absence-of-category columns; "
                     "grouped_contributions sums them back per original feature"),
        },
        "scorecard_equivalent": ("scorecard points per bin are its exact additive "
                                 "explanation (coef x WOE x factor); SHAP is needed "
                                 "only because GBDT has no closed-form decomposition"),
    }

    def score_fn(X_new):
        """Scorecard default probabilities for arbitrary rows
        (used to score the simulated drift scenarios)."""
        return lr.predict_proba(enc.transform(X_new, selected))[:, 1]

    result = {
        "source": source, "seed": SEED, "features": selected,
        "split": {"train_n": int(len(X_tr)), "test_n": int(len(X_te))},
        "models": models,
        "cv5_auc": _cv_auc(X, y, selected, enc),
        "shap": shap_block,
        "thresholds_scorecard": threshold_analysis(
            y_tr.values, p_lr_tr, y_te.values, p_lr_te),
        "thresholds_xgboost": threshold_analysis(
            y_tr.values, probs["xgboost"][0], y_te.values, probs["xgboost"][1]),
        "drift": drift_analysis(X_tr, X_te, selected, p_lr_tr, p_lr_te, score_fn),
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    _write_drift_md(result)
    return result


def _write_drift_md(r: dict) -> None:
    """Render the drift section of a run() result as
    artifacts/drift_report.md (human-readable PSI tables)."""
    d = r["drift"]
    lines = [
        "# 模型漂移监控报告（PSI）", "",
        f"- 分数 PSI（训练 vs 测试）: **{d['score_psi_train_vs_test']}**"
        f"（{d['score_psi_level']}，<0.1 稳定 / 0.1-0.25 观察 / >0.25 告警）",
        f"- 平均违约概率 训练 {d['mean_prob_train']} → 测试 {d['mean_prob_test']}",
        "", "## 特征 PSI（CSI）", "",
        "| 特征 | PSI | 等级 |", "|---|---|---|",
    ]
    for f, v in d["feature_psi"].items():
        lines.append(f"| {f} | {v} | {d['feature_psi_levels'][f]} |")
    lines += ["", "## 模拟漂移场景（静态数据无时间轴，场景为模拟）", ""]
    for name, s in d["simulated_scenarios"].items():
        lines.append(f"- **{name}**: {s['description']}；分数 PSI "
                     f"{s['score_psi_vs_train']}，平均违约概率 {s['mean_prob_default']}")
    lines += ["", f"处置策略: {d['action_policy']}", ""]
    DRIFT_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    r = run()
    for name, m in r["models"].items():
        print(name, "test AUC", m["test"]["auc"], "KS", m["test"]["ks"],
              "Brier", m["test"]["brier"])
    print("CV5", {k: (v["mean"], v["std"]) for k, v in r["cv5_auc"].items()})
    print("SHAP top", list(r["shap"]["mean_abs_shap_by_feature"].items())[:5])
    print("threshold 5:1", r["thresholds_scorecard"]["by_cost_ratio"]["fn_fp_5_1"])
    print("drift score PSI", r["drift"]["score_psi_train_vs_test"],
          r["drift"]["simulated_scenarios"])
