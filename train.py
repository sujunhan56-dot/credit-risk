"""Train the scorecard and print real metrics. Run: .venv/bin/python train.py"""
import json

from app.model import train

def train_advanced():
    """Run the challenger/SHAP/threshold/drift analysis
    (app.advanced.run) and print a one-line summary per model
    plus the 5:1 cost threshold and score PSI."""
    from app.advanced import run
    r = run()
    print("\n=== challengers (same split/features) ===")
    for name, m in r["models"].items():
        print(f"{name:<14} test AUC={m['test']['auc']} KS={m['test']['ks']} "
              f"Brier={m['test']['brier']} CV5={r['cv5_auc'][name]['mean']}"
              f"+-{r['cv5_auc'][name]['std']}")
    print("SHAP top5:", list(r["shap"]["mean_abs_shap_by_feature"].items())[:5])
    t = r["thresholds_scorecard"]["by_cost_ratio"]["fn_fp_5_1"]
    print(f"cost 5:1 threshold(train-chosen)={t['chosen_on_train_threshold']} "
          f"test cost/applicant={t['test']['cost_per_applicant']} "
          f"vs @0.5 {t['test_cost_at_0.5']}")
    print("score PSI:", r["drift"]["score_psi_train_vs_test"],
          r["drift"]["score_psi_level"])


if __name__ == "__main__":
    a = train()
    print("source:", a["source"])
    print("selected features (IV>=0.02):", a["features"])
    print("\nIV ranking:")
    for r in a["all_feature_iv"]:
        print(f"  {r['feature']:<24} IV={r['iv']:.4f} bins={r['n_bins']}")
    print("\nmetrics:", json.dumps(a["metrics"], indent=2))
    train_advanced()
