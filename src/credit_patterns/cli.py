"""Pattern 17 (Batch Serving) & Pattern 25 (Workflow Pipeline) idempotent CLI orchestrator."""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from .config import DATA_PROCESSED_DIR, DEFAULT_ECONOMICS, MODELS_DIR
from .dashboard import build_dashboard
from .data import generate_credit_dataset, repeatable_entity_split, validate_credit_contract
from .governance import (
    audit_fairness_slices,
    compute_global_explanations,
    evaluate_production_drift,
    write_run_manifest,
)
from .modeling import (
    evaluate_financial_portfolio,
    heuristic_benchmark_pd,
    train_rebalanced_stacking_model,
)


def run_pipeline(n_samples: int = 5000) -> dict:
    """Execute end-to-end ML Design Patterns workflow pipeline."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate & validate dataset + Pattern 22 (Repeatable Entity Split)
    df = generate_credit_dataset(n_samples=n_samples, drift_shift=False)
    validate_credit_contract(df, require_target=True)
    train_df, val_df, test_df = repeatable_entity_split(df, entity_col="applicant_id")

    # 2. Train Pattern 21 (Transform) + Pattern 10 (Rebalancing) + Pattern 7 (Stacking Ensemble)
    model, val_metrics = train_rebalanced_stacking_model(train_df, val_df)
    model_path = MODELS_DIR / "credit_champion_pipeline.joblib"
    joblib.dump(model, model_path)

    # 3. Evaluate Pattern 28 (Heuristic) vs. Binary Ensemble vs. 3-Way Neutral Triage (P5/P8/P9)
    test_pd = model.predict_proba(test_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(test_df)

    policy_rows = [
        evaluate_financial_portfolio(
            test_df, heur_pd, "1. Heuristic Benchmark (P28 · Binary)", econ=DEFAULT_ECONOMICS, use_neutral_class=False
        ),
        evaluate_financial_portfolio(
            test_df, test_pd, "2. Stacking Ensemble (P7/P10 · Binary)", econ=DEFAULT_ECONOMICS, use_neutral_class=False
        ),
        evaluate_financial_portfolio(
            test_df, test_pd, "3. Stacking + 3-Way Triage (P5/P8/P9 Neutral)", econ=DEFAULT_ECONOMICS, use_neutral_class=True
        ),
    ]
    policy_df = pd.DataFrame(policy_rows)

    # 4. Pattern 29 (Explainable Predictions) & Pattern 30 (Fairness Lens)
    exp_df = compute_global_explanations(model, test_df, n_repeats=4)
    fairness_df = audit_fairness_slices(test_df, test_pd, econ=DEFAULT_ECONOMICS)

    # 5. Pattern 18 (Continued Model Evaluation: simulate macroeconomic drift batch)
    prod_drift_df = generate_credit_dataset(n_samples=1000, seed=999, drift_shift=True)
    prod_pd = model.predict_proba(prod_drift_df)[:, 1]
    drift_df, drift_summary = evaluate_production_drift(test_df, prod_drift_df, test_pd, prod_pd)

    # 6. Export Single Source of Truth artifacts + Pattern 27 (SHA-256 Run Manifest)
    df.to_csv(DATA_PROCESSED_DIR / "credit_applications.csv", index=False)
    policy_df.to_csv(DATA_PROCESSED_DIR / "policy_benchmark.csv", index=False)
    exp_df.to_csv(DATA_PROCESSED_DIR / "global_explanations.csv", index=False)
    fairness_df.to_csv(DATA_PROCESSED_DIR / "fairness_audit.csv", index=False)
    drift_df.to_csv(DATA_PROCESSED_DIR / "drift_monitor.csv", index=False)

    manifest_path = write_run_manifest(
        DATA_PROCESSED_DIR,
        model_path=model_path,
        val_metrics=val_metrics,
        drift_summary=drift_summary,
        econ=DEFAULT_ECONOMICS,
    )
    dash_path = build_dashboard(processed_dir=DATA_PROCESSED_DIR)

    return {
        "val_metrics": val_metrics,
        "policies": policy_rows,
        "drift_summary": drift_summary,
        "manifest": str(manifest_path),
        "dashboard": str(dash_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ML Design Patterns Credit Risk Pipeline CLI")
    parser.add_argument("--samples", type=int, default=5000, help="Number of synthetic applications")
    args = parser.parse_args()
    res = run_pipeline(n_samples=args.samples)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
