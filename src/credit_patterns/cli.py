"""Pattern 17 (Batch Serving) & Pattern 25 (Workflow Pipeline) idempotent CLI orchestrator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import DATA_PROCESSED_DIR, DEFAULT_ECONOMICS, MODELS_DIR
from .dashboard import build_dashboard
from .data import generate_credit_dataset, repeatable_entity_split, validate_credit_contract
from .governance import (
    audit_fairness_slices,
    compute_global_explanations,
    evaluate_production_drift,
    load_run_manifest,
    write_run_manifest,
)
from .modeling import (
    apply_three_way_triage,
    evaluate_financial_portfolio,
    heuristic_benchmark_pd,
    train_rebalanced_stacking_model,
)
from .registry import promote_challenger_if_better, register_model_version


def run_pipeline(
    n_samples: int = 5000,
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    sync_github_pages: bool = True,
) -> dict:
    """Pattern 25 (Workflow Pipeline): execute end-to-end training, evaluation, governance & cockpit."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate & validate dataset + Pattern 22 (Repeatable Entity Split)
    df = generate_credit_dataset(n_samples=n_samples, drift_shift=False)
    validate_credit_contract(df, require_target=True)
    train_df, val_df, test_df = repeatable_entity_split(df, entity_col="applicant_id")

    # 2. Train Pattern 21 (Transform) + Pattern 10 (Rebalancing + Calibration) + Pattern 7 (Stacking)
    model, val_metrics = train_rebalanced_stacking_model(train_df, val_df)
    model_path = models_dir / "credit_champion_pipeline.joblib"
    joblib.dump(model, model_path)

    # 3. Evaluate Pattern 28 (Heuristic) vs. Binary Ensemble vs. 3-Way Neutral Triage (P5/P8/P9)
    test_pd = model.predict_proba(test_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(test_df)

    policy_rows = [
        evaluate_financial_portfolio(
            test_df,
            heur_pd,
            "1. Heuristic Benchmark (P28 · Binary)",
            econ=DEFAULT_ECONOMICS,
            use_neutral_class=False,
        ),
        evaluate_financial_portfolio(
            test_df,
            test_pd,
            "2. Stacking Ensemble (P7/P10 · Binary)",
            econ=DEFAULT_ECONOMICS,
            use_neutral_class=False,
        ),
        evaluate_financial_portfolio(
            test_df,
            test_pd,
            "3. Stacking + 3-Way Triage (P5/P8/P9 Neutral)",
            econ=DEFAULT_ECONOMICS,
            use_neutral_class=True,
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
    df.to_csv(processed_dir / "credit_applications.csv", index=False)
    policy_df.to_csv(processed_dir / "policy_benchmark.csv", index=False)
    exp_df.to_csv(processed_dir / "global_explanations.csv", index=False)
    fairness_df.to_csv(processed_dir / "fairness_audit.csv", index=False)
    drift_df.to_csv(processed_dir / "drift_monitor.csv", index=False)

    manifest_path = write_run_manifest(
        processed_dir,
        model_path=model_path,
        val_metrics=val_metrics,
        drift_summary=drift_summary,
        econ=DEFAULT_ECONOMICS,
    )
    dash_path = build_dashboard(
        processed_dir=processed_dir,
        sync_github_pages=sync_github_pages,
    )

    return {
        "val_metrics": val_metrics,
        "policies": policy_rows,
        "drift_summary": drift_summary,
        "manifest": str(manifest_path),
        "dashboard": str(dash_path),
    }


def run_batch_scoring(
    input_path: Path,
    output_path: Path,
    model_path: Path = MODELS_DIR / "credit_champion_pipeline.joblib",
) -> dict[str, int | str | dict[str, int]]:
    """Pattern 17 (Batch Serving): offline vectorized scoring of a CSV file with Pattern 20 keys."""
    if not model_path.exists():
        raise FileNotFoundError(f"Champion model not found at {model_path}. Run `train` first.")
    df = pd.read_csv(input_path)
    validate_credit_contract(df, require_target=False)
    model = joblib.load(model_path)
    pd_probs = model.predict_proba(df)[:, 1]
    triage_df = apply_three_way_triage(df, pd_probs, econ=DEFAULT_ECONOMICS, use_neutral_class=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    triage_df.to_csv(output_path, index=False)
    counts = {str(k): int(v) for k, v in triage_df["decision"].value_counts().to_dict().items()}
    return {
        "input_rows": len(df),
        "output_path": str(output_path),
        "decision_counts": counts,
    }


def run_auto_retrain_gate(
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    challenger_version: str = "v1.2.0-challenger",
    n_samples: int = 5000,
    force: bool = False,
) -> dict:
    """Phase 4 · Automatic retrain & registry promotion gate triggered by Pattern 18 drift."""
    manifest = load_run_manifest(processed_dir / "run_manifest.json")
    drift_triggered = bool(manifest.get("drift_gate", {}).get("retrain_triggered", False))
    if not drift_triggered and not force:
        return {
            "status": "skipped",
            "reason": "drift_gate.retrain_triggered is False (use --force to override)",
        }

    result = run_pipeline(
        n_samples=n_samples,
        processed_dir=processed_dir,
        models_dir=models_dir,
        sync_github_pages=False,
    )
    model_path = models_dir / "credit_champion_pipeline.joblib"
    register_model_version(
        model_path=model_path,
        version=challenger_version,
        val_metrics=result["val_metrics"],
        models_dir=models_dir,
        stage="staging",
    )
    promo = promote_challenger_if_better(challenger_version, models_dir=models_dir)
    return {
        "status": "retrained",
        "drift_triggered": drift_triggered,
        "forced": force,
        "promotion": promo,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ML Design Patterns Credit Risk Pipeline CLI")
    parser.add_argument(
        "--samples",
        type=int,
        default=5000,
        help="Number of synthetic applications (default workflow)",
    )
    subparsers = parser.add_subparsers(dest="command")

    train_p = subparsers.add_parser("train", help="Run full P25 training & governance pipeline")
    train_p.add_argument(
        "--samples",
        type=int,
        default=argparse.SUPPRESS,
        help="Number of synthetic applications",
    )

    batch_p = subparsers.add_parser("score-batch", help="Run P17 offline batch scoring on a CSV")
    batch_p.add_argument("--input", type=Path, required=True, help="Input CSV of loan applications")
    batch_p.add_argument(
        "--output", type=Path, required=True, help="Output CSV for keyed decisions"
    )
    batch_p.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / "credit_champion_pipeline.joblib",
        help="Path to serialized champion pipeline",
    )

    retrain_p = subparsers.add_parser(
        "auto-retrain",
        help="Trigger retrain & registry promotion gate when drift PSI >= 0.25",
    )
    retrain_p.add_argument("--challenger-version", type=str, default="v1.2.0-challenger")
    retrain_p.add_argument("--samples", type=int, default=argparse.SUPPRESS)
    retrain_p.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "score-batch":
        res = run_batch_scoring(args.input, args.output, model_path=args.model)
    elif args.command == "auto-retrain":
        res = run_auto_retrain_gate(
            challenger_version=args.challenger_version,
            n_samples=args.samples,
            force=args.force,
        )
    else:
        res = run_pipeline(n_samples=args.samples)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
