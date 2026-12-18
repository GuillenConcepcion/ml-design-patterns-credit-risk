"""Comprehensive test suite validating all 19 ML Design Patterns in credit_patterns."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_patterns.api import create_app
from credit_patterns.cli import main as cli_main
from credit_patterns.cli import run_batch_scoring, run_pipeline
from credit_patterns.config import DEFAULT_ECONOMICS, MODEL_VERSION
from credit_patterns.dashboard import build_dashboard
from credit_patterns.data import (
    apply_bridged_schema,
    generate_credit_dataset,
    repeatable_entity_split,
    validate_credit_contract,
)
from credit_patterns.features import CreditPatternFeatureBuilder
from credit_patterns.governance import (
    audit_fairness_slices,
    compute_global_explanations,
    compute_psi,
    evaluate_production_drift,
    explain_applications_batch,
    explain_single_application,
    load_run_manifest,
    write_run_manifest,
)
from credit_patterns.modeling import (
    apply_three_way_triage,
    evaluate_financial_portfolio,
    heuristic_benchmark_pd,
    train_rebalanced_stacking_model,
)


def test_data_contract_bridged_schema_and_repeatable_split() -> None:
    df = generate_credit_dataset(n_samples=400, seed=42)
    validate_credit_contract(df, require_target=True)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_credit_contract(df.drop(columns=["dti_ratio"]))
    with pytest.raises(ValueError, match="must not be empty"):
        validate_credit_contract(df.iloc[:0])

    bad_amt = df.copy()
    bad_amt.loc[0, "loan_amount_usd"] = -100.0
    with pytest.raises(ValueError, match="must be > 0"):
        validate_credit_contract(bad_amt)

    bad_score = df.copy()
    bad_score.loc[0, "credit_score"] = 999.0
    with pytest.raises(ValueError, match="credit_score"):
        validate_credit_contract(bad_score)

    bad_dti = df.copy()
    bad_dti.loc[0, "dti_ratio"] = 2.5
    with pytest.raises(ValueError, match="dti_ratio"):
        validate_credit_contract(bad_dti)

    bad_del = df.copy()
    bad_del.loc[0, "delinquencies_2y"] = -1
    with pytest.raises(ValueError, match="delinquencies_2y"):
        validate_credit_contract(bad_del)

    bad_max_amt = df.copy()
    bad_max_amt.loc[0, "loan_amount_usd"] = 1_000_000.0
    with pytest.raises(ValueError, match="loan_amount_usd must be <="):
        validate_credit_contract(bad_max_amt)

    # Pattern 23: Bridged Schema fills legacy v1 NaNs and sets indicator
    assert df["open_banking_cashflow_ratio"].isna().sum() > 0
    bridged = apply_bridged_schema(df)
    assert bridged["open_banking_cashflow_ratio"].isna().sum() == 0
    assert set(bridged["schema_v2_available"].unique()) == {0, 1}

    # Pattern 22: Repeatable Splitting invariant to row shuffling + zero entity overlap
    tr1, va1, te1 = repeatable_entity_split(df)
    tr2, _va2, _te2 = repeatable_entity_split(df.sample(frac=1.0, random_state=7))
    assert set(tr1["applicant_id"]) == set(tr2["applicant_id"])
    assert set(tr1["applicant_id"]).isdisjoint(set(te1["applicant_id"]))
    assert len(tr1) + len(va1) + len(te1) == len(df)


def test_hashed_feature_and_feature_cross_cold_start_safe() -> None:
    df = generate_credit_dataset(n_samples=60, seed=42)
    df.loc[0, "merchant_industry"] = "IND-NEW-UNSEEN-999"
    df.loc[0, "zip_code"] = "ZIP-99999"
    tf = CreditPatternFeatureBuilder(n_industry_buckets=8, n_zip_buckets=8)
    out = tf.fit_transform(df)
    assert out["merchant_industry_hash"].str.startswith("ib_").all()
    assert out["zip_code_hash"].str.startswith("zb_").all()
    assert out["income_x_employment"].str.contains("__x__").all()
    assert out["dti_x_grade"].str.contains("__x__").all()


def test_benchmark_ensemble_triage_xai_fairness_and_drift(tmp_path: Path) -> None:
    df = generate_credit_dataset(n_samples=900, seed=42)
    train_df, val_df, test_df = repeatable_entity_split(df)
    model, metrics = train_rebalanced_stacking_model(train_df, val_df)
    assert metrics["val_roc_auc"] > 0.65

    test_pd = model.predict_proba(test_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(test_df)
    assert len(heur_pd) == len(test_df)

    # Pattern 5 + 8 + 9: Expected-Value 3-Way Triage vs Binary
    triage_3way = apply_three_way_triage(
        test_df, test_pd, econ=DEFAULT_ECONOMICS, use_neutral_class=True
    )
    triage_bin = apply_three_way_triage(
        test_df, test_pd, econ=DEFAULT_ECONOMICS, use_neutral_class=False
    )
    assert set(triage_3way["decision"]).issubset({"APPROVE", "NEUTRAL_REVIEW", "DECLINE"})
    assert set(triage_bin["decision"]).issubset({"APPROVE", "DECLINE"})
    declined = triage_3way.loc[triage_3way["decision"] == "DECLINE", "expected_net_profit_usd"]
    if not declined.empty:
        assert (declined == 0.0).all()

    pnl_neutral = evaluate_financial_portfolio(test_df, test_pd, "Neutral", use_neutral_class=True)
    pnl_binary = evaluate_financial_portfolio(test_df, test_pd, "Binary", use_neutral_class=False)
    assert pnl_neutral["realized_portfolio_pnl_usd"] > 0.0
    assert pnl_binary["realized_portfolio_pnl_usd"] > 0.0

    # Pattern 29: Global permutation importance & model-driven local XAI
    exp_df = compute_global_explanations(model, test_df.head(80), n_repeats=2)
    assert "feature" in exp_df.columns
    assert len(exp_df) > 0

    sample_row = test_df.iloc[0].drop(labels=["default"]).to_dict()
    model_reasons = explain_single_application(sample_row, float(test_pd[0]), model=model)
    assert 1 <= len(model_reasons) <= 3
    assert explain_applications_batch([], [], model=model) == []
    batch_reasons = explain_applications_batch(
        [sample_row, sample_row], [float(test_pd[0]), float(test_pd[0])], model=model
    )
    assert batch_reasons == [model_reasons, model_reasons]
    assert len(explain_applications_batch([sample_row], [float(test_pd[0])], model=None)) == 1

    rule_reasons_risky = explain_single_application(
        {
            "credit_score": 540,
            "dti_ratio": 0.52,
            "delinquencies_2y": 2,
            "open_banking_cashflow_ratio": None,
        },
        0.42,
    )
    assert len(rule_reasons_risky) == 3

    rule_reasons_clean = explain_single_application(
        {
            "credit_score": 660,
            "dti_ratio": 0.25,
            "delinquencies_2y": 0,
            "open_banking_cashflow_ratio": 1.1,
        },
        0.08,
    )
    assert "Balanced borrower risk profile" in rule_reasons_clean[0]

    # Pattern 30: Fairness Lens
    fair = audit_fairness_slices(test_df, test_pd)
    assert set(fair["slice_dimension"]) == {"age_group", "region"}
    assert (fair["disparate_impact_ratio"] > 0.0).all()

    # Pattern 18: Continued Model Evaluation (Drift PSI)
    prod_df = generate_credit_dataset(n_samples=300, seed=999, drift_shift=True)
    prod_pd = model.predict_proba(prod_df)[:, 1]
    drift_df, drift_summary = evaluate_production_drift(test_df, prod_df, test_pd, prod_pd)
    assert len(drift_df) == 8
    assert "delinquencies_2y" in set(drift_df["signal"])
    assert "schema_v2_coverage_delta" in set(drift_df["signal"])
    assert drift_summary["predicted_pd_psi"] > 0.05
    assert compute_psi(np.linspace(0, 1, 100), np.linspace(0, 1, 100)) < 0.01
    assert compute_psi(np.ones(20), np.ones(20)) == 0.0

    # Pattern 27: SHA-256 Run Manifest
    mpath = tmp_path / "model.joblib"
    joblib.dump(model, mpath)
    manifest_path = write_run_manifest(tmp_path, mpath, metrics, drift_summary)
    assert manifest_path.exists()
    loaded = load_run_manifest(manifest_path)
    assert loaded["model_version"] == MODEL_VERSION
    assert load_run_manifest(tmp_path / "nonexistent.json")["model_version"] == MODEL_VERSION


def test_cli_workflow_pipeline_and_batch_serving(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"

    # Pattern 25: End-to-end idempotent workflow pipeline
    summary = run_pipeline(
        n_samples=600,
        processed_dir=proc_dir,
        models_dir=models_dir,
        sync_github_pages=False,
    )
    model_path = models_dir / "credit_champion_pipeline.joblib"
    assert model_path.exists()
    assert (proc_dir / "run_manifest.json").exists()
    assert len(summary["policies"]) == 3

    # Pattern 17: Offline Batch Serving CLI subcommand
    batch_in = tmp_path / "incoming.csv"
    batch_out = tmp_path / "scored.csv"
    generate_credit_dataset(n_samples=40, seed=123).drop(columns=["default"]).to_csv(
        batch_in, index=False
    )

    cli_main(
        [
            "score-batch",
            "--input",
            str(batch_in),
            "--output",
            str(batch_out),
            "--model",
            str(model_path),
        ]
    )
    assert batch_out.exists()
    scored = pd.read_csv(batch_out)
    assert len(scored) == 40
    assert set(scored["decision"]).issubset({"APPROVE", "NEUTRAL_REVIEW", "DECLINE"})

    with pytest.raises(FileNotFoundError):
        run_batch_scoring(batch_in, batch_out, model_path=tmp_path / "missing.joblib")


def test_fastapi_stateless_keyed_serving_readiness_and_dashboard(tmp_path: Path) -> None:
    # Build isolated test artifacts so API tests do not depend on repo-level binaries
    df = generate_credit_dataset(n_samples=500, seed=42)
    train_df, val_df, _ = repeatable_entity_split(df)
    model, metrics = train_rebalanced_stacking_model(train_df, val_df)
    model_path = tmp_path / "credit_champion_pipeline.joblib"
    joblib.dump(model, model_path)
    manifest_path = write_run_manifest(tmp_path, model_path, metrics, {"retrain_triggered": False})
    dash_path = tmp_path / "dash.html"

    # Missing model -> /ready and /v1/score return 503; missing dashboard -> /dashboard returns 404
    missing_client = TestClient(
        create_app(
            model_path=tmp_path / "missing.joblib",
            manifest_path=manifest_path,
            dashboard_path=dash_path,
        )
    )
    assert missing_client.get("/ready").status_code == 503
    assert missing_client.get("/dashboard").status_code == 404

    # Tampered model artifact -> SHA-256 integrity mismatch returns 503 on /ready
    tampered_manifest = tmp_path / "tampered_manifest.json"
    tampered_manifest.write_text(
        manifest_path.read_text(encoding="utf-8").replace(
            load_run_manifest(manifest_path)["artifacts"]["models/credit_champion_pipeline.joblib"][
                "sha256"
            ],
            "0" * 64,
        ),
        encoding="utf-8",
    )
    tampered_client = TestClient(
        create_app(
            model_path=model_path,
            manifest_path=tampered_manifest,
            dashboard_path=dash_path,
        )
    )
    assert tampered_client.get("/ready").status_code == 503

    # Full live client with lifespan preload
    dash = build_dashboard(output_path=dash_path, sync_github_pages=False)
    assert dash.exists()
    assert "19 ML Design Patterns" in dash.read_text(encoding="utf-8")

    with TestClient(
        create_app(
            model_path=model_path,
            manifest_path=manifest_path,
            dashboard_path=dash_path,
        )
    ) as client:
        h = client.get("/health", headers={"X-Request-ID": "req-test-123"})
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True
        assert "X-Process-Time-Ms" in h.headers
        assert h.headers["X-Request-ID"] == "req-test-123"

        rdy = client.get("/ready")
        assert rdy.status_code == 200
        assert rdy.json()["status"] == "ready"
        assert len(rdy.json()["model_sha256"]) == 64

        assert client.get("/dashboard").status_code == 200

        # Single keyed prediction with legacy v1 schema (open_banking_cashflow_ratio=None) & unseen industry
        r1 = client.post(
            "/v1/score",
            json={
                "application_id": "APP-KEY-777",
                "credit_score": 730,
                "annual_income_usd": 95000,
                "loan_amount_usd": 15000,
                "dti_ratio": 0.22,
                "merchant_industry": "IND-UNSEEN-COLDSTART",
                "open_banking_cashflow_ratio": None,
            },
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["application_id"] == "APP-KEY-777"
        assert b1["model_version"] == MODEL_VERSION
        assert b1["decision"] in {"APPROVE", "NEUTRAL_REVIEW", "DECLINE"}
        assert len(b1["top_risk_drivers"]) >= 1

        # Batch keyed predictions preserve exact keys
        r2 = client.post(
            "/v1/score-batch",
            json={
                "applications": [
                    {"application_id": "KEY-A", "credit_score": 760, "dti_ratio": 0.18},
                    {
                        "application_id": "KEY-B",
                        "credit_score": 510,
                        "dti_ratio": 0.58,
                        "delinquencies_2y": 3,
                    },
                ]
            },
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert [d["application_id"] for d in b2["decisions"]] == ["KEY-A", "KEY-B"]

        # Pydantic V2 validation failure returns 422
        r_bad = client.post("/v1/score", json={"credit_score": 100})
        assert r_bad.status_code == 422
