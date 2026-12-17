"""Comprehensive test suite validating all 15+ ML Design Patterns in credit_patterns."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_patterns.api import create_app
from credit_patterns.config import DEFAULT_ECONOMICS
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
    compute_psi,
    evaluate_production_drift,
    explain_single_application,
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
    tf = CreditPatternFeatureBuilder(n_industry_buckets=16, n_zip_buckets=24)
    out = tf.fit_transform(df)
    assert out["merchant_industry_hash"].str.startswith("ib_").all()
    assert out["zip_code_hash"].str.startswith("zb_").all()
    assert out["income_x_employment"].str.contains("__x__").all()
    assert out["dti_x_grade"].str.contains("__x__").all()


def test_benchmark_ensemble_triage_fairness_and_drift(tmp_path: Path) -> None:
    df = generate_credit_dataset(n_samples=900, seed=42)
    train_df, val_df, test_df = repeatable_entity_split(df)
    model, metrics = train_rebalanced_stacking_model(train_df, val_df)
    assert metrics["val_roc_auc"] > 0.65

    test_pd = model.predict_proba(test_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(test_df)
    assert len(heur_pd) == len(test_df)

    triage = apply_three_way_triage(test_df, test_pd, econ=DEFAULT_ECONOMICS, use_neutral_class=True)
    assert set(triage["decision"]).issubset({"APPROVE", "NEUTRAL_REVIEW", "DECLINE"})

    pnl_neutral = evaluate_financial_portfolio(test_df, test_pd, "Neutral", use_neutral_class=True)
    assert pnl_neutral["realized_portfolio_pnl_usd"] > 0.0

    # Pattern 30: Fairness Lens
    fair = audit_fairness_slices(test_df, test_pd)
    assert set(fair["slice_dimension"]) == {"age_group", "region"}
    assert (fair["disparate_impact_ratio"] > 0.0).all()

    # Pattern 18: Continued Model Evaluation (Drift PSI)
    prod_df = generate_credit_dataset(n_samples=300, seed=999, drift_shift=True)
    prod_pd = model.predict_proba(prod_df)[:, 1]
    drift_df, drift_summary = evaluate_production_drift(test_df, prod_df, test_pd, prod_pd)
    assert len(drift_df) == 5
    assert drift_summary["predicted_pd_psi"] > 0.05
    assert compute_psi(np.linspace(0, 1, 100), np.linspace(0, 1, 100)) < 0.01

    # Pattern 27: SHA-256 Run Manifest
    mpath = tmp_path / "model.joblib"
    joblib.dump(model, mpath)
    manifest = write_run_manifest(tmp_path, mpath, metrics, drift_summary)
    assert manifest.exists()
    assert "sha256" in manifest.read_text(encoding="utf-8")


def test_fastapi_stateless_keyed_serving_and_dashboard(tmp_path: Path) -> None:
    client = TestClient(create_app())
    h = client.get("/health")
    assert h.status_code == 200
    assert "X-Process-Time-Ms" in h.headers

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
    assert b1["decision"] in {"APPROVE", "NEUTRAL_REVIEW", "DECLINE"}
    assert len(b1["top_risk_drivers"]) >= 1

    # Batch keyed predictions preserve exact keys
    r2 = client.post(
        "/v1/score-batch",
        json={
            "applications": [
                {"application_id": "KEY-A", "credit_score": 760, "dti_ratio": 0.18},
                {"application_id": "KEY-B", "credit_score": 510, "dti_ratio": 0.58, "delinquencies_2y": 3},
            ]
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert [d["application_id"] for d in b2["decisions"]] == ["KEY-A", "KEY-B"]

    # Local explainability helper
    reasons = explain_single_application(
        {"credit_score": 540, "dti_ratio": 0.52, "delinquencies_2y": 2, "open_banking_cashflow_ratio": None},
        0.42,
    )
    assert len(reasons) == 3

    # Dashboard generation
    dash = build_dashboard(output_path=tmp_path / "dash.html", sync_github_pages=False)
    assert dash.exists()
    assert "ML Design Patterns" in dash.read_text(encoding="utf-8")
