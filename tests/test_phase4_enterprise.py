"""Phase 4 unit tests: registry, online feature store, /metrics, shadow mode & auto-retrain."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from credit_patterns.api import create_app
from credit_patterns.cli import run_auto_retrain_gate
from credit_patterns.data import generate_credit_dataset, repeatable_entity_split
from credit_patterns.feature_store import InMemoryFeatureStore
from credit_patterns.governance import write_run_manifest
from credit_patterns.modeling import train_rebalanced_stacking_model
from credit_patterns.registry import (
    promote_challenger_if_better,
    register_model_version,
    rollback_champion,
)


def test_model_registry_promotion_and_rollback(tmp_path: Path) -> None:
    artifact = tmp_path / "m.joblib"
    artifact.write_bytes(b"fake-model-bytes-v1")

    with pytest.raises(FileNotFoundError):
        register_model_version(tmp_path / "missing.joblib", "v0", {}, models_dir=tmp_path)
    with pytest.raises(ValueError, match="Invalid registry stage"):
        register_model_version(artifact, "v0", {}, models_dir=tmp_path, stage="prod")

    register_model_version(
        artifact, "v1.0.0", {"val_roc_auc": 0.80}, models_dir=tmp_path, stage="champion"
    )
    register_model_version(
        artifact, "v1.1.0-weak", {"val_roc_auc": 0.78}, models_dir=tmp_path, stage="staging"
    )
    res_weak = promote_challenger_if_better("v1.1.0-weak", models_dir=tmp_path)
    assert res_weak["promoted"] is False

    register_model_version(
        artifact, "v1.2.0-strong", {"val_roc_auc": 0.83}, models_dir=tmp_path, stage="staging"
    )
    res_strong = promote_challenger_if_better("v1.2.0-strong", models_dir=tmp_path)
    assert res_strong["promoted"] is True
    assert res_strong["previous_champion"] == "v1.0.0"

    rolled = rollback_champion("v1.0.0", models_dir=tmp_path)
    assert rolled["version"] == "v1.0.0"

    with pytest.raises(KeyError):
        promote_challenger_if_better("v9.9.9", models_dir=tmp_path)
    with pytest.raises(KeyError):
        rollback_champion("v9.9.9", models_dir=tmp_path)


def test_in_memory_feature_store_lru_and_ttl() -> None:
    fs = InMemoryFeatureStore(max_items=2, ttl_seconds=0.05)
    assert fs.get("missing") is None
    fs.put("CUST-1", {"credit_score": 710})
    fs.put("CUST-2", {"credit_score": 680})
    assert fs.get("CUST-1") == {"credit_score": 710}

    # LRU evicts CUST-2 when CUST-3 arrives
    fs.put("CUST-3", {"credit_score": 640})
    assert fs.get("CUST-2") is None

    time.sleep(0.06)
    assert fs.get("CUST-1") is None
    stats = fs.stats()
    assert stats["hits"] == 1
    assert stats["misses"] >= 3


def test_prometheus_metrics_shadow_mode_and_auto_retrain(tmp_path: Path) -> None:
    df = generate_credit_dataset(n_samples=450, seed=42)
    train_df, val_df, _ = repeatable_entity_split(df)
    model, metrics = train_rebalanced_stacking_model(train_df, val_df)

    model_path = tmp_path / "credit_champion_pipeline.joblib"
    shadow_path = tmp_path / "credit_shadow_pipeline.joblib"
    joblib.dump(model, model_path)
    joblib.dump(model, shadow_path)
    manifest_path = write_run_manifest(tmp_path, model_path, metrics, {"retrain_triggered": False})

    # auto-retrain skips when drift_triggered=False and force=False
    skipped = run_auto_retrain_gate(processed_dir=tmp_path, models_dir=tmp_path, force=False)
    assert skipped["status"] == "skipped"

    # auto-retrain executes when forced and registers challenger
    retrained = run_auto_retrain_gate(
        processed_dir=tmp_path,
        models_dir=tmp_path,
        challenger_version="v1.2.0-test",
        n_samples=450,
        force=True,
    )
    assert retrained["status"] == "retrained"
    assert retrained["promotion"]["promoted"] is True

    # Refresh manifest for shadow + metrics test
    manifest_path = write_run_manifest(tmp_path, model_path, metrics, {"retrain_triggered": True})
    with TestClient(
        create_app(
            model_path=model_path,
            manifest_path=manifest_path,
            dashboard_path=tmp_path / "dash.html",
            shadow_model_path=shadow_path,
        )
    ) as client:
        r = client.post("/v1/score", json={"application_id": "SHADOW-1", "credit_score": 715})
        assert r.status_code == 200
        m = client.get("/metrics")
        assert m.status_code == 200
        body = m.text
        assert "credit_http_requests_total" in body
        assert "credit_shadow_evaluations_total 1" in body
        assert "credit_drift_retrain_triggered 1" in body
