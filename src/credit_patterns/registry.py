"""Phase 4 · Lightweight Model Registry (Champion/Challenger/Archived) with promotion gate.

Provides deterministic, zero-server model lineage and rollback capabilities compatible with
CI/CD pipelines and air-gapped financial environments. Also integrates cleanly as a local
backend ahead of an external MLflow Tracking Server.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .config import MODELS_DIR
from .governance import compute_file_sha256

REGISTRY_FILENAME = "registry.json"


def _load_registry(registry_path: Path) -> dict:
    if not registry_path.exists():
        return {"service": "ml-design-patterns-credit-risk", "champion": None, "versions": []}
    return json.loads(registry_path.read_text(encoding="utf-8"))


def _save_registry(registry_path: Path, data: dict) -> Path:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return registry_path


def register_model_version(
    model_path: Path,
    version: str,
    val_metrics: dict[str, float],
    models_dir: Path = MODELS_DIR,
    stage: str = "staging",
) -> dict:
    """Register a trained artifact in `registry.json` with SHA-256 checksum and metrics."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if stage not in {"staging", "champion", "archived"}:
        raise ValueError(f"Invalid registry stage: {stage}")

    registry_path = models_dir / REGISTRY_FILENAME
    reg = _load_registry(registry_path)

    archive_dir = models_dir / "registry"
    archive_dir.mkdir(parents=True, exist_ok=True)
    dst = archive_dir / f"{version}.joblib"
    if model_path.resolve() != dst.resolve():
        shutil.copy2(model_path, dst)

    sha256 = compute_file_sha256(dst)
    entry = {
        "version": version,
        "artifact": str(
            dst.relative_to(models_dir.parent) if dst.is_relative_to(models_dir.parent) else dst
        ),
        "sha256": sha256,
        "stage": stage,
        "metrics": val_metrics,
        "registered_at_utc": datetime.now(UTC).isoformat(),
    }
    reg["versions"] = [v for v in reg["versions"] if v["version"] != version]
    reg["versions"].append(entry)
    if stage == "champion":
        for v in reg["versions"]:
            if v["version"] != version and v["stage"] == "champion":
                v["stage"] = "archived"
        reg["champion"] = version

    _save_registry(registry_path, reg)
    return entry


def promote_challenger_if_better(
    challenger_version: str,
    models_dir: Path = MODELS_DIR,
    min_auc_delta: float = 0.0,
) -> dict:
    """Promote challenger to `champion` only if it meets/exceeds current champion val ROC-AUC."""
    registry_path = models_dir / REGISTRY_FILENAME
    reg = _load_registry(registry_path)
    by_ver = {v["version"]: v for v in reg["versions"]}
    if challenger_version not in by_ver:
        raise KeyError(f"Challenger version not registered: {challenger_version}")

    challenger = by_ver[challenger_version]
    champ_ver = reg.get("champion")
    champ_auc = (
        float(by_ver[champ_ver]["metrics"].get("val_roc_auc", 0.0))
        if champ_ver and champ_ver in by_ver
        else 0.0
    )
    chall_auc = float(challenger["metrics"].get("val_roc_auc", 0.0))
    promoted = bool(champ_ver is None or (chall_auc - champ_auc) >= min_auc_delta)

    if promoted:
        for v in reg["versions"]:
            if v["version"] == challenger_version:
                v["stage"] = "champion"
            elif v["stage"] == "champion":
                v["stage"] = "archived"
        reg["champion"] = challenger_version
        _save_registry(registry_path, reg)

    return {
        "challenger_version": challenger_version,
        "previous_champion": champ_ver,
        "challenger_val_roc_auc": chall_auc,
        "champion_val_roc_auc": champ_auc,
        "promoted": promoted,
    }


def rollback_champion(target_version: str, models_dir: Path = MODELS_DIR) -> dict:
    """Roll back the active champion pointer to a previously archived version."""
    registry_path = models_dir / REGISTRY_FILENAME
    reg = _load_registry(registry_path)
    by_ver = {v["version"]: v for v in reg["versions"]}
    if target_version not in by_ver:
        raise KeyError(f"Version not found in registry: {target_version}")

    for v in reg["versions"]:
        if v["version"] == target_version:
            v["stage"] = "champion"
        elif v["stage"] == "champion":
            v["stage"] = "archived"
    reg["champion"] = target_version
    _save_registry(registry_path, reg)
    return by_ver[target_version]
