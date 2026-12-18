"""Pattern 29 (Explainable Predictions), Pattern 30 (Fairness Lens), Pattern 18 (Continued Eval/Drift) & Pattern 27 (Model Versioning)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from .config import DEFAULT_ECONOMICS, MODEL_VERSION, RANDOM_STATE, CreditEconomics
from .modeling import apply_three_way_triage

_LOCAL_XAI_BASELINE: dict[str, object] = {
    "credit_score": 685.0,
    "dti_ratio": 0.30,
    "delinquencies_2y": 0,
    "open_banking_cashflow_ratio": 0.90,
    "employment_type": "Full-Time",
    "loan_amount_usd": 18_000.0,
}

_LOCAL_XAI_LABELS: dict[str, str] = {
    "credit_score": "Credit score",
    "dti_ratio": "Debt-to-income ratio",
    "delinquencies_2y": "Recent delinquencies (2y)",
    "open_banking_cashflow_ratio": "Open-banking cashflow",
    "employment_type": "Employment type",
    "loan_amount_usd": "Loan amount (EAD)",
}


def compute_global_explanations(
    model: Pipeline,
    test_df: pd.DataFrame,
    n_repeats: int = 5,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Pattern 29 (Explainable Predictions): global permutation importance on holdout PR-AUC."""
    feature_cols = [c for c in test_df.columns if c != "default"]
    X_test = test_df[feature_cols]
    y_test = test_df["default"].to_numpy(dtype=int)

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    rows = [
        {
            "feature": col,
            "importance_mean": round(float(m), 5),
            "importance_std": round(float(s), 5),
        }
        for col, m, s in zip(feature_cols, perm.importances_mean, perm.importances_std, strict=True)
        if col not in ("application_id", "applicant_id")
    ]
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def _format_model_reasons(
    row: dict,
    predicted_pd: float,
    features: list[str],
    base_pds: np.ndarray,
) -> list[str]:
    is_legacy_v1 = row.get("open_banking_cashflow_ratio") is None or pd.isna(
        row.get("open_banking_cashflow_ratio")
    )
    deltas = [
        (feat, float(predicted_pd - base_pd))
        for feat, base_pd in zip(features, base_pds, strict=True)
    ]
    deltas.sort(key=lambda item: abs(item[1]), reverse=True)

    reasons: list[str] = []
    for feat, delta in deltas:
        if abs(delta) < 0.002:
            continue
        direction = "increases" if delta > 0 else "reduces"
        val = row.get(feat)
        val_str = (
            "bridged v1 proxy"
            if (feat == "open_banking_cashflow_ratio" and is_legacy_v1)
            else f"{val}"
        )
        reasons.append(
            f"{_LOCAL_XAI_LABELS[feat]} ({val_str}) {direction} PD by {delta * 100:+.1f} pp"
        )
        if len(reasons) == 3:
            break
    if is_legacy_v1 and len(reasons) < 3:
        reasons.append("Legacy v1 schema bridged via deterministic DTI cashflow proxy (Pattern 23)")
    if not reasons:
        reasons.append(
            f"Profile aligned with portfolio baseline (calibrated PD={predicted_pd:.2%})"
        )
    return reasons[:3]


def explain_applications_batch(
    rows: list[dict],
    predicted_pds: np.ndarray | list[float],
    model: Pipeline | None = None,
) -> list[list[str]]:
    """Pattern 29 (Local Explainability): vectorized batch leave-one-out PD attributions.

    Executes a single `model.predict_proba` call across all `(n_rows * n_features)` perturbations
    instead of one inference call per application.
    """
    if not rows:
        return []
    preds = np.asarray(predicted_pds, dtype=float)
    if model is None:
        return [
            explain_single_application(row, float(p), model=None)
            for row, p in zip(rows, preds, strict=True)
        ]

    features = list(_LOCAL_XAI_BASELINE.keys())
    n_feat = len(features)
    perturbed_rows: list[dict] = []
    for row in rows:
        for feat in features:
            clone = dict(row)
            clone[feat] = _LOCAL_XAI_BASELINE[feat]
            perturbed_rows.append(clone)

    all_base_pds = model.predict_proba(pd.DataFrame(perturbed_rows))[:, 1]
    explanations: list[list[str]] = []
    for idx, (row, pred_pd) in enumerate(zip(rows, preds, strict=True)):
        slice_pds = all_base_pds[idx * n_feat : (idx + 1) * n_feat]
        explanations.append(_format_model_reasons(row, float(pred_pd), features, slice_pds))
    return explanations


def explain_single_application(
    row: dict,
    predicted_pd: float,
    model: Pipeline | None = None,
) -> list[str]:
    """Pattern 29 (Local Explainability): model-driven leave-one-out PD attributions.

    When `model` is provided, computes exact marginal delta-PD by perturbing each key feature
    to its portfolio baseline in a single vectorized call. Falls back to domain rules if
    `model` is omitted.
    """
    is_legacy_v1 = row.get("open_banking_cashflow_ratio") is None or pd.isna(
        row.get("open_banking_cashflow_ratio")
    )

    if model is not None:
        return explain_applications_batch([row], [predicted_pd], model=model)[0]

    reasons = []
    if float(row["credit_score"]) < 620:
        reasons.append(f"Low credit score ({int(row['credit_score'])}) increases default risk")
    elif float(row["credit_score"]) >= 720:
        reasons.append(f"Strong credit score ({int(row['credit_score'])}) reduces default risk")

    if float(row["dti_ratio"]) > 0.40:
        reasons.append(f"Elevated debt-to-income ratio ({float(row['dti_ratio']):.2f})")
    if int(row["delinquencies_2y"]) >= 1:
        reasons.append(f"Recent delinquencies ({int(row['delinquencies_2y'])} in last 2y)")
    if is_legacy_v1:
        reasons.append("Legacy v1 schema bridged via deterministic DTI cashflow proxy (Pattern 23)")
    elif float(row["open_banking_cashflow_ratio"]) < 0.70:
        reasons.append(
            f"Tight open-banking cashflow ratio ({float(row['open_banking_cashflow_ratio']):.2f})"
        )

    if not reasons:
        reasons.append(f"Balanced borrower risk profile (calibrated PD={predicted_pd:.2%})")
    return reasons[:3]


def audit_fairness_slices(
    test_df: pd.DataFrame,
    pd_probs: np.ndarray,
    slice_cols: tuple[str, ...] = ("age_group", "region"),
    econ: CreditEconomics = DEFAULT_ECONOMICS,
) -> pd.DataFrame:
    """Pattern 30 (Fairness Lens): slice-based audit for Disparate Impact (80% rule) & Equal Opportunity."""
    triage = apply_three_way_triage(test_df, pd_probs, econ=econ, use_neutral_class=True)
    df = test_df.copy()
    df["decision"] = triage["decision"].to_numpy()
    df["predicted_pd"] = triage["predicted_pd"].to_numpy()
    df["funded"] = (df["decision"] != "DECLINE").astype(int)

    rows = []
    for col in slice_cols:
        grp_stats = []
        for val, sub in df.groupby(col):
            approval_rate = float(sub["funded"].mean())
            good_mask = sub["default"] == 0
            bad_mask = sub["default"] == 1
            # Equal Opportunity (TPR on creditworthy borrowers: P(Funded | Good))
            tpr_good = float(sub.loc[good_mask, "funded"].mean()) if good_mask.any() else 0.0
            fpr_bad = float(sub.loc[bad_mask, "funded"].mean()) if bad_mask.any() else 0.0
            grp_stats.append(
                (
                    str(val),
                    len(sub),
                    approval_rate,
                    tpr_good,
                    fpr_bad,
                    float(sub["predicted_pd"].mean()),
                )
            )

        max_appr = max(g[2] for g in grp_stats) if grp_stats else 1.0
        for val, n, appr, tpr, fpr, mean_pd in grp_stats:
            di_ratio = appr / max(max_appr, 1e-9)
            rows.append(
                {
                    "slice_dimension": col,
                    "group": val,
                    "n_samples": int(n),
                    "funded_rate_pct": round(appr * 100.0, 2),
                    "disparate_impact_ratio": round(di_ratio, 3),
                    "passes_80pct_rule": bool(di_ratio >= 0.80),
                    "equal_opportunity_tpr_pct": round(tpr * 100.0, 2),
                    "false_positive_funding_pct": round(fpr * 100.0, 2),
                    "mean_predicted_pd_pct": round(mean_pd * 100.0, 2),
                }
            )
    return pd.DataFrame(rows)


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) for Pattern 18 (Continued Model Evaluation)."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_pct = np.histogram(exp, bins=edges)[0] / max(len(exp), 1)
    act_pct = np.histogram(act, bins=edges)[0] / max(len(act), 1)
    eps = 1e-6
    return float(np.sum((act_pct - exp_pct) * np.log((act_pct + eps) / (exp_pct + eps))))


def evaluate_production_drift(
    ref_df: pd.DataFrame,
    prod_df: pd.DataFrame,
    ref_pd: np.ndarray,
    prod_pd: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, bool | float | int]]:
    """Pattern 18 (Continued Model Evaluation): PSI + KS 2-sample drift monitoring & retrain gate."""
    monitor_cols = [
        "credit_score",
        "dti_ratio",
        "annual_income_usd",
        "loan_amount_usd",
        "delinquencies_2y",
        "open_banking_cashflow_ratio",
    ]
    rows = []
    for col in monitor_cols:
        psi_val = compute_psi(ref_df[col].to_numpy(), prod_df[col].to_numpy())
        ks_stat, ks_p = stats.ks_2samp(ref_df[col].dropna(), prod_df[col].dropna())
        status = "CRITICAL" if psi_val >= 0.25 else ("WARNING" if psi_val >= 0.10 else "STABLE")
        rows.append(
            {
                "signal": col,
                "psi": round(psi_val, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 6),
                "status": status,
            }
        )

    # Track schema v2 coverage shift (Pattern 23 legacy rate monitoring)
    ref_v2 = ref_df["open_banking_cashflow_ratio"].notna().astype(float).to_numpy()
    prod_v2 = prod_df["open_banking_cashflow_ratio"].notna().astype(float).to_numpy()
    v2_delta = abs(float(prod_v2.mean() - ref_v2.mean()))
    v2_status = "CRITICAL" if v2_delta >= 0.20 else ("WARNING" if v2_delta >= 0.10 else "STABLE")
    rows.append(
        {
            "signal": "schema_v2_coverage_delta",
            "psi": round(v2_delta, 4),
            "ks_stat": round(v2_delta, 4),
            "ks_pvalue": 1.0,
            "status": v2_status,
        }
    )

    pd_psi = compute_psi(ref_pd, prod_pd)
    pd_ks, pd_p = stats.ks_2samp(ref_pd, prod_pd)
    pd_status = "CRITICAL" if pd_psi >= 0.25 else ("WARNING" if pd_psi >= 0.10 else "STABLE")
    rows.append(
        {
            "signal": "predicted_pd",
            "psi": round(pd_psi, 4),
            "ks_stat": round(float(pd_ks), 4),
            "ks_pvalue": round(float(pd_p), 6),
            "status": pd_status,
        }
    )

    drift_df = pd.DataFrame(rows)
    n_critical = int((drift_df["status"] == "CRITICAL").sum())
    retrain_triggered = bool(pd_psi >= 0.25 or n_critical >= 2)
    summary = {
        "predicted_pd_psi": round(pd_psi, 4),
        "n_critical_features": n_critical,
        "retrain_triggered": retrain_triggered,
    }
    return drift_df, summary


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest for Pattern 27 integrity verification."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_sha256 = compute_file_sha256


def write_run_manifest(
    processed_dir: Path,
    model_path: Path,
    val_metrics: dict[str, float],
    drift_summary: dict[str, bool | float | int],
    econ: CreditEconomics = DEFAULT_ECONOMICS,
) -> Path:
    """Pattern 27 (Model Versioning): auditable SHA-256 manifest for model & data lineage."""
    artifacts = {}
    for p in sorted(processed_dir.glob("*")):
        if p.is_file() and p.name != "run_manifest.json":
            artifacts[p.name] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    if model_path.exists():
        artifacts[f"models/{model_path.name}"] = {
            "bytes": model_path.stat().st_size,
            "sha256": _sha256(model_path),
        }

    manifest = {
        "service": "ml-design-patterns-credit-risk",
        "model_version": MODEL_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "economics": asdict(econ),
        "validation_metrics": val_metrics,
        "drift_gate": drift_summary,
        "artifacts": artifacts,
    }
    out = processed_dir / "run_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def load_run_manifest(manifest_path: Path) -> dict:
    """Load Pattern 27 run manifest metadata if available."""
    if not manifest_path.exists():
        return {"model_version": MODEL_VERSION, "artifacts": {}}
    return json.loads(manifest_path.read_text(encoding="utf-8"))
