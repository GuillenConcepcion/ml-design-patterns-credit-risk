"""Pattern 28 (Heuristic Benchmark), Pattern 10 (Rebalancing), Pattern 7 (Ensembles), Pattern 5 (Reframing) & Patterns 8-9 (Cascade + Neutral Class)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from .config import DEFAULT_ECONOMICS, RANDOM_STATE, CreditEconomics
from .features import build_preprocessing_pipeline


def heuristic_benchmark_pd(df: pd.DataFrame) -> np.ndarray:
    """Pattern 28 (Heuristic Benchmark): transparent domain rule-of-thumb baseline.

    Every ML model must beat this simple heuristic on PR-AUC and net portfolio P&L.
    """
    score_risk = np.clip((680.0 - df["credit_score"].to_numpy(dtype=float)) / 350.0, 0.0, 0.55)
    dti_risk = np.clip((df["dti_ratio"].to_numpy(dtype=float) - 0.25) * 0.75, 0.0, 0.35)
    delinq_risk = np.clip(df["delinquencies_2y"].to_numpy(dtype=float) * 0.08, 0.0, 0.25)
    return np.clip(0.04 + score_risk + dti_risk + delinq_risk, 0.01, 0.95)


def train_rebalanced_stacking_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seed: int = RANDOM_STATE,
) -> tuple[Pipeline, dict[str, float]]:
    """Train Pattern 21 (Transform) + Pattern 10 (Rebalancing) + Pattern 7 (Stacking Ensemble).

    - Base learners use `class_weight='balanced'` to handle ~12% minority default rate.
    - Post-training isotonic calibration restores true prior probabilities for financial reframing.
    """
    y_train = train_df["default"].to_numpy(dtype=int)
    y_val = val_df["default"].to_numpy(dtype=int)

    base_estimators = [
        ("lr", LogisticRegression(max_iter=500, class_weight="balanced", C=0.8, random_state=seed)),
        (
            "hgb",
            HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.06, max_iter=120, class_weight="balanced", random_state=seed
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=120, max_depth=8, min_samples_leaf=15, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
        ),
    ]
    stacker = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=500, C=1.0, random_state=seed),
        cv=3,
        passthrough=False,
    )
    calibrated = CalibratedClassifierCV(estimator=stacker, method="isotonic", cv=3)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            ("classifier", calibrated),
        ]
    )
    pipeline.fit(train_df, y_train)

    val_pd = pipeline.predict_proba(val_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(val_df)
    metrics = {
        "val_roc_auc": round(float(roc_auc_score(y_val, val_pd)), 4),
        "val_pr_auc": round(float(average_precision_score(y_val, val_pd)), 4),
        "val_brier_score": round(float(brier_score_loss(y_val, val_pd)), 4),
        "heuristic_val_roc_auc": round(float(roc_auc_score(y_val, heur_pd)), 4),
        "heuristic_val_pr_auc": round(float(average_precision_score(y_val, heur_pd)), 4),
    }
    return pipeline, metrics


def apply_three_way_triage(
    df: pd.DataFrame,
    pd_probs: np.ndarray,
    econ: CreditEconomics = DEFAULT_ECONOMICS,
    use_neutral_class: bool = True,
) -> pd.DataFrame:
    """Pattern 5 (Reframing: PD -> Expected Loss) + Patterns 8-9 (Cascade + Neutral Class Triage)."""
    ead = df["loan_amount_usd"].to_numpy(dtype=float)
    p = np.asarray(pd_probs, dtype=float)
    expected_loss = p * econ.loss_given_default * ead
    expected_net_profit = (1.0 - p) * econ.net_interest_margin_rate * ead - expected_loss

    if use_neutral_class:
        decisions = np.where(
            p < econ.triage_approve_max_pd,
            "APPROVE",
            np.where(p >= econ.triage_decline_min_pd, "DECLINE", "NEUTRAL_REVIEW"),
        )
    else:
        cutoff = 0.5 * (econ.triage_approve_max_pd + econ.triage_decline_min_pd)
        decisions = np.where(p < cutoff, "APPROVE", "DECLINE")

    return pd.DataFrame(
        {
            "application_id": df["application_id"].to_numpy(),
            "predicted_pd": np.round(p, 4),
            "expected_loss_usd": np.round(expected_loss, 2),
            "expected_net_profit_usd": np.round(expected_net_profit, 2),
            "decision": decisions,
        }
    )


def evaluate_financial_portfolio(
    df: pd.DataFrame,
    pd_probs: np.ndarray,
    policy_name: str,
    econ: CreditEconomics = DEFAULT_ECONOMICS,
    use_neutral_class: bool = True,
) -> dict[str, float | int | str]:
    """Evaluate realized financial P&L (USD) on labeled holdout test set."""
    triage = apply_three_way_triage(df, pd_probs, econ=econ, use_neutral_class=use_neutral_class)
    y_true = df["default"].to_numpy(dtype=int)
    ead = df["loan_amount_usd"].to_numpy(dtype=float)
    dec = triage["decision"].to_numpy()

    realized_pnl = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        if dec[i] == "APPROVE":
            realized_pnl[i] = (
                -econ.loss_given_default * ead[i] if y_true[i] == 1 else econ.net_interest_margin_rate * ead[i]
            )
        elif dec[i] == "NEUTRAL_REVIEW":
            # Human underwriter catches a fraction of bad loans for a fixed review cost
            if y_true[i] == 1:
                # Caught defaults are declined; residual uncaught defaults incur LGD
                realized_pnl[i] = -econ.manual_review_cost_usd - (
                    (1.0 - econ.manual_review_default_reduction) * econ.loss_given_default * ead[i]
                )
            else:
                realized_pnl[i] = econ.net_interest_margin_rate * ead[i] - econ.manual_review_cost_usd
        else:
            realized_pnl[i] = 0.0

    approved_mask = dec != "DECLINE"
    default_rate_approved = float(y_true[approved_mask].mean()) if approved_mask.any() else 0.0
    return {
        "policy": policy_name,
        "n_applications": len(df),
        "approve_pct": round(float((dec == "APPROVE").mean() * 100.0), 1),
        "neutral_review_pct": round(float((dec == "NEUTRAL_REVIEW").mean() * 100.0), 1),
        "decline_pct": round(float((dec == "DECLINE").mean() * 100.0), 1),
        "default_rate_funded_pct": round(default_rate_approved * 100.0, 2),
        "roc_auc": round(float(roc_auc_score(y_true, pd_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, pd_probs)), 4),
        "realized_portfolio_pnl_usd": round(float(realized_pnl.sum()), 2),
        "pnl_per_application_usd": round(float(realized_pnl.mean()), 2),
    }
