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
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from .config import DEFAULT_ECONOMICS, RANDOM_STATE, CreditEconomics
from .features import build_preprocessing_pipeline


def heuristic_benchmark_pd(df: pd.DataFrame) -> np.ndarray:
    """Pattern 28 (Heuristic Benchmark): transparent domain rule-of-thumb baseline.

    Every ML model must beat this simple heuristic on ROC-AUC, PR-AUC, and net portfolio P&L.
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

    - Base learners use `class_weight='balanced'` to handle ~15.8% minority default rate.
    - Post-training Platt (sigmoid) calibration on the holdout validation split restores true
      prior probabilities without introducing isotonic step-function ties that hurt PR-AUC.
    """
    y_train = train_df["default"].to_numpy(dtype=int)
    y_val = val_df["default"].to_numpy(dtype=int)

    preprocessor = build_preprocessing_pipeline()
    X_train_t = preprocessor.fit_transform(train_df, y_train)
    X_val_t = preprocessor.transform(val_df)

    base_estimators = [
        (
            "lr",
            LogisticRegression(
                max_iter=500, class_weight="balanced", alpha=30.0, random_state=seed
            ),
        ),
        (
            "hgb",
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.04,
                max_iter=120,
                l2_regularization=5.0,
                min_samples_leaf=40,
                class_weight="balanced",
                random_state=seed,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=6,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ]
    stacker = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=500, random_state=seed),
        cv=5,
        passthrough=False,
    )
    stacker.fit(X_train_t, y_train)

    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(stacker), method="sigmoid")
    calibrated.fit(X_val_t, y_val)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", calibrated),
        ]
    )

    val_pd = pipeline.predict_proba(val_df)[:, 1]
    heur_pd = heuristic_benchmark_pd(val_df)
    metrics = {
        "val_roc_auc": round(float(roc_auc_score(y_val, val_pd)), 4),
        "val_pr_auc": round(float(average_precision_score(y_val, val_pd)), 4),
        "val_brier_score": round(float(brier_score_loss(y_val, val_pd)), 4),
        "heuristic_val_roc_auc": round(float(roc_auc_score(y_val, heur_pd)), 4),
        "heuristic_val_pr_auc": round(float(average_precision_score(y_val, heur_pd)), 4),
        "heuristic_val_brier_score": round(float(brier_score_loss(y_val, heur_pd)), 4),
    }
    return pipeline, metrics


def apply_three_way_triage(
    df: pd.DataFrame,
    pd_probs: np.ndarray,
    econ: CreditEconomics = DEFAULT_ECONOMICS,
    use_neutral_class: bool = True,
) -> pd.DataFrame:
    """Pattern 5 (Reframing: PD -> Expected Value) + Patterns 8-9 (Cascade + Neutral Class Triage).

    Combines Straight-Through Processing (STP) for clear low-risk borrowers (`p < triage_approve_max_pd`)
    with Expected-Value Reframing for uncertain loans:
    - APPROVE:        instant STP when `p < triage_approve_max_pd` & `V_approve > 0`
                      (or small loans where `V_approve >= V_neutral > 0`)
    - NEUTRAL_REVIEW: gray-zone loans where `V_neutral > max(0, V_approve)`
    - DECLINE:        when `max(V_approve, V_neutral) <= 0`
    """
    ead = df["loan_amount_usd"].to_numpy(dtype=float)
    p = np.asarray(pd_probs, dtype=float)
    expected_loss = p * econ.loss_given_default * ead
    expected_approve_profit = (1.0 - p) * econ.net_interest_margin_rate * ead - expected_loss
    expected_neutral_profit = (
        (1.0 - p) * econ.net_interest_margin_rate * ead
        - p * (1.0 - econ.manual_review_default_reduction) * econ.loss_given_default * ead
        - econ.manual_review_cost_usd
    )

    if use_neutral_class:
        stp_approve = (p < econ.triage_approve_max_pd) & (expected_approve_profit > 0.0)
        neutral_best = (
            (~stp_approve)
            & (expected_neutral_profit > 0.0)
            & (expected_neutral_profit > expected_approve_profit)
        )
        fallback_approve = (~stp_approve) & (~neutral_best) & (expected_approve_profit > 0.0)
        decisions = np.select(
            [stp_approve | fallback_approve, neutral_best],
            ["APPROVE", "NEUTRAL_REVIEW"],
            default="DECLINE",
        )
    else:
        decisions = np.where(expected_approve_profit > 0.0, "APPROVE", "DECLINE")

    chosen_expected_profit = np.select(
        [decisions == "APPROVE", decisions == "NEUTRAL_REVIEW"],
        [expected_approve_profit, expected_neutral_profit],
        default=0.0,
    )

    return pd.DataFrame(
        {
            "application_id": df["application_id"].to_numpy(),
            "predicted_pd": np.round(p, 4),
            "expected_loss_usd": np.round(expected_loss, 2),
            "expected_net_profit_usd": np.round(chosen_expected_profit, 2),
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
    """Evaluate realized financial P&L (USD) on labeled holdout test set (vectorized)."""
    triage = apply_three_way_triage(df, pd_probs, econ=econ, use_neutral_class=use_neutral_class)
    y_true = df["default"].to_numpy(dtype=int)
    ead = df["loan_amount_usd"].to_numpy(dtype=float)
    dec = triage["decision"].to_numpy()

    is_approve = dec == "APPROVE"
    is_neutral = dec == "NEUTRAL_REVIEW"
    is_default = y_true == 1

    approve_pnl = np.where(
        is_default, -econ.loss_given_default * ead, econ.net_interest_margin_rate * ead
    )
    neutral_pnl = np.where(
        is_default,
        -econ.manual_review_cost_usd
        - (1.0 - econ.manual_review_default_reduction) * econ.loss_given_default * ead,
        econ.net_interest_margin_rate * ead - econ.manual_review_cost_usd,
    )
    realized_pnl = np.select([is_approve, is_neutral], [approve_pnl, neutral_pnl], default=0.0)

    # Effective funded loans & defaults after human analyst catches `manual_review_default_reduction`
    residual_factor = 1.0 - econ.manual_review_default_reduction
    effective_defaults = float(
        np.sum(is_approve & is_default) + residual_factor * np.sum(is_neutral & is_default)
    )
    effective_funded = float(
        np.sum(is_approve)
        + np.sum(is_neutral & (~is_default))
        + residual_factor * np.sum(is_neutral & is_default)
    )
    default_rate_funded = effective_defaults / effective_funded if effective_funded > 0 else 0.0

    return {
        "policy": policy_name,
        "n_applications": len(df),
        "approve_pct": round(float(is_approve.mean() * 100.0), 1),
        "neutral_review_pct": round(float(is_neutral.mean() * 100.0), 1),
        "decline_pct": round(float((dec == "DECLINE").mean() * 100.0), 1),
        "default_rate_funded_pct": round(default_rate_funded * 100.0, 2),
        "roc_auc": round(float(roc_auc_score(y_true, pd_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, pd_probs)), 4),
        "realized_portfolio_pnl_usd": round(float(realized_pnl.sum()), 2),
        "pnl_per_application_usd": round(float(realized_pnl.mean()), 2),
    }
