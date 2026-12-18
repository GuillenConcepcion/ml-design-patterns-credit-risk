"""Data generation, Data Contracts, Pattern 22 (Repeatable Splitting) & Pattern 23 (Bridged Schema)."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .config import DEFAULT_BOUNDS, RANDOM_STATE, DataContractBounds

REQUIRED_COLUMNS = {
    "application_id",
    "applicant_id",
    "credit_score",
    "annual_income_usd",
    "loan_amount_usd",
    "dti_ratio",
    "delinquencies_2y",
    "employment_type",
    "merchant_industry",
    "zip_code",
    "age_group",
    "region",
    "open_banking_cashflow_ratio",
}


def generate_credit_dataset(
    n_samples: int = 5000,
    seed: int = RANDOM_STATE,
    drift_shift: bool = False,
) -> pd.DataFrame:
    """Generate realistic imbalanced credit applications (~15.8% default) with v1/v2 schema mix.

    - High-cardinality categoricals (`merchant_industry`, `zip_code`) exercise Pattern 1 (Hashed Feature).
    - Legacy v1 records (~25%) lack `open_banking_cashflow_ratio` to exercise Pattern 23 (Bridged Schema).
    - `drift_shift=True` simulates a macroeconomic stress batch for Pattern 18 (Continued Evaluation).
    """
    rng = np.random.default_rng(seed)

    applicant_ids = [f"CUST-{rng.integers(10000, 99999)}" for _ in range(n_samples)]
    app_ids = [f"APP-{i:06d}" for i in range(n_samples)]

    score_mean = 655.0 if drift_shift else 685.0
    credit_score = np.clip(rng.normal(score_mean, 72.0, size=n_samples), 420, 850).round(0)
    annual_income = np.clip(
        rng.lognormal(mean=10.95, sigma=0.45, size=n_samples), 18_000, 320_000
    ).round(2)
    loan_amount = np.clip(
        annual_income * rng.uniform(0.12, 0.55, size=n_samples), 2_000, 90_000
    ).round(2)
    dti_shift = 0.06 if drift_shift else 0.0
    dti_ratio = np.clip(rng.beta(2.6, 5.2, size=n_samples) + dti_shift, 0.05, 0.85).round(3)
    delinquencies = rng.poisson(lam=0.55 if drift_shift else 0.35, size=n_samples)

    employment_type = rng.choice(
        ["Full-Time", "Self-Employed", "Contractor", "Part-Time"],
        size=n_samples,
        p=[0.62, 0.18, 0.12, 0.08],
    )
    # High-cardinality categoricals for Pattern 1 (Hashed Feature)
    industries = [f"IND-{k:03d}" for k in range(1, 65)]
    zips = [f"ZIP-{k:04d}" for k in range(1000, 1250)]
    merchant_industry = rng.choice(industries, size=n_samples)
    zip_code = rng.choice(zips, size=n_samples)

    age_group = rng.choice(
        ["18-29", "30-44", "45-59", "60+"], size=n_samples, p=[0.22, 0.38, 0.27, 0.13]
    )
    region = rng.choice(
        ["Metro-North", "Metro-South", "Central", "Coastal"],
        size=n_samples,
        p=[0.32, 0.28, 0.22, 0.18],
    )

    # New v2 feature (missing in ~25% legacy v1 records -> Pattern 23 Bridged Schema)
    cashflow_ratio = np.clip(
        1.15 - 0.9 * dti_ratio + rng.normal(0.0, 0.18, size=n_samples), 0.10, 2.50
    ).round(3)
    legacy_mask = rng.random(n_samples) < 0.25
    cashflow_with_legacy = np.where(legacy_mask, np.nan, cashflow_ratio)

    # Structural default probability (~11-13% baseline) with realistic nonlinear interactions
    emp_risk = np.where(
        employment_type == "Part-Time", 0.55, np.where(employment_type == "Contractor", 0.25, 0.0)
    )
    ind_risk = np.array([0.35 if int(x.split("-")[1]) % 9 == 0 else 0.0 for x in merchant_industry])
    cross_risk = np.where((dti_ratio > 0.42) & (employment_type == "Self-Employed"), 0.55, 0.0)

    logit = (
        -2.35
        - 0.015 * (credit_score - 660.0)
        + 3.6 * (dti_ratio - 0.30)
        + 0.48 * delinquencies
        - 1.05 * (cashflow_ratio - 0.90)
        + emp_risk
        + ind_risk
        + cross_risk
        + rng.normal(0.0, 0.30, size=n_samples)
    )
    true_pd = 1.0 / (1.0 + np.exp(-logit))
    default_flag = rng.binomial(1, true_pd, size=n_samples)

    return pd.DataFrame(
        {
            "application_id": app_ids,
            "applicant_id": applicant_ids,
            "credit_score": credit_score,
            "annual_income_usd": annual_income,
            "loan_amount_usd": loan_amount,
            "dti_ratio": dti_ratio,
            "delinquencies_2y": delinquencies,
            "employment_type": employment_type,
            "merchant_industry": merchant_industry,
            "zip_code": zip_code,
            "age_group": age_group,
            "region": region,
            "open_banking_cashflow_ratio": cashflow_with_legacy,
            "default": default_flag,
        }
    )


def validate_credit_contract(
    df: pd.DataFrame,
    require_target: bool = False,
    bounds: DataContractBounds = DEFAULT_BOUNDS,
) -> None:
    """Enforce data contract before splitting or scoring using centralized bounds."""
    expected = set(REQUIRED_COLUMNS)
    if require_target:
        expected.add("default")
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Credit dataset missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Credit dataset must not be empty")
    if (df["loan_amount_usd"] <= 0).any() or (df["annual_income_usd"] <= 0).any():
        raise ValueError("loan_amount_usd and annual_income_usd must be > 0")
    if (df["loan_amount_usd"] > bounds.loan_amount_max_usd).any() or (
        df["annual_income_usd"] > bounds.annual_income_max_usd
    ).any():
        raise ValueError(
            f"loan_amount_usd must be <= {bounds.loan_amount_max_usd} and "
            f"annual_income_usd must be <= {bounds.annual_income_max_usd}"
        )
    if (
        (df["credit_score"] < bounds.credit_score_min)
        | (df["credit_score"] > bounds.credit_score_max)
    ).any():
        raise ValueError(
            f"credit_score must be within [{bounds.credit_score_min}, {bounds.credit_score_max}]"
        )
    if ((df["dti_ratio"] < bounds.dti_min) | (df["dti_ratio"] > bounds.dti_max)).any():
        raise ValueError(f"dti_ratio must be within [{bounds.dti_min}, {bounds.dti_max}]")
    if (
        (df["delinquencies_2y"] < bounds.delinquencies_min)
        | (df["delinquencies_2y"] > bounds.delinquencies_max)
    ).any():
        raise ValueError(
            f"delinquencies_2y must be within "
            f"[{bounds.delinquencies_min}, {bounds.delinquencies_max}]"
        )


def apply_bridged_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Pattern 23 (Bridged Schema): seamlessly bridge legacy v1 records missing open-banking cashflow.

    Adds an explicit `schema_v2_available` indicator and bridges missing v1 cashflow ratios
    with a deterministic structural proxy `clip(1.15 - 0.9 * dti_ratio, 0.15, 2.2)`.
    """
    out = df.copy()
    has_v2 = out["open_banking_cashflow_ratio"].notna()
    out["schema_v2_available"] = has_v2.astype(int)
    proxy = np.clip(1.15 - 0.9 * out["dti_ratio"].astype(float), 0.15, 2.20).round(3)
    out["open_banking_cashflow_ratio"] = out["open_banking_cashflow_ratio"].fillna(proxy)
    return out


def repeatable_entity_split(
    df: pd.DataFrame,
    entity_col: str = "applicant_id",
    train_pct: int = 70,
    val_pct: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pattern 22 (Repeatable Splitting): deterministic hash-based split by entity key.

    Guarantees:
    1. Same entity always lands in the same partition (zero entity leakage).
    2. Split is 100% invariant to row order, new data appends, and Python process hash seeds.
    """
    buckets = df[entity_col].astype(str).map(lambda k: zlib.crc32(k.encode("utf-8")) % 100)
    train_df = df.loc[buckets < train_pct].reset_index(drop=True)
    val_df = df.loc[(buckets >= train_pct) & (buckets < train_pct + val_pct)].reset_index(drop=True)
    test_df = df.loc[buckets >= train_pct + val_pct].reset_index(drop=True)
    return train_df, val_df, test_df
