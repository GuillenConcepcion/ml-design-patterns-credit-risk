"""Pattern 1 (Hashed Feature), Pattern 3 (Feature Cross) & Pattern 21 (Transform Pipeline)."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import apply_bridged_schema

NUMERIC_BASE_COLS = [
    "credit_score",
    "annual_income_usd",
    "loan_amount_usd",
    "dti_ratio",
    "delinquencies_2y",
    "open_banking_cashflow_ratio",
    "schema_v2_available",
    "loan_to_income_ratio",
]

CATEGORICAL_LOW_COLS = [
    "employment_type",
    "region",
    "income_x_employment",
    "dti_x_grade",
]

HASHED_HIGH_CARD_COLS = [
    "merchant_industry_hash",
    "zip_code_hash",
]


class CreditPatternFeatureBuilder(BaseEstimator, TransformerMixin):
    """Encapsulates Pattern 23 (Bridged Schema), Pattern 1 (Hashed Feature) & Pattern 3 (Feature Cross).

    Embedding this transformer inside the sklearn Pipeline implements Pattern 21 (Transform),
    guaranteeing zero training-serving skew between offline notebooks/CLI and online FastAPI.
    """

    def __init__(self, n_industry_buckets: int = 8, n_zip_buckets: int = 8) -> None:
        self.n_industry_buckets = n_industry_buckets
        self.n_zip_buckets = n_zip_buckets

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> CreditPatternFeatureBuilder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = apply_bridged_schema(X)
        df["loan_to_income_ratio"] = df["loan_amount_usd"] / np.maximum(
            df["annual_income_usd"], 1.0
        )

        # Pattern 3: Feature Crosses (nonlinear domain interactions)
        income_band = pd.cut(
            df["annual_income_usd"],
            bins=[0.0, 40_000.0, 80_000.0, 140_000.0, 1e9],
            labels=["low", "mid", "high", "affluent"],
        ).astype(str)
        df["income_x_employment"] = income_band + "__x__" + df["employment_type"].astype(str)

        dti_bucket = pd.cut(
            df["dti_ratio"],
            bins=[-1.0, 0.25, 0.40, 10.0],
            labels=["safe_dti", "mod_dti", "high_dti"],
        ).astype(str)
        credit_grade = pd.cut(
            df["credit_score"],
            bins=[0.0, 600.0, 680.0, 740.0, 900.0],
            labels=["subprime", "near_prime", "prime", "super_prime"],
        ).astype(str)
        df["dti_x_grade"] = dti_bucket + "__x__" + credit_grade

        # Pattern 1: Deterministic Hashed Features (cold-start safe for unseen production categories)
        df["merchant_industry_hash"] = (
            df["merchant_industry"]
            .astype(str)
            .map(lambda s: f"ib_{zlib.crc32(s.encode('utf-8')) % self.n_industry_buckets}")
        )
        df["zip_code_hash"] = (
            df["zip_code"]
            .astype(str)
            .map(lambda s: f"zb_{zlib.crc32(s.encode('utf-8')) % self.n_zip_buckets}")
        )
        return df


def build_preprocessing_pipeline() -> Pipeline:
    """Build Pattern 21 (Transform) end-to-end preprocessing pipeline."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    col_tf = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_BASE_COLS),
            ("cat", cat_pipe, CATEGORICAL_LOW_COLS + HASHED_HIGH_CARD_COLS),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("pattern_features", CreditPatternFeatureBuilder()),
            ("column_transform", col_tf),
        ]
    )
