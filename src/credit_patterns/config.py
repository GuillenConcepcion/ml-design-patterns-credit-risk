"""Domain configuration, credit unit economics, and project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DASHBOARD_DIR = PROJECT_ROOT / "reports" / "dashboard"

RANDOM_STATE = 42
MODEL_VERSION = "v1.1.0-champion"


@dataclass(frozen=True)
class CreditEconomics:
    """Financial unit economics for expected-loss reframing (Pattern 5) & 3-way triage (Patterns 8-9)."""

    net_interest_margin_rate: float = 0.14  # Net profit rate on performing loan
    loss_given_default: float = 0.65  # LGD fraction lost when borrower defaults
    manual_review_cost_usd: float = 45.0  # Analyst underwriting cost for Neutral Class
    manual_review_default_reduction: float = 0.45  # Risk reduction achieved by human review
    triage_approve_max_pd: float = 0.12  # Auto-Approve below this calibrated PD
    triage_decline_min_pd: float = 0.28  # Auto-Decline above this calibrated PD (middle = Neutral)


@dataclass(frozen=True)
class DataContractBounds:
    """Single source of truth for feature validation bounds shared by CLI contract and FastAPI."""

    credit_score_min: float = 300.0
    credit_score_max: float = 850.0
    annual_income_min_usd: float = 1_000.0
    annual_income_max_usd: float = 5_000_000.0
    loan_amount_min_usd: float = 500.0
    loan_amount_max_usd: float = 500_000.0
    dti_min: float = 0.0
    dti_max: float = 1.5
    delinquencies_min: int = 0
    delinquencies_max: int = 20
    cashflow_min: float = 0.05
    cashflow_max: float = 5.0


DEFAULT_ECONOMICS = CreditEconomics()
DEFAULT_BOUNDS = DataContractBounds()

PATTERN_CATALOG: tuple[dict[str, str], ...] = (
    {"id": "P1", "name": "Hashed Feature", "cat": "Data Representation", "module": "features.py"},
    {"id": "P3", "name": "Feature Cross", "cat": "Data Representation", "module": "features.py"},
    {
        "id": "P5",
        "name": "Reframing (PD -> Expected Loss)",
        "cat": "Problem Representation",
        "module": "modeling.py",
    },
    {
        "id": "P7",
        "name": "Ensembles (Stacking)",
        "cat": "Problem Representation",
        "module": "modeling.py",
    },
    {
        "id": "P8",
        "name": "Cascade (PD -> Triage)",
        "cat": "Problem Representation",
        "module": "modeling.py",
    },
    {
        "id": "P9",
        "name": "Neutral Class (Manual Review)",
        "cat": "Problem Representation",
        "module": "modeling.py",
    },
    {
        "id": "P10",
        "name": "Rebalancing + Calibration",
        "cat": "Problem Representation",
        "module": "modeling.py",
    },
    {
        "id": "P16",
        "name": "Stateless Serving Function",
        "cat": "Resilient Serving",
        "module": "api.py",
    },
    {"id": "P17", "name": "Batch Serving", "cat": "Resilient Serving", "module": "cli.py"},
    {
        "id": "P18",
        "name": "Continued Model Evaluation (Drift)",
        "cat": "Resilient Serving",
        "module": "governance.py",
    },
    {"id": "P20", "name": "Keyed Predictions", "cat": "Resilient Serving", "module": "api.py"},
    {
        "id": "P21",
        "name": "Transform (Zero Skew Pipeline)",
        "cat": "Reproducibility",
        "module": "features.py",
    },
    {
        "id": "P22",
        "name": "Repeatable Splitting (Entity Hash)",
        "cat": "Reproducibility",
        "module": "data.py",
    },
    {
        "id": "P23",
        "name": "Bridged Schema (v1 -> v2)",
        "cat": "Reproducibility",
        "module": "data.py",
    },
    {"id": "P25", "name": "Workflow Pipeline", "cat": "Reproducibility", "module": "cli.py"},
    {
        "id": "P27",
        "name": "Model Versioning (SHA-256 Manifest)",
        "cat": "Reproducibility",
        "module": "governance.py",
    },
    {"id": "P28", "name": "Heuristic Benchmark", "cat": "Responsible AI", "module": "modeling.py"},
    {
        "id": "P29",
        "name": "Explainable Predictions",
        "cat": "Responsible AI",
        "module": "governance.py",
    },
    {
        "id": "P30",
        "name": "Fairness Lens (Slice Audit)",
        "cat": "Responsible AI",
        "module": "governance.py",
    },
)
