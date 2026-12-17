"""Pattern 16 (Stateless Serving Function) & Pattern 20 (Keyed Predictions) via FastAPI + Pydantic V2."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import DEFAULT_ECONOMICS, MODELS_DIR, REPORTS_DASHBOARD_DIR
from .governance import explain_single_application
from .modeling import apply_three_way_triage

logger = logging.getLogger("credit_patterns.api")

DEFAULT_MODEL_PATH = MODELS_DIR / "credit_champion_pipeline.joblib"
DEFAULT_DASHBOARD_PATH = REPORTS_DASHBOARD_DIR / "credit_patterns_dashboard.html"


class LoanApplicationRequest(BaseModel):
    """Pydantic V2 contract supporting Pattern 20 (Keyed) & Pattern 23 (Bridged Schema v1/v2)."""

    application_id: str = Field(default="APP-API-001")
    applicant_id: str = Field(default="CUST-90001")
    credit_score: float = Field(ge=300.0, le=850.0, default=685.0)
    annual_income_usd: float = Field(gt=1000.0, le=5_000_000.0, default=72_000.0)
    loan_amount_usd: float = Field(gt=500.0, le=500_000.0, default=18_000.0)
    dti_ratio: float = Field(ge=0.01, le=1.5, default=0.31)
    delinquencies_2y: int = Field(ge=0, le=20, default=0)
    employment_type: str = Field(default="Full-Time")
    merchant_industry: str = Field(default="IND-014")
    zip_code: str = Field(default="ZIP-1042")
    age_group: str = Field(default="30-44")
    region: str = Field(default="Metro-North")
    open_banking_cashflow_ratio: float | None = Field(default=None, ge=0.05, le=5.0)


class KeyedLoanDecisionResponse(BaseModel):
    """Pattern 20 (Keyed Predictions) + Pattern 5 (Reframing) + Pattern 9 (Neutral Class) + Pattern 29 (XAI)."""

    application_id: str
    model_version: str
    predicted_pd: float
    expected_loss_usd: float
    expected_net_profit_usd: float
    decision: str
    top_risk_drivers: list[str]


class BatchScoreRequest(BaseModel):
    applications: list[LoanApplicationRequest] = Field(min_length=1, max_length=200)


class BatchScoreResponse(BaseModel):
    count: int
    decisions: list[KeyedLoanDecisionResponse]


def create_app(model_path: Path = DEFAULT_MODEL_PATH) -> FastAPI:
    app = FastAPI(
        title="ML Design Patterns Credit Risk & Triage API",
        version="1.0.0",
        description="Stateless Serving (P16), Keyed Predictions (P20), Transform (P21), Bridged Schema (P23) & 3-Way Triage (P5/P8/P9).",
    )
    model_cache: dict[str, object] = {}

    def _get_model():  # type: ignore[no-untyped-def]
        if "model" not in model_cache:
            if not model_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail="Champion model not found. Run `uv run python -m credit_patterns.cli` first.",
                )
            model_cache["model"] = joblib.load(model_path)
        return model_cache["model"]

    @app.middleware("http")
    async def timing_and_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                }
            )
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "ml-design-patterns-credit-risk", "model_version": "v1.0.0-champion"}

    @app.get("/dashboard", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not DEFAULT_DASHBOARD_PATH.exists():
            raise HTTPException(status_code=404, detail="Dashboard not generated yet.")
        return HTMLResponse(content=DEFAULT_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.post("/v1/score", response_model=KeyedLoanDecisionResponse)
    def score_single(req: LoanApplicationRequest) -> KeyedLoanDecisionResponse:
        model = _get_model()
        row = req.model_dump()
        df = pd.DataFrame([row])
        pd_prob = float(model.predict_proba(df)[:, 1][0])
        triage = apply_three_way_triage(df, pd.Series([pd_prob]).to_numpy(), econ=DEFAULT_ECONOMICS).iloc[0]
        return KeyedLoanDecisionResponse(
            application_id=req.application_id,
            model_version="v1.0.0-champion",
            predicted_pd=float(triage["predicted_pd"]),
            expected_loss_usd=float(triage["expected_loss_usd"]),
            expected_net_profit_usd=float(triage["expected_net_profit_usd"]),
            decision=str(triage["decision"]),
            top_risk_drivers=explain_single_application(row, pd_prob),
        )

    @app.post("/v1/score-batch", response_model=BatchScoreResponse)
    def score_batch(req: BatchScoreRequest) -> BatchScoreResponse:
        model = _get_model()
        rows = [a.model_dump() for a in req.applications]
        df = pd.DataFrame(rows)
        pd_probs = model.predict_proba(df)[:, 1]
        triage_df = apply_three_way_triage(df, pd_probs, econ=DEFAULT_ECONOMICS)
        decisions = [
            KeyedLoanDecisionResponse(
                application_id=str(triage_df.iloc[i]["application_id"]),
                model_version="v1.0.0-champion",
                predicted_pd=float(triage_df.iloc[i]["predicted_pd"]),
                expected_loss_usd=float(triage_df.iloc[i]["expected_loss_usd"]),
                expected_net_profit_usd=float(triage_df.iloc[i]["expected_net_profit_usd"]),
                decision=str(triage_df.iloc[i]["decision"]),
                top_risk_drivers=explain_single_application(rows[i], float(pd_probs[i])),
            )
            for i in range(len(rows))
        ]
        return BatchScoreResponse(count=len(decisions), decisions=decisions)

    return app


app = create_app()
