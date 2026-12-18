"""Pattern 16 (Stateless Serving Function) & Pattern 20 (Keyed Predictions) via FastAPI + Pydantic V2."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .config import (
    DATA_PROCESSED_DIR,
    DEFAULT_BOUNDS,
    DEFAULT_ECONOMICS,
    MODEL_VERSION,
    MODELS_DIR,
    REPORTS_DASHBOARD_DIR,
)
from .governance import (
    compute_file_sha256,
    explain_applications_batch,
    explain_single_application,
    load_run_manifest,
)
from .modeling import apply_three_way_triage

logger = logging.getLogger("credit_patterns.api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

DEFAULT_MODEL_PATH = MODELS_DIR / "credit_champion_pipeline.joblib"
DEFAULT_MANIFEST_PATH = DATA_PROCESSED_DIR / "run_manifest.json"
DEFAULT_DASHBOARD_PATH = REPORTS_DASHBOARD_DIR / "credit_patterns_dashboard.html"


class LoanApplicationRequest(BaseModel):
    """Pydantic V2 contract supporting Pattern 20 (Keyed) & Pattern 23 (Bridged Schema v1/v2)."""

    application_id: str = Field(default="APP-API-001")
    applicant_id: str = Field(default="CUST-90001")
    credit_score: float = Field(
        ge=DEFAULT_BOUNDS.credit_score_min, le=DEFAULT_BOUNDS.credit_score_max, default=685.0
    )
    annual_income_usd: float = Field(
        gt=DEFAULT_BOUNDS.annual_income_min_usd,
        le=DEFAULT_BOUNDS.annual_income_max_usd,
        default=72_000.0,
    )
    loan_amount_usd: float = Field(
        gt=DEFAULT_BOUNDS.loan_amount_min_usd,
        le=DEFAULT_BOUNDS.loan_amount_max_usd,
        default=18_000.0,
    )
    dti_ratio: float = Field(ge=DEFAULT_BOUNDS.dti_min, le=DEFAULT_BOUNDS.dti_max, default=0.31)
    delinquencies_2y: int = Field(
        ge=DEFAULT_BOUNDS.delinquencies_min, le=DEFAULT_BOUNDS.delinquencies_max, default=0
    )
    # Free-form string intentionally accepted; OneHotEncoder(handle_unknown="ignore") handles cold-start values safely.
    employment_type: str = Field(default="Full-Time")
    merchant_industry: str = Field(default="IND-014")
    zip_code: str = Field(default="ZIP-1042")
    age_group: str = Field(default="30-44")
    region: str = Field(default="Metro-North")
    open_banking_cashflow_ratio: float | None = Field(
        default=None, ge=DEFAULT_BOUNDS.cashflow_min, le=DEFAULT_BOUNDS.cashflow_max
    )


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


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dashboard_path: Path = DEFAULT_DASHBOARD_PATH,
    shadow_model_path: Path | None = None,
) -> FastAPI:
    model_cache: dict[str, object] = {}
    cache_lock = threading.Lock()
    metrics_lock = threading.Lock()
    metrics_state: dict[str, float] = {
        "http_requests_total": 0.0,
        "decision_APPROVE_total": 0.0,
        "decision_NEUTRAL_REVIEW_total": 0.0,
        "decision_DECLINE_total": 0.0,
        "shadow_evaluations_total": 0.0,
        "shadow_decision_divergence_total": 0.0,
        "latency_ms_sum": 0.0,
        "latency_ms_count": 0.0,
    }
    manifest = load_run_manifest(manifest_path)
    drift_retrain_flag = 1 if manifest.get("drift_gate", {}).get("retrain_triggered") else 0
    model_version = str(manifest.get("model_version", MODEL_VERSION))
    model_sha256 = (
        manifest.get("artifacts", {})
        .get(f"models/{model_path.name}", {})
        .get("sha256", "unverified")
    )

    def _get_model():  # type: ignore[no-untyped-def]
        if "model" not in model_cache:
            with cache_lock:
                if "model" not in model_cache:
                    if not model_path.exists():
                        raise HTTPException(
                            status_code=503,
                            detail="Champion model not found. Run `uv run python -m credit_patterns.cli` first.",
                        )
                    actual_sha256 = compute_file_sha256(model_path)
                    if model_sha256 != "unverified" and actual_sha256 != model_sha256:
                        raise HTTPException(
                            status_code=503,
                            detail=(
                                "Model integrity check failed (SHA-256 mismatch against "
                                "run_manifest.json)."
                            ),
                        )
                    model_cache["sha256"] = actual_sha256
                    model_cache["model"] = joblib.load(model_path)
        return model_cache["model"]

    def _get_shadow_model():  # type: ignore[no-untyped-def]
        if shadow_model_path is None or not shadow_model_path.exists():
            return None
        if "shadow" not in model_cache:
            with cache_lock:
                if "shadow" not in model_cache:
                    model_cache["shadow"] = joblib.load(shadow_model_path)
        return model_cache["shadow"]

    def _record_decision_metric(decision: str) -> None:
        key = f"decision_{decision}_total"
        with metrics_lock:
            metrics_state[key] = metrics_state.get(key, 0.0) + 1.0

    def _maybe_run_shadow(df: pd.DataFrame, primary_decision: str, request_id: str | None) -> None:
        shadow = _get_shadow_model()
        if shadow is None:
            return
        s_prob = float(shadow.predict_proba(df)[:, 1][0])
        s_dec = str(
            apply_three_way_triage(df, pd.Series([s_prob]).to_numpy(), econ=DEFAULT_ECONOMICS).iloc[
                0
            ]["decision"]
        )
        diverged = s_dec != primary_decision
        with metrics_lock:
            metrics_state["shadow_evaluations_total"] += 1.0
            if diverged:
                metrics_state["shadow_decision_divergence_total"] += 1.0
        logger.info(
            json.dumps(
                {
                    "event": "shadow_comparison",
                    "request_id": request_id,
                    "primary_decision": primary_decision,
                    "shadow_decision": s_dec,
                    "shadow_pd": round(s_prob, 4),
                    "diverged": diverged,
                }
            )
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if model_path.exists():
            _get_model()
        yield

    app = FastAPI(
        title="ML Design Patterns Credit Risk & Triage API",
        version="1.1.0",
        description=(
            "Stateless Serving (P16), Keyed Predictions (P20), Transform (P21), "
            "Bridged Schema (P23), Model-Driven XAI (P29) & 3-Way Triage (P5/P8/P9)."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def timing_and_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with metrics_lock:
            metrics_state["http_requests_total"] += 1.0
            metrics_state["latency_ms_sum"] += elapsed_ms
            metrics_state["latency_ms_count"] += 1.0
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                }
            )
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str | bool]:
        return {
            "status": "ok",
            "service": "ml-design-patterns-credit-risk",
            "model_version": model_version,
            "model_loaded": "model" in model_cache or model_path.exists(),
        }

    @app.get("/ready")
    def ready() -> dict[str, str]:
        _get_model()
        return {
            "status": "ready",
            "service": "ml-design-patterns-credit-risk",
            "model_version": model_version,
            "model_sha256": str(model_cache.get("sha256", model_sha256)),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> PlainTextResponse:
        """Prometheus text exposition endpoint for observability & Grafana dashboards."""
        with metrics_lock:
            s = dict(metrics_state)
        avg_ms = s["latency_ms_sum"] / s["latency_ms_count"] if s["latency_ms_count"] else 0.0
        lines = [
            "# HELP credit_http_requests_total Total HTTP requests served.",
            "# TYPE credit_http_requests_total counter",
            f"credit_http_requests_total {int(s['http_requests_total'])}",
            "# HELP credit_triage_decisions_total Total loan triage decisions by action.",
            "# TYPE credit_triage_decisions_total counter",
            f'credit_triage_decisions_total{{decision="APPROVE"}} {int(s["decision_APPROVE_total"])}',
            f'credit_triage_decisions_total{{decision="NEUTRAL_REVIEW"}} {int(s["decision_NEUTRAL_REVIEW_total"])}',
            f'credit_triage_decisions_total{{decision="DECLINE"}} {int(s["decision_DECLINE_total"])}',
            "# HELP credit_request_latency_ms_avg Mean HTTP request latency in milliseconds.",
            "# TYPE credit_request_latency_ms_avg gauge",
            f"credit_request_latency_ms_avg {avg_ms:.3f}",
            "# HELP credit_shadow_evaluations_total Shadow model evaluations executed.",
            "# TYPE credit_shadow_evaluations_total counter",
            f"credit_shadow_evaluations_total {int(s['shadow_evaluations_total'])}",
            "# HELP credit_shadow_decision_divergence_total Shadow vs primary decision mismatches.",
            "# TYPE credit_shadow_decision_divergence_total counter",
            f"credit_shadow_decision_divergence_total {int(s['shadow_decision_divergence_total'])}",
            "# HELP credit_drift_retrain_triggered Whether Pattern 18 drift gate triggered retrain.",
            "# TYPE credit_drift_retrain_triggered gauge",
            f"credit_drift_retrain_triggered {drift_retrain_flag}",
        ]
        return PlainTextResponse(content="\n".join(lines) + "\n", media_type="text/plain")

    @app.get("/dashboard", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not dashboard_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard not generated yet.")
        return HTMLResponse(content=dashboard_path.read_text(encoding="utf-8"))

    @app.post("/v1/score", response_model=KeyedLoanDecisionResponse)
    def score_single(req: LoanApplicationRequest, request: Request) -> KeyedLoanDecisionResponse:
        model = _get_model()
        row = req.model_dump()
        df = pd.DataFrame([row])
        pd_prob = float(model.predict_proba(df)[:, 1][0])
        triage = apply_three_way_triage(
            df, pd.Series([pd_prob]).to_numpy(), econ=DEFAULT_ECONOMICS
        ).iloc[0]
        decision = str(triage["decision"])
        _record_decision_metric(decision)
        _maybe_run_shadow(df, decision, request.headers.get("X-Request-ID"))
        return KeyedLoanDecisionResponse(
            application_id=req.application_id,
            model_version=model_version,
            predicted_pd=float(triage["predicted_pd"]),
            expected_loss_usd=float(triage["expected_loss_usd"]),
            expected_net_profit_usd=float(triage["expected_net_profit_usd"]),
            decision=decision,
            top_risk_drivers=explain_single_application(row, pd_prob, model=model),
        )

    @app.post("/v1/score-batch", response_model=BatchScoreResponse)
    def score_batch(req: BatchScoreRequest) -> BatchScoreResponse:
        model = _get_model()
        rows = [a.model_dump() for a in req.applications]
        df = pd.DataFrame(rows)
        pd_probs = model.predict_proba(df)[:, 1]
        triage_df = apply_three_way_triage(df, pd_probs, econ=DEFAULT_ECONOMICS)
        all_drivers = explain_applications_batch(rows, pd_probs, model=model)
        decisions = []
        for i in range(len(rows)):
            dec = str(triage_df.iloc[i]["decision"])
            _record_decision_metric(dec)
            decisions.append(
                KeyedLoanDecisionResponse(
                    application_id=str(triage_df.iloc[i]["application_id"]),
                    model_version=model_version,
                    predicted_pd=float(triage_df.iloc[i]["predicted_pd"]),
                    expected_loss_usd=float(triage_df.iloc[i]["expected_loss_usd"]),
                    expected_net_profit_usd=float(triage_df.iloc[i]["expected_net_profit_usd"]),
                    decision=dec,
                    top_risk_drivers=all_drivers[i],
                )
            )
        return BatchScoreResponse(count=len(decisions), decisions=decisions)

    return app


app = create_app()
