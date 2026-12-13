"""``GET /model/info`` and ``GET /health``."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text

from app.db import get_engine
from app.deps import get_service
from app.schemas import Health, ModelInfo
from retainiq.config import load_model_config, resolve
from retainiq.service import ScoringService

router = APIRouter(tags=["meta"])


def _report(name: str) -> dict[str, Any]:
    path = resolve(load_model_config()["artifacts"]["reports_dir"]) / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@router.get("/model/info", response_model=ModelInfo)
def model_info(service: Annotated[ScoringService, Depends(get_service)]) -> ModelInfo:
    """Model versions (MLflow run IDs), training dates and held-out test metrics."""
    r, s = service.risk_meta, service.survival_meta
    phase1 = _report("phase1_metrics.json")
    return ModelInfo(
        model_version=service.model_version,
        risk_model={
            "mlflow_run_id": r["mlflow_run_id"],
            "trained_at": r["trained_at"],
            "candidate": r["candidate"],
            "calibration": r["calibration"],
            "threshold": r["threshold"],
            "test_metrics": phase1.get("test", {}).get("at_threshold", {}),
        },
        survival_model={
            "mlflow_run_id": s["mlflow_run_id"],
            "trained_at": s["trained_at"],
            "chosen_model": s["chosen_model"],
            "test_metrics": s.get("test", {}),
        },
        business_assumptions={
            "currency": service.business.get("currency"),
            "clv": service.business.get("clv"),
            "campaign_acceptance": service.business["campaign"]["acceptance"],
        },
    )


@router.get("/health", response_model=Health)
def health(request: Request) -> Health:
    """Liveness plus model version and database reachability."""
    service: ScoringService | None = getattr(request.app.state, "service", None)
    try:
        with get_engine(request.app.state.settings.database_url).connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    return Health(
        status="ok" if (db_ok and service is not None) else "degraded",
        model_version=service.model_version if service else None,
        database=db_ok,
    )
