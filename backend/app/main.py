"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.logging_setup import RequestIdMiddleware, configure_logging, request_id_var
from app.routers import agent, batch, campaigns, customers, meta, monitoring, overview, score
from app.settings import Settings
from retainiq.service import ScoringService

log = logging.getLogger(__name__)


def _celery_enqueue(job_id: str) -> None:
    from app.worker import score_batch

    score_batch.delay(job_id)


def create_app(
    settings: Settings | None = None,
    service: ScoringService | None = None,
    enqueue: Callable[[str], Any] | None = None,
    agent_client: Any | None = None,
) -> FastAPI:
    """Build the app. Models are loaded once at startup unless ``service`` is given."""
    settings = settings or Settings.from_env()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
        elif settings.load_models:
            app.state.service = ScoringService.load()
            log.info("models loaded: %s", app.state.service.model_version)
        else:
            app.state.service = None
        yield

    app = FastAPI(
        title="RetainIQ API",
        version="0.1.0",
        description=(
            "Retention decision engine: churn risk, survival outlook and CLV, next-best "
            "actions and budget-constrained campaign planning. Money is in the dataset's "
            "currency units; campaign values depend on the assumptions in business.yaml."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.enqueue = enqueue or _celery_enqueue
    app.state.agent_client = agent_client
    app.add_middleware(RequestIdMiddleware)
    if settings.cors_origins:
        # Allow a dashboard served from another origin (off unless CORS_ORIGINS is set).
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["content-type", "x-request-id"],
            expose_headers=["x-request-id"],
            max_age=600,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(p) for p in e["loc"] if p not in ("body", "query")) or None,
                "message": e["msg"].removeprefix("Value error, "),
                "input": e.get("input"),
            }
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=jsonable({"detail": errors, "request_id": request_id_var.get()}),
        )

    for module in (score, batch, customers, overview, campaigns, monitoring, meta, agent):
        app.include_router(module.router)
    return app


def jsonable(obj: Any) -> Any:
    """Make validation inputs JSON-safe (they may contain arbitrary objects)."""
    from fastapi.encoders import jsonable_encoder

    try:
        return jsonable_encoder(obj)
    except Exception:
        return str(obj)


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn --factory app.main:app_factory``."""
    return create_app()
