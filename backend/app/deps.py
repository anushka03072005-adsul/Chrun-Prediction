"""FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from app.db import session_factory
from retainiq.service import ScoringService


def get_service(request: Request) -> ScoringService:
    """The scoring service loaded at startup (503 if models are unavailable)."""
    service: ScoringService | None = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="models are not loaded")
    return service


def get_session(request: Request) -> Iterator[Session]:
    """One database session per request (database from the app's settings)."""
    with session_factory(request.app.state.settings.database_url)() as session:
        yield session
