"""``GET /monitoring/drift``: do scored customers look like the training data? (Evidently)"""

from __future__ import annotations

import logging
import threading
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.deps import get_session
from app.repository import features_frame
from app.schemas import CustomerFilterQuery, DriftSummary

router = APIRouter(tags=["monitoring"])
log = logging.getLogger(__name__)
_lock = threading.Lock()  # one report at a time: Evidently is memory-hungry


def _report(request: Request, session: Session, filters: CustomerFilterQuery) -> dict[str, Any]:
    """Cached ``{"summary", "html"}`` for the filtered customers; recomputed when they change."""
    from retainiq.monitoring.drift import MIN_ROWS, run_drift

    frame, version = features_frame(session, filters)
    key = f"{filters.model_dump_json(exclude_none=True)}|{version}"
    cache: dict[str, dict[str, Any]] = request.app.state.__dict__.setdefault("drift_cache", {})
    if key in cache:
        return cache[key]
    if len(frame) < MIN_ROWS:
        raise HTTPException(
            422, f"need at least {MIN_ROWS} scored customers for a drift report, got {len(frame)}"
        )
    with _lock:
        if key not in cache:
            summary, html = run_drift(frame)
            log.info(
                "drift report: %s drifted of %s columns", summary["n_drifted"], summary["n_columns"]
            )
            if len(cache) >= 8:
                cache.pop(next(iter(cache)))
            cache[key] = {"summary": summary, "html": html}
    return cache[key]


@router.get("/monitoring/drift", response_model=DriftSummary)
def drift(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    filters: Annotated[CustomerFilterQuery, Query()],
) -> dict[str, Any]:
    """Per-feature drift of the selected customers (e.g. ``batch_id=``) against the training
    split. The first report can take a while; results are cached until the data changes."""
    summary: dict[str, Any] = _report(request, session, filters)["summary"]
    return summary


@router.get("/monitoring/drift/report", response_class=HTMLResponse)
def drift_report(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    filters: Annotated[CustomerFilterQuery, Query()],
) -> HTMLResponse:
    """Evidently's full interactive drift report as a standalone HTML page."""
    return HTMLResponse(_report(request, session, filters)["html"])
