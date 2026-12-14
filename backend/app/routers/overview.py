"""``GET /overview``: portfolio aggregates for the dashboard."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.deps import get_service, get_session
from app.overview import campaign_scope, summarise
from app.repository import campaign_candidates, overview_frame
from app.schemas import CustomerFilterQuery, Overview
from retainiq.service import ScoringService

router = APIRouter(tags=["customers"])


@router.get("/overview", response_model=Overview)
def overview(
    session: Annotated[Session, Depends(get_session)],
    service: Annotated[ScoringService, Depends(get_service)],
    filters: Annotated[CustomerFilterQuery, Query()],
) -> Overview:
    """Risk distribution, value at risk, contract segments, Kaplan-Meier retention by contract
    (observed labels) and the campaign budget scale (as in the Phase 4 back-test), over the
    customers' latest scores."""
    acceptance = {str(k): float(v) for k, v in service.business["campaign"]["acceptance"].items()}
    eligible = filters.model_copy(update={"at_risk": True})
    scope = campaign_scope(campaign_candidates(session, eligible), acceptance)
    data = summarise(overview_frame(session, filters), service.threshold, scope)
    return Overview(**data, model_version=service.model_version)
