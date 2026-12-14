"""``GET /overview``: portfolio aggregates for the dashboard."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.deps import get_service, get_session
from app.overview import summarise
from app.repository import overview_frame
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
    (observed labels) and the campaign budget scale, over the customers' latest scores."""
    data = summarise(overview_frame(session, filters), service.threshold)
    return Overview(**data, model_version=service.model_version)
