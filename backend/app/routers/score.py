"""``POST /score``: score one customer from its features (nothing is stored)."""

from __future__ import annotations

from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends

from app.deps import get_service
from app.routers.common import drivers, outlook_from_score, top_recommendations
from app.schemas import ScoreRequest, ScoreResponse
from retainiq.service import ScoringService

router = APIRouter(tags=["scoring"])


@router.post("/score", response_model=ScoreResponse)
def score_customer(
    body: ScoreRequest, service: Annotated[ScoringService, Depends(get_service)]
) -> ScoreResponse:
    """Churn risk, survival outlook and CLV, SHAP drivers and the top retention plans."""
    features = body.model_dump(exclude={"customer_id"})
    X = pd.DataFrame([features], index=[body.customer_id or "request"])
    s = service.score(X)[0]
    return ScoreResponse(
        customer_id=body.customer_id,
        model_version=service.model_version,
        risk=s.risk,
        at_risk=s.at_risk,
        threshold=service.threshold,
        outlook=outlook_from_score(s),
        drivers=drivers(s.drivers),
        recommendations=top_recommendations(s),
    )
