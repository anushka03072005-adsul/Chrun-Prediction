"""``GET /customers`` (filter, sort, paginate) and ``GET /customers/{id}``."""

from __future__ import annotations

from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.deps import get_service, get_session
from app.repository import SortKey, get_customer, list_customers
from app.routers.common import TOP_RECOMMENDATIONS, drivers, outlook_from_score
from app.schemas import (
    CustomerFilterQuery,
    CustomerPage,
    CustomerProfile,
    CustomerSummary,
    RecommendationOut,
)
from retainiq.service import FEATURES, ScoringService

router = APIRouter(tags=["customers"])


@router.get("/customers", response_model=CustomerPage)
def customers(
    session: Annotated[Session, Depends(get_session)],
    filters: Annotated[CustomerFilterQuery, Query()],
    sort: SortKey = "value_at_risk",
    order: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> CustomerPage:
    """Scored customers (latest score each), filtered and paginated."""
    total, rows = list_customers(session, filters, sort, order == "desc", limit, offset)
    return CustomerPage(
        total=total,
        limit=limit,
        offset=offset,
        items=[
            CustomerSummary(
                customer_id=c.customer_id,
                risk=s.risk,
                at_risk=s.at_risk,
                p_churn_6m=s.p_churn_6m,
                clv=s.clv,
                value_at_risk=s.value_at_risk,
                top_driver=s.top_driver,
                contract=c.contract,
                internet_service=c.internet_service,
                payment_method=c.payment_method,
                tenure=c.tenure,
                monthly_charges=c.monthly_charges,
                scored_at=s.scored_at,
            )
            for c, s in rows
        ],
    )


@router.get("/customers/{customer_id}", response_model=CustomerProfile)
def customer_profile(
    customer_id: str,
    session: Annotated[Session, Depends(get_session)],
    service: Annotated[ScoringService, Depends(get_service)],
) -> CustomerProfile:
    """Features, latest score, survival curve, SHAP drivers and top recommendations."""
    found = get_customer(session, customer_id)
    if found is None:
        raise HTTPException(404, f"customer {customer_id} has not been scored")
    c, s = found
    X = pd.DataFrame([c.features], index=[c.customer_id])[FEATURES]
    curve = service.survival_curve(X)[0]
    return CustomerProfile(
        customer_id=c.customer_id,
        features=c.features,
        churn_observed=c.churn_observed,
        model_version=s.model_version,
        scored_at=s.scored_at,
        risk=s.risk,
        at_risk=s.at_risk,
        outlook=outlook_from_score(s),
        survival_curve=[float(v) for v in curve],
        drivers=drivers(s.drivers),
        recommendations=[
            RecommendationOut.model_validate(r) for r in s.recommendations[:TOP_RECOMMENDATIONS]
        ],
    )
