"""``POST /campaigns/plan``: choose customers and offers for a budget."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.campaigns import plan_campaign
from app.deps import get_service, get_session
from app.models import Campaign
from app.repository import campaign_candidates, count_customers
from app.schemas import CampaignRequest, CampaignResponse
from retainiq.service import ScoringService

router = APIRouter(tags=["campaigns"])


@router.post("/campaigns/plan", response_model=CampaignResponse)
def plan(
    body: CampaignRequest,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    service: Annotated[ScoringService, Depends(get_service)],
) -> CampaignResponse:
    """Run the chosen targeting policy on the filtered segment (default: at-risk customers),
    and every other policy at the same budget for comparison. Expected values depend on the
    acceptance-rate and cost assumptions in ``configs/business.yaml`` (returned below)."""
    camp_cfg = service.business["campaign"]
    scored = campaign_candidates(session, body.filters)
    result, offers, comparison, status = plan_campaign(
        scored,
        body.budget,
        body.policy,
        camp_cfg,
        time_limit=request.app.state.settings.campaign_time_limit,
    )
    campaign_id = None
    if body.save:
        row = Campaign(
            budget=body.budget,
            policy=body.policy,
            filters=body.filters.model_dump(exclude_none=True),
            n_selected=result.n_selected,
            spent=result.spent,
            expected_saved=result.expected_saved,
            solver_status=status,
            selected=[o.model_dump() for o in offers],
            model_version=service.model_version,
        )
        session.add(row)
        session.commit()
        campaign_id = row.id
    return CampaignResponse(
        campaign_id=campaign_id,
        policy=body.policy,
        budget=body.budget,
        n_eligible=count_customers(session, body.filters),
        result=result,
        solver_status=status,
        selected=offers,
        comparison=comparison,
        assumptions={
            "acceptance": camp_cfg["acceptance"],
            "action_costs": service.business["actions"]["catalogue"],
            "currency": service.business.get("currency"),
            "note": "Expected values are model-based and depend on these assumptions.",
        },
        model_version=service.model_version,
    )
