"""Converters shared by routers."""

from __future__ import annotations

from app.models import Score
from app.schemas import Driver, Outlook, RecommendationOut
from retainiq.service import CustomerScore

TOP_RECOMMENDATIONS = 3


def outlook_from_score(s: CustomerScore | Score) -> Outlook:
    """Outlook block from a fresh or stored score."""
    if isinstance(s, Score):
        return Outlook(
            p_churn_3m=s.p_churn_3m, p_churn_6m=s.p_churn_6m, p_churn_12m=s.p_churn_12m, clv=s.clv
        )
    return Outlook(
        p_churn_3m=s.p_churn[3], p_churn_6m=s.p_churn[6], p_churn_12m=s.p_churn[12], clv=s.clv
    )


def drivers(raw: list[dict[str, object]]) -> list[Driver]:
    """Validate stored or fresh SHAP drivers."""
    return [Driver.model_validate(d) for d in raw]


def top_recommendations(s: CustomerScore) -> list[RecommendationOut]:
    """Best plans of a fresh score."""
    return [
        RecommendationOut(
            rank=i,
            action=p.action,
            actions=p.actions,
            description=p.description,
            risk_after=p.risk_after,
            risk_reduction=p.risk_reduction,
            cost=p.cost,
            expected_net_value=p.expected_net_value,
        )
        for i, p in enumerate(s.plans[:TOP_RECOMMENDATIONS], start=1)
    ]
