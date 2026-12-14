"""The analyst agent's tools, backed by a READ-ONLY database connection.

The model never writes SQL: it fills in typed filter arguments, which become parameterised
SQLAlchemy queries (:mod:`app.repository`). The connection itself is read-only at the Postgres
level (``default_transaction_read_only``), so even a buggy tool cannot change data, and
``plan_campaign`` here never saves a campaign.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.campaigns import plan_campaign
from app.repository import campaign_candidates, count_customers, get_customer, list_customers
from app.routers.common import TOP_RECOMMENDATIONS
from app.routers.meta import model_info
from app.schemas import CustomerFilters
from retainiq.agent.core import Tool
from retainiq.service import ScoringService

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["DSL", "Fiber optic", "No"]
PAYMENTS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
POLICIES = ["optimiser", "highest_value_at_risk", "highest_risk", "random"]
FILTER_SCHEMA: dict[str, Any] = {
    "risk_min": {"type": "number", "minimum": 0, "maximum": 1, "description": "min churn risk"},
    "risk_max": {"type": "number", "minimum": 0, "maximum": 1, "description": "max churn risk"},
    "at_risk": {"type": "boolean", "description": "only customers above the risk threshold"},
    "contract": {"type": "string", "enum": CONTRACTS},
    "internet_service": {"type": "string", "enum": INTERNET},
    "payment_method": {"type": "string", "enum": PAYMENTS},
    "tenure_max": {"type": "integer", "minimum": 0, "description": "max months as a customer"},
}


@lru_cache(maxsize=4)
def readonly_engine(url: str) -> Engine:
    """Engine whose every transaction is READ ONLY (enforced by Postgres)."""
    engine = create_engine(url, pool_pre_ping=True)

    @event.listens_for(engine, "connect")
    def _read_only(dbapi_conn: Any, _: Any) -> None:
        with dbapi_conn.cursor() as cur:
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        dbapi_conn.commit()

    return engine


def readonly_sessions(url: str) -> sessionmaker[Session]:
    """Session factory on the read-only engine."""
    return sessionmaker(bind=readonly_engine(url), expire_on_commit=False)


def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd)


def _filters(raw: dict[str, Any] | None) -> CustomerFilters:
    try:
        return CustomerFilters.model_validate(raw or {})
    except ValidationError as exc:
        raise LookupError(f"invalid filters: {exc.errors()[0]['msg']}") from exc


def build_tools(sessions: sessionmaker[Session], service: ScoringService) -> list[Tool]:
    """The five tools from PLAN.md Phase 6, bound to a read-only session factory."""

    def query_customers(
        sort: str = "value_at_risk", limit: int = 10, **filters: Any
    ) -> dict[str, Any]:
        f = _filters(filters)
        with sessions() as s:
            total, rows = list_customers(s, f, sort, True, max(1, min(int(limit), 50)), 0)  # type: ignore[arg-type]
        return {
            "total_matching": total,
            "sorted_by": f"{sort} (highest first)",
            "customers": [
                {
                    "customer_id": c.customer_id,
                    "churn_risk": _r(sc.risk),
                    "at_risk": sc.at_risk,
                    "p_churn_6m": _r(sc.p_churn_6m),
                    "clv": _r(sc.clv, 2),
                    "value_at_risk": _r(sc.value_at_risk, 2),
                    "top_driver": sc.top_driver,
                    "contract": c.contract,
                    "tenure_months": c.tenure,
                    "monthly_charges": c.monthly_charges,
                }
                for c, sc in rows
            ],
        }

    def explain_customer(customer_id: str) -> dict[str, Any]:
        with sessions() as s:
            found = get_customer(s, customer_id)
        if found is None:
            raise LookupError(f"customer {customer_id} not found (it may not have been scored)")
        c, sc = found
        return {
            "customer_id": c.customer_id,
            "churn_risk": _r(sc.risk),
            "at_risk": sc.at_risk,
            "risk_threshold": service.threshold,
            "p_churn_3m": _r(sc.p_churn_3m),
            "p_churn_6m": _r(sc.p_churn_6m),
            "p_churn_12m": _r(sc.p_churn_12m),
            "clv_24m": _r(sc.clv, 2),
            "top_drivers": [
                {k: (_r(v) if k == "shap" else v) for k, v in d.items()} for d in sc.drivers
            ],
            "drivers_note": "SHAP contributions in log-odds; positive raises churn risk",
            "profile": {
                k: c.features[k]
                for k in (
                    "tenure",
                    "Contract",
                    "InternetService",
                    "PaymentMethod",
                    "TechSupport",
                    "OnlineSecurity",
                    "MonthlyCharges",
                )
            },
            "scored_at": sc.scored_at.isoformat(),
        }

    def recommend_actions(customer_id: str) -> dict[str, Any]:
        with sessions() as s:
            found = get_customer(s, customer_id)
            if found is None:
                raise LookupError(f"customer {customer_id} not found (it may not have been scored)")
            c, sc = found
            recs = [
                {
                    "rank": r.rank,
                    "plan": r.action,
                    "description": r.description,
                    "risk_before": _r(sc.risk),
                    "risk_after": _r(r.risk_after),
                    "cost": _r(r.cost, 2),
                    "expected_net_value": _r(r.expected_net_value, 2),
                }
                for r in sc.recommendations[:TOP_RECOMMENDATIONS]
            ]
        return {
            "customer_id": c.customer_id,
            "recommendations": recs,
            "note": "net value = (risk before - risk after) x CLV - cost; empty list means no "
            "catalogue offer has positive expected net value",
        }

    def plan_campaign_tool(
        budget: float, policy: str = "optimiser", segment_filters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if budget <= 0:
            raise LookupError("budget must be positive")
        if policy not in POLICIES:
            raise LookupError(f"policy must be one of {POLICIES}")
        f = _filters({"at_risk": True, **(segment_filters or {})})
        camp = service.business["campaign"]
        with sessions() as s:
            scored = campaign_candidates(s, f)
            eligible = count_customers(s, f)
        res, offers, comparison, status = plan_campaign(scored, budget, policy, camp, 10.0)
        return {
            "budget": budget,
            "policy": policy,
            "eligible_customers": eligible,
            "result": res.model_dump(),
            "solver_status": status,
            "top_offers": [o.model_dump() for o in offers[:10]],
            "comparison": [c.model_dump() for c in comparison],
            "assumptions": {"acceptance_rates": camp["acceptance"]},
            "note": "expected revenue saved is model-based and depends on business.yaml "
            "assumptions; nothing was saved or sent",
        }

    def get_model_info() -> dict[str, Any]:
        return model_info(service).model_dump()

    id_param = {
        "type": "object",
        "properties": {"customer_id": {"type": "string", "description": "e.g. 7590-VHVEG"}},
        "required": ["customer_id"],
        "additionalProperties": False,
    }
    return [
        Tool(
            "query_customers",
            "Find scored customers matching filters, sorted by a metric (highest first). Use "
            "for 'which/how many customers...' questions. Returns the total count and up to "
            "`limit` customers.",
            {
                "type": "object",
                "properties": {
                    **FILTER_SCHEMA,
                    "sort": {
                        "type": "string",
                        "enum": ["value_at_risk", "risk", "clv", "p_churn_6m", "tenure"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "additionalProperties": False,
            },
            query_customers,
        ),
        Tool(
            "explain_customer",
            "One customer's churn outlook and value: churn risk, why (top SHAP drivers), "
            "probability of churning within 3/6/12 months, CLV = expected revenue over the next "
            "24 months (clv_24m), and profile. Does not include retention offers.",
            id_param,
            explain_customer,
        ),
        Tool(
            "recommend_actions",
            "The best retention offers for one customer, with risk before/after, cost and "
            "expected net value.",
            id_param,
            recommend_actions,
        ),
        Tool(
            "plan_campaign",
            "Choose which at-risk customers to contact and what to offer within a budget, and "
            "compare targeting policies at the same budget. Does not save or send anything.",
            {
                "type": "object",
                "properties": {
                    "budget": {"type": "number", "exclusiveMinimum": 0},
                    "policy": {"type": "string", "enum": POLICIES},
                    "segment_filters": {
                        "type": "object",
                        "properties": FILTER_SCHEMA,
                        "additionalProperties": False,
                    },
                },
                "required": ["budget"],
                "additionalProperties": False,
            },
            plan_campaign_tool,
        ),
        Tool(
            "get_model_info",
            "Model versions, training dates, held-out test metrics and business assumptions.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            get_model_info,
        ),
    ]
