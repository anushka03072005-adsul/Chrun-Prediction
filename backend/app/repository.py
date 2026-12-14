"""Database reads and writes. All queries are parameterised through SQLAlchemy."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

import pandas as pd
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, selectinload

from app.models import Customer, Recommendation, Score
from app.overview import COLUMNS as OVERVIEW_COLUMNS
from app.schemas import CustomerFilters
from retainiq.actions.catalogue import customer_row
from retainiq.service import CustomerScore

AnySelect = Select[*tuple[Any, ...]]
S = TypeVar("S", bound=AnySelect)
SortKey = Literal["risk", "clv", "value_at_risk", "p_churn_6m", "tenure", "customer_id"]


def save_scores(
    session: Session,
    X: pd.DataFrame,
    scores: list[CustomerScore],
    model_version: str,
    batch_id: str | None = None,
    labels: pd.Series | None = None,
) -> None:
    """Upsert customers and store one score (with its plans) per customer. Caller commits."""
    now = datetime.now(UTC)
    ids = [s.customer_id for s in scores]
    existing = {
        c.customer_id: c
        for c in session.scalars(select(Customer).where(Customer.customer_id.in_(ids)))
    }
    for s in scores:
        row = customer_row(X, s.customer_id)
        features: dict[str, Any] = {
            str(k): (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()
        }
        cust = existing.get(s.customer_id)
        if cust is None:
            cust = Customer(customer_id=s.customer_id)
            session.add(cust)
        cust.features = features
        cust.contract = str(row["Contract"])
        cust.internet_service = str(row["InternetService"])
        cust.payment_method = str(row["PaymentMethod"])
        cust.tenure = int(row["tenure"])
        cust.monthly_charges = float(row["MonthlyCharges"])
        if labels is not None and s.customer_id in labels.index:
            cust.churn_observed = int(labels.loc[s.customer_id])
        cust.updated_at = now
    session.flush()  # customers must exist before their scores (the tables reference each other)
    for s in scores:
        cust = session.get(Customer, s.customer_id)
        assert cust is not None
        score = Score(
            customer_id=s.customer_id,
            batch_id=batch_id,
            risk=s.risk,
            at_risk=s.at_risk,
            p_churn_3m=s.p_churn[3],
            p_churn_6m=s.p_churn[6],
            p_churn_12m=s.p_churn[12],
            clv=s.clv,
            value_at_risk=s.risk * s.clv,
            top_driver=s.drivers[0]["feature"] if s.drivers else None,
            drivers=s.drivers,
            model_version=model_version,
            scored_at=now,
            recommendations=[
                Recommendation(
                    rank=rank,
                    action=p.action,
                    actions=p.actions,
                    groups=p.groups,
                    description=p.description,
                    risk_after=p.risk_after,
                    risk_reduction=p.risk_reduction,
                    cost=p.cost,
                    expected_net_value=p.expected_net_value,
                )
                for rank, p in enumerate(s.plans, start=1)
            ],
        )
        session.add(score)
        session.flush()  # customer and score rows must exist before linking them
        cust.latest_score_id = score.id


def _filtered(stmt: S, f: CustomerFilters) -> S:
    """Apply segment filters to a query joining Customer and its latest Score."""
    if f.risk_min is not None:
        stmt = stmt.where(Score.risk >= f.risk_min)
    if f.risk_max is not None:
        stmt = stmt.where(Score.risk <= f.risk_max)
    if f.at_risk is not None:
        stmt = stmt.where(Score.at_risk.is_(f.at_risk))
    if f.contract is not None:
        stmt = stmt.where(Customer.contract == f.contract)
    if f.internet_service is not None:
        stmt = stmt.where(Customer.internet_service == f.internet_service)
    if f.payment_method is not None:
        stmt = stmt.where(Customer.payment_method == f.payment_method)
    if f.tenure_max is not None:
        stmt = stmt.where(Customer.tenure <= f.tenure_max)
    if f.batch_id is not None:
        stmt = stmt.where(Score.batch_id == f.batch_id)
    return stmt


def _latest() -> Select[Customer, Score]:
    return select(Customer, Score).join(Score, Customer.latest_score_id == Score.id)


def list_customers(
    session: Session,
    f: CustomerFilters,
    sort: SortKey = "value_at_risk",
    descending: bool = True,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[tuple[Customer, Score]]]:
    """Filtered, sorted page of customers with their latest score, plus the total count."""
    base = _filtered(_latest(), f)
    total = int(session.scalar(select(func.count()).select_from(base.subquery())) or 0)
    column = {
        "risk": Score.risk,
        "clv": Score.clv,
        "value_at_risk": Score.value_at_risk,
        "p_churn_6m": Score.p_churn_6m,
        "tenure": Customer.tenure,
        "customer_id": Customer.customer_id,
    }[sort]
    order = column.desc() if descending else column.asc()
    rows = session.execute(base.order_by(order, Customer.customer_id).limit(limit).offset(offset))
    return total, [(c, s) for c, s in rows.tuples()]


def get_customer(session: Session, customer_id: str) -> tuple[Customer, Score] | None:
    """A customer with its latest score and recommendations, or ``None``."""
    stmt = (
        _latest()
        .where(Customer.customer_id == customer_id)
        .options(selectinload(Customer.latest_score).selectinload(Score.recommendations))
    )
    row = session.execute(stmt).tuples().first()
    return (row[0], row[1]) if row else None


def campaign_candidates(session: Session, f: CustomerFilters) -> pd.DataFrame:
    """Stored plans of the filtered customers' latest scores, in the Phase 4 ``score_all``
    format: customer_id, action, groups (tuple), base_cost, risk_before, risk_reduction, clv."""
    stmt = _filtered(
        select(
            Customer.customer_id,
            Recommendation.action,
            Recommendation.groups,
            Recommendation.cost,
            Score.risk,
            Recommendation.risk_reduction,
            Score.clv,
        )
        .select_from(Customer)
        .join(Score, Customer.latest_score_id == Score.id)
        .join(Recommendation, Recommendation.score_id == Score.id),
        f,
    )
    rows = session.execute(stmt).all()
    cols = ["customer_id", "action", "groups", "base_cost", "risk_before", "risk_reduction", "clv"]
    frame = pd.DataFrame([tuple(r) for r in rows], columns=cols)
    frame["groups"] = frame["groups"].map(tuple)
    return frame


def count_customers(session: Session, f: CustomerFilters) -> int:
    """Number of customers matching the filters."""
    base = _filtered(_latest(), f)
    return int(session.scalar(select(func.count()).select_from(base.subquery())) or 0)


def overview_frame(session: Session, f: CustomerFilters) -> pd.DataFrame:
    """One row per filtered customer for :func:`app.overview.summarise`: segment, tenure,
    observed churn and latest score."""
    stmt = _filtered(
        select(
            Customer.contract,
            Customer.tenure,
            Customer.churn_observed,
            Score.risk,
            Score.at_risk,
            Score.clv,
            Score.value_at_risk,
        )
        .select_from(Customer)
        .join(Score, Customer.latest_score_id == Score.id),
        f,
    )
    rows = session.execute(stmt).all()
    return pd.DataFrame([tuple(r) for r in rows], columns=OVERVIEW_COLUMNS)


def features_frame(session: Session, f: CustomerFilters) -> tuple[pd.DataFrame, str]:
    """Raw features of the filtered customers (latest scores), and a key that changes whenever
    that set or its scores change (count + newest score id), for caching drift reports."""
    stmt = _filtered(
        select(Customer.features, Score.id)
        .select_from(Customer)
        .join(Score, Customer.latest_score_id == Score.id),
        f,
    )
    rows = session.execute(stmt).all()
    frame = pd.DataFrame([r[0] for r in rows])
    key = f"{len(rows)}:{max((r[1] for r in rows), default=0)}"
    return frame, key
