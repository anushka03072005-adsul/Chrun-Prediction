"""Database tables.

``customers`` holds the latest known features; every scoring creates a ``scores`` row (with the
model version that produced it) and its ``recommendations`` (all plans with positive expected
net value, ranked). ``campaigns`` stores optimiser runs; ``batch_jobs`` tracks CSV uploads.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def _now() -> datetime:
    return datetime.now(UTC)


class BatchJob(Base):
    """A CSV upload scored asynchronously by the Celery worker."""

    __tablename__ = "batch_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    filename: Mapped[str | None] = mapped_column(String(255))
    n_rows: Mapped[int] = mapped_column(Integer, default=0)
    n_scored: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    payload: Mapped[str | None] = mapped_column(Text)  # uploaded CSV, cleared when done
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Customer(Base):
    """Latest known features of a customer."""

    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    features: Mapped[dict[str, Any]] = mapped_column(JSON)
    contract: Mapped[str] = mapped_column(String(32), index=True)
    internet_service: Mapped[str] = mapped_column(String(32), index=True)
    payment_method: Mapped[str] = mapped_column(String(64), index=True)
    tenure: Mapped[int] = mapped_column(Integer)
    monthly_charges: Mapped[float] = mapped_column(Float)
    churn_observed: Mapped[int | None] = mapped_column(Integer)  # label, if the upload had one
    latest_score_id: Mapped[int | None] = mapped_column(
        ForeignKey("scores.id", use_alter=True, name="fk_customers_latest_score"), index=True
    )
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    latest_score: Mapped[Score | None] = relationship(foreign_keys=[latest_score_id])


class Score(Base):
    """One scoring of one customer by one model version."""

    __tablename__ = "scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="CASCADE"), index=True
    )
    batch_id: Mapped[str | None] = mapped_column(ForeignKey("batch_jobs.id"), index=True)
    risk: Mapped[float] = mapped_column(Float, index=True)
    at_risk: Mapped[bool] = mapped_column(Boolean, index=True)
    p_churn_3m: Mapped[float] = mapped_column(Float)
    p_churn_6m: Mapped[float] = mapped_column(Float)
    p_churn_12m: Mapped[float] = mapped_column(Float)
    clv: Mapped[float] = mapped_column(Float)
    value_at_risk: Mapped[float] = mapped_column(Float, index=True)
    top_driver: Mapped[str | None] = mapped_column(String(64))
    drivers: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    model_version: Mapped[str] = mapped_column(String(128))
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    recommendations: Mapped[list[Recommendation]] = relationship(
        back_populates="score", cascade="all, delete-orphan", order_by="Recommendation.rank"
    )


class Recommendation(Base):
    """A plan with positive expected net value for a score (rank 1 = best)."""

    __tablename__ = "recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    score_id: Mapped[int] = mapped_column(ForeignKey("scores.id", ondelete="CASCADE"), index=True)
    rank: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(255))
    actions: Mapped[list[str]] = mapped_column(JSON)
    groups: Mapped[list[str]] = mapped_column(JSON)
    description: Mapped[str] = mapped_column(Text)
    risk_after: Mapped[float] = mapped_column(Float)
    risk_reduction: Mapped[float] = mapped_column(Float)
    cost: Mapped[float] = mapped_column(Float)
    expected_net_value: Mapped[float] = mapped_column(Float)

    score: Mapped[Score] = relationship(back_populates="recommendations")


class Campaign(Base):
    """A budget-constrained campaign plan produced by a targeting policy."""

    __tablename__ = "campaigns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    budget: Mapped[float] = mapped_column(Float)
    policy: Mapped[str] = mapped_column(String(32))
    filters: Mapped[dict[str, Any]] = mapped_column(JSON)
    n_selected: Mapped[int] = mapped_column(Integer)
    spent: Mapped[float] = mapped_column(Float)
    expected_saved: Mapped[float] = mapped_column(Float)
    solver_status: Mapped[str | None] = mapped_column(String(32))
    selected: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    model_version: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
