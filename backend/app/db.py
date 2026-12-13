"""SQLAlchemy engine, session factory and declarative base."""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.settings import Settings


class Base(DeclarativeBase):
    """Base class for ORM models."""


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    """One engine per database URL (connection pool shared across requests)."""
    return create_engine(url or Settings.from_env().database_url, pool_pre_ping=True)


def session_factory(url: str | None = None) -> sessionmaker[Session]:
    """Session factory bound to the engine for ``url``."""
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)
