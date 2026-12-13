"""API test fixtures: real Postgres and Redis from the docker-compose ``test`` profile.

Start them with ``docker compose --profile test up -d --wait postgres-test redis-test``.
Tests are skipped (with the reason) when the services or trained models are unavailable.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

TEST_DB = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://retainiq:retainiq@localhost:5433/retainiq_test"
)
TEST_REDIS = os.environ.get("TEST_REDIS_URL", "redis://localhost:6380/0")
os.environ["DATABASE_URL"] = TEST_DB  # worker tasks build sessions from the environment
os.environ["REDIS_URL"] = TEST_REDIS
BACKEND = Path(__file__).resolve().parents[2] / "backend"
TABLES = ["recommendations", "campaigns", "customers", "scores", "batch_jobs"]


@pytest.fixture(scope="session")
def db_url() -> str:
    """Migrated test database (Alembic ``upgrade head``)."""
    from alembic import command
    from alembic.config import Config

    try:
        with create_engine(TEST_DB).connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"test Postgres not reachable at {TEST_DB}: {exc}")
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    return TEST_DB


@pytest.fixture(scope="session")
def service() -> Any:
    """Scoring service with the trained models (loaded once for all API tests)."""
    from retainiq.config import load_model_config, resolve
    from retainiq.service import ScoringService

    if not resolve(load_model_config()["artifacts"]["model_path"]).exists():
        pytest.skip("trained models not found; run `retainiq train` and `retainiq survival`")
    return ScoringService.load()


@pytest.fixture(scope="session")
def raw_csv() -> pd.DataFrame:
    """The raw Telco CSV as delivered."""
    from retainiq.config import load_model_config, resolve

    path = resolve(load_model_config()["data"]["raw_path"])
    if not path.exists():
        pytest.skip("raw dataset not found")
    return pd.read_csv(path, dtype={"customerID": str})


@pytest.fixture()
def clean_db(db_url: str) -> Iterator[str]:
    """Empty all tables before a test."""
    with create_engine(db_url).begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE"))
    yield db_url


@pytest.fixture()
def client(clean_db: str, service: Any) -> Iterator[Any]:
    """TestClient on an app bound to the test database, enqueuing to the test Redis."""
    from app.main import create_app
    from app.settings import Settings
    from fastapi.testclient import TestClient

    settings = Settings(
        database_url=clean_db,
        redis_url=TEST_REDIS,
        batch_max_rows=1000,
        campaign_time_limit=5.0,
        load_models=False,
    )
    with TestClient(create_app(settings, service=service)) as c:
        yield c


@pytest.fixture()
def worker(service: Any) -> Iterator[None]:
    """A real Celery worker thread consuming from the test Redis, sharing the loaded models."""
    import redis
    from app import worker as worker_mod
    from celery.contrib.testing.worker import start_worker

    try:
        redis.Redis.from_url(TEST_REDIS).ping()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"test Redis not reachable at {TEST_REDIS}: {exc}")
    worker_mod.celery_app.conf.broker_url = TEST_REDIS
    original = worker_mod._service
    worker_mod._service = lambda: service  # type: ignore[assignment]
    try:
        with start_worker(worker_mod.celery_app, perform_ping_check=False, pool="solo"):
            yield
    finally:
        worker_mod._service = original


def seed(db_url: str, service: Any, raw: pd.DataFrame, n: int) -> list[str]:
    """Score ``n`` customers directly and store them (bypasses the queue)."""
    from app.db import session_factory
    from app.repository import save_scores

    from retainiq.data.load import clean
    from retainiq.service import FEATURES

    df = clean(raw.head(n))
    X = df[FEATURES]
    with session_factory(db_url)() as session:
        save_scores(session, X, service.score(X), service.model_version, None, df["Churn"])
        session.commit()
    return list(X.index)
