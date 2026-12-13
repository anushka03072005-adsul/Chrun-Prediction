"""Celery application and the batch-scoring task."""

from __future__ import annotations

from functools import lru_cache

from celery import Celery

from app.batch import process_job
from app.db import session_factory
from app.logging_setup import configure_logging
from app.settings import Settings
from retainiq.service import ScoringService

settings = Settings.from_env()
celery_app = Celery("retainiq", broker=settings.redis_url)
celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_ignore_result=True,
    broker_connection_retry_on_startup=True,
)


@lru_cache(maxsize=1)
def _service() -> ScoringService:
    """Models are loaded once per worker process, on the first task."""
    return ScoringService.load()


@celery_app.task(name="retainiq.score_batch")  # type: ignore[untyped-decorator]
def score_batch(job_id: str) -> None:
    """Score an uploaded CSV stored in ``batch_jobs``."""
    configure_logging()
    process_job(session_factory(), _service(), job_id)
