"""CSV batch scoring: validation at upload time, scoring in the Celery worker."""

from __future__ import annotations

import io
import logging
from datetime import UTC, datetime

import pandas as pd
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.models import BatchJob
from app.repository import save_scores
from app.schemas import CustomerFeatures
from retainiq.data.load import ID_COLUMN, TARGET, clean
from retainiq.service import FEATURES, ScoringService

log = logging.getLogger(__name__)
CHUNK = 200


class CsvError(ValueError):
    """The uploaded CSV cannot be scored; the message says why."""


def parse_csv(text: str, max_rows: int) -> tuple[pd.DataFrame, pd.Series | None]:
    """Raw Telco CSV -> (clean features indexed by customerID, labels or ``None``).

    Requires ``customerID`` and the 19 feature columns; ``Churn`` is optional. Every row must
    pass the same rules as ``POST /score``.
    """
    try:
        raw = pd.read_csv(io.StringIO(text), dtype={ID_COLUMN: str})
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise CsvError(f"not a readable CSV: {exc}") from exc
    missing = [c for c in [ID_COLUMN, *FEATURES] if c not in raw.columns]
    if missing:
        raise CsvError(f"missing columns: {', '.join(missing)}")
    extra = [c for c in raw.columns if c not in {ID_COLUMN, TARGET, *FEATURES}]
    if extra:
        raise CsvError(f"unexpected columns: {', '.join(extra)}")
    if raw.empty:
        raise CsvError("the CSV has no rows")
    if len(raw) > max_rows:
        raise CsvError(f"too many rows: {len(raw)} > {max_rows}")
    if raw[ID_COLUMN].isna().any() or raw[ID_COLUMN].duplicated().any():
        raise CsvError(f"{ID_COLUMN} must be present and unique on every row")
    try:
        df = clean(raw)
    except Exception as exc:  # pandera SchemaError or cleaning ValueError
        raise CsvError(f"invalid values: {str(exc).splitlines()[0]}") from exc
    for cid, row in df[FEATURES].iterrows():
        try:
            CustomerFeatures.model_validate(row.to_dict())
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "row"
            raise CsvError(f"{ID_COLUMN} {cid}: {where}: {first['msg']}") from exc
    labels = df[TARGET].astype(int) if TARGET in df.columns else None
    return df[FEATURES], labels


def process_job(factory: sessionmaker[Session], service: ScoringService, job_id: str) -> None:
    """Score a queued job in chunks, committing progress; mark it done or failed."""
    with factory() as session:
        job = session.get(BatchJob, job_id)
        if job is None:
            raise LookupError(f"unknown batch job {job_id}")
        if job.status not in ("queued", "running"):
            return  # already finished (task re-delivered)
        job.status = "running"
        session.commit()
        try:
            X, labels = parse_csv(job.payload or "", max_rows=10**9)
            job.n_rows = len(X)
            for start in range(0, len(X), CHUNK):
                part = X.iloc[start : start + CHUNK]
                scores = service.score(part)
                save_scores(session, part, scores, service.model_version, job.id, labels)
                job.n_scored = start + len(part)
                session.commit()
                log.info("batch %s: %d/%d scored", job.id, job.n_scored, job.n_rows)
            job.status = "done"
        except Exception as exc:
            session.rollback()
            job = session.get(BatchJob, job_id)
            assert job is not None
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"[:2000]
            log.exception("batch %s failed", job_id)
        job.payload = None
        job.finished_at = datetime.now(UTC)
        session.commit()
