"""``POST /batch`` (CSV upload -> Celery job) and ``GET /batch/{job_id}``."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from app.batch import CsvError, parse_csv
from app.deps import get_session
from app.models import BatchJob
from app.schemas import BatchAccepted, BatchStatus

router = APIRouter(tags=["batch"])
log = logging.getLogger(__name__)
MAX_BYTES = 20 * 1024 * 1024


@router.post("/batch", response_model=BatchAccepted, status_code=status.HTTP_202_ACCEPTED)
async def submit_batch(
    file: UploadFile, request: Request, session: Annotated[Session, Depends(get_session)]
) -> BatchAccepted:
    """Upload a Telco-format CSV (``customerID`` + 19 features, optional ``Churn``).

    The file is validated now (422 with the reason if it cannot be scored) and scored by the
    worker; poll ``status_url``. Results appear in ``GET /customers?batch_id=...``.
    """
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "file larger than 20 MB")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "file must be UTF-8 encoded CSV") from exc
    try:
        X, _ = parse_csv(text, request.app.state.settings.batch_max_rows)
    except CsvError as exc:
        raise HTTPException(422, str(exc)) from exc
    job = BatchJob(filename=file.filename, n_rows=len(X), payload=text)
    session.add(job)
    session.commit()
    try:
        request.app.state.enqueue(job.id)
    except Exception as exc:
        job.status, job.error, job.payload = "failed", "could not reach the job queue", None
        session.commit()
        log.exception("enqueue failed for batch %s", job.id)
        raise HTTPException(503, "job queue unavailable, try again later") from exc
    return BatchAccepted(
        job_id=job.id, status=job.status, n_rows=job.n_rows, status_url=f"/batch/{job.id}"
    )


@router.get("/batch/{job_id}", response_model=BatchStatus)
def batch_status(job_id: str, session: Annotated[Session, Depends(get_session)]) -> BatchJob:
    """Progress of a batch job."""
    job = session.get(BatchJob, job_id)
    if job is None:
        raise HTTPException(404, f"batch job {job_id} not found")
    return job
