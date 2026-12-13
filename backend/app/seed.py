"""Load the shared held-out test split into the database (demo data the models never saw).

    python -m app.seed            # inside the backend container or with DATABASE_URL set

Runs through the same batch path as ``POST /batch`` (a ``batch_jobs`` row named
``seed:test-split``), in-process, so it needs no worker.
"""

from __future__ import annotations

import argparse
import logging

from app.batch import process_job
from app.db import session_factory
from app.logging_setup import configure_logging
from app.models import BatchJob
from retainiq.config import load_model_config, resolve
from retainiq.data.load import ID_COLUMN, load_raw
from retainiq.data.split import load_or_create_split
from retainiq.service import ScoringService

log = logging.getLogger(__name__)


def seed_test_split(limit: int | None = None) -> str:
    """Score the test split (optionally only the first ``limit`` rows); returns the job ID."""
    cfg = load_model_config()
    raw = load_raw(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        raw.set_index(ID_COLUMN),
        resolve(cfg["data"]["split_path"]),
        float(cfg["data"]["test_size"]),
        int(cfg["seed"]),
    )
    test_ids = set(split["test"])
    test = raw[raw[ID_COLUMN].isin(test_ids)]
    if limit is not None:
        test = test.head(limit)
    factory = session_factory()
    with factory() as session:
        job = BatchJob(
            filename="seed:test-split", n_rows=len(test), payload=test.to_csv(index=False)
        )
        session.add(job)
        session.commit()
        job_id = job.id
    log.info("seeding %d test-split customers as batch %s", len(test), job_id)
    process_job(factory, ScoringService.load(), job_id)
    return job_id


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only the first N customers")
    args = parser.parse_args()
    configure_logging()
    print(seed_test_split(args.limit))


if __name__ == "__main__":
    main()
