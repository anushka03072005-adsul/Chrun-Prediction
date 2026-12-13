"""Runtime settings from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Backend configuration. Defaults match ``docker-compose.yml`` for local development."""

    database_url: str
    redis_url: str
    batch_max_rows: int
    campaign_time_limit: float
    load_models: bool

    @classmethod
    def from_env(cls) -> Settings:
        """Read settings from the environment."""
        return cls(
            database_url=os.environ.get(
                "DATABASE_URL", "postgresql+psycopg://retainiq:retainiq@localhost:5432/retainiq"
            ),
            redis_url=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
            batch_max_rows=int(os.environ.get("BATCH_MAX_ROWS", "20000")),
            campaign_time_limit=float(os.environ.get("CAMPAIGN_TIME_LIMIT", "10")),
            load_models=os.environ.get("RETAINIQ_LOAD_MODELS", "1") != "0",
        )
