"""Runtime settings from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env_file(path: Path = ENV_FILE) -> None:
    """Read ``KEY=VALUE`` lines from ``.env`` into the environment (existing values win).

    Keeps secrets such as ``GROQ_API_KEY`` out of code and out of git (``.env`` is ignored).
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Settings:
    """Backend configuration. Defaults match ``docker-compose.yml`` for local development."""

    database_url: str
    redis_url: str
    batch_max_rows: int
    campaign_time_limit: float
    load_models: bool
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> Settings:
        """Read settings from the environment (after loading ``.env`` if present)."""
        load_env_file()
        return cls(
            database_url=os.environ.get(
                "DATABASE_URL", "postgresql+psycopg://retainiq:retainiq@localhost:5434/retainiq"
            ),
            redis_url=os.environ.get("REDIS_URL", "redis://localhost:6381/0"),
            batch_max_rows=int(os.environ.get("BATCH_MAX_ROWS", "20000")),
            campaign_time_limit=float(os.environ.get("CAMPAIGN_TIME_LIMIT", "10")),
            load_models=os.environ.get("RETAINIQ_LOAD_MODELS", "1") != "0",
            groq_api_key=os.environ.get("GROQ_API_KEY") or None,
            groq_model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            cors_origins=parse_origins(os.environ.get("CORS_ORIGINS", "")),
        )


def parse_origins(raw: str) -> tuple[str, ...]:
    """Comma-separated browser origins allowed to call the API (e.g. the Firebase site).

    Empty means same-origin only (the dashboard is then served behind the same host). A
    wildcard is refused: the dashboard is the only intended browser client.
    """
    origins = tuple(o.strip().rstrip("/") for o in raw.split(",") if o.strip())
    if "*" in origins:
        raise ValueError("CORS_ORIGINS must list explicit origins, not '*'")
    for o in origins:
        if not o.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise ValueError(f"CORS origin must be https (or localhost): {o!r}")
    return origins
