"""CORS for a dashboard hosted on another origin (no database needed)."""

from __future__ import annotations

import pytest
from app.main import create_app
from app.settings import Settings, parse_origins
from fastapi.testclient import TestClient

SITE = "https://retainiq-demo.web.app"


def _client(origins: tuple[str, ...]) -> TestClient:
    settings = Settings(
        database_url="postgresql+psycopg://x:x@localhost:1/x",
        redis_url="redis://localhost:1/0",
        batch_max_rows=10,
        campaign_time_limit=1.0,
        load_models=False,
        cors_origins=origins,
    )
    return TestClient(create_app(settings))


def _preflight(client: TestClient, origin: str) -> dict[str, str]:
    r = client.options(
        "/overview",
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )
    return dict(r.headers)


def test_allowed_origin_gets_cors_headers() -> None:
    headers = _preflight(_client((SITE,)), SITE)
    assert headers.get("access-control-allow-origin") == SITE


def test_other_origins_and_default_get_none() -> None:
    assert "access-control-allow-origin" not in _preflight(_client((SITE,)), "https://evil.example")
    assert "access-control-allow-origin" not in _preflight(_client(()), SITE)


def test_parse_origins_rules() -> None:
    assert parse_origins(f" {SITE}/ , http://localhost:5173") == (SITE, "http://localhost:5173")
    assert parse_origins("") == ()
    with pytest.raises(ValueError, match="explicit"):
        parse_origins("*")
    with pytest.raises(ValueError, match="https"):
        parse_origins("http://insecure.example")
