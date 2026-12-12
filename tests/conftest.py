"""Shared fixtures. Tests that need the real dataset are skipped if it is absent."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from retainiq.config import load_model_config, resolve
from retainiq.data.load import load_clean, load_raw


@pytest.fixture(scope="session")
def model_cfg() -> dict[str, Any]:
    return load_model_config()


@pytest.fixture(scope="session")
def raw_df(model_cfg: dict[str, Any]) -> pd.DataFrame:
    path = resolve(model_cfg["data"]["raw_path"])
    if not path.exists():
        pytest.skip(f"dataset not found at {path}")
    return load_raw(path)


@pytest.fixture(scope="session")
def clean_df(model_cfg: dict[str, Any]) -> pd.DataFrame:
    path = resolve(model_cfg["data"]["raw_path"])
    if not path.exists():
        pytest.skip(f"dataset not found at {path}")
    return load_clean(path)


@pytest.fixture()
def tmp_path() -> Iterator[Path]:
    """Plain temp dir. Overrides pytest's built-in, whose ``os.symlink`` call is very slow
    on some Windows machines (~30 s per session)."""
    with tempfile.TemporaryDirectory(prefix="retainiq-test-", ignore_cleanup_errors=True) as d:
        yield Path(d)
