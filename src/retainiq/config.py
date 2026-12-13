"""Configuration loading. All paths in the YAML files are relative to the project root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# The repository root; RETAINIQ_ROOT overrides it (e.g. inside a container).
PROJECT_ROOT: Path = Path(os.environ.get("RETAINIQ_ROOT") or Path(__file__).resolve().parents[2])
CONFIG_DIR: Path = PROJECT_ROOT / "configs"


def load_yaml(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load a YAML file from the config directory and return it as a dict."""
    path = (config_dir or CONFIG_DIR) / name
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def load_model_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/model.yaml``."""
    return load_yaml("model.yaml", config_dir)


def load_business_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/business.yaml`` (business ASSUMPTIONS, not real data)."""
    return load_yaml("business.yaml", config_dir)


def resolve(path: str | Path) -> Path:
    """Resolve a config path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
