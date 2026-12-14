"""Fetch the public IBM Telco churn CSV (for CI and fresh clones), verified by content hash.

The raw file is git-ignored. This public mirror holds exactly the same 7,043 rows and 21 columns
as the Kaggle file used to build the project (line endings differ, which the loader ignores);
the SHA-256 pins that exact copy, so a changed upstream file fails loudly instead of silently
changing the training data.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from retainiq.config import load_model_config, resolve

URL = (
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/"
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def sha256(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def fetch_raw(dest: Path | None = None, url: str = URL, expected: str = SHA256) -> Path:
    """Download the raw CSV to ``dest`` (default: ``data.raw_path``) unless it already exists.

    Raises ``ValueError`` if the download does not match ``expected``; nothing is written then.
    """
    dest = dest or resolve(load_model_config()["data"]["raw_path"])
    if dest.exists():
        return dest
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 - fixed https URL
        data: bytes = resp.read()
    got = sha256(data)
    if got != expected:
        raise ValueError(f"dataset checksum mismatch: expected {expected}, got {got}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest
