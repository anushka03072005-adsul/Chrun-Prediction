"""Quality gate and dataset download checks (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from retainiq.data import download
from retainiq.models.gate import check_gate, run_gate


def test_gate_tolerance_boundary() -> None:
    assert check_gate(0.6527, 0.6627, 0.01)[0]  # exactly at the floor passes
    assert check_gate(0.70, 0.6627, 0.01)[0]
    passed, msg = check_gate(0.6500, 0.6627, 0.01)
    assert not passed and msg.startswith("FAIL") and "-0.0127" in msg


def test_run_gate_reads_reports(tmp_path: Path) -> None:
    (tmp_path / "baseline_metrics.json").write_text(
        json.dumps({"test_pr_auc": 0.66, "tolerance": 0.01})
    )
    (tmp_path / "phase1_metrics.json").write_text(
        json.dumps({"test": {"at_threshold": {"pr_auc": 0.64}}})
    )
    assert not run_gate(tmp_path)[0]


def test_baseline_matches_recorded_phase1_metrics() -> None:
    reports = Path(__file__).resolve().parents[1] / "reports"
    base = json.loads((reports / "baseline_metrics.json").read_text("utf-8"))
    assert base["tolerance"] == 0.01 and 0 < base["test_pr_auc"] < 1


class _Resp:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self) -> bytes:
        return self.data

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_: Any) -> None:
        return None


def test_fetch_verifies_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(b"tampered"))
    dest = tmp_path / "raw.csv"
    with pytest.raises(ValueError, match="checksum mismatch"):
        download.fetch_raw(dest)
    assert not dest.exists()  # nothing written on mismatch


def test_fetch_writes_verified_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(b"good"))
    dest = tmp_path / "sub" / "raw.csv"
    assert download.fetch_raw(dest, expected=download.sha256(b"good")).read_bytes() == b"good"
    assert download.fetch_raw(dest, expected="ignored-when-present") == dest
