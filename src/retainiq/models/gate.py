"""Model quality gate: a retrained model must not lose more than ``tolerance`` test PR-AUC.

``reports/baseline_metrics.json`` records the accepted model's held-out PR-AUC; CI retrains with
the fixed seed and compares the new ``reports/phase1_metrics.json`` against it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from retainiq.config import load_model_config, resolve


def check_gate(current: float, baseline: float, tolerance: float) -> tuple[bool, str]:
    """``(passed, message)``: passes when ``current >= baseline - tolerance``."""
    floor = baseline - tolerance
    passed = current >= floor
    verdict = "PASS" if passed else "FAIL"
    return passed, (
        f"{verdict}: test PR-AUC {current:.4f} vs baseline {baseline:.4f} "
        f"(minimum {floor:.4f}, change {current - baseline:+.4f})"
    )


def run_gate(reports_dir: Path | None = None) -> tuple[bool, str]:
    """Compare the latest training report with the recorded baseline."""
    reports = reports_dir or resolve(load_model_config()["artifacts"]["reports_dir"])
    baseline: dict[str, Any] = json.loads((reports / "baseline_metrics.json").read_text("utf-8"))
    latest: dict[str, Any] = json.loads((reports / "phase1_metrics.json").read_text("utf-8"))
    current = float(latest["test"]["at_threshold"]["pr_auc"])
    passed, message = check_gate(
        current, float(baseline["test_pr_auc"]), float(baseline["tolerance"])
    )
    final = latest.get("final", {})
    return passed, f"{message}; model {final.get('candidate')} ({final.get('calibration')})"
