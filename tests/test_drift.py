"""Drift summary parsing (no Evidently import) and an end-to-end Evidently run (slow)."""

from __future__ import annotations

import pandas as pd
import pytest

from retainiq.monitoring.drift import column_drifted, summarise

SNAPSHOT = {
    "metrics": [
        {"metric_name": "DriftedColumnsCount(drift_share=0.5)", "value": "{'count': 2.0}"},
        {
            "metric_name": "ValueDrift(column=tenure,method=K-S p_value,threshold=0.05)",
            "value": "0.001",
        },
        {
            "metric_name": "ValueDrift(column=Contract,method=Z-test p_value,threshold=0.05)",
            "value": 0.4,
        },
        {
            "metric_name": "ValueDrift(column=MonthlyCharges,method=Wasserstein distance (normed),"
            "threshold=0.1)",
            "value": "0.25",
        },
        {
            "metric_name": "ValueDrift(column=gender,method=Jensen-Shannon distance,threshold=0.1)",
            "value": 0.01,
        },
    ]
}


def test_direction_of_each_kind_of_test() -> None:
    assert column_drifted("K-S p_value", 0.01, 0.05)
    assert not column_drifted("K-S p_value", 0.2, 0.05)
    assert column_drifted("Wasserstein distance (normed)", 0.2, 0.1)
    assert not column_drifted("Jensen-Shannon distance", 0.05, 0.1)


def test_summary_counts_and_order() -> None:
    s = summarise(SNAPSHOT, n_current=100, n_reference=5634)
    assert s["n_columns"] == 4 and s["n_drifted"] == 2 and s["share_drifted"] == 0.5
    assert s["dataset_drift"]  # 2 of 4 >= the 0.5 share
    assert [c["column"] for c in s["columns"]] == ["MonthlyCharges", "tenure", "Contract", "gender"]
    assert s["columns"][0]["method"] == "Wasserstein distance (normed)"


def test_empty_snapshot() -> None:
    s = summarise({"metrics": []}, 0, 0)
    assert s["n_columns"] == 0 and not s["dataset_drift"]


@pytest.mark.slow
def test_evidently_detects_a_shifted_batch() -> None:
    from retainiq.config import load_model_config, resolve
    from retainiq.monitoring.drift import reference_frame, run_drift

    if not resolve(load_model_config()["data"]["raw_path"]).exists():
        pytest.skip("dataset missing")
    ref = reference_frame()
    same, _ = run_drift(ref.sample(400, random_state=0), ref)
    shifted = ref.sample(400, random_state=1).copy()
    shifted["Contract"] = "Month-to-month"
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] * 1.5
    moved, html = run_drift(shifted, ref)
    flags = {c["column"]: c["drifted"] for c in moved["columns"]}
    assert flags["Contract"] and flags["MonthlyCharges"]
    assert moved["n_drifted"] > same["n_drifted"]
    assert len(moved["columns"]) == 19 and "<html" in html.lower()
    with pytest.raises(ValueError, match="at least"):
        run_drift(pd.DataFrame(columns=ref.columns))
