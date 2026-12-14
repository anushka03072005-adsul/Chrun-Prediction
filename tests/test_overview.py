"""Overview aggregation (pure function, no database)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from app.overview import COLUMNS, campaign_scope, risk_histogram, summarise

SCOPE = {"n_with_offer": 1, "full_cost": 12.0}


def _frame() -> pd.DataFrame:
    rows = [
        ("Month-to-month", 1, 1, 0.90, True, 100.0, 90.0),
        ("Month-to-month", 3, 0, 0.60, True, 200.0, 120.0),
        ("Month-to-month", 5, 1, 0.20, False, 300.0, 60.0),
        ("Two year", 40, 0, 0.05, False, 900.0, 45.0),
        ("Two year", 60, None, 0.10, False, 800.0, 80.0),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def test_histogram_bins_and_edges() -> None:
    risk = pd.Series([0.0, 0.049, 0.05, 0.999, 1.0])
    bins = risk_histogram(risk, pd.Series([False, False, True, True, True]), bins=20)
    assert len(bins) == 20 and bins[0]["lower"] == 0.0 and bins[-1]["upper"] == 1.0
    assert bins[0]["n_not_at_risk"] == 2 and bins[1]["n_at_risk"] == 1
    assert bins[-1]["n_at_risk"] == 2  # risk 1.0 lands in the last bin
    assert sum(b["n_at_risk"] + b["n_not_at_risk"] for b in bins) == 5


def test_summary_totals_segments_and_campaign_scope() -> None:
    out = summarise(_frame(), threshold=0.5, scope=SCOPE)
    assert out["n_customers"] == 5 and out["n_at_risk"] == 2 and out["n_labelled"] == 4
    assert np.isclose(out["total_value_at_risk"], 395.0)
    assert np.isclose(out["at_risk_value_at_risk"], 210.0)
    assert [s["contract"] for s in out["segments"]] == ["Month-to-month", "Two year"]
    assert out["campaign"] == {"n_eligible": 2, "n_with_offer": 1, "full_cost": 12.0}


def test_km_curve_uses_only_labelled_customers() -> None:
    curves = summarise(_frame(), threshold=0.5, scope=SCOPE)["km_by_contract"]
    km = {c["contract"]: c for c in curves}
    mtm = km["Month-to-month"]
    assert mtm["n"] == 3 and mtm["n_churned"] == 2 and mtm["months"][0] == 0
    # churn at 1 (3 at risk) then at 5 (1 at risk): S = 1, 2/3, ..., 0
    assert mtm["survival"][0] == 1.0 and np.isclose(mtm["survival"][1], 2 / 3, atol=1e-4)
    assert mtm["survival"][5] == 0.0
    assert km["Two year"]["n"] == 1  # the unlabelled customer is excluded
    assert all(np.diff(mtm["survival"]) <= 0)


def test_campaign_scope_matches_phase4_definition() -> None:
    cols = ["customer_id", "action", "groups", "base_cost", "risk_before", "risk_reduction", "clv"]
    cands = pd.DataFrame(
        [
            ("A", "discount_10", ("discount",), 10.0, 0.9, 0.5, 100.0),  # 0.5*100*0.5-10 = 15
            ("A", "discount_20", ("discount",), 30.0, 0.9, 0.7, 100.0),  # 35-30 = 5 (worse)
            ("B", "auto_payment", ("payment",), 50.0, 0.8, 0.2, 100.0),  # 0.2*100*0.5-50 < 0
        ],
        columns=cols,
    )
    scope = campaign_scope(cands, {"discount": 0.5, "payment": 0.5})
    assert scope == {"n_with_offer": 1, "full_cost": 10.0}  # A's best plan only; B has none
    assert campaign_scope(cands.iloc[0:0], {}) == {"n_with_offer": 0, "full_cost": 0.0}
