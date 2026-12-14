"""Portfolio overview: aggregates over the latest scores, for the dashboard's Overview page.

Everything is computed from stored scores (no hard-coded metrics). The Kaplan-Meier curves use
the *observed* churn labels of scored customers whose upload included a ``Churn`` column, with
tenure as the duration: a descriptive retention curve, separate from the survival model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from retainiq.optimize.options import best_option_per_customer, make_options

COLUMNS = [
    "contract",
    "tenure",
    "churn_observed",
    "risk",
    "at_risk",
    "clv",
    "value_at_risk",
]
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]


def risk_histogram(risk: pd.Series, at_risk: pd.Series, bins: int = 20) -> list[dict[str, Any]]:
    """Counts of customers per risk bin on [0, 1], split into at-risk and not."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(risk.to_numpy(float), edges[1:-1]), 0, bins - 1)
    flag = at_risk.to_numpy(bool)
    return [
        {
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "n_at_risk": int(((idx == i) & flag).sum()),
            "n_not_at_risk": int(((idx == i) & ~flag).sum()),
        }
        for i in range(bins)
    ]


def km_by_contract(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Kaplan-Meier retention by contract, from observed churn labels (months 0..max tenure)."""
    labelled = frame.dropna(subset=["churn_observed"])
    out: list[dict[str, Any]] = []
    for contract in [c for c in CONTRACT_ORDER if c in set(labelled["contract"])]:
        g = labelled[labelled["contract"] == contract]
        kmf = KaplanMeierFitter().fit(g["tenure"], g["churn_observed"].astype(int))
        months = np.arange(0, int(g["tenure"].max()) + 1)
        surv = kmf.survival_function_at_times(months).to_numpy(float)
        out.append(
            {
                "contract": contract,
                "n": int(len(g)),
                "n_churned": int(g["churn_observed"].sum()),
                "months": months.tolist(),
                "survival": [round(float(v), 4) for v in surv],
            }
        )
    return out


def campaign_scope(candidates: pd.DataFrame, acceptance: dict[str, float]) -> dict[str, Any]:
    """Budget scale, defined as in the Phase 4 back-test: each eligible customer's best plan by
    expected net value (risk reduction x CLV x acceptance - cost, positive only); ``full_cost``
    is what giving every such customer that plan would cost."""
    if candidates.empty:
        return {"n_with_offer": 0, "full_cost": 0.0}
    best = best_option_per_customer(make_options(candidates, acceptance))
    return {"n_with_offer": int(len(best)), "full_cost": float(best["cost"].sum())}


def summarise(
    frame: pd.DataFrame, threshold: float, scope: dict[str, Any], bins: int = 20
) -> dict[str, Any]:
    """The Overview payload from one row per customer (``COLUMNS``) and the campaign scope."""
    at = frame["at_risk"].astype(bool)
    segments: list[dict[str, Any]] = []
    for contract, g in frame.groupby("contract", sort=False):
        segments.append(
            {
                "contract": str(contract),
                "n": int(len(g)),
                "n_at_risk": int(g["at_risk"].sum()),
                "mean_risk": float(g["risk"].mean()),
                "value_at_risk": float(g["value_at_risk"].sum()),
            }
        )
    order = {c: i for i, c in enumerate(CONTRACT_ORDER)}
    segments.sort(key=lambda s: order.get(s["contract"], len(order)))
    eligible = frame[at]
    return {
        "n_customers": int(len(frame)),
        "n_at_risk": int(at.sum()),
        "threshold": float(threshold),
        "mean_risk": float(frame["risk"].mean()) if len(frame) else 0.0,
        "total_clv": float(frame["clv"].sum()),
        "total_value_at_risk": float(frame["value_at_risk"].sum()),
        "at_risk_value_at_risk": float(eligible["value_at_risk"].sum()),
        "n_labelled": int(frame["churn_observed"].notna().sum()),
        "risk_histogram": risk_histogram(frame["risk"], at, bins),
        "segments": segments,
        "km_by_contract": km_by_contract(frame),
        "campaign": {"n_eligible": int(len(eligible)), **scope},
    }
