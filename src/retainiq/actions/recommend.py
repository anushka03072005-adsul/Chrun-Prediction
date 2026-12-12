"""Next-best-action: exhaustive search over catalogue plans, ranked by expected net value.

For customer ``i`` and plan ``a``:

    net_value(i, a) = (risk_before(i) - risk_after(i, a)) * CLV(i) - cost(i, a)

``risk`` is the calibrated Phase 1 churn probability; ``CLV`` is the Phase 2 24-month expected
revenue at the customer's current outlook. Acceptance rates are not applied here (Phase 4).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypedDict

import joblib
import numpy as np
import pandas as pd

from retainiq.actions.catalogue import Catalogue, Plan, customer_row, load_catalogue, plan_name
from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import TARGET, load_clean
from retainiq.survival.outlook import build_engine


class Recommendation(TypedDict):
    """One ranked plan for a customer."""

    rank: int
    action: str
    actions: list[str]
    description: str
    risk_before: float
    risk_after: float
    risk_reduction: float
    clv: float
    cost: float
    expected_net_value: float


@dataclass
class RecommendEngine:
    """Risk model + per-customer CLV + catalogue."""

    risk_model: Any
    catalogue: Catalogue
    features: pd.DataFrame  # clean features, index = customerID
    clv: pd.Series  # index = customerID

    def risk(self, X: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Calibrated churn probability."""
        out: np.ndarray[Any, Any] = self.risk_model.predict_proba(X)[:, 1]
        return out

    def score_plans(self, customer_id: str) -> pd.DataFrame:
        """Every applicable plan for one customer with risk, cost and net value (unsorted)."""
        if customer_id not in self.features.index:
            raise KeyError(f"unknown customer_id: {customer_id!r}")
        row = customer_row(self.features, customer_id)
        plans = self.catalogue.plans_for(row)
        base = self.features.loc[[customer_id]]
        risk_before = float(self.risk(base)[0])
        clv = float(self.clv.loc[customer_id])
        if not plans:
            return pd.DataFrame()
        modified = self.catalogue.apply_all(plans, row)
        risk_after = self.risk(modified)
        cost = np.array([Catalogue.plan_cost(p, row) for p in plans])
        reduction = risk_before - risk_after
        return pd.DataFrame(
            {
                "plan": plans,
                "action": [plan_name(p) for p in plans],
                "risk_before": risk_before,
                "risk_after": risk_after,
                "risk_reduction": reduction,
                "clv": clv,
                "cost": cost,
                "expected_net_value": reduction * clv - cost,
            }
        )

    def recommend(self, customer_id: str, k: int = 3) -> list[Recommendation]:
        """Top ``k`` plans by expected net value (ties broken by lower cost)."""
        scored = self.score_plans(customer_id)
        if scored.empty:
            return []
        top = scored.sort_values(["expected_net_value", "cost"], ascending=[False, True]).head(k)
        out: list[Recommendation] = []
        for rank, (_, r) in enumerate(top.iterrows(), start=1):
            plan: Plan = r["plan"]
            out.append(
                Recommendation(
                    rank=rank,
                    action=str(r["action"]),
                    actions=[a.name for a in plan],
                    description="; ".join(a.description for a in plan),
                    risk_before=float(r["risk_before"]),
                    risk_after=float(r["risk_after"]),
                    risk_reduction=float(r["risk_reduction"]),
                    clv=float(r["clv"]),
                    cost=float(r["cost"]),
                    expected_net_value=float(r["expected_net_value"]),
                )
            )
        return out


@lru_cache(maxsize=1)
def default_engine() -> RecommendEngine:
    """Engine built from the saved Phase 1 risk model and Phase 2 survival model."""
    cfg = load_model_config()
    biz = load_business_config()
    df = load_clean(resolve(cfg["data"]["raw_path"]))
    X = df.drop(columns=[TARGET])
    risk_model = joblib.load(resolve(cfg["artifacts"]["model_path"]))
    meta = json.loads(
        resolve(cfg["survival"]["artifacts"]["metadata_path"]).read_text(encoding="utf-8")
    )
    surv = build_engine(joblib.load(resolve(meta["chosen_model_path"])))
    clv = surv.outlook_frame(X)["clv"]
    return RecommendEngine(risk_model, load_catalogue(biz, list(X.columns)), X, clv)


def recommend_actions(
    customer_id: str, k: int = 3, engine: RecommendEngine | None = None
) -> list[Recommendation]:
    """Top ``k`` retention plans for a customer: action, new risk, cost, expected net value.

    Uses the saved models unless ``engine`` is given. Raises ``KeyError`` for unknown IDs.
    """
    return (engine or default_engine()).recommend(customer_id, k)
