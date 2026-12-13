"""Scoring service: everything the API needs from the models, loaded once.

Given clean customer features (any customers, not only those in the training CSV), it returns
churn risk, survival outlook and CLV, SHAP drivers and every catalogue plan with positive
expected net value. Plan scoring for many customers is done in a single ``predict_proba`` call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from retainiq.actions.catalogue import Catalogue, Plan, load_catalogue, plan_name
from retainiq.actions.explain import RiskExplainer
from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import TARGET
from retainiq.data.schema import CleanTelcoSchema
from retainiq.survival.outlook import OutlookEngine, build_engine, conditional_survival

FEATURES: list[str] = [c for c in CleanTelcoSchema.columns if c != TARGET]


@dataclass
class PlanScore:
    """One retention plan for one customer (Phase 3 definition of net value)."""

    action: str
    actions: list[str]
    groups: list[str]
    description: str
    risk_after: float
    risk_reduction: float
    cost: float
    expected_net_value: float


@dataclass
class CustomerScore:
    """Everything computed for one customer."""

    customer_id: str
    risk: float
    at_risk: bool
    p_churn: dict[int, float]
    clv: float
    drivers: list[dict[str, Any]]
    plans: list[PlanScore] = field(default_factory=list)  # positive net value, best first


@dataclass
class ScoringService:
    """Risk model, survival outlook engine, SHAP explainer and catalogue."""

    risk_model: Any
    outlook: OutlookEngine
    catalogue: Catalogue
    explainer: RiskExplainer
    threshold: float
    risk_meta: dict[str, Any]
    survival_meta: dict[str, Any]
    business: dict[str, Any]

    @property
    def model_version(self) -> str:
        """Versions of both models, from their MLflow run IDs."""
        return (
            f"risk:{self.risk_meta['mlflow_run_id']}|survival:{self.survival_meta['mlflow_run_id']}"
        )

    @classmethod
    def load(cls, config_dir: Path | None = None) -> ScoringService:
        """Load the saved Phase 1 and Phase 2 models."""
        cfg = load_model_config(config_dir)
        biz = load_business_config(config_dir)
        risk_meta = json.loads(
            resolve(cfg["artifacts"]["metadata_path"]).read_text(encoding="utf-8")
        )
        surv_meta = json.loads(
            resolve(cfg["survival"]["artifacts"]["metadata_path"]).read_text(encoding="utf-8")
        )
        risk_model = joblib.load(resolve(cfg["artifacts"]["model_path"]))
        outlook = build_engine(joblib.load(resolve(surv_meta["chosen_model_path"])), config_dir)
        return cls(
            risk_model=risk_model,
            outlook=outlook,
            catalogue=load_catalogue(biz, FEATURES),
            explainer=RiskExplainer(risk_model, list(cfg["features"]["nominal"])),
            threshold=float(risk_meta["threshold"]),
            risk_meta=risk_meta,
            survival_meta=surv_meta,
            business=biz,
        )

    def risk(self, X: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Calibrated churn probability per row."""
        out: np.ndarray[Any, Any] = self.risk_model.predict_proba(X[FEATURES])[:, 1]
        return out

    def survival_curve(self, X: pd.DataFrame, months: int = 24) -> np.ndarray[Any, Any]:
        """P(still a customer m months from now | current tenure), m = 0..months."""
        tenure = np.minimum(X["tenure"].to_numpy(int), self.outlook.max_month)
        return conditional_survival(self.outlook.curves(X[FEATURES]), tenure, months)

    def score_plans(
        self, X: pd.DataFrame, risk: np.ndarray[Any, Any], clv: np.ndarray[Any, Any]
    ) -> list[list[PlanScore]]:
        """Plans with positive expected net value for every row, best first.

        ``net = (risk_before - risk_after) * CLV - cost``, identical to
        :meth:`retainiq.actions.recommend.RecommendEngine.score_plans`.
        """
        per_row: list[list[Plan]] = []
        frames: list[pd.DataFrame] = []
        costs: list[list[float]] = []
        for i in range(len(X)):
            row = X.iloc[i]
            plans = self.catalogue.plans_for(row)
            per_row.append(plans)
            costs.append([Catalogue.plan_cost(p, row) for p in plans])
            if plans:
                frames.append(self.catalogue.apply_all(plans, row))
        after = self.risk(pd.concat(frames, ignore_index=True)) if frames else np.array([])
        out: list[list[PlanScore]] = []
        pos = 0
        for i, plans in enumerate(per_row):
            scored: list[PlanScore] = []
            for plan, cost in zip(plans, costs[i], strict=True):
                r_after = float(after[pos])
                pos += 1
                reduction = float(risk[i]) - r_after
                net = reduction * float(clv[i]) - cost
                if net > 0:
                    scored.append(
                        PlanScore(
                            action=plan_name(plan),
                            actions=[a.name for a in plan],
                            groups=[a.group for a in plan],
                            description="; ".join(a.description for a in plan),
                            risk_after=r_after,
                            risk_reduction=reduction,
                            cost=float(cost),
                            expected_net_value=net,
                        )
                    )
            scored.sort(key=lambda p: (-p.expected_net_value, p.cost))
            out.append(scored)
        return out

    def score(self, X: pd.DataFrame, top_drivers: int = 5) -> list[CustomerScore]:
        """Full scoring for every row of ``X`` (index = customer IDs, columns = features)."""
        X = X[FEATURES]
        risk = self.risk(X)
        outlook = self.outlook.outlook_frame(X)
        clv = outlook["clv"].to_numpy()
        drivers = self.explainer.explain_frame(X, top_drivers)
        plans = self.score_plans(X, risk, clv)
        horizons = self.outlook.horizons
        return [
            CustomerScore(
                customer_id=str(cid),
                risk=float(risk[i]),
                at_risk=bool(risk[i] >= self.threshold),
                p_churn={h: float(outlook[f"p_churn_{h}m"].iloc[i]) for h in horizons},
                clv=float(clv[i]),
                drivers=drivers[i],
                plans=plans[i],
            )
            for i, cid in enumerate(X.index)
        ]
