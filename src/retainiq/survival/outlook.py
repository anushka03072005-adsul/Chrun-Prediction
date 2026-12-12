"""Per-customer outlook: conditional churn probabilities and expected remaining value (CLV).

For a customer with current tenure ``t`` and survival curve ``S``:

- ``P(churn within h months | active at t) = 1 - S(t + h) / S(t)``
- ``CLV = sum_{m=1..H} MonthlyCharges * S(t + m) / S(t) / (1 + r) ** m``

Curves are only observed up to the longest tenure in the data (72 months). Beyond it they are
extended with the constant hazard of the last ``window`` observed months, so that long-tenure
customers do not get an (incorrect) zero churn probability from a flat curve.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import load_clean
from retainiq.survival.data import DURATION
from retainiq.survival.models import SurvivalModel

EPS = 1e-9


class Outlook(TypedDict):
    """Result of :func:`customer_outlook`."""

    customer_id: str
    tenure: int
    monthly_charges: float
    p_churn_3m: float
    p_churn_6m: float
    p_churn_12m: float
    clv: float
    model: str


def extend_curves(
    surv: NDArray[np.float64], max_month: int, extra_months: int, window: int
) -> NDArray[np.float64]:
    """Extend curves sampled at months ``0..max_month`` to ``0..max_month + extra_months``.

    The tail uses a constant monthly hazard estimated from ``S(max_month - window)`` to
    ``S(max_month)``.
    """
    surv = np.clip(np.asarray(surv, float), EPS, 1.0)
    if surv.shape[1] != max_month + 1:
        raise ValueError(f"expected {max_month + 1} columns (months 0..{max_month})")
    s_end = surv[:, max_month]
    s_start = surv[:, max_month - window]
    hazard = np.clip(-np.log(s_end / s_start) / window, 0.0, None)  # (n,)
    k = np.arange(1, extra_months + 1)
    tail = s_end[:, None] * np.exp(-hazard[:, None] * k[None, :])
    return np.hstack([surv, tail])


def conditional_survival(
    curves: NDArray[np.float64], tenure: NDArray[Any], horizon: int
) -> NDArray[np.float64]:
    """``S(t + m) / S(t)`` for ``m = 0..horizon``; rows = customers. ``curves`` cover months
    ``0..T`` with ``T >= max(tenure) + horizon``."""
    t = np.asarray(tenure, int)
    if curves.shape[1] <= t.max() + horizon:
        raise ValueError("curves do not extend far enough for this horizon")
    idx = t[:, None] + np.arange(horizon + 1)[None, :]
    rows = np.arange(len(t))[:, None]
    window = curves[rows, idx]
    out: NDArray[np.float64] = np.clip(window / np.maximum(window[:, :1], EPS), 0.0, 1.0)
    return out


def churn_probabilities(cond: NDArray[np.float64], horizons: list[int]) -> NDArray[np.float64]:
    """``1 - S(t + h) / S(t)`` for each horizon (columns)."""
    out: NDArray[np.float64] = 1.0 - cond[:, horizons]
    return out


def expected_value(
    cond: NDArray[np.float64], monthly_charges: NDArray[Any], horizon: int, discount_rate: float
) -> NDArray[np.float64]:
    """Discounted expected revenue over months ``1..horizon``."""
    m = np.arange(1, horizon + 1)
    disc = (1.0 + discount_rate) ** -m
    out: NDArray[np.float64] = np.asarray(monthly_charges, float) * (cond[:, 1:] @ disc)
    return out


@dataclass
class OutlookEngine:
    """A fitted survival model plus the settings needed to compute outlooks."""

    model: SurvivalModel
    max_month: int
    window: int
    horizons: list[int]
    clv_horizon: int
    discount_rate: float

    def curves(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Unconditional survival curves for months ``0..max_month + clv_horizon``."""
        extra = max(self.clv_horizon, max(self.horizons))
        base = self.model.survival_matrix(X, np.arange(self.max_month + 1, dtype=float))
        base[:, 0] = 1.0
        return extend_curves(base, self.max_month, extra, self.window)

    def outlook_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Outlook for every row of ``X`` (index preserved)."""
        tenure = np.minimum(X[DURATION].to_numpy(int), self.max_month)
        span = max(self.clv_horizon, max(self.horizons))
        cond = conditional_survival(self.curves(X), tenure, span)
        probs = churn_probabilities(cond, self.horizons)
        clv = expected_value(
            cond[:, : self.clv_horizon + 1],
            X["MonthlyCharges"].to_numpy(),
            self.clv_horizon,
            self.discount_rate,
        )
        out = pd.DataFrame(
            {f"p_churn_{h}m": probs[:, i] for i, h in enumerate(self.horizons)}, index=X.index
        )
        out["clv"] = clv
        return out


def build_engine(model: SurvivalModel, config_dir: Path | None = None) -> OutlookEngine:
    """Wrap a fitted model with the settings from ``configs/``."""
    s = load_model_config(config_dir)["survival"]
    c = load_business_config(config_dir)["clv"]
    return OutlookEngine(
        model=model,
        max_month=int(s["max_observed_month"]),
        window=int(s["extrapolation_window"]),
        horizons=[int(h) for h in s["horizons"]],
        clv_horizon=int(c["horizon_months"]),
        discount_rate=float(c["monthly_discount_rate"]),
    )


@lru_cache(maxsize=1)
def _default_engine_and_data() -> tuple[OutlookEngine, pd.DataFrame]:
    cfg = load_model_config()
    meta = json.loads(
        resolve(cfg["survival"]["artifacts"]["metadata_path"]).read_text(encoding="utf-8")
    )
    model = joblib.load(resolve(meta["chosen_model_path"]))
    return build_engine(model), load_clean(resolve(cfg["data"]["raw_path"]))


def customer_outlook(
    customer_id: str,
    engine: OutlookEngine | None = None,
    data: pd.DataFrame | None = None,
) -> Outlook:
    """Churn probability within 3 / 6 / 12 months (given current tenure) and 24-month CLV.

    Uses the saved survival model chosen in Phase 2 unless ``engine`` / ``data`` are given.
    Raises ``KeyError`` for an unknown ``customer_id``.
    """
    if engine is None or data is None:
        default_engine, default_data = _default_engine_and_data()
        engine = engine or default_engine
        data = default_data if data is None else data
    if customer_id not in data.index:
        raise KeyError(f"unknown customer_id: {customer_id!r}")
    row = data.loc[[customer_id]]
    res = engine.outlook_frame(row).iloc[0]
    return Outlook(
        customer_id=customer_id,
        tenure=int(row[DURATION].iloc[0]),
        monthly_charges=float(row["MonthlyCharges"].iloc[0]),
        p_churn_3m=float(res["p_churn_3m"]),
        p_churn_6m=float(res["p_churn_6m"]),
        p_churn_12m=float(res["p_churn_12m"]),
        clv=float(res["clv"]),
        model=engine.model.name,
    )
