"""Survival framing of the Telco data: duration = tenure, event = Churn.

The covariate encoder is designed for Cox regression: every column is interpretable as a
hazard ratio and there are no perfectly collinear dummies (e.g. "No internet service" is
encoded once, via ``internet_none``, not once per add-on column).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sksurv.util import Surv

from retainiq.data.load import TARGET

DURATION = "tenure"
# Never used as survival covariates: tenure is the duration itself, and TotalCharges
# (~ tenure x MonthlyCharges) would leak it.
EXCLUDED = ("tenure", "TotalCharges")

YES_COLUMNS: dict[str, str] = {
    "Partner": "has_partner",
    "Dependents": "has_dependents",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "PaperlessBilling": "paperless_billing",
}
# Nominal columns: (source column, value) -> output name. The omitted level is the baseline.
DUMMIES: list[tuple[str, str, str]] = [
    ("InternetService", "Fiber optic", "internet_fiber"),  # baseline: DSL
    ("InternetService", "No", "internet_none"),
    ("Contract", "One year", "contract_one_year"),  # baseline: Month-to-month
    ("Contract", "Two year", "contract_two_year"),
    ("PaymentMethod", "Electronic check", "pay_electronic_check"),  # baseline: bank transfer
    ("PaymentMethod", "Mailed check", "pay_mailed_check"),
    ("PaymentMethod", "Credit card (automatic)", "pay_credit_card"),
]
COVARIATES: list[str] = (
    ["senior_citizen", "is_male"]
    + list(YES_COLUMNS.values())
    + [name for _, _, name in DUMMIES]
    + ["monthly_charges_z"]
)


class SurvivalEncoder(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Encode raw Telco features into Cox-friendly numeric covariates.

    Only ``MonthlyCharges`` is learned (standardised with the training mean/std).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> SurvivalEncoder:
        """Learn the MonthlyCharges mean and standard deviation."""
        self.mean_ = float(X["MonthlyCharges"].mean())
        self.std_ = float(X["MonthlyCharges"].std()) or 1.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the covariate frame (columns = :data:`COVARIATES`, index preserved)."""
        out = pd.DataFrame(index=X.index)
        out["senior_citizen"] = X["SeniorCitizen"].astype(float)
        out["is_male"] = (X["gender"] == "Male").astype(float)
        for src, name in YES_COLUMNS.items():
            out[name] = (X[src] == "Yes").astype(float)
        for src, value, name in DUMMIES:
            out[name] = (X[src] == value).astype(float)
        out["monthly_charges_z"] = (X["MonthlyCharges"] - self.mean_) / self.std_
        return out[COVARIATES]

    def get_feature_names_out(self, input_features: Any = None) -> NDArray[Any]:
        """Output column names."""
        return np.array(COVARIATES, dtype=object)


def survival_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for fitting: ``tenure > 0``.

    Customers with ``tenure == 0`` are censored at time 0; they carry no information for the
    partial likelihood or Kaplan-Meier and are excluded from fitting (they can still be scored).
    """
    return df[df[DURATION] > 0]


def durations_events(df: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """``(duration, event)`` arrays from a clean frame."""
    return df[DURATION].to_numpy(dtype=float), df[TARGET].to_numpy().astype(bool)


def to_structured(df: pd.DataFrame) -> NDArray[Any]:
    """scikit-survival structured array (``event``, ``time``)."""
    t, e = durations_events(df)
    out: NDArray[Any] = Surv.from_arrays(event=e, time=t)
    return out
