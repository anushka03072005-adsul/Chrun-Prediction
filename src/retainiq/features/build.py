"""Feature engineering and the preprocessing ``ColumnTransformer``.

Everything here is a scikit-learn transformer so it lives *inside* the model pipeline and is
fitted only on the training folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADDON_SERVICES: list[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
CONTRACT_MONTHS: dict[str, int] = {"Month-to-month": 0, "One year": 12, "Two year": 24}


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Add engineered features. Stateless (row-wise), so it cannot leak across folds."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> TelcoFeatureEngineer:
        """Record input column names; there is nothing to learn."""
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``X`` with the engineered columns appended."""
        out = X.copy()
        # n_addon_services: how many optional services the customer subscribes to. More
        # add-ons means more switching cost / product "stickiness", a known churn driver.
        out["n_addon_services"] = (out[ADDON_SERVICES] == "Yes").sum(axis=1).astype(float)
        # charges_per_tenure_month: average amount actually billed per month so far.
        # Comparing it with MonthlyCharges reveals recent price increases or plan upgrades,
        # which the raw columns only show jointly. tenure 0 -> 0 (nothing billed yet).
        tenure = out["tenure"].astype(float)
        out["charges_per_tenure_month"] = np.where(
            tenure > 0, out["TotalCharges"] / tenure.where(tenure > 0, 1.0), 0.0
        )
        # contract_months: contract length is genuinely ordinal (0 < 12 < 24 months of
        # commitment), so an ordinal encoding adds monotonic signal on top of the one-hot.
        out["contract_months"] = out["Contract"].map(CONTRACT_MONTHS).astype(float)
        # is_auto_payment: automatic payment removes a monthly "decision point" to leave.
        out["is_auto_payment"] = (
            out["PaymentMethod"].str.contains("automatic", regex=False).astype(float)
        )
        return out

    def get_feature_names_out(self, input_features: Any = None) -> NDArray[Any]:
        """Names after transformation (input names plus engineered names)."""
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", [])
        base = list(input_features)
        return np.array(
            base
            + ["n_addon_services", "charges_per_tenure_month", "contract_months", "is_auto_payment"]
        )


def preprocessing_steps(feature_cfg: dict[str, Any]) -> list[tuple[str, Any]]:
    """``[("engineer", ...), ("columns", ...)]``: feature engineering, then scaling (numeric)
    and one-hot encoding (nominal). Returned as flat steps because ``imblearn`` pipelines
    do not allow a nested ``Pipeline`` before a resampler.

    Columns not listed in the config (e.g. a stray ``customerID`` column) are dropped by the
    ``ColumnTransformer`` (``remainder="drop"``), so IDs can never become features.
    """
    numeric = list(feature_cfg["numeric"]) + list(feature_cfg["engineered"])
    passthrough = list(feature_cfg["binary_numeric"])
    nominal = list(feature_cfg["nominal"])
    columns = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("bin", "passthrough", passthrough),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                nominal,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return [("engineer", TelcoFeatureEngineer()), ("columns", columns)]


def build_preprocessor(feature_cfg: dict[str, Any]) -> Pipeline:
    """The preprocessing steps as a standalone scikit-learn ``Pipeline``."""
    return Pipeline(preprocessing_steps(feature_cfg))
