"""SHAP explanations for the Phase 1 risk model.

The saved model is ``CalibratedClassifierCV`` over five tree-model pipelines (one per internal
fold; XGBoost or LightGBM, whichever tuning selected). SHAP values are computed with
``TreeExplainer`` on each pipeline's model and
averaged, so they explain the ensemble's average log-odds margin *before* calibration
(calibration is monotone, so the ranking of drivers is preserved). One-hot columns are summed
back into their source feature for readable explanations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from numpy.typing import NDArray

NOMINAL_PREFIX = "cat__"


def raw_margin(model: Any, Z: Any) -> NDArray[Any]:
    """Log-odds margin (before the sigmoid) of a fitted XGBoost or LightGBM classifier.

    The two libraries name this differently, and LightGBM silently ignores XGBoost's
    ``output_margin`` (returning class labels), so the dispatch is explicit.
    """
    module = type(model).__module__
    if module.startswith("xgboost"):
        return np.asarray(model.predict(Z, output_margin=True), dtype=float)
    if module.startswith("lightgbm"):
        return np.asarray(model.predict(Z, raw_score=True), dtype=float)
    raise TypeError(f"unsupported model type for margins: {type(model).__name__}")


# Engineered features that are a pure re-encoding of one raw column are credited to it, so the
# contract effect is not split between `contract_months` and the Contract one-hot columns.
ENGINEERED_SOURCE: dict[str, str] = {
    "contract_months": "Contract",
    "is_auto_payment": "PaymentMethod",
}


def source_feature(name: str, nominal: list[str]) -> str:
    """Map a transformed column name to the feature a user would recognise.

    ``cat__Contract_Two year`` -> ``Contract``; ``num__tenure`` -> ``tenure``;
    ``num__contract_months`` -> ``Contract``; other engineered features (built from several
    columns) keep their own name.
    """
    bare = name.split("__", 1)[1] if "__" in name else name
    if name.startswith(NOMINAL_PREFIX):
        for col in sorted(nominal, key=len, reverse=True):
            if bare.startswith(col + "_"):
                return col
    return ENGINEERED_SOURCE.get(bare, bare)


class RiskExplainer:
    """Averaged TreeSHAP over the calibrated ensemble's base pipelines."""

    def __init__(self, calibrated_model: Any, nominal: list[str]) -> None:
        self.pipelines = [cc.estimator for cc in calibrated_model.calibrated_classifiers_]
        self.explainers = [shap.TreeExplainer(p.named_steps["model"]) for p in self.pipelines]
        names = self.pipelines[0].named_steps["columns"].get_feature_names_out()
        self.feature_names: list[str] = [str(n) for n in names]
        self.groups: list[str] = [source_feature(n, nominal) for n in self.feature_names]
        # SHAP only finalises each explainer's base value after the first shap_values() call,
        # so it is recorded there (see shap_values) rather than read here.
        self.expected_value: float | None = None

    def transformed(self, X: pd.DataFrame) -> pd.DataFrame:
        """Model-input matrix (from the first pipeline; preprocessing is identical in all)."""
        Z = self.pipelines[0][:-1].transform(X)
        return pd.DataFrame(Z, columns=self.feature_names, index=X.index)

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Average SHAP values per transformed column (log-odds units)."""
        vals: list[NDArray[Any]] = []
        for pipe, exp in zip(self.pipelines, self.explainers, strict=True):
            Z = pipe[:-1].transform(X)
            vals.append(np.asarray(exp.shap_values(Z), dtype=float))
        self.expected_value = float(
            np.mean([np.ravel(e.expected_value)[0] for e in self.explainers])
        )
        return pd.DataFrame(np.mean(vals, axis=0), columns=self.feature_names, index=X.index)

    def margins(self, X: pd.DataFrame) -> NDArray[Any]:
        """The ensemble's mean log-odds margin, which SHAP values plus base value add up to."""
        return np.asarray(
            np.mean(
                [raw_margin(p.named_steps["model"], p[:-1].transform(X)) for p in self.pipelines],
                axis=0,
            ),
            dtype=float,
        )

    def grouped(self, shap_df: pd.DataFrame) -> pd.DataFrame:
        """Sum SHAP values of columns that come from the same source feature."""
        return shap_df.T.groupby(self.groups, sort=False).sum().T

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Mean |SHAP| per source feature, descending."""
        g = self.grouped(self.shap_values(X)).abs().mean()
        return g.sort_values(ascending=False)

    def explain_row(self, X_row: pd.DataFrame, top: int = 5) -> list[dict[str, Any]]:
        """Top drivers for one customer: feature, its value, SHAP contribution and direction."""
        return self.explain_frame(X_row, top)[0]

    def explain_frame(self, X: pd.DataFrame, top: int = 5) -> list[list[dict[str, Any]]]:
        """Top drivers for every row of ``X`` (one SHAP pass for the whole frame)."""
        grouped = self.grouped(self.shap_values(X))
        engineered = self.pipelines[0].named_steps["engineer"].transform(X)
        out: list[list[dict[str, Any]]] = []
        for i in range(len(X)):
            g = grouped.iloc[i]
            row = X.iloc[i]
            drivers: list[dict[str, Any]] = []
            for feat in g.abs().sort_values(ascending=False).index[:top]:
                if feat in row.index:
                    value = row[feat]
                elif feat in engineered.columns:
                    value = engineered[feat].iloc[i]
                else:
                    value = ""
                drivers.append(
                    {
                        "feature": str(feat),
                        "value": _fmt(value),
                        "shap": float(g[feat]),
                        "direction": "raises risk" if g[feat] > 0 else "lowers risk",
                    }
                )
            out.append(drivers)
        return out


def _fmt(value: Any) -> str:
    if isinstance(value, float | np.floating):
        return f"{float(value):.2f}"
    return str(value)
