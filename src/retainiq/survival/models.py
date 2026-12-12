"""Cox PH (lifelines) and Random Survival Forest (scikit-survival) behind one interface.

Both expose ``survival_matrix(X, times)`` -> array ``(n_customers, len(times))`` of S(t) and
``risk_score(X)`` (higher = churns sooner), on raw (clean) Telco feature frames.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from numpy.typing import NDArray
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

from retainiq.survival.data import SurvivalEncoder


class SurvivalModel(Protocol):
    """Common interface for the survival models."""

    name: str

    def fit(self, X: pd.DataFrame, duration: NDArray[Any], event: NDArray[Any]) -> Any:
        """Fit on raw features with durations (months) and event flags."""
        ...

    def survival_matrix(self, X: pd.DataFrame, times: NDArray[Any]) -> NDArray[np.float64]:
        """S(t) for every row of ``X`` at each of ``times``."""
        ...

    def risk_score(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Higher means higher hazard (earlier churn)."""
        ...


class CoxModel:
    """Penalised Cox proportional-hazards model on :class:`SurvivalEncoder` covariates."""

    name = "cox_ph"

    def __init__(self, penalizer: float = 0.01) -> None:
        self.penalizer = penalizer
        self.encoder = SurvivalEncoder()
        self.cph = CoxPHFitter(penalizer=penalizer)

    def training_frame(
        self, X: pd.DataFrame, duration: NDArray[Any], event: NDArray[Any]
    ) -> pd.DataFrame:
        """Encoded covariates plus ``duration`` / ``event`` columns (lifelines layout)."""
        Z = self.encoder.transform(X)
        return Z.assign(duration=np.asarray(duration, float), event=np.asarray(event, int))

    def fit(self, X: pd.DataFrame, duration: NDArray[Any], event: NDArray[Any]) -> CoxModel:
        """Fit the encoder and the Cox model."""
        self.encoder.fit(X)
        self.cph.fit(
            self.training_frame(X, duration, event), duration_col="duration", event_col="event"
        )
        return self

    def survival_matrix(self, X: pd.DataFrame, times: NDArray[Any]) -> NDArray[np.float64]:
        """S(t) at ``times`` (flat beyond the last observed event time)."""
        sf = self.cph.predict_survival_function(self.encoder.transform(X), times=times)
        out: NDArray[np.float64] = sf.T.to_numpy(dtype=float)
        return out

    def risk_score(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Partial hazard exp(x'beta)."""
        out: NDArray[np.float64] = np.asarray(
            self.cph.predict_partial_hazard(self.encoder.transform(X)), dtype=float
        )
        return out


class RSFModel:
    """Random Survival Forest on :class:`SurvivalEncoder` covariates."""

    name = "random_survival_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        min_samples_leaf: int = 15,
        max_features: str | float = "sqrt",
        seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.encoder = SurvivalEncoder()
        self.rsf = RandomSurvivalForest(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=seed,
            n_jobs=n_jobs,
        )

    def fit(self, X: pd.DataFrame, duration: NDArray[Any], event: NDArray[Any]) -> RSFModel:
        """Fit the encoder and the forest."""
        self.encoder.fit(X)
        y = Surv.from_arrays(event=np.asarray(event, bool), time=np.asarray(duration, float))
        self.rsf.fit(self.encoder.transform(X), y)
        return self

    def survival_matrix(self, X: pd.DataFrame, times: NDArray[Any]) -> NDArray[np.float64]:
        """S(t) at ``times`` from the forest's step functions (1 before the first event)."""
        surv = self.rsf.predict_survival_function(self.encoder.transform(X), return_array=True)
        grid = self.rsf.unique_times_
        idx = np.searchsorted(grid, np.asarray(times, float), side="right") - 1
        padded = np.hstack([np.ones((surv.shape[0], 1)), surv])
        out: NDArray[np.float64] = padded[:, idx + 1].astype(float)
        return out

    def risk_score(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Forest risk score (expected number of events)."""
        out: NDArray[np.float64] = np.asarray(
            self.rsf.predict(self.encoder.transform(X)), dtype=float
        )
        return out
