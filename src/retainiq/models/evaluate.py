"""Metrics, leak-free cross-validation and cost-based threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

METRICS: list[str] = ["pr_auc", "roc_auc", "f1", "recall", "precision", "brier"]

SCORING: dict[str, Any] = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "brier": "neg_brier_score",
}


def make_cv(n_splits: int, seed: int) -> StratifiedKFold:
    """Stratified, shuffled, seeded K-fold."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cross_validate_pipeline(
    pipeline: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    n_jobs: int = -1,
) -> dict[str, NDArray[Any]]:
    """Cross-validate the *whole, unfitted* pipeline.

    Passing the full pipeline (not pre-transformed data) to ``cross_validate`` is what keeps
    preprocessing and resampling inside each training fold. Threshold metrics (F1, recall,
    precision) use the estimator's default 0.5 threshold. Returns per-fold arrays keyed by
    :data:`METRICS` (Brier is reported as a positive loss).
    """
    res = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
    out = {m: np.asarray(res[f"test_{m}"], dtype=float) for m in METRICS}
    out["brier"] = -out["brier"]
    return out


def summarise_folds(fold_scores: dict[str, NDArray[Any]]) -> dict[str, dict[str, float]]:
    """Mean and std of each metric across folds."""
    return {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in fold_scores.items()}


def classification_metrics(
    y_true: NDArray[Any] | pd.Series, proba: NDArray[Any], threshold: float
) -> dict[str, float]:
    """All report metrics for probabilities ``proba`` at a decision ``threshold``."""
    y = np.asarray(y_true).astype(int)
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, proba)),
    }


def expected_cost(
    y_true: NDArray[Any] | pd.Series,
    proba: NDArray[Any],
    threshold: float,
    cost_fn: float,
    cost_fp: float,
) -> float:
    """Total cost of acting on ``proba >= threshold``: FN * cost_fn + FP * cost_fp."""
    y = np.asarray(y_true).astype(int)
    pred = proba >= threshold
    fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    return fn * cost_fn + fp * cost_fp


def select_threshold(
    y_true: NDArray[Any] | pd.Series,
    proba: NDArray[Any],
    cost_fn: float,
    cost_fp: float,
    grid: NDArray[Any] | None = None,
) -> tuple[float, float]:
    """Threshold on ``grid`` minimising :func:`expected_cost`. Returns ``(threshold, cost)``.

    Must be called on out-of-fold (training) probabilities, never on the test set.
    """
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else grid
    costs = np.array([expected_cost(y_true, proba, t, cost_fn, cost_fp) for t in grid])
    best = int(np.argmin(costs))
    return float(grid[best]), float(costs[best])
