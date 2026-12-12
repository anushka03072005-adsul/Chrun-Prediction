"""Optuna hyper-parameter search, optimising mean CV PR-AUC of the full pipeline."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from retainiq.models.registry import Candidate, build_pipeline


def suggest_params(trial: optuna.Trial, family: str) -> dict[str, Any]:
    """Search space per model family."""
    if family == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 100.0, log=True)}
    if family == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        }
    if family == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    if family == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    raise ValueError(f"No search space for family {family!r}")


def tune_candidate(
    candidate: Candidate,
    feature_cfg: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    seed: int,
    pos_weight: float,
    n_trials: int,
    on_trial: Callable[[optuna.Study, optuna.trial.FrozenTrial], None] | None = None,
    n_jobs: int = 1,
) -> optuna.Study:
    """Run a seeded TPE study maximising mean CV PR-AUC for ``candidate``."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, candidate.family)
        pipe = build_pipeline(
            feature_cfg, candidate.family, candidate.imbalance, seed, pos_weight, params
        )
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=n_jobs)
        trial.set_user_attr("pr_auc_std", float(np.std(scores)))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=f"tune_{candidate.name}",
    )
    study.optimize(objective, n_trials=n_trials, callbacks=[on_trial] if on_trial else None)
    return study
