"""Candidate models and the single ``imblearn`` pipeline that wraps them.

Every candidate is ``engineer -> columns -> [optional SMOTE] -> estimator`` inside one
:class:`imblearn.pipeline.Pipeline`, so preprocessing and resampling are refitted on the
training part of each CV fold only (the legacy notebook resampled before CV).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from retainiq.features.build import preprocessing_steps


@dataclass(frozen=True)
class Candidate:
    """A model family plus its imbalance strategy."""

    name: str
    family: str  # dummy | logreg | rf | xgb | lgbm
    imbalance: str  # none | weight | smote


CANDIDATES: list[Candidate] = [
    Candidate("dummy_majority", "dummy", "none"),
    Candidate("logreg_balanced", "logreg", "weight"),
    Candidate("rf_weighted", "rf", "weight"),
    Candidate("rf_smote", "rf", "smote"),
    Candidate("xgb_weighted", "xgb", "weight"),
    Candidate("xgb_smote", "xgb", "smote"),
    Candidate("lgbm_weighted", "lgbm", "weight"),
    Candidate("lgbm_smote", "lgbm", "smote"),
]


def make_estimator(
    family: str,
    imbalance: str,
    seed: int,
    pos_weight: float,
    params: dict[str, Any] | None = None,
) -> BaseEstimator:
    """Build an unfitted estimator.

    ``pos_weight`` (negatives / positives in the training split) is a fixed class-ratio
    hyper-parameter used only by ``xgb`` with ``imbalance == "weight"``.
    """
    p = dict(params or {})
    weighted = imbalance == "weight"
    if family == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if family == "logreg":
        p.setdefault("C", 1.0)
        return LogisticRegression(
            class_weight="balanced" if weighted else None,
            max_iter=5000,
            random_state=seed,
            **p,
        )
    if family == "rf":
        p.setdefault("n_estimators", 300)
        p.setdefault("min_samples_leaf", 5)
        return RandomForestClassifier(
            class_weight="balanced" if weighted else None,
            random_state=seed,
            n_jobs=1,
            **p,
        )
    if family == "xgb":
        p.setdefault("n_estimators", 300)
        p.setdefault("learning_rate", 0.05)
        p.setdefault("max_depth", 4)
        return XGBClassifier(
            scale_pos_weight=pos_weight if weighted else 1.0,
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            **p,
        )
    if family == "lgbm":
        p.setdefault("n_estimators", 300)
        p.setdefault("learning_rate", 0.05)
        p.setdefault("num_leaves", 15)
        return LGBMClassifier(
            class_weight="balanced" if weighted else None,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
            **p,
        )
    raise ValueError(f"Unknown model family: {family}")


def build_pipeline(
    feature_cfg: dict[str, Any],
    family: str,
    imbalance: str,
    seed: int,
    pos_weight: float = 1.0,
    params: dict[str, Any] | None = None,
) -> ImbPipeline:
    """``engineer -> columns -> [SMOTE] -> model`` as one unfitted imblearn pipeline."""
    steps: list[tuple[str, Any]] = list(preprocessing_steps(feature_cfg))
    if imbalance == "smote":
        steps.append(("resample", SMOTE(random_state=seed)))
    steps.append(("model", make_estimator(family, imbalance, seed, pos_weight, params)))
    return ImbPipeline(steps)
