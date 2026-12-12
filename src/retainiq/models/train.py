"""Phase 1 training: compare candidates, tune, calibrate, pick threshold, evaluate, save."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import ID_COLUMN, load_clean, split_xy
from retainiq.data.split import apply_split, load_or_create_split
from retainiq.models.evaluate import (
    METRICS,
    classification_metrics,
    cross_validate_pipeline,
    expected_cost,
    make_cv,
    select_threshold,
    summarise_folds,
)
from retainiq.models.plots import plot_calibration_curve, plot_pr_curve
from retainiq.models.registry import CANDIDATES, Candidate, build_pipeline
from retainiq.models.report import write_phase1_report
from retainiq.models.tune import tune_candidate

log = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Everything the report and the saved metadata need."""

    cv_rows: list[dict[str, Any]] = field(default_factory=list)
    tuning: list[dict[str, Any]] = field(default_factory=list)
    calibration: dict[str, Any] = field(default_factory=dict)
    threshold: dict[str, Any] = field(default_factory=dict)
    test: dict[str, Any] = field(default_factory=dict)
    final: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)


def model_feature_names(model: CalibratedClassifierCV | ImbPipeline) -> list[str]:
    """Names of the columns the estimator actually sees (after preprocessing)."""
    pipe = (
        model.calibrated_classifiers_[0].estimator
        if hasattr(model, "calibrated_classifiers_")
        else model
    )
    names = pipe.named_steps["columns"].get_feature_names_out()
    return [str(n) for n in names]


def setup_mlflow(art: dict[str, Any]) -> None:
    """Point MLflow at a project-local SQLite store and artefact folder."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri("sqlite:///" + resolve(art["mlflow_db"]).as_posix())
    name = art["mlflow_experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=resolve(art["mlflow_artifacts"]).as_uri())
    mlflow.set_experiment(name)


def _per_fold_metrics(
    y: pd.Series, proba: NDArray[Any], cv: StratifiedKFold, X: pd.DataFrame, threshold: float
) -> dict[str, NDArray[Any]]:
    """Per-fold metrics from out-of-fold probabilities (same folds as ``cv``)."""
    rows = [classification_metrics(y.iloc[val], proba[val], threshold) for _, val in cv.split(X, y)]
    return {m: np.array([r[m] for r in rows]) for m in METRICS}


def _log_metrics(prefix: str, summary: dict[str, dict[str, float]]) -> None:
    for m, s in summary.items():
        mlflow.log_metric(f"{prefix}{m}_mean", s["mean"])
        mlflow.log_metric(f"{prefix}{m}_std", s["std"])


def train(n_trials: int | None = None, config_dir: Path | None = None) -> TrainResult:
    """Run the full Phase 1 training procedure and write model + reports.

    ``n_trials`` overrides ``tuning.n_trials`` from ``configs/model.yaml`` (useful for tests).
    """
    cfg = load_model_config(config_dir)
    biz = load_business_config(config_dir)
    seed: int = int(cfg["seed"])
    n_jobs: int = int(cfg.get("n_jobs", 1))
    feature_cfg: dict[str, Any] = cfg["features"]
    n_trials = int(n_trials if n_trials is not None else cfg["tuning"]["n_trials"])
    art = cfg["artifacts"]
    reports_dir = resolve(art["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve(art["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_clean(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        df, resolve(cfg["data"]["split_path"]), float(cfg["data"]["test_size"]), seed
    )
    train_df, test_df = apply_split(df, split)
    X_train, y_train = split_xy(train_df)
    X_test, y_test = split_xy(test_df)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = make_cv(int(cfg["cv"]["n_splits"]), seed)

    result = TrainResult()
    result.data = {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "pos_weight": pos_weight,
    }

    setup_mlflow(art)

    with mlflow.start_run(run_name="phase1_train") as parent:
        mlflow.log_params(
            {
                "seed": seed,
                "n_trials": n_trials,
                "cv_folds": cv.n_splits,
                "pos_weight": round(pos_weight, 4),
            }
        )

        # 1. Baseline comparison of every candidate (default hyper-parameters).
        summaries: dict[str, dict[str, dict[str, float]]] = {}
        for cand in CANDIDATES:
            log.info("CV %s", cand.name)
            pipe = build_pipeline(feature_cfg, cand.family, cand.imbalance, seed, pos_weight)
            folds = cross_validate_pipeline(pipe, X_train, y_train, cv, n_jobs=n_jobs)
            summary = summarise_folds(folds)
            summaries[cand.name] = summary
            result.cv_rows.append({"model": cand.name, "stage": "default", **summary})
            with mlflow.start_run(run_name=f"cv_{cand.name}", nested=True):
                mlflow.log_params({"family": cand.family, "imbalance": cand.imbalance})
                _log_metrics("cv_", summary)

        # 2. Tune the best variant of each of the top-k families (dummy excluded).
        best_per_family: dict[str, Candidate] = {}
        for cand in sorted(
            (c for c in CANDIDATES if c.family != "dummy"),
            key=lambda c: summaries[c.name]["pr_auc"]["mean"],
            reverse=True,
        ):
            best_per_family.setdefault(cand.family, cand)
        to_tune = list(best_per_family.values())[: int(cfg["tuning"]["top_k_models"])]

        tuned: list[tuple[Candidate, dict[str, Any], dict[str, dict[str, float]]]] = []
        for cand in to_tune:
            log.info("Tuning %s (%d trials)", cand.name, n_trials)
            with mlflow.start_run(run_name=f"tune_{cand.name}", nested=True):

                def _log_trial(_s: optuna.Study, t: optuna.trial.FrozenTrial) -> None:
                    with mlflow.start_run(run_name=f"trial_{t.number}", nested=True):
                        mlflow.log_params(t.params)
                        mlflow.log_metric("cv_pr_auc_mean", float(t.value or 0.0))

                study = tune_candidate(
                    cand,
                    feature_cfg,
                    X_train,
                    y_train,
                    cv,
                    seed,
                    pos_weight,
                    n_trials,
                    on_trial=_log_trial,
                    n_jobs=n_jobs,
                )
                pipe = build_pipeline(
                    feature_cfg, cand.family, cand.imbalance, seed, pos_weight, study.best_params
                )
                folds = cross_validate_pipeline(pipe, X_train, y_train, cv, n_jobs=n_jobs)
                summary = summarise_folds(folds)
                mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
                _log_metrics("tuned_cv_", summary)
            tuned.append((cand, study.best_params, summary))
            result.cv_rows.append({"model": f"{cand.name} (tuned)", "stage": "tuned", **summary})
            result.tuning.append(
                {
                    "model": cand.name,
                    "n_trials": n_trials,
                    "best_cv_pr_auc": float(study.best_value),
                    "default_cv_pr_auc": summaries[cand.name]["pr_auc"]["mean"],
                    "best_params": study.best_params,
                }
            )

        best_cand, best_params, _ = max(tuned, key=lambda t: t[2]["pr_auc"]["mean"])
        base = build_pipeline(
            feature_cfg, best_cand.family, best_cand.imbalance, seed, pos_weight, best_params
        )

        # 3. Calibration: compare out-of-fold Brier score before vs after.
        oof_raw = cross_val_predict(
            clone(base), X_train, y_train, cv=cv, method="predict_proba", n_jobs=n_jobs
        )[:, 1]
        cal_results: dict[str, Any] = {
            "uncalibrated": {"oof_brier": classification_metrics(y_train, oof_raw, 0.5)["brier"]}
        }
        oof_by_method: dict[str, NDArray[Any]] = {}
        for method in cfg["calibration"]["methods"]:
            cal = CalibratedClassifierCV(
                clone(base), method=method, cv=make_cv(int(cfg["calibration"]["cv"]), seed)
            )
            oof = cross_val_predict(
                cal, X_train, y_train, cv=cv, method="predict_proba", n_jobs=n_jobs
            )[:, 1]
            oof_by_method[method] = oof
            cal_results[method] = {"oof_brier": classification_metrics(y_train, oof, 0.5)["brier"]}
        best_method = min(oof_by_method, key=lambda m: cal_results[m]["oof_brier"])
        oof_cal = oof_by_method[best_method]
        cal_results["chosen"] = best_method

        # 4. Cost-based threshold, chosen on out-of-fold training probabilities only.
        c_fn = float(biz["threshold"]["cost_missed_churner"])
        c_fp = float(biz["threshold"]["cost_unnecessary_offer"])
        threshold, oof_cost = select_threshold(y_train, oof_cal, c_fn, c_fp)
        oof_at_thr = classification_metrics(y_train, oof_cal, threshold)
        result.threshold = {
            "threshold": threshold,
            "cost_missed_churner": c_fn,
            "cost_unnecessary_offer": c_fp,
            "oof_cost": oof_cost,
            "oof_recall": oof_at_thr["recall"],
            "oof_precision": oof_at_thr["precision"],
        }

        # CV row for the final calibrated model (per-fold from its out-of-fold predictions).
        result.cv_rows.append(
            {
                "model": f"{best_cand.name} (tuned + {best_method} calibration)",
                "stage": "final",
                **summarise_folds(_per_fold_metrics(y_train, oof_cal, cv, X_train, 0.5)),
            }
        )

        # 5. Fit on the full training split and evaluate once on the held-out test set.
        raw_model = clone(base).fit(X_train, y_train)
        final = CalibratedClassifierCV(
            clone(base), method=best_method, cv=make_cv(int(cfg["calibration"]["cv"]), seed)
        )
        final.fit(X_train, y_train)
        p_cal = final.predict_proba(X_test)[:, 1]
        p_raw = raw_model.predict_proba(X_test)[:, 1]
        test_at_thr = classification_metrics(y_test, p_cal, threshold)
        test_at_05 = classification_metrics(y_test, p_cal, 0.5)
        cal_results["uncalibrated"]["test_brier"] = classification_metrics(y_test, p_raw, 0.5)[
            "brier"
        ]
        cal_results[best_method]["test_brier"] = test_at_thr["brier"]
        result.calibration = cal_results
        result.test = {
            "at_threshold": test_at_thr,
            "at_0.5": test_at_05,
            "threshold": threshold,
            "cost_at_threshold": expected_cost(y_test, p_cal, threshold, c_fn, c_fp),
            "cost_at_0.5": expected_cost(y_test, p_cal, 0.5, c_fn, c_fp),
            "cost_treat_nobody": expected_cost(y_test, p_cal, 1.01, c_fn, c_fp),
            "cost_treat_everyone": expected_cost(y_test, p_cal, -0.01, c_fn, c_fp),
        }

        features = model_feature_names(final)
        if any(ID_COLUMN.lower() in f.lower() for f in features):
            raise RuntimeError("customerID leaked into the model features")

        result.final = {
            "candidate": best_cand.name,
            "family": best_cand.family,
            "imbalance": best_cand.imbalance,
            "params": best_params,
            "calibration": best_method,
            "threshold": threshold,
            "n_features": len(features),
            "mlflow_run_id": parent.info.run_id,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

        # 6. Persist model, metadata, figures and report.
        joblib.dump(final, model_path)
        metadata = {
            **result.final,
            "features": features,
            "test_metrics": result.test,
            "input_columns": list(X_train.columns),
        }
        meta_path = resolve(art["metadata_path"])
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        pr_png = reports_dir / "phase1_pr_curve.png"
        cal_png = reports_dir / "phase1_calibration_curve.png"
        plot_pr_curve(y_test.to_numpy(), p_cal, p_raw, pr_png)
        plot_calibration_curve(y_test.to_numpy(), p_cal, p_raw, cal_png)
        metrics_json = reports_dir / "phase1_metrics.json"
        metrics_json.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")
        report_md = write_phase1_report(result, reports_dir / "phase1_metrics.md")

        mlflow.log_params(
            {"final_model": best_cand.name, "calibration": best_method, "threshold": threshold}
        )
        for k, v in test_at_thr.items():
            mlflow.log_metric(f"test_{k}", v)
        for path in (pr_png, cal_png, metrics_json, report_md, meta_path, model_path):
            mlflow.log_artifact(str(path))

    return result


def _jsonable(result: TrainResult) -> dict[str, Any]:
    return {
        "data": result.data,
        "cv": result.cv_rows,
        "tuning": result.tuning,
        "calibration": result.calibration,
        "threshold": result.threshold,
        "test": result.test,
        "final": result.final,
    }


def load_model(config_dir: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Load the saved final pipeline and its metadata."""
    art = load_model_config(config_dir)["artifacts"]
    model = joblib.load(resolve(art["model_path"]))
    meta = json.loads(resolve(art["metadata_path"]).read_text(encoding="utf-8"))
    return model, meta


def evaluate(config_dir: Path | None = None) -> dict[str, Any]:
    """Re-score the saved model on the shared held-out test set."""
    cfg = load_model_config(config_dir)
    model, meta = load_model(config_dir)
    df = load_clean(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        df, resolve(cfg["data"]["split_path"]), float(cfg["data"]["test_size"]), int(cfg["seed"])
    )
    _, test_df = apply_split(df, split)
    X_test, y_test = split_xy(test_df)
    proba = model.predict_proba(X_test)[:, 1]
    thr = float(meta["threshold"])
    return {
        "model": meta["candidate"],
        "calibration": meta["calibration"],
        "mlflow_run_id": meta["mlflow_run_id"],
        "n_test": len(X_test),
        "threshold": thr,
        "at_threshold": classification_metrics(y_test, proba, thr),
        "at_0.5": classification_metrics(y_test, proba, 0.5),
    }
