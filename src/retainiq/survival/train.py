"""Phase 2: fit and evaluate survival models, check PH assumption, write report and artefacts."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from lifelines.statistics import proportional_hazard_test
from numpy.typing import NDArray
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator

from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import TARGET, load_clean
from retainiq.data.split import apply_split, load_or_create_split
from retainiq.models.evaluate import make_cv
from retainiq.models.train import setup_mlflow
from retainiq.survival.data import durations_events, survival_frame, to_structured
from retainiq.survival.models import CoxModel, RSFModel, SurvivalModel
from retainiq.survival.outlook import build_engine
from retainiq.survival.plots import plot_example_curves, plot_km_by_contract
from retainiq.survival.report import write_phase2_report

log = logging.getLogger(__name__)


def make_models(cfg: dict[str, Any]) -> dict[str, SurvivalModel]:
    """Unfitted Cox and RSF models from config."""
    s = cfg["survival"]
    rsf = s["rsf"]
    return {
        "cox_ph": CoxModel(penalizer=float(s["cox_penalizer"])),
        "random_survival_forest": RSFModel(
            n_estimators=int(rsf["n_estimators"]),
            min_samples_leaf=int(rsf["min_samples_leaf"]),
            max_features=rsf["max_features"],
            seed=int(cfg["seed"]),
            n_jobs=int(cfg.get("n_jobs", 1)),
        ),
    }


def eval_times(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> NDArray[np.float64]:
    """Integer months inside the evaluation follow-up range ``[min, max)`` (needed for IBS)."""
    lo = max(1.0, float(eval_df["tenure"].min()))
    hi = min(float(eval_df["tenure"].max()), float(train_df["tenure"].max()))
    return np.arange(lo, hi, 1.0, dtype=np.float64)


def km_baseline_matrix(
    train_df: pd.DataFrame, n_rows: int, times: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Population Kaplan-Meier curve (fitted on ``train_df``) repeated for every row."""
    t, e = durations_events(train_df)
    km_t, km_s = kaplan_meier_estimator(e, t)
    idx = np.searchsorted(km_t, times, side="right") - 1
    curve = np.where(idx >= 0, km_s[np.clip(idx, 0, None)], 1.0)
    out: NDArray[np.float64] = np.tile(curve, (n_rows, 1)).astype(np.float64)
    return out


def survival_metrics(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    surv: NDArray[np.float64] | None,
    risk: NDArray[np.float64] | None,
    times: NDArray[np.float64],
) -> dict[str, float]:
    """Harrell's C, Uno's C (both need a risk score) and integrated Brier score."""
    y_tr, y_ev = to_structured(train_df), to_structured(eval_df)
    out: dict[str, float] = {}
    if risk is not None:
        out["c_index_harrell"] = float(
            concordance_index_censored(y_ev["event"], y_ev["time"], risk)[0]
        )
        out["c_index_uno"] = float(concordance_index_ipcw(y_tr, y_ev, risk, tau=times[-1])[0])
    if surv is not None:
        out["integrated_brier"] = float(integrated_brier_score(y_tr, y_ev, surv, times))
    return out


def fit_model(model: SurvivalModel, df: pd.DataFrame) -> SurvivalModel:
    """Fit ``model`` on ``df`` (rows with tenure > 0)."""
    t, e = durations_events(df)
    model.fit(df, t, e)
    return model


def cross_validate_survival(
    cfg: dict[str, Any], train_df: pd.DataFrame, seed: int
) -> dict[str, dict[str, dict[str, float]]]:
    """5-fold stratified (by event) CV on the training split, mean and std per metric."""
    cv = make_cv(int(cfg["cv"]["n_splits"]), seed)
    folds: dict[str, list[dict[str, float]]] = {}
    for fold, (tr_idx, va_idx) in enumerate(cv.split(train_df, train_df[TARGET])):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        times = eval_times(tr, va)
        km = km_baseline_matrix(tr, len(va), times)
        folds.setdefault("kaplan_meier", []).append(survival_metrics(tr, va, km, None, times))
        for name, model in make_models(cfg).items():
            log.info("Survival CV fold %d: %s", fold + 1, name)
            fit_model(model, tr)
            m = survival_metrics(
                tr, va, model.survival_matrix(va, times), model.risk_score(va), times
            )
            folds.setdefault(name, []).append(m)
    return {
        name: {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows])),
            }
            for k in rows[0]
        }
        for name, rows in folds.items()
    }


def ph_assumption_table(cox: CoxModel, train_df: pd.DataFrame) -> pd.DataFrame:
    """Hazard ratios plus Schoenfeld-residual PH test (rank time transform) per covariate."""
    t, e = durations_events(train_df)
    frame = cox.training_frame(train_df, t, e)
    test = proportional_hazard_test(cox.cph, frame, time_transform="rank")
    summ = cox.cph.summary
    table = pd.DataFrame(
        {
            "hazard_ratio": summ["exp(coef)"],
            "hr_lower_95": summ["exp(coef) lower 95%"],
            "hr_upper_95": summ["exp(coef) upper 95%"],
            "coef_p": summ["p"],
            "ph_test_stat": test.summary["test_statistic"],
            "ph_p": test.summary["p"],
        }
    )
    table["ph_violated"] = table["ph_p"] < 0.05
    return table


def pick_examples(test_df: pd.DataFrame, n: int) -> list[str]:
    """One test customer per contract type with mid-range tenure (deterministic)."""
    ids: list[str] = []
    mid = test_df[(test_df["tenure"] >= 6) & (test_df["tenure"] <= 36)].sort_index()
    for contract in ("Month-to-month", "One year", "Two year"):
        ids.append(str(mid[mid["Contract"] == contract].index[0]))
    return ids[:n]


def train_survival(config_dir: Path | None = None) -> dict[str, Any]:
    """Run Phase 2 end to end. Returns the results dict that is also saved as JSON."""
    cfg = load_model_config(config_dir)
    biz = load_business_config(config_dir)
    seed = int(cfg["seed"])
    s_cfg = cfg["survival"]
    art = cfg["artifacts"]
    reports_dir = resolve(art["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        df, resolve(cfg["data"]["split_path"]), float(cfg["data"]["test_size"]), seed
    )
    train_all, test_all = apply_split(df, split)
    train_df, test_df = survival_frame(train_all), survival_frame(test_all)

    setup_mlflow(art)
    with mlflow.start_run(run_name="phase2_survival") as run:
        # 1. Kaplan-Meier EDA (training split only).
        km_png = reports_dir / "phase2_km_by_contract.png"
        plot_km_by_contract(train_df, km_png)

        # 2. Cross-validation on the training split.
        cv_res = cross_validate_survival(cfg, train_df, seed)
        candidates = [k for k in cv_res if k != "kaplan_meier"]
        chosen = min(candidates, key=lambda k: cv_res[k]["integrated_brier"]["mean"])

        # 3. Fit on the full training split; evaluate once on the shared test set.
        models = {name: fit_model(m, train_df) for name, m in make_models(cfg).items()}
        times = eval_times(train_df, test_df)
        test_res: dict[str, dict[str, float]] = {
            "kaplan_meier": survival_metrics(
                train_df, test_df, km_baseline_matrix(train_df, len(test_df), times), None, times
            )
        }
        for name, model in models.items():
            test_res[name] = survival_metrics(
                train_df,
                test_df,
                model.survival_matrix(test_df, times),
                model.risk_score(test_df),
                times,
            )

        # 4. Proportional-hazards check for the Cox model.
        cox = models["cox_ph"]
        assert isinstance(cox, CoxModel)
        ph = ph_assumption_table(cox, train_df)

        # 5. Outlook for example customers with the chosen model.
        engine = build_engine(models[chosen], config_dir)
        example_ids = pick_examples(test_df, int(s_cfg["example_customers"]))
        examples = test_all.loc[example_ids]
        ex_outlook = engine.outlook_frame(examples)
        curves_png = reports_dir / "phase2_example_survival_curves.png"
        plot_example_curves(examples, engine.curves(examples), ex_outlook, engine, curves_png)
        test_outlook = engine.outlook_frame(test_all)

        # 6. Save artefacts.
        paths = {
            name: resolve(s_cfg["artifacts"][f"{key}_path"])
            for name, key in (("cox_ph", "cox"), ("random_survival_forest", "rsf"))
        }
        for name, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(models[name], path)
        result: dict[str, Any] = {
            "data": {
                "n_train_fit": len(train_df),
                "n_test_eval": len(test_df),
                "n_zero_tenure_excluded": int(len(train_all) - len(train_df))
                + int(len(test_all) - len(test_df)),
                "train_event_rate": float(train_df[TARGET].mean()),
                "eval_times": [float(times[0]), float(times[-1])],
            },
            "cv": cv_res,
            "test": test_res,
            "chosen_model": chosen,
            "chosen_model_path": str(
                Path(
                    s_cfg["artifacts"]["cox_path" if chosen == "cox_ph" else "rsf_path"]
                ).as_posix()
            ),
            "ph_table": ph.reset_index(names="covariate").to_dict(orient="records"),
            "examples": [
                {
                    "customer_id": cid,
                    "contract": str(examples["Contract"].loc[cid]),
                    "tenure": int(examples["tenure"].loc[cid]),
                    "monthly_charges": float(examples["MonthlyCharges"].loc[cid]),
                    **{str(k): float(v) for k, v in ex_outlook.loc[cid].to_dict().items()},
                }
                for cid in example_ids
            ],
            "test_outlook_summary": {
                col: {
                    "mean": float(test_outlook[col].mean()),
                    "median": float(test_outlook[col].median()),
                }
                for col in test_outlook.columns
            },
            "clv_assumptions": biz["clv"],
            "extrapolation": {
                "max_observed_month": int(s_cfg["max_observed_month"]),
                "window": int(s_cfg["extrapolation_window"]),
            },
            "mlflow_run_id": run.info.run_id,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        meta_path = resolve(s_cfg["artifacts"]["metadata_path"])
        meta_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        metrics_json = reports_dir / "phase2_metrics.json"
        metrics_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        report_md = write_phase2_report(result, reports_dir / "phase2_metrics.md")

        mlflow.log_params(
            {
                "chosen_model": chosen,
                **{f"rsf_{k}": v for k, v in s_cfg["rsf"].items()},
                "cox_penalizer": s_cfg["cox_penalizer"],
            }
        )
        for name, metrics in test_res.items():
            for k, v in metrics.items():
                mlflow.log_metric(f"test_{name}_{k}", v)
        for name, cv_metrics in cv_res.items():
            for k, stats in cv_metrics.items():
                mlflow.log_metric(f"cv_{name}_{k}_mean", stats["mean"])
        for p in (km_png, curves_png, metrics_json, report_md, meta_path):
            mlflow.log_artifact(str(p))
    return result
