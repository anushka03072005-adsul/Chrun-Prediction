from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from retainiq.data.load import TARGET
from retainiq.survival.data import COVARIATES, SurvivalEncoder, survival_frame
from retainiq.survival.models import CoxModel
from retainiq.survival.outlook import (
    OutlookEngine,
    churn_probabilities,
    conditional_survival,
    customer_outlook,
    expected_value,
    extend_curves,
)

LAM = 0.1  # constant monthly hazard for hand-checkable curves


def _exp_curves(n: int, months: int) -> np.ndarray[Any, Any]:
    return np.tile(np.exp(-LAM * np.arange(months + 1)), (n, 1))


# ---------------------------------------------------------------- data / encoder
def test_covariates_exclude_duration_leaks() -> None:
    for leak in ("tenure", "TotalCharges", "charges_per_tenure_month", "customerID"):
        assert not any(leak.lower() in c.lower() for c in COVARIATES)


def test_encoder_full_rank_and_no_duration(clean_df: pd.DataFrame) -> None:
    Z = SurvivalEncoder().fit(clean_df).transform(clean_df)
    assert list(Z.columns) == COVARIATES
    assert np.linalg.matrix_rank(Z.to_numpy()) == Z.shape[1]  # no collinear dummies
    assert Z.index.equals(clean_df.index)


def test_zero_tenure_excluded_from_fitting(clean_df: pd.DataFrame) -> None:
    fit_df = survival_frame(clean_df)
    assert (fit_df["tenure"] > 0).all()
    assert len(clean_df) - len(fit_df) == 11


# ---------------------------------------------------------------- outlook maths
def test_extend_curves_reproduces_constant_hazard() -> None:
    full = _exp_curves(2, 96)
    ext = extend_curves(full[:, :73], max_month=72, extra_months=24, window=12)
    np.testing.assert_allclose(ext, full, rtol=1e-9)


def test_extend_curves_flat_tail_has_zero_hazard() -> None:
    flat = np.ones((1, 73))
    ext = extend_curves(flat, 72, 12, 12)
    np.testing.assert_allclose(ext, 1.0)


def test_conditional_churn_is_memoryless_for_constant_hazard() -> None:
    curves = _exp_curves(3, 100)
    cond = conditional_survival(curves, np.array([0, 10, 60]), horizon=12)
    probs = churn_probabilities(cond, [3, 6, 12])
    expected = 1 - np.exp(-LAM * np.array([3, 6, 12]))
    np.testing.assert_allclose(probs, np.tile(expected, (3, 1)), rtol=1e-9)


def test_expected_value_matches_hand_sum() -> None:
    curves = _exp_curves(1, 40)
    cond = conditional_survival(curves, np.array([5]), horizon=24)
    clv = expected_value(cond, np.array([100.0]), horizon=24, discount_rate=0.01)
    hand = sum(100.0 * np.exp(-LAM * m) / 1.01**m for m in range(1, 25))
    assert clv[0] == pytest.approx(hand)
    no_churn = expected_value(np.ones((1, 25)), np.array([100.0]), 24, 0.0)
    assert no_churn[0] == pytest.approx(2400.0)


def test_conditional_survival_rejects_short_curves() -> None:
    with pytest.raises(ValueError):
        conditional_survival(_exp_curves(1, 10), np.array([5]), horizon=12)


# ---------------------------------------------------------------- customer_outlook
@pytest.fixture(scope="module")
def cox_engine(clean_df: pd.DataFrame) -> OutlookEngine:
    fit_df = survival_frame(clean_df)
    model = CoxModel(penalizer=0.01).fit(
        fit_df, fit_df["tenure"].to_numpy(), fit_df[TARGET].to_numpy()
    )
    return OutlookEngine(
        model, max_month=72, window=12, horizons=[3, 6, 12], clv_horizon=24, discount_rate=0.01
    )


@pytest.mark.parametrize("cid", ["7590-VHVEG", "5575-GNVDE", "9237-HQITU"])
def test_customer_outlook_contract(
    cid: str, cox_engine: OutlookEngine, clean_df: pd.DataFrame
) -> None:
    out: dict[str, Any] = dict(customer_outlook(cid, engine=cox_engine, data=clean_df))
    assert {"p_churn_3m", "p_churn_6m", "p_churn_12m", "clv"} <= out.keys()
    assert 0.0 <= out["p_churn_3m"] <= out["p_churn_6m"] <= out["p_churn_12m"] <= 1.0
    charges = float(clean_df["MonthlyCharges"].loc[cid])
    assert 0.0 < out["clv"] <= 24 * charges
    assert out == dict(customer_outlook(cid, engine=cox_engine, data=clean_df))  # deterministic


def test_customer_outlook_unknown_id(cox_engine: OutlookEngine, clean_df: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        customer_outlook("0000-NOTREAL", engine=cox_engine, data=clean_df)


def test_month_to_month_riskier_than_two_year(
    cox_engine: OutlookEngine, clean_df: pd.DataFrame
) -> None:
    frame = cox_engine.outlook_frame(clean_df)
    by_contract = frame.groupby(clean_df["Contract"])["p_churn_12m"].mean()
    assert by_contract["Month-to-month"] > by_contract["One year"] > by_contract["Two year"]


def test_long_tenure_customers_get_nonzero_risk(
    cox_engine: OutlookEngine, clean_df: pd.DataFrame
) -> None:
    veterans = clean_df[clean_df["tenure"] == 72]
    frame = cox_engine.outlook_frame(veterans)
    assert (frame["p_churn_12m"] > 0).all()  # extrapolated tail, not a flat curve


def test_spread_labels_enforces_gap() -> None:
    from retainiq.survival.plots import spread_labels

    out = spread_labels([0.59, 0.57, 0.93, 0.12], min_gap=0.045)
    assert out[2] == 0.93 and out[3] == 0.12  # far-apart labels untouched
    assert out[0] - out[1] >= 0.045 - 1e-12


def test_customer_outlook_with_saved_model() -> None:
    """The default (saved Phase 2 model) path works end to end, if the model was trained."""
    from retainiq.config import load_model_config, resolve

    meta = resolve(load_model_config()["survival"]["artifacts"]["metadata_path"])
    if not meta.exists():
        pytest.skip("survival model not trained yet")
    out = customer_outlook("7590-VHVEG")
    assert 0.0 <= out["p_churn_3m"] <= out["p_churn_6m"] <= out["p_churn_12m"] <= 1.0
    assert out["clv"] > 0


@pytest.mark.slow
def test_train_survival_end_to_end_smoke(tmp_path: Path) -> None:
    import shutil

    import yaml

    from retainiq.config import CONFIG_DIR, resolve
    from retainiq.survival.train import train_survival

    cfg_dir = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, cfg_dir)
    cfg = yaml.safe_load((cfg_dir / "model.yaml").read_text(encoding="utf-8"))
    cfg["data"]["raw_path"] = str(resolve(cfg["data"]["raw_path"]))
    cfg["data"]["split_path"] = str(resolve(cfg["data"]["split_path"]))
    cfg["cv"]["n_splits"] = 2
    cfg["survival"]["rsf"]["n_estimators"] = 10
    cfg["survival"]["artifacts"] = {
        "cox_path": str(tmp_path / "m" / "cox.joblib"),
        "rsf_path": str(tmp_path / "m" / "rsf.joblib"),
        "metadata_path": str(tmp_path / "m" / "meta.json"),
    }
    cfg["artifacts"].update(
        reports_dir=str(tmp_path / "reports"),
        mlflow_db=str(tmp_path / "mlflow.db"),
        mlflow_artifacts=str(tmp_path / "mlruns"),
        mlflow_experiment="smoke2",
    )
    (cfg_dir / "model.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "m").mkdir()
    res = train_survival(config_dir=cfg_dir)
    assert set(res["test"]) == {"kaplan_meier", "cox_ph", "random_survival_forest"}
    for name in ("cox_ph", "random_survival_forest"):
        assert 0.5 < res["test"][name]["c_index_harrell"] <= 1.0
        assert (
            res["test"][name]["integrated_brier"] < res["test"]["kaplan_meier"]["integrated_brier"]
        )
    for f in (
        "phase2_metrics.md",
        "phase2_km_by_contract.png",
        "phase2_example_survival_curves.png",
    ):
        assert (tmp_path / "reports" / f).exists()
