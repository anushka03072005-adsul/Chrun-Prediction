from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier, XGBRFClassifier

from retainiq.config import CONFIG_DIR, load_model_config, resolve
from retainiq.data.load import split_xy
from retainiq.models import evaluate as evaluate_mod
from retainiq.models import tune as tune_mod
from retainiq.models.evaluate import (
    cross_validate_pipeline,
    expected_cost,
    make_cv,
    select_threshold,
)
from retainiq.models.registry import CANDIDATES, build_pipeline


def _assert_unfitted_pipeline(est: Any) -> None:
    assert isinstance(est, ImbPipeline)
    assert list(est.named_steps)[:2] == ["engineer", "columns"]
    assert list(est.named_steps)[-1] == "model"
    with pytest.raises(NotFittedError):
        check_is_fitted(est.named_steps["columns"])


@pytest.mark.parametrize("family,imbalance", [("rf", "smote"), ("lgbm", "weight")])
def test_cv_receives_whole_unfitted_pipeline(
    clean_df: pd.DataFrame,
    model_cfg: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    imbalance: str,
) -> None:
    """Preprocessing/resampling must be fitted inside CV: the pipeline itself goes to CV."""
    X, y = split_xy(clean_df)
    captured: dict[str, Any] = {}

    def fake_cross_validate(estimator: Any, X: Any, y: Any, **kw: Any) -> dict[str, Any]:
        captured["estimator"], captured["X"] = estimator, X
        return {f"test_{m}": np.zeros(5) for m in evaluate_mod.METRICS}

    monkeypatch.setattr(evaluate_mod, "cross_validate", fake_cross_validate)
    pipe = build_pipeline(model_cfg["features"], family, imbalance, seed=42, pos_weight=2.7)
    cross_validate_pipeline(pipe, X, y, make_cv(5, 42))

    assert captured["estimator"] is pipe
    _assert_unfitted_pipeline(captured["estimator"])
    # Raw (untransformed) data goes in: string columns are still present.
    assert captured["X"]["Contract"].dtype == object
    if imbalance == "smote":
        assert isinstance(pipe.named_steps["resample"], SMOTE)


def test_tuning_cv_receives_whole_unfitted_pipeline(
    clean_df: pd.DataFrame, model_cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    X, y = split_xy(clean_df)
    seen: list[Any] = []

    def fake_cvs(estimator: Any, X: Any, y: Any, **kw: Any) -> NDArray[Any]:
        seen.append(estimator)
        assert X["Contract"].dtype == object
        return np.array([0.5] * 5)

    monkeypatch.setattr(tune_mod, "cross_val_score", fake_cvs)
    cand = next(c for c in CANDIDATES if c.name == "xgb_smote")
    tune_mod.tune_candidate(cand, model_cfg["features"], X, y, make_cv(5, 42), 42, 2.7, n_trials=2)
    assert len(seen) == 2
    for est in seen:
        _assert_unfitted_pipeline(est)
        assert "resample" in est.named_steps


def test_xgb_is_gradient_boosting_not_rf_mode(model_cfg: dict[str, Any]) -> None:
    pipe = build_pipeline(model_cfg["features"], "xgb", "weight", seed=42, pos_weight=2.7)
    model = pipe.named_steps["model"]
    assert type(model) is XGBClassifier
    assert not isinstance(model, XGBRFClassifier)
    assert model.get_params()["scale_pos_weight"] == pytest.approx(2.7)


def test_smote_only_when_requested(model_cfg: dict[str, Any]) -> None:
    assert "resample" not in build_pipeline(model_cfg["features"], "rf", "weight", 42).named_steps
    assert "resample" in build_pipeline(model_cfg["features"], "rf", "smote", 42).named_steps


def test_select_threshold_hand_example() -> None:
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.3, 0.2, 0.25, 0.1])
    # FN costs 10, FP costs 1: best to flag everything >= 0.3 (catch both churners, 0 FP).
    thr, cost = select_threshold(y, p, cost_fn=10, cost_fp=1, grid=np.array([0.1, 0.3, 0.5, 0.95]))
    assert thr == 0.3
    assert cost == 0
    assert expected_cost(y, p, 0.95, 10, 1) == 20  # both churners missed
    assert expected_cost(y, p, 0.1, 10, 1) == 3  # three false positives


def test_saved_model_has_no_customer_id() -> None:
    """If a trained model exists, its feature list must not contain customerID."""
    cfg = load_model_config()
    meta_path = resolve(cfg["artifacts"]["metadata_path"])
    if not meta_path.exists():
        pytest.skip("no trained model yet")
    from retainiq.models.train import load_model, model_feature_names

    model, meta = load_model()
    for names in (meta["features"], meta["input_columns"], model_feature_names(model)):
        assert not any("customerid" in n.lower() for n in names)


@pytest.mark.slow
def test_train_end_to_end_smoke(tmp_path: Path) -> None:
    """Full training run with 2 tuning trials into a temporary artefact folder."""
    cfg_dir = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, cfg_dir)
    cfg = yaml.safe_load((cfg_dir / "model.yaml").read_text(encoding="utf-8"))
    cfg["data"]["raw_path"] = str(resolve(cfg["data"]["raw_path"]))
    cfg["data"]["split_path"] = str(resolve(cfg["data"]["split_path"]))
    if not Path(cfg["data"]["raw_path"]).exists():
        pytest.skip("dataset missing")
    cfg["calibration"]["methods"] = ["sigmoid"]
    cfg["artifacts"] = {
        "model_path": str(tmp_path / "m" / "model.joblib"),
        "metadata_path": str(tmp_path / "m" / "meta.json"),
        "reports_dir": str(tmp_path / "reports"),
        "mlflow_db": str(tmp_path / "mlflow.db"),
        "mlflow_artifacts": str(tmp_path / "mlruns"),
        "mlflow_experiment": "smoke",
    }
    (cfg_dir / "model.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    from retainiq.models.train import evaluate, train

    res = train(n_trials=2, config_dir=cfg_dir)
    assert (tmp_path / "reports" / "phase1_metrics.md").exists()
    assert (tmp_path / "reports" / "phase1_pr_curve.png").exists()
    assert (tmp_path / "reports" / "phase1_calibration_curve.png").exists()
    assert 0.0 < res.final["threshold"] < 1.0
    ev = evaluate(config_dir=cfg_dir)
    assert ev["at_threshold"]["pr_auc"] == pytest.approx(res.test["at_threshold"]["pr_auc"])
