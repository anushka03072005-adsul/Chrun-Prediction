from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from retainiq.data.load import split_xy
from retainiq.features.build import TelcoFeatureEngineer, build_preprocessor


def test_engineered_features(clean_df: pd.DataFrame) -> None:
    X, _ = split_xy(clean_df)
    out = TelcoFeatureEngineer().fit(X).transform(X)
    row = out.loc["7590-VHVEG"]  # DSL, only OnlineBackup, tenure 1, electronic check, M2M
    assert row["n_addon_services"] == 1
    assert row["charges_per_tenure_month"] == pytest.approx(29.85)
    assert row["contract_months"] == 0
    assert row["is_auto_payment"] == 0
    assert set(out["contract_months"].unique()) == {0, 12, 24}
    new = out[out["tenure"] == 0]
    assert (new["charges_per_tenure_month"] == 0).all()
    assert np.isfinite(out["charges_per_tenure_month"]).all()


def test_engineer_is_stateless(clean_df: pd.DataFrame) -> None:
    X, _ = split_xy(clean_df)
    a = TelcoFeatureEngineer().fit(X.iloc[:100]).transform(X.iloc[200:300])
    b = TelcoFeatureEngineer().fit(X).transform(X.iloc[200:300])
    pd.testing.assert_frame_equal(a, b)


def test_customer_id_never_a_feature(clean_df: pd.DataFrame, model_cfg: dict[str, Any]) -> None:
    X, _ = split_xy(clean_df)
    X_with_id = X.reset_index()  # simulate a careless caller passing customerID as a column
    pre = build_preprocessor(model_cfg["features"]).fit(X_with_id)
    names = list(pre.named_steps["columns"].get_feature_names_out())
    assert not any("customerid" in n.lower() for n in names)
    assert pre.transform(X_with_id).shape[1] == len(names)


def test_nominal_features_are_one_hot(clean_df: pd.DataFrame, model_cfg: dict[str, Any]) -> None:
    X, _ = split_xy(clean_df)
    pre = build_preprocessor(model_cfg["features"]).fit(X)
    names = list(pre.named_steps["columns"].get_feature_names_out())
    pay = [n for n in names if n.startswith("cat__PaymentMethod_")]
    assert len(pay) == 4  # one column per level, no ordinal codes
    Xt = pre.transform(X)
    cat_cols = [i for i, n in enumerate(names) if n.startswith("cat__")]
    assert set(np.unique(Xt[:, cat_cols])) <= {0.0, 1.0}
