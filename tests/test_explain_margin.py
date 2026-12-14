"""SHAP values add up to the raw margin for both supported tree libraries."""

from __future__ import annotations

import numpy as np
import pytest
import shap
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from retainiq.actions.explain import raw_margin


@pytest.mark.parametrize(
    "model",
    [
        XGBClassifier(n_estimators=20, max_depth=3, random_state=0),
        LGBMClassifier(n_estimators=20, num_leaves=7, random_state=0, verbose=-1),
    ],
    ids=["xgboost", "lightgbm"],
)
def test_shap_sums_to_raw_margin(model: object) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + rng.normal(scale=0.5, size=300) > 0).astype(int)
    model.fit(X, y)  # type: ignore[attr-defined]
    exp = shap.TreeExplainer(model)
    values = np.asarray(exp.shap_values(X[:20]), dtype=float)
    base = float(np.ravel(exp.expected_value)[-1])
    margin = raw_margin(model, X[:20])
    assert not np.isin(margin, [0.0, 1.0]).all()  # a margin, not class labels
    np.testing.assert_allclose(values.sum(axis=1) + base, margin, atol=1e-4)


def test_unsupported_model_is_rejected() -> None:
    with pytest.raises(TypeError, match="unsupported"):
        raw_margin(object(), np.zeros((1, 1)))
