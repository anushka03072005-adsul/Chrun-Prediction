from __future__ import annotations

import pandas as pd
import pytest

from retainiq.actions.catalogue import Catalogue, customer_row, plan_name
from retainiq.config import load_model_config, resolve

IDS = ["7590-VHVEG", "3668-QPYBK", "9237-HQITU", "9305-CDSKC"]


def _models_ready() -> bool:
    cfg = load_model_config()
    return (
        resolve(cfg["artifacts"]["model_path"]).exists()
        and resolve(cfg["survival"]["artifacts"]["metadata_path"]).exists()
    )


pytestmark = pytest.mark.skipif(not _models_ready(), reason="Phase 1/2 models not trained")


@pytest.fixture(scope="module")
def engine():  # type: ignore[no-untyped-def]
    from retainiq.actions.recommend import default_engine

    return default_engine()


@pytest.mark.parametrize("cid", IDS)
def test_recommendations_ranked_and_consistent(engine, cid: str) -> None:  # type: ignore[no-untyped-def]
    from retainiq.actions.recommend import recommend_actions

    recs = recommend_actions(cid, k=3, engine=engine)
    assert 1 <= len(recs) <= 3
    nets = [r["expected_net_value"] for r in recs]
    assert nets == sorted(nets, reverse=True)
    for r in recs:
        assert {"action", "risk_after", "cost", "expected_net_value"} <= r.keys()
        assert 0.0 <= r["risk_after"] <= 1.0
        assert r["cost"] > 0
        assert r["expected_net_value"] == pytest.approx(
            (r["risk_before"] - r["risk_after"]) * r["clv"] - r["cost"]
        )
    # top-1 is the exhaustive optimum over all applicable plans
    scored = engine.score_plans(cid)
    assert recs[0]["expected_net_value"] == pytest.approx(scored["expected_net_value"].max())


@pytest.mark.parametrize("cid", IDS)
def test_recommended_plans_never_change_locked_features(engine, cid: str) -> None:  # type: ignore[no-untyped-def]
    cat: Catalogue = engine.catalogue
    row = customer_row(engine.features, cid)
    names = {r["action"] for r in engine.recommend(cid, k=10)}
    plans = [p for p in cat.plans_for(row) if plan_name(p) in names]
    assert plans
    for plan in plans:
        new = Catalogue.apply(plan, row)
        for col in cat.locked:
            assert new[col] == row[col], col
        changed = {c for c in row.index if new[c] != row[c]}
        assert changed <= cat.actionable_features


def test_unknown_customer(engine) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(KeyError):
        engine.recommend("0000-NOTREAL")


def test_snap_to_plan_maps_counterfactual_changes(engine) -> None:  # type: ignore[no-untyped-def]
    from retainiq.actions.counterfactual import snap_to_plan

    row = customer_row(engine.features, "7590-VHVEG")  # M2M, e-check, 29.85
    cf = row.copy()
    cf["Contract"] = "Two year"
    cf["MonthlyCharges"] = round(29.85 * 0.93, 2)  # 7% cut -> covered by discount_10
    cf["PaymentMethod"] = "Credit card (automatic)"
    assert plan_name(snap_to_plan(cf, row, engine.catalogue)) == (
        "contract_two_year + auto_payment + discount_10"
    )
    cf["MonthlyCharges"] = round(29.85 * 0.97, 2)  # small nudge -> nearest level is no discount
    assert "discount" not in plan_name(snap_to_plan(cf, row, engine.catalogue))
    cf["MonthlyCharges"] = round(29.85 * 0.5, 2)  # beyond max -> largest discount
    assert "discount_20" in plan_name(snap_to_plan(cf, row, engine.catalogue))
    assert snap_to_plan(row.copy(), row, engine.catalogue) == ()


@pytest.mark.slow
def test_dice_counterfactuals_respect_locked_features(engine) -> None:  # type: ignore[no-untyped-def]
    from retainiq.actions.counterfactual import CatalogueDice, compare_with_exhaustive
    from retainiq.data.load import load_clean
    from retainiq.data.split import apply_split, load_or_create_split

    cfg = load_model_config()
    df = load_clean(resolve(cfg["data"]["raw_path"]))
    train, test = apply_split(
        df, load_or_create_split(df, resolve(cfg["data"]["split_path"]), 0.2, 42)
    )
    risk = pd.Series(engine.risk(engine.features.loc[test.index]), index=test.index)
    ids = list(risk.sort_values(ascending=False).index[:3])
    res = compare_with_exhaustive(CatalogueDice(engine, train, 42), ids)
    assert res["locked_unchanged"].all()
    found = res[res["dice_n_cfs"] > 0]
    assert (found["dice_net"] <= found["exhaustive_net"] + 1e-9).all()


def test_source_feature_mapping() -> None:
    from retainiq.actions.explain import source_feature

    nominal = ["Contract", "PaymentMethod", "MultipleLines", "InternetService"]
    assert source_feature("cat__Contract_Two year", nominal) == "Contract"
    assert source_feature("num__contract_months", nominal) == "Contract"
    assert source_feature("num__is_auto_payment", nominal) == "PaymentMethod"
    assert source_feature("num__tenure", nominal) == "tenure"
    assert source_feature("num__n_addon_services", nominal) == "n_addon_services"
    assert source_feature("cat__InternetService_Fiber optic", nominal) == "InternetService"


def test_shap_explanation_is_additive(engine) -> None:  # type: ignore[no-untyped-def]
    """Grouped SHAP values sum to the ensemble's mean margin (grouping loses nothing)."""
    import numpy as np

    from retainiq.actions.explain import RiskExplainer

    ex = RiskExplainer(
        engine.risk_model,
        [
            "Contract",
            "PaymentMethod",
            "MultipleLines",
            "InternetService",
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "PaperlessBilling",
        ],
    )
    X = engine.features.iloc[:20]
    grouped = ex.grouped(ex.shap_values(X))
    margins = np.mean(
        [
            p.named_steps["model"].predict(p[:-1].transform(X), output_margin=True)
            for p in ex.pipelines
        ],
        axis=0,
    )
    assert ex.expected_value is not None
    np.testing.assert_allclose(grouped.sum(axis=1) + ex.expected_value, margins, atol=1e-4)
    assert "contract_months" not in grouped.columns and "Contract" in grouped.columns
