from __future__ import annotations

import copy
from typing import Any

import pandas as pd
import pytest

from retainiq.actions.catalogue import Catalogue, customer_row, load_catalogue, plan_name
from retainiq.config import load_business_config
from retainiq.data.load import split_xy


@pytest.fixture(scope="module")
def biz() -> dict[str, Any]:
    return load_business_config()


@pytest.fixture(scope="module")
def catalogue(biz: dict[str, Any], clean_df: pd.DataFrame) -> Catalogue:
    X, _ = split_xy(clean_df)
    return load_catalogue(biz, list(X.columns))


def test_locked_features_from_plan(catalogue: Catalogue) -> None:
    assert {"gender", "SeniorCitizen", "Partner", "Dependents", "tenure"} <= catalogue.locked
    assert not catalogue.actionable_features & catalogue.locked


def test_catalogue_rejects_action_on_locked_feature(biz: dict[str, Any]) -> None:
    bad = copy.deepcopy(biz)
    bad["actions"]["catalogue"].append(
        {
            "name": "make_younger",
            "group": "x",
            "description": "x",
            "set": {"SeniorCitizen": 0},
            "cost": {"type": "one_off", "amount": 1},
        }
    )
    with pytest.raises(ValueError, match="locked"):
        load_catalogue(bad)


def test_catalogue_rejects_unknown_column(biz: dict[str, Any]) -> None:
    bad = copy.deepcopy(biz)
    bad["actions"]["catalogue"][0]["set"] = {"Contrakt": "One year"}
    with pytest.raises(ValueError, match="unknown"):
        load_catalogue(bad, ["Contract", "MonthlyCharges"])


def test_locked_and_non_actionable_features_never_change(
    catalogue: Catalogue, clean_df: pd.DataFrame
) -> None:
    """Across every applicable plan for a sample of customers, only catalogue features move."""
    X, _ = split_xy(clean_df)
    frozen = [c for c in X.columns if c not in catalogue.actionable_features]
    assert set(catalogue.locked) <= set(frozen)
    for _, row in X.sample(300, random_state=0).iterrows():
        plans = catalogue.plans_for(row)
        modified = catalogue.apply_all(plans, row)
        for col in frozen:
            assert (modified[col] == row[col]).all(), col


def test_plan_enumeration_one_action_per_group(
    catalogue: Catalogue, clean_df: pd.DataFrame
) -> None:
    row = customer_row(clean_df, "7590-VHVEG")  # M2M, electronic check, DSL, no TS / OS
    plans = catalogue.plans_for(row)
    # contract {none,1y,2y} x discount {none,10,20} x payment {none,auto} x TS x OS, minus empty
    assert len(plans) == 3 * 3 * 2 * 2 * 2 - 1
    for p in plans:
        groups = [a.group for a in p]
        assert len(groups) == len(set(groups))


def test_applicability_rules(catalogue: Catalogue, clean_df: pd.DataFrame) -> None:
    no_internet = clean_df[clean_df["InternetService"] == "No"].iloc[0]
    names = {a.name for p in catalogue.plans_for(no_internet) for a in p}
    assert "add_tech_support" not in names and "add_online_security" not in names
    two_year = clean_df[clean_df["Contract"] == "Two year"].iloc[0]
    names = {a.name for p in catalogue.plans_for(two_year) for a in p}
    assert not {"contract_one_year", "contract_two_year"} & names  # never downgrade
    auto = clean_df[clean_df["PaymentMethod"] == "Bank transfer (automatic)"].iloc[0]
    assert "auto_payment" not in {a.name for p in catalogue.plans_for(auto) for a in p}


def test_costs_and_changes_by_hand(catalogue: Catalogue, clean_df: pd.DataFrame) -> None:
    row = customer_row(clean_df, "7590-VHVEG")  # MonthlyCharges 29.85
    plan = (
        catalogue.by_name("contract_one_year"),
        catalogue.by_name("discount_20"),
        catalogue.by_name("add_tech_support"),
        catalogue.by_name("auto_payment"),
    )
    expected = 0.10 * 29.85 * 12 + 0.20 * 29.85 * 12 + 5 * 6 + 10
    assert Catalogue.plan_cost(plan, row) == pytest.approx(expected)
    new = Catalogue.apply(plan, row)
    assert new["Contract"] == "One year"
    assert new["MonthlyCharges"] == pytest.approx(29.85 * 0.8)
    assert new["TechSupport"] == "Yes"
    assert new["PaymentMethod"] == "Credit card (automatic)"
    assert row["Contract"] == "Month-to-month"  # original untouched
    assert plan_name(plan) == "contract_one_year + discount_20 + add_tech_support + auto_payment"
