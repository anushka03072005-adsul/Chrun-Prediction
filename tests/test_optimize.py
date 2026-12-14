from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retainiq.optimize.knapsack import solve_mckp
from retainiq.optimize.options import (
    best_option_per_customer,
    make_options,
    pareto_prune,
    plan_acceptance,
    summarise_selection,
)
from retainiq.optimize.policies import greedy_fill, ranking, run_policy


def _opts(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["customer_id", "cost", "value"])
    df["net"] = df["value"] - df["cost"]
    df["risk_before"] = 0.5
    df["clv"] = 100.0
    return df


# ------------------------------------------------------------------ knapsack
def test_mckp_hand_instance() -> None:
    """A: (5,10) or (10,14); B: (6,9); C: (4,3). Budget 15.
    Best: A(5,10) + B(6,9) + C(4,3) = cost 15, value 22 (vs A(10,14)+C = 17)."""
    opts = _opts([("A", 5, 10), ("A", 10, 14), ("B", 6, 9), ("C", 4, 3)])
    sel, info = solve_mckp(opts, budget=15)
    assert info["status"] == "OPTIMAL"
    assert info["objective"] == pytest.approx(22)
    assert sorted(zip(sel["customer_id"], sel["cost"], strict=True)) == [
        ("A", 5.0),
        ("B", 6.0),
        ("C", 4.0),
    ]
    assert sel["customer_id"].is_unique  # at most one option per customer
    assert sel["cost"].sum() <= 15


def test_mckp_beats_greedy_where_greedy_fails() -> None:
    """X: cost 10, value 10; Y: cost 1, value 2. Budget 10.
    Greedy by value/cost takes Y first and then X no longer fits (value 2); optimum is X (10)."""
    opts = _opts([("X", 10, 10), ("Y", 1, 2)])
    sel, info = solve_mckp(opts, budget=10)
    assert info["objective"] == pytest.approx(10)
    assert list(sel["customer_id"]) == ["X"]
    best = best_option_per_customer(opts)
    by_ratio = list((best["value"] / best["cost"]).sort_values(ascending=False).index)
    greedy = greedy_fill(best, by_ratio, 10)
    assert summarise_selection(greedy)["saved"] == pytest.approx(2)


def test_mckp_edge_budgets() -> None:
    opts = _opts([("A", 5, 10), ("A", 10, 14), ("B", 6, 9)])
    sel, info = solve_mckp(opts, budget=0)
    assert sel.empty and info["status"] == "EMPTY"
    sel, _ = solve_mckp(opts, budget=1e6)  # unlimited: best-value option per customer
    assert set(zip(sel["customer_id"], sel["value"], strict=True)) == {("A", 14), ("B", 9)}


# ------------------------------------------------------------------ heuristics
def test_greedy_respects_budget_and_order() -> None:
    opts = _opts([("A", 5, 10), ("B", 6, 9), ("C", 4, 3), ("D", 8, 9)])
    opts.loc[opts["customer_id"] == "D", "risk_before"] = 0.9
    opts.loc[opts["customer_id"] == "C", "risk_before"] = 0.8
    best = best_option_per_customer(opts)
    assert ranking(best, "highest_risk")[:2] == ["D", "C"]
    sel, _ = run_policy(opts, "highest_risk", budget=13)
    assert list(sel["customer_id"]) == ["D", "C"]  # 8 + 4 = 12; A (5) no longer fits
    assert sel["cost"].sum() <= 13
    r1, _ = run_policy(opts, "random", budget=13, seed=3)
    r2, _ = run_policy(opts, "random", budget=13, seed=3)
    assert list(r1["customer_id"]) == list(r2["customer_id"])  # seeded


# ------------------------------------------------------------------ options
def test_plan_acceptance_is_minimum() -> None:
    rates = {"contract": 0.2, "discount": 0.45}
    assert plan_acceptance(("contract", "discount"), rates) == 0.2
    assert plan_acceptance(("discount",), rates) == 0.45


def test_make_options_applies_assumptions() -> None:
    scored = pd.DataFrame(
        {
            "customer_id": ["A", "A", "B"],
            "action": ["discount_10", "contract_two_year + discount_10", "discount_10"],
            "groups": [("discount",), ("contract", "discount"), ("discount",)],
            "base_cost": [40.0, 100.0, 40.0],
            "risk_before": [0.8, 0.8, 0.3],
            "risk_reduction": [0.2, 0.7, 0.05],
            "clv": [1000.0, 1000.0, 1000.0],
        }
    )
    rates = {"discount": 0.5, "contract": 0.2}
    o = make_options(scored, rates, prune=False)
    # A/discount: 0.2*1000*0.5 = 100 > 40 kept; A/bundle: 0.7*1000*0.2 = 140 > 100 kept;
    # B: 0.05*1000*0.5 = 25 < 40 dropped (negative expected net value).
    assert set(o["action"] + o["customer_id"]) == {
        "discount_10A",
        "contract_two_year + discount_10A",
    }
    assert o.loc[o["action"] == "discount_10", "value"].iloc[0] == pytest.approx(100)
    doubled = make_options(
        scored, rates, acceptance_multiplier=2.0, cost_multiplier=0.5, prune=False
    )
    assert doubled.loc[doubled["customer_id"] == "B", "value"].iloc[0] == pytest.approx(50)
    assert doubled["acceptance"].max() <= 1.0


def test_pareto_prune_drops_dominated() -> None:
    opts = _opts([("A", 5, 10), ("A", 8, 9), ("A", 10, 14)])  # (8,9) costs more, saves less
    kept = pareto_prune(opts)
    assert sorted(kept["cost"]) == [5, 10]


def test_score_all_cached_resumes(tmp_path: Path) -> None:
    """Interrupted scoring resumes from the checkpoint; a new key invalidates it."""
    from retainiq.optimize import options as opt_mod

    calls: list[list[str]] = []

    def fake_score_all(engine: object, ids: list[str]) -> pd.DataFrame:
        calls.append(list(ids))
        return pd.DataFrame(
            {
                "customer_id": ids,
                "action": ["discount_10"] * len(ids),
                "groups": [("discount",)] * len(ids),
                "base_cost": 10.0,
                "risk_before": 0.5,
                "risk_reduction": 0.1,
                "clv": 100.0,
            }
        )

    orig = opt_mod.score_all
    opt_mod.score_all = fake_score_all  # type: ignore[assignment]
    try:
        path = tmp_path / "scored.csv"
        first = opt_mod.score_all_cached(None, ["a", "b", "c"], path, "k1", chunk=2)  # type: ignore[arg-type]
        assert calls == [["a", "b"], ["c"]]
        again = opt_mod.score_all_cached(None, ["a", "b", "c", "d"], path, "k1", chunk=2)  # type: ignore[arg-type]
        assert calls[-1] == ["d"]  # only the new customer is scored
        assert list(again["customer_id"]) == ["a", "b", "c", "d"]
        assert again["groups"].iloc[0] == ("discount",)
        assert len(first) == 3
        opt_mod.score_all_cached(None, ["a"], path, "k2", chunk=2)  # type: ignore[arg-type]
        assert calls[-1] == ["a"]  # key changed -> cache rebuilt
    finally:
        opt_mod.score_all = orig


def test_mckp_never_worse_than_hint() -> None:
    """A warm-start hint is kept when the solver is stopped before improving on it."""
    from retainiq.optimize.knapsack import solve_mckp

    rng = np.random.default_rng(42)
    n = 300
    opts = pd.DataFrame(
        {
            "customer_id": [f"c{i // 3}" for i in range(n)],
            "action": [f"a{i % 3}" for i in range(n)],
            "cost": rng.uniform(5, 50, n).round(2),
            "value": rng.uniform(1, 120, n).round(2),
        }
    )
    first = opts.groupby("customer_id").head(1)
    budget = float(first["cost"].sum()) * 0.6
    taken, spent = [], 0.0
    for _, r in first.iterrows():
        if spent + r["cost"] <= budget:
            taken.append((r["customer_id"], r["action"]))
            spent += r["cost"]
    keys = list(zip(opts["customer_id"], opts["action"], strict=True))
    hint_value = float(opts["value"][[k in set(taken) for k in keys]].sum())
    sel, info = solve_mckp(opts, budget, time_limit=0.01, hint=set(taken))
    assert float(sel["value"].sum()) >= hint_value - 1e-9
    assert float(sel["cost"].sum()) <= budget + 1e-9
    assert 0.0 <= info["gap"] <= 1.0


def test_mckp_greedy_feasible_and_near_optimal() -> None:
    """The warm-start greedy respects the budget, picks <= 1 option per customer, and on random
    instances is close to the CP-SAT optimum."""
    from retainiq.optimize.knapsack import mckp_greedy, solve_mckp

    rng = np.random.default_rng(7)
    for trial in range(5):
        n = 240
        opts = pd.DataFrame(
            {
                "customer_id": [f"c{i // 4}" for i in range(n)],
                "action": [f"a{i % 4}" for i in range(n)],
                "cost": rng.uniform(5, 60, n).round(2),
                "value": rng.uniform(1, 150, n).round(2),
            }
        )
        budget = float(opts.groupby("customer_id")["cost"].min().sum()) * (0.2 + 0.15 * trial)
        g = mckp_greedy(opts, budget)
        assert float(g["cost"].sum()) <= budget + 1e-9
        assert g["customer_id"].is_unique
        opt, info = solve_mckp(opts, budget, time_limit=30)
        assert info["status"] == "OPTIMAL"
        assert float(g["value"].sum()) >= 0.95 * float(opt["value"].sum())


def test_mckp_greedy_handles_dominated_and_empty() -> None:
    from retainiq.optimize.knapsack import mckp_greedy

    opts = pd.DataFrame(
        {
            "customer_id": ["a", "a", "a", "b"],
            "action": ["cheap", "dominated", "big", "x"],
            "cost": [10.0, 20.0, 30.0, 100.0],
            "value": [50.0, 40.0, 90.0, 500.0],
        }
    )
    sel = mckp_greedy(opts, 30.0)
    assert list(sel["action"]) == ["big"]  # upgrade cheap -> big (ratio 2.0) fits exactly
    assert mckp_greedy(opts, 5.0).empty
