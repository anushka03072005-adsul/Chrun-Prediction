"""Targeting policies compared in the back-test.

Heuristic policies give each customer their single best plan (highest expected net value) and
walk down a ranking, adding customers whose plan still fits in the remaining budget. The
optimiser chooses customers *and* plans jointly (multiple-choice knapsack).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from retainiq.optimize.knapsack import mckp_greedy, solve_mckp
from retainiq.optimize.options import best_option_per_customer

POLICIES = ["random", "highest_risk", "highest_value_at_risk", "optimiser"]


def greedy_fill(best: pd.DataFrame, order: list[str], budget: float) -> pd.DataFrame:
    """Walk ``order`` and take each customer's best option if it fits the remaining budget."""
    remaining = budget
    taken: list[str] = []
    costs = {str(k): float(v) for k, v in best["cost"].items()}
    for cid in order:
        c = costs[cid]
        if c <= remaining + 1e-9:
            taken.append(cid)
            remaining -= c
    return best.loc[taken].reset_index()


def ranking(best: pd.DataFrame, policy: str, seed: int = 0) -> list[str]:
    """Customer order for a heuristic policy."""
    if policy == "random":
        rng = np.random.default_rng(seed)
        return [str(c) for c in rng.permutation(best.index.to_numpy())]
    if policy == "highest_risk":
        key = best["risk_before"]
    elif policy == "highest_value_at_risk":
        key = best["risk_before"] * best["clv"]
    else:
        raise ValueError(policy)
    return [str(c) for c in key.sort_values(ascending=False, kind="mergesort").index]


def run_policy(
    options: pd.DataFrame,
    policy: str,
    budget: float,
    seed: int = 0,
    solver_cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Selected options for one policy at one budget, plus solver info (optimiser only)."""
    if policy == "optimiser":
        cfg = solver_cfg or {}
        return solve_mckp(
            options,
            budget,
            time_limit=float(cfg.get("time_limit_seconds", 60)),
            workers=int(cfg.get("workers", 1)),
            seed=seed,
            hint=heuristic_hint(options, budget),
        )
    best = best_option_per_customer(options)
    return greedy_fill(best, ranking(best, policy, seed), budget), {}


def heuristic_hint(options: pd.DataFrame, budget: float) -> set[tuple[str, str]]:
    """Warm start for the optimiser: the best of the MCKP greedy and the ranking heuristics."""
    best = best_option_per_customer(options)
    sels = [mckp_greedy(options, budget)] + [
        greedy_fill(best, ranking(best, p), budget)
        for p in ("highest_risk", "highest_value_at_risk")
    ]
    top = max(sels, key=lambda s: float(s["value"].sum()) if len(s) else 0.0)
    return set(zip(top["customer_id"].astype(str), top["action"].astype(str), strict=True))
