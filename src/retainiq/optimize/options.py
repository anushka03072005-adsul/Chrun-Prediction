"""Offer options per customer: cost and expected value saved under the campaign assumptions.

For customer ``i`` and plan ``a`` (a combination of catalogue actions):

    value(i, a) = (risk_before(i) - risk_after(i, a)) * CLV(i) * acceptance(a)
    cost(i, a)  = catalogue cost of ``a`` (the full cost is budgeted)

``acceptance(a)`` is the lowest acceptance rate among the plan's action groups.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retainiq.actions.recommend import RecommendEngine


def score_all(engine: RecommendEngine, customer_ids: list[str]) -> pd.DataFrame:
    """Every applicable plan for every customer, before campaign assumptions.

    Columns: customer_id, action, groups, base_cost, risk_before, risk_reduction, clv.
    """
    frames: list[pd.DataFrame] = []
    for cid in customer_ids:
        s = engine.score_plans(cid)
        if s.empty:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "customer_id": cid,
                    "action": s["action"],
                    "groups": [tuple(a.group for a in p) for p in s["plan"]],
                    "base_cost": s["cost"].astype(float),
                    "risk_before": s["risk_before"].astype(float),
                    "risk_reduction": s["risk_reduction"].astype(float),
                    "clv": s["clv"].astype(float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def score_all_cached(
    engine: RecommendEngine,
    customer_ids: list[str],
    cache_path: Path,
    key: str,
    chunk: int = 50,
) -> pd.DataFrame:
    """:func:`score_all` with a resumable on-disk checkpoint.

    Scores are appended to ``cache_path`` (CSV) every ``chunk`` customers, alongside a sidecar
    ``.key`` file. If the key (built from the model versions and catalogue) matches, already
    scored customers are skipped, so an interrupted run resumes instead of starting over.
    """
    key_path = cache_path.with_suffix(".key")
    done: set[str] = set()
    if cache_path.exists() and key_path.exists() and key_path.read_text(encoding="utf-8") == key:
        done = set(pd.read_csv(cache_path, usecols=["customer_id"])["customer_id"].astype(str))
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.unlink(missing_ok=True)
        key_path.write_text(key, encoding="utf-8")
    todo = [c for c in customer_ids if c not in done]
    for start in range(0, len(todo), chunk):
        part = score_all(engine, todo[start : start + chunk])
        part = part.assign(groups=part["groups"].map("|".join))
        part.to_csv(cache_path, mode="a", header=not cache_path.exists(), index=False)
    full = pd.read_csv(cache_path, dtype={"customer_id": str})
    full = full[full["customer_id"].isin(set(customer_ids))].reset_index(drop=True)
    full["groups"] = full["groups"].map(lambda g: tuple(str(g).split("|")))
    return full


def plan_acceptance(groups: tuple[str, ...], rates: dict[str, float]) -> float:
    """Acceptance of a bundle = acceptance of its least-accepted action group."""
    return float(min(rates[g] for g in groups))


def pareto_prune(options: pd.DataFrame) -> pd.DataFrame:
    """Per customer, drop options that cost more but save no more than a cheaper option."""
    keep: list[int] = []
    for _, g in options.sort_values(
        ["customer_id", "cost", "value"], ascending=[True, True, False]
    ).groupby("customer_id"):
        best = -np.inf
        for idx, v in zip(g.index, g["value"], strict=True):
            if v > best + 1e-12:
                keep.append(int(idx))
                best = v
    return options.loc[sorted(keep)]


def make_options(
    scored: pd.DataFrame,
    acceptance: dict[str, float],
    acceptance_multiplier: float = 1.0,
    cost_multiplier: float = 1.0,
    prune: bool = True,
) -> pd.DataFrame:
    """Apply campaign assumptions; keep plans with positive expected net value (value > cost).

    Adds columns ``acceptance``, ``cost``, ``value``, ``net``.
    """
    rates = {g: min(1.0, r * acceptance_multiplier) for g, r in acceptance.items()}
    out = scored.copy()
    out["acceptance"] = [plan_acceptance(g, rates) for g in out["groups"]]
    out["cost"] = out["base_cost"] * cost_multiplier
    out["value"] = out["risk_reduction"].clip(lower=0) * out["clv"] * out["acceptance"]
    out["net"] = out["value"] - out["cost"]
    out = out[out["net"] > 0]
    return pareto_prune(out) if prune else out


def best_option_per_customer(options: pd.DataFrame) -> pd.DataFrame:
    """Each customer's single best option by expected net value (ties: lower cost)."""
    ordered = options.sort_values(["customer_id", "net", "cost"], ascending=[True, False, True])
    out: pd.DataFrame = ordered.groupby("customer_id", sort=False).head(1)
    return out.set_index("customer_id")


def summarise_selection(selected: pd.DataFrame) -> dict[str, Any]:
    """Campaign metrics for a set of chosen options."""
    spent = float(selected["cost"].sum()) if len(selected) else 0.0
    saved = float(selected["value"].sum()) if len(selected) else 0.0
    return {
        "n_targeted": int(len(selected)),
        "spent": spent,
        "saved": saved,
        "net": saved - spent,
        "saved_per_unit": saved / spent if spent > 0 else 0.0,
    }
