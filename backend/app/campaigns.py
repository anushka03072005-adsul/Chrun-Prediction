"""Campaign planning on stored scores, reusing the Phase 4 optimiser and policies.

Stored recommendations are the plans with positive expected net value *before* acceptance.
Since acceptance rates are at most 1, every option with positive net value *after* acceptance is
among them, so planning from the stored rows gives the same options as Phase 4.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.schemas import PolicyResult, SelectedOffer
from retainiq.optimize.options import make_options, summarise_selection
from retainiq.optimize.policies import POLICIES, run_policy


def _result(policy: str, m: dict[str, Any]) -> PolicyResult:
    return PolicyResult(
        policy=policy,  # type: ignore[arg-type]
        n_selected=int(m["n_targeted"]),
        spent=float(m["spent"]),
        expected_saved=float(m["saved"]),
        net=float(m["net"]),
        saved_per_unit=float(m["saved_per_unit"]),
    )


def plan_campaign(
    scored: Any,
    budget: float,
    policy: str,
    campaign_cfg: dict[str, Any],
    time_limit: float,
) -> tuple[PolicyResult, list[SelectedOffer], list[PolicyResult], str | None]:
    """Run ``policy`` at ``budget`` and every policy for comparison.

    Returns (result, selected offers, comparison, solver status). The random policy's metrics
    are averaged over the configured seeds; its selection is the first seed's.
    """
    acceptance = {str(k): float(v) for k, v in campaign_cfg["acceptance"].items()}
    options = make_options(scored, acceptance) if len(scored) else scored
    solver_cfg = {"time_limit_seconds": time_limit, "workers": 1}
    seeds = int(campaign_cfg["random_policy_seeds"])
    comparison: list[PolicyResult] = []
    chosen: tuple[PolicyResult, Any, str | None] | None = None
    for p in POLICIES:
        if len(options) == 0:
            res = _result(p, summarise_selection(options.iloc[0:0]))
            sel, status = options.iloc[0:0], None
        elif p == "random":
            runs = [run_policy(options, p, budget, seed=s)[0] for s in range(seeds)]
            metrics = [summarise_selection(r) for r in runs]
            res = _result(p, {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]})
            sel, status = runs[0], None
        else:
            sel, info = run_policy(options, p, budget, solver_cfg=solver_cfg)
            res = _result(p, summarise_selection(sel))
            status = info.get("status")
        comparison.append(res)
        if p == policy:
            chosen = (res, sel, status)
    assert chosen is not None
    res, sel, status = chosen
    offers = [
        SelectedOffer(
            customer_id=str(r["customer_id"]),
            action=str(r["action"]),
            cost=float(r["cost"]),
            acceptance=float(r["acceptance"]),
            expected_value=float(r["value"]),
        )
        for _, r in sel.sort_values("value", ascending=False).iterrows()
    ]
    return res, offers, comparison, status
