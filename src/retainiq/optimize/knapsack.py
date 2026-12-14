"""Multiple-choice knapsack solved with OR-Tools CP-SAT.

Choose at most one option per customer to maximise total expected value saved subject to
total cost <= budget. Money is scaled to integer hundredths for CP-SAT.

The solver can be warm-started with a feasible selection (``hint``, e.g. the best heuristic
policy). If the time limit stops it before it improves on the hint, the hint is returned, so the
optimiser never reports less than the solution it was given. ``gap`` is the relative distance to
CP-SAT's proven upper bound (0 when optimal).
"""

from __future__ import annotations

import itertools
from typing import Any

import pandas as pd
from ortools.sat.python import cp_model

SCALE = 100


def solve_mckp(
    options: pd.DataFrame,
    budget: float,
    time_limit: float = 60.0,
    workers: int = 1,
    seed: int = 42,
    hint: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return ``(selected_options, info)``.

    ``options`` needs columns ``customer_id``, ``cost``, ``value``. ``info`` has the solver
    status, objective, best bound (in currency units) and relative gap. ``hint`` is a set of
    ``(customer_id, action)`` pairs forming a feasible selection.
    """
    if options.empty or budget <= 0:
        return options.iloc[0:0], {"status": "EMPTY", "objective": 0.0, "bound": 0.0}
    opts = options.reset_index(drop=True)
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x{i}") for i in range(len(opts))]
    for _, idx in opts.groupby("customer_id").indices.items():
        model.add_at_most_one(x[i] for i in idx)
    cost = [round(c * SCALE) for c in opts["cost"]]
    value = [round(v * SCALE) for v in opts["value"]]
    model.add(sum(c * xi for c, xi in zip(cost, x, strict=True)) <= int(budget * SCALE))
    model.maximize(sum(v * xi for v, xi in zip(value, x, strict=True)))
    hinted: list[int] = []
    if hint:
        keys = list(zip(opts["customer_id"].astype(str), opts["action"].astype(str), strict=True))
        hinted = [i for i, k in enumerate(keys) if k in hint]
        for i, xi in enumerate(x):
            model.add_hint(xi, i in set(hinted))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    status = solver.solve(model)
    name = solver.status_name(status)
    solved = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    if not solved and not hinted:
        raise RuntimeError(f"CP-SAT failed: {name}")
    chosen = [i for i, xi in enumerate(x) if solver.value(xi)] if solved else []
    objective = float(opts.loc[chosen, "value"].sum())
    hint_value = float(opts.loc[hinted, "value"].sum())
    if hinted and hint_value > objective + 1e-9:
        chosen, objective, name = hinted, hint_value, "FEASIBLE (hint)"
    raw_bound = solver.best_objective_bound / SCALE if solved else float(opts["value"].sum())
    bound = max(raw_bound, objective)
    info = {
        "status": name,
        "objective": objective,
        "bound": bound,
        "gap": (bound - objective) / bound if bound > 0 else 0.0,
        "wall_time": solver.wall_time,
    }
    return opts.loc[chosen], info


def mckp_greedy(options: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Fast near-optimal MCKP heuristic (greedy on the LP relaxation's upgrade order).

    Per customer, keep the options on the upper convex hull of (cost, value), starting from
    "no offer" (0, 0). Moving one hull step up is an *upgrade* with incremental cost and value;
    upgrades of a customer have decreasing value per unit cost. All upgrades are taken in order
    of that ratio while they fit (a customer's next upgrade only after the previous one), which is
    the classic greedy for the multiple-choice knapsack. Used to warm-start CP-SAT.
    """
    opts = options.reset_index(drop=True)
    cost = opts["cost"].to_numpy(dtype=float)
    value = opts["value"].to_numpy(dtype=float)
    # (-ratio, dcost, step, customer, row): step = position of the upgrade on its hull
    upgrades: list[tuple[float, float, int, str, int]] = []
    for cid, idx in opts.groupby("customer_id").indices.items():
        pts = sorted(((cost[i], value[i], int(i)) for i in idx), key=lambda p: (p[0], -p[1]))
        hull: list[tuple[float, float, int]] = [(0.0, 0.0, -1)]
        for c, v, i in pts:
            if v <= hull[-1][1]:
                continue  # dominated: costs at least as much, saves no more
            while len(hull) >= 2:
                (c1, v1, _), (c2, v2, _) = hull[-2], hull[-1]
                # drop hull[-1] if it lies on or below the segment hull[-2] -> (c, v)
                if (v2 - v1) * (c - c1) <= (v - v1) * (c2 - c1):
                    hull.pop()
                else:
                    break
            hull.append((c, v, i))
        for step, ((c1, v1, _), (c2, v2, i2)) in enumerate(itertools.pairwise(hull)):
            dc, dv = c2 - c1, v2 - v1
            upgrades.append((-dv / dc if dc > 0 else -float("inf"), dc, step, str(cid), i2))
    upgrades.sort(key=lambda u: (u[0], u[1]))
    chosen: dict[str, int] = {}  # customer -> hull row currently chosen
    taken: dict[str, int] = {}  # customer -> upgrades taken so far
    remaining = float(budget)
    for _, dc, step, cid, row in upgrades:
        if step != taken.get(cid, 0):
            continue  # an earlier upgrade of this customer did not fit
        if dc <= remaining + 1e-9:
            remaining -= dc
            chosen[cid] = row
            taken[cid] = step + 1
    return opts.loc[list(chosen.values())]
