"""Multiple-choice knapsack solved with OR-Tools CP-SAT.

Choose at most one option per customer to maximise total expected value saved subject to
total cost <= budget. Money is scaled to integer hundredths for CP-SAT.

The solver can be warm-started with a feasible selection (``hint``, e.g. the best heuristic
policy). If the time limit stops it before it improves on the hint, the hint is returned, so the
optimiser never reports less than the solution it was given. ``gap`` is the relative distance to
CP-SAT's proven upper bound (0 when optimal).
"""

from __future__ import annotations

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
