"""Multiple-choice knapsack solved with OR-Tools CP-SAT.

Choose at most one option per customer to maximise total expected value saved subject to
total cost <= budget. Money is scaled to integer hundredths for CP-SAT.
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
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return ``(selected_options, info)``.

    ``options`` needs columns ``customer_id``, ``cost``, ``value``. ``info`` has the solver
    status, objective and best bound (in currency units).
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

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    status = solver.solve(model)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed: {name}")
    chosen = [i for i, xi in enumerate(x) if solver.value(xi)]
    info = {
        "status": name,
        "objective": solver.objective_value / SCALE,
        "bound": solver.best_objective_bound / SCALE,
        "wall_time": solver.wall_time,
    }
    return opts.loc[chosen], info
