"""Phase 4 back-test: compare targeting policies on the shared test set at several budgets.

This is a model-based simulation: "revenue saved" is the *expected* value under the risk,
survival and campaign assumptions, not an observed outcome (the data has no interventions).
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from retainiq.actions.recommend import default_engine
from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import load_clean
from retainiq.data.split import apply_split, load_or_create_split
from retainiq.models.train import setup_mlflow
from retainiq.optimize.options import (
    best_option_per_customer,
    make_options,
    score_all_cached,
    summarise_selection,
)
from retainiq.optimize.plots import plot_backtest
from retainiq.optimize.policies import POLICIES, run_policy
from retainiq.optimize.report import write_phase4_report

log = logging.getLogger(__name__)


def evaluate_policies(
    options: pd.DataFrame,
    budgets: list[float],
    seeds: int,
    solver_cfg: dict[str, Any],
) -> pd.DataFrame:
    """One row per (policy, budget): spent, saved, net, saved_per_unit, n_targeted.

    The random policy is averaged over ``seeds`` seeded orderings (``saved_std`` reported).
    """
    rows: list[dict[str, Any]] = []
    for budget in budgets:
        for policy in POLICIES:
            if policy == "random":
                runs = [
                    summarise_selection(run_policy(options, policy, budget, seed=s)[0])
                    for s in range(seeds)
                ]
                row: dict[str, Any] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
                row["saved_std"] = float(np.std([r["saved"] for r in runs]))
                row["status"] = f"mean of {seeds} seeds"
            else:
                sel, info = run_policy(options, policy, budget, solver_cfg=solver_cfg)
                row = summarise_selection(sel)
                row["saved_std"] = 0.0
                row["status"] = info.get("status", "greedy")
                if policy == "optimiser":
                    row["bound"] = info.get("bound", row["saved"])
                    row["gap"] = info.get("gap", 0.0)
            rows.append({"policy": policy, "budget": budget, **row})
    return pd.DataFrame(rows)


def advantage(table: pd.DataFrame) -> pd.DataFrame:
    """Optimiser's saved value vs each heuristic, per budget (percent)."""
    piv = table.pivot_table(index="budget", columns="policy", values="saved", aggfunc="first")
    out = pd.DataFrame(index=piv.index)
    for p in POLICIES[:-1]:
        out[f"vs_{p}_pct"] = 100.0 * (piv["optimiser"] / piv[p] - 1.0)
    return out


def run_backtest() -> dict[str, Any]:
    """Run Phase 4 end to end and write ``reports/phase4_backtest.md``."""
    cfg = load_model_config()
    biz = load_business_config()
    camp = biz["campaign"]
    seed = int(cfg["seed"])
    reports = resolve(cfg["artifacts"]["reports_dir"])
    df = load_clean(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        df, resolve(cfg["data"]["split_path"]), float(cfg["data"]["test_size"]), seed
    )
    _, test_df = apply_split(df, split)
    engine = default_engine()
    risk_meta = json.loads(resolve(cfg["artifacts"]["metadata_path"]).read_text(encoding="utf-8"))
    threshold = float(risk_meta["threshold"])

    X_test = engine.features.loc[test_df.index]
    risk = pd.Series(engine.risk(X_test), index=X_test.index)
    at_risk = [str(c) for c in risk[risk >= threshold].index]
    log.info("Scoring plans for %d at-risk test customers", len(at_risk))
    surv_meta = json.loads(
        resolve(cfg["survival"]["artifacts"]["metadata_path"]).read_text(encoding="utf-8")
    )
    catalogue_hash = hashlib.sha256(
        json.dumps(biz["actions"], sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = f"{risk_meta['mlflow_run_id']}|{surv_meta['mlflow_run_id']}|{catalogue_hash}"
    scored = score_all_cached(
        engine, at_risk, resolve("data/processed/phase4_scored_plans.csv"), cache_key
    )

    acceptance = {str(k): float(v) for k, v in camp["acceptance"].items()}
    base_opts = make_options(scored, acceptance)
    full_budget = float(best_option_per_customer(base_opts)["cost"].sum())
    budgets = [round(f * full_budget, 2) for f in camp["budget_fractions"]]
    solver_cfg = dict(camp["solver"])
    seeds = int(camp["random_policy_seeds"])

    setup_mlflow(cfg["artifacts"])
    with mlflow.start_run(run_name="phase4_backtest") as run:
        table = evaluate_policies(base_opts, budgets, seeds, solver_cfg)
        adv = advantage(table)

        # Sensitivity: acceptance and cost multipliers at fixed absolute budgets.
        sens_cfg = camp["sensitivity"]
        sens_budgets = [round(f * full_budget, 2) for f in sens_cfg["budget_fractions"]]
        sens_rows: list[dict[str, Any]] = []
        for am in sens_cfg["acceptance_multipliers"]:
            for cm in sens_cfg["cost_multipliers"]:
                opts = make_options(scored, acceptance, float(am), float(cm))
                t = evaluate_policies(opts, sens_budgets, seeds, solver_cfg)
                a = advantage(t)
                for b in sens_budgets:
                    piv = t[t["budget"] == b].set_index("policy")
                    sens_rows.append(
                        {
                            "acceptance_multiplier": float(am),
                            "cost_multiplier": float(cm),
                            "budget": b,
                            "n_options": int(len(opts)),
                            **{f"saved_{p}": float(piv.loc[p, "saved"]) for p in POLICIES},
                            **{f"spu_{p}": float(piv.loc[p, "saved_per_unit"]) for p in POLICIES},
                            **{k: float(v) for k, v in a.loc[b].items()},
                        }
                    )
        sens = pd.DataFrame(sens_rows)

        chart = reports / "phase4_backtest.png"
        plot_backtest(table, chart)
        result: dict[str, Any] = {
            "setup": {
                "n_test": int(len(X_test)),
                "risk_threshold": threshold,
                "n_at_risk": len(at_risk),
                "n_plans_scored": int(len(scored)),
                "n_options_after_filter": int(len(base_opts)),
                "n_customers_with_option": int(base_opts["customer_id"].nunique()),
                "full_budget": full_budget,
                "budgets": budgets,
            },
            "assumptions": camp,
            "table": table.to_dict(orient="records"),
            "advantage": adv.reset_index().to_dict(orient="records"),
            "sensitivity": sens.to_dict(orient="records"),
            "mlflow_run_id": run.info.run_id,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        out_json = reports / "phase4_backtest.json"
        out_json.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        out_md = write_phase4_report(result, reports / "phase4_backtest.md")
        for _, r in table.iterrows():
            mlflow.log_metric(f"saved_{r['policy']}", float(r["saved"]), step=int(r["budget"]))
        for p in (chart, out_json, out_md):
            mlflow.log_artifact(str(p))
    return result
