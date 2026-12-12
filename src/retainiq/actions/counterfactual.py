"""DiCE counterfactuals restricted to the action catalogue, used to sanity-check the exhaustive
search in :mod:`retainiq.actions.recommend`.

DiCE may only vary features that applicable catalogue actions change, and only to the values
those actions produce (e.g. Contract -> "One year"/"Two year", MonthlyCharges down to the
largest catalogue discount). Each counterfactual is then snapped to the catalogue plan it
corresponds to and scored with the same net-value formula as the exhaustive search.
"""

from __future__ import annotations

import logging
from typing import Any

import dice_ml
import pandas as pd

from retainiq.actions.catalogue import Catalogue, Plan, customer_row, plan_name
from retainiq.actions.recommend import RecommendEngine

log = logging.getLogger(__name__)

CONTINUOUS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


class CatalogueDice:
    """DiCE ``random`` explainer constrained to the catalogue."""

    def __init__(self, engine: RecommendEngine, train_df: pd.DataFrame, seed: int) -> None:
        self.engine = engine
        self.seed = seed
        data = dice_ml.Data(
            dataframe=train_df.reset_index(drop=True),
            continuous_features=CONTINUOUS,
            outcome_name="Churn",
        )
        model = dice_ml.Model(model=engine.risk_model, backend="sklearn")
        self.dice = dice_ml.Dice(data, model, method="random")

    def constraints(self, row: pd.Series) -> tuple[list[str], dict[str, list[Any]]]:
        """``features_to_vary`` and ``permitted_range`` implied by the applicable actions."""
        cat = self.engine.catalogue
        applicable = [a for a in cat.actions if a.applies_to(row)]
        permitted: dict[str, list[Any]] = {}
        for a in applicable:
            for col, value in a.set_values.items():
                permitted.setdefault(col, [])
                if value not in permitted[col]:
                    permitted[col].append(value)
            for col, factor in a.multiply.items():
                lo = float(row[col]) * min(
                    [factor] + [b.multiply[col] for b in applicable if col in b.multiply]
                )
                permitted[col] = [round(lo, 2), float(row[col])]
        return list(permitted), permitted

    def counterfactuals(self, customer_id: str, n: int = 5) -> pd.DataFrame:
        """Raw DiCE counterfactual rows (may be empty if none found)."""
        row = customer_row(self.engine.features, customer_id)
        to_vary, permitted = self.constraints(row)
        if not to_vary:
            return pd.DataFrame()
        query = self.engine.features.loc[[customer_id]].reset_index(drop=True)
        try:
            res = self.dice.generate_counterfactuals(
                query,
                total_CFs=n,
                desired_class=0,
                features_to_vary=to_vary,
                permitted_range=permitted,
                random_seed=self.seed,
                verbose=False,
            )
        except Exception as exc:  # DiCE raises when it finds no counterfactual
            log.info("DiCE found no counterfactual for %s: %s", customer_id, exc)
            return pd.DataFrame()
        cfs = res.cf_examples_list[0].final_cfs_df
        if cfs is None or cfs.empty:
            return pd.DataFrame()
        out: pd.DataFrame = cfs.drop(columns=["Churn"], errors="ignore")
        return out


def snap_to_plan(cf: pd.Series, row: pd.Series, catalogue: Catalogue) -> Plan:
    """The catalogue plan whose changes match a counterfactual row.

    Categorical changes map to the action that sets that value. A changed MonthlyCharges maps to
    the *nearest* catalogue level, where "no discount" (factor 1.0) is a level too: DiCE's random
    search nudges continuous features in almost every counterfactual, and a 3% nudge should not
    be read as a 10% discount.
    """
    plan: list[Any] = []
    for group in catalogue.groups:
        actions = [a for a in catalogue.actions if a.group == group and a.applies_to(row)]
        setters = [a for a in actions if a.set_values]
        scalers = [a for a in actions if a.multiply]
        chosen = None
        for a in setters:
            if all(str(cf[c]) == str(v) != str(row[c]) for c, v in a.set_values.items()):
                chosen = a
        if scalers:
            col = next(iter(scalers[0].multiply))
            base = float(row[col])
            ratio = float(cf[col]) / base if base else 1.0
            levels: list[tuple[float, Any]] = [(1.0, None)] + [
                (a.multiply[col], a) for a in scalers
            ]
            chosen = min(levels, key=lambda lv: abs(lv[0] - ratio))[1]
        if chosen is not None:
            plan.append(chosen)
    return tuple(plan)


def compare_with_exhaustive(
    dice: CatalogueDice, customer_ids: list[str], n_cfs: int = 5
) -> pd.DataFrame:
    """Per customer: exhaustive best plan vs best catalogue plan found through DiCE."""
    eng, cat = dice.engine, dice.engine.catalogue
    rows: list[dict[str, Any]] = []
    for cid in customer_ids:
        scored = eng.score_plans(cid).set_index("action")
        best = scored["expected_net_value"].idxmax()
        row = customer_row(eng.features, cid)
        nets = {str(k): float(v) for k, v in scored["expected_net_value"].items()}
        cfs = dice.counterfactuals(cid, n_cfs)
        locked_ok = True
        frozen = [c for c in eng.features.columns if c not in cat.actionable_features]
        dice_plans: list[str] = []
        for _, cf in cfs.iterrows():
            locked_ok &= all(
                str(cf[c]) == str(row[c]) for c in frozen if c not in CONTINUOUS
            ) and all(abs(float(cf[c]) - float(row[c])) < 1e-6 for c in frozen if c in CONTINUOUS)
            plan = snap_to_plan(cf, row, cat)
            if plan:
                dice_plans.append(plan_name(plan))
        dice_best = max(dice_plans, key=lambda p: nets[p]) if dice_plans else None
        rows.append(
            {
                "customer_id": cid,
                "risk_before": float(scored["risk_before"].to_numpy()[0]),
                "exhaustive_best": best,
                "exhaustive_net": nets[str(best)],
                "dice_n_cfs": len(cfs),
                "dice_best": dice_best,
                "dice_net": nets[dice_best] if dice_best else None,
                "same_plan": dice_best == best,
                "locked_unchanged": bool(locked_ok),
            }
        )
    return pd.DataFrame(rows)
