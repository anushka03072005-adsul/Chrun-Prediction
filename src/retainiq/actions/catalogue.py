"""Action catalogue: what the company can change, what it costs, and how it changes a customer.

An *action* changes one or more actionable features (e.g. Contract) and has a cost. A *plan* is
a combination of actions with at most one action per group (e.g. one contract change and one
discount). Features that no action touches never change; the catalogue refuses to load if any
action touches a locked feature.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Action:
    """One catalogue entry."""

    name: str
    group: str
    description: str
    cost_spec: dict[str, Any]
    requires: dict[str, tuple[str, ...]] = field(default_factory=dict)
    set_values: dict[str, Any] = field(default_factory=dict)
    multiply: dict[str, float] = field(default_factory=dict)

    @property
    def features(self) -> set[str]:
        """Features this action changes."""
        return set(self.set_values) | set(self.multiply)

    def applies_to(self, row: pd.Series) -> bool:
        """Whether the action is available for this customer (all ``requires`` hold)."""
        return all(str(row[col]) in allowed for col, allowed in self.requires.items())

    def cost(self, row: pd.Series) -> float:
        """Cost of the action for this customer (dataset currency units)."""
        spec = self.cost_spec
        kind = spec["type"]
        if kind == "pct_monthly":
            return float(spec["pct"]) * float(row["MonthlyCharges"]) * float(spec["months"])
        if kind == "fixed_monthly":
            return float(spec["amount"]) * float(spec["months"])
        if kind == "one_off":
            return float(spec["amount"])
        raise ValueError(f"unknown cost type {kind!r} for action {self.name}")


Plan = tuple[Action, ...]


def customer_row(frame: pd.DataFrame, customer_id: str) -> pd.Series:
    """The single row for ``customer_id`` as a Series (``KeyError`` if absent)."""
    row = frame.loc[customer_id]
    if not isinstance(row, pd.Series):
        raise KeyError(f"customer_id {customer_id!r} is not unique")
    return row


@dataclass(frozen=True)
class Catalogue:
    """The validated action catalogue."""

    actions: tuple[Action, ...]
    locked: frozenset[str]

    @property
    def actionable_features(self) -> set[str]:
        """Union of all features any action can change."""
        return set().union(*(a.features for a in self.actions))

    @property
    def groups(self) -> list[str]:
        """Action groups in catalogue order."""
        return list(dict.fromkeys(a.group for a in self.actions))

    def by_name(self, name: str) -> Action:
        """Look up an action by name."""
        for a in self.actions:
            if a.name == name:
                return a
        raise KeyError(name)

    def plans_for(self, row: pd.Series) -> list[Plan]:
        """Every non-empty plan applicable to ``row`` (at most one action per group)."""
        options: list[list[Action | None]] = []
        for g in self.groups:
            avail = [a for a in self.actions if a.group == g and a.applies_to(row)]
            options.append([None, *avail])
        plans: list[Plan] = []
        for combo in itertools.product(*options):
            plan = tuple(a for a in combo if a is not None)
            if plan:
                plans.append(plan)
        return plans

    @staticmethod
    def plan_cost(plan: Plan, row: pd.Series) -> float:
        """Total cost of a plan (costs are additive)."""
        return float(sum(a.cost(row) for a in plan))

    @staticmethod
    def apply(plan: Plan, row: pd.Series) -> pd.Series:
        """Return a copy of ``row`` with the plan's changes applied."""
        out = row.copy()
        for a in plan:
            for col, value in a.set_values.items():
                out[col] = value
            for col, factor in a.multiply.items():
                out[col] = float(out[col]) * factor
        return out

    def apply_all(self, plans: list[Plan], row: pd.Series) -> pd.DataFrame:
        """One modified row per plan, as a frame with the original columns."""
        frame = pd.DataFrame([self.apply(p, row) for p in plans])
        return frame.astype(row.to_frame().T.dtypes.to_dict())


def plan_name(plan: Plan) -> str:
    """Human-readable identifier, e.g. ``contract_one_year + auto_payment``."""
    return " + ".join(a.name for a in plan) if plan else "no_action"


def load_catalogue(biz_cfg: dict[str, Any], columns: list[str] | None = None) -> Catalogue:
    """Build and validate the catalogue from ``business.yaml``'s ``actions`` section.

    Raises ``ValueError`` if an action touches a locked feature, references an unknown column,
    or two actions share a name.
    """
    sec = biz_cfg["actions"]
    locked = frozenset(sec["locked_features"])
    actions: list[Action] = []
    for spec in sec["catalogue"]:
        action = Action(
            name=spec["name"],
            group=spec["group"],
            description=spec["description"],
            cost_spec=dict(spec["cost"]),
            requires={
                k: tuple(str(v) for v in vals) for k, vals in spec.get("requires", {}).items()
            },
            set_values=dict(spec.get("set", {})),
            multiply={k: float(v) for k, v in spec.get("multiply", {}).items()},
        )
        if not action.features:
            raise ValueError(f"action {action.name} changes nothing")
        if action.features & locked:
            raise ValueError(f"action {action.name} changes locked {action.features & locked}")
        if columns is not None:
            unknown = (action.features | set(action.requires)) - set(columns)
            if unknown:
                raise ValueError(f"action {action.name} references unknown columns {unknown}")
        actions.append(action)
    names = [a.name for a in actions]
    if len(names) != len(set(names)):
        raise ValueError("duplicate action names in catalogue")
    return Catalogue(actions=tuple(actions), locked=locked)
