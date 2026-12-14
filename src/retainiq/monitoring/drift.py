"""Data drift: compare scored customers (e.g. one uploaded batch) with the training data.

Uses Evidently's ``DataDriftPreset`` on the 19 raw model inputs. Evidently picks a test per
column (e.g. Kolmogorov-Smirnov or a Z-test for small samples, Wasserstein distance or
Jensen-Shannon for large ones). The dataset counts as drifted when at least ``drift_share`` of
the columns drift. Drift says the inputs look different from training. It does not show that
accuracy dropped: that needs churn labels.
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from typing import Any

import pandas as pd

from retainiq.config import load_model_config, resolve

NUMERICAL = ["tenure", "MonthlyCharges", "TotalCharges"]
DRIFT_SHARE = 0.5  # Evidently's default: dataset drift when >= half of the columns drift
MIN_ROWS = 30
_METHOD = re.compile(
    r"ValueDrift\(column=(?P<col>.+?),method=(?P<method>.+?),threshold=(?P<thr>[^)]+)\)"
)


def feature_columns() -> list[str]:
    """The raw model inputs (schema columns without the ID and the target)."""
    from retainiq.service import FEATURES

    return list(FEATURES)


@lru_cache(maxsize=1)
def reference_frame() -> pd.DataFrame:
    """The training split's raw features: the distribution the model learned from."""
    from retainiq.data.load import load_clean, split_xy
    from retainiq.data.split import apply_split, load_or_create_split

    cfg = load_model_config()
    df = load_clean(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        df, resolve(cfg["data"]["split_path"]), float(cfg["data"]["test_size"]), int(cfg["seed"])
    )
    train_df, _ = apply_split(df, split)
    X, _ = split_xy(train_df)
    return X[feature_columns()].reset_index(drop=True)


def _value(raw: Any) -> Any:
    """Evidently serialises some metric values as Python-literal strings."""
    if isinstance(raw, str):
        try:
            return ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return raw
    return raw


def column_drifted(method: str, value: float, threshold: float) -> bool:
    """p-value tests drift when p < threshold; distance measures when distance >= threshold."""
    if "p_value" in method:
        return value < threshold
    return value >= threshold


def summarise(report: dict[str, Any], n_current: int, n_reference: int) -> dict[str, Any]:
    """Plain summary from an Evidently snapshot ``dict()``: per-column test, score, verdict."""
    columns: list[dict[str, Any]] = []
    for metric in report.get("metrics", []):
        m = _METHOD.fullmatch(str(metric.get("metric_name", "")))
        if not m:
            continue
        method, thr = m["method"], float(m["thr"])
        score = float(_value(metric.get("value")))
        columns.append(
            {
                "column": m["col"],
                "method": method,
                "threshold": thr,
                "score": score,
                "drifted": column_drifted(method, score, thr),
            }
        )
    columns.sort(key=lambda c: (not c["drifted"], c["column"]))
    n_drifted = sum(c["drifted"] for c in columns)
    share = n_drifted / len(columns) if columns else 0.0
    return {
        "n_current": n_current,
        "n_reference": n_reference,
        "n_columns": len(columns),
        "n_drifted": n_drifted,
        "share_drifted": share,
        "dataset_drift": bool(columns) and share >= DRIFT_SHARE,
        "drift_share_threshold": DRIFT_SHARE,
        "columns": columns,
    }


def run_drift(
    current: pd.DataFrame, reference: pd.DataFrame | None = None
) -> tuple[dict[str, Any], str]:
    """``(summary, standalone HTML report)`` comparing ``current`` with ``reference``."""
    if len(current) < MIN_ROWS:
        raise ValueError(
            f"need at least {MIN_ROWS} customers for a drift report, got {len(current)}"
        )
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    ref = reference_frame() if reference is None else reference
    cols = feature_columns()
    cur = current[cols].reset_index(drop=True)
    categorical = [c for c in cols if c not in NUMERICAL]
    # Evidently treats text categories reliably; cast the 0/1 flag to text as well.
    cur = cur.astype({c: str for c in categorical})
    ref = ref[cols].astype({c: str for c in categorical})
    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=categorical)
    snapshot = Report([DataDriftPreset(drift_share=DRIFT_SHARE)]).run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition),
    )
    summary = summarise(snapshot.dict(), len(cur), len(ref))
    return summary, snapshot.get_html_str(as_iframe=False)
