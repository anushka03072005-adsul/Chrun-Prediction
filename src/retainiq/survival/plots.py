"""Phase 2 figures. Contract colours are fixed per entity: M2M blue, 1-year orange, 2-year aqua."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sksurv.nonparametric import kaplan_meier_estimator  # noqa: E402

from retainiq.models.plots import BLUE, INK, INK_2, ORANGE, _style  # noqa: E402
from retainiq.survival.data import durations_events  # noqa: E402

if TYPE_CHECKING:
    from retainiq.survival.outlook import OutlookEngine

AQUA = "#00b894"
CONTRACT_COLORS: dict[str, str] = {"Month-to-month": BLUE, "One year": ORANGE, "Two year": AQUA}


def spread_labels(ys: list[float], min_gap: float, lo: float = 0.0, hi: float = 1.0) -> list[float]:
    """Nudge label y-positions apart so neighbours are at least ``min_gap`` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i], reverse=True)
    out = list(ys)
    prev: float | None = None
    for i in order:
        y = min(out[i], hi) if prev is None else min(out[i], prev - min_gap)
        out[i] = max(y, lo)
        prev = out[i]
    return out


def plot_km_by_contract(df: pd.DataFrame, path: Path) -> None:
    """Kaplan-Meier retention curves overall and by contract type, with 95% CIs."""
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    groups: list[tuple[str, pd.DataFrame, str, str]] = [("All customers", df, INK_2, ":")]
    groups += [(c, df[df["Contract"] == c], col, "-") for c, col in CONTRACT_COLORS.items()]
    ends: list[tuple[str, float, float]] = []
    for label, g, color, style in groups:
        t, e = durations_events(g)
        km_t, km_s, (lo, hi) = kaplan_meier_estimator(e, t, conf_type="log-log")
        km_t, km_s = np.r_[0.0, km_t], np.r_[1.0, km_s]
        lo, hi = np.r_[1.0, lo], np.r_[1.0, hi]
        ax.step(
            km_t,
            km_s,
            where="post",
            color=color,
            linestyle=style,
            linewidth=2,
            label=f"{label} (n={len(g):,})",
        )
        if style == "-":
            ax.fill_between(km_t, lo, hi, step="post", color=color, alpha=0.15, linewidth=0)
        ends.append((label, float(km_t[-1]), float(km_s[-1])))
    label_y = spread_labels([y for _, _, y in ends], min_gap=0.045)
    for (label, x, y), ly in zip(ends, label_y, strict=True):
        ax.annotate(
            f"{label}  {y:.2f}",
            (x, y),
            xytext=(x + 1.5, ly),
            textcoords="data",
            va="center",
            color=INK,
            fontsize=8,
        )
    ax.set_xlim(0, 88)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, 73, 12))
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Share of customers still active")
    _style(
        ax,
        "Kaplan-Meier retention by contract type",
        "Training split, shaded bands = 95% CI, label = share still active at last month",
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_example_curves(
    customers: pd.DataFrame,
    curves: NDArray[np.float64],
    outlook: pd.DataFrame,
    engine: OutlookEngine,
    path: Path,
) -> None:
    """Predicted survival curves for example customers, current tenure marked."""
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    months = np.arange(curves.shape[1])
    edge = engine.max_month
    points: list[tuple[int, float, float]] = []
    for i, (cid, row) in enumerate(customers.iterrows()):
        color = CONTRACT_COLORS[str(row["Contract"])]
        t = int(row["tenure"])
        label = f"{cid} · {row['Contract']} · tenure {t}"
        ax.plot(months[: edge + 1], curves[i, : edge + 1], color=color, linewidth=2, label=label)
        ax.plot(months[edge:], curves[i, edge:], color=color, linewidth=2, linestyle="--")
        ax.plot(
            [t],
            [curves[i, t]],
            marker="o",
            markersize=8,
            color=color,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3,
        )
        points.append((t, float(curves[i, t]), float(outlook["p_churn_12m"].iloc[i])))
    label_y = spread_labels([y - 0.05 for _, y, _ in points], min_gap=0.06, hi=0.95)
    for (t, y, p12), ly in zip(points, label_y, strict=True):
        ax.annotate(
            f"P(churn next 12m) = {p12:.3f}",
            (t, y),
            xytext=(t + 3, ly),
            textcoords="data",
            va="center",
            color=INK,
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8},
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.9},
        )
    ax.axvline(edge, color=INK_2, linestyle=":", linewidth=1)
    ax.text(edge + 1, 0.98, "extrapolated →", color=INK_2, fontsize=8, va="top")
    ax.set_xlim(0, curves.shape[1] - 1)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, curves.shape[1], 12))
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Predicted probability still active")
    _style(
        ax,
        "Predicted survival curves: 3 test customers",
        f"Model: {engine.model.name}; dot = current tenure; dashed = tail beyond month {edge}",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


__all__: list[Any] = ["plot_km_by_contract", "plot_example_curves", "CONTRACT_COLORS"]
