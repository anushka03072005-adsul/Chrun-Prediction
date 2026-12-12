"""Phase 4 chart: budget vs expected revenue saved, one line per policy."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from retainiq.models.plots import BLUE, INK, INK_2, ORANGE, _style  # noqa: E402
from retainiq.survival.plots import AQUA, spread_labels  # noqa: E402

STYLE: dict[str, tuple[str, str, str, str]] = {
    # policy: (label, colour, linestyle, marker)
    "optimiser": ("Optimiser (knapsack)", BLUE, "-", "o"),
    "highest_value_at_risk": ("Highest value-at-risk", ORANGE, "-", "s"),
    "highest_risk": ("Highest churn risk", AQUA, "-", "^"),
    "random": ("Random (mean of seeds)", INK_2, "--", "D"),
}


def plot_backtest(table: pd.DataFrame, path: Path) -> None:
    """Expected revenue saved vs budget for every policy, direct-labelled at the right end."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    ends: list[tuple[str, float, float]] = []
    for policy, (label, color, ls, marker) in STYLE.items():
        t = table[table["policy"] == policy].sort_values("budget")
        ax.plot(
            t["budget"],
            t["saved"],
            color=color,
            linestyle=ls,
            linewidth=2,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=label,
        )
        ends.append((label, float(t["budget"].iloc[-1]), float(t["saved"].iloc[-1])))
    ymax = float(table["saved"].max()) * 1.08
    label_y = spread_labels([y for _, _, y in ends], min_gap=0.045 * ymax, hi=ymax)
    for (label, x, y), ly in zip(ends, label_y, strict=True):
        ax.annotate(
            f"{label}  {y:,.0f}",
            (x, y),
            xytext=(x * 1.02, ly),
            textcoords="data",
            va="center",
            color=INK,
            fontsize=8,
        )
    xmax = float(table["budget"].max())
    ax.set_xlim(0, xmax * 1.42)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Campaign budget (currency units)")
    ax.set_ylabel("Expected revenue saved (currency units)")
    _style(
        ax,
        "Revenue saved by targeting policy",
        "Held-out test set, at-risk customers; model-based expectation under business.yaml "
        "assumptions",
    )
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
