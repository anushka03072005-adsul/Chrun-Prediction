"""Report figures (static PNGs). Colours: reference palette slots 1 (blue) and 2 (orange)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def _style(ax: Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def plot_pr_curve(
    y_true: NDArray[Any], proba_cal: NDArray[Any], proba_raw: NDArray[Any], path: Path
) -> None:
    """Precision-recall curve on the test set: calibrated vs uncalibrated, plus prevalence."""
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    prevalence = float(np.mean(y_true))
    for proba, color, style, name in (
        (proba_cal, BLUE, "-", "Calibrated"),
        (proba_raw, ORANGE, "--", "Uncalibrated"),
    ):
        prec, rec, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        ax.plot(rec, prec, color=color, linestyle=style, linewidth=2, label=f"{name} (AP {ap:.3f})")
    ax.axhline(prevalence, color=INK_2, linestyle=":", linewidth=1.2)
    ax.text(
        0.99,
        prevalence + 0.015,
        f"No-skill baseline (prevalence {prevalence:.3f})",
        ha="right",
        va="bottom",
        color=INK_2,
        fontsize=8,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    _style(ax, "Precision-recall curve", "Held-out test set")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration_curve(
    y_true: NDArray[Any],
    proba_cal: NDArray[Any],
    proba_raw: NDArray[Any],
    path: Path,
    n_bins: int = 10,
) -> None:
    """Reliability diagram on the test set: calibrated vs uncalibrated."""
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=150)
    ax.plot([0, 1], [0, 1], color=INK_2, linestyle=":", linewidth=1.2)
    ax.text(0.93, 0.86, "Perfect calibration", rotation=0, ha="right", color=INK_2, fontsize=8)
    # Direct labels sit on opposite sides of each line's last point so they never collide.
    for proba, color, style, marker, name, offset, ha in (
        (proba_cal, BLUE, "-", "o", "Calibrated", (-8, 8), "right"),
        (proba_raw, ORANGE, "--", "s", "Uncalibrated", (8, -4), "left"),
    ):
        frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
        ax.plot(
            mean_pred,
            frac_pos,
            color=color,
            linestyle=style,
            linewidth=2,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=name,
        )
        ax.annotate(
            name,
            (mean_pred[-1], frac_pos[-1]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            color=INK,
            fontsize=8,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability (quantile bins)")
    ax.set_ylabel("Observed churn rate")
    _style(ax, "Calibration curve", "Held-out test set, 10 quantile bins")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
