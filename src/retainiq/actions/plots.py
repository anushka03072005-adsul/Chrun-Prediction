"""Phase 3 SHAP figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from retainiq.models.plots import BLUE, INK, _style  # noqa: E402


def plot_shap_importance(importance: pd.Series, path: Path, top: int = 15) -> None:
    """Horizontal bars: mean |SHAP| per source feature (one-hot columns summed)."""
    imp = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    ax.barh(imp.index, imp.to_numpy(), color=BLUE, height=0.6)
    for y, v in enumerate(imp.to_numpy()):
        ax.text(v, y, f" {v:.2f}", va="center", color=INK, fontsize=8)
    ax.set_xlabel("Mean |SHAP value| (log-odds of churn)")
    ax.grid(axis="y", visible=False)
    _style(ax, "What drives churn risk", f"Top {top} features, held-out test set")
    ax.set_xlim(0, float(imp.max()) * 1.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_shap_beeswarm(values: NDArray[Any], Z: pd.DataFrame, path: Path, top: int = 15) -> None:
    """Standard SHAP summary (beeswarm) on the encoded model inputs."""
    plt.figure()
    shap.summary_plot(values, Z, max_display=top, show=False, plot_size=(8, 6))
    fig = plt.gcf()
    fig.suptitle(
        "SHAP summary: encoded features, held-out test set",
        x=0.02,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
