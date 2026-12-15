"""Figure 3's transition and occupation-pairing probabilities."""

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

matplotlib.use("Agg")

LABELS = (
    "increase",
    "decrease",
    "unchanged",
    "no branching",
    "pairing prob.",
    r"$2^{L-W}$",
)
COLORS = ("#3e55a3", "#8e4f43", "#808080", "#005c33", "#a35aed", "#aaaaaa")
STYLES = ("-.", "-.", "-", "-", ":", "--")
LABEL_BY_METRIC = {
    "g_weight": r"input $G$-weight",
    "c_weight": r"input $C$-weight",
    "g_length": r"input $G$-length",
    "c_length": r"input $C$-length",
}


def _probability(counts, total):
    return np.divide(
        counts,
        total,
        out=np.full_like(counts, np.nan, dtype=float),
        where=(total > 0) & (counts > 0),
    )


def plot_probabilities(results, path):
    """Plot the five panels in the paper's order and visual conventions."""
    with plt.rc_context({"font.family": "serif", "font.size": 10}):
        fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.9), sharey=True)
        for axis, (name, label) in zip(
            axes.flat[[0, 1, 3, 4]], LABEL_BY_METRIC.items()
        ):
            counts = results[name]
            total = counts.sum(axis=1, keepdims=True)
            for values, color, style in zip(
                _probability(counts, total).T, COLORS, STYLES
            ):
                axis.plot(values, color=color, linestyle=style, lw=1.45)
            axis.set_xlabel(label)
        axis = axes[0, 2]
        observed, total = results["pairing"].T
        excess = np.arange(observed.size)
        axis.plot(excess, np.exp2(-excess), color=COLORS[5], ls=STYLES[5], lw=1.45)
        axis.plot(
            excess,
            _probability(observed, total),
            color=COLORS[4],
            ls=STYLES[4],
            lw=1.45,
        )
        axis.set_xlabel(r"$W-L$")
        axis.set_xlim(0, min(20, max(excess)))
        for axis in axes.flat[:5]:
            axis.set_yscale("log")
            axis.set_ylim(5e-6, 1.6)
            axis.grid(alpha=0.37, linewidth=0.55)
        for axis in axes[:, 0]:
            axis.set_ylabel("empirical probability")
        axes[1, 2].axis("off")
        axes[1, 2].legend(
            handles=[
                Line2D([], [], label=label, color=color, ls=style, lw=1.45)
                for label, color, style in zip(LABELS, COLORS, STYLES)
            ],
            loc="center",
        )
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
