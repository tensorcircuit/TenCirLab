"""Plot the six-site Rényi-2 asymmetry in the style of Figure S1."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

matplotlib.use("Agg")

COLORS = ("#396caf", "#df4b32")
MARKERS = ("o", "s")


def plot_crossing(depths, averaged, quantiles, path):
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    ):
        fig, ax = plt.subplots(figsize=(5.3, 3.05), layout="constrained")
        ax.axvspan(1, 2, color="#efefef", zorder=0)
        ax.text(1.5, 0.075, "crossing", rotation=90, color="0.35", ha="center")
        ax.grid(color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for i, (color, marker) in enumerate(zip(COLORS, MARKERS)):
            lower, median, upper = quantiles[:, i]
            ax.fill_between(depths, lower, upper, color=color, alpha=0.18, linewidth=0)
            ax.plot(
                depths,
                median,
                color=color,
                ls="--",
                marker=marker,
                mfc="white",
                markersize=4,
                linewidth=1.1,
            )
            ax.plot(
                depths,
                averaged[i],
                color=color,
                marker=marker,
                mec="white",
                mew=0.65,
                markersize=4.9,
                lw=1.8,
            )

        handles = [
            Line2D([], [], color="0.3", marker="o", lw=1.8),
            Line2D([], [], color="0.3", ls="--", marker="o", mfc="white"),
            Patch(facecolor="0.75", edgecolor="none"),
        ]
        labels = [
            "circuit-averaged state",
            "single circuits: median",
            "single circuits: 10th–90th percentile",
        ]
        if depths[-1] == 12:
            errors = np.genfromtxt(
                Path(__file__).with_name("reference") / "projected_errors.csv",
                delimiter=",",
                names=True,
                dtype=None,
                encoding="utf-8",
            )
            for i, row in enumerate(errors):
                bars = ax.errorbar(
                    row["layer"] + (i - 0.5) * 0.5,
                    row["asymmetry"],
                    yerr=row["standard_error"],
                    marker=MARKERS[i],
                    color="0.18",
                    mfc=COLORS[i],
                    ms=3,
                    capsize=2,
                    lw=0.7,
                    linestyle="none",
                    zorder=5,
                )

            handles.append(bars)
            labels.append("published measurement projection")

        ax.legend(
            handles,
            labels,
            frameon=False,
            loc="upper right",
            fontsize=8,
        )
        ax.text(
            0.95,
            0.66,
            "$|2,0\\rangle$\n$l=2$",
            color=COLORS[0],
            transform=ax.transAxes,
            ha="right",
            va="center",
            linespacing=0.87,
        )
        ax.text(
            0.23,
            0.09,
            "tetrahedral\n$l=3$",
            color=COLORS[1],
            transform=ax.transAxes,
            ha="left",
            va="center",
            linespacing=0.87,
        )
        ax.set(
            xlabel="layers $t$",
            ylabel=r"Rényi-2 asymmetry $\Delta S_A^{(2)}$",
            xlim=(-0.35, depths[-1] + 0.35),
            ylim=(0, 1.6),
            xticks=depths[::2],
            yticks=[0, 0.5, 1, 1.5],
        )
        fig.savefig(path, dpi=180)
        plt.close(fig)
