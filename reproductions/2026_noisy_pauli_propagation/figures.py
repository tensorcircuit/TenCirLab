"""Plot the error and second-moment panels in the style of the journal figures."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ERROR_COLORS = ("#f9c541", "#f99242", "#de7065", "#b05f82", "#824f8f", "#563b9c")
CHAIN_COLORS = ("#fca63c", "#d66c6c", "#8b538d", "#40349f")
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.fancybox": False,
    "legend.framealpha": 1,
    "legend.edgecolor": "black",
    "legend.fontsize": 11,
    "legend.handletextpad": 0.3,
    "legend.labelspacing": 0.1,
    "legend.borderpad": 0.35,
    "legend.handlelength": 1.45,
}


def axes_style(axis, lower, upper):
    axis.set_yscale("log")
    axis.set_ylim(lower, upper)
    axis.minorticks_off()
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(color="#e6e6e6", linewidth=0.5)
    axis.set_axisbelow(True)


def series(axis, x, y, color, label):
    axis.plot(
        x,
        y,
        "o-",
        color=color,
        label=label,
        linewidth=1.45,
        markersize=4.9,
        markeredgecolor="black",
        markeredgewidth=0.45,
        zorder=3,
    )


def key(axis, include_bound=False):
    handles, labels = axis.get_legend_handles_labels()
    if include_bound:
        handles.append(Line2D([], [], color="black", linestyle="--", linewidth=1.5))
        labels.append("Bound")
    box = axis.legend(handles, labels, loc="lower left", borderaxespad=0.22)
    box.get_frame().set_linewidth(0.75)


def error_panels(data, channel):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.65))
    fig.subplots_adjust(left=0.097, right=0.978, bottom=0.165, top=0.96, wspace=0.32)
    cuts = data["cuts"]
    letter = r"\gamma" if channel == 0 else "p"
    for i, (axis, ylabel) in enumerate(zip(axes, ("Frobenius norm error", "MSE"))):
        axes_style(axis, 1e-4, 1.25 if i == 0 else 1.1)
        axis.set_xlim(-0.8, 25.8)
        axis.set_xticks(cuts)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("Path weight truncation")
        axis.text(
            -0.26 if i == 0 else -0.21,
            0.99,
            ("(a)", "(b)")[i],
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=13,
        )
        for j, (rate, color) in enumerate(zip(data["rates"], ERROR_COLORS)):
            if i == 0:
                axis.plot(
                    cuts,
                    data["bounds"][channel, j],
                    color=color,
                    linestyle=(0, (10, 5)),
                    linewidth=1.1,
                )
            series(
                axis,
                cuts,
                data["errors"][channel, i, j],
                color,
                rf"${letter} = {rate}$",
            )
    key(axes[0], include_bound=True)
    return fig


def chain_panel(data):
    fig, axis = plt.subplots(figsize=(6.65, 5.08))
    fig.subplots_adjust(left=0.16, right=0.967, bottom=0.15, top=0.96)
    axes_style(axis, 1e-3, 1.0)
    depth = np.arange(1, data["chain"].shape[1] + 1)
    axis.set_xlim(0.13, depth[-1] + 0.87)
    axis.set_xticks(np.arange(5, depth[-1] + 1, 5))
    axis.set_ylabel("Variance")
    axis.set_xlabel("Number of layers")
    for rate, color, line in zip(data["chain_rates"], CHAIN_COLORS, data["chain"]):
        series(axis, depth, line, color, rf"$\gamma = {rate}$")
    key(axis)
    return fig


def plot(directory, data):
    with plt.rc_context(STYLE):
        for index, number in enumerate((3, 4)):
            fig = error_panels(data, index)
            fig.savefig(directory / f"figure{number}.png", dpi=175, bbox_inches="tight")
            plt.close(fig)
        fig = chain_panel(data)
        fig.savefig(directory / "figure6.png", dpi=175, bbox_inches="tight")
        plt.close(fig)
