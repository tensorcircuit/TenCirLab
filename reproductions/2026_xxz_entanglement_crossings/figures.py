"""Plot the gap-opening scan in the layout of Figure 1(d)."""

import matplotlib

import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

SERIES = (
    (0, 0, "#2878d0", "o", "-", r"$D=\{\pm1\},\ |\Delta|=1$"),
    (0, 1, "#2878d0", "s", "--", r"$D=\{\pm1\},\ |\Delta|=2$"),
    (0, 2, "#2878d0", "^", ":", r"$D=\{\pm1\},\ |\Delta|=3$"),
    (1, 1, "#8054ef", "o", "-", r"$D=\{\pm2\},\ |\Delta|=2$"),
    (1, 0, "#8054ef", "x", "-", r"$D=\{\pm2\},\ |\Delta|=1$"),
    (3, 0, "#00a872", "s", "--", r"$D=\{\pm2,\pm3\},\ |\Delta|=1$"),
)


def plot_gaps(path, strengths, gaps, threshold):
    """Save the six median-gap traces and the three power-law guides."""
    fig, ax = plt.subplots(figsize=(5.1, 4.3))
    ax.axhspan(1e-12, threshold, color="#f0f1f3")
    ax.text(0.032, 2e-10, "Below fitting threshold", fontsize=8, color="#55585e")
    ax.text(0.0105, 2.3e-11, r"Protected ($n=\infty$)", fontsize=8, color="#8054ef")
    guide_x = np.geomspace(0.01, 0.103)
    for power, intercept in ((1, 2e-4), (2, 1.8e-7), (3, 3e-10)):
        ax.plot(guide_x, intercept * (guide_x / 0.01) ** power, color="#858b95", lw=0.8)
        ax.text(
            0.105,
            intercept * 10**power,
            rf"$\epsilon^{power}$",
            color="#666b73",
            fontsize=8,
        )
    for op, delta, color, marker, style, label in SERIES:
        ax.plot(
            strengths,
            np.maximum(gaps[op, delta], 1e-12),
            style,
            marker=marker,
            color=color,
            label=label,
            lw=1.25,
            ms=4.5,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.009, 0.13),
        ylim=(0.8e-12, 1e-2),
        xlabel=r"Breaking strength $\epsilon$",
        ylabel=r"Median minimum gap $g_{\mathrm{min}}$",
    )
    ax.set_xticks(strengths, labels=[str(x) for x in strengths])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_title("(d)", loc="left", fontweight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncols=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
