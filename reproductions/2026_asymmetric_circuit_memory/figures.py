"""Plot the three panels of Figure 3, Memory from quantum fragmentation."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator

matplotlib.use("Agg")

BLUE = "#0837a2"
GRAY = "#999999"


def _traces(ax, data):
    wall, single, dark = data["phase_bounds"]
    colors = [
        BLUE,
        "#718dd7",
        "#617bbe",
        "#4966a5",
        "#345083",
        "#243856",
        "#182442",
        "#191919",
    ]
    ax.axhspan(single, dark, facecolor=BLUE, alpha=0.13)
    for trace, color in zip(data["traces"], colors):
        ax.semilogx(data["times"], trace, color=color, linewidth=1.35)
    for y, name, color, style in (
        (dark, r"$M_{\rm d}$", BLUE, "--"),
        (single, r"$M_{l=1}$", "black", "--"),
        (wall, r"$M_{\rm c}$", GRAY, ":"),
    ):
        ax.axhline(y, color=color, linestyle=style, linewidth=1)
        ax.text(
            1.01, y, name, transform=ax.get_yaxis_transform(), va="center", color=color
        )
    ax.set(
        xlim=(1, data["times"][-1]),
        ylim=(0.55, 0.84),
        xlabel="cycles $t$",
        ylabel=r"$\langle Z_i(t)Z_i\rangle$",
    )
    ax.text(0.025, 0.88, r"$V=e^{i\varphi}H$, random order", transform=ax.transAxes)
    ax.text(0.65, 0.64, r"$\varphi=0$", color=BLUE, transform=ax.transAxes)
    ax.text(0.90, 0.46, "0.01", color=colors[1], transform=ax.transAxes)
    ax.text(0.035, 0.29, r"$\pi/2$", transform=ax.transAxes)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))


def _occupation(fig, ax, data):
    values = data["occupation"]
    cycles, sites = np.array(values.shape) - [1, 0]
    palette = matplotlib.colormaps["PuBu"].copy()
    palette.set_under(palette(0))
    image = ax.imshow(
        values.clip(min=1e-7),
        cmap=palette,
        norm=LogNorm(vmin=1e-6, vmax=1),
        interpolation="nearest",
        extent=(0.5, sites + 0.5, cycles + 0.5, -0.5),
        aspect="auto",
    )
    ax.set(
        xticks=[1, (sites + 1) // 2, sites],
        xlabel="site $i$",
        ylabel="cycles $t$",
    )
    colorbar = fig.colorbar(
        image, ax=ax, ticks=[1e-6, 1e-3, 1], fraction=0.075, pad=0.045
    )
    colorbar.ax.set_title(r"$\langle n_i\rangle$")


def _memory(ax, upper, data):
    wall, single, dark = data["bulk"]
    theta = data["plot_angles"]
    ax.fill_between(theta, single, dark, color=BLUE, alpha=0.13)
    ax.plot(theta, wall, color=GRAY, linestyle=":", linewidth=1.1)
    ax.plot(theta, dark, color=BLUE)
    ax.plot(theta, single, color="#171717")
    for color, values in zip((BLUE, "#171717"), data["memories"]):
        ax.plot(data["angles"][1:], values[1:], "o", ms=3.2, color=color)
        upper.plot(0, values[0], "o", ms=3.2, color="#171717", clip_on=False)
    ax.text(0.05, 0.52, "dark-state\noverlap", color=BLUE, transform=ax.transAxes)
    ax.text(0.84, 0.16, r"$X$", transform=ax.transAxes)
    ax.text(0.52, 0.75, r"$H$", color=BLUE, transform=ax.transAxes)
    ax.text(0.37, 0.13, r"$iH$", transform=ax.transAxes)
    ax.text(0.04, 0.12, r"$M_{\rm c}$", color=GRAY, transform=ax.transAxes)
    ax.annotate(
        r"$\varphi$",
        xy=(np.pi / 4, data["phase_bounds"][1]),
        xytext=(np.pi / 4 + 0.08, data["phase_bounds"][2] - 0.045),
        arrowprops={"arrowstyle": "->", "linestyle": "--", "linewidth": 0.9},
    )
    ax.set(
        xlim=(0, np.pi / 2),
        ylim=(0.548, 0.818),
        xticks=[0, np.pi / 4, np.pi / 2],
        xticklabels=["0", r"$\pi/4$", r"$\pi/2$"],
        yticks=[0.6, 0.7, 0.8],
        xlabel=r"axis angle $\theta$",
        ylabel=r"memory $M(Z)$",
    )
    upper.set(ylim=(0.975, 1.028), yticks=[1])
    upper.set_title("(c)", loc="left")
    upper.text(0.035, 0.35, r"$Z$", transform=upper.transAxes)
    upper.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    upper.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(False)
    for axis, y in ((ax, 1), (upper, 0)):
        axis.plot(
            [0, 1],
            [y, y],
            linestyle="none",
            marker=[(-1, -0.5), (1, 0.5)],
            markersize=8,
            color="black",
            transform=axis.transAxes,
            clip_on=False,
        )


def plot(data, path):
    """Render phase-dependent traces, kink occupation, and late-time memory."""
    with plt.rc_context(
        {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10}
    ):
        fig = plt.figure(figsize=(6.3, 6.25), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[0.85, 1], width_ratios=[1, 1.18])
        ax_traces = fig.add_subplot(grid[0, :])
        ax_occupation = fig.add_subplot(grid[1, 0])
        memory = grid[1, 1].subgridspec(2, 1, height_ratios=[0.19, 1], hspace=0)
        ax_upper = fig.add_subplot(memory[0])
        ax_memory = fig.add_subplot(memory[1], sharex=ax_upper)
        _traces(ax_traces, data)
        ax_traces.set_title("(a)", loc="left")
        _occupation(fig, ax_occupation, data)
        ax_occupation.set_title(r"(b)  $V=H$", loc="left")
        _memory(ax_memory, ax_upper, data)
        fig.savefig(path, dpi=180)
        plt.close(fig)
