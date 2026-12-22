"""Plot Figure 10 from the simulation arrays."""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

matplotlib.use("Agg")


def _scaling_panel(fig, ax, critical, exponent, cost):
    ratio = cost / cost.min()
    row, col = divmod(int(cost.argmin()), cost.shape[1])
    artist = ax.pcolormesh(
        critical,
        exponent,
        ratio,
        shading="auto",
        cmap="magma_r",
        norm=LogNorm(vmin=1, vmax=2e3),
        rasterized=True,
    )
    if ratio.max() > 2:
        ax.contour(critical, exponent, ratio, levels=[2], colors="k", linewidths=0.75)
    ax.plot(
        critical[col],
        exponent[row],
        "*",
        markersize=8,
        color="#50d2cf",
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    ax.set(
        xlabel=r"$\kappa_c$",
        ylabel=r"$\nu$",
        xlim=(critical[0], critical[-1]),
        ylim=(exponent[0], exponent[-1]),
    )
    colorbar = fig.colorbar(artist, ax=ax, pad=0.025, fraction=0.05)
    colorbar.ax.set_title(r"$C/C_{\min}$", fontsize=8, pad=5)


def figure10(data, path):
    """Plot the crossover with its inset and the Appendix E cost surface."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.linewidth": 0.65,
            "mathtext.fontset": "stix",
            "figure.dpi": 300,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.36}
    )
    inset = left.inset_axes([0.125, 0.51, 0.44, 0.44])
    sizes = np.unique(data["size"])
    for n, color in zip(
        sizes, matplotlib.colormaps["Blues"](np.linspace(0.32, 0.92, sizes.size))
    ):
        mask = data["size"] == n
        fraction, entropy = data["kappa"][mask], data["magic"][mask]
        left.errorbar(
            fraction,
            entropy,
            yerr=data["stderr"][mask],
            color=color,
            marker="D",
            markersize=2.9,
            linewidth=0.85,
            elinewidth=0.5,
            label=rf"$N={int(n)}$",
        )
        if n >= 8:
            inset.plot(
                (fraction - np.log(2) / np.log(3)) * n,
                entropy,
                ".",
                color=color,
                markersize=2.8,
            )
    left.set(
        xlim=(0, 1.015),
        ylim=(-0.045, 1.67),
        xlabel=r"$\kappa$",
        ylabel=r"$\overline{R_M}$",
        yticks=np.arange(0, 1.61, 0.2),
    )
    left.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.12),
        frameon=False,
        fontsize=7,
        labelspacing=0.22,
        handletextpad=0.3,
        handlelength=1.4,
    )
    inset.set(
        xlim=(-2.35, 2.05),
        ylim=(-0.02, 1.58),
        xlabel=r"$(\kappa-\kappa_c)N^{1/\nu}$",
        xticks=[-2, 0, 2],
        yticks=[0, 1],
    )
    inset.set_ylabel(r"$\overline{R_M}$", rotation=0, labelpad=7, fontsize=7)
    inset.xaxis.label.set_size(7)
    inset.text(
        0.96,
        0.07,
        r"$\kappa_c=\frac{\ln 2}{\ln 3}$" "\n" r"$\nu=1.0$",
        transform=inset.transAxes,
        ha="right",
        fontsize=7,
    )
    _scaling_panel(fig, right, data["critical"], data["exponent"], data["cost"])
    for ax in (left, right, inset):
        ax.tick_params(direction="in", top=True, right=True)
    for label, ax in zip(("a", "b"), (left, right)):
        ax.text(-0.15, 1.03, f"({label})", transform=ax.transAxes, va="bottom")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with np.load(args.data) as arrays:
        figure10(arrays, args.figure)
