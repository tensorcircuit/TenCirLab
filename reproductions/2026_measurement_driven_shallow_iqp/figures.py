"""Paper-style views of the checkerboard, architecture spectrum and IQP collisions."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import gaussian_kde

BLUE = "#596fa0"
RED = "#b57979"
GRAY = "#9f9f9f"
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.edgecolor": "#aaa",
    "axes.linewidth": 0.75,
    "axes.axisbelow": True,
    "font.size": 10,
}


def architecture(path, lattice_path, spectra, edges):
    with plt.rc_context(STYLE):
        fig, (layout, ax) = plt.subplots(
            1, 2, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": (0.92, 1.28)}
        )
        fig.subplots_adjust(left=0.055, right=0.98, bottom=0.18, top=0.89, wspace=0.34)
        side = int(np.sqrt(len(lattice_path)))
        y, x = np.divmod(lattice_path, side)
        # Orient the sampled endpoint pair along the left edge as in Figure 2(a).
        if x[0] != x[-1]:
            x, y = y, x
        if x[0] != 0:
            x = side - 1 - x
        layout.plot(x, y, color="#d5dddd", lw=5.1, zorder=1)
        for i in range(side):
            layout.plot([-0.5, side - 0.5], [i, i], ":", lw=0.8, color="#444", zorder=0)
            layout.plot([i, i], [-0.5, side - 0.5], ":", lw=0.8, color="#444", zorder=0)
            layout.plot([0, side - 1], [i, i], lw=0.25, color="#777", zorder=2)
            layout.plot([i, i], [0, side - 1], lw=0.25, color="#777", zorder=2)
        layout.scatter(x[::2], y[::2], s=85, c="#6d888b", zorder=3)
        layout.scatter(x[1::2], y[1::2], s=46, c="#b7c7c9", zorder=3)
        layout.legend(
            [
                Line2D([], [], ls="", marker="o", color="#617e83"),
                Line2D([], [], ls="", marker="o", markersize=4, color="#b4c2c4"),
            ],
            [r"$Q_i$", r"$\widetilde Q_i$"],
            loc="center right",
            bbox_to_anchor=(0.02, 0.5),
            fontsize=9,
            handlelength=0.8,
        )
        layout.set(aspect="equal", xlim=(-0.5, side - 0.65), ylim=(side - 0.55, -0.48))
        layout.axis("off")
        xx = np.linspace(0.002, 3.999, 450)
        for group, color, label in zip(
            spectra,
            (BLUE, RED),
            (r"Dynamic circuits ($\mathfrak{D}=4$)", "w/o ancilla"),
        ):
            freq = np.histogram(group, bins=edges)[0]
            counts = freq / (freq.sum() * np.diff(edges))
            ax.stairs(counts, edges, fill=True, alpha=0.38, color=color, label=label)
            visible = group[(group >= edges[0]) & (group <= edges[-1])]
            ax.plot(xx, gaussian_kde(visible)(xx), color=color, lw=0.7)
        line = ax.plot(
            xx,
            np.sqrt((4 - xx) / xx) / (2 * np.pi),
            "-.",
            color="#474747",
            lw=1.2,
            label="Marchenko–Pastur law",
        )[0]
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            [line, *handles[:2]],
            ["Marchenko–Pastur law", *labels[:2]],
            loc="upper right",
            fontsize=8,
            handlelength=1.8,
        )
        ax.set(
            xlabel="Eigenvalue",
            ylabel="Density",
            xlim=(-0.08, 4.2),
            ylim=(1e-4, 15),
            yscale="log",
            xticks=(0, 1, 2, 3, 4),
        )
        ax.grid(alpha=0.42)
        for a, letter in zip((layout, ax), ("a", "b")):
            a.text(
                -0.15,
                1.025,
                f"({letter})",
                transform=a.transAxes,
                fontfamily="sans-serif",
                fontsize=12,
            )
        fig.savefig(path, dpi=210)
        plt.close(fig)


def collision(path, rows):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.8, 2.78))
        fig.subplots_adjust(left=0.19, right=0.985, top=0.965, bottom=0.18)
        rng = np.random.default_rng(305)
        for name, color, marker, offset, size, line in (
            ("MD IQP", "#576fa0", "o", 0.0, 0.16, 0.30),
            ("Z + CNOT", RED, "2", 0.15, 1.10, 0.70),
            ("Z + CZ + SWAP", GRAY, "1", -0.15, 1.10, 0.70),
        ):
            group = [z for z in rows if z["model"] == name]
            ns = np.array([z["n"] for z in group])
            x = ns + offset + rng.normal(0, 0.18, len(ns))
            ax.scatter(
                x,
                [z["absolute_deviation"] for z in group],
                marker=marker,
                s=size,
                linewidths=line,
                alpha=0.2,
                color=color,
            )
        ax.set(
            xlabel=r"System size $n$",
            ylabel=r"$|\chi/\chi_{\mathrm{Haar}}-1|$",
            xlim=(3.5, 26.5),
            ylim=(3e-4, 30),
            yscale="log",
            xticks=(6, 10, 14, 18, 22, 26),
            yticks=(1e-3, 1e-2, 1e-1, 1, 10),
            box_aspect=185 / 257,
        )
        ax.xaxis.label.set_family("sans-serif")
        ax.tick_params(which="both", length=0, pad=3)
        for spine in ax.spines.values():
            spine.set(color="#c9c9c9", linewidth=0.8)
        ax.grid(color="#cccccc", linewidth=0.65)
        ax.text(
            -0.2,
            1.035,
            "(b)",
            va="top",
            transform=ax.transAxes,
            fontfamily="sans-serif",
            fontsize=14,
        )
        fig.savefig(path, dpi=250)
        plt.close(fig)
