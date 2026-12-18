"""Plot the three panels of Figure 3."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def plot_figure(data, path):
    fig, (size_axis, doping_axis, deficit_axis) = plt.subplots(
        1, 3, figsize=(10.0, 2.8), layout="constrained"
    )
    for n, color in zip(
        data["sizes"],
        matplotlib.colormaps["Blues"](np.linspace(0.53, 0.95, len(data["sizes"]))),
    ):
        size_axis.plot(
            data[f"times_{n}"] / n,
            data[f"density_{n}"],
            "o",
            mfc="none",
            color=color,
            ms=3.1,
            mew=0.7,
            label=rf"$N={n}$",
        )
        theory = data[f"theory_{n}"]
        size_axis.plot(
            np.arange(theory.size) / n,
            theory,
            "k--",
            lw=0.9,
            label="theory" if n == data["sizes"][-1] else None,
            zorder=1,
        )
    times = data["times_beta"]
    for i, (beta, color) in enumerate(
        zip(data["betas"], matplotlib.colormaps["Reds"](np.linspace(0.48, 0.96, 6)))
    ):
        theory = data["theory_beta"][i]
        theory_times = np.arange(1, theory.size)
        doping_axis.plot(theory_times, theory[1:], "k--", lw=0.85, zorder=1)
        doping_axis.plot(
            times,
            data["density_beta"][i],
            "s",
            color=color,
            mfc="none",
            ms=3,
            mew=0.7,
            markevery=2,
            zorder=2,
        )
        deficit_times = (times >= 3) | ((times == 2) & (beta in (0.25, 1)))
        deficit_axis.plot(
            times[deficit_times] / data["crossover"][i],
            data["deficit_beta"][i, deficit_times],
            "s",
            color=color,
            mfc="none",
            ms=3,
            mew=0.7,
            markevery=2,
            label=rf"$\beta={beta:g}$",
        )
    deficit_axis.axvline(1, ymax=0.72, color="k", ls=":", lw=0.85, zorder=0)
    deficit_axis.axhline(data["parity_plateau"], color="k", ls="--", lw=0.85, zorder=0)
    size_axis.set(xlabel=r"$t/N$", xlim=(0, 4.25), ylim=(0, 1.23), yticks=[0, 0.5, 1])
    doping_axis.set(xlabel=r"$t$", xscale="log", ylim=(0, 1.23), yticks=[0, 0.5, 1])
    deficit_axis.set(
        xlabel=r"$t/t_P$",
        xscale="log",
        yscale="log",
        ylim=(1, 1600),
        xticks=[1e-3, 1e-1, 1e1],
        yticks=[1, 10, 100],
    )
    size_axis.legend(loc="lower right", frameon=False, fontsize=8, handlelength=1.4)
    deficit_axis.legend(loc="upper right", frameon=False, fontsize=7.5, ncol=2)
    for ax, letter, quantity in zip(
        (size_axis, doping_axis, deficit_axis), "abc", (r"$F/N$", r"$F/N$", r"$N-S_P$")
    ):
        ax.text(
            0.03, 0.96, f"({letter})", transform=ax.transAxes, va="top", fontsize=10
        )
        ax.text(-0.03, 0.96, quantity, transform=ax.transAxes, va="top", ha="right")
        ax.tick_params(direction="out", labelsize=8)
    fig.savefig(path, dpi=220)
    plt.close(fig)
