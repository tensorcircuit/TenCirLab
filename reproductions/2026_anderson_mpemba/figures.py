"""Plot the relaxation, gain, and localization panels from the paper."""

import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
}


def plot(out, data):
    with plt.rc_context(STYLE):
        relaxation(data, out / "figure2.png")
        scaling(data, out / "figure3.png")
        localization(data, out / "figure4.png")


def relaxation(data, path):
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.25), constrained_layout=True)
    for axis, direct, controlled, title in (
        (
            axes[0],
            data["disordered_direct"],
            data["disordered_controlled"],
            "Spin-selective disorder",
        ),
        (axes[1], data["clean"], data["clean"], "Clean chain"),
    ):
        x = data["time_ratio"]
        axis.semilogy(
            x,
            direct,
            color="#1261a0",
            marker="o",
            markevery=18,
            ms=3,
            lw=1.2,
            label="Direct",
        )
        axis.semilogy(
            x,
            controlled,
            color="#d9542b",
            marker="s",
            markevery=18,
            ms=3,
            lw=1.2,
            label="Two sweeps",
        )
        axis.axvline(1, color="#233d5a", ls=":", lw=1.0)
        axis.axhline(1e-4, color="#233d5a", ls="--", lw=0.8)
        axis.set_xlim(0, 2.35 if axis is axes[0] else 1.25)
        axis.set_ylim(3e-5, 1.1)
        axis.set_xlabel(r"Time $t/\tau$")
        axis.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel(r"Distance to vacuum $D$")
    axes[0].legend(frameon=False, loc="lower left")
    axes[0].text(
        0.58,
        0.015,
        "Release",
        transform=axes[0].transAxes,
        rotation=90,
        color="#233d5a",
    )
    axes[1].text(0.62, 0.74, r"$D_d=D_p$", transform=axes[1].transAxes, color="#087f5b")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def scaling(data, path):
    figure, axes = plt.subplots(2, 2, figsize=(8.2, 5.6), constrained_layout=True)
    sizes = data["sizes"]
    axes[0, 0].plot(
        sizes, np.median(data["log_gains"], axis=1) / np.log(10), "o-", color="#123f68"
    )
    axes[0, 0].scatter(
        np.repeat(sizes, data["log_gains"].shape[1]),
        data["log_gains"].ravel() / np.log(10),
        s=5,
        color="#4c8fca",
        alpha=0.65,
    )
    axes[0, 0].set_xlabel("Chain length $L$")
    axes[0, 0].set_ylabel(r"Logarithmic gain $\log_{10} S_L$")
    axes[0, 0].set_title("(a)", loc="left")
    axes[0, 1].plot(sizes, data["scaled_crossing"], "o-", color="#007c73", ms=4)
    axes[0, 1].axhline(data["scaled_crossing"][-1], color="#233d5a", ls="--", lw=0.8)
    axes[0, 1].set_ylabel(r"$t_\times/M^3$")
    axes[0, 1].set_title("(b)", loc="left")
    axes[1, 1].plot(sizes, data["scaled_completion"], "s-", color="#d9542b", ms=4)
    axes[1, 1].axhline(data["scaled_completion"][-1], color="#233d5a", ls="--", lw=0.8)
    axes[1, 1].set_xlabel("Chain length $L$")
    axes[1, 1].set_ylabel(r"$T_p/M^3$")
    axes[1, 1].set_title("(c)", loc="left")
    axes[1, 0].axis("off")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def localization(data, path):
    figure, axes = plt.subplots(2, 1, figsize=(4.4, 6.0), constrained_layout=True)
    axes[0].plot(data["energies"], data["gamma_curve"], color="#175ea8", lw=1.8)
    axes[0].set_xlabel("Energy $E$")
    axes[0].set_ylabel(r"$\gamma(E)$")
    axes[0].set_title("(a)", loc="left")
    sizes = data["sizes"]
    factor = 4 * np.pi**2 * 0.5 / 1.25
    value = 2 * np.median(data["gamma_min_samples"]) / factor
    axes[1].plot(
        sizes, np.full_like(sizes, value, dtype=float), "s-", color="#6d3c7d", ms=4
    )
    axes[1].axhline(value, color="#233d5a", ls="--", lw=0.8)
    axes[1].set_xlabel("Chain length $L$")
    axes[1].set_ylabel(r"$T_d/L^4$")
    axes[1].set_title(r"(b)  $q=\epsilon$", loc="left")
    figure.savefig(path, dpi=180)
    plt.close(figure)
