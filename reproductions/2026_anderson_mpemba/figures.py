"""Plot the relaxation, gain proxy, and Lyapunov exponent."""

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#1261a0"
ORANGE = "#d9542b"
INK = "#233d5a"
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
}


def plot(out, data):
    with plt.rc_context(STYLE):
        relaxation(data, out / "figure2.png")
        scaling(data, out / "figure3a.png")
        localization(data, out / "figure4a.png")


def relaxation(data, path):
    figure, axes = plt.subplots(
        1, 2, figsize=(8.2, 3.05), width_ratios=(1.54, 1), layout="constrained"
    )
    curves = data["curves"]
    panels = (
        (axes[0], curves[:, :2].T, data["finite"], "(a)  Spin-selective disorder", 2.3),
        (axes[1], (curves[:, 2],) * 2, data["clean"], "(b)  Clean chain", 1.23),
    )
    for axis, limits, finite, title, stop in panels:
        for i, (limit, points, color, marker, label) in enumerate(
            zip(limits, finite, (BLUE, ORANGE), ("o", "s"), ("Direct", "Two sweeps"))
        ):
            axis.semilogy(data["times"], limit, color=color, lw=1.5)
            # Alternate the overlapping markers in the clean panel.
            select = slice(i, None, 2) if axis is axes[1] else slice(None)
            axis.semilogy(
                data["markers"][select],
                points[select],
                ls="none",
                marker=marker,
                ms=3.1,
                mfc="white",
                mec=color,
                label=label,
            )
        axis.axvline(1, color=INK, ls=":", lw=1)
        axis.axhline(1e-4, color=INK, ls="--", lw=0.8)
        axis.set(xlim=(0, stop), ylim=(3e-5, 1.4), xlabel=r"Time $t/\tau$")
        axis.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel(r"Distance to vacuum $D$")
    axes[0].legend(
        title=f"$L={data['length']}$",
        loc="lower left",
        bbox_to_anchor=(0.05, 0.12),
        frameon=False,
    )
    axes[0].annotate(
        rf"$t_\times/\tau={data['crossing']:.3f}$",
        (data["crossing"], 0.1),
        (1.55, 0.27),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
        color=INK,
    )
    axes[0].annotate(
        rf"$T_p/\tau={data['completion']:.3f}$",
        (data["completion"], 1e-4),
        (1.42, 5e-4),
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": ORANGE},
        color=ORANGE,
    )
    axes[0].text(1.02, 2.1e-4, "Release", rotation=90, color=INK)
    axes[1].text(0.59, 0.75, r"$D_d=D_p$", transform=axes[1].transAxes, color="#007c73")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def scaling(data, path):
    figure, ax = plt.subplots(figsize=(4.4, 3.5), layout="constrained")
    sizes, gain, secondary = (data[name] for name in ("sizes", "gain", "secondary"))
    main = ~secondary
    ax.scatter(
        sizes[main], gain[main], s=7, color=BLUE, alpha=0.65, label="Main sample"
    )
    ax.scatter(
        sizes[secondary],
        gain[secondary],
        s=18,
        color=ORANGE,
        marker="_",
        label="New sequences",
    )
    lengths = np.unique(sizes)
    median = [np.median(gain[main & (sizes == length)]) for length in lengths]
    ax.plot(lengths, median, "o-", color=INK, mfc="white", ms=3.3, label="Main median")
    ax.set_xlabel(r"Chain length $L$")
    ax.set_ylabel(r"Estimated logarithmic gain $\log_{10} S_L$")
    ax.set_title("(a)  Closed-chain single-mode estimate", loc="left", fontsize=11)
    ax.legend(loc="upper left", frameon=False)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def localization(data, path):
    figure, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
    energies, gamma = data["energies"], data["gamma"]
    ax.plot(energies, gamma, color=BLUE, lw=1.6)
    for i, label, x in ((gamma.argmin(), "min", 1), (gamma.argmax(), "max", 4.4)):
        ax.annotate(
            rf"$\gamma_{{\rm {label}}}$",
            (energies[i], gamma[i]),
            (x, gamma[i] + (0.2 if label == "min" else -0.13)),
            arrowprops={"arrowstyle": "->", "lw": 0.75},
            color=INK,
        )
    ax.set(xlabel=r"Energy $E$", ylabel=r"$\gamma(E)$")
    ax.set_title("(a)", loc="left", fontsize=11)
    figure.savefig(path, dpi=180)
    plt.close(figure)
