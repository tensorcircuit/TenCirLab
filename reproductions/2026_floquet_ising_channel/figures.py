"""Figures 2 and 3 of the Floquet Ising channel."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

PHASE_COLORS = ("#f2b4b3", "#96da67", "#9090e5", "#ffd400")


def bulk_boundary(path, grid, winding, accidental, phi, gaps, counts, charges):
    fig = plt.figure(figsize=(6.0, 8.5), layout="constrained")
    grid_spec = fig.add_gridspec(3, 1, height_ratios=[2.5, 1, 1])
    phase = fig.add_subplot(grid_spec[0])
    normalized = np.asarray(grid) / np.pi
    phase.pcolormesh(
        normalized,
        normalized,
        winding,
        cmap=ListedColormap(PHASE_COLORS),
        vmin=-0.5,
        vmax=3.5,
        shading="nearest",
    )
    phase.contourf(
        normalized,
        normalized,
        accidental,
        levels=[0.5, 1.5],
        colors=["#df6b6b"],
        alpha=0.5,
        hatches=["//"],
    )
    phase.plot([0, 1], [0, 1], "k-", lw=2.2)
    phase.plot([0, 1], [1, 0], "k-", lw=2.2)
    phi = np.asarray(phi)
    phase.plot(0.5 + 0.45 * np.cos(phi), 0.5 + 0.45 * np.sin(phi), "k--", lw=1.6)
    phase.annotate(
        r"$\phi$",
        xy=(0.2, 0.26),
        xytext=(0.15, 0.4),
        arrowprops={
            "arrowstyle": "->",
            "color": "#396495",
            "connectionstyle": "arc3,rad=0.2",
        },
        color="#396495",
    )
    for (x, y), label in zip(
        [(0.5, 0.22), (0.25, 0.53), (0.77, 0.53), (0.5, 0.83)],
        ["(0, 0)", "(1, 0)", "(0, 1)", "(1, 1)"],
    ):
        phase.text(x, y, label, fontsize=15, ha="center", va="center")
    phase.set(
        title=r"$(\nu_0,\nu_\pi)$",
        xlabel=r"$\theta_z/\pi$",
        ylabel=r"$\theta_{xx}/\pi$",
        aspect="equal",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    phase.set_title("(a)", loc="left")

    for i, (label, suffix) in enumerate((("b", "0"), ("c", r"\pi"))):
        axis = fig.add_subplot(grid_spec[i + 1])
        right = axis.twinx()
        for (lo, hi), color in zip(
            zip([-1, -0.75, -0.25, 0.25, 0.75], [-0.75, -0.25, 0.25, 0.75, 1]),
            [1, 0, 2, 3, 1],
        ):
            axis.axvspan(lo, hi, color=PHASE_COLORS[color], alpha=0.28, lw=0)
        axis.plot(
            phi / np.pi,
            charges[:, i],
            ".",
            color="green",
            ms=3,
            label=f"$Q_{{{suffix}}}$",
        )
        axis.step(
            phi / np.pi,
            counts[:, i],
            where="mid",
            color="tab:orange",
            ls="--",
            label=f"$n_{{{suffix}}}$",
        )
        right.plot(
            phi / np.pi, gaps[:, i] / np.pi, color="tab:red", label=f"${suffix}$ gap"
        )
        axis.set(xlim=(-1.1, 1.1), yticks=[0, 1, 2], ylim=(-0.1, 2.13))
        right.set(ylim=(-0.06, 1.34), ylabel=r"gap$/\pi$")
        right.tick_params(axis="y", colors="tab:red")
        axis.legend(loc="lower left", fontsize=9)
        right.legend(loc="upper right", fontsize=9)
        axis.set_title(f"({label})", loc="left")
        if i == 0:
            axis.tick_params(labelbottom=False)
        else:
            axis.set(xlabel=r"$\phi/\pi$", xticks=np.linspace(-1, 1, 9))

    fig.savefig(path, dpi=180)
    plt.close(fig)


def edge_autocorrelation(path, correlations, spectra, envelope):
    fig, axes = plt.subplots(
        1, 4, figsize=(11.8, 3.2), layout="constrained", sharey=True
    )
    time = np.arange(correlations.shape[1])
    spectrum_reference = np.exp(1j * np.linspace(0, 2 * np.pi, 256))
    for i, (axis, curves, spectrum, prediction) in enumerate(
        zip(axes, correlations, spectra, envelope)
    ):
        axis.set_title(f"({chr(97 + i)})", loc="left", fontsize=10)
        axis.plot(time, curves[:, 0], color="tab:blue", label=r"$\hat O=\gamma_1$")
        axis.plot(time, curves[:, 1], color="tab:orange", label=r"$\hat O=\gamma_N$")
        if i:
            axis.plot(
                time,
                prediction,
                "k:",
                label=r"$(1-\delta^2)|\lambda_{\mathrm{edge}}|^n$",
            )
        axis.set(xlim=(0, 40), ylim=(-0.82, 1.08), xlabel=r"$nT$")

        inset = axis.inset_axes((0.54, 0.58, 0.42, 0.38))
        inset.plot(
            spectrum_reference.real, spectrum_reference.imag, "--", color="gray", lw=0.9
        )
        inset.scatter(spectrum.real, spectrum.imag, s=3, c="tab:red")
        inset.set(
            xlim=(-1.1, 1.1),
            ylim=(-1.1, 1.1),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
            xlabel=r"Re$(\lambda)$",
            ylabel=r"Im$(\lambda)$",
        )
        inset.tick_params(labelsize=7, pad=1)
        inset.xaxis.label.set_size(8)
        inset.yaxis.label.set_size(8)
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].legend(handles=[axes[1].lines[-1]], loc="lower right", fontsize=8)
    axes[0].set_ylabel(r"$C_{\hat O}(nT)$")
    fig.savefig(path, dpi=180)
    plt.close(fig)
