"""Figure 2(a) of arXiv:2612.30780."""

import matplotlib.pyplot as plt


def plot_response(path, results):
    times, alphas = results["times"], results["alphas"]
    mean, sem = results["mean"], results["sem"]
    colors = ("#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9")
    fig, ax = plt.subplots(figsize=(4.25, 3.55), layout="constrained")
    for i, (alpha, color) in enumerate(zip(alphas, colors)):
        ax.plot(times, mean[:, i], color=color, lw=1.4, label=rf"$\alpha={alpha:g}$")
        ax.fill_between(
            times,
            mean[:, i] - sem[:, i],
            mean[:, i] + sem[:, i],
            color=color,
            alpha=0.20,
            linewidth=0,
        )
    ax.axhline(0, color="black", lw=0.65)
    ax.set(xlim=(0, 0.5), xlabel=r"$t$", ylabel=r"$\langle O_{ij}(t)\rangle$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.text(-0.15, 1.04, "(a)", transform=ax.transAxes, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)
