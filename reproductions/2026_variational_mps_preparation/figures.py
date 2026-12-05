"""Plot the brickwork depth against the preparation error and its collapse."""

import matplotlib.pyplot as plt
import numpy as np


def plot(data, path):
    fig, (ax, collapse) = plt.subplots(1, 2, figsize=(9, 4))
    colors = plt.get_cmap("Oranges")(np.linspace(0.35, 1, len(data["xis"])))
    for xi, rows, color in zip(data["xis"], data["runs"], colors):
        tau = np.array([r["depth"] for r in rows])
        eps = np.array([r["error"] for r in rows])
        ax.plot(eps, tau, "o-", ms=3, color=color, label=f"$\\xi={xi:g}$")
        collapse.plot(xi * eps, tau / xi, "o-", ms=3, color=color)
    for axes in (ax, collapse):
        axes.set_xscale("log")
        axes.invert_xaxis()
    ax.set(
        xlabel=r"$\epsilon$",
        ylabel=r"$\tau$",
        title=f"$N={data['n_sites']}$, $\\chi={data['bond_dim']}$",
    )
    collapse.set(
        xlabel=r"$\xi\epsilon$", ylabel=r"$\tau/\xi$", title="Collapse (paper inset)"
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
