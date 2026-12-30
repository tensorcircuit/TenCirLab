"""Plot Figure 3 in the layout of the paper: NLL against maximum bond dimension."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REFERENCE = Path(__file__).resolve().parent / "reference" / "figure3.csv"
# Lower-left corner and height of each inset in axes coordinates, as in the paper.
INSET_CORNERS = ((0.025, 0.06), (0.35, 0.56), (0.69, 0.56))
INSET_SIZE = (0.29, 0.42)


def image_grid(strings, columns=4):
    """Tile square images with a one-pixel white frame."""
    side = int(np.sqrt(strings.shape[1]))
    images = np.pad(strings.reshape(-1, side, side), ((0, 0), (1, 1), (1, 1)))
    rows = [
        np.concatenate(images[start : start + columns], axis=1)
        for start in range(0, len(images), columns)
    ]
    return np.concatenate(rows)


def plot_capacity(records, samples, count, out):
    bonds = np.array([record["bond"] for record in records])
    nll = np.array([record["nll"] for record in records])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    is_mnist = samples[next(iter(samples))].shape[1] == 784
    if is_mnist:
        reference = np.loadtxt(REFERENCE, delimiter=",", skiprows=1)
        ax.plot(*reference.T, "o", mfc="none", color="0.45", label="Paper", zorder=1)
        bonds_shown = reference[:, 0]
    else:
        bonds_shown = bonds
    ax.plot(bonds, nll, "r-+", ms=9, mew=1.6, lw=1.6, label="TenCirLab", zorder=3)
    ax.hlines(
        np.log(count),
        bonds_shown[0],
        bonds_shown[-1],
        color="0.5",
        ls="--",
        lw=1.8,
        label=r"$\ln|\mathcal{T}|$",
    )
    ax.set(
        xscale="log",
        xlabel=r"$\mathcal{D}_{\max}$",
        ylabel=r"$\mathcal{L}$",
        xlim=(bonds_shown[0] / 1.28, bonds_shown[-1] * 1.33),
    )
    if is_mnist:
        ax.set_ylim(2.5, 99.5)
    for corner, (name, strings) in zip(INSET_CORNERS, samples.items()):
        bond = int(name[1:])
        inset = ax.inset_axes((*corner, *INSET_SIZE))
        inset.imshow(image_grid(strings), cmap="gray_r")
        inset.set(xticks=[], yticks=[])
        for spine in inset.spines.values():
            spine.set(color="0.75", linewidth=1.5)
        below = corner[1] < 0.5
        ax.annotate(
            "",
            xy=(bond, nll[bonds == bond][0] + (-3 if below else 3) * is_mnist),
            xytext=(bond, corner[1] + INSET_SIZE[1] * below),
            textcoords=ax.get_xaxis_transform(),
            arrowprops={"arrowstyle": "->", "color": "0.75", "lw": 1.5},
        )
    ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1, 0.42))
    fig.tight_layout()
    fig.savefig(out / "figure3.png", dpi=200)
    plt.close(fig)
