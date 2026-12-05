"""Plot the four panels of Figure 1 on the paper's layout."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

matplotlib.use("Agg")

# Panel (a) draws these shot budgets, back to front, in the paper's colors.
PANEL_SHOTS = (50, 1000, 20000)
PANEL_COLORS = ("#b03a2e", "#2e6fbf", "#2e8b57")
FONTSIZE = 9


def chosen_shots(shots):
    """The paper's three budgets when the scale has them, else its own."""
    present = [shot for shot in PANEL_SHOTS if shot in shots]
    return present if len(present) == len(PANEL_SHOTS) else list(shots)


def population_panel(ax, records, shots, chosen):
    """(a) Histogram of each superposed state in draws from three trained RBMs."""
    count = len(records[0]["positive"][0]["frequencies"])
    sites = np.arange(count)
    for layer, shot in enumerate(chosen):
        index = shots.index(shot)
        frequency = np.mean(
            [record["positive"][index]["frequencies"] for record in records], axis=0
        )
        ax.bar3d(
            sites - 0.4,
            np.full(count, -layer - 0.4),
            np.zeros(count),
            0.8,
            0.8,
            frequency,
            color=PANEL_COLORS[layer],
            shade=True,
            edgecolor="0.15",
            linewidth=0.25,
        )
    ticks = [0, 4, 9, 14, 19] if count >= 20 else list(sites[::2])
    ax.set(
        xlim=(count - 0.5, -0.5),
        xticks=ticks,
        xticklabels=[str(tick + 1) for tick in ticks],
        ylim=(-len(chosen) + 0.5, 0.5),
        yticks=[-layer for layer in range(len(chosen))],
        yticklabels=[f"{shot}" for shot in chosen],
        zlim=(0, 0.105),
        zticks=(0.0, 0.05, 0.10),
        xlabel="state",
        ylabel=r"$N_s$",
        zlabel="",
    )
    ax.tick_params(labelsize=FONTSIZE - 1, pad=1)
    ax.view_init(elev=18, azim=-72)
    ax.set_box_aspect(None, zoom=0.85)


def overlap_panel(ax, records, shots, chosen):
    """(b) Overlap with the exact W state against the training-set size."""
    overlaps = np.array(
        [[fit["overlap"] for fit in record["positive"]] for record in records]
    )
    mean = overlaps.mean(axis=0)
    count = len(records[0]["positive"][0]["populations"])
    ax.plot(shots, mean, "-", color="#2e8b57", lw=1.1)
    ax.plot(
        shots,
        mean,
        "D",
        ms=5,
        color="#2e8b57",
        label=rf"$\mathrm{{RBM}}_1 - N={count}$",
    )
    ax.axhline(1.0, color="0.35", ls=":", lw=0.9)
    ax.set(
        xscale="log",
        xlim=(shots[0] / 1.8, shots[-1] * 1.8),
        ylim=(0.6, 1.02),
        yticks=(0.6, 0.8, 1.0),
        xlabel=r"$N_s$",
        ylabel=r"$O_W$",
        xticks=chosen,
        xticklabels=[f"{shot}" for shot in chosen],
    )
    ax.tick_params(labelsize=FONTSIZE - 1)
    ax.legend(loc="lower right", fontsize=FONTSIZE - 1, frameon=True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def phase_panel(ax, angles, title):
    """
    (c, d) Wave-function phase of each singleton state relative to the first,
    modulo 2 pi, as the radius of that state's wedge.
    """
    angles = np.asarray(angles, dtype=float)
    count = len(angles)
    width = 2 * np.pi / count
    theta = width * (np.arange(count) + 0.5)
    radius = np.mod(angles, 2 * np.pi)
    colors = plt.get_cmap("hsv")(np.linspace(0.0, 1.0, count, endpoint=False))
    ax.bar(theta, radius, width=width, bottom=0.0, color=colors, edgecolor="none")
    ax.set_theta_zero_location("E")
    ax.set_rlabel_position(180)
    ax.set_ylim(0, 2 * np.pi)
    ax.set_yticks([np.pi / 2, np.pi, 1.5 * np.pi, 2 * np.pi])
    ax.set_yticklabels(["", r"$\pi$", "", r"$2\pi$"], fontsize=FONTSIZE - 1)
    ax.set_xticks(theta[[0, 1, -2, -1]])
    ax.set_xticklabels(
        [
            r"$|1,0,..\rangle$",
            r"$|0,1,..\rangle$",
            r"$|..,1,0\rangle$",
            r"$|..,0,1\rangle$",
        ],
        fontsize=FONTSIZE - 1,
    )
    ax.tick_params(axis="x", pad=2)
    ax.grid(color="0.4", ls=":", lw=0.6)
    ax.spines["polar"].set_linewidth(0.9)
    ax.text(
        0.5, -0.12, title, transform=ax.transAxes, ha="center", fontsize=FONTSIZE + 1
    )


def random_phase_panel(ax, records):
    """Overlap of the phase-augmented W state, outside Figure 1."""
    labels = ("Z only", "Direct XX/XY", "Phase RBM")
    keys = ("z_only_overlap", "direct_overlap", "trained_overlap")
    positions = np.arange(len(labels))
    for record in records:
        ax.plot(
            positions,
            [record["phased"][key] for key in keys],
            "o-",
            ms=4,
            lw=0.9,
            label=f"seed {record['seed']}",
        )
    ax.set(
        xticks=positions,
        xticklabels=labels,
        ylim=(0, 1.02),
        ylabel=r"$O_W$",
    )
    ax.tick_params(labelsize=FONTSIZE - 1)
    ax.legend(fontsize=FONTSIZE - 1, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_results(records, scale, out):
    shots = list(scale["shots"])
    chosen = chosen_shots(shots)
    phased = records[0]["phased"]

    fig = plt.figure(figsize=(7.2, 6.8))
    grid = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.25)
    ax_a = fig.add_subplot(grid[0, 0], projection="3d")
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0], projection="polar")
    ax_d = fig.add_subplot(grid[1, 1], projection="polar")

    population_panel(ax_a, records, shots, chosen)
    overlap_panel(ax_b, records, shots, chosen)
    phase_panel(ax_c, phased["target_phase"], "Exact relative phase (mod $2\\pi$)")
    phase_panel(ax_d, phased["learned_phase"], "RBM relative phase (mod $2\\pi$)")

    for ax, letter in (
        (ax_a, "a"),
        (ax_b, "b"),
        (ax_c, "c"),
        (ax_d, "d"),
    ):
        if hasattr(ax, "text2D"):
            ax.text2D(0.0, 1.0, letter, transform=ax.transAxes, fontsize=11)
        else:
            ax.text(0.0, 1.0, letter, transform=ax.transAxes, fontsize=11)

    fig.savefig(out / "result.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    random_phase_panel(ax, records)
    fig.savefig(out / "random_phase.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
