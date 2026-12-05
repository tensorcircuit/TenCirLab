"""Plot the W-state overlap, populations, and learned phases."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def plot_results(records, scale, out):
    matplotlib.use("Agg")
    sites = np.arange(1, scale["n"] + 1)
    shots = np.asarray(scale["shots"])
    overlaps = np.array(
        [[fit["overlap"] for fit in record["positive"]] for record in records]
    )
    colors = ("#426792", "#ba633e", "#478470")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    ax = axes[0]
    for values in overlaps:
        ax.plot(shots, values, ".", color=colors[0], alpha=0.45)
    ax.plot(shots, overlaps.mean(axis=0), "o-", color=colors[0], label="Seed mean")
    ax.set(
        xscale="log",
        xlabel="Z training shots",
        ylabel="Absolute overlap",
        title="(b) Positive W overlap",
    )
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    for index, color in zip((0, 1, len(shots) - 1), colors):
        p = np.mean([r["positive"][index]["populations"] for r in records], axis=0)
        ax.plot(sites, p, "o-", ms=3, color=color, label=f"{shots[index]:,} shots")
    ax.axhline(1 / len(sites), color="0.5", linestyle=":", label="Exact")
    ax.set(
        xlabel="Excited site",
        ylabel="Probability",
        title="(a) Single-excitation populations",
    )
    ax.legend(frameon=False, fontsize=9)

    ax = axes[2]
    labels = ("Z only", "Direct XX/XY", "Phase RBM")
    keys = ("z_only_overlap", "direct_overlap", "trained_overlap")
    for r, color in zip(records, colors):
        ax.plot(
            labels,
            [r["phased"][k] for k in keys],
            "o-",
            color=color,
            label=f"Seed {r['seed']}",
        )
    ax.set(ylim=(0, 1.05), ylabel="Absolute overlap", title="Random-phase W")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "result.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        1,
        len(records),
        figsize=(4.0 * len(records), 3.6),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    for ax, r in zip(axes[0], records):
        phase = r["phased"]
        ax.plot(
            sites,
            phase["target_phase"],
            "o",
            ms=5,
            mfc="none",
            color=colors[0],
            label="Target",
        )
        ax.plot(
            sites, phase["learned_phase"], "x", ms=5, color=colors[1], label="Phase RBM"
        )
        ax.set(
            xlabel="Excited site",
            ylim=(-3.4, 3.4),
            yticks=(-np.pi, 0, np.pi),
            yticklabels=(r"$-\pi$", "0", r"$\pi$"),
            title=f"Seed {r['seed']} · overlap {phase['trained_overlap']:.3f}",
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Phase relative to site 1 (rad)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    phase_shots = scale["phase_shots"]
    fig.suptitle(
        f"(c–d) Target and reconstructed phases · {phase_shots:,} shots per basis"
    )
    fig.savefig(out / "phases.png", dpi=160)
    plt.close(fig)
