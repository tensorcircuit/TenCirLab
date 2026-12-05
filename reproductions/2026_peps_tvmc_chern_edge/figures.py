"""Plot the PEPS–tVMC and exact density excess after the corner quench."""

import matplotlib.pyplot as plt


def plot(summary, output):
    rows, columns = summary["shape"]
    times = summary["times"]
    fig, axes = plt.subplots(
        2, len(times), figsize=(2 * len(times) + 1, 4), layout="constrained"
    )
    background = summary["background"]
    for row, field in zip(axes, ("exact_density", "density")):
        for ax, frame in zip(row, summary[field]):
            image = ax.imshow(
                (frame - background).reshape(rows, columns),
                origin="lower",
                cmap="magma",
                vmin=0,
                vmax=0.04,
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
    for ax, time in zip(axes[0], times):
        ax.set_title(f"$t={time:g}$")
    axes[0, 0].set_ylabel("Exact (FGS)")
    axes[1, 0].set_ylabel("PEPS–tVMC")
    fig.colorbar(image, ax=axes, label="Density excess", extend="both")
    fig.savefig(output, dpi=160)
    plt.close(fig)
