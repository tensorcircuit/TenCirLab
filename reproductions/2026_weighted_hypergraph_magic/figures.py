"""Sampled hypergraph magic maxima in the layout of Figure 5."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker  # pylint: disable=wrong-import-position
from matplotlib.patches import Rectangle  # pylint: disable=wrong-import-position


def figure5(sizes, peaks, path):
    """Plot the peak by uniformity and the best peak per qubit."""
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.edgecolor": "#879aa8",
            "axes.labelcolor": "#314652",
            "xtick.color": "#314652",
            "ytick.color": "#314652",
            "text.color": "#314652",
        }
    ):
        fig, (heatmap, line) = plt.subplots(
            2, 1, figsize=(6.2, 10.4), layout="constrained"
        )
        lo, hi = sizes[0] - 0.5, sizes[-1] + 0.5
        ticks = sizes[::3]
        vmax = 10 if sizes[-1] == 20 else np.ceil(np.nanmax(peaks))
        mesh = heatmap.imshow(
            peaks.T,
            origin="lower",
            extent=(lo, hi, lo, hi),
            cmap="viridis",
            vmin=0,
            vmax=vmax,
        )
        heatmap.set_title(r"(a) Sampled peak $M_2$ for each $(n,k)$", loc="left")
        heatmap.set(
            xlabel=r"Number of qubits $n$",
            ylabel=r"Uniformity $k$",
            xticks=ticks,
            yticks=ticks,
        )
        fig.colorbar(
            mesh,
            ax=heatmap,
            fraction=0.04,
            pad=0.03,
            label=r"$\max_{\phi} M_2$",
        )

        best = sizes[np.nanargmax(peaks, axis=1)]
        for size, rank in zip(sizes, best):
            heatmap.add_patch(
                Rectangle(
                    (size - 0.5, rank - 0.5), 1, 1, fill=False, ec="white", lw=1.8
                )
            )
        heatmap.scatter(sizes, best, color="#153849", s=16)
        line.set_box_aspect(1.08)
        line.set_anchor(heatmap.get_anchor())
        line.set_title("(b) Best sampled magic per qubit", loc="left")
        line.set(
            xlim=(lo, hi),
            xticks=ticks,
            xlabel=r"Number of qubits $n$",
            ylabel=r"$\max_k M_2/n$",
        )
        if sizes[-1] == 20:
            line.set_ylim(0.42, 0.62)
        line.yaxis.set_major_locator(ticker.MultipleLocator(0.025))
        line.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        line.grid(axis="y", color="#d6e0e6")
        line.axhline(0.5, color="#82949f", linestyle="--", linewidth=1.25)
        line.text(hi - 0.8, 0.506, "0.5", color="#82949f", ha="right")
        line.plot(
            sizes,
            np.nanmax(peaks, axis=1) / sizes,
            "o-",
            color="#216284",
            markerfacecolor="white",
            linewidth=2,
            markeredgewidth=1.4,
            markersize=5,
        )
        line.spines[["right", "top"]].set_visible(False)
        fig.savefig(path, dpi=160)
        plt.close(fig)
