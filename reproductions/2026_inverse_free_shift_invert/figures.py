"""Render the three panels of Figure 2."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


BLUE = "#2878d4"
ORANGE = "#ed6938"
GRAY = "#55524f"


def plot(path, results):
    style = {
        "font.family": "serif",
        "font.size": 8,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "legend.fontsize": 6,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7, 2.55), layout="constrained")
        dt = np.asarray(results["dt"])
        fit = np.asarray(results["fit"])
        ax = axes[0]
        ax.loglog(
            dt,
            fit[:, 0],
            "o-",
            color=BLUE,
            ms=3,
            label=r"$|\mathcal{D}^2/d\tau^2-R^*|$",
        )
        ax.loglog(
            dt,
            fit[:, 1],
            "s-",
            color=ORANGE,
            ms=3,
            label=r"$\|\Delta\theta_{\rm HS}-d\tau\,\dot\theta^*\|/\|\dot\theta^*\|$",
        )
        ax.loglog(dt, fit[-1, 0] * (dt / dt[-1]), ":", color=GRAY, lw=0.8)
        ax.loglog(dt, fit[-1, 1] * (dt / dt[-1]) ** 2, ":", color=GRAY, lw=0.8)
        ax.text(0.28, 0.76, r"$\propto d\tau$", transform=ax.transAxes, color=GRAY)
        ax.text(0.56, 0.33, r"$\propto d\tau^2$", transform=ax.transAxes, color=GRAY)
        ax.set(xlabel=r"$d\tau$", ylabel="deviation")
        ax.legend(loc="lower right", frameon=False)

        ax = axes[1]
        predicted, measured = np.asarray(results["descent"]).T
        limits = 0.5 * min(predicted.min(), measured.min()), 2 * max(
            predicted.max(), measured.max()
        )
        ax.loglog(predicted, measured, "o", color=BLUE, ms=2.3, alpha=0.6)
        ax.loglog(limits, limits, color=GRAY, lw=0.7)
        ax.set(
            xlabel=r"$(2/q)(1-\rho)R_0$",
            ylabel=r"$-d(sf)/d\tau$ (finite diff.)",
            xlim=limits,
            ylim=limits,
        )

        ax = axes[2]
        dims = results["dimensions"]
        for quantiles, label, style, color in zip(
            np.moveaxis(results["percentiles"], 2, 0),
            ("folded", "shift-invert"),
            ("s-", "o-"),
            (ORANGE, BLUE),
        ):
            low, mid, high = quantiles.T
            ax.errorbar(
                dims,
                mid,
                yerr=(mid - low, high - mid),
                fmt=style,
                color=color,
                capsize=2,
                ms=3,
                label=label,
            )
        ax.set(
            xscale="log",
            yscale="log",
            xlabel=r"sector dimension $D$",
            ylabel="Euler steps (exact flow)",
        )
        ax.legend(loc="center right", frameon=False)
        for panel, ax in zip("abc", axes):
            ax.text(0, 1.05, f"({panel})", transform=ax.transAxes)
            ax.grid(color="#e0dfdc", lw=0.45)
        fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.035)
        plt.close(fig)
