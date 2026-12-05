"""Plot the three main-text figures from the circuit observations."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import ensemble_results as results

STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.05,
    "axes.labelsize": 14,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}
BLUE = "#124d88"
ORANGE = "#c75413"


def lines(ax, x, y, color, marker="o", inset=False, sparse=False):
    return ax.plot(
        x,
        y,
        color=color,
        marker=marker,
        linestyle="none" if sparse else "-",
        markerfacecolor="none",
        markeredgewidth=0.8 if inset else 1.15,
        markersize=2.15 if inset else 4.6,
        linewidth=0.8 if inset else 1.25,
    )[0]


def label_pair(ax, averaged):
    h = r"\mathcal{D}^{(k)}_{\mathrm{Haar}}"
    i = r"\mathcal{D}^{(k)}_{\mathbb{I}}"
    if averaged:
        h, i = (r"\langle" + symbol + r"\rangle" for symbol in (h, i))
    x = -0.14 if averaged else -0.205
    for symbol, align, color in ((h + r",\,", "right", BLUE), (i, "left", ORANGE)):
        ax.text(
            x,
            0.5,
            "$" + symbol + "$",
            transform=ax.transAxes,
            rotation=90,
            rotation_mode="anchor",
            ha=align,
            va="center",
            color=color,
            fontsize=13,
        )


def panel(ax, letter, x=-0.18, y=1.04):
    ax.text(
        x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=14
    )


def inset_axes(ax, box, xlim, ticks):
    small = ax.inset_axes(box)
    small.set_xlim(*xlim)
    small.set_xticks(ticks)
    small.tick_params(axis="both", labelsize=8, length=2.8, pad=1.2)
    small.set_xlabel(r"$(r-r_c)N^{1/\nu}$", fontsize=10, labelpad=0.5)
    small.set_yticks((0, 0.5))
    return small


def critical(ax, rc):
    ax.axvline(rc, color=".48", lw=0.85, ls=(0, (3, 2)), zorder=0)
    ax.plot(
        rc,
        0,
        transform=ax.get_xaxis_transform(),
        marker="*",
        color="red",
        ms=10,
        mew=0.65,
        clip_on=False,
        zorder=12,
    )


def series(rows, s, n=None, r=None):
    key = "r" if n is not None else "n"
    group = sorted(
        [
            z
            for z in rows
            if z["observable"] == s
            and (n is None or z["n"] == n)
            and (r is None or z["r"] == r)
        ],
        key=lambda z: z[key],
    )
    return (
        np.array([z[key] for z in group]),
        np.array([z["value"] for z in group]),
        group,
    )


def rates_legend(ax, handles, loc, anchor=None, ncol=1):
    return ax.legend(
        [h for h, label in handles],
        [label for h, label in handles],
        title=r"$r$",
        loc=loc,
        bbox_to_anchor=anchor,
        ncol=ncol,
        handlelength=1.05,
        handletextpad=0.35,
        labelspacing=0.12,
        borderaxespad=0.2,
        fontsize=9,
        title_fontsize=10,
    )


def size_panel(ax, rows, spec, marker):
    handles = []
    for s, r, color in spec:
        x, y, group = series(rows, s, r=r)
        if not group:
            continue
        positive = y > 1e-13
        line = lines(ax, x, np.where(positive, y, np.nan), color, marker)
        if s == "pe_h":
            line.set_markersize(7.2)
            line.set_markeredgewidth(1.35)
        handles.append((line, f"{r:g}"))
        for n, z in zip(x[~positive], (g for g, ok in zip(group, positive) if not ok)):
            # At zero successes the one-sided exact 95% binomial upper limit
            # is 1 - .05**(1/C). Here the plotted observables are linear in q or 1-q.
            factor = {"i3": 0.5, "h3": 0.5, "i4": 11 / 16}.get(s)
            if factor is not None:
                upper = factor * (1 - 0.05 ** (1 / z["circuits"]))
                ax.plot(
                    n, upper, marker=marker, ms=4.4, mew=1.05, mfc="none", mec=color
                )
                ax.annotate(
                    "",
                    (n, upper * 0.52),
                    (n, upper * 0.9),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": color,
                        "lw": 0.8,
                        "mutation_scale": 6,
                    },
                )
    ax.set_yscale("log")
    ax.set_xlabel(r"$N$", labelpad=0.9)
    return handles


def paper_size_panel(ax, points, slopes):
    """Open circles are simulated upper estimates; lines fit these data alone."""
    colors = ("#fd9a4e", "#e25508", "#5ba3d0", "#083c7d")
    handles = []
    bottom = min((z["lower95"] for z in points if z["lower95"] > 1e-13), default=1e-3)
    sizes = sorted({z["n"] for z in points})
    for r, color in zip((0.02, 0.10, 0.20, 0.30), colors):
        data = sorted((z for z in points if z["r"] == r), key=lambda z: z["n"])
        n = np.array([z["n"] for z in data])
        y = np.array([z["upper"] for z in data])
        fit = next((z for z in slopes if z["r"] == r), None)
        if fit is not None:
            ax.plot(
                n,
                np.exp(fit["log_intercept"] - fit["lambda_tcng"] * n),
                color=color,
                lw=1.25,
            )
        ax.vlines(
            n,
            [max(z["lower95"], bottom / 2) for z in data],
            [z["upper95"] for z in data],
            color=color,
            alpha=0.48,
            lw=0.75,
            zorder=2,
        )
        line = ax.plot(
            n,
            y,
            ls="none",
            marker="o",
            mfc="none",
            mec=color,
            mew=1.25,
            ms=4.6,
            color=color,
            zorder=3,
        )[0]
        handles.append((line, f"{r:g}"))
    ax.set_yscale("log")
    ax.set(
        xlim=(sizes[0] - 1, sizes[-1] + 1),
        xticks=(12, 15, 18, 20) if slopes else sizes,
        ylim=(
            min(4.8e-4, bottom * 0.75),
            max(0.255, 1.08 * max(z["upper95"] for z in points)),
        ),
        xlabel=r"$N$",
    )
    weak = rates_legend(ax, handles[:2], "center right", (1.03, 0.72))
    ax.add_artist(weak)
    strong = rates_legend(ax, handles[2:], "center right", (1.03, 0.33))
    for legend in (weak, strong):
        for handle in legend.get_lines():
            handle.set_linestyle("-" if slopes else "none")
            handle.set_linewidth(1.1)


def figure2(rows, example, size_tables):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": (2.25, 1)}
    )
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.19, top=0.93, wspace=0.37)
    sizes = (8, 10, 12, 14) if example else (4, 6)
    small = inset_axes(a, (0.565, 0.33, 0.395, 0.38), (-1.25, 2.6), [0, 2])
    small.set_ylim(-0.035, 0.74)
    for n, shade in zip(sizes, np.linspace(0.37, 0.88, len(sizes))):
        for s, palette in (("te_h", "Blues"), ("te_i", "Oranges")):
            x, y, group = series(rows, s, n=n)
            color = mpl.colormaps[palette](shade)
            a.vlines(
                x,
                [z["lower95"] for z in group],
                [z["upper95"] for z in group],
                color=color,
                lw=0.7,
                alpha=0.55,
                zorder=1,
            )
            lines(a, x, y, color, sparse=n == 14)
            lines(
                small,
                (x - 0.168) * n ** (1 / 1.31),
                y,
                color,
                inset=True,
                sparse=n == 14,
            )
    critical(a, 0.168)
    a.axhline(11 / 16, color=".35", ls=(0, (3, 2)), lw=0.65, zorder=0)
    a.set(
        xlim=(-0.025, 0.525),
        ylim=(-0.023, 0.725),
        xticks=(0, 0.2, 0.4),
        yticks=(0, 0.2, 0.4, 0.6),
        xlabel=r"$r$",
    )
    label_pair(a, True)
    paper_size_panel(b, *size_tables)
    panel(a, "a", -0.19, 1.065)
    panel(b, "b", -0.32, 1.065)
    return fig


def figure3(rows, example):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.05, 4.9),
        gridspec_kw={"width_ratios": (1.85, 1), "hspace": 0.16, "wspace": 0.32},
    )
    fig.subplots_adjust(left=0.15, right=0.975, bottom=0.13, top=0.955)
    sizes = (32, 64, 128, 256, 512) if example else (6, 8)
    for row, (k, marker) in enumerate(((3, "^"), (4, "o"))):
        a, b = axes[row]
        top = 0.525 if k == 3 else 0.715
        small = inset_axes(a, (0.635, 0.39, 0.32, 0.34), (-3, 3), [-2.5, 0, 2.5])
        small.axvline(0, color=".52", lw=0.65, ls=(0, (3, 2)), zorder=0)
        small.set_ylim(-0.025, top)
        for n, shade in zip(sizes, np.linspace(0.38, 0.89, len(sizes))):
            for prefix, palette in (("h", "Blues"), ("i", "Oranges")):
                x, y, _ = series(rows, f"{prefix}{k}", n=n)
                color = mpl.colormaps[palette](shade)
                lines(a, x, y, color, marker)
                lines(small, (x - 0.16) * n ** (1 / 1.3), y, color, marker, True)
        critical(a, 0.16)
        a.set(
            xlim=(-0.02, 0.42),
            ylim=(-0.012, top),
            xticks=(0, 0.2, 0.4),
            yticks=(0, 0.15, 0.30, 0.45) if k == 3 else (0, 0.1, 0.2, 0.4, 0.6),
        )
        a.text(0.025, 0.83, f"$k={k}$", transform=a.transAxes, fontsize=12)
        label_pair(a, False)
        h = size_panel(
            b,
            rows,
            [
                (f"i{k}", 0.14, "#ff8126"),
                (f"i{k}", 0.15, "#ad4001"),
                (f"h{k}", 0.17, "#59a5d2"),
                (f"h{k}", 0.18, "#1262a4"),
            ],
            marker,
        )
        if h:
            b.add_artist(
                rates_legend(
                    b,
                    h[:2],
                    "upper right" if k == 3 else "center right",
                )
            )
            rates_legend(b, h[2:], "lower left")
        b.set(
            xlim=(5, 535) if example else (5.7, 8.3),
            ylim=(2e-5, 0.55) if k == 3 else (4e-5, 0.52),
            xticks=(32, 256, 512) if example else sizes,
        )
        if k == 4:
            for ax in (a, small, b):
                ax.axhline(0.1, color=".13", lw=0.9, ls=(0, (4, 2)), zorder=0)
            a.set_xlabel(r"$r$", labelpad=1)
        else:
            a.tick_params(labelbottom=False)
            b.tick_params(labelbottom=False)
            b.set_xlabel("")
        panel(a, ("a", "c")[row], -0.25, 1.02)
        panel(b, ("b", "d")[row], -0.23, 1.04)
    return fig


def figure4(rows, example):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.1, 3.35), gridspec_kw={"width_ratios": (2.18, 1)}
    )
    fig.subplots_adjust(left=0.125, right=0.98, bottom=0.19, top=0.96, wspace=0.29)
    sizes = (12, 14, 16, 18) if example else (4, 6)
    small = inset_axes(a, (0.475, 0.265, 0.42, 0.40), (-1.7, 2.8), [0, 2])
    small.set_ylim(-0.03, 0.84)
    hs = []
    for n, shade in zip(sizes, np.linspace(0.38, 0.93, len(sizes))):
        x, y, _ = series(rows, "pe_h", n=n)
        color = mpl.colormaps["OrRd"](shade)
        hs.append(lines(a, x, y, color, sparse=n == 18))
        lines(
            small, (x - 0.168) * n ** (1 / 1.31), y, color, inset=True, sparse=n == 18
        )
    a.legend(
        hs,
        [str(n) for n in sizes],
        title=r"$N$",
        loc="upper left",
        bbox_to_anchor=(0.012, 0.92),
        handlelength=0.85,
        handletextpad=0.25,
        labelspacing=0.12,
        borderaxespad=0.1,
        fontsize=10,
        title_fontsize=11,
    )
    a.set(
        xlim=(-0.005, 0.525),
        ylim=(-0.03, 0.84),
        xticks=(0, 0.2, 0.4),
        yticks=(0, 0.2, 0.4, 0.6, 0.8),
        xlabel=r"$r$",
        ylabel=r"$\langle\Delta^{(k)}\rangle$",
    )
    critical(a, 0.168)
    colors = mpl.colormaps["Greens"](np.linspace(0.35, 0.87, 4))
    h = size_panel(
        b, rows, [("pe_h", r, c) for r, c in zip((0.02, 0.1, 0.2, 0.3), colors)], "o"
    )
    if h:
        rates_legend(b, h, "center right", (0.99, 0.60))
    b.set(
        xticks=(12, 14, 16, 18) if example else sizes,
        xlim=(11.7, 18.3) if example else (3.7, 6.3),
        ylim=(0.0028, 1.05),
    )
    panel(a, "a", 0.02, 0.99)
    panel(b, "b", 0.035, 0.115)
    return fig


def plot_size_result(out, tables):
    """Render the separate size panel from the same observations as Figure 2."""
    with mpl.rc_context(STYLE):
        standalone, ax = plt.subplots(figsize=(3.5, 3.2))
        standalone.subplots_adjust(left=0.21, right=0.96, bottom=0.185, top=0.91)
        paper_size_panel(ax, tables[0], tables[1])
        panel(ax, "b", -0.23, 1.075)
        standalone.savefig(out / "figure2b.png", dpi=240)
        plt.close(standalone)


def plot(out, scale, records, shared, size_tables):
    out = Path(out)
    rows = results.summarize(records, scale, out, shared)
    plot_size_result(out, size_tables)
    with mpl.rc_context(STYLE):
        for build, name in (
            (figure2, "figure2.png"),
            (figure3, "result.png"),
            (figure4, "figure4.png"),
        ):
            if build is figure2:
                fig = figure2(rows, scale == "default", size_tables)
            else:
                fig = build(rows, scale == "default")
            fig.savefig(out / name, dpi=220)
            plt.close(fig)
