"""Central magnetization panels for the open-square critical quench."""

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ASOC = {256: "#e7a212", 512: "#80ad30", 1024: "#009cbb", 2048: "#2858bd"}
TEN_CIR = ("#686868", "#ab4a22", "#633684")
TENSOR_NETWORKS = (
    ("SU_D32", "PEPS 32", "#63ac94", "^", "--", True),
    ("SU_D48", "PEPS 48", "#138362", "^", "--", False),
    ("PEPO_thermal_D32", "PEPO 32", "#d47f99", "s", ":", True),
    ("PEPO_thermal_D64", "PEPO 64", "#aa3f62", "s", ":", False),
    ("split_SU48_PEPO32", "PEPS+PEPO", "#c46a0a", "D", "-", True),
)
COMPARISONS = (
    ("SPD", "#383c4a", "s", ":"),
    ("NTU", "#b02962", "o", "--"),
    ("NQS", "#2372b1", "D", "-."),
    ("Cluster IF-BP", "#b56400", "x", ""),
    ("TTN+Pauli", "#5843a0", "^", "-"),
)


def _series(path, *, split_kind=False):
    values = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["series"], row["kind"]) if split_kind else row["series"]
            values[key][float(row["Jt"])] = float(row["value"])
    return {name: np.array(sorted(data.items())).T for name, data in values.items()}


def _network_curves(axis, early, data):
    for key, label, color, marker, style, filled in TENSOR_NETWORKS:
        t, y = data[key]
        sel = np.isclose(t / 0.16, np.rint(t / 0.16))
        spec = {
            "color": color,
            "marker": marker,
            "linestyle": style,
            "markerfacecolor": color if filled else "none",
            "markersize": 4,
            "linewidth": 0.8,
        }
        axis.plot(t[sel], y[sel], label=label, **spec)
        if key == "SU_D48":
            early.plot(t, y, **spec, alpha=0.8)


def _comparison_curves(axis, data):
    for label, color, marker, style in COMPARISONS:
        if style:
            axis.plot(*data[label, "line"], color=color, ls=style, lw=0.8)
        axis.plot(
            *data[label, "marker"],
            color=color,
            marker=marker,
            ls="none",
            mfc="none",
            ms=3.5,
            label=label,
        )


def plot_figure(out, reference):
    """Plot measured ASOC alongside published references when available."""
    with np.load(out / "magnetization.npz") as run:
        size = int(run["size"])
        time, bonds, values = (run[k] for k in ("time", "bond", "magnetization"))
    fig, (axis, early) = plt.subplots(
        2, 1, figsize=(5.6, 6.2), gridspec_kw={"height_ratios": [1.8, 1.0]}
    )
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.1, top=0.82, hspace=0.55)
    lower = min(0.78, values.min() - 0.008)
    late_bottom = (0.888 - lower) / (1.005 - lower)
    late = axis.inset_axes([0.41, late_bottom, 0.55, 0.95 - late_bottom])
    has_reference = size == 11 and (reference / "asoc_11x11.csv").exists()
    if has_reference:
        data = _series(reference / "asoc_11x11.csv")
        for bond, color in ASOC.items():
            t, y = data[str(bond)]
            select = np.isclose(t / 0.16, np.rint(t / 0.16))
            label = rf"Paper $\chi={bond}$"
            axis.plot(
                t[select], y[select], "o-", color=color, ms=2.7, lw=0.85, label=label
            )
            if bond >= 512:
                late.plot(t, y, "o-", color=color, ms=2.4, lw=0.85)
            if bond == 1024:
                early.plot(t, y, "o-", color=color, ms=2.4, lw=0.85)
        _network_curves(axis, early, _series(reference / "tn_11x11.csv"))
        _comparison_curves(
            early, _series(reference / "fig2b_digitized.csv", split_kind=True)
        )
        early.legend(
            ncol=5,
            fontsize=7,
            loc="lower center",
            bbox_to_anchor=(0.54, 1.01),
            frameon=False,
            columnspacing=0.8,
            handletextpad=0.25,
        )

    for color, bond, curve in zip(TEN_CIR, bonds, values):
        spec = {
            "color": color,
            "marker": "o",
            "ls": "-",
            "ms": 3.8,
            "mfc": "white",
            "lw": 1.1,
        }
        axis.plot(time, curve, label=rf"Run $\chi={bond}$", **spec)
        early.plot(time, curve, **spec)
        late.plot(time, curve, **spec)

    for panel, label in ((axis, "(a)"), (early, "(b)")):
        panel.set_title(label, loc="left", fontsize=10, pad=3)
        panel.set_ylabel(r"$\langle X_c\rangle$")
        panel.tick_params(direction="in")
    axis.legend(
        ncol=4,
        fontsize=7.8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.035),
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    axis.set(xlim=(0, 5.05), ylim=(lower, 1.005))
    early.set(xlim=(0, 1.5), ylim=(0.79, 0.87), xlabel=r"$Jt$")
    early.set_xticks(np.arange(6) * 0.3)
    early.set_yticks(np.arange(5) * 0.02 + 0.79)
    if has_reference:
        late.set(xlim=(3, 5.05), ylim=(0.82, 0.86))
        late.set_xticks([3, 3.5, 4, 4.5, 5])
        late.set_yticks([0.82, 0.84, 0.86])
        late.tick_params(direction="in", labelsize=7)
    else:
        late.remove()
    fig.savefig(out / "fig2.png", dpi=190)
    plt.close(fig)
