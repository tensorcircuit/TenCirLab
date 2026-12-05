"""Draw the published experimental markers and regenerated thermal theory."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np

REFERENCE = Path(__file__).resolve().parent / "reference"
BLUE, BROWN = "#4d6987", "#a47940"
FILL = {"mixD": "#a1bce8", "standard": "#e6d5be"}
LINE = "#d9e4f6"


def reference(name):
    return np.genfromtxt(
        REFERENCE / (name + ".csv"),
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )


def measured(ax, records, axis):
    for model, color in (("mixD", BLUE), ("standard", BROWN)):
        rows = records[records["tilt"] == model]
        if axis == "spin" and model == "standard":
            # The published panel omits this workbook bin (SEM 0.6482).
            rows = rows[~np.isclose(np.abs(rows["spin"]), 0.485)]
        ax.errorbar(
            np.abs(rows[axis]),
            rows["mean"],
            yerr=rows["error"],
            xerr=rows["spinwidth"] if axis == "spin" else None,
            fmt="o",
            color=color,
            mfc=FILL[model],
            mew=0.8,
            ms=5.8,
            elinewidth=0.8,
            capsize=0,
            zorder=3,
        )


def distance_inset(ax):
    ax.add_patch(
        Rectangle((3.0, -0.26), 2.8, 0.10, facecolor="#e9ecf2", edgecolor="#555555")
    )
    sites = np.linspace(3.2, 5.6, 7)
    for level in (-0.235, -0.185):
        ax.plot(sites, np.full(7, level), ".", color="#999999", ms=2.5)
    ax.plot([4.0, 4.8], [-0.235, -0.185], "o", color="black", mfc="white", ms=5.5)
    ax.annotate(
        "", (4.85, -0.143), (3.95, -0.143), arrowprops={"arrowstyle": "<->", "lw": 0.8}
    )
    ax.text(4.4, -0.127, "$d$", ha="center")


def well(ax, y, color, label):
    x = np.linspace(-1.2, 1.2, 100)
    v = (x * x - 0.65) ** 2 + (0.17 * x if label == "MixD" else 0)
    ax.plot(
        1.3 + 0.35 * x,
        y + (0.11 if label == "MixD" else 0.16) * (v - v.min()),
        color=color,
        lw=1.1,
        clip_on=False,
    )
    ax.text(1.85, y + 0.005, label, color=color, fontsize=8.5)


def plot_results(data, out):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 10,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 3.8))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.83, wspace=0.37)
    for ax, label in ((left, "2a"), (right, "3a")):
        ax.axhline(0, color="#222222", lw=0.8)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="major", length=4, width=0.8)
        ax.tick_params(which="minor", length=2, width=0.6)
        ax.spines["top"].set_visible(False)
        ax.text(-0.20, 1.10, label, transform=ax.transAxes, weight="bold", fontsize=12)
    left.spines["right"].set_visible(False)
    i = np.flatnonzero(np.isclose(data["temperature"], 0.8)).item()
    y, err = data["spatial"][i], data["spatial_error"][i]
    theory = reference("figure2_theory")
    d = theory["distance"]
    left.plot(d, y, color=LINE, lw=3, clip_on=False)
    left.fill_between(d, y - err, y + err, color=LINE, alpha=0.5, clip_on=False)
    measured(left, reference("figure2_experiment"), "distance")
    left.set(
        xlim=(-0.5, 6.25),
        ylim=(-0.4, 0.23),
        xticks=[0, 2, 4, 6],
        yticks=[-0.4, -0.2, 0, 0.2],
        xlabel=r"Distance $|d|$ (sites)",
        ylabel=r"$g_{\mathrm{h}}^{(2)}(|d|,1)$",
    )
    left.set_yticks([-0.4, -0.2, 0, 0.2], ["−0.4", "−0.2", "0", "0.2"])
    distance_inset(left)
    well(left, 0.155, BLUE, "MixD")
    well(left, -0.355, BROWN, "Standard")
    x = data["spin"]
    rung, sem = data["spatial"][:, 0], data["spatial_error"][:, 0]
    right.plot(x, rung, color=LINE, lw=2.5)
    right.fill_between(x, rung - sem, rung + sem, color=LINE, alpha=0.5)
    measured(right, reference("figure3_experiment"), "spin")
    right.set(
        xlim=(0.2, 0.55),
        ylim=(-0.6, 0.6),
        xticks=[0.2, 0.3, 0.4, 0.5],
        xlabel=r"Singlet strength $|C(0,1)|$",
        ylabel=r"$g_{\mathrm{h}}^{(2)}(0,1)$",
    )
    right.set_yticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    for height, name, color in ((0.87, "MixD", BLUE), (0.78, "Standard", BROWN)):
        right.text(
            0.08, height, name, color=color, transform=right.transAxes, fontsize=8.5
        )
    twin = right.twiny()
    twin.set_xlim(right.get_xlim())
    ticks = [1.2, 1.0, 0.8, 0.7, 0.6]
    twin.set_xticks(
        np.interp(ticks, data["temperature"][::-1], x[::-1]),
        [f"{v:.1f}" for v in ticks],
    )
    twin.set_xlabel(r"Temperature ($J_{\perp}$)", color=BLUE, labelpad=6)
    twin.tick_params(axis="x", colors=BLUE, direction="in", length=4)
    twin.spines["top"].set_color(BLUE)
    twin.spines[["left", "right", "bottom"]].set_visible(False)
    fig.text(
        0.5,
        0.055,
        "Lines   TenCirLab thermal MPS      Circles   Hirthe et al. (2023), experiment",
        ha="center",
        fontsize=8,
        color="#444444",
    )
    fig.savefig(out / "result.png", dpi=300)
    plt.close(fig)
    diff = y - theory["g2"]
    comparison = {
        "distance": d.tolist(),
        "calculated": y.tolist(),
        "paper": theory["g2"].tolist(),
        "mc_sem": err.tolist(),
        "paper_sem": theory["error"].tolist(),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "max_abs": float(np.max(np.abs(diff))),
    }
    readings = reference("figure3_theory_readings")
    readings = readings[(readings["spin"] >= x.min()) & (readings["spin"] <= x.max())]
    calculated = np.interp(readings["spin"], x, rung)
    comparison["figure3"] = {
        "spin": readings["spin"].tolist(),
        "calculated": calculated.tolist(),
        "paper": readings["rung"].tolist(),
        "graphical_tolerance": readings["half_linewidth"].tolist(),
    }
    (out / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf8"
    )
