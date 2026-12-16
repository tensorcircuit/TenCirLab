"""Figure 5 curves in the published panel order and axis conventions."""

import matplotlib.pyplot as plt


def plot(results, path):
    with plt.rc_context({"font.family": "serif", "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.25), layout="constrained")
        for i, (ax, size) in enumerate(zip(axes, (1, 4))):
            factor = 1 if size == 1 else 4
            time = results[f"{size}_times"] / factor
            for name, color, style in (
                ("standard", "tab:blue", "-"),
                ("blurred", "tab:orange" if size == 1 else "tab:green", "-"),
                ("exact", "black", "--"),
            ):
                ax.plot(
                    time,
                    results[f"{size}_{name}"],
                    style,
                    color=color,
                    lw=1.1,
                    label=name.capitalize(),
                )
            ax.text(-0.24, 1.02, "(a)" if i == 0 else "(b)", transform=ax.transAxes)
            ax.set(xlabel="Time (t)", xlim=(0, time[-1]))
            if size == 1:
                ax.set(ylabel=r"$\langle Z\rangle$", ylim=(-1.08, 0.84))
            else:
                correlation = (
                    r"$\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle_{\mathrm{vert}}$"
                )
                ax.set(ylabel=correlation, ylim=(-0.51, 0.5))
            ax.legend(loc="upper left", frameon=False)
        fig.savefig(path, dpi=180)
        plt.close(fig)
