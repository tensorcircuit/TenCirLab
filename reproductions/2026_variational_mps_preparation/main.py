"""
Reproduction of "Large scale variational preparation of MPS with optimal depth
scaling in correlation length"
Link: https://arxiv.org/abs/2612.04521

Description:
This script reproduces Figure 2(a) and its inset, the brickwork depth needed to
prepare the bond-dimension-2 MPS family of tunable correlation length to global
error epsilon, using TenCirLab components.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tensorcircuit as tc

from tencirlab import brickwork_mps as bm
from tencirlab.unitary_lbfgs import unitary_lbfgs

tc.set_backend("jax")
jax.config.update("jax_enable_x64", True)

SCALES = {
    "test": {
        "n_sites": 20,
        "bond_dim": 4,
        "xis": [0.5, 1.0],
        "max_depth": 3,
        "window": 10,
        "max_iters": 20,
        "rel_tol": 1e-2,
        "min_error": 1e-10,
        "saturation": 0.9,
    },
    "default": {
        "n_sites": 100,
        "bond_dim": 16,
        "xis": [0.2, 0.5, 1.0, 2.0, 5.0],
        "max_depth": 16,
        "window": 100,
        "max_iters": 1000,
        "rel_tol": 1e-2,
        "min_error": 1e-10,
        "saturation": 0.9,
    },
    "paper": {
        "n_sites": 100,
        "bond_dim": 20,
        "xis": [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
        "max_depth": 30,
        "window": 1000,
        "max_iters": 100000,
        "rel_tol": 1e-3,
        "min_error": 1e-14,
        "saturation": 1.0,
    },
}
NEAR_IDENTITY = 1e-2


def tunable_mps(n_sites, corr_length):
    """Bond-dimension-2 family of Wolf et al. with xi = 1 / |ln((1 - g) / (1 + g))|."""
    g = np.tanh(1 / (2 * corr_length))
    bulk = np.zeros((2, 2, 2), complex)  # (left, physical, right)
    bulk[:, 0, :] = [[0, 0], [1, 1]]
    bulk[:, 1, :] = [[1, g], [0, 0]]
    tensors = np.broadcast_to(bulk, (n_sites, 2, 2, 2)).copy()
    tensors[0] = 0
    tensors[0, 0] = bulk.sum(0)  # open boundary vectors (1, 1) on both ends
    tensors[-1] = 0
    tensors[-1, :, :, 0] = bulk.sum(2)
    return bm.compress_mps(jnp.asarray(tensors), 2)


def prepare(
    corr_length,
    n_sites,
    bond_dim,
    max_depth,
    window,
    max_iters,
    rel_tol,
    min_error,
    saturation,
    seed=0,
):
    """
    Grow the circuit one layer at a time. A depth stops once the cost drops by
    less than rel_tol relative over a window of L-BFGS steps, or after max_iters.
    The sweep stops below min_error, or once a layer lowers the error by less than
    a factor saturation; saturation=1 never stops early.
    """
    target = tunable_mps(n_sites, corr_length)
    start = bm.product_mps(jnp.tile(jnp.array([1, 0], complex), (n_sites, 1)), bond_dim)
    wide = bm.product_mps(start[:, 0, :, 0], 2 * bond_dim)
    gates = bm.product_layer(bm.compress_mps(target, 1)[:, 0, :, 0])
    key = jax.random.PRNGKey(seed)
    history = []
    for depth in range(1, max_depth + 1):
        started = time.perf_counter()
        if depth > 1:
            key, sub = jax.random.split(key)
            h = jax.random.normal(sub, (1, n_sites // 2, 4, 4), complex)
            gates = jnp.concatenate(
                [
                    gates,
                    jax.scipy.linalg.expm(
                        NEAR_IDENTITY * (h - h.conj().swapaxes(-1, -2)) / 2
                    ),
                ]
            )
        init, step = unitary_lbfgs(
            lambda u: bm.brickwork_log_fidelity(u, start, target)
        )
        state, iters = init(gates), 0
        while iters < max_iters:
            previous = float(state.value)
            for _ in range(window):
                state = step(state)
            iters += window
            if previous - float(state.value) < rel_tol * previous:
                break
        gates = state.unitaries
        error = -np.expm1(-float(state.value))
        check = -np.expm1(-float(bm.brickwork_log_fidelity(gates, wide, target)))
        history.append(
            {
                "depth": depth,
                "error": error,
                "error_2chi": check,
                "iters": iters,
                "seconds": time.perf_counter() - started,
            }
        )
        print(
            f"xi={corr_length} tau={depth} eps={error:.3e} ({check:.3e} at 2chi) "
            f"iters={iters} {history[-1]['seconds']:.0f}s",
            flush=True,
        )
        if error < min_error or (
            depth > 2 and error > saturation * history[-2]["error"]
        ):
            break
    return history


def plot(data, path):
    fig, (ax, collapse) = plt.subplots(1, 2, figsize=(9, 4))
    colors = plt.get_cmap("Oranges")(np.linspace(0.35, 1, len(data["xis"])))
    for xi, rows, color in zip(data["xis"], data["runs"], colors):
        tau = np.array([r["depth"] for r in rows])
        eps = np.array([r["error"] for r in rows])
        ax.plot(eps, tau, "o-", ms=3, color=color, label=f"$\\xi={xi:g}$")
        collapse.plot(xi * eps, tau / xi, "o-", ms=3, color=color)
    for axes in (ax, collapse):
        axes.set_xscale("log")
        axes.invert_xaxis()
    ax.set(
        xlabel=r"$\epsilon$",
        ylabel=r"$\tau$",
        title=f"$N={data['n_sites']}$, $\\chi={data['bond_dim']}$",
    )
    collapse.set(
        xlabel=r"$\xi\epsilon$", ylabel=r"$\tau/\xi$", title="Collapse (paper inset)"
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="default", choices=SCALES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    p = dict(SCALES[args.scale])
    xis = p.pop("xis")

    tick = time.perf_counter()
    with ProcessPoolExecutor(len(xis), mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(prepare, xis, *[[p[k]] * len(xis) for k in p]))
    results = {
        "scale": args.scale,
        **p,
        "xis": xis,
        "runs": runs,
        "seconds": time.perf_counter() - tick,
    }
    (out / "depth_vs_error.json").write_text(json.dumps(results, indent=1))
    plot(results, out / "fig2a.png")
    print(f"total {results['seconds']:.0f}s")
