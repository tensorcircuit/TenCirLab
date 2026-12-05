"""
Reproduction of "Deep Thermalization under Charge-Conserving Quantum Dynamics"
Link: https://arxiv.org/abs/2408.15325

Description:
This script reproduces Figures 10 and 11 using TenCirLab projected ensembles.
"""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import plot_dynamics, plot_sweep  # pylint: disable=no-name-in-module
from tencirlab import projected_ensembles as pe
from tencirlab.random_circuits import brickwork_layer, charge_haar_gates

DEPTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 112, 128)
SCALES = {
    "test": {
        "circuit": (6, 8),
        "draws": 3,
        "depths": (1, 2, 4, 8, 12, 16),
        "sweep": (6, 8),
        "angles": 3,
        "states": 2,
    },
    "default": {
        "circuit": (8, 10, 12, 14),
        "draws": 128,
        "depths": DEPTHS,
        "sweep": (10, 12, 14, 16, 18, 20),
        "angles": 11,
        "states": 4,
    },
    "paper": {
        "circuit": tuple(range(8, 25, 2)),
        "draws": 128,
        "depths": tuple(range(1, 601)),
        "sweep": (10, 12, 14, 16, 18, 20),
        "angles": 11,
        "states": 4,
    },
}


def distance(state, angle, diagonal):
    residual = pe.rotated_bath_moment(state, angle, 2) - jnp.diag(diagonal)
    return jnp.abs(jnp.linalg.eigvalsh(residual)).sum() / 2


@partial(jax.jit, static_argnames=("n", "depths"))
def dynamics(key, n, depths):
    """Measure after complete brickwork periods, each with odd bonds then even."""
    angle = jnp.pi / 4
    weights = jax.nn.one_hot(n // 2, n + 1, dtype=jnp.float64)
    diagonal = pe.charge_scrooge_spectrum(weights, angle, 2)
    neel = jax.nn.one_hot((2**n - 1) // 3, 2**n, dtype=jnp.complex128)
    gates = charge_haar_gates(key, (depths[-1], 2, n // 2), neel.dtype)
    times = jnp.array(depths)

    def period(carry, step):
        state, values, cursor = carry
        t, bonds = step
        state = brickwork_layer(state, bonds[0], 1)
        state = brickwork_layer(state, bonds[1], 0)
        record = t + 1 == times[cursor]
        values = jax.lax.cond(
            record,
            lambda: values.at[cursor].set(distance(state, angle, diagonal)),
            lambda: values,
        )
        return (state, values, cursor + record), None

    initial = (neel, jnp.zeros(len(depths)), 0)
    return jax.lax.scan(period, initial, (jnp.arange(depths[-1]), gates))[0][1]


@partial(jax.jit, static_argnames=("n", "draws"))
def angle_grid(key, n, angles, draws):
    """Use the same state for every output angle within a realization."""
    labels = jax.lax.population_count(jnp.arange(2**n, dtype=jnp.uint32))
    keys = jax.random.split(key, (len(angles), draws))

    def input_angle(args):
        theta_in, state_keys = args
        weights = pe.rotated_string_charges(n, n // 2, theta_in)
        targets = jax.vmap(lambda a: pe.charge_scrooge_spectrum(weights, a, 2))(angles)

        def measure(k):
            state = pe.sector_haar_state(k, labels, weights)
            return jax.lax.map(lambda pair: distance(state, *pair), (angles, targets))

        return jax.lax.map(measure, state_keys)

    return jax.lax.map(input_angle, (angles, keys)).swapaxes(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    published = Path(__file__).resolve().parent / "outputs"
    out = args.out or published
    if args.scale != "default" and out.resolve().is_relative_to(published):
        parser.error(f"--scale {args.scale} requires --out DIR outside outputs/")
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    s = SCALES[args.scale]
    angles = jnp.linspace(0, jnp.pi / 2, s["angles"])
    key = jax.random.key(240815325)
    sweep, traces = [], []
    for n in s["sweep"]:
        start = perf_counter()
        sample = angle_grid(
            jax.random.fold_in(key, 11 * 100 + n), n, angles, s["states"]
        )
        sweep.append(np.asarray(sample.block_until_ready()))
        print(
            f"Fig. 11 N={n}: mean {sweep[-1].mean():.7f} "
            f"({perf_counter() - start:.2f} s)",
            flush=True,
        )
    for n in s["circuit"]:
        start = perf_counter()
        keys = jax.random.split(jax.random.fold_in(key, 10 * 100 + n), s["draws"])
        sample = jax.lax.map(partial(dynamics, n=n, depths=s["depths"]), keys)
        traces.append(np.asarray(sample.block_until_ready()))
        print(
            f"Fig. 10 N={n}: plateau {traces[-1][:, -3:].mean():.7f} "
            f"({perf_counter() - start:.2f} s)",
            flush=True,
        )
    sweep, traces = np.stack(sweep), np.stack(traces)
    np.savez_compressed(
        out / "distances.npz",
        sweep=sweep,
        dynamics=traces,
        angles=angles,
        sweep_sizes=s["sweep"],
        depths=s["depths"],
        circuit_sizes=s["circuit"],
    )
    plot_sweep(out / "result.png", s["sweep"], angles, sweep)
    plot_dynamics(out / "dynamics.png", s["circuit"], s["depths"], traces)


if __name__ == "__main__":
    main()
