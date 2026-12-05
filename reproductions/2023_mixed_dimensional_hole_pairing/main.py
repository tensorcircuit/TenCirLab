"""
Reproduction of "Magnetically mediated hole pairing in fermionic ladders
of ultracold atoms"
Link: https://arxiv.org/abs/2203.10027

Description:
This script reproduces the mixed-dimensional theory in Figures 2(a) and 3(a).
"""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from ladder import HOLE_WEIGHTS, ladder_terms, observables, sample_block
from figures import plot_results  # pylint: disable=no-name-in-module
from tencirlab import thermal_mps

HERE = Path(__file__).resolve().parent
TEMPERATURE = (1.4, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5)
# Bond dimension, time step, temperatures, block count, batches per block, batch size.
SCALES = {
    "test": (9, 0.12, (1.2, 0.8, 0.6), 8, 4, 512),
    "default": (128, 0.025, TEMPERATURE, 20, 50, 1000),
}


def simulate(scale):
    chi, dt, temperatures, blocks, batches, batch_size = SCALES[scale]
    bonds, terms = ladder_terms(7)
    advance = thermal_mps.thermal_step(bonds, terms, jnp.array([0, 1, 1]), chi)
    state = thermal_mps.infinite_temperature(14, 3, chi)
    key = jax.random.key(220310027)
    completed = 0
    means, errors, accepted = [], [], []
    for i, temperature in enumerate(temperatures):
        start = perf_counter()
        target = 0.5 / temperature
        steps = int(np.floor(target / dt + 1e-12))
        for _ in range(steps - completed):
            state = advance(state, dt)
        completed = steps
        remainder = target - completed * dt
        measured = advance(state, remainder) if remainder > 1e-12 else state
        jax.block_until_ready(measured)
        cool_time = perf_counter() - start
        results = [
            jax.device_get(sample_block(measured, k, batches, batch_size))
            for k in jax.random.split(jax.random.fold_in(key, i), blocks)
        ]
        charge, spin = (np.stack(group) for group in zip(*results))
        means.append(observables(charge.sum(axis=0), spin.sum(axis=0)))
        estimates = [observables(c, s) for c, s in results]
        errors.append(np.std(estimates, axis=0, ddof=1) / np.sqrt(blocks))
        accepted.append([charge[:, :, 0].sum(), spin[:, :, 0].sum()])
        print(
            f"T={temperature:g}  rung={means[-1][0]:.5f}  spin={means[-1][-1]:.5f}  "
            f"cool={cool_time:.2f}s sample={perf_counter()-start-cool_time:.2f}s",
            flush=True,
        )
    means, errors = np.stack(means), np.stack(errors)
    return {
        "temperature": temperatures,
        "spatial": means[:, :-1],
        "spatial_error": errors[:, :-1],
        "spin": means[:, -1],
        "spin_error": errors[:, -1],
        "accepted": np.array(accepted, dtype=int),
        "hole_weights": HOLE_WEIGHTS,
        "bond_dimension": chi,
        "time_step": dt,
        "shots": blocks * batches * batch_size,
        "blocks": blocks,
        "seed": 220310027,
        "chemical_potential": 0.3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    published = HERE / "outputs"
    out = args.out or (published if args.scale == "default" else HERE / "test_output")
    if args.scale != "default" and out.resolve().is_relative_to(published):
        parser.error("Choose a test destination outside outputs/")
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    data = simulate(args.scale)
    np.savez_compressed(out / "summary.npz", **data)
    plot_results(data, out)  # pylint: disable=no-value-for-parameter


if __name__ == "__main__":
    main()
