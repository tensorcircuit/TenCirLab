# pylint: disable=line-too-long
"""
Reproduction of "Statistical mechanics of quantum resources in doped Clifford matchgate circuits"
Link: https://arxiv.org/abs/2612.28837

Description:
This script reproduces Figure 3 using TenCirLab components.
"""

import argparse
from functools import partial
from itertools import permutations
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from figures import plot_figure

from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.iqp import gf2_rank
from tencirlab.majorana_stabilizers import (
    bilinear_stabilizer_count,
    clifford_matchgate_layer,
    vacuum_colors,
)

SCALES = {
    "test": {"sizes": (16, 24), "beta_size": 24, "depth": 48, "samples": 8, "batch": 4},
    "default": {
        "sizes": (50, 100, 200, 400, 600),
        "beta_size": 200,
        "depth": 6400,
        "samples": 400,
        "batch": 16,
    },
}
BETAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
PERMUTATIONS = jnp.array(list(permutations(range(4))), dtype=jnp.int32)


@partial(jax.jit, static_argnames=("include_deficit",))
def trajectories(initial, keys, rate, checkpoints, include_deficit):
    def run(key):
        def advance(t, colors):
            permutation_key, swap_key = jax.random.split(jax.random.fold_in(key, t))
            gates = initial.shape[0] // 4
            draws = jax.random.randint(permutation_key, (gates,), 0, 24)
            order = PERMUTATIONS[draws]
            swaps = jax.random.bernoulli(swap_key, rate, (gates,))
            return jax.lax.cond(
                t % 2 == 0,
                lambda: clifford_matchgate_layer(colors, order, swaps),
                lambda: clifford_matchgate_layer(colors, order[:-1], swaps[:-1], 1),
            )

        def read(carry, target):
            start, colors = carry
            colors = jax.lax.fori_loop(start, target, advance, colors)
            antiflatness = initial.shape[0] // 2 - bilinear_stabilizer_count(colors)
            observables = (antiflatness,)
            if include_deficit:
                observables += (colors[::2] ^ colors[1::2],)
            return (target, colors), observables

        return jax.lax.scan(read, (0, initial), checkpoints)[1]

    return jax.vmap(run)(keys)


def participation_deficits(packed):
    """Apply the existing host GF(2) rank to each checkpoint's on-site colors."""
    n = packed.shape[-2]
    matrices = packed.reshape(-1, n, packed.shape[-1])
    deficits = []
    for matrix in matrices:
        bits = np.unpackbits(
            matrix.astype("<u4", copy=False).view(np.uint8), axis=1, bitorder="little"
        )
        deficits.append(n - gf2_rank(bits))
    return np.asarray(deficits).reshape(packed.shape[:2])


def sample(n, rate, times, samples, batch, key, include_deficit):
    initial = vacuum_colors(n)
    checkpoints = jnp.asarray(times, dtype=jnp.int32)
    device_rate = jnp.asarray(rate, dtype=jnp.float32)
    keys = jax.random.split(key, samples).reshape(-1, batch)
    antiflatness_sum = np.zeros(times.size, dtype=np.float64)
    deficit_sum = np.zeros_like(antiflatness_sum)
    first_batch = trajectories(
        initial, keys[0], device_rate, checkpoints, include_deficit
    )
    jax.block_until_ready(first_batch)
    start = perf_counter()
    for batch_keys in keys:
        result = trajectories(
            initial, batch_keys, device_rate, checkpoints, include_deficit
        )
        jax.block_until_ready(result)
        antiflatness_sum += np.asarray(result[0]).sum(axis=0)
        if include_deficit:
            deficit_sum += participation_deficits(np.asarray(result[1])).sum(axis=0)
    elapsed = perf_counter() - start
    memory = (
        trajectories.lower(initial, keys[0], device_rate, checkpoints, include_deficit)
        .compile()
        .memory_analysis()
    )
    peak_bytes = memory.temp_size_in_bytes + memory.output_size_in_bytes
    peak_bytes += memory.argument_size_in_bytes
    print(
        f"N={n}, q={rate:.5g}, t={times[-1]}: {elapsed:.3f} s, {peak_bytes} JAX bytes"
    )
    return antiflatness_sum / (n * samples), deficit_sum / samples


def mean_field(rate, depth):
    rho = np.zeros(depth + 1)
    for t in range(1, depth):
        previous = rho[t]
        correction = 3 * (2 - previous) / (4 * np.sqrt(np.pi * t))
        rho[t + 1] = previous + 2 * rate * (1 - previous) * (1 - correction)
    return rho


def simulate(sizes, beta_size, depth, samples, batch):
    keys = iter(jax.random.split(jax.random.key(261228837), len(sizes) + len(BETAS)))
    data = {
        "sizes": np.asarray(sizes),
        "betas": np.asarray(BETAS),
        "beta_size": np.asarray(beta_size),
        "samples": np.asarray(samples),
    }
    for n in sizes:
        times = np.unique(np.rint(np.linspace(0, 4 * n, 41)).astype(int))
        density, _ = sample(n, 1 / n, times, samples, batch, next(keys), False)
        data[f"times_{n}"] = times
        data[f"density_{n}"] = density
        data[f"theory_{n}"] = mean_field(1 / n, times[-1])
    times = np.unique(np.rint(np.geomspace(1, depth, 58)).astype(int))
    densities, deficits, theory, crossover = [], [], [], []
    for beta in BETAS:
        rate = beta_size ** (-beta)
        density, deficit = sample(
            beta_size, rate, times, samples, batch, next(keys), True
        )
        densities.append(density)
        deficits.append(deficit)
        theory.append(mean_field(rate, depth))
        crossover.append((2 - beta) * np.log(beta_size) / (4 * rate))
    data.update(
        times_beta=times,
        density_beta=np.asarray(densities),
        deficit_beta=np.asarray(deficits),
        theory_beta=np.asarray(theory),
        crossover=np.asarray(crossover),
        parity_plateau=np.asarray(1 + sum(1 / (2**j + 1) for j in range(1, beta_size))),
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    data = simulate(**SCALES[args.scale])
    np.savez_compressed(out / "figure3.npz", **data)
    plot_figure(data, out / "figure3.png")


if __name__ == "__main__":
    main()
