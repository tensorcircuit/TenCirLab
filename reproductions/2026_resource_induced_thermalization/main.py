#!/usr/bin/env python3
"""
Reproduction of "Replica theory of quantum resource-induced
deep thermalization transitions"
Link: https://arxiv.org/abs/2612.33871

Description:
This script reproduces Figure 10 using TenCirLab components.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import figure10
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.clifford import conjugate_pauli_product, sample_clifford
from tencirlab.projected_ensembles import sample_pauli_choi_projections
from tencirlab.scaling import neighbor_collapse

SCALES = {
    "test": (range(6, 9), 8, 16, 41),
    "default": (range(6, 13), 2048, 128, 401),
}
KEEP = 2


@partial(jax.jit, static_argnames=("size", "active", "shots"))
def run_point(key, size, active, cliffords, shots):
    """Average independent Clifford means, each over a Born-sampled ensemble."""
    factor = jnp.array([1, 1j, 1j], dtype=jnp.complex64) / np.sqrt(np.float32(3))
    factors = jnp.tile(factor, (active, 1))
    angles = jnp.full(size - KEEP, jnp.pi / 2, dtype=jnp.float32)

    def one_clifford(i):
        clifford_key, outcome_key = jax.random.split(jax.random.fold_in(key, i))
        images, signs = sample_clifford(clifford_key, size)
        words, coeff = conjugate_pauli_product(images, signs, factors)
        states = sample_pauli_choi_projections(
            outcome_key, words, coeff, angles, size, KEEP, shots
        )
        return jax.vmap(tc.quantum.stabilizer_renyi_entropy)(states).mean() * jnp.log(2)

    return jax.lax.map(one_clifford, cliffords, batch_size=4)


@jax.jit
def collapse_grid(sizes, fractions, entropy, critical, exponent):
    def cost(kc, nu):
        return neighbor_collapse((fractions - kc) * sizes ** (1 / nu), entropy)

    return jax.vmap(jax.vmap(cost, in_axes=(0, None)), in_axes=(None, 0))(
        critical, exponent
    )


def sweep(sizes, n_cliffords, shots):
    master_key = jax.random.key(20261222)
    cliffords = jnp.arange(n_cliffords)
    rows = []
    warmup, elapsed = 0, 0
    for size in sizes:
        for active in range(size + 1):
            key = jax.random.fold_in(jax.random.fold_in(master_key, size), active)
            start = perf_counter()
            kernel = run_point.lower(key, size, active, cliffords, shots).compile()
            kernel(key, cliffords).block_until_ready()
            warmup += perf_counter() - start
            start = perf_counter()
            samples = np.asarray(kernel(key, cliffords).block_until_ready())
            seconds = perf_counter() - start
            elapsed += seconds
            memory = kernel.memory_analysis()
            workspace = (
                memory.temp_size_in_bytes
                + memory.argument_size_in_bytes
                + memory.output_size_in_bytes
            ) / 2**20
            rows.append(
                (
                    size,
                    active / size,
                    samples.mean(),
                    samples.std(ddof=1) / np.sqrt(n_cliffords),
                    seconds,
                    workspace,
                )
            )
        size_time = sum(row[4] for row in rows if row[0] == size)
        print(f"N={size} synchronized sweep: {size_time:.2f} s", flush=True)
    print(
        f"Synchronized sweep: {elapsed:.2f} s, compilation and warm-up: {warmup:.2f} s"
    )
    return np.array(rows).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    tc.set_backend("jax")
    jax.config.update("jax_enable_x64", True)
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    sizes, cliffords, shots, grid = SCALES[args.scale]
    size, kappa, magic, stderr, _, memory = sweep(sizes, cliffords, shots)
    window = (kappa >= 0.45) & (kappa <= 0.80)
    critical = np.linspace(0.45, 0.70, grid)
    exponent = np.linspace(0.25, 2.0, grid)
    cost = np.asarray(
        collapse_grid(size[window], kappa[window], magic[window], critical, exponent)
    )
    row, col = divmod(int(cost.argmin()), cost.shape[1])
    print(
        f"Minimum collapse cost at kappa_c={critical[col]:.4f}, nu={exponent[row]:.4f}"
    )
    data = {
        "size": size,
        "kappa": kappa,
        "magic": magic,
        "stderr": stderr,
        "critical": critical,
        "exponent": exponent,
        "cost": cost,
        "cliffords": cliffords,
        "shots": shots,
    }
    np.savez_compressed(out / "figure10.npz", **data)
    figure10(data, out / "figure10.png")
    print(f"Largest-point compiled storage: {memory.max():.2f} MiB")


if __name__ == "__main__":
    main()
