"""
Reproduction of "An Efficient Classical Algorithm for Computing Magic in
Weighted Hypergraph States, with Applications to T-Count Estimation"
Link: https://arxiv.org/abs/2612.38655

Description:
This script reproduces Figure 5 using TenCirLab components.
"""

import argparse
from math import comb
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from figures import figure5
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.magic import symmetric_stabilizer_renyi_entropy

SCALES = {
    "test": (6, 24),
    "default": (20, 300),
}
PHASE_BATCH = 12


def dicke_coefficients(phase, edge_counts, weights):
    """Dicke amplitudes of complete uniform weighted hypergraphs."""
    return weights * jnp.exp(1j * phase * edge_counts)


@jax.jit
def phase_maxima(phases, edge_counts, weights):
    """Peak entropy for each uniformity at fixed system size."""

    def for_uniformity(counts):
        def entropy(phase):
            return symmetric_stabilizer_renyi_entropy(
                dicke_coefficients(phase, counts, weights)
            )

        return jax.lax.map(entropy, phases, batch_size=PHASE_BATCH).max()

    return jax.lax.map(for_uniformity, edge_counts)


def sweep(n_max, n_phases):
    phases = jnp.linspace(0.0, 2 * jnp.pi, n_phases)
    sizes = np.arange(2, n_max + 1)
    peaks = np.full((len(sizes), len(sizes)), np.nan)
    run_time = 0.0
    for n in sizes:
        counts = jnp.array(
            [[comb(w, k) for w in range(n + 1)] for k in range(2, n + 1)]
        )
        weights = jnp.sqrt(jnp.array([comb(n, w) / 2**n for w in range(n + 1)]))
        kernel = phase_maxima.lower(phases, counts, weights).compile()
        kernel(phases, counts, weights).block_until_ready()
        start = perf_counter()
        row = np.asarray(kernel(phases, counts, weights).block_until_ready())
        elapsed = perf_counter() - start
        run_time += elapsed
        peaks[n - 2, : n - 1] = row
        memory = kernel.memory_analysis()
        workspace = memory.temp_size_in_bytes + memory.argument_size_in_bytes
        workspace += memory.output_size_in_bytes
        print(f"n={n:2}: {elapsed:.4f} s, {workspace / 2**20:.2f} MiB compiled arrays")
    print(f"Total synchronized sweep: {run_time:.3f} s")
    return sizes, peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    sizes, peaks = sweep(*SCALES[args.scale])
    np.savez(out / "figure5.npz", sizes=sizes, peak_entropy=peaks)
    figure5(sizes, peaks, out / "figure5.png")


if __name__ == "__main__":
    main()
