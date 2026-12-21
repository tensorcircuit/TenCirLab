# pylint: disable=line-too-long
"""
Reproduction of "Frame-based simulation of Lindblad dynamics via continuous-time Markov chains"
Link: https://arxiv.org/abs/2612.30780

Description:
This script reproduces Figure 2(a) using TenCirLab components.
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from figures import plot_response
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.pauli_jump import local_terms, sample_pauli_paths, sparse_pauli_at

SCALES = {
    "test": {"sites": 4, "paths": 8192, "time_points": 21, "batch": 512},
    "default": {"sites": 10000, "paths": 500000, "time_points": 51, "batch": 1024},
}
ALPHAS = (0.4, 0.6, 0.8, 1.0, 1.2)
GRAPH_SEED = 10
PATH_SEED = 22


def regular_edges(n_sites, rng):
    """Uniform simple 3-regular graph by rejection of stub matchings."""
    stubs = np.repeat(np.arange(n_sites, dtype=np.int32), 3)
    while True:
        proposed = np.sort(rng.permutation(stubs).reshape(-1, 2), axis=1)
        if np.all(proposed[:, 0] != proposed[:, 1]):
            edges = np.unique(proposed, axis=0)
            if len(edges) == len(proposed):
                return edges


def setup(n_sites):
    rng = np.random.default_rng(GRAPH_SEED)
    edges = regular_edges(n_sites, rng)
    couplings = rng.uniform(-1, 1, len(edges)).astype(np.float32)
    neighbors = np.full((n_sites + 1, 3), n_sites, dtype=np.int32)
    degrees = np.zeros(n_sites, dtype=np.int32)
    threshold = np.full(n_sites + 1, 2.0, dtype=np.float32)
    threshold[-1] = 0
    for (i, j), coupling in zip(edges, couplings):
        neighbors[i, degrees[i]] = j
        neighbors[j, degrees[j]] = i
        degrees[i] += 1
        degrees[j] += 1
        threshold[[i, j]] += 2 * abs(coupling)

    # The published edge has positive linear response. Draw a positive edge.
    bond = rng.choice(np.flatnonzero(couplings > 0))
    i, j = edges[bond]
    observable = sorted([(i, 2), *((k, 3) for k in neighbors[i] if k != j)])
    sites, codes = np.asarray(observable, dtype=np.int32).T
    return edges, couplings, neighbors, threshold, sites, codes, couplings[bond]


def graph_expectation(sites, codes, neighbors):
    """Evaluate a sparse word in a graph state, including its stabilizer sign."""
    sentinel = neighbors.shape[0] - 1
    has_x = (codes == 1) | (codes == 2)
    has_z = (codes == 2) | (codes == 3)
    adjacent = neighbors[sites]
    required_z = jnp.where(has_x[:, None], adjacent, sentinel).reshape(-1)
    parity = jnp.sort(jnp.concatenate([required_z, jnp.where(has_z, sites, sentinel)]))
    matches = jnp.all(parity[::2] == parity[1::2])
    adjacent_codes = sparse_pauli_at(sites, codes, adjacent)
    xx = has_x[:, None] & ((adjacent_codes == 1) | (adjacent_codes == 2))
    # The sign is i^number_of_Y times (-1)^edges_in_X_support.
    exponent = (jnp.sum(codes == 2) + jnp.sum(xx)) // 2
    return jnp.where(matches, 1 - 2 * (exponent % 2), 0)


def compute(sites, paths, time_points, batch):
    edges, couplings, neighbors, threshold, support, labels, edge_coupling = setup(
        sites
    )
    bonds = np.concatenate(
        [np.column_stack([np.arange(sites), np.full(sites, sites)]), edges]
    )
    codes = np.concatenate(
        [np.tile(np.asarray([1, 0]), (sites, 1)), np.full(edges.shape, 3)]
    )
    terms = local_terms(
        sites, bonds, codes, np.concatenate([np.ones(sites, np.float32), couplings])
    )
    times = jnp.linspace(0, 0.5, time_points)
    damping = jnp.asarray(ALPHAS, dtype=times.dtype)[:, None] * jnp.asarray(threshold)
    neighbors = jnp.asarray(neighbors)
    seed = jax.random.key(PATH_SEED)
    capacity = min(sites, 16)

    def run(keys, slots):
        padded_sites = jnp.asarray(
            np.pad(support, (0, slots - len(support)), constant_values=sites)
        )
        padded_labels = jnp.asarray(np.pad(labels, (0, slots - len(labels))))
        return sample_pauli_paths(
            keys,
            terms,
            padded_sites,
            padded_labels,
            damping,
            times,
            graph_expectation,
            neighbors,
        )

    @jax.jit
    def moments(samples, count):
        keep = jnp.arange(batch)[:, None, None] < count
        samples = jnp.where(keep, samples, 0)
        return jnp.stack((samples.sum(axis=0), (samples**2).sum(axis=0)))

    ids = jnp.arange(batch)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))
    warm, flags = run(keys(seed, ids), capacity)
    moments(warm, min(batch, paths)).block_until_ready()
    flags.block_until_ready()
    started = time.perf_counter()
    totals = np.zeros((2, time_points, len(ALPHAS)), dtype=np.float64)
    for offset in range(0, paths, batch):
        path_keys = keys(seed, ids + offset)
        samples, overflow = run(path_keys, capacity)
        while np.any(overflow):
            capacity = min(sites, 2 * capacity)
            samples, overflow = run(path_keys, capacity)
        totals += np.asarray(moments(samples, min(batch, paths - offset)))
    mean = totals[0] / paths
    sem = np.sqrt(np.maximum(totals[1] / paths - mean**2, 0) / (paths - 1))
    elapsed = time.perf_counter() - started
    print(f"Trajectory grid: {elapsed:.3f} s, {capacity} support slots")
    return {
        "times": np.asarray(times),
        "alphas": ALPHAS,
        "mean": mean,
        "sem": sem,
        "coupling": edge_coupling,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", default="default", choices=SCALES)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    results = compute(**SCALES[args.scale])
    np.savez(out / "figure2a.npz", **results)
    plot_response(out / "figure2a.png", results)


if __name__ == "__main__":
    main()
