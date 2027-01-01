"""
Reproduction of "Power law of SU(2) symmetry restoration set by the initial state"
Link: https://arxiv.org/abs/2612.49408

Description:
This script reproduces Figure S1 using TenCirLab components.
"""

import argparse
from functools import partial
from itertools import combinations
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import plot_crossing

from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.entanglement import collective_su2_twirl
from tencirlab.random_circuits import swap_brickwork

SCALES = {
    "test": {
        "sites": 12,
        "layers": 4,
        "circuits": 8,
        "swap_batch": 1024,
        "swap_batches": 4,
    },
    "default": {
        "sites": 20,
        "layers": 12,
        "circuits": 200,
        "swap_batch": 16384,
        "swap_batches": 64,
    },
}
BLOCK = (1, 2, 3, 4, 5, 6)
CLUSTER = 4


def cluster_states():
    weight = jax.lax.population_count(jnp.arange(1 << CLUSTER, dtype=jnp.uint32))
    dicke = (weight == 2) / jnp.sqrt(6.0)
    tetrahedral = (weight == 0) / jnp.sqrt(3.0)
    tetrahedral += (weight == 3) / jnp.sqrt(6.0)
    return jnp.stack([dicke, tetrahedral]).astype(jnp.complex64)


def block_rho(state):
    return tc.quantum.reduced_density_matrix(
        state, subsystem_to_keep=BLOCK, normalize=False
    )


def asymmetry(rho):
    return tc.quantum.renyi_entropy(
        collective_su2_twirl(rho)
    ) - tc.quantum.renyi_entropy(rho)


def exchange_layer(state, angles, start):
    sites = 2 * len(angles)
    circuit = tc.Circuit(sites, inputs=state)
    swap = tc.gates.swap().tensor.reshape(4, 4)  # pylint: disable=no-member
    for bond, angle in enumerate(angles):
        left = 2 * bond + start
        # pylint: disable-next=no-member
        circuit.exp1(left, (left + 1) % sites, unitary=swap, theta=angle / 2)
    return circuit.state()


def circuit_history(state, angles):
    def period(current, pair):
        odd = exchange_layer(current, pair[0], 1)
        even = exchange_layer(odd, pair[1], 0)
        return even, jnp.stack([asymmetry(block_rho(odd)), asymmetry(block_rho(even))])

    _, values = jax.lax.scan(period, state, angles.reshape(-1, 2, angles.shape[-1]))
    return jnp.concatenate([asymmetry(block_rho(state))[None], values.ravel()])


single_batch = jax.jit(jax.vmap(circuit_history, in_axes=(None, 0)))


def block_partitions():
    partitions = [(0,)]
    for _ in BLOCK[1:]:
        partitions = [
            (*labels, group)
            for labels in partitions
            for group in range(max(labels) + 2)
            if labels.count(group) < CLUSTER
        ]
    return np.array(partitions)


def signature(labels):
    """One bit per pair of block sites whose ancestors share a cluster."""
    left, right = np.array(list(combinations(range(len(BLOCK)), 2))).T
    equal = labels[..., left] == labels[..., right]
    return equal @ (1 << jnp.arange(len(left), dtype=jnp.int32))


def partition_density_matrices(states, partitions):
    dim = 1 << len(BLOCK)
    bits = (np.arange(dim)[:, None] >> np.arange(len(BLOCK) - 1, -1, -1)) & 1
    marginal = [None] + [
        jax.vmap(
            partial(
                tc.quantum.reduced_density_matrix,
                subsystem_to_keep=tuple(range(size)),
                normalize=False,
            )
        )(states)
        for size in range(1, CLUSTER + 1)
    ]

    subgroups = jnp.ones((dim, len(states), dim, dim), dtype=states.dtype)
    for mask in range(1, dim):
        sites = [i for i in range(len(BLOCK)) if mask & (1 << i)]
        if len(sites) <= CLUSTER:
            index = bits[:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
            subgroups = subgroups.at[mask].set(
                marginal[len(sites)][:, index[:, None], index[None, :]]
            )

    membership = partitions[:, None, :] == np.arange(len(BLOCK))[None, :, None]
    masks = membership @ (1 << np.arange(len(BLOCK)))
    matrices = jax.lax.map(lambda row: jnp.prod(subgroups[row], axis=0), masks)
    return matrices.swapaxes(0, 1)


@partial(jax.jit, static_argnames=("layers", "samples", "n_partitions"))
def draw_counts(key, labels, lookup, layers, samples, n_partitions):
    swaps = jax.random.bernoulli(key, shape=(samples, layers, len(labels) // 2))
    history = jax.vmap(swap_brickwork, in_axes=(None, 0))(labels, swaps)
    partitions = lookup[signature(history[..., jnp.array(BLOCK)])]
    return jax.vmap(lambda row: jnp.bincount(row, length=n_partitions))(partitions.T)


def average_curves(counts, densities):
    frequencies = counts / counts.sum(axis=-1, keepdims=True)
    rho = jnp.einsum("tp,spab->stab", frequencies, densities)
    return jax.vmap(jax.vmap(asymmetry))(rho)


def simulate(sites, layers, circuits, swap_batch, swap_batches):
    start = perf_counter()
    key = jax.random.key(261249408)
    circuit_key, mean_key = jax.random.split(key)
    states = cluster_states()
    partitions = block_partitions()
    densities = partition_density_matrices(states, partitions)
    lookup = jnp.zeros(1 << (len(BLOCK) * (len(BLOCK) - 1) // 2), dtype=jnp.int32)
    lookup = lookup.at[signature(jnp.asarray(partitions))].set(
        jnp.arange(len(partitions), dtype=jnp.int32)
    )
    labels = jnp.arange(sites) // CLUSTER
    mean_keys = jax.random.split(mean_key, swap_batches)
    swap_args = (labels, lookup, layers, swap_batch, len(partitions))
    draw_counts(mean_key, *swap_args).block_until_ready()
    ensemble_start = perf_counter()
    counts = jnp.stack([draw_counts(k, *swap_args) for k in mean_keys])
    averaged = average_curves(counts.sum(axis=0), densities).block_until_ready()
    coarse = average_curves(counts[: swap_batches // 4].sum(axis=0), densities)
    coarse.block_until_ready()
    ensemble_time = perf_counter() - ensemble_start

    angles = jax.random.uniform(
        circuit_key, (len(states), circuits, layers, sites // 2), maxval=2 * jnp.pi
    )
    full_states = []
    for state in states:
        full = state
        for _ in range(sites // CLUSTER - 1):
            full = jnp.kron(state, full)
        full_states.append(full)

    batch = 4
    single_batch(full_states[0], angles[0, :batch]).block_until_ready()
    single_start = perf_counter()
    single = jnp.stack(
        [
            jnp.concatenate(
                [
                    single_batch(state, chunk)
                    for chunk in draws.reshape(-1, batch, layers, sites // 2)
                ]
            )
            for state, draws in zip(full_states, angles)
        ]
    ).block_until_ready()
    single_time = perf_counter() - single_start
    print(f"Ensemble: {ensemble_time:.2f}s, single circuits: {single_time:.2f}s")
    quantiles = jnp.quantile(
        single, jnp.array([0.1, 0.5, 0.9]), axis=1
    ).block_until_ready()
    print(
        f"Simulation including compilation and warm-up: {perf_counter() - start:.2f}s"
    )
    return averaged, coarse, quantiles, single


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex64")
    averaged, coarse, quantiles, single = map(
        np.asarray, simulate(**SCALES[args.scale])
    )
    depths = np.arange(averaged.shape[-1])
    np.savez_compressed(
        out / "asymmetry.npz",
        depths=depths,
        averaged=averaged,
        coarse=coarse,
        quantiles=quantiles,
        single=single,
    )
    plot_crossing(depths, averaged, quantiles, out / "crossing.png")


if __name__ == "__main__":
    main()
