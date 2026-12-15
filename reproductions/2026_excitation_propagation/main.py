"""
Reproduction of "Classical Simulation of Fermionic Quantum Circuits
using Excitation Propagation"
Link: https://arxiv.org/abs/2612.19244

Description:
This script reproduces Figure 3 using TenCirLab components.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from figures import plot_probabilities
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.excitation_propagation import (
    ExcitationFactors,
    control_pairing,
    excitation_branch_deltas,
)

SCALES = {
    "test": {"modes": 12, "strings": 80, "trials": 12, "batch": 20, "excess": 3},
    "default": {
        "modes": 100,
        "strings": 200_000,
        "trials": 300,
        "batch": 250,
        "excess": 25,
    },
}
METRICS = ("g_weight", "c_weight", "g_length", "c_length")


def _sample_string(key, modes, panel, max_excess=0):
    keys = jax.random.split(key, 8)
    axis = jnp.arange(modes)
    if panel == 4:
        excess = jax.random.randint(keys[0], (), 0, 1 + max_excess)
        length = jax.random.randint(keys[1], (), 1, 1 + modes - max_excess)
        counts = jnp.array([0, length])
        weights = jnp.array([0, length + excess])
        bin_index = excess
    else:
        primary = jax.random.randint(keys[0], (), 1, modes + 1)
        secondary = jax.random.randint(keys[1], (), 0, modes - primary + 1)
        basis = jnp.array([primary, secondary])
        if panel < 2:
            weights = basis
            counts = jnp.where(
                weights > 0,
                jax.random.randint(keys[2], (2,), 1, jnp.maximum(2, weights + 1)),
                0,
            )
        else:
            counts = basis
            remaining = modes - counts.sum()
            first = jax.random.randint(keys[2], (), 0, remaining + 1)
            second = jax.random.randint(keys[3], (), 0, remaining - first + 1) * (
                secondary > 0
            )
            weights = counts + jnp.array([first, second])
        if panel % 2:
            counts, weights = counts[::-1], weights[::-1]
        bin_index = primary

    g_weight, c_weight = weights
    g_length, c_length = counts
    is_control = axis >= g_weight
    offset = jnp.where(is_control, g_length, 0)
    length = jnp.where(is_control, c_length, g_length)
    within = axis - jnp.where(is_control, g_weight, 0)
    # Seed each factor with one mode, then distribute its set's excess.
    group = (
        1
        + offset
        + jnp.where(
            within < length,
            within,
            jax.random.randint(keys[4], (modes,), 0, jnp.maximum(length, 1)),
        )
    )
    group = jnp.where(axis < g_weight + c_weight, group, 0)
    sides = jnp.where(jax.random.bernoulli(keys[5], shape=(modes,)), 1, -1)
    labels = jax.random.permutation(keys[6], group * sides)
    size = jnp.bincount(group, length=modes + 1)
    controls = jnp.arange(modes + 1) > g_length
    minus = jax.random.bernoulli(keys[7], shape=(modes + 1,)) | (controls & (size == 1))
    return bin_index, ExcitationFactors(labels, size, controls, minus)


@partial(jax.jit, static_argnames=("modes", "panel"))
def _transition_batch(keys, gates, modes, panel):
    inputs, factors = jax.vmap(_sample_string, (0, None, None))(keys, modes, panel)
    sides = jnp.array([1, 1, -1, -1])
    by_gate = jax.vmap(excitation_branch_deltas, (None, 0, None, None))
    active, changes = jax.vmap(by_gate, (0, None, None, None))(
        factors, gates, sides, True
    )
    selected = changes[..., panel]
    mask = active[..., None]
    counts = jnp.stack(
        (
            jnp.sum(mask & (selected > 0), axis=(1, 2)),
            jnp.sum(mask & (selected < 0), axis=(1, 2)),
            jnp.sum(mask & (selected == 0), axis=(1, 2)),
            jnp.sum(~active, axis=1),
        ),
        axis=-1,
    )
    return jax.ops.segment_sum(counts, inputs, modes + 1)


@partial(jax.jit, static_argnames=("modes", "excess"))
def _pairing_batch(keys, references, modes, excess):
    inputs, factors = jax.vmap(_sample_string, (0, None, None, None))(
        keys, modes, 4, excess
    )
    matches = jax.vmap(control_pairing, (0, None))(factors.labels, references)
    counts = jnp.stack(
        (matches.sum(axis=1), jnp.full_like(inputs, references.shape[0])), axis=-1
    )
    return jax.ops.segment_sum(counts, inputs, excess + 1)


def _random_gates(key, trials, modes):
    return jax.vmap(lambda seed: jax.random.permutation(seed, modes)[:4])(
        jax.random.split(key, trials)
    )


def _random_references(key, trials, modes):
    filling_key, order_key = jax.random.split(key)
    filling = jax.random.randint(filling_key, (trials, 1), 0, modes)
    order = jax.vmap(lambda seed: jax.random.permutation(seed, modes))(
        jax.random.split(order_key, trials)
    )
    return order < filling


def _accumulate(kernel, key, strings, batch):
    keys = jax.random.split(key, strings).reshape(strings // batch, batch)
    total = kernel(keys[0]).block_until_ready()
    start = perf_counter()
    for sample in keys[1:]:
        total += kernel(sample)
    total.block_until_ready()
    print(f"{strings:,} strings in {perf_counter() - start:.2f} s after warmup")
    return np.asarray(total)


def run(scale, out):
    modes, strings, trials, batch, excess = (
        scale[name] for name in ("modes", "strings", "trials", "batch", "excess")
    )
    keys = jax.random.split(jax.random.key(302), 10)
    results = {}
    for panel, name in enumerate(METRICS):
        gates = _random_gates(keys[2 * panel], trials, modes)
        kernel = partial(_transition_batch, gates=gates, modes=modes, panel=panel)
        results[name] = _accumulate(kernel, keys[2 * panel + 1], strings, batch)
    references = _random_references(keys[8], trials, modes)
    kernel = partial(_pairing_batch, references=references, modes=modes, excess=excess)
    results["pairing"] = _accumulate(kernel, keys[9], strings, batch)
    np.savez(out / "probabilities.npz", strings=strings, trials=trials, **results)
    plot_probabilities(results, out / "figure3.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    run(SCALES[args.scale], out)


if __name__ == "__main__":
    main()
