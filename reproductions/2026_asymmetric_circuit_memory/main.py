"""
Reproduction of "Logarithmically bounded entanglement in asymmetrically
constrained quantum circuits"
Link: https://arxiv.org/abs/2612.48726

Description:
This script reproduces Figure 3 using TenCirLab components.
"""

import argparse
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from jax import lax

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.kink_dynamics import (
    adjacent_gate_trajectory,
    random_adjacent_sweep_channels,
)

SCALES = {
    "test": {
        "sites": 7,
        "margin": 1,
        "last_time": 32,
        "angles": 5,
        "late_start": 16,
        "cycles": 5,
    },
    "default": {
        "sites": 21,
        "margin": 5,
        "last_time": 10**6,
        "angles": 17,
        "late_start": 1000,
        "cycles": 25,
    },
}
PHASES = (0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, np.pi / 2)
SEED = 21


def segment_weights(sites, margin):
    # A segment begins after a wall, including a leading one next to the
    # virtual left zero. The right endpoint may touch the chain boundary.
    weights = [np.zeros(length) for length in range(sites)]
    for start in range(1, sites):
        for stop in (*range(start + 1, sites - 1), sites):
            length = stop - start
            fixed = (1 if start == 1 else 2) + (0 if stop == sites else 2)
            probability = (length + 1) / 2 ** (fixed + length)
            for site in range(max(start, margin), min(stop, sites - margin)):
                weights[length][site - start] += probability / (sites - 2 * margin)
    return tuple(jnp.asarray(weight) for weight in weights)


def spins(length):
    return jnp.where(jnp.arange(length + 1)[:, None] <= jnp.arange(length), 1.0, -1.0)


@jax.jit(static_argnames=("bits",))
def powers_of_two(channel, bits):
    def square(value, _):
        return value @ value, value

    return lax.scan(square, channel, None, length=bits)[1]


def advance(powers, density, time):
    def step(state, item):
        index, power = item
        state = lax.cond((time >> index) & 1, lambda x: power @ x, lambda x: x, state)
        return state, None

    return lax.scan(step, density, (jnp.arange(len(powers)), powers))[0]


def diagonal_observables(channel):
    dim = channel.shape[0]
    positions = jnp.arange(dim) * (dim + 1)
    observable = spins(dim - 1)
    density = jnp.zeros((dim**2, dim - 1), dtype=channel.dtype)
    return density.at[positions, :].set(observable)


def correlation_minus_one(density, evolved, weights):
    return ((density.conj() * (evolved - density)).sum(axis=0).real @ weights) / (
        len(weights) + 1
    )


@jax.jit(static_argnames=("bits",))
def sampled_correlations(channel, weights, times, bits):
    density = diagonal_observables(channel)
    matrix = channel.reshape((density.shape[0],) * 2)
    averaged = (density + matrix @ density) / 2
    powers = powers_of_two(matrix, bits)
    return lax.map(
        lambda time: correlation_minus_one(
            density, advance(powers, averaged, time), weights
        ),
        times,
    )


@jax.jit(static_argnames=("bits",))
def late_correlation(channel, weights, start, count, bits):
    density = diagonal_observables(channel)
    matrix = channel.reshape((density.shape[0],) * 2)
    powers = powers_of_two(matrix, bits)
    initial = advance(powers, density, start)

    def extend(state, item):
        prefix, span = state
        index, power = item
        prefix = lax.cond(
            (count >> index) & 1, lambda x: span + power @ x, lambda x: x, prefix
        )
        return (prefix, span + power @ span), None

    (total, _), _ = lax.scan(
        extend, (jnp.zeros_like(initial), initial), (jnp.arange(bits), powers)
    )
    return correlation_minus_one(density, total / count, weights)


def trace_over_chain(gate, weights, statistic, *args):
    channels = random_adjacent_sweep_channels(gate, len(weights) - 1)
    result = 1
    for length, weight in enumerate(weights[1:], 1):
        dim = length + 1
        channel = channels[length, :dim, :dim, :dim, :dim]
        result = result + statistic(channel, weight, *args)
    return result


def dark_state(ratio, length):
    amplitude = ratio ** jnp.arange(length + 1)
    return amplitude / jnp.linalg.norm(amplitude)


@jax.jit(static_argnames=("terms",))
def bulk_bounds(theta, terms=32):
    classical = 7 / 12
    one_site = classical + jnp.cos(theta) ** 2 / 16
    dark = jnp.full_like(theta, classical)
    for length in range(1, terms + 1):
        positions = jnp.arange(length + 1)
        probability = jnp.tan(theta[:, None] / 2) ** (2 * positions)
        local_mean = (
            probability @ spins(length) / probability.sum(axis=1, keepdims=True)
        )
        difference = local_mean - spins(length).mean(axis=0)
        dark += (
            (length + 1) * jnp.sum(difference**2, axis=1) / (length * 2 ** (length + 4))
        )
    return jnp.stack((jnp.full_like(theta, classical), one_site, dark))


def occupation(gate, sites, cycles):
    left = (sites - 1) // 2
    right = sites - left - 3
    keys = jax.random.split(jax.random.key(SEED), (2, cycles))

    def segment(initial, keys):
        length = len(initial) - 1
        orders = jax.vmap(lambda key: jax.random.permutation(key, length))(keys)
        states = adjacent_gate_trajectory(gate, initial, orders)
        return abs(states) ** 2 @ (1 - spins(length)) / 2

    active = segment(jnp.eye(left + 1, dtype=gate.dtype)[1], keys[0])
    dark = segment(dark_state(jnp.sqrt(2.0) - 1, right).astype(gate.dtype), keys[1])
    frozen = jnp.broadcast_to(jnp.array([0.0, 1.0]), (cycles + 1, 2))
    return jnp.column_stack((jnp.ones(cycles + 1), active, frozen, dark))


def compute(sites, margin, last_time, angles, late_start, cycles):
    angle = jnp.linspace(0, jnp.pi / 2, angles)
    plot_angles = jnp.linspace(0, jnp.pi / 2, 201)
    times = jnp.asarray(
        np.unique(np.round(np.geomspace(1, last_time, 125)).astype(int))
    )
    weights = segment_weights(sites, margin)
    hadamard = tc.gates.h().tensor  # pylint: disable=no-member
    traces = jnp.stack(
        [
            trace_over_chain(
                jnp.exp(1j * phase) * hadamard,
                weights,
                sampled_correlations,
                times,
                last_time.bit_length(),
            )
            for phase in PHASES
        ]
    )
    memories = []
    for phase in (1, 1j):
        memory = []
        for index, theta in enumerate(angle):
            gate = phase * jnp.array(
                [[jnp.cos(theta), jnp.sin(theta)], [jnp.sin(theta), -jnp.cos(theta)]],
                dtype=hadamard.dtype,
            )
            start = late_start * (2 if index == 1 else 1)
            memory.append(
                trace_over_chain(
                    gate,
                    weights,
                    late_correlation,
                    start,
                    start + 1,
                    (2 * late_start + 1).bit_length(),
                )
            )
        memories.append(jnp.stack(memory))
    return {
        "times": times,
        "phases": jnp.asarray(PHASES),
        "traces": traces,
        "occupation": occupation(hadamard, sites, cycles),
        "angles": angle,
        "memories": jnp.stack(memories),
        "plot_angles": plot_angles,
        "bulk": bulk_bounds(plot_angles),
        "phase_bounds": bulk_bounds(jnp.array([jnp.pi / 4]))[:, 0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    start = perf_counter()
    data = jax.block_until_ready(compute(**SCALES[args.scale]))
    print(f"Cold compute: {perf_counter() - start:.2f} s", flush=True)
    start = perf_counter()
    data = jax.block_until_ready(compute(**SCALES[args.scale]))
    print(f"Warm compute: {perf_counter() - start:.2f} s", flush=True)
    arrays = jax.device_get(data)
    np.savez_compressed(out / "figure3.npz", **arrays)
    plot(arrays, out / "figure3.png")


if __name__ == "__main__":
    main()
