"""Two-level gate sweeps in a single-particle position basis."""

import jax
import jax.numpy as jnp
from jax import lax


def _apply_rows(matrix, gate, start):
    rows = lax.dynamic_slice_in_dim(matrix, start, 2, axis=0)
    updated = jnp.einsum("ij,j...->i...", gate, rows)
    return lax.dynamic_update_slice_in_dim(matrix, updated, start, axis=0)


@jax.jit
def adjacent_gate_trajectory(
    gate: jax.Array, initial: jax.Array, orders: jax.Array
) -> jax.Array:
    """
    Apply the same two-level gate at adjacent positions in each supplied order.

    Index i in an order acts on positions i and i + 1. Return the initial state
    and the state after each sweep. Gate and initial state have the same dtype.
    """

    def sweep(state, order):
        def update(vector, index):
            return _apply_rows(vector, gate, index), None

        state, _ = lax.scan(update, state, order)
        return state, state

    _, states = lax.scan(sweep, initial, orders)
    return jnp.concatenate((initial[None], states))


def _split_moments(means, channels, length, split, indices):
    left_size = split + 1
    right = length - split - 1
    on_left = indices < left_size
    shifted = jnp.maximum(indices - left_size, 0)
    left_block = on_left[:, None] & on_left[None, :]
    right_block = ~on_left[:, None] & ~on_left[None, :]

    left_mean = means[split]
    right_mean = means[right][shifted[:, None], shifted[None, :]]
    mean = jnp.where(left_block, left_mean, jnp.where(right_block, right_mean, 0))

    # The two sides act independently. Cross coherences see one mean
    # propagator from each side; same-side operators see the full channel.
    cross = mean[:, None, :, None] * mean[None, :, None, :].conj()
    right_channel = channels[right][
        shifted[:, None, None, None],
        shifted[None, :, None, None],
        shifted[None, None, :, None],
        shifted[None, None, None, :],
    ]
    channel = jnp.where(
        left_block[:, :, None, None],
        channels[split],
        jnp.where(
            right_block[:, :, None, None],
            jnp.where(right_block[None, None, :, :], right_channel, 0),
            cross,
        ),
    )
    return mean, channel


@jax.jit(static_argnames=("max_length",))
def random_adjacent_sweep_channels(gate: jax.Array, max_length: int) -> jax.Array:
    """
    Average conjugation by a uniform random order of adjacent two-level gates.

    For length l, a sweep applies gate at each of the l bonds once. The
    returned array indexes l, output row and column, then input row and
    column. Only the first l + 1 entries on each position axis are used.

    Conditioning on the last bond separates two independent shorter sweeps,
    so the calculation uses all orders without enumerating permutations.
    """
    dimension = max_length + 1
    indices = jnp.arange(dimension)
    means = jnp.zeros((dimension,) * 3, dtype=gate.dtype).at[0, 0, 0].set(1)
    channels = jnp.zeros((dimension,) * 5, dtype=gate.dtype)
    channels = channels.at[0, 0, 0, 0, 0].set(1)

    def extend(length, tables):
        means, channels = tables

        def add_last(split, totals):
            mean, channel = _split_moments(means, channels, length, split, indices)
            mean = _apply_rows(mean, gate, split)
            channel = _apply_rows(channel, gate, split)
            channel = _apply_rows(channel.swapaxes(0, 1), gate.conj(), split)
            return totals[0] + mean, totals[1] + channel.swapaxes(0, 1)

        mean, channel = lax.fori_loop(
            0, length, add_last, (jnp.zeros_like(means[0]), jnp.zeros_like(channels[0]))
        )
        return means.at[length].set(mean / length), channels.at[length].set(
            channel / length
        )

    return lax.fori_loop(1, dimension, extend, (means, channels))[1]
