"""Categorical draws from batched weights and caller-supplied uniforms."""

import jax
import jax.numpy as jnp


def index_from_weights(weights: jax.Array, uniform: jax.Array) -> jax.Array:
    """
    Draw one outcome index per row by inverting the cumulative weights.

    Outcomes lie on the last axis of the nonnegative, unnormalized weights, and
    uniform holds one value in [0, 1) for each leading index. The index always has
    positive weight, whatever the rounding of the cumulative sum, so callers can
    divide by the selected weight. Each row needs a nonzero total.
    """
    cumulative = jnp.cumsum(weights, axis=-1)
    draw = uniform[..., None] * cumulative[..., -1:]
    # Choose the last occupied bin whose lower edge is at or below the draw.
    occupied = (weights[..., 1:] > 0) & (cumulative[..., :-1] <= draw)
    labels = jnp.arange(1, weights.shape[-1], dtype=jnp.int32)
    return jnp.max(jnp.where(occupied, labels, 0), axis=-1, initial=0)
