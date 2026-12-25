"""Adjacent-level crossings and moving gap minima in ordered spectra."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp


@jax.jit
def exchange_candidates(
    weights: jax.Array,
    vectors: jax.Array,
    max_gap: float,
    min_weight: float,
) -> jax.Array:
    """
    Find coarse gap minima that exchange adjacent eigenvectors.

    Weights have shape (times, levels) in descending order and vectors have
    shape (times, basis, levels). For each interior minimum, compare overlaps
    across three time steps on either side, clipped to the sampled interval.
    Return a Boolean mask with shape (times, levels - 1).
    """
    gaps = weights[:, :-1] - weights[:, 1:]
    idx = jnp.arange(1, len(weights) - 1)
    before = vectors[jnp.maximum(idx - 3, 0), :, :-1].conj()
    after = vectors[jnp.minimum(idx + 3, len(weights) - 1)]
    overlap_same = jnp.abs(jnp.sum(before * after[:, :, :-1], axis=1))
    overlap_next = jnp.abs(jnp.sum(before * after[:, :, 1:], axis=1))
    interior = (
        (gaps[1:-1] < gaps[:-2])
        & (gaps[1:-1] <= gaps[2:])
        & (gaps[1:-1] < max_gap)
        & (weights[1:-1, 1:] >= min_weight)
        & (overlap_next > overlap_same)
    )
    return jnp.pad(interior, ((1, 1), (0, 0)))


@partial(jax.jit, static_argnames=("spectrum", "rounds"))
def refine_adjacent_gaps(
    spectrum: Callable[..., jax.Array],
    spectrum_args: tuple,
    centers: jax.Array,
    ranks: jax.Array,
    half_width: float,
    rounds: int = 18,
) -> tuple[jax.Array, jax.Array]:
    """
    Minimize descending adjacent-level gaps on successively finer grids.

    ``spectrum(times, *spectrum_args)`` returns descending weights at a flat
    array of times. ``centers`` and zero-based upper ``ranks`` give one window per
    event. Each round searches nine points, then uses one grid spacing as the
    next half-width, always within the initial window. Returns times and gaps.
    """
    offsets = jnp.linspace(-1.0, 1.0, 9)
    event = jnp.arange(centers.size)
    lower = centers - half_width
    upper = centers + half_width

    def step(_, state):
        times, width, _ = state
        grid = jnp.clip(
            times[:, None] + width * offsets, lower[:, None], upper[:, None]
        )
        values = spectrum(grid.ravel(), *spectrum_args)
        values = values.reshape(centers.size, offsets.size, -1)
        gaps = values[event, :, ranks] - values[event, :, ranks + 1]
        best = jnp.argmin(gaps, axis=1)
        return grid[event, best], width / 4, gaps[event, best]

    times, _, gaps = jax.lax.fori_loop(
        0, rounds, step, (centers, half_width, jnp.zeros_like(centers))
    )
    return times, gaps
