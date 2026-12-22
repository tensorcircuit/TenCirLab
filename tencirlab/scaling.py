"""Fixed-window finite-size collapse objectives and bootstrap means."""

import jax
import jax.numpy as jnp


def _spline_at(x, y, queries):
    """Evaluate the not-a-knot cubic through one curve at all query points."""
    h = jnp.diff(x)
    slopes = jnp.diff(y) / h
    left, right = h[0] + h[1], h[-2] + h[-1]
    lower = jnp.concatenate((jnp.zeros_like(h[:1]), h[1:], right[None]))
    diagonal = jnp.concatenate((h[1:2], 2 * (h[:-1] + h[1:]), h[-2:-1]))
    upper = jnp.concatenate((left[None], h[:-1], jnp.zeros_like(h[:1])))
    start = ((h[0] + 2 * left) * h[1] * slopes[0] + h[0] ** 2 * slopes[1]) / left
    end = (h[-1] ** 2 * slopes[-2] + (2 * right + h[-1]) * h[-2] * slopes[-1]) / right
    interior = 3 * (h[1:] * slopes[:-1] + h[:-1] * slopes[1:])
    rhs = jnp.concatenate((start[None], interior, end[None]))
    dy = jax.lax.linalg.tridiagonal_solve(lower, diagonal, upper, rhs[:, None])[:, 0]
    i = jnp.clip(jnp.searchsorted(x, queries) - 1, 0, h.size - 1)
    offset = queries - x[i]
    quadratic = (3 * slopes[i] - 2 * dy[i] - dy[i + 1]) / h[i]
    cubic = (dy[i] + dy[i + 1] - 2 * slopes[i]) / h[i] ** 2
    return y[i] + offset * (dy[i] + offset * (quadratic + offset * cubic))


@jax.jit
def spline_collapse(
    x: jax.Array, y: jax.Array, min_points: int = 1, penalty: float = 1e6
) -> jax.Array:
    """
    Compute the mean squared leave-one-size-out residual for (sizes, points).

    Each row has at least four increasing abscissae. Predict each point by the
    mean of the other not-a-knot cubic splines whose support includes it.
    Return the finite loss `penalty` when fewer than `min_points` predictions exist.
    """
    predictions = jax.vmap(_spline_at, in_axes=(0, 0, None))(x, y, x)
    in_range = (x[None] >= x[:, None, :1]) & (x[None] <= x[:, None, -1:])
    support = in_range & ~jnp.eye(x.shape[0], dtype=bool)[:, :, None]
    counts = support.sum(axis=0)
    predicted = jnp.where(support, predictions, 0).sum(axis=0) / jnp.maximum(counts, 1)
    total = (counts > 0).sum()
    squares = jnp.where(counts > 0, (y - predicted) ** 2, 0)
    return jnp.where(
        total >= min_points, squares.sum() / jnp.maximum(total, 1), penalty
    )


@jax.jit
def bootstrap_resample(samples: jax.Array, indices: jax.Array) -> jax.Array:
    """
    Average selected units along the last axis, broadcasting leading axes.

    A shared index row preserves correlations among observables. Distinct
    rows resample independent datasets. Extra leading axes may hold replicates.
    Pad shorter draws with the number of columns in `samples`.
    """
    rank = max(samples.ndim, indices.ndim)
    values = jnp.array(samples, ndmin=rank)
    draws = jnp.array(indices, ndmin=rank)
    picked = jnp.take_along_axis(values, draws, axis=-1, mode="fill", fill_value=0)
    count = (draws < values.shape[-1]).sum(axis=-1)
    return picked.sum(axis=-1) / count


@jax.jit
def neighbor_collapse(x: jax.Array, y: jax.Array) -> jax.Array:
    """
    Mean squared leave-one-point-out error of the sorted linear interpolant.

    Each interior point is predicted from its two neighbors in x. Triples
    with identical coordinates are omitted because they do not define a slope.
    """
    order = jnp.argsort(x)
    x, y = x[order], y[order]
    width = x[2:] - x[:-2]
    defined = width > 0
    t = (x[1:-1] - x[:-2]) / jnp.where(defined, width, 1)
    residual = y[1:-1] - ((1 - t) * y[:-2] + t * y[2:])
    return jnp.sum(jnp.where(defined, residual**2, 0)) / jnp.sum(defined)
