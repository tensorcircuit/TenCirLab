"""Linear Majorana propagation through layers of damped pair rotations."""

from functools import partial

import jax
import jax.numpy as jnp


@jax.jit
def majorana_rotation_layer(
    coefficients: jax.Array,
    pairs: jax.Array,
    angle: jax.Array | float,
    damping: jax.Array | float,
) -> jax.Array:
    """
    Apply disjoint ordered pair rotations to Majorana coefficients.

    Each row of pairs names two indices on the first axis of coefficients.
    Angles and damping factors are scalars or one value per pair. A positive
    angle sends the first Majorana to cos(angle) times itself plus sin(angle)
    times the second. Unpaired coefficients are unchanged. Trailing axes can
    hold multiple operators, such as the columns of the identity for a map.
    """
    first, second = pairs.T
    factor_shape = (-1,) + (1,) * (coefficients.ndim - 1)
    cosine = (damping * jnp.cos(angle)).reshape(factor_shape)
    sine = (damping * jnp.sin(angle)).reshape(factor_shape)
    a, b = coefficients[first], coefficients[second]
    return (
        coefficients.at[first]
        .set(cosine * a - sine * b)
        .at[second]
        .set(sine * a + cosine * b)
    )


@partial(jax.jit, static_argnames=("steps",))
def autocorrelation(sigma: jax.Array, operators: jax.Array, steps: int) -> jax.Array:
    """
    Return normalized Hilbert–Schmidt autocorrelations for orthonormal basis modes.

    Sigma is a linear Heisenberg map in an orthonormal operator basis. The
    result at time n is the diagonal of Sigma**n at the requested indices.
    The first axis is time from zero through steps, inclusive.
    """
    initial = jax.nn.one_hot(operators, sigma.shape[0], dtype=sigma.dtype).T

    def advance(vectors, _):
        vectors = sigma @ vectors
        return vectors, jnp.sum(initial.conj() * vectors, axis=0)

    _, values = jax.lax.scan(advance, initial, None, length=steps)
    return jnp.concatenate((jnp.ones((1, operators.size), dtype=sigma.dtype), values))
