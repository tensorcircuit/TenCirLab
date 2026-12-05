"""Likelihood fitting for product-basis state tomography."""

from functools import partial
from typing import Callable, TypeVar

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from .vmc import shifted_solve

Params = TypeVar("Params")


def local_basis_terms(
    outcomes: jax.Array, sites: tuple[int, ...], rotation: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Expand each observed bit string into its local computational-basis terms.
    The rotation maps computational basis columns to measurement basis rows, both
    in big-endian order over sites. The other bits remain fixed.
    """
    sites = jnp.asarray(sites)
    width = sites.size
    shifts = jnp.arange(width - 1, -1, -1)
    terms = (jnp.arange(2**width)[:, None] >> shifts) & 1
    row = outcomes[:, sites] @ (1 << shifts)
    configurations = jnp.broadcast_to(
        outcomes[:, None, :], (len(outcomes), len(terms), outcomes.shape[-1])
    )
    return (
        configurations.at[:, :, sites].set(terms.astype(outcomes.dtype)),
        rotation[row],
    )


def rotated_log_weight(
    coefficients: jax.Array,
    amplitude_log_weights: jax.Array,
    phase_log_weights: jax.Array,
) -> jax.Array:
    """
    Log unnormalized rotated outcome probability for local-basis terms. The last
    axis is the sum of terms. Each computational amplitude is exp((a + i p) / 2).
    """
    offset = amplitude_log_weights.max(axis=-1)
    amplitudes = coefficients * jnp.exp(
        0.5 * (amplitude_log_weights - offset[..., None])
    )
    value = jnp.sum(amplitudes * jnp.exp(0.5j * phase_log_weights), axis=-1)
    return 2 * jnp.log(jnp.abs(value)) + offset


@partial(jax.jit, static_argnames=("log_weight",))
def fit_rotated_phase(
    log_weight: Callable[[Params, jax.Array], jax.Array],
    phase: Params,
    configurations: jax.Array,
    coefficients: jax.Array,
    amplitude_log_weights: jax.Array,
    counts: jax.Array,
    steps: int,
    diag_shift: float,
    trust_radius: float,
) -> Params:
    """
    Fit phase parameters at fixed amplitudes by full-batch natural-gradient
    descent on the rotated measurement NLL. Counts are shot multiplicities
    over the observed rows. The metric is the uncentered empirical Fisher.
    """
    flat, unravel = ravel_pytree(phase)
    weights = counts.astype(flat.dtype) / counts.sum()

    def loss(flat, configuration, rotation, amplitude_log_weight):
        return -rotated_log_weight(
            rotation, amplitude_log_weight, log_weight(unravel(flat), configuration)
        )

    scores = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0, 0))

    def update(_, flat):
        score = scores(flat, configurations, coefficients, amplitude_log_weights)
        weighted = weights[:, None] * score
        fisher = score.T @ weighted
        direction = shifted_solve(fisher, weighted.sum(axis=0), diag_shift)
        length = jnp.sqrt(jnp.maximum(0, direction @ fisher @ direction))
        return flat - direction * (trust_radius / jnp.maximum(length, trust_radius))

    return unravel(jax.lax.fori_loop(0, steps, update, flat))
