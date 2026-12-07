"""Weighted tangent-space updates for real variational circuits."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class ShiftInvertStep(NamedTuple):
    """Angle velocity, norm multiplier, and diagnostics of the tangent fit."""

    velocity: jax.Array
    multiplier: jax.Array
    residual: jax.Array
    frozen_residual: jax.Array
    objective: jax.Array
    second_moment: jax.Array


def shift_invert_step(
    state: jax.Array,
    shifted_state: jax.Array,
    shifted_tangents: jax.Array,
    sign: float,
    *,
    rtol: float = 1e-6,
) -> ShiftInvertStep:
    """
    Fit the normalized inverse-free shift-invert flow of arXiv:2612.07403.

    Use a real, normalized state of shape (D,), its image under H - δI,
    and the images of its angle derivatives as the columns of a (D, P)
    matrix. Sign +1 targets below δ, and sign -1 targets above δ.
    The relative eigenvalue cutoff applies to the equilibrated normal matrix.
    """
    design = jnp.column_stack((shifted_tangents, -shifted_state))
    normal = design.T @ design
    rhs = -sign * (design.T @ state)
    diagonal = jnp.diag(normal)
    scale = jax.lax.rsqrt(jnp.maximum(diagonal, 1e-12 * diagonal.max()))
    values, vectors = jnp.linalg.eigh(normal * scale[:, None] * scale[None, :])
    keep = values > rtol * values[-1]
    coefficients = (vectors.T @ (scale * rhs)) / jnp.where(keep, values, 1)
    solution = scale * (vectors @ jnp.where(keep, coefficients, 0))

    residual = design @ solution + sign * state
    q = diagonal[-1]
    objective = rhs[-1] / q
    frozen = state - sign * objective * shifted_state
    return ShiftInvertStep(
        solution[:-1], solution[-1], residual @ residual, frozen @ frozen, objective, q
    )
