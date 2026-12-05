"""
Riemannian L-BFGS over arrays of unitary matrices.

The parameters are an array ``(..., n, n)`` of unitaries, all updated at once. A
tangent vector at ``U`` is stored as ``U @ X`` with ``X`` skew-Hermitian, so tangent
vectors at different points are compared directly in the Lie algebra; the metric is
``Re tr(X^dagger Y)`` summed over all matrices, and the retraction is ``U expm(t X)``.
The Riemannian gradient of a real cost ``f`` is ``skew(U^dagger G)`` with ``G`` the
Euclidean gradient ``df/dRe U + i df/dIm U``.

Steps use the two-loop recursion over the last ``memory`` pairs and an Armijo
backtracking line search that starts at the full step. See M. Hauru, M. Van Damme
and J. Haegeman, SciPost Phys. 10, 040 (2021) for the construction.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp


class LBFGSState(NamedTuple):
    """Unitaries, cost, Riemannian gradient, and the last steps and gradient changes."""

    unitaries: jax.Array
    value: jax.Array
    grad: jax.Array
    steps: jax.Array
    changes: jax.Array
    rho: jax.Array


def _skew(a: jax.Array) -> jax.Array:
    return (a - a.conj().swapaxes(-1, -2)) / 2


def _inner(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.real(jnp.vdot(a, b))


def unitary_lbfgs(
    cost: Callable[[jax.Array], jax.Array],
    memory: int = 10,
    armijo: float = 1e-4,
    max_backtracks: int = 30,
) -> tuple[Callable[[jax.Array], LBFGSState], Callable[[LBFGSState], LBFGSState]]:
    """
    Return ``init(unitaries)`` and a compiled ``step(state)`` taking one L-BFGS step.

    ``cost`` maps the unitaries to a real scalar. The first step has length 0.1 in
    the metric above; later steps start from the usual ``<s, y> / <y, y>`` scaling.
    """
    value_and_grad = jax.value_and_grad(cost)

    def evaluate(unitaries):
        value, grad = value_and_grad(unitaries)
        return value, _skew(unitaries.conj().swapaxes(-1, -2) @ grad.conj())

    def init(unitaries):
        value, grad = evaluate(unitaries)
        zeros = jnp.zeros((memory, *unitaries.shape), unitaries.dtype)
        return LBFGSState(
            unitaries, value, grad, zeros, zeros, jnp.zeros(memory, value.dtype)
        )

    def direction(state):
        def backward(q, pair):
            s, y, rho = pair
            alpha = rho * _inner(s, q)
            return q - alpha * y, alpha

        q, alphas = jax.lax.scan(
            backward, state.grad, (state.steps, state.changes, state.rho)
        )
        s, y = state.steps[0], state.changes[0]
        gamma = jnp.where(
            state.rho[0] > 0,
            _inner(s, y) / _inner(y, y),
            0.1 / jnp.sqrt(_inner(state.grad, state.grad)),
        )

        def forward(r, pair):
            s, y, rho, alpha = pair
            return r + (alpha - rho * _inner(y, r)) * s, None

        r, _ = jax.lax.scan(
            forward,
            gamma * q,
            (state.steps, state.changes, state.rho, alphas),
            reverse=True,
        )
        return -r

    @jax.jit
    def step(state):
        d = direction(state)
        slope = _inner(state.grad, d)

        def trial(t):
            unitaries = state.unitaries @ jax.scipy.linalg.expm(t * d)
            return (t, unitaries, *evaluate(unitaries))

        def accepted(t, value):
            # A NaN value is not a sufficient decrease, so it is backtracked too.
            return value <= state.value + armijo * t * slope

        def rejected(carry):
            t, _, value, _ = carry
            return ~accepted(t, value) & (t > 0.5**max_backtracks)

        t, unitaries, value, grad = jax.lax.while_loop(
            rejected, lambda carry: trial(carry[0] / 2), trial(jnp.ones_like(slope))
        )
        ok = accepted(t, value)
        t = jnp.where(ok, t, 0.0)
        unitaries = jnp.where(ok, unitaries, state.unitaries)
        value = jnp.where(ok, value, state.value)
        grad = jnp.where(ok, grad, state.grad)
        s, y = t * d, grad - state.grad
        curvature = _inner(s, y)
        rho = jnp.where(curvature > 0, 1 / curvature, 0.0)
        return LBFGSState(
            unitaries,
            value,
            grad,
            jnp.concatenate([s[None], state.steps[:-1]]),
            jnp.concatenate([y[None], state.changes[:-1]]),
            jnp.concatenate([rho[None], state.rho[:-1]]),
        )

    return init, step
