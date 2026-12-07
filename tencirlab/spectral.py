"""Exact-diagonalization tools for symmetry sectors and return probabilities."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike


class CyclicBasis:
    """Resolve a basis permutation into momentum sectors, including short orbits."""

    def __init__(self, permutation: ArrayLike, order: int) -> None:
        """Use a one-step basis permutation with periods dividing the group order."""
        permutation = np.asarray(permutation)
        dimension = permutation.size
        self.order = order
        self.orbit = np.full(dimension, -1, dtype=int)
        self.offset = np.empty(dimension, dtype=int)
        periods = []
        for representative in range(dimension):
            if self.orbit[representative] >= 0:
                continue
            state = representative
            length = 0
            while self.orbit[state] < 0:
                self.orbit[state] = len(periods)
                self.offset[state] = length
                state = permutation[state]
                length += 1
            periods.append(length)
        self.periods = np.array(periods, dtype=int)

    def projector(
        self, momentum: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        """Return ``(rows, columns, values, shape)`` of the momentum-sector projector.

        The entries assemble orthonormal columns for eigenvalue
        ``exp(2π i momentum / order)`` at the caller's matrix boundary.
        """
        periods = self.periods
        allowed = (momentum * periods) % self.order == 0
        rows = np.flatnonzero(allowed[self.orbit])
        columns = (np.cumsum(allowed) - 1)[self.orbit[rows]]
        phase = np.exp(
            -2j * np.pi * (momentum % self.order) / self.order * self.offset[rows]
        )
        values = phase / np.sqrt(periods[self.orbit[rows]])
        if 2 * momentum % self.order == 0:
            values = values.real
        return rows, columns, values, (self.orbit.size, int(allowed.sum()))


@partial(jax.jit, static_argnames=("block_size",))
def return_probability(
    energies: ArrayLike, weights: ArrayLike, times: ArrayLike, *, block_size: int = 32
) -> jax.Array:
    """
    Return |sum w exp(-i E t)|² at each time for normalized spectral weights.
    Energies, weights and times are real one-dimensional arrays. Each block
    spans block_size time rows of phases. The result has one value per time.
    """
    energies, weights = jnp.asarray(energies), jnp.asarray(weights)
    centered = energies - jnp.dot(energies, weights)
    times = jnp.asarray(times)
    padded = jnp.pad(times, (0, -times.size % block_size))
    blocks = padded.reshape(-1, block_size)

    def probability(_, block):
        phases = jnp.exp(-1j * (block[:, None] * centered))
        return None, jnp.abs(jnp.sum(phases * weights, axis=1)) ** 2

    _, values = jax.lax.scan(probability, None, blocks, unroll=2)
    return values.reshape(-1)[: times.size]


def euler_decay_steps(
    rates: jax.Array, weight_ratios: jax.Array, threshold: float
) -> tuple[jax.Array, jax.Array]:
    """
    Return the first step meeting a target weight ratio and the minimax step size.

    Each positive rate describes the decay of a competing amplitude relative to
    the target. Its initial squared-amplitude ratio is the matching entry in
    weight_ratios. The target itself is omitted from both arrays.
    """
    step = 2 / (rates.min() + rates.max())
    scaled = step * rates
    log_multiplier = jnp.log1p(-jnp.minimum(scaled, 2 - scaled))
    log_ratio = jnp.log(jnp.maximum(weight_ratios / threshold, 1))
    counts = jnp.ceil(log_ratio / (-2 * log_multiplier))
    return jnp.max(jnp.where(log_ratio > 0, jnp.maximum(counts, 1), 0)), step


def perturbative_basis_state(
    diagonal: jax.Array,
    rows: jax.Array,
    columns: jax.Array,
    couplings: jax.Array,
    target: float,
    resonance_limit: float,
) -> jax.Array:
    """
    Choose the basis index with second-order energy closest to target.

    Supply the diagonal and off-diagonal COO entries of a real Hermitian
    matrix. Prefer states whose largest first-order mixing magnitude is at most
    resonance_limit. If the entire basis is resonant, minimize detuning over it.
    """
    mixing = couplings / (diagonal[rows] - diagonal[columns])
    correction = jnp.zeros_like(diagonal).at[rows].add(couplings * mixing)
    resonance = jnp.zeros_like(diagonal).at[rows].max(jnp.abs(mixing))
    eligible = resonance <= resonance_limit
    detuning = jnp.abs(diagonal + correction - target)
    return jnp.argmin(jnp.where(eligible | ~eligible.any(), detuning, jnp.inf))
