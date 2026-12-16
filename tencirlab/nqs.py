"""
Hamiltonian-induced blurred sampling and direct-amplitude TDVP estimators.

The discrete blur and reweighting follow arXiv:2603.18148. For the implementation
being migrated, see TensorCircuit-NG PR #133 by QingyunQian.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from tencirlab.vmc import Amplitude, PauliLocal, connected


class Moments(NamedTuple):
    """TDVP metric and force, force samples for the SNR, energy and weights."""

    metric: jax.Array
    force: jax.Array
    force_rows: jax.Array
    energy: jax.Array
    weights: jax.Array


def hamiltonian_blur(
    operator: PauliLocal, state: jax.Array, uniform: jax.Array, q: float
) -> jax.Array:
    """
    With probability q choose a uniformly random nonzero off-diagonal neighbor.
    An isolated state stays fixed. ``uniform`` supplies two independent U(0, 1) draws.
    """
    _, elements, flips = connected(operator, state)
    valid = elements != 0
    index = jnp.argmax(jnp.cumsum(valid) > uniform[1] * valid.sum())
    return jnp.where((uniform[0] < q) & valid.any(), state ^ flips[index], state)


def hamiltonian_values(
    amplitude: Amplitude,
    theta: jax.Array,
    state: jax.Array,
    operator: PauliLocal,
    q: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Return psi, its holomorphic gradient, H psi and the unnormalized sampling
    density on a 0/1 basis configuration. For q > 0 the incoming contribution
    from each connected state is its Born weight divided by its own degree.
    """
    diagonal, elements, flips = connected(operator, state)
    value, derivative = jax.value_and_grad(amplitude, holomorphic=True)(theta, state)
    neighbors = state ^ flips
    neighbor_values = jax.vmap(amplitude, (None, 0))(theta, neighbors)
    hpsi = diagonal * value + elements @ neighbor_values
    density = jnp.abs(value) ** 2
    if q:
        valid = elements != 0
        degrees = jax.vmap(lambda s: jnp.count_nonzero(connected(operator, s)[1]))(
            neighbors
        )
        incoming = jnp.sum(
            valid * jnp.abs(neighbor_values) ** 2 / jnp.maximum(1, degrees)
        )
        density = (1 - q * valid.any()) * density + q * incoming
    return value, derivative, hpsi, density


def born_moments(
    amplitudes: jax.Array,
    derivatives: jax.Array,
    hpsi: jax.Array,
    counts: jax.Array,
) -> Moments:
    """
    Standard covariance of the log scores and local energies on Born samples.
    Subtract an anchor before centering so identical rows cancel exactly.
    Counts allow lossless grouping of repeated samples.
    """
    mass = counts / counts.sum()
    scores = derivatives / amplitudes[:, None]
    energies = hpsi / amplitudes
    scores -= scores[:1]
    differences = energies - energies[0]
    centered = scores - mass @ scores
    mean_difference = mass @ differences
    residual = differences - mean_difference
    rows = centered.conj() * residual[:, None]
    return Moments(
        centered.conj().T @ (mass[:, None] * centered),
        mass @ rows,
        rows,
        mean_difference + energies[0],
        jnp.ones_like(mass),
    )


def blurred_moments(
    amplitudes: jax.Array,
    derivatives: jax.Array,
    hpsi: jax.Array,
    density: jax.Array,
    counts: jax.Array,
) -> Moments:
    """
    Self-normalized TDVP moments on blurred samples, using ``psi / sqrt(density)``
    and the same scaling for its derivative and H psi. Take products without
    dividing by psi so the derivative at a node contributes. The common factor
    from the finite-sample covariance correction cancels in the TDVP solve.
    """
    mass = counts / counts.sum()
    scale = jnp.sqrt(density)
    a, d, h = amplitudes / scale, derivatives / scale[:, None], hpsi / scale
    weights = jnp.abs(a) ** 2
    norm = mass @ weights
    overlap = (mass * a.conj()) @ d / norm
    energy = (mass * a.conj()) @ h / norm
    centered = d - a[:, None] * overlap
    residual = h - a * energy
    rows = centered.conj() * residual[:, None] / norm
    return Moments(
        centered.conj().T @ (mass[:, None] * centered) / norm,
        mass @ rows,
        rows,
        energy,
        weights,
    )


def schmitt_velocity(
    moments: Moments,
    counts: jax.Array,
    snr_cutoff: float | jax.Array,
    rcond: float = 1e-14,
    smooth_cutoff: float = 1e-10,
) -> jax.Array:
    """
    Solve the real-coordinate TDVP equations Re(S) theta_dot = Im(F) with
    Schmitt spectral and force SNR filtering. The signal is compared to the
    standard error of its mean, including multiplicities from grouped samples.
    """
    metric = moments.metric.real
    eigenvalues, vectors = jnp.linalg.eigh((metric + metric.T) / 2)
    projected_force = vectors.T @ moments.force
    active = eigenvalues > rcond * eigenvalues[-1]
    safe_eigenvalues = jnp.where(active, eigenvalues, 1)
    spectral = 1 / (1 + (smooth_cutoff * eigenvalues[-1] / safe_eigenvalues) ** 6)
    projected_rows = moments.force_rows @ vectors
    n = counts.sum()
    variance = (counts / n) @ (jnp.abs(projected_rows - projected_force) ** 2)
    signal = jnp.abs(projected_force) ** 6
    noise = (snr_cutoff**2 * variance / n) ** 3
    total = signal + noise
    snr_filter = jnp.where(snr_cutoff == 0, 1, signal / jnp.where(total > 0, total, 1))
    return vectors @ (
        active * spectral * snr_filter * projected_force.imag / safe_eigenvalues
    )
