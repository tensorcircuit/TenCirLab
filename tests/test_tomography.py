"""Compare local-basis likelihoods and phase updates with dense calculations."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab import tomography


def test_rotated_phase_likelihood_and_natural_gradient():
    bits = np.array(list(product((0, 1), repeat=3)), dtype=np.float32)
    h = np.array([[1, 1], [1, -1]], dtype=np.float32) / np.sqrt(2)
    y = h @ np.diag([1, -1j])
    dense = np.kron(np.kron(h, y), np.eye(2))
    terms, coefficients = tomography.local_basis_terms(
        jnp.asarray(bits, dtype=jnp.uint8), (0, 1), jnp.asarray(np.kron(h, y))
    )
    logits = np.linspace(-0.4, 0.5, len(bits), dtype=np.float32)
    angle = np.array([0.2, 1.3, -0.7], dtype=np.float32)
    powers = np.array([4, 2, 1])
    amplitude = logits[np.asarray(terms) @ powers]

    def phase_weight(p, s):
        return s @ p

    def dense_nll(p):
        vector = np.exp(0.5 * (logits + 1j * (bits @ p)))
        return -np.log(np.abs(dense @ vector) ** 2)

    def sparse_nll(p):
        return -tomography.rotated_log_weight(
            coefficients, amplitude, phase_weight(p, terms)
        )

    np.testing.assert_allclose(sparse_nll(angle), dense_nll(angle), atol=5e-7)
    eye = np.eye(len(angle), dtype=np.float64)
    delta = 1e-5
    derivative = np.stack(
        [
            (dense_nll(angle + delta * e) - dense_nll(angle - delta * e)) / (2 * delta)
            for e in eye
        ],
        axis=1,
    )
    np.testing.assert_allclose(
        jax.jacrev(sparse_nll)(angle), derivative, atol=5e-7, rtol=2e-6
    )

    counts = np.arange(1, 9)
    weights = counts / counts.sum()
    fisher = derivative.T @ (weights[:, None] * derivative)
    direction = np.linalg.solve(fisher + 0.01 * eye, derivative.T @ weights)
    factor = 0.2 / max(0.2, np.sqrt(direction @ fisher @ direction))
    fitted = tomography.fit_rotated_phase(
        phase_weight,
        jnp.asarray(angle),
        terms,
        coefficients,
        amplitude,
        counts,
        1,
        0.01,
        0.2,
    )
    np.testing.assert_allclose(fitted, angle - factor * direction, atol=5e-7)
