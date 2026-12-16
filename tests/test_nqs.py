"""Check Hamiltonian blurring and TDVP against exact finite-dimensional sums."""

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp

from tencirlab import nqs, vmc


def test_hamiltonian_blur_recovers_a_node():
    h = tcp.PauliOperator.from_terms(2, [("XI", 1), ("IX", 0.5), ("ZX", 0.5)])
    matrix = h.dense()
    operator = vmc.pauli_local(h)
    basis = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    theta = jnp.array([0, 1 + 0.2j, 0.7, 1j])

    def amplitude(parameters, state):
        return parameters[2 * state[0] + state[1]]

    a, d, hp, density = jax.vmap(
        lambda s: nqs.hamiltonian_values(amplitude, theta, s, operator, 0.5)
    )(basis)
    adjacency = (matrix != 0).astype(float)
    kernel = 0.5 * (np.eye(4) + adjacency / adjacency.sum(axis=0))
    np.testing.assert_allclose(hp, matrix @ theta, atol=1e-7)
    np.testing.assert_allclose(density, kernel @ (np.abs(theta) ** 2), atol=1e-7)
    np.testing.assert_allclose(d, np.eye(4), atol=1e-7)
    assert density[0] > 0

    uniforms = jnp.array([[0.1, 0.25], [0.1, 0.75], [0.9, 0.25], [0.9, 0.75]])

    def draws(state):
        return jax.vmap(lambda u: nqs.hamiltonian_blur(operator, state, u, 0.5))(
            uniforms
        )

    for state_id, blurred in enumerate(jax.vmap(draws)(basis)):
        ids = 2 * blurred[:, 0] + blurred[:, 1]
        np.testing.assert_allclose(jnp.bincount(ids, length=4) / 4, kernel[:, state_id])

    estimated = nqs.blurred_moments(a, d, hp, density, density)
    vector = np.asarray(theta)
    norm = np.vdot(vector, vector).real
    projector = np.eye(4) - np.outer(vector, vector.conj()) / norm
    np.testing.assert_allclose(estimated.metric, projector / norm, atol=1e-7)
    np.testing.assert_allclose(
        estimated.force, projector @ (matrix @ vector) / norm, atol=1e-7
    )
    standard = nqs.born_moments(a[1:], d[1:], hp[1:], abs(a[1:]) ** 2)
    np.testing.assert_array_equal(standard.metric[0], np.zeros(4))
    assert abs(estimated.force[0]) > 0.1


def test_schmitt_velocity_and_grouping():
    a = jnp.array([1, 1j])
    d = jnp.array([[1j], [2 + 1j]])
    hp = jnp.array([0.4j, 0.23 - 0.3j])
    counts = jnp.array([4, 3])
    moments = nqs.born_moments(a, d, hp, counts)
    indices = jnp.array([0, 0, 0, 0, 1, 1, 1])
    expanded = nqs.born_moments(a[indices], d[indices], hp[indices], jnp.ones(7))
    cutoff = 2.0
    v = nqs.schmitt_velocity(moments, counts, cutoff)
    np.testing.assert_allclose(
        v, nqs.schmitt_velocity(expanded, jnp.ones(7), cutoff), atol=1e-7
    )
    mean = np.asarray(expanded.force_rows).mean(axis=0)
    variance = np.asarray(expanded.force_rows).var(axis=0)
    snr_sq = abs(mean) ** 2 * 7 / variance
    expected = mean.imag / moments.metric.real[0, 0] / (1 + (cutoff**2 / snr_sq) ** 3)
    np.testing.assert_allclose(v, expected, atol=1e-7)

    collapsed = nqs.born_moments(a[:1], d[:1], hp[:1], counts[:1])
    np.testing.assert_array_equal(nqs.schmitt_velocity(collapsed, counts[:1], 2), [0])
