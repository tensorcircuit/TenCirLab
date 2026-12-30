"""Likelihood, gradient step, and training of real MPS Born machines."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tencirlab import born_machine


@pytest.fixture(name="x64", autouse=True)
def fixture_x64():
    with jax.enable_x64(True):
        yield


def dense(tensors):
    psi = jnp.ones((1, 1))
    for tensor in tensors:
        psi = jnp.einsum("xl,lar->xar", psi, tensor).reshape(-1, tensor.shape[2])
    return psi[:, 0]


def strings(sites, dim=2):
    return np.array(list(itertools.product(range(dim), repeat=sites)))


@pytest.mark.parametrize("dim", [2, 3])
def test_log_probability_matches_dense_born_rule(dim):
    tensors = born_machine.random_mps(jax.random.key(3), 5, 4, dim)
    exact = dense(tensors) ** 2
    np.testing.assert_allclose(exact.sum(), 1)
    np.testing.assert_allclose(
        jnp.exp(born_machine.log_probability(tensors, strings(5, dim))), exact
    )


def test_impossible_strings_have_zero_probability():
    """Sites one and three are deterministic, so most strings have no amplitude."""
    fixed = jnp.array([[[1.0], [0.0]]])
    free = jnp.array([[[0.6], [0.8]]])
    tensors = (free, fixed, free, fixed)
    data = strings(4)
    value = born_machine.log_probability(tensors, data)
    np.testing.assert_allclose(jnp.exp(value), dense(tensors) ** 2)
    np.testing.assert_array_equal(jnp.isneginf(value), data[:, [1, 3]].any(axis=1))


def test_two_site_step_follows_the_likelihood_gradient():
    """On two sites a loop is two steps along the autodiff gradient of the dense NLL."""
    data = np.array([[0, 1], [0, 1], [1, 0], [1, 1]])
    index = data @ np.array([2, 1])
    rate = 0.01

    def nll(psi):
        return -jnp.mean(jnp.log(psi[index] ** 2 / jnp.sum(psi**2)))

    tensors = born_machine.random_mps(jax.random.key(5), 2, 2)
    psi = dense(tensors)
    for _ in range(2):
        ascent = -jax.grad(nll)(psi) / 2
        ascent /= min(1, jnp.linalg.norm(ascent) / 4**0.25)
        psi = psi + 2 * rate * ascent
        psi /= jnp.linalg.norm(psi)
    state, value = born_machine.train_loop(born_machine.pad(tensors, 2), data, rate)
    np.testing.assert_allclose(dense(born_machine.unpad(state)), psi, atol=1e-12)
    np.testing.assert_allclose(value, nll(psi))


def test_training_learns_a_uniform_set_and_stays_canonical():
    """With enough bond dimension the NLL approaches the entropy of the data."""
    data = strings(6)[[0, 9, 18, 27, 36, 45, 54, 63]]
    state = born_machine.pad(born_machine.random_mps(jax.random.key(1), 6, 2), 8)
    for rate in [0.05] * 40 + [0.005] * 40:
        state, nll = born_machine.train_loop(state, data, rate)
    tensors = born_machine.unpad(state)
    np.testing.assert_allclose(nll, np.log(8), atol=2e-3)
    np.testing.assert_allclose(jnp.sum(dense(tensors) ** 2), 1)
    for tensor in tensors[1:]:
        gram = np.einsum("lar,mar->lm", tensor, tensor)
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-10)


def test_bonds_grow_across_constant_sites():
    """The null vectors of the split let correlations build up across blank sites."""
    bits = np.random.default_rng(0).integers(2, size=(200, 4))
    data = np.concatenate([bits, np.zeros((200, 20), int), bits], axis=1)
    state = born_machine.pad(born_machine.random_mps(jax.random.key(0), 28, 2), 16)
    for _ in range(3):
        state, nll = born_machine.train_loop(state, data, 0.05)
    assert nll < 3.5
