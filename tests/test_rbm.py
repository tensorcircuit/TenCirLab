"""Binary RBM marginalization, scores, and contrastive divergence."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from tencirlab import rbm


def test_binary_rbm_partition_and_gradient():
    visible = np.array(list(product((0, 1), repeat=3)))
    hidden = np.array(list(product((0, 1), repeat=2)))
    model = rbm.RBM(
        jnp.array([0.2, -0.3, 0.1]),
        jnp.array([0.4, -0.2]),
        jnp.array([[0.5, -0.2], [0.1, 0.3], [-0.4, 0.6]]),
    )
    joint_log_weights = (
        (visible @ model.visible_bias)[:, None]
        + (hidden @ model.hidden_bias)[None, :]
        + visible @ model.weights @ hidden.T
    )
    expected = logsumexp(joint_log_weights, axis=1)
    np.testing.assert_allclose(rbm.log_weight(model, visible), expected, atol=2e-7)
    np.testing.assert_allclose(
        rbm.log_partition(model, block_bits=2), logsumexp(expected)
    )
    score = jax.grad(rbm.log_weight)(model, jnp.asarray(visible[-1]))
    posterior = np.exp(joint_log_weights[-1] - expected[-1]) @ hidden
    np.testing.assert_allclose(score.hidden_bias, posterior, atol=2e-7)
    np.testing.assert_allclose(
        score.weights, np.outer(visible[-1], posterior), atol=2e-7
    )


def test_binary_rbm_cd_update():
    model = rbm.RBM(
        jnp.array([0.1, -0.3, 0.0]),
        jnp.array([0.2, -0.4]),
        jnp.array([[0.1, 0.3], [0.2, -0.4], [-0.3, 0.2]]),
    )
    data = np.eye(3, dtype=np.float32)
    key = jax.random.key(27)
    _, batch_key, chain_key = jax.random.split(key, 3)
    _, hidden_key, visible_key = jax.random.split(chain_key, 3)
    batch = data[jax.random.randint(batch_key, (16,), 0, len(data))]
    weights = np.asarray(model.weights)
    hidden_bias, visible_bias = np.asarray(model.hidden_bias), np.asarray(
        model.visible_bias
    )
    positive = 1 / (1 + np.exp(-(batch @ weights + hidden_bias)))
    hidden = np.asarray(jax.random.bernoulli(hidden_key, positive), dtype=np.float32)
    logits = hidden @ weights.T + visible_bias
    rebuilt = np.asarray(
        jax.random.bernoulli(visible_key, 1 / (1 + np.exp(-logits))), dtype=np.float32
    )
    negative = 1 / (1 + np.exp(-(rebuilt @ weights + hidden_bias)))
    expected = rbm.RBM(
        visible_bias + 0.3 * (batch - rebuilt).mean(axis=0),
        hidden_bias + 0.3 * (positive - negative).mean(axis=0),
        weights + 0.3 * (batch.T @ positive - rebuilt.T @ negative) / len(batch),
    )
    model, _, nll = rbm.fit_cd(model, data, key, 0.3, 1, 16)
    for actual, ref in zip(model, expected):
        np.testing.assert_allclose(actual, ref, atol=5e-8)
    np.testing.assert_allclose(nll, np.logaddexp(0, (1 - 2 * batch) * logits).mean())


def test_spin_amplitude_matches_explicit_hidden_sum():
    model = rbm.RBM(
        jnp.array([0.1j, -0.2]),
        jnp.array([-0.3j, 0.1]),
        jnp.array([[0.2j, 0.21], [0.3, 0.4j]]),
    )
    spins = jnp.array([1, -1])
    hidden = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    expected = np.exp(
        spins @ model.visible_bias
        + hidden @ (spins @ model.weights + model.hidden_bias)
    ).sum()
    np.testing.assert_allclose(rbm.spin_amplitude(model, spins), expected, atol=1e-7)
