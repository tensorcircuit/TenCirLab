"""Weighted draws on rows with empty outcomes."""

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab._sampling import index_from_weights


def test_index_from_weights_inverts_the_cdf_on_the_support():
    weights = jnp.array([0, 1, 0, 3, 0], dtype=jnp.float32)
    # The last draw stands for one that rounds up to the total weight.
    uniforms = jnp.array([0, 0.24, 0.25, 0.9, 1], dtype=jnp.float32)
    expected = [1, 1, 3, 3, 3]
    batch = jnp.broadcast_to(weights, (5, 5))
    np.testing.assert_array_equal(index_from_weights(batch, uniforms), expected)
    mapped = jax.vmap(index_from_weights, in_axes=(None, 0))(weights, uniforms)
    np.testing.assert_array_equal(mapped, expected)
