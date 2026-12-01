"""Check parity, fermionic swaps, bond embedding, and complex differentiation."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.peps import PEPS
from tencirlab.vmc import scores


def test_fermionic_plaquette():
    model = PEPS(2, 2, 2)
    theta = model.random_parameters(jax.random.key(7))
    state = jnp.array([0, 1, 1, 0])
    a, b, c, d = map(np.asarray, model.tensors(theta))
    expected = sum(
        (-1) ** left
        * a[0, 0, bottom, 0, left]
        * b[1, bottom, 0, 0, right]
        * c[1, 0, top, left, 0]
        * d[0, top, 0, right, 0]
        for bottom, top, left, right in product(range(2), repeat=4)
    )
    amplitude = model.amplitude(theta, state)
    np.testing.assert_allclose(amplitude, expected, atol=1e-7)
    assert model.amplitude(theta, state.at[0].set(1)) == 0

    larger = PEPS(2, 2, 4)
    np.testing.assert_allclose(
        larger.amplitude(larger.embed(theta, model), state), amplitude, atol=1e-7
    )
    direction = jax.random.normal(jax.random.key(9), theta.shape)
    step = 1e-3
    derivative = (
        model.amplitude(theta + step * direction, state)
        - model.amplitude(theta - step * direction, state)
    ) / (2 * step)
    np.testing.assert_allclose(
        scores(model.amplitude, theta, state) @ direction,
        derivative / amplitude,
        atol=2e-4,
    )
