"""Main-path checks for the inverse-free tangent-space fit."""

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.shift_invert import shift_invert_step


def test_shift_invert_matches_rectangular_least_squares():
    state = jnp.array([0.6, 0.0, 0.8, 0.0])
    tangents = jnp.array([[-0.8, 0], [0, 1], [0.6, 0], [0, 0]])
    shifted = jnp.array(
        [[1.1, 0.4, 0, 0], [0.4, -0.5, 0, 0.3], [0, 0, -1.3, 0.4], [0, 0.3, 0.4, 2]]
    )
    update = jax.jit(shift_invert_step)
    actual = update(state, shifted @ state, shifted @ tangents, 1.0)

    design = np.column_stack((shifted @ tangents, -shifted @ state))
    solution = np.linalg.lstsq(design, -np.asarray(state), rcond=None)[0]
    np.testing.assert_allclose(actual.velocity, solution[:-1], atol=1e-6)
    np.testing.assert_allclose(actual.multiplier, solution[-1], atol=1e-6)
    np.testing.assert_allclose(
        actual.residual, np.linalg.norm(design @ solution + state) ** 2, atol=1e-6
    )
    residual_gain = (
        2 * (actual.frozen_residual - actual.residual) / actual.second_moment
    )

    def objective(angles):
        psi = state + tangents @ angles
        image = shifted @ psi
        return (psi @ image) / (image @ image)

    directional = jax.jvp(objective, (jnp.zeros(2),), (actual.velocity,))[1]
    np.testing.assert_allclose(directional, -residual_gain, atol=1e-6)
