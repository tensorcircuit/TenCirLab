"""Check parity, fermionic swaps, bond embedding, and complex differentiation."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.peps import PEPS, BoundaryMPS, _absorb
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


def test_boundary_mps_against_exact_path():
    model = PEPS(4, 4, 2)
    boundary = BoundaryMPS(model, 16)
    theta = model.random_parameters(jax.random.key(3))
    state = (jax.random.permutation(jax.random.key(5), 16) < 8).astype(jnp.int32)
    amplitude = model.amplitude(theta, state)
    np.testing.assert_allclose(boundary.amplitude(theta, state), amplitude, rtol=1e-4)

    # hopping moves within a row, across rows, and over the top band
    flips = np.zeros((3, 16), np.int32)
    for g, (i, j) in enumerate(((0, 1), (5, 9), (10, 14))):
        flips[g, [i, j]] = 1
    flips = jnp.asarray(flips)
    exact = jax.vmap(model.amplitude, (None, 0))(theta, state ^ flips) / amplitude
    np.testing.assert_allclose(boundary.ratios(theta, state, flips), exact, rtol=1e-4)
    np.testing.assert_allclose(
        boundary.scores(theta, state),
        scores(model.amplitude, theta, state),
        rtol=1e-3,
        atol=1e-3,
    )
    # truncation below the exact bond is an approximation, not a failure
    small = BoundaryMPS(model, 2).amplitude(theta, state)
    assert 0 < abs(small / amplitude - 1) < 1


def test_variational_row_compression():
    rng = np.random.default_rng(137)

    def random_tensor(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def dense(sites):
        state = sites[0, 0]
        for site in sites[1:]:
            state = np.tensordot(state, site, axes=1)
        return state[..., 0]

    mps = random_tensor((8, 2, 2, 2))
    row = random_tensor((8, 2, 2, 2, 2))
    row_product = np.einsum("xadb,xlrdu->xalubr", mps, row).reshape((8, 4, 2, 4))
    target = dense(row_product)
    errors = []
    for sweeps in (0, 1):
        fitted = _absorb(jnp.asarray(mps), jnp.asarray(row), 2, sweeps)
        errors.append(np.linalg.norm(dense(np.asarray(fitted)) - target))
    assert errors[1] < errors[0]
