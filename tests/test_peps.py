"""Check parity, fermionic swaps, bond embedding, and complex differentiation."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.peps import PEPS, BoundaryMPS, _absorb
from tencirlab.vmc import sample_sweeps, scores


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

    # every nearest-neighbour hop, including the last column and the top band
    bonds = [(i, i + 1) for i in range(16) if i % 4 < 3] + [
        (i, i + 4) for i in range(12)
    ]
    flips = np.zeros((len(bonds), 16), np.int32)
    for g, (i, j) in enumerate(bonds):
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
    shared_scores, shared_ratios = boundary.estimators(theta, state, flips)
    np.testing.assert_allclose(shared_ratios, exact, rtol=1e-4)
    np.testing.assert_allclose(
        shared_scores, boundary.scores(theta, state), rtol=1e-10, atol=1e-12
    )
    # truncation below the exact bond is an approximation, not a failure
    small = BoundaryMPS(model, 2).amplitude(theta, state)
    assert 0 < abs(small / amplitude - 1) < 1


def test_boundary_mps_structured_product_state():
    # the incoming boundary is orthogonal to the row product on a suffix
    model = PEPS(4, 4, 2)
    vertical = ["1001", "0000", "1001"]
    theta = np.zeros(model.nparams, complex)
    occupation = []
    for i, (coordinates, offset) in enumerate(zip(model.coordinates, model.offsets)):
        y, x = divmod(i, 4)
        down = int(vertical[y - 1][x]) if y > 0 else 0
        up = int(vertical[y][x]) if y < 3 else 0
        parity = (down + up) % 2
        theta[offset + coordinates.index((parity, 0, 0, down, up))] = 1
        occupation.append(parity)
    theta, state = jnp.asarray(theta), jnp.asarray(occupation)
    flips = jnp.zeros((1, 16), jnp.int32).at[0, :2].set(1)
    boundary = BoundaryMPS(model, 4)
    np.testing.assert_allclose(
        boundary.amplitude(theta, state), model.amplitude(theta, state), atol=1e-12
    )
    np.testing.assert_allclose(boundary.ratios(theta, state, flips), 0, atol=1e-12)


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
    mps[0, 1:], mps[-1, :, :, 1:] = 0, 0
    row = random_tensor((8, 2, 2, 2, 2))
    row[0, 1:], row[-1, :, 1:] = 0, 0
    row_product = np.einsum("xadb,xlrdu->xalubr", mps, row).reshape((8, 4, 2, 4))
    target = dense(row_product)
    errors = []
    for sweeps in (0, 1):
        fitted = _absorb(jnp.asarray(mps), jnp.asarray(row), 2, sweeps)
        errors.append(np.linalg.norm(dense(np.asarray(fitted)) - target))
    assert errors[1] < errors[0]


def test_sequential_sweep_samples_born_distribution():
    model = PEPS(3, 3, 2)
    boundary = BoundaryMPS(model, 4)
    theta = model.random_parameters(jax.random.key(1))
    states = jnp.array([c for c in product((0, 1), repeat=9) if sum(c) == 4])
    weights = jnp.abs(jax.vmap(model.amplitude, (None, 0))(theta, states)) ** 2
    exact = weights @ states / weights.sum()
    chains = jnp.tile(states[0], (2048, 1))
    sweep = jax.jit(lambda s, k: sample_sweeps(boundary.sweep, theta, s, k, 12))
    sampled, accepted, _ = sweep(chains, jax.random.key(2))
    np.testing.assert_array_equal(sampled.sum(axis=1), 4)
    np.testing.assert_allclose(sampled.mean(axis=0), exact, atol=0.04)
    assert 0 < accepted < 1


def test_real_bands_and_padded_scores():
    model = PEPS(3, 2, 2, fermionic=False)
    boundary = BoundaryMPS(model, 4)
    theta = jnp.linspace(0.3, 1.1, model.nparams)
    state = jnp.array([0, 1, 1, 0, 0, 1])
    # Unsorted, repeated flips, including the last row and a vertical edge.
    flips = jnp.array(
        [
            [0, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 1],
        ]
    )
    value, grad = jax.value_and_grad(model.amplitude)(theta, state)
    exact = jax.vmap(model.amplitude, (None, 0))(theta, state ^ flips) / value
    evaluate = jax.jit(boundary.estimators)
    for params, expected in (
        (theta, grad / value),
        (boundary.padded(theta), boundary.padded(grad / value)),
    ):
        score, ratios = evaluate(params, state, flips)
        assert score.dtype == theta.dtype
        np.testing.assert_allclose(score, expected, rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(ratios, exact, rtol=2e-4, atol=2e-5)


def test_boundary_fit_across_real_and_complex_dtypes():
    """Two rows fit (3, 9), the third needs truncation (27 > 12)."""
    model = PEPS(6, 6, 3, fermionic=False)
    boundary = BoundaryMPS(model, 12)
    state = jnp.indices((6, 6)).sum(axis=0).ravel() % 2
    flips = jnp.zeros((2, 36), state.dtype).at[0, :2].set(1).at[1, -7::6].set(1)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        theta = jnp.asarray(np.random.default_rng(123).normal(size=model.nparams) / 3)
        estimate = jax.jit(boundary.estimators)
        amplitude = jax.jit(boundary.amplitude)
        complex_theta = theta.astype(jnp.complex128)
        np.testing.assert_allclose(
            amplitude(theta, state), amplitude(complex_theta, state), rtol=1e-9
        )
        real = estimate(theta, state, flips)
        reference = estimate(complex_theta, state, flips)
        for actual, expected in zip(real, reference):
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_paper_size_layout(monkeypatch):
    def unexpected_search(*args, **kwargs):
        raise AssertionError("boundary contraction requested an exact path")

    monkeypatch.setattr("opt_einsum.contract_path", unexpected_search)
    model = PEPS(32, 32, 8, fermionic=False)
    assert model.nparams == 7_496_192
    boundary = BoundaryMPS(model, 24)
    shape = jax.eval_shape(
        boundary.padded, jax.ShapeDtypeStruct((model.nparams,), jnp.float32)
    )
    assert shape.shape == (32, 32, 2, 8, 8, 8, 8)
