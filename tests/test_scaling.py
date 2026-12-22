"""Independent references for fixed-window collapse and grouped resampling."""

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
import tensorcircuit as tc

from tencirlab.scaling import bootstrap_resample, neighbor_collapse, spline_collapse


def test_leave_one_size_out_spline_on_common_support():
    grid = np.array([-1.3, -0.9, -0.64, -0.1, 0.2, 0.8, 1.1])
    x = np.array([grid, 0.9 * grid + 0.31, grid - 0.4])
    y = np.cos(1.5 * x) + np.arange(3)[:, None] * (0.12 + 0.03 * x)
    curves = [CubicSpline(xx, yy) for xx, yy in zip(x, y)]
    errors = []
    for i, (row, values) in enumerate(zip(x, y)):
        for point, value in zip(row, values):
            peers = [
                curve(point)
                for j, curve in enumerate(curves)
                if i != j and x[j, 0] <= point <= x[j, -1]
            ]
            if peers:
                errors.append((value - np.mean(peers)) ** 2)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = spline_collapse(x, y, min_points=len(errors))
        excluded = spline_collapse(x, y, min_points=len(errors) + 1)
    np.testing.assert_allclose(actual, np.mean(errors), atol=1e-13)
    assert float(excluded) == 1e6


def test_disjoint_windows_have_a_finite_simplex_penalty():
    grid = np.linspace(-1.0, 1.0, 5)
    profiles = np.stack((grid**2, grid**3))

    def objective(shift):
        x = np.stack((grid, grid + shift[0]))
        return float(spline_collapse(x, profiles, penalty=250.0))

    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        result = minimize(
            objective, [5.0], method="Nelder-Mead", options={"maxiter": 50}
        )
    assert result.success
    assert result.fun == 250.0


def test_bootstrap_shared_and_independent_units():
    data = np.array([[0.25, 1.5, 2.75, 4.5], [4.5, 1.5, -3.0, 3.0]])
    draws = np.array([[1, 0, 3, 1], [2, 2, 0, 3]])
    shared = np.array([data[:, row].mean(axis=1) for row in draws])
    independent = [obs[idx].mean() for obs, idx in zip(data, draws)]
    np.testing.assert_allclose(bootstrap_resample(data, draws[:, None, :]), shared)
    np.testing.assert_allclose(bootstrap_resample(data, draws), independent)
    ragged = np.array([[1, 3, 4, 4], [3, 0, 2, 4]])
    expected = [data[0, [1, 3]].mean(), data[1, [3, 0, 2]].mean()]
    np.testing.assert_allclose(bootstrap_resample(data, ragged), expected)


def test_neighbor_collapse_matches_scalar_linear_interpolation():
    x = np.array([0.5, 2.1, -1.0, 1.1, 0.0, 3.4], dtype=np.float32)
    y = np.cos(x)
    order = np.argsort(x)
    expected = [
        (y[b] - np.interp(x[b], x[[a, c]], y[[a, c]])) ** 2
        for a, b, c in zip(order, order[1:], order[2:])
    ]
    actual = neighbor_collapse(jnp.array(x), jnp.array(y))
    np.testing.assert_allclose(actual, np.mean(expected), rtol=2e-6)
