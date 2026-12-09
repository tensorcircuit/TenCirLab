"""Independent six-qubit enumeration, Dirichlet quadrature and figure checks."""

import argparse
from functools import reduce

import jax
import numpy as np
from scipy.special import roots_jacobi
import tensorcircuit as tc

from tencirlab import projected_ensembles as pe
from tencirlab._reproduction_io import add_output_argument, output_directory


def verify_moments():
    """Compare Eq. (52) to integration over four complex-Haar intensities."""
    theta_in, theta_out = 0.63, 0.78
    rng = np.random.default_rng(21)
    state = rng.normal(size=64) + 1j * rng.normal(size=64)
    state /= np.linalg.norm(state)
    c, s = np.cos(theta_out / 2), np.sin(theta_out / 2)
    rotation = reduce(np.kron, [np.array([[c, -s], [s, c]])] * 4)
    columns = state.reshape(4, 16) @ rotation
    i, j = np.triu_indices(4)
    basis = np.eye(16).reshape(4, 4, 16)
    sym = (basis[i, j] + basis[j, i]) / np.sqrt(2 * (1 + (i == j).astype(int)))[:, None]
    full = np.zeros((16, 16), dtype=complex)
    for v in columns.T:
        copies = np.kron(v, v)
        full += np.outer(copies, copies.conj()) / np.vdot(v, v)
    np.testing.assert_allclose(
        pe.rotated_bath_moment(state, theta_out, 2), sym @ full @ sym.T, atol=1e-12
    )

    c, s = np.cos(theta_in / 2), np.sin(theta_in / 2)
    product = reduce(np.kron, [[c, s], [-s, c]] * 3)
    labels = [k.bit_count() for k in range(64)]
    charge = np.bincount(labels, weights=product**2)
    mean = (charge / np.bincount(labels))[labels].reshape(4, 16)
    nodes, weights = [], []
    for exponent in (2, 1, 0):
        x, w = roots_jacobi(32, exponent, 0)[:2]
        nodes.append((1 + x) / 2)
        weights.append(w / w.sum())
    a, b, c = np.meshgrid(*nodes, indexing="ij")
    draws = np.stack(
        [a, (1 - a) * b, (1 - a) * (1 - b) * c, (1 - a) * (1 - b) * (1 - c)], axis=-1
    ).reshape(-1, 4)
    measure = reduce(np.kron, weights)
    diagonal = np.zeros(len(i))
    for joint in (mean @ rotation**2).T:
        y = draws * joint
        diagonal += (
            4
            * (1 + (i != j).astype(int))
            * (measure @ (y[:, i] * y[:, j] / y.sum(axis=1)[:, None]))
        )
    np.testing.assert_allclose(
        pe.charge_scrooge_spectrum(charge, theta_out, 2), diagonal, atol=1e-12, rtol=0
    )


def verify_figures(directory):
    """Compare default-scale results to the published fits and approximate markers."""
    with np.load(directory / "distances.npz") as data:
        grid = np.mean(data["sweep"], axis=1)
        dynamics = np.asarray(data["dynamics"])
        plateau = dynamics[:, :, -3:].mean(axis=(1, 2))
        n10 = np.flatnonzero(np.asarray(data["circuit_sizes"]) == 10).item()
        readouts = np.searchsorted(data["depths"], [1, 8, 16])
        transient = dynamics[n10][:, readouts].mean(axis=0)
        # Graphical readings and finite circuit ensembles in both curves.
        np.testing.assert_allclose(transient, [0.720, 0.224, 0.113], atol=0.045, rtol=0)
        print(f"N=10 transient at t=1,8,16: {transient}")
        curve = grid.mean(axis=(1, 2))
        np.testing.assert_allclose(plateau, [0.188, 0.0991, 0.0508, 0.0260], rtol=0.10)
        np.testing.assert_allclose(curve[[0, -1]], [0.0902, 0.00342], rtol=0.20)
        assert (np.diff(grid, axis=0) < 0).all()
        for sizes, values, expected in (
            (data["circuit_sizes"], plateau, -0.49),
            (data["sweep_sizes"], curve, -0.48),
        ):
            slope = np.polyfit(sizes, np.log2(values), 1)[0]
            np.testing.assert_allclose(slope, expected, atol=0.06)
            print(f"N={sizes}, log2 slope {slope:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    verify_moments()
    verify_figures(out)
