"""Check finite-chain and limiting results against independent references."""

import argparse

import numpy as np
from scipy.linalg import expm

from main import ABSORBER, DISORDER, EPSILON, P_UP, U0
from tencirlab._reproduction_io import add_output_argument, output_directory


def check_direct(data):
    length = int(data["length"])
    t = 0.4 * (U0 * (length + 1) ** 3 + 4 * np.sqrt(length))
    eta = np.random.default_rng(20000).uniform(-1, 1, length)
    bonds = np.diag(-np.ones(length - 1), 1)
    expected = 0.0
    for potential, weight in ((DISORDER * eta, P_UP), (np.zeros(length), 1 - P_UP)):
        h = (bonds + bonds.T + np.diag(potential)).astype(complex)
        h[0, 0] -= 1j * ABSORBER
        orbitals = expm(-1j * t * h)[:, length // 2 :]
        gram = orbitals.conj().T @ orbitals
        probabilities = np.linalg.eigvalsh(gram)
        expected += weight * (1 - np.prod(1 - probabilities))
    i = np.flatnonzero(np.isclose(data["markers"], 0.4))[0]
    np.testing.assert_allclose(data["finite"][0, i], expected, atol=1e-9, rtol=0)


def verify(data):
    check_direct(data)
    np.testing.assert_allclose(data["clean"][0], data["clean"][1], atol=4e-10)
    np.testing.assert_allclose(data["crossing"], 1.255, atol=5e-4)
    np.testing.assert_allclose(data["completion"], 2.095, atol=5e-4)
    i = np.flatnonzero(data["markers"] == 1)[0]
    direct, controlled = data["finite"]
    assert controlled[i] > direct[i] > EPSILON
    assert direct[-1] > EPSILON > controlled[-1]
    assert np.all(np.isfinite(data["gain"]))
    if data["length"] == 32:
        gain_at_128 = data["gain"][data["sizes"] == 128]
        np.testing.assert_allclose(np.median(gain_at_128), 117.27, atol=0.1, rtol=0)
        np.testing.assert_allclose(
            [data["gamma"].min(), data["gamma"].max()], [0.530, 1.661], atol=0.025
        )


def main():
    parser = argparse.ArgumentParser()
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    with np.load(out / "observables.npz") as data:
        verify(data)


if __name__ == "__main__":
    main()
