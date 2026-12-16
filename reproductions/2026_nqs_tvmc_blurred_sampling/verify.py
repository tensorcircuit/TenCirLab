"""Check Figure 5 against an analytic spin and a physical-basis matrix exponential."""

import argparse
from functools import reduce
from itertools import product

import numpy as np
from scipy.linalg import expm

from tencirlab._reproduction_io import add_output_argument, output_directory


def square_operators():
    paulis = (
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )

    def interaction(i, j):
        return (
            sum(
                reduce(np.kron, (p if k in (i, j) else np.eye(2) for k in range(4)))
                for p in paulis
            )
            / 4
        )

    vertical = interaction(0, 1) + interaction(2, 3)
    horizontal = interaction(0, 2) + interaction(1, 3)
    basis = np.array([bits for bits in product((0, 1), repeat=4) if sum(bits) == 2])
    indices = basis @ np.array([8, 4, 2, 1])
    sector = np.ix_(indices, indices)
    gauge = 1 - 2 * (basis[:, 0] ^ basis[:, 3])
    return (
        (vertical + horizontal)[sector],
        (horizontal - vertical)[sector],
        interaction(0, 1)[sector],
        gauge,
    )


def verify(results):
    single_times = results["1_times"]
    single_exact = -np.sin(2 * single_times)
    np.testing.assert_allclose(results["1_exact"], single_exact, atol=1e-12)
    np.testing.assert_allclose(results["1_blurred"], single_exact, atol=1e-10)

    h0, h, observable, gauge = square_operators()
    psi = gauge * results["4_initial"]
    np.testing.assert_allclose(np.linalg.norm(psi), 1, atol=1e-12)
    energy = np.vdot(psi, h0 @ psi).real
    np.testing.assert_allclose(energy, -2, rtol=0, atol=5e-3)
    times = results["4_times"]
    points = np.linspace(0, len(times) - 1, 12, dtype=int)
    states = np.stack([expm(-1j * t * h) @ psi for t in times[points]])
    exact = np.einsum("ti,ij,tj->t", states.conj(), observable, states).real
    np.testing.assert_allclose(results["4_exact"][points], exact, atol=1e-12)
    np.testing.assert_allclose(results["4_blurred"], results["4_exact"], atol=1e-4)

    for n in (1, 4):
        prefix = str(n)
        err = abs(results[prefix + "_standard"] - results[prefix + "_exact"])
        if abs(results[prefix + "_times"][-1] - {1: 2, 4: 6}[n]) < 1e-12:
            assert err.max() > 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    directory = output_directory(parser, __file__, args.out)
    with np.load(directory / "results.npz") as results:
        verify(results)


if __name__ == "__main__":
    main()
