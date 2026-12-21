"""Compare the sampled response on four sites with exact Lindblad evolution."""

import argparse

import numpy as np
from scipy.sparse.linalg import expm_multiply
import tensorcircuit as tc

from main import ALPHAS, SCALES, compute, setup
from tencirlab._reproduction_io import add_output_argument, output_directory


def exact_response(n_sites, times):
    tc.set_backend("jax")
    edges, couplings, _, threshold, sites, labels, coupling = setup(n_sites)
    one_site = np.eye(n_sites, dtype=int)
    interactions = np.zeros((len(edges), n_sites), dtype=int)
    interactions[np.arange(len(edges))[:, None], edges] = 3
    hamiltonian = (
        np.concatenate([one_site, interactions]).tolist(),
        np.concatenate([np.ones(n_sites), couplings]),
    )
    circuit = tc.Circuit(n_sites)
    for i in range(n_sites):
        circuit.h(i)  # pylint: disable=no-member
    for i, j in edges:
        circuit.cz(int(i), int(j))  # pylint: disable=no-member
    psi = np.asarray(circuit.state(), dtype=np.complex128)
    rho = np.outer(psi, psi.conj()).ravel()
    observable = np.zeros(n_sites, dtype=int)
    observable[sites] = labels
    matrix = np.asarray(tc.quantum.PauliStringSum2Dense([observable.tolist()], [1]))
    readout = matrix.T.reshape(-1)
    curves = []
    for alpha in ALPHAS:
        jumps = [
            ([(p * one_site[i]).tolist()], [np.sqrt(alpha * threshold[i] / 4)])
            for i in range(n_sites)
            for p in (1, 2, 3)
        ]
        structures, rates = tc.quantum.Lindblad2PauliStringSum(hamiltonian, jumps)
        generator = np.asarray(tc.quantum.PauliStringSum2Dense(structures, rates))
        np.testing.assert_allclose(
            (readout @ generator @ rho).real, 2 * coupling, rtol=1e-6
        )
        evolved = expm_multiply(
            generator.astype(np.complex128),
            rho,
            start=0,
            stop=times[-1],
            num=len(times),
        )
        curves.append((evolved @ readout).real)
    return np.stack(curves, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    with np.load(out / "figure2a.npz", allow_pickle=False) as data:
        mean, sem = np.asarray(data["mean"]), np.asarray(data["sem"])
        np.testing.assert_array_equal(mean[0], 0)
        np.testing.assert_array_equal(sem[0], 0)
        np.testing.assert_allclose(data["alphas"], ALPHAS)
        assert np.all(np.isfinite(mean))
        assert np.all(sem >= 0)
    small = compute(**SCALES["test"])
    exact = exact_response(SCALES["test"]["sites"], small["times"])
    error = np.abs(small["mean"] - exact)
    worst = np.max(error[1:] / small["sem"][1:])
    assert worst < 6
    print(f"Exact-density check: worst error {worst:.2f} SEM.")


if __name__ == "__main__":
    main()
