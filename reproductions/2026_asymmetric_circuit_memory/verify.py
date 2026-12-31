"""Check the reduced trace against explicit full-qubit sweeps."""

import argparse
import csv
from itertools import permutations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from main import (
    late_correlation,
    sampled_correlations,
    segment_weights,
    trace_over_chain,
)
from tencirlab._reproduction_io import add_output_argument, output_directory


def full_unitaries(gate, sites):
    # pylint: disable=no-member
    matrices = []
    for order in permutations(range(1, sites)):
        circuit = tc.Circuit(sites)
        for site in order:
            if site == sites - 1:
                circuit.multicontrol(site - 1, site, ctrl=[1], unitary=gate)
            else:
                circuit.multicontrol(
                    site - 1, site + 1, site, ctrl=[1, 0], unitary=gate
                )
        matrices.append(np.asarray(circuit.matrix()))
    return np.stack(matrices)


def check_small_trace():
    sites = 5
    gate = jnp.exp(0.37j) * tc.gates.h().tensor  # pylint: disable=no-member
    matrices = full_unitaries(gate, sites)
    basis = np.arange(2**sites)
    signs = 1 - 2 * (basis[None, :] >> np.arange(sites - 2, 0, -1)[:, None] & 1)
    diagonal = np.eye(2**sites) * signs[:, None, :]
    operator = diagonal
    traces = []
    for _ in range(8):
        traces.append(np.einsum("aij,aji->", diagonal, operator).real / signs.size)
        operator = (
            matrices[:, None] @ operator @ matrices[:, None].conj().swapaxes(-1, -2)
        ).mean(axis=0)

    weights = segment_weights(sites, margin=1)
    times = jnp.arange(7)
    reduced = trace_over_chain(gate, weights, sampled_correlations, times, 3)
    expected = (np.array(traces[:-1]) + traces[1:]) / 2
    np.testing.assert_allclose(reduced, expected, atol=3e-13)
    window = trace_over_chain(gate, weights, late_correlation, 2, 5, 3)
    np.testing.assert_allclose(window, np.mean(traces[2:7]), atol=3e-13)


def check_digitized_traces(data):
    source = Path(__file__).resolve().parent / "reference" / "figure3a.csv"
    residuals = []
    with source.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            phase, cycle, expected = map(float, row.values())
            trace = data["traces"][np.argmin(abs(data["phases"] - phase))]
            estimate = np.interp(np.log(cycle), np.log(data["times"]), trace)
            residuals.append(estimate - expected)
    np.testing.assert_allclose(residuals, 0, atol=0.006)
    return np.max(np.abs(residuals))


def check_figure_data(data):
    values = data["occupation"]
    sites = values.shape[1]
    left = (sites - 1) // 2
    right = sites - left - 3
    probability = (np.sqrt(2) - 1) ** (2 * np.arange(right + 1))
    occupation = (np.cumsum(probability[::-1])[::-1] / probability.sum())[1:]
    np.testing.assert_allclose(
        values[:, left + 3 :],
        np.broadcast_to(occupation, (len(values), right)),
        atol=2e-13,
    )
    np.testing.assert_allclose(data["memories"][:, 0], 1, atol=2e-12)
    if sites == 21:
        wall, single, dark = data["phase_bounds"]
        np.testing.assert_allclose(
            [wall, single, dark], [0.583, 0.615, 0.719], atol=0.0006
        )
        error = check_digitized_traces(data)
        print(f"Figure 3(a) maximum digitized residual: {error:.4f}")
        center = data["memories"].shape[1] // 2
        # The numerical markers use a finite chain, and the plotted bounds
        # use the bulk limit from the supplement.
        np.testing.assert_allclose(
            data["memories"][:, center], [dark, single], atol=0.006
        )


def main():
    """Verify the published output or a rerun selected on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    tc.set_contractor("plain")
    check_small_trace()
    with np.load(out / "figure3.npz") as data:
        check_figure_data(data)
    print("Full-qubit sweep average, dark-state profile, and Hadamard bounds agree.")


if __name__ == "__main__":
    main()
