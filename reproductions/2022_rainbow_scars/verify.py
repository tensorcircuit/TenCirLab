"""Independent Bell cuts, dense quenches and published-curve comparisons."""

import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import jax
import numpy as np
import tensorcircuit as tc
from scipy.linalg import eigh

from main import (  # pylint: disable=no-name-in-module
    cut_average,
    rainbow,
    real_sparse,
    rydberg_curves,
    spin_curves,
    xyz_hamiltonian,
)
from tencirlab.dynamics import pauli_action
from tencirlab._reproduction_io import add_output_argument, output_directory

ROOT = Path(__file__).resolve().parent


def single_sites(sites, op):
    result = []
    for site in range(sites):
        left, right = np.eye(2**site), np.eye(2 ** (sites - site - 1))
        result.append(np.kron(left, np.kron(op, right)))
    return result


def dense_trace(h, state, observable, time):
    energy, vectors = eigh(h)
    states = vectors @ (
        np.exp(-1j * energy[:, None] * time) * (vectors.conj().T @ state)[:, None]
    )
    return np.einsum("it,it->t", states.conj(), observable @ states).real


def check_cuts():
    pairs = 3
    state = rainbow(pairs)
    means = []
    for length in range(2 * pairs + 1):
        measured = []
        for keep in combinations(range(2 * pairs), length):
            rho = tc.quantum.reduced_density_matrix(state, subsystem_to_keep=keep)
            measured.append(float(tc.quantum.renyi_entropy(rho, 2)))
        means.append(np.mean(measured))
    np.testing.assert_allclose(cut_average(pairs), means, atol=2e-12)
    ell = np.arange(201)
    np.testing.assert_allclose(
        cut_average(100), ell * (200 - ell) * np.log(2) / 199, atol=2e-12
    )


def check_quenches():
    sites = 6
    index = np.arange(1 << sites)
    x = single_sites(sites, np.array([[0, 1], [1, 0]]))
    z = single_sites(sites, np.diag([1, -1]))
    bell = np.asarray(rainbow(sites // 2))
    rng = np.random.default_rng(832)
    trial = rng.normal(size=len(index)) + 1j * rng.normal(size=len(index))
    spin, err = spin_curves(sites, np.array([0.0, 0.25]), duration=2)
    operator = xyz_hamiltonian(sites, 1, 1.25)
    h = real_sparse(operator).toarray()
    action = pauli_action(operator)
    np.testing.assert_allclose(action(trial), h @ trial, rtol=0, atol=2e-12)
    t = np.arange(21) / 10
    sx = sum(x) / 2
    np.testing.assert_allclose(spin[0], np.cos(0.5 * t) ** 2, atol=2e-11)
    np.testing.assert_allclose(
        spin[1], dense_trace(h, bell, sx @ sx / (sites // 2), t), atol=2e-11
    )
    np.testing.assert_allclose(err, 0, atol=2e-11)
    for phase, energy in ((False, 0.375), (True, -1.125)):
        state = np.asarray(rainbow(sites // 2, phase=phase, opposite=True))
        np.testing.assert_allclose(h @ state, energy * state, atol=2e-12)
    mirror = range(sites // 2)
    xx = sum(x[i] @ x[-1 - i] for i in mirror) / (sites // 2)
    zz = sum(z[i] @ z[-1 - i] for i in mirror) / (sites // 2)
    n = [(np.eye(len(index)) + zi) / 2 for zi in z]
    positions = np.arange(sites, dtype=float)
    spacing = 12 ** (1 / 6)
    positions[sites // 2 :] += spacing - 1
    neel = np.eye(len(index))[int("01" * (sites // 2), 2)]
    bell_z = np.asarray(rainbow(sites // 2, phase=True))
    for long_range in (False, True):
        h = sum(x) / 2 - (n[sites // 2 - 1] + n[sites // 2]) / 2
        for i, j in combinations(range(sites), 2):
            if long_range or j == i + 1:
                h += 12 / (positions[i] - positions[j]) ** 6 * (n[i] @ n[j])
        cx, cz, err = rydberg_curves(sites, long_range, duration=1)
        t = np.arange(101) / 100
        np.testing.assert_allclose(cx, dense_trace(h, bell_z, xx, t), atol=2e-10)
        np.testing.assert_allclose(cz, dense_trace(h, neel, zz, t), atol=2e-10)
        np.testing.assert_allclose(err, 0, atol=2e-10)


def check_archive(results):
    pairs = int(np.log2(len(results["gue_e"]))) // 2
    scar = results["gue_overlap"].argmax()
    np.testing.assert_allclose(results["gue_e"][scar], 1.25, atol=2e-12)
    np.testing.assert_allclose(results["gue_overlap"][scar], 1.0, atol=2e-12)
    target = [pairs * np.log(2), 0]
    np.testing.assert_allclose(results["gue_s"][:, scar], target, atol=2e-11)
    both = np.argsort(results["trans_s"][0])[-2:]
    np.testing.assert_allclose(
        np.sort(results["trans_e"][both]), [-0.0875, 0.0875], atol=2e-12
    )
    for i in both:
        np.testing.assert_allclose(results["trans_s"][:, i], target, atol=2e-11)
    tower = np.flatnonzero(results["u1_overlap"] > 1e-8)
    tower = tower[np.argsort(results["u1_e"][tower])]
    np.testing.assert_allclose(
        results["u1_e"][tower], 0.375 + np.arange(pairs + 1) - pairs / 2, atol=2e-12
    )
    weights = [comb(pairs, k) / 2**pairs for k in range(pairs + 1)]
    np.testing.assert_allclose(results["u1_overlap"][tower] ** 2, weights, atol=2e-12)
    np.testing.assert_allclose(results["norm_error"], 0, atol=5e-11)
    np.testing.assert_allclose(
        results["spin"][:, 0] - np.cos(results["spin_t"] / 2) ** 2, 0, atol=5e-11
    )
    return scar, both[np.argsort(results["trans_e"][both])], tower


def compare(results, paper, scar, ordered, tower):
    for label, entropy in (
        ("caption size", results["cut_mean"]),
        ("100-spin diagnostic", cut_average(50)),
    ):
        sites = len(entropy) - 1
        marker_cuts = paper["random_cuts"].copy()
        marker_cuts[:, 0] = np.rint(sites * marker_cuts[:, 0])
        report(
            f"1(a) {label}", np.arange(sites + 1), entropy / (sites / 2), marker_cuts
        )
    for i, name in enumerate(("standard", "pair-preserving")):
        measured = np.r_[results["gue_s"][i, scar], results["trans_s"][i, ordered]]
        diff = np.abs(measured - paper[f"scar_markers{i}"][:, 1])
        print(f"2(a,b) {name} scar entropies: max {diff.max():.6f}")
    energy_gap = np.abs(results["u1_e"][tower] - paper["tower_markers"][:, 0])
    overlap_gap = np.abs(results["u1_overlap"][tower] - paper["tower_markers"][:, 1])
    print(
        f"3(a) tower markers: max energy {energy_gap.max():.4f}, "
        f"max overlap {overlap_gap.max():.6f}"
    )
    for j, delta in enumerate((0, 0.125, 0.25, 0.5)):
        curve = results["spin"][
            -1, np.flatnonzero(np.isclose(results["deltas"], delta))[0]
        ]
        report(f"3(c) D={delta}", results["spin_t"], curve, paper[f"spin{j}"])
    for i, size in enumerate(results["sites"]):
        report(
            f"3(d) {size} spins",
            results["deltas"],
            results["rate"][i],
            paper[f"rates{i}"],
        )
    for i, curve in enumerate((*results["ryd_x"], *results["ryd_z"])):
        report(
            f"4({'c' if i<2 else 'd'}) {('n.n','all-to-all')[i%2]}",
            results["ryd_t"],
            curve,
            paper[f"ryd{i}"],
        )


def report(label, time, trace, paper):
    difference = np.interp(paper[:, 0], time, trace) - paper[:, 1]
    rms = np.mean(difference**2) ** 0.5
    print(f"{label}: RMS {rms:.6f}, max {np.abs(difference).max():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also compare default-scale results with the paper's figures",
    )
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    check_cuts()
    check_quenches()
    with np.load(out / "results.npz", allow_pickle=False) as results:
        scar, ordered, tower = check_archive(results)
        if args.compare:
            with np.load(ROOT / "reference" / "figure_readings.npz") as paper:
                if len(tower) != len(paper["tower_markers"]):
                    parser.error("--compare requires default-scale results")
                compare(results, paper, scar, ordered, tower)
    print("Bell cuts, dense evolution and saved results verified.")


if __name__ == "__main__":
    main()
