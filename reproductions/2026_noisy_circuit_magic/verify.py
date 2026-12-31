"""Check the independent circuit outputs against the analytical and archived curves."""

import argparse
from pathlib import Path

import jax
import numpy as np
import tensorcircuit as tc

from tencirlab._stabilizer_check import sector_bounds, signed_bound
from tencirlab.magic import RobustnessSolver
from tencirlab._reproduction_io import add_output_argument, output_directory


def rms(delta):
    return np.sqrt(np.mean(np.asarray(delta) ** 2))


def compare(label, actual, reference, tolerance):
    error = rms(actual - reference)
    print(f"{label}: RMS {error:.6g} (limit {tolerance:.4g})")
    assert error < tolerance, label
    return error


def check_depolarizing():
    strengths = np.linspace(0, 1, 17)
    inputs = (
        np.array([1.0, 0.0]),
        np.array([1.0, 1.0]) / np.sqrt(2),
        np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2),
    )
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        for state, initial_norm in zip(inputs, (1.0, 1.0, np.sqrt(2))):
            observed = []
            for p in strengths:
                circuit = tc.DMCircuit(1, inputs=state)
                circuit.apply_general_kraus(
                    tc.channels.depolarizingchannel(p / 4, p / 4, p / 4), 0
                )
                bloch = [np.real(circuit.expectation_ps(**{a: [0]})) for a in "xyz"]
                observed.append(max(1.0, np.linalg.norm(bloch, ord=1)))
            np.testing.assert_allclose(
                observed, np.maximum(1.0, (1 - strengths) * initial_norm), atol=2e-12
            )


def check_heralded(data, ref):
    p = data["heralded_p"]
    probability = data["heralded_probability"]
    np.testing.assert_allclose(probability[:, 0], (1 - p / 2) / 2, atol=2e-12)
    np.testing.assert_allclose(probability[:, 1], probability[:, 0], atol=2e-12)
    expected = (
        np.stack((np.ones_like(p), np.sqrt(1 - p)), axis=1) / np.sqrt(2 - p)[:, None]
    )
    for branch in data["heralded_state"].transpose(1, 0, 2):
        np.testing.assert_allclose(branch, expected, atol=2e-12)
    x, z = 2 * np.sqrt(1 - p) / (2 - p), p / (2 - p)
    np.testing.assert_allclose(
        data["heralded_sre"], -np.log((1 + x**4 + z**4) / 2), atol=2e-12
    )
    peak = np.argmax(data["heralded_sre"])
    np.testing.assert_allclose(p[peak], 2 * (np.sqrt(2) - 1), atol=2e-12)
    np.testing.assert_allclose(data["heralded_sre"][peak], np.log(4 / 3), atol=2e-12)
    grid, entropy = ref["heralded"]
    compare(
        "Fig. 4 heralded pure-state entropy",
        np.interp(grid, p, data["heralded_sre"]),
        entropy,
        4e-5,
    )


def verify(data, ref):
    check_heralded(data, ref)
    p = data["local_p"]
    analytic = np.stack((p + np.sqrt(2 * (1 - p)), p + np.sqrt(1 - p), np.ones_like(p)))
    np.testing.assert_allclose(data["local"], analytic, atol=2e-12)
    np.testing.assert_allclose(data["local"], ref["local"][[2, 3, 1]], atol=1e-7)
    np.testing.assert_allclose(data["phase_alpha"][-1], 0.0, atol=5e-8)
    pc = data["phase_p"][-1]
    np.testing.assert_allclose(2 - pc + 2 * np.sqrt(1 - pc), 2**1.5, atol=1e-12)
    np.testing.assert_allclose(
        2
        - data["phase_p"]
        + 2 * np.sqrt(1 - data["phase_p"]) * np.cos(data["phase_alpha"]),
        2**1.5,
        atol=2e-12,
    )
    np.testing.assert_allclose(data["theory"][:, 0], 1.0, atol=2e-12)
    np.testing.assert_allclose(
        data["theory"][:, -1], 2.0 ** (-data["theory_n"] / 2), atol=2e-12
    )
    for n in data["magic_n"]:
        r = data[f"rom_{n}"]
        assert np.min(r) >= 1 - 1e-8
        assert np.isfinite(data[f"rom_se_{n}"]).all()
        np.testing.assert_allclose(r[0, [0, -1]], 1.0, atol=3e-6)
        if n == 8:
            assert r[0].max() > 1.01 and r[1, 0] > 1.01
    if 12 not in data["fidelity_n"]:
        return
    for i, n in enumerate([8, 10, 12], 1):
        compare(
            f"Fig. 1B N={n} quenched vs Zenodo",
            data[f"fidelity_{n}"],
            ref["fidelity"][i],
            0.014,
        )
        compare(
            f"Fig. 1B N={n} success-weighted vs Eq. (3)",
            data[f"weighted_{n}"],
            np.interp(data["p"], data["dense"], data["theory"][i - 1]),
            0.014,
        )
    for i, n in enumerate([6, 8, 10, 12], 1):
        if n in data["magic_n"]:
            mixed, se = data[f"rom_{n}"][1, :-1], data[f"rom_se_{n}"][1, :-1]
            compare(f"Fig. 2C N={n}", mixed, ref["mixed"][i], 0.02 + 3 * rms(se))
            if n >= 8:
                compare(
                    f"Fig. 1C N={n}",
                    data[f"rom_{n}"][0],
                    ref["rom"][i - 1],
                    0.01 + 3 * rms(data[f"rom_se_{n}"][0]),
                )
        root, squared = data[f"hs_ad_{n}"]
        err = compare(
            f"Fig. 3A N={n} mean squared distance", squared, ref["hs_ad"][i], 0.02
        )
        root_err = rms(root - ref["hs_ad"][i])
        print(f"Fig. 3A N={n} literal mean distance: RMS {root_err:.6g}")
        assert root_err > 0.08 and err < root_err / 5
    physical = np.arange(6, 13, 2)[:, None]
    logrom = np.log(ref["mixed"][1:, 2:10])
    target = ref["mixed_inset"][1:]
    compare("Published Fig. 2C inset using k", logrom / (physical / 2), target, 5e-5)
    print(f"Published Fig. 2C inset using N: RMS {rms(logrom/physical-target):.6g}")
    for i, n in enumerate(data["coherent_n"], 1):
        distance, entropy = data[f"coherent_{n}"]
        compare(f"Fig. 3B N={n}", distance, ref["hs_coherent"][i], 0.03)
        if n >= 8:
            compare(f"Fig. 3C N={n}", entropy, ref["sre"][i - 1], 0.08)


def load_arrays(path):
    with np.load(path) as archive:
        return dict(archive)


# (size, encoder) -> (damping grid index, Z masks) for independent primal checks.
CHECKS = {
    (10, 0): [(10, (18,))],
    (10, 1): [(1, (4,))],
    (10, 2): [(1, (11,))],
    (12, 0): [(2, (7, 35))],
    (12, 1): [(1, (11, 17)), (2, (11, 17))],
    (12, 2): [(10, (2, 60))],
}


def check_mixed(solver, record, seed, valid, upper):
    """Check dual feasibility independently of the LP's frame and active set."""
    for j in np.flatnonzero(valid):
        peak = solver.check_witness(record["witnesses"][j])
        print("Full pricing", seed, j, peak, flush=True)
        if solver.dimension == 64 and seed == 0 and j in (1, 2):
            # The first unrestricted solve and its adjacent warm restart.
            assert f"weights_{j}" in record, "Missing six-qubit decomposition"
            assert bool(record[f"restarted_{j}"]) == (j == 2)
        if f"weights_{j}" in record:
            row = record["moments"][j]
            cost = signed_bound(
                row / row[0],
                record[f"labels_{j}"],
                record[f"signs_{j}"],
                record[f"weights_{j}"],
            )
            np.testing.assert_allclose(cost, upper[j], atol=1e-10, rtol=0)
            print("Signed bound", seed, j, cost, flush=True)


def verify_ensemble(out, n, source, selected, full):
    solver = RobustnessSolver(n // 2) if full else None
    for cut, index in (("rom", n // 2 - 3), ("mixed", n // 2 - 2)):
        if selected not in ("both", cut):
            continue
        reference = source[cut][index]
        data = load_arrays(out / f"{cut}_{n}.npz")
        lower, upper = data["lower"], data["upper"]
        valid = np.isfinite(lower)
        np.testing.assert_array_equal(valid, np.isfinite(upper))
        assert np.all(upper[valid] - lower[valid] <= 2e-6)
        assert np.all(upper[valid] >= lower[valid] - 1e-12)
        unknown = data.get("unknown", np.zeros_like(valid))
        assert not np.any(valid & (data["censored"] | unknown))
        assert not np.any(data["censored"] & unknown)
        for seed in data["seeds"]:
            record = load_arrays(out / f"{cut}_{n}_seed{seed}.npz")
            rows = record["moments"]
            probability = data["success"][seed]
            np.testing.assert_allclose(rows[:, 0] / (1 << (n // 2)), probability)
            assert np.all((probability >= -1e-12) & (probability <= 1 + 1e-12))
            if cut == "rom":
                np.testing.assert_allclose(probability[0], 1.0, rtol=0, atol=1e-12)
            objective = (rows * record["witnesses"]).sum(axis=1)
            expected = rows[:, 0] * lower[seed]
            np.testing.assert_allclose(objective, expected, atol=1e-10, rtol=1e-10)
            if cut == "mixed" and solver is not None:
                check_mixed(solver, record, seed, valid[seed], upper[seed])
            # At p=1/2 the masks are conserved. At smaller p only the
            # witness is block diagonal. The primal pays for cross terms.
            if cut == "rom":
                for j, flags in CHECKS.get((n, seed), ()):
                    if not valid[seed, j]:
                        continue
                    lo, hi = sector_bounds(
                        rows[j] / rows[j, 0], record["witnesses"][j], flags
                    )
                    np.testing.assert_allclose(lo, lower[seed, j], atol=1e-9, rtol=0)
                    assert lo - 1e-9 <= hi <= lo + 2e-6
                    assert lo <= upper[seed, j] + 1e-9
                    print("Sector bounds", n, seed, data["p"][j], lo, hi)
        np.testing.assert_array_equal(data["kept"], valid.sum(axis=0))
        eligible = data["success"] > 1e-12
        complete = (eligible == valid).all(axis=0) & valid.any(axis=0)
        np.testing.assert_array_equal(np.isfinite(data["mean"]), complete)
        np.testing.assert_array_equal(
            np.isfinite(data["sem"]), complete & (valid.sum(axis=0) > 1)
        )
        for j in np.flatnonzero(complete):
            values = lower[valid[:, j], j]
            np.testing.assert_allclose(data["mean"][j], np.mean(values))
            if len(values) > 1:
                sem = np.std(values, ddof=1) / np.sqrt(len(values))
                np.testing.assert_allclose(data["sem"][j], sem)
        print(
            cut,
            n,
            "retained",
            data["kept"],
            "timed out",
            data["censored"].sum(),
            "unknown",
            unknown.sum(),
        )
        if complete.any():
            delta = data["mean"][complete] - reference[complete]
            print("RMS on complete strengths", rms(delta), "points", complete.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=int, choices=(10, 12))
    parser.add_argument("--cut", choices=("rom", "mixed", "both"), default="both")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Reprice every competing-noise witness and check signed decompositions.",
    )
    add_output_argument(parser)
    args = parser.parse_args()
    if args.full and (not args.ensemble or args.cut == "rom"):
        parser.error("--full requires a competing-noise ensemble")
    scale = "ensemble" if args.ensemble else "default"
    out = output_directory(parser, __file__, args.out, scale=scale)
    reference = Path(__file__).resolve().parent / "reference" / "published.npz"
    if args.ensemble:
        jax.config.update("jax_enable_x64", True)
        with np.load(reference) as source:
            verify_ensemble(out, args.ensemble, source, args.cut, args.full)
        return
    with np.load(out / "observables.npz") as data, np.load(reference) as source:
        verify(data, source)
    check_depolarizing()
    print("Noisy circuit magic checks passed.")


if __name__ == "__main__":
    main()
