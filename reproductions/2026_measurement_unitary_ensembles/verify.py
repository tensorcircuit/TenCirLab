"""Independent few-qubit checks and archived-output verification."""

import argparse
from collections import defaultdict
import csv
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
import tensorcircuit as tc

from main import (
    SCALES,
    SEED,
    SIZE_RATES,
    clifford_circuit,
    clifford_distances,
    haar_inputs,
    kernels,
    parse_args,
    pe_circuit,
    setup,
    te_circuit,
)
from tencirlab.measurement_instruments import (
    bloch_operators,
    conditional_fourth_moments,
    dicke_basis,
    fourth_moment_bounds,
    measurement_routes,
    qubit_moment_references,
)
from tencirlab.monitored_circuits import evolve, two_qubit_cliffords
from tencirlab.projected_ensembles import projected_moment
from tencirlab._reproduction_io import add_output_argument, output_directory

HERE = Path(__file__).resolve().parent
trace_distance = partial(tc.quantum.trace_distance, eps=0.0)


def tensor_power(matrix, k):
    result = np.ones((1, 1))
    for _ in range(k):
        result = np.kron(result, matrix)
    return result


def circuit_layer(state, gates, parity, n):
    circuit = tc.Circuit(n + 1, inputs=state.reshape(-1))
    for j, i in enumerate(range(parity, n - 1, 2)):
        circuit.apply_general_gate(tc.gates.any_gate(gates[j]), i + 1, i + 2)
    return np.asarray(circuit.state()).reshape(2, -1)


def bell(n):
    v = np.zeros((2, 2**n), dtype=complex)
    v[0, 0] = v[1, 2 ** (n - 1)] = 1 / np.sqrt(2)
    return v


def direct_pe(state, k):
    moment = np.zeros((2**k, 2**k), dtype=complex)
    for v in state.T:
        p = np.vdot(v, v).real
        if p:
            moment += p * tensor_power(np.outer(v, v.conj()) / p, k)
    return moment


def bloch_features(vectors, weights):
    powers = bloch_operators(4)[0]
    features = np.ones((len(vectors), len(powers)))
    for col, degrees in enumerate(powers):
        for axis, deg in enumerate(degrees):
            if deg:
                features[:, col] *= vectors[:, axis] ** deg
    return weights @ features


def exact_branches():
    n = 3
    gates, _, _ = haar_inputs(n, 0.16, 21, 2)
    # Includes a joint measurement on two nonadjacent sites.
    masks = np.array([0, 5, 0, 2, 0, 0], dtype=np.int32)
    initial = bell(n)
    for t in range(n):
        initial = circuit_layer(initial, gates[t], t % 2, n)
    prepare, _, history = kernels(n)
    warm = prepare(gates[:n])
    np.testing.assert_allclose(warm, initial, atol=2e-13)
    paths = [(1.0, initial, [])]
    indices = np.arange(2**n)
    for t, mask in enumerate(masks):
        next_paths = []
        for prob, state, uniforms in paths:
            state = circuit_layer(state, gates[n + t], (n + t) % 2, n)
            w = np.sum(abs(state) ** 2, axis=0)
            cdf = np.cumsum(w) / w.sum()
            for value in np.unique(indices & mask):
                keep = (indices & mask) == value
                mass = w[keep].sum()
                if mass < 1e-15:
                    continue
                z = np.flatnonzero(keep & (w > 1e-15))[0]
                u = cdf[z] - w[z] / (2 * w.sum())
                next_paths.append(
                    (prob * mass, state * keep / np.sqrt(mass), [*uniforms, u])
                )
        paths = next_paths
    np.testing.assert_allclose(sum(p for p, _, _ in paths), 1, atol=2e-13)
    avg = np.zeros((2, 2), dtype=complex)
    expected = np.zeros((16, 16), dtype=complex)
    actual = np.zeros_like(expected)
    haar_ref, ident_ref = qubit_moment_references(4)
    basis = dicke_basis(4)
    vectors = np.zeros((len(paths), 3))
    weights = np.array([p for p, _, _ in paths])
    identity_witness = 0.0
    for idx, (p, state, uniforms) in enumerate(paths):
        sim = np.asarray(history(warm, gates[n:], masks, np.array(uniforms)))
        np.testing.assert_allclose(sim, state, atol=2e-13)
        rho = state @ state.conj().T
        avg += p * rho
        four = tensor_power(rho, 4)
        expected += p * four
        actual += p * four
        vectors[idx] = [
            2 * rho[0, 1].real,
            -2 * rho[0, 1].imag,
            (rho[0, 0] - rho[1, 1]).real,
        ]
        radius_sq = 2 * np.trace(rho @ rho).real - 1
        identity_witness += p * (10 * radius_sq + radius_sq**2) / 16
        pe = basis @ np.asarray(projected_moment(sim, 4)) @ basis.T
        np.testing.assert_allclose(pe, direct_pe(state, 4), atol=2e-13)
        np.testing.assert_allclose(
            basis @ np.asarray(projected_moment(sim, 4, 3)) @ basis.T,
            pe,
            atol=2e-13,
        )
        np.testing.assert_allclose(projected_moment(sim, 1), rho, atol=2e-13)
        assert trace_distance(pe, haar_ref) + 1e-12 >= trace_distance(
            rho, np.eye(2) / 2
        )
    np.testing.assert_allclose(actual, expected, atol=3e-13)
    np.testing.assert_allclose(avg, np.eye(2) / 2, atol=3e-13)
    moments = bloch_features(vectors, weights)
    np.testing.assert_allclose(
        ident_ref + np.tensordot(moments, bloch_operators(4)[1], axes=1),
        expected,
        atol=1e-12,
    )
    exact = fourth_moment_bounds(moments[None], moments[None], exact=True)
    for key, ref, radial_expected in (
        ("haar", haar_ref, 11 / 16 - identity_witness),
        ("identity", ident_ref, identity_witness),
    ):
        upper, dual, radial = exact[key]
        np.testing.assert_allclose(
            [upper, dual], trace_distance(expected, ref), atol=1e-12
        )
        np.testing.assert_allclose(radial, radial_expected, atol=1e-12)
        assert radial <= upper + 1e-12
    print(
        f"All {len(paths)} Born branches agree with TCNG, direct moments, "
        "and dual bounds."
    )


def clifford_checks():
    paulis = [
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    ]
    poles = [(np.eye(2) + sign * pauli) / 2 for pauli, sign in product(paulis, (-1, 1))]
    for q in (0, 0.2, 0.5, 1):
        formula = clifford_distances(q)
        for k, reference in ((3, formula[:2]), (4, formula[2:])):
            h, i = qubit_moment_references(k)
            moment = q * i + (1 - q) * sum(tensor_power(rho, k) for rho in poles) / 6
            np.testing.assert_allclose(
                [trace_distance(moment, h), trace_distance(moment, i)],
                reference,
                atol=2e-14,
            )
    for n, rate, index in ((3, 0.0, 0), (4, 0.16, 2), (4, 0.4, 8), (5, 1.0, 3)):
        rng = np.random.default_rng([SEED, 3, n, round(1000 * rate), index])
        group = two_qubit_cliffords()
        draws = rng.integers(len(group), size=(3 * n, n // 2))
        masks = rng.random((2 * n, n)) < rate
        v = bell(n)
        for t, row in enumerate(draws):
            gates = [
                group[j].to_unitary_matrix(endian="big").astype(complex) for j in row
            ]
            v = circuit_layer(v, gates, t % 2, n)
            if t >= n and masks[t - n].any():
                mask = int(masks[t - n] @ (1 << np.arange(n - 1, -1, -1)))
                p = (abs(v) ** 2).sum(axis=0)
                z = rng.choice(p.size, p=p / p.sum())
                v = v * ((np.arange(p.size) & mask) == (z & mask))
                v = v / np.linalg.norm(v)
        rho = v @ v.conj().T
        axis = next(
            (i for i, m in enumerate(paulis, 1) if abs(np.trace(rho @ m)) > 0.5), 0
        )
        assert (
            axis
            == clifford_circuit(n, rate, index, False)
            == clifford_circuit(n, rate, index)
        )
    print("Dense Clifford axes and pooled moments agree through k=4.")


def projections(state, mask):
    bits = np.arange(state.shape[1]) & mask
    for label in np.unique(bits):
        v = state * (bits == label)
        mass = np.vdot(v, v).real
        yield mass, v


def group_reference(n, gates, masks, initial, uniforms):
    direct = np.zeros(31)
    correction = np.zeros(31)
    batch = uniforms.shape[-1]
    for history in range(batch):
        state = initial.copy()
        terminal = np.zeros(31)
        for layer, mask in enumerate(masks):
            state = circuit_layer(state, gates[layer], (n + layer) % 2, n)
            measured = [site for site in range(n) if mask & (1 << (n - 1 - site))]
            for start in range(0, len(measured), 5):
                sites = measured[start : start + 5]
                submask = sum(1 << (n - 1 - s) for s in sites)
                branches = list(projections(state, submask))
                masses = np.array([p for p, _ in branches])
                probabilities = masses / masses.sum()
                vectors = np.zeros((len(branches), 3))
                for j, (mass, child) in enumerate(branches):
                    if mass:
                        rho = (child @ child.conj().T) / mass
                        vectors[j] = [
                            2 * rho[0, 1].real,
                            -2 * rho[0, 1].imag,
                            (rho[0, 0] - rho[1, 1]).real,
                        ]
                pick = np.searchsorted(
                    np.cumsum(probabilities),
                    uniforms[layer, start // 5, history],
                    side="right",
                )
                state = branches[pick][1] / np.sqrt(masses[pick])
                terminal = bloch_features(vectors[pick : pick + 1], np.ones(1))
                correction += bloch_features(vectors, probabilities) - terminal
        direct += terminal
    return np.stack((direct, direct + correction)) / batch


def grouped(n):
    gates, masks, rng = haar_inputs(n, 0.22, 0, 2)
    masks[:3] = [0, (1 << n) - 1, 5]
    batch = 4
    uniforms = rng.random((2 * n, (n + 4) // 5, batch))
    warm = kernels(n)[0](gates[:n])
    np.testing.assert_allclose(evolve(bell(n), gates[:n]), warm, atol=1e-12)
    measured = conditional_fourth_moments(
        warm, gates[n:], measurement_routes(n, masks), uniforms, n % 2
    )
    expected = group_reference(n, gates[n:], masks, np.asarray(warm), uniforms)
    np.testing.assert_allclose(np.asarray(measured), expected, atol=3e-12)
    print(f"N={n}: grouped JAX instruments agree with dense gates and projectors.")


def verify_default_scale():
    """Check the default CLI and its Figure 2(b) grid without a full scan."""
    default_args, out = parse_args([])
    assert default_args.scale == "default" and out == (HERE / "outputs").resolve()
    _, cpu_out = parse_args(["--scale", "cpu"])
    assert cpu_out == (HERE / "cpu_output").resolve()

    cfg = SCALES[default_args.scale]
    sizes = tuple(range(12, 21))
    assert cfg["te_2b_sizes"] == sizes
    samples = {
        (n, r): (circuits, histories)
        for n in sizes
        for circuits, histories, rates in cfg["te"][n]
        for r in rates
        if r in SIZE_RATES
    }
    expected = {
        (n, r): (12, 1024) if r == 0.30 else (64, 32)
        for n, r in product(sizes, SIZE_RATES)
    }
    assert samples == expected, "Default scan must cover the full Fig. 2(b) grid"


def verify_outputs(out):
    """Compare saved estimates and fits against published markers."""
    summary = json.loads((out / "summary.json").read_text())
    scale = summary["scale"]
    assert scale in ("default", "cpu", "paper"), f"Unsupported output scale {scale!r}"
    if out.resolve() == (HERE / "outputs").resolve():
        assert scale == "default", "Published outputs/ require --scale default"
    full_grid = scale in ("default", "paper")

    with (out / "estimates.csv").open() as f:
        saved = {
            (int(r["n"]), float(r["r"]), r["observable"]): float(r["value"])
            for r in csv.DictReader(f)
        }
    with (HERE / "reference" / "paper_points.csv").open() as f:
        paper = list(csv.DictReader(f))

    diffs = defaultdict(list)
    for row in paper:
        key = (int(row["n"]), float(row["r"]), row["observable"])
        assert key in saved, f"Missing paper coordinate {key} in estimates.csv"
        diffs[row["observable"]].append(abs(saved[key] - float(row["paper_marker"])))

    limits = {
        "te_h": 0.03,
        "te_i": 0.03,
        "pe_h": 0.025,
        "h3": 0.02,
        "i3": 0.02,
        "h4": 0.02,
        "i4": 0.02,
    }
    maes = {obs: float(np.mean(diffs[obs])) for obs in limits}
    for obs, limit in limits.items():
        assert maes[obs] < limit, f"{obs} MAE {maes[obs]:.4f} >= {limit}"

    fit = summary["clifford_scaling_fits"][0]
    assert 0.155 < fit["rc"] < 0.165
    assert 1.1 < fit["nu"] < 1.7
    pole_counts = summary["clifford_high_rate_counts_mixed_xyz"]
    paulis = (
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    emp = {}
    for k in (3, 4):
        h_ref, ident = qubit_moment_references(k)
        moment = pole_counts[0] * ident
        for weight, pauli in zip(pole_counts[1:], paulis):
            for sign in (-1, 1):
                moment = (
                    moment
                    + weight * tensor_power((np.eye(2) + sign * pauli) / 2, k) / 2
                )
        emp[k] = trace_distance(moment / sum(pole_counts), h_ref)
    assert emp[3] < 0.02 and abs(emp[4] - 0.1) < 1e-3

    fig2b_sizes = tuple(range(12, 21)) if full_grid else (12, 14)
    expected_fig2b = set(product(fig2b_sizes, SIZE_RATES))
    with (HERE / "reference" / "figure2b_reference.csv").open() as f:
        fig2b_markers = {
            (int(row["n"]), float(row["r"])): float(row["figure2b"])
            for row in csv.DictReader(f)
            if int(row["n"]) in fig2b_sizes
        }
    assert set(fig2b_markers) == expected_fig2b, "Incomplete Fig. 2(b) reference grid"
    size_diffs = []
    for (n, r), marker in fig2b_markers.items():
        obs = "te_i" if r < 0.168 else "te_h"
        assert (n, r, obs) in saved, f"Missing Fig. 2(b) coordinate {(n, r, obs)}"
        size_diffs.append(abs(saved[n, r, obs] - marker))
    size_mae = float(np.mean(size_diffs))
    assert size_mae < 0.03, f"Fig. 2(b) MAE {size_mae:.4f} >= 0.03"

    slopes = summary["te_size_slopes"]
    slope_sizes = list(fig2b_sizes) if full_grid else [8, 10, 12, 14]
    assert sorted(s["r"] for s in slopes) == list(
        SIZE_RATES
    ), "Expected one Fig. 2(b) slope per rate"
    assert all(
        s["slope"] > 0
        and s["sizes"] == slope_sizes
        and s["observable"] == ("te_i" if s["r"] < 0.168 else "te_h")
        and s["slope_se"] >= 0
        and s["slope_low95"] <= s["slope"] <= s["slope_high95"]
        for s in slopes
    )
    print(
        f"Outputs verified: rc={fit['rc']:.5f}, nu={fit['nu']:.3f}, "
        f"MAEs(te_h={maes['te_h']:.4f}, te_i={maes['te_i']:.4f}, "
        f"pe_h={maes['pe_h']:.4f}, h3={maes['h3']:.4f}), "
        f"Fig. 2(b) {scale} grid has {len(expected_fig2b)} coordinates "
        f"(MAE {size_mae:.5f}, slopes={[round(s['slope'], 3) for s in slopes]})."
    )


def verify(out):
    verify_default_scale()
    setup()
    exact_branches()
    grouped(4)
    grouped(7)
    clifford_checks()
    h, i = qubit_moment_references(4)
    np.testing.assert_allclose(trace_distance(h, i), 11 / 16, atol=2e-14)
    _, exact, zero_bounds = te_circuit(4, 0.0, 4, 8, 4)
    assert exact
    np.testing.assert_allclose(zero_bounds["haar"], (11 / 16,) * 3, atol=2e-13)
    np.testing.assert_allclose(zero_bounds["identity"], (0.0,) * 3, atol=2e-13)
    np.testing.assert_allclose(pe_circuit(4, 1.0, 4), 4 / 5, atol=2e-13)
    print("Analytic endpoints and the single-trajectory PE bound agree.")
    verify_outputs(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    verify(output_directory(parser, __file__, args.out))
