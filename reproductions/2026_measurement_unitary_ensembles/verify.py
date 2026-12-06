"""Independent few-qubit checks of conditioning, copy spaces and Clifford pooling."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorcircuit as tc

import clifford_scan as clifford
import cpu_reference as ins
import haar_scan as haar
import replay_size
import size_report
import size_statistics as stats

from tencirlab.measurement_instruments import (
    bloch_operators,
    conditional_fourth_moments,
    measurement_routes,
)
from tencirlab.monitored_circuits import evolve, two_qubit_cliffords
from tencirlab.reproduction_io import add_output_argument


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


def exact_branches():
    n = 3
    gates, _, _ = haar.inputs(n, 0.16, 21, 2)
    # Includes a joint measurement on two nonadjacent sites.
    masks = np.array([0, 5, 0, 2, 0, 0], dtype=np.int32)
    initial = bell(n)
    for t in range(n):
        initial = circuit_layer(initial, gates[t], t % 2, n)
    prepare, _, _, history = haar.kernels(n)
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
    basis = stats.dicke_basis(4)
    for p, state, uniforms in paths:
        sim = np.asarray(history(warm, gates[n:], masks, np.array(uniforms)))
        np.testing.assert_allclose(sim, state, atol=2e-13)
        rho = state @ state.conj().T
        avg += p * rho
        expected += p * tensor_power(rho, 4)
        actual += p * np.asarray(haar.trajectory_moment(sim))
        pe = basis @ np.asarray(haar.projected_moment(sim, 4)) @ basis.T
        np.testing.assert_allclose(pe, direct_pe(state, 4), atol=2e-13)
        np.testing.assert_allclose(
            basis @ np.asarray(haar.projected_moment(sim, 4, 3)) @ basis.T,
            pe,
            atol=2e-13,
        )
        np.testing.assert_allclose(haar.projected_moment(sim, 1), rho, atol=2e-13)
        assert haar.distance(pe, haar.references(4)[0]) + 1e-12 >= haar.distance(
            rho, np.eye(2) / 2
        )
    np.testing.assert_allclose(actual, expected, atol=3e-13)
    np.testing.assert_allclose(avg, np.eye(2) / 2, atol=3e-13)
    print(f"All {len(paths)} Born branches agree with TCNG and direct tensor powers.")


def clifford_checks():
    paulis = [
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    ]
    poles = [(np.eye(2) + sign * pauli) / 2 for pauli, sign in product(paulis, (-1, 1))]
    for q in (0, 0.2, 0.5, 1):
        formula = clifford.distances(q)
        for k, reference in ((3, formula[:2]), (4, formula[2:])):
            h, i = haar.references(k)
            moment = q * i + (1 - q) * sum(tensor_power(rho, k) for rho in poles) / 6
            np.testing.assert_allclose(
                [haar.distance(moment, h), haar.distance(moment, i)],
                reference,
                atol=2e-14,
            )
    for n, rate, index in ((3, 0.0, 0), (4, 0.16, 2), (4, 0.4, 8), (5, 1.0, 3)):
        rng = np.random.default_rng([clifford.SEED, 3, n, round(1000 * rate), index])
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
            == clifford.one_circuit(n, rate, index, False)
            == clifford.one_circuit(n, rate, index)
        )
    print("Dense Clifford axes and pooled moments agree through k=4.")


def projections(state, mask):
    bits = np.arange(state.shape[1]) & mask
    for label in np.unique(bits):
        v = state * (bits == label)
        mass = np.vdot(v, v).real
        yield mass, v


def exact_tree(n, masks):
    gates, _, rng = haar.inputs(n, 0.2, 4, 2)
    ref = bell(n)
    for t in range(n):
        ref = circuit_layer(ref, gates[t], t % 2, n)
    np.testing.assert_allclose(evolve(bell(n), gates[:n]), ref, atol=1e-12)
    paths = [(1.0, ref)]
    for t, mask in enumerate(masks):
        children = []
        for prob, v in paths:
            v = circuit_layer(v, gates[n + t], (n + t) % 2, n)
            for mass, child in projections(v, mask):
                if mass > 1e-14:
                    children.append((prob * mass, child / np.sqrt(mass)))
        paths = children
    np.testing.assert_allclose(sum(prob for prob, _ in paths), 1.0, atol=2e-13)
    target = sum(prob * tensor_power(v @ v.conj().T, 4) for prob, v in paths)
    ops = ins.schedule(n, gates[n:], masks, n % 2)
    moments = ins.exact_moments(ref, ops, n)
    np.testing.assert_allclose(
        stats.IDENT + np.tensordot(moments, bloch_operators(4)[1], axes=1),
        target,
        atol=1e-12,
    )
    identity_witness = 0.0
    for probability, state in paths:
        rho = state @ state.conj().T
        radius_squared = 2 * np.trace(rho @ rho).real - 1
        identity_witness += probability * (10 * radius_squared + radius_squared**2) / 16
    for r, reference in ((0.02, stats.IDENT), (0.30, stats.HAAR)):
        upper, dual, radial = stats.resolved(moments[None], moments[None], exact=True)[
            stats.phase_target(r)
        ]
        np.testing.assert_allclose(
            [upper, dual], haar.distance(target, reference), atol=1e-12
        )
        assert radial <= upper + 1e-12
        expected_witness = identity_witness if r < 0.168 else 11 / 16 - identity_witness
        np.testing.assert_allclose(radial, expected_witness, atol=1e-12)
    results = np.array([ins.batch_moments(ref, ops, n, 128, rng) for _ in range(8)])
    for estimated in results.mean(axis=0):
        np.testing.assert_allclose(
            stats.IDENT + np.tensordot(estimated, bloch_operators(4)[1], axes=1),
            target,
            atol=0.004,
        )
    print(
        f"N={n}: all {len(paths)} Born branches, full moment and dual witnesses agree."
    )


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
                terminal = ins.features(vectors[pick : pick + 1], np.ones(1))
                correction += ins.features(vectors, probabilities) - terminal
        direct += terminal
    return np.stack((direct, direct + correction)) / batch


def grouped(n):
    gates, masks, rng = haar.inputs(n, 0.22, 0, 2)
    masks[:3] = [0, (1 << n) - 1, 5]
    batch = 4
    uniforms = rng.random((2 * n, (n + 4) // 5, batch))
    warm = haar.kernels(n)[0](gates[:n])
    measured = conditional_fourth_moments(
        warm, gates[n:], measurement_routes(n, masks), uniforms, n % 2
    )
    expected = group_reference(n, gates[n:], masks, np.asarray(warm), uniforms)
    np.testing.assert_allclose(np.asarray(measured), expected, atol=3e-12)
    print(f"N={n}: grouped JAX instruments agree with dense gates and projectors.")


def check_seeded_records():
    """Compare replay's serialized rows to independent dense conditional histories."""
    n, rate, index, batch = 4, 0.3, 1002, 4
    design = {
        "study": "formal",
        "n": n,
        "r": rate,
        "start": index,
        "stop": index + 1,
        "tau_over_n": 1,
        "batch": batch,
        "histories": 16,
        "exact": 0,
    }
    gates, masks, _ = haar.inputs(n, rate, index, 2)
    state = bell(n)
    for t in range(n):
        state = circuit_layer(state, gates[t], t % 2, n)
    direct, conditional = [], []
    for block in range(4):
        rng = np.random.default_rng([haar.SEED, 74, n, 300, index, batch, block])
        uniforms = rng.random((2 * n, 1, batch))
        a, b = group_reference(n, gates[n:], masks, state, uniforms)
        direct.append(a)
        conditional.append(b)
    expected = stats.resolved(direct, conditional)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "circuits.csv"
        replay_size.write_records([design], path)
        rows = size_report.read_rows(path)
        assert len(rows) == 1
        selected = size_report.selected_design(rows, [design])
        z = selected[0]
        assert (z["n"], z["r"], z["circuit"], z["histories"]) == (n, rate, index, 16)
        rate_bounds = haar.rate_record(n, rate, index, 16, batch)[3:]
        for i, (prefix, target) in enumerate((("", "te_h"), ("other_", "te_i"))):
            values = [z[prefix + k] for k in ("upper", "dual", "radial")]
            np.testing.assert_allclose(values, expected[target], atol=3e-12)
            np.testing.assert_allclose(
                rate_bounds[3 * i : 3 * i + 3], values, atol=3e-12
            )
        design.update(histories=512)
        replay_size.write_records([design], path, mode="w")
        nested = size_report.read_rows(path)
        assert [z["histories"] for z in nested] == [256, 512]
        cell = size_report.summarize(
            size_report.selected_design(nested, [design]), {}, 32
        )[0][0]
        assert cell["histories"] == 512 and cell["circuits"] == 1
    print("Both replayed distances match dense histories. Nested tiers count once.")


def verify():
    haar.setup()
    exact_branches()
    exact_tree(3, np.array([0, 5, 0, 2, 0, 0]))
    grouped(4)
    grouped(7)
    check_seeded_records()
    clifford_checks()
    h, i = haar.references(4)
    np.testing.assert_allclose(haar.distance(h, i), 11 / 16, atol=2e-14)
    for r in (0.0, 1.0):
        pe = haar.terminal_record(4, r, 4, "pe", 1)[4]
        if r == 0:
            _, used, exact, *bounds = haar.rate_record(4, r, 4, 8, 4)
            assert used == 0 and exact
            np.testing.assert_allclose(
                bounds, (11 / 16, 11 / 16, 11 / 16, 0, 0, 0), atol=2e-13
            )
        else:
            np.testing.assert_allclose(pe, 4 / 5, atol=2e-13)
    print("Analytic endpoints and the single-trajectory PE bound agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="These checks use no saved outputs."
    )
    add_output_argument(parser)
    parser.parse_args()
    verify()
