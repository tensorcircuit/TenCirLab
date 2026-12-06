"""Check physical measurement branches, feedforward, and discrete IQP synthesis."""

import argparse
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import tensorcircuit as tc
from scipy.linalg import hadamard
from scipy.stats import ks_2samp

import grid_paths as grid
from iqp_models import SEED, local_diagonal_gates
from tencirlab.iqp import (
    iqp_probabilities,
    parity_masks,
    routed_phase_terms,
    z_architectures,
)
from tencirlab.reproduction_io import add_output_argument


def bitstrings(n):
    return (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def verify_round(state, order, layers):
    """Resolve every physical X measurement before applying its output Pauli frame."""
    n, a = len(order), len(order) - 1
    logical, anc = grid.effective_cx(order, layers)
    circuit = tc.Circuit(n + a, inputs=np.kron(state, np.eye(1, 1 << a)[0]))
    for layer in layers:
        for i, j in layer:
            circuit.cnot(i, j)  # pylint: disable=no-member
    for j in range(a):
        circuit.h(n + j)  # pylint: disable=no-member
    branches = np.asarray(circuit.state()).reshape(1 << n, 1 << a)
    ideal = tc.Circuit(n, inputs=state)
    for i, j in logical:
        ideal.cnot(i, j)  # pylint: disable=no-member
    expected = np.asarray(ideal.state())
    inverse = z_architectures(n, [logical])[0]
    copies = (np.array(anc)[:, None] >> np.arange(n)) & 1
    frame = (copies @ inverse) % 2
    signs = 1 - 2 * ((bitstrings(n) @ frame.T @ bitstrings(a).T) % 2)
    np.testing.assert_allclose(
        (np.abs(branches) ** 2).sum(axis=0), 2.0 ** (-a), rtol=0, atol=2e-12
    )
    corrected = branches * signs * np.sqrt(1 << a)
    np.testing.assert_allclose(
        corrected,
        np.broadcast_to(expected[:, None], branches.shape),
        rtol=0,
        atol=2e-12,
    )
    return logical, corrected[:, -1]


def verify_protocol():
    n, side = 5, 3
    rng = np.random.default_rng(9102)
    state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    state /= np.linalg.norm(state)
    order = list(range(n))
    layers = (
        [(i, n + i) for i in range(n - 1)],
        [(n + i, i + 1) for i in range(n - 1)],
    )
    logical, _ = verify_round(state, order, layers)
    inverse = z_architectures(n, [logical])[0]
    np.testing.assert_array_equal(inverse, np.tri(n, dtype=bool))
    np.testing.assert_array_equal(
        inverse[:-1].T, np.triu(np.ones((n, n - 1), dtype=bool))
    )

    angles = rng.uniform(0, 2 * np.pi, size=(3, n))
    state = np.ones(1 << n, dtype=complex) / np.sqrt(1 << n)
    blocks = []
    for epoch in range(3):
        phases = (1 - 2 * bitstrings(n)) @ angles[epoch]
        state = state * np.exp(1j * phases)
        if epoch == 2:
            break
        gates = []
        for _ in range(2):
            path = grid.hamiltonian_path(side, rng, 32)
            for direction in (path, path[::-1]):
                order, layers = grid.physical_round(direction, side, rng)
                physical = np.r_[sorted(direction[::2]), direction[1::2]]
                for layer in layers:
                    flat = [q for pair in layer for q in pair]
                    assert len(set(flat)) == len(flat)
                    for i, j in layer:
                        coords = np.array(np.divmod(physical[[i, j]], side))
                        assert np.abs(coords[:, 0] - coords[:, 1]).sum() == 1
                cx, state = verify_round(state, order, layers)
                gates.extend(cx)
        blocks.append(gates)
    final = tc.Circuit(n, inputs=state)
    for j in range(n):
        final.h(j)  # pylint: disable=no-member
    masks = np.concatenate([parity_masks(a) for a in z_architectures(n, blocks)])
    fast = iqp_probabilities(n, masks, angles.ravel())
    np.testing.assert_allclose(
        fast, np.abs(np.asarray(final.state())) ** 2, rtol=0, atol=2e-12
    )
    print("All 16 branches agree. Full TCNG and IQP output probabilities agree.")


def verify_routing():
    for side in (4, 6, 7):
        sites = np.arange(side * side)
        if side % 2 == 0:
            sites = np.delete(sites, side * (side - 1))
        y, x = np.divmod(sites, side)
        systems = sites[(x + y) % 2 == 0]
        auxiliaries = sites[(x + y) % 2 == 1]
        for seed in range(8):
            path = grid.hamiltonian_path(side, np.random.default_rng(seed), 128)
            if side % 2:
                u, v = np.array(np.divmod(path[[0, -1]], side)).T
                assert all(coord in (0, side - 1) for coord in (*u, *v))
                assert np.abs(u - v).sum() == side - 1
            np.testing.assert_array_equal(np.sort(path[::2]), systems)
            np.testing.assert_array_equal(np.sort(path[1::2]), auxiliaries)
            y, x = np.divmod(path, side)
            np.testing.assert_array_equal(np.abs(np.diff(y)) + np.abs(np.diff(x)), 1)
    for depth, routed in product((16, 32), (False, True)):
        verify_control(depth, routed)
    print("Hamiltonian paths and both controlled-phase schedules agree.")


def verify_control(depth, routed):
    n = 6
    operations = local_diagonal_gates(n, np.random.default_rng(73), depth, routed)
    circuit = tc.Circuit(n)
    for q in range(n):
        circuit.h(q)  # pylint: disable=no-member
    for gate, a, b, theta in operations:
        if gate == "cp":
            circuit.cphase(a, b, theta=theta)  # pylint: disable=no-member
        elif gate == "swap":
            circuit.swap(a, b)  # pylint: disable=no-member
        else:
            circuit.rz(a, theta=-2 * theta)  # pylint: disable=no-member
    for q in range(n):
        circuit.h(q)  # pylint: disable=no-member
    masks, angles = routed_phase_terms(n, operations)
    np.testing.assert_allclose(
        iqp_probabilities(n, masks, angles),
        np.abs(np.asarray(circuit.state())) ** 2,
        rtol=0,
        atol=2e-12,
    )
    if not routed:
        bonds = {
            ((1 << (n - 1 - a)) | (1 << (n - 1 - b))) for a, b in grid.local_edges(n)
        }
        assert set(m for m in map(int, masks) if m.bit_count() == 2) == bonds


def verify_synthesis():
    """The projector expansion of a quantized long Z rotation stops at degree k."""
    n = 7
    weights = bitstrings(n).sum(axis=1)
    for k in (1, 2, 3):
        for ell in range(1, 2**k):
            theta = ell * np.pi / (2**k)
            truncated = np.array(
                [
                    sum((-2) ** j * comb(int(w), j) for j in range(k + 1))
                    for w in weights
                ]
            )
            np.testing.assert_allclose(
                np.exp(1j * theta * truncated),
                np.exp(1j * theta * (-1.0) ** weights),
                rtol=0,
                atol=2e-12,
            )
    print("All 128 computational basis states agree for the k=1,2,3 synthesis.")


def angle_mean_ratio(n, edges):
    """Average the fourth moment by counting red/blue subsets with no shared edge."""
    neighbors = [0] * n
    for a, b in edges:
        neighbors[min(a, b)] |= 1 << max(a, b)

    @lru_cache(maxsize=None)
    def assignments(i, red, blue):
        if i == n:
            return 1
        bit = 1 << i
        r, b = red & ~bit, blue & ~bit
        total = assignments(i + 1, r, b)
        if not red & bit:
            total += assignments(i + 1, r, b | neighbors[i])
        if not blue & bit:
            total += assignments(i + 1, r | neighbors[i], b)
        return total

    return assignments(0, 0, 0) * (2**n + 1) / (2 * 4**n)


def verify_moment():
    # Five equispaced angles integrate all Fourier modes in this fourth moment.
    collisions = []
    for a, b, phi in product(2 * np.pi * np.arange(5) / 5, repeat=3):
        gates = [("z", 0, 0, a), ("z", 1, 1, b), ("cp", 0, 1, phi)]
        masks, angles = routed_phase_terms(2, gates)
        prob = np.asarray(iqp_probabilities(2, masks, angles))
        collisions.append(2.5 * np.vdot(prob, prob))
    np.testing.assert_allclose(
        np.mean(collisions), angle_mean_ratio(2, [(0, 1)]), rtol=0, atol=2e-12
    )


def five_qubit_paths():
    """Enumerate every directed Hamiltonian path on the physical three-by-three grid."""
    neighbors = grid.geometry(3)[2]

    def extend(path):
        if len(path) == 9:
            yield path
        else:
            for neighbor in neighbors[path[-1]]:
                if neighbor not in path:
                    yield from extend((*path, neighbor))

    return [p for start in (0, 2, 4, 6, 8) for p in extend((start,))]


def five_qubit_distribution(paths, rng, n_angles):
    blocks = []
    for _ in range(2):
        gates = []
        for idx in rng.integers(len(paths), size=2):
            path = np.array(paths[idx])
            for direction in (path, path[::-1]):
                order, layers = grid.physical_round(direction, 3, rng)
                gates.extend(grid.effective_cx(order, layers)[0])
        blocks.append(gates)
    masks = np.concatenate([parity_masks(a) for a in z_architectures(5, blocks)])
    theta = rng.uniform(0, 2 * np.pi, (len(masks), n_angles))
    h = hadamard(32)
    p = np.abs(h @ np.exp(1j * (h[:, masks] @ theta)) / 32) ** 2
    y = np.abs(16.5 * np.sum(p * p, axis=0) - 1)
    return y[(y >= 3e-4) & (y <= 30)]


def sensitivity():
    for n in (6, 9, 12, 16, 20, 25):
        edges = grid.local_edges(n)
        mean = angle_mean_ratio(n, edges)
        print(f"n={n}, {len(edges)} grid bonds, exact mean R={mean:.6f}")
    counts = []
    for rep in range(256):
        rng = np.random.default_rng([SEED, 3, 25, 2, rep])
        gates = local_diagonal_gates(25, rng, routed=True)
        masks, _ = routed_phase_terms(25, gates)
        counts.append(sum(int(k).bit_count() == 2 for k in np.unique(masks)))
    print(f"25-site routed control, mean logical bond count {np.mean(counts):.3f}")
    paths = five_qubit_paths()
    corners = [p for p in paths if 4 not in (p[0], p[-1])]
    opposite = [p for p in corners if p[0] + p[-1] == 8]
    one = [p for p in opposite if min(p[0], p[-1]) == 0]
    same_side = [p for p in corners if p[0] + p[-1] != 8]
    with np.load(Path(__file__).resolve().parent / "reference" / "paper.npz") as paper:
        markers = np.asarray(paper["markers"])
    published = markers["deviation"][
        (markers["n"] == 5) & (markers["model"] == "MD IQP")
    ]
    for idx, pool in enumerate((one, opposite, same_side)):
        rng = np.random.default_rng([SEED, 909, idx])
        ys = np.concatenate(
            [five_qubit_distribution(pool, rng, 1) for _ in range(10000)]
        )
        quartiles = np.quantile(ys, [0.25, 0.5, 0.75])
        gap = ks_2samp(ys, published).statistic
        print(
            f"{len(pool)} directed paths, visible quartiles {quartiles}, KS {gap:.5f}"
        )
        fixed = [
            np.median(five_qubit_distribution(pool, rng, 1000)) for _ in range(256)
        ]
        bounds = np.quantile(fixed, [0.025, 0.975])
        print(f"Varying only the angles, central 95% of architecture medians {bounds}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="These checks use no saved outputs."
    )
    add_output_argument(parser)
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    verify_protocol()
    verify_routing()
    verify_synthesis()
    verify_moment()
    if args.sensitivity:
        sensitivity()
