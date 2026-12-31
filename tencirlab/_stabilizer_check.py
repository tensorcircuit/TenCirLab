"""Independent checks for signed stabilizer decompositions."""

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from stim import PauliString, Tableau  # pylint: disable=no-name-in-module


@lru_cache(maxsize=1)
def clifford_orbit_atoms(n: int) -> sparse.csc_matrix:
    """Enumerate signed Pauli expectations in the Clifford orbit of |0...0>."""
    d = 1 << n
    bits = 1 << np.arange(n - 1, -1, -1)
    paulis = [
        PauliString.from_numpy(xs=(x & bits) != 0, zs=(z & bits) != 0)
        for x in range(d)
        for z in range(d)
    ]
    gates = [(name, [i]) for name in ("H", "S") for i in range(n)]
    gates += [("CX", [i, i + 1]) for i in range(n - 1)]
    permutations = []
    for name, sites in gates:
        tableau = Tableau(n)
        tableau.append(Tableau.from_named_gate(name), sites)
        positive = []
        for pauli in paulis:
            image = tableau(pauli)
            xs, zs = image.to_numpy()
            label = int(xs @ bits) * d + int(zs @ bits)
            positive.append(label + (d * d if image.sign.real < 0 else 0))
        permutations.append(positive + [label ^ (d * d) for label in positive])

    zero_state = tuple(range(d))
    seen = {zero_state}
    pending = [zero_state]
    while pending:
        state = pending.pop()
        for permutation in permutations:
            other = tuple(sorted(permutation[label] for label in state))
            if other not in seen:
                seen.add(other)
                pending.append(other)

    labels = np.asarray(sorted(seen), dtype=np.int32).ravel()
    return sparse.csc_matrix(
        (
            np.where(labels < d * d, 1.0, -1.0),
            labels % (d * d),
            np.arange(len(seen) + 1) * d,
        ),
        shape=(d * d, len(seen)),
    )


def _matrix(coefficients):
    """Expand the Pauli series directly in the computational basis."""
    d = int(np.sqrt(coefficients.size))
    labels = np.arange(d)
    counts = np.bitwise_count(labels[:, None] & labels)
    signs = 1.0 - 2.0 * (counts % 2)
    matrix = np.empty((d, d), complex)
    matrix[labels[:, None] ^ labels, labels] = (
        (coefficients.reshape(d, d) * (1j**counts)) @ signs / d
    )
    return matrix


def _expectations(matrix):
    d = len(matrix)
    labels = np.arange(d)
    counts = np.bitwise_count(labels[:, None] & labels)
    elements = matrix[labels[:, None] ^ labels, labels]
    return ((elements @ (1.0 - 2.0 * (counts % 2))) * (-1j) ** counts).real.ravel()


def sector_bounds(
    paulis: np.ndarray, witness: np.ndarray, flags: tuple[int, ...]
) -> tuple[float, float]:
    """
    Check a block-diagonal witness on every stabilizer in each small Z sector.

    The masks in flags specify the conserved Z products. Projecting a stabilizer
    into a sector gives another stabilizer. For the upper bound, fit the state
    with nearly tight atoms and account for every residual Pauli by its signed
    eigenbasis decomposition of unit cost. Cross-sector matrix elements are
    paid for by two-term stabilizers before solving the signed block LPs.
    """
    rho = _matrix(paulis)
    observable = len(rho) * _matrix(witness)
    parity = sum(
        (np.bitwise_count(np.arange(len(rho)) & mask) % 2).astype(int) << i
        for i, mask in enumerate(flags)
    )
    outside = parity[:, None] != parity
    np.testing.assert_allclose(observable[outside], 0, atol=1e-12)
    pairs = np.where(outside, rho, 0)
    paid = (np.abs(pairs.real) + np.abs(pairs.imag)).sum(axis=1)
    lower = 0.0
    upper = paid.sum()
    for value in np.unique(parity):
        indices = np.flatnonzero(parity == value)
        block = np.ix_(indices, indices)
        target = _expectations(rho[block])
        dual = _expectations(observable[block]) / len(indices)
        atoms = clifford_orbit_atoms(len(indices).bit_length() - 1)
        overlaps = atoms.T @ dual
        peak = np.max(np.abs(overlaps))
        assert peak <= 1 + 1e-9
        lower += target @ dual / max(1.0, peak)
        target -= _expectations(np.diag(paid[indices]))
        keep = np.abs(overlaps) > 1 - 1e-4
        active = atoms[:, keep].multiply(np.sign(overlaps[keep]))
        eye = sparse.eye(len(target))
        columns = sparse.hstack((active, eye, -eye), format="csc")
        primal = linprog(
            np.ones(columns.shape[1]),
            A_eq=columns,
            b_eq=target,
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-9},
        )
        assert primal.success, primal.message
        upper += np.abs(primal.x).sum() + np.abs(columns @ primal.x - target).sum()
    return lower, upper


def signed_bound(target, labels, signs, weights):
    """Validate full stabilizer groups and charge the unrepresented Pauli residual."""
    d = len(labels[0])
    assert labels.shape == signs.shape == (len(weights), d)
    assert d * d == target.size and np.all(labels[:, -1] < target.size)
    assert np.all(np.diff(labels, axis=1) > 0) and np.all(labels[:, 0] == 0)
    assert np.all(signs[:, 0] == 1) and np.all(np.abs(signs) == 1)
    # Each signed group must close under multiplication, including the
    # phase from commuting the Z mask of the first factor past the next X.
    x, z = np.divmod(labels, d)
    phase = np.bitwise_count(x & z).astype(int) + 1 - signs
    for j in range(d):
        product = labels[:, j, None] ^ labels
        order = np.argsort(product, axis=1)
        np.testing.assert_array_equal(
            np.take_along_axis(product, order, axis=1), labels
        )
        power = phase[:, j, None] + phase + 2 * np.bitwise_count(z[:, j, None] & x)
        np.testing.assert_array_equal(
            np.take_along_axis(power, order, axis=1) % 4, phase % 4
        )
    estimate = np.bincount(
        labels.ravel(),
        weights=(weights[:, None] * signs).ravel(),
        minlength=target.size,
    )
    return np.abs(weights).sum() + np.abs(target - estimate).sum()
