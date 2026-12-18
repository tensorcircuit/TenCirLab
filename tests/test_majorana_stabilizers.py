"""Check the unsigned Majorana tableau against the qubit Clifford simulator."""

from itertools import combinations

import jax.numpy as jnp
import numpy as np
from stim import Tableau  # pylint: disable=no-name-in-module
import tensorcircuit as tc
from tencirpauli import FermionQubitMapping, MajoranaOperator

from tencirlab.iqp import gf2_rank
from tencirlab.majorana_stabilizers import (
    bilinear_stabilizer_count,
    clifford_matchgate_layer,
    diagonal_stabilizer_dimension,
    occupation_parity_colors,
    vacuum_colors,
)


def test_majorana_supports_and_bilinears():
    n = 36
    rng = np.random.default_rng(15)
    colors = vacuum_colors(n)
    circuit = tc.StabilizerCircuit(n)
    exchange = Tableau.from_named_gate("SWAP")
    phase = Tableau.from_named_gate("S")
    xx_rotation = Tableau.from_named_gate("SQRT_XX")
    for t in range(8):
        offset = t % 2
        bonds = range(offset, n - 1, 2)
        permutations = []
        swaps = rng.random(len(bonds)) < 0.2
        for site, swap in zip(bonds, swaps):
            order = np.arange(4)
            if swap:
                circuit.tableau_gate(site, site + 1, tableau=exchange)
            else:
                # Adjacent Majorana transpositions are Z or XX rotations.
                for k in rng.integers(0, 3, size=5):
                    order[[k, k + 1]] = order[[k + 1, k]]
                    if k == 1:
                        circuit.tableau_gate(site, site + 1, tableau=xx_rotation)
                    else:
                        circuit.tableau_gate(site + k // 2, tableau=phase)
            permutations.append(order)
        colors = clifford_matchgate_layer(
            colors, jnp.asarray(permutations), jnp.asarray(swaps), offset
        )

    packed = np.asarray(colors)
    mapping = FermionQubitMapping.jordan_wigner(n)
    tableau = circuit.current_tableau()
    for i in range(n):
        indices = np.flatnonzero((packed[:, i // 32] >> (i % 32)) & 1)
        word = next(
            iter(
                MajoranaOperator.from_indices(n, indices.tolist())
                .map_fermions(mapping)
                .to_dict()
            )
        )
        np.testing.assert_array_equal(
            list(word), list(str(tableau.z_output(i))[1:].replace("_", "I"))
        )
    expected_pairs = 0
    for a, b in combinations(range(2 * n), 2):
        operator = MajoranaOperator.from_indices(n, [a, b])
        word = next(iter(operator.map_fermions(mapping).to_dict()))
        paulis = {p.lower(): [i for i, c in enumerate(word) if c == p] for p in "XYZ"}
        expected_pairs += abs(circuit.expectation_ps(**paulis))
    assert 0 < expected_pairs < n
    np.testing.assert_allclose(bilinear_stabilizer_count(colors), expected_pairs)

    evolved_z_x_support = tableau.to_numpy()[2]
    expected_dimension = n - gf2_rank(evolved_z_x_support)
    np.testing.assert_allclose(
        diagonal_stabilizer_dimension(occupation_parity_colors(colors)),
        expected_dimension,
    )
