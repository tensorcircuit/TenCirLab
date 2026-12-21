"""Check sparse graph-state expectations against TensorCircuit."""

import itertools

import numpy as np
import tensorcircuit as tc

from tencirlab.graph_states import graph_state_expectation


def test_graph_state_expectation_matches_circuit():
    tc.set_backend("jax")
    circuit = tc.Circuit(4)
    for site in range(4):
        circuit.h(site)  # pylint: disable=no-member
    for left in range(4):
        for right in range(left):
            circuit.cz(left, right)  # pylint: disable=no-member
    neighbors = np.asarray(
        [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2], [4, 4, 4]], dtype=np.int32
    )
    sites = np.arange(4, dtype=np.int32)
    values = []
    expected = []
    for word in itertools.product(range(4), repeat=4):
        values.append(graph_state_expectation(sites, np.asarray(word), neighbors))
        expected.append(
            circuit.expectation_ps(
                x=[i for i, code in enumerate(word) if code == 1],
                y=[i for i, code in enumerate(word) if code == 2],
                z=[i for i, code in enumerate(word) if code == 3],
            )
        )
    np.testing.assert_allclose(values, expected, atol=2e-6)
    assert any(value < 0 for value in expected)
