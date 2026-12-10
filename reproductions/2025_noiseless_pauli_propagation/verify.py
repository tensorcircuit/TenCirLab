"""Independent four-qubit dynamics, exact path probabilities and Figure 2 readings."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from main import (
    compose,
    gate_blocks,
    kak_rotations,
    path_tables,
    paths,
    quarter_turns,
    staircase,
)

from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.pauli_propagation import low_weight_evolution


def check_circuit(quarter, bonds):
    angles = jax.random.uniform(jax.random.key(73), (len(bonds), 15), maxval=2 * jnp.pi)
    rotations = np.asarray(jax.vmap(kak_rotations)(angles))
    gates = list(zip(np.asarray(bonds).tolist(), rotations))
    circuit = tc.Circuit(4)
    for bond, block in reversed(gates):
        circuit.apply_general_gate(
            tc.gates.any_gate(np.linalg.multi_dot(list(block))), *bond
        )
    blocks = gate_blocks(quarter, angles)
    for cutoff in (2, 4):
        size, sweep = low_weight_evolution(4, cutoff)
        _, observed = sweep(jnp.zeros(size).at[2].set(1), bonds, *blocks)
        if cutoff == 4:
            expected = circuit.expectation_ps(z=[0]).real
        else:
            engine = tc.pauliprop.PauliPropagationEngine(4, cutoff)
            state = engine.get_initial_state([[3, 0, 0, 0]], [1.0])
            for bond, block in gates:
                for rotation in block:
                    state = engine.apply_gate(state, "any", bond, {"unitary": rotation})
            expected = engine.expectation(state)
        print(
            "4 sites, cutoff", cutoff, "absolute error", abs(float(observed - expected))
        )
        np.testing.assert_allclose(observed, expected, atol=2e-6)


def exact_paths():
    """Enumerate all four-site Paulis, splitting each anticommuting pair equally."""
    codes = np.arange(256)
    axes = (codes[:, None] >> (2 * np.arange(4))) & 3
    weight = np.count_nonzero(axes, axis=1)
    diagonal = np.all((axes == 0) | (axes == 3), axis=1)
    # Column zero is untruncated, the other columns carry only surviving mass.
    limit = np.array([4, 1, 2, 3, 4])
    probability = np.zeros((256, 5))
    probability[3] = 1
    exact = []
    for _ in range(6):
        for i, j in [(0, 1), (0, 2), (1, 3), (2, 3)]:
            local = [(0, p) for p in (3, 1, 3)] + [(p, 0) for p in (3, 1, 3)]
            for a, b in local + [(3, 3), (2, 2), (1, 1)] + local:
                first = (a != 0) & (axes[:, i] != 0) & (axes[:, i] != a)
                second = (b != 0) & (axes[:, j] != 0) & (axes[:, j] != b)
                partner = codes ^ (a << (2 * i)) ^ (b << (2 * j))
                flip = first ^ second
                probability[flip] = (probability[flip] + probability[partner[flip]]) / 2
                probability[weight[:, None] > limit] = 0
        moments = probability[diagonal].sum(axis=0)
        moments[1:] = moments[0] - moments[1:]
        exact.append(moments)
    return np.asarray(exact)


def check_estimator(quarter, bonds):
    table, overlap = path_tables(quarter)
    keys = jax.random.split(jax.random.key(492), 8)
    sampled = jax.lax.map(
        lambda key: paths(key, bonds, table, overlap, 4, 8192, True), keys
    )
    expected = exact_paths()
    residual = np.abs(np.asarray(sampled).mean(axis=0) - expected)
    print("Exact four-site path enumeration, maximum residual", residual.max())
    np.testing.assert_allclose(sampled.mean(axis=0), expected, atol=0.002, rtol=0.025)


def check_gain(quarter, observed, published):
    """Deterministic gain from k=3 to k=4 by propagation of retained path mass."""
    average = (jnp.eye(16) + quarter**2) / 2
    bonds = staircase(8)
    full = jnp.broadcast_to(compose(average[:, 1:, 1:]), (len(bonds), 15, 15))
    light = jnp.broadcast_to(compose(average[:, 1:7, 1:7]), (len(bonds), 6, 6))
    retained = []
    for cutoff in (3, 4):
        size, sweep = low_weight_evolution(64, cutoff)
        state = jnp.zeros(size).at[2].set(1.0)
        row = []
        for _ in range(observed.shape[1]):
            state, value = sweep(state, bonds, full, light)
            row.append(float(value))
        retained.append(np.array(row))
    gain = retained[1] - retained[0]
    print("Deterministic k=3 to 4 gain", gain)
    print("Published gain", published[2] - published[3])
    np.testing.assert_allclose(observed[2] - observed[3], gain, rtol=0.08)


def check_paper(data, quarter, moments):
    source = Path(__file__).resolve().parent / "reference" / "figure_readings.npz"
    with np.load(source) as archive:
        ref = dict(archive)
        distance = np.abs(data["histogram"] - ref["histogram"]).sum(axis=1) / 2
        print("Histogram half-L1 distances", distance)
        print("MSE / visible Figure 2(a) points", data["mse"] / ref["mse"])
        print("Seconds per three repetitions at k=3", data["seconds"][2, 2])
        print("Maximum k=3 MSE", data["mse"][2].max())
        assert distance.max() < 0.02
        np.testing.assert_allclose(data["variance"], ref["variance"], rtol=0.06)
        inset, source_inset = data["contribution"], ref["contribution"]
        # The L=4, w=2 point disagrees, and the next source point is clipped.
        ratio = inset[3, 1] / source_inset[3, 1]
        print("Inset L=4, w=2 ratio to paper", ratio)
        print("Inset L=4, w=3", inset[3, 2], "vs paper below 1e-6")
        known = np.isfinite(source_inset)
        known[3, 1] = False
        np.testing.assert_allclose(inset[known], source_inset[known], rtol=0.20)
        assert abs(np.log10(ratio)) < 0.5
        assert inset[3, 2] < 3e-6
        visible = np.isfinite(ref["mse"])
        # Two deep k=4 markers differ by roughly a factor of two.
        tail = np.zeros_like(visible)
        tail[3, 2:4] = True
        np.testing.assert_allclose(
            data["mse"][visible & ~tail], ref["mse"][visible & ~tail], rtol=0.18
        )
        assert np.max(np.abs(np.log10(data["mse"][tail] / ref["mse"][tail]))) < 0.5
        assert data["mse"][2].max() < 1e-3
        # At k=1 the Pauli cannot leave the corner. Each repetition
        # survives two Cartan blocks and four local ZXZ rotations.
        depth = np.arange(1, 7)
        retained = (1 + 2 * 0.25 ** (4 * depth)) / (3 * 16.0**depth)
        np.testing.assert_allclose(
            data["variance"] - data["mse"][0], retained, rtol=0.05
        )
        if moments:
            check_gain(quarter, data["mse"], ref["mse"])


def main():
    parser = argparse.ArgumentParser()
    add_output_argument(parser)
    parser.add_argument(
        "--moments",
        action="store_true",
        help="also propagate the 64-site second moments",
    )
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    tc.set_backend("jax")
    quarter, bonds = quarter_turns(), staircase(2)
    check_circuit(quarter, bonds)
    check_estimator(quarter, bonds)
    with np.load(out / "observables.npz") as archive:
        data = dict(archive)
        np.testing.assert_allclose(data["histogram"].sum(axis=1), 1, atol=2e-6)
        assert np.all(np.diff(data["seconds"], axis=1) > 0)
        assert np.all(np.abs(data["expectation"]) <= 1 + 1e-5)
        assert np.all(data["mse"] <= data["variance"])
        assert np.all(np.diff(data["mse"], axis=0) <= 0)
        assert np.all(data["mse"] < (2 / 3) ** np.arange(2, 6)[:, None])
        if data["histogram"].shape[1] == 64:
            check_paper(data, quarter, args.moments)


if __name__ == "__main__":
    main()
