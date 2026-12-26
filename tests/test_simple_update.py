"""Check simple update on trees against exact circuits."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.simple_update import (
    _prepare,
    _regauge,
    graph_magnetization,
    lightcone_magnetization,
    square_peps,
)


def _exact_tree(start, layers, ry_angle, rzz_angle, periods):
    n = len(start)
    state = start[0]
    for spinor in start[1:]:
        state = jnp.kron(state, spinor)
    exact = []
    for step in range(periods + 1):
        if step:
            circuit = tc.Circuit(n, inputs=state)
            for i in range(n):
                circuit.apply_general_gate(tc.gates.ry_gate(theta=ry_angle), i)
            for layer in layers:
                for i, j in layer:
                    circuit.apply_general_gate(tc.gates.rzz_gate(theta=rzz_angle), i, j)
            state = circuit.state()
        prob = jnp.abs(state.reshape((2,) * n)) ** 2
        exact.append([2 * jnp.take(prob, 0, axis=i).sum() - 1 for i in range(n)])
    return exact


def test_tree_magnetization():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        layers = [[(0, 1), (3, 4)], [(1, 2)], [(1, 3)]]
        start = jnp.eye(2, dtype=complex)[jnp.array([1, 0, 0, 1, 0])]
        single = tc.gates.ry_gate(theta=1.1).tensor
        gate = tc.gates.rzz_gate(theta=-0.91).tensor
        values = graph_magnetization(start, layers, single, gate, 4, 5)
        exact = _exact_tree(start, layers, 1.1, -0.91, 5)
        np.testing.assert_allclose(values, exact, atol=1e-11, rtol=0)


def test_degree_bucketing_and_adjacent_degree_three_tree():
    """Degree buckets avoid padded legs and handle (3, 3) and (0,) sites."""
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        # Two adjacent degree-3 hubs (1, 2), four leaves (0, 3, 4, 5), isolated site 6.
        layers = [[(0, 1), (2, 4)], [(1, 3), (2, 5)], [(1, 2)]]
        degrees, bucket_sites, *_ = _prepare(7, layers)
        assert degrees == (0, 1, 3)
        assert [len(b) for b in bucket_sites] == [1, 4, 2]
        start = jnp.eye(2, dtype=complex)[jnp.array([1, 0, 1, 0, 1, 0, 1])]
        single = tc.gates.ry_gate(theta=0.85).tensor
        gate = tc.gates.rzz_gate(theta=-0.73).tensor
        values = graph_magnetization(start, layers, single, gate, 8, 4)
        exact = _exact_tree(start, layers, 0.85, -0.73, 4)
        np.testing.assert_allclose(values, exact, atol=1e-11, rtol=0)
        values_bp = graph_magnetization(
            start, layers, single, gate, 8, 4, bp_iterations=2
        )
        np.testing.assert_allclose(values_bp, exact, atol=1e-11, rtol=0)


def test_bp_triangle_preserves_the_state_and_restores_isometries():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        rng = np.random.default_rng(45)
        shape = (3, 2, 2, 2)
        t = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
        w = jnp.tile(jnp.array([0.8, 0.6]), (3, 1))
        pairs = jnp.array([[1, 2], [3, 4], [5, 0]])

        def state(sites, weights):
            a, b, c = sites / weights[:, None, :, None]
            wave = jnp.einsum("abp,bcq,car->pqr", a, b, c)
            return wave / jnp.linalg.norm(wave)

        (sites,), ((weights,),) = _regauge((t,), ((w,),), pairs, 64)
        overlap = jnp.vdot(state(t, w), state(sites, weights))
        np.testing.assert_allclose(abs(overlap), 1.0, rtol=0, atol=1e-10)
        for k, spectrum in enumerate((jnp.roll(weights, 1, axis=0), weights)):
            a = jnp.moveaxis(sites, k + 1, -1).reshape(3, -1, 2) / spectrum[:, None, :]
            np.testing.assert_allclose(
                a.conj().mT @ a, jnp.tile(jnp.eye(2), (3, 1, 1)), atol=1e-8, rtol=0
            )


def test_clifford_echo_and_edge_entropy():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        start = jnp.array([[1.0, 0.0], [1.0, 0.0]])
        rx = tc.gates.rx_gate(theta=np.pi / 2).tensor
        zz = tc.gates.rzz_gate(theta=-np.pi / 2).tensor
        spin, entropy = graph_magnetization(
            start,
            [[(0, 1)]],
            jnp.stack([rx, jnp.eye(2), rx.conj().T]),
            jnp.stack([zz, zz.conj(), jnp.eye(4).reshape(2, 2, 2, 2)]),
            2,
            3,
            bp_iterations=2,
            return_entropy=True,
        )
        np.testing.assert_allclose(spin, [[1, 1], [0, 0], [0, 0], [1, 1]], atol=1e-12)
        np.testing.assert_allclose(entropy, [[0], [1], [0], [0]], atol=1e-12)


def test_diagonal_cone_on_tree():
    """With sufficient bond rank, pruning even a deep branch preserves local Z."""
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        layers = [[(0, 1), (3, 4)], [(1, 2), (4, 5)], [(1, 3), (5, 6)]]
        start = jnp.eye(2, dtype=complex)[jnp.array([0, 1, 0, 1, 1, 0, 1])]
        singles = [tc.gates.rx_gate(theta=x).tensor for x in (0.88, 1.12, -0.63, 0.41)]
        diagonals = [tc.gates.rzz_gate(theta=x).tensor for x in (0.53, -1.2, 1.07)]
        initial = start[0]
        for spinor in start[1:]:
            initial = jnp.kron(initial, spinor)
        circuit = tc.Circuit(7, inputs=initial)
        for step, gate in enumerate(singles):
            for i in range(7):
                circuit.apply_general_gate(tc.gates.any_gate(unitary=gate), i)
            if step < len(diagonals):
                for layer in layers:
                    for i, j in layer:
                        circuit.apply_general_gate(
                            tc.gates.any_gate(unitary=diagonals[step]), i, j
                        )
        exact = circuit.expectation_ps(z=[2])
        value = lightcone_magnetization(start, layers, singles, diagonals, 8, 2)
        np.testing.assert_allclose(value, exact, atol=1e-11, rtol=0)


def test_square_peps_against_untruncated_plaquette():
    start = jnp.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]])
    identity = jnp.eye(4).reshape(2, 2, 2, 2)
    gate = identity - 0.2 * identity.swapaxes(0, 1)
    sites = square_peps(start, gate[None], chi=4, batch_size=1)
    a, b, c, d = sites.reshape(4, 2, 4, 4, 4, 4)
    state = jnp.einsum(
        "ixy,jxz,kwy,lwz->ijkl",
        a[:, 0, :, 0, :],
        b[:, :, 0, 0, :],
        c[:, 0, :, :, 0],
        d[:, :, 0, :, 0],
    )
    first = jnp.einsum("ij,kl->ijkl", gate[:, :, 0, 1], gate[:, :, 1, 0])
    exact = jnp.einsum("ikab,jlcd,acbd->ijkl", gate, gate, first)
    np.testing.assert_allclose(
        state / state[0, 1, 1, 0], exact / exact[0, 1, 1, 0], atol=2e-6
    )
