"""Check truncated brickwork evolution and unitary L-BFGS against dense references."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import brickwork_mps as bm
from tencirlab.unitary_lbfgs import unitary_lbfgs


def _haar(rng, shape):
    z = rng.normal(size=shape + (4, 4)) + 1j * rng.normal(size=shape + (4, 4))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (d / abs(d))[..., None, :]


def _dense(tensors):
    v = tensors[0][0]
    for t in tensors[1:]:
        v = jnp.einsum("...a,asb->...sb", v, t)
    return v[..., 0].ravel()


def _setup(n_sites=6, depth=3, bond_dim=8):
    rng = np.random.default_rng(1)
    gates = jnp.asarray(_haar(rng, (depth, n_sites // 2)))
    zero = jnp.tile(jnp.array([1, 0], complex), (n_sites, 1))
    psi = rng.normal(size=2**n_sites) + 1j * rng.normal(size=2**n_sites)
    psi /= np.linalg.norm(psi)
    target = tc.MPSCircuit.wavefunction_to_tensors(jnp.asarray(psi), norm=True)
    return gates, zero, psi, bm.pad_mps(target, bond_dim)


def test_brickwork_matches_circuit():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, psi, target = _setup()
        c = tc.Circuit(6)
        for layer, row in enumerate(gates):
            for i, site in enumerate(range(layer % 2, 5, 2)):
                gate = tc.gates.Gate(row[i].reshape(2, 2, 2, 2))
                c.apply_general_gate(gate, site, site + 1)
        state, log_norm = bm.apply_brickwork(bm.product_mps(zero, 8), gates)
        np.testing.assert_allclose(
            _dense(state) * jnp.exp(log_norm), c.state(), atol=1e-7
        )
        cost = bm.brickwork_log_fidelity(gates, bm.product_mps(zero, 8), target)
        np.testing.assert_allclose(
            cost, -np.log(abs(np.vdot(psi, c.state()))), rtol=1e-7
        )
        product = bm.compress_mps(target, 1)
        warm = bm.product_layer(product[:, 0, :, 0])
        state, _ = bm.apply_brickwork(bm.product_mps(zero, 2), warm)
        np.testing.assert_allclose(abs(bm.mps_overlap(product, state)), 1, atol=1e-12)


def test_truncated_gradient_and_lbfgs():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, _, target = _setup()
        start = bm.product_mps(zero, 2)
        cost = jax.jit(lambda u: bm.brickwork_log_fidelity(u, start, target))
        init, step = unitary_lbfgs(cost)
        state = init(gates)
        rng = np.random.default_rng(2)
        x = rng.normal(size=gates.shape) + 1j * rng.normal(size=gates.shape)
        x = jnp.asarray(x - x.conj().swapaxes(-1, -2)) / 2
        h = 1e-6
        plus = cost(gates @ jax.scipy.linalg.expm(h * x))
        minus = cost(gates @ jax.scipy.linalg.expm(-h * x))
        np.testing.assert_allclose(
            (plus - minus) / (2 * h), jnp.real(jnp.vdot(state.grad, x)), rtol=1e-5
        )
        for _ in range(50):
            state = step(state)
        assert state.value < 0.5 * init(gates).value
        eye = np.eye(4)
        u = state.unitaries
        np.testing.assert_allclose(
            u @ u.conj().swapaxes(-1, -2), np.broadcast_to(eye, u.shape), atol=1e-12
        )


def test_lbfgs_backtracks_from_nan():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, _, target = _setup()
        start = bm.product_mps(zero, 2)

        def cost(u):
            value = bm.brickwork_log_fidelity(u, start, target)
            # Undefined away from the start, as a failed SVD would make it.
            far = jnp.linalg.norm(u - gates) > 0.5
            return jnp.where(far, jnp.nan, value)

        init, step = unitary_lbfgs(cost)
        state = init(gates)
        for _ in range(5):
            state = step(state)
        assert jnp.isfinite(state.value) and state.value < init(gates).value

        # A search with no valid trial keeps the last accepted point.
        def pinned(u):
            return jnp.where(jnp.linalg.norm(u - gates) > 0, jnp.nan, cost(u))

        init, step = unitary_lbfgs(pinned, max_backtracks=3)
        state = step(init(gates))
        np.testing.assert_allclose(state.unitaries, gates)
        np.testing.assert_allclose(step(state).value, init(gates).value)
