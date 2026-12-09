"""
Independent checks: the correlation length of the target family from its bulk
transfer matrix and a measured correlator, and the error of an optimized circuit
at small size computed both truncated and exactly.
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from main import tunable_mps  # pylint: disable=no-name-in-module
from tencirlab import brickwork_mps as bm
from tencirlab._reproduction_io import add_output_argument
from tencirlab.unitary_lbfgs import unitary_lbfgs


def verify():
    tc.set_backend("jax")
    jax.config.update("jax_enable_x64", True)

    for xi in (0.5, 2.0, 5.0):
        g = np.tanh(1 / (2 * xi))
        bulk = np.zeros((2, 2, 2))
        bulk[:, 0, :] = [[0, 0], [1, 1]]
        bulk[:, 1, :] = [[1, g], [0, 0]]
        transfer = np.einsum("asb,csd->acbd", bulk, bulk).reshape(4, 4)
        lam = sorted(abs(np.linalg.eigvals(transfer)), reverse=True)
        assert np.isclose(-1 / np.log(lam[1] / lam[0]), xi), (xi, lam)

        # Connected <Z_i Z_{i+r}> in the middle of an N=60 chain decays as exp(-r/xi).
        mps = tunable_mps(60, xi)
        mpsc = tc.MPSCircuit(60, tensors=[mps[0][:1], *mps[1:-1], mps[-1][..., :1]])
        pauli_z = tc.gates.Gate(np.diag([1.0, -1.0]))
        z = [float(mpsc.expectation((pauli_z, [i])).real) for i in (20, 26, 28)]
        zz = [
            float(mpsc.expectation((pauli_z, [20]), (pauli_z, [j])).real)
            for j in (26, 28)
        ]
        conn = [zz[0] - z[0] * z[1], zz[1] - z[0] * z[2]]
        assert np.isclose(-2 / np.log(conn[1] / conn[0]), xi, rtol=1e-3), (xi, conn)

    # At N=10 the truncated error of the optimized circuit matches its exact error.
    N = 10
    target = tunable_mps(N, 1.0)
    zero = jnp.tile(jnp.array([1, 0], complex), (N, 1))
    start = bm.product_mps(zero, 4)
    gates = jnp.concatenate(
        [
            bm.product_layer(bm.compress_mps(target, 1)[:, 0, :, 0]),
            jnp.broadcast_to(jnp.eye(4, dtype=complex), (2, N // 2, 4, 4)),
        ]
    )
    init, step = unitary_lbfgs(lambda u: bm.brickwork_log_fidelity(u, start, target))
    state = init(gates)
    for _ in range(100):
        state = step(state)
    truncated = -np.expm1(-float(state.value))
    exact = -np.expm1(
        -float(
            bm.brickwork_log_fidelity(state.unitaries, bm.product_mps(zero, 32), target)
        )
    )
    assert abs(exact - truncated) < 1e-3 * truncated, (exact, truncated)
    assert truncated < 1e-2, truncated
    print("verify passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="These checks use no saved outputs."
    )
    add_output_argument(parser)
    parser.parse_args()
    verify()
