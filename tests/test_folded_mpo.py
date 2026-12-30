"""The commuting folded MPO matches dense conjugation on intersecting edges."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import folded_mpo


def test_folded_mpo_of_overlapping_zz_gates():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        engine = tc.pauliprop.PauliPropagationEngine(2, 2)
        two = engine.get_ptm_2q(tc.gates.rzz_gate(theta=-0.73).tensor.reshape(4, 4)).T
        sites = folded_mpo.commuting_layer(3, ((0, 1), (0, 2), (1, 2)), two, rank=4)
        a, b, c = sites[0], sites[1], sites[2]
        mpo = jnp.einsum("oia,apjb,bqk->opqijk", a[0], b, c[..., 0]).reshape(64, 64)
        first = jnp.kron(two, jnp.eye(4)).reshape((4,) * 6)
        second = first.transpose(0, 2, 1, 3, 5, 4).reshape(64, 64)
        third = jnp.kron(jnp.eye(4), two)
        expected = third @ second @ first.reshape(64, 64)
        np.testing.assert_allclose(mpo, expected, atol=1e-12)
