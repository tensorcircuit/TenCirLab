"""Guided and deterministic MPO compression in dense and parity blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorcircuit as tc

from tencirlab import brickwork_mps, folded_mpo, rtm


def _contract(sites):
    """Dense tensor of an MPS or MPO given in charge blocks."""
    total = jnp.eye(1, sites[0].shape[0])
    for block in sites:
        n, count = block.shape[0], block.ndim // 2
        shape = tuple(n * s for s in block.shape[count:])
        dense = jnp.zeros(shape, block.dtype)
        for charges in np.ndindex(block.shape[:count]):
            corner = (*charges, sum(charges) % n)
            index = tuple(
                slice(q * s, (q + 1) * s) for q, s in zip(corner, block.shape[count:])
            )
            dense = dense.at[index].set(block[charges])
        total = jnp.tensordot(total, dense, axes=1)
    return total[0, ..., 0]


def _random(key, n, bonds, physical):
    sites = []
    for a, b in zip(bonds, bonds[1:]):
        key, subkey = jax.random.split(key)
        shape = (n,) * (len(physical) + 1) + (a, *physical, b)
        site = jax.random.normal(subkey, shape, jnp.complex64)
        sites.append(site)
    # Both boundary bonds carry charge zero.
    sites[0] = sites[0].at[1:].set(0)
    charges = np.indices(sites[-1].shape[: len(physical) + 1]).sum(axis=0) % n
    sites[-1] = sites[-1].at[charges != 0].set(0)
    return tuple(sites)


@pytest.mark.parametrize("n", [1, 2])
def test_guided_truncation_preserves_overlap(n):
    keys = jax.random.split(jax.random.key(12), 3)
    width = 4 // n
    source = _random(keys[0], n, (1, 2, 2, 1), (width,))
    mpo = _random(keys[1], n, (1, 2, 2, 1), (width, width))
    guide = _random(keys[2], n, (1, 1, 1, 1), (width,))
    product = jnp.einsum("aibjck,ijk->abc", _contract(mpo), _contract(source))
    expected = jnp.vdot(_contract(guide), product)

    for reverse in (False, True):
        sites, log_norm, pre_zip = rtm.apply_guided(
            source, mpo, guide, 2 * n, keys[0], reverse=reverse
        )
        approx = _contract(sites) * jnp.exp(log_norm)
        assert np.linalg.norm(approx - product) > 1
        np.testing.assert_allclose(jnp.linalg.norm(_contract(sites)), 1, rtol=2e-6)
        np.testing.assert_allclose(rtm.overlap(sites, sites), 1, rtol=2e-6)
        np.testing.assert_allclose(
            jnp.vdot(_contract(guide), approx), expected, rtol=1e-4
        )
        np.testing.assert_allclose(pre_zip, expected, rtol=1e-4)

    sites, log_norm = rtm.apply_sdc(source, mpo, 16, keys[0])
    np.testing.assert_allclose(
        _contract(sites) * jnp.exp(log_norm), product, rtol=1e-4, atol=1e-4
    )


def test_parity_blocks_match_a_dense_folded_layer():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        engine = tc.pauliprop.PauliPropagationEngine(2, 2)
        gate = tc.gates.rzz_gate(theta=-0.73).tensor.reshape(4, 4)
        transfer = engine.get_ptm_2q(gate).T
        edges = ((0, 1), (0, 3), (1, 2), (2, 3))
        layer = folded_mpo.commuting_layer(4, edges, transfer, rank=4)
        # A product of parity-even Pauli vectors in the order I, X, Y, Z.
        states = jnp.array([[0.8, 0.6, 0, 0], [0.6, -0.8, 0, 0]] * 2)
        state = brickwork_mps.product_mps(states, 1)
        outputs = []
        for n in (1, 2):
            source = rtm.split_sectors(state, n, 16)
            sites, log_norm = rtm.apply_sdc(
                source, rtm.split_sectors(layer, n), 32, jax.random.key(0)
            )
            outputs.append(_contract(sites) * jnp.exp(log_norm))
        mpo = jnp.einsum(
            "oiA,ApjB,BqkC,Crl->opqrijkl", layer[0][0], *layer[1:3], layer[3][..., 0]
        )
        expected = jnp.einsum("opqrijkl,i,j,k,l->opqr", mpo, *states)
        for n in (1, 2):
            blocks = _contract(rtm.split_sectors(layer, n))
            np.testing.assert_allclose(
                blocks, mpo.transpose(0, 4, 1, 5, 2, 6, 3, 7), atol=1e-12
            )
        np.testing.assert_allclose(outputs[0], expected, atol=1e-6)
        np.testing.assert_allclose(outputs[1], expected, atol=1e-6)
