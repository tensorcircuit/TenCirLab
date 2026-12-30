"""An RTM bond truncation retains the guided overlap of the untruncated product."""

import jax.numpy as jnp
import numpy as np

from tencirlab import brickwork_mps, rtm


def _dense(sites):
    block = sites[0][0]
    for site in sites[1:]:
        block = jnp.tensordot(block, site, axes=1)
    return block[..., 0]


def test_guided_truncation_preserves_overlap_in_both_directions():
    rng = np.random.default_rng(12)

    def complex_random(shape):
        return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    boundary = jnp.array([[1, 0], [0, 1], [1, 0]], dtype=jnp.complex64)
    source = brickwork_mps.product_mps(boundary, 1)
    mpo = tuple(complex_random((a, 2, 2, b)) for a, b in ((1, 4), (4, 4), (4, 1)))
    guide = tuple(complex_random((a, 2, b)) for a, b in ((1, 1), (1, 1), (1, 1)))
    operator = jnp.einsum("oia,apjb,bqk->opqijk", mpo[0][0], mpo[1], mpo[2][..., 0])
    product = jnp.einsum("opqijk,ijk->opq", operator, _dense(source))
    expected = jnp.vdot(_dense(guide), product)

    for reverse in (False, True):
        sites, log_norm, pre_zip = rtm.apply_guided(
            source, mpo, guide, 2, reverse=reverse
        )
        approx = _dense(sites) * jnp.exp(log_norm)
        assert np.linalg.norm(approx - product) > 1
        np.testing.assert_allclose(jnp.linalg.norm(_dense(sites)), 1, rtol=2e-6)
        np.testing.assert_allclose(jnp.vdot(_dense(guide), approx), expected, rtol=2e-5)
        np.testing.assert_allclose(pre_zip, expected, rtol=2e-5)

    sites, log_norm = rtm.apply_sdc(source, mpo, 4)
    np.testing.assert_allclose(
        _dense(sites) * jnp.exp(log_norm), product, rtol=2e-5, atol=2e-5
    )
