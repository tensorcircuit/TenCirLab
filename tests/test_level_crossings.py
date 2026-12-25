"""Check rank exchange and moving-gap refinement on a rotating doublet."""

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.level_crossings import exchange_candidates, refine_adjacent_gaps


def _doublet(times, center, mixing):
    offset = times - center
    diagonal = jnp.stack((offset, -offset), axis=-1)
    matrices = jax.vmap(jnp.diag)(diagonal)
    matrices += mixing * jnp.asarray([[0.0, 1.0], [1.0, 0.0]])
    values, vectors = jnp.linalg.eigh(matrices)
    return 0.5 + values[:, ::-1], vectors[:, :, ::-1]


def _spectrum(times, center, mixing):
    return _doublet(times, center, mixing)[0]


def test_exchange_and_moving_gap():
    """An avoided crossing exchanges eigenvectors and moves with detuning."""
    times = jnp.linspace(-0.4, 0.4, 41)
    values, vectors = _doublet(times, 0.003, 0.002)
    found, ranks = jnp.nonzero(exchange_candidates(values, vectors, 0.05, 0.001))
    np.testing.assert_array_equal(found, [20])
    centers, gaps = refine_adjacent_gaps(
        _spectrum, (0.037, 0.002), times[found], ranks, 0.1
    )
    np.testing.assert_allclose(centers, [0.037], atol=2e-5)
    np.testing.assert_allclose(gaps, [0.004], atol=1e-7)
