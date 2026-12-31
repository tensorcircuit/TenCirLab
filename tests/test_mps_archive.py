"""Archived cuts survive replacement, shared tails and file-backed storage."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tencirlab.mps_archive import MPSArchive


@pytest.mark.parametrize("on_disk", [False, True])
def test_archive_round_trip(on_disk, tmp_path):
    shapes = ((1, 2, 3), (3, 2, 1))
    keys = jax.random.split(jax.random.key(0), 4)
    cuts = [tuple(jax.random.normal(key, shape) for shape in shapes) for key in keys]
    archive = MPSArchive(np.float16, tmp_path if on_disk else None)
    for k, sites in enumerate(cuts[:3]):
        archive.append(sites, 0.5 * k)
    tail = archive.tail(1)
    archive.prefetch(1)
    old, log_norm = archive[1]
    archive[1] = cuts[3], 7.0

    assert len(archive) == 3 and len(tail) == 2 and log_norm == 0.5
    for (sites, _), expected in (
        ((old, 0), cuts[1]),
        (tail[0], cuts[1]),
        (archive[1], cuts[3]),
        (archive[-1], cuts[2]),
    ):
        for site, target in zip(sites, expected):
            assert site.dtype == target.dtype
            np.testing.assert_allclose(site, target, atol=2e-3)
    assert archive[1][1] == 7.0


def test_archive_keeps_complex_sites(tmp_path):
    sites = (jnp.array([1 + 2j, 3 - 4j], dtype=jnp.complex64),)
    archive = MPSArchive(np.float32, tmp_path)
    archive.append(sites, 0.0)
    (loaded,), _ = archive[0]
    assert loaded.dtype == sites[0].dtype
    np.testing.assert_allclose(loaded, sites[0], atol=2e-3)
