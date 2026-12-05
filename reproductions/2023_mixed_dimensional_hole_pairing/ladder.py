"""Projected t–J ladder, microscope losses and sector-conditioned correlators."""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tencirlab.mps_sampling import sample_mps_block

# Heights of the 2-, 3- and 4-hole bars in Extended Data Figure 4(a).
HOLE_WEIGHTS = np.array([91, 165, 70]) / 326
REFERENCE = Path(__file__).resolve().parent / "reference"


def ladder_terms(rungs, hopping=(0.0, 0.7), exchange=(1.0, 0.047), mu=0.3):
    """Return rung-major bonds and local terms in the (hole, up, down) basis."""
    rung_bonds = [(i, i + 1) for i in range(0, 2 * rungs, 2)]
    leg_bonds = [(i, i + 2) for i in range(2 * rungs - 2)]
    bonds = rung_bonds + leg_bonds
    degree = np.bincount(np.ravel(bonds))
    eye = jnp.eye(3)
    occupied = jnp.diag(jnp.array([0.0, 1.0, 1.0]))
    n_left, n_right = jnp.kron(occupied, eye), jnp.kron(eye, occupied)
    sz = jnp.diag(jnp.array([0.0, 0.5, -0.5]))
    flip = jnp.outer(eye[1], eye[2])
    spin = jnp.kron(sz, sz) + (jnp.kron(flip, flip.T) + jnp.kron(flip.T, flip)) / 2
    spin -= jnp.kron(occupied, occupied) / 4
    hop = jnp.zeros((9, 9))
    for species in (1, 2):
        remove = jnp.outer(eye[0], eye[species])
        hop -= jnp.kron(remove, remove.T) + jnp.kron(remove.T, remove)
    terms = []
    for i, (a, b) in enumerate(bonds):
        kind = int(i >= len(rung_bonds))
        terms.append(
            hopping[kind] * hop
            + exchange[kind] * spin
            - mu * (n_left / degree[a] + n_right / degree[b])
        )
    return bonds, jnp.stack(terms)


def sector_sums(samples, fields):
    holes = samples == 0
    left, right = holes[:, ::2].sum(axis=1), holes[:, 1::2].sum(axis=1)
    sectors = ((left + right)[:, None] == jnp.arange(2, 5)) & (
        jnp.abs(left - right) <= 1
    )[:, None]
    return sectors.T.astype(jnp.float64) @ jnp.column_stack(
        (jnp.ones(len(samples)), *fields)
    )


def charge_sums(samples):
    a, b = (samples[:, ::2] == 0).astype(float), (samples[:, 1::2] == 0).astype(float)
    return sector_sums(
        samples, (a, b, (a[:, :, None] * b[:, None, :]).reshape(len(a), -1))
    )


def spin_sums(samples):
    a, b = samples[:, ::2], samples[:, 1::2]
    za = (a == 1).astype(float) - (a == 2)
    zb = (b == 1).astype(float) - (b == 2)
    return sector_sums(
        samples, ((a != 0) & (b != 0), za * (b != 0), zb * (a != 0), za * zb)
    )


@partial(jax.jit, static_argnames=("batches", "batch_size"))
def sample_block(tensors, key, batches, batch_size):
    """Compress two detector channels into per-sector counts and moments."""

    def draw(k):
        state_key, type_key, charge_key, spin_key = jax.random.split(k, 4)
        uniforms = jax.random.uniform(
            state_key, (len(tensors), batch_size), dtype=tensors[0].real.dtype
        ).T
        atoms = sample_mps_block(tensors, uniforms)[:, ::2]
        fidelity = jnp.where(
            jax.random.uniform(type_key, (batch_size, 1)) < 0.61, 0.987, 0.958
        )
        charge = jnp.where(
            jax.random.uniform(charge_key, atoms.shape) < fidelity, atoms, 0
        )
        spin = jnp.where(jax.random.uniform(spin_key, atoms.shape) < 0.958, atoms, 0)
        return charge_sums(charge), spin_sums(spin)

    return jax.tree.map(
        lambda x: x.sum(axis=0), jax.lax.map(draw, jax.random.split(key, batches))
    )


def observables(charge, spin):
    """Match each sector first, then apply density and occupied-rung normalizations."""
    rungs = (spin.shape[1] - 1) // 4
    charge_mean = (HOLE_WEIGHTS / charge[:, 0]) @ charge[:, 1:]
    a, b = charge_mean[: 2 * rungs].reshape(2, rungs)
    pairs = charge_mean[2 * rungs :].reshape(rungs, rungs)
    connected = pairs / np.outer(a, b) - 1
    distances = np.abs(np.arange(rungs)[:, None] - np.arange(rungs))
    spatial = [connected[distances == d].mean() for d in range(rungs)]
    occ, za, zb, zz = ((HOLE_WEIGHTS / spin[:, 0]) @ spin[:, 1:]).reshape(4, rungs)
    strength = -np.mean(zz / occ - za * zb / occ**2)
    return np.array([*spatial, strength])


def reference(name):
    return np.genfromtxt(
        REFERENCE / (name + ".csv"),
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )
