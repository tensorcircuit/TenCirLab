"""Batched measurements of normalized open-boundary MPSs centered at site zero."""

from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc

from tencirlab import _mps
from tencirlab._sampling import index_from_weights


def _index_dtype(count):
    return jnp.uint8 if count <= 256 else jnp.int32


def sample_mps_block(tensors: tuple[jax.Array, ...], uniforms: jax.Array) -> jax.Array:
    """
    Sample a block of site strings from an MPS canonical at site zero.
    Uniforms and results both have shape (shots, sites). The physical dimension
    comes from the tensors' middle axis.
    """
    circuit = tc.MPSCircuit(
        len(tensors), dim=tensors[0].shape[1], tensors=tensors, center_position=0
    )
    return jax.vmap(lambda row: circuit.sample(status=row))(uniforms)


@partial(jax.jit, static_argnames=("shots", "block_size"))
def sample_mps(
    tensors: tuple[jax.Array, ...],
    key: jax.Array,
    shots: int,
    block_size: int = 1024,
) -> jax.Array:
    """Draw key-driven computational-basis samples in fixed-size blocks."""
    n_blocks = (shots + block_size - 1) // block_size
    n_sites = len(tensors)

    def sample_block(key):
        uniforms = jax.random.uniform(
            key, (block_size, n_sites), dtype=tensors[0].real.dtype
        )
        return sample_mps_block(tensors, uniforms)

    samples = jax.lax.map(sample_block, jax.random.split(key, n_blocks))
    return samples.reshape(-1, n_sites)[:shots].astype(
        _index_dtype(tensors[0].shape[1])
    )


def _sample_rotated_sites(rotated, bases, uniforms):
    """Draw conditional Born outcomes carrying one bond vector per shot."""
    shots = bases.shape[0]
    rows = jnp.arange(shots)
    initial = jnp.zeros((shots, rotated.shape[-1]), rotated.dtype).at[:, 0].set(1)

    def measure(left, inputs):
        site, basis, uniform = inputs
        states = jnp.einsum("bl,bdlr->bdr", left, site[basis])
        weights = jnp.sum(states.real**2 + states.imag**2, axis=-1)
        outcome = index_from_weights(weights, uniform)
        return states[rows, outcome] / jnp.sqrt(weights[rows, outcome, None]), outcome

    _, outcomes = jax.lax.scan(measure, initial, (rotated, bases.T, uniforms.T))
    return outcomes.T


@partial(jax.jit, static_argnames=("shots", "block_size"))
def sample_mps_local_bases(
    tensors: tuple[jax.Array, ...],
    unitaries: jax.Array,
    key: jax.Array,
    shots: int,
    block_size: int = 8192,
) -> tuple[jax.Array, jax.Array]:
    """
    Sample independent, uniform local bases and outcomes, each (shots, sites).

    The normalized MPS has site tensors (left bond, d, right bond) and its
    canonical center at site zero. Each matrix in the (bases, d, d) bank
    acts on the ket before computational-basis readout. Site rotations preserve
    right-canonicality, so a bond vector suffices for each conditional draw.
    """
    sites = len(tensors)
    num_bases, dim = unitaries.shape[:2]
    rotated = jnp.einsum("bxs,nlsr->nbxlr", unitaries, _mps.pad_mps(tensors))
    num_blocks = (shots + block_size - 1) // block_size
    shape = (block_size, sites)

    def sample_block(block_key):
        basis_key, outcome_key = jax.random.split(block_key)
        bases = jax.random.randint(basis_key, shape, 0, num_bases)
        uniforms = jax.random.uniform(outcome_key, shape, dtype=tensors[0].real.dtype)
        outcomes = _sample_rotated_sites(rotated, bases, uniforms)
        return bases.astype(_index_dtype(num_bases)), outcomes.astype(_index_dtype(dim))

    bases, outcomes = jax.lax.map(sample_block, jax.random.split(key, num_blocks))
    return bases.reshape(-1, sites)[:shots], outcomes.reshape(-1, sites)[:shots]
