"""Batched computational-basis readout of canonical matrix product states."""

from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc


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
    return samples.reshape(-1, n_sites)[:shots].astype(jnp.uint8)
