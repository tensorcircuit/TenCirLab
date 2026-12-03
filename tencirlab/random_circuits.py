"""Charge-conserving Haar gates and open-chain brickwork evolution."""

from functools import partial

import jax
import jax.numpy as jnp


def charge_haar_gates(
    key: jax.Array, shape: tuple[int, ...], dtype: jnp.dtype
) -> jax.Array:
    """Draw independent Haar blocks in the 00, (01, 10), and 11 charge sectors."""
    block_key, phase_key = jax.random.split(key)
    block = jax.random.orthogonal(block_key, 2, shape=shape, dtype=dtype)
    real = jnp.empty((), dtype=dtype).real.dtype
    phases = jnp.exp(
        2j * jnp.pi * jax.random.uniform(phase_key, (*shape, 2), dtype=real)
    )
    gates = jnp.zeros((*shape, 4, 4), dtype=dtype).at[..., 1:3, 1:3].set(block)
    return gates.at[..., 0, 0].set(phases[..., 0]).at[..., 3, 3].set(phases[..., 1])


@partial(jax.jit, static_argnames=("parity",))
def brickwork_layer(state: jax.Array, gates: jax.Array, parity: int) -> jax.Array:
    """
    Apply disjoint two-qubit gates to bonds starting at parity, parity+2, ... .

    Site 0 is the most significant bit. Neighbouring gates are fused in pairs
    into 16-by-16 blocks, which is several times faster on GPU than one
    contraction per gate.
    """
    n_sites = state.size.bit_length() - 1
    sites = range(parity, n_sites - 1, 2)
    for k in range(0, len(sites), 2):
        block = gates[k] if k + 1 == len(sites) else jnp.kron(gates[k], gates[k + 1])
        state = jnp.einsum(
            "ij,ajb->aib", block, state.reshape(2 ** sites[k], len(block), -1)
        )
    return state.reshape(-1)
