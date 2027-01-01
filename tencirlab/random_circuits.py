"""Haar gates and brickwork evolution."""

from functools import partial
import math

import jax
import jax.numpy as jnp


def haar_gates(
    key: jax.Array, shape: tuple[int, ...], dtype: jnp.dtype, dim: int = 4
) -> jax.Array:
    """Draw independent Haar-random unitary gates of dimension dim x dim."""
    return jax.random.orthogonal(key, dim, shape=shape, dtype=dtype)


def charge_haar_gates(
    key: jax.Array, shape: tuple[int, ...], dtype: jnp.dtype, *, colors: int = 1
) -> jax.Array:
    """
    Draw Haar blocks preserving two spins' total charge, with unconstrained colors.

    Each local index is spin * colors + color. The three blocks have sizes
    colors**2, 2 * colors**2 and colors**2. See Turkeshi et al., Eq. (9),
    arXiv:2405.14514, for the corresponding two-copy Haar average.
    """
    if colors > 1:
        size = colors**2
        edge, center = jax.random.split(key)
        ends = haar_gates(edge, (*shape, 2), dtype, dim=size)
        middle = haar_gates(center, shape, dtype, dim=2 * size)
        blocks = jnp.zeros((*shape, 4 * size, 4 * size), dtype=dtype)
        blocks = blocks.at[..., :size, :size].set(ends[..., 0, :, :])
        blocks = blocks.at[..., size:-size, size:-size].set(middle)
        blocks = blocks.at[..., -size:, -size:].set(ends[..., 1, :, :])
        # (spin, spin, color, color) -> (spin, color, spin, color)
        order = (
            jnp.arange(4 * size).reshape(2, 2, colors, colors).swapaxes(1, 2).ravel()
        )
        return blocks[..., order[:, None], order]
    block_key, phase_key = jax.random.split(key)
    block = haar_gates(block_key, shape, dtype, dim=2)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        real = jnp.empty((), dtype=dtype).real.dtype
        phases = jnp.exp(
            2j * jnp.pi * jax.random.uniform(phase_key, (*shape, 2), dtype=real)
        )
    else:
        phases = jax.random.rademacher(phase_key, (*shape, 2)).astype(dtype)
    gates = jnp.zeros((*shape, 4, 4), dtype=dtype).at[..., 1:3, 1:3].set(block)
    return gates.at[..., 0, 0].set(phases[..., 0]).at[..., 3, 3].set(phases[..., 1])


@partial(jax.jit, static_argnames=("colors",))
def charge_haar_twirl(colors: int = 1) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Two-copy Haar projector for complex charge_haar_gates and local pairings.

    This averages over the complex unitary ensemble of charge_haar_gates;
    real dtypes instead sample orthogonal blocks with different fourth moments.
    Return the two-site projector, identity pairings and swap pairings.
    Each pairing array has rows indexed by the two replica spins 00, 01, 10,
    11, in an orthonormal local space of dimension 6 for one color and 8
    otherwise. Each vector has norm colors. Equal-spin rows have overlap
    colors between pairings. See arXiv:2405.14514, Eqs. (9–10).
    """
    eye = jnp.eye(6 if colors == 1 else 8)
    direct = colors * eye[:4]
    if colors == 1:
        swap = direct.at[1:3].set(eye[4:])
    else:
        common = jnp.diag(jnp.array([1, 0, 0, 1]))
        swap = common @ eye[:4] + jnp.sqrt(colors**2 * jnp.eye(4) - common) @ eye[4:]

    # Base three encodes both two-site charges without carries.
    labels = jnp.array([0, 1, 3, 4])
    masks = (labels[:, None] + labels[None, :]) == jnp.arange(9)[:, None, None]
    # With one color the fully polarized sectors have only one pairing.
    exchanged = masks[1:-1] if colors == 1 else masks
    rows = jnp.concatenate([direct.T @ masks @ direct, swap.T @ exchanged @ swap])
    basis, _ = jnp.linalg.qr(rows.reshape(len(rows), -1).T)
    return basis @ basis.T, direct, swap


@partial(jax.jit, static_argnames=("parity", "batched", "periodic"))
def brickwork_layer(
    state: jax.Array,
    gates: jax.Array,
    parity: int,
    *,
    batched: bool = False,
    periodic: bool = False,
) -> jax.Array:
    """
    Apply disjoint two-site gates to bonds starting at parity, parity+2, ... .

    Gates have shape (bonds, d*d, d*d), which sets the local dimension d.
    By default the chain occupies the flattened state. With batched=True the
    last axis holds the chain and all leading dimensions are preserved.
    With periodic=True the chain is an even ring and the odd layer ends
    with the gate on (n_sites - 1, 0). Site 0 is the most significant digit.
    For qubits and qutrits, neighbouring
    gates are fused in pairs, which is faster on long chains than one contraction
    per gate. From d=4 the larger blocks cost more than the saved passes.
    """
    shape = state.shape if batched else (state.size,)
    dim = math.isqrt(gates.shape[-1])
    n_sites = round(math.log(shape[-1], dim))
    wrap = periodic and parity == 1
    if wrap:
        state = state.reshape(-1, dim, shape[-1] // dim).swapaxes(-1, -2)
    sites = range(0 if wrap else parity, n_sites - 1, 2)
    fuse = dim < 4
    for k in range(0, len(sites), 1 + fuse):
        block = gates[k]
        if fuse and k + 1 < len(sites):
            block = jnp.kron(block, gates[k + 1])
        state = jnp.einsum(
            "ij,ajb->aib",
            block,
            state.reshape(-1, len(block), shape[-1] // (dim ** sites[k] * len(block))),
        )
    if wrap:
        state = state.reshape(-1, shape[-1] // dim, dim).swapaxes(-1, -2)
    return state.reshape(shape)


@jax.jit
def swap_brickwork(labels: jax.Array, swaps: jax.Array) -> jax.Array:
    """
    Apply Boolean swaps to labels on an even periodic chain and record all layers.

    Swaps have shape (layers, sites // 2). The first layer acts on (1, 2),
    (3, 4), ..., (sites - 1, 0); the second starts at site 0. The result
    includes the initial row. Batch independent histories with vmap.
    """
    sites = jnp.arange(labels.size)

    def step(current, layer):
        depth, active = layer
        parity = 1 - depth % 2
        shifted = (sites - parity) % labels.size
        partner = ((shifted ^ 1) + parity) % labels.size
        updated = jnp.where(active[shifted // 2], current[partner], current)
        return updated, updated

    _, history = jax.lax.scan(step, labels, (jnp.arange(len(swaps)), swaps))
    return jnp.concatenate((labels[None], history))
