"""
Reduced transition matrix projections for matrix-product operator application.

The guided zip follows the projector construction of arXiv:2612.46167.
All tensor contractions keep the operator and input state bonds separate
until a factor reaches the site being compressed.
"""

from functools import partial

import jax
import jax.numpy as jnp

Sites = tuple[jax.Array, ...]
_SITES_PER_BLOCK = 6


def _unit(dtype):
    return jnp.ones((1, 1, 1), dtype)


def _scaled(tensor):
    norm = jnp.linalg.norm(tensor)
    norm = jnp.where(norm == 0, 1, norm)
    return tensor / norm, jnp.log(norm)


def _advance(env, guide, mpo, source):
    # Environment axes are (guide, source, operator).
    new_env = jnp.einsum(
        "abw,aoc,woix,bid->cdx",
        env,
        guide.conj(),
        mpo,
        source,
        optimize=[(0, 3), (0, 2), (0, 1)],
    )
    return _scaled(new_env)


def _local(source, mpo, right):
    return jnp.einsum(
        "biy,woix,yxc->bwoc", source, mpo, right, optimize=[(0, 2), (0, 1)]
    )


def _forward(left, source, mpo):
    return jnp.einsum(
        "abw,biy,woix->aoyx", left, source, mpo, optimize=[(0, 1), (0, 1)]
    )


def _guided_basis(matrix, transition, dimension):
    # The right singular vectors of the transition span the RTM row space.
    # QR suffices when this space fills the available bond.
    def fill():
        _, singular, guided = jnp.linalg.svd(transition, full_matrices=False)
        cutoff = 4 * jnp.finfo(matrix.real.dtype).eps ** 0.8
        live = singular > cutoff * singular[0]
        rank = jnp.minimum(live.sum(), dimension)
        kept = jnp.where((jnp.arange(len(live)) < rank)[:, None], guided, 0)
        residual = matrix - (matrix @ kept.conj().T) @ kept
        _, directions = jnp.linalg.eigh(residual.conj().T @ residual)
        extra = directions[:, ::-1].conj().T
        index = jnp.arange(dimension)
        basis = jnp.where(
            (index < rank)[:, None],
            guided[jnp.minimum(index, guided.shape[0] - 1)],
            extra[jnp.maximum(index - rank, 0)],
        )
        return jnp.linalg.qr(basis.conj().T)[0].conj().T

    if transition.shape[0] == dimension:
        q, r = jnp.linalg.qr(transition.conj().T)
        diagonal = jnp.abs(jnp.diag(r))
        cutoff = 4 * jnp.finfo(matrix.real.dtype).eps ** 0.8
        return jax.lax.cond(
            diagonal.min() > cutoff * diagonal.max(),
            lambda: q.conj().T,
            fill,
        )
    return fill()


def _zip_site(source, mpo, right, env, bond_dim):
    b, w, d, r = source.shape[0], mpo.shape[0], mpo.shape[1], right.shape[-1]
    matrix = _local(source, mpo, right).reshape(b * w, d * r)
    dimension = min(bond_dim, *matrix.shape)
    if dimension == matrix.shape[1]:
        basis = jnp.eye(dimension, dtype=matrix.dtype)
    elif dimension == matrix.shape[0]:
        basis = jnp.linalg.qr(matrix.conj().T)[0].conj().T
    else:
        transition = env.reshape(env.shape[0], b * w) @ matrix
        basis = _guided_basis(matrix, transition, dimension)
    factor, log_norm = _scaled((matrix @ basis.conj().T).reshape(b, w, dimension))
    return factor, basis.reshape(dimension, d, r), log_norm


@jax.jit
def _finish(source, mpo, right):
    site = _local(source, mpo, right)[0, 0][None]
    return _scaled(site)


@jax.jit
def _left_block(env, log_norm, sites, mpo, guide):
    envs = []
    for source, operator, target in zip(sites, mpo, guide):
        envs.append(env)
        env, increment = _advance(env, target, operator, source)
        log_norm += increment
    return env, log_norm, tuple(envs)


@partial(jax.jit, static_argnames=("bond_dim",))
def _right_block(right, log_norm, sites, mpo, envs, bond_dim):
    compressed = []
    for source, operator, env in zip(sites, mpo, envs):
        right, site, increment = _zip_site(source, operator, right, env, bond_dim)
        log_norm += increment
        compressed.append(site)
    return right, log_norm, tuple(compressed)


def _mirror(sites):
    return tuple(site.swapaxes(0, -1) for site in reversed(sites))


def apply_guided(
    sites: Sites, mpo: Sites, guide: Sites, bond_dim: int, *, reverse: bool = False
) -> tuple[Sites, jax.Array, jax.Array]:
    """
    Apply and compress an MPO using the row spaces exposed by a guide MPS.

    The MPO sites have axes (left, output, input, right). The input MPS is
    left canonical by default, and the result is right canonical. With
    reverse=True both directions are swapped. The guide can be in any gauge
    with bond dimensions bounded by bond_dim. Return the normalized MPS,
    its log norm, and the overlap of the unnormalized product with the guide.
    """
    if reverse:
        sites, mpo, guide = _mirror(sites), _mirror(mpo), _mirror(guide)
    unit = _unit(sites[0].dtype)
    # Short blocks preserve site shapes and share compiled kernels across layers.
    env, log_overlap = unit, jnp.zeros((), unit.real.dtype)
    envs = []
    for start in range(0, len(sites), _SITES_PER_BLOCK):
        block = slice(start, start + _SITES_PER_BLOCK)
        env, log_overlap, left = _left_block(
            env, log_overlap, sites[block], mpo[block], guide[block]
        )
        envs.extend(left)
    overlap = env.reshape(()) * jnp.exp(log_overlap)

    right, log_norm = unit, jnp.zeros((), unit.real.dtype)
    compressed = []
    for stop in range(len(sites) - 1, 0, -_SITES_PER_BLOCK):
        block = slice(stop, max(0, stop - _SITES_PER_BLOCK), -1)
        right, log_norm, out = _right_block(
            right, log_norm, sites[block], mpo[block], tuple(envs[block]), bond_dim
        )
        compressed.extend(out)
    center, increment = _finish(sites[0], mpo[0], right)
    output = (center, *reversed(compressed))
    return (_mirror(output) if reverse else output), log_norm + increment, overlap


@partial(jax.jit, static_argnames=("bond_dim",))
def _sdc_right(source, mpo, right, bond_dim):
    b, w, d, r = source.shape[0], mpo.shape[0], mpo.shape[1], right.shape[-1]
    block = _local(source, mpo, right).reshape(b * w, d * r)
    u, singular, _ = jnp.linalg.svd(block, full_matrices=False)
    kept = min(bond_dim, len(singular))
    return _scaled((u[:, :kept] * singular[:kept]).reshape(b, w, kept))[0]


@jax.jit
def _sdc_left(source, mpo, left, right):
    block = _forward(left, source, mpo)
    a, d, y, x = block.shape
    center = block.reshape(a * d, y * x) @ right.reshape(y * x, -1)
    q = jnp.linalg.qr(center)[0]
    factor, log_norm = _scaled((q.conj().T @ block.reshape(a * d, y * x)))
    return factor.reshape(-1, y, x), q.reshape(a, d, -1), log_norm


@jax.jit
def _finish_left(source, mpo, left):
    return _scaled(_forward(left, source, mpo)[:, :, 0, 0][:, :, None])


def apply_sdc(sites: Sites, mpo: Sites, bond_dim: int) -> tuple[Sites, jax.Array]:
    """
    Apply an MPO by successive deterministic compression (arXiv:2601.19650).

    The left-canonical input and output are tuples of (left, physical, right)
    sites. MPO axes are (left, output, input, right). Return the normalized
    output with its logarithmic norm.
    """
    unit = _unit(sites[0].dtype)
    rights = [unit]
    for source, operator in zip(sites[:0:-1], mpo[:0:-1]):
        rights.append(_sdc_right(source, operator, rights[-1], bond_dim))

    left, log_norm = unit, jnp.zeros((), unit.real.dtype)
    compressed = []
    for source, operator, right in zip(sites[:-1], mpo[:-1], rights[:0:-1]):
        left, site, increment = _sdc_left(source, operator, left, right)
        log_norm += increment
        compressed.append(site)
    center, increment = _finish_left(sites[-1], mpo[-1], left)
    return (*compressed, center), log_norm + increment
