"""
Reduced transition matrix projections for matrix-product operator application.

The guided zip follows the projector construction of arXiv:2612.46167. Sites
are stored in the charge blocks of a Z2 symmetry (G = 2) or as one dense block
(G = 1). An MPS site has shape (G, G, left, d / G, right), where the leading
axes are the charges of the left bond and of the physical index. An MPO site
has shape (G, G, G, left, d / G, d / G, right) with the charges of the left
bond, the output and the input in front. The right bond carries the sum of
these charges modulo two, and both boundary bonds have charge zero. All sectors
of a bond have the same dimension, so every contraction and factorization is
one batched kernel. Use split_sectors to convert dense tensors.
"""

from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

Sites = tuple[jax.Array, ...]


def split_sectors(sites: Sites, n_sectors: int = 2, bond_dim: int = 1) -> Sites:
    """
    Split dense MPS or MPO sites into charge blocks.

    Dense sites have axes (left, physical, right) or (left, output, input,
    right). Consecutive groups of d / n_sectors physical states have charges
    0 and 1, and each bond state must have a definite charge. States that vanish
    on their left site are dropped. The smaller sector of a bond is padded with
    zeros. Interior bonds are also padded to bond_dim, or to the largest useful
    dimension near an end, so that a circuit keeps the same shapes from its first
    layer.
    """
    left = np.zeros(1, dtype=int)
    capacity = [
        min(bond_dim // n_sectors, sites[0].shape[1] ** min(k, len(sites) - k))
        for k in range(len(sites) + 1)
    ]
    blocks = []
    for k, site in enumerate(map(np.asarray, sites)):
        n_physical, width = site.ndim - 2, site.shape[1] // n_sectors
        entries = np.abs(site).reshape(-1, site.shape[-1])
        largest = entries.argmax(axis=0)
        row, *physical = np.unravel_index(largest, site.shape[:-1])
        right = (left[row] + sum(i // width for i in physical)) % n_sectors
        # A null bond state has no charge. The label n_sectors leaves it out.
        right[entries.max(axis=0) < 1e-12 * entries.max()] = n_sectors
        rows = [np.flatnonzero(left == q) for q in range(n_sectors)]
        columns = [np.flatnonzero(right == q) for q in range(n_sectors)]
        lead = (n_sectors,) * (n_physical + 1)
        inner = (width,) * n_physical
        bonds = max(capacity[k], *map(len, rows)), max(
            capacity[k + 1], *map(len, columns)
        )
        block = np.zeros((*lead, bonds[0], *inner, bonds[1]), site.dtype)
        for charges in product(range(n_sectors), repeat=n_physical + 1):
            row, column = rows[charges[0]], columns[sum(charges) % n_sectors]
            states = [width * q + np.arange(width) for q in charges[1:]]
            values = site[np.ix_(row, *states, column)]
            block[charges][: len(row), ..., : len(column)] = values
        blocks.append(jnp.asarray(block))
        left = right
    return tuple(blocks)


def _grid(n_sectors, count):
    return np.indices((n_sectors,) * count)


def _unit(site):
    # Boundary environment or factor, with charge zero on every bond.
    n = site.shape[0]
    return jnp.zeros((n, n, 1, 1, 1), site.dtype).at[0, 0].set(1)


def _scaled(tensor):
    norm = jnp.linalg.norm(tensor)
    norm = jnp.where(norm == 0, 1, norm)
    return tensor / norm, jnp.log(norm)


def _mirror(site):
    count = site.ndim // 2
    charges = _grid(site.shape[0], count)
    left = charges.sum(axis=0) % site.shape[0]
    return site[(left, *charges[1:])].swapaxes(count, -1)


def _mirrored(sites, reverse):
    return tuple(map(_mirror, sites)) if reverse else sites


def _advance(env, guide, mpo, source):
    # The environment has axes (guide, source, operator) behind the charges of
    # the first two. Lower-case axes are charges.
    n = source.shape[0]
    block = jnp.einsum("abABW,biBIY->abiAWIY", env, source)
    a, y, o, i = _grid(n, 4)
    b = (y + i) % n
    block = jnp.einsum(
        "ayoiAWIY,ayoiWOIX->ayoAOYX", block[a, b, i], mpo[(a + b) % n, o, i]
    )
    c, y, o = _grid(n, 3)
    a = (c + o) % n
    return _scaled(
        jnp.einsum("cyoAOYX,cyoAOC->cyCYX", block[a, y, o], guide[a, o].conj())
    )


def _local(source, mpo, right):
    # One matrix per charge from (physical, right bond) to (source, operator).
    n = source.shape[0]
    b, i, x = _grid(n, 3)
    block = jnp.einsum("biBIY,bixYXC->bixBIXC", source, right[(b + i) % n, x])
    q, b, o, i = _grid(n, 4)
    w = (q + b) % n
    block = jnp.einsum(
        "qboiBIXC,qboiWOIX->qbBWoOC", block[b, i, (w + o + i) % n], mpo[w, o, i]
    )
    return block.reshape(n, n * source.shape[2] * mpo.shape[3], -1)


def _adjoint(matrix):
    return matrix.conj().swapaxes(-1, -2)


def _row_basis(matrix):
    return _adjoint(jnp.linalg.qr(_adjoint(matrix))[0])


def _sketched_rows(matrix, count, key):
    # QR of a Gaussian sketch. The first k rows returned span approximately the
    # leading k right singular vectors, and the diagonal follows their weights.
    # Its order can deviate for neighbouring weights.
    sketch = jax.random.normal(key, (count, matrix.shape[1]), matrix.dtype) @ matrix
    q, r = jnp.linalg.qr(_adjoint(sketch))
    return _adjoint(q), jnp.abs(jnp.diagonal(r, axis1=1, axis2=2))


def _leading(matrix, dimension, key):
    # Two steps of randomized subspace iteration. The first k rows returned span
    # approximately the leading k right singular vectors, but are not orthonormal.
    # One orthonormalization between the steps suffices in double precision.
    shape = (dimension, matrix.shape[1])
    rows = jax.random.normal(key, shape, matrix.dtype) @ matrix
    rows = _row_basis((rows @ _adjoint(matrix)) @ matrix)
    return (rows @ _adjoint(matrix)) @ matrix


def _guided_basis(matrix, transition, dimension, key):
    # The row space of the transition is retained down to the precision of a
    # float32 guide. The residual supplies the directions this leaves vacant.
    guide_key, fill_key = jax.random.split(key)
    count = min(dimension, transition.shape[1])
    guided, weight = _sketched_rows(transition, count, guide_key)
    order = jnp.argsort(-weight, axis=1)
    guided = jnp.take_along_axis(guided, order[:, :, None], axis=1)
    weight = jnp.take_along_axis(weight, order, axis=1)
    cutoff = 8 * jnp.finfo(matrix.dtype).eps ** 0.5
    live = weight > cutoff * weight[:, :1]

    def fill():
        index = jnp.arange(dimension)
        rank = live.sum(axis=1)[:, None]
        kept = jnp.where((index[:count] < rank)[:, :, None], guided, 0)
        residual = matrix - (matrix @ _adjoint(kept)) @ kept
        extra = _row_basis(_leading(residual, dimension, fill_key))
        order = jnp.where(index < rank, index, count + index - rank)
        candidates = jnp.concatenate([guided, extra], axis=1)
        return _row_basis(jnp.take_along_axis(candidates, order[:, :, None], axis=1))

    if count < dimension:
        return fill()
    return jax.lax.cond(live.all(), lambda: guided, fill)


def _zip_site(source, mpo, right, env, bond_dim, key):
    n, width, r = source.shape[0], mpo.shape[4], right.shape[-1]
    matrix = _local(source, mpo, right)
    dimension = min(bond_dim // n, *matrix.shape[1:])
    if dimension == matrix.shape[2]:
        basis = jnp.broadcast_to(
            jnp.eye(dimension, dtype=matrix.dtype), (n, dimension, dimension)
        )
    elif dimension == matrix.shape[1]:
        basis = _row_basis(matrix)
    elif env is None:
        basis = _row_basis(_leading(matrix, dimension, key))
    else:
        rows = env.swapaxes(1, 2).reshape(n, env.shape[2], -1)
        basis = _guided_basis(matrix, rows @ matrix, dimension, key)
    factor, log_norm = _scaled(matrix @ _adjoint(basis))
    b, w = _grid(n, 2)
    factor = factor.reshape(n, n, source.shape[2], mpo.shape[3], dimension)
    site = basis.reshape(n, dimension, n, width, r).swapaxes(1, 2)
    return factor[(b + w) % n, b], site, log_norm


@partial(jax.jit, static_argnames=("reverse",))
def _finish(source, mpo, right, reverse):
    source, mpo = _mirrored((source, mpo), reverse)
    n = source.shape[0]
    row = _local(source, mpo, right)[0, 0]
    site = jnp.zeros((n, n, 1, mpo.shape[4], right.shape[-1]), row.dtype)
    site, log_norm = _scaled(site.at[0].set(row.reshape(site.shape[1:])))
    return _mirrored((site,), reverse)[0], log_norm


@partial(jax.jit, static_argnames=("reverse",))
def _left_step(env, log_norm, guide, mpo, source, reverse):
    env, increment = _advance(env, *_mirrored((guide, mpo, source), reverse))
    return env, log_norm + increment


@partial(jax.jit, static_argnames=("bond_dim", "reverse"))
def _right_step(right, log_norm, source, mpo, env, bond_dim, reverse, key):
    source, mpo = _mirrored((source, mpo), reverse)
    right, site, increment = _zip_site(source, mpo, right, env, bond_dim, key)
    return right, log_norm + increment, _mirrored((site,), reverse)[0]


def _zip(sites, mpo, envs, bond_dim, reverse, key):
    # Compress every bond from the right. The environments are released as used.
    right, log_norm = _unit(sites[0]), jnp.zeros((), sites[0].real.dtype)
    compressed, factors = [], []
    keys = jax.random.split(key, len(sites))
    for source, operator, site_key in zip(sites[:0:-1], mpo[:0:-1], keys):
        right, log_norm, site = _right_step(
            right, log_norm, source, operator, envs.pop(), bond_dim, reverse, site_key
        )
        compressed.append(site)
        factors.append(right)
    center, increment = _finish(sites[0], mpo[0], right, reverse)
    output = (*compressed, center)
    return output if reverse else output[::-1], log_norm + increment, factors


def apply_guided(
    sites: Sites,
    mpo: Sites,
    guide: Sites,
    bond_dim: int,
    key: jax.Array,
    *,
    reverse: bool = False,
) -> tuple[Sites, jax.Array, jax.Array]:
    """
    Apply and compress an MPO using the row spaces exposed by a guide MPS.

    The input MPS is left canonical by default, and the result is right
    canonical. With reverse=True both directions are swapped. The guide can be
    in any gauge with bond dimensions bounded by bond_dim, the total over the
    charge sectors, which share it equally. The key draws the sketch that fills
    directions left vacant by the guide in wide blocks. Return the normalized
    MPS, its log norm, and the overlap of the unnormalized product with the guide.
    """
    if reverse:
        sites, mpo, guide = sites[::-1], mpo[::-1], guide[::-1]
    env, log_overlap = _unit(sites[0]), jnp.zeros((), sites[0].real.dtype)
    envs = []
    for source, operator, target in zip(sites, mpo, guide):
        envs.append(env)
        env, log_overlap = _left_step(
            env, log_overlap, target, operator, source, reverse
        )
    output, log_norm, _ = _zip(sites, mpo, envs, bond_dim, reverse, key)
    return output, log_norm, env[0, 0, 0, 0, 0] * jnp.exp(log_overlap)


def apply_sdc(
    sites: Sites, mpo: Sites, bond_dim: int, key: jax.Array
) -> tuple[Sites, jax.Array]:
    """
    Apply an MPO by successive deterministic compression (arXiv:2601.19650).

    The factors of a first compression from the right take the place of the
    guide in a second one from the left. The first compression finds its leading
    directions by randomized subspace iteration, so a truncated result depends
    weakly on the key. The input and output are left canonical. Return the
    normalized output with its logarithmic norm.
    """
    _, _, factors = _zip(sites, mpo, [None] * len(sites), bond_dim, False, key)
    n = sites[0].shape[0]
    a, b = _grid(n, 2)
    envs = [jnp.moveaxis(f[b, (a + b) % n], -1, 2) for f in factors]
    # Index zero of the reversed chain is the last site and needs no projection.
    envs = [None, *envs]
    output, log_norm, _ = _zip(sites[::-1], mpo[::-1], envs, bond_dim, True, key)
    return output, log_norm


@jax.jit
def overlap(bra: Sites, ket: Sites) -> jax.Array:
    """Overlap of two MPSs in the same charge blocks, with the bra conjugated."""
    n = bra[0].shape[0]
    c, p = _grid(n, 2)
    env = jnp.zeros((n, 1, 1), ket[0].dtype).at[0].set(1)
    for left, right in zip(bra, ket):
        a = (c + p) % n
        env = jnp.einsum(
            "cpAB,cpAIC,cpBIY->cCY", env[a], left[a, p].conj(), right[a, p]
        )
    return env[0, 0, 0]
