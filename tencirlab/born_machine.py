"""
Maximum-likelihood training of real matrix product state Born machines.

The model is p(v) = psi(v)^2 / Z for strings v of a discrete dataset, with psi an
open-boundary MPS. Training follows the two-site sweeps of Han et al., Phys. Rev. X 8,
031012 (2018), arXiv:1709.01662. In the mixed-canonical gauge Z is the squared norm of
the merged tensor, so the likelihood gradient needs no other contraction of the norm.
"""

from functools import partial

import jax
import jax.numpy as jnp

from tencirlab import _mps


def _mirror(sites):
    return sites[::-1].transpose(0, 3, 2, 1)


def _normalize(vectors):
    """Scale each row to unit norm. Zero rows stay zero, with a log scale of -inf."""
    scale = jnp.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / jnp.where(scale > 0, scale, 1), jnp.log(scale[:, 0])


def _select(blocks, symbols):
    """Pick the block (sample, symbol, bond) that each sample's symbol names."""
    return jnp.take_along_axis(blocks, symbols[:, None, None], axis=1)[:, 0]


def _environments(sites, columns):
    """
    Contract each string from the right boundary. Entry k of the first result is the
    normalized environment to the right of site k; the second result is log|psi|.
    """
    edge = jnp.zeros((columns.shape[1], sites.shape[-1]), sites.dtype).at[:, 0].set(1)

    def absorb(right, inputs):
        site, symbols = inputs
        blocks = jnp.einsum("lar,nr->nal", site, right)
        new, log_scale = _normalize(_select(blocks, symbols))
        return new, (right, log_scale)

    _, (rights, log_scales) = jax.lax.scan(absorb, edge, (sites, columns), reverse=True)
    return rights, log_scales.sum(axis=0)


def _split(merged, left_rank, rank):
    """
    Split into a left isometry with rank columns and the remainder.

    Columns beyond the numerical rank of the merged tensor are kept as orthonormal null
    vectors. They carry no amplitude, but let the next bond grow in directions this one
    has not used, also across sites that show a single symbol in all of the data.
    """
    bond, dim = merged.shape[:2]
    matrix = merged.reshape(bond * dim, dim * bond)
    # The shift orders the unused rows of the padding after every null vector.
    unused = jnp.repeat(jnp.arange(bond) >= left_rank, dim)
    gram = matrix @ matrix.T - jnp.trace(matrix @ matrix.T) * jnp.diag(unused)
    vectors = jnp.linalg.eigh(gram)[1][:, ::-1][:, :bond]
    isometry = jnp.where(jnp.arange(bond) < rank, vectors, 0)
    rest = isometry.T @ matrix
    return (
        isometry.reshape(bond, dim, bond),
        (rest / jnp.linalg.norm(rest)).reshape(bond, dim, bond),
    )


def _half_sweep(sites, columns, rate):
    """Update every bond from left to right, moving the center from first to last."""
    dim, bond = sites.shape[2:]
    rights, _ = _environments(sites, columns)
    right_ranks = jnp.any(sites != 0, axis=(1, 2)).sum(axis=-1)
    edge = jnp.zeros((columns.shape[1], bond), sites.dtype).at[:, 0].set(1)

    def update(carry, inputs):
        center, left, left_rank = carry
        following, right, here, there, right_rank = inputs
        merged = jnp.einsum("lam,mbr->labr", center, following)
        # Group strings by the pair of symbols they show on the merged sites.
        pair = here * dim + there
        projected = (left @ merged.reshape(bond, -1)).reshape(-1, dim * dim, bond)
        psi = jnp.sum(_select(projected, pair) * right, axis=1, keepdims=True)
        weights = jax.nn.one_hot(pair, dim * dim, dtype=left.dtype) / psi
        weighted = left[:, :, None] * weights[:, None, :]
        data_term = weighted.reshape(len(left), -1).T @ right / len(left)
        ascent = data_term.reshape(merged.shape) - merged
        size = left_rank * dim * dim * right_rank
        ascent /= jnp.minimum(1, jnp.linalg.norm(ascent) / size**0.25)
        rank = jnp.minimum(dim * jnp.minimum(left_rank, right_rank), bond)
        isometry, center = _split(merged + 2 * rate * ascent, left_rank, rank)
        blocks = (left @ isometry.reshape(bond, -1)).reshape(-1, dim, bond)
        left, _ = _normalize(_select(blocks, here))
        return (center, left, rank), isometry

    (center, _, _), isometries = jax.lax.scan(
        update,
        (sites[0], edge, jnp.ones_like(right_ranks[0])),
        (sites[1:], rights[1:], columns[:-1], columns[1:], right_ranks[1:]),
    )
    return jnp.concatenate([isometries, center[None]])


def pad(tensors: tuple[jax.Array, ...], max_bond: int) -> jax.Array:
    """Allocate the training state, (sites, max_bond, dim, max_bond), of an MPS."""
    sites = _mps.pad_mps(tensors)
    grow = max_bond - sites.shape[-1]
    return jnp.pad(sites, ((0, 0), (0, grow), (0, 0), (0, grow)))


def unpad(sites: jax.Array) -> tuple[jax.Array, ...]:
    """Return the site tensors of a training state."""
    return _mps.site_tensors(sites)


@partial(jax.jit, donate_argnames="sites")
def train_loop(
    sites: jax.Array, data: jax.Array, rate: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Sweep all bonds from left to right and back, with one gradient step per bond.

    The state comes from pad, and its buffer is reused for the result. The real MPS is
    normalized with its canonical center at site zero, on entry and on return. Data has
    shape (samples, sites) and integer symbols. Each merged tensor of n elements moves
    by 2 * rate * g, where g is minus half the gradient of the mean negative
    log-likelihood (NLL), rescaled to norm n^(1/4) when it is shorter. Each bond can
    double at every visit, up to the padded size. The second result is the mean NLL
    after the loop.
    """
    columns = jnp.asarray(data, jnp.int32).T
    sites = _half_sweep(sites, columns, rate)
    sites = _mirror(_half_sweep(_mirror(sites), columns[::-1], rate))
    _, log_psi = _environments(sites, columns)
    return sites, -2 * log_psi.mean()


@jax.jit
def log_probability(tensors: tuple[jax.Array, ...], data: jax.Array) -> jax.Array:
    """Log-probability of each string under a normalized real MPS, or -inf."""
    columns = jnp.asarray(data, jnp.int32).T
    return 2 * _environments(_mps.pad_mps(tensors), columns)[1]


def random_mps(
    key: jax.Array, sites: int, bond: int, dim: int = 2
) -> tuple[jax.Array, ...]:
    """Draw a normalized MPS with Gaussian tensors, canonical at site zero."""
    tensors = []
    carry = jnp.ones((1, 1))
    for site, subkey in reversed(list(enumerate(jax.random.split(key, sites)))):
        tensor = jax.random.normal(subkey, (1 if site == 0 else bond, dim, bond))
        if site == sites - 1:
            tensor = tensor[:, :, :1]
        tensor = tensor @ carry
        left, _, right = tensor.shape
        if site == 0:
            tensors.append(tensor / jnp.linalg.norm(tensor))
        else:
            q, r = jnp.linalg.qr(tensor.reshape(left, dim * right).T)
            tensors.append(q.T.reshape(-1, dim, right))
            carry = r.T / jnp.linalg.norm(r)
    return tuple(tensors[::-1])
