"""
Single-layer PEPS amplitudes on open square lattices for variational Monte Carlo,
bosonic or fermionic, contracted exactly along a cached path or approximately
with boundary MPS.
"""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import opt_einsum as oe


class PEPS:
    """
    PEPS on an open ``rows x columns`` square lattice, site ``i = y * columns + x``.

    Site tensors have legs ``(physical, left, right, down, up)``; legs on the
    boundary have dimension one. The parameters are one flat complex vector holding
    the free tensor entries site by site. A bosonic PEPS has all entries free. A
    fermionic PEPS keeps only parity-even entries, where physical index ``p`` and
    virtual index ``k`` carry parity ``p % 2`` and ``k % 2``, and absorbs the swap of
    each occupied physical leg with the up legs it crosses on its way to the left
    boundary of its row, the convention of arXiv:2506.20106.

    The sampled single-layer network is contracted exactly along a path searched
    once at construction. Its cost grows exponentially with the shorter side, so
    this suits lattices up to about 8 x 8 at D=4; larger ones use
    :class:`BoundaryMPS`.
    """

    def __init__(
        self,
        rows: int,
        columns: int,
        bond_dim: int,
        phys_dim: int = 2,
        fermionic: bool = True,
    ):
        self.rows, self.columns = rows, columns
        self.nsites = rows * columns
        self.bond_dim, self.fermionic = bond_dim, fermionic
        self.shapes, self.coordinates, self.flat, self.offsets = [], [], [], [0]
        for y in range(rows):
            for x in range(columns):
                shape = (
                    phys_dim,
                    bond_dim if x > 0 else 1,
                    bond_dim if x < columns - 1 else 1,
                    bond_dim if y > 0 else 1,
                    bond_dim if y < rows - 1 else 1,
                )
                coordinates = [
                    c
                    for c in itertools.product(*map(range, shape))
                    if not fermionic or sum(c) % 2 == 0
                ]
                self.shapes.append(shape)
                self.coordinates.append(coordinates)
                self.flat.append(np.ravel_multi_index(np.array(coordinates).T, shape))
                self.offsets.append(self.offsets[-1] + len(coordinates))
        self.nparams = self.offsets[-1]
        labels = [[None] * 4 for _ in range(self.nsites)]
        bond = 0
        for i in range(self.nsites):
            y, x = divmod(i, self.columns)
            if x < self.columns - 1:
                labels[i][1] = labels[i + 1][0] = bond
                bond += 1
            if y < self.rows - 1:
                labels[i][3] = labels[i + self.columns][2] = bond
                bond += 1
        self._labels = [[b for b in site if b is not None] for site in labels]
        self._squeezed = [[self.bond_dim] * len(site) for site in self._labels]
        equation = (
            ",".join("".join(map(oe.get_symbol, site)) for site in self._labels) + "->"
        )
        self._path, _ = oe.contract_path(
            equation,
            *self._squeezed,
            shapes=True,
            optimize=oe.RandomGreedy(max_repeats=128),
        )

    def random_parameters(self, key: jax.Array) -> jax.Array:
        k1, k2 = jax.random.split(key)
        theta = jax.random.normal(k1, (self.nparams,)) + 1j * jax.random.normal(
            k2, (self.nparams,)
        )
        return self.normalize(theta)

    def normalize(self, theta: jax.Array) -> jax.Array:
        """Scale each site tensor to unit norm, which leaves the state unchanged."""
        return jnp.concatenate(
            [
                theta[a:b] / jnp.linalg.norm(theta[a:b])
                for a, b in zip(self.offsets[:-1], self.offsets[1:])
            ]
        )

    def tensors(self, theta: jax.Array) -> list[jax.Array]:
        return [
            jnp.zeros(math.prod(shape), theta.dtype)
            .at[flat]
            .set(theta[a:b])
            .reshape(shape)
            for shape, flat, a, b in zip(
                self.shapes, self.flat, self.offsets[:-1], self.offsets[1:]
            )
        ]

    def sliced(self, theta: jax.Array, occupation: jax.Array) -> list[jax.Array]:
        """Site tensors ``(left, right, down, up)`` at the given physical indices."""
        tensors = [t[occupation[i]] for i, t in enumerate(self.tensors(theta))]
        if not self.fermionic:
            return tensors
        grid = occupation.reshape(self.rows, self.columns)
        signs = _swap_signs(grid, self.bond_dim).reshape(self.nsites, self.bond_dim)
        return [t * signs[i, : t.shape[-1]] for i, t in enumerate(tensors)]

    def amplitude(self, theta: jax.Array, occupation: jax.Array) -> jax.Array:
        """Amplitude of one configuration, ``occupation`` an integer vector."""
        operands = []
        for t, shape, labels in zip(
            self.sliced(theta, occupation), self._squeezed, self._labels
        ):
            operands += [t.reshape(shape), labels]
        return jnp.einsum(*operands, [], optimize=self._path)

    def embed(self, theta: jax.Array, smaller: "PEPS") -> jax.Array:
        """Parameters of this PEPS representing the state of a smaller-D one."""
        positions = []
        for offset, small, large in zip(
            self.offsets, smaller.coordinates, self.coordinates
        ):
            index = {c: k for k, c in enumerate(large)}
            positions += [offset + index[c] for c in small]
        return jnp.zeros(self.nparams, theta.dtype).at[np.array(positions)].set(theta)


def _swap_signs(grid: jax.Array, bond_dim: int) -> jax.Array:
    """
    Signs ``(rows, columns, bond_dim)`` on the up leg from swapping each occupied
    physical leg with the up legs it crosses towards the left boundary of its row.
    """
    odd = grid % 2
    right = odd.sum(axis=1, keepdims=True) - jnp.cumsum(odd, axis=1)
    return 1 - 2 * ((right[..., None] * (np.arange(bond_dim) % 2)) % 2)


def _fit_boundary(product, opposite, start):
    """Fit one site at a time in a mixed canonical gauge, moving to the right."""
    dimension = start.shape[0]
    bond = product.shape[2]

    def step(left, inputs):
        tensor, right = inputs
        partial = jnp.einsum("ia,aub->iub", left, tensor)
        center = jnp.einsum("iub,jb->iuj", partial, right)
        basis, _ = jnp.linalg.qr(center.reshape(-1, dimension))
        basis = jax.lax.stop_gradient(basis)
        return basis.conj().T @ partial.reshape(dimension * bond, -1), (
            basis.reshape(dimension, bond, dimension),
            left,
        )

    last, (sites, lefts) = jax.lax.scan(step, start, (product[:-1], opposite[:-1]))
    return _close_boundary(product[-1], sites, last), jnp.concatenate(
        [lefts, last[None]]
    )


def _close_boundary(tensor, sites, left):
    """Leave the scale in the final center tensor at the open right index."""
    closing = jnp.einsum("ka,au->ku", left, tensor[:, :, 0])
    end = (
        jnp.zeros((*closing.shape, left.shape[0]), tensor.dtype)
        .at[:, :, 0]
        .set(closing)
    )
    return jnp.concatenate([sites, end[None]])


def _absorb(mps: jax.Array, row: jax.Array, dimension: int, sweeps: int) -> jax.Array:
    """
    Apply a row MPO and truncate by its right Gram matrices. Refine this initial
    guess by alternating least squares against the untruncated MPO-MPS product.
    In the mixed canonical gauge the optimal site is the projected target.
    """
    columns, bond = mps.shape[0], row.shape[-1]
    width = dimension * bond
    product = jnp.einsum("xadb,xlrdu->xalubr", mps, row).reshape(
        columns, width, bond, width
    )
    fixed = jax.lax.stop_gradient(product)
    boundary = jnp.zeros((width, width), mps.dtype).at[0, 0].set(1)

    def gram(right, tensor):
        new = jnp.einsum("aub,bc,euc->ae", tensor, right, tensor.conj())
        return new / jnp.trace(new).real, right

    _, grams = jax.lax.scan(gram, boundary, fixed, reverse=True)

    def compress(carry, inputs):
        tensor, right = inputs
        matrix = jnp.einsum("ka,aub->kub", carry, tensor).reshape(width, width)
        frozen = jax.lax.stop_gradient(matrix)
        _, vectors = jnp.linalg.eigh(frozen @ right @ frozen.conj().T)
        isometry = jax.lax.stop_gradient(vectors[:, -dimension:])
        return isometry.conj().T @ matrix, (
            isometry.reshape(dimension, bond, dimension),
            carry,
        )

    start = jnp.zeros((dimension, width), mps.dtype).at[0, 0].set(1)
    last, (sites, lefts) = jax.lax.scan(compress, start, (product[:-1], grams[:-1]))
    if not sweeps:
        return _close_boundary(product[-1], sites, last)

    lefts = jnp.concatenate([lefts, last[None]])
    reversed_product = fixed[::-1].swapaxes(1, 3)
    for _ in range(sweeps):
        _, rights = _fit_boundary(reversed_product, lefts[::-1], start)
        fitted, lefts = _fit_boundary(product, rights[::-1], start)
    return fitted


def _band(bottom: jax.Array, lower: jax.Array, upper: jax.Array, top: jax.Array):
    """Exact contraction of two rows between boundary MPS below and above them."""
    dimension, bond = bottom.shape[1], lower.shape[-1]
    start = jnp.zeros((dimension, bond, bond, dimension), bottom.dtype)

    def step(carry, inputs):
        b, lo, up, t = inputs
        return (
            jnp.einsum(
                "almc,adb,lrdu,msuv,cve->brse", carry, b, lo, up, t, optimize="optimal"
            ),
            None,
        )

    carry, _ = jax.lax.scan(
        step, start.at[0, 0, 0, 0].set(1), (bottom, lower, upper, top)
    )
    return carry[0, 0, 0, 0]


class BoundaryMPS:
    """
    Boundary-MPS contraction of the single-layer network of a :class:`PEPS`, with
    boundary bond dimension ``dimension`` (``D'`` in arXiv:2512.06768), for
    lattices beyond the reach of its exact path.

    Each row uses a density-matrix truncation followed by ``sweeps`` pairs of
    right-to-left and left-to-right variational fits at fixed dimension.
    Rows are absorbed into boundary MPS from the bottom and from the top (see
    ``_absorb``); every leg is zero-padded to a uniform size so that rows and
    columns run in ``scan``. A pair of adjacent rows is then contracted exactly
    between the two environments. ``amplitude`` absorbs all rows from the bottom.
    ``ratios`` and ``scores`` build both environments of a configuration once and
    reuse them: a connected configuration that differs from it within two adjacent
    rows is contracted in that band only, and the derivative with respect to a row
    is taken at fixed environments, as in arXiv:2512.06768. Use complex128 for
    small amplitudes. At finite dimension the band estimators approximate
    ratios and scores of the exact PEPS. They can differ from the quotient and
    derivative of the bottom-up sampling amplitude. The lattice needs at least
    two rows.
    """

    def __init__(self, peps: PEPS, dimension: int, sweeps: int = 1):
        self.peps, self.dimension, self.sweeps = peps, dimension, sweeps

    def padded(self, theta: jax.Array) -> jax.Array:
        """Site tensors ``(rows, columns, physical, left, right, down, up)``."""
        d = self.peps.bond_dim
        tensors = [
            jnp.pad(t, [(0, 0)] + [(0, d - n) for n in t.shape[1:]])
            for t in self.peps.tensors(theta)
        ]
        return jnp.stack(tensors).reshape(
            self.peps.rows, self.peps.columns, *tensors[0].shape
        )

    def slice(self, padded: jax.Array, grid: jax.Array) -> jax.Array:
        """Rows of ``padded`` at the occupations ``grid`` of the same rows."""
        index = grid[:, :, None, None, None, None, None]
        tensors = jnp.take_along_axis(padded, index, axis=2)[:, :, 0]
        if not self.peps.fermionic:
            return tensors
        signs = _swap_signs(grid, self.peps.bond_dim)
        return tensors * signs[:, :, None, None, None, :]

    def trivial(self, dtype: jnp.dtype) -> jax.Array:
        shape = (self.peps.columns, self.dimension, self.peps.bond_dim, self.dimension)
        return jnp.zeros(shape, dtype).at[:, 0, 0, 0].set(1)

    def environments(self, grid: jax.Array) -> tuple[jax.Array, jax.Array]:
        """
        Boundary MPS ``bottom[b]`` of the rows below ``b`` and ``top[b]`` of the
        rows above ``b + 1``, for each band ``b`` of rows ``(b, b + 1)``.
        """
        start = self.trivial(grid.dtype)

        def sweep(rows):
            def body(mps, row):
                mps = _absorb(mps, row, self.dimension, self.sweeps)
                return mps, mps

            _, envs = jax.lax.scan(body, start, rows)
            return jnp.concatenate([start[None], envs])

        grid = jax.lax.stop_gradient(grid)
        return sweep(grid[:-2]), sweep(grid[:1:-1].swapaxes(-1, -2))[::-1]

    def amplitude(self, theta: jax.Array, occupation: jax.Array) -> jax.Array:
        """Amplitude of one configuration, ``occupation`` an integer vector."""
        shape = (self.peps.rows, self.peps.columns)
        grid = self.slice(self.padded(theta), occupation.reshape(shape))
        mps, _ = jax.lax.scan(
            lambda m, row: (_absorb(m, row, self.dimension, self.sweeps), None),
            self.trivial(theta.dtype),
            grid[:-2],
        )
        return _band(mps, grid[-2], grid[-1], self.trivial(theta.dtype))

    def ratios(
        self, theta: jax.Array, occupation: jax.Array, flips: jax.Array
    ) -> jax.Array:
        """
        Estimate ``psi(s ^ flips[g]) / psi(s)`` within the same band for each
        numerator and denominator. Set sites must lie in at most two adjacent
        rows, as in nearest-neighbour hopping.
        """
        rows, shape = self.peps.rows, (self.peps.rows, self.peps.columns)
        padded = self.padded(theta)
        grid = self.slice(padded, occupation.reshape(shape))
        bottom, top = self.environments(grid)
        bands = jnp.arange(rows - 1)
        base = jax.vmap(lambda b: _band(bottom[b], grid[b], grid[b + 1], top[b]))(bands)

        def ratio(flip):
            changed = (occupation ^ flip).reshape(shape)
            b = jnp.minimum(jnp.argmax(flip.reshape(shape).any(axis=1)), rows - 2)
            pair = self.slice(
                jax.lax.dynamic_slice_in_dim(padded, b, 2),
                jax.lax.dynamic_slice_in_dim(changed, b, 2),
            )
            return _band(bottom[b], pair[0], pair[1], top[b]) / base[b]

        return jax.vmap(ratio)(flips)

    def scores(self, theta: jax.Array, occupation: jax.Array) -> jax.Array:
        """
        Estimate log-derivatives at fixed environments. Each derivative contracts
        the band starting at that row. The last band covers both its rows.
        """
        rows, shape = self.peps.rows, (self.peps.rows, self.peps.columns)
        grid = self.slice(self.padded(theta), occupation.reshape(shape))
        bottom, top = self.environments(grid)
        bands = jnp.arange(rows - 1)

        def surrogate(parameters):
            live = self.slice(self.padded(parameters), occupation.reshape(shape))

            def band(b):
                upper = jnp.where(
                    b == rows - 2, live[b + 1], jax.lax.stop_gradient(live[b + 1])
                )
                value = _band(bottom[b], live[b], upper, top[b])
                return value / jax.lax.stop_gradient(value)

            return jax.vmap(band)(bands).sum()

        return jax.grad(surrogate, holomorphic=True)(theta)
