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


def _slice(padded: jax.Array, grid: jax.Array, fermionic: bool) -> jax.Array:
    """Rows of zero-padded site tensors at the occupations ``grid`` of the same rows."""
    index = grid[:, :, None, None, None, None, None]
    tensors = jnp.take_along_axis(padded, index, axis=2)[:, :, 0]
    if not fermionic:
        return tensors
    return tensors * _swap_signs(grid, padded.shape[-1])[:, :, None, None, None, :]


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


def _column(left, bottom, lower, upper, top):
    """Extend the left environment of a two-row band by one column."""
    return jnp.einsum(
        "almc,adb,lrdu,msuv,cve->brse",
        left,
        bottom,
        lower,
        upper,
        top,
        optimize="optimal",
    )


def _unit(dimension: int, bond: int, dtype: jnp.dtype) -> jax.Array:
    """Trivial band environment at the open left or right boundary."""
    return jnp.zeros((dimension, bond, bond, dimension), dtype).at[0, 0, 0, 0].set(1)


def _band(bottom: jax.Array, lower: jax.Array, upper: jax.Array, top: jax.Array):
    """Exact contraction of two rows between boundary MPS below and above them."""
    start = _unit(bottom.shape[1], lower.shape[-1], bottom.dtype)
    carry, _ = jax.lax.scan(
        lambda left, inputs: (_column(left, *inputs), None),
        start,
        (bottom, lower, upper, top),
    )
    return carry[0, 0, 0, 0]


def _exchange_band(rows, occupation, bottom, top, uniforms, fermionic, upper):
    """
    Sequential Metropolis exchanges in one band of two rows between fixed boundary
    MPS, sampling the squared band amplitude. Each column ``x`` proposes the
    vertical exchange at ``x`` and the horizontal exchange between ``x`` and
    ``x + 1`` in the lower row, and in the upper row when ``upper`` is set, with
    ``uniforms[x]`` deciding acceptance. Left and
    right in-band environments are reused, so a proposal contracts one or two
    columns. A vertical exchange changes the particle number of both rows, which
    flips the swap signs of all sites to its left; a second left environment with
    those signs flipped serves it.
    """
    columns = rows.shape[1]

    def sliced(occ):
        return _slice(rows, occ, fermionic)

    def extend(left, x, cols):
        return _column(left, bottom[x], cols[0], cols[1], top[x])

    def right_step(right, inputs):
        b, lo, up, t = inputs
        new = jnp.einsum(
            "adb,lrdu,msuv,cve,brse->almc", b, lo, up, t, right, optimize="optimal"
        )
        return new, right

    unit = _unit(bottom.shape[1], rows.shape[-1], bottom.dtype)
    current = sliced(occupation)
    whole, rights = jax.lax.scan(
        right_step, unit, (bottom, current[0], current[1], top), reverse=True
    )
    rights = jnp.concatenate([rights, unit[None]])
    parity = 1 - 2 * (jnp.arange(rows.shape[-1]) % 2)

    def metropolis(state, new, value, valid, u):
        occ, amp, accepted, proposed = state
        accept = valid & (u * jnp.abs(amp) ** 2 < jnp.abs(value) ** 2)
        return (
            jnp.where(accept, new, occ),
            jnp.where(accept, value, amp),
            accepted + accept,
            proposed + valid,
        ), accept

    def column(carry, inputs):
        x, u = inputs
        left, flipped, *state = carry
        occ = state[0]
        y = jnp.minimum(x + 1, columns - 1)
        new = occ.at[:, x].set(occ[::-1, x])
        value = jnp.sum(extend(flipped, x, sliced(new)[:, x]) * rights[x])
        state, accept = metropolis(state, new, value, occ[0, x] != occ[1, x], u[0])
        left, flipped = jnp.where(accept, flipped, left), jnp.where(
            accept, left, flipped
        )

        def horizontal(state, r, uniform):
            occ = state[0]
            new = occ.at[r, x].set(occ[r, y]).at[r, y].set(occ[r, x])
            cols = sliced(new)
            value = jnp.sum(
                extend(extend(left, x, cols[:, x]), y, cols[:, y]) * rights[x + 1]
            )
            valid = (x < columns - 1) & (occ[r, x] != occ[r, y])
            return metropolis(state, new, value, valid, uniform)[0]

        state = horizontal(state, 0, u[1])
        # the upper row belongs to the band above except in the final band
        state = jax.lax.cond(
            upper, horizontal, lambda state, _, u: state, state, 1, u[2]
        )
        cols = sliced(state[0])[:, x]
        left_next = extend(left, x, cols)
        flipped_next = extend(flipped, x, cols * parity) if fermionic else left_next
        return (left_next, flipped_next, *state), None

    zero = jnp.zeros((), jnp.int32)
    state = (unit, unit, occupation, whole[0, 0, 0, 0], zero, zero)
    (_, _, occupation, _, accepted, proposed), _ = jax.lax.scan(
        column, state, (jnp.arange(columns), uniforms)
    )
    return occupation, accepted, proposed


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
        return _slice(padded, grid, self.peps.fermionic)

    def trivial(self, dtype: jnp.dtype) -> jax.Array:
        shape = (self.peps.columns, self.dimension, self.peps.bond_dim, self.dimension)
        return jnp.zeros(shape, dtype).at[:, 0, 0, 0].set(1)

    def environments(self, grid: jax.Array) -> tuple[jax.Array, jax.Array]:
        """
        Boundary MPS ``bottom[b]`` of the rows below ``b`` and ``top[b]`` of the
        rows above ``b + 1``, for each band ``b`` of rows ``(b, b + 1)``.
        """
        grid = jax.lax.stop_gradient(grid)
        return self._stack(grid[:-2]), self._tops(grid)

    def _stack(self, rows: jax.Array) -> jax.Array:
        """The trivial MPS followed by the MPS after absorbing each of ``rows``."""
        start = self.trivial(rows.dtype)

        def body(mps, row):
            mps = _absorb(mps, row, self.dimension, self.sweeps)
            return mps, mps

        _, envs = jax.lax.scan(body, start, rows)
        return jnp.concatenate([start[None], envs])

    def _tops(self, grid: jax.Array) -> jax.Array:
        return self._stack(grid[:1:-1].swapaxes(-1, -2))[::-1]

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

    def sweep(
        self,
        theta: jax.Array,
        states: jax.Array,
        key: jax.Array,
        batch_size: int | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """
        One sequential exchange sweep of every chain in ``states``, proposing each
        nearest-neighbour particle exchange once, as in arXiv:2506.20106, Sec. II.E.

        The sweep moves up through the bands of rows ``(b, b + 1)``. The top
        boundary MPS of every band are built once from the starting
        configuration, and the bottom one absorbs each row after its last update.
        Band ``b`` updates its vertical bonds and the horizontal bonds of row
        ``b``, and the last band also those of the top row, from left to right
        with reused in-band environments (``_exchange_band``). Every proposal is
        accepted with the ratio of its band contractions at the fixed boundary MPS
        of that band. With exact boundaries each update satisfies detailed balance
        with ``|psi|^2``. At finite dimension band ``b`` targets its own band
        amplitude, which depends on the rows outside it through the truncated
        environments, so the sweep only approximates ``|psi|^2`` sampling.
        Returns the states, the acceptance rate of proposals that move a
        particle, and the new key, like ``vmc.exchange_metropolis``.
        """
        rows, columns = self.peps.rows, self.peps.columns
        padded = self.padded(theta)
        key, subkey = jax.random.split(key)
        uniforms = jax.random.uniform(
            subkey, (states.shape[0], rows - 1, columns, 3), theta.real.dtype
        )

        def chain(inputs):
            occupation, u = inputs
            grid = occupation.reshape(rows, columns)
            tops = self._tops(self.slice(padded, grid))

            def band(carry, inputs):
                bottom, grid, accepted, proposed = carry
                b, top, u = inputs
                pair, a, n = _exchange_band(
                    jax.lax.dynamic_slice_in_dim(padded, b, 2),
                    jax.lax.dynamic_slice_in_dim(grid, b, 2),
                    bottom,
                    top,
                    u,
                    self.peps.fermionic,
                    b == rows - 2,
                )
                lower = self.slice(padded[b][None], pair[:1])[0]
                bottom = _absorb(bottom, lower, self.dimension, self.sweeps)
                grid = jax.lax.dynamic_update_slice_in_dim(grid, pair, b, 0)
                return (bottom, grid, accepted + a, proposed + n), None

            zero = jnp.zeros((), jnp.int32)
            (_, grid, accepted, proposed), _ = jax.lax.scan(
                band,
                (self.trivial(theta.dtype), grid, zero, zero),
                (jnp.arange(rows - 1), tops, u),
            )
            return grid.reshape(-1), accepted, proposed

        states, accepted, proposed = jax.lax.map(
            chain, (states, uniforms), batch_size=batch_size
        )
        return states, accepted.sum() / jnp.maximum(proposed.sum(), 1), key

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
