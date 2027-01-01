"""
Single-layer PEPS amplitudes on open square lattices for variational Monte Carlo,
bosonic or fermionic, contracted exactly along a cached path or approximately
with boundary MPS.
"""

import itertools
import math
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
import opt_einsum as oe


class PEPS:
    """
    PEPS on an open ``rows x columns`` square lattice, site ``i = y * columns + x``.

    Site tensors have legs ``(physical, left, right, down, up)``; legs on the
    boundary have dimension one. The parameters are a flat real or complex vector
    of free entries in site order. A bosonic PEPS has all entries free. A
    fermionic PEPS keeps only parity-even entries, where physical index ``p`` and
    virtual index ``k`` carry parity ``p % 2`` and ``k % 2``, and absorbs the swap of
    each occupied physical leg with the up legs it crosses on its way to the left
    boundary of its row, the convention of arXiv:2506.20106.

    The sampled single-layer network is contracted exactly along a path searched
    on first use. Its cost grows exponentially with the shorter side, so this
    suits lattices up to about 8 x 8 at D=4. Larger ones use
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
        layouts = {}
        for y in range(rows):
            for x in range(columns):
                shape = (
                    phys_dim,
                    bond_dim if x > 0 else 1,
                    bond_dim if x < columns - 1 else 1,
                    bond_dim if y > 0 else 1,
                    bond_dim if y < rows - 1 else 1,
                )
                if shape not in layouts:
                    coordinates = [
                        c
                        for c in itertools.product(*map(range, shape))
                        if not fermionic or sum(c) % 2 == 0
                    ]
                    layouts[shape] = coordinates, np.ravel_multi_index(
                        np.array(coordinates).T, shape
                    )
                coordinates, flat = layouts[shape]
                self.shapes.append(shape)
                self.coordinates.append(coordinates)
                self.flat.append(flat)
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

    @cached_property
    def _path(self):
        equation = (
            ",".join("".join(map(oe.get_symbol, site)) for site in self._labels) + "->"
        )
        path, _ = oe.contract_path(
            equation,
            *self._squeezed,
            shapes=True,
            optimize=oe.RandomGreedy(max_repeats=128),
        )
        return path

    @cached_property
    def padded_indices(self):
        """Map the packed parameters to free entries of uniformly padded sites."""
        shape = (self.shapes[0][0],) + (self.bond_dim,) * 4
        stride = math.prod(shape)
        positions = {}
        indices = np.empty(self.nparams, np.int32)
        for i, site in enumerate(self.shapes):
            if site not in positions:
                positions[site] = np.ravel_multi_index(
                    np.array(self.coordinates[i]).T, shape
                )
            start, stop = self.offsets[i : i + 2]
            indices[start:stop] = i * stride + positions[site]
        return indices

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


def _absorb_step(left, site, row):
    """Extend ``left (k, a, l)`` by an MPS site and a row site to ``(k, u, b, r)``."""
    partial = jnp.einsum("kal,adb->kldb", left, site)
    return jnp.einsum("kldb,lrdu->kubr", partial, row)


def _fit_row(mps, row, opposite, start):
    """
    One left-to-right fit of the MPS sites against the MPO-MPS product without
    forming it. ``opposite[x]`` is the overlap of the target with the guess to the
    right of ``x``, so the optimal site is the projected target in mixed canonical
    gauge.
    """
    dimension = start.shape[0]
    bond = row.shape[-1]

    def step(left, inputs):
        site, tensor, right = inputs
        partial = _absorb_step(left, site, tensor)
        center = jnp.einsum("kubr,jbr->kuj", partial, right)
        basis, _ = jnp.linalg.qr(center.reshape(-1, dimension))
        basis = jax.lax.stop_gradient(basis).reshape(dimension, bond, dimension)
        return jnp.einsum("kuj,kubr->jbr", basis.conj(), partial), (basis, left)

    last, (sites, lefts) = jax.lax.scan(
        step, start, (mps[:-1], row[:-1], opposite[:-1])
    )
    closing = _absorb_step(last, mps[-1], row[-1])[:, :, 0, 0]
    end = jnp.zeros((*closing.shape, dimension), closing.dtype).at[:, :, 0].set(closing)
    return jnp.concatenate([sites, end[None]]), jnp.concatenate([lefts, last[None]])


def _absorb(mps: jax.Array, row: jax.Array, dimension: int, sweeps: int) -> jax.Array:
    """
    Apply a row MPO to a boundary MPS by alternating least squares on the two
    factors, at cost chi^3 D^2 + chi^2 D^4 per site rather than the fused product's
    chi^3 D^3. The previous boundary MPS is the trial for the right overlaps, and
    one left-to-right fit against them gives the initial row; ``sweeps`` further
    pairs of right-to-left and left-to-right fits refine it. A zero overlap stays
    zero so that rows orthogonal to the trial on a suffix are still recovered.
    """
    bond = row.shape[-1]

    def overlap(right, inputs):
        site, tensor, trial = inputs
        new = jnp.einsum(
            "jui,bdc,rsdu,ics->jbr",
            trial.conj(),
            site,
            tensor,
            right,
            optimize="optimal",
        )
        norm = jnp.linalg.norm(new)
        return new / jnp.where(norm > 0, norm, 1), right

    start = jnp.zeros((dimension, mps.shape[1], bond), mps.dtype).at[0, 0, 0].set(1)
    fixed = jax.lax.stop_gradient
    _, rights = jax.lax.scan(overlap, start, (mps, row, fixed(mps)), reverse=True)
    reversed_mps, reversed_row = fixed(mps[::-1].swapaxes(1, 3)), fixed(
        row[::-1].swapaxes(1, 2)
    )
    fitted, lefts = _fit_row(mps, row, rights, start)
    for _ in range(sweeps):
        _, rights = _fit_row(reversed_mps, reversed_row, lefts[::-1], start)
        fitted, lefts = _fit_row(mps, row, rights[::-1], start)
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


def _lefts(bottom, lower, upper, top):
    """Left band environments of the first ``x`` columns, ``x = 0 .. columns``."""
    start = _unit(bottom.shape[1], lower.shape[-1], bottom.dtype)
    _, lefts = jax.lax.scan(
        lambda left, inputs: (_column(left, *inputs),) * 2,
        start,
        (bottom, lower, upper, top),
    )
    return jnp.concatenate([start[None], lefts])


def _rights(bottom, lower, upper, top):
    """Right band environments of the columns from ``x`` on, ``x = 0 .. columns``."""

    def step(right, inputs):
        b, lo, up, t = inputs
        new = jnp.einsum(
            "adb,lrdu,msuv,cve,brse->almc", b, lo, up, t, right, optimize="optimal"
        )
        return new, new

    unit = _unit(bottom.shape[1], lower.shape[-1], bottom.dtype)
    _, rights = jax.lax.scan(step, unit, (bottom, lower, upper, top), reverse=True)
    return jnp.concatenate([rights, unit[None]])


def _flip_left(left, upper, x):
    """
    Left environment of the first ``x`` columns with the swap signs of both rows
    flipped, as after a vertical exchange at or right of ``x``. Flipping multiplies
    every up leg by its parity. For parity-even tensors the product of these signs
    is the parity of the upper row's particles left of ``x`` times that of its open
    right bond, so it is a sign on ``left`` rather than a second environment.
    """
    bond = left.shape[2]
    count = jnp.sum(jnp.where(jnp.arange(upper.shape[0]) < x, upper % 2, 0))
    signs = (1 - 2 * (count % 2)) * (1 - 2 * (jnp.arange(bond) % 2))
    return left * signs[None, None, :, None]


def _exchange_band(rows, occupation, bottom, top, uniforms, fermionic, upper):
    """
    Sequential Metropolis exchanges in one band of two rows between fixed boundary
    MPS, sampling the squared band amplitude. Each column ``x`` proposes the
    vertical exchange at ``x`` and the horizontal exchange between ``x`` and
    ``x + 1`` in the lower row, and in the upper row when ``upper`` is set, with
    ``uniforms[x]`` deciding acceptance. Left and
    right in-band environments are reused, so a proposal contracts one or two
    columns. A vertical exchange changes the particle number of both rows, which
    flips the swap signs of all sites to its left (``_flip_left``).
    """
    columns = rows.shape[1]

    def sliced(occ):
        return _slice(rows, occ, fermionic)

    def extend(left, x, cols):
        return _column(left, bottom[x], cols[0], cols[1], top[x])

    current = sliced(occupation)
    rights = _rights(bottom, current[0], current[1], top)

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
        left, *state = carry
        occ = state[0]
        y = jnp.minimum(x + 1, columns - 1)
        new = occ.at[:, x].set(occ[::-1, x])
        flipped = _flip_left(left, occ[1], x) if fermionic else left
        value = jnp.sum(extend(flipped, x, sliced(new)[:, x]) * rights[x + 1])
        state, accept = metropolis(state, new, value, occ[0, x] != occ[1, x], u[0])
        left = jnp.where(accept, flipped, left)

        def horizontal(state, r, uniform):
            occ = state[0]
            new = occ.at[r, x].set(occ[r, y]).at[r, y].set(occ[r, x])
            cols = sliced(new)
            value = jnp.sum(
                extend(extend(left, x, cols[:, x]), y, cols[:, y]) * rights[y + 1]
            )
            valid = (x < columns - 1) & (occ[r, x] != occ[r, y])
            return metropolis(state, new, value, valid, uniform)[0]

        state = horizontal(state, 0, u[1])
        # the upper row belongs to the band above except in the final band
        state = jax.lax.cond(
            upper, horizontal, lambda state, _, u: state, state, 1, u[2]
        )
        return (extend(left, x, sliced(state[0])[:, x]), *state), None

    zero = jnp.zeros((), jnp.int32)
    unit = _unit(bottom.shape[1], rows.shape[-1], bottom.dtype)
    state = (unit, occupation, rights[0, 0, 0, 0, 0], zero, zero)
    (_, occupation, _, accepted, proposed), _ = jax.lax.scan(
        column, state, (jnp.arange(columns), uniforms)
    )
    return occupation, accepted, proposed


def _absorb_boundary(mps, row, depth, sweeps):
    """Fuse untruncated boundary rows exactly before starting the variational fit."""
    _, dimension, bond, _ = mps.shape
    # At depth y the product width is at most D**(y+1). A wider QR
    # completes a null space arbitrarily and seeds the next truncated fit
    # with directions that depend on the scalar type.
    width = dimension // bond
    if width == 0:
        return _absorb(mps, row, dimension, sweeps)

    def exact():
        edge = mps[:, :width, :, :width]
        fused = jnp.einsum("xadb,xlrdu->xalubr", edge, row)
        size = width * bond
        sites = fused.reshape(len(mps), size, bond, size)
        pad = (0, dimension - size)
        return jnp.pad(sites, ((0, 0), pad, (0, 0), pad))

    if bond == 1:
        return exact()
    layers = 0
    rank = 1
    while rank * bond <= dimension:
        rank *= bond
        layers += 1
    return jax.lax.cond(
        depth < layers, exact, lambda: _absorb(mps, row, dimension, sweeps)
    )


class BoundaryMPS:
    """
    Boundary-MPS contraction of the single-layer network of a :class:`PEPS`, with
    boundary bond dimension ``dimension`` (``D'`` in arXiv:2512.06768), for
    lattices beyond the reach of its exact path.

    From either edge, rows are fused exactly while the product fits in
    ``dimension``. Subsequent rows use the previous boundary as the trial
    for ``_absorb``, with ``sweeps`` pairs of right-to-left and left-to-right
    variational fits. Legs are zero-padded to a uniform size for ``scan``.
    A pair of adjacent rows is contracted exactly
    between the two environments. ``amplitude`` absorbs all rows from the bottom.
    ``ratios`` and ``scores`` build both environments of a configuration once and
    reuse them: a connected configuration that differs from it within two adjacent
    rows is contracted in that band only, and the derivative with respect to a row
    is taken at fixed environments, as in arXiv:2512.06768. Use complex128 for
    small amplitudes. Real bosonic tensors also support float64. Pass packed
    parameters or the rank-seven array from ``padded`` with zero boundary
    padding and any parity constraints already applied. Scores follow the
    input layout. At finite dimension the band estimators approximate
    ratios and scores of the exact PEPS. They can differ from the quotient and
    derivative of the bottom-up sampling amplitude. The lattice needs at least
    two rows and two columns.
    """

    def __init__(self, peps: PEPS, dimension: int, sweeps: int = 1):
        self.peps, self.dimension, self.sweeps = peps, dimension, sweeps

    def padded(self, theta: jax.Array) -> jax.Array:
        """Pack free entries or reuse a zero-padded rank-seven tensor directly."""
        if theta.ndim == 7:
            return theta
        peps = self.peps
        shape = (peps.rows, peps.columns, peps.shapes[0][0]) + (peps.bond_dim,) * 4
        flat = jnp.zeros(math.prod(shape), theta.dtype)
        data = flat.at[peps.padded_indices].set(
            theta, indices_are_sorted=True, unique_indices=True
        )
        return data.reshape(shape)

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

        def body(mps, inputs):
            depth, row = inputs
            mps = _absorb_boundary(mps, row, depth, self.sweeps)
            return mps, mps

        _, envs = jax.lax.scan(body, start, (jnp.arange(len(rows)), rows))
        return jnp.concatenate([start[None], envs])

    def _tops(self, grid: jax.Array) -> jax.Array:
        return self._stack(grid[:1:-1].swapaxes(-1, -2))[::-1]

    def amplitude(self, theta: jax.Array, occupation: jax.Array) -> jax.Array:
        """Amplitude of one configuration, ``occupation`` an integer vector."""
        shape = (self.peps.rows, self.peps.columns)
        grid = self.slice(self.padded(theta), occupation.reshape(shape))
        mps, _ = jax.lax.scan(
            lambda m, x: (_absorb_boundary(m, x[1], x[0], self.sweeps), None),
            self.trivial(theta.dtype),
            (jnp.arange(len(grid) - 2), grid[:-2]),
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
                bottom = _absorb_boundary(bottom, lower, b, self.sweeps)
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
        numerator and denominator. Each flip sets two nearest-neighbour sites, as in
        hopping. A ratio contracts only the two columns from the first changed
        column on between the band's left and right environments, and a vertical
        exchange reuses the left environment through ``_flip_left``.
        """
        return self._estimate(theta, occupation, flips, False)[1]

    def scores(self, theta: jax.Array, occupation: jax.Array) -> jax.Array:
        """
        Estimate log-derivatives at fixed environments. The derivative with respect
        to a row is that of the band starting at it, normalized by the band; the
        last band covers both its rows. The site environments come from the left
        and right in-band environments, shared with ``ratios``.
        """
        return self._estimate(theta, occupation, None, True)[0]

    def estimators(
        self, theta: jax.Array, occupation: jax.Array, flips: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """``scores`` and ``ratios`` from one set of environments."""
        return self._estimate(theta, occupation, flips, True)

    def _estimate(self, theta, occupation, flips, with_scores):
        """Stream the two-row environments, retaining only the requested outputs."""
        rows, columns = self.peps.rows, self.peps.columns
        padded = self.padded(theta)
        occ = occupation.reshape(rows, columns)
        grid = jax.lax.stop_gradient(self.slice(padded, occ))
        bottoms, tops = self.environments(grid)
        ratios = None
        if flips is not None:
            masks = flips.reshape(-1, rows, columns)
            bands = jnp.minimum(jnp.argmax(masks.any(axis=2), axis=1), rows - 2)
            order = jnp.argsort(bands)
            starts = jnp.searchsorted(bands[order], jnp.arange(rows))
            ratios = jnp.zeros(len(flips), theta.dtype)

        def lower(left, b, up, t, right):
            return jnp.einsum(
                "almc,adb,msuv,cve,brse->lrdu",
                left,
                b,
                up,
                t,
                right,
                optimize="optimal",
            )

        def upper(left, b, lo, t, right):
            return jnp.einsum(
                "almc,adb,lrdu,cve,brse->msuv",
                left,
                b,
                lo,
                t,
                right,
                optimize="optimal",
            )

        def band(carry, b):
            values, last = carry
            bottom, top = bottoms[b], tops[b]
            lo, up = grid[b], grid[b + 1]
            lefts = _lefts(bottom, lo, up, top)
            rights = _rights(bottom, lo, up, top)
            value = lefts[-1, 0, 0, 0, 0]
            if flips is not None:
                pair = jax.lax.dynamic_slice_in_dim(padded, b, 2)
                states = jax.lax.dynamic_slice_in_dim(occ, b, 2)

                def update(j, out):
                    i = order[j]
                    flip = jax.lax.dynamic_slice_in_dim(masks[i], b, 2)
                    x = jnp.minimum(jnp.argmax(flip.any(axis=0)), columns - 2)
                    changed = states ^ flip

                    def window(a):
                        return jax.lax.dynamic_slice_in_dim(a, x, 2, axis=1)

                    indices = window(changed)[:, :, None, None, None, None, None]
                    cols = jnp.take_along_axis(window(pair), indices, axis=2)[:, :, 0]
                    left = lefts[x]
                    if self.peps.fermionic:
                        signs = window(_swap_signs(changed, padded.shape[-1]))
                        cols = cols * signs[:, :, None, None, None, :]
                        vertical = flip[0].any() & flip[1].any()
                        swapped = _flip_left(left, states[1], x)
                        left = jnp.where(vertical, swapped, left)
                    for k in range(2):
                        left = _column(
                            left, bottom[x + k], cols[0, k], cols[1, k], top[x + k]
                        )
                    return out.at[i].set(jnp.sum(left * rights[x + 2]) / value)

                values = jax.lax.fori_loop(starts[b], starts[b + 1], update, values)

            sites = None
            if with_scores:
                ll, rr = lefts[:-1], rights[1:]
                sites = jax.vmap(lower)(ll, bottom, up, top, rr) / value
                last = jax.lax.cond(
                    b == rows - 2,
                    lambda: jax.vmap(upper)(ll, bottom, lo, top, rr) / value,
                    lambda: last,
                )
            return (values, last), sites

        last = jnp.zeros_like(grid[0]) if with_scores else None
        (ratios, last), sites = jax.lax.scan(band, (ratios, last), jnp.arange(rows - 1))
        if not with_scores:
            return None, ratios
        cotangent = jnp.concatenate([sites, last[None]])
        if self.peps.fermionic:
            signs = _swap_signs(occ, self.peps.bond_dim)
            cotangent = cotangent * signs[:, :, None, None, None, :]
        index = (jnp.arange(rows)[:, None], jnp.arange(columns), occ)
        scores = jnp.zeros_like(padded).at[index].set(cotangent)
        packed = scores.ravel()[self.peps.padded_indices]
        return (self.padded(packed) if theta.ndim == 7 else packed), ratios
