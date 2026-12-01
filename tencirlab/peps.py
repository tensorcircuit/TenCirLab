"""
Single-layer PEPS amplitudes on open square lattices for variational Monte Carlo,
bosonic or fermionic, contracted exactly along a cached path.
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
    this suits lattices up to about 8 x 8 at D=4; larger ones need boundary-MPS
    contraction, which is not implemented here.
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
        grid = occupation.reshape(self.rows, self.columns) % 2
        # occupied sites to the right of each site in its row
        right = grid.sum(axis=1, keepdims=True) - jnp.cumsum(grid, axis=1)
        signed = []
        for i, t in enumerate(tensors):
            y, x = divmod(i, self.columns)
            parity = np.arange(t.shape[3]) % 2
            signed.append(t * (1 - 2 * ((right[y, x] * parity) % 2)))
        return signed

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
