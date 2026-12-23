"""
Number-conserving free-fermion (Slater determinant) states in the occupation basis:
exact amplitudes and exact Born sampling, as references for variational states.

A state of ``N`` fermions on ``L`` modes is given by orthonormal orbitals ``U`` of
shape ``(L, N)``, ``|U> = prod_k (sum_i U[i, k] c_i^dag) |0>``. Configurations are
0/1 occupation vectors ``s`` with basis state ``c_{i_1}^dag ... c_{i_N}^dag |0>``,
``i_1 < ... < i_N``, which is the Jordan-Wigner order of TenCirPauli.
"""

import jax
import jax.numpy as jnp


def slater_amplitude(orbitals: jax.Array, s: jax.Array) -> jax.Array:
    """``<s|U> = det U[occupied rows]``."""
    n = orbitals.shape[1]
    occupied = jnp.nonzero(s, size=n)[0]
    det = jnp.linalg.det(orbitals[occupied])
    return jnp.where(jnp.sum(s != 0) == n, det, 0)


def slater_sample(orbitals: jax.Array, key: jax.Array) -> jax.Array:
    """
    One configuration drawn from ``|<s|U>|^2``, measuring the modes in order.

    Conditioning on ``n_i`` updates the correlation matrix ``C = U U^dag`` of the
    unmeasured modes by Wick's theorem, ``C -= C[:, i] C[i, :] / C[i, i]`` for
    ``n_i = 1`` and ``C += C[:, i] C[i, :] / (1 - C[i, i])`` for ``n_i = 0``.
    """
    size = orbitals.shape[0]
    u = jax.random.uniform(key, (size,))

    def measure(c, i):
        p = jnp.clip(c[i, i].real, 0.0, 1.0)
        n = u[i] < p
        column = c[:, i]
        c = c + jnp.where(n, -1 / p, 1 / (1 - p)) * jnp.outer(column, column.conj())
        mask = jnp.arange(size) != i
        return c * (mask[:, None] & mask[None, :]), n.astype(jnp.int32)

    _, s = jax.lax.scan(measure, orbitals @ orbitals.conj().T, jnp.arange(size))
    return s


def slater_vacuum_probability(orbitals: jax.Array) -> jax.Array:
    """Return the probability that a lossy Slater state has emptied.

    ``orbitals`` contains the evolved occupied orbitals as columns.  Linear
    loss makes the one-body covariance ``X X†`` and the vacuum probability is
    ``det(I - X† X)``.  This is the Gram-determinant formula for free-fermion
    loss channels.
    """
    gram = orbitals.conj().T @ orbitals
    return jnp.linalg.det(jnp.eye(gram.shape[0], dtype=gram.dtype) - gram).real


def slater_distance_to_vacuum(orbitals: jax.Array) -> jax.Array:
    """Return ``1 - Pr(vacuum)`` for evolved occupied Slater orbitals."""
    return 1.0 - slater_vacuum_probability(orbitals)


def anderson_lyapunov(
    energies: jax.Array, disorder: jax.Array, strength: float
) -> jax.Array:
    """Estimate amplitude Lyapunov exponents by normalized transfer products.

    ``energies`` has shape ``(n_energy,)`` and ``disorder`` has shape
    ``(n_samples, n_sites)``.  The transfer matrix at site ``j`` is
    ``[[E - strength * eta_j, -1], [1, 0]]``.  The returned array has shape
    ``(n_samples, n_energy)`` and uses the logarithm of the norm accumulated
    at every step, which avoids overflow for long products.
    """
    energies = jnp.asarray(energies)
    disorder = jnp.asarray(disorder)

    def one_sample(eta):
        def step(vector, value):
            transfer = jnp.stack(
                (
                    jnp.stack(
                        (energies - strength * value, -jnp.ones_like(energies)), axis=-1
                    ),
                    jnp.stack(
                        (jnp.ones_like(energies), jnp.zeros_like(energies)), axis=-1
                    ),
                ),
                axis=-2,
            )
            updated = jnp.einsum("eij,ej->ei", transfer, vector)
            norm = jnp.linalg.norm(updated, axis=-1)
            return updated / norm[:, None], jnp.log(norm)

        initial = jnp.tile(
            jnp.array([1.0, 0.0], dtype=energies.dtype), (energies.size, 1)
        )
        _, logs = jax.lax.scan(step, initial, eta)
        return logs.sum(axis=0) / eta.size

    return jax.vmap(one_sample)(disorder)
