"""Continuous-time Pauli trajectories for local depolarizing evolution."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class LocalTerms(NamedTuple):
    """Incidence table for one- and two-site Pauli Hamiltonian terms."""

    partners: jax.Array
    local: jax.Array
    remote: jax.Array
    couplings: jax.Array


def local_terms(
    n_sites: int,
    sites: np.ndarray,
    codes: np.ndarray,
    couplings: np.ndarray,
) -> LocalTerms:
    """
    Index unique Pauli terms by incident site.

    Each input row gives two site indices and their Pauli codes (I, X, Y, Z
    are 0, 1, 2, 3). For a single-site term use n_sites and code 0
    for the second entry. Each pair of indices with nonidentity codes
    is stored in both orientations.
    """
    incident = [[] for _ in range(n_sites)]
    for (i, j), (a, b), h in zip(sites, codes, couplings):
        incident[i].append((j, a, b, h))
        if b:
            incident[j].append((i, b, a, h))
    max_degree = max(map(len, incident))
    shape = (n_sites + 1, max(1, max_degree))
    partners = np.full(shape, n_sites, dtype=np.int32)
    local = np.zeros(shape, dtype=np.int32)
    remote = np.zeros_like(local)
    weights = np.zeros(shape, dtype=couplings.dtype)
    for i, row in enumerate(incident):
        for k, (j, a, b, h) in enumerate(row):
            partners[i, k], local[i, k], remote[i, k], weights[i, k] = j, a, b, h
    return LocalTerms(*map(jnp.asarray, (partners, local, remote, weights)))


def sparse_pauli_at(
    sites: jax.Array, codes: jax.Array, indices: jax.Array
) -> jax.Array:
    """Gather Pauli codes from sorted sites padded with an out-of-range index."""
    positions = jnp.searchsorted(sites, indices, method="scan_unrolled")
    positions = jnp.minimum(positions, sites.size - 1)
    return jnp.where(sites[positions] == indices, codes[positions], 0)


def _rates(terms, sites, codes):
    partners = terms.partners[sites]
    a, b, h = terms.local[sites], terms.remote[sites], terms.couplings[sites]
    here = codes[:, None]
    there = sparse_pauli_at(sites, codes, partners)
    anti_here = (a != 0) & (here != 0) & (a != here)
    anti_there = (b != 0) & (there != 0) & (b != there)
    # An anticommuting term with at most two sites has exactly one anti site.
    rates = jnp.where(anti_here & ~anti_there, 2 * jnp.abs(h), 0)
    return partners, a, b, h, there, rates


@partial(jax.jit, static_argnames=("readout",))
def sample_pauli_paths(
    keys: jax.Array,
    terms: LocalTerms,
    sites: jax.Array,
    codes: jax.Array,
    damping: jax.Array,
    times: jax.Array,
    readout: Callable,
    readout_data: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """
    Sample Heisenberg expectations for sorted observation times and noise rows.

    Pass one initial nonidentity Pauli word as sorted site and label arrays,
    padded with site n_sites and label 0. Each damping row lists single-site
    Pauli decay rates and a zero for the padding site. The readout evaluates
    the unsigned word on the initial state as readout(sites, codes, data).

    Sample only word-changing jumps at rates |L_PR| and carry their signs.
    In the parity frame of arXiv:2612.30780, same-word sign flips contribute
    exp(-2 integral |flip rate|); their Feynman–Kac correction contributes
    exp(2 integral max(-flip rate, 0)). Combining these gives a single
    weight exp(integral (sum_R!=P |L_PR| + L_PP)) on the word path, which
    can be evaluated for several noise rates at once.

    Returns per-path observations shaped (path, time, noise) and overflow
    flags. Replay any flagged batch with more padding and the same keys.
    """
    sentinel = terms.partners.shape[0] - 1
    stop = times[-1]
    dtype = jnp.result_type(terms.couplings, damping, times)
    zero = jnp.zeros(damping.shape[0], dtype=dtype)
    blank = jnp.zeros((times.size, damping.shape[0]), dtype=zero.dtype)

    def path(key):
        def step(carry):
            rng, start, active, labels, phase, log_weight, values, _ = carry
            rng, clock, draw = jax.random.split(rng, 3)
            partners, a, b, h, other, rates = _rates(terms, active, labels)
            cumulative = jnp.cumsum(rates.reshape(-1))
            total = cumulative[-1]
            wait = jax.random.exponential(clock, dtype=zero.dtype)
            finish = jnp.where(total > 0, start + wait / total, jnp.inf)
            drift = total - damping[:, active].sum(axis=-1)
            elapsed = jnp.maximum(times - start, 0)
            covered = (times >= start) & (times < finish)
            expected = phase * readout(active, labels, readout_data)
            weighted = expected * jnp.exp(
                log_weight + jnp.minimum(elapsed, finish - start)[:, None] * drift
            )
            values = jnp.where(covered[:, None], weighted, values)

            def jump():
                target = jax.random.uniform(draw, dtype=zero.dtype) * total
                slot = jnp.sum(cumulative <= target)
                i, j = jnp.divmod(slot, rates.shape[1])
                partner = partners[i, j]
                p, q = a[i, j], b[i, j]
                new_label = other[i, j] ^ q
                # In i[Q,P], a cyclic ordered local pair contributes -2.
                phase_change = jnp.where(labels[i] == p % 3 + 1, -1, 1)
                new_phase = phase * phase_change * jnp.sign(h[i, j])
                replace = (active == partner) & (partner != sentinel)
                labels_after = jnp.where(replace, new_label, labels)
                labels_after = labels_after.at[i].set(labels[i] ^ p)
                add = (other[i, j] == 0) & (q != 0)
                labels_after = jnp.append(labels_after, jnp.where(add, new_label, 0))
                sites_after = jnp.append(active, partner)
                sites_after = jnp.where(labels_after != 0, sites_after, sentinel)
                sites_after, labels_after = jax.lax.sort_key_val(
                    sites_after, labels_after
                )
                return (
                    sites_after[:-1],
                    labels_after[:-1],
                    new_phase,
                    log_weight + (finish - start) * drift,
                    sites_after[-1] != sentinel,
                )

            active, labels, phase, log_weight, overflow = jax.lax.cond(
                finish <= stop,
                jump,
                lambda: (active, labels, phase, log_weight, False),
            )
            return rng, finish, active, labels, phase, log_weight, values, overflow

        def running(carry):
            return (carry[1] <= stop) & ~carry[-1]

        done = jax.lax.while_loop(
            running,
            step,
            (
                key,
                jnp.zeros((), zero.dtype),
                sites,
                codes,
                jnp.ones((), zero.dtype),
                zero,
                blank,
                jnp.asarray(False),
            ),
        )
        return done[-2:]

    return jax.vmap(path)(keys)
