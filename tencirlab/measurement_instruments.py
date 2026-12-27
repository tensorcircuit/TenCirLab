"""Conditional fourth moments of a qubit probe in monitored brickwork circuits."""

from functools import lru_cache, partial
from itertools import product
from math import comb

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from tencirlab._sampling import index_from_weights
from tencirlab.random_circuits import brickwork_layer


@lru_cache(maxsize=None)
def bloch_operators(order: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Tensor-power coefficient matrices for Bloch monomials of degree two and above."""
    paulis = (
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    mats = {}
    for labels in product(range(4), repeat=order):
        key = tuple(labels.count(i) for i in (1, 2, 3))
        a = np.ones((1, 1))
        for i in labels:
            a = np.kron(a, paulis[i])
        mats[key] = mats.get(key, 0) + a / 2**order
    keys = sorted(k for k in mats if sum(k) >= 2)
    return keys, np.stack([mats[k] for k in keys])


def _expand_bits(sites, n):
    source = np.arange(1 << len(sites), dtype=np.int32)
    result = np.zeros_like(source)
    for i, site in enumerate(sites):
        result |= ((source >> (len(sites) - 1 - i)) & 1) << (n - 1 - site)
    return result


def measurement_routes(n: int, masks: np.ndarray) -> tuple[np.ndarray, ...]:
    """Pack commuting Z measurements into static-width groups of up to five sites."""
    k = min(5, n)
    count = 1 << k
    max_groups = (n + k - 1) // k
    template = (
        np.zeros(count, np.int32),
        np.zeros(1 << (n - k), np.int32),
        np.zeros((count, count)),
        np.zeros(count, np.int32),
        np.int32(0),
    )
    steps = []
    for mask in masks:
        selected = [s for s in range(n) if int(mask) & (1 << (n - 1 - s))]
        groups = []
        for j in range(0, len(selected), k):
            actual = selected[j : j + k]
            dummy = [s for s in range(n) if s not in actual][: k - len(actual)]
            slots = dummy + actual
            rest = [s for s in range(n) if s not in slots]
            codes = np.arange(count)
            mapped = codes % (1 << len(actual))
            groupbits = _expand_bits(actual, n)
            groups.append(
                (
                    _expand_bits(slots, n),
                    _expand_bits(rest, n),
                    (codes[:, None] == mapped).astype(float),
                    groupbits[mapped],
                    np.int32(groupbits[-1]),
                )
            )
        groups.extend([template] * (max_groups - len(groups)))
        steps.append(groups)
    return tuple(np.array([[v[i] for v in layer] for layer in steps]) for i in range(5))


def _monomials(v, degrees):

    def powers(t):
        t2 = t * t
        return (jnp.ones_like(t), t, t2, t2 * t, t2 * t2)

    x, y, z = (powers(v[..., i]) for i in range(3))
    return jnp.stack([x[i] * y[j] * z[k] for i, j, k in degrees], axis=-1)


@partial(jax.jit, static_argnames=("start_parity",))
def conditional_fourth_moments(
    initial: jax.Array,
    gates: jax.Array,
    routing: tuple[jax.Array, ...],
    uniforms: jax.Array,
    start_parity: int,
) -> tuple[jax.Array, jax.Array]:
    """
    Return terminal and conditional-increment estimates of the probe's Bloch moments.

    The terms of degree two through four use the ordering of bloch_operators(4).
    Each column of uniforms is an independent Born history. Integrating over each
    current measurement gives a second unbiased estimate of the same moment.
    """
    batch = uniforms.shape[-1]
    dim = initial.shape[-1]
    codes = routing[0].shape[-1]
    basis = jnp.arange(dim, dtype=jnp.int32)
    ids = jnp.arange(batch)
    degrees = bloch_operators(4)[0]

    def group_step(carry, args):
        psi, correction, previous = carry
        slots, rest, route, physical, mask, u = args

        def project():
            perm = jnp.reshape(slots[:, None] | rest[None, :], (-1,))
            a = jnp.reshape(psi[:, 0, perm], (batch, codes, -1))
            z = jnp.reshape(psi[:, 1, perm], (batch, codes, -1))
            # Sum dummy slots before normalizing the actual measured branches.
            aa = jnp.sum(jnp.abs(a) ** 2, axis=-1)
            zz = jnp.sum(jnp.abs(z) ** 2, axis=-1)
            az = jnp.sum(a * jnp.conj(z), axis=-1)
            stats = jnp.einsum(
                "oc,bck->bok",
                route,
                jnp.stack(
                    (aa + zz, 2 * jnp.real(az), -2 * jnp.imag(az), aa - zz), axis=-1
                ),
            )
            mass = stats[:, :, 0]
            probs = mass / jnp.sum(mass, axis=1, keepdims=True)
            vec = stats[:, :, 1:] / jnp.where(mass > 0, mass, 1.0)[:, :, None]
            moments = _monomials(vec, degrees)
            choice = index_from_weights(mass, u)
            picked = moments[ids, choice]
            innovation = jnp.sum(probs[:, :, None] * moments, axis=1) - picked
            keep = (basis & mask)[None, :] == physical[choice, None]
            state = (
                jnp.where(keep[:, None, :], psi, 0.0)
                / jnp.sqrt(mass[ids, choice])[:, None, None]
            )
            return state, correction + jnp.sum(innovation, axis=0), picked

        return (
            jax.lax.cond(mask != 0, project, lambda: (psi, correction, previous)),
            None,
        )

    def step(carry, args, parity):
        state, correction, previous = carry
        state = brickwork_layer(state, args[0], parity, batched=True)
        return jax.lax.scan(group_step, (state, correction, previous), args[1:])[0]

    def pair(carry, args):
        for j in (0, 1):
            carry = step(carry, tuple(x[j] for x in args), (start_parity + j) % 2)
        return carry, None

    layers = (gates, *routing, uniforms)
    pairs = len(gates) // 2
    probe = initial @ initial.conj().T
    coherence = probe[0, 1]
    bloch = (
        jnp.stack(
            (2 * coherence.real, -2 * coherence.imag, (probe[0, 0] - probe[1, 1]).real)
        )
        / jnp.trace(probe).real
    )
    terminal = _monomials(bloch, degrees)
    carry = (
        jnp.broadcast_to(initial, (batch, *initial.shape)),
        jnp.zeros(len(degrees), initial.real.dtype),
        jnp.broadcast_to(terminal, (batch, len(degrees))),
    )
    if pairs:
        data = tuple(x[: 2 * pairs].reshape(pairs, 2, *x.shape[1:]) for x in layers)
        carry = jax.lax.scan(pair, carry, data)[0]
    if len(gates) % 2:
        carry = step(carry, tuple(x[-1] for x in layers), start_parity)
    _, correction, last = carry
    direct = jnp.mean(last, axis=0)
    return direct, direct + correction / batch


@lru_cache(maxsize=None)
def _dicke_basis_table(order: int) -> np.ndarray:
    basis = np.zeros((1 << order, order + 1))
    for i in range(1 << order):
        weight = i.bit_count()
        basis[i, weight] = 1.0 / np.sqrt(comb(order, weight))
    return basis


@lru_cache(maxsize=None)
def _isotropic_indices() -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    keys = bloch_operators(4)[0]
    axis2 = tuple(
        keys.index(tuple(2 if i == j else 0 for i in range(3))) for j in range(3)
    )
    axis4 = tuple(
        keys.index(tuple(4 if i == j else 0 for i in range(3))) for j in range(3)
    )
    pairs4 = tuple(
        keys.index(tuple(0 if i == j else 2 for i in range(3))) for j in range(3)
    )
    return axis2, axis4, pairs4


def dicke_basis(order: int) -> jax.Array:
    """Orthonormal symmetric-subspace basis for order copies of one qubit."""
    return jnp.asarray(_dicke_basis_table(order))


def qubit_moment_references(order: int) -> tuple[jax.Array, jax.Array]:
    """Return the (Haar, maximally mixed) single-qubit k-copy reference moments."""
    basis = dicke_basis(order)
    return basis @ basis.T / (order + 1), jnp.eye(1 << order, dtype=basis.dtype) / (
        1 << order
    )


def _isotropic_bloch(values: jax.Array) -> jax.Array:
    axis2, axis4, pairs4 = (jnp.asarray(idx) for idx in _isotropic_indices())
    s2 = values[..., axis2].sum(axis=-1, keepdims=True)
    s4 = values[..., axis4].sum(axis=-1, keepdims=True) + 2 * values[..., pairs4].sum(
        axis=-1, keepdims=True
    )
    result = jnp.zeros_like(values)
    result = result.at[..., axis2].set(s2 / 3)
    result = result.at[..., axis4].set(s4 / 5)
    return result.at[..., pairs4].set(s4 / 15)


def _positive_projector(delta: jax.Array) -> jax.Array:
    w, v = jnp.linalg.eigh(delta)
    return (v * (w > 0).astype(v.dtype)) @ v.conj().T


@partial(jax.jit, static_argnames=("exact",))
def fourth_moment_bounds(
    direct: ArrayLike,
    conditional: ArrayLike,
    *,
    exact: bool = False,
    weights: ArrayLike | None = None,
) -> dict[str, jax.Array]:
    """
    Estimate four-copy trace distances to Haar and I/2 from moment batches.

    Combines terminal radial moments from ``direct`` with conditional angular
    increments from ``conditional``. Returns ``{"haar": (upper, dual, radial),
    "identity": (upper, dual, radial)}`` as length-3 JAX arrays combining the
    plug-in upper bound, cross-fitted dual witness, and symmetric-sector radial
    witness.
    """
    direct_arr = jnp.asarray(direct)
    cond_arr = jnp.asarray(conditional)
    real_dtype = jnp.result_type(direct_arr, cond_arr, jnp.float32)
    direct_arr = direct_arr.astype(real_dtype)
    cond_arr = cond_arr.astype(real_dtype)
    weight_arr = None if weights is None else jnp.asarray(weights, dtype=real_dtype)
    complex_dtype = jnp.result_type(real_dtype, 1j)
    haar_ref, ident_ref = qubit_moment_references(4)
    haar_ref = haar_ref.astype(real_dtype)
    ident_ref = ident_ref.astype(real_dtype)
    sym_ref = 5.0 * haar_ref
    basis = dicke_basis(4).astype(real_dtype)
    ops = jnp.asarray(bloch_operators(4)[1], dtype=complex_dtype)
    moments = cond_arr + _isotropic_bloch(direct_arr - cond_arr)

    def matrix(values, counts):
        mean = jnp.average(values, axis=0, weights=counts)
        return ident_ref + jnp.tensordot(mean, ops, axes=1)

    matrices = [matrix(moments, weight_arr)]
    if not exact and moments.shape[0] > 1:
        for start in (0, 1):
            half_weights = None if weight_arr is None else weight_arr[start::2]
            matrices.append(matrix(moments[start::2], half_weights))

    sym_ident = jnp.eye(5, dtype=real_dtype) / 5

    def bounds(target):
        if target == "identity":
            deltas = [m - ident_ref for m in matrices]
            offset = jnp.asarray(0.0, dtype=real_dtype)
            radial = jnp.vdot(sym_ref, deltas[0]).real
        else:
            symmetric = [basis.T @ m @ basis for m in matrices]
            offset = radial = 1.0 - jnp.trace(symmetric[0]).real
            deltas = [m - sym_ident for m in symmetric]
        upper = offset + jnp.maximum(jnp.linalg.eigvalsh(deltas[0]), 0).sum()
        if exact:
            dual = upper
        elif len(deltas) == 1:
            dual = radial
        else:
            first, second = deltas[1:]
            dual = (
                offset
                + (
                    jnp.vdot(_positive_projector(first), second).real
                    + jnp.vdot(_positive_projector(second), first).real
                )
                / 2
            )
        return jnp.stack((upper, dual, radial))

    return {target: bounds(target) for target in ("haar", "identity")}
