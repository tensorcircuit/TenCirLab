"""
Variational Monte Carlo for number-conserving lattice models: local energies of
Pauli operators, particle-exchange Metropolis sampling, stochastic reconfiguration,
time integrators, and importance-sampled overlaps against a reference state.

States are configurations ``s`` of 0/1 occupations. A wave function enters as
``amplitude(theta, s) -> complex``, holomorphic in the complex parameters ``theta``.
"""

from typing import Callable, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp

Carry = TypeVar("Carry")
Amplitude = Callable[[jax.Array, jax.Array], jax.Array]
Ratios = Callable[[jax.Array, jax.Array, jax.Array], jax.Array]
Estimators = Callable[[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
Sampler = Callable[
    [jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]
]
Velocity = Callable[[jax.Array, Carry], tuple[jax.Array, Carry, jax.Array]]
Stepper = Callable[
    [Velocity[Carry], jax.Array, Carry, float], tuple[jax.Array, Carry, jax.Array]
]


class PauliLocal(NamedTuple):
    """
    Arrays for ``<s|H|s'>`` of a Pauli operator ``H`` on configurations ``s``.

    ``flips[g]`` is the bit mask of the ``g``-th off-diagonal group, ``s' = s ^
    flips[g]``. Term ``t`` contributes ``coefficients[t] * (-1)**(z[t] . s)`` to group
    ``groups[:, t]`` or, for diagonal terms, to ``diagonal[t]``.
    """

    flips: jax.Array
    z: jax.Array
    coefficients: jax.Array
    groups: jax.Array
    diagonal: jax.Array


def pauli_groups(
    operator: tcp.PauliOperator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Group canonical terms by flipped sites. Return the distinct flip masks, each
    term's group index, its Z support and its row-basis Y phase in term order.
    """
    codes = np.asarray([term.word.to_codes() for term in operator.terms]).reshape(
        len(operator.terms), operator.nqubits
    )
    x = np.isin(codes, (1, 2)).astype(np.int32)
    z = np.isin(codes, (2, 3)).astype(np.int32)
    # <s|Y|1-s> = -i (-1)**s and <s|Z|s> = (-1)**s
    phases = np.array([1, -1j, -1, 1j])[(x * z).sum(axis=1) % 4]
    masks, index = np.unique(x, axis=0, return_inverse=True)
    return masks, index.ravel(), z, phases


def pauli_local(operator: tcp.PauliOperator) -> PauliLocal:
    """Prepare a TenCirPauli operator; qubit ``i`` is occupation ``s[i]``."""
    masks, index, z, phases = pauli_groups(operator)
    coefficients = np.array([t.coefficient for t in operator.terms]) * phases
    groups = np.eye(len(masks))[:, index]
    keep = masks.any(axis=1)
    diagonal = (~keep[index]).astype(float)
    return PauliLocal(
        jnp.asarray(masks[keep]),
        jnp.asarray(z),
        jnp.asarray(coefficients),
        jnp.asarray(groups[keep]),
        jnp.asarray(diagonal),
    )


def local_energy(
    amplitude: Amplitude,
    theta: jax.Array,
    s: jax.Array,
    operator: PauliLocal,
    max_connected: int | None = None,
    ratios: Ratios | None = None,
) -> jax.Array:
    """
    ``<s|H|psi> / <s|psi>``. With ``max_connected``, only that many connected
    configurations with the largest matrix elements are contracted, which is exact
    when no configuration has more nonzero elements, e.g. ``4 min(N, L - N)`` for
    nearest-neighbour hopping of ``N`` particles on ``L`` square-lattice sites.
    ``ratios(theta, s, flips) -> psi(s ^ flips) / psi(s)`` replaces the separate
    amplitudes, e.g. ``BoundaryMPS.ratios``, which reuses environments.
    """
    diagonal, elements, flips = connected(operator, s, max_connected)
    if ratios is None:
        values = jax.vmap(amplitude, (None, 0))(theta, s ^ flips)
        return diagonal + elements @ values / amplitude(theta, s)
    return diagonal + elements @ ratios(theta, s, flips)


def connected(
    operator: PauliLocal, s: jax.Array, max_connected: int | None = None
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Diagonal element ``<s|H|s>``, off-diagonal elements ``<s|H|s ^ flips[g]>``, and
    ``flips``, keeping the ``max_connected`` largest elements as in
    ``local_energy``.
    """
    terms = operator.coefficients * (1 - 2 * ((operator.z @ s) % 2))
    elements = operator.groups @ terms
    flips = operator.flips
    if max_connected is not None:
        _, top = jax.lax.top_k(jnp.abs(elements), max_connected)
        elements, flips = elements[top], flips[top]
    return operator.diagonal @ terms, elements, flips


def scores(amplitude: Amplitude, theta: jax.Array, s: jax.Array) -> jax.Array:
    """Log-derivatives ``O_k(s) = d log psi(s) / d theta_k``."""
    value, gradient = jax.value_and_grad(amplitude, holomorphic=True)(theta, s)
    return gradient / value


def metropolis_walk(
    log_weight: Callable[[jax.Array], jax.Array],
    draw: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    states: jax.Array,
    key: jax.Array,
    n_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Advance a batch of independent Metropolis chains. The proposal function
    ``draw(states, key)`` returns proposed states, log-uniform variates and the
    next key. For asymmetric proposals, the correction can be included in
    ``log_weight`` when the proposal ratio factors into a state function.
    """

    def step(carry, _):
        states, current, accepted, key = carry
        proposal, log_uniform, key = draw(states, key)
        proposed = log_weight(proposal)
        accept = log_uniform < proposed - current
        states = jnp.where(accept[:, None], proposal, states)
        current = jnp.where(accept, proposed, current)
        return (states, current, accepted + accept.mean(), key), None

    (states, _, accepted, key), _ = jax.lax.scan(
        step, (states, log_weight(states), 0.0, key), None, length=n_steps
    )
    return states, accepted / n_steps, key


def exchange_metropolis(
    amplitude: Amplitude,
    theta: jax.Array,
    states: jax.Array,
    key: jax.Array,
    n_steps: int,
    batch_size: int | None = None,
    *,
    bonds: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Metropolis chains at fixed particle number, sampling ``|psi|^2``.

    By default move a uniformly chosen particle to a uniformly chosen empty
    site. With a connected edge list ``bonds`` of shape (edges, 2), choose
    uniformly among bonds with unequal occupations. The Hastings ratio then
    includes the old and new numbers of eligible bonds (arXiv:1908.09359,
    Eq. 8). Returns the states, the acceptance rate, and the new key.
    """

    def eligible(s):
        return s[:, bonds[:, 0]] != s[:, bonds[:, 1]]

    def log_prob(s):
        values = jax.lax.map(lambda c: amplitude(theta, c), s, batch_size=batch_size)
        log_weight = 2 * jnp.log(jnp.abs(values))
        if bonds is None:
            return log_weight
        return log_weight - jnp.log(eligible(s).sum(axis=1))

    def draw(states, key):
        key, k1, k2 = jax.random.split(key, 3)
        rows = jnp.arange(states.shape[0])
        if bonds is None:
            u = jax.random.uniform(k1, states.shape)
            i = jnp.argmax(jnp.where(states == 1, u, -1.0), axis=1)
            j = jnp.argmax(jnp.where(states == 0, u, -1.0), axis=1)
        else:
            mask = eligible(states)
            u = jax.random.uniform(k1, mask.shape)
            pick = jnp.argmax(jnp.where(mask, u, -1.0), axis=1)
            i, j = bonds[pick, 0], bonds[pick, 1]
        proposal = (
            states.at[rows, i].set(states[rows, j]).at[rows, j].set(states[rows, i])
        )
        return proposal, jnp.log(jax.random.uniform(k2, rows.shape)), key

    return metropolis_walk(log_prob, draw, states, key, n_steps)


def exchange_sweep(
    amplitude: Amplitude,
    batch_size: int | None = None,
    *,
    bonds: jax.Array | None = None,
) -> Sampler:
    """One sweep of ``exchange_metropolis``: one global or bond proposal per site."""
    return lambda theta, states, key: exchange_metropolis(
        amplitude, theta, states, key, states.shape[1], batch_size, bonds=bonds
    )


def sample_sweeps(
    sweep: Sampler, theta: jax.Array, states: jax.Array, key: jax.Array, n_sweeps: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    ``n_sweeps`` applications of ``sweep(theta, states, key) -> (states,
    acceptance, key)``, e.g. ``BoundaryMPS.sweep``; returns the mean acceptance.
    """

    def body(carry, _):
        states, key = carry
        states, acceptance, key = sweep(theta, states, key)
        return (states, key), acceptance

    (states, key), acceptance = jax.lax.scan(body, (states, key), None, length=n_sweeps)
    return states, acceptance.mean(), key


def shifted_solve(matrix: jax.Array, rhs: jax.Array, diag_shift: float) -> jax.Array:
    """Cholesky solve of ``(matrix + diag_shift) x = rhs``, ``matrix`` Hermitian PSD."""
    shifted = matrix + diag_shift * jnp.eye(matrix.shape[0], dtype=matrix.dtype)
    return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(shifted), rhs)


def sr_solve(o: jax.Array, eloc: jax.Array, diag_shift: float) -> jax.Array:
    """
    Solve the centered stochastic-reconfiguration equations ``S x = F`` with
    ``S = Obar^dag Obar / N``, ``F = Obar^dag Ebar / N``, and a diagonal shift,
    from the full ``N x P`` score matrix.

    Uses the ``P x P`` form when there are more samples ``N`` than parameters
    ``P`` and the ``N x N`` (minSR) form otherwise, as in arXiv:2512.06768. Exact
    null directions of ``Obar``, such as PEPS gauge directions, have no component in
    ``F``, so the shift removes them from the solution without an explicit projector.
    ``sr_moments`` forms the ``P x P`` equations without the score matrix.
    """
    n, p = o.shape
    o = (o - o.mean(axis=0)) / jnp.sqrt(n)
    e = (eloc - eloc.mean()) / jnp.sqrt(n)
    if n > p:
        return shifted_solve(o.conj().T @ o, o.conj().T @ e, diag_shift)
    return o.conj().T @ shifted_solve(o @ o.conj().T, e, diag_shift)


def sr_moments(
    per_sample: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    states: jax.Array,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Centered SR moments ``S = Obar^dag Obar / N`` and ``F = Obar^dag Ebar / N``, and
    the mean and variance of ``E``, streamed over blocks of ``batch_size`` samples,
    which must divide ``N``. ``per_sample(s) -> (O(s), E(s))``.

    Only one ``batch_size x P`` block of scores is held at a time. Each block is
    centered at its own mean and merged into the running moments with the pairwise
    update of Chan, Golub and LeVeque, so no uncentered sums are formed.
    """
    n = states.shape[0]
    blocks = states.reshape(n // batch_size, batch_size, *states.shape[1:])
    o_shape, e_shape = jax.eval_shape(per_sample, states[0])
    p, dtype = o_shape.shape[0], o_shape.dtype
    mixed = jnp.result_type(dtype, e_shape.dtype)

    def merge(moments, block):
        index, batch = block
        o_mean, e_mean, s, f, v = moments
        o, e = jax.vmap(per_sample)(batch)
        o_block, e_block = o.mean(axis=0), e.mean()
        # merging m = index * B earlier samples with B new ones adds the
        # between-block term m B / (m + B) |delta|^2 as one more centered row
        weight = jnp.sqrt(batch_size * index / (index + 1))
        rows = jnp.concatenate(
            [o - o_block, (weight * (o_block - o_mean)).astype(dtype)[None]]
        )
        column = jnp.concatenate(
            [e - e_block, (weight * (e_block - e_mean)).astype(e.dtype)[None]]
        )
        moments = (
            o_mean + (o_block - o_mean) / (index + 1),
            e_mean + (e_block - e_mean) / (index + 1),
            s + rows.conj().T @ rows,
            f + rows.conj().T @ column,
            v + jnp.vdot(column, column).real,
        )
        return moments, None

    zero = (
        jnp.zeros(p, dtype),
        jnp.zeros((), e_shape.dtype),
        jnp.zeros((p, p), dtype),
        jnp.zeros(p, mixed),
        jnp.zeros((), jnp.finfo(e_shape.dtype).dtype),
    )
    (_, e_mean, s, f, v), _ = jax.lax.scan(
        merge, zero, (jnp.arange(len(blocks)), blocks)
    )
    return s / n, f / n, e_mean, v / n


def energy_gradient(
    per_sample: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    states: jax.Array,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Centered force ``F = Obar^dag Ebar / N`` and the mean and variance of ``E``,
    streamed over blocks of ``batch_size`` samples without forming the ``P x P``
    metric matrix. ``batch_size`` must divide ``N`` and
    ``per_sample(s) -> (O(s), E(s))``.
    """
    n = states.shape[0]
    blocks = states.reshape(n // batch_size, batch_size, *states.shape[1:])
    o_shape, e_shape = jax.eval_shape(per_sample, states[0])
    p, dtype = o_shape.shape[0], o_shape.dtype
    mixed = jnp.result_type(dtype, e_shape.dtype)

    def merge(moments, block):
        index, batch = block
        o_mean, e_mean, f, v = moments
        o, e = jax.vmap(per_sample)(batch)
        o_block, e_block = o.mean(axis=0), e.mean()
        weight = jnp.sqrt(batch_size * index / (index + 1))
        rows = jnp.concatenate(
            [o - o_block, (weight * (o_block - o_mean)).astype(dtype)[None]]
        )
        column = jnp.concatenate(
            [e - e_block, (weight * (e_block - e_mean)).astype(e.dtype)[None]]
        )
        moments = (
            o_mean + (o_block - o_mean) / (index + 1),
            e_mean + (e_block - e_mean) / (index + 1),
            f + rows.conj().T @ column,
            v + jnp.vdot(column, column).real,
        )
        return moments, None

    zero = (
        jnp.zeros(p, dtype),
        jnp.zeros((), e_shape.dtype),
        jnp.zeros(p, mixed),
        jnp.zeros((), jnp.finfo(e_shape.dtype).dtype),
    )
    (_, e_mean, f, v), _ = jax.lax.scan(merge, zero, (jnp.arange(len(blocks)), blocks))
    return f / n, e_mean, v / n


def rk4_step(
    velocity: Velocity[Carry], theta: jax.Array, carry: Carry, dt: float
) -> tuple[jax.Array, Carry, jax.Array]:
    """
    Fourth-order Runge-Kutta step of ``d theta / dt = v``, where
    ``velocity(theta, carry) -> (v, carry, info)`` threads sampler state through the
    four stages. Returns the new parameters, carry, and the first stage's info.
    """

    def stage(state, tableau):
        previous, total, carry = state
        offset, weight = tableau
        direction, carry, info = velocity(theta + dt * offset * previous, carry)
        return (direction, total + weight * direction, carry), info

    zero = jnp.zeros_like(theta)
    dtype = theta.real.dtype
    tableau = (
        jnp.array([0.0, 0.5, 0.5, 1.0], dtype=dtype),
        jnp.array([1.0, 2.0, 2.0, 1.0], dtype=dtype),
    )
    (_, total, carry), info = jax.lax.scan(stage, (zero, zero, carry), tableau)
    return theta + dt / 6 * total, carry, info[0]


def explicit_rk(tableau: jax.Array, weights: jax.Array) -> Stepper[Carry]:
    """
    Fixed-step explicit Runge–Kutta with a strictly lower triangular tableau.
    Thread the carry through the stages and return the first stage's diagnostics.
    """

    def step(velocity, theta, carry, dt):
        def stage(state, row):
            directions, carry = state
            index, coefficients = row
            trial = theta + dt * (coefficients @ directions)
            direction, carry, info = velocity(trial, carry)
            return (directions.at[index].set(direction), carry), info

        directions = jnp.zeros((weights.size, theta.size), dtype=theta.dtype)
        (directions, carry), info = jax.lax.scan(
            stage, (directions, carry), (jnp.arange(weights.size), tableau)
        )
        return theta + dt * (weights @ directions), carry, info[0]

    return step


def euler_step(
    velocity: Velocity[Carry], theta: jax.Array, carry: Carry, dt: float
) -> tuple[jax.Array, Carry, jax.Array]:
    """Euler step that threads the velocity evaluation's state and diagnostics."""
    v, carry, info = velocity(theta, carry)
    return theta + dt * v, carry, info


def tvmc_velocity(
    amplitude: Amplitude,
    operator: PauliLocal,
    n_sweeps: int,
    diag_shift: float,
    imaginary: bool = False,
    max_connected: int | None = None,
    batch_size: int | None = None,
    sample_batch_size: int | None = None,
    estimators: Estimators | None = None,
    sweep: Sampler | None = None,
) -> Velocity[tuple[jax.Array, jax.Array]]:
    """
    Parameter velocity of the time-dependent variational principle,
    ``theta' = -i S^{-1} F`` in real time and ``-S^{-1} F`` in imaginary time, with
    ``S`` and ``F`` estimated from Metropolis chains. ``velocity(theta, (states,
    key))`` advances the chains by ``n_sweeps`` exchange moves per site and returns
    ``(v, (states, key), (energy, energy_variance, acceptance))``.
    Energy and score batches use ``batch_size`` (default one sample), which divides
    the number of chains ``N``; global exchange proposals can use
    ``sample_batch_size`` because each contracts only one amplitude. With more
    chains than parameters, the ``P x P`` moments are streamed by ``sr_moments``;
    otherwise the minSR form of ``sr_solve`` uses the full score matrix.
    ``estimators(theta, s, flips) -> (scores, psi(s ^ flips) / psi(s))`` replaces
    the amplitude-based scores and local energy, e.g. ``BoundaryMPS.estimators``,
    which shares environments between them.
    ``sweep`` replaces each sweep of ``N_sites`` global exchanges, as in
    ``sample_sweeps``.
    """

    sweep = sweep or exchange_sweep(amplitude, sample_batch_size)

    def per_sample(theta, s):
        if estimators is None:
            return scores(amplitude, theta, s), local_energy(
                amplitude, theta, s, operator, max_connected
            )
        diagonal, elements, flips = connected(operator, s, max_connected)
        o, ratios = estimators(theta, s, flips)
        return o, diagonal + elements @ ratios

    def velocity(theta, carry):
        states, key = carry
        states, acceptance, key = sample_sweeps(sweep, theta, states, key, n_sweeps)
        n = states.shape[0]
        if n > theta.shape[0]:
            s, f, energy, variance = sr_moments(
                lambda c: per_sample(theta, c), states, batch_size or 1
            )
            x = shifted_solve(s, f, diag_shift)
        else:
            o, eloc = jax.lax.map(
                lambda c: per_sample(theta, c), states, batch_size=batch_size
            )
            x = sr_solve(o, eloc, diag_shift)
            energy, variance = eloc.mean(), eloc.var()
        v = -x if imaginary else -1j * x
        info = jnp.stack([energy.real, variance, acceptance])
        return v, (states, key), info

    return velocity


def overlap_block(ratios: jax.Array, observables: jax.Array) -> jax.Array:
    """
    Sums over a block of samples ``s ~ |phi(s)|^2`` with ``ratios = psi(s) / phi(s)``
    and diagonal ``observables`` of shape ``(samples, k)``: ``[count, sum r, sum w,
    sum w^2, sum w obs_1..k]`` with ``w = |r|^2``. Sums of sub-batches add up.
    """
    w = jnp.abs(ratios) ** 2
    head = jnp.stack([ratios.shape[0], ratios.sum(), w.sum(), w @ w])
    return jnp.concatenate([head, w @ observables])


def overlap_estimate(blocks: np.ndarray) -> dict[str, np.ndarray | np.floating]:
    """
    Self-normalized importance estimates from ``overlap_block`` sums of independent
    blocks, with delete-one-block jackknife errors: the infidelity ``1 -
    |<phi|psi>|^2 / (<phi|phi> <psi|psi>)``, ``<psi|obs|psi> / <psi|psi>``, and the
    effective sample size of the weights.
    """
    blocks = np.asarray(blocks)

    def estimate(sums):
        n, r, w = sums[0].real, sums[1], sums[2].real
        return np.concatenate([[1 - abs(r) ** 2 / (n * w)], sums[4:].real / w])

    total = blocks.sum(axis=0)
    deleted = np.stack([estimate(total - b) for b in blocks])
    m = len(blocks)
    error = np.sqrt((m - 1) / m * ((deleted - deleted.mean(axis=0)) ** 2).sum(axis=0))
    value = estimate(total)
    return {
        "infidelity": value[0],
        "infidelity_error": error[0],
        "observables": value[1:],
        "observables_error": error[1:],
        "effective_samples": total[2].real ** 2 / total[3].real,
    }


def integrate(
    step: Stepper[Carry],
    velocity: Velocity[Carry],
    theta: jax.Array,
    carry: Carry,
    dt: float,
    n_steps: int,
    normalize: Callable[[jax.Array], jax.Array] = lambda theta: theta,
) -> tuple[jax.Array, Carry, jax.Array]:
    """
    ``n_steps`` steps of ``step`` (``rk4_step`` or ``euler_step``) in one scan,
    applying ``normalize`` after each. Returns the parameters, the carry, and the
    per-step info of shape ``(n_steps, ...)``.
    """

    def body(state, _):
        theta, carry = state
        theta, carry, info = step(velocity, theta, carry, dt)
        return (normalize(theta), carry), info

    (theta, carry), info = jax.lax.scan(body, (theta, carry), None, length=n_steps)
    return theta, carry, info
