"""Open Ising strips and Gaussian transfer of their boundary correlations."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc
from jax.scipy.special import entr


def stripe_edges(size: int) -> tuple[jax.Array, jax.Array]:
    """
    Return the edges of a distance-d Ising strip with d*(d-1) bulk spins.

    Two extra spins couple to every spin in their respective end columns.
    Each edge is a pair of site indices. The transverse direction is open.
    """
    nodes = size * (size - 1)
    bulk = jnp.arange(nodes).reshape(size - 1, size)
    left = jnp.full((1, size), nodes)
    right = jnp.full((1, size), nodes + 1)
    columns = jnp.concatenate((left, bulk, right))
    horizontal = jnp.stack((columns[:-1], columns[1:]), axis=-1)
    vertical = jnp.stack((bulk[:, :-1], bulk[:, 1:]), axis=-1)
    return horizontal, vertical


def _pairing(weights):
    indices = jnp.arange(weights.size)
    return weights[:, None] * weights * jnp.sign(indices - indices[:, None])


def _split_frame(frame):
    half = frame.shape[0] // 2
    return frame[:half], frame[half:]


def _vertical_frame(frame, coupling):
    u, v = _split_frame(frame)
    plus, minus = (u + v) / 2, (u - v) / 2
    diagonal = jnp.cosh(2 * coupling[:, None])
    off_diagonal = jnp.sinh(2 * coupling[:, None])
    updated_plus = diagonal * plus[2:] - off_diagonal * minus[1:-1]
    updated_minus = diagonal * minus[1:-1] - off_diagonal * plus[2:]
    plus = plus.at[2:].set(updated_plus)
    minus = minus.at[1:-1].set(updated_minus)
    return jnp.concatenate((plus + minus, plus - minus))


@partial(jax.named_call, name="ising_qr")
def _orthogonalize(frame):
    simulator = tc.FGSSimulator(frame.shape[1], alpha=frame)
    simulator.orthogonal()
    return simulator.get_alpha()


@partial(jax.jit, static_argnames=("allow_zero",))
def ising_boundary_correlation(
    horizontal: jax.Array,
    vertical: jax.Array,
    *,
    window: int | jax.Array = 4,
    allow_zero: bool = False,
) -> jax.Array:
    """
    Contract the signed boundary correlation of an open Ising strip.

    Include the end stars in horizontal, with shape (length + 1, width).
    The vertical bond array has shape (length, width - 1).
    Use the JAX backend of TensorCircuit-NG for the Gaussian frame.
    Set allow_zero for interior transfers that project an empty mode.
    """
    left = jnp.concatenate((jnp.ones(1, horizontal.dtype), jnp.tanh(horizontal[0])))
    identity = jnp.eye(left.size, dtype=horizontal.dtype)
    frame = jnp.concatenate((identity, _pairing(left)))

    def scan_row(current, row):
        index, couplings, horizontal_row = row
        current = _vertical_frame(current, couplings)
        factor = jnp.concatenate(
            (jnp.ones(1, horizontal.dtype), jnp.tanh(horizontal_row))
        )

        def invertible(state):
            u, v = _split_frame(state)
            return jnp.concatenate((u / factor[:, None], v * factor[:, None]))

        if allow_zero:

            def projected(state):
                u, v = _split_frame(state)
                pairing = jnp.linalg.solve(u.T, v.T).T
                pairing = pairing * factor[:, None] * factor
                return jnp.concatenate((identity, (pairing - pairing.T) / 2))

            current = jax.lax.cond(jnp.any(factor == 0), projected, invertible, current)
        else:
            current = invertible(current)
        current = jax.lax.cond(
            (index + 1) % window == 0, _orthogonalize, lambda x: x, current
        )
        return current, None

    frame, _ = jax.lax.scan(
        scan_row,
        frame,
        (jnp.arange(len(vertical) - 1), vertical[:-1], horizontal[1:-1]),
    )
    u, v = _split_frame(_vertical_frame(frame, vertical[-1]))
    er = jnp.tanh(horizontal[-1])
    extended = jnp.concatenate((jnp.zeros(1, horizontal.dtype), er))
    # Obtain the parity amplitude ratio without dividing by the left vacuum overlap.
    inverse_overlap = jnp.linalg.solve(u + _pairing(extended).T @ v, identity[0])
    return -extended @ (v @ inverse_overlap)


def _components(edges, occupied, nodes):
    left, right = edges.T

    def jump(labels):
        return jax.lax.while_loop(
            lambda roots: jnp.any(roots != roots[roots]),
            lambda roots: roots[roots],
            labels,
        )

    def join(labels):
        a, b = labels[left], labels[right]
        high, low = jnp.maximum(a, b), jnp.minimum(a, b)
        return jump(labels.at[high].min(jnp.where(occupied, low, high)))

    sites = jnp.arange(nodes)

    def advance(pair):
        _, current = pair
        return current, join(current)

    _, labels = jax.lax.while_loop(
        lambda pair: jnp.any(pair[0] != pair[1]), advance, (sites - 1, sites)
    )
    return labels


@jax.jit
def swendsen_wang_step(
    key: jax.Array, spins: jax.Array, edges: jax.Array, bond_rate: jax.Array
) -> jax.Array:
    """
    Resample the signs of all Fortuin-Kasteleyn clusters of a ferromagnet.

    The edge activation probability is 1-exp(-2 beta J). A scalar rate gives
    homogeneous bonds. Edges of opposite spins are always inactive.
    """
    bond_key, spin_key = jax.random.split(key)
    left, right = edges.T
    active = jax.random.bernoulli(bond_key, bond_rate, (len(edges),))
    occupied = (spins[left] == spins[right]) & active
    signs = jax.random.bernoulli(spin_key, 0.5, spins.shape).astype(spins.dtype)
    return (2 * signs - 1)[_components(edges, occupied, spins.size)]


def _initial_chains(key, chains, nodes):
    initial, key = jax.random.split(key)
    spins = 2 * jax.random.bernoulli(initial, 0.5, (chains, nodes)).astype(jnp.int8) - 1
    return key, spins


def _spin_sweeps(state, edges, rate, steps):
    def sweep(_, carry):
        key, spins = carry
        key, seeds = jax.random.split(key)

        # Map keys individually. Under vmap, RBG draws the entire batch from key zero.
        def update(pair):
            return swendsen_wang_step(pair[0], pair[1], edges, rate)

        return key, jax.lax.map(update, (jax.random.split(seeds, len(spins)), spins))

    return jax.lax.fori_loop(0, steps, sweep, state)


@partial(jax.jit, static_argnames=("nodes", "chains", "draws", "burn", "thin"))
def sample_ising_spins(
    key: jax.Array,
    beta: jax.Array,
    edges: jax.Array,
    *,
    nodes: int,
    chains: int,
    draws: int,
    burn: int,
    thin: int,
) -> jax.Array:
    """
    Sample a homogeneous ferromagnetic Ising model by cluster updates.

    Thermalize independent chains for burn sweeps and record a draw every
    thin sweeps. The shape is (draws, chains, nodes), with spins -1 or +1.
    """
    rate = -jnp.expm1(-2 * beta)
    ready = _spin_sweeps(_initial_chains(key, chains, nodes), edges, rate, burn)

    def collect(state, _):
        state = _spin_sweeps(state, edges, rate, thin)
        return state, state[1]

    return jax.lax.scan(collect, ready, None, length=draws)[1]


def _bond_uniforms(key, count, h_edges, v_edges, dtype):
    kh, kv = jax.random.split(key)
    return (
        jax.random.uniform(kh, (count, *h_edges.shape[:-1]), dtype=dtype),
        jax.random.uniform(kv, (count, *v_edges.shape[:-1]), dtype=dtype),
    )


def _posterior_observables(h, v, uniforms, beta, gamma, window, allow_zero):
    flip_h, flip_v = uniforms
    p_flip = (1 - gamma) / 2
    coupling = jnp.arctanh(gamma)
    h = beta + coupling * jnp.where(flip_h < p_flip, -h, h)
    v = beta + coupling * jnp.where(flip_v < p_flip, -v, v)
    correlation = jax.vmap(
        partial(ising_boundary_correlation, allow_zero=allow_zero, window=window)
    )(h, v)
    clipped = jnp.clip(correlation, -1.0, 1.0)
    prob = (1.0 + clipped) / 2.0
    entropy = (entr(prob) + entr(1.0 - prob)) / jnp.log(2.0)
    return jnp.stack((entropy, clipped, clipped**2, jnp.abs(clipped)), axis=-1)


@partial(jax.jit, static_argnames=("allow_zero",))
def ising_measurement_observables(
    key: jax.Array,
    spins: jax.Array,
    h_edges: jax.Array,
    v_edges: jax.Array,
    beta: jax.Array,
    gamma: jax.Array,
    *,
    allow_zero: bool = False,
    window: int | jax.Array = 4,
) -> jax.Array:
    """
    Measure the bonds of each spin configuration and contract the posterior.

    Each bond parity is flipped with probability (1-gamma)/2. With strip
    edges from stripe_edges, return rows of entropy, signed boundary
    correlation, squared correlation and absolute correlation. An array of
    strengths shares the bond uniforms and adds a leading field axis.
    """
    h = spins[:, h_edges[..., 0]] * spins[:, h_edges[..., 1]]
    v = spins[:, v_edges[..., 0]] * spins[:, v_edges[..., 1]]
    uniforms = _bond_uniforms(key, len(spins), h_edges, v_edges, gamma.dtype)
    if gamma.ndim == 0:
        return _posterior_observables(h, v, uniforms, beta, gamma, window, allow_zero)
    return jax.lax.map(
        lambda field: _posterior_observables(h, v, uniforms, beta, *field, allow_zero),
        (gamma, jnp.broadcast_to(window, gamma.shape)),
    )


def ising_sample_means(
    key: jax.Array,
    beta: jax.Array,
    edges: jax.Array,
    measure: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    nodes: int,
    chains: int,
    draws: int,
    burn: int,
    thin: int,
    batch_size: int,
    iid_prior: bool = False,
) -> jax.Array:
    """
    Average a block observable over retained samples of each independent Ising chain.

    measure(first_record, spins) observes each configuration independently.
    The trailing rows can be padding. Record indices are draw-major. The
    result starts with the chain axis. Set iid_prior for the independent-spin
    model at beta zero. JIT the surrounding simulation to stage the full scan.
    """
    chain_count = min(chains, batch_size)
    draw_count = min(draws, batch_size // chain_count)
    count = draw_count * chain_count
    tiles = (chains + chain_count - 1) // chain_count
    blocks = (draws + draw_count - 1) // draw_count
    rate = -jnp.expm1(-2 * beta)
    output = jax.eval_shape(measure, 0, jax.ShapeDtypeStruct((count, nodes), jnp.int8))
    features = output.shape[1:]

    def tile(number):
        tile_key = key if tiles == 1 else jax.random.fold_in(key, number)
        state = None
        if not iid_prior:
            state = _spin_sweeps(
                _initial_chains(tile_key, chain_count, nodes), edges, rate, burn
            )

        def draw(current, _):
            current = _spin_sweeps(current, edges, rate, thin)
            return current, current[1]

        def block(carry, _):
            first_draw, current, sums = carry
            if iid_prior:
                seed = jax.random.fold_in(tile_key, first_draw)
                bits = jax.random.bernoulli(seed, 0.5, (count, nodes))
                spins = 2 * bits.astype(jnp.int8) - 1
            else:
                current, spins = jax.lax.scan(draw, current, None, length=draw_count)
                spins = spins.reshape(count, nodes)
            values = measure(first_draw * chains + number * chain_count, spins)
            values = values.reshape(draw_count, chain_count, *features)
            valid = (first_draw + jnp.arange(draw_count) < draws).reshape(
                (draw_count, 1, *(1 for _ in features))
            )
            sums = sums + jnp.sum(jnp.where(valid, values, 0), axis=0)
            return (first_draw + draw_count, current, sums), None

        sums = jnp.zeros(
            (chain_count, *features), jnp.result_type(output.dtype, jnp.float32)
        )
        (_, _, sums), _ = jax.lax.scan(block, (0, state, sums), None, length=blocks)
        return sums / draws

    return jax.lax.map(tile, jnp.arange(tiles)).reshape(-1, *features)[:chains]
