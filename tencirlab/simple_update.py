"""Simple-update dynamics on edge-coloured spin networks."""

from collections import defaultdict
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np


def _pair(a, b, singular, gate, cap=None):
    """Update a bond with its shared leg on axis -1 and physical spin on axis -2."""
    chi = singular.size
    spec_a, spec_b = a.shape[:-2], b.shape[:-2]
    la, lb = math.prod(spec_a), math.prod(spec_b)
    a2 = a.reshape(la, 2, chi)
    b2 = b.reshape(lb, 2, chi)
    inv = jnp.where(singular > 1e-12, 1 / singular, 0)
    qa = qb = None
    if la > 2 * chi:
        qa, ra = jnp.linalg.qr(a2.reshape(la, 2 * chi))
        a_eff = ra.reshape(-1, 2, chi)
    else:
        a_eff = a2
    if lb > 2 * chi and la > 1:
        qb, rb = jnp.linalg.qr(b2.reshape(lb, 2 * chi))
        b_eff = rb.reshape(-1, 2, chi)
    else:
        b_eff = b2
    theta = jnp.einsum("lsi,rti->lsrt", a_eff * inv, b_eff)
    theta = jnp.einsum("lsrt,uvst->lurv", theta, gate)
    ra_dim, rb_dim = a_eff.shape[0], b_eff.shape[0]
    u, s, vh = jnp.linalg.svd(
        theta.reshape(ra_dim * 2, rb_dim * 2), full_matrices=False
    )
    if cap is not None:
        chi = min(cap, s.size)
    rank = min(chi, s.size)
    sk = s[:rank] / jnp.linalg.norm(s[:rank])
    a_core = (u[:, :rank] * sk).reshape(ra_dim, 2, rank)
    b_core = vh[:rank].T.reshape(rb_dim, 2, rank)
    if qa is not None:
        a_core = (qa @ a_core.reshape(ra_dim, 2 * rank)).reshape(la, 2, rank)
    if qb is not None:
        b_core = (qb @ b_core.reshape(rb_dim, 2 * rank)).reshape(lb, 2, rank)
    b_core = b_core * sk
    if rank < chi:
        s_out = jnp.zeros(chi, s.dtype).at[:rank].set(sk)
        a_out = jnp.zeros((la, 2, chi), a.dtype).at[:, :, :rank].set(a_core)
        b_out = jnp.zeros((lb, 2, chi), b.dtype).at[:, :, :rank].set(b_core)
    else:
        s_out, a_out, b_out = sk, a_core, b_core
    return a_out.reshape(*spec_a, 2, chi), b_out.reshape(*spec_b, 2, chi), s_out


def _scan_same(state, elem, *, axa, axb, gate):
    idx_a, idx_b, weight = elem
    sa = jnp.moveaxis(state[idx_a], axa, -1)
    sb = jnp.moveaxis(state[idx_b], axb, -1)
    ua, ub, new = _pair(sa, sb, weight, gate)
    state = state.at[idx_a].set(jnp.moveaxis(ua, -1, axa))
    state = state.at[idx_b].set(jnp.moveaxis(ub, -1, axb))
    return state, new


def _scan_diff(pair_states, elem, *, axa, axb, gate):
    sta, stb = pair_states
    idx_a, idx_b, weight = elem
    sa = jnp.moveaxis(sta[idx_a], axa, -1)
    sb = jnp.moveaxis(stb[idx_b], axb, -1)
    ua, ub, new = _pair(sa, sb, weight, gate)
    sta = sta.at[idx_a].set(jnp.moveaxis(ua, -1, axa))
    stb = stb.at[idx_b].set(jnp.moveaxis(ub, -1, axb))
    return (sta, stb), new


def _apply_group(states, degrees, meta, indices, weight, gate):
    ba, axa, bb, axb = meta
    ia, ib = indices
    if degrees[ba] < 3 and degrees[bb] < 3:
        sa = jnp.moveaxis(states[ba][ia], 1 + axa, -1)
        sb = jnp.moveaxis(states[bb][ib], 1 + axb, -1)
        ua, ub, new = jax.vmap(_pair, in_axes=(0, 0, 0, None))(sa, sb, weight, gate)
        states[ba] = states[ba].at[ia].set(jnp.moveaxis(ua, -1, 1 + axa))
        states[bb] = states[bb].at[ib].set(jnp.moveaxis(ub, -1, 1 + axb))
        return new
    if ba == bb:
        body = partial(_scan_same, axa=axa, axb=axb, gate=gate)
        states[ba], new = jax.lax.scan(body, states[ba], (ia, ib, weight))
        return new
    body = partial(_scan_diff, axa=axa, axb=axb, gate=gate)
    (states[ba], states[bb]), new = jax.lax.scan(
        body, (states[ba], states[bb]), (ia, ib, weight)
    )
    return new


def _prepare(n_sites, layers):
    incident = [[] for _ in range(n_sites)]
    for color, pairs in enumerate(layers):
        for i, j in pairs:
            incident[i].append(color)
            incident[j].append(color)
    degrees = tuple(sorted({len(inc) for inc in incident}))
    deg_to_bucket = {d: idx for idx, d in enumerate(degrees)}
    buckets = [
        np.array([v for v, inc in enumerate(incident) if len(inc) == d], dtype=int)
        for d in degrees
    ]
    local_pos = np.empty(n_sites, dtype=int)
    for sites in buckets:
        local_pos[sites] = np.arange(len(sites))
    inv_order = jnp.asarray(np.argsort(np.concatenate(buckets)))
    slot = [{c: ax for ax, c in enumerate(inc)} for inc in incident]

    plan_meta = []
    plan_idx = []
    flat_ids = []
    edge_id = 0
    for color, pairs in enumerate(layers):
        groups = defaultdict(list)
        for i, j in pairs:
            di, dj = len(incident[i]), len(incident[j])
            axi, axj = slot[i][color], slot[j][color]
            if (di, axi) > (dj, axj):
                i, j, di, dj, axi, axj = j, i, dj, di, axj, axi
            groups[(di, axi, dj, axj)].append((local_pos[i], local_pos[j], edge_id))
            edge_id += 1
        layer_meta = []
        layer_idx = []
        for (di, axi, dj, axj), edges in sorted(groups.items()):
            ia, ib, eids = np.asarray(edges, dtype=int).T
            layer_meta.append((deg_to_bucket[di], axi, deg_to_bucket[dj], axj))
            layer_idx.append((jnp.asarray(ia), jnp.asarray(ib)))
            flat_ids.append(eids)
        plan_meta.append(tuple(layer_meta))
        plan_idx.append(tuple(layer_idx))
    edge_order = (
        jnp.asarray(np.argsort(np.concatenate(flat_ids)))
        if flat_ids
        else jnp.zeros(0, dtype=int)
    )
    bucket_sites = tuple(jnp.asarray(sites) for sites in buckets)
    return (
        degrees,
        bucket_sites,
        inv_order,
        edge_order,
        tuple(plan_meta),
        tuple(plan_idx),
    )


def _measure(states, degrees, inv_order):
    probs = [
        (jnp.abs(state) ** 2).sum(axis=tuple(range(1, d + 1)))
        for state, d in zip(states, degrees)
    ]
    prob = jnp.concatenate(probs, axis=0)[inv_order]
    return (prob[:, 0] - prob[:, 1]) / prob.sum(-1)


def _leg_pairs(states, degrees, plan_meta, plan_idx):
    """Linear indices of the two virtual legs on each edge, in spectrum order."""
    starts = np.cumsum([0] + [len(t) * d for t, d in zip(states, degrees)])
    pairs = []
    for layer, ids in zip(plan_meta, plan_idx):
        for (a, x, b, y), (i, j) in zip(layer, ids):
            left = starts[a] + i * degrees[a] + x
            right = starts[b] + j * degrees[b] + y
            pairs.append(jnp.stack((left, right), axis=1))
    return jnp.concatenate(pairs)


def _apply_site_leg(site, matrix, axis):
    # Row-vector convention for virtual indices on a single site tensor.
    t = jnp.moveaxis(site, axis, -1)
    product = t.reshape(-1, t.shape[-1]) @ matrix
    return jnp.moveaxis(product.reshape(t.shape), -1, axis)


def _cavity_gram(site, outgoing, weight, incoming):
    """Contract incoming messages on all other legs and normalize the Gram matrix."""
    dressed = site
    for axis, m in incoming:
        dressed = _apply_site_leg(dressed, m.T, axis)
    inv = jnp.where(weight > 1e-12, 1 / weight, 0)
    a = jnp.moveaxis(site, outgoing, -1).reshape(-1, weight.size)
    b = jnp.moveaxis(dressed, outgoing, -1).reshape(-1, weight.size)
    gram = (a.conj().T @ b) * inv[:, None] * inv[None, :]
    return gram / jnp.linalg.norm(gram)


def _site_cavities(site, msg, weights):
    degree = site.ndim - 1
    return jnp.stack(
        [
            _cavity_gram(
                site, k, weights[k], [(j, msg[j]) for j in range(degree) if j != k]
            )
            for k in range(degree)
        ]
    )


def _site_gauge(site, mats):
    for axis in range(site.ndim - 1):
        site = _apply_site_leg(site, mats[axis], axis)
    return site / jnp.linalg.norm(site)


def _by_site(states, values):
    start = 0
    for t in states:
        degree = t.ndim - 2
        stop = start + len(t) * degree
        yield values[start:stop].reshape(len(t), degree, *values.shape[1:])
        start = stop


def _cavities(states, incoming, local):
    """Contract all but one virtual leg of each double tensor, Eq. (10)."""
    result = []
    for t, messages, weights in zip(
        states, _by_site(states, incoming), _by_site(states, local)
    ):
        degree = t.ndim - 2
        if not degree:
            continue
        if degree >= 3:
            grams = jax.lax.map(
                lambda trio: _site_cavities(*trio), (t, messages, weights)
            )
        else:
            grams = jax.vmap(_site_cavities)(t, messages, weights)
        result.append(grams.reshape(-1, t.shape[1], t.shape[1]))
    return jnp.concatenate(result)


def _regauge(states, spectra, pairs, iterations):
    """Parallel belief propagation followed by a Vidal gauge transformation."""
    blocks, tree = jax.tree.flatten(spectra)
    lam = jnp.concatenate(blocks)
    legs = pairs.ravel()
    local = (
        jnp.zeros((len(legs), lam.shape[-1]), lam.dtype)
        .at[legs]
        .set(jnp.repeat(lam, 2, axis=0))
    )

    def update(_, messages):
        incoming = (
            jnp.zeros_like(messages).at[legs].set(messages[pairs[:, ::-1].ravel()])
        )
        return _cavities(states, incoming, local)

    initial = jnp.broadcast_to(
        jnp.eye(lam.shape[1], dtype=states[0].dtype),
        (len(legs), lam.shape[1], lam.shape[1]),
    )
    messages = jax.lax.fori_loop(0, iterations, update, initial)
    values, vectors = jnp.linalg.eigh(messages)
    # X^dagger X = M. For X_L Lambda X_R^T = U S V^dagger the new
    # left site absorbs X_R^T V and the right one X_L^T U*, avoiding inverses.
    roots = vectors.conj() * jnp.sqrt(jnp.maximum(values, 0))[:, None, :]
    left, right = roots[pairs[:, 0]], roots[pairs[:, 1]]
    u, s, vh = jnp.linalg.svd((left.mT * lam[:, None, :]) @ right, full_matrices=False)
    gauges = jnp.zeros_like(messages).at[pairs[:, 0]].set(right @ vh.conj().mT)
    gauges = gauges.at[pairs[:, 1]].set(left @ u.conj())
    result = []
    for t, matrices in zip(states, _by_site(states, gauges)):
        if t.ndim - 2 >= 3:
            transformed = jax.lax.map(lambda pair: _site_gauge(*pair), (t, matrices))
        else:
            transformed = jax.vmap(_site_gauge)(t, matrices)
        result.append(transformed)
    s = s / jnp.linalg.norm(s, axis=1, keepdims=True)
    return tuple(result), jax.tree.unflatten(
        tree, jnp.split(s, np.cumsum([len(b) for b in blocks[:-1]]))
    )


@partial(
    jax.jit,
    static_argnames=(
        "degrees",
        "plan_meta",
        "chi",
        "periods",
        "bp_iterations",
        "return_entropy",
    ),
)
def _run(
    start,
    bucket_sites,
    inv_order,
    edge_order,
    plan_idx,
    single,
    gate,
    degrees,
    plan_meta,
    chi,
    periods,
    bp_iterations,
    return_entropy,
):
    dtype = jnp.result_type(start, single, gate)
    states = tuple(
        jnp.zeros((len(sites), *(chi,) * d, 2), dtype)
        .at[(slice(None),) + (0,) * d]
        .set(start[sites])
        for d, sites in zip(degrees, bucket_sites)
    )
    spectra = tuple(
        tuple(
            jnp.zeros((len(ia), chi), states[0].real.dtype).at[:, 0].set(1)
            for ia, _ in layer_idx
        )
        for layer_idx in plan_idx
    )

    pairs = _leg_pairs(states, degrees, plan_meta, plan_idx) if bp_iterations else None

    def step(carry, inputs):
        st, weights = carry
        rotation, interaction = inputs
        st_list = [jnp.einsum("ij,...j->...i", rotation, s) for s in st]
        new_weights = []
        for layer_meta, layer_idx, layer_w in zip(plan_meta, plan_idx, weights):
            lw = tuple(
                _apply_group(st_list, degrees, meta, idx, w, interaction)
                for meta, idx, w in zip(layer_meta, layer_idx, layer_w)
            )
            new_weights.append(lw)
        result = tuple(st_list), tuple(new_weights)
        if bp_iterations:
            result = _regauge(*result, pairs, bp_iterations)
        z = _measure(result[0], degrees, inv_order)
        if return_entropy:
            probs = jnp.concatenate(jax.tree.leaves(result[1])) ** 2
            entropy = -jnp.sum(jax.scipy.special.xlogy(probs, probs), axis=1) / jnp.log(
                2.0
            )
            return result, (z, entropy[edge_order])
        return result, z

    rotations = jnp.broadcast_to(single, (periods, 2, 2))
    gates = jnp.broadcast_to(gate, (periods, 2, 2, 2, 2))
    _, rows = jax.lax.scan(step, (states, spectra), (rotations, gates))
    initial = _measure(states, degrees, inv_order)
    if return_entropy:
        return jnp.vstack((initial, rows[0])), jnp.pad(rows[1], ((1, 0), (0, 0)))
    return jnp.vstack((initial, rows))


def graph_magnetization(
    start: jax.Array,
    layers: list[list[tuple[int, int]]],
    single: jax.Array,
    gate: jax.Array,
    chi: int,
    periods: int,
    *,
    bp_iterations: int = 0,
    return_entropy: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """
    Return local Z at steps 0 through periods from normalized product spinors.

    Each step applies a common single-site gate then a swap-symmetric two-qubit
    gate on each bond in layer order. Pass disjoint-bond matchings; sites are
    stored and batched by actual degree without padding missing virtual legs,
    and bonds touching degree-three sites are scanned sequentially to keep
    QR/SVD workspace bounded. Keep up to chi Schmidt values on each edge.
    The product environment used for truncation and readout is approximate on
    loops. On trees it is exact in the absence of truncation.

    Either gate can have a leading period axis. A positive bp_iterations
    runs that many cavity updates and restores the Vidal gauge after each
    period, mapping sites of degree three or higher sequentially to keep
    workspace bounded. With return_entropy also return per-bond entropies in
    bits (shape (periods + 1, n_edges) in layer-flattened input order) from
    the squared singular values, an estimate on graphs with cycles.
    """
    degrees, bucket_sites, inv_order, edge_order, plan_meta, plan_idx = _prepare(
        len(start), layers
    )
    return _run(
        start,
        bucket_sites,
        inv_order,
        edge_order,
        plan_idx,
        single,
        gate.reshape(-1, 2, 2, 2, 2),
        degrees,
        plan_meta,
        chi,
        periods,
        bp_iterations,
        return_entropy,
    )


_grow = jax.jit(_pair, static_argnames=("cap",))


@jax.jit
def _incoming(site, messages):
    result = site
    for axis, m in enumerate(messages):
        result = _apply_site_leg(result, m.T, axis)
    return result


@jax.jit
def _message(site, weight, others):
    # The outgoing leg is last before the physical index.
    return _cavity_gram(site, site.ndim - 2, weight, tuple(enumerate(others)))


def lightcone_magnetization(
    start: jax.Array,
    layers: list[list[tuple[int, int]]],
    singles: list[jax.Array],
    diagonals: list[jax.Array],
    chi: int,
    site: int,
    *,
    bp_iterations: int = 3,
) -> jax.Array:
    """
    Approximate final Z at one vertex with simple updates in its causal cone.

    Start from normalized spinors of shape (sites, 2). Each period applies
    singles[t] everywhere, then the symmetric diagonal gate diagonals[t]
    (shape 2 x 2 x 2 x 2) on every edge in matching order. Pass one extra
    single-site gate for the final readout. As the two-site gates commute,
    the cone expands by one graph edge per period, independent of coloring.

    Each bond starts at rank one and grows by at most a factor of two per
    diagonal gate up to chi. Compile the pair and message contractions per
    local shape, since the ranks change across layers. Use bp_iterations
    cavity steps from identity at readout (arXiv:2306.14887, Eqs. 7–10).
    """
    pairs = [edge for layer in layers for edge in layer]
    live = {site}
    cones = []
    for _ in diagonals:
        bonds = [(i, j) for i, j in pairs if i in live or j in live]
        live = live.union(*bonds)
        cones.append((live, bonds))
    adj = {i: [] for i in live}
    weights = {}
    for i, j in cones[-1][1]:
        adj[i].append(j)
        adj[j].append(i)
        weights[i, j] = jnp.ones(1, dtype=start.real.dtype)
    state = {i: start[i].reshape((1,) * len(adj[i]) + (2,)) for i in live}
    for rx, g, (active, bonds) in zip(singles[:-1], diagonals, reversed(cones)):
        for i in active:
            state[i] = state[i] @ rx.T
        for i, j in bonds:
            x, y = adj[i].index(j), adj[j].index(i)
            a = jnp.moveaxis(state[i], x, -1)
            b = jnp.moveaxis(state[j], y, -1)
            cap = min(chi, 2 * weights[i, j].size)
            a, b, weights[i, j] = _grow(a, b, weights[i, j], g, cap)
            state[i] = jnp.moveaxis(a, -1, x)
            state[j] = jnp.moveaxis(b, -1, y)

    def message(i, j, depth):
        leg = adj[i].index(j)
        s = weights[i, j] if (i, j) in weights else weights[j, i]
        if not depth:
            return jnp.eye(s.size, dtype=state[site].dtype)
        others = tuple(message(k, i, depth - 1) for k in adj[i] if k != j)
        return _message(jnp.moveaxis(state[i], leg, -2), s, others)

    root = state[site] @ singles[-1].T
    incoming = tuple(message(k, site, bp_iterations) for k in adj[site])
    dressed = _incoming(root, incoming)
    prob = (root.conj() * dressed).real.reshape(-1, 2).sum(0)
    return (prob[0] - prob[1]) / prob.sum()


@partial(jax.jit, static_argnames=("chi", "batch_size"))
def square_peps(
    spinors: jax.Array,
    gates: jax.Array,
    chi: int,
    batch_size: int | None = None,
) -> jax.Array:
    """
    Apply simple updates to a product state on an open rectangular spin lattice.

    Each (out, out, in, in) gate in the schedule acts first on even and odd
    horizontal bonds and then on even and odd vertical bonds. Return padded
    (row, column, spin, left, right, down, up) sites with the bond spectrum
    shared equally between endpoints, ready for BoundaryMPS. See the simple
    update initialization in arXiv:1908.09359.
    """
    rows, cols, _ = spinors.shape
    dtype = jnp.result_type(spinors, gates)
    shape = (rows * cols, 2) + (chi,) * 4
    sites = jnp.zeros(shape, dtype).at[:, :, 0, 0, 0, 0].set(spinors.reshape(-1, 2))
    spectra = jnp.zeros((rows * cols, 4, chi), sites.real.dtype).at[:, :, 0].set(1)
    grid = jnp.arange(rows * cols).reshape(rows, cols)

    def layer(sites, spectra, gate, axis, left, right):
        def update(pair):
            i, j = pair
            a = jnp.moveaxis(sites[i], (0, axis + 2), (-2, -1))
            b = jnp.moveaxis(sites[j], (0, axis + 1), (-2, -1))
            a, b, weight = _pair(a, b, spectra[i, axis + 1], gate)
            return (
                jnp.moveaxis(a, (-2, -1), (0, axis + 2)),
                jnp.moveaxis(b, (-2, -1), (0, axis + 1)),
                weight,
            )

        a, b, weight = jax.lax.map(update, (left, right), batch_size=batch_size)
        sites = sites.at[left].set(a).at[right].set(b)
        spectra = spectra.at[left, axis + 1].set(weight)
        spectra = spectra.at[right, axis].set(weight)
        return sites, spectra

    def sweep(carry, gate):
        sites, spectra = carry
        for axis, stride, indices in ((0, 1, grid), (2, cols, grid.T)):
            for parity in (0, 1):
                left = indices[:, parity:-1:2].ravel()
                if not left.size:
                    continue
                sites, spectra = layer(sites, spectra, gate, axis, left, left + stride)
        return (sites, spectra), None

    (sites, spectra), _ = jax.lax.scan(sweep, (sites, spectra), gates)
    # _pair stores one full spectrum in each endpoint. Remove half from each.
    inv = jnp.where(spectra > 1e-12, jax.lax.rsqrt(spectra), 0)
    for axis in range(4):
        factors = inv[:, axis, :, None, None, None, None]
        sites = sites * jnp.moveaxis(factors, 1, axis + 2)
    return sites.reshape(rows, cols, *shape[1:])
