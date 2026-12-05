"""Split-and-mend Hamiltonian paths and nearest-neighbour CX staircases."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def geometry(side):
    grid = np.arange(side * side).reshape(side, side)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    sources = np.stack((np.r_[a, b], np.r_[d, c], np.r_[b, a], np.r_[c, d]))
    if side % 2:
        # Seed the endpoint class illustrated in Fig. 2(a). Reroutes preserve it.
        columns = grid[1:, 1:][:, ::-1].T.copy()
        columns[1::2] = columns[1::2, ::-1]
        snake = np.concatenate((grid[0], columns.ravel(), grid[1:, 0]))
    else:
        snake = grid.copy()
        snake[1::2] = snake[1::2, ::-1]
    neighbors = [
        [
            u * side + v
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if 0 <= u < side and 0 <= v < side
        ]
        for i, j in np.ndindex(side, side)
    ]
    return sources, snake.ravel(), neighbors


def hamiltonian_path(side, rng, reroutes):
    """Algorithm 2. Swap two opposite directed edges to split, then rejoin."""
    (p, q, b, c), snake, _ = geometry(side)
    even = side % 2 == 0
    # The last snake site is the lower-left auxiliary on an even square.
    order = snake[:-1].copy() if even else snake.copy()
    nxt = np.full(side * side, -1)
    nxt[order[:-1]] = order[1:]
    positions = np.full(side * side, -1)
    positions[order] = np.arange(len(order))

    def flippable():
        return ((nxt[p] == b) & (nxt[q] == c)) | ((nxt[p] == c) & (nxt[q] == b))

    for _ in range(reroutes):
        candidates = np.flatnonzero(flippable())
        if candidates.size == 0:
            break
        first = candidates[rng.integers(len(candidates))]
        u, v = p[first], q[first]
        lo, hi = sorted((positions[u], positions[v]))
        inside = (positions > lo) & (positions <= hi)
        nxt[u], nxt[v] = nxt[v], nxt[u]
        joins = np.flatnonzero(flippable() & (inside[p] != inside[q]))
        second = joins[rng.integers(len(joins))]
        a, d = p[second], q[second]
        nxt[a], nxt[d] = nxt[d], nxt[a]
        if first != second:
            site = order[0]
            for k in range(order.size):
                order[k] = site
                positions[site] = k
                site = nxt[site]
    coords = np.array(np.unravel_index(order, (side, side)))
    # An even board admits reflection through the missing corner and path reversal.
    if rng.integers(2):
        coords = side - 1 - coords[::-1] if even else coords[::-1]
    if rng.integers(2):
        coords = coords[:, ::-1] if even else side - 1 - coords
    # Sample all eight square symmetries for an intact board.
    if not even and rng.integers(2):
        coords[1] = side - 1 - coords[1]
    return np.ravel_multi_index(coords, (side, side))


def physical_round(path, side, rng):
    """Four disjoint local CX layers of Algorithm 1 with r1=r2=1.

    Even path sites are systems, odd sites are fresh auxiliaries. For the
    extra matchings, choose uniformly from eligible unused grid neighbours in
    path order. The extra copy may reuse its forced path edge (j >= i).
    """
    systems, auxiliaries = path[::2], path[1::2]
    n = len(systems)
    _, _, neighbors = geometry(side)
    system_sites = {site: i for i, site in enumerate(sorted(systems))}
    order = [system_sites[site] for site in systems]
    anc_pos = {site: j for j, site in enumerate(auxiliaries)}
    sys_pos = {site: k for k, site in enumerate(systems)}
    copy = [(order[i], n + i) for i in range(n - 1)]
    write = [(n + i, order[i + 1]) for i in range(n - 1)]
    extra_copy, extra_write = [], []
    used_anc, used_sys = set(), set()
    for i, site in enumerate(systems):
        choices = [
            anc_pos[t]
            for t in neighbors[site]
            if t in anc_pos and anc_pos[t] >= i and anc_pos[t] not in used_anc
        ]
        if choices:
            j = choices[rng.integers(len(choices))]
            extra_copy.append((order[i], n + j))
            used_anc.add(j)
    for j in sorted(used_anc):
        choices = [
            sys_pos[t]
            for t in neighbors[auxiliaries[j]]
            if t in sys_pos and sys_pos[t] > j + 1 and sys_pos[t] not in used_sys
        ]
        if choices:
            k = choices[rng.integers(len(choices))]
            extra_write.append((n + j, order[k]))
            used_sys.add(k)
    return order, (copy, write, extra_copy, extra_write)


def effective_cx(order, layers):
    """Propagate bit parities, then synthesize the triangular system map."""
    n = len(order)
    wires = [1 << i for i in range(n)] + [0] * (n - 1)
    for layer in layers:
        for control, target in layer:
            wires[target] ^= wires[control]
    gates = []
    for target in reversed(order):
        controls = wires[target] ^ (1 << target)
        while controls:
            bit = controls & -controls
            gates.append((bit.bit_length() - 1, target))
            controls ^= bit
    return gates, wires[n:]


def staircase(side, paths, rng, reroutes):
    gates = []
    for _ in range(paths):
        path = hamiltonian_path(side, rng, reroutes)
        for direction in (path, path[::-1]):
            order, layers = physical_round(direction, side, rng)
            gates.extend(effective_cx(order, layers)[0])
    return gates


@lru_cache(maxsize=None)
def local_edges(n):
    """Compact row-major n-site subgraph of a square nearest-neighbour grid."""
    width = int(np.ceil(np.sqrt(n)))
    return [
        (i, j)
        for i in range(n)
        for j in (i + 1, i + width)
        if j < n and (j == i + width or i // width == j // width)
    ]


def matching(n, rng):
    edges = local_edges(n)
    used = set()
    pairs = []
    for k in rng.permutation(len(edges)):
        a, b = edges[k]
        if a not in used and b not in used:
            used.update((a, b))
            pairs.append((a, b) if rng.integers(2) else (b, a))
    return pairs
