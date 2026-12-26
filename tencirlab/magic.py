"""Stabilizer Rényi entropy and robustness of magic."""

from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import combinations
from math import comb, sqrt
from time import perf_counter

import highspy
import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from stim import PauliString, Tableau  # pylint: disable=no-name-in-module

from tencirlab.iqp import walsh


@lru_cache(maxsize=None)
def _symmetric_pauli_tables(n):
    # Row s contains coefficients of (1 - x)**s (1 + x)**(m - s).
    signed = np.zeros((n + 1, n + 1, n + 1))
    multiplicities = np.zeros_like(signed)
    for m in range(n + 1):
        for s in range(m + 1):
            for w in range(m + 1):
                signed[m, s, w] = sum(
                    (-1) ** j * comb(s, j) * comb(m - s, w - j)
                    for j in range(max(0, w - m + s), min(w, s) + 1)
                )
        # Indices count X+Y, Y, and Z. The leftover sites carry I.
        for y in range(m + 1):
            for z in range(n - m + 1):
                multiplicities[m, y, z] = (
                    comb(n, m) * comb(m, y) * comb(n - m, z) / 2**n
                )
    scales = np.array([sqrt(comb(n, w)) for w in range(n + 1)])
    return signed, multiplicities, scales


@partial(jax.jit, static_argnames=("alpha",))
def symmetric_stabilizer_renyi_entropy(
    dicke_coefficients: jax.Array, alpha: int = 2
) -> jax.Array:
    """
    Return stabilizer Rényi entropy in bits for a symmetric pure qubit state.

    The input is the length n+1 vector of normalized Dicke-basis coefficients
    in ascending Hamming weight. The Rényi order is an integer at least two.
    As in arXiv:2612.38655, one expectation per Pauli count class suffices.
    For a class with m flipped sites, contract over weights on the flipped
    and unflipped subsets separately, in O(n**4) time and O(n**3) space.
    """
    n = dicke_coefficients.size - 1
    signed, multiplicities, scales = _symmetric_pauli_tables(n)
    real_dtype = dicke_coefficients.real.dtype
    signed = jnp.asarray(signed, dtype=real_dtype)
    multiplicities = jnp.asarray(multiplicities, dtype=real_dtype)
    amplitudes = dicke_coefficients / jnp.asarray(scales, dtype=real_dtype)

    flipped = jnp.arange(n + 1)[:, None, None]
    before = jnp.arange(n + 1)[None, :, None]
    unflipped = jnp.arange(n + 1)[None, None, :]
    left = jnp.take(amplitudes, before + unflipped, mode="clip")
    right = jnp.take(amplitudes, flipped - before + unflipped, mode="clip")
    # Zero padding in the signed tables selects weights in the physical range.
    # The factor i**Y drops out when taking the absolute value.
    paulis = signed @ (left * right.conj()) @ signed[::-1].swapaxes(-1, -2)
    moment = jnp.sum(multiplicities * jnp.abs(paulis) ** (2 * alpha))
    return jnp.log2(moment) / (1 - alpha)


def _subset_masks(member, generators):
    return np.bitwise_xor.reduce(
        member * np.asarray(generators, dtype=member.dtype), axis=1
    )


def _binary_subspaces(k, rank):
    """Reduced row-echelon bases for the X projections of Lagrangian spaces."""
    for pivots in combinations(range(k), rank):
        free = [j for j in range(k) if j not in pivots]
        entries = [(i, j) for i, p in enumerate(pivots) for j in free if p < j]
        for code in range(1 << len(entries)):
            rows = [1 << p for p in pivots]
            for bit, (i, j) in enumerate(entries):
                rows[i] |= ((code >> bit) & 1) << j
            orthogonal = [
                (1 << j) | sum(((x >> j) & 1) << p for x, p in zip(rows, pivots))
                for j in free
            ]
            yield pivots, rows, orthogonal


def _group_catalog(k):
    """Index groups by an X subspace and a symmetric binary graph on its pivots."""
    d = 1 << k
    # Graph bits and group IDs outgrow 32 bits beyond seven qubits.
    dtype = np.int64 if k >= 8 else np.int32
    subsets = np.arange(d, dtype=dtype)
    member = (subsets[:, None] >> np.arange(k, dtype=dtype)) & 1
    offsets, x_masks, z_masks, pivot_masks = [0], [], [], []
    for rank in range(k + 1):
        for pivots, xs, orthogonal in _binary_subspaces(k, rank):
            x_masks.append(_subset_masks(member[:, :rank], xs))
            z_masks.append(_subset_masks(member[:, rank:], orthogonal))
            pivot_masks.append(
                member[:, :rank] @ np.array([1 << p for p in pivots], dtype=np.int32)
            )
            offsets.append(offsets[-1] + (1 << (rank * (rank + 1) // 2)))

    # For a graph G and generator subset s the extra pivot Z mask is Gs.
    # Byte lookups keep the graph dictionary implicit even for six qubits.
    diagonal = np.zeros(d, dtype=dtype)
    pairs = np.zeros_like(diagonal)
    entries = [(a, b) for b in range(k) for a in range(b + 1)]
    actions = np.zeros(((len(entries) + 7) // 8, 256, d), dtype=dtype)
    byte = np.arange(256, dtype=dtype)[:, None]
    for bit, (a, b) in enumerate(entries):
        selected = (byte >> (bit % 8)) & 1
        active = selected * (member[:, a] << b)
        if a == b:
            diagonal |= member[:, a] << bit
        else:
            active ^= selected * (member[:, b] << a)
            pairs |= (member[:, a] * member[:, b]) << bit
        actions[bit // 8] ^= active
    tables = (offsets, x_masks, z_masks, pivot_masks, actions, diagonal, pairs)
    return offsets[-1], tuple(jnp.asarray(np.asarray(a, dtype=dtype)) for a in tables)


@jax.jit
def _group_rows(catalog, group):
    offsets, x_masks, z_masks, pivots, actions, diagonal, pairs = catalog
    chart = jnp.searchsorted(offsets, group, side="right") - 1
    graph = group - offsets[chart]
    compressed = actions[0, graph & 255]
    for i in range(1, actions.shape[0]):
        compressed ^= actions[i, (graph >> (8 * i)) & 255]
    x = x_masks[chart]
    z = z_masks[chart] ^ pivots[chart[:, None], compressed]
    code = graph[:, None]
    phase = jax.lax.population_count(code & diagonal) + 2 * jax.lax.population_count(
        code & pairs
    )
    signs = 1 - ((phase - jax.lax.population_count(x & z)) & 2)
    return x * x.shape[1] + z, signs.astype(jnp.int8)


@jax.jit
def _tile_overlaps(dual, catalog, table, tile, start, groups):
    index = start + tile
    d = catalog[-1].size
    # Group counts are odd; a power-of-two stride visits each group exactly once.
    group = (index * d) % groups
    if table is None:
        support, signs = _group_rows(catalog, group)
    else:
        support, signs = (field[group] for field in table)
    overlaps = jnp.abs(jax.vmap(walsh)(dual[support] * signs))
    scores = jnp.where(index[:, None] < groups, overlaps, -jnp.inf).ravel()
    return jnp.max(scores), scores


@partial(jax.jit, static_argnames=("count",))
def _top_states(scores, count):
    return jax.lax.top_k(scores, count)


def _commuting_pauli(paulis, d):
    """Find a conserved Pauli from the symplectic complement of the support."""
    candidates = np.arange(1, d * d, dtype=np.int32)
    for idx in np.flatnonzero(paulis)[1:]:
        swap = (idx % d) * d + idx // d
        candidates = candidates[(np.bitwise_count(candidates & swap) & 1) == 0]
        if not candidates.size:
            return None
    return int(candidates[0])


@lru_cache(maxsize=32)
def _flag_observables(d, flag):
    """Map tail Paulis with I or Z on the flag back into the original frame."""
    bits = 1 << np.arange(d.bit_length() - 2, -1, -1, dtype=np.int32)

    def pauli(x, z):
        return PauliString.from_numpy(xs=(bits & x) != 0, zs=(bits & z) != 0)

    frame = Tableau.from_stabilizers(
        [pauli(*divmod(flag, d))], allow_underconstrained=True
    )
    half = d // 2
    indices = []
    signs = []
    for flag_z in (0, half):
        for x in range(half):
            for z in range(half):
                mapped = frame(pauli(x, z | flag_z))
                mx, mz = mapped.to_numpy()
                indices.append((mx @ bits) * d + mz @ bits)
                signs.append(mapped.sign.real)
    return np.array(indices).reshape(2, -1), np.array(signs).reshape(2, -1)


@dataclass(frozen=True)
class RobustnessCertificate:
    """Feasible Pauli witness, its objective and a primal upper bound."""

    witness: np.ndarray
    lower: float
    upper: float


@dataclass
class _SolveStats:
    deadline: float = np.inf
    master: float = 0.0
    pricing: float = 0.0
    pricing_calls: int = 0
    largest_block: int = 0

    def include(self, other):
        self.master += other.master
        self.pricing += other.pricing
        self.pricing_calls += other.pricing_calls
        self.largest_block = max(self.largest_block, other.largest_block)

    def check_time(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError("robustness sweep budget exhausted")


class RobustnessSolver:
    """
    Exact signed stabilizer-decomposition norm in Hermitian (X mask, Z mask) order.

    The largest Walsh overlap bounds the dual witness against every stabilizer
    character. A restricted LP gives the other side of the certificate. Small
    systems use the Bloch octahedron or a full LP. Larger systems add violated
    constraints to a live simplex basis, or condition on a conserved Pauli.
    Use double precision. block_states limits the stabilizers in each pricing
    tile (at least one commuting group). Call reset between independent sweeps.
    See Hamaguchi et al., Quantum 8, 1461 (2024).
    """

    def __init__(self, qubits: int, block_states: int = 1 << 17):
        self.dimension = d = 1 << qubits
        self.block_states = block_states
        self.groups, self.catalog = _group_catalog(qubits)
        self.block_groups = min(self.groups, max(1, block_states // d))
        index_type = (
            jnp.int64 if self.groups * d > np.iinfo(np.int32).max else jnp.int32
        )
        self.tile = jnp.arange(self.block_groups, dtype=index_type)
        self.batch = min(self.block_groups, max(128, 4 * d))
        self.table = None
        self.host_rows = None
        if qubits <= 4:
            self.table = _group_rows(self.catalog, jnp.arange(self.groups))
            self.host_rows = tuple(np.asarray(field) for field in self.table)
        s = np.arange(d, dtype=np.uint32)
        self.characters = 1 - 2 * (np.bitwise_count(s[:, None] & s) & 1).astype(np.int8)
        self.small_polytope = None
        if 2 < d <= 8:
            matrix = self._constraints(np.arange(self.groups * d))
            self.small_polytope = sparse.vstack((matrix, -matrix), format="csr")
        self.reset()

    def reset(self) -> None:
        """Start a new noise sweep, retaining only state-independent group tables."""
        self.stats = _SolveStats()
        self.cursor = 0
        self.witness = np.zeros(self.dimension**2)
        self.witness[0] = 1.0
        self.master = None
        self.flag = None
        self.sectors = ()

    def _constraints(self, ids):
        group, character = np.divmod(ids, self.dimension)
        if self.host_rows is None:
            padded = np.pad(group, (0, self.batch - len(group)))
            support, phase = (
                np.asarray(a)[: len(group)] for a in _group_rows(self.catalog, padded)
            )
        else:
            support, phase = (field[group] for field in self.host_rows)
        values = np.asarray(phase) * self.characters[character]
        return sparse.csr_matrix(
            (
                values.ravel().astype(float),
                np.asarray(support).ravel(),
                np.arange(len(ids) + 1) * self.dimension,
            ),
            shape=(len(ids), self.dimension**2),
        )

    def _price(self, dual, tolerance=1e-8):
        """Scan from the previous tile, stopping once a violated constraint is found."""
        dual = jnp.asarray(dual)
        largest = 0.0
        ntiles = (self.groups + self.block_groups - 1) // self.block_groups
        for _ in range(ntiles):
            self.stats.check_time()
            start = self.cursor * self.block_groups
            self.cursor = (self.cursor + 1) % ntiles
            peak, overlaps = _tile_overlaps(
                dual, self.catalog, self.table, self.tile, start, self.groups
            )
            peak = float(peak)
            largest = max(largest, peak)
            if peak > 1 + tolerance:
                scores, ids = _top_states(overlaps, self.batch)
                ids = np.asarray(ids)[np.asarray(scores) > 1 + tolerance]
                row, character = np.divmod(ids.astype(np.int64), self.dimension)
                group = ((start + row) * self.dimension) % self.groups
                return group * self.dimension + character, largest
        return np.empty(0, dtype=np.int32), largest

    def _add(self, ids):
        matrix = self._constraints(ids)
        matrix = sparse.hstack((matrix, -matrix), format="csr")
        ones = np.ones(len(ids))
        self.master.addRows(
            len(ids),
            -ones,
            ones,
            matrix.nnz,
            matrix.indptr,
            matrix.indices,
            matrix.data,
        )

    def __call__(self, paulis: np.ndarray) -> float:
        """Return the robustness with an absolute primal–dual gap of at most 2e-6."""
        return self.certificate(paulis).lower

    def certificate(
        self, paulis: np.ndarray, *, deadline: float = np.inf
    ) -> RobustnessCertificate:
        """
        Certify normalized logical moments, retaining the basis for the next call.

        The optional perf_counter deadline limits the HiGHS master and is checked
        between pricing tiles. TimeoutError discards incomplete results. stats reports
        master and pricing seconds for this call, including all flagged blocks.
        """
        self.stats = stats = _SolveStats(deadline)
        stats.check_time()
        d = self.dimension
        unit = np.zeros_like(paulis)
        unit[0] = 1
        if not np.any(paulis[d:]) or np.linalg.norm(paulis[1:], ord=1) <= 1.0:
            return RobustnessCertificate(unit, 1.0, 1.0)
        if d == 2:
            witness = np.sign(paulis)
            witness[0] = 0
            norm = float(paulis @ witness)
            return RobustnessCertificate(witness, norm, norm)
        if self.small_polytope is not None:
            stats.largest_block = max(stats.largest_block, d.bit_length() - 1)
            start = perf_counter()
            result = linprog(
                -paulis,
                A_ub=self.small_polytope,
                b_ub=np.ones(self.small_polytope.shape[0]),
                bounds=(-1, 1),
                method="highs",
            )
            stats.master += perf_counter() - start
            if not result.success:
                raise RuntimeError(result.message)
            witness = result.x / max(1.0, np.max(self.small_polytope @ result.x))
            if paulis @ witness < 1.0:
                witness = unit
            upper = max(1.0, -result.fun)
            return RobustnessCertificate(witness, paulis @ witness, upper)
        flag = _commuting_pauli(paulis, d)
        if flag is not None:
            return self._flagged_norm(paulis, flag)
        stats.largest_block = max(stats.largest_block, d.bit_length() - 1)
        pair = self._pair_certificate(paulis)
        if pair is not None:
            return pair
        return self._restricted_norm(paulis)

    def _pair_certificate(self, paulis):
        """Try a signed decomposition on basis states and two-term stabilizers."""
        d = self.dimension
        indices = np.arange(d)
        phase = 1j ** np.bitwise_count(indices[:, None] & indices)
        # entries[x, i] = rho[i xor x, i]. For each unordered pair use
        # (|i> + phase |j>)/sqrt(2) with phase in {1,-1,i,-i} to pay for
        # the real and imaginary parts separately. Pay the leftover diagonal
        # in signed computational-basis states.
        entries = (paulis.reshape(d, d) * phase) @ self.characters / d
        diagonal = entries[0].real
        cost = np.abs(entries[1:].real) + np.abs(entries[1:].imag)
        upper = cost.sum() + np.abs(diagonal - cost.sum(axis=0)).sum()
        # W = I - 2|i><i| + (u |j><i| + h.c.), where j = i xor x.
        # A stabilizer is uniform on its support. When both indices occur,
        # <W> lies in [1-4/support_size, 1], hence in [-1,1].
        size = np.maximum(np.abs(entries.real), np.abs(entries.imag))
        x, i = divmod(np.argmax(size - diagonal), d)
        witness = np.zeros_like(paulis)
        witness[0] = 1.0
        if x and size[x, i] > diagonal[i]:
            z = entries[x, i]
            u = np.sign(z.real) if abs(z.real) >= abs(z.imag) else 1j * np.sign(z.imag)
            scale = (2.0 / d) * self.characters[i]
            witness[:d] -= scale
            witness[x * d : (x + 1) * d] = scale * (phase[x].conj() * u).real
        lower = paulis @ witness
        if upper - lower <= 2e-6:
            return RobustnessCertificate(witness, lower, max(lower, upper))
        return None

    def _flagged_norm(self, paulis, flag):
        # Measuring a conserved Pauli is free. Lift the two witnesses with
        # (I +/- flag) / 2, including the signs of the Clifford frame.
        if flag != self.flag:
            self.flag = flag
            qubits = self.dimension.bit_length() - 2
            self.sectors = tuple(
                RobustnessSolver(qubits, self.block_states) for _ in range(2)
            )
        indices, signs = _flag_observables(self.dimension, flag)
        plain, signed = paulis[indices] * signs
        witness = np.zeros_like(paulis)
        upper = 0.0
        for sector, sign in zip(self.sectors, (1, -1)):
            block = (plain + sign * signed) / 2
            if block[0] > 0:
                try:
                    cert = sector.certificate(
                        block / block[0], deadline=self.stats.deadline
                    )
                finally:
                    self.stats.include(sector.stats)
                witness[indices[0]] += signs[0] * cert.witness / 2
                witness[indices[1]] += sign * signs[1] * cert.witness / 2
                upper += block[0] * cert.upper
        return RobustnessCertificate(witness, paulis @ witness, upper)

    def _restricted_norm(self, paulis):
        # A tiny L1 penalty selects sparse witnesses on degenerate optimal faces.
        # Splitting y into two bounded positive parts keeps the master linear.
        # Since |y_i| <= 1, removing the penalty can increase the optimum by
        # at most 1e-6, included explicitly in the upper bound.
        penalty = 1e-6 / paulis.size
        if self.master is None:
            self.master = highspy.Highs()
            self.master.setOptionValue("output_flag", False)
            self.master.setOptionValue("solver", "simplex")
            self.master.setOptionValue("primal_feasibility_tolerance", 1e-9)
            self.master.setOptionValue("dual_feasibility_tolerance", 1e-10)
            self.master.addVars(
                2 * paulis.size, np.zeros(2 * paulis.size), np.ones(2 * paulis.size)
            )
        costs = np.concatenate((-paulis, paulis)) + penalty
        self.master.changeColsCost(costs.size, np.arange(costs.size), costs)
        lower = paulis @ self.witness
        if lower < 1.0:
            self.witness = np.zeros_like(paulis)
            self.witness[0] = 1.0
            lower = 1.0
        while True:
            self.stats.check_time()
            start = perf_counter()
            # HiGHS counts run time cumulatively on this warm-started model.
            remaining = self.stats.deadline - start
            self.master.setOptionValue(
                "time_limit", self.master.getRunTime() + remaining
            )
            self.master.run()
            self.stats.master += perf_counter() - start
            if self.master.getModelStatus() == highspy.HighsModelStatus.kTimeLimit:
                raise TimeoutError("robustness sweep budget exhausted")
            if self.master.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(
                    self.master.modelStatusToString(self.master.getModelStatus())
                )
            upper = -self.master.getObjectiveValue() + 1e-6
            if upper - lower <= 2e-6:
                return RobustnessCertificate(self.witness, lower, max(lower, upper))
            solution = self.master.getSolution()
            positive, negative = np.asarray(solution.col_value).reshape(2, -1)
            dual = positive - negative
            tolerance = min(1e-8, 5e-7 / max(1.0, paulis @ dual))
            start = perf_counter()
            self.stats.pricing_calls += 1
            try:
                ids, largest = self._price(dual, tolerance)
            finally:
                self.stats.pricing += perf_counter() - start
            if not ids.size:
                candidate = dual / max(1.0, largest)
                if paulis @ candidate > lower:
                    self.witness = candidate
                    lower = paulis @ candidate
                return RobustnessCertificate(self.witness, lower, max(lower, upper))
            if self.master.getNumRow() > 4 * paulis.size:
                # Basic slack rows well inside both bounds have zero LP multiplier.
                drop = np.flatnonzero(np.abs(solution.row_value) < 0.9)
                if drop.size:
                    self.master.deleteRows(drop.size, drop.astype(np.int32))
            self._add(ids)


def certified_ensemble(
    values: np.ndarray, eligible: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mean, standard error and certified count over independent rows.

    Missing eligible values suppress the corresponding mean and error. A zero
    postselection probability makes a row ineligible for that column.
    """
    valid = eligible & np.isfinite(values)
    count = valid.sum(axis=0)
    complete = (count > 0) & (count == eligible.sum(axis=0))
    mean = np.where(valid, values, 0).sum(axis=0) / np.maximum(count, 1)
    variance = np.where(valid, (values - mean) ** 2, 0).sum(axis=0)
    sem = np.sqrt(variance / np.maximum(count * (count - 1), 1))
    return (
        np.where(complete, mean, np.nan),
        np.where(complete & (count > 1), sem, np.nan),
        count,
    )
