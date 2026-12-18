"""Parity architectures and computational amplitudes of diagonal IQP circuits."""

from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc


def z_architectures(
    n: int, blocks: Sequence[Sequence[tuple[int, int]]]
) -> list[np.ndarray]:
    """Propagate a layer of single-Z operators through every remaining CX block.

    Block and gate lists are chronological. Row j describes the final Z string
    for a rotation at site j, including the identity architecture after the last
    block. The TCNG stabilizer simulator stores its inverse Clifford tableau.
    """
    circuit = tc.StabilizerCircuit(n)
    architectures = [np.eye(n, dtype=bool)]
    for block in reversed(blocks):
        targets = [int(q) for gate in reversed(block) for q in gate]
        if targets:
            circuit.current_simulator().cx(*targets)
        architectures.append(circuit.current_inverse_tableau().to_numpy()[3])
    return architectures[::-1]


def walsh(values: jax.Array) -> jax.Array:
    """Unnormalized Walsh-Hadamard transform along a length-2**n vector."""
    for j in range(values.size.bit_length() - 1):
        block = values.reshape(-1, 2, 1 << j)
        low, high = block[:, 0], block[:, 1]
        values = jnp.stack((low + high, low - high), axis=1)
    return values.reshape(-1)


def _probabilities(n: int, masks: jax.Array, angles: jax.Array) -> jax.Array:
    coefficients = jnp.zeros(1 << n, dtype=angles.dtype).at[masks].add(angles)
    amplitudes = walsh(jnp.exp(1j * walsh(coefficients))) / (1 << n)
    return jnp.real(amplitudes * jnp.conj(amplitudes))


@partial(jax.jit, static_argnames=("n",))
def iqp_probabilities(n: int, masks: jax.Array, angles: jax.Array) -> jax.Array:
    """X-readout probabilities of exp(i sum_a angle[a] Z^mask[a]) acting on |+>.

    Mask bits index computational basis bits, with site zero most significant.
    Repeated masks add their phases. Two Walsh transforms avoid a table with
    one row per Pauli term and one column per basis state.
    """
    return _probabilities(n, masks, angles)


@partial(jax.jit, static_argnames=("n",))
def iqp_collision(n: int, masks: jax.Array, angles: jax.Array) -> jax.Array:
    """Normalization and collision probability (sum p, sum p^2) of an IQP readout.

    Fuses the reduction with the Walsh-Hadamard transform so the length-2**n
    probability vector does not cross the compiled boundary.
    """
    probabilities = _probabilities(n, masks, angles)
    return jnp.stack((jnp.sum(probabilities), jnp.vdot(probabilities, probabilities)))


def parity_masks(architecture: np.ndarray) -> np.ndarray:
    """Pack binary Z supports into site-zero-most-significant IQP readout masks."""
    return architecture @ (
        1 << np.arange(architecture.shape[1] - 1, -1, -1, dtype=np.int64)
    )


def routed_phase_terms(
    n: int, operations: Sequence[tuple[str, int, int, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Pull Z rotations and controlled phases through a chronological SWAP network.

    Operations are (gate, site_a, site_b, angle). A "z" applies exp(i angle Z),
    "cp" applies diag(1, 1, 1, exp(i angle)), and "swap" exchanges the sites.
    The resulting polynomial omits the common global phase.
    """
    mapping = 1 << np.arange(n - 1, -1, -1, dtype=np.int64)
    keys, coeffs = [], []
    for gate, a, b, theta in reversed(operations):
        if gate == "swap":
            mapping[a], mapping[b] = mapping[b], mapping[a]
        elif gate == "cp":
            keys.extend((mapping[a], mapping[b], mapping[a] ^ mapping[b]))
            coeffs.extend((-theta / 4, -theta / 4, theta / 4))
        elif gate == "z":
            keys.append(mapping[a])
            coeffs.append(theta)
        else:
            raise ValueError(f"Unknown phase-network operation {gate!r}")
    return np.asarray(keys, dtype=mapping.dtype), np.asarray(coeffs)


def gf2_rank(matrix: np.ndarray, *, packed: bool = False) -> int:
    """
    Rank of a binary matrix over GF(2) by bit-packed Gaussian elimination.

    With packed=True, each row already contains unsigned words holding
    the bits of that row. Padding bits are zero.
    """
    rows = matrix if packed else np.packbits(matrix, axis=1, bitorder="little")
    pivots: dict[int, int] = {}
    for row in rows:
        value = int.from_bytes(row.tobytes(), "little")
        while value:
            leading = value.bit_length() - 1
            if leading not in pivots:
                pivots[leading] = value
                break
            value ^= pivots[leading]
    return len(pivots)


def effective_cx(
    order: Sequence[int],
    layers: Sequence[Sequence[tuple[int, int]]],
    n_anc: int = 0,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Propagate bit parities through CX layers and synthesize a triangular CX map.

    Wires ``0..n-1`` start as system computational bits and ``n..n+n_anc-1``
    as zero ancillas. Returns ``(gates, ancilla_masks)`` where ``gates`` is a
    CX list ordered to cancel parities along ``reversed(order)``.
    """
    n = len(order)
    wires = [1 << i for i in range(n)] + [0] * n_anc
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
