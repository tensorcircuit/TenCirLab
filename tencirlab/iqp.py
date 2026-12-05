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


@partial(jax.jit, static_argnames=("n",))
def iqp_probabilities(n: int, masks: jax.Array, angles: jax.Array) -> jax.Array:
    """X-readout probabilities of exp(i sum_a angle[a] Z^mask[a]) acting on |+>.

    Mask bits index computational basis bits, with site zero most significant.
    Repeated masks add their phases. Two Walsh transforms avoid a table with
    one row per Pauli term and one column per basis state.
    """
    coefficients = jnp.zeros(1 << n, dtype=angles.dtype).at[masks].add(angles)
    amplitudes = walsh(jnp.exp(1j * walsh(coefficients))) / (1 << n)
    return jnp.real(amplitudes * jnp.conj(amplitudes))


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
