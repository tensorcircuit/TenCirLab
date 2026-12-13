"""Commutator layers and exact real rotations in a fixed U(1) sector."""

from collections import defaultdict
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp


def commutator_layers(
    hamiltonian: tcp.PauliOperator,
    parent: tcp.PauliOperator,
    max_depth: int,
    levels: int,
) -> list[tcp.PauliOperator]:
    """
    Construct the real, charge-preserving schedule of arXiv:2612.07403, Sec. V.

    Assume that H and its diagonal parent conserve total Z and have no shared
    spatial symmetries. Group odd-Y Pauli words by support and Z positions.
    Order new groups by commutator level, support size, and largest absolute
    coefficient. Each layer has unit maximum absolute Pauli coefficient.
    """
    layers = []
    seen = set()
    odd = 1j * hamiltonian.commutator(parent)
    for level in range(levels):
        terms = odd.terms
        cutoff = 1e-10 * max(abs(term.coefficient) for term in terms)
        groups = defaultdict(list)
        for term in terms:
            if abs(term.coefficient) > cutoff:
                codes = term.word.to_codes()
                groups[tuple(1 if code == 2 else code for code in codes)].append(term)

        def priority(group):
            return group[0].word.weight, -max(abs(t.coefficient) for t in group)

        for group in sorted(groups.values(), key=priority):
            words = frozenset(t.word for t in group)
            if words in seen:
                continue
            seen.add(words)
            magnitude = max(abs(t.coefficient) for t in group)
            layers.append(
                tcp.PauliOperator.from_terms(
                    hamiltonian.nqubits,
                    [(t.word, t.coefficient.real / magnitude) for t in group],
                )
            )
            if len(layers) == max_depth:
                return layers
        if level + 1 < levels:
            odd = -hamiltonian.commutator(hamiltonian.commutator(odd))
    return layers


def compile_rotations(
    layers: Sequence[tcp.PauliOperator], sector: tcp.U1Sector, depth: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compile real commutator layers into pair rotations in a U(1) sector.

    Indices follow the sector's ascending basis, with site zero as the most
    significant bit. Each generator has one common bit-flip mask, so −iG is a
    set of antisymmetric two-state blocks. Couplings between sector states are
    evaluated from the mask, which drops the charge leakage that round-off
    leaves in nested commutators. States with vanishing coupling and layers
    beyond the schedule act as identities.
    """
    basis = sector.basis_words_packed()[:, 0]
    bits = np.uint64(1) << np.arange(sector.nqubits - 1, -1, -1, dtype=np.uint64)
    partners = np.broadcast_to(
        np.arange(len(basis), dtype=np.int32), (depth, len(basis))
    )
    partners = partners.copy()
    rates = np.zeros((depth, len(basis)))
    for index, generator in enumerate(layers):
        codes = np.array([term.word.to_codes() for term in generator.terms])
        values = np.array([term.coefficient.real for term in generator.terms])
        targets = basis ^ bits[np.isin(codes[0], (1, 2))].sum()
        rows = np.flatnonzero(np.bitwise_count(targets) == sector.particle_number)
        partners[index, rows] = np.searchsorted(basis, targets[rows])
        # Im <b|P|t> = (-1)^((nY - 1) / 2) (-1)^(t on the Y and Z sites of P).
        phases = values * (-1.0) ** (((codes == 2).sum(1) - 1) // 2)
        parity = np.bitwise_count(targets[rows, None] & ((codes >= 2) @ bits)) % 2
        rates[index, rows] = (1 - 2.0 * parity) @ phases
    return partners, rates


def rotate_sector(
    state: jax.Array, angles: jax.Array, partners: jax.Array, rates: jax.Array
) -> jax.Array:
    """
    Apply the compiled e^(−iθG) layers in order, with one real angle per layer.

    Partners and signed rates have shape (layers, sector dimension).
    """

    def rotate(vector, layer):
        angle, partner, rate = layer
        phase = angle * rate
        return jnp.cos(phase) * vector + jnp.sin(phase) * vector[partner], None

    return jax.lax.scan(rotate, state, (angles, partners, rates))[0]
