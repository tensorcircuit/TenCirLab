"""
Structural statistics of controlled-excitation strings under fermionic rotations.

The ternary decomposition of Schultheis and Kaldenbach (arXiv:2612.19244,
PDF Eq. 18 and Appendix H.2) groups changed terms into a sine and a cosine
branch. Their support sizes depend on which factors intersect the gate.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class ExcitationFactors(NamedTuple):
    """
    Disjoint excitation and control factors indexed by signed orbital labels.

    A zero label leaves its orbital unused. The absolute value identifies a
    factor, and the sign specifies the side of its lower/upper orbital split.
    Sizes, the control mask and the antisymmetry mask are indexed by
    absolute label, with a sentinel at zero. Single-mode controls are
    antisymmetric.
    """

    labels: jax.Array
    sizes: jax.Array
    controls: jax.Array
    minus: jax.Array


@jax.jit
def excitation_branch_deltas(
    factors: ExcitationFactors,
    gate_modes: jax.Array,
    gate_sides: jax.Array,
    gate_minus: bool | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """
    Return a nonzero-branch flag and the sine/cosine structural changes.

    Columns are excitation weight, control weight, excitation length, and
    control length in the ternary representation, with scalar controls
    omitted. For a generic angle,
    both harmonic branches vanish if the string commutes with the gate.
    In this case the flag is false and the changes are zero. The gate has
    equally many modes on its two sides, specified by signs in gate_sides,
    and uses the antisymmetric generator when gate_minus is true.
    """
    labels = factors.labels[gate_modes]
    ids = jnp.abs(labels)
    occupied = ids != 0
    same_factor = ids[:, None] == ids
    aligned = (labels > 0) == (gate_sides > 0)
    # Each touched factor can be oriented on its own, but its matches
    # must all require the same orientation.
    consistent = jnp.all(
        ~same_factor | ~occupied[:, None] | (aligned[:, None] == aligned)
    )
    first = occupied & ~jnp.any(jnp.tril(same_factor, k=-1), axis=1)
    control = factors.controls[ids]
    sizes = factors.sizes[ids]
    excitation_weight = jnp.sum(jnp.where(first & ~control, sizes, 0))
    control_weight = jnp.sum(jnp.where(first & control, sizes, 0))
    excitation_length = jnp.sum(first & ~control)
    control_length = jnp.sum(first & control)
    excitation_overlap = jnp.sum(occupied & ~control)
    control_overlap = jnp.sum(occupied & control)

    gate_weight = gate_modes.size
    all_excitation = excitation_overlap == gate_weight
    only_controls = excitation_overlap == 0
    extra_controls = control_weight - control_overlap
    minus = first & factors.minus[ids]
    minus_count = jnp.sum(minus)
    control_minus = jnp.sum(minus & control) % 2 != 0
    odd_count = jnp.sum(first & ~control & (sizes % 2 != 0))
    # Reversing the excitation factors under adjoint exchanges every odd pair.
    excitation_parity = (minus_count + odd_count * (odd_count - 1) // 2) % 2
    commuting_excitation = (
        all_excitation
        & (excitation_weight == gate_weight)
        & (excitation_parity == gate_minus)
    )
    commuting_controls = only_controls & (extra_controls == 0) & ~control_minus
    active = (
        consistent
        & (excitation_overlap + control_overlap > 0)
        & ~commuting_excitation
        & ~commuting_controls
    )

    sine_g = gate_weight + excitation_weight - 2 * excitation_overlap
    sine_c = jnp.where(all_excitation, gate_weight, excitation_overlap + extra_controls)
    cosine_c = gate_weight - excitation_overlap + extra_controls
    # A symmetric one-mode control is the identity. For control-only overlap,
    # both branches carry the same residual control with sign opposite to beta.
    sine_identity = (sine_c == 1) & (control_minus == only_controls)
    cosine_identity = jnp.where(
        only_controls, sine_identity, (cosine_c == 1) & ~control_minus
    )
    sine_c -= sine_identity
    cosine_c -= cosine_identity
    cosine_controls = jnp.int32(cosine_c > 0) + jnp.int32(only_controls & (sine_c > 0))
    sine = jnp.array([sine_g, sine_c, jnp.int32(sine_g > 0), jnp.int32(sine_c > 0)])
    cosine = jnp.array(
        [
            excitation_weight,
            cosine_c,
            jnp.int32(excitation_weight > 0)
            + jnp.int32(all_excitation & (excitation_weight > gate_weight)),
            cosine_controls,
        ]
    )
    return active, jnp.where(
        active,
        jnp.stack((sine, cosine))
        - jnp.array(
            [excitation_weight, control_weight, excitation_length, control_length]
        ),
        0,
    )


@jax.jit
def control_pairing(labels: jax.Array, occupation: jax.Array) -> jax.Array:
    """
    Check a control-only string on one or more orbital occupations.

    Each control pairs if one side is occupied and the other is empty.
    Leading dimensions of occupation are kept. Absent orbitals have label zero.
    """
    ids = jnp.abs(labels)
    modes = jnp.arange(labels.size, dtype=jnp.int32)
    first = jax.ops.segment_min(modes, ids, labels.size + 1)[ids]
    oriented = occupation.astype(bool) == (labels > 0)
    return jnp.all((oriented == oriented[..., first]) | (ids == 0), axis=-1)
