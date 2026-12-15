"""
Structural statistics of controlled-excitation strings under fermionic rotations.

The ternary decomposition of Schultheis and Kaldenbach (arXiv:2612.19244,
Eq. 20 and Appendix H) groups the changed terms into a sine and a cosine
branch. Their support sizes depend on the overlap of the gate with the factors.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class ExcitationFactors(NamedTuple):
    """
    Disjoint excitation and control factors indexed by signed orbital labels.

    A zero label leaves its orbital unused. The absolute value identifies a
    factor, and the sign specifies the side of its lower/upper orbital split.
    Sizes and the control mask are indexed by absolute label, with a
    sentinel at zero.
    """

    labels: jax.Array
    sizes: jax.Array
    controls: jax.Array


@jax.jit
def excitation_branch_deltas(
    factors: ExcitationFactors,
    gate_modes: jax.Array,
    gate_sides: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """
    Return a cross-pairing flag and formal sine/cosine structural changes.

    Columns are excitation weight, control weight, excitation length, and
    control length. Cross-pairing requires a nonempty overlap, with each
    touched factor orientable consistently against the gate. Changes are
    zero if the overlap does not cross-pair. The two formal terms are
    counted before any cancellation due to symmetry or rotation angle.
    The gate has equally many modes on its two sides, specified by signs
    in gate_sides.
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
    gw = jnp.sum(jnp.where(first & ~control, sizes, 0))
    cw = jnp.sum(jnp.where(first & control, sizes, 0))
    gl = jnp.sum(first & ~control)
    cl = jnp.sum(first & control)
    gx = jnp.sum(occupied & ~control)
    cx = jnp.sum(occupied & control)

    k = gate_modes.size
    all_excitation = gx == k
    only_controls = gx == 0
    extra_controls = cw - cx
    active = consistent & (gx + cx > 0)

    sine_g = k + gw - 2 * gx
    sine_c = jnp.where(all_excitation, k, gx + extra_controls)
    cosine_c = k - gx + extra_controls
    sine = jnp.array([sine_g, sine_c, jnp.int32(sine_g > 0), jnp.int32(sine_c > 0)])
    cosine = jnp.array(
        [
            gw,
            cosine_c,
            jnp.int32(gw > 0) + jnp.int32(all_excitation & (gw > k)),
            jnp.int32(cosine_c > 0) + jnp.int32(only_controls & (extra_controls > 0)),
        ]
    )
    return active, jnp.where(
        active, jnp.stack((sine, cosine)) - jnp.array([gw, cw, gl, cl]), 0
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
