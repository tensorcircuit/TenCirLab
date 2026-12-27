"""Check a monitored Bell pair and its conditional fourth moment."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.measurement_instruments import (
    bloch_operators,
    conditional_fourth_moments,
    dicke_basis,
    fourth_moment_bounds,
    measurement_routes,
    qubit_moment_references,
)
from tencirlab.monitored_circuits import evolve


def test_bell_probe_conditioning_and_conditional_moments():
    state = (
        jnp.zeros((2, 4), dtype=jnp.complex64)
        .at[0, 0]
        .set(2**-0.5)
        .at[1, 2]
        .set(2**-0.5)
    )
    gates = jnp.eye(4, dtype=state.dtype)[None, None]
    masks = np.array([2])
    state_zero = evolve(state, gates, masks, jnp.array([0.25]))
    np.testing.assert_allclose(state_zero, np.eye(2, 4, k=0) * [[1], [0]], atol=2e-6)
    direct, conditional = conditional_fourth_moments(
        state, gates, measurement_routes(2, masks), jnp.array([[[0.1, 0.2]]]), 0
    )
    powers, _ = bloch_operators(4)
    np.testing.assert_allclose(
        direct, [int(x == y == 0) for x, y, z in powers], atol=2e-6
    )
    np.testing.assert_allclose(
        conditional, [int(x == y == 0 and z % 2 == 0) for x, y, z in powers], atol=2e-6
    )


def test_padded_float32_route_matches_dense_conditional_moments():
    rng = np.random.default_rng(5)
    state = rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))
    state = (state / np.linalg.norm(state)).astype(np.complex64)
    mask = 0b010
    # Reduced probe states of the two outcomes of the middle site.
    branches = [state[:, (np.arange(8) & mask) == bit] for bit in (0, mask)]
    rho = np.stack([a @ a.conj().T for a in branches])
    mass = np.trace(rho, axis1=1, axis2=2).real
    bloch = (
        np.stack(
            [2 * rho[:, 0, 1].real, -2 * rho[:, 0, 1].imag, rho[:, 0, 0] - rho[:, 1, 1]]
        ).real
        / mass
    )
    powers = np.array(bloch_operators(4)[0])
    moments = np.prod(bloch.T[:, None, :] ** powers, axis=-1)

    edge = np.float32(mass[0] / mass.sum())
    # The last draw stands for one that rounds up to the total mass. Repeating the
    # measurement checks the normalized conditional states of the first one.
    uniforms = np.array([0, edge - 1e-5, edge + 1e-5, 1 - 2**-23, 1], np.float32)
    direct, conditional = conditional_fourth_moments(
        jnp.asarray(state),
        jnp.broadcast_to(jnp.eye(4, dtype=jnp.complex64), (2, 1, 4, 4)),
        measurement_routes(3, np.array([mask, mask])),
        jnp.broadcast_to(uniforms, (2, 1, 5)),
        0,
    )
    np.testing.assert_allclose(direct, moments[[0, 0, 1, 1, 1]].mean(axis=0), atol=2e-6)
    np.testing.assert_allclose(conditional, mass @ moments / mass.sum(), atol=2e-6)


def test_unmeasured_pure_probe_retains_bloch_moments():
    state = jnp.eye(1, 8, dtype=jnp.complex64).reshape(2, 4)
    gates = jnp.eye(4, dtype=state.dtype)[None, None]
    direct, conditional = conditional_fourth_moments(
        state, gates, measurement_routes(2, np.array([0])), jnp.ones((1, 1, 2)), 0
    )
    expected = [int(x == y == 0) for x, y, _ in bloch_operators(4)[0]]
    np.testing.assert_allclose(direct, expected, atol=2e-6)
    np.testing.assert_allclose(conditional, expected, atol=2e-6)


def test_fourth_moment_bounds_and_references():
    trace_distance = partial(tc.quantum.trace_distance, eps=0.0)
    with jax.enable_x64(), tc.runtime_backend("jax"):
        basis = dicke_basis(4)
        assert isinstance(basis, jax.Array)
        np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=1e-12)
        haar, ident = qubit_moment_references(4)
        np.testing.assert_allclose(
            jax.jit(trace_distance)(haar, ident), 11 / 16, atol=1e-12
        )

        zero = jnp.zeros((1, 31), dtype=jnp.float64)
        empty = fourth_moment_bounds(zero, zero, exact=True)
        assert isinstance(empty["haar"], jax.Array)
        np.testing.assert_allclose(empty["haar"], (11 / 16,) * 3, atol=1e-12)
        np.testing.assert_allclose(empty["identity"], (0.0,) * 3, atol=1e-12)

        powers = bloch_operators(4)[0]
        z_mixture = jnp.array(
            [[int(x == y == 0 and z % 2 == 0) for x, y, z in powers]], dtype=jnp.float64
        )
        pole0 = np.diag([1.0, 0.0])
        pole1 = np.diag([0.0, 1.0])
        p0_4 = np.kron(np.kron(pole0, pole0), np.kron(pole0, pole0))
        p1_4 = np.kron(np.kron(pole1, pole1), np.kron(pole1, pole1))
        target = 0.5 * (p0_4 + p1_4)
        exact_bounds = fourth_moment_bounds(z_mixture, z_mixture, exact=True)
        np.testing.assert_allclose(
            exact_bounds["haar"][:2], trace_distance(target, haar), atol=1e-12
        )
        np.testing.assert_allclose(
            exact_bounds["identity"][:2], trace_distance(target, ident), atol=1e-12
        )
        batch = jnp.repeat(z_mixture, 2, axis=0)
        sampled = fourth_moment_bounds(batch, batch)
        for key in ("haar", "identity"):
            upper, dual, radial = sampled[key]
            assert dual <= upper + 1e-12
            assert radial <= upper + 1e-12

        stacked = jnp.stack((batch, jnp.zeros_like(batch)))
        vmapped = jax.vmap(fourth_moment_bounds)(stacked, stacked)
        for key in ("haar", "identity"):
            np.testing.assert_allclose(vmapped[key][0], sampled[key], atol=1e-12)
            np.testing.assert_allclose(vmapped[key][1], empty[key], atol=1e-12)
