"""Check VMC operators and time evolution against independent small references."""

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp

from tencirlab import vmc


def test_mapped_local_energy():
    hopping = 0.2 + 0.6j
    operator = tcp.FermionOperator.from_terms(
        2,
        [
            (((0, "create"), (1, "annihilate")), hopping),
            (((1, "create"), (0, "annihilate")), hopping.conjugate()),
            (((0, "create"), (0, "annihilate")), -1),
        ],
    ).map_fermions()
    model = vmc.pauli_local(operator)
    states = jnp.array([[1, 0], [0, 1]])
    theta = jnp.array([1.0 + 0.3j, -0.4j])

    def amplitude(parameters, state):
        return parameters @ state

    energies = jax.vmap(
        lambda state: vmc.local_energy(amplitude, theta, state, model, 1)
    )(states)
    hamiltonian = np.array([[-1, hopping], [hopping.conjugate(), 0]])
    np.testing.assert_allclose(energies * theta, hamiltonian @ theta, atol=1e-7)

    initial = jnp.tile(states, (128, 1))
    sample = jax.jit(
        lambda key: vmc.exchange_metropolis(amplitude, theta, initial, key, 30)
    )
    sampled, accepted, _ = sample(jax.random.key(12))
    np.testing.assert_array_equal(sampled.sum(axis=1), 1)
    probability = np.abs(theta) ** 2 / np.linalg.norm(theta) ** 2
    np.testing.assert_allclose(sampled.mean(axis=0), probability, atol=0.06)
    assert 0 < accepted < 1


def test_centered_sr_in_both_spaces():
    ridge = 0.05
    for n, p in ((5, 3), (3, 5)):
        rng = np.random.default_rng(n)
        o = rng.normal(size=(n, p)) + 1j * rng.normal(size=(n, p))
        e = rng.normal(size=n) + 1j * rng.normal(size=n)
        oc = o - o.mean(0)
        ec = e - e.mean()
        # SVD gives the regularized least-squares solution without forming a metric.
        left, singular, right = np.linalg.svd(oc, full_matrices=False)
        expected = right.conj().T @ (
            singular * (left.conj().T @ ec) / (singular**2 + n * ridge)
        )
        np.testing.assert_allclose(
            vmc.sr_solve(jnp.array(o), jnp.array(e), ridge), expected, atol=1e-5
        )


def jaxpr_shapes(jaxpr):
    """Shapes of every value in a jaxpr and the jaxprs nested in it."""
    shapes = set()
    for eqn in jaxpr.eqns:
        shapes |= {v.aval.shape for v in (*eqn.invars, *eqn.outvars)}
        for value in eqn.params.values():
            if hasattr(value, "jaxpr"):
                shapes |= jaxpr_shapes(value.jaxpr)
    return shapes


def test_streamed_sr_moments():
    # batch 3 keeps every block shape, (8, 3), (4, 5), distinct from P x P
    n, p, batch, ridge = 24, 5, 3, 0.05
    rng = np.random.default_rng(3)
    # a large common offset checks that the merged moments stay centered
    o = 30 + rng.normal(size=(n, p)) + 1j * rng.normal(size=(n, p))
    e = -50 + rng.normal(size=n) + 1j * rng.normal(size=n)
    index = jnp.arange(n)[:, None]

    def per_sample(i):
        return jnp.array(o)[i[0]], jnp.array(e)[i[0]]

    moments = jax.jit(lambda i: vmc.sr_moments(per_sample, i, batch))
    gradient = jax.jit(lambda i: vmc.energy_gradient(per_sample, i, batch))
    s, f, energy, variance = moments(index)
    oc, ec = o - o.mean(0), e - e.mean()
    np.testing.assert_allclose(s, oc.conj().T @ oc / n, atol=1e-5)
    np.testing.assert_allclose(f, oc.conj().T @ ec / n, atol=1e-5)
    np.testing.assert_allclose(energy, e.mean(), atol=1e-5)
    np.testing.assert_allclose(variance, e.var(), atol=1e-5)
    np.testing.assert_allclose(
        vmc.shifted_solve(s, f, ridge),
        vmc.sr_solve(jnp.array(o), jnp.array(e), ridge),
        atol=1e-5,
    )
    fg, eg, vg = gradient(index)
    np.testing.assert_allclose(fg, f, atol=1e-5)
    np.testing.assert_allclose(eg, energy, atol=1e-5)
    np.testing.assert_allclose(vg, variance, atol=1e-5)
    # only the metric path forms a P x P value anywhere in its compiled scan
    assert (p, p) in jaxpr_shapes(jax.make_jaxpr(moments)(index).jaxpr)
    assert (p, p) not in jaxpr_shapes(jax.make_jaxpr(gradient)(index).jaxpr)


def test_rk4_and_importance_estimates():
    def velocity(theta, n):
        return -1j * theta, n + 1, theta

    evolved, n, _ = vmc.integrate(
        vmc.rk4_step, velocity, jnp.array([1 + 0j]), jnp.int32(0), 0.025, 20
    )
    np.testing.assert_allclose(evolved, [np.exp(-0.5j)], atol=2e-7)
    assert n == 80

    ratios = jnp.array([1, 2j, 1, 2j])
    occupation = jnp.array([[0], [1], [0], [1]])
    blocks = [
        vmc.overlap_block(r, s)
        for r, s in zip(ratios.reshape(2, 2), occupation.reshape(2, 2, 1))
    ]
    result = vmc.overlap_estimate(np.stack(blocks))
    np.testing.assert_allclose(result["observables"], [0.8])
    np.testing.assert_allclose(result["infidelity"], 0.5)
    np.testing.assert_allclose(result["effective_samples"], 100 / 34)


def test_bond_exchange_corrects_for_eligible_count():
    # A particle at the middle site has twice as many moves as at either end.
    bonds = jnp.array([[0, 1], [1, 2]])
    psi = jnp.array([1.0, 1.0, 1.0])
    start = jnp.tile(jnp.array([1, 0, 0]), (4096, 1))
    sweep = vmc.exchange_sweep(jnp.dot, 512, bonds=bonds)
    sample = jax.jit(lambda k: vmc.sample_sweeps(sweep, psi, start, k, 6))
    states, _, _ = sample(jax.random.key(72))
    np.testing.assert_array_equal(states.sum(axis=1), 1)
    np.testing.assert_allclose(states.mean(axis=0), 1 / 3, atol=0.035)


def test_explicit_heun_threads_the_sampler():
    step = vmc.explicit_rk(jnp.array([[0.0, 0.0], [1.0, 0.0]]), jnp.array([0.5, 0.5]))

    def velocity(theta, carry):
        return -theta + carry, carry + 1, theta[0]

    actual, carry, first = step(velocity, jnp.array([1.0]), 2, 0.1)
    np.testing.assert_allclose(actual, [1.145], atol=1e-7)
    np.testing.assert_allclose(first, 1)
    assert carry == 4
