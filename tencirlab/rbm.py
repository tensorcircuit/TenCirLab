"""Restricted Boltzmann machines for visible probabilities and spin amplitudes."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp


class RBM(NamedTuple):
    """Visible and hidden bias vectors and a (visible, hidden) weight matrix."""

    visible_bias: jax.Array
    hidden_bias: jax.Array
    weights: jax.Array


def log_weight(model: RBM, visible: jax.Array) -> jax.Array:
    """Log unnormalized visible probability with the binary hidden units summed out."""
    return visible @ model.visible_bias + jax.nn.softplus(
        visible @ model.weights + model.hidden_bias
    ).sum(axis=-1)


def spin_amplitude(model: RBM, spins: jax.Array) -> jax.Array:
    """
    Complex RBM wave-function amplitude, with visible and hidden spins ±1.
    Trace out the hidden spins as a product of ``2 cosh`` factors.
    """
    hidden = spins @ model.weights + model.hidden_bias
    return jnp.exp(spins @ model.visible_bias) * jnp.prod(2 * jnp.cosh(hidden), axis=-1)


def gibbs(
    model: RBM, visible: jax.Array, key: jax.Array, steps: int
) -> tuple[jax.Array, jax.Array]:
    """
    Run block Gibbs updates on a batch of 0/1 visible strings. Return the final
    visible strings and their conditional logits from the last hidden draw.
    """
    dtype = model.weights.dtype

    def step(carry, _):
        visible, _, key = carry
        key, hidden_key, visible_key = jax.random.split(key, 3)
        hidden_logits = visible @ model.weights + model.hidden_bias
        hidden = jax.random.bernoulli(hidden_key, jax.nn.sigmoid(hidden_logits))
        logits = hidden.astype(dtype) @ model.weights.T + model.visible_bias
        visible = jax.random.bernoulli(visible_key, jax.nn.sigmoid(logits))
        return (visible.astype(dtype), logits, key), None

    (visible, logits, _), _ = jax.lax.scan(
        step,
        (visible.astype(dtype), jnp.zeros_like(visible, dtype=dtype), key),
        None,
        length=steps,
    )
    return visible, logits


def _mean_score(model: RBM, visible: jax.Array) -> RBM:
    hidden = jax.nn.sigmoid(visible @ model.weights + model.hidden_bias)
    return RBM(
        visible.mean(axis=0), hidden.mean(axis=0), visible.T @ hidden / len(visible)
    )


@partial(jax.jit, static_argnames=("batch_size", "gibbs_steps"))
def fit_cd(
    model: RBM,
    observations: jax.Array,
    key: jax.Array,
    rate: float,
    updates: int,
    batch_size: int,
    gibbs_steps: int = 1,
) -> tuple[RBM, jax.Array, jax.Array]:
    """
    SGD with CD-k (Hinton, Neural Computation 14, 1771–1800). Each update draws
    a minibatch with replacement and starts fresh Gibbs chains from that batch.
    Return the fitted model, the next key, and mean per-bit reconstruction NLL.
    """

    def update(_, state):
        model, key, nll = state
        key, batch_key, chain_key = jax.random.split(key, 3)
        indices = jax.random.randint(batch_key, (batch_size,), 0, len(observations))
        batch = observations[indices].astype(model.weights.dtype)
        negative, logits = gibbs(model, batch, chain_key, gibbs_steps)
        positive_score = _mean_score(model, batch)
        negative_score = _mean_score(model, negative)
        model = jax.tree.map(
            lambda p, pos, neg: p + rate * (pos - neg),
            model,
            positive_score,
            negative_score,
        )
        reconstruction = jnp.where(batch == 1, -logits, logits)
        return model, key, nll + jax.nn.softplus(reconstruction).mean()

    result, key, total = jax.lax.fori_loop(
        0, updates, update, (model, key, jnp.zeros((), model.weights.dtype))
    )
    return result, key, total / updates


@partial(jax.jit, static_argnames=("block_bits",))
def log_partition(model: RBM, block_bits: int = 13) -> jax.Array:
    """Exact visible log partition for small RBMs, in blocks of 2**block_bits."""
    n = model.visible_bias.size
    block_bits = min(block_bits, n)
    offsets = jnp.arange(2**block_bits, dtype=jnp.uint32)
    shifts = jnp.arange(n - 1, -1, -1, dtype=jnp.uint32)

    def accumulate(block, total):
        identifiers = (block << block_bits) + offsets
        bits = (identifiers[:, None] >> shifts) & 1
        block_total = jax.scipy.special.logsumexp(log_weight(model, bits))
        return jnp.logaddexp(total, block_total)

    return jax.lax.fori_loop(
        0, 2 ** (n - block_bits), accumulate, jnp.array(-jnp.inf, model.weights.dtype)
    )
