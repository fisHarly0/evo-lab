"""Fixed-topology CTRNN brain in pure JAX."""

import jax
import jax.numpy as jnp


def brain_param_count(obs_dim: int = 24, hidden_dim: int = 16, act_dim: int = 5) -> int:
    """Total scalar parameters for a single CTRNN genome."""
    return (
        obs_dim * hidden_dim
        + hidden_dim * hidden_dim
        + hidden_dim
        + hidden_dim
        + hidden_dim * act_dim
        + act_dim
    )


def forward_brain(
    obs: jnp.ndarray,
    hidden: jnp.ndarray,
    weights: jnp.ndarray,
    obs_dim: int = 24,
    hidden_dim: int = 16,
    act_dim: int = 5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Advance one CTRNN step and return (actions[5], hidden_next[H])."""
    idx = 0
    n_in = obs_dim * hidden_dim
    w_in = weights[idx : idx + n_in].reshape((obs_dim, hidden_dim))
    idx += n_in

    n_rec = hidden_dim * hidden_dim
    w_rec = weights[idx : idx + n_rec].reshape((hidden_dim, hidden_dim))
    idx += n_rec

    b_h = weights[idx : idx + hidden_dim]
    idx += hidden_dim

    log_tau = weights[idx : idx + hidden_dim]
    idx += hidden_dim

    n_out = hidden_dim * act_dim
    w_out = weights[idx : idx + n_out].reshape((hidden_dim, act_dim))
    idx += n_out

    b_out = weights[idx : idx + act_dim]

    tau = 0.05 + 0.90 * jax.nn.sigmoid(log_tau)
    pre_act = obs @ w_in + hidden @ w_rec + b_h
    h_next = (1.0 - tau) * hidden + tau * jnp.tanh(pre_act)
    raw_out = h_next @ w_out + b_out

    thrust = jax.nn.sigmoid(raw_out[0])
    turn = jnp.tanh(raw_out[1])
    bite = jnp.maximum(0.0, jnp.tanh(raw_out[2]))
    emit_c1 = jnp.maximum(0.0, jnp.tanh(raw_out[3]))
    emit_c2 = jnp.maximum(0.0, jnp.tanh(raw_out[4]))

    actions = jnp.stack([thrust, turn, bite, emit_c1, emit_c2])
    return actions, h_next
