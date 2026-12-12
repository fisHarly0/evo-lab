"""Causal Influence of Communication (CIC) intervention test (Lowe et al., 2019)."""

from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from evo_lab.sim.brain import forward_brain
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import WorldState, effective_sensor_gates, max_internal_energy
from evo_lab.sim.world import _sample_grid_bilinear


def _make_plume_field(
    grid_size: int,
    world_size: float,
    center_xy: jnp.ndarray,
    peak: float = 4.0,
    sigma: float = 10.0,
) -> jnp.ndarray:
    """Create a [G, G] periodic Gaussian chemical plume centered at center_xy."""
    cell_size = world_size / grid_size
    coords = (jnp.arange(grid_size, dtype=jnp.float32) + 0.5) * cell_size
    yy, xx = jnp.meshgrid(coords, coords, indexing="ij")
    dx = xx - center_xy[0]
    dy = yy - center_xy[1]
    dx = dx - world_size * jnp.round(dx / world_size)
    dy = dy - world_size * jnp.round(dy / world_size)
    dist2 = dx * dx + dy * dy
    return peak * jnp.exp(-dist2 / (2.0 * sigma * sigma))


def _rollout_isolated_agents(
    weights: jnp.ndarray,
    body_genes: jnp.ndarray,
    energy_init: jnp.ndarray,
    hidden_init: jnp.ndarray,
    gates: jnp.ndarray,
    params: SimParams,
    shape: WorldShape,
    c1_mode: int,
    c2_mode: int,
    horizon: int,
) -> jnp.ndarray:
    """Deterministic paired rollout of M isolated agents in an empty arena.

    c1_mode / c2_mode: 0 = absent, +1 = left (+45 deg), -1 = right (-45 deg).
    Returns actions [M, horizon, 5].
    """
    m = weights.shape[0]
    g_raw = effective_sensor_gates(jnp.asarray(gates, dtype=jnp.float32), params)
    g_obs = jnp.concatenate(
        [
            g_raw[:, 0:1],
            jnp.repeat(g_raw[:, 1:2], 2, axis=-1),
            jnp.repeat(g_raw[:, 2:3], 6, axis=-1),
            jnp.repeat(g_raw[:, 3:4], 12, axis=-1),
            jnp.ones((m, 3), dtype=jnp.float32),
        ],
        axis=-1,
    )
    w = shape.world_size
    g = shape.grid_size
    center = jnp.array([w * 0.5, w * 0.5], dtype=jnp.float32)
    r_bg = jnp.full((g, g), 0.5 * params.resource_carrying_cap, dtype=jnp.float32)

    plume_dist = 10.0
    plume_left_pt = center + plume_dist * jnp.array([jnp.cos(jnp.pi / 4.0), jnp.sin(jnp.pi / 4.0)])
    plume_right_pt = center + plume_dist * jnp.array([jnp.cos(-jnp.pi / 4.0), jnp.sin(-jnp.pi / 4.0)])
    plume_left = _make_plume_field(g, w, plume_left_pt)
    plume_right = _make_plume_field(g, w, plume_right_pt)
    zeros_g = jnp.zeros((g, g), dtype=jnp.float32)

    c1_raw = jnp.where(c1_mode > 0, plume_left, jnp.where(c1_mode < 0, plume_right, zeros_g))
    c2_raw = jnp.where(c2_mode > 0, plume_left, jnp.where(c2_mode < 0, plume_right, zeros_g))

    c1_sensed = jnp.where(
        params.pheromone_shuffle_null == 1,
        jnp.roll(c1_raw, shift=(17, 29), axis=(0, 1)),
        c1_raw,
    ) * params.pheromone_sense_scale
    c2_sensed = jnp.where(
        params.pheromone_shuffle_null == 1,
        jnp.roll(c2_raw, shift=(37, 13), axis=(0, 1)),
        c2_raw,
    ) * params.pheromone_sense_scale

    size = body_genes[:, 0]
    sensor_dist = size + params.sensor_dist_add
    r_norm = jnp.maximum(1.0, params.resource_carrying_cap)
    max_e = jnp.maximum(1e-4, max_internal_energy(size, params))

    def step_single(carry, _):
        pos, vel, heading, energy, hidden = carry
        pts_c = pos
        pts_l = (pos + sensor_dist[:, None] * jnp.stack([jnp.cos(heading + 0.5), jnp.sin(heading + 0.5)], axis=-1)) % w
        pts_r = (pos + sensor_dist[:, None] * jnp.stack([jnp.cos(heading - 0.5), jnp.sin(heading - 0.5)], axis=-1)) % w
        pts_all = jnp.stack([pts_c, pts_l, pts_r], axis=1)

        r_vals = _sample_grid_bilinear(r_bg, pts_all, w, g) / r_norm
        c1_vals = jnp.tanh(_sample_grid_bilinear(c1_sensed, pts_all, w, g))
        c2_vals = jnp.tanh(_sample_grid_bilinear(c2_sensed, pts_all, w, g))

        vision_zeros = jnp.zeros((m, 12), dtype=jnp.float32)
        e_frac = jnp.clip(energy / max_e, 0.0, 1.5)
        speed = jnp.linalg.norm(vel, axis=-1) / jnp.maximum(1e-4, params.max_speed)
        bias = jnp.ones((m,), dtype=jnp.float32)
        obs = jnp.concatenate(
            [r_vals, c1_vals, c2_vals, vision_zeros, jnp.stack([e_frac, speed, bias], axis=-1)],
            axis=-1,
        )
        obs = obs * g_obs
        m_res = jnp.array([1.0] * 3 + [0.0] * 18 + [1.0] * 3, dtype=jnp.float32)
        m_vis = jnp.array([0.0] * 9 + [1.0] * 12 + [1.0] * 3, dtype=jnp.float32)
        m_orth = jnp.array([1.0] + [0.0] * 20 + [1.0] * 3, dtype=jnp.float32)
        m_blind = jnp.array([0.0] * 21 + [1.0] * 3, dtype=jnp.float32)
        obs = jnp.where(params.obs_channel_mask == 1, obs * m_res[None, :], obs)
        obs = jnp.where(params.obs_channel_mask == 2, obs * m_vis[None, :], obs)
        obs = jnp.where(params.obs_channel_mask == 3, obs * m_orth[None, :], obs)
        obs = jnp.where(params.sensor_blind == 1, obs * m_blind[None, :], obs)

        h_in = jnp.where(params.memoryless_brain == 1, jnp.zeros_like(hidden), hidden)
        actions, hidden_next = jax.vmap(
            lambda o, h, wt: forward_brain(
                o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim
            )
        )(obs, h_in, weights)
        hidden_next = jnp.where(params.memoryless_brain == 1, jnp.zeros_like(hidden_next), hidden_next)

        thrust = actions[:, 0]
        turn = actions[:, 1]
        mass = size * size
        turn_inertia = 4.0 / jnp.maximum(1.0, mass)
        heading_next = heading + turn * params.max_turn * turn_inertia * params.dt
        heading_next = jnp.arctan2(jnp.sin(heading_next), jnp.cos(heading_next))

        accel = (
            (thrust * params.thrust_force / jnp.maximum(0.5, mass * 0.25))[:, None]
            * jnp.stack([jnp.cos(heading_next), jnp.sin(heading_next)], axis=-1)
        )
        vel_next = (1.0 - params.drag) * vel + accel * params.dt
        speed_next = jnp.linalg.norm(vel_next, axis=-1, keepdims=True)
        vel_next = vel_next * jnp.minimum(1.0, params.max_speed / jnp.maximum(speed_next, 1e-6))
        pos_next = (pos + vel_next * params.dt) % w
        return (pos_next, vel_next, heading_next, energy, hidden_next), actions

    init_pos = jnp.broadcast_to(center[None, :], (m, 2))
    init_vel = jnp.zeros((m, 2), dtype=jnp.float32)
    init_heading = jnp.zeros((m,), dtype=jnp.float32)
    _, action_seq = jax.lax.scan(
        step_single,
        (init_pos, init_vel, init_heading, energy_init, hidden_init),
        xs=None,
        length=horizon,
    )
    return jnp.transpose(action_seq, (1, 0, 2))


def _one_sample_p(arr: np.ndarray) -> float:
    if arr.size < 2 or float(np.std(arr)) < 1e-12:
        return 1.0
    res = stats.ttest_1samp(arr, popmean=0.0)
    p = float(res.pvalue)
    return 1.0 if np.isnan(p) else p


def evaluate_cic(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    n_trials: int = 128,
    horizon: int = 10,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Run paired synthetic chemical plume interventions to measure true causal signaling."""
    alive = np.asarray(state.alive, dtype=bool)
    alive_idx = np.flatnonzero(alive)
    if alive_idx.size == 0:
        return {
            "valid": False,
            "n_sampled": 0,
            "cic_l2_c1": 0.0,
            "cic_l2_c2": 0.0,
            "chemotaxis_bias_c1": 0.0,
            "chemotaxis_bias_c2": 0.0,
            "p_bias_c1": 1.0,
            "p_bias_c2": 1.0,
        }

    rng = np.random.default_rng(rng_seed)
    if alive_idx.size > n_trials:
        chosen = rng.choice(alive_idx, size=n_trials, replace=False)
    else:
        chosen = alive_idx

    weights = jnp.asarray(np.asarray(state.brain_weights)[chosen])
    body = jnp.asarray(np.asarray(state.body_genes)[chosen])
    energy = jnp.asarray(np.asarray(state.energy)[chosen])
    hidden = jnp.zeros((chosen.size, shape.hidden_dim), dtype=jnp.float32)
    gates = (
        jnp.asarray(np.asarray(state.sensor_gates)[chosen], dtype=jnp.float32)
        if hasattr(state, "sensor_gates")
        else jnp.ones((chosen.size, 4), dtype=jnp.float32)
    )

    rollout = jax.jit(_rollout_isolated_agents, static_argnames=("shape", "c1_mode", "c2_mode", "horizon"))

    a_ctrl = np.asarray(rollout(weights, body, energy, hidden, gates, params, shape, 0, 0, horizon))
    a_c1_l = np.asarray(rollout(weights, body, energy, hidden, gates, params, shape, 1, 0, horizon))
    a_c1_r = np.asarray(rollout(weights, body, energy, hidden, gates, params, shape, -1, 0, horizon))
    a_c2_l = np.asarray(rollout(weights, body, energy, hidden, gates, params, shape, 0, 1, horizon))
    a_c2_r = np.asarray(rollout(weights, body, energy, hidden, gates, params, shape, 0, -1, horizon))

    # L2 action shift over (thrust, turn, bite)
    l2_c1 = 0.5 * (
        np.mean(np.linalg.norm(a_c1_l[:, :, :3] - a_ctrl[:, :, :3], axis=-1), axis=1)
        + np.mean(np.linalg.norm(a_c1_r[:, :, :3] - a_ctrl[:, :, :3], axis=-1), axis=1)
    )
    l2_c2 = 0.5 * (
        np.mean(np.linalg.norm(a_c2_l[:, :, :3] - a_ctrl[:, :, :3], axis=-1), axis=1)
        + np.mean(np.linalg.norm(a_c2_r[:, :, :3] - a_ctrl[:, :, :3], axis=-1), axis=1)
    )

    # Signed chemotaxis bias: positive turn moves toward +45 deg (left)
    bias_c1 = 0.5 * (
        np.mean(a_c1_l[:, :, 1] - a_ctrl[:, :, 1], axis=1)
        - np.mean(a_c1_r[:, :, 1] - a_ctrl[:, :, 1], axis=1)
    )
    bias_c2 = 0.5 * (
        np.mean(a_c2_l[:, :, 1] - a_ctrl[:, :, 1], axis=1)
        - np.mean(a_c2_r[:, :, 1] - a_ctrl[:, :, 1], axis=1)
    )

    return {
        "valid": True,
        "n_sampled": int(chosen.size),
        "cic_l2_c1": float(np.mean(l2_c1)),
        "cic_l2_c2": float(np.mean(l2_c2)),
        "chemotaxis_bias_c1": float(np.mean(bias_c1)),
        "chemotaxis_bias_c2": float(np.mean(bias_c2)),
        "p_bias_c1": _one_sample_p(bias_c1),
        "p_bias_c2": _one_sample_p(bias_c2),
    }
