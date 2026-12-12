"""Standardized side-by-side controlled arena comparing Gen-0 vs Evolved agents."""

from typing import Any
import jax
import jax.numpy as jnp
import numpy as np

from evo_lab.analysis.cic import _make_plume_field
from evo_lab.sim.brain import forward_brain
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import WorldState, effective_sensor_gates, max_internal_energy
from evo_lab.sim.world import _sample_grid_bilinear


def _sample_group_agents(
    state: WorldState,
    params: SimParams,
    n_agents: int,
    rng: np.random.Generator,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    alive = np.asarray(state.alive, dtype=bool)
    idx = np.flatnonzero(alive)
    if idx.size == 0:
        raise ValueError("Cannot run arena comparison on extinct population")
    if idx.size > n_agents:
        chosen = rng.choice(idx, size=n_agents, replace=False)
    else:
        chosen = idx

    weights = jnp.asarray(np.asarray(state.brain_weights)[chosen], dtype=jnp.float32)
    body = jnp.asarray(np.asarray(state.body_genes)[chosen], dtype=jnp.float32)
    size = body[:, 0]
    energy = 0.6 * max_internal_energy(size, params)
    return weights, body, energy


def _run_arena_rollout(
    weights: jnp.ndarray,
    body_genes: jnp.ndarray,
    energy_init: jnp.ndarray,
    params: SimParams,
    shape: WorldShape,
    scenario: str,
    steps: int,
    gates: jnp.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run deterministic non-reproducing arena rollout and return subsampled frames."""
    m = int(weights.shape[0])
    g_raw = jnp.ones((m, 4), dtype=jnp.float32) if gates is None else jnp.asarray(gates, dtype=jnp.float32)
    g_raw = effective_sensor_gates(g_raw, params)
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
    cell_size = w / g
    center = jnp.array([w * 0.5, w * 0.5], dtype=jnp.float32)

    if scenario == "forage":
        spawn_r = 52.0
        r_init = _make_plume_field(g, w, center, peak=params.resource_carrying_cap, sigma=28.0)
        c1_field = jnp.zeros((g, g), dtype=jnp.float32)
        c2_field = jnp.zeros((g, g), dtype=jnp.float32)
        consume_r = True
    elif scenario == "plume":
        spawn_r = 40.0
        r_init = jnp.full((g, g), 0.4 * params.resource_carrying_cap, dtype=jnp.float32)
        c1_field = _make_plume_field(g, w, center, peak=4.0, sigma=20.0)
        c2_field = jnp.zeros((g, g), dtype=jnp.float32)
        consume_r = False
    else:
        raise ValueError(f"Unknown arena scenario: {scenario!r}")

    angles = jnp.linspace(0.0, 2.0 * jnp.pi, m, endpoint=False, dtype=jnp.float32)
    init_pos = center[None, :] + spawn_r * jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    init_heading = jnp.arctan2(jnp.sin(angles + jnp.pi * 0.5), jnp.cos(angles + jnp.pi * 0.5))
    init_vel = jnp.zeros((m, 2), dtype=jnp.float32)
    init_hidden = jnp.zeros((m, shape.hidden_dim), dtype=jnp.float32)

    size = body_genes[:, 0]
    alpha = body_genes[:, 1]
    sensor_dist = size + params.sensor_dist_add
    r_norm = jnp.maximum(1.0, params.resource_carrying_cap)
    max_e = jnp.maximum(1e-4, max_internal_energy(size, params))
    plant_eff = jnp.power(jnp.clip(1.0 - alpha, 0.0, 1.0), params.trophic_tradeoff_gamma)

    c1_sensed = jnp.where(
        params.pheromone_shuffle_null == 1,
        jnp.roll(c1_field, shift=(17, 29), axis=(0, 1)),
        c1_field,
    ) * params.pheromone_sense_scale
    c2_sensed = jnp.where(
        params.pheromone_shuffle_null == 1,
        jnp.roll(c2_field, shift=(37, 13), axis=(0, 1)),
        c2_field,
    ) * params.pheromone_sense_scale

    def step_fn(carry, _):
        pos, vel, heading, energy, hidden, r_grid, eaten_cum, in_island_steps = carry

        pts_c = pos
        pts_l = (pos + sensor_dist[:, None] * jnp.stack([jnp.cos(heading + 0.5), jnp.sin(heading + 0.5)], axis=-1)) % w
        pts_r = (pos + sensor_dist[:, None] * jnp.stack([jnp.cos(heading - 0.5), jnp.sin(heading - 0.5)], axis=-1)) % w
        pts_all = jnp.stack([pts_c, pts_l, pts_r], axis=1)

        r_vals = _sample_grid_bilinear(r_grid, pts_all, w, g) / r_norm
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

        if consume_r:
            gx = jnp.floor(pos[:, 0] / cell_size).astype(jnp.int32) % g
            gy = jnp.floor(pos[:, 1] / cell_size).astype(jnp.int32) % g
            raw_req = params.graze_rate * size * plant_eff * params.dt
            cell_req = jnp.zeros((g, g), dtype=jnp.float32).at[gy, gx].add(raw_req)
            cell_scale = jnp.where(
                cell_req > 1e-12,
                jnp.minimum(1.0, r_grid / (cell_req * (1.0 + 1e-6))),
                0.0,
            )
            harvest = raw_req * cell_scale[gy, gx]
            r_next = r_grid - jnp.zeros((g, g), dtype=jnp.float32).at[gy, gx].add(harvest)
            energy_next = jnp.minimum(max_e, energy + params.graze_assim_eff * harvest)
            eaten_next = eaten_cum + harvest
        else:
            r_next = r_grid
            energy_next = energy
            eaten_next = eaten_cum

        d_center = jnp.linalg.norm(pos_next - center[None, :], axis=-1)
        in_island_next = in_island_steps + (d_center <= 36.0).astype(jnp.float32)

        snap = jnp.stack([pos_next[:, 0], pos_next[:, 1], heading_next, size, alpha, energy_next], axis=-1)
        return (pos_next, vel_next, heading_next, energy_next, hidden_next, r_next, eaten_next, in_island_next), snap

    init_snap = jnp.stack([init_pos[:, 0], init_pos[:, 1], init_heading, size, alpha, energy_init], axis=-1)
    run_scan = jax.jit(
        lambda c: jax.lax.scan(step_fn, c, xs=None, length=steps)
    )
    final_carry, traj = run_scan(
        (
            init_pos,
            init_vel,
            init_heading,
            energy_init,
            init_hidden,
            r_init,
            jnp.zeros((m,), dtype=jnp.float32),
            jnp.zeros((m,), dtype=jnp.float32),
        )
    )

    all_snaps = np.concatenate([np.asarray(init_snap)[None, ...], np.asarray(traj)], axis=0)
    subsampled = all_snaps[::2]  # ticks 0, 2, ..., steps

    pos_end = np.asarray(final_carry[0])
    eaten_end = np.asarray(final_carry[6])
    in_island_end = np.asarray(final_carry[7])
    end_dists = np.linalg.norm(pos_end - np.asarray(center)[None, :], axis=-1)
    mean_end_dist = float(np.mean(end_dists))

    if scenario == "forage":
        summary = {
            "mean_food_eaten": round(float(np.mean(eaten_end)), 4),
            "mean_time_in_island": round(float(np.mean(in_island_end / float(steps))), 4),
        }
    else:
        summary = {
            "mean_start_dist": round(float(spawn_r), 4),
            "mean_end_dist": round(mean_end_dist, 4),
            "delta_dist": round(mean_end_dist - float(spawn_r), 4),
        }

    return subsampled, summary


def _frames_to_json_list(frames: np.ndarray) -> list[list[list[float]]]:
    return [
        [[round(float(v), 3) for v in ag] for ag in frame]
        for frame in frames
    ]


def run_arena_comparison(
    state_gen0: WorldState,
    state_evolved: WorldState,
    params: SimParams,
    shape: WorldShape,
    n_agents: int = 20,
    steps: int = 120,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Compare Gen-0 ancestors vs Evolved agents in standardized Forage & Plume arenas."""
    rng = np.random.default_rng(rng_seed)
    w0, b0, e0 = _sample_group_agents(state_gen0, params, n_agents, rng)
    w1, b1, e1 = _sample_group_agents(state_evolved, params, n_agents, rng)

    # Extract evolved sensor gates for alive evolved sample (gen0 uses init_sensor_gate / ones)
    rng_g = np.random.default_rng(rng_seed)
    idx0 = np.flatnonzero(np.asarray(state_gen0.alive, dtype=bool))
    ch0 = rng_g.choice(idx0, size=n_agents, replace=False) if idx0.size > n_agents else idx0
    idx1 = np.flatnonzero(np.asarray(state_evolved.alive, dtype=bool))
    ch1 = rng_g.choice(idx1, size=n_agents, replace=False) if idx1.size > n_agents else idx1
    g0 = (
        jnp.asarray(np.asarray(state_gen0.sensor_gates)[ch0], dtype=jnp.float32)
        if hasattr(state_gen0, "sensor_gates")
        else jnp.ones((w0.shape[0], 4), dtype=jnp.float32)
    )
    g1 = (
        jnp.asarray(np.asarray(state_evolved.sensor_gates)[ch1], dtype=jnp.float32)
        if hasattr(state_evolved, "sensor_gates")
        else jnp.ones((w1.shape[0], 4), dtype=jnp.float32)
    )

    center = [round(float(shape.world_size * 0.5), 2), round(float(shape.world_size * 0.5), 2)]

    f0_frames, f0_sum = _run_arena_rollout(w0, b0, e0, params, shape, "forage", steps, gates=g0)
    f1_frames, f1_sum = _run_arena_rollout(w1, b1, e1, params, shape, "forage", steps, gates=g1)

    p0_frames, p0_sum = _run_arena_rollout(w0, b0, e0, params, shape, "plume", steps, gates=g0)
    p1_frames, p1_sum = _run_arena_rollout(w1, b1, e1, params, shape, "plume", steps, gates=g1)

    return {
        "world_size": float(shape.world_size),
        "steps": int(steps),
        "frame_step": 2,
        "n_agents": int(min(w0.shape[0], w1.shape[0])),
        "scenarios": {
            "forage": {
                "center": center,
                "radius": 36.0,
                "sigma": 28.0,
                "gen0": {
                    "summary": f0_sum,
                    "frames": _frames_to_json_list(f0_frames),
                },
                "evolved": {
                    "summary": f1_sum,
                    "frames": _frames_to_json_list(f1_frames),
                },
            },
            "plume": {
                "center": center,
                "radius": 20.0,
                "sigma": 20.0,
                "gen0": {
                    "summary": p0_sum,
                    "frames": _frames_to_json_list(p0_frames),
                },
                "evolved": {
                    "summary": p1_sum,
                    "frames": _frames_to_json_list(p1_frames),
                },
            },
        },
    }
