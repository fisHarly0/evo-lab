"""Pure JAX simulation kernel for continuous 2D ALife with exact energy conservation."""

from functools import partial
import jax
import jax.numpy as jnp

from evo_lab.sim.brain import brain_param_count, forward_brain
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import (
    StepStats,
    WorldState,
    effective_obs_channel_multipliers,
    effective_sensor_gates,
    max_internal_energy,
    structural_energy,
)

VISION_RADIUS = 36.0


def _build_carrying_cap(
    shape: WorldShape,
    params: SimParams,
    tick: jnp.ndarray | int = 0,
) -> jnp.ndarray:
    """Create slowly drifting and seasonal carrying capacity [G, G]."""
    g = shape.grid_size
    t = jnp.asarray(tick, dtype=jnp.float32)
    coords = (jnp.arange(g, dtype=jnp.float32) + 0.5) / g
    yy, xx = jnp.meshgrid(coords, coords, indexing="ij")

    drift_x = jnp.where(
        params.oasis_drift_period > 0.0,
        t / jnp.maximum(1.0, params.oasis_drift_period),
        0.0,
    )
    drift_y = 0.5 * drift_x
    sx = xx - drift_x
    sy = yy - drift_y

    pattern = 0.5 * (
        jnp.sin(2.0 * jnp.pi * sx) * jnp.cos(2.0 * jnp.pi * sy)
        + 0.5 * jnp.cos(4.0 * jnp.pi * sx - 0.7)
    )
    season = jnp.where(
        params.oasis_season_period > 0.0,
        1.0
        + params.oasis_season_amp
        * jnp.sin(2.0 * jnp.pi * t / jnp.maximum(1.0, params.oasis_season_period)),
        1.0,
    )
    norm_p = 0.5 * (1.0 + jnp.clip(pattern, -1.0, 1.0))
    oasis_profile = jnp.power(norm_p, params.oasis_sharpness)
    cap = params.resource_carrying_cap * season * (
        params.oasis_desert_floor + params.habitat_heterogeneity * 1.4 * oasis_profile
    )
    return jnp.maximum(params.desert_zero_clamp, cap).astype(jnp.float32)


def _kahan_add(
    total: jnp.ndarray,
    comp: jnp.ndarray,
    delta: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Kahan compensated scalar summation in float32."""
    y = delta - comp
    t = total + y
    new_comp = (t - total) - y
    return t, new_comp


def _sample_grid_bilinear(
    field_2d: jnp.ndarray,
    pts_xy: jnp.ndarray,
    world_size: float,
    grid_size: int,
) -> jnp.ndarray:
    """Periodic bilinear interpolation of a [G, G] grid at points [..., 2]."""
    cell_size = world_size / grid_size
    fx = (pts_xy[..., 0] / cell_size) - 0.5
    fy = (pts_xy[..., 1] / cell_size) - 0.5

    x0_f = jnp.floor(fx)
    y0_f = jnp.floor(fy)
    wx = fx - x0_f
    wy = fy - y0_f

    x0 = x0_f.astype(jnp.int32) % grid_size
    y0 = y0_f.astype(jnp.int32) % grid_size
    x1 = (x0 + 1) % grid_size
    y1 = (y0 + 1) % grid_size

    v00 = field_2d[y0, x0]
    v01 = field_2d[y0, x1]
    v10 = field_2d[y1, x0]
    v11 = field_2d[y1, x1]

    return (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v01
        + (1.0 - wx) * wy * v10
        + wx * wy * v11
    )


def _diffuse_decay(field_2d: jnp.ndarray, diffusion: jnp.ndarray, decay: jnp.ndarray) -> jnp.ndarray:
    """Periodic 5-point Laplacian diffusion and exponential decay."""
    lap = (
        jnp.roll(field_2d, 1, axis=0)
        + jnp.roll(field_2d, -1, axis=0)
        + jnp.roll(field_2d, 1, axis=1)
        + jnp.roll(field_2d, -1, axis=1)
        - 4.0 * field_2d
    )
    next_f = (field_2d + diffusion * lap) * (1.0 - decay)
    return jnp.maximum(0.0, next_f)


def compute_total_energy(state: WorldState, params: SimParams) -> jnp.ndarray:
    """Exact total energy across resource grid and all alive agents."""
    grid_e = jnp.sum(state.grid[0])
    size = state.body_genes[:, 0]
    agent_e = jnp.sum(
        jnp.where(state.alive, state.energy + structural_energy(size, params), 0.0)
    )
    return grid_e + agent_e


def init_world(
    shape: WorldShape,
    params: SimParams,
    seed: int = 0,
    init_pop: int = 128,
) -> WorldState:
    """Initialize a homogeneous herbivore population (alpha=0.05, zero seeded carnivores)."""
    n_max = shape.max_agents
    if init_pop > n_max:
        raise ValueError(f"init_pop={init_pop} exceeds max_agents={n_max}")

    key = jax.random.PRNGKey(seed)
    k_pos, k_head, k_brain, rng_key = jax.random.split(key, 4)

    n_params = brain_param_count(shape.obs_dim, shape.hidden_dim, shape.act_dim)
    slot_idx = jnp.arange(n_max, dtype=jnp.int32)
    alive = slot_idx < init_pop

    agent_id = jnp.where(alive, slot_idx + 1, 0)
    parent_id = jnp.zeros((n_max,), dtype=jnp.int32)
    birth_tick = jnp.zeros((n_max,), dtype=jnp.int32)
    clade_id = jnp.where(alive, slot_idx + 1, 0)

    pos = jax.random.uniform(
        k_pos, (n_max, 2), minval=0.0, maxval=shape.world_size, dtype=jnp.float32
    )
    vel = jnp.zeros((n_max, 2), dtype=jnp.float32)
    heading = jax.random.uniform(
        k_head, (n_max,), minval=-jnp.pi, maxval=jnp.pi, dtype=jnp.float32
    )

    init_size = jnp.full((n_max,), 2.0, dtype=jnp.float32)
    init_alpha = jnp.full((n_max,), 0.05, dtype=jnp.float32)
    init_repro = jnp.full((n_max,), 0.40, dtype=jnp.float32)
    init_hue = jnp.full((n_max,), 0.35, dtype=jnp.float32)
    neutral_tag = jnp.full((n_max,), 0.35, dtype=jnp.float32)
    body_genes = jnp.stack([init_size, init_alpha, init_repro, init_hue], axis=-1)
    init_g = jnp.clip(jnp.float32(params.init_sensor_gate), 0.0, 1.0)
    sensor_gates = jnp.full((n_max, 4), init_g, dtype=jnp.float32)
    init_tox = jnp.clip(jnp.float32(params.init_toxin), 0.0, 1.0)
    toxin_gene = jnp.full((n_max,), init_tox, dtype=jnp.float32)

    init_energy_val = 0.65 * params.max_internal_energy_per_mass * (2.0 ** 2)
    energy = jnp.where(alive, init_energy_val, 0.0).astype(jnp.float32)

    brain_weights = (
        jax.random.normal(k_brain, (n_max, n_params), dtype=jnp.float32) * 0.25
    )
    hidden = jnp.zeros((n_max, shape.hidden_dim), dtype=jnp.float32)
    last_actions = jnp.zeros((n_max, shape.act_dim), dtype=jnp.float32)
    last_bite_target_id = jnp.zeros((n_max,), dtype=jnp.int32)

    carrying_cap = _build_carrying_cap(shape, params)
    r_init = 0.85 * carrying_cap
    c_zeros = jnp.zeros((shape.grid_size, shape.grid_size), dtype=jnp.float32)
    grid = jnp.stack([r_init, c_zeros, c_zeros], axis=0)

    init_total = jnp.sum(r_init) + jnp.sum(
        jnp.where(alive, energy + structural_energy(init_size, params), 0.0)
    )

    return WorldState(
        alive=alive,
        agent_id=agent_id,
        parent_id=parent_id,
        birth_tick=birth_tick,
        clade_id=clade_id,
        pos=pos,
        vel=vel,
        heading=heading,
        energy=energy,
        body_genes=body_genes,
        neutral_tag=neutral_tag,
        sensor_gates=sensor_gates,
        toxin_gene=toxin_gene,
        brain_weights=brain_weights,
        hidden=hidden,
        last_actions=last_actions,
        last_bite_target_id=last_bite_target_id,
        grid=grid,
        carrying_cap=carrying_cap,
        tick=jnp.int32(0),
        next_agent_id=jnp.int32(init_pop + 1),
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
        initial_total_energy=init_total.astype(jnp.float32),
        rng_key=rng_key,
    )


def build_observations(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    dist: jnp.ndarray,
    cos_rel: jnp.ndarray,
    sin_rel: jnp.ndarray,
) -> jnp.ndarray:
    """Compute [N, 24] egocentric observations using precomputed pairwise geometry."""
    n_max = shape.max_agents
    size = state.body_genes[:, 0]
    hue = state.body_genes[:, 3]
    sensor_dist = size + params.sensor_dist_add

    # 3 spatial sample points per agent: center, front-left (+0.5 rad), front-right (-0.5 rad)
    ang_c = state.heading
    ang_l = state.heading + 0.5
    ang_r = state.heading - 0.5

    pts_c = state.pos
    pts_l = (state.pos + sensor_dist[:, None] * jnp.stack([jnp.cos(ang_l), jnp.sin(ang_l)], axis=-1)) % shape.world_size
    pts_r = (state.pos + sensor_dist[:, None] * jnp.stack([jnp.cos(ang_r), jnp.sin(ang_r)], axis=-1)) % shape.world_size
    pts_all = jnp.stack([pts_c, pts_l, pts_r], axis=1)  # [N, 3, 2]

    r_field = state.grid[0]
    c1_raw = state.grid[1]
    c2_raw = state.grid[2]

    # Optional spatial permutation + scaling for Exp 1B null control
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

    r_norm = jnp.maximum(1.0, params.resource_carrying_cap)
    r_vals = _sample_grid_bilinear(r_field, pts_all, shape.world_size, shape.grid_size) / r_norm
    c1_vals = jnp.tanh(_sample_grid_bilinear(c1_sensed, pts_all, shape.world_size, shape.grid_size))
    c2_vals = jnp.tanh(_sample_grid_bilinear(c2_sensed, pts_all, shape.world_size, shape.grid_size))
    env_obs = jnp.concatenate([r_vals, c1_vals, c2_vals], axis=-1)  # [N, 9]

    # 3 egocentric neighbor sectors: center, left, right
    valid_other = state.alive[:, None] & state.alive[None, :] & (~jnp.eye(n_max, dtype=jnp.bool_))
    in_range = valid_other & (dist <= params.vision_radius)

    rel_angle = jnp.arctan2(sin_rel, cos_rel)
    half_center = jnp.pi / 6.0
    outer_limit = 2.0 * jnp.pi / 3.0

    sector_center = in_range & (jnp.abs(rel_angle) <= half_center)
    sector_left = in_range & (rel_angle > half_center) & (rel_angle <= outer_limit)
    sector_right = in_range & (rel_angle < -half_center) & (rel_angle >= -outer_limit)

    sector_feats = []
    for sec_mask in (sector_center, sector_left, sector_right):
        d_masked = jnp.where(sec_mask, dist, 1e6)
        nearest_idx = jnp.argmin(d_masked, axis=1)
        nearest_d = jnp.take_along_axis(d_masked, nearest_idx[:, None], axis=1)[:, 0]
        has_nbr = jnp.any(sec_mask, axis=1)
        inv_d = jnp.where(has_nbr, 1.0 / (1.0 + nearest_d / 8.0), 0.0)
        rel_sz = jnp.where(has_nbr, (size[nearest_idx] - size) / 4.0, 0.0)
        same_color = jnp.where(
            has_nbr, jnp.cos(2.0 * jnp.pi * (hue[nearest_idx] - hue)), 0.0
        ) * (params.hue_sense_scale * params.hue_same_scale)
        other_hue_cos = jnp.where(
            has_nbr, jnp.cos(2.0 * jnp.pi * hue[nearest_idx]), 0.0
        ) * (params.hue_sense_scale * params.hue_abs_scale)
        sector_feats.append(inv_d)
        sector_feats.append(rel_sz)
        sector_feats.append(same_color)
        sector_feats.append(other_hue_cos)
    vision_obs = jnp.stack(sector_feats, axis=-1)  # [N, 12]

    # Proprioception: normalized energy, normalized speed, bias=1.0
    max_e = jnp.maximum(1e-4, max_internal_energy(size, params))
    e_frac = jnp.clip(state.energy / max_e, 0.0, 1.5)
    speed = jnp.linalg.norm(state.vel, axis=-1) / jnp.maximum(1e-4, params.max_speed)
    bias = jnp.ones((n_max,), dtype=jnp.float32)
    prop_obs = jnp.stack([e_frac, speed, bias], axis=-1)  # [N, 3]

    obs = jnp.concatenate([env_obs, vision_obs, prop_obs], axis=-1)
    obs = obs * effective_obs_channel_multipliers(state.sensor_gates, params)
    return jnp.where(state.alive[:, None], obs, 0.0)


def compute_state_observations(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
) -> jnp.ndarray:
    """Compute exact [N, 24] observations from WorldState using periodic pairwise geometry."""
    w = shape.world_size
    dx = state.pos[None, :, 0] - state.pos[:, None, 0]
    dy = state.pos[None, :, 1] - state.pos[:, None, 1]
    dx = dx - w * jnp.round(dx / w)
    dy = dy - w * jnp.round(dy / w)
    dist2 = dx * dx + dy * dy
    dist = jnp.sqrt(jnp.maximum(dist2, 1e-8))
    fwd_x = jnp.cos(state.heading)
    fwd_y = jnp.sin(state.heading)
    cos_rel = (dx * fwd_x[:, None] + dy * fwd_y[:, None]) / dist
    sin_rel = (-dx * fwd_y[:, None] + dy * fwd_x[:, None]) / dist
    return build_observations(state, params, shape, dx, dy, dist, cos_rel, sin_rel)


def _step_world_core(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    obs_replace_vals: jnp.ndarray | None = None,
    obs_replace_mask: jnp.ndarray | None = None,
    force_memoryless: int = 0,
) -> tuple[WorldState, StepStats]:
    """Execute one pure-JAX physical, metabolic, ecological, and evolutionary tick."""
    n_max = shape.max_agents
    g = shape.grid_size
    w = shape.world_size
    cell_size = w / g

    size = state.body_genes[:, 0]
    alpha = state.body_genes[:, 1]
    repro_share = state.body_genes[:, 2]
    hue = state.body_genes[:, 3]

    # 1. Exact N x N toroidal pairwise geometry (computed once)
    dx = state.pos[None, :, 0] - state.pos[:, None, 0]
    dy = state.pos[None, :, 1] - state.pos[:, None, 1]
    dx = dx - w * jnp.round(dx / w)
    dy = dy - w * jnp.round(dy / w)
    dist2 = dx * dx + dy * dy
    dist = jnp.sqrt(jnp.maximum(dist2, 1e-8))

    fwd_x = jnp.cos(state.heading)
    fwd_y = jnp.sin(state.heading)
    cos_rel = (dx * fwd_x[:, None] + dy * fwd_y[:, None]) / dist
    sin_rel = (-dx * fwd_y[:, None] + dy * fwd_x[:, None]) / dist

    # 2. Sensing & vectorized CTRNN forward pass (with optional pure-observation causal hook)
    obs = build_observations(state, params, shape, dx, dy, dist, cos_rel, sin_rel)
    if obs_replace_mask is not None and obs_replace_vals is not None:
        obs = jnp.where(obs_replace_mask, obs_replace_vals, obs)
        obs = jnp.where(state.alive[:, None], obs, 0.0)
    if force_memoryless == 1:
        hidden_in = jnp.zeros_like(state.hidden)
    else:
        hidden_in = jnp.where(params.memoryless_brain == 1, 0.0, state.hidden)
    forward_vmap = jax.vmap(
        partial(
            forward_brain,
            obs_dim=shape.obs_dim,
            hidden_dim=shape.hidden_dim,
            act_dim=shape.act_dim,
        )
    )
    actions, hidden_next = forward_vmap(obs, hidden_in, state.brain_weights)
    actions = jnp.where(state.alive[:, None], actions, 0.0)
    hidden_next = jnp.where(state.alive[:, None], hidden_next, 0.0)

    thrust = actions[:, 0]
    turn = actions[:, 1]
    bite = actions[:, 2]
    emit_c1 = actions[:, 3]
    emit_c2 = actions[:, 4]

    # 3. Kinematics & metabolic energy costs
    mass = size * size
    turn_inertia = 4.0 / jnp.maximum(1.0, mass)
    heading_next = state.heading + turn * params.max_turn * turn_inertia * params.dt
    heading_next = jnp.arctan2(jnp.sin(heading_next), jnp.cos(heading_next))

    accel = (
        (thrust * params.thrust_force / jnp.maximum(0.5, mass * 0.25))[:, None]
        * jnp.stack([jnp.cos(heading_next), jnp.sin(heading_next)], axis=-1)
    )
    vel_next = (1.0 - params.drag) * state.vel + accel * params.dt
    speed_next = jnp.linalg.norm(vel_next, axis=-1, keepdims=True)
    vel_next = vel_next * jnp.minimum(1.0, params.max_speed / jnp.maximum(speed_next, 1e-6))
    pos_next = (state.pos + vel_next * params.dt) % w

    age = jnp.maximum(0.0, (state.tick - state.birth_tick).astype(jnp.float32))
    age_excess = jnp.maximum(
        0.0, (age - params.senescence_onset) / jnp.maximum(1.0, params.senescence_scale)
    )
    senescence_mult = 1.0 + age_excess * age_excess
    basal_cost = (
        params.basal_cost_coeff * jnp.power(size, params.basal_size_exp) * senescence_mult
    )
    move_cost = params.move_cost_coeff * (
        (thrust * thrust) * jnp.power(size, 1.5) + 0.5 * jnp.abs(turn) * size
    )
    bite_cost = params.bite_cost_coeff * bite * jnp.power(size, 1.5)
    emit_cost = params.emit_cost_coeff * (emit_c1 + emit_c2)
    ch_w = jnp.array([1.0, 2.0, 6.0, 12.0], dtype=jnp.float32)
    active_g = effective_sensor_gates(state.sensor_gates, params)
    sense_cost = params.sense_cost_coeff * jnp.sum(active_g * ch_w[None, :], axis=-1)
    toxin_val = jnp.where(params.evolve_toxin == 1, state.toxin_gene, 0.0)
    toxin_cost = params.toxin_cost_coeff * toxin_val * jnp.power(size, 1.5)
    total_cost = jnp.where(
        state.alive,
        (basal_cost + move_cost + bite_cost + emit_cost + sense_cost + toxin_cost) * params.dt,
        0.0,
    )

    struct_e = structural_energy(size, params)
    avail_total = jnp.maximum(0.0, state.energy + struct_e)
    raw_e_after_cost = state.energy - total_cost
    starved_by_cost = state.alive & ((total_cost >= avail_total) | (raw_e_after_cost <= -struct_e))
    actual_cost = jnp.where(starved_by_cost, avail_total, jnp.where(state.alive, total_cost, 0.0))
    energy = jnp.where(starved_by_cost, -struct_e, jnp.where(state.alive, raw_e_after_cost, 0.0))
    heat_step = jnp.sum(actual_cost)

    # Grid indices for current tick interactions
    gx = jnp.floor(state.pos[:, 0] / cell_size).astype(jnp.int32) % g
    gy = jnp.floor(state.pos[:, 1] / cell_size).astype(jnp.int32) % g

    # 4. Grazing with exact non-negative no-overdraft conservation
    r_grid = state.grid[0]
    avail_r = jnp.maximum(0.0, r_grid)
    plant_eff = jnp.power(jnp.clip(1.0 - alpha, 0.0, 1.0), params.trophic_tradeoff_gamma)
    raw_graze_req = jnp.where(
        state.alive, params.graze_rate * size * plant_eff * params.dt, 0.0
    )
    cell_req = jnp.zeros((g, g), dtype=jnp.float32).at[gy, gx].add(raw_graze_req)
    cell_scale = jnp.where(
        cell_req > 1e-12,
        jnp.minimum(1.0, avail_r / (cell_req * (1.0 + 1e-4))),
        0.0,
    )
    raw_harvest = raw_graze_req * cell_scale[gy, gx]
    raw_taken = jnp.zeros((g, g), dtype=jnp.float32).at[gy, gx].add(raw_harvest)
    over_scale = jnp.where(
        raw_taken > avail_r,
        jnp.maximum(0.0, (avail_r * (1.0 - 1e-5)) / jnp.maximum(raw_taken, 1e-12)),
        1.0,
    )
    actual_harvest = raw_harvest * over_scale[gy, gx]
    cell_taken = jnp.zeros((g, g), dtype=jnp.float32).at[gy, gx].add(actual_harvest)
    r_after_graze = r_grid - cell_taken

    graze_gain = params.graze_assim_eff * actual_harvest
    energy = energy + graze_gain
    graze_flow = jnp.sum(actual_harvest)
    heat_step = heat_step + jnp.sum(actual_harvest - graze_gain)

    # 5. Predation / Bite with exact no-overdraft conservation
    valid_other = state.alive[:, None] & state.alive[None, :] & (~jnp.eye(n_max, dtype=jnp.bool_))
    bite_reach = size[:, None] + size[None, :] + params.bite_range_margin
    cannib_block = (params.disable_cannibalism == 1) & (alpha[:, None] > 0.5) & (alpha[None, :] > 0.5)
    in_bite = (
        valid_other
        & (~cannib_block)
        & (dist <= bite_reach)
        & (cos_rel >= params.bite_cone_cos)
        & (bite[:, None] > 0.05)
    )
    d_bite = jnp.where(in_bite, dist, 1e6)
    target_idx = jnp.argmin(d_bite, axis=1)
    has_target = jnp.any(in_bite, axis=1)

    raw_bite_dmg = jnp.where(
        has_target,
        bite * params.bite_power * jnp.power(size, params.bite_size_exp) * params.dt,
        0.0,
    )
    incoming_dmg = jnp.zeros((n_max,), dtype=jnp.float32).at[target_idx].add(raw_bite_dmg)
    avail_victim_e = jnp.maximum(0.0, energy)
    victim_scale = jnp.where(
        incoming_dmg > 1e-12,
        jnp.minimum(1.0, avail_victim_e / (incoming_dmg * (1.0 + 1e-5))),
        0.0,
    )
    extracted_by_attacker = raw_bite_dmg * victim_scale[target_idx]
    victim_loss = jnp.zeros((n_max,), dtype=jnp.float32).at[target_idx].add(extracted_by_attacker)

    pred_eff = params.predation_max_eff * jnp.power(
        jnp.clip(alpha, 0.0, 1.0), params.trophic_tradeoff_gamma
    )
    pred_gain = extracted_by_attacker * pred_eff
    energy_post_bite = energy - victim_loss + pred_gain
    predation_flow = jnp.sum(extracted_by_attacker)
    heat_step = heat_step + jnp.sum(extracted_by_attacker - pred_gain)

    # Lethal meat-biomass predation on structural body mass (exact closure)
    killed_by_bite = (
        state.alive
        & (incoming_dmg > 1e-6)
        & ((energy_post_bite <= 1e-4) | (incoming_dmg >= avail_victim_e))
    )
    avail_corpse_e = jnp.maximum(
        0.0, (energy_post_bite + structural_energy(size, params)) * (1.0 - 1e-5)
    )
    meat_pool = jnp.where(
        killed_by_bite,
        jnp.minimum(avail_corpse_e, params.kill_meat_fraction * structural_energy(size, params)),
        0.0,
    )
    meat_share = jnp.where(
        has_target & killed_by_bite[target_idx],
        meat_pool[target_idx] * (extracted_by_attacker / (victim_loss[target_idx] * (1.0 + 1e-5) + 1e-8)),
        0.0,
    )
    meat_gain = meat_share * pred_eff
    energy = energy_post_bite + meat_gain
    predation_flow = predation_flow + jnp.sum(meat_share)
    heat_step = heat_step + jnp.sum(meat_share - meat_gain)
    eaten_struct = jnp.zeros((n_max,), dtype=jnp.float32).at[target_idx].add(meat_share)

    pred_total_gain = pred_gain + meat_gain
    predator_assim_step = jnp.sum(
        jnp.where(state.alive & (alpha > 0.65), pred_total_gain, 0.0)
    )
    predator_on_grazer_assim_step = jnp.sum(
        jnp.where(
            state.alive & has_target & (alpha > 0.65) & (alpha[target_idx] < 0.25),
            pred_total_gain,
            0.0,
        )
    )

    bite_hit = has_target & ((extracted_by_attacker + meat_share) > 1e-6)
    bite_target_id = jnp.where(bite_hit, state.agent_id[target_idx], jnp.int32(0))

    # Chemical defense poisoning (causal attribution separated from already-dying states)
    victim_toxin = jnp.where(
        (params.evolve_toxin == 1) & has_target,
        state.toxin_gene[target_idx],
        0.0,
    )
    raw_poison = jnp.maximum(0.0, params.toxin_damage_coeff) * victim_toxin * (extracted_by_attacker + meat_share)
    energy_before_poison = energy
    already_dying = state.alive & (killed_by_bite | starved_by_cost | (energy_before_poison <= 0.0))
    poison_reached_threshold = (
        state.alive
        & (params.evolve_toxin == 1)
        & (raw_poison > 0.0)
        & (raw_poison >= jnp.maximum(0.0, energy_before_poison))
    )
    actual_poison = jnp.where(
        state.alive,
        jnp.minimum(jnp.maximum(0.0, energy_before_poison), raw_poison),
        0.0,
    )
    killed_solely_by_poison = poison_reached_threshold & (~already_dying) & (actual_poison > 0.0)
    killed_overlap_poison = poison_reached_threshold & already_dying
    energy = energy_before_poison - actual_poison
    heat_step = heat_step + jnp.sum(actual_poison)

    # Record pre-death interaction events before slot clearing
    bite_hits_step = jnp.sum(bite_hit.astype(jnp.int32))
    poison_dmg_step = jnp.sum(actual_poison)
    poison_deaths_step = jnp.sum(killed_solely_by_poison.astype(jnp.int32))
    poison_deaths_overlap_step = jnp.sum(killed_overlap_poison.astype(jnp.int32))
    poison_threshold_hits_step = jnp.sum(poison_reached_threshold.astype(jnp.int32))

    # Strict internal energy cap with exact overflow heat dissipation
    e_cap = max_internal_energy(size, params)
    overflow = jnp.where(state.alive, jnp.maximum(0.0, energy - e_cap), 0.0)
    energy = energy - overflow
    heat_step = heat_step + jnp.sum(overflow)

    # 6. Death & Corpse Recycling (exact algebraic energy closure)
    dying = state.alive & (killed_by_bite | killed_solely_by_poison | starved_by_cost | (energy <= 0.0))
    alive_after_death = state.alive & (~dying)

    dead_pool = energy + (structural_energy(size, params) - eaten_struct)
    recycled = jnp.where(
        dying,
        params.corpse_recycle_ratio * jnp.maximum(0.0, dead_pool),
        0.0,
    )
    corpse_heat = jnp.where(dying, dead_pool - recycled, 0.0)
    r_after_corpse = r_after_graze.at[gy, gx].add(recycled)
    heat_step = heat_step + jnp.sum(corpse_heat)

    energy_after_death = jnp.where(alive_after_death, energy, 0.0)
    pos_after_death = jnp.where(alive_after_death[:, None], pos_next, state.pos)
    vel_after_death = jnp.where(alive_after_death[:, None], vel_next, 0.0)
    heading_after_death = jnp.where(alive_after_death, heading_next, 0.0)
    bite_target_after_death = jnp.where(alive_after_death, bite_target_id, jnp.int32(0))

    # 7. Asexual Reproduction + Gaussian Mutation (fair randomized rank pairing, zero collisions)
    (
        k_mut_body,
        k_jump,
        k_mut_neutral,
        k_mut_gate,
        k_mut_toxin,
        k_mut_mask,
        k_mut_brain,
        k_jitter,
        k_repro_parent,
        k_repro_slot,
        k_next,
    ) = jax.random.split(state.rng_key, 11)
    n_params = brain_weights_dim = state.brain_weights.shape[1]

    body_noise = jax.random.normal(k_mut_body, (n_max, 4), dtype=jnp.float32)
    is_jump = jax.random.bernoulli(k_jump, p=params.alpha_jump_prob, shape=(n_max,))
    alpha_std = jnp.where(is_jump, params.alpha_jump_std, params.mutation_std_body)
    child_size = jnp.where(
        params.freeze_size == 1,
        size,
        jnp.clip(
            size + body_noise[:, 0] * params.mutation_std_body,
            params.size_min,
            params.size_max,
        ),
    )
    child_alpha = jnp.clip(alpha + body_noise[:, 1] * alpha_std, 0.0, 1.0)
    child_repro = jnp.clip(
        repro_share + body_noise[:, 2] * params.mutation_std_body, 0.30, 0.65
    )
    child_hue = (hue + body_noise[:, 3] * params.mutation_std_hue) % 1.0
    child_neutral = (
        state.neutral_tag
        + jax.random.normal(k_mut_neutral, (n_max,), dtype=jnp.float32) * params.mutation_std_hue
    ) % 1.0
    child_gates = jnp.where(
        params.evolve_sensor_gates == 1,
        jnp.clip(
            state.sensor_gates
            + jax.random.normal(k_mut_gate, (n_max, 4), dtype=jnp.float32) * params.mutation_std_gate,
            0.0,
            1.0,
        ),
        state.sensor_gates,
    )
    child_toxin = jnp.where(
        params.evolve_toxin == 1,
        jnp.clip(
            state.toxin_gene
            + jax.random.normal(k_mut_toxin, (n_max,), dtype=jnp.float32) * params.mutation_std_toxin,
            0.0,
            1.0,
        ),
        state.toxin_gene,
    )
    child_body = jnp.stack([child_size, child_alpha, child_repro, child_hue], axis=-1)
    child_struct = structural_energy(child_size, params)

    ext_len = (shape.obs_dim - 3) * shape.hidden_dim
    base_rate = jnp.clip(jnp.float32(params.mutation_rate_brain), 0.0, 1.0)
    ext_rate = jnp.clip(jnp.float32(params.ext_input_mutation_rate), 0.0, 1.0)
    use_ext_override = jnp.float32(params.ext_input_mutation_rate) >= 0.0
    param_idx = jnp.arange(brain_weights_dim, dtype=jnp.int32)
    p_mut = jnp.where(
        use_ext_override & (param_idx < ext_len),
        ext_rate,
        base_rate,
    )
    mut_mask = jax.random.bernoulli(
        k_mut_mask, p=p_mut[None, :], shape=(n_max, brain_weights_dim)
    ).astype(jnp.float32)
    brain_noise = jax.random.normal(
        k_mut_brain, (n_max, n_params), dtype=jnp.float32
    ) * params.mutation_std_brain
    child_brain = jnp.where(
        params.freeze_brain == 1,
        state.brain_weights,
        state.brain_weights + mut_mask * brain_noise,
    )

    transfer_cand = repro_share * energy_after_death
    req_thresh = (
        repro_share * max_internal_energy(size, params)
        + child_struct
        + params.repro_min_margin
    )
    repro_mask = (
        alive_after_death
        & (energy_after_death >= req_thresh)
        & (transfer_cand > child_struct + 0.5)
        & (energy_after_death - transfer_cand > 0.5)
    )

    dead_mask = ~alive_after_death
    n_births = jnp.sum(repro_mask.astype(jnp.int32))
    n_dead = jnp.sum(dead_mask.astype(jnp.int32))
    n_actual = jnp.minimum(n_births, n_dead)

    parent_keys = jnp.where(
        repro_mask,
        jax.random.uniform(k_repro_parent, (n_max,), dtype=jnp.float32),
        jnp.float32(2.0),
    )
    slot_keys = jnp.where(
        dead_mask,
        jax.random.uniform(k_repro_slot, (n_max,), dtype=jnp.float32),
        jnp.float32(2.0),
    )
    parent_order = jnp.argsort(parent_keys)
    slot_order = jnp.argsort(slot_keys)
    repro_contention_step = (n_births > n_dead).astype(jnp.int32)
    rank = jnp.arange(n_max, dtype=jnp.int32)
    valid_pair = rank < n_actual

    # Deduct transfer from matched parents (each parent appears at most once in parent_order)
    parent_deduct = jnp.where(valid_pair, transfer_cand[parent_order], 0.0)
    energy_final = energy_after_death.at[parent_order].add(-parent_deduct)

    # Populate matched dead slots (each slot appears once in slot_order)
    jitter = jax.random.normal(k_jitter, (n_max, 2), dtype=jnp.float32) * 1.5
    child_pos = (pos_after_death[parent_order] + jitter) % w
    child_heading = jnp.arctan2(
        jnp.sin(heading_after_death[parent_order] + jnp.pi + jitter[:, 0] * 0.2),
        jnp.cos(heading_after_death[parent_order] + jnp.pi + jitter[:, 0] * 0.2),
    )
    child_energy = transfer_cand[parent_order] - child_struct[parent_order]

    alive_final = alive_after_death.at[slot_order].set(
        jnp.where(valid_pair, True, alive_after_death[slot_order])
    )
    agent_id_final = state.agent_id.at[slot_order].set(
        jnp.where(valid_pair, state.next_agent_id + rank, state.agent_id[slot_order])
    )
    parent_id_final = state.parent_id.at[slot_order].set(
        jnp.where(valid_pair, state.agent_id[parent_order], state.parent_id[slot_order])
    )
    birth_tick_final = state.birth_tick.at[slot_order].set(
        jnp.where(valid_pair, state.tick + 1, state.birth_tick[slot_order])
    )
    clade_id_final = state.clade_id.at[slot_order].set(
        jnp.where(valid_pair, state.clade_id[parent_order], state.clade_id[slot_order])
    )
    pos_final = pos_after_death.at[slot_order].set(
        jnp.where(valid_pair[:, None], child_pos, pos_after_death[slot_order])
    )
    vel_final = vel_after_death.at[slot_order].set(
        jnp.where(valid_pair[:, None], 0.0, vel_after_death[slot_order])
    )
    heading_final = heading_after_death.at[slot_order].set(
        jnp.where(valid_pair, child_heading, heading_after_death[slot_order])
    )
    energy_final = energy_final.at[slot_order].set(
        jnp.where(valid_pair, child_energy, energy_final[slot_order])
    )
    body_final = state.body_genes.at[slot_order].set(
        jnp.where(valid_pair[:, None], child_body[parent_order], state.body_genes[slot_order])
    )
    neutral_tag_final = state.neutral_tag.at[slot_order].set(
        jnp.where(valid_pair, child_neutral[parent_order], state.neutral_tag[slot_order])
    )
    gates_final = state.sensor_gates.at[slot_order].set(
        jnp.where(valid_pair[:, None], child_gates[parent_order], state.sensor_gates[slot_order])
    )
    toxin_final = state.toxin_gene.at[slot_order].set(
        jnp.where(valid_pair, child_toxin[parent_order], state.toxin_gene[slot_order])
    )
    brain_final = state.brain_weights.at[slot_order].set(
        jnp.where(valid_pair[:, None], child_brain[parent_order], state.brain_weights[slot_order])
    )
    hidden_final = hidden_next.at[slot_order].set(
        jnp.where(valid_pair[:, None], 0.0, hidden_next[slot_order])
    )
    actions_final = actions.at[slot_order].set(
        jnp.where(valid_pair[:, None], 0.0, actions[slot_order])
    )
    bite_target_final = bite_target_after_death.at[slot_order].set(
        jnp.where(valid_pair, jnp.int32(0), bite_target_after_death[slot_order])
    )

    # 8. Resource regeneration (solar inflow over drifting/seasonal carrying capacity)
    cap_t = _build_carrying_cap(shape, params, state.tick + 1)
    delta_r = jnp.maximum(
        0.0,
        params.resource_regen_rate
        * cap_t
        * (1.0 - r_after_corpse / (cap_t + 1e-8))
        * params.dt,
    )
    r_open = jnp.where(
        r_after_corpse < cap_t,
        jnp.minimum(cap_t, r_after_corpse + delta_r),
        r_after_corpse,
    )
    r_next = jnp.where(params.closed_box == 0, r_open, r_after_corpse)
    solar_step = jnp.sum(r_next - r_after_corpse)

    # 9. Chemical fields emission, diffusion, decay
    c1_emit = jnp.where(state.alive, emit_c1 * params.dt, 0.0)
    c2_emit = jnp.where(state.alive, emit_c2 * params.dt, 0.0)
    c1_dep = state.grid[1].at[gy, gx].add(c1_emit)
    c2_dep = state.grid[2].at[gy, gx].add(c2_emit)
    c1_next = _diffuse_decay(c1_dep, params.chem_diffusion, params.chem_decay)
    c2_next = _diffuse_decay(c2_dep, params.chem_diffusion, params.chem_decay)

    grid_next = jnp.stack([r_next, c1_next, c2_next], axis=0)

    cum_solar_next, cum_solar_comp_next = _kahan_add(
        state.cum_solar_in, state.cum_solar_comp, solar_step
    )
    cum_heat_next, cum_heat_comp_next = _kahan_add(
        state.cum_heat_out, state.cum_heat_comp, heat_step
    )

    next_state = WorldState(
        alive=alive_final,
        agent_id=agent_id_final,
        parent_id=parent_id_final,
        birth_tick=birth_tick_final,
        clade_id=clade_id_final,
        pos=pos_final,
        vel=vel_final,
        heading=heading_final,
        energy=energy_final,
        body_genes=body_final,
        neutral_tag=neutral_tag_final,
        sensor_gates=gates_final,
        toxin_gene=toxin_final,
        brain_weights=brain_final,
        hidden=hidden_final,
        last_actions=actions_final,
        last_bite_target_id=bite_target_final,
        grid=grid_next,
        carrying_cap=cap_t,
        tick=state.tick + jnp.int32(1),
        next_agent_id=state.next_agent_id + n_actual,
        cum_solar_in=cum_solar_next,
        cum_solar_comp=cum_solar_comp_next,
        cum_heat_out=cum_heat_next,
        cum_heat_comp=cum_heat_comp_next,
        initial_total_energy=state.initial_total_energy,
        rng_key=k_next,
    )

    total_e_now = compute_total_energy(next_state, params)
    energy_residual = total_e_now - next_state.initial_total_energy - cum_solar_next + cum_heat_next

    n_alive_start = jnp.maximum(1.0, jnp.sum(state.alive.astype(jnp.float32)))
    min_corpse_heat_step = jnp.min(jnp.where(dying, corpse_heat, jnp.float32(0.0)))
    stats = StepStats(
        pop=jnp.sum(alive_final.astype(jnp.int32)),
        graze_flow=graze_flow,
        predation_flow=predation_flow,
        births=n_actual,
        deaths=jnp.sum(dying.astype(jnp.int32)),
        mean_emit_c1=jnp.sum(c1_emit) / n_alive_start,
        mean_emit_c2=jnp.sum(c2_emit) / n_alive_start,
        energy_residual=energy_residual,
        bite_hits=bite_hits_step,
        poison_dmg=poison_dmg_step,
        poison_deaths=poison_deaths_step,
        repro_contention=repro_contention_step,
        min_cell_r=jnp.min(r_next),
        min_corpse_heat=min_corpse_heat_step,
        min_graze_flow=graze_flow,
        max_abs_step_residual=jnp.abs(energy_residual),
        poison_deaths_overlap=poison_deaths_overlap_step,
        poison_threshold_hits=poison_threshold_hits_step,
        predator_assim_flow=predator_assim_step,
        predator_on_grazer_assim=predator_on_grazer_assim_step,
    )
    return next_state, stats


@partial(jax.jit, static_argnames=("shape",))
def step_world(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
) -> tuple[WorldState, StepStats]:
    """Execute one pure-JAX physical, metabolic, ecological, and evolutionary tick."""
    return _step_world_core(state, params, shape)


@partial(jax.jit, static_argnames=("shape", "force_memoryless"))
def step_world_with_obs_override(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    obs_replace_vals: jnp.ndarray,
    obs_replace_mask: jnp.ndarray,
    force_memoryless: int = 0,
) -> tuple[WorldState, StepStats]:
    """Advance physics identically to step_world while intervening strictly on brain observation/hidden inputs."""
    return _step_world_core(
        state,
        params,
        shape,
        obs_replace_vals=obs_replace_vals,
        obs_replace_mask=obs_replace_mask,
        force_memoryless=force_memoryless,
    )


@partial(jax.jit, static_argnames=("shape", "n_steps"))
def run_chunk(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    n_steps: int,
) -> tuple[WorldState, StepStats]:
    """Run n_steps purely on device via lax.scan."""

    def _scan_body(carry: WorldState, _unused: None) -> tuple[WorldState, StepStats]:
        return step_world(carry, params, shape)

    return jax.lax.scan(_scan_body, state, xs=None, length=n_steps)
