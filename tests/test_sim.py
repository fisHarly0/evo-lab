"""Physics, conservation, determinism, slot safety, and ablation tests."""

import jax
import jax.numpy as jnp
import numpy as np

from evo_lab.analysis.metrics import compute_ashmans_d, compute_bimodality, compute_metrics
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import max_internal_energy
from evo_lab.sim.world import build_observations, init_world, run_chunk, step_world


def test_energy_conservation_closed_box() -> None:
    # Full 64x64 closed-box relative residual
    shape = WorldShape(max_agents=256, grid_size=64, world_size=256.0)
    params = make_preset("closed_box")
    state = init_world(shape, params, seed=7, init_pop=64)
    state_end, chunk_stats = run_chunk(state, params, shape, 300)
    metrics = compute_metrics(state_end, chunk_stats, params, shape.world_size)
    assert abs(metrics["rel_energy_residual"]) < 1e-6

    # Small-scale algebraic exactness check (E_total ~ 200)
    small_shape = WorldShape(max_agents=64, grid_size=8, world_size=64.0)
    small_params = params._replace(resource_carrying_cap=1.0)
    small_state = init_world(small_shape, small_params, seed=11, init_pop=16)
    small_end, small_stats = run_chunk(small_state, small_params, small_shape, 200)
    small_metrics = compute_metrics(small_end, small_stats, small_params, small_shape.world_size)
    assert abs(small_metrics["energy_residual"]) < 1e-3
    assert abs(small_metrics["rel_energy_residual"]) < 1e-5


def test_energy_conservation_open_active() -> None:
    shape = WorldShape(max_agents=256, grid_size=64, world_size=256.0)
    params = make_preset("smoke")
    state = init_world(shape, params, seed=13, init_pop=64)

    total_births = 0
    total_graze = 0.0
    total_pred = 0.0
    for _ in range(8):
        state, chunk_stats = run_chunk(state, params, shape, 50)
        total_births += int(np.sum(np.asarray(chunk_stats.births)))
        total_graze += float(np.sum(np.asarray(chunk_stats.graze_flow)))
        total_pred += float(np.sum(np.asarray(chunk_stats.predation_flow)))

    metrics = compute_metrics(state, chunk_stats, params, shape.world_size)
    assert abs(metrics["rel_energy_residual"]) < 1e-5
    assert total_births > 0
    assert total_graze > 0.0
    assert total_pred > 0.0


def test_determinism() -> None:
    shape = WorldShape(max_agents=128, grid_size=32, world_size=128.0)
    params = make_preset("exp1a")
    s1, _ = run_chunk(init_world(shape, params, seed=99, init_pop=48), params, shape, 100)
    s2, _ = run_chunk(init_world(shape, params, seed=99, init_pop=48), params, shape, 100)

    np.testing.assert_array_equal(np.asarray(s1.alive), np.asarray(s2.alive))
    np.testing.assert_array_equal(np.asarray(s1.pos), np.asarray(s2.pos))
    np.testing.assert_array_equal(np.asarray(s1.energy), np.asarray(s2.energy))
    np.testing.assert_array_equal(np.asarray(s1.body_genes), np.asarray(s2.body_genes))
    np.testing.assert_array_equal(np.asarray(s1.grid), np.asarray(s2.grid))


def test_reproduction_slot_safety() -> None:
    shape = WorldShape(max_agents=128, grid_size=32, world_size=128.0)
    params = make_preset("smoke")
    state = init_world(shape, params, seed=5, init_pop=100)

    # Give all 100 alive agents abundant energy so all 100 qualify to reproduce into 28 free slots
    orig_ids = set(np.asarray(state.agent_id[:100], dtype=np.int32).tolist())
    high_energy = jnp.where(state.alive, 45.0, 0.0).astype(jnp.float32)
    state = state._replace(energy=high_energy)

    next_state, stats = step_world(state, params, shape)
    assert int(stats.births) == 28
    assert int(stats.pop) == 128
    assert not bool(np.isnan(np.asarray(next_state.energy)).any())
    assert not bool(np.isnan(np.asarray(next_state.pos)).any())

    final_ids = set(np.asarray(next_state.agent_id[next_state.alive], dtype=np.int32).tolist())
    assert orig_ids.issubset(final_ids)
    assert len(final_ids) == 128


def test_ablation_null_control() -> None:
    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    treat_params = make_preset("exp1b_treat")
    null_params = make_preset("exp1b_null")

    base_state = init_world(shape, treat_params, seed=21, init_pop=16)
    # Inject strong C1 and C2 fields
    c_fill = jnp.full((32, 32), 5.0, dtype=jnp.float32)
    grid_with_chem = base_state.grid.at[1].set(c_fill).at[2].set(c_fill * 0.5)
    state_with_chem = base_state._replace(grid=grid_with_chem)

    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 100.0, dtype=jnp.float32)
    cos_rel = jnp.zeros((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)

    obs_treat = np.asarray(build_observations(state_with_chem, treat_params, shape, dx, dy, dist, cos_rel, sin_rel))
    obs_null = np.asarray(build_observations(state_with_chem, null_params, shape, dx, dy, dist, cos_rel, sin_rel))

    assert np.mean(np.abs(obs_treat[:16, 3:9])) > 0.2
    np.testing.assert_allclose(obs_null[:, 3:9], 0.0, atol=1e-7)

    # Emission still deducts identical metabolic cost under exp1b_null
    assert treat_params.emit_cost_coeff == null_params.emit_cost_coeff
    s_t1, _ = step_world(state_with_chem, treat_params, shape)
    s_n1, _ = step_world(state_with_chem, null_params, shape)
    assert float(s_n1.cum_heat_out) > 0.0
    assert float(s_t1.cum_heat_out) > 0.0


def test_energy_cap_and_senescence() -> None:
    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    params = make_preset("smoke")._replace(senescence_onset=150.0, senescence_scale=100.0)
    state = init_world(shape, params, seed=29, init_pop=32)

    total_deaths = 0
    total_births = 0
    for _ in range(16):
        state, chunk_stats = run_chunk(state, params, shape, 50)
        total_deaths += int(np.sum(np.asarray(chunk_stats.deaths)))
        total_births += int(np.sum(np.asarray(chunk_stats.births)))

    alive = np.asarray(state.alive, dtype=bool)
    assert int(np.sum(alive)) > 0
    assert total_deaths > 0
    assert total_births > 0

    energy_alive = np.asarray(state.energy, dtype=np.float32)[alive]
    size_alive = np.asarray(state.body_genes, dtype=np.float32)[alive, 0]
    e_cap = np.asarray(max_internal_energy(size_alive, params), dtype=np.float32)
    assert bool(np.all(energy_alive <= e_cap + 1e-4))

    metrics = compute_metrics(state, chunk_stats, params, shape.world_size)
    assert abs(metrics["rel_energy_residual"]) < 1e-5


def test_ashmans_d_unimodal_vs_bimodal() -> None:
    rng = np.random.default_rng(123)
    unimodal_narrow = np.clip(rng.normal(0.05, 0.02, size=500), 0.0, 1.0)
    assert compute_ashmans_d(unimodal_narrow) == 0.0

    unimodal_broad = np.clip(rng.normal(0.5, 0.15, size=500), 0.0, 1.0)
    assert compute_ashmans_d(unimodal_broad) == 0.0

    bimodal = np.concatenate([
        np.clip(rng.normal(0.10, 0.05, size=250), 0.0, 1.0),
        np.clip(rng.normal(0.80, 0.05, size=250), 0.0, 1.0),
    ])
    d_bi, gap_bi = compute_bimodality(bimodal)
    assert d_bi > 2.5
    assert gap_bi > 0.5


def test_hue_inheritance_and_vision() -> None:
    shape = WorldShape(max_agents=8, grid_size=16, world_size=128.0)
    params = make_preset("smoke")
    state = init_world(shape, params, seed=31, init_pop=3)

    # Place agent 0 at (50, 50) facing +x (heading=0); agent 1 (same hue=0.35) & agent 2 (opposite hue=0.85) ahead
    pos = state.pos.at[0].set(jnp.array([50.0, 50.0])).at[1].set(jnp.array([62.0, 50.0])).at[2].set(jnp.array([65.0, 56.0]))
    heading = state.heading.at[0].set(0.0)
    body = state.body_genes.at[0, 3].set(0.35).at[1, 3].set(0.35).at[2, 3].set(0.85)
    test_state = state._replace(pos=pos, heading=heading, body_genes=body)

    dx = test_state.pos[None, :, 0] - test_state.pos[:, None, 0]
    dy = test_state.pos[None, :, 1] - test_state.pos[:, None, 1]
    dist = jnp.sqrt(jnp.maximum(dx * dx + dy * dy, 1e-8))
    fwd_x = jnp.cos(test_state.heading)
    fwd_y = jnp.sin(test_state.heading)
    cos_rel = (dx * fwd_x[:, None] + dy * fwd_y[:, None]) / dist
    sin_rel = (-dx * fwd_y[:, None] + dy * fwd_x[:, None]) / dist

    obs = np.asarray(build_observations(test_state, params, shape, dx, dy, dist, cos_rel, sin_rel))
    # Center sector: obs[0, 9..12] -> [inv_d, rel_sz, same_color, other_hue_cos]
    assert obs[0, 11] > 0.99  # agent 1 has identical hue -> cos(0) = +1.0
    # Left sector (+21.8 deg? Wait: 65-50=15, 56-50=6 -> atan2(6,15)=21.8 deg < 30 deg, so place agent 2 at +45 deg!)
    pos2 = pos.at[2].set(jnp.array([60.0, 60.0]))
    dx2 = pos2[None, :, 0] - pos2[:, None, 0]
    dy2 = pos2[None, :, 1] - pos2[:, None, 1]
    dist2 = jnp.sqrt(jnp.maximum(dx2 * dx2 + dy2 * dy2, 1e-8))
    cos_rel2 = (dx2 * fwd_x[:, None] + dy2 * fwd_y[:, None]) / dist2
    sin_rel2 = (-dx2 * fwd_y[:, None] + dy2 * fwd_x[:, None]) / dist2
    obs2 = np.asarray(build_observations(test_state._replace(pos=pos2), params, shape, dx2, dy2, dist2, cos_rel2, sin_rel2))
    # Left sector: obs[0, 13..16] -> [inv_d, rel_sz, same_color, other_hue_cos]
    assert obs2[0, 15] < -0.99  # agent 2 has +0.5 opposite hue -> cos(pi) = -1.0

    # Verify hue mutation stays wrapped in [0, 1)
    high_e = jnp.where(state.alive, 45.0, 0.0).astype(jnp.float32)
    s_rep, _ = step_world(state._replace(energy=high_e, body_genes=body.at[0, 3].set(0.99)), params, shape)
    hues = np.asarray(s_rep.body_genes[s_rep.alive, 3])
    assert bool(np.all((hues >= 0.0) & (hues < 1.0)))


def test_drifting_oasis_conservation() -> None:
    shape = WorldShape(max_agents=128, grid_size=32, world_size=128.0)
    params = make_preset("smoke")._replace(
        oasis_drift_period=400.0,
        oasis_season_period=200.0,
        oasis_season_amp=0.30,
    )
    s0 = init_world(shape, params, seed=37, init_pop=48)
    cap0 = np.asarray(s0.carrying_cap)

    s1, stats = run_chunk(s0, params, shape, 200)
    cap1 = np.asarray(s1.carrying_cap)
    assert float(np.max(np.abs(cap1 - cap0))) > 0.5

    metrics = compute_metrics(s1, stats, params, shape.world_size)
    assert abs(metrics["rel_energy_residual"]) < 1e-5


def test_lethal_predation_meat_conservation() -> None:
    from evo_lab.sim.brain import brain_param_count

    shape = WorldShape(max_agents=8, grid_size=16, world_size=128.0)
    params = make_preset("closed_box")
    s0 = init_world(shape, params, seed=41, init_pop=2)

    # Agent 0: big predator at (50, 50) facing +x with bite bias = +5.0; Agent 1: low-energy prey at (52, 50)
    n_params = brain_param_count(shape.obs_dim, shape.hidden_dim, shape.act_dim)
    w = np.zeros((shape.max_agents, n_params), dtype=np.float32)
    w[0, n_params - shape.act_dim + 2] = 5.0  # b_out[2] -> strong bite

    pos = s0.pos.at[0].set(jnp.array([50.0, 50.0])).at[1].set(jnp.array([52.0, 50.0]))
    heading = s0.heading.at[0].set(0.0).at[1].set(0.0)
    body = s0.body_genes.at[0, 0].set(3.0).at[0, 1].set(0.95).at[1, 0].set(2.0).at[1, 1].set(0.05)
    energy = s0.energy.at[0].set(10.0).at[1].set(0.5)
    # Recompute exact initial_total_energy after custom setup
    from evo_lab.sim.world import compute_total_energy

    s_custom = s0._replace(
        pos=pos,
        heading=heading,
        body_genes=body,
        energy=energy,
        brain_weights=jnp.asarray(w),
    )
    s_custom = s_custom._replace(initial_total_energy=compute_total_energy(s_custom, params))

    s1, stats = step_world(s_custom, params, shape)
    assert int(stats.deaths) == 1
    assert int(stats.pop) == 1
    assert float(stats.predation_flow) > 5.0  # drained internal + 0.75 * struct(2.0)=9.0 meat!
    metrics = compute_metrics(s1, stats, params, shape.world_size)
    assert abs(metrics["rel_energy_residual"]) < 1e-6


def test_neutral_tag_and_ablation_switches() -> None:
    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    params = make_preset("exp1a")
    s0 = init_world(shape, params, seed=55, init_pop=12)

    # Changing neutral_tag must yield bit-identical observations
    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 12.0, dtype=jnp.float32)
    cos_rel = jnp.ones((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)

    s_alt = s0._replace(neutral_tag=jnp.linspace(0.0, 0.99, n, dtype=jnp.float32))
    obs0 = np.asarray(build_observations(s0, params, shape, dx, dy, dist, cos_rel, sin_rel))
    obs1 = np.asarray(build_observations(s_alt, params, shape, dx, dy, dist, cos_rel, sin_rel))
    np.testing.assert_array_equal(obs0, obs1)

    # Hue channel sub-switches
    p_same_only = params._replace(hue_abs_scale=0.0)
    p_abs_only = params._replace(hue_same_scale=0.0)
    obs_same = np.asarray(build_observations(s0, p_same_only, shape, dx, dy, dist, cos_rel, sin_rel))
    obs_abs = np.asarray(build_observations(s0, p_abs_only, shape, dx, dy, dist, cos_rel, sin_rel))
    np.testing.assert_allclose(obs_same[:12, 12], 0.0, atol=1e-7)  # other_hue_cos zeroed
    np.testing.assert_allclose(obs_abs[:12, 11], 0.0, atol=1e-7)   # same_color zeroed

    # freeze_size and freeze_brain preserve size=2.0 and parent weights across births, while neutral_tag diverges
    from evo_lab.sim.world import compute_total_energy

    high_e = jnp.where(s0.alive, 45.0, 0.0).astype(jnp.float32)
    s0_he = s0._replace(energy=high_e)
    s0_he = s0_he._replace(initial_total_energy=compute_total_energy(s0_he, params))
    parent_w_set = {tuple(np.asarray(s0.brain_weights[i]).tolist()) for i in range(12)}
    p_frozen = params._replace(freeze_size=1, freeze_brain=1, bite_size_exp=1.0)
    s_rep, st_rep = step_world(s0_he, p_frozen, shape)
    assert int(st_rep.births) > 0
    alive_idx = np.flatnonzero(np.asarray(s_rep.alive, dtype=bool))
    np.testing.assert_allclose(np.asarray(s_rep.body_genes)[alive_idx, 0], 2.0, atol=1e-7)
    for idx in alive_idx:
        assert tuple(np.asarray(s_rep.brain_weights[idx]).tolist()) in parent_w_set
    ntags = np.asarray(s_rep.neutral_tag)[alive_idx]
    assert bool(np.all((ntags >= 0.0) & (ntags < 1.0)))
    assert float(np.std(ntags)) > 1e-4

    m = compute_metrics(s_rep, st_rep, p_frozen, shape.world_size)
    assert abs(m["rel_energy_residual"]) < 1e-5
    assert "neutral_hue_diversity" in m
    assert "neutral_hue_alpha_corr" in m


def test_cannibalism_blind_and_memoryless_switches() -> None:
    from evo_lab.sim.brain import brain_param_count
    from evo_lab.sim.world import compute_total_energy

    shape = WorldShape(max_agents=8, grid_size=16, world_size=128.0)
    params = make_preset("closed_box")
    s0 = init_world(shape, params, seed=61, init_pop=3)

    n_params = brain_param_count(shape.obs_dim, shape.hidden_dim, shape.act_dim)
    w = np.zeros((shape.max_agents, n_params), dtype=np.float32)
    w[0, n_params - shape.act_dim + 2] = 5.0  # predator 0 bites strongly
    # Set nonzero W_out so nonzero hidden state actually affects actions unless memoryless_brain=1
    w_out_offset = shape.obs_dim * shape.hidden_dim + shape.hidden_dim * shape.hidden_dim + 2 * shape.hidden_dim
    w[0, w_out_offset + 1] = 3.0  # h0 -> turn

    # Place predator 0 facing predator 1 (at 52,50) AND grazer 2 (at 53.5,50)
    pos = s0.pos.at[0].set(jnp.array([50.0, 50.0])).at[1].set(jnp.array([52.0, 50.0])).at[2].set(jnp.array([53.5, 50.0]))
    heading = s0.heading.at[0].set(0.0)
    body = (
        s0.body_genes.at[0, 0].set(3.0).at[0, 1].set(0.95)
        .at[1, 0].set(2.5).at[1, 1].set(0.90)
        .at[2, 0].set(1.5).at[2, 1].set(0.05)
    )
    energy = s0.energy.at[0].set(10.0).at[1].set(0.5).at[2].set(0.5)
    hidden = s0.hidden.at[0].set(jnp.ones((shape.hidden_dim,), dtype=jnp.float32) * 0.8)
    s_custom = s0._replace(pos=pos, heading=heading, body_genes=body, energy=energy, brain_weights=jnp.asarray(w), hidden=hidden)
    s_custom = s_custom._replace(initial_total_energy=compute_total_energy(s_custom, params))

    # 1. With disable_cannibalism=1, predator 0 skips predator 1 and lethally bites grazer 2 instead!
    p_nocann = params._replace(disable_cannibalism=1)
    s1, st1 = step_world(s_custom, p_nocann, shape)
    assert bool(s1.alive[1]) is True
    assert bool(s1.alive[2]) is False
    assert float(st1.predation_flow) > 1.0
    m_pre = compute_metrics(s_custom, st1, p_nocann, shape.world_size)
    assert 0.0 <= m_pre["hue_species_dist"] <= 0.5
    assert 0.0 <= m_pre["neu_species_dist"] <= 0.5
    m1 = compute_metrics(s1, st1, p_nocann, shape.world_size)
    assert abs(m1["rel_energy_residual"]) < 1e-5
    assert m1["hue_species_dist"] == -1.0  # grazer 2 died so only predators remain

    # 2. sensor_blind=1 zeroes obs[:, :21] while leaving proprioception intact
    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 10.0, dtype=jnp.float32)
    cos_rel = jnp.ones((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)
    obs_blind = np.asarray(build_observations(s_custom, params._replace(sensor_blind=1), shape, dx, dy, dist, cos_rel, sin_rel))
    np.testing.assert_allclose(obs_blind[:, :21], 0.0, atol=1e-7)
    assert float(obs_blind[0, 23]) == 1.0

    # 3. memoryless_brain=1 makes step actions invariant to nonzero hidden state (unlike memoryless_brain=0)
    p_memless = params._replace(memoryless_brain=1)
    s_zero_h = s_custom._replace(hidden=jnp.zeros_like(s_custom.hidden))
    s_full_a, _ = step_world(s_custom, params, shape)
    s_full_b, _ = step_world(s_zero_h, params, shape)
    assert not np.allclose(np.asarray(s_full_a.last_actions[0]), np.asarray(s_full_b.last_actions[0]))

    s_a, _ = step_world(s_custom, p_memless, shape)
    s_b, _ = step_world(s_zero_h, p_memless, shape)
    np.testing.assert_allclose(np.asarray(s_a.last_actions), np.asarray(s_b.last_actions), atol=1e-7)


def test_oasis_sharpness_and_sensor_span_conservation() -> None:
    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    params = make_preset("exp1a")._replace(
        oasis_sharpness=8.0,
        oasis_desert_floor=0.002,
        sensor_dist_add=14.0,
        vision_radius=64.0,
        move_cost_coeff=0.08,
    )
    s0 = init_world(shape, params, seed=73, init_pop=32)
    s1, stats = run_chunk(s0, params, shape, 100)
    m = compute_metrics(s1, stats, params, shape.world_size)
    assert abs(m["rel_energy_residual"]) < 1e-5
    assert float(np.max(s1.carrying_cap)) > 5.0 * float(np.min(s1.carrying_cap))


def test_obs_channel_mask_and_zero_desert_clamp() -> None:
    from evo_lab.sim.world import build_observations

    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    p0 = make_preset("exp1a")._replace(
        desert_zero_clamp=0.0,
        oasis_desert_floor=0.0,
        oasis_sharpness=6.0,
    )
    s0 = init_world(shape, p0, seed=79, init_pop=32)
    assert float(np.min(s0.carrying_cap)) < 1e-3
    assert float(np.max(s0.carrying_cap)) > 1.0
    s1, stats = run_chunk(s0, p0, shape, 100)
    m = compute_metrics(s1, stats, p0, shape.world_size)
    assert abs(m["rel_energy_residual"]) < 1e-5

    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 10.0, dtype=jnp.float32)
    cos_rel = jnp.ones((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)
    alive = np.asarray(s1.alive)
    for mask_id, zero_slice in [(1, slice(3, 21)), (2, slice(0, 9)), (3, slice(1, 21))]:
        pm = p0._replace(obs_channel_mask=mask_id)
        obs = np.asarray(build_observations(s1, pm, shape, dx, dy, dist, cos_rel, sin_rel))
        assert float(np.max(np.abs(obs[alive, zero_slice]))) == 0.0
    obs_vis = np.asarray(
        build_observations(s1, p0._replace(obs_channel_mask=2), shape, dx, dy, dist, cos_rel, sin_rel)
    )
    assert float(np.max(np.abs(obs_vis[alive, 9:21]))) > 0.0
    obs_ortho = np.asarray(
        build_observations(s1, p0._replace(obs_channel_mask=3), shape, dx, dy, dist, cos_rel, sin_rel)
    )
    assert float(np.max(np.abs(obs_ortho[alive, 0]))) > 0.0

    from evo_lab.analysis.cic import evaluate_cic

    cic_masked = evaluate_cic(s1, p0._replace(obs_channel_mask=3), shape, n_trials=16, horizon=10)
    assert cic_masked["valid"] is True
    assert float(cic_masked["cic_l2_c1"]) == 0.0
    assert float(cic_masked["cic_l2_c2"]) == 0.0


def test_evolvable_sensor_gates_and_metabolic_cost() -> None:
    from evo_lab.analysis.cic import evaluate_cic
    from evo_lab.sim.world import build_observations

    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    pg = make_preset("exp1a")._replace(
        evolve_sensor_gates=1,
        init_sensor_gate=0.8,
        mutation_std_gate=0.08,
        sense_cost_coeff=0.002,
    )
    s0 = init_world(shape, pg, seed=83, init_pop=32)
    np.testing.assert_allclose(np.asarray(s0.sensor_gates), 0.8, atol=1e-6)
    s1, stats = run_chunk(s0, pg, shape, 100)
    m = compute_metrics(s1, stats, pg, shape.world_size)
    assert abs(m["rel_energy_residual"]) < 1e-5
    gates_alive = np.asarray(s1.sensor_gates)[np.asarray(s1.alive)]
    assert float(np.min(gates_alive)) >= 0.0 and float(np.max(gates_alive)) <= 1.0
    assert 0.0 <= m["gate_ortho_mean"] <= 1.0

    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 10.0, dtype=jnp.float32)
    cos_rel = jnp.ones((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)
    alive = np.asarray(s1.alive)

    s_zero_g = s1._replace(sensor_gates=jnp.zeros((n, 4), dtype=jnp.float32))
    obs_z = np.asarray(build_observations(s_zero_g, pg, shape, dx, dy, dist, cos_rel, sin_rel))
    assert float(np.max(np.abs(obs_z[alive, :21]))) == 0.0
    cic_z = evaluate_cic(s_zero_g, pg, shape, n_trials=16, horizon=10)
    assert cic_z["valid"] is True
    assert float(cic_z["cic_l2_c1"]) == 0.0 and float(cic_z["cic_l2_c2"]) == 0.0

    ortho_g = jnp.broadcast_to(jnp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32), (n, 4))
    obs_o = np.asarray(
        build_observations(s1._replace(sensor_gates=ortho_g), pg, shape, dx, dy, dist, cos_rel, sin_rel)
    )
    assert float(np.max(np.abs(obs_o[alive, 1:21]))) == 0.0
    assert float(np.max(np.abs(obs_o[alive, 0]))) > 0.0


def test_deadzone_silencing_and_toxin_energy_conservation() -> None:
    from evo_lab.analysis.cic import evaluate_cic
    from evo_lab.sim.state import effective_sensor_gates
    from evo_lab.sim.world import build_observations, step_world

    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    pdz = make_preset("exp1a")._replace(
        evolve_sensor_gates=1,
        init_sensor_gate=0.8,
        sensor_gate_deadzone=0.35,
        sense_cost_coeff=0.002,
    )
    s0 = init_world(shape, pdz, seed=91, init_pop=32)
    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 10.0, dtype=jnp.float32)
    cos_rel = jnp.ones((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)
    alive = np.asarray(s0.alive)

    # Gate <= deadzone silences observations, CIC, metrics, and sensing cost identically to 0.0
    s_dz = s0._replace(sensor_gates=jnp.full((n, 4), 0.34, dtype=jnp.float32))
    s_zero = s0._replace(sensor_gates=jnp.zeros((n, 4), dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(effective_sensor_gates(s_dz.sensor_gates, pdz)), 0.0, atol=1e-6)
    obs_dz = np.asarray(build_observations(s_dz, pdz, shape, dx, dy, dist, cos_rel, sin_rel))
    assert float(np.max(np.abs(obs_dz[alive, :21]))) == 0.0
    cic_dz = evaluate_cic(s_dz, pdz, shape, n_trials=16, horizon=10)
    assert cic_dz["valid"] is True
    assert float(cic_dz["cic_l2_c1"]) == 0.0 and float(cic_dz["cic_l2_c2"]) == 0.0

    _, st_0 = run_chunk(s0, pdz, shape, 1)
    m_dz = compute_metrics(s_dz, st_0, pdz, shape.world_size)
    assert m_dz["gate_vis_mean"] == 0.0
    assert m_dz["frac_ortho_silent"] == 1.0 and m_dz["frac_vis_silent"] == 1.0

    # Zero vs sub-deadzone single step spends identical metabolic energy
    s_dz_1, _ = step_world(s_dz, pdz, shape)
    s_zero_1, _ = step_world(s_zero, pdz, shape)
    np.testing.assert_allclose(np.asarray(s_dz_1.energy), np.asarray(s_zero_1.energy), atol=1e-6)

    # Rescaled linear activation above deadzone: (0.675 - 0.35) / 0.65 == 0.5
    eff_mid = np.asarray(effective_sensor_gates(jnp.full((n, 4), 0.675, dtype=jnp.float32), pdz))
    np.testing.assert_allclose(eff_mid, 0.5, atol=1e-5)

    # Toxin evolution & poisoning maintain exact energy conservation
    ptox = make_preset("exp1a")._replace(
        evolve_toxin=1,
        init_toxin=0.5,
        mutation_std_toxin=0.06,
        toxin_cost_coeff=0.012,
        toxin_damage_coeff=2.5,
    )
    st0 = init_world(shape, ptox, seed=92, init_pop=48)
    st1, stats_tox = run_chunk(st0, ptox, shape, 150)
    m_tox = compute_metrics(st1, stats_tox, ptox, shape.world_size)
    assert abs(m_tox["rel_energy_residual"]) < 1e-5
    tox_alive = np.asarray(st1.toxin_gene)[np.asarray(st1.alive)]
    assert float(np.min(tox_alive)) >= 0.0 and float(np.max(tox_alive)) <= 1.0
    assert 0.0 <= m_tox["toxin_mean"] <= 1.0

    # Direct predator bite against toxic prey inflicts extra energy loss while conserving energy
    s_pair = init_world(shape, ptox, seed=93, init_pop=2)
    pair_alive = jnp.zeros((n,), dtype=jnp.bool_).at[:2].set(True)
    pair_pos = jnp.zeros((n, 2), dtype=jnp.float32).at[0].set(jnp.array([64.0, 64.0])).at[1].set(jnp.array([65.5, 64.0]))
    pair_hd = jnp.zeros((n,), dtype=jnp.float32)
    pair_body = s_pair.body_genes.at[0].set(jnp.array([3.5, 0.95, 0.40, 0.1])).at[1].set(jnp.array([2.0, 0.05, 0.40, 0.5]))
    pair_e = jnp.zeros((n,), dtype=jnp.float32).at[0].set(4.0).at[1].set(40.0)
    pair_tox = jnp.zeros((n,), dtype=jnp.float32).at[0].set(0.0).at[1].set(1.0)
    # Bias output[2] (bite) strongly positive via brain weights tail slice
    w_shape = s_pair.brain_weights.shape[1]
    pair_w = jnp.zeros((n, w_shape), dtype=jnp.float32).at[0, -10:].set(5.0)
    from evo_lab.sim.world import compute_total_energy

    s_pair = s_pair._replace(
        alive=pair_alive,
        pos=pair_pos,
        heading=pair_hd,
        body_genes=pair_body,
        energy=pair_e,
        toxin_gene=pair_tox,
        brain_weights=pair_w,
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
    )
    s_pair = s_pair._replace(initial_total_energy=compute_total_energy(s_pair, ptox))
    s_poisoned, stats_p = step_world(s_pair, ptox, shape)
    s_unpoisoned, stats_u = step_world(s_pair, ptox._replace(toxin_damage_coeff=0.0), shape)
    init_e = max(1e-6, float(s_pair.initial_total_energy))
    assert abs(float(stats_p.energy_residual)) / init_e < 1e-5
    assert abs(float(stats_u.energy_residual)) / init_e < 1e-5
    assert float(s_poisoned.energy[0]) < float(s_unpoisoned.energy[0])


