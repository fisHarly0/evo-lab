"""Cycle 28B causal interoception intervention engine (Level-1 open-loop + Level-2 closed-loop).

Tests whether blind controllers use internal energy feedback (obs[21]) for adaptive
foraging, whether underfoot resource sensing (obs[0]) substitutes for that reliance,
and separates spatial ARS (H1) from aspatial metabolic pacing (H2), speed/memory (H3),
and open-vs-closed-loop decoupling (H4).
"""

from __future__ import annotations

from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evo_lab.analysis.diagnostics import _make_base_obs, _probe_batch_actions
from evo_lab.analysis.experiment_utils import (
    bake_effective_sensory_weights,
    build_shuffled_mixed_state,
    check_physical_invariants,
    compute_state_rel_energy_residual,
    sample_trophic_pool,
)
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import StepStats, WorldState, max_internal_energy
from evo_lab.sim.world import _build_carrying_cap, _step_world_core, compute_total_energy

MODE_IDS: dict[str, int] = {
    "real": 0,
    "sham": 1,
    "donor_replay": 2,
    "constant_mean_e": 3,
    "delayed_e": 4,
    "sign_inverted_e": 5,
    "speed_replay": 6,
    "memoryless": 7,
}


def make_28b_duel_params(base_params: SimParams) -> SimParams:
    """Neutral physics parameters for baked-weight 28B closed-loop rollouts."""
    return base_params._replace(
        evolve_sensor_gates=0,
        obs_channel_mask=0,
        sensor_blind=0,
        obs_scale_ortho=1.0,
        obs_scale_grad=1.0,
        obs_scale_chem=1.0,
        obs_scale_vis=1.0,
        freeze_brain=1,
        mutation_std_gate=0.0,
        sense_cost_coeff=0.0,
        memoryless_brain=0,
    )


def make_flat_world_params(pb_patchy: SimParams, shape: WorldShape) -> tuple[SimParams, float]:
    """Construct spatially uniform world matching exact patchy spatial mean carrying capacity."""
    mean_cap = float(np.mean(np.asarray(_build_carrying_cap(shape, pb_patchy, 0), dtype=np.float64)))
    pb_flat = pb_patchy._replace(
        oasis_sharpness=0.0,
        habitat_heterogeneity=0.0,
        oasis_desert_floor=float(mean_cap / max(1e-6, float(pb_patchy.resource_carrying_cap))),
        oasis_drift_period=0.0,
    )
    return pb_flat, mean_cap


def build_single_species_initial_state(
    src_state: WorldState,
    src_params: SimParams,
    target_params: SimParams,
    shape: WorldShape,
    n_founders: int,
    sample_seed: int,
    perm_seed: int,
    world_seed: int,
    override_weights_fn: Any = None,
) -> tuple[WorldState, dict[str, Any]]:
    """Sample grazer cohort once, bake sensory multipliers, and build initial WorldState."""
    rng = np.random.default_rng(int(sample_seed))
    pool = np.flatnonzero(
        np.asarray(src_state.alive, dtype=bool)
        & (np.asarray(src_state.body_genes, dtype=np.float32)[:, 1] < 0.25)
    )
    if pool.size < 2:
        return src_state, {"ok": False, "reason": "insufficient_grazer_pool", "pool_size": int(pool.size)}
    samp = sample_trophic_pool(src_state, "grazer", int(n_founders), rng, min_pool=2)
    idx = samp["indices"]
    w_baked = bake_effective_sensory_weights(
        np.asarray(src_state.brain_weights, dtype=np.float32)[idx],
        np.asarray(src_state.sensor_gates, dtype=np.float32)[idx],
        src_params,
        obs_dim=shape.obs_dim,
        hidden_dim=shape.hidden_dim,
    )
    if override_weights_fn is not None:
        w_baked = override_weights_fn(w_baked)

    coh = {"clade_label": 1, "state": src_state, "indices": idx, "gate_override": 1.0, "weights_override": w_baked}
    st = build_shuffled_mixed_state(
        cohorts=[coh],
        params=target_params,
        shape=shape,
        seed=int(sample_seed),
        perm_seed=int(perm_seed),
        world_seed=int(world_seed),
    )
    return st, {
        "ok": True,
        "pool_size": samp["pool_size"],
        "unique_founders": samp["unique_founders"],
        "clone_rate": samp["clone_rate"],
        "n_founders": int(n_founders),
    }


def level1_open_loop_energy_sweep(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    seed: int = 0,
    max_per_group: int = 128,
    e_levels: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
    r_levels: tuple[float, ...] = (0.0, 0.8),
) -> dict[str, Any]:
    """Level-1 fixed-hidden-state action sweep over obs[21] (energy) across rich/desert obs[0]."""
    rng = np.random.default_rng(int(seed))
    alive = np.asarray(state.alive, dtype=bool)
    body = np.asarray(state.body_genes, dtype=np.float32)
    g_idx = np.flatnonzero(alive & (body[:, 1] < 0.25))
    if g_idx.size == 0:
        return {"ok": False, "reason": "no_grazers", "n": 0}
    sel = g_idx if g_idx.size <= max_per_group else rng.choice(g_idx, max_per_group, replace=False)
    m = int(sel.size)

    wt_np = np.asarray(state.brain_weights, dtype=np.float32)[sel]
    gates_np = np.asarray(state.sensor_gates, dtype=np.float32)[sel]
    wt_j = jnp.asarray(wt_np, dtype=jnp.float32)
    h_real = jnp.asarray(np.asarray(state.hidden, dtype=np.float32)[sel], dtype=jnp.float32)

    from evo_lab.sim.brain import forward_brain
    from evo_lab.sim.state import effective_obs_channel_multipliers

    g_mult = np.asarray(
        effective_obs_channel_multipliers(jnp.asarray(gates_np, dtype=jnp.float32), params),
        dtype=np.float32,
    )
    fwd = jax.vmap(lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))

    by_r: dict[str, Any] = {}
    for r_val in r_levels:
        actions_by_e: list[np.ndarray] = []
        mean_thrust: list[float] = []
        mean_turn_abs: list[float] = []
        for e_val in e_levels:
            obs_raw = _make_base_obs(m, r_level=float(r_val), e_frac=float(e_val))
            obs_eff = jnp.asarray(obs_raw * g_mult, dtype=jnp.float32)
            acts_j, _ = fwd(obs_eff, h_real, wt_j)
            acts = np.asarray(acts_j, dtype=np.float32)
            actions_by_e.append(acts)
            mean_thrust.append(float(np.mean(acts[:, 0])))
            mean_turn_abs.append(float(np.mean(np.abs(acts[:, 1]))))

        l2_span = np.linalg.norm(actions_by_e[-1] - actions_by_e[0], axis=-1)
        by_r[f"r_{r_val:.1f}"] = {
            "e_levels": [float(x) for x in e_levels],
            "mean_thrust": mean_thrust,
            "mean_turn_abs": mean_turn_abs,
            "d_thrust_high_minus_low": float(mean_thrust[-1] - mean_thrust[0]),
            "d_turn_abs_high_minus_low": float(mean_turn_abs[-1] - mean_turn_abs[0]),
            "action_l2_delta_09_vs_01": float(np.mean(l2_span)),
        }

    # Also evaluate standard zero-hidden warmup-based probe (for comparison with Diagnostics)
    obs0 = _make_base_obs(m, r_level=0.4, e_frac=e_levels[0])
    obs1 = _make_base_obs(m, r_level=0.4, e_frac=e_levels[-1])
    a0 = _probe_batch_actions(wt_j, params, shape, obs0, obs0, gates=gates_np)
    a1 = _probe_batch_actions(wt_j, params, shape, obs1, obs1, gates=gates_np)
    warmup_l2 = float(np.mean(np.linalg.norm(a1 - a0, axis=-1)))

    return {
        "ok": True,
        "n": m,
        "warmup_action_l2_delta_09_vs_01": warmup_l2,
        "by_resource": by_r,
    }


def _compute_lag1_autocorr(mat_tx_n: np.ndarray) -> float | None:
    """Mean lag-1 Pearson autocorrelation across slots (ignoring zero-variance columns)."""
    if mat_tx_n.shape[0] < 3:
        return None
    corrs: list[float] = []
    for j in range(mat_tx_n.shape[1]):
        x = mat_tx_n[:-1, j].astype(np.float64)
        y = mat_tx_n[1:, j].astype(np.float64)
        if np.std(x) > 1e-8 and np.std(y) > 1e-8:
            c = float(np.corrcoef(x, y)[0, 1])
            if math.isfinite(c):
                corrs.append(c)
    return float(np.mean(corrs)) if corrs else None


@partial(jax.jit, static_argnames=("shape", "w_steps", "mask_underfoot", "mask_all_ext"))
def _record_donor_scan(
    st0: WorldState,
    params: SimParams,
    shape: WorldShape,
    w_steps: int,
    mask_underfoot: int = 0,
    mask_all_ext: int = 0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run donor step_world for w_steps under matched external masking and record alive-safe e_frac/speed."""
    n_max = shape.max_agents
    obs_dim = shape.obs_dim
    rep_vals = jnp.zeros((n_max, obs_dim), dtype=jnp.float32)
    rep_mask = jnp.zeros((n_max, obs_dim), dtype=jnp.bool_)
    if mask_all_ext == 1:
        rep_mask = rep_mask.at[:, :21].set(True)
    elif mask_underfoot == 1:
        rep_mask = rep_mask.at[:, 0].set(True)

    def _step(st: WorldState, _unused: None):
        size = st.body_genes[:, 0]
        max_e = jnp.maximum(1e-4, max_internal_energy(size, params))
        e_frac = jnp.clip(st.energy / max_e, 0.0, 1.5)
        spd = jnp.linalg.norm(st.vel, axis=-1) / jnp.maximum(1e-4, params.max_speed)
        if mask_underfoot == 0 and mask_all_ext == 0:
            st_next, _ = _step_world_core(st, params, shape)
        else:
            st_next, _ = _step_world_core(
                st, params, shape, obs_replace_vals=rep_vals, obs_replace_mask=rep_mask
            )
        return st_next, (e_frac, spd, st.alive)

    _, (e_hist, s_hist, alive_hist) = jax.lax.scan(_step, st0, xs=None, length=w_steps)
    return e_hist, s_hist, alive_hist


def record_donor_trajectories(
    src_state: WorldState,
    src_params: SimParams,
    eval_params: SimParams,
    shape: WorldShape,
    n_founders: int,
    w_steps: int,
    sample_seed: int,
    perm_seed: int,
    world_seed: int,
    override_weights_fn: Any = None,
    mask_underfoot: int = 0,
    mask_all_ext: int = 0,
) -> dict[str, Any]:
    """Generate independent pre-recorded donor e_frac & speed schedules over W ticks."""
    st_d, info = build_single_species_initial_state(
        src_state,
        src_params,
        eval_params,
        shape,
        n_founders,
        sample_seed=sample_seed,
        perm_seed=perm_seed,
        world_seed=world_seed,
        override_weights_fn=override_weights_fn,
    )
    if not info["ok"]:
        return {"ok": False, "reason": info["reason"]}

    e_raw, s_raw, a_raw = _record_donor_scan(
        st_d,
        eval_params,
        shape,
        int(w_steps),
        mask_underfoot=int(mask_underfoot),
        mask_all_ext=int(mask_all_ext),
    )
    e_np = np.asarray(e_raw, dtype=np.float32)
    s_np = np.asarray(s_raw, dtype=np.float32)
    a_np = np.asarray(a_raw, dtype=bool)
    n_max = shape.max_agents

    # For dead slots at tick t, sample/cycle from live donors at the SAME tick t cleanly
    e_out = np.zeros((int(w_steps), n_max), dtype=np.float32)
    s_out = np.zeros((int(w_steps), n_max), dtype=np.float32)
    alive_frac_per_t: list[float] = []
    live_e_vals: list[np.ndarray] = []
    for t in range(int(w_steps)):
        live_idx = np.flatnonzero(a_np[t])
        alive_frac_per_t.append(float(live_idx.size / max(1, n_founders)))
        if live_idx.size == 0:
            e_out[t] = e_out[t - 1] if t > 0 else np.full((n_max,), 0.65, dtype=np.float32)
            s_out[t] = s_out[t - 1] if t > 0 else np.zeros((n_max,), dtype=np.float32)
        else:
            live_e_vals.append(e_np[t, live_idx])
            tiled = live_idx[np.arange(n_max) % live_idx.size]
            e_row = e_np[t].copy()
            s_row = s_np[t].copy()
            dead_mask = ~a_np[t]
            e_row[dead_mask] = e_np[t, tiled[dead_mask]]
            s_row[dead_mask] = s_np[t, tiled[dead_mask]]
            e_out[t] = e_row
            s_out[t] = s_row

    all_live_e = np.concatenate(live_e_vals) if live_e_vals else np.array([0.65], dtype=np.float32)
    return {
        "ok": True,
        "donor_e_seq": e_out,
        "donor_spd_seq": s_out,
        "donor_e_mean": float(np.mean(all_live_e)),
        "donor_e_std": float(np.std(all_live_e)),
        "donor_e_lag1_autocorr": _compute_lag1_autocorr(e_out[:, :n_founders]),
        "donor_min_alive_ratio": float(min(alive_frac_per_t)),
    }


@partial(jax.jit, static_argnames=("shape", "mode_id", "mask_underfoot", "mask_all_ext", "delay_lag"))
def _run_arm_scan(
    st0: WorldState,
    params: SimParams,
    shape: WorldShape,
    donor_seq: jnp.ndarray,
    const_val: jnp.ndarray,
    mode_id: int,
    mask_underfoot: int,
    mask_all_ext: int,
    delay_lag: int,
) -> tuple[WorldState, StepStats, dict[str, jnp.ndarray]]:
    """Run one intervened 28B closed-loop arm inside a single pure-JAX lax.scan."""
    n_max = shape.max_agents
    obs_dim = shape.obs_dim
    max_cap_init = jnp.maximum(1e-6, jnp.max(st0.carrying_cap))

    size0 = st0.body_genes[:, 0]
    e0_frac = jnp.clip(st0.energy / jnp.maximum(1e-4, max_internal_energy(size0, params)), 0.0, 1.5)
    init_ring = jnp.broadcast_to(e0_frac[None, :], (delay_lag, n_max))
    force_memless = 1 if mode_id == 7 else 0

    def _scan_body(carry, donor_row):
        st, ring, prev_alive = carry
        size = st.body_genes[:, 0]
        max_e = jnp.maximum(1e-4, max_internal_energy(size, params))
        e_true = jnp.clip(st.energy / max_e, 0.0, 1.5)
        spd_true = jnp.linalg.norm(st.vel, axis=-1) / jnp.maximum(1e-4, params.max_speed)

        # Reset ring slot upon new birth so delayed_e never reads previous deceased occupant
        newborn = st.alive & (~prev_alive)
        ring = jnp.where(newborn[None, :], e_true[None, :], ring)
        delayed_val = ring[0]
        ring_next = jnp.concatenate([ring[1:], e_true[None, :]], axis=0)

        rep_vals = jnp.zeros((n_max, obs_dim), dtype=jnp.float32)
        rep_mask = jnp.zeros((n_max, obs_dim), dtype=jnp.bool_)

        if mask_all_ext == 1:
            rep_mask = rep_mask.at[:, :21].set(True)
        elif mask_underfoot == 1:
            rep_mask = rep_mask.at[:, 0].set(True)

        if mode_id == 1:  # sham: write exact true e_frac through intervention hook
            rep_vals = rep_vals.at[:, 21].set(e_true)
            rep_mask = rep_mask.at[:, 21].set(True)
        elif mode_id == 2:  # donor_replay
            rep_vals = rep_vals.at[:, 21].set(donor_row)
            rep_mask = rep_mask.at[:, 21].set(True)
        elif mode_id == 3:  # constant_mean_e
            rep_vals = rep_vals.at[:, 21].set(const_val)
            rep_mask = rep_mask.at[:, 21].set(True)
        elif mode_id == 4:  # delayed_e
            rep_vals = rep_vals.at[:, 21].set(delayed_val)
            rep_mask = rep_mask.at[:, 21].set(True)
        elif mode_id == 5:  # sign_inverted_e
            inv_e = jnp.clip(2.0 * const_val - e_true, 0.0, 1.5)
            rep_vals = rep_vals.at[:, 21].set(inv_e)
            rep_mask = rep_mask.at[:, 21].set(True)
        elif mode_id == 6:  # speed_replay (donor speed seq passed in donor_row)
            rep_vals = rep_vals.at[:, 22].set(donor_row)
            rep_mask = rep_mask.at[:, 22].set(True)

        if mode_id == 0 and mask_underfoot == 0 and mask_all_ext == 0:
            st_next, stats = _step_world_core(st, params, shape)
        else:
            st_next, stats = _step_world_core(
                st,
                params,
                shape,
                obs_replace_vals=rep_vals,
                obs_replace_mask=rep_mask,
                force_memoryless=force_memless,
            )

        # Track secondary rich-oasis occupancy and move cost using pre-step living positions/actions
        g = shape.grid_size
        w = shape.world_size
        cell_size = w / g
        gx = jnp.floor(st.pos[:, 0] / cell_size).astype(jnp.int32) % g
        gy = jnp.floor(st.pos[:, 1] / cell_size).astype(jnp.int32) % g
        local_cap = st.carrying_cap[gy, gx]
        in_rich = (local_cap > 0.5 * max_cap_init) & st.alive
        n_al = jnp.maximum(1.0, jnp.sum(st.alive.astype(jnp.float32)))
        rich_frac = jnp.sum(in_rich.astype(jnp.float32)) / n_al

        acts = st_next.last_actions
        move_c = jnp.where(
            st.alive,
            params.move_cost_coeff * ((acts[:, 0] ** 2) * (size ** 1.5) + 0.5 * jnp.abs(acts[:, 1]) * size) * params.dt,
            0.0,
        )
        step_telemetry = {
            "rich_frac": rich_frac,
            "move_cost": jnp.sum(move_c),
            "e_mean_alive": jnp.sum(jnp.where(st.alive, e_true, 0.0)) / n_al,
            "spd_mean_alive": jnp.sum(jnp.where(st.alive, spd_true, 0.0)) / n_al,
            "thrust_mean_alive": jnp.sum(jnp.where(st.alive, acts[:, 0], 0.0)) / n_al,
            "abs_turn_mean_alive": jnp.sum(jnp.where(st.alive, jnp.abs(acts[:, 1]), 0.0)) / n_al,
        }
        return (st_next, ring_next, st.alive), (stats, step_telemetry)

    (st_end, _, _), (chunk_stats, tele) = jax.lax.scan(
        _scan_body, (st0, init_ring, st0.alive), donor_seq
    )
    return st_end, chunk_stats, tele


def run_28b_closed_loop_arm(
    st0: WorldState,
    eval_params: SimParams,
    shape: WorldShape,
    arm_name: str,
    donor_seq: np.ndarray,
    const_mean_e: float,
    mask_underfoot: int = 0,
    mask_all_ext: int = 0,
    delay_lag: int = 20,
) -> dict[str, Any]:
    """Run one 28B closed-loop arm and extract fixed-denominator metrics + invariant status."""
    mode_id = MODE_IDS[arm_name]
    init_e = float(st0.initial_total_energy)
    n0 = int(np.sum(np.asarray(st0.alive, dtype=bool)))
    init_ids = np.asarray(st0.agent_id, dtype=np.int32)[np.asarray(st0.alive, dtype=bool)]
    start_agent_e = float(np.sum(np.asarray(st0.energy, dtype=np.float32)[np.asarray(st0.alive, dtype=bool)]))

    st_end, chunk_stats, tele = _run_arm_scan(
        st0,
        eval_params,
        shape,
        jnp.asarray(donor_seq, dtype=jnp.float32),
        jnp.float32(const_mean_e),
        mode_id,
        int(mask_underfoot),
        int(mask_all_ext),
        int(delay_lag),
    )
    rel_res = compute_state_rel_energy_residual(st_end, eval_params)
    inv = check_physical_invariants(chunk_stats, rel_res, init_total_energy=init_e, chunk_start_tick=0)

    alive_end = np.asarray(st_end.alive, dtype=bool)
    ids_end = np.asarray(st_end.agent_id, dtype=np.int32)[alive_end]
    surv_n = int(np.sum(np.isin(ids_end, init_ids)))
    end_agent_e = float(np.sum(np.asarray(st_end.energy, dtype=np.float32)[alive_end]))
    max_pop = int(np.max(np.asarray(chunk_stats.pop))) if inv["finite_ok"] else -1

    denom = float(max(1, n0))
    cum_graze = float(np.sum(np.asarray(chunk_stats.graze_flow, dtype=np.float64)))
    cum_births = int(np.sum(np.asarray(chunk_stats.births))) if inv["finite_ok"] else None
    cum_move = float(np.sum(np.asarray(tele["move_cost"], dtype=np.float64)))
    rich_mean = float(np.mean(np.asarray(tele["rich_frac"], dtype=np.float64)))

    return {
        "arm": arm_name,
        "mask_underfoot": int(mask_underfoot),
        "mask_all_ext": int(mask_all_ext),
        "invariants_ok": bool(inv["ok"] and max_pop < shape.max_agents),
        "slot_saturated": bool(max_pop >= shape.max_agents),
        "max_pop": max_pop,
        "abs_rel_residual": inv["abs_rel_residual"],
        "n0": n0,
        "pop_end": int(np.sum(alive_end)),
        "mean_cum_graze_per_founder": float(cum_graze / denom),
        "mean_net_energy_gain_per_founder": float((end_agent_e - start_agent_e) / denom),
        "survival_frac_W": float(surv_n / denom),
        "births_per_founder": float(cum_births / denom) if cum_births is not None else None,
        "mean_time_in_rich_oasis": rich_mean,
        "mean_move_cost_per_founder": float(cum_move / denom),
        "mean_e_frac_alive": float(np.mean(np.asarray(tele["e_mean_alive"], dtype=np.float64))),
        "mean_spd_alive": float(np.mean(np.asarray(tele["spd_mean_alive"], dtype=np.float64))),
        "mean_thrust_alive": float(np.mean(np.asarray(tele["thrust_mean_alive"], dtype=np.float64))),
        "mean_abs_turn_alive": float(np.mean(np.asarray(tele["abs_turn_mean_alive"], dtype=np.float64))),
        "end_state": st_end,
    }


def zero_energy_weights_fn(obs_dim: int = 24, hidden_dim: int = 16):
    """Negative control weight transform: strictly zero w_in[21, :]."""
    def _fn(w: np.ndarray) -> np.ndarray:
        out = w.copy()
        n_in = obs_dim * hidden_dim
        w_in = out[:, :n_in].reshape((-1, obs_dim, hidden_dim))
        w_in[:, 21, :] = 0.0
        out[:, :n_in] = w_in.reshape((-1, n_in))
        return out
    return _fn


def make_synthetic_interoceptive_controller_weights(
    obs_dim: int = 24,
    hidden_dim: int = 16,
    act_dim: int = 5,
    mode: str = "ars_positive",
) -> np.ndarray:
    """Construct analytical blind kinetic CTRNN controller (positive control for 28B assay)."""
    w_in = np.zeros((obs_dim, hidden_dim), dtype=np.float32)
    w_rec = np.zeros((hidden_dim, hidden_dim), dtype=np.float32)
    b_h = np.zeros((hidden_dim,), dtype=np.float32)
    log_tau = np.full((hidden_dim,), 4.0, dtype=np.float32)  # fast tau ~ 0.93 for clean kinetic tracking
    w_out = np.zeros((hidden_dim, act_dim), dtype=np.float32)
    b_out = np.zeros((act_dim,), dtype=np.float32)

    if mode == "ars_positive":
        # Neuron 0 responds smoothly around e_frac ~ 0.55; Neuron 1 holds ~+1 via bias=1.0 (obs[23])
        # Average 0.5*(h0 + h1) is ~0 (fast & straight cruise) at low energy and ~+0.9 (slow & tight circles) at high energy!
        w_in[21, 0] = 6.0
        b_h[0] = -2.4
        w_in[23, 1] = 3.0
        w_out[0, 0] = -1.1
        w_out[1, 0] = -1.1
        b_out[0] = 0.8       # thrust: high (~0.65) when hungry, low (~0.23) when full
        w_out[0, 1] = 0.9
        w_out[1, 1] = 0.9
        b_out[1] = 0.0       # turn: straight (~0.08) when hungry, sharp circles (~0.93) when full
    elif mode == "zero_energy_negative":
        w_in[23, 0] = 0.5
        b_out[0] = 0.2
        b_out[1] = 0.1
    else:
        raise ValueError(f"Unknown synthetic mode: {mode!r}")

    return np.concatenate([w_in.ravel(), w_rec.ravel(), b_h, log_tau, w_out.ravel(), b_out]).astype(np.float32)
