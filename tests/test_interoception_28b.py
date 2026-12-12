"""Unit & synthetic-control verification tests for Cycle 28B interoception assay."""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.interoception_28b import (
    build_single_species_initial_state,
    level1_open_loop_energy_sweep,
    make_28b_duel_params,
    make_flat_world_params,
    make_synthetic_interoceptive_controller_weights,
    record_donor_trajectories,
    run_28b_closed_loop_arm,
    zero_energy_weights_fn,
)
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.world import _build_carrying_cap, init_world


def _make_patchy_params():
    return make_preset("exp1a")._replace(
        basal_cost_coeff=0.004,
        move_cost_coeff=0.25,
        oasis_drift_period=2000.0,
        desert_zero_clamp=0.0,
        oasis_desert_floor=0.0,
        oasis_sharpness=6.0,
        resource_carrying_cap=18.0,
        sensor_dist_add=14.0,
    )


def test_28b_sham_parity_all_arms_conservation_and_no_future_leakage() -> None:
    shape = WorldShape(max_agents=64, grid_size=16, world_size=128.0)
    pb = _make_patchy_params()
    src_params = pb._replace(evolve_sensor_gates=0, sensor_blind=1, sense_cost_coeff=0.0)
    eval_params = make_28b_duel_params(pb)

    src_st = init_world(shape, src_params, seed=91001, init_pop=32)
    body = np.asarray(src_st.body_genes, dtype=np.float32).copy()
    body[:, 1] = 0.05
    src_st = src_st._replace(body_genes=jnp.asarray(body))

    donor = record_donor_trajectories(
        src_st,
        src_params,
        eval_params,
        shape,
        n_founders=16,
        w_steps=40,
        sample_seed=71001,
        perm_seed=71002,
        world_seed=71003,
    )
    assert donor["ok"] is True

    st0, info = build_single_species_initial_state(
        src_st, src_params, eval_params, shape, n_founders=16, sample_seed=81001, perm_seed=81002, world_seed=81003
    )
    assert info["ok"] is True

    zeros_seq = np.zeros_like(donor["donor_e_seq"])
    real_res = run_28b_closed_loop_arm(st0, eval_params, shape, "real", zeros_seq, donor["donor_e_mean"])
    sham_res = run_28b_closed_loop_arm(st0, eval_params, shape, "sham", zeros_seq, donor["donor_e_mean"])
    assert real_res["invariants_ok"] is True
    assert sham_res["invariants_ok"] is True
    assert sham_res["mean_cum_graze_per_founder"] == pytest.approx(real_res["mean_cum_graze_per_founder"], abs=1e-12)
    np.testing.assert_array_equal(
        np.asarray(real_res["end_state"].pos), np.asarray(sham_res["end_state"].pos)
    )
    np.testing.assert_array_equal(
        np.asarray(real_res["end_state"].energy), np.asarray(sham_res["end_state"].energy)
    )

    for arm in ("donor_replay", "constant_mean_e", "delayed_e", "sign_inverted_e", "speed_replay", "memoryless"):
        seq = donor["donor_spd_seq"] if arm == "speed_replay" else donor["donor_e_seq"]
        r = run_28b_closed_loop_arm(st0, eval_params, shape, arm, seq, donor["donor_e_mean"], mask_underfoot=1)
        assert r["invariants_ok"] is True, f"{arm} violated physical invariants"
        assert r["abs_rel_residual"] < 1e-4

    # Strict causal isolation proof: modifying donor_e_seq[20:] cannot change trajectory at ticks [0..19]
    donor_fut_mut = donor["donor_e_seq"].copy()
    donor_fut_mut[20:] = 1.49
    r_prefix_orig = run_28b_closed_loop_arm(
        st0, eval_params, shape, "donor_replay", donor["donor_e_seq"][:20], donor["donor_e_mean"]
    )
    r_prefix_mut = run_28b_closed_loop_arm(
        st0, eval_params, shape, "donor_replay", donor_fut_mut[:20], donor["donor_e_mean"]
    )
    assert r_prefix_orig["mean_cum_graze_per_founder"] == pytest.approx(
        r_prefix_mut["mean_cum_graze_per_founder"], abs=1e-12
    )


def test_28b_synthetic_negative_and_positive_controls() -> None:
    shape = WorldShape(max_agents=128, grid_size=32, world_size=128.0)
    pb = _make_patchy_params()
    src_params = pb._replace(evolve_sensor_gates=0, sensor_blind=1, sense_cost_coeff=0.0)
    eval_params = make_28b_duel_params(pb)

    base_st = init_world(shape, src_params, seed=92001, init_pop=64)
    body = np.asarray(base_st.body_genes, dtype=np.float32).copy()
    body[:, 0] = 1.6
    body[:, 1] = 0.05
    w_pos = make_synthetic_interoceptive_controller_weights(mode="ars_positive")
    w_neg = make_synthetic_interoceptive_controller_weights(mode="zero_energy_negative")
    st_pos_src = base_st._replace(
        body_genes=jnp.asarray(body),
        brain_weights=jnp.broadcast_to(jnp.asarray(w_pos), base_st.brain_weights.shape),
    )
    st_neg_src = base_st._replace(
        body_genes=jnp.asarray(body),
        brain_weights=jnp.broadcast_to(jnp.asarray(w_neg), base_st.brain_weights.shape),
    )

    # 1. Negative control (zero energy weights): Level-1 delta==0 AND real==donor_replay==sign_inverted
    l1_neg = level1_open_loop_energy_sweep(st_neg_src, src_params, shape, seed=1)
    assert l1_neg["by_resource"]["r_0.0"]["action_l2_delta_09_vs_01"] == pytest.approx(0.0, abs=1e-7)
    donor_neg = record_donor_trajectories(
        st_neg_src, src_params, eval_params, shape, 32, 80, 72001, 72002, 72003
    )
    st0_neg, _ = build_single_species_initial_state(
        st_neg_src,
        src_params,
        eval_params,
        shape,
        n_founders=32,
        sample_seed=82001,
        perm_seed=82002,
        world_seed=82003,
        override_weights_fn=zero_energy_weights_fn(shape.obs_dim, shape.hidden_dim),
    )
    r_neg_real = run_28b_closed_loop_arm(st0_neg, eval_params, shape, "real", donor_neg["donor_e_seq"], donor_neg["donor_e_mean"])
    r_neg_rep = run_28b_closed_loop_arm(st0_neg, eval_params, shape, "donor_replay", donor_neg["donor_e_seq"], donor_neg["donor_e_mean"])
    r_neg_inv = run_28b_closed_loop_arm(st0_neg, eval_params, shape, "sign_inverted_e", donor_neg["donor_e_seq"], donor_neg["donor_e_mean"])
    assert r_neg_real["mean_cum_graze_per_founder"] == pytest.approx(r_neg_rep["mean_cum_graze_per_founder"], abs=1e-6)
    assert r_neg_real["mean_cum_graze_per_founder"] == pytest.approx(r_neg_inv["mean_cum_graze_per_founder"], abs=1e-6)

    # 2. Positive control (ars_positive): Level-1 reacts strongly, real > sign_inverted_e in patchy world!
    l1_pos = level1_open_loop_energy_sweep(st_pos_src, src_params, shape, seed=1)
    assert l1_pos["by_resource"]["r_0.0"]["action_l2_delta_09_vs_01"] > 0.5
    donor_pos = record_donor_trajectories(
        st_pos_src, src_params, eval_params, shape, 32, 160, 73001, 73002, 73003
    )
    st0_pos, _ = build_single_species_initial_state(
        st_pos_src, src_params, eval_params, shape, n_founders=32, sample_seed=83001, perm_seed=83002, world_seed=83003
    )
    r_pos_real = run_28b_closed_loop_arm(st0_pos, eval_params, shape, "real", donor_pos["donor_e_seq"], donor_pos["donor_e_mean"])
    r_pos_rep = run_28b_closed_loop_arm(st0_pos, eval_params, shape, "donor_replay", donor_pos["donor_e_seq"], donor_pos["donor_e_mean"])
    r_pos_inv = run_28b_closed_loop_arm(st0_pos, eval_params, shape, "sign_inverted_e", donor_pos["donor_e_seq"], donor_pos["donor_e_mean"])
    assert r_pos_real["mean_cum_graze_per_founder"] > r_pos_rep["mean_cum_graze_per_founder"]
    assert r_pos_real["mean_cum_graze_per_founder"] > r_pos_inv["mean_cum_graze_per_founder"]


def test_28b_real_arm_honors_external_mask_and_flat_world_matching() -> None:
    shape = WorldShape(max_agents=64, grid_size=16, world_size=128.0)
    pb = _make_patchy_params()
    pb_flat, mean_cap = make_flat_world_params(pb, shape)
    cap_patchy = np.asarray(_build_carrying_cap(shape, pb, 0), dtype=np.float64)
    cap_flat = np.asarray(_build_carrying_cap(shape, pb_flat, 0), dtype=np.float64)
    assert np.std(cap_flat) < 1e-6
    assert np.mean(cap_flat) == pytest.approx(mean_cap, abs=1e-5)
    assert np.mean(cap_flat) == pytest.approx(float(np.mean(cap_patchy)), abs=1e-5)

    # Construct brain driven strictly by obs[0] (underfoot resource)
    src_params = pb._replace(evolve_sensor_gates=0, sensor_blind=0, sense_cost_coeff=0.0)
    eval_params = make_28b_duel_params(pb)
    w_in = np.zeros((shape.obs_dim, shape.hidden_dim), dtype=np.float32)
    w_rec = np.zeros((shape.hidden_dim, shape.hidden_dim), dtype=np.float32)
    b_h = np.zeros((shape.hidden_dim,), dtype=np.float32)
    log_tau = np.full((shape.hidden_dim,), 4.0, dtype=np.float32)
    w_out = np.zeros((shape.hidden_dim, shape.act_dim), dtype=np.float32)
    b_out = np.zeros((shape.act_dim,), dtype=np.float32)
    w_in[0, 0] = 20.0
    w_out[0, 0] = 3.0
    w_out[0, 1] = 2.0
    w_obs0 = np.concatenate([w_in.ravel(), w_rec.ravel(), b_h, log_tau, w_out.ravel(), b_out]).astype(np.float32)

    src_st = init_world(shape, src_params, seed=93001, init_pop=32)
    body = np.asarray(src_st.body_genes, dtype=np.float32).copy()
    body[:, 1] = 0.05
    src_st = src_st._replace(
        body_genes=jnp.asarray(body),
        brain_weights=jnp.broadcast_to(jnp.asarray(w_obs0), src_st.brain_weights.shape),
    )
    st0, info = build_single_species_initial_state(
        src_st, src_params, eval_params, shape, n_founders=16, sample_seed=83101, perm_seed=83102, world_seed=83103
    )
    assert info["ok"] is True

    zeros_seq = np.zeros((30, shape.max_agents), dtype=np.float32)
    r_vis = run_28b_closed_loop_arm(st0, eval_params, shape, "real", zeros_seq, 0.5, mask_underfoot=0)
    r_mask_real = run_28b_closed_loop_arm(st0, eval_params, shape, "real", zeros_seq, 0.5, mask_underfoot=1)
    r_mask_sham = run_28b_closed_loop_arm(st0, eval_params, shape, "sham", zeros_seq, 0.5, mask_underfoot=1)
    assert r_mask_real["invariants_ok"] is True
    assert r_mask_real["mean_thrust_alive"] == pytest.approx(0.5, abs=1e-7)
    assert r_mask_real["mean_abs_turn_alive"] == pytest.approx(0.0, abs=1e-7)
    assert r_vis["mean_thrust_alive"] > 0.53
    assert r_vis["mean_abs_turn_alive"] > 0.03
    assert r_mask_real["mean_cum_graze_per_founder"] == pytest.approx(
        r_mask_sham["mean_cum_graze_per_founder"], abs=1e-12
    )
    np.testing.assert_array_equal(
        np.asarray(r_mask_real["end_state"].pos), np.asarray(r_mask_sham["end_state"].pos)
    )
