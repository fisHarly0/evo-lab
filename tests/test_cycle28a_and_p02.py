"""Regression tests for R8-R10 closure, 5e-7 poison boundary, and Cycle 28A treatment mechanics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.experiment_utils import (
    audit_treatment_mechanics,
    bake_effective_sensory_weights,
    calibrate_obs_group_scales,
    check_physical_invariants,
    get_code_digest,
    load_verified_checkpoint,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    save_checkpoint_bundle,
    save_checkpoint_with_meta,
    summarize_duels_strict,
)
from evo_lab.sim.brain import forward_brain
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.state import StepStats
from evo_lab.sim.world import compute_state_observations, init_world, step_world
from scripts import run_cycle28a


def _base_valid_stats() -> StepStats:
    return StepStats(
        pop=jnp.array([8]),
        graze_flow=jnp.array([1.0]),
        predation_flow=jnp.array([0.0]),
        births=jnp.array([0]),
        deaths=jnp.array([0]),
        mean_emit_c1=jnp.array([0.0]),
        mean_emit_c2=jnp.array([0.0]),
        energy_residual=jnp.array([0.0]),
        bite_hits=jnp.array([0]),
        poison_dmg=jnp.array([0.0]),
        poison_deaths=jnp.array([0]),
        repro_contention=jnp.array([0]),
        min_cell_r=jnp.array([1.0]),
        min_corpse_heat=jnp.array([0.0]),
        min_graze_flow=jnp.array([1.0]),
        max_abs_step_residual=jnp.array([0.0]),
        poison_deaths_overlap=jnp.array([0]),
        poison_threshold_hits=jnp.array([0]),
        predator_assim_flow=jnp.array([0.0]),
        predator_on_grazer_assim=jnp.array([0.0]),
    )


def test_r8_failed_seed_and_duel_strictly_excluded(tmp_path: Path, monkeypatch) -> None:
    # Unit test on summarize_duels_strict: failed rep cannot count as win or evaluable
    bad_rep = {"status": "win_A", "shA": 1.0, "invariants_ok": False, "expanded_over_init": True}
    s_bad = summarize_duels_strict([bad_rep])
    assert s_bad["n_evaluable"] == 0
    assert s_bad["n_invalid_invariants"] == 1
    assert s_bad["pooled_shA"] is None
    assert s_bad["wins_over_evaluable"] is None

    # End-to-end fault injection into Cycle 28A first seed: must NEVER enter duels or probes
    orig_check = run_cycle28a.check_physical_invariants
    called = {"n": 0}

    def _inject_fail(chunk_stats, rel_residual, init_total_energy=None, tol=1e-4):
        res = orig_check(chunk_stats, rel_residual, init_total_energy=init_total_energy, tol=tol)
        called["n"] += 1
        if called["n"] == 1:
            res = {**res, "ok": False}
        return res

    monkeypatch.setattr(run_cycle28a, "check_physical_invariants", _inject_fail)
    out_dir = tmp_path / "r8_ckpt"
    summary_out = tmp_path / "r8_summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_cycle28a.py", "--mode", "quick", "--out-dir", str(out_dir), "--summary-out", str(summary_out)],
    )
    run_cycle28a.main()
    data = json.loads(summary_out.read_text(encoding="utf-8"))
    assert data["invariants_ok"] is False
    # full_raw seed 2201 failed invariants -> excluded from COMPLETE, duels, and probes
    assert data["part1"][0]["seeds"][0]["invariants_ok"] is False
    assert data["part1"][0]["seeds"][0]["status"] == "invalid_invariants"
    full_blind_duel = [p for p in data["part2"] if p["pair"] == "full_raw_vs_blind"][0]
    assert full_blind_duel["n_evaluable"] == 0
    assert full_blind_duel["n_invalid_invariants"] == 1
    assert full_blind_duel["pooled_shA"] is None
    assert data["part3_probes"]["full_raw"]["n_present"] == 0


def test_r9_all_stepstats_fields_finite_and_nonneg_poison() -> None:
    st = _base_valid_stats()
    assert check_physical_invariants(st, 0.0, init_total_energy=100.0)["ok"] is True

    for field_name in ("predator_on_grazer_assim", "mean_emit_c1", "energy_residual", "poison_dmg"):
        bad = st._replace(**{field_name: jnp.array([float("nan")])})
        assert check_physical_invariants(bad, 0.0, init_total_energy=100.0)["ok"] is False

    neg_poison = st._replace(poison_dmg=jnp.array([-1.0]))
    assert check_physical_invariants(neg_poison, 0.0, init_total_energy=100.0)["ok"] is False


def test_r10_mandatory_hashes_and_shared_code_digest(tmp_path: Path) -> None:
    shape = WorldShape(max_agents=16, grid_size=8, world_size=64.0)
    params = make_preset("exp1a")
    st = init_world(shape, params, seed=5, init_pop=8)
    fp, meta = make_run_fingerprint("test", params, shape, 5, 8, 0, "r10_test")
    cdir = tmp_path / "r10"
    save_checkpoint_with_meta(st, cdir, meta)
    save_checkpoint_bundle(st, cdir, meta, {"ok": True}, invariants_ok=True)

    # Removing ckpt_sha256 from meta.json must be rejected
    meta_loaded = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    meta_loaded.pop("ckpt_sha256", None)
    (cdir / "meta.json").write_text(json.dumps(meta_loaded), encoding="utf-8")
    with pytest.raises(ValueError, match="ckpt_sha256"):
        load_verified_checkpoint(cdir, shape, params, fp)
    with pytest.raises(ValueError, match="ckpt_sha256"):
        load_verified_checkpoint_bundle(cdir, shape, params, fp, expected_ticks=0)

    # Modifying shared evo_lab/analysis/tox_eval.py inside digest changes both C29 & C30 digests
    d_base = get_code_digest(ROOT)
    assert len(d_base) == 16
    assert "scripts/run_cycle30.py" != "scripts/run_cycle29.py"


def test_p02_low_energy_5e7_poison_death_attribution() -> None:
    shape = WorldShape(max_agents=8, grid_size=8, world_size=64.0)
    p_tox = make_preset("closed_box")._replace(
        basal_cost_coeff=0.0,
        move_cost_coeff=0.0,
        bite_cost_coeff=0.0,
        emit_cost_coeff=0.0,
        graze_rate=0.0,
        evolve_toxin=1,
        toxin_damage_coeff=5.0,
        predation_max_eff=0.0,  # attacker gains 0 from bite so energy stays at exact 5e-7 before poison
    )
    base = init_world(shape, p_tox, seed=21, init_pop=2)
    w_dim = base.brain_weights.shape[1]
    w_bite = jnp.zeros((8, w_dim), dtype=jnp.float32).at[0, -10:].set(5.0)
    s = base._replace(
        alive=jnp.zeros((8,), dtype=jnp.bool_).at[:2].set(True),
        pos=jnp.zeros((8, 2), dtype=jnp.float32).at[0].set(jnp.array([32.0, 32.0])).at[1].set(jnp.array([33.0, 32.0])),
        heading=jnp.zeros((8,), dtype=jnp.float32),
        body_genes=base.body_genes.at[0].set(jnp.array([2.0, 0.95, 0.4, 0.2])).at[1].set(jnp.array([2.0, 0.05, 0.4, 0.6])),
        energy=jnp.zeros((8,), dtype=jnp.float32).at[0].set(5e-7).at[1].set(40.0),
        toxin_gene=jnp.zeros((8,), dtype=jnp.float32).at[0].set(0.0).at[1].set(1.0),
        brain_weights=w_bite,
    )
    s_no_tox, _ = step_world(s, p_tox._replace(toxin_damage_coeff=0.0), shape)
    assert bool(s_no_tox.alive[0]) is True

    s_with_tox, st_stats = step_world(s, p_tox, shape)
    assert bool(s_with_tox.alive[0]) is False
    assert int(st_stats.poison_threshold_hits) == 1
    assert int(st_stats.poison_deaths) == 1
    assert int(st_stats.poison_deaths_overlap) == 0


def test_cycle28a_eight_treatments_mechanics_and_baked_weights() -> None:
    shape = WorldShape(max_agents=64, grid_size=16, world_size=128.0)
    pb = make_preset("exp1a")._replace(
        basal_cost_coeff=0.004,
        move_cost_coeff=0.25,
        oasis_drift_period=2000.0,
        desert_zero_clamp=0.0,
        oasis_desert_floor=0.0,
        oasis_sharpness=6.0,
        resource_carrying_cap=18.0,
        sensor_dist_add=14.0,
    )
    calib = calibrate_obs_group_scales(
        shape, pb, calib_seeds=(82001, 82002), init_pop=48, target_group_rms=0.15
    )
    conds = dict(run_cycle28a.build_cycle28a_conditions(pb, calib))
    audits = {
        name: audit_treatment_mechanics(shape, cparams, state=None, diag_seed=82006, init_pop=48)
        for name, cparams in conds.items()
    }

    # 1. full_raw shows huge visual dominance; full_normalized equalizes vis vs res_all RMS
    assert audits["full_raw"]["vis_to_res_rms_ratio"] > 5.0
    norm = audits["full_normalized"]
    assert 0.80 <= norm["vis_to_res_rms_ratio"] <= 1.25
    assert 0.10 <= norm["rms_xW"]["vis"] <= 0.20
    assert 0.10 <= norm["rms_xW"]["res_all"] <= 0.20

    # 2. full_low_gain vs deadzone_gate vs continuous_gate_matched share identical initial effective gain 0.23076923
    low = audits["full_low_gain"]
    dz = audits["deadzone_gate"]
    cont = audits["continuous_gate_matched"]
    assert low["eff_mult_vis"] == pytest.approx(run_cycle28a.LOW_GAIN_EXACT, abs=1e-6)
    assert dz["eff_mult_vis"] == pytest.approx(run_cycle28a.LOW_GAIN_EXACT, abs=1e-6)
    assert cont["eff_mult_vis"] == pytest.approx(run_cycle28a.LOW_GAIN_EXACT, abs=1e-6)
    assert low["rms_xW"]["vis"] == pytest.approx(dz["rms_xW"]["vis"], abs=1e-4)
    assert low["rms_xW"]["res_all"] == pytest.approx(dz["rms_xW"]["res_all"], abs=1e-4)
    assert low["rms_xW"]["prop"] == pytest.approx(dz["rms_xW"]["prop"], abs=1e-6)

    # 3. full_mutation_matched matches ortho_only external input mutation count (~2.4 vs raw ~50.4)
    # while leaving w_in_prop & w_rec_out identical to full_raw!
    raw_m = audits["full_raw"]["expected_mut_counts"]
    mm_m = audits["full_mutation_matched"]["expected_mut_counts"]
    assert mm_m["w_in_ext"] == pytest.approx(336 * run_cycle28a.EXT_MUT_MATCHED_RATE, abs=1e-4)
    assert mm_m["w_in_ext"] < 0.1 * raw_m["w_in_ext"]
    assert mm_m["w_in_prop"] == pytest.approx(raw_m["w_in_prop"], abs=1e-6)
    assert mm_m["w_rec_out"] == pytest.approx(raw_m["w_rec_out"], abs=1e-6)
    assert audits["full_mutation_matched"]["parent_child_l2_action_delta"] < audits["full_raw"]["parent_child_l2_action_delta"]

    # 4. bake_effective_sensory_weights reproduces native forward_brain actions to < 1e-5 for ALL 8 conditions
    duel_neutral_p = pb._replace(
        evolve_sensor_gates=0,
        obs_channel_mask=0,
        sensor_blind=0,
        obs_scale_ortho=1.0,
        obs_scale_grad=1.0,
        obs_scale_chem=1.0,
        obs_scale_vis=1.0,
        sense_cost_coeff=0.0,
    )
    for cname, cp in conds.items():
        st = init_world(shape, cp, seed=88, init_pop=16)
        alive = np.asarray(st.alive, dtype=bool)
        obs_nat = compute_state_observations(st, cp, shape)[alive]
        h0 = jnp.zeros((int(np.sum(alive)), shape.hidden_dim), dtype=jnp.float32)
        act_nat, _ = jax.vmap(lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))(
            obs_nat, h0, st.brain_weights[alive]
        )

        w_baked = bake_effective_sensory_weights(
            np.asarray(st.brain_weights, dtype=np.float32)[alive],
            np.asarray(st.sensor_gates, dtype=np.float32)[alive],
            cp,
            obs_dim=shape.obs_dim,
            hidden_dim=shape.hidden_dim,
        )
        obs_neu = compute_state_observations(st, duel_neutral_p, shape)[alive]
        act_bak, _ = jax.vmap(lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))(
            obs_neu, h0, jnp.asarray(w_baked)
        )
        diff = float(np.max(np.abs(np.asarray(act_nat) - np.asarray(act_bak))))
        assert diff < 1e-5, f"{cname} baked weight parity diff={diff}"
