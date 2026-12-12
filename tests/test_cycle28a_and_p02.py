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

from evo_lab.analysis import c28a_train
from evo_lab.analysis.experiment_utils import (
    audit_treatment_mechanics,
    bake_effective_sensory_weights,
    calibrate_obs_group_scales,
    check_physical_invariants,
    get_code_digest,
    load_verified_checkpoint,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    sample_balanced_trophic_pair,
    save_checkpoint_bundle,
    save_checkpoint_with_meta,
    summarize_duels_strict,
    summarize_seed_level_stats,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.sim.brain import forward_brain
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.state import StepStats
from evo_lab.sim.world import compute_state_observations, init_world, step_world
from scripts import check_t4_determinism, run_cycle28a, run_cycle30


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

    # End-to-end malformed float NaN at step index 2 (tick 3) of count field bite_hits in full_raw chunk 1:
    # must NOT crash compute_metrics, must abort after chunk 1 with failed_tick==3, and stay excluded from duels/probes
    orig_run_chunk = c28a_train.run_chunk
    called = {"first_seed_chunks": 0, "injected": False}

    def _inject_chunk(st, params, shape, steps):
        st_out, cstats = orig_run_chunk(st, params, shape, steps)
        is_full_raw_train = (
            int(params.evolve_sensor_gates) == 0
            and int(params.freeze_brain) == 0
            and int(params.sensor_blind) == 0
            and int(params.obs_channel_mask) == 0
            and float(params.ext_input_mutation_rate) < 0.0
            and float(params.obs_scale_vis) == 1.0
        )
        if is_full_raw_train:
            called["first_seed_chunks"] += 1
            if not called["injected"]:
                called["injected"] = True
                bh = np.asarray(cstats.bite_hits, dtype=np.float32).copy()
                bh[2] = np.nan
                cstats = cstats._replace(bite_hits=bh)
                # Also verify compute_metrics itself safely returns None instead of throwing ValueError
                m_safe = compute_metrics(st_out, cstats, params, shape.world_size)
                assert m_safe["bite_hits"] is None
        return st_out, cstats

    monkeypatch.setattr(c28a_train, "run_chunk", _inject_chunk)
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
    # full_raw seed 2201 aborted right after chunk 1 -> only 1 chunk run, excluded from COMPLETE, duels, and probes
    assert called["first_seed_chunks"] == 1
    s0 = data["part1"][0]["seeds"][0]
    assert s0["invariants_ok"] is False
    assert s0["status"] == "invalid_invariants"
    assert s0["completed_ticks"] == 20
    assert s0["failed_chunk_start"] == 0
    assert s0["failed_chunk_end"] == 20
    assert s0["failed_chunk_end_tick"] == 20
    assert s0["failed_step_offset"] == 2
    assert s0["failed_tick"] == 3
    assert s0["failed_first_field"] == "bite_hits"
    assert len(s0["trajectory"]) == 1
    for pair_name in ("full_low_gain_vs_full_raw", "full_mutation_matched_vs_full_raw"):
        p_row = [p for p in data["part2"] if p["pair"] == pair_name][0]
        assert p_row["n_evaluable"] == 0
        assert p_row["n_invalid_invariants"] == 2
        assert p_row["n_invalid_pairs"] == 1
        assert p_row["pooled_shA"] is None
    assert data["part3_probes"]["full_raw"]["n_present"] == 0


def test_r9_all_stepstats_fields_finite_and_nonneg_poison() -> None:
    st = _base_valid_stats()
    assert check_physical_invariants(st, 0.0, init_total_energy=100.0)["ok"] is True

    # Malformed NaN / Inf injected into EVERY StepStats field (including int counts) must return structured ok=False
    for field_name in st._fields:
        for bad_val in (float("nan"), float("inf")):
            bad = st._replace(**{field_name: jnp.array([bad_val])})
            res = check_physical_invariants(bad, 0.0, init_total_energy=100.0)
            assert res["ok"] is False
            assert res["finite_ok"] is False
            assert res["first_bad_field"] == field_name

    for neg_field in (
        "poison_dmg",
        "predation_flow",
        "predator_on_grazer_assim",
        "predator_assim_flow",
        "mean_emit_c1",
        "max_abs_step_residual",
    ):
        bad_neg = st._replace(**{neg_field: jnp.array([-1.0])})
        res = check_physical_invariants(bad_neg, 0.0, init_total_energy=100.0)
        assert res["ok"] is False

    bad_dom = st._replace(
        predator_assim_flow=jnp.array([1.0]),
        predator_on_grazer_assim=jnp.array([2.0]),
    )
    res_dom = check_physical_invariants(bad_dom, 0.0, init_total_energy=100.0)
    assert res_dom["ok"] is False
    assert res_dom["first_bad_field"] == "predator_on_grazer_assim"

    bad_er = st._replace(energy_residual=jnp.array([0.5]), max_abs_step_residual=jnp.array([0.0]))
    res_er = check_physical_invariants(bad_er, 0.0, init_total_energy=100.0)
    assert res_er["ok"] is False
    assert res_er["first_bad_field"] == "energy_residual"

    bad_tox_part = st._replace(
        poison_threshold_hits=jnp.array([2]),
        poison_deaths=jnp.array([1]),
        poison_deaths_overlap=jnp.array([0]),
    )
    assert check_physical_invariants(bad_tox_part, 0.0, init_total_energy=100.0)["ok"] is False

    # Multi-step chunk: isolate earliest bad step offset=2 -> first_bad_tick=3
    multi = StepStats(**{f: jnp.repeat(getattr(st, f), 5) for f in st._fields})
    emit_arr = np.zeros((5,), dtype=np.float32)
    emit_arr[2] = -0.25
    multi_bad = multi._replace(mean_emit_c1=jnp.asarray(emit_arr))
    res_m = check_physical_invariants(multi_bad, 0.0, init_total_energy=100.0, chunk_start_tick=0)
    assert res_m["ok"] is False
    assert res_m["first_bad_field"] == "mean_emit_c1"
    assert res_m["first_bad_step_offset"] == 2
    assert res_m["first_bad_tick"] == 3


def test_r10_mandatory_hashes_and_shared_code_digest(tmp_path: Path) -> None:
    import hashlib

    shape = WorldShape(max_agents=16, grid_size=8, world_size=64.0)
    params = make_preset("exp1a")
    st = init_world(shape, params, seed=5, init_pop=8)
    fp, meta = make_run_fingerprint("test", params, shape, 5, 8, 0, "r10_test")
    cdir = tmp_path / "r10"
    save_checkpoint_with_meta(st, cdir, meta)
    save_checkpoint_bundle(
        st,
        cdir,
        meta,
        {"seed": 5, "fingerprint": fp, "invariants_ok": True, "completed_ticks": 0, "trajectory": [{"tick": 0}]},
        invariants_ok=True,
    )

    # Mismatched summary seed, state.tick, completed_ticks, or trajectory tick on save must be rejected
    with pytest.raises(ValueError, match="Summary seed mismatch"):
        save_checkpoint_bundle(
            st, tmp_path / "r10_bad_save", meta, {"seed": 88, "fingerprint": fp, "invariants_ok": True}, invariants_ok=True
        )
    with pytest.raises(ValueError, match="completed_ticks mismatch"):
        save_checkpoint_bundle(
            st,
            tmp_path / "r10_bad_ct",
            meta,
            {"seed": 5, "fingerprint": fp, "invariants_ok": True, "completed_ticks": 88},
            invariants_ok=True,
        )
    with pytest.raises(ValueError, match="state tick mismatch"):
        save_checkpoint_bundle(
            st._replace(tick=jnp.int32(3)),
            tmp_path / "r10_bad_st",
            meta,
            {"seed": 5, "fingerprint": fp, "invariants_ok": True},
            invariants_ok=True,
        )

    # Deleting OR tampering actual_tick in meta.json must be rejected
    meta_orig = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    meta_no_tick = {**meta_orig}
    meta_no_tick.pop("actual_tick", None)
    (cdir / "meta.json").write_text(json.dumps(meta_no_tick), encoding="utf-8")
    with pytest.raises(ValueError, match="actual_tick"):
        load_verified_checkpoint(cdir, shape, params, fp)
    meta_bad_tick = {**meta_orig, "actual_tick": 42}
    (cdir / "meta.json").write_text(json.dumps(meta_bad_tick), encoding="utf-8")
    with pytest.raises(ValueError, match="actual_tick"):
        load_verified_checkpoint(cdir, shape, params, fp)
    (cdir / "meta.json").write_text(json.dumps(meta_orig), encoding="utf-8")

    # Summary with tampered completed_ticks (even if summary_sha256 matches) must be rejected on bundle load
    bad_ct_path = cdir / "run_summary.json"
    bad_ct_text = json.dumps(
        {"seed": 5, "fingerprint": fp, "invariants_ok": True, "completed_ticks": 88}, separators=(",", ":")
    )
    bad_ct_path.write_text(bad_ct_text, encoding="utf-8")
    bad_ct_sha = hashlib.sha256(bad_ct_text.encode("utf-8")).hexdigest()
    (cdir / "meta.json").write_text(json.dumps({**meta_orig, "summary_sha256": bad_ct_sha}), encoding="utf-8")
    with pytest.raises(ValueError, match="completed_ticks mismatch"):
        load_verified_checkpoint_bundle(cdir, shape, params, fp, expected_ticks=0)

    # Summary with mismatched seed even if summary_sha256 matches must be rejected on bundle load
    bad_sum_path = cdir / "run_summary.json"
    bad_sum_text = json.dumps({"seed": 88, "fingerprint": fp, "invariants_ok": True}, separators=(",", ":"))
    bad_sum_path.write_text(bad_sum_text, encoding="utf-8")
    bad_sum_sha = hashlib.sha256(bad_sum_text.encode("utf-8")).hexdigest()
    (cdir / "meta.json").write_text(json.dumps({**meta_orig, "summary_sha256": bad_sum_sha}), encoding="utf-8")
    with pytest.raises(ValueError, match="seed mismatch"):
        load_verified_checkpoint_bundle(cdir, shape, params, fp, expected_ticks=0)
    (cdir / "meta.json").write_text(json.dumps(meta_orig), encoding="utf-8")

    # Removing ckpt_sha256 from meta.json must be rejected
    meta_loaded = {**meta_orig}
    meta_loaded.pop("ckpt_sha256", None)
    (cdir / "meta.json").write_text(json.dumps(meta_loaded), encoding="utf-8")
    with pytest.raises(ValueError, match="ckpt_sha256"):
        load_verified_checkpoint(cdir, shape, params, fp)
    with pytest.raises(ValueError, match="ckpt_sha256"):
        load_verified_checkpoint_bundle(cdir, shape, params, fp, expected_ticks=0)

    # Real temp-copy mutation of evo_lab/analysis/tox_eval.py changes BOTH C29 and C30 digests
    fake_root = tmp_path / "fake_repo"
    (fake_root / "evo_lab" / "analysis").mkdir(parents=True)
    (fake_root / "scripts").mkdir(parents=True)
    tox_src = (ROOT / "evo_lab" / "analysis" / "tox_eval.py").read_text(encoding="utf-8")
    c29_src = (ROOT / "scripts" / "run_cycle29.py").read_text(encoding="utf-8")
    c30_src = (ROOT / "scripts" / "run_cycle30.py").read_text(encoding="utf-8")
    fake_tox = fake_root / "evo_lab" / "analysis" / "tox_eval.py"
    fake_c29 = fake_root / "scripts" / "run_cycle29.py"
    fake_c30 = fake_root / "scripts" / "run_cycle30.py"
    fake_tox.write_text(tox_src, encoding="utf-8")
    fake_c29.write_text(c29_src, encoding="utf-8")
    fake_c30.write_text(c30_src, encoding="utf-8")
    d29_before = get_code_digest(fake_root, extra_paths=[fake_c29])
    d30_before = get_code_digest(fake_root, extra_paths=[fake_c30])
    fake_tox.write_text(tox_src + "\n# r10 digest change probe\n", encoding="utf-8")
    d29_after = get_code_digest(fake_root, extra_paths=[fake_c29])
    d30_after = get_code_digest(fake_root, extra_paths=[fake_c30])
    assert d29_after != d29_before
    assert d30_after != d30_before

    # Decoupled training digest ignores changes isolated to scripts/run_cycle28a.py
    fake_28a = fake_root / "scripts" / "run_cycle28a.py"
    c28a_src = (ROOT / "scripts" / "run_cycle28a.py").read_text(encoding="utf-8")
    fake_28a.write_text(c28a_src, encoding="utf-8")
    train_d_before = get_code_digest(fake_root)
    eval_d_before = get_code_digest(fake_root, extra_paths=[fake_28a])
    fake_28a.write_text(c28a_src + "\n# eval-only tweak\n", encoding="utf-8")
    assert get_code_digest(fake_root) == train_d_before
    assert get_code_digest(fake_root, extra_paths=[fake_28a]) != eval_d_before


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


def test_cycle28a_nine_treatments_mechanics_and_baked_weights() -> None:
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
    assert len(conds) == 9
    audits = {
        name: audit_treatment_mechanics(shape, cparams, state=None, diag_seed=82006, init_pop=48)
        for name, cparams in conds.items()
    }

    # 1. full_raw shows huge visual dominance; full_normalized equalizes vis vs res_all RMS
    assert audits["full_raw"]["vis_to_res_rms_ratio"] > 5.0
    norm = audits["full_normalized"]
    tot_m = audits["full_total_rms_matched"]
    assert 0.80 <= norm["vis_to_res_rms_ratio"] <= 1.25
    assert 0.10 <= norm["rms_xW"]["vis"] <= 0.20
    assert 0.10 <= norm["rms_xW"]["res_all"] <= 0.20
    # full_total_rms_matched preserves raw vis/res ratio while attenuating total external RMS
    assert tot_m["vis_to_res_rms_ratio"] == pytest.approx(audits["full_raw"]["vis_to_res_rms_ratio"], rel=1e-4)
    assert tot_m["rms_xW_ext_all"] == pytest.approx(norm["rms_xW_ext_all"], rel=0.15)
    assert audits["blind"]["vis_to_res_rms_ratio"] is None

    # 2. full_low_gain vs deadzone_gate vs continuous_gate_matched share identical initial effective gain 0.23076923
    # AND R12: deadzone_gate (sigma=0.052) matches continuous_gate_matched (sigma=0.08) action delta to < 1e-6!
    low = audits["full_low_gain"]
    dz = audits["deadzone_gate"]
    cont = audits["continuous_gate_matched"]
    assert low["eff_mult_vis"] == pytest.approx(run_cycle28a.LOW_GAIN_EXACT, abs=1e-6)
    assert dz["eff_mult_vis"] == pytest.approx(run_cycle28a.LOW_GAIN_EXACT, abs=1e-6)
    assert cont["eff_mult_vis"] == pytest.approx(run_cycle28a.LOW_GAIN_EXACT, abs=1e-6)
    assert dz["parent_child_l2_action_delta"] == pytest.approx(cont["parent_child_l2_action_delta"], abs=1e-6)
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
    assert audits["full_mutation_matched"]["ext_weight_mut_l1_rms_theoretical"] > 5.0 * audits["ortho_only"]["ext_weight_mut_l1_rms_theoretical"]

    # Freeze_brain=1 in audit_treatment_mechanics must succeed with 0 empirical mutations
    st_f = init_world(shape, conds["full_raw"], seed=99, init_pop=16)
    m_frozen = audit_treatment_mechanics(shape, conds["full_raw"]._replace(freeze_brain=1), state=st_f, diag_seed=77)
    assert m_frozen["empirical_mut_counts"]["w_in_ext"] == 0.0
    assert m_frozen["empirical_mut_counts"]["w_in_prop"] == 0.0
    assert m_frozen["empirical_mut_counts"]["w_rec_out"] == 0.0

    # 4. bake_effective_sensory_weights reproduces native forward_brain actions to < 1e-5 for ALL 9 conditions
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


def test_r11_true_mirrored_duel_pair_exact_swap() -> None:
    shape = WorldShape(max_agents=256, grid_size=32, world_size=128.0)
    params = make_preset("exp1a")
    st_a0 = init_world(shape, params, seed=501, init_pop=128)
    st_b0 = init_world(shape, params, seed=502, init_pop=128)
    # Distinguish pools clearly via neutral_tag (pool A < 0.25, pool B > 0.75) and size (all pure grazers)
    body_a = np.asarray(st_a0.body_genes, dtype=np.float32).copy()
    body_b = np.asarray(st_b0.body_genes, dtype=np.float32).copy()
    body_a[:, 0] = 1.25
    body_a[:, 1] = 0.05
    body_b[:, 0] = 1.75
    body_b[:, 1] = 0.10
    st_a = st_a0._replace(body_genes=jnp.asarray(body_a))
    st_b = st_b0._replace(body_genes=jnp.asarray(body_b))

    prep = run_cycle28a.prepare_mirrored_duel_pair(
        st_a,
        params,
        st_b,
        params,
        n_a=64,
        n_b=64,
        duel_params=params._replace(freeze_brain=1),
        shape=shape,
        sample_seed=2201001,
        perm_seed=2201002,
        world_seed=2201003,
    )
    assert prep["ok"] is True
    st_fwd = prep["st_fwd"]
    st_rev = prep["st_rev"]

    n_tot = 128
    # All 128 spawn positions, headings, grid, and rng_key must be bit-for-bit identical across mirror pair
    np.testing.assert_array_equal(np.asarray(st_fwd.pos)[:n_tot], np.asarray(st_rev.pos)[:n_tot])
    np.testing.assert_array_equal(np.asarray(st_fwd.heading)[:n_tot], np.asarray(st_rev.heading)[:n_tot])
    np.testing.assert_array_equal(np.asarray(st_fwd.grid), np.asarray(st_rev.grid))
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(st_fwd.rng_key)),
        np.asarray(jax.random.key_data(st_rev.rng_key)),
    )

    # Every single occupied slot swaps clade label (1 <-> 2), while A/B founders are identical across mirror sides
    c_fwd = np.asarray(st_fwd.clade_id)[:n_tot]
    c_rev = np.asarray(st_rev.clade_id)[:n_tot]
    assert int(np.sum(c_fwd == 1)) == 64 and int(np.sum(c_fwd == 2)) == 64
    assert int(np.sum(c_fwd != c_rev)) == 128
    assert np.array_equal(c_rev, 3 - c_fwd)

    tag_fwd_a = np.sort(np.asarray(st_fwd.neutral_tag)[:n_tot][c_fwd == 1])
    tag_rev_a = np.sort(np.asarray(st_rev.neutral_tag)[:n_tot][c_rev == 1])
    tag_fwd_b = np.sort(np.asarray(st_fwd.neutral_tag)[:n_tot][c_fwd == 2])
    tag_rev_b = np.sort(np.asarray(st_rev.neutral_tag)[:n_tot][c_rev == 2])
    np.testing.assert_array_equal(tag_fwd_a, tag_rev_a)
    np.testing.assert_array_equal(tag_fwd_b, tag_rev_b)

    # Balanced founder sampling across unequal pools (63 vs 64, 20 vs 70, 2 vs 64, 1 vs 64 not_evaluable)
    for na, nb in ((63, 64), (20, 70), (64, 64), (2, 64), (1, 64)):
        sa_sub = st_a._replace(alive=jnp.zeros((256,), dtype=jnp.bool_).at[:na].set(True))
        sb_sub = st_b._replace(alive=jnp.zeros((256,), dtype=jnp.bool_).at[:nb].set(True))
        bal = sample_balanced_trophic_pair(sa_sub, sb_sub, "grazer", 64, np.random.default_rng(77), min_pool=2)
        k_exp = min(64, na, nb)
        if k_exp < 2:
            assert bal["ok"] is False
        else:
            assert bal["ok"] is True
            assert bal["k_founders"] == k_exp
            assert bal["a"]["unique_founders"] == k_exp
            assert bal["b"]["unique_founders"] == k_exp
            assert bal["a"]["max_copies"] - bal["a"]["min_copies"] <= 1
            assert bal["b"]["max_copies"] - bal["b"]["min_copies"] <= 1
            assert bal["a"]["effective_founders_n"] == pytest.approx(bal["b"]["effective_founders_n"], rel=1e-9)

    # Zero-clone sensitivity branch on small pools (20 vs 70 -> k=20 founders, no tiling)
    st_a_sm = st_a._replace(alive=jnp.zeros((256,), dtype=jnp.bool_).at[:20].set(True))
    st_b_lg = st_b._replace(alive=jnp.zeros((256,), dtype=jnp.bool_).at[:70].set(True))
    prep_nc = run_cycle28a.prepare_mirrored_duel_pair(
        st_a_sm,
        params,
        st_b_lg,
        params,
        n_a=64,
        n_b=64,
        duel_params=params._replace(freeze_brain=1),
        shape=shape,
        sample_seed=2201001,
        perm_seed=2201002,
        world_seed=2201003,
        include_noclone_sensitivity=True,
    )
    assert prep_nc["k_founders"] == 20
    assert int(np.sum(np.asarray(prep_nc["nc_st_fwd"].alive))) == 40
    assert int(np.sum(np.asarray(prep_nc["nc_st_rev"].alive))) == 40


def test_t4_determinism_script_quick_and_all_field_sensitivity() -> None:
    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    params = make_preset("exp1a")
    st = init_world(shape, params, seed=2201, init_pop=24)
    snap_base = check_t4_determinism.state_snapshot(st, params)
    snap_same = check_t4_determinism.state_snapshot(st, params)
    assert snap_base == snap_same
    assert len(snap_base["field_digests"]) == len(st._fields)

    # Counterexamples: changing a single hidden value, rng_key bit, or cum_heat_out MUST change state_sha256
    st_hid = st._replace(hidden=st.hidden.at[0, 0].set(st.hidden[0, 0] + jnp.float32(1e-3)))
    snap_hid = check_t4_determinism.state_snapshot(st_hid, params)
    assert snap_hid["state_sha256"] != snap_base["state_sha256"]
    assert check_t4_determinism.diff_snapshots(snap_base, snap_hid) == ["hidden"]

    _, k_alt = jax.random.split(st.rng_key)
    st_rng = st._replace(rng_key=k_alt)
    snap_rng = check_t4_determinism.state_snapshot(st_rng, params)
    assert snap_rng["state_sha256"] != snap_base["state_sha256"]
    assert check_t4_determinism.diff_snapshots(snap_base, snap_rng) == ["rng_key"]

    st_heat = st._replace(cum_heat_out=st.cum_heat_out + jnp.float32(0.01))
    snap_heat = check_t4_determinism.state_snapshot(st_heat, params)
    assert snap_heat["state_sha256"] != snap_base["state_sha256"]
    assert "cum_heat_out" in check_t4_determinism.diff_snapshots(snap_base, snap_heat)

    out = check_t4_determinism.run_determinism_check(quick=True)
    assert out["determinism_ok"] is True
    assert out["conditions"]["deadzone_gate"]["determinism_ok"] is True
    assert out["conditions"]["continuous_gate_matched"]["determinism_ok"] is True


def test_phase1_noclone_payload_digest_and_failure_isolation(monkeypatch) -> None:
    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    params = make_preset("exp1a")
    st_a0 = init_world(shape, params, seed=301, init_pop=12)
    st_b0 = init_world(shape, params, seed=302, init_pop=12)
    body_a = np.asarray(st_a0.body_genes, dtype=np.float32).copy()
    body_b = np.asarray(st_b0.body_genes, dtype=np.float32).copy()
    body_a[:, 1] = 0.05
    body_b[:, 1] = 0.10
    st_a = st_a0._replace(
        alive=jnp.zeros((32,), dtype=jnp.bool_).at[:3].set(True), body_genes=jnp.asarray(body_a)
    )
    st_b = st_b0._replace(
        alive=jnp.zeros((32,), dtype=jnp.bool_).at[:7].set(True), body_genes=jnp.asarray(body_b)
    )
    duel_p = params._replace(freeze_brain=1, evolve_sensor_gates=0)

    # Normal mirrored + noclone run (3 vs 7 pools, 8 slots -> primary 16 agents, noclone 6 agents)
    res_ok = run_cycle28a._run_mirrored_duel_pair(
        st_a,
        params,
        st_b,
        params,
        n_a=8,
        n_b=8,
        duel_params=duel_p,
        shape=shape,
        ticks=10,
        seed=2201,
        pair_idx=0,
        include_noclone_sensitivity=True,
    )
    assert res_ok["pair_status"] == "complete_pair"
    nc = res_ok["noclone_sensitivity"]
    assert nc["k_founders"] == 3
    assert nc["pair_status"] == "complete_pair"
    assert nc["invariants_ok"] is True
    assert nc["base_founders_digest_a"] == res_ok["base_founders_digest_a"]
    assert nc["founders_digest_a"] != res_ok["founders_digest_a"]
    assert nc["fwd"]["founders_digest_a"] == nc["founders_digest_a"]
    assert nc["rev"]["founders_digest_a"] == nc["founders_digest_a"]

    # Verify exact initial payload sizes (primary 16 vs noclone 6)
    prep_check = run_cycle28a.prepare_mirrored_duel_pair(
        st_a, params, st_b, params, n_a=8, n_b=8, duel_params=duel_p, shape=shape,
        sample_seed=2201001, perm_seed=2201002, world_seed=2201003, include_noclone_sensitivity=True,
    )
    assert int(np.sum(np.asarray(prep_check["st_fwd"].alive))) == 16
    assert int(np.sum(np.asarray(prep_check["nc_st_fwd"].alive))) == 6

    # Fault injected ONLY on call #3 (noclone fwd arena): sensitivity fails explicitly, primary share unchanged
    orig_check = run_cycle28a.check_physical_invariants
    calls = {"n": 0}

    def _fail_only_noclone(chunk_stats, rel_residual, init_total_energy=None, tol=1e-4, chunk_start_tick=None):
        calls["n"] += 1
        res = orig_check(
            chunk_stats, rel_residual, init_total_energy=init_total_energy, tol=tol, chunk_start_tick=chunk_start_tick
        )
        if calls["n"] == 3:
            return {**res, "ok": False, "first_bad_field": "injected_noclone_fail", "reasons": ["injected"]}
        return res

    monkeypatch.setattr(run_cycle28a, "check_physical_invariants", _fail_only_noclone)
    res_nc_bad = run_cycle28a._run_mirrored_duel_pair(
        st_a,
        params,
        st_b,
        params,
        n_a=8,
        n_b=8,
        duel_params=duel_p,
        shape=shape,
        ticks=10,
        seed=2201,
        pair_idx=0,
        include_noclone_sensitivity=True,
    )
    assert res_nc_bad["pair_status"] == "complete_pair"
    assert res_nc_bad["pair_mean_shA"] == pytest.approx(res_ok["pair_mean_shA"], abs=1e-12)
    assert res_nc_bad["noclone_sensitivity"]["pair_status"] == "invalid_invariants"
    assert res_nc_bad["noclone_sensitivity"]["invariants_ok"] is False
    assert res_nc_bad["noclone_sensitivity"]["pair_mean_shA"] is None


def test_phase1_training_cache_reuse_boundary(tmp_path: Path, monkeypatch) -> None:
    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    cp = make_preset("exp1a")
    out_dir = tmp_path / "train_cache"
    train_d = get_code_digest(ROOT)

    chunk_calls = {"n": 0}
    orig_run_chunk = c28a_train.run_chunk

    def _spy_chunk(st, params, shape_arg, steps):
        chunk_calls["n"] += 1
        return orig_run_chunk(st, params, shape_arg, steps)

    monkeypatch.setattr(c28a_train, "run_chunk", _spy_chunk)

    # 1. Cold run trains seed 2201 with chunk=20 (2 chunks)
    _, r1 = c28a_train.run_or_load_c28a_training_seed(
        "full_raw", cp, shape, 2201, 24, 40, 20, "quick", "test", train_d, out_dir
    )
    assert chunk_calls["n"] == 2

    # 2. Eval-only rerun (same train_d & chunk=20) reuses cache cleanly (0 chunk calls)
    _, r2 = c28a_train.run_or_load_c28a_training_seed(
        "full_raw", cp, shape, 2201, 24, 40, 20, "quick", "test", train_d, out_dir
    )
    assert chunk_calls["n"] == 2
    assert r1 == r2

    # 3. Changing chunk-size (20 -> 10) or modifying c28a_train digest rejects/bypasses old cache!
    _, _ = c28a_train.run_or_load_c28a_training_seed(
        "full_raw", cp, shape, 2201, 24, 40, 10, "quick", "test", train_d, out_dir
    )
    assert chunk_calls["n"] == 6  # 4 more chunks at chunk=10

    _, _ = c28a_train.run_or_load_c28a_training_seed(
        "full_raw", cp, shape, 2201, 24, 40, 20, "quick", "test", "modified_train_digest", out_dir
    )
    assert chunk_calls["n"] == 8  # 2 more chunks when c28a_train code digest changed


def test_r14_zero_variance_seed_ttest_returns_null_not_one_and_c30_nan(monkeypatch) -> None:
    res_eff = summarize_seed_level_stats([1.0, 1.0, 1.0], popmean=0.5)
    assert res_eff["seed_level_mean_shA"] == 1.0
    assert res_eff["seed_level_ttest_vs_05_p"] is None
    assert res_eff["seed_level_ttest_note"] == "zero_variance_nonzero_effect"

    res_null = summarize_seed_level_stats([0.5, 0.5, 0.5], popmean=0.5)
    assert res_null["seed_level_ttest_vs_05_p"] is None
    assert res_null["seed_level_ttest_note"] == "zero_variance_at_null"

    monkeypatch.setattr(sys, "argv", ["run_cycle30.py", "--toxin-damage", "nan"])
    with pytest.raises(ValueError, match="finite and non-negative"):
        run_cycle30.main()
