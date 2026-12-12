"""Regression tests for P0 red-team audit fixes (R1-R7, G5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.arena import _run_arena_rollout
from evo_lab.analysis.cic import _rollout_isolated_agents
from evo_lab.analysis.diagnostics import load_checkpoint_for_resume
from evo_lab.analysis.experiment_utils import (
    build_shuffled_mixed_state,
    check_physical_invariants,
    classify_duel_outcome,
    get_code_digest,
    load_verified_checkpoint,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    sample_trophic_pool,
    save_checkpoint_bundle,
    save_checkpoint_with_meta,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.io.recorder import RunRecorder
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.state import StepStats
from evo_lab.sim.world import build_observations, compute_total_energy, init_world, run_chunk, step_world
from evo_lab.analysis.tox_eval import predator_aposematism_probe, run_or_load_tox_seed


def test_r3_reproduction_fairness_six_parents_and_clone_symmetry() -> None:
    shape = WorldShape(max_agents=8, grid_size=8, world_size=64.0)
    params = make_preset("closed_box")._replace(
        basal_cost_coeff=0.0,
        move_cost_coeff=0.0,
        bite_cost_coeff=0.0,
        emit_cost_coeff=0.0,
        graze_rate=0.0,
        bite_power=0.0,
        freeze_brain=1,
        freeze_size=1,
        mutation_std_body=0.0,
        mutation_std_hue=0.0,
        alpha_jump_prob=0.0,
    )
    base = init_world(shape, params, seed=1, init_pop=6)
    alive_6 = jnp.array([True] * 6 + [False, False], dtype=jnp.bool_)
    body_6 = jnp.broadcast_to(jnp.array([[2.0, 0.05, 0.45, 0.35]], dtype=jnp.float32), (8, 4))
    energy_6 = jnp.array([45.0] * 6 + [0.0, 0.0], dtype=jnp.float32)
    zero_w = jnp.zeros_like(base.brain_weights)
    pos_6 = jnp.array([[10.0 + i * 8.0, 32.0] for i in range(6)] + [[0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)

    for order_clades in ([1, 1, 1, 2, 2, 2, 0, 0], [2, 2, 2, 1, 1, 1, 0, 0]):
        c1_births = 0
        c2_births = 0
        for s in range(60):
            st = base._replace(
                alive=alive_6,
                pos=pos_6,
                vel=jnp.zeros_like(base.vel),
                body_genes=body_6,
                energy=energy_6,
                brain_weights=zero_w,
                clade_id=jnp.array(order_clades, dtype=jnp.int32),
                rng_key=jrandom.PRNGKey(s + 500),
                cum_solar_in=jnp.float32(0.0),
                cum_solar_comp=jnp.float32(0.0),
                cum_heat_out=jnp.float32(0.0),
                cum_heat_comp=jnp.float32(0.0),
            )
            st = st._replace(initial_total_energy=compute_total_energy(st, params))
            st_next, stats = step_world(st, params, shape)
            assert int(stats.repro_contention) == 1
            born_mask = np.asarray(st_next.alive) & (~np.asarray(alive_6))
            assert int(np.sum(born_mask)) == 2
            born_clades = np.asarray(st_next.clade_id)[born_mask]
            c1_births += int(np.sum(born_clades == 1))
            c2_births += int(np.sum(born_clades == 2))
        frac_c1 = c1_births / float(c1_births + c2_births)
        assert 0.35 <= frac_c1 <= 0.65

    # Multi-seed homogeneous clone duel under saturation: swapped placements stay symmetric
    d_shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    d_params = make_preset("exp1a")
    src = init_world(d_shape, d_params, seed=42, init_pop=16)
    src, _ = run_chunk(src, d_params, d_shape, 40)
    idx_16 = np.flatnonzero(np.asarray(src.alive))[:16]
    if idx_16.size < 16:
        idx_16 = np.resize(np.flatnonzero(np.asarray(src.alive)), 16)

    sh_fwd = []
    sh_rev = []
    for k in range(6):
        st_f = build_shuffled_mixed_state(
            cohorts=[
                {"clade_label": 1, "state": src, "indices": idx_16},
                {"clade_label": 2, "state": src, "indices": idx_16},
            ],
            params=d_params,
            shape=d_shape,
            seed=700 + k,
        )
        st_r = build_shuffled_mixed_state(
            cohorts=[
                {"clade_label": 2, "state": src, "indices": idx_16},
                {"clade_label": 1, "state": src, "indices": idx_16},
            ],
            params=d_params,
            shape=d_shape,
            seed=800 + k,
        )
        end_f, _ = run_chunk(st_f, d_params, d_shape, 80)
        end_r, _ = run_chunk(st_r, d_params, d_shape, 80)
        for arr_out, end_st in [(sh_fwd, end_f), (sh_rev, end_r)]:
            al = np.asarray(end_st.alive, dtype=bool)
            cl = np.asarray(end_st.clade_id, dtype=np.int32)
            n1 = int(np.sum(al & (cl == 1)))
            n2 = int(np.sum(al & (cl == 2)))
            arr_out.append(n1 / max(1, n1 + n2))

    assert 0.30 <= float(np.mean(sh_fwd)) <= 0.70
    assert 0.30 <= float(np.mean(sh_rev)) <= 0.70
    assert abs(float(np.mean(sh_fwd)) - float(np.mean(sh_rev))) < 0.25


def test_r4_resume_exact_trajectory_continuity(tmp_path: Path) -> None:
    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    params = make_preset("exp1a")._replace(evolve_sensor_gates=1, evolve_toxin=1, oasis_drift_period=800.0)
    s0 = init_world(shape, params, seed=71, init_pop=16)

    s_cont, _ = run_chunk(s0, params, shape, 1000)

    s_500, _ = run_chunk(s0, params, shape, 500)
    rec = RunRecorder(tmp_path, "exp1a", 71, shape, params)
    rec.save_checkpoint(s_500)
    rec.finalize()

    s_res_cont = load_checkpoint_for_resume(
        tmp_path / "checkpoint_final.npz",
        shape,
        params,
        seed=None,
        reset_accounting=True,
    )
    assert int(s_res_cont.tick) == 500
    s_split_1000, stats_split = run_chunk(s_res_cont, params, shape, 500)
    m_split = compute_metrics(s_split_1000, stats_split, params, shape.world_size)
    assert abs(m_split["rel_energy_residual"]) < 1e-5

    assert int(s_split_1000.tick) == int(s_cont.tick) == 1000
    np.testing.assert_array_equal(np.asarray(s_split_1000.alive), np.asarray(s_cont.alive))
    np.testing.assert_array_equal(np.asarray(s_split_1000.agent_id), np.asarray(s_cont.agent_id))
    np.testing.assert_array_equal(np.asarray(s_split_1000.birth_tick), np.asarray(s_cont.birth_tick))
    np.testing.assert_allclose(np.asarray(s_split_1000.pos), np.asarray(s_cont.pos), atol=1e-6)
    np.testing.assert_allclose(np.asarray(s_split_1000.energy), np.asarray(s_cont.energy), atol=1e-5)
    np.testing.assert_allclose(np.asarray(s_split_1000.body_genes), np.asarray(s_cont.body_genes), atol=1e-6)
    np.testing.assert_allclose(np.asarray(s_split_1000.carrying_cap), np.asarray(s_cont.carrying_cap), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(s_split_1000.rng_key), np.asarray(s_cont.rng_key))

    # Even with explicit new seed override, tick & survivor ages stay continuous (never reset to 0)
    s_res_seed = load_checkpoint_for_resume(tmp_path / "checkpoint_final.npz", shape, params, seed=92)
    assert int(s_res_seed.tick) == 500
    alive_res = np.asarray(s_res_seed.alive, dtype=bool)
    ages = int(s_res_seed.tick) - np.asarray(s_res_seed.birth_tick)[alive_res]
    assert float(np.mean(ages)) > 0.0


def test_r6_physical_nonnegativity_mutual_kill_and_grazing_stress() -> None:
    # 1. Mutual lethal toxic bite with kill_meat_fraction=1.0
    shape = WorldShape(max_agents=16, grid_size=8, world_size=64.0)
    ptox = make_preset("closed_box")._replace(
        basal_cost_coeff=0.0,
        move_cost_coeff=0.0,
        bite_cost_coeff=0.0,
        emit_cost_coeff=0.0,
        graze_rate=0.0,
        kill_meat_fraction=1.0,
        evolve_toxin=1,
        toxin_damage_coeff=5.0,
        corpse_recycle_ratio=0.5,
    )
    s0 = init_world(shape, ptox, seed=93, init_pop=2)
    n = shape.max_agents
    w_dim = s0.brain_weights.shape[1]
    w_bite = jnp.zeros((n, w_dim), dtype=jnp.float32).at[:2, -10:].set(5.0)
    s_pair = s0._replace(
        alive=jnp.zeros((n,), dtype=jnp.bool_).at[:2].set(True),
        pos=jnp.zeros((n, 2), dtype=jnp.float32).at[0].set(jnp.array([32.0, 32.0])).at[1].set(jnp.array([33.0, 32.0])),
        heading=jnp.zeros((n,), dtype=jnp.float32).at[0].set(0.0).at[1].set(jnp.pi),
        body_genes=s0.body_genes.at[0].set(jnp.array([1.2, 0.95, 0.4, 0.2])).at[1].set(jnp.array([1.2, 0.95, 0.4, 0.8])),
        energy=jnp.zeros((n,), dtype=jnp.float32).at[:2].set(2.0),
        toxin_gene=jnp.zeros((n,), dtype=jnp.float32).at[:2].set(1.0),
        brain_weights=w_bite,
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
    )
    s_pair = s_pair._replace(initial_total_energy=compute_total_energy(s_pair, ptox))
    _, stats_p = step_world(s_pair, ptox, shape)
    assert float(stats_p.min_corpse_heat) >= -1e-9
    assert float(stats_p.min_cell_r) >= -1e-9
    assert int(stats_p.bite_hits) == 2
    assert float(stats_p.poison_dmg) > 0.0
    assert abs(float(stats_p.energy_residual)) / float(s_pair.initial_total_energy) < 1e-5

    # 2. 512 agents on one cell competing for 0.3 resource in closed box (5 steps)
    g_shape = WorldShape(max_agents=512, grid_size=8, world_size=64.0)
    g_params = make_preset("closed_box")._replace(graze_rate=2.0, bite_power=0.0)
    sg = init_world(g_shape, g_params, seed=94, init_pop=512)
    r_low = sg.grid.at[0].set(0.3)
    sg = sg._replace(
        pos=jnp.broadcast_to(jnp.array([[36.0, 36.0]], dtype=jnp.float32), (512, 2)),
        grid=r_low,
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
    )
    sg = sg._replace(initial_total_energy=compute_total_energy(sg, g_params))
    sg_end, g_stats = run_chunk(sg, g_params, g_shape, 5)
    m_g = compute_metrics(sg_end, g_stats, g_params, g_shape.world_size)
    inv_g = check_physical_invariants(
        g_stats, m_g["rel_energy_residual"], init_total_energy=float(sg.initial_total_energy)
    )
    assert inv_g["ok"] is True
    assert inv_g["min_graze_flow"] >= 0.0
    assert inv_g["min_cell_r"] >= 0.0
    assert inv_g["min_corpse_heat"] >= 0.0


def test_r7_metric_window_exact_pop_delta(tmp_path: Path, monkeypatch) -> None:
    from evo_lab import run as evo_run

    out_dir = tmp_path / "r7_run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evo_lab.run",
            "--experiment",
            "exp1a",
            "--ticks",
            "60",
            "--seed",
            "17",
            "--max-agents",
            "32",
            "--init-pop",
            "16",
            "--chunk-size",
            "10",
            "--metric-interval",
            "30",
            "--out",
            str(out_dir),
            "--no-frames",
        ],
    )
    evo_run.main()

    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 2
    prev_pop = 16
    for row in rows:
        assert int(row["pop"]) - prev_pop == int(row["births"]) - int(row["deaths"])
        prev_pop = int(row["pop"])


def test_g5_memoryless_brain_in_cic_and_arena() -> None:
    shape = WorldShape(max_agents=16, grid_size=16, world_size=128.0)
    p_memless = make_preset("smoke")._replace(memoryless_brain=1)
    p_memful = make_preset("smoke")._replace(memoryless_brain=0)

    n_in = shape.obs_dim * shape.hidden_dim
    n_rec = shape.hidden_dim * shape.hidden_dim
    n_out = shape.hidden_dim * shape.act_dim
    w_in = np.zeros((shape.obs_dim, shape.hidden_dim), dtype=np.float32)
    w_in[23, 0] = 0.8  # constant bias input
    w_rec = np.eye(shape.hidden_dim, dtype=np.float32) * 0.9
    b_h = np.zeros(shape.hidden_dim, dtype=np.float32)
    log_tau = np.full(shape.hidden_dim, 0.5, dtype=np.float32)
    w_out = np.zeros((shape.hidden_dim, shape.act_dim), dtype=np.float32)
    w_out[0, 0] = 2.5  # drive thrust monotonically when hidden grows
    b_out = np.zeros(shape.act_dim, dtype=np.float32)
    w_rec_on = np.concatenate([w_in.ravel(), w_rec.ravel(), b_h, log_tau, w_out.ravel(), b_out])
    w_rec_off = np.concatenate([w_in.ravel(), np.zeros_like(w_rec).ravel(), b_h, log_tau, w_out.ravel(), b_out])
    m = 4
    wt_on = jnp.broadcast_to(jnp.asarray(w_rec_on), (m, w_rec_on.size))
    wt_off = jnp.broadcast_to(jnp.asarray(w_rec_off), (m, w_rec_off.size))
    body = jnp.broadcast_to(jnp.array([[2.0, 0.05, 0.4, 0.35]], dtype=jnp.float32), (m, 4))
    e0 = jnp.full((m,), 10.0, dtype=jnp.float32)
    h0 = jnp.zeros((m, shape.hidden_dim), dtype=jnp.float32)
    g0 = jnp.ones((m, 4), dtype=jnp.float32)

    # Under memoryless_brain=1, turning on recurrent weights w_rec produces 0.0 change vs w_rec=0
    seq_less_on = np.asarray(_rollout_isolated_agents(wt_on, body, e0, h0, g0, p_memless, shape, 0, 0, 6))
    seq_less_off = np.asarray(_rollout_isolated_agents(wt_off, body, e0, h0, g0, p_memless, shape, 0, 0, 6))
    seq_ful_on = np.asarray(_rollout_isolated_agents(wt_on, body, e0, h0, g0, p_memful, shape, 0, 0, 6))
    assert float(np.max(np.abs(seq_less_on - seq_less_off))) == 0.0
    assert float(np.max(np.abs(seq_less_on[:, 4, :] - seq_less_on[:, 0, :]))) == 0.0
    assert float(np.max(np.abs(seq_ful_on[:, 4, :] - seq_ful_on[:, 0, :]))) > 0.05

    fr_less_on, _ = _run_arena_rollout(wt_on, body, e0, p_memless, shape, "plume", steps=8, gates=g0)
    fr_less_off, _ = _run_arena_rollout(wt_off, body, e0, p_memless, shape, "plume", steps=8, gates=g0)
    fr_ful_on, _ = _run_arena_rollout(wt_on, body, e0, p_memful, shape, "plume", steps=8, gates=g0)
    assert float(np.max(np.abs(fr_less_on - fr_less_off))) == 0.0
    assert float(np.max(np.abs(fr_ful_on - fr_less_on))) > 0.05


def test_r1_r2_experiment_utils_and_aposematism_guardrails(tmp_path: Path) -> None:
    shape = WorldShape(max_agents=16, grid_size=8, world_size=64.0)
    params = make_preset("exp1a")._replace(evolve_toxin=1, toxin_cost_coeff=0.015, toxin_damage_coeff=2.5)
    st = init_world(shape, params, seed=11, init_pop=8)
    body = np.asarray(st.body_genes).copy()
    body[:, 1] = 0.05  # zero predators!
    st_no_prd = st._replace(body_genes=jnp.asarray(body), toxin_gene=jnp.zeros((shape.max_agents,), dtype=jnp.float32))

    samp = sample_trophic_pool(st_no_prd, "predator", 4, np.random.default_rng(0))
    assert samp["ok"] is False and samp["reason"] == "insufficient_predator_pool"

    dbl = classify_duel_outcome(0, 0, 0.5)
    assert dbl["status"] == "double_extinction" and dbl["share_a"] is None

    fp1, meta1 = make_run_fingerprint("strong", params, shape, 11, 8, 0, "test")
    cdir = tmp_path / f"strong_s11_{fp1}"
    save_checkpoint_with_meta(st_no_prd, cdir, meta1)
    loaded = load_verified_checkpoint(cdir, shape, params, fp1)
    assert int(loaded.tick) == 0

    # Meta claiming 100 ticks while archive is at tick 0 must be rejected
    fp_100, _ = make_run_fingerprint("strong", params, shape, 11, 8, 100, "test")
    meta_bad_tick = {**meta1, "fingerprint": fp_100, "ticks": 100}
    cdir_bad = tmp_path / f"strong_badtick_{fp_100}"
    save_checkpoint_with_meta(st_no_prd, cdir_bad, meta_bad_tick)
    with pytest.raises(ValueError, match="actual tick mismatch"):
        load_verified_checkpoint(cdir_bad, shape, params, fp_100, expected_ticks=100)

    mild_params = params._replace(toxin_cost_coeff=0.008, toxin_damage_coeff=1.2)
    fp2, _ = make_run_fingerprint("mild", mild_params, shape, 11, 8, 0, "test")
    with pytest.raises(ValueError):
        load_verified_checkpoint(cdir, shape, mild_params, fp2)

    dummy_stats = StepStats(
        pop=jnp.array([8]),
        graze_flow=jnp.array([0.1]),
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
        min_graze_flow=jnp.array([0.1]),
        max_abs_step_residual=jnp.array([1.427e-5]),
        poison_deaths_overlap=jnp.array([0]),
        poison_threshold_hits=jnp.array([0]),
        predator_assim_flow=jnp.array([0.0]),
        predator_on_grazer_assim=jnp.array([0.0]),
    )
    inv = check_physical_invariants(dummy_stats, -1.427e-5, init_total_energy=1000.0)
    assert inv["ok"] is True and inv["abs_rel_residual"] == pytest.approx(1.427e-5, rel=0, abs=1e-12)

    # Zero-toxin prey + 4 predators must NOT report empirical_aposematism_valid=True
    body_p = body.copy()
    body_p[:4, 1] = 0.90
    st_zero_tox = st_no_prd._replace(body_genes=jnp.asarray(body_p))
    probe = predator_aposematism_probe(st_zero_tox, params, shape, seed=5)
    assert probe["empirical_aposematism_valid"] is False
    assert probe["pal_minus_tox_bite"] is None


def test_r5_strict_trophic_bimodality_filter() -> None:
    shape = WorldShape(max_agents=128, grid_size=16, world_size=128.0)
    params = make_preset("exp1a")
    s0 = init_world(shape, params, seed=55, init_pop=128)
    rng = np.random.default_rng(55)
    dummy_stats = StepStats(
        pop=jnp.array([128]),
        graze_flow=jnp.array([10.0]),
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
        min_graze_flow=jnp.array([10.0]),
        max_abs_step_residual=jnp.array([0.0]),
        poison_deaths_overlap=jnp.array([0]),
        poison_threshold_hits=jnp.array([0]),
        predator_assim_flow=jnp.array([0.0]),
        predator_on_grazer_assim=jnp.array([0.0]),
    )

    for alpha_arr in [rng.beta(2.0, 2.0, size=128), rng.uniform(0.0, 1.0, size=128)]:
        body = np.asarray(s0.body_genes).copy()
        body[:, 1] = alpha_arr.astype(np.float32)
        m = compute_metrics(s0._replace(body_genes=jnp.asarray(body)), dummy_stats, params, shape.world_size)
        assert m["trophic_bimodal_strict"] is False

    body_bi = np.asarray(s0.body_genes).copy()
    body_bi[:80, 1] = 0.05
    body_bi[80:, 1] = 0.90
    pred_stats = dummy_stats._replace(
        predation_flow=jnp.array([3.0]),
        predator_assim_flow=jnp.array([2.0]),
        predator_on_grazer_assim=jnp.array([2.0]),
    )
    m_bi = compute_metrics(s0._replace(body_genes=jnp.asarray(body_bi)), pred_stats, params, shape.world_size)
    assert m_bi["trophic_bimodal_strict"] is True


def test_p01_cache_cold_warm_partial_identity_and_tamper_rejection(tmp_path: Path) -> None:
    digest = get_code_digest(ROOT)
    assert len(digest) == 16 and digest != "no_git" and digest != "unknown"

    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    params = make_preset("exp1a")._replace(
        evolve_toxin=1,
        init_toxin=0.1,
        mutation_std_toxin=0.06,
        toxin_cost_coeff=0.015,
        toxin_damage_coeff=2.5,
    )
    out_dir = tmp_path / "cache_test"

    _, cold_2101 = run_or_load_tox_seed(
        "tox_strong", params, shape, 2101, 24, 30, 15, "p01_test", "p01", digest, out_dir, 16
    )
    _, cold_2102 = run_or_load_tox_seed(
        "tox_strong", params, shape, 2102, 24, 30, 15, "p01_test", "p01", digest, out_dir, 16
    )

    # Full cache hit must match cold scientific fields identically
    _, warm_2101 = run_or_load_tox_seed(
        "tox_strong", params, shape, 2101, 24, 30, 15, "p01_test", "p01", digest, out_dir, 16
    )
    _, warm_2102 = run_or_load_tox_seed(
        "tox_strong", params, shape, 2102, 24, 30, 15, "p01_test", "p01", digest, out_dir, 16
    )
    assert warm_2101 == cold_2101
    assert warm_2102 == cold_2102

    # Delete 1 seed's cache -> partial hit + recomputed seed must both match cold bit-for-bit
    fp_2102, meta_2102 = make_run_fingerprint(
        "tox_strong", params, shape, 2102, 24, 30, "p01_test", git_sha="p01", code_digest=digest
    )
    cdir_2102 = out_dir / f"tox_strong_s2102_{fp_2102}"
    import shutil

    shutil.rmtree(cdir_2102)
    _, part_2101 = run_or_load_tox_seed(
        "tox_strong", params, shape, 2101, 24, 30, 15, "p01_test", "p01", digest, out_dir, 16
    )
    _, part_2102 = run_or_load_tox_seed(
        "tox_strong", params, shape, 2102, 24, 30, 15, "p01_test", "p01", digest, out_dir, 16
    )
    assert part_2101 == cold_2101
    assert part_2102 == cold_2102

    # Missing COMPLETE (e.g. failed invariants) must reject bundle loading
    cdir_fail = tmp_path / "fail_bundle"
    st_f = init_world(shape, params, seed=2103, init_pop=16)
    save_checkpoint_bundle(st_f, cdir_fail, meta_2102, {"pop": 16}, invariants_ok=False)
    assert not (cdir_fail / "COMPLETE").exists()
    with pytest.raises(FileNotFoundError):
        load_verified_checkpoint_bundle(cdir_fail, shape, params, fp_2102, expected_ticks=30)

    # Tampered NPZ bytes must fail SHA-256 verification
    (cdir_2102 / "checkpoint_final.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="ckpt_sha256"):
        load_verified_checkpoint_bundle(cdir_2102, shape, params, fp_2102, expected_ticks=30)


def test_p01_effective_gate_unity_and_fixed_low_gain() -> None:
    shape = WorldShape(max_agents=16, grid_size=8, world_size=64.0)
    p_full = make_preset("exp1a")._replace(evolve_sensor_gates=0, init_sensor_gate=0.2308)
    p_low = make_preset("exp1a")._replace(
        evolve_sensor_gates=1,
        mutation_std_gate=0.0,
        sensor_gate_deadzone=0.0,
        init_sensor_gate=0.2308,
        sense_cost_coeff=0.001,
    )
    p_high = p_low._replace(init_sensor_gate=1.0)

    s_full = init_world(shape, p_full, seed=31, init_pop=12)
    s_low = init_world(shape, p_low, seed=31, init_pop=12)
    s_high = init_world(shape, p_high, seed=31, init_pop=12)

    n = shape.max_agents
    dx = jnp.zeros((n, n), dtype=jnp.float32)
    dy = jnp.zeros((n, n), dtype=jnp.float32)
    dist = jnp.full((n, n), 10.0, dtype=jnp.float32)
    cos_rel = jnp.ones((n, n), dtype=jnp.float32)
    sin_rel = jnp.zeros((n, n), dtype=jnp.float32)
    alive = np.asarray(s_full.alive, dtype=bool)

    obs_full = np.asarray(build_observations(s_full, p_full, shape, dx, dy, dist, cos_rel, sin_rel))
    obs_low = np.asarray(build_observations(s_low, p_low, shape, dx, dy, dist, cos_rel, sin_rel))
    obs_high = np.asarray(build_observations(s_high, p_high, shape, dx, dy, dist, cos_rel, sin_rel))

    # evolve_sensor_gates=0 ignores init_sensor_gate=0.2308 and operates at full 1.0 in BOTH obs and metrics
    np.testing.assert_allclose(obs_full[alive], obs_high[alive], atol=1e-6)
    _, st_dummy = step_world(s_full, p_full, shape)
    m_full = compute_metrics(s_full, st_dummy, p_full, shape.world_size)
    assert m_full["gate_vis_mean"] == pytest.approx(1.0, abs=1e-6)
    assert m_full["visible_gate_vis_mean"] == pytest.approx(1.0, abs=1e-6)
    assert m_full["raw_gate_vis_mean"] == pytest.approx(0.2308, abs=1e-4)

    # Fixed low gain (evolve=1, mut=0, dz=0, init=0.2308) scales external 21 dims by exact 0.2308
    np.testing.assert_allclose(obs_low[alive, :21], 0.2308 * obs_high[alive, :21], atol=1e-6)
    np.testing.assert_allclose(obs_low[alive, 21:], obs_high[alive, 21:], atol=1e-6)
    m_low = compute_metrics(s_low, st_dummy, p_low, shape.world_size)
    assert m_low["gate_vis_mean"] == pytest.approx(0.2308, abs=1e-4)

    # Verify sensing cost scaling and zero drift after reproduction
    s_low_repro = s_low._replace(energy=jnp.where(s_low.alive, 46.0, 0.0))
    s_low_after, _ = step_world(s_low_repro, p_low, shape)
    gates_after = np.asarray(s_low_after.sensor_gates)[np.asarray(s_low_after.alive)]
    np.testing.assert_allclose(gates_after, 0.2308, atol=1e-6)

    p_zero_move = p_low._replace(basal_cost_coeff=0.0, move_cost_coeff=0.0, bite_cost_coeff=0.0, emit_cost_coeff=0.0, graze_rate=0.0, bite_power=0.0)
    s_low_c, _ = step_world(s_low._replace(brain_weights=jnp.zeros_like(s_low.brain_weights)), p_zero_move, shape)
    s_high_c, _ = step_world(s_high._replace(brain_weights=jnp.zeros_like(s_high.brain_weights)), p_zero_move._replace(init_sensor_gate=1.0), shape)
    loss_low = float(s_low.energy[0] - s_low_c.energy[0])
    loss_high = float(s_high.energy[0] - s_high_c.energy[0])
    assert loss_low == pytest.approx(0.2308 * loss_high, rel=1e-4)


def test_p01_extreme_cost_zero_neg_heat_poison_causality_and_fault_injection() -> None:
    shape = WorldShape(max_agents=8, grid_size=8, world_size=64.0)
    for e_init, b_coeff in [(4.2, 10.0), (20.01, 12.0)]:
        p = make_preset("closed_box")._replace(
            basal_cost_coeff=b_coeff, move_cost_coeff=0.0, bite_cost_coeff=0.0, emit_cost_coeff=0.0, graze_rate=0.0, bite_power=0.0
        )
        s0 = init_world(shape, p, seed=7, init_pop=1)
        s0 = s0._replace(
            body_genes=s0.body_genes.at[0].set(jnp.array([2.0, 0.05, 0.4, 0.35])),
            energy=jnp.zeros((8,), dtype=jnp.float32).at[0].set(e_init),
            cum_solar_in=jnp.float32(0.0),
            cum_solar_comp=jnp.float32(0.0),
            cum_heat_out=jnp.float32(0.0),
            cum_heat_comp=jnp.float32(0.0),
        )
        s0 = s0._replace(initial_total_energy=compute_total_energy(s0, p))
        _, st_stats = step_world(s0, p, shape)
        assert float(st_stats.min_corpse_heat) >= 0.0
        assert abs(float(st_stats.energy_residual)) / float(s0.initial_total_energy) < 1e-5

    # Poison causality tests
    ptox = make_preset("closed_box")._replace(
        basal_cost_coeff=0.0,
        move_cost_coeff=0.0,
        bite_cost_coeff=0.0,
        emit_cost_coeff=0.0,
        graze_rate=0.0,
        kill_meat_fraction=1.0,
        evolve_toxin=1,
        toxin_damage_coeff=5.0,
    )
    base = init_world(shape, ptox, seed=19, init_pop=2)
    w_dim = base.brain_weights.shape[1]
    w_bite = jnp.zeros((8, w_dim), dtype=jnp.float32).at[0, -10:].set(5.0)
    pos_2 = jnp.zeros((8, 2), dtype=jnp.float32).at[0].set(jnp.array([32.0, 32.0])).at[1].set(jnp.array([33.0, 32.0]))

    # (a) Mutual lethal bite: both die of bite -> poison_deaths == 0, overlap == 2
    s_mut = base._replace(
        alive=jnp.zeros((8,), dtype=jnp.bool_).at[:2].set(True),
        pos=pos_2,
        heading=jnp.zeros((8,), dtype=jnp.float32).at[0].set(0.0).at[1].set(jnp.pi),
        body_genes=base.body_genes.at[0].set(jnp.array([1.2, 0.95, 0.4, 0.2])).at[1].set(jnp.array([1.2, 0.95, 0.4, 0.8])),
        energy=jnp.zeros((8,), dtype=jnp.float32).at[:2].set(2.0),
        toxin_gene=jnp.zeros((8,), dtype=jnp.float32).at[:2].set(1.0),
        brain_weights=jnp.zeros((8, w_dim), dtype=jnp.float32).at[:2, -10:].set(5.0),
    )
    _, st_mut = step_world(s_mut, ptox, shape)
    assert int(st_mut.poison_deaths) == 0
    assert int(st_mut.poison_deaths_overlap) == 2

    # (b) One-way bite onto toxic prey killing predator solely via poison
    s_one = base._replace(
        alive=jnp.zeros((8,), dtype=jnp.bool_).at[:2].set(True),
        pos=pos_2,
        heading=jnp.zeros((8,), dtype=jnp.float32),  # agent 1 faces away, does not bite agent 0
        body_genes=base.body_genes.at[0].set(jnp.array([2.0, 0.95, 0.4, 0.2])).at[1].set(jnp.array([2.0, 0.05, 0.4, 0.6])),
        energy=jnp.zeros((8,), dtype=jnp.float32).at[0].set(5.0).at[1].set(40.0),
        toxin_gene=jnp.zeros((8,), dtype=jnp.float32).at[0].set(0.0).at[1].set(1.0),
        brain_weights=w_bite,
    )
    _, st_one = step_world(s_one, ptox, shape)
    assert int(st_one.poison_deaths) == 1
    assert int(st_one.poison_deaths_overlap) == 0
    assert float(st_one.poison_dmg) > 5.0

    # Fault injection on check_physical_invariants: spike step residual or NaN poison_dmg must fail ok
    inv_spike = check_physical_invariants(
        st_one._replace(max_abs_step_residual=jnp.array([1e6])) if hasattr(st_one, "_replace") else st_one,
        0.0,
        init_total_energy=1000.0,
    )
    assert inv_spike["ok"] is False
    inv_nan = check_physical_invariants(
        st_one._replace(poison_dmg=jnp.array([float("nan")])),
        0.0,
        init_total_energy=1000.0,
    )
    assert inv_nan["ok"] is False


def test_p01_run_nondivisible_chunk_hits_exact_intervals(tmp_path: Path, monkeypatch) -> None:
    from evo_lab import run as evo_run

    ticks_seen: dict[int, list[int]] = {}
    frames_seen: dict[int, list[int]] = {}
    for ch in (5, 6):
        out_dir = tmp_path / f"ch_{ch}"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evo_lab.run",
                "--experiment",
                "exp1a",
                "--ticks",
                "25",
                "--seed",
                "17",
                "--max-agents",
                "32",
                "--init-pop",
                "24",
                "--chunk-size",
                str(ch),
                "--metric-interval",
                "10",
                "--frame-interval",
                "10",
                "--out",
                str(out_dir),
            ],
        )
        evo_run.main()
        m_rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
        f_idx = json.loads((out_dir / "frame_index.json").read_text(encoding="utf-8"))
        ticks_seen[ch] = [int(r["tick"]) for r in m_rows]
        frames_seen[ch] = [int(r["tick"]) for r in f_idx]
        prev_pop = 24
        for r in m_rows:
            assert int(r["pop"]) - prev_pop == int(r["births"]) - int(r["deaths"])
            prev_pop = int(r["pop"])

    assert ticks_seen[5] == [10, 20, 25]
    assert ticks_seen[6] == [10, 20, 25]
    assert frames_seen[5] == [0, 10, 20, 25]
    assert frames_seen[6] == [0, 10, 20, 25]


def test_p01_r5_grazer_on_grazer_bite_not_strict_bimodal() -> None:
    shape = WorldShape(max_agents=8, grid_size=8, world_size=64.0)
    params = make_preset("closed_box")._replace(
        basal_cost_coeff=0.0,
        move_cost_coeff=0.0,
        bite_cost_coeff=0.0,
        emit_cost_coeff=0.0,
        graze_rate=0.5,
    )
    s0 = init_world(shape, params, seed=61, init_pop=8)
    w_dim = s0.brain_weights.shape[1]
    body = np.asarray(s0.body_genes).copy()
    body[:4, 0] = 2.0
    body[:4, 1] = 0.0  # 4 pure grazers
    body[4:, 0] = 2.0
    body[4:, 1] = 1.0  # 4 pure predators, completely idle
    pos = np.zeros((8, 2), dtype=np.float32)
    pos[0] = [20.0, 20.0]
    pos[1] = [21.0, 20.0]
    pos[2] = [5.0, 5.0]
    pos[3] = [50.0, 5.0]
    for i in range(4, 8):
        pos[i] = [5.0 + (i - 4) * 12.0, 50.0]
    # Only grazer 0 bites grazer 1
    w = jnp.zeros((8, w_dim), dtype=jnp.float32).at[0, -10:].set(5.0)
    st = s0._replace(
        pos=jnp.asarray(pos),
        heading=jnp.zeros((8,), dtype=jnp.float32),
        body_genes=jnp.asarray(body),
        brain_weights=w,
        energy=jnp.full((8,), 20.0, dtype=jnp.float32),
    )
    st_next, st_stats = step_world(st, params, shape)
    m = compute_metrics(st_next, st_stats, params, shape.world_size)
    assert m["predation_flow"] > 0.0
    assert m["predator_assim_flow"] == 0.0
    assert m["trophic_bimodal_strict"] is False

