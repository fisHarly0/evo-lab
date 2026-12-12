"""Cycle 28A-v2 Direction-1 mechanism decomposition runner.

Separates input scale imbalance, equal-total-RMS attenuation, overall gain
reduction, open-external-weight mutation count matching (NOT L1 amplitude),
continuous vs dead-zone gating (mutation-scale matched sigma=0.052),
interoceptive blind control, and minimal orthokinesis under zero sensory tax.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.diagnostics import evaluate_visual_counterfactuals
from evo_lab.analysis.experiment_utils import (
    audit_treatment_mechanics,
    bake_effective_sensory_weights,
    build_shuffled_mixed_state,
    calibrate_obs_group_scales,
    check_physical_invariants,
    classify_duel_outcome,
    compute_state_rel_energy_residual,
    get_code_digest,
    get_git_sha,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    sample_balanced_trophic_pair,
    save_checkpoint_bundle,
    summarize_duels_strict,
    summarize_seed_level_stats,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk

LOW_GAIN_EXACT = (0.5 - 0.35) / (1.0 - 0.35)  # 0.23076923076923078
DEADZONE_GATE_STD_MATCHED = 0.08 * (1.0 - 0.35)  # 0.052 matches effective active-zone mutation scale
EXT_MUT_MATCHED_RATE = 0.15 / 21.0  # matches 1-channel ortho_only open external weight count (2.4 vs 2.4)

PRIMARY_DUEL_PAIRS: list[tuple[str, str]] = [
    ("full_normalized", "full_total_rms_matched"),
    ("full_low_gain", "full_raw"),
    ("full_mutation_matched", "full_raw"),
    ("continuous_gate_matched", "full_low_gain"),
    ("deadzone_gate", "continuous_gate_matched"),
    ("ortho_only", "blind"),
]


def build_cycle28a_conditions(
    base_params: SimParams,
    calib_scales: dict[str, Any],
) -> list[tuple[str, SimParams]]:
    """Construct the 9 mechanism-decomposition conditions for Cycle 28A-v2."""
    p0 = base_params._replace(sense_cost_coeff=0.0)
    s_total = float(calib_scales["obs_scale_total_matched"])
    return [
        ("full_raw", p0._replace(evolve_sensor_gates=0)),
        (
            "full_normalized",
            p0._replace(
                evolve_sensor_gates=0,
                obs_scale_ortho=float(calib_scales["obs_scale_ortho"]),
                obs_scale_grad=float(calib_scales["obs_scale_grad"]),
                obs_scale_chem=float(calib_scales["obs_scale_chem"]),
                obs_scale_vis=float(calib_scales["obs_scale_vis"]),
            ),
        ),
        (
            "full_total_rms_matched",
            p0._replace(
                evolve_sensor_gates=0,
                obs_scale_ortho=s_total,
                obs_scale_grad=s_total,
                obs_scale_chem=1.0,
                obs_scale_vis=s_total,
            ),
        ),
        (
            "full_low_gain",
            p0._replace(
                evolve_sensor_gates=1,
                mutation_std_gate=0.0,
                sensor_gate_deadzone=0.0,
                init_sensor_gate=LOW_GAIN_EXACT,
            ),
        ),
        (
            "full_mutation_matched",
            p0._replace(
                evolve_sensor_gates=0,
                ext_input_mutation_rate=EXT_MUT_MATCHED_RATE,
            ),
        ),
        (
            "continuous_gate_matched",
            p0._replace(
                evolve_sensor_gates=1,
                sensor_gate_deadzone=0.0,
                init_sensor_gate=LOW_GAIN_EXACT,
                mutation_std_gate=0.08,
            ),
        ),
        (
            "deadzone_gate",
            p0._replace(
                evolve_sensor_gates=1,
                sensor_gate_deadzone=0.35,
                init_sensor_gate=0.5,
                mutation_std_gate=DEADZONE_GATE_STD_MATCHED,
            ),
        ),
        ("blind", p0._replace(evolve_sensor_gates=0, sensor_blind=1)),
        ("ortho_only", p0._replace(evolve_sensor_gates=0, obs_channel_mask=3)),
    ]


def _indices_digest(indices: np.ndarray) -> str:
    arr = np.asarray(indices, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:12]


def prepare_mirrored_duel_pair(
    state_a: WorldState,
    params_a: SimParams,
    state_b: WorldState,
    params_b: SimParams,
    n_a: int,
    n_b: int,
    duel_params: SimParams,
    shape: WorldShape,
    sample_seed: int,
    perm_seed: int,
    world_seed: int,
    include_noclone_sensitivity: bool = False,
) -> dict[str, Any]:
    """Sample balanced k=min(n, poolA, poolB) founders once and construct strictly mirrored states."""
    if int(n_a) != int(n_b):
        raise ValueError(f"Balanced mirrored duel requires n_a == n_b, got {n_a} vs {n_b}")
    n_slots = int(n_a)
    rng = np.random.default_rng(sample_seed)
    bal = sample_balanced_trophic_pair(state_a, state_b, "grazer", n_slots, rng, min_pool=2)
    init_share_a = 0.5
    if not bal["ok"]:
        return {
            "ok": False,
            "reason": bal["reason"],
            "init_share_a": init_share_a,
            "k_founders": bal["k_founders"],
            "pool_a": bal["pool_a"],
            "pool_b": bal["pool_b"],
            "uniq_a": 0,
            "uniq_b": 0,
            "unique_clades_a": 0,
            "unique_clades_b": 0,
            "copy_hist_a": {},
            "copy_hist_b": {},
            "max_copies_a": 0,
            "max_copies_b": 0,
            "clone_rate_a": 1.0,
            "clone_rate_b": 1.0,
            "effective_founders_n_a": 0.0,
            "effective_founders_n_b": 0.0,
            "base_founders_digest_a": None,
            "base_founders_digest_b": None,
            "founders_digest_a": None,
            "founders_digest_b": None,
        }

    sa = bal["a"]
    sb = bal["b"]
    idx_a = sa["indices"]
    idx_b = sb["indices"]
    w_a = bake_effective_sensory_weights(
        np.asarray(state_a.brain_weights, dtype=np.float32)[idx_a],
        np.asarray(state_a.sensor_gates, dtype=np.float32)[idx_a],
        params_a,
        obs_dim=shape.obs_dim,
        hidden_dim=shape.hidden_dim,
    )
    w_b = bake_effective_sensory_weights(
        np.asarray(state_b.brain_weights, dtype=np.float32)[idx_b],
        np.asarray(state_b.sensor_gates, dtype=np.float32)[idx_b],
        params_b,
        obs_dim=shape.obs_dim,
        hidden_dim=shape.hidden_dim,
    )
    coh_a = {"clade_label": 1, "state": state_a, "indices": idx_a, "gate_override": 1.0, "weights_override": w_a}
    coh_b = {"clade_label": 2, "state": state_b, "indices": idx_b, "gate_override": 1.0, "weights_override": w_b}

    st_fwd = build_shuffled_mixed_state(
        cohorts=[coh_a, coh_b],
        params=duel_params,
        shape=shape,
        seed=sample_seed,
        perm_seed=perm_seed,
        world_seed=world_seed,
    )
    st_rev = build_shuffled_mixed_state(
        cohorts=[coh_b, coh_a],
        params=duel_params,
        shape=shape,
        seed=sample_seed,
        perm_seed=perm_seed,
        world_seed=world_seed,
    )

    out: dict[str, Any] = {
        "ok": True,
        "init_share_a": init_share_a,
        "k_founders": int(bal["k_founders"]),
        "pool_a": sa["pool_size"],
        "pool_b": sb["pool_size"],
        "uniq_a": sa["unique_founders"],
        "uniq_b": sb["unique_founders"],
        "unique_clades_a": sa["unique_clades"],
        "unique_clades_b": sb["unique_clades"],
        "copy_hist_a": sa["copy_hist"],
        "copy_hist_b": sb["copy_hist"],
        "max_copies_a": sa["max_copies"],
        "max_copies_b": sb["max_copies"],
        "clone_rate_a": sa["clone_rate"],
        "clone_rate_b": sb["clone_rate"],
        "effective_founders_n_a": sa["effective_founders_n"],
        "effective_founders_n_b": sb["effective_founders_n"],
        "base_founders_digest_a": sa["base_founders_digest"],
        "base_founders_digest_b": sb["base_founders_digest"],
        "founders_digest_a": sa["founders_digest"],
        "founders_digest_b": sb["founders_digest"],
        "st_fwd": st_fwd,
        "st_rev": st_rev,
    }

    if include_noclone_sensitivity and int(bal["k_founders"]) < n_slots:
        bidx_a = sa["base_indices"]
        bidx_b = sb["base_indices"]
        bw_a = bake_effective_sensory_weights(
            np.asarray(state_a.brain_weights, dtype=np.float32)[bidx_a],
            np.asarray(state_a.sensor_gates, dtype=np.float32)[bidx_a],
            params_a,
            obs_dim=shape.obs_dim,
            hidden_dim=shape.hidden_dim,
        )
        bw_b = bake_effective_sensory_weights(
            np.asarray(state_b.brain_weights, dtype=np.float32)[bidx_b],
            np.asarray(state_b.sensor_gates, dtype=np.float32)[bidx_b],
            params_b,
            obs_dim=shape.obs_dim,
            hidden_dim=shape.hidden_dim,
        )
        nc_a = {"clade_label": 1, "state": state_a, "indices": bidx_a, "gate_override": 1.0, "weights_override": bw_a}
        nc_b = {"clade_label": 2, "state": state_b, "indices": bidx_b, "gate_override": 1.0, "weights_override": bw_b}
        nc_perm = int(perm_seed) + 2
        out["nc_st_fwd"] = build_shuffled_mixed_state(
            cohorts=[nc_a, nc_b],
            params=duel_params,
            shape=shape,
            seed=sample_seed,
            perm_seed=nc_perm,
            world_seed=world_seed,
        )
        out["nc_st_rev"] = build_shuffled_mixed_state(
            cohorts=[nc_b, nc_a],
            params=duel_params,
            shape=shape,
            seed=sample_seed,
            perm_seed=nc_perm,
            world_seed=world_seed,
        )
    return out


def _run_arena_state(
    st: WorldState,
    duel_params: SimParams,
    shape: WorldShape,
    ticks: int,
    init_share_a: float,
    flip_order: bool,
    pair_meta: dict[str, Any],
) -> dict[str, Any]:
    init_e = float(st.initial_total_energy)
    st_end, chunk_stats = run_chunk(st, duel_params, shape, ticks)
    rel_res = compute_state_rel_energy_residual(st_end, duel_params)
    inv = check_physical_invariants(
        chunk_stats, rel_res, init_total_energy=init_e, chunk_start_tick=0
    )

    alive_end = np.asarray(st_end.alive, dtype=bool)
    clades_end = np.asarray(st_end.clade_id, dtype=np.int32)
    cnt_a = int(np.sum(alive_end & (clades_end == 1)))
    cnt_b = int(np.sum(alive_end & (clades_end == 2)))
    if not inv["ok"]:
        status = "invalid_invariants"
        sh_a = None
        win_a = None
        exp_init = None
    else:
        outcome = classify_duel_outcome(cnt_a, cnt_b, init_share_a)
        status = outcome["status"]
        sh_a = outcome["share_a"]
        win_a = outcome["win_a"]
        exp_init = outcome["expanded_over_init"]

    return {
        "status": status,
        "init_share_a": init_share_a,
        "flip_order": flip_order,
        "nA": cnt_a,
        "nB": cnt_b,
        "shA": sh_a,
        "win_a": win_a,
        "expanded_over_init": exp_init,
        "k_founders": pair_meta["k_founders"],
        "pool_a": pair_meta["pool_a"],
        "uniq_a": pair_meta["uniq_a"],
        "max_copies_a": pair_meta["max_copies_a"],
        "clone_rate_a": pair_meta["clone_rate_a"],
        "effective_founders_n_a": pair_meta["effective_founders_n_a"],
        "pool_b": pair_meta["pool_b"],
        "uniq_b": pair_meta["uniq_b"],
        "max_copies_b": pair_meta["max_copies_b"],
        "clone_rate_b": pair_meta["clone_rate_b"],
        "effective_founders_n_b": pair_meta["effective_founders_n_b"],
        "base_founders_digest_a": pair_meta["base_founders_digest_a"],
        "base_founders_digest_b": pair_meta["base_founders_digest_b"],
        "founders_digest_a": pair_meta["founders_digest_a"],
        "founders_digest_b": pair_meta["founders_digest_b"],
        "abs_rr": inv["abs_rel_residual"],
        "step_rel_rr": inv["max_abs_step_rel_residual"],
        "min_cell_r": inv["min_cell_r"],
        "min_corpse_heat": inv["min_corpse_heat"],
        "min_graze_flow": inv["min_graze_flow"],
        "invariants_ok": inv["ok"],
        "first_bad_field": inv.get("first_bad_field"),
        "first_bad_step_offset": inv.get("first_bad_step_offset"),
        "first_bad_tick": inv.get("first_bad_tick"),
    }


def _run_mirrored_duel_pair(
    state_a: WorldState,
    params_a: SimParams,
    state_b: WorldState,
    params_b: SimParams,
    n_a: int,
    n_b: int,
    duel_params: SimParams,
    shape: WorldShape,
    ticks: int,
    seed: int,
    pair_idx: int,
    include_noclone_sensitivity: bool = False,
) -> dict[str, Any]:
    sample_seed = int(seed) * 1000 + int(pair_idx) * 10 + 1
    perm_seed = int(seed) * 1000 + int(pair_idx) * 10 + 2
    world_seed = int(seed) * 1000 + int(pair_idx) * 10 + 3
    prep = prepare_mirrored_duel_pair(
        state_a,
        params_a,
        state_b,
        params_b,
        n_a,
        n_b,
        duel_params,
        shape,
        sample_seed,
        perm_seed,
        world_seed,
        include_noclone_sensitivity=include_noclone_sensitivity,
    )
    if not prep["ok"]:
        stub = {
            "status": "not_evaluable",
            "reason": prep["reason"],
            "init_share_a": prep["init_share_a"],
            "nA": None,
            "nB": None,
            "shA": None,
            "win_a": None,
            "expanded_over_init": None,
            "k_founders": prep["k_founders"],
            "pool_a": prep["pool_a"],
            "pool_b": prep["pool_b"],
            "uniq_a": prep["uniq_a"],
            "uniq_b": prep["uniq_b"],
            "abs_rr": None,
            "step_rel_rr": None,
            "invariants_ok": None,
        }
        fwd = {**stub, "flip_order": False, "side": "fwd"}
        rev = {**stub, "flip_order": True, "side": "rev"}
        return {
            "pair_idx": pair_idx,
            "sample_seed": sample_seed,
            "perm_seed": perm_seed,
            "world_seed": world_seed,
            "pair_status": "not_evaluable",
            "pair_mean_shA": None,
            "k_founders": prep["k_founders"],
            "pool_a": prep["pool_a"],
            "pool_b": prep["pool_b"],
            "founders_digest_a": None,
            "founders_digest_b": None,
            "fwd": fwd,
            "rev": rev,
        }

    fwd = _run_arena_state(
        prep["st_fwd"], duel_params, shape, ticks, prep["init_share_a"], flip_order=False, pair_meta=prep
    )
    rev = _run_arena_state(
        prep["st_rev"], duel_params, shape, ticks, prep["init_share_a"], flip_order=True, pair_meta=prep
    )
    fwd["side"] = "fwd"
    rev["side"] = "rev"

    valid_st = ("win_A", "win_B", "tie")
    fwd_ok = fwd["invariants_ok"] is True and fwd["status"] in valid_st and fwd["shA"] is not None
    rev_ok = rev["invariants_ok"] is True and rev["status"] in valid_st and rev["shA"] is not None
    if fwd_ok and rev_ok:
        pair_status = "complete_pair"
        pair_mean = float(0.5 * (fwd["shA"] + rev["shA"]))
    elif fwd["invariants_ok"] is False or rev["invariants_ok"] is False:
        pair_status = "invalid_invariants"
        pair_mean = None
    elif fwd["status"] == "double_extinction" and rev["status"] == "double_extinction":
        pair_status = "double_extinction"
        pair_mean = None
    else:
        pair_status = "partial_pair"
        pair_mean = None

    pair_out: dict[str, Any] = {
        "pair_idx": pair_idx,
        "sample_seed": sample_seed,
        "perm_seed": perm_seed,
        "world_seed": world_seed,
        "pair_status": pair_status,
        "pair_mean_shA": pair_mean,
        "k_founders": prep["k_founders"],
        "pool_a": prep["pool_a"],
        "pool_b": prep["pool_b"],
        "uniq_a": prep["uniq_a"],
        "uniq_b": prep["uniq_b"],
        "unique_clades_a": prep["unique_clades_a"],
        "unique_clades_b": prep["unique_clades_b"],
        "copy_hist_a": prep["copy_hist_a"],
        "copy_hist_b": prep["copy_hist_b"],
        "max_copies_a": prep["max_copies_a"],
        "max_copies_b": prep["max_copies_b"],
        "clone_rate_a": prep["clone_rate_a"],
        "clone_rate_b": prep["clone_rate_b"],
        "effective_founders_n_a": prep["effective_founders_n_a"],
        "effective_founders_n_b": prep["effective_founders_n_b"],
        "base_founders_digest_a": prep["base_founders_digest_a"],
        "base_founders_digest_b": prep["base_founders_digest_b"],
        "founders_digest_a": prep["founders_digest_a"],
        "founders_digest_b": prep["founders_digest_b"],
        "fwd": fwd,
        "rev": rev,
    }
    if "nc_st_fwd" in prep and "nc_st_rev" in prep:
        nc_meta = {
            **prep,
            "max_copies_a": 1,
            "max_copies_b": 1,
            "clone_rate_a": 0.0,
            "clone_rate_b": 0.0,
            "effective_founders_n_a": float(prep["k_founders"]),
            "effective_founders_n_b": float(prep["k_founders"]),
        }
        nc_f = _run_arena_state(
            prep["nc_st_fwd"], duel_params, shape, ticks, 0.5, flip_order=False, pair_meta=nc_meta
        )
        nc_r = _run_arena_state(
            prep["nc_st_rev"], duel_params, shape, ticks, 0.5, flip_order=True, pair_meta=nc_meta
        )
        nc_ok = (
            nc_f["invariants_ok"] is True
            and nc_r["invariants_ok"] is True
            and nc_f["status"] in valid_st
            and nc_r["status"] in valid_st
            and nc_f["shA"] is not None
            and nc_r["shA"] is not None
        )
        pair_out["noclone_sensitivity"] = {
            "k_founders": prep["k_founders"],
            "pair_status": "complete_pair" if nc_ok else "incomplete",
            "pair_mean_shA": float(0.5 * (nc_f["shA"] + nc_r["shA"])) if nc_ok else None,
            "fwd": nc_f,
            "rev": nc_r,
        }
    return pair_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 28A-v2 Direction-1 mechanism decomposition.")
    parser.add_argument("--mode", choices=["quick", "dryrun", "pilot", "full"], default="quick")
    parser.add_argument("--quick", action="store_true", help="Alias for --mode quick.")
    parser.add_argument(
        "--include-secondary",
        action="store_true",
        help="Also run secondary *_vs_blind and *_vs_full_raw comparisons.",
    )
    parser.add_argument(
        "--include-noclone-sensitivity",
        action="store_true",
        help="For pairs with k_founders < n_duel, also run k-vs-k zero-clone sensitivity arenas.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c28a_v3_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c28a_v3_summary.json"))
    args = parser.parse_args()

    mode = "quick" if args.quick else args.mode
    train_protocol = f"cycle28a_train_{mode}"
    eval_protocol = f"cycle28a_v3_{mode}"
    git_sha = get_git_sha(ROOT)
    train_code_digest = get_code_digest(ROOT)
    eval_code_digest = get_code_digest(ROOT, extra_paths=[Path(__file__)])

    if mode == "quick":
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks, chunk = 40, 20
        seeds = [2201]
        duel_ticks, n_pairs = 20, 1
        n_duel = 8
        max_probe = 16
    elif mode == "dryrun":
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 2000, 500
        seeds = [2201, 2202, 2203]
        duel_ticks, n_pairs = 500, 1
        n_duel = 64
        max_probe = 128
    elif mode == "pilot":
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 20000, 1000
        seeds = [2201, 2202, 2203]
        duel_ticks, n_pairs = 3000, 1
        n_duel = 64
        max_probe = 128
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 50000, 1000
        seeds = [2301, 2302, 2303, 2304, 2305]
        duel_ticks, n_pairs = 3000, 2
        n_duel = 64
        max_probe = 128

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
        shape, pb, calib_seeds=(82001, 82002, 82003, 82004, 82005), init_pop=init_pop, target_group_rms=0.15
    )
    conds = build_cycle28a_conditions(pb, calib)
    cond_map = {name: p for name, p in conds}

    treatment_audit_t0 = {
        cname: audit_treatment_mechanics(shape, cparams, state=None, diag_seed=82006, init_pop=init_pop)
        for cname, cparams in conds
    }

    states: dict[tuple[str, int], WorldState] = {}
    valid_flags: dict[tuple[str, int], bool] = {}
    part1: list[dict[str, Any]] = []
    max_rr_p1 = 0.0
    all_invariants_ok = True

    t_train_start = time.perf_counter()
    for cname, cparams in conds:
        seed_rows = []
        for s in seeds:
            fp, meta = make_run_fingerprint(
                cname,
                cparams,
                shape,
                s,
                init_pop,
                ticks,
                train_protocol,
                git_sha=git_sha,
                code_digest=train_code_digest,
            )
            cdir = args.out_dir / f"{cname}_s{s}_{fp}"
            if (cdir / "COMPLETE").is_file():
                st, seed_row = load_verified_checkpoint_bundle(cdir, shape, cparams, fp, expected_ticks=ticks)
            else:
                st = init_world(shape, cparams, seed=s, init_pop=init_pop)
                init_e = float(st.initial_total_energy)
                seed_rr = 0.0
                seed_step_rel_rr = 0.0
                min_r = float("inf")
                min_ch = float("inf")
                min_gf = float("inf")
                cont_steps = 0
                seed_inv_ok = True
                failed_chunk_start: int | None = None
                failed_chunk_end: int | None = None
                failed_chunk_end_tick: int | None = None
                failed_step_offset: int | None = None
                failed_tick: int | None = None
                failed_first_field: str | None = None
                failed_reasons: list[str] = []
                trajectory: list[dict[str, Any]] = []
                m: dict[str, Any] = {}
                done = 0
                while done < ticks:
                    step_n = min(chunk, ticks - done)
                    st, chunk_stats = run_chunk(st, cparams, shape, step_n)
                    rel_res = compute_state_rel_energy_residual(st, cparams)
                    inv = check_physical_invariants(
                        chunk_stats, rel_res, init_total_energy=init_e, chunk_start_tick=done
                    )
                    if inv["finite_ok"]:
                        m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
                    if inv["abs_rel_residual"] is not None:
                        seed_rr = max(seed_rr, float(inv["abs_rel_residual"]))
                    if inv["max_abs_step_rel_residual"] is not None:
                        seed_step_rel_rr = max(seed_step_rel_rr, float(inv["max_abs_step_rel_residual"]))
                    if inv["min_cell_r"] is not None:
                        min_r = min(min_r, float(inv["min_cell_r"]))
                    if inv["min_corpse_heat"] is not None:
                        min_ch = min(min_ch, float(inv["min_corpse_heat"]))
                    if inv["min_graze_flow"] is not None:
                        min_gf = min(min_gf, float(inv["min_graze_flow"]))
                    if inv["repro_contention_steps"] is not None:
                        cont_steps += int(inv["repro_contention_steps"])

                    if inv["ok"] and m and int(m.get("pop", 0)) > 0:
                        chunk_mech = audit_treatment_mechanics(
                            shape, cparams, state=st, diag_seed=s * 100000 + done + step_n
                        )
                        chunk_rms = chunk_mech["rms_xW"]
                        chunk_sat = chunk_mech["hidden_sat_frac"]
                        chunk_depth = chunk_mech["silent_vis_raw_depth_mean"]
                    else:
                        chunk_rms = None
                        chunk_sat = None
                        chunk_depth = None

                    trajectory.append(
                        {
                            "tick": int(st.tick),
                            "pop": int(m["pop"]) if m else int(np.sum(np.asarray(st.alive, dtype=bool))),
                            "n_grazer": int(m["n_grazer"]) if m else 0,
                            "n_predator": int(m["n_predator"]) if m else 0,
                            "rms_xW": chunk_rms,
                            "hidden_sat_frac": chunk_sat,
                            "eff_gate_vis_mean": float(m["gate_vis_mean"]) if m else None,
                            "raw_gate_vis_mean": float(m["raw_gate_vis_mean"]) if m else None,
                            "frac_vis_silent": float(m["frac_vis_silent"]) if m else None,
                            "silent_vis_raw_depth_mean": chunk_depth,
                            "chunk_abs_rr": inv["abs_rel_residual"],
                        }
                    )
                    done += step_n
                    if not inv["ok"]:
                        seed_inv_ok = False
                        failed_chunk_start = done - step_n
                        failed_chunk_end = done
                        failed_chunk_end_tick = int(st.tick)
                        failed_step_offset = inv.get("first_bad_step_offset")
                        failed_tick = inv.get("first_bad_tick")
                        failed_first_field = inv.get("first_bad_field")
                        failed_reasons = list(inv.get("reasons", []))
                        print(
                            f"[ABORT] {cname} seed={s} chunk=[{failed_chunk_start},{failed_chunk_end}] "
                            f"bad_tick={failed_tick} field={failed_first_field} reasons={failed_reasons}",
                            file=sys.stderr,
                        )
                        break

                seed_row = {
                    "seed": s,
                    "fingerprint": fp,
                    "invariants_ok": seed_inv_ok,
                    "status": "valid" if seed_inv_ok else "invalid_invariants",
                    "completed_ticks": done,
                    "failed_chunk_start": failed_chunk_start,
                    "failed_chunk_end": failed_chunk_end,
                    "failed_chunk_end_tick": failed_chunk_end_tick,
                    "failed_step_offset": failed_step_offset,
                    "failed_tick": failed_tick,
                    "failed_first_field": failed_first_field,
                    "failed_reasons": failed_reasons,
                    "max_rr": seed_rr,
                    "max_step_rel_rr": seed_step_rel_rr,
                    "min_cell_r": min_r if min_r != float("inf") else None,
                    "min_corpse_heat": min_ch if min_ch != float("inf") else None,
                    "min_graze_flow": min_gf if min_gf != float("inf") else None,
                    "repro_contention_steps": cont_steps,
                    "pop": int(m["pop"]) if m else 0,
                    "n_grazer": int(m["n_grazer"]) if m else 0,
                    "n_predator": int(m["n_predator"]) if m else 0,
                    "g_ortho": float(m["gate_ortho_mean"]) if m else None,
                    "g_grad": float(m["gate_grad_mean"]) if m else None,
                    "g_chem": float(m["gate_chem_mean"]) if m else None,
                    "g_vis": float(m["gate_vis_mean"]) if m else None,
                    "raw_g_vis": float(m["raw_gate_vis_mean"]) if m else None,
                    "visible_g_vis": float(m["visible_gate_vis_mean"]) if m else None,
                    "f_vis_sil": float(m["frac_vis_silent"]) if m else None,
                    "mean_age": float(m["mean_age"]) if m else None,
                    "trajectory": trajectory,
                }
                save_checkpoint_bundle(st, cdir, meta, seed_row, seed_inv_ok)

            max_rr_p1 = max(max_rr_p1, float(seed_row["max_rr"]))
            all_invariants_ok = all_invariants_ok and bool(seed_row["invariants_ok"])
            states[(cname, s)] = st
            valid_flags[(cname, s)] = bool(seed_row["invariants_ok"])
            seed_rows.append(seed_row)
        part1.append({"cond": cname, "seeds": seed_rows})
    train_elapsed_sec = float(time.perf_counter() - t_train_start)

    duel_params = pb._replace(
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
    )

    duel_pairs = list(PRIMARY_DUEL_PAIRS)
    if args.include_secondary:
        seen = set(duel_pairs)
        for ca, _ in conds:
            if ca != "blind" and (ca, "blind") not in seen:
                duel_pairs.append((ca, "blind"))
                seen.add((ca, "blind"))
        for ca, _ in conds:
            if ca not in ("full_raw", "blind") and (ca, "full_raw") not in seen:
                duel_pairs.append((ca, "full_raw"))
                seen.add((ca, "full_raw"))

    t_duel_start = time.perf_counter()
    part2: list[dict[str, Any]] = []
    rr_p2_list: list[float] = []
    for pair_rank, (ca, cb) in enumerate(duel_pairs):
        is_primary = pair_rank < len(PRIMARY_DUEL_PAIRS)
        s_rows = []
        all_reps: list[dict[str, Any]] = []
        all_pair_entries: list[dict[str, Any]] = []
        for s in seeds:
            pair_entries = []
            seed_reps = []
            for p_idx in range(n_pairs):
                if not (valid_flags[(ca, s)] and valid_flags[(cb, s)]):
                    stub = {
                        "status": "invalid_invariants",
                        "reason": f"A_ok={valid_flags[(ca, s)]}|B_ok={valid_flags[(cb, s)]}",
                        "init_share_a": 0.5,
                        "nA": None,
                        "nB": None,
                        "shA": None,
                        "win_a": None,
                        "expanded_over_init": None,
                        "abs_rr": None,
                        "step_rel_rr": None,
                        "invariants_ok": False,
                    }
                    p_res = {
                        "pair_idx": p_idx,
                        "pair_status": "invalid_invariants",
                        "pair_mean_shA": None,
                        "fwd": {**stub, "flip_order": False, "side": "fwd"},
                        "rev": {**stub, "flip_order": True, "side": "rev"},
                    }
                else:
                    p_res = _run_mirrored_duel_pair(
                        states[(ca, s)],
                        cond_map[ca],
                        states[(cb, s)],
                        cond_map[cb],
                        n_duel,
                        n_duel,
                        duel_params,
                        shape,
                        duel_ticks,
                        seed=s,
                        pair_idx=p_idx,
                        include_noclone_sensitivity=bool(args.include_noclone_sensitivity),
                    )

                for side_key in ("fwd", "rev"):
                    rep_entry = {"pair_idx": p_idx, **p_res[side_key]}
                    if rep_entry["abs_rr"] is not None:
                        rr_p2_list.append(float(rep_entry["abs_rr"]))
                    if rep_entry["invariants_ok"] is not None:
                        all_invariants_ok = all_invariants_ok and bool(rep_entry["invariants_ok"])
                    seed_reps.append(rep_entry)
                    all_reps.append(rep_entry)
                pair_entries.append(p_res)
                all_pair_entries.append(p_res)

            complete_means = [
                pe["pair_mean_shA"] for pe in pair_entries if pe["pair_status"] == "complete_pair" and pe["pair_mean_shA"] is not None
            ]
            s_rows.append(
                {
                    "seed": s,
                    "n_pairs": len(pair_entries),
                    "n_complete_pairs": len(complete_means),
                    "seed_complete_pair_mean_shA": float(np.mean(complete_means)) if complete_means else None,
                    **summarize_duels_strict(seed_reps),
                    "pairs": pair_entries,
                }
            )

        valid_seed_means = [
            sr["seed_complete_pair_mean_shA"]
            for sr in s_rows
            if sr["seed_complete_pair_mean_shA"] is not None
        ]
        seed_stats = summarize_seed_level_stats(valid_seed_means, popmean=0.5)
        part2.append(
            {
                "pair": f"{ca}_vs_{cb}",
                "tier": "primary" if is_primary else "secondary",
                "n_pairs_total": len(all_pair_entries),
                "n_complete_pairs": sum(1 for pe in all_pair_entries if pe["pair_status"] == "complete_pair"),
                "n_partial_pairs": sum(1 for pe in all_pair_entries if pe["pair_status"] == "partial_pair"),
                "n_not_evaluable_pairs": sum(1 for pe in all_pair_entries if pe["pair_status"] == "not_evaluable"),
                "n_double_extinction_pairs": sum(
                    1 for pe in all_pair_entries if pe["pair_status"] == "double_extinction"
                ),
                "n_invalid_pairs": sum(1 for pe in all_pair_entries if pe["pair_status"] == "invalid_invariants"),
                **summarize_duels_strict(all_reps),
                **seed_stats,
                "seeds": s_rows,
            }
        )
    duel_elapsed_sec = float(time.perf_counter() - t_duel_start)

    t_probe_start = time.perf_counter()
    part3_probes: dict[str, Any] = {}
    probe_keys = [
        "void_thrust",
        "delta_thrust_rd",
        "delta_turn_abs_rd",
        "size_turn_bias",
        "hue_opp_bite",
        "hue_opp_tb",
        "evolved_grz_vis_to_res_rms_ratio",
        "evolved_grz_parent_child_l2_delta",
        "evolved_grz_parent_child_l2_delta_real_hidden",
        "evolved_all_vis_to_res_rms_ratio",
    ]
    for cname, cparams in conds:
        rows = []
        for s in seeds:
            if not valid_flags[(cname, s)]:
                rows.append({"seed": s, "grazers_present": False, "invariants_ok": False})
                continue
            st_s = states[(cname, s)]
            alive = np.asarray(st_s.alive, dtype=bool)
            alpha = np.asarray(st_s.body_genes, dtype=np.float32)[:, 1]
            grz_idx = np.flatnonzero(alive & (alpha < 0.25))
            rng_p = np.random.default_rng(s)
            if grz_idx.size > max_probe:
                probed_grz_idx = rng_p.choice(grz_idx, max_probe, replace=False).astype(np.int32)
            else:
                probed_grz_idx = grz_idx.astype(np.int32)

            ev = evaluate_visual_counterfactuals(st_s, cparams, shape, seed=s, max_per_group=max_probe)
            g = ev["groups"].get("evolved_grazers")
            if g is None or grz_idx.size == 0:
                rows.append({"seed": s, "grazers_present": False, "invariants_ok": True})
            else:
                mech_grz = audit_treatment_mechanics(
                    shape, cparams, state=st_s, diag_seed=s + 9000, agent_indices=probed_grz_idx
                )
                mech_all = audit_treatment_mechanics(shape, cparams, state=st_s, diag_seed=s + 9500)
                rows.append(
                    {
                        "seed": s,
                        "grazers_present": True,
                        "invariants_ok": True,
                        "n_grazers_probed": int(g["n"]),
                        "n_grazers_mechanics": int(mech_grz["n_alive"]),
                        "probed_grazer_indices_digest": _indices_digest(probed_grz_idx),
                        "n_alive_mechanics": int(mech_all["n_alive"]),
                        "void_thrust": float(g["void_baseline"]["thrust"]),
                        "delta_thrust_rd": float(g["orthokinesis"]["delta_thrust_rich_minus_desert"]),
                        "delta_turn_abs_rd": float(g["orthokinesis"]["delta_turn_abs_rich_minus_desert"]),
                        "size_turn_bias": float(g["size_probe"]["smaller_-0.25"]["turn_bias_mean"]),
                        "hue_opp_bite": float(g["hue_probe"]["rel_sz_-0.25"]["opposite_minus_own_bite"]),
                        "hue_opp_tb": float(g["hue_probe"]["rel_sz_-0.25"]["opposite_minus_own_turn_bias"]),
                        "evolved_grz_rms_xW_vis": float(mech_grz["rms_xW_vis"]),
                        "evolved_grz_rms_xW_res_all": float(mech_grz["rms_xW_res_all"]),
                        "evolved_grz_vis_to_res_rms_ratio": mech_grz["vis_to_res_rms_ratio"],
                        "evolved_grz_parent_child_l2_delta": float(mech_grz["parent_child_l2_action_delta"]),
                        "evolved_grz_parent_child_l2_delta_real_hidden": float(
                            mech_grz["parent_child_l2_action_delta_real_hidden"]
                        ),
                        "evolved_all_vis_to_res_rms_ratio": mech_all["vis_to_res_rms_ratio"],
                    }
                )
        present = [r for r in rows if r["grazers_present"] and r["invariants_ok"]]
        pooled: dict[str, Any] = {}
        for k in probe_keys:
            vals = [r[k] for r in present if r.get(k) is not None]
            pooled[k] = float(np.mean(vals)) if vals else None
        part3_probes[cname] = {"n_present": len(present), "seeds": rows, "pooled": pooled}
    probe_elapsed_sec = float(time.perf_counter() - t_probe_start)

    out = {
        "protocol": eval_protocol,
        "train_protocol": train_protocol,
        "git_sha": git_sha,
        "train_code_digest": train_code_digest,
        "code_digest": eval_code_digest,
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max([max_rr_p1, *rr_p2_list]),
        "part1_max_rr": max_rr_p1,
        "part2_max_rr": max(rr_p2_list) if rr_p2_list else None,
        "timing_sec": {
            "train": train_elapsed_sec,
            "duel": duel_elapsed_sec,
            "probe": probe_elapsed_sec,
            "total": train_elapsed_sec + duel_elapsed_sec + probe_elapsed_sec,
        },
        "treatment_notes": {
            "full_mutation_matched": (
                "Matches expected open external weight mutation count (2.4 vs ortho_only 2.4) by setting "
                "ext_input_mutation_rate=0.15/21; does NOT equalize amplitude-weighted first-layer perturbation RMS."
            ),
            "deadzone_gate": (
                "Uses mutation_std_gate=0.052 (=0.08*0.65) to match tick-0 active-zone parent-child action delta "
                "with continuous_gate_matched (sigma=0.08)."
            ),
            "full_total_rms_matched": (
                "Scales ortho, grad, and vis uniformly by calib['obs_scale_total_matched'] to match "
                "full_normalized total external RMS while preserving raw vis/res ratio."
            ),
        },
        "calibration": calib,
        "treatment_audit_t0": treatment_audit_t0,
        "part1": part1,
        "part2": part2,
        "part3_probes": part3_probes,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    out_json = json.dumps(out, separators=(",", ":"), allow_nan=False)
    args.summary_out.write_text(out_json, encoding="utf-8")
    print(out_json)


if __name__ == "__main__":
    main()
