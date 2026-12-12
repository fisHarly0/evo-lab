"""Cycle 28A Direction-1 mechanism decomposition runner.

Separates input scale imbalance, overall gain reduction, local external input
mutation load, continuous vs dead-zone gating, interoceptive blind control,
and minimal orthokinesis under shared zero-sensory-tax ecology.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np
from scipy import stats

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
    get_code_digest,
    get_git_sha,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    sample_trophic_pool,
    save_checkpoint_bundle,
    summarize_duels_strict,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk

LOW_GAIN_EXACT = (0.5 - 0.35) / (1.0 - 0.35)  # 0.23076923076923078
EXT_MUT_MATCHED_RATE = 0.15 / 21.0  # matches 1-channel ortho_only external weight mutation count (2.4 vs 2.4)


def build_cycle28a_conditions(
    base_params: SimParams,
    calib_scales: dict[str, Any],
) -> list[tuple[str, SimParams]]:
    """Construct the 8 mechanism-decomposition conditions for Cycle 28A."""
    p0 = base_params._replace(sense_cost_coeff=0.0)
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
                mutation_std_gate=0.08,
            ),
        ),
        ("blind", p0._replace(evolve_sensor_gates=0, sensor_blind=1)),
        ("ortho_only", p0._replace(evolve_sensor_gates=0, obs_channel_mask=3)),
    ]


def _run_baked_duel(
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
    flip_order: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    samp_a = sample_trophic_pool(state_a, "grazer", n_a, rng, min_pool=2)
    samp_b = sample_trophic_pool(state_b, "grazer", n_b, rng, min_pool=2)
    init_share_a = float(n_a / max(1, n_a + n_b))
    if not samp_a["ok"] or not samp_b["ok"]:
        return {
            "status": "not_evaluable",
            "reason": f"A:{samp_a['reason']}|B:{samp_b['reason']}",
            "init_share_a": init_share_a,
            "flip_order": flip_order,
            "nA": None,
            "nB": None,
            "shA": None,
            "win_a": None,
            "expanded_over_init": None,
            "pool_a": samp_a["pool_size"],
            "pool_b": samp_b["pool_size"],
            "abs_rr": None,
            "step_rel_rr": None,
            "invariants_ok": None,
        }

    idx_a = samp_a["indices"]
    idx_b = samp_b["indices"]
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
    cohorts = [coh_b, coh_a] if flip_order else [coh_a, coh_b]

    st = build_shuffled_mixed_state(cohorts=cohorts, params=duel_params, shape=shape, seed=seed)
    init_e = float(st.initial_total_energy)
    st_end, chunk_stats = run_chunk(st, duel_params, shape, ticks)
    m = compute_metrics(st_end, chunk_stats, duel_params, shape.world_size)
    inv = check_physical_invariants(chunk_stats, m["rel_energy_residual"], init_total_energy=init_e)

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
        "pool_a": samp_a["pool_size"],
        "uniq_a": samp_a["unique_founders"],
        "pool_b": samp_b["pool_size"],
        "uniq_b": samp_b["unique_founders"],
        "abs_rr": inv["abs_rel_residual"],
        "step_rel_rr": inv["max_abs_step_rel_residual"],
        "min_cell_r": inv["min_cell_r"],
        "min_corpse_heat": inv["min_corpse_heat"],
        "min_graze_flow": inv["min_graze_flow"],
        "invariants_ok": inv["ok"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 28A Direction-1 mechanism decomposition.")
    parser.add_argument("--mode", choices=["quick", "pilot", "full"], default="full")
    parser.add_argument("--quick", action="store_true", help="Alias for --mode quick.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c28a_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c28a_summary.json"))
    args = parser.parse_args()

    mode = "quick" if args.quick else args.mode
    protocol = f"cycle28a_{mode}"
    git_sha = get_git_sha(ROOT)
    code_digest = get_code_digest(ROOT, extra_paths=[Path(__file__)])

    if mode == "quick":
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks, chunk = 40, 20
        seeds = [2201]
        duel_ticks, reps = 20, 1
        n_duel = 8
        max_probe = 16
    elif mode == "pilot":
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 20000, 1000
        seeds = [2201, 2202, 2203]
        duel_ticks, reps = 3000, 2
        n_duel = 64
        max_probe = 128
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 50000, 1000
        seeds = [2201, 2202, 2203, 2204, 2205]
        duel_ticks, reps = 3000, 3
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

    for cname, cparams in conds:
        seed_rows = []
        for s in seeds:
            fp, meta = make_run_fingerprint(
                cname, cparams, shape, s, init_pop, ticks, protocol, git_sha=git_sha, code_digest=code_digest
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
                done = 0
                while done < ticks:
                    step_n = min(chunk, ticks - done)
                    st, chunk_stats = run_chunk(st, cparams, shape, step_n)
                    m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
                    inv = check_physical_invariants(
                        chunk_stats, m["rel_energy_residual"], init_total_energy=init_e
                    )
                    seed_rr = max(seed_rr, inv["abs_rel_residual"])
                    seed_step_rel_rr = max(seed_step_rel_rr, inv["max_abs_step_rel_residual"])
                    min_r = min(min_r, inv["min_cell_r"])
                    min_ch = min(min_ch, inv["min_corpse_heat"])
                    min_gf = min(min_gf, inv["min_graze_flow"])
                    cont_steps += inv["repro_contention_steps"]
                    seed_inv_ok = seed_inv_ok and inv["ok"]
                    done += step_n
                seed_row = {
                    "seed": s,
                    "fingerprint": fp,
                    "invariants_ok": seed_inv_ok,
                    "status": "valid" if seed_inv_ok else "invalid_invariants",
                    "max_rr": seed_rr,
                    "max_step_rel_rr": seed_step_rel_rr,
                    "min_cell_r": min_r,
                    "min_corpse_heat": min_ch,
                    "min_graze_flow": min_gf,
                    "repro_contention_steps": cont_steps,
                    "pop": int(m["pop"]),
                    "n_grazer": int(m["n_grazer"]),
                    "n_predator": int(m["n_predator"]),
                    "g_ortho": float(m["gate_ortho_mean"]),
                    "g_grad": float(m["gate_grad_mean"]),
                    "g_chem": float(m["gate_chem_mean"]),
                    "g_vis": float(m["gate_vis_mean"]),
                    "raw_g_vis": float(m["raw_gate_vis_mean"]),
                    "visible_g_vis": float(m["visible_gate_vis_mean"]),
                    "f_vis_sil": float(m["frac_vis_silent"]),
                    "mean_age": float(m["mean_age"]),
                }
                save_checkpoint_bundle(st, cdir, meta, seed_row, seed_inv_ok)

            max_rr_p1 = max(max_rr_p1, float(seed_row["max_rr"]))
            all_invariants_ok = all_invariants_ok and bool(seed_row["invariants_ok"])
            states[(cname, s)] = st
            valid_flags[(cname, s)] = bool(seed_row["invariants_ok"])
            seed_rows.append(seed_row)
        part1.append({"cond": cname, "seeds": seed_rows})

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

    duel_pairs = [
        (ca, "blind") for ca, _ in conds if ca != "blind"
    ] + [
        (ca, "full_raw") for ca, _ in conds if ca not in ("full_raw", "blind")
    ]

    part2: list[dict[str, Any]] = []
    rr_p2_list: list[float] = []
    for ca, cb in duel_pairs:
        s_rows = []
        all_reps: list[dict[str, Any]] = []
        for s in seeds:
            r_rows = []
            for r in range(reps):
                flip = bool(r % 2 == 1)
                if not (valid_flags[(ca, s)] and valid_flags[(cb, s)]):
                    res = {
                        "status": "invalid_invariants",
                        "reason": f"A_ok={valid_flags[(ca, s)]}|B_ok={valid_flags[(cb, s)]}",
                        "init_share_a": 0.5,
                        "flip_order": flip,
                        "nA": None,
                        "nB": None,
                        "shA": None,
                        "win_a": None,
                        "expanded_over_init": None,
                        "abs_rr": None,
                        "step_rel_rr": None,
                        "invariants_ok": False,
                    }
                else:
                    res = _run_baked_duel(
                        states[(ca, s)],
                        cond_map[ca],
                        states[(cb, s)],
                        cond_map[cb],
                        n_duel,
                        n_duel,
                        duel_params,
                        shape,
                        duel_ticks,
                        seed=s * 100 + r,
                        flip_order=flip,
                    )
                if res["abs_rr"] is not None:
                    rr_p2_list.append(float(res["abs_rr"]))
                if res["invariants_ok"] is not None:
                    all_invariants_ok = all_invariants_ok and bool(res["invariants_ok"])
                rep_entry = {"r": r, **res}
                r_rows.append(rep_entry)
                all_reps.append(rep_entry)
            s_rows.append({"seed": s, **summarize_duels_strict(r_rows), "reps": r_rows})

        valid_seed_means = [
            sr["pooled_shA"] for sr in s_rows if sr["pooled_shA"] is not None and sr["n_evaluable"] > 0
        ]
        seed_mean = float(np.mean(valid_seed_means)) if valid_seed_means else None
        if len(valid_seed_means) >= 2:
            arr = np.array(valid_seed_means, dtype=np.float64)
            p_t = float(stats.ttest_1samp(arr, popmean=0.5).pvalue) if float(np.std(arr)) > 1e-12 else 1.0
        else:
            p_t = None

        part2.append(
            {
                "pair": f"{ca}_vs_{cb}",
                **summarize_duels_strict(all_reps),
                "seed_level_mean_shA": seed_mean,
                "seed_level_ttest_vs_05_p": p_t,
                "seeds": s_rows,
            }
        )

    part3_probes: dict[str, Any] = {}
    probe_keys = [
        "void_thrust",
        "delta_thrust_rd",
        "delta_turn_abs_rd",
        "size_turn_bias",
        "hue_opp_bite",
        "hue_opp_tb",
    ]
    for cname, cparams in conds:
        rows = []
        for s in seeds:
            if not valid_flags[(cname, s)]:
                rows.append({"seed": s, "grazers_present": False, "invariants_ok": False})
                continue
            ev = evaluate_visual_counterfactuals(
                states[(cname, s)], cparams, shape, seed=s, max_per_group=max_probe
            )
            g = ev["groups"].get("evolved_grazers")
            if g is None:
                rows.append({"seed": s, "grazers_present": False, "invariants_ok": True})
            else:
                mech = audit_treatment_mechanics(shape, cparams, state=states[(cname, s)], diag_seed=s + 9000)
                rows.append(
                    {
                        "seed": s,
                        "grazers_present": True,
                        "invariants_ok": True,
                        "n_grazers_probed": int(g["n"]),
                        "void_thrust": float(g["void_baseline"]["thrust"]),
                        "delta_thrust_rd": float(g["orthokinesis"]["delta_thrust_rich_minus_desert"]),
                        "delta_turn_abs_rd": float(g["orthokinesis"]["delta_turn_abs_rich_minus_desert"]),
                        "size_turn_bias": float(g["size_probe"]["smaller_-0.25"]["turn_bias_mean"]),
                        "hue_opp_bite": float(g["hue_probe"]["rel_sz_-0.25"]["opposite_minus_own_bite"]),
                        "hue_opp_tb": float(g["hue_probe"]["rel_sz_-0.25"]["opposite_minus_own_turn_bias"]),
                        "evolved_vis_to_res_rms_ratio": float(mech["vis_to_res_rms_ratio"]),
                        "evolved_parent_child_l2_delta": float(mech["parent_child_l2_action_delta"]),
                    }
                )
        present = [r for r in rows if r["grazers_present"] and r["invariants_ok"]]
        pooled = {k: float(np.mean([r[k] for r in present])) for k in probe_keys} if present else {k: None for k in probe_keys}
        part3_probes[cname] = {"n_present": len(present), "seeds": rows, "pooled": pooled}

    out = {
        "protocol": protocol,
        "git_sha": git_sha,
        "code_digest": code_digest,
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max([max_rr_p1, *rr_p2_list]),
        "part1_max_rr": max_rr_p1,
        "part2_max_rr": max(rr_p2_list) if rr_p2_list else None,
        "calibration": calib,
        "treatment_audit_t0": treatment_audit_t0,
        "part1": part1,
        "part2": part2,
        "part3_probes": part3_probes,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
