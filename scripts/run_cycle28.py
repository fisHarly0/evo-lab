"""Cycle 28 experiment runner [P0.1-HARDENED INFRASTRUCTURE — PENDING CYCLE 28A DIRECTION-1 REDESIGN]."""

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
    build_shuffled_mixed_state,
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


def _run_pair_duel(
    state_a: WorldState,
    state_b: WorldState,
    n_a: int,
    n_b: int,
    params: SimParams,
    shape: WorldShape,
    ticks: int,
    seed: int,
    gate_override_a: float | None = None,
    gate_override_b: float | None = None,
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

    st = build_shuffled_mixed_state(
        cohorts=[
            {
                "clade_label": 1,
                "state": state_a,
                "indices": samp_a["indices"],
                "gate_override": gate_override_a,
            },
            {
                "clade_label": 2,
                "state": state_b,
                "indices": samp_b["indices"],
                "gate_override": gate_override_b,
            },
        ],
        params=params,
        shape=shape,
        seed=seed,
    )
    init_e = float(st.initial_total_energy)
    st_end, chunk_stats = run_chunk(st, params, shape, ticks)
    m = compute_metrics(st_end, chunk_stats, params, shape.world_size)
    inv = check_physical_invariants(chunk_stats, m["rel_energy_residual"], init_total_energy=init_e)

    alive_end = np.asarray(st_end.alive, dtype=bool)
    clades_end = np.asarray(st_end.clade_id, dtype=np.int32)
    cnt_a = int(np.sum(alive_end & (clades_end == 1)))
    cnt_b = int(np.sum(alive_end & (clades_end == 2)))
    outcome = classify_duel_outcome(cnt_a, cnt_b, init_share_a)
    return {
        "status": outcome["status"],
        "init_share_a": init_share_a,
        "nA": cnt_a,
        "nB": cnt_b,
        "shA": outcome["share_a"],
        "win_a": outcome["win_a"],
        "expanded_over_init": outcome["expanded_over_init"],
        "pool_a": samp_a["pool_size"],
        "uniq_a": samp_a["unique_founders"],
        "pool_b": samp_b["pool_size"],
        "uniq_b": samp_b["unique_founders"],
        "abs_rr": inv["abs_rel_residual"],
        "step_rel_rr": inv["max_abs_step_rel_residual"],
        "min_cell_r": inv["min_cell_r"],
        "min_corpse_heat": inv["min_corpse_heat"],
        "min_graze_flow": inv["min_graze_flow"],
        "repro_contention_steps": inv["repro_contention_steps"],
        "invariants_ok": inv["ok"],
    }


def _summarize_duels(all_reps: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_duels_strict(all_reps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 28 dead-zone confirmation & 10% ESS.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c28_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c28_summary.json"))
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke test configuration.")
    args = parser.parse_args()

    protocol = "cycle28_quick" if args.quick else "cycle28_full"
    git_sha = get_git_sha(ROOT)
    code_digest = get_code_digest(ROOT, extra_paths=[Path(__file__)])

    if args.quick:
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks, chunk = 40, 20
        seeds = [1901]
        duel_ticks, ess_ticks, reps = 20, 20, 1
        n_duel, n_inv, n_res = 8, 4, 12
        max_probe = 16
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 50000, 1000
        seeds = [1901, 1902, 1903, 1904, 1905]
        duel_ticks, ess_ticks, reps = 3000, 5000, 3
        n_duel, n_inv, n_res = 64, 20, 180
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

    conds: list[tuple[str, SimParams, float | None]] = [
        (
            "dz35_cost0010",
            pb._replace(
                evolve_sensor_gates=1,
                init_sensor_gate=0.5,
                sensor_gate_deadzone=0.35,
                sense_cost_coeff=0.0010,
            ),
            None,
        ),
        (
            "dz35_cost0005",
            pb._replace(
                evolve_sensor_gates=1,
                init_sensor_gate=0.5,
                sensor_gate_deadzone=0.35,
                sense_cost_coeff=0.0005,
            ),
            None,
        ),
        ("fixed_full", pb._replace(evolve_sensor_gates=0), 1.0),
        ("ext_blind", pb._replace(evolve_sensor_gates=0, sensor_blind=1), 0.0),
    ]
    cond_map = {name: (p, ov) for name, p, ov in conds}

    states: dict[tuple[str, int], WorldState] = {}
    valid_seed_flags: dict[tuple[str, int], bool] = {}
    part1: list[dict[str, Any]] = []
    max_rr_p1 = 0.0
    all_invariants_ok = True

    for cname, cparams, _ in conds:
        seed_rows = []
        for s in seeds:
            fp, meta = make_run_fingerprint(
                cname, cparams, shape, s, init_pop, ticks, protocol, git_sha=git_sha, code_digest=code_digest
            )
            cdir = args.out_dir / f"{cname}_s{s}_{fp}"
            if (cdir / "COMPLETE").is_file():
                st, seed_row = load_verified_checkpoint_bundle(cdir, shape, cparams, fp, expected_ticks=ticks)
                max_rr_p1 = max(max_rr_p1, float(seed_row["max_rr"]))
                all_invariants_ok = all_invariants_ok and bool(seed_row["invariants_ok"])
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
                    "f_ortho_sil": float(m["frac_ortho_silent"]),
                    "f_chem_sil": float(m["frac_chem_silent"]),
                    "f_vis_sil": float(m["frac_vis_silent"]),
                    "mean_age": float(m["mean_age"]),
                }
                save_checkpoint_bundle(st, cdir, meta, seed_row, seed_inv_ok)
                max_rr_p1 = max(max_rr_p1, seed_rr)
                all_invariants_ok = all_invariants_ok and seed_inv_ok

            states[(cname, s)] = st
            valid_seed_flags[(cname, s)] = bool(seed_row["invariants_ok"])
            seed_rows.append(seed_row)
        part1.append({"cond": cname, "seeds": seed_rows})

    duel_base = pb._replace(
        evolve_sensor_gates=1,
        sensor_gate_deadzone=0.35,
        freeze_brain=1,
        mutation_std_gate=0.0,
    )

    duel_specs = [
        ("dz35_cost0010", "fixed_full", "zero", 0.0),
        ("dz35_cost0010", "fixed_full", "native", 0.0010),
        ("dz35_cost0010", "ext_blind", "zero", 0.0),
        ("dz35_cost0010", "ext_blind", "native", 0.0010),
        ("dz35_cost0005", "fixed_full", "zero", 0.0),
        ("dz35_cost0005", "fixed_full", "native", 0.0005),
        ("dz35_cost0005", "ext_blind", "zero", 0.0),
        ("dz35_cost0005", "ext_blind", "native", 0.0005),
    ]

    part2: list[dict[str, Any]] = []
    rr_p2_list: list[float] = []
    for ca, cb, sc_mode, sc_val in duel_specs:
        dp = duel_base._replace(sense_cost_coeff=sc_val)
        _, ov_a = cond_map[ca]
        _, ov_b = cond_map[cb]
        s_rows = []
        all_reps: list[dict[str, Any]] = []
        for s in seeds:
            r_rows = []
            for r in range(reps):
                if not (valid_seed_flags[(ca, s)] and valid_seed_flags[(cb, s)]):
                    res = {
                        "status": "invalid_invariants",
                        "reason": f"A_ok={valid_seed_flags[(ca, s)]}|B_ok={valid_seed_flags[(cb, s)]}",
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
                else:
                    res = _run_pair_duel(
                        states[(ca, s)],
                        states[(cb, s)],
                        n_duel,
                        n_duel,
                        dp,
                        shape,
                        duel_ticks,
                        seed=s * 100 + r,
                        gate_override_a=ov_a,
                        gate_override_b=ov_b,
                    )
                if res["abs_rr"] is not None:
                    rr_p2_list.append(float(res["abs_rr"]))
                if res["invariants_ok"] is not None:
                    all_invariants_ok = all_invariants_ok and bool(res["invariants_ok"])
                rep_entry = {"r": r, **res}
                r_rows.append(rep_entry)
                all_reps.append(rep_entry)
            s_rows.append({"seed": s, **_summarize_duels(r_rows), "reps": r_rows})
        part2.append(
            {
                "pair": f"{ca}_vs_{cb}",
                "sc_mode": sc_mode,
                "sc": sc_val,
                **_summarize_duels(all_reps),
                "seeds": s_rows,
            }
        )

    ess_specs = [
        ("dz35_cost0010", "ext_blind", "zero", 0.0),
        ("ext_blind", "dz35_cost0010", "zero", 0.0),
        ("dz35_cost0010", "ext_blind", "native", 0.0010),
        ("ext_blind", "dz35_cost0010", "native", 0.0010),
        ("dz35_cost0010", "fixed_full", "zero", 0.0),
        ("fixed_full", "dz35_cost0010", "zero", 0.0),
        ("dz35_cost0010", "fixed_full", "native", 0.0010),
        ("fixed_full", "dz35_cost0010", "native", 0.0010),
    ]

    part3: list[dict[str, Any]] = []
    rr_p3_list: list[float] = []
    for inv_name, res_name, sc_mode, sc_val in ess_specs:
        dp = duel_base._replace(sense_cost_coeff=sc_val)
        _, ov_inv = cond_map[inv_name]
        _, ov_res = cond_map[res_name]
        s_rows = []
        all_reps = []
        for s in seeds:
            r_rows = []
            for r in range(reps):
                if not (valid_seed_flags[(inv_name, s)] and valid_seed_flags[(res_name, s)]):
                    res = {
                        "status": "invalid_invariants",
                        "reason": f"Inv_ok={valid_seed_flags[(inv_name, s)]}|Res_ok={valid_seed_flags[(res_name, s)]}",
                        "init_share_a": float(n_inv / max(1, n_inv + n_res)),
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
                    res = _run_pair_duel(
                        states[(inv_name, s)],
                        states[(res_name, s)],
                        n_inv,
                        n_res,
                        dp,
                        shape,
                        ess_ticks,
                        seed=s * 1000 + r,
                        gate_override_a=ov_inv,
                        gate_override_b=ov_res,
                    )
                if res["abs_rr"] is not None:
                    rr_p3_list.append(float(res["abs_rr"]))
                if res["invariants_ok"] is not None:
                    all_invariants_ok = all_invariants_ok and bool(res["invariants_ok"])
                rep_entry = {"r": r, **res}
                r_rows.append(rep_entry)
                all_reps.append(rep_entry)
            s_rows.append({"seed": s, **_summarize_duels(r_rows), "reps": r_rows})
        part3.append(
            {
                "invader": inv_name,
                "resident": res_name,
                "sc_mode": sc_mode,
                "sc": sc_val,
                "init_share_invader": float(n_inv / max(1, n_inv + n_res)),
                **_summarize_duels(all_reps),
                "seeds": s_rows,
            }
        )

    part4: dict[str, Any] = {"by_cond": {}}
    probe_keys = [
        "void_thrust",
        "delta_thrust_rd",
        "delta_turn_abs_rd",
        "size_turn_bias",
        "hue_opp_bite",
        "hue_opp_tb",
    ]
    for cname in ["dz35_cost0010", "fixed_full"]:
        cparams, _ = cond_map[cname]
        rows = []
        for s in seeds:
            if not valid_seed_flags[(cname, s)]:
                rows.append({"seed": s, "grazers_present": False, "invariants_ok": False})
                continue
            ev = evaluate_visual_counterfactuals(
                states[(cname, s)], cparams, shape, seed=s, max_per_group=max_probe
            )
            g = ev["groups"].get("evolved_grazers")
            if g is None:
                rows.append({"seed": s, "grazers_present": False, "invariants_ok": True})
            else:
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
                    }
                )
        present_rows = [r for r in rows if r["grazers_present"] and r["invariants_ok"]]
        pooled = (
            {k: float(np.mean([r[k] for r in present_rows])) for k in probe_keys}
            if present_rows
            else {k: None for k in probe_keys}
        )
        part4["by_cond"][cname] = {"n_present": len(present_rows), "seeds": rows, "pooled": pooled}

    paired_rows = [
        (ra, rb)
        for ra, rb in zip(part4["by_cond"]["dz35_cost0010"]["seeds"], part4["by_cond"]["fixed_full"]["seeds"])
        if ra["grazers_present"] and rb["grazers_present"]
    ]
    if len(paired_rows) >= 2:
        paired_p = {}
        for k in probe_keys:
            va = np.array([ra[k] for ra, _ in paired_rows], dtype=np.float64)
            vb = np.array([rb[k] for _, rb in paired_rows], dtype=np.float64)
            pval = float(stats.ttest_rel(va, vb).pvalue) if float(np.std(va - vb)) > 1e-12 else 1.0
            paired_p[k] = pval
        part4["paired_ttest_p"] = paired_p

    max_rr_p2 = max(rr_p2_list) if rr_p2_list else None
    max_rr_p3 = max(rr_p3_list) if rr_p3_list else None
    all_rr = [max_rr_p1, *rr_p2_list, *rr_p3_list]
    out = {
        "protocol": protocol,
        "git_sha": git_sha,
        "code_digest": code_digest,
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max(all_rr),
        "part1_max_rr": max_rr_p1,
        "part2_max_rr": max_rr_p2,
        "part3_max_rr": max_rr_p3,
        "part1": part1,
        "part2": part2,
        "part3": part3,
        "part4": part4,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
