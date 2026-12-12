"""Phase-5 Data-Driven Follow-Up & Evolutionary Audit for Cycle 28A/28B.

Investigates the concrete mechanism anomalies revealed by Cycle 28B:
  1. Decomposes blind's -94%/-17%/-96% collapse under `memoryless` (`hidden=0`)
     vs `constant_all_sensory_freeze` (both obs[21]=const AND obs[22]=const,
     leaving only bias obs[23]=1.0 + recurrent dynamics).
  2. Measures full 5-action (thrust, turn, bite, emit, repro) Level-1 sensitivity
     to obs[21] across all 6 conditions to test whether secondary survival/birth
     shifts arise from act[4] (repro) coupling vs kinetic foraging.
  3. Audits evolved body traits (size, alpha, repro_threshold, max_e) across all
     27 saved pilot checkpoints to separate evolutionary state from real-time sensing.
  4. Runs 50k-lineage neutral gate-drift MC baseline matching 20k pilot mutation rates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.diagnostics import _make_base_obs
from evo_lab.analysis.experiment_utils import (
    check_physical_invariants,
    compute_state_rel_energy_residual,
    sample_trophic_pool,
)
from evo_lab.analysis.interoception_28b import (
    build_single_species_initial_state,
    make_28b_duel_params,
    record_donor_trajectories,
    run_28b_closed_loop_arm,
)
from evo_lab.sim.brain import forward_brain
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import effective_obs_channel_multipliers, max_internal_energy
from evo_lab.sim.world import _step_world_core
from scripts.run_cycle28a import build_cycle28a_conditions
from scripts.run_cycle28b import PILOT_SEEDS, _det_seed, _load_pilot_states, _mean_ci95


def run_constant_all_sensory_freeze(
    st0,
    eval_params: SimParams,
    shape: WorldShape,
    const_e: float,
    const_spd: float,
    w_steps: int,
) -> dict[str, Any]:
    """Clamp BOTH obs[21]=const_e and obs[22]=const_spd (zero closed-loop sensory signal)."""
    n_max = shape.max_agents
    obs_dim = shape.obs_dim
    rep_vals = jnp.zeros((n_max, obs_dim), dtype=jnp.float32)
    rep_vals = rep_vals.at[:, 21].set(jnp.float32(const_e))
    rep_vals = rep_vals.at[:, 22].set(jnp.float32(const_spd))
    rep_mask = jnp.zeros((n_max, obs_dim), dtype=jnp.bool_)
    rep_mask = rep_mask.at[:, :23].set(True)

    @jax.jit
    def _scan(st_init):
        def _body(st, _unused):
            st_next, stats = _step_world_core(
                st, eval_params, shape, obs_replace_vals=rep_vals, obs_replace_mask=rep_mask
            )
            acts = st_next.last_actions
            n_al = jnp.maximum(1.0, jnp.sum(st.alive.astype(jnp.float32)))
            thr = jnp.sum(jnp.where(st.alive, acts[:, 0], 0.0)) / n_al
            trn = jnp.sum(jnp.where(st.alive, jnp.abs(acts[:, 1]), 0.0)) / n_al
            return st_next, (stats, thr, trn)

        return jax.lax.scan(_body, st_init, xs=None, length=w_steps)

    init_e = float(st0.initial_total_energy)
    n0 = int(np.sum(np.asarray(st0.alive, dtype=bool)))
    init_ids = np.asarray(st0.agent_id, dtype=np.int32)[np.asarray(st0.alive, dtype=bool)]
    start_ae = float(np.sum(np.asarray(st0.energy, dtype=np.float32)[np.asarray(st0.alive, dtype=bool)]))
    st_end, (chunk_stats, thr_hist, trn_hist) = _scan(st0)
    rel_res = compute_state_rel_energy_residual(st_end, eval_params)
    inv = check_physical_invariants(chunk_stats, rel_res, init_total_energy=init_e, chunk_start_tick=0)
    alive_end = np.asarray(st_end.alive, dtype=bool)
    surv_n = int(np.sum(np.isin(np.asarray(st_end.agent_id, dtype=np.int32)[alive_end], init_ids)))
    end_ae = float(np.sum(np.asarray(st_end.energy, dtype=np.float32)[alive_end]))
    return {
        "invariants_ok": bool(inv["ok"]),
        "abs_rel_residual": inv["abs_rel_residual"],
        "max_pop": int(np.max(np.asarray(chunk_stats.pop))),
        "pop_end": int(np.sum(alive_end)),
        "mean_cum_graze_per_founder": float(np.sum(np.asarray(chunk_stats.graze_flow, dtype=np.float64)) / max(1, n0)),
        "mean_net_energy_gain_per_founder": float((end_ae - start_ae) / max(1, n0)),
        "survival_frac_W": float(surv_n / max(1, n0)),
        "births_per_founder": float(np.sum(np.asarray(chunk_stats.births)) / max(1, n0)),
        "mean_thrust_alive": float(np.mean(np.asarray(thr_hist, dtype=np.float64))),
        "mean_abs_turn_alive": float(np.mean(np.asarray(trn_hist, dtype=np.float64))),
    }


def five_action_energy_sweep(state, params: SimParams, shape: WorldShape, seed: int) -> dict[str, Any]:
    """Measure open-loop obs[21] sweep across ALL 5 actions (thrust, turn, bite, emit, repro)."""
    alive = np.asarray(state.alive, dtype=bool)
    alpha = np.asarray(state.body_genes, dtype=np.float32)[:, 1]
    g_idx = np.flatnonzero(alive & (alpha < 0.25))
    rng = np.random.default_rng(int(seed))
    sel = g_idx if g_idx.size <= 128 else rng.choice(g_idx, 128, replace=False)
    m = int(sel.size)
    wt_j = jnp.asarray(np.asarray(state.brain_weights, dtype=np.float32)[sel], dtype=jnp.float32)
    gates_j = jnp.asarray(np.asarray(state.sensor_gates, dtype=np.float32)[sel], dtype=jnp.float32)
    h_real = jnp.asarray(np.asarray(state.hidden, dtype=np.float32)[sel], dtype=jnp.float32)
    g_mult = np.asarray(effective_obs_channel_multipliers(gates_j, params), dtype=np.float32)
    fwd = jax.vmap(lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))

    o_low = jnp.asarray(_make_base_obs(m, r_level=0.0, e_frac=0.1) * g_mult, dtype=jnp.float32)
    o_high = jnp.asarray(_make_base_obs(m, r_level=0.0, e_frac=0.9) * g_mult, dtype=jnp.float32)
    a_low_j, _ = fwd(o_low, h_real, wt_j)
    a_high_j, _ = fwd(o_high, h_real, wt_j)
    a_low = np.asarray(a_low_j, dtype=np.float32)
    a_high = np.asarray(a_high_j, dtype=np.float32)

    # Also test memoryless (h=0) on the same observations!
    h_zero = jnp.zeros_like(h_real)
    az_low_j, _ = fwd(o_low, h_zero, wt_j)
    az_high_j, _ = fwd(o_high, h_zero, wt_j)
    az_mid = 0.5 * (np.asarray(az_low_j, dtype=np.float32) + np.asarray(az_high_j, dtype=np.float32))
    ar_mid = 0.5 * (a_low + a_high)

    names = ["thrust", "turn", "bite", "emit", "repro"]
    out: dict[str, Any] = {"n": m, "actions": {}, "memoryless_shift": {}}
    for i, nm in enumerate(names):
        if nm == "turn":
            lo_m = float(np.mean(np.abs(a_low[:, i])))
            hi_m = float(np.mean(np.abs(a_high[:, i])))
            rm_m = float(np.mean(np.abs(ar_mid[:, i])))
            zm_m = float(np.mean(np.abs(az_mid[:, i])))
        else:
            lo_m = float(np.mean(a_low[:, i]))
            hi_m = float(np.mean(a_high[:, i]))
            rm_m = float(np.mean(ar_mid[:, i]))
            zm_m = float(np.mean(az_mid[:, i]))
        out["actions"][nm] = {
            "e01": lo_m,
            "e09": hi_m,
            "delta_09_01": hi_m - lo_m,
            "mean_abs_indiv_shift": float(np.mean(np.abs(a_high[:, i] - a_low[:, i]))),
        }
        out["memoryless_shift"][nm] = {"real_h_mean": rm_m, "zero_h_mean": zm_m, "delta_zero_minus_real": zm_m - rm_m}
    return out


def neutral_gate_drift_mc(n_lineages: int = 50000, n_gens: int = 100, seed: int = 202612) -> dict[str, Any]:
    """Monte Carlo neutral mutation baseline for 20k deadzone vs continuous gate drift."""
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}
    for label, init_g, sigma, deadzone in (
        ("deadzone_sigma052", 0.5, 0.052, 0.35),
        ("continuous_sigma080", (0.5 - 0.35) / 0.65, 0.08, 0.0),
    ):
        g = np.full((n_lineages,), init_g, dtype=np.float64)
        sil_by_gen = {}
        reopen_events = 0
        silent_trials = 0
        for gen in range(1, n_gens + 1):
            was_sil = g <= deadzone
            g = np.clip(g + rng.normal(0.0, sigma, size=n_lineages), 0.0, 1.0)
            now_sil = g <= deadzone
            reopen_events += int(np.sum(was_sil & (~now_sil)))
            silent_trials += int(np.sum(was_sil))
            if gen in (10, 25, 50, 75, 100):
                sil_by_gen[str(gen)] = float(np.mean(now_sil))
        res[label] = {
            "init": init_g,
            "sigma": sigma,
            "deadzone": deadzone,
            "sil_by_gen": sil_by_gen,
            "mean_final_raw_gate": float(np.mean(g)),
            "reopen_prob_given_silent": float(reopen_events / max(1, silent_trials)),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 28B Phase-5 follow-up diagnostics.")
    parser.add_argument("--pilot-dir", type=Path, default=ROOT.parent / "c28a_v3_pilot")
    parser.add_argument("--out-json", type=Path, default=ROOT.parent / "c28b_results" / "c28b_phase5_followup.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary = json.loads((args.pilot_dir / "c28a_v3_pilot.json").read_text(encoding="utf-8"))
    calib = summary["calibration"]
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
    conds = build_cycle28a_conditions(pb, calib)
    cond_map = {k: v for k, v in conds}
    all_names = [k for k, _ in conds]
    states, _ = _load_pilot_states(args.pilot_dir, cond_map, all_names, list(PILOT_SEEDS))
    eval_shape = WorldShape(max_agents=640, grid_size=64, world_size=256.0)
    eval_patchy = make_28b_duel_params(pb)

    # 1. Autonomous bias+recurrent setpoint test (constant_all_sensory_freeze) on blind (R=8)
    freeze_per_seed: dict[str, Any] = {}
    for s in PILOT_SEEDS:
        r_forks_list: list[dict[str, Any]] = []
        for f_idx in range(8):
            subj_sample = _det_seed("28B_blind_patchy", "blind", s, "subj_sample", f_idx)
            subj_perm = _det_seed("28B_blind_patchy", "blind", s, "subj_perm", f_idx)
            subj_world = _det_seed("28B_blind_patchy", "blind", s, "subj_world", f_idx)
            d_sample = _det_seed("28B_blind_patchy", "blind", s, "donor_sample", f_idx, 0, 0)
            d_perm = _det_seed("28B_blind_patchy", "blind", s, "donor_perm", f_idx, 0, 0)
            d_world = _det_seed("28B_blind_patchy", "blind", s, "donor_world", f_idx, 0, 0)
            donor = record_donor_trajectories(
                states[("blind", s)], cond_map["blind"], eval_patchy, eval_shape, 64, 500, d_sample, d_perm, d_world
            )
            st0, _ = build_single_species_initial_state(
                states[("blind", s)], cond_map["blind"], eval_patchy, eval_shape, 64, subj_sample, subj_perm, subj_world
            )
            mean_spd = float(np.mean(donor["donor_spd_seq"]))
            r_frz = run_constant_all_sensory_freeze(st0, eval_patchy, eval_shape, donor["donor_e_mean"], mean_spd, 500)
            if not r_frz["invariants_ok"] or r_frz["abs_rel_residual"] >= 1e-4 or r_frz["max_pop"] >= eval_shape.max_agents:
                raise RuntimeError(f"Freeze test invariant breach s{s} f{f_idx}: {r_frz}")
            r_forks_list.append(r_frz)
        freeze_per_seed[str(s)] = {
            "graze": _mean_ci95([x["mean_cum_graze_per_founder"] for x in r_forks_list]),
            "net_energy": _mean_ci95([x["mean_net_energy_gain_per_founder"] for x in r_forks_list]),
            "survival": _mean_ci95([x["survival_frac_W"] for x in r_forks_list]),
            "births": _mean_ci95([x["births_per_founder"] for x in r_forks_list]),
            "thrust": _mean_ci95([x["mean_thrust_alive"] for x in r_forks_list]),
            "abs_turn": _mean_ci95([x["mean_abs_turn_alive"] for x in r_forks_list]),
        }

    # 2. Five-action Level-1 energy sweep + memoryless baseline shift
    action_probes: dict[str, Any] = {}
    for cname in ("blind", "ortho_only", "full_normalized", "deadzone_gate", "continuous_gate_matched", "full_raw"):
        action_probes[cname] = {str(s): five_action_energy_sweep(states[(cname, s)], cond_map[cname], eval_shape, s) for s in PILOT_SEEDS}

    # 3. Evolved body morphology audit across all 27 bundles
    body_audit: dict[str, Any] = {}
    for cname in all_names:
        per_s = {}
        for s in PILOT_SEEDS:
            st = states[(cname, s)]
            alive = np.asarray(st.alive, dtype=bool)
            bg = np.asarray(st.body_genes, dtype=np.float32)[alive]
            g_mask = bg[:, 1] < 0.25
            bg_g = bg[g_mask]
            per_s[str(s)] = {
                "n_alive": int(np.sum(alive)),
                "n_grazer": int(np.sum(g_mask)),
                "grazer_mean_size": float(np.mean(bg_g[:, 0])),
                "grazer_mean_alpha": float(np.mean(bg_g[:, 1])),
                "grazer_mean_repro_frac": float(np.mean(bg_g[:, 2])) if bg_g.shape[1] > 2 else None,
                "grazer_mean_hidden_norm": float(np.mean(np.linalg.norm(np.asarray(st.hidden, dtype=np.float32)[alive][g_mask], axis=-1))),
            }
        body_audit[cname] = per_s

    # 4. 28A RMS separation time series (full_normalized vs full_total_rms_matched)
    p1_map = {p["cond"]: {int(sr["seed"]): sr for sr in p["seeds"]} for p in summary["part1"]}
    rms_sep = {}
    for s in PILOT_SEEDS:
        tr_n = {t["tick"]: t["rms_xW"] for t in p1_map["full_normalized"][s]["trajectory"]}
        tr_t = {t["tick"]: t["rms_xW"] for t in p1_map["full_total_rms_matched"][s]["trajectory"]}
        ratios = []
        for tk in sorted(tr_n.keys()):
            ratios.append(
                {
                    "tick": tk,
                    "norm_ext_all": tr_n[tk]["ext_all"],
                    "totm_ext_all": tr_t[tk]["ext_all"],
                    "ratio_ext_all": tr_n[tk]["ext_all"] / max(1e-8, tr_t[tk]["ext_all"]),
                    "norm_vis_over_res": tr_n[tk]["vis"] / max(1e-8, tr_n[tk]["res_all"]),
                    "totm_vis_over_res": tr_t[tk]["vis"] / max(1e-8, tr_t[tk]["res_all"]),
                }
            )
        rms_sep[str(s)] = ratios

    # 5. Neutral gate-drift MC baseline
    neutral_mc = neutral_gate_drift_mc()

    dt = time.perf_counter() - t0
    out = {
        "timing_sec": dt,
        "constant_all_sensory_freeze_blind": freeze_per_seed,
        "five_action_level1_and_h0_shift": action_probes,
        "evolved_body_audit_27": body_audit,
        "c28a_rms_separation_timeseries": rms_sep,
        "neutral_gate_drift_mc": neutral_mc,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"Followup finished in {dt:.2f}s")
    for s in PILOT_SEEDS:
        fr = freeze_per_seed[str(s)]
        print(
            f"Freeze blind s{s}: graze={fr['graze']['mean']:.2f} surv={fr['survival']['mean']:.3f} "
            f"brt={fr['births']['mean']:.2f} thr={fr['thrust']['mean']:.3f} trn={fr['abs_turn']['mean']:.3f}"
        )
    print("Neutral MC sil_by_gen:", {k: v["sil_by_gen"] for k, v in neutral_mc.items()})


if __name__ == "__main__":
    main()
