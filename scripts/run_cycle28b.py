"""Cycle 28B Causal Interoception & Phase-5 Falsification Suite Runner.

Runs locally on CPU reusing verified Cycle 28A-v3 20k T4 pilot checkpoints
(never touching confirmation seeds 2301-2305). Evaluates:
  - Part A: Level-1 fixed-hidden open-loop obs[21] sweep across treatments.
  - Part B: Synthetic negative (w_in[21,:]=0) and analytical positive (ars_positive)
            controls in both patchy and matched flat-uniform worlds.
  - Part C: Level-2A blind 8-arm paired closed-loop causal interventions.
  - Part D: Level-2B same-brain 2x2 external-vs-interoceptive cross-factorials
            (ortho_only and full_normalized) + deadzone_gate 3-arm comparison.
  - Part E: Phase-5 pre-registered falsification counterexamples:
            (1) spatially uniform flat world with matched carrying capacity;
            (2) held-out faster resource drift (oasis_drift_period=1000.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.c28a_train import make_c28a_train_protocol
from evo_lab.analysis.experiment_utils import (
    calibrate_obs_group_scales,
    get_code_digest,
    get_git_sha,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
)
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
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world
from scripts.run_cycle28a import build_cycle28a_conditions

PILOT_SEEDS = [2201, 2202, 2203]
RESERVED_SEEDS = {2301, 2302, 2303, 2304, 2305}


def _det_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int(zlib.crc32(raw) & 0x7FFFFFFF)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mean_ci95(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    m = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": m, "std": None, "ci95_low": None, "ci95_high": None}
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return {"n": n, "mean": m, "std": 0.0, "ci95_low": m, "ci95_high": m}
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    return {"n": n, "mean": m, "std": sd, "ci95_low": m - tcrit * se, "ci95_high": m + tcrit * se}


def _cross_seed_summary(per_seed_vals: dict[int, float]) -> dict[str, Any]:
    seeds = sorted(per_seed_vals.keys())
    vals = [float(per_seed_vals[s]) for s in seeds]
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr)) if n > 0 else None
    median_v = float(np.median(arr)) if n > 0 else None
    loo = [float(np.mean([vals[j] for j in range(n) if j != i])) for i in range(n)] if n >= 2 else []
    ci = _mean_ci95(vals)
    return {
        "n_seeds": n,
        "per_seed": {str(s): float(per_seed_vals[s]) for s in seeds},
        "mean": mean_v,
        "median": median_v,
        "std": ci["std"],
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "loo_min": float(min(loo)) if loo else None,
        "loo_max": float(max(loo)) if loo else None,
        "n_pos": int(sum(1 for v in vals if v > 0.0)),
        "n_neg": int(sum(1 for v in vals if v < 0.0)),
        "n_zero": int(sum(1 for v in vals if v == 0.0)),
    }


def _strip_arm_res(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "end_state"}


def _evaluate_forks(
    *,
    tag: str,
    cond_name: str,
    seed: int,
    src_state: WorldState,
    src_params: SimParams,
    eval_params: SimParams,
    shape: WorldShape,
    n_founders: int,
    w_steps: int,
    r_forks: int,
    arm_specs: list[tuple[str, int, int]],
    override_weights_fn: Any = None,
    failure_ledger: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run paired spatial forks with condition-matched donor schedules and strict invariants."""
    alive = np.asarray(src_state.alive, dtype=bool)
    alpha = np.asarray(src_state.body_genes, dtype=np.float32)[:, 1]
    pool_size = int(np.sum(alive & (alpha < 0.25)))
    if pool_size < 4:
        return {
            "ok": False,
            "reason": "insufficient_grazer_pool",
            "pool_size": pool_size,
            "forks": [],
        }

    mask_pairs = sorted({(int(mu), int(ma)) for _, mu, ma in arm_specs})
    fork_rows: list[dict[str, Any]] = []

    # Auto-check sham parity at fork 0 for every (mu, ma) mask that has a real arm
    sham_parity_max_diff: dict[str, float] = {}
    for f_idx in range(r_forks):
        subj_sample = _det_seed(tag, cond_name, seed, "subj_sample", f_idx)
        subj_perm = _det_seed(tag, cond_name, seed, "subj_perm", f_idx)
        subj_world = _det_seed(tag, cond_name, seed, "subj_world", f_idx)

        st0, init_info = build_single_species_initial_state(
            src_state,
            src_params,
            eval_params,
            shape,
            n_founders=n_founders,
            sample_seed=subj_sample,
            perm_seed=subj_perm,
            world_seed=subj_world,
            override_weights_fn=override_weights_fn,
        )
        if not init_info["ok"]:
            return {"ok": False, "reason": init_info["reason"], "pool_size": pool_size, "forks": fork_rows}

        donors_by_mask: dict[tuple[int, int], dict[str, Any]] = {}
        for mu, ma in mask_pairs:
            d_sample = _det_seed(tag, cond_name, seed, "donor_sample", f_idx, mu, ma)
            d_perm = _det_seed(tag, cond_name, seed, "donor_perm", f_idx, mu, ma)
            d_world = _det_seed(tag, cond_name, seed, "donor_world", f_idx, mu, ma)
            donor = record_donor_trajectories(
                src_state,
                src_params,
                eval_params,
                shape,
                n_founders=n_founders,
                w_steps=w_steps,
                sample_seed=d_sample,
                perm_seed=d_perm,
                world_seed=d_world,
                override_weights_fn=override_weights_fn,
                mask_underfoot=mu,
                mask_all_ext=ma,
            )
            if not donor["ok"]:
                return {"ok": False, "reason": donor["reason"], "pool_size": pool_size, "forks": fork_rows}
            donors_by_mask[(mu, ma)] = donor

        arm_results: dict[str, Any] = {}
        donor_telemetry: dict[str, Any] = {}
        for mu, ma in mask_pairs:
            d = donors_by_mask[(mu, ma)]
            donor_telemetry[f"m{mu}_{ma}"] = {
                "donor_e_mean": d["donor_e_mean"],
                "donor_e_std": d["donor_e_std"],
                "donor_e_lag1_autocorr": d["donor_e_lag1_autocorr"],
                "donor_min_alive_ratio": d["donor_min_alive_ratio"],
            }

        for arm_name, mu, ma in arm_specs:
            d = donors_by_mask[(mu, ma)]
            seq = d["donor_spd_seq"] if arm_name == "speed_replay" else d["donor_e_seq"]
            res = run_28b_closed_loop_arm(
                st0,
                eval_params,
                shape,
                arm_name=arm_name,
                donor_seq=seq,
                const_mean_e=d["donor_e_mean"],
                mask_underfoot=mu,
                mask_all_ext=ma,
                delay_lag=20,
            )
            arm_key = f"{arm_name}_u{mu}_a{ma}"
            clean_res = _strip_arm_res(res)
            if (not clean_res["invariants_ok"]) or clean_res["slot_saturated"] or clean_res["abs_rel_residual"] >= 1e-4:
                failure_ledger.append(
                    {
                        "tag": tag,
                        "cond": cond_name,
                        "seed": seed,
                        "fork": f_idx,
                        "arm_key": arm_key,
                        "invariants_ok": clean_res["invariants_ok"],
                        "slot_saturated": clean_res["slot_saturated"],
                        "abs_rel_residual": clean_res["abs_rel_residual"],
                    }
                )
                raise RuntimeError(
                    f"Physical invariant or saturation breach in {tag}/{cond_name}/s{seed}/f{f_idx}/{arm_key}: {clean_res}"
                )
            arm_results[arm_key] = clean_res

        # Enforce hard sham parity at fork 0 (and whenever explicitly requested) for every mask with real
        for mu, ma in mask_pairs:
            rk = f"real_u{mu}_a{ma}"
            sk = f"sham_u{mu}_a{ma}"
            if rk not in arm_results:
                continue
            if sk in arm_results:
                s_res = arm_results[sk]
            elif f_idx == 0:
                d = donors_by_mask[(mu, ma)]
                s_raw = run_28b_closed_loop_arm(
                    st0,
                    eval_params,
                    shape,
                    arm_name="sham",
                    donor_seq=d["donor_e_seq"],
                    const_mean_e=d["donor_e_mean"],
                    mask_underfoot=mu,
                    mask_all_ext=ma,
                    delay_lag=20,
                )
                s_res = _strip_arm_res(s_raw)
                if (not s_res["invariants_ok"]) or s_res["slot_saturated"] or s_res["abs_rel_residual"] >= 1e-4:
                    raise RuntimeError(
                        f"Sham invariant breach in {tag}/{cond_name}/s{seed}/f{f_idx} mask=({mu},{ma}): {s_res}"
                    )
            else:
                continue
            diff = abs(arm_results[rk]["mean_cum_graze_per_founder"] - s_res["mean_cum_graze_per_founder"])
            mkey = f"u{mu}_a{ma}"
            sham_parity_max_diff[mkey] = max(sham_parity_max_diff.get(mkey, 0.0), float(diff))
            if diff >= 1e-10:
                raise RuntimeError(
                    f"Sham parity breach in {tag}/{cond_name}/s{seed}/f{f_idx} mask=({mu},{ma}): diff={diff}"
                )

        fork_rows.append(
            {
                "fork": f_idx,
                "pool_size": init_info["pool_size"],
                "unique_founders": init_info["unique_founders"],
                "clone_rate": init_info["clone_rate"],
                "donor_telemetry": donor_telemetry,
                "arms": arm_results,
            }
        )

    # Aggregate paired arm means & within-seed paired differences
    arm_keys = [f"{a}_u{mu}_a{ma}" for a, mu, ma in arm_specs]
    agg_arms: dict[str, Any] = {}
    metric_names = [
        "mean_cum_graze_per_founder",
        "mean_net_energy_gain_per_founder",
        "survival_frac_W",
        "births_per_founder",
        "mean_time_in_rich_oasis",
        "mean_move_cost_per_founder",
        "mean_e_frac_alive",
        "mean_spd_alive",
        "mean_thrust_alive",
        "mean_abs_turn_alive",
    ]
    for ak in arm_keys:
        agg_arms[ak] = {
            mk: _mean_ci95([fr["arms"][ak][mk] for fr in fork_rows if fr["arms"][ak][mk] is not None])
            for mk in metric_names
        }

    return {
        "ok": True,
        "pool_size": pool_size,
        "mean_unique_founders": float(np.mean([fr["unique_founders"] for fr in fork_rows])),
        "mean_clone_rate": float(np.mean([fr["clone_rate"] for fr in fork_rows])),
        "sham_parity_max_diff": sham_parity_max_diff,
        "agg_arms": agg_arms,
        "forks": fork_rows,
    }


def _paired_diff_summary(fork_res: dict[str, Any], key_a: str, key_b: str, metric: str = "mean_cum_graze_per_founder") -> dict[str, Any]:
    forks = fork_res["forks"]
    vals_a = [fr["arms"][key_a][metric] for fr in forks]
    vals_b = [fr["arms"][key_b][metric] for fr in forks]
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mean_b = float(np.mean(vals_b)) if vals_b else 0.0
    ci = _mean_ci95(diffs)
    rel_pct = float(100.0 * ci["mean"] / abs(mean_b)) if (ci["mean"] is not None and abs(mean_b) > 1e-12) else None
    return {
        "mean_a": float(np.mean(vals_a)),
        "mean_b": mean_b,
        "abs_diff": ci["mean"],
        "within_seed_fork_ci95_low": ci["ci95_low"],
        "within_seed_fork_ci95_high": ci["ci95_high"],
        "rel_pct_of_b": rel_pct,
        "n_forks_a_gt_b": int(sum(1 for d in diffs if d > 0.0)),
        "n_forks": len(diffs),
    }


def _summarize_2x2_seed(fork_res: dict[str, Any]) -> dict[str, Any]:
    forks = fork_res["forks"]
    vis_diffs = [
        fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"]
        for fr in forks
    ]
    mask_diffs = [
        fr["arms"]["real_u1_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u1_a0"]["mean_cum_graze_per_founder"]
        for fr in forks
    ]
    interactions = [dm - dv for dv, dm in zip(vis_diffs, mask_diffs)]
    vis_replay = float(np.mean([fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks]))
    mask_replay = float(np.mean([fr["arms"]["donor_replay_u1_a0"]["mean_cum_graze_per_founder"] for fr in forks]))
    ci_v = _mean_ci95(vis_diffs)
    ci_m = _mean_ci95(mask_diffs)
    ci_i = _mean_ci95(interactions)
    rel_v = float(100.0 * ci_v["mean"] / max(1e-12, vis_replay))
    rel_m = float(100.0 * ci_m["mean"] / max(1e-12, mask_replay))
    return {
        "delta_visible": {
            **ci_v,
            "rel_pct": rel_v,
            "mean_real": float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks])),
            "mean_replay": vis_replay,
        },
        "delta_masked": {
            **ci_m,
            "rel_pct": rel_m,
            "mean_real": float(np.mean([fr["arms"]["real_u1_a0"]["mean_cum_graze_per_founder"] for fr in forks])),
            "mean_replay": mask_replay,
        },
        "substitution_interaction_masked_minus_visible": ci_i,
        "rel_substitution_pct_pts": float(rel_m - rel_v),
        "external_mask_cost_on_real": _mean_ci95(
            [
                fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["real_u1_a0"]["mean_cum_graze_per_founder"]
                for fr in forks
            ]
        ),
    }


def _load_pilot_states(
    pilot_dir: Path,
    cond_map: dict[str, SimParams],
    needed_conds: list[str],
    seeds: list[int],
) -> tuple[dict[tuple[str, int], WorldState], dict[str, Any]]:
    summary_path = pilot_dir / "c28a_v3_pilot.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing pilot summary JSON at {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_sha = _sha256_file(summary_path)

    train_shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
    train_ticks = 20000
    chunk = 1000
    train_protocol = make_c28a_train_protocol("pilot", chunk)
    train_code_digest = str(summary["train_code_digest"])
    git_sha = str(summary["git_sha"])

    part1_by_cond = {p["cond"]: {int(sr["seed"]): sr for sr in p["seeds"]} for p in summary["part1"]}
    ckpt_root = pilot_dir / "ckpt"

    states: dict[tuple[str, int], WorldState] = {}
    bundle_manifest: list[dict[str, Any]] = []
    for cname in needed_conds:
        cparams = cond_map[cname]
        for s in seeds:
            if s in RESERVED_SEEDS:
                raise ValueError(f"Seed {s} is strictly reserved for Cycle 28C!")
            expected_fp, _ = make_run_fingerprint(
                cname,
                cparams,
                train_shape,
                s,
                128,
                train_ticks,
                train_protocol,
                git_sha=git_sha,
                code_digest=train_code_digest,
            )
            recorded_fp = str(part1_by_cond[cname][s]["fingerprint"])
            if expected_fp != recorded_fp:
                raise RuntimeError(
                    f"Fingerprint drift for {cname} s{s}: expected={expected_fp} vs json={recorded_fp}"
                )
            bdir = ckpt_root / f"{cname}_s{s}_{expected_fp}"
            st, run_sum = load_verified_checkpoint_bundle(
                bdir, train_shape, cparams, expected_fp, expected_ticks=train_ticks
            )
            if int(run_sum["pop"]) != int(part1_by_cond[cname][s]["pop"]):
                raise RuntimeError(f"Loaded bundle pop mismatch for {cname} s{s}")
            states[(cname, s)] = st
            bundle_manifest.append(
                {
                    "cond": cname,
                    "seed": s,
                    "fingerprint": expected_fp,
                    "pop": int(run_sum["pop"]),
                    "n_grazer": int(run_sum["n_grazer"]),
                    "n_predator": int(run_sum["n_predator"]),
                }
            )
    return states, {
        "pilot_summary_path": str(summary_path),
        "pilot_summary_sha256": summary_sha,
        "train_git_sha": git_sha,
        "train_code_digest": train_code_digest,
        "verified_bundles": bundle_manifest,
    }


def _make_quick_states(cond_map: dict[str, SimParams], needed_conds: list[str], seeds: list[int], init_shape: WorldShape):
    states: dict[tuple[str, int], WorldState] = {}
    for cname in needed_conds:
        for s in seeds:
            st = init_world(init_shape, cond_map[cname], seed=s + 50000, init_pop=32)
            body = np.asarray(st.body_genes, dtype=np.float32).copy()
            body[:, 1] = 0.05  # pure grazers for quick smoke testing
            st = st._replace(body_genes=jnp.asarray(body))
            states[(cname, s)] = st
    return states


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 28B causal interoception & Phase-5 counterexamples.")
    parser.add_argument("--pilot-dir", type=Path, default=ROOT.parent / "c28a_v3_pilot")
    parser.add_argument("--out-json", type=Path, default=ROOT.parent / "c28b_results" / "c28b_20k_results.json")
    parser.add_argument("--r-forks", type=int, default=8)
    parser.add_argument("--r-aux", type=int, default=4)
    parser.add_argument("--w-steps", type=int, default=500)
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke mode (no archive needed).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    failure_ledger: list[dict[str, Any]] = []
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

    if args.quick:
        calib_shape = WorldShape(max_agents=64, grid_size=16, world_size=128.0)
        eval_shape = WorldShape(max_agents=64, grid_size=16, world_size=128.0)
        calib = calibrate_obs_group_scales(
            calib_shape, pb, calib_seeds=(82001, 82002), init_pop=32, target_group_rms=0.15
        )
        conds = build_cycle28a_conditions(pb, calib)
        cond_map = {k: v for k, v in conds}
        seeds = [2201]
        n_founders = 16
        w_steps = 40
        r_forks = 2
        r_aux = 2
        needed = ["blind", "ortho_only", "full_normalized", "deadzone_gate", "continuous_gate_matched", "full_raw"]
        states = _make_quick_states(cond_map, needed, seeds, calib_shape)
        pilot_info = {"mode": "quick_synthetic", "verified_bundles": []}
    else:
        summary_path = args.pilot_dir / "c28a_v3_pilot.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing pilot summary JSON at {summary_path}")
        pilot_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        eval_shape = WorldShape(max_agents=640, grid_size=64, world_size=256.0)
        calib = pilot_summary["calibration"]
        conds = build_cycle28a_conditions(pb, calib)
        cond_map = {k: v for k, v in conds}
        seeds = list(PILOT_SEEDS)
        n_founders = 64
        w_steps = int(args.w_steps)
        r_forks = int(args.r_forks)
        r_aux = int(args.r_aux)
        needed = ["blind", "ortho_only", "full_normalized", "deadzone_gate", "continuous_gate_matched", "full_raw"]
        states, pilot_info = _load_pilot_states(args.pilot_dir, cond_map, needed, seeds)

    eval_patchy = make_28b_duel_params(pb)
    pb_flat, mean_cap_patchy = make_flat_world_params(pb, eval_shape)
    eval_flat = make_28b_duel_params(pb_flat)
    eval_drift1000 = make_28b_duel_params(pb._replace(oasis_drift_period=1000.0))

    # Part A: Level-1 fixed-hidden open-loop energy sweep
    t_a = time.perf_counter()
    part_a_l1: dict[str, Any] = {}
    for cname in needed:
        s_rows = {}
        for s in seeds:
            s_rows[str(s)] = level1_open_loop_energy_sweep(states[(cname, s)], cond_map[cname], eval_shape, seed=s)
        part_a_l1[cname] = {
            "per_seed": s_rows,
            "r0_mean_l2_delta": float(np.mean([s_rows[str(s)]["by_resource"]["r_0.0"]["action_l2_delta_09_vs_01"] for s in seeds])),
            "r08_mean_l2_delta": float(np.mean([s_rows[str(s)]["by_resource"]["r_0.8"]["action_l2_delta_09_vs_01"] for s in seeds])),
            "r0_d_thrust_09_01": _cross_seed_summary(
                {s: s_rows[str(s)]["by_resource"]["r_0.0"]["d_thrust_high_minus_low"] for s in seeds}
            ),
            "r0_d_turn_09_01": _cross_seed_summary(
                {s: s_rows[str(s)]["by_resource"]["r_0.0"]["d_turn_abs_high_minus_low"] for s in seeds}
            ),
        }
    dt_a = time.perf_counter() - t_a
    print(f"[28B] Part A (Level-1) done in {dt_a:.1f}s", file=sys.stderr, flush=True)

    # Part B: Empirical Instrument Controls (Negative control + Synthetic ARS Positive control in Patchy & Flat)
    t_b = time.perf_counter()
    neg_ctrl = _evaluate_forks(
        tag="ctrl_neg_zero_win21",
        cond_name="blind",
        seed=seeds[0],
        src_state=states[("blind", seeds[0])],
        src_params=cond_map["blind"],
        eval_params=eval_patchy,
        shape=eval_shape,
        n_founders=n_founders,
        w_steps=w_steps,
        r_forks=r_aux,
        arm_specs=[("real", 0, 0), ("donor_replay", 0, 0), ("sign_inverted_e", 0, 0)],
        override_weights_fn=zero_energy_weights_fn(eval_shape.obs_dim, eval_shape.hidden_dim),
        failure_ledger=failure_ledger,
    )
    neg_max_diff = max(
        max(
            abs(fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"]),
            abs(fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["sign_inverted_e_u0_a0"]["mean_cum_graze_per_founder"]),
        )
        for fr in neg_ctrl["forks"]
    )
    if neg_max_diff >= 1e-6:
        raise RuntimeError(f"Negative control w_in[21,:]=0 failed: max_diff={neg_max_diff}")

    # Synthetic Positive Control built on top of blind s2201 body genes
    st_pos_src = states[("blind", seeds[0])]
    w_pos = make_synthetic_interoceptive_controller_weights(
        eval_shape.obs_dim, eval_shape.hidden_dim, eval_shape.act_dim, mode="ars_positive"
    )
    st_pos_src = st_pos_src._replace(
        brain_weights=jnp.broadcast_to(jnp.asarray(w_pos), st_pos_src.brain_weights.shape)
    )
    pos_arms = [("real", 0, 0), ("donor_replay", 0, 0), ("constant_mean_e", 0, 0), ("sign_inverted_e", 0, 0)]
    pos_patchy = _evaluate_forks(
        tag="ctrl_pos_ars_patchy",
        cond_name="ars_positive",
        seed=seeds[0],
        src_state=st_pos_src,
        src_params=cond_map["blind"],
        eval_params=eval_patchy,
        shape=eval_shape,
        n_founders=n_founders,
        w_steps=w_steps,
        r_forks=r_aux,
        arm_specs=pos_arms,
        failure_ledger=failure_ledger,
    )
    pos_flat = _evaluate_forks(
        tag="ctrl_pos_ars_flat",
        cond_name="ars_positive",
        seed=seeds[0],
        src_state=st_pos_src,
        src_params=cond_map["blind"],
        eval_params=eval_flat,
        shape=eval_shape,
        n_founders=n_founders,
        w_steps=w_steps,
        r_forks=r_aux,
        arm_specs=pos_arms,
        failure_ledger=failure_ledger,
    )
    part_b_controls = {
        "negative_zero_win21": {
            "max_abs_diff_graze": float(neg_max_diff),
            "passed": bool(neg_max_diff < 1e-6),
            "real_vs_replay": _paired_diff_summary(neg_ctrl, "real_u0_a0", "donor_replay_u0_a0"),
            "details": neg_ctrl,
        },
        "positive_ars_patchy": {
            "real_vs_replay": _paired_diff_summary(pos_patchy, "real_u0_a0", "donor_replay_u0_a0"),
            "real_vs_sign_inverted": _paired_diff_summary(pos_patchy, "real_u0_a0", "sign_inverted_e_u0_a0"),
            "real_vs_constant_mean": _paired_diff_summary(pos_patchy, "real_u0_a0", "constant_mean_e_u0_a0"),
            "rich_oasis_diff": _paired_diff_summary(pos_patchy, "real_u0_a0", "donor_replay_u0_a0", "mean_time_in_rich_oasis"),
            "details": pos_patchy,
        },
        "positive_ars_flat": {
            "real_vs_replay": _paired_diff_summary(pos_flat, "real_u0_a0", "donor_replay_u0_a0"),
            "real_vs_sign_inverted": _paired_diff_summary(pos_flat, "real_u0_a0", "sign_inverted_e_u0_a0"),
            "net_energy_diff": _paired_diff_summary(pos_flat, "real_u0_a0", "donor_replay_u0_a0", "mean_net_energy_gain_per_founder"),
            "details": pos_flat,
        },
    }
    dt_b = time.perf_counter() - t_b
    print(f"[28B] Part B (Controls) done in {dt_b:.1f}s", file=sys.stderr, flush=True)

    # Part C: Level-2A blind 8-arm paired causal interventions
    t_c = time.perf_counter()
    blind_arms = [
        ("real", 0, 0),
        ("donor_replay", 0, 0),
        ("constant_mean_e", 0, 0),
        ("delayed_e", 0, 0),
        ("sign_inverted_e", 0, 0),
        ("speed_replay", 0, 0),
        ("memoryless", 0, 0),
    ]
    blind_per_seed: dict[str, Any] = {}
    for s in seeds:
        fres = _evaluate_forks(
            tag="28B_blind_patchy",
            cond_name="blind",
            seed=s,
            src_state=states[("blind", s)],
            src_params=cond_map["blind"],
            eval_params=eval_patchy,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_forks,
            arm_specs=blind_arms,
            failure_ledger=failure_ledger,
        )
        diffs = {
            f"{arm}_minus_real": _paired_diff_summary(fres, f"{arm}_u0_a0", "real_u0_a0")
            for arm, _, _ in blind_arms
            if arm != "real"
        }
        diffs["real_minus_donor_replay"] = _paired_diff_summary(fres, "real_u0_a0", "donor_replay_u0_a0")
        diffs["real_minus_sign_inverted"] = _paired_diff_summary(fres, "real_u0_a0", "sign_inverted_e_u0_a0")
        diffs["real_minus_speed_replay"] = _paired_diff_summary(fres, "real_u0_a0", "speed_replay_u0_a0")
        diffs["real_minus_memoryless"] = _paired_diff_summary(fres, "real_u0_a0", "memoryless_u0_a0")
        diffs["real_minus_delayed_e"] = _paired_diff_summary(fres, "real_u0_a0", "delayed_e_u0_a0")
        diffs["real_minus_constant_mean"] = _paired_diff_summary(fres, "real_u0_a0", "constant_mean_e_u0_a0")
        diffs["real_minus_replay_net_energy"] = _paired_diff_summary(
            fres, "real_u0_a0", "donor_replay_u0_a0", "mean_net_energy_gain_per_founder"
        )
        diffs["real_minus_replay_rich_oasis"] = _paired_diff_summary(
            fres, "real_u0_a0", "donor_replay_u0_a0", "mean_time_in_rich_oasis"
        )
        diffs["real_minus_replay_move_cost"] = _paired_diff_summary(
            fres, "real_u0_a0", "donor_replay_u0_a0", "mean_move_cost_per_founder"
        )
        diffs["real_minus_replay_survival"] = _paired_diff_summary(
            fres, "real_u0_a0", "donor_replay_u0_a0", "survival_frac_W"
        )
        diffs["real_minus_replay_births"] = _paired_diff_summary(
            fres, "real_u0_a0", "donor_replay_u0_a0", "births_per_founder"
        )
        blind_per_seed[str(s)] = {"forks_summary": fres, "contrasts": diffs}
        print(f"[28B] Part C blind seed {s} done ({time.perf_counter() - t_c:.1f}s)", file=sys.stderr, flush=True)

    part_c_blind = {
        "per_seed": blind_per_seed,
        "cross_seed_contrasts": {
            ck: _cross_seed_summary({s: blind_per_seed[str(s)]["contrasts"][ck]["abs_diff"] for s in seeds})
            for ck in (
                "real_minus_donor_replay",
                "real_minus_sign_inverted",
                "real_minus_constant_mean",
                "real_minus_delayed_e",
                "real_minus_speed_replay",
                "real_minus_memoryless",
            )
        },
        "cross_seed_rel_pct": {
            ck: _cross_seed_summary({s: blind_per_seed[str(s)]["contrasts"][ck]["rel_pct_of_b"] for s in seeds})
            for ck in (
                "real_minus_donor_replay",
                "real_minus_sign_inverted",
                "real_minus_constant_mean",
                "real_minus_delayed_e",
                "real_minus_speed_replay",
                "real_minus_memoryless",
            )
        },
    }
    dt_c = time.perf_counter() - t_c

    # Part D: Level-2B same-brain 2x2 external vs interoceptive substitution + deadzone comparison
    t_d = time.perf_counter()
    ortho_2x2_arms = [
        ("real", 0, 0),
        ("donor_replay", 0, 0),
        ("sign_inverted_e", 0, 0),
        ("real", 1, 0),
        ("donor_replay", 1, 0),
        ("sign_inverted_e", 1, 0),
    ]
    ortho_per_seed = {}
    for s in seeds:
        fres = _evaluate_forks(
            tag="28B_ortho_2x2_patchy",
            cond_name="ortho_only",
            seed=s,
            src_state=states[("ortho_only", s)],
            src_params=cond_map["ortho_only"],
            eval_params=eval_patchy,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_forks,
            arm_specs=ortho_2x2_arms,
            failure_ledger=failure_ledger,
        )
        ortho_per_seed[str(s)] = {"forks_summary": fres, "two_by_two": _summarize_2x2_seed(fres)}
        print(f"[28B] Part D ortho_only seed {s} done ({time.perf_counter() - t_d:.1f}s)", file=sys.stderr, flush=True)

    fullnorm_arms = [
        ("real", 0, 0),
        ("donor_replay", 0, 0),
        ("real", 1, 0),
        ("donor_replay", 1, 0),
        ("real", 0, 1),
        ("donor_replay", 0, 1),
    ]
    fullnorm_per_seed = {}
    for s in seeds:
        fres = _evaluate_forks(
            tag="28B_fullnorm_2x3_patchy",
            cond_name="full_normalized",
            seed=s,
            src_state=states[("full_normalized", s)],
            src_params=cond_map["full_normalized"],
            eval_params=eval_patchy,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_aux,
            arm_specs=fullnorm_arms,
            failure_ledger=failure_ledger,
        )
        forks = fres["forks"]
        d_vis = [fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks]
        d_uf = [fr["arms"]["real_u1_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u1_a0"]["mean_cum_graze_per_founder"] for fr in forks]
        d_all = [fr["arms"]["real_u0_a1"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a1"]["mean_cum_graze_per_founder"] for fr in forks]
        fullnorm_per_seed[str(s)] = {
            "forks_summary": fres,
            "delta_visible": _mean_ci95(d_vis),
            "delta_underfoot_masked": _mean_ci95(d_uf),
            "delta_all_ext_masked": _mean_ci95(d_all),
            "interaction_all_ext_minus_visible": _mean_ci95([a - v for v, a in zip(d_vis, d_all)]),
            "ext_all_mask_cost_on_real": _mean_ci95(
                [fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["real_u0_a1"]["mean_cum_graze_per_founder"] for fr in forks]
            ),
        }
        print(f"[28B] Part D full_normalized seed {s} done ({time.perf_counter() - t_d:.1f}s)", file=sys.stderr, flush=True)

    deadzone_arms = [("real", 0, 0), ("donor_replay", 0, 0), ("sign_inverted_e", 0, 0), ("real", 0, 1), ("donor_replay", 0, 1)]
    deadzone_per_seed = {}
    for s in seeds:
        fres = _evaluate_forks(
            tag="28B_deadzone_patchy",
            cond_name="deadzone_gate",
            seed=s,
            src_state=states[("deadzone_gate", s)],
            src_params=cond_map["deadzone_gate"],
            eval_params=eval_patchy,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_aux,
            arm_specs=deadzone_arms,
            failure_ledger=failure_ledger,
        )
        deadzone_per_seed[str(s)] = {
            "forks_summary": fres,
            "delta_visible": _paired_diff_summary(fres, "real_u0_a0", "donor_replay_u0_a0"),
            "delta_all_ext_masked": _paired_diff_summary(fres, "real_u0_a1", "donor_replay_u0_a1"),
        }
        print(f"[28B] Part D deadzone_gate seed {s} done ({time.perf_counter() - t_d:.1f}s)", file=sys.stderr, flush=True)

    part_d_cross = {
        "ortho_only": {
            "per_seed": ortho_per_seed,
            "cross_seed": {
                "delta_visible": _cross_seed_summary({s: ortho_per_seed[str(s)]["two_by_two"]["delta_visible"]["mean"] for s in seeds}),
                "delta_masked": _cross_seed_summary({s: ortho_per_seed[str(s)]["two_by_two"]["delta_masked"]["mean"] for s in seeds}),
                "substitution_interaction": _cross_seed_summary(
                    {s: ortho_per_seed[str(s)]["two_by_two"]["substitution_interaction_masked_minus_visible"]["mean"] for s in seeds}
                ),
            },
        },
        "full_normalized": {
            "per_seed": fullnorm_per_seed,
            "cross_seed": {
                "delta_visible": _cross_seed_summary({s: fullnorm_per_seed[str(s)]["delta_visible"]["mean"] for s in seeds}),
                "delta_underfoot_masked": _cross_seed_summary({s: fullnorm_per_seed[str(s)]["delta_underfoot_masked"]["mean"] for s in seeds}),
                "delta_all_ext_masked": _cross_seed_summary({s: fullnorm_per_seed[str(s)]["delta_all_ext_masked"]["mean"] for s in seeds}),
                "interaction_all_ext_minus_visible": _cross_seed_summary(
                    {s: fullnorm_per_seed[str(s)]["interaction_all_ext_minus_visible"]["mean"] for s in seeds}
                ),
            },
        },
        "deadzone_gate": {
            "per_seed": deadzone_per_seed,
            "cross_seed": {
                "delta_visible": _cross_seed_summary({s: deadzone_per_seed[str(s)]["delta_visible"]["abs_diff"] for s in seeds}),
                "delta_all_ext_masked": _cross_seed_summary(
                    {s: deadzone_per_seed[str(s)]["delta_all_ext_masked"]["abs_diff"] for s in seeds}
                ),
            },
        },
    }
    dt_d = time.perf_counter() - t_d

    # Part E: Phase-5 Pre-registered Counterexamples (Flat uniform world & Drift=1000 world)
    t_e = time.perf_counter()
    flat_blind_arms = [
        ("real", 0, 0),
        ("donor_replay", 0, 0),
        ("constant_mean_e", 0, 0),
        ("sign_inverted_e", 0, 0),
        ("speed_replay", 0, 0),
        ("memoryless", 0, 0),
    ]
    flat_ortho_arms = [("real", 0, 0), ("donor_replay", 0, 0), ("real", 1, 0), ("donor_replay", 1, 0)]
    flat_blind_per_seed = {}
    flat_ortho_per_seed = {}
    drift_blind_per_seed = {}
    drift_ortho_per_seed = {}

    for s in seeds:
        fb = _evaluate_forks(
            tag="P5_flat_blind",
            cond_name="blind",
            seed=s,
            src_state=states[("blind", s)],
            src_params=cond_map["blind"],
            eval_params=eval_flat,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_forks,
            arm_specs=flat_blind_arms,
            failure_ledger=failure_ledger,
        )
        flat_blind_per_seed[str(s)] = {
            "forks_summary": fb,
            "real_minus_donor_replay": _paired_diff_summary(fb, "real_u0_a0", "donor_replay_u0_a0"),
            "real_minus_sign_inverted": _paired_diff_summary(fb, "real_u0_a0", "sign_inverted_e_u0_a0"),
            "real_minus_speed_replay": _paired_diff_summary(fb, "real_u0_a0", "speed_replay_u0_a0"),
            "real_minus_memoryless": _paired_diff_summary(fb, "real_u0_a0", "memoryless_u0_a0"),
            "net_energy_real_minus_replay": _paired_diff_summary(
                fb, "real_u0_a0", "donor_replay_u0_a0", "mean_net_energy_gain_per_founder"
            ),
            "move_cost_real_minus_replay": _paired_diff_summary(
                fb, "real_u0_a0", "donor_replay_u0_a0", "mean_move_cost_per_founder"
            ),
        }
        fo = _evaluate_forks(
            tag="P5_flat_ortho",
            cond_name="ortho_only",
            seed=s,
            src_state=states[("ortho_only", s)],
            src_params=cond_map["ortho_only"],
            eval_params=eval_flat,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_forks,
            arm_specs=flat_ortho_arms,
            failure_ledger=failure_ledger,
        )
        flat_ortho_per_seed[str(s)] = {"forks_summary": fo, "two_by_two": _summarize_2x2_seed(fo)}

        db = _evaluate_forks(
            tag="P5_drift1000_blind",
            cond_name="blind",
            seed=s,
            src_state=states[("blind", s)],
            src_params=cond_map["blind"],
            eval_params=eval_drift1000,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_aux,
            arm_specs=[("real", 0, 0), ("donor_replay", 0, 0), ("sign_inverted_e", 0, 0)],
            failure_ledger=failure_ledger,
        )
        drift_blind_per_seed[str(s)] = {
            "forks_summary": db,
            "real_minus_donor_replay": _paired_diff_summary(db, "real_u0_a0", "donor_replay_u0_a0"),
            "real_minus_sign_inverted": _paired_diff_summary(db, "real_u0_a0", "sign_inverted_e_u0_a0"),
        }
        do = _evaluate_forks(
            tag="P5_drift1000_ortho",
            cond_name="ortho_only",
            seed=s,
            src_state=states[("ortho_only", s)],
            src_params=cond_map["ortho_only"],
            eval_params=eval_drift1000,
            shape=eval_shape,
            n_founders=n_founders,
            w_steps=w_steps,
            r_forks=r_aux,
            arm_specs=flat_ortho_arms,
            failure_ledger=failure_ledger,
        )
        drift_ortho_per_seed[str(s)] = {"forks_summary": do, "two_by_two": _summarize_2x2_seed(do)}
        print(f"[28B] Part E counterexamples seed {s} done ({time.perf_counter() - t_e:.1f}s)", file=sys.stderr, flush=True)

    part_e_counterexamples = {
        "flat_world_matched_mean_cap": mean_cap_patchy,
        "flat_world_oasis_desert_floor": float(pb_flat.oasis_desert_floor),
        "flat_blind": {
            "per_seed": flat_blind_per_seed,
            "cross_seed_real_minus_replay": _cross_seed_summary(
                {s: flat_blind_per_seed[str(s)]["real_minus_donor_replay"]["abs_diff"] for s in seeds}
            ),
            "cross_seed_real_minus_sign_inv": _cross_seed_summary(
                {s: flat_blind_per_seed[str(s)]["real_minus_sign_inverted"]["abs_diff"] for s in seeds}
            ),
            "cross_seed_real_minus_speed_replay": _cross_seed_summary(
                {s: flat_blind_per_seed[str(s)]["real_minus_speed_replay"]["abs_diff"] for s in seeds}
            ),
            "cross_seed_real_minus_memoryless": _cross_seed_summary(
                {s: flat_blind_per_seed[str(s)]["real_minus_memoryless"]["abs_diff"] for s in seeds}
            ),
        },
        "flat_ortho_2x2": {
            "per_seed": flat_ortho_per_seed,
            "cross_seed_delta_visible": _cross_seed_summary(
                {s: flat_ortho_per_seed[str(s)]["two_by_two"]["delta_visible"]["mean"] for s in seeds}
            ),
            "cross_seed_delta_masked": _cross_seed_summary(
                {s: flat_ortho_per_seed[str(s)]["two_by_two"]["delta_masked"]["mean"] for s in seeds}
            ),
            "cross_seed_interaction": _cross_seed_summary(
                {s: flat_ortho_per_seed[str(s)]["two_by_two"]["substitution_interaction_masked_minus_visible"]["mean"] for s in seeds}
            ),
        },
        "drift1000_blind": {
            "per_seed": drift_blind_per_seed,
            "cross_seed_real_minus_replay": _cross_seed_summary(
                {s: drift_blind_per_seed[str(s)]["real_minus_donor_replay"]["abs_diff"] for s in seeds}
            ),
        },
        "drift1000_ortho_2x2": {
            "per_seed": drift_ortho_per_seed,
            "cross_seed_delta_visible": _cross_seed_summary(
                {s: drift_ortho_per_seed[str(s)]["two_by_two"]["delta_visible"]["mean"] for s in seeds}
            ),
            "cross_seed_delta_masked": _cross_seed_summary(
                {s: drift_ortho_per_seed[str(s)]["two_by_two"]["delta_masked"]["mean"] for s in seeds}
            ),
            "cross_seed_interaction": _cross_seed_summary(
                {s: drift_ortho_per_seed[str(s)]["two_by_two"]["substitution_interaction_masked_minus_visible"]["mean"] for s in seeds}
            ),
        },
    }
    dt_e = time.perf_counter() - t_e
    total_dt = time.perf_counter() - t0

    out = {
        "protocol": "cycle28b_v1_quick" if args.quick else "cycle28b_v1",
        "git_sha": get_git_sha(ROOT),
        "code_digest": get_code_digest(ROOT, extra_paths=[Path(__file__)]),
        "devices": [str(d) for d in jax.devices()],
        "config": {
            "eval_shape": {"max_agents": eval_shape.max_agents, "grid_size": eval_shape.grid_size, "world_size": eval_shape.world_size},
            "seeds": seeds,
            "n_founders": n_founders,
            "w_steps": w_steps,
            "r_forks": r_forks,
            "r_aux": r_aux,
            "primary_metric": "mean_cum_graze_per_founder",
        },
        "pilot_verification": pilot_info,
        "failure_ledger": failure_ledger,
        "timing_sec": {
            "part_a_l1": dt_a,
            "part_b_controls": dt_b,
            "part_c_blind": dt_c,
            "part_d_cross": dt_d,
            "part_e_counterexamples": dt_e,
            "total": total_dt,
        },
        "part_a_level1": part_a_l1,
        "part_b_controls": part_b_controls,
        "part_c_blind_8arm": part_c_blind,
        "part_d_cross_factorial": part_d_cross,
        "part_e_counterexamples": part_e_counterexamples,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, separators=(",", ":"), allow_nan=False)
    args.out_json.write_text(text, encoding="utf-8")

    # Compact stdout summary
    print(
        json.dumps(
            {
                "protocol": out["protocol"],
                "total_sec": round(total_dt, 2),
                "n_failures": len(failure_ledger),
                "neg_ctrl_max_diff": part_b_controls["negative_zero_win21"]["max_abs_diff_graze"],
                "pos_ctrl_patchy_diff": part_b_controls["positive_ars_patchy"]["real_vs_replay"]["abs_diff"],
                "blind_real_minus_replay": part_c_blind["cross_seed_contrasts"]["real_minus_donor_replay"],
                "blind_real_minus_memoryless": part_c_blind["cross_seed_contrasts"]["real_minus_memoryless"],
                "ortho_sub_interaction": part_d_cross["ortho_only"]["cross_seed"]["substitution_interaction"],
                "flat_blind_real_minus_replay": part_e_counterexamples["flat_blind"]["cross_seed_real_minus_replay"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
