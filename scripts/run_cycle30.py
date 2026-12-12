"""Cycle 30 experiment runner [ARC B FROZEN / P0.2-HARDENED PENDING DIRECTION-1 COMPLETION]."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.experiment_utils import (
    build_shuffled_mixed_state,
    check_physical_invariants,
    classify_duel_outcome,
    get_code_digest,
    get_git_sha,
    sample_trophic_pool,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.analysis.tox_eval import run_or_load_tox_seed
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import run_chunk

HUE_WEIGHT_ROWS = [11, 12, 15, 16, 19, 20]


def _zero_hue_input_weights(weights: np.ndarray, obs_dim: int = 24, hidden_dim: int = 16) -> np.ndarray:
    """Zero CTRNN input-layer weights for hue observation rows [11, 12, 15, 16, 19, 20]."""
    out = weights.copy()
    n_in = obs_dim * hidden_dim
    w_in = out[:, :n_in].reshape((-1, obs_dim, hidden_dim))
    w_in[:, HUE_WEIGHT_ROWS, :] = 0.0
    out[:, :n_in] = w_in.reshape((-1, n_in))
    return out


def _run_predator_duel(
    st_sighted: WorldState,
    st_opp_prd: WorldState,
    n_prd_each: int,
    n_grz_shared: int,
    params: SimParams,
    shape: WorldShape,
    ticks: int,
    seed: int,
    opp_sensor_gate_zero: bool = False,
    opp_mask_hue_weights: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    samp_grz = sample_trophic_pool(st_sighted, "grazer", n_grz_shared, rng, min_pool=2)
    samp_pa = sample_trophic_pool(st_sighted, "predator", n_prd_each, rng, min_pool=2)
    samp_pb = sample_trophic_pool(st_opp_prd, "predator", n_prd_each, rng, min_pool=2)

    if not samp_grz["ok"] or not samp_pa["ok"] or not samp_pb["ok"]:
        return {
            "status": "not_evaluable",
            "reason": f"G:{samp_grz['reason']}|PA:{samp_pa['reason']}|PB:{samp_pb['reason']}",
            "n_prdA": None,
            "n_prdB": None,
            "n_clA": None,
            "n_clB": None,
            "sh_prdA": None,
            "win_a": None,
            "pool_g": samp_grz["pool_size"],
            "pool_pa": samp_pa["pool_size"],
            "pool_pb": samp_pb["pool_size"],
            "abs_rr": None,
            "step_rel_rr": None,
            "invariants_ok": None,
        }

    w_b = np.asarray(st_opp_prd.brain_weights, dtype=np.float32)[samp_pb["indices"]]
    if opp_mask_hue_weights:
        w_b = _zero_hue_input_weights(w_b, obs_dim=shape.obs_dim, hidden_dim=shape.hidden_dim)

    st = build_shuffled_mixed_state(
        cohorts=[
            {"clade_label": 10, "state": st_sighted, "indices": samp_grz["indices"], "gate_override": 1.0},
            {"clade_label": 1, "state": st_sighted, "indices": samp_pa["indices"], "gate_override": 1.0},
            {
                "clade_label": 2,
                "state": st_opp_prd,
                "indices": samp_pb["indices"],
                "gate_override": 0.0 if opp_sensor_gate_zero else 1.0,
                "weights_override": w_b,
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

    alive_e = np.asarray(st_end.alive, dtype=bool)
    clades_e = np.asarray(st_end.clade_id, dtype=np.int32)
    alpha_e = np.asarray(st_end.body_genes, dtype=np.float32)[:, 1]
    n_pa = int(np.sum(alive_e & (clades_e == 1) & (alpha_e > 0.65)))
    n_pb = int(np.sum(alive_e & (clades_e == 2) & (alpha_e > 0.65)))
    n_ca = int(np.sum(alive_e & (clades_e == 1)))
    n_cb = int(np.sum(alive_e & (clades_e == 2)))

    if not inv["ok"]:
        status = "invalid_invariants"
        sh_prd_a = None
        win_a = None
    elif n_ca == 0 and n_cb == 0:
        status = "double_extinction"
        sh_prd_a = None
        win_a = None
    elif n_pa == 0 and n_pb == 0:
        status = "trophic_loss"
        sh_prd_a = None
        win_a = None
    else:
        outcome = classify_duel_outcome(n_pa, n_pb, init_share_a=0.5)
        status = outcome["status"]
        sh_prd_a = outcome["share_a"]
        win_a = outcome["win_a"]

    return {
        "status": status,
        "n_prdA": n_pa,
        "n_prdB": n_pb,
        "n_clA": n_ca,
        "n_clB": n_cb,
        "sh_prdA": sh_prd_a,
        "win_a": win_a,
        "pool_g": samp_grz["pool_size"],
        "pool_pa": samp_pa["pool_size"],
        "uniq_pa": samp_pa["unique_founders"],
        "pool_pb": samp_pb["pool_size"],
        "uniq_pb": samp_pb["unique_founders"],
        "abs_rr": inv["abs_rel_residual"],
        "step_rel_rr": inv["max_abs_step_rel_residual"],
        "min_cell_r": inv["min_cell_r"],
        "min_corpse_heat": inv["min_corpse_heat"],
        "min_graze_flow": inv["min_graze_flow"],
        "bite_hits": inv["bite_hits"],
        "poison_dmg": inv["poison_dmg"],
        "poison_deaths": inv["poison_deaths"],
        "poison_deaths_overlap": inv["poison_deaths_overlap"],
        "invariants_ok": inv["ok"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 30 toxic ecology N=5 confirmation & predator duels.")
    parser.add_argument("--regime", choices=["mild", "strong"], default="strong")
    parser.add_argument("--toxin-cost", type=float, default=None)
    parser.add_argument("--toxin-damage", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c30_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c30_summary.json"))
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke test configuration.")
    args = parser.parse_args()

    t_cost = 0.008 if args.regime == "mild" else 0.015
    t_dmg = 1.2 if args.regime == "mild" else 2.5
    if args.toxin_cost is not None:
        t_cost = args.toxin_cost
    if args.toxin_damage is not None:
        t_dmg = args.toxin_damage
    if not (math.isfinite(t_cost) and math.isfinite(t_dmg) and t_cost >= 0.0 and t_dmg >= 0.0):
        raise ValueError(f"toxin_cost ({t_cost}) and toxin_damage ({t_dmg}) must be finite and non-negative")

    protocol = "cycle30_quick" if args.quick else "cycle30_full"
    git_sha = get_git_sha(ROOT)
    code_digest = get_code_digest(ROOT, extra_paths=[Path(__file__)])

    if args.quick:
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks, chunk = 40, 20
        seeds = [2101]
        duel_ticks, reps = 20, 1
        n_prd_each, n_grz_shared = 4, 10
        max_preds = 16
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 50000, 1000
        seeds = [2101, 2102, 2103, 2104, 2105]
        duel_ticks, reps = 3000, 3
        n_prd_each, n_grz_shared = 40, 120
        max_preds = 128

    base_tox = make_preset("exp1a")._replace(
        evolve_toxin=1,
        init_toxin=0.1,
        mutation_std_toxin=0.06,
        toxin_cost_coeff=t_cost,
        toxin_damage_coeff=t_dmg,
    )
    conds = [
        ("sighted_full", base_tox._replace(obs_channel_mask=0)),
        ("vis_only", base_tox._replace(obs_channel_mask=2)),
        ("hue_blind", base_tox._replace(hue_sense_scale=0.0)),
        ("sensor_blind", base_tox._replace(sensor_blind=1)),
    ]

    states: dict[tuple[str, int], WorldState] = {}
    valid_flags: dict[tuple[str, int], bool] = {}
    part1: list[dict[str, Any]] = []
    max_rr_p1 = 0.0
    all_invariants_ok = True

    for cname, cparams in conds:
        s_rows = []
        for s in seeds:
            st, seed_row = run_or_load_tox_seed(
                cname, cparams, shape, s, init_pop, ticks, chunk, protocol, git_sha, code_digest, args.out_dir, max_preds
            )
            max_rr_p1 = max(max_rr_p1, float(seed_row["max_rr"]))
            all_invariants_ok = all_invariants_ok and bool(seed_row["invariants_ok"])
            states[(cname, s)] = st
            valid_flags[(cname, s)] = bool(seed_row["invariants_ok"])
            s_rows.append(seed_row)

        valid_rows = [r for r in s_rows if r["invariants_ok"]]

        def _mean_valid_non_null(key: str) -> float | None:
            vals = [r[key] for r in valid_rows if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        pooled = {
            "n_valid_seeds": len(valid_rows),
            "pop": _mean_valid_non_null("pop"),
            "n_grz": _mean_valid_non_null("n_grz"),
            "n_prd": _mean_valid_non_null("n_prd"),
            "grz_toxin_mean": _mean_valid_non_null("grz_toxin_mean"),
            "grz_toxin_std": _mean_valid_non_null("grz_toxin_std"),
            "hue_toxin_corr": _mean_valid_non_null("hue_toxin_corr"),
            "neu_toxin_corr": _mean_valid_non_null("neu_toxin_corr"),
            "d_hue_tox_pal": _mean_valid_non_null("d_hue_tox_pal"),
            "d_neu_tox_pal": _mean_valid_non_null("d_neu_tox_pal"),
        }
        part1.append({"cond": cname, "pooled": pooled, "seeds": s_rows})

    duel_gate_params = base_tox._replace(
        evolve_sensor_gates=1,
        sensor_gate_deadzone=0.0,
        sense_cost_coeff=0.0,
        freeze_brain=1,
        mutation_std_gate=0.0,
    )
    duel_hue_params = base_tox._replace(
        evolve_sensor_gates=0,
        hue_sense_scale=1.0,
        freeze_brain=1,
    )

    duel_specs = [
        ("sighted_vs_sensor_blind", "sensor_blind", duel_gate_params, True, False),
        ("sighted_vs_hue_blind", "hue_blind", duel_hue_params, False, True),
    ]
    part2: list[dict[str, Any]] = []
    rr_p2_list: list[float] = []
    for dname, opp_cond, dparams, gate_zero, mask_hue in duel_specs:
        s_rows = []
        all_reps = []
        for s in seeds:
            r_rows = []
            for r in range(reps):
                if not (valid_flags[("sighted_full", s)] and valid_flags[(opp_cond, s)]):
                    res = {
                        "status": "invalid_invariants",
                        "reason": f"S_ok={valid_flags[('sighted_full', s)]}|O_ok={valid_flags[(opp_cond, s)]}",
                        "n_prdA": None,
                        "n_prdB": None,
                        "n_clA": None,
                        "n_clB": None,
                        "sh_prdA": None,
                        "win_a": None,
                        "abs_rr": None,
                        "step_rel_rr": None,
                        "invariants_ok": False,
                    }
                else:
                    res = _run_predator_duel(
                        states[("sighted_full", s)],
                        states[(opp_cond, s)],
                        n_prd_each,
                        n_grz_shared,
                        dparams,
                        shape,
                        duel_ticks,
                        seed=s * 100 + r,
                        opp_sensor_gate_zero=gate_zero,
                        opp_mask_hue_weights=mask_hue,
                    )
                if res["abs_rr"] is not None:
                    rr_p2_list.append(float(res["abs_rr"]))
                if res["invariants_ok"] is not None:
                    all_invariants_ok = all_invariants_ok and bool(res["invariants_ok"])
                rep_entry = {"r": r, **res}
                r_rows.append(rep_entry)
                all_reps.append(rep_entry)

            eval_r = [
                x for x in r_rows if x["invariants_ok"] is True and x["sh_prdA"] is not None and x["status"] in ("win_A", "win_B", "tie")
            ]
            n_win_r = sum(1 for x in eval_r if x["status"] == "win_A")
            s_rows.append(
                {
                    "seed": s,
                    "n_evaluable": len(eval_r),
                    "n_invalid_invariants": sum(1 for x in r_rows if x["invariants_ok"] is False),
                    "n_not_evaluable": sum(1 for x in r_rows if x["status"] == "not_evaluable"),
                    "n_double_extinction": sum(1 for x in r_rows if x["status"] == "double_extinction"),
                    "n_trophic_loss": sum(1 for x in r_rows if x["status"] == "trophic_loss"),
                    "mean_sh_sighted": float(np.mean([x["sh_prdA"] for x in eval_r])) if eval_r else None,
                    "wins_over_evaluable": f"{n_win_r}/{len(eval_r)}" if eval_r else None,
                    "win_rate_over_total": f"{n_win_r}/{len(r_rows)}",
                    "reps": r_rows,
                }
            )

        eval_all = [
            x for x in all_reps if x["invariants_ok"] is True and x["sh_prdA"] is not None and x["status"] in ("win_A", "win_B", "tie")
        ]
        n_win_a = sum(1 for x in eval_all if x["status"] == "win_A")
        part2.append(
            {
                "duel": dname,
                "n_total": len(all_reps),
                "n_evaluable": len(eval_all),
                "n_invalid_invariants": sum(1 for x in all_reps if x["invariants_ok"] is False),
                "n_not_evaluable": sum(1 for x in all_reps if x["status"] == "not_evaluable"),
                "n_double_extinction": sum(1 for x in all_reps if x["status"] == "double_extinction"),
                "n_trophic_loss": sum(1 for x in all_reps if x["status"] == "trophic_loss"),
                "pooled_sh_sighted": float(np.mean([x["sh_prdA"] for x in eval_all])) if eval_all else None,
                "wins_over_evaluable": f"{n_win_a}/{len(eval_all)}" if eval_all else None,
                "win_rate_over_total": f"{n_win_a}/{len(all_reps)}",
                "seeds": s_rows,
            }
        )

    max_rr_p2 = max(rr_p2_list) if rr_p2_list else None
    out = {
        "protocol": protocol,
        "git_sha": git_sha,
        "code_digest": code_digest,
        "regime": {"toxin_cost_coeff": t_cost, "toxin_damage_coeff": t_dmg},
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max([max_rr_p1, *rr_p2_list]),
        "part1_max_rr": max_rr_p1,
        "part2_max_rr": max_rr_p2,
        "part1": part1,
        "part2": part2,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
