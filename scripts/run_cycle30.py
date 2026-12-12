"""Cycle 30 experiment runner [ARC B FROZEN / P0-HARDENED PENDING DIRECTION-1 COMPLETION]."""

from __future__ import annotations

import argparse
import json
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
    get_git_sha,
    load_verified_checkpoint,
    make_run_fingerprint,
    sample_trophic_pool,
    save_checkpoint_with_meta,
)
from evo_lab.analysis.metrics import _circular_dist_01, _circular_mean_01, compute_metrics
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk
from scripts.run_cycle29 import predator_aposematism_probe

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
            "abs_rr": 0.0,
            "invariants_ok": True,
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

    st_end, chunk_stats = run_chunk(st, params, shape, ticks)
    m = compute_metrics(st_end, chunk_stats, params, shape.world_size)
    inv = check_physical_invariants(chunk_stats, m["rel_energy_residual"])

    alive_e = np.asarray(st_end.alive, dtype=bool)
    clades_e = np.asarray(st_end.clade_id, dtype=np.int32)
    alpha_e = np.asarray(st_end.body_genes, dtype=np.float32)[:, 1]
    n_pa = int(np.sum(alive_e & (clades_e == 1) & (alpha_e > 0.65)))
    n_pb = int(np.sum(alive_e & (clades_e == 2) & (alpha_e > 0.65)))
    n_ca = int(np.sum(alive_e & (clades_e == 1)))
    n_cb = int(np.sum(alive_e & (clades_e == 2)))
    outcome = classify_duel_outcome(n_pa, n_pb, init_share_a=0.5)
    return {
        "status": outcome["status"],
        "n_prdA": n_pa,
        "n_prdB": n_pb,
        "n_clA": n_ca,
        "n_clB": n_cb,
        "sh_prdA": outcome["share_a"],
        "win_a": outcome["win_a"],
        "pool_g": samp_grz["pool_size"],
        "pool_pa": samp_pa["pool_size"],
        "uniq_pa": samp_pa["unique_founders"],
        "pool_pb": samp_pb["pool_size"],
        "uniq_pb": samp_pb["unique_founders"],
        "abs_rr": inv["abs_rel_residual"],
        "min_cell_r": inv["min_cell_r"],
        "min_corpse_heat": inv["min_corpse_heat"],
        "min_graze_flow": inv["min_graze_flow"],
        "bite_hits": inv["bite_hits"],
        "poison_dmg": inv["poison_dmg"],
        "poison_deaths": inv["poison_deaths"],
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

    protocol = "cycle30_quick" if args.quick else "cycle30_full"
    git_sha = get_git_sha(ROOT)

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
    part1: list[dict[str, Any]] = []
    max_rr_p1 = 0.0
    all_invariants_ok = True

    for cname, cparams in conds:
        s_rows = []
        for s in seeds:
            fp, meta = make_run_fingerprint(cname, cparams, shape, s, init_pop, ticks, protocol, git_sha=git_sha)
            cdir = args.out_dir / f"{cname}_s{s}_{fp}"
            ckpt = cdir / "checkpoint_final.npz"
            seed_rr = 0.0
            min_r = float("inf")
            min_ch = float("inf")
            min_gf = float("inf")
            total_bites = 0
            total_pdmg = 0.0
            total_pdeaths = 0
            if ckpt.exists():
                st = load_verified_checkpoint(cdir, shape, cparams, fp)
                _, chunk_stats = run_chunk(st, cparams, shape, 1)
                m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
                inv = check_physical_invariants(chunk_stats, m["rel_energy_residual"])
                seed_rr = inv["abs_rel_residual"]
                min_r = inv["min_cell_r"]
                min_ch = inv["min_corpse_heat"]
                min_gf = inv["min_graze_flow"]
                total_bites = inv["bite_hits"]
                total_pdmg = inv["poison_dmg"]
                total_pdeaths = inv["poison_deaths"]
                all_invariants_ok = all_invariants_ok and inv["ok"]
            else:
                st = init_world(shape, cparams, seed=s, init_pop=init_pop)
                for _ in range(ticks // chunk):
                    st, chunk_stats = run_chunk(st, cparams, shape, chunk)
                    m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
                    inv = check_physical_invariants(chunk_stats, m["rel_energy_residual"])
                    seed_rr = max(seed_rr, inv["abs_rel_residual"])
                    min_r = min(min_r, inv["min_cell_r"])
                    min_ch = min(min_ch, inv["min_corpse_heat"])
                    min_gf = min(min_gf, inv["min_graze_flow"])
                    total_bites += inv["bite_hits"]
                    total_pdmg += inv["poison_dmg"]
                    total_pdeaths += inv["poison_deaths"]
                    all_invariants_ok = all_invariants_ok and inv["ok"]
                save_checkpoint_with_meta(st, cdir, meta)

            max_rr_p1 = max(max_rr_p1, seed_rr)
            states[(cname, s)] = st

            alive = np.asarray(st.alive, dtype=bool)
            body = np.asarray(st.body_genes, dtype=np.float32)
            neutral = np.asarray(st.neutral_tag, dtype=np.float32)
            tox = np.asarray(st.toxin_gene, dtype=np.float32)
            grz = alive & (body[:, 1] < 0.25)
            prd = alive & (body[:, 1] > 0.65)
            n_grz = int(np.sum(grz))
            tox_sub = grz & (tox > 0.5)
            pal_sub = grz & (tox < 0.2)
            if int(np.sum(tox_sub)) >= 4 and int(np.sum(pal_sub)) >= 4:
                d_hue_tp = float(
                    _circular_dist_01(_circular_mean_01(body[tox_sub, 3]), _circular_mean_01(body[pal_sub, 3]))
                )
                d_neu_tp = float(
                    _circular_dist_01(_circular_mean_01(neutral[tox_sub]), _circular_mean_01(neutral[pal_sub]))
                )
            else:
                d_hue_tp, d_neu_tp = None, None

            probe = predator_aposematism_probe(st, cparams, shape, seed=s, max_preds=max_preds)
            s_rows.append(
                {
                    "seed": s,
                    "fingerprint": fp,
                    "max_rr": seed_rr,
                    "min_cell_r": min_r,
                    "min_corpse_heat": min_ch,
                    "min_graze_flow": min_gf,
                    "bite_hits_total": total_bites,
                    "poison_dmg_total": total_pdmg,
                    "poison_deaths_total": total_pdeaths,
                    "pop": int(m["pop"]),
                    "n_grz": n_grz,
                    "n_prd": int(np.sum(prd)),
                    "grz_toxin_mean": float(m["grz_toxin_mean"]) if n_grz > 0 else None,
                    "grz_toxin_std": float(m["grz_toxin_std"]) if n_grz > 0 else None,
                    "hue_toxin_corr": float(m["hue_toxin_corr"]) if n_grz >= 4 else None,
                    "neu_toxin_corr": float(m["neu_toxin_corr"]) if n_grz >= 4 else None,
                    "d_hue_tox_pal": d_hue_tp,
                    "d_neu_tox_pal": d_neu_tp,
                    "pred_probe": probe,
                }
            )

        def _mean_non_null(key: str) -> float | None:
            vals = [r[key] for r in s_rows if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        pooled = {
            "pop": float(np.mean([r["pop"] for r in s_rows])),
            "n_grz": float(np.mean([r["n_grz"] for r in s_rows])),
            "n_prd": float(np.mean([r["n_prd"] for r in s_rows])),
            "grz_toxin_mean": _mean_non_null("grz_toxin_mean"),
            "grz_toxin_std": _mean_non_null("grz_toxin_std"),
            "hue_toxin_corr": _mean_non_null("hue_toxin_corr"),
            "neu_toxin_corr": _mean_non_null("neu_toxin_corr"),
            "d_hue_tox_pal": _mean_non_null("d_hue_tox_pal"),
            "d_neu_tox_pal": _mean_non_null("d_neu_tox_pal"),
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
    max_rr_p2 = 0.0
    for dname, opp_cond, dparams, gate_zero, mask_hue in duel_specs:
        s_rows = []
        all_reps = []
        for s in seeds:
            r_rows = []
            for r in range(reps):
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
                max_rr_p2 = max(max_rr_p2, res["abs_rr"])
                all_invariants_ok = all_invariants_ok and res["invariants_ok"]
                rep_entry = {"r": r, **res}
                r_rows.append(rep_entry)
                all_reps.append(rep_entry)

            eval_r = [x for x in r_rows if x["sh_prdA"] is not None]
            s_rows.append(
                {
                    "seed": s,
                    "n_evaluable": len(eval_r),
                    "n_not_evaluable": sum(1 for x in r_rows if x["status"] == "not_evaluable"),
                    "n_double_extinction": sum(1 for x in r_rows if x["status"] == "double_extinction"),
                    "mean_sh_sighted": float(np.mean([x["sh_prdA"] for x in eval_r])) if eval_r else None,
                    "wins": f"{sum(1 for x in r_rows if x['status'] == 'win_A')}/{len(r_rows)}",
                    "reps": r_rows,
                }
            )

        eval_all = [x for x in all_reps if x["sh_prdA"] is not None]
        n_win_a = sum(1 for x in all_reps if x["status"] == "win_A")
        part2.append(
            {
                "duel": dname,
                "n_total": len(all_reps),
                "n_evaluable": len(eval_all),
                "n_not_evaluable": sum(1 for x in all_reps if x["status"] == "not_evaluable"),
                "n_double_extinction": sum(1 for x in all_reps if x["status"] == "double_extinction"),
                "pooled_sh_sighted": float(np.mean([x["sh_prdA"] for x in eval_all])) if eval_all else None,
                "wins": f"{n_win_a}/{len(all_reps)}",
                "seeds": s_rows,
            }
        )

    out = {
        "protocol": protocol,
        "git_sha": git_sha,
        "regime": {"toxin_cost_coeff": t_cost, "toxin_damage_coeff": t_dmg},
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max(max_rr_p1, max_rr_p2),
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
