"""Cycle 28 experiment runner: N=5 dead-zone silencing confirmation & 10% ESS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.diagnostics import (
    evaluate_visual_counterfactuals,
    load_checkpoint_as_state,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState, max_internal_energy
from evo_lab.sim.world import compute_total_energy, init_world, run_chunk


def _save_ckpt(state: WorldState, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "alive": np.asarray(state.alive),
        "agent_id": np.asarray(state.agent_id),
        "parent_id": np.asarray(state.parent_id),
        "birth_tick": np.asarray(state.birth_tick),
        "clade_id": np.asarray(state.clade_id),
        "pos": np.asarray(state.pos),
        "vel": np.asarray(state.vel),
        "heading": np.asarray(state.heading),
        "energy": np.asarray(state.energy),
        "body_genes": np.asarray(state.body_genes),
        "neutral_tag": np.asarray(state.neutral_tag),
        "sensor_gates": np.asarray(state.sensor_gates),
        "toxin_gene": np.asarray(state.toxin_gene),
        "brain_weights": np.asarray(state.brain_weights),
        "hidden": np.asarray(state.hidden),
        "last_actions": np.asarray(state.last_actions),
        "last_bite_target_id": np.asarray(state.last_bite_target_id),
        "grid": np.asarray(state.grid),
        "carrying_cap": np.asarray(state.carrying_cap),
        "tick": np.asarray(state.tick),
        "next_agent_id": np.asarray(state.next_agent_id),
        "cum_solar_in": np.asarray(state.cum_solar_in),
        "cum_solar_comp": np.asarray(state.cum_solar_comp),
        "cum_heat_out": np.asarray(state.cum_heat_out),
        "cum_heat_comp": np.asarray(state.cum_heat_comp),
        "initial_total_energy": np.asarray(state.initial_total_energy),
    }
    np.savez_compressed(out_dir / "checkpoint_final.npz", **payload)


def _sample_idx(state: WorldState, n: int, rng: np.random.Generator) -> np.ndarray:
    alive = np.asarray(state.alive, dtype=bool)
    alpha = np.asarray(state.body_genes, dtype=np.float32)[:, 1]
    pool = np.flatnonzero(alive & (alpha < 0.25))
    if pool.size < 2:
        pool = np.flatnonzero(alive)
    if pool.size == 0:
        raise ValueError("Cannot sample agents from extinct state")
    return rng.choice(pool, size=n, replace=(pool.size < n))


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
    idx_a = _sample_idx(state_a, n_a, rng)
    idx_b = _sample_idx(state_b, n_b, rng)
    total = n_a + n_b
    n_max = shape.max_agents
    if total > n_max:
        raise ValueError(f"Duel pop {total} exceeds max_agents={n_max}")

    st = init_world(shape, params, seed=seed, init_pop=total)
    body = np.zeros((n_max, 4), dtype=np.float32)
    body[:n_a] = np.asarray(state_a.body_genes, dtype=np.float32)[idx_a]
    body[n_a:total] = np.asarray(state_b.body_genes, dtype=np.float32)[idx_b]

    neutral = np.zeros((n_max,), dtype=np.float32)
    neutral[:n_a] = np.asarray(state_a.neutral_tag, dtype=np.float32)[idx_a]
    neutral[n_a:total] = np.asarray(state_b.neutral_tag, dtype=np.float32)[idx_b]

    gates = np.ones((n_max, 4), dtype=np.float32)
    if gate_override_a is not None:
        gates[:n_a] = np.float32(gate_override_a)
    else:
        gates[:n_a] = np.asarray(state_a.sensor_gates, dtype=np.float32)[idx_a]
    if gate_override_b is not None:
        gates[n_a:total] = np.float32(gate_override_b)
    else:
        gates[n_a:total] = np.asarray(state_b.sensor_gates, dtype=np.float32)[idx_b]

    tox = np.zeros((n_max,), dtype=np.float32)
    tox[:n_a] = np.asarray(state_a.toxin_gene, dtype=np.float32)[idx_a]
    tox[n_a:total] = np.asarray(state_b.toxin_gene, dtype=np.float32)[idx_b]

    weights = np.zeros((n_max, state_a.brain_weights.shape[1]), dtype=np.float32)
    weights[:n_a] = np.asarray(state_a.brain_weights, dtype=np.float32)[idx_a]
    weights[n_a:total] = np.asarray(state_b.brain_weights, dtype=np.float32)[idx_b]

    clades = np.zeros((n_max,), dtype=np.int32)
    clades[:n_a] = 1
    clades[n_a:total] = 2

    e_init = np.zeros((n_max,), dtype=np.float32)
    sizes = body[:total, 0]
    e_init[:total] = 0.65 * np.asarray(max_internal_energy(jnp.asarray(sizes), params), dtype=np.float32)

    st = st._replace(
        clade_id=jnp.asarray(clades, dtype=jnp.int32),
        body_genes=jnp.asarray(body, dtype=jnp.float32),
        neutral_tag=jnp.asarray(neutral, dtype=jnp.float32),
        sensor_gates=jnp.asarray(gates, dtype=jnp.float32),
        toxin_gene=jnp.asarray(tox, dtype=jnp.float32),
        brain_weights=jnp.asarray(weights, dtype=jnp.float32),
        energy=jnp.asarray(e_init, dtype=jnp.float32),
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
    )
    st = st._replace(initial_total_energy=compute_total_energy(st, params))

    st_end, chunk_stats = run_chunk(st, params, shape, ticks)
    m = compute_metrics(st_end, chunk_stats, params, shape.world_size)
    alive_end = np.asarray(st_end.alive, dtype=bool)
    clades_end = np.asarray(st_end.clade_id, dtype=np.int32)
    cnt_a = int(np.sum(alive_end & (clades_end == 1)))
    cnt_b = int(np.sum(alive_end & (clades_end == 2)))
    sh_a = float(cnt_a / max(1, cnt_a + cnt_b))
    return {
        "nA": cnt_a,
        "nB": cnt_b,
        "shA": round(sh_a, 4),
        "abs_rr": abs(float(m["rel_energy_residual"])),
    }


def _round_dict(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_dict(v) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 28 dead-zone confirmation & 10% ESS.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c28_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c28_summary.json"))
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke test configuration.")
    args = parser.parse_args()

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
    part1: list[dict[str, Any]] = []
    max_rr_p1 = 0.0

    for cname, cparams, _ in conds:
        seed_rows = []
        for s in seeds:
            cdir = args.out_dir / f"{cname}_s{s}"
            ckpt = cdir / "checkpoint_final.npz"
            seed_rr = 0.0
            if ckpt.exists():
                st = load_checkpoint_as_state(ckpt, shape, cparams)
                st_tail, st_stats = run_chunk(st, cparams, shape, 1)
                m = compute_metrics(st_tail, st_stats, cparams, shape.world_size)
                seed_rr = max(seed_rr, abs(float(m["rel_energy_residual"])))
                # Re-read exact checkpoint state so diagnostics match tick 50k
                st = load_checkpoint_as_state(ckpt, shape, cparams)
                m = compute_metrics(st, st_stats, cparams, shape.world_size)
            else:
                st = init_world(shape, cparams, seed=s, init_pop=init_pop)
                for _ in range(ticks // chunk):
                    st, chunk_stats = run_chunk(st, cparams, shape, chunk)
                    m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
                    seed_rr = max(seed_rr, abs(float(m["rel_energy_residual"])))
                _save_ckpt(st, cdir)
            max_rr_p1 = max(max_rr_p1, seed_rr)
            states[(cname, s)] = st
            seed_rows.append(
                {
                    "seed": s,
                    "max_rr": seed_rr,
                    "pop": int(m["pop"]),
                    "g_ortho": float(m["gate_ortho_mean"]),
                    "g_grad": float(m["gate_grad_mean"]),
                    "g_chem": float(m["gate_chem_mean"]),
                    "g_vis": float(m["gate_vis_mean"]),
                    "f_ortho_sil": float(m["frac_ortho_silent"]),
                    "f_chem_sil": float(m["frac_chem_silent"]),
                    "f_vis_sil": float(m["frac_vis_silent"]),
                    "mean_age": float(m["mean_age"]),
                }
            )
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
    max_rr_p2 = 0.0
    for ca, cb, sc_mode, sc_val in duel_specs:
        dp = duel_base._replace(sense_cost_coeff=sc_val)
        _, ov_a = cond_map[ca]
        _, ov_b = cond_map[cb]
        s_rows = []
        all_sh: list[float] = []
        all_w = 0
        for s in seeds:
            r_rows = []
            for r in range(reps):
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
                max_rr_p2 = max(max_rr_p2, res["abs_rr"])
                w = 1 if res["nA"] > res["nB"] else 0
                r_rows.append({"r": r, "nA": res["nA"], "nB": res["nB"], "shA": res["shA"], "w": w})
                all_sh.append(res["shA"])
                all_w += w
            s_rows.append(
                {
                    "seed": s,
                    "mean_shA": float(np.mean([x["shA"] for x in r_rows])),
                    "wins": f"{sum(x['w'] for x in r_rows)}/{reps}",
                    "reps": r_rows,
                }
            )
        part2.append(
            {
                "pair": f"{ca}_vs_{cb}",
                "sc_mode": sc_mode,
                "sc": sc_val,
                "pooled_shA": float(np.mean(all_sh)),
                "wins": f"{all_w}/{len(all_sh)}",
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
    max_rr_p3 = 0.0
    for inv, res_name, sc_mode, sc_val in ess_specs:
        dp = duel_base._replace(sense_cost_coeff=sc_val)
        _, ov_inv = cond_map[inv]
        _, ov_res = cond_map[res_name]
        s_rows = []
        all_sh = []
        all_inv_ok = 0
        all_w = 0
        for s in seeds:
            r_rows = []
            for r in range(reps):
                res = _run_pair_duel(
                    states[(inv, s)],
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
                max_rr_p3 = max(max_rr_p3, res["abs_rr"])
                inv_ok = 1 if res["shA"] > 0.10 else 0
                w = 1 if res["nA"] > res["nB"] else 0
                r_rows.append({"r": r, "nInv": res["nA"], "nRes": res["nB"], "shInv": res["shA"]})
                all_sh.append(res["shA"])
                all_inv_ok += inv_ok
                all_w += w
            s_rows.append(
                {
                    "seed": s,
                    "mean_sh_inv": float(np.mean([x["shInv"] for x in r_rows])),
                    "inv_ok": f"{sum(1 for x in r_rows if x['shInv'] > 0.10)}/{reps}",
                }
            )
        part3.append(
            {
                "invader": inv,
                "resident": res_name,
                "sc_mode": sc_mode,
                "sc": sc_val,
                "pooled_sh_inv": float(np.mean(all_sh)),
                "invasion_rate": f"{all_inv_ok}/{len(all_sh)}",
                "win_rate": f"{all_w}/{len(all_sh)}",
                "seeds": s_rows,
            }
        )

    part4: dict[str, Any] = {"by_cond": {}}
    for cname in ["dz35_cost0010", "fixed_full"]:
        cparams, _ = cond_map[cname]
        rows = []
        for s in seeds:
            ev = evaluate_visual_counterfactuals(states[(cname, s)], cparams, shape, seed=s, max_per_group=max_probe)
            g = ev["groups"].get("evolved_grazers", {})
            rows.append(
                {
                    "seed": s,
                    "void_thrust": g.get("void_baseline", {}).get("thrust", 0.0),
                    "delta_thrust_rd": g.get("orthokinesis", {}).get("delta_thrust_rich_minus_desert", 0.0),
                    "delta_turn_abs_rd": g.get("orthokinesis", {}).get("delta_turn_abs_rich_minus_desert", 0.0),
                    "size_turn_bias": g.get("size_probe", {}).get("smaller_-0.25", {}).get("turn_bias_mean", 0.0),
                    "hue_opp_bite": g.get("hue_probe", {}).get("rel_sz_-0.25", {}).get("opposite_minus_own_bite", 0.0),
                    "hue_opp_tb": g.get("hue_probe", {}).get("rel_sz_-0.25", {}).get("opposite_minus_own_turn_bias", 0.0),
                }
            )
        pooled = {
            k: float(np.mean([r[k] for r in rows]))
            for k in ["void_thrust", "delta_thrust_rd", "delta_turn_abs_rd", "size_turn_bias", "hue_opp_bite", "hue_opp_tb"]
        }
        part4["by_cond"][cname] = {"seeds": rows, "pooled": pooled}

    if len(seeds) >= 2:
        paired_p = {}
        r_a = part4["by_cond"]["dz35_cost0010"]["seeds"]
        r_b = part4["by_cond"]["fixed_full"]["seeds"]
        for k in ["void_thrust", "delta_thrust_rd", "delta_turn_abs_rd", "size_turn_bias", "hue_opp_bite", "hue_opp_tb"]:
            va = np.array([x[k] for x in r_a], dtype=np.float64)
            vb = np.array([x[k] for x in r_b], dtype=np.float64)
            pval = float(stats.ttest_rel(va, vb).pvalue) if float(np.std(va - vb)) > 1e-12 else 1.0
            paired_p[k] = pval
        part4["paired_ttest_p"] = paired_p

    out = _round_dict(
        {
            "devices": [str(d) for d in jax.devices()],
            "max_abs_rel_res": max(max_rr_p1, max_rr_p2, max_rr_p3),
            "part1_max_rr": max_rr_p1,
            "part2_max_rr": max_rr_p2,
            "part3_max_rr": max_rr_p3,
            "part1": part1,
            "part2": part2,
            "part3": part3,
            "part4": part4,
        }
    )
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
