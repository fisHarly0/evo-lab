"""Cycle 30 experiment runner: N=5 toxic ecology confirmation & sighted-vs-blind predator duels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.diagnostics import load_checkpoint_as_state
from evo_lab.analysis.metrics import _circular_dist_01, _circular_mean_01, compute_metrics
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState, max_internal_energy
from evo_lab.sim.world import compute_total_energy, init_world, run_chunk
from scripts.run_cycle29 import _save_ckpt, predator_aposematism_probe

HUE_WEIGHT_ROWS = [11, 12, 15, 16, 19, 20]


def _sample_mask_idx(state: WorldState, mask: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    pool = np.flatnonzero(mask)
    if pool.size == 0:
        pool = np.flatnonzero(np.asarray(state.alive, dtype=bool))
    if pool.size == 0:
        raise ValueError("Cannot sample from extinct state")
    return rng.choice(pool, size=n, replace=(pool.size < n))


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

    alive_s = np.asarray(st_sighted.alive, dtype=bool)
    alpha_s = np.asarray(st_sighted.body_genes, dtype=np.float32)[:, 1]
    alive_o = np.asarray(st_opp_prd.alive, dtype=bool)
    alpha_o = np.asarray(st_opp_prd.body_genes, dtype=np.float32)[:, 1]

    idx_grz = _sample_mask_idx(st_sighted, alive_s & (alpha_s < 0.25), n_grz_shared, rng)
    idx_pa = _sample_mask_idx(st_sighted, alive_s & (alpha_s > 0.65), n_prd_each, rng)
    idx_pb = _sample_mask_idx(st_opp_prd, alive_o & (alpha_o > 0.65), n_prd_each, rng)

    total = n_grz_shared + 2 * n_prd_each
    n_max = shape.max_agents
    if total > n_max:
        raise ValueError(f"Mixed duel pop {total} exceeds max_agents={n_max}")

    sl_g = slice(0, n_grz_shared)
    sl_a = slice(n_grz_shared, n_grz_shared + n_prd_each)
    sl_b = slice(n_grz_shared + n_prd_each, total)

    st = init_world(shape, params, seed=seed, init_pop=total)
    body = np.zeros((n_max, 4), dtype=np.float32)
    body[sl_g] = np.asarray(st_sighted.body_genes, dtype=np.float32)[idx_grz]
    body[sl_a] = np.asarray(st_sighted.body_genes, dtype=np.float32)[idx_pa]
    body[sl_b] = np.asarray(st_opp_prd.body_genes, dtype=np.float32)[idx_pb]

    neutral = np.zeros((n_max,), dtype=np.float32)
    neutral[sl_g] = np.asarray(st_sighted.neutral_tag, dtype=np.float32)[idx_grz]
    neutral[sl_a] = np.asarray(st_sighted.neutral_tag, dtype=np.float32)[idx_pa]
    neutral[sl_b] = np.asarray(st_opp_prd.neutral_tag, dtype=np.float32)[idx_pb]

    tox = np.zeros((n_max,), dtype=np.float32)
    tox[sl_g] = np.asarray(st_sighted.toxin_gene, dtype=np.float32)[idx_grz]
    tox[sl_a] = np.asarray(st_sighted.toxin_gene, dtype=np.float32)[idx_pa]
    tox[sl_b] = np.asarray(st_opp_prd.toxin_gene, dtype=np.float32)[idx_pb]

    gates = np.ones((n_max, 4), dtype=np.float32)
    if opp_sensor_gate_zero:
        gates[sl_b] = 0.0

    weights = np.zeros((n_max, st_sighted.brain_weights.shape[1]), dtype=np.float32)
    weights[sl_g] = np.asarray(st_sighted.brain_weights, dtype=np.float32)[idx_grz]
    weights[sl_a] = np.asarray(st_sighted.brain_weights, dtype=np.float32)[idx_pa]
    w_b = np.asarray(st_opp_prd.brain_weights, dtype=np.float32)[idx_pb]
    if opp_mask_hue_weights:
        w_b = _zero_hue_input_weights(w_b, obs_dim=shape.obs_dim, hidden_dim=shape.hidden_dim)
    weights[sl_b] = w_b

    clades = np.zeros((n_max,), dtype=np.int32)
    clades[sl_g] = 10  # shared empirical grazers
    clades[sl_a] = 1   # sighted predators
    clades[sl_b] = 2   # blind/hue-blind predators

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
    alive_e = np.asarray(st_end.alive, dtype=bool)
    clades_e = np.asarray(st_end.clade_id, dtype=np.int32)
    alpha_e = np.asarray(st_end.body_genes, dtype=np.float32)[:, 1]
    n_pa = int(np.sum(alive_e & (clades_e == 1) & (alpha_e > 0.65)))
    n_pb = int(np.sum(alive_e & (clades_e == 2) & (alpha_e > 0.65)))
    n_ca = int(np.sum(alive_e & (clades_e == 1)))
    n_cb = int(np.sum(alive_e & (clades_e == 2)))
    sh_p = float(n_pa / max(1, n_pa + n_pb))
    return {
        "n_prdA": n_pa,
        "n_prdB": n_pb,
        "n_clA": n_ca,
        "n_clB": n_cb,
        "sh_prdA": round(sh_p, 4),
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

    for cname, cparams in conds:
        s_rows = []
        for s in seeds:
            cdir = args.out_dir / f"{cname}_s{s}"
            ckpt = cdir / "checkpoint_final.npz"
            seed_rr = 0.0
            if ckpt.exists():
                st = load_checkpoint_as_state(ckpt, shape, cparams)
                st_t, chunk_stats = run_chunk(st, cparams, shape, 1)
                m = compute_metrics(st_t, chunk_stats, cparams, shape.world_size)
                seed_rr = max(seed_rr, abs(float(m["rel_energy_residual"])))
                st = load_checkpoint_as_state(ckpt, shape, cparams)
                m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
            else:
                st = init_world(shape, cparams, seed=s, init_pop=init_pop)
                for _ in range(ticks // chunk):
                    st, chunk_stats = run_chunk(st, cparams, shape, chunk)
                    m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
                    seed_rr = max(seed_rr, abs(float(m["rel_energy_residual"])))
                _save_ckpt(st, cdir)
            max_rr_p1 = max(max_rr_p1, seed_rr)
            states[(cname, s)] = st

            alive = np.asarray(st.alive, dtype=bool)
            body = np.asarray(st.body_genes, dtype=np.float32)
            neutral = np.asarray(st.neutral_tag, dtype=np.float32)
            tox = np.asarray(st.toxin_gene, dtype=np.float32)
            grz = alive & (body[:, 1] < 0.25)
            prd = alive & (body[:, 1] > 0.65)
            tox_sub = grz & (tox > 0.5)
            pal_sub = grz & (tox < 0.2)
            if int(np.sum(tox_sub)) >= 4 and int(np.sum(pal_sub)) >= 4:
                d_hue_tp = _circular_dist_01(_circular_mean_01(body[tox_sub, 3]), _circular_mean_01(body[pal_sub, 3]))
                d_neu_tp = _circular_dist_01(_circular_mean_01(neutral[tox_sub]), _circular_mean_01(neutral[pal_sub]))
            else:
                d_hue_tp, d_neu_tp = -1.0, -1.0

            probe = predator_aposematism_probe(st, cparams, shape, seed=s, max_preds=max_preds)
            s_rows.append(
                {
                    "seed": s,
                    "max_rr": seed_rr,
                    "pop": int(m["pop"]),
                    "n_grz": int(np.sum(grz)),
                    "n_prd": int(np.sum(prd)),
                    "grz_toxin_mean": float(m["grz_toxin_mean"]),
                    "grz_toxin_std": float(m["grz_toxin_std"]),
                    "hue_toxin_corr": float(m["hue_toxin_corr"]),
                    "neu_toxin_corr": float(m["neu_toxin_corr"]),
                    "d_hue_tox_pal": d_hue_tp,
                    "d_neu_tox_pal": d_neu_tp,
                    "pred_probe": probe,
                }
            )
        pooled = {
            k: float(np.mean([r[k] for r in s_rows]))
            for k in ["pop", "n_grz", "n_prd", "grz_toxin_mean", "grz_toxin_std", "hue_toxin_corr", "neu_toxin_corr"]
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
        all_sh = []
        all_w = 0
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
                w = 1 if res["n_prdA"] > res["n_prdB"] else 0
                r_rows.append({"r": r, **res, "w": w})
                all_sh.append(res["sh_prdA"])
                all_w += w
            s_rows.append(
                {
                    "seed": s,
                    "mean_sh_sighted": float(np.mean([x["sh_prdA"] for x in r_rows])),
                    "wins": f"{sum(x['w'] for x in r_rows)}/{reps}",
                    "reps": r_rows,
                }
            )
        part2.append(
            {
                "duel": dname,
                "pooled_sh_sighted": float(np.mean(all_sh)),
                "wins": f"{all_w}/{len(all_sh)}",
                "seeds": s_rows,
            }
        )

    out = _round_dict(
        {
            "regime": {"toxin_cost_coeff": t_cost, "toxin_damage_coeff": t_dmg},
            "devices": [str(d) for d in jax.devices()],
            "max_abs_rel_res": max(max_rr_p1, max_rr_p2),
            "part1_max_rr": max_rr_p1,
            "part2_max_rr": max_rr_p2,
            "part1": part1,
            "part2": part2,
        }
    )
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
