"""Cycle 29 experiment runner: chemical defense / toxin calibration & aposematism pilot."""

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

from evo_lab.analysis.diagnostics import (
    _make_base_obs,
    _probe_batch_actions,
    _safe_ttest,
    load_checkpoint_as_state,
)
from evo_lab.analysis.metrics import (
    _circular_dist_01,
    _circular_mean_01,
    compute_metrics,
)
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk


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


def predator_aposematism_probe(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    seed: int = 0,
    max_preds: int = 128,
) -> dict[str, Any]:
    """Probe predator bite/thrust/turn at d=4.0, rel_sz=-0.25 for toxic vs palatable hue."""
    import jax.numpy as jnp

    alive = np.asarray(state.alive, dtype=bool)
    body = np.asarray(state.body_genes, dtype=np.float32)
    tox = np.asarray(state.toxin_gene, dtype=np.float32)
    weights = np.asarray(state.brain_weights, dtype=np.float32)
    gates = np.asarray(state.sensor_gates, dtype=np.float32)

    grz_mask = alive & (body[:, 1] < 0.25)
    prd_idx = np.flatnonzero(alive & (body[:, 1] > 0.65))
    if prd_idx.size < 4 or int(np.sum(grz_mask)) == 0:
        return {"valid": False, "n_prd": int(prd_idx.size), "n_grz": int(np.sum(grz_mask))}

    rng = np.random.default_rng(seed)
    sel = prd_idx if prd_idx.size <= max_preds else rng.choice(prd_idx, max_preds, replace=False)
    m = int(sel.size)
    wt_j = jnp.asarray(weights[sel], dtype=jnp.float32)
    p_hues = body[sel, 3]
    p_gates = gates[sel]

    tox_grz = grz_mask & (tox > 0.5)
    pal_grz = grz_mask & (tox < 0.2)
    used_emp = bool(int(np.sum(tox_grz)) >= 4 and int(np.sum(pal_grz)) >= 4)
    if used_emp:
        tox_hue = _circular_mean_01(body[tox_grz, 3])
        pal_hue = _circular_mean_01(body[pal_grz, 3])
    else:
        tox_hue = _circular_mean_01(body[grz_mask, 3])
        pal_hue = float((tox_hue + 0.5) % 1.0)
    opp_tox_hue = float((tox_hue + 0.5) % 1.0)

    inv_d4 = float(1.0 / (1.0 + 4.0 / 8.0))
    hue_scale = float(params.hue_sense_scale)
    same_scale = float(getattr(params, "hue_same_scale", 1.0)) * hue_scale
    abs_scale = float(getattr(params, "hue_abs_scale", 1.0)) * hue_scale

    base = _make_base_obs(m)
    a_void = _probe_batch_actions(wt_j, params, shape, base, base, gates=p_gates)
    raw_c: dict[str, np.ndarray] = {}
    raw_tb: dict[str, np.ndarray] = {}
    out_conds: dict[str, dict[str, float]] = {}

    for label, th in [("pal_hue", pal_hue), ("tox_hue", tox_hue), ("opp_tox_hue", opp_tox_hue)]:
        same_c = np.cos(2.0 * np.pi * (th - p_hues)) * same_scale
        abs_c = np.full(m, np.cos(2.0 * np.pi * th) * abs_scale, dtype=np.float32)
        oc = base.copy()
        oc[:, 9:13] = np.stack([np.full(m, inv_d4), np.full(m, -0.25), same_c, abs_c], axis=-1)
        ol = base.copy()
        ol[:, 13:17] = np.stack([np.full(m, inv_d4), np.full(m, -0.25), same_c, abs_c], axis=-1)
        or_ = base.copy()
        or_[:, 17:21] = np.stack([np.full(m, inv_d4), np.full(m, -0.25), same_c, abs_c], axis=-1)

        ac = _probe_batch_actions(wt_j, params, shape, oc, base, gates=p_gates)
        al = _probe_batch_actions(wt_j, params, shape, ol, base, gates=p_gates)
        ar = _probe_batch_actions(wt_j, params, shape, or_, base, gates=p_gates)
        tb = 0.5 * ((al[:, 1] - a_void[:, 1]) - (ar[:, 1] - a_void[:, 1]))
        raw_c[label] = ac
        raw_tb[label] = tb
        out_conds[label] = {
            "hue": round(float(th), 4),
            "bite": round(float(np.mean(ac[:, 2])), 4),
            "thrust": round(float(np.mean(ac[:, 0])), 4),
            "tb": round(float(np.mean(tb)), 4),
        }

    pal_m_tox_bite = raw_c["pal_hue"][:, 2] - raw_c["tox_hue"][:, 2]
    opp_m_tox_bite = raw_c["opp_tox_hue"][:, 2] - raw_c["tox_hue"][:, 2]
    pal_m_tox_tb = raw_tb["pal_hue"] - raw_tb["tox_hue"]
    return {
        "valid": True,
        "used_emp_tox_pal": used_emp,
        "n_prd": m,
        "conds": out_conds,
        "pal_minus_tox_bite": round(float(np.mean(pal_m_tox_bite)), 4),
        "pal_minus_tox_bite_p": float(_safe_ttest(pal_m_tox_bite)),
        "opp_minus_tox_bite": round(float(np.mean(opp_m_tox_bite)), 4),
        "opp_minus_tox_bite_p": float(_safe_ttest(opp_m_tox_bite)),
        "pal_minus_tox_tb": round(float(np.mean(pal_m_tox_tb)), 4),
        "pal_minus_tox_tb_p": float(_safe_ttest(pal_m_tox_tb)),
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
    parser = argparse.ArgumentParser(description="Run Cycle 29 chemical defense / toxin calibration pilot.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c29_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c29_summary.json"))
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke test configuration.")
    args = parser.parse_args()

    if args.quick:
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks, chunk = 40, 20
        seeds = [2001]
        max_preds = 16
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 50000, 1000
        seeds = [2001, 2002, 2003]
        max_preds = 128

    base_tox = make_preset("exp1a")._replace(
        evolve_toxin=1,
        init_toxin=0.1,
        mutation_std_toxin=0.06,
    )
    conds = [
        ("tox_mild", base_tox._replace(toxin_cost_coeff=0.008, toxin_damage_coeff=1.2)),
        ("tox_strong", base_tox._replace(toxin_cost_coeff=0.015, toxin_damage_coeff=2.5)),
        (
            "tox_strong_hueblind",
            base_tox._replace(toxin_cost_coeff=0.015, toxin_damage_coeff=2.5, hue_sense_scale=0.0),
        ),
        (
            "tox_strong_blind",
            base_tox._replace(toxin_cost_coeff=0.015, toxin_damage_coeff=2.5, sensor_blind=1),
        ),
    ]

    results: list[dict[str, Any]] = []
    max_rr_all = 0.0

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
            max_rr_all = max(max_rr_all, seed_rr)

            alive = np.asarray(st.alive, dtype=bool)
            body = np.asarray(st.body_genes, dtype=np.float32)
            neutral = np.asarray(st.neutral_tag, dtype=np.float32)
            tox = np.asarray(st.toxin_gene, dtype=np.float32)
            grz = alive & (body[:, 1] < 0.25)
            prd = alive & (body[:, 1] > 0.65)
            n_grz = int(np.sum(grz))
            n_prd = int(np.sum(prd))

            tox_g = tox[grz]
            frac_pal = float(np.mean(tox_g < 0.2)) if n_grz > 0 else -1.0
            frac_tox = float(np.mean(tox_g > 0.5)) if n_grz > 0 else -1.0

            tox_sub = grz & (tox > 0.5)
            pal_sub = grz & (tox < 0.2)
            if int(np.sum(tox_sub)) >= 4 and int(np.sum(pal_sub)) >= 4:
                d_hue_tp = _circular_dist_01(_circular_mean_01(body[tox_sub, 3]), _circular_mean_01(body[pal_sub, 3]))
                d_neu_tp = _circular_dist_01(_circular_mean_01(neutral[tox_sub]), _circular_mean_01(neutral[pal_sub]))
            else:
                d_hue_tp = -1.0
                d_neu_tp = -1.0

            probe = predator_aposematism_probe(st, cparams, shape, seed=s, max_preds=max_preds)
            s_rows.append(
                {
                    "seed": s,
                    "max_rr": seed_rr,
                    "pop": int(m["pop"]),
                    "n_grz": n_grz,
                    "n_prd": n_prd,
                    "grz_toxin_mean": float(m["grz_toxin_mean"]),
                    "grz_toxin_std": float(m["grz_toxin_std"]),
                    "frac_palatable": frac_pal,
                    "frac_toxic": frac_tox,
                    "hue_toxin_corr": float(m["hue_toxin_corr"]),
                    "neu_toxin_corr": float(m["neu_toxin_corr"]),
                    "d_hue_tox_pal": d_hue_tp,
                    "d_neu_tox_pal": d_neu_tp,
                    "pred_probe": probe,
                }
            )
        pooled = {
            k: float(np.mean([r[k] for r in s_rows]))
            for k in [
                "pop",
                "n_grz",
                "n_prd",
                "grz_toxin_mean",
                "grz_toxin_std",
                "frac_palatable",
                "frac_toxic",
                "hue_toxin_corr",
                "neu_toxin_corr",
            ]
        }
        results.append({"cond": cname, "pooled": pooled, "seeds": s_rows})

    out = _round_dict(
        {
            "devices": [str(d) for d in jax.devices()],
            "max_abs_rel_res": max_rr_all,
            "conditions": results,
        }
    )
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
