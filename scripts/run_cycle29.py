"""Cycle 29 experiment runner [ARC B FROZEN / P0-HARDENED PENDING DIRECTION-1 COMPLETION]."""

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
)
from evo_lab.analysis.experiment_utils import (
    check_physical_invariants,
    get_git_sha,
    load_verified_checkpoint,
    make_run_fingerprint,
    save_checkpoint_with_meta,
)
from evo_lab.analysis.metrics import (
    _circular_dist_01,
    _circular_mean_01,
    compute_metrics,
)
from evo_lab.sim.config import SimParams, WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk


def predator_aposematism_probe(
    state: WorldState,
    params: SimParams,
    shape: WorldShape,
    seed: int = 0,
    max_preds: int = 128,
) -> dict[str, Any]:
    """Probe predator bite/thrust/turn at d=4.0, rel_sz=-0.25 for toxic vs palatable hue.

    Strictly separates genuine empirical toxic-vs-palatable hue comparisons
    (`empirical_aposematism_valid=True`) from synthetic hue sensitivity probes when
    empirical toxic/palatable subgroups are absent (`empirical_aposematism_valid=False`).
    """
    import jax.numpy as jnp

    alive = np.asarray(state.alive, dtype=bool)
    body = np.asarray(state.body_genes, dtype=np.float32)
    tox = np.asarray(state.toxin_gene, dtype=np.float32)
    weights = np.asarray(state.brain_weights, dtype=np.float32)
    gates = np.asarray(state.sensor_gates, dtype=np.float32)

    grz_mask = alive & (body[:, 1] < 0.25)
    prd_idx = np.flatnonzero(alive & (body[:, 1] > 0.65))
    if prd_idx.size < 4 or int(np.sum(grz_mask)) == 0:
        return {
            "empirical_aposematism_valid": False,
            "synthetic_hue_sensitivity_valid": False,
            "n_prd": int(prd_idx.size),
            "n_grz": int(np.sum(grz_mask)),
        }

    rng = np.random.default_rng(seed)
    sel = prd_idx if prd_idx.size <= max_preds else rng.choice(prd_idx, max_preds, replace=False)
    m = int(sel.size)
    wt_j = jnp.asarray(weights[sel], dtype=jnp.float32)
    p_hues = body[sel, 3]
    p_gates = gates[sel]

    tox_grz = grz_mask & (tox > 0.5)
    pal_grz = grz_mask & (tox < 0.2)
    has_emp_tox_pal = bool(int(np.sum(tox_grz)) >= 4 and int(np.sum(pal_grz)) >= 4)
    if has_emp_tox_pal:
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
            "hue": float(th),
            "bite": float(np.mean(ac[:, 2])),
            "thrust": float(np.mean(ac[:, 0])),
            "tb": float(np.mean(tb)),
        }

    pal_m_tox_bite = raw_c["pal_hue"][:, 2] - raw_c["tox_hue"][:, 2]
    opp_m_tox_bite = raw_c["opp_tox_hue"][:, 2] - raw_c["tox_hue"][:, 2]
    pal_m_tox_tb = raw_tb["pal_hue"] - raw_tb["tox_hue"]
    return {
        "empirical_aposematism_valid": has_emp_tox_pal,
        "synthetic_hue_sensitivity_valid": not has_emp_tox_pal,
        "n_prd": m,
        "n_tox_grz": int(np.sum(tox_grz)),
        "n_pal_grz": int(np.sum(pal_grz)),
        "conds": out_conds,
        "pal_minus_tox_bite": float(np.mean(pal_m_tox_bite)) if has_emp_tox_pal else None,
        "pal_minus_tox_bite_p": float(_safe_ttest(pal_m_tox_bite)) if has_emp_tox_pal else None,
        "synthetic_opp_minus_mean_bite": float(np.mean(opp_m_tox_bite)),
        "synthetic_opp_minus_mean_bite_p": float(_safe_ttest(opp_m_tox_bite)),
        "pal_minus_tox_tb": float(np.mean(pal_m_tox_tb)) if has_emp_tox_pal else None,
        "pal_minus_tox_tb_p": float(_safe_ttest(pal_m_tox_tb)) if has_emp_tox_pal else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 29 chemical defense / toxin calibration pilot.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c29_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c29_summary.json"))
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke test configuration.")
    args = parser.parse_args()

    protocol = "cycle29_quick" if args.quick else "cycle29_full"
    git_sha = get_git_sha(ROOT)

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
            frac_pal = float(np.mean(tox_g < 0.2)) if n_grz > 0 else None
            frac_tox = float(np.mean(tox_g > 0.5)) if n_grz > 0 else None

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
                d_hue_tp = None
                d_neu_tp = None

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
                    "n_prd": n_prd,
                    "grz_toxin_mean": float(m["grz_toxin_mean"]) if n_grz > 0 else None,
                    "grz_toxin_std": float(m["grz_toxin_std"]) if n_grz > 0 else None,
                    "frac_palatable": frac_pal,
                    "frac_toxic": frac_tox,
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
            "frac_palatable": _mean_non_null("frac_palatable"),
            "frac_toxic": _mean_non_null("frac_toxic"),
            "hue_toxin_corr": _mean_non_null("hue_toxin_corr"),
            "neu_toxin_corr": _mean_non_null("neu_toxin_corr"),
            "d_hue_tox_pal": _mean_non_null("d_hue_tox_pal"),
            "d_neu_tox_pal": _mean_non_null("d_neu_tox_pal"),
        }
        results.append({"cond": cname, "pooled": pooled, "seeds": s_rows})

    out = {
        "protocol": protocol,
        "git_sha": git_sha,
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max_rr_all,
        "conditions": results,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
