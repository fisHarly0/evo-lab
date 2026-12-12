"""Shared toxin / aposematism probe and training helpers inside evo_lab (covered by code_digest)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from evo_lab.analysis.diagnostics import _make_base_obs, _probe_batch_actions, _safe_ttest
from evo_lab.analysis.experiment_utils import (
    check_physical_invariants,
    compute_state_rel_energy_residual,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    save_checkpoint_bundle,
)
from evo_lab.analysis.metrics import _circular_dist_01, _circular_mean_01, compute_metrics
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk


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


def run_or_load_tox_seed(
    cname: str,
    cparams: SimParams,
    shape: WorldShape,
    seed: int,
    init_pop: int,
    ticks: int,
    chunk: int,
    protocol: str,
    git_sha: str,
    code_digest: str,
    out_dir: Path,
    max_preds: int,
) -> tuple[WorldState, dict[str, Any]]:
    """Run or load verified toxin-evolution bundle with complete invariant tracking."""
    fp, meta = make_run_fingerprint(
        cname, cparams, shape, seed, init_pop, ticks, protocol, git_sha=git_sha, code_digest=code_digest
    )
    cdir = out_dir / f"{cname}_s{seed}_{fp}"
    if (cdir / "COMPLETE").is_file():
        return load_verified_checkpoint_bundle(cdir, shape, cparams, fp, expected_ticks=ticks)

    st = init_world(shape, cparams, seed=seed, init_pop=init_pop)
    init_e = float(st.initial_total_energy)
    seed_rr = 0.0
    seed_step_rel_rr = 0.0
    min_r = float("inf")
    min_ch = float("inf")
    min_gf = float("inf")
    total_bites = 0
    total_pdmg = 0.0
    total_pdeaths = 0
    total_pdeaths_ov = 0
    total_phits = 0
    seed_inv_ok = True
    failed_chunk_start: int | None = None
    failed_chunk_end: int | None = None
    failed_chunk_end_tick: int | None = None
    failed_step_offset: int | None = None
    failed_tick: int | None = None
    failed_first_field: str | None = None
    failed_reasons: list[str] = []
    m: dict[str, Any] = {}
    done = 0
    while done < ticks:
        step_n = min(chunk, ticks - done)
        st, chunk_stats = run_chunk(st, cparams, shape, step_n)
        rel_res = compute_state_rel_energy_residual(st, cparams)
        inv = check_physical_invariants(
            chunk_stats, rel_res, init_total_energy=init_e, chunk_start_tick=done
        )
        if inv["finite_ok"]:
            m = compute_metrics(st, chunk_stats, cparams, shape.world_size)
        if inv["abs_rel_residual"] is not None:
            seed_rr = max(seed_rr, float(inv["abs_rel_residual"]))
        if inv["max_abs_step_rel_residual"] is not None:
            seed_step_rel_rr = max(seed_step_rel_rr, float(inv["max_abs_step_rel_residual"]))
        if inv["min_cell_r"] is not None:
            min_r = min(min_r, float(inv["min_cell_r"]))
        if inv["min_corpse_heat"] is not None:
            min_ch = min(min_ch, float(inv["min_corpse_heat"]))
        if inv["min_graze_flow"] is not None:
            min_gf = min(min_gf, float(inv["min_graze_flow"]))
        if inv["bite_hits"] is not None:
            total_bites += int(inv["bite_hits"])
        if inv["poison_dmg"] is not None:
            total_pdmg += float(inv["poison_dmg"])
        if inv["poison_deaths"] is not None:
            total_pdeaths += int(inv["poison_deaths"])
        if inv["poison_deaths_overlap"] is not None:
            total_pdeaths_ov += int(inv["poison_deaths_overlap"])
        if inv["poison_threshold_hits"] is not None:
            total_phits += int(inv["poison_threshold_hits"])
        done += step_n
        if not inv["ok"]:
            seed_inv_ok = False
            failed_chunk_start = done - step_n
            failed_chunk_end = done
            failed_chunk_end_tick = int(st.tick)
            failed_step_offset = inv.get("first_bad_step_offset")
            failed_tick = inv.get("first_bad_tick")
            failed_first_field = inv.get("first_bad_field")
            failed_reasons = list(inv.get("reasons", []))
            break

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

    probe = (
        predator_aposematism_probe(st, cparams, shape, seed=seed, max_preds=max_preds)
        if seed_inv_ok
        else {"status": "invalid_invariants", "empirical_aposematism_valid": False}
    )
    seed_row = {
        "seed": seed,
        "fingerprint": fp,
        "invariants_ok": seed_inv_ok,
        "status": "valid" if seed_inv_ok else "invalid_invariants",
        "completed_ticks": done,
        "failed_chunk_start": failed_chunk_start,
        "failed_chunk_end": failed_chunk_end,
        "failed_chunk_end_tick": failed_chunk_end_tick,
        "failed_step_offset": failed_step_offset,
        "failed_tick": failed_tick,
        "failed_first_field": failed_first_field,
        "failed_reasons": failed_reasons,
        "max_rr": seed_rr,
        "max_step_rel_rr": seed_step_rel_rr,
        "min_cell_r": min_r if min_r != float("inf") else None,
        "min_corpse_heat": min_ch if min_ch != float("inf") else None,
        "min_graze_flow": min_gf if min_gf != float("inf") else None,
        "bite_hits_total": total_bites,
        "poison_dmg_total": total_pdmg,
        "poison_deaths_total": total_pdeaths,
        "poison_deaths_overlap_total": total_pdeaths_ov,
        "poison_threshold_hits_total": total_phits,
        "pop": int(m["pop"]) if m else int(np.sum(alive)),
        "n_grz": n_grz,
        "n_prd": n_prd,
        "grz_toxin_mean": float(m["grz_toxin_mean"]) if (m and n_grz > 0) else None,
        "grz_toxin_std": float(m["grz_toxin_std"]) if (m and n_grz > 0) else None,
        "frac_palatable": frac_pal,
        "frac_toxic": frac_tox,
        "hue_toxin_corr": float(m["hue_toxin_corr"]) if (m and n_grz >= 4) else None,
        "neu_toxin_corr": float(m["neu_toxin_corr"]) if (m and n_grz >= 4) else None,
        "d_hue_tox_pal": d_hue_tp,
        "d_neu_tox_pal": d_neu_tp,
        "pred_probe": probe,
    }
    save_checkpoint_bundle(st, cdir, meta, seed_row, seed_inv_ok)
    return st, seed_row
