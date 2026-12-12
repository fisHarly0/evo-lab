"""Cycle 28A Part 1 training executor with chunk-bound fingerprint & cache isolation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from evo_lab.analysis.experiment_utils import (
    audit_treatment_mechanics,
    check_physical_invariants,
    compute_state_rel_energy_residual,
    load_verified_checkpoint_bundle,
    make_run_fingerprint,
    save_checkpoint_bundle,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import init_world, run_chunk


def make_c28a_train_protocol(mode: str, chunk: int) -> str:
    """Bind mode and chunk size into canonical Part 1 training protocol identifier."""
    return f"cycle28a_train_{mode}_ch{int(chunk)}"


def run_or_load_c28a_training_seed(
    cname: str,
    cparams: SimParams,
    shape: WorldShape,
    seed: int,
    init_pop: int,
    ticks: int,
    chunk: int,
    mode: str,
    git_sha: str,
    train_code_digest: str,
    out_dir: Path,
) -> tuple[WorldState, dict[str, Any]]:
    """Run or load verified Cycle 28A Part 1 training seed bundle."""
    train_protocol = make_c28a_train_protocol(mode, chunk)
    fp, meta = make_run_fingerprint(
        cname,
        cparams,
        shape,
        seed,
        init_pop,
        ticks,
        train_protocol,
        git_sha=git_sha,
        code_digest=train_code_digest,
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
    cont_steps = 0
    seed_inv_ok = True
    failed_chunk_start: int | None = None
    failed_chunk_end: int | None = None
    failed_chunk_end_tick: int | None = None
    failed_step_offset: int | None = None
    failed_tick: int | None = None
    failed_first_field: str | None = None
    failed_reasons: list[str] = []
    trajectory: list[dict[str, Any]] = []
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
        if inv["repro_contention_steps"] is not None:
            cont_steps += int(inv["repro_contention_steps"])

        if inv["ok"] and m and int(m.get("pop", 0)) > 0:
            chunk_mech = audit_treatment_mechanics(
                shape, cparams, state=st, diag_seed=seed * 100000 + done + step_n
            )
            chunk_rms = chunk_mech["rms_xW"]
            chunk_sat = chunk_mech["hidden_sat_frac"]
            chunk_depth = chunk_mech["silent_vis_raw_depth_mean"]
        else:
            chunk_rms = None
            chunk_sat = None
            chunk_depth = None

        trajectory.append(
            {
                "tick": int(st.tick),
                "pop": int(m["pop"]) if m else int(np.sum(np.asarray(st.alive, dtype=bool))),
                "n_grazer": int(m["n_grazer"]) if m else 0,
                "n_predator": int(m["n_predator"]) if m else 0,
                "rms_xW": chunk_rms,
                "hidden_sat_frac": chunk_sat,
                "eff_gate_vis_mean": float(m["gate_vis_mean"]) if m else None,
                "raw_gate_vis_mean": float(m["raw_gate_vis_mean"]) if m else None,
                "frac_vis_silent": float(m["frac_vis_silent"]) if m else None,
                "silent_vis_raw_depth_mean": chunk_depth,
                "chunk_abs_rr": inv["abs_rel_residual"],
            }
        )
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
            print(
                f"[ABORT] {cname} seed={seed} chunk=[{failed_chunk_start},{failed_chunk_end}] "
                f"bad_tick={failed_tick} field={failed_first_field} reasons={failed_reasons}",
                file=sys.stderr,
            )
            break

    seed_row = {
        "seed": seed,
        "fingerprint": fp,
        "train_protocol": train_protocol,
        "train_code_digest": train_code_digest,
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
        "repro_contention_steps": cont_steps,
        "pop": int(m["pop"]) if m else 0,
        "n_grazer": int(m["n_grazer"]) if m else 0,
        "n_predator": int(m["n_predator"]) if m else 0,
        "g_ortho": float(m["gate_ortho_mean"]) if m else None,
        "g_grad": float(m["gate_grad_mean"]) if m else None,
        "g_chem": float(m["gate_chem_mean"]) if m else None,
        "g_vis": float(m["gate_vis_mean"]) if m else None,
        "raw_g_vis": float(m["raw_gate_vis_mean"]) if m else None,
        "visible_g_vis": float(m["visible_gate_vis_mean"]) if m else None,
        "f_vis_sil": float(m["frac_vis_silent"]) if m else None,
        "mean_age": float(m["mean_age"]) if m else None,
        "trajectory": trajectory,
    }
    save_checkpoint_bundle(st, cdir, meta, seed_row, seed_inv_ok)
    return st, seed_row
