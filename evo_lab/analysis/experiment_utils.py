"""Shared experiment fingerprinting, strict trophic sampling, fair mixing, and invariant checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evo_lab.analysis.diagnostics import load_checkpoint_as_state
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import StepStats, WorldState, max_internal_energy
from evo_lab.sim.world import compute_total_energy, init_world


def get_git_sha(repo_root: Path | None = None) -> str:
    """Return short HEAD SHA or 'unknown' when git metadata is unavailable."""
    cwd = repo_root or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def make_run_fingerprint(
    cond: str,
    params: SimParams,
    shape: WorldShape,
    seed: int,
    init_pop: int,
    ticks: int,
    protocol: str,
    git_sha: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compute canonical SHA-256 fingerprint binding condition, params, shape, seed, and protocol."""
    sha = git_sha if git_sha is not None else get_git_sha()
    meta: dict[str, Any] = {
        "cond": cond,
        "protocol": protocol,
        "git_sha": sha,
        "seed": int(seed),
        "init_pop": int(init_pop),
        "ticks": int(ticks),
        "shape": {k: int(v) if isinstance(v, int) else float(v) for k, v in shape._asdict().items()},
        "params": {k: int(v) if isinstance(v, int) else float(v) for k, v in params._asdict().items()},
    }
    blob = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fp = hashlib.sha256(blob).hexdigest()[:16]
    meta["fingerprint"] = fp
    return fp, meta


def save_checkpoint_with_meta(state: WorldState, out_dir: Path, meta: dict[str, Any]) -> None:
    """Save full WorldState (including RNG key) alongside canonical metadata JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng_arr = (
        jax.random.key_data(state.rng_key)
        if hasattr(jax.random, "key_data") and not jnp.issubdtype(state.rng_key.dtype, jnp.integer)
        else state.rng_key
    )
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
        "rng_key": np.asarray(rng_arr),
    }
    np.savez_compressed(out_dir / "checkpoint_final.npz", **payload)
    (out_dir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")


def load_verified_checkpoint(
    out_dir: Path,
    shape: WorldShape,
    params: SimParams,
    expected_fingerprint: str,
) -> WorldState:
    """Load checkpoint only after verifying canonical parameter/shape/protocol fingerprint."""
    meta_path = out_dir / "meta.json"
    ckpt_path = out_dir / "checkpoint_final.npz"
    if not meta_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint or meta.json in {out_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("fingerprint") != expected_fingerprint:
        raise ValueError(
            f"Checkpoint fingerprint mismatch in {out_dir}: "
            f"got {meta.get('fingerprint')!r}, expected {expected_fingerprint!r}"
        )
    if meta.get("params") != {k: int(v) if isinstance(v, int) else float(v) for k, v in params._asdict().items()}:
        raise ValueError(f"Checkpoint params mismatch in {out_dir}")
    if meta.get("shape") != {k: int(v) if isinstance(v, int) else float(v) for k, v in shape._asdict().items()}:
        raise ValueError(f"Checkpoint shape mismatch in {out_dir}")
    return load_checkpoint_as_state(ckpt_path, shape, params)


def sample_trophic_pool(
    state: WorldState,
    trophic_mode: str,
    n: int,
    rng: np.random.Generator,
    min_pool: int = 1,
) -> dict[str, Any]:
    """Sample strictly from requested trophic guild; never fall back to another guild."""
    alive = np.asarray(state.alive, dtype=bool)
    alpha = np.asarray(state.body_genes, dtype=np.float32)[:, 1]
    clades = np.asarray(state.clade_id, dtype=np.int32)
    if trophic_mode == "grazer":
        pool = np.flatnonzero(alive & (alpha < 0.25))
    elif trophic_mode == "predator":
        pool = np.flatnonzero(alive & (alpha > 0.65))
    elif trophic_mode == "all":
        pool = np.flatnonzero(alive)
    else:
        raise ValueError(f"Unknown trophic_mode: {trophic_mode!r}")

    if pool.size < max(1, min_pool):
        return {
            "ok": False,
            "reason": f"insufficient_{trophic_mode}_pool",
            "pool_size": int(pool.size),
            "unique_founders": 0,
            "unique_clades": 0,
            "clone_rate": 1.0,
            "replace_used": False,
            "indices": np.array([], dtype=np.int32),
        }

    replace_used = bool(pool.size < n)
    chosen = rng.choice(pool, size=n, replace=replace_used)
    uniq_founders = int(np.unique(chosen).size)
    uniq_clades = int(np.unique(clades[chosen]).size)
    return {
        "ok": True,
        "reason": "",
        "pool_size": int(pool.size),
        "unique_founders": uniq_founders,
        "unique_clades": uniq_clades,
        "clone_rate": float(1.0 - uniq_founders / max(1, n)),
        "replace_used": replace_used,
        "indices": chosen,
    }


def classify_duel_outcome(n_a: int, n_b: int, init_share_a: float) -> dict[str, Any]:
    """Classify duel terminal outcome without folding double-extinction into 0.0 defeat."""
    total = int(n_a) + int(n_b)
    if total == 0:
        return {
            "status": "double_extinction",
            "share_a": None,
            "win_a": None,
            "expanded_over_init": None,
        }
    share_a = float(n_a / total)
    if n_a > n_b:
        status = "win_A"
    elif n_b > n_a:
        status = "win_B"
    else:
        status = "tie"
    return {
        "status": status,
        "share_a": share_a,
        "win_a": 1 if n_a > n_b else 0,
        "expanded_over_init": bool(share_a > init_share_a + 1e-12),
    }


def build_shuffled_mixed_state(
    cohorts: list[dict[str, Any]],
    params: SimParams,
    shape: WorldShape,
    seed: int,
) -> WorldState:
    """Assemble multi-cohort arena WorldState with uniformly shuffled initial slot indices.

    Each cohort dict requires keys: 'clade_label' (int), 'state' (WorldState),
    'indices' (1D array), and optional 'gate_override' (float|None) and
    'weights_override' (np.ndarray|None).
    """
    n_max = shape.max_agents
    rng = np.random.default_rng(seed)

    body_list = []
    neu_list = []
    gate_list = []
    tox_list = []
    w_list = []
    clade_list = []
    for coh in cohorts:
        st_src: WorldState = coh["state"]
        idx = np.asarray(coh["indices"], dtype=np.int32)
        m = int(idx.size)
        body_list.append(np.asarray(st_src.body_genes, dtype=np.float32)[idx])
        neu_list.append(np.asarray(st_src.neutral_tag, dtype=np.float32)[idx])
        if coh.get("gate_override") is not None:
            g_arr = np.full((m, 4), float(coh["gate_override"]), dtype=np.float32)
        else:
            g_arr = np.asarray(st_src.sensor_gates, dtype=np.float32)[idx]
        gate_list.append(g_arr)
        tox_list.append(np.asarray(st_src.toxin_gene, dtype=np.float32)[idx])
        if coh.get("weights_override") is not None:
            w_arr = np.asarray(coh["weights_override"], dtype=np.float32)
        else:
            w_arr = np.asarray(st_src.brain_weights, dtype=np.float32)[idx]
        w_list.append(w_arr)
        clade_list.append(np.full((m,), int(coh["clade_label"]), dtype=np.int32))

    body_cat = np.concatenate(body_list, axis=0)
    total = int(body_cat.shape[0])
    if total > n_max:
        raise ValueError(f"Mixed population {total} exceeds max_agents={n_max}")

    perm = rng.permutation(total)
    body_all = np.zeros((n_max, 4), dtype=np.float32)
    body_all[:total] = body_cat[perm]

    neu_all = np.zeros((n_max,), dtype=np.float32)
    neu_all[:total] = np.concatenate(neu_list, axis=0)[perm]

    gates_all = np.ones((n_max, 4), dtype=np.float32)
    gates_all[:total] = np.concatenate(gate_list, axis=0)[perm]

    tox_all = np.zeros((n_max,), dtype=np.float32)
    tox_all[:total] = np.concatenate(tox_list, axis=0)[perm]

    w_dim = int(w_list[0].shape[1])
    w_all = np.zeros((n_max, w_dim), dtype=np.float32)
    w_all[:total] = np.concatenate(w_list, axis=0)[perm]

    clade_all = np.zeros((n_max,), dtype=np.int32)
    clade_all[:total] = np.concatenate(clade_list, axis=0)[perm]

    st = init_world(shape, params, seed=seed, init_pop=total)
    e_init = np.zeros((n_max,), dtype=np.float32)
    e_init[:total] = 0.65 * np.asarray(
        max_internal_energy(jnp.asarray(body_all[:total, 0]), params), dtype=np.float32
    )
    st = st._replace(
        clade_id=jnp.asarray(clade_all, dtype=jnp.int32),
        body_genes=jnp.asarray(body_all, dtype=jnp.float32),
        neutral_tag=jnp.asarray(neu_all, dtype=jnp.float32),
        sensor_gates=jnp.asarray(gates_all, dtype=jnp.float32),
        toxin_gene=jnp.asarray(tox_all, dtype=jnp.float32),
        brain_weights=jnp.asarray(w_all, dtype=jnp.float32),
        energy=jnp.asarray(e_init, dtype=np.float32),
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
    )
    return st._replace(initial_total_energy=compute_total_energy(st, params))


def check_physical_invariants(
    chunk_stats: StepStats,
    rel_residual: float,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Validate unrounded conservation residual and component non-negativity."""
    abs_rr = abs(float(rel_residual))
    min_cell_r = float(np.min(np.asarray(chunk_stats.min_cell_r)))
    min_corpse_heat = float(np.min(np.asarray(chunk_stats.min_corpse_heat)))
    min_graze_flow = float(np.min(np.asarray(chunk_stats.min_graze_flow)))
    max_step_res = float(np.max(np.asarray(chunk_stats.max_abs_step_residual)))
    repro_cont = int(np.sum(np.asarray(chunk_stats.repro_contention)))
    bite_hits = int(np.sum(np.asarray(chunk_stats.bite_hits)))
    poison_dmg = float(np.sum(np.asarray(chunk_stats.poison_dmg)))
    poison_deaths = int(np.sum(np.asarray(chunk_stats.poison_deaths)))

    finite_ok = bool(
        np.isfinite(abs_rr)
        and np.isfinite(min_cell_r)
        and np.isfinite(min_corpse_heat)
        and np.isfinite(min_graze_flow)
        and np.isfinite(max_step_res)
    )
    ok = bool(
        finite_ok
        and abs_rr < tol
        and min_cell_r >= -1e-9
        and min_corpse_heat >= -1e-9
        and min_graze_flow >= -1e-9
    )
    return {
        "ok": ok,
        "finite_ok": finite_ok,
        "abs_rel_residual": abs_rr,
        "max_abs_step_residual": max_step_res,
        "min_cell_r": min_cell_r,
        "min_corpse_heat": min_corpse_heat,
        "min_graze_flow": min_graze_flow,
        "repro_contention_steps": repro_cont,
        "bite_hits": bite_hits,
        "poison_dmg": poison_dmg,
        "poison_deaths": poison_deaths,
    }
