"""Shared experiment fingerprinting, tamper-proof bundle cache, strict validation, and 28A mechanics."""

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
from evo_lab.sim.brain import forward_brain
from evo_lab.sim.config import SimParams, WorldShape
from evo_lab.sim.state import (
    StepStats,
    WorldState,
    effective_obs_channel_multipliers,
    effective_sensor_gates,
    max_internal_energy,
)
from evo_lab.sim.world import compute_state_observations, compute_total_energy, init_world


def get_git_sha(repo_root: Path | None = None) -> str:
    """Return short HEAD SHA or 'no_git' when git metadata is unavailable."""
    cwd = repo_root or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "no_git"
    except Exception:
        return "no_git"


def get_code_digest(
    repo_root: Path | None = None,
    extra_paths: list[Path] | None = None,
) -> str:
    """Compute content SHA-256[:16] across evo_lab source files and optional scripts."""
    root = repo_root or Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    pkg_dir = root / "evo_lab"
    files = sorted(p for p in pkg_dir.rglob("*.py") if p.is_file())
    if extra_paths:
        for ep in sorted(Path(x).resolve() for x in extra_paths):
            if ep.is_file() and ep not in files:
                files.append(ep)
    for p in files:
        try:
            rel = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = p.name
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_shape(shape: WorldShape) -> dict[str, int | float]:
    return {k: int(v) if isinstance(v, int) else float(v) for k, v in shape._asdict().items()}


def _canonical_params(params: SimParams) -> dict[str, int | float]:
    return {k: int(v) if isinstance(v, int) else float(v) for k, v in params._asdict().items()}


def _compute_core_fingerprint(core: dict[str, Any]) -> str:
    blob = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def make_run_fingerprint(
    cond: str,
    params: SimParams,
    shape: WorldShape,
    seed: int,
    init_pop: int,
    ticks: int,
    protocol: str,
    git_sha: str | None = None,
    code_digest: str | None = None,
    extra_paths: list[Path] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compute canonical SHA-256 fingerprint binding condition, code_digest, params, shape, seed, and protocol."""
    sha = git_sha if git_sha is not None else get_git_sha()
    digest = code_digest if code_digest is not None else get_code_digest(extra_paths=extra_paths)
    core: dict[str, Any] = {
        "cond": cond,
        "protocol": protocol,
        "code_digest": digest,
        "seed": int(seed),
        "init_pop": int(init_pop),
        "ticks": int(ticks),
        "shape": _canonical_shape(shape),
        "params": _canonical_params(params),
    }
    fp = _compute_core_fingerprint(core)
    meta = {**core, "git_sha": sha, "fingerprint": fp}
    return fp, meta


def _write_ckpt_npz(state: WorldState, ckpt_path: Path) -> str:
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
    np.savez_compressed(ckpt_path, **payload)
    return _sha256_file(ckpt_path)


def save_checkpoint_with_meta(state: WorldState, out_dir: Path, meta: dict[str, Any]) -> None:
    """Save WorldState alongside canonical metadata JSON including tick and mandatory payload digest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint_final.npz"
    ckpt_sha = _write_ckpt_npz(state, ckpt_path)
    meta_out = {**meta, "actual_tick": int(state.tick), "ckpt_sha256": ckpt_sha}
    (out_dir / "meta.json").write_text(json.dumps(meta_out, sort_keys=True, indent=2), encoding="utf-8")


def save_checkpoint_bundle(
    state: WorldState,
    out_dir: Path,
    meta: dict[str, Any],
    run_summary: dict[str, Any],
    invariants_ok: bool,
) -> None:
    """Atomically persist final state, exact run summary, hashes, and COMPLETE marker iff valid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    complete_marker = out_dir / "COMPLETE"
    if complete_marker.exists():
        complete_marker.unlink()

    ckpt_path = out_dir / "checkpoint_final.npz"
    summary_path = out_dir / "run_summary.json"
    ckpt_sha = _write_ckpt_npz(state, ckpt_path)
    summary_path.write_text(json.dumps(run_summary, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    summary_sha = _sha256_file(summary_path)

    meta_out = {
        **meta,
        "actual_tick": int(state.tick),
        "invariants_ok": bool(invariants_ok),
        "ckpt_sha256": ckpt_sha,
        "summary_sha256": summary_sha,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_out, sort_keys=True, indent=2), encoding="utf-8")
    if invariants_ok:
        complete_marker.write_text("ok\n", encoding="utf-8")


def _verify_meta_and_ckpt(
    out_dir: Path,
    shape: WorldShape,
    params: SimParams,
    expected_fingerprint: str,
    expected_ticks: int | None = None,
) -> tuple[WorldState, dict[str, Any]]:
    meta_path = out_dir / "meta.json"
    ckpt_path = out_dir / "checkpoint_final.npz"
    if not meta_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint or meta.json in {out_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    core_keys = ("cond", "protocol", "code_digest", "seed", "init_pop", "ticks", "shape", "params")
    if any(k not in meta for k in core_keys):
        raise ValueError(f"Missing canonical metadata fields in {out_dir}")
    recomputed_fp = _compute_core_fingerprint({k: meta[k] for k in core_keys})
    if recomputed_fp != expected_fingerprint or meta.get("fingerprint") != expected_fingerprint:
        raise ValueError(
            f"Checkpoint fingerprint mismatch in {out_dir}: "
            f"got {meta.get('fingerprint')!r} (recomputed {recomputed_fp!r}), expected {expected_fingerprint!r}"
        )
    if meta.get("params") != _canonical_params(params):
        raise ValueError(f"Checkpoint params mismatch in {out_dir}")
    if meta.get("shape") != _canonical_shape(shape):
        raise ValueError(f"Checkpoint shape mismatch in {out_dir}")
    ckpt_sha = meta.get("ckpt_sha256")
    if not ckpt_sha or _sha256_file(ckpt_path) != ckpt_sha:
        raise ValueError(f"Missing or mismatched ckpt_sha256 in {out_dir}")

    st = load_checkpoint_as_state(ckpt_path, shape, params)
    target_ticks = int(expected_ticks) if expected_ticks is not None else int(meta["ticks"])
    if int(st.tick) != target_ticks:
        raise ValueError(
            f"Checkpoint actual tick mismatch in {out_dir}: state.tick={int(st.tick)} != expected {target_ticks}"
        )
    return st, meta


def load_verified_checkpoint(
    out_dir: Path,
    shape: WorldShape,
    params: SimParams,
    expected_fingerprint: str,
    expected_ticks: int | None = None,
) -> WorldState:
    """Load checkpoint after verifying fingerprint, params, shape, mandatory SHA-256, and actual tick."""
    st, _ = _verify_meta_and_ckpt(out_dir, shape, params, expected_fingerprint, expected_ticks=expected_ticks)
    return st


def load_verified_checkpoint_bundle(
    out_dir: Path,
    shape: WorldShape,
    params: SimParams,
    expected_fingerprint: str,
    expected_ticks: int,
) -> tuple[WorldState, dict[str, Any]]:
    """Load complete verified bundle (state + exact historical summary) without extra stepping."""
    complete_marker = out_dir / "COMPLETE"
    summary_path = out_dir / "run_summary.json"
    if not complete_marker.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Incomplete checkpoint bundle in {out_dir}")
    st, meta = _verify_meta_and_ckpt(out_dir, shape, params, expected_fingerprint, expected_ticks=expected_ticks)
    if meta.get("invariants_ok") is not True:
        raise ValueError(f"Bundle marked invariants_ok=False in {out_dir}")
    summary_sha = meta.get("summary_sha256")
    if not summary_sha or _sha256_file(summary_path) != summary_sha:
        raise ValueError(f"Missing or mismatched summary_sha256 in {out_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return st, summary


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


def summarize_duels_strict(all_reps: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate duel results while strictly excluding failed/invalid_invariants and missing pools."""
    valid_statuses = ("win_A", "win_B", "tie")
    eval_reps = [
        r for r in all_reps if r.get("invariants_ok") is True and r.get("shA") is not None and r.get("status") in valid_statuses
    ]
    n_invalid = sum(1 for r in all_reps if r.get("invariants_ok") is False or r.get("status") == "invalid_invariants")
    n_not_eval = sum(1 for r in all_reps if r.get("status") == "not_evaluable")
    n_dbl_ext = sum(1 for r in all_reps if r.get("invariants_ok") is True and r.get("status") == "double_extinction")
    n_trophic_loss = sum(1 for r in all_reps if r.get("invariants_ok") is True and r.get("status") == "trophic_loss")
    n_win_a = sum(1 for r in eval_reps if r.get("status") == "win_A")
    n_win_b = sum(1 for r in eval_reps if r.get("status") == "win_B")
    n_tie = sum(1 for r in eval_reps if r.get("status") == "tie")
    n_exp = sum(1 for r in eval_reps if r.get("expanded_over_init"))
    return {
        "n_total": len(all_reps),
        "n_evaluable": len(eval_reps),
        "n_invalid_invariants": n_invalid,
        "n_not_evaluable": n_not_eval,
        "n_double_extinction": n_dbl_ext,
        "n_trophic_loss": n_trophic_loss,
        "n_win_a": n_win_a,
        "n_win_b": n_win_b,
        "n_tie": n_tie,
        "n_expanded": n_exp,
        "pooled_shA": float(np.mean([r["shA"] for r in eval_reps])) if eval_reps else None,
        "wins_over_evaluable": f"{n_win_a}/{len(eval_reps)}" if eval_reps else None,
        "win_rate_over_total": f"{n_win_a}/{len(all_reps)}",
        "exp_rate_over_total": f"{n_exp}/{len(all_reps)}",
    }


def bake_effective_sensory_weights(
    weights: np.ndarray,
    gates: np.ndarray,
    params: SimParams,
    obs_dim: int = 24,
    hidden_dim: int = 16,
) -> np.ndarray:
    """Fold per-agent effective observation multipliers directly into w_in for fair shared arenas."""
    out = np.asarray(weights, dtype=np.float32).copy()
    mult = np.asarray(
        effective_obs_channel_multipliers(jnp.asarray(gates, dtype=jnp.float32), params),
        dtype=np.float32,
    )
    n_in = obs_dim * hidden_dim
    w_in = out[:, :n_in].reshape((-1, obs_dim, hidden_dim))
    w_in = w_in * mult[:, :, None]
    out[:, :n_in] = w_in.reshape((-1, n_in))
    return out


def build_shuffled_mixed_state(
    cohorts: list[dict[str, Any]],
    params: SimParams,
    shape: WorldShape,
    seed: int,
) -> WorldState:
    """Assemble multi-cohort arena WorldState with uniformly shuffled initial slot indices."""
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
        body_genes=jnp.asarray(body_all, dtype=np.float32),
        neutral_tag=jnp.asarray(neu_all, dtype=np.float32),
        sensor_gates=jnp.asarray(gates_all, dtype=np.float32),
        toxin_gene=jnp.asarray(tox_all, dtype=np.float32),
        brain_weights=jnp.asarray(w_all, dtype=np.float32),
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
    init_total_energy: float | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Validate finiteness over ALL StepStats fields, conservation bounds, and non-negativity."""
    all_fields_finite = all(
        bool(np.all(np.isfinite(np.asarray(getattr(chunk_stats, f))))) for f in chunk_stats._fields
    )
    rel_fin = bool(np.isfinite(float(rel_residual)))
    init_fin = True if init_total_energy is None else bool(np.isfinite(float(init_total_energy)))
    finite_ok = bool(all_fields_finite and rel_fin and init_fin)

    abs_rr = abs(float(rel_residual)) if rel_fin else float("inf")
    min_cell_r = float(np.min(np.asarray(chunk_stats.min_cell_r)))
    min_corpse_heat = float(np.min(np.asarray(chunk_stats.min_corpse_heat)))
    min_graze_flow = float(np.min(np.asarray(chunk_stats.min_graze_flow)))
    min_poison_dmg = float(np.min(np.asarray(chunk_stats.poison_dmg)))
    max_step_res = float(np.max(np.asarray(chunk_stats.max_abs_step_residual)))
    step_rel = (
        float(max_step_res / max(float(init_total_energy), 1e-6))
        if (init_total_energy is not None and init_fin)
        else max_step_res
    )
    repro_cont = int(np.sum(np.asarray(chunk_stats.repro_contention)))
    bite_hits = int(np.sum(np.asarray(chunk_stats.bite_hits)))
    poison_dmg = float(np.sum(np.asarray(chunk_stats.poison_dmg)))
    poison_deaths = int(np.sum(np.asarray(chunk_stats.poison_deaths)))
    poison_deaths_overlap = int(np.sum(np.asarray(chunk_stats.poison_deaths_overlap)))
    poison_threshold_hits = int(np.sum(np.asarray(chunk_stats.poison_threshold_hits)))
    predator_assim_flow = float(np.sum(np.asarray(chunk_stats.predator_assim_flow)))
    predator_on_grazer_assim = float(np.sum(np.asarray(chunk_stats.predator_on_grazer_assim)))

    ok = bool(
        finite_ok
        and abs_rr < tol
        and step_rel < tol
        and min_cell_r >= -1e-9
        and min_corpse_heat >= -1e-9
        and min_graze_flow >= -1e-9
        and min_poison_dmg >= -1e-9
    )
    return {
        "ok": ok,
        "finite_ok": finite_ok,
        "abs_rel_residual": abs_rr,
        "max_abs_step_residual": max_step_res,
        "max_abs_step_rel_residual": step_rel,
        "min_cell_r": min_cell_r,
        "min_corpse_heat": min_corpse_heat,
        "min_graze_flow": min_graze_flow,
        "min_poison_dmg": min_poison_dmg,
        "repro_contention_steps": repro_cont,
        "bite_hits": bite_hits,
        "poison_dmg": poison_dmg,
        "poison_deaths": poison_deaths,
        "poison_deaths_overlap": poison_deaths_overlap,
        "poison_threshold_hits": poison_threshold_hits,
        "predator_assim_flow": predator_assim_flow,
        "predator_on_grazer_assim": predator_on_grazer_assim,
    }


def _first_layer_group_rms(obs_alive: np.ndarray, weights_alive: np.ndarray, obs_dim: int, hidden_dim: int) -> dict[str, float]:
    n_in = obs_dim * hidden_dim
    w_in = weights_alive[:, :n_in].reshape((-1, obs_dim, hidden_dim))
    groups = {
        "ortho": [0],
        "grad": [1, 2],
        "res_all": [0, 1, 2],
        "chem": list(range(3, 9)),
        "vis": list(range(9, 21)),
        "ext_all": list(range(0, 21)),
        "prop": [21, 22, 23],
    }
    out: dict[str, float] = {}
    for name, cols in groups.items():
        contrib = np.einsum("nc,nch->nh", obs_alive[:, cols], w_in[:, cols, :])
        out[name] = float(np.sqrt(np.mean(contrib * contrib)))
    return out


def calibrate_obs_group_scales(
    shape: WorldShape,
    base_params: SimParams,
    calib_seeds: tuple[int, ...] = (82001, 82002, 82003, 82004, 82005),
    init_pop: int = 128,
    target_group_rms: float = 0.15,
) -> dict[str, Any]:
    """Calibrate obs_scale_{ortho,grad,vis} on independent seeds to equalize RMS(x_g W_g)."""
    unscaled = base_params._replace(
        obs_scale_ortho=1.0,
        obs_scale_grad=1.0,
        obs_scale_chem=1.0,
        obs_scale_vis=1.0,
        obs_channel_mask=0,
        sensor_blind=0,
        evolve_sensor_gates=0,
    )
    res_list: list[float] = []
    vis_list: list[float] = []
    ortho_list: list[float] = []
    grad_list: list[float] = []
    prop_list: list[float] = []
    for s in calib_seeds:
        st = init_world(shape, unscaled, seed=int(s), init_pop=init_pop)
        alive = np.asarray(st.alive, dtype=bool)
        obs = np.asarray(compute_state_observations(st, unscaled, shape), dtype=np.float32)[alive]
        wt = np.asarray(st.brain_weights, dtype=np.float32)[alive]
        rms = _first_layer_group_rms(obs, wt, shape.obs_dim, shape.hidden_dim)
        res_list.append(rms["res_all"])
        vis_list.append(rms["vis"])
        ortho_list.append(rms["ortho"])
        grad_list.append(rms["grad"])
        prop_list.append(rms["prop"])

    mean_res = float(np.mean(res_list))
    mean_vis = float(np.mean(vis_list))
    s_res = float(target_group_rms / max(1e-6, mean_res))
    s_vis = float(target_group_rms / max(1e-6, mean_vis))
    return {
        "calib_seeds": list(calib_seeds),
        "target_group_rms": float(target_group_rms),
        "raw_rms_res_all_mean": mean_res,
        "raw_rms_ortho_mean": float(np.mean(ortho_list)),
        "raw_rms_grad_mean": float(np.mean(grad_list)),
        "raw_rms_vis_mean": mean_vis,
        "raw_rms_prop_mean": float(np.mean(prop_list)),
        "obs_scale_ortho": s_res,
        "obs_scale_grad": s_res,
        "obs_scale_chem": 1.0,
        "obs_scale_vis": s_vis,
    }


def audit_treatment_mechanics(
    shape: WorldShape,
    cond_params: SimParams,
    state: WorldState | None = None,
    diag_seed: int = 82006,
    init_pop: int = 128,
) -> dict[str, Any]:
    """Measure effective gains, RMS(x_g W_g), split mutation counts, and parent-child action delta."""
    st = state if state is not None else init_world(shape, cond_params, seed=diag_seed, init_pop=init_pop)
    alive = np.asarray(st.alive, dtype=bool)
    n_alive = int(np.sum(alive))
    obs_all = np.asarray(compute_state_observations(st, cond_params, shape), dtype=np.float32)
    obs_alive = obs_all[alive]
    wt_all = np.asarray(st.brain_weights, dtype=np.float32)
    wt_alive = wt_all[alive]
    gates_alive = np.asarray(
        effective_sensor_gates(st.sensor_gates, cond_params), dtype=np.float32
    )[alive]
    mult_alive = np.asarray(
        effective_obs_channel_multipliers(st.sensor_gates, cond_params), dtype=np.float32
    )[alive]

    rms = _first_layer_group_rms(obs_alive, wt_alive, shape.obs_dim, shape.hidden_dim)
    vis_res_ratio = float(rms["vis"] / max(1e-9, rms["res_all"]))

    # Exact reproduction-equivalent mutation draw and parent-child action perturbation
    n_params = int(wt_all.shape[1])
    ext_len = (shape.obs_dim - 3) * shape.hidden_dim
    in_len = shape.obs_dim * shape.hidden_dim
    base_rate = float(np.clip(float(cond_params.mutation_rate_brain), 0.0, 1.0))
    ext_rate = (
        float(np.clip(float(cond_params.ext_input_mutation_rate), 0.0, 1.0))
        if float(cond_params.ext_input_mutation_rate) >= 0.0
        else base_rate
    )
    exp_mut_ext = float(ext_len * ext_rate) if int(cond_params.freeze_brain) == 0 else 0.0
    exp_mut_prop = float((in_len - ext_len) * base_rate) if int(cond_params.freeze_brain) == 0 else 0.0
    exp_mut_rec_out = float((n_params - in_len) * base_rate) if int(cond_params.freeze_brain) == 0 else 0.0

    _, _, _, k_mut_gate, _, k_mut_mask, k_mut_brain, _, _, _, _ = jax.random.split(
        jax.random.PRNGKey(diag_seed + 17), 11
    )
    param_idx = jnp.arange(n_params, dtype=jnp.int32)
    p_mut = jnp.where(param_idx < ext_len, jnp.float32(ext_rate), jnp.float32(base_rate))
    mut_mask = np.asarray(
        jax.random.bernoulli(k_mut_mask, p=p_mut[None, :], shape=(n_alive, n_params)).astype(jnp.float32)
    )
    brain_noise = np.asarray(
        jax.random.normal(k_mut_brain, (n_alive, n_params), dtype=jnp.float32) * cond_params.mutation_std_brain
    )
    if int(cond_params.freeze_brain) == 1:
        mut_mask.fill(0.0)
    child_wt = wt_alive + mut_mask * brain_noise

    emp_mut_ext = float(np.mean(np.sum(mut_mask[:, :ext_len], axis=1)))
    emp_mut_prop = float(np.mean(np.sum(mut_mask[:, ext_len:in_len], axis=1)))
    emp_mut_rec_out = float(np.mean(np.sum(mut_mask[:, in_len:], axis=1)))

    if int(cond_params.evolve_sensor_gates) == 1 and float(cond_params.mutation_std_gate) > 0.0:
        g_noise = np.asarray(
            jax.random.normal(k_mut_gate, (n_alive, 4), dtype=jnp.float32) * cond_params.mutation_std_gate
        )
        raw_g_child = np.clip(np.asarray(st.sensor_gates, dtype=np.float32)[alive] + g_noise, 0.0, 1.0)
        child_obs = obs_alive.copy()
        # Re-scale child observations using ratio of child vs parent multipliers where parent > 0
        mult_child = np.asarray(
            effective_obs_channel_multipliers(jnp.asarray(raw_g_child, dtype=jnp.float32), cond_params),
            dtype=np.float32,
        )
        st_child_dummy = st._replace(
            sensor_gates=jnp.asarray(st.sensor_gates, dtype=jnp.float32).at[jnp.flatnonzero(alive)].set(
                jnp.asarray(raw_g_child, dtype=jnp.float32)
            )
        )
        child_obs = np.asarray(compute_state_observations(st_child_dummy, cond_params, shape), dtype=np.float32)[alive]
        _ = mult_child
    else:
        child_obs = obs_alive

    h_in = jnp.zeros((n_alive, shape.hidden_dim), dtype=jnp.float32)
    fwd = jax.vmap(lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))
    act_p, _ = fwd(jnp.asarray(obs_alive), h_in, jnp.asarray(wt_alive))
    act_c, _ = fwd(jnp.asarray(child_obs), h_in, jnp.asarray(child_wt))
    act_p_np = np.asarray(act_p, dtype=np.float32)
    act_c_np = np.asarray(act_c, dtype=np.float32)
    l2_delta = np.linalg.norm(act_c_np - act_p_np, axis=-1)

    return {
        "n_alive": n_alive,
        "eff_gate_mean": [float(x) for x in np.mean(gates_alive, axis=0)],
        "eff_mult_ortho": float(np.mean(mult_alive[:, 0])),
        "eff_mult_grad": float(np.mean(mult_alive[:, 1:3])),
        "eff_mult_vis": float(np.mean(mult_alive[:, 9:21])),
        "eff_mult_prop": float(np.mean(mult_alive[:, 21:24])),
        "obs_rms_ext": float(np.sqrt(np.mean(obs_alive[:, :21] ** 2))),
        "rms_xW": rms,
        "vis_to_res_rms_ratio": vis_res_ratio,
        "expected_mut_counts": {
            "w_in_ext": exp_mut_ext,
            "w_in_prop": exp_mut_prop,
            "w_rec_out": exp_mut_rec_out,
        },
        "empirical_mut_counts": {
            "w_in_ext": emp_mut_ext,
            "w_in_prop": emp_mut_prop,
            "w_rec_out": emp_mut_rec_out,
        },
        "parent_child_l2_action_delta": float(np.mean(l2_delta)),
        "parent_child_abs_thrust_delta": float(np.mean(np.abs(act_c_np[:, 0] - act_p_np[:, 0]))),
        "parent_child_abs_turn_delta": float(np.mean(np.abs(act_c_np[:, 1] - act_p_np[:, 1]))),
    }
