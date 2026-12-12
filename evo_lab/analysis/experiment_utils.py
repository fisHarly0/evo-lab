"""Shared experiment fingerprinting, tamper-proof bundle cache, strict validation, and 28A mechanics."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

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


def _sanitize_json_nonfinite(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict JSON output on failed diagnostics."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_nonfinite(v) for v in obj]
    return obj


def compute_state_rel_energy_residual(state: WorldState, params: SimParams) -> float:
    """Compute cumulative relative energy residual directly from WorldState without metrics overhead."""
    total_energy = float(compute_total_energy(state, params))
    expected_energy = float(state.initial_total_energy) + float(state.cum_solar_in) - float(state.cum_heat_out)
    energy_residual = total_energy - expected_energy
    return float(energy_residual / max(float(state.initial_total_energy), 1e-6))


def save_checkpoint_bundle(
    state: WorldState,
    out_dir: Path,
    meta: dict[str, Any],
    run_summary: dict[str, Any],
    invariants_ok: bool,
) -> None:
    """Atomically persist final state, exact run summary, hashes, and COMPLETE marker iff valid."""
    if "seed" in run_summary and int(run_summary["seed"]) != int(meta["seed"]):
        raise ValueError(
            f"Summary seed mismatch on save: summary={run_summary['seed']} != meta={meta['seed']}"
        )
    if "fingerprint" in run_summary and run_summary["fingerprint"] != meta["fingerprint"]:
        raise ValueError(
            f"Summary fingerprint mismatch on save: summary={run_summary['fingerprint']!r} != meta={meta['fingerprint']!r}"
        )
    if "invariants_ok" in run_summary and bool(run_summary["invariants_ok"]) != bool(invariants_ok):
        raise ValueError(
            f"Summary invariants_ok mismatch on save: summary={run_summary['invariants_ok']!r} != {bool(invariants_ok)!r}"
        )
    if invariants_ok:
        for req_key in ("seed", "fingerprint", "invariants_ok"):
            if req_key not in run_summary:
                raise ValueError(f"Valid bundle run_summary missing required identity field {req_key!r}")
        if int(state.tick) != int(meta["ticks"]):
            raise ValueError(
                f"Valid bundle state tick mismatch on save: state.tick={int(state.tick)} != meta.ticks={int(meta['ticks'])}"
            )
        if "completed_ticks" in run_summary and int(run_summary["completed_ticks"]) != int(state.tick):
            raise ValueError(
                f"Valid bundle completed_ticks mismatch on save: completed_ticks={int(run_summary['completed_ticks'])} != state.tick={int(state.tick)}"
            )
        traj = run_summary.get("trajectory")
        if isinstance(traj, list) and len(traj) > 0 and int(traj[-1]["tick"]) != int(state.tick):
            raise ValueError(
                f"Valid bundle trajectory last tick mismatch on save: last={int(traj[-1]['tick'])} != state.tick={int(state.tick)}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    complete_marker = out_dir / "COMPLETE"
    if complete_marker.exists():
        complete_marker.unlink()

    ckpt_path = out_dir / "checkpoint_final.npz"
    summary_path = out_dir / "run_summary.json"
    summary_payload = run_summary if invariants_ok else _sanitize_json_nonfinite(run_summary)
    summary_text = json.dumps(summary_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    ckpt_sha = _write_ckpt_npz(state, ckpt_path)
    summary_path.write_text(summary_text, encoding="utf-8")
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
    if "actual_tick" not in meta:
        raise ValueError(f"Missing mandatory actual_tick in {out_dir}")
    if int(meta["actual_tick"]) != int(st.tick):
        raise ValueError(
            f"Metadata actual_tick mismatch in {out_dir}: meta.actual_tick={int(meta['actual_tick'])} != state.tick={int(st.tick)}"
        )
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
    for req_key in ("seed", "fingerprint", "invariants_ok"):
        if req_key not in summary:
            raise ValueError(f"Cached run_summary missing identity field {req_key!r} in {out_dir}")
    if int(summary["seed"]) != int(meta["seed"]):
        raise ValueError(
            f"Cached run_summary seed mismatch in {out_dir}: summary={summary['seed']} != meta={meta['seed']}"
        )
    if summary["fingerprint"] != meta["fingerprint"]:
        raise ValueError(
            f"Cached run_summary fingerprint mismatch in {out_dir}: summary={summary['fingerprint']!r} != meta={meta['fingerprint']!r}"
        )
    if summary["invariants_ok"] is not True:
        raise ValueError(f"Cached run_summary marked invariants_ok!=True in {out_dir}")
    if "completed_ticks" in summary and int(summary["completed_ticks"]) != int(expected_ticks):
        raise ValueError(
            f"Cached run_summary completed_ticks mismatch in {out_dir}: "
            f"completed_ticks={int(summary['completed_ticks'])} != expected={int(expected_ticks)}"
        )
    traj = summary.get("trajectory")
    if isinstance(traj, list) and len(traj) > 0 and int(traj[-1]["tick"]) != int(expected_ticks):
        raise ValueError(
            f"Cached run_summary trajectory last tick mismatch in {out_dir}: "
            f"last={int(traj[-1]['tick'])} != expected={int(expected_ticks)}"
        )
    return st, summary


def _tile_without_replacement_indices(
    pool: np.ndarray,
    k: int,
    n_slots: int,
    rng: np.random.Generator,
    clades: np.ndarray,
) -> dict[str, Any]:
    """Sample k distinct founders without replacement and uniformly tile to n_slots (copies differ by <=1)."""
    base = np.asarray(rng.choice(pool, size=k, replace=False), dtype=np.int32)
    q, r = divmod(int(n_slots), int(k))
    reps = np.full((int(k),), int(q), dtype=np.int32)
    if r > 0:
        extra_pos = rng.choice(int(k), size=int(r), replace=False)
        reps[extra_pos] += 1
    tiled = np.repeat(base, reps)
    perm = rng.permutation(int(n_slots))
    indices = tiled[perm].astype(np.int32)
    hist_vals, hist_cnts = np.unique(reps, return_counts=True)
    copy_hist = {str(int(v)): int(c) for v, c in zip(hist_vals, hist_cnts)}
    eff_n = float((int(n_slots) ** 2) / float(np.sum(reps.astype(np.int64) ** 2)))
    uniq_founders = int(k)
    uniq_clades = int(np.unique(clades[base]).size)
    base_sorted = np.sort(base)
    return {
        "pool_size": int(pool.size),
        "k_founders": int(k),
        "unique_founders": uniq_founders,
        "unique_clades": uniq_clades,
        "copy_hist": copy_hist,
        "min_copies": int(np.min(reps)),
        "max_copies": int(np.max(reps)),
        "clone_rate": float(1.0 - uniq_founders / max(1, int(n_slots))),
        "effective_founders_n": eff_n,
        "base_indices": base,
        "indices": indices,
        "base_founders_digest": hashlib.sha256(base_sorted.tobytes()).hexdigest()[:12],
        "founders_digest": hashlib.sha256(indices.tobytes()).hexdigest()[:12],
    }


def sample_balanced_trophic_pair(
    state_a: WorldState,
    state_b: WorldState,
    trophic_mode: str,
    n_slots: int,
    rng: np.random.Generator,
    min_pool: int = 2,
) -> dict[str, Any]:
    """Sample k=min(n_slots, pool_A, pool_B) founders without replacement per side and tile uniformly."""
    alive_a = np.asarray(state_a.alive, dtype=bool)
    alpha_a = np.asarray(state_a.body_genes, dtype=np.float32)[:, 1]
    clades_a = np.asarray(state_a.clade_id, dtype=np.int32)

    alive_b = np.asarray(state_b.alive, dtype=bool)
    alpha_b = np.asarray(state_b.body_genes, dtype=np.float32)[:, 1]
    clades_b = np.asarray(state_b.clade_id, dtype=np.int32)

    if trophic_mode == "grazer":
        pool_a = np.flatnonzero(alive_a & (alpha_a < 0.25))
        pool_b = np.flatnonzero(alive_b & (alpha_b < 0.25))
    elif trophic_mode == "predator":
        pool_a = np.flatnonzero(alive_a & (alpha_a > 0.65))
        pool_b = np.flatnonzero(alive_b & (alpha_b > 0.65))
    elif trophic_mode == "all":
        pool_a = np.flatnonzero(alive_a)
        pool_b = np.flatnonzero(alive_b)
    else:
        raise ValueError(f"Unknown trophic_mode: {trophic_mode!r}")

    k = min(int(n_slots), int(pool_a.size), int(pool_b.size))
    if k < max(1, int(min_pool)):
        return {
            "ok": False,
            "reason": f"insufficient_{trophic_mode}_pool_A={int(pool_a.size)}_B={int(pool_b.size)}",
            "k_founders": int(k),
            "pool_a": int(pool_a.size),
            "pool_b": int(pool_b.size),
            "a": None,
            "b": None,
        }

    side_a = _tile_without_replacement_indices(pool_a, k, int(n_slots), rng, clades_a)
    side_b = _tile_without_replacement_indices(pool_b, k, int(n_slots), rng, clades_b)
    return {
        "ok": True,
        "reason": "",
        "k_founders": int(k),
        "pool_a": int(pool_a.size),
        "pool_b": int(pool_b.size),
        "a": side_a,
        "b": side_b,
    }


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
    perm_seed: int | None = None,
    world_seed: int | None = None,
) -> WorldState:
    """Assemble multi-cohort arena WorldState with decoupled permutation and world RNG streams."""
    n_max = shape.max_agents
    rng = np.random.default_rng(seed if perm_seed is None else perm_seed)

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

    st = init_world(shape, params, seed=(seed if world_seed is None else world_seed), init_pop=total)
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
    chunk_start_tick: int | None = None,
) -> dict[str, Any]:
    """Validate structured finiteness, conservation, non-negativity, partition, and earliest bad step."""
    reasons: list[str] = []
    scalar_bad_field: str | None = None
    arrays: dict[str, np.ndarray] = {}
    all_fields_finite = True

    first_bad_step_offset: int | None = None
    earliest_step_field: str | None = None

    def _record_bad_mask(mask: np.ndarray, fname: str, reason: str) -> None:
        nonlocal first_bad_step_offset, earliest_step_field
        m_1d = np.atleast_1d(np.asarray(mask, dtype=bool))
        if bool(np.any(m_1d)):
            if reason not in reasons:
                reasons.append(reason)
            idx = int(np.flatnonzero(m_1d)[0])
            if first_bad_step_offset is None or idx < first_bad_step_offset:
                first_bad_step_offset = idx
                earliest_step_field = fname

    for f in chunk_stats._fields:
        arr = np.asarray(getattr(chunk_stats, f))
        arrays[f] = arr
        bad_fin = ~np.isfinite(arr)
        if bool(np.any(bad_fin)):
            all_fields_finite = False
            _record_bad_mask(bad_fin, f, f"nonfinite:{f}")

    rel_f = float(rel_residual)
    rel_fin = bool(math.isfinite(rel_f))
    if not rel_fin:
        if scalar_bad_field is None:
            scalar_bad_field = "rel_energy_residual"
        reasons.append("nonfinite:rel_energy_residual")

    if init_total_energy is None:
        init_fin = True
        init_f = None
    else:
        init_f = float(init_total_energy)
        init_fin = bool(math.isfinite(init_f))
        if not init_fin:
            if scalar_bad_field is None:
                scalar_bad_field = "init_total_energy"
            reasons.append("nonfinite:init_total_energy")

    finite_ok = bool(all_fields_finite and rel_fin and init_fin)

    def _safe_float_min(name: str) -> float | None:
        arr = arrays[name]
        return float(np.min(arr)) if bool(np.all(np.isfinite(arr))) else None

    def _safe_float_max(name: str) -> float | None:
        arr = arrays[name]
        return float(np.max(arr)) if bool(np.all(np.isfinite(arr))) else None

    def _safe_float_sum(name: str) -> float | None:
        arr = arrays[name]
        return float(np.sum(arr)) if bool(np.all(np.isfinite(arr))) else None

    def _safe_int_sum(name: str) -> int | None:
        arr = arrays[name]
        return int(np.sum(arr)) if bool(np.all(np.isfinite(arr))) else None

    abs_rr = abs(rel_f) if rel_fin else float("inf")
    min_cell_r = _safe_float_min("min_cell_r")
    min_corpse_heat = _safe_float_min("min_corpse_heat")
    min_graze_flow = _safe_float_min("min_graze_flow")
    min_poison_dmg = _safe_float_min("poison_dmg")
    max_step_res = _safe_float_max("max_abs_step_residual")
    step_rel = (
        float(max_step_res / max(init_f, 1e-6))
        if (max_step_res is not None and init_f is not None and init_fin)
        else max_step_res
    )

    repro_cont = _safe_int_sum("repro_contention")
    bite_hits = _safe_int_sum("bite_hits")
    poison_dmg = _safe_float_sum("poison_dmg")
    poison_deaths = _safe_int_sum("poison_deaths")
    poison_deaths_overlap = _safe_int_sum("poison_deaths_overlap")
    poison_threshold_hits = _safe_int_sum("poison_threshold_hits")
    predator_assim_flow = _safe_float_sum("predator_assim_flow")
    predator_on_grazer_assim = _safe_float_sum("predator_on_grazer_assim")

    # Per-step conservation check on max_abs_step_residual
    arr_msr = arrays["max_abs_step_residual"]
    fin_msr = np.isfinite(arr_msr)
    if init_f is not None and init_fin:
        bad_sr = fin_msr & ((arr_msr / max(init_f, 1e-6)) >= tol)
    else:
        bad_sr = fin_msr & (arr_msr >= tol)
    _record_bad_mask(bad_sr, "max_abs_step_residual", f"max_abs_step_rel_residual>={tol}")

    # Per-step non-negativity on float fields
    for fname in (
        "min_cell_r",
        "min_corpse_heat",
        "min_graze_flow",
        "poison_dmg",
        "graze_flow",
        "predation_flow",
        "predator_assim_flow",
        "predator_on_grazer_assim",
        "mean_emit_c1",
        "mean_emit_c2",
        "max_abs_step_residual",
    ):
        arr = arrays[fname]
        bad_neg = np.isfinite(arr) & (arr < -1e-9)
        _record_bad_mask(bad_neg, fname, f"negative:{fname}")

    # Per-step non-negativity on count fields
    for fname in (
        "pop",
        "births",
        "deaths",
        "bite_hits",
        "poison_deaths",
        "poison_deaths_overlap",
        "poison_threshold_hits",
        "repro_contention",
    ):
        arr = arrays[fname]
        bad_neg = np.isfinite(arr) & (arr < 0)
        _record_bad_mask(bad_neg, fname, f"negative:{fname}")

    # Redundant per-step residual consistency: abs(energy_residual) <= max_abs_step_residual + 1e-5
    arr_er = arrays["energy_residual"]
    both_er_fin = np.isfinite(arr_er) & fin_msr
    _record_bad_mask(
        both_er_fin & (np.abs(arr_er) > arr_msr + 1e-5),
        "energy_residual",
        "inconsistent:abs_energy_residual>max_abs_step_residual",
    )

    # Dominance & poison partition consistency
    arr_pga = arrays["predator_on_grazer_assim"]
    arr_paf = arrays["predator_assim_flow"]
    both_pa_fin = np.isfinite(arr_pga) & np.isfinite(arr_paf)
    _record_bad_mask(
        both_pa_fin & (arr_pga > arr_paf + 1e-5),
        "predator_on_grazer_assim",
        "dominance:predator_on_grazer_assim>predator_assim_flow",
    )

    arr_pd = arrays["poison_deaths"]
    arr_pdo = arrays["poison_deaths_overlap"]
    arr_pth = arrays["poison_threshold_hits"]
    all_tox_fin = np.isfinite(arr_pd) & np.isfinite(arr_pdo) & np.isfinite(arr_pth)
    _record_bad_mask(
        all_tox_fin & ((arr_pd + arr_pdo) != arr_pth),
        "poison_deaths",
        "partition:poison_deaths+overlap!=poison_threshold_hits",
    )

    # Chunk-end cumulative relative residual check
    if rel_fin and abs_rr >= tol:
        if scalar_bad_field is None:
            scalar_bad_field = "rel_energy_residual"
        reasons.append(f"abs_rel_residual>={tol}")

    first_bad_field = earliest_step_field if earliest_step_field is not None else scalar_bad_field
    first_bad_tick = (
        int(chunk_start_tick) + int(first_bad_step_offset) + 1
        if (chunk_start_tick is not None and first_bad_step_offset is not None)
        else None
    )

    ok = bool(finite_ok and len(reasons) == 0)
    return {
        "ok": ok,
        "finite_ok": finite_ok,
        "first_bad_field": first_bad_field,
        "first_bad_step_offset": first_bad_step_offset,
        "first_bad_tick": first_bad_tick,
        "reasons": reasons,
        "abs_rel_residual": abs_rr if math.isfinite(abs_rr) else None,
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
    """Calibrate obs_scale_{ortho,grad,vis} and equal-total-RMS multiplier on independent seeds."""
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
    ext_all_raw_list: list[float] = []
    calib_states: list[tuple[WorldState, np.ndarray, np.ndarray]] = []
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
        ext_all_raw_list.append(rms["ext_all"])
        calib_states.append((st, alive, wt))

    mean_res = float(np.mean(res_list))
    mean_vis = float(np.mean(vis_list))
    mean_ext_raw = float(np.mean(ext_all_raw_list))
    s_res = float(target_group_rms / max(1e-6, mean_res))
    s_vis = float(target_group_rms / max(1e-6, mean_vis))

    normed = unscaled._replace(
        obs_scale_ortho=s_res,
        obs_scale_grad=s_res,
        obs_scale_chem=1.0,
        obs_scale_vis=s_vis,
    )
    ext_all_norm_list: list[float] = []
    for st, alive, wt in calib_states:
        obs_norm = np.asarray(compute_state_observations(st, normed, shape), dtype=np.float32)[alive]
        rms_n = _first_layer_group_rms(obs_norm, wt, shape.obs_dim, shape.hidden_dim)
        ext_all_norm_list.append(rms_n["ext_all"])
    mean_ext_norm = float(np.mean(ext_all_norm_list))
    s_total_matched = float(mean_ext_norm / max(1e-6, mean_ext_raw))

    return {
        "calib_seeds": list(calib_seeds),
        "target_group_rms": float(target_group_rms),
        "raw_rms_res_all_mean": mean_res,
        "raw_rms_ortho_mean": float(np.mean(ortho_list)),
        "raw_rms_grad_mean": float(np.mean(grad_list)),
        "raw_rms_vis_mean": mean_vis,
        "raw_rms_prop_mean": float(np.mean(prop_list)),
        "raw_rms_ext_all_mean": mean_ext_raw,
        "norm_rms_ext_all_mean": mean_ext_norm,
        "obs_scale_ortho": s_res,
        "obs_scale_grad": s_res,
        "obs_scale_chem": 1.0,
        "obs_scale_vis": s_vis,
        "obs_scale_total_matched": s_total_matched,
    }


def summarize_seed_level_stats(
    valid_seed_means: list[float],
    popmean: float = 0.5,
) -> dict[str, Any]:
    """Compute seed-level duel mean and one-sample t-test against 0.5, returning None on zero variance."""
    vals = [float(v) for v in valid_seed_means]
    n = len(vals)
    if n == 0:
        return {
            "n_valid_seeds": 0,
            "per_seed_shA": [],
            "seed_level_mean_shA": None,
            "seed_level_diff_from_05": None,
            "seed_level_std_shA": None,
            "seed_level_ttest_vs_05_p": None,
            "seed_level_ttest_note": "no_valid_seeds",
        }
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    diff = float(mean - popmean)
    if n < 2:
        return {
            "n_valid_seeds": n,
            "per_seed_shA": vals,
            "seed_level_mean_shA": mean,
            "seed_level_diff_from_05": diff,
            "seed_level_std_shA": None,
            "seed_level_ttest_vs_05_p": None,
            "seed_level_ttest_note": "insufficient_seeds",
        }
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        note = "zero_variance_nonzero_effect" if abs(diff) > 1e-12 else "zero_variance_at_null"
        return {
            "n_valid_seeds": n,
            "per_seed_shA": vals,
            "seed_level_mean_shA": mean,
            "seed_level_diff_from_05": diff,
            "seed_level_std_shA": std,
            "seed_level_ttest_vs_05_p": None,
            "seed_level_ttest_note": note,
        }
    p_val = float(stats.ttest_1samp(arr, popmean=popmean).pvalue)
    return {
        "n_valid_seeds": n,
        "per_seed_shA": vals,
        "seed_level_mean_shA": mean,
        "seed_level_diff_from_05": diff,
        "seed_level_std_shA": std,
        "seed_level_ttest_vs_05_p": p_val if math.isfinite(p_val) else None,
        "seed_level_ttest_note": "ok" if math.isfinite(p_val) else "nonfinite_ttest",
    }


def audit_treatment_mechanics(
    shape: WorldShape,
    cond_params: SimParams,
    state: WorldState | None = None,
    diag_seed: int = 82006,
    init_pop: int = 128,
    agent_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure effective gains, RMS(x_g W_g), split mutation counts/RMS, saturation, and action delta."""
    st = state if state is not None else init_world(shape, cond_params, seed=diag_seed, init_pop=init_pop)
    alive = np.asarray(st.alive, dtype=bool)
    if agent_indices is not None:
        sel = np.asarray(agent_indices, dtype=np.int32)
    else:
        sel = np.flatnonzero(alive).astype(np.int32)
    n_sel = int(sel.size)
    if n_sel == 0:
        raise ValueError("audit_treatment_mechanics requires at least 1 selected living agent")

    obs_all = np.asarray(compute_state_observations(st, cond_params, shape), dtype=np.float32)
    obs_sel = obs_all[sel]
    wt_all = np.asarray(st.brain_weights, dtype=np.float32)
    wt_sel = wt_all[sel]
    hidden_sel = np.asarray(st.hidden, dtype=np.float32)[sel]
    raw_gates_sel = np.asarray(st.sensor_gates, dtype=np.float32)[sel]
    gates_sel = np.asarray(
        effective_sensor_gates(st.sensor_gates, cond_params), dtype=np.float32
    )[sel]
    mult_sel = np.asarray(
        effective_obs_channel_multipliers(st.sensor_gates, cond_params), dtype=np.float32
    )[sel]

    rms = _first_layer_group_rms(obs_sel, wt_sel, shape.obs_dim, shape.hidden_dim)
    vis_res_ratio = float(rms["vis"] / rms["res_all"]) if rms["res_all"] > 1e-12 else None
    hidden_sat_frac = float(np.mean(np.abs(hidden_sel) > 0.9))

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
    frozen = int(cond_params.freeze_brain) == 1
    exp_mut_ext = 0.0 if frozen else float(ext_len * ext_rate)
    exp_mut_prop = 0.0 if frozen else float((in_len - ext_len) * base_rate)
    exp_mut_rec_out = 0.0 if frozen else float((n_params - in_len) * base_rate)
    exp_mut_nonzero_obs = (
        0.0
        if frozen
        else float(ext_rate * shape.hidden_dim * np.mean(np.sum(np.abs(obs_sel[:, :21]) > 1e-12, axis=1)))
    )
    ext_l1_mut_rms_theo = (
        0.0
        if frozen
        else float(float(cond_params.mutation_std_brain) * np.sqrt(ext_rate * np.mean(np.sum(obs_sel[:, :21] ** 2, axis=1))))
    )

    _, _, _, k_mut_gate, _, k_mut_mask, k_mut_brain, _, _, _, _ = jax.random.split(
        jax.random.PRNGKey(diag_seed + 17), 11
    )
    param_idx = jnp.arange(n_params, dtype=jnp.int32)
    p_mut = jnp.where(param_idx < ext_len, jnp.float32(ext_rate), jnp.float32(base_rate))
    mut_mask = np.asarray(
        jax.random.bernoulli(k_mut_mask, p=p_mut[None, :], shape=(n_sel, n_params)).astype(jnp.float32)
    )
    brain_noise = np.asarray(
        jax.random.normal(k_mut_brain, (n_sel, n_params), dtype=jnp.float32) * cond_params.mutation_std_brain
    )
    if frozen:
        mut_mask = np.zeros_like(mut_mask)
    child_wt = wt_sel + mut_mask * brain_noise

    emp_mut_ext = float(np.mean(np.sum(mut_mask[:, :ext_len], axis=1)))
    emp_mut_prop = float(np.mean(np.sum(mut_mask[:, ext_len:in_len], axis=1)))
    emp_mut_rec_out = float(np.mean(np.sum(mut_mask[:, in_len:], axis=1)))

    if int(cond_params.evolve_sensor_gates) == 1 and float(cond_params.mutation_std_gate) > 0.0:
        g_noise = np.asarray(
            jax.random.normal(k_mut_gate, (n_sel, 4), dtype=jnp.float32) * cond_params.mutation_std_gate
        )
        raw_g_child = np.clip(raw_gates_sel + g_noise, 0.0, 1.0)
        st_child_dummy = st._replace(
            sensor_gates=jnp.asarray(st.sensor_gates, dtype=jnp.float32).at[jnp.asarray(sel)].set(
                jnp.asarray(raw_g_child, dtype=jnp.float32)
            )
        )
        child_obs = np.asarray(compute_state_observations(st_child_dummy, cond_params, shape), dtype=np.float32)[sel]
    else:
        child_obs = obs_sel

    h_zero = jnp.zeros((n_sel, shape.hidden_dim), dtype=jnp.float32)
    h_real = jnp.asarray(hidden_sel, dtype=jnp.float32)
    fwd = jax.vmap(lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))
    act_p, _ = fwd(jnp.asarray(obs_sel), h_zero, jnp.asarray(wt_sel))
    act_c, _ = fwd(jnp.asarray(child_obs), h_zero, jnp.asarray(child_wt))
    act_p_np = np.asarray(act_p, dtype=np.float32)
    act_c_np = np.asarray(act_c, dtype=np.float32)
    l2_delta = np.linalg.norm(act_c_np - act_p_np, axis=-1)

    act_p_rh, _ = fwd(jnp.asarray(obs_sel), h_real, jnp.asarray(wt_sel))
    act_c_rh, _ = fwd(jnp.asarray(child_obs), h_real, jnp.asarray(child_wt))
    l2_delta_real_hidden = np.linalg.norm(
        np.asarray(act_c_rh, dtype=np.float32) - np.asarray(act_p_rh, dtype=np.float32), axis=-1
    )

    vis_silent_mask = gates_sel[:, 3] == 0.0
    dz = float(np.clip(float(cond_params.sensor_gate_deadzone), 0.0, 0.95)) if int(cond_params.evolve_sensor_gates) == 1 else 0.0
    silent_vis_depth = (
        float(np.mean(np.maximum(0.0, dz - raw_gates_sel[vis_silent_mask, 3])))
        if np.any(vis_silent_mask)
        else None
    )

    return {
        "n_alive": n_sel,
        "raw_gate_mean": [float(x) for x in np.mean(raw_gates_sel, axis=0)],
        "eff_gate_mean": [float(x) for x in np.mean(gates_sel, axis=0)],
        "frac_vis_silent": float(np.mean(vis_silent_mask)),
        "silent_vis_raw_depth_mean": silent_vis_depth,
        "eff_mult_ortho": float(np.mean(mult_sel[:, 0])),
        "eff_mult_grad": float(np.mean(mult_sel[:, 1:3])),
        "eff_mult_vis": float(np.mean(mult_sel[:, 9:21])),
        "eff_mult_prop": float(np.mean(mult_sel[:, 21:24])),
        "obs_rms_ext": float(np.sqrt(np.mean(obs_sel[:, :21] ** 2))),
        "rms_xW": rms,
        "rms_xW_vis": float(rms["vis"]),
        "rms_xW_res_all": float(rms["res_all"]),
        "rms_xW_ext_all": float(rms["ext_all"]),
        "vis_to_res_rms_ratio": vis_res_ratio,
        "hidden_sat_frac": hidden_sat_frac,
        "expected_mut_counts": {
            "w_in_ext": exp_mut_ext,
            "w_in_prop": exp_mut_prop,
            "w_rec_out": exp_mut_rec_out,
        },
        "expected_mut_counts_nonzero_obs": exp_mut_nonzero_obs,
        "ext_weight_mut_l1_rms_theoretical": ext_l1_mut_rms_theo,
        "empirical_mut_counts": {
            "w_in_ext": emp_mut_ext,
            "w_in_prop": emp_mut_prop,
            "w_rec_out": emp_mut_rec_out,
        },
        "parent_child_l2_action_delta": float(np.mean(l2_delta)),
        "parent_child_l2_action_delta_real_hidden": float(np.mean(l2_delta_real_hidden)),
        "parent_child_abs_thrust_delta": float(np.mean(np.abs(act_c_np[:, 0] - act_p_np[:, 0]))),
        "parent_child_abs_turn_delta": float(np.mean(np.abs(act_c_np[:, 1] - act_p_np[:, 1]))),
    }
