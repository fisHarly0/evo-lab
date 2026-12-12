"""Quantitative diagnostics, v2 run autopsies, and counterfactual behavioral probes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy import stats


def _speciation_onset_tick(rows: list[dict[str, Any]], d_thresh: float = 2.0, consec: int = 5) -> int | None:
    """First tick where ashmans_d > d_thresh and remains so for >= consec intervals."""
    streak = 0
    onset_tick = None
    for row in rows:
        if float(row.get("ashmans_d", 0.0)) > d_thresh:
            if streak == 0:
                onset_tick = int(row["tick"])
            streak += 1
            if streak >= consec:
                return onset_tick
        else:
            streak = 0
            onset_tick = None
    return None


def _last_single_clade_tick(rows: list[dict[str, Any]]) -> int | None:
    """First tick where active_clades drops to <= 1 and stays <= 1 to the end."""
    first_single = None
    for row in rows:
        if int(row.get("active_clades", 999)) <= 1:
            if first_single is None:
                first_single = int(row["tick"])
        else:
            first_single = None
    return first_single


def summarize_v2_runs(summary_root: str | Path) -> dict[str, Any]:
    """Load all runs under summary_root and compute detailed ecological/clade/hue summaries."""
    root = Path(summary_root)
    run_dirs = sorted(p.parent for p in root.rglob("manifest.json"))
    per_run: list[dict[str, Any]] = []

    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in metrics_lines if line.strip()]
        if not rows:
            continue

        last = rows[-1]
        pops = np.array([float(r["pop"]) for r in rows], dtype=np.float64)
        births = np.array([float(r["births"]) for r in rows], dtype=np.float64)
        deaths = np.array([float(r["deaths"]) for r in rows], dtype=np.float64)
        hue_divs = np.array([float(r["hue_diversity"]) for r in rows], dtype=np.float64)
        hue_corrs = np.array([float(r["hue_alpha_corr"]) for r in rows], dtype=np.float64)
        emit_c1s = np.array([float(r["mean_emit_c1"]) for r in rows], dtype=np.float64)
        emit_c2s = np.array([float(r["mean_emit_c2"]) for r in rows], dtype=np.float64)
        ashmans = np.array([float(r["ashmans_d"]) for r in rows], dtype=np.float64)
        pred_fracs = np.array([float(r["frac_predator"]) for r in rows], dtype=np.float64)
        clades = np.array([float(r["active_clades"]) for r in rows], dtype=np.float64)
        ages = np.array([float(r["mean_age"]) for r in rows], dtype=np.float64)

        tail = slice(-25, None)  # last 5,000 ticks (25 * 200)
        cum_births = int(np.sum(births))
        cum_deaths = int(np.sum(deaths))
        mean_pop = float(np.mean(pops))
        turnover = float(cum_births / max(1.0, mean_pop))

        cic = manifest.get("cic_result") or {}
        arena = manifest.get("arena_summary") or {}
        fg0 = (arena.get("forage") or {}).get("gen0") or {}
        fg1 = (arena.get("forage") or {}).get("evolved") or {}
        pl0 = (arena.get("plume") or {}).get("gen0") or {}
        pl1 = (arena.get("plume") or {}).get("evolved") or {}

        per_run.append({
            "name": run_dir.name,
            "experiment": manifest.get("experiment"),
            "seed": manifest.get("seed"),
            "final_tick": int(last["tick"]),
            "final_pop": int(last["pop"]),
            "mean_pop": round(mean_pop, 2),
            "rel_energy_residual": float(last["rel_energy_residual"]),
            "speciation_onset_tick": _speciation_onset_tick(rows),
            "single_clade_tick": _last_single_clade_tick(rows),
            "final_active_clades": int(last["active_clades"]),
            "final_clade_entropy": round(float(last["clade_shannon_entropy"]), 4),
            "tail_clade_entropy": round(float(np.mean([r["clade_shannon_entropy"] for r in rows[tail]])), 4),
            "final_ashmans_d": round(float(last["ashmans_d"]), 3),
            "tail_ashmans_d": round(float(np.mean(ashmans[tail])), 3),
            "final_alpha_gap": round(float(last["alpha_gap"]), 4),
            "final_frac_pred": round(float(last["frac_predator"]), 4),
            "tail_frac_pred": round(float(np.mean(pred_fracs[tail])), 4),
            "final_pred_ratio": round(float(last["predation_ratio"]), 4),
            "final_size_mean": round(float(last["size_mean"]), 4),
            "final_size_std": round(float(last["size_std"]), 4),
            "final_hue_div": round(float(last["hue_diversity"]), 4),
            "tail_hue_div": round(float(np.mean(hue_divs[tail])), 4),
            "max_hue_div": round(float(np.max(hue_divs)), 4),
            "final_hue_corr": round(float(last["hue_alpha_corr"]), 4),
            "tail_hue_corr": round(float(np.mean(hue_corrs[tail])), 4),
            "cum_births": cum_births,
            "cum_deaths": cum_deaths,
            "gen_turnover": round(turnover, 1),
            "tail_mean_age": round(float(np.mean(ages[tail])), 2),
            "tail_emit_c1": round(float(np.mean(emit_c1s[tail])), 4),
            "tail_emit_c2": round(float(np.mean(emit_c2s[tail])), 4),
            "cic_l2_c1": round(float(cic.get("cic_l2_c1", 0.0)), 4),
            "cic_l2_c2": round(float(cic.get("cic_l2_c2", 0.0)), 4),
            "bias_c1": round(float(cic.get("chemotaxis_bias_c1", 0.0)), 4),
            "p_bias_c1": float(cic.get("p_bias_c1", 1.0)),
            "bias_c2": round(float(cic.get("chemotaxis_bias_c2", 0.0)), 4),
            "p_bias_c2": float(cic.get("p_bias_c2", 1.0)),
            "forage_gen0": float(fg0.get("mean_food_eaten", 0.0)),
            "forage_evo": float(fg1.get("mean_food_eaten", 0.0)),
            "plume_delta_gen0": float(pl0.get("delta_dist", 0.0)),
            "plume_delta_evo": float(pl1.get("delta_dist", 0.0)),
            "clades_at_10k": int(rows[49]["active_clades"]) if len(rows) > 49 else None,
            "clades_at_25k": int(rows[124]["active_clades"]) if len(rows) > 124 else None,
        })

    # Compute cross-run correlations with tail_hue_div
    tail_hue = np.array([r["tail_hue_div"] for r in per_run], dtype=np.float64)
    corrs: dict[str, dict[str, float]] = {}
    for key in [
        "tail_clade_entropy",
        "final_active_clades",
        "gen_turnover",
        "tail_mean_age",
        "tail_frac_pred",
        "final_pop",
        "speciation_onset_tick",
    ]:
        vals = np.array([float(r[key] if r[key] is not None else np.nan) for r in per_run], dtype=np.float64)
        mask = ~np.isnan(vals)
        if np.sum(mask) >= 4 and np.std(vals[mask]) > 1e-12:
            r_p, p_p = stats.pearsonr(vals[mask], tail_hue[mask])
            r_s, p_s = stats.spearmanr(vals[mask], tail_hue[mask])
            corrs[key] = {
                "pearson_r": round(float(r_p), 4),
                "pearson_p": float(p_p),
                "spearman_r": round(float(r_s), 4),
                "spearman_p": float(p_s),
            }

    return {"runs": per_run, "hue_div_correlations": corrs}


def inspect_checkpoint_species(npz_path: str | Path) -> dict[str, Any]:
    """Inspect grazer vs predator species sub-structure, clades, and circular hue spread."""
    npz = np.load(Path(npz_path))
    alive = np.asarray(npz["alive"], dtype=bool)
    body = np.asarray(npz["body_genes"], dtype=np.float32)[alive]
    clades = np.asarray(npz["clade_id"], dtype=np.int32)[alive]
    birth_tick = np.asarray(npz["birth_tick"], dtype=np.int32)[alive]
    tick = int(npz["tick"])

    size = body[:, 0]
    alpha = body[:, 1]
    repro = body[:, 2]
    hue = body[:, 3]

    grazers = alpha < 0.25
    predators = alpha > 0.65
    mids = (~grazers) & (~predators)

    def _group_stats(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"n": 0}
        h = hue[mask]
        angles = 2.0 * np.pi * h
        mean_vec = np.mean(np.exp(1j * angles))
        circ_mean = float((np.angle(mean_vec) / (2.0 * np.pi)) % 1.0)
        circ_div = float(1.0 - np.abs(mean_vec))
        uniq_c, cnt_c = np.unique(clades[mask], return_counts=True)
        return {
            "n": n,
            "size_mean": round(float(np.mean(size[mask])), 4),
            "size_std": round(float(np.std(size[mask])), 4),
            "alpha_mean": round(float(np.mean(alpha[mask])), 4),
            "alpha_std": round(float(np.std(alpha[mask])), 4),
            "repro_mean": round(float(np.mean(repro[mask])), 4),
            "repro_std": round(float(np.std(repro[mask])), 4),
            "hue_circ_mean": round(circ_mean, 4),
            "hue_circ_div": round(circ_div, 4),
            "hue_min": round(float(np.min(h)), 4),
            "hue_max": round(float(np.max(h)), 4),
            "mean_age": round(float(np.mean(tick - birth_tick[mask])), 2),
            "clade_counts": {int(c): int(k) for c, k in zip(uniq_c, cnt_c)},
        }

    # Within vs between species hue variance via cosine/sine decomposition
    # Total circular variance = 1 - |mean(exp(i theta))|
    all_angles = 2.0 * np.pi * hue
    total_div = float(1.0 - np.abs(np.mean(np.exp(1j * all_angles))))
    g_stats = _group_stats(grazers)
    p_stats = _group_stats(predators)
    m_stats = _group_stats(mids)

    within_weighted = (
        (g_stats["n"] * g_stats.get("hue_circ_div", 0.0))
        + (p_stats["n"] * p_stats.get("hue_circ_div", 0.0))
        + (m_stats["n"] * m_stats.get("hue_circ_div", 0.0))
    ) / max(1, int(np.sum(alive)))

    # Angular distance between grazer and predator circular means
    if g_stats["n"] > 0 and p_stats["n"] > 0:
        d_hue = abs(g_stats["hue_circ_mean"] - p_stats["hue_circ_mean"])
        d_hue = min(d_hue, 1.0 - d_hue)
    else:
        d_hue = 0.0

    return {
        "tick": tick,
        "pop": int(np.sum(alive)),
        "total_hue_circ_div": round(total_div, 4),
        "within_species_hue_div": round(float(within_weighted), 4),
        "between_species_circ_diff": round(float(d_hue), 4),
        "grazers": g_stats,
        "predators": p_stats,
        "intermediates": m_stats,
    }


def load_checkpoint_as_state(
    npz_path: str | Path,
    shape: Any,
    params: Any,
) -> Any:
    """Reconstruct a WorldState PyTree from checkpoint_final.npz."""
    import jax.numpy as jnp
    import jax.random as jrandom
    from evo_lab.sim.state import WorldState

    npz = np.load(Path(npz_path))
    n_max = shape.max_agents
    neutral = (
        jnp.asarray(npz["neutral_tag"], dtype=jnp.float32)
        if "neutral_tag" in npz.files
        else jnp.full((n_max,), 0.35, dtype=jnp.float32)
    )
    tick_val = int(npz["tick"])
    s_gates = (
        jnp.asarray(npz["sensor_gates"], dtype=jnp.float32)
        if "sensor_gates" in npz.files
        else jnp.ones((n_max, 4), dtype=jnp.float32)
    )
    tox = (
        jnp.asarray(npz["toxin_gene"], dtype=jnp.float32)
        if "toxin_gene" in npz.files
        else jnp.zeros((n_max,), dtype=jnp.float32)
    )
    fields: dict[str, Any] = {
        "alive": jnp.asarray(npz["alive"], dtype=jnp.bool_),
        "agent_id": jnp.asarray(npz["agent_id"], dtype=jnp.int32),
        "parent_id": jnp.asarray(npz["parent_id"], dtype=jnp.int32),
        "birth_tick": jnp.asarray(npz["birth_tick"], dtype=jnp.int32),
        "clade_id": jnp.asarray(npz["clade_id"], dtype=jnp.int32),
        "pos": jnp.asarray(npz["pos"], dtype=jnp.float32),
        "vel": jnp.asarray(npz["vel"], dtype=jnp.float32),
        "heading": jnp.asarray(npz["heading"], dtype=jnp.float32),
        "energy": jnp.asarray(npz["energy"], dtype=jnp.float32),
        "body_genes": jnp.asarray(npz["body_genes"], dtype=jnp.float32),
        "brain_weights": jnp.asarray(npz["brain_weights"], dtype=jnp.float32),
        "hidden": jnp.asarray(npz["hidden"], dtype=jnp.float32),
        "last_actions": jnp.asarray(npz["last_actions"], dtype=jnp.float32),
        "last_bite_target_id": jnp.asarray(npz["last_bite_target_id"], dtype=jnp.int32),
        "grid": jnp.asarray(npz["grid"], dtype=jnp.float32),
        "carrying_cap": jnp.asarray(npz["carrying_cap"], dtype=jnp.float32),
        "tick": jnp.int32(tick_val),
        "next_agent_id": jnp.int32(int(npz["next_agent_id"])),
        "cum_solar_in": jnp.float32(float(npz["cum_solar_in"])),
        "cum_solar_comp": jnp.float32(float(npz["cum_solar_comp"])),
        "cum_heat_out": jnp.float32(float(npz["cum_heat_out"])),
        "cum_heat_comp": jnp.float32(float(npz["cum_heat_comp"])),
        "initial_total_energy": jnp.float32(float(npz["initial_total_energy"])),
        "rng_key": (
            jnp.asarray(npz["rng_key"], dtype=jnp.uint32)
            if "rng_key" in npz.files
            else jrandom.PRNGKey(tick_val)
        ),
    }
    if hasattr(WorldState, "_fields") and "neutral_tag" in WorldState._fields:
        fields["neutral_tag"] = neutral
    if hasattr(WorldState, "_fields") and "sensor_gates" in WorldState._fields:
        fields["sensor_gates"] = s_gates
    if hasattr(WorldState, "_fields") and "toxin_gene" in WorldState._fields:
        fields["toxin_gene"] = tox
    return WorldState(**fields)


def load_checkpoint_for_resume(
    npz_path: str | Path,
    shape: Any,
    params: Any,
    seed: int | None = None,
    reset_accounting: bool = True,
) -> Any:
    """Load checkpoint state for continuous resume while preserving tick, ages, and phase."""
    import jax.numpy as jnp
    import jax.random as jrandom
    from evo_lab.sim.world import compute_total_energy

    st = load_checkpoint_as_state(npz_path, shape, params)
    if seed is not None:
        st = st._replace(rng_key=jrandom.PRNGKey(seed))
    if not reset_accounting:
        return st
    st = st._replace(
        cum_solar_in=jnp.float32(0.0),
        cum_solar_comp=jnp.float32(0.0),
        cum_heat_out=jnp.float32(0.0),
        cum_heat_comp=jnp.float32(0.0),
    )
    return st._replace(initial_total_energy=compute_total_energy(st, params))


def evaluate_cic_vs_gen0(
    state_evolved: Any,
    params: Any,
    shape: Any,
    seed: int = 0,
    n_trials: int = 128,
) -> dict[str, Any]:
    """Compare CIC (L2 action shift & signed chemotaxis bias) across Gen-0, All, Grazers, Predators."""
    from evo_lab.analysis.cic import evaluate_cic
    from evo_lab.sim.world import init_world

    state_gen0 = init_world(shape, params, seed=seed, init_pop=min(n_trials, shape.max_agents))
    alive = np.asarray(state_evolved.alive, dtype=bool)
    alpha = np.asarray(state_evolved.body_genes, dtype=np.float32)[:, 1]

    grazer_mask = alive & (alpha < 0.25)
    pred_mask = alive & (alpha > 0.65)

    out: dict[str, Any] = {
        "gen0_random": evaluate_cic(state_gen0, params, shape, n_trials=n_trials, horizon=10, rng_seed=seed),
        "evolved_all": evaluate_cic(state_evolved, params, shape, n_trials=n_trials, horizon=10, rng_seed=seed),
    }
    if int(np.sum(grazer_mask)) >= 4:
        out["evolved_grazers"] = evaluate_cic(
            state_evolved._replace(alive=state_evolved.alive & (state_evolved.body_genes[:, 1] < 0.25)),
            params,
            shape,
            n_trials=n_trials,
            horizon=10,
            rng_seed=seed,
        )
    if int(np.sum(pred_mask)) >= 4:
        out["evolved_predators"] = evaluate_cic(
            state_evolved._replace(alive=state_evolved.alive & (state_evolved.body_genes[:, 1] > 0.65)),
            params,
            shape,
            n_trials=n_trials,
            horizon=10,
            rng_seed=seed,
        )
    return out


def _isolated_forage_rollout(
    weights: Any,
    body_genes: Any,
    params: Any,
    shape: Any,
    steps: int = 200,
    spawn_r: float = 52.0,
    heading_offset: float = 0.5 * np.pi,
) -> dict[str, Any]:
    """Run m independent single-agent food-island rollouts (no resource competition)."""
    import jax
    import jax.numpy as jnp
    from evo_lab.analysis.cic import _make_plume_field
    from evo_lab.sim.brain import forward_brain
    from evo_lab.sim.state import max_internal_energy
    from evo_lab.sim.world import _sample_grid_bilinear

    m = int(weights.shape[0])
    w = shape.world_size
    g = shape.grid_size
    cell_size = w / g
    center = jnp.array([w * 0.5, w * 0.5], dtype=jnp.float32)

    base_r = _make_plume_field(g, w, center, peak=params.resource_carrying_cap, sigma=28.0)
    r_batch = jnp.broadcast_to(base_r[None, :, :], (m, g, g))

    angles = jnp.linspace(0.0, 2.0 * jnp.pi, m, endpoint=False, dtype=jnp.float32)
    init_pos = center[None, :] + spawn_r * jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    init_heading = jnp.arctan2(
        jnp.sin(angles + heading_offset), jnp.cos(angles + heading_offset)
    )
    init_vel = jnp.zeros((m, 2), dtype=jnp.float32)
    init_hidden = jnp.zeros((m, shape.hidden_dim), dtype=jnp.float32)

    size = body_genes[:, 0]
    alpha = body_genes[:, 1]
    energy_init = 0.5 * max_internal_energy(size, params)
    sensor_dist = size + params.sensor_dist_add
    r_norm = jnp.maximum(1.0, params.resource_carrying_cap)
    max_e = jnp.maximum(1e-4, max_internal_energy(size, params))
    plant_eff = jnp.power(jnp.clip(1.0 - alpha, 0.0, 1.0), params.trophic_tradeoff_gamma)
    zeros_chem = jnp.zeros((m, 6), dtype=jnp.float32)
    zeros_vis = jnp.zeros((m, 12), dtype=jnp.float32)

    def step_fn(carry, _):
        pos, vel, heading, energy, hidden, r_grids, eaten, net_e, in_isl, thrust_sum, speed_sum = carry

        pts_c = pos
        pts_l = (pos + sensor_dist[:, None] * jnp.stack([jnp.cos(heading + 0.5), jnp.sin(heading + 0.5)], axis=-1)) % w
        pts_r = (pos + sensor_dist[:, None] * jnp.stack([jnp.cos(heading - 0.5), jnp.sin(heading - 0.5)], axis=-1)) % w
        pts_all = jnp.stack([pts_c, pts_l, pts_r], axis=1)

        r_vals = jax.vmap(lambda rg, pts: _sample_grid_bilinear(rg, pts, w, g))(r_grids, pts_all) / r_norm
        r_vals = jnp.where(params.obs_channel_mask == 2, jnp.zeros_like(r_vals), r_vals)
        r_vals = jnp.where(params.obs_channel_mask == 3, r_vals.at[:, 1:3].set(0.0), r_vals)
        r_vals = jnp.where(params.sensor_blind == 1, jnp.zeros_like(r_vals), r_vals)
        e_frac = jnp.clip(energy / max_e, 0.0, 1.5)
        speed = jnp.linalg.norm(vel, axis=-1) / jnp.maximum(1e-4, params.max_speed)
        bias = jnp.ones((m,), dtype=jnp.float32)
        obs = jnp.concatenate(
            [r_vals, zeros_chem, zeros_vis, jnp.stack([e_frac, speed, bias], axis=-1)],
            axis=-1,
        )

        h_in = jnp.zeros_like(hidden) if int(getattr(params, "memoryless_brain", 0)) == 1 else hidden
        actions, hidden_next = jax.vmap(
            lambda o, h, wt: forward_brain(o, h, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim)
        )(obs, h_in, weights)

        thrust = actions[:, 0]
        turn = actions[:, 1]
        bite = actions[:, 2]
        emit1 = actions[:, 3]
        emit2 = actions[:, 4]

        mass = size * size
        turn_inertia = 4.0 / jnp.maximum(1.0, mass)
        heading_next = heading + turn * params.max_turn * turn_inertia * params.dt
        heading_next = jnp.arctan2(jnp.sin(heading_next), jnp.cos(heading_next))

        accel = (
            (thrust * params.thrust_force / jnp.maximum(0.5, mass * 0.25))[:, None]
            * jnp.stack([jnp.cos(heading_next), jnp.sin(heading_next)], axis=-1)
        )
        vel_next = (1.0 - params.drag) * vel + accel * params.dt
        speed_next_vec = jnp.linalg.norm(vel_next, axis=-1, keepdims=True)
        vel_next = vel_next * jnp.minimum(1.0, params.max_speed / jnp.maximum(speed_next_vec, 1e-6))
        pos_next = (pos + vel_next * params.dt) % w

        basal_cost = params.basal_cost_coeff * jnp.power(size, params.basal_size_exp)
        move_cost = params.move_cost_coeff * ((thrust * thrust) * jnp.power(size, 1.5) + 0.5 * jnp.abs(turn) * size)
        bite_cost = params.bite_cost_coeff * bite * jnp.power(size, 1.5)
        emit_cost = params.emit_cost_coeff * (emit1 + emit2)
        cost = (basal_cost + move_cost + bite_cost + emit_cost) * params.dt

        gx = jnp.floor(pos[:, 0] / cell_size).astype(jnp.int32) % g
        gy = jnp.floor(pos[:, 1] / cell_size).astype(jnp.int32) % g
        idx_m = jnp.arange(m, dtype=jnp.int32)
        r_here = r_grids[idx_m, gy, gx]
        req = params.graze_rate * size * plant_eff * params.dt
        harvest = jnp.minimum(req, r_here)
        r_next = r_grids.at[idx_m, gy, gx].add(-harvest)

        gain = params.graze_assim_eff * harvest
        energy_raw = energy - cost + gain
        energy_next = jnp.clip(energy_raw, 0.0, max_e)
        net_e_next = net_e + (gain - cost)

        d_center = jnp.linalg.norm(pos_next - center[None, :], axis=-1)
        in_isl_next = in_isl + (d_center <= 36.0).astype(jnp.float32)

        return (
            pos_next,
            vel_next,
            heading_next,
            energy_next,
            hidden_next,
            r_next,
            eaten + harvest,
            net_e_next,
            in_isl_next,
            thrust_sum + thrust,
            speed_sum + jnp.linalg.norm(vel_next, axis=-1),
        ), None

    run_scan = jax.jit(lambda c: jax.lax.scan(step_fn, c, xs=None, length=steps))
    final_carry, _ = run_scan((
        init_pos,
        init_vel,
        init_heading,
        energy_init,
        init_hidden,
        r_batch,
        jnp.zeros((m,), dtype=jnp.float32),
        jnp.zeros((m,), dtype=jnp.float32),
        jnp.zeros((m,), dtype=jnp.float32),
        jnp.zeros((m,), dtype=jnp.float32),
        jnp.zeros((m,), dtype=jnp.float32),
    ))

    pos_end = np.asarray(final_carry[0])
    eaten = np.asarray(final_carry[6], dtype=np.float64)
    net_e = np.asarray(final_carry[7], dtype=np.float64)
    in_isl = np.asarray(final_carry[8], dtype=np.float64) / float(steps)
    mean_thrust = np.asarray(final_carry[9], dtype=np.float64) / float(steps)
    mean_speed = np.asarray(final_carry[10], dtype=np.float64) / float(steps)
    end_dist = np.linalg.norm(pos_end - np.asarray(center)[None, :], axis=-1)

    return {
        "n": m,
        "food_eaten_mean": round(float(np.mean(eaten)), 4),
        "food_eaten_std": round(float(np.std(eaten)), 4),
        "net_energy_mean": round(float(np.mean(net_e)), 4),
        "time_in_island_mean": round(float(np.mean(in_isl)), 4),
        "end_dist_mean": round(float(np.mean(end_dist)), 4),
        "mean_thrust": round(float(np.mean(mean_thrust)), 4),
        "mean_speed": round(float(np.mean(mean_speed)), 4),
        "_raw_eaten": eaten,
        "_raw_in_isl": in_isl,
        "_raw_net_e": net_e,
    }


def evaluate_brain_body_foraging(
    state_evolved: Any,
    params: Any,
    shape: Any,
    steps: int = 200,
    n_agents: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """Factorial brain x body swap in isolated single-agent foraging arenas."""
    import jax.numpy as jnp
    from evo_lab.sim.world import init_world

    rng = np.random.default_rng(seed)
    alive = np.asarray(state_evolved.alive, dtype=bool)
    body_all = np.asarray(state_evolved.body_genes, dtype=np.float32)
    weights_all = np.asarray(state_evolved.brain_weights, dtype=np.float32)

    g_idx = np.flatnonzero(alive & (body_all[:, 1] < 0.25))
    p_idx = np.flatnonzero(alive & (body_all[:, 1] > 0.65))
    if g_idx.size == 0:
        raise ValueError("No evolved grazers found for brain-body foraging test")

    g_sel = rng.choice(g_idx, size=min(n_agents, g_idx.size), replace=False)
    m = int(g_sel.size)

    g_weights = jnp.asarray(weights_all[g_sel], dtype=jnp.float32)
    g_body = jnp.asarray(body_all[g_sel], dtype=jnp.float32)

    gen0_state = init_world(shape, params, seed=seed + 999, init_pop=m)
    gen0_weights = jnp.asarray(np.asarray(gen0_state.brain_weights)[:m], dtype=jnp.float32)
    std_body = jnp.broadcast_to(
        jnp.array([[2.0, 0.05, 0.40, 0.35]], dtype=jnp.float32), (m, 4)
    )

    c1 = _isolated_forage_rollout(g_weights, g_body, params, shape, steps=steps)
    c2 = _isolated_forage_rollout(gen0_weights, g_body, params, shape, steps=steps)
    c3 = _isolated_forage_rollout(g_weights, std_body, params, shape, steps=steps)
    c4 = _isolated_forage_rollout(gen0_weights, std_body, params, shape, steps=steps)

    cohorts: dict[str, Any] = {
        "grazer_brain__grazer_body": c1,
        "gen0_brain__grazer_body": c2,
        "grazer_brain__std_body": c3,
        "gen0_brain__std_body": c4,
    }

    if p_idx.size >= 4:
        p_sel = rng.choice(p_idx, size=m, replace=(p_idx.size < m))
        p_weights = jnp.asarray(weights_all[p_sel], dtype=jnp.float32)
        cohorts["predator_brain__grazer_body"] = _isolated_forage_rollout(
            p_weights, g_body, params, shape, steps=steps
        )

    # Statistical comparisons (Mann-Whitney & paired t where identical body/brain)
    comparisons = {
        "evo_vs_gen0_on_grazer_body_eaten_p": float(
            stats.ttest_ind(c1["_raw_eaten"], c2["_raw_eaten"], equal_var=False).pvalue
        ),
        "evo_vs_gen0_on_grazer_body_island_p": float(
            stats.ttest_ind(c1["_raw_in_isl"], c2["_raw_in_isl"], equal_var=False).pvalue
        ),
        "evo_vs_gen0_on_std_body_eaten_p": float(
            stats.ttest_ind(c3["_raw_eaten"], c4["_raw_eaten"], equal_var=False).pvalue
        ),
        "evo_vs_gen0_on_std_body_island_p": float(
            stats.ttest_ind(c3["_raw_in_isl"], c4["_raw_in_isl"], equal_var=False).pvalue
        ),
        "grazer_body_vs_std_body_same_evo_brain_eaten_p": float(
            stats.ttest_rel(c1["_raw_eaten"], c3["_raw_eaten"]).pvalue
        ),
        "grazer_body_vs_std_body_same_evo_brain_nete_p": float(
            stats.ttest_rel(c1["_raw_net_e"], c3["_raw_net_e"]).pvalue
        ),
    }

    # Strip private raw arrays before returning JSON-friendly summary
    clean_cohorts = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_raw")}
        for k, v in cohorts.items()
    }
    return {"steps": steps, "n_per_cohort": m, "cohorts": clean_cohorts, "p_values": comparisons}


def _probe_batch_actions(
    weights: Any,
    params: Any,
    shape: Any,
    obs_vec: np.ndarray,
    warmup_obs: np.ndarray,
    warmup_ticks: int = 5,
    probe_ticks: int = 10,
    gates: np.ndarray | None = None,
) -> np.ndarray:
    """Run deterministic CTRNN warmup + probe ticks; return mean actions [M, 5]."""
    import jax
    import jax.numpy as jnp
    from evo_lab.sim.brain import forward_brain

    m = int(weights.shape[0])
    h = jnp.zeros((m, shape.hidden_dim), dtype=jnp.float32)
    w_np = warmup_obs.copy()
    p_np = obs_vec.copy()
    if int(getattr(params, "evolve_sensor_gates", 0)) == 1 and gates is not None:
        g_arr = np.asarray(gates, dtype=np.float32)
        dz = float(np.clip(float(getattr(params, "sensor_gate_deadzone", 0.0)), 0.0, 0.95))
        if dz > 0.0:
            g_arr = np.where(g_arr <= dz, 0.0, (g_arr - dz) / max(1e-6, 1.0 - dz))
        g_mult = np.concatenate(
            [
                g_arr[:, 0:1],
                np.repeat(g_arr[:, 1:2], 2, axis=-1),
                np.repeat(g_arr[:, 2:3], 6, axis=-1),
                np.repeat(g_arr[:, 3:4], 12, axis=-1),
                np.ones((m, 3), dtype=np.float32),
            ],
            axis=-1,
        )
        w_np = w_np * g_mult
        p_np = p_np * g_mult
    mask_idx = int(getattr(params, "obs_channel_mask", 0))
    if mask_idx == 1:
        w_np[:, 3:21] = 0.0
        p_np[:, 3:21] = 0.0
    elif mask_idx == 2:
        w_np[:, :9] = 0.0
        p_np[:, :9] = 0.0
    elif mask_idx == 3:
        w_np[:, 1:21] = 0.0
        p_np[:, 1:21] = 0.0
    if int(getattr(params, "sensor_blind", 0)) == 1:
        w_np[:, :21] = 0.0
        p_np[:, :21] = 0.0
    memless = int(getattr(params, "memoryless_brain", 0)) == 1
    w_obs = jnp.asarray(w_np, dtype=jnp.float32)
    p_obs = jnp.asarray(p_np, dtype=jnp.float32)

    step_vmap = jax.jit(
        jax.vmap(lambda o, hid, wt: forward_brain(o, hid, wt, shape.obs_dim, shape.hidden_dim, shape.act_dim))
    )

    for _ in range(warmup_ticks):
        if memless:
            h = jnp.zeros_like(h)
        _, h = step_vmap(w_obs, h, weights)

    act_sum = np.zeros((m, shape.act_dim), dtype=np.float64)
    for _ in range(probe_ticks):
        if memless:
            h = jnp.zeros_like(h)
        a, h = step_vmap(p_obs, h, weights)
        act_sum += np.asarray(a, dtype=np.float64)
    return act_sum / float(probe_ticks)


def _make_base_obs(m: int, r_level: float = 0.4, e_frac: float = 0.6) -> np.ndarray:
    obs = np.zeros((m, 24), dtype=np.float32)
    obs[:, 0:3] = r_level
    obs[:, 21] = e_frac
    obs[:, 22] = 0.2
    obs[:, 23] = 1.0
    return obs


def evaluate_visual_counterfactuals(
    state_evolved: Any,
    params: Any,
    shape: Any,
    seed: int = 0,
    max_per_group: int = 128,
) -> dict[str, Any]:
    """Probe direct causal policy sensitivity to food gradients, neighbor size, and neighbor hue."""
    import jax.numpy as jnp
    from evo_lab.sim.world import init_world

    rng = np.random.default_rng(seed)
    alive = np.asarray(state_evolved.alive, dtype=bool)
    body = np.asarray(state_evolved.body_genes, dtype=np.float32)
    weights = np.asarray(state_evolved.brain_weights, dtype=np.float32)
    all_gates = (
        np.asarray(state_evolved.sensor_gates, dtype=np.float32)
        if hasattr(state_evolved, "sensor_gates")
        else np.ones((shape.max_agents, 4), dtype=np.float32)
    )

    g_idx = np.flatnonzero(alive & (body[:, 1] < 0.25))
    p_idx = np.flatnonzero(alive & (body[:, 1] > 0.65))

    def _cir_mean(h_arr: np.ndarray) -> float:
        if h_arr.size == 0:
            return 0.35
        mv = np.mean(np.exp(1j * 2.0 * np.pi * h_arr))
        return float((np.angle(mv) / (2.0 * np.pi)) % 1.0)

    g_mean_hue = _cir_mean(body[g_idx, 3])
    p_mean_hue = _cir_mean(body[p_idx, 3])

    gen0_state = init_world(shape, params, seed=seed + 555, init_pop=min(max_per_group, shape.max_agents))
    gen0_idx = np.arange(min(max_per_group, shape.max_agents))
    gen0_gates = (
        np.asarray(gen0_state.sensor_gates, dtype=np.float32)[gen0_idx]
        if hasattr(gen0_state, "sensor_gates")
        else np.ones((gen0_idx.size, 4), dtype=np.float32)
    )

    groups: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    if g_idx.size > 0:
        sel = g_idx if g_idx.size <= max_per_group else rng.choice(g_idx, max_per_group, replace=False)
        groups.append(("evolved_grazers", weights[sel], body[sel, 3], all_gates[sel]))
    if p_idx.size > 0:
        sel = p_idx if p_idx.size <= max_per_group else rng.choice(p_idx, max_per_group, replace=False)
        groups.append(("evolved_predators", weights[sel], body[sel, 3], all_gates[sel]))
    groups.append((
        "gen0_random",
        np.asarray(gen0_state.brain_weights, dtype=np.float32)[gen0_idx],
        np.asarray(gen0_state.body_genes, dtype=np.float32)[gen0_idx, 3],
        gen0_gates,
    ))

    results: dict[str, Any] = {
        "grazer_circ_mean_hue": round(g_mean_hue, 4),
        "predator_circ_mean_hue": round(p_mean_hue, 4),
        "groups": {},
    }

    inv_d8 = 1.0 / (1.0 + 8.0 / 8.0)  # dist=8.0 -> inv_d = 0.5
    hue_scale = float(params.hue_sense_scale)
    same_scale = float(getattr(params, "hue_same_scale", 1.0)) * hue_scale
    abs_scale = float(getattr(params, "hue_abs_scale", 1.0)) * hue_scale

    for name, w_arr, hues, g_arr in groups:
        m = int(w_arr.shape[0])
        wt_j = jnp.asarray(w_arr, dtype=jnp.float32)
        base = _make_base_obs(m)
        a_void = _probe_batch_actions(wt_j, params, shape, base, base, gates=g_arr)

        # 1. Food chemotaxis probe: R_left > R_right vs R_right > R_left
        obs_rl = base.copy()
        obs_rl[:, 1] = 0.8
        obs_rl[:, 2] = 0.1
        obs_rr = base.copy()
        obs_rr[:, 1] = 0.1
        obs_rr[:, 2] = 0.8
        a_rl = _probe_batch_actions(wt_j, params, shape, obs_rl, base, gates=g_arr)
        a_rr = _probe_batch_actions(wt_j, params, shape, obs_rr, base, gates=g_arr)
        food_turn_bias = 0.5 * ((a_rl[:, 1] - a_void[:, 1]) - (a_rr[:, 1] - a_void[:, 1]))

        # 1b. Orthokinesis probe: barren desert (r=0.0) vs rich oasis (r=0.8)
        obs_desert = _make_base_obs(m, r_level=0.0)
        obs_rich = _make_base_obs(m, r_level=0.8)
        a_des = _probe_batch_actions(wt_j, params, shape, obs_desert, obs_desert, gates=g_arr)
        a_rich = _probe_batch_actions(wt_j, params, shape, obs_rich, obs_rich, gates=g_arr)
        d_thrust_rd = a_rich[:, 0] - a_des[:, 0]
        d_turn_rd = np.abs(a_rich[:, 1]) - np.abs(a_des[:, 1])

        # 1c. Proximity bite probe: smaller neighbor (rel_sz=-0.25, own hue) at d=4 vs d=20 vs void
        same_own = np.ones((m,), dtype=np.float32) * same_scale
        abs_own = np.cos(2.0 * np.pi * hues) * abs_scale
        inv_d4 = 1.0 / (1.0 + 4.0 / 8.0)
        inv_d20 = 1.0 / (1.0 + 20.0 / 8.0)
        obs_d4 = base.copy()
        obs_d4[:, 9:13] = np.stack([np.full(m, inv_d4), np.full(m, -0.25), same_own, abs_own], axis=-1)
        obs_d20 = base.copy()
        obs_d20[:, 9:13] = np.stack([np.full(m, inv_d20), np.full(m, -0.25), same_own, abs_own], axis=-1)
        a_d4 = _probe_batch_actions(wt_j, params, shape, obs_d4, base, gates=g_arr)
        a_d20 = _probe_batch_actions(wt_j, params, shape, obs_d20, base, gates=g_arr)
        diff_d4_void = a_d4[:, 2] - a_void[:, 2]
        diff_d4_d20 = a_d4[:, 2] - a_d20[:, 2]

        # 2. Size probe (neighbor at dist=8, own hue)
        size_out: dict[str, Any] = {}
        for sz_label, rel_sz in [("smaller_-0.25", -0.25), ("equal_0.0", 0.0), ("larger_+0.25", 0.25)]:
            same_c = np.ones((m,), dtype=np.float32) * same_scale
            abs_c = np.cos(2.0 * np.pi * hues) * abs_scale

            obs_c = base.copy()
            obs_c[:, 9:13] = np.stack([np.full(m, inv_d8), np.full(m, rel_sz), same_c, abs_c], axis=-1)
            obs_l = base.copy()
            obs_l[:, 13:17] = np.stack([np.full(m, inv_d8), np.full(m, rel_sz), same_c, abs_c], axis=-1)
            obs_r = base.copy()
            obs_r[:, 17:21] = np.stack([np.full(m, inv_d8), np.full(m, rel_sz), same_c, abs_c], axis=-1)

            ac = _probe_batch_actions(wt_j, params, shape, obs_c, base, gates=g_arr)
            al = _probe_batch_actions(wt_j, params, shape, obs_l, base, gates=g_arr)
            ar = _probe_batch_actions(wt_j, params, shape, obs_r, base, gates=g_arr)
            turn_bias = 0.5 * ((al[:, 1] - a_void[:, 1]) - (ar[:, 1] - a_void[:, 1]))
            d_bite = ac[:, 2] - a_void[:, 2]
            d_thrust = ac[:, 0] - a_void[:, 0]
            size_out[sz_label] = {
                "turn_bias_mean": round(float(np.mean(turn_bias)), 5),
                "turn_bias_p": float(_safe_ttest(turn_bias)),
                "delta_bite_center_mean": round(float(np.mean(d_bite)), 5),
                "delta_bite_center_p": float(_safe_ttest(d_bite)),
                "delta_thrust_center_mean": round(float(np.mean(d_thrust)), 5),
            }

        # 3. Hue-swap probe holding rel_sz fixed (-0.25 prey and 0.0 equal)
        hue_out: dict[str, Any] = {}
        for rel_label, rel_sz in [("rel_sz_0.0", 0.0), ("rel_sz_-0.25", -0.25)]:
            cond_actions: dict[str, Any] = {}
            targets = {
                "own_hue": hues,
                "opposite_hue": (hues + 0.5) % 1.0,
                "grazer_hue": np.full(m, g_mean_hue, dtype=np.float32),
                "predator_hue": np.full(m, p_mean_hue, dtype=np.float32),
            }
            raw_c: dict[str, np.ndarray] = {}
            raw_tb: dict[str, np.ndarray] = {}
            for t_name, t_h in targets.items():
                same_c = np.cos(2.0 * np.pi * (t_h - hues)) * same_scale
                abs_c = np.cos(2.0 * np.pi * t_h) * abs_scale
                oc = base.copy()
                oc[:, 9:13] = np.stack([np.full(m, inv_d8), np.full(m, rel_sz), same_c, abs_c], axis=-1)
                ol = base.copy()
                ol[:, 13:17] = np.stack([np.full(m, inv_d8), np.full(m, rel_sz), same_c, abs_c], axis=-1)
                or_ = base.copy()
                or_[:, 17:21] = np.stack([np.full(m, inv_d8), np.full(m, rel_sz), same_c, abs_c], axis=-1)
                ac = _probe_batch_actions(wt_j, params, shape, oc, base, gates=g_arr)
                al = _probe_batch_actions(wt_j, params, shape, ol, base, gates=g_arr)
                ar = _probe_batch_actions(wt_j, params, shape, or_, base, gates=g_arr)
                tb = 0.5 * ((al[:, 1] - a_void[:, 1]) - (ar[:, 1] - a_void[:, 1]))
                raw_c[t_name] = ac
                raw_tb[t_name] = tb
                cond_actions[t_name] = {
                    "center_bite_mean": round(float(np.mean(ac[:, 2])), 5),
                    "center_thrust_mean": round(float(np.mean(ac[:, 0])), 5),
                    "turn_bias_mean": round(float(np.mean(tb)), 5),
                }

            diff_opp_bite = raw_c["opposite_hue"][:, 2] - raw_c["own_hue"][:, 2]
            diff_opp_tb = raw_tb["opposite_hue"] - raw_tb["own_hue"]
            diff_gp_bite = raw_c["grazer_hue"][:, 2] - raw_c["predator_hue"][:, 2]
            diff_gp_tb = raw_tb["grazer_hue"] - raw_tb["predator_hue"]
            hue_out[rel_label] = {
                "conditions": cond_actions,
                "opposite_minus_own_bite": round(float(np.mean(diff_opp_bite)), 5),
                "opposite_minus_own_bite_p": float(_safe_ttest(diff_opp_bite)),
                "opposite_minus_own_turn_bias": round(float(np.mean(diff_opp_tb)), 5),
                "opposite_minus_own_turn_bias_p": float(_safe_ttest(diff_opp_tb)),
                "grazerHue_minus_predHue_bite": round(float(np.mean(diff_gp_bite)), 5),
                "grazerHue_minus_predHue_bite_p": float(_safe_ttest(diff_gp_bite)),
                "grazerHue_minus_predHue_turn_bias": round(float(np.mean(diff_gp_tb)), 5),
                "grazerHue_minus_predHue_turn_bias_p": float(_safe_ttest(diff_gp_tb)),
            }

        results["groups"][name] = {
            "n": m,
            "void_baseline": {
                "thrust": round(float(np.mean(a_void[:, 0])), 5),
                "turn_abs": round(float(np.mean(np.abs(a_void[:, 1]))), 5),
                "bite": round(float(np.mean(a_void[:, 2])), 5),
                "frac_always_bite_gt01": round(float(np.mean(a_void[:, 2] > 0.1)), 4),
                "emit_c1": round(float(np.mean(a_void[:, 3])), 5),
                "emit_c2": round(float(np.mean(a_void[:, 4])), 5),
            },
            "food_gradient_turn_bias": round(float(np.mean(food_turn_bias)), 5),
            "food_gradient_turn_bias_p": float(_safe_ttest(food_turn_bias)),
            "orthokinesis": {
                "thrust_rich": round(float(np.mean(a_rich[:, 0])), 5),
                "thrust_desert": round(float(np.mean(a_des[:, 0])), 5),
                "delta_thrust_rich_minus_desert": round(float(np.mean(d_thrust_rd)), 5),
                "p_delta_thrust": float(_safe_ttest(d_thrust_rd)),
                "turn_abs_rich": round(float(np.mean(np.abs(a_rich[:, 1]))), 5),
                "turn_abs_desert": round(float(np.mean(np.abs(a_des[:, 1]))), 5),
                "delta_turn_abs_rich_minus_desert": round(float(np.mean(d_turn_rd)), 5),
            },
            "proximity_bite_probe": {
                "bite_d4": round(float(np.mean(a_d4[:, 2])), 5),
                "bite_d20": round(float(np.mean(a_d20[:, 2])), 5),
                "bite_void": round(float(np.mean(a_void[:, 2])), 5),
                "d4_minus_void": round(float(np.mean(diff_d4_void)), 5),
                "p_d4_minus_void": float(_safe_ttest(diff_d4_void)),
                "d4_minus_d20": round(float(np.mean(diff_d4_d20)), 5),
                "p_d4_minus_d20": float(_safe_ttest(diff_d4_d20)),
            },
            "size_probe": size_out,
            "hue_probe": hue_out,
        }

    return results


def _safe_ttest(arr: np.ndarray) -> float:
    if arr.size < 2 or float(np.std(arr)) < 1e-12:
        return 1.0
    p = float(stats.ttest_1samp(arr, popmean=0.0).pvalue)
    return 1.0 if np.isnan(p) else p
