"""Ecological metrics, bimodal speciation tests, and MODES-inspired phylogeny stats."""

from typing import Any
import jax.numpy as jnp
import numpy as np

from evo_lab.sim.config import SimParams
from evo_lab.sim.state import StepStats, WorldState, effective_sensor_gates, structural_energy


def compute_bimodality(values: np.ndarray) -> tuple[float, float]:
    """Compute gated Ashman's D and centroid gap (0.0 D for unimodal/flat distributions)."""
    if values.size < 4 or float(np.std(values)) < 1e-6:
        return 0.0, 0.0

    # Initialize two centroids at 25th and 75th percentiles
    c1, c2 = np.percentile(values, [25.0, 75.0])
    if abs(c2 - c1) < 1e-6:
        c1, c2 = float(np.min(values)), float(np.max(values))
    for _ in range(15):
        assign = np.abs(values - c2) < np.abs(values - c1)
        if np.sum(~assign) < 2 or np.sum(assign) < 2:
            return 0.0, 0.0
        new_c1 = float(np.mean(values[~assign]))
        new_c2 = float(np.mean(values[assign]))
        if abs(new_c1 - c1) < 1e-6 and abs(new_c2 - c2) < 1e-6:
            break
        c1, c2 = new_c1, new_c2

    if c1 > c2:
        c1, c2 = c2, c1
        assign = ~assign

    g1 = values[~assign]
    g2 = values[assign]
    if g1.size < 2 or g2.size < 2:
        return 0.0, 0.0

    gap = abs(c2 - c1)
    min_frac = min(g1.size, g2.size) / float(values.size)
    if gap < 0.15 or min_frac < 0.05:
        return 0.0, float(gap)

    # Valley depth gate on 10 bins spanning [c1, c2]
    hist, _ = np.histogram(values, bins=10, range=(c1, c2))
    peak_low = int(np.max(hist[:3]))
    peak_high = int(np.max(hist[-3:]))
    valley = int(np.min(hist[2:-2]))
    if peak_low <= 0 or peak_high <= 0 or valley >= 0.75 * min(peak_low, peak_high):
        return 0.0, float(gap)

    var1 = float(np.var(g1))
    var2 = float(np.var(g2))
    denom = np.sqrt(var1 + var2 + 1e-8)
    return float(np.sqrt(2.0) * gap / denom), float(gap)


def compute_ashmans_d(values: np.ndarray) -> float:
    """Compute gated Ashman's D for bimodal separation."""
    d, _ = compute_bimodality(values)
    return d


def _binned_mutual_info(x: np.ndarray, y: np.ndarray, bins: int = 8) -> float:
    """Discrete mutual information I(X; Y) in nats over flattened grid fields."""
    xf = x.ravel().astype(np.float64)
    yf = y.ravel().astype(np.float64)
    if xf.size == 0 or float(np.std(xf)) < 1e-9 or float(np.std(yf)) < 1e-9:
        return 0.0

    x_edges = np.linspace(float(np.min(xf)), float(np.max(xf)) + 1e-9, bins + 1)
    y_edges = np.linspace(float(np.min(yf)), float(np.max(yf)) + 1e-9, bins + 1)
    joint, _, _ = np.histogram2d(xf, yf, bins=[x_edges, y_edges])
    total = float(np.sum(joint))
    if total <= 0.0:
        return 0.0

    pxy = joint / total
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)
    mask = pxy > 0.0
    mi = float(np.sum(pxy[mask] * np.log(pxy[mask] / (px * py)[mask])))
    return max(0.0, mi)


def _circular_hue_stats(hue_arr: np.ndarray, alpha_arr: np.ndarray) -> tuple[float, float]:
    """Compute circular diversity (1 - R) and max(|corr(cos, alpha)|, |corr(sin, alpha)|)."""
    if hue_arr.size == 0:
        return 0.0, 0.0
    angles = 2.0 * np.pi * hue_arr
    diversity = float(1.0 - np.abs(np.mean(np.exp(1j * angles))))
    if float(np.std(alpha_arr)) > 1e-6 and float(np.std(hue_arr)) > 1e-6:
        c_h = np.cos(angles)
        s_h = np.sin(angles)
        r_cos = abs(float(np.corrcoef(c_h, alpha_arr)[0, 1])) if float(np.std(c_h)) > 1e-6 else 0.0
        r_sin = abs(float(np.corrcoef(s_h, alpha_arr)[0, 1])) if float(np.std(s_h)) > 1e-6 else 0.0
        corr = float(np.clip(max(r_cos, r_sin), 0.0, 1.0))
    else:
        corr = 0.0
    return diversity, corr


def _circular_mean_01(arr: np.ndarray) -> float:
    """Circular mean mapped to [0, 1), or -1.0 if empty."""
    if arr.size == 0:
        return -1.0
    mv = np.mean(np.exp(1j * 2.0 * np.pi * arr))
    return float((np.angle(mv) / (2.0 * np.pi)) % 1.0)


def _circular_dist_01(a: float, b: float) -> float:
    """Shortest circular distance in [0, 0.5], or -1.0 if either mean missing."""
    if a < 0.0 or b < 0.0:
        return -1.0
    d = abs(a - b)
    return float(min(d, 1.0 - d))


def compute_metrics(
    state: WorldState,
    chunk_stats: StepStats,
    params: SimParams,
    world_size: float,
) -> dict[str, Any]:
    """Compute host-side summary metrics for one simulation interval."""
    alive = np.asarray(state.alive, dtype=bool)
    pop = int(np.sum(alive))
    grid = np.asarray(state.grid, dtype=np.float32)
    g = grid.shape[1]

    r_grid = grid[0]
    c1_grid = grid[1]
    c2_grid = grid[2]

    body = np.asarray(state.body_genes, dtype=np.float32)
    energy = np.asarray(state.energy, dtype=np.float32)
    tick = int(state.tick)

    grid_energy = float(np.sum(r_grid.astype(np.float64)))
    if pop > 0:
        size_alive = body[alive, 0]
        alpha_alive = body[alive, 1]
        hue_alive = body[alive, 3]
        neutral_alive = (
            np.asarray(state.neutral_tag, dtype=np.float32)[alive]
            if hasattr(state, "neutral_tag")
            else np.full_like(hue_alive, 0.35)
        )
        struct_alive = np.asarray(structural_energy(size_alive, params), dtype=np.float64)
        agent_energy = float(np.sum(energy[alive].astype(np.float64) + struct_alive))

        alpha_mean = float(np.mean(alpha_alive))
        alpha_std = float(np.std(alpha_alive))
        hist_counts, _ = np.histogram(alpha_alive, bins=20, range=(0.0, 1.0))
        alpha_hist = (hist_counts / float(pop)).tolist()
        ashmans_d, alpha_gap = compute_bimodality(alpha_alive)
        frac_grazer = float(np.mean(alpha_alive < 0.25))
        frac_predator = float(np.mean(alpha_alive > 0.65))
        size_mean = float(np.mean(size_alive))
        size_std = float(np.std(size_alive))

        # Circular hue diversity and hue-trophic correlation (plus within-run neutral control)
        hue_diversity, hue_alpha_corr = _circular_hue_stats(hue_alive, alpha_alive)
        neutral_hue_diversity, neutral_hue_alpha_corr = _circular_hue_stats(neutral_alive, alpha_alive)
        g_mask = alpha_alive < 0.25
        p_mask = alpha_alive > 0.65
        m_mask = (~g_mask) & (~p_mask)
        n_grazer = int(np.sum(g_mask))
        n_predator = int(np.sum(p_mask))
        n_intermediate = int(np.sum(m_mask))
        frac_grazer = float(n_grazer / float(pop))
        frac_predator = float(n_predator / float(pop))
        frac_intermediate = float(n_intermediate / float(pop))
        grazer_hue_mean = _circular_mean_01(hue_alive[g_mask])
        predator_hue_mean = _circular_mean_01(hue_alive[p_mask])
        hue_species_dist = _circular_dist_01(grazer_hue_mean, predator_hue_mean)
        grazer_neu_mean = _circular_mean_01(neutral_alive[g_mask])
        predator_neu_mean = _circular_mean_01(neutral_alive[p_mask])
        neu_species_dist = _circular_dist_01(grazer_neu_mean, predator_neu_mean)

        gates_alive = (
            np.asarray(state.sensor_gates, dtype=np.float32)[alive]
            if hasattr(state, "sensor_gates")
            else np.ones((pop, 4), dtype=np.float32)
        )
        raw_gate_vis_mean = float(np.mean(gates_alive[:, 3]))
        eff_gates = np.asarray(
            effective_sensor_gates(jnp.asarray(gates_alive, dtype=jnp.float32), params),
            dtype=np.float32,
        )
        gate_ortho_mean = float(np.mean(eff_gates[:, 0]))
        gate_grad_mean = float(np.mean(eff_gates[:, 1]))
        gate_chem_mean = float(np.mean(eff_gates[:, 2]))
        gate_vis_mean = float(np.mean(eff_gates[:, 3]))
        grz_gate_ortho = float(np.mean(eff_gates[g_mask, 0])) if np.any(g_mask) else -1.0
        grz_gate_vis = float(np.mean(eff_gates[g_mask, 3])) if np.any(g_mask) else -1.0
        prd_gate_ortho = float(np.mean(eff_gates[p_mask, 0])) if np.any(p_mask) else -1.0
        prd_gate_vis = float(np.mean(eff_gates[p_mask, 3])) if np.any(p_mask) else -1.0
        frac_ortho_silent = float(np.mean(eff_gates[:, 0] == 0.0))
        frac_chem_silent = float(np.mean(eff_gates[:, 2] == 0.0))
        frac_vis_silent = float(np.mean(eff_gates[:, 3] == 0.0))
        vis_blind_or_masked = (
            int(getattr(params, "sensor_blind", 0)) == 1
            or int(getattr(params, "obs_channel_mask", 0)) in (1, 3)
        )
        visible_gate_vis_mean = 0.0 if vis_blind_or_masked else gate_vis_mean

        tox_alive = (
            np.asarray(state.toxin_gene, dtype=np.float32)[alive]
            if hasattr(state, "toxin_gene")
            else np.zeros(pop, dtype=np.float32)
        )
        toxin_mean = float(np.mean(tox_alive))
        grz_toxin_mean = float(np.mean(tox_alive[g_mask])) if np.any(g_mask) else -1.0
        grz_toxin_std = float(np.std(tox_alive[g_mask])) if np.any(g_mask) else -1.0
        if int(np.sum(g_mask)) >= 4 and float(np.std(tox_alive[g_mask])) > 1e-6:
            _, hue_toxin_corr = _circular_hue_stats(hue_alive[g_mask], tox_alive[g_mask])
            _, neu_toxin_corr = _circular_hue_stats(neutral_alive[g_mask], tox_alive[g_mask])
        else:
            hue_toxin_corr = 0.0
            neu_toxin_corr = 0.0

        # MODES-inspired phylogeny & trait divergence
        clades_alive = np.asarray(state.clade_id, dtype=np.int32)[alive]
        _, clade_counts = np.unique(clades_alive, return_counts=True)
        active_clades = int(clade_counts.size)
        probs = clade_counts / float(pop)
        clade_entropy = float(-np.sum(probs * np.log(probs + 1e-12)))

        births_tick = np.asarray(state.birth_tick, dtype=np.int32)[alive]
        mean_age = float(np.mean(np.maximum(0, tick - births_tick)))
        trait_shift = float(
            np.mean(np.sqrt((size_alive - 2.0) ** 2 + (alpha_alive - 0.05) ** 2))
        )

        # Predator spatial density field for mutual information
        pos_alive = np.asarray(state.pos, dtype=np.float32)[alive]
        cell_size = world_size / g
        gx = np.floor(pos_alive[:, 0] / cell_size).astype(np.int32) % g
        gy = np.floor(pos_alive[:, 1] / cell_size).astype(np.int32) % g
        pred_field = np.zeros((g, g), dtype=np.float32)
        np.add.at(pred_field, (gy, gx), np.where(alpha_alive > 0.5, 1.0, 0.0))
    else:
        agent_energy = 0.0
        alpha_mean = 0.0
        alpha_std = 0.0
        alpha_hist = [0.0] * 20
        ashmans_d = 0.0
        alpha_gap = 0.0
        frac_grazer = 0.0
        frac_predator = 0.0
        n_grazer = 0
        n_predator = 0
        n_intermediate = 0
        frac_intermediate = 0.0
        size_mean = 0.0
        size_std = 0.0
        hue_diversity = 0.0
        hue_alpha_corr = 0.0
        neutral_hue_diversity = 0.0
        neutral_hue_alpha_corr = 0.0
        grazer_hue_mean = -1.0
        predator_hue_mean = -1.0
        hue_species_dist = -1.0
        grazer_neu_mean = -1.0
        predator_neu_mean = -1.0
        neu_species_dist = -1.0
        gate_ortho_mean = -1.0
        gate_grad_mean = -1.0
        gate_chem_mean = -1.0
        gate_vis_mean = -1.0
        raw_gate_vis_mean = -1.0
        grz_gate_ortho = -1.0
        grz_gate_vis = -1.0
        prd_gate_ortho = -1.0
        prd_gate_vis = -1.0
        frac_ortho_silent = -1.0
        frac_chem_silent = -1.0
        frac_vis_silent = -1.0
        visible_gate_vis_mean = 0.0
        toxin_mean = -1.0
        grz_toxin_mean = -1.0
        grz_toxin_std = -1.0
        hue_toxin_corr = 0.0
        neu_toxin_corr = 0.0
        active_clades = 0
        clade_entropy = 0.0
        mean_age = 0.0
        trait_shift = 0.0
        pred_field = np.zeros((g, g), dtype=np.float32)

    total_energy = grid_energy + agent_energy
    cum_solar = float(state.cum_solar_in)
    cum_heat = float(state.cum_heat_out)
    init_e = float(state.initial_total_energy)
    energy_residual = total_energy - init_e - cum_solar + cum_heat
    rel_energy_residual = energy_residual / max(init_e, 1e-6)

    graze_flow = float(np.sum(np.asarray(chunk_stats.graze_flow)))
    predation_flow = float(np.sum(np.asarray(chunk_stats.predation_flow)))
    predation_ratio = predation_flow / (graze_flow + predation_flow + 1e-8)
    has_pred_assim = hasattr(chunk_stats, "predator_assim_flow")
    predator_assim_flow = (
        float(np.sum(np.asarray(chunk_stats.predator_assim_flow))) if has_pred_assim else predation_flow
    )
    predator_on_grazer_assim = (
        float(np.sum(np.asarray(chunk_stats.predator_on_grazer_assim)))
        if hasattr(chunk_stats, "predator_on_grazer_assim")
        else 0.0
    )
    predator_assim_ratio = predator_assim_flow / (graze_flow + predator_assim_flow + 1e-8)
    trophic_bimodal_strict = bool(
        pop > 0
        and frac_grazer >= 0.10
        and frac_predator >= 0.10
        and frac_intermediate <= 0.15
        and (predator_assim_ratio >= 0.05 if has_pred_assim else predation_ratio >= 0.05)
    )

    def _safe_int_sum(arr_like: Any) -> int | None:
        arr = np.asarray(arr_like)
        return int(np.sum(arr)) if bool(np.all(np.isfinite(arr))) else None

    bite_hits = _safe_int_sum(chunk_stats.bite_hits) if hasattr(chunk_stats, "bite_hits") else 0
    poison_dmg = float(np.sum(np.asarray(chunk_stats.poison_dmg))) if hasattr(chunk_stats, "poison_dmg") else 0.0
    poison_deaths = _safe_int_sum(chunk_stats.poison_deaths) if hasattr(chunk_stats, "poison_deaths") else 0
    poison_deaths_overlap = (
        _safe_int_sum(chunk_stats.poison_deaths_overlap)
        if hasattr(chunk_stats, "poison_deaths_overlap")
        else 0
    )
    poison_threshold_hits = (
        _safe_int_sum(chunk_stats.poison_threshold_hits)
        if hasattr(chunk_stats, "poison_threshold_hits")
        else poison_deaths
    )
    repro_contention_steps = (
        _safe_int_sum(chunk_stats.repro_contention)
        if hasattr(chunk_stats, "repro_contention")
        else 0
    )
    births_sum = _safe_int_sum(chunk_stats.births) if hasattr(chunk_stats, "births") else 0
    deaths_sum = _safe_int_sum(chunk_stats.deaths) if hasattr(chunk_stats, "deaths") else 0
    min_cell_r = float(np.min(np.asarray(chunk_stats.min_cell_r))) if hasattr(chunk_stats, "min_cell_r") else 0.0
    min_corpse_heat = (
        float(np.min(np.asarray(chunk_stats.min_corpse_heat))) if hasattr(chunk_stats, "min_corpse_heat") else 0.0
    )
    min_graze_flow = (
        float(np.min(np.asarray(chunk_stats.min_graze_flow))) if hasattr(chunk_stats, "min_graze_flow") else 0.0
    )
    max_abs_step_energy_residual = (
        float(np.max(np.asarray(chunk_stats.max_abs_step_residual)))
        if hasattr(chunk_stats, "max_abs_step_residual")
        else abs(energy_residual)
    )

    return {
        "tick": tick,
        "pop": pop,
        "total_energy": total_energy,
        "grid_energy": grid_energy,
        "agent_energy": agent_energy,
        "energy_residual": energy_residual,
        "rel_energy_residual": rel_energy_residual,
        "alpha_mean": alpha_mean,
        "alpha_std": alpha_std,
        "alpha_hist": alpha_hist,
        "ashmans_d": ashmans_d,
        "alpha_gap": alpha_gap,
        "frac_grazer": frac_grazer,
        "frac_predator": frac_predator,
        "n_grazer": n_grazer,
        "n_predator": n_predator,
        "n_intermediate": n_intermediate,
        "frac_intermediate": frac_intermediate,
        "trophic_bimodal_strict": trophic_bimodal_strict,
        "size_mean": size_mean,
        "size_std": size_std,
        "hue_diversity": hue_diversity,
        "hue_alpha_corr": hue_alpha_corr,
        "neutral_hue_diversity": neutral_hue_diversity,
        "neutral_hue_alpha_corr": neutral_hue_alpha_corr,
        "grazer_hue_mean": grazer_hue_mean,
        "predator_hue_mean": predator_hue_mean,
        "hue_species_dist": hue_species_dist,
        "grazer_neu_mean": grazer_neu_mean,
        "predator_neu_mean": predator_neu_mean,
        "neu_species_dist": neu_species_dist,
        "gate_ortho_mean": gate_ortho_mean,
        "gate_grad_mean": gate_grad_mean,
        "gate_chem_mean": gate_chem_mean,
        "gate_vis_mean": gate_vis_mean,
        "raw_gate_vis_mean": raw_gate_vis_mean,
        "grz_gate_ortho": grz_gate_ortho,
        "grz_gate_vis": grz_gate_vis,
        "prd_gate_ortho": prd_gate_ortho,
        "prd_gate_vis": prd_gate_vis,
        "frac_ortho_silent": frac_ortho_silent,
        "frac_chem_silent": frac_chem_silent,
        "frac_vis_silent": frac_vis_silent,
        "visible_gate_vis_mean": visible_gate_vis_mean,
        "toxin_mean": toxin_mean,
        "grz_toxin_mean": grz_toxin_mean,
        "grz_toxin_std": grz_toxin_std,
        "hue_toxin_corr": hue_toxin_corr,
        "neu_toxin_corr": neu_toxin_corr,
        "oasis_phase": float((tick / params.oasis_drift_period) % 1.0) if params.oasis_drift_period > 0.0 else 0.0,
        "graze_flow": graze_flow,
        "predation_flow": predation_flow,
        "predation_ratio": predation_ratio,
        "predator_assim_flow": predator_assim_flow,
        "predator_on_grazer_assim": predator_on_grazer_assim,
        "predator_assim_ratio": predator_assim_ratio,
        "births": births_sum,
        "deaths": deaths_sum,
        "bite_hits": bite_hits,
        "poison_dmg": poison_dmg,
        "poison_deaths": poison_deaths,
        "poison_deaths_overlap": poison_deaths_overlap,
        "poison_threshold_hits": poison_threshold_hits,
        "repro_contention_steps": repro_contention_steps,
        "min_cell_r": min_cell_r,
        "min_corpse_heat": min_corpse_heat,
        "min_graze_flow": min_graze_flow,
        "max_abs_step_energy_residual": max_abs_step_energy_residual,
        "mean_emit_c1": float(np.mean(np.asarray(chunk_stats.mean_emit_c1))),
        "mean_emit_c2": float(np.mean(np.asarray(chunk_stats.mean_emit_c2))),
        "mi_c1_resource": _binned_mutual_info(c1_grid, r_grid),
        "mi_c2_resource": _binned_mutual_info(c2_grid, r_grid),
        "mi_c1_predator": _binned_mutual_info(c1_grid, pred_field),
        "mi_c2_predator": _binned_mutual_info(c2_grid, pred_field),
        "active_clades": active_clades,
        "clade_shannon_entropy": clade_entropy,
        "mean_age": mean_age,
        "mean_trait_shift": trait_shift,
    }
