"""Static world shape and runtime simulation parameters."""

from typing import NamedTuple


class WorldShape(NamedTuple):
    """Compile-time static dimensions for JAX JIT."""

    max_agents: int = 1024
    grid_size: int = 64
    world_size: float = 256.0
    obs_dim: int = 24
    hidden_dim: int = 16
    act_dim: int = 5


class SimParams(NamedTuple):
    """Runtime simulation parameters (valid JAX PyTree; sweeps avoid recompiling)."""

    # Environment & Eulerian fields
    dt: float = 1.0
    resource_regen_rate: float = 0.012
    resource_carrying_cap: float = 10.0
    habitat_heterogeneity: float = 0.65
    oasis_drift_period: float = 4000.0
    oasis_season_period: float = 2000.0
    oasis_season_amp: float = 0.25
    oasis_sharpness: float = 2.5
    oasis_desert_floor: float = 0.02
    sensor_dist_add: float = 3.0
    vision_radius: float = 36.0
    chem_diffusion: float = 0.12
    chem_decay: float = 0.04

    # Body physics & metabolic costs
    size_min: float = 1.2
    size_max: float = 4.0
    structural_energy_per_mass: float = 3.0
    max_internal_energy_per_mass: float = 12.0
    basal_cost_coeff: float = 0.025
    basal_size_exp: float = 1.6
    move_cost_coeff: float = 0.02
    bite_cost_coeff: float = 0.015
    emit_cost_coeff: float = 0.02
    drag: float = 0.15
    max_speed: float = 3.5
    max_turn: float = 0.35
    thrust_force: float = 0.6

    # Trophic convex trade-off & predation
    trophic_tradeoff_gamma: float = 1.8
    graze_rate: float = 0.45
    graze_assim_eff: float = 0.85
    bite_power: float = 3.2
    bite_size_exp: float = 1.8
    bite_range_margin: float = 2.0
    bite_cone_cos: float = 0.25
    predation_max_eff: float = 0.8
    kill_meat_fraction: float = 0.75
    corpse_recycle_ratio: float = 0.8

    # Reproduction, aging turnover & mutation
    repro_min_margin: float = 1.0
    senescence_onset: float = 600.0
    senescence_scale: float = 400.0
    mutation_std_brain: float = 0.05
    mutation_std_body: float = 0.03
    mutation_std_hue: float = 0.04
    alpha_jump_prob: float = 0.05
    alpha_jump_std: float = 0.30
    mutation_rate_brain: float = 0.15

    # Ablation & diagnostic switches
    pheromone_sense_scale: float = 1.0
    pheromone_shuffle_null: int = 0
    hue_sense_scale: float = 1.0
    hue_same_scale: float = 1.0
    hue_abs_scale: float = 1.0
    freeze_size: int = 0
    freeze_brain: int = 0
    disable_cannibalism: int = 0
    sensor_blind: int = 0
    memoryless_brain: int = 0
    closed_box: int = 0
    desert_zero_clamp: float = 0.05
    obs_channel_mask: int = 0  # 0=all, 1=res_only, 2=vis_only, 3=ortho_only
    evolve_sensor_gates: int = 0
    init_sensor_gate: float = 1.0
    mutation_std_gate: float = 0.08
    sense_cost_coeff: float = 0.0
    sensor_gate_deadzone: float = 0.0
    evolve_toxin: int = 0
    init_toxin: float = 0.0
    mutation_std_toxin: float = 0.06
    toxin_cost_coeff: float = 0.0
    toxin_damage_coeff: float = 0.0
    obs_scale_ortho: float = 1.0
    obs_scale_grad: float = 1.0
    obs_scale_chem: float = 1.0
    obs_scale_vis: float = 1.0
    ext_input_mutation_rate: float = -1.0  # <0 uses mutation_rate_brain everywhere; >=0 overrides w_in[0:21]


def make_preset(name: str) -> SimParams:
    """Return a named SimParams preset for Phase 1 experiments."""
    base = SimParams()
    if name == "smoke":
        return base
    if name == "exp1a":
        return base._replace(trophic_tradeoff_gamma=1.8)
    if name == "exp1a_linear":
        return base._replace(trophic_tradeoff_gamma=1.0)
    if name == "exp1b_treat":
        return base._replace(pheromone_sense_scale=1.0, pheromone_shuffle_null=0)
    if name == "exp1b_null":
        return base._replace(pheromone_sense_scale=0.0, pheromone_shuffle_null=1)
    if name == "exp1c_hue_blind":
        return base._replace(hue_sense_scale=0.0)
    if name == "closed_box":
        return base._replace(closed_box=1, corpse_recycle_ratio=1.0, resource_regen_rate=0.0)
    raise ValueError(f"Unknown preset name: {name!r}")
