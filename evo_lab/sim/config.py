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
    resource_regen_rate: float = 0.02
    resource_carrying_cap: float = 12.0
    habitat_heterogeneity: float = 0.65
    oasis_drift_period: float = 4000.0
    oasis_season_period: float = 2000.0
    oasis_season_amp: float = 0.25
    chem_diffusion: float = 0.12
    chem_decay: float = 0.04

    # Body physics & metabolic costs
    size_min: float = 1.2
    size_max: float = 4.0
    structural_energy_per_mass: float = 3.0
    max_internal_energy_per_mass: float = 12.0
    basal_cost_coeff: float = 0.006
    basal_size_exp: float = 1.6
    move_cost_coeff: float = 0.015
    bite_cost_coeff: float = 0.035
    emit_cost_coeff: float = 0.02
    drag: float = 0.15
    max_speed: float = 3.5
    max_turn: float = 0.35
    thrust_force: float = 0.6

    # Trophic convex trade-off & predation
    trophic_tradeoff_gamma: float = 1.8
    graze_rate: float = 0.45
    graze_assim_eff: float = 0.85
    bite_power: float = 1.6
    bite_range_margin: float = 1.5
    bite_cone_cos: float = 0.4
    predation_max_eff: float = 0.8
    corpse_recycle_ratio: float = 0.8

    # Reproduction, aging turnover & mutation
    repro_min_margin: float = 1.0
    senescence_onset: float = 600.0
    senescence_scale: float = 400.0
    mutation_std_brain: float = 0.05
    mutation_std_body: float = 0.03
    mutation_std_hue: float = 0.04
    mutation_rate_brain: float = 0.15

    # Ablation & diagnostic switches
    pheromone_sense_scale: float = 1.0
    pheromone_shuffle_null: int = 0
    closed_box: int = 0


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
    if name == "closed_box":
        return base._replace(closed_box=1, corpse_recycle_ratio=1.0, resource_regen_rate=0.0)
    raise ValueError(f"Unknown preset name: {name!r}")
