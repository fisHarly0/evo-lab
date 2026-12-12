"""Pure NamedTuple PyTree state definitions and physiological energy formulas."""

from typing import NamedTuple
import jax.numpy as jnp

from evo_lab.sim.config import SimParams


class WorldState(NamedTuple):
    """Complete simulation state stored entirely on accelerator."""

    # Per-agent buffers [max_agents, ...]
    alive: jnp.ndarray          # bool [N]
    agent_id: jnp.ndarray       # int32 [N]
    parent_id: jnp.ndarray      # int32 [N]
    birth_tick: jnp.ndarray     # int32 [N]
    clade_id: jnp.ndarray       # int32 [N]
    pos: jnp.ndarray            # float32 [N, 2]
    vel: jnp.ndarray            # float32 [N, 2]
    heading: jnp.ndarray        # float32 [N]
    energy: jnp.ndarray         # float32 [N] (internal energy)
    body_genes: jnp.ndarray     # float32 [N, 4] -> [size, trophic_alpha, repro_share, body_hue]
    neutral_tag: jnp.ndarray    # float32 [N] un-sensed neutral circular tag in [0, 1)
    sensor_gates: jnp.ndarray   # float32 [N, 4] -> [g_ortho, g_grad, g_chem, g_vis] in [0, 1]
    toxin_gene: jnp.ndarray     # float32 [N] heritable chemical defense in [0, 1]
    brain_weights: jnp.ndarray  # float32 [N, P]
    hidden: jnp.ndarray         # float32 [N, H]
    last_actions: jnp.ndarray   # float32 [N, 5]
    last_bite_target_id: jnp.ndarray  # int32 [N] (0 if no hit)

    # Eulerian fields [3, G, G]: 0=Resource R, 1=Chemical C1, 2=Chemical C2
    grid: jnp.ndarray           # float32 [3, G, G]
    carrying_cap: jnp.ndarray   # float32 [G, G]

    # Thermodynamic accounting & RNG scalars
    tick: jnp.ndarray                  # int32 ()
    next_agent_id: jnp.ndarray         # int32 ()
    cum_solar_in: jnp.ndarray          # float32 ()
    cum_solar_comp: jnp.ndarray        # float32 () Kahan compensation
    cum_heat_out: jnp.ndarray          # float32 ()
    cum_heat_comp: jnp.ndarray         # float32 () Kahan compensation
    initial_total_energy: jnp.ndarray  # float32 ()
    rng_key: jnp.ndarray               # PRNG key


class StepStats(NamedTuple):
    """Per-step ecological flow statistics returned by lax.scan."""

    pop: jnp.ndarray
    graze_flow: jnp.ndarray
    predation_flow: jnp.ndarray
    births: jnp.ndarray
    deaths: jnp.ndarray
    mean_emit_c1: jnp.ndarray
    mean_emit_c2: jnp.ndarray
    energy_residual: jnp.ndarray
    bite_hits: jnp.ndarray
    poison_dmg: jnp.ndarray
    poison_deaths: jnp.ndarray
    repro_contention: jnp.ndarray
    min_cell_r: jnp.ndarray
    min_corpse_heat: jnp.ndarray
    min_graze_flow: jnp.ndarray
    max_abs_step_residual: jnp.ndarray
    poison_deaths_overlap: jnp.ndarray
    poison_threshold_hits: jnp.ndarray
    predator_assim_flow: jnp.ndarray
    predator_on_grazer_assim: jnp.ndarray


def structural_energy(size: jnp.ndarray, params: SimParams) -> jnp.ndarray:
    """Structural biomass energy embedded in an agent's body."""
    return params.structural_energy_per_mass * (size * size)


def max_internal_energy(size: jnp.ndarray, params: SimParams) -> jnp.ndarray:
    """Maximum internal energy storage capacity scaling with body mass."""
    return params.max_internal_energy_per_mass * (size * size)


def effective_sensor_gates(gates: jnp.ndarray, params) -> jnp.ndarray:
    """Apply gate evolution flag and dead-zone thresholded silencing to [N, 4] gates."""
    dz = jnp.clip(jnp.float32(params.sensor_gate_deadzone), 0.0, 0.95)
    active = jnp.where(gates <= dz, 0.0, (gates - dz) / jnp.maximum(1e-6, 1.0 - dz))
    return jnp.where(params.evolve_sensor_gates == 1, active, jnp.ones_like(gates))


def effective_obs_channel_multipliers(gates: jnp.ndarray, params) -> jnp.ndarray:
    """Compute exact per-agent [N, 24] observation multipliers from gates, group scales, masks, and blindness."""
    n = gates.shape[0]
    g_raw = effective_sensor_gates(gates, params)
    s_ortho = jnp.float32(getattr(params, "obs_scale_ortho", 1.0))
    s_grad = jnp.float32(getattr(params, "obs_scale_grad", 1.0))
    s_chem = jnp.float32(getattr(params, "obs_scale_chem", 1.0))
    s_vis = jnp.float32(getattr(params, "obs_scale_vis", 1.0))
    g_obs = jnp.concatenate(
        [
            g_raw[:, 0:1] * s_ortho,
            jnp.repeat(g_raw[:, 1:2] * s_grad, 2, axis=-1),
            jnp.repeat(g_raw[:, 2:3] * s_chem, 6, axis=-1),
            jnp.repeat(g_raw[:, 3:4] * s_vis, 12, axis=-1),
            jnp.ones((n, 3), dtype=jnp.float32),
        ],
        axis=-1,
    )
    m_res = jnp.array([1.0] * 3 + [0.0] * 18 + [1.0] * 3, dtype=jnp.float32)
    m_vis = jnp.array([0.0] * 9 + [1.0] * 12 + [1.0] * 3, dtype=jnp.float32)
    m_orth = jnp.array([1.0] + [0.0] * 20 + [1.0] * 3, dtype=jnp.float32)
    m_blind = jnp.array([0.0] * 21 + [1.0] * 3, dtype=jnp.float32)
    g_obs = jnp.where(params.obs_channel_mask == 1, g_obs * m_res[None, :], g_obs)
    g_obs = jnp.where(params.obs_channel_mask == 2, g_obs * m_vis[None, :], g_obs)
    g_obs = jnp.where(params.obs_channel_mask == 3, g_obs * m_orth[None, :], g_obs)
    return jnp.where(params.sensor_blind == 1, g_obs * m_blind[None, :], g_obs)
