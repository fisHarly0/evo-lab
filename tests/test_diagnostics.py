"""Unit tests for evo_lab.analysis.diagnostics counterfactual probes and overrides."""

import numpy as np
import jax.numpy as jnp

from evo_lab.analysis.diagnostics import (
    evaluate_brain_body_foraging,
    evaluate_cic_vs_gen0,
    evaluate_visual_counterfactuals,
    load_checkpoint_for_resume,
)
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.io.recorder import RunRecorder
from evo_lab.run import _apply_overrides
from evo_lab.sim.brain import brain_param_count
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.world import init_world, run_chunk


def _make_handcrafted_population(shape: WorldShape, params):
    """Build synthetic state where grazer brains flee opposite-hue neighbors and approach same-hue."""
    state = init_world(shape, params, seed=77, init_pop=16)
    n_max = shape.max_agents
    body = np.asarray(state.body_genes).copy()
    body[:8, 0] = 1.3
    body[:8, 1] = 0.05  # grazers
    body[8:16, 0] = 2.2
    body[8:16, 1] = 0.90  # predators

    # Handcraft weights: W_in[same_color_L (15) -> h0] = +4, W_in[same_color_R (19) -> h0] = -4, W_out[h0 -> turn(1)] = +3
    # When same_color drops from +1 (own_hue) to -1 (opposite_hue), turn_bias flips strongly negative!
    p_cnt = brain_param_count(shape.obs_dim, shape.hidden_dim, shape.act_dim)
    w = np.zeros((n_max, p_cnt), dtype=np.float32)
    n_in = shape.obs_dim * shape.hidden_dim
    n_rec = shape.hidden_dim * shape.hidden_dim
    w_in = np.zeros((shape.obs_dim, shape.hidden_dim), dtype=np.float32)
    w_in[15, 0] = 4.0  # left sector same_color
    w_in[19, 0] = -4.0  # right sector same_color
    w_out = np.zeros((shape.hidden_dim, shape.act_dim), dtype=np.float32)
    w_out[0, 1] = 3.0  # turn output
    log_tau = np.full((shape.hidden_dim,), 4.0, dtype=np.float32)  # fast tau ~ 1.0

    w_single = np.concatenate([
        w_in.ravel(),
        np.zeros(n_rec, dtype=np.float32),
        np.zeros(shape.hidden_dim, dtype=np.float32),
        log_tau,
        w_out.ravel(),
        np.zeros(shape.act_dim, dtype=np.float32),
    ])
    w[:16] = w_single
    return state._replace(body_genes=jnp.asarray(body), brain_weights=jnp.asarray(w))


def test_diagnostics_probes_and_overrides(tmp_path) -> None:
    shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
    params = _apply_overrides(
        make_preset("exp1a"),
        ["bite_size_exp=1.0", "freeze_size=1", "hue_same_scale=1.0", "hue_abs_scale=0.0"],
    )
    assert params.bite_size_exp == 1.0
    assert params.freeze_size == 1
    assert params.hue_abs_scale == 0.0

    st = _make_handcrafted_population(shape, params)
    cic_res = evaluate_cic_vs_gen0(st, params, shape, seed=11, n_trials=8)
    assert cic_res["evolved_grazers"]["valid"] is True

    forage_res = evaluate_brain_body_foraging(st, params, shape, steps=20, n_agents=6, seed=11)
    assert np.isfinite(forage_res["cohorts"]["grazer_brain__grazer_body"]["food_eaten_mean"])

    vis_res = evaluate_visual_counterfactuals(st, params, shape, seed=11, max_per_group=8)
    g_vis = vis_res["groups"]["evolved_grazers"]
    diff_tb = g_vis["hue_probe"]["rel_sz_0.0"]["opposite_minus_own_turn_bias"]
    # For same_color=+1 vs -1 on handcrafted flee-opposite brain, opposite_minus_own_turn_bias must be strongly negative
    assert diff_tb < -0.5
    assert np.isfinite(g_vis["orthokinesis"]["delta_thrust_rich_minus_desert"])
    assert np.isfinite(g_vis["proximity_bite_probe"]["d4_minus_void"])

    # Verify save_checkpoint -> load_checkpoint_for_resume -> 100 steps maintains exact energy conservation
    s_run, _ = run_chunk(init_world(shape, params, seed=91, init_pop=16), params, shape, 50)
    rec = RunRecorder(tmp_path, "exp1a", 91, shape, params)
    rec.save_checkpoint(s_run)
    rec.finalize()
    p_resumed = params._replace(bite_cost_coeff=0.08)
    s_resumed = load_checkpoint_for_resume(tmp_path / "checkpoint_final.npz", shape, p_resumed, seed=92)
    s_next, chunk_stats = run_chunk(s_resumed, p_resumed, shape, 100)
    m = compute_metrics(s_next, chunk_stats, p_resumed, shape.world_size)
    assert abs(m["rel_energy_residual"]) < 1e-5
