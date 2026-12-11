"""CIC causal intervention and binary recorder roundtrip tests."""

from pathlib import Path
import jax.numpy as jnp
import numpy as np

from evo_lab.analysis.arena import run_arena_comparison
from evo_lab.analysis.cic import evaluate_cic
from evo_lab.io.recorder import RunRecorder, decode_frames_bin
from evo_lab.sim.brain import brain_param_count
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.world import init_world, run_chunk


def test_cic_bad_vs_good() -> None:
    shape = WorldShape(max_agents=64, grid_size=64, world_size=256.0)
    params = make_preset("exp1b_treat")
    state = init_world(shape, params, seed=3, init_pop=32)
    n_params = brain_param_count(shape.obs_dim, shape.hidden_dim, shape.act_dim)

    # Bad case: blind zero-weight brains
    blind_weights = jnp.zeros((shape.max_agents, n_params), dtype=jnp.float32)
    blind_state = state._replace(brain_weights=blind_weights)
    res_bad = evaluate_cic(blind_state, params, shape, n_trials=32, horizon=8, rng_seed=0)
    assert res_bad["valid"] is True
    assert res_bad["cic_l2_c1"] < 1e-6
    assert res_bad["cic_l2_c2"] < 1e-6
    assert res_bad["p_bias_c1"] == 1.0

    # Good case: deterministic chemotaxis-wired CTRNN (obs[4]=left C1 -> +turn, obs[5]=right C1 -> -turn)
    w_np = np.zeros((shape.max_agents, n_params), dtype=np.float32)
    n_in = shape.obs_dim * shape.hidden_dim
    n_rec = shape.hidden_dim * shape.hidden_dim
    log_tau_start = n_in + n_rec + shape.hidden_dim
    w_out_start = log_tau_start + shape.hidden_dim

    w_np[:, 4 * shape.hidden_dim + 0] = 12.0
    w_np[:, 5 * shape.hidden_dim + 0] = -12.0
    w_np[:, log_tau_start : log_tau_start + shape.hidden_dim] = 4.0
    rng = np.random.default_rng(42)
    w_np[:, w_out_start + 1] = 2.0 + rng.uniform(-0.2, 0.2, size=shape.max_agents).astype(np.float32)

    chemo_state = state._replace(brain_weights=jnp.asarray(w_np))
    res_good = evaluate_cic(chemo_state, params, shape, n_trials=32, horizon=8, rng_seed=0)
    assert res_good["valid"] is True
    assert res_good["cic_l2_c1"] > 0.1
    assert res_good["chemotaxis_bias_c1"] > 0.1
    assert res_good["p_bias_c1"] < 0.01
    assert res_good["cic_l2_c2"] < 1e-5


def test_recorder_roundtrip(tmp_path: Path) -> None:
    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    params = make_preset("smoke")
    state = init_world(shape, params, seed=17, init_pop=24)

    recorder = RunRecorder(tmp_path, experiment="smoke", seed=17, shape=shape, params=params)
    expected_ticks = []
    expected_pops = []
    expected_first_ids = []

    recorder.record_frame(state)
    expected_ticks.append(int(state.tick))
    expected_pops.append(int(np.sum(np.asarray(state.alive))))
    expected_first_ids.append(int(np.asarray(state.agent_id)[np.asarray(state.alive)][0]))

    for _ in range(5):
        state, _ = run_chunk(state, params, shape, 10)
        recorder.record_frame(state)
        alive_np = np.asarray(state.alive, dtype=bool)
        expected_ticks.append(int(state.tick))
        expected_pops.append(int(np.sum(alive_np)))
        expected_first_ids.append(int(np.asarray(state.agent_id)[alive_np][0]))

    recorder.finalize(cic_result=None)

    decoded = decode_frames_bin(tmp_path)
    assert len(decoded) == 6
    for i, frame in enumerate(decoded):
        assert frame["tick"] == expected_ticks[i]
        assert frame["n_alive"] == expected_pops[i]
        assert len(frame["agents"]) == expected_pops[i]
        assert frame["grid"].shape == (3, 32, 32)
        assert frame["agents"][0]["agent_id"] == expected_first_ids[i]
        assert 0.0 <= frame["agents"][0]["x"] <= 128.0
        assert 0.0 <= frame["agents"][0]["alpha"] <= 1.0
        assert frame["agents"][0]["hidden"].shape == (16,)
        assert "bite_target_id" in frame["agents"][0]
        assert 0.0 <= frame["agents"][0]["hue"] < 1.0


def test_arena_comparison_runs() -> None:
    shape = WorldShape(max_agents=64, grid_size=32, world_size=128.0)
    params = make_preset("smoke")
    s0 = init_world(shape, params, seed=7, init_pop=24)
    s1, _ = run_chunk(s0, params, shape, 30)

    arena = run_arena_comparison(s0, s1, params, shape, n_agents=16, steps=120, rng_seed=0)
    assert arena["n_agents"] == 16
    for sc_name in ("forage", "plume"):
        sc = arena["scenarios"][sc_name]
        for grp in ("gen0", "evolved"):
            assert len(sc[grp]["frames"]) == 61
            assert len(sc[grp]["frames"][0]) == 16
            for val in sc[grp]["summary"].values():
                assert np.isfinite(val)
