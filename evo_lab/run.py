"""CLI runner for evo-lab headless JAX simulations."""

import argparse
import time
from pathlib import Path
import numpy as np

from evo_lab.analysis.arena import run_arena_comparison
from evo_lab.analysis.cic import evaluate_cic
from evo_lab.analysis.diagnostics import load_checkpoint_for_resume
from evo_lab.analysis.metrics import compute_metrics
from evo_lab.io.recorder import RunRecorder
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.state import StepStats
from evo_lab.sim.world import init_world, run_chunk


def _merge_window_stats(window: list[StepStats]) -> StepStats:
    """Concatenate chunk StepStats across a full metric reporting interval."""
    fields = window[0]._fields
    return StepStats(
        **{
            k: np.concatenate([np.atleast_1d(np.asarray(getattr(item, k))) for item in window], axis=0)
            for k in fields
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run evo-lab pure-JAX ALife simulation.")
    parser.add_argument(
        "--experiment",
        type=str,
        default="smoke",
        choices=["smoke", "exp1a", "exp1a_linear", "exp1b_treat", "exp1b_null", "exp1c_hue_blind"],
    )
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-agents", type=int, default=1024)
    parser.add_argument("--init-pop", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--metric-interval", type=int, default=50)
    parser.add_argument("--frame-interval", type=int, default=50)
    parser.add_argument("--out", type=str, default="runs/smoke")
    parser.add_argument("--resume-from", type=str, default=None, help="Resume evolution from checkpoint_final.npz with clean accounting.")
    parser.add_argument("--resume-seed", type=int, default=None, help="Optional RNG seed override when resuming; default preserves checkpoint RNG stream.")
    parser.add_argument("--override", action="append", default=[], help="Override SimParams KEY=VAL.")
    parser.add_argument("--no-frames", action="store_true", help="Skip periodic frames.bin writes (faster sweeps).")
    parser.add_argument("--run-cic", action="store_true", help="Run causal pheromone intervention test at end.")
    parser.add_argument("--run-arena", action="store_true", help="Run Gen-0 vs Evolved controlled arena comparison.")
    return parser.parse_args()


def _apply_overrides(params, overrides: list[str]):
    """Parse KEY=VAL overrides matching SimParams field types."""
    if not overrides:
        return params
    valid_fields = params._asdict()
    updates = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected KEY=VAL")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if key not in valid_fields:
            raise ValueError(f"Unknown SimParams field in --override: {key!r}")
        cur_val = valid_fields[key]
        if isinstance(cur_val, int) and not isinstance(cur_val, bool):
            updates[key] = int(float(raw_val))
        else:
            updates[key] = float(raw_val)
    return params._replace(**updates)


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if args.ticks <= 0:
        raise ValueError("--ticks must be positive")
    if args.metric_interval <= 0:
        raise ValueError("--metric-interval must be positive")
    if not args.no_frames and args.frame_interval <= 0:
        raise ValueError("--frame-interval must be positive when recording frames")

    shape = WorldShape(max_agents=args.max_agents)
    params = _apply_overrides(make_preset(args.experiment), args.override)
    init_pop = args.init_pop if args.init_pop is not None else min(128, max(16, args.max_agents // 4))

    if args.resume_from is not None:
        state = load_checkpoint_for_resume(args.resume_from, shape, params, seed=args.resume_seed)
    else:
        state = init_world(shape, params, seed=args.seed, init_pop=init_pop)
    state_gen0 = state
    recorder = RunRecorder(
        out_dir=Path(args.out),
        experiment=args.experiment,
        seed=args.seed,
        shape=shape,
        params=params,
    )

    # Record initial frame and metrics at tick 0
    recorder.record_frame(state)
    # Warm-up JIT compile on first chunk
    t_compile_start = time.perf_counter()
    ticks_done = 0
    t_sim_start = None
    last_metrics = None
    window_stats: list[StepStats] = []

    while ticks_done < args.ticks:
        next_metric = ((ticks_done // args.metric_interval) + 1) * args.metric_interval
        next_frame = (
            ((ticks_done // args.frame_interval) + 1) * args.frame_interval
            if not args.no_frames
            else args.ticks + 1
        )
        step_n = min(
            args.chunk_size,
            args.ticks - ticks_done,
            next_metric - ticks_done,
            next_frame - ticks_done,
        )
        state, chunk_stats = run_chunk(state, params, shape, step_n)
        # Block on host sync for accurate timing
        _ = int(state.tick)
        if t_sim_start is None:
            compile_sec = time.perf_counter() - t_compile_start
            print(f"[evo-lab] JIT compiled first chunk ({step_n} ticks) in {compile_sec:.2f}s")
            t_sim_start = time.perf_counter()
        ticks_done += step_n
        window_stats.append(chunk_stats)

        if ticks_done % args.metric_interval == 0 or ticks_done == args.ticks:
            merged_stats = _merge_window_stats(window_stats)
            window_stats = []
            last_metrics = compute_metrics(state, merged_stats, params, shape.world_size)
            recorder.record_metrics(last_metrics)

        if (not args.no_frames) and (ticks_done % args.frame_interval == 0 or ticks_done == args.ticks):
            recorder.record_frame(state)

        if int(last_metrics["pop"]) == 0 if last_metrics else False:
            print(f"[evo-lab] Population went extinct at tick {ticks_done}; stopping early.")
            break

    elapsed = max(1e-6, time.perf_counter() - (t_sim_start or t_compile_start))
    tps = ticks_done / elapsed

    cic_result = None
    if args.run_cic:
        cic_result = evaluate_cic(state, params, shape, n_trials=128, horizon=10, rng_seed=args.seed)

    arena_data = None
    if (args.run_arena or args.run_cic) and int(np.sum(np.asarray(state.alive))) > 0:
        arena_data = run_arena_comparison(state_gen0, state, params, shape, n_agents=20, steps=120, rng_seed=args.seed)
        recorder.save_arena_compare(arena_data)

    recorder.save_checkpoint(state)
    recorder.finalize(cic_result=cic_result)

    if last_metrics is None:
        last_metrics = compute_metrics(state, chunk_stats, params, shape.world_size)

    print(
        f"[evo-lab] Done: exp={args.experiment} seed={args.seed} ticks={ticks_done} "
        f"({tps:.1f} ticks/s) pop={last_metrics['pop']} "
        f"energy_residual={last_metrics['energy_residual']:.6f} "
        f"rel_residual={last_metrics['rel_energy_residual']:.2e} "
        f"ashmans_d={last_metrics['ashmans_d']:.3f} "
        f"frac_predator={last_metrics['frac_predator']:.3f}"
    )
    if cic_result is not None:
        print(
            f"[evo-lab] CIC: valid={cic_result['valid']} n={cic_result['n_sampled']} "
            f"l2_c1={cic_result['cic_l2_c1']:.4f} bias_c1={cic_result['chemotaxis_bias_c1']:.4f} "
            f"(p={cic_result['p_bias_c1']:.4g}) | "
            f"l2_c2={cic_result['cic_l2_c2']:.4f} bias_c2={cic_result['chemotaxis_bias_c2']:.4f} "
            f"(p={cic_result['p_bias_c2']:.4g})"
        )
    if arena_data is not None:
        fg0 = arena_data["scenarios"]["forage"]["gen0"]["summary"]
        fg1 = arena_data["scenarios"]["forage"]["evolved"]["summary"]
        pl0 = arena_data["scenarios"]["plume"]["gen0"]["summary"]
        pl1 = arena_data["scenarios"]["plume"]["evolved"]["summary"]
        print(
            f"[evo-lab] Arena Forage: gen0_eaten={fg0['mean_food_eaten']:.2f} vs "
            f"evo_eaten={fg1['mean_food_eaten']:.2f} | "
            f"Plume delta_dist: gen0={pl0['delta_dist']:.2f} vs evo={pl1['delta_dist']:.2f}"
        )


if __name__ == "__main__":
    main()
