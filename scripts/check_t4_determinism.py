"""Independent same-environment determinism check (seed 2201 deadzone vs continuous gate)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.experiment_utils import calibrate_obs_group_scales, compute_state_rel_energy_residual
from evo_lab.sim.config import WorldShape, make_preset
from evo_lab.sim.state import WorldState
from evo_lab.sim.world import compute_total_energy, init_world, run_chunk
from scripts.run_cycle28a import build_cycle28a_conditions


def _field_to_numpy(state: WorldState, fname: str) -> np.ndarray:
    val = getattr(state, fname)
    if fname == "rng_key" and hasattr(jax.random, "key_data") and not jnp.issubdtype(val.dtype, jnp.integer):
        val = jax.random.key_data(val)
    return np.asarray(val)


def state_snapshot(st: WorldState, params: Any) -> dict[str, Any]:
    """Compute complete SHA-256 over ALL WorldState fields (name, shape, dtype, bytes)."""
    h = hashlib.sha256()
    field_digests: dict[str, str] = {}
    for fname in st._fields:
        arr = _field_to_numpy(st, fname)
        header = f"{fname}:{arr.dtype.str}:{tuple(int(x) for x in arr.shape)}:".encode("utf-8")
        raw = arr.tobytes()
        h.update(header)
        h.update(raw)
        fh = hashlib.sha256()
        fh.update(header)
        fh.update(raw)
        field_digests[fname] = fh.hexdigest()[:12]
    return {
        "tick": int(st.tick),
        "pop": int(np.sum(np.asarray(st.alive, dtype=bool))),
        "total_energy": float(compute_total_energy(st, params)),
        "rel_energy_residual": float(compute_state_rel_energy_residual(st, params)),
        "state_sha256": h.hexdigest()[:16],
        "field_digests": field_digests,
    }


def diff_snapshots(s0: dict[str, Any], s1: dict[str, Any]) -> list[str]:
    """Return sorted list of differing WorldState field names between two snapshots."""
    fd0 = s0.get("field_digests", {})
    fd1 = s1.get("field_digests", {})
    return [k for k in fd0 if fd0[k] != fd1.get(k)]


def run_determinism_check(quick: bool = False) -> dict[str, Any]:
    """Run deadzone_gate and continuous_gate_matched twice at seed 2201 and assert complete parity."""
    if quick:
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks = 20
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks = 500

    pb = make_preset("exp1a")._replace(
        basal_cost_coeff=0.004,
        move_cost_coeff=0.25,
        oasis_drift_period=2000.0,
        desert_zero_clamp=0.0,
        oasis_desert_floor=0.0,
        oasis_sharpness=6.0,
        resource_carrying_cap=18.0,
        sensor_dist_add=14.0,
    )
    calib = calibrate_obs_group_scales(
        shape, pb, calib_seeds=(82001, 82002, 82003, 82004, 82005), init_pop=init_pop, target_group_rms=0.15
    )
    cond_map = dict(build_cycle28a_conditions(pb, calib))

    results: dict[str, Any] = {}
    all_ok = True
    for cname in ("deadzone_gate", "continuous_gate_matched"):
        cp = cond_map[cname]
        runs: list[dict[str, Any]] = []
        for _rep in range(2):
            st0 = init_world(shape, cp, seed=2201, init_pop=init_pop)
            s0 = state_snapshot(st0, cp)
            st1, _ = run_chunk(st0, cp, shape, 1)
            s1 = state_snapshot(st1, cp)
            stf, _ = run_chunk(st1, cp, shape, ticks - 1) if ticks > 1 else (st1, None)
            sf = state_snapshot(stf, cp)
            runs.append({"t0": s0, "t1": s1, "final": sf})

        match = runs[0] == runs[1]
        earliest_div_tick: int | None = None
        div_fields: list[str] = []
        if not match:
            for cp_name, ck_tick in (("t0", 0), ("t1", 1), ("final", ticks)):
                if runs[0][cp_name] != runs[1][cp_name]:
                    earliest_div_tick = ck_tick
                    div_fields = diff_snapshots(runs[0][cp_name], runs[1][cp_name])
                    break
            # Bisect [1, ticks] if T0 and T1 matched cleanly
            if earliest_div_tick == ticks and ticks > 1:
                lo, hi = 1, ticks
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    a0, _ = run_chunk(init_world(shape, cp, seed=2201, init_pop=init_pop), cp, shape, mid)
                    a1, _ = run_chunk(init_world(shape, cp, seed=2201, init_pop=init_pop), cp, shape, mid)
                    sa0 = state_snapshot(a0, cp)
                    sa1 = state_snapshot(a1, cp)
                    if sa0 != sa1:
                        hi = mid
                        div_fields = diff_snapshots(sa0, sa1)
                    else:
                        lo = mid
                earliest_div_tick = hi

        all_ok = all_ok and match
        results[cname] = {
            "determinism_ok": match,
            "earliest_divergent_tick": earliest_div_tick,
            "divergent_fields": div_fields,
            "run0": runs[0],
            "run1": runs[1],
        }

    return {"quick": quick, "ticks": ticks, "determinism_ok": all_ok, "conditions": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify same-environment determinism on seed 2201.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = run_determinism_check(quick=args.quick)
    text = json.dumps(out, separators=(",", ":"), allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    if not out["determinism_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
