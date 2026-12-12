"""Cycle 29 experiment runner [ARC B FROZEN / P0.2-HARDENED PENDING DIRECTION-1 COMPLETION]."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evo_lab.analysis.experiment_utils import get_code_digest, get_git_sha
from evo_lab.analysis.tox_eval import run_or_load_tox_seed
from evo_lab.sim.config import WorldShape, make_preset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cycle 29 chemical defense / toxin calibration pilot.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/c29_ckpt"))
    parser.add_argument("--summary-out", type=Path, default=Path("/content/c29_summary.json"))
    parser.add_argument("--quick", action="store_true", help="Fast CPU smoke test configuration.")
    args = parser.parse_args()

    protocol = "cycle29_quick" if args.quick else "cycle29_full"
    git_sha = get_git_sha(ROOT)
    code_digest = get_code_digest(ROOT, extra_paths=[Path(__file__)])

    if args.quick:
        shape = WorldShape(max_agents=32, grid_size=16, world_size=128.0)
        init_pop = 24
        ticks, chunk = 40, 20
        seeds = [2001]
        max_preds = 16
    else:
        shape = WorldShape(max_agents=1024, grid_size=64, world_size=256.0)
        init_pop = 128
        ticks, chunk = 50000, 1000
        seeds = [2001, 2002, 2003]
        max_preds = 128

    base_tox = make_preset("exp1a")._replace(
        evolve_toxin=1,
        init_toxin=0.1,
        mutation_std_toxin=0.06,
    )
    conds = [
        ("tox_mild", base_tox._replace(toxin_cost_coeff=0.008, toxin_damage_coeff=1.2)),
        ("tox_strong", base_tox._replace(toxin_cost_coeff=0.015, toxin_damage_coeff=2.5)),
        (
            "tox_strong_hueblind",
            base_tox._replace(toxin_cost_coeff=0.015, toxin_damage_coeff=2.5, hue_sense_scale=0.0),
        ),
        (
            "tox_strong_blind",
            base_tox._replace(toxin_cost_coeff=0.015, toxin_damage_coeff=2.5, sensor_blind=1),
        ),
    ]

    results: list[dict[str, Any]] = []
    max_rr_all = 0.0
    all_invariants_ok = True

    for cname, cparams in conds:
        s_rows = []
        for s in seeds:
            _, seed_row = run_or_load_tox_seed(
                cname, cparams, shape, s, init_pop, ticks, chunk, protocol, git_sha, code_digest, args.out_dir, max_preds
            )
            max_rr_all = max(max_rr_all, float(seed_row["max_rr"]))
            all_invariants_ok = all_invariants_ok and bool(seed_row["invariants_ok"])
            s_rows.append(seed_row)

        valid_rows = [r for r in s_rows if r["invariants_ok"]]

        def _mean_valid_non_null(key: str) -> float | None:
            vals = [r[key] for r in valid_rows if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        pooled = {
            "n_valid_seeds": len(valid_rows),
            "pop": _mean_valid_non_null("pop"),
            "n_grz": _mean_valid_non_null("n_grz"),
            "n_prd": _mean_valid_non_null("n_prd"),
            "grz_toxin_mean": _mean_valid_non_null("grz_toxin_mean"),
            "grz_toxin_std": _mean_valid_non_null("grz_toxin_std"),
            "frac_palatable": _mean_valid_non_null("frac_palatable"),
            "frac_toxic": _mean_valid_non_null("frac_toxic"),
            "hue_toxin_corr": _mean_valid_non_null("hue_toxin_corr"),
            "neu_toxin_corr": _mean_valid_non_null("neu_toxin_corr"),
            "d_hue_tox_pal": _mean_valid_non_null("d_hue_tox_pal"),
            "d_neu_tox_pal": _mean_valid_non_null("d_neu_tox_pal"),
        }
        results.append({"cond": cname, "pooled": pooled, "seeds": s_rows})

    out = {
        "protocol": protocol,
        "git_sha": git_sha,
        "code_digest": code_digest,
        "devices": [str(d) for d in jax.devices()],
        "invariants_ok": all_invariants_ok,
        "max_abs_rel_res": max_rr_all,
        "conditions": results,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
