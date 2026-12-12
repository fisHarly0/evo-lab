"""One-command verification, raw-data recomputation, figure generation, and manifest builder.

Verifies SHA-256 digests of raw Cycle 28A pilot, Cycle 28B causal interventions,
and Phase-5 follow-up files, independently recomputes every headline statistic
from per-duel / per-fork raw records, generates 3 publication figures, and writes
a reproducible SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK_PARENT = ROOT.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_plot_python() -> str | None:
    try:
        import matplotlib  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    candidates = [
        Path(r"D:\anaconda\python.exe"),
        Path(r"D:\anaconda3\python.exe"),
    ]
    w_py = shutil.which("python")
    if w_py:
        candidates.append(Path(w_py))
    for cand in candidates:
        if cand.is_file():
            chk = subprocess.run(
                [str(cand), "-c", "import matplotlib"],
                capture_output=True,
                text=True,
            )
            if chk.returncode == 0:
                return str(cand)
    return None


def verify_and_recompute_c28a(pilot_dir: Path) -> dict[str, Any]:
    c28a_path = pilot_dir / "c28a_v3_pilot.json"
    det_path = pilot_dir / "determinism.json"
    rt_path = pilot_dir / "runtime.json"
    c28a = json.loads(c28a_path.read_text(encoding="utf-8"))
    det = json.loads(det_path.read_text(encoding="utf-8"))
    rt = json.loads(rt_path.read_text(encoding="utf-8"))

    assert rt["summary_sha256"] == sha256_file(c28a_path), "c28a_v3_pilot.json SHA256 mismatch vs runtime.json"
    assert det["determinism_ok"] is True, "T4 determinism check did not pass"
    assert c28a["invariants_ok"] is True and c28a["all_noclone_invariants_ok"] is True

    recomputed_part2: list[dict[str, Any]] = []
    n_noclone_pairs = 0
    for comp in c28a["part2"]:
        seed_means = []
        for sr in comp["seeds"]:
            complete_means = []
            for pe in sr["pairs"]:
                assert pe["pair_status"] == "complete_pair"
                fwd_sh = pe["fwd"]["nA"] / (pe["fwd"]["nA"] + pe["fwd"]["nB"])
                rev_sh = pe["rev"]["nA"] / (pe["rev"]["nA"] + pe["rev"]["nB"])
                assert abs(fwd_sh - pe["fwd"]["shA"]) < 1e-12
                assert abs(rev_sh - pe["rev"]["shA"]) < 1e-12
                pair_m = 0.5 * (fwd_sh + rev_sh)
                assert abs(pair_m - pe["pair_mean_shA"]) < 1e-12
                complete_means.append(pair_m)
                if pe.get("noclone_sensitivity") is not None:
                    n_noclone_pairs += 1
            sm = float(np.mean(complete_means))
            assert abs(sm - sr["seed_complete_pair_mean_shA"]) < 1e-12
            seed_means.append(sm)
        gm = float(np.mean(seed_means))
        assert abs(gm - comp["seed_level_mean_shA"]) < 1e-12
        recomputed_part2.append(
            {
                "pair": comp["pair"],
                "seed_means": [round(x, 4) for x in seed_means],
                "mean": round(gm, 4),
            }
        )

    gpu_steps = {
        "determinism_probe_steps": 2 * 2 * int(det["ticks"]),
        "part1_train_steps": sum(int(sr["completed_ticks"]) for p in c28a["part1"] for sr in p["seeds"]),
        "part2_primary_duel_steps": sum(2 * 3000 for comp in c28a["part2"] for sr in comp["seeds"] for _ in sr["pairs"]),
        "part2_noclone_duel_steps": n_noclone_pairs * 2 * 3000,
    }
    gpu_steps["total_t4_world_steps"] = sum(gpu_steps.values())
    return {
        "c28a_sha256": sha256_file(c28a_path),
        "det_sha256": sha256_file(det_path),
        "runtime_sha256": sha256_file(rt_path),
        "max_abs_rel_res": float(c28a["max_abs_rel_res"]),
        "part2_recomputed": recomputed_part2,
        "gpu_steps": gpu_steps,
        "t4_wall_sec": float(rt["wall_seconds"]),
    }


def verify_and_recompute_c28b(c28b_path: Path, followup_path: Path) -> dict[str, Any]:
    c28b = json.loads(c28b_path.read_text(encoding="utf-8"))
    fup = json.loads(followup_path.read_text(encoding="utf-8"))
    assert len(c28b["failure_ledger"]) == 0, f"28B failure ledger non-empty: {c28b['failure_ledger']}"
    assert c28b["part_b_controls"]["negative_zero_win21"]["max_abs_diff_graze"] < 1e-6

    seeds = [str(s) for s in c28b["config"]["seeds"]]

    # Recompute blind 8-arm real - replay, sign_inv, memoryless directly from per-fork raw arm dicts
    blind_recomp: dict[str, list[float]] = {
        "real_minus_donor_replay": [],
        "real_minus_sign_inverted": [],
        "real_minus_memoryless": [],
        "flat_real_minus_replay": [],
        "freeze_minus_real": [],
    }
    for s in seeds:
        forks = c28b["part_c_blind_8arm"]["per_seed"][s]["forks_summary"]["forks"]
        for fr in forks:
            for ak, aval in fr["arms"].items():
                assert aval["invariants_ok"] is True and aval["slot_saturated"] is False
                assert aval["abs_rel_residual"] < 1e-4

        d_rep = float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks]))
        d_inv = float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["sign_inverted_e_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks]))
        d_mem = float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["memoryless_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks]))
        assert abs(d_rep - c28b["part_c_blind_8arm"]["per_seed"][s]["contrasts"]["real_minus_donor_replay"]["abs_diff"]) < 1e-10
        assert abs(d_inv - c28b["part_c_blind_8arm"]["per_seed"][s]["contrasts"]["real_minus_sign_inverted"]["abs_diff"]) < 1e-10
        assert abs(d_mem - c28b["part_c_blind_8arm"]["per_seed"][s]["contrasts"]["real_minus_memoryless"]["abs_diff"]) < 1e-10
        blind_recomp["real_minus_donor_replay"].append(d_rep)
        blind_recomp["real_minus_sign_inverted"].append(d_inv)
        blind_recomp["real_minus_memoryless"].append(d_mem)

        fforks = c28b["part_e_counterexamples"]["flat_blind"]["per_seed"][s]["forks_summary"]["forks"]
        d_flat = float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"] for fr in fforks]))
        assert abs(d_flat - c28b["part_e_counterexamples"]["flat_blind"]["per_seed"][s]["real_minus_donor_replay"]["abs_diff"]) < 1e-10
        blind_recomp["flat_real_minus_replay"].append(d_flat)

        real_mean = float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] for fr in forks]))
        frz_mean = float(fup["constant_all_sensory_freeze_blind"][s]["graze"]["mean"])
        blind_recomp["freeze_minus_real"].append(frz_mean - real_mean)

    # Recompute ortho_only 2x2 directly from per-fork raw dicts
    ortho_sub = []
    for s in seeds:
        oforks = c28b["part_d_cross_factorial"]["ortho_only"]["per_seed"][s]["forks_summary"]["forks"]
        dv = float(np.mean([fr["arms"]["real_u0_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u0_a0"]["mean_cum_graze_per_founder"] for fr in oforks]))
        dm = float(np.mean([fr["arms"]["real_u1_a0"]["mean_cum_graze_per_founder"] - fr["arms"]["donor_replay_u1_a0"]["mean_cum_graze_per_founder"] for fr in oforks]))
        tbt = c28b["part_d_cross_factorial"]["ortho_only"]["per_seed"][s]["two_by_two"]
        assert abs(dv - tbt["delta_visible"]["mean"]) < 1e-10
        assert abs(dm - tbt["delta_masked"]["mean"]) < 1e-10
        assert abs((dm - dv) - tbt["substitution_interaction_masked_minus_visible"]["mean"]) < 1e-10
        ortho_sub.append(dm - dv)

    return {
        "c28b_sha256": sha256_file(c28b_path),
        "followup_sha256": sha256_file(followup_path),
        "c28b_wall_sec": float(c28b["timing_sec"]["total"]),
        "followup_wall_sec": float(fup["timing_sec"]),
        "recomputed_means": {k: round(float(np.mean(v)), 4) for k, v in blind_recomp.items()},
        "recomputed_per_seed": {k: [round(x, 4) for x in v] for k, v in blind_recomp.items()},
        "ortho_sub_interaction_mean": round(float(np.mean(ortho_sub)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute & verify all Cycle 28A/28B/Phase-5 findings and figures.")
    parser.add_argument("--pilot-dir", type=Path, default=WORK_PARENT / "c28a_v3_pilot")
    parser.add_argument("--c28b-json", type=Path, default=WORK_PARENT / "c28b_results" / "c28b_20k_results.json")
    parser.add_argument("--followup-json", type=Path, default=WORK_PARENT / "c28b_results" / "c28b_phase5_followup.json")
    parser.add_argument("--pkg-dir", type=Path, default=WORK_PARENT / "c28_research_package")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    res_28a = verify_and_recompute_c28a(args.pilot_dir)
    res_28b = verify_and_recompute_c28b(args.c28b_json, args.followup_json)

    fig_hashes: dict[str, str] = {}
    if not args.no_plots:
        fig_dir = args.pkg_dir / "figures"
        plot_py = _find_plot_python()
        if plot_py is None:
            raise RuntimeError("No Python interpreter with matplotlib found; pass --no-plots to skip figure rendering.")
        plot_script = ROOT / "scripts" / "_plot_c28_figures.py"
        subprocess.run(
            [
                plot_py,
                str(plot_script),
                "--c28a-json",
                str(args.pilot_dir / "c28a_v3_pilot.json"),
                "--c28b-json",
                str(args.c28b_json),
                "--followup-json",
                str(args.followup_json),
                "--fig-dir",
                str(fig_dir),
            ],
            check=True,
        )
        for fn in ("fig1_c28a_20k_pilot.png", "fig2_c28b_blind_causal_arms.png", "fig3_c28b_2x2_and_counterexamples.png"):
            fpath = fig_dir / fn
            assert fpath.is_file() and fpath.stat().st_size > 20000, f"Invalid figure {fpath}"
            fig_hashes[fn] = sha256_file(fpath)

    manifest = {
        "raw_artifacts": {
            "c28a_v3_pilot.json": {"sha256": res_28a["c28a_sha256"], "bytes": (args.pilot_dir / "c28a_v3_pilot.json").stat().st_size},
            "determinism.json": {"sha256": res_28a["det_sha256"], "bytes": (args.pilot_dir / "determinism.json").stat().st_size},
            "runtime.json": {"sha256": res_28a["runtime_sha256"], "bytes": (args.pilot_dir / "runtime.json").stat().st_size},
            "c28b_20k_results.json": {"sha256": res_28b["c28b_sha256"], "bytes": args.c28b_json.stat().st_size},
            "c28b_phase5_followup.json": {"sha256": res_28b["followup_sha256"], "bytes": args.followup_json.stat().st_size},
        },
        "figures_sha256": fig_hashes,
        "verified_summary": {"c28a": res_28a, "c28b": res_28b},
    }
    args.pkg_dir.mkdir(parents=True, exist_ok=True)
    mpath = args.pkg_dir / "manifest_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest["verified_summary"], indent=2))


if __name__ == "__main__":
    main()
