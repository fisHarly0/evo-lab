"""Generate publication figures for Cycle 28A/28B + Phase-5 research package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 200,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )


def make_fig1(c28a: dict, followup: dict, out_path: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    pairs = c28a["part2"]
    labels = [
        "full_low_gain vs full_raw",
        "full_normalized vs total_rms_matched",
        "deadzone_gate vs continuous_matched",
        "full_mutation_matched vs full_raw",
        "continuous_matched vs full_low_gain",
        "ortho_only vs blind",
    ]
    pair_keys = [
        "full_low_gain_vs_full_raw",
        "full_normalized_vs_full_total_rms_matched",
        "deadzone_gate_vs_continuous_gate_matched",
        "full_mutation_matched_vs_full_raw",
        "continuous_gate_matched_vs_full_low_gain",
        "ortho_only_vs_blind",
    ]
    pmap = {p["pair"]: p for p in pairs}
    y = np.arange(len(pair_keys))
    means = [pmap[k]["seed_level_mean_shA"] for k in pair_keys]
    colors = ["#2b6cb0" if m >= 0.5 else "#c53030" for m in means]

    ax1.axvline(0.5, color="#4a5568", ls="--", lw=1.2, label="0.50 parity")
    ax1.barh(y, means, height=0.52, color=colors, alpha=0.35, edgecolor=colors, linewidth=1.2)
    seed_colors = {"2201": "#1a202c", "2202": "#2f855a", "2203": "#b7791f"}
    seed_markers = {"2201": "o", "2202": "s", "2203": "^"}
    for i, k in enumerate(pair_keys):
        for sr in pmap[k]["seeds"]:
            s_str = str(sr["seed"])
            val = sr["seed_complete_pair_mean_shA"]
            ax1.scatter(val, i, color=seed_colors[s_str], marker=seed_markers[s_str], s=42, zorder=4,
                        label=f"s{s_str}" if i == 0 else None)
            nc = sr["pairs"][0].get("noclone_sensitivity")
            if nc is not None and nc.get("pair_mean_shA") is not None:
                ax1.scatter(nc["pair_mean_shA"], i - 0.16, color="#e53e3e", marker="D", s=26, zorder=5,
                            label="noclone (k<64)" if (i == 0 and s_str == "2201") else None)

    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.04, 1.08)
    ax1.set_xlabel("Final A share (complete mirrored pairs, 3000-tick arena)")
    ax1.set_title("A. Cycle 28A 20k Pilot: Primary Competitions (N=3 seeds)")
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: RMS trajectory ratio (full_normalized / full_total_rms_matched)
    rms_ts = followup["c28a_rms_separation_timeseries"]
    for s_str, col, mk in [("2201", "#2b6cb0", "o"), ("2202", "#2f855a", "s"), ("2203", "#d69e2e", "^")]:
        rows = rms_ts[s_str]
        ticks = [r["tick"] / 1000.0 for r in rows]
        rats = [r["ratio_ext_all"] for r in rows]
        ax2.plot(ticks, rats, color=col, marker=mk, ms=4, lw=1.6, label=f"Seed {s_str}")
    ax2.axhline(1.0, color="#4a5568", ls="--", lw=1.2, label="T0 matched (1.0)")
    ax2.set_xlabel("Evolutionary time (k ticks)")
    ax2.set_ylabel("ext_all RMS ratio (normalized / total_rms_matched)")
    ax2.set_title("B. Co-Evolving Sensory Gain Divergence Over 20k Ticks")
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2(c28b: dict, followup: dict, out_path: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    pc = c28b["part_c_blind_8arm"]
    frz = followup["constant_all_sensory_freeze_blind"]
    seeds = ["2201", "2202", "2203"]
    arm_specs = [
        ("real_u0_a0", "real (closed-loop)", "#2b6cb0"),
        ("constant_mean_e_u0_a0", "constant_mean_e", "#4299e1"),
        ("donor_replay_u0_a0", "donor_replay (e)", "#3182ce"),
        ("sign_inverted_e_u0_a0", "sign_inverted_e", "#805ad5"),
        ("speed_replay_u0_a0", "speed_replay", "#38a169"),
        ("delayed_e_u0_a0", "delayed_e (lag=20)", "#d69e2e"),
        ("FREEZE", "all_sensory_freeze", "#dd6b20"),
        ("memoryless_u0_a0", "memoryless (h=0)", "#c53030"),
    ]
    x = np.arange(len(arm_specs))
    means = []
    for ak, _, _ in arm_specs:
        if ak == "FREEZE":
            means.append(float(np.mean([frz[s]["graze"]["mean"] for s in seeds])))
        else:
            means.append(float(np.mean([pc["per_seed"][s]["forks_summary"]["agg_arms"][ak]["mean_cum_graze_per_founder"]["mean"] for s in seeds])))

    cols = [c for _, _, c in arm_specs]
    ax1.bar(x, means, width=0.58, color=cols, alpha=0.35, edgecolor=cols, linewidth=1.2)
    scols = {"2201": "#1a202c", "2202": "#2f855a", "2203": "#b7791f"}
    smks = {"2201": "o", "2202": "s", "2203": "^"}
    for i, (ak, _, _) in enumerate(arm_specs):
        for s in seeds:
            val = frz[s]["graze"]["mean"] if ak == "FREEZE" else pc["per_seed"][s]["forks_summary"]["agg_arms"][ak]["mean_cum_graze_per_founder"]["mean"]
            ax1.scatter(i, val, color=scols[s], marker=smks[s], s=38, zorder=4, label=f"s{s}" if i == 0 else None)

    ax1.set_xticks(x, [lbl for _, lbl, _ in arm_specs], rotation=28, ha="right", fontsize=8.2)
    ax1.set_ylabel("mean_cum_graze_per_founder (W=500, N0=64)")
    ax1.set_title("A. Cycle 28B blind Interventions: Freeze Matches Real; h=0 Collapses")
    ax1.legend(loc="lower left", fontsize=8)

    # Panel B: Survival vs Births shift relative to real (excluding memoryless so nuance is visible)
    sub_specs = arm_specs[1:-1]
    x2 = np.arange(len(sub_specs))
    d_surv = []
    d_brt = []
    for ak, _, _ in sub_specs:
        sv, bv = [], []
        for s in seeds:
            r_agg = pc["per_seed"][s]["forks_summary"]["agg_arms"]["real_u0_a0"]
            if ak == "FREEZE":
                sv.append((frz[s]["survival"]["mean"] - r_agg["survival_frac_W"]["mean"]) * 100.0)
                bv.append(frz[s]["births"]["mean"] - r_agg["births_per_founder"]["mean"])
            else:
                a_agg = pc["per_seed"][s]["forks_summary"]["agg_arms"][ak]
                sv.append((a_agg["survival_frac_W"]["mean"] - r_agg["survival_frac_W"]["mean"]) * 100.0)
                bv.append(a_agg["births_per_founder"]["mean"] - r_agg["births_per_founder"]["mean"])
        d_surv.append(float(np.mean(sv)))
        d_brt.append(float(np.mean(bv)))

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    w = 0.34
    b1 = ax2.bar(x2 - w / 2, d_surv, width=w, color="#2b6cb0", alpha=0.65, label="Δ Founder survival (% pts)")
    b2 = ax2_r.bar(x2 + w / 2, d_brt, width=w, color="#d69e2e", alpha=0.75, label="Δ Births / founder")
    ax2.axhline(0.0, color="#4a5568", lw=1.0, ls="--")
    ax2.set_xticks(x2, [lbl for _, lbl, _ in sub_specs], rotation=28, ha="right", fontsize=8.2)
    ax2.set_ylabel("Δ Survival at W=500 (% pts, vs real)", color="#2b6cb0")
    ax2_r.set_ylabel("Δ Births per founder (vs real)", color="#b7791f")
    ax2.set_title("B. Secondary Life-History Coupling Masked by Flat Grazing Totals")
    lines = [b1, b2]
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_fig3(c28b: dict, out_path: Path) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    seeds = ["2201", "2202", "2203"]
    scols = {"2201": "#1a202c", "2202": "#2f855a", "2203": "#b7791f"}
    smks = {"2201": "o", "2202": "s", "2203": "^"}

    # Panel A: Same-brain 2x2 cross-factorial (real - donor_replay)
    groups = [
        ("ortho_only\n(ext visible)", [c28b["part_d_cross_factorial"]["ortho_only"]["per_seed"][s]["two_by_two"]["delta_visible"]["mean"] for s in seeds]),
        ("ortho_only\n(obs[0] masked)", [c28b["part_d_cross_factorial"]["ortho_only"]["per_seed"][s]["two_by_two"]["delta_masked"]["mean"] for s in seeds]),
        ("full_normalized\n(ext visible)", [c28b["part_d_cross_factorial"]["full_normalized"]["per_seed"][s]["delta_visible"]["mean"] for s in seeds]),
        ("full_normalized\n(all ext masked)", [c28b["part_d_cross_factorial"]["full_normalized"]["per_seed"][s]["delta_all_ext_masked"]["mean"] for s in seeds]),
        ("deadzone_gate\n(ext visible)", [c28b["part_d_cross_factorial"]["deadzone_gate"]["per_seed"][s]["delta_visible"]["abs_diff"] for s in seeds]),
        ("deadzone_gate\n(all ext masked)", [c28b["part_d_cross_factorial"]["deadzone_gate"]["per_seed"][s]["delta_all_ext_masked"]["abs_diff"] for s in seeds]),
    ]
    x1 = np.arange(len(groups))
    m1 = [float(np.mean(v)) for _, v in groups]
    c1 = ["#2b6cb0" if idx % 2 == 0 else "#c53030" for idx in range(len(groups))]
    ax1.axhline(0.0, color="#4a5568", ls="--", lw=1.1)
    ax1.bar(x1, m1, width=0.52, color=c1, alpha=0.35, edgecolor=c1, linewidth=1.2)
    for i, (_, vals) in enumerate(groups):
        for s_idx, s in enumerate(seeds):
            ax1.scatter(i, vals[s_idx], color=scols[s], marker=smks[s], s=38, zorder=4, label=f"s{s}" if i == 0 else None)
    ax1.set_xticks(x1, [g[0] for g in groups], rotation=22, ha="right", fontsize=8.0)
    ax1.set_ylabel("Δ Graze (real − donor_replay per founder)")
    ax1.set_title("A. Same-Brain 2×2 External Masking vs Interoceptive Δ")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel B: Counterexample comparison (Patchy vs Drift=1000 vs Flat Uniform World + PosCtrl)
    pe = c28b["part_e_counterexamples"]
    pc = c28b["part_c_blind_8arm"]
    world_groups = [
        ("blind\nPatchy (drift=2k)", [pc["per_seed"][s]["contrasts"]["real_minus_donor_replay"]["rel_pct_of_b"] for s in seeds]),
        ("blind\nFast Drift (1k)", [pe["drift1000_blind"]["per_seed"][s]["real_minus_donor_replay"]["rel_pct_of_b"] for s in seeds]),
        ("blind\nFlat Uniform", [pe["flat_blind"]["per_seed"][s]["real_minus_donor_replay"]["rel_pct_of_b"] for s in seeds]),
        ("ortho (masked)\nPatchy", [c28b["part_d_cross_factorial"]["ortho_only"]["per_seed"][s]["two_by_two"]["delta_masked"]["rel_pct"] for s in seeds]),
        ("ortho (masked)\nFlat Uniform", [pe["flat_ortho_2x2"]["per_seed"][s]["two_by_two"]["delta_masked"]["rel_pct"] for s in seeds]),
    ]
    x2 = np.arange(len(world_groups))
    m2 = [float(np.mean(v)) for _, v in world_groups]
    c2 = ["#2b6cb0", "#38a169", "#c53030", "#2b6cb0", "#c53030"]
    ax2.axhspan(-5.0, 5.0, color="#cbd5e0", alpha=0.35, label="Pre-registered ±5% MME band")
    ax2.axhline(0.0, color="#4a5568", ls="--", lw=1.1)
    ax2.bar(x2, m2, width=0.52, color=c2, alpha=0.40, edgecolor=c2, linewidth=1.2)
    for i, (_, vals) in enumerate(world_groups):
        for s_idx, s in enumerate(seeds):
            ax2.scatter(i, vals[s_idx], color=scols[s], marker=smks[s], s=38, zorder=4)
    ax2.set_xticks(x2, [g[0] for g in world_groups], rotation=20, ha="right", fontsize=8.0)
    ax2.set_ylabel("Relative Δ Graze: (real − replay) / replay (%)")
    ax2.set_title("B. Phase-5 Counterexamples: All Means Inside ±5% MME; Flat Reverses Sign")
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Render Cycle 28A/28B research figures.")
    p.add_argument("--c28a-json", type=Path, required=True)
    p.add_argument("--c28b-json", type=Path, required=True)
    p.add_argument("--followup-json", type=Path, required=True)
    p.add_argument("--fig-dir", type=Path, required=True)
    args = p.parse_args()

    c28a = json.loads(args.c28a_json.read_text(encoding="utf-8"))
    c28b = json.loads(args.c28b_json.read_text(encoding="utf-8"))
    followup = json.loads(args.followup_json.read_text(encoding="utf-8"))

    make_fig1(c28a, followup, args.fig_dir / "fig1_c28a_20k_pilot.png")
    make_fig2(c28b, followup, args.fig_dir / "fig2_c28b_blind_causal_arms.png")
    make_fig3(c28b, args.fig_dir / "fig3_c28b_2x2_and_counterexamples.png")
    print("Generated 3 figures in", str(args.fig_dir))


if __name__ == "__main__":
    main()
