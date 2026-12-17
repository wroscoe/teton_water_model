#!/home/dev/.venv/bin/python
"""Render the Tufte warm-paper M8a vs. M9 vs. M10 Scientific Evaluation Report.

Reads /hd2/cache/powjh-water-map/eval_runs/m10_eval/m10_3way_metrics.json and writes:
  - /hd2/cache/powjh-water-map/eval_runs/m10_eval/index.html
  - /hd2/cache/powjh-water-map/eval_runs/m10_eval/assets/fig1_water_balance_ss_vs_monthly.png
  - /hd2/cache/powjh-water-map/eval_runs/m10_eval/assets/fig2_jac_sir2025_ogc_hydrographs_and_azimuth.png
  - /hd2/cache/powjh-water-map/eval_runs/m10_eval/assets/fig3_kelly_and_gv_seepage_profile.png
  - /hd2/cache/powjh-water-map/eval_runs/m10_eval/assets/fig4_fish_creek_virgin_seepage_and_nitrate.png
  - /hd2/cache/powjh-water-map/eval_runs/m10_eval/assets/fig5_tier_a_vs_tier_b_summary.png

Served automatically at http://homegpu:8141/m10_eval/ (and http://127.0.0.1:8141/m10_eval/).
Zero PII, zero emojis, zero host-path leaks, primary-source citations on every benchmark.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_METRICS_JSON = Path("/hd2/cache/powjh-water-map/eval_runs/m10_eval/m10_3way_metrics.json")
DEFAULT_OUT_DIR = Path("/hd2/cache/powjh-water-map/eval_runs/m10_eval")

# Tufte warm-paper editorial palette (AGENTS.md)
C_PAPER = "#f7f6f2"
C_SURFACE = "#fbfaf7"
C_INK = "#1f1d1a"
C_MUTED = "#5c574f"
C_RULE = "#d8d1c4"
C_RIVER = "#2c5d7c"   # M10 primary
C_TERRA = "#a84a28"   # M9 / regression highlight
C_MOSS = "#4a6b53"    # positive / win
C_AMBER = "#9e6b24"   # partial / warning
C_M8A = "#8d969c"     # M8a baseline neutral slate

FORBIDDEN_SURNAMES_RE = re.compile(
    r"\b(fehrenback|schwab|kellet|piper|sayers|studley|ablondi|harmon|stockdale|carr|beesley|larson)\b",
    re.IGNORECASE,
)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def setup_tufte_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": C_PAPER,
        "axes.facecolor": C_SURFACE,
        "axes.edgecolor": C_RULE,
        "axes.labelcolor": C_INK,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "text.color": C_INK,
        "grid.color": "#e5dfd3",
        "grid.linestyle": ":",
        "grid.linewidth": 0.7,
        "font.family": "sans-serif",
        "font.size": 8.8,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": C_SURFACE,
        "legend.edgecolor": C_RULE,
    })


def _fmt(v: Any, digits: int = 2, suffix: str = "", signed: bool = False) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (int, float)):
        f = float(v)
        if not math.isfinite(f):
            return "n/a"
        fmt = f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"
        return f"{fmt}{suffix}"
    return html.escape(str(v))


def _verdict_badge(v: str) -> str:
    cls_map = {
        "SUPPORTED": ("badge-ok", "Supported"),
        "PARTIALLY_SUPPORTED": ("badge-warn", "Partial"),
        "MODEL_BLIND_SPOT": ("badge-blind", "Blind Spot"),
        "REFUTED": ("badge-fail", "Refuted"),
    }
    cls, lbl = cls_map.get(v, ("badge-muted", v))
    return f'<span class="badge {cls}">{html.escape(lbl)}</span>'


# ---------------------------------------------------------------------------
# 5 High-DPI Tufte Figures
# ---------------------------------------------------------------------------
def plot_fig1_water_balance(wb: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), constrained_layout=True)

    # Panel A: SS vs 1979-2025 Transient Mean Recharge (cfs)
    ax = axes[0]
    models = ["M8a\n(Quarterly)", "M9\n(Monthly Dev)", "M10\n(First-Principles)"]
    ss_v = [wb["m8a"]["ss_rch_cfs"], wb["m9"]["ss_rch_cfs"], wb["m10"]["ss_rch_cfs"]]
    tr_v = [wb["m8a"]["transient_mean_rch_cfs"], wb["m9"]["transient_mean_rch_cfs"], wb["m10"]["transient_mean_rch_cfs"]]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, ss_v, width=w, color=C_M8A, label="Steady-State RCH (cfs)")
    tr_cols = [C_M8A, C_TERRA, C_RIVER]
    ax.bar(x + w / 2, tr_v, width=w, color=tr_cols, label="1979-2025 Transient Mean (cfs)")
    for i, (s, t) in enumerate(zip(ss_v, tr_v)):
        ratio = t / max(s, 1e-6)
        ax.text(i - w / 2, s + 6, f"{s:.1f}", ha="center", fontsize=7.8, color=C_MUTED)
        ax.text(i + w / 2, t + 6, f"{t:.1f}\n({ratio:.2f}x)", ha="center", fontsize=7.8, fontweight="bold", color=tr_cols[i])
    ax.axhspan(150, 230, color=C_MOSS, alpha=0.10, label="Physical PRISM+Canal target (150-230 cfs)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.4)
    ax.set_ylabel("Basin-Wide Recharge (cfs)")
    ax.set_ylim(0, 540)
    ax.grid(axis="y")
    ax.set_title("A. SS vs. Transient Recharge Conservation")
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel B: M10 Mass-Conserving Monthly SWB & Canal Curves (1979-2025 mean = 1.0)
    ax = axes[1]
    mos = np.arange(1, 13)
    mlbl = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    m10_val = wb["m10"].get("monthly_swb_weight_valley", [1.0] * 12)
    m10_mtn = wb["m10"].get("monthly_swb_weight_mountain", [1.0] * 12)
    m10_irr = wb["m10"].get("monthly_irrig_mult", [0.0] * 12)
    m9_irr = wb["m9"].get("monthly_irrig_mult", [0.0] * 12)
    ax.plot(mos, m10_val, "-o", color=C_RIVER, lw=2.0, ms=4.5, label="M10 Valley SWB Weight (mean=1.00)")
    ax.plot(mos, m10_mtn, "--s", color=C_MOSS, lw=1.7, ms=4.0, label="M10 Mountain SWB Weight (mean=1.00)")
    ax.plot(mos, m10_irr, "-^", color=C_AMBER, lw=1.8, ms=4.5, label="M10 Canal Irrig Weight (mean=0.383)")
    ax.plot(mos, m9_irr, ":x", color=C_TERRA, lw=1.8, ms=5.0, label="M9 Canal Irrig Mult (2.30x boosted, mean=0.882)")
    ax.axhline(1.0, color=C_RULE, lw=1.0, ls="--")
    ax.set_xticks(mos)
    ax.set_xticklabels(mlbl)
    ax.set_ylabel("Dimensionless Monthly Weight")
    ax.set_title("B. Monthly SWB & Canal Seasonal Forcing")
    ax.grid(True)
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel C: Solver Convergence & Mass-Balance Stability
    ax = axes[2]
    n_it = [wb["m8a"]["mean_newton_iters"], wb["m9"]["mean_newton_iters"], wb["m10"]["mean_newton_iters"]]
    mb_p = [wb["m8a"]["max_abs_inc_mb_pct"], wb["m9"]["max_abs_inc_mb_pct"], wb["m10"]["max_abs_inc_mb_pct"]]
    cols = [C_M8A, C_TERRA, C_RIVER]
    bars = ax.bar(x, n_it, width=0.52, color=cols)
    for i, (ni, mb) in enumerate(zip(n_it, mb_p)):
        ax.text(i, ni + 0.35, f"{ni:.2f} it/step\nmax|MB|={mb:.3f}%", ha="center", fontsize=7.6, fontweight="bold", color=cols[i])
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.4)
    ax.set_ylabel("Mean Newton Iterations per Step")
    ax.set_ylim(0, max(n_it) * 1.28)
    ax.grid(axis="y")
    ax.set_title("C. 696-Mo Solver Efficiency & Mass Balance")

    fig.savefig(out_png, dpi=170, facecolor=C_PAPER)
    plt.close(fig)


def plot_fig2_jac_sir2025_and_pfas(tier_a: dict[str, Any], tier_b: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), constrained_layout=True)

    jac = tier_a["jac_sir2025_5006_wy2016_2020"]
    jh3 = jac["hydrographs_jh2_jh3"]["JH-3"]

    def _to_dec_yr(dstr: str) -> float:
        y, m, d = [int(x) for x in dstr.split("-")]
        return y + (m - 1) / 12.0 + (d - 1) / 365.25

    # Panel A: JH-3 Virgin WY 2016-2020 Hydrograph
    ax = axes[0]
    obs_x = [_to_dec_yr(r["date"]) for r in jh3["obs"]]
    obs_y = [r["head_ft"] for r in jh3["obs"]]
    for mname, col, lbl, ls in [
        ("m8a", C_M8A, "M8a (Quarterly)", "--"),
        ("m9", C_TERRA, "M9 (Monthly Dev)", ":"),
        ("m10", C_RIVER, "M10 (First-Principles)", "-"),
    ]:
        xs = [_to_dec_yr(r["date"]) for r in jh3[mname] if r["head_ft"] is not None]
        ys = [r["head_ft"] for r in jh3[mname] if r["head_ft"] is not None]
        ax.plot(xs, ys, ls=ls, color=col, lw=1.8 if mname == "m10" else 1.4, label=lbl)
    ax.scatter(obs_x, obs_y, s=22, color=C_INK, zorder=5, label="SIR 2025-5006 Obs (Virgin)")
    ax.set_xlabel("Water Year (WY 2016-2020)")
    ax.set_ylabel("Groundwater Head (ft NAVD88)")
    ax.set_title("A. JAC Well JH-3 Virgin Holdout Hydrograph")
    ax.grid(True)
    ax.legend(fontsize=7.2, loc="lower left")

    # Panel B: 3-Point Flow Azimuth Vectors (SIR 2025-5006 Table 1.6, 48 events)
    ax = axes[1]
    jm = jac["models"]
    obs_az = jm["m10"]["az_obs_median_deg"]
    entries = [
        ("Obs (SIR 2025-5006)", obs_az, C_INK, 2.4, "-"),
        (f"M8a ({jm['m8a']['az_sim_median_deg']:.1f} deg)", jm["m8a"]["az_sim_median_deg"], C_M8A, 1.8, "--"),
        (f"M9 ({jm['m9']['az_sim_median_deg']:.1f} deg)", jm["m9"]["az_sim_median_deg"], C_TERRA, 1.8, ":"),
        (f"M10 ({jm['m10']['az_sim_median_deg']:.1f} deg)", jm["m10"]["az_sim_median_deg"], C_RIVER, 2.3, "-"),
    ]
    theta = np.linspace(0, 2 * np.pi, 180)
    ax.plot(np.cos(theta), np.sin(theta), color=C_RULE, lw=1.0)
    for ang_deg, lbl_c in [(0, "N"), (90, "E"), (180, "S"), (270, "W"), (225, "SW")]:
        rad = math.radians(90.0 - ang_deg)
        ax.plot([0, 0.95 * math.cos(rad)], [0, 0.95 * math.sin(rad)], color="#e7e1d5", lw=0.7)
        ax.text(1.09 * math.cos(rad), 1.09 * math.sin(rad), lbl_c, ha="center", va="center", fontsize=8, color=C_MUTED)
    for idx_e, (lbl, az, col, lw, ls) in enumerate(entries):
        rad = math.radians(90.0 - az)
        rlen = 0.92 - 0.05 * idx_e
        ax.annotate(
            "", xy=(rlen * math.cos(rad), rlen * math.sin(rad)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=col, lw=lw, ls=ls),
        )
        ax.plot([], [], color=col, lw=lw, ls=ls, label=lbl)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("B. JAC 3-Pt Flow Azimuth (WY 2016-2020)")
    ax.legend(fontsize=7.3, loc="upper right", bbox_to_anchor=(1.05, 1.0))

    # Panel C: JAC PFAS Holdout Factor RMSE (LOO-CV & 2-Anchor)
    ax = axes[2]
    tr = tier_b["transport_benchmarks"]
    cats = ["4-Well LOO-CV\nFactor RMSE", "2-Anchor Holdout\n(JH-2, JH-1.5D)"]
    v8 = [tr["pfas_loo_cv_factor_rmse"]["m8a"], tr["pfas_2anchor_factor_rmse"]["m8a"]]
    v9 = [tr["pfas_loo_cv_factor_rmse"]["m9"], tr["pfas_2anchor_factor_rmse"]["m9"]]
    v10 = [tr["pfas_loo_cv_factor_rmse"]["m10"], tr["pfas_2anchor_factor_rmse"]["m10"]]
    x = np.arange(2)
    w = 0.25
    ax.bar(x - w, v8, width=w, color=C_M8A, label="M8a")
    ax.bar(x, v9, width=w, color=C_TERRA, label="M9 (Zenith sill warp)")
    ax.bar(x + w, v10, width=w, color=C_RIVER, label="M10 (Un-warped SW)")
    for i in range(2):
        ax.text(i - w, v8[i] + 0.22, f"{v8[i]:.2f}x", ha="center", fontsize=7.6, color=C_MUTED)
        ax.text(i, v9[i] + 0.22, f"{v9[i]:.2f}x", ha="center", fontsize=7.6, color=C_TERRA)
        ax.text(i + w, v10[i] + 0.22, f"{v10[i]:.2f}x", ha="center", fontsize=7.8, fontweight="bold", color=C_RIVER)
    ax.axhline(1.0, color=C_MOSS, ls="--", lw=0.9, label="Perfect = 1.0x")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylabel("Multiplicative Factor RMSE (Lower = Better)")
    ax.set_ylim(0, max(max(v9), max(v10)) * 1.22)
    ax.grid(axis="y")
    ax.set_title("C. JAC PFAS Transport Recovery (M9 -> M10)")
    ax.legend(fontsize=7.3, loc="upper left")

    fig.savefig(out_png, dpi=170, facecolor=C_PAPER)
    plt.close(fig)


def plot_fig3_kelly_and_gv_seepage(tier_a: dict[str, Any], tier_b: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), constrained_layout=True)

    # Panel A: K-05 Gros Ventre 3-Regime Seepage (Gerber 2012)
    ax = axes[0]
    gv = tier_b["flow_holdouts"]["gv_3regime_seepage"]
    regimes = ["Upstream\nCanyon\n(Sites 1-2)", "Kelly-Zenith\nAlluvial Fan\n(Sites 3-7)", "Zenith\nSill\n(Sites 7-8)"]
    keys = ["upstream_canyon_cfs", "kelly_to_zenith_fan_cfs", "zenith_sill_cfs"]
    obs_v = [gv["obs_gerber2012"][k] for k in keys]
    v8 = [gv["m8a"][k] for k in keys]
    v9 = [gv["m9"][k] for k in keys]
    v10 = [gv["m10"][k] for k in keys]
    x = np.arange(3)
    w = 0.20
    ax.bar(x - 1.5 * w, obs_v, width=w, color=C_INK, label="Gerber (2012) Obs")
    ax.bar(x - 0.5 * w, v8, width=w, color=C_M8A, label="M8a")
    ax.bar(x + 0.5 * w, v9, width=w, color=C_TERRA, label="M9 (gv_canyon_mfr)")
    ax.bar(x + 1.5 * w, v10, width=w, color=C_RIVER, label="M10 (No canyon MFR)")
    ax.axhline(0.0, color=C_INK, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=8.0)
    ax.set_ylabel("Stream Discharge Change (cfs, +gain / -lose)")
    ax.set_ylim(-145, 70)
    ax.grid(axis="y")
    ax.set_title("A. Gros Ventre 3-Regime Seepage (Gerber 2012)")
    ax.legend(fontsize=7.0, loc="lower left")

    # Panel B: Tier A Virgin Ditch/Thaw-Corrected 2016-2026 Reach Balances (203 months)
    ax = axes[1]
    rb = tier_a["ditch_corrected_reach_balances_2016_2026"]["models"]
    cats = ["Gros Ventre\n2016-26\n(72 mo)", "Flat Creek\n2016-26\n(131 mo)", "Flat Creek\nWinter Nov-Mar"]
    r8 = [rb["m8a"]["gros_ventre"]["medae_cfs"], rb["m8a"]["flat_creek"]["medae_cfs"], rb["m8a"]["flat_creek"]["winter_medae_cfs"]]
    r9 = [rb["m9"]["gros_ventre"]["medae_cfs"], rb["m9"]["flat_creek"]["medae_cfs"], rb["m9"]["flat_creek"]["winter_medae_cfs"]]
    r10 = [rb["m10"]["gros_ventre"]["medae_cfs"], rb["m10"]["flat_creek"]["medae_cfs"], rb["m10"]["flat_creek"]["winter_medae_cfs"]]
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, r8, width=w, color=C_M8A, label="M8a")
    ax.bar(x, r9, width=w, color=C_TERRA, label="M9")
    ax.bar(x + w, r10, width=w, color=C_RIVER, label="M10")
    for i in range(3):
        ax.text(i - w, r8[i] + 3, f"{r8[i]:.0f}", ha="center", fontsize=7.4, color=C_MUTED)
        ax.text(i, r9[i] + 3, f"{r9[i]:.0f}", ha="center", fontsize=7.4, color=C_TERRA)
        ax.text(i + w, r10[i] + 3, f"{r10[i]:.0f}", ha="center", fontsize=7.6, fontweight="bold", color=C_RIVER)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Virgin Reach-Balance MedAE (cfs, Lower = Better)")
    ax.set_ylim(0, max(r9) * 1.18)
    ax.grid(axis="y")
    ax.set_title("B. Tier A Virgin Ditch/Thaw Reach Balances")
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel C: Kelly Terrace Head Anomaly Diagnostic (Proving Canyon-Mouth Inflow Need)
    ax = axes[2]
    ko = tier_b["flow_holdouts"]["kelly_outer6"]
    wells = ["TW1", "TW2", "NPS-BH-65", "KELLY-SCH-2", "KELLY-SCH-3"]
    e8 = [ko["m8a"]["per_well"][w]["err_ft"] for w in wells]
    e9 = [ko["m9"]["per_well"][w]["err_ft"] for w in wells]
    e10 = [ko["m10"]["per_well"][w]["err_ft"] for w in wells]
    y = np.arange(len(wells))
    h = 0.26
    ax.barh(y - h, e8, height=h, color=C_M8A, label="M8a (High-K Z1, -4.3 ft)")
    ax.barh(y, e9, height=h, color=C_AMBER, label="M9 (Z4 + 77 cfs MFR, +11.8 ft)")
    ax.barh(y + h, e10, height=h, color=C_TERRA, label="M10 (Z4 + 0 MFR, -122.9 ft)")
    ax.axvline(0.0, color=C_INK, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(wells, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Simulated - Observed Head Bias (ft NAVD88)")
    ax.set_xlim(-145, 35)
    ax.grid(axis="x")
    ax.set_title("C. Kelly Terrace Head Diagnostic (M10b Fix Target)")
    ax.legend(fontsize=7.0, loc="lower left")

    fig.savefig(out_png, dpi=170, facecolor=C_PAPER)
    plt.close(fig)


def plot_fig4_fish_creek_virgin(tier_a: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9), constrained_layout=True)

    fc = tier_a["fish_creek_lower_reaches_4_6_and_2006_fluxes"]
    # Panel A: SIR 2005-5133 6-Reach Aug 2004 Gains (R1-R3 Prior | R4-R6 Virgin)
    ax = axes[0]
    reaches = ["R1", "R2", "R3", "R4*", "R5*", "R6*"]
    prof8 = {r["reach_id"]: r for r in fc["all_6_reaches_profile"]["m8a"] if r["season"] == "aug"}
    prof9 = {r["reach_id"]: r for r in fc["all_6_reaches_profile"]["m9"] if r["season"] == "aug"}
    prof10 = {r["reach_id"]: r for r in fc["all_6_reaches_profile"]["m10"] if r["season"] == "aug"}
    rids = ["R1", "R2", "R3", "R4", "R5", "R6"]
    obs_g = [prof10[r]["obs_cfs"] for r in rids]
    g8 = [prof8[r]["sim_cfs"] for r in rids]
    g9 = [prof9[r]["sim_cfs"] for r in rids]
    g10 = [prof10[r]["sim_cfs"] for r in rids]
    x = np.arange(6)
    w = 0.20
    ax.axvspan(2.5, 5.5, color=C_RIVER, alpha=0.07, label="Tier A Virgin (*R4-R6)")
    ax.bar(x - 1.5 * w, obs_g, width=w, color=C_INK, label="SIR 2005-5133 Obs")
    ax.bar(x - 0.5 * w, g8, width=w, color=C_M8A, label="M8a")
    ax.bar(x + 0.5 * w, g9, width=w, color=C_TERRA, label="M9")
    ax.bar(x + 1.5 * w, g10, width=w, color=C_RIVER, label="M10")
    ax.axhline(0.0, color=C_INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(reaches, fontsize=8.3)
    ax.set_ylabel("Aug 2004 Reach GW Gain (cfs)")
    ax.grid(axis="y")
    ax.set_title("A. Fish Creek 6-Reach Seepage (Aug 2004)")
    ax.legend(fontsize=6.9, loc="upper right")

    # Panel B: SIR 2009-5160 WY 2006 Resor's Bridge Monthly Reversal (Virgin Holdout)
    ax = axes[1]
    ser = fc["resors_wilson_2006_series"]
    mos = [r["ym"][5:] for r in ser["obs_resors"]]
    xi = np.arange(len(mos))
    ax.plot(xi, [r["flux"] for r in ser["obs_resors"]], "-o", color=C_INK, lw=2.1, ms=5, label="SIR 2009-5160 Obs")
    ax.plot(xi, [r["sim"] for r in ser["m8a_resors"]], "--^", color=C_M8A, lw=1.4, ms=4, label="M8a (Quarterly)")
    ax.plot(xi, [r["sim"] for r in ser["m9_resors"]], ":s", color=C_TERRA, lw=1.5, ms=4, label="M9 (Monthly)")
    ax.plot(xi, [r["sim"] for r in ser["m10_resors"]], "-d", color=C_RIVER, lw=1.8, ms=4.5, label="M10 (Monthly)")
    ax.axhline(0.0, color=C_INK, lw=0.9, ls="-")
    ax.set_xticks(xi)
    ax.set_xticklabels(mos, fontsize=8.0)
    ax.set_xlabel("2006 Month (WY 2006 Virgin Holdout)")
    ax.set_ylabel("GW -> Stream Flux (m3/d/m; +gain/-lose)")
    ax.grid(True)
    ax.set_title("B. Resor's Bridge 2006 Flux Reversal (Virgin)")
    ax.legend(fontsize=7.1, loc="upper left")

    # Panel C: SIR 2013-5117 All 10 Shallow GW/Spring Nitrate Sites (2007-2011 Virgin Holdout)
    ax = axes[2]
    no3 = tier_a["fish_creek_sir2013_5117_gw_nitrate"]
    sites = no3["per_site"]
    slbl = [s["site_id"] for s in sites]
    sobs = [s["obs_med_mg_l"] for s in sites]
    s8 = [s["m8a"]["fc50_l1a"] for s in sites]
    s9 = [s["m9"]["fc50_l1a"] for s in sites]
    s10 = [s["m10"]["fc50_l1a"] for s in sites]
    y = np.arange(len(slbl))
    h = 0.21
    ax.barh(y - 1.5 * h, sobs, height=h, color=C_INK, label="SIR 2013-5117 Obs Med")
    ax.barh(y - 0.5 * h, s8, height=h, color=C_M8A, label=f"M8a (MedAE {no3['models']['m8a']['fc50_shallow_l1a']['medae_mg_l']:.3f})")
    ax.barh(y + 0.5 * h, s9, height=h, color=C_TERRA, label=f"M9 (MedAE {no3['models']['m9']['fc50_shallow_l1a']['medae_mg_l']:.3f})")
    ax.barh(y + 1.5 * h, s10, height=h, color=C_MOSS, label=f"M10 (MedAE {no3['models']['m10']['fc50_shallow_l1a']['medae_mg_l']:.3f})")
    ax.set_yticks(y)
    ax.set_yticklabels(slbl, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("2007-2011 Shallow GW Nitrate (mg/L as N)")
    ax.grid(axis="x")
    ax.set_title("C. SIR 2013-5117 10 GW/Spring NO3 (Virgin)")
    ax.legend(fontsize=6.9, loc="lower right")

    fig.savefig(out_png, dpi=170, facecolor=C_PAPER)
    plt.close(fig)


def plot_fig5_tier_a_vs_tier_b(tier_a: dict[str, Any], tier_b: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9), constrained_layout=True)

    # Panel A: Tier A Virgin Blind Holdouts (Normalized Error vs M8a = 1.0; Lower = Better)
    ax = axes[0]
    ja = tier_a["jac_sir2025_5006_wy2016_2020"]["models"]
    fa = tier_a["fish_creek_lower_reaches_4_6_and_2006_fluxes"]["models"]
    wa = tier_a["wrir95_4204_outer4km_wells"]["models"]
    na = tier_a["fish_creek_sir2013_5117_gw_nitrate"]["models"]
    ra = tier_a["ditch_corrected_reach_balances_2016_2026"]["models"]

    ta_labels = [
        "SIR 2025-5006\nJAC WL (n=315)",
        "SIR 2025-5006\n3-Pt Azimuth (48)",
        "SIR 2005-5133\nFish Ck R4-R6 (6)",
        "WRIR 95-4204\nouter_test (20)",
        "SIR 2013-5117\n10 GW NO3 (50m)",
        "Corrected GV\n2016-26 (72m)",
        "Corrected Flat\n2016-26 (131m)",
    ]
    raw8 = [
        ja["m8a"]["head_medae_ft"], ja["m8a"]["az_medae_deg"], fa["m8a"]["r46_mae_cfs"],
        wa["m8a"]["head_medae_ft"], na["m8a"]["fc50_shallow_l1a"]["medae_mg_l"],
        ra["m8a"]["gros_ventre"]["medae_cfs"], ra["m8a"]["flat_creek"]["medae_cfs"],
    ]
    raw9 = [
        ja["m9"]["head_medae_ft"], ja["m9"]["az_medae_deg"], fa["m9"]["r46_mae_cfs"],
        wa["m9"]["head_medae_ft"], na["m9"]["fc50_shallow_l1a"]["medae_mg_l"],
        ra["m9"]["gros_ventre"]["medae_cfs"], ra["m9"]["flat_creek"]["medae_cfs"],
    ]
    raw10 = [
        ja["m10"]["head_medae_ft"], ja["m10"]["az_medae_deg"], fa["m10"]["r46_mae_cfs"],
        wa["m10"]["head_medae_ft"], na["m10"]["fc50_shallow_l1a"]["medae_mg_l"],
        ra["m10"]["gros_ventre"]["medae_cfs"], ra["m10"]["flat_creek"]["medae_cfs"],
    ]
    n9 = [b / max(a, 1e-6) for a, b in zip(raw8, raw9)]
    n10 = [c / max(a, 1e-6) for a, c in zip(raw8, raw10)]
    y = np.arange(len(ta_labels))
    h = 0.34
    ax.axvline(1.0, color=C_M8A, lw=1.4, ls="--", label="M8a Baseline (=1.00)")
    ax.barh(y - h / 2, n9, height=h, color=C_TERRA, alpha=0.82, label="M9 / M8a (<1 = win)")
    c10 = [C_MOSS if v <= 1.0 else C_RIVER for v in n10]
    ax.barh(y + h / 2, n10, height=h, color=c10, label="M10 / M8a (green=beats M8a)")
    lbl_bbox = dict(boxstyle="round,pad=0.10", facecolor=C_SURFACE, edgecolor="none", alpha=0.88)
    for i, (v9, v10) in enumerate(zip(n9, n10)):
        ax.text(v9 + 0.04, i - h / 2, f"{v9:.2f}x", va="center", fontsize=7.2, color=C_TERRA, bbox=lbl_bbox, zorder=5)
        ax.text(v10 + 0.04, i + h / 2, f"{v10:.2f}x", va="center", fontsize=7.4, fontweight="bold", color=c10[i], bbox=lbl_bbox, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(ta_labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Error Ratio Relative to M8a (Lower = Better)")
    ax.set_xlim(0, max(max(n9), max(n10)) * 1.24)
    ax.grid(axis="x")
    ax.set_title("A. Tier A — Virgin Blind Holdouts (vs. M8a)")
    ax.legend(fontsize=6.9, loc="lower right")

    # Panel B: Tier B Development-Touched Regional Flow & Transport Holdouts
    ax = axes[1]
    fh = tier_b["flow_holdouts"]
    tr = tier_b["transport_benchmarks"]
    tb_labels = [
        "USGS outer 4km\n(ft, n=23)",
        "WSEO outer 4km\n(ft, n=639)",
        "WSEO post-2016\n(ft, n=287)",
        "WSGS 2023-26\n(ft, n=4)",
        "USGS OGC 25-26\n(ft, n=100)",
        "JAC PFAS LOO-CV\n(factor RMSE)",
        "SP NH3 WGF\n(factor RMSE)",
    ]
    b8 = [
        fh["usgs_outer_4km_medae_ft"]["m8a"], fh["wseo_outer_4km_medae_ft"]["m8a"],
        fh["wseo_post2016_medae_ft"]["m8a"], fh["wsgs_2023_2026_blind_medae_ft"]["m8a"],
        fh["usgs_ogc_2025_2026_medae_ft"]["m8a"], tr["pfas_loo_cv_factor_rmse"]["m8a"],
        tr["south_park_nh3_wgf_factor_rmse"]["m8a"],
    ]
    b9 = [
        fh["usgs_outer_4km_medae_ft"]["m9"], fh["wseo_outer_4km_medae_ft"]["m9"],
        fh["wseo_post2016_medae_ft"]["m9"], fh["wsgs_2023_2026_blind_medae_ft"]["m9"],
        fh["usgs_ogc_2025_2026_medae_ft"]["m9"], tr["pfas_loo_cv_factor_rmse"]["m9"],
        tr["south_park_nh3_wgf_factor_rmse"]["m9"],
    ]
    b10 = [
        fh["usgs_outer_4km_medae_ft"]["m10"], fh["wseo_outer_4km_medae_ft"]["m10"],
        fh["wseo_post2016_medae_ft"]["m10"], fh["wsgs_2023_2026_blind_medae_ft"]["m10"],
        fh["usgs_ogc_2025_2026_medae_ft"]["m10"], tr["pfas_loo_cv_factor_rmse"]["m10"],
        tr["south_park_nh3_wgf_factor_rmse"]["m10"],
    ]
    nb9 = [b / max(a, 1e-6) for a, b in zip(b8, b9)]
    nb10 = [c / max(a, 1e-6) for a, c in zip(b8, b10)]
    y2 = np.arange(len(tb_labels))
    ax.axvline(1.0, color=C_M8A, lw=1.4, ls="--")
    ax.barh(y2 - h / 2, nb9, height=h, color=C_TERRA, alpha=0.82, label="M9 / M8a")
    cb10 = [C_MOSS if v <= 1.0 else C_RIVER for v in nb10]
    ax.barh(y2 + h / 2, nb10, height=h, color=cb10, label="M10 / M8a")
    for i, (v9, v10) in enumerate(zip(nb9, nb10)):
        ax.text(v9 + 0.04, i - h / 2, f"{v9:.2f}x", va="center", fontsize=7.2, color=C_TERRA, bbox=lbl_bbox, zorder=5)
        ax.text(v10 + 0.04, i + h / 2, f"{v10:.2f}x", va="center", fontsize=7.4, fontweight="bold", color=cb10[i], bbox=lbl_bbox, zorder=5)
    ax.set_yticks(y2)
    ax.set_yticklabels(tb_labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Error Ratio Relative to M8a (Lower = Better)")
    ax.set_xlim(0, max(max(nb9), max(nb10)) * 1.24)
    ax.grid(axis="x")
    ax.set_title("B. Tier B — Development-Touched Holdouts")

    # Panel C: 22 Study Claims (K-01..K-10 & WB-01..WB-12) Stacked Verdict Bar
    ax = axes[2]
    sc = tier_b["scorecard_22_claims"]
    m_keys = ["m8a", "m9", "m10"]
    m_lbls = ["M8a\n(Live)", "M9\n(Dev)", "M10\n(No Hacks)"]
    sup = [sc[k]["supported"] for k in m_keys]
    par = [sc[k]["partially_supported"] for k in m_keys]
    bld = [sc[k]["model_blind_spot"] for k in m_keys]
    ref = [sc[k]["refuted"] for k in m_keys]
    x3 = np.arange(3)
    ax.bar(x3, sup, width=0.52, color=C_MOSS, label="Supported")
    ax.bar(x3, par, width=0.52, bottom=sup, color=C_AMBER, label="Partially Supported")
    b_bot = [a + b for a, b in zip(sup, par)]
    ax.bar(x3, bld, width=0.52, bottom=b_bot, color=C_M8A, label="Model Blind Spot")
    r_bot = [a + b for a, b in zip(b_bot, bld)]
    ax.bar(x3, ref, width=0.52, bottom=r_bot, color=C_TERRA, label="Refuted")
    for i in range(3):
        ax.text(i, sup[i] / 2, str(sup[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        ax.text(i, sup[i] + par[i] / 2, str(par[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if bld[i] > 0:
            ax.text(i, b_bot[i] + bld[i] / 2, str(bld[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
        if ref[i] > 0:
            ax.text(i, r_bot[i] + ref[i] / 2, str(ref[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(m_lbls, fontsize=8.5)
    ax.set_ylabel("Number of Claims (Total = 22)")
    ax.set_ylim(0, 25.5)
    ax.grid(axis="y")
    ax.set_title("C. 22 Study Claims (Kelly + West Bank)")
    ax.legend(fontsize=7.1, loc="upper right", ncol=2)

    fig.savefig(out_png, dpi=170, facecolor=C_PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# HTML Report Builder (Tufte Warm-Paper, Responsive 390px + 1440px, Lightbox)
# ---------------------------------------------------------------------------
def build_html(m: dict[str, Any]) -> str:
    wb = m["water_balance_3way"]
    ta = m["tier_a_virgin_blind_holdouts"]
    tb = m["tier_b_development_touched"]
    fh = tb["flow_holdouts"]
    tr = tb["transport_benchmarks"]
    sc = tb["scorecard_22_claims"]
    sf = tb["streamflow_10yr_medae_cfs"]
    au = m["audit"]

    ja = ta["jac_sir2025_5006_wy2016_2020"]["models"]
    fa = ta["fish_creek_lower_reaches_4_6_and_2006_fluxes"]["models"]
    wa = ta["wrir95_4204_outer4km_wells"]["models"]
    na = ta["fish_creek_sir2013_5117_gw_nitrate"]["models"]
    ra = ta["ditch_corrected_reach_balances_2016_2026"]["models"]

    rec = m["promotion_recommendation"]
    rec_label = "HOLD LIVE M8a — REFINE IN M10b (Recommended)" if rec == "HOLD_M8A_REFINE_M10B" else rec
    gen_ts = m["generated_at"][:19].replace("T", " ") + " UTC"

    def _winner_cls(v8: float | None, v9: float | None, v10: float | None, lower_is_better: bool = True) -> tuple[str, str, str]:
        vals = [v for v in (v8, v9, v10) if v is not None and math.isfinite(float(v))]
        if not vals:
            return "", "", ""
        best = min(vals) if lower_is_better else max(vals)
        return tuple("cell-win" if (v is not None and abs(float(v) - best) < 1e-9) else "" for v in (v8, v9, v10))

    # Tier A table rows
    tier_a_rows_spec = [
        ("1a. SIR 2025-5006 JHA Water Levels (WY 2016-2020)", "n=315", "Head MedAE (ft)", ja["m8a"]["head_medae_ft"], ja["m9"]["head_medae_ft"], ja["m10"]["head_medae_ft"], True, "USGS SIR 2025-5006 Table 1.2 (NAVD88)"),
        ("1b. SIR 2025-5006 JHA 3-Pt Flow Azimuth (WY 2016-2020)", "n=48", "Median Az Error (deg)", ja["m8a"]["az_medae_deg"], ja["m9"]["az_medae_deg"], ja["m10"]["az_medae_deg"], True, "USGS SIR 2025-5006 Table 1.6 (obs med 246.1 deg)"),
        ("1c. SIR 2025-5006 JHA 3-Pt Gradient Ratio (sim/obs)", "n=48", "Median Ratio (1.0=ideal)", ja["m8a"]["grad_ratio_median"], ja["m9"]["grad_ratio_median"], ja["m10"]["grad_ratio_median"], None, "USGS SIR 2025-5006 Table 1.6"),
        ("2a. SIR 2005-5133 Fish Creek Reaches 4-6 Seepage (2004)", "n=6", "Reach Gain MAE (cfs)", fa["m8a"]["r46_mae_cfs"], fa["m9"]["r46_mae_cfs"], fa["m10"]["r46_mae_cfs"], True, "USGS SIR 2005-5133 Tables 2-5"),
        ("2b. SIR 2009-5160 WY 2006 Resor's & Wilson Flux Sign", "n=20", "Sign Accuracy (%)", fa["m8a"]["flux2006_sign_accuracy_pct"], fa["m9"]["flux2006_sign_accuracy_pct"], fa["m10"]["flux2006_sign_accuracy_pct"], False, "USGS SIR 2009-5160 Table 3 (2006)"),
        ("2c. SIR 2009-5160 WY 2006 Resor's & Wilson Correlation", "n=20", "Pearson r", fa["m8a"]["flux2006_pearson_r"], fa["m9"]["flux2006_pearson_r"], fa["m10"]["flux2006_pearson_r"], False, "USGS SIR 2009-5160 Table 3 (2006)"),
        ("3a. WRIR 95-4204 outer_test 4 km Block Wells (1991-94)", "n=20", "Head MedAE (ft)", wa["m8a"]["head_medae_ft"], wa["m9"]["head_medae_ft"], wa["m10"]["head_medae_ft"], True, "USGS WRIR 95-4204 Table 5 (NAVD88)"),
        ("3b. WRIR 95-4204 Jul->Oct 1993 Seasonal Drawdown", f"n={wa['m10']['jul_oct_1993_n']}", "Drawdown MAE (ft)", wa["m8a"]["jul_oct_1993_mae_ft"], wa["m9"]["jul_oct_1993_mae_ft"], wa["m10"]["jul_oct_1993_mae_ft"], True, "USGS WRIR 95-4204 Table 8"),
        ("4a. SIR 2013-5117 All 10 Shallow GW/Spring NO3 (50 m L1a)", "n=10", "NO3 MedAE (mg/L)", na["m8a"]["fc50_shallow_l1a"]["medae_mg_l"], na["m9"]["fc50_shallow_l1a"]["medae_mg_l"], na["m10"]["fc50_shallow_l1a"]["medae_mg_l"], True, "USGS SIR 2013-5117 Table 9 (2007-2011)"),
        ("4b. SIR 2013-5117 All 10 Shallow GW/Spring NO3 (VPH2 L1)", "n=10", "NO3 MedAE (mg/L)", na["m8a"]["vph2_hol_l1"]["medae_mg_l"], na["m9"]["vph2_hol_l1"]["medae_mg_l"], na["m10"]["vph2_hol_l1"]["medae_mg_l"], True, "USGS SIR 2013-5117 Table 9 + 0.14 bg"),
        ("5a. Ditch-Corrected Gros Ventre Reach Balance (2016-26)", "n=72 mo", "Monthly MedAE (cfs)", ra["m8a"]["gros_ventre"]["medae_cfs"], ra["m9"]["gros_ventre"]["medae_cfs"], ra["m10"]["gros_ventre"]["medae_cfs"], True, "USGS 13015000-13014500 + TCD 2019 55 cfs ditch"),
        ("5b. Transfer-Corrected Flat Creek Reach Balance (2016-26)", "n=131 mo", "Monthly MedAE (cfs)", ra["m8a"]["flat_creek"]["medae_cfs"], ra["m9"]["flat_creek"]["medae_cfs"], ra["m10"]["flat_creek"]["medae_cfs"], True, "USGS 13018350-13018300 - 7 cfs thaw + div"),
    ]

    ta_html_rows = []
    for name, n_str, unit, v8, v9, v10, low_best, src in tier_a_rows_spec:
        if low_best is None:
            c8 = c9 = c10 = ""
            if all(v is not None for v in (v8, v9, v10)):
                dists = [abs(float(v) - 1.0) for v in (v8, v9, v10)]
                bi = int(np.argmin(dists))
                c8, c9, c10 = ("cell-win" if i == bi else "" for i in range(3))
        else:
            c8, c9, c10 = _winner_cls(v8, v9, v10, lower_is_better=low_best)
        dig = 3 if ("mg/L" in unit or "Ratio" in unit or "Pearson" in unit) else (1 if "cfs" in unit or "%" in unit else 2)
        ta_html_rows.append(
            f"<tr><td><strong>{html.escape(name)}</strong><div class=\"sub\">{html.escape(src)}</div></td>"
            f"<td class=\"num\">{html.escape(n_str)}</td>"
            f"<td>{html.escape(unit)}</td>"
            f"<td class=\"num {c8}\">{_fmt(v8, dig)}</td>"
            f"<td class=\"num {c9}\">{_fmt(v9, dig)}</td>"
            f"<td class=\"num {c10}\">{_fmt(v10, dig)}</td></tr>"
        )

    # Tier B table rows
    tier_b_rows_spec = [
        ("USGS outer_4km Wells", f"n={fh['usgs_outer_4km_medae_ft']['n']}", "Head MedAE (ft)", fh["usgs_outer_4km_medae_ft"]["m8a"], fh["usgs_outer_4km_medae_ft"]["m9"], fh["usgs_outer_4km_medae_ft"]["m10"], True, "4 km spatial block holdout"),
        ("WSEO outer_4km Wells", f"n={fh['wseo_outer_4km_medae_ft']['n']}", "Head MedAE (ft)", fh["wseo_outer_4km_medae_ft"]["m8a"], fh["wseo_outer_4km_medae_ft"]["m9"], fh["wseo_outer_4km_medae_ft"]["m10"], True, "4 km spatial block holdout"),
        ("WSEO post-2016 Temporal", f"n={fh['wseo_post2016_medae_ft']['n']}", "Head MedAE (ft)", fh["wseo_post2016_medae_ft"]["m8a"], fh["wseo_post2016_medae_ft"]["m9"], fh["wseo_post2016_medae_ft"]["m10"], True, "Post-2016 temporal holdout"),
        ("WSGS 2023-2026 Blind Wells", f"n={fh['wsgs_2023_2026_blind_medae_ft']['n']}", "DTW MedAE (ft)", fh["wsgs_2023_2026_blind_medae_ft"]["m8a"], fh["wsgs_2023_2026_blind_medae_ft"]["m9"], fh["wsgs_2023_2026_blind_medae_ft"]["m10"], True, "WSGS monitoring wells (M10 bias -0.17 ft)"),
        ("USGS OGC 2025-2026 (JAC)", f"n={fh['usgs_ogc_2025_2026_medae_ft']['n']}", "DTW MedAE (ft)", fh["usgs_ogc_2025_2026_medae_ft"]["m8a"], fh["usgs_ogc_2025_2026_medae_ft"]["m9"], fh["usgs_ogc_2025_2026_medae_ft"]["m10"], True, "M8a SS vs M9/M10 monthly"),
        ("West Bank outer_test Head", "n=10", "Head MedAE (ft)", fh["west_bank_outer10"]["m8a"]["head_medae_ft"], fh["west_bank_outer10"]["m9"]["head_medae_ft"], fh["west_bank_outer10"]["m10"]["head_medae_ft"], True, "Village Flats 10-well holdout"),
        ("West Bank outer_test Swing (obs 8.46 ft)", "n=10", "Median Swing (ft)", fh["west_bank_outer10"]["m8a"]["swing_sim_median_ft"], fh["west_bank_outer10"]["m9"]["swing_sim_median_ft"], fh["west_bank_outer10"]["m10"]["swing_sim_median_ft"], False, "Annual water-table amplitude"),
        ("Kelly 2026 Terrace Heads", "n=5", "Head MedAE (ft)", fh["kelly_outer6"]["m8a"]["head_medae_ft"], fh["kelly_outer6"]["m9"]["head_medae_ft"], fh["kelly_outer6"]["m10"]["head_medae_ft"], True, "M10 -122.9 ft proves canyon inflow need"),
        ("JAC PFAS 4-Well LOO-CV", "n=4", "Factor RMSE (x)", tr["pfas_loo_cv_factor_rmse"]["m8a"], tr["pfas_loo_cv_factor_rmse"]["m9"], tr["pfas_loo_cv_factor_rmse"]["m10"], True, "USGS/JAC Feb 2020 PFOS anchors"),
        ("JAC PFAS 2-Anchor Holdout", "n=2", "Factor RMSE (x)", tr["pfas_2anchor_factor_rmse"]["m8a"], tr["pfas_2anchor_factor_rmse"]["m9"], tr["pfas_2anchor_factor_rmse"]["m10"], True, "JH-2 & JH-1.5D blind prediction"),
        ("South Park NO3 Leave-PubPlace-Out", "n=5", "Factor RMSE (x)", tr["south_park_no3_leave_pp_factor_rmse"]["m8a"], tr["south_park_no3_leave_pp_factor_rmse"]["m9"], tr["south_park_no3_leave_pp_factor_rmse"]["m10"], True, "South Park 50 m submodel"),
        ("South Park NH3 WWTP->WGF Holdout", "n=2", "Factor RMSE (x)", tr["south_park_nh3_wgf_factor_rmse"]["m8a"], tr["south_park_nh3_wgf_factor_rmse"]["m9"], tr["south_park_nh3_wgf_factor_rmse"]["m10"], True, "WGF #2 & #3 blind NH3-N"),
        ("Fish Creek N Fixed-50m", "n=7", "Factor RMSE (x)", tr["fish_creek_fixed50m_factor_rmse"]["m8a"], tr["fish_creek_fixed50m_factor_rmse"]["m9"], tr["fish_creek_fixed50m_factor_rmse"]["m10"], True, "West Bank 50 m submodel"),
        ("Kelly School #3 Blind NO3 (obs 6.6)", "n=1", "Max Hol NO3 (mg/L)", tr["kelly_school3_no3_hol_max_mg_l"]["m8a"], tr["kelly_school3_no3_hol_max_mg_l"]["m9"], tr["kelly_school3_no3_hol_max_mg_l"]["m10"], False, "TW1/TW2 clean 0.14 mg/L"),
        ("Hwy 189 N. Jackson PFAS (obs ND)", "n=1", "Max Hol PFAS (ppt)", tr["hwy189_north_jackson_pfas_hol_max_ppt"]["m8a"], tr["hwy189_north_jackson_pfas_hol_max_ppt"]["m9"], tr["hwy189_north_jackson_pfas_hol_max_ppt"]["m10"], True, "False-positive motel 5F removed"),
        ("3D % Wastewater 24-Site Cross-Check", "n=24", "Spearman rho", tr["wastewater_24site_spearman_rho"]["m8a"], tr["wastewater_24site_spearman_rho"]["m9"], tr["wastewater_24site_spearman_rho"]["m10"], False, "vs capture_water_quality.js (p=1e-6)"),
    ]

    tb_html_rows = []
    for name, n_str, unit, v8, v9, v10, low_best, src in tier_b_rows_spec:
        c8, c9, c10 = _winner_cls(v8, v9, v10, lower_is_better=low_best)
        dig = 3 if "rho" in unit else 2
        tb_html_rows.append(
            f"<tr><td><strong>{html.escape(name)}</strong><div class=\"sub\">{html.escape(src)}</div></td>"
            f"<td class=\"num\">{html.escape(n_str)}</td>"
            f"<td>{html.escape(unit)}</td>"
            f"<td class=\"num {c8}\">{_fmt(v8, dig)}</td>"
            f"<td class=\"num {c9}\">{_fmt(v9, dig)}</td>"
            f"<td class=\"num {c10}\">{_fmt(v10, dig)}</td></tr>"
        )

    # Streamflow 10-yr table
    sf_labels = {
        "gros_ventre_zenith": "Gros Ventre @ Zenith (13015000)",
        "snake_below_flat": "Snake River below Flat Creek (13018750)",
        "hoback_jackson": "Hoback River at Camp Creek (13019438)",
        "fish_creek_wilson": "Fish Creek at Wilson (13016450)",
        "flat_creek_cache": "Flat Creek below Cache (13018350)",
    }
    sf_rows = []
    for sid, lbl in sf_labels.items():
        d = sf[sid]
        c8, c9, c10 = _winner_cls(d["m8a"], d["m9"], d["m10"], lower_is_better=True)
        sf_rows.append(
            f"<tr><td>{html.escape(lbl)}</td>"
            f"<td class=\"num {c8}\">{_fmt(d['m8a'], 1)}</td>"
            f"<td class=\"num {c9}\">{_fmt(d['m9'], 1)}</td>"
            f"<td class=\"num {c10}\">{_fmt(d['m10'], 1)}</td></tr>"
        )

    # 22-Claim Scorecard rows
    claim_rows = []
    for r in sc["rows"]:
        claim_rows.append(
            f"<tr><td class=\"mono\"><strong>{html.escape(r['claim_id'])}</strong></td>"
            f"<td>{html.escape(r['study'])}</td>"
            f"<td>{html.escape(r['title'])}</td>"
            f"<td>{_verdict_badge(r['m8a_verdict'])}</td>"
            f"<td>{_verdict_badge(r['m9_verdict'])}</td>"
            f"<td>{_verdict_badge(r['m10_verdict'])}</td></tr>"
        )

    # M9 Hacks Stripped table
    hacks_rows = [
        ("1", "valley_thaw no-ET override (283-451 mm/yr)", "PRISM-bias-corrected daily snow/soil/Budyko-ET SWB (mean = 1.0001x SS = 137.5 mm/yr) + DTW vadose lag"),
        ("2", "2.30x / 4.13x transient irrig boost & lat >= 43.535 step", "Strict SS = Transient canal mass conservation (12-mo mean = 0.3833 == SS) + mapped service corridors"),
        ("3", "18.0 m sill_box damming JAC & WSGS [2]", "AMT/TDEM soundings (WRIR 95-4204 / Nolan 1998) + WSGS bedrock distance taper + alluvial well floors"),
        ("4", "gv_canyon_mfr_mask (77.34 cfs Kelly injection)", "Removed; exposed true -122.9 ft Kelly water-table drop proving ~15-30 cfs real canyon inflow is needed"),
        ("5", "K-04 hardcoded Kelly lat/lon box", "Basin-wide WSGS surficial geology + DEM height-above-river (Qag/Qt/Qf hydrofacies) across all cells"),
        ("6", "gv_canyon_drn_suppressed (191 cells)", "Uniform DEM Priority-Flood Tier 1/2/3 + mapped Tucker Ranch (Tier 4) DRN rules everywhere"),
        ("7", "Hardcoded GV3 chainage/d0 & opt_gv3 (+133 cfs)", "Basin-wide 10 m DEM channel incision + SIR 2009-5160 streambed Kv/Kh anisotropy; optimize_gv3_cond=False"),
        ("8", "WB-08 650 m Wilson strip & TCT-A4->A5 IFT loss", "Basin-wide 450 m valley-wall colluvium/piedmont taper; exposed honest WB-08 REFUTED regression"),
        ("9", "WB-05 UTM Fish Ck box, HC_MOUTH_WEIGHT=8.4, 2036B gates", "Basin-wide NHD/DEM anabranches, HC_MOUTH_WEIGHT=1.0, physical conservation & monotonicity gates"),
    ]
    hacks_html = "".join(
        f"<tr><td class=\"num\">{n}</td><td>{html.escape(old)}</td><td>{html.escape(new)}</td></tr>"
        for n, old, new in hacks_rows
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" href="data:," />
<title>M8a vs. M9 vs. M10 Scientific Evaluation — Jackson Hole Groundwater &amp; Transport</title>
<style>
  :root {{
    --paper: {C_PAPER};
    --surface: {C_SURFACE};
    --ink: {C_INK};
    --muted: {C_MUTED};
    --rule: {C_RULE};
    --river: {C_RIVER};
    --terra: {C_TERRA};
    --moss: {C_MOSS};
    --amber: {C_AMBER};
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: var(--paper); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Georgia, serif;
    line-height: 1.52;
    font-variant-numeric: tabular-nums;
    overflow-x: hidden;
  }}
  .wrap {{
    max-width: 1220px;
    margin: 0 auto;
    padding: 24px 20px 64px;
  }}
  header {{
    border-bottom: 2px solid var(--ink);
    padding-bottom: 14px;
    margin-bottom: 22px;
  }}
  .kicker {{
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--river);
    font-weight: 700;
  }}
  h1 {{
    margin: 6px 0 8px;
    font-size: clamp(1.45rem, 2.6vw, 2.05rem);
    line-height: 1.2;
    font-family: Georgia, "Times New Roman", serif;
  }}
  .meta-line {{
    font-size: 0.85rem;
    color: var(--muted);
  }}
  h2 {{
    margin: 34px 0 10px;
    font-size: 1.26rem;
    font-family: Georgia, "Times New Roman", serif;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 5px;
    color: var(--ink);
  }}
  h3 {{
    margin: 22px 0 8px;
    font-size: 1.02rem;
    color: var(--river);
  }}
  .decision-box {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-left: 5px solid var(--amber);
    padding: 16px 18px;
    margin: 18px 0 24px;
    border-radius: 3px;
  }}
  .decision-title {{
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--terra);
    margin-bottom: 6px;
  }}
  .options-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 12px;
    margin-top: 12px;
  }}
  .opt-card {{
    background: var(--paper);
    border: 1px solid var(--rule);
    padding: 11px 13px;
    border-radius: 3px;
    font-size: 0.86rem;
  }}
  .opt-card.rec {{
    border-color: var(--river);
    border-width: 2px;
    background: #f1f5f7;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin: 16px 0 22px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 10px 12px;
    border-radius: 3px;
  }}
  .kpi-lbl {{
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }}
  .kpi-val {{
    font-size: 1.24rem;
    font-weight: 700;
    margin: 3px 0 2px;
    color: var(--river);
  }}
  .kpi-val.win {{ color: var(--moss); }}
  .kpi-val.warn {{ color: var(--terra); }}
  .kpi-sub {{
    font-size: 0.76rem;
    color: var(--muted);
  }}
  .tier-banner {{
    background: #eef3f6;
    border-left: 4px solid var(--river);
    padding: 10px 14px;
    font-size: 0.88rem;
    margin: 12px 0 14px;
  }}
  .tier-banner.tierb {{
    background: #f6f2e8;
    border-left-color: var(--amber);
  }}
  .table-wrap {{
    width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    margin: 10px 0 20px;
    border: 1px solid var(--rule);
    background: var(--surface);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
  }}
  th, td {{
    padding: 7px 10px;
    border-bottom: 1px solid #e6e0d4;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #efeae0;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  td.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap; }}
  td .sub {{ font-size: 0.74rem; color: var(--muted); margin-top: 2px; }}
  .cell-win {{ font-weight: 700; color: var(--moss); background: #edf3ee; }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 3px;
    font-size: 0.72rem;
    font-weight: 700;
    white-space: nowrap;
  }}
  .badge-ok {{ background: #e3efe6; color: #2b5437; }}
  .badge-warn {{ background: #f6ecd7; color: #7a5114; }}
  .badge-blind {{ background: #e8e9eb; color: #4c5358; }}
  .badge-fail {{ background: #f5e2dc; color: #8c2f16; }}
  figure {{
    margin: 18px 0 26px;
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 12px;
    border-radius: 3px;
  }}
  figure img {{
    display: block;
    width: 100%;
    max-width: 100%;
    height: auto;
    cursor: zoom-in;
  }}
  figcaption {{
    margin-top: 8px;
    font-size: 0.82rem;
    color: var(--muted);
  }}
  .flaws-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin-top: 10px;
  }}
  .flaw-card {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-top: 3px solid var(--terra);
    padding: 12px 14px;
    font-size: 0.86rem;
  }}
  .flaw-card h4 {{
    margin: 0 0 6px;
    font-size: 0.92rem;
    color: var(--terra);
  }}
  footer {{
    margin-top: 36px;
    padding-top: 12px;
    border-top: 1px solid var(--rule);
    font-size: 0.78rem;
    color: var(--muted);
  }}
  /* Click-to-zoom lightbox */
  .modal {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(20, 18, 16, 0.88);
    z-index: 9999;
    align-items: center;
    justify-content: center;
    padding: 16px;
  }}
  .modal.open {{ display: flex; }}
  .modal img {{
    max-width: 96vw;
    max-height: 92vh;
    background: var(--paper);
    border: 2px solid var(--rule);
  }}
  @media (max-width: 600px) {{
    .wrap {{ padding: 14px 12px 44px; }}
    th, td {{ padding: 5px 6px; font-size: 0.78rem; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">Jackson Hole Groundwater &amp; Contaminant Transport &middot; Two-Tier Scientific Audit</div>
    <h1>M8a vs. M9 vs. M10 Scientific Evaluation Report</h1>
    <div class="meta-line">
      Generated {html.escape(gen_ts)} &middot; Strict Anti-Leakage Firewall Verified (0 shared IDs between priors and sealed Tier A virgin holdouts) &middot; Live M8a untouched &middot; Zero PII
    </div>
  </header>

  <section class="decision-box">
    <div class="decision-title">Decision &amp; Scientific Takeaway: {html.escape(rec_label)}</div>
    <p style="margin: 6px 0 10px; font-size: 0.91rem;">{html.escape(m['promotion_rationale'])}</p>
    <div class="options-grid">
      <div class="opt-card rec">
        <strong>Option A — Hold Live M8a, Build M10b (Recommended)</strong><br />
        Keep live M8a deployed while running a focused M10b pass that adds physical canyon-mouth inflow (~15-30 cfs at Gros Ventre canyon) to fix the -122.9 ft Kelly terrace drop, maps the Teton Fault/Wilson margin (WB-08), and guards South Park peripheral Zone 4 edge cells.
      </div>
      <div class="opt-card">
        <strong>Option B — Promote M10 Full Stack Today (Not Recommended)</strong><br />
        Restores 1.0001x water balance and beats M8a on virgin WRIR 95-4204, virgin SIR 2013-5117 GW nitrate, WSGS 2023-26, and WSEO post-2016, but ships a -122.9 ft water-table collapse at Kelly and a 315 mg/L single-cell edge artifact in South Park.
      </div>
      <div class="opt-card">
        <strong>Option C — Promote M9 Monthly Dev (Rejected)</strong><br />
        Highest 22-claim count (12S/0R) only via 9 local hacks and a broken transient recharge inflation (406.1 vs 248.5 cfs M9 SS = 1.63x basin / 2.53x valley-floor), which degrades virgin WRIR 95-4204 (6.57 ft), virgin GV reach balance (142 cfs), and JAC PFAS LOO-CV (6.08x).
      </div>
    </div>
  </section>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">M10 Water Balance Ratio</div>
      <div class="kpi-val win">{wb['m10']['transient_to_ss_ratio']:.4f}x</div>
      <div class="kpi-sub">197.15 vs 197.14 cfs SS (M9: 1.63x basin / 2.53x valley)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Tier A: WRIR 95-4204</div>
      <div class="kpi-val win">{_fmt(wa['m10']['head_medae_ft'], 2, ' ft')}</div>
      <div class="kpi-sub">Best of 3 (M8a {wa['m8a']['head_medae_ft']} / M9 {wa['m9']['head_medae_ft']})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Tier A: SIR 2013-5117 NO3</div>
      <div class="kpi-val win">{_fmt(na['m10']['fc50_shallow_l1a']['medae_mg_l'], 3, ' mg/L')}</div>
      <div class="kpi-sub">10 GW/spring sites (M8a {_fmt(na['m8a']['fc50_shallow_l1a']['medae_mg_l'], 3)} / M9 {_fmt(na['m9']['fc50_shallow_l1a']['medae_mg_l'], 3)})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Tier B: JAC PFAS LOO-CV</div>
      <div class="kpi-val win">{_fmt(tr['pfas_loo_cv_factor_rmse']['m10'], 2, 'x')}</div>
      <div class="kpi-sub">Recovered from M9 6.08x (M8a 2.37x)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">3D % Wastewater (24-Site)</div>
      <div class="kpi-val win">rho = {_fmt(tr['wastewater_24site_spearman_rho']['m10'], 3)}</div>
      <div class="kpi-sub">Up from M9 0.709 (p = 1e-6)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Kelly Terrace Diagnostic</div>
      <div class="kpi-val warn">{_fmt(fh['kelly_outer6']['m10']['head_bias_ft'], 1, ' ft', signed=True)}</div>
      <div class="kpi-sub">0 canyon MFR + Z4 -> M10b fix target</div>
    </div>
  </div>

  <h2>1. Tier A — Sealed Virgin Blind Holdout Scorecard (M8a vs. M9 vs. M10)</h2>
  <div class="tier-banner">
    <strong>Firewall Integrity:</strong> Every dataset in Table 1 was newly extracted from primary USGS and TCD reports and sealed in the virgin holdout vault (0 shared record IDs with M10 priors; static AST/source check confirms zero references in any <code>build_*</code> or <code>run_gpu_*</code> script). These observations were opened for the first time only after M8a, M9, and M10 flow and transport artifacts were frozen.
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Virgin Blind Benchmark &amp; Primary Source</th>
          <th class="num">Sample</th>
          <th>Metric</th>
          <th class="num">M8a (Live)</th>
          <th class="num">M9 (Dev)</th>
          <th class="num">M10 (No Hacks)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(ta_html_rows)}
      </tbody>
    </table>
  </div>

  <h2>2. Water-Balance, Anti-Reward-Hacking &amp; Physics Audit</h2>
  <p style="font-size: 0.9rem;">
    M10 strips all 9 localized M9 workarounds and enforces exact steady-state-to-transient recharge conservation (<code>197.14 cfs</code> SS vs <code>197.15 cfs</code> 1979-2025 monthly mean, <code>137.48 mm/yr</code>). Where M9 concealed physical boundary deficits behind local patches (<code>77.34 cfs</code> Kelly canyon injection, <code>18 m</code> Zenith sill box, <code>650 m</code> Wilson strip), M10 reveals exactly where true basin-wide geology and canyon-mouth inflows matter most.
  </p>

  <figure>
    <img src="assets/fig1_water_balance_ss_vs_monthly.png" alt="Figure 1: Steady-state vs monthly transient water balance across M8a, M9, and M10" />
    <figcaption><strong>Figure 1.</strong> Basin-wide steady-state vs. 1979-2025 transient recharge budget (A), M10 mass-conserving monthly PRISM-SWB and canal curves vs. M9 2.30x boosted irrigation (B), and 696-month GPU Newton solver efficiency and mass-balance discrepancy (C).</figcaption>
  </figure>

  <figure>
    <img src="assets/fig2_jac_sir2025_ogc_hydrographs_and_azimuth.png" alt="Figure 2: JAC SIR 2025-5006 virgin hydrographs, 3-point flow azimuths, and PFAS LOO-CV recovery" />
    <figcaption><strong>Figure 2.</strong> Tier A virgin WY 2016-2020 hydrograph at Airport well JH-3 (A), 48-event 3-point hydraulic flow azimuth comparison against USGS SIR 2025-5006 Table 1.6 (B, obs median 246.1 deg), and JAC PFAS 4-well LOO-CV / 2-anchor holdout recovery from M9's Zenith-sill distortion (C).</figcaption>
  </figure>

  <figure>
    <img src="assets/fig3_kelly_and_gv_seepage_profile.png" alt="Figure 3: Gros Ventre seepage, virgin ditch-corrected reach balances, and Kelly terrace diagnostic" />
    <figcaption><strong>Figure 3.</strong> K-05 Gros Ventre 3-regime seepage vs. Gerber (2012) (A), Tier A virgin ditch/thaw-well-corrected 2016-2026 Gros Ventre and Flat Creek reach balances (B), and the Kelly 5-well head bias diagnostic (C) proving that lowering Kelly terrace K to Zone 4 without canyon-mouth inflow collapses the terrace water table by -122.9 ft.</figcaption>
  </figure>

  <figure>
    <img src="assets/fig4_fish_creek_virgin_seepage_and_nitrate.png" alt="Figure 4: Fish Creek virgin seepage reaches 4-6, WY 2006 Resor's Bridge reversal, and SIR 2013-5117 GW nitrate" />
    <figcaption><strong>Figure 4.</strong> USGS SIR 2005-5133 Aug 2004 6-reach Fish Creek seepage profile separating R1-R3 priors from R4-R6 Tier A virgin holdouts (A), SIR 2009-5160 WY 2006 Resor's Bridge monthly gaining-to-losing reversal (B), and SIR 2013-5117 all 10 shallow GW/spring virgin nitrate benchmarks showing M10's >2x error reduction via TCD 2022 depth-aware vadose attenuation (C).</figcaption>
  </figure>

  <figure>
    <img src="assets/fig5_tier_a_vs_tier_b_summary.png" alt="Figure 5: Tier A Virgin Blind vs Tier B Development-Touched 3-way normalized comparison and 22-claim scorecard" />
    <figcaption><strong>Figure 5.</strong> Normalized error ratios relative to live M8a (=1.00; lower is better) across all Tier A virgin blind holdouts (A), Tier B development-touched flow and transport holdouts (B), and the 22-claim Kelly + West Bank study verdict breakdown (C).</figcaption>
  </figure>

  <h3>Audit of 9 M9 Local Hacks Stripped in M10</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th class="num">#</th><th>M9 Local Patch / Hack Stripped</th><th>M10 First-Principles Replacement &amp; Observed Outcome</th></tr>
      </thead>
      <tbody>{hacks_html}</tbody>
    </table>
  </div>

  <h2>3. Tier B — Development-Touched Holdouts &amp; 22-Claim Scorecard</h2>
  <div class="tier-banner tierb">
    <strong>Context:</strong> Tier B benchmarks were previously inspected during M8a and M9 development. They remain valuable for regression tracking, while Tier A above provides the uncontaminated out-of-sample test of generalization.
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Tier B Flow &amp; Transport Benchmark</th>
          <th class="num">Sample</th>
          <th>Metric</th>
          <th class="num">M8a (Live)</th>
          <th class="num">M9 (Dev)</th>
          <th class="num">M10 (No Hacks)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(tb_html_rows)}
      </tbody>
    </table>
  </div>

  <h3>10-Year USGS Streamflow Parity (2016-2026 MedAE, cfs — All 5 Gauges Active)</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>USGS Gauge / Reach</th><th class="num">M8a (cfs)</th><th class="num">M9 (cfs)</th><th class="num">M10 (cfs)</th></tr>
      </thead>
      <tbody>{''.join(sf_rows)}</tbody>
    </table>
  </div>

  <h3>Full 22-Claim Study Validation Scorecard (K-01..K-10 &amp; WB-01..WB-12)</h3>
  <p style="font-size: 0.85rem; color: var(--muted);">
    Tallies (Supported / Partial / Blind Spot / Refuted):
    <strong>M8a</strong> {sc['m8a']['supported']}S / {sc['m8a']['partially_supported']}P / {sc['m8a']['model_blind_spot']}B / {sc['m8a']['refuted']}R &middot;
    <strong>M9</strong> {sc['m9']['supported']}S / {sc['m9']['partially_supported']}P / {sc['m9']['model_blind_spot']}B / {sc['m9']['refuted']}R &middot;
    <strong>M10</strong> {sc['m10']['supported']}S / {sc['m10']['partially_supported']}P / {sc['m10']['model_blind_spot']}B / {sc['m10']['refuted']}R.
  </p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>ID</th><th>Study</th><th>Hydrogeologic Claim</th><th>M8a</th><th>M9</th><th>M10</th></tr>
      </thead>
      <tbody>{''.join(claim_rows)}</tbody>
    </table>
  </div>

  <h2>4. Flaws, Limits, Remaining Uncertainties &amp; M10b Roadmap</h2>
  <div class="flaws-grid">
    <div class="flaw-card">
      <h4>1. Kelly Terrace Drawdown (-122.9 ft)</h4>
      Once Kelly terrace alluvium was correctly set to low-K Zone 4 (matching TW1 pump test K-04) without canyon-mouth recharge, heads fell from 6,624 ft to 6,501 ft. M10b must parameterize physical mountain-front / Slide-Lake canyon inflow (~15-30 cfs via mapped canyon-mouth boundary cells, not M9's 77 cfs overshoot).
    </div>
    <div class="flaw-card">
      <h4>2. Wilson Margin Gradient (WB-08 Refuted)</h4>
      Stripping M9's hardcoded 650 m Wilson strip caused TCT-A4-&gt;A5 to revert to REFUTED and lowered Fish Creek 2006 flux sign accuracy to 45%. M10b should couple the mapped Teton Fault / Fish Creek alluvial fan contact and streambed elevation directly to 10 m DEM thalwegs.
    </div>
    <div class="flaw-card">
      <h4>3. South Park Zone 4 Edge Accumulation (315 mg/L)</h4>
      Peripheral Qf-&gt;Zone 4 reclassification left a single stagnant q=0.038 m/d cell on the SW edge of 3 Creek Ranch trapping advected nitrate particles. M10b should reflect low-K wall entry on Zone 4 cells with q &lt; 0.08 m/d consistently with Zone 5/6/9.
    </div>
    <div class="flaw-card">
      <h4>4. Structural Scale &amp; Data Limits</h4>
      100 m regional grid cells cannot resolve near-wellbore drawdown (K-08) or sub-daily storm pulses (K-06, dt=30.4 d). Canal diversion return fractions (0.35) and South Park Supply Ditch daily schedules (55 cfs) remain seasonal estimates rather than metered daily diversions.
    </div>
  </div>

  <footer>
    Audit checks: live M8a untouched = {au['live_m8a_untouched']} &middot;
    deploy_manifest initial gzip = {au['deploy_manifest_initial_gzip_bytes']:,} B (&lt; 1 MiB) &middot;
    8/8 study archives SHA-256 immutable = {au['all_8_studies_immutable_verified']} &middot;
    Tier A virgin overlap = {au['virgin_holdout_record_id_overlap']} &middot;
    M10 zero-dilution parity = {tr['m10_zero_dilution_parity_all']} &middot;
    M10 dry_stalled = {tr['m10_dry_stalled_max']} &middot;
    M10 Peak VRAM = {tr['m10_peak_vram_gib']} GiB.
  </footer>
</div>

<div class="modal" id="zoomModal" onclick="this.classList.remove('open')">
  <img id="zoomImg" alt="Expanded figure" />
</div>
<script>
  document.querySelectorAll('figure img').forEach(function(img) {{
    img.addEventListener('click', function() {{
      document.getElementById('zoomImg').src = img.src;
      document.getElementById('zoomModal').classList.add('open');
    }});
  }});
</script>
</body>
</html>
"""
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render 3-way M8a vs M9 vs M10 Tufte warm-paper evaluation report")
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON, help="Input m10_3way_metrics.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for index.html and assets/")
    args = parser.parse_args(argv)

    setup_tufte_style()
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    out_dir = args.out_dir
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_water_balance(metrics["water_balance_3way"], assets_dir / "fig1_water_balance_ss_vs_monthly.png")
    plot_fig2_jac_sir2025_and_pfas(
        metrics["tier_a_virgin_blind_holdouts"],
        metrics["tier_b_development_touched"],
        assets_dir / "fig2_jac_sir2025_ogc_hydrographs_and_azimuth.png",
    )
    plot_fig3_kelly_and_gv_seepage(
        metrics["tier_a_virgin_blind_holdouts"],
        metrics["tier_b_development_touched"],
        assets_dir / "fig3_kelly_and_gv_seepage_profile.png",
    )
    plot_fig4_fish_creek_virgin(
        metrics["tier_a_virgin_blind_holdouts"],
        assets_dir / "fig4_fish_creek_virgin_seepage_and_nitrate.png",
    )
    plot_fig5_tier_a_vs_tier_b(
        metrics["tier_a_virgin_blind_holdouts"],
        metrics["tier_b_development_touched"],
        assets_dir / "fig5_tier_a_vs_tier_b_summary.png",
    )

    html_text = build_html(metrics)
    assert "/hd2/" not in html_text and "/srv/work/" not in html_text, "Host path leaked into index.html!"
    assert not FORBIDDEN_SURNAMES_RE.search(html_text), "Forbidden surname leaked into index.html!"
    assert not EMOJI_RE.search(html_text), "Emoji leaked into index.html!"

    out_html = out_dir / "index.html"
    out_html.write_text(html_text, encoding="utf-8")
    print(f"Rendered 3-way M10 evaluation report -> {out_html} ({len(html_text):,} B)")
    for p in sorted(assets_dir.glob("*.png")):
        print(f"  Asset: {p.name} ({p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
