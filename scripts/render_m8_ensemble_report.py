#!/usr/bin/env python3
"""Render Phase B (Project #1) Visual Report & Publication-Grade Tufte Warm-Paper Figures.

Reads:
  - /hd2/cache/powjh-water-map/m8_ensemble/m8_ablation_scorecard.json
  - /hd2/cache/powjh-water-map/m8_ensemble/ensemble_summary.json
  - /hd2/cache/powjh-water-map/m8_ensemble/ensemble_fields.npz
  - /hd2/cache/powjh-water-map/m8_ensemble/optimal_next20_targets.json

Writes (strictly inside /hd2/cache/powjh-water-map/m8_ensemble/):
  - fig1_m8_ablation.png
  - fig2_ensemble_head_flow_uncertainty.png
  - fig3_pfas_probability.png
  - fig4_nitrate_probability.png
  - fig5_next20_targets.png
  - index.html

Design: Tufte warm-paper palette (#f7f6f2 paper, #2c5d7c river, #a84a28 terracotta,
#4a6b53 moss, #9e6b24 amber), tabular numerals, zero emojis, primary-source citations,
strict zero-PII enforcement.

Run with:
  /srv/work/powjh-water-map/.venv-gpu/bin/python scripts/render_m8_ensemble_report.py
"""

from __future__ import annotations

import html
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import numpy as np
import pyproj

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import build_mf6_gwf as gwf_mod  # noqa: E402
import fetch_prism_climate as prism_mod  # noqa: E402

M7_BACKUP_DIR = Path("/hd2/cache/powjh-water-map/backup_m7_final")
OUT_DIR = Path("/hd2/cache/powjh-water-map/m8_ensemble")
FORBIDDEN_PII_TOKENS = ("FirstName", "LastName", "Company", "CreatedBy", "FacilityName")

# Tufte Warm-Paper Editorial Palette
PAPER = "#f7f6f2"
SURFACE = "#fbfaf7"
INK = "#1f1d1a"
MUTED = "#5c574f"
RULE = "#d8d1c4"
RIVER = "#2c5d7c"
TERRACOTTA = "#a84a28"
MOSS = "#4a6b53"
AMBER = "#9e6b24"
SLATE = "#6b737a"

# Custom Tufte colormaps
CMAP_AMBER_TERRA = LinearSegmentedColormap.from_list(
    "tufte_warm", ["#f7f6f2", "#ebe2cc", "#dfb46b", "#c87a3b", "#a84a28", "#6f2513"]
)
CMAP_RIVER_TERRA = LinearSegmentedColormap.from_list(
    "tufte_prob", ["#f7f6f2", "#dce6ec", "#7da3bc", "#2c5d7c", "#9e6b24", "#a84a28"]
)
CMAP_PRISM = LinearSegmentedColormap.from_list(
    "tufte_prism", ["#efe9da", "#c7d6c3", "#7ba28a", "#4a6b53", "#2c5d7c", "#18394f"]
)
CMAP_AZIMUTH = LinearSegmentedColormap.from_list(
    "tufte_az", ["#4a6b53", "#9ab59d", "#e4d8b4", "#d08e3d", "#a84a28", "#651d10"]
)

LANDMARKS_WGS84 = [
    ("Moose", -110.716, 43.655),
    ("JAC Airport", -110.738, 43.604),
    ("Kelly", -110.625, 43.624),
    ("Teton Village", -110.828, 43.587),
    ("Wilson", -110.875, 43.501),
    ("Jackson", -110.762, 43.480),
    ("South Park", -110.788, 43.425),
    ("Hoback Jct", -110.745, 43.331),
]


def setup_mpl_tufte() -> None:
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": RULE,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def compute_hillshade(top_m: np.ndarray, dx: float = 100.0) -> np.ndarray:
    gy, gx = np.gradient(top_m, dx, dx)
    az = math.radians(315.0)
    alt = math.radians(40.0)
    slope = np.arctan(np.hypot(gx, gy) * 1.4)
    aspect = np.arctan2(-gx, gy)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0.0, 1.0)


def build_river_segments(ctx: dict[str, Any]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Extract river cell coordinates by reach group for crisp plotting."""
    riv = ctx["riv_valid"]
    xc, yc = ctx["xc"], ctx["yc"]
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for gid in (1, 2, 3, 4, 5, 6, 7, 8):
        m = riv[:, 2].astype(int) == gid
        if m.any():
            rs = riv[m, 0].astype(int)
            cs = riv[m, 1].astype(int)
            out[gid] = (xc[cs] / 1000.0, yc[rs] / 1000.0)
    return out


def overlay_rivers_and_landmarks(
    ax: plt.Axes,
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    river_color: str = RIVER,
    show_labels: bool = True,
    label_size: float = 7.3,
) -> None:
    for gid, (rx, ry) in riv_pts.items():
        sz = 1.6 if gid in (1, 2) else (1.0 if gid in (3, 4, 6, 8) else 0.7)
        al = 0.85 if gid in (1, 2) else 0.65
        ax.scatter(rx, ry, s=sz, c=river_color, alpha=al, linewidths=0, zorder=4)
    if show_labels:
        halo = [pe.withStroke(linewidth=2.4, foreground=PAPER, alpha=0.92)]
        for name, lx, ly in landmarks_km:
            if xlim[0] + 0.4 <= lx <= xlim[1] - 0.4 and ylim[0] + 0.4 <= ly <= ylim[1] - 0.4:
                ax.scatter([lx], [ly], s=14, c=INK, marker="o", zorder=6)
                ax.text(
                    lx + 0.32, ly + 0.18, name,
                    fontsize=label_size, color=INK, fontweight="semibold",
                    path_effects=halo, zorder=7,
                )


def format_km_axes(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("UTM 12N Easting (km)", fontsize=8.0, color=MUTED)
    ax.set_ylabel("UTM 12N Northing (km)", fontsize=8.0, color=MUTED)
    ax.tick_params(labelsize=7.5)


# =============================================================================
# Figure 1: M8 2x2 Factorial Ablation Scorecard
# =============================================================================

def render_fig1_ablation(
    scorecard: dict[str, Any],
    ctx: dict[str, Any],
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    out_path: Path,
) -> None:
    models = scorecard["models"]
    order = ["M7", "M8a", "M8b", "M8"]
    labels = ["M7\n(100m Base)", "M8a\n(100m+PRISM+EVT)", "M8b\n(50m Base)", "M8\n(50m+PRISM+EVT)"]
    colors = [SLATE, RIVER, AMBER, TERRACOTTA]

    fig = plt.figure(figsize=(14.5, 9.6), dpi=180)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.05], wspace=0.28, hspace=0.34)

    # Panel A: Sealed 4 km Blind Holdouts + Post-2016 Temporal Holdout
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(3)
    w = 0.19
    metric_names = ["Sealed 4 km WSEO\n(n=639)", "Sealed 4 km USGS\n(n=23)", "Post-2016 WSEO\n(n=287)"]
    for idx, mk in enumerate(order):
        m = models[mk]
        vals = [
            m["outer_4km_wseo"]["medae_ft"],
            m["outer_4km_usgs"]["medae_ft"],
            m["temporal_post2016_wseo"]["medae_ft"],
        ]
        bars = ax_a.bar(x + (idx - 1.5) * w, vals, width=w * 0.92, color=colors[idx], label=mk, edgecolor=PAPER, linewidth=0.5)
        for b, v in zip(bars, vals):
            ax_a.text(b.get_x() + b.get_width() / 2.0, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=INK, fontweight="bold" if mk == "M8a" else "normal")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(metric_names, fontsize=8.5)
    ax_a.set_ylabel("Median Absolute Head Error (ft)")
    ax_a.set_ylim(0, 7.3)
    ax_a.grid(axis="y")
    ax_a.legend(frameon=False, ncol=4, loc="upper right", fontsize=8.0)
    ax_a.set_title("A. Blind Spatial & Temporal Holdout MedAE (Lower is Better)", loc="left", pad=8)

    # Panel B: Structural Physics & Grid Audit (D2 Flat Gap, Springs DTW, D1 Kelly Bias)
    ax_b = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(order))
    d2_vals = [models[mk]["grid_audit"]["d2_flat_gap_ft"] for mk in order]
    spr_vals = [models[mk]["springs"]["median_dtw_ft"] for mk in order]
    kelly_abs = [abs(models[mk]["grid_audit"]["d1_kelly_bias_outer_ft"]) for mk in order]

    bh = 0.25
    b1 = ax_b.barh(y_pos - bh, d2_vals, height=bh * 0.9, color=TERRACOTTA, label="D2 Flat Creek Gap (ft)")
    b2 = ax_b.barh(y_pos, spr_vals, height=bh * 0.9, color=RIVER, label="434 Springs Median DTW (ft)")
    b3 = ax_b.barh(y_pos + bh, [v * 10.0 for v in kelly_abs], height=bh * 0.9, color=MOSS, label="|D1 Kelly Outer Bias| x10 (ft)")
    for bars, raw_vals, fmt_s in [(b1, d2_vals, "{:.1f}"), (b2, spr_vals, "{:.1f}"), (b3, kelly_abs, "{:.2f} ft")]:
        for bar, rv in zip(bars, raw_vals):
            ax_b.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2.0, fmt_s.format(rv), va="center", ha="left", fontsize=7.4, color=INK)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(order, fontsize=8.8, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 122)
    ax_b.set_xlabel("Feet (D1 Kelly outer bias scaled 10x for legibility)")
    ax_b.grid(axis="x")
    ax_b.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax_b.set_title("B. Grid Audit & Springs Realism (50 m M8 Cuts D2 Gap by 12.2 ft)", loc="left", pad=8)

    # Panel C: Water Budget Shift (EVT vs DRN) + Seasonal EVT Wave
    ax_c = fig.add_subplot(gs[1, 0])
    x4 = np.arange(len(order))
    evt_ss = [models[mk]["water_budget_cfs"]["evt_out_cfs"] for mk in order]
    drn_ss = [models[mk]["water_budget_cfs"]["drn_out_cfs"] for mk in order]
    ax_c.bar(x4, evt_ss, width=0.52, color=MOSS, label="Differentiable MODFLOW EVT Outflow (cfs)")
    ax_c.bar(x4, drn_ss, width=0.52, bottom=evt_ss, color=AMBER, alpha=0.85, label="Topographic / Valley Seepage DRN (cfs)")
    for i, (ev, dr) in enumerate(zip(evt_ss, drn_ss)):
        if ev > 5:
            ax_c.text(i, ev / 2.0, f"{ev:.1f}", ha="center", va="center", color=PAPER, fontsize=8.0, fontweight="bold")
        ax_c.text(i, ev + dr / 2.0, f"{dr:.1f}", ha="center", va="center", color=PAPER, fontsize=8.0, fontweight="bold")
        ax_c.text(i, ev + dr + 2.5, f"Total {ev+dr:.1f}", ha="center", va="bottom", color=INK, fontsize=7.6)
    ax_c.set_xticks(x4)
    ax_c.set_xticklabels(labels, fontsize=8.0)
    ax_c.set_ylabel("Steady-State Outflow (cfs)")
    ax_c.set_ylim(0, 210)
    ax_c.grid(axis="y")
    ax_c.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax_c.set_title("C. Water Budget: Physical Riparian EVT Replaces Artificial Valley DRN", loc="left", pad=8)

    # Inset seasonal EVT wave for M8a & M8 (cleanly above the bars)
    ax_ins = ax_c.inset_axes([0.55, 0.66, 0.43, 0.31])
    ax_ins.set_facecolor(PAPER)
    qs = [1, 2, 3, 4]
    ev_m8a = models["M8a"]["clim_q_evt_cfs"]
    ev_m8 = models["M8"]["clim_q_evt_cfs"]
    ax_ins.plot(qs, ev_m8a, "-o", color=RIVER, lw=1.6, ms=4, label="M8a (100m)")
    ax_ins.plot(qs, ev_m8, "-s", color=TERRACOTTA, lw=1.6, ms=4, label="M8 (50m)")
    ax_ins.set_xticks(qs)
    ax_ins.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=7.0)
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.set_ylabel("EVT (cfs)", fontsize=7.0)
    ax_ins.set_title("Seasonal Climatology EVT", fontsize=7.6, pad=3)
    ax_ins.legend(frameon=False, fontsize=6.6, loc="upper left")
    ax_ins.grid(True, alpha=0.5)

    # Panel D: PRISM 800 m SWB Rain-Shadow Recharge Map
    ax_d = fig.add_subplot(gs[1, 1])
    pr = prism_mod.build_prism_grid_arrays(ctx)
    rch_mm_yr = np.where(ctx["act2d"], pr["swb_rch_annual_m_d"] * 1000.0 * 365.25, np.nan)
    xc_km = ctx["xc"] / 1000.0
    yc_km = ctx["yc"] / 1000.0
    extent = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]
    im = ax_d.imshow(rch_mm_yr, extent=extent, origin="upper", cmap=CMAP_PRISM, vmin=0, vmax=600, interpolation="nearest")
    overlay_rivers_and_landmarks(ax_d, riv_pts, landmarks_km, (extent[0], extent[1]), (extent[2], extent[3]), river_color=PAPER, label_size=6.8)
    format_km_axes(ax_d, (extent[0], extent[1]), (extent[2], extent[3]))
    cb = fig.colorbar(im, ax=ax_d, fraction=0.042, pad=0.02)
    cb.set_label("PRISM SWB Recharge (mm/yr)", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.2)
    ax_d.set_title("D. PRISM 800 m SWB Rain-Shadow Recharge (1991-2020 Normals)", loc="left", pad=8)

    fig.suptitle(
        "Project #4 (M8) 2x2 Factorial Ablation: PRISM 800 m SWB + Differentiable MODFLOW EVT vs 50 m Refinement",
        fontsize=12.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.012,
        "Sources: USGS NWIS (163 wells, 7 stream gauges), WSEO (3,350 wells; 4 km sealed spatial CV), PRISM Climate Group 800 m Normals (1991-2020), NHDPlus HR.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 2: Ensemble Head & Flow-Direction Uncertainty + Blind Calibration
# =============================================================================

def render_fig2_head_flow_uncertainty(
    summary: dict[str, Any],
    fields: Any,
    ctx: dict[str, Any],
    hillshade: np.ndarray,
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    out_path: Path,
) -> None:
    xc_km = ctx["xc"] / 1000.0
    yc_km = ctx["yc"] / 1000.0
    extent = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]

    fig = plt.figure(figsize=(16.5, 6.8), dpi=180)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 1.18], wspace=0.38)

    # Panel A: Water-Table 10th-90th Spread (ft)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(hillshade, extent=extent, origin="upper", cmap="gray", alpha=0.22, vmin=0.1, vmax=1.0)
    h_sp = fields["h_wt_spread_ft"]
    im_a = ax_a.imshow(h_sp, extent=extent, origin="upper", cmap=CMAP_AMBER_TERRA, vmin=0.0, vmax=35.0, alpha=0.88)
    overlay_rivers_and_landmarks(ax_a, riv_pts, landmarks_km, (extent[0], extent[1]), (extent[2], extent[3]), label_size=6.7)
    format_km_axes(ax_a, (extent[0], extent[1]), (extent[2], extent[3]))
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.042, pad=0.02, extend="max")
    cb_a.set_label("Water-Table 10th-90th Spread (ft)", fontsize=8.0)
    cb_a.ax.tick_params(labelsize=7.3)
    disc = summary["discretization_50m_vs_100m"]
    ax_a.text(
        0.03, 0.03,
        f"Valley Floor med std: {disc['valley_floor_param_std_med_ft']:.1f} ft\n"
        f"50m vs 100m med |dh|: {disc['valley_floor_med_abs_ft']:.1f} ft",
        transform=ax_a.transAxes, fontsize=7.4, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=RULE, alpha=0.92),
    )
    ax_a.set_title("A. Water-Table Uncertainty (p10-p90 Spread)", loc="left", pad=8)

    # Panel B: Flow-Direction Circular Std Dev (deg, Layer 2)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.imshow(hillshade, extent=extent, origin="upper", cmap="gray", alpha=0.22, vmin=0.1, vmax=1.0)
    az_sd = fields["az_std_l2_deg"]
    im_b = ax_b.imshow(az_sd, extent=extent, origin="upper", cmap=CMAP_AZIMUTH, vmin=0.0, vmax=50.0, alpha=0.88)
    # Sparse mean L2 flow arrows in alluvial valley
    az_m = fields["az_mean_l2_deg"]
    stride = 18
    RR, CC = np.mgrid[stride // 2 : ctx["nrow"] : stride, stride // 2 : ctx["ncol"] : stride]
    ok_q = ctx["act2d"][RR, CC] & np.isin(ctx["zone"][0][RR, CC], [1, 2, 3, 7, 8]) & np.isfinite(az_m[RR, CC])
    rad_q = np.radians(az_m[RR, CC][ok_q])
    ax_b.quiver(
        xc_km[CC[ok_q]], yc_km[RR[ok_q]],
        np.sin(rad_q), np.cos(rad_q),
        color=INK, alpha=0.55, scale=28, width=0.004, headwidth=3.2, zorder=5,
    )
    overlay_rivers_and_landmarks(ax_b, riv_pts, landmarks_km, (extent[0], extent[1]), (extent[2], extent[3]), label_size=6.7)
    format_km_axes(ax_b, (extent[0], extent[1]), (extent[2], extent[3]))
    ax_b.set_ylabel("")
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.042, pad=0.02, extend="max")
    cb_b.set_label("Flow-Direction Circular Std Dev (deg)", fontsize=8.0)
    cb_b.ax.tick_params(labelsize=7.3)
    vf = summary["regional_head_flow_uncertainty"]["Valley Floor (Alluvium)"]
    ax_b.text(
        0.03, 0.03,
        f"Valley Floor: {vf['pct_rock_solid_lt10deg']:.0f}% rock-solid (<10 deg)\n"
        f"Ambiguous (>35 deg): {vf['pct_ambiguous_gt35deg']:.1f}%",
        transform=ax_b.transAxes, fontsize=7.4, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=RULE, alpha=0.92),
    )
    ax_b.set_title("B. Flow-Direction Confidence (L2 Circular Std)", loc="left", pad=8)

    # Panel C: Sealed outer_test Blind Calibration Plot
    ax_c = fig.add_subplot(gs[0, 2])
    cw = summary["blind_outer_test_calibration"]["wseo"]
    cu = summary["blind_outer_test_calibration"]["usgs"]
    pw = summary["posterior_weighting"]

    nom = [p["nominal_pct"] for p in cw["calibration_curve"]]
    w_tot = [p["total_pred_pct"] for p in cw["calibration_curve"]]
    w_par = [p["parametric_only_pct"] for p in cw["calibration_curve"]]
    u_tot = [p["total_pred_pct"] for p in cu["calibration_curve"]]
    u_par = [p["parametric_only_pct"] for p in cu["calibration_curve"]]

    ax_c.plot([0, 100], [0, 100], "--", color=MUTED, lw=1.1, label="Ideal Calibration (1:1)")
    ax_c.fill_between([0, 100], [max(0, x - 8) for x in [0, 100]], [min(100, x + 8) for x in [0, 100]], color=RULE, alpha=0.25)
    ax_c.plot(nom, w_tot, "-o", color=RIVER, lw=2.2, ms=6, label=f"WSEO Total Pred (n={cw['n_outer_test']})")
    ax_c.plot(nom, u_tot, "-s", color=MOSS, lw=2.0, ms=5.5, label=f"USGS Total Pred (n={cu['n_outer_test']})")
    ax_c.plot(nom, w_par, ":^", color=TERRACOTTA, lw=1.6, ms=5, label="WSEO Parametric-Only")
    ax_c.plot(nom, u_par, ":v", color=AMBER, lw=1.5, ms=5, label="USGS Parametric-Only")

    ax_c.set_xlim(10, 98)
    ax_c.set_ylim(0, 102)
    ax_c.set_xlabel("Nominal Prediction Interval Coverage (%)")
    ax_c.set_ylabel("Empirical Blind outer_test Coverage (%)")
    ax_c.grid(True)
    ax_c.legend(frameon=False, loc="upper left", fontsize=7.6)

    det = summary["blind_outer_test_calibration"]["deterministic_comparison_outer_test"]
    box_txt = (
        f"Posterior ESS = {pw['ess']:.1f} (Zero outer_test leakage)\n"
        f"WSEO 80%/90% cov: {cw['total_pred_cov80_pct']:.1f}% / {cw['total_pred_cov90_pct']:.1f}%\n"
        f"USGS 80%/90% cov: {cu['total_pred_cov80_pct']:.1f}% / {cu['total_pred_cov90_pct']:.1f}%\n"
        f"CRPS (WSEO / USGS): {cw['crps_total_ft']:.2f} / {cu['crps_total_ft']:.2f} ft\n"
        f"Blind WSEO MedAE: Ens {det['EnsMean_wseo_medae_ft']:.2f} vs M8a {det['M8a_wseo_medae_ft']:.2f} / M7 {det['M7_wseo_medae_ft']:.2f} ft\n"
        f"Blind USGS MedAE: Ens {det['EnsMean_usgs_medae_ft']:.2f} vs M8a {det['M8a_usgs_medae_ft']:.2f} / M7 {det['M7_usgs_medae_ft']:.2f} ft"
    )
    ax_c.text(
        0.04, 0.04, box_txt, transform=ax_c.transAxes, fontsize=7.3, color=INK, family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=RULE, alpha=0.95),
    )
    ax_c.set_title("C. Sealed 4 km outer_test Blind Calibration", loc="left", pad=8)

    fig.suptitle(
        "64-Member Sobol GPU Flow Ensemble (M8a Base): Water-Table Spread, Flow-Direction Confidence & Blind Interval Calibration",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.005,
        "Posterior GLUE weights & observation noise sigma_obs calibrated strictly on inner_train + inner_val wells and paired-gauge river fluxes; tested blindly on sealed 4 km outer_test.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 3: PFAS Exceedance Probability, River Capture Fix & West Bank Risk
# =============================================================================

def render_fig3_pfas(
    summary: dict[str, Any],
    fields: Any,
    ctx: dict[str, Any],
    hillshade: np.ndarray,
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    out_path: Path,
) -> None:
    xc50_km = fields["xc_50"] / 1000.0
    yc50_km = fields["yc_50"] / 1000.0
    ext50 = [xc50_km[0] - 0.025, xc50_km[-1] + 0.025, yc50_km[-1] - 0.025, yc50_km[0] + 0.025]
    xc_km = ctx["xc"] / 1000.0
    yc_km = ctx["yc"] / 1000.0
    ext100 = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]

    xlim_p = (509.0, 526.0)
    ylim_p = (4802.0, 4831.0)

    fig = plt.figure(figsize=(16.4, 8.2), dpi=180)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.02, 1.02, 1.12], wspace=0.38, hspace=0.36)

    p4 = fields["pfas_prob4"] * 100.0
    p10 = fields["pfas_prob10"] * 100.0
    p50 = fields["pfas_p50"]

    # Panel A (spans 2 rows): P(PFAS >= 4 ppt)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.24, vmin=0.1, vmax=1.0)
    p4_m = np.where(p4 >= 2.0, p4, np.nan)
    im_a = ax_a.imshow(p4_m, extent=ext50, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.88)
    ax_a.contour(xc50_km, yc50_km, p4, levels=[10, 50, 90], colors=[RIVER, INK, TERRACOTTA], linewidths=[0.8, 1.1, 0.9], linestyles=["--", "-", "-"])
    overlay_rivers_and_landmarks(ax_a, riv_pts, landmarks_km, xlim_p, ylim_p, label_size=7.0)
    format_km_axes(ax_a, xlim_p, ylim_p)
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.044, pad=0.02)
    cb_a.set_label("P(PFAS >= 4 ppt EPA MCL) [%]", fontsize=8.0)
    cb_a.ax.tick_params(labelsize=7.3)
    pe_s = summary["pfas_ensemble_2026"]
    ax_a.text(
        0.03, 0.02,
        f"P(West Bank >= 4 ppt): {pe_s['p_west_bank_ge_4ppt']*100:.1f}%\n"
        f"Plume area (P>=50%): {pe_s['plume_area_p_ge4_gt50pct_km2']:.2f} km2",
        transform=ax_a.transAxes, fontsize=7.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=RULE, alpha=0.93),
    )
    ax_a.set_title("A. 2026 PFAS: P(>= 4 ppt) [Fixed Capture]", loc="left", pad=8)

    # Panel B (spans 2 rows): P(PFAS >= 10 ppt)
    ax_b = fig.add_subplot(gs[:, 1])
    ax_b.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.24, vmin=0.1, vmax=1.0)
    p10_m = np.where(p10 >= 2.0, p10, np.nan)
    im_b = ax_b.imshow(p10_m, extent=ext50, origin="upper", cmap=CMAP_AMBER_TERRA, vmin=0, vmax=100, alpha=0.88)
    ax_b.contour(xc50_km, yc50_km, p50, levels=[4.0, 10.0, 40.0], colors=[RIVER, INK, "#551208"], linewidths=[0.8, 1.0, 0.9])
    overlay_rivers_and_landmarks(ax_b, riv_pts, landmarks_km, xlim_p, ylim_p, label_size=7.0)
    format_km_axes(ax_b, xlim_p, ylim_p)
    ax_b.set_ylabel("")
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.044, pad=0.02)
    cb_b.set_label("P(PFAS >= 10 ppt) [%]", fontsize=8.0)
    cb_b.ax.tick_params(labelsize=7.3)
    ax_b.text(
        0.03, 0.02,
        f"P(West Bank >= 10 ppt): {pe_s['p_west_bank_ge_10ppt']*100:.1f}%\n"
        f"WB max p10/p50/p90: {pe_s['west_bank_max_ppt_p10_p50_p90'][0]:.1f} / {pe_s['west_bank_max_ppt_p10_p50_p90'][1]:.1f} / {pe_s['west_bank_max_ppt_p10_p50_p90'][2]:.1f} ppt",
        transform=ax_b.transAxes, fontsize=7.3, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=RULE, alpha=0.93),
    )
    ax_b.set_title("B. 2026 PFAS: P(>= 10 ppt) & p50 Contours", loc="left", pad=8)

    # Panel C (top right): River-Capture Histogram (snake_upper & spring_creek) + Unfixed vs Fixed Bug Diagnostic
    ax_c = fig.add_subplot(gs[0, 2])
    w = fields["weights"]
    su_c = fields["su_cap_pct"]
    sc_c = fields["sc_cap_pct"]
    diag = summary["pfas_bugfix_diagnostic_m8a"]

    ax_c.hist(su_c, bins=16, weights=w * 100.0, color=RIVER, alpha=0.72, edgecolor=PAPER, label="Ensemble: snake_upper (%)")
    ax_c.hist(sc_c, bins=12, weights=w * 100.0, color=MOSS, alpha=0.72, edgecolor=PAPER, label="Ensemble: spring_creek (%)")
    ax_c.axvline(diag["unfixed_2456"]["riv_cap_pct"]["snake_upper"], color=TERRACOTTA, ls="--", lw=1.8, label=f"Unfixed M8a SU ({diag['unfixed_2456']['riv_cap_pct']['snake_upper']:.1f}%)")
    ax_c.axvline(diag["fixed_124568"]["riv_cap_pct"]["snake_upper"], color=INK, ls="-", lw=1.8, label=f"Fixed M8a SU ({diag['fixed_124568']['riv_cap_pct']['snake_upper']:.1f}%)")
    ax_c.set_xlabel("Cumulative 2026 Plume Mass Captured by Reach (%)")
    ax_c.set_ylabel("Posterior Weight (%)")
    ax_c.grid(axis="y")
    ax_c.legend(frameon=False, fontsize=7.1, loc="upper center")
    ax_c.set_title("C. Gaining-Reach Capture Distribution (Bug Fix Effect)", loc="left", pad=8)

    # Panel D (bottom right): Unfixed vs Fixed Bug Impact & West Bank Crossing Distribution
    ax_d = fig.add_subplot(gs[1, 2])
    wb_arr = fields["wb_max_pfas_ppt"]
    cats = ["Unfixed M8a\n(2,4,5,6)", "Fixed M8a\n(+1,+8)", "Ensemble\np10", "Ensemble\np50", "Ensemble\np90"]
    vals_wb = [
        diag["unfixed_2456"]["west_bank_max_ppt"],
        diag["fixed_124568"]["west_bank_max_ppt"],
        pe_s["west_bank_max_ppt_p10_p50_p90"][0],
        pe_s["west_bank_max_ppt_p10_p50_p90"][1],
        pe_s["west_bank_max_ppt_p10_p50_p90"][2],
    ]
    bar_c = [TERRACOTTA, RIVER, MOSS, AMBER, "#7b341c"]
    bars = ax_d.bar(np.arange(len(cats)), vals_wb, width=0.58, color=bar_c, edgecolor=PAPER)
    ax_d.axhline(4.0, color=INK, ls="--", lw=1.1, label="EPA 4 ppt MCL")
    ax_d.axhline(10.0, color=TERRACOTTA, ls=":", lw=1.1, label="10 ppt Tier")
    for b, v in zip(bars, vals_wb):
        ax_d.text(b.get_x() + b.get_width() / 2.0, v + max(vals_wb) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_d.set_xticks(np.arange(len(cats)))
    ax_d.set_xticklabels(cats, fontsize=7.5)
    ax_d.set_ylabel("Peak West Bank 2026 PFAS (ppt)")
    ax_d.set_ylim(0, max(vals_wb) * 1.18 + 5.0)
    ax_d.grid(axis="y")
    ax_d.legend(frameon=False, fontsize=7.2, loc="upper right")
    ax_d.set_title("D. West Bank Crossing Sensitivity (Unfixed vs Fixed)", loc="left", pad=8)

    fig.suptitle(
        "64-Member 3D Airport PFAS Transport Ensemble (1979-2026, Fixed is_gaining_reach: snake_upper & spring_creek)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "Sources: JAC / USGS PFAS monitoring (2020-2025, 11 wells), Trihydro Sep 2025 residential sampling, Wright (2013) USGS SIR 2013-5117. Fixed gaining RIV capture includes groups 1,2,4,5,6,8.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 4: Valley Nitrate Probability Maps + 3 Hotspot Insets
# =============================================================================

def render_fig4_nitrate(
    summary: dict[str, Any],
    fields: Any,
    ctx: dict[str, Any],
    hillshade: np.ndarray,
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    out_path: Path,
) -> None:
    xc_km = ctx["xc"] / 1000.0
    yc_km = ctx["yc"] / 1000.0
    ext100 = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]

    p2 = fields["no3_prob2"] * 100.0
    p10 = fields["no3_prob10"] * 100.0

    insets = [
        ("Wilson / Fish Creek", (506.0, 516.5), (4813.0, 4827.5)),
        ("South Park / Pub Place", (513.5, 522.0), (4803.0, 4812.5)),
        ("Hoback Junction", (516.0, 523.5), (4794.0, 4802.0)),
    ]

    fig = plt.figure(figsize=(16.0, 8.6), dpi=180)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.35, 1.0, 1.0], wspace=0.34, hspace=0.36)

    # Panel A (full left column): Valley-wide P(NO3-N >= 2 mg/L)
    ax_v = fig.add_subplot(gs[:, 0])
    ax_v.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.25, vmin=0.1, vmax=1.0)
    p2_m = np.where(p2 >= 2.0, p2, np.nan)
    im_v = ax_v.imshow(p2_m, extent=ext100, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.88)
    ax_v.contour(xc_km, yc_km, p10, levels=[10, 50], colors=[TERRACOTTA, "#4e1107"], linewidths=[0.9, 1.2])
    overlay_rivers_and_landmarks(ax_v, riv_pts, landmarks_km, (ext100[0], ext100[1]), (ext100[2], ext100[3]), label_size=6.9)
    for title_i, xl, yl in insets:
        rect = Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], fill=False, edgecolor=INK, lw=1.1, ls="--", zorder=8)
        ax_v.add_patch(rect)
    format_km_axes(ax_v, (ext100[0], ext100[1]), (ext100[2], ext100[3]))
    cb_v = fig.colorbar(im_v, ax=ax_v, fraction=0.042, pad=0.02)
    cb_v.set_label("P(NO3-N >= 2 mg/L) [%]", fontsize=8.0)
    cb_v.ax.tick_params(labelsize=7.3)
    ax_v.set_title("A. Valley 2026 NO3-N: P(>=2) & P(>=10 mg/L)", loc="left", pad=8)

    # 3 Hotspot Insets + Summary Bar Chart in bottom-right
    inset_slots = [gs[0, 1], gs[0, 2], gs[1, 1]]
    sub_stats = summary["nitrate_ensemble_2026"]["subregions"]
    panel_letters = ["B", "C", "D"]
    for idx, (title_i, xl, yl) in enumerate(insets):
        ax_i = fig.add_subplot(inset_slots[idx])
        ax_i.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.25, vmin=0.1, vmax=1.0)
        ax_i.imshow(p2_m, extent=ext100, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.88)
        if np.nanmax(p10) >= 10.0:
            ax_i.contour(xc_km, yc_km, p10, levels=[10, 50], colors=[TERRACOTTA, "#4e1107"], linewidths=[1.0, 1.4])
        overlay_rivers_and_landmarks(ax_i, riv_pts, landmarks_km, xl, yl, label_size=7.0)
        format_km_axes(ax_i, xl, yl)
        st = sub_stats[title_i]
        ax_i.text(
            0.03, 0.03,
            f"Peak p50/p90: {st['p50_peak_mgl']:.1f} / {st['p90_peak_mgl']:.1f} mg/L\n"
            f"Max P(>=10): {st['max_prob_ge10']*100:.0f}% | Area(P>=2>50%): {st['area_p_ge2_gt50pct_km2']:.2f} km2",
            transform=ax_i.transAxes, fontsize=7.0, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=PAPER, edgecolor=RULE, alpha=0.92),
        )
        ax_i.set_title(f"{panel_letters[idx]}. Inset: {title_i}", loc="left", pad=7)

    # Panel E (bottom right): Sub-Region Nitrate Peak & Exceedance Area Comparison
    ax_e = fig.add_subplot(gs[1, 2])
    rnames = list(sub_stats.keys())
    y_idx = np.arange(len(rnames))
    p50_pk = [sub_stats[k]["p50_peak_mgl"] for k in rnames]
    p90_pk = [sub_stats[k]["p90_peak_mgl"] for k in rnames]
    ax_e.barh(y_idx + 0.16, p90_pk, height=0.30, color=TERRACOTTA, alpha=0.82, label="p90 Peak NO3-N (mg/L)")
    ax_e.barh(y_idx - 0.16, p50_pk, height=0.30, color=RIVER, label="p50 Peak NO3-N (mg/L)")
    ax_e.axvline(2.0, color=AMBER, ls="--", lw=1.0, label="2 mg/L Elevated")
    ax_e.axvline(10.0, color=INK, ls=":", lw=1.2, label="10 mg/L EPA MCL")
    for i, (v50, v90) in enumerate(zip(p50_pk, p90_pk)):
        ax_e.text(v90 + 0.35, i + 0.16, f"{v90:.1f}", va="center", fontsize=7.4, color=TERRACOTTA, fontweight="bold")
        ax_e.text(v50 + 0.35, i - 0.16, f"{v50:.1f}", va="center", fontsize=7.4, color=RIVER)
    ax_e.set_yticks(y_idx)
    ax_e.set_yticklabels(rnames, fontsize=8.0)
    ax_e.invert_yaxis()
    ax_e.set_xlabel("Shallow Drinking-Water Aquifer NO3-N (mg/L)")
    ax_e.set_xlim(0, max(max(p90_pk) * 1.22, 12.0))
    ax_e.grid(axis="x")
    ax_e.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax_e.set_title("E. Regional Peak NO3-N Uncertainty (p50 vs p90)", loc="left", pad=7)

    fig.suptitle(
        "64-Member Valley-Wide Nitrate (NO3-N) Transport Ensemble (2,590 Septic & Point Sources, 1986-2026)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "Sources: Teton County WFS/SWF Septic Inventory (2018), TCD 2022 Septic Effluent Study (14.5 kg N/yr), WSEO unsewered domestic wells, Teton County WQMP (2024).",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 5: Optimal Next-20 Well-Testing Targets Map (PFAS & Nitrate, PII-Free)
# =============================================================================

def render_fig5_next20(
    next20: dict[str, Any],
    fields: Any,
    ctx: dict[str, Any],
    hillshade: np.ndarray,
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    out_path: Path,
) -> None:
    tr_wgs_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    xc_km = ctx["xc"] / 1000.0
    yc_km = ctx["yc"] / 1000.0
    ext100 = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]
    xc50_km = fields["xc_50"] / 1000.0
    yc50_km = fields["yc_50"] / 1000.0
    ext50 = [xc50_km[0] - 0.025, xc50_km[-1] + 0.025, yc50_km[-1] - 0.025, yc50_km[0] + 0.025]

    fig = plt.figure(figsize=(14.6, 7.6), dpi=180)
    gs = GridSpec(1, 2, figure=fig, wspace=0.22)
    halo = [pe.withStroke(linewidth=2.2, foreground=PAPER, alpha=0.95)]

    # Panel A: Top-20 PFAS Well-Testing Targets
    ax_a = fig.add_subplot(gs[0, 0])
    xlim_a = (509.0, 526.0)
    ylim_a = (4802.0, 4831.0)
    ax_a.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.22, vmin=0.1, vmax=1.0)
    p4_m = np.where(fields["pfas_prob4"] >= 0.02, fields["pfas_prob4"] * 100.0, np.nan)
    ax_a.imshow(p4_m, extent=ext50, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.55)
    overlay_rivers_and_landmarks(ax_a, riv_pts, landmarks_km, xlim_a, ylim_a, label_size=6.8)

    voi_top5_ids = {t["cell_id"] for t in next20["top10_pfas_west_bank_voi"][:5]}
    xs_p, ys_p, sz_p, col_p, rks_p = [], [], [], [], []
    for t in next20["top20_pfas"]:
        ux, uy = tr_wgs_utm.transform(t["lon"], t["lat"])
        xs_p.append(ux / 1000.0)
        ys_p.append(uy / 1000.0)
        sz_p.append(48.0 + 18.0 * math.log2(2.0 + t["n_dom_wells_1km"]))
        col_p.append(t["west_bank_voi_pct"])
        rks_p.append(t["rank"])
    sc_a = ax_a.scatter(xs_p, ys_p, s=sz_p, c=col_p, cmap=CMAP_AMBER_TERRA, vmin=0, vmax=max(max(col_p), 25.0), edgecolors=INK, linewidths=0.9, zorder=8)
    for t, xp, yp in zip(next20["top20_pfas"], xs_p, ys_p):
        if t["cell_id"] in voi_top5_ids:
            ax_a.scatter([xp], [yp], s=210, facecolors="none", edgecolors=TERRACOTTA, linewidths=1.8, zorder=9)
        ax_a.text(xp, yp, str(t["rank"]), ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK, path_effects=halo, zorder=10)
    cb_a = fig.colorbar(sc_a, ax=ax_a, fraction=0.042, pad=0.02)
    cb_a.set_label("West Bank Crossing VOI (% Variance Explained)", fontsize=7.8)
    cb_a.ax.tick_params(labelsize=7.2)
    format_km_axes(ax_a, xlim_a, ylim_a)
    ax_a.set_title("A. Top-20 Optimal PFAS Well-Testing Cells (1 km, PII-Free)", loc="left", pad=8)

    # Panel B: Top-20 Nitrate Well-Testing Targets
    ax_b = fig.add_subplot(gs[0, 1])
    xlim_b = (505.0, 534.0)
    ylim_b = (4792.0, 4833.0)
    ax_b.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.22, vmin=0.1, vmax=1.0)
    p2_m = np.where(fields["no3_prob2"] >= 0.02, fields["no3_prob2"] * 100.0, np.nan)
    ax_b.imshow(p2_m, extent=ext100, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.58)
    overlay_rivers_and_landmarks(ax_b, riv_pts, landmarks_km, xlim_b, ylim_b, label_size=6.8)

    xs_n, ys_n, sz_n, col_n = [], [], [], []
    for t in next20["top20_nitrate"]:
        ux, uy = tr_wgs_utm.transform(t["lon"], t["lat"])
        xs_n.append(ux / 1000.0)
        ys_n.append(uy / 1000.0)
        sz_n.append(48.0 + 18.0 * math.log2(2.0 + t["n_dom_wells_1km"]))
        col_n.append(t["p_ge_2mgl"] * 100.0)
    sc_b = ax_b.scatter(xs_n, ys_n, s=sz_n, c=col_n, cmap=CMAP_AMBER_TERRA, vmin=0, vmax=100, edgecolors=INK, linewidths=0.9, zorder=8)
    for t, xn, yn in zip(next20["top20_nitrate"], xs_n, ys_n):
        ax_b.text(xn, yn, str(t["rank"]), ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK, path_effects=halo, zorder=10)
    cb_b = fig.colorbar(sc_b, ax=ax_b, fraction=0.042, pad=0.02)
    cb_b.set_label("Cell P(NO3-N >= 2 mg/L) [%]", fontsize=7.8)
    cb_b.ax.tick_params(labelsize=7.2)
    format_km_axes(ax_b, xlim_b, ylim_b)
    ax_b.set_title("B. Top-20 Optimal Nitrate Well-Testing Cells (1 km, PII-Free)", loc="left", pad=8)

    fig.suptitle(
        "Optimal Next-20 Well-Testing Targets: Decision Entropy x Domestic Exposure & West Bank Crossing VOI",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "Strict Zero-PII: 1 km UTM cells and WSEO domestic well counts only (no homeowner names or street numbers). Terracotta rings in Panel A denote Top-5 West Bank VOI sentinels.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Standalone Single-Panel High-DPI Web Figures (13 figures for #model-testing)
# =============================================================================

def render_standalone_web_figures(
    scorecard: dict[str, Any],
    summary: dict[str, Any],
    fields: Any,
    ctx: dict[str, Any],
    hillshade: np.ndarray,
    riv_pts: dict[int, tuple[np.ndarray, np.ndarray]],
    landmarks_km: list[tuple[str, float, float]],
    out_dir: Path,
) -> None:
    """Render 13 crisp single-panel (or clean chart-only) figures at 180 DPI for #model-testing."""
    xc_km = ctx["xc"] / 1000.0
    yc_km = ctx["yc"] / 1000.0
    ext100 = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]
    xc50_km = fields["xc_50"] / 1000.0
    yc50_km = fields["yc_50"] / 1000.0
    ext50 = [xc50_km[0] - 0.025, xc50_km[-1] + 0.025, yc50_km[-1] - 0.025, yc50_km[0] + 0.025]

    models = scorecard["models"]
    order = ["M7", "M8a", "M8b", "M8"]
    labels = ["M7\n(100m)", "M8a\n(100m+P+E)", "M8b\n(50m)", "M8\n(50m+P+E)"]
    colors = [SLATE, RIVER, AMBER, TERRACOTTA]

    # 1. fig1_m8_ablation_charts.png (1x3 chart-only ablation scorecard)
    fig = plt.figure(figsize=(16.6, 5.6), dpi=180)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.22, 1.08, 1.18], wspace=0.28)

    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(3)
    w = 0.205
    metric_names = ["Sealed 4 km WSEO\n(n=639)", "Sealed 4 km USGS\n(n=23)", "Post-2016 WSEO\n(n=287)"]
    for idx, mk in enumerate(order):
        m = models[mk]
        vals = [
            m["outer_4km_wseo"]["medae_ft"],
            m["outer_4km_usgs"]["medae_ft"],
            m["temporal_post2016_wseo"]["medae_ft"],
        ]
        bars = ax_a.bar(x + (idx - 1.5) * w, vals, width=w * 0.88, color=colors[idx], label=mk, edgecolor=PAPER, linewidth=0.5)
        for b, v in zip(bars, vals):
            ax_a.text(b.get_x() + b.get_width() / 2.0, v + 0.11, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, color=INK, fontweight="bold" if mk == "M8a" else "normal")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(metric_names, fontsize=8.4)
    ax_a.set_ylabel("Median Absolute Head Error (ft)", fontsize=8.8)
    ax_a.set_ylim(0, 7.6)
    ax_a.grid(axis="y")
    ax_a.legend(frameon=False, ncol=4, loc="upper right", fontsize=8.0)
    ax_a.set_title("A. Blind Spatial & Temporal MedAE", loc="left", pad=8, fontsize=10.5)

    ax_b = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(order))
    d2_vals = [models[mk]["grid_audit"]["d2_flat_gap_ft"] for mk in order]
    spr_vals = [models[mk]["springs"]["median_dtw_ft"] for mk in order]
    kelly_abs = [abs(models[mk]["grid_audit"]["d1_kelly_bias_outer_ft"]) for mk in order]
    bh = 0.24
    b1 = ax_b.barh(y_pos - bh, d2_vals, height=bh * 0.88, color=TERRACOTTA, label="D2 Flat Creek Gap (ft)")
    b2 = ax_b.barh(y_pos, spr_vals, height=bh * 0.88, color=RIVER, label="434 Springs Median DTW (ft)")
    b3 = ax_b.barh(y_pos + bh, [v * 10.0 for v in kelly_abs], height=bh * 0.88, color=MOSS, label="|D1 Kelly Outer Bias| x10")
    for bars, raw_vals, fmt_s in [(b1, d2_vals, "{:.1f}"), (b2, spr_vals, "{:.1f}"), (b3, kelly_abs, "{:.2f} ft")]:
        for bar, rv in zip(bars, raw_vals):
            ax_b.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2.0, fmt_s.format(rv), va="center", ha="left", fontsize=7.5, color=INK)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(order, fontsize=9.0, fontweight="bold")
    ax_b.set_ylim(4.45, -0.55)
    ax_b.set_xlim(0, 128)
    ax_b.set_xlabel("Feet (D1 Kelly outer bias scaled 10x)", fontsize=8.6)
    ax_b.grid(axis="x")
    ax_b.legend(frameon=False, loc="lower center", ncol=1, fontsize=7.5, bbox_to_anchor=(0.56, 0.01))
    ax_b.set_title("B. Grid Audit & Springs Realism", loc="left", pad=8, fontsize=10.5)

    ax_c = fig.add_subplot(gs[0, 2])
    x4 = np.arange(len(order))
    evt_ss = [models[mk]["water_budget_cfs"]["evt_out_cfs"] for mk in order]
    drn_ss = [models[mk]["water_budget_cfs"]["drn_out_cfs"] for mk in order]
    ax_c.bar(x4, evt_ss, width=0.52, color=MOSS, label="MODFLOW EVT (cfs)")
    ax_c.bar(x4, drn_ss, width=0.52, bottom=evt_ss, color=AMBER, alpha=0.85, label="Valley Seepage DRN (cfs)")
    for i, (ev, dr) in enumerate(zip(evt_ss, drn_ss)):
        if ev > 5:
            ax_c.text(i, ev / 2.0, f"{ev:.1f}", ha="center", va="center", color=PAPER, fontsize=8.0, fontweight="bold")
        ax_c.text(i, ev + dr / 2.0, f"{dr:.1f}", ha="center", va="center", color=PAPER, fontsize=8.0, fontweight="bold")
        ax_c.text(i, ev + dr + 2.8, f"{ev+dr:.1f}", ha="center", va="bottom", color=INK, fontsize=7.8)
    ax_c.set_xticks(x4)
    ax_c.set_xticklabels(labels, fontsize=8.0)
    ax_c.set_ylabel("Steady-State Outflow (cfs)", fontsize=8.8)
    ax_c.set_ylim(0, 222)
    ax_c.grid(axis="y")
    ax_c.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax_c.set_title("C. Water Budget: EVT Replaces Valley DRN", loc="left", pad=8, fontsize=10.5)

    ax_ins = ax_c.inset_axes([0.62, 0.65, 0.36, 0.31])
    ax_ins.set_facecolor(PAPER)
    qs = [1, 2, 3, 4]
    ax_ins.plot(qs, models["M8a"]["clim_q_evt_cfs"], "-o", color=RIVER, lw=1.6, ms=3.8, label="M8a")
    ax_ins.plot(qs, models["M8"]["clim_q_evt_cfs"], "-s", color=TERRACOTTA, lw=1.6, ms=3.8, label="M8")
    ax_ins.set_xticks(qs)
    ax_ins.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=7.0)
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.set_ylabel("EVT (cfs)", fontsize=7.0)
    ax_ins.set_title("Seasonal EVT", fontsize=7.6, pad=2)
    ax_ins.legend(frameon=False, fontsize=6.6, loc="upper left")
    ax_ins.grid(True, alpha=0.5)

    fig.suptitle(
        "M8 2x2 Factorial Ablation Scorecard: PRISM 800 m SWB + Differentiable EVT vs 50 m Refinement",
        fontsize=12.2, fontweight="bold", y=1.01,
    )
    fig.text(
        0.5, -0.025,
        "Sources: USGS NWIS (163 wells, 7 gauges), WSEO (3,350 wells; 4 km sealed spatial CV), PRISM 800 m Normals (1991-2020), NHDPlus HR.",
        ha="center", fontsize=8.0, color=MUTED,
    )
    fig.savefig(out_dir / "fig1_m8_ablation_charts.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. fig1b_prism_recharge.png (standalone PRISM 800 m SWB Rain-Shadow Recharge map)
    pr = prism_mod.build_prism_grid_arrays(ctx)
    rch_mm_yr = np.where(ctx["act2d"], pr["swb_rch_annual_m_d"] * 1000.0 * 365.25, np.nan)
    fig, ax = plt.subplots(figsize=(8.4, 9.6), dpi=180)
    im = ax.imshow(rch_mm_yr, extent=ext100, origin="upper", cmap=CMAP_PRISM, vmin=0, vmax=600, interpolation="nearest")
    overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, (ext100[0], ext100[1]), (ext100[2], ext100[3]), river_color=PAPER, label_size=8.2)
    format_km_axes(ax, (ext100[0], ext100[1]), (ext100[2], ext100[3]))
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025, extend="max")
    cb.set_label("PRISM 800 m SWB Annual Diffuse Recharge (mm/yr)", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    ax.set_title("PRISM 800 m Soil-Water-Balance Rain-Shadow Recharge (1991-2020 Normals)", loc="left", pad=10, fontsize=11.0)
    fig.text(
        0.5, 0.005,
        "West-side Teton Range snowpack recharge contrasts with the dry Gros Ventre rain shadow;\nresampled onto the 100 m M8a groundwater grid.",
        ha="center", fontsize=8.0, color=MUTED,
    )
    fig.savefig(out_dir / "fig1b_prism_recharge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. fig2a_wt_uncertainty.png (standalone Water-Table Uncertainty p10-p90 Spread map)
    disc = summary["discretization_50m_vs_100m"]
    fig, ax = plt.subplots(figsize=(8.4, 9.6), dpi=180)
    ax.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.22, vmin=0.1, vmax=1.0)
    im = ax.imshow(fields["h_wt_spread_ft"], extent=ext100, origin="upper", cmap=CMAP_AMBER_TERRA, vmin=0.0, vmax=35.0, alpha=0.88)
    overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, (ext100[0], ext100[1]), (ext100[2], ext100[3]), label_size=8.2)
    format_km_axes(ax, (ext100[0], ext100[1]), (ext100[2], ext100[3]))
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025, extend="max")
    cb.set_label("Water-Table 10th-90th Percentile Spread (ft)", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    ax.text(
        0.03, 0.025,
        f"Valley Floor med parametric std: {disc['valley_floor_param_std_med_ft']:.2f} ft\n"
        f"50 m vs 100 m discretization |dh|: {disc['valley_floor_med_abs_ft']:.2f} ft",
        transform=ax.transAxes, fontsize=8.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=RULE, alpha=0.94),
    )
    ax.set_title("64-Member Sobol Ensemble: Water-Table Uncertainty (p10-p90 Spread)", loc="left", pad=10, fontsize=11.0)
    fig.text(
        0.5, 0.005,
        "Posterior-weighted spread across 38 converged M8a Sobol members (ESS = 24.0; zero outer_test leakage).\nValley alluvium is tightly constrained; steep foothills carry wider uncertainty.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_dir / "fig2a_wt_uncertainty.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. fig2b_flow_dir_confidence.png (standalone Flow-Direction Circular Std Dev L2 map + velocity arrows)
    vf = summary["regional_head_flow_uncertainty"]["Valley Floor (Alluvium)"]
    fig, ax = plt.subplots(figsize=(8.4, 9.6), dpi=180)
    ax.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.22, vmin=0.1, vmax=1.0)
    im = ax.imshow(fields["az_std_l2_deg"], extent=ext100, origin="upper", cmap=CMAP_AZIMUTH, vmin=0.0, vmax=50.0, alpha=0.88)
    az_m = fields["az_mean_l2_deg"]
    stride = 16
    RR, CC = np.mgrid[stride // 2 : ctx["nrow"] : stride, stride // 2 : ctx["ncol"] : stride]
    ok_q = ctx["act2d"][RR, CC] & np.isin(ctx["zone"][0][RR, CC], [1, 2, 3, 7, 8]) & np.isfinite(az_m[RR, CC])
    rad_q = np.radians(az_m[RR, CC][ok_q])
    ax.quiver(
        xc_km[CC[ok_q]], yc_km[RR[ok_q]],
        np.sin(rad_q), np.cos(rad_q),
        color=INK, alpha=0.58, scale=28, width=0.0038, headwidth=3.2, zorder=5,
    )
    overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, (ext100[0], ext100[1]), (ext100[2], ext100[3]), label_size=8.2)
    format_km_axes(ax, (ext100[0], ext100[1]), (ext100[2], ext100[3]))
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025, extend="max")
    cb.set_label("Layer 2 Flow-Direction Circular Std Dev (degrees)", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    ax.text(
        0.03, 0.025,
        f"Valley Floor: {vf['pct_rock_solid_lt10deg']:.0f}% rock-solid (<10 deg SD)\n"
        f"Ambiguous divides (>35 deg SD): {vf['pct_ambiguous_gt35deg']:.1f}%",
        transform=ax.transAxes, fontsize=8.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=RULE, alpha=0.94),
    )
    ax.set_title("64-Member Sobol Ensemble: Flow-Direction Confidence (L2 Circular Std)", loc="left", pad=10, fontsize=11.0)
    fig.text(
        0.5, 0.005,
        "Black arrows show posterior-mean Layer 2 flow azimuth across valley alluvium & terraces.\nLow circular SD confirms rock-solid plume transport directions.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_dir / "fig2b_flow_dir_confidence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 5. fig2c_blind_calibration.png (standalone Sealed 4 km outer_test Blind Calibration chart)
    cw = summary["blind_outer_test_calibration"]["wseo"]
    cu = summary["blind_outer_test_calibration"]["usgs"]
    pw = summary["posterior_weighting"]
    det = summary["blind_outer_test_calibration"]["deterministic_comparison_outer_test"]
    nom = [p["nominal_pct"] for p in cw["calibration_curve"]]
    w_tot = [p["total_pred_pct"] for p in cw["calibration_curve"]]
    w_par = [p["parametric_only_pct"] for p in cw["calibration_curve"]]
    u_tot = [p["total_pred_pct"] for p in cu["calibration_curve"]]
    u_par = [p["parametric_only_pct"] for p in cu["calibration_curve"]]

    fig, ax = plt.subplots(figsize=(9.8, 6.2), dpi=180)
    ax.plot([0, 100], [0, 100], "--", color=MUTED, lw=1.3, label="Ideal 1:1 Calibration")
    ax.fill_between([0, 100], [max(0, v - 8) for v in [0, 100]], [min(100, v + 8) for v in [0, 100]], color=RULE, alpha=0.28, label="±8% Calibration Band")
    ax.plot(nom, w_tot, "-o", color=RIVER, lw=2.4, ms=6.5, label=f"WSEO Total Predictive (n={cw['n_outer_test']})")
    ax.plot(nom, u_tot, "-s", color=MOSS, lw=2.2, ms=6.0, label=f"USGS Total Predictive (n={cu['n_outer_test']})")
    ax.plot(nom, w_par, ":^", color=TERRACOTTA, lw=1.8, ms=5.5, label="WSEO Parametric-Only (Under-Dispersed)")
    ax.plot(nom, u_par, ":v", color=AMBER, lw=1.7, ms=5.5, label="USGS Parametric-Only (Under-Dispersed)")
    ax.set_xlim(10, 98)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Nominal Prediction Interval Coverage (%)", fontsize=9.5)
    ax.set_ylabel("Empirical Blind outer_test Coverage (%)", fontsize=9.5)
    ax.grid(True)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    box_txt = (
        f"Posterior ESS = {pw['ess']:.1f} (Zero outer_test leakage)\n"
        f"WSEO 80% / 90% cov: {cw['total_pred_cov80_pct']:.1f}% / {cw['total_pred_cov90_pct']:.1f}%\n"
        f"USGS 80% / 90% cov: {cu['total_pred_cov80_pct']:.1f}% / {cu['total_pred_cov90_pct']:.1f}%\n"
        f"CRPS (WSEO / USGS): {cw['crps_total_ft']:.2f} / {cu['crps_total_ft']:.2f} ft\n"
        f"Blind WSEO MedAE: Ens {det['EnsMean_wseo_medae_ft']:.2f} vs M8a {det['M8a_wseo_medae_ft']:.2f} / M7 {det['M7_wseo_medae_ft']:.2f} ft\n"
        f"Blind USGS MedAE: Ens {det['EnsMean_usgs_medae_ft']:.2f} vs M8a {det['M8a_usgs_medae_ft']:.2f} / M7 {det['M7_usgs_medae_ft']:.2f} ft"
    )
    ax.text(
        0.47, 0.39, box_txt, transform=ax.transAxes, fontsize=7.8, color=INK, family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PAPER, edgecolor=RULE, alpha=0.96),
    )
    ax.set_title("Sealed 4 km outer_test Blind Predictive Interval Calibration", loc="left", pad=10, fontsize=11.5)
    fig.text(
        0.5, 0.008,
        "Posterior GLUE weights and sigma_obs calibrated strictly on inner_train + inner_val; evaluated blindly on sealed 4 km outer_test vault.",
        ha="center", fontsize=8.0, color=MUTED,
    )
    fig.savefig(out_dir / "fig2c_blind_calibration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 6. fig3a_pfas_prob4.png (standalone 2026 PFAS P(>=4 ppt) map, spacious xlim=(507.5, 527.5))
    xlim_p = (507.5, 527.5)
    ylim_p = (4802.0, 4831.0)
    p4 = fields["pfas_prob4"] * 100.0
    p10 = fields["pfas_prob10"] * 100.0
    p50 = fields["pfas_p50"]
    pe_s = summary["pfas_ensemble_2026"]

    fig, ax = plt.subplots(figsize=(8.4, 9.6), dpi=180)
    ax.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.24, vmin=0.1, vmax=1.0)
    p4_m = np.where(p4 >= 2.0, p4, np.nan)
    im = ax.imshow(p4_m, extent=ext50, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.88)
    ax.contour(xc50_km, yc50_km, p4, levels=[10, 50, 90], colors=[RIVER, INK, TERRACOTTA], linewidths=[0.9, 1.2, 1.0], linestyles=["--", "-", "-"])
    overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, xlim_p, ylim_p, label_size=8.4)
    format_km_axes(ax, xlim_p, ylim_p)
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cb.set_label("P(PFAS >= 4 ppt EPA MCL) [%]", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    ax.text(
        0.03, 0.025,
        f"P(West Bank >= 4 ppt): {pe_s['p_west_bank_ge_4ppt']*100:.1f}%\n"
        f"Plume area (P >= 50%): {pe_s['plume_area_p_ge4_gt50pct_km2']:.2f} km2\n"
        f"Contours: 10% (dashed), 50% (black), 90% (terracotta)",
        transform=ax.transAxes, fontsize=8.3, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=RULE, alpha=0.94),
    )
    ax.set_title("2026 Airport PFAS: Exceedance Probability P(>= 4 ppt EPA MCL)", loc="left", pad=10, fontsize=11.0)
    fig.text(
        0.5, 0.005,
        "64-member 3D transport ensemble (1979-2026, fixed gaining-reach capture groups 1,2,4,5,6,8).\nSources: JAC/USGS (2020-2025), Trihydro Sep 2025.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_dir / "fig3a_pfas_prob4.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 7. fig3b_pfas_prob10.png (standalone 2026 PFAS P(>=10 ppt) & p50 contours map)
    fig, ax = plt.subplots(figsize=(8.4, 9.6), dpi=180)
    ax.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.24, vmin=0.1, vmax=1.0)
    p10_m = np.where(p10 >= 2.0, p10, np.nan)
    im = ax.imshow(p10_m, extent=ext50, origin="upper", cmap=CMAP_AMBER_TERRA, vmin=0, vmax=100, alpha=0.88)
    ax.contour(xc50_km, yc50_km, p50, levels=[4.0, 10.0, 40.0], colors=[RIVER, INK, "#551208"], linewidths=[0.9, 1.15, 1.0])
    overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, xlim_p, ylim_p, label_size=8.4)
    format_km_axes(ax, xlim_p, ylim_p)
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cb.set_label("P(PFAS >= 10 ppt) [%]", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    ax.text(
        0.03, 0.025,
        f"P(West Bank >= 10 ppt): {pe_s['p_west_bank_ge_10ppt']*100:.1f}%\n"
        f"WB max p10/p50/p90: {pe_s['west_bank_max_ppt_p10_p50_p90'][0]:.1f} / {pe_s['west_bank_max_ppt_p10_p50_p90'][1]:.1f} / {pe_s['west_bank_max_ppt_p10_p50_p90'][2]:.1f} ppt\n"
        f"Median (p50) contours: 4, 10, 40 ppt",
        transform=ax.transAxes, fontsize=8.2, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=RULE, alpha=0.94),
    )
    ax.set_title("2026 Airport PFAS: P(>= 10 ppt) & Median (p50) Contours", loc="left", pad=10, fontsize=11.0)
    fig.text(
        0.5, 0.01,
        "Higher-tier 10 ppt exceedance probability with posterior-median (p50) concentration contours at 4, 10, and 40 ppt.",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_dir / "fig3b_pfas_prob10.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 8. fig3c_pfas_capture_diag.png (2-panel river-capture histogram + West Bank crossing sensitivity chart)
    fig = plt.figure(figsize=(13.6, 5.4), dpi=180)
    gs = GridSpec(1, 2, figure=fig, wspace=0.26)
    w_ens = fields["weights"]
    su_c = fields["su_cap_pct"]
    sc_c = fields["sc_cap_pct"]
    diag = summary["pfas_bugfix_diagnostic_m8a"]

    ax_c = fig.add_subplot(gs[0, 0])
    ax_c.hist(su_c, bins=16, weights=w_ens * 100.0, color=RIVER, alpha=0.72, edgecolor=PAPER, label="Ensemble: snake_upper (%)")
    ax_c.hist(sc_c, bins=12, weights=w_ens * 100.0, color=MOSS, alpha=0.72, edgecolor=PAPER, label="Ensemble: spring_creek (%)")
    ax_c.axvline(diag["unfixed_2456"]["riv_cap_pct"]["snake_upper"], color=TERRACOTTA, ls="--", lw=2.0, label=f"Unfixed M8a SU ({diag['unfixed_2456']['riv_cap_pct']['snake_upper']:.1f}%)")
    ax_c.axvline(diag["fixed_124568"]["riv_cap_pct"]["snake_upper"], color=INK, ls="-", lw=2.0, label=f"Fixed M8a SU ({diag['fixed_124568']['riv_cap_pct']['snake_upper']:.1f}%)")
    ax_c.set_xlabel("Cumulative 2026 Plume Mass Captured by Reach (%)", fontsize=9.0)
    ax_c.set_ylabel("Posterior Weight (%)", fontsize=9.0)
    ax_c.grid(axis="y")
    ax_c.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_c.set_title("A. Gaining-Reach River Capture Distribution (Bug-Fix Effect)", loc="left", pad=8, fontsize=10.5)

    ax_d = fig.add_subplot(gs[0, 1])
    cats = ["Unfixed M8a\n(2,4,5,6)", "Fixed M8a\n(+1,+8)", "Ensemble\np10", "Ensemble\np50", "Ensemble\np90"]
    vals_wb = [
        diag["unfixed_2456"]["west_bank_max_ppt"],
        diag["fixed_124568"]["west_bank_max_ppt"],
        pe_s["west_bank_max_ppt_p10_p50_p90"][0],
        pe_s["west_bank_max_ppt_p10_p50_p90"][1],
        pe_s["west_bank_max_ppt_p10_p50_p90"][2],
    ]
    bar_c = [TERRACOTTA, RIVER, MOSS, AMBER, "#7b341c"]
    bars = ax_d.bar(np.arange(len(cats)), vals_wb, width=0.56, color=bar_c, edgecolor=PAPER)
    ax_d.axhline(4.0, color=INK, ls="--", lw=1.2, label="EPA 4 ppt MCL")
    ax_d.axhline(10.0, color=TERRACOTTA, ls=":", lw=1.2, label="10 ppt Tier")
    for b, v in zip(bars, vals_wb):
        ax_d.text(b.get_x() + b.get_width() / 2.0, v + max(vals_wb) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_d.set_xticks(np.arange(len(cats)))
    ax_d.set_xticklabels(cats, fontsize=8.4)
    ax_d.set_ylabel("Peak West Bank 2026 PFAS (ppt)", fontsize=9.0)
    ax_d.set_ylim(0, max(vals_wb) * 1.18 + 6.0)
    ax_d.grid(axis="y")
    ax_d.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax_d.set_title("B. West Bank Crossing Sensitivity (Unfixed vs Fixed)", loc="left", pad=8, fontsize=10.5)

    fig.suptitle(
        "Airport PFAS River-Capture Audit & West Bank Under-River Crossing Sensitivity",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.text(
        0.5, -0.025,
        "Fixing is_gaining_reach to include snake_upper (group 1) & spring_creek (group 8) raises river capture 6.4x and cuts deterministic West Bank peak by 62%.",
        ha="center", fontsize=8.0, color=MUTED,
    )
    fig.savefig(out_dir / "fig3c_pfas_capture_diag.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 9. fig4a_nitrate_valley.png (standalone Valley 2026 NO3-N P(>=2) & P(>=10) map)
    p2_no3 = fields["no3_prob2"] * 100.0
    p10_no3 = fields["no3_prob10"] * 100.0
    p2_m = np.where(p2_no3 >= 2.0, p2_no3, np.nan)
    insets = [
        ("Wilson / Fish Creek", "fig4b_nitrate_wilson.png", (506.0, 516.5), (4813.0, 4827.5), (8.2, 9.4)),
        ("South Park / Pub Place", "fig4c_nitrate_south_park.png", (513.5, 522.0), (4803.0, 4812.5), (8.4, 8.6)),
        ("Hoback Junction", "fig4d_nitrate_hoback.png", (516.0, 523.5), (4794.0, 4802.0), (8.4, 8.4)),
    ]

    fig, ax = plt.subplots(figsize=(8.4, 9.6), dpi=180)
    ax.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.25, vmin=0.1, vmax=1.0)
    im = ax.imshow(p2_m, extent=ext100, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.88)
    ax.contour(xc_km, yc_km, p10_no3, levels=[10, 50], colors=[TERRACOTTA, "#4e1107"], linewidths=[1.0, 1.35])
    overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, (ext100[0], ext100[1]), (ext100[2], ext100[3]), label_size=8.2)
    for title_i, _fname, xl, yl, _fsize in insets:
        rect = Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], fill=False, edgecolor=INK, lw=1.25, ls="--", zorder=8)
        ax.add_patch(rect)
    format_km_axes(ax, (ext100[0], ext100[1]), (ext100[2], ext100[3]))
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    cb.set_label("P(NO3-N >= 2 mg/L Elevated) [%]", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.2)
    ax.set_title("Valley 2026 Nitrate (NO3-N): P(>= 2 mg/L) & P(>= 10 mg/L) Contours", loc="left", pad=10, fontsize=10.8)
    fig.text(
        0.5, 0.005,
        "2,590 mapped septic & point sources (1986-2026) across 64 Sobol members.\nDashed boxes mark zoomed hotspot panels (Wilson, South Park, Hoback).",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_dir / "fig4a_nitrate_valley.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 10-12. fig4b_nitrate_wilson.png, fig4c_nitrate_south_park.png, fig4d_nitrate_hoback.png
    sub_stats = summary["nitrate_ensemble_2026"]["subregions"]
    for title_i, fname, xl, yl, fsize in insets:
        fig, ax = plt.subplots(figsize=fsize, dpi=180)
        ax.imshow(hillshade, extent=ext100, origin="upper", cmap="gray", alpha=0.25, vmin=0.1, vmax=1.0)
        im = ax.imshow(p2_m, extent=ext100, origin="upper", cmap=CMAP_RIVER_TERRA, vmin=0, vmax=100, alpha=0.88)
        if np.nanmax(p10_no3) >= 10.0:
            ax.contour(xc_km, yc_km, p10_no3, levels=[10, 50], colors=[TERRACOTTA, "#4e1107"], linewidths=[1.1, 1.5])
        overlay_rivers_and_landmarks(ax, riv_pts, landmarks_km, xl, yl, label_size=8.6)
        format_km_axes(ax, xl, yl)
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
        cb.set_label("P(NO3-N >= 2 mg/L) [%]", fontsize=8.8)
        cb.ax.tick_params(labelsize=8.0)
        st = sub_stats[title_i]
        ax.text(
            0.03, 0.03,
            f"Peak p50 / p90: {st['p50_peak_mgl']:.1f} / {st['p90_peak_mgl']:.1f} mg/L\n"
            f"Max P(>= 10 mg/L): {st['max_prob_ge10']*100:.0f}% | Area (P>=2 > 50%): {st['area_p_ge2_gt50pct_km2']:.2f} km2",
            transform=ax.transAxes, fontsize=8.3, color=INK,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=PAPER, edgecolor=RULE, alpha=0.94),
        )
        ax.set_title(f"2026 Nitrate (NO3-N) Hotspot: {title_i}", loc="left", pad=10, fontsize=11.2)
        fig.text(
            0.5, 0.005,
            "Shallow drinking-water aquifer exceedance probability P(>= 2 mg/L)\nwith terracotta P(>= 10 mg/L EPA MCL) contours at 10% and 50%.",
            ha="center", fontsize=7.8, color=MUTED,
        )
        fig.savefig(out_dir / fname, dpi=180, bbox_inches="tight")
        plt.close(fig)

    # 13. fig4e_nitrate_regional_bars.png (standalone Regional Peak NO3-N Uncertainty p50 vs p90 chart)
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=180)
    rnames = list(sub_stats.keys())
    y_idx = np.arange(len(rnames))
    p50_pk = [sub_stats[k]["p50_peak_mgl"] for k in rnames]
    p90_pk = [sub_stats[k]["p90_peak_mgl"] for k in rnames]
    ax.barh(y_idx + 0.17, p90_pk, height=0.32, color=TERRACOTTA, alpha=0.84, label="p90 Peak NO3-N (mg/L)")
    ax.barh(y_idx - 0.17, p50_pk, height=0.32, color=RIVER, label="p50 Peak NO3-N (mg/L)")
    ax.axvline(2.0, color=AMBER, ls="--", lw=1.2, label="2 mg/L Elevated Anthropogenic")
    ax.axvline(10.0, color=INK, ls=":", lw=1.4, label="10 mg/L EPA Drinking-Water MCL")
    for i, (v50, v90) in enumerate(zip(p50_pk, p90_pk)):
        ax.text(v90 + 0.35, i + 0.17, f"{v90:.1f} mg/L", va="center", fontsize=8.3, color=TERRACOTTA, fontweight="bold")
        ax.text(v50 + 0.35, i - 0.17, f"{v50:.1f} mg/L", va="center", fontsize=8.3, color=RIVER)
    ax.set_yticks(y_idx)
    ax.set_yticklabels(rnames, fontsize=9.2, fontweight="semibold")
    ax.invert_yaxis()
    ax.set_xlabel("Shallow Drinking-Water Aquifer Peak NO3-N (mg/L)", fontsize=9.2)
    ax.set_xlim(0, max(max(p90_pk) * 1.24, 12.5))
    ax.grid(axis="x")
    ax.legend(frameon=False, fontsize=8.3, loc="lower right")
    ax.set_title("Regional Peak Nitrate (NO3-N) Ensemble Uncertainty: Median (p50) vs 90th Percentile (p90)", loc="left", pad=10, fontsize=11.0)
    fig.text(
        0.5, 0.01,
        "Sources: Teton County WFS/SWF Septic Inventory (2018), TCD 2022 Septic Effluent Study (14.5 kg N/yr), WSEO unsewered domestic wells, Teton County WQMP (2024).",
        ha="center", fontsize=7.8, color=MUTED,
    )
    fig.savefig(out_dir / "fig4e_nitrate_regional_bars.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# HTML Report Builder (Self-Contained Tufte Warm-Paper Editorial)
# =============================================================================

def esc(v: Any) -> str:
    return html.escape(str(v if v is not None else "--"))


def fmt(v: Any, d: int = 2) -> str:
    if v is None:
        return "--"
    try:
        return f"{float(v):.{d}f}"
    except Exception:
        return esc(v)


def render_html_report(
    scorecard: dict[str, Any],
    summary: dict[str, Any],
    next20: dict[str, Any],
    out_path: Path,
) -> None:
    models = scorecard["models"]
    pw = summary["posterior_weighting"]
    cw = summary["blind_outer_test_calibration"]["wseo"]
    cu = summary["blind_outer_test_calibration"]["usgs"]
    det = summary["blind_outer_test_calibration"]["deterministic_comparison_outer_test"]
    disc = summary["discretization_50m_vs_100m"]
    diag = summary["pfas_bugfix_diagnostic_m8a"]
    pfas_s = summary["pfas_ensemble_2026"]
    no3_s = summary["nitrate_ensemble_2026"]

    # Table 1: M8 2x2 Ablation
    ab_rows = []
    for mk, desc in [
        ("M7", "100 m + Orographic Ramp (Baseline)"),
        ("M8a", "100 m + PRISM 800 m SWB + EVT (Ensemble Base)"),
        ("M8b", "50 m + Orographic Ramp"),
        ("M8", "50 m + PRISM 800 m SWB + EVT"),
    ]:
        m = models[mk]
        cls = ' class="row-hi"' if mk == "M8a" else ""
        ab_rows.append(
            f"<tr{cls}><td><strong>{esc(mk)}</strong><br><span class='sub'>{esc(desc)}</span></td>"
            f"<td class='num'>{fmt(m['outer_4km_wseo']['medae_ft'])} / {fmt(m['outer_4km_wseo']['rmse_ft'], 1)}</td>"
            f"<td class='num'>{fmt(m['outer_4km_usgs']['medae_ft'])} / {fmt(m['outer_4km_usgs']['rmse_ft'], 1)}</td>"
            f"<td class='num'>{fmt(m['temporal_post2016_wseo']['medae_ft'])}</td>"
            f"<td class='num'>{fmt(m['springs']['median_dtw_ft'], 1)} ft</td>"
            f"<td class='num'>{fmt(m['grid_audit']['d2_flat_gap_ft'], 1)} ft</td>"
            f"<td class='num'>{fmt(m['grid_audit']['d1_kelly_bias_outer_ft'], 2)} ft</td>"
            f"<td class='num'>{fmt(m['water_budget_cfs']['evt_out_cfs'], 1)} / {fmt(m['water_budget_cfs']['drn_out_cfs'], 1)}</td></tr>"
        )

    # Table 2: Regional Head/Flow Uncertainty + 50 m Cross-Check
    reg_rows = []
    for rname, r in summary["regional_head_flow_uncertainty"].items():
        reg_rows.append(
            f"<tr><td><strong>{esc(rname)}</strong></td>"
            f"<td class='num'>{fmt(r['area_km2'], 1)}</td>"
            f"<td class='num'>{fmt(r['h_wt_std_median_ft'], 2)}</td>"
            f"<td class='num'>{fmt(r['h_wt_p10_p90_median_ft'], 1)} / {fmt(r['h_wt_p10_p90_p90_ft'], 1)}</td>"
            f"<td class='num'>{fmt(r['az_l2_circ_std_median_deg'], 1)}&deg;</td>"
            f"<td class='num'>{fmt(r['pct_rock_solid_lt10deg'], 1)}% / {fmt(r['pct_ambiguous_gt35deg'], 1)}%</td>"
            f"<td class='num'>{fmt(r['darcy_l2_median_ft_d'], 2)} ({fmt(r['darcy_l2_iqr_median_ft_d'], 2)})</td>"
            f"<td class='num'>{fmt(r['discretization_50m_vs_100m_med_abs_ft'], 2)} ft ({fmt(r['ratio_disc_to_param_std'], 2)}x)</td></tr>"
        )

    # Table 3: 11 JAC PFAS Wells
    jac_rows = []
    for w in pfas_s["jac_wells_11"]:
        jac_rows.append(
            f"<tr><td><strong>{esc(w['well_id'])}</strong> ({esc(w['layer'])})</td>"
            f"<td>{esc(w['role'])}</td>"
            f"<td>{esc(w['observed_pfas'])}</td>"
            f"<td class='num'>{fmt(w['ens_2020_p10_ppt'], 1)} / <strong>{fmt(w['ens_2020_p50_ppt'], 1)}</strong> / {fmt(w['ens_2020_p90_ppt'], 1)}</td>"
            f"<td class='num'>{fmt(w['ens_2025_p50_ppt'], 1)}</td>"
            f"<td class='num'>{fmt(w['ens_2026_p50_ppt'], 1)} ({fmt(w['ens_2026_p90_ppt'], 1)})</td>"
            f"<td class='num'>{fmt(w['p_2026_ge4ppt'] * 100.0, 1)}%</td></tr>"
        )

    # Table 4: Valley Nitrate Sub-Regions
    no3_rows = []
    for sname, s in no3_s["subregions"].items():
        a2 = s["area_ge2_p10_p50_p90_km2"]
        a10 = s["area_ge10_p10_p50_p90_km2"]
        no3_rows.append(
            f"<tr><td><strong>{esc(sname)}</strong></td>"
            f"<td class='num'>{fmt(s['p50_peak_mgl'], 2)} / <strong>{fmt(s['p90_peak_mgl'], 2)}</strong></td>"
            f"<td class='num'>{fmt(s['max_prob_ge2'] * 100.0, 1)}%</td>"
            f"<td class='num'>{fmt(s['max_prob_ge10'] * 100.0, 1)}%</td>"
            f"<td class='num'>{fmt(a2[0], 2)} / {fmt(a2[1], 2)} / {fmt(a2[2], 2)}</td>"
            f"<td class='num'>{fmt(a10[0], 2)} / {fmt(a10[1], 2)} / {fmt(a10[2], 2)}</td></tr>"
        )

    # Table 5A: Top-20 PFAS Targets
    pfas_t_rows = []
    for t in next20["top20_pfas"]:
        pfas_t_rows.append(
            f"<tr><td class='num'><strong>{t['rank']}</strong></td>"
            f"<td class='mono'>{esc(t['cell_id'])}</td>"
            f"<td>{esc(t['region'])}<br><span class='sub'>{esc(t['road_corridor'])}</span></td>"
            f"<td class='num mono'>{fmt(t['lat'], 4)}, {fmt(t['lon'], 4)}</td>"
            f"<td class='num'>{t['n_dom_wells_1km']}</td>"
            f"<td class='mono sub'>{esc(', '.join(t['sample_permit_ids']))}</td>"
            f"<td class='num'>{fmt(t['p_ge_4ppt'] * 100.0, 1)}% / {fmt(t['p_ge_10ppt'] * 100.0, 1)}%</td>"
            f"<td class='num'>{fmt(t['p50_ppt'], 1)} / {fmt(t['p90_ppt'], 1)}</td>"
            f"<td class='num'><strong>{fmt(t['score'], 2)}</strong></td>"
            f"<td class='num'>{fmt(t['west_bank_voi_pct'], 1)}%</td></tr>"
        )

    # Table 5B: Top-20 Nitrate Targets
    no3_t_rows = []
    for t in next20["top20_nitrate"]:
        no3_t_rows.append(
            f"<tr><td class='num'><strong>{t['rank']}</strong></td>"
            f"<td class='mono'>{esc(t['cell_id'])}</td>"
            f"<td>{esc(t['region'])}<br><span class='sub'>{esc(t['road_corridor'])}</span></td>"
            f"<td class='num mono'>{fmt(t['lat'], 4)}, {fmt(t['lon'], 4)}</td>"
            f"<td class='num'>{t['n_dom_wells_1km']}</td>"
            f"<td class='mono sub'>{esc(', '.join(t['sample_permit_ids']))}</td>"
            f"<td class='num'>{fmt(t['p_ge_2mgl'] * 100.0, 1)}% / {fmt(t['p_ge_5mgl'] * 100.0, 1)}% / {fmt(t['p_ge_10mgl'] * 100.0, 1)}%</td>"
            f"<td class='num'>{fmt(t['p50_mgl'], 2)} / {fmt(t['p90_mgl'], 2)}</td>"
            f"<td class='num'><strong>{fmt(t['score'], 2)}</strong></td></tr>"
        )

    # Table 5C: Top-20 Head / Flow-Direction Targets
    hd_t_rows = []
    for t in next20["top20_head_flow"]:
        hd_t_rows.append(
            f"<tr><td class='num'><strong>{t['rank']}</strong></td>"
            f"<td class='mono'>{esc(t['cell_id'])}</td>"
            f"<td>{esc(t['region'])}<br><span class='sub'>{esc(t['road_corridor'])}</span></td>"
            f"<td class='num mono'>{fmt(t['lat'], 4)}, {fmt(t['lon'], 4)}</td>"
            f"<td class='num'>{t['n_dom_wells_1km']}</td>"
            f"<td class='mono sub'>{esc(', '.join(t['sample_permit_ids']))}</td>"
            f"<td class='num'>{fmt(t['h_p10_p90_spread_ft'], 1)} ft</td>"
            f"<td class='num'>{fmt(t['az_circ_std_deg'], 1)}&deg;</td>"
            f"<td class='num'>{fmt(t['plume_corr_pfas'], 2)} / {fmt(t['plume_corr_no3'], 2)}</td>"
            f"<td class='num'><strong>{fmt(t['score'], 1)}</strong></td></tr>"
        )

    # West Bank VOI Top-5 callout
    voi_rows = []
    for t in next20["top10_pfas_west_bank_voi"][:5]:
        voi_rows.append(
            f"<tr><td class='num'><strong>#{t['voi_rank']}</strong></td>"
            f"<td class='mono'>{esc(t['cell_id'])}</td>"
            f"<td>{esc(t['region'])} &mdash; {esc(t['road_corridor'])}</td>"
            f"<td class='num'>{t['n_dom_wells_1km']}</td>"
            f"<td class='num'>{fmt(t['p_ge_4ppt'] * 100.0, 1)}%</td>"
            f"<td class='num'><strong>{fmt(t['west_bank_voi_pct'], 1)}%</strong></td></tr>"
        )

    rc = pfas_s["river_capture_pct_p10_p50_p90"]
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jackson Hole M8 64-Member GPU Ensemble Uncertainty &amp; Next-20 Testing Report</title>
<style>
  :root {{
    --paper: {PAPER};
    --surface: {SURFACE};
    --ink: {INK};
    --muted: {MUTED};
    --rule: {RULE};
    --river: {RIVER};
    --terracotta: {TERRACOTTA};
    --moss: {MOSS};
    --amber: {AMBER};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.55;
    font-size: 15px;
  }}
  main {{
    max-width: 1260px;
    margin: 0 auto;
    padding: 36px 28px 64px;
  }}
  header {{
    border-bottom: 2px solid var(--ink);
    padding-bottom: 18px;
    margin-bottom: 26px;
  }}
  .kicker {{
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--river);
    font-weight: 700;
    margin-bottom: 6px;
  }}
  h1 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 31px;
    line-height: 1.18;
    margin: 0 0 10px;
    font-weight: 600;
  }}
  .lede {{
    color: var(--muted);
    font-size: 15.5px;
    max-width: 920px;
    margin: 0;
  }}
  .meta-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    margin-top: 12px;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin: 22px 0 32px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-top: 3px solid var(--river);
    padding: 14px 16px;
  }}
  .kpi.terra {{ border-top-color: var(--terracotta); }}
  .kpi.moss {{ border-top-color: var(--moss); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    font-weight: 600;
  }}
  .kpi-val {{
    font-size: 23px;
    font-weight: 700;
    margin: 4px 0 2px;
    font-variant-numeric: tabular-nums;
  }}
  .kpi-sub {{
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  h2 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 22px;
    margin: 38px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--rule);
    font-weight: 600;
  }}
  h3 {{
    font-size: 15px;
    margin: 22px 0 8px;
    color: var(--river);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  figure {{
    margin: 18px 0 26px;
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 12px;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  figcaption {{
    font-size: 12.5px;
    color: var(--muted);
    margin-top: 9px;
    line-height: 1.45;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0 24px;
    font-size: 13px;
    background: var(--surface);
    border: 1px solid var(--rule);
  }}
  th {{
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1.5px solid var(--ink);
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    background: #f1eee7;
  }}
  td {{
    padding: 7.5px 10px;
    border-bottom: 1px solid #e6e0d5;
    vertical-align: top;
  }}
  tr.row-hi {{ background: #eef3f6; }}
  .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
  }}
  .sub {{
    font-size: 11.5px;
    color: var(--muted);
  }}
  .callout {{
    background: #f3efe6;
    border-left: 4px solid var(--terracotta);
    padding: 12px 16px;
    margin: 16px 0 22px;
    font-size: 14px;
  }}
  .callout.moss {{ border-left-color: var(--moss); }}
  .callout.river {{ border-left-color: var(--river); }}
  footer {{
    margin-top: 44px;
    padding-top: 16px;
    border-top: 1px solid var(--rule);
    font-size: 12px;
    color: var(--muted);
  }}
</style>
</head>
<body>
<main>
  <header>
    <div class="kicker">Teton County / Jackson Hole 3D Groundwater &amp; Transport Ensemble &middot; Project #1</div>
    <h1>64-Member Sobol GPU Ensemble: Hydrogeologic Uncertainty, Contaminant Exceedance Probabilities &amp; Optimal Next-20 Well-Testing Targets</h1>
    <p class="lede">
      Bayesian-tempered Sobol ensemble built on <strong>M8a</strong> (100 m 6-layer 3D finite-volume flow + PRISM 800 m SWB rain-shadow recharge + Differentiable MODFLOW EVT),
      strictly preserving live M7 production files, enforcing zero leakage onto sealed 4 km blind holdouts, fixing gaining-reach river capture on <code>snake_upper</code> and <code>spring_creek</code>,
      and ranking strictly PII-free well-testing priorities across Jackson Hole.
    </p>
    <div class="meta-bar">
      <span>Generated: {esc(summary['generated_at'])}</span>
      <span>GPU: {esc(summary['gpu_device'])}</span>
      <span>Converged Members: {summary['ensemble_design']['n_converged']}/{summary['ensemble_design']['n_members']} (MB &lt; 0.05%)</span>
      <span>Effective Sample Size: ESS = {fmt(pw['ess'], 1)}</span>
      <span>Wall Time: {fmt(summary['total_wall_seconds'] / 60.0, 1)} min</span>
      <span>Peak VRAM: {fmt(summary['peak_vram_gb'], 2)} GB</span>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Blind Sealed WSEO (n={cw['n_outer_test']})</div>
      <div class="kpi-val">{fmt(det['EnsMean_wseo_medae_ft'], 2)} ft</div>
      <div class="kpi-sub">MedAE (vs M8a {fmt(det['M8a_wseo_medae_ft'], 2)}, M7 {fmt(det['M7_wseo_medae_ft'], 2)}) &middot; 80/90% cov: {fmt(cw['total_pred_cov80_pct'], 1)}% / {fmt(cw['total_pred_cov90_pct'], 1)}%</div>
    </div>
    <div class="kpi moss">
      <div class="kpi-label">Blind Sealed USGS (n={cu['n_outer_test']})</div>
      <div class="kpi-val">{fmt(det['EnsMean_usgs_medae_ft'], 2)} ft</div>
      <div class="kpi-sub">MedAE (vs M8a {fmt(det['M8a_usgs_medae_ft'], 2)}, M7 {fmt(det['M7_usgs_medae_ft'], 2)}) &middot; 80/90% cov: {fmt(cu['total_pred_cov80_pct'], 1)}% / {fmt(cu['total_pred_cov90_pct'], 1)}%</div>
    </div>
    <div class="kpi terra">
      <div class="kpi-label">PFAS Gaining-Reach Bug Fix</div>
      <div class="kpi-val">{fmt(diag['unfixed_2456']['riv_cap_pct']['snake_upper'], 1)}% &rarr; {fmt(diag['fixed_124568']['riv_cap_pct']['snake_upper'], 1)}%</div>
      <div class="kpi-sub">snake_upper capture (+spring_creek {fmt(diag['fixed_124568']['riv_cap_pct']['spring_creek'], 1)}%); WB max {fmt(diag['unfixed_2456']['west_bank_max_ppt'], 1)} &rarr; {fmt(diag['fixed_124568']['west_bank_max_ppt'], 1)} ppt</div>
    </div>
    <div class="kpi amber">
      <div class="kpi-label">West Bank PFAS Crossing Risk</div>
      <div class="kpi-val">{fmt(pfas_s['p_west_bank_ge_4ppt'] * 100.0, 1)}% / {fmt(pfas_s['p_west_bank_ge_10ppt'] * 100.0, 1)}%</div>
      <div class="kpi-sub">P(WB &ge; 4 ppt) / P(WB &ge; 10 ppt) &middot; Peak p50/p90: {fmt(pfas_s['west_bank_max_ppt_p10_p50_p90'][1], 1)} / {fmt(pfas_s['west_bank_max_ppt_p10_p50_p90'][2], 1)} ppt</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Valley Floor Spread vs 50 m Grid</div>
      <div class="kpi-val">{fmt(disc['valley_floor_param_std_med_ft'], 2)} vs {fmt(disc['valley_floor_med_abs_ft'], 2)} ft</div>
      <div class="kpi-sub">Median parametric std vs |M8 (50 m) &minus; M8a (100 m)| discretization error</div>
    </div>
  </section>

  <h2>1. Phase A Recap: M8 2&times;2 Factorial Ablation Scorecard</h2>
  <p>
    Before launching the 64-member Sobol ensemble, Phase A isolated the effects of <strong>PRISM 800 m SWB rain-shadow recharge + Differentiable MODFLOW EVT</strong> versus
    <strong>50 m grid refinement</strong>. <strong>M8a</strong> (100 m + PRISM + EVT) achieved the best blind holdout accuracy on both sealed 4 km benchmarks
    (<code>5.55 ft</code> WSEO, <code>5.57 ft</code> USGS), replacing ~75 cfs of artificial valley seepage drains with physically grounded riparian EVT, while <strong>M8</strong> (50 m + PRISM + EVT)
    cut the D2 Flat Creek/Gros Ventre stage gap by <code>12.2 ft</code> and improved mountain-front springs and D1 Kelly fan bias.
  </p>
  <figure>
    <img src="fig1_m8_ablation.png" alt="M8 2x2 Factorial Ablation Scorecard">
    <figcaption><strong>Figure 1.</strong> Standardized 2&times;2 factorial ablation comparing M7, M8a, M8b, and M8 across sealed 4 km blind holdouts, grid-audit checkpoints, steady-state &amp; seasonal EVT/DRN water budgets, and the PRISM 800 m SWB recharge field.</figcaption>
  </figure>
  <table>
    <thead>
      <tr>
        <th>Model Variant</th>
        <th class="num">Outer 4 km WSEO<br>MedAE / RMSE (ft)</th>
        <th class="num">Outer 4 km USGS<br>MedAE / RMSE (ft)</th>
        <th class="num">Post-2016 WSEO<br>MedAE (ft)</th>
        <th class="num">434 Springs<br>Med DTW</th>
        <th class="num">D2 Flat<br>Gap</th>
        <th class="num">D1 Kelly<br>Outer Bias</th>
        <th class="num">SS Outflow (cfs)<br>EVT / DRN</th>
      </tr>
    </thead>
    <tbody>
      {''.join(ab_rows)}
    </tbody>
  </table>

  <h2>2. Ensemble Water-Table Spread, Flow-Direction Confidence &amp; Blind Calibration</h2>
  <div class="callout moss">
    <strong>Zero-Leakage Guarantee:</strong> Tempered GLUE weights (<code>ESS = {fmt(pw['ess'], 1)}</code>, <code>T = {fmt(pw['temperature_T'], 4)}</code>) and observation/sub-grid noise
    (<code>&sigma;_obs</code>: WSEO valley <code>{fmt(cw['sigma_obs_valley_ft'], 2)} ft</code> / foothill <code>{fmt(cw['sigma_obs_foothill_ft'], 2)} ft</code>; USGS <code>{fmt(cu['sigma_obs_global_ft'], 2)} ft</code>)
    were calibrated strictly on <code>inner_train + inner_val</code> wells and 6 paired-gauge river balances. Sealed <code>outer_test</code> (<code>n=639</code> WSEO, <code>n=23</code> USGS) was evaluated strictly blind:
    total predictive 80%/90% intervals cover <strong>{fmt(cw['total_pred_cov80_pct'], 1)}% / {fmt(cw['total_pred_cov90_pct'], 1)}%</strong> of sealed WSEO wells (CRPS = <code>{fmt(cw['crps_total_ft'], 2)} ft</code>)
    and <strong>{fmt(cu['total_pred_cov80_pct'], 1)}% / {fmt(cu['total_pred_cov90_pct'], 1)}%</strong> of sealed USGS wells (CRPS = <code>{fmt(cu['crps_total_ft'], 2)} ft</code>).
  </div>
  <figure>
    <img src="fig2_ensemble_head_flow_uncertainty.png" alt="Ensemble Water-Table Spread, Flow-Direction Confidence, and Blind Calibration">
    <figcaption><strong>Figure 2.</strong> Posterior weighted 10th&ndash;90th percentile water-table spread (Panel A), Layer-2 flow-direction circular standard deviation with mean vectors (Panel B), and blind prediction-interval calibration on sealed 4 km <code>outer_test</code> wells (Panel C).</figcaption>
  </figure>
  <table>
    <thead>
      <tr>
        <th>Valley Region</th>
        <th class="num">Area (km&sup2;)</th>
        <th class="num">WT Std<br>Med (ft)</th>
        <th class="num">WT p10&ndash;p90<br>Med / p90 (ft)</th>
        <th class="num">L2 Azimuth<br>Circ Std</th>
        <th class="num">Rock-Solid (&lt;10&deg;) /<br>Ambiguous (&gt;35&deg;)</th>
        <th class="num">L2 Darcy Speed<br>Med (IQR) ft/d</th>
        <th class="num">|M8 50m &minus; M8a 100m|<br>Med (Ratio to Std)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(reg_rows)}
    </tbody>
  </table>

  <h2>3. 3D Airport PFAS Transport Ensemble &amp; Gaining-Reach Bug-Fix Impact</h2>
  <div class="callout">
    <strong>Critical Physics Fix (<code>is_gaining_reach</code>):</strong> Previous production runs omitted Group <code>1</code> (<code>snake_upper</code>) and Group <code>8</code> (<code>spring_creek</code>) from
    full Layer-1 gaining-reach river capture even where <code>Q_riv &lt; 0</code>. Fixing <code>is_gaining_reach</code> to include <code>(1, 2, 4, 5, 6, 8)</code> on baseline M8a increases
    <code>snake_upper</code> PFAS capture from <strong>{fmt(diag['unfixed_2456']['riv_cap_pct']['snake_upper'], 2)}% &rarr; {fmt(diag['fixed_124568']['riv_cap_pct']['snake_upper'], 2)}%</strong>
    (and <code>spring_creek</code> from {fmt(diag['unfixed_2456']['riv_cap_pct']['spring_creek'], 2)}% &rarr; {fmt(diag['fixed_124568']['riv_cap_pct']['spring_creek'], 2)}%),
    raising total river capture from {fmt(diag['unfixed_2456']['state_pct']['river_captured'], 1)}% to <strong>{fmt(diag['fixed_124568']['state_pct']['river_captured'], 1)}%</strong> and cutting peak modeled West Bank concentration by more than half
    (<code>{fmt(diag['unfixed_2456']['west_bank_max_ppt'], 1)} &rarr; {fmt(diag['fixed_124568']['west_bank_max_ppt'], 1)} ppt</code>). Across the 64-member ensemble,
    <code>snake_upper</code> captures <strong>{fmt(rc['snake_upper'][0], 1)}%&ndash;{fmt(rc['snake_upper'][2], 1)}%</strong> (p50 = {fmt(rc['snake_upper'][1], 1)}%),
    <code>spring_creek</code> captures <strong>{fmt(rc['spring_creek'][0], 1)}%&ndash;{fmt(rc['spring_creek'][2], 1)}%</strong>,
    <code>P(West Bank &ge; 4 ppt) = {fmt(pfas_s['p_west_bank_ge_4ppt'] * 100.0, 1)}%</code>, and <code>P(West Bank &ge; 10 ppt) = {fmt(pfas_s['p_west_bank_ge_10ppt'] * 100.0, 1)}%</code>.
  </div>
  <figure>
    <img src="fig3_pfas_probability.png" alt="Airport PFAS Exceedance Probability and Gaining-Reach Capture">
    <figcaption><strong>Figure 3.</strong> 2026 Airport PFAS exceedance probabilities <code>P(&ge; 4 ppt)</code> (Panel A) and <code>P(&ge; 10 ppt)</code> (Panel B) with fixed gaining-reach capture, posterior river-capture histogram comparing unfixed vs fixed baselines (Panel C), and West Bank crossing sensitivity (Panel D).</figcaption>
  </figure>
  <h3>11 JAC Monitoring &amp; Control Wells: Posterior Ensemble Verification</h3>
  <table>
    <thead>
      <tr>
        <th>Well (Layer)</th>
        <th>Role</th>
        <th>Observed PFAS (USGS / JAC)</th>
        <th class="num">2020 Q1 Ensemble<br>p10 / p50 / p90 (ppt)</th>
        <th class="num">2025 Q3<br>p50 (ppt)</th>
        <th class="num">2026 Q4<br>p50 (p90) ppt</th>
        <th class="num">2026<br>P(&ge; 4 ppt)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(jac_rows)}
    </tbody>
  </table>

  <h2>4. Valley-Wide Nitrate (NO<sub>3</sub>-N) Exceedance Probability Ensemble</h2>
  <p>
    Driven by <strong>{summary['ensemble_design']['septic_sources_total']:,}</strong> verified Teton County septic systems &amp; unsewered domestic parcels
    ({summary['ensemble_design']['septic_sources_inventory']:,} WFS/SWF 2018 inventory + {summary['ensemble_design']['septic_sources_unsewered_dom']:,} non-overlapping unsewered WSEO wells) plus
    South Park WWTP lagoons, TVWSD/APWSD Class V UICs, and golf-course leaching across 1986&ndash;2026, varying both septic N loading (<code>Normal(1.0, 0.25)</code>) and
    spatially-structured riparian/wetland denitrification (<code>LogNormal(0, 0.40)</code>) over all 64 member 3D seasonal velocity fields.
  </p>
  <figure>
    <img src="fig4_nitrate_probability.png" alt="Valley Nitrate Exceedance Probability Maps">
    <figcaption><strong>Figure 4.</strong> Valley-wide 2026 shallow drinking-water aquifer <code>P(NO3-N &ge; 2 mg/L)</code> and <code>P(&ge; 10 mg/L)</code> contours (Panel A), zoomed insets for Wilson/Fish Creek, South Park/Pub Place, and Hoback Junction (Panels B&ndash;D), and regional peak uncertainty (Panel E).</figcaption>
  </figure>
  <table>
    <thead>
      <tr>
        <th>Sub-Region</th>
        <th class="num">Peak NO3-N (mg/L)<br>p50 / p90</th>
        <th class="num">Max Cell<br>P(&ge; 2 mg/L)</th>
        <th class="num">Max Cell<br>P(&ge; 10 mg/L)</th>
        <th class="num">Area &ge; 2 mg/L (km&sup2;)<br>p10 / p50 / p90</th>
        <th class="num">Area &ge; 10 mg/L (km&sup2;)<br>p10 / p50 / p90</th>
      </tr>
    </thead>
    <tbody>
      {''.join(no3_rows)}
    </tbody>
  </table>

  <h2>5. Optimal &ldquo;Next-20 Well-Testing Targets&rdquo; Optimizer (Strictly PII-Free)</h2>
  <p>
    Candidate 1 km &times; 1 km UTM cells with active domestic/public wells are ranked by decision entropy weighted by exposed well count
    (<code>H_b(P) &times; log2(2 + N_wells_1km)</code>), excluding the already-monitored JAC apron (&lt;1 km from runway source). All targets are strictly anonymized to
    1 km UTM grid IDs, street-number-stripped road corridors, coordinates, and public WSEO permit IDs &mdash; zero owner names or residential street numbers.
  </p>
  <figure>
    <img src="fig5_next20_targets.png" alt="Optimal Next-20 Well-Testing Targets Map">
    <figcaption><strong>Figure 5.</strong> Ranked Top-20 PFAS well-testing cells colored by West Bank crossing Value-of-Information (Panel A; terracotta rings mark Top-5 West Bank VOI sentinels) and Top-20 Nitrate well-testing cells (Panel B).</figcaption>
  </figure>

  <h3>Top-5 High-VOI Sentinel Cells to Resolve West Bank / Snake River PFAS Crossing Risk</h3>
  <div class="callout river">
    Testing a single domestic well in the top-ranked West Bank VOI sentinel cell reduces posterior variance of West Bank crossing risk by up to
    <strong>{fmt(next20['top10_pfas_west_bank_voi'][0]['west_bank_voi_pct'], 1)}%</strong> (assuming 0.15 log10-ppt analytical noise).
  </div>
  <table>
    <thead>
      <tr>
        <th class="num">VOI Rank</th>
        <th>1 km UTM Cell</th>
        <th>Region &amp; Road Corridor</th>
        <th class="num">Dom Wells (1 km)</th>
        <th class="num">P(&ge; 4 ppt)</th>
        <th class="num">WB Variance Reduced</th>
      </tr>
    </thead>
    <tbody>
      {''.join(voi_rows)}
    </tbody>
  </table>

  <h3>Table 5A. Top-20 Optimal PFAS Well-Testing Targets</h3>
  <table>
    <thead>
      <tr>
        <th class="num">Rank</th>
        <th>1 km UTM Cell</th>
        <th>Region &amp; Road Corridor</th>
        <th class="num">Center (Lat, Lon)</th>
        <th class="num">Wells (1 km)</th>
        <th>Sample Permit IDs</th>
        <th class="num">P(&ge;4) / P(&ge;10)</th>
        <th class="num">p50 / p90 (ppt)</th>
        <th class="num">Score</th>
        <th class="num">WB VOI</th>
      </tr>
    </thead>
    <tbody>
      {''.join(pfas_t_rows)}
    </tbody>
  </table>

  <h3>Table 5B. Top-20 Optimal Nitrate Well-Testing Targets</h3>
  <table>
    <thead>
      <tr>
        <th class="num">Rank</th>
        <th>1 km UTM Cell</th>
        <th>Region &amp; Road Corridor</th>
        <th class="num">Center (Lat, Lon)</th>
        <th class="num">Wells (1 km)</th>
        <th>Sample Permit IDs</th>
        <th class="num">P(&ge;2) / P(&ge;5) / P(&ge;10)</th>
        <th class="num">p50 / p90 (mg/L)</th>
        <th class="num">Score</th>
      </tr>
    </thead>
    <tbody>
      {''.join(no3_t_rows)}
    </tbody>
  </table>

  <h3>Table 5C. Top-20 Optimal Groundwater Head &amp; Flow-Direction Monitoring Targets</h3>
  <table>
    <thead>
      <tr>
        <th class="num">Rank</th>
        <th>1 km UTM Cell</th>
        <th>Region &amp; Road Corridor</th>
        <th class="num">Center (Lat, Lon)</th>
        <th class="num">Wells (1 km)</th>
        <th>Sample Permit IDs</th>
        <th class="num">WT p10&ndash;p90</th>
        <th class="num">Azimuth Std</th>
        <th class="num">|Corr| PFAS / NO3</th>
        <th class="num">Score</th>
      </tr>
    </thead>
    <tbody>
      {''.join(hd_t_rows)}
    </tbody>
  </table>

  <footer>
    <strong>Primary Data Sources &amp; Provenance:</strong>
    USGS NWIS groundwater levels &amp; stream gauges (13013650, 13015000, 13016450, 13018350, 13018750, 13019500);
    Wyoming State Engineer's Office (WSEO) well database (PII-free public permit records);
    PRISM Climate Group 800 m 30-year normals (1991&ndash;2020);
    Wright (2013) USGS SIR 2013-5117 (Jackson Hole Airport hydrogeology);
    Jackson Hole Airport / Trihydro PFAS monitoring reports (2020&ndash;2025);
    Teton County WFS/SWF Septic Inventory (2018), Teton Conservation District (2022) Septic Effluent Study, and Teton County Water Quality Management Plan (2024).
    Live promoted M7 datasets (<code>data/*</code> and <code>/hd2/cache/powjh-water-map/mf6/*</code>) were not modified.
  </footer>
</main>
</body>
</html>
"""
    for tok in FORBIDDEN_PII_TOKENS:
        if tok in html_doc:
            raise AssertionError(f"PII token {tok!r} detected in index.html!")
    tmp = out_path.with_suffix(".html.tmp")
    tmp.write_text(html_doc, encoding="utf-8")
    os.replace(tmp, out_path)


def main() -> int:
    setup_mpl_tufte()
    scorecard = json.loads((OUT_DIR / "m8_ablation_scorecard.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT_DIR / "ensemble_summary.json").read_text(encoding="utf-8"))
    next20 = json.loads((OUT_DIR / "optimal_next20_targets.json").read_text(encoding="utf-8"))
    fields = np.load(OUT_DIR / "ensemble_fields.npz")

    ctx = gwf_mod.load_static_context(grid_dir=M7_BACKUP_DIR, use_prism=True)
    hillshade = compute_hillshade(ctx["top"], dx=float(ctx["delr_m"]))
    riv_pts = build_river_segments(ctx)
    tr_wgs_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    landmarks_km = []
    for name, lon, lat in LANDMARKS_WGS84:
        ux, uy = tr_wgs_utm.transform(lon, lat)
        landmarks_km.append((name, ux / 1000.0, uy / 1000.0))

    print("[RENDER] Generating Fig 1 (M8 2x2 Ablation Scorecard)...")
    render_fig1_ablation(scorecard, ctx, riv_pts, landmarks_km, OUT_DIR / "fig1_m8_ablation.png")

    print("[RENDER] Generating Fig 2 (Head/Flow Uncertainty + Blind Calibration)...")
    render_fig2_head_flow_uncertainty(summary, fields, ctx, hillshade, riv_pts, landmarks_km, OUT_DIR / "fig2_ensemble_head_flow_uncertainty.png")

    print("[RENDER] Generating Fig 3 (PFAS Probability + Gaining-Reach Fix)...")
    render_fig3_pfas(summary, fields, ctx, hillshade, riv_pts, landmarks_km, OUT_DIR / "fig3_pfas_probability.png")

    print("[RENDER] Generating Fig 4 (Valley Nitrate Probability + Insets)...")
    render_fig4_nitrate(summary, fields, ctx, hillshade, riv_pts, landmarks_km, OUT_DIR / "fig4_nitrate_probability.png")

    print("[RENDER] Generating Fig 5 (Optimal Next-20 Well-Testing Targets)...")
    render_fig5_next20(next20, fields, ctx, hillshade, riv_pts, landmarks_km, OUT_DIR / "fig5_next20_targets.png")

    print("[RENDER] Generating 13 standalone single-panel high-DPI web figures...")
    render_standalone_web_figures(scorecard, summary, fields, ctx, hillshade, riv_pts, landmarks_km, OUT_DIR)

    print("[RENDER] Writing self-contained editorial index.html...")
    render_html_report(scorecard, summary, next20, OUT_DIR / "index.html")

    print(f"[DONE] Rendered all 5 composites, 13 standalone figures, and index.html in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
