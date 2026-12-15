#!/usr/bin/env python3
"""Export Model Testing & Validation static PNGs and data/model_testing_summary.json.

Reads verified M8 ablation, 64-member Bayesian Sobol ensemble, optimal next-20
well targets, and promoted M8a 2M-particle PFAS outputs to produce:
  - static/media/eval_m8_ablation.png        (< 260 KB)
  - static/media/eval_flow_confidence.png    (< 260 KB)
  - static/media/eval_pfas_probability.png   (< 260 KB)
  - static/media/eval_nitrate_probability.png (< 260 KB)
  - static/media/eval_next20_targets.png     (< 260 KB)
  - data/model_testing_summary.json          (zero-PII web contract)
"""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MEDIA_DIR = ROOT_DIR / "static" / "media"
CACHE_DIR = Path("/hd2/cache/powjh-water-map")
ENS_DIR = CACHE_DIR / "m8_ensemble"

SCORECARD_PATH = ENS_DIR / "m8_ablation_scorecard.json"
ENS_SUMMARY_PATH = ENS_DIR / "ensemble_summary.json"
ENS_FIELDS_PATH = ENS_DIR / "ensemble_fields.npz"
NEXT20_PATH = ENS_DIR / "optimal_next20_targets.json"
PFAS_JSON_PATH = DATA_DIR / "gpu_pfas_3d.json"
PFAS_NPZ_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_pfas_3d.npz"
CAL_JSON_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_calibration.json"
OUT_JSON_PATH = DATA_DIR / "model_testing_summary.json"

MAX_PNG_BYTES = 260 * 1024  # 260 KB hard ceiling per figure for GitHub Pages

FIGURE_MAP: list[tuple[str, str, str]] = [
    (
        "fig1_m8_ablation.png",
        "eval_m8_ablation.png",
        "M7 vs M8a vs M8b vs M8 (50 m) 4-way blind ablation scorecard",
    ),
    (
        "fig2_ensemble_head_flow_uncertainty.png",
        "eval_flow_confidence.png",
        "64-member Sobol ensemble water-table uncertainty and flow-direction confidence",
    ),
    (
        "fig3_pfas_probability.png",
        "eval_pfas_probability.png",
        "Airport PFAS probabilistic exceedance map (P >= 4 ppt and P >= 10 ppt, 2026)",
    ),
    (
        "fig4_nitrate_probability.png",
        "eval_nitrate_probability.png",
        "Valley septic nitrate probabilistic exceedance map (2026)",
    ),
    (
        "fig5_next20_targets.png",
        "eval_next20_targets.png",
        "Optimal next-20 monitoring targets ranked by information gain and West Bank VOI",
    ),
]

FORBIDDEN_PII_KEYS = {"firstname", "lastname", "company", "createdby", "facilityname", "owner"}


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _assert_zero_pii(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in FORBIDDEN_PII_KEYS:
                raise ValueError(f"Forbidden PII key {k!r} detected at {path}.{k}")
            _assert_zero_pii(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_zero_pii(item, f"{path}[{i}]")


def quantize_png_under_budget(src: Path, dst: Path, max_bytes: int = MAX_PNG_BYTES) -> dict[str, Any]:
    """Convert a high-res matplotlib PNG to a crisp palette PNG strictly < max_bytes."""
    if not src.is_file():
        raise FileNotFoundError(f"Missing source figure: {src}")

    img_orig = Image.open(src).convert("RGB")
    orig_w, orig_h = img_orig.size

    # Try progressively slightly tighter widths/color counts until comfortably under budget.
    # Start at crisp 1500 px max width and 256 adaptive palette colors.
    attempts = [
        (1600, 256),
        (1450, 256),
        (1350, 224),
        (1280, 192),
        (1200, 160),
        (1120, 144),
        (1040, 128),
        (960, 128),
        (900, 96),
    ]

    best_bytes: bytes | None = None
    best_size = (orig_w, orig_h)
    best_colors = 256

    for max_w, n_colors in attempts:
        if orig_w > max_w:
            scale = max_w / float(orig_w)
            new_size = (max_w, max(1, int(round(orig_h * scale))))
            work = img_orig.resize(new_size, Image.Resampling.LANCZOS)
        else:
            new_size = (orig_w, orig_h)
            work = img_orig

        pal = work.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        buf = io.BytesIO()
        pal.save(buf, format="PNG", optimize=True, compress_level=9)
        raw = buf.getvalue()
        if best_bytes is None or len(raw) < len(best_bytes):
            best_bytes = raw
            best_size = new_size
            best_colors = n_colors
        if len(raw) <= max_bytes:
            break

    assert best_bytes is not None
    if len(best_bytes) > max_bytes:
        raise RuntimeError(
            f"Could not compress {src.name} below {max_bytes} B (smallest={len(best_bytes)} B)"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(best_bytes)
    return {
        "src": src.name,
        "path": f"media/{dst.name}",
        "width": best_size[0],
        "height": best_size[1],
        "colors": best_colors,
        "bytes": len(best_bytes),
        "kb": round(len(best_bytes) / 1024.0, 1),
    }


def _ablation_entry(model_id: str, m: dict[str, Any]) -> dict[str, Any]:
    meta_by_id = {
        "M7": {
            "subtitle": "100 m baseline (NHD L6 tribs + 3-tier DRN, synthetic orog ramp)",
            "verdict": "Previous production baseline",
            "promoted": False,
        },
        "M8a": {
            "subtitle": "100 m + PRISM 800 m SWB recharge + Differentiable MODFLOW EVT (drn_t3=0.25)",
            "verdict": "Promoted production model — best blind WSEO & USGS accuracy, zero flooding",
            "promoted": True,
        },
        "M8b": {
            "subtitle": "50 m grid refinement only (without PRISM SWB or EVT)",
            "verdict": "Not promoted — 4x cost, worse blind WSEO/USGS holdout, 16 flooded cells",
            "promoted": False,
        },
        "M8": {
            "subtitle": "50 m + PRISM 800 m SWB + Differentiable EVT (drn_t3=0.25)",
            "verdict": "Not promoted — valley discretization diff only 0.79 ft vs M8a, worse blind holdout",
            "promoted": False,
        },
    }
    info = meta_by_id[model_id]
    ga = m["grid_audit"]
    wb = m["water_budget_cfs"]
    sf = m["stream_flux_cfs"]
    return {
        "id": model_id,
        "label": m["label"],
        "subtitle": info["subtitle"],
        "promoted": info["promoted"],
        "verdict": info["verdict"],
        "grid_shape": m["grid_shape"],
        "delr_m": m["delr_m"],
        "use_prism": bool(m["use_prism"]),
        "use_evt": bool(m["use_evt"]),
        "drn_t3_scale": float(m["drn_t3_scale"]),
        "runtime_s": round(float(m["runtime_s"]), 1),
        "inversion_s": round(float(m["inversion_s"]), 1),
        "wseo_outer_medae_ft": m["outer_4km_wseo"]["medae_ft"],
        "wseo_outer_valley_medae_ft": m["outer_4km_wseo"]["valley_medae_ft"],
        "wseo_outer_foothill_medae_ft": m["outer_4km_wseo"]["foothill_medae_ft"],
        "wseo_outer_rmse_ft": m["outer_4km_wseo"]["rmse_ft"],
        "wseo_outer_bias_ft": m["outer_4km_wseo"]["bias_ft"],
        "usgs_outer_medae_ft": m["outer_4km_usgs"]["medae_ft"],
        "usgs_outer_valley_medae_ft": m["outer_4km_usgs"]["valley_medae_ft"],
        "usgs_outer_rmse_ft": m["outer_4km_usgs"]["rmse_ft"],
        "usgs_outer_bias_ft": m["outer_4km_usgs"]["bias_ft"],
        "wseo_post2016_medae_ft": m["temporal_post2016_wseo"]["medae_ft"],
        "usgs_all_medae_ft": m["all_usgs"]["medae_ft"],
        "wseo_all_medae_ft": m["all_wseo"]["medae_ft"],
        "grad_usgs_outer_deg": m["gradients"]["usgs_outer_4km"]["median_angle_err_deg"],
        "grad_usgs_outer_within30_pct": m["gradients"]["usgs_outer_4km"]["pct_within_30deg"],
        "jac_live4_medae_ft": m["jac"]["jac_live4"]["medae_live_ft"],
        "jac_grad_jh1_jh3": m["jac"]["jac_grad_jh1_jh3"],
        "jac_vel_l2_ft_d": m["jac"]["jac_vel_l2_ft_d"],
        "evt_out_cfs": wb.get("evt_out_cfs", 0.0),
        "drn_out_cfs": wb.get("drn_out_cfs", 0.0),
        "spring_creek_cfs": sf.get("spring_creek", 0.0),
        "snake_upper_cfs": sf.get("snake_upper", 0.0),
        "snake_lower_cfs": sf.get("snake_lower", 0.0),
        "fish_creek_cfs": sf.get("fish_creek", 0.0),
        "flat_creek_lower_cfs": sf.get("flat_creek_lower", 0.0),
        "flood10_cells": int(ga["b3_flood10_cells"] + ga["c3_flood10_cells"]),
        "flood10_ha": round(float(ga["b3_flood10_ha"] + ga["c3_flood10_ha"]), 2),
        "d1_kelly_bias_outer_ft": ga["d1_kelly_bias_outer_ft"],
        "stream_flux_cfs": sf,
    }


def build_version_milestones() -> list[dict[str, Any]]:
    return [
        {
            "version": "M1",
            "title": "CPU MODFLOW 6 Zonal Baseline",
            "status": "archived",
            "grid": "100 m (6x490x355), uniform K per geology zone",
            "wseo_outer_medae_ft": None,
            "usgs_outer_medae_ft": None,
            "key_change": "Initial 6-layer MODFLOW 6 finite-volume model establishing 233 quarterly stress periods (1979-2036) and 0.00% mass balance.",
            "outcome": "Superseded by GPU differentiable spatial-K inversion (M4).",
        },
        {
            "version": "M4",
            "title": "Blackwell GPU Differentiable Spatial-K (IFT Adjoint)",
            "status": "archived",
            "grid": "100 m + smooth 3D K(x,y,z) via Implicit Function Theorem",
            "wseo_outer_medae_ft": 6.41,
            "usgs_outer_medae_ft": 2.42,
            "key_change": "Ported MODFLOW 6 Newton-GMG solver to PyTorch CUDA with exact 0.006 ft Step-0 parity and 3D spatial hydraulic conductivity inversion.",
            "outcome": "Cut runtime >20x and improved head fit, but upper Flat Creek still gained -60.1 cfs erroneously.",
        },
        {
            "version": "M5 (Rejected)",
            "title": "Jointly-Unlocked River Streambed Conductances",
            "status": "rejected",
            "grid": "100 m + simultaneous K(x,y,z) and 7 river conductance inversion",
            "wseo_outer_medae_ft": 6.77,
            "usgs_outer_medae_ft": 4.17,
            "key_change": "Tested allowing Adam/IFT to freely adjust river streambed conductance alongside 3D K.",
            "outcome": "Rejected on blind holdout: WSEO outer MedAE degraded +0.36 ft and USGS outer degraded +1.75 ft due to K-conductance equifinality.",
        },
        {
            "version": "M6b",
            "title": "Nested 4 km Macro-Block CV & Strict Dry-Layer Physics",
            "status": "archived",
            "grid": "100 m + sealed 25% outer 4 km spatial holdout",
            "wseo_outer_medae_ft": 6.39,
            "usgs_outer_medae_ft": 4.09,
            "key_change": "Enforced zero-leakage 60/15/25 nested 4 km block split, removed phantom dry Layer-6 velocity scaling, and added two-sided USGS river bounds.",
            "outcome": "Established rigorous blind-holdout discipline; West Bank / tributary streams still coarse.",
        },
        {
            "version": "M7",
            "title": "Full Valley NHD L6 Tributaries + 3-Tier DRN",
            "status": "archived",
            "grid": "100 m + 4,368 RIV cells (incl. Spring Creek & mountain tribs) + 3-tier DRN",
            "wseo_outer_medae_ft": 5.63,
            "usgs_outer_medae_ft": 5.94,
            "key_change": "Added West Bank Spring Creek, NHD L6 mountain tributaries, corrected Flat Creek upper/lower split (+8.0/-60.3 cfs), and eliminated >10 ft valley flooding (0 ha).",
            "outcome": "Major leap in spatial realism, though riparian ET was proxied by synthetic Tier-3 valley drainage (66.1 cfs).",
        },
        {
            "version": "M8a (Promoted)",
            "title": "PRISM 800 m SWB Recharge + Differentiable MODFLOW EVT",
            "status": "promoted",
            "grid": "100 m + PRISM 800 m climate SWB + differentiable riparian EVT (drn_t3=0.25)",
            "wseo_outer_medae_ft": 5.55,
            "usgs_outer_medae_ft": 5.57,
            "key_change": "Replaced synthetic orographic ramp with PRISM 800 m snow/rain water balance and added physically explicit groundwater evapotranspiration (75.0 cfs) while cutting synthetic Tier-3 DRN from 66.1 to 28.6 cfs.",
            "outcome": "Promoted to production: best blind WSEO (5.55 ft) & USGS (5.57 ft) holdout, -1.64 ft foothill improvement, 0 flooded cells, Spring Creek -20.1 cfs inside 20-35 cfs benchmark, and outperformed 50 m M8 in blind ablation.",
        },
    ]


def main() -> int:
    scorecard = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
    ens = json.loads(ENS_SUMMARY_PATH.read_text(encoding="utf-8"))
    next20 = json.loads(NEXT20_PATH.read_text(encoding="utf-8"))
    pfas_2m = json.loads(PFAS_JSON_PATH.read_text(encoding="utf-8")) if PFAS_JSON_PATH.is_file() else {}
    cal_m8a = json.loads(CAL_JSON_PATH.read_text(encoding="utf-8")) if CAL_JSON_PATH.is_file() else {}

    # 1. Quantize & copy 5 evaluation PNGs into static/media/
    figures: list[dict[str, Any]] = []
    for src_name, dst_name, caption in FIGURE_MAP:
        meta = quantize_png_under_budget(ENS_DIR / src_name, MEDIA_DIR / dst_name)
        meta["caption"] = caption
        figures.append(meta)
        print(
            f"  [PNG] {dst_name:30s}: {meta['width']}x{meta['height']} ({meta['colors']} colors) -> {meta['kb']:.1f} KB"
        )

    # 2. Build ablation_models array (M7, M8a, M8b, M8)
    ablation_models = [
        _ablation_entry(mid, scorecard["models"][mid])
        for mid in ("M7", "M8a", "M8b", "M8")
    ]

    # 3. Build promoted 2M-particle M8a PFAS snapshot from data/gpu_pfas_3d.json + gpu_pfas_3d.npz
    pfas_promoted_2m: dict[str, Any] = {}
    if pfas_2m:
        mi = pfas_2m.get("model_info", {})
        cm = pfas_2m.get("calibration_metrics", {})
        q_stats = pfas_2m.get("quarterly_summary", [])
        q_2026 = next(
            (q for q in q_stats if int(q.get("year", 0)) == 2026 and int(q.get("quarter", 0)) == 4),
            q_stats[-1] if q_stats else {},
        )
        q_2036 = q_stats[-1] if q_stats else {}

        # Compute exact 2026 Q4 >=4 / >=10 ppt & West Bank metrics from promoted 2M-particle NPZ
        area_ge10_km2: float | None = None
        area_ge4_ws_km2: float | None = None
        area_ge10_ws_km2: float | None = None
        wb_2026: dict[str, Any] = {}
        if PFAS_NPZ_PATH.is_file():
            with np.load(PFAS_NPZ_PATH, mmap_mode="r") as pnpz:
                ym = np.asarray(pnpz["year_mid"], dtype=np.float64)
                i26 = int(np.argmin(np.abs(ym - 2026.874)))
                c_max = np.asarray(pnpz["conc_l1_l2_l3_max_ppt"][i26], dtype=np.float64)
                c_ws = np.asarray(pnpz["conc_well_screen_ppt"][i26], dtype=np.float64)
                cell_km2 = 0.0025  # 50 m x 50 m
                area_ge10_km2 = round(float((c_max >= 10.0).sum() * cell_km2), 3)
                area_ge4_ws_km2 = round(float((c_ws >= 4.0).sum() * cell_km2), 3)
                area_ge10_ws_km2 = round(float((c_ws >= 10.0).sum() * cell_km2), 3)
                if ENS_FIELDS_PATH.is_file():
                    with np.load(ENS_FIELDS_PATH, mmap_mode="r") as enpz:
                        if "west_bank_mask_50" in enpz.files:
                            wb_mask = np.asarray(enpz["west_bank_mask_50"], dtype=bool)
                            if wb_mask.shape == c_max.shape:
                                wb_max = c_max[wb_mask]
                                wb_ws = c_ws[wb_mask]
                                wb_2026 = {
                                    "max_l1_l3_ppt": round(float(wb_max.max()), 2),
                                    "max_well_screen_ppt": round(float(wb_ws.max()), 2),
                                    "area_ge4_l1_l3_km2": round(float((wb_max >= 4.0).sum() * cell_km2), 3),
                                    "area_ge10_l1_l3_km2": round(float((wb_max >= 10.0).sum() * cell_km2), 3),
                                    "area_ge4_well_screen_km2": round(float((wb_ws >= 4.0).sum() * cell_km2), 3),
                                    "area_ge10_well_screen_km2": round(float((wb_ws >= 10.0).sum() * cell_km2), 3),
                                }

        n_pass = sum(
            1 for w in pfas_2m.get("well_verification_11", [])
            if str(w.get("verdict", "")).upper().startswith("PASS")
        )
        n_total_w = len(pfas_2m.get("well_verification_11", []))
        pfas_promoted_2m = {
            "n_particles": mi.get("n_particles"),
            "conc_grid_m": mi.get("conc_grid_m"),
            "transport_runtime_s": mi.get("transport_2m_s"),
            "implied_cumulative_pfos_kg": mi.get("implied_cumulative_pfos_kg"),
            "wells_verified": f"{n_pass}/{n_total_w}",
            "q2026_max_ppt": q_2026.get("max_ppt"),
            "q2026_area_gt4_km2": q_2026.get("area_gt4_km2"),
            "q2026_area_gt10_km2": area_ge10_km2,
            "q2026_area_gt40_km2": q_2026.get("area_gt40_km2"),
            "q2026_well_screen_area_gt4_km2": area_ge4_ws_km2,
            "q2026_well_screen_area_gt10_km2": area_ge10_ws_km2,
            "q2026_river_captured_pct": q_2026.get("pct_river_captured"),
            "q2026_mobile_pct": q_2026.get("pct_mobile"),
            "q2026_immobile_pct": q_2026.get("pct_immobile"),
            "q2036_river_captured_pct": q_2036.get("pct_river_captured"),
            "q2036_area_gt4_km2": q_2036.get("area_gt4_km2"),
            "west_bank_2026": wb_2026,
            "river_capture_2036_pct_by_reach": mi.get("river_capture_2036_pct_by_reach"),
            "residential_corridor_sep2025": mi.get("residential_corridor_sep2025"),
            "mass_balance_max_pct": cm.get("mass_balance_max_pct_discrepancy"),
            "well_verification_11": pfas_2m.get("well_verification_11", []),
        }

    # 4. Assemble zero-PII data/model_testing_summary.json
    ed = ens["ensemble_design"]
    pw = ens["posterior_weighting"]
    tr_meta = cal_m8a.get("transient_233sp", {})

    payload: dict[str, Any] = {
        "version": 1,
        "generated_at": _utc_now_iso(),
        "promoted_model": "M8a",
        "promoted_summary": {
            "label": "M8a (100 m + PRISM 800 m SWB + Differentiable MODFLOW EVT)",
            "grid_shape": [6, 490, 355],
            "delr_m": 100.0,
            "n_stress_periods_modern": 233,
            "n_stress_periods_historical": 256,
            "drn_t3_scale": 0.25,
            "wseo_outer_medae_ft": 5.55,
            "usgs_outer_medae_ft": 5.57,
            "max_abs_cum_mb_pct": tr_meta.get("max_abs_cum_pct_discrepancy"),
            "max_abs_inc_mb_pct": tr_meta.get("max_abs_inc_pct_discrepancy"),
            "evt_outflow_cfs": 75.04,
            "drn_outflow_cfs": 28.62,
        },
        "figures": figures,
        "ablation_models": ablation_models,
        "version_milestones": build_version_milestones(),
        "ensemble": {
            "n_members": ed["n_members"],
            "n_converged": ed["n_converged"],
            "sobol_dim": ed["sobol_dim"],
            "pfas_particles_per_member": ed["pfas_particles_per_member"],
            "no3_particles_per_member": ed["no3_particles_per_member"],
            "septic_sources_total": ed["septic_sources_total"],
            "ess": pw["ess"],
            "temperature_T": pw["temperature_T"],
            "zero_leakage_strict": bool(pw["zero_leakage_strict"]),
            "calibration_data": pw["calibration_data"],
            "blind_calibration": ens["blind_outer_test_calibration"],
            "regional_uncertainty": ens["regional_head_flow_uncertainty"],
            "discretization_50m_vs_100m": ens["discretization_50m_vs_100m"],
        },
        "pfas_ensemble": {
            "bugfix_diagnostic": ens["pfas_bugfix_diagnostic_m8a"],
            "posterior_summary": {
                k: v for k, v in ens["pfas_ensemble_2026"].items() if k != "jac_wells_11"
            },
            "jac_wells": ens["pfas_ensemble_2026"]["jac_wells_11"],
            "promoted_m8a_2m": pfas_promoted_2m,
        },
        "nitrate_ensemble": ens["nitrate_ensemble_2026"],
        "next20_targets": {
            "privacy_guarantee": next20["privacy_guarantee"],
            "n_candidate_cells": next20["n_candidate_cells"],
            "top10_pfas_west_bank_voi": next20["top10_pfas_west_bank_voi"],
            "top20_pfas": next20["top20_pfas"],
            "top20_nitrate": next20["top20_nitrate"],
            "top20_head_flow": next20["top20_head_flow"],
        },
    }

    _assert_zero_pii(payload)
    out_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    OUT_JSON_PATH.write_bytes(out_bytes)
    print(f"Wrote {OUT_JSON_PATH} ({len(out_bytes) / 1024:.1f} KB) — zero PII verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
