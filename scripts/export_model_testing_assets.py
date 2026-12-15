#!/usr/bin/env python3
"""Export Model Testing & Validation static PNGs, Priority Testing Map overlays, and JSON contracts.

Reads verified M8 ablation, 64-member Bayesian Sobol ensemble, optimal next-20
well targets, and promoted M8a 2M-particle PFAS outputs to produce:
  - 13 standalone high-DPI static/media/eval_*.png figures (< 260 KB each)
  - 3 transparent 360x480 Web Mercator (EPSG:3857) uncertainty overlay PNGs:
      * static/media/target_overlay_pfas.png
      * static/media/target_overlay_nitrate.png
      * static/media/target_overlay_head_flow.png
  - data/model_testing_summary.json  (zero-PII web contract)
  - data/testing_targets_map.json    (zero-PII interactive Priority Testing Map contract)
"""

from __future__ import annotations

import datetime as dt
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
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
GRID_3D_PATH = CACHE_DIR / "mf6" / "grid_3d.npz"
GRID_3D_FALLBACK = CACHE_DIR / "backup_m7_final" / "grid_3d.npz"
PFAS_JSON_PATH = DATA_DIR / "gpu_pfas_3d.json"
PFAS_NPZ_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_pfas_3d.npz"
CAL_JSON_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_calibration.json"
OUT_JSON_PATH = DATA_DIR / "model_testing_summary.json"
OUT_TARGETS_MAP_JSON_PATH = DATA_DIR / "testing_targets_map.json"

MAX_PNG_BYTES = 260 * 1024  # 260 KB hard ceiling per figure for GitHub Pages

# Exact repo 360x480 Web Mercator grid (matches run_gpu_valley_1915_2026.py & valley_plumes_2026_init.bin)
OVERLAY_NX = 360
OVERLAY_NY = 480
OVERLAY_DX = 142.0
OVERLAY_DY = 142.0
X_MIN_3857 = -12351360.0
X_MAX_3857 = -12300240.0
Y_MIN_3857 = 5349000.0
Y_MAX_3857 = 5417160.0
WGS84_BOUNDS = [[43.2427882, -110.9541547], [43.6871832, -110.4949359]]

FIGURE_MAP: list[tuple[str, str, str]] = [
    (
        "fig1_m8_ablation_charts.png",
        "eval_m8_ablation.png",
        "M7 vs M8a vs M8b vs M8 (50 m) blind holdout, grid audit, and EVT water-budget ablation charts",
    ),
    (
        "fig1b_prism_recharge.png",
        "eval_prism_recharge.png",
        "PRISM 800 m Soil-Water-Balance rain-shadow diffuse recharge (1991-2020 normals)",
    ),
    (
        "fig2a_wt_uncertainty.png",
        "eval_wt_uncertainty.png",
        "64-member Sobol ensemble water-table uncertainty (10th-90th percentile spread in ft)",
    ),
    (
        "fig2b_flow_dir_confidence.png",
        "eval_flow_dir_confidence.png",
        "64-member Sobol ensemble Layer 2 flow-direction confidence (circular std dev and mean azimuth)",
    ),
    (
        "fig2c_blind_calibration.png",
        "eval_blind_calibration.png",
        "Sealed 4 km outer_test blind predictive interval calibration (parametric-only vs total predictive)",
    ),
    (
        "fig3a_pfas_prob4.png",
        "eval_pfas_prob4.png",
        "2026 Airport PFAS exceedance probability P(>= 4 ppt EPA MCL) with fixed gaining-reach capture",
    ),
    (
        "fig3b_pfas_prob10.png",
        "eval_pfas_prob10.png",
        "2026 Airport PFAS exceedance probability P(>= 10 ppt) and posterior-median (p50) contours",
    ),
    (
        "fig3c_pfas_capture_diag.png",
        "eval_pfas_capture_diag.png",
        "Gaining-reach river-capture distribution and West Bank PFAS crossing sensitivity (unfixed vs fixed)",
    ),
    (
        "fig4a_nitrate_valley.png",
        "eval_nitrate_valley.png",
        "Valley-wide 2026 shallow drinking-water Nitrate (NO3-N) P(>= 2 mg/L) and P(>= 10 mg/L) contours",
    ),
    (
        "fig4b_nitrate_wilson.png",
        "eval_nitrate_wilson.png",
        "Wilson and Fish Creek 2026 Nitrate (NO3-N) exceedance probability hotspot",
    ),
    (
        "fig4c_nitrate_south_park.png",
        "eval_nitrate_south_park.png",
        "South Park and Pub Place 2026 Nitrate (NO3-N) exceedance probability hotspot",
    ),
    (
        "fig4d_nitrate_hoback.png",
        "eval_nitrate_hoback.png",
        "Hoback Junction 2026 Nitrate (NO3-N) exceedance probability hotspot",
    ),
    (
        "fig4e_nitrate_regional_bars.png",
        "eval_nitrate_regional_bars.png",
        "Regional peak Nitrate (NO3-N) ensemble uncertainty (p50 median vs p90)",
    ),
]

OBSOLETE_MEDIA_FILES: tuple[str, ...] = (
    "eval_flow_confidence.png",
    "eval_pfas_probability.png",
    "eval_nitrate_probability.png",
    "eval_next20_targets.png",
)

FORBIDDEN_PII_KEYS = {
    "firstname",
    "lastname",
    "company",
    "createdby",
    "facilityname",
    "owner",
    "owner_name",
    "first_name",
    "last_name",
    "email",
    "street_num",
    "st_address",
    "pidn",
}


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

    attempts = [
        (1600, 256),
        (1450, 256),
        (1350, 224),
        (1280, 192),
        (1200, 160),
        (1120, 144),
        (1040, 128),
        (960, 112),
        (900, 96),
        (860, 80),
        (820, 64),
        (760, 64),
        (760, 48),
        (720, 48),
        (680, 48),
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


def _sample_utm_grid_to_3857(
    field_2d: np.ndarray,
    xc_utm: np.ndarray,
    yc_utm: np.ndarray,
    ux_3857: np.ndarray,
    uy_3857: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample an EPSG:26912 raster (north-to-south yc) onto the 360x480 EPSG:3857 grid."""
    dx = float(xc_utm[1] - xc_utm[0])
    dy = float(yc_utm[0] - yc_utm[1])  # positive; yc is descending
    cf = (ux_3857 - float(xc_utm[0])) / dx
    rf = (float(yc_utm[0]) - uy_3857) / dy

    nrow, ncol = field_2d.shape
    in_bounds = (cf >= 0.0) & (cf <= ncol - 1.0) & (rf >= 0.0) & (rf <= nrow - 1.0)

    c0 = np.clip(np.floor(cf).astype(np.int64), 0, ncol - 2)
    r0 = np.clip(np.floor(rf).astype(np.int64), 0, nrow - 2)
    dc = np.clip(cf - c0, 0.0, 1.0)
    dr = np.clip(rf - r0, 0.0, 1.0)

    v00 = field_2d[r0, c0]
    v01 = field_2d[r0, c0 + 1]
    v10 = field_2d[r0 + 1, c0]
    v11 = field_2d[r0 + 1, c0 + 1]

    out = (
        (1.0 - dr) * (1.0 - dc) * v00
        + (1.0 - dr) * dc * v01
        + dr * (1.0 - dc) * v10
        + dr * dc * v11
    )
    out = np.where(in_bounds & np.isfinite(out), out, 0.0)
    return out.astype(np.float32)


def _sample_mask_nearest(
    mask_2d: np.ndarray,
    xc_utm: np.ndarray,
    yc_utm: np.ndarray,
    ux_3857: np.ndarray,
    uy_3857: np.ndarray,
) -> np.ndarray:
    dx = float(xc_utm[1] - xc_utm[0])
    dy = float(yc_utm[0] - yc_utm[1])
    ci = np.rint((ux_3857 - float(xc_utm[0])) / dx).astype(np.int64)
    ri = np.rint((float(yc_utm[0]) - uy_3857) / dy).astype(np.int64)
    nrow, ncol = mask_2d.shape
    ok = (ci >= 0) & (ci < ncol) & (ri >= 0) & (ri < nrow)
    out = np.zeros_like(ok, dtype=bool)
    out[ok] = mask_2d[ri[ok], ci[ok]]
    return out


def _ramp_rgba(
    t: np.ndarray,
    stops: list[tuple[float, tuple[int, int, int, int]]],
) -> np.ndarray:
    """Piecewise-linear RGBA color ramp for t in [0, 1]."""
    h, w = t.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    tc = np.clip(t, 0.0, 1.0)
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        m = (tc >= t0) & (tc <= t1) if idx == len(stops) - 2 else (tc >= t0) & (tc < t1)
        if not np.any(m):
            continue
        frac = (tc[m] - t0) / max(t1 - t0, 1e-6)
        for ch in range(4):
            rgba[m, ch] = c0[ch] + frac * (c1[ch] - c0[ch])
    return np.clip(np.rint(rgba), 0, 255).astype(np.uint8)


def export_uncertainty_overlays() -> dict[str, dict[str, Any]]:
    """Generate 3 transparent 360x480 EPSG:3857 RGBA uncertainty overlay PNGs."""
    mx = X_MIN_3857 + (np.arange(OVERLAY_NX, dtype=np.float64) + 0.5) * OVERLAY_DX
    my = Y_MAX_3857 - (np.arange(OVERLAY_NY, dtype=np.float64) + 0.5) * OVERLAY_DY
    MX, MY = np.meshgrid(mx, my)

    tr_3857_utm = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:26912", always_xy=True)
    UX, UY = tr_3857_utm.transform(MX, MY)

    with np.load(ENS_FIELDS_PATH) as ef:
        xc100 = np.asarray(ef["xc"], dtype=np.float64)
        yc100 = np.asarray(ef["yc"], dtype=np.float64)
        xc50 = np.asarray(ef["xc_50"], dtype=np.float64)
        yc50 = np.asarray(ef["yc_50"], dtype=np.float64)
        act2d = np.asarray(ef["act2d"], dtype=bool)
        pfas_p4 = np.asarray(ef["pfas_prob4"], dtype=np.float32)
        no3_p2 = np.asarray(ef["no3_prob2"], dtype=np.float32)
        no3_p10 = np.asarray(ef["no3_prob10"], dtype=np.float32)
        h_spread = np.asarray(ef["h_wt_spread_ft"], dtype=np.float32)
        az_std = np.asarray(ef["az_std_l2_deg"], dtype=np.float32)

    grid_path = GRID_3D_PATH if GRID_3D_PATH.is_file() else GRID_3D_FALLBACK
    with np.load(grid_path) as gd:
        zone0 = np.asarray(gd["zone_id"][0], dtype=np.int32)
    valley_terrace_drift = act2d & np.isin(zone0, [1, 2, 3, 4, 7, 8])

    # 1. PFAS overlay: pfas_prob4 >= 0.05 (Tufte river -> amber -> terracotta)
    pfas_38 = _sample_utm_grid_to_3857(pfas_p4, xc50, yc50, UX, UY)
    pfas_t = np.where(pfas_38 >= 0.05, (pfas_38 - 0.05) / 0.95, 0.0)
    pfas_rgba = _ramp_rgba(
        pfas_t,
        [
            (0.00, (44, 93, 124, 0)),
            (0.01, (69, 122, 154, 72)),
            (0.35, (44, 93, 124, 132)),
            (0.70, (158, 107, 36, 178)),
            (1.00, (168, 74, 40, 215)),
        ],
    )
    pfas_rgba[pfas_38 < 0.05, 3] = 0

    # 2. Nitrate overlay: no3_prob2 >= 0.05, intensified where no3_prob10 >= 0.10
    no3_p2_38 = _sample_utm_grid_to_3857(no3_p2, xc100, yc100, UX, UY)
    no3_p10_38 = _sample_utm_grid_to_3857(no3_p10, xc100, yc100, UX, UY)
    no3_score = np.where(
        no3_p2_38 >= 0.05,
        np.clip(0.55 * ((no3_p2_38 - 0.05) / 0.95) + 0.45 * np.where(no3_p10_38 >= 0.10, no3_p10_38, 0.0), 0.0, 1.0),
        0.0,
    )
    no3_rgba = _ramp_rgba(
        no3_score,
        [
            (0.00, (158, 107, 36, 0)),
            (0.01, (206, 159, 76, 76)),
            (0.45, (158, 107, 36, 148)),
            (0.75, (168, 74, 40, 192)),
            (1.00, (118, 34, 16, 224)),
        ],
    )
    no3_rgba[no3_p2_38 < 0.05, 3] = 0

    # 3. Head/Flow overlay: active valley/terrace/drift where h_wt_spread_ft >= 5 ft or az_std_l2_deg >= 15 deg
    vtd_38 = _sample_mask_nearest(valley_terrace_drift, xc100, yc100, UX, UY)
    hs_clean = np.where(np.isfinite(h_spread), h_spread, 0.0)
    az_clean = np.where(np.isfinite(az_std), az_std, 0.0)
    hs_38 = _sample_utm_grid_to_3857(hs_clean, xc100, yc100, UX, UY)
    az_38 = _sample_utm_grid_to_3857(az_clean, xc100, yc100, UX, UY)

    hf_active = vtd_38 & ((hs_38 >= 5.0) | (az_38 >= 15.0))
    hs_norm = np.clip((hs_38 - 5.0) / 30.0, 0.0, 1.0)
    az_norm = np.clip((az_38 - 15.0) / 35.0, 0.0, 1.0)
    hf_score = np.where(hf_active, np.maximum(hs_norm, az_norm), 0.0)
    hf_rgba = _ramp_rgba(
        hf_score,
        [
            (0.00, (74, 107, 83, 0)),
            (0.01, (74, 107, 83, 68)),
            (0.45, (118, 134, 72, 128)),
            (0.75, (158, 107, 36, 174)),
            (1.00, (168, 74, 40, 210)),
        ],
    )
    hf_rgba[~hf_active, 3] = 0

    results: dict[str, dict[str, Any]] = {}
    for key, fname, arr in (
        ("pfas", "target_overlay_pfas.png", pfas_rgba),
        ("nitrate", "target_overlay_nitrate.png", no3_rgba),
        ("head_flow", "target_overlay_head_flow.png", hf_rgba),
    ):
        dst = MEDIA_DIR / fname
        img = Image.fromarray(arr, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True, compress_level=9)
        raw = buf.getvalue()
        dst.write_bytes(raw)
        results[key] = {
            "path": f"media/{fname}",
            "width": OVERLAY_NX,
            "height": OVERLAY_NY,
            "bytes": len(raw),
            "kb": round(len(raw) / 1024.0, 1),
        }
        print(f"  [OVL] {fname:30s}: {OVERLAY_NX}x{OVERLAY_NY} RGBA -> {len(raw) / 1024.0:.1f} KB")
    return results


def _build_square_poly(
    lon: float,
    lat: float,
    tr_wgs_utm: pyproj.Transformer,
    tr_utm_wgs: pyproj.Transformer,
) -> list[list[float]]:
    """Return exact 4-corner WGS84 polygon [[lat, lon], ...] for the 1 km UTM block centered at (lon, lat)."""
    ux, uy = tr_wgs_utm.transform(lon, lat)
    corners_utm = [
        (ux - 500.0, uy + 500.0),  # NW
        (ux + 500.0, uy + 500.0),  # NE
        (ux + 500.0, uy - 500.0),  # SE
        (ux - 500.0, uy - 500.0),  # SW
    ]
    poly: list[list[float]] = []
    for cx, cy in corners_utm:
        clon, clat = tr_utm_wgs.transform(cx, cy)
        poly.append([round(float(clat), 5), round(float(clon), 5)])
    return poly


def _build_why_test(category: str, row: dict[str, Any]) -> str:
    n_wells = int(row.get("n_dom_wells_1km") or 0)
    well_lbl = f"{n_wells} domestic well{'s' if n_wells != 1 else ''}"
    corridor = str(row.get("road_corridor") or row.get("cell_id") or "this 1 km cell")

    if category == "west_bank_pfas":
        voi = float(row.get("west_bank_voi_pct") or 0.0)
        p4 = float(row.get("p_ge_4ppt") or 0.0) * 100.0
        p50 = float(row.get("p50_ppt") or 0.0)
        p90 = float(row.get("p90_ppt") or 0.0)
        return (
            f"A single PFAS lab test near {corridor} ({well_lbl} within 1 km) resolves up to "
            f"{voi:.1f}% of the ensemble's West Bank crossing variance; modeled 2026 probability of >= 4 ppt is "
            f"{p4:.0f}% (p50 {p50:.1f} ppt, p90 {p90:.1f} ppt)."
        )
    if category == "pfas":
        p4 = float(row.get("p_ge_4ppt") or 0.0) * 100.0
        p50 = float(row.get("p50_ppt") or 0.0)
        p90 = float(row.get("p90_ppt") or 0.0)
        ent = float(row.get("entropy_bits") or 0.0)
        voi = float(row.get("west_bank_voi_pct") or 0.0)
        return (
            f"Sits right on the modeled 2026 PFAS plume edge near {corridor} with {well_lbl} within 1 km "
            f"(P >= 4 ppt = {p4:.0f}%, entropy {ent:.2f} bits, p50 {p50:.1f} / p90 {p90:.1f} ppt, "
            f"West Bank VOI {voi:.1f}%)."
        )
    if category == "nitrate":
        p2 = float(row.get("p_ge_2mgl") or 0.0) * 100.0
        p10 = float(row.get("p_ge_10mgl") or 0.0) * 100.0
        p50 = float(row.get("p50_mgl") or 0.0)
        p90 = float(row.get("p90_mgl") or 0.0)
        extra = f" and {p10:.0f}% chance of >= 10 mg/L EPA MCL" if p10 >= 1.0 else ""
        return (
            f"High nitrate decision uncertainty near {corridor} ({well_lbl} within 1 km): ensemble shows "
            f"{p2:.0f}% probability of >= 2 mg/L elevated NO3-N{extra} (p50 {p50:.1f} / p90 {p90:.1f} mg/L)."
        )
    # head_flow
    h_sp = float(row.get("h_p10_p90_spread_ft") or 0.0)
    az_sd = float(row.get("az_circ_std_deg") or 0.0)
    c_pfas = float(row.get("plume_corr_pfas") or 0.0)
    c_no3 = float(row.get("plume_corr_no3") or 0.0)
    return (
        f"Static water-level measurements near {corridor} ({well_lbl} within 1 km) tighten a {h_sp:.1f} ft "
        f"ensemble water-table spread and {az_sd:.1f}° flow-direction SD (plume correlation |r| = {c_pfas:.2f} PFAS / {c_no3:.2f} NO3-N)."
    )


def export_testing_targets_map_json(next20: dict[str, Any]) -> dict[str, Any]:
    """Export zero-PII data/testing_targets_map.json with all 70 ranked targets and 1 km UTM squares."""
    tr_wgs_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    tr_utm_wgs = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    category_sources: list[tuple[str, str]] = [
        ("west_bank_pfas", "top10_pfas_west_bank_voi"),
        ("pfas", "top20_pfas"),
        ("nitrate", "top20_nitrate"),
        ("head_flow", "top20_head_flow"),
    ]

    # Map rounded spatial center -> categories containing it for cross-benefit badges (also_in)
    def _cell_key(row: dict[str, Any]) -> str:
        return f"{round(float(row['lat']), 3):.3f},{round(float(row['lon']), 3):.3f}"

    cats_by_loc: dict[str, list[str]] = defaultdict(list)
    for cat_key, src_key in category_sources:
        for row in next20.get(src_key, []):
            lk = _cell_key(row)
            if cat_key not in cats_by_loc[lk]:
                cats_by_loc[lk].append(cat_key)

    targets: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    seen_uids: set[str] = set()

    for cat_key, src_key in category_sources:
        rows = next20.get(src_key, [])
        counts[cat_key] = len(rows)
        for idx, row in enumerate(rows):
            cid = str(row["cell_id"])
            rank = int(row.get("voi_rank") if cat_key == "west_bank_pfas" else row.get("rank", idx + 1))
            lat = round(float(row["lat"]), 5)
            lon = round(float(row["lon"]), 5)
            permits = [str(p) for p in (row.get("sample_permit_ids") or [])[:3]]
            dist_jac = round(float(row["dist_jac_km"]), 2) if row.get("dist_jac_km") is not None else None

            if cat_key in ("west_bank_pfas", "pfas"):
                metrics: dict[str, Any] = {
                    "p_ge_4ppt": round(float(row.get("p_ge_4ppt", 0.0)), 4),
                    "p_ge_10ppt": round(float(row.get("p_ge_10ppt", 0.0)), 4),
                    "p50_ppt": round(float(row.get("p50_ppt", 0.0)), 2),
                    "p90_ppt": round(float(row.get("p90_ppt", 0.0)), 2),
                    "entropy_bits": round(float(row.get("entropy_bits", 0.0)), 4),
                    "west_bank_voi_pct": round(float(row.get("west_bank_voi_pct", 0.0)), 2),
                    "score": round(float(row.get("score", 0.0)), 3),
                }
            elif cat_key == "nitrate":
                metrics = {
                    "p_ge_2mgl": round(float(row.get("p_ge_2mgl", 0.0)), 4),
                    "p_ge_5mgl": round(float(row.get("p_ge_5mgl", 0.0)), 4),
                    "p_ge_10mgl": round(float(row.get("p_ge_10mgl", 0.0)), 4),
                    "p50_mgl": round(float(row.get("p50_mgl", 0.0)), 2),
                    "p90_mgl": round(float(row.get("p90_mgl", 0.0)), 2),
                    "entropy_2mgl_bits": round(float(row.get("entropy_2mgl_bits", 0.0)), 4),
                    "entropy_10mgl_bits": round(float(row.get("entropy_10mgl_bits", 0.0)), 4),
                    "score": round(float(row.get("score", 0.0)), 3),
                }
            else:
                metrics = {
                    "h_p10_p90_spread_ft": round(float(row.get("h_p10_p90_spread_ft", 0.0)), 2),
                    "az_circ_std_deg": round(float(row.get("az_circ_std_deg", 0.0)), 1),
                    "plume_corr_pfas": round(float(row.get("plume_corr_pfas", 0.0)), 3),
                    "plume_corr_no3": round(float(row.get("plume_corr_no3", 0.0)), 3),
                    "score": round(float(row.get("score", 0.0)), 2),
                }

            uid = f"{cat_key}:{cid}"
            if uid in seen_uids:
                uid = f"{cat_key}:{cid}_{rank}"
            seen_uids.add(uid)

            also_in = [c for c in cats_by_loc[_cell_key(row)] if c != cat_key]
            square_poly = _build_square_poly(lon, lat, tr_wgs_utm, tr_utm_wgs)

            targets.append(
                {
                    "uid": uid,
                    "category": cat_key,
                    "cell_id": cid,
                    "rank": rank,
                    "region": str(row.get("region") or "Jackson Hole"),
                    "road_corridor": str(row.get("road_corridor") or cid),
                    "lat": lat,
                    "lon": lon,
                    "n_dom_wells_1km": int(row.get("n_dom_wells_1km") or 0),
                    "sample_permit_ids": permits,
                    "dist_jac_km": dist_jac,
                    "metrics": metrics,
                    "also_in": also_in,
                    "square_poly": square_poly,
                    "why_test": _build_why_test(cat_key, row),
                }
            )

    doc: dict[str, Any] = {
        "version": 1,
        "generated_at": _utc_now_iso(),
        "privacy_guarantee": str(
            next20.get(
                "privacy_guarantee",
                "Strict zero-PII: 1 km UTM cells, anonymized road corridors (street numbers stripped), well counts, and public WSEO permit IDs only.",
            )
        ),
        "n_candidate_cells": next20.get("n_candidate_cells", {}),
        "overlay_bounds": WGS84_BOUNDS,
        "overlays": {
            "pfas": "media/target_overlay_pfas.png",
            "nitrate": "media/target_overlay_nitrate.png",
            "head_flow": "media/target_overlay_head_flow.png",
        },
        "categories": {
            "west_bank_pfas": {
                "id": "west_bank_pfas",
                "label": "West Bank PFAS",
                "short_label": "WB PFAS",
                "color": "#a84a28",
                "overlay_key": "pfas",
                "count": counts.get("west_bank_pfas", 0),
                "metric_title": "West Bank Crossing Value of Information (VOI)",
                "metric_explainer": "Top 10 sentinel corridors where a single certified PFAS well test eliminates the largest share of ensemble variance on whether airport PFAS crosses under the Snake River into West Bank wells.",
            },
            "pfas": {
                "id": "pfas",
                "label": "PFAS Plume Edge",
                "short_label": "PFAS Edge",
                "color": "#2c5d7c",
                "overlay_key": "pfas",
                "count": counts.get("pfas", 0),
                "metric_title": "PFAS Decision Entropy x Domestic Exposure",
                "metric_explainer": "Top 20 corridors along the uncertain 2026 EPA 4 ppt plume margin ranked by binary Shannon entropy H(P >= 4 ppt) weighted by log2(2 + domestic wells within 1 km).",
            },
            "nitrate": {
                "id": "nitrate",
                "label": "Nitrate (NO3-N)",
                "short_label": "Nitrate",
                "color": "#9e6b24",
                "overlay_key": "nitrate",
                "count": counts.get("nitrate", 0),
                "metric_title": "Nitrate Exceedance Entropy x Domestic Exposure",
                "metric_explainer": "Top 20 corridors across Fish Creek, South Park, and Hoback where a private well nitrate test best resolves whether shallow groundwater exceeds 2 mg/L elevated or 10 mg/L EPA MCL.",
            },
            "head_flow": {
                "id": "head_flow",
                "label": "Water Table / Flow",
                "short_label": "Water Table",
                "color": "#4a6b53",
                "overlay_key": "head_flow",
                "count": counts.get("head_flow", 0),
                "metric_title": "Water-Table Spread & Flow-Direction Uncertainty",
                "metric_explainer": "Top 20 corridors where measuring static water level (depth to water) best constrains the 64-member ensemble water-table p10-p90 spread and Layer 2 flow direction.",
            },
        },
        "targets": targets,
    }

    _assert_zero_pii(doc)
    raw_bytes = (json.dumps(doc, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    OUT_TARGETS_MAP_JSON_PATH.write_bytes(raw_bytes)
    print(
        f"Wrote {OUT_TARGETS_MAP_JSON_PATH} ({len(raw_bytes) / 1024:.1f} KB, "
        f"{len(targets)} targets) — zero PII verified."
    )
    return doc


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

    # 1. Quantize & export 13 standalone evaluation PNGs into static/media/
    figures: list[dict[str, Any]] = []
    for src_name, dst_name, caption in FIGURE_MAP:
        meta = quantize_png_under_budget(ENS_DIR / src_name, MEDIA_DIR / dst_name)
        meta["caption"] = caption
        figures.append(meta)
        print(
            f"  [PNG] {dst_name:32s}: {meta['width']}x{meta['height']} ({meta['colors']} colors) -> {meta['kb']:.1f} KB"
        )

    # 1b. Remove obsolete multi-panel composite PNGs from static/media/
    for old_name in OBSOLETE_MEDIA_FILES:
        old_path = MEDIA_DIR / old_name
        if old_path.is_file():
            old_path.unlink()
            print(f"  [DEL] Removed obsolete composite {old_path.name}")

    # 1c. Export 3 transparent 360x480 EPSG:3857 uncertainty overlay PNGs
    export_uncertainty_overlays()

    # 1d. Export zero-PII data/testing_targets_map.json
    export_testing_targets_map_json(next20)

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
