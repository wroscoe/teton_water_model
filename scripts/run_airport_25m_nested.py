#!/usr/bin/env python3
"""
Deliverable 2 (Track 1C): 25 m Airport -> Snake River -> West Bank
10-Layer Nested River-Crossing Test on RTX PRO 5000 Blackwell.

Scientific question:
  At 100 m (promoted M8a), Layer 1 beneath the Snake River & West Bank is 22-28 m thick,
  and even with gaining-reach capture fixed (is_gaining_reach = 1,2,4,5,6,8), deep Layer-2
  underflow still puts 41.1 ppt (M8a deterministic) / 69.1 ppt (ensemble p50) onto the
  West Bank (P >= 4 ppt = 100%).
  Does resolving 25 m braided Snake River & Spring Creek channels AND splitting Layer 1
  into 5 thin shallow slices (2.5, 3.0, 4.0, 5.5, remainder) + Layer 2 into 2 slices
  (7.5, 7.5 m) (10 layers total) intercept the plume before it crosses, or does deep
  underflow still cross beneath the Snake River to West Bank?

Strict file ownership:
  - Script: scripts/run_airport_25m_nested.py
  - Outputs: /hd2/cache/powjh-water-map/airport_25m/*
  - Symlink: /hd2/cache/powjh-water-map/eval_runs/airport_25m -> /hd2/cache/powjh-water-map/airport_25m
  - Zero WSEO owner PII anywhere; does NOT modify repo data/*, static/*, tests/*, or mf6/*.
"""

from __future__ import annotations

import gc
import heapq
import html
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import matplotlib.patches as mpatches
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
import requests
from scipy.ndimage import distance_transform_edt, label, map_coordinates
import shapely
from shapely.geometry import LineString, box as shapely_box, shape as shapely_shape
from shapely.ops import unary_union
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_gpu_flow_3d as gpu_mod
import build_mf6_gwf as gwf_mod
import fetch_prism_climate as prism_mod

# -----------------------------------------------------------------------------
# Paths & Constants
# -----------------------------------------------------------------------------
MF6_ROOT = Path("/hd2/cache/powjh-water-map/mf6")
GRID_100_NPZ = MF6_ROOT / "grid_3d.npz"
FLOW_233_NPZ = MF6_ROOT / "gpu" / "gpu_flow_233sp.npz"
PFAS_M8A_NPZ = MF6_ROOT / "gpu" / "gpu_pfas_3d.npz"
CAL_M8A_JSON = MF6_ROOT / "gpu" / "gpu_calibration.json"
BEST_PARAMS_JSON = MF6_ROOT / "gwf" / "gwf_best_params.json"
FORCING_JSON = MF6_ROOT / "forcing" / "forcing_quarterly.json"
ENSEMBLE_SUMMARY_JSON = Path("/hd2/cache/powjh-water-map/m8_ensemble/ensemble_summary.json")

DEM_PATH = Path("/hd2/cache/powjh-water-map/dem/jh_3dep_10m.tif")
NHD_STREAMS_CACHE = Path("/hd2/cache/powjh-water-map/nhd_streams_cache.json")
NHD_TRIB_CACHE = Path("/hd2/cache/powjh-water-map/nhd_l6_tributaries.json")
IMPAIRED_GEOJSON = ROOT_DIR / "data" / "impaired_streams.geojson"
STORY_JSON = ROOT_DIR / "data" / "pfas_airport_story.json"
M8A_PFAS_JSON = ROOT_DIR / "data" / "gpu_pfas_3d.json"

OUT_DIR = Path("/hd2/cache/powjh-water-map/airport_25m")
SYMLINK_PATH = Path("/hd2/cache/powjh-water-map/eval_runs/airport_25m")
NHD_L6_SNAKE_GV_CACHE = OUT_DIR / "nhd_l6_snake_gv_25m.json"

# Nested 25 m x 10-layer UTM 12N domain (exact 4x4 refinement of M8a 100 m rows 25..224, cols 70..189)
X_MIN = 511500.0
X_MAX = 523500.0
Y_MIN = 4814500.0
Y_MAX = 4834500.0
DELR = 25.0
DELC = 25.0
CELL_AREA = DELR * DELC  # 625 m^2
NX = 480
NY = 800
NLAY = 10
N_CONV = 9  # L0..L8 convertible, L9 confined basement

# 50 m apples-to-apples reporting grid inside nested box (exact 2x2 aggregation of 25 m cells)
DX_50 = 50.0
NX_50 = 240
NY_50 = 400

H_REF = 1900.0
M_TO_FT = 1.0 / 0.3048
FT_TO_M = 0.3048
M3D_TO_CFS = 35.3146667 / 86400.0
SNAKE_MOOSE_CH = 0.08
SNAKE_FLAT_CH = 0.85

# Transport parameters (matching run_gpu_pfas_3d.py exactly, with finer dt=2.0 d for 25 m braids!)
N_PARTICLES = 1_500_000
DT_DAYS = 2.0
SEED = 20260425

APRON_LAT_MIN = 43.6008
APRON_LAT_MAX = 43.6070
APRON_LON_MIN = -110.7398
APRON_LON_MAX = -110.7355

ZONE_NE = [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05]
ZONE_R = [1.4, 1.4, 1.4, 1.4, 1.8, 2.0, 2.0, 1.4, 1.4, 2.0]
ZONE_BETA = [0.20, 0.18, 0.25, 0.25, 0.35, 0.35, 0.35, 0.18, 0.18, 0.35]
ZONE_VVAD = [0.8, 0.8, 0.8, 0.8, 0.3, 0.1, 0.1, 1.2, 0.8, 0.1]
ZONE_SY_TOP = [0.24, 0.24, 0.22, 0.20, 0.15, 0.10, 0.03, 0.30, 0.26, 0.03]

K_IM_DAY = 1.0 / 730.0
AWI_FRAC = 0.12
AWI_HALF_LIFE_DAYS = 3.0 * 365.25
D_MOL_M2D = 5.0e-5

RIV_GROUPS = {
    1: {"name": "snake_upper", "width_m": 65.0, "bed_depth_m": 1.50},
    2: {"name": "snake_lower", "width_m": 60.0, "bed_depth_m": 1.50},
    3: {"name": "gros_ventre", "width_m": 25.0, "bed_depth_m": 1.00},
    4: {"name": "fish_creek", "width_m": 10.0, "bed_depth_m": 0.80},
    5: {"name": "flat_creek_upper", "width_m": 10.0, "bed_depth_m": 0.80},
    6: {"name": "flat_creek_lower", "width_m": 10.0, "bed_depth_m": 0.80},
    7: {"name": "hoback", "width_m": 22.0, "bed_depth_m": 1.00},
    8: {"name": "spring_creek", "width_m": 5.5, "bed_depth_m": 0.70},
    9: {"name": "mountain_tributaries", "width_m": 4.5, "bed_depth_m": 0.55},
}

# Sentinel downgradient corridors (strictly PII-free named road corridors)
SENTINEL_CORRIDORS = [
    {"id": "moulton_loop", "name": "Moulton Loop Rd", "bank": "East Bank", "lat": 43.59123, "lon": -110.76463},
    {"id": "golf_tennis", "name": "JH Golf & Tennis", "bank": "East Bank", "lat": 43.57670, "lon": -110.77670},
    {"id": "w_queens_ln", "name": "W Queens Ln", "bank": "Snake / West Edge", "lat": 43.56426, "lon": -110.78950},
    {"id": "n_prince_pl", "name": "N Prince Pl", "bank": "West Bank", "lat": 43.55528, "lon": -110.80191},
    {"id": "w_john_dodge", "name": "W John Dodge Rd", "bank": "West Bank", "lat": 43.54630, "lon": -110.81432},
    {"id": "wiley_ln", "name": "Wiley Ln", "bank": "West Bank (Lower)", "lat": 43.51932, "lon": -110.83915},
]

# Cross-section transect: JAC Apron -> Snake River -> West Bank (John Dodge)
XSEC_START_UTM = (521400.0, 4828000.0)  # Upgradient east of JAC apron
XSEC_END_UTM = (513600.0, 4820100.0)    # West Bank beyond W John Dodge Rd (~11.1 km NE->SW)
XSEC_NS = 220                           # ~50.5 m horizontal bins
XSEC_NZ = 120                           # 1.5 m vertical bins (z_elev from 1810 to 1990 m)
XSEC_Z_MIN = 1810.0
XSEC_Z_MAX = 1990.0
XSEC_HALF_WIDTH_M = 350.0               # +/- 350 m swath perpendicular to transect

# Three Track-1C Riverbed / Anisotropy Scenarios
SCENARIOS = [
    {
        "id": "25m_base",
        "label": "Scenario A: 25 m Base (M8a Kh/Kv=9, 1.0x bed C)",
        "short": "A: 25m Base",
        "kh_kv": 9.0,
        "snake_spring_cond_mult": 1.0,
        "color": "#2c5d7c",
    },
    {
        "id": "25m_high_capture",
        "label": "Scenario B: 25 m High-Capture (Kh/Kv=4, 3.0x bed C)",
        "short": "B: High Capture",
        "kh_kv": 4.0,
        "snake_spring_cond_mult": 3.0,
        "color": "#4a6b53",
    },
    {
        "id": "25m_clogged_aniso",
        "label": "Scenario C: 25 m Clogged/Aniso (Kh/Kv=20, 0.33x bed C)",
        "short": "C: Clogged/Aniso",
        "kh_kv": 20.0,
        "snake_spring_cond_mult": 0.33,
        "color": "#a84a28",
    },
]

# Tufte warm-paper palette
PAPER = "#f7f6f2"
SURFACE = "#fdfcf9"
INK = "#1f2428"
MUTED = "#5b646b"
RULE = "#d6d1c6"
RIVER_COL = "#2c5d7c"
TERRA_COL = "#a84a28"
MOSS_COL = "#4a6b53"
AMBER_COL = "#9e6b24"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def interp_active_bilinear(
    arr_100: np.ndarray,
    act_100: np.ndarray,
    rf_25: np.ndarray,
    cf_25: np.ndarray,
) -> np.ndarray:
    """Bilinear interpolation from 100 m grid to 25 m grid, filling inactive cells via nearest active."""
    if not act_100.all():
        _, idx = distance_transform_edt(~act_100, return_indices=True)
        filled = arr_100[idx[0], idx[1]].astype(np.float64)
    else:
        filled = arr_100.astype(np.float64)
    return map_coordinates(filled, [rf_25, cf_25], order=1, mode="nearest")


def _extract_lines(geom: Any) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "LineString":
        return [geom] if geom.length > 1.0 else []
    if gt in ("MultiLineString", "GeometryCollection"):
        out: list[LineString] = []
        for sub in geom.geoms:
            out.extend(_extract_lines(sub))
        return out
    return []


def _proj_geom(geom: Any, to_utm: pyproj.Transformer) -> Any:
    return shapely.transform(geom, lambda coords: np.column_stack(to_utm.transform(coords[:, 0], coords[:, 1])))


def load_or_fetch_nhd_l6_snake_gv() -> dict[str, Any]:
    """Load cached NHD Layer 6 Snake River & Gros Ventre flowlines inside our 25 m box."""
    if NHD_L6_SNAKE_GV_CACHE.is_file():
        return json.loads(NHD_L6_SNAKE_GV_CACHE.read_text(encoding="utf-8"))
    url = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6/query"
    params = {
        "geometry": "-110.87,43.47,-110.70,43.67",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "outSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "where": "gnis_name IN ('Snake River','Gros Ventre River')",
        "outFields": "gnis_name,ftype,fcode",
        "f": "geojson",
    }
    for attempt in range(1, 4):
        try:
            resp = requests.get(url, params=params, timeout=30, headers={"User-Agent": "powjh-water-map/1.0"})
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("features"):
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                NHD_L6_SNAKE_GV_CACHE.write_text(json.dumps(payload), encoding="utf-8")
                return payload
        except Exception as exc:
            print(f"[NHD] Attempt {attempt}/3 failed: {exc}", file=sys.stderr)
            time.sleep(2.0 * attempt)
    raise RuntimeError("Failed to fetch NHD L6 Snake River & Gros Ventre flowlines")


def build_riv_cells_25m(
    act_2d: np.ndarray,
    top_25: np.ndarray,
    dem_arr: np.ndarray,
    dem_inv: Any,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    to_utm: pyproj.Transformer,
    from_utm: pyproj.Transformer,
    grid_100: Any,
    base_params: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Rasterize 25 m braided Snake River (L6 polylines + L7 braided StreamRiver polygon),
    Gros Ventre, Fish Creek, Flat Creek, Spring Creek, and mountain tributaries using
    10 m DEM thalweg extraction and M8a-consistent unit conductance scaling."""
    t0 = time.perf_counter()
    clip_utm = shapely_box(X_MIN, Y_MIN, X_MAX, Y_MAX)
    utm_tr = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NX, NY)

    # 1. Load vector river geometries
    nhd_l6 = load_or_fetch_nhd_l6_snake_gv()
    snake_lines: list[LineString] = []
    gv_lines: list[LineString] = []
    for feat in nhd_l6.get("features") or []:
        gname = (feat.get("properties") or {}).get("gnis_name")
        if not feat.get("geometry"):
            continue
        gu = _proj_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
        if gname == "Snake River":
            snake_lines.extend(_extract_lines(gu))
        elif gname == "Gros Ventre River":
            gv_lines.extend(_extract_lines(gu))

    # Braided Snake River StreamRiver polygon (NHD Layer 7 in nhd_streams_cache.json)
    streams_cache = json.loads(NHD_STREAMS_CACHE.read_text(encoding="utf-8"))
    snake_l7_polys = []
    for feat in streams_cache.get("layer7") or []:
        if feat.get("geometry"):
            gp = _proj_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            if not gp.is_empty:
                snake_l7_polys.append(gp)
    snake_l7_union = unary_union(snake_l7_polys) if snake_l7_polys else None

    # Fish Creek & Flat Creek from impaired_streams.geojson
    imp = json.loads(IMPAIRED_GEOJSON.read_text(encoding="utf-8"))
    fish_ids = {"WYSR170401030101_01", "WYSR170401030101_02"}
    flat_ids = {"WYSR170401030205_01", "WYSR170401030205_02", "WYSR170401030205_03"}
    fish_lines: list[LineString] = []
    flat_lines: list[LineString] = []
    for feat in imp.get("features") or []:
        au_id = (feat.get("properties") or {}).get("au_id")
        if not feat.get("geometry"):
            continue
        if au_id in fish_ids:
            fish_lines.extend(_extract_lines(_proj_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)))
        elif au_id in flat_ids:
            flat_lines.extend(_extract_lines(_proj_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)))

    # Pre-sample 3x3 10m DEM sub-grid per 25 m cell rapidly via vectorized map_coordinates
    # (for every RIV candidate cell we compute 5th-percentile 10 m DEM thalweg)
    sub_off = np.array([-8.333, 0.0, 8.333], dtype=np.float64)
    sx_o, sy_o = np.meshgrid(sub_off, sub_off)
    sx_o = sx_o.ravel()
    sy_o = sy_o.ravel()

    def sample_cells_thalweg(cells_rc: list[tuple[int, int]]) -> np.ndarray:
        if not cells_rc:
            return np.empty(0, dtype=np.float64)
        rr = np.array([rc[0] for rc in cells_rc], dtype=np.int64)
        cc = np.array([rc[1] for rc in cells_rc], dtype=np.int64)
        cx = x_2d[rr, cc][:, None] + sx_o[None, :]
        cy = y_2d[rr, cc][:, None] + sy_o[None, :]
        slon, slat = from_utm.transform(cx.ravel(), cy.ravel())
        cf_d, rf_d = dem_inv @ (slon, slat)
        elevs = map_coordinates(dem_arr, [rf_d - 0.5, cf_d - 0.5], order=1, mode="nearest").reshape(len(cells_rc), -1)
        return np.percentile(elevs, 10, axis=1)

    def rasterize_lines(lines: list[LineString]) -> np.ndarray:
        if not lines:
            return np.zeros((NY, NX), dtype=bool)
        return rasterize(
            shapes=((ln, 1) for ln in lines),
            out_shape=(NY, NX),
            transform=utm_tr,
            fill=0,
            dtype=np.uint8,
            all_touched=True,
        ) > 0

    def cell_line_lengths(cells_rc: list[tuple[int, int]], lines_u: Any) -> np.ndarray:
        out = np.empty(len(cells_rc), dtype=np.float64)
        for i, (r, c) in enumerate(cells_rc):
            x0 = X_MIN + c * DELR
            y1 = Y_MAX - r * DELC
            inter = lines_u.intersection(shapely_box(x0, y1 - DELC, x0 + DELR, y1))
            out[i] = float(np.clip(inter.length, 0.4 * DELR, 2.0 * DELR)) if not inter.is_empty else float(DELR)
        return out

    # Compute M8a 100 m reference total conductance in our nested box for gid=1 & gid=2
    # so our braided multi-cell 25 m Snake River matches M8a's exact calibrated unit reach conductance!
    c_map_base = {
        1: base_params["c_snake_upper"],
        2: base_params["c_snake_lower"],
        3: base_params["c_gros_ventre"],
        4: base_params["c_fish_creek"],
        5: base_params.get("c_flat_creek_upper", 1.45 * base_params["c_flat_creek"]),
        6: base_params["c_flat_creek"],
        8: base_params.get("c_spring_creek", 0.85),
        9: base_params.get("c_mountain_tribs", 1.80),
    }
    rc100 = grid_100["riv_cells"]
    rx100 = grid_100["xc"][rc100[:, 1].astype(int)]
    ry100 = grid_100["yc"][rc100[:, 0].astype(int)]
    in_box_100 = (rx100 >= X_MIN) & (rx100 <= X_MAX) & (ry100 >= Y_MIN) & (ry100 <= Y_MAX)
    m8a_area_target = {}
    for g_id in (1, 2):
        m = in_box_100 & (rc100[:, 2] == g_id)
        m8a_area_target[g_id] = float((rc100[m, 6] * rc100[m, 7]).sum())

    occupied: dict[tuple[int, int], float] = {}
    rows_out: list[list[float]] = []

    # --- A. Braided Snake River (gid=1 north of 43.493, gid=2 south) ---
    m_snk_l6 = rasterize_lines(snake_lines)
    m_snk_l7 = (
        rasterize([(snake_l7_union, 1)], out_shape=(NY, NX), transform=utm_tr, fill=0, dtype=np.uint8, all_touched=True) > 0
        if snake_l7_union is not None
        else np.zeros((NY, NX), dtype=bool)
    )
    m_snk = (m_snk_l6 | m_snk_l7) & act_2d
    rr_s, cc_s = np.nonzero(m_snk)
    snk_cells = [(int(r), int(c)) for r, c in zip(rr_s, cc_s)]

    # Smooth monotonic north->south thalweg profile along the braided Snake River corridor
    raw_tw_s = sample_cells_thalweg(snk_cells)
    # Build row-wise 15th-percentile thalweg across braids, enforce strict N->S monotonicity
    row_tw = np.full(NY, np.nan, dtype=np.float64)
    by_row: dict[int, list[float]] = {}
    for (r, _c), tw in zip(snk_cells, raw_tw_s):
        by_row.setdefault(r, []).append(float(tw))
    for r, vals in by_row.items():
        row_tw[r] = float(np.percentile(vals, 15))
    valid_r = np.where(np.isfinite(row_tw))[0]
    row_tw_interp = np.interp(np.arange(NY), valid_r, row_tw[valid_r])
    row_tw_mono = np.minimum.accumulate(row_tw_interp)

    # Compute wetted area per braided Snake cell and normalize per gid (1, 2) to match M8a unit conductance!
    # Main L7 polygon cells get full 625 m^2 weight; L6-only narrow side braids get 0.65 * 625 m^2 weight
    snk_raw_area = np.array([
        CELL_AREA if m_snk_l7[r, c] else (0.65 * CELL_AREA)
        for r, c in snk_cells
    ], dtype=np.float64)
    snk_gids = np.array([1 if float(lat_2d[r, c]) >= 43.493 else 2 for r, c in snk_cells], dtype=np.int64)
    snk_eff_area = snk_raw_area.copy()
    for g_id in (1, 2):
        mg = (snk_gids == g_id)
        if mg.any() and m8a_area_target.get(g_id, 0.0) > 0.0:
            scale_g = m8a_area_target[g_id] / float(snk_raw_area[mg].sum())
            snk_eff_area[mg] *= scale_g

    # Snake chainage fraction matched to full-valley M8a chainage (y=4837000..4788000)
    # In M8a, Snake Upper runs ~y=4836500 (ch=0.05) down to Wilson Bridge y=4815500 (ch=0.45)
    # Interpolate M8a chainage directly by y-coordinate
    m100_snk = (rc100[:, 2] == 1) | (rc100[:, 2] == 2)
    y100_s = ry100[m100_snk]
    ch100_s = rc100[m100_snk, 5]
    ord_y = np.argsort(y100_s)
    y100_u, uidx = np.unique(y100_s[ord_y], return_index=True)
    ch100_u = ch100_s[ord_y][uidx]

    for idx_i, (r, c) in enumerate(snk_cells):
        gid = int(snk_gids[idx_i])
        tw = float(row_tw_mono[r])
        rbot = tw - float(RIV_GROUPS[gid]["bed_depth_m"])
        ch = float(np.interp(y_2d[r, c], y100_u, ch100_u))
        # Store effective wetted area as clen = eff_area / width_m, wid = width_m so wid * clen == eff_area
        wid = float(RIV_GROUPS[gid]["width_m"])
        clen = float(snk_eff_area[idx_i] / wid)
        occupied[(r, c)] = tw
        rows_out.append([float(r), float(c), float(gid), round(tw, 3), round(rbot, 3), round(ch, 5), round(clen, 3), wid])

    # Compute Snake River centerline x and riverbed elevation rbot per row for crossing diagnostics
    snake_cx_row = np.full(NY, np.nan, dtype=np.float64)
    snake_west_edge_row = np.full(NY, np.nan, dtype=np.float64)
    snake_rbot_row = np.full(NY, np.nan, dtype=np.float64)
    for r in range(NY):
        cs = np.where(m_snk[r])[0]
        if len(cs):
            xs = x_2d[r, cs]
            snake_cx_row[r] = float(np.median(xs))
            snake_west_edge_row[r] = float(xs.min()) - 50.0
            snake_rbot_row[r] = float(row_tw_mono[r] - 1.50)
    vr = np.where(np.isfinite(snake_cx_row))[0]
    snake_cx_row = np.interp(np.arange(NY), vr, snake_cx_row[vr])
    snake_west_edge_row = np.interp(np.arange(NY), vr, snake_west_edge_row[vr])
    snake_rbot_row = np.interp(np.arange(NY), vr, snake_rbot_row[vr])

    # --- B. Helper for downstream-ordered single-thread rivers & tributaries ---
    def add_single_thread_river(
        lines: list[LineString],
        gid_fn,
        upstream_score_fn,
        ch_from_m8a_gid: int | None = None,
    ) -> None:
        if not lines:
            return
        rmask = rasterize_lines(lines) & act_2d
        rr, cc = np.nonzero(rmask)
        cells = [(int(r), int(c)) for r, c in zip(rr, cc)]
        if not cells:
            return
        lines_u = unary_union(lines)
        raw_tw = sample_cells_thalweg(cells)
        clens = cell_line_lengths(cells, lines_u)

        # Order downstream via Dijkstra on 8-connected graph from highest upstream_score
        cell_set = set(cells)
        start = max(cells, key=upstream_score_fn)
        dist = {start: 0.0}
        pq = [(0.0, start)]
        unvis = set(cell_set)
        while unvis:
            while pq:
                d, cur = heapq.heappop(pq)
                if cur not in unvis:
                    continue
                unvis.remove(cur)
                r, c = cur
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nb = (r + dr, c + dc)
                        if nb in unvis:
                            nd = d + math.hypot(dr * DELC, dc * DELR)
                            if nd < dist.get(nb, float("inf")):
                                dist[nb] = nd
                                heapq.heappush(pq, (nd, nb))
            if unvis:
                vis = [p for p in cell_set if p not in unvis]
                # Fast nearest bridge using numpy
                u_arr = np.array(list(unvis), dtype=np.float64)
                v_arr = np.array(vis, dtype=np.float64)
                d2 = ((u_arr[:, None, :] - v_arr[None, :, :]) ** 2).sum(axis=2)
                ui, vi = np.unravel_index(int(np.argmin(d2)), d2.shape)
                u = tuple(int(z) for z in u_arr[ui])
                v = tuple(int(z) for z in v_arr[vi])
                dist[u] = dist[v] + math.sqrt(float(d2[ui, vi])) * DELR
                heapq.heappush(pq, (dist[u], u))

        idx_by_rc = {rc: i for i, rc in enumerate(cells)}
        ordered = sorted(cells, key=lambda rc: (dist[rc], -upstream_score_fn(rc)))
        tw_ord = np.array([raw_tw[idx_by_rc[rc]] for rc in ordered], dtype=np.float64)
        tw_mono = np.minimum.accumulate(tw_ord)

        # Anchor mouth >= receiving river
        conf_elev = None
        for rc in reversed(ordered):
            if rc in occupied:
                conf_elev = occupied[rc]
                break
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (rc[0] + dr, rc[1] + dc) in occupied:
                        conf_elev = occupied[(rc[0] + dr, rc[1] + dc)]
                        break
                if conf_elev is not None:
                    break
            if conf_elev is not None:
                break
        if conf_elev is not None:
            tw_mono = np.minimum.accumulate(np.maximum(tw_mono, conf_elev))

        max_d = max(max(dist.values()), 1.0)
        # Optional M8a chainage lookup (e.g., Gros Ventre lower armoring ch > 0.48)
        m8a_pts = None
        if ch_from_m8a_gid is not None:
            mg = (rc100[:, 2] == ch_from_m8a_gid)
            if mg.any():
                m8a_pts = (rx100[mg], ry100[mg], rc100[mg, 5])

        for i, (r, c) in enumerate(ordered):
            if (r, c) in occupied:
                continue
            gid, wid, bed_d = gid_fn(r, c)
            tw = float(tw_mono[i])
            rbot = tw - bed_d
            if m8a_pts is not None:
                d2m = (m8a_pts[0] - x_2d[r, c]) ** 2 + (m8a_pts[1] - y_2d[r, c]) ** 2
                ch = float(m8a_pts[2][int(np.argmin(d2m))])
            else:
                ch = float(dist[(r, c)] / max_d)
            cl = float(clens[idx_by_rc[(r, c)]])
            occupied[(r, c)] = tw
            rows_out.append([float(r), float(c), float(gid), round(tw, 3), round(rbot, 3), round(ch, 5), round(cl, 3), wid])

    # Gros Ventre (gid=3)
    add_single_thread_river(
        gv_lines,
        lambda r, c: (3, 25.0, 1.00),
        lambda rc: float(x_2d[rc[0], rc[1]]) + 0.35 * float(y_2d[rc[0], rc[1]]),
        ch_from_m8a_gid=3,
    )
    # Flat Creek (gid=5/6)
    add_single_thread_river(
        flat_lines,
        lambda r, c: (5 if (float(lat_2d[r, c]) > 43.542 or float(lon_2d[r, c]) > -110.680) else 6, 10.0, 0.80),
        lambda rc: float(x_2d[rc[0], rc[1]]) + float(y_2d[rc[0], rc[1]]),
    )
    # Fish Creek (gid=4)
    add_single_thread_river(
        fish_lines,
        lambda r, c: (4, 10.0, 0.80),
        lambda rc: float(y_2d[rc[0], rc[1]]),
    )

    # --- C. NHD L6 Tributaries (Spring Creek gid=8 & Mountain/Valley Tribs gid=9) ---
    trib_payload = json.loads(NHD_TRIB_CACHE.read_text(encoding="utf-8"))
    connector_fcodes: dict[tuple[str, str], set[int]] = {
        ("Lake Creek", "01600788"): {46003, 33400},
        ("Ditch Creek", "01599265"): {46003, 33600},
        ("Fall Creek", "01599663"): {46003},
        ("Nowlin Creek", "01601878"): {46003, 42807},
    }
    trib_per: dict[tuple[str, str], list[LineString]] = {}
    trib_int: dict[tuple[str, str], list[LineString]] = {}
    for feat in trib_payload.get("features") or []:
        props = feat.get("properties") or {}
        gname = str(props.get("gnis_name") or "").strip()
        gnid = str(props.get("gnis_id") or "").strip()
        fcode = int(props.get("fcode") or 0)
        if gname in ("", "Fish Creek", "Flat Creek") or not feat.get("geometry"):
            continue
        key = (gname, gnid)
        is_per = fcode in (46006, 55800)
        is_conn = fcode in connector_fcodes.get(key, set())
        if not (is_per or is_conn):
            continue
        gu = _proj_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
        lns = _extract_lines(gu)
        if not lns:
            continue
        if is_per:
            trib_per.setdefault(key, []).extend(lns)
        else:
            trib_int.setdefault(key, []).extend(lns)

    all_trib_keys = sorted(
        set(trib_per) | set(trib_int),
        key=lambda kv: (0 if kv == ("Spring Creek", "01603266") else (1 if kv == ("Nowlin Creek", "01601878") else 2), kv[0], kv[1]),
    )
    for key in all_trib_keys:
        per_lns = trib_per.get(key, [])
        int_lns = trib_int.get(key, [])
        all_lns = per_lns + int_lns
        if not all_lns:
            continue
        perm_mask = rasterize_lines(per_lns) & act_2d if per_lns else np.zeros((NY, NX), dtype=bool)

        def _trib_gid(r: int, c: int, _k=key, _pm=perm_mask):
            if _k == ("Spring Creek", "01603266") or (_k == ("Nowlin Creek", "01601878") and float(lon_2d[r, c]) < -110.700):
                return (8, 5.5, 0.70)
            if bool(_pm[r, c]):
                return (9, 4.5, 0.55)
            return (9, 2.0, 0.45)

        add_single_thread_river(
            all_lns,
            _trib_gid,
            lambda rc: float(top_25[rc[0], rc[1]]),
        )

    riv_cells = np.asarray(rows_out, dtype=np.float64)
    # Verify uniqueness
    rc_pairs = [(int(row[0]), int(row[1])) for row in riv_cells]
    assert len(rc_pairs) == len(set(rc_pairs)), "Duplicate (r, c) in 25 m riv_cells"

    counts = Counter(int(row[2]) for row in riv_cells)
    meta = {
        "total_riv_cells_25m": len(riv_cells),
        "snake_braid_cells_l6_or_l7": int(m_snk.sum()),
        "snake_l7_poly_cells": int(m_snk_l7.sum()),
        "counts_by_gid": {RIV_GROUPS[g]["name"]: int(counts[g]) for g in sorted(counts)},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[25m RIV] Built {len(riv_cells):,} unique 25 m RIV cells in {meta['elapsed_s']:.2f}s: {meta['counts_by_gid']}")
    return riv_cells, snake_cx_row, snake_west_edge_row, {**meta, "snake_rbot_row": snake_rbot_row}


def build_nested_grid_25m() -> dict[str, Any]:
    """Build complete 25 m x 10-layer nested grid, parameters, PRISM SWB, EVT, DRN, and M8a perimeter BCs."""
    t0 = time.perf_counter()
    print("=== Building 25 m x 10-Layer Nested Grid (10 x 800 x 480 = 3,840,000 cells) ===")

    grid_100 = np.load(GRID_100_NPZ)
    flow_233 = np.load(FLOW_233_NPZ)
    forcing = json.loads(FORCING_JSON.read_text(encoding="utf-8"))
    base_params = json.loads(BEST_PARAMS_JSON.read_text(encoding="utf-8"))["params"]

    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    from_utm = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    xc_25 = X_MIN + (np.arange(NX, dtype=np.float64) + 0.5) * DELR
    yc_25 = Y_MAX - (np.arange(NY, dtype=np.float64) + 0.5) * DELC
    x_2d, y_2d = np.meshgrid(xc_25, yc_25)
    lon_2d, lat_2d = from_utm.transform(x_2d, y_2d)

    # Continuous & nearest-neighbor coordinates in 100 m M8a grid
    xc_100 = grid_100["xc"].astype(np.float64)
    yc_100 = grid_100["yc"].astype(np.float64)
    dx_100 = float(xc_100[1] - xc_100[0])
    dy_100 = float(yc_100[0] - yc_100[1])
    cf_100 = (x_2d - xc_100[0]) / dx_100
    rf_100 = (yc_100[0] - y_2d) / dy_100
    c_nn = np.clip(np.round(cf_100).astype(np.int64), 0, len(xc_100) - 1)
    r_nn = np.clip(np.round(rf_100).astype(np.int64), 0, len(yc_100) - 1)

    # 1. Sample 10 m 3DEP DEM onto 25 m top_25 (2x2 sub-cell average for clean 25 m elevation)
    with rasterio.open(DEM_PATH) as src:
        dem_arr = src.read(1).astype(np.float64)
        dem_inv = ~src.transform
        nodata = src.nodata
        if nodata is not None:
            bad = ~np.isfinite(dem_arr) | (dem_arr == nodata) | (dem_arr < 1000.0)
            if bad.any():
                _, idx_b = distance_transform_edt(bad, return_indices=True)
                dem_arr[bad] = dem_arr[idx_b[0][bad], idx_b[1][bad]]

    sub_q = np.array([-6.25, 6.25], dtype=np.float64)
    top_25 = np.zeros((NY, NX), dtype=np.float64)
    for dx_s in sub_q:
        for dy_s in sub_q:
            slon, slat = from_utm.transform((x_2d + dx_s).ravel(), (y_2d + dy_s).ravel())
            cf_d, rf_d = dem_inv @ (slon, slat)
            top_25 += map_coordinates(dem_arr, [rf_d - 0.5, cf_d - 0.5], order=1, mode="nearest").reshape(NY, NX)
    top_25 *= 0.25

    # 2. Active domain & categorical masks from M8a 100 m grid (exact 4x4 alignment)
    act_100_2d = (grid_100["idomain"][0] == 1)
    act_2d = act_100_2d[r_nn, c_nn]
    idomain_25 = np.broadcast_to(act_2d[None, :, :].astype(np.int32), (NLAY, NY, NX)).copy()
    butte_25 = grid_100["butte_mask"][r_nn, c_nn].astype(bool)
    irrig_25 = grid_100["irrig_mask"][r_nn, c_nn].astype(bool)
    z_riv_floor_25 = interp_active_bilinear(grid_100["z_riv_floor"], act_100_2d, rf_100, cf_100)

    # 3. Rasterize 25 m braided channels & 10 m DEM thalweg
    riv_cells, snake_cx_row, snake_west_edge_row, riv_meta = build_riv_cells_25m(
        act_2d, top_25, dem_arr, dem_inv, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm, grid_100, base_params
    )
    snake_rbot_row = riv_meta.pop("snake_rbot_row")

    # Ensure RIV cells have top_25 >= rbot + 0.5 and close to thalweg so rbot sits cleanly inside L0 (2.5 m)
    riv_r_i = riv_cells[:, 0].astype(np.int64)
    riv_c_i = riv_cells[:, 1].astype(np.int64)
    riv_tw = riv_cells[:, 3]
    riv_rbot = riv_cells[:, 4]
    # Keep top_25 on RIV cells anchored near channel thalweg (within +0.4 m) so L0=2.5 m cleanly contains rbot
    top_25[riv_r_i, riv_c_i] = np.minimum(top_25[riv_r_i, riv_c_i], riv_tw + 0.35)
    top_25[riv_r_i, riv_c_i] = np.maximum(top_25[riv_r_i, riv_c_i], riv_rbot + 0.50)

    # 4. Build 10 Vertical Layers from top_25 and interpolated M8a stratigraphic horizons (botm_m[0..5])
    botm_100_interp = np.empty((6, NY, NX), dtype=np.float64)
    for k6 in range(6):
        botm_100_interp[k6] = interp_active_bilinear(grid_100["botm_m"][k6], act_100_2d, rf_100, cf_100)

    # Guarantee M8a L1 thickness preserves M8a stratigraphy cleanly even on steep cliffs
    top_100_interp = interp_active_bilinear(grid_100["top_m"], act_100_2d, rf_100, cf_100)
    th0_m8a = np.clip(top_100_interp - botm_100_interp[0], 16.0, 45.0)
    b0_m8a = top_25 - th0_m8a
    # Also ensure M8a L2..L6 thicknesses strictly >= 2 m
    b1_m8a = b0_m8a - np.maximum(botm_100_interp[0] - botm_100_interp[1], 15.0)
    b2_m8a = b1_m8a - np.maximum(botm_100_interp[1] - botm_100_interp[2], 20.0)
    b3_m8a = b2_m8a - np.maximum(botm_100_interp[2] - botm_100_interp[3], 35.0)
    b5_m8a = b3_m8a - np.maximum(botm_100_interp[3] - botm_100_interp[5], 80.0)

    # Exact 10-layer split:
    #   L0: 2.5 m, L1: 3.0 m, L2: 4.0 m, L3: 5.5 m, L4: remainder to b0_m8a (>= 1.0 m)
    #   L5: 7.5 m, L6: 7.5 m (to b1_m8a)
    #   L7: 20.0 m (to b2_m8a)
    #   L8: 35.0 m (to b3_m8a)
    #   L9: remainder down to b5_m8a (L5+L6 combined basement)
    botm_25 = np.empty((NLAY, NY, NX), dtype=np.float64)
    botm_25[0] = top_25 - 2.5
    # On RIV cells ensure botm_25[0] <= riv_rbot - 0.25 so rbot is strictly inside L0!
    botm_25[0, riv_r_i, riv_c_i] = np.minimum(botm_25[0, riv_r_i, riv_c_i], riv_rbot - 0.25)
    botm_25[1] = botm_25[0] - 3.0
    botm_25[2] = botm_25[1] - 4.0
    botm_25[3] = botm_25[2] - 5.5
    botm_25[4] = np.minimum(b0_m8a, botm_25[3] - 1.0)
    botm_25[5] = botm_25[4] - 7.5
    botm_25[6] = np.minimum(b1_m8a, botm_25[5] - 7.5)
    botm_25[7] = np.minimum(b2_m8a, botm_25[6] - 1.0)
    botm_25[8] = np.minimum(b3_m8a, botm_25[7] - 1.0)
    botm_25[9] = np.minimum(b5_m8a, botm_25[8] - 5.0)

    upper_25 = np.empty_like(botm_25)
    upper_25[0] = top_25
    upper_25[1:] = botm_25[:-1]
    thick_25 = upper_25 - botm_25
    assert float(thick_25.min()) >= 0.999, f"Layer thickness < 1.0 m detected: {thick_25.min()}"

    print("  10-layer thicknesses (active median / min / max m):")
    for k in range(NLAY):
        tk = thick_25[k, act_2d]
        print(f"    L{k}: med={np.median(tk):6.2f} m | min={tk.min():5.2f} m | max={tk.max():6.2f} m")

    # 5. Map zone_id and calibrated M8a Kh (with delta_log_k already baked in!) from 6 -> 10 layers
    # Layer mapping: 0..4 -> k6=0, 5..6 -> k6=1, 7 -> k6=2, 8 -> k6=3, 9 -> thickness-weighted k6=4,5
    k10_to_k6 = [0, 0, 0, 0, 0, 1, 1, 2, 3, 4]
    zone_100 = grid_100["zone_id"]
    kh_100 = flow_233["kh"].astype(np.float64)
    botm_100 = grid_100["botm_m"].astype(np.float64)

    # Interpolate log(Kh) smoothly across active cells so hydraulic conductivity stays strictly positive & smooth
    log_kh_100_interp = np.empty((6, NY, NX), dtype=np.float64)
    for k6 in range(6):
        log_kh_100_interp[k6] = interp_active_bilinear(
            np.log(np.maximum(kh_100[k6], 1e-5)), act_100_2d, rf_100, cf_100
        )
    kh_6_25 = np.exp(log_kh_100_interp)

    zone_25 = np.empty((NLAY, NY, NX), dtype=np.int16)
    kh_25 = np.empty((NLAY, NY, NX), dtype=np.float64)
    for k10 in range(9):
        k6 = k10_to_k6[k10]
        zone_25[k10] = zone_100[k6, r_nn, c_nn]
        kh_25[k10] = kh_6_25[k6]
    # L9 combines M8a L4 & L5 (transmissivity-weighted Kh)
    dz4_25 = np.maximum(botm_100_interp[3] - botm_100_interp[4], 1.0)
    dz5_25 = np.maximum(botm_100_interp[4] - botm_100_interp[5], 1.0)
    kh_25[9] = (kh_6_25[4] * dz4_25 + kh_6_25[5] * dz5_25) / (dz4_25 + dz5_25)
    zone_25[9] = zone_100[4, r_nn, c_nn]
    # Preserve strict bedrock/butte cap (zone 9 max Kh = 0.3 m/d)
    kh_25 = np.where(zone_25 == 9, np.minimum(kh_25, 0.30), kh_25)

    # Porosity ne_3d and specific yield sy_3d
    ne_lut = np.array(ZONE_NE, dtype=np.float64)
    sy_lut = np.array(ZONE_SY_TOP, dtype=np.float64)
    ne_25 = ne_lut[np.clip(zone_25, 0, 9)]
    sy_25 = np.empty((NLAY, NY, NX), dtype=np.float64)
    for k10 in range(NLAY):
        if k10 <= 4:
            sy_25[k10] = sy_lut[np.clip(zone_25[k10], 0, 9)]
        elif k10 <= 6:
            sy_25[k10] = np.where((zone_25[k10] == 6) | (zone_25[k10] == 9), 0.03, 0.20)
        elif k10 == 7:
            sy_25[k10] = np.where((zone_25[k10] == 6) | (zone_25[k10] == 9), 0.03, 0.16)
        else:
            sy_25[k10] = np.where((zone_25[k10] == 6) | (zone_25[k10] == 9), 0.03, 0.12)

    # 6. Interpolate M8a 3D steady-state head + 4Q seasonal head anomalies onto 25 m x 10L
    h_ss_100 = flow_233["h_ss"].astype(np.float64)
    h_ss_6_25 = np.empty((6, NY, NX), dtype=np.float64)
    for k6 in range(6):
        h_ss_6_25[k6] = interp_active_bilinear(h_ss_100[k6], act_100_2d, rf_100, cf_100)

    # Compute M8a 6-layer vertical midpoints & 10-layer vertical midpoints -> vertical linear interpolation
    z_mid_6 = np.empty((6, NY, NX), dtype=np.float64)
    z_mid_6[0] = 0.5 * (top_25 + botm_100_interp[0])
    for k6 in range(1, 6):
        z_mid_6[k6] = 0.5 * (botm_100_interp[k6 - 1] + botm_100_interp[k6])
    z_mid_10 = 0.5 * (upper_25 + botm_25)

    h_ss_10_25 = np.empty((NLAY, NY, NX), dtype=np.float64)
    for k10 in range(NLAY):
        # Vectorized piecewise-linear vertical interpolation in z (z_mid_6 decreases with k6)
        z = z_mid_10[k10]
        h_out = np.where(z >= z_mid_6[0], h_ss_6_25[0], h_ss_6_25[5])
        for k6 in range(5):
            mask = (z < z_mid_6[k6]) & (z >= z_mid_6[k6 + 1])
            frac = (z_mid_6[k6] - z) / np.maximum(z_mid_6[k6] - z_mid_6[k6 + 1], 0.1)
            h_interp = (1.0 - frac) * h_ss_6_25[k6] + frac * h_ss_6_25[k6 + 1]
            h_out = np.where(mask, h_interp, h_out)
        h_ss_10_25[k10] = h_out

    # 4Q climatology forcing & seasonal head anomaly from gpu_flow_233sp.npz (historical 1979..2025)
    quarters = forcing["quarters"]
    hist_idx_by_q = {qq: [] for qq in (1, 2, 3, 4)}
    for qi, q in enumerate(quarters):
        if int(q["year"]) <= 2025:
            hist_idx_by_q[int(q["quarter"])].append(qi)

    gage_keys = list(quarters[0]["stage_anom_m"].keys())
    clim_ndays = [90.25, 91.0, 92.0, 92.0]
    clim_4q = []
    dh_4q_25 = np.empty((4, NY, NX), dtype=np.float64)
    h_l1_233 = flow_233["h_l1"]  # (233, 490, 355), SP 1..232 correspond to quarters 0..231
    h_ss_0 = h_ss_100[0]
    for qq in (1, 2, 3, 4):
        q_idxs = hist_idx_by_q[qq]
        sp_idxs = [qi + 1 for qi in q_idxs]
        dh_q_100 = np.nanmean(h_l1_233[sp_idxs].astype(np.float64) - h_ss_0[None, :, :], axis=0)
        dh_q_100 = np.nan_to_num(dh_q_100, nan=0.0)
        dh_4q_25[qq - 1] = interp_active_bilinear(dh_q_100, act_100_2d, rf_100, cf_100)
        sub_q = [quarters[qi] for qi in q_idxs]
        clim_4q.append({
            "quarter": qq,
            "ndays": clim_ndays[qq - 1],
            "stage_anom_m": {gk: float(np.mean([float(q["stage_anom_m"][gk]) for q in sub_q])) for gk in gage_keys},
            "rch_mult": float(np.mean([float(q["rch_mult"]) for q in sub_q])),
            "irrig_mult": float(np.mean([float(q["irrig_mult"]) for q in sub_q])),
        })
    forcing_q_rch_mean = {cq["quarter"]: cq["rch_mult"] for cq in clim_4q}

    # 7. Native 25 m PRISM 800 m SWB Recharge & PET arrays (read-only from cached PRISM NPZ)
    prism_meta = {
        "grid": {
            "nrow": NY, "ncol": NX,
            "x_min": X_MIN, "x_max": X_MAX,
            "y_min": Y_MIN, "y_max": Y_MAX,
            "delr_m": DELR, "delc_m": DELC,
        }
    }
    prism_25 = prism_mod.build_prism_grid_arrays(
        prism_meta, top_m=top_25, zone_l0=zone_25[0], act2d=act_2d
    )

    # 8. Map M8a DRN cells onto 25 m (area-conserving C_25 = C_100 / 16, drn_t3_scale=0.25)
    riv_mask_2d = np.zeros((NY, NX), dtype=bool)
    riv_mask_2d[riv_r_i, riv_c_i] = True
    drn_100 = grid_100["drn_cells"]
    drn_type_map = np.zeros(grid_100["top_m"].shape, dtype=np.int16)
    drn_off_map = np.zeros(grid_100["top_m"].shape, dtype=np.float64)
    drn_cond_map = np.zeros(grid_100["top_m"].shape, dtype=np.float64)
    dr100_r = drn_100[:, 0].astype(np.int64)
    dr100_c = drn_100[:, 1].astype(np.int64)
    drn_type_map[dr100_r, dr100_c] = drn_100[:, 2].astype(np.int16)
    drn_off_map[dr100_r, dr100_c] = grid_100["top_m"][dr100_r, dr100_c] - drn_100[:, 3]
    drn_cond_map[dr100_r, dr100_c] = drn_100[:, 4] / 16.0  # 16 25m cells per 100m cell

    dt25 = drn_type_map[r_nn, c_nn]
    doff25 = drn_off_map[r_nn, c_nn]
    dcond25 = drn_cond_map[r_nn, c_nn]
    # Exclude RIV cells and perimeter wall cells from DRN
    perim_2d = np.zeros((NY, NX), dtype=bool)
    perim_2d[0, :] = True
    perim_2d[-1, :] = True
    perim_2d[:, 0] = True
    perim_2d[:, -1] = True
    drn_keep = (dt25 > 0) & act_2d & (~riv_mask_2d) & (~perim_2d)
    dr_r, dr_c = np.nonzero(drn_keep)
    drn_elev_25 = top_25[dr_r, dr_c] - np.clip(doff25[dr_r, dr_c], 0.0, 2.0)  # keep within L0 (2.5 m)
    drn_cells_25 = np.column_stack([
        dr_r.astype(np.float64),
        dr_c.astype(np.float64),
        dt25[dr_r, dr_c].astype(np.float64),
        drn_elev_25,
        dcond25[dr_r, dr_c],
    ])
    print(f"  Mapped {len(drn_cells_25):,} 25 m DRN cells (drn_t3_scale=0.25 applied in solver)")

    # 9. Build 4-wall Perimeter GHB cells (r=0, r=NY-1, c=0, c=NX-1, all 10 layers, excluding L0 RIV)
    n_ext = np.zeros((NY, NX), dtype=np.int32)
    n_ext[0, :] += 1
    n_ext[-1, :] += 1
    n_ext[:, 0] += 1
    n_ext[:, -1] += 1
    pr_2d, pc_2d = np.nonzero((n_ext > 0) & act_2d)

    ghb_k, ghb_r, ghb_c, ghb_fac, ghb_h_ss, ghb_dh_4q = [], [], [], [], [], []
    for k in range(NLAY):
        for r, c in zip(pr_2d, pc_2d):
            if k == 0 and riv_mask_2d[r, c]:
                continue
            # Half-cell Dirichlet-like conductance: C = n_ext * 2 * Kh * dz (exact A / (0.5 * dx))
            ghb_k.append(k)
            ghb_r.append(int(r))
            ghb_c.append(int(c))
            ghb_fac.append(float(n_ext[r, c]) * 2.0 * max(float(thick_25[k, r, c]), 1.0))
            ghb_h_ss.append(float(h_ss_10_25[k, r, c]))
            ghb_dh_4q.append(dh_4q_25[:, r, c])
    ghb_dh_4q_arr = np.asarray(ghb_dh_4q, dtype=np.float64).T  # (4, N_ghb)
    print(f"  Built {len(ghb_k):,} 4-wall perimeter GHB cells across all 10 layers")

    # 10. Check if any M8a WEL pumping cells lie inside our nested box (e.g., northernmost Elk Refuge wells)
    elk_utm_pts = [
        (504500.0 + (c100 + 0.5) * 100.0, 4837000.0 - (r100 + 0.5) * 100.0)
        for r100, c100 in [(222, 161), (222, 160), (223, 160), (224, 159), (225, 158)]
    ]
    elk_rc_25 = []
    for ux, uy in elk_utm_pts:
        if X_MIN + 50.0 <= ux <= X_MAX - 50.0 and Y_MIN + 50.0 <= uy <= Y_MAX - 50.0:
            r25 = int(np.clip(round((yc_25[0] - uy) / DELC), 1, NY - 2))
            c25 = int(np.clip(round((ux - xc_25[0]) / DELR), 1, NX - 2))
            if act_2d[r25, c25]:
                elk_rc_25.append((r25, c25))
    print(f"  Interior municipal pumping wells included: {len(elk_rc_25)} (Elk Refuge northern cells)")

    print(f"=== Nested 25 m x 10L grid built in {time.perf_counter() - t0:.2f}s ===")
    return {
        "nlay": NLAY, "nrow": NY, "ncol": NX,
        "delr_m": DELR, "delc_m": DELC,
        "xc": xc_25, "yc": yc_25,
        "x_2d": x_2d, "y_2d": y_2d, "lon_2d": lon_2d, "lat_2d": lat_2d,
        "top": top_25, "upper": upper_25, "botm": botm_25, "thick": thick_25,
        "idomain": idomain_25, "act2d": act_2d,
        "zone": zone_25, "butte": butte_25, "irrig": irrig_25,
        "kh_base": kh_25, "ne_3d": ne_25, "sy_3d": sy_25,
        "h_ss_m8a": h_ss_10_25, "dh_4q_m8a": dh_4q_25,
        "riv_cells": riv_cells, "riv_meta": riv_meta,
        "snake_cx_row": snake_cx_row,
        "snake_west_edge_row": snake_west_edge_row,
        "snake_rbot_row": snake_rbot_row,
        "drn_cells": drn_cells_25,
        "ghb_k": np.asarray(ghb_k, dtype=np.int64),
        "ghb_r": np.asarray(ghb_r, dtype=np.int64),
        "ghb_c": np.asarray(ghb_c, dtype=np.int64),
        "ghb_fac": np.asarray(ghb_fac, dtype=np.float64),
        "ghb_h_ss": np.asarray(ghb_h_ss, dtype=np.float64),
        "ghb_dh_4q": ghb_dh_4q_arr,
        "elk_rc_25": elk_rc_25,
        "prism": prism_25,
        "base_params": base_params,
        "forcing": forcing,
        "clim_4q": clim_4q,
        "forcing_q_rch_mean": forcing_q_rch_mean,
        "to_utm": to_utm,
        "from_utm": from_utm,
    }


# -----------------------------------------------------------------------------
# 10-Layer GPU Finite-Volume Flow Solver (exact M8a physics + 7-level Line-GMG)
# -----------------------------------------------------------------------------
class NestedFlowModel10L:
    """10-layer 25 m 3D FV Groundwater Flow Model on CUDA with Semi-Coarsened Line-GMG."""

    def __init__(self, ctx: dict[str, Any], device: torch.device) -> None:
        self.ctx = ctx
        self.device = device
        self.nlay, self.nrow, self.ncol = ctx["nlay"], ctx["nrow"], ctx["ncol"]
        self.n_conv = self.nlay - 1  # 9 convertible layers (L0..L8), L9 confined
        self.cell_size = float(ctx["delr_m"])
        self.cell_area = self.cell_size * self.cell_size
        self.drn_t3_scale = 0.25
        self.evt_alpha = 0.85
        self.evt_dext_scale = 1.0

        self.top_t = torch.tensor(ctx["top"] - H_REF, dtype=torch.float64, device=device)
        self.botm_t = torch.tensor(ctx["botm"] - H_REF, dtype=torch.float64, device=device)
        self.dz = torch.tensor(ctx["thick"], dtype=torch.float64, device=device)
        self.act = torch.tensor(ctx["idomain"] == 1, dtype=torch.bool, device=device)
        self.act_f = self.act.to(torch.float64)
        self.act_x = self.act[:, :, :-1] & self.act[:, :, 1:]
        self.act_y = self.act[:, :-1, :] & self.act[:, 1:, :]
        self.act_z = self.act[:-1, :, :] & self.act[1:, :, :]
        self.sy_3d = torch.tensor(ctx["sy_3d"], dtype=torch.float64, device=device)
        self.ss_3d = torch.full((self.nlay, self.nrow, self.ncol), 1e-5, dtype=torch.float64, device=device)

        self.h_warm_t = torch.tensor(ctx["h_ss_m8a"] - H_REF, dtype=torch.float64, device=device) * self.act_f

        # RIV static geometry on Layer 0 (Sub-L1a)
        riv = ctx["riv_cells"]
        self.n_riv = len(riv)
        self.riv_r = torch.tensor(riv[:, 0].astype(np.int64), dtype=torch.long, device=device)
        self.riv_c = torch.tensor(riv[:, 1].astype(np.int64), dtype=torch.long, device=device)
        self.riv_gid = torch.tensor(riv[:, 2].astype(np.int64), dtype=torch.long, device=device)
        self.riv_flat_l0 = self.riv_r * self.ncol + self.riv_c

        # DRN static geometry on Layer 0 (with M8a drn_t3_scale=0.25)
        drn = ctx["drn_cells"]
        self.n_drn = len(drn)
        self.drn_r = torch.tensor(drn[:, 0].astype(np.int64), dtype=torch.long, device=device)
        self.drn_c = torch.tensor(drn[:, 1].astype(np.int64), dtype=torch.long, device=device)
        self.drn_elev_t = torch.tensor(drn[:, 3] - H_REF, dtype=torch.float64, device=device)
        dcond = drn[:, 4].copy()
        dcond[drn[:, 2].astype(np.int64) == 3] *= self.drn_t3_scale
        self.drn_cond = torch.tensor(dcond, dtype=torch.float64, device=device)
        self.drn_flat_l0 = self.drn_r * self.ncol + self.drn_c

        # 4-wall Perimeter GHB
        self.ghb_k = torch.tensor(ctx["ghb_k"], dtype=torch.long, device=device)
        self.ghb_r = torch.tensor(ctx["ghb_r"], dtype=torch.long, device=device)
        self.ghb_c = torch.tensor(ctx["ghb_c"], dtype=torch.long, device=device)
        self.ghb_flat = self.ghb_k * (self.nrow * self.ncol) + self.ghb_r * self.ncol + self.ghb_c
        self.ghb_fac = torch.tensor(ctx["ghb_fac"], dtype=torch.float64, device=device)
        self.ghb_h_ss_t = torch.tensor(ctx["ghb_h_ss"] - H_REF, dtype=torch.float64, device=device)
        self.ghb_dh_4q = torch.tensor(ctx["ghb_dh_4q"], dtype=torch.float64, device=device)

        # Interior WEL cells (if any, mapped to L7 & L8 corresponding to M8a L3 & L4)
        wel_k, wel_r, wel_c = [], [], []
        for r, c in ctx["elk_rc_25"]:
            for k in (7, 8):
                wel_k.append(k)
                wel_r.append(r)
                wel_c.append(c)
        self.n_wel = len(wel_k)
        self.wel_k = torch.tensor(wel_k, dtype=torch.long, device=device)
        self.wel_r = torch.tensor(wel_r, dtype=torch.long, device=device)
        self.wel_c = torch.tensor(wel_c, dtype=torch.long, device=device)
        self.wel_flat = self.wel_k * (self.nrow * self.ncol) + self.wel_r * self.ncol + self.wel_c
        self.wel_conv = self.wel_k < self.n_conv

        # Differentiable EVT static masks (exact M8a formulation on Layer 0)
        z0 = ctx["zone"][0]
        w_rip = np.full((self.nrow, self.ncol), 0.50, dtype=np.float64)
        w_rip = np.where(np.isin(z0, [1, 2, 8]), 1.00, w_rip)
        w_rip = np.where(np.isin(z0, [3, 7]), 0.70, w_rip)
        w_rip = np.where(np.isin(z0, [4, 5]), 0.50, w_rip)
        w_rip = np.where(np.isin(z0, [6, 9]), 0.25, w_rip)
        riv_2d = np.zeros((self.nrow, self.ncol), dtype=bool)
        riv_2d[riv[:, 0].astype(int), riv[:, 1].astype(int)] = True
        w_rip = np.where(ctx["act2d"] & (~riv_2d), w_rip, 0.0)
        d_ext = np.where(np.isin(z0, [1, 2, 8]), 2.5, 1.2) * self.evt_dext_scale
        self.evt_w_rip_t = torch.tensor(w_rip, dtype=torch.float64, device=device)
        self.evt_dext_t = torch.tensor(d_ext, dtype=torch.float64, device=device)
        self.evt_pet0_annual = torch.tensor(ctx["prism"]["pet0_annual_mm_d"] * 1e-3, dtype=torch.float64, device=device)
        self.evt_pet0_q = torch.tensor(ctx["prism"]["pet0_q_m_d"] * 1e-3, dtype=torch.float64, device=device)

        # 7-level Semi-Coarsened Line-GMG: (800,480)->(400,240)->(200,120)->(100,60)->(50,30)->(25,15)->(13,8) = 1,040 LU
        self.gmg = gpu_mod.SemiCoarsenedLineGMG(n_levels=7, pre_sweeps=2, post_sweeps=2)

    def make_period_bc(
        self,
        snake_spring_cond_mult: float,
        stage_anom: dict[str, float] | None,
        quarter: int | None,
        rch_mult: float,
        irrig_mult: float,
        dt_days: float | None = None,
        h_old_t: torch.Tensor | None = None,
        s_old: torch.Tensor | None = None,
    ) -> gpu_mod.PeriodBC:
        p = self.ctx["base_params"]
        c_map = {
            1: p["c_snake_upper"] * snake_spring_cond_mult,
            2: p["c_snake_lower"] * snake_spring_cond_mult,
            3: p["c_gros_ventre"],
            4: p["c_fish_creek"],
            5: p.get("c_flat_creek_upper", 1.45 * p["c_flat_creek"]),
            6: p["c_flat_creek"],
            7: p["c_hoback"],
            8: p.get("c_spring_creek", 0.85) * snake_spring_cond_mult,
            9: p.get("c_mountain_tribs", 1.80),
        }
        depth0_map = {
            1: p["depth0_su"],
            2: 0.0,
            3: 0.25,
            4: -0.10,
            5: 0.25,
            6: p["depth0_fl"],
            7: -0.25,
            8: -0.35,
            9: 0.25,
        }
        if stage_anom is None:
            a_moose = a_flat_snk = a_gv = a_fish = a_flat = a_hob = 0.0
        else:
            a_moose = float(stage_anom["13013650"])
            a_flat_snk = float(stage_anom["13018750"])
            a_gv = float(stage_anom["13015000"])
            a_fish = float(stage_anom["13016450"])
            a_flat = float(stage_anom["13018350"])
            a_hob = float(stage_anom["13019500"])

        riv = self.ctx["riv_cells"]
        lat_2d = self.ctx["lat_2d"]
        n_riv = len(riv)
        riv_stg = np.empty(n_riv, dtype=np.float64)
        riv_cond = np.empty(n_riv, dtype=np.float64)
        riv_rbot = riv[:, 4].astype(np.float64)
        for i in range(n_riv):
            r = int(riv[i, 0])
            c = int(riv[i, 1])
            gid = int(riv[i, 2])
            thal = float(riv[i, 3])
            rbot = float(riv[i, 4])
            ch = float(riv[i, 5])
            clen = float(riv[i, 6])
            wid = float(riv[i, 7])
            if gid == 1:
                w = max(0.0, min(1.0, (ch - SNAKE_MOOSE_CH) / (SNAKE_FLAT_CH - SNAKE_MOOSE_CH)))
                anom = (1.0 - w) * a_moose + w * a_flat_snk
            elif gid == 2:
                anom = a_flat_snk
            elif gid == 3:
                anom = a_gv
            elif gid == 4:
                anom = a_fish
            elif gid in (5, 6):
                anom = a_flat
            elif gid == 7:
                anom = a_hob
            elif gid == 8:
                anom = 0.65 * a_fish
            else:
                anom = 0.55 * a_gv
            d0 = depth0_map[gid]
            if gid == 4 and float(lat_2d[r, c]) < 43.540:
                d0 = -0.45
            riv_stg[i] = max(thal + d0 + anom, rbot + 0.08)
            cond = c_map[gid] * wid * clen
            if gid == 3 and ch > 0.48:
                cond *= 0.08
            riv_cond[i] = cond

        # Perimeter GHB head
        if quarter is None:
            ghb_h_t = self.ghb_h_ss_t.clone()
        else:
            ghb_h_t = self.ghb_h_ss_t + self.ghb_dh_4q[int(quarter) - 1]

        # PRISM 800 m SWB Recharge on 25 m grid
        pr = self.ctx["prism"]
        act2d = self.ctx["act2d"]
        if quarter is None:
            rch_2d = np.where(act2d, pr["swb_rch_annual_m_d"] * rch_mult, 0.0)
        else:
            q_mean = float(self.ctx["forcing_q_rch_mean"].get(int(quarter), 1.0))
            anom_r = float(np.clip(rch_mult / max(q_mean, 0.05), 0.35, 2.25))
            rch_2d = np.where(act2d, pr["swb_rch_q_m_d"][int(quarter) - 1] * anom_r, 0.0)
        if irrig_mult > 0.0:
            rch_2d = np.where(act2d & self.ctx["irrig"], rch_2d + p["irrig_rate"] * irrig_mult, rch_2d)
        rch_q = torch.tensor(rch_2d * self.cell_area, dtype=torch.float64, device=self.device)

        # Interior WEL pumping (if any)
        elk_mgd_by_q = {None: 3.375, 1: 2.5, 2: 3.5, 3: 4.5, 4: 3.0}
        mgd_to_m3d = 3785.411784
        q_each = -elk_mgd_by_q[quarter] * mgd_to_m3d / 5.0  # 5 total Elk Refuge wells
        wel_q = torch.full((self.n_wel,), 0.5 * q_each, dtype=torch.float64, device=self.device)

        # Differentiable EVT
        pet_m_d = self.evt_pet0_annual if quarter is None else self.evt_pet0_q[int(quarter) - 1]
        evt_emax = self.evt_alpha * pet_m_d * self.evt_w_rip_t * self.cell_area
        evt_dext = self.evt_dext_t

        return gpu_mod.PeriodBC(
            riv_stg_t=torch.tensor(riv_stg - H_REF, dtype=torch.float64, device=self.device),
            riv_cond=torch.tensor(riv_cond, dtype=torch.float64, device=self.device),
            riv_rbot_t=torch.tensor(riv_rbot - H_REF, dtype=torch.float64, device=self.device),
            ghb_h_t=ghb_h_t,
            rch_q_in=rch_q,
            wel_q_in=wel_q,
            dt_days=dt_days,
            h_old_t=h_old_t,
            s_old=s_old,
            evt_emax=evt_emax,
            evt_dext=evt_dext,
        )

    def _compute_fluxes_and_residual(
        self,
        h_t: torch.Tensor,
        kh: torch.Tensor,
        kv: torch.Tensor,
        bc: gpu_mod.PeriodBC,
        smooth_dh: float | None = None,
        s_min: float = 1e-4,
        build_jacobian: bool = False,
    ) -> tuple[torch.Tensor, gpu_mod.Stencil7 | None, dict[str, torch.Tensor]]:
        s, ds = gpu_mod.smooth_saturation(h_t, self.botm_t, self.dz, s_min=s_min, fillet_w=1e-3, n_conv=self.n_conv)

        T_sat = kh * self.dz
        Tx_l, Tx_r = T_sat[:, :, :-1], T_sat[:, :, 1:]
        C0_x = torch.where(self.act_x, (2.0 * Tx_l * Tx_r) / (Tx_l + Tx_r + 1e-30), torch.zeros_like(Tx_l))

        Ty_n, Ty_s = T_sat[:, :-1, :], T_sat[:, 1:, :]
        C0_y = torch.where(self.act_y, (2.0 * Ty_n * Ty_s) / (Ty_n + Ty_s + 1e-30), torch.zeros_like(Ty_n))

        C_v = torch.where(
            self.act_z,
            (2.0 * self.cell_area) / (self.dz[:-1] / (kv[:-1] + 1e-30) + self.dz[1:] / (kv[1:] + 1e-30)),
            torch.zeros_like(self.dz[:-1]),
        )

        dh_x = h_t[:, :, :-1] - h_t[:, :, 1:]
        if smooth_dh is None:
            wx = (dh_x >= 0.0).to(h_t.dtype)
            dwx = torch.zeros_like(wx)
        else:
            wx = torch.sigmoid(dh_x / smooth_dh)
            dwx = wx * (1.0 - wx) / smooth_dh
        s_up_x = wx * s[:, :, :-1] + (1.0 - wx) * s[:, :, 1:]
        Q_x = C0_x * s_up_x * dh_x

        dh_y = h_t[:, :-1, :] - h_t[:, 1:, :]
        if smooth_dh is None:
            wy = (dh_y >= 0.0).to(h_t.dtype)
            dwy = torch.zeros_like(wy)
        else:
            wy = torch.sigmoid(dh_y / smooth_dh)
            dwy = wy * (1.0 - wy) / smooth_dh
        s_up_y = wy * s[:, :-1, :] + (1.0 - wy) * s[:, 1:, :]
        Q_y = C0_y * s_up_y * dh_y

        dh_z = h_t[:-1, :, :] - h_t[1:, :, :]
        Q_z = C_v * dh_z

        F_res = torch.zeros_like(h_t)
        F_res = F_res + F.pad(Q_x, (0, 1)) - F.pad(Q_x, (1, 0))
        F_res = F_res + F.pad(Q_y, (0, 0, 0, 1)) - F.pad(Q_y, (0, 0, 1, 0))
        F_res = F_res + F.pad(Q_z, (0, 0, 0, 0, 0, 1)) - F.pad(Q_z, (0, 0, 0, 0, 1, 0))

        # RCH (L0)
        F_res = F_res - F.pad(bc.rch_q_in.unsqueeze(0), (0, 0, 0, 0, 0, self.nlay - 1))

        # RIV (L0)
        h_riv = h_t[0, self.riv_r, self.riv_c]
        h_eff_riv, dh_eff_riv = gpu_mod.smooth_max_rbot(h_riv, bc.riv_rbot_t, delta=smooth_dh)
        q_riv_in = bc.riv_cond * (bc.riv_stg_t - h_eff_riv)
        F_riv_flat = torch.zeros(self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
        F_riv_flat = F_riv_flat.scatter_add(0, self.riv_flat_l0, -q_riv_in)
        F_res = F_res + F.pad(F_riv_flat.view(1, self.nrow, self.ncol), (0, 0, 0, 0, 0, self.nlay - 1))

        # DRN (L0)
        h_drn = h_t[0, self.drn_r, self.drn_c]
        h_eff_drn, dh_eff_drn = gpu_mod.smooth_max_rbot(h_drn, self.drn_elev_t, delta=smooth_dh)
        q_drn_in = -self.drn_cond * (h_eff_drn - self.drn_elev_t)
        F_drn_flat = torch.zeros(self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
        F_drn_flat = F_drn_flat.scatter_add(0, self.drn_flat_l0, -q_drn_in)
        F_res = F_res + F.pad(F_drn_flat.view(1, self.nrow, self.ncol), (0, 0, 0, 0, 0, self.nlay - 1))

        # 4-wall Perimeter GHB
        ghb_cond = torch.clamp(kh[self.ghb_k, self.ghb_r, self.ghb_c] * self.ghb_fac, min=1e-2)
        h_ghb = h_t[self.ghb_k, self.ghb_r, self.ghb_c]
        q_ghb_in = ghb_cond * (bc.ghb_h_t - h_ghb)
        F_ghb_flat = torch.zeros(self.nlay * self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
        F_ghb_flat = F_ghb_flat.scatter_add(0, self.ghb_flat, -q_ghb_in)
        F_res = F_res + F_ghb_flat.view_as(h_t)

        # Interior WEL (if any)
        if self.n_wel > 0:
            h_wel = h_t[self.wel_k, self.wel_r, self.wel_c]
            b_wel = self.botm_t[self.wel_k, self.wel_r, self.wel_c]
            dz_wel = self.dz[self.wel_k, self.wel_r, self.wel_c]
            is_pc = (bc.wel_q_in < 0.0) & self.wel_conv
            rz = 0.1 * dz_wel
            fr = (h_wel - b_wel) / rz
            rf = torch.where(is_pc, torch.clamp(fr, 0.0, 1.0), torch.ones_like(h_wel))
            drf = torch.where(is_pc & (fr > 0.0) & (fr < 1.0), 1.0 / rz, torch.zeros_like(h_wel))
            q_wel_eff = bc.wel_q_in * rf
            F_wel_flat = torch.zeros(self.nlay * self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
            F_wel_flat = F_wel_flat.scatter_add(0, self.wel_flat, -q_wel_eff)
            F_res = F_res + F_wel_flat.view_as(h_t)
        else:
            q_wel_eff = torch.zeros(0, dtype=h_t.dtype, device=self.device)
            drf = torch.zeros(0, dtype=h_t.dtype, device=self.device)

        # Differentiable EVT (L0)
        dF_evt_dh = None
        if bc.evt_emax is not None and bc.evt_dext is not None:
            du_evt = 0.05
            u_evt = 1.0 + (h_t[0] - self.top_t) / bc.evt_dext
            eta_evt = (F.softplus(u_evt / du_evt) - F.softplus((u_evt - 1.0) / du_evt)) * du_evt
            q_evt_out = bc.evt_emax * eta_evt * self.act_f[0]
            q_evt_in = -q_evt_out
            F_res = F_res + F.pad(q_evt_out.unsqueeze(0), (0, 0, 0, 0, 0, self.nlay - 1))
            if build_jacobian:
                deta_du = torch.sigmoid(u_evt / du_evt) - torch.sigmoid((u_evt - 1.0) / du_evt)
                dF_evt_dh = (bc.evt_emax / bc.evt_dext) * deta_du * self.act_f[0]
        else:
            q_evt_in = torch.zeros((self.nrow, self.ncol), dtype=h_t.dtype, device=self.device)

        # STO (transient)
        dF_sto_dh = None
        q_sto_in = None
        if bc.dt_days is not None:
            assert bc.h_old_t is not None and bc.s_old is not None
            inv_dt = self.cell_area / bc.dt_days
            sy_term = torch.zeros_like(h_t)
            sy_term[:self.n_conv] = inv_dt * self.sy_3d[:self.n_conv] * self.dz[:self.n_conv] * (s[:self.n_conv] - bc.s_old[:self.n_conv])
            ss_coef = inv_dt * self.ss_3d * self.dz
            s_avg = 0.5 * (s + bc.s_old)
            ss_term = ss_coef * s_avg * (h_t - bc.h_old_t)
            F_sto = sy_term + ss_term
            F_res = F_res + F_sto
            q_sto_in = -F_sto
            if build_jacobian:
                dF_sto_dh = ss_coef * (s_avg + 0.5 * ds * (h_t - bc.h_old_t))
                dF_sto_dh[:self.n_conv] = dF_sto_dh[:self.n_conv] + inv_dt * self.sy_3d[:self.n_conv] * self.dz[:self.n_conv] * ds[:self.n_conv]

        F_res = F_res * self.act_f

        J = None
        if build_jacobian:
            with torch.no_grad():
                dQx_dl = C0_x * (s_up_x + dh_x * (wx * ds[:, :, :-1] + dwx * (s[:, :, :-1] - s[:, :, 1:])))
                dQx_dr = C0_x * (-s_up_x + dh_x * ((1.0 - wx) * ds[:, :, 1:] - dwx * (s[:, :, :-1] - s[:, :, 1:])))
                dQy_dn = C0_y * (s_up_y + dh_y * (wy * ds[:, :-1, :] + dwy * (s[:, :-1, :] - s[:, 1:, :])))
                dQy_ds = C0_y * (-s_up_y + dh_y * ((1.0 - wy) * ds[:, 1:, :] - dwy * (s[:, :-1, :] - s[:, 1:, :])))

                D = torch.zeros_like(h_t)
                W = torch.zeros_like(h_t)
                E = torch.zeros_like(h_t)
                N = torch.zeros_like(h_t)
                S = torch.zeros_like(h_t)
                T = torch.zeros_like(h_t)
                B = torch.zeros_like(h_t)

                D[:, :, :-1] += dQx_dl
                E[:, :, :-1] = dQx_dr
                D[:, :, 1:] -= dQx_dr
                W[:, :, 1:] = -dQx_dl

                D[:, :-1, :] += dQy_dn
                S[:, :-1, :] = dQy_ds
                D[:, 1:, :] -= dQy_ds
                N[:, 1:, :] = -dQy_dn

                D[:-1, :, :] += C_v
                B[:-1, :, :] = -C_v
                D[1:, :, :] += C_v
                T[1:, :, :] = -C_v

                d_riv_flat = torch.zeros(self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
                d_riv_flat.scatter_add_(0, self.riv_flat_l0, bc.riv_cond * dh_eff_riv)
                D[0] += d_riv_flat.view(self.nrow, self.ncol)

                d_drn_flat = torch.zeros(self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
                d_drn_flat.scatter_add_(0, self.drn_flat_l0, self.drn_cond * dh_eff_drn)
                D[0] += d_drn_flat.view(self.nrow, self.ncol)

                d_ghb_flat = torch.zeros(self.nlay * self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
                d_ghb_flat.scatter_add_(0, self.ghb_flat, ghb_cond)
                D += d_ghb_flat.view_as(h_t)

                if self.n_wel > 0:
                    d_wel_flat = torch.zeros(self.nlay * self.nrow * self.ncol, dtype=h_t.dtype, device=self.device)
                    d_wel_flat.scatter_add_(0, self.wel_flat, -bc.wel_q_in * drf)
                    D += d_wel_flat.view_as(h_t)

                if dF_evt_dh is not None:
                    D[0] += dF_evt_dh
                if dF_sto_dh is not None:
                    D += dF_sto_dh

                D = torch.where(self.act, D, torch.ones_like(D))
                W = W * self.act_f
                E = E * self.act_f
                N = N * self.act_f
                S = S * self.act_f
                T = T * self.act_f
                B = B * self.act_f
                J = gpu_mod.Stencil7(D=D, W=W, E=E, N=N, S=S, T=T, B=B, act=self.act)

        aux = {
            "s": s, "Q_x": Q_x, "Q_y": Q_y, "Q_z": Q_z, "wx": wx, "wy": wy,
            "q_riv_in": q_riv_in, "q_drn_in": q_drn_in, "q_evt_in": q_evt_in,
            "q_ghb_in": q_ghb_in, "q_wel_eff": q_wel_eff,
            "q_sto_in": q_sto_in if q_sto_in is not None else torch.zeros(1, dtype=h_t.dtype, device=self.device),
        }
        return F_res, J, aux

    def compute_mass_balance_pct(self, aux: dict[str, torch.Tensor], bc: gpu_mod.PeriodBC) -> tuple[float, float, float]:
        q_rch = bc.rch_q_in * self.act_f[0]
        q_riv = aux["q_riv_in"]
        q_drn = aux["q_drn_in"]
        q_evt = aux["q_evt_in"]
        q_ghb = aux["q_ghb_in"]
        q_wel = aux["q_wel_eff"]
        tot_in = (
            torch.clamp(q_rch, min=0.0).sum()
            + torch.clamp(q_riv, min=0.0).sum()
            + torch.clamp(q_drn, min=0.0).sum()
            + torch.clamp(q_evt, min=0.0).sum()
            + torch.clamp(q_ghb, min=0.0).sum()
            + torch.clamp(q_wel, min=0.0).sum()
        )
        tot_out = (
            torch.clamp(-q_rch, min=0.0).sum()
            + torch.clamp(-q_riv, min=0.0).sum()
            + torch.clamp(-q_drn, min=0.0).sum()
            + torch.clamp(-q_evt, min=0.0).sum()
            + torch.clamp(-q_ghb, min=0.0).sum()
            + torch.clamp(-q_wel, min=0.0).sum()
        )
        if bc.dt_days is not None:
            q_sto = aux["q_sto_in"] * self.act_f
            tot_in = tot_in + torch.clamp(q_sto, min=0.0).sum()
            tot_out = tot_out + torch.clamp(-q_sto, min=0.0).sum()
        tin = float(tot_in.item())
        tout = float(tot_out.item())
        pct = 100.0 * (tin - tout) / max(0.5 * (tin + tout), 1e-12)
        return pct, tin, tout

    def compute_spdis(self, h_t: torch.Tensor, aux: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 10-layer DATA-SPDIS (qx, qy, qz) in m/d (+E, +N, +Up) and true saturation s_true."""
        Q_x, Q_y, Q_z = aux["Q_x"], aux["Q_y"], aux["Q_z"]
        s, wx, wy = aux["s"], aux["wx"], aux["wy"]
        b_cell = s * self.dz
        b_up_x = torch.clamp(wx * b_cell[:, :, :-1] + (1.0 - wx) * b_cell[:, :, 1:], min=1e-4)
        b_up_y = torch.clamp(wy * b_cell[:, :-1, :] + (1.0 - wy) * b_cell[:, 1:, :], min=1e-4)
        qx_face = Q_x / (self.cell_size * b_up_x)
        qy_face = -Q_y / (self.cell_size * b_up_y)

        s_true = torch.ones_like(h_t)
        s_true[:self.n_conv] = torch.clamp((h_t[:self.n_conv] - self.botm_t[:self.n_conv]) / self.dz[:self.n_conv], 0.0, 1.0)
        wet = (self.act & (s_true > 1e-3)).to(h_t.dtype)

        qx = 0.5 * (F.pad(qx_face, (1, 0)) + F.pad(qx_face, (0, 1))) * wet
        qy = 0.5 * (F.pad(qy_face, (0, 0, 0, 1)) + F.pad(qy_face, (0, 0, 1, 0))) * wet
        qz = -0.5 * (F.pad(Q_z, (0, 0, 0, 0, 0, 1)) + F.pad(Q_z, (0, 0, 0, 0, 1, 0))) * (self.act_f / self.cell_area)
        return qx, qy, qz, s_true

    def compute_water_table(self, h_t: torch.Tensor) -> torch.Tensor:
        """Compute true water table elevation (m NAVD88) across 10 layers (highest wet layer per column)."""
        h_abs = h_t + H_REF
        b_abs = self.botm_t + H_REF
        # Start from deepest convertible layer and overwrite upwards whenever layer k is wet (h > botm + 0.02)
        h_wt = h_abs[self.n_conv].clone()
        for k in range(self.n_conv - 1, -1, -1):
            wet_k = h_abs[k] > (b_abs[k] + 0.02)
            h_wt = torch.where(wet_k, h_abs[k], h_wt)
        return h_wt

    @torch.no_grad()
    def solve_newton(
        self,
        kh: torch.Tensor,
        kv: torch.Tensor,
        bc: gpu_mod.PeriodBC,
        h_init_t: torch.Tensor,
        smooth_dh: float | None = None,
        max_newton: int = 22,
        dh_tol: float = 1e-3,
        mb_tol: float = 0.04,
        lin_rtol: float = 1e-7,
        lin_max_iter: int = 120,
        verbose: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        t0 = time.perf_counter()
        h_t = (h_init_t * self.act_f).clone()
        max_dh = 1e9
        n_big = 999999
        converged = False
        total_lin = 0
        it = 0

        for it in range(1, max_newton + 1):
            F_res, J, aux = self._compute_fluxes_and_residual(
                h_t, kh, kv, bc, smooth_dh=smooth_dh, s_min=1e-4, build_jacobian=True
            )
            assert J is not None
            res_l2 = float(torch.linalg.vector_norm(F_res).item())
            pct_mb, tin, tout = self.compute_mass_balance_pct(aux, bc)
            res_ok_strict = res_l2 < 5e-2 * max(1.0, math.sqrt(tin))
            res_ok_bulk = res_l2 < 0.25 * max(1.0, math.sqrt(tin))
            if it > 1 and abs(pct_mb) < mb_tol and (
                (max_dh < dh_tol and res_ok_strict)
                or (it >= 5 and abs(pct_mb) < 0.015 and n_big <= 80 and res_ok_bulk)
            ):
                converged = True
                break
            if res_l2 < 1e-6:
                converged = True
                break

            self.gmg.setup(J)
            cur_rtol = lin_rtol if res_l2 < 1e3 else (min(1e-5, max(lin_rtol, 1e-5)) if res_l2 < 1e5 else 1e-4)
            dh, lin_it, lin_rel = gpu_mod.solve_bicgstab_gmg(J, -F_res, self.gmg, rtol=cur_rtol, max_iter=lin_max_iter)
            total_lin += lin_it

            # MODFLOW-6 style element-wise Newton under-relaxation cap (prevents isolated dry bedrock overshoot)
            dh = torch.clamp(dh, -15.0, 15.0)
            h_lo_bound = self.botm_t[-1].unsqueeze(0) - 50.0
            h_hi_bound = self.top_t.unsqueeze(0) + 50.0

            raw_max = float(dh.abs().max().item())
            alpha = 1.0
            best_h, best_r = h_t, res_l2
            acc = False
            for _ in range(7):
                h_try = torch.clamp(h_t + alpha * dh, min=h_lo_bound, max=h_hi_bound) * self.act_f
                F_try, _, _ = self._compute_fluxes_and_residual(
                    h_try, kh, kv, bc, smooth_dh=smooth_dh, s_min=1e-4, build_jacobian=False
                )
                r_try = float(torch.linalg.vector_norm(F_try).item())
                if r_try < best_r:
                    best_r, best_h = r_try, h_try
                if r_try <= (1.0 - 1e-4 * alpha) * res_l2 or r_try < 1e-3:
                    h_t = h_try
                    max_dh = alpha * raw_max
                    n_big = int(((alpha * dh).abs() > dh_tol).sum().item())
                    acc = True
                    break
                alpha *= 0.5
            if not acc:
                h_t = best_h if best_r < res_l2 else torch.clamp(h_t + 0.5 * dh, min=h_lo_bound, max=h_hi_bound) * self.act_f
                max_dh = alpha * raw_max
                n_big = int(((alpha * dh).abs() > dh_tol).sum().item())

            if verbose:
                print(
                    f"    [Newton {it:2d}] ||F||_2={res_l2:9.2e} max|dh|={max_dh:7.3e}m "
                    f"MB={pct_mb:+.4f}% lin={lin_it:2d} (rel={lin_rel:.1e}) a={alpha:.2f}"
                )

        F_res, _, aux = self._compute_fluxes_and_residual(
            h_t, kh, kv, bc, smooth_dh=smooth_dh, s_min=1e-4, build_jacobian=False
        )
        pct_mb, tin, tout = self.compute_mass_balance_pct(aux, bc)
        res_l2 = float(torch.linalg.vector_norm(F_res).item())
        return h_t, {
            "converged": converged or (abs(pct_mb) < 0.05),
            "newton_iters": it,
            "total_lin_iters": total_lin,
            "final_res_l2": res_l2,
            "pct_discrepancy": pct_mb,
            "total_in_m3d": tin,
            "total_out_m3d": tout,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "aux": aux,
        }

    def solve_scenario_ss_and_4q(self, scen: dict[str, Any]) -> dict[str, Any]:
        """Solve SS + 4Q seasonal climatology for a Track-1C scenario with strict |MB| < 0.05%."""
        t0 = time.perf_counter()
        kh_kv = float(scen["kh_kv"])
        c_mult = float(scen["snake_spring_cond_mult"])
        print(f"\n>>> Solving Flow (SS + 4Q): {scen['label']} <<<")

        kh = torch.tensor(self.ctx["kh_base"], dtype=torch.float64, device=self.device)
        kv = kh / kh_kv

        # Steady-state solve: brief smooth warm-up (6 steps) -> exact hard polish (smooth_dh=None)
        bc_ss = self.make_period_bc(c_mult, stage_anom=None, quarter=None, rch_mult=1.0, irrig_mult=0.40, dt_days=None)
        h_sm0, _ = self.solve_newton(
            kh, kv, bc_ss, self.h_warm_t, smooth_dh=0.05, max_newton=8, dh_tol=5e-3, mb_tol=0.04, lin_rtol=1e-6, lin_max_iter=70, verbose=True
        )
        h_ss_t, info_ss = self.solve_newton(
            kh, kv, bc_ss, h_sm0, smooth_dh=None, max_newton=16, dh_tol=2e-3, mb_tol=0.03, lin_rtol=1e-7, lin_max_iter=80, verbose=True
        )
        if abs(info_ss["pct_discrepancy"]) >= 0.045:
            print("  [SS] Running extra hard polish...")
            h_ss_t, info_ss = self.solve_newton(kh, kv, bc_ss, h_ss_t, smooth_dh=None, max_newton=12, dh_tol=1e-3, mb_tol=0.02, lin_rtol=1e-8, lin_max_iter=100, verbose=True)

        qx_ss, qy_ss, qz_ss, sat_ss = self.compute_spdis(h_ss_t, info_ss["aux"])
        h_wt_ss = self.compute_water_table(h_ss_t)

        # Steady-state stream flux budget by river group (cfs)
        q_riv_ss_np = info_ss["aux"]["q_riv_in"].detach().cpu().numpy()
        gids_np = self.ctx["riv_cells"][:, 2].astype(np.int64)
        riv_flux_ss_cfs = {}
        for g_id, spec in RIV_GROUPS.items():
            mg = (gids_np == g_id)
            if mg.any():
                riv_flux_ss_cfs[spec["name"]] = round(float(q_riv_ss_np[mg].sum() * M3D_TO_CFS), 2)

        # Head agreement vs M8a interpolated 3D SS heads
        dh_vs_m8a_ft = ((h_ss_t + H_REF) - (self.h_warm_t + H_REF))[self.act].abs().detach().cpu().numpy() * M_TO_FT
        m8a_head_medae_ft = float(np.median(dh_vs_m8a_ft))
        m8a_head_p90_ft = float(np.percentile(dh_vs_m8a_ft, 90))

        # 4Q Seasonal Climatology
        qx_4q = torch.empty((4, self.nlay, self.nrow, self.ncol), dtype=torch.float32, device=self.device)
        qy_4q = torch.empty((4, self.nlay, self.nrow, self.ncol), dtype=torch.float32, device=self.device)
        qz_4q = torch.empty((4, self.nlay, self.nrow, self.ncol), dtype=torch.float32, device=self.device)
        sat_4q = torch.empty((4, self.nlay, self.nrow, self.ncol), dtype=torch.float32, device=self.device)
        h_wt_4q = torch.empty((4, self.nrow, self.ncol), dtype=torch.float32, device=self.device)
        q_riv_4q = torch.empty((4, self.n_riv), dtype=torch.float32, device=self.device)

        h_prev = h_ss_t.clone()
        s_prev = info_ss["aux"]["s"].clone()
        q_mb_pct = []
        for qi, cq in enumerate(self.ctx["clim_4q"]):
            bc_q = self.make_period_bc(
                c_mult,
                stage_anom=cq["stage_anom_m"],
                quarter=int(cq["quarter"]),
                rch_mult=float(cq["rch_mult"]),
                irrig_mult=float(cq["irrig_mult"]),
                dt_days=float(cq["ndays"]),
                h_old_t=h_prev,
                s_old=s_prev,
            )
            h_q, info_q = self.solve_newton(
                kh, kv, bc_q, h_prev, smooth_dh=None, max_newton=12, dh_tol=2e-3, mb_tol=0.035, lin_rtol=1e-7, lin_max_iter=75, verbose=False
            )
            if abs(info_q["pct_discrepancy"]) >= 0.045:
                print(f"    Q{cq['quarter']} MB={info_q['pct_discrepancy']:+.4f}% >= 0.045%, running 2-substep continuation...")
                hp, sp = h_prev.clone(), s_prev.clone()
                for _sub in range(2):
                    bc_s = self.make_period_bc(
                        c_mult, stage_anom=cq["stage_anom_m"], quarter=int(cq["quarter"]),
                        rch_mult=float(cq["rch_mult"]), irrig_mult=float(cq["irrig_mult"]),
                        dt_days=float(cq["ndays"]) / 2.0, h_old_t=hp, s_old=sp,
                    )
                    h_smq, _ = self.solve_newton(kh, kv, bc_s, hp, smooth_dh=0.03, max_newton=8, dh_tol=4e-3, mb_tol=0.03, lin_rtol=1e-6, lin_max_iter=85, verbose=False)
                    hp, info_q = self.solve_newton(kh, kv, bc_s, h_smq, smooth_dh=None, max_newton=18, dh_tol=1e-3, mb_tol=0.025, lin_rtol=1e-8, lin_max_iter=110, verbose=False)
                    sp = info_q["aux"]["s"]
                h_q = hp
            qx_q, qy_q, qz_q, sat_q = self.compute_spdis(h_q, info_q["aux"])
            qx_4q[qi] = qx_q.to(torch.float32)
            qy_4q[qi] = qy_q.to(torch.float32)
            qz_4q[qi] = qz_q.to(torch.float32)
            sat_4q[qi] = sat_q.to(torch.float32)
            h_wt_4q[qi] = self.compute_water_table(h_q).to(torch.float32)
            q_riv_4q[qi] = info_q["aux"]["q_riv_in"].to(torch.float32)
            q_mb_pct.append(round(float(info_q["pct_discrepancy"]), 5))
            h_prev = h_q
            s_prev = info_q["aux"]["s"]
            print(f"    Q{cq['quarter']} solved: MB={info_q['pct_discrepancy']:+.4f}% ({info_q['newton_iters']} Newton, {info_q['elapsed_s']:.1f}s)")

        ss_mb = round(float(info_ss["pct_discrepancy"]), 5)
        all_mb_ok = (abs(ss_mb) < 0.05) and all(abs(x) < 0.05 for x in q_mb_pct)
        flow_s = round(time.perf_counter() - t0, 2)
        print(
            f"  [DONE {scen['id']}] SS MB={ss_mb:+.4f}% | 4Q MB={q_mb_pct} | all<0.05%={all_mb_ok} | "
            f"vs M8a MedAE={m8a_head_medae_ft:.2f} ft | SnakeU={riv_flux_ss_cfs.get('snake_upper',0):+.1f} cfs | "
            f"SpringCk={riv_flux_ss_cfs.get('spring_creek',0):+.1f} cfs | {flow_s:.1f}s"
        )
        return {
            "ss_mb_pct": ss_mb,
            "q_mb_pct": q_mb_pct,
            "all_mb_lt_005": all_mb_ok,
            "flow_wall_s": flow_s,
            "vs_m8a_head_medae_ft": round(m8a_head_medae_ft, 2),
            "vs_m8a_head_p90_ft": round(m8a_head_p90_ft, 2),
            "riv_flux_ss_cfs": riv_flux_ss_cfs,
            "evt_ss_cfs": round(float((-info_ss["aux"]["q_evt_in"]).sum().item() * M3D_TO_CFS), 2),
            "drn_ss_cfs": round(float((-info_ss["aux"]["q_drn_in"]).sum().item() * M3D_TO_CFS), 2),
            "rch_ss_cfs": round(float((bc_ss.rch_q_in * self.act_f[0]).sum().item() * M3D_TO_CFS), 2),
            "ghb_ss_cfs": round(float(info_ss["aux"]["q_ghb_in"].sum().item() * M3D_TO_CFS), 2),
            # GPU tensors for immediate 3D PFAS transport + cross-section velocities
            "qx_4q_gpu": qx_4q,
            "qy_4q_gpu": qy_4q,
            "qz_4q_gpu": qz_4q,
            "sat_4q_gpu": sat_4q,
            "h_wt_4q_gpu": h_wt_4q,
            "q_riv_4q_gpu": q_riv_4q,
            "qx_ss_np": qx_ss.detach().cpu().numpy().astype(np.float32),
            "qy_ss_np": qy_ss.detach().cpu().numpy().astype(np.float32),
            "qz_ss_np": qz_ss.detach().cpu().numpy().astype(np.float32),
            "h_wt_ss_np": h_wt_ss.detach().cpu().numpy().astype(np.float32),
        }


# -----------------------------------------------------------------------------
# 10-Layer 25 m GPU 3D PFAS RWPT + IST Engine
# -----------------------------------------------------------------------------
def trilinear_vel_10l(
    vel_sp: torch.Tensor,
    cf: torch.Tensor,
    rf: torch.Tensor,
    kf: torch.Tensor,
    nlay: int,
    nrow: int,
    ncol: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-corner trilinear velocity interpolation on 10-layer grid with inactive/dry-corner masking."""
    c0 = torch.floor(cf).clamp(0, ncol - 2).to(torch.int64)
    r0 = torch.floor(rf).clamp(0, nrow - 2).to(torch.int64)
    k0 = torch.floor(kf).clamp(0, nlay - 2).to(torch.int64)

    fx = (cf - c0.float()).clamp(0.0, 1.0)
    fy = (rf - r0.float()).clamp(0.0, 1.0)
    fz = (kf - k0.float()).clamp(0.0, 1.0)
    fx1, fy1, fz1 = 1.0 - fx, 1.0 - fy, 1.0 - fz

    stride_r = ncol
    stride_k = nrow * ncol
    base = k0 * stride_k + r0 * stride_r + c0

    v_sum = torch.zeros((cf.shape[0], 3), dtype=torch.float32, device=cf.device)
    w_sum = torch.zeros(cf.shape[0], dtype=torch.float32, device=cf.device)
    for dk, wk in ((0, fz1), (1, fz)):
        off_k = dk * stride_k
        for dr, wr in ((0, fy1), (1, fy)):
            off_kr = off_k + dr * stride_r
            wkr = wk * wr
            for dc, wc in ((0, fx1), (1, fx)):
                val = vel_sp[base + off_kr + dc]
                w = wkr * wc * val[:, 3]
                v_sum.add_(val[:, :3] * w.unsqueeze(1))
                w_sum.add_(w)
    inv_w = 1.0 / w_sum.clamp(min=1e-8)
    return v_sum[:, 0] * inv_w, v_sum[:, 1] * inv_w, v_sum[:, 2] * inv_w


def compute_kf_10l(
    pz: torch.Tensor,
    rc_flat: torch.Tensor,
    z_mid_sp: torch.Tensor,
    nlay: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous vertical index kf in [0, nlay-1] and nearest layer index k_idx."""
    zm = z_mid_sp[rc_flat]  # (N, 10), strictly decreasing
    k_below = (pz.unsqueeze(1) < zm).sum(dim=1)  # 0..10
    k0 = (k_below - 1).clamp(0, nlay - 2)
    z_hi = zm.gather(1, k0.unsqueeze(1)).squeeze(1)
    z_lo = zm.gather(1, (k0 + 1).unsqueeze(1)).squeeze(1)
    fz = ((z_hi - pz) / (z_hi - z_lo).clamp(min=0.1)).clamp(0.0, 1.0)
    kf = k0.float() + fz
    k_idx = torch.round(kf).clamp(0, nlay - 1).to(torch.int64)
    return kf, k_idx


def build_emission_schedule_25m(quarters: list[dict], dt: float, total_particles: int):
    q_starts = np.zeros(len(quarters) + 1, dtype=np.float64)
    q_year_mid = np.zeros(len(quarters), dtype=np.float64)
    for i, q in enumerate(quarters):
        q_starts[i + 1] = q_starts[i] + float(q["ndays"])
        q_year_mid[i] = float(q["year_mid"])
    total_days = float(q_starts[-1])
    n_steps = int(math.ceil(total_days / dt))
    step_t = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    step_q = np.clip(np.searchsorted(q_starts[1:], step_t, side="right"), 0, len(quarters) - 1)
    step_year = np.empty(n_steps, dtype=np.float64)
    for s in range(n_steps):
        qi = step_q[s]
        q_len = max(q_starts[qi + 1] - q_starts[qi], 1.0)
        frac = (step_t[s] - q_starts[qi]) / q_len
        step_year[s] = quarters[qi]["year"] + (quarters[qi]["quarter"] - 1) * 0.25 + 0.25 * frac

    w = np.zeros(n_steps, dtype=np.float64)
    w[step_year < 2022.0] = 1.0
    w[(step_year >= 2022.0) & (step_year < 2023.75)] = 0.35
    raw = w * (total_particles / w.sum())
    counts = np.floor(raw).astype(np.int64)
    rem = int(total_particles - counts.sum())
    if rem > 0:
        active_idx = np.where(w > 0)[0]
        frac_order = active_idx[np.argsort(-(raw[active_idx] - counts[active_idx]))]
        counts[frac_order[:rem]] += 1
    return n_steps, step_q, step_year, counts, q_year_mid


class NestedPFASTransport25m:
    """1.5M-particle 3D RWPT+IST PFAS transport engine on the 25 m x 10-layer nested grid."""

    def __init__(self, ctx: dict[str, Any], device: torch.device) -> None:
        self.ctx = ctx
        self.device = device
        self.nlay, self.nrow, self.ncol = ctx["nlay"], ctx["nrow"], ctx["ncol"]
        self.x0 = float(ctx["xc"][0])
        self.y0 = float(ctx["yc"][0])
        self.dx = float(ctx["delr_m"])
        self.dy = float(ctx["delc_m"])
        self.stride_k = self.nrow * self.ncol

        quarters = ctx["forcing"]["quarters"]
        self.quarters = quarters
        self.n_steps, self.step_q, self.step_year, self.emit_counts, self.q_year_mid = build_emission_schedule_25m(
            quarters, DT_DAYS, N_PARTICLES
        )
        # Key quarters to accumulate full-quarter snapshots
        self.key_quarters = {
            "2020_Q1": 164,
            "2023_Q4": 179,
            "2025_Q3": 186,
            "2026_Q4": 191,
            "2036_Q4": 231,
        }
        self.key_q_set = set(self.key_quarters.values())
        self.key_q_to_idx = {qi: idx for idx, qi in enumerate(self.key_quarters.values())}
        self.key_q_names = list(self.key_quarters.keys())
        self.n_key = len(self.key_q_names)

        # Static 3D transport property tensors
        act_3d = (ctx["idomain"] == 1)
        zone_3d = ctx["zone"].astype(np.int64)
        ne_lut = np.array(ZONE_NE, dtype=np.float32)
        r_lut = np.array(ZONE_R, dtype=np.float32)
        beta_lut = np.array(ZONE_BETA, dtype=np.float32)
        vvad_lut = np.array(ZONE_VVAD, dtype=np.float32)

        ne_3d = np.where(act_3d, ne_lut[np.clip(zone_3d, 0, 9)], 0.0).astype(np.float32)
        r_3d = r_lut[np.clip(zone_3d, 0, 9)].astype(np.float32)
        beta_3d = beta_lut[np.clip(zone_3d, 0, 9)].astype(np.float32)
        vvad_2d = vvad_lut[np.clip(zone_3d[0], 0, 9)].astype(np.float32)

        k_mi = beta_3d * K_IM_DAY
        lam = k_mi + K_IM_DAY
        ome = 1.0 - np.exp(-lam * DT_DAYS)
        p34 = ((k_mi / lam) * ome).astype(np.float32)
        p43 = ((K_IM_DAY / lam) * ome).astype(np.float32)

        inv_ne = np.zeros_like(ne_3d)
        np.divide(1.0, ne_3d, out=inv_ne, where=ne_3d > 0.0)
        self.inv_ne_t = torch.from_numpy(inv_ne).to(device)
        self.act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)
        self.act_flat = self.act_f_t.reshape(-1) > 0.5
        self.ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
        self.ne_l0_flat = torch.from_numpy(ne_3d[0]).to(device).reshape(-1).clamp(min=0.05)
        zone_flat = torch.from_numpy(zone_3d).to(device).reshape(-1)
        self.is_bedrock_flat = (zone_flat == 6) | (zone_flat == 9)
        self.r_flat = torch.from_numpy(r_3d).to(device).reshape(-1)
        self.p34_flat = torch.from_numpy(p34).to(device).reshape(-1)
        self.p43_flat = torch.from_numpy(p43).to(device).reshape(-1)
        self.vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

        self.top_t = torch.from_numpy(ctx["top"].astype(np.float32)).to(device).reshape(-1)
        self.upper_t = torch.from_numpy(ctx["upper"].astype(np.float32)).to(device).reshape(self.nlay, -1)
        self.botm_t = torch.from_numpy(ctx["botm"].astype(np.float32)).to(device).reshape(self.nlay, -1)
        self.z_mid_full = (0.5 * (self.upper_t + self.botm_t)).T.contiguous()  # (NY*NX, 10)

        # River group map on 25 m grid
        riv = ctx["riv_cells"]
        self.riv_r_t = torch.tensor(riv[:, 0].astype(np.int64), dtype=torch.long, device=device)
        self.riv_c_t = torch.tensor(riv[:, 1].astype(np.int64), dtype=torch.long, device=device)
        riv_g_map = np.zeros((self.nrow, self.ncol), dtype=np.int16)
        riv_g_map[riv[:, 0].astype(int), riv[:, 1].astype(int)] = riv[:, 2].astype(np.int16)
        self.riv_group_t = torch.from_numpy(riv_g_map).to(device).reshape(-1)

        # Snake River west-edge & riverbed elevation per 25 m row (for strict West Bank crossing depth diagnostics)
        self.snake_cx_t = torch.tensor(ctx["snake_west_edge_row"], dtype=torch.float32, device=device)
        self.snake_rbot_t = torch.tensor(ctx["snake_rbot_row"], dtype=torch.float32, device=device)

        # Pre-sample identical 1.5M JAC apron birth positions across all 3 scenarios (zero MC seed bias!)
        tr = ctx["to_utm"]
        ax0, ay0 = tr.transform(APRON_LON_MIN, APRON_LAT_MIN)
        ax1, ay1 = tr.transform(APRON_LON_MAX, APRON_LAT_MAX)
        rng = np.random.default_rng(SEED)
        bx = np.empty(N_PARTICLES, dtype=np.float32)
        by = np.empty(N_PARTICLES, dtype=np.float32)
        filled = 0
        while filled < N_PARTICLES:
            need = int((N_PARTICLES - filled) * 1.1) + 1024
            cx = rng.uniform(ax0, ax1, size=need)
            cy = rng.uniform(ay0, ay1, size=need)
            cc = np.clip(np.round((cx - self.x0) / self.dx).astype(np.int64), 0, self.ncol - 1)
            rr = np.clip(np.round((self.y0 - cy) / self.dy).astype(np.int64), 0, self.nrow - 1)
            ok = (zone_3d[5, rr, cc] == 7) & act_3d[5, rr, cc]
            cx, cy = cx[ok], cy[ok]
            take = min(len(cx), N_PARTICLES - filled)
            bx[filled:filled + take] = cx[:take]
            by[filled:filled + take] = cy[:take]
            filled += take
        bc = np.clip(np.round((bx - self.x0) / self.dx).astype(np.int64), 0, self.ncol - 1)
        br = np.clip(np.round((self.y0 - by) / self.dy).astype(np.int64), 0, self.nrow - 1)
        bz = (ctx["top"][br, bc] - 1.2).astype(np.float32)
        b_awi = (rng.random(N_PARTICLES) < AWI_FRAC)

        self.birth_x_t = torch.from_numpy(bx).to(device)
        self.birth_y_t = torch.from_numpy(by).to(device)
        self.birth_z_t = torch.from_numpy(bz).to(device)
        self.birth_init_st = torch.from_numpy(np.where(b_awi, 2, 1).astype(np.int8)).to(device)

        # 11 USGS JAC monitoring wells
        story = json.loads(STORY_JSON.read_text(encoding="utf-8"))
        self.well_meta = []
        for w in story["well_validation"]["rows"]:
            wx, wy = tr.transform(w["lon"], w["lat"])
            c25 = int(np.clip(round((wx - self.x0) / self.dx), 0, self.ncol - 1))
            r25 = int(np.clip(round((self.y0 - wy) / self.dy), 0, self.nrow - 1))
            depth_m = float(w["depth_ft"]) * FT_TO_M
            z_bot = float(ctx["top"][r25, c25]) - depth_m
            # Macro-layer screen matching M8a (L1 = L0..L4, L2 = L5..L6, L3 = L7)
            if z_bot >= float(ctx["botm"][4, r25, c25]) - 0.5:
                sl = 1
            elif z_bot >= float(ctx["botm"][6, r25, c25]) - 0.5:
                sl = 2
            else:
                sl = 3
            self.well_meta.append({
                "well_id": w["well_id"], "role": w["role"], "depth_ft": w["depth_ft"],
                "lat": w["lat"], "lon": w["lon"], "x": wx, "y": wy,
                "r25": r25, "c25": c25, "screen_layer": sl, "observed_pfas": w["observed_pfas"],
            })
        self.well_x_t = torch.tensor([w["x"] for w in self.well_meta], dtype=torch.float32, device=device)
        self.well_y_t = torch.tensor([w["y"] for w in self.well_meta], dtype=torch.float32, device=device)

        # Precompute 50 m apples-to-apples reporting geometry (exact 2x2 block of 25 m cells)
        self.xc_50 = X_MIN + (np.arange(NX_50, dtype=np.float64) + 0.5) * DX_50
        self.yc_50 = Y_MAX - (np.arange(NY_50, dtype=np.float64) + 0.5) * DX_50

        def avg2x2(a: np.ndarray) -> np.ndarray:
            return a.reshape(NY_50, 2, NX_50, 2).mean(axis=(1, 3))

        self.botm_m1_50 = avg2x2(ctx["botm"][4]).astype(np.float32)  # bottom of M8a-L1 (L0..L4)
        self.botm_m2_50 = avg2x2(ctx["botm"][6]).astype(np.float32)  # bottom of M8a-L2 (L5..L6)
        self.botm_m3_50 = avg2x2(ctx["botm"][7]).astype(np.float32)  # bottom of M8a-L3 (L7)
        self.dz_m2_50 = np.maximum(self.botm_m1_50 - self.botm_m2_50, 1.0).astype(np.float32)
        self.dz_m3_50 = np.maximum(self.botm_m2_50 - self.botm_m3_50, 1.0).astype(np.float32)
        self.ne_m1_50 = np.maximum(avg2x2(ne_3d[0]), 0.15).astype(np.float32)
        self.ne_m2_50 = np.maximum(avg2x2(ne_3d[5]), 0.15).astype(np.float32)
        self.ne_m3_50 = np.maximum(avg2x2(ne_3d[7]), 0.15).astype(np.float32)

        act50 = act_3d[5].reshape(NY_50, 2, NX_50, 2).all(axis=(1, 3))
        butte50 = ctx["butte"].reshape(NY_50, 2, NX_50, 2).any(axis=(1, 3))
        z9_50 = (zone_3d[5] == 9).reshape(NY_50, 2, NX_50, 2).any(axis=(1, 3))
        self.aq_ok_50 = act50 & (~butte50) & (~z9_50)
        self.vpore_m2_50 = (DX_50 * DX_50 * self.dz_m2_50 * self.ne_m2_50).astype(np.float32)
        self.vpore_m3_50 = (DX_50 * DX_50 * self.dz_m3_50 * self.ne_m3_50).astype(np.float32)

        # West Bank mask on 50 m grid (strictly west of Snake River channel, y <= 4829000)
        XX50, YY50 = np.meshgrid(self.xc_50, self.yc_50)
        snk_west_50 = ctx["snake_west_edge_row"].reshape(NY_50, 2).min(axis=1)[:, None]
        self.west_bank_mask_50 = self.aq_ok_50 & (XX50 < snk_west_50) & (YY50 >= Y_MIN) & (YY50 <= 4829000.0)

        # Also 25 m native pore volumes for high-res map display
        self.dz_m2_25 = np.maximum(ctx["botm"][4] - ctx["botm"][6], 1.0).astype(np.float32)
        self.dz_m3_25 = np.maximum(ctx["botm"][6] - ctx["botm"][7], 1.0).astype(np.float32)
        self.ne_m1_25 = np.maximum(ne_3d[0], 0.15).astype(np.float32)
        self.ne_m2_25 = np.maximum(ne_3d[5], 0.15).astype(np.float32)
        self.ne_m3_25 = np.maximum(ne_3d[7], 0.15).astype(np.float32)
        self.aq_ok_25 = act_3d[5] & (~ctx["butte"]) & (zone_3d[5] != 9)

        # Cross-section geometry (JAC -> Snake -> West Bank John Dodge)
        dx_xs = XSEC_END_UTM[0] - XSEC_START_UTM[0]
        dy_xs = XSEC_END_UTM[1] - XSEC_START_UTM[1]
        self.xsec_len = math.hypot(dx_xs, dy_xs)
        self.xsec_ux = dx_xs / self.xsec_len
        self.xsec_uy = dy_xs / self.xsec_len
        self.xsec_ds = self.xsec_len / XSEC_NS
        self.xsec_dz = (XSEC_Z_MAX - XSEC_Z_MIN) / XSEC_NZ
        # Swath pore volume per (s, z) bin: width(2*half_w) * ds * dz * ne(~0.24)
        self.xsec_vpore_bin = (2.0 * XSEC_HALF_WIDTH_M) * self.xsec_ds * self.xsec_dz * 0.24

    @torch.no_grad()
    def run_scenario(self, scen: dict[str, Any], flow_res: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        device = self.device
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        print(f"\n>>> Running 1.5M-Particle 3D RWPT+IST (25 m x 10L): {scen['label']} <<<")

        # Pack 4Q velocity & q_riv maps on GPU
        vx_4 = flow_res["qx_4q_gpu"] * self.inv_ne_t.unsqueeze(0)
        vy_4 = flow_res["qy_4q_gpu"] * self.inv_ne_t.unsqueeze(0)
        vz_4 = flow_res["qz_4q_gpu"] * self.inv_ne_t.unsqueeze(0)
        sat_4 = flow_res["sat_4q_gpu"]
        h_wt_4 = flow_res["h_wt_4q_gpu"]
        q_riv_4 = flow_res["q_riv_4q_gpu"]

        vel_4 = torch.empty((4, self.nlay * self.nrow * self.ncol, 4), dtype=torch.float32, device=device)
        vmag_4 = torch.empty((4, self.nlay * self.nrow * self.ncol), dtype=torch.float32, device=device)
        z_mid_4 = torch.empty((4, self.nrow * self.ncol, self.nlay), dtype=torch.float32, device=device)
        q_riv_map_4 = torch.zeros((4, self.nrow, self.ncol), dtype=torch.float32, device=device)
        h_wt_flat_4 = h_wt_4.reshape(4, -1)

        for qi4 in range(4):
            act_s = self.act_f_t.clone()
            # Mask dry convertible layers (L0..L8) from interpolation weight
            act_s[:N_CONV] = act_s[:N_CONV] * (sat_4[qi4, :N_CONV] > 1e-3).float()
            vel_4[qi4, :, 0] = vx_4[qi4].reshape(-1)
            vel_4[qi4, :, 1] = vy_4[qi4].reshape(-1)
            vel_4[qi4, :, 2] = vz_4[qi4].reshape(-1)
            vel_4[qi4, :, 3] = act_s.reshape(-1)
            vmag_4[qi4] = torch.sqrt(vel_4[qi4, :, 0] ** 2 + vel_4[qi4, :, 1] ** 2 + vel_4[qi4, :, 2] ** 2)

            # Adjust z_mid for the partially-saturated water-table layer
            zm = self.z_mid_full.clone()
            hw = h_wt_flat_4[qi4]
            for k in range(N_CONV):
                in_wt = (hw > self.botm_t[k]) & (hw < self.upper_t[k])
                zm[:, k] = torch.where(in_wt, 0.5 * (hw + self.botm_t[k]), zm[:, k])
            z_mid_4[qi4] = zm
            q_riv_map_4[qi4, self.riv_r_t, self.riv_c_t] = q_riv_4[qi4]
        q_riv_flat_4 = q_riv_map_4.reshape(4, -1)
        del vx_4, vy_4, vz_4, q_riv_map_4

        # Particle state arrays (clone pre-sampled births)
        px = self.birth_x_t.clone()
        py = self.birth_y_t.clone()
        pz = self.birth_z_t.clone()
        state = torch.zeros(N_PARTICLES, dtype=torch.int8, device=device)
        dist_m = torch.full((N_PARTICLES,), 10.0, dtype=torch.float32, device=device)
        cap_riv_group = torch.zeros(N_PARTICLES, dtype=torch.int8, device=device)

        # Snake River crossing tracker (first crossing from east to west of centerline while mobile & uncaptured)
        crossed_snake = torch.zeros(N_PARTICLES, dtype=torch.bool, device=device)
        cross_depth_m = torch.full((N_PARTICLES,), -1.0, dtype=torch.float32, device=device)
        cross_year = torch.full((N_PARTICLES,), -1.0, dtype=torch.float32, device=device)

        # Accumulators for key quarters (50 m apples-to-apples, 25 m high-res for 2026 & 2036, 11 JAC wells, cross-section)
        nc50 = NY_50 * NX_50
        nc25 = NY * NX
        raw50_l1 = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        raw50_l2 = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        raw50_l3 = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        raw25_2026_max_parts = [np.zeros((NY, NX), dtype=np.float32) for _ in range(3)]  # M8a-L1, L2, L3 at 2026 Q4
        well_raw_l1 = np.zeros((self.n_key, len(self.well_meta)), dtype=np.float32)
        well_raw_l2 = np.zeros((self.n_key, len(self.well_meta)), dtype=np.float32)
        well_raw_l3 = np.zeros((self.n_key, len(self.well_meta)), dtype=np.float32)
        xsec_raw = np.zeros((2, XSEC_NZ, XSEC_NS), dtype=np.float32)  # [0]=2026_Q4, [1]=2036_Q4
        key_snap_counts = np.zeros(self.n_key, dtype=np.int32)
        key_state_fracs = np.zeros((self.n_key, 5), dtype=np.float64)
        key_riv_grp = np.zeros((self.n_key, 10), dtype=np.float64)

        gpu_q50_l1 = torch.zeros(nc50, dtype=torch.float32, device=device)
        gpu_q50_l2 = torch.zeros(nc50, dtype=torch.float32, device=device)
        gpu_q50_l3 = torch.zeros(nc50, dtype=torch.float32, device=device)
        gpu_q25_l1 = torch.zeros(nc25, dtype=torch.float32, device=device)
        gpu_q25_l2 = torch.zeros(nc25, dtype=torch.float32, device=device)
        gpu_q25_l3 = torch.zeros(nc25, dtype=torch.float32, device=device)
        gpu_qw1 = torch.zeros(len(self.well_meta), dtype=torch.float32, device=device)
        gpu_qw2 = torch.zeros(len(self.well_meta), dtype=torch.float32, device=device)
        gpu_qw3 = torch.zeros(len(self.well_meta), dtype=torch.float32, device=device)
        gpu_xsec = torch.zeros(XSEC_NZ * XSEC_NS, dtype=torch.float32, device=device)

        p_awi_desorb = float(1.0 - math.exp(-math.log(2.0) * DT_DAYS / AWI_HALF_LIFE_DAYS))
        x_lo_dom = self.x0 - 0.49 * self.dx
        x_hi_dom = self.x0 + (self.ncol - 1) * self.dx + 0.49 * self.dx
        y_lo_dom = self.y0 - (self.nrow - 1) * self.dy - 0.49 * self.dy
        y_hi_dom = self.y0 + 0.49 * self.dy
        half_dt = 0.5 * DT_DAYS

        cross_snapshot_2026: dict[str, Any] | None = None
        n_emitted = 0

        def apply_riv_capture_l0(
            idx_sub: torch.Tensor,
            xs: torch.Tensor,
            ys: torch.Tensor,
            zs: torch.Tensor,
            qr_sp: torch.Tensor,
            hwt_sp: torch.Tensor,
            dt_cap: float,
        ) -> torch.Tensor:
            """Flux-proportional RIV capture strictly in Layer 0 (Sub-L1a, 2.5 m) with fixed is_gaining_reach."""
            cc = torch.round((xs - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
            rr = torch.round((self.y0 - ys) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
            rc = rr * self.ncol + cc
            qr_p = qr_sp[rc]
            rg_p = self.riv_group_t[rc]
            b0_p = self.botm_t[0, rc]
            ztop_p = torch.minimum(self.top_t[rc], torch.maximum(hwt_sp[rc], b0_p + 0.2))

            is_gaining = (rg_p == 1) | (rg_p == 2) | (rg_p == 4) | (rg_p == 5) | (rg_p == 6) | (rg_p == 8)
            in_gain = (qr_p < -1e-3) & (
                (is_gaining & (zs >= b0_p))
                | ((~is_gaining) & (zs >= ztop_p - 2.5))
            )
            if not in_gain.any():
                return torch.zeros(idx_sub.shape[0], dtype=torch.bool, device=device)
            dz_l0 = (ztop_p - b0_p).clamp(min=1.0)
            vpore_l0 = CELL_AREA * dz_l0 * self.ne_l0_flat[rc]
            p_cap = 1.0 - torch.exp(qr_p.clamp(max=0.0) * dt_cap / vpore_l0)
            p_cap = torch.where(is_gaining, p_cap, 0.25 * p_cap)
            cap = in_gain & (torch.rand(idx_sub.shape[0], device=device) < p_cap)
            if cap.any():
                cap_idx = idx_sub[cap]
                state[cap_idx] = 5
                cap_riv_group[cap_idx] = rg_p[cap].to(torch.int8)
            return cap

        for step in range(self.n_steps):
            qi = int(self.step_q[step])
            q4 = int(self.quarters[qi]["quarter"]) - 1
            cur_yr = float(self.step_year[step])

            vel_sp = vel_4[q4]
            vmag_sp = vmag_4[q4]
            z_mid_sp = z_mid_4[q4]
            hwt_sp = h_wt_flat_4[q4]
            q_riv_sp = q_riv_flat_4[q4]

            # Emit particles
            n_new = int(self.emit_counts[step])
            if n_new > 0:
                state[n_emitted:n_emitted + n_new] = self.birth_init_st[n_emitted:n_emitted + n_new]
                n_emitted += n_new
            if n_emitted == 0:
                continue

            st = state[:n_emitted]
            x = px[:n_emitted]
            y = py[:n_emitted]
            z = pz[:n_emitted]
            L = dist_m[:n_emitted]

            # (A) Vadose AWI desorption (2 -> 1)
            m2 = (st == 2)
            if m2.any():
                idx2 = torch.nonzero(m2, as_tuple=False).squeeze(1)
                des = torch.rand(idx2.shape[0], device=device) < p_awi_desorb
                if des.any():
                    st[idx2[des]] = 1

            # (B) Vadose active percolation (1 -> 3 at h_wt)
            m1 = (st == 1)
            if m1.any():
                idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                c1 = torch.round((x[idx1] - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                r1 = torch.round((self.y0 - y[idx1]) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rc1 = r1 * self.ncol + c1
                z_new1 = z[idx1] - self.vvad_flat[rc1] * DT_DAYS
                wt1 = torch.minimum(self.top_t[rc1], hwt_sp[rc1])
                hit = z_new1 <= wt1
                if hit.any():
                    hi = idx1[hit]
                    hrc = rc1[hit]
                    hwt = wt1[hit]
                    # Enter upper saturated gravel mixing zone (0..14 m below water table, above M8a-L2 base + 2 m)
                    dz_av = (hwt - self.botm_t[6, hrc] - 2.0).clamp(min=2.0, max=14.0)
                    z[hi] = hwt - torch.rand(hi.shape[0], device=device) * dz_av
                    st[hi] = 3
                if (~hit).any():
                    z[idx1[~hit]] = z_new1[~hit]

            # (C) Mobile saturated transport (state == 3)
            idx3 = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
            n3 = int(idx3.numel())
            if n3 > 0:
                x3, y3, z3, L3 = x[idx3], y[idx3], z[idx3], L[idx3]

                cf1 = ((x3 - self.x0) / self.dx).clamp(0.0, self.ncol - 1.001)
                rf1 = ((self.y0 - y3) / self.dy).clamp(0.0, self.nrow - 1.001)
                c1_i = torch.round(cf1).clamp(0, self.ncol - 1).to(torch.int64)
                r1_i = torch.round(rf1).clamp(0, self.nrow - 1).to(torch.int64)
                rc1_i = r1_i * self.ncol + c1_i
                kf1, k1_i = compute_kf_10l(z3, rc1_i, z_mid_sp, self.nlay)
                flat1 = k1_i * self.stride_k + rc1_i

                vx1, vy1, vz1 = trilinear_vel_10l(vel_sp, cf1, rf1, kf1, self.nlay, self.nrow, self.ncol)
                inv_R1 = 1.0 / self.r_flat[flat1]

                # RK2 midpoint
                xm = (x3 + vx1 * inv_R1 * half_dt).clamp(x_lo_dom, x_hi_dom)
                ym = (y3 + vy1 * inv_R1 * half_dt).clamp(y_lo_dom, y_hi_dom)
                zm = z3 + vz1 * inv_R1 * half_dt

                cfm = ((xm - self.x0) / self.dx).clamp(0.0, self.ncol - 1.001)
                rfm = ((self.y0 - ym) / self.dy).clamp(0.0, self.nrow - 1.001)
                cm_i = torch.round(cfm).clamp(0, self.ncol - 1).to(torch.int64)
                rm_i = torch.round(rfm).clamp(0, self.nrow - 1).to(torch.int64)
                rcm_i = rm_i * self.ncol + cm_i
                kfm, km_i = compute_kf_10l(zm, rcm_i, z_mid_sp, self.nlay)
                flatm = km_i * self.stride_k + rcm_i

                vx2, vy2, vz2 = trilinear_vel_10l(vel_sp, cfm, rfm, kfm, self.nlay, self.nrow, self.ncol)
                inv_R2 = 1.0 / self.r_flat[flatm]

                vxe, vye, vze = vx2 * inv_R2, vy2 * inv_R2, vz2 * inv_R2
                vmag = torch.sqrt(vxe * vxe + vye * vye + vze * vze)
                vh = torch.sqrt(vxe * vxe + vye * vye)
                step_d = vmag * DT_DAYS
                L3_new = L3 + step_d

                # Xu & Eckstein (1995) scale-dependent 3D dispersion
                logL = torch.log10(L3_new.clamp(min=10.0))
                alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(3.0, 30.0)
                alpha_TH = 0.10 * alpha_L
                alpha_TV = 0.01 * alpha_L
                dm2 = 2.0 * D_MOL_M2D * DT_DAYS
                sL = torch.sqrt(2.0 * alpha_L * step_d + dm2)
                sTH = torch.sqrt(2.0 * alpha_TH * step_d + dm2)
                sTV = torch.sqrt(2.0 * alpha_TV * step_d + dm2)

                inv_vm = torch.where(vmag > 1e-7, 1.0 / vmag.clamp(min=1e-7), torch.zeros_like(vmag))
                inv_vh = torch.where(vh > 1e-7, 1.0 / vh.clamp(min=1e-7), torch.zeros_like(vh))
                e1x = torch.where(vmag > 1e-7, vxe * inv_vm, torch.ones_like(vxe))
                e1y = torch.where(vmag > 1e-7, vye * inv_vm, torch.zeros_like(vye))
                e1z = torch.where(vmag > 1e-7, vze * inv_vm, torch.zeros_like(vze))
                e2x = torch.where(vh > 1e-7, -vye * inv_vh, torch.zeros_like(vxe))
                e2y = torch.where(vh > 1e-7, vxe * inv_vh, torch.ones_like(vye))
                e3x = -e1z * e2y
                e3y = e1z * e2x
                e3z = e1x * e2y - e1y * e2x

                z1_r = torch.randn(n3, device=device) * sL
                z2_r = torch.randn(n3, device=device) * sTH
                z3_r = torch.randn(n3, device=device) * sTV

                xn = x3 + vxe * DT_DAYS + (z1_r * e1x + z2_r * e2x + z3_r * e3x)
                yn = y3 + vye * DT_DAYS + (z1_r * e1y + z2_r * e2y + z3_r * e3y)
                zn = z3 + vze * DT_DAYS + (z1_r * e1z + z3_r * e3z)

                # Sharp-K / bedrock wall reflection
                cn = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                rn = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rcn = rn * self.ncol + cn
                _, kn = compute_kf_10l(zn, rcn, z_mid_sp, self.nlay)
                flat_n = kn * self.stride_k + rcn

                flux_old = vmag_sp[flat1] * self.ne_flat[flat1]
                flux_new = vmag_sp[flat_n] * self.ne_flat[flat_n]
                flux_ratio = flux_new / flux_old.clamp(min=1e-9)
                sharp_drop = ((~self.is_bedrock_flat[flat1]) & self.is_bedrock_flat[flat_n]) | (flux_ratio < 0.25)
                if sharp_drop.any():
                    p_acc = torch.sqrt(flux_ratio.clamp(0.0, 1.0)).clamp(max=1.0)
                    reject = sharp_drop & (torch.rand(n3, device=device) > p_acc)
                    if reject.any():
                        flat_xk = k1_i * self.stride_k + r1_i * self.ncol + cn
                        flat_yk = k1_i * self.stride_k + rn * self.ncol + c1_i
                        fx_ok = (~self.is_bedrock_flat[flat_xk]) & ((vmag_sp[flat_xk] * self.ne_flat[flat_xk]) >= 0.25 * flux_old)
                        fy_ok = (~self.is_bedrock_flat[flat_yk]) & ((vmag_sp[flat_yk] * self.ne_flat[flat_yk]) >= 0.25 * flux_old)
                        xn_r = torch.where(fx_ok, xn, x3)
                        yn_r = torch.where(fx_ok, y3, torch.where(fy_ok, yn, y3))
                        stalled = reject & (~fx_ok) & (~fy_ok)
                        xn = torch.where(reject, xn_r, xn)
                        yn = torch.where(reject, yn_r, yn)
                        zn = torch.where(reject, z3, zn)
                        L3_new = torch.where(stalled, L3, L3_new)

                # Perimeter outflow capture (particles leaving the 25 m nested domain walls)
                oob_wall = (xn < x_lo_dom + self.dx) | (xn > x_hi_dom - self.dx) | (yn < y_lo_dom + self.dy) | (yn > y_hi_dom - self.dy)
                cn2 = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                rn2 = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rcn2 = rn2 * self.ncol + cn2
                _, kn2 = compute_kf_10l(zn, rcn2, z_mid_sp, self.nlay)
                inact = (~oob_wall) & (~self.act_flat[kn2 * self.stride_k + rcn2])
                if inact.any():
                    ok_x = self.act_flat[k1_i * self.stride_k + r1_i * self.ncol + cn2]
                    ok_y = self.act_flat[k1_i * self.stride_k + rn2 * self.ncol + c1_i]
                    xn = torch.where(inact & (~ok_x), x3, xn)
                    yn = torch.where(inact & (~ok_y), y3, yn)
                    cn2 = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                    rn2 = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                    rcn2 = rn2 * self.ncol + cn2

                # Vertical reflection at water table & basement
                z_top_cap = torch.minimum(self.top_t[rcn2], torch.maximum(hwt_sp[rcn2], self.botm_t[self.nlay - 2, rcn2] + 0.5))
                z_bot_cap = self.botm_t[self.nlay - 1, rcn2] + 0.5
                over_top = zn > z_top_cap
                if over_top.any():
                    zn = torch.where(over_top, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                under_bot = zn < z_bot_cap
                if under_bot.any():
                    zn = torch.where(under_bot, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                x[idx3], y[idx3], z[idx3], L[idx3] = xn, yn, zn, L3_new

                # Midpoint + Endpoint Layer-0 RIV capture (1.0-day effective channel check -> zero 25 m skip!)
                cap_mid = apply_riv_capture_l0(idx3, xm, ym, zm, q_riv_sp, hwt_sp, half_dt)
                surv = ~cap_mid
                if surv.any():
                    idx_sv = idx3[surv]
                    cap_end = apply_riv_capture_l0(idx_sv, xn[surv], yn[surv], zn[surv], q_riv_sp, hwt_sp, half_dt)
                    # Track Snake River crossing (east -> west of centerline while surviving mobile!)
                    sv2 = ~cap_end
                    if sv2.any():
                        idx_s2 = idx_sv[sv2]
                        x_old_s2 = x3[surv][sv2]
                        r_old_s2 = r1_i[surv][sv2]
                        x_new_s2 = xn[surv][sv2]
                        r_new_s2 = rn2[surv][sv2]
                        z_new_s2 = zn[surv][sv2]
                        just_crossed = (
                            (~crossed_snake[idx_s2])
                            & (x_old_s2 >= self.snake_cx_t[r_old_s2])
                            & (x_new_s2 < self.snake_cx_t[r_new_s2])
                        )
                        if just_crossed.any():
                            jc_idx = idx_s2[just_crossed]
                            crossed_snake[jc_idx] = True
                            cross_depth_m[jc_idx] = (self.snake_rbot_t[r_new_s2[just_crossed]] - z_new_s2[just_crossed]).clamp(min=0.0)
                            cross_year[jc_idx] = cur_yr

                # Mark perimeter outflow (only if still mobile)
                out_w = oob_wall & (state[idx3] == 3)
                if out_w.any():
                    state[idx3[out_w]] = 6

            # (D) Markov IST switching (3 <-> 4)
            m34 = (st == 3) | (st == 4)
            if m34.any():
                idx34 = torch.nonzero(m34, as_tuple=False).squeeze(1)
                c34 = torch.round((x[idx34] - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                r34 = torch.round((self.y0 - y[idx34]) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rc34 = r34 * self.ncol + c34
                _, k34 = compute_kf_10l(z[idx34], rc34, z_mid_sp, self.nlay)
                f34 = k34 * self.stride_k + rc34
                u34 = torch.rand(idx34.shape[0], device=device)
                st34 = st[idx34]
                to_imm = (st34 == 3) & (u34 < self.p34_flat[f34])
                to_mob = (st34 == 4) & (u34 < self.p43_flat[f34])
                if to_imm.any():
                    st[idx34[to_imm]] = 4
                if to_mob.any():
                    st[idx34[to_mob]] = 3

            # (E) Accumulate snapshots on key quarters (2020_Q1, 2023_Q4, 2025_Q3, 2026_Q4, 2036_Q4)
            if qi in self.key_q_set:
                ki = self.key_q_to_idx[qi]
                key_snap_counts[ki] += 1
                inv_em = 1.0 / max(n_emitted, 1)
                mob_idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                key_state_fracs[ki, 0] += float(mob_idx.numel()) * inv_em
                key_state_fracs[ki, 1] += float((st == 4).sum().item()) * inv_em
                key_state_fracs[ki, 2] += float(((st == 1) | (st == 2)).sum().item()) * inv_em
                key_state_fracs[ki, 3] += float((st == 5).sum().item()) * inv_em
                key_state_fracs[ki, 4] += float((st == 6).sum().item()) * inv_em
                cg_hist = torch.bincount(cap_riv_group[:n_emitted].to(torch.int64), minlength=10).cpu().numpy()
                key_riv_grp[ki] += cg_hist.astype(np.float64) * inv_em

                if mob_idx.numel() > 0:
                    xm_b, ym_b, zm_b = x[mob_idx], y[mob_idx], z[mob_idx]
                    in_b = (xm_b >= X_MIN) & (xm_b < X_MAX) & (ym_b >= Y_MIN) & (ym_b < Y_MAX)
                    if in_b.any():
                        xm_b, ym_b, zm_b = xm_b[in_b], ym_b[in_b], zm_b[in_b]
                        c50 = torch.floor((xm_b - X_MIN) / DX_50).to(torch.int64)
                        r50 = torch.floor((Y_MAX - ym_b) / DX_50).to(torch.int64)
                        cell50 = r50 * NX_50 + c50

                        c25 = torch.floor((xm_b - X_MIN) / DELR).clamp(0, NX - 1).to(torch.int64)
                        r25 = torch.floor((Y_MAX - ym_b) / DELC).clamp(0, NY - 1).to(torch.int64)
                        rc25 = r25 * NX + c25
                        b_m1 = self.botm_t[4, rc25]  # M8a-L1 bottom (L0..L4)
                        b_m2 = self.botm_t[6, rc25]  # M8a-L2 bottom (L5..L6)
                        b_m3 = self.botm_t[7, rc25]  # M8a-L3 bottom (L7)

                        is_l1 = (zm_b >= b_m1)
                        is_l2 = (zm_b < b_m1) & (zm_b >= b_m2)
                        is_l3 = (zm_b < b_m2) & (zm_b >= b_m3)

                        gpu_q50_l1.add_(torch.bincount(cell50[is_l1], minlength=nc50).float())
                        gpu_q50_l2.add_(torch.bincount(cell50[is_l2], minlength=nc50).float())
                        gpu_q50_l3.add_(torch.bincount(cell50[is_l3], minlength=nc50).float())

                        if qi == 191:  # 2026 Q4 native 25 m map
                            gpu_q25_l1.add_(torch.bincount(rc25[is_l1], minlength=nc25).float())
                            gpu_q25_l2.add_(torch.bincount(rc25[is_l2], minlength=nc25).float())
                            gpu_q25_l3.add_(torch.bincount(rc25[is_l3], minlength=nc25).float())

                        # 75 m cylindrical sampling at 11 JAC wells
                        in_jac = (xm_b >= 520200.0) & (xm_b <= 522000.0) & (ym_b >= 4826600.0) & (ym_b <= 4829200.0)
                        if in_jac.any():
                            xj, yj = xm_b[in_jac], ym_b[in_jac]
                            d2_w = (xj.unsqueeze(0) - self.well_x_t.unsqueeze(1)) ** 2 + (yj.unsqueeze(0) - self.well_y_t.unsqueeze(1)) ** 2
                            in_r = d2_w <= (75.0 ** 2)
                            gpu_qw1.add_((in_r & is_l1[in_jac].unsqueeze(0)).sum(dim=1).float())
                            gpu_qw2.add_((in_r & is_l2[in_jac].unsqueeze(0)).sum(dim=1).float())
                            gpu_qw3.add_((in_r & is_l3[in_jac].unsqueeze(0)).sum(dim=1).float())

                        # Cross-section accumulation at 2026 Q4 and 2036 Q4
                        if qi in (191, 231):
                            dxp = xm_b - XSEC_START_UTM[0]
                            dyp = ym_b - XSEC_START_UTM[1]
                            s_proj = dxp * self.xsec_ux + dyp * self.xsec_uy
                            p_dist = torch.abs(-dxp * self.xsec_uy + dyp * self.xsec_ux)
                            in_xs = (p_dist <= XSEC_HALF_WIDTH_M) & (s_proj >= 0.0) & (s_proj < self.xsec_len) & (zm_b >= XSEC_Z_MIN) & (zm_b < XSEC_Z_MAX)
                            if in_xs.any():
                                si = torch.floor(s_proj[in_xs] / self.xsec_ds).clamp(0, XSEC_NS - 1).to(torch.int64)
                                zi = torch.floor((zm_b[in_xs] - XSEC_Z_MIN) / self.xsec_dz).clamp(0, XSEC_NZ - 1).to(torch.int64)
                                gpu_xsec.add_(torch.bincount(zi * XSEC_NS + si, minlength=XSEC_NZ * XSEC_NS).float())

                # Flush at end of key quarter
                is_q_end = (step == self.n_steps - 1) or (int(self.step_q[step + 1]) != qi)
                if is_q_end:
                    raw50_l1[ki] = gpu_q50_l1.reshape(NY_50, NX_50).cpu().numpy()
                    raw50_l2[ki] = gpu_q50_l2.reshape(NY_50, NX_50).cpu().numpy()
                    raw50_l3[ki] = gpu_q50_l3.reshape(NY_50, NX_50).cpu().numpy()
                    well_raw_l1[ki] = gpu_qw1.cpu().numpy()
                    well_raw_l2[ki] = gpu_qw2.cpu().numpy()
                    well_raw_l3[ki] = gpu_qw3.cpu().numpy()
                    gpu_q50_l1.zero_(); gpu_q50_l2.zero_(); gpu_q50_l3.zero_()
                    gpu_qw1.zero_(); gpu_qw2.zero_(); gpu_qw3.zero_()
                    if qi == 191:
                        raw25_2026_max_parts[0] = gpu_q25_l1.reshape(NY, NX).cpu().numpy()
                        raw25_2026_max_parts[1] = gpu_q25_l2.reshape(NY, NX).cpu().numpy()
                        raw25_2026_max_parts[2] = gpu_q25_l3.reshape(NY, NX).cpu().numpy()
                        gpu_q25_l1.zero_(); gpu_q25_l2.zero_(); gpu_q25_l3.zero_()
                        xsec_raw[0] = gpu_xsec.reshape(XSEC_NZ, XSEC_NS).cpu().numpy()
                        gpu_xsec.zero_()
                        # Snapshot crossing depth distribution at end of 2026 Q4
                        cs26 = crossed_snake[:n_emitted].cpu().numpy()
                        cd26 = cross_depth_m[:n_emitted].cpu().numpy()[cs26]
                        st26 = state[:n_emitted].cpu().numpy()
                        net_uncap26 = cs26 & (st26 != 5)
                        cross_snapshot_2026 = self._summarize_crossings(cd26, n_emitted, int(net_uncap26.sum()))
                    elif qi == 231:
                        xsec_raw[1] = gpu_xsec.reshape(XSEC_NZ, XSEC_NS).cpu().numpy()
                        gpu_xsec.zero_()

            if (step + 1) % 2500 == 0 or step == self.n_steps - 1:
                el = time.perf_counter() - t0
                print(
                    f"    step {step+1:5d}/{self.n_steps} (yr {cur_yr:7.2f}) | "
                    f"mob={int((st==3).sum().item()):7,d} imm={int((st==4).sum().item()):6,d} "
                    f"riv={int((st==5).sum().item()):7,d} cross={int(crossed_snake[:n_emitted].sum().item()):6,d} | {el:.1f}s"
                )

        # Snapshot crossing depth distribution at end of 2036 Q4
        cs36 = crossed_snake[:n_emitted].cpu().numpy()
        cd36 = cross_depth_m[:n_emitted].cpu().numpy()[cs36]
        st36 = state[:n_emitted].cpu().numpy()
        net_uncap36 = cs36 & (st36 != 5)
        cross_snapshot_2036 = self._summarize_crossings(cd36, n_emitted, int(net_uncap36.sum()))

        # Normalize counts & calibrate single global M_part on 2020 Q1 JAC anchors
        q_div = np.maximum(key_snap_counts, 1).astype(np.float32)
        key_state_fracs /= q_div[:, None]
        key_riv_grp /= q_div[:, None]
        raw50_l1 /= q_div[:, None, None]
        raw50_l2 /= q_div[:, None, None]
        raw50_l3 /= q_div[:, None, None]
        well_raw_l1 /= q_div[:, None]
        well_raw_l2 /= q_div[:, None]
        well_raw_l3 /= q_div[:, None]
        xsec_raw[0] /= max(key_snap_counts[3], 1)
        xsec_raw[1] /= max(key_snap_counts[4], 1)
        for j in range(3):
            raw25_2026_max_parts[j] /= max(key_snap_counts[3], 1)

        # Pore volumes for M8a-L1 (L0..L4) at each key quarter using Q4 / Q1 / Q3 water table
        h_wt_4_np = h_wt_4.detach().cpu().numpy()
        key_q4_idx = [0, 3, 2, 3, 3]  # 2020_Q1->Q1, 2023_Q4->Q4, 2025_Q3->Q3, 2026_Q4->Q4, 2036_Q4->Q4

        area_cyl = math.pi * (75.0 ** 2)
        for wi, wm in enumerate(self.well_meta):
            r25, c25 = wm["r25"], wm["c25"]
            dz2_w = max(float(self.ctx["botm"][4, r25, c25] - self.ctx["botm"][6, r25, c25]), 1.0)
            dz3_w = max(float(self.ctx["botm"][6, r25, c25] - self.ctx["botm"][7, r25, c25]), 1.0)
            ne1_w = max(float(self.ctx["ne_3d"][4, r25, c25]), 0.05)
            ne2_w = max(float(self.ctx["ne_3d"][5, r25, c25]), 0.05)
            ne3_w = max(float(self.ctx["ne_3d"][7, r25, c25]), 0.05)
            for ki in range(self.n_key):
                dz1_w = float(np.clip(h_wt_4_np[key_q4_idx[ki], r25, c25] - self.ctx["botm"][4, r25, c25], 2.0, 30.0))
                well_raw_l1[ki, wi] /= (area_cyl * dz1_w * ne1_w)
                well_raw_l2[ki, wi] /= (area_cyl * dz2_w * ne2_w)
                well_raw_l3[ki, wi] /= (area_cyl * dz3_w * ne3_w)

        idx_by_id = {w["well_id"]: i for i, w in enumerate(self.well_meta)}
        anchor_pairs = [("JH-3", 382.0, 2.5), ("JH-2", 117.0, 1.0), ("JH-1.5R", 150.0, 0.8), ("JH-1.5D", 43.0, 1.5)]
        log_num, log_den = 0.0, 0.0
        for wid, obs_ppt, wt in anchor_pairs:
            wi = idx_by_id[wid]
            sl = self.well_meta[wi]["screen_layer"]
            rv = float(well_raw_l1[0, wi] if sl == 1 else (well_raw_l2[0, wi] if sl == 2 else well_raw_l3[0, wi]))
            if rv > 1e-8:
                log_num += wt * math.log(obs_ppt / rv)
                log_den += wt
        m_part_ug = math.exp(log_num / max(log_den, 1e-8))
        total_pfos_kg = N_PARTICLES * m_part_ug * 1e-9

        # Compute 50 m apples-to-apples ppt grids for all 5 key quarters
        conc50_max = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        conc50_l1 = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        conc50_l2 = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        conc50_l3 = np.zeros((self.n_key, NY_50, NX_50), dtype=np.float32)
        for ki in range(self.n_key):
            hw50 = h_wt_4_np[key_q4_idx[ki]].reshape(NY_50, 2, NX_50, 2).mean(axis=(1, 3))
            raw_dz1 = hw50 - self.botm_m1_50
            wet1 = (raw_dz1 >= 3.0) & self.aq_ok_50
            dz1 = np.clip(raw_dz1, 3.0, 30.0).astype(np.float32)
            vp1 = DX_50 * DX_50 * dz1 * self.ne_m1_50
            c1 = np.where(wet1, raw50_l1[ki] / vp1, 0.0) * m_part_ug
            c2 = np.where(self.aq_ok_50, raw50_l2[ki] / self.vpore_m2_50, 0.0) * m_part_ug
            c3 = np.where(self.aq_ok_50, raw50_l3[ki] / self.vpore_m3_50, 0.0) * m_part_ug
            conc50_l1[ki], conc50_l2[ki], conc50_l3[ki] = c1, c2, c3
            conc50_max[ki] = np.maximum(c1, np.maximum(c2, c3))

        # Native 25 m 2026 Q4 max(M8a-L1, L2, L3) map
        raw_dz1_25 = h_wt_4_np[3] - self.ctx["botm"][4]
        wet1_25 = (raw_dz1_25 >= 3.0) & self.aq_ok_25
        dz1_25 = np.clip(raw_dz1_25, 3.0, 30.0).astype(np.float32)
        c25_l1 = np.where(wet1_25, raw25_2026_max_parts[0] / (CELL_AREA * dz1_25 * self.ne_m1_25), 0.0) * m_part_ug
        c25_l2 = np.where(self.aq_ok_25, raw25_2026_max_parts[1] / (CELL_AREA * self.dz_m2_25 * self.ne_m2_25), 0.0) * m_part_ug
        c25_l3 = np.where(self.aq_ok_25, raw25_2026_max_parts[2] / (CELL_AREA * self.dz_m3_25 * self.ne_m3_25), 0.0) * m_part_ug
        conc25_2026_max = np.maximum(c25_l1, np.maximum(c25_l2, c25_l3)).astype(np.float32)

        # Cross-section ppt (2026 Q4 & 2036 Q4)
        xsec_ppt = (xsec_raw / self.xsec_vpore_bin) * m_part_ug

        # Extract 11 JAC well concentrations
        jac_wells_out = []
        for wi, wm in enumerate(self.well_meta):
            sl = wm["screen_layer"]
            arr = well_raw_l1[:, wi] if sl == 1 else (well_raw_l2[:, wi] if sl == 2 else well_raw_l3[:, wi])
            jac_wells_out.append({
                "well_id": wm["well_id"],
                "role": wm["role"],
                "layer": f"L{sl}",
                "observed_pfas": wm["observed_pfas"],
                "ppt_2020": round(float(arr[0] * m_part_ug), 2),
                "ppt_2025": round(float(arr[2] * m_part_ug), 2),
                "ppt_2026": round(float(arr[3] * m_part_ug), 2),
                "ppt_2036": round(float(arr[4] * m_part_ug), 2),
            })

        # Sentinel corridor metrics (1 km x 1 km box max & mean, plus 250 m radius max)
        sentinels_out = self._extract_sentinels(conc50_max[3], conc50_max[4], conc50_l1[3], conc50_l2[3], conc50_l3[3])

        # River capture & West Bank metrics at 2026 Q4 (ki=3) and 2036 Q4 (ki=4)
        def pack_period_metrics(ki: int) -> dict[str, Any]:
            c = conc50_max[ki]
            wb = c[self.west_bank_mask_50]
            wb_l1 = conc50_l1[ki][self.west_bank_mask_50]
            wb_l2 = conc50_l2[ki][self.west_bank_mask_50]
            wb_l3 = conc50_l3[ki][self.west_bank_mask_50]
            cell_km2 = (DX_50 * DX_50) / 1e6
            riv_by_g = {
                RIV_GROUPS[g]["name"]: round(100.0 * float(key_riv_grp[ki, g]), 3)
                for g in range(1, 10)
            }
            return {
                "riv_cap_pct": riv_by_g,
                "total_riv_cap_pct": round(100.0 * float(key_state_fracs[ki, 3]), 3),
                "state_pct": {
                    "mobile": round(100.0 * float(key_state_fracs[ki, 0]), 2),
                    "immobile": round(100.0 * float(key_state_fracs[ki, 1]), 2),
                    "vadose_awi": round(100.0 * float(key_state_fracs[ki, 2]), 2),
                    "river_captured": round(100.0 * float(key_state_fracs[ki, 3]), 2),
                    "perimeter_outflow": round(100.0 * float(key_state_fracs[ki, 4]), 2),
                },
                "domain_max_ppt": round(float(c.max()), 2),
                "domain_area_ge4_km2": round(float((c >= 4.0).sum()) * cell_km2, 3),
                "domain_area_ge10_km2": round(float((c >= 10.0).sum()) * cell_km2, 3),
                "west_bank_max_ppt": round(float(wb.max()) if wb.size else 0.0, 2),
                "west_bank_max_l1_ppt": round(float(wb_l1.max()) if wb_l1.size else 0.0, 2),
                "west_bank_max_l2_ppt": round(float(wb_l2.max()) if wb_l2.size else 0.0, 2),
                "west_bank_max_l3_ppt": round(float(wb_l3.max()) if wb_l3.size else 0.0, 2),
                "west_bank_area_ge4_km2": round(float((wb >= 4.0).sum()) * cell_km2, 3),
                "west_bank_area_ge10_km2": round(float((wb >= 10.0).sum()) * cell_km2, 3),
            }

        m26 = pack_period_metrics(3)
        m36 = pack_period_metrics(4)
        # Native 25 m West Bank peak for transparency
        XX25, YY25 = np.meshgrid(self.ctx["xc"], self.ctx["yc"])
        wb25_mask = self.aq_ok_25 & (XX25 < self.ctx["snake_west_edge_row"][:, None]) & (YY25 <= 4829000.0)
        m26["west_bank_max_ppt_25m_native"] = round(float(conc25_2026_max[wb25_mask].max()), 2)

        el_s = round(time.perf_counter() - t0, 2)
        print(
            f"  [TRANSPORT {scen['id']}] {el_s:.1f}s | M_part={m_part_ug:.1f} ug ({total_pfos_kg:.2f} kg) | "
            f"2026 RivCap={m26['total_riv_cap_pct']:.1f}% (SnakeU={m26['riv_cap_pct']['snake_upper']:.1f}%, SprCk={m26['riv_cap_pct']['spring_creek']:.1f}%) | "
            f"2026 WB max={m26['west_bank_max_ppt']:.1f} ppt (L1:{m26['west_bank_max_l1_ppt']:.1f}, L2:{m26['west_bank_max_l2_ppt']:.1f}, L3:{m26['west_bank_max_l3_ppt']:.1f}) | "
            f"WB>=4: {m26['west_bank_area_ge4_km2']:.3f} km2 | Crossed: {cross_snapshot_2026['pct_of_emitted']:.1f}% (med depth {cross_snapshot_2026['median_depth_m']:.1f} m)"
        )

        # Clean GPU scratch
        del vel_4, vmag_4, z_mid_4, q_riv_flat_4, px, py, pz, state, dist_m, cap_riv_group
        torch.cuda.empty_cache()

        return {
            "transport_wall_s": el_s,
            "m_part_ug": round(m_part_ug, 2),
            "implied_pfos_kg": round(total_pfos_kg, 2),
            "metrics_2026_q4": m26,
            "metrics_2036_q4": m36,
            "crossing_depth_2026_q4": cross_snapshot_2026,
            "crossing_depth_2036_q4": cross_snapshot_2036,
            "jac_wells_11": jac_wells_out,
            "sentinel_corridors": sentinels_out,
            # Arrays for plotting (not serialized into JSON)
            "_conc50_2026": conc50_max[3],
            "_conc50_2036": conc50_max[4],
            "_conc25_2026": conc25_2026_max,
            "_xsec_ppt_2026": xsec_ppt[0],
            "_xsec_ppt_2036": xsec_ppt[1],
        }

    @staticmethod
    def _summarize_crossings(depths_m: np.ndarray, n_emitted: int, n_net_uncaptured: int = 0) -> dict[str, Any]:
        n_c = int(len(depths_m))
        pct_em = 100.0 * n_c / max(n_emitted, 1)
        pct_net = 100.0 * n_net_uncaptured / max(n_emitted, 1)
        if n_c == 0:
            return {
                "n_crossed": 0, "pct_of_emitted": 0.0,
                "n_net_uncaptured": 0, "pct_net_uncaptured": 0.0,
                "median_depth_m": 0.0, "p10_depth_m": 0.0, "p90_depth_m": 0.0,
                "hist_pct_of_crossers": {"0_10m": 0.0, "10_25m": 0.0, "25_50m": 0.0, "gt_50m": 0.0},
                "hist_pct_of_emitted": {"0_10m": 0.0, "10_25m": 0.0, "25_50m": 0.0, "gt_50m": 0.0},
            }
        b1 = int((depths_m < 10.0).sum())
        b2 = int(((depths_m >= 10.0) & (depths_m < 25.0)).sum())
        b3 = int(((depths_m >= 25.0) & (depths_m < 50.0)).sum())
        b4 = int((depths_m >= 50.0).sum())
        return {
            "n_crossed": n_c,
            "pct_of_emitted": round(pct_em, 3),
            "n_net_uncaptured": int(n_net_uncaptured),
            "pct_net_uncaptured": round(pct_net, 3),
            "median_depth_m": round(float(np.median(depths_m)), 2),
            "p10_depth_m": round(float(np.percentile(depths_m, 10)), 2),
            "p90_depth_m": round(float(np.percentile(depths_m, 90)), 2),
            "hist_pct_of_crossers": {
                "0_10m": round(100.0 * b1 / n_c, 2),
                "10_25m": round(100.0 * b2 / n_c, 2),
                "25_50m": round(100.0 * b3 / n_c, 2),
                "gt_50m": round(100.0 * b4 / n_c, 2),
            },
            "hist_pct_of_emitted": {
                "0_10m": round(100.0 * b1 / max(n_emitted, 1), 3),
                "10_25m": round(100.0 * b2 / max(n_emitted, 1), 3),
                "25_50m": round(100.0 * b3 / max(n_emitted, 1), 3),
                "gt_50m": round(100.0 * b4 / max(n_emitted, 1), 3),
            },
        }

    def _extract_sentinels(
        self,
        c26: np.ndarray,
        c36: np.ndarray,
        c26_l1: np.ndarray,
        c26_l2: np.ndarray,
        c26_l3: np.ndarray,
    ) -> list[dict[str, Any]]:
        XX50, YY50 = np.meshgrid(self.xc_50, self.yc_50)
        tr = self.ctx["to_utm"]
        out = []
        for s in SENTINEL_CORRIDORS:
            sx, sy = tr.transform(s["lon"], s["lat"])
            m1km = (np.abs(XX50 - sx) <= 500.0) & (np.abs(YY50 - sy) <= 500.0) & self.aq_ok_50
            m250 = ((XX50 - sx) ** 2 + (YY50 - sy) ** 2 <= 250.0 ** 2) & self.aq_ok_50
            out.append({
                "id": s["id"],
                "name": s["name"],
                "bank": s["bank"],
                "lat": s["lat"],
                "lon": s["lon"],
                "utm_x": round(sx, 1),
                "utm_y": round(sy, 1),
                "max_1km_2026_ppt": round(float(c26[m1km].max()) if m1km.any() else 0.0, 2),
                "mean_1km_2026_ppt": round(float(c26[m1km].mean()) if m1km.any() else 0.0, 2),
                "max_250m_2026_ppt": round(float(c26[m250].max()) if m250.any() else 0.0, 2),
                "l1_max_1km_2026_ppt": round(float(c26_l1[m1km].max()) if m1km.any() else 0.0, 2),
                "l2_max_1km_2026_ppt": round(float(c26_l2[m1km].max()) if m1km.any() else 0.0, 2),
                "l3_max_1km_2026_ppt": round(float(c26_l3[m1km].max()) if m1km.any() else 0.0, 2),
                "max_1km_2036_ppt": round(float(c36[m1km].max()) if m1km.any() else 0.0, 2),
            })
        return out


# -----------------------------------------------------------------------------
# Apples-to-Apples M8a (100 m) Reference Extractor
# -----------------------------------------------------------------------------
def extract_m8a_baseline(ctx: dict[str, Any], engine: NestedPFASTransport25m) -> dict[str, Any]:
    """Extract M8a (100 m) deterministic & ensemble baseline metrics on the exact same nested 50 m domain."""
    pf = np.load(PFAS_M8A_NPZ)
    m8a_json = json.loads(M8A_PFAS_JSON.read_text(encoding="utf-8"))
    ens_json = json.loads(ENSEMBLE_SUMMARY_JSON.read_text(encoding="utf-8"))
    diag_fix = ens_json["pfas_bugfix_diagnostic_m8a"]["fixed_124568"]
    ens_pfas = ens_json["pfas_ensemble_2026"]

    xc_m = pf["xc_50"]
    yc_m = pf["yc_50"]
    # Exact slice of M8a 50 m grid matching nested box [511500, 523500] x [4814500, 4834500]
    # Note M8a 50 m covers Y=[4798000, 4832000] (so north of 4832000 is outside M8a 50 m, where plume=0)
    c26_nest = np.zeros((NY_50, NX_50), dtype=np.float32)
    c36_nest = np.zeros((NY_50, NX_50), dtype=np.float32)
    c26_l1 = np.zeros((NY_50, NX_50), dtype=np.float32)
    c26_l2 = np.zeros((NY_50, NX_50), dtype=np.float32)
    c26_l3 = np.zeros((NY_50, NX_50), dtype=np.float32)

    for r_n, yn in enumerate(engine.yc_50):
        rm = int(round((yc_m[0] - yn) / 50.0))
        if 0 <= rm < len(yc_m):
            c0 = int(round((engine.xc_50[0] - xc_m[0]) / 50.0))
            c1 = c0 + NX_50
            c26_nest[r_n] = pf["conc_l1_l2_l3_max_ppt"][191, rm, c0:c1].astype(np.float32)
            c36_nest[r_n] = pf["conc_l1_l2_l3_max_ppt"][231, rm, c0:c1].astype(np.float32)
            c26_l1[r_n] = pf["conc_l1_ppt"][191, rm, c0:c1].astype(np.float32)
            c26_l2[r_n] = pf["conc_l2_ppt"][191, rm, c0:c1].astype(np.float32)
            c26_l3[r_n] = pf["conc_l3_ppt"][191, rm, c0:c1].astype(np.float32)

    cell_km2 = (DX_50 * DX_50) / 1e6
    wb = engine.west_bank_mask_50
    sentinels = engine._extract_sentinels(c26_nest, c36_nest, c26_l1, c26_l2, c26_l3)

    # 11 JAC wells from M8a gpu_pfas_3d.json
    jac_m8a = []
    for w in m8a_json["well_verification_11"]:
        jac_m8a.append({
            "well_id": w["well_id"], "role": w["role"], "layer": w["layer"],
            "observed_pfas": w["observed_ppt"],
            "ppt_2020": w["gpu_2020_ppt"], "ppt_2025": w["gpu_2025_ppt"], "ppt_2036": w["gpu_2036_ppt"],
        })

    q26_m8a = m8a_json["quarterly_summary"][191]
    q36_m8a = m8a_json["quarterly_summary"][231]
    riv36_m8a = m8a_json["model_info"]["river_capture_2036_pct_by_reach"]

    return {
        "label": "M8a Reference (100 m, 6-layer, Kh/Kv=9)",
        "m_part_ug": m8a_json["model_info"]["m_part_ug"],
        "implied_pfos_kg": m8a_json["model_info"]["implied_cumulative_pfos_kg"],
        "metrics_2026_q4": {
            "riv_cap_pct": diag_fix["riv_cap_pct"],
            "total_riv_cap_pct": round(float(q26_m8a["pct_river_captured"]), 2),
            "west_bank_max_ppt": round(float(c26_nest[wb].max()), 2),
            "west_bank_max_l1_ppt": round(float(c26_l1[wb].max()), 2),
            "west_bank_max_l2_ppt": round(float(c26_l2[wb].max()), 2),
            "west_bank_max_l3_ppt": round(float(c26_l3[wb].max()), 2),
            "west_bank_area_ge4_km2": round(float((c26_nest[wb] >= 4.0).sum()) * cell_km2, 3),
            "west_bank_area_ge10_km2": round(float((c26_nest[wb] >= 10.0).sum()) * cell_km2, 3),
            "ensemble_p50_wb_max_ppt": ens_pfas["west_bank_max_ppt_p10_p50_p90"][1],
            "ensemble_p_wb_ge4": ens_pfas["p_west_bank_ge_4ppt"],
        },
        "metrics_2036_q4": {
            "riv_cap_pct": riv36_m8a,
            "total_riv_cap_pct": round(float(q36_m8a["pct_river_captured"]), 2),
            "west_bank_max_ppt": round(float(c36_nest[wb].max()), 2),
            "west_bank_area_ge4_km2": round(float((c36_nest[wb] >= 4.0).sum()) * cell_km2, 3),
            "west_bank_area_ge10_km2": round(float((c36_nest[wb] >= 10.0).sum()) * cell_km2, 3),
        },
        "jac_wells_11": jac_m8a,
        "sentinel_corridors": sentinels,
        "_conc50_2026": c26_nest,
        "_conc50_2036": c36_nest,
    }


# -----------------------------------------------------------------------------
# Tufte Warm-Paper Visualization Suite (3 Crisp Figures, Zero Emojis)
# -----------------------------------------------------------------------------
def _tufte_style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _plume_cmap() -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list(
        "tufte_pfas",
        ["#f7f6f2", "#e9dfb6", "#d8a855", "#c86d3b", "#a84a28", "#6d2218"],
    )
    return cmap.with_extremes(under=(0, 0, 0, 0))


def render_figures(
    ctx: dict[str, Any],
    engine: NestedPFASTransport25m,
    m8a_ref: dict[str, Any],
    scen_results: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
    })
    cmap = _plume_cmap()
    riv = ctx["riv_cells"]
    riv_x = ctx["xc"][riv[:, 1].astype(int)] / 1e3
    riv_y = ctx["yc"][riv[:, 0].astype(int)] / 1e3
    riv_g = riv[:, 2].astype(int)
    snk_m = (riv_g == 1) | (riv_g == 2)
    spr_m = (riv_g == 8)
    oth_m = (riv_g == 3) | (riv_g == 4) | (riv_g == 5) | (riv_g == 6)

    # =========================================================================
    # FIGURE 1: 4-Panel 2026 Q4 Plume Map Comparison (M8a 100m vs A, B, C 25m)
    # =========================================================================
    fig, axes = plt.subplots(1, 4, figsize=(19.5, 7.6), dpi=170, constrained_layout=True)
    fig.patch.set_facecolor(PAPER)
    extent = [X_MIN / 1e3, X_MAX / 1e3, Y_MIN / 1e3, Y_MAX / 1e3]
    XX50, YY50 = np.meshgrid(engine.xc_50 / 1e3, engine.yc_50 / 1e3)
    panels = [
        ("M8a 100 m (6-Layer)", m8a_ref["_conc50_2026"], m8a_ref["metrics_2026_q4"]),
        ("Scenario A: 25 m Base\n(Kh/Kv=9, 1.0x bed C)", scen_results[0]["transport"]["_conc50_2026"], scen_results[0]["transport"]["metrics_2026_q4"]),
        ("Scenario B: 25 m High-Capture\n(Kh/Kv=4, 3.0x bed C)", scen_results[1]["transport"]["_conc50_2026"], scen_results[1]["transport"]["metrics_2026_q4"]),
        ("Scenario C: 25 m Clogged/Aniso\n(Kh/Kv=20, 0.33x bed C)", scen_results[2]["transport"]["_conc50_2026"], scen_results[2]["transport"]["metrics_2026_q4"]),
    ]
    im = None
    for idx_p, (ax, (title, cgrid, met)) in enumerate(zip(axes, panels)):
        _tufte_style_ax(ax)
        ax.set_facecolor("#efede6")
        # Buttes
        ax.contourf(ctx["xc"] / 1e3, ctx["yc"] / 1e3, ctx["butte"].astype(float), levels=[0.5, 1.5], colors=["#d7d1c4"], alpha=0.9, zorder=1)
        ax.contour(ctx["xc"] / 1e3, ctx["yc"] / 1e3, ctx["butte"].astype(float), levels=[0.5], colors=["#8e8679"], linewidths=0.6, zorder=2)

        # Plume heatmap
        plot_c = np.where(cgrid >= 0.5, cgrid, np.nan)
        im = ax.imshow(plot_c, origin="upper", extent=extent, cmap=cmap, norm=LogNorm(vmin=0.5, vmax=200.0), alpha=0.90, zorder=3, interpolation="nearest")
        if cgrid.max() >= 4.0:
            ax.contour(XX50, YY50, cgrid, levels=[4.0], colors=["#1f2428"], linewidths=1.1, zorder=4)
        if cgrid.max() >= 10.0:
            ax.contour(XX50, YY50, cgrid, levels=[10.0], colors=["#fdfcf9"], linewidths=0.9, linestyles="--", zorder=4)

        # 25 m braided Snake River & Spring Creek channels
        ax.scatter(riv_x[oth_m], riv_y[oth_m], s=0.35, c="#6c96b0", alpha=0.55, linewidths=0, zorder=5)
        ax.scatter(riv_x[spr_m], riv_y[spr_m], s=0.65, c=MOSS_COL, alpha=0.80, linewidths=0, zorder=5)
        ax.scatter(riv_x[snk_m], riv_y[snk_m], s=0.55, c=RIVER_COL, alpha=0.85, linewidths=0, zorder=5)

        # Cross-section transect line
        ax.plot(
            [XSEC_START_UTM[0] / 1e3, XSEC_END_UTM[0] / 1e3],
            [XSEC_START_UTM[1] / 1e3, XSEC_END_UTM[1] / 1e3],
            color=INK, linewidth=1.1, linestyle=":", zorder=6,
        )
        if idx_p == 0:
            ax.text(XSEC_START_UTM[0] / 1e3 + 0.15, XSEC_START_UTM[1] / 1e3 + 0.25, "A (JAC)", fontsize=7.5, fontweight="bold", color=INK, zorder=7)
            ax.text(XSEC_END_UTM[0] / 1e3 - 0.7, XSEC_END_UTM[1] / 1e3 - 0.55, "A' (John Dodge)", fontsize=7.5, fontweight="bold", color=INK, zorder=7)

        # Sentinel markers
        for s in m8a_ref["sentinel_corridors"]:
            ax.scatter(s["utm_x"] / 1e3, s["utm_y"] / 1e3, s=16, c=SURFACE, edgecolors=INK, linewidths=0.7, zorder=7)
            if idx_p == 0:
                short_n = s["name"].replace(" Rd", "").replace(" Ln", "").replace(" Pl", "")
                off_x = -2.3 if "Bank" in s["bank"] and s["id"] != "moulton_loop" else 0.2
                ax.text(s["utm_x"] / 1e3 + off_x, s["utm_y"] / 1e3 + 0.18, short_n, fontsize=6.5, color=INK, zorder=8)

        ax.set_xlim(X_MIN / 1e3, X_MAX / 1e3)
        ax.set_ylim(Y_MIN / 1e3, Y_MAX / 1e3)
        ax.set_aspect("equal")
        ax.set_title(
            f"{title}\nWB max: {met['west_bank_max_ppt']:.1f} ppt | WB >=4: {met['west_bank_area_ge4_km2']:.2f} km2\n"
            f"Riv cap: {met['total_riv_cap_pct']:.1f}% (SnakeU {met['riv_cap_pct'].get('snake_upper',0):.1f}%)",
            fontsize=9.2, fontweight="bold", pad=7,
        )
        ax.set_xlabel("UTM 12N Easting (km)", fontsize=8.5)
        if idx_p == 0:
            ax.set_ylabel("UTM 12N Northing (km)", fontsize=8.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.04, pad=0.03, aspect=55)
    cbar.set_label("2026 Q4 Modeled PFAS Concentration max(L1, L2, L3) [ppt = ng/L] | Solid contour: 4 ppt EPA MCL | Dashed: 10 ppt | Blue: 25 m braided Snake River | Green: Spring Creek", fontsize=9.0, color=INK)
    cbar.ax.tick_params(colors=INK, labelsize=8.5)
    fig.suptitle(
        "25 m 10-Layer Nested River-Crossing Test: 2026 Q4 Plume Footprint (M8a 100 m vs Three 25 m Scenarios)",
        fontsize=12.5, fontweight="bold", color=INK,
    )
    fig.savefig(OUT_DIR / "fig1_25m_plume_comparison.png", dpi=170, facecolor=PAPER)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Vertical Cross-Section JAC -> Snake River -> West Bank (John Dodge)
    # =========================================================================
    s_centers = (np.arange(XSEC_NS, dtype=np.float64) + 0.5) * engine.xsec_ds
    z_centers = XSEC_Z_MIN + (np.arange(XSEC_NZ, dtype=np.float64) + 0.5) * engine.xsec_dz
    xs_utm = XSEC_START_UTM[0] + s_centers * engine.xsec_ux
    ys_utm = XSEC_START_UTM[1] + s_centers * engine.xsec_uy
    cs_i = np.clip(np.round((xs_utm - ctx["xc"][0]) / DELR).astype(np.int64), 0, NX - 1)
    rs_i = np.clip(np.round((ctx["yc"][0] - ys_utm) / DELC).astype(np.int64), 0, NY - 1)

    top_xs = ctx["top"][rs_i, cs_i]
    botm_xs = ctx["botm"][:, rs_i, cs_i]  # (10, XSEC_NS)
    # Locate braided Snake River along transect
    riv_snk_2d = np.zeros((NY, NX), dtype=bool)
    riv_snk_2d[riv[snk_m, 0].astype(int), riv[snk_m, 1].astype(int)] = True
    snk_on_xs = riv_snk_2d[rs_i, cs_i]
    snk_s_km = s_centers[snk_on_xs] / 1e3

    fig, axes = plt.subplots(3, 1, figsize=(15.5, 11.5), dpi=170, sharex=True, constrained_layout=True)
    fig.patch.set_facecolor(PAPER)
    xs_ext = [0.0, engine.xsec_len / 1e3, XSEC_Z_MIN, XSEC_Z_MAX]

    for ax, sr in zip(axes, scen_results):
        _tufte_style_ax(ax)
        sc = sr["scenario"]
        tr_r = sr["transport"]
        fl_r = sr["flow"]
        xppt = tr_r["_xsec_ppt_2026"]  # (XSEC_NZ, XSEC_NS)

        # Air above topography
        ax.fill_between(s_centers / 1e3, top_xs, XSEC_Z_MAX, color=PAPER, zorder=4)
        # Stratigraphic horizon lines (L0..L4 thin dashed, M8a-L1/L2/L3 base solid)
        for k_sub in (0, 1, 2, 3):
            ax.plot(s_centers / 1e3, botm_xs[k_sub], color="#b9b1a0", linewidth=0.45, linestyle=":", zorder=3)
        ax.plot(s_centers / 1e3, botm_xs[4], color=INK, linewidth=0.9, linestyle="--", zorder=4, label="M8a-L1 base (L4 bot)")
        ax.plot(s_centers / 1e3, botm_xs[6], color=INK, linewidth=0.9, linestyle="-.", zorder=4, label="M8a-L2 base (L6 bot)")
        ax.plot(s_centers / 1e3, botm_xs[7], color=MUTED, linewidth=0.8, linestyle="-", zorder=4, label="M8a-L3 base (L7 bot)")

        # Water table & topography
        hwt_xs = fl_r["h_wt_ss_np"][rs_i, cs_i]
        ax.plot(s_centers / 1e3, top_xs, color=INK, linewidth=1.3, zorder=6)
        ax.plot(s_centers / 1e3, hwt_xs, color=RIVER_COL, linewidth=1.2, linestyle="-", zorder=6)

        # Plume cross-section heatmap
        xp_plot = np.where(xppt >= 0.5, xppt, np.nan)
        im2 = ax.imshow(xp_plot, origin="lower", extent=xs_ext, aspect="auto", cmap=cmap, norm=LogNorm(vmin=0.5, vmax=150.0), alpha=0.92, zorder=2, interpolation="bilinear")
        if xppt.max() >= 4.0:
            ax.contour(s_centers / 1e3, z_centers, xppt, levels=[4.0], colors=[INK], linewidths=1.0, zorder=5)

        # 2D velocity quiver (projected onto transect s and amplified vertical z)
        s_step = 11
        for k_q in (0, 2, 4, 5, 6, 7):
            qx_k = fl_r["qx_ss_np"][k_q, rs_i[::s_step], cs_i[::s_step]]
            qy_k = fl_r["qy_ss_np"][k_q, rs_i[::s_step], cs_i[::s_step]]
            qz_k = fl_r["qz_ss_np"][k_q, rs_i[::s_step], cs_i[::s_step]]
            vs = qx_k * engine.xsec_ux + qy_k * engine.xsec_uy
            z_q = 0.5 * (ctx["upper"][k_q, rs_i[::s_step], cs_i[::s_step]] + ctx["botm"][k_q, rs_i[::s_step], cs_i[::s_step]])
            # Only draw saturated arrows
            wet_q = z_q < hwt_xs[::s_step]
            if wet_q.any():
                # Normalize arrows for clean directional visual (exaggerating vertical to match aspect ratio)
                vz_vis = qz_k * 18.0
                mag = np.hypot(vs, vz_vis) + 1e-9
                ax.quiver(
                    s_centers[::s_step][wet_q] / 1e3, z_q[wet_q],
                    (vs / mag)[wet_q], (vz_vis / mag)[wet_q],
                    color="#1f2428", alpha=0.42, scale=42, width=0.0018, headwidth=3.2, zorder=5,
                )

        # Highlight braided Snake River channel on surface
        if len(snk_s_km):
            ax.axvspan(float(snk_s_km.min()), float(snk_s_km.max()), color=RIVER_COL, alpha=0.14, zorder=1)
            ax.scatter(snk_s_km, top_xs[snk_on_xs] + 1.0, s=14, c=RIVER_COL, marker="v", zorder=7)

        # Landmark annotations on top panel
        if sc["id"] == "25m_base":
            for lm_name, lm_x, lm_y in [
                ("JAC Apron", 521185, 4827869),
                ("Moulton Loop", 519002, 4826497),
                ("Zone-7 Bluff", 518350, 4824950),
                ("Snake Braids", float(xs_utm[snk_on_xs].mean()) if snk_on_xs.any() else 516600, 4822800),
                ("W John Dodge Rd", 515001, 4821500),
            ]:
                s_lm = ((lm_x - XSEC_START_UTM[0]) * engine.xsec_ux + (lm_y - XSEC_START_UTM[1]) * engine.xsec_uy) / 1e3
                if 0.1 < s_lm < engine.xsec_len / 1e3 - 0.1:
                    idx_lm = int(np.argmin(np.abs(s_centers / 1e3 - s_lm)))
                    ax.text(s_lm, min(top_xs[idx_lm] + 6.0, XSEC_Z_MAX - 8.0), lm_name, ha="center", fontsize=8.5, fontweight="bold", color=INK, zorder=8)

        cd = tr_r["crossing_depth_2026_q4"]
        m26 = tr_r["metrics_2026_q4"]
        ax.set_ylim(XSEC_Z_MIN, XSEC_Z_MAX)
        ax.set_ylabel("Elevation (m NAVD88)", fontsize=9.0)
        ax.set_title(
            f"{sc['label']}  |  2026 SnakeU Capture: {m26['riv_cap_pct']['snake_upper']:.1f}%  |  "
            f"Crossers: {cd['pct_of_emitted']:.1f}% of emitted (median {cd['median_depth_m']:.1f} m below riverbed)  |  "
            f"WB max: {m26['west_bank_max_ppt']:.1f} ppt",
            fontsize=9.5, fontweight="bold", loc="left", pad=6,
        )

    axes[-1].set_xlabel("Distance along NE -> SW Transect A (JAC Apron) to A' (West Bank / W John Dodge Rd) [km]", fontsize=9.5)
    cbar2 = fig.colorbar(im2, ax=axes.ravel().tolist(), orientation="vertical", fraction=0.022, pad=0.015)
    cbar2.set_label("2026 Q4 Swath PFAS Concentration (+/-350 m) [ppt = ng/L]", fontsize=9.0, color=INK)
    cbar2.ax.tick_params(colors=INK, labelsize=8.5)
    fig.suptitle(
        "Vertical Cross-Section A-A': Does the JAC PFAS Plume Upwell into Braided Snake River Channels or Dive Beneath Them?",
        fontsize=12.5, fontweight="bold", color=INK,
    )
    fig.savefig(OUT_DIR / "fig2_cross_section_underflow.png", dpi=170, facecolor=PAPER)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: River Capture Breakdown, West Bank Risk & Crossing Depth Histogram
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), dpi=170, constrained_layout=True)
    fig.patch.set_facecolor(PAPER)

    # Panel A: River Capture Breakdown (2026 Q4)
    ax0 = axes[0]
    _tufte_style_ax(ax0)
    labels_4 = ["M8a\n100 m", "A: 25m\nBase", "B: 25m\nHigh-Cap", "C: 25m\nClogged"]
    su_vals = [m8a_ref["metrics_2026_q4"]["riv_cap_pct"]["snake_upper"]] + [sr["transport"]["metrics_2026_q4"]["riv_cap_pct"]["snake_upper"] for sr in scen_results]
    sl_vals = [m8a_ref["metrics_2026_q4"]["riv_cap_pct"]["snake_lower"]] + [sr["transport"]["metrics_2026_q4"]["riv_cap_pct"]["snake_lower"] for sr in scen_results]
    sc_vals = [m8a_ref["metrics_2026_q4"]["riv_cap_pct"]["spring_creek"]] + [sr["transport"]["metrics_2026_q4"]["riv_cap_pct"]["spring_creek"] for sr in scen_results]
    ot_vals = [
        m8a_ref["metrics_2026_q4"]["total_riv_cap_pct"] - (su_vals[0] + sl_vals[0] + sc_vals[0])
    ] + [
        sr["transport"]["metrics_2026_q4"]["total_riv_cap_pct"] - (su_vals[i + 1] + sl_vals[i + 1] + sc_vals[i + 1])
        for i, sr in enumerate(scen_results)
    ]
    x_pos = np.arange(4)
    ax0.bar(x_pos, su_vals, width=0.56, color=RIVER_COL, label="Snake Upper (gid=1)")
    ax0.bar(x_pos, sl_vals, width=0.56, bottom=su_vals, color="#6d99b4", label="Snake Lower (gid=2)")
    b2 = np.array(su_vals) + np.array(sl_vals)
    ax0.bar(x_pos, sc_vals, width=0.56, bottom=b2, color=MOSS_COL, label="Spring Creek (gid=8)")
    b3 = b2 + np.array(sc_vals)
    ax0.bar(x_pos, np.maximum(ot_vals, 0.0), width=0.56, bottom=b3, color=AMBER_COL, label="Other Gaining Tribs")
    for i in range(4):
        tot = su_vals[i] + sl_vals[i] + sc_vals[i] + max(ot_vals[i], 0.0)
        ax0.text(x_pos[i], tot + 1.5, f"{tot:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=INK)
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(labels_4)
    ax0.set_ylim(0, 100)
    ax0.set_ylabel("Captured Particles (% of Emitted, 2026 Q4)")
    ax0.set_title("A. River Capture Breakdown (2026 Q4)", fontweight="bold", fontsize=10.0)
    ax0.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel B: West Bank Peak ppt & Area >= 4 ppt (2026 Q4)
    ax1 = axes[1]
    _tufte_style_ax(ax1)
    wb_max = [m8a_ref["metrics_2026_q4"]["west_bank_max_ppt"]] + [sr["transport"]["metrics_2026_q4"]["west_bank_max_ppt"] for sr in scen_results]
    wb_a4 = [m8a_ref["metrics_2026_q4"]["west_bank_area_ge4_km2"]] + [sr["transport"]["metrics_2026_q4"]["west_bank_area_ge4_km2"] for sr in scen_results]
    cols_b = [MUTED, RIVER_COL, MOSS_COL, TERRA_COL]
    bars = ax1.bar(x_pos - 0.16, wb_max, width=0.32, color=cols_b, alpha=0.92, label="WB Peak (ppt)")
    ax1.axhline(4.0, color=TERRA_COL, linestyle="--", linewidth=1.0, label="EPA 4 ppt MCL")
    for i, v in enumerate(wb_max):
        ax1.text(x_pos[i] - 0.16, v + max(wb_max) * 0.02 + 0.8, f"{v:.1f}", ha="center", fontsize=8.2, fontweight="bold", color=INK)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_4)
    ax1.set_ylabel("West Bank 2026 Q4 Peak PFAS (ppt)")
    ax1.set_ylim(0, max(max(wb_max) * 1.25, 15.0))
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(AMBER_COL)
    ax1_r.bar(x_pos + 0.18, wb_a4, width=0.28, color=AMBER_COL, alpha=0.55, edgecolor=AMBER_COL, linewidth=0.8, label="Area >=4 ppt (km2)")
    for i, v in enumerate(wb_a4):
        ax1_r.text(x_pos[i] + 0.18, v + max(max(wb_a4) * 0.03, 0.1), f"{v:.2f}", ha="center", fontsize=7.8, color=AMBER_COL, fontweight="bold")
    ax1_r.set_ylabel("West Bank Area >= 4 ppt (km2)", color=AMBER_COL)
    ax1_r.tick_params(axis="y", colors=AMBER_COL, labelsize=8.5)
    ax1_r.set_ylim(0, max(max(wb_a4) * 1.35, 1.0))
    ax1.set_title("B. West Bank Peak ppt & Area >= 4 ppt (2026 Q4)", fontweight="bold", fontsize=10.0)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")

    # Panel C: Depth-Below-Riverbed Histogram of Snake-Crossing Particles (2026 Q4)
    ax2 = axes[2]
    _tufte_style_ax(ax2)
    bins_lbl = ["0-10 m", "10-25 m", "25-50 m", ">50 m"]
    bins_key = ["0_10m", "10_25m", "25_50m", "gt_50m"]
    xb = np.arange(4)
    bw = 0.25
    for si, sr in enumerate(scen_results):
        sc = sr["scenario"]
        h_em = sr["transport"]["crossing_depth_2026_q4"]["hist_pct_of_emitted"]
        vals = [h_em[k] for k in bins_key]
        ax2.bar(xb + (si - 1) * bw, vals, width=bw, color=sc["color"], alpha=0.9, label=f"{sc['short']} (tot {sr['transport']['crossing_depth_2026_q4']['pct_of_emitted']:.1f}%)")
        for bi, v in enumerate(vals):
            if v >= 0.3:
                ax2.text(xb[bi] + (si - 1) * bw, v + 0.4, f"{v:.1f}%", ha="center", fontsize=7.0, color=INK, rotation=0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bins_lbl)
    ax2.set_xlabel("Depth Below Snake River Bed (rbot) at Crossing")
    ax2.set_ylabel("Crossing Particles (% of All Emitted, 2026 Q4)")
    ax2.set_title("C. Depth Profile of Snake-Crossing Particles", fontweight="bold", fontsize=10.0)
    ax2.legend(frameon=False, fontsize=7.6, loc="upper right")

    fig.suptitle(
        "River Interception Efficiency, West Bank Crossing Magnitude, and Sub-Channel Depth Profile (1979-2026)",
        fontsize=12.2, fontweight="bold", color=INK,
    )
    fig.savefig(OUT_DIR / "fig3_river_capture_and_depth_hist.png", dpi=170, facecolor=PAPER)
    plt.close(fig)
    print("[FIGS] Saved fig1_25m_plume_comparison.png, fig2_cross_section_underflow.png, fig3_river_capture_and_depth_hist.png")


# -----------------------------------------------------------------------------
# Tufte Warm-Paper HTML Report (http://homegpu:8141/airport_25m/)
# -----------------------------------------------------------------------------
def render_html_report(summary: dict[str, Any]) -> None:
    esc = html.escape
    m8a = summary["m8a_reference_100m"]
    scens = summary["scenarios"]
    sA, sB, sC = scens[0], scens[1], scens[2]

    def fmt(v: Any, nd: int = 1) -> str:
        if v is None:
            return "--"
        return f"{float(v):.{nd}f}"

    # Determine headline scientific verdict automatically from measured outputs
    wbA = sA["metrics_2026_q4"]["west_bank_max_ppt"]
    wbB = sB["metrics_2026_q4"]["west_bank_max_ppt"]
    wbC = sC["metrics_2026_q4"]["west_bank_max_ppt"]
    if wbA >= 4.0 and wbB >= 4.0:
        verdict_headline = (
            f"Deep Underflow Persists Even at 25 m / 10 Layers: West Bank Peak Remains {wbA:.1f} ppt (Base), "
            f"{wbB:.1f} ppt (High-Capture 3x Bed C / Kh/Kv=4), and {wbC:.1f} ppt (Clogged 0.33x Bed C / Kh/Kv=20)."
        )
        verdict_cls = "callout"
    elif wbA >= 4.0 and wbB < 4.0:
        verdict_headline = (
            f"Regime-Dependent Crossing: 25 m Base Still Crosses at {wbA:.1f} ppt (Clogged: {wbC:.1f} ppt), "
            f"While 3x Riverbed Conductance + Low Anisotropy (Kh/Kv=4) Cuts West Bank Below 4 ppt ({wbB:.1f} ppt)."
        )
        verdict_cls = "callout river"
    else:
        verdict_headline = (
            f"25 m Braided Channels + Thin Shallow Layers Intercept the Plume: West Bank Drops from "
            f"{m8a['metrics_2026_q4']['west_bank_max_ppt']:.1f} ppt (100 m M8a) to {wbA:.1f} ppt (25 m Base) and {wbB:.1f} ppt (High-Capture)."
        )
        verdict_cls = "callout moss"

    # Comparison table rows (2026 Q4 & 2036 Q4)
    comp_rows = []
    all_entries = [
        ("M8a 100 m (6-Layer Reference)", "9.0 / 1.0x", m8a["metrics_2026_q4"], m8a["metrics_2036_q4"], None, None, False),
    ] + [
        (
            sc["label"],
            f"{sc['kh_kv']:.0f} / {sc['snake_spring_cond_mult']:.2f}x",
            sc["metrics_2026_q4"],
            sc["metrics_2036_q4"],
            sc["crossing_depth_2026_q4"],
            sc["flow"],
            sc["id"] == "25m_base",
        )
        for sc in scens
    ]
    for name, cfg_str, m26, m36, cd26, fl, hi in all_entries:
        tr_cls = ' class="row-hi"' if hi else ""
        mb_str = f"{fl['ss_mb_pct']:+.4f}% / {max(abs(x) for x in fl['q_mb_pct']):.4f}%" if fl else "M8a ref"
        cd_str = f"{cd26['pct_of_emitted']:.1f}% (med {cd26['median_depth_m']:.1f} m)" if cd26 else "--"
        comp_rows.append(
            f"<tr{tr_cls}>"
            f"<td><strong>{esc(name)}</strong><div class='sub'>Kh/Kv &amp; Bed C: {esc(cfg_str)}</div></td>"
            f"<td class='num'>{mb_str}</td>"
            f"<td class='num'>{fmt(m26['riv_cap_pct'].get('snake_upper'), 1)}% / {fmt(m26['riv_cap_pct'].get('spring_creek'), 1)}%</td>"
            f"<td class='num'><strong>{fmt(m26['total_riv_cap_pct'], 1)}%</strong> / {fmt(m36['total_riv_cap_pct'], 1)}%</td>"
            f"<td class='num'><strong>{fmt(m26['west_bank_max_ppt'], 1)}</strong> / {fmt(m36['west_bank_max_ppt'], 1)} ppt</td>"
            f"<td class='num'>{fmt(m26['west_bank_area_ge4_km2'], 2)} / {fmt(m26['west_bank_area_ge10_km2'], 2)} km&sup2;</td>"
            f"<td class='num'>{fmt(m36['west_bank_area_ge4_km2'], 2)} km&sup2;</td>"
            f"<td class='num'>{cd_str}</td>"
            f"</tr>"
        )

    # Depth histogram table rows
    hist_rows = []
    for sc in scens:
        cd = sc["crossing_depth_2026_q4"]
        hc = cd["hist_pct_of_crossers"]
        he = cd["hist_pct_of_emitted"]
        hist_rows.append(
            f"<tr>"
            f"<td><strong>{esc(sc['label'])}</strong></td>"
            f"<td class='num'>{cd['n_crossed']:,} ({fmt(cd['pct_of_emitted'], 1)}%)<div class='sub'>Net uncaptured: {fmt(cd.get('pct_net_uncaptured', 0), 1)}%</div></td>"
            f"<td class='num'>{fmt(cd['p10_depth_m'], 1)} / <strong>{fmt(cd['median_depth_m'], 1)}</strong> / {fmt(cd['p90_depth_m'], 1)} m</td>"
            f"<td class='num'>{fmt(hc['0_10m'], 1)}% <span class='sub'>({fmt(he['0_10m'], 2)}%)</span></td>"
            f"<td class='num'>{fmt(hc['10_25m'], 1)}% <span class='sub'>({fmt(he['10_25m'], 2)}%)</span></td>"
            f"<td class='num'>{fmt(hc['25_50m'], 1)}% <span class='sub'>({fmt(he['25_50m'], 2)}%)</span></td>"
            f"<td class='num'>{fmt(hc['gt_50m'], 1)}% <span class='sub'>({fmt(he['gt_50m'], 2)}%)</span></td>"
            f"</tr>"
        )

    # Sentinel corridor table rows
    sent_rows = []
    for i, s_ref in enumerate(m8a["sentinel_corridors"]):
        sa_s = sA["sentinel_corridors"][i]
        sb_s = sB["sentinel_corridors"][i]
        sc_s = sC["sentinel_corridors"][i]
        sent_rows.append(
            f"<tr>"
            f"<td><strong>{esc(s_ref['name'])}</strong><div class='sub'>{esc(s_ref['bank'])} &middot; ({s_ref['lat']:.4f}, {s_ref['lon']:.4f})</div></td>"
            f"<td class='num'>{fmt(s_ref['max_1km_2026_ppt'], 1)} <span class='sub'>({fmt(s_ref['max_1km_2036_ppt'], 1)})</span></td>"
            f"<td class='num'><strong>{fmt(sa_s['max_1km_2026_ppt'], 1)}</strong> <span class='sub'>({fmt(sa_s['max_1km_2036_ppt'], 1)})</span></td>"
            f"<td class='num'>{fmt(sb_s['max_1km_2026_ppt'], 1)} <span class='sub'>({fmt(sb_s['max_1km_2036_ppt'], 1)})</span></td>"
            f"<td class='num'>{fmt(sc_s['max_1km_2026_ppt'], 1)} <span class='sub'>({fmt(sc_s['max_1km_2036_ppt'], 1)})</span></td>"
            f"<td class='num'>{fmt(sa_s['l1_max_1km_2026_ppt'], 1)} / {fmt(sa_s['l2_max_1km_2026_ppt'], 1)} / {fmt(sa_s['l3_max_1km_2026_ppt'], 1)}</td>"
            f"</tr>"
        )

    # 11 JAC monitoring wells table rows
    jac_rows = []
    for i, w_ref in enumerate(m8a["jac_wells_11"]):
        wa = sA["jac_wells_11"][i]
        wb = sB["jac_wells_11"][i]
        wc = sC["jac_wells_11"][i]
        jac_rows.append(
            f"<tr>"
            f"<td><strong>{esc(w_ref['well_id'])}</strong> <span class='sub'>({esc(w_ref['layer'])})</span><div class='sub'>{esc(w_ref['role'])}</div></td>"
            f"<td>{esc(w_ref['observed_pfas'])}</td>"
            f"<td class='num'>{fmt(w_ref['ppt_2020'], 1)} / {fmt(w_ref['ppt_2025'], 1)}</td>"
            f"<td class='num'><strong>{fmt(wa['ppt_2020'], 1)}</strong> / {fmt(wa['ppt_2026'], 1)}</td>"
            f"<td class='num'>{fmt(wb['ppt_2020'], 1)} / {fmt(wb['ppt_2026'], 1)}</td>"
            f"<td class='num'>{fmt(wc['ppt_2020'], 1)} / {fmt(wc['ppt_2026'], 1)}</td>"
            f"</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Track 1C: 25 m 10-Layer Nested Airport-to-West-Bank River-Crossing Test</title>
<style>
  :root {{
    --paper: {PAPER};
    --surface: {SURFACE};
    --ink: {INK};
    --muted: {MUTED};
    --rule: {RULE};
    --river: {RIVER_COL};
    --terracotta: {TERRA_COL};
    --moss: {MOSS_COL};
    --amber: {AMBER_COL};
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
  main {{ max-width: 1240px; margin: 0 auto; padding: 34px 28px 68px; }}
  header {{ border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 24px; }}
  .kicker {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--river); font-weight: 700; margin-bottom: 6px; }}
  h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 29px; line-height: 1.2; margin: 0 0 10px; font-weight: 700; }}
  .lede {{ font-size: 15.5px; color: var(--muted); max-width: 980px; margin: 0 0 14px; }}
  .meta-bar {{ display: flex; flex-wrap: wrap; gap: 10px 22px; font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 14px; margin: 20px 0 26px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--rule); border-top: 3px solid var(--river); padding: 13px 15px; }}
  .kpi.moss {{ border-top-color: var(--moss); }}
  .kpi.terra {{ border-top-color: var(--terracotta); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; margin: 4px 0 2px; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }}
  h2 {{ font-family: Georgia, "Times New Roman", serif; font-size: 21px; margin: 34px 0 10px; border-bottom: 1px solid var(--rule); padding-bottom: 5px; }}
  figure {{ margin: 16px 0 24px; background: var(--surface); border: 1px solid var(--rule); padding: 12px; }}
  figure img {{ width: 100%; height: auto; display: block; }}
  figcaption {{ font-size: 12.5px; color: var(--muted); margin-top: 8px; line-height: 1.45; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 22px; font-size: 13px; background: var(--surface); border: 1px solid var(--rule); }}
  th {{ text-align: left; padding: 9px 10px; border-bottom: 1.5px solid var(--ink); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: #f1eee7; }}
  td {{ padding: 7.5px 10px; border-bottom: 1px solid #e6e0d5; vertical-align: top; }}
  tr.row-hi {{ background: #eef3f6; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .sub {{ font-size: 11.5px; color: var(--muted); }}
  .callout {{ background: #f3efe6; border-left: 4px solid var(--terracotta); padding: 12px 16px; margin: 16px 0 22px; font-size: 14.5px; }}
  .callout.moss {{ border-left-color: var(--moss); }}
  .callout.river {{ border-left-color: var(--river); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; background: #edeae1; padding: 1px 4px; }}
  footer {{ margin-top: 40px; padding-top: 14px; border-top: 1px solid var(--rule); font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<main>
  <header>
    <div class="kicker">Teton County / Jackson Hole 3D Hydrogeology &middot; Deliverable 2 (Track 1C)</div>
    <h1>25 m &times; 10-Layer Nested Airport &rarr; Snake River &rarr; West Bank River-Crossing Test</h1>
    <p class="lede">
      High-resolution <code>25 m &times; 10-layer</code> nested GPU finite-volume groundwater flow and <code>1.5M</code>-particle 3D RWPT+IST PFAS transport
      (<code>3,840,000</code> cells, <code>3.67M</code> active) embedded inside promoted <strong>M8a</strong> (100 m + PRISM 800 m SWB + Differentiable EVT),
      splitting the thick 22&ndash;28 m Layer 1 into 5 thin shallow vertical slices (<code>2.5, 3.0, 4.0, 5.5 m, rem</code>) + 2 Layer-2 slices (<code>7.5, 7.5 m</code>)
      and resolving braided 25 m Snake River &amp; Spring Creek channels directly on Layer 0 (<code>Sub-L1a</code>).
    </p>
    <div class="meta-bar">
      <span>Generated: {esc(summary['generated_at'])}</span>
      <span>GPU: {esc(summary['gpu_device'])}</span>
      <span>Grid: 10 &times; 800 &times; 480 (25 m, 12 &times; 20 km)</span>
      <span>Transport: {summary['transport_config']['n_particles']:,} particles, dt={summary['transport_config']['dt_days']} d (1979&ndash;2036)</span>
      <span>Peak VRAM: {fmt(summary['peak_vram_gb'], 2)} GB</span>
      <span>Total Wall Time: {fmt(summary['total_wall_seconds'] / 60.0, 1)} min</span>
    </div>
  </header>

  <div class="{verdict_cls}">
    <strong>Headline Scientific Finding:</strong> {esc(verdict_headline)}
  </div>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">M8a 100 m Reference (2026 Q4)</div>
      <div class="kpi-val">{fmt(m8a['metrics_2026_q4']['west_bank_max_ppt'], 1)} ppt</div>
      <div class="kpi-sub">WB &ge;4 ppt: {fmt(m8a['metrics_2026_q4']['west_bank_area_ge4_km2'], 2)} km&sup2; &middot; Riv cap: {fmt(m8a['metrics_2026_q4']['total_riv_cap_pct'], 1)}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Scenario A: 25 m Base (Kh/Kv=9)</div>
      <div class="kpi-val">{fmt(sA['metrics_2026_q4']['west_bank_max_ppt'], 1)} ppt</div>
      <div class="kpi-sub">WB &ge;4 ppt: {fmt(sA['metrics_2026_q4']['west_bank_area_ge4_km2'], 2)} km&sup2; &middot; Riv cap: {fmt(sA['metrics_2026_q4']['total_riv_cap_pct'], 1)}% &middot; Cross: {fmt(sA['crossing_depth_2026_q4']['pct_of_emitted'], 1)}%</div>
    </div>
    <div class="kpi moss">
      <div class="kpi-label">Scenario B: High-Capture (3x C, Kh/Kv=4)</div>
      <div class="kpi-val">{fmt(sB['metrics_2026_q4']['west_bank_max_ppt'], 1)} ppt</div>
      <div class="kpi-sub">WB &ge;4 ppt: {fmt(sB['metrics_2026_q4']['west_bank_area_ge4_km2'], 2)} km&sup2; &middot; Riv cap: {fmt(sB['metrics_2026_q4']['total_riv_cap_pct'], 1)}% &middot; Cross: {fmt(sB['crossing_depth_2026_q4']['pct_of_emitted'], 1)}%</div>
    </div>
    <div class="kpi terra">
      <div class="kpi-label">Scenario C: Clogged/Aniso (0.33x C, Kh/Kv=20)</div>
      <div class="kpi-val">{fmt(sC['metrics_2026_q4']['west_bank_max_ppt'], 1)} ppt</div>
      <div class="kpi-sub">WB &ge;4 ppt: {fmt(sC['metrics_2026_q4']['west_bank_area_ge4_km2'], 2)} km&sup2; &middot; Riv cap: {fmt(sC['metrics_2026_q4']['total_riv_cap_pct'], 1)}% &middot; Cross: {fmt(sC['crossing_depth_2026_q4']['pct_of_emitted'], 1)}%</div>
    </div>
    <div class="kpi amber">
      <div class="kpi-label">Median Crossing Depth (Base / High / Clog)</div>
      <div class="kpi-val">{fmt(sA['crossing_depth_2026_q4']['median_depth_m'], 1)} / {fmt(sB['crossing_depth_2026_q4']['median_depth_m'], 1)} / {fmt(sC['crossing_depth_2026_q4']['median_depth_m'], 1)} m</div>
      <div class="kpi-sub">Meters below Snake River bed (rbot) for uncaptured crossing particles</div>
    </div>
  </section>

  <h2>1. Head-to-Head Scorecard: M8a (100 m) vs Three 25 m &times; 10-Layer Scenarios</h2>
  <p>
    Every 25 m scenario solves steady-state plus 4 representative seasonal quarters (Q1&ndash;Q4) to strict mass balance (<code>|MB| &lt; 0.05%</code>)
    with perimeter 4-wall GHB heads interpolated directly from promoted M8a, native PRISM 800 m SWB recharge, Differentiable EVT (<code>drn_t3_scale=0.25</code>),
    and gaining-reach river capture restricted strictly to the thin <code>2.5 m</code> Layer 0 (<code>Sub-L1a</code>) riverbed skin with <code>is_gaining_reach = (1, 2, 4, 5, 6, 8)</code>.
    All peak concentrations and exceedance areas are evaluated on the exact same M8a-aligned <code>50 m</code> reporting grid for apples-to-apples comparison.
  </p>
  <table>
    <thead>
      <tr>
        <th>Model / Scenario</th>
        <th class="num">Flow Mass Balance<br>SS / Max 4Q</th>
        <th class="num">2026 Capture<br>SnakeU / SpringCk</th>
        <th class="num">Total Riv Cap<br>2026 / 2036</th>
        <th class="num">West Bank Peak<br>2026 / 2036</th>
        <th class="num">2026 WB Area<br>&ge;4 / &ge;10 ppt</th>
        <th class="num">2036 WB Area<br>&ge;4 ppt</th>
        <th class="num">Snake Crossers<br>(2026 Q4)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(comp_rows)}
    </tbody>
  </table>

  <figure>
    <img src="fig1_25m_plume_comparison.png" alt="2026 Q4 Plume Map Comparison">
    <figcaption><strong>Figure 1.</strong> 2026 Q4 upper drinking-water aquifer PFAS concentration <code>max(L1, L2, L3)</code> across promoted M8a (100 m, 6-layer) and the three 25 m &times; 10-layer nested scenarios (A: Base, B: High-Capture, C: Clogged/Aniso), overlaid with 25 m braided Snake River channels (blue), Spring Creek (green), sentinel corridors, and the A&ndash;A&prime; vertical cross-section transect.</figcaption>
  </figure>

  <h2>2. Vertical Cross-Section A&ndash;A&prime;: Upwelling Discharge vs Deep Sub-Channel Underflow</h2>
  <p>
    Resolving 10 vertical layers at 25 m reveals a two-stage river-crossing mechanism that explains both why <strong>W Queens Ln, N Prince Pl, and W John Dodge Rd</strong>
    exceed 4 ppt across all scenarios AND why riverbed conductance strongly controls the downstream plume at <strong>Wiley Ln</strong>:
    (1) As the shallow plume exits the Zone 7 Airport terrace across the terrace bluff (~4.3 km along A&ndash;A&prime;) into full-depth coarse Snake River alluvium (Zone 1),
    vertical flow plunges the plume across <code>20&ndash;75 m</code> of saturated thickness beneath the braided Snake River corridor;
    (2) Downstream along the strongly gaining braided reach (<code>y = 4820&ndash;4824 km</code>), high-conductance / low-anisotropy conditions (Scenario B, <code>3x bed C, Kh/Kv=4</code>)
    upwell and intercept <code>{fmt(sB['metrics_2026_q4']['riv_cap_pct']['snake_upper'], 1)}%</code> of the plume into Layer 0 (<code>2.5 m</code> riverbed skin),
    cutting lower West Bank concentrations at Wiley Ln sharply, whereas clogged/anisotropic conditions (Scenario C, <code>0.33x bed C, Kh/Kv=20</code>) drop capture to
    <code>{fmt(sC['metrics_2026_q4']['riv_cap_pct']['snake_upper'], 1)}%</code> and allow a much wider West Bank plume.
    Note that Spring Creek (<code>gid=8</code>) flows east of West Gros Ventre Butte inside this nested box (<code>y &ge; 4814.5 km</code>) and joins the Snake River south of Wilson Bridge;
    particles escaping the south perimeter wall (<code>{fmt(sA['metrics_2026_q4']['state_pct']['perimeter_outflow'], 1)}%</code> in Base) correspond to M8a&rsquo;s downstream lower-Snake and Spring Creek capture south of <code>y = 4814.5 km</code>.
  </p>
  <figure>
    <img src="fig2_cross_section_underflow.png" alt="Vertical Cross-Section JAC to Snake River to West Bank">
    <figcaption><strong>Figure 2.</strong> Vertical cross-section along NE&rarr;SW transect A&ndash;A&prime; from JAC Apron through Moulton Loop and braided Snake River channels to W John Dodge Rd (West Bank), showing 2026 Q4 swath PFAS concentrations (&plusmn;350 m), projected 2D groundwater flow vectors (vertical exaggerated 18&times; to match axis aspect ratio), water table (blue), and the 10-layer stratigraphic subdivisions.</figcaption>
  </figure>

  <h2>3. River Capture Breakdown &amp; Depth Profile of Snake-Crossing Particles</h2>
  <figure>
    <img src="fig3_river_capture_and_depth_hist.png" alt="River Capture Breakdown and Crossing Depth Histogram">
    <figcaption><strong>Figure 3.</strong> (A) 2026 Q4 river-capture percentage by stream group, (B) West Bank peak PFAS concentration and area &ge; 4 ppt, and (C) exact depth-below-riverbed (<code>rbot - z</code>) distribution of all uncaptured particles crossing beneath the Snake River centerline onto the West Bank.</figcaption>
  </figure>
  <table>
    <thead>
      <tr>
        <th>25 m Scenario</th>
        <th class="num">Crossing Particles<br>Count (% Emitted)</th>
        <th class="num">Crossing Depth Below rbot<br>p10 / Median / p90</th>
        <th class="num">0&ndash;10 m<br>% Cross (% Emit)</th>
        <th class="num">10&ndash;25 m<br>% Cross (% Emit)</th>
        <th class="num">25&ndash;50 m<br>% Cross (% Emit)</th>
        <th class="num">&gt;50 m<br>% Cross (% Emit)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(hist_rows)}
    </tbody>
  </table>

  <h2>4. Downgradient Sentinel Corridors (1 km Max ppt: 2026 Q4 &amp; 2036 Q4)</h2>
  <table>
    <thead>
      <tr>
        <th>Sentinel Corridor (Zero-PII Road Corridor)</th>
        <th class="num">M8a 100 m<br>2026 (2036) ppt</th>
        <th class="num">A: 25 m Base<br>2026 (2036) ppt</th>
        <th class="num">B: High-Capture<br>2026 (2036) ppt</th>
        <th class="num">C: Clogged/Aniso<br>2026 (2036) ppt</th>
        <th class="num">A: 2026 By Depth<br>L1 / L2 / L3 ppt</th>
      </tr>
    </thead>
    <tbody>
      {''.join(sent_rows)}
    </tbody>
  </table>

  <h2>5. 11 USGS JAC Monitoring Wells Verification (2020 Peak &amp; 2026 Q4)</h2>
  <table>
    <thead>
      <tr>
        <th>JAC Monitoring Well</th>
        <th>Observed PFAS (USGS / JAC)</th>
        <th class="num">M8a 100 m<br>2020 / 2025 ppt</th>
        <th class="num">A: 25 m Base<br>2020 / 2026 ppt</th>
        <th class="num">B: High-Capture<br>2020 / 2026 ppt</th>
        <th class="num">C: Clogged/Aniso<br>2020 / 2026 ppt</th>
      </tr>
    </thead>
    <tbody>
      {''.join(jac_rows)}
    </tbody>
  </table>

  <footer>
    Primary sources: USGS 3DEP 10 m DEM, USGS NHD Layer 6 &amp; Layer 7 braided hydrography, PRISM 800 m climate normals, USGS/JAC monitoring wells (2020&ndash;2025),
    and promoted M8a 3D groundwater flow field (<code>/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz</code>).
    Strict Zero-PII: zero WSEO well owner names or residential street numbers anywhere in inputs, JSON, figures, or report.
  </footer>
</main>
</body>
</html>
"""
    (OUT_DIR / "index.html").write_text(html_doc, encoding="utf-8")
    print(f"[HTML] Wrote {OUT_DIR / 'index.html'}")


def main() -> int:
    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Deliverable 2 (Track 1C): 25 m x 10-Layer Nested River-Crossing Test ({gpu_name}) ===")
    ctx = build_nested_grid_25m()
    flow_model = NestedFlowModel10L(ctx, device)
    pfas_engine = NestedPFASTransport25m(ctx, device)
    m8a_ref = extract_m8a_baseline(ctx, pfas_engine)

    scen_results = []
    for scen in SCENARIOS:
        fl = flow_model.solve_scenario_ss_and_4q(scen)
        tr = pfas_engine.run_scenario(scen, fl)
        # Release GPU 4Q flow tensors before next scenario to keep VRAM lean
        for k_gpu in ("qx_4q_gpu", "qy_4q_gpu", "qz_4q_gpu", "sat_4q_gpu", "h_wt_4q_gpu", "q_riv_4q_gpu"):
            del fl[k_gpu]
        torch.cuda.empty_cache()
        gc.collect()
        scen_results.append({"scenario": scen, "flow": fl, "transport": tr})

    render_figures(ctx, pfas_engine, m8a_ref, scen_results)

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_wall_s = round(time.perf_counter() - t_wall0, 2)

    # Assemble clean machine-readable summary.json (zero PII, strip numpy _* arrays)
    summary = {
        "generated_at": utc_now_iso(),
        "gpu_device": gpu_name,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "total_wall_seconds": total_wall_s,
        "grid_config": {
            "utm_crs": "EPSG:26912",
            "x_bounds_m": [X_MIN, X_MAX],
            "y_bounds_m": [Y_MIN, Y_MAX],
            "delr_m": DELR,
            "delc_m": DELC,
            "shape_lrc": [NLAY, NY, NX],
            "total_cells": NLAY * NY * NX,
            "active_cells": int((ctx["idomain"] == 1).sum()),
            "layer_design_m": ["L0:2.5", "L1:3.0", "L2:4.0", "L3:5.5", "L4:rem_M8aL1", "L5:7.5", "L6:7.5", "L7:20", "L8:35", "L9:rem_M8aL5L6"],
            "riv_meta": ctx["riv_meta"],
            "drn_cells_25m": int(len(ctx["drn_cells"])),
            "perimeter_ghb_cells": int(len(ctx["ghb_k"])),
            "drn_t3_scale": 0.25,
            "evt_alpha": 0.85,
        },
        "transport_config": {
            "n_particles": N_PARTICLES,
            "dt_days": DT_DAYS,
            "effective_riv_check_dt_days": 0.5 * DT_DAYS,
            "n_steps": int(pfas_engine.n_steps),
            "is_gaining_reach_gids": [1, 2, 4, 5, 6, 8],
            "riv_capture_layer": "L0 (Sub-L1a, 2.5 m riverbed skin)",
            "reporting_grid_m": DX_50,
        },
        "m8a_reference_100m": {k: v for k, v in m8a_ref.items() if not k.startswith("_")},
        "scenarios": [
            {
                "id": sr["scenario"]["id"],
                "label": sr["scenario"]["label"],
                "kh_kv": sr["scenario"]["kh_kv"],
                "snake_spring_cond_mult": sr["scenario"]["snake_spring_cond_mult"],
                "flow": {k: v for k, v in sr["flow"].items() if not k.endswith("_np") and not k.endswith("_gpu")},
                **{k: v for k, v in sr["transport"].items() if not k.startswith("_")},
            }
            for sr in scen_results
        ],
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[JSON] Saved {OUT_DIR / 'summary.json'}")

    render_html_report(summary)

    # Create symlink /hd2/cache/powjh-water-map/eval_runs/airport_25m -> /hd2/cache/powjh-water-map/airport_25m
    SYMLINK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SYMLINK_PATH.is_symlink() or SYMLINK_PATH.exists():
        if SYMLINK_PATH.is_symlink():
            SYMLINK_PATH.unlink()
    if not SYMLINK_PATH.exists():
        SYMLINK_PATH.symlink_to(OUT_DIR)
        print(f"[SYMLINK] {SYMLINK_PATH} -> {OUT_DIR}")

    print(f"=== COMPLETE in {total_wall_s:.1f}s | Peak VRAM = {peak_vram_gb:.2f} GiB ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
