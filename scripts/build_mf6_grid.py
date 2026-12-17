#!/usr/bin/env python3
"""Build 3D UTM Zone 12N MODFLOW 6 hydrostratigraphic DIS grid for Jackson Hole.

Outputs (all in SI meters, UTM Zone 12N EPSG:26912, NAVD88 meters vertically):
  - /hd2/cache/powjh-water-map/mf6/grid_3d.npz
  - /hd2/cache/powjh-water-map/mf6/grid_3d_meta.json
  - /hd2/cache/powjh-water-map/mf6/qa_grid_zones.png

Run with ~/.venv/bin/python (requires numpy, scipy, pyproj, rasterio, shapely,
requests, matplotlib).
"""

from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
import requests
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
)
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, box as shapely_box, shape as shapely_shape
from shapely.ops import unary_union

ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
DEM_PATH = Path("/hd2/cache/powjh-water-map/dem/jh_3dep_10m.tif")
MF6_DIR = Path("/hd2/cache/powjh-water-map/mf6")
NHD_CACHE_FALLBACK = Path("/hd2/cache/powjh-water-map/nhd_streams_cache.json")
NHD_TRIB_CACHE = Path("/hd2/cache/powjh-water-map/nhd_l6_tributaries.json")
NHD_L6_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6/query"

# Import exact 287-unit geology hydro-class mapping & GeologyStack from sibling scripts
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_flow_field import classify_geol_symbol  # noqa: E402
from build_hydro_3d import GeologyStack  # noqa: E402

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

# Structured 3D DIS grid in UTM Zone 12N (EPSG:26912)
X_MIN = 504500.0
X_MAX = 540000.0
Y_MIN = 4788000.0
Y_MAX = 4837000.0
DELR = 100.0
DELC = 100.0
NCOL = int(round((X_MAX - X_MIN) / DELR))  # 355
NROW = int(round((Y_MAX - Y_MIN) / DELC))  # 490
NLAY = 6

# Valley butte bounding boxes (lon_w, lat_s, lon_e, lat_n)
BUTTE_BOXES: dict[str, tuple[float, float, float, float]] = {
    "west_gv_butte": (-110.822, 43.465, -110.775, 43.538),
    "east_gv_butte": (-110.785, 43.475, -110.730, 43.548),
    "blacktail_butte": (-110.715, 43.605, -110.660, 43.662),
    "snow_king_flank": (-110.780, 43.455, -110.730, 43.475),
}

# JAC Pinedale glacial outwash terrace box (Wright 2013 K = 1,200-2,900 ft/d)
JAC_TERRACE_BOX = (-110.790, 43.550, -110.700, 43.645)

# West Bank / Fish Creek high-T alluvium box (Nelson 1992)
WEST_BANK_BOX = (-110.895, 43.465, -110.810, 43.595)

# JAC west-ramp / apron PFAS source footprint (~650m x 300m)
JAC_APRON_BOX = (-110.7395, 43.5985, -110.7355, 43.6048)

# 9 explicit physical hydrogeologic zones
ZONE_CATALOG: dict[str, dict[str, Any]] = {
    "1": {"id": 1, "name": "Coarse Snake River Alluvium / Outwash", "symbols_hint": "Qal, Qag, Qa, Qao", "color": "#f6d76b"},
    "2": {"id": 2, "name": "Floodplain / Overbank Alluvium", "symbols_hint": "Qfp, Qal2, Qac", "color": "#f3b34c"},
    "3": {"id": 3, "name": "Alluvial Fan & Terrace Gravel", "symbols_hint": "Qtg, Qf, Qaf", "color": "#d9924c"},
    "4": {"id": 4, "name": "Glacial Drift, Moraine & Loess", "symbols_hint": "Qg, Qgm, Ql, Qgt", "color": "#a7c4a0"},
    "5": {"id": 5, "name": "Colluvium, Landslide & Tertiary Basin Fill", "symbols_hint": "Qls, Qc, Tte, Tcd, basal fill", "color": "#c9a87c"},
    "6": {"id": 6, "name": "Fractured Sedimentary / Paleozoic Bedrock", "symbols_hint": "Mm, Dd, IPt, Pzs, basement", "color": "#8c8f94"},
    "7": {"id": 7, "name": "JAC Pinedale Glacial Outwash Terrace (Wright 2013)", "symbols_hint": "Qtg east-bank airport-Moose terrace", "color": "#e35d5b"},
    "8": {"id": 8, "name": "West Bank / Fish Creek Alluvium (Nelson 1992)", "symbols_hint": "Class 1-3 west of Snake River", "color": "#3fb0c9"},
    "9": {"id": 9, "name": "Bedrock Buttes (W/E GV Butte, Blacktail, Snow King)", "symbols_hint": "Tight bedrock core L2-L6 (L1=zone 5)", "color": "#4f3a65"},
}

RIV_GROUPS: dict[int, dict[str, Any]] = {
    1: {"id": 1, "name": "snake_upper", "gage": "13013650->13018750", "bed_depth_m": 1.5, "width_m": 65.0},
    2: {"id": 2, "name": "snake_lower", "gage": "13018750", "bed_depth_m": 1.5, "width_m": 60.0},
    3: {"id": 3, "name": "gros_ventre", "gage": "13015000", "bed_depth_m": 1.0, "width_m": 25.0},
    4: {"id": 4, "name": "fish_creek", "gage": "13016450", "bed_depth_m": 0.8, "width_m": 10.0},
    5: {"id": 5, "name": "flat_creek_upper", "gage": "13018350", "bed_depth_m": 0.8, "width_m": 10.0},
    6: {"id": 6, "name": "flat_creek_lower", "gage": "13018350", "bed_depth_m": 0.8, "width_m": 10.0},
    7: {"id": 7, "name": "hoback", "gage": "13019500", "bed_depth_m": 1.0, "width_m": 22.0},
    8: {"id": 8, "name": "spring_creek", "gage": "NHD_L6", "bed_depth_m": 0.70, "width_m": 5.5},
    9: {"id": 9, "name": "mountain_tributaries", "gage": "NHD_L6", "bed_depth_m": 0.55, "width_m": 4.5},
}

# Reference USGS stream gage coordinates (WGS84 lon, lat, from usgs_live_snapshot.json / NWIS)
USGS_GAGES: dict[str, tuple[float, float]] = {
    "13013650": (-110.71547, 43.65406),  # Snake River at Moose
    "13018750": (-110.73861, 43.37222),  # Snake River blw Flat Creek nr Jackson
    "13014500": (-110.62306, 43.62089),  # Gros Ventre River at Kelly
    "13015000": (-110.75030, 43.56250),  # Gros Ventre River at Zenith
    "13016450": (-110.87160, 43.50076),  # Fish Creek at Wilson
    "13018350": (-110.79703, 43.45836),  # Flat Creek below Cache Creek nr Jackson
    "13019500": (-110.68019, 43.30528),  # Hoback River near Jackson
}


def configure_grid_resolution(delr_m: float) -> None:
    """Configure module-level grid resolution (DELR, DELC, NCOL, NROW) cleanly."""
    global DELR, DELC, NCOL, NROW
    DELR = float(delr_m)
    DELC = float(delr_m)
    NCOL = int(round((X_MAX - X_MIN) / DELR))
    NROW = int(round((Y_MAX - Y_MIN) / DELC))


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def project_geom(geom: Any, transformer: pyproj.Transformer) -> Any:
    def _xf(coords: np.ndarray) -> np.ndarray:
        ux, uy = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([ux, uy])

    return shapely.transform(geom, _xf)


def build_horizontal_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pyproj.Transformer, pyproj.Transformer]:
    """Construct 490x355 UTM 12N 100m grid (row 0 = north, col 0 = west)."""
    xc = X_MIN + (np.arange(NCOL, dtype=np.float64) + 0.5) * DELR
    yc = Y_MAX - (np.arange(NROW, dtype=np.float64) + 0.5) * DELC
    x_2d, y_2d = np.meshgrid(xc, yc)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    from_utm = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
    lon_2d, lat_2d = from_utm.transform(x_2d, y_2d)
    return xc, yc, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm


def load_dem_and_sample_top(
    dem_path: Path, lon_2d: np.ndarray, lat_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Load 10m 3DEP DEM and bilinearly sample top_m (NAVD88 m) onto 490x355 grid."""
    with rasterio.open(dem_path) as src:
        dem_arr = src.read(1).astype(np.float32)
        dem_tr = src.transform
        dem_inv = ~src.transform
    if not np.isfinite(dem_arr).all():
        raise RuntimeError(f"Non-finite pixels in DEM {dem_path}")

    col_f, row_f = dem_inv * (lon_2d, lat_2d)
    top_m = map_coordinates(
        dem_arr, [row_f - 0.5, col_f - 0.5], order=1, mode="nearest"
    ).astype(np.float32)
    return top_m, dem_arr, dem_tr, dem_inv


def rasterize_geology_utm(
    data_dir: Path, to_utm: pyproj.Transformer
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Rasterize 4-tier vector geology stack directly onto the 100m UTM 12N grid."""
    t0 = time.monotonic()
    geol = GeologyStack(data_dir)
    utm_transform = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NCOL, NROW)
    geol_idx = np.full((NROW, NCOL), 65535, dtype=np.uint16)

    # Render lowest priority first, highest priority last (detailed_24k wins)
    for layer in reversed(geol.layers):
        shapes_utm = []
        for geom, idx in zip(layer["geoms"], layer["idxs"]):
            g_utm = project_geom(geom, to_utm)
            if not g_utm.is_empty:
                shapes_utm.append((g_utm, int(idx)))
        if shapes_utm:
            rasterize(
                shapes=shapes_utm,
                out=geol_idx,
                transform=utm_transform,
                all_touched=False,
            )

    # Fill tiny edge strips outside STUDY_BBOX (e.g. lat 43.680..43.686 at Moose north edge,
    # lat 43.244..43.250 at Hoback south edge) from nearest valid geology polygon cell.
    missing = geol_idx == 65535
    if missing.any():
        _, nn_idx = distance_transform_edt(missing, return_indices=True)
        geol_idx = np.where(missing, geol_idx[nn_idx[0], nn_idx[1]], geol_idx)

    # Map every palette entry through build_flow_field.classify_geol_symbol (1..6)
    pal_cls = np.array([classify_geol_symbol(p["symbol"]) for p in geol.palette], dtype=np.int16)
    base_zone = np.where(
        geol_idx < len(geol.palette),
        pal_cls[np.minimum(geol_idx, max(0, len(geol.palette) - 1))],
        6,
    ).astype(np.int16)
    print(
        f"[GEOL] Rasterized 4-tier geology directly in UTM 12N in {time.monotonic() - t0:.2f}s "
        f"(edge-filled {int(missing.sum())} cells) | class counts: {dict(Counter(base_zone.ravel().tolist()))}"
    )
    return geol_idx, base_zone, geol.palette


def sample_tps_prior_wt(
    data_dir: Path, lon_2d: np.ndarray, lat_2d: np.ndarray, top_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample TPS prior water-table elevation (m NAVD88) and vadose depth (m) from hydro_grid.bin."""
    meta = json.loads((data_dir / "hydro_grid_meta.json").read_text(encoding="utf-8"))
    nx_hi, ny_hi = int(meta["nx"]), int(meta["ny"])
    west, south, east, north = meta["bbox"]
    dx, dy = (east - west) / nx_hi, (north - south) / ny_hi

    raw = (data_dir / "hydro_grid.bin").read_bytes()
    n_hi = nx_hi * ny_hi
    wt_hi = np.frombuffer(raw, dtype="<u2", count=n_hi, offset=n_hi * 2).reshape(ny_hi, nx_hi)

    c_f = np.clip((lon_2d - west) / dx - 0.5, 0.0, nx_hi - 1.0)
    r_f = np.clip((north - lat_2d) / dy - 0.5, 0.0, ny_hi - 1.0)
    r_nn = np.rint(r_f).astype(np.int32)
    c_nn = np.rint(c_f).astype(np.int32)

    has_wt = wt_hi[r_nn, c_nn] > 0
    # Bilinear interpolation over valid neighborhood (fallback to nearest valid)
    wt_hi_f = np.where(wt_hi > 0, wt_hi.astype(np.float64) * 0.5 * FT_TO_M, np.nan)
    wt_nn = wt_hi_f[r_nn, c_nn]

    # Simple bilinear using mask-weighted weights
    r0 = np.clip(np.floor(r_f).astype(np.int32), 0, ny_hi - 2)
    c0 = np.clip(np.floor(c_f).astype(np.int32), 0, nx_hi - 2)
    dr = r_f - r0
    dc = c_f - c0
    w00 = (1.0 - dr) * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w10 = dr * (1.0 - dc)
    w11 = dr * dc
    v00 = wt_hi_f[r0, c0]
    v01 = wt_hi_f[r0, c0 + 1]
    v10 = wt_hi_f[r0 + 1, c0]
    v11 = wt_hi_f[r0 + 1, c0 + 1]
    num = np.zeros_like(top_m, dtype=np.float64)
    den = np.zeros_like(top_m, dtype=np.float64)
    for w, v in ((w00, v00), (w01, v01), (w10, v10), (w11, v11)):
        ok = np.isfinite(v)
        num += np.where(ok, w * v, 0.0)
        den += np.where(ok, w, 0.0)
    wt_prior_m = np.where(has_wt & (den > 0.0), num / np.maximum(den, 1e-12), wt_nn)
    wt_prior_m = np.where(has_wt & np.isfinite(wt_prior_m), np.minimum(wt_prior_m, top_m), np.nan).astype(np.float32)

    # Smooth vadose depth everywhere (nearest-neighbor fill outside TPS mask, then gentle Gaussian)
    vad_raw = np.where(np.isfinite(wt_prior_m), np.clip(top_m - wt_prior_m, 0.0, 60.0), np.nan)
    valid_mask = np.isfinite(vad_raw)
    _, nn_idx = distance_transform_edt(~valid_mask, return_indices=True)
    vad_filled = vad_raw[nn_idx[0], nn_idx[1]]
    vad_smooth = gaussian_filter(vad_filled.astype(np.float64), sigma=2.0 * (100.0 / DELR)).astype(np.float32)
    vadose_prior_m = np.where(valid_mask, np.clip(vad_raw, 0.0, 60.0), np.clip(vad_smooth, 2.0, 35.0)).astype(np.float32)
    return wt_prior_m, vadose_prior_m, has_wt


def fetch_river_geometries(
    data_dir: Path, to_utm: pyproj.Transformer, offline_nhd: bool = False
) -> dict[str, list[LineString]]:
    """Load high-res NHD Layer 6 mainstems (Snake, Gros Ventre, Hoback) and
    WDEQ impaired_streams.geojson (Fish Creek, Flat Creek) projected to UTM 12N."""
    t0 = time.monotonic()
    clip_utm = shapely_box(X_MIN, Y_MIN, X_MAX, Y_MAX)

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

    rivers_utm: dict[str, list[LineString]] = {
        "snake": [],
        "gros_ventre": [],
        "fish_creek": [],
        "flat_creek": [],
        "hoback": [],
    }

    # 1. Fish Creek & Flat Creek from local data/impaired_streams.geojson (complete reaches to Snake)
    imp = json.loads((data_dir / "impaired_streams.geojson").read_text(encoding="utf-8"))
    fish_ids = {"WYSR170401030101_01", "WYSR170401030101_02"}
    flat_ids = {"WYSR170401030205_01", "WYSR170401030205_02", "WYSR170401030205_03"}
    for feat in imp.get("features") or []:
        au_id = (feat.get("properties") or {}).get("au_id")
        if au_id in fish_ids and feat.get("geometry"):
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm["fish_creek"].extend(_extract_lines(g_utm))
        elif au_id in flat_ids and feat.get("geometry"):
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm["flat_creek"].extend(_extract_lines(g_utm))

    # 2. Snake River, Gros Ventre River, Hoback River from USGS NHD MapServer Layer 4 (clean mainstems, fast; fallback Layer 6)
    nhd_feats = None
    nhd_urls = [
        ("Layer 4", "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/4/query", "GNIS_NAME IN ('Snake River','Gros Ventre River','Hoback River')", "GNIS_NAME,FTYPE,FCODE", 30),
        ("Layer 6", NHD_L6_URL, "gnis_name IN ('Snake River','Gros Ventre River','Hoback River')", "gnis_name,ftype,fcode", 45),
    ]
    for label_l, url_l, where_l, fields_l, to_s in ([] if offline_nhd else nhd_urls):
        for attempt in range(1, 4):
            try:
                params = {
                    "geometry": "-110.96,43.24,-110.50,43.69",
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": "4326",
                    "outSR": "4326",
                    "spatialRel": "esriSpatialRelIntersects",
                    "where": where_l,
                    "outFields": fields_l,
                    "f": "geojson",
                }
                resp = requests.get(
                    url_l, params=params, timeout=to_s, headers={"User-Agent": "powjh-water-map/1.0"}
                )
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("features"), list) and payload["features"]:
                    nhd_feats = payload["features"]
                    print(f"[RIV] Fetched {len(nhd_feats)} NHD {label_l} flowlines in {time.monotonic() - t0:.2f}s")
                    break
            except Exception as exc:
                print(
                    f"[RIV] WARNING: NHD {label_l} attempt {attempt}/3 failed ({exc})",
                    file=sys.stderr,
                )
                if attempt < 3:
                    time.sleep(2.0 * attempt)
        if nhd_feats:
            break

    name_map = {
        "Snake River": "snake",
        "Gros Ventre River": "gros_ventre",
        "Hoback River": "hoback",
    }
    if nhd_feats:
        for feat in nhd_feats:
            p = feat.get("properties") or {}
            gname = p.get("gnis_name") or p.get("GNIS_NAME")
            key = name_map.get(gname)
            if not key or not feat.get("geometry"):
                continue
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm[key].extend(_extract_lines(g_utm))
    elif NHD_CACHE_FALLBACK.is_file():
        cached = json.loads(NHD_CACHE_FALLBACK.read_text(encoding="utf-8"))
        for feat in cached.get("layer4") or []:
            gname = (feat.get("properties") or {}).get("GNIS_NAME")
            key = name_map.get(gname)
            if not key or not feat.get("geometry"):
                continue
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm[key].extend(_extract_lines(g_utm))

    # Offline fallback: if USGS NHD MapServer is unreachable (e.g. 504) and any mainstem river
    # (such as Gros Ventre) is absent from NHD_CACHE_FALLBACK, reconstruct its UTM polylines
    # read-only from the canonical NHD-derived riv_cells stored in MF6_DIR/grid_3d.npz.
    ref_grid_npz = MF6_DIR / "grid_3d.npz"
    gid_by_key = {"snake": (1, 2), "gros_ventre": (3,), "hoback": (7,)}
    if ref_grid_npz.is_file() and any(not rivers_utm[k] for k in gid_by_key):
        with np.load(ref_grid_npz, mmap_mode="r") as zref:
            rc_ref = np.array(zref["riv_cells"], dtype=np.float64)
            xc_ref = np.array(zref["xc"], dtype=np.float64)
            yc_ref = np.array(zref["yc"], dtype=np.float64)
        for k, gids in gid_by_key.items():
            if rivers_utm[k]:
                continue
            sub = rc_ref[np.isin(rc_ref[:, 2].astype(int), gids)]
            if len(sub) < 2:
                continue
            order = np.argsort(sub[:, 5])
            sub = sub[order]
            pts = [(float(xc_ref[int(row[1])]), float(yc_ref[int(row[0])])) for row in sub]
            seg_pts = [pts[0]]
            for p_cur in pts[1:]:
                if math.hypot(p_cur[0] - seg_pts[-1][0], p_cur[1] - seg_pts[-1][1]) <= 260.0:
                    seg_pts.append(p_cur)
                else:
                    if len(seg_pts) >= 2:
                        rivers_utm[k].append(LineString(seg_pts))
                    else:
                        px0, py0 = seg_pts[0]
                        rivers_utm[k].append(LineString([(px0 - 5.0, py0), (px0 + 5.0, py0)]))
                    seg_pts = [p_cur]
            if len(seg_pts) >= 2:
                rivers_utm[k].append(LineString(seg_pts))
            elif seg_pts:
                px0, py0 = seg_pts[0]
                rivers_utm[k].append(LineString([(px0 - 5.0, py0), (px0 + 5.0, py0)]))
            print(f"  [RIV] Reconstructed {k} offline from {ref_grid_npz.name} ({len(sub)} canonical NHD cells)")

    for k, lines in rivers_utm.items():
        total_km = sum(ln.length for ln in lines) / 1000.0
        print(f"  [RIV] {k:14s}: {len(lines):3d} UTM polylines, total length = {total_km:.2f} km")
        if not lines:
            raise RuntimeError(f"Missing river polylines for {k}")
    return rivers_utm


def compute_snake_centerline_x(snake_lines: list[LineString], yc: np.ndarray) -> np.ndarray:
    """Compute representative Snake River UTM x-coordinate for every grid row (for east/west bank splits)."""
    pts_x = []
    pts_y = []
    for ln in snake_lines:
        n_seg = max(2, int(math.ceil(ln.length / 50.0)))
        for t in np.linspace(0.0, 1.0, n_seg):
            p = ln.interpolate(t, normalized=True)
            pts_x.append(p.x)
            pts_y.append(p.y)
    px = np.asarray(pts_x, dtype=np.float64)
    py = np.asarray(pts_y, dtype=np.float64)

    snake_x_row = np.full(NROW, np.nan, dtype=np.float64)
    for r in range(NROW):
        m = np.abs(py - yc[r]) <= 150.0
        if m.any():
            snake_x_row[r] = float(np.median(px[m]))
    valid = np.isfinite(snake_x_row)
    snake_x_row = np.interp(np.arange(NROW), np.flatnonzero(valid), snake_x_row[valid])
    return snake_x_row


def rasterize_river_mask(lines: list[LineString]) -> np.ndarray:
    """Rasterize river polylines onto the 490x355 UTM grid (all_touched=True for continuity)."""
    utm_transform = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NCOL, NROW)
    arr = rasterize(
        shapes=((ln, 1) for ln in lines),
        out_shape=(NROW, NCOL),
        transform=utm_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )
    return arr > 0


def build_active_domain(
    top_m: np.ndarray,
    base_zone: np.ndarray,
    has_wt: np.ndarray,
    rivers_utm: dict[str, list[LineString]],
    to_utm: pyproj.Transformer,
) -> tuple[np.ndarray, np.ndarray]:
    """Build single connected 2D active valley + bedrock-butte domain (490x355 bool)."""
    # Core unconsolidated valley fill below 2,200 m
    valley_core = (base_zone <= 4) & (top_m <= 2200.0)
    dist_to_core_m = distance_transform_edt(~valley_core) * DELR

    # Include valley fill, alluvial fans, terraces, foothills, and mountain flanks
    # strictly from DEM elevation + WSGS mapped geology (zero well-head / TPS leakage)
    # up to 2,750 m (9,022 ft) within 2.2-2.6 km of the valley floor so edge neighborhoods
    # (Teton Village, Wilson/Teton Pass, Spring Gulch, east Rafter J, Snow King, Hoback)
    # resolve full upgradient mountain-front recharge while high alpine peaks stay masked.
    cand = (
        ((base_zone <= 4) & (top_m <= 2650.0))
        | ((base_zone == 5) & (dist_to_core_m <= 2600.0) & (top_m <= 2750.0))
        | ((base_zone == 6) & (dist_to_core_m <= 2200.0) & (top_m <= 2750.0))
    )

    # Ensure all 5 valley river corridors (<= 2350 m) have a 1-cell active collar
    all_riv_mask = np.zeros((NROW, NCOL), dtype=bool)
    for lines in rivers_utm.values():
        all_riv_mask |= rasterize_river_mask(lines)
    riv_collar_iters = max(1, int(round(100.0 / DELR)))
    riv_collar = binary_dilation(all_riv_mask & (top_m <= 2350.0), iterations=riv_collar_iters) & (top_m <= 2350.0)
    cand |= riv_collar

    # Keep the single 4-connected component containing Snake River @ Wilson Bridge
    lbl, _ = label(cand)
    wx, wy = to_utm.transform(-110.8400, 43.5015)
    wr = int(np.clip((Y_MAX - wy) / DELC, 0, NROW - 1))
    wc = int(np.clip((wx - X_MIN) / DELR, 0, NCOL - 1))
    main_lbl = int(lbl[wr, wc])
    if main_lbl == 0:
        raise RuntimeError("Wilson Bridge is not active in candidate valley domain!")
    active = lbl == main_lbl

    # Fill interior holes (West/East Gros Ventre Butte, Blacktail Butte, Spring Gulch, foothills)
    # Restrict filled holes to <= 1,500 cells & <= 2,850 m so we never swallow the high Teton range.
    filled = binary_fill_holes(active)
    holes = filled & (~active)
    hlbl, nholes = label(holes)
    max_hole_cells = int(round(1500.0 * (100.0 / DELR) ** 2))
    for hid in range(1, nholes + 1):
        hm = hlbl == hid
        h_size = int(hm.sum())
        h_max_elev = float(top_m[hm].max())
        if h_size <= max_hole_cells and h_max_elev <= 2850.0:
            active |= hm

    # Keep high alpine NW Teton Range corner strictly inactive
    assert not bool(active[0, 0]), "NW Teton Range alpine corner (0,0) unexpectedly became active!"

    # Re-verify single 4-connected component from Moose (y=4,836,300) to Hoback (y=4,788,600)
    lbl2, ncomp2 = label(active)
    assert ncomp2 == 1, f"Expected 1 connected active component, got {ncomp2}"
    r_moose = int((Y_MAX - 4836300.0) / DELC)
    r_hoback = int((Y_MAX - 4788600.0) / DELC)
    assert active[r_moose, :].any(), "Moose row (y=4,836,300) has no active cells"
    assert active[r_hoback, :].any(), "Hoback row (y=4,788,600) has no active cells"
    print(
        f"[DOMAIN] Active 2D cells: {int(active.sum()):,} / {NROW * NCOL:,} "
        f"({100.0 * active.mean():.1f}%) | elev={top_m[active].min():.1f}..{top_m[active].max():.1f} m | "
        f"row0 active={int(active[0].sum())}, row{NROW - 1} active={int(active[-1].sum())}"
    )
    return active, dist_to_core_m.astype(np.float32)


def detect_bedrock_buttes(
    top_m: np.ndarray,
    base_zone: np.ndarray,
    active: np.ndarray,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    geol_idx: np.ndarray | None = None,
    palette: list[dict[str, str]] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Detect West GV Butte, East GV Butte, Blacktail Butte, and Snow King flank.

    CRITICAL FIX: Exclude Qs swamp deposits from valley-floor plane fit so Elk Refuge
    alluvial fans (base_zone == 3) are never misclassified into Zone 9 tight bedrock.
    """
    butte_mask = np.zeros((NROW, NCOL), dtype=bool)
    counts: dict[str, int] = {}
    qs_idxs = {i for i, pe in enumerate(palette or []) if pe.get("symbol") == "Qs"}
    is_qs = (
        np.isin(geol_idx, list(qs_idxs))
        if (geol_idx is not None and qs_idxs)
        else np.zeros((NROW, NCOL), dtype=bool)
    )

    for bname, (lon_w, lat_s, lon_e, lat_n) in BUTTE_BOXES.items():
        box_m = (
            active
            & (lon_2d >= lon_w)
            & (lon_2d <= lon_e)
            & (lat_2d >= lat_s)
            & (lat_2d <= lat_n)
        )
        # Fit a tilted plane z_floor(x, y) to surrounding/interior alluvial floor cells
        pad_box = (
            active
            & (lon_2d >= lon_w - 0.012)
            & (lon_2d <= lon_e + 0.012)
            & (lat_2d >= lat_s - 0.010)
            & (lat_2d <= lat_n + 0.010)
        )
        min_floor_cands = max(25, int(round(25.0 * (100.0 / DELR) ** 2)))
        floor_cands = pad_box & np.isin(base_zone, [1, 2]) & (~is_qs)
        if int(floor_cands.sum()) < min_floor_cands:
            floor_cands = pad_box & np.isin(base_zone, [1, 2, 3]) & (~is_qs)

        # Filter out high alluvial fans from valley-floor plane fit using lower 45th percentile
        z_cut = float(np.percentile(top_m[floor_cands], 45))
        floor_fit = floor_cands & (top_m <= z_cut + 8.0)
        fx = (x_2d[floor_fit] - X_MIN) / 1000.0
        fy = (y_2d[floor_fit] - Y_MIN) / 1000.0
        fz = top_m[floor_fit].astype(np.float64)
        A = np.column_stack([np.ones_like(fx), fx, fy])
        coef, _, _, _ = np.linalg.lstsq(A, fz, rcond=None)
        local_floor = (
            coef[0]
            + coef[1] * ((x_2d - X_MIN) / 1000.0)
            + coef[2] * ((y_2d - Y_MIN) / 1000.0)
        )

        # Butte bedrock criteria (M7 Tier-2: forbid base_zone<=2, require >25 m for Zone 3 fans):
        elev_above = top_m - local_floor
        is_butte = box_m & (
            ((base_zone >= 4) & (elev_above > 10.0))
            | ((base_zone == 3) & (elev_above > 25.0))
            | (np.isin(base_zone, [5, 6]) & (elev_above > 3.0))
        )
        # Keep coherent connected components >= 40,000 m^2 (4 cells @ 100m, 16 cells @ 50m)
        min_butte_cells = max(4, int(round(40000.0 / (DELR * DELC))))
        blbl, nbc = label(is_butte)
        clean_butte = np.zeros_like(is_butte)
        for cid in range(1, nbc + 1):
            cm = blbl == cid
            if int(cm.sum()) >= min_butte_cells:
                clean_butte |= cm

        butte_mask |= clean_butte
        counts[bname] = int(clean_butte.sum())
        print(
            f"  [BUTTE] {bname:16s}: {counts[bname]:4d} cells | "
            f"floor~{float(local_floor[box_m].mean()):.1f}m | "
            f"butte elev={top_m[clean_butte].min():.1f}..{top_m[clean_butte].max():.1f}m"
        )

    print(f"[BUTTE] Total bedrock butte cells: {int(butte_mask.sum()):,}")
    return butte_mask, counts


def _rasterize_geojson_polygons_mask(
    geojson_path: Path,
    sym_keys: tuple[str, ...],
    target_syms: set[str],
    to_utm: pyproj.Transformer,
) -> np.ndarray:
    """Rasterize polygon features matching target_syms from a GeoJSON onto the UTM grid."""
    if not geojson_path.is_file():
        return np.zeros((NROW, NCOL), dtype=bool)
    doc = json.loads(geojson_path.read_text(encoding="utf-8"))
    utm_transform = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NCOL, NROW)
    shapes_utm = []
    for feat in doc.get("features") or []:
        props = feat.get("properties") or {}
        sym = next((str(props[k]).strip() for k in sym_keys if props.get(k)), "")
        if sym not in target_syms or not feat.get("geometry"):
            continue
        geom = shapely_shape(feat["geometry"])
        if geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        g_utm = project_geom(geom, to_utm)
        if not g_utm.is_empty:
            shapes_utm.append((g_utm, 1))
    if not shapes_utm:
        return np.zeros((NROW, NCOL), dtype=bool)
    arr = rasterize(
        shapes=shapes_utm,
        out_shape=(NROW, NCOL),
        transform=utm_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    return arr > 0


def _rasterize_fault_lines_mask(
    faults_path: Path,
    to_utm: pyproj.Transformer,
    pred_fn,
) -> np.ndarray:
    """Rasterize selected fault line features from data/faults.geojson onto the UTM grid."""
    if not faults_path.is_file():
        return np.zeros((NROW, NCOL), dtype=bool)
    doc = json.loads(faults_path.read_text(encoding="utf-8"))
    utm_transform = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NCOL, NROW)
    shapes_utm = []
    for feat in doc.get("features") or []:
        props = feat.get("properties") or {}
        if not pred_fn(props) or not feat.get("geometry"):
            continue
        geom = shapely_shape(feat["geometry"])
        if geom.is_empty:
            continue
        g_utm = project_geom(geom, to_utm)
        if not g_utm.is_empty:
            shapes_utm.append((g_utm, 1))
    if not shapes_utm:
        return np.zeros((NROW, NCOL), dtype=bool)
    arr = rasterize(
        shapes=shapes_utm,
        out_shape=(NROW, NCOL),
        transform=utm_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )
    return arr > 0


def compute_m10b_alluvial_base_depth(
    data_dir: Path,
    base_zone: np.ndarray,
    geol_idx: np.ndarray,
    palette: list[dict[str, str]],
    butte_mask: np.ndarray,
    active: np.ndarray,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    to_utm: pyproj.Transformer,
    m10_priors_dir: Path | None = None,
) -> np.ndarray:
    """M10b bounded half-graben + Matern-3/2 + Teewinot structural dip alluvial base depth B_alluv_m (m).

    Eliminates thin-plate-spline dipole overshoot/undershoot with zero lat/lon boxes or manual sills:
      1. Bedrock-base TDEM + deep AMT soundings within 3 km of active UTM bbox (clipped [35, 240] m).
      2. Strictly convex Matern-3/2 Nadaraya-Watson kernel (Lc = 5,500 m).
      3. Tte (base_zone == 5 + bedrock Tte) included in outcrop_mask + 2.8 deg (0.048 m/m) dip ceiling.
      4. Asymmetric Teton-fault hanging-wall (350 m) vs eastern footwall (1,400 m) margin taper.
      5. Outcrop-tapered alluvial borehole 90th-percentile lower bounds.
    """
    p_dir = m10_priors_dir or Path("/hd2/data/powjh-water-map/inputs/m10_science_priors")
    bt_path = p_dir / "basin_thickness_and_stratigraphy_priors.json"
    bt_doc = json.loads(bt_path.read_text(encoding="utf-8"))
    soundings = bt_doc.get("amt_tdem_soundings") or []
    if len(soundings) < 6:
        raise RuntimeError(f"Expected >= 6 AMT/TDEM soundings in {bt_path}, found {len(soundings)}")

    # 1. Bedrock-base sounding filter within 3,000 m of active UTM grid bbox
    act_x = x_2d[active]
    act_y = y_2d[active]
    ax_min, ax_max = float(act_x.min()) - 3000.0, float(act_x.max()) + 3000.0
    ay_min, ay_max = float(act_y.min()) - 3000.0, float(act_y.max()) + 3000.0

    tdem_kept: list[tuple[float, float, float, str]] = []
    for s in soundings:
        sx, sy = float(s["utm_e_m"]), float(s["utm_n_m"])
        if not (ax_min <= sx <= ax_max and ay_min <= sy <= ay_max):
            continue
        if s.get("record_type") == "wrir95_table6_tdem_sounding":
            b_val = float(np.clip(min(float(s["aquifer_base_best_m"]), 240.0), 35.0, 240.0))
            tdem_kept.append((sx, sy, b_val, str(s.get("sounding_id", ""))))

    kept_anchors = list(tdem_kept)
    for s in soundings:
        if s.get("record_type") != "nolan1998_amt_subarea_control":
            continue
        sx, sy = float(s["utm_e_m"]), float(s["utm_n_m"])
        if not (ax_min <= sx <= ax_max and ay_min <= sy <= ay_max):
            continue
        depth_ft = float(s.get("total_exploration_depth_ft") or 0.0)
        min_d_tdem = min((math.hypot(sx - tx, sy - ty) for tx, ty, _, _ in tdem_kept), default=1e9)
        if depth_ft >= 350.0 or min_d_tdem > 10000.0:
            b_val = float(np.clip(float(s["aquifer_base_best_m"]), 35.0, 240.0))
            kept_anchors.append((sx, sy, b_val, str(s.get("sounding_id", ""))))

    if len(kept_anchors) < 4:
        raise RuntimeError(f"M10b sounding filter kept only {len(kept_anchors)} anchors!")

    # 2. Strictly convex Matern-3/2 Nadaraya-Watson regional kernel (Lc = 5,500 m)
    lc_m = 5500.0
    w_num = np.zeros((NROW, NCOL), dtype=np.float64)
    w_den = np.zeros((NROW, NCOL), dtype=np.float64)
    for sx, sy, sb, _ in kept_anchors:
        d_i = np.hypot(x_2d - sx, y_2d - sy)
        u_i = d_i / lc_m
        w_i = (1.0 + u_i) * np.exp(-u_i)
        w_num += w_i * sb
        w_den += w_i
    b_reg = w_num / np.maximum(w_den, 1e-12)

    # 3. Teewinot (Tte) outcrop inclusion & 2.8 deg (0.048 m/m) westward structural dip ceiling
    outcrop_mask = (base_zone >= 5) | butte_mask | (~active)
    dist_out = distance_transform_edt(~outcrop_mask) * DELR
    dist_butte = distance_transform_edt(~butte_mask) * DELR

    tte_idxs = [i for i, pe in enumerate(palette) if pe.get("symbol") in ("Tte", "Ttec", "Ttem")]
    is_tte_comp = np.isin(geol_idx, tte_idxs) if tte_idxs else np.zeros((NROW, NCOL), dtype=bool)
    tte_bedrock = _rasterize_geojson_polygons_mask(
        data_dir / "geology_bedrock.geojson",
        ("symbol", "unit_code", "map_unit"),
        {"Tte", "Ttec", "Ttem"},
        to_utm,
    )
    tte_mask = is_tte_comp | (tte_bedrock & (base_zone >= 4))
    d_tte_m = distance_transform_edt(~tte_mask) * DELR if tte_mask.any() else np.full((NROW, NCOL), 1e6, dtype=np.float64)
    b_tte_dip = 12.0 + 0.048 * d_tte_m

    # 4. Asymmetric half-graben margin taper (350 m Teton Fault hanging wall vs 1,400 m eastern footwall)
    teton_fault_mask = _rasterize_fault_lines_mask(
        data_dir / "faults.geojson",
        to_utm,
        lambda p: any(w in str(p.get("name", "")).lower() for w in ("teton", "phillips"))
        or str(p.get("fault_class", "")).lower() == "teton_scarp",
    )
    d_teton_m = (
        distance_transform_edt(~teton_fault_mask) * DELR
        if teton_fault_mask.any()
        else np.full((NROW, NCOL), 1e6, dtype=np.float64)
    )
    w_hw = np.exp(-d_teton_m / 2200.0)
    l_margin = 350.0 * w_hw + 1400.0 * (1.0 - w_hw)
    taper = np.minimum(
        np.clip(dist_out / l_margin, 0.0, 1.0) ** 0.65,
        np.clip(dist_butte / 600.0, 0.0, 1.0) ** 0.55,
    )
    b_prior = np.minimum(b_reg * taper, b_tte_dip)

    # 5. Outcrop-tapered alluvial borehole 90th-percentile lower bounds
    wells_doc = json.loads((data_dir / "wells.geojson").read_text(encoding="utf-8"))
    cell_depths: dict[tuple[int, int], list[float]] = {}
    w_used = 0
    for feat in wells_doc.get("features") or []:
        p = feat.get("properties") or {}
        d_ft = p.get("total_depth_ft")
        if d_ft is None:
            continue
        d_m = float(d_ft) * FT_TO_M
        if not (15.0 <= d_m <= 220.0):
            continue
        lon, lat = feat["geometry"]["coordinates"][:2]
        ux, uy = to_utm.transform(float(lon), float(lat))
        c = int((ux - X_MIN) / DELR)
        r = int((Y_MAX - uy) / DELC)
        if 0 <= r < NROW and 0 <= c < NCOL and active[r, c] and (not butte_mask[r, c]) and base_zone[r, c] <= 4:
            cell_depths.setdefault((r, c), []).append(d_m)
            w_used += 1

    well_p90 = np.zeros((NROW, NCOL), dtype=np.float64)
    for (r, c), dlist in cell_depths.items():
        well_p90[r, c] = float(np.percentile(dlist, 90))

    res_scale = 100.0 / DELR
    wf_eff = np.zeros((NROW, NCOL), dtype=np.float64)
    if w_used > 0:
        from scipy.ndimage import maximum_filter
        mf_size = 2 * max(2, int(round(2.0 * res_scale))) + 1
        wf_local = maximum_filter(well_p90, size=mf_size)
        wf_mask = (wf_local > 0.0).astype(np.float64)
        wf_num = gaussian_filter(wf_local, sigma=2.5 * res_scale)
        wf_den = gaussian_filter(wf_mask, sigma=2.5 * res_scale)
        wf_norm = np.where(wf_den > 0.05, wf_num / np.maximum(wf_den, 1e-6), 0.0)
        wf_blend = np.clip((wf_den - 0.05) / 0.35, 0.0, 1.0)
        wf_smooth = wf_norm * wf_blend
        wf_eff = wf_smooth * np.clip(taper * 1.15, 0.0, 1.0)
        wf_eff = np.where(d_tte_m < 2000.0, np.minimum(wf_eff, b_tte_dip), wf_eff)

    b_alluv = gaussian_filter(np.maximum(b_prior, 0.85 * wf_eff), sigma=(400.0 / DELR))
    b_alluv[base_zone >= 5] = np.minimum(b_alluv[base_zone >= 5], 12.0)
    b_alluv[butte_mask] = 10.0
    b_alluv = np.clip(b_alluv, 10.0, 260.0)
    b_alluv[~active] = 10.0
    b_alluv = b_alluv.astype(np.float32)
    print(
        f"[STRAT-M10b] Bounded Half-Graben + Matern-3/2 ({len(kept_anchors)} bedrock anchors, Lc={lc_m:.0f}m) "
        f"+ Tte 2.8deg dip ({int(tte_mask.sum()):,} Tte cells) + {w_used} p90 borehole constraints: "
        f"active range={b_alluv[active].min():.1f}..{b_alluv[active].max():.1f} m "
        f"(median={float(np.median(b_alluv[active])):.1f} m)"
    )
    return b_alluv


def build_alluvial_thickness(
    data_dir: Path,
    top_m: np.ndarray,
    base_zone: np.ndarray,
    butte_mask: np.ndarray,
    active: np.ndarray,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    to_utm: pyproj.Transformer,
    m9_physics: bool = False,
    m10_grid: bool = False,
    m10b_grid: bool = False,
    m10_priors_dir: Path | None = None,
    geol_idx: np.ndarray | None = None,
    palette: list[dict[str, str]] | None = None,
) -> np.ndarray:
    """Build smooth Nolan & Miller (1995) / Nolan et al. (1998) valley-fill thickness B_alluv_m (m),
    floored by nearby cleaned alluvial well depths + 15 m (12 m in M10; bounded half-graben in M10b)."""
    if m10b_grid:
        assert geol_idx is not None and palette is not None, "geol_idx and palette required for --m10b-grid"
        return compute_m10b_alluvial_base_depth(
            data_dir=data_dir,
            base_zone=base_zone,
            geol_idx=geol_idx,
            palette=palette,
            butte_mask=butte_mask,
            active=active,
            x_2d=x_2d,
            y_2d=y_2d,
            to_utm=to_utm,
            m10_priors_dir=m10_priors_dir,
        )
    if m10_grid:
        # M10: Load AMT/TDEM soundings directly from basin_thickness_and_stratigraphy_priors.json
        # (WRIR 95-4204 Table 6 + Nolan et al. 1998; ZERO hardcoded sill_box!)
        p_dir = m10_priors_dir or Path("/hd2/data/powjh-water-map/inputs/m10_science_priors")
        bt_path = p_dir / "basin_thickness_and_stratigraphy_priors.json"
        bt_doc = json.loads(bt_path.read_text(encoding="utf-8"))
        soundings = bt_doc.get("amt_tdem_soundings") or []
        if len(soundings) < 6:
            raise RuntimeError(f"Expected >= 6 AMT/TDEM soundings in {bt_path}, found {len(soundings)}")
        cx = np.array([float(s["utm_e_m"]) for s in soundings], dtype=np.float64)
        cy = np.array([float(s["utm_n_m"]) for s in soundings], dtype=np.float64)
        c_b = np.clip(np.array([float(s["aquifer_base_best_m"]) for s in soundings], dtype=np.float64), 25.0, 250.0)
        rbf = RBFInterpolator(
            np.column_stack([cx / 1000.0, cy / 1000.0]),
            c_b,
            kernel="thin_plate_spline",
            smoothing=2.0,
        )
        xy_km = np.column_stack([x_2d.ravel() / 1000.0, y_2d.ravel() / 1000.0])
        b_reg = np.clip(rbf(xy_km).reshape(NROW, NCOL), 25.0, 250.0)

        # Taper smoothly to 10-15 m within 500 m of mapped bedrock/Teewinot/butte outcrops
        # (Exclude Quaternary colluvium Qc/Qls which sits on top of valley alluvium!)
        bedrock_mask = (base_zone == 6) | butte_mask | (~active)
        dist_outcrop_m = distance_transform_edt(~bedrock_mask) * DELR
        taper = np.clip(dist_outcrop_m / 500.0, 0.0, 1.0)
        b_alluv = 10.0 + (b_reg - 10.0) * np.sqrt(taper)

        wells_doc = json.loads((data_dir / "wells.geojson").read_text(encoding="utf-8"))
        well_floor = np.zeros((NROW, NCOL), dtype=np.float64)
        w_used = 0
        for feat in wells_doc.get("features") or []:
            p = feat.get("properties") or {}
            d_ft = p.get("total_depth_ft")
            if d_ft is None or float(d_ft) <= 0.0 or float(d_ft) > 950.0:
                continue
            lon, lat = feat["geometry"]["coordinates"][:2]
            ux, uy = to_utm.transform(float(lon), float(lat))
            c = int((ux - X_MIN) / DELR)
            r = int((Y_MAX - uy) / DELC)
            if 0 <= r < NROW and 0 <= c < NCOL and active[r, c] and (not butte_mask[r, c]) and base_zone[r, c] <= 4:
                d_m = min(float(d_ft) * FT_TO_M + 15.0, 260.0)
                if d_m > well_floor[r, c]:
                    well_floor[r, c] = d_m
                    w_used += 1

        res_scale = 100.0 / DELR
        if w_used > 0:
            from scipy.ndimage import maximum_filter
            # Normalized dilation/smoothing so real alluvial boreholes are NOT diluted by surrounding zeros!
            mf_size = 2 * max(2, int(round(2.5 * res_scale))) + 1
            wf_local = maximum_filter(well_floor, size=mf_size)
            wf_mask = (wf_local > 0.0).astype(np.float64)
            wf_num = gaussian_filter(wf_local, sigma=2.5 * res_scale)
            wf_den = gaussian_filter(wf_mask, sigma=2.5 * res_scale)
            # Blend normalized well floor smoothly where well support exists (wf_den > 0.05)
            wf_norm = np.where(wf_den > 0.05, wf_num / np.maximum(wf_den, 1e-6), 0.0)
            wf_blend = np.clip((wf_den - 0.05) / 0.35, 0.0, 1.0)
            wf_eff = wf_norm * wf_blend
            b_alluv = np.where((base_zone <= 4) & (~butte_mask) & active, np.maximum(b_alluv, wf_eff), b_alluv)

        b_alluv = gaussian_filter(b_alluv, sigma=1.8 * res_scale)
        b_alluv = np.where(bedrock_mask, np.minimum(b_alluv, 15.0), b_alluv)
        b_alluv = np.clip(b_alluv, 10.0, 260.0).astype(np.float32)
        print(
            f"[STRAT-M10] AMT/TDEM ({len(soundings)} soundings, smoothing=2.0, 500m bedrock taper, zero sill_box) + "
            f"{w_used} normalized well-depth floors: active range={b_alluv[active].min():.1f}..{b_alluv[active].max():.1f} m "
            f"(median={float(np.median(b_alluv[active])):.1f} m)"
        )
        return b_alluv

    # Control points (lon, lat, thickness_m) from Nolan & Miller (1995) / Nolan et al. (1998)
    ctrl_pts = [
        # Mid-valley & Wilson deep graben fill (~200-245 m)
        (-110.875, 43.500, 225.0),  # Wilson
        (-110.855, 43.525, 240.0),  # Fish Creek / West Bank mid-valley
        (-110.835, 43.560, 215.0),  # Aspens / Teton Village bench
        (-110.840, 43.470, 200.0),  # South Wilson / Fall Creek fan
        (-110.820, 43.435, 175.0),  # South Fall Creek
        # Gros Ventre confluence & airport outwash terrace (~140-175 m)
        (-110.790, 43.540, 140.0),  # Gros Ventre confluence
        (-110.745, 43.600, 165.0),  # Jackson Hole Airport terrace
        (-110.715, 43.650, 155.0),  # Moose throat
        (-110.675, 43.625, 110.0),  # Kelly / east GV bench
        # Town of Jackson & Flat Creek (~130-155 m)
        (-110.765, 43.480, 145.0),  # Jackson Town Square
        (-110.750, 43.510, 130.0),  # Elk Refuge / Flat Creek
        (-110.785, 43.420, 135.0),  # South Park / Pub Place
        (-110.770, 43.375, 105.0),  # Lower South Park
        # Tapering toward Hoback Junction & narrows (~30-55 m)
        (-110.733, 43.326, 45.0),   # Hoback Junction
        (-110.755, 43.290, 32.0),   # Snake canyon below Hoback Jct
        (-110.775, 43.252, 30.0),   # Hoback south narrows
        (-110.640, 43.290, 35.0),   # Hoback River valley east
    ]
    c_lon = np.array([p[0] for p in ctrl_pts], dtype=np.float64)
    c_lat = np.array([p[1] for p in ctrl_pts], dtype=np.float64)
    c_b = np.array([p[2] for p in ctrl_pts], dtype=np.float64)
    cx, cy = to_utm.transform(c_lon, c_lat)

    rbf = RBFInterpolator(
        np.column_stack([cx / 1000.0, cy / 1000.0]),
        c_b,
        kernel="thin_plate_spline",
        smoothing=1.5,
    )
    xy_km = np.column_stack([x_2d.ravel() / 1000.0, y_2d.ravel() / 1000.0])
    b_reg = rbf(xy_km).reshape(NROW, NCOL)
    b_reg = np.clip(b_reg, 25.0, 250.0)

    # Taper smoothly toward bedrock outcrops & bedrock buttes (10 m at bedrock)
    bedrock_mask = (base_zone == 6) | butte_mask | (~active)
    dist_bedrock_m = distance_transform_edt(~bedrock_mask) * DELR
    taper = np.clip(dist_bedrock_m / 900.0, 0.0, 1.0)
    b_alluv = 10.0 + (b_reg - 10.0) * np.sqrt(taper)

    # Floor by nearby cleaned alluvial well depths + 15 m (using cleaned wells.geojson!)
    wells_doc = json.loads((data_dir / "wells.geojson").read_text(encoding="utf-8"))
    well_floor = np.zeros((NROW, NCOL), dtype=np.float64)
    w_used = 0
    for feat in wells_doc.get("features") or []:
        p = feat.get("properties") or {}
        d_ft = p.get("total_depth_ft")
        if d_ft is None or float(d_ft) <= 0.0 or float(d_ft) > 950.0:
            continue
        lon, lat = feat["geometry"]["coordinates"][:2]
        ux, uy = to_utm.transform(float(lon), float(lat))
        c = int((ux - X_MIN) / DELR)
        r = int((Y_MAX - uy) / DELC)
        if 0 <= r < NROW and 0 <= c < NCOL and active[r, c] and (not butte_mask[r, c]) and base_zone[r, c] <= 4:
            d_m = min(float(d_ft) * FT_TO_M + 15.0, 260.0)
            if d_m > well_floor[r, c]:
                well_floor[r, c] = d_m
                w_used += 1

    # Gently dilate/smooth well-depth floor within ~300 m in alluvial valley fill
    res_scale = 100.0 / DELR
    if w_used > 0:
        from scipy.ndimage import maximum_filter
        mf_size = 2 * max(1, int(round(res_scale))) + 1
        wf_local = maximum_filter(well_floor, size=mf_size)
        wf_smooth = gaussian_filter(wf_local, sigma=2.5 * res_scale)
        b_alluv = np.where((base_zone <= 4) & (~butte_mask) & active, np.maximum(b_alluv, wf_smooth), b_alluv)

    b_alluv = gaussian_filter(b_alluv, sigma=2.0 * res_scale)
    b_alluv = np.where(bedrock_mask, np.minimum(b_alluv, 15.0), b_alluv)
    if m9_physics:
        # K-05 (M9): Blacktail Butte - East Gros Ventre Butte structural bedrock/Teewinot sill
        # across r=136..156, c=118..160 (scaled to active resolution) shoals b_alluv_m to 18.0 m
        # so L2-L4 transition to low-K Zone 5/6 beneath the lower Gros Ventre upwelling reach.
        r0_s = int(round(136 * res_scale))
        r1_s = min(NROW, int(round(157 * res_scale)))
        c0_s = int(round(118 * res_scale))
        c1_s = min(NCOL, int(round(161 * res_scale)))
        sill_box = np.zeros((NROW, NCOL), dtype=np.float64)
        sill_box[r0_s:r1_s, c0_s:c1_s] = 1.0
        sill_w = gaussian_filter(sill_box, sigma=1.8 * res_scale)
        sill_w = np.clip(sill_w / max(float(sill_w.max()), 1e-6), 0.0, 1.0)
        b_alluv = b_alluv * (1.0 - sill_w) + np.minimum(b_alluv, 18.0) * sill_w
        print(
            f"[STRAT-M9] Applied Zenith structural sill (r={r0_s}..{r1_s - 1}, c={c0_s}..{c1_s - 1}): "
            f"median B_alluv_m in sill={float(np.median(b_alluv[r0_s:r1_s, c0_s:c1_s])):.1f} m"
        )
    b_alluv = np.clip(b_alluv, 10.0, 260.0).astype(np.float32)
    print(
        f"[STRAT] B_alluv_m (from {w_used} alluvial well-depth constraints): "
        f"active range={b_alluv[active].min():.1f}..{b_alluv[active].max():.1f} m "
        f"(median={float(np.median(b_alluv[active])):.1f} m)"
    )
    return b_alluv


def build_zones_3d(
    base_zone: np.ndarray,
    geol_idx: np.ndarray,
    palette: list[dict[str, str]],
    active: np.ndarray,
    butte_mask: np.ndarray,
    x_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    snake_x_row: np.ndarray,
    b_alluv_m: np.ndarray,
    top_m: np.ndarray,
    botm_m: np.ndarray,
    z_riv_floor: np.ndarray,
    dist_to_core_m: np.ndarray,
    riv_cells: np.ndarray | None = None,
    m9_physics: bool = False,
    m10_grid: bool = False,
    m10b_grid: bool = False,
    data_dir: Path | None = None,
    to_utm: pyproj.Transformer | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build 6x490x355 hydrogeologic zone_id map (0=inactive, 1..9=physical zones)."""
    # Identify exact Qtg symbols for JAC terrace detection & Ql windblown loess cap
    qtg_idxs = {i for i, p in enumerate(palette) if p["symbol"] in ("Qtg", "Qt")}
    is_qtg = np.isin(geol_idx, list(qtg_idxs))
    ql_idxs = {i for i, p in enumerate(palette) if p["symbol"] == "Ql"}
    is_ql = np.isin(geol_idx, list(ql_idxs)) if ql_idxs else np.zeros((NROW, NCOL), dtype=bool)
    # Valley-bench Ql loess (1-5 m surficial silt over Pinedale outwash/terrace gravel; WSEO yields 25-650 gpm):
    # keep L1 as Zone 4 (surficial loess cap / vadose lag), transition L2-L5 to Zone 3 terrace gravel.
    sub_loess_terrace = active & is_ql & (~butte_mask) & (top_m < z_riv_floor + 60.0)

    surf_zone = base_zone.copy()

    # Zone 7: JAC Pinedale Glacial Outwash Terrace (Qtg in airport-Golf&Tennis-Moose east-bank box)
    jw, js, je, jn = JAC_TERRACE_BOX
    east_of_snake = x_2d >= (snake_x_row[:, None] - 50.0)
    jac_box = (lon_2d >= jw) & (lon_2d <= je) & (lat_2d >= js) & (lat_2d <= jn)
    zone7_mask = active & jac_box & east_of_snake & (~butte_mask) & (is_qtg | (base_zone == 3))
    surf_zone[zone7_mask] = 7

    # Zone 8: West Bank / Fish Creek Alluvium (Class 1/2/3 west of Snake River)
    ww, ws, we, wn = WEST_BANK_BOX
    west_of_snake = x_2d < (snake_x_row[:, None] - 50.0)
    wb_box = (lon_2d >= ww) & (lon_2d <= we) & (lat_2d >= ws) & (lat_2d <= wn)
    zone8_mask = active & wb_box & west_of_snake & (~butte_mask) & np.isin(base_zone, [1, 2, 3])
    surf_zone[zone8_mask] = 8

    # M6 mountain-flank hydrostratigraphic mask (strictly DEM + WSGS geology, zero well leakage):
    # Thin colluvial/canyon-gravel skin in L1-L2 over tight fractured bedrock (Zone 6) in L3-L6.
    is_mtn_flank = (
        active
        & (~butte_mask)
        & ((top_m > z_riv_floor + 60.0) | ((dist_to_core_m > 350.0) & (base_zone >= 5)))
    )

    # Construct 6-layer zone_id
    zone_id = np.zeros((NLAY, NROW, NCOL), dtype=np.int16)
    alluvial_surf = np.isin(surf_zone, [1, 2, 3, 4, 7, 8])

    for k in range(NLAY):
        layer_top = top_m if k == 0 else botm_m[k - 1]
        layer_mid_depth = top_m - 0.5 * (layer_top + botm_m[k])

        if k == 0:
            z_k = surf_zone.copy()
            # Cap high mountain-canyon alluvium (narrow gravel) to Zone 3 rather than valley-floor Zone 1/2/8
            high_canyon_alluv = is_mtn_flank & (top_m > z_riv_floor + 70.0) & np.isin(z_k, [1, 2, 8])
            z_k[high_canyon_alluv] = 3
            # Layer 1 on bedrock buttes: thin weathered skin (zone 5)
            z_k[butte_mask] = 5
        elif k in (1, 2, 3):
            z_k = surf_zone.copy()
            # Valley-bench Ql loess is a thin surficial veneer over coarse Pinedale terrace gravel (Zone 3)
            z_k[sub_loess_terrace] = 3
            # Where shallow valley margin / Hoback narrows has thin alluvium, transition below B_alluv_m
            below_alluv = alluvial_surf & (layer_mid_depth > b_alluv_m)
            z_k[below_alluv] = 5
            deep_below = alluvial_surf & (layer_mid_depth > b_alluv_m + 35.0)
            z_k[deep_below] = 6
            # Mountain flanks: L2 is weathered rock/colluvium (Zone 5 if base<=5 else 6); L3-L4 are bedrock (Zone 6)
            if k == 1:
                z_k[is_mtn_flank] = np.where(base_zone[is_mtn_flank] <= 5, 5, 6)
            else:
                z_k[is_mtn_flank] = 6
            # Layers 2-4 on bedrock buttes: tight bedrock zone 9!
            z_k[butte_mask] = 9
        elif k == 4:
            # Layer 5 (M7): inherit coarse valley alluvium where layer_mid_depth <= b_alluv_m;
            # transition to Zone 5 (basin fill) below b_alluv_m and Zone 6 > b_alluv_m + 45 m.
            # Keep Zone 7 (JAC L2 outwash) as Zone 5 below its pre-Pinedale L3-L4 till floor.
            z_k = np.where(base_zone == 6, 6, 5).astype(np.int16)
            inherit_l5 = alluvial_surf & (surf_zone != 7) & (layer_mid_depth <= b_alluv_m)
            z_k[inherit_l5] = np.where(sub_loess_terrace[inherit_l5], 3, surf_zone[inherit_l5])
            z_k[alluvial_surf & (layer_mid_depth > b_alluv_m + 45.0)] = 6
            z_k[is_mtn_flank] = 6
            z_k[butte_mask] = 9
        else:
            # Layer 6: deep bedrock base (zone 6), keeping zone 9 in butte columns
            z_k = np.full((NROW, NCOL), 6, dtype=np.int16)
            z_k[butte_mask] = 9

        z_k[~active] = 0
        zone_id[k] = z_k

    kh_prior_mult_3d = np.ones((NLAY, NROW, NCOL), dtype=np.float32)
    kv_aniso_mult_3d = np.ones((NLAY, NROW, NCOL), dtype=np.float32)
    # Basin-wide Sy prior (used when m10_grid=True; populated cleanly by zone & lithology)
    sy_prior_3d = np.full((NLAY, NROW, NCOL), 0.15, dtype=np.float32)
    m10_like = bool(m10_grid or m10b_grid)
    m9_zone_meta: dict[str, Any] = {
        "m9_physics": bool(m9_physics),
        "m10_grid": bool(m10_grid),
        "m10b_grid": bool(m10b_grid),
    }

    if m10_like:
        res_scale = 100.0 / DELR
        dh_riv = top_m.astype(np.float64) - z_riv_floor.astype(np.float64)

        def _sym_mask(syms: set[str]) -> np.ndarray:
            idxs = [i for i, pe in enumerate(palette) if pe.get("symbol") in syms]
            return np.isin(geol_idx, idxs) if idxs else np.zeros((NROW, NCOL), dtype=bool)

        # 1-cell RIV collar across all mainstem rivers (gid 1..7)
        riv_mask_main = np.zeros((NROW, NCOL), dtype=bool)
        if riv_cells is not None and len(riv_cells) > 0:
            mr = riv_cells[riv_cells[:, 2] <= 7]
            if len(mr) > 0:
                riv_mask_main[mr[:, 0].astype(int), mr[:, 1].astype(int)] = True
        riv_collar_1 = binary_dilation(riv_mask_main, iterations=max(1, int(round(res_scale))))

        is_fine_veneer = _sym_mask({"Qfp", "Qs", "Qwl", "Ql"})
        is_perched_terr = _sym_mask({"Qag", "Qt"})
        is_periph_fan = _sym_mask({"Qf"})
        is_bull_lake_till = _sym_mask({"Qg", "Qg2", "Qg2+Qc", "Qg3", "Qg4", "Qgt", "QTgd", "QTg", "Tg1"})
        is_colluv_wall = _sym_mask({"Qc", "Qls", "Qlso", "Qlsoo", "Qlsy", "Qlg", "Qlt", "Qta", "Qtf"})
        is_teewinot = _sym_mask({"Tte", "Ttec", "Ttem"})

        # A. Elevated Terrace-Margin & Peripheral Fan Valley Fill (3.5 <= dh_riv <= 60 m outside 1-cell riv_collar)
        # Strictly uniform basin-wide WSGS geology + DEM dh_riv rule (ZERO lat/lon boxes!)
        upland_glacial_teewinot = active & (np.isin(base_zone, [4, 5]) | is_bull_lake_till | is_teewinot)
        dist_upland_m = distance_transform_edt(~upland_glacial_teewinot) * DELR
        perched_terr_mask = (
            active
            & (~butte_mask)
            & (~riv_collar_1)
            & is_perched_terr
            & (dh_riv >= 3.5)
            & (dh_riv <= 60.0)
            & (dist_upland_m <= 1200.0)
        )
        periph_fan_mask = (
            active
            & (~butte_mask)
            & (~riv_collar_1)
            & is_periph_fan
            & (dh_riv >= 3.5)
            & (dh_riv <= 60.0)
        )
        n_terr_reclass = 0
        for k in (0, 1, 2):
            reclass_t = perched_terr_mask & np.isin(zone_id[k], [1, 2, 3])
            zone_id[k, reclass_t] = 4
            n_terr_reclass += int(reclass_t.sum())
            kh_prior_mult_3d[k, perched_terr_mask & (zone_id[k] == 4)] = 0.45  # ~6.3 m/d = 20.7 ft/d fine terrace drift
            fan_z3 = periph_fan_mask & (zone_id[k] == 3)
            kh_prior_mult_3d[k, fan_z3] = np.minimum(kh_prior_mult_3d[k, fan_z3], 0.35)

        # L2/L3 clay-rich Tertiary/basin-fill aquitard anisotropy where underlain by Zone 5/6 or near Teewinot
        dist_tte_m = distance_transform_edt(~(active & is_teewinot)) * DELR if is_teewinot.any() else np.full((NROW, NCOL), 1e6)
        underlain_tert = (perched_terr_mask | periph_fan_mask) & ((zone_id[3] >= 5) | (dist_tte_m <= 1200.0))
        kv_aniso_mult_3d[2, underlain_tert] = np.minimum(kv_aniso_mult_3d[2, underlain_tert], 0.30)

        # B. Bull Lake & Pre-Pinedale Glacial Till / Moraines (Pierce PP 1835) on valley/bench (dh_riv <= 60 m;
        # avoid double-damping >60 m upland moraines which already receive 0.25x in build_kh_kv)
        till_valley = active & (~butte_mask) & is_bull_lake_till & (dh_riv <= 60.0)
        for k in (0, 1, 2):
            m_tk = till_valley & (zone_id[k] == 4)
            kh_prior_mult_3d[k, m_tk] = np.minimum(kh_prior_mult_3d[k, m_tk], 0.30)
            kv_aniso_mult_3d[k, m_tk] = np.minimum(kv_aniso_mult_3d[k, m_tk], 0.25)

        # C. Floodplain, Swamp & Lacustrine Fine Veneer (Qfp, Qs, Qwl, Ql): shallow L0 silt cap (SIR 2009-5160)
        fine_active = active & (~butte_mask) & is_fine_veneer & (dh_riv <= 60.0)
        kv_aniso_mult_3d[0, fine_active] = np.minimum(kv_aniso_mult_3d[0, fine_active], 0.25)

        # D. Basin-Wide Valley-Wall Piedmont Colluvium / Landslide Interfingering (ZERO lat/lon boxes!)
        gy_top, gx_top = np.gradient(top_m.astype(np.float64), DELC, DELR)
        slope_deg = np.degrees(np.arctan(np.hypot(gx_top, gy_top)))
        if m10b_grid and data_dir is not None and to_utm is not None:
            # M10b: Basin-wide mapped range-front piedmont apron from WSGS 24k/100k glacial-till/colluvium,
            # steep bedrock walls (>6 deg), and range-front normal faults (within 600 m of margin/base_zone>=3).
            det_pied_syms = {
                "Qg", "Qg2", "Qg2+Qc", "Qg3", "Qg4", "Qgt", "QTgd", "QTg", "Tg1",
                "Qc", "Qls", "Qlso", "Qlsoo", "Qlsy", "Qlg", "Qlt", "Qta", "Qtf",
            }
            s100_pied_syms = {
                "gbl", "gp", "gc", "g", "ge", "f", "fs", "fsa", "fc", "fdsa",
                "l", "cRs", "csR", "Rcs", "Rsc", "Rcrs", "Rcsr",
            }
            det_pied = _rasterize_geojson_polygons_mask(
                data_dir / "geology_detailed.geojson", ("symbol", "map_unit"), det_pied_syms, to_utm
            ) & (~butte_mask)
            s100_pied = _rasterize_geojson_polygons_mask(
                data_dir / "geology_surficial_100k.geojson", ("map_unit", "symbol"), s100_pied_syms, to_utm
            ) & (base_zone >= 3) & (~butte_mask)
            steep_wall = ((~active) | ((base_zone >= 5) & (slope_deg > 6.0))) & (~butte_mask)
            raw_rf_faults = _rasterize_fault_lines_mask(
                data_dir / "faults.geojson",
                to_utm,
                lambda p: (
                    "normal" in str(p.get("slip_sense", "")).lower()
                    or "normal fault" in str(p.get("name", "")).lower()
                    or any(w in str(p.get("name", "")).lower() for w in ("teton", "phillips", "hoback"))
                ),
            )
            dist_to_margin = distance_transform_edt(~((base_zone >= 3) | (~active))) * DELR
            range_front_fault_mask = raw_rf_faults & (dist_to_margin <= 600.0) & (~butte_mask)
            piedmont_src = det_pied | s100_pied | steep_wall | range_front_fault_mask
            d_pied_m = (
                distance_transform_edt(~piedmont_src) * DELR
                if piedmont_src.any()
                else np.full((NROW, NCOL), 1e6, dtype=np.float64)
            )
            in_piedmont = active & (~butte_mask) & (~riv_mask_main) & (d_pied_m <= 780.0)
            mult_pied = np.where(
                in_piedmont,
                0.065 + 0.935 * (np.clip((d_pied_m - 520.0) / 260.0, 0.0, 1.0) ** 1.3),
                1.0,
            ).astype(np.float32)
            n_piedmont_cells = 0
            for k in (0, 1, 2, 3):
                m_pm = in_piedmont & np.isin(zone_id[k], [1, 2, 3, 7, 8])
                if k == 0:
                    n_piedmont_cells = int(m_pm.sum())
                if m_pm.any():
                    old_kh_m = kh_prior_mult_3d[k, m_pm].copy()
                    new_kh_m = np.minimum(old_kh_m, mult_pied[m_pm])
                    eff_ratio = new_kh_m / np.maximum(old_kh_m, 1e-4)
                    # build_kh_kv computes kv = (kh_base * kh_mult / kh_kv) * kv_aniso_mult;
                    # scaling kv_aniso_mult by (0.45*eff + 0.55)/eff yields kv *= (0.45*eff + 0.55).
                    kv_comp = (0.45 * eff_ratio + 0.55) / np.maximum(eff_ratio, 1e-4)
                    kh_prior_mult_3d[k, m_pm] = new_kh_m
                    kv_aniso_mult_3d[k, m_pm] = kv_aniso_mult_3d[k, m_pm] * kv_comp
            m9_zone_meta["m10b_piedmont_src_cells"] = int(piedmont_src.sum())
            m9_zone_meta["m10b_piedmont_780m_l0_cells"] = int(n_piedmont_cells)
        else:
            valley_wall = active & (np.isin(base_zone, [5, 6]) | is_colluv_wall) & (slope_deg > 8.0)
            d_wall_m = distance_transform_edt(~valley_wall) * DELR if valley_wall.any() else np.full((NROW, NCOL), 1e6)
            in_piedmont = active & (~butte_mask) & (d_wall_m <= 450.0) & (~riv_mask_main)
            # Smooth transition from 0.25 at d=0 to 1.00 at d=450 m with 180 m e-folding length
            norm_exp = 1.0 - math.exp(-450.0 / 180.0)
            piedmont_mult = np.where(
                in_piedmont,
                0.25 + 0.75 * np.clip((1.0 - np.exp(-d_wall_m / 180.0)) / norm_exp, 0.0, 1.0),
                1.0,
            ).astype(np.float32)
            n_piedmont_cells = 0
            for k in (0, 1, 2):
                m_pm = in_piedmont & np.isin(zone_id[k], [1, 2, 3, 8])
                if k == 0:
                    n_piedmont_cells = int(m_pm.sum())
                kh_prior_mult_3d[k, m_pm] = np.minimum(kh_prior_mult_3d[k, m_pm], piedmont_mult[m_pm])

        # E. Basin-Wide Lithologic Specific Yield sy_prior_3d (ZERO lat >= 43.535 threshold!)
        sy_base_by_lay = (0.19, 0.19, 0.18, 0.15, 0.10, 0.05)
        for k in range(NLAY):
            zk = zone_id[k]
            sy_k = np.full((NROW, NCOL), sy_base_by_lay[k], dtype=np.float32)
            if k <= 1:
                sy_k[(zk == 1) | (zk == 2)] = 0.21
                sy_k[zk == 3] = 0.19
                sy_k[zk == 4] = 0.14
                sy_k[zk == 5] = 0.10
                sy_k[(zk == 6) | (zk == 9)] = 0.03
                sy_k[zk == 7] = 0.18
                sy_k[zk == 8] = 0.18
                # Tie Sy = 0.15 directly to mapped Qfp/Qs/Qwl/Ql polygons basin-wide in L0 (and Qfp/Qs in L1)
                if k == 0:
                    sy_k[fine_active] = 0.15
                else:
                    sy_k[active & (~butte_mask) & _sym_mask({"Qfp", "Qs", "Qwl"})] = 0.15
                # Bull Lake glacial till Sy = 0.13
                sy_k[till_valley & (zk == 4)] = 0.13
            elif k == 2:
                sy_k[(zk == 1) | (zk == 2)] = 0.20
                sy_k[zk == 3] = 0.19
                sy_k[zk == 4] = 0.14
                sy_k[zk == 5] = 0.10
                sy_k[(zk == 6) | (zk == 9)] = 0.03
                sy_k[zk == 7] = 0.18
                sy_k[zk == 8] = 0.18
            else:
                sy_k[(zk == 6) | (zk == 9)] = 0.03
            sy_prior_3d[k] = sy_k

        m9_zone_meta.update({
            "m10_perched_terrace_2d_cells": int(perched_terr_mask.sum()),
            "m10_perched_terrace_reclass_l0_l2": int(n_terr_reclass),
            "m10_peripheral_fan_2d_cells": int(periph_fan_mask.sum()),
            "m10_bull_lake_till_valley_2d_cells": int(till_valley.sum()),
            "m10_fine_veneer_l0_cells": int(fine_active.sum()),
            "m10_valley_wall_piedmont_cells": int(n_piedmont_cells),
            "m10_underlain_tertiary_kv_cells": int(underlain_tert.sum()),
        })
        print(
            f"[ZONE-M10] Basin-wide WSGS+DEM hydrofacies (zero lat/lon boxes): "
            f"perched_terr={int(perched_terr_mask.sum()):,} (reclass={n_terr_reclass:,}) | "
            f"periph_fan={int(periph_fan_mask.sum()):,} | till_val={int(till_valley.sum()):,} | "
            f"fine_Qfp/Qs/Qwl/Ql={int(fine_active.sum()):,} (Sy=0.15, L0 Kv=0.25x) | "
            f"piedmont_450m={n_piedmont_cells:,}"
        )

    if m9_physics:
        res_scale = 100.0 / DELR
        # 1. K-04: Northern Gros Ventre terrace-margin fine glaciofluvial / Bull Lake-Pinedale facies
        # Strictly WSGS geology + DEM height above z_riv_floor (ZERO well coordinates!)
        gv_riv_mask = np.zeros((NROW, NCOL), dtype=bool)
        if riv_cells is not None and len(riv_cells) > 0:
            gv_rows = riv_cells[riv_cells[:, 2] == 3]
            if len(gv_rows) > 0:
                gv_riv_mask[gv_rows[:, 0].astype(int), gv_rows[:, 1].astype(int)] = True
        gv_riv_collar = binary_dilation(gv_riv_mask, iterations=max(1, int(round(res_scale))))
        gv_terrace_syms = {"Qag", "Qtg", "Qg2", "Qlb", "Qf", "Qc", "Qfp"}
        gv_sym_idxs = [i for i, pe in enumerate(palette) if pe.get("symbol") in gv_terrace_syms]
        is_gv_sym = np.isin(geol_idx, gv_sym_idxs) if gv_sym_idxs else np.zeros((NROW, NCOL), dtype=bool)
        gv_terrace_till_mask = (
            active
            & (~butte_mask)
            & east_of_snake
            & (lat_2d >= 43.612)
            & (lon_2d >= -110.655)
            & (~gv_riv_collar)
            & ((top_m - z_riv_floor) >= 3.2)
            & is_gv_sym
        )
        # Reclassify Zone 1/2/3 in L0-L2 on gv_terrace_till_mask -> Zone 4 (fine glaciofluvial drift)
        # and set kh_prior_mult_3d so prior kh = 3.6 m/d (11.8 ft/d) assuming k4=14.0 m/d (avoid double-damping >60m upland moraines)
        k4_ref_mult = float(3.6 / 14.0)  # 0.25714 -> 3.6 m/d = 11.8 ft/d
        not_upland_z4 = top_m <= (z_riv_floor + 60.0)
        n_k04_reclass = 0
        for k in (0, 1, 2):
            reclass_k = gv_terrace_till_mask & np.isin(zone_id[k], [1, 2, 3])
            zone_id[k, reclass_k] = 4
            n_k04_reclass += int(reclass_k.sum())
            set_prior_k = gv_terrace_till_mask & (zone_id[k] == 4) & not_upland_z4
            kh_prior_mult_3d[k, set_prior_k] = k4_ref_mult
        # L2/L3 clay-rich upper Teewinot aquitard anisotropy (kh/kv ~ 30 via 0.30x Kv mult on k=2)
        kv_aniso_mult_3d[2, gv_terrace_till_mask] = 0.30

        # 2. WB-08: Western Wilson piedmont / landslide-toe low-K taper (interfingered colluvium/overbank facies)
        west_margin_wall = (
            active
            & west_of_snake
            & (lat_2d >= 43.480)
            & (lat_2d <= 43.525)
            & (lon_2d <= -110.865)
            & np.isin(base_zone, [4, 5, 6])
        )
        dist_west_margin_m = distance_transform_edt(~west_margin_wall) * DELR
        # Smooth latitude envelope over 43.485..43.520 (0.005 deg fade at N/S edges)
        lat_env = np.clip((lat_2d - 43.482) / 0.005, 0.0, 1.0) * np.clip((43.523 - lat_2d) / 0.005, 0.0, 1.0)
        # Confine piedmont low-K transition strictly to <= 700 m from western valley wall:
        # mult = 0.14 (~58 m/d = 190 ft/d) for d <= 520 m, tapering smoothly to 1.0 by d = 700 m
        # so western Wilson (TCT-A4/A5 at 538-608 m) sits in the transition without damming TCT-A3 (1,217 m)!
        u_w = np.clip((dist_west_margin_m - 520.0) / 180.0, 0.0, 1.0)
        taper_w = 0.14 + 0.86 * (u_w ** 1.2)
        wilson_mult = 1.0 - lat_env * (1.0 - taper_w)
        wilson_mask = active & west_of_snake & (zone_id[0] == 8) & (wilson_mult < 0.999)
        for k in (0, 1, 2):
            apply_w = wilson_mask & (zone_id[k] == 8)
            kh_prior_mult_3d[k, apply_w] = np.minimum(kh_prior_mult_3d[k, apply_w], wilson_mult[apply_w].astype(np.float32))

        m9_zone_meta.update({
            "k04_gv_terrace_till_2d_cells": int(gv_terrace_till_mask.sum()),
            "k04_reclassified_l0_l2_cells": int(n_k04_reclass),
            "k04_prior_mult": round(k4_ref_mult, 5),
            "k04_l2_l3_kv_aniso_mult": 0.30,
            "wb08_wilson_piedmont_cells": int(wilson_mask.sum()),
            "wb08_min_kh_prior_mult": round(float(kh_prior_mult_3d[0, wilson_mask].min()), 4) if wilson_mask.any() else 1.0,
        })
        print(
            f"[ZONE-M9] K-04 GV terrace-margin till: {int(gv_terrace_till_mask.sum()):,} 2D cells "
            f"(reclassified {n_k04_reclass:,} L0-L2 cells -> Zone 4 @ {k4_ref_mult:.4f}x Kh, 0.30x L3 Kv) | "
            f"WB-08 Wilson piedmont taper: {int(wilson_mask.sum()):,} cells (min mult={m9_zone_meta['wb08_min_kh_prior_mult']})"
        )

    for k in range(NLAY):
        cnt = Counter(zone_id[k][active].tolist())
        print(f"  [ZONE] Layer {k + 1}: {dict(sorted(cnt.items()))}")
    return zone_id, kh_prior_mult_3d, kv_aniso_mult_3d, sy_prior_3d, m9_zone_meta


def build_riv_cells(
    rivers_utm: dict[str, list[LineString]],
    active: np.ndarray,
    top_m: np.ndarray,
    dem_arr: np.ndarray,
    dem_inv: Any,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    to_utm: pyproj.Transformer,
    from_utm: pyproj.Transformer,
    m9_physics: bool = False,
    m10_grid: bool = False,
    m10b_grid: bool = False,
    base_zone: np.ndarray | None = None,
    geol_idx: np.ndarray | None = None,
    palette: list[dict[str, str]] | None = None,
    tucker_ranch_json: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Rasterize the 5 valley rivers into 7 stream groups with exact 10m DEM
    thalweg extraction, monotonic downstream profiles, and verified chainage."""

    def _cell_min_dem_m(r: int, c: int, lines_union: Any) -> tuple[float, float]:
        """Compute minimum 10m DEM thalweg elevation (m) inside 100m cell (r, c)
        near the river polyline, plus exact polyline length inside cell."""
        x0 = X_MIN + c * DELR
        x1 = x0 + DELR
        y1 = Y_MAX - r * DELC
        y0 = y1 - DELC
        cbox = shapely_box(x0, y0, x1, y1)
        inter = lines_union.intersection(cbox)
        cell_len = float(np.clip(inter.length, 0.4 * DELR, 2.0 * DELR)) if not inter.is_empty else float(DELR)

        # Sample dense 10m grid (10x10 @ 100m, 5x5 @ 50m) inside cell
        n_sub = max(2, int(round(DELR / 10.0)))
        sub_step = DELR / n_sub
        sub_x = x0 + (np.arange(n_sub) + 0.5) * sub_step
        sub_y = y1 - (np.arange(n_sub) + 0.5) * sub_step
        sx, sy = np.meshgrid(sub_x, sub_y)
        slon, slat = from_utm.transform(sx, sy)
        cf, rf = dem_inv * (slon, slat)
        elevs = map_coordinates(dem_arr, [rf - 0.5, cf - 0.5], order=1, mode="nearest")

        # Prefer pixels near the river line inside the cell to capture true channel thalweg
        if not inter.is_empty:
            buf = inter.buffer(min(35.0, 0.45 * DELR))
            near = shapely.contains_xy(buf, sx, sy)
            if near.any():
                # 5th percentile of near-channel 10m pixels avoids single-pixel DEM noise while hitting thalweg
                return float(np.percentile(elevs[near], 5)), cell_len
        return float(np.percentile(elevs, 5)), cell_len

    def _order_cells_downstream(
        cells: list[tuple[int, int]],
        upstream_score_fn,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Order rasterized river cells from upstream -> downstream via Dijkstra
        along the 8-connected river cell graph starting from the upstreammost cell."""
        cell_set = set(cells)
        # Pick upstreammost cell (highest upstream_score)
        start = max(cells, key=upstream_score_fn)

        # Build connected components in case a tiny 1-cell diagonal gap exists; bridge gaps greedily
        dist: dict[tuple[int, int], float] = {start: 0.0}
        pq: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        unvisited = set(cell_set)

        while unvisited:
            while pq:
                d, cur = heapq.heappop(pq)
                if cur not in unvisited:
                    continue
                unvisited.remove(cur)
                r, c = cur
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nb = (r + dr, c + dc)
                        if nb in unvisited:
                            step = math.hypot(dr * DELC, dc * DELR)
                            nd = d + step
                            if nd < dist.get(nb, float("inf")):
                                dist[nb] = nd
                                heapq.heappush(pq, (nd, nb))
            if unvisited:
                # Bridge nearest unvisited cell to already-visited set
                vis_list = [p for p in cell_set if p not in unvisited]
                best_pair = None
                best_gap = float("inf")
                for u in unvisited:
                    for v in vis_list:
                        g = math.hypot((u[0] - v[0]) * DELC, (u[1] - v[1]) * DELR)
                        if g < best_gap:
                            best_gap = g
                            best_pair = (u, v)
                u, v = best_pair
                dist[u] = dist[v] + best_gap
                heapq.heappush(pq, (dist[u], u))

        ordered = sorted(cells, key=lambda rc: (dist[rc], -upstream_score_fn(rc)))
        d_arr = np.array([dist[rc] for rc in ordered], dtype=np.float64)
        max_d = max(float(d_arr.max()), 1.0)
        chain_frac = d_arr / max_d
        return ordered, chain_frac

    # Process rivers in priority order (Snake first, then Gros Ventre & Hoback, then Flat & Fish)
    # so receiving river owns confluence cells (zero duplicate (r, c) cells!)
    river_specs = [
        # (river_key, upstream_score_fn)
        ("snake", lambda rc: float(y_2d[rc[0], rc[1]])),  # North (Moose) -> South (Hoback)
        ("gros_ventre", lambda rc: float(x_2d[rc[0], rc[1]]) + 0.35 * float(y_2d[rc[0], rc[1]])),  # ENE -> WSW
        ("hoback", lambda rc: float(x_2d[rc[0], rc[1]]) - 0.5 * float(y_2d[rc[0], rc[1]])),  # SE -> NW
        ("flat_creek", lambda rc: float(x_2d[rc[0], rc[1]]) + float(y_2d[rc[0], rc[1]])),  # NE (Elk Refuge) -> SW (South Park)
        ("fish_creek", lambda rc: float(y_2d[rc[0], rc[1]])),  # North (Teton Village) -> South (Snake)
    ]

    occupied: dict[tuple[int, int], float] = {}  # (r, c) -> thalweg_m of higher-order river
    rows_out: list[list[float]] = []
    river_meta: dict[str, Any] = {}

    for rkey, score_fn in river_specs:
        lines = rivers_utm[rkey]
        lines_u = unary_union(lines)
        rmask = rasterize_river_mask(lines) & active
        rr, cc = np.nonzero(rmask)
        raw_cells = [(int(r), int(c)) for r, c in zip(rr, cc)]
        if not raw_cells:
            raise RuntimeError(f"No active cells rasterized for river {rkey}")

        ordered, chain_frac = _order_cells_downstream(raw_cells, score_fn)

        # Extract 10m DEM thalweg per cell along ordered stream
        raw_thalweg = np.empty(len(ordered), dtype=np.float64)
        cell_lens = np.empty(len(ordered), dtype=np.float64)
        for i, (r, c) in enumerate(ordered):
            tw, cl = _cell_min_dem_m(r, c, lines_u)
            raw_thalweg[i] = tw
            cell_lens[i] = cl

        # Enforce strict monotonic non-increasing thalweg profile from upstream -> downstream
        # (removes highway bridges / canyon wall spikes cleanly)
        mono_thalweg = np.minimum.accumulate(raw_thalweg)

        # Anchor tributary mouth so thalweg never drops below receiving Snake River thalweg
        confluence_elev = None
        for rc in reversed(ordered):
            if rc in occupied:
                confluence_elev = occupied[rc]
                break
            # Also check immediate 8-neighbors of mouth for receiving river cell
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (rc[0] + dr, rc[1] + dc) in occupied:
                        confluence_elev = occupied[(rc[0] + dr, rc[1] + dc)]
                        break
                if confluence_elev is not None:
                    break
            if confluence_elev is not None:
                break
        if confluence_elev is not None:
            mono_thalweg = np.maximum(mono_thalweg, confluence_elev)
            # Re-assert non-increasing monotonicity after mouth floor
            mono_thalweg = np.minimum.accumulate(mono_thalweg)

        # Assign group_id & emit unique (r, c) cells
        kept_idx = []
        for i, (r, c) in enumerate(ordered):
            if (r, c) in occupied:
                continue
            lat = float(lat_2d[r, c])
            if rkey == "snake":
                gid = 1 if lat >= 43.493 else 2
            elif rkey == "gros_ventre":
                gid = 3
            elif rkey == "fish_creek":
                gid = 4
            elif rkey == "flat_creek":
                lon = float(lon_2d[r, c])
                # M7: Split at National Elk Refuge perennial spring head (lat 43.542); keep east upland canyon in gid=5
                gid = 5 if (lat > 43.542 or lon > -110.680) else 6
            else:
                gid = 7

            gspec = RIV_GROUPS[gid]
            tw = float(mono_thalweg[i])
            rbot = tw - float(gspec["bed_depth_m"])
            occupied[(r, c)] = tw
            kept_idx.append(i)
            rows_out.append([
                float(r),
                float(c),
                float(gid),
                round(tw, 3),
                round(rbot, 3),
                round(float(chain_frac[i]), 5),
                round(float(cell_lens[i]), 2),
                float(gspec["width_m"]),
            ])

        # Record gage chainage positions along this river
        gage_anchors = {}
        for g_id, (glon, glat) in USGS_GAGES.items():
            gx, gy = to_utm.transform(glon, glat)
            d_best = float("inf")
            c_best = None
            for i, (r, c) in enumerate(ordered):
                d = math.hypot(float(x_2d[r, c]) - gx, float(y_2d[r, c]) - gy)
                if d < d_best:
                    d_best = d
                    c_best = (r, c, float(chain_frac[i]), float(mono_thalweg[i]))
            if c_best is not None and d_best < 1500.0:
                gage_anchors[g_id] = {
                    "row": c_best[0],
                    "col": c_best[1],
                    "dist_m": round(d_best, 1),
                    "chainage_frac": round(c_best[2], 5),
                    "thalweg_m": round(c_best[3], 2),
                }

        river_meta[rkey] = {
            "total_ordered_cells": len(ordered),
            "emitted_cells": len(kept_idx),
            "upstream_thalweg_m": round(float(mono_thalweg[0]), 2),
            "downstream_thalweg_m": round(float(mono_thalweg[-1]), 2),
            "total_drop_m": round(float(mono_thalweg[0] - mono_thalweg[-1]), 2),
            "gage_anchors": gage_anchors,
        }

        if m9_physics and rkey == "fish_creek":
            # WB-05 (M9): Extend upper Fish Creek / Lake Creek braided floodplain channel westward
            # across Village Flats (E=512,250..513,050, N=4,823,150..4,824,450) along the 10 m 3DEP low thalweg.
            fc_existing = [(int(r[0]), int(r[1]), float(r[3]), float(r[5])) for r in rows_out if int(r[2]) == 4]
            fc_by_row: dict[int, tuple[int, float, float]] = {}
            for fr, fc_c, ftw, fch in fc_existing:
                if fr not in fc_by_row or fc_c < fc_by_row[fr][0]:
                    fc_by_row[fr] = (fc_c, ftw, fch)
            vf_added = 0
            vf_tw_list = []
            vf_box = (
                active
                & (x_2d >= 512250.0) & (x_2d <= 513050.0)
                & (y_2d >= 4823150.0) & (y_2d <= 4824450.0)
            )
            vr_arr, vc_arr = np.nonzero(vf_box)
            # Sample candidate cells strictly west of mainstem Fish Creek whose DEM sits in the flat floodplain swale
            # (within +0.65 m of that row's Fish Creek thalweg)
            cand_vf = []
            for r_v, c_v in zip(vr_arr.tolist(), vc_arr.tolist()):
                if (r_v, c_v) in occupied or r_v not in fc_by_row:
                    continue
                main_c, main_tw, main_ch = fc_by_row[r_v]
                if c_v >= main_c or (main_c - c_v) * DELR > 550.0:
                    continue
                if float(top_m[r_v, c_v]) <= main_tw + 0.65:
                    cand_vf.append((r_v, c_v, main_tw, main_ch))
            # Keep cells connected (8-neighbor) to mainstem Fish Creek via iterative flood-fill
            cand_map = {(r_v, c_v): (main_tw, main_ch) for r_v, c_v, main_tw, main_ch in cand_vf}
            accepted_vf: set[tuple[int, int]] = set()
            changed = True
            while changed:
                changed = False
                for rc_v in list(cand_map.keys()):
                    if rc_v in accepted_vf:
                        continue
                    r_v, c_v = rc_v
                    if any((r_v + dr, c_v + dc) in occupied or (r_v + dr, c_v + dc) in accepted_vf
                           for dr in (-1, 0, 1) for dc in (-1, 0, 1)):
                        accepted_vf.add(rc_v)
                        changed = True
            gspec_fc = RIV_GROUPS[4]
            for r_v, c_v in sorted(accepted_vf):
                main_tw, main_ch = cand_map[(r_v, c_v)]
                # Sample 10 m DEM 5th-percentile thalweg inside cell, capped at main_tw + 0.25 m
                tw_raw, _ = _cell_min_dem_m(r_v, c_v, LineString([(x_2d[r_v, c_v] - 10.0, y_2d[r_v, c_v]), (x_2d[r_v, c_v] + 10.0, y_2d[r_v, c_v])]))
                tw_v = min(tw_raw, main_tw + 0.25)
                rbot_v = tw_v - float(gspec_fc["bed_depth_m"])
                occupied[(r_v, c_v)] = tw_v
                vf_added += 1
                vf_tw_list.append(tw_v)
                rows_out.append([
                    float(r_v),
                    float(c_v),
                    4.0,
                    round(tw_v, 3),
                    round(rbot_v, 3),
                    round(main_ch, 5),
                    round(float(DELR), 2),
                    float(gspec_fc["width_m"]),
                ])
            river_meta["fish_creek"]["m9_village_flats_ext_cells"] = vf_added
            if vf_added > 0:
                print(
                    f"  [RIV-M9] WB-05 Village Flats Fish Creek westward extension: +{vf_added} cells "
                    f"(thalweg={min(vf_tw_list):.2f}..{max(vf_tw_list):.2f} m / "
                    f"{min(vf_tw_list) * M_TO_FT:.1f}..{max(vf_tw_list) * M_TO_FT:.1f} ft NAVD88)"
                )

    # -------------------------------------------------------------------------
    # M7 Tier-2: NHD Layer 6 perennial & valley-floor tributaries (gid 8 & 9)
    # Mouth-rooted spanning tree prevents cross-branch thalweg burial on forks.
    # -------------------------------------------------------------------------
    def _tree_downstream_thalweg(
        cells: list[tuple[int, int]],
        lines_u: Any,
        occupied_dict: dict[tuple[int, int], float],
        mouth_score_fn,
    ) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float], dict[tuple[int, int], float], dict[tuple[int, int], float]]:
        cell_set = set(cells)
        adj_occ = [
            rc for rc in cells
            if any((rc[0] + dr, rc[1] + dc) in occupied_dict for dr in (-1, 0, 1) for dc in (-1, 0, 1))
        ]
        root = min(adj_occ if adj_occ else cells, key=mouth_score_fn)
        d_mouth: dict[tuple[int, int], float] = {root: 0.0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {root: None}
        pq: list[tuple[float, tuple[int, int]]] = [(0.0, root)]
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
                            if nd < d_mouth.get(nb, float("inf")):
                                d_mouth[nb] = nd
                                parent[nb] = cur
                                heapq.heappush(pq, (nd, nb))
            if unvis:
                vis = [p for p in cell_set if p not in unvis]
                u, v = min(
                    ((u, v) for u in unvis for v in vis),
                    key=lambda uv: math.hypot((uv[0][0] - uv[1][0]) * DELC, (uv[0][1] - uv[1][1]) * DELR),
                )
                d_mouth[u] = d_mouth[v] + math.hypot((u[0] - v[0]) * DELC, (u[1] - v[1]) * DELR)
                parent[u] = v
                heapq.heappush(pq, (d_mouth[u], u))

        raw_tw, clens = {}, {}
        for r, c in cells:
            raw_tw[(r, c)], clens[(r, c)] = _cell_min_dem_m(r, c, lines_u)
        tw = dict(raw_tw)
        for rc in sorted(cells, key=lambda rc: -d_mouth[rc]):
            par = parent[rc]
            if par is not None:
                tw[par] = min(tw[par], tw[rc])
        conf_elev = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nb = (root[0] + dr, root[1] + dc)
                if nb in occupied_dict:
                    conf_elev = occupied_dict[nb] if conf_elev is None else min(conf_elev, occupied_dict[nb])
        if conf_elev is not None:
            for rc in cells:
                tw[rc] = max(tw[rc], conf_elev)
        max_d = max(d_mouth.values()) if d_mouth else 1.0
        ordered = sorted(cells, key=lambda rc: -d_mouth[rc])
        ch_map = {rc: 1.0 - d_mouth[rc] / max(max_d, 1.0) for rc in cells}
        return ordered, tw, clens, ch_map

    def _extract_trib_lines(geom: Any) -> list[LineString]:
        if geom is None or geom.is_empty:
            return []
        gt = geom.geom_type
        if gt == "LineString":
            return [geom] if geom.length > 1.0 else []
        if gt in ("MultiLineString", "GeometryCollection"):
            out_l: list[LineString] = []
            for sub in geom.geoms:
                out_l.extend(_extract_trib_lines(sub))
            return out_l
        return []

    trib_payload = None
    if NHD_TRIB_CACHE.is_file():
        trib_payload = json.loads(NHD_TRIB_CACHE.read_text(encoding="utf-8"))
    else:
        trib_names = (
            "'Cache Creek','Cottonwood Creek','Ditch Creek','Fall Creek','Game Creek',"
            "'Granite Creek','Horse Creek','Lake Creek','Mosquito Creek','Nowlin Creek',"
            "'Porcupine Creek','Spring Creek','Trail Creek'"
        )
        for attempt in range(1, 4):
            try:
                resp = requests.get(
                    NHD_L6_URL,
                    params={
                        "geometry": "-110.96,43.24,-110.50,43.69",
                        "geometryType": "esriGeometryEnvelope",
                        "inSR": "4326",
                        "outSR": "4326",
                        "spatialRel": "esriSpatialRelIntersects",
                        "where": f"gnis_name IN ({trib_names})",
                        "outFields": "gnis_name,gnis_id,fcode,ftype,lengthkm",
                        "f": "geojson",
                    },
                    timeout=45,
                    headers={"User-Agent": "powjh-water-map/1.0"},
                )
                resp.raise_for_status()
                trib_payload = resp.json()
                if isinstance(trib_payload, dict) and trib_payload.get("features"):
                    NHD_TRIB_CACHE.parent.mkdir(parents=True, exist_ok=True)
                    NHD_TRIB_CACHE.write_text(json.dumps(trib_payload), encoding="utf-8")
                    break
            except Exception as exc:
                print(f"[RIV] WARNING: NHD L6 tributary fetch attempt {attempt}/3 failed ({exc})", file=sys.stderr)
                if attempt < 3:
                    time.sleep(2.0 * attempt)

    trib_meta: dict[str, Any] = {}
    if trib_payload and trib_payload.get("features"):
        clip_utm = shapely_box(X_MIN, Y_MIN, X_MAX, Y_MAX)
        connector_fcodes: dict[tuple[str, str], set[int]] = {
            ("Lake Creek", "01600788"): {46003, 33400},
            ("Ditch Creek", "01599265"): {46003, 33600},
            ("Fall Creek", "01599663"): {46003},
            ("Nowlin Creek", "01601878"): {46003, 42807},
        }
        trib_per: dict[tuple[str, str], list[LineString]] = {}
        trib_int: dict[tuple[str, str], list[LineString]] = {}
        for feat in trib_payload["features"]:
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
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            lns = _extract_trib_lines(g_utm)
            if not lns:
                continue
            if is_per:
                trib_per.setdefault(key, []).extend(lns)
            else:
                trib_int.setdefault(key, []).extend(lns)

        all_trib_keys = sorted(
            set(trib_per) | set(trib_int),
            key=lambda kv: (
                0 if kv == ("Spring Creek", "01603266") else (1 if kv == ("Nowlin Creek", "01601878") else 2),
                kv[0],
                kv[1],
            ),
        )
        for key in all_trib_keys:
            gname, gnid = key
            per_lns = trib_per.get(key, [])
            int_lns = trib_int.get(key, [])
            all_lns = per_lns + int_lns
            if not all_lns:
                continue
            rmask_all = rasterize_river_mask(all_lns) & active
            perm_mask = (rasterize_river_mask(per_lns) & active) if per_lns else np.zeros((NROW, NCOL), dtype=bool)
            # Keep largest connected component and any component with >= 5 cells
            lbl_t, ncomp_t = label(rmask_all, structure=np.ones((3, 3), dtype=int))
            if ncomp_t == 0:
                continue
            comp_sizes = {cid: int((lbl_t == cid).sum()) for cid in range(1, ncomp_t + 1)}
            max_sz = max(comp_sizes.values())
            keep_mask = np.zeros_like(rmask_all)
            min_trib_comp = max(5, int(round(5.0 * (100.0 / DELR))))
            for cid, sz in comp_sizes.items():
                if sz == max_sz or sz >= min_trib_comp:
                    keep_mask |= (lbl_t == cid)
            rr, cc = np.nonzero(keep_mask)
            raw_cells = [(int(r), int(c)) for r, c in zip(rr, cc)]
            if not raw_cells:
                continue

            lines_u = unary_union(all_lns)
            ordered, tw_map, clen_map, ch_map = _tree_downstream_thalweg(
                raw_cells, lines_u, occupied, lambda rc: float(top_m[rc[0], rc[1]])
            )

            emitted = 0
            emitted_per = 0
            emitted_int = 0
            emitted_tw = []
            for r, c in ordered:
                if (r, c) in occupied:
                    continue
                is_spring_gid8 = (
                    key == ("Spring Creek", "01603266")
                    or (key == ("Nowlin Creek", "01601878") and float(lon_2d[r, c]) < -110.700)
                )
                if is_spring_gid8:
                    gid = 8
                    bed_d = 0.70
                    wid = 5.5
                else:
                    gid = 9
                    if bool(perm_mask[r, c]):
                        bed_d = 0.55
                        wid = 4.5
                        emitted_per += 1
                    else:
                        bed_d = 0.45
                        wid = 2.0
                        emitted_int += 1
                tw = float(tw_map[(r, c)])
                rbot = tw - bed_d
                occupied[(r, c)] = tw
                emitted += 1
                emitted_tw.append(tw)
                rows_out.append([
                    float(r),
                    float(c),
                    float(gid),
                    round(tw, 3),
                    round(rbot, 3),
                    round(float(ch_map[(r, c)]), 5),
                    round(float(clen_map[(r, c)]), 2),
                    float(wid),
                ])

            if emitted > 0:
                trib_meta[f"{gname} ({gnid})"] = {
                    "gnis_name": gname,
                    "gnis_id": gnid,
                    "emitted_cells": emitted,
                    "perennial_cells_gid9": emitted_per,
                    "intermittent_cells_gid9": emitted_int,
                    "upstream_thalweg_m": round(float(max(emitted_tw)), 2),
                    "downstream_thalweg_m": round(float(min(emitted_tw)), 2),
                }
        river_meta["tributaries"] = trib_meta

    # M10 / M10b Basin-Wide Floodplain Braided Anabranches (replaces WB-05 single UTM box uniformly!)
    m10_like = bool(m10_grid or m10b_grid)
    if m10_like and base_zone is not None:
        from scipy.ndimage import uniform_filter
        tucker_excl = np.zeros((NROW, NCOL), dtype=bool)
        if tucker_ranch_json is not None and tucker_ranch_json.is_file():
            tr_doc = json.loads(tucker_ranch_json.read_text(encoding="utf-8"))
            for cell_d in tr_doc.get("drn_cells") or []:
                rt, ct = int(cell_d["row"]), int(cell_d["col"])
                if 0 <= rt < NROW and 0 <= ct < NCOL:
                    tucker_excl[rt, ct] = True
        main_mask = np.zeros((NROW, NCOL), dtype=bool)
        main_tw = np.full((NROW, NCOL), np.nan, dtype=np.float64)
        main_gid = np.zeros((NROW, NCOL), dtype=np.int32)
        main_ch = np.zeros((NROW, NCOL), dtype=np.float64)
        # M10b restricts DEM braided anabranches to wide braided cobble-gravel mainstems (gid 1..3),
        # keeping single-thread Fish Creek / Flat Creek (gid 4..6) strictly on their NHD channel traces.
        ana_max_gid = 3 if m10b_grid else 6
        for row_r in rows_out:
            g = int(row_r[2])
            if 1 <= g <= ana_max_gid:
                r_i, c_i = int(row_r[0]), int(row_r[1])
                main_mask[r_i, c_i] = True
                main_tw[r_i, c_i] = float(row_r[3])
                main_gid[r_i, c_i] = g
                main_ch[r_i, c_i] = float(row_r[5])
        dist_m, nn_idx = distance_transform_edt(~main_mask, return_indices=True)
        dist_m = dist_m * DELR
        nn_tw = main_tw[nn_idx[0], nn_idx[1]]
        nn_gid = main_gid[nn_idx[0], nn_idx[1]]
        nn_ch = main_ch[nn_idx[0], nn_idx[1]]

        occ_mask = np.zeros((NROW, NCOL), dtype=bool)
        for r_o, c_o in occupied:
            occ_mask[r_o, c_o] = True

        # Active concave floodplain swales (TPI <= 0, base_zone in 1..2) within 500 m of mainstems
        # where cell elevation sits within +0.20 m of nearest mainstem thalweg (excluding Tucker Ranch ponds)
        win_tpi = max(3, int(round(5.0 * (100.0 / DELR))))
        if win_tpi % 2 == 0:
            win_tpi += 1
        tpi_local = top_m.astype(np.float64) - uniform_filter(top_m.astype(np.float64), size=win_tpi, mode="nearest")
        cand_ana = (
            active
            & (~occ_mask)
            & (~tucker_excl)
            & (dist_m <= 500.0)
            & np.isin(base_zone, [1, 2])
            & (top_m.astype(np.float64) <= nn_tw + 0.20)
            & (tpi_local <= 0.0)
        )
        lbl_a, _ = label(cand_ana | main_mask, structure=np.ones((3, 3), dtype=int))
        main_lbls = set(lbl_a[main_mask].tolist()) - {0}
        conn_ana = cand_ana & np.isin(lbl_a, list(main_lbls))
        ar, ac = np.nonzero(conn_ana)
        ana_counts: dict[int, int] = {}
        for r_a, c_a in zip(ar.tolist(), ac.tolist()):
            if (r_a, c_a) in occupied:
                continue
            g_a = int(nn_gid[r_a, c_a])
            tw_m = float(nn_tw[r_a, c_a])
            ch_a = float(nn_ch[r_a, c_a])
            gspec = RIV_GROUPS[g_a]
            tw_raw, _ = _cell_min_dem_m(
                r_a, c_a,
                LineString([(x_2d[r_a, c_a] - 10.0, y_2d[r_a, c_a]), (x_2d[r_a, c_a] + 10.0, y_2d[r_a, c_a])]),
            )
            if tw_raw > tw_m + 0.50:
                continue
            tw_v = min(tw_raw, tw_m + 0.25)
            rbot_v = tw_v - float(gspec["bed_depth_m"])
            # Realistic braided side-channel width (20% of mainstem, capped at 6 m)
            ana_wid = round(min(6.0, max(2.0, 0.20 * float(gspec["width_m"]))), 2)
            occupied[(r_a, c_a)] = tw_v
            ana_counts[g_a] = ana_counts.get(g_a, 0) + 1
            rows_out.append([
                float(r_a),
                float(c_a),
                float(g_a),
                round(tw_v, 3),
                round(rbot_v, 3),
                round(ch_a, 5),
                round(float(DELR), 2),
                ana_wid,
            ])
        river_meta["m10_basin_wide_anabranches"] = {
            "total_added": int(sum(ana_counts.values())),
            "by_gid": {str(k): int(v) for k, v in sorted(ana_counts.items())},
        }
        print(f"  [RIV-M10] Basin-wide DEM floodplain anabranches: +{sum(ana_counts.values())} cells ({ana_counts})")

    riv_cells = np.asarray(rows_out, dtype=np.float64)
    # Verify uniqueness of (row, col)
    rc_pairs = [(int(row[0]), int(row[1])) for row in riv_cells]
    assert len(rc_pairs) == len(set(rc_pairs)), "Duplicate (row, col) detected in riv_cells!"

    # Compute M10 sidecar arrays (preserving exact (N_riv, 8) shape of riv_cells for backward compatibility!):
    # 1. riv_incision_m: DEM bank-to-thalweg relief using local 200 m floodplain bench (p20 of 5x5 top_m)
    # 2. riv_bed_kv_mult: SIR 2009-5160 Table 2 sediment-coupled streambed factor (slope + Qfp/Qs silt),
    #    normalized per reach gid so group c_map[gid] retains physical units.
    n_riv = len(riv_cells)
    riv_incision_m = np.zeros(n_riv, dtype=np.float32)
    riv_bed_kv_mult = np.ones(n_riv, dtype=np.float32)
    if m10_like and n_riv > 0:
        from scipy.ndimage import percentile_filter
        win_sz = max(3, int(round(5.0 * (100.0 / DELR))))
        if win_sz % 2 == 0:
            win_sz += 1
        bank_p25 = percentile_filter(top_m.astype(np.float64), percentile=25, size=win_sz, mode="nearest")
        rr_all = riv_cells[:, 0].astype(int)
        cc_all = riv_cells[:, 1].astype(int)
        tw_all = riv_cells[:, 3].astype(np.float64)
        inc_raw = tw_all - bank_p25[rr_all, cc_all] + 0.15
        if m10b_grid:
            bank_p75 = percentile_filter(top_m.astype(np.float64), percentile=75, size=win_sz, mode="nearest")
            relief_5x5 = bank_p75 - bank_p25
            gid_all = riv_cells[:, 2].astype(int)
            is_canyon_or_losing = np.isin(gid_all, [1, 3, 5, 7, 9]) | (relief_5x5[rr_all, cc_all] > 4.0)
            riv_incision_m = np.where(
                is_canyon_or_losing,
                np.clip(inc_raw, 0.0, 0.35),
                np.clip(inc_raw, -0.30, 0.35),
            ).astype(np.float32)
        else:
            riv_incision_m = np.clip(inc_raw, -0.65, 0.35).astype(np.float32)

        # Surficial silty floodplain mask (Qfp/Qs) for SIR 2009-5160 Table 2 Kv/Kh anisotropy
        if geol_idx is not None and palette is not None:
            silt_idxs = [i for i, pe in enumerate(palette) if pe.get("symbol") in ("Qfp", "Qs", "Qwl")]
            is_silt_2d = np.isin(geol_idx, silt_idxs) if silt_idxs else np.zeros((NROW, NCOL), dtype=bool)
        else:
            is_silt_2d = np.zeros((NROW, NCOL), dtype=bool)

        raw_kv_m = np.ones(n_riv, dtype=np.float64)
        for gid_u in sorted(RIV_GROUPS):
            idx_g = np.flatnonzero(riv_cells[:, 2].astype(int) == gid_u)
            if len(idx_g) == 0:
                continue
            sub_ch = riv_cells[idx_g, 5]
            order = np.argsort(sub_ch)
            idx_ord = idx_g[order]
            tw_o = riv_cells[idx_ord, 3]
            cl_o = np.cumsum(np.maximum(riv_cells[idx_ord, 6], 10.0))
            if len(idx_ord) >= 3:
                # Smooth monotonic slope estimate along stream reach
                slopes = np.abs(np.gradient(tw_o, cl_o))
                slopes = np.convolve(np.pad(slopes, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
            else:
                slopes = np.full(len(idx_ord), 0.004, dtype=np.float64)

            for loc_i, g_pos in enumerate(idx_ord):
                s_ch = float(slopes[loc_i])
                r_g, c_g = int(riv_cells[g_pos, 0]), int(riv_cells[g_pos, 1])
                silt_cell = bool(is_silt_2d[r_g, c_g])
                # SIR 2009-5160 Table 2: high-gradient cobble (>=0.006 -> 1.0), mid gravel (~0.0025 -> 0.35),
                # low-gradient silty Qfp/Qs (<=0.0015 -> 0.12; coarse gravel -> 0.22)
                if s_ch >= 0.006:
                    kv_f = 1.0
                elif s_ch >= 0.0025:
                    t = (s_ch - 0.0025) / (0.006 - 0.0025)
                    kv_f = 0.35 + 0.65 * t
                else:
                    floor_kv = 0.12 if silt_cell else 0.22
                    t = np.clip((s_ch - 0.0010) / (0.0025 - 0.0010), 0.0, 1.0)
                    kv_f = floor_kv + (0.35 - floor_kv) * t
                if silt_cell:
                    kv_f *= 0.80
                raw_kv_m[g_pos] = kv_f
            # Normalize per reach gid so group conductance c_map[gid] retains physical units
            g_mean = float(np.mean(raw_kv_m[idx_g]))
            if g_mean > 1e-6:
                raw_kv_m[idx_g] = np.clip(raw_kv_m[idx_g] / g_mean, 0.25, 2.50)
        riv_bed_kv_mult = raw_kv_m.astype(np.float32)
        river_meta["m10_incision_and_anisotropy"] = {
            "riv_incision_m_range": [round(float(riv_incision_m.min()), 3), round(float(riv_incision_m.max()), 3)],
            "riv_bed_kv_mult_range": [round(float(riv_bed_kv_mult.min()), 3), round(float(riv_bed_kv_mult.max()), 3)],
        }
        print(
            f"  [RIV-M10] DEM incision d0 range={riv_incision_m.min():+.2f}..{riv_incision_m.max():+.2f} m | "
            f"SIR 2009-5160 streambed Kv mult range={riv_bed_kv_mult.min():.2f}..{riv_bed_kv_mult.max():.2f}"
        )

    grp_counts = Counter(int(row[2]) for row in riv_cells)
    print(f"[RIV] Total unique RIV cells: {len(riv_cells):,}")
    for gid in sorted(RIV_GROUPS):
        gname = RIV_GROUPS[gid]["name"]
        sub = riv_cells[riv_cells[:, 2] == gid]
        print(
            f"  group {gid} ({gname:17s}): {grp_counts[gid]:4d} cells | "
            f"thalweg={sub[:, 3].max():.1f} -> {sub[:, 3].min():.1f} m"
        )
    return riv_cells, riv_incision_m, riv_bed_kv_mult, river_meta


def compute_valley_floor_datum(riv_cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free smooth valley-floor river datum z_riv_floor and deep basement
    ceiling z_base_floor (both 490x355 Float32, meters NAVD88) strictly from mainstem RIV thalwegs (gid <= 7)."""
    riv_mask = np.zeros((NROW, NCOL), dtype=bool)
    riv_z = np.zeros((NROW, NCOL), dtype=np.float64)
    for row in riv_cells:
        if int(row[2]) > 7:
            continue
        r, c = int(row[0]), int(row[1])
        riv_mask[r, c] = True
        riv_z[r, c] = float(row[3])
    _, nn_idx = distance_transform_edt(~riv_mask, return_indices=True)
    z_nn = riv_z[nn_idx[0], nn_idx[1]]
    res_scale = 100.0 / DELR
    z_riv_floor = gaussian_filter(z_nn, sigma=8.0 * res_scale).astype(np.float32)
    z_base_floor = gaussian_filter(z_riv_floor.astype(np.float64) - 210.0, sigma=6.0 * res_scale).astype(np.float32)
    print(
        f"[DATUM] z_riv_floor={float(z_riv_floor.min()):.1f}..{float(z_riv_floor.max()):.1f} m | "
        f"z_base_floor={float(z_base_floor.min()):.1f}..{float(z_base_floor.max()):.1f} m"
    )
    return z_riv_floor, z_base_floor


def build_drn_cells(
    dem_arr: np.ndarray,
    dem_tr: Any,
    dem_inv: Any,
    active: np.ndarray,
    top_m: np.ndarray,
    base_zone: np.ndarray,
    butte_mask: np.ndarray,
    irrig_mask: np.ndarray,
    riv_cells: np.ndarray,
    z_riv_floor: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    from_utm: pyproj.Transformer,
    geol_idx: np.ndarray,
    palette: list[dict[str, Any]],
    m9_physics: bool = False,
    tucker_ranch_json: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build three-tier DEM-only topographic drains (DRN) strictly from 10m 3DEP DEM + geology
    (zero well-head leakage, zero external API calls):
      Tier 1 (drn_type=1, C=100 m^2/d): Incised mountain canyon thalwegs (Priority-Flood D8 acc + TPI_200)
      Tier 2 (drn_type=2, C=  5 m^2/d): Mountain/foothill/butte seepage faces (elev = top_m)
      Tier 3 (drn_type=3, C=15/50 m^2/d): Valley-floor wetland (Qs) & floodplain land-surface seepage cap (elev = top_m)
    Strictly excludes RIV collar, alluvial valley plains, irrigation, and alluvial-fan MFR toes (<=2120 m).
    Returns drn_cells (N_drn, 5) float64: [row, col, drn_type, elev_m, cond_m2d].
    """
    t0 = time.monotonic()

    # 1. Sample 5x5 subgrid per MF6 cell from 10m DEM -> top_p05 (thalweg) and top_mean
    res_scale = 100.0 / DELR
    offs = np.array([-0.4, -0.2, 0.0, 0.2, 0.4], dtype=np.float64) * DELR
    xc_base = X_MIN + (np.arange(NCOL, dtype=np.float64) + 0.5) * DELR
    yc_base = Y_MAX - (np.arange(NROW, dtype=np.float64) + 0.5) * DELC
    x_base_2d, y_base_2d = np.meshgrid(xc_base, yc_base)
    sub_stack = np.empty((25, NROW, NCOL), dtype=np.float32)
    idx = 0
    for dy in offs:
        for dx in offs:
            slon, slat = from_utm.transform(x_base_2d + dx, y_base_2d + dy)
            cf, rf = dem_inv * (slon, slat)
            sub_stack[idx] = map_coordinates(dem_arr, [rf - 0.5, cf - 0.5], order=1, mode="nearest")
            idx += 1
    top_p05 = np.percentile(sub_stack, 5, axis=0).astype(np.float64)
    top_mean = np.mean(sub_stack, axis=0).astype(np.float64)
    tpi_200 = top_p05 - gaussian_filter(top_mean, sigma=2.0 * res_scale)

    # 2. Min-pool 10m DEM by 6x6 (~55 m) -> Priority-Flood + D8 flow accumulation -> acc_km2
    H, W = dem_arr.shape
    blk = 6
    hc, wc = H // blk, W // blk
    dem_c = dem_arr[: hc * blk, : wc * blk].reshape(hc, blk, wc, blk).min(axis=(1, 3)).astype(np.float64)

    # Approximate cell area in km^2 at study latitude (~43.46 deg N)
    px_lon = abs(float(dem_tr.a)) * blk
    px_lat = abs(float(dem_tr.e)) * blk
    cell_area_km2 = (px_lon * 111.32 * math.cos(math.radians(43.46))) * (px_lat * 111.132)

    # Priority-Flood depression filling (Barnes et al. 2014) + D8 steepest-descent ordering
    filled = np.empty_like(dem_c)
    visited = np.zeros((hc, wc), dtype=bool)
    pq: list[tuple[float, int, int]] = []
    # Seed perimeter
    for r in range(hc):
        for c in (0, wc - 1):
            visited[r, c] = True
            filled[r, c] = dem_c[r, c]
            heapq.heappush(pq, (dem_c[r, c], r, c))
    for c in range(1, wc - 1):
        for r in (0, hc - 1):
            visited[r, c] = True
            filled[r, c] = dem_c[r, c]
            heapq.heappush(pq, (dem_c[r, c], r, c))

    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    eps_fill = 1e-4
    # Track flood order: reverse of pop order is guaranteed topological upstream->downstream!
    order_r = np.empty(hc * wc, dtype=np.int32)
    order_c = np.empty(hc * wc, dtype=np.int32)
    parent_r = np.full((hc, wc), -1, dtype=np.int32)
    parent_c = np.full((hc, wc), -1, dtype=np.int32)
    n_pop = 0
    while pq:
        z_cur, r, c = heapq.heappop(pq)
        order_r[n_pop] = r
        order_c[n_pop] = c
        n_pop += 1
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < hc and 0 <= nc < wc and not visited[nr, nc]:
                visited[nr, nc] = True
                nz = dem_c[nr, nc]
                if nz <= z_cur:
                    nz = z_cur + eps_fill
                filled[nr, nc] = nz
                parent_r[nr, nc] = r
                parent_c[nr, nc] = c
                heapq.heappush(pq, (nz, nr, nc))

    # Accumulate area upstream -> downstream along Priority-Flood spanning tree (steepest descent on filled DEM)
    acc_cells = np.ones((hc, wc), dtype=np.float64)
    for k_i in range(n_pop - 1, -1, -1):
        r = int(order_r[k_i])
        c = int(order_c[k_i])
        pr = int(parent_r[r, c])
        pc = int(parent_c[r, c])
        if pr >= 0:
            acc_cells[pr, pc] += acc_cells[r, c]
    acc_km2_c = acc_cells * cell_area_km2

    # Sample acc_km2 onto MF6 cell centers (2x2 max at ~100 m, direct 1-to-1 sample at ~50 m matching ~55 m blk)
    cf_m, rf_m = dem_inv * (lon_2d, lat_2d)
    rc_f = (rf_m - 0.5) / blk
    cc_f = (cf_m - 0.5) / blk
    if DELR >= 75.0:
        r0_c = np.clip(np.floor(rc_f).astype(np.int32), 0, hc - 2)
        c0_c = np.clip(np.floor(cc_f).astype(np.int32), 0, wc - 2)
        acc_km2 = np.maximum.reduce([
            acc_km2_c[r0_c, c0_c],
            acc_km2_c[r0_c, c0_c + 1],
            acc_km2_c[r0_c + 1, c0_c],
            acc_km2_c[r0_c + 1, c0_c + 1],
        ])
    else:
        r_nn_c = np.clip(np.rint(rc_f).astype(np.int32), 0, hc - 1)
        c_nn_c = np.clip(np.rint(cc_f).astype(np.int32), 0, wc - 1)
        acc_km2 = acc_km2_c[r_nn_c, c_nn_c]

    # 3. Valley-floor, RIV, irrigation, and alluvial-fan MFR infiltration exclusion mask
    riv_mask = np.zeros((NROW, NCOL), dtype=bool)
    for row in riv_cells:
        riv_mask[int(row[0]), int(row[1])] = True
    riv_collar = binary_dilation(riv_mask, iterations=max(1, int(round(res_scale))))

    valley_alluv_plain = np.isin(base_zone, [1, 2, 3]) & (top_m <= z_riv_floor + 40.0)
    valley_glacial_plain = (
        (base_zone == 4) & (top_m <= z_riv_floor + 25.0) & (~butte_mask) & (tpi_200 > -5.0)
    )
    # Protect Teton Pass & Cache Creek alluvial-fan MFR infiltration toes (<= 2120 m, base_zone <= 4)
    teton_mfr_fan = (
        (lon_2d <= -110.8755) & (lat_2d >= 43.475) & (lat_2d <= 43.535)
        & (base_zone <= 4) & (top_m <= 2120.0)
    )
    cache_mfr_fan = (
        (lon_2d >= -110.758) & (lat_2d >= 43.465) & (lat_2d <= 43.505)
        & (base_zone <= 4) & (top_m <= 2120.0)
    )
    valley_excl = riv_collar | valley_alluv_plain | irrig_mask | valley_glacial_plain | teton_mfr_fan | cache_mfr_fan

    # 4. Two-tier DRN classification
    is_canyon = active & (~valley_excl) & (
        ((acc_km2 >= 0.45) & (tpi_200 <= -3.0)) | (acc_km2 >= 1.20)
    )
    is_seep = (
        active
        & (~valley_excl)
        & (~is_canyon)
        & ((base_zone >= 5) | butte_mask | (top_m > z_riv_floor + 35.0))
    )

    n_gv_drn_suppressed = 0
    if m9_physics:
        # K-05 (M9): Suppress competing Tier 1/2 canyon DRN cells within 200 m of Gros Ventre (gid == 3)
        # so canyon mountain-front groundwater discharges directly into the incised Gros Ventre River!
        gv_mask_2d = np.zeros((NROW, NCOL), dtype=bool)
        gv_rows_d = riv_cells[riv_cells[:, 2] == 3]
        if len(gv_rows_d) > 0:
            gv_mask_2d[gv_rows_d[:, 0].astype(int), gv_rows_d[:, 1].astype(int)] = True
        dist_gv_m = distance_transform_edt(~gv_mask_2d) * DELR
        gv_sup = (is_canyon | is_seep) & (dist_gv_m <= 200.0)
        n_gv_drn_suppressed = int(gv_sup.sum())
        is_canyon = is_canyon & (~gv_sup)
        is_seep = is_seep & (~gv_sup)

    # WB-12 (M9/M10): Load Tucker Ranch Reservoir No. 23 & 24 spillway DRN cells (drn_type = 4, exempt from drn_t3_scale)
    tucker_drn_rows: list[tuple[float, float, float, float, float]] = []
    tucker_mask = np.zeros((NROW, NCOL), dtype=bool)
    if tucker_ranch_json is not None and tucker_ranch_json.is_file():
        tr_doc = json.loads(tucker_ranch_json.read_text(encoding="utf-8"))
        for cell_d in tr_doc.get("drn_cells") or []:
            r_t = int(cell_d["row"])
            c_t = int(cell_d["col"])
            if 0 <= r_t < NROW and 0 <= c_t < NCOL and active[r_t, c_t] and (not riv_mask[r_t, c_t]):
                tucker_mask[r_t, c_t] = True
                tucker_drn_rows.append((
                    float(r_t),
                    float(c_t),
                    4.0,
                    float(cell_d["elev_m"]),
                    float(cell_d["cond_m2d"]),
                ))
        # Ensure zero duplicate (r, c) cells across DRN tiers
        is_canyon = is_canyon & (~tucker_mask)
        is_seep = is_seep & (~tucker_mask)

    # Physically scaled DRN conductances:
    #   Tier 1 (line feature): scales with cell length (DELR / 100.0)
    #   Tier 2 & Tier 3 (areal seepage): scales with cell area ((DELR * DELC) / 10000.0)
    len_scale = DELR / 100.0
    area_scale = (DELR * DELC) / 10000.0
    c_t1 = 100.0 * len_scale
    c_t2 = 5.0 * area_scale
    c_t3_qs = 50.0 * area_scale
    c_t3_other = 15.0 * area_scale

    rows_list: list[tuple[float, float, float, float, float]] = []
    # Tier 1: Canyon thalwegs (elev = min(top_m - 0.5, top_p05 - 0.5))
    cr, cc = np.where(is_canyon)
    for r, c in zip(cr.tolist(), cc.tolist()):
        z_drn = min(float(top_m[r, c]) - 0.5, float(top_p05[r, c]) - 0.5)
        rows_list.append((float(r), float(c), 1.0, z_drn, c_t1))

    # Tier 2: Mountain/foothill/butte seepage faces (elev = top_m)
    sr, sc = np.where(is_seep)
    for r, c in zip(sr.tolist(), sc.tolist()):
        rows_list.append((float(r), float(c), 2.0, float(top_m[r, c]), c_t2))

    # Tier 3 (M7): Valley-floor wetland (Qs) & floodplain land-surface seepage cap (elev = top_m)
    # Strictly one-way (q <= 0 only when h > top_m), excludes riv_collar so it never cannibalizes RIV.
    qs_idxs = [i for i, pe in enumerate(palette) if pe.get("symbol") == "Qs"]
    is_swamp_qs = np.isin(geol_idx, qs_idxs) if qs_idxs else np.zeros((NROW, NCOL), dtype=bool)
    is_valley_seep = (
        active
        & (~riv_collar)
        & (~is_canyon)
        & (~is_seep)
        & (~tucker_mask)
        & (valley_excl | ((~butte_mask) & (base_zone <= 4) & (top_m <= z_riv_floor + 40.0)))
    )
    vr, vc = np.where(is_valley_seep)
    for r, c in zip(vr.tolist(), vc.tolist()):
        cond_v = c_t3_qs if bool(is_swamp_qs[r, c]) else c_t3_other
        rows_list.append((float(r), float(c), 3.0, float(top_m[r, c]), cond_v))

    # Tier 4 (M9 WB-12): Tucker Ranch Reservoir spillway drains
    rows_list.extend(tucker_drn_rows)

    drn_cells = np.array(rows_list, dtype=np.float64)
    n_canyon = int(is_canyon.sum())
    n_seep = int(is_seep.sum())
    n_vseep = int(is_valley_seep.sum())
    n_qs_seep = int((is_valley_seep & is_swamp_qs).sum())
    drn_meta = {
        "columns": ["row", "col", "drn_type", "elev_m", "cond_m2d"],
        "total_drn_cells": int(len(drn_cells)),
        "canyon_thalweg_cells": n_canyon,
        "canyon_cond_m2d": c_t1,
        "seepage_face_cells": n_seep,
        "seepage_cond_m2d": c_t2,
        "valley_seep_cells": n_vseep,
        "valley_qs_seep_cells": n_qs_seep,
        "valley_seep_cond_m2d": c_t3_other,
        "valley_qs_cond_m2d": c_t3_qs,
        "tucker_ranch_drn_type4_cells": int(len(tucker_drn_rows)),
        "gv_canyon_drn_suppressed_cells": n_gv_drn_suppressed,
        "valley_excluded_active_cells": int((active & valley_excl).sum()),
    }
    print(
        f"[DRN] Built {len(drn_cells):,} DEM topographic drains in {time.monotonic() - t0:.2f}s: "
        f"canyon_thalweg={n_canyon:,} (C={c_t1:.2f}), seepage_face={n_seep:,} (C={c_t2:.2f}), "
        f"valley_seep={n_vseep:,} (Qs={n_qs_seep:,} @ C={c_t3_qs:.2f}, other @ C={c_t3_other:.2f}), "
        f"tucker_type4={len(tucker_drn_rows)} (gv_suppressed={n_gv_drn_suppressed})"
    )
    return drn_cells, drn_meta


def build_layer_bottoms(
    top_m: np.ndarray,
    base_zone: np.ndarray,
    b_alluv_m: np.ndarray,
    riv_cells: np.ndarray,
    drn_cells: np.ndarray,
    z_base_floor: np.ndarray,
) -> np.ndarray:
    """Build strictly monotonic 6-layer stratigraphy botm_m (6x490x355, Float32).

    Decoupled from measured well water tables (vadose_prior_m / hydro_grid.bin) so
    layer bottoms and cell transmissivities cannot leak held-out well heads.
    M6 anchors L5-L6 below z_base_floor (~210 m below valley rivers) so mountain columns
    never bottom out above the regional water table, while preserving 100% of valley-floor L1-L4.
    """
    botm = np.empty((NLAY, NROW, NCOL), dtype=np.float64)

    # Layer 1 thickness strictly from mapped WSGS hydrogeologic unit:
    #   22 m on alluvial valley floor / floodplain (zones 1-2)
    #   26 m on alluvial fans & outwash terraces (zone 3)
    #   28 m on glacial drift, colluvium & bedrock margins (zones 4-6)
    l1_thick = np.full((NROW, NCOL), 28.0, dtype=np.float64)
    l1_thick[np.isin(base_zone, [1, 2])] = 22.0
    l1_thick[base_zone == 3] = 26.0
    botm[0] = top_m.astype(np.float64) - l1_thick

    # Guarantee every RIV cell satisfies rbot_m > botm[0] + 1.0
    riv_lowered = 0
    for row in riv_cells:
        r, c = int(row[0]), int(row[1])
        rbot = float(row[4])
        if botm[0, r, c] >= rbot - 1.0:
            botm[0, r, c] = rbot - 1.5
            riv_lowered += 1

    # Guarantee every DRN cell (especially deeply incised 10m V-canyon thalwegs) satisfies drn_elev > botm[0] + 2.0
    drn_lowered = 0
    for row in drn_cells:
        r, c = int(row[0]), int(row[1])
        z_d = float(row[3])
        if botm[0, r, c] >= z_d - 2.0:
            botm[0, r, c] = z_d - 2.5
            drn_lowered += 1

    # Layer 2 (shallow domestic + JH-1..4): 15 m thick
    botm[1] = botm[0] - 15.0
    # Layer 3 (intermediate outwash + JH-1.5D/JH-3DR/CT): 20 m thick
    botm[2] = botm[1] - 20.0
    # Layer 4 (Town of Jackson 200-245 ft municipal zone): 35 m thick
    botm[3] = botm[2] - 35.0
    # Standard Layer 5 & 6 before regional basement anchoring
    botm4_std = np.minimum(
        botm[3] - 45.0,
        top_m.astype(np.float64) - np.maximum(b_alluv_m.astype(np.float64), 125.0),
    )
    botm5_std = botm4_std - 80.0
    # Anchor L5-L6 below regional valley basement floor everywhere (extra_deep == 0 on valley floor!)
    extra_deep = np.maximum(0.0, botm5_std - z_base_floor.astype(np.float64))
    botm[4] = botm4_std - 0.35 * extra_deep
    botm[5] = np.minimum(botm[4] - 80.0, z_base_floor.astype(np.float64))

    # Strict monotonicity & min thickness >= 5.0 m assertion everywhere
    thick_0 = top_m.astype(np.float64) - botm[0]
    assert float(thick_0.min()) >= 5.0, f"Layer 1 min thickness {thick_0.min():.2f}m < 5m"
    for k in range(1, NLAY):
        th = botm[k - 1] - botm[k]
        assert float(th.min()) >= 5.0, f"Layer {k + 1} min thickness {th.min():.2f}m < 5m"

    # Verify RIV and DRN cells strictly above botm[0]
    for row in riv_cells:
        r, c = int(row[0]), int(row[1])
        rbot = float(row[4])
        assert rbot > botm[0, r, c] + 1.0, (
            f"RIV cell ({r},{c}) rbot={rbot:.2f} <= botm[0]+1.0={botm[0,r,c]+1.0:.2f}"
        )
    for row in drn_cells:
        r, c = int(row[0]), int(row[1])
        z_d = float(row[3])
        assert z_d > botm[0, r, c] + 1.5, (
            f"DRN cell ({r},{c}) elev={z_d:.2f} <= botm[0]+1.5={botm[0,r,c]+1.5:.2f}"
        )

    print(
        f"[LAYERS] Verified 6 strictly monotonic layers (min thick >= 5.0 m; riv_lowered={riv_lowered}, "
        f"drn_lowered={drn_lowered}, anchored_mtn_cols={int((extra_deep > 0).sum()):,}):"
    )
    for k in range(NLAY):
        upper = top_m.astype(np.float64) if k == 0 else botm[k - 1]
        th = upper - botm[k]
        print(f"  L{k + 1}: thickness {th.min():.1f}..{th.max():.1f} m (med={np.median(th):.1f} m)")
    return botm.astype(np.float32)


def build_boundary_masks(
    active: np.ndarray,
    top_m: np.ndarray,
    base_zone: np.ndarray,
    butte_mask: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    riv_cells: np.ndarray,
    x_2d: np.ndarray,
    snake_x_row: np.ndarray,
    z_riv_floor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ghb_north, ghb_south, irrig_mask, and jac_apron_mask (all 490x355 bool)."""
    # GHB North (M7): active low alluvial throat at Moose (row=0, <= z_riv_floor + 40 m)
    ghb_north = np.zeros((NROW, NCOL), dtype=bool)
    ghb_north[0, :] = (
        active[0, :]
        & (base_zone[0, :] <= 4)
        & (top_m[0, :] <= z_riv_floor[0, :] + 40.0)
    )

    # GHB South (M7): active Snake Canyon alluvial floor at Hoback narrows (row=489, Qal floor only)
    ghb_south = np.zeros((NROW, NCOL), dtype=bool)
    ghb_south[-1, :] = (
        active[-1, :]
        & (base_zone[-1, :] <= 4)
        & (top_m[-1, :] <= z_riv_floor[-1, :] + 25.0)
    )

    # Irrigation mask: West Bank / Lake Creek / Snake River floodplain & South Park irrigated meadows
    riv_mask = np.zeros((NROW, NCOL), dtype=bool)
    for row in riv_cells:
        riv_mask[int(row[0]), int(row[1])] = True

    west_bank_irrig = (
        active
        & (~butte_mask)
        & (~riv_mask)
        & np.isin(base_zone, [1, 2, 3])
        & (x_2d < snake_x_row[:, None] + 300.0)
        & (lat_2d >= 43.445)
        & (lat_2d <= 43.585)
        & (lon_2d >= -110.895)
        & (top_m <= 1975.0)
    )
    south_park_irrig = (
        active
        & (~butte_mask)
        & (~riv_mask)
        & np.isin(base_zone, [1, 2, 3])
        & (lat_2d >= 43.365)
        & (lat_2d <= 43.465)
        & (lon_2d >= -110.835)
        & (lon_2d <= -110.750)
        & (top_m <= 1900.0)
    )
    irrig_mask = west_bank_irrig | south_park_irrig

    # JAC west-ramp / apron PFAS source cells (~650m x 300m)
    aw, as_, ae, an = JAC_APRON_BOX
    jac_apron_mask = (
        active
        & (lon_2d >= aw)
        & (lon_2d <= ae)
        & (lat_2d >= as_)
        & (lat_2d <= an)
    )

    print(
        f"[MASKS] ghb_north={int(ghb_north.sum())} | ghb_south={int(ghb_south.sum())} | "
        f"irrig_mask={int(irrig_mask.sum()):,} | jac_apron_mask={int(jac_apron_mask.sum())}"
    )
    assert ghb_north.sum() >= 10, "ghb_north has too few cells"
    assert ghb_south.sum() >= 3, "ghb_south has too few cells"
    assert jac_apron_mask.sum() >= 12, "jac_apron_mask has too few cells"
    return ghb_north, ghb_south, irrig_mask, jac_apron_mask


def render_qa_map(
    out_path: Path,
    zone_id: np.ndarray,
    top_m: np.ndarray,
    riv_cells: np.ndarray,
    butte_mask: np.ndarray,
    jac_apron_mask: np.ndarray,
    ghb_north: np.ndarray,
    ghb_south: np.ndarray,
    to_utm: pyproj.Transformer,
) -> None:
    """Render QA map showing Layer 2 zone_id, RIV rivers, Bedrock Buttes, and JAC apron."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 11), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = [
        "#e8ecef",  # 0 inactive
        ZONE_CATALOG["1"]["color"],
        ZONE_CATALOG["2"]["color"],
        ZONE_CATALOG["3"]["color"],
        ZONE_CATALOG["4"]["color"],
        ZONE_CATALOG["5"]["color"],
        ZONE_CATALOG["6"]["color"],
        ZONE_CATALOG["7"]["color"],
        ZONE_CATALOG["8"]["color"],
        ZONE_CATALOG["9"]["color"],
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 10.5, 1.0), cmap.N)
    extent_km = [X_MIN / 1000.0, X_MAX / 1000.0, Y_MIN / 1000.0, Y_MAX / 1000.0]

    # Panel 1: Full valley Layer 2 hydrostratigraphic zones
    ax1.imshow(zone_id[1], cmap=cmap, norm=norm, extent=extent_km, origin="upper", interpolation="nearest")
    # Elevation contours on inactive mountains for geographic context
    ax1.contour(
        np.linspace(extent_km[0], extent_km[1], NCOL),
        np.linspace(extent_km[3], extent_km[2], NROW),
        top_m,
        levels=[1900, 2100, 2300, 2600, 3000],
        colors="#555555",
        linewidths=0.4,
        alpha=0.45,
    )

    # Plot RIV cells by stream group
    riv_colors = {
        1: "#0057b8",  # snake_upper
        2: "#003580",  # snake_lower
        3: "#00a6fb",  # gros_ventre
        4: "#00c49a",  # fish_creek
        5: "#ff6b6b",  # flat_creek_upper
        6: "#c1121f",  # flat_creek_lower
        7: "#7209b7",  # hoback
        8: "#2a9d8f",  # spring_creek
        9: "#e76f51",  # mountain_tributaries
    }
    for gid, rcol in riv_colors.items():
        sub = riv_cells[riv_cells[:, 2] == gid]
        if len(sub) > 0:
            rx = (X_MIN + (sub[:, 1] + 0.5) * DELR) / 1000.0
            ry = (Y_MAX - (sub[:, 0] + 0.5) * DELC) / 1000.0
            ax1.scatter(rx, ry, s=2.2, c=rcol, marker="s", linewidths=0, zorder=4)

    # Highlight JAC apron and GHB boundaries
    jr, jc = np.nonzero(jac_apron_mask)
    ax1.scatter(
        (X_MIN + (jc + 0.5) * DELR) / 1000.0,
        (Y_MAX - (jr + 0.5) * DELC) / 1000.0,
        s=14, c="#ff00ff", edgecolors="black", linewidths=0.4, zorder=6, label="JAC Apron PFAS",
    )
    for gmask, gcol in ((ghb_north, "#00ff00"), (ghb_south, "#ffaa00")):
        gr, gc = np.nonzero(gmask)
        ax1.scatter(
            (X_MIN + (gc + 0.5) * DELR) / 1000.0,
            (Y_MAX - (gr + 0.5) * DELC) / 1000.0,
            s=8, c=gcol, marker="s", linewidths=0, zorder=5,
        )

    # Annotate key landmarks
    annots = [
        ("Moose", -110.7166, 43.6538),
        ("JAC Apron", -110.7375, 43.6016),
        ("Blacktail Butte", -110.690, 43.632),
        ("Teton Village", -110.828, 43.583),
        ("Wilson", -110.8755, 43.4998),
        ("W GV Butte", -110.800, 43.488),
        ("E GV Butte", -110.758, 43.515),
        ("Jackson", -110.7624, 43.4799),
        ("Hoback Jct", -110.7323, 43.3262),
    ]
    for label_txt, lo, la in annots:
        ux, uy = to_utm.transform(lo, la)
        ax1.plot(ux / 1000.0, uy / 1000.0, "ko", ms=3.5, zorder=7)
        ax1.text(
            ux / 1000.0 + 0.4,
            uy / 1000.0 + 0.3,
            label_txt,
            fontsize=8.2,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none"),
            zorder=8,
        )

    ax1.set_title(f"MODFLOW 6 Layer 2 Hydrostratigraphic Zones + RIV + Buttes\n(UTM Zone 12N, {NROW}x{NCOL} @ {DELR:.0f} m)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("UTM 12N Easting (km)")
    ax1.set_ylabel("UTM 12N Northing (km)")
    ax1.set_aspect("equal")

    # Panel 2: Zoom on Wilson / West & East GV Buttes / Jackson / JAC Airport
    ax2.imshow(zone_id[1], cmap=cmap, norm=norm, extent=extent_km, origin="upper", interpolation="nearest")
    ax2.contour(
        np.linspace(extent_km[0], extent_km[1], NCOL),
        np.linspace(extent_km[3], extent_km[2], NROW),
        top_m,
        levels=np.arange(1850, 2350, 50),
        colors="#222222",
        linewidths=0.45,
        alpha=0.55,
    )
    for gid, rcol in riv_colors.items():
        sub = riv_cells[riv_cells[:, 2] == gid]
        if len(sub) > 0:
            rx = (X_MIN + (sub[:, 1] + 0.5) * DELR) / 1000.0
            ry = (Y_MAX - (sub[:, 0] + 0.5) * DELC) / 1000.0
            ax2.scatter(rx, ry, s=6.5, c=rcol, marker="s", linewidths=0, zorder=4)
    ax2.scatter(
        (X_MIN + (jc + 0.5) * DELR) / 1000.0,
        (Y_MAX - (jr + 0.5) * DELC) / 1000.0,
        s=22, c="#ff00ff", edgecolors="black", linewidths=0.5, zorder=6,
    )
    for label_txt, lo, la in annots:
        ux, uy = to_utm.transform(lo, la)
        if 508000 <= ux <= 532000 and 4809000 <= uy <= 4834000:
            ax2.plot(ux / 1000.0, uy / 1000.0, "ko", ms=4, zorder=7)
            ax2.text(
                ux / 1000.0 + 0.3,
                uy / 1000.0 + 0.25,
                label_txt,
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.86, edgecolor="none"),
                zorder=8,
            )

    ax2.set_xlim(508.0, 531.0)
    ax2.set_ylim(4809.0, 4834.0)
    ax2.set_title("Detail Zoom: West/East GV Buttes, Wilson, Jackson & JAC Terrace\n(50 m DEM contours; purple = Zone 9 tight bedrock)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("UTM 12N Easting (km)")
    ax2.set_ylabel("UTM 12N Northing (km)")
    ax2.set_aspect("equal")

    # Shared Legend
    legend_handles = [Patch(facecolor="#e8ecef", edgecolor="#aaaaaa", label="0: Inactive mountains")]
    for z in range(1, 10):
        zc = ZONE_CATALOG[str(z)]
        legend_handles.append(Patch(facecolor=zc["color"], edgecolor="#555555", label=f"{z}: {zc['name']}"))
    legend_handles.append(Patch(facecolor="#ff00ff", edgecolor="black", label=f"JAC Apron PFAS Source ({int(jac_apron_mask.sum())} cells)"))
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0.0, 0.11, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, dpi=160)
    plt.close(fig)
    os.replace(tmp_path, out_path)
    print(f"[QA] Rendered {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 3D UTM 12N MODFLOW 6 hydrostratigraphic grid.")
    parser.add_argument("--delr-m", type=float, default=100.0, help="Horizontal cell spacing in meters (default: 100.0).")
    parser.add_argument("--out-dir", type=Path, default=MF6_DIR, help="Output directory for grid_3d.npz/meta/QA PNG.")
    parser.add_argument("--m9-physics", action="store_true", help="Enable M9 hydrostratigraphic/RIV/DRN physics upgrades.")
    parser.add_argument("--m10-grid", action="store_true", help="Enable M10 first-principles basin-wide geology, AMT thickness, anabranches & streambed anisotropy.")
    parser.add_argument("--m10b-grid", action="store_true", help="Enable M10b bounded half-graben B_alluv_m, canyon RIV relief guard, braided-only anabranches & mapped piedmont apron.")
    parser.add_argument("--offline-nhd", action="store_true", help="Skip live USGS NHD HTTP fetch and use local NHD cache / canonical reference river polylines.")
    parser.add_argument(
        "--m10-priors-dir",
        type=Path,
        default=Path("/hd2/data/powjh-water-map/inputs/m10_science_priors"),
        help="Directory with M10 physical priors (used with --m10-grid or --m10b-grid).",
    )
    parser.add_argument(
        "--tucker-ranch-json",
        type=Path,
        default=Path("/hd2/data/powjh-water-map/inputs/m9_calibration/tucker_ranch_reservoirs_drn_navd88.json"),
        help="NAVD88 Tucker Ranch reservoir spillway DRN JSON (used with --m9-physics, --m10-grid, or --m10b-grid).",
    )
    args = parser.parse_args()
    if args.m9_physics and (args.m10_grid or args.m10b_grid):
        raise ValueError("--m9-physics is mutually exclusive with --m10-grid / --m10b-grid!")
    if args.m10_grid and args.m10b_grid:
        raise ValueError("--m10-grid and --m10b-grid are mutually exclusive!")
    m10_like = bool(args.m10_grid or args.m10b_grid)
    m10b_grid = bool(args.m10b_grid)

    configure_grid_resolution(args.delr_m)
    t0 = time.monotonic()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GRID] Building 3D MODFLOW 6 DIS grid: {NLAY} layers x {NROW} rows x {NCOL} cols @ {DELR:.0f}m UTM 12N")
    xc, yc, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm = build_horizontal_grid()
    top_m, dem_arr, dem_tr, dem_inv = load_dem_and_sample_top(DEM_PATH, lon_2d, lat_2d)
    geol_idx, base_zone, palette = rasterize_geology_utm(DATA_DIR, to_utm)
    wt_prior_m, vadose_prior_m, has_wt = sample_tps_prior_wt(DATA_DIR, lon_2d, lat_2d, top_m)
    rivers_utm = fetch_river_geometries(DATA_DIR, to_utm, offline_nhd=args.offline_nhd)
    snake_x_row = compute_snake_centerline_x(rivers_utm["snake"], yc)

    active, dist_to_core_m = build_active_domain(top_m, base_zone, has_wt, rivers_utm, to_utm)
    idomain = np.broadcast_to(active[None, :, :], (NLAY, NROW, NCOL)).astype(np.int32).copy()

    butte_mask, butte_counts = detect_bedrock_buttes(
        top_m, base_zone, active, x_2d, y_2d, lon_2d, lat_2d, geol_idx=geol_idx, palette=palette
    )
    # Verify Elk Refuge municipal wellfield (physical UTM coords of original 100m cells (222,161) and (226,161))
    for check_name, x_u, y_u in (
        ("Elk Refuge North Wellfield", 520650.0, 4814750.0),
        ("Elk Refuge South Wellfield", 520650.0, 4814350.0),
    ):
        rc_r = int(np.clip(round((yc[0] - y_u) / DELC), 0, NROW - 1))
        rc_c = int(np.clip(round((x_u - xc[0]) / DELR), 0, NCOL - 1))
        assert not butte_mask[rc_r, rc_c], (
            f"{check_name} ({rc_r},{rc_c}) was erroneously masked into Zone 9 bedrock buttes!"
        )
    b_alluv_m = build_alluvial_thickness(
        DATA_DIR, top_m, base_zone, butte_mask, active, x_2d, y_2d, to_utm,
        m9_physics=args.m9_physics,
        m10_grid=args.m10_grid,
        m10b_grid=m10b_grid,
        m10_priors_dir=args.m10_priors_dir,
        geol_idx=geol_idx,
        palette=palette,
    )
    riv_cells, riv_incision_m, riv_bed_kv_mult, river_meta = build_riv_cells(
        rivers_utm, active, top_m, dem_arr, dem_inv, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm,
        m9_physics=args.m9_physics,
        m10_grid=args.m10_grid,
        m10b_grid=m10b_grid,
        base_zone=base_zone,
        geol_idx=geol_idx,
        palette=palette,
        tucker_ranch_json=args.tucker_ranch_json if m10_like else None,
    )
    z_riv_floor, z_base_floor = compute_valley_floor_datum(riv_cells)
    ghb_north, ghb_south, irrig_mask, jac_apron_mask = build_boundary_masks(
        active, top_m, base_zone, butte_mask, lon_2d, lat_2d, riv_cells, x_2d, snake_x_row, z_riv_floor
    )
    drn_cells, drn_meta = build_drn_cells(
        dem_arr, dem_tr, dem_inv, active, top_m, base_zone, butte_mask, irrig_mask,
        riv_cells, z_riv_floor, lon_2d, lat_2d, from_utm, geol_idx, palette,
        m9_physics=args.m9_physics,
        tucker_ranch_json=args.tucker_ranch_json if (args.m9_physics or m10_like) else None,
    )
    botm_m = build_layer_bottoms(top_m, base_zone, b_alluv_m, riv_cells, drn_cells, z_base_floor)
    zone_id, kh_prior_mult_3d, kv_aniso_mult_3d, sy_prior_3d, m9_zone_meta = build_zones_3d(
        base_zone, geol_idx, palette, active, butte_mask, x_2d, lon_2d, lat_2d,
        snake_x_row, b_alluv_m, top_m, botm_m, z_riv_floor, dist_to_core_m,
        riv_cells=riv_cells,
        m9_physics=args.m9_physics,
        m10_grid=args.m10_grid,
        m10b_grid=m10b_grid,
        data_dir=DATA_DIR,
        to_utm=to_utm,
    )

    # Save grid_3d.npz atomically
    npz_path = out_dir / "grid_3d.npz"
    tmp_npz = out_dir / "grid_3d.tmp.npz"
    save_kwargs: dict[str, Any] = dict(
        xc=xc,
        yc=yc,
        lon_grid=lon_2d,
        lat_grid=lat_2d,
        top_m=top_m,
        botm_m=botm_m,
        idomain=idomain,
        zone_id=zone_id,
        vadose_prior_m=vadose_prior_m,
        wt_prior_m=wt_prior_m,
        b_alluv_m=b_alluv_m,
        butte_mask=butte_mask,
        riv_cells=riv_cells,
        drn_cells=drn_cells,
        z_riv_floor=z_riv_floor,
        dist_to_core_m=dist_to_core_m,
        ghb_north=ghb_north,
        ghb_south=ghb_south,
        irrig_mask=irrig_mask,
        jac_apron_mask=jac_apron_mask,
    )
    if args.m9_physics:
        save_kwargs["kh_prior_mult_3d"] = kh_prior_mult_3d
        save_kwargs["kv_aniso_mult_3d"] = kv_aniso_mult_3d
    elif m10_like:
        save_kwargs["kh_prior_mult_3d"] = kh_prior_mult_3d
        save_kwargs["kv_aniso_mult_3d"] = kv_aniso_mult_3d
        save_kwargs["sy_prior_3d"] = sy_prior_3d
        save_kwargs["riv_incision_m"] = riv_incision_m
        save_kwargs["riv_bed_kv_mult"] = riv_bed_kv_mult
    np.savez_compressed(tmp_npz, **save_kwargs)
    os.replace(tmp_npz, npz_path)
    print(f"[OUT] Wrote {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")

    # Build metadata JSON
    riv_counts_by_group = {
        RIV_GROUPS[gid]["name"]: int((riv_cells[:, 2] == gid).sum())
        for gid in sorted(RIV_GROUPS)
    }
    zone_counts_by_layer = {
        f"layer_{k + 1}": {str(z): int((zone_id[k] == z).sum()) for z in range(1, 10)}
        for k in range(NLAY)
    }
    meta = {
        "generated_at": utc_now_iso(),
        "model_grid_version": "M10b" if m10b_grid else ("M10" if args.m10_grid else ("M9" if args.m9_physics else "M8a")),
        "crs": "EPSG:26912",
        "vertical_datum": "NAVD88 (m)",
        "units": "meters",
        "grid": {
            "nlay": NLAY,
            "nrow": NROW,
            "ncol": NCOL,
            "delr_m": DELR,
            "delc_m": DELC,
            "x_min": X_MIN,
            "x_max": X_MAX,
            "y_min": Y_MIN,
            "y_max": Y_MAX,
            "xorigin": X_MIN,
            "yorigin": Y_MIN,
            "row_order": "north_to_south",
            "col_order": "west_to_east",
        },
        "active_cells_per_layer": [int((idomain[k] == 1).sum()) for k in range(NLAY)],
        "total_active_cells": int((idomain == 1).sum()),
        "top_m_active_range": [round(float(top_m[active].min()), 2), round(float(top_m[active].max()), 2)],
        "botm_m_min_thickness_m": round(
            float(min((top_m - botm_m[0]).min(), *( (botm_m[k - 1] - botm_m[k]).min() for k in range(1, NLAY) ))),
            2,
        ),
        "zones": ZONE_CATALOG,
        "zone_counts_by_layer": zone_counts_by_layer,
        "buttes": {
            "boxes_wgs84": BUTTE_BOXES,
            "cell_counts": butte_counts,
            "total_butte_cells": int(butte_mask.sum()),
        },
        "riv": {
            "columns": ["row", "col", "group_id", "thalweg_m", "rbot_m", "chainage_frac", "cell_len_m", "width_m"],
            "total_riv_cells": int(len(riv_cells)),
            "groups": {str(k): v for k, v in RIV_GROUPS.items()},
            "counts_by_group": riv_counts_by_group,
            "rivers": river_meta,
        },
        "drn": drn_meta,
        "boundaries": {
            "ghb_north_cells": int(ghb_north.sum()),
            "ghb_south_cells": int(ghb_south.sum()),
            "irrig_mask_cells": int(irrig_mask.sum()),
            "jac_apron_cells": int(jac_apron_mask.sum()),
            "jac_apron_bbox_wgs84": list(JAC_APRON_BOX),
        },
        "m9_physics": m9_zone_meta,
        "npz_arrays": list(save_kwargs.keys()),
    }
    meta_path = out_dir / "grid_3d_meta.json"
    tmp_meta = out_dir / "grid_3d_meta.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    print(f"[OUT] Wrote {meta_path} ({meta_path.stat().st_size / 1e3:.1f} KB)")

    qa_path = out_dir / "qa_grid_zones.png"
    render_qa_map(
        qa_path, zone_id, top_m, riv_cells, butte_mask, jac_apron_mask, ghb_north, ghb_south, to_utm
    )

    print(f"\n[DONE] Built 3D MODFLOW 6 grid in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
