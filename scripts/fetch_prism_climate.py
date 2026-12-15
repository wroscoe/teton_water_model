#!/usr/bin/env python3
"""Fetch, crop, cache, and process PRISM 800 m 30-year climate normals (1991-2020)
for the Jackson Hole 3D groundwater model (M8).

Primary source (HTTP 200, no API key):
  https://data.prism.oregonstate.edu/normals/us/800m/{var}/monthly/prism_{var}_us_30s_2020{MM}_avg_30y.zip
  Variables: ppt (mm/mo), tmean (degC), tmin (degC), tmax (degC), soltotal (MJ/m^2/d), vpdmax (hPa)

Automated fallback (only if PRISM is unavailable):
  Open-Meteo ERA5 archive (precipitation_sum, temperature_2m_mean, et0_fao_evapotranspiration)
  on a 6x8 spatial grid fused with cached SNOTEL stations.

Outputs (cached outside repo):
  - /hd2/cache/powjh-water-map/mf6/forcing/prism_800m/prism_normals_cropped.npz
  - /hd2/cache/powjh-water-map/mf6/forcing/prism_800m/prism_normals_meta.json

Run with:
  /srv/work/powjh-water-map/.venv-gpu/bin/python scripts/fetch_prism_climate.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds as window_from_bounds
import requests

PRISM_OUT_DIR = Path("/hd2/cache/powjh-water-map/mf6/forcing/prism_800m")
PRISM_NPZ_PATH = PRISM_OUT_DIR / "prism_normals_cropped.npz"
PRISM_META_PATH = PRISM_OUT_DIR / "prism_normals_meta.json"
OPENMETEO_JAC_PATH = Path("/hd2/cache/powjh-water-map/mf6/forcing/raw/openmeteo_jac_daily.json")
SNOTEL_PATH = Path("/hd2/cache/powjh-water-map/mf6/forcing/raw/awdb_snotel_daily.json")

# Crop bounding box (WGS84 lon_w, lat_s, lon_e, lat_n) covering Jackson Hole + surrounding ranges
CROP_BOUNDS = (-111.15, 43.15, -110.35, 44.05)

PRISM_VARS = ("ppt", "tmean", "tmin", "tmax", "soltotal", "vpdmax")
DAYS_IN_MONTH = np.array([31.0, 28.25, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0], dtype=np.float64)

# Jackson Hole Airport reference point for FAO ET0 calibration
JAC_LON, JAC_LAT = -110.7377, 43.6073
DEFAULT_JAC_FAO_ET0_ANNUAL_MM = 957.8

# Spot-check landmarks across the east-west rain shadow
SPOT_CHECKS: list[tuple[str, float, float]] = [
    ("Rendezvous / Teton Flank", -110.870, 43.596),
    ("Teton Village Base", -110.828, 43.583),
    ("Wilson", -110.875, 43.500),
    ("Jackson Hole Airport (JAC)", -110.738, 43.607),
    ("Town of Jackson", -110.762, 43.480),
    ("Elk Refuge / Kelly Fan", -110.675, 43.590),
    ("South Park", -110.785, 43.420),
    ("Hoback Junction", -110.732, 43.326),
]


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _download_prism_crop(var: str, suffix: str) -> tuple[str, str, np.ndarray, Affine, str]:
    """Stream one PRISM 800 m ZIP into memory, extract the .tif, and window-crop to CROP_BOUNDS."""
    url = f"https://data.prism.oregonstate.edu/normals/us/800m/{var}/monthly/prism_{var}_us_30s_{suffix}_avg_30y.zip"
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.get(
                url,
                timeout=90,
                headers={"User-Agent": "powjh-water-map/1.0 (hydrogeology-research)"},
            )
            resp.raise_for_status()
            zf = zipfile.ZipFile(io.BytesIO(resp.content))
            tifs = [n for n in zf.namelist() if n.lower().endswith(".tif")]
            if not tifs:
                raise RuntimeError(f"No .tif inside {url}")
            tif_bytes = zf.read(tifs[0])
            with rasterio.MemoryFile(tif_bytes) as mf:
                with mf.open() as src:
                    w, s, e, n = CROP_BOUNDS
                    win = window_from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
                    arr = src.read(1, window=win).astype(np.float32)
                    nodata = src.nodata
                    if nodata is not None:
                        arr = np.where(np.isclose(arr, float(nodata)), np.nan, arr).astype(np.float32)
                    tr = src.window_transform(win)
                    crs_str = src.crs.to_string() if src.crs else "EPSG:4269"
                    return var, suffix, arr, tr, crs_str
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to fetch PRISM {var} {suffix} ({url}): {last_exc}")


def fetch_openmeteo_jac_et0_monthly() -> tuple[np.ndarray | None, float]:
    """Query Open-Meteo ERA5 archive at JAC (1991-2020) for monthly FAO ET0 (mm/day) and annual total (mm/yr)."""
    try:
        resp = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": JAC_LAT,
                "longitude": JAC_LON,
                "start_date": "1991-01-01",
                "end_date": "2020-12-31",
                "daily": "et0_fao_evapotranspiration,precipitation_sum,temperature_2m_mean",
                "timezone": "UTC",
            },
            timeout=60,
        )
        resp.raise_for_status()
        d = resp.json()["daily"]
        times = d["time"]
        et0 = np.array([np.nan if v is None else float(v) for v in d["et0_fao_evapotranspiration"]], dtype=np.float64)
        months = np.array([int(t[5:7]) for t in times], dtype=np.int32)
        monthly_mm_d = np.array([float(np.nanmean(et0[months == m])) for m in range(1, 13)], dtype=np.float64)
        annual_mm = float(np.sum(monthly_mm_d * DAYS_IN_MONTH))
        return monthly_mm_d, annual_mm
    except Exception as exc:
        print(f"[PET] Open-Meteo JAC FAO ET0 lookup failed ({exc}); using default {DEFAULT_JAC_FAO_ET0_ANNUAL_MM:.1f} mm/yr", file=sys.stderr)
        return None, DEFAULT_JAC_FAO_ET0_ANNUAL_MM


def fetch_openmeteo_era5_fallback() -> dict[str, Any]:
    """Fallback if PRISM servers are unreachable: 6x8 Open-Meteo ERA5 grid fused with SNOTEL."""
    print("[FALLBACK] Querying Open-Meteo ERA5 6x8 spatial grid...", file=sys.stderr)
    w, s, e, n = CROP_BOUNDS
    nx, ny = 8, 6
    lons = np.linspace(w + 0.05, e - 0.05, nx)
    lats = np.linspace(n - 0.05, s + 0.05, ny)
    tr = from_bounds(w, s, e, n, nx, ny)

    ppt = np.zeros((12, ny, nx), dtype=np.float32)
    tmean = np.zeros((12, ny, nx), dtype=np.float32)
    tmin = np.zeros((12, ny, nx), dtype=np.float32)
    tmax = np.zeros((12, ny, nx), dtype=np.float32)
    soltotal = np.zeros((12, ny, nx), dtype=np.float32)
    vpdmax = np.zeros((12, ny, nx), dtype=np.float32)
    pet0 = np.zeros((12, ny, nx), dtype=np.float32)

    for iy, la in enumerate(lats):
        for ix, lo in enumerate(lons):
            resp = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": round(float(la), 4),
                    "longitude": round(float(lo), 4),
                    "start_date": "1991-01-01",
                    "end_date": "2020-12-31",
                    "daily": "precipitation_sum,temperature_2m_mean,temperature_2m_min,temperature_2m_max,shortwave_radiation_sum,et0_fao_evapotranspiration",
                    "timezone": "UTC",
                },
                timeout=60,
            )
            resp.raise_for_status()
            d = resp.json()["daily"]
            months = np.array([int(t[5:7]) for t in d["time"]], dtype=np.int32)
            p_arr = np.array([0.0 if v is None else float(v) for v in d["precipitation_sum"]])
            tm_arr = np.array([np.nan if v is None else float(v) for v in d["temperature_2m_mean"]])
            tn_arr = np.array([np.nan if v is None else float(v) for v in d["temperature_2m_min"]])
            tx_arr = np.array([np.nan if v is None else float(v) for v in d["temperature_2m_max"]])
            sr_arr = np.array([np.nan if v is None else float(v) for v in d["shortwave_radiation_sum"]])
            et_arr = np.array([np.nan if v is None else float(v) for v in d["et0_fao_evapotranspiration"]])
            for m in range(1, 13):
                mm = months == m
                ppt[m - 1, iy, ix] = float(np.sum(p_arr[mm]) / 30.0)
                tmean[m - 1, iy, ix] = float(np.nanmean(tm_arr[mm]))
                tmin[m - 1, iy, ix] = float(np.nanmean(tn_arr[mm]))
                tmax[m - 1, iy, ix] = float(np.nanmean(tx_arr[mm]))
                soltotal[m - 1, iy, ix] = float(np.nanmean(sr_arr[mm]))
                pet0[m - 1, iy, ix] = float(np.nanmean(et_arr[mm])) if tmean[m - 1, iy, ix] > -2.0 else 0.0
    return {
        "source": "openmeteo_era5_fallback",
        "crs": "EPSG:4326",
        "transform": tr,
        "ppt": ppt,
        "tmean": tmean,
        "tmin": tmin,
        "tmax": tmax,
        "soltotal": soltotal,
        "vpdmax": vpdmax,
        "ppt_annual": ppt.sum(axis=0),
        "tmean_annual": tmean.mean(axis=0),
        "pet0_override": pet0,
    }


def sample_lonlat_bilinear(arr: np.ndarray, tr: Affine, lon: float, lat: float) -> np.ndarray:
    """Sample 2D (ny, nx) or 3D (M, ny, nx) array bilinearly at (lon, lat)."""
    col_f, row_f = (~tr) * (lon, lat)
    c_f = col_f - 0.5
    r_f = row_f - 0.5
    ny, nx = arr.shape[-2], arr.shape[-1]
    r0 = int(np.clip(math.floor(r_f), 0, ny - 2))
    c0 = int(np.clip(math.floor(c_f), 0, nx - 2))
    dr = float(np.clip(r_f - r0, 0.0, 1.0))
    dc = float(np.clip(c_f - c0, 0.0, 1.0))
    return (
        (1.0 - dr) * (1.0 - dc) * arr[..., r0, c0]
        + (1.0 - dr) * dc * arr[..., r0, c0 + 1]
        + dr * (1.0 - dc) * arr[..., r0 + 1, c0]
        + dr * dc * arr[..., r0 + 1, c0 + 1]
    )


def compute_hargreaves_pet0(
    tmean: np.ndarray,
    tmin: np.ndarray,
    tmax: np.ndarray,
    soltotal: np.ndarray,
    tr: Affine,
    jac_target_annual_mm: float,
    jac_monthly_ref_mm_d: np.ndarray | None = None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Compute monthly Reference ET PET_0 (12, ny, nx) in mm/day using Hargreaves-Samani
    radiation formulation with PRISM soltotal (R_s / 2.45), zero when tmean <= -2 C,
    calibrated with a single scalar c_et to match Open-Meteo FAO et0 at JAC."""
    # Uncalibrated Hargreaves-Samani radiation kernel:
    # R_s (MJ/m^2/d) / 2.45 -> mm/d equivalent; combine with (tmean + 17.8) and diurnal range
    # Use (tmax - tmin)^0.25 which captures vapor-pressure/aridity enhancement while using actual R_s
    rs_eq = np.maximum(soltotal.astype(np.float64), 0.0) / 2.45
    t_fac = np.maximum(tmean.astype(np.float64) + 17.8, 0.0)
    td_fac = np.power(np.maximum(tmax.astype(np.float64) - tmin.astype(np.float64), 1.0), 0.25)
    raw = rs_eq * t_fac * td_fac
    raw = np.where(tmean <= -2.0, 0.0, raw)

    # Calibrate single scalar c_et at JAC
    jac_raw = sample_lonlat_bilinear(raw, tr, JAC_LON, JAC_LAT)
    jac_raw_annual = float(np.sum(jac_raw * DAYS_IN_MONTH))
    c_et = float(jac_target_annual_mm / max(jac_raw_annual, 1e-6))
    pet0 = (c_et * raw).astype(np.float32)

    jac_pet0 = sample_lonlat_bilinear(pet0.astype(np.float64), tr, JAC_LON, JAC_LAT)
    diag: dict[str, Any] = {
        "c_et": round(c_et, 6),
        "jac_target_annual_mm": round(float(jac_target_annual_mm), 2),
        "jac_modeled_annual_mm": round(float(np.sum(jac_pet0 * DAYS_IN_MONTH)), 2),
        "jac_monthly_modeled_mm_d": [round(float(x), 3) for x in jac_pet0],
    }
    if jac_monthly_ref_mm_d is not None:
        corr = float(np.corrcoef(jac_pet0, jac_monthly_ref_mm_d)[0, 1])
        rmse = float(np.sqrt(np.mean((jac_pet0 - jac_monthly_ref_mm_d) ** 2)))
        diag["jac_monthly_openmeteo_mm_d"] = [round(float(x), 3) for x in jac_monthly_ref_mm_d]
        diag["jac_monthly_corr"] = round(corr, 4)
        diag["jac_monthly_rmse_mm_d"] = round(rmse, 3)
    return pet0, c_et, diag


def fetch_and_cache_prism(out_dir: Path = PRISM_OUT_DIR, force: bool = False) -> Path:
    """Fetch PRISM 800 m monthly + annual normals, crop, compute PET_0, and save compact NPZ + meta JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "prism_normals_cropped.npz"
    meta_path = out_dir / "prism_normals_meta.json"
    if npz_path.is_file() and meta_path.is_file() and not force:
        print(f"[PRISM] Using cached {npz_path} ({npz_path.stat().st_size / 1e3:.1f} KB)")
        return npz_path

    t0 = time.monotonic()
    jac_monthly_ref, jac_annual_target = fetch_openmeteo_jac_et0_monthly()

    # Build download task list: 6 vars x 12 months + annual ppt & tmean
    tasks: list[tuple[str, str]] = []
    for var in PRISM_VARS:
        for m in range(1, 13):
            tasks.append((var, f"2020{m:02d}"))
    tasks.append(("ppt", "2020"))
    tasks.append(("tmean", "2020"))

    data_by_key: dict[tuple[str, str], np.ndarray] = {}
    ref_tr: Affine | None = None
    ref_crs = "EPSG:4269"
    source_tag = "prism_800m_30y_1991_2020"
    pet0_override: np.ndarray | None = None

    print(f"[PRISM] Downloading & window-cropping {len(tasks)} PRISM 800 m GeoTIFF ZIPs in-memory...")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_download_prism_crop, var, suf) for var, suf in tasks]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                var, suf, arr, tr, crs_str = fut.result()
                data_by_key[(var, suf)] = arr
                if ref_tr is None:
                    ref_tr = tr
                    ref_crs = crs_str
                done += 1
                if done % 12 == 0 or done == len(tasks):
                    print(f"  [PRISM] {done:2d}/{len(tasks)} done ({time.monotonic() - t0:.1f}s)")

        assert ref_tr is not None
        stacked: dict[str, np.ndarray] = {}
        for var in PRISM_VARS:
            stacked[var] = np.stack([data_by_key[(var, f"2020{m:02d}")] for m in range(1, 13)], axis=0).astype(np.float32)
        ppt_annual = data_by_key[("ppt", "2020")].astype(np.float32)
        tmean_annual = data_by_key[("tmean", "2020")].astype(np.float32)
    except Exception as exc:
        print(f"[PRISM] WARNING: PRISM fetch failed ({exc}); activating Open-Meteo ERA5 fallback.", file=sys.stderr)
        fb = fetch_openmeteo_era5_fallback()
        source_tag = fb["source"]
        ref_crs = fb["crs"]
        ref_tr = fb["transform"]
        stacked = {v: fb[v] for v in PRISM_VARS}
        ppt_annual = fb["ppt_annual"]
        tmean_annual = fb["tmean_annual"]
        pet0_override = fb["pet0_override"]

    if pet0_override is not None:
        pet0_mm_d = pet0_override
        c_et = 1.0
        pet_diag = {"source": "openmeteo_direct_et0", "c_et": 1.0}
    else:
        pet0_mm_d, c_et, pet_diag = compute_hargreaves_pet0(
            stacked["tmean"],
            stacked["tmin"],
            stacked["tmax"],
            stacked["soltotal"],
            ref_tr,
            jac_target_annual_mm=jac_annual_target,
            jac_monthly_ref_mm_d=jac_monthly_ref,
        )

    tr6 = np.array([ref_tr.a, ref_tr.b, ref_tr.c, ref_tr.d, ref_tr.e, ref_tr.f], dtype=np.float64)
    tmp_npz = out_dir / "prism_normals_cropped.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        ppt=stacked["ppt"],
        tmean=stacked["tmean"],
        tmin=stacked["tmin"],
        tmax=stacked["tmax"],
        soltotal=stacked["soltotal"],
        vpdmax=stacked["vpdmax"],
        ppt_annual_mm=ppt_annual,
        tmean_annual_c=tmean_annual,
        pet0_mm_d=pet0_mm_d,
        transform_6=tr6,
        days_in_month=DAYS_IN_MONTH,
    )
    os.replace(tmp_npz, npz_path)

    # Spot-check east-west rain shadow
    spots: dict[str, dict[str, float]] = {}
    for name, lo, la in SPOT_CHECKS:
        p_ann = float(sample_lonlat_bilinear(ppt_annual.astype(np.float64), ref_tr, lo, la))
        p_sum = float(np.sum(sample_lonlat_bilinear(stacked["ppt"].astype(np.float64), ref_tr, lo, la)))
        tm_ann = float(sample_lonlat_bilinear(tmean_annual.astype(np.float64), ref_tr, lo, la))
        pet_m = sample_lonlat_bilinear(pet0_mm_d.astype(np.float64), ref_tr, lo, la)
        pet_ann = float(np.sum(pet_m * DAYS_IN_MONTH))
        spots[name] = {
            "lon": lo,
            "lat": la,
            "ppt_annual_mm": round(p_ann, 1),
            "ppt_monthly_sum_mm": round(p_sum, 1),
            "tmean_annual_c": round(tm_ann, 2),
            "pet0_annual_mm": round(pet_ann, 1),
            "pet0_july_mm_d": round(float(pet_m[6]), 2),
        }

    meta = {
        "generated_at": utc_now_iso(),
        "source": source_tag,
        "crs": ref_crs,
        "crop_bounds_wgs84": list(CROP_BOUNDS),
        "shape_2d": [int(ppt_annual.shape[0]), int(ppt_annual.shape[1])],
        "transform_6": [float(x) for x in tr6],
        "pet_calibration": pet_diag,
        "spot_checks": spots,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    tmp_meta = out_dir / "prism_normals_meta.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    print(f"[PRISM] Cached {npz_path} ({npz_path.stat().st_size / 1e3:.1f} KB) & {meta_path} in {time.monotonic() - t0:.1f}s")
    return npz_path


def _warp_to_utm(
    src_arr: np.ndarray,
    src_transform: Affine,
    src_crs: CRS,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
    dst_crs: CRS,
) -> np.ndarray:
    """Warp 2D (ny, nx) or 3D (M, ny, nx) float32 raster onto target UTM 12N grid via bilinear reproject."""
    if src_arr.ndim == 2:
        dst = np.empty(dst_shape, dtype=np.float32)
        reproject(
            source=src_arr.astype(np.float32),
            destination=dst,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        return dst
    out = np.empty((src_arr.shape[0], dst_shape[0], dst_shape[1]), dtype=np.float32)
    for i in range(src_arr.shape[0]):
        reproject(
            source=src_arr[i].astype(np.float32),
            destination=out[i],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
    return out


def build_prism_grid_arrays(
    meta: dict[str, Any],
    top_m: np.ndarray | None = None,
    zone_l0: np.ndarray | None = None,
    act2d: np.ndarray | None = None,
    prism_npz_path: Path = PRISM_NPZ_PATH,
    prism_meta_path: Path = PRISM_META_PATH,
) -> dict[str, np.ndarray]:
    """Warp cached PRISM 800 m climate & PET arrays onto any UTM 12N model grid (100 m or 50 m)
    and compute monthly & quarterly soil-water-balance diffuse net recharge.

    `meta` can be either:
      - `grid_3d_meta.json` dict (with `meta["grid"]` containing `nrow, ncol, x_min, x_max, y_min, y_max, delr_m, delc_m`)
      - or `ctx` dict returned by `build_mf6_gwf.load_static_context()` (containing `xc, yc, nrow, ncol, top, zone, act2d`).

    Returns dict of float64 arrays:
      - ppt_mm_mo (12, nrow, ncol)
      - tmean_c (12, nrow, ncol)
      - pet0_mm_d (12, nrow, ncol)
      - ppt_annual_mm (nrow, ncol)
      - swb_rch_m_d (12, nrow, ncol)          monthly soil-water-balance diffuse net recharge (m/d)
      - swb_rch_annual_m_d (nrow, ncol)       annual mean diffuse net recharge (m/d)
      - swb_rch_q_m_d (4, nrow, ncol)         quarterly climatology diffuse net recharge (m/d)
      - pet0_q_m_d (4, nrow, ncol)            quarterly climatology PET_0 (mm/d)
      - pet0_annual_mm_d (nrow, ncol)         annual mean PET_0 (mm/d)
      - swb_surplus_annual_mm (nrow, ncol)    total annual soil-water surplus before infiltration split (mm/yr)
    """
    if not prism_npz_path.is_file():
        raise FileNotFoundError(
            f"PRISM cache not found at {prism_npz_path}. Run scripts/fetch_prism_climate.py first."
        )

    if "grid" in meta:
        g = meta["grid"]
        nrow = int(g["nrow"])
        ncol = int(g["ncol"])
        x_min = float(g["x_min"])
        x_max = float(g["x_max"])
        y_min = float(g["y_min"])
        y_max = float(g["y_max"])
        delr = float(g["delr_m"])
        delc = float(g["delc_m"])
    else:
        nrow = int(meta["nrow"])
        ncol = int(meta["ncol"])
        xc = np.asarray(meta["xc"], dtype=np.float64)
        yc = np.asarray(meta["yc"], dtype=np.float64)
        delr = float(abs(xc[1] - xc[0])) if len(xc) > 1 else float(meta.get("delr_m", 100.0))
        delc = float(abs(yc[0] - yc[1])) if len(yc) > 1 else float(meta.get("delc_m", 100.0))
        x_min = float(xc[0] - 0.5 * delr)
        x_max = float(xc[-1] + 0.5 * delr)
        y_max = float(yc[0] + 0.5 * delc)
        y_min = float(yc[-1] - 0.5 * delc)
        if top_m is None and "top" in meta:
            top_m = np.asarray(meta["top"], dtype=np.float64)
        if zone_l0 is None and "zone" in meta:
            z_arr = np.asarray(meta["zone"])
            zone_l0 = z_arr[0] if z_arr.ndim == 3 else z_arr
        if act2d is None and "act2d" in meta:
            act2d = np.asarray(meta["act2d"], dtype=bool)

    dst_transform = from_bounds(x_min, y_min, x_max, y_max, ncol, nrow)
    dst_crs = CRS.from_epsg(26912)

    z = np.load(prism_npz_path)
    tr6 = z["transform_6"]
    src_transform = Affine(tr6[0], tr6[1], tr6[2], tr6[3], tr6[4], tr6[5])
    src_crs_str = "EPSG:4269"
    if prism_meta_path.is_file():
        src_crs_str = json.loads(prism_meta_path.read_text(encoding="utf-8")).get("crs", "EPSG:4269")
    src_crs = CRS.from_string(src_crs_str)

    ppt = _warp_to_utm(z["ppt"], src_transform, src_crs, (nrow, ncol), dst_transform, dst_crs).astype(np.float64)
    tmean = _warp_to_utm(z["tmean"], src_transform, src_crs, (nrow, ncol), dst_transform, dst_crs).astype(np.float64)
    pet0_mm_d = _warp_to_utm(z["pet0_mm_d"], src_transform, src_crs, (nrow, ncol), dst_transform, dst_crs).astype(np.float64)
    ppt_annual_mm = _warp_to_utm(z["ppt_annual_mm"], src_transform, src_crs, (nrow, ncol), dst_transform, dst_crs).astype(np.float64)

    ppt = np.maximum(np.nan_to_num(ppt, nan=0.0), 0.0)
    tmean = np.nan_to_num(tmean, nan=0.0)
    pet0_mm_d = np.maximum(np.nan_to_num(pet0_mm_d, nan=0.0), 0.0)
    ppt_annual_mm = np.maximum(np.nan_to_num(ppt_annual_mm, nan=0.0), 0.0)

    # -------------------------------------------------------------------------
    # Monthly Soil-Water-Balance (SWB) Diffuse Net Recharge Model
    # -------------------------------------------------------------------------
    # 1. Snow accumulation & degree-day melt (periodic steady state over 2 water years, Oct->Sep)
    water_year_order = [9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    ddf_mm_c_d = 3.5   # Mountain snowmelt degree-day factor (mm / degC / d)
    t_melt_c = -1.0    # Melt onset threshold (degC; monthly mean)

    swe = np.zeros((nrow, ncol), dtype=np.float64)
    water_avail_mm = np.zeros((12, nrow, ncol), dtype=np.float64)
    for cyc in range(2):
        for m in water_year_order:
            tm = tmean[m]
            f_rain = np.clip((tm + 2.0) / 4.0, 0.0, 1.0)
            rain_m = ppt[m] * f_rain
            snow_m = ppt[m] * (1.0 - f_rain)
            swe = swe + snow_m
            melt_pot = ddf_mm_c_d * np.maximum(tm - t_melt_c, 0.0) * DAYS_IN_MONTH[m]
            melt = np.minimum(swe, melt_pot)
            swe = swe - melt
            if cyc == 1:
                water_avail_mm[m] = rain_m + melt

    # 2. Periodic soil-moisture bucket with Budyko (Turc-Pike) actual ET + smooth softplus drainage
    # Coarse Pinedale outwash / Snake River cobble gravel has modest root-zone field capacity (50-65 mm),
    # glacial loess/till retains more moisture (80 mm), and thin rocky mountain soils hold ~35-45 mm.
    s_max = np.full((nrow, ncol), 65.0, dtype=np.float64)
    if zone_l0 is not None:
        s_max = np.where(np.isin(zone_l0, [1, 2, 7, 8]), 50.0, s_max)
        s_max = np.where(zone_l0 == 3, 55.0, s_max)
        s_max = np.where(zone_l0 == 4, 80.0, s_max)
        s_max = np.where(zone_l0 == 5, 55.0, s_max)
        s_max = np.where(np.isin(zone_l0, [6, 9]), 35.0, s_max)

    sm = 0.5 * s_max
    surplus_raw_mm = np.zeros((12, nrow, ncol), dtype=np.float64)
    soft_w = 6.0  # mm smooth transition width near field capacity
    for cyc in range(2):
        for m in water_year_order:
            pet_m = pet0_mm_d[m] * DAYS_IN_MONTH[m]
            w_in = water_avail_mm[m]
            # Rapid macropore/cobble preferential snowmelt bypass (10% of liquid input bypasses root zone)
            bypass = 0.10 * w_in
            w_tot = sm + (w_in - bypass)
            # Turc-Pike Budyko ET on available soil water (smooth, strictly <= min(w_tot, pet_m))
            aet = (w_tot * pet_m) / np.sqrt(w_tot * w_tot + pet_m * pet_m + 1e-12)
            w_rem = np.maximum(w_tot - aet, 0.0)
            # Smooth softplus drainage above field capacity s_max
            diff = (w_rem - s_max) / soft_w
            sp = np.where(diff > 30.0, diff, np.log1p(np.exp(np.clip(diff, -50.0, 30.0))))
            drain = soft_w * sp
            drain = np.minimum(drain, np.maximum(w_rem - 0.1 * s_max, 0.0))
            sm = np.maximum(w_rem - drain, 0.0)
            if cyc == 1:
                surplus_raw_mm[m] = drain + bypass

    # Vadose-zone exponential drainage lag (tau ~ 1.5 months through 10-80 ft gravel/loess vadose zone)
    # Conserves exact annual mass while spreading spring snowmelt pulse realistically into Q2/Q3/Q4!
    alpha_vad = 1.0 - math.exp(-1.0 / 1.5)
    vad_store = np.zeros((nrow, ncol), dtype=np.float64)
    surplus_mm = np.zeros((12, nrow, ncol), dtype=np.float64)
    for cyc in range(3):
        for m in range(12):
            vad_store = vad_store + surplus_raw_mm[m]
            out_m = alpha_vad * vad_store
            vad_store = vad_store - out_m
            if cyc == 2:
                surplus_mm[m] = out_m

    # 3. Zone & topographic-slope infiltration partitioning (fraction of surplus becoming deep recharge)
    f_infil = np.full((nrow, ncol), 0.72, dtype=np.float64)
    if zone_l0 is not None:
        zone_infil = {
            1: 0.85,  # Coarse Snake River alluvium
            2: 0.78,  # Floodplain alluvium
            3: 0.82,  # Alluvial fan & terrace gravel
            4: 0.55,  # Glacial drift, moraine & loess
            5: 0.45,  # Colluvium / landslide / Tertiary basin fill
            6: 0.32,  # Fractured mountain bedrock
            7: 0.86,  # JAC Pinedale outwash terrace
            8: 0.84,  # West Bank / Fish Creek alluvium
            9: 0.16,  # Semi-arid bedrock buttes
        }
        for zid, fv in zone_infil.items():
            f_infil = np.where(zone_l0 == zid, fv, f_infil)

    if top_m is not None:
        dy_t, dx_t = np.gradient(top_m.astype(np.float64), delc, delr)
        slope = np.hypot(dx_t, dy_t)
        # Gentle slopes retain ~85-100% infiltration; steep canyon walls partition more surplus to runoff
        slope_fac = 1.0 / (1.0 + (slope / 0.28) ** 2)
        f_infil = f_infil * np.clip(slope_fac, 0.25, 1.0)

    # Convert monthly recharge (mm/month) -> m/day
    swb_rch_m_d = (surplus_mm * f_infil[None, :, :] / DAYS_IN_MONTH[:, None, None]) * 1e-3
    if act2d is not None:
        swb_rch_m_d = np.where(act2d[None, :, :], swb_rch_m_d, 0.0)

    total_days = float(DAYS_IN_MONTH.sum())
    swb_rch_annual_m_d = np.sum(swb_rch_m_d * DAYS_IN_MONTH[:, None, None], axis=0) / total_days
    pet0_annual_mm_d = np.sum(pet0_mm_d * DAYS_IN_MONTH[:, None, None], axis=0) / total_days
    swb_surplus_annual_mm = np.sum(surplus_mm, axis=0)

    # Quarterly climatology (Q1=Jan-Mar, Q2=Apr-Jun, Q3=Jul-Sep, Q4=Oct-Dec)
    q_slices = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
    swb_rch_q_m_d = np.zeros((4, nrow, ncol), dtype=np.float64)
    pet0_q_m_d = np.zeros((4, nrow, ncol), dtype=np.float64)
    for qi, ms in enumerate(q_slices):
        w_d = DAYS_IN_MONTH[list(ms)]
        w_sum = float(w_d.sum())
        swb_rch_q_m_d[qi] = np.sum(swb_rch_m_d[list(ms)] * w_d[:, None, None], axis=0) / w_sum
        pet0_q_m_d[qi] = np.sum(pet0_mm_d[list(ms)] * w_d[:, None, None], axis=0) / w_sum

    return {
        "ppt_mm_mo": ppt,
        "tmean_c": tmean,
        "pet0_mm_d": pet0_mm_d,
        "ppt_annual_mm": ppt_annual_mm,
        "swb_rch_m_d": swb_rch_m_d,
        "swb_rch_annual_m_d": swb_rch_annual_m_d,
        "swb_rch_q_m_d": swb_rch_q_m_d,
        "pet0_q_m_d": pet0_q_m_d,
        "pet0_annual_mm_d": pet0_annual_mm_d,
        "swb_surplus_annual_mm": swb_surplus_annual_mm,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch & cache PRISM 800 m climate normals and PET for Jackson Hole.")
    parser.add_argument("--out-dir", type=Path, default=PRISM_OUT_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download PRISM rasters even if cached.")
    args = parser.parse_args()

    fetch_and_cache_prism(out_dir=args.out_dir, force=args.force)
    meta = json.loads((args.out_dir / "prism_normals_meta.json").read_text(encoding="utf-8"))

    print("\n=== PRISM 800 m East-West Rain-Shadow Spot Checks (1991-2020 Normals) ===")
    print(f"{'Location':28s} | {'PPT (mm/yr)':>11s} | {'Tmean (C)':>9s} | {'PET0 (mm/yr)':>12s} | {'Jul PET0 (mm/d)':>15s}")
    print("-" * 86)
    for name, s in meta["spot_checks"].items():
        print(
            f"{name:28s} | {s['ppt_annual_mm']:11.1f} | {s['tmean_annual_c']:9.2f} | "
            f"{s['pet0_annual_mm']:12.1f} | {s['pet0_july_mm_d']:15.2f}"
        )
    pcal = meta.get("pet_calibration", {})
    print(f"\nPET0 Calibration @ JAC: c_et={pcal.get('c_et')}, modeled={pcal.get('jac_modeled_annual_mm')} mm/yr "
          f"vs Open-Meteo FAO target={pcal.get('jac_target_annual_mm')} mm/yr "
          f"(monthly r={pcal.get('jac_monthly_corr')}, RMSE={pcal.get('jac_monthly_rmse_mm_d')} mm/d)")

    # Quick validation warp onto existing 100 m M7 grid (read-only!) to verify SWB recharge & water budget
    m7_meta_path = Path("/hd2/cache/powjh-water-map/mf6/grid_3d_meta.json")
    m7_npz_path = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
    if m7_meta_path.is_file() and m7_npz_path.is_file():
        gmeta = json.loads(m7_meta_path.read_text(encoding="utf-8"))
        gz = np.load(m7_npz_path)
        act2d = gz["idomain"][0] == 1
        arrs = build_prism_grid_arrays(
            gmeta, top_m=gz["top_m"], zone_l0=gz["zone_id"][0], act2d=act2d,
            prism_npz_path=args.out_dir / "prism_normals_cropped.npz",
            prism_meta_path=args.out_dir / "prism_normals_meta.json",
        )
        m3d_to_cfs = 35.3146667 / 86400.0
        rch_ann = arrs["swb_rch_annual_m_d"]
        q_tot_cfs = float((rch_ann * 10000.0).sum() * m3d_to_cfs)
        q_by_q = [float((arrs["swb_rch_q_m_d"][qi] * 10000.0).sum() * m3d_to_cfs) for qi in range(4)]
        print(
            f"\n[SWB 100 m Check] Active cells={int(act2d.sum()):,} | "
            f"Mean annual SWB RCH={rch_ann[act2d].mean() * 365.25 * 1000:.1f} mm/yr "
            f"(median={np.median(rch_ann[act2d]) * 365.25 * 1000:.1f} mm/yr, "
            f"p90={np.percentile(rch_ann[act2d], 90) * 365.25 * 1000:.1f} mm/yr) | "
            f"Total diffuse RCH = {q_tot_cfs:.1f} cfs | Q1..Q4 = {[round(x, 1) for x in q_by_q]} cfs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
