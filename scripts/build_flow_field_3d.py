#!/usr/bin/env python3
"""Build 3-Level Depth-Selectable Groundwater Flow Field Binary (FF3D v1).

Extracts 2026 annual-mean (SPs 189..192) pore velocities from the 3D GPU
MODFLOW-parity groundwater flow archive at three canonical hydrogeologic
depths below ground surface:

  - Level 0:  25 ft (Shallow / Water Table, L1 dominant, strict vadose mask)
  - Level 1:  95 ft (Domestic Well Zone, L2 dominant, peak outwash & butte split)
  - Level 2: 320 ft (Deep Aquifer, L3/L5 basin fill & deep azimuth shear)

Resamples each depth slice via mask-normalized bilinear interpolation from
the 100 m UTM Zone 12N (EPSG:26912) grid onto a regular WGS84 cell-center
grid (174 x 240, bbox [-110.945, 43.244, -110.504, 43.686], north-to-south,
west-to-east) and writes the 4-byte-aligned little-endian binary:

  data/flow_field_3d.bin (exact size: 542,944 bytes)

Binary layout (FF3D v1, little-endian):
  - 0..64          Header (64 B, struct '<4sHHHHfffffHHH26x'):
                     magic='FF3D', version=1, n_levels=3, nx=174, ny=240,
                     west, south, east, north, scale_cm_day=1.0 (5 x f32),
                     depths_ft=(25, 95, 320) (3 x u16), 26 zero pad bytes
  - 64..41,824     sat_bits: uint8[ny * nx] (bit k = level k saturated)
  - 41,824..542,944  For each level k in (0, 1, 2):
                       vx_cm_day: int16[ny * nx] (+East, cm/day)
                       vy_cm_day: int16[ny * nx] (+North, cm/day)

Usage:
  /srv/work/powjh-water-map/.venv-gpu/bin/python scripts/build_flow_field_3d.py
  ~/.venv/bin/python scripts/build_flow_field_3d.py --json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyproj

# ---------------------------------------------------------------------------
# Paths & FF3D v1 Contract Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
DEFAULT_FLOW_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz")
DEFAULT_OUTPUT_BIN = REPO_ROOT / "data" / "flow_field_3d.bin"

MAGIC = b"FF3D"
VERSION = 1
DEPTHS_FT: tuple[int, int, int] = (25, 95, 320)
N_LEVELS = len(DEPTHS_FT)

NX = 174
NY = 240
N_CELLS = NX * NY  # 41,760

WEST = -110.945
SOUTH = 43.244
EAST = -110.504
NORTH = 43.686
SCALE_CM_DAY = 1.0

HEADER_FMT = "<4sHHHHfffffHHH26x"
HEADER_BYTES = struct.calcsize(HEADER_FMT)
assert HEADER_BYTES == 64, f"Expected 64-byte header, got {HEADER_BYTES}"

SAT_BITS_OFFSET = HEADER_BYTES
VEL_OFFSET = SAT_BITS_OFFSET + N_CELLS
assert SAT_BITS_OFFSET % 4 == 0
assert VEL_OFFSET % 4 == 0, f"VEL_OFFSET {VEL_OFFSET} must be 4-byte aligned"

LEVEL_PLANE_BYTES = N_CELLS * 2  # int16
EXPECTED_TOTAL_BYTES = VEL_OFFSET + N_LEVELS * 2 * LEVEL_PLANE_BYTES
assert EXPECTED_TOTAL_BYTES == 542_944

# Physical constants & effective porosity by zone_id (0..9)
# Matches scripts/render_depth_flow_vectors.py
M_PER_FT = 0.3048
CM_PER_M = 100.0
CM_PER_FT = 30.48
ZONE_NE = np.array(
    [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05],
    dtype=np.float32,
)
SP_2026_ANNUAL: tuple[int, int, int, int] = (189, 190, 191, 192)
SAT_WEIGHT_THRESHOLD = 0.5
INT16_MAX_MAG = 32767


def resolve_annual_stress_periods(year: int) -> list[int]:
    """Return 0-based annual stress-period indices in gpu_flow_233sp.npz."""
    if not (1979 <= year <= 2036):
        raise ValueError(f"Year {year} outside gpu_flow_233sp.npz range (1979..2036).")
    base = 1 + (year - 1979) * 4
    return [base, base + 1, base + 2, base + 3]


def build_target_utm_mapping(
    xc: np.ndarray,
    yc: np.ndarray,
    nx: int = NX,
    ny: int = NY,
    west: float = WEST,
    south: float = SOUTH,
    east: float = EAST,
    north: float = NORTH,
) -> dict[str, np.ndarray]:
    """Compute target WGS84 cell-center coordinates and bilinear weights on MF6 UTM grid."""
    nrow = int(yc.shape[0])
    ncol = int(xc.shape[0])
    dx_mf = float(xc[1] - xc[0])
    dy_mf = float(yc[0] - yc[1])
    if dx_mf <= 0.0 or dy_mf <= 0.0:
        raise ValueError(f"Unexpected MF6 grid spacing: dx={dx_mf}, dy={dy_mf}")

    dx_deg = (east - west) / nx
    dy_deg = (north - south) / ny
    lon_centers = west + (np.arange(nx, dtype=np.float64) + 0.5) * dx_deg
    lat_centers = north - (np.arange(ny, dtype=np.float64) + 0.5) * dy_deg
    lon_2d, lat_2d = np.meshgrid(lon_centers, lat_centers)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    ux, uy = transformer.transform(lon_2d, lat_2d)

    fc = (ux - float(xc[0])) / dx_mf
    fr = (float(yc[0]) - uy) / dy_mf

    # Cell-center footprint spans [-0.5, n - 0.5]; clamp edge half-cells to [0, n - 1]
    in_domain = (
        (fc >= -0.5)
        & (fc <= ncol - 0.5)
        & (fr >= -0.5)
        & (fr <= nrow - 0.5)
    )
    fc_clamped = np.clip(fc, 0.0, float(ncol - 1))
    fr_clamped = np.clip(fr, 0.0, float(nrow - 1))

    c0 = np.floor(fc_clamped).astype(np.int32)
    r0 = np.floor(fr_clamped).astype(np.int32)
    c1 = np.minimum(c0 + 1, ncol - 1)
    r1 = np.minimum(r0 + 1, nrow - 1)
    dc = fc_clamped - c0
    dr = fr_clamped - r0

    w00 = np.where(in_domain, (1.0 - dr) * (1.0 - dc), 0.0)
    w01 = np.where(in_domain, (1.0 - dr) * dc, 0.0)
    w10 = np.where(in_domain, dr * (1.0 - dc), 0.0)
    w11 = np.where(in_domain, dr * dc, 0.0)

    return {
        "lon_centers": lon_centers,
        "lat_centers": lat_centers,
        "in_domain": in_domain,
        "r0": r0,
        "r1": r1,
        "c0": c0,
        "c1": c1,
        "w00": w00,
        "w01": w01,
        "w10": w10,
        "w11": w11,
    }


def extract_depth_velocity_cm_day(
    *,
    depth_ft: float,
    top_m: np.ndarray,
    botm_m: np.ndarray,
    idomain: np.ndarray,
    zone_id: np.ndarray,
    qx: np.ndarray,
    qy: np.ndarray,
    h_l1: np.ndarray,
    sat_l1_3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact depth-below-surface pore velocity (cm/day) with strict vadose mask.

    Returns (sat_mask, vx_cm_day, vy_cm_day, layer_idx) on the MF6 (nrow, ncol) grid.
    """
    nrow, ncol = top_m.shape
    z_m = top_m - np.float32(depth_ft * M_PER_FT)

    layer_idx = np.full((nrow, ncol), -1, dtype=np.int32)
    for l in range(6):
        upper = top_m if l == 0 else botm_m[l - 1]
        lower = botm_m[l]
        if l == 0:
            in_lay = (z_m <= upper + np.float32(1e-5)) & (z_m > lower)
        else:
            in_lay = (z_m <= upper) & (z_m > lower)
        layer_idx[in_lay] = l

    valid_layer = layer_idx >= 0
    safe_lay = np.clip(layer_idx, 0, 5)
    rr, cc = np.indices((nrow, ncol))

    id_l = idomain[safe_lay, rr, cc]
    zone_l = zone_id[safe_lay, rr, cc]
    n_sat_layers = sat_l1_3.shape[0]
    sat_l = np.where(
        safe_lay < n_sat_layers,
        sat_l1_3[np.minimum(safe_lay, n_sat_layers - 1), rr, cc],
        np.float32(1.0),
    )

    sat_mask = (
        valid_layer
        & (id_l > 0)
        & np.isfinite(h_l1)
        & (z_m <= h_l1)
        & (sat_l > np.float32(1e-3))
    )

    ne = ZONE_NE[np.clip(zone_l, 0, len(ZONE_NE) - 1)]
    vx_raw = (qx[safe_lay, rr, cc] / ne) * np.float32(CM_PER_M)
    vy_raw = (qy[safe_lay, rr, cc] / ne) * np.float32(CM_PER_M)

    vx_cm_day = np.where(sat_mask, vx_raw, np.float32(0.0)).astype(np.float64)
    vy_cm_day = np.where(sat_mask, vy_raw, np.float32(0.0)).astype(np.float64)
    return sat_mask, vx_cm_day, vy_cm_day, layer_idx


def resample_level_mask_normalized(
    sat_mask: np.ndarray,
    vx_cm_day: np.ndarray,
    vy_cm_day: np.ndarray,
    mapping: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mask-normalized bilinear resampling onto the target regular WGS84 grid.

    Returns (sat_target_bool, vx_i16, vy_i16, max_abs_component_cm_day).
    """
    r0, r1 = mapping["r0"], mapping["r1"]
    c0, c1 = mapping["c0"], mapping["c1"]
    w00, w01, w10, w11 = mapping["w00"], mapping["w01"], mapping["w10"], mapping["w11"]

    m_f = sat_mask.astype(np.float64)
    # vx_cm_day and vy_cm_day are already strictly 0.0 wherever sat_mask is False
    sat_weight = (
        w00 * m_f[r0, c0]
        + w01 * m_f[r0, c1]
        + w10 * m_f[r1, c0]
        + w11 * m_f[r1, c1]
    )
    vx_num = (
        w00 * vx_cm_day[r0, c0]
        + w01 * vx_cm_day[r0, c1]
        + w10 * vx_cm_day[r1, c0]
        + w11 * vx_cm_day[r1, c1]
    )
    vy_num = (
        w00 * vy_cm_day[r0, c0]
        + w01 * vy_cm_day[r0, c1]
        + w10 * vy_cm_day[r1, c0]
        + w11 * vy_cm_day[r1, c1]
    )

    sat_target = sat_weight >= SAT_WEIGHT_THRESHOLD
    denom = np.where(sat_target, sat_weight, 1.0)
    vx_f = np.where(sat_target, vx_num / denom, 0.0)
    vy_f = np.where(sat_target, vy_num / denom, 0.0)

    max_abs = float(max(np.max(np.abs(vx_f)), np.max(np.abs(vy_f))))
    vx_i16 = np.clip(np.rint(vx_f / SCALE_CM_DAY), -INT16_MAX_MAG, INT16_MAX_MAG).astype("<i2")
    vy_i16 = np.clip(np.rint(vy_f / SCALE_CM_DAY), -INT16_MAX_MAG, INT16_MAX_MAG).astype("<i2")
    vx_i16[~sat_target] = 0
    vy_i16[~sat_target] = 0
    return sat_target, vx_i16, vy_i16, max_abs


def pack_ff3d(
    sat_bits: np.ndarray,
    vx_levels: list[np.ndarray],
    vy_levels: list[np.ndarray],
    depths_ft: tuple[int, int, int] = DEPTHS_FT,
) -> bytes:
    """Serialize header, sat_bits, and per-level int16 (vx, vy) into FF3D v1 bytes."""
    if sat_bits.shape != (NY, NX) or sat_bits.dtype != np.uint8:
        raise ValueError(f"Expected sat_bits uint8[({NY}, {NX})], got {sat_bits.dtype}{sat_bits.shape}")
    if len(vx_levels) != N_LEVELS or len(vy_levels) != N_LEVELS:
        raise ValueError(f"Expected {N_LEVELS} velocity levels")

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        N_LEVELS,
        NX,
        NY,
        float(WEST),
        float(SOUTH),
        float(EAST),
        float(NORTH),
        float(SCALE_CM_DAY),
        int(depths_ft[0]),
        int(depths_ft[1]),
        int(depths_ft[2]),
    )
    parts: list[bytes] = [header, np.ascontiguousarray(sat_bits, dtype=np.uint8).tobytes()]
    for k in range(N_LEVELS):
        vx = np.ascontiguousarray(vx_levels[k], dtype="<i2")
        vy = np.ascontiguousarray(vy_levels[k], dtype="<i2")
        if vx.shape != (NY, NX) or vy.shape != (NY, NX):
            raise ValueError(f"Level {k} shape mismatch: vx={vx.shape}, vy={vy.shape}")
        parts.append(vx.tobytes())
        parts.append(vy.tobytes())

    blob = b"".join(parts)
    if len(blob) != EXPECTED_TOTAL_BYTES:
        raise AssertionError(f"FF3D payload length {len(blob)} != expected {EXPECTED_TOTAL_BYTES}")
    return blob


def _sample_point_diag(
    lat: float,
    lon: float,
    lon_centers: np.ndarray,
    lat_centers: np.ndarray,
    sat_mask: np.ndarray,
    vx_i16: np.ndarray,
    vy_i16: np.ndarray,
) -> dict[str, Any]:
    col = int(np.argmin(np.abs(lon_centers - lon)))
    row = int(np.argmin(np.abs(lat_centers - lat)))
    sat = bool(sat_mask[row, col])
    vx = int(vx_i16[row, col])
    vy = int(vy_i16[row, col])
    spd_cm = math.hypot(vx, vy)
    az_deg = (math.degrees(math.atan2(vx, vy)) + 360.0) % 360.0 if spd_cm > 0.0 else None
    return {
        "row": row,
        "col": col,
        "cell_lat": round(float(lat_centers[row]), 6),
        "cell_lon": round(float(lon_centers[col]), 6),
        "saturated": sat,
        "vx_cm_day": vx,
        "vy_cm_day": vy,
        "speed_cm_day": round(spd_cm, 2),
        "speed_ft_day": round(spd_cm / CM_PER_FT, 2),
        "azimuth_deg": round(az_deg, 1) if az_deg is not None else None,
    }


def build_flow_field_3d(
    grid_npz: Path = DEFAULT_GRID_NPZ,
    flow_npz: Path = DEFAULT_FLOW_NPZ,
    output_bin: Path = DEFAULT_OUTPUT_BIN,
    year: int = 2026,
) -> dict[str, Any]:
    """Build FF3D v1 binary from MF6 grid & 3D GPU flow archive and return metrics."""
    t0 = time.perf_counter()
    if not grid_npz.is_file():
        raise FileNotFoundError(f"Grid archive not found: {grid_npz}")
    if not flow_npz.is_file():
        raise FileNotFoundError(f"Flow archive not found: {flow_npz}")

    sp_indices = resolve_annual_stress_periods(year)

    with np.load(grid_npz) as g:
        xc = np.array(g["xc"], dtype=np.float64)
        yc = np.array(g["yc"], dtype=np.float64)
        top_m = np.array(g["top_m"], dtype=np.float32)
        botm_m = np.array(g["botm_m"], dtype=np.float32)
        idomain = np.array(g["idomain"], dtype=np.int32)
        zone_id = np.array(g["zone_id"], dtype=np.int16)

    with np.load(flow_npz, mmap_mode="r") as f:
        qx = np.mean(f["qx"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        qy = np.mean(f["qy"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        h_l1 = np.mean(f["h_l1"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        sat_l1_3 = np.mean(f["sat_l1_3"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        if "sat_l4_5" in f.files:
            sat_l4_5 = np.mean(f["sat_l4_5"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
            sat_l1_3 = np.concatenate([sat_l1_3, sat_l4_5], axis=0)

    mapping = build_target_utm_mapping(xc, yc)
    lon_centers = mapping["lon_centers"]
    lat_centers = mapping["lat_centers"]

    sat_bits = np.zeros((NY, NX), dtype=np.uint8)
    sat_levels: list[np.ndarray] = []
    vx_levels: list[np.ndarray] = []
    vy_levels: list[np.ndarray] = []
    level_metrics: list[dict[str, Any]] = []

    for k, depth_ft in enumerate(DEPTHS_FT):
        mf_sat, mf_vx, mf_vy, mf_lay = extract_depth_velocity_cm_day(
            depth_ft=float(depth_ft),
            top_m=top_m,
            botm_m=botm_m,
            idomain=idomain,
            zone_id=zone_id,
            qx=qx,
            qy=qy,
            h_l1=h_l1,
            sat_l1_3=sat_l1_3,
        )
        sat_t, vx_i16, vy_i16, max_abs = resample_level_mask_normalized(
            mf_sat, mf_vx, mf_vy, mapping
        )
        sat_bits |= (sat_t.astype(np.uint8) << k)
        sat_levels.append(sat_t)
        vx_levels.append(vx_i16)
        vy_levels.append(vy_i16)

        lays, cnts = np.unique(mf_lay[mf_sat], return_counts=True)
        dom_layer = f"L{int(lays[int(np.argmax(cnts))]) + 1}" if lays.size > 0 else "None"

        spd = np.hypot(vx_i16.astype(np.float64), vy_i16.astype(np.float64))
        sp_sat = spd[sat_t]
        p50_cm = float(np.median(sp_sat)) if sp_sat.size else 0.0
        p90_cm = float(np.percentile(sp_sat, 90)) if sp_sat.size else 0.0
        max_spd_cm = float(sp_sat.max()) if sp_sat.size else 0.0
        mean_vy_cm = float(vy_i16[sat_t].mean()) if sp_sat.size else 0.0

        level_metrics.append(
            {
                "level": k,
                "depth_ft": depth_ft,
                "dominant_mf6_layer": dom_layer,
                "sat_cells": int(sat_t.sum()),
                "sat_pct_grid": round(100.0 * float(sat_t.mean()), 2),
                "max_abs_comp_cm_day": round(max_abs, 2),
                "p50_cm_day": round(p50_cm, 2),
                "p90_cm_day": round(p90_cm, 2),
                "max_speed_cm_day": round(max_spd_cm, 2),
                "p50_ft_day": round(p50_cm / CM_PER_FT, 2),
                "p90_ft_day": round(p90_cm / CM_PER_FT, 2),
                "max_speed_ft_day": round(max_spd_cm / CM_PER_FT, 2),
                "mean_vy_cm_day": round(mean_vy_cm, 2),
                "jac_airport": _sample_point_diag(
                    43.603, -110.737, lon_centers, lat_centers, sat_t, vx_i16, vy_i16
                ),
                "wilson": _sample_point_diag(
                    43.5005, -110.8755, lon_centers, lat_centers, sat_t, vx_i16, vy_i16
                ),
            }
        )

    # Directional shear: 320 ft (level 2) vs 95 ft (level 1)
    v1x, v1y = vx_levels[1].astype(np.float64), vy_levels[1].astype(np.float64)
    v2x, v2y = vx_levels[2].astype(np.float64), vy_levels[2].astype(np.float64)
    sp1 = np.hypot(v1x, v1y)
    sp2 = np.hypot(v2x, v2y)
    both = sat_levels[1] & sat_levels[2] & (sp1 > 6.1) & (sp2 > 6.1)
    if int(both.sum()) > 0:
        dot = v1x[both] * v2x[both] + v1y[both] * v2y[both]
        ang = np.degrees(np.arccos(np.clip(dot / (sp1[both] * sp2[both]), -1.0, 1.0)))
        shear_gt15 = round(float(100.0 * np.mean(ang > 15.0)), 2)
        shear_gt30 = round(float(100.0 * np.mean(ang > 30.0)), 2)
        shear_median = round(float(np.median(ang)), 2)
    else:
        shear_gt15 = shear_gt30 = shear_median = 0.0

    blob = pack_ff3d(sat_bits, vx_levels, vy_levels, DEPTHS_FT)
    gz_blob = gzip.compress(blob, compresslevel=6)

    output_bin.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flow_field_3d_", suffix=".tmp", dir=str(output_bin.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, output_bin)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    elapsed = time.perf_counter() - t0
    return {
        "output_path": str(output_bin),
        "format": "FF3D",
        "version": VERSION,
        "year": year,
        "sp_indices": sp_indices,
        "nx": NX,
        "ny": NY,
        "n_cells": N_CELLS,
        "bbox": [WEST, SOUTH, EAST, NORTH],
        "scale_cm_day": SCALE_CM_DAY,
        "depths_ft": list(DEPTHS_FT),
        "raw_bytes": len(blob),
        "gzip6_bytes": len(gz_blob),
        "sat_bits_offset": SAT_BITS_OFFSET,
        "vel_offset": VEL_OFFSET,
        "shear_320_vs_95": {
            "n_cells": int(both.sum()),
            "gt15_pct": shear_gt15,
            "gt30_pct": shear_gt30,
            "median_deg": shear_median,
        },
        "levels": level_metrics,
        "elapsed_sec": round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build 3-level depth-selectable FF3D v1 groundwater flow binary."
    )
    parser.add_argument("--grid-npz", type=Path, default=DEFAULT_GRID_NPZ)
    parser.add_argument("--flow-npz", type=Path, default=DEFAULT_FLOW_NPZ)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_BIN)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    args = parser.parse_args(argv)

    summary = build_flow_field_3d(
        grid_npz=args.grid_npz,
        flow_npz=args.flow_npz,
        output_bin=args.output,
        year=args.year,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[FF3D v{summary['version']}] Built {summary['output_path']} "
            f"({summary['raw_bytes']:,} B raw, {summary['gzip6_bytes']:,} B gzip6) "
            f"in {summary['elapsed_sec']:.2f}s"
        )
        print(
            f"  Grid: {summary['nx']}x{summary['ny']} ({summary['n_cells']:,} cells), "
            f"bbox={summary['bbox']}, SPs={summary['sp_indices']}"
        )
        for lv in summary["levels"]:
            jac = lv["jac_airport"]
            jac_str = (
                f"sat={jac['saturated']} {jac['speed_ft_day']:.1f} ft/d "
                f"({jac['speed_cm_day']:.0f} cm/d) az={jac['azimuth_deg']}°"
                if jac["saturated"]
                else "DRY (vadose)"
            )
            print(
                f"  L{lv['level']} ({lv['depth_ft']:3d} ft, {lv['dominant_mf6_layer']}): "
                f"sat={lv['sat_cells']:,} ({lv['sat_pct_grid']:.2f}%), "
                f"p50={lv['p50_ft_day']:.2f} ft/d, p90={lv['p90_ft_day']:.2f} ft/d, "
                f"max|v|={lv['max_abs_comp_cm_day']:.0f} cm/d | JAC: {jac_str}"
            )
        sh = summary["shear_320_vs_95"]
        print(
            f"  Shear (320 vs 95 ft, n={sh['n_cells']:,}): "
            f">15°={sh['gt15_pct']:.2f}%, >30°={sh['gt30_pct']:.2f}%, "
            f"median={sh['median_deg']:.2f}°"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
