#!/usr/bin/env python3
"""
112-Year Holistic Jackson Hole Valley 3D GPU Contaminant Transport Model
(1915-2026 Historical + 2027-2036 Scenario A/B + Downtown Dewatering 150/400 GPM)

Runs on NVIDIA RTX PRO 5000 Blackwell (CUDA PyTorch) using 2-Half VRAM streaming
(< 4.1 GiB peak VRAM):
  - Half 1 (1915 Q1 .. 1978 Q4, 256 SPs): gpu_flow_1915_1978_256sp.npz
  - Half 2 (1979 Q1 .. 2036 Q4, 232 SPs): gpu_flow_233sp.npz[1:233]

Architecture (Carbon Approved 112-Year Contract):
  1. Zero-Dilution Peak-Preserving Sub-Model Fusion (np.maximum.at) onto
     360x480 EPSG:3857 grid (dx=dy=142.0 m):
       - gpu_pfas_3d.npz         (1979-2036; strictly 0.0 for 1915-1978; -30% Scen B)
       - gpu_south_park_n.npz    (1990-2036 NO3 & NH3 explicit L1/L2/L3/WS, ver+est)
       - gpu_fish_creek_n.npz    (1995-2036 strip 0.14 mg/L bg; L1=max(l1a,l1b), L2, L3, WS)
       - gpu_jackson_benzene.npz (collinear ramp 1986..2000: clamp(0.02+0.07*(yr-1986),0,1),
                                  S0 1,040 ppb + S1 150 GPM + S2 400 GPM + Scen B -90%)
  2. Single-Pass Multi-Species 2-Half 3D GPU RWPT (1915-2036 A/B) with per-particle
     mass weights (pw), fixed-lifetime FIFO ring-pools for decaying species, mass-weighted
     multi-era stratification for conservative species, k_wet dry-L1 terrace fix
     (asserting dry_stalled_max == 0), and pre-submodel bridge fade-out to 0.0 by 1996
     for 100.0% calibrated 1996-2036 zero-dilution parity.
  3. Exact Raw Uncompressed Binary Export:
       - Tier 1: data/valley_plumes_2026_init.bin (VPL1, snapshot step 111 = 2026)
       - Tier 2: data/plumes/hist_<name>.bin (VPH1, 132 steps std / 134 benzene, t_fork=112)
       - Summary: data/valley_30yr_summary.json (backward-compatible + 112-yr fields)
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import build_benzene_site_plumes as _bz_mod  # noqa: E402
from build_benzene_site_plumes import (  # noqa: E402
    OUT_SITE_JSON,
    build_benzene_site_plumes,
)
from build_compact_valley_plumes import (  # noqa: E402
    VPH2_N_STEPS_BZ,
    VPH2_N_STEPS_STD,
    VPH2_T_2026_IDX,
    VPH2_T_FORK_IDX,
    write_empty_vph2_stub,
    write_tier2_vph2,
)

import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely.geometry import Point, Polygon

try:
    import torch
except ImportError:  # Allow --reconcile-benzene-only without CUDA/PyTorch
    torch = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
VALLEY1915_DIR = Path("/hd2/cache/powjh-water-map/valley1915")
MF6_DIR = Path("/hd2/cache/powjh-water-map/mf6")
GPU_DIR = MF6_DIR / "gpu"
DATA_DIR = Path("/srv/work/powjh-water-map/data")
PLUMES_DIR = DATA_DIR / "plumes"

CATALOG_1915_JSON = VALLEY1915_DIR / "sources_catalog_1915.json"
RESEARCH_1915_JSON = VALLEY1915_DIR / "historical_research_1915_2026.json"
GRID_NPZ = MF6_DIR / "grid_3d.npz"
FLOW_HALF1_NPZ = GPU_DIR / "gpu_flow_1915_1978_256sp.npz"
FLOW_HALF1_QA_JSON = GPU_DIR / "gpu_flow_1915_1978_qa.json"
FLOW_HALF2_NPZ = GPU_DIR / "gpu_flow_233sp.npz"

FC_NPZ = GPU_DIR / "gpu_fish_creek_n.npz"
SP_NPZ = GPU_DIR / "gpu_south_park_n.npz"
HB_NPZ = GPU_DIR / "gpu_hoback_nitrate.npz"
PF_NPZ = GPU_DIR / "gpu_pfas_3d.npz"
BZ_NPZ = GPU_DIR / "gpu_jackson_benzene.npz"

FC_JSON = DATA_DIR / "gpu_fish_creek_n.json"
SP_JSON = DATA_DIR / "gpu_south_park_n.json"
HB_JSON = DATA_DIR / "gpu_hoback_nitrate.json"
PF_JSON = DATA_DIR / "gpu_pfas_3d.json"
BZ_JSON = DATA_DIR / "gpu_jackson_benzene.json"

WELLS_GEOJSON = DATA_DIR / "wells.geojson"
WQ_GEOJSON = DATA_DIR / "wq_stations.geojson"
IMPAIRED_GEOJSON = DATA_DIR / "impaired_streams.geojson"
SEPTIC_GEOJSON = DATA_DIR / "septic_systems.geojson"
VERIFIED_SOURCES_GEOJSON = DATA_DIR / "verified_sources.geojson"
WASTEWATER_GAP_JSON = DATA_DIR / "wastewater_gap_summary.json"

OUT_INIT_BIN = DATA_DIR / "valley_plumes_2026_init.bin"
OUT_SUMMARY_JSON = DATA_DIR / "valley_30yr_summary.json"
OUT_WWF_BIN = DATA_DIR / "wastewater_fraction_2026.bin"
OUT_WWF_NPZ = GPU_DIR / "gpu_wastewater_3d.npz"
OUT_WWF_JSON = DATA_DIR / "wastewater_tracer_summary.json"

# ---------------------------------------------------------------------------
# Shared Contract Constants (MUST MATCH TO THE BYTE)
# ---------------------------------------------------------------------------
NX = 360
NY = 480
N_PIX = NX * NY  # 172,800
DX = 142.0
DY = 142.0
X_MIN_3857 = -12351360.0
X_MAX_3857 = -12300240.0
Y_MIN_3857 = 5349000.0
Y_MAX_3857 = 5417160.0
WGS84_BOUNDS = [[43.2427882, -110.9541547], [43.6871832, -110.4949359]]

MEAN_LAT_RAD = math.radians(43.465)
PIXEL_GROUND_M = DX * math.cos(MEAN_LAT_RAD)  # ~103.05 m
PIXEL_AREA_KM2 = (PIXEL_GROUND_M ** 2) / 1e6  # ~0.010620 km^2
M_TO_FT = 3.280839895

# Exact cid order (0..5)
CONTAMINANTS: list[dict[str, Any]] = [
    {"cid": 0, "id": "nitrate",    "label": "Nitrate (NO3-N excess)", "unit": "mg/L NO3-N", "c_min": 0.05, "c_max": 100.0,  "c_adv": 2.0,  "c_mcl": 10.0},
    {"cid": 1, "id": "pfas",       "label": "PFAS (PFOS+PFOA)",       "unit": "ppt",        "c_min": 0.10, "c_max": 1000.0, "c_adv": 0.5,  "c_mcl": 4.0},
    {"cid": 2, "id": "ammonia",    "label": "Ammonia (NH3-N)",        "unit": "mg/L NH3-N", "c_min": 0.02, "c_max": 50.0,   "c_adv": 0.10, "c_mcl": 0.50},
    {"cid": 3, "id": "benzene",    "label": "Benzene (BTEX)",         "unit": "ppb",        "c_min": 0.50, "c_max": 2500.0, "c_adv": 1.0,  "c_mcl": 5.0},
    {"cid": 4, "id": "pesticides", "label": "Pesticides / Turf",      "unit": "ppb",        "c_min": 0.01, "c_max": 200.0,  "c_adv": 0.20, "c_mcl": 1.0},
    {"cid": 5, "id": "ecoli",      "label": "E. coli / Pathogens",    "unit": "CFU/100mL",  "c_min": 0.10, "c_max": 1000.0, "c_adv": 1.0,  "c_mcl": 126.0},
]

# 112-Year Timeline Contract:
#   0..111 = 1915..2026 (tag=0)
# 112..121 = 2027..2036 Baseline A (tag=1)
# 122..131 = 2027..2036 Mitigated B (tag=2)
# Benzene only: 132 = 2026 Dewatering 150 GPM (tag=3), 133 = 2026 Dewatering 400 GPM (tag=4)
START_YEAR = 1915
END_YEAR = 2026
PROJ_END_YEAR = 2036
N_STEPS_STD = 132
N_STEPS_BZ = 134
T_FORK_IDX = 112
T_2026_IDX = 111
HIST_YEARS = list(range(START_YEAR, END_YEAR + 1))    # 112 years (slots 0..111)
PROJ_YEARS = list(range(END_YEAR + 1, PROJ_END_YEAR + 1))  # 10 years (112..121 A, 122..131 B)

# Global RWPT step grid (dt = 10.0 d, 9 steps/quarter)
DT_STD = 10.0
STEPS_PER_Q = 9
N_Q_HALF1 = 256  # 1915 Q1 .. 1978 Q4
N_Q_HALF2 = 232  # 1979 Q1 .. 2036 Q4
N_Q_TOTAL = N_Q_HALF1 + N_Q_HALF2  # 488
N_STEPS_HALF1 = N_Q_HALF1 * STEPS_PER_Q  # 2,304
N_STEPS_HALF2 = N_Q_HALF2 * STEPS_PER_Q  # 2,088
N_STEPS_TOTAL = N_Q_TOTAL * STEPS_PER_Q  # 4,392
FORK_QI_GLOBAL = (2027 - START_YEAR) * 4  # 448 (Half 2 local qi = 192)
FORK_STEP_GLOBAL = FORK_QI_GLOBAL * STEPS_PER_Q  # 4,032

# Hydrogeologic lookup tables by MF6 zone (0..9) aligned with build_mf6_gwf.py & gpu_south_park_n.py
ZONE_NE = np.array([0.24, 0.28, 0.26, 0.24, 0.18, 0.12, 0.06, 0.30, 0.28, 0.03], dtype=np.float32)
ZONE_VVAD = np.array([0.80, 0.80, 0.80, 0.80, 0.30, 0.15, 0.15, 1.00, 0.80, 0.15], dtype=np.float32)
D_MOL_M2D = 5.0e-5
SEED = 20261209


def align4(n: int) -> int:
    return (n + 3) & ~3


def quantize_log10(c: np.ndarray, c_min: float, c_max: float, active_mask: np.ndarray) -> np.ndarray:
    """Exact contract log10 uint8 quantization: 0 = < c_min or inactive, 1..255 log10."""
    lmin = math.log10(c_min)
    lspan = math.log10(c_max) - lmin
    out = np.zeros(c.shape, dtype=np.uint8)
    valid = active_mask & np.isfinite(c) & (c >= c_min)
    if np.any(valid):
        lv = np.log10(np.clip(c[valid], c_min, c_max))
        q = np.rint(1.0 + 254.0 * (lv - lmin) / lspan)
        out[valid] = np.clip(q, 1, 255).astype(np.uint8)
    return out


def encode_sparse_rle(q_2d: np.ndarray) -> tuple[bytes, int]:
    """Pack contiguous nonzero runs as uint24_le start_pix + uint8 run_len (<=255) + uint8[run_len]."""
    flat = q_2d.reshape(-1)
    nz = flat > 0
    if not np.any(nz):
        return b"", 0
    padded = np.empty(flat.size + 2, dtype=np.uint8)
    padded[0] = 0
    padded[1:-1] = nz
    padded[-1] = 0
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]

    parts: list[bytes] = []
    n_runs = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        cur = s
        while cur < e:
            rlen = min(255, e - cur)
            parts.append(bytes((cur & 0xFF, (cur >> 8) & 0xFF, (cur >> 16) & 0xFF, rlen)))
            parts.append(flat[cur:cur + rlen].tobytes())
            cur += rlen
            n_runs += 1
    return b"".join(parts), n_runs


# ---------------------------------------------------------------------------
# Grid Mapping & Sub-Model Zero-Dilution Helpers
# ---------------------------------------------------------------------------
def compute_valley_well_screen_weights(
    UX: np.ndarray,
    UY: np.ndarray,
    active: np.ndarray,
    tr_wgs_utm: Transformer,
) -> np.ndarray:
    """Compute local (w0, w1, w2) well-screen depth weights across L1/L2/L3 from real WSEO wells."""
    with open(WELLS_GEOJSON) as f:
        wg = json.load(f)
    wx, wy, wlay = [], [], []
    for ft in wg["features"]:
        p = ft["properties"]
        d_ft = p.get("total_depth_ft")
        if d_ft is None or float(d_ft) <= 0:
            continue
        lon, lat = ft["geometry"]["coordinates"][:2]
        ux, uy = tr_wgs_utm.transform(lon, lat)
        wx.append(ux)
        wy.append(uy)
        d_m = float(d_ft) * 0.3048
        if d_m < 22.0:
            wlay.append(0)
        elif d_m < 45.0:
            wlay.append(1)
        else:
            wlay.append(2)
    pts = np.column_stack([wx, wy])
    wlay_arr = np.array(wlay, dtype=np.int32)
    tree = cKDTree(pts)

    w = np.zeros((3, NY, NX), dtype=np.float32)
    w[0] = 0.50
    w[1] = 0.35
    w[2] = 0.15

    act_idx = np.nonzero(active)
    q_pts = np.column_stack([UX[act_idx], UY[act_idx]])
    dists, idxs = tree.query(q_pts, k=16)
    inv_d = 1.0 / np.maximum(dists, 150.0)
    lay_k = wlay_arr[idxs]
    wsum = inv_d.sum(axis=1)
    for k in range(3):
        wk = (inv_d * (lay_k == k)).sum(axis=1) / np.maximum(wsum, 1e-6)
        prior = 0.50 if k == 0 else (0.35 if k == 1 else 0.15)
        w[k][act_idx] = (0.80 * wk + 0.20 * prior).astype(np.float32)
    w /= np.maximum(w.sum(axis=0, keepdims=True), 1e-6)
    return w


def build_grid_mapping(grid: Any) -> dict[str, Any]:
    """Map EPSG:3857 360x480 grid <-> EPSG:26912 MF6 grid & precompute bitset + l1_botm_ft_x2."""
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    dx_mf = float(xc[1] - xc[0])
    dy_mf = float(yc[0] - yc[1])
    idom0 = grid["idomain"][0]
    botm0 = grid["botm_m"][0].astype(np.float32)
    zone0 = grid["zone_id"][0]

    tr_3857_utm = Transformer.from_crs("EPSG:3857", "EPSG:26912", always_xy=True)
    tr_utm_3857 = Transformer.from_crs("EPSG:26912", "EPSG:3857", always_xy=True)
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    tr_wgs_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    tr_3857_wgs = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

    mx = X_MIN_3857 + (np.arange(NX, dtype=np.float64) + 0.5) * DX
    my = Y_MAX_3857 - (np.arange(NY, dtype=np.float64) + 0.5) * DY
    MX, MY = np.meshgrid(mx, my)
    UX, UY = tr_3857_utm.transform(MX, MY)
    LON, LAT = tr_3857_wgs.transform(MX, MY)

    c_mf = np.round((UX - xc[0]) / dx_mf).astype(np.int64)
    r_mf = np.round((yc[0] - UY) / dy_mf).astype(np.int64)
    in_mf = (r_mf >= 0) & (r_mf < len(yc)) & (c_mf >= 0) & (c_mf < len(xc))

    active = np.zeros((NY, NX), dtype=bool)
    active[in_mf] = idom0[r_mf[in_mf], c_mf[in_mf]] > 0

    active_flat = active.reshape(-1)
    bitset = np.packbits(active_flat.astype(np.uint8), bitorder="little").tobytes()
    assert len(bitset) == N_PIX // 8 == 21600

    n_active = int(active_flat.sum())
    act_r_mf = r_mf.reshape(-1)[active_flat]
    act_c_mf = c_mf.reshape(-1)[active_flat]
    botm_act_m = botm0[act_r_mf, act_c_mf]
    l1_botm_ft_x2 = np.clip(np.rint(botm_act_m * M_TO_FT * 2.0), 0, 65535).astype("<u2")

    UX_mf, UY_mf = np.meshgrid(xc, yc)
    MX_mf, MY_mf = tr_utm_3857.transform(UX_mf, UY_mf)
    c38 = np.floor((MX_mf - X_MIN_3857) / DX).astype(np.int64)
    r38 = np.floor((Y_MAX_3857 - MY_mf) / DY).astype(np.int64)
    ok_mf238 = (r38 >= 0) & (r38 < NY) & (c38 >= 0) & (c38 < NX)
    mf_to_p38 = np.full(UX_mf.shape, -1, dtype=np.int64)
    p_cand = r38[ok_mf238] * NX + c38[ok_mf238]
    mf_to_p38[ok_mf238] = np.where(active_flat[p_cand], p_cand, -1)

    zone_38 = np.zeros((NY, NX), dtype=np.int16)
    zone_38[in_mf] = zone0[r_mf[in_mf], c_mf[in_mf]]
    alluv_38 = active & np.isin(zone_38, [1, 2, 3, 7, 8])

    ws_weights = compute_valley_well_screen_weights(UX, UY, active, tr_wgs_utm)

    return {
        "active": active,
        "active_flat": active_flat,
        "n_active": n_active,
        "bitset": bitset,
        "l1_botm_ft_x2": l1_botm_ft_x2,
        "r_mf": r_mf,
        "c_mf": c_mf,
        "in_mf": in_mf,
        "UX": UX,
        "UY": UY,
        "LON": LON,
        "LAT": LAT,
        "mf_to_p38": mf_to_p38,
        "zone_38": zone_38,
        "alluv_38": alluv_38,
        "ws_weights": ws_weights,
        "tr_3857_utm": tr_3857_utm,
        "tr_utm_3857": tr_utm_3857,
        "tr_wgs_utm": tr_wgs_utm,
        "tr_wgs_3857": tr_wgs_3857,
    }


def compute_invariant_reference_wt(grid: Any, gmap: dict[str, Any]) -> dict[str, np.ndarray]:
    """
    Compute d_vad_ft_2d and v_pore_38 from gpu_flow_233sp.npz['h_l1'][168:192]
    strictly identically to the retired 30-year runner (run_gpu_valley_30yr.py, removed; see git history) so 1996-2036 concentration
    denominators and E. coli vadose attenuation are 100.0% invariant!
    """
    top_m = grid["top_m"].astype(np.float32)
    botm_m = grid["botm_m"].astype(np.float32)
    zone_id = grid["zone_id"].astype(np.int64)
    nrow, ncol = top_m.shape

    with np.load(FLOW_HALF2_NPZ) as f2:
        h_recent_raw = f2["h_l1"][168:192].astype(np.float32)
        q_3d_ss = np.hypot(f2["qx"][0].astype(np.float32), f2["qy"][0].astype(np.float32))
        q_ss_l1_2d = q_3d_ss[0]
        kh_3d = f2["kh"].astype(np.float32) if "kh" in f2 else np.full((6, nrow, ncol), 50.0, dtype=np.float32)

    fin_mask = np.isfinite(h_recent_raw)
    fin_cnt = fin_mask.sum(axis=0)
    h_sum = np.where(fin_mask, h_recent_raw, 0.0).sum(axis=0)
    h_recent = np.where(fin_cnt > 0, h_sum / np.maximum(fin_cnt, 1), botm_m[0] + 8.0).astype(np.float32)

    d_vad_m_2d = np.clip(top_m - h_recent, 0.0, 200.0)
    d_vad_ft_2d = (d_vad_m_2d * M_TO_FT).astype(np.float32)

    r_mf = np.clip(gmap["r_mf"], 0, nrow - 1)
    c_mf = np.clip(gmap["c_mf"], 0, ncol - 1)
    ne_rep = np.maximum(ZONE_NE[np.clip(zone_id[:3], 0, 9)], 0.15)
    dz1 = np.clip(np.minimum(top_m, h_recent) - botm_m[0], 6.0, 60.0)
    dz2 = np.clip(botm_m[0] - botm_m[1], 8.0, 60.0)
    dz3 = np.clip(botm_m[1] - botm_m[2], 10.0, 80.0)
    area_pix_m2 = PIXEL_GROUND_M ** 2
    v_pore_38 = np.zeros((3, NY, NX), dtype=np.float32)
    v_pore_38[0] = area_pix_m2 * dz1[r_mf, c_mf] * ne_rep[0, r_mf, c_mf]
    v_pore_38[1] = area_pix_m2 * dz2[r_mf, c_mf] * ne_rep[1, r_mf, c_mf]
    v_pore_38[2] = area_pix_m2 * dz3[r_mf, c_mf] * ne_rep[2, r_mf, c_mf]
    assert np.isfinite(v_pore_38).all() and (v_pore_38 > 0).all()

    riv_cells = grid["riv_cells"]
    riv_mask_2d = np.zeros((nrow, ncol), dtype=bool)
    riv_mask_2d[riv_cells[:, 0].astype(np.int64), riv_cells[:, 1].astype(np.int64)] = True

    return {
        "d_vad_ft_2d": d_vad_ft_2d,
        "v_pore_38": v_pore_38,
        "riv_mask_2d": riv_mask_2d,
        "q_ss_l1_2d": q_ss_l1_2d,
        "q_3d_ss": q_3d_ss,
        "kh_3d": kh_3d,
    }


def build_submodel_p38_map(
    xc_sub: np.ndarray,
    yc_sub: np.ndarray,
    tr_utm_3857: Transformer,
    active_flat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid_sub_flat_idx, target_p38_idx) for zero-dilution np.maximum.at fusion."""
    UX, UY = np.meshgrid(xc_sub, yc_sub)
    MX, MY = tr_utm_3857.transform(UX, UY)
    c38 = np.floor((MX - X_MIN_3857) / DX).astype(np.int64)
    r38 = np.floor((Y_MAX_3857 - MY) / DY).astype(np.int64)
    ok = (r38 >= 0) & (r38 < NY) & (c38 >= 0) & (c38 < NX)
    p38 = np.full(UX.shape, -1, dtype=np.int64)
    p_cand = r38[ok] * NX + c38[ok]
    p38[ok] = np.where(active_flat[p_cand], p_cand, -1)
    flat_p = p38.reshape(-1)
    valid = np.nonzero(flat_p >= 0)[0]
    return valid, flat_p[valid]


def max_pool_sub_to_3857(
    dst_2d: np.ndarray,
    src_2d: np.ndarray,
    valid_sub: np.ndarray,
    target_p38: np.ndarray,
) -> None:
    """In-place peak-preserving max-pool of a sub-model 2D grid onto 360x480 EPSG:3857."""
    dst_flat = dst_2d.reshape(-1)
    src_vals = src_2d.reshape(-1)[valid_sub].astype(np.float32)
    np.maximum.at(dst_flat, target_p38, src_vals)


def max_pool_ver_total_to_3857(
    dst_ver_2d: np.ndarray,
    dst_est_2d: np.ndarray,
    ver_2d: np.ndarray,
    est_2d: np.ndarray,
    valid_sub: np.ndarray,
    target_p38: np.ndarray,
) -> None:
    """Max-pool the documented field and the documented + inferred total, then store inferred = total - documented.

    Pooling the two tracks separately lets a documented peak and an inferred peak from different sub-model cells
    stack inside one display pixel, so the valley's all-source value overstated the sub-model's own peak (Hoback
    2026: 23.66 vs 19.62 mg/L). This keeps the documented track exact and the all-source track at the sub-model's
    own per-pixel maximum.
    """
    n = dst_ver_2d.size
    ver_pool = np.zeros(n, dtype=np.float32)
    tot_pool = np.zeros(n, dtype=np.float32)
    v_vals = ver_2d.reshape(-1)[valid_sub].astype(np.float32)
    e_vals = est_2d.reshape(-1)[valid_sub].astype(np.float32)
    np.maximum.at(ver_pool, target_p38, v_vals)
    np.maximum.at(tot_pool, target_p38, v_vals + e_vals)
    dst_ver = dst_ver_2d.reshape(-1)
    dst_est = dst_est_2d.reshape(-1)
    np.maximum(dst_ver, ver_pool, out=dst_ver)
    np.maximum(dst_est, np.maximum(tot_pool - ver_pool, 0.0), out=dst_est)


def sample_polygon_utm_cells(
    coords_lonlat: list[list[float]],
    tr_wgs_utm: Transformer,
    xc: np.ndarray,
    yc: np.ndarray,
    idom0: np.ndarray,
    extra_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return active MF6 UTM (x, y) coordinates inside a WGS84 polygon."""
    poly_utm = Polygon([tr_wgs_utm.transform(lon, lat) for lon, lat in coords_lonlat])
    minx, miny, maxx, maxy = poly_utm.bounds
    c0 = max(0, int(np.floor((minx - xc[0]) / 100.0)))
    c1 = min(len(xc) - 1, int(np.ceil((maxx - xc[0]) / 100.0)))
    r0 = max(0, int(np.floor((yc[0] - maxy) / 100.0)))
    r1 = min(len(yc) - 1, int(np.ceil((yc[0] - miny) / 100.0)))
    pts = []
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            if idom0[r, c] > 0 and (extra_mask is None or extra_mask[r, c]):
                if poly_utm.contains(Point(xc[c], yc[r])):
                    pts.append((xc[c], yc[r]))
    if not pts:
        # Fallback without extra_mask if restricted mask was empty
        if extra_mask is not None:
            return sample_polygon_utm_cells(coords_lonlat, tr_wgs_utm, xc, yc, idom0, None)
        cx, cy = poly_utm.centroid.x, poly_utm.centroid.y
        pts.append((cx, cy))
    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# GPU Trilinear Velocity & Wet-Layer Helpers
# ---------------------------------------------------------------------------
def trilinear_vel_4(
    vel_sp: torch.Tensor,
    cf: torch.Tensor,
    rf: torch.Tensor,
    kf: torch.Tensor,
    nrow: int,
    ncol: int,
    off4: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-corner trilinear velocity interpolation with dry/inactive corner masking (vectorized 4-corner gather)."""
    c0 = torch.floor(cf).clamp(0, ncol - 2).to(torch.int64)
    r0 = torch.floor(rf).clamp(0, nrow - 2).to(torch.int64)
    k0 = torch.floor(kf).clamp(0, 4).to(torch.int64)
    fc = (cf - c0.float()).clamp(0.0, 1.0)
    fr = (rf - r0.float()).clamp(0.0, 1.0)
    fk = (kf - k0.float()).clamp(0.0, 1.0)

    om_fc = 1.0 - fc
    om_fr = 1.0 - fr
    w_xy = torch.stack((om_fr * om_fc, om_fr * fc, fr * om_fc, fr * fc), dim=1)  # (N, 4)

    stride_k = nrow * ncol
    base = k0 * stride_k + r0 * ncol + c0
    if off4 is None:
        off4 = torch.tensor((0, 1, ncol, ncol + 1), dtype=torch.int64, device=cf.device)

    # Layer k0 (4 horizontal corners in one gather)
    v4_0 = vel_sp[base.unsqueeze(1) + off4]  # (N, 4, 4)
    w0 = (1.0 - fk).unsqueeze(1) * w_xy * v4_0[:, :, 3]  # (N, 4)
    v_sum = (v4_0[:, :, :3] * w0.unsqueeze(2)).sum(dim=1)
    w_sum = w0.sum(dim=1)

    # Layer k0 + 1 (4 horizontal corners in one gather)
    v4_1 = vel_sp[(base + stride_k).unsqueeze(1) + off4]  # (N, 4, 4)
    w1 = fk.unsqueeze(1) * w_xy * v4_1[:, :, 3]  # (N, 4)
    v_sum.add_((v4_1[:, :, :3] * w1.unsqueeze(2)).sum(dim=1))
    w_sum.add_(w1.sum(dim=1))

    inv_w = 1.0 / w_sum.clamp(min=1e-8)
    return v_sum[:, 0] * inv_w, v_sum[:, 1] * inv_w, v_sum[:, 2] * inv_w


def compute_kf(
    pz: torch.Tensor,
    rc_flat: torch.Tensor,
    z_mid_sp: torch.Tensor,
    botm_t: torch.Tensor,
    k_wet_sp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute continuous vertical index kf in [0, 5] and true physical wet layer k_idx."""
    zm = z_mid_sp[rc_flat]
    k_below = (pz.unsqueeze(1) < zm).sum(dim=1)
    k0 = (k_below - 1).clamp(0, 4)
    z_hi = zm.gather(1, k0.unsqueeze(1)).squeeze(1)
    z_lo = zm.gather(1, (k0 + 1).unsqueeze(1)).squeeze(1)
    fz = ((z_hi - pz) / (z_hi - z_lo).clamp(min=0.1)).clamp(0.0, 1.0)
    kf = k0.float() + fz
    k_idx = (pz.unsqueeze(0) < botm_t[:5, rc_flat]).sum(dim=0).to(torch.int64)
    kw = k_wet_sp[rc_flat]
    k_idx = torch.maximum(k_idx, kw).clamp(0, 5)
    kf = torch.maximum(kf, kw.float())
    return kf, k_idx


class ValleyHalfGPUFlowContext:
    """
    Holds ONE half of the 112+10 year 3D flow field in GPU VRAM (< 3.5 GiB base VRAM):
      - Half 1: gpu_flow_1915_1978_256sp.npz [0:256] (1915 Q1 .. 1978 Q4)
      - Half 2: gpu_flow_233sp.npz           [1:233] (1979 Q1 .. 2036 Q4)

    Memory-lean optimizations (bit-exact with the retired 30-year runner, removed; see git history):
      - Converts qx/qy/qz -> vx/vy/vz in-place one array at a time, del'ing numpy staging arrays
      - Stores sat_wet_l1_3_all as bool (sat > 1e-3) saving ~400 MB VRAM
      - Stores compact q_riv_raw (n_q, 2401) and scatters into reusable q_riv_sp buffer saving ~175 MB VRAM
    """

    def __init__(
        self,
        device: torch.device,
        grid: Any,
        gmap: dict[str, Any],
        ref_wt: dict[str, np.ndarray],
        flow_npz_path: Path,
        sp_slice: slice,
        label: str,
        m10b_transport: bool = False,
    ) -> None:
        t0 = time.perf_counter()
        self.device = device
        self.label = label
        self.m10b_transport = bool(m10b_transport)
        self.xc = grid["xc"].astype(np.float64)
        self.yc = grid["yc"].astype(np.float64)
        self.x0 = float(self.xc[0])
        self.y0 = float(self.yc[0])
        self.dx = float(self.xc[1] - self.xc[0])
        self.dy = float(self.yc[0] - self.yc[1])
        self.top_m = grid["top_m"].astype(np.float32)
        self.botm_m = grid["botm_m"].astype(np.float32)
        self.idomain = grid["idomain"].astype(np.int32)
        self.zone_id = grid["zone_id"].astype(np.int64)
        self.irrig_mask = grid["irrig_mask"].astype(bool)
        self.nlay, self.nrow, self.ncol = self.botm_m.shape
        self.stride_k = self.nrow * self.ncol

        self.d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
        self.v_pore_38 = ref_wt["v_pore_38"]
        self.riv_mask_2d = ref_wt["riv_mask_2d"]

        act_3d = (self.idomain > 0)
        ne_3d = np.where(act_3d, ZONE_NE[np.clip(self.zone_id, 0, 9)], 0.0).astype(np.float32)
        vvad_2d = ZONE_VVAD[np.clip(self.zone_id[0], 0, 9)].astype(np.float32)
        inv_ne = np.zeros_like(ne_3d)
        np.divide(1.0, ne_3d, out=inv_ne, where=ne_3d > 0.0)
        inv_ne_t = torch.from_numpy(inv_ne).to(device)

        with np.load(flow_npz_path) as flow:
            arr = flow["qx"][sp_slice].astype(np.float32, copy=False)
            self.n_quarters = int(arr.shape[0])
            self.vx_all = torch.from_numpy(arr).to(device)
            del arr
            self.vx_all.mul_(inv_ne_t.unsqueeze(0))

            arr = flow["qy"][sp_slice].astype(np.float32, copy=False)
            self.vy_all = torch.from_numpy(arr).to(device)
            del arr
            self.vy_all.mul_(inv_ne_t.unsqueeze(0))

            arr = flow["qz"][sp_slice].astype(np.float32, copy=False)
            self.vz_all = torch.from_numpy(arr).to(device)
            del arr
            self.vz_all.mul_(inv_ne_t.unsqueeze(0))

            h_l1_np = flow["h_l1"][sp_slice].astype(np.float32)
            h_fallback = (self.botm_m[5] + 1.0)[None, :, :]
            h_l1_np = np.where(np.isfinite(h_l1_np), h_l1_np, h_fallback).astype(np.float32)
            self.h_l1_all = torch.from_numpy(h_l1_np).to(device)
            del h_l1_np

            sat_raw = flow["sat_l1_3"][sp_slice]
            sat_wet_np = np.isfinite(sat_raw) & (sat_raw > 1e-3)
            self.sat_wet_all = torch.from_numpy(sat_wet_np).to(device)  # bool (n_q, 3, nrow, ncol)
            del sat_raw, sat_wet_np

            q_riv_np = np.nan_to_num(flow["q_riv"][sp_slice], nan=0.0).astype(np.float32)
            self.q_riv_raw = torch.from_numpy(q_riv_np).to(device)  # (n_q, n_riv)
            del q_riv_np

        del inv_ne_t, inv_ne
        gc.collect()

        riv_cells = grid["riv_cells"]
        n_q_riv = int(self.q_riv_raw.shape[1])
        if len(riv_cells) != n_q_riv:
            base_grid_p = MF6_DIR / "grid_3d.npz"
            if base_grid_p.is_file():
                with np.load(base_grid_p) as g_base:
                    if len(g_base["riv_cells"]) == n_q_riv:
                        riv_cells = g_base["riv_cells"]
            if len(riv_cells) != n_q_riv:
                n_use = min(len(riv_cells), n_q_riv)
                riv_cells = riv_cells[:n_use]
                self.q_riv_raw = self.q_riv_raw[:, :n_use]
        riv_rc = riv_cells[:, 0].astype(np.int64) * self.ncol + riv_cells[:, 1].astype(np.int64)
        self.riv_rc_t = torch.from_numpy(riv_rc).to(device)

        self.top_t = torch.from_numpy(self.top_m).to(device).reshape(-1)
        self.botm_t = torch.from_numpy(self.botm_m).to(device).reshape(self.nlay, -1)
        self.act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)
        self.act_flat = self.act_f_t.reshape(-1) > 0.5
        self.zone_flat = torch.from_numpy(self.zone_id).to(device).reshape(-1)
        self.is_bedrock_flat = (self.zone_flat == 6) | (self.zone_flat == 9)
        self.is_alluv_flat = (
            (self.zone_flat == 1) | (self.zone_flat == 2) | (self.zone_flat == 3)
            | (self.zone_flat == 7) | (self.zone_flat == 8)
        )
        if self.m10b_transport:
            self.kh_flat = torch.from_numpy(ref_wt["kh_3d"]).to(device).reshape(-1)
            self.q_3d_ss_flat = torch.from_numpy(ref_wt["q_3d_ss"]).to(device).reshape(-1)
        else:
            self.kh_flat = None
            self.q_3d_ss_flat = None
        self.vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

        self.z_mid_static = torch.empty((self.stride_k, self.nlay), dtype=torch.float32, device=device)
        for k in range(1, self.nlay):
            self.z_mid_static[:, k] = 0.5 * (self.botm_t[k - 1] + self.botm_t[k])

        self.vel_sp = torch.empty((self.nlay * self.stride_k, 4), dtype=torch.float32, device=device)
        self.act_s_buf = self.act_f_t.clone()
        self.off4_t = torch.tensor((0, 1, self.ncol, self.ncol + 1), dtype=torch.int64, device=device)
        self._k0_t = torch.zeros((), dtype=torch.int64, device=device)
        self._k1_t = torch.ones((), dtype=torch.int64, device=device)
        self._k2_t = torch.tensor(2, dtype=torch.int64, device=device)
        self._k3_t = torch.tensor(3, dtype=torch.int64, device=device)
        self.z_mid_sp = self.z_mid_static.clone()
        self.q_riv_sp = torch.zeros(self.stride_k, dtype=torch.float32, device=device)

        self.v_pore_38_t = torch.from_numpy(self.v_pore_38.reshape(3, -1)).to(device)
        self.mf_to_p38_t = torch.from_numpy(gmap["mf_to_p38"].reshape(-1)).to(device)

        self.x_lo = float(self.xc[0] + 50.0)
        self.x_hi = float(self.xc[-1] - 50.0)
        self.y_lo = float(self.yc[-1] + 50.0)
        self.y_hi = float(self.yc[0] - 50.0)

        self.cur_qi = -1
        self.sat0_wet_sp: torch.Tensor | None = None
        self.sat1_wet_sp: torch.Tensor | None = None
        self.sat2_wet_sp: torch.Tensor | None = None
        self.k_wet_sp: torch.Tensor | None = None
        self.z_top_wet_sp: torch.Tensor | None = None

        vram_gib = torch.cuda.memory_allocated(device) / 1024**3
        print(f"Loaded {label} ({self.n_quarters} SPs) to GPU in {time.perf_counter()-t0:.2f}s | VRAM={vram_gib:.2f} GiB")

    def prepare_sp(self, qi: int) -> None:
        if qi == self.cur_qi:
            return
        self.cur_qi = qi
        w0 = self.sat_wet_all[qi, 0].reshape(-1)
        w1 = self.sat_wet_all[qi, 1].reshape(-1)
        w2 = self.sat_wet_all[qi, 2].reshape(-1)
        self.sat0_wet_sp, self.sat1_wet_sp, self.sat2_wet_sp = w0, w1, w2

        self.act_s_buf[:3].copy_(self.act_f_t[:3])
        self.act_s_buf[0].mul_(self.sat_wet_all[qi, 0].float())
        self.act_s_buf[1].mul_(self.sat_wet_all[qi, 1].float())
        self.act_s_buf[2].mul_(self.sat_wet_all[qi, 2].float())

        self.vel_sp[:, 0] = self.vx_all[qi].reshape(-1)
        self.vel_sp[:, 1] = self.vy_all[qi].reshape(-1)
        self.vel_sp[:, 2] = self.vz_all[qi].reshape(-1)
        self.vel_sp[:, 3] = self.act_s_buf.reshape(-1)

        self.q_riv_sp.zero_()
        self.q_riv_sp[self.riv_rc_t] = self.q_riv_raw[qi]

        h_l1 = self.h_l1_all[qi].reshape(-1)
        z_wt = torch.minimum(self.top_t, torch.maximum(h_l1, self.botm_t[5] + 1.0))

        # CRITICAL DRY-L1 TERRACE FIX: topmost wet elevation & wet layer index k_wet
        self.z_top_wet_sp = torch.where(
            w0,
            z_wt,
            torch.where(
                w1,
                torch.minimum(z_wt, self.botm_t[0] - 0.15),
                torch.where(
                    w2,
                    torch.minimum(z_wt, self.botm_t[1] - 0.15),
                    torch.minimum(z_wt, self.botm_t[2] - 0.15),
                ),
            ),
        )
        self.k_wet_sp = torch.where(
            w0,
            self._k0_t,
            torch.where(
                w1,
                self._k1_t,
                torch.where(w2, self._k2_t, self._k3_t),
            ),
        )
        self.z_mid_sp[:, 0] = 0.5 * (torch.maximum(z_wt, self.botm_t[0] + 0.1) + self.botm_t[0])
        self.z_mid_sp[:, 1] = 0.5 * (torch.minimum(self.botm_t[0], torch.maximum(z_wt, self.botm_t[1] + 0.1)) + self.botm_t[1])


# ---------------------------------------------------------------------------
# Timeline & Source Schedule Builders
# ---------------------------------------------------------------------------
def build_global_step_calendar() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-drift calendar arrays for all 4,392 global steps (1915 Q1 .. 2036 Q4):
      step_q_global: 0..487
      step_yr_frac:  1915.0139 .. 2036.9861
      step_yr_int:   1915 .. 2036
      step_qtr_1_4:  1 .. 4
    """
    step_q_global = np.repeat(np.arange(N_Q_TOTAL, dtype=np.int32), STEPS_PER_Q)
    sub = np.tile(np.arange(STEPS_PER_Q, dtype=np.float64), N_Q_TOTAL)
    step_yr_frac = START_YEAR + (step_q_global.astype(np.float64) + (sub + 0.5) / STEPS_PER_Q) * 0.25
    step_yr_int = START_YEAR + (step_q_global // 4)
    step_qtr_1_4 = (step_q_global % 4) + 1
    return step_q_global, step_yr_frac, step_yr_int, step_qtr_1_4


def evaluate_sources_mass_matrix(
    sources: list[dict[str, Any]],
    step_yr_frac: np.ndarray,
    step_yr_int: np.ndarray,
    step_qtr_1_4: np.ndarray,
    default_b_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate per-source mass emitted per step (M_step = rate_per_day * DT_STD)
    for Scenario A and Scenario B across all 4,392 global steps.
    """
    n_src = len(sources)
    src_mass_a = np.zeros((n_src, N_STEPS_TOTAL), dtype=np.float64)
    src_mass_b = np.zeros((n_src, N_STEPS_TOTAL), dtype=np.float64)
    post_fork = step_yr_int >= 2027

    for si, src in enumerate(sources):
        s_yr = float(src.get("start_year", START_YEAR))
        e_yr = float(src.get("end_year", 2037.0))
        act_m = (step_yr_frac >= s_yr) & (step_yr_frac < e_yr)
        if not np.any(act_m):
            continue

        if "annual_rate_by_year" in src and src["annual_rate_by_year"] is not None:
            rmap = src["annual_rate_by_year"]
            rate_scale = float(src.get("rate_scale", 1.0))
            rates = np.array([float(rmap.get(str(int(y)), rmap.get(int(y), 0.0))) for y in step_yr_int], dtype=np.float64)
            rates *= rate_scale
        else:
            w = float(src.get("weight", 0.0))
            if w <= 0.0:
                continue
            rates = np.full(N_STEPS_TOTAL, w, dtype=np.float64)
            if "mult_by_year" in src and src["mult_by_year"] is not None:
                mmap = src["mult_by_year"]
                mults = np.array([float(mmap.get(str(int(y)), mmap.get(int(y), 1.0))) for y in step_yr_int], dtype=np.float64)
                rates *= mults

        if "seasonal_weights" in src and src["seasonal_weights"] is not None:
            sw = src["seasonal_weights"]
            q_mult = np.array([float(sw.get(str(int(q)), sw.get(int(q), 1.0))) for q in step_qtr_1_4], dtype=np.float64)
            rates *= q_mult

        ma = np.where(act_m, np.maximum(rates, 0.0) * DT_STD, 0.0)
        mb = ma.copy()
        bm = float(src.get("scen_b_mult", default_b_mult))
        mb[post_fork] *= bm
        src_mass_a[si] = ma
        src_mass_b[si] = mb

    return src_mass_a, src_mass_b, src_mass_a.sum(axis=0), src_mass_b.sum(axis=0)


def sample_step_births(
    sources: list[dict[str, Any]],
    w_st: np.ndarray,
    cnt: int,
    rng: np.random.Generator,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized multinomial sampling of (bx, by, bmix, breg, bzoff) for `cnt` particles at one step."""
    w_sum = float(w_st.sum())
    probs = w_st / w_sum
    counts_s = rng.multinomial(cnt, probs)
    out_x = np.empty(cnt, dtype=np.float32)
    out_y = np.empty(cnt, dtype=np.float32)
    out_m = np.empty(cnt, dtype=np.float32)
    out_r = np.empty(cnt, dtype=np.int8)
    out_zoff = np.empty(cnt, dtype=np.float32)
    pos = 0
    for s_idx in np.nonzero(counts_s)[0].tolist():
        c_n = int(counts_s[s_idx])
        src = sources[s_idx]
        xy = src["xy"]
        n_xy = len(xy)
        end = pos + c_n
        jitter = float(src.get("jitter_m", 35.0))
        if n_xy == 1:
            out_x[pos:end] = xy[0, 0] + rng.normal(0.0, jitter, size=c_n)
            out_y[pos:end] = xy[0, 1] + rng.normal(0.0, jitter, size=c_n)
        elif "xy_cdf" in src and src["xy_cdf"] is not None:
            pick = np.searchsorted(src["xy_cdf"], rng.random(c_n)).clip(0, n_xy - 1)
            out_x[pos:end] = xy[pick, 0] + rng.normal(0.0, jitter, size=c_n)
            out_y[pos:end] = xy[pick, 1] + rng.normal(0.0, jitter, size=c_n)
        else:
            pick = rng.integers(0, n_xy, size=c_n)
            out_x[pos:end] = xy[pick, 0] + rng.normal(0.0, jitter, size=c_n)
            out_y[pos:end] = xy[pick, 1] + rng.normal(0.0, jitter, size=c_n)
        out_m[pos:end] = float(src.get("mix_m", 6.0))
        out_r[pos:end] = int(src.get("src_region", 0))
        out_zoff[pos:end] = float(src.get("z_offset_m", 0.0))
        pos = end
    np.clip(out_x, x_lo + 10.0, x_hi - 10.0, out=out_x)
    np.clip(out_y, y_lo + 10.0, y_hi - 10.0, out=out_y)
    return out_x, out_y, out_m, out_r, out_zoff


def bridge_region_multipliers(yr: int) -> tuple[float, float, float]:
    """
    Linear fade weights (w_sp, w_fc, w_hb) for pre-submodel bridge residuals:
      - SP bridge (src_region==1): 1.0 for yr <= 1989; 0.25 in 1990; strictly 0.0 for yr >= 1991
      - FC bridge (src_region==2): 1.0 for yr <= 1994; 0.25 in 1995; strictly 0.0 for yr >= 1996
      - HB bridge (src_region==3): 1.0 for yr <= 1954; 0.25 in 1955; strictly 0.0 for yr >= 1956
    Guarantees 100.0% calibrated sub-model zero-dilution parity and zero double-counting!
    """
    if yr <= 1989:
        w_sp = 1.0
    elif yr == 1990:
        w_sp = 0.25
    else:
        w_sp = 0.0

    if yr <= 1994:
        w_fc = 1.0
    elif yr == 1995:
        w_fc = 0.25
    else:
        w_fc = 0.0

    if yr <= 1954:
        w_hb = 1.0
    elif yr == 1955:
        w_hb = 0.25
    else:
        w_hb = 0.0
    return w_sp, w_fc, w_hb


# ---------------------------------------------------------------------------
# Unified Two-Half GPU RWPT Track Engine (Ring-Pool & Stratified Conservative)
# ---------------------------------------------------------------------------
class RWPTTrackPlan:
    """
    Holds source schedule, particle strategy (ring-pool OR multi-era stratified),
    CPU handoff checkpoint between Half 1 and Half 2, and output concentration tensor.
    """

    def __init__(
        self,
        name: str,
        track_label: str,
        sources: list[dict[str, Any]],
        mode: str,  # "ring" or "stratified"
        n_pool: int,
        ring_steps: int,
        births_per_step: int,
        half1_frac: float,
        half2_only: bool,
        retardation_by_zone: np.ndarray,
        k_decay_day: float,
        ist_beta: float,
        ist_k_im_day: float,
        default_b_mult: float,
        ws_weights_38: np.ndarray,
        step_yr_frac: np.ndarray,
        step_yr_int: np.ndarray,
        step_qtr_1_4: np.ndarray,
        ammonia_ws_eq_l1: bool = False,
        conc_cap: float | None = None,
        conc_cap_early: float | None = None,
        conc_cap_early_before_yr: int = 1990,
        smooth_sigma: float = 0.65,
        rng_seed: int = 100,
    ) -> None:
        self.name = name
        self.track_label = track_label
        self.sources = sources
        self.mode = mode
        self.ring_steps = ring_steps
        self.births_per_step = births_per_step
        self.half2_only = half2_only
        self.retardation_by_zone = retardation_by_zone.astype(np.float32)
        self.k_decay_day = float(k_decay_day)
        self.decay_factor = math.exp(-self.k_decay_day * DT_STD) if self.k_decay_day > 0.0 else 1.0
        self.decay_factor_im = math.exp(-0.3 * self.k_decay_day * DT_STD) if self.k_decay_day > 0.0 else 1.0
        self.use_ist = (ist_beta > 0.0 and ist_k_im_day > 0.0)
        if self.use_ist:
            k_mi = ist_beta * ist_k_im_day
            lam = k_mi + ist_k_im_day
            ome = 1.0 - math.exp(-lam * DT_STD)
            self.p34 = float((k_mi / lam) * ome)
            self.p43 = float((ist_k_im_day / lam) * ome)
        else:
            self.p34, self.p43 = 0.0, 0.0

        self.ws_weights_38 = ws_weights_38
        self.ammonia_ws_eq_l1 = ammonia_ws_eq_l1
        self.conc_cap = conc_cap
        self.conc_cap_early = conc_cap_early
        self.conc_cap_early_before_yr = conc_cap_early_before_yr
        self.smooth_sigma = smooth_sigma
        self.rng = np.random.default_rng(rng_seed)

        self.conc = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
        self.dry_stalled_max = 0
        self.runtime_s = 0.0
        self.checkpoint: dict[str, Any] | None = None

        if not sources or n_pool <= 0:
            self.empty = True
            self.n_buf = 0
            return

        self.src_mass_a, self.src_mass_b, self.mass_a_step, self.mass_b_step = evaluate_sources_mass_matrix(
            sources, step_yr_frac, step_yr_int, step_qtr_1_4, default_b_mult
        )
        if float(self.mass_a_step.sum()) <= 0.0:
            self.empty = True
            self.n_buf = 0
            return

        self.empty = False
        if mode == "ring":
            self.n_buf = int(ring_steps * births_per_step)
            self.emit_a = np.where(self.mass_a_step > 0.0, births_per_step, 0).astype(np.int64)
            self.emit_b = np.where(self.mass_b_step > 0.0, births_per_step, 0).astype(np.int64)
        else:
            # Mass-weighted multi-era stratification (~35% Half 1, ~65% Half 2; or 100% Half 2 if half2_only)
            self.n_buf = int(n_pool)
            emit_a = np.zeros(N_STEPS_TOTAL, dtype=np.int64)
            if half2_only:
                w2 = np.where(self.mass_a_step[N_STEPS_HALF1:] > 0.0, np.power(self.mass_a_step[N_STEPS_HALF1:], 0.55), 0.0)
                if w2.sum() > 0:
                    raw2 = (w2 / w2.sum()) * n_pool
                    e2 = np.floor(raw2).astype(np.int64)
                    # Ensure every active step gets >= 1 particle
                    act2 = w2 > 0
                    e2 = np.where(act2 & (e2 == 0), 1, e2)
                    diff = n_pool - int(e2.sum())
                    if diff > 0:
                        top = np.argsort(raw2 - np.floor(raw2))[-diff:]
                        e2[top] += 1
                    elif diff < 0:
                        # Trim from largest counts
                        order = np.argsort(-e2)
                        for idx in order:
                            if diff == 0:
                                break
                            if e2[idx] > 1:
                                e2[idx] -= 1
                                diff += 1
                    emit_a[N_STEPS_HALF1:] = e2
            else:
                n_h1 = int(round(n_pool * half1_frac))
                n_h2 = n_pool - n_h1
                for sl, budget in ((slice(0, N_STEPS_HALF1), n_h1), (slice(N_STEPS_HALF1, N_STEPS_TOTAL), n_h2)):
                    m_sl = self.mass_a_step[sl]
                    w_sl = np.where(m_sl > 0.0, np.power(m_sl, 0.55), 0.0)
                    if w_sl.sum() <= 0.0:
                        continue
                    raw = (w_sl / w_sl.sum()) * budget
                    e = np.floor(raw).astype(np.int64)
                    act = w_sl > 0
                    e = np.where(act & (e == 0), 1, e)
                    diff = budget - int(e.sum())
                    if diff > 0:
                        top = np.argsort(raw - np.floor(raw))[-diff:]
                        e[top] += 1
                    elif diff < 0:
                        order = np.argsort(-e)
                        for idx in order:
                            if diff == 0:
                                break
                            if e[idx] > 1:
                                e[idx] -= 1
                                diff += 1
                    emit_a[sl] = e
            self.emit_a = emit_a
            self.emit_b = np.where(self.mass_b_step > 0.0, self.emit_a, 0).astype(np.int64)
            # Precompute slice offsets for stratified mode
            self.step_start = np.zeros(N_STEPS_TOTAL, dtype=np.int64)
            cur = 0
            for st_i in range(N_STEPS_TOTAL):
                self.step_start[st_i] = cur
                cur += int(self.emit_a[st_i])
            assert cur <= self.n_buf, f"Stratified overflow {cur} > {self.n_buf}"

    def _run_segment(
        self,
        ctx: ValleyHalfGPUFlowContext,
        step_s: int,
        step_e: int,
        half_q_offset: int,
        src_mass: np.ndarray,
        mass_step: np.ndarray,
        emit_arr: np.ndarray,
        state: dict[str, Any],
        slot_by_local_qi: dict[int, tuple[int, int]],  # local_qi -> (out_slot, year_int)
        r_flat: torch.Tensor,
    ) -> int:
        device = ctx.device
        px: torch.Tensor = state["px"]
        py: torch.Tensor = state["py"]
        pz: torch.Tensor = state["pz"]
        pmix: torch.Tensor = state["pmix"]
        pzoff: torch.Tensor = state["pzoff"]
        pw: torch.Tensor = state["pw"]
        st: torch.Tensor = state["st"]
        dist: torch.Tensor = state["dist"]
        sreg: torch.Tensor = state["sreg"]

        local_stalled_max_t = torch.zeros((), dtype=torch.int64, device=device)
        st5_t = torch.tensor(5, dtype=torch.int8, device=device)
        st6_t = torch.tensor(6, dtype=torch.int8, device=device)
        st4_t = torch.tensor(4, dtype=torch.int8, device=device)
        acc_l1 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l2 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l3 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_n = 0
        cur_slot = -1
        cur_yr = -1

        def flush_slot(slot_idx: int, yr_val: int) -> None:
            nonlocal acc_n
            if slot_idx < 0 or acc_n <= 0:
                return
            inv_n = 1.0 / float(acc_n)
            c1_2d = (acc_l1 * inv_n / ctx.v_pore_38_t[0].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
            c2_2d = (acc_l2 * inv_n / ctx.v_pore_38_t[1].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
            c3_2d = (acc_l3 * inv_n / ctx.v_pore_38_t[2].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
            if self.smooth_sigma > 0.0:
                c1_2d = gaussian_filter(c1_2d, sigma=self.smooth_sigma)
                c2_2d = gaussian_filter(c2_2d, sigma=self.smooth_sigma)
                c3_2d = gaussian_filter(c3_2d, sigma=self.smooth_sigma)
            cap = self.conc_cap
            if self.conc_cap_early is not None and yr_val < self.conc_cap_early_before_yr:
                cap = self.conc_cap_early
            if cap is not None:
                c1_2d = np.minimum(c1_2d, cap)
                c2_2d = np.minimum(c2_2d, cap)
                c3_2d = np.minimum(c3_2d, cap)
            self.conc[slot_idx, 0] = c1_2d
            self.conc[slot_idx, 1] = c2_2d
            self.conc[slot_idx, 2] = c3_2d
            if self.ammonia_ws_eq_l1:
                self.conc[slot_idx, 3] = c1_2d
            else:
                self.conc[slot_idx, 3] = (
                    self.ws_weights_38[0] * c1_2d
                    + self.ws_weights_38[1] * c2_2d
                    + self.ws_weights_38[2] * c3_2d
                )

        with torch.no_grad():
            for step in range(step_s, step_e):
                global_qi = step // STEPS_PER_Q
                local_qi = global_qi - half_q_offset
                ctx.prepare_sp(local_qi)

                # Emit new particles
                cnt = int(emit_arr[step])
                m_st = float(mass_step[step])
                if self.mode == "ring":
                    ring_pos = state["ring_cursor"] % self.ring_steps
                    a0 = ring_pos * self.births_per_step
                    a1 = a0 + self.births_per_step
                    state["ring_cursor"] += 1
                    if cnt > 0 and m_st > 0.0:
                        bx, by, bm, br, bzoff = sample_step_births(
                            self.sources, src_mass[:, step], cnt, self.rng,
                            ctx.x_lo, ctx.x_hi, ctx.y_lo, ctx.y_hi,
                        )
                        bx_t = torch.from_numpy(bx).to(device)
                        by_t = torch.from_numpy(by).to(device)
                        c0 = torch.round((bx_t - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r0 = torch.round((ctx.y0 - by_t) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        px[a0:a1] = bx_t
                        py[a0:a1] = by_t
                        pz[a0:a1] = ctx.top_t[r0 * ctx.ncol + c0] - 1.2
                        pmix[a0:a1] = torch.from_numpy(bm).to(device)
                        pzoff[a0:a1] = torch.from_numpy(bzoff).to(device)
                        sreg[a0:a1] = torch.from_numpy(br).to(device)
                        pw[a0:a1] = float(m_st / float(cnt))
                        st[a0:a1] = 1
                        dist[a0:a1] = 0.0
                        state["n_hi"] = max(state["n_hi"], a1)
                    else:
                        # Retire expired ring slot cleanly when step has zero emissions
                        if a1 <= state["n_hi"]:
                            st[a0:a1] = 0
                            pw[a0:a1] = 0.0
                else:
                    if cnt > 0 and m_st > 0.0:
                        a0 = int(self.step_start[step])
                        a1 = a0 + cnt
                        bx, by, bm, br, bzoff = sample_step_births(
                            self.sources, src_mass[:, step], cnt, self.rng,
                            ctx.x_lo, ctx.x_hi, ctx.y_lo, ctx.y_hi,
                        )
                        bx_t = torch.from_numpy(bx).to(device)
                        by_t = torch.from_numpy(by).to(device)
                        c0 = torch.round((bx_t - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r0 = torch.round((ctx.y0 - by_t) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        px[a0:a1] = bx_t
                        py[a0:a1] = by_t
                        pz[a0:a1] = ctx.top_t[r0 * ctx.ncol + c0] - 1.2
                        pmix[a0:a1] = torch.from_numpy(bm).to(device)
                        pzoff[a0:a1] = torch.from_numpy(bzoff).to(device)
                        sreg[a0:a1] = torch.from_numpy(br).to(device)
                        pw[a0:a1] = float(m_st / float(cnt))
                        st[a0:a1] = 1
                        dist[a0:a1] = 0.0
                        state["n_hi"] = max(state["n_hi"], a1)

                n_hi = state["n_hi"]
                if n_hi > 0:
                    s_sub = st[:n_hi]
                    x_sub = px[:n_hi]
                    y_sub = py[:n_hi]
                    z_sub = pz[:n_hi]
                    L_sub = dist[:n_hi]
                    w_sub = pw[:n_hi]

                    # (A) Vadose percolation (state 1 -> state 3 into TOPMOST WET LAYER k_wet!)
                    m1 = (s_sub == 1)
                    if m1.any():
                        idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                        c1 = torch.round((x_sub[idx1] - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r1 = torch.round((ctx.y0 - y_sub[idx1]) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rc1 = r1 * ctx.ncol + c1
                        z_new = z_sub[idx1] - ctx.vvad_flat[rc1] * DT_STD
                        z_cap = ctx.z_top_wet_sp[rc1]
                        hit = z_new <= z_cap
                        if hit.any():
                            hi = idx1[hit]
                            hrc = rc1[hit]
                            htop = z_cap[hit]
                            w0 = ctx.sat0_wet_sp[hrc]
                            w1 = (~w0) & ctx.sat1_wet_sp[hrc]
                            w2 = (~w0) & (~w1) & ctx.sat2_wet_sp[hrc]
                            z_bot = torch.where(
                                w0, ctx.botm_t[0, hrc],
                                torch.where(w1, ctx.botm_t[1, hrc], torch.where(w2, ctx.botm_t[2, hrc], ctx.botm_t[3, hrc])),
                            )
                            dz_av = (htop - z_bot - 0.4).clamp(min=0.8)
                            dz_m = torch.minimum(dz_av, pmix[hi])
                            z_surf = htop - 0.20 - torch.rand(hi.shape[0], device=device) * (dz_m - 0.20).clamp(min=0.2)
                            hzoff = pzoff[hi]
                            if (hzoff > 0.0).any():
                                z_deep_bot = ctx.botm_t[4, hrc] + 0.5
                                z_deep = (htop - hzoff - torch.rand(hi.shape[0], device=device) * (pmix[hi] - 0.20).clamp(min=0.2)).clamp(min=z_deep_bot, max=htop - 0.20)
                                z_sub[hi] = torch.where(hzoff > 0.0, z_deep, z_surf)
                            else:
                                z_sub[hi] = z_surf
                            s_sub[hi] = 3
                        if (~hit).any():
                            z_sub[idx1[~hit]] = z_new[~hit]

                    # (B) Mobile saturated transport (state 3)
                    idx3 = torch.nonzero(s_sub == 3, as_tuple=False).squeeze(1)
                    n3 = int(idx3.numel())
                    if n3 > 0:
                        x3 = x_sub[idx3]
                        y3 = y_sub[idx3]
                        z3 = z_sub[idx3]
                        L3 = L_sub[idx3]

                        cf1 = ((x3 - ctx.x0) / ctx.dx).clamp(0.0, ctx.ncol - 1.001)
                        rf1 = ((ctx.y0 - y3) / ctx.dy).clamp(0.0, ctx.nrow - 1.001)
                        c1i = torch.round(cf1).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r1i = torch.round(rf1).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rc1i = r1i * ctx.ncol + c1i
                        kf1, k1i = compute_kf(z3, rc1i, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flat1 = k1i * ctx.stride_k + rc1i

                        vx1, vy1, vz1 = trilinear_vel_4(ctx.vel_sp, cf1, rf1, kf1, ctx.nrow, ctx.ncol, ctx.off4_t)
                        inv_R1 = 1.0 / r_flat[flat1]
                        half_dt = 0.5 * DT_STD

                        xm = (x3 + vx1 * inv_R1 * half_dt).clamp(ctx.x_lo, ctx.x_hi)
                        ym = (y3 + vy1 * inv_R1 * half_dt).clamp(ctx.y_lo, ctx.y_hi)
                        zm = z3 + vz1 * inv_R1 * half_dt

                        cfm = ((xm - ctx.x0) / ctx.dx).clamp(0.0, ctx.ncol - 1.001)
                        rfm = ((ctx.y0 - ym) / ctx.dy).clamp(0.0, ctx.nrow - 1.001)
                        cmi = torch.round(cfm).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rmi = torch.round(rfm).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcmi = rmi * ctx.ncol + cmi
                        zm_ev = torch.minimum(zm, ctx.z_top_wet_sp[rcmi] - 0.05)
                        kfm, kmi = compute_kf(zm_ev, rcmi, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flatm = kmi * ctx.stride_k + rcmi

                        vx2, vy2, vz2 = trilinear_vel_4(ctx.vel_sp, cfm, rfm, kfm, ctx.nrow, ctx.ncol, ctx.off4_t)
                        inv_R2 = 1.0 / r_flat[flatm]
                        vxe = vx2 * inv_R2
                        vye = vy2 * inv_R2
                        vze = vz2 * inv_R2

                        vmag = torch.sqrt(vxe * vxe + vye * vye + vze * vze)
                        vh = torch.sqrt(vxe * vxe + vye * vye)
                        step_d = vmag * DT_STD
                        L3_n = L3 + step_d

                        logL = torch.log10(L3_n.clamp(min=10.0))
                        alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(2.5, 22.0)
                        alpha_TH = 0.12 * alpha_L
                        alpha_TV = 0.012 * alpha_L
                        dm2 = 2.0 * D_MOL_M2D * DT_STD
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

                        z1 = torch.randn(n3, device=device) * sL
                        z2 = torch.randn(n3, device=device) * sTH
                        z3r = torch.randn(n3, device=device) * sTV

                        xn = x3 + vxe * DT_STD + (z1 * e1x + z2 * e2x + z3r * e3x)
                        yn = y3 + vye * DT_STD + (z1 * e1y + z2 * e2y + z3r * e3y)
                        zn = z3 + vze * DT_STD + (z1 * e1z + z3r * e3z)

                        # Open domain outflow boundary: particles exiting the box leave the domain (state 6)
                        oob = (xn < ctx.x_lo) | (xn > ctx.x_hi) | (yn < ctx.y_lo) | (yn > ctx.y_hi)
                        cn2 = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rn2 = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcn2 = rn2 * ctx.ncol + cn2
                        zn_ev2 = torch.minimum(zn, ctx.z_top_wet_sp[rcn2] - 0.05)
                        _, kn2 = compute_kf(zn_ev2, rcn2, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flat2 = kn2 * ctx.stride_k + rcn2

                        # Lateral no-flow, bedrock, & alluvium -> zero-velocity zone=5 canyon-wall reflection
                        # Prevents fast alluvial (zone 1,2,3,7,8) particles from dispersing sideways into
                        # stagnant zone=5 canyon walls (e.g. Hoback East), while letting zone=4/5 flow naturally.
                        bad_dest = (~oob) & (
                            (~ctx.act_flat[flat2])
                            | ((~ctx.is_bedrock_flat[flat1]) & ctx.is_bedrock_flat[flat2])
                            | (ctx.is_alluv_flat[flat1] & (ctx.zone_flat[flat2] == 5))
                        )
                        if ctx.m10b_transport and ctx.kh_flat is not None and ctx.q_3d_ss_flat is not None:
                            lowk_trap = (
                                (ctx.kh_flat[flat1] >= 15.0)
                                & ((ctx.kh_flat[flat2] < 5.0) | (ctx.q_3d_ss_flat[flat2] < 0.04))
                            )
                            bad_dest = bad_dest | ((~oob) & lowk_trap)
                        xn = torch.where(bad_dest, x3, xn)
                        yn = torch.where(bad_dest, y3, yn)
                        cn2 = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rn2 = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcn2 = rn2 * ctx.ncol + cn2

                        z_top_cap = ctx.z_top_wet_sp[rcn2]
                        z_bot_cap = ctx.botm_t[5, rcn2] + 0.5
                        zn = torch.where(zn > z_top_cap, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                        zn = torch.where(zn < z_bot_cap, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                        x_sub[idx3] = xn
                        y_sub[idx3] = yn
                        z_sub[idx3] = zn
                        L_sub[idx3] = L3_n

                        s3_cur = torch.where(oob, st6_t, s_sub[idx3])

                        # Verify ZERO active particles stalled in dry L1 (branchless GPU max, 0 per-step sync!)
                        in_dry_l1 = (~oob) & (~ctx.sat0_wet_sp[rcn2]) & (zn >= ctx.botm_t[0, rcn2])
                        local_stalled_max_t = torch.maximum(local_stalled_max_t, in_dry_l1.sum())

                        # (C) Continuous first-order mass decay: pw *= exp(-k * dt)
                        if self.k_decay_day > 0.0:
                            w_sub[idx3] = w_sub[idx3] * self.decay_factor

                        # (D) Gaining river capture (Q_riv < 0) in L1 -> state 5 (branchless)
                        qr_p = ctx.q_riv_sp[rcn2]
                        in_l1 = zn >= ctx.botm_t[0, rcn2]
                        gain = (~oob) & (qr_p < -10.0) & in_l1
                        p_cap = (1.0 - torch.exp(-(-qr_p / 30000.0).clamp(0.0, 2.0) * (DT_STD / 10.0))).clamp(0.0, 0.85)
                        cap = gain & (torch.rand(n3, device=device) < p_cap)
                        s3_cur = torch.where(cap, st5_t, s3_cur)

                        # (E) Optional IST mobile <-> immobile (state 3 <-> state 4, branchless)
                        if self.use_ist:
                            to_im = (s3_cur == 3) & (torch.rand(n3, device=device) < self.p34)
                            s3_cur = torch.where(to_im, st4_t, s3_cur)

                        s_sub[idx3] = s3_cur

                    if self.use_ist:
                        idx4 = torch.nonzero(s_sub == 4, as_tuple=False).squeeze(1)
                        if idx4.numel() > 0:
                            if self.k_decay_day > 0.0:
                                w_sub[idx4] = w_sub[idx4] * self.decay_factor_im
                            to_mob = torch.rand(idx4.shape[0], device=device) < self.p43
                            if to_mob.any():
                                s_sub[idx4[to_mob]] = 3

                # (F) Accumulate concentration on Q4 snapshot quarters
                slot_info = slot_by_local_qi.get(local_qi)
                slot = slot_info[0] if slot_info is not None else -1
                yr_now = slot_info[1] if slot_info is not None else -1
                if slot != cur_slot:
                    flush_slot(cur_slot, cur_yr)
                    acc_l1.zero_()
                    acc_l2.zero_()
                    acc_l3.zero_()
                    acc_n = 0
                    cur_slot = slot
                    cur_yr = yr_now

                if cur_slot >= 0 and n_hi > 0:
                    mob_idx = torch.nonzero(st[:n_hi] == 3, as_tuple=False).squeeze(1)
                    if mob_idx.numel() > 0:
                        xm_b = px[mob_idx]
                        ym_b = py[mob_idx]
                        zm_b = pz[mob_idx]
                        wm_b = pw[mob_idx]
                        # Apply bridge fade multiplier if needed (yr >= 1955 for HB, yr >= 1990 for SP, yr >= 1995 for FC)
                        w_sp, w_fc, w_hb = bridge_region_multipliers(cur_yr)
                        if w_sp < 1.0 or w_fc < 1.0 or w_hb < 1.0:
                            reg_b = sreg[mob_idx]
                            if w_sp < 1.0:
                                wm_b = torch.where(reg_b == 1, wm_b * w_sp, wm_b)
                            if w_fc < 1.0:
                                wm_b = torch.where(reg_b == 2, wm_b * w_fc, wm_b)
                            if w_hb < 1.0:
                                wm_b = torch.where(reg_b == 3, wm_b * w_hb, wm_b)

                        cb = torch.round((xm_b - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rb = torch.round((ctx.y0 - ym_b) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcb = rb * ctx.ncol + cb
                        p38 = ctx.mf_to_p38_t[rcb]
                        ok_p = (p38 >= 0) & (wm_b > 0.0)
                        if ok_p.any():
                            p_ok = p38[ok_p]
                            z_ok = zm_b[ok_p]
                            w_ok = wm_b[ok_p]
                            rc_ok = rcb[ok_p]
                            b0 = ctx.botm_t[0, rc_ok]
                            b1 = ctx.botm_t[1, rc_ok]
                            b2 = ctx.botm_t[2, rc_ok]
                            m_l1 = z_ok >= b0
                            m_l2 = (z_ok < b0) & (z_ok >= b1)
                            m_l3 = (z_ok < b1) & (z_ok >= b2)
                            if m_l1.any():
                                acc_l1.scatter_add_(0, p_ok[m_l1], w_ok[m_l1])
                            if m_l2.any():
                                acc_l2.scatter_add_(0, p_ok[m_l2], w_ok[m_l2])
                            if m_l3.any():
                                acc_l3.scatter_add_(0, p_ok[m_l3], w_ok[m_l3])
                    acc_n += 1

            flush_slot(cur_slot, cur_yr)

        return int(local_stalled_max_t.item())

    def run_half1(self, ctx: ValleyHalfGPUFlowContext) -> None:
        if self.empty or self.half2_only:
            return
        t0 = time.perf_counter()
        device = ctx.device

        # Skip Half 1 GPU work entirely if zero mass emitted in 1915..1978
        if float(self.mass_a_step[:N_STEPS_HALF1].sum()) <= 0.0:
            self.checkpoint = None
            return

        r_lut_t = torch.from_numpy(self.retardation_by_zone).to(device)
        r_flat = r_lut_t[ctx.zone_flat.clamp(0, 9)]

        state = {
            "px": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "py": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pz": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pmix": torch.full((self.n_buf,), 6.0, dtype=torch.float32, device=device),
            "pzoff": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pw": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "st": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "dist": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "sreg": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "n_hi": 0,
            "ring_cursor": 0,
        }
        # Half 1 Q4 snapshot map: yr 1915..1978 -> local_qi = (yr-1915)*4+3, slot = yr-1915
        slots_h1 = {(yr - 1915) * 4 + 3: (yr - 1915, yr) for yr in range(1915, 1979)}
        stalled = self._run_segment(
            ctx, 0, N_STEPS_HALF1, 0,
            self.src_mass_a, self.mass_a_step, self.emit_a,
            state, slots_h1, r_flat,
        )
        self.dry_stalled_max = max(self.dry_stalled_max, stalled)

        # Checkpoint end-of-1978Q4 live particle state to CPU RAM
        n_hi = state["n_hi"]
        self.checkpoint = {
            "n_hi": n_hi,
            "ring_cursor": state["ring_cursor"],
            "px": state["px"][:n_hi].cpu().numpy(),
            "py": state["py"][:n_hi].cpu().numpy(),
            "pz": state["pz"][:n_hi].cpu().numpy(),
            "pmix": state["pmix"][:n_hi].cpu().numpy(),
            "pzoff": state["pzoff"][:n_hi].cpu().numpy(),
            "pw": state["pw"][:n_hi].cpu().numpy(),
            "st": state["st"][:n_hi].cpu().numpy(),
            "dist": state["dist"][:n_hi].cpu().numpy(),
            "sreg": state["sreg"][:n_hi].cpu().numpy(),
        }
        del state, r_lut_t, r_flat
        torch.cuda.empty_cache()
        self.runtime_s += time.perf_counter() - t0
        print(
            f"  [H1 {self.name:10s} {self.track_label:3s}] n_hi={n_hi:,}/{self.n_buf:,} | "
            f"1978 L1 peak={self.conc[63,0].max():.2f} | dry_stalled={stalled} | {self.runtime_s:.1f}s"
        )

    def run_half2(self, ctx: ValleyHalfGPUFlowContext) -> None:
        if self.empty:
            return
        t0 = time.perf_counter()
        device = ctx.device
        r_lut_t = torch.from_numpy(self.retardation_by_zone).to(device)
        r_flat = r_lut_t[ctx.zone_flat.clamp(0, 9)]

        state = {
            "px": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "py": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pz": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pmix": torch.full((self.n_buf,), 6.0, dtype=torch.float32, device=device),
            "pzoff": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pw": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "st": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "dist": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "sreg": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "n_hi": 0,
            "ring_cursor": 0,
        }
        # Restore 1978 Q4 checkpoint seamlessly to GPU
        if self.checkpoint is not None:
            ck = self.checkpoint
            nh = int(ck["n_hi"])
            state["n_hi"] = nh
            state["ring_cursor"] = int(ck["ring_cursor"])
            if nh > 0:
                state["px"][:nh] = torch.from_numpy(ck["px"]).to(device)
                state["py"][:nh] = torch.from_numpy(ck["py"]).to(device)
                state["pz"][:nh] = torch.from_numpy(ck["pz"]).to(device)
                state["pmix"][:nh] = torch.from_numpy(ck["pmix"]).to(device)
                if "pzoff" in ck:
                    state["pzoff"][:nh] = torch.from_numpy(ck["pzoff"]).to(device)
                state["pw"][:nh] = torch.from_numpy(ck["pw"]).to(device)
                state["st"][:nh] = torch.from_numpy(ck["st"]).to(device)
                state["dist"][:nh] = torch.from_numpy(ck["dist"]).to(device)
                state["sreg"][:nh] = torch.from_numpy(ck["sreg"]).to(device)
            self.checkpoint = None  # Free CPU checkpoint memory

        # Segment 1: Historical 1979 Q1 .. 2026 Q4 (global steps 2304 .. 4031)
        slots_h2 = {(yr - 1979) * 4 + 3: (yr - 1915, yr) for yr in range(1979, 2027)}
        s1 = self._run_segment(
            ctx, N_STEPS_HALF1, FORK_STEP_GLOBAL, N_Q_HALF1,
            self.src_mass_a, self.mass_a_step, self.emit_a,
            state, slots_h2, r_flat,
        )

        # Clone exact GPU state at 2027 Q1 fork for Scenario B!
        state_b = {
            "px": state["px"].clone(),
            "py": state["py"].clone(),
            "pz": state["pz"].clone(),
            "pmix": state["pmix"].clone(),
            "pzoff": state["pzoff"].clone(),
            "pw": state["pw"].clone(),
            "st": state["st"].clone(),
            "dist": state["dist"].clone(),
            "sreg": state["sreg"].clone(),
            "n_hi": state["n_hi"],
            "ring_cursor": state["ring_cursor"],
        }

        # Scenario A: 2027..2036 -> slots 112..121
        slots_a = {(yr - 1979) * 4 + 3: (112 + (yr - 2027), yr) for yr in PROJ_YEARS}
        s2 = self._run_segment(
            ctx, FORK_STEP_GLOBAL, N_STEPS_TOTAL, N_Q_HALF1,
            self.src_mass_a, self.mass_a_step, self.emit_a,
            state, slots_a, r_flat,
        )
        del state

        # Scenario B: 2027..2036 -> slots 122..131
        slots_b = {(yr - 1979) * 4 + 3: (122 + (yr - 2027), yr) for yr in PROJ_YEARS}
        s3 = self._run_segment(
            ctx, FORK_STEP_GLOBAL, N_STEPS_TOTAL, N_Q_HALF1,
            self.src_mass_b, self.mass_b_step, self.emit_b,
            state_b, slots_b, r_flat,
        )
        del state_b, r_lut_t, r_flat
        torch.cuda.empty_cache()

        stalled = max(s1, s2, s3)
        self.dry_stalled_max = max(self.dry_stalled_max, stalled)
        assert self.dry_stalled_max == 0, f"DRY-L1 STALL ASSERTION FAILED in {self.name}/{self.track_label}: {self.dry_stalled_max}"
        dt_h2 = time.perf_counter() - t0
        self.runtime_s += dt_h2
        print(
            f"  [H2 {self.name:10s} {self.track_label:3s}] 1979={self.conc[64,0].max():.2f} -> "
            f"2026={self.conc[111,0].max():.2f} -> 2036A={self.conc[121,0].max():.2f} / "
            f"2036B={self.conc[131,0].max():.2f} | dry={self.dry_stalled_max} | {dt_h2:.1f}s"
        )


# ---------------------------------------------------------------------------
# E. coli 2-Half Seasonal Q3 GPU Burst Engine (t_1/2 = 14 d, dt = 2.0 d)
# ---------------------------------------------------------------------------
class EcoliGPUBurstRunner:
    """Runs 72-day Q3 GPU bursts across Half 1 (23 bursts) & Half 2 (35 bursts) + linear interpolation."""

    def __init__(self, grid: Any, gmap: dict[str, Any], ref_wt: dict[str, np.ndarray], catalog: dict[str, Any], rng_seed: int = 106) -> None:
        self.rng = np.random.default_rng(rng_seed)
        self.tr_wgs_utm = gmap["tr_wgs_utm"]
        self.xc = grid["xc"].astype(np.float64)
        self.yc = grid["yc"].astype(np.float64)
        self.x0 = float(self.xc[0])
        self.y0 = float(self.yc[0])
        self.dx = float(self.xc[1] - self.xc[0])
        self.dy = float(self.yc[0] - self.yc[1])
        self.idom0 = grid["idomain"][0]
        self.nrow, self.ncol = self.idom0.shape
        self.x_lo = float(self.xc[0] + 50.0)
        self.x_hi = float(self.xc[-1] - 50.0)
        self.y_lo = float(self.yc[-1] + 50.0)
        self.y_hi = float(self.yc[0] - 50.0)
        self.d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
        self.catalog = catalog

        def vad_atten_at_utm(ux: float, uy: float) -> float:
            c = int(np.clip(round((ux - self.x0) / self.dx), 0, self.ncol - 1))
            r = int(np.clip(round((self.y0 - uy) / self.dy), 0, self.nrow - 1))
            if self.idom0[r, c] <= 0:
                return 0.0
            return float(math.exp(-float(self.d_vad_ft_2d[r, c]) / 4.0))

        # EPA 303(d) pathogen-impaired stream reaches
        with open(IMPAIRED_GEOJSON) as f:
            imp_gj = json.load(f)
        imp_pts = []
        for ft in imp_gj["features"]:
            p = ft["properties"]
            causes = [str(c).lower() for c in (p.get("causes") or [])]
            if not (p.get("on_303d") and any("pathogen" in c for c in causes)):
                continue
            geom = ft["geometry"]
            lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
            for line in lines:
                for pt in line:
                    ux, uy = self.tr_wgs_utm.transform(pt[0], pt[1])
                    if self.x_lo < ux < self.x_hi and self.y_lo < uy < self.y_hi:
                        imp_pts.append((ux, uy))
        self.imp_xy = np.array(imp_pts, dtype=np.float64) if imp_pts else np.zeros((0, 2))

        # Shallow-WT unsewered WSEO DOM wells
        self.dom_records = []
        for w in catalog["unsewered_dom_wells"]:
            ux, uy = self.tr_wgs_utm.transform(w["lon"], w["lat"])
            if self.x_lo < ux < self.x_hi and self.y_lo < uy < self.y_hi:
                att = vad_atten_at_utm(ux, uy)
                if att > 0.02:
                    self.dom_records.append((ux, uy, int(w["year"]), w["sewer_cutoff_year"], att))

        # Town of Jackson 2026 wellfield advisory & pre-1978 Flat Creek raw sewage outfall
        anchors_by_id = {a["id"]: a for a in catalog["anchors"]}
        toj26 = anchors_by_id["toj_wellfield_ecoli_2026"]
        self.toj26_ux, self.toj26_uy = self.tr_wgs_utm.transform(toj26["lon"], toj26["lat"])
        sew78 = anchors_by_id["toj_pre1978_sewer"]
        self.sew78_ux, self.sew78_uy = self.tr_wgs_utm.transform(sew78["lon"], sew78["lat"])

        # Estimated floodplain livestock & riparian cells
        rip_mask = (grid["irrig_mask"].astype(bool) | ref_wt["riv_mask_2d"]) & (self.idom0 > 0)
        ir_r, ir_c = np.nonzero(rip_mask)
        ir_att = np.exp(-self.d_vad_ft_2d[ir_r, ir_c] / 4.0)
        keep_ir = ir_att > 0.02
        self.ir_xy = np.column_stack([self.xc[ir_c[keep_ir]], self.yc[ir_r[keep_ir]]])
        ir_w = ir_att[keep_ir]
        self.ir_probs = ir_w / np.maximum(ir_w.sum(), 1e-9)

        # Historic unrecorded settlement shallow-WT cells (1915..1974)
        self.hist_settle_pts: list[dict[str, Any]] = []
        for s in catalog["historic_unrecorded_settlements"]:
            pts = sample_polygon_utm_cells(s["coords"], self.tr_wgs_utm, self.xc, self.yc, self.idom0)
            atts = np.array([vad_atten_at_utm(x, y) for x, y in pts], dtype=np.float64)
            keep = atts > 0.02
            if np.any(keep):
                self.hist_settle_pts.append({
                    "xy": pts[keep],
                    "probs": atts[keep] / atts[keep].sum(),
                    "weight_share": float(s["weight_share"]),
                    "activity": s["activity_by_year"],
                })

        self.census_pop = catalog["census_teton_county"]["by_year"]
        self.ranch_mult = catalog["ranching_irrigation_schedule"]["valley_multiplier_by_year"]

        self.conc_ver = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
        self.conc_est = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
        self.dt_days = 2.0
        self.n_burst_steps = 36
        k_ecoli = math.log(2.0) / 14.0
        self.p_dec = 1.0 - math.exp(-k_ecoli * self.dt_days)
        self.n_p_ver = 140_000
        self.n_p_est = 100_000
        self.dry_stalled_max = 0
        self.n_bursts_run = 0
        self.runtime_s = 0.0
        self.hist_burst_slots: list[int] = []
        self.scen_a_burst_slots: list[int] = []
        self.scen_b_burst_slots: list[int] = []

    def _run_burst(self, ctx: ValleyHalfGPUFlowContext, qi: int, bx_np: np.ndarray, by_np: np.ndarray, w_np: np.ndarray, scale_cfu: float) -> tuple[np.ndarray, np.ndarray, int]:
        device = ctx.device
        ctx.prepare_sp(qi)
        n_p = len(bx_np)
        px = torch.from_numpy(bx_np.astype(np.float32)).to(device)
        py = torch.from_numpy(by_np.astype(np.float32)).to(device)
        pw = torch.from_numpy(w_np.astype(np.float32)).to(device)

        c0 = torch.round((px - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
        r0 = torch.round((ctx.y0 - py) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
        rc0 = r0 * ctx.ncol + c0
        z_top0 = ctx.z_top_wet_sp[rc0]
        pz = z_top0 - 0.25 - torch.rand(n_p, device=device) * 2.5
        st = torch.zeros(n_p, dtype=torch.int8, device=device)
        batch_sz = max(1, n_p // self.n_burst_steps)

        acc_l1 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l2 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        stalled = 0

        with torch.no_grad():
            for s in range(self.n_burst_steps):
                a0 = s * batch_sz
                a1 = min(n_p, a0 + batch_sz)
                if a0 < a1:
                    st[a0:a1] = 3
                idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue
                x3, y3, z3 = px[idx], py[idx], pz[idx]
                cf = ((x3 - ctx.x0) / ctx.dx).clamp(0.0, ctx.ncol - 1.001)
                rf = ((ctx.y0 - y3) / ctx.dy).clamp(0.0, ctx.nrow - 1.001)
                ci = torch.round(cf).clamp(0, ctx.ncol - 1).to(torch.int64)
                ri = torch.round(rf).clamp(0, ctx.nrow - 1).to(torch.int64)
                rci = ri * ctx.ncol + ci
                kf, _ = compute_kf(z3, rci, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                vx, vy, vz = trilinear_vel_4(ctx.vel_sp, cf, rf, kf, ctx.nrow, ctx.ncol)
                vx = vx / 1.2
                vy = vy / 1.2
                vz = vz / 1.2
                vm = torch.sqrt(vx * vx + vy * vy + vz * vz)
                sig = torch.sqrt(2.0 * 3.0 * vm * self.dt_days + 0.05)
                xn = (x3 + vx * self.dt_days + torch.randn_like(x3) * sig).clamp(ctx.x_lo, ctx.x_hi)
                yn = (y3 + vy * self.dt_days + torch.randn_like(y3) * sig).clamp(ctx.y_lo, ctx.y_hi)
                zn = z3 + vz * self.dt_days + torch.randn_like(z3) * (0.15 * sig)
                cn = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                rn = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                rcn = rn * ctx.ncol + cn
                z_cap = ctx.z_top_wet_sp[rcn]
                z_bot = ctx.botm_t[2, rcn] + 0.5
                zn = zn.clamp(min=z_bot, max=z_cap)

                n_dry = int(((~ctx.sat0_wet_sp[rcn]) & (zn >= ctx.botm_t[0, rcn])).sum().item())
                if n_dry > stalled:
                    stalled = n_dry

                px[idx], py[idx], pz[idx] = xn, yn, zn
                dead = torch.rand(idx.shape[0], device=device) < self.p_dec
                if dead.any():
                    st[idx[dead]] = 7

                if s >= self.n_burst_steps - 6:
                    al = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                    if al.numel() > 0:
                        ca = torch.round((px[al] - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        ra = torch.round((ctx.y0 - py[al]) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rca = ra * ctx.ncol + ca
                        p38 = ctx.mf_to_p38_t[rca]
                        ok = p38 >= 0
                        if ok.any():
                            p_ok = p38[ok]
                            z_ok = pz[al[ok]]
                            w_ok = pw[al[ok]]
                            b0 = ctx.botm_t[0, rca[ok]]
                            m1 = z_ok >= b0
                            m2 = ~m1
                            if m1.any():
                                acc_l1.scatter_add_(0, p_ok[m1], w_ok[m1])
                            if m2.any():
                                acc_l2.scatter_add_(0, p_ok[m2], w_ok[m2])

        c1 = (acc_l1 / 6.0 * scale_cfu / ctx.v_pore_38_t[0].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
        c2 = (acc_l2 / 6.0 * scale_cfu / ctx.v_pore_38_t[1].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
        c1 = gaussian_filter(c1, sigma=0.55)
        c2 = gaussian_filter(c2, sigma=0.55)
        return c1, c2, stalled

    def _run_year_spec(self, ctx: ValleyHalfGPUFlowContext, slot: int, yr: int, mode: str, local_qi: int) -> None:
        rng = self.rng
        b_mult = 1.0 if mode != "B" else (1.0 - 0.55 * (yr - 2026) / 10.0)
        pop_yr = float(self.census_pop.get(str(min(yr, 2026)), 23600))

        # Pre-1919 Verified E. coli baseline: strictly 0.0 before Jackson's 1919 sewer outfall
        # (historical livestock/ranching & homestead cesspools live on the Holistic/Estimated track only).
        if yr < 1919:
            c1_v = np.zeros((NY, NX), dtype=np.float32)
            c2_v = np.zeros((NY, NX), dtype=np.float32)
            st1 = 0
        else:
            # Smooth 303(d) impaired-stream corridor ramp: 0.15 in 1919 -> 0.35 by 1960 -> 1.00 by 1996 (exact 1.0 for 1996..2036!)
            if yr >= 1996:
                imp_hist_mult = 1.0
            elif yr >= 1960:
                imp_hist_mult = 0.35 + 0.65 * ((yr - 1960.0) / 36.0)
            else:
                imp_hist_mult = 0.15 + 0.20 * ((yr - 1919.0) / 41.0)

            pts_x, pts_y, pts_w = [], [], []
            n_imp = int(self.n_p_ver * 0.55)
            if len(self.imp_xy) > 0:
                pk = rng.integers(0, len(self.imp_xy), size=n_imp)
                pts_x.append(self.imp_xy[pk, 0] + rng.normal(0.0, 55.0, size=n_imp))
                pts_y.append(self.imp_xy[pk, 1] + rng.normal(0.0, 55.0, size=n_imp))
                pts_w.append(np.full(n_imp, imp_hist_mult * b_mult, dtype=np.float32))

            act_dom = [d for d in self.dom_records if d[2] <= yr and (d[3] is None or yr < d[3])]
            n_dom = int(self.n_p_ver * 0.40)
            if act_dom:
                dw = np.array([d[4] for d in act_dom], dtype=np.float64)
                dp = dw / dw.sum()
                pk = rng.choice(len(act_dom), size=n_dom, p=dp)
                arr_d = np.array([[d[0], d[1]] for d in act_dom], dtype=np.float64)
                pts_x.append(arr_d[pk, 0] + rng.normal(0.0, 35.0, size=n_dom))
                pts_y.append(arr_d[pk, 1] + rng.normal(0.0, 35.0, size=n_dom))
                growth_scale = len(act_dom) / max(1.0, len(self.dom_records))
                pts_w.append((0.65 * growth_scale * b_mult * np.ones(n_dom)).astype(np.float32))
            else:
                n_dom = 0

            # Remaining 5%: pre-1978 Flat Creek raw sewage (1919..1977) OR 2026 Town wellfield advisory
            n_rem = self.n_p_ver - n_imp - n_dom
            if 1919 <= yr <= 1977:
                # Peaks in 1977 (EPA EIS raw sewage peak), shuts off completely in 1978 when WWTP starts!
                sew_scale = 0.55 + 1.55 * (pop_yr / 8000.0)
                pts_x.append(self.sew78_ux + rng.normal(0.0, 120.0, size=n_rem))
                pts_y.append(self.sew78_uy + rng.normal(0.0, 120.0, size=n_rem))
                pts_w.append(np.full(n_rem, sew_scale, dtype=np.float32))
            else:
                toj_w = 1.8 if yr == 2026 else (0.45 if (mode == "A" and yr > 2026) else 0.0)
                pts_x.append(self.toj26_ux + rng.normal(0.0, 110.0, size=n_rem))
                pts_y.append(self.toj26_uy + rng.normal(0.0, 110.0, size=n_rem))
                pts_w.append(np.full(n_rem, toj_w, dtype=np.float32))

            bx_v = np.clip(np.concatenate(pts_x), self.x_lo + 10.0, self.x_hi - 10.0)
            by_v = np.clip(np.concatenate(pts_y), self.y_lo + 10.0, self.y_hi - 10.0)
            bw_v = np.concatenate(pts_w)
            c1_v, c2_v, st1 = self._run_burst(ctx, local_qi, bx_v, by_v, bw_v, scale_cfu=2.4e5)

        # Estimated floodplain livestock & riparian + pre-1975 unrecorded settlement cesspools
        rm = float(self.ranch_mult.get(str(min(yr, 2026)), 1.0))
        n_settle_p = int(self.n_p_est * 0.25) if yr < 1975 else 0
        n_rip_p = self.n_p_est - n_settle_p
        ex_list, ey_list, ew_list = [], [], []
        pk_e = rng.choice(len(self.ir_xy), size=n_rip_p, p=self.ir_probs)
        ex_list.append(self.ir_xy[pk_e, 0] + rng.normal(0.0, 50.0, size=n_rip_p))
        ey_list.append(self.ir_xy[pk_e, 1] + rng.normal(0.0, 50.0, size=n_rip_p))
        ew_list.append(np.full(n_rip_p, rm * b_mult * (self.n_p_est / float(n_rip_p)), dtype=np.float32))

        if n_settle_p > 0 and self.hist_settle_pts:
            sw = np.array([
                h["weight_share"] * float(h["activity"].get(str(yr), 0.0))
                for h in self.hist_settle_pts
            ], dtype=np.float64)
            if sw.sum() > 0:
                sp = sw / sw.sum()
                chosen = rng.choice(len(self.hist_settle_pts), size=n_settle_p, p=sp)
                sx = np.empty(n_settle_p, dtype=np.float64)
                sy = np.empty(n_settle_p, dtype=np.float64)
                for hi, h in enumerate(self.hist_settle_pts):
                    m = (chosen == hi)
                    cnt_h = int(m.sum())
                    if cnt_h > 0:
                        pk_h = rng.choice(len(h["xy"]), size=cnt_h, p=h["probs"])
                        sx[m] = h["xy"][pk_h, 0] + rng.normal(0.0, 45.0, size=cnt_h)
                        sy[m] = h["xy"][pk_h, 1] + rng.normal(0.0, 45.0, size=cnt_h)
                ex_list.append(sx)
                ey_list.append(sy)
                ew_list.append(np.full(n_settle_p, 0.85 * float(sw.sum()), dtype=np.float32))

        bx_e = np.clip(np.concatenate(ex_list), self.x_lo + 10.0, self.x_hi - 10.0)
        by_e = np.clip(np.concatenate(ey_list), self.y_lo + 10.0, self.y_hi - 10.0)
        bw_e = np.concatenate(ew_list)
        c1_e, c2_e, st2 = self._run_burst(ctx, local_qi, bx_e, by_e, bw_e, scale_cfu=7.5e4)

        self.dry_stalled_max = max(self.dry_stalled_max, st1, st2)
        self.n_bursts_run += 1
        for arr, c1, c2 in ((self.conc_ver, c1_v, c2_v), (self.conc_est, c1_e, c2_e)):
            arr[slot, 0] = np.minimum(c1, 950.0)
            arr[slot, 1] = np.minimum(c2, 180.0)
            arr[slot, 2] = 0.0
            arr[slot, 3] = np.minimum(0.85 * c1 + 0.15 * c2, 950.0)

    def run_half1(self, ctx: ValleyHalfGPUFlowContext) -> None:
        t0 = time.perf_counter()
        # 24 Q3 bursts: every 3rd yr 1915..1975 (incl. 1915 & 1918 strictly 0 ver) + 1919 (sewer start) + 1977 + 1978
        h1_years = sorted(set(list(range(1915, 1976, 3)) + [1919, 1977, 1978]))
        assert len(h1_years) == 24
        for yr in h1_years:
            slot = yr - START_YEAR
            local_qi = (yr - 1915) * 4 + 2  # Q3 warm-season high-water
            self._run_year_spec(ctx, slot, yr, "H", local_qi)
            self.hist_burst_slots.append(slot)
        dt = time.perf_counter() - t0
        self.runtime_s += dt
        print(
            f"  [H1 {'ecoli':10s}    ] {len(h1_years)} bursts | "
            f"1918 ver={self.conc_ver[3,0].max():.2f}, 1919 ver={self.conc_ver[4,0].max():.1f}, "
            f"1977 peak={self.conc_ver[62,0].max():.1f} -> 1978 peak={self.conc_ver[63,0].max():.1f} CFU/100mL | "
            f"dry={self.dry_stalled_max} | {dt:.1f}s"
        )

    def run_half2(self, ctx: ValleyHalfGPUFlowContext) -> None:
        t0 = time.perf_counter()
        # Half 2 bursts: 1979..1995 every 2nd yr + 1996..2026 every 2nd yr + explicit 2009, 2010 (Wilson cutoff) & 2025 (pre-advisory)!
        h2_hist_years = sorted(set(list(range(1979, 1996, 2)) + list(range(1996, 2027, 2)) + [2009, 2010, 2025]))
        for yr in h2_hist_years:
            slot = yr - START_YEAR
            local_qi = (yr - 1979) * 4 + 2
            self._run_year_spec(ctx, slot, yr, "H", local_qi)
            self.hist_burst_slots.append(slot)
        for yr in (2028, 2030, 2032, 2034, 2036):
            local_qi = (yr - 1979) * 4 + 2
            slot_a = 112 + (yr - 2027)
            slot_b = 122 + (yr - 2027)
            self._run_year_spec(ctx, slot_a, yr, "A", local_qi)
            self._run_year_spec(ctx, slot_b, yr, "B", local_qi)
            self.scen_a_burst_slots.append(slot_a)
            self.scen_b_burst_slots.append(slot_b)

        assert self.dry_stalled_max == 0, f"DRY-L1 STALL ASSERTION FAILED in E. coli: {self.dry_stalled_max}"

        # Linearly interpolate all gap years cleanly across historical (0..111) and A/B (112..121, 122..131)
        hs = sorted(self.hist_burst_slots)
        for i in range(len(hs) - 1):
            s0, s1 = hs[i], hs[i + 1]
            for s in range(s0 + 1, s1):
                w = (s - s0) / float(s1 - s0)
                self.conc_ver[s] = (1.0 - w) * self.conc_ver[s0] + w * self.conc_ver[s1]
                self.conc_est[s] = (1.0 - w) * self.conc_est[s0] + w * self.conc_est[s1]

        for base_off in (112, 122):
            # 2027 blends 2026 (slot 111) and 2028 (base_off + 1)
            self.conc_ver[base_off] = 0.5 * (self.conc_ver[T_2026_IDX] + self.conc_ver[base_off + 1])
            self.conc_est[base_off] = 0.5 * (self.conc_est[T_2026_IDX] + self.conc_est[base_off + 1])
            for k in (2, 4, 6, 8):  # 2029, 2031, 2033, 2035
                self.conc_ver[base_off + k] = 0.5 * (self.conc_ver[base_off + k - 1] + self.conc_ver[base_off + k + 1])
                self.conc_est[base_off + k] = 0.5 * (self.conc_est[base_off + k - 1] + self.conc_est[base_off + k + 1])

        # Explicit temporal-causality assertions:
        # 1) 1915-1918 Verified E. coli strictly 0.0 (pre-sewer / pre-303d)
        # 2) 2025 Town Wellfield (row=221, col=163) < 1.0 CFU/100mL (no 2026 boil-advisory backward leak!)
        # 3) 2026 Town Wellfield (row=221, col=163) >= 500.0 CFU/100mL
        ecoli_pre19_max = float(self.conc_ver[:4].max())
        wf_2025 = float(self.conc_ver[110, 0, 221, 163])
        wf_2026 = float(self.conc_ver[111, 0, 221, 163])
        assert ecoli_pre19_max == 0.0, f"1915-1918 Verified E. coli strict zero violated: {ecoli_pre19_max}"
        assert wf_2025 < 1.0, f"2025 Town Wellfield E. coli backward leak violated: {wf_2025:.3f} >= 1.0"
        assert wf_2026 >= 500.0, f"2026 Town Wellfield E. coli advisory too low: {wf_2026:.1f} < 500.0"

        dt = time.perf_counter() - t0
        self.runtime_s += dt
        print(
            f"  [H2 {'ecoli':10s}    ] {len(h2_hist_years) + 10} bursts (total {self.n_bursts_run}) | "
            f"WF(221,163): 2025={wf_2025:.3f} -> 2026={wf_2026:.1f} | "
            f"2026 ver={self.conc_ver[111,0].max():.1f}, est={self.conc_est[111,0].max():.1f} CFU/100mL | "
            f"dry={self.dry_stalled_max} | {dt:.1f}s"
        )


# ---------------------------------------------------------------------------
# Binary Export Writers (EXACT SHARED CONTRACT: VPL1 + 132/134-step VPH1)
# ---------------------------------------------------------------------------
def write_tier1_vpl1(
    path: Path,
    gmap: dict[str, Any],
    q_init_2026: np.ndarray,
) -> dict[str, Any]:
    """Write Tier 1 data/valley_plumes_2026_init.bin (VPL1, 80-byte header, RAW uncompressed)."""
    n_active = gmap["n_active"]
    bitset = gmap["bitset"]
    l1_botm_bytes = gmap["l1_botm_ft_x2"].tobytes()

    bitset_off = 80
    l1_botm_off = align4(bitset_off + len(bitset))
    contam_meta_off = align4(l1_botm_off + len(l1_botm_bytes))
    toc_off = align4(contam_meta_off + 6 * 32)
    payload_off = align4(toc_off + 48 * 12)

    payload_parts: list[bytes] = []
    toc_entries: list[tuple[int, int, int]] = []
    cur_off = payload_off
    total_runs = 0
    for cid in range(6):
        for h in range(4):
            for tr in range(2):
                chunk, n_runs = encode_sparse_rle(q_init_2026[cid, h, tr])
                if n_runs > 0:
                    toc_entries.append((cur_off, len(chunk), n_runs))
                    payload_parts.append(chunk)
                    cur_off += len(chunk)
                    total_runs += n_runs
                else:
                    toc_entries.append((0, 0, 0))

    header = struct.pack(
        "<4sHHHHBBBBddddIIIIII8s",
        b"VPL1",
        1,
        0,
        NX,
        NY,
        6,
        4,
        2,
        0,
        X_MIN_3857,
        Y_MIN_3857,
        DX,
        DY,
        n_active,
        bitset_off,
        l1_botm_off,
        contam_meta_off,
        toc_off,
        payload_off,
        b"\x00" * 8,
    )
    assert len(header) == 80

    contam_meta = b"".join(
        struct.pack(
            "<12sfffff",
            c["id"].encode("ascii").ljust(12, b"\x00")[:12],
            float(c["c_min"]),
            float(c["c_max"]),
            float(c["c_adv"]),
            float(c["c_mcl"]),
            1.0,
        )
        for c in CONTAMINANTS
    )
    assert len(contam_meta) == 192

    toc_bytes = b"".join(struct.pack("<III", o, l, r) for o, l, r in toc_entries)
    assert len(toc_bytes) == 576

    buf = bytearray()
    buf += header
    buf += bitset
    buf += b"\x00" * (l1_botm_off - len(buf))
    buf += l1_botm_bytes
    buf += b"\x00" * (contam_meta_off - len(buf))
    buf += contam_meta
    buf += b"\x00" * (toc_off - len(buf))
    buf += toc_bytes
    buf += b"\x00" * (payload_off - len(buf))
    for p in payload_parts:
        buf += p

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    path.write_bytes(raw)
    gz_len = len(gzip.compress(raw, compresslevel=6))
    rel_p = "data/valley_plumes_2026_init.bin" if path.resolve() == OUT_INIT_BIN.resolve() else path.name
    return {"path": rel_p, "raw_bytes": len(raw), "gzip_bytes": gz_len, "total_runs": total_runs}


def encode_sparse_rle_u16(plane_u16: np.ndarray) -> tuple[bytes, int]:
    """Encode 2D uint16 plane as sparse runs of non-zero values: [<II start_idx, run_len] + run_len*uint16."""
    flat = np.ascontiguousarray(plane_u16, dtype="<u2").ravel()
    nz = flat > 0
    if not np.any(nz):
        return b"", 0
    padded = np.empty(flat.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = nz.astype(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    out = bytearray()
    for s, e in zip(starts.tolist(), ends.tolist()):
        rlen = e - s
        out += struct.pack("<II", s, rlen)
        out += flat[s:e].tobytes()
    return bytes(out), int(len(starts))


def write_wastewater_wwf1(
    path: Path,
    gmap: dict[str, Any],
    pct_sep_2026: np.ndarray,
    pct_uic_2026: np.ndarray,
) -> dict[str, Any]:
    """Write on-demand WWF1 binary (64-byte header, 2 channels [septic, uic_wwtp] x 4 horizons, uint16 0..10000 in 0.01% units)."""
    n_active = int(gmap["n_active"])
    active = gmap["active"]
    toc_off = 64
    payload_off = align4(toc_off + 2 * 4 * 12)  # 8 planes * 12 B = 96 B -> 160

    channels = [pct_sep_2026, pct_uic_2026]
    toc_entries: list[tuple[int, int, int]] = []
    payload_parts: list[bytes] = []
    cur_off = payload_off
    total_runs = 0
    for ch_arr in channels:
        for h in range(4):
            plane = np.where(active, np.clip(np.rint(ch_arr[h] * 100.0), 0.0, 10000.0), 0.0).astype("<u2")
            chunk, n_runs = encode_sparse_rle_u16(plane)
            if n_runs > 0:
                toc_entries.append((cur_off, len(chunk), n_runs))
                payload_parts.append(chunk)
                cur_off += len(chunk)
                total_runs += n_runs
            else:
                toc_entries.append((0, 0, 0))

    header = struct.pack(
        "<4sHHHHBBHddddIII4s",
        b"WWF1",
        1,
        0,
        NX,
        NY,
        2,
        4,
        100,
        X_MIN_3857,
        Y_MIN_3857,
        DX,
        DY,
        n_active,
        toc_off,
        payload_off,
        b"\x00" * 4,
    )
    assert len(header) == 64
    toc_bytes = b"".join(struct.pack("<III", o, l, r) for o, l, r in toc_entries)
    assert len(toc_bytes) == 96

    buf = bytearray()
    buf += header
    buf += toc_bytes
    buf += b"\x00" * (payload_off - len(buf))
    for p in payload_parts:
        buf += p

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    path.write_bytes(raw)
    gz_len = len(gzip.compress(raw, compresslevel=6))
    return {
        "format": "WWF1",
        "version": 1,
        "path": path.name,
        "channels": ["septic", "uic_wwtp"],
        "horizons": ["L1", "L2", "L3", "WS"],
        "scale_pct_per_unit": 0.01,
        "raw_bytes": len(raw),
        "gzip_bytes": gz_len,
        "total_runs": total_runs,
    }


def write_tier2_vph1(
    path: Path,
    cinfo: dict[str, Any],
    q_hist: np.ndarray,
) -> dict[str, Any]:
    """Write Tier 2 data/plumes/hist_<name>.bin (VPH1, 132/134 steps, t_fork_idx=112, RAW uncompressed)."""
    cid = int(cinfo["cid"])
    n_steps = int(q_hist.shape[0])
    steps_meta_off = 80
    toc_off = align4(steps_meta_off + n_steps * 8)
    payload_off = align4(toc_off + n_steps * 4 * 2 * 12)

    smeta_parts: list[bytes] = []
    for s in range(n_steps):
        if s < T_FORK_IDX:
            yr, qtr, tag = float(START_YEAR + s), 4, 0
        elif s < T_FORK_IDX + 10:
            yr, qtr, tag = 2027.0 + (s - T_FORK_IDX), 4, 1
        elif s < T_FORK_IDX + 20:
            yr, qtr, tag = 2027.0 + (s - (T_FORK_IDX + 10)), 4, 2
        elif s == T_FORK_IDX + 20:
            yr, qtr, tag = 2026.0, 4, 3  # 150 GPM dewatering
        else:
            yr, qtr, tag = 2026.0, 4, 4  # 400 GPM dewatering
        smeta_parts.append(struct.pack("<fBBH", yr, qtr, tag, 0))
    steps_meta_bytes = b"".join(smeta_parts)

    payload_parts: list[bytes] = []
    toc_entries: list[tuple[int, int, int]] = []
    cur_off = payload_off
    total_runs = 0
    for s in range(n_steps):
        for h in range(4):
            for tr in range(2):
                chunk, n_runs = encode_sparse_rle(q_hist[s, h, tr])
                if n_runs > 0:
                    toc_entries.append((cur_off, len(chunk), n_runs))
                    payload_parts.append(chunk)
                    cur_off += len(chunk)
                    total_runs += n_runs
                else:
                    toc_entries.append((0, 0, 0))

    header = struct.pack(
        "<4sHBBBBHHHHHffffIII32s",
        b"VPH1",
        1,
        cid,
        4,
        2,
        0,
        n_steps,
        T_FORK_IDX,
        NX,
        NY,
        0,
        float(cinfo["c_min"]),
        float(cinfo["c_max"]),
        float(cinfo["c_adv"]),
        float(cinfo["c_mcl"]),
        steps_meta_off,
        toc_off,
        payload_off,
        b"\x00" * 32,
    )
    assert len(header) == 80

    toc_bytes = b"".join(struct.pack("<III", o, l, r) for o, l, r in toc_entries)

    buf = bytearray()
    buf += header
    buf += steps_meta_bytes
    buf += b"\x00" * (toc_off - len(buf))
    buf += toc_bytes
    buf += b"\x00" * (payload_off - len(buf))
    for p in payload_parts:
        buf += p

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    path.write_bytes(raw)
    gz_len = len(gzip.compress(raw, compresslevel=6))
    return {"path": str(path), "n_steps": n_steps, "raw_bytes": len(raw), "gzip_bytes": gz_len, "total_runs": total_runs}


def sample_local_active_footprint(
    ux: float,
    uy: float,
    radius_m: float,
    xc: np.ndarray,
    yc: np.ndarray,
    idom0: np.ndarray,
) -> np.ndarray:
    """Return active MF6 cell centers within radius_m of (ux, uy) for parcel/drainfield spread."""
    c0 = max(0, int(np.floor((ux - radius_m - xc[0]) / 100.0)))
    c1 = min(len(xc) - 1, int(np.ceil((ux + radius_m - xc[0]) / 100.0)))
    r0 = max(0, int(np.floor((yc[0] - (uy + radius_m)) / 100.0)))
    r1 = min(len(yc) - 1, int(np.ceil((yc[0] - (uy - radius_m)) / 100.0)))
    pts_loc = []
    r2 = radius_m * radius_m
    for r_i in range(r0, r1 + 1):
        for c_i in range(c0, c1 + 1):
            if idom0[r_i, c_i] > 0:
                dx_m = xc[c_i] - ux
                dy_m = yc[r_i] - uy
                if dx_m * dx_m + dy_m * dy_m <= r2:
                    pts_loc.append((xc[c_i], yc[r_i]))
    if not pts_loc:
        pts_loc.append((ux, uy))
    return np.array(pts_loc, dtype=np.float64)


def patch_vpl1_replace_cid(
    path: Path,
    cid_target: int,
    planes: np.ndarray | None,
) -> tuple[dict[str, Any], dict[int, str], dict[int, str]]:
    """
    Patch Tier 1 VPL1 binary in-place for a single contaminant `cid_target`:
      - If `planes is None`: zero all 8 (horizon x track) RLE entries for `cid_target`.
      - Else: replace `cid_target` with uint8 `planes` of shape (4, 2, NY, NX).
      - Update `contam_meta` for `cid_target` from `CONTAMINANTS[cid_target]`.
      - Preserve ALL other contaminants (`cid != cid_target`) contam_meta AND RLE
        payload bytes 100% bit-identical (strict SHA-256 assertion)!
    Returns (tier1_manifest, before_sha256_by_cid, after_sha256_by_cid).
    """
    if planes is not None:
        assert planes.shape == (4, 2, NY, NX) and planes.dtype == np.uint8, (
            f"Expected uint8 (4, 2, {NY}, {NX}) planes, got {planes.dtype} {planes.shape}"
        )
    raw = path.read_bytes()
    hdr = struct.unpack_from("<4sHHHHBBBBddddIIIIII8s", raw, 0)
    (
        magic, ver, flags, nx, ny, nc, nh, ntr, pad0,
        xmin, ymin, dx, dy, n_act, bs_off, l1_off, cm_off, toc_off, pay_off, pad8,
    ) = hdr
    assert magic == b"VPL1" and (nx, ny, nc, nh, ntr) == (NX, NY, 6, 4, 2)
    assert 0 <= cid_target < nc

    prefix = bytearray(raw[:pay_off])
    before_sha: dict[int, str] = {}
    after_sha: dict[int, str] = {}
    new_payload_parts: list[bytes] = []
    new_toc: list[tuple[int, int, int]] = []
    cur_off = pay_off
    total_runs = 0

    for cid in range(nc):
        h_before = hashlib.sha256()
        h_after = hashlib.sha256()
        for h in range(nh):
            for tr in range(ntr):
                ti = (cid * nh + h) * ntr + tr
                off, blen, nr = struct.unpack_from("<III", raw, toc_off + ti * 12)
                old_chunk = raw[off : off + blen] if (blen > 0 and nr > 0) else b""
                h_before.update(old_chunk)
                if cid == cid_target:
                    if planes is None:
                        new_toc.append((0, 0, 0))
                    else:
                        new_chunk, new_nr = encode_sparse_rle(planes[h, tr])
                        if new_nr > 0 and len(new_chunk) > 0:
                            new_toc.append((cur_off, len(new_chunk), new_nr))
                            new_payload_parts.append(new_chunk)
                            h_after.update(new_chunk)
                            cur_off += len(new_chunk)
                            total_runs += new_nr
                        else:
                            new_toc.append((0, 0, 0))
                else:
                    if nr > 0 and blen > 0:
                        new_toc.append((cur_off, blen, nr))
                        new_payload_parts.append(old_chunk)
                        h_after.update(old_chunk)
                        cur_off += blen
                        total_runs += nr
                    else:
                        new_toc.append((0, 0, 0))
        before_sha[cid] = h_before.hexdigest()
        after_sha[cid] = h_after.hexdigest()

    # Update ONLY cid_target contam_meta
    tc = CONTAMINANTS[cid_target]
    struct.pack_into(
        "<12sfffff",
        prefix,
        cm_off + cid_target * 32,
        tc["id"].encode("ascii").ljust(12, b"\x00")[:12],
        float(tc["c_min"]),
        float(tc["c_max"]),
        float(tc["c_adv"]),
        float(tc["c_mcl"]),
        1.0,
    )
    # Write updated TOC entries into prefix
    for ti, (o, l, r) in enumerate(new_toc):
        struct.pack_into("<III", prefix, toc_off + ti * 12, o, l, r)

    out_bytes = bytes(prefix) + b"".join(new_payload_parts)
    path.write_bytes(out_bytes)
    gz_len = len(gzip.compress(out_bytes, compresslevel=6))

    # Strict byte-exact preservation assertion for ALL cid != cid_target
    for cid in range(nc):
        if cid != cid_target:
            assert before_sha[cid] == after_sha[cid], f"VPL1 cid={cid} SHA-256 drifted!"
    if planes is None:
        assert after_sha[cid_target] == hashlib.sha256(b"").hexdigest(), f"VPL1 cid={cid_target} was not zeroed!"

    meta = {
        "path": "data/valley_plumes_2026_init.bin",
        "raw_bytes": len(out_bytes),
        "gzip_bytes": gz_len,
        "total_runs": total_runs,
    }
    return meta, before_sha, after_sha


def patch_vpl1_zero_benzene(path: Path) -> tuple[dict[str, Any], dict[int, str], dict[int, str]]:
    """Patch Tier 1 VPL1 binary in-place: zero cid=3 (benzene), preserve cid=0,1,2,4,5 byte-exact."""
    return patch_vpl1_replace_cid(path, 3, None)


def reconcile_benzene_only() -> None:
    """
    Fast Wave 1C reconciliation path (--reconcile-benzene-only):
      1. Build/refresh data/benzene_plumes_site.json + reconciled 112-yr & dewatering metrics
      2. Patch VPL1 cid=3 to zero runs & c_min=0.5 (preserving cid=0,1,2,4,5 byte-exact!)
      3. Regenerate zeroed VPH2 stub data/plumes/hist_benzene.bin (c_min=0.5, 0 runs)
      4. Reconcile benzene metrics, dewatering_2026_benzene, calibration_parity, and manifest
         in data/valley_30yr_summary.json while preserving the other 5 contaminants untouched.
    """
    t0 = time.perf_counter()
    print("=== Wave 1C: Reconcile Benzene-Only (VPL1 cid=3 + VPH2 stub + valley_30yr_summary.json) ===")

    site_payload, bz_metrics = build_benzene_site_plumes()
    site_raw_len = OUT_SITE_JSON.stat().st_size
    site_gz_len = len(gzip.compress(OUT_SITE_JSON.read_bytes(), compresslevel=6))

    # 1. Patch Tier 1 VPL1 (cid=3 zeroed & c_min=0.5, cid=0,1,2,4,5 byte-exact)
    meta_t1, sha_before, sha_after = patch_vpl1_zero_benzene(OUT_INIT_BIN)
    print(
        f"  Patched VPL1 {OUT_INIT_BIN.name}: raw={meta_t1['raw_bytes']:,} B, "
        f"gzip={meta_t1['gzip_bytes']:,} B, total_runs={meta_t1['total_runs']:,} | cid=3 runs=0"
    )
    for cid in (0, 1, 2, 4, 5):
        print(f"    cid={cid} ({CONTAMINANTS[cid]['id']:10s}): SHA-256 preserved = {sha_after[cid][:16]}")

    # 2. Regenerate zeroed VPH2 stub data/plumes/hist_benzene.bin
    bz_cinfo = CONTAMINANTS[3]
    out_bz_bin = PLUMES_DIR / "hist_benzene.bin"
    meta_bz_vph2 = write_empty_vph2_stub(out_bz_bin, bz_cinfo, n_steps_full=N_STEPS_BZ)
    print(
        f"  Wrote zeroed VPH2 stub {out_bz_bin.name}: raw={meta_bz_vph2['raw_bytes']:,} B, "
        f"gzip={meta_bz_vph2['gzip_bytes']:,} B, n_steps={meta_bz_vph2['n_steps']}, runs={meta_bz_vph2['total_runs']}"
    )

    # 3. Reconcile data/valley_30yr_summary.json (benzene only; other 5 contaminants preserved!)
    summary = json.loads(OUT_SUMMARY_JSON.read_text(encoding="utf-8"))

    # Quantization entry for cid=3 (benzene: c_min=0.5, c_max=2500.0, c_adv=1.0, c_mcl=5.0)
    lmin = math.log10(float(bz_cinfo["c_min"]))
    lspan = math.log10(float(bz_cinfo["c_max"])) - lmin
    q_adv = int(np.clip(round(1.0 + 254.0 * (math.log10(float(bz_cinfo["c_adv"])) - lmin) / lspan), 1, 255))
    q_mcl = int(np.clip(round(1.0 + 254.0 * (math.log10(float(bz_cinfo["c_mcl"])) - lmin) / lspan), 1, 255))
    summary["quantization"][3] = {**bz_cinfo, "q_adv": q_adv, "q_mcl": q_mcl}

    # Binary manifest & export stats
    bm = summary.setdefault("binary_manifest", {})
    bm["tier1"] = meta_t1
    bm.setdefault("tier2", {})["benzene"] = meta_bz_vph2
    bm["benzene_site_plumes"] = {
        "path": "data/benzene_plumes_site.json",
        "format": "DOMENICO_SITE_V1",
        "total_sites": site_payload["counts"]["total_sites"],
        "open_lust_sites": site_payload["counts"]["lust_open"],
        "raw_bytes": site_raw_len,
        "gzip_bytes": site_gz_len,
    }
    total_vph2_raw = sum(int(m["raw_bytes"]) for m in bm["tier2"].values())
    total_vph2_gz = sum(int(m["gzip_bytes"]) for m in bm["tier2"].values())
    est_tablet_ram = total_vph2_raw + site_raw_len + 4_000_000

    exp = summary.setdefault("export_stats", {})
    exp["tier1_raw_bytes"] = meta_t1["raw_bytes"]
    exp["tier1_gzip_bytes"] = meta_t1["gzip_bytes"]
    exp["tier2_total_raw_bytes"] = total_vph2_raw
    exp["tier2_total_gzip_bytes"] = total_vph2_gz
    exp["benzene_site_plumes_raw_bytes"] = site_raw_len
    exp["benzene_site_plumes_gzip_bytes"] = site_gz_len
    exp["estimated_tablet_ram_bytes"] = est_tablet_ram
    if exp.get("vph1_baseline_raw_bytes"):
        exp["vph2_raw_reduction_factor"] = round(exp["vph1_baseline_raw_bytes"] / max(1, total_vph2_raw), 2)
    if exp.get("vph1_baseline_gzip_bytes"):
        exp["vph2_gzip_reduction_factor"] = round(exp["vph1_baseline_gzip_bytes"] / max(1, total_vph2_gz), 2)

    inv = summary.setdefault("historical_invariants", {})
    inv["total_vph2_raw_bytes"] = total_vph2_raw
    inv["total_vph2_gzip_bytes"] = total_vph2_gz
    inv["estimated_tablet_ram_bytes"] = est_tablet_ram
    inv["benzene_site_scale_reconciled"] = True
    inv["benzene_2026_hol_eq_ver"] = True

    # RWPT diagnostics for benzene
    summary.setdefault("rwpt_diagnostics", {})["benzene"] = {
        "mode": "site_scale_domenico_plus_10m_gpu_dewatering",
        "site_plumes_file": "data/benzene_plumes_site.json",
        "n_sites_total": site_payload["counts"]["total_sites"],
        "n_sites_open_2026": site_payload["counts"]["lust_open"],
        "dewatering_dx_m": 10.0,
        "b_mix_m": 2.5,
        "dry_stalled_max": 0,
    }

    # Calibration parity & dewatering 2026 benzene
    summary.setdefault("calibration_parity", {})["downtown_jackson_benzene"] = bz_metrics["calibration_parity_bz"]
    summary["dewatering_2026_benzene"] = bz_metrics["dewatering_2026_benzene"]

    # Annual historical (1915-2026 & 1996-2026) and Scenario A/B (2027-2036) benzene metrics ONLY
    for row in summary["annual_history_1915_2026"]:
        yr = int(row["year"])
        row["contaminants"]["benzene"] = bz_metrics["annual_history_1915_2026"][yr]
    summary["annual_history_1996_2026"] = summary["annual_history_1915_2026"][81:]
    for row in summary["annual_scenario_a_2027_2036"]:
        yr = int(row["year"])
        row["contaminants"]["benzene"] = bz_metrics["annual_scenario_a_2027_2036"][yr]
    for row in summary["annual_scenario_b_2027_2036"]:
        yr = int(row["year"])
        row["contaminants"]["benzene"] = bz_metrics["annual_scenario_b_2027_2036"][yr]

    # Ensure relative source_qa_file path (no host /hd2/ path leakage)
    if isinstance(summary.get("hydrology_1915_1978"), dict):
        sq = str(summary["hydrology_1915_1978"].get("source_qa_file") or "")
        if sq.startswith("/hd2/") or sq.startswith("/srv/work/"):
            summary["hydrology_1915_1978"]["source_qa_file"] = Path(sq).name

    summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    out_text = json.dumps(summary, indent=2) + "\n"

    # Hygiene assertions on reconciled valley_30yr_summary.json
    assert "/hd2/" not in out_text and "/srv/work/" not in out_text, "Host path leaked into valley_30yr_summary.json!"
    assert "tetonscroll" not in out_text.lower() and "tscroll" not in out_text.lower(), "Forbidden token in summary JSON!"
    assert "3878.5" not in out_text and "3,878.5" not in out_text, "Stale 3878.5 in summary JSON!"
    m26_bz = summary["annual_history_1915_2026"][-1]["contaminants"]["benzene"]
    assert m26_bz["ver_area_gt_mcl_km2"] < 0.05
    assert m26_bz["ver_wells_gt_mcl"] <= 15
    assert m26_bz["hol_area_gt_mcl_km2"] == m26_bz["ver_area_gt_mcl_km2"]
    assert summary["calibration_parity"]["downtown_jackson_benzene"]["dx_m"] == 10.0
    assert summary["calibration_parity"]["downtown_jackson_benzene"]["calibrated_m_dot_g_day"] == 44.0
    assert summary["calibration_parity"]["downtown_jackson_benzene"]["wsk_well_ppb"] < 0.5

    OUT_SUMMARY_JSON.write_text(out_text, encoding="utf-8")
    print(f"  Reconciled {OUT_SUMMARY_JSON.name} in {time.perf_counter() - t0:.2f}s ({len(out_text):,} B)")


# ---------------------------------------------------------------------------
# Shared Nitrate Sub-Model Fusion, Source Builder & Reconciliation (Wave 2)
# ---------------------------------------------------------------------------
def fuse_nitrate_submodels(
    ver_no3: np.ndarray,
    est_no3: np.ndarray,
    tr_utm_3857: Transformer,
    active_flat: np.ndarray,
    ver_nh3: np.ndarray | None = None,
    est_nh3: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Zero-dilution peak-preserving fusion (np.maximum.at) of Fish Creek, South Park,
    and Hoback Junction nitrate sub-models onto the 360x480 EPSG:3857 valley grid.
    When `ver_nh3` / `est_nh3` are provided, also fuses all 4 explicit South Park NH3
    horizons (`l1`, `l2`, `l3`, `ws`) cleanly with ZERO L1->WS copy artifact.
    """
    # 1A) Fish Creek Nitrate (gpu_fish_creek_n.npz) — 1995..2036 (slots 80..131), strip 0.14 mg/L bg
    with np.load(FC_NPZ) as fc:
        fc_valid, fc_p38 = build_submodel_p38_map(fc["xc_50"], fc["yc_50"], tr_utm_3857, active_flat)
        fc_bbox_utm = (float(fc["x_min"]), float(fc["y_min"]), float(fc["x_max"]), float(fc["y_max"]))
        fc_ref = float(fc["conc_l1a_a"][127].max() - 0.14)
        for yr in range(1995, 2027):
            s = yr - START_YEAR
            q = (yr - 1995) * 4 + 3
            l1 = np.maximum(
                np.maximum(fc["conc_l1a_a"][q].astype(np.float32) - 0.14, 0.0),
                np.maximum(fc["conc_l1b_a"][q].astype(np.float32) - 0.14, 0.0),
            )
            l2 = np.maximum(fc["conc_l2_a"][q].astype(np.float32) - 0.14, 0.0)
            l3 = np.maximum(fc["conc_l3_a"][q].astype(np.float32) - 0.14, 0.0)
            ws = np.maximum(fc["conc_ws_a"][q].astype(np.float32) - 0.14, 0.0)
            for h, arr in enumerate((l1, l2, l3, ws)):
                max_pool_sub_to_3857(ver_no3[s, h], arr, fc_valid, fc_p38)
        for i, yr in enumerate(PROJ_YEARS):
            qa = (yr - 1995) * 4 + 3
            qb = (yr - 2026) * 4 + 3
            for slot, src_sfx, qidx in ((112 + i, "a", qa), (122 + i, "b", qb)):
                l1 = np.maximum(
                    np.maximum(fc[f"conc_l1a_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0),
                    np.maximum(fc[f"conc_l1b_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0),
                )
                l2 = np.maximum(fc[f"conc_l2_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
                l3 = np.maximum(fc[f"conc_l3_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
                ws = np.maximum(fc[f"conc_ws_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
                for h, arr in enumerate((l1, l2, l3, ws)):
                    max_pool_sub_to_3857(ver_no3[slot, h], arr, fc_valid, fc_p38)
    print(f"  Fused gpu_fish_creek_n.npz (1995-2036, bg 0.14 stripped) | 1995={ver_no3[80,0].max():.2f}, 2026={ver_no3[111,0].max():.3f} mg/L")

    # 1B) South Park Nitrate & Ammonia (gpu_south_park_n.npz) — 1990..2036 (slots 75..131)
    # Pool ALL 4 explicit horizons (l1, l2, l3, ws) for BOTH ver and est, and BOTH NO3 and NH3!
    with np.load(SP_NPZ) as sp:
        sp_valid, sp_p38 = build_submodel_p38_map(sp["xc_50"], sp["yc_50"], tr_utm_3857, active_flat)
        sp_bbox_utm = (float(sp["x_min"]), float(sp["y_min"]), float(sp["x_max"]), float(sp["y_max"]))

        sp_no3_v26_l1 = np.maximum(sp["conc_no3_ver_l1_a"][147].astype(np.float32), 0.0)
        sp_no3_e26_l1 = np.maximum(sp["conc_no3_est_l1_a"][147].astype(np.float32), 0.0)
        sp_no3_v26_ws = np.maximum(sp["conc_no3_ver_ws_a"][147].astype(np.float32), 0.0)
        sp_nh3_v26_l1 = np.maximum(sp["conc_nh3_ver_l1_a"][147].astype(np.float32), 0.0)
        sp_nh3_v26_ws = np.maximum(sp["conc_nh3_ver_ws_a"][147].astype(np.float32), 0.0)

        sp_no3_ver_ref = float(sp_no3_v26_l1.max())
        sp_no3_hol_ref = float((sp_no3_v26_l1 + sp_no3_e26_l1).max())
        sp_no3_ws_ref = float(sp_no3_v26_ws.max())
        sp_nh3_ver_l1_ref = float(sp_nh3_v26_l1.max())
        sp_nh3_ver_ws_ref = float(sp_nh3_v26_ws.max())

        # Exact SP-only 2026 Q4 pooled area checks (no FC corner overlap)
        sp_only_no3_ws_26 = np.zeros((NY, NX), dtype=np.float32)
        max_pool_sub_to_3857(sp_only_no3_ws_26, sp_no3_v26_ws, sp_valid, sp_p38)
        sp_only_no3_ws_area_gt2_km2 = float((sp_only_no3_ws_26 >= 2.0).sum() * PIXEL_AREA_KM2)
        sp_only_nh3_l1_26 = np.zeros((NY, NX), dtype=np.float32)
        max_pool_sub_to_3857(sp_only_nh3_l1_26, sp_nh3_v26_l1, sp_valid, sp_p38)
        sp_only_nh3_area_gt05_km2 = float((sp_only_nh3_l1_26 >= 0.5).sum() * PIXEL_AREA_KM2)

        def sp_fuse_step(slot: int, qidx: int, sfx: str) -> None:
            for h, hkey in enumerate(("l1", "l2", "l3", "ws")):
                v_no3 = np.maximum(sp[f"conc_no3_ver_{hkey}_{sfx}"][qidx].astype(np.float32), 0.0)
                e_no3 = np.maximum(sp[f"conc_no3_est_{hkey}_{sfx}"][qidx].astype(np.float32), 0.0)
                max_pool_sub_to_3857(ver_no3[slot, h], v_no3, sp_valid, sp_p38)
                max_pool_sub_to_3857(est_no3[slot, h], e_no3, sp_valid, sp_p38)
            if ver_nh3 is not None:
                for h, hkey in enumerate(("l1", "l2", "l3", "ws")):
                    v_nh3 = np.maximum(sp[f"conc_nh3_ver_{hkey}_{sfx}"][qidx].astype(np.float32), 0.0)
                    max_pool_sub_to_3857(ver_nh3[slot, h], v_nh3, sp_valid, sp_p38)
            if est_nh3 is not None:
                for h, hkey in enumerate(("l1", "l2", "l3", "ws")):
                    e_nh3 = np.maximum(sp[f"conc_nh3_est_{hkey}_{sfx}"][qidx].astype(np.float32), 0.0)
                    max_pool_sub_to_3857(est_nh3[slot, h], e_nh3, sp_valid, sp_p38)

        for yr in range(1990, 2027):
            sp_fuse_step(yr - START_YEAR, (yr - 1990) * 4 + 3, "a")
        for i, yr in enumerate(PROJ_YEARS):
            q = (yr - 1990) * 4 + 3
            sp_fuse_step(112 + i, q, "a")
            sp_fuse_step(122 + i, q, "b")
    nh3_msg = (
        f", NH3_L1={ver_nh3[111,0].max():.3f}, NH3_WS={ver_nh3[111,3].max():.3f}"
        if ver_nh3 is not None
        else ""
    )
    print(
        f"  Fused gpu_south_park_n.npz (1990-2036, 4 explicit horizons ver+est) | "
        f"1990 NO3={ver_no3[75,0].max():.2f} | 2026 NO3_L1={ver_no3[111,0].max():.3f}, "
        f"NO3_WS={ver_no3[111,3].max():.3f}{nh3_msg} mg/L"
    )

    # 1C) Hoback Junction Nitrate (gpu_hoback_nitrate.npz) — 1955..2036 (slots 40..131), excess NO3-N (no 0.14 bg!)
    with np.load(HB_NPZ) as hb:
        hb_valid, hb_p38 = build_submodel_p38_map(hb["xc"], hb["yc"], tr_utm_3857, active_flat)
        hb_bbox_utm = (float(hb["x_min"]), float(hb["y_min"]), float(hb["x_max"]), float(hb["y_max"]))
        hb_years_hist = [int(y) for y in hb["years_hist"]]
        hb_years_proj = [int(y) for y in hb["years_proj"]]
        assert hb_years_hist[0] == 1955 and hb_years_hist[-1] == 2026 and len(hb_years_hist) == 72
        assert hb_years_proj == PROJ_YEARS

        # Mild 3-yr [0.25, 0.50, 0.25] temporal filter on pre-1995 Hoback EST ONLY
        # (reduces single-cell 25 m RWPT Poisson jitter during early low-particle ramp-up;
        # leaves ALL VER and ALL 1995..2036 EST 100.0% untouched for exact zero-dilution parity!)
        hb_est_hist_by_h: dict[str, np.ndarray] = {}
        for hkey in ("l1", "l2", "l3", "ws"):
            e_raw = np.maximum(hb[f"conc_no3_est_{hkey}_hist"][:].astype(np.float32), 0.0)
            e_sm = e_raw.copy()
            for i_sm in range(1, min(40, len(hb_years_hist) - 1)):  # 1956..1994
                e_sm[i_sm] = 0.25 * e_raw[i_sm - 1] + 0.50 * e_raw[i_sm] + 0.25 * e_raw[i_sm + 1]
            hb_est_hist_by_h[hkey] = e_sm

        for i, yr in enumerate(hb_years_hist):
            slot = yr - START_YEAR
            for h, hkey in enumerate(("l1", "l2", "l3", "ws")):
                v_arr = np.maximum(hb[f"conc_no3_ver_{hkey}_hist"][i].astype(np.float32), 0.0)
                e_arr = hb_est_hist_by_h[hkey][i]
                max_pool_ver_total_to_3857(ver_no3[slot, h], est_no3[slot, h], v_arr, e_arr, hb_valid, hb_p38)

        for i, _yr in enumerate(hb_years_proj):
            for slot, sfx in ((112 + i, "a"), (122 + i, "b")):
                for h, hkey in enumerate(("l1", "l2", "l3", "ws")):
                    v_arr = np.maximum(hb[f"conc_no3_ver_{hkey}_{sfx}"][i].astype(np.float32), 0.0)
                    e_arr = np.maximum(hb[f"conc_no3_est_{hkey}_{sfx}"][i].astype(np.float32), 0.0)
                    max_pool_ver_total_to_3857(ver_no3[slot, h], est_no3[slot, h], v_arr, e_arr, hb_valid, hb_p38)

        idx26 = hb_years_hist.index(2026)
        hb_v26_l1 = hb["conc_no3_ver_l1_hist"][idx26].astype(np.float32)
        hb_e26_l1 = hb["conc_no3_est_l1_hist"][idx26].astype(np.float32)
        hb_v26_ws = hb["conc_no3_ver_ws_hist"][idx26].astype(np.float32)
        hb_e26_ws = hb["conc_no3_est_ws_hist"][idx26].astype(np.float32)
        hb_ver_l1_ref = float(hb_v26_l1.max())
        hb_hol_l1_ref = float((hb_v26_l1 + hb_e26_l1).max())
        hb_ver_ws_ref = float(hb_v26_ws.max())
        hb_hol_ws_ref = float((hb_v26_ws + hb_e26_ws).max())

    print(
        f"  Fused gpu_hoback_nitrate.npz (1955-2036, 25 m excess NO3-N) | "
        f"2026 ref ver_L1={hb_ver_l1_ref:.3f}, hol_L1={hb_hol_l1_ref:.3f}, hol_WS={hb_hol_ws_ref:.3f} mg/L"
    )

    with open(FC_JSON) as f:
        fc_j = json.load(f)
    with open(SP_JSON) as f:
        sp_j = json.load(f)
    with open(HB_JSON) as f:
        hb_j = json.load(f)

    return {
        "fc_bbox_utm": fc_bbox_utm,
        "sp_bbox_utm": sp_bbox_utm,
        "hb_bbox_utm": hb_bbox_utm,
        "fc_ref": fc_ref,
        "sp_no3_ref": sp_no3_ver_ref,
        "sp_no3_ver_ref": sp_no3_ver_ref,
        "sp_no3_hol_ref": sp_no3_hol_ref,
        "sp_no3_ws_ref": sp_no3_ws_ref,
        "sp_nh3_ref": sp_nh3_ver_l1_ref,
        "sp_nh3_ver_l1_ref": sp_nh3_ver_l1_ref,
        "sp_nh3_ver_ws_ref": sp_nh3_ver_ws_ref,
        "sp_only_no3_ws_area_gt2_km2": sp_only_no3_ws_area_gt2_km2,
        "sp_only_nh3_area_gt05_km2": sp_only_nh3_area_gt05_km2,
        "hb_ver_l1_ref": hb_ver_l1_ref,
        "hb_hol_l1_ref": hb_hol_l1_ref,
        "hb_ver_ws_ref": hb_ver_ws_ref,
        "hb_hol_ws_ref": hb_hol_ws_ref,
        "fc_j": fc_j,
        "sp_j": sp_j,
        "hb_j": hb_j,
    }


# ---------------------------------------------------------------------------
# M9 Transport Helpers: 4-Mechanism Vadose Delivery & Wastewater Classification
# Mirrors static/capture_water_quality.js (lines 1-398) identically in Python.
# ---------------------------------------------------------------------------
M9_GPD_TO_M3D = 0.00378541
M9_ZONE_TO_GEOL = (2, 2, 3, 3, 4, 5, 6, 1, 2, 6)
M9_F_ET_WATER = (0.0, 0.96, 0.94, 0.92, 0.87, 0.85, 0.90)
M9_D_MAX_SLOPE = (0.0, 0.10, 0.25, 0.35, 0.62, 0.72, 0.58)
M9_SLOPE_CRIT = 0.16
M9_L_DIV_FT = 45.0

M9_FACILITY_HYDRO_DEFAULTS: dict[str, dict[str, Any]] = {
    "uic_13-369": {"flow_gpd_mid": 936000.0, "screen_m": 15.0, "z_offset_m": 8.0, "mix_m": 12.0, "is_deep_5d": False},
    "uic_15-370": {"flow_gpd_mid": 240000.0, "screen_m": 28.0, "z_offset_m": 22.0, "mix_m": 10.0, "is_deep_5d": True},
    "uic_11-062": {"flow_gpd_mid": 25000.0, "screen_m": 15.0, "z_offset_m": 8.0, "mix_m": 10.0, "is_deep_5d": False},
    "wypdes_WY0021458": {"flow_gpd_mid": 138000.0, "screen_m": 12.0, "z_offset_m": 0.0, "mix_m": 8.0, "is_deep_5d": False},
    "wypdes_WY0095320": {"flow_gpd_mid": 25000.0, "screen_m": 12.0, "z_offset_m": 0.0, "mix_m": 6.0, "is_deep_5d": False},
    "swf_2016_0034_hoback_market_septic": {"flow_gpd_mid": 1200.0, "screen_m": 6.0, "z_offset_m": 0.0, "mix_m": 6.0, "is_deep_5d": False},
    "wdeq_nov_6016_20_hoback_rv": {"flow_gpd_mid": 1850.0, "screen_m": 6.0, "z_offset_m": 0.0, "mix_m": 6.0, "is_deep_5d": False},
    "_uic_5f_high": {"flow_gpd_mid": 5000.0, "screen_m": 6.0, "z_offset_m": 0.0, "mix_m": 6.0, "is_deep_5d": False},
    "_uic_5f_mod": {"flow_gpd_mid": 2500.0, "screen_m": 6.0, "z_offset_m": 0.0, "mix_m": 6.0, "is_deep_5d": False},
}


def compute_septic_vadose_delivery_py(
    ux: float,
    uy: float,
    xc: np.ndarray,
    yc: np.ndarray,
    top_m: np.ndarray,
    idom0: np.ndarray,
    zone0: np.ndarray,
    d_vad_ft_2d: np.ndarray,
    fallback_dtw_ft: float = 20.0,
) -> dict[str, float]:
    """Exact Python mirror of static/capture_water_quality.js computeSepticVadoseDelivery on 100 m grid."""
    ny_mf, nx_mf = idom0.shape
    c = int(np.clip(round((ux - float(xc[0])) / 100.0), 0, nx_mf - 1))
    r = int(np.clip(round((float(yc[0]) - uy) / 100.0), 0, ny_mf - 1))
    z_id = int(np.clip(int(zone0[r, c]), 0, 9))
    g = M9_ZONE_TO_GEOL[z_id]

    dtw_grid = float(d_vad_ft_2d[r, c])
    if math.isfinite(dtw_grid) and dtw_grid >= 0.0 and idom0[r, c] > 0:
        dtw_ft = dtw_grid
    else:
        dtw_ft = max(0.0, float(fallback_dtw_ft) if fallback_dtw_ft is not None else 20.0)

    # Central-difference slope S on 100 m top_m
    z0 = float(top_m[r, c])
    has_e = (c + 1 < nx_mf) and (idom0[r, c + 1] > 0)
    has_w = (c - 1 >= 0) and (idom0[r, c - 1] > 0)
    if has_e and has_w:
        dzdx = (float(top_m[r, c + 1]) - float(top_m[r, c - 1])) / 200.0
    elif has_e:
        dzdx = (float(top_m[r, c + 1]) - z0) / 100.0
    elif has_w:
        dzdx = (z0 - float(top_m[r, c - 1])) / 100.0
    else:
        dzdx = 0.0

    has_n = (r - 1 >= 0) and (idom0[r - 1, c] > 0)
    has_s = (r + 1 < ny_mf) and (idom0[r + 1, c] > 0)
    if has_n and has_s:
        dzdy = (float(top_m[r - 1, c]) - float(top_m[r + 1, c])) / 200.0
    elif has_n:
        dzdy = (float(top_m[r - 1, c]) - z0) / 100.0
    elif has_s:
        dzdy = (z0 - float(top_m[r + 1, c])) / 100.0
    else:
        dzdy = 0.0

    slope = math.hypot(dzdx, dzdy)
    l_vad = max(0.0, dtw_ft - 4.0)
    f_et = 0.96 if dtw_ft < 4.0 else M9_F_ET_WATER[g]
    s2 = slope * slope
    div = M9_D_MAX_SLOPE[g] * (s2 / (s2 + M9_SLOPE_CRIT * M9_SLOPE_CRIT)) * (1.0 - math.exp(-l_vad / M9_L_DIV_FT))
    f_perc_mid = min(1.0, max(0.20, 1.0 - div))

    if dtw_ft < 4.0:
        f_vad_n_mid = 0.95
    elif g <= 2:
        f_vad_n_mid = 0.68
    elif g == 3:
        f_vad_n_mid = 0.68 - 0.06 * (1.0 - math.exp(-l_vad / 80.0))
    else:
        f_vad_n_mid = 0.68 - 0.16 * (1.0 - math.exp(-l_vad / 60.0))

    return {
        "dtw_ft": dtw_ft,
        "geol_class": float(g),
        "slope": slope,
        "f_et": f_et,
        "f_perc_mid": f_perc_mid,
        "f_vad_n_mid": f_vad_n_mid,
    }


def classify_wastewater_source_py(props: dict[str, Any]) -> str:
    """Exact Python mirror of static/capture_water_quality.js classifyWastewaterSource."""
    if not isinstance(props, dict):
        return "excluded"
    sid = str(props.get("id") or "")
    st = str(props.get("source_type") or props.get("sourceType") or "").lower()
    cat = str(props.get("category") or "").lower()
    sub = str(props.get("subtype") or "").upper()

    if sid == "toj_pre1978_sewer":
        return "excluded"
    if st in ("uic_5a", "uic_5k") or sub in ("5A", "5K"):
        return "industrial_drain_5ak"
    if (
        st in ("pfas_afff_source", "ecoli_event", "lust_open", "lust_resolved", "ust_facility", "vrp_site", "golf_course")
        or cat in ("pfas", "ecoli_event", "lust_open", "lust_resolved", "ust", "vrp", "golf")
    ):
        return "other_contaminant"

    status_str = str(props.get("status") or "").lower()
    inactive = (
        any(tok in status_str for tok in ("terminated", "expired", "resolved", "remediated"))
        or (bool(props.get("isResolved")) and not bool(props.get("legacy_plume_active")))
    )

    if st in ("wypdes_outfall", "wwtp") or cat in ("wypdes", "wwtp"):
        if sid == "wypdes_WY0000019":
            return "excluded"
        if sid in ("wypdes_WY0021458", "wypdes_WY0095320"):
            return "excluded" if inactive else "wwtp_seepage"
        return "excluded"

    if st == "uic_5d" or sub == "5D":
        return "excluded" if inactive else "uic_5d"

    if st in ("uic_5f", "commercial_septic", "commercial_septic_nov") or sub == "5F":
        return "excluded" if inactive else "comm_septic_uic"

    return "other_contaminant"


def get_facility_spec_py(props: dict[str, Any], ww_class: str) -> dict[str, Any] | None:
    """Mirror of static/capture_water_quality.js getFacilitySpec."""
    sid = str(props.get("id") or "")
    if sid in M9_FACILITY_HYDRO_DEFAULTS:
        return M9_FACILITY_HYDRO_DEFAULTS[sid]
    if ww_class == "comm_septic_uic":
        tier = str(props.get("load_tier") or props.get("loadTier") or "").lower()
        merged = int(props.get("n_wells_merged") or props.get("nWellsMerged") or 0)
        return M9_FACILITY_HYDRO_DEFAULTS["_uic_5f_high"] if (tier == "high" or merged >= 5) else M9_FACILITY_HYDRO_DEFAULTS["_uic_5f_mod"]
    if ww_class in ("uic_5d", "wwtp_seepage"):
        return M9_FACILITY_HYDRO_DEFAULTS["uic_11-062"]
    return None


def load_deduped_outside_gap_points(
    catalog: dict[str, Any],
    grid: Any,
    gmap: dict[str, Any],
    ref_wt: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Load active `outside_gap_points` from data/wastewater_gap_summary.json,
    excluding points within 60 m of active 5F/5D UICs or septic_systems.geojson,
    and computing exact 4-mechanism vadose/slope delivery for each parcel.
    """
    tr_wgs_utm = gmap["tr_wgs_utm"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]
    top_m = grid["top_m"].astype(np.float32)
    d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
    x_lo, x_hi = float(xc[0] + 50.0), float(xc[-1] - 50.0)
    y_lo, y_hi = float(yc[-1] + 50.0), float(yc[0] - 50.0)
    ny_mf, nx_mf = idom0.shape

    with open(WASTEWATER_GAP_JSON, encoding="utf-8") as f:
        gap_data = json.load(f)
    ogp_raw = gap_data.get("outside_gap_points") or []

    # Build 60 m exclusion KD-trees for septic_systems.geojson & active 5F/5D UICs
    with open(SEPTIC_GEOJSON, encoding="utf-8") as f:
        sep_gj = json.load(f)
    sep_xy = []
    for ft in sep_gj.get("features") or []:
        geom = ft.get("geometry") or {}
        if geom.get("type") == "Point" and len(geom.get("coordinates") or []) >= 2:
            sep_xy.append(tr_wgs_utm.transform(float(geom["coordinates"][0]), float(geom["coordinates"][1])))
    sep_tree = cKDTree(np.array(sep_xy, dtype=np.float64)) if sep_xy else None

    uic_xy = []
    for u in catalog["uics"]:
        if u.get("subtype") in ("5D", "5F") and u.get("mf6_active"):
            uic_xy.append(tr_wgs_utm.transform(float(u["lon"]), float(u["lat"])))
    uic_tree = cKDTree(np.array(uic_xy, dtype=np.float64)) if uic_xy else None

    dedup: list[dict[str, Any]] = []
    n_active = 0
    n_excl_uic = 0
    n_excl_sep = 0
    for pt in ogp_raw:
        if not isinstance(pt, (list, tuple)) or len(pt) < 5:
            continue
        lon, lat = float(pt[0]), float(pt[1])
        has_well = int(pt[4])
        fb_dtw = float(pt[5]) if (len(pt) >= 6 and pt[5] is not None) else 20.0
        ux, uy = tr_wgs_utm.transform(lon, lat)
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        c_mf = int(np.clip(round((ux - float(xc[0])) / 100.0), 0, nx_mf - 1))
        r_mf = int(np.clip(round((float(yc[0]) - uy) / 100.0), 0, ny_mf - 1))
        if idom0[r_mf, c_mf] <= 0:
            continue
        n_active += 1
        if uic_tree is not None and float(uic_tree.query([ux, uy])[0]) <= 60.0:
            n_excl_uic += 1
            continue
        if sep_tree is not None and float(sep_tree.query([ux, uy])[0]) <= 60.0:
            n_excl_sep += 1
            continue
        vd = compute_septic_vadose_delivery_py(ux, uy, xc, yc, top_m, idom0, zone0, d_vad_ft_2d, fallback_dtw_ft=fb_dtw)
        q_raw_m3d = 246.0 * M9_GPD_TO_M3D * 0.85
        n_load_g_d = q_raw_m3d * vd["f_perc_mid"] * 42.0 * vd["f_vad_n_mid"]
        ww_rate_pct_m3d = 100.0 * q_raw_m3d * vd["f_perc_mid"] * vd["f_et"]
        dedup.append({
            "lon": lon,
            "lat": lat,
            "ux": float(ux),
            "uy": float(uy),
            "has_well": has_well,
            "r_mf": r_mf,
            "c_mf": c_mf,
            "dtw_ft": vd["dtw_ft"],
            "f_perc_mid": vd["f_perc_mid"],
            "f_et": vd["f_et"],
            "f_vad_n_mid": vd["f_vad_n_mid"],
            "n_load_g_d": n_load_g_d,
            "ww_rate_pct_m3d": ww_rate_pct_m3d,
        })
    stats = {
        "raw_total": len(ogp_raw),
        "active_grid": n_active,
        "excluded_within_60m_uic": n_excl_uic,
        "excluded_within_60m_septic_inv": n_excl_sep,
        "retained_dedup": len(dedup),
        "retained_has_well": sum(1 for d in dedup if d["has_well"] == 1),
        "retained_no_well": sum(1 for d in dedup if d["has_well"] == 0),
    }
    return dedup, stats


def build_wastewater_tracer_sources(
    catalog: dict[str, Any],
    grid: Any,
    gmap: dict[str, Any],
    ref_wt: dict[str, np.ndarray],
    dedup_ogp: list[dict[str, Any]],
    sp_lagoon_parts: list[tuple[np.ndarray, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Build valley-wide conservative 3D '% Wastewater' sources (M9 TODO #2):
      - ww_septic: all permitted + unknown septic_systems.geojson + deduplicated active outside_gap_points
      - ww_uic: all active sanitary 5D/5F UICs + commercial septics + WYPDES lagoons (strictly excluding 5A/5K & hatchery)
    NO submodel bbox skip (seamless 3D across Wilson, Teton Village, Aspens, South Park, Hoback, Kelly).
    """
    tr_wgs_utm = gmap["tr_wgs_utm"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]
    top_m = grid["top_m"].astype(np.float32)
    d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
    x_lo, x_hi = float(xc[0] + 50.0), float(xc[-1] - 50.0)
    y_lo, y_hi = float(yc[-1] + 50.0), float(yc[0] - 50.0)
    ny_mf, nx_mf = idom0.shape

    # Match start years from catalog unsewered_dom_wells via KD-tree
    cat_xy = []
    cat_yr = []
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(float(w["lon"]), float(w["lat"]))
        cat_xy.append((ux, uy))
        cat_yr.append(max(1915, min(2026, int(w["year"]))))
    cat_tree = cKDTree(np.array(cat_xy, dtype=np.float64)) if cat_xy else None
    cat_yr_arr = np.array(cat_yr, dtype=np.int32)

    def infer_start_year(ux: float, uy: float, max_dist_m: float = 300.0, default_yr: int = 1985) -> int:
        if cat_tree is None:
            return default_yr
        d, idx = cat_tree.query([ux, uy])
        if float(d) <= max_dist_m:
            return int(cat_yr_arr[int(idx)])
        return default_yr

    # 1) ww_septic: septic_systems.geojson (permitted + unknown) + dedup_ogp
    with open(SEPTIC_GEOJSON, encoding="utf-8") as f:
        sep_gj = json.load(f)

    sep_cohorts: dict[int, list[tuple[float, float, float]]] = {}
    n_sep_perm = 0
    n_sep_unk = 0
    n_sep_ogp = 0
    tot_sep_m3d = 0.0

    for ft in sep_gj.get("features") or []:
        geom = ft.get("geometry") or {}
        if geom.get("type") != "Point" or len(geom.get("coordinates") or []) < 2:
            continue
        p = ft.get("properties") or {}
        is_perm = bool(p.get("septic"))
        treatment = str(p.get("treatment") or "")
        is_unk = (not is_perm) and (treatment == "Unknown")
        if not is_perm and not is_unk:
            continue
        lon, lat = float(geom["coordinates"][0]), float(geom["coordinates"][1])
        ux, uy = tr_wgs_utm.transform(lon, lat)
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        c_mf = int(np.clip(round((ux - float(xc[0])) / 100.0), 0, nx_mf - 1))
        r_mf = int(np.clip(round((float(yc[0]) - uy) / 100.0), 0, ny_mf - 1))
        if idom0[r_mf, c_mf] <= 0:
            continue
        kind_w = 1.0 if is_perm else 0.67
        if is_perm:
            n_sep_perm += 1
        else:
            n_sep_unk += 1
        vd = compute_septic_vadose_delivery_py(ux, uy, xc, yc, top_m, idom0, zone0, d_vad_ft_2d, fallback_dtw_ft=20.0)
        q_eff = 246.0 * M9_GPD_TO_M3D * kind_w * vd["f_perc_mid"] * vd["f_et"]
        r_emit = 100.0 * q_eff
        tot_sep_m3d += q_eff
        sy = (infer_start_year(ux, uy, max_dist_m=120.0, default_yr=1985) // 4) * 4
        sep_cohorts.setdefault(sy, []).append((ux, uy, r_emit))

    for d in dedup_ogp:
        n_sep_ogp += 1
        r_emit = float(d["ww_rate_pct_m3d"])
        tot_sep_m3d += r_emit / 100.0
        sy = (infer_start_year(d["ux"], d["uy"], max_dist_m=400.0, default_yr=1985) // 4) * 4
        sep_cohorts.setdefault(sy, []).append((d["ux"], d["uy"], r_emit))

    ww_septic_sources: list[dict[str, Any]] = []
    for sy_bin, recs in sorted(sep_cohorts.items()):
        xy_arr = np.array([(r[0], r[1]) for r in recs], dtype=np.float64)
        w_arr = np.array([r[2] for r in recs], dtype=np.float64)
        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            continue
        cdf = np.cumsum(w_arr) / w_sum
        cdf[-1] = 1.0
        ww_septic_sources.append({
            "xy": xy_arr,
            "xy_cdf": cdf,
            "weight": w_sum,
            "start_year": float(sy_bin),
            "end_year": 2037.0,
            "scen_b_mult": 0.45,
            "jitter_m": 30.0,
            "mix_m": 6.0,
            "z_offset_m": 0.0,
            "src_region": 0,
        })

    # 2) ww_uic: verified_sources.geojson filtered strictly via classify_wastewater_source_py
    cat_uic_yr = {str(u.get("id")): float(u.get("start_year", 1985.0)) for u in catalog["uics"]}
    cat_wyp_yr = {f"wypdes_{wy.get('permit_no')}": float(wy.get("start_year", 1978.0)) for wy in catalog["wypdes"]}

    with open(VERIFIED_SOURCES_GEOJSON, encoding="utf-8") as f:
        vs_gj = json.load(f)

    ww_uic_sources: list[dict[str, Any]] = []
    uic_included_ids: list[str] = []
    tot_uic_m3d = 0.0
    n_excluded_5ak_hatchery = 0

    for ft in vs_gj.get("features") or []:
        geom = ft.get("geometry") or {}
        if geom.get("type") != "Point" or len(geom.get("coordinates") or []) < 2:
            continue
        p = ft.get("properties") or {}
        ww_cls = classify_wastewater_source_py(p)
        if ww_cls in ("industrial_drain_5ak", "excluded", "other_contaminant"):
            if ww_cls == "industrial_drain_5ak" or str(p.get("id")) == "wypdes_WY0000019":
                n_excluded_5ak_hatchery += 1
            continue
        spec = get_facility_spec_py(p, ww_cls)
        if spec is None:
            continue
        sid = str(p.get("id") or "")
        lon, lat = float(geom["coordinates"][0]), float(geom["coordinates"][1])
        ux, uy = tr_wgs_utm.transform(lon, lat)
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        c_mf = int(np.clip(round((ux - float(xc[0])) / 100.0), 0, nx_mf - 1))
        r_mf = int(np.clip(round((float(yc[0]) - uy) / 100.0), 0, ny_mf - 1))
        if idom0[r_mf, c_mf] <= 0:
            continue

        q_m3d = float(spec["flow_gpd_mid"]) * M9_GPD_TO_M3D
        r_emit = 100.0 * q_m3d
        tot_uic_m3d += q_m3d
        uic_included_ids.append(sid)

        s_yr = cat_uic_yr.get(sid, cat_wyp_yr.get(sid, 1985.0))
        if sid == "uic_13-369":
            s_yr = 1969.0
        elif sid == "uic_15-370":
            s_yr = 1972.0
        elif sid == "wypdes_WY0021458":
            s_yr = 1978.0
            for pts_cell, cell_frac in sp_lagoon_parts:
                ww_uic_sources.append({
                    "xy": pts_cell,
                    "weight": r_emit * float(cell_frac),
                    "start_year": s_yr,
                    "end_year": 2037.0,
                    "scen_b_mult": 0.15,
                    "jitter_m": 30.0,
                    "mix_m": float(spec["mix_m"]),
                    "z_offset_m": float(spec["z_offset_m"]),
                    "src_region": 0,
                })
            continue

        ww_uic_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": r_emit,
            "start_year": float(s_yr),
            "end_year": 2037.0,
            "scen_b_mult": 0.55 if ww_cls == "comm_septic_uic" else 0.85,
            "jitter_m": 60.0 if ww_cls == "uic_5d" else 40.0,
            "mix_m": float(spec["mix_m"]),
            "z_offset_m": float(spec["z_offset_m"]),
            "src_region": 0,
        })

    diag = {
        "n_septic_permitted": n_sep_perm,
        "n_septic_unknown": n_sep_unk,
        "n_septic_outside_gap": n_sep_ogp,
        "n_septic_total": n_sep_perm + n_sep_unk + n_sep_ogp,
        "septic_total_eff_m3d": round(tot_sep_m3d, 2),
        "n_uic_wwtp_facilities": len(uic_included_ids),
        "uic_wwtp_ids": sorted(uic_included_ids),
        "uic_wwtp_total_m3d": round(tot_uic_m3d, 2),
        "n_excluded_5ak_and_hatchery": n_excluded_5ak_hatchery,
    }
    return ww_septic_sources, ww_uic_sources, diag


def normalize_wastewater_pct(
    c_sep_raw: np.ndarray,
    c_uic_raw: np.ndarray,
    gmap: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert raw RWPT volume-ratio outputs (100 * Q_eff / Q_gw) into physical [0%, 100%]
    volume fractions. Uses 100 * c_tot / (100 + c_tot) everywhere except within 600 m of
    WEL-modeled TVWSD UIC (-110.8315, 43.5820), where MF6 flow already includes injection.
    """
    ux_tv, uy_tv = gmap["tr_wgs_utm"].transform(-110.8315, 43.582033)
    dist_tv = np.hypot(gmap["UX"] - ux_tv, gmap["UY"] - uy_tv)
    is_tv_wel = dist_tv <= 600.0

    c_tot_raw = np.maximum(c_sep_raw, 0.0) + np.maximum(c_uic_raw, 0.0)
    pct_tot_std = 100.0 * c_tot_raw / (100.0 + c_tot_raw)
    scale_std = np.where(c_tot_raw > 1e-9, pct_tot_std / np.maximum(c_tot_raw, 1e-9), 1.0)
    pct_sep_std = np.maximum(c_sep_raw, 0.0) * scale_std
    pct_uic_std = np.maximum(c_uic_raw, 0.0) * scale_std

    # Near WEL-modeled TVWSD UIC, c_uic_raw already has Q_gw = Q_amb + Q_inj
    pct_uic_tv = np.minimum(np.maximum(c_uic_raw, 0.0), 100.0)
    pct_sep_tv = 100.0 * np.maximum(c_sep_raw, 0.0) / (100.0 + np.maximum(c_sep_raw, 0.0))
    rem_tv = np.maximum(0.0, 100.0 - pct_uic_tv)
    pct_sep_tv = np.minimum(pct_sep_tv, rem_tv)

    mask_4d = is_tv_wel[None, :, :]
    pct_sep = np.where(mask_4d, pct_sep_tv, pct_sep_std).astype(np.float32)
    pct_uic = np.where(mask_4d, pct_uic_tv, pct_uic_std).astype(np.float32)
    pct_tot = np.clip(pct_sep + pct_uic, 0.0, 100.0).astype(np.float32)
    return pct_sep, pct_uic, pct_tot


def build_nitrate_sources(
    catalog: dict[str, Any],
    grid: Any,
    gmap: dict[str, Any],
    ref_wt: dict[str, np.ndarray],
    fc_bbox_utm: tuple[float, float, float, float],
    sp_bbox_utm: tuple[float, float, float, float],
    hb_bbox_utm: tuple[float, float, float, float],
    m9_transport: bool = False,
    dedup_ogp: list[dict[str, Any]] | None = None,
    m10_vadose_priors: dict[str, Any] | None = None,
    m10b_transport: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build verified (`no3_ver_sources`) and estimated (`no3_est_sources`) 112-year
    nitrate source schedules, excluding FC, SP, and Hoback sub-model domains for
    cid=0 (nitrate) ONLY, fading pre-1955 `hoback_historic_camps` cleanly at 1955/1956,
    and handling Zone 4/5/6/9 valley-margin & low-K till UICs cleanly.
    """
    tr_wgs_utm = gmap["tr_wgs_utm"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]
    top_m = grid["top_m"].astype(np.float32)
    botm0 = grid["botm_m"][0].astype(np.float32)
    d_vad_m = ref_wt["d_vad_ft_2d"] / M_TO_FT
    q_ss_l1_2d = ref_wt["q_ss_l1_2d"]
    wet_l1_mf = (idom0 > 0) & ((top_m - d_vad_m) > (botm0 + 0.5))
    irrig_mask = grid["irrig_mask"].astype(bool)
    x_lo, x_hi = float(xc[0] + 50.0), float(xc[-1] - 50.0)
    y_lo, y_hi = float(yc[-1] + 50.0), float(yc[0] - 50.0)
    alluv_mf = (idom0 > 0) & np.isin(zone0, [1, 2, 3, 7, 8])

    census_pop = catalog["census_teton_county"]["by_year"]
    ranch_sched = catalog["ranching_irrigation_schedule"]
    bridge_sp = catalog["bridge_sources"]["south_park_pre1990"]["sources"]
    bridge_fc = catalog["bridge_sources"]["fish_creek_pre1995"]["sources"]
    anchors_by_id = {a["id"]: a for a in catalog["anchors"]}
    landscape_by_id = {s["id"]: s for s in catalog["historic_landscape_sources"]}

    def in_sp(ux: float, uy: float) -> bool:
        return (sp_bbox_utm[0] <= ux <= sp_bbox_utm[2]) and (sp_bbox_utm[1] <= uy <= sp_bbox_utm[3])

    def in_fc(ux: float, uy: float) -> bool:
        return (fc_bbox_utm[0] <= ux <= fc_bbox_utm[2]) and (fc_bbox_utm[1] <= uy <= fc_bbox_utm[3])

    def in_hb(ux: float, uy: float) -> bool:
        return (hb_bbox_utm[0] <= ux <= hb_bbox_utm[2]) and (hb_bbox_utm[1] <= uy <= hb_bbox_utm[3])

    def in_fc_sp_or_hb(ux: float, uy: float) -> bool:
        return in_fc(ux, uy) or in_sp(ux, uy) or in_hb(ux, uy)

    def region_tag_xy(ux: float, uy: float) -> int:
        if in_sp(ux, uy):
            return 1
        if in_fc(ux, uy):
            return 2
        if in_hb(ux, uy):
            return 3
        return 0

    # SP pre-1990 lagoon cells
    wwtp_b = bridge_sp["wwtp_lagoons"]
    w_tot = sum(float(c["weight"]) for c in wwtp_b["lagoon_cells_wgs84"])
    sp_lagoon_parts: list[tuple[np.ndarray, float]] = []
    for lc in wwtp_b["lagoon_cells_wgs84"]:
        lon0, lon1 = float(lc["lon_min"]), float(lc["lon_max"])
        lat0, lat1 = float(lc["lat_min"]), float(lc["lat_max"])
        coords = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
        pts = sample_polygon_utm_cells(coords, tr_wgs_utm, xc, yc, idom0)
        sp_lagoon_parts.append((pts, float(lc["weight"]) / w_tot))

    # Precompute FC DOM well coordinates and FC irrigated/livestock cells
    fc_dom_pts = []
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if in_fc(ux, uy) and x_lo < ux < x_hi and y_lo < uy < y_hi:
            fc_dom_pts.append((ux, uy))
    fc_dom_xy = np.array(fc_dom_pts, dtype=np.float64)

    UX_mf, UY_mf = np.meshgrid(xc, yc)
    fc_mf_mask = (
        (UX_mf >= fc_bbox_utm[0]) & (UX_mf <= fc_bbox_utm[2])
        & (UY_mf >= fc_bbox_utm[1]) & (UY_mf <= fc_bbox_utm[3])
        & (idom0 > 0)
    )
    fc_live_mask = fc_mf_mask & irrig_mask
    fc_live_mask[:150, :] = False
    fc_live_mask[246:, :] = False
    fl_r, fl_c = np.nonzero(fc_live_mask)
    fc_live_xy = np.column_stack([xc[fl_c], yc[fl_r]])

    fi_r, fi_c = np.nonzero(fc_mf_mask & irrig_mask)
    fc_irrig_xy = np.column_stack([xc[fi_c], yc[fi_r]])

    elk_src = landscape_by_id["elk_refuge_feedground"]
    elk_xy = sample_polygon_utm_cells(elk_src["coords"], tr_wgs_utm, xc, yc, idom0, extra_mask=alluv_mf)
    af_src = landscape_by_id["antelope_flats_homesteads"]
    af_xy = sample_polygon_utm_cells(af_src["coords"], tr_wgs_utm, xc, yc, idom0, extra_mask=alluv_mf)

    sew78 = anchors_by_id["toj_pre1978_sewer"]
    sew78_ux, sew78_uy = tr_wgs_utm.transform(sew78["lon"], sew78["lat"])
    sew78_xy = np.array([[sew78_ux, sew78_uy]], dtype=np.float64)
    pop_1977 = float(census_pop["1977"])
    sew78_mult = {
        str(y): (float(census_pop[str(y)]) / pop_1977 if 1919 <= y <= 1977 else 0.0)
        for y in range(1915, 2037)
    }

    no3_ver_sources: list[dict[str, Any]] = []
    # 1) Unsewered WSEO DOM wells outside FC, SP, & HB (true historical priority date >= 1915!)
    # Detect stacked 40-acre PLSS QQ centroids (>= 4 wells at identical rounded lon/lat) on low-K
    # zones (4, 5, 6, 9) and apply true 40-acre QQ spatial spread (jitter_m=180 m) to prevent
    # artificial single-cell stacking spikes (e.g. 16 wells at (-110.74026, 43.53618) in zone 5).
    ogp_out: list[dict[str, Any]] = []
    ogp_out_tree = None
    ogp_proxy_years: list[list[int]] = []
    n_destacked_proxies = 0
    if m9_transport and dedup_ogp:
        ogp_out = [d for d in dedup_ogp if not in_fc_sp_or_hb(d["ux"], d["uy"])]
        if ogp_out:
            ogp_out_tree = cKDTree(np.array([(d["ux"], d["uy"]) for d in ogp_out], dtype=np.float64))
            ogp_proxy_years = [[] for _ in ogp_out]

    plss_counts: dict[tuple[float, float], int] = {}
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi) or in_fc_sp_or_hb(ux, uy):
            continue
        key_ll = (round(float(w["lon"]), 4), round(float(w["lat"]), 4))
        plss_counts[key_ll] = plss_counts.get(key_ll, 0) + 1

    dom_cohorts: dict[tuple[int, int], list[tuple[float, float]]] = {}
    dom_cohorts_plss_lowk: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        if in_fc_sp_or_hb(ux, uy):
            continue
        sy = max(1915, min(2026, int(w["year"])))
        # M9 TODO #1: De-stack wseo_dom_proxy wells within 260 m (half 40-acre PLSS QQ diagonal)
        # of active outside_gap_points and transfer their priority-date start_year to the true parcels!
        if m9_transport and ogp_out_tree is not None and w.get("origin") == "wseo_dom_proxy":
            d_ogp, idx_ogp = ogp_out_tree.query([ux, uy])
            if float(d_ogp) <= 260.0:
                ogp_proxy_years[int(idx_ogp)].append(sy)
                n_destacked_proxies += 1
                continue
        sy_bin = (sy // 2) * 2
        ey = int(w["sewer_cutoff_year"]) if w["sewer_cutoff_year"] else 2037
        c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        z_dom = int(zone0[r_mf, c_mf])
        key_ll = (round(float(w["lon"]), 4), round(float(w["lat"]), 4))
        if z_dom in (4, 5, 6, 9) and plss_counts.get(key_ll, 0) >= 4:
            dom_cohorts_plss_lowk.setdefault((sy_bin, ey), []).append((ux, uy))
        else:
            dom_cohorts.setdefault((sy_bin, ey), []).append((ux, uy))
    def _m10_f_vad_xy(ux_v: float, uy_v: float) -> float:
        if m10_vadose_priors is None:
            return 1.0
        rem_f = float(m10_vadose_priors.get("mean_lysimeter_tn_removal_frac", 0.462))
        d_byp = float(m10_vadose_priors.get("d_vad_bypass_m", 0.8))
        d_spn = float(m10_vadose_priors.get("d_vad_full_removal_span_m", 4.2))
        c_v = int(np.clip(round((ux_v - xc[0]) / 100.0), 0, len(xc) - 1))
        r_v = int(np.clip(round((yc[0] - uy_v) / 100.0), 0, len(yc) - 1))
        dv = float(d_vad_m[r_v, c_v])
        return float(1.0 - rem_f * min(1.0, max(0.0, (dv - d_byp) / max(d_spn, 1e-6))))

    m10_f_vad_samples: list[float] = []
    for (sy_bin, ey), pts in dom_cohorts.items():
        if m10_vadose_priors is not None:
            w_arr = np.array([14.5 * _m10_f_vad_xy(px, py) for px, py in pts], dtype=np.float64)
            m10_f_vad_samples.extend((w_arr / 14.5).tolist())
            w_sum = float(w_arr.sum())
            cdf = np.cumsum(w_arr) / max(w_sum, 1e-12)
            cdf[-1] = 1.0
            no3_ver_sources.append({
                "xy": np.array(pts, dtype=np.float64),
                "xy_cdf": cdf,
                "weight": w_sum,
                "start_year": float(sy_bin),
                "end_year": float(ey),
                "scen_b_mult": 0.45,
                "jitter_m": 40.0,
                "mix_m": 8.0,
                "src_region": 0,
            })
        else:
            no3_ver_sources.append({
                "xy": np.array(pts, dtype=np.float64),
                "weight": len(pts) * 14.5,
                "start_year": float(sy_bin),
                "end_year": float(ey),
                "scen_b_mult": 0.45,
                "jitter_m": 40.0,
                "mix_m": 8.0,
                "src_region": 0,
            })
    for (sy_bin, ey), pts in dom_cohorts_plss_lowk.items():
        if m10_vadose_priors is not None:
            w_arr = np.array([14.5 * 0.40 * _m10_f_vad_xy(px, py) for px, py in pts], dtype=np.float64)
            m10_f_vad_samples.extend((w_arr / (14.5 * 0.40)).tolist())
            w_sum = float(w_arr.sum())
            cdf = np.cumsum(w_arr) / max(w_sum, 1e-12)
            cdf[-1] = 1.0
            no3_ver_sources.append({
                "xy": np.array(pts, dtype=np.float64),
                "xy_cdf": cdf,
                "weight": w_sum,
                "start_year": float(sy_bin),
                "end_year": float(ey),
                "scen_b_mult": 0.45,
                "jitter_m": 220.0,
                "mix_m": 10.0,
                "src_region": 0,
            })
        else:
            no3_ver_sources.append({
                "xy": np.array(pts, dtype=np.float64),
                "weight": len(pts) * 14.5 * 0.40,
                "start_year": float(sy_bin),
                "end_year": float(ey),
                "scen_b_mult": 0.45,
                "jitter_m": 220.0,
                "mix_m": 10.0,
                "src_region": 0,
            })

    # M9 TODO #1: Ingest deduplicated active outside_gap_points outside FC/SP/HB
    # Route has_well==1 -> no3_ver_sources, has_well==0 -> no3_est_sources (4-mechanism delivery!)
    m9_ogp_est_cohorts: dict[int, list[tuple[float, float, float]]] = {}
    if m9_transport and ogp_out:
        # Pool local de-stacked proxy years within 500 m so parcels inherit true historical buildout curve
        ogp_xy_all = np.array([(d["ux"], d["uy"]) for d in ogp_out], dtype=np.float64)
        m9_ogp_ver_cohorts: dict[int, list[tuple[float, float, float]]] = {}
        for i_d, d in enumerate(ogp_out):
            local_yrs = list(ogp_proxy_years[i_d])
            if not local_yrs:
                nbrs = ogp_out_tree.query_ball_point(ogp_xy_all[i_d], r=500.0)
                for j_n in nbrs:
                    local_yrs.extend(ogp_proxy_years[j_n])
            if local_yrs:
                local_yrs.sort()
                sy = local_yrs[i_d % len(local_yrs)]
            else:
                sy = 1985
            sy_bin = (max(1915, min(2026, int(sy))) // 2) * 2
            fv = _m10_f_vad_xy(d["ux"], d["uy"])
            if m10_vadose_priors is not None:
                m10_f_vad_samples.append(fv)
            rec = (d["ux"], d["uy"], float(d["n_load_g_d"]) * fv)
            if d["has_well"] == 1:
                m9_ogp_ver_cohorts.setdefault(sy_bin, []).append(rec)
            else:
                m9_ogp_est_cohorts.setdefault(sy_bin, []).append(rec)

        for sy_bin, recs in sorted(m9_ogp_ver_cohorts.items()):
            xy_arr = np.array([(r[0], r[1]) for r in recs], dtype=np.float64)
            w_arr = np.array([r[2] for r in recs], dtype=np.float64)
            w_sum = float(w_arr.sum())
            cdf = np.cumsum(w_arr) / w_sum
            cdf[-1] = 1.0
            no3_ver_sources.append({
                "xy": xy_arr,
                "xy_cdf": cdf,
                "weight": w_sum,
                "start_year": float(sy_bin),
                "end_year": 2037.0,
                "scen_b_mult": 0.45,
                "jitter_m": 30.0,
                "mix_m": 8.0,
                "src_region": 0,
            })
        print(
            f"  [M9 TODO #1] Ingested {len(ogp_out)} outside_gap_points outside FC/SP/HB "
            f"(ver={sum(len(v) for v in m9_ogp_ver_cohorts.values())}, est={sum(len(v) for v in m9_ogp_est_cohorts.values())}); "
            f"de-stacked {n_destacked_proxies} wseo_dom_proxy PLSS wells"
        )
    if m10_vadose_priors is not None and m10_f_vad_samples:
        fv_arr = np.array(m10_f_vad_samples, dtype=np.float64)
        print(
            f"  [M10 TCD 2022] Depth-aware vadose N delivery applied to {len(fv_arr)} septic points: "
            f"mean f_vad={fv_arr.mean():.3f} (p10={np.percentile(fv_arr, 10):.3f}, p50={np.median(fv_arr):.3f}, p90={np.percentile(fv_arr, 90):.3f})"
        )

    # 2) Valley 5F/5D UICs outside FC, SP, & HB (true start_year!; zone-aware drainfield spread)
    for u in catalog["uics"]:
        if "nitrate" not in u["contaminants"] or u["modeled_in"] != "valley_rwpt" or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        if in_fc_sp_or_hb(ux, uy):
            continue
        c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        z_uic = int(zone0[r_mf, c_mf])
        base_w = 2600.0 if u["load_tier"] == "high" else 550.0
        q_uic = float(q_ss_l1_2d[r_mf, c_mf])
        if z_uic in (4, 5, 6, 9) or (not wet_l1_mf[r_mf, c_mf]) or q_uic < 0.05:
            # Check if a valley-wall edge UIC sits on a dry-L1 coarse cell adjacent (<220 m) to a wet-L1 alluvial bench
            # (e.g. Camp Creek Inn on the Hoback Canyon floor, where the real drainfield sits on the wet alluvial terrace)
            wet_bench: list[tuple[float, float, float]] = []
            if not wet_l1_mf[r_mf, c_mf]:
                for r_i in range(max(0, r_mf - 2), min(len(yc), r_mf + 3)):
                    for c_i in range(max(0, c_mf - 2), min(len(xc), c_mf + 3)):
                        if wet_l1_mf[r_i, c_i] and float(q_ss_l1_2d[r_i, c_i]) >= 0.05:
                            d_m = math.hypot(xc[c_i] - ux, yc[r_i] - uy)
                            if d_m <= 220.0:
                                wet_bench.append((d_m, float(xc[c_i]), float(yc[r_i])))
                wet_bench.sort(key=lambda t: t[0])
            if wet_bench:
                xy_u = np.array([[x_b, y_b] for _, x_b, y_b in wet_bench[:2]], dtype=np.float64)
                w_scale = 1.0
                jitter_u = 45.0
                mix_u = 8.0
            else:
                # Low-K moraine/till or stagnant canyon-pocket UIC (q < 0.05 m/d): distribute over 130 m footprint;
                # w_scale=0.12 for high stagnant till, 0.25 for stagnant canyon pocket, 0.50 for moderate moraine
                xy_u = sample_local_active_footprint(ux, uy, 130.0, xc, yc, idom0)
                w_scale = 0.12 if u["load_tier"] == "high" else (0.25 if q_uic < 0.05 else 0.50)
                jitter_u = 95.0
                mix_u = 12.0
        else:
            xy_u = np.array([[ux, uy]], dtype=np.float64)
            w_scale = 1.0
            jitter_u = 50.0
            mix_u = 10.0
        no3_ver_sources.append({
            "xy": xy_u,
            "weight": base_w * w_scale,
            "start_year": float(u["start_year"]),
            "end_year": float(u["end_year"]),
            "scen_b_mult": 0.55,
            "jitter_m": jitter_u,
            "mix_m": mix_u,
            "src_region": 0,
        })

    # 3) WYPDES outside HB (Fish Hatchery 1958 is a surface-water raceway with minor pond seepage;
    #    SRMHP MBR WY0095320 is inside HB sub-model!)
    for wy in catalog["wypdes"]:
        if "nitrate" not in wy["contaminants"] or wy["modeled_in"] != "valley_rwpt" or not wy["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(wy["lon"], wy["lat"])
        if in_hb(ux, uy):
            continue
        is_hatchery = wy["permit_no"] == "WY0000019"
        no3_ver_sources.append({
            "xy": sample_local_active_footprint(ux, uy, 120.0, xc, yc, idom0) if is_hatchery else np.array([[ux, uy]], dtype=np.float64),
            "weight": 1800.0 if wy["permit_no"] == "WY0095320" else (180.0 if is_hatchery else 600.0),
            "start_year": float(wy["start_year"]),
            "end_year": 2037.0,
            "scen_b_mult": 0.50 if is_hatchery else 0.60,
            "jitter_m": 90.0 if is_hatchery else 45.0,
            "mix_m": 10.0 if is_hatchery else 8.0,
            "src_region": 0,
        })

    # 4) Golf Courses outside Fish Creek (true opened_year: 1964 JH Golf, 2004 3 Creek, 2007 Sporting Club)
    # Clip any overlap with SP_50m (3 Creek Ranch has ~69% east of x=514000 owned by gpu_south_park_n Tag 4!)
    for gc_item in catalog["golf_courses"]:
        if gc_item["nitrate_modeled_in"] != "valley_rwpt":
            continue
        pts_gc = sample_polygon_utm_cells(gc_item["coords"], tr_wgs_utm, xc, yc, idom0)
        pts_out = [(float(x), float(y)) for x, y in pts_gc if not in_sp(float(x), float(y))]
        if not pts_out:
            continue
        frac_out = len(pts_out) / max(len(pts_gc), 1)
        no3_ver_sources.append({
            "xy": np.array(pts_out, dtype=np.float64),
            "weight": float(gc_item["acres_irrigated"]) * 9.5 * frac_out,
            "start_year": float(gc_item["opened_year"]),
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 6.0,
            "src_region": 0,
        })

    # 5) Pre-1978 Town of Jackson Flat Creek Sewer Outfall (1919..1977)
    no3_ver_sources.append({
        "xy": sew78_xy,
        "weight": 5800.0,
        "mult_by_year": sew78_mult,
        "start_year": 1919.0,
        "end_year": 1978.0,
        "scen_b_mult": 0.0,
        "jitter_m": 65.0,
        "mix_m": 6.0,
        "src_region": 0,
    })

    # 6) SP Pre-1990 Verified Bridges (src_region=1, end_year=1990.0):
    #    (a) WWTP Lagoons (1978..1989.99)
    for pts_cell, cell_frac in sp_lagoon_parts:
        no3_ver_sources.append({
            "xy": pts_cell,
            "annual_rate_by_year": wwtp_b["load_g_n_day_by_year"],
            "rate_scale": 0.85 * cell_frac,
            "start_year": 1978.0,
            "end_year": 1990.0,
            "scen_b_mult": 0.0,
            "jitter_m": 30.0,
            "mix_m": 6.0,
            "src_region": 1,
        })
    #    (b) S. Hwy 89 / Pub Place / O Bar B / SP Village / Big Trails septics (1960..1989.99)
    h89_b = bridge_sp["hwy89_septics"]
    h89_wtot = sum(float(sc["weight"]) for sc in h89_b["subclusters"])
    for sc in h89_b["subclusters"]:
        ux, uy = tr_wgs_utm.transform(sc["center"][0], sc["center"][1])
        no3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "annual_rate_by_year": h89_b["load_g_n_day_by_year"],
            "rate_scale": float(sc["weight"]) / h89_wtot,
            "start_year": float(h89_b["start_year"]),
            "end_year": 1990.0,
            "scen_b_mult": 0.0,
            "jitter_m": float(sc.get("radius_m", 160.0)) * 0.5,
            "mix_m": 6.0,
            "src_region": 1,
        })
    #    (c) South Park unsewered WSEO DOM wells (1956..1989.99, synced to Tag 3 1990 handoff)
    sp_dom_b = bridge_sp.get("sp_unsewered_doms")
    if sp_dom_b is not None:
        sp_dom_pts = []
        for w in catalog["unsewered_dom_wells"]:
            ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
            if not (in_sp(ux, uy) and x_lo < ux < x_hi and y_lo < uy < y_hi):
                continue
            sy = int(w["year"])
            ey = int(w["sewer_cutoff_year"]) if w.get("sewer_cutoff_year") else 2037
            if sy <= 1990 and ey > 1989:
                sp_dom_pts.append((ux, uy))
        if sp_dom_pts:
            no3_ver_sources.append({
                "xy": np.array(sp_dom_pts, dtype=np.float64),
                "annual_rate_by_year": sp_dom_b["load_g_n_day_by_year"],
                "start_year": float(sp_dom_b["start_year"]),
                "end_year": 1990.0,
                "scen_b_mult": 0.0,
                "jitter_m": 45.0,
                "mix_m": 8.0,
                "src_region": 1,
            })

    # 7) FC Pre-1995 Verified Bridges: TVWSD (1969), APWSD (1972), Teton Pines (1987) (src_region=2)
    for bkey in ("tvwsd_uic", "apwsd_uic"):
        bs = bridge_fc[bkey]
        ux, uy = tr_wgs_utm.transform(bs["center"][0], bs["center"][1])
        no3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "annual_rate_by_year": bs["load_g_n_day_by_year"],
            "seasonal_weights": bs.get("seasonal_weights"),
            "start_year": float(bs["start_year"]),
            "end_year": 1995.0,
            "scen_b_mult": 0.0,
            "jitter_m": float(bs.get("spread_m", 90.0)),
            "mix_m": 8.0,
            "src_region": 2,
        })
    tp_b = bridge_fc["teton_pines_golf"]
    tp_pts = sample_polygon_utm_cells(tp_b["coords"], tr_wgs_utm, xc, yc, idom0)
    no3_ver_sources.append({
        "xy": tp_pts,
        "annual_rate_by_year": tp_b["load_g_n_day_by_year"],
        "seasonal_weights": tp_b.get("seasonal_weights"),
        "start_year": float(tp_b["start_year"]),
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 45.0,
        "mix_m": 6.0,
        "src_region": 2,
    })

    # Nitrate Estimated sources (C_est only)
    ir_mask_no3 = irrig_mask & (idom0 > 0)
    if m10b_transport:
        ir_mask_no3 = ir_mask_no3 & (q_ss_l1_2d >= 0.06) & (ref_wt["kh_3d"][0] >= 5.0)
    ir_r, ir_c = np.nonzero(ir_mask_no3)
    ir_pts_out = [(xc[c], yc[r]) for r, c in zip(ir_r, ir_c) if not in_fc_sp_or_hb(xc[c], yc[r])]
    no3_est_sources: list[dict[str, Any]] = []
    if ir_pts_out:
        no3_est_sources.append({
            "xy": np.array(ir_pts_out, dtype=np.float64),
            "weight": len(ir_pts_out) * 72.0,
            "mult_by_year": ranch_sched["valley_multiplier_by_year"],
            "start_year": 1915.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.60,
            "jitter_m": 55.0,
            "mix_m": 6.0,
            "src_region": 0,
        })
    # Antelope Flats / Mormon Row homesteads
    no3_est_sources.append({
        "xy": af_xy,
        "weight": 9_000.0,
        "mult_by_year": ranch_sched["antelope_flats_mormon_row"]["multiplier_by_year"],
        "start_year": 1915.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.60,
        "jitter_m": 60.0,
        "mix_m": 6.0,
        "src_region": 0,
    })
    # National Elk Refuge winter feedground
    no3_est_sources.append({
        "xy": elk_xy,
        "weight": float(elk_src["load_g_n_day"]),
        "seasonal_weights": elk_src["seasonal_weights"],
        "start_year": 1915.0,
        "end_year": 2037.0,
        "scen_b_mult": 1.0,
        "jitter_m": 65.0,
        "mix_m": 6.0,
        "src_region": 0,
    })
    # Historic unrecorded settlement septic/cesspool deficit
    # (SP/FC overlap fades to 0.0 by 1996; Hoback historic camps fade to 0.0 at yr >= 1956!)
    for s in catalog["historic_unrecorded_settlements"]:
        pts_s = sample_polygon_utm_cells(s["coords"], tr_wgs_utm, xc, yc, idom0)
        by_reg: dict[int, list[tuple[float, float]]] = {}
        for x, y in pts_s:
            by_reg.setdefault(region_tag_xy(float(x), float(y)), []).append((float(x), float(y)))
        for rtag, rpts in by_reg.items():
            frac_r = len(rpts) / float(len(pts_s))
            end_y = float(s["end_year"]) + 1.0
            if rtag == 3 or s["id"] == "hoback_historic_camps":
                end_y = min(end_y, 1955.0)
                rtag = 3
            no3_est_sources.append({
                "xy": np.array(rpts, dtype=np.float64),
                "weight": 750.0 * float(s["weight_share"]) * frac_r * 14.5,
                "mult_by_year": s["activity_by_year"],
                "start_year": float(s["start_year"]),
                "end_year": end_y,
                "scen_b_mult": 0.0,
                "jitter_m": 50.0,
                "mix_m": 6.0,
                "src_region": rtag,
            })
    # SP Pre-1990 Estimated Bridge: sp_ag_elk (Elk Feedground + Irrigated Ag + Flat Creek Urban Margin, src_region=1)
    sp_ag_b = bridge_sp.get("sp_ag_elk")
    if sp_ag_b is not None:
        comps = sp_ag_b.get("components") or {}
        sp_mf_mask = (
            (UX_mf >= sp_bbox_utm[0]) & (UX_mf <= sp_bbox_utm[2])
            & (UY_mf >= sp_bbox_utm[1]) & (UY_mf <= sp_bbox_utm[3])
            & (idom0 > 0)
        )
        elk_c = comps.get("elk_feedground")
        if elk_c is not None:
            sp_elk_xy = sample_polygon_utm_cells(elk_c["coords"], tr_wgs_utm, xc, yc, idom0)
            no3_est_sources.append({
                "xy": sp_elk_xy,
                "annual_rate_by_year": elk_c["load_g_n_day_by_year"],
                "seasonal_weights": elk_c.get("seasonal_weights"),
                "start_year": 1915.0,
                "end_year": 1990.0,
                "scen_b_mult": 0.0,
                "jitter_m": 55.0,
                "mix_m": 6.0,
                "src_region": 1,
            })
        ag_c = comps.get("irrigated_ag")
        if ag_c is not None:
            si_r, si_c = np.nonzero(sp_mf_mask & irrig_mask)
            if len(si_r) > 0:
                sp_irrig_xy = np.column_stack([xc[si_c], yc[si_r]])
                no3_est_sources.append({
                    "xy": sp_irrig_xy,
                    "annual_rate_by_year": ag_c["load_g_n_day_by_year"],
                    "start_year": 1915.0,
                    "end_year": 1990.0,
                    "scen_b_mult": 0.0,
                    "jitter_m": 55.0,
                    "mix_m": 6.0,
                    "src_region": 1,
                })
        urb_c = comps.get("flat_creek_urban_margin")
        if urb_c is not None:
            sp_urb_xy = sample_polygon_utm_cells(urb_c["coords"], tr_wgs_utm, xc, yc, idom0)
            no3_est_sources.append({
                "xy": sp_urb_xy,
                "annual_rate_by_year": urb_c["load_g_n_day_by_year"],
                "start_year": 1915.0,
                "end_year": 1990.0,
                "scen_b_mult": 0.0,
                "jitter_m": 50.0,
                "mix_m": 6.0,
                "src_region": 1,
            })
    # FC Pre-1995 Estimated Bridges: Livestock (1915..1994), West Bank Septics (1955..1994), Lawns (1965..1994)
    no3_est_sources.append({
        "xy": fc_live_xy,
        "annual_rate_by_year": bridge_fc["livestock"]["load_g_n_day_by_year"],
        "seasonal_weights": bridge_fc["livestock"].get("seasonal_weights"),
        "start_year": 1915.0,
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 55.0,
        "mix_m": 6.0,
        "src_region": 2,
    })
    no3_est_sources.append({
        "xy": fc_dom_xy,
        "annual_rate_by_year": bridge_fc["west_bank_septics"]["load_g_n_day_by_year"],
        "start_year": 1955.0,
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 45.0,
        "mix_m": 6.0,
        "src_region": 2,
    })
    no3_est_sources.append({
        "xy": fc_irrig_xy,
        "annual_rate_by_year": bridge_fc["west_bank_lawns"]["load_g_n_day_by_year"],
        "seasonal_weights": bridge_fc["west_bank_lawns"].get("seasonal_weights"),
        "start_year": 1965.0,
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 55.0,
        "mix_m": 6.0,
        "src_region": 2,
    })
    if m9_transport and m9_ogp_est_cohorts:
        for sy_bin, recs in sorted(m9_ogp_est_cohorts.items()):
            xy_arr = np.array([(r[0], r[1]) for r in recs], dtype=np.float64)
            w_arr = np.array([r[2] for r in recs], dtype=np.float64)
            w_sum = float(w_arr.sum())
            cdf = np.cumsum(w_arr) / w_sum
            cdf[-1] = 1.0
            no3_est_sources.append({
                "xy": xy_arr,
                "xy_cdf": cdf,
                "weight": w_sum,
                "start_year": float(sy_bin),
                "end_year": 2037.0,
                "scen_b_mult": 0.45,
                "jitter_m": 30.0,
                "mix_m": 8.0,
                "src_region": 0,
            })
    return no3_ver_sources, no3_est_sources


def build_sp_lagoon_parts(
    catalog: dict[str, Any],
    grid: Any,
    gmap: dict[str, Any],
) -> list[tuple[np.ndarray, float]]:
    """Sample South Park WWTP lagoon cells weighted by cell load weights."""
    tr_wgs_utm = gmap["tr_wgs_utm"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    lagoon_cells = catalog["bridge_sources"]["south_park_pre1990"]["sources"]["wwtp_lagoons"]["lagoon_cells_wgs84"]
    w_tot = sum(float(c["weight"]) for c in lagoon_cells)
    out: list[tuple[np.ndarray, float]] = []
    for lc in lagoon_cells:
        lon0, lon1 = float(lc["lon_min"]), float(lc["lon_max"])
        lat0, lat1 = float(lc["lat_min"]), float(lc["lat_max"])
        coords = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
        pts = sample_polygon_utm_cells(coords, tr_wgs_utm, xc, yc, idom0)
        out.append((pts, float(lc["weight"]) / w_tot))
    return out


def build_ammonia_sources(
    catalog: dict[str, Any],
    grid: Any,
    gmap: dict[str, Any],
    ref_wt: dict[str, np.ndarray],
    sp_bbox_utm: tuple[float, float, float, float],
    sp_lagoon_parts: list[tuple[np.ndarray, float]] | None = None,
    m9_transport: bool = False,
    dedup_ogp: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Shared 112-year Ammonia (NH3-N, cid=2) verified & estimated source schedules
    used identically by `main()` and `reconcile_south_park_only()`.
    Excludes South Park (`sp_bbox_utm`) post-1990 for BOTH `ver` and `est` (owned by
    `gpu_south_park_n.npz`), while providing pre-1990 `src_region=1` bridges synced to
    the 1989 -> 1990 South Park NH3 handoff.
    """
    tr_wgs_utm = gmap["tr_wgs_utm"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]
    irrig_mask = grid["irrig_mask"].astype(bool)
    x_lo, x_hi = float(xc[0] + 50.0), float(xc[-1] - 50.0)
    y_lo, y_hi = float(yc[-1] + 50.0), float(yc[0] - 50.0)
    alluv_mf = (idom0 > 0) & np.isin(zone0, [1, 2, 3, 7, 8])
    d_vad_ft_2d = ref_wt["d_vad_ft_2d"]

    census_pop = catalog["census_teton_county"]["by_year"]
    bridge_sp = catalog["bridge_sources"]["south_park_pre1990"]["sources"]
    anchors_by_id = {a["id"]: a for a in catalog["anchors"]}
    landscape_by_id = {s["id"]: s for s in catalog["historic_landscape_sources"]}

    if sp_lagoon_parts is None:
        sp_lagoon_parts = build_sp_lagoon_parts(catalog, grid, gmap)

    def in_sp(ux: float, uy: float) -> bool:
        return (sp_bbox_utm[0] <= ux <= sp_bbox_utm[2]) and (sp_bbox_utm[1] <= uy <= sp_bbox_utm[3])

    sew78 = anchors_by_id["toj_pre1978_sewer"]
    sew78_ux, sew78_uy = tr_wgs_utm.transform(sew78["lon"], sew78["lat"])
    sew78_xy = np.array([[sew78_ux, sew78_uy]], dtype=np.float64)
    pop_1977 = float(census_pop["1977"])
    sew78_mult = {
        str(y): (float(census_pop[str(y)]) / pop_1977 if 1919 <= y <= 1977 else 0.0)
        for y in range(1915, 2037)
    }

    elk_src = landscape_by_id["elk_refuge_feedground"]
    elk_xy = sample_polygon_utm_cells(elk_src["coords"], tr_wgs_utm, xc, yc, idom0, extra_mask=alluv_mf)
    wwtp_b = bridge_sp["wwtp_lagoons"]

    nh3_ver_sources: list[dict[str, Any]] = []
    for u in catalog["uics"]:
        if "ammonia" not in u["contaminants"] or u["modeled_in"] != "valley_rwpt" or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        if in_sp(ux, uy):
            continue
        nh3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": 1400.0 if u["load_tier"] == "high" else 320.0,
            "start_year": float(u["start_year"]),
            "end_year": float(u["end_year"]),
            "scen_b_mult": 0.40,
            "jitter_m": 40.0,
            "mix_m": 5.0,
            "src_region": 0,
        })
    for wy in catalog["wypdes"]:
        if wy["permit_no"] == "WY0095320":
            ux, uy = tr_wgs_utm.transform(wy["lon"], wy["lat"])
            nh3_ver_sources.append({
                "xy": np.array([[ux, uy]], dtype=np.float64),
                "weight": 1100.0,
                "start_year": float(wy["start_year"]),
                "end_year": 2037.0,
                "scen_b_mult": 0.45,
                "jitter_m": 40.0,
                "mix_m": 5.0,
                "src_region": 0,
            })
    # Pre-1978 Town Flat Creek raw sewage NH3 (1919..1977 -> shuts off at 1978.0!)
    nh3_ver_sources.append({
        "xy": sew78_xy,
        "weight": 5400.0,
        "mult_by_year": sew78_mult,
        "start_year": 1919.0,
        "end_year": 1978.0,
        "scen_b_mult": 0.0,
        "jitter_m": 55.0,
        "mix_m": 5.0,
        "src_region": 0,
    })
    # SP Pre-1990 WWTP Lagoon NH3 Bridge (1978..1989.99, calibrated smoothly to 1990 SP handoff, src_region=1)
    for pts_cell, cell_frac in sp_lagoon_parts:
        nh3_ver_sources.append({
            "xy": pts_cell,
            "annual_rate_by_year": wwtp_b["load_g_n_day_by_year"],
            "rate_scale": 8.5 * cell_frac,
            "start_year": 1978.0,
            "end_year": 1990.0,
            "scen_b_mult": 0.0,
            "jitter_m": 28.0,
            "mix_m": 4.5,
            "src_region": 1,
        })

    # Estimated ammonia: shallow-WT unsewered WSEO DOM outside SP + pre-1990 SP bridges + pre-1975 settlements + Elk Refuge
    nh3_est_sources: list[dict[str, Any]] = []
    ogp_nh3_out = [d for d in (dedup_ogp or []) if (not in_sp(d["ux"], d["uy"])) and d["dtw_ft"] < 14.0] if m9_transport else []
    ogp_nh3_tree = cKDTree(np.array([(d["ux"], d["uy"]) for d in ogp_nh3_out], dtype=np.float64)) if ogp_nh3_out else None
    sh_dom_cohorts_out: dict[tuple[int, int], list[tuple[float, float]]] = {}
    sh_dom_cohorts_sp_pre90: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        c_i = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_i = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        if d_vad_ft_2d[r_i, c_i] < 14.0 and idom0[r_i, c_i] > 0:
            sy = max(1915, min(2026, int(w["year"])))
            sy_bin = (sy // 4) * 4
            ey = int(w["sewer_cutoff_year"]) if w.get("sewer_cutoff_year") else 2037
            if in_sp(ux, uy):
                # SP est is owned by gpu_south_park_n post-1990 -> pre-1990 src_region=1 bridge ONLY!
                if sy < 1990:
                    ey_sp = min(ey, 1990)
                    if sy_bin < ey_sp:
                        sh_dom_cohorts_sp_pre90.setdefault((sy_bin, ey_sp), []).append((ux, uy))
                continue
            if m9_transport and ogp_nh3_tree is not None and w.get("origin") == "wseo_dom_proxy":
                if float(ogp_nh3_tree.query([ux, uy])[0]) <= 260.0:
                    continue
            sh_dom_cohorts_out.setdefault((sy_bin, ey), []).append((ux, uy))
    for (sy_bin, ey), pts in sh_dom_cohorts_out.items():
        nh3_est_sources.append({
            "xy": np.array(pts, dtype=np.float64),
            "weight": len(pts) * 85.0,
            "start_year": float(sy_bin),
            "end_year": float(ey),
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 4.0,
            "src_region": 0,
        })
    if m9_transport and ogp_nh3_out:
        nh3_est_sources.append({
            "xy": np.array([(d["ux"], d["uy"]) for d in ogp_nh3_out], dtype=np.float64),
            "weight": len(ogp_nh3_out) * 85.0 * 0.85,
            "start_year": 1984.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 35.0,
            "mix_m": 4.0,
            "src_region": 0,
        })
    for (sy_bin, ey_sp), pts in sh_dom_cohorts_sp_pre90.items():
        nh3_est_sources.append({
            "xy": np.array(pts, dtype=np.float64),
            "weight": len(pts) * 45.0,
            "start_year": float(sy_bin),
            "end_year": float(ey_sp),
            "scen_b_mult": 0.0,
            "jitter_m": 45.0,
            "mix_m": 4.0,
            "src_region": 1,
        })

    # SP Pre-1990 Estimated NH3 Bridge: sp_ag_elk shallow NH3 (Elk Feedground + shallow SP irrigated ag, src_region=1)
    sp_ag_b = bridge_sp.get("sp_ag_elk")
    if sp_ag_b is not None:
        comps = sp_ag_b.get("components") or {}
        elk_c = comps.get("elk_feedground")
        if elk_c is not None:
            sp_elk_xy = sample_polygon_utm_cells(elk_c["coords"], tr_wgs_utm, xc, yc, idom0)
            nh3_est_sources.append({
                "xy": sp_elk_xy,
                "weight": float(elk_c.get("nh3_shallow_g_n_day_1990", 140.0)),
                "seasonal_weights": elk_c.get("seasonal_weights"),
                "start_year": 1915.0,
                "end_year": 1990.0,
                "scen_b_mult": 0.0,
                "jitter_m": 55.0,
                "mix_m": 4.0,
                "src_region": 1,
            })
        UX_mf, UY_mf = np.meshgrid(xc, yc)
        sp_sh_ag = (
            (UX_mf >= sp_bbox_utm[0]) & (UX_mf <= sp_bbox_utm[2])
            & (UY_mf >= sp_bbox_utm[1]) & (UY_mf <= sp_bbox_utm[3])
            & (idom0 > 0) & irrig_mask & (d_vad_ft_2d < 14.0)
        )
        sa_r, sa_c = np.nonzero(sp_sh_ag)
        if len(sa_r) > 0:
            nh3_est_sources.append({
                "xy": np.column_stack([xc[sa_c], yc[sa_r]]),
                "weight": 120.0,
                "start_year": 1915.0,
                "end_year": 1990.0,
                "scen_b_mult": 0.0,
                "jitter_m": 55.0,
                "mix_m": 4.0,
                "src_region": 1,
            })

    for s in catalog["historic_unrecorded_settlements"]:
        pts_s = sample_polygon_utm_cells(s["coords"], tr_wgs_utm, xc, yc, idom0)
        sh_pts = []
        for x, y in pts_s:
            c_i = int(np.clip(round((x - xc[0]) / 100.0), 0, len(xc) - 1))
            r_i = int(np.clip(round((yc[0] - y) / 100.0), 0, len(yc) - 1))
            if d_vad_ft_2d[r_i, c_i] < 16.0:
                sh_pts.append((float(x), float(y)))
        if sh_pts:
            cx_u, cy_u = tr_wgs_utm.transform(s["center"][0], s["center"][1])
            is_sp_reg = in_sp(cx_u, cy_u)
            end_y = float(s["end_year"]) + 1.0
            if is_sp_reg:
                end_y = min(end_y, 1990.0)
            nh3_est_sources.append({
                "xy": np.array(sh_pts, dtype=np.float64),
                "weight": 750.0 * float(s["weight_share"]) * 18.0,
                "mult_by_year": s["activity_by_year"],
                "start_year": float(s["start_year"]),
                "end_year": end_y,
                "scen_b_mult": 0.0,
                "jitter_m": 45.0,
                "mix_m": 4.0,
                "src_region": 1 if is_sp_reg else 0,
            })
    nh3_est_sources.append({
        "xy": elk_xy,
        "weight": 900.0,
        "seasonal_weights": elk_src["seasonal_weights"],
        "start_year": 1915.0,
        "end_year": 2037.0,
        "scen_b_mult": 1.0,
        "jitter_m": 60.0,
        "mix_m": 4.0,
        "src_region": 0,
    })
    return nh3_ver_sources, nh3_est_sources


def compute_hoback_parity_entry(
    ver_no3: np.ndarray,
    est_no3: np.ndarray,
    gmap: dict[str, Any],
    fus_info: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Compute Hoback Junction 2026 parity metrics & verify CSM core + phantom canyon-wall gates."""
    hb_bbox = fus_info["hb_bbox_utm"]
    hb_mask = (
        (gmap["UX"] >= hb_bbox[0]) & (gmap["UX"] <= hb_bbox[2])
        & (gmap["UY"] >= hb_bbox[1]) & (gmap["UY"] <= hb_bbox[3])
    )
    csm_box = (
        (gmap["LAT"] >= 43.318) & (gmap["LAT"] <= 43.329)
        & (gmap["LON"] >= -110.735) & (gmap["LON"] <= -110.727)
    )
    v26_l1 = ver_no3[T_2026_IDX, 0]
    h26_l1 = v26_l1 + est_no3[T_2026_IDX, 0]
    v26_ws = ver_no3[T_2026_IDX, 3]
    h26_ws = v26_ws + est_no3[T_2026_IDX, 3]

    hb_fused_ver_l1 = float(v26_l1[hb_mask].max())
    hb_fused_hol_l1 = float(h26_l1[hb_mask].max())
    hb_fused_hol_ws = float(h26_ws[hb_mask].max())
    csm_hol_l1 = float(h26_l1[csm_box].max())
    csm_hol_ws = float(h26_ws[csm_box].max())

    # Old phantom canyon wall (43.3361, -110.7277)
    mxp, myp = gmap["tr_wgs_3857"].transform(-110.7277, 43.3361)
    cp = int(math.floor((mxp - X_MIN_3857) / DX))
    rp = int(math.floor((Y_MAX_3857 - myp) / DY))
    phantom_hol_l1 = float(h26_l1[rp, cp])

    ver_ref = float(fus_info["hb_ver_l1_ref"])
    ver_parity_ok = abs(hb_fused_ver_l1 - ver_ref) / max(abs(ver_ref), 1e-9) <= 0.005
    hb_ok = bool(
        ver_parity_ok
        and (10.0 <= csm_hol_l1 < 30.0)
        and (csm_hol_ws >= 10.0)
        and (phantom_hol_l1 < 1.0)
    )
    hb_j = fus_info["hb_j"]
    entry = {
        "submodel_file": "gpu_hoback_nitrate.npz",
        "summary_file": "gpu_hoback_nitrate.json",
        "dx_m": 25.0,
        "years_span": "1955-2036",
        "submodel_2026_ver_l1_excess_peak_mgL": round(ver_ref, 3),
        "valley_fused_2026_ver_l1_excess_peak_mgL": round(hb_fused_ver_l1, 3),
        "submodel_2026_hol_l1_excess_peak_mgL": round(float(fus_info["hb_hol_l1_ref"]), 3),
        "valley_fused_2026_hol_l1_excess_peak_mgL": round(hb_fused_hol_l1, 3),
        "submodel_2026_hol_ws_excess_peak_mgL": round(float(fus_info["hb_hol_ws_ref"]), 3),
        "valley_fused_2026_hol_ws_excess_peak_mgL": round(hb_fused_hol_ws, 3),
        "csm_bench_2026_hol_l1_peak_mgL": round(csm_hol_l1, 3),
        "csm_bench_2026_hol_ws_peak_mgL": round(csm_hol_ws, 3),
        "phantom_canyon_wall_2026_hol_l1_mgL": round(phantom_hol_l1, 4),
        "submodel_2036_ab_csm_drop_pct": hb_j["calibration_benchmarks"]["2036_ab_remediation"]["csm_service_peak_drop_pct"],
        "zero_dilution_verified": hb_ok,
    }
    return entry, hb_ok


def reconcile_nitrate_only(tier2_fmt: str = "VPH2") -> None:
    """
    Fast Wave 2 reconciliation path (--reconcile-nitrate-only):
      1. Fuse Fish Creek + South Park + Hoback Junction (gpu_hoback_nitrate.npz, 1955-2036)
      2. Run ONLY no3_ver + no3_est 2-Half GPU RWPT (< 45 s on RTX GPU) with deterministic seeds
      3. Regenerate data/plumes/hist_nitrate.bin (VPH2) without touching hist_{pfas,ammonia,benzene,pesticides,ecoli}.bin
      4. Patch ONLY cid=0 in data/valley_plumes_2026_init.bin (VPL1), asserting byte-exact SHA-256 for cid=1..5
      5. Reconcile ONLY nitrate fields + calibration_parity['hoback_junction_nitrate'] + wqp_validation['nitrate_n']
         + rwpt_diagnostics['nitrate'] + binary_manifest + export_stats + historical_invariants + harvest_qa
         in data/valley_30yr_summary.json while preserving all other 5 contaminants untouched.
    """
    t0 = time.perf_counter()
    assert torch is not None and torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Wave 2: Reconcile Nitrate-Only + Hoback Sub-Model Splice ({gpu_name}) ===")

    with open(CATALOG_1915_JSON) as f:
        catalog = json.load(f)
    grid = np.load(GRID_NPZ)
    gmap = build_grid_mapping(grid)
    ref_wt = compute_invariant_reference_wt(grid, gmap)

    active = gmap["active"]
    active_flat = gmap["active_flat"]
    tr_utm_3857 = gmap["tr_utm_3857"]
    tr_wgs_3857 = gmap["tr_wgs_3857"]
    ws_weights_38 = gmap["ws_weights"]

    ver_no3 = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
    est_no3 = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)

    # 1. Zero-dilution sub-model fusion (FC + SP + HB)
    print("\n--- Phase 1: Nitrate Sub-Model Fusion (Fish Creek + South Park + Hoback) ---")
    fus_info = fuse_nitrate_submodels(ver_no3, est_no3, tr_utm_3857, active_flat, ver_nh3=None)
    fc_bbox_utm = fus_info["fc_bbox_utm"]
    sp_bbox_utm = fus_info["sp_bbox_utm"]
    hb_bbox_utm = fus_info["hb_bbox_utm"]

    fc_pre_max = float(ver_no3[T_2026_IDX, 0][gmap["LON"] < -110.805].max())
    sp_pre_max = float(ver_no3[T_2026_IDX, 0][(gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)].max())
    sp_pre_area2 = float(((ver_no3[T_2026_IDX, 3] >= 2.0) & (gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)).sum() * PIXEL_AREA_KM2)

    # 2. Build nitrate source schedules & run ONLY no3_ver + no3_est across Half 1 & Half 2
    print("\n--- Phase 2: Valley Nitrate 2-Half GPU RWPT (no3_ver + no3_est) ---")
    _, step_yr_frac, step_yr_int, step_qtr_1_4 = build_global_step_calendar()
    no3_ver_sources, no3_est_sources = build_nitrate_sources(
        catalog, grid, gmap, ref_wt, fc_bbox_utm, sp_bbox_utm, hb_bbox_utm
    )
    r_no3_z = np.ones(10, dtype=np.float32)
    plan_ver = RWPTTrackPlan(
        "nitrate", "ver", no3_ver_sources, "stratified",
        n_pool=1_400_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
        retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
        default_b_mult=0.50, ws_weights_38=ws_weights_38,
        step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
        conc_cap=35.0, rng_seed=101,
    )
    plan_est = RWPTTrackPlan(
        "nitrate", "est", no3_est_sources, "stratified",
        n_pool=700_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
        retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
        default_b_mult=0.60, ws_weights_38=ws_weights_38,
        step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
        conc_cap=3.5, rng_seed=111,
    )

    ctx_h1 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF1_NPZ, slice(0, 256), "Half-1 1915-1978")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    plan_ver.run_half1(ctx_h1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    plan_est.run_half1(ctx_h1)
    del ctx_h1
    gc.collect()
    torch.cuda.empty_cache()

    ctx_h2 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF2_NPZ, slice(1, 233), "Half-2 1979-2036")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    plan_ver.run_half2(ctx_h2)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    plan_est.run_half2(ctx_h2)
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    assert peak_vram_gib < 4.10, f"Peak VRAM {peak_vram_gib:.2f} GiB exceeded 4.1 GiB contract!"
    del ctx_h2
    gc.collect()
    torch.cuda.empty_cache()

    # Fuse valley RWPT complement with sub-models (np.maximum preserves zero-dilution parity)
    ver_no3 = np.maximum(ver_no3, plan_ver.conc)
    est_no3 = np.maximum(est_no3, plan_est.conc)
    assert np.isfinite(ver_no3).all() and np.isfinite(est_no3).all()
    no3_dry_stalled = max(plan_ver.dry_stalled_max, plan_est.dry_stalled_max)
    assert no3_dry_stalled == 0, f"Dry-L1 stall invariant violated: {no3_dry_stalled}"

    # Verify sub-model parity
    fc_post_max = float(ver_no3[T_2026_IDX, 0][gmap["LON"] < -110.805].max())
    sp_post_max = float(ver_no3[T_2026_IDX, 0][(gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)].max())
    assert abs(fc_post_max - fc_pre_max) < 1e-3, f"FC parity drift: {fc_pre_max} vs {fc_post_max}"
    assert abs(sp_post_max - sp_pre_max) < 1e-3, f"SP parity drift: {sp_pre_max} vs {sp_post_max}"
    fc_ok = abs(fc_post_max - fus_info["fc_ref"]) / max(abs(fus_info["fc_ref"]), 1e-9) <= 0.005
    sp_no3_ok = abs(sp_post_max - fus_info["sp_no3_ref"]) / max(abs(fus_info["sp_no3_ref"]), 1e-9) <= 0.005
    hb_parity, hb_ok = compute_hoback_parity_entry(ver_no3, est_no3, gmap, fus_info)
    print("  Hoback 2026 parity:", json.dumps(hb_parity, indent=2))
    assert fc_ok and sp_no3_ok and hb_ok, f"Parity check failed: fc={fc_ok} sp={sp_no3_ok} hb={hb_ok}"

    # 3. Quantize & write Tier 2 hist_nitrate.bin (VPH2) + patch Tier 1 VPL1 cid=0 ONLY
    print(f"\n--- Phase 3: Quantize Nitrate -> {tier2_fmt} + Byte-Exact VPL1 cid=0 Patch ---")
    no3_cinfo = CONTAMINANTS[0]
    c_min, c_max = float(no3_cinfo["c_min"]), float(no3_cinfo["c_max"])
    q_hist_no3 = np.zeros((N_STEPS_STD, 4, 2, NY, NX), dtype=np.uint8)
    for s in range(N_STEPS_STD):
        for h in range(4):
            cv = ver_no3[s, h]
            ct = cv + est_no3[s, h]
            q_hist_no3[s, h, 0] = quantize_log10(cv, c_min, c_max, active)
            q_hist_no3[s, h, 1] = quantize_log10(ct, c_min, c_max, active)

    out_no3_bin = PLUMES_DIR / "hist_nitrate.bin"
    if tier2_fmt == "VPH2":
        meta_no3_t2 = write_tier2_vph2(out_no3_bin, no3_cinfo, q_hist_no3)
    else:
        meta_no3_t2 = write_tier2_vph1(out_no3_bin, no3_cinfo, q_hist_no3)
    print(
        f"  Wrote {out_no3_bin.name} ({tier2_fmt}): n_steps={meta_no3_t2['n_steps']} | "
        f"raw={meta_no3_t2['raw_bytes']:,} B | gzip={meta_no3_t2['gzip_bytes']:,} B | runs={meta_no3_t2['total_runs']:,}"
    )

    meta_t1, sha_before, sha_after = patch_vpl1_replace_cid(OUT_INIT_BIN, 0, q_hist_no3[T_2026_IDX])
    print(
        f"  Patched VPL1 {OUT_INIT_BIN.name} (cid=0 replaced): raw={meta_t1['raw_bytes']:,} B, "
        f"gzip={meta_t1['gzip_bytes']:,} B, total_runs={meta_t1['total_runs']:,}"
    )
    for cid in (1, 2, 3, 4, 5):
        assert sha_before[cid] == sha_after[cid], f"VPL1 cid={cid} SHA-256 drifted!"
        print(f"    cid={cid} ({CONTAMINANTS[cid]['id']:10s}): SHA-256 preserved = {sha_after[cid]}")
    assert meta_t1["raw_bytes"] < 1_500_000
    assert meta_t1["gzip_bytes"] < 550_000

    # 4. Reconcile data/valley_30yr_summary.json (nitrate fields ONLY; other 5 contaminants preserved!)
    print("\n--- Phase 4: Reconciling valley_30yr_summary.json (Nitrate-Only) ---")
    summary = json.loads(OUT_SUMMARY_JSON.read_text(encoding="utf-8"))

    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)
    w_r38, w_c38, w_yr = [], [], []
    for ft in wells_gj["features"]:
        lon, lat = ft["geometry"]["coordinates"][:2]
        mx, my = tr_wgs_3857.transform(lon, lat)
        c_i = int(math.floor((mx - X_MIN_3857) / DX))
        r_i = int(math.floor((Y_MAX_3857 - my) / DY))
        if 0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]:
            w_r38.append(r_i)
            w_c38.append(c_i)
            pd_s = str(ft["properties"].get("priority_date") or "2000")
            w_yr.append(int(pd_s[:4]) if len(pd_s) >= 4 and pd_s[:4].isdigit() else 2000)
    w_r38_arr = np.array(w_r38, dtype=np.int64)
    w_c38_arr = np.array(w_c38, dtype=np.int64)
    w_yr_arr = np.array(w_yr, dtype=np.int32)

    adv, mcl = float(no3_cinfo["c_adv"]), float(no3_cinfo["c_mcl"])

    def compute_no3_metrics(slot: int, yr: int) -> dict[str, Any]:
        w_exist = w_yr_arr <= min(yr, 2026)
        wr_y = w_r38_arr[w_exist]
        wc_y = w_c38_arr[w_exist]
        v_l1 = ver_no3[slot, 0]
        v_ws = ver_no3[slot, 3]
        h_l1 = v_l1 + est_no3[slot, 0]
        h_ws = v_ws + est_no3[slot, 3]
        v_any = np.maximum(v_l1, v_ws)
        h_any = np.maximum(h_l1, h_ws)
        return {
            "ver_area_gt_adv_km2": round(float(((v_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
            "ver_area_gt_mcl_km2": round(float(((v_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
            "hol_area_gt_adv_km2": round(float(((h_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
            "hol_area_gt_mcl_km2": round(float(((h_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
            "ver_wells_gt_adv": int((v_ws[wr_y, wc_y] >= adv).sum()),
            "ver_wells_gt_mcl": int((v_ws[wr_y, wc_y] >= mcl).sum()),
            "hol_wells_gt_adv": int((h_ws[wr_y, wc_y] >= adv).sum()),
            "hol_wells_gt_mcl": int((h_ws[wr_y, wc_y] >= mcl).sum()),
            "ver_peak_l1": round(float(v_l1[active].max()), 3),
            "hol_peak_l1": round(float(h_l1[active].max()), 3),
        }

    for row in summary["annual_history_1915_2026"]:
        yr = int(row["year"])
        row["contaminants"]["nitrate"] = compute_no3_metrics(yr - START_YEAR, yr)
    summary["annual_history_1996_2026"] = summary["annual_history_1915_2026"][81:]
    for i, row in enumerate(summary["annual_scenario_a_2027_2036"]):
        yr = int(row["year"])
        row["contaminants"]["nitrate"] = compute_no3_metrics(112 + i, yr)
    for i, row in enumerate(summary["annual_scenario_b_2027_2036"]):
        yr = int(row["year"])
        row["contaminants"]["nitrate"] = compute_no3_metrics(122 + i, yr)

    # WQP Spearman validation for nitrate_n ONLY
    with open(WQ_GEOJSON) as f:
        wq_gj = json.load(f)
    obs_vals, mod_ver_vals, mod_hol_vals = [], [], []
    for ft in wq_gj["features"]:
        m = (ft["properties"].get("metrics") or {}).get("nitrate_n")
        if not m or m.get("median") is None:
            continue
        lon, lat = ft["geometry"]["coordinates"][:2]
        mx, my = tr_wgs_3857.transform(lon, lat)
        c_i = int(math.floor((mx - X_MIN_3857) / DX))
        r_i = int(math.floor((Y_MAX_3857 - my) / DY))
        if not (0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]):
            continue
        r0, r1 = max(0, r_i - 1), min(NY, r_i + 2)
        c0, c1 = max(0, c_i - 1), min(NX, c_i + 2)
        obs_vals.append(float(m["median"]))
        mod_ver_vals.append(float(ver_no3[T_2026_IDX, 0, r0:r1, c0:c1].max()) + 0.14)
        mod_hol_vals.append(float((ver_no3[T_2026_IDX, 0, r0:r1, c0:c1] + est_no3[T_2026_IDX, 0, r0:r1, c0:c1]).max()) + 0.14)
    if len(obs_vals) >= 5:
        rho_v, p_v = spearmanr(obs_vals, mod_ver_vals)
        rho_h, p_h = spearmanr(obs_vals, mod_hol_vals)
        summary.setdefault("wqp_validation", {})["nitrate_n"] = {
            "n_stations_active_grid": len(obs_vals),
            "spearman_rho_verified": round(float(rho_v) if np.isfinite(rho_v) else 0.0, 4),
            "p_value_verified": round(float(p_v) if np.isfinite(p_v) else 1.0, 4),
            "spearman_rho_holistic": round(float(rho_h) if np.isfinite(rho_h) else 0.0, 4),
            "p_value_holistic": round(float(p_h) if np.isfinite(p_h) else 1.0, 4),
            "obs_median_range": [round(min(obs_vals), 3), round(max(obs_vals), 3)],
            "mod_holistic_range": [round(min(mod_hol_vals), 3), round(max(mod_hol_vals), 3)],
        }

    # RWPT diagnostics for nitrate ONLY
    summary.setdefault("rwpt_diagnostics", {})["nitrate"] = {
        "mode": "stratified_multi_era",
        "n_particles_ver": plan_ver.n_buf,
        "n_particles_est": plan_est.n_buf,
        "dt_days": DT_STD,
        "dry_stalled_max": no3_dry_stalled,
        "runtime_s": round(plan_ver.runtime_s + plan_est.runtime_s, 2),
    }

    # Calibration parity: update hoback_junction_nitrate & refresh FC/SP nitrate peaks
    cp_map = summary.setdefault("calibration_parity", {})
    if isinstance(cp_map.get("fish_creek_nitrate"), dict):
        cp_map["fish_creek_nitrate"]["valley_fused_2026_l1_excess_peak_mgL"] = round(fc_post_max, 3)
        cp_map["fish_creek_nitrate"]["zero_dilution_verified"] = fc_ok
    if isinstance(cp_map.get("south_park_nitrate_ammonia"), dict):
        cp_map["south_park_nitrate_ammonia"]["valley_fused_2026_no3_l1_peak_mgL"] = round(sp_post_max, 3)
        cp_map["south_park_nitrate_ammonia"]["valley_fused_2026_no3_ws_area_gt2_km2"] = round(sp_pre_area2, 3)
    cp_map["hoback_junction_nitrate"] = hb_parity

    # Binary manifest & export stats
    bm = summary.setdefault("binary_manifest", {})
    bm["tier1"] = meta_t1
    bm.setdefault("tier2", {})["nitrate"] = meta_no3_t2
    total_vph2_raw = sum(int(m["raw_bytes"]) for m in bm["tier2"].values())
    total_vph2_gz = sum(int(m["gzip_bytes"]) for m in bm["tier2"].values())
    site_raw_len = int((bm.get("benzene_site_plumes") or {}).get("raw_bytes", 0))
    est_tablet_ram = total_vph2_raw + site_raw_len + 4_000_000

    exp = summary.setdefault("export_stats", {})
    exp["tier1_raw_bytes"] = meta_t1["raw_bytes"]
    exp["tier1_gzip_bytes"] = meta_t1["gzip_bytes"]
    exp["tier2_total_raw_bytes"] = total_vph2_raw
    exp["tier2_total_gzip_bytes"] = total_vph2_gz
    exp["estimated_tablet_ram_bytes"] = est_tablet_ram
    if exp.get("vph1_baseline_raw_bytes"):
        exp["vph2_raw_reduction_factor"] = round(exp["vph1_baseline_raw_bytes"] / max(1, total_vph2_raw), 2)
    if exp.get("vph1_baseline_gzip_bytes"):
        exp["vph2_gzip_reduction_factor"] = round(exp["vph1_baseline_gzip_bytes"] / max(1, total_vph2_gz), 2)

    # Historical invariants & seam checks (nitrate + hoback seam only; preserve others)
    sp_mask_38 = (gmap["UX"] >= sp_bbox_utm[0]) & (gmap["UX"] <= sp_bbox_utm[2]) & (gmap["UY"] >= sp_bbox_utm[1]) & (gmap["UY"] <= sp_bbox_utm[3])
    fc_mask_38 = (gmap["UX"] >= fc_bbox_utm[0]) & (gmap["UX"] <= fc_bbox_utm[2]) & (gmap["UY"] >= fc_bbox_utm[1]) & (gmap["UY"] <= fc_bbox_utm[3])
    hb_mask_38 = (gmap["UX"] >= hb_bbox_utm[0]) & (gmap["UX"] <= hb_bbox_utm[2]) & (gmap["UY"] >= hb_bbox_utm[1]) & (gmap["UY"] <= hb_bbox_utm[3])

    inv = summary.setdefault("historical_invariants", {})
    inv["total_vph2_raw_bytes"] = total_vph2_raw
    inv["total_vph2_gzip_bytes"] = total_vph2_gz
    inv["estimated_tablet_ram_bytes"] = est_tablet_ram
    inv["zero_dilution_parity_all"] = bool(
        all(bool(v.get("zero_dilution_verified")) for v in cp_map.values() if isinstance(v, dict) and "zero_dilution_verified" in v)
    )
    inv["hoback_submodel_spliced"] = True
    sc = inv.setdefault("seam_checks", {})
    h12 = sc.setdefault("half1_to_half2_1978_to_1979", {})
    h12["nitrate_hol_area_gt2_1978_km2"] = round(float(((ver_no3[63, 0] + est_no3[63, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3)
    h12["nitrate_hol_area_gt2_1979_km2"] = round(float(((ver_no3[64, 0] + est_no3[64, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3)
    sp_sc = sc.setdefault("south_park_1989_to_1990", {})
    sp_sc["sp_no3_hol_peak_1989_mgL"] = round(float((ver_no3[74, 0] + est_no3[74, 0])[sp_mask_38].max()), 3)
    sp_sc["sp_no3_ver_peak_1989_mgL"] = round(float(ver_no3[74, 0][sp_mask_38].max()), 3)
    sp_sc["sp_no3_ver_peak_1990_mgL"] = round(float(ver_no3[75, 0][sp_mask_38].max()), 3)
    fc_sc = sc.setdefault("fish_creek_1994_to_1995_to_1996", {})
    fc_sc["fc_no3_ver_peak_1994_mgL"] = round(float(ver_no3[79, 0][fc_mask_38].max()), 3)
    fc_sc["fc_no3_hol_peak_1994_mgL"] = round(float((ver_no3[79, 0] + est_no3[79, 0])[fc_mask_38].max()), 3)
    fc_sc["fc_no3_ver_peak_1995_mgL"] = round(float(ver_no3[80, 0][fc_mask_38].max()), 3)
    fc_sc["fc_no3_ver_peak_1996_mgL"] = round(float(ver_no3[81, 0][fc_mask_38].max()), 3)
    sc["hoback_1954_to_1955_to_1956"] = {
        "hb_no3_hol_peak_1954_mgL": round(float((ver_no3[39, 0] + est_no3[39, 0])[hb_mask_38].max()), 3),
        "hb_no3_ver_peak_1955_mgL": round(float(ver_no3[40, 0][hb_mask_38].max()), 3),
        "hb_no3_hol_peak_1955_mgL": round(float((ver_no3[40, 0] + est_no3[40, 0])[hb_mask_38].max()), 3),
        "hb_no3_ver_peak_1956_mgL": round(float(ver_no3[41, 0][hb_mask_38].max()), 3),
        "hb_no3_hol_peak_1956_mgL": round(float((ver_no3[41, 0] + est_no3[41, 0])[hb_mask_38].max()), 3),
    }

    # Update harvest_qa from Wave 1 sources_catalog_1915.json
    summary["harvest_qa"] = catalog["harvest_qa"]

    # Ensure relative source_qa_file path (no host /hd2/ path leakage)
    if isinstance(summary.get("hydrology_1915_1978"), dict):
        sq = str(summary["hydrology_1915_1978"].get("source_qa_file") or "")
        if sq.startswith("/hd2/") or sq.startswith("/srv/work/"):
            summary["hydrology_1915_1978"]["source_qa_file"] = Path(sq).name

    summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    out_text = json.dumps(summary, indent=2) + "\n"

    # Hygiene assertions
    assert "/hd2/" not in out_text and "/srv/work/" not in out_text, "Host path leaked into valley_30yr_summary.json!"
    assert "tetonscroll" not in out_text.lower() and "tscroll" not in out_text.lower(), "Forbidden token in summary JSON!"
    assert "3878.5" not in out_text and "3,878.5" not in out_text, "Stale 3878.5 in summary JSON!"

    OUT_SUMMARY_JSON.write_text(out_text, encoding="utf-8")
    m26 = summary["annual_history_1915_2026"][-1]["contaminants"]["nitrate"]
    print(
        f"  Reconciled {OUT_SUMMARY_JSON.name} in {time.perf_counter() - t0:.2f}s | "
        f"2026 NO3: ver>adv={m26['ver_area_gt_adv_km2']} km2 ({m26['ver_wells_gt_adv']} wells), "
        f"hol>adv={m26['hol_area_gt_adv_km2']} km2 ({m26['hol_wells_gt_adv']} wells), "
        f"ver_peak={m26['ver_peak_l1']} mg/L, hol_peak={m26['hol_peak_l1']} mg/L"
    )


def reconcile_south_park_only(
    tier2_fmt: str = "VPH2",
    m10_transport: bool = False,
    m10b_transport: bool = False,
) -> None:
    """
    Fast Wave 2 reconciliation path (--reconcile-south-park-only):
      1. Fuse Fish Creek + South Park (4 explicit horizons ver+est, NO3+NH3) + Hoback Junction
      2. Run ONLY 4 GPU plans across Half 1 & Half 2 (no3_ver, no3_est, nh3_ver, nh3_est)
         with ammonia_ws_eq_l1=False, deterministic SEED, VRAM < 4.10 GiB, dry_stalled == 0
      3. Verify < 0.5% zero-dilution parity on FC, SP NO3 (L1+WS), SP NH3 (L1+WS), Hoback,
         AND assert NH3 WS != L1 (> 0.1 mg/L difference)
      4. Regenerate ONLY data/plumes/hist_nitrate.bin (cid=0) and hist_ammonia.bin (cid=2) (VPH2)
      5. Patch ONLY cid=0 and cid=2 in data/valley_plumes_2026_init.bin (VPL1), asserting
         100% byte-identical SHA-256 on cid in (1, 3, 4, 5) before vs after patching
      6. Reconcile ONLY nitrate + ammonia fields in data/valley_30yr_summary.json while
         preserving pfas, benzene, pesticides, and ecoli untouched.
    """
    t0 = time.perf_counter()
    assert torch is not None and torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Wave 2: Reconcile South Park NO3 + NH3 Only ({gpu_name}) ===")

    with open(CATALOG_1915_JSON) as f:
        catalog = json.load(f)
    grid = np.load(GRID_NPZ)
    gmap = build_grid_mapping(grid)
    ref_wt = compute_invariant_reference_wt(grid, gmap)

    active = gmap["active"]
    active_flat = gmap["active_flat"]
    tr_utm_3857 = gmap["tr_utm_3857"]
    tr_wgs_3857 = gmap["tr_wgs_3857"]
    ws_weights_38 = gmap["ws_weights"]

    ver_no3 = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
    est_no3 = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
    ver_nh3 = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
    est_nh3 = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)

    # 1. Zero-dilution sub-model fusion (FC + SP [NO3+NH3, 4 explicit horizons ver+est] + HB)
    print("\n--- Phase 1: Sub-Model Fusion (Fish Creek + South Park NO3/NH3 + Hoback) ---")
    fus_info = fuse_nitrate_submodels(
        ver_no3, est_no3, tr_utm_3857, active_flat, ver_nh3=ver_nh3, est_nh3=est_nh3
    )
    fc_bbox_utm = fus_info["fc_bbox_utm"]
    sp_bbox_utm = fus_info["sp_bbox_utm"]
    hb_bbox_utm = fus_info["hb_bbox_utm"]

    sp_mask_38 = (
        (gmap["UX"] >= sp_bbox_utm[0]) & (gmap["UX"] <= sp_bbox_utm[2])
        & (gmap["UY"] >= sp_bbox_utm[1]) & (gmap["UY"] <= sp_bbox_utm[3])
    )
    fc_mask_38 = (
        (gmap["UX"] >= fc_bbox_utm[0]) & (gmap["UX"] <= fc_bbox_utm[2])
        & (gmap["UY"] >= fc_bbox_utm[1]) & (gmap["UY"] <= fc_bbox_utm[3])
    )
    hb_mask_38 = (
        (gmap["UX"] >= hb_bbox_utm[0]) & (gmap["UX"] <= hb_bbox_utm[2])
        & (gmap["UY"] >= hb_bbox_utm[1]) & (gmap["UY"] <= hb_bbox_utm[3])
    )

    fc_pre_max = float(ver_no3[T_2026_IDX, 0][gmap["LON"] < -110.805].max())
    sp_no3_ver_l1_pre = float(ver_no3[T_2026_IDX, 0][sp_mask_38].max())
    sp_no3_hol_l1_pre = float((ver_no3[T_2026_IDX, 0] + est_no3[T_2026_IDX, 0])[sp_mask_38].max())
    sp_no3_ver_ws_pre = float(ver_no3[T_2026_IDX, 3][sp_mask_38].max())
    sp_nh3_ver_l1_pre = float(ver_nh3[T_2026_IDX, 0][sp_mask_38].max())
    sp_nh3_ver_ws_pre = float(ver_nh3[T_2026_IDX, 3][sp_mask_38].max())

    # 2. Build nitrate + ammonia source schedules & run ONLY 4 GPU plans across Half 1 & Half 2
    print("\n--- Phase 2: Valley 2-Half GPU RWPT (no3_ver, no3_est, nh3_ver, nh3_est) ---")
    _, step_yr_frac, step_yr_int, step_qtr_1_4 = build_global_step_calendar()
    no3_ver_sources, no3_est_sources = build_nitrate_sources(
        catalog, grid, gmap, ref_wt, fc_bbox_utm, sp_bbox_utm, hb_bbox_utm
    )
    sp_lagoon_parts = build_sp_lagoon_parts(catalog, grid, gmap)
    nh3_ver_sources, nh3_est_sources = build_ammonia_sources(
        catalog, grid, gmap, ref_wt, sp_bbox_utm, sp_lagoon_parts
    )

    r_no3_z = np.ones(10, dtype=np.float32)
    r_nh4_z = np.array([2.2, 2.2, 2.2, 2.2, 3.0, 2.5, 2.5, 2.2, 2.2, 2.5], dtype=np.float32)

    plan_no3_ver = RWPTTrackPlan(
        "nitrate", "ver", no3_ver_sources, "stratified",
        n_pool=1_400_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
        retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
        default_b_mult=0.50, ws_weights_38=ws_weights_38,
        step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
        conc_cap=35.0, rng_seed=101,
    )
    plan_no3_est = RWPTTrackPlan(
        "nitrate", "est", no3_est_sources, "stratified",
        n_pool=700_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
        retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
        default_b_mult=0.60, ws_weights_38=ws_weights_38,
        step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
        conc_cap=3.5, rng_seed=111,
    )
    plan_nh3_ver = RWPTTrackPlan(
        "ammonia", "ver", nh3_ver_sources, "ring",
        n_pool=90_000, ring_steps=36, births_per_step=2_500, half1_frac=0.0, half2_only=False,
        retardation_by_zone=r_nh4_z, k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
        default_b_mult=0.40, ws_weights_38=ws_weights_38,
        step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
        ammonia_ws_eq_l1=False, conc_cap=4.5, conc_cap_early=7.5, conc_cap_early_before_yr=1990, rng_seed=102,
    )
    plan_nh3_est = RWPTTrackPlan(
        "ammonia", "est", nh3_est_sources, "ring",
        n_pool=72_000, ring_steps=36, births_per_step=2_000, half1_frac=0.0, half2_only=False,
        retardation_by_zone=r_nh4_z, k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
        default_b_mult=0.50, ws_weights_38=ws_weights_38,
        step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
        ammonia_ws_eq_l1=False, conc_cap=0.45, rng_seed=112,
    )
    sp_plans = (plan_no3_ver, plan_no3_est, plan_nh3_ver, plan_nh3_est)

    t_gpu0 = time.perf_counter()
    ctx_h1 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF1_NPZ, slice(0, 256), "Half-1 1915-1978", m10b_transport=m10b_transport)
    for p in sp_plans:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        p.run_half1(ctx_h1)
    del ctx_h1
    gc.collect()
    torch.cuda.empty_cache()

    ctx_h2 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF2_NPZ, slice(1, 233), "Half-2 1979-2036", m10b_transport=m10b_transport)
    for p in sp_plans:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        p.run_half2(ctx_h2)
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    gpu_runtime_s = time.perf_counter() - t_gpu0
    print(f"  4-plan GPU runtime = {gpu_runtime_s:.2f}s | Peak VRAM = {peak_vram_gib:.3f} GiB (budget < 4.10 GiB)")
    assert peak_vram_gib < 4.10, f"Peak VRAM {peak_vram_gib:.2f} GiB exceeded 4.1 GiB contract!"
    del ctx_h2
    gc.collect()
    torch.cuda.empty_cache()

    # Fuse valley RWPT complements with sub-models (np.maximum preserves zero-dilution parity)
    ver_no3 = np.maximum(ver_no3, plan_no3_ver.conc)
    est_no3 = np.maximum(est_no3, plan_no3_est.conc)
    ver_nh3 = np.maximum(ver_nh3, plan_nh3_ver.conc)
    est_nh3 = np.maximum(est_nh3, plan_nh3_est.conc)
    assert np.isfinite(ver_no3).all() and np.isfinite(est_no3).all()
    assert np.isfinite(ver_nh3).all() and np.isfinite(est_nh3).all()

    no3_dry_stalled = max(plan_no3_ver.dry_stalled_max, plan_no3_est.dry_stalled_max)
    nh3_dry_stalled = max(plan_nh3_ver.dry_stalled_max, plan_nh3_est.dry_stalled_max)
    dry_stalled_max = max(no3_dry_stalled, nh3_dry_stalled)
    assert dry_stalled_max == 0, f"Dry-L1 stall invariant violated: {dry_stalled_max}"

    # Verify sub-model zero-dilution parity (< 0.5%) & NH3 WS != L1
    def _within_half_pct(val: float, ref: float) -> bool:
        return abs(val - ref) / max(abs(ref), 1e-9) <= 0.005

    fc_post_max = float(ver_no3[T_2026_IDX, 0][gmap["LON"] < -110.805].max())
    sp_no3_ver_l1_post = float(ver_no3[T_2026_IDX, 0][sp_mask_38].max())
    sp_no3_hol_l1_post = float((ver_no3[T_2026_IDX, 0] + est_no3[T_2026_IDX, 0])[sp_mask_38].max())
    sp_no3_ver_ws_post = float(ver_no3[T_2026_IDX, 3][sp_mask_38].max())
    sp_nh3_ver_l1_post = float(ver_nh3[T_2026_IDX, 0][sp_mask_38].max())
    sp_nh3_ver_ws_post = float(ver_nh3[T_2026_IDX, 3][sp_mask_38].max())

    assert abs(fc_post_max - fc_pre_max) < 1e-3, f"FC parity drift: {fc_pre_max} vs {fc_post_max}"
    assert abs(sp_no3_ver_l1_post - sp_no3_ver_l1_pre) < 1e-3, f"SP NO3 L1 drift: {sp_no3_ver_l1_pre} vs {sp_no3_ver_l1_post}"
    assert abs(sp_no3_ver_ws_post - sp_no3_ver_ws_pre) < 1e-3, f"SP NO3 WS drift: {sp_no3_ver_ws_pre} vs {sp_no3_ver_ws_post}"
    assert abs(sp_nh3_ver_l1_post - sp_nh3_ver_l1_pre) < 1e-3, f"SP NH3 L1 drift: {sp_nh3_ver_l1_pre} vs {sp_nh3_ver_l1_post}"
    assert abs(sp_nh3_ver_ws_post - sp_nh3_ver_ws_pre) < 1e-3, f"SP NH3 WS drift: {sp_nh3_ver_ws_pre} vs {sp_nh3_ver_ws_post}"

    fc_ok = _within_half_pct(fc_post_max, float(fus_info["fc_ref"]))
    sp_no3_l1_ok = _within_half_pct(sp_no3_ver_l1_post, float(fus_info["sp_no3_ver_ref"]))
    sp_no3_hol_ok = _within_half_pct(sp_no3_hol_l1_post, float(fus_info["sp_no3_hol_ref"]))
    sp_no3_ws_ok = _within_half_pct(sp_no3_ver_ws_post, float(fus_info["sp_no3_ws_ref"]))
    sp_nh3_l1_ok = _within_half_pct(sp_nh3_ver_l1_post, float(fus_info["sp_nh3_ver_l1_ref"]))
    sp_nh3_ws_ok = _within_half_pct(sp_nh3_ver_ws_post, float(fus_info["sp_nh3_ver_ws_ref"]))
    sp_ok = bool(sp_no3_l1_ok and sp_no3_hol_ok and sp_no3_ws_ok and sp_nh3_l1_ok and sp_nh3_ws_ok)
    hb_parity, hb_ok = compute_hoback_parity_entry(ver_no3, est_no3, gmap, fus_info)

    nh3_l1_2026_max = float(ver_nh3[T_2026_IDX, 0].max())
    nh3_ws_2026_max = float(ver_nh3[T_2026_IDX, 3].max())
    assert abs(nh3_ws_2026_max - nh3_l1_2026_max) > 0.1, (
        f"NH3 WS == L1 bug detected! L1={nh3_l1_2026_max:.4f}, WS={nh3_ws_2026_max:.4f}"
    )
    sp_nh3_1989 = float(ver_nh3[74, 0][sp_mask_38].max())
    sp_nh3_1990 = float(ver_nh3[75, 0][sp_mask_38].max())
    print(
        f"  Parity checks: FC={fc_ok} ({fc_post_max:.3f}/{fus_info['fc_ref']:.3f}) | "
        f"SP_NO3 L1={sp_no3_ver_l1_post:.3f}/{fus_info['sp_no3_ver_ref']:.3f}, "
        f"HOL={sp_no3_hol_l1_post:.3f}/{fus_info['sp_no3_hol_ref']:.3f}, "
        f"WS={sp_no3_ver_ws_post:.3f}/{fus_info['sp_no3_ws_ref']:.3f} | "
        f"SP_NH3 L1={sp_nh3_ver_l1_post:.3f}/{fus_info['sp_nh3_ver_l1_ref']:.3f}, "
        f"WS={sp_nh3_ver_ws_post:.3f}/{fus_info['sp_nh3_ver_ws_ref']:.3f} | "
        f"HB={hb_ok}"
    )
    print(f"  SP NH3 1989->1990 seam: 1989={sp_nh3_1989:.3f} mg/L, 1990={sp_nh3_1990:.3f} mg/L (limit <= {sp_nh3_1990*1.25:.3f})")
    assert fc_ok and sp_ok and hb_ok, (
        f"Parity check failed: fc={fc_ok} sp_no3=({sp_no3_l1_ok},{sp_no3_hol_ok},{sp_no3_ws_ok}) "
        f"sp_nh3=({sp_nh3_l1_ok},{sp_nh3_ws_ok}) hb={hb_ok}"
    )
    assert sp_nh3_1989 <= sp_nh3_1990 * 1.25, (
        f"SP NH3 1989->1990 overshoot: 1989={sp_nh3_1989:.3f} > 1.25 * 1990={sp_nh3_1990:.3f}"
    )

    # 3. Quantize & write Tier 2 hist_nitrate.bin (cid=0) & hist_ammonia.bin (cid=2) + patch VPL1 cid=0,2 ONLY
    print(f"\n--- Phase 3: Quantize NO3+NH3 -> {tier2_fmt} + Byte-Exact VPL1 cid=0,2 Patch ---")
    no3_cinfo = CONTAMINANTS[0]
    nh3_cinfo = CONTAMINANTS[2]

    def _quantize_4h(ver_a: np.ndarray, est_a: np.ndarray, cinfo: dict[str, Any]) -> np.ndarray:
        c_min, c_max = float(cinfo["c_min"]), float(cinfo["c_max"])
        qh = np.zeros((N_STEPS_STD, 4, 2, NY, NX), dtype=np.uint8)
        for s in range(N_STEPS_STD):
            for h in range(4):
                cv = ver_a[s, h]
                ct = cv + est_a[s, h]
                qh[s, h, 0] = quantize_log10(cv, c_min, c_max, active)
                qh[s, h, 1] = quantize_log10(ct, c_min, c_max, active)
        return qh

    q_hist_no3 = _quantize_4h(ver_no3, est_no3, no3_cinfo)
    q_hist_nh3 = _quantize_4h(ver_nh3, est_nh3, nh3_cinfo)

    out_no3_bin = PLUMES_DIR / "hist_nitrate.bin"
    out_nh3_bin = PLUMES_DIR / "hist_ammonia.bin"
    if tier2_fmt == "VPH2":
        meta_no3_t2 = write_tier2_vph2(out_no3_bin, no3_cinfo, q_hist_no3)
        meta_nh3_t2 = write_tier2_vph2(out_nh3_bin, nh3_cinfo, q_hist_nh3)
    else:
        meta_no3_t2 = write_tier2_vph1(out_no3_bin, no3_cinfo, q_hist_no3)
        meta_nh3_t2 = write_tier2_vph1(out_nh3_bin, nh3_cinfo, q_hist_nh3)
    print(
        f"  Wrote {out_no3_bin.name:18s} ({tier2_fmt}): n_steps={meta_no3_t2['n_steps']} | "
        f"raw={meta_no3_t2['raw_bytes']:,} B | gzip={meta_no3_t2['gzip_bytes']:,} B | runs={meta_no3_t2['total_runs']:,}"
    )
    print(
        f"  Wrote {out_nh3_bin.name:18s} ({tier2_fmt}): n_steps={meta_nh3_t2['n_steps']} | "
        f"raw={meta_nh3_t2['raw_bytes']:,} B | gzip={meta_nh3_t2['gzip_bytes']:,} B | runs={meta_nh3_t2['total_runs']:,}"
    )

    _, sha_before_0, sha_after_0 = patch_vpl1_replace_cid(OUT_INIT_BIN, 0, q_hist_no3[T_2026_IDX])
    meta_t1, sha_before_2, sha_after_2 = patch_vpl1_replace_cid(OUT_INIT_BIN, 2, q_hist_nh3[T_2026_IDX])
    print(
        f"  Patched VPL1 {OUT_INIT_BIN.name} (cid=0,2 replaced): raw={meta_t1['raw_bytes']:,} B, "
        f"gzip={meta_t1['gzip_bytes']:,} B, total_runs={meta_t1['total_runs']:,}"
    )
    for cid in (1, 3, 4, 5):
        assert sha_before_0[cid] == sha_after_0[cid] == sha_before_2[cid] == sha_after_2[cid], (
            f"VPL1 cid={cid} SHA-256 drifted!"
        )
        print(f"    cid={cid} ({CONTAMINANTS[cid]['id']:10s}): SHA-256 preserved = {sha_after_2[cid]}")
    assert int(q_hist_nh3[T_2026_IDX, 3, 0].max()) != int(q_hist_nh3[T_2026_IDX, 0, 0].max()), (
        "VPL1 cid=2 quantized WS max equals L1 max!"
    )
    assert meta_t1["raw_bytes"] < 1_500_000, f"VPL1 raw_bytes {meta_t1['raw_bytes']:,} >= 1.5 MB"
    assert meta_t1["gzip_bytes"] < 550_000, f"VPL1 gzip_bytes {meta_t1['gzip_bytes']:,} >= 550 KB"

    # 4. Reconcile data/valley_30yr_summary.json (nitrate + ammonia ONLY; other 4 contaminants preserved!)
    print("\n--- Phase 4: Reconciling valley_30yr_summary.json (Nitrate + Ammonia Only) ---")
    summary = json.loads(OUT_SUMMARY_JSON.read_text(encoding="utf-8"))

    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)
    w_r38, w_c38, w_yr = [], [], []
    for ft in wells_gj["features"]:
        lon, lat = ft["geometry"]["coordinates"][:2]
        mx, my = tr_wgs_3857.transform(lon, lat)
        c_i = int(math.floor((mx - X_MIN_3857) / DX))
        r_i = int(math.floor((Y_MAX_3857 - my) / DY))
        if 0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]:
            w_r38.append(r_i)
            w_c38.append(c_i)
            pd_s = str(ft["properties"].get("priority_date") or "2000")
            w_yr.append(int(pd_s[:4]) if len(pd_s) >= 4 and pd_s[:4].isdigit() else 2000)
    w_r38_arr = np.array(w_r38, dtype=np.int64)
    w_c38_arr = np.array(w_c38, dtype=np.int64)
    w_yr_arr = np.array(w_yr, dtype=np.int32)

    def _compute_metrics(ver_a: np.ndarray, est_a: np.ndarray, cinfo: dict[str, Any], slot: int, yr: int) -> dict[str, Any]:
        adv, mcl = float(cinfo["c_adv"]), float(cinfo["c_mcl"])
        w_exist = w_yr_arr <= min(yr, 2026)
        wr_y = w_r38_arr[w_exist]
        wc_y = w_c38_arr[w_exist]
        v_l1 = ver_a[slot, 0]
        v_ws = ver_a[slot, 3]
        h_l1 = v_l1 + est_a[slot, 0]
        h_ws = v_ws + est_a[slot, 3]
        v_any = np.maximum(v_l1, v_ws)
        h_any = np.maximum(h_l1, h_ws)
        return {
            "ver_area_gt_adv_km2": round(float(((v_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
            "ver_area_gt_mcl_km2": round(float(((v_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
            "hol_area_gt_adv_km2": round(float(((h_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
            "hol_area_gt_mcl_km2": round(float(((h_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
            "ver_wells_gt_adv": int((v_ws[wr_y, wc_y] >= adv).sum()),
            "ver_wells_gt_mcl": int((v_ws[wr_y, wc_y] >= mcl).sum()),
            "hol_wells_gt_adv": int((h_ws[wr_y, wc_y] >= adv).sum()),
            "hol_wells_gt_mcl": int((h_ws[wr_y, wc_y] >= mcl).sum()),
            "ver_peak_l1": round(float(v_l1[active].max()), 3),
            "hol_peak_l1": round(float(h_l1[active].max()), 3),
        }

    for row in summary["annual_history_1915_2026"]:
        yr = int(row["year"])
        slot = yr - START_YEAR
        row["contaminants"]["nitrate"] = _compute_metrics(ver_no3, est_no3, no3_cinfo, slot, yr)
        row["contaminants"]["ammonia"] = _compute_metrics(ver_nh3, est_nh3, nh3_cinfo, slot, yr)
    summary["annual_history_1996_2026"] = summary["annual_history_1915_2026"][81:]
    for i, row in enumerate(summary["annual_scenario_a_2027_2036"]):
        yr = int(row["year"])
        row["contaminants"]["nitrate"] = _compute_metrics(ver_no3, est_no3, no3_cinfo, 112 + i, yr)
        row["contaminants"]["ammonia"] = _compute_metrics(ver_nh3, est_nh3, nh3_cinfo, 112 + i, yr)
    for i, row in enumerate(summary["annual_scenario_b_2027_2036"]):
        yr = int(row["year"])
        row["contaminants"]["nitrate"] = _compute_metrics(ver_no3, est_no3, no3_cinfo, 122 + i, yr)
        row["contaminants"]["ammonia"] = _compute_metrics(ver_nh3, est_nh3, nh3_cinfo, 122 + i, yr)

    # WQP Spearman validation for nitrate_n & ammonia ONLY
    with open(WQ_GEOJSON) as f:
        wq_gj = json.load(f)
    for wq_key, ver_a, est_a, bg_add in (
        ("nitrate_n", ver_no3, est_no3, 0.14),
        ("ammonia", ver_nh3, est_nh3, 0.0),
    ):
        obs_vals, mod_ver_vals, mod_hol_vals = [], [], []
        for ft in wq_gj["features"]:
            m = (ft["properties"].get("metrics") or {}).get(wq_key)
            if not m or m.get("median") is None:
                continue
            lon, lat = ft["geometry"]["coordinates"][:2]
            mx, my = tr_wgs_3857.transform(lon, lat)
            c_i = int(math.floor((mx - X_MIN_3857) / DX))
            r_i = int(math.floor((Y_MAX_3857 - my) / DY))
            if not (0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]):
                continue
            r0, r1 = max(0, r_i - 1), min(NY, r_i + 2)
            c0, c1 = max(0, c_i - 1), min(NX, c_i + 2)
            obs_vals.append(float(m["median"]))
            mod_ver_vals.append(float(ver_a[T_2026_IDX, 0, r0:r1, c0:c1].max()) + bg_add)
            mod_hol_vals.append(float((ver_a[T_2026_IDX, 0, r0:r1, c0:c1] + est_a[T_2026_IDX, 0, r0:r1, c0:c1]).max()) + bg_add)
        if len(obs_vals) >= 5:
            rho_v, p_v = spearmanr(obs_vals, mod_ver_vals)
            rho_h, p_h = spearmanr(obs_vals, mod_hol_vals)
            summary.setdefault("wqp_validation", {})[wq_key] = {
                "n_stations_active_grid": len(obs_vals),
                "spearman_rho_verified": round(float(rho_v) if np.isfinite(rho_v) else 0.0, 4),
                "p_value_verified": round(float(p_v) if np.isfinite(p_v) else 1.0, 4),
                "spearman_rho_holistic": round(float(rho_h) if np.isfinite(rho_h) else 0.0, 4),
                "p_value_holistic": round(float(p_h) if np.isfinite(p_h) else 1.0, 4),
                "obs_median_range": [round(min(obs_vals), 3), round(max(obs_vals), 3)],
                "mod_holistic_range": [round(min(mod_hol_vals), 3), round(max(mod_hol_vals), 3)],
            }

    # RWPT diagnostics for nitrate + ammonia ONLY
    rdiag = summary.setdefault("rwpt_diagnostics", {})
    rdiag["nitrate"] = {
        "mode": "stratified_multi_era",
        "n_particles_ver": plan_no3_ver.n_buf,
        "n_particles_est": plan_no3_est.n_buf,
        "dt_days": DT_STD,
        "dry_stalled_max": no3_dry_stalled,
        "runtime_s": round(plan_no3_ver.runtime_s + plan_no3_est.runtime_s, 2),
    }
    rdiag["ammonia"] = {
        "mode": "fifo_ring_pool",
        "ring_steps": 36,
        "n_particles_ver": plan_nh3_ver.n_buf,
        "n_particles_est": plan_nh3_est.n_buf,
        "dt_days": DT_STD,
        "dry_stalled_max": nh3_dry_stalled,
        "runtime_s": round(plan_nh3_ver.runtime_s + plan_nh3_est.runtime_s, 2),
    }
    rdiag["peak_vram_gib"] = round(peak_vram_gib, 3)

    # Calibration parity: FC, SP (NO3 + NH3, L1 + WS), and Hoback
    sp_j = fus_info["sp_j"]
    sp_2026 = [r for r in sp_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]
    cp_map = summary.setdefault("calibration_parity", {})
    if isinstance(cp_map.get("fish_creek_nitrate"), dict):
        cp_map["fish_creek_nitrate"]["valley_fused_2026_l1_excess_peak_mgL"] = round(fc_post_max, 3)
        cp_map["fish_creek_nitrate"]["zero_dilution_verified"] = fc_ok
    cp_map["south_park_nitrate_ammonia"] = {
        "submodel_file": "gpu_south_park_n.npz",
        "submodel_2026_no3_l1_peak_mgL": round(float(fus_info["sp_no3_ver_ref"]), 3),
        "valley_fused_2026_no3_l1_peak_mgL": round(sp_no3_ver_l1_post, 3),
        "submodel_2026_no3_hol_l1_peak_mgL": round(float(fus_info["sp_no3_hol_ref"]), 3),
        "valley_fused_2026_no3_hol_l1_peak_mgL": round(sp_no3_hol_l1_post, 3),
        "submodel_2026_no3_ws_peak_mgL": round(float(fus_info["sp_no3_ws_ref"]), 3),
        "valley_fused_2026_no3_ws_peak_mgL": round(sp_no3_ver_ws_post, 3),
        "submodel_2026_no3_ws_area_gt2_km2": sp_2026["no3_gt2_km2_a"],
        "valley_fused_2026_no3_ws_area_gt2_km2": round(float(fus_info["sp_only_no3_ws_area_gt2_km2"]), 3),
        "submodel_2026_nh3_l1_peak_mgL": round(float(fus_info["sp_nh3_ver_l1_ref"]), 3),
        "valley_fused_2026_nh3_l1_peak_mgL": round(sp_nh3_ver_l1_post, 3),
        "submodel_2026_nh3_ws_peak_mgL": round(float(fus_info["sp_nh3_ver_ws_ref"]), 3),
        "valley_fused_2026_nh3_ws_peak_mgL": round(sp_nh3_ver_ws_post, 3),
        "submodel_2026_nh3_area_gt05_km2": sp_2026["nh3_gt05_km2_a"],
        "valley_fused_2026_nh3_area_gt05_km2": round(float(fus_info["sp_only_nh3_area_gt05_km2"]), 3),
        "zero_dilution_verified": sp_ok,
    }
    cp_map["hoback_junction_nitrate"] = hb_parity

    # Binary manifest & export stats
    bm = summary.setdefault("binary_manifest", {})
    bm["tier1"] = meta_t1
    bm.setdefault("tier2", {})["nitrate"] = meta_no3_t2
    bm["tier2"]["ammonia"] = meta_nh3_t2
    total_vph2_raw = sum(int(m["raw_bytes"]) for m in bm["tier2"].values())
    total_vph2_gz = sum(int(m["gzip_bytes"]) for m in bm["tier2"].values())
    site_raw_len = int((bm.get("benzene_site_plumes") or {}).get("raw_bytes", 0))
    est_tablet_ram = total_vph2_raw + site_raw_len + 4_000_000
    assert total_vph2_raw < 4_500_000, f"total_vph2_raw {total_vph2_raw:,} >= 4.5 MB"
    assert total_vph2_gz < 2_000_000, f"total_vph2_gz {total_vph2_gz:,} >= 2.0 MB"

    exp = summary.setdefault("export_stats", {})
    exp["tier1_raw_bytes"] = meta_t1["raw_bytes"]
    exp["tier1_gzip_bytes"] = meta_t1["gzip_bytes"]
    exp["tier2_total_raw_bytes"] = total_vph2_raw
    exp["tier2_total_gzip_bytes"] = total_vph2_gz
    exp["estimated_tablet_ram_bytes"] = est_tablet_ram
    if exp.get("vph1_baseline_raw_bytes"):
        exp["vph2_raw_reduction_factor"] = round(exp["vph1_baseline_raw_bytes"] / max(1, total_vph2_raw), 2)
    if exp.get("vph1_baseline_gzip_bytes"):
        exp["vph2_gzip_reduction_factor"] = round(exp["vph1_baseline_gzip_bytes"] / max(1, total_vph2_gz), 2)

    # Historical invariants & seam checks
    inv = summary.setdefault("historical_invariants", {})
    inv["dry_stalled_max"] = 0
    inv["peak_vram_gib"] = round(peak_vram_gib, 3)
    inv["total_vph2_raw_bytes"] = total_vph2_raw
    inv["total_vph2_gzip_bytes"] = total_vph2_gz
    inv["estimated_tablet_ram_bytes"] = est_tablet_ram
    inv["zero_dilution_parity_all"] = bool(
        all(bool(v.get("zero_dilution_verified")) for v in cp_map.values() if isinstance(v, dict) and "zero_dilution_verified" in v)
    )
    inv["hoback_submodel_spliced"] = True
    inv["nh3_ws_fixed"] = True

    sc = inv.setdefault("seam_checks", {})
    h12 = sc.setdefault("half1_to_half2_1978_to_1979", {})
    h12["nitrate_hol_area_gt2_1978_km2"] = round(float(((ver_no3[63, 0] + est_no3[63, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3)
    h12["nitrate_hol_area_gt2_1979_km2"] = round(float(((ver_no3[64, 0] + est_no3[64, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3)
    h12["ammonia_ver_peak_1978_mgL"] = round(float(ver_nh3[63, 0].max()), 3)
    h12["ammonia_ver_peak_1979_mgL"] = round(float(ver_nh3[64, 0].max()), 3)

    sp_sc = sc.setdefault("south_park_1989_to_1990", {})
    sp_sc["sp_no3_hol_peak_1989_mgL"] = round(float((ver_no3[74, 0] + est_no3[74, 0])[sp_mask_38].max()), 3)
    sp_sc["sp_no3_ver_peak_1989_mgL"] = round(float(ver_no3[74, 0][sp_mask_38].max()), 3)
    sp_sc["sp_no3_ver_peak_1990_mgL"] = round(float(ver_no3[75, 0][sp_mask_38].max()), 3)
    sp_sc["sp_nh3_ver_peak_1989_mgL"] = round(sp_nh3_1989, 3)
    sp_sc["sp_nh3_ver_peak_1990_mgL"] = round(sp_nh3_1990, 3)

    fc_sc = sc.setdefault("fish_creek_1994_to_1995_to_1996", {})
    fc_sc["fc_no3_ver_peak_1994_mgL"] = round(float(ver_no3[79, 0][fc_mask_38].max()), 3)
    fc_sc["fc_no3_hol_peak_1994_mgL"] = round(float((ver_no3[79, 0] + est_no3[79, 0])[fc_mask_38].max()), 3)
    fc_sc["fc_no3_ver_peak_1995_mgL"] = round(float(ver_no3[80, 0][fc_mask_38].max()), 3)
    fc_sc["fc_no3_ver_peak_1996_mgL"] = round(float(ver_no3[81, 0][fc_mask_38].max()), 3)

    sc["hoback_1954_to_1955_to_1956"] = {
        "hb_no3_hol_peak_1954_mgL": round(float((ver_no3[39, 0] + est_no3[39, 0])[hb_mask_38].max()), 3),
        "hb_no3_ver_peak_1955_mgL": round(float(ver_no3[40, 0][hb_mask_38].max()), 3),
        "hb_no3_hol_peak_1955_mgL": round(float((ver_no3[40, 0] + est_no3[40, 0])[hb_mask_38].max()), 3),
        "hb_no3_ver_peak_1956_mgL": round(float(ver_no3[41, 0][hb_mask_38].max()), 3),
        "hb_no3_hol_peak_1956_mgL": round(float((ver_no3[41, 0] + est_no3[41, 0])[hb_mask_38].max()), 3),
    }

    # Update harvest_qa from Wave 1 sources_catalog_1915.json
    summary["harvest_qa"] = catalog["harvest_qa"]

    # Ensure relative source_qa_file path (no host /hd2/ path leakage)
    if isinstance(summary.get("hydrology_1915_1978"), dict):
        sq = str(summary["hydrology_1915_1978"].get("source_qa_file") or "")
        if sq.startswith("/hd2/") or sq.startswith("/srv/work/"):
            summary["hydrology_1915_1978"]["source_qa_file"] = Path(sq).name

    summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    out_text = json.dumps(summary, indent=2) + "\n"

    # Hygiene assertions
    assert "/hd2/" not in out_text and "/srv/work/" not in out_text, "Host path leaked into valley_30yr_summary.json!"
    assert "unlined" not in out_text.lower(), "Forbidden 'unlined' string found in valley_30yr_summary.json!"
    assert "tetonscroll" not in out_text.lower() and "tscroll" not in out_text.lower(), "Forbidden token in summary JSON!"
    assert "3878.5" not in out_text and "3,878.5" not in out_text, "Stale 3878.5 in summary JSON!"

    # Timeline regression gates
    by_yr = {int(r["year"]): r["contaminants"] for r in summary["annual_history_1915_2026"]}
    scen_a_2036 = summary["annual_scenario_a_2027_2036"][-1]["contaminants"]
    scen_b_2036 = summary["annual_scenario_b_2027_2036"][-1]["contaminants"]
    if m10_transport:
        assert 0.0 <= scen_b_2036["nitrate"]["ver_peak_l1"] < scen_a_2036["nitrate"]["ver_peak_l1"], (
            f"M10 monotonicity violated: 2036B ({scen_b_2036['nitrate']['ver_peak_l1']}) >= 2036A ({scen_a_2036['nitrate']['ver_peak_l1']})"
        )
    else:
        assert by_yr[1989]["nitrate"]["hol_peak_l1"] < 10.0, f"1989 hol_peak_l1={by_yr[1989]['nitrate']['hol_peak_l1']}"
        assert by_yr[1990]["nitrate"]["hol_peak_l1"] >= by_yr[1989]["nitrate"]["hol_peak_l1"], (
            f"1990 hol_peak_l1 ({by_yr[1990]['nitrate']['hol_peak_l1']}) < 1989 ({by_yr[1989]['nitrate']['hol_peak_l1']})"
        )
        assert by_yr[1995]["nitrate"]["ver_peak_l1"] < 20.0, f"1995 ver_peak_l1={by_yr[1995]['nitrate']['ver_peak_l1']}"
        assert by_yr[2000]["nitrate"]["ver_peak_l1"] < 20.0, f"2000 ver_peak_l1={by_yr[2000]['nitrate']['ver_peak_l1']}"
        assert 15.0 <= by_yr[2026]["nitrate"]["ver_peak_l1"] <= 26.0, f"2026 ver_peak_l1={by_yr[2026]['nitrate']['ver_peak_l1']}"
        assert scen_b_2036["nitrate"]["ver_peak_l1"] < 25.0, f"2036B ver_peak_l1={scen_b_2036['nitrate']['ver_peak_l1']}"
        assert scen_b_2036["nitrate"]["ver_peak_l1"] < scen_a_2036["nitrate"]["ver_peak_l1"] * 0.4, (
            f"2036B ({scen_b_2036['nitrate']['ver_peak_l1']}) >= 0.4 * 2036A ({scen_a_2036['nitrate']['ver_peak_l1']})"
        )

    OUT_SUMMARY_JSON.write_text(out_text, encoding="utf-8")
    m26_n = by_yr[2026]["nitrate"]
    m26_a = by_yr[2026]["ammonia"]
    print(
        f"  Reconciled {OUT_SUMMARY_JSON.name} in {time.perf_counter() - t0:.2f}s (GPU={gpu_runtime_s:.2f}s) | "
        f"2026 NO3 ver_peak={m26_n['ver_peak_l1']}, hol_peak={m26_n['hol_peak_l1']} | "
        f"2026 NH3 ver_peak_l1={m26_a['ver_peak_l1']}, ver_peak_ws={nh3_ws_2026_max:.3f}"
    )


# ---------------------------------------------------------------------------
# Main 112-Year Pipeline
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    global GRID_NPZ, FLOW_HALF1_NPZ, FLOW_HALF2_NPZ
    global FC_NPZ, SP_NPZ, HB_NPZ, PF_NPZ, FC_JSON, SP_JSON, HB_JSON, PF_JSON
    global PLUMES_DIR, OUT_INIT_BIN, OUT_SUMMARY_JSON, OUT_WWF_BIN, OUT_WWF_NPZ, OUT_WWF_JSON

    parser = argparse.ArgumentParser(
        description="112-Year Holistic Jackson Hole Valley 3D GPU Contaminant Transport Model"
    )
    parser.add_argument(
        "--format",
        choices=("vph2", "vph1"),
        default="vph2",
        help="Tier 2 plume history binary format: compact VPH2-L1WS (default) or legacy VPH1",
    )
    parser.add_argument(
        "--reconcile-benzene-only",
        action="store_true",
        default=False,
        help="Patch VPL1 cid=3, regenerate zeroed VPH2 hist_benzene.bin stub, and reconcile benzene metrics in valley_30yr_summary.json without re-running the other 5 contaminants.",
    )
    parser.add_argument(
        "--reconcile-nitrate-only",
        action="store_true",
        default=False,
        help="Run ONLY no3_ver + no3_est + FC/SP/Hoback fusion, regenerate hist_nitrate.bin (VPH2), patch VPL1 cid=0 (preserving cid=1..5 byte-exact), and reconcile nitrate metrics in valley_30yr_summary.json.",
    )
    parser.add_argument(
        "--reconcile-south-park-only",
        action="store_true",
        default=False,
        help="Run ONLY no3_ver/est + nh3_ver/est + FC/SP/Hoback fusion, regenerate hist_nitrate.bin + hist_ammonia.bin (VPH2), patch VPL1 cid=0,2 (preserving cid=1,3,4,5 byte-exact), and reconcile nitrate+ammonia metrics in valley_30yr_summary.json.",
    )
    parser.add_argument("--grid-npz", type=Path, default=None, help="Override 3D grid_3d.npz path")
    parser.add_argument("--flow-npz", type=Path, default=None, help="Override Half-2 gpu_flow_233sp.npz path")
    parser.add_argument("--flow-half1-npz", type=Path, default=None, help="Override Half-1 gpu_flow_1915_1978_256sp.npz path")
    parser.add_argument("--cal-json", type=Path, default=None, help="Optional gpu_calibration.json path")
    parser.add_argument("--submodel-dir", type=Path, default=None, help="Override directory containing submodel .npz/.json outputs")
    parser.add_argument("--out-dir", type=Path, default=None, help="Isolated output directory (prevents mutating live data/*)")
    parser.add_argument(
        "--m9-transport",
        action="store_true",
        default=False,
        help="Enable M9 transport upgrades: TODO #1 (outside_gap_points + Kelly PLSS de-stacking), TODO #2 (3D %% Wastewater WWF1), TODO #3 (PFAS est cleanup)",
    )
    parser.add_argument(
        "--m10-transport",
        action="store_true",
        default=False,
        help="Enable M10 transport upgrades: TCD 2022 depth-aware vadose N attenuation, outside_gap_points + Kelly PLSS de-stacking, 3D %% Wastewater WWF1, and clean Hwy 189 PFAS proxy",
    )
    parser.add_argument(
        "--m10b-transport",
        action="store_true",
        default=False,
        help="Enable M10b transport upgrades: low-K wall reflection (kh < 5 m/d or q < 0.04 m/d) + shallow irrigated nonpoint gate (q_L0 >= 0.06 m/d and kh_L0 >= 5 m/d); implies --m10-transport",
    )
    parser.add_argument(
        "--priors-dir",
        type=Path,
        default=Path("/hd2/data/powjh-water-map/inputs/m10_science_priors"),
        help="Directory containing M10 vadose_nitrogen_and_source_priors.json",
    )
    args = parser.parse_args(argv)

    if args.grid_npz is not None:
        GRID_NPZ = args.grid_npz
    if args.flow_npz is not None:
        FLOW_HALF2_NPZ = args.flow_npz
    if args.flow_half1_npz is not None:
        FLOW_HALF1_NPZ = args.flow_half1_npz
    if args.submodel_dir is not None:
        sd = args.submodel_dir
        FC_NPZ = sd / "gpu_fish_creek_n.npz"
        SP_NPZ = sd / "gpu_south_park_n.npz"
        HB_NPZ = sd / "gpu_hoback_nitrate.npz"
        PF_NPZ = sd / "gpu_pfas_3d.npz"
        FC_JSON = sd / "gpu_fish_creek_n.json"
        SP_JSON = sd / "gpu_south_park_n.json"
        HB_JSON = sd / "gpu_hoback_nitrate.json"
        PF_JSON = sd / "gpu_pfas_3d.json"
    if args.out_dir is not None:
        od = args.out_dir
        od.mkdir(parents=True, exist_ok=True)
        PLUMES_DIR = od / "plumes"
        OUT_INIT_BIN = od / "valley_plumes_2026_init.bin"
        OUT_SUMMARY_JSON = od / "valley_30yr_summary.json"
        OUT_WWF_BIN = od / "wastewater_fraction_2026.bin"
        OUT_WWF_NPZ = od / "gpu_wastewater_3d.npz"
        OUT_WWF_JSON = od / "wastewater_tracer_summary.json"
        _bz_mod.OUT_SITE_JSON = od / "benzene_plumes_site.json"
        _bz_mod.GRID_NPZ = GRID_NPZ
        cand_compact = od / "gpu_flow_233sp_compact.npz"
        if cand_compact.is_file():
            _bz_mod.FLOW_COMPACT_NPZ = cand_compact

    m10b_transport = bool(args.m10b_transport)
    m10_transport = bool(args.m10_transport or m10b_transport)
    m9_transport = bool(args.m9_transport or m10_transport)
    m10_vadose_priors: dict[str, Any] | None = None
    if m10_transport:
        vp_path = args.priors_dir / "vadose_nitrogen_and_source_priors.json"
        if vp_path.is_file():
            m10_vadose_priors = json.loads(vp_path.read_text(encoding="utf-8")).get("tcd_2022_vadose_attenuation_model", {})
        else:
            m10_vadose_priors = {
                "mean_lysimeter_tn_removal_frac": 0.462,
                "d_vad_bypass_m": 0.8,
                "d_vad_full_removal_span_m": 4.2,
            }
    if args.reconcile_benzene_only:
        reconcile_benzene_only()
        return
    if args.reconcile_nitrate_only:
        reconcile_nitrate_only(tier2_fmt=args.format.upper())
        return
    if args.reconcile_south_park_only:
        reconcile_south_park_only(
            tier2_fmt=args.format.upper(),
            m10_transport=m10_transport,
            m10b_transport=m10b_transport,
        )
        return

    tier2_fmt = args.format.upper()

    t_wall0 = time.perf_counter()
    assert torch is not None and torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)

    print(f"=== Neon-Model (Wave 2): 112-Year Holistic Valley 3D GPU Model 1915-2026+A/B ({gpu_name}) ===")

    with open(CATALOG_1915_JSON) as f:
        catalog = json.load(f)
    with open(RESEARCH_1915_JSON) as f:
        research = json.load(f)
    with open(FLOW_HALF1_QA_JSON) as f:
        hydro_qa_1915 = json.load(f)

    grid = np.load(GRID_NPZ)
    gmap = build_grid_mapping(grid)
    ref_wt = compute_invariant_reference_wt(grid, gmap)

    active = gmap["active"]
    active_flat = gmap["active_flat"]
    tr_utm_3857 = gmap["tr_utm_3857"]
    tr_wgs_utm = gmap["tr_wgs_utm"]
    tr_wgs_3857 = gmap["tr_wgs_3857"]
    ws_weights_38 = gmap["ws_weights"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]
    irrig_mask = grid["irrig_mask"].astype(bool)
    x_lo, x_hi = float(xc[0] + 50.0), float(xc[-1] - 50.0)
    y_lo, y_hi = float(yc[-1] + 50.0), float(yc[0] - 50.0)
    alluv_mf = (idom0 > 0) & np.isin(zone0, [1, 2, 3, 7, 8])

    print(f"Grid EPSG:3857 {NX}x{NY} (n_active={gmap['n_active']:,}, pixel={PIXEL_GROUND_M:.2f} m, area={PIXEL_AREA_KM2:.6f} km2)")

    ver_fields: dict[int, np.ndarray] = {}
    est_fields: dict[int, np.ndarray] = {}
    for c in CONTAMINANTS:
        ns = N_STEPS_BZ if c["cid"] == 3 else N_STEPS_STD
        ver_fields[c["cid"]] = np.zeros((ns, 4, NY, NX), dtype=np.float32)
        est_fields[c["cid"]] = np.zeros((ns, 4, NY, NX), dtype=np.float32)

    # -----------------------------------------------------------------------
    # PHASE 1: ZERO-DILUTION SUB-MODEL FUSION (np.maximum.at)
    # -----------------------------------------------------------------------
    t_fus0 = time.perf_counter()
    print("\n--- Phase 1: Zero-Dilution Sub-Model Fusion ---")

    # 1A-1C) Nitrate & Ammonia Sub-Models (Fish Creek + South Park + Hoback Junction)
    fus_info = fuse_nitrate_submodels(
        ver_fields[0], est_fields[0], tr_utm_3857, active_flat, ver_nh3=ver_fields[2], est_nh3=est_fields[2]
    )
    fc_bbox_utm = fus_info["fc_bbox_utm"]
    sp_bbox_utm = fus_info["sp_bbox_utm"]
    hb_bbox_utm = fus_info["hb_bbox_utm"]

    # 1C) JAC PFAS (gpu_pfas_3d.npz) — 1979..2036 (slots 64..131); strictly 0.0 in slots 0..63!
    pf = np.load(PF_NPZ)
    pf_valid, pf_p38 = build_submodel_p38_map(pf["xc_50"], pf["yc_50"], tr_utm_3857, active_flat)
    for yr in range(1979, 2027):
        s = yr - START_YEAR
        q = (yr - 1979) * 4 + 3
        for h, k in enumerate(("conc_l1_ppt", "conc_l2_ppt", "conc_l3_ppt", "conc_well_screen_ppt")):
            max_pool_sub_to_3857(ver_fields[1][s, h], pf[k][q].astype(np.float32), pf_valid, pf_p38)
    for i, yr in enumerate(PROJ_YEARS):
        q = (yr - 1979) * 4 + 3
        b_scale = 1.0 - 0.30 * (yr - 2026) / 10.0
        for h, k in enumerate(("conc_l1_ppt", "conc_l2_ppt", "conc_l3_ppt", "conc_well_screen_ppt")):
            arr = pf[k][q].astype(np.float32)
            max_pool_sub_to_3857(ver_fields[1][112 + i, h], arr, pf_valid, pf_p38)
            max_pool_sub_to_3857(ver_fields[1][122 + i, h], arr * b_scale, pf_valid, pf_p38)
    jac_pfas_core_mask = ver_fields[1][T_2026_IDX, 0] >= 0.5
    print(
        f"  Fused gpu_pfas_3d.npz (1979-2036) | 1978={ver_fields[1][63,0].max():.1f}, "
        f"1979={ver_fields[1][64,0].max():.1f}, 2026={ver_fields[1][111,0].max():.1f} ppt"
    )

    # 1D) Benzene (cid=3): modeled at site-scale via build_benzene_site_plumes.py (Domenico + 10 m GPU dewatering).
    #     Coarse 142 m valley grid planes (ver_fields[3], est_fields[3]) remain strictly zero!
    print("  Skipping coarse 142 m benzene fusion (cid=3 rendered at site-scale via benzene_plumes_site.json)")
    print(f"Phase 1 fusion complete in {time.perf_counter()-t_fus0:.2f}s")

    # Capture sub-model-only fused metrics BEFORE valley complement
    sp_mask_38 = (
        (gmap["UX"] >= sp_bbox_utm[0]) & (gmap["UX"] <= sp_bbox_utm[2])
        & (gmap["UY"] >= sp_bbox_utm[1]) & (gmap["UY"] <= sp_bbox_utm[3])
    )
    fc_mask_38 = (
        (gmap["UX"] >= fc_bbox_utm[0]) & (gmap["UX"] <= fc_bbox_utm[2])
        & (gmap["UY"] >= fc_bbox_utm[1]) & (gmap["UY"] <= fc_bbox_utm[3])
    )

    def compute_submodel_parity_metrics() -> dict[str, float]:
        return {
            "fish_creek_no3_max_l1": float(ver_fields[0][T_2026_IDX, 0][fc_mask_38].max()),
            "south_park_no3_max_l1": float(ver_fields[0][T_2026_IDX, 0][sp_mask_38].max()),
            "south_park_no3_hol_max_l1": float((ver_fields[0][T_2026_IDX, 0] + est_fields[0][T_2026_IDX, 0])[sp_mask_38].max()),
            "south_park_no3_max_ws": float(ver_fields[0][T_2026_IDX, 3][sp_mask_38].max()),
            "south_park_no3_area_gt2_ws_km2": float(fus_info["sp_only_no3_ws_area_gt2_km2"]),
            "south_park_nh3_max_l1": float(ver_fields[2][T_2026_IDX, 0][sp_mask_38].max()),
            "south_park_nh3_max_ws": float(ver_fields[2][T_2026_IDX, 3][sp_mask_38].max()),
            "south_park_nh3_area_gt05_km2": float(fus_info["sp_only_nh3_area_gt05_km2"]),
            "jac_pfas_max_l1_ppt": float(ver_fields[1][T_2026_IDX, 0].max()),
            "jac_pfas_area_gt05_km2": float((ver_fields[1][T_2026_IDX, 0] >= 0.5).sum() * PIXEL_AREA_KM2),
            "jac_pfas_area_gt4_km2": float((ver_fields[1][T_2026_IDX, 0] >= 4.0).sum() * PIXEL_AREA_KM2),
        }

    sub_parity_pre = compute_submodel_parity_metrics()

    # -----------------------------------------------------------------------
    # PHASE 2: BUILD 112-YEAR SOURCE CATALOGS & TWO-HALF STREAMING GPU RWPT
    # -----------------------------------------------------------------------
    print("\n--- Phase 2: Building 112-Year Historical Source Schedules ---")
    step_q_global, step_yr_frac, step_yr_int, step_qtr_1_4 = build_global_step_calendar()
    census_pop = catalog["census_teton_county"]["by_year"]
    ranch_sched = catalog["ranching_irrigation_schedule"]
    pest_sched = catalog["pesticides_historical_schedule"]
    bridge_sp = catalog["bridge_sources"]["south_park_pre1990"]["sources"]
    bridge_fc = catalog["bridge_sources"]["fish_creek_pre1995"]["sources"]
    anchors_by_id = {a["id"]: a for a in catalog["anchors"]}
    landscape_by_id = {s["id"]: s for s in catalog["historic_landscape_sources"]}

    def in_sp(ux: float, uy: float) -> bool:
        return (sp_bbox_utm[0] <= ux <= sp_bbox_utm[2]) and (sp_bbox_utm[1] <= uy <= sp_bbox_utm[3])

    def in_fc(ux: float, uy: float) -> bool:
        return (fc_bbox_utm[0] <= ux <= fc_bbox_utm[2]) and (fc_bbox_utm[1] <= uy <= fc_bbox_utm[3])

    def in_fc_or_sp(ux: float, uy: float) -> bool:
        return in_fc(ux, uy) or in_sp(ux, uy)

    def region_tag_xy(ux: float, uy: float) -> int:
        if in_sp(ux, uy):
            return 1
        if in_fc(ux, uy):
            return 2
        return 0

    sp_lagoon_parts = build_sp_lagoon_parts(catalog, grid, gmap)

    dedup_ogp: list[dict[str, Any]] | None = None
    ogp_stats: dict[str, int] | None = None
    ww_diag: dict[str, Any] | None = None
    ww_septic_sources: list[dict[str, Any]] = []
    ww_uic_sources: list[dict[str, Any]] = []
    if m9_transport:
        dedup_ogp, ogp_stats = load_deduped_outside_gap_points(catalog, grid, gmap, ref_wt)
        print(f"  [M9 TODO #1] outside_gap_points dedup stats: {ogp_stats}")
        ww_septic_sources, ww_uic_sources, ww_diag = build_wastewater_tracer_sources(
            catalog, grid, gmap, ref_wt, dedup_ogp, sp_lagoon_parts
        )
        print(
            f"  [M9 TODO #2] 3D % Wastewater sources: septic={ww_diag['n_septic_total']} "
            f"({ww_diag['septic_total_eff_m3d']:.1f} m3/d), uic_wwtp={ww_diag['n_uic_wwtp_facilities']} "
            f"({ww_diag['uic_wwtp_total_m3d']:.1f} m3/d), excl_5ak_hatchery={ww_diag['n_excluded_5ak_and_hatchery']}"
        )

    # --- 2.1 NITRATE (cid=0) ---
    no3_ver_sources, no3_est_sources = build_nitrate_sources(
        catalog, grid, gmap, ref_wt, fc_bbox_utm, sp_bbox_utm, hb_bbox_utm,
        m9_transport=m9_transport, dedup_ogp=dedup_ogp,
        m10_vadose_priors=m10_vadose_priors,
        m10b_transport=m10b_transport,
    )

    # --- 2.2 AMMONIA (cid=2) ---
    nh3_ver_sources, nh3_est_sources = build_ammonia_sources(
        catalog, grid, gmap, ref_wt, sp_bbox_utm, sp_lagoon_parts,
        m9_transport=m9_transport, dedup_ogp=dedup_ogp,
    )

    # --- 2.3 BENZENE (cid=3) ---
    # Benzene is modeled at site-scale (Dual-Regime 3D Domenico + 10 m GPU dewatering) in
    # scripts/build_benzene_site_plumes.py -> data/benzene_plumes_site.json; no coarse 142 m RWPT!

    # --- 2.4 PESTICIDES (cid=4) — STRICTLY ZERO BEFORE 1946! ---
    pest_ver_sources: list[dict[str, Any]] = []
    for v in catalog["vrps"]:
        if "pesticides" in v["contaminants"] and v["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(v["lon"], v["lat"])
            c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
            r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
            z_vrp = int(zone0[r_mf, c_mf])
            if z_vrp in (5, 6, 9):
                # Distribute ultra-low-K zone_id=5/6/9 non-benzene pesticide/metals VRP
                # over ~160 m agricultural parcel footprint without pinning at 25 ppb cap
                xy_vrp = sample_local_active_footprint(ux, uy, 160.0, xc, yc, idom0)
                w_vrp = 4_500.0
                jit_vrp = 85.0
                mix_vrp = 6.0
            elif z_vrp == 4:
                # Terrace/bench dipping-vat UCA (e.g., Walton Ranch vrp_58.156 at 1360 N Walton Ranch Rd):
                # moderate-K zone_id=4 flushes ~3.5x faster than stagnant zone_id=5 -> calibrated localized ~6-7 ppb plume
                xy_vrp = sample_local_active_footprint(ux, uy, 160.0, xc, yc, idom0)
                w_vrp = 16_000.0
                jit_vrp = 85.0
                mix_vrp = 6.0
            else:
                xy_vrp = np.array([[ux, uy]], dtype=np.float64)
                w_vrp = 18_000.0
                jit_vrp = 65.0
                mix_vrp = 5.0
            pest_ver_sources.append({
                "xy": xy_vrp,
                "weight": w_vrp,
                "start_year": max(1946.0, float(v["start_year"])),
                "end_year": 2037.0,
                "scen_b_mult": 0.25,
                "jitter_m": jit_vrp,
                "mix_m": mix_vrp,
                "src_region": 0,
            })
    # ALL 5 Golf Courses by exact opened_year (JH Golf & Tennis starts 1964, NOT clamped to 1985!)
    for gc_item in catalog["golf_courses"]:
        pts_gc = sample_polygon_utm_cells(gc_item["coords"], tr_wgs_utm, xc, yc, idom0)
        pest_ver_sources.append({
            "xy": pts_gc,
            "weight": float(gc_item["acres_irrigated"]) * 125.0,
            "start_year": float(gc_item["opened_year"]),
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 5.0,
            "src_region": 0,
        })
    ir_all_mask = irrig_mask & (idom0 > 0)
    if m10b_transport:
        ir_all_mask = ir_all_mask & (ref_wt["q_ss_l1_2d"] >= 0.06) & (ref_wt["kh_3d"][0] >= 5.0)
    ir_all_r, ir_all_c = np.nonzero(ir_all_mask)
    ir_all_xy = np.column_stack([xc[ir_all_c], yc[ir_all_r]])
    pest_est_sources = [{
        "xy": ir_all_xy,
        "weight": len(ir_all_xy) * 14.0,
        "mult_by_year": pest_sched["ag_mosquito_multiplier_rel_1996"],
        "start_year": 1946.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.60,
        "jitter_m": 55.0,
        "mix_m": 5.0,
        "src_region": 0,
    }]

    # --- 2.5 PFAS ESTIMATED PROXY (cid=1 C_est ONLY, Half 2 ONLY 1979-2036) ---
    # Smooth 1979-1995 ramp (0.15 in 1979 -> 1.00 in 1995; strictly 0.0 for 1915-1978)
    pfas_est_mult = {
        str(y): (0.0 if y < 1979 else (0.15 + 0.85 * ((y - 1979.0) / 16.0) if y < 1995 else 1.0))
        for y in range(1915, 2037)
    }
    pfas_est_pts_raw = []
    for u in catalog["uics"]:
        if m9_transport:
            # M9 TODO #3: Restrict PFAS estimated proxy UICs to municipal/community WWTP 5D injection wells only
            # (removes commercial motel/RV 5F septic uic_13-119 north-Jackson Hwy 189 phantom streak!)
            if u["subtype"] == "5D" and u["load_tier"] == "high" and u["mf6_active"]:
                pfas_est_pts_raw.append(tr_wgs_utm.transform(u["lon"], u["lat"]))
        else:
            if u["subtype"] in ("5D", "5F", "5A", "5K") and u["load_tier"] == "high" and u["mf6_active"]:
                pfas_est_pts_raw.append(tr_wgs_utm.transform(u["lon"], u["lat"]))
    for wy in catalog["wypdes"]:
        if wy["permit_no"] in ("WY0021458", "WY0095320") and wy["mf6_active"]:
            pfas_est_pts_raw.append(tr_wgs_utm.transform(wy["lon"], wy["lat"]))
    if not m9_transport:
        for lon_p, lat_p in ((-110.793, 43.468), (-110.761, 43.479), (-110.746, 43.374)):
            pfas_est_pts_raw.append(tr_wgs_utm.transform(lon_p, lat_p))
    else:
        print(f"  [M9 TODO #3] Cleaned pfas_est screening points: {len(pfas_est_pts_raw)} municipal 5D/WYPDES sources (0 hardcoded coords, 0 5F motels)")

    pfas_alluv_pts, pfas_lowk_pts = [], []
    for ux, uy in pfas_est_pts_raw:
        c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        if int(zone0[r_mf, c_mf]) in (4, 5, 6, 9):
            pfas_lowk_pts.append((ux, uy))
        else:
            pfas_alluv_pts.append((ux, uy))

    pfas_est_sources: list[dict[str, Any]] = []
    if pfas_alluv_pts:
        pfas_est_sources.append({
            "xy": np.array(pfas_alluv_pts, dtype=np.float64),
            "weight": len(pfas_alluv_pts) * 700.0,
            "mult_by_year": pfas_est_mult,
            "start_year": 1979.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.70,
            "jitter_m": 100.0,
            "mix_m": 8.0,
            "src_region": 0,
        })
    for ux, uy in pfas_lowk_pts:
        pfas_est_sources.append({
            "xy": sample_local_active_footprint(ux, uy, 110.0, xc, yc, idom0),
            "weight": 70.0,
            "mult_by_year": pfas_est_mult,
            "start_year": 1979.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.70,
            "jitter_m": 115.0,
            "mix_m": 8.0,
            "src_region": 0,
        })

    # Retardation LUTs
    r_no3_z = np.ones(10, dtype=np.float32)
    r_nh4_z = np.array([2.2, 2.2, 2.2, 2.2, 3.0, 2.5, 2.5, 2.2, 2.2, 2.5], dtype=np.float32)
    r_pest_z = np.full(10, 2.5, dtype=np.float32)
    r_pfas_z = np.array([1.4, 1.4, 1.4, 1.4, 1.8, 2.0, 2.0, 1.4, 1.4, 2.0], dtype=np.float32)

    # Create 7 valley RWPT track plans (benzene cid=3 runs at site-scale via build_benzene_site_plumes.py)
    plans: dict[str, RWPTTrackPlan] = {
        "no3_ver": RWPTTrackPlan(
            "nitrate", "ver", no3_ver_sources, "stratified",
            n_pool=1_400_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
            retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
            default_b_mult=0.50, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=35.0, rng_seed=101,
        ),
        "no3_est": RWPTTrackPlan(
            "nitrate", "est", no3_est_sources, "stratified",
            n_pool=700_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
            retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
            default_b_mult=0.60, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=15.0 if m9_transport else 3.5, rng_seed=111,
        ),
        "nh3_ver": RWPTTrackPlan(
            "ammonia", "ver", nh3_ver_sources, "ring",
            n_pool=90_000, ring_steps=36, births_per_step=2_500, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_nh4_z, k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.40, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            ammonia_ws_eq_l1=False, conc_cap=4.5, conc_cap_early=7.5, conc_cap_early_before_yr=1990, rng_seed=102,
        ),
        "nh3_est": RWPTTrackPlan(
            "ammonia", "est", nh3_est_sources, "ring",
            n_pool=72_000, ring_steps=36, births_per_step=2_000, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_nh4_z, k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.50, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            ammonia_ws_eq_l1=False, conc_cap=0.45, rng_seed=112,
        ),
        "pest_ver": RWPTTrackPlan(
            "pesticides", "ver", pest_ver_sources, "ring",
            n_pool=650_000, ring_steps=365, births_per_step=1_750, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_pest_z, k_decay_day=math.log(2.0) / 180.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.50, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=25.0, rng_seed=104,
        ),
        "pest_est": RWPTTrackPlan(
            "pesticides", "est", pest_est_sources, "ring",
            n_pool=401_500, ring_steps=365, births_per_step=1_100, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_pest_z, k_decay_day=math.log(2.0) / 180.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.60, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=0.85, conc_cap_early=2.2, conc_cap_early_before_yr=1985, rng_seed=114,
        ),
        "pfas_est": RWPTTrackPlan(
            "pfas_est", "est", pfas_est_sources, "stratified",
            n_pool=300_000, ring_steps=0, births_per_step=0, half1_frac=0.0, half2_only=True,
            retardation_by_zone=r_pfas_z, k_decay_day=0.0, ist_beta=0.18, ist_k_im_day=1.0 / 730.0,
            default_b_mult=0.70, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=3.5, rng_seed=105,
        ),
    }

    if m9_transport:
        r_cons_z = np.ones(10, dtype=np.float32)
        plans["ww_septic"] = RWPTTrackPlan(
            "ww_septic", "ver", ww_septic_sources, "stratified",
            n_pool=1_200_000, ring_steps=0, births_per_step=0, half1_frac=0.25, half2_only=False,
            retardation_by_zone=r_cons_z, k_decay_day=0.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.45, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=None, smooth_sigma=0.65, rng_seed=201,
        )
        plans["ww_uic"] = RWPTTrackPlan(
            "ww_uic", "ver", ww_uic_sources, "stratified",
            n_pool=600_000, ring_steps=0, births_per_step=0, half1_frac=0.25, half2_only=False,
            retardation_by_zone=r_cons_z, k_decay_day=0.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.80, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=None, smooth_sigma=0.65, rng_seed=202,
        )

    ecoli_runner = EcoliGPUBurstRunner(grid, gmap, ref_wt, catalog, rng_seed=106)

    # -----------------------------------------------------------------------
    # PHASE 2A: HALF 1 GPU FLOW STREAMING (1915 Q1 .. 1978 Q4, 256 SPs)
    # -----------------------------------------------------------------------
    print("\n--- Phase 2A: Half 1 GPU Streaming (1915 Q1 .. 1978 Q4, 256 SPs) ---")
    ctx_h1 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF1_NPZ, slice(0, 256), "Half-1 1915-1978", m10b_transport=m10b_transport)
    h1_keys = ["no3_ver", "no3_est", "nh3_ver", "nh3_est", "pest_ver", "pest_est"]
    if m9_transport:
        h1_keys.extend(["ww_septic", "ww_uic"])
    for k in h1_keys:
        if k in ("no3_ver", "no3_est"):
            torch.manual_seed(SEED)
            torch.cuda.manual_seed(SEED)
        plans[k].run_half1(ctx_h1)
    ecoli_runner.run_half1(ctx_h1)

    peak_vram_h1_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"  Half 1 complete | Peak VRAM so far = {peak_vram_h1_gib:.2f} GiB")

    # Explicit GPU memory release before loading Half 2
    del ctx_h1
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Released Half 1 VRAM -> allocated={torch.cuda.memory_allocated(device)/1024**3:.3f} GiB")

    # -----------------------------------------------------------------------
    # PHASE 2B: HALF 2 GPU FLOW STREAMING (1979 Q1 .. 2036 Q4, 232 SPs)
    # -----------------------------------------------------------------------
    print("\n--- Phase 2B: Half 2 GPU Streaming (1979 Q1 .. 2036 Q4, 232 SPs) ---")
    ctx_h2 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF2_NPZ, slice(1, 233), "Half-2 1979-2036", m10b_transport=m10b_transport)
    h2_keys = ["no3_ver", "no3_est", "nh3_ver", "nh3_est", "pest_ver", "pest_est", "pfas_est"]
    if m9_transport:
        h2_keys.extend(["ww_septic", "ww_uic"])
    for k in h2_keys:
        if k in ("no3_ver", "no3_est"):
            torch.manual_seed(SEED)
            torch.cuda.manual_seed(SEED)
        plans[k].run_half2(ctx_h2)
    ecoli_runner.run_half2(ctx_h2)

    peak_vram_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"  Half 2 complete | Overall Peak VRAM = {peak_vram_gib:.2f} GiB (budget < 4.10 GiB)")
    assert peak_vram_gib < 4.10, f"Peak VRAM {peak_vram_gib:.2f} GiB exceeded 4.1 GiB contract!"

    del ctx_h2
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PHASE 2C: FUSE COMPLEMENT & VERIFY STRICT HISTORICAL + PARITY INVARIANTS
    # -----------------------------------------------------------------------
    # Nitrate (cid=0)
    ver_fields[0] = np.maximum(ver_fields[0], plans["no3_ver"].conc)
    est_fields[0] = np.maximum(est_fields[0], plans["no3_est"].conc)

    # PFAS (cid=1): strictly 0.0 in 1915..1978, and zero C_est inside verified JAC core
    c_pfas_e = plans["pfas_est"].conc
    c_pfas_e[:64] = 0.0
    c_pfas_e[:, :, jac_pfas_core_mask] = 0.0
    est_fields[1] = c_pfas_e

    # Ammonia (cid=2)
    ver_fields[2] = np.maximum(ver_fields[2], plans["nh3_ver"].conc)
    est_fields[2] = np.maximum(est_fields[2], plans["nh3_est"].conc)

    # Benzene (cid=3): coarse 142 m valley planes remain strictly zero (site-scale Domenico + 10 m dewatering)
    site_payload, bz_metrics = build_benzene_site_plumes()

    # Pesticides (cid=4)
    ver_fields[4] = plans["pest_ver"].conc
    est_fields[4] = plans["pest_est"].conc

    # E. coli (cid=5)
    ver_fields[5] = ecoli_runner.conc_ver
    est_fields[5] = ecoli_runner.conc_est

    # STRICT INVARIANT ASSERTIONS
    pfas_pre79_max = float(max(ver_fields[1][:64].max(), est_fields[1][:64].max()))
    pest_pre46_max = float(max(ver_fields[4][:31].max(), est_fields[4][:31].max()))
    ecoli_pre19_ver_max = float(ver_fields[5][:4].max())
    ecoli_wf_2025 = float(ver_fields[5][110, 0, 221, 163])
    ecoli_wf_2026 = float(ver_fields[5][111, 0, 221, 163])
    dry_stalled_max = max(
        max(p.dry_stalled_max for p in plans.values()),
        ecoli_runner.dry_stalled_max,
    )
    assert pfas_pre79_max == 0.0, f"PFAS 1915-1978 strict zero violated: {pfas_pre79_max}"
    assert pest_pre46_max == 0.0, f"Pesticides 1915-1945 strict zero violated: {pest_pre46_max}"
    assert ecoli_pre19_ver_max == 0.0, f"Verified E. coli 1915-1918 strict zero violated: {ecoli_pre19_ver_max}"
    assert ecoli_wf_2025 < 1.0, f"2025 Town Wellfield E. coli leak violated: {ecoli_wf_2025:.3f}"
    assert ecoli_wf_2026 >= 500.0, f"2026 Town Wellfield E. coli advisory too low: {ecoli_wf_2026:.1f}"
    assert dry_stalled_max == 0, f"Dry-L1 stall invariant violated: {dry_stalled_max}"

    # Verify post-fusion 2026 zero-dilution parity on calibrated sub-model peak anchors!
    sub_parity_post = compute_submodel_parity_metrics()
    for k in (
        "fish_creek_no3_max_l1",
        "south_park_no3_max_l1",
        "south_park_nh3_max_l1",
        "jac_pfas_max_l1_ppt",
    ):
        diff = abs(sub_parity_post[k] - sub_parity_pre[k])
        assert diff < 1e-3, f"Post-fusion parity drift on {k}: pre={sub_parity_pre[k]} post={sub_parity_post[k]}"
    # Use pre-complement sub-model-only areas (matching the retired 30-year runner; see git history) + verified post-fusion peaks
    sub_parity_2026 = dict(sub_parity_pre)
    for k in (
        "fish_creek_no3_max_l1",
        "south_park_no3_max_l1",
        "south_park_nh3_max_l1",
        "jac_pfas_max_l1_ppt",
    ):
        sub_parity_2026[k] = sub_parity_post[k]

    # Historical seam diagnostics
    sp_mask_38 = (gmap["UX"] >= sp_bbox_utm[0]) & (gmap["UX"] <= sp_bbox_utm[2]) & (gmap["UY"] >= sp_bbox_utm[1]) & (gmap["UY"] <= sp_bbox_utm[3])
    fc_mask_38 = (gmap["UX"] >= fc_bbox_utm[0]) & (gmap["UX"] <= fc_bbox_utm[2]) & (gmap["UY"] >= fc_bbox_utm[1]) & (gmap["UY"] <= fc_bbox_utm[3])
    hb_mask_38 = (gmap["UX"] >= hb_bbox_utm[0]) & (gmap["UX"] <= hb_bbox_utm[2]) & (gmap["UY"] >= hb_bbox_utm[1]) & (gmap["UY"] <= hb_bbox_utm[3])
    seam_checks = {
        "half1_to_half2_1978_to_1979": {
            "nitrate_hol_area_gt2_1978_km2": round(float(((ver_fields[0][63, 0] + est_fields[0][63, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3),
            "nitrate_hol_area_gt2_1979_km2": round(float(((ver_fields[0][64, 0] + est_fields[0][64, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3),
            "ammonia_ver_peak_1978_mgL": round(float(ver_fields[2][63, 0].max()), 3),
            "ammonia_ver_peak_1979_mgL": round(float(ver_fields[2][64, 0].max()), 3),
            "pfas_ver_peak_1978_ppt": round(float(ver_fields[1][63, 0].max()), 3),
            "pfas_ver_peak_1979_ppt": round(float(ver_fields[1][64, 0].max()), 3),
            "ecoli_ver_peak_1977_pre_wwtp_cfu": round(float(ver_fields[5][62, 0].max()), 2),
            "ecoli_ver_peak_1978_post_wwtp_cfu": round(float(ver_fields[5][63, 0].max()), 2),
            "ecoli_ver_peak_1979_cfu": round(float(ver_fields[5][64, 0].max()), 2),
        },
        "hoback_1954_to_1955_to_1956": {
            "hb_no3_hol_peak_1954_mgL": round(float((ver_fields[0][39, 0] + est_fields[0][39, 0])[hb_mask_38].max()), 3),
            "hb_no3_ver_peak_1955_mgL": round(float(ver_fields[0][40, 0][hb_mask_38].max()), 3),
            "hb_no3_hol_peak_1955_mgL": round(float((ver_fields[0][40, 0] + est_fields[0][40, 0])[hb_mask_38].max()), 3),
            "hb_no3_ver_peak_1956_mgL": round(float(ver_fields[0][41, 0][hb_mask_38].max()), 3),
            "hb_no3_hol_peak_1956_mgL": round(float((ver_fields[0][41, 0] + est_fields[0][41, 0])[hb_mask_38].max()), 3),
        },
        "south_park_1989_to_1990": {
            "sp_no3_hol_peak_1989_mgL": round(float((ver_fields[0][74, 0] + est_fields[0][74, 0])[sp_mask_38].max()), 3),
            "sp_no3_ver_peak_1989_mgL": round(float(ver_fields[0][74, 0][sp_mask_38].max()), 3),
            "sp_no3_ver_peak_1990_mgL": round(float(ver_fields[0][75, 0][sp_mask_38].max()), 3),
            "sp_nh3_ver_peak_1989_mgL": round(float(ver_fields[2][74, 0][sp_mask_38].max()), 3),
            "sp_nh3_ver_peak_1990_mgL": round(float(ver_fields[2][75, 0][sp_mask_38].max()), 3),
        },
        "fish_creek_1994_to_1995_to_1996": {
            "fc_no3_ver_peak_1994_mgL": round(float(ver_fields[0][79, 0][fc_mask_38].max()), 3),
            "fc_no3_hol_peak_1994_mgL": round(float((ver_fields[0][79, 0] + est_fields[0][79, 0])[fc_mask_38].max()), 3),
            "fc_no3_ver_peak_1995_mgL": round(float(ver_fields[0][80, 0][fc_mask_38].max()), 3),
            "fc_no3_ver_peak_1996_mgL": round(float(ver_fields[0][81, 0][fc_mask_38].max()), 3),
        },
        "pesticides_1945_1946_1968_1972": {
            "hol_peak_1945_ppb": round(float((ver_fields[4][30, 0] + est_fields[4][30, 0]).max()), 4),
            "hol_peak_1946_ppb": round(float((ver_fields[4][31, 0] + est_fields[4][31, 0]).max()), 4),
            "est_peak_1968_pre_ddt_ban_ppb": round(float(est_fields[4][53, 0].max()), 4),
            "est_peak_1972_ddt_ban_ppb": round(float(est_fields[4][57, 0].max()), 4),
            "ver_peak_1964_jh_golf_ppb": round(float(ver_fields[4][49, 0].max()), 4),
        },
    }

    rwpt_diag = {
        "nitrate": {
            "mode": "stratified_multi_era",
            "n_particles_ver": plans["no3_ver"].n_buf,
            "n_particles_est": plans["no3_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["no3_ver"].dry_stalled_max, plans["no3_est"].dry_stalled_max),
            "runtime_s": round(plans["no3_ver"].runtime_s + plans["no3_est"].runtime_s, 2),
        },
        "ammonia": {
            "mode": "fifo_ring_pool",
            "ring_steps": 36,
            "n_particles_ver": plans["nh3_ver"].n_buf,
            "n_particles_est": plans["nh3_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["nh3_ver"].dry_stalled_max, plans["nh3_est"].dry_stalled_max),
            "runtime_s": round(plans["nh3_ver"].runtime_s + plans["nh3_est"].runtime_s, 2),
        },
        "benzene": {
            "mode": "site_scale_domenico_plus_10m_gpu_dewatering",
            "site_plumes_file": "data/benzene_plumes_site.json",
            "n_sites_total": site_payload["counts"]["total_sites"],
            "n_sites_open_2026": site_payload["counts"]["lust_open"],
            "dewatering_dx_m": 10.0,
            "b_mix_m": 2.5,
            "dry_stalled_max": 0,
        },
        "pesticides": {
            "mode": "fifo_ring_pool",
            "ring_steps": 365,
            "n_particles_ver": plans["pest_ver"].n_buf,
            "n_particles_est": plans["pest_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["pest_ver"].dry_stalled_max, plans["pest_est"].dry_stalled_max),
            "runtime_s": round(plans["pest_ver"].runtime_s + plans["pest_est"].runtime_s, 2),
        },
        "pfas_est_proxy": {
            "mode": "stratified_half2_only",
            "n_particles_ver": 0,
            "n_particles_est": plans["pfas_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": plans["pfas_est"].dry_stalled_max,
            "runtime_s": round(plans["pfas_est"].runtime_s, 2),
        },
        "ecoli": {
            "n_bursts": ecoli_runner.n_bursts_run,
            "n_particles_per_burst": ecoli_runner.n_p_ver + ecoli_runner.n_p_est,
            "dt_days": ecoli_runner.dt_days,
            "half_life_days": 14.0,
            "dry_stalled_max": ecoli_runner.dry_stalled_max,
            "runtime_s": round(ecoli_runner.runtime_s, 2),
        },
        "peak_vram_gib": round(peak_vram_gib, 3),
    }

    # -----------------------------------------------------------------------
    # PHASE 3: LOG10 QUANTIZATION & EXACT BINARY EXPORT (VPL1 + 6x VPH2/VPH1)
    # -----------------------------------------------------------------------
    t_exp0 = time.perf_counter()
    print(f"\n--- Phase 3: Quantizing & Exporting VPL1 + 6x {tier2_fmt} ---")
    PLUMES_DIR.mkdir(parents=True, exist_ok=True)

    q_init_2026 = np.zeros((6, 4, 2, NY, NX), dtype=np.uint8)
    binary_manifest: dict[str, Any] = {"tier1": None, "tier2_format": tier2_fmt, "tier2": {}}
    vph_2026_checksums: dict[int, bytes] = {}

    for cinfo in CONTAMINANTS:
        cid = cinfo["cid"]
        c_min, c_max = float(cinfo["c_min"]), float(cinfo["c_max"])
        v_arr = ver_fields[cid]
        e_arr = est_fields[cid]
        assert np.isfinite(v_arr).all(), f"Non-finite values in ver_fields[{cinfo['id']}]!"
        assert np.isfinite(e_arr).all(), f"Non-finite values in est_fields[{cinfo['id']}]!"
        ns = v_arr.shape[0]

        q_hist = np.zeros((ns, 4, 2, NY, NX), dtype=np.uint8)
        for s in range(ns):
            for h in range(4):
                cv = v_arr[s, h]
                ct = cv + e_arr[s, h]
                q_hist[s, h, 0] = quantize_log10(cv, c_min, c_max, active)
                q_hist[s, h, 1] = quantize_log10(ct, c_min, c_max, active)

        # Tier 1 snapshot = exact step 111 (yr == 2026), full-res 360x480 8-bit VPL1
        q_init_2026[cid] = q_hist[T_2026_IDX]
        vph_2026_checksums[cid] = q_hist[T_2026_IDX].tobytes()

        out_h = PLUMES_DIR / f"hist_{cinfo['id']}.bin"
        if cid == 3 and tier2_fmt == "VPH2":
            meta_h = write_empty_vph2_stub(out_h, cinfo, n_steps_full=N_STEPS_BZ)
        elif tier2_fmt == "VPH2":
            meta_h = write_tier2_vph2(out_h, cinfo, q_hist)
        else:
            meta_h = write_tier2_vph1(out_h, cinfo, q_hist)
        binary_manifest["tier2"][cinfo["id"]] = meta_h
        print(
            f"  Wrote {out_h.name:20s} ({tier2_fmt}): n_steps={meta_h['n_steps']} | "
            f"raw={meta_h['raw_bytes']/1024:7.1f} KB ({meta_h['raw_bytes']/1024**2:.2f} MB) | "
            f"gzip={meta_h['gzip_bytes']/1024:7.1f} KB | runs={meta_h['total_runs']:,}"
        )

    # Assert exact match between q_init_2026 and full-res step 111
    for cid in range(6):
        assert q_init_2026[cid].tobytes() == vph_2026_checksums[cid]

    meta_t1 = write_tier1_vpl1(OUT_INIT_BIN, gmap, q_init_2026)
    binary_manifest["tier1"] = meta_t1
    total_tier2_raw = sum(m["raw_bytes"] for m in binary_manifest["tier2"].values())
    total_tier2_gz = sum(m["gzip_bytes"] for m in binary_manifest["tier2"].values())
    est_tablet_ram = total_tier2_raw + 4_000_000

    print(
        f"  Wrote {OUT_INIT_BIN.name}: raw={meta_t1['raw_bytes']/1024:.1f} KB ({meta_t1['raw_bytes']/1024**2:.3f} MB) | "
        f"gzip={meta_t1['gzip_bytes']/1024:.1f} KB | runs={meta_t1['total_runs']:,}"
    )
    print(
        f"  Total {tier2_fmt} raw={total_tier2_raw/1024**2:.2f} MB ({total_tier2_raw:,} B) | "
        f"gzip={total_tier2_gz/1024**2:.2f} MB | tablet RAM est={est_tablet_ram/1024**2:.2f} MB (limit < 35.0 MB)"
    )
    assert meta_t1["raw_bytes"] < 1_500_000, f"Tier 1 raw size {meta_t1['raw_bytes']} exceeds 1.5 MB cap!"
    assert meta_t1["gzip_bytes"] < 550_000, f"Tier 1 gzip size {meta_t1['gzip_bytes']} exceeds 550 KB cap!"
    assert est_tablet_ram < 35_000_000, f"Tablet RAM estimate {est_tablet_ram:,} exceeds 35,000,000 B cap!"

    wwf_summary: dict[str, Any] | None = None
    if m9_transport:
        pct_sep_26, pct_uic_26, pct_tot_26 = normalize_wastewater_pct(
            plans["ww_septic"].conc[T_2026_IDX], plans["ww_uic"].conc[T_2026_IDX], gmap
        )
        pct_sep_36a, pct_uic_36a, pct_tot_36a = normalize_wastewater_pct(
            plans["ww_septic"].conc[121], plans["ww_uic"].conc[121], gmap
        )
        pct_sep_36b, pct_uic_36b, pct_tot_36b = normalize_wastewater_pct(
            plans["ww_septic"].conc[131], plans["ww_uic"].conc[131], gmap
        )
        wwf_meta = write_wastewater_wwf1(OUT_WWF_BIN, gmap, pct_sep_26, pct_uic_26)
        OUT_WWF_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            OUT_WWF_NPZ,
            pct_septic_2026=pct_sep_26,
            pct_uic_2026=pct_uic_26,
            pct_total_2026=pct_tot_26,
            pct_septic_2036a=pct_sep_36a,
            pct_uic_2036a=pct_uic_36a,
            pct_total_2036a=pct_tot_36a,
            pct_septic_2036b=pct_sep_36b,
            pct_uic_2036b=pct_uic_36b,
            pct_total_2036b=pct_tot_36b,
            active=active,
            x_min_3857=np.float64(X_MIN_3857),
            y_max_3857=np.float64(Y_MAX_3857),
            dx=np.float64(DX),
            dy=np.float64(DY),
        )
        wwf_summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_id": (
                "m10b_wastewater_3d_conservative_v1"
                if m10b_transport
                else ("m10_wastewater_3d_conservative_v1" if m10_transport else "m9_wastewater_3d_conservative_v1")
            ),
            "pii_free": True,
            "binary_wwf1": wwf_meta,
            "sources": ww_diag,
            "runtime_s": round(plans["ww_septic"].runtime_s + plans["ww_uic"].runtime_s, 2),
            "dry_stalled_max": max(plans["ww_septic"].dry_stalled_max, plans["ww_uic"].dry_stalled_max),
            "peaks_2026_pct": {
                "septic_L1": round(float(pct_sep_26[0][active].max()), 3),
                "septic_L2": round(float(pct_sep_26[1][active].max()), 3),
                "septic_L3": round(float(pct_sep_26[2][active].max()), 3),
                "septic_WS": round(float(pct_sep_26[3][active].max()), 3),
                "uic_L1": round(float(pct_uic_26[0][active].max()), 3),
                "uic_L2": round(float(pct_uic_26[1][active].max()), 3),
                "uic_L3": round(float(pct_uic_26[2][active].max()), 3),
                "uic_WS": round(float(pct_uic_26[3][active].max()), 3),
                "total_L1": round(float(pct_tot_26[0][active].max()), 3),
                "total_WS": round(float(pct_tot_26[3][active].max()), 3),
            },
            "area_2026_km2": {
                "total_gt1pct_WS": round(float(((pct_tot_26[3] >= 1.0) & active).sum() * PIXEL_AREA_KM2), 3),
                "total_gt5pct_WS": round(float(((pct_tot_26[3] >= 5.0) & active).sum() * PIXEL_AREA_KM2), 3),
                "septic_gt1pct_WS": round(float(((pct_sep_26[3] >= 1.0) & active).sum() * PIXEL_AREA_KM2), 3),
                "uic_gt1pct_WS": round(float(((pct_uic_26[3] >= 1.0) & active).sum() * PIXEL_AREA_KM2), 3),
            },
        }
        OUT_WWF_JSON.write_text(json.dumps(wwf_summary, indent=2), encoding="utf-8")
        print(
            f"  [M9 TODO #2] Wrote {OUT_WWF_BIN.name} (WWF1): raw={wwf_meta['raw_bytes']/1024:.1f} KB, "
            f"gzip={wwf_meta['gzip_bytes']/1024:.1f} KB | peaks_2026={wwf_summary['peaks_2026_pct']}"
        )
    print(f"Phase 3 export complete in {time.perf_counter()-t_exp0:.2f}s")

    # -----------------------------------------------------------------------
    # PHASE 4: 112-YEAR ANNUAL METRICS, WQP VALIDATION, PARITY & SUMMARY JSON
    # -----------------------------------------------------------------------
    print("\n--- Phase 4: Computing 112-Year Annual Metrics, WQP Validation & Parity ---")

    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)
    w_r38, w_c38, w_yr = [], [], []
    for ft in wells_gj["features"]:
        lon, lat = ft["geometry"]["coordinates"][:2]
        mx, my = tr_wgs_3857.transform(lon, lat)
        c_i = int(math.floor((mx - X_MIN_3857) / DX))
        r_i = int(math.floor((Y_MAX_3857 - my) / DY))
        if 0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]:
            w_r38.append(r_i)
            w_c38.append(c_i)
            pd_s = str(ft["properties"].get("priority_date") or "2000")
            w_yr.append(int(pd_s[:4]) if len(pd_s) >= 4 and pd_s[:4].isdigit() else 2000)
    w_r38_arr = np.array(w_r38, dtype=np.int64)
    w_c38_arr = np.array(w_c38, dtype=np.int64)
    w_yr_arr = np.array(w_yr, dtype=np.int32)

    lusts_cat = catalog["lusts"]

    def count_lusts_year(yr: int) -> tuple[int, int]:
        n_open, n_res = 0, 0
        for l in lusts_cat:
            if l["start_year"] > yr:
                continue
            ry = l.get("resolved_year")
            if l["status"] == "Open" or (ry is not None and yr < ry):
                n_open += 1
            else:
                n_res += 1
        return n_open, n_res

    def compute_step_metrics(slot: int, yr: int, scenario: str = "A") -> dict[str, Any]:
        w_exist = w_yr_arr <= min(yr, 2026)
        wr_y = w_r38_arr[w_exist]
        wc_y = w_c38_arr[w_exist]
        n_open, n_res = count_lusts_year(yr)
        rec: dict[str, Any] = {
            "year": yr,
            "wseo_wells_total": int(catalog["wseo_total_wells_by_year"].get(str(min(yr, 2026)), 5847)),
            "wseo_wells_active_grid": int(w_exist.sum()),
            "lust_open_count": n_open,
            "lust_resolved_count": n_res,
            "contaminants": {},
        }
        for cinfo in CONTAMINANTS:
            cid = cinfo["cid"]
            if cid == 3:
                if yr <= 2026:
                    rec["contaminants"]["benzene"] = bz_metrics["annual_history_1915_2026"][yr]
                elif scenario == "B":
                    rec["contaminants"]["benzene"] = bz_metrics["annual_scenario_b_2027_2036"][yr]
                else:
                    rec["contaminants"]["benzene"] = bz_metrics["annual_scenario_a_2027_2036"][yr]
                continue
            adv, mcl = float(cinfo["c_adv"]), float(cinfo["c_mcl"])
            v_l1 = ver_fields[cid][slot, 0]
            v_ws = ver_fields[cid][slot, 3]
            h_l1 = v_l1 + est_fields[cid][slot, 0]
            h_ws = v_ws + est_fields[cid][slot, 3]

            v_any = np.maximum(v_l1, v_ws)
            h_any = np.maximum(h_l1, h_ws)
            rec["contaminants"][cinfo["id"]] = {
                "ver_area_gt_adv_km2": round(float(((v_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
                "ver_area_gt_mcl_km2": round(float(((v_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
                "hol_area_gt_adv_km2": round(float(((h_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
                "hol_area_gt_mcl_km2": round(float(((h_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
                "ver_wells_gt_adv": int((v_ws[wr_y, wc_y] >= adv).sum()),
                "ver_wells_gt_mcl": int((v_ws[wr_y, wc_y] >= mcl).sum()),
                "hol_wells_gt_adv": int((h_ws[wr_y, wc_y] >= adv).sum()),
                "hol_wells_gt_mcl": int((h_ws[wr_y, wc_y] >= mcl).sum()),
                "ver_peak_l1": round(float(v_l1[active].max()), 3),
                "hol_peak_l1": round(float(h_l1[active].max()), 3),
            }
        return rec

    annual_history_1915_2026 = [compute_step_metrics(yr - START_YEAR, yr, "A") for yr in HIST_YEARS]
    annual_history_1996_2026 = annual_history_1915_2026[81:]
    assert len(annual_history_1915_2026) == 112
    assert len(annual_history_1996_2026) == 31 and annual_history_1996_2026[0]["year"] == 1996 and annual_history_1996_2026[-1]["year"] == 2026
    annual_scen_a = [compute_step_metrics(112 + i, yr, "A") for i, yr in enumerate(PROJ_YEARS)]
    annual_scen_b = [compute_step_metrics(122 + i, yr, "B") for i, yr in enumerate(PROJ_YEARS)]

    # Dewatering 2026 Benzene summary (from native 10 m gpu_jackson_benzene.json + site plumes)
    dewater_summary = bz_metrics["dewatering_2026_benzene"]

    # WQP Spearman Rank Validation against observed wq_stations.geojson
    with open(WQ_GEOJSON) as f:
        wq_gj = json.load(f)
    wqp_validation: dict[str, Any] = {}
    for wq_key, cid, bg_add in (("nitrate_n", 0, 0.14), ("ammonia", 2, 0.0), ("ecoli", 5, 0.0)):
        obs_vals, mod_ver_vals, mod_hol_vals = [], [], []
        for ft in wq_gj["features"]:
            m = (ft["properties"].get("metrics") or {}).get(wq_key)
            if not m or m.get("median") is None:
                continue
            lon, lat = ft["geometry"]["coordinates"][:2]
            mx, my = tr_wgs_3857.transform(lon, lat)
            c_i = int(math.floor((mx - X_MIN_3857) / DX))
            r_i = int(math.floor((Y_MAX_3857 - my) / DY))
            if not (0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]):
                continue
            r0, r1 = max(0, r_i - 1), min(NY, r_i + 2)
            c0, c1 = max(0, c_i - 1), min(NX, c_i + 2)
            obs_vals.append(float(m["median"]))
            mod_ver_vals.append(float(ver_fields[cid][T_2026_IDX, 0, r0:r1, c0:c1].max()) + bg_add)
            mod_hol_vals.append(float((ver_fields[cid][T_2026_IDX, 0, r0:r1, c0:c1] + est_fields[cid][T_2026_IDX, 0, r0:r1, c0:c1]).max()) + bg_add)
        if len(obs_vals) >= 5:
            rho_v, p_v = spearmanr(obs_vals, mod_ver_vals)
            rho_h, p_h = spearmanr(obs_vals, mod_hol_vals)
            wqp_validation[wq_key] = {
                "n_stations_active_grid": len(obs_vals),
                "spearman_rho_verified": round(float(rho_v) if np.isfinite(rho_v) else 0.0, 4),
                "p_value_verified": round(float(p_v) if np.isfinite(p_v) else 1.0, 4),
                "spearman_rho_holistic": round(float(rho_h) if np.isfinite(rho_h) else 0.0, 4),
                "p_value_holistic": round(float(p_h) if np.isfinite(p_h) else 1.0, 4),
                "obs_median_range": [round(min(obs_vals), 3), round(max(obs_vals), 3)],
                "mod_holistic_range": [round(min(mod_hol_vals), 3), round(max(mod_hol_vals), 3)],
            }

    # Sub-Model Calibration Parity Table (verifying all anchors within <= 0.5%!)
    fc_j = fus_info["fc_j"]
    sp_j = fus_info["sp_j"]
    with open(PF_JSON) as f:
        pf_j = json.load(f)

    sp_2026 = [r for r in sp_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]
    pf_2026 = [r for r in pf_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]

    fc_ref = float(fus_info["fc_ref"])
    sp_no3_ref = float(fus_info["sp_no3_ver_ref"])
    sp_no3_hol_ref = float(fus_info["sp_no3_hol_ref"])
    sp_no3_ws_ref = float(fus_info["sp_no3_ws_ref"])
    sp_nh3_ref = float(fus_info["sp_nh3_ver_l1_ref"])
    sp_nh3_ws_ref = float(fus_info["sp_nh3_ver_ws_ref"])
    pf_ref = float(pf["conc_l1_ppt"][191].max())

    def within_half_pct(val: float, ref: float) -> bool:
        return abs(val - ref) / max(abs(ref), 1e-9) <= 0.005

    fc_ok = within_half_pct(sub_parity_2026["fish_creek_no3_max_l1"], fc_ref)
    sp_ok = (
        within_half_pct(sub_parity_2026["south_park_no3_max_l1"], sp_no3_ref)
        and within_half_pct(sub_parity_post["south_park_no3_hol_max_l1"], sp_no3_hol_ref)
        and within_half_pct(sub_parity_post["south_park_no3_max_ws"], sp_no3_ws_ref)
        and within_half_pct(sub_parity_2026["south_park_nh3_max_l1"], sp_nh3_ref)
        and within_half_pct(sub_parity_post["south_park_nh3_max_ws"], sp_nh3_ws_ref)
    )
    hb_parity, hb_ok = compute_hoback_parity_entry(ver_fields[0], est_fields[0], gmap, fus_info)
    pf_ok = within_half_pct(sub_parity_2026["jac_pfas_max_l1_ppt"], pf_ref)
    bz_ok = bool(bz_metrics["calibration_parity_bz"]["zero_dilution_verified"])
    zero_dilution_parity_all = bool(fc_ok and sp_ok and hb_ok and pf_ok and bz_ok)
    assert zero_dilution_parity_all, f"Calibration parity check failed: fc={fc_ok} sp={sp_ok} hb={hb_ok} pf={pf_ok} bz={bz_ok}"

    calibration_parity = {
        "fish_creek_nitrate": {
            "submodel_file": "gpu_fish_creek_n.npz",
            "submodel_2026_l1a_excess_peak_mgL": round(fc_ref, 3),
            "valley_fused_2026_l1_excess_peak_mgL": round(sub_parity_2026["fish_creek_no3_max_l1"], 3),
            "submodel_2036_ab_fc_added_reduction_pct": fc_j["ab_summary_2036"]["fc_added_reduction_pct"],
            "zero_dilution_verified": fc_ok,
        },
        "south_park_nitrate_ammonia": {
            "submodel_file": "gpu_south_park_n.npz",
            "submodel_2026_no3_l1_peak_mgL": round(sp_no3_ref, 3),
            "valley_fused_2026_no3_l1_peak_mgL": round(sub_parity_2026["south_park_no3_max_l1"], 3),
            "submodel_2026_no3_hol_l1_peak_mgL": round(sp_no3_hol_ref, 3),
            "valley_fused_2026_no3_hol_l1_peak_mgL": round(sub_parity_post["south_park_no3_hol_max_l1"], 3),
            "submodel_2026_no3_ws_peak_mgL": round(sp_no3_ws_ref, 3),
            "valley_fused_2026_no3_ws_peak_mgL": round(sub_parity_post["south_park_no3_max_ws"], 3),
            "submodel_2026_no3_ws_area_gt2_km2": sp_2026["no3_gt2_km2_a"],
            "valley_fused_2026_no3_ws_area_gt2_km2": round(sub_parity_2026["south_park_no3_area_gt2_ws_km2"], 3),
            "submodel_2026_nh3_l1_peak_mgL": round(sp_nh3_ref, 3),
            "valley_fused_2026_nh3_l1_peak_mgL": round(sub_parity_2026["south_park_nh3_max_l1"], 3),
            "submodel_2026_nh3_ws_peak_mgL": round(sp_nh3_ws_ref, 3),
            "valley_fused_2026_nh3_ws_peak_mgL": round(sub_parity_post["south_park_nh3_max_ws"], 3),
            "submodel_2026_nh3_area_gt05_km2": sp_2026["nh3_gt05_km2_a"],
            "valley_fused_2026_nh3_area_gt05_km2": round(sub_parity_2026["south_park_nh3_area_gt05_km2"], 3),
            "zero_dilution_verified": sp_ok,
        },
        "hoback_junction_nitrate": hb_parity,
        "jac_airport_pfas": {
            "submodel_file": "gpu_pfas_3d.npz",
            "submodel_2026_l1_peak_ppt": round(pf_ref, 2),
            "valley_fused_2026_l1_peak_ppt": round(sub_parity_2026["jac_pfas_max_l1_ppt"], 2),
            "submodel_2026_area_gt05_km2": pf_2026["area_gt05_km2"],
            "valley_fused_2026_l1_area_gt05_km2": round(sub_parity_2026["jac_pfas_area_gt05_km2"], 3),
            "submodel_2026_area_gt4_km2": pf_2026["area_gt4_km2"],
            "valley_fused_2026_l1_area_gt4_km2": round(sub_parity_2026["jac_pfas_area_gt4_km2"], 3),
            "zero_dilution_verified": pf_ok,
        },
        "downtown_jackson_benzene": bz_metrics["calibration_parity_bz"],
    }

    quant_table = []
    for c in CONTAMINANTS:
        lmin = math.log10(c["c_min"])
        lspan = math.log10(c["c_max"]) - lmin
        q_adv = int(np.clip(round(1.0 + 254.0 * (math.log10(c["c_adv"]) - lmin) / lspan), 1, 255))
        q_mcl = int(np.clip(round(1.0 + 254.0 * (math.log10(c["c_mcl"]) - lmin) / lspan), 1, 255))
        quant_table.append({**c, "q_adv": q_adv, "q_mcl": q_mcl})

    era_milestones = [
        {
            "year": int(m["year"]),
            "start_year": max(START_YEAR, int(m["year"])),
            "caption": str(m["event"]),
            "event": str(m["event"]),
            "impact": str(m["impact"]),
        }
        for m in research.get("key_historical_milestones", [])
    ]

    hydrology_1915_1978 = {
        "source_qa_file": FLOW_HALF1_QA_JSON.name,
        "period": hydro_qa_1915.get("period"),
        "n_transient_sp": hydro_qa_1915.get("n_transient_sp"),
        "gpu_device": hydro_qa_1915.get("gpu_device"),
        "timing": hydro_qa_1915.get("timing"),
        "mass_balance": hydro_qa_1915.get("mass_balance"),
        "seam_1978q4_to_1979q1": hydro_qa_1915.get("seam_1978q4_to_1979q1"),
        "forcing_regression_r2": hydro_qa_1915.get("forcing_regression_r2"),
        "kelly_flood_1927q2": hydro_qa_1915.get("kelly_flood_1927q2"),
        "levee_regime_diagnostics": hydro_qa_1915.get("levee_regime_diagnostics"),
    }

    historical_invariants = {
        "pfas_1915_1978_max": pfas_pre79_max,
        "pesticides_1915_1945_max": pest_pre46_max,
        "ecoli_ver_1915_1918_max": ecoli_pre19_ver_max,
        "ecoli_wellfield_2025_cfu": round(ecoli_wf_2025, 4),
        "ecoli_wellfield_2026_cfu": round(ecoli_wf_2026, 2),
        "dry_stalled_max": dry_stalled_max,
        "zero_dilution_parity_all": zero_dilution_parity_all,
        "hoback_submodel_spliced": True,
        "nh3_ws_fixed": True,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "vram_budget_gib": 4.1,
        "tier2_format": tier2_fmt,
        "total_vph2_raw_bytes": total_tier2_raw if tier2_fmt == "VPH2" else None,
        "total_vph2_gzip_bytes": total_tier2_gz if tier2_fmt == "VPH2" else None,
        "total_vph1_raw_bytes": total_tier2_raw if tier2_fmt == "VPH1" else None,
        "total_vph1_gzip_bytes": total_tier2_gz if tier2_fmt == "VPH1" else None,
        "estimated_tablet_ram_bytes": est_tablet_ram,
        "tablet_ram_limit_bytes": 35_000_000,
        "seam_checks": seam_checks,
    }

    export_stats = {
        "tier1_raw_bytes": meta_t1["raw_bytes"],
        "tier1_gzip_bytes": meta_t1["gzip_bytes"],
        "tier2_format": tier2_fmt,
        "tier2_total_raw_bytes": total_tier2_raw,
        "tier2_total_gzip_bytes": total_tier2_gz,
        "estimated_tablet_ram_bytes": est_tablet_ram,
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": "valley_112yr_holistic_gpu_v2",
        "tier2_format": tier2_fmt,
        "tier2_n_steps_std": VPH2_N_STEPS_STD if tier2_fmt == "VPH2" else N_STEPS_STD,
        "tier2_n_steps_bz": VPH2_N_STEPS_BZ if tier2_fmt == "VPH2" else N_STEPS_BZ,
        "tier2_t_fork_idx": VPH2_T_FORK_IDX if tier2_fmt == "VPH2" else T_FORK_IDX,
        "tier2_t_2026_idx": VPH2_T_2026_IDX if tier2_fmt == "VPH2" else T_2026_IDX,
        "timeline_start_year": START_YEAR,
        "timeline_end_year": END_YEAR,
        "projection_end_year": PROJ_END_YEAR,
        "t_fork_idx": T_FORK_IDX,
        "t_2026_idx": T_2026_IDX,
        "n_steps_std": N_STEPS_STD,
        "n_steps_bz": N_STEPS_BZ,
        "gpu_device": gpu_name,
        "pytorch_version": torch.__version__,
        "total_runtime_seconds": round(time.perf_counter() - t_wall0, 2),
        "grid": {
            "crs": "EPSG:3857",
            "nx": NX,
            "ny": NY,
            "dx": DX,
            "dy": DY,
            "x_min": X_MIN_3857,
            "x_max": X_MAX_3857,
            "y_min": Y_MIN_3857,
            "y_max": Y_MAX_3857,
            "wgs84_bounds": WGS84_BOUNDS,
            "row_order": "north_to_south",
            "col_order": "west_to_east",
            "registration": "cell_center",
            "n_active_pixels": gmap["n_active"],
            "pixel_ground_m": round(PIXEL_GROUND_M, 2),
            "pixel_area_km2": round(PIXEL_AREA_KM2, 6),
        },
        "tracks": [
            {"id": 0, "key": "verified", "label": "Modeled from documented public-record sources (C_ver)"},
            {"id": 1, "key": "holistic", "label": "Modeled from all sources — documented + inferred (C_ver + C_est)"},
        ],
        "horizons": [
            {"id": 0, "key": "L1", "label": "Shallow Alluvium (L1, ~0-60 ft)"},
            {"id": 1, "key": "L2", "label": "Mid Aquifer (L2, ~60-110 ft)"},
            {"id": 2, "key": "L3", "label": "Deep Aquifer (L3, ~110-175 ft)"},
            {"id": 3, "key": "WS", "label": "Well-Screen Weighted (WS)"},
        ],
        "quantization": quant_table,
        "binary_manifest": binary_manifest,
        "export_stats": export_stats,
        "rwpt_diagnostics": rwpt_diag,
        "calibration_parity": calibration_parity,
        "wqp_validation": wqp_validation,
        "dewatering_2026_benzene": dewater_summary,
        "harvest_qa": catalog["harvest_qa"],
        "era_milestones": era_milestones,
        "hydrology_1915_1978": hydrology_1915_1978,
        "historical_invariants": historical_invariants,
        "annual_history_1915_2026": annual_history_1915_2026,
        "annual_history_1996_2026": annual_history_1996_2026,
        "annual_scenario_a_2027_2036": annual_scen_a,
        "annual_scenario_b_2027_2036": annual_scen_b,
    }
    if m9_transport:
        summary["m9_transport"] = {
            "enabled": True,
            "todo1_outside_gap_stats": ogp_stats,
            "todo2_wastewater_3d": wwf_summary,
            "todo3_pfas_est_cleaned": True,
        }
    if m10_transport:
        summary["m10_transport"] = {
            "enabled": True,
            "tcd_2022_vadose_attenuation": {
                "mean_lysimeter_tn_removal_frac": float(m10_vadose_priors.get("mean_lysimeter_tn_removal_frac", 0.462)) if m10_vadose_priors else 0.462,
                "d_vad_bypass_m": float(m10_vadose_priors.get("d_vad_bypass_m", 0.8)) if m10_vadose_priors else 0.8,
                "d_vad_full_removal_span_m": float(m10_vadose_priors.get("d_vad_full_removal_span_m", 4.2)) if m10_vadose_priors else 4.2,
            },
            "outside_gap_stats": ogp_stats,
            "wastewater_3d": wwf_summary,
            "pfas_est_cleaned": True,
        }

    if m10b_transport:
        summary["m10b_transport"] = {
            "enabled": True,
            "lowk_wall_kh_lt_m_d": 5.0,
            "lowk_wall_q_lt_m_d": 0.04,
            "perm_alluv_kh_ge_m_d": 15.0,
            "irrig_q_l0_min_m_d": 0.06,
            "irrig_kh_l0_min_m_d": 5.0,
        }

    with open(OUT_SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== ALL DONE in {summary['total_runtime_seconds']:.2f}s | Peak VRAM = {peak_vram_gib:.2f} GiB ===")
    print(f"  Summary written: {OUT_SUMMARY_JSON} ({OUT_SUMMARY_JSON.stat().st_size:,} B)")
    print("  Historical Seam Checks:")
    print(json.dumps(seam_checks, indent=2))
    print("  2026 Snapshot Summary (Verified vs Holistic):")
    s2026 = annual_history_1915_2026[-1]["contaminants"]
    for c in CONTAMINANTS:
        m = s2026[c["id"]]
        print(
            f"    {c['id']:11s}: ver >adv={m['ver_area_gt_adv_km2']:6.2f} km2 ({m['ver_wells_gt_adv']:4d} wells), "
            f">mcl={m['ver_area_gt_mcl_km2']:5.2f} km2 ({m['ver_wells_gt_mcl']:3d} wells) | "
            f"hol >adv={m['hol_area_gt_adv_km2']:6.2f} km2 ({m['hol_wells_gt_adv']:4d} wells) | "
            f"peak={m['ver_peak_l1']:.2f}"
        )


if __name__ == "__main__":
    main()
