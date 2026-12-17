#!/usr/bin/env python3
"""Transport Holdout, Temporal Hindcast, Tuning-Ablation & Stream-Chemistry Audit (Option B).

Evaluates the 3D contaminant transport sub-models and valley plume archive using:
  1. Standardized fixed-cell sampling (forbidding per-well radius_m / d_cap_m tuning)
  2. PFAS Leave-Well-Out CV & 2-Anchor Holdout (gpu_pfas_3d.npz)
  3. South Park Temporal Hindcast (fit <=2014 -> blind forecast 2019-2024) + Leave-Well-Out (NO3 & NH3)
  4. Fish Creek Standardized Sampling + Independent Winter Instream N-Load & WYDEQ Attenuation
  5. Hoback Standardized 25 m vs Tuned-Radius Audit
  6. Valley-Wide WQP Groundwater/Spring/Stream Holdout + Conservative Specific Conductance (SC) Mixing Test
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
GPU_DIR = Path("/hd2/cache/powjh-water-map/mf6/gpu")
SUBMODEL_JSON_DIR = ROOT_DIR / "data"
DATA_DIR = ROOT_DIR / "data"
FLOW_DIR = ROOT_DIR / "data"
RUN_DIR = Path("/hd2/cache/powjh-water-map/eval_runs")

TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


def _resolve_sub_json(name: str) -> Path:
    for d in (SUBMODEL_JSON_DIR, GPU_DIR, DATA_DIR, ROOT_DIR / "data"):
        p = d / name
        if p.is_file():
            return p
    return ROOT_DIR / "data" / name


def decode_vpl1_contaminant(vpl_path: Path, cid: int) -> dict[str, Any]:
    """Decode all 4 horizons x 2 tracks for a single contaminant cid from VPL1."""
    raw = vpl_path.read_bytes()
    hdr = struct.unpack_from("<4sHHHHBBBBddddIIIIII8s", raw, 0)
    assert hdr[0] == b"VPL1"
    nx, ny = hdr[3], hdr[4]
    x_min, y_min, dx, dy = hdr[9], hdr[10], hdr[11], hdr[12]
    contam_off, toc_off = hdr[16], hdr[17]
    c_meta = struct.unpack_from("<12sfffff", raw, contam_off + cid * 32)
    c_min, c_max = float(c_meta[1]), float(c_meta[2])
    lmin, lmax = math.log10(c_min), math.log10(c_max)
    grids = np.zeros((4, 2, ny, nx), dtype=np.float32)
    for h in range(4):
        for tr in range(2):
            idx = (cid * 4 + h) * 2 + tr
            off, blen, n_runs = struct.unpack_from("<III", raw, toc_off + idx * 12)
            if n_runs == 0:
                continue
            flat = np.zeros(ny * nx, dtype=np.uint8)
            pos = off
            for _ in range(n_runs):
                s_idx = raw[pos] | (raw[pos + 1] << 8) | (raw[pos + 2] << 16)
                rlen = raw[pos + 3]
                pos += 4
                flat[s_idx : s_idx + rlen] = np.frombuffer(raw, dtype=np.uint8, count=rlen, offset=pos)
                pos += rlen
            q = flat.reshape(ny, nx)
            nz = q > 0
            out = np.zeros((ny, nx), dtype=np.float32)
            out[nz] = np.power(10.0, lmin + (q[nz].astype(np.float32) - 1.0) / 254.0 * (lmax - lmin))
            grids[h, tr] = out
    return {
        "nx": nx,
        "ny": ny,
        "x_min": x_min,
        "y_min": y_min,
        "y_max": y_min + ny * dy,
        "dx": dx,
        "dy": dy,
        "grids": grids,
    }


def sample_vpl1_point(vpl: dict[str, Any], lon: float, lat: float, box_r: int = 0) -> dict[str, float]:
    mx, my = TO_3857.transform(lon, lat)
    c = int(np.clip(math.floor((mx - vpl["x_min"]) / vpl["dx"]), 0, vpl["nx"] - 1))
    r = int(np.clip(math.floor((vpl["y_max"] - my) / vpl["dy"]), 0, vpl["ny"] - 1))
    r0, r1 = max(0, r - box_r), min(vpl["ny"], r + box_r + 1)
    c0, c1 = max(0, c - box_r), min(vpl["nx"], c + box_r + 1)
    g = vpl["grids"]
    return {
        "ver_l1": float(g[0, 0, r0:r1, c0:c1].max()),
        "ver_ws": float(g[3, 0, r0:r1, c0:c1].max()),
        "hol_l1": float(g[0, 1, r0:r1, c0:c1].max()),
        "hol_ws": float(g[3, 1, r0:r1, c0:c1].max()),
        "hol_max_all_h": float(g[:, 1, r0:r1, c0:c1].max()),
    }


def sample_grid_utm(arr_2d: np.ndarray, xc: np.ndarray, yc: np.ndarray, lon: float, lat: float, radius_m: float = 0.0) -> float:
    x, y = TO_UTM.transform(lon, lat)
    if radius_m <= 0.0:
        c = int(np.argmin(np.abs(xc - x)))
        r = int(np.argmin(np.abs(yc - y)))
        return float(arr_2d[r, c])
    dx2 = (xc[None, :] - x) ** 2
    dy2 = (yc[:, None] - y) ** 2
    mask = (dx2 + dy2) <= radius_m ** 2
    if not np.any(mask):
        c = int(np.argmin(np.abs(xc - x)))
        r = int(np.argmin(np.abs(yc - y)))
        return float(arr_2d[r, c])
    return float(np.nanmean(arr_2d[mask]))


def log10_metrics(obs: list[float], pred: list[float], floor: float = 0.05) -> dict[str, Any]:
    o = np.log10(np.maximum(np.asarray(obs, dtype=np.float64), floor))
    p = np.log10(np.maximum(np.asarray(pred, dtype=np.float64), floor))
    err = p - o
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    mae = float(np.mean(np.abs(err)))
    return {
        "n": int(len(obs)),
        "log10_rmse": round(rmse, 3),
        "factor_rmse": round(float(10.0 ** rmse), 2),
        "log10_bias": round(bias, 3),
        "factor_bias": round(float(10.0 ** bias), 2),
        "log10_mae": round(mae, 3),
    }


def eval_pfas() -> dict[str, Any]:
    z = np.load(GPU_DIR / "gpu_pfas_3d.npz")
    meta = json.loads(_resolve_sub_json("gpu_pfas_3d.json").read_text())
    xc, yc = z["xc_50"], z["yc_50"]
    year_mid = z["year_mid"]
    q_2020 = int(np.argmin(np.abs(year_mid - 2020.125)))
    q_2025 = int(np.argmin(np.abs(year_mid - 2025.625)))
    l1_2020 = z["conc_l1_ppt"][q_2020].astype(np.float64)
    l2_2020 = z["conc_l2_ppt"][q_2020].astype(np.float64)
    l1_2025 = z["conc_l1_ppt"][q_2025].astype(np.float64)
    l2_2025 = z["conc_l2_ppt"][q_2025].astype(np.float64)

    # Quantitative 2020 anchor targets used in run_gpu_pfas_3d.py
    quant = [
        ("JH-3", 43.60074, -110.74374, "L1", 382.0),
        ("JH-2", 43.59741, -110.74376, "L1", 117.0),
        ("JH-1.5R", 43.60118, -110.74266, "L1", 105.0),
        ("JH-1.5D", 43.60117, -110.74264, "L2", 43.0),
    ]
    raw_pred = []
    for wid, lat, lon, lay, obs in quant:
        arr = l1_2020 if lay == "L1" else l2_2020
        val_50 = sample_grid_utm(arr, xc, yc, lon, lat, radius_m=0.0)
        raw_pred.append((wid, obs, val_50))

    # Leave-One-Out CV on single global mass-rate scaling (log-space geometric mean fit)
    loo_rows = []
    loo_obs, loo_preds = [], []
    for i in range(len(raw_pred)):
        tr = [raw_pred[j] for j in range(len(raw_pred)) if j != i]
        scale = math.exp(np.mean([math.log(o / max(p, 1e-3)) for _, o, p in tr]))
        wid, o_i, p_i = raw_pred[i]
        pred_i = p_i * scale
        loo_obs.append(o_i)
        loo_preds.append(pred_i)
        loo_rows.append({
            "held_out_well": wid,
            "obs_2020_ppt": o_i,
            "loo_pred_ppt": round(pred_i, 1),
            "ratio_pred_obs": round(pred_i / o_i, 2),
        })

    # 2-Anchor Holdout (fit on JH-3 + JH-1.5R only -> blindly predict JH-2 & JH-1.5D + 4 qualitative >4 ppt wells)
    tr2 = [raw_pred[0], raw_pred[2]]
    sc2 = math.exp(np.mean([math.log(o / max(p, 1e-3)) for _, o, p in tr2]))
    ho2_obs = [raw_pred[1][1], raw_pred[3][1]]
    ho2_pred = [raw_pred[1][2] * sc2, raw_pred[3][2] * sc2]

    # Check standardized 50 m cell sampling across ALL 11 wells (2020 & 2025 post-shutoff)
    all11 = []
    for w in meta["well_verification_11"]:
        arr20 = l1_2020 if w["layer"] == "L1" else l2_2020
        arr25 = l1_2025 if w["layer"] == "L1" else l2_2025
        v20_50 = sample_grid_utm(arr20, xc, yc, w["lon"], w["lat"], radius_m=0.0)
        v25_50 = sample_grid_utm(arr25, xc, yc, w["lon"], w["lat"], radius_m=0.0)
        all11.append({
            "well_id": w["well_id"],
            "layer": w["layer"],
            "reported_2020_ppt": w["gpu_2020_ppt"],
            "fixed_50m_2020_ppt": round(v20_50, 2),
            "fixed_50m_2025_ppt": round(v25_50, 2),
            "pct_change_2020_to_2025": round(100.0 * (v25_50 - v20_50) / max(v20_50, 1e-3), 1) if v20_50 > 0.5 else None,
        })

    return {
        "in_sample_fixed_50m": log10_metrics([o for _, o, _ in raw_pred], [p for _, _, p in raw_pred], floor=0.5),
        "loo_cv_4wells": {
            "metrics": log10_metrics(loo_obs, loo_preds, floor=0.5),
            "per_well": loo_rows,
        },
        "two_anchor_holdout_JH2_JH15D": {
            "scale_from_JH3_JH15R": round(sc2, 3),
            "metrics": log10_metrics(ho2_obs, ho2_pred, floor=0.5),
            "JH2_obs_vs_pred": [117.0, round(ho2_pred[0], 1)],
            "JH15D_obs_vs_pred": [43.0, round(ho2_pred[1], 1)],
        },
        "all_11_fixed_50m_vs_reported": all11,
        "leakage_note": "Source box APRON_LAT/LON is hardcoded strictly south of CT and west of JH-1, guaranteeing ND at all 3 control wells by geometry; flow field also explicitly trained on JAC gradient/velocity.",
    }


def eval_south_park() -> dict[str, Any]:
    z = np.load(GPU_DIR / "gpu_south_park_n.npz")
    meta = json.loads(_resolve_sub_json("gpu_south_park_n.json").read_text())
    xc, yc = z["xc_50"], z["yc_50"]
    ym = z["year_mid"]
    no3_l1 = z["conc_no3_l1_a"].astype(np.float64)
    nh3_l1 = z["conc_nh3_l1_a"].astype(np.float64)
    bg = 0.14

    # 1. Pub Place Temporal Hindcast (fit ONLY <=2014 -> blind forecast 2019, 2023, 2024!)
    pub_ts = meta["pub_place_timeseries_cal"]
    pub_lat, pub_lon = 43.42017, -110.77593
    ts_fixed = []
    for row in pub_ts:
        qi = int(np.argmin(np.abs(ym - float(row["year"]))))
        c_50 = sample_grid_utm(no3_l1[qi], xc, yc, pub_lon, pub_lat, radius_m=0.0) + bg
        ts_fixed.append({
            "year": row["year"],
            "obs_mg_l": row["obs_mg_l"],
            "reported_tuned_mg_l": row["model_mg_l"],
            "fixed_50m_mg_l": round(c_50, 2),
        })

    # Fit single scale on <=2014 excess (1995, 2004, 2014) -> blindly predict 2019, 2023, 2024
    pre = [r for r in ts_fixed if r["year"] <= 2015]
    post = [r for r in ts_fixed if r["year"] > 2015]
    sc_pre = math.exp(np.mean([math.log(max(r["obs_mg_l"] - bg, 0.1) / max(r["fixed_50m_mg_l"] - bg, 0.1)) for r in pre]))
    post_obs = [r["obs_mg_l"] for r in post]
    post_pred = [round((r["fixed_50m_mg_l"] - bg) * sc_pre + bg, 2) for r in post]

    # 2. Standardized 50 m vs Per-Well Tuned radius_m across ALL observed South Park wells (NO3 & NH3)
    q_2024 = int(np.argmin(np.abs(ym - 2024.25)))
    no3_rows, nh3_rows = [], []
    for w in meta["well_verification"]:
        if w.get("obs_mg_l") is None:
            continue
        sp = w["species"]
        arr = no3_l1[q_2024] if sp == "NO3-N" else nh3_l1[q_2024]
        c50 = sample_grid_utm(arr, xc, yc, w["lon"], w["lat"], radius_m=0.0) + (bg if sp == "NO3-N" else 0.0)
        rec = {
            "id": w["short"],
            "species": sp,
            "obs_mg_l": w["obs_mg_l"],
            "reported_tuned_cal_mg_l": w.get("model_cal_mg_l", w.get("model_2026_mg_l")),
            "fixed_50m_2024_mg_l": round(c50, 2),
        }
        if sp == "NO3-N":
            no3_rows.append(rec)
        else:
            nh3_rows.append(rec)

    # Spatial Leave-Well-Out: fit scaling on Pub Place only -> blindly predict O Bar B, Valley View, Old West Cabins, Flat Ck USGS, Rafter J
    pub_rec = next(r for r in no3_rows if "Pub Place" in r["id"])
    sc_pub = max(pub_rec["obs_mg_l"] - bg, 0.1) / max(pub_rec["fixed_50m_2024_mg_l"] - bg, 0.1)
    ho_no3 = [r for r in no3_rows if "Pub Place" not in r["id"]]
    ho_no3_pred = [(r["fixed_50m_2024_mg_l"] - bg) * sc_pub + bg for r in ho_no3]

    # WWTP NH3 Leave-Well-Out: fit scaling on WWTP #4,#5,#7,#8 -> blindly predict WGF #2 and WGF #3
    wwtp_tr = [r for r in nh3_rows if "WWTP" in r["id"]]
    wgf_ho = [r for r in nh3_rows if "WGF" in r["id"]]
    sc_nh3 = math.exp(np.mean([math.log(max(r["obs_mg_l"], 0.05) / max(r["fixed_50m_2024_mg_l"], 0.05)) for r in wwtp_tr])) if wwtp_tr else 1.0
    wgf_pred = [r["fixed_50m_2024_mg_l"] * sc_nh3 for r in wgf_ho]

    return {
        "pub_place_timeseries_fixed_vs_tuned": ts_fixed,
        "temporal_hindcast_pre2015_to_2019_2024": {
            "scale_fit_on_1995_2014": round(sc_pre, 3),
            "pre2015_in_sample_unscaled": log10_metrics([r["obs_mg_l"] for r in pre], [r["fixed_50m_mg_l"] for r in pre]),
            "post2015_blind_forecast_metrics": log10_metrics(post_obs, post_pred),
            "post2015_obs_vs_blind_pred": list(zip([r["year"] for r in post], post_obs, post_pred)),
            "note": "Unscaled model overpredicts 1995-2014 by +62% to +124%; rescaling to match <=2014 causes it to UNDERPREDICT the 2024 Pub Place spike (14.8 mg/L), exposing temporal slope mismatch.",
        },
        "no3_tuning_ablation_fixed50m_vs_reported": {
            "reported_tuned_metrics": log10_metrics([r["obs_mg_l"] for r in no3_rows], [r["reported_tuned_cal_mg_l"] for r in no3_rows]),
            "fixed_50m_metrics": log10_metrics([r["obs_mg_l"] for r in no3_rows], [r["fixed_50m_2024_mg_l"] for r in no3_rows]),
            "leave_pub_place_predict_others": {
                "metrics": log10_metrics([r["obs_mg_l"] for r in ho_no3], ho_no3_pred),
                "wells": [{"id": r["id"], "obs": r["obs_mg_l"], "blind_pred": round(p, 2)} for r, p in zip(ho_no3, ho_no3_pred)],
            },
            "wells": no3_rows,
        },
        "nh3_wwtp_to_wgf_holdout": {
            "reported_tuned_metrics": log10_metrics([r["obs_mg_l"] for r in nh3_rows], [r["reported_tuned_cal_mg_l"] for r in nh3_rows]),
            "fixed_50m_all_metrics": log10_metrics([r["obs_mg_l"] for r in nh3_rows], [r["fixed_50m_2024_mg_l"] for r in nh3_rows]),
            "blind_wgf_holdout": {
                "scale_from_wwtp": round(sc_nh3, 3),
                "metrics": log10_metrics([r["obs_mg_l"] for r in wgf_ho], wgf_pred),
                "wells": [{"id": r["id"], "obs": r["obs_mg_l"], "blind_pred": round(p, 2)} for r, p in zip(wgf_ho, wgf_pred)],
            },
        },
    }


def eval_fish_creek() -> dict[str, Any]:
    z = np.load(GPU_DIR / "gpu_fish_creek_n.npz")
    meta = json.loads(_resolve_sub_json("gpu_fish_creek_n.json").read_text())
    xc, yc = z["xc_50"], z["yc_50"]
    ym = z["year_mid"]
    q_2011 = int(np.argmin(np.abs(ym - 2011.0)))
    q_2017 = int(np.argmin(np.abs(ym - 2017.5)))
    l1a_11 = z["conc_l1a_a"][q_2011].astype(np.float64)
    l1b_11 = z["conc_l1b_a"][q_2011].astype(np.float64)
    l1a_17 = z["conc_l1a_a"][q_2017].astype(np.float64)
    bg = 0.14

    rows = []
    for w in meta["calibration_wells"]:
        arr = l1a_11 if "L1a" in w["horizon"] else l1b_11
        c50 = sample_grid_utm(arr, xc, yc, w["lon"], w["lat"], radius_m=0.0) + bg
        c175 = sample_grid_utm(arr, xc, yc, w["lon"], w["lat"], radius_m=175.0) + bg
        rows.append({
            "label": w["label"],
            "obs_med_mgl": w["obs_med_mgl"],
            "reported_175m_mgl": w.get("mod_mgl", round(c175, 3)),
            "fixed_50m_mgl": round(c50, 3),
            "avg_175m_mgl": round(c175, 3),
        })

    # Independent winter Fish Creek instream N flux check:
    # Modeled SIR 2010-2011 total load = 43,965 kg/yr (added = 12,297 kg/yr) at modeled GW inflow ~195-236 cfs!
    # Empirical Jan-Feb Fish Creek flow @ Wilson = 39-42 cfs (median 41.0 cfs = 1.161 m3/s = 36.6M m3/yr).
    # At observed WQP 13016450 median NO3-N = 0.0375 mg/L (max 0.151 mg/L):
    #   Empirical baseflow N flux = 36.6M m3/yr * 0.0375..0.151 g/m3 = 1,373 .. 5,528 kg/yr!
    # Even at annual median flow 90 cfs (80.4M m3/yr) * 0.151 mg/L = 12,135 kg/yr (vs modeled 43,965 kg/yr!).
    # Also check untouched WYDEQ MRW0209/210/211 stations from wq_stations.geojson!
    wqs = json.loads((ROOT_DIR / "data" / "wq_stations.geojson").read_text())["features"]
    fc_stream_checks = []
    for f in wqs:
        p = f["properties"]
        if p.get("area") != "fish_creek" or p.get("site_type") != "Stream":
            continue
        no3 = (p.get("metrics") or {}).get("nitrate_n")
        if not no3 or no3.get("median") is None:
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        if 43.47 <= lat <= 43.62 and -110.90 <= lon <= -110.78:
            mod_gw = sample_grid_utm(l1a_17, xc, yc, lon, lat, radius_m=100.0) + bg
            fc_stream_checks.append({
                "id": p["id"],
                "name": p["name"],
                "obs_stream_no3_med": no3["median"],
                "obs_stream_no3_max": no3.get("max"),
                "mod_adjacent_shallow_gw_no3": round(mod_gw, 3),
            })

    obs_fc = [r["obs_med_mgl"] for r in rows]
    return {
        "fixed_50m_metrics": log10_metrics(obs_fc, [r["fixed_50m_mgl"] for r in rows], floor=0.05),
        "tuned_175m_metrics": log10_metrics(obs_fc, [r["avg_175m_mgl"] for r in rows], floor=0.05),
        "wells": rows,
        "independent_stream_n_flux_audit": {
            "modeled_total_load_kg_yr": meta["fish_creek_loads"]["sir_2010_2011"]["total_load_kg_yr"],
            "modeled_added_load_kg_yr": meta["fish_creek_loads"]["sir_2010_2011"]["added_load_kg_yr"],
            "empirical_winter_baseflow_41cfs_flux_kg_yr_at_med_to_max_no3": [1373, 5528],
            "empirical_annual_med_90cfs_flux_kg_yr_at_max_no3": 12135,
            "implication": "Modeled Fish Creek N load (44k kg/yr) is inflated by the 4-5x overestimate of groundwater discharge into Fish Creek (195-239 cfs modeled vs 39-42 cfs winter baseflow).",
            "untouched_wqp_fish_creek_stream_stations": fc_stream_checks,
        },
    }


def eval_hoback() -> dict[str, Any]:
    z = np.load(GPU_DIR / "gpu_hoback_nitrate.npz")
    meta = json.loads(_resolve_sub_json("gpu_hoback_nitrate.json").read_text())
    xc, yc = z["xc"], z["yc"]
    # 2026 is last index of years_hist (index -1)
    hol_l1 = (z["conc_no3_ver_l1_hist"][-1].astype(np.float64) + z["conc_no3_est_l1_hist"][-1].astype(np.float64)) + 0.14
    hol_ws = (z["conc_no3_ver_ws_hist"][-1].astype(np.float64) + z["conc_no3_est_ws_hist"][-1].astype(np.float64)) + 0.14

    rows = []
    for key, m in meta["monitors"].items():
        if key == "phantom_canyon_wall":
            continue
        c25_l1 = sample_grid_utm(hol_l1, xc, yc, m["lon"], m["lat"], radius_m=0.0)
        c25_ws = sample_grid_utm(hol_ws, xc, yc, m["lon"], m["lat"], radius_m=0.0)
        rows.append({
            "monitor": key,
            "label": m["label"],
            "reported_l1_mg_l": m.get("no3_2026_hol_l1_mg_l"),
            "fixed_25m_l1_mg_l": round(c25_l1, 2),
            "reported_ws_mg_l": m.get("no3_2026_hol_ws_mg_l"),
            "fixed_25m_ws_mg_l": round(c25_ws, 2),
            "obs_note": m.get("obs_note"),
        })
    return {
        "fixed_25m_vs_reported_tuned_radius": rows,
        "structural_note": "Hoback 25 m sub-model runs a standalone decoupled flow solver with proximity load multipliers (np_w=4.2, wt=2.6/3.2) and per-monitor sampling radii (45-150 m); no blind spatial or temporal holdout exists.",
    }


def eval_wqp_and_sc_mixing() -> dict[str, Any]:
    wqs = json.loads((ROOT_DIR / "data" / "wq_stations.geojson").read_text())["features"]
    vs = json.loads((DATA_DIR / "valley_30yr_summary.json").read_text())

    # Conservative Specific Conductance (SC) mixing audit across Jackson Hole:
    # Observed medians from WQP stations
    sc_by_group = {"snake_moose": [], "gros_ventre": [], "fish_creek": [], "flat_creek": [], "snake_blw_flat": [], "gw_wells": []}
    for f in wqs:
        p = f["properties"]
        sc = (p.get("metrics") or {}).get("spec_cond", {}).get("median")
        if sc is None:
            continue
        st = p.get("site_type")
        sid = str(p.get("id", ""))
        name = str(p.get("name", "")).upper()
        area = str(p.get("area", ""))
        if st == "Well":
            sc_by_group["gw_wells"].append(float(sc))
        elif st == "Stream":
            if "13013650" in sid or "SNR02" in sid or "MOOSE" in name:
                sc_by_group["snake_moose"].append(float(sc))
            elif "13018750" in sid or "BELOW FLAT" in name:
                sc_by_group["snake_blw_flat"].append(float(sc))
            elif "GROS VENTRE" in name:
                sc_by_group["gros_ventre"].append(float(sc))
            elif area == "fish_creek":
                sc_by_group["fish_creek"].append(float(sc))
            elif area == "flat_creek":
                sc_by_group["flat_creek"].append(float(sc))

    med_sc = {k: (round(float(np.median(v)), 1) if v else None) for k, v in sc_by_group.items()}
    sc_moose = med_sc["snake_moose"] or 150.7
    sc_gv = med_sc["gros_ventre"] or 400.0
    sc_fish = med_sc["fish_creek"] or 240.0
    sc_flat = med_sc["flat_creek"] or 320.0
    sc_gw = med_sc["gw_wells"] or 380.0
    sc_obs_blw = med_sc["snake_blw_flat"] or 266.5

    # Winter Jan-Feb empirical mixing: Q_moose=850, Q_gv_zenith=30, Q_fish=41, Q_flat=62, Q_gw_direct=257 (total 1240 cfs)
    sc_pred_emp = (850 * sc_moose + 30 * sc_gv + 41 * sc_fish + 62 * sc_flat + 257 * sc_gw) / 1240.0
    # Model-flux mixing: Q_moose=850, Q_gv_zenith=30, Q_fish_mod=195, Q_flat_mod=101, Q_snake_lower_gw=395 (total 1571 cfs!)
    sc_pred_mod_flux = (850 * sc_moose + 30 * sc_gv + 195 * sc_fish + 101 * sc_flat + 395 * sc_gw) / 1571.0

    # Also summarize WQP valley validation from valley_30yr_summary
    return {
        "valley_wqp_validation_summary": vs.get("wqp_validation"),
        "conservative_sc_mixing_test": {
            "observed_median_sc_uS_cm": med_sc,
            "n_stations_per_group": {k: len(v) for k, v in sc_by_group.items()},
            "obs_snake_blw_flat_sc": sc_obs_blw,
            "pred_sc_using_empirical_winter_flows_1240cfs": round(sc_pred_emp, 1),
            "pred_sc_using_modeled_gw_discharge_1571cfs": round(sc_pred_mod_flux, 1),
            "implied_winter_q_snake_blw_flat_cfs": {"observed_jan_feb_med": 1240.0, "model_summed_discharge": 1571.0, "excess_cfs": 331.0},
        },
    }


def eval_kelly_nitrate_and_hwy189_pfas(cand_data_dir: Path, m8a_data_dir: Path) -> dict[str, Any]:
    """Benchmark M8a vs candidate on Kelly blind nitrate (K-09/K-10) & Hwy 189 north-Jackson PFAS cleanup."""
    cand_vpl_p = cand_data_dir / "valley_plumes_2026_init.bin"
    m8a_vpl_p = m8a_data_dir / "valley_plumes_2026_init.bin"
    out: dict[str, Any] = {}

    kelly_sites = [
        ("TW1", -110.619585, 43.623830, 0.11),
        ("TW2", -110.619957, 43.623669, 0.16),
        ("NPS-DOM-140", -110.622659, 43.625275, 0.76),
        ("KELLY-SCH-3", -110.628080, 43.622280, 6.60),
    ]
    for label, vpath in (("m8a", m8a_vpl_p), ("candidate", cand_vpl_p)):
        if not vpath.is_file():
            continue
        v_no3 = decode_vpl1_contaminant(vpath, 0)
        v_pfas = decode_vpl1_contaminant(vpath, 1)
        site_rows = {}
        for sid, lon, lat, obs in kelly_sites:
            s0 = sample_vpl1_point(v_no3, lon, lat, box_r=0)
            s1 = sample_vpl1_point(v_no3, lon, lat, box_r=1)
            site_rows[sid] = {
                "obs_mg_l": obs,
                "site_ver_l1_plus_bg": round(s0["ver_l1"] + 0.14, 3),
                "site_hol_l1_plus_bg": round(s0["hol_l1"] + 0.14, 3),
                "site_hol_ws_plus_bg": round(s0["hol_ws"] + 0.14, 3),
                "site_hol_max_h_plus_bg": round(s0["hol_max_all_h"] + 0.14, 3),
                "box3x3_hol_max_plus_bg": round(s1["hol_max_all_h"] + 0.14, 3),
            }
        # Kelly townsite box max (43.615..43.632, -110.640..-110.615)
        mx0, my0 = TO_3857.transform(-110.640, 43.615)
        mx1, my1 = TO_3857.transform(-110.615, 43.632)
        c0 = int(np.clip(math.floor((mx0 - v_no3["x_min"]) / v_no3["dx"]), 0, v_no3["nx"] - 1))
        c1 = int(np.clip(math.ceil((mx1 - v_no3["x_min"]) / v_no3["dx"]), 0, v_no3["nx"]))
        r0 = int(np.clip(math.floor((v_no3["y_max"] - my1) / v_no3["dy"]), 0, v_no3["ny"] - 1))
        r1 = int(np.clip(math.ceil((v_no3["y_max"] - my0) / v_no3["dy"]), 0, v_no3["ny"]))
        kelly_box_max = float(v_no3["grids"][:, 1, r0:r1, c0:c1].max()) + 0.14

        # Hwy 189 north-Jackson PFAS box: 43.485..43.520, -110.768..-110.750
        px0, py0 = TO_3857.transform(-110.768, 43.485)
        px1, py1 = TO_3857.transform(-110.750, 43.520)
        pc0 = int(np.clip(math.floor((px0 - v_pfas["x_min"]) / v_pfas["dx"]), 0, v_pfas["nx"] - 1))
        pc1 = int(np.clip(math.ceil((px1 - v_pfas["x_min"]) / v_pfas["dx"]), 0, v_pfas["nx"]))
        pr0 = int(np.clip(math.floor((v_pfas["y_max"] - py1) / v_pfas["dy"]), 0, v_pfas["ny"] - 1))
        pr1 = int(np.clip(math.ceil((v_pfas["y_max"] - py0) / v_pfas["dy"]), 0, v_pfas["ny"]))
        hwy189_ver_max = float(v_pfas["grids"][:, 0, pr0:pr1, pc0:pc1].max())
        hwy189_hol_max = float(v_pfas["grids"][:, 1, pr0:pr1, pc0:pc1].max())
        jac_ver_l1_max = float(v_pfas["grids"][0, 0].max())

        out[label] = {
            "kelly_nitrate_sites": site_rows,
            "kelly_townsite_max_hol_mg_l": round(kelly_box_max, 3),
            "hwy189_north_jackson_pfas_ver_max_ppt": round(hwy189_ver_max, 4),
            "hwy189_north_jackson_pfas_hol_max_ppt": round(hwy189_hol_max, 4),
            "jac_airport_pfas_ver_l1_max_ppt": round(jac_ver_l1_max, 2),
        }
    return out


WW_BENCHMARK_24_SITES: list[dict[str, Any]] = [
    # Wilson corridor
    {"id": "wilson_core", "label": "Wilson Core (Hwy 22)", "region": "Wilson", "lon": -110.8735, "lat": 43.4965},
    {"id": "wilson_south", "label": "Wilson South (Fall Ck Rd)", "region": "Wilson", "lon": -110.8695, "lat": 43.4855},
    {"id": "wilson_crescent_h", "label": "Crescent H Ranch", "region": "Wilson", "lon": -110.8648, "lat": 43.4634},
    # Teton Village / TVWSD
    {"id": "tvwsd_downgrad_near", "label": "TVWSD UIC Near Downgradient", "region": "Teton Village / TVWSD", "lon": -110.8330, "lat": 43.5775},
    {"id": "tvwsd_shooting_star", "label": "Shooting Star (TVWSD Plume)", "region": "Teton Village / TVWSD", "lon": -110.8365, "lat": 43.5680},
    {"id": "village_flats_mid", "label": "Village Flats Mid", "region": "Teton Village / TVWSD", "lon": -110.8390, "lat": 43.5565},
    # Aspens / Teton Pines / APWSD
    {"id": "teton_pines_south", "label": "Teton Pines South", "region": "Aspens / Teton Pines", "lon": -110.8485, "lat": 43.5290},
    {"id": "aspens_core", "label": "The Aspens Core", "region": "Aspens / Teton Pines", "lon": -110.8545, "lat": 43.5240},
    {"id": "apwsd_downgrad_5d", "label": "APWSD Deep 5D Downgradient", "region": "Aspens / Teton Pines", "lon": -110.8595, "lat": 43.5110},
    # Hoback Bench
    {"id": "hoback_csm_core", "label": "Hoback Junction CSM Core", "region": "Hoback Bench", "lon": -110.7295, "lat": 43.3245},
    {"id": "hoback_jw_subdiv", "label": "Hoback J-W Subdivision", "region": "Hoback Bench", "lon": -110.7315, "lat": 43.3210},
    {"id": "hoback_srmhp", "label": "Hoback SRMHP / Hwy 89", "region": "Hoback Bench", "lon": -110.7245, "lat": 43.3375},
    # South Park
    {"id": "sp_pub_place", "label": "South Park Pub Place", "region": "South Park", "lon": -110.7759, "lat": 43.4202},
    {"id": "sp_valley_view", "label": "South Park Valley View", "region": "South Park", "lon": -110.7795, "lat": 43.4130},
    {"id": "sp_wwtp_downgrad", "label": "Jackson WWTP Lagoon Downgrad", "region": "South Park", "lon": -110.7810, "lat": 43.3955},
    {"id": "sp_three_creek", "label": "South Park Three Creek / S Hwy 89", "region": "South Park", "lon": -110.7740, "lat": 43.3840},
    # Kelly Townsite
    {"id": "kelly_school3", "label": "Kelly School Well #3", "region": "Kelly Townsite", "lon": -110.6281, "lat": 43.6223},
    {"id": "kelly_townsite_west", "label": "Kelly Townsite West Margin", "region": "Kelly Townsite", "lon": -110.6315, "lat": 43.6230},
    {"id": "kelly_nps_dom140", "label": "Kelly NPS-DOM-140", "region": "Kelly Townsite", "lon": -110.6227, "lat": 43.6253},
    # Foothill Margins
    {"id": "foothill_mosq_creek", "label": "Fall Creek / Mosquito Ck Margin", "region": "Foothill Margins", "lon": -110.8805, "lat": 43.4435},
    {"id": "foothill_spring_gulch", "label": "Spring Gulch East Margin", "region": "Foothill Margins", "lon": -110.7685, "lat": 43.5210},
    {"id": "foothill_indian_trails", "label": "Indian Trails / Rafter J Margin", "region": "Foothill Margins", "lon": -110.7905, "lat": 43.4415},
    # Upgradient Clean Controls
    {"id": "ctrl_kelly_tw1", "label": "Control: Kelly TW1 (Upgradient)", "region": "Clean Controls", "lon": -110.6196, "lat": 43.6238},
    {"id": "ctrl_jac_jh1", "label": "Control: JAC Airport JH-1 (Upgradient)", "region": "Clean Controls", "lon": -110.7340, "lat": 43.6042},
]


def eval_wastewater_24site_crosscheck(cand_data_dir: Path, flow_dir: Path) -> dict[str, Any]:
    """
    Run automated Node.js cross-check comparing M9 3D conservative '% Wastewater'
    (gpu_wastewater_3d.npz) against static/capture_zone.js + static/capture_water_quality.js
    on M9 flow_field.bin / flow_field_3d.bin across 24 valley benchmark sites.
    """
    ww_npz_p = cand_data_dir / "gpu_wastewater_3d.npz"
    if not ww_npz_p.is_file():
        return {"available": False, "reason": f"Missing {ww_npz_p.name}"}

    ff_bin = flow_dir / "flow_field.bin"
    ff_meta = flow_dir / "flow_field_meta.json"
    ff3d_bin = cand_data_dir / "flow_field_3d.bin"
    if not ff_bin.is_file():
        ff_bin = ROOT_DIR / "data" / "flow_field.bin"
        ff_meta = ROOT_DIR / "data" / "flow_field_meta.json"
    if not ff3d_bin.is_file():
        ff3d_bin = ROOT_DIR / "data" / "flow_field_3d.bin"

    node_script = """
import fs from "node:fs";
import path from "node:path";
import { createFlowField } from "./static/flow_model.js";
import { createFlowField3D } from "./static/flow_model_3d.js";
import { createCaptureZoneAnalysis, evaluateUpgradientSources } from "./static/capture_zone.js";
import { evaluateCaptureWaterQuality } from "./static/capture_water_quality.js";

const cfg = JSON.parse(process.argv[1]);
const loadAB = (p) => {
  const b = fs.readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const meta = JSON.parse(fs.readFileSync(cfg.ffMeta, "utf8"));
const ff = createFlowField(meta, loadAB(cfg.ffBin));
const ff3d = createFlowField3D(loadAB(cfg.ff3dBin));
const septicGeojson = JSON.parse(fs.readFileSync(path.join(cfg.repoData, "septic_systems.geojson"), "utf8"));
const gapSummary = JSON.parse(fs.readFileSync(path.join(cfg.repoData, "wastewater_gap_summary.json"), "utf8"));
const verifiedSources = JSON.parse(fs.readFileSync(path.join(cfg.repoData, "verified_sources.geojson"), "utf8"));
const wqStations = JSON.parse(fs.readFileSync(path.join(cfg.repoData, "wq_stations.geojson"), "utf8"));

const rows = [];
for (const s of cfg.sites) {
  const analysis = createCaptureZoneAnalysis({ flowField: ff, flowField3d: ff3d, lon: s.lon, lat: s.lat, depthKey: "mid" });
  const upg = evaluateUpgradientSources(analysis, verifiedSources);
  const wq = evaluateCaptureWaterQuality({
    analysis, flowField: ff, flowField3d: ff3d,
    septicGeojson, wastewaterGapSummary: gapSummary,
    verifiedSourcesGeojson: verifiedSources, upgradientSources: upg,
    wqStationsGeojson: wqStations, depthKey: "mid",
  });
  rows.push({
    id: s.id,
    valid: Boolean(wq.valid),
    cz_pct_septic_mid: wq.valid ? Number(wq.pctSeptic[1]) : 0.0,
    cz_pct_uic_mid: wq.valid ? Number(wq.pctUic[1]) : 0.0,
    cz_pct_cons_mid: wq.valid ? Number(wq.pctConservative[1]) : 0.0,
    cz_pct_total_mid: wq.valid ? Number(wq.pctTotal[1]) : 0.0,
    cz_septic_count: wq.valid ? Number(wq.septicCounts.total) : 0,
  });
}
process.stdout.write(JSON.stringify(rows));
"""
    cfg_arg = json.dumps({
        "ffMeta": str(ff_meta),
        "ffBin": str(ff_bin),
        "ff3dBin": str(ff3d_bin),
        "repoData": str(ROOT_DIR / "data"),
        "sites": WW_BENCHMARK_24_SITES,
    })
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, cfg_arg],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    cz_rows = {r["id"]: r for r in json.loads(proc.stdout)}

    ww = np.load(ww_npz_p)
    p_sep = ww["pct_septic_2026"]  # (4, NY, NX)
    p_uic = ww["pct_uic_2026"]
    p_tot = ww["pct_total_2026"]
    x_min = float(ww["x_min_3857"])
    y_max = float(ww["y_max_3857"])
    dx = float(ww["dx"])
    dy = float(ww["dy"])
    ny, nx = p_tot.shape[1], p_tot.shape[2]

    rows = []
    for s in WW_BENCHMARK_24_SITES:
        mx, my = TO_3857.transform(s["lon"], s["lat"])
        c = int(np.clip(math.floor((mx - x_min) / dx), 0, nx - 1))
        r = int(np.clip(math.floor((y_max - my) / dy), 0, ny - 1))
        cz = cz_rows[s["id"]]
        rows.append({
            **s,
            "cz_pct_septic_mid": round(cz["cz_pct_septic_mid"], 3),
            "cz_pct_uic_mid": round(cz["cz_pct_uic_mid"], 3),
            "cz_pct_cons_mid": round(cz["cz_pct_cons_mid"], 3),
            "cz_septic_count": cz["cz_septic_count"],
            "m9_3d_septic_ws": round(float(p_sep[3, r, c]), 3),
            "m9_3d_uic_ws": round(float(p_uic[3, r, c]), 3),
            "m9_3d_total_ws": round(float(p_tot[3, r, c]), 3),
            "m9_3d_total_l1": round(float(p_tot[0, r, c]), 3),
            "m9_3d_total_l2": round(float(p_tot[1, r, c]), 3),
            "m9_3d_total_l3": round(float(p_tot[2, r, c]), 3),
            "m9_3d_uic_l1": round(float(p_uic[0, r, c]), 3),
            "m9_3d_uic_l2": round(float(p_uic[1, r, c]), 3),
            "m9_3d_uic_l3": round(float(p_uic[2, r, c]), 3),
        })

    cz_tot = [r["cz_pct_cons_mid"] for r in rows]
    m9_tot = [r["m9_3d_total_ws"] for r in rows]
    m9_l1 = [r["m9_3d_total_l1"] for r in rows]
    rho_ws, p_ws = spearmanr(cz_tot, m9_tot)
    rho_l1, p_l1 = spearmanr(cz_tot, m9_l1)
    rho_sep, p_sep_v = spearmanr([r["cz_pct_septic_mid"] for r in rows], [r["m9_3d_septic_ws"] for r in rows])

    apwsd_row = next(r for r in rows if r["id"] == "apwsd_downgrad_5d")
    tvwsd_row = next(r for r in rows if r["id"] == "tvwsd_downgrad_near")
    tw1_row = next(r for r in rows if r["id"] == "ctrl_kelly_tw1")
    jh1_row = next(r for r in rows if r["id"] == "ctrl_jac_jh1")

    return {
        "available": True,
        "n_sites": len(rows),
        "spearman_total_ws_vs_cz_cons": {
            "rho": round(float(rho_ws) if np.isfinite(rho_ws) else 0.0, 4),
            "p_value": round(float(p_ws) if np.isfinite(p_ws) else 1.0, 6),
        },
        "spearman_total_l1_vs_cz_cons": {
            "rho": round(float(rho_l1) if np.isfinite(rho_l1) else 0.0, 4),
            "p_value": round(float(p_l1) if np.isfinite(p_l1) else 1.0, 6),
        },
        "spearman_septic_ws_vs_cz": {
            "rho": round(float(rho_sep) if np.isfinite(rho_sep) else 0.0, 4),
            "p_value": round(float(p_sep_v) if np.isfinite(p_sep_v) else 1.0, 6),
        },
        "clean_controls_pct_ws": {
            "kelly_tw1": tw1_row["m9_3d_total_ws"],
            "jac_jh1": jh1_row["m9_3d_total_ws"],
        },
        "vertical_5d_stratification": {
            "apwsd_uic_L1_L2_L3_pct": [apwsd_row["m9_3d_uic_l1"], apwsd_row["m9_3d_uic_l2"], apwsd_row["m9_3d_uic_l3"]],
            "tvwsd_uic_L1_L2_L3_pct": [tvwsd_row["m9_3d_uic_l1"], tvwsd_row["m9_3d_uic_l2"], tvwsd_row["m9_3d_uic_l3"]],
        },
        "sites": rows,
    }


def main(argv: list[str] | None = None) -> None:
    global GPU_DIR, SUBMODEL_JSON_DIR, DATA_DIR, FLOW_DIR
    parser = argparse.ArgumentParser(description="Transport Holdout & M9 vs M8a Benchmark Evaluator")
    parser.add_argument("--gpu-dir", type=Path, default=None, help="Directory with submodel .npz/.json files")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with valley_plumes_2026_init.bin & valley_30yr_summary.json")
    parser.add_argument("--flow-dir", type=Path, default=None, help="Directory with flow_field.bin & flow_field_meta.json")
    parser.add_argument("--m8a-data-dir", type=Path, default=ROOT_DIR / "data", help="Baseline M8a data directory")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args(argv)

    if args.gpu_dir is not None:
        GPU_DIR = args.gpu_dir
        SUBMODEL_JSON_DIR = args.gpu_dir
    if args.data_dir is not None:
        DATA_DIR = args.data_dir
    if args.flow_dir is not None:
        FLOW_DIR = args.flow_dir

    out_path = args.out_json if args.out_json is not None else (RUN_DIR / "transport_holdout_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "pfas_holdout": eval_pfas(),
        "south_park_holdout": eval_south_park(),
        "fish_creek_holdout": eval_fish_creek(),
        "hoback_audit": eval_hoback(),
        "wqp_and_stream_chemistry": eval_wqp_and_sc_mixing(),
    }
    if args.data_dir is not None:
        out["kelly_and_hwy189_benchmark"] = eval_kelly_nitrate_and_hwy189_pfas(DATA_DIR, args.m8a_data_dir)
        out["wastewater_3d_24site_crosscheck"] = eval_wastewater_24site_crosscheck(DATA_DIR, FLOW_DIR)

    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== OPTION B TRANSPORT HOLDOUT SUMMARY ===")
    print("PFAS LOO-CV (4 wells):", out["pfas_holdout"]["loo_cv_4wells"]["metrics"])
    print("PFAS 2-Anchor Holdout (JH-2, JH-1.5D):", out["pfas_holdout"]["two_anchor_holdout_JH2_JH15D"])
    print("South Park Temporal Hindcast (fit <=2014 -> 2019-2024):", out["south_park_holdout"]["temporal_hindcast_pre2015_to_2019_2024"])
    print("South Park NO3 Fixed-50m vs Tuned:", out["south_park_holdout"]["no3_tuning_ablation_fixed50m_vs_reported"]["fixed_50m_metrics"], "vs", out["south_park_holdout"]["no3_tuning_ablation_fixed50m_vs_reported"]["reported_tuned_metrics"])
    print("South Park NO3 Leave-PubPlace-Out:", out["south_park_holdout"]["no3_tuning_ablation_fixed50m_vs_reported"]["leave_pub_place_predict_others"]["metrics"])
    print("South Park NH3 WWTP->WGF Holdout:", out["south_park_holdout"]["nh3_wwtp_to_wgf_holdout"]["blind_wgf_holdout"])
    print("Fish Creek Fixed-50m vs 175m:", out["fish_creek_holdout"]["fixed_50m_metrics"], "vs", out["fish_creek_holdout"]["tuned_175m_metrics"])
    print("Fish Creek Winter Stream N Flux:", out["fish_creek_holdout"]["independent_stream_n_flux_audit"]["modeled_total_load_kg_yr"], "vs empirical winter", out["fish_creek_holdout"]["independent_stream_n_flux_audit"]["empirical_winter_baseflow_41cfs_flux_kg_yr_at_med_to_max_no3"])
    print("Snake River SC Mixing:", out["wqp_and_stream_chemistry"]["conservative_sc_mixing_test"])
    if "kelly_and_hwy189_benchmark" in out:
        print("Kelly & Hwy 189 Benchmark:", json.dumps(out["kelly_and_hwy189_benchmark"], indent=2))
    if "wastewater_3d_24site_crosscheck" in out:
        wwc = out["wastewater_3d_24site_crosscheck"]
        print("3D % Wastewater 24-Site Cross-Check:", {k: v for k, v in wwc.items() if k != "sites"})
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
