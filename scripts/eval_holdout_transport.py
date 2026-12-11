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

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
GPU_DIR = Path("/hd2/cache/powjh-water-map/mf6/gpu")
RUN_DIR = Path("/hd2/cache/powjh-water-map/eval_runs")

TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)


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
    meta = json.loads((ROOT_DIR / "data" / "gpu_pfas_3d.json").read_text())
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
    meta = json.loads((ROOT_DIR / "data" / "gpu_south_park_n.json").read_text())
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
    meta = json.loads((ROOT_DIR / "data" / "gpu_fish_creek_n.json").read_text())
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
    meta = json.loads((ROOT_DIR / "data" / "gpu_hoback_nitrate.json").read_text())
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
    vs = json.loads((ROOT_DIR / "data" / "valley_30yr_summary.json").read_text())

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


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "pfas_holdout": eval_pfas(),
        "south_park_holdout": eval_south_park(),
        "fish_creek_holdout": eval_fish_creek(),
        "hoback_audit": eval_hoback(),
        "wqp_and_stream_chemistry": eval_wqp_and_sc_mixing(),
    }
    p = RUN_DIR / "transport_holdout_results.json"
    p.write_text(json.dumps(out, indent=2))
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
    print("Saved ->", p)


if __name__ == "__main__":
    main()
