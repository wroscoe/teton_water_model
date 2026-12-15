#!/usr/bin/env python3
"""Standardized Blind Evaluation Scorecard for Project #4 (M8 2x2 Factorial Ablation).

Evaluates M7 (backup_m7_final), M8a (100m + PRISM + EVT), M8b (50m + M7 ramp), and
M8 (50m + PRISM + EVT) identically on:
  1. Sealed 4 km outer_test: WSEO (n=639) & USGS (n=23) MedAE / RMSE / bias
  2. Temporal post-2016 blind holdout (n~287) MedAE / RMSE / bias
  3. 3-well gradient triplets (usgs_all, usgs_outer_4km, wseo_post2016)
  4. JAC live-4 & live-8 MedAE, JH1-JH3 gradient & azimuth, and JAC seasonal swing (JH-1..4)
  5. Springs (n=434): overall / alluvial / mountain median DTW & count > 50 ft
  6. 30-cell grid audit checkpoints: B3 & C3 flood10 (cells & ha), D2 Flat/GV gap,
     D1 Kelly fan bias, D3 drift median DTW, B6 Snake flux, all 6+ paired-gauge river
     fluxes, and total water-budget EVT/DRN/RCH outflows (cfs).

Outputs:
  - /hd2/cache/powjh-water-map/m8_ensemble/m8_ablation_scorecard.json
  - Symlink /hd2/cache/powjh-water-map/eval_runs/m8_ensemble -> /hd2/cache/powjh-water-map/m8_ensemble

Run with:
  /srv/work/powjh-water-map/.venv-gpu/bin/python scripts/eval_m8_ablation.py
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyproj

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import build_mf6_gwf as gwf_mod  # noqa: E402
import eval_holdout_flow as ehf_mod  # noqa: E402

M_TO_FT = gwf_mod.M_TO_FT
FT_TO_M = gwf_mod.FT_TO_M
M3D_TO_CFS = gwf_mod.M3D_TO_CFS

OUT_DIR = Path("/hd2/cache/powjh-water-map/m8_ensemble")
EVAL_SYMLINK = Path("/hd2/cache/powjh-water-map/eval_runs/m8_ensemble")
SHEETS_JSON = Path("/hd2/cache/powjh-water-map/eval_runs/grid_audit/sheets.json")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_wt_elevation_m(h_ss_m: np.ndarray, top_m: np.ndarray, botm_m: np.ndarray, idomain: np.ndarray) -> np.ndarray:
    """Extract highest saturated layer head (m NAVD88) as 2D water table elevation."""
    nlay, nrow, ncol = h_ss_m.shape
    wt = np.full((nrow, ncol), np.nan, dtype=np.float64)
    for k in range(nlay):
        upper = top_m if k == 0 else botm_m[k - 1]
        valid_k = (idomain[k] == 1) & np.isfinite(h_ss_m[k]) & (np.abs(h_ss_m[k]) < 1e15)
        b_sat = np.clip(np.minimum(h_ss_m[k], upper) - botm_m[k], 0.0, upper - botm_m[k])
        is_wet = valid_k & (b_sat > 1e-4)
        wt = np.where(np.isnan(wt) & is_wet, h_ss_m[k], wt)
    # Fallback to L0 where active if all layers dry
    act2d = idomain[0] == 1
    wt = np.where(np.isnan(wt) & act2d, h_ss_m[0], wt)
    return wt


def evaluate_jac_live(
    ctx: dict[str, Any],
    h_ss_m: np.ndarray,
    qx_ss: np.ndarray | None,
    qy_ss: np.ndarray | None,
) -> dict[str, Any]:
    """Evaluate JAC Live-8 and Live-4 (2024-2026) stations from usgs_live_snapshot.json & gw_levels.json."""
    live_doc = json.loads((ROOT_DIR / "data" / "usgs_live_snapshot.json").read_text(encoding="utf-8"))
    gw_doc = json.loads((ROOT_DIR / "data" / "gw_levels.json").read_text(encoding="utf-8"))
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)

    xc, yc = ctx["xc"], ctx["yc"]
    delr_m, delc_m = float(ctx["delr_m"]), float(ctx["delc_m"])
    top_ft = ctx["top"] * M_TO_FT
    botm = ctx["botm"]
    nrow, ncol = ctx["nrow"], ctx["ncol"]

    # Map well depths from wells_3d.json if available to pick exact screened layer (L1/L2)
    wells_doc = json.loads((ROOT_DIR / "data" / "wells_3d.json").read_text(encoding="utf-8"))
    ci = {n: i for i, n in enumerate(wells_doc["columns"])}
    depth_by_id: dict[str, float] = {}
    for row in wells_doc["rows"]:
        sid = str(row[ci["id"]] or "")
        d_ft = row[ci["total_depth_ft"]]
        if sid and d_ft is not None and float(d_ft) > 0:
            depth_by_id[sid] = float(d_ft)

    rows_all = []
    rows_live4 = []
    for sid, st in live_doc["stations"].items():
        if st.get("site_type") != "Well":
            continue
        coords = st.get("coords")
        readings = st.get("readings") or []
        if not coords or not readings:
            continue
        r0 = readings[0]
        live_dtw = float(r0["value"])
        tstr = str(r0.get("time") or "")
        yr = int(tstr[:4]) if tstr[:4].isdigit() else 0

        ux, uy = to_utm.transform(float(coords[0]), float(coords[1]))
        r = max(0, min(nrow - 1, int(round((yc[0] - uy) / delc_m))))
        c = max(0, min(ncol - 1, int(round((ux - xc[0]) / delr_m))))

        # Pick layer matching well total depth (default L2 = index 1 for JAC outwash wells)
        k_lay = 1
        d_ft = depth_by_id.get(sid)
        if d_ft is not None:
            z_bot = ctx["top"][r, c] - d_ft * FT_TO_M
            for kk in range(ctx["nlay"]):
                if z_bot >= botm[kk, r, c]:
                    k_lay = kk
                    break

        mod_h_ft = float(h_ss_m[k_lay, r, c]) * M_TO_FT
        mod_dtw_ft = float(top_ft[r, c]) - mod_h_ft
        err_live_ft = (float(top_ft[r, c]) - live_dtw) - mod_h_ft  # obs - mod; let's report mod - obs
        err_live_signed = mod_h_ft - (float(top_ft[r, c]) - live_dtw)

        # Also historical median DTW from gw_levels.json
        gw_site = gw_doc["sites"].get(sid, {})
        hist = gw_site.get("history") or []
        hist_dtw = [float(pt[1]) for pt in hist if pt[1] is not None]
        med_dtw = float(np.median(hist_dtw)) if hist_dtw else live_dtw
        err_med_signed = mod_h_ft - (float(top_ft[r, c]) - med_dtw)

        rec = {
            "site_id": sid,
            "name": st.get("name"),
            "year": yr,
            "layer": k_lay,
            "live_dtw_ft": round(live_dtw, 2),
            "med_dtw_ft": round(med_dtw, 2),
            "mod_dtw_ft": round(mod_dtw_ft, 2),
            "err_live_ft": round(err_live_signed, 2),
            "err_med_ft": round(err_med_signed, 2),
        }
        rows_all.append(rec)
        if yr >= 2024:
            rows_live4.append(rec)

    def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
        if not recs:
            return {"n": 0}
        el = np.array([r["err_live_ft"] for r in recs], dtype=np.float64)
        em = np.array([r["err_med_ft"] for r in recs], dtype=np.float64)
        return {
            "n": len(recs),
            "medae_live_ft": round(float(np.median(np.abs(el))), 2),
            "medae_med_ft": round(float(np.median(np.abs(em))), 2),
            "bias_live_ft": round(float(np.mean(el)), 2),
            "bias_med_ft": round(float(np.mean(em)), 2),
        }

    # JH-1 -> JH-3 gradient & L2 azimuth/velocity
    r1, c1 = ctx["jac_rc"]["JH-1"]
    r3, c3 = ctx["jac_rc"]["JH-3"]
    jac_grad = float((h_ss_m[1, r1, c1] - h_ss_m[1, r3, c3]) / ctx["jh1_jh3_dist_m"])
    jac_vel_ft = None
    jac_az_deg = None
    if qx_ss is not None and qy_ss is not None:
        rj, cj = ctx["jac_center_rc"]
        rad = max(1, int(round(100.0 / delr_m)))
        vx = float(np.mean(qx_ss[1, rj - rad : rj + rad + 1, cj - rad : cj + rad + 1]) / 0.30 * M_TO_FT)
        vy = float(np.mean(qy_ss[1, rj - rad : rj + rad + 1, cj - rad : cj + rad + 1]) / 0.30 * M_TO_FT)
        jac_vel_ft = round(float(math.hypot(vx, vy)), 2)
        jac_az_deg = round(float((math.degrees(math.atan2(vx, vy)) + 360.0) % 360.0), 1)

    return {
        "jac_live8": _agg(rows_all),
        "jac_live4": _agg(rows_live4),
        "jac_grad_jh1_jh3": round(jac_grad, 5),
        "jac_vel_l2_ft_d": jac_vel_ft,
        "jac_az_l2_deg": jac_az_deg,
        "stations": rows_all,
    }


def evaluate_springs(ctx: dict[str, Any], wt_m: np.ndarray) -> dict[str, Any]:
    """Evaluate active-domain springs (n=434) from data/springs.geojson."""
    spr_doc = json.loads((ROOT_DIR / "data" / "springs.geojson").read_text(encoding="utf-8"))
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    xc, yc = ctx["xc"], ctx["yc"]
    delr_m, delc_m = float(ctx["delr_m"]), float(ctx["delc_m"])
    nrow, ncol = ctx["nrow"], ctx["ncol"]
    act2d = ctx["act2d"]
    top = ctx["top"]
    zone0 = ctx["zone"][0]

    all_dtw = []
    alluv_dtw = []
    mtn_dtw = []
    for feat in spr_doc.get("features", []):
        coords = feat.get("geometry", {}).get("coordinates")
        if not coords or len(coords) < 2:
            continue
        ux, uy = to_utm.transform(float(coords[0]), float(coords[1]))
        c = int(round((ux - xc[0]) / delr_m))
        r = int(round((yc[0] - uy) / delc_m))
        if not (0 <= r < nrow and 0 <= c < ncol and act2d[r, c]):
            continue
        if not np.isfinite(wt_m[r, c]):
            continue
        dtw_ft = max(0.0, float(top[r, c] - wt_m[r, c]) * M_TO_FT)
        all_dtw.append(dtw_ft)
        if int(zone0[r, c]) in (1, 2, 3, 7, 8):
            alluv_dtw.append(dtw_ft)
        else:
            mtn_dtw.append(dtw_ft)

    arr = np.asarray(all_dtw, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "median_dtw_ft": round(float(np.median(arr)), 1) if len(arr) else None,
        "alluvial_median_dtw_ft": round(float(np.median(alluv_dtw)), 1) if alluv_dtw else None,
        "mountain_median_dtw_ft": round(float(np.median(mtn_dtw)), 1) if mtn_dtw else None,
        "count_gt_50ft": int(np.sum(arr > 50.0)),
    }


def evaluate_grid_audit_checkpoints(
    ctx: dict[str, Any],
    h_ss_m: np.ndarray,
    wt_m: np.ndarray,
    q_riv_ss: np.ndarray,
) -> dict[str, Any]:
    """Evaluate key 30-cell grid audit checkpoints (B3/C3 flood10, D2 Flat gap, D1 Kelly bias, D3 drift DTW, B6 Snake flux)."""
    sheets = json.loads(SHEETS_JSON.read_text(encoding="utf-8"))
    lon = ctx["lon_grid"]
    lat = ctx["lat_grid"]
    act2d = ctx["act2d"]
    top_ft = ctx["top"] * M_TO_FT
    wt_ft = wt_m * M_TO_FT
    zone0 = ctx["zone"][0]
    delr_m = float(ctx["delr_m"])
    cell_ha = (delr_m * delr_m) / 10000.0  # 1.0 ha @ 100m, 0.25 ha @ 50m

    def sq_mask(sq: str) -> np.ndarray:
        b = sheets[sq]["bounds"]
        return act2d & (lon >= b["west"]) & (lon <= b["east"]) & (lat >= b["south"]) & (lat <= b["north"])

    # B3 & C3 flood10 (>10 ft above ground)
    above_ft = wt_ft - top_ft
    out: dict[str, Any] = {}
    for sq in ("B3", "C3"):
        m = sq_mask(sq)
        fl_cnt = int(np.sum(m & (above_ft > 10.0)))
        out[f"{sq.lower()}_flood10_cells"] = fl_cnt
        out[f"{sq.lower()}_flood10_ha"] = round(fl_cnt * cell_ha, 2)
        out[f"{sq.lower()}_max_above_ft"] = round(float(np.nanmax(above_ft[m])), 1) if m.any() else None

    # D2 Flat Creek / GV stage-WT gap
    riv = ctx["riv_valid"]
    b_d2 = sheets["D2"]["bounds"]
    d2_gaps = []
    for row_r in riv:
        r, c, gid, thal = int(row_r[0]), int(row_r[1]), int(row_r[2]), float(row_r[3])
        if gid in (5, 6):  # Flat Creek in D2
            lo, la = float(lon[r, c]), float(lat[r, c])
            if b_d2["west"] <= lo <= b_d2["east"] and b_d2["south"] <= la <= b_d2["north"]:
                d2_gaps.append((thal - float(wt_m[r, c])) * M_TO_FT)
    out["d2_flat_gap_ft"] = round(float(np.median(d2_gaps)), 1) if d2_gaps else None

    # D1 Kelly fan bias (all & outer wells in D1)
    b_d1 = sheets["D1"]["bounds"]
    d1_all_err, d1_out_err = [], []
    h_ft_3d = h_ss_m * M_TO_FT
    for obs_list in (ctx["usgs_obs"], ctx["wseo_obs"]):
        for k, r, c, obs_ft, _, lo, la in obs_list:
            if b_d1["west"] <= lo <= b_d1["east"] and b_d1["south"] <= la <= b_d1["north"]:
                e = float(h_ft_3d[k, r, c] - obs_ft)
                d1_all_err.append(e)
                if gwf_mod.macro_block_role(r, c, 40, delr_m=delr_m) == "outer_test":
                    d1_out_err.append(e)
    out["d1_kelly_n_all"] = len(d1_all_err)
    out["d1_kelly_bias_all_ft"] = round(float(np.median(d1_all_err)), 2) if d1_all_err else None
    out["d1_kelly_medae_all_ft"] = round(float(np.median(np.abs(d1_all_err))), 2) if d1_all_err else None
    out["d1_kelly_n_outer"] = len(d1_out_err)
    out["d1_kelly_bias_outer_ft"] = round(float(np.median(d1_out_err)), 2) if d1_out_err else None

    # D3 glacial drift (zone 4) median DTW
    m_d3_z4 = sq_mask("D3") & (zone0 == 4)
    if m_d3_z4.any():
        out["d3_drift_median_dtw_ft"] = round(float(np.nanmedian(top_ft[m_d3_z4] - wt_ft[m_d3_z4])), 1)
    else:
        out["d3_drift_median_dtw_ft"] = None

    # B6 Snake River flux (cfs)
    b_b6 = sheets["B6"]["bounds"]
    b6_snk_m3d = 0.0
    for i, row_r in enumerate(riv):
        r, c, gid = int(row_r[0]), int(row_r[1]), int(row_r[2])
        if gid in (1, 2):
            lo, la = float(lon[r, c]), float(lat[r, c])
            if b_b6["west"] <= lo <= b_b6["east"] and b_b6["south"] <= la <= b_b6["north"]:
                b6_snk_m3d += float(q_riv_ss[i])
    out["b6_snake_flux_cfs"] = round(b6_snk_m3d * M3D_TO_CFS, 2)
    return out


def evaluate_model_variant(
    label: str,
    grid_dir: Path,
    run_dir: Path,
    npz_name: str,
) -> dict[str, Any]:
    """Evaluate a single completed model variant identically."""
    npz_path = run_dir / npz_name
    cal_path = run_dir / "gpu_calibration.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing {npz_path} for {label}")
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else {}

    ctx = gwf_mod.load_static_context(grid_dir=grid_dir, use_prism=False)
    delr_m = float(ctx["delr_m"])
    wseo_years = ehf_mod.match_wseo_years(ctx)

    usgs_roles: dict[str, list[tuple]] = {"inner_train": [], "inner_val": [], "outer_test": []}
    wseo_roles: dict[str, list[tuple]] = {"inner_train": [], "inner_val": [], "outer_test": []}
    for o in ctx["usgs_obs"]:
        usgs_roles[gwf_mod.macro_block_role(o[1], o[2], 40, delr_m=delr_m)].append(o)
    wseo_post2016 = []
    for o, yr in zip(ctx["wseo_obs"], wseo_years):
        wseo_roles[gwf_mod.macro_block_role(o[1], o[2], 40, delr_m=delr_m)].append(o)
        if yr is not None and yr >= 2017:
            wseo_post2016.append(o)

    triplets_usgs_all = ehf_mod.build_gradient_triplets(ctx["usgs_obs"], max_dist_m=3000.0, min_dist_m=250.0, delr_m=delr_m)
    triplets_usgs_outer = ehf_mod.build_gradient_triplets(usgs_roles["outer_test"], max_dist_m=4000.0, min_dist_m=250.0, delr_m=delr_m)
    triplets_wseo_post = ehf_mod.build_gradient_triplets(wseo_post2016, max_dist_m=2000.0, min_dist_m=300.0, delr_m=delr_m)

    with np.load(npz_path, mmap_mode="r") as z:
        h_ss = np.array(z["h_ss"], dtype=np.float64)
        qx_ss = np.array(z["qx_ss"] if "qx_ss" in z.files else z["qx"][0], dtype=np.float64)
        qy_ss = np.array(z["qy_ss"] if "qy_ss" in z.files else z["qy"][0], dtype=np.float64)
        q_riv_ss = np.array(z["q_riv_ss"] if "q_riv_ss" in z.files else z["q_riv"][0], dtype=np.float64)
        q_drn_ss = np.array(z["q_drn_ss"], dtype=np.float64) if "q_drn_ss" in z.files else np.zeros(0)
        q_evt_ss = np.array(z["q_evt_ss"], dtype=np.float64) if "q_evt_ss" in z.files else np.zeros((ctx["nrow"], ctx["ncol"]))

    h_ft_3d = h_ss * M_TO_FT
    wt_m = compute_wt_elevation_m(h_ss, ctx["top"], ctx["botm"], ctx["idomain"])

    # Stream fluxes by group
    riv_gid = ctx["riv_valid"][:, 2].astype(int)
    stream_flux = {
        gwf_mod.RIV_GROUP_NAMES[gid]: round(float(q_riv_ss[riv_gid == gid].sum() * M3D_TO_CFS), 2)
        for gid in sorted(gwf_mod.RIV_GROUP_NAMES)
    }

    # Water budget EVT / DRN
    evt_cfs = round(float((-q_evt_ss).sum() * M3D_TO_CFS), 2)
    drn_cfs = round(float((-q_drn_ss).sum() * M3D_TO_CFS), 2)
    ss_budget = cal.get("ss_water_budget_cfs") or {
        "evt_out_cfs": evt_cfs,
        "drn_out_cfs": drn_cfs,
    }
    if "evt_out_cfs" not in ss_budget:
        ss_budget["evt_out_cfs"] = evt_cfs
    if "drn_out_cfs" not in ss_budget:
        ss_budget["drn_out_cfs"] = drn_cfs

    # JAC seasonal swings (either from transient_233sp for M7 or seasonal_4q_and_2023_2025 for M8 variants)
    jac_swings = None
    clim_q_evt = None
    if "seasonal_4q_and_2023_2025" in cal:
        jac_swings = cal["seasonal_4q_and_2023_2025"].get("jac_seasonal_swings_ft")
        clim_q_evt = cal["seasonal_4q_and_2023_2025"].get("clim_q_evt_cfs")
    elif "transient_233sp" in cal:
        jac_swings = cal["transient_233sp"].get("jac_seasonal_swings_ft")

    return {
        "label": label,
        "grid_shape": [ctx["nlay"], ctx["nrow"], ctx["ncol"]],
        "delr_m": delr_m,
        "use_prism": bool(cal.get("use_prism", False)),
        "use_evt": bool(cal.get("use_evt", False)),
        "drn_t3_scale": cal.get("drn_t3_scale", 1.0),
        "runtime_s": cal.get("total_wall_seconds"),
        "inversion_s": cal.get("inversion", {}).get("elapsed_s"),
        "peak_vram_gb": cal.get("peak_vram_gb"),
        "ift_gate_max_fd_err_pct": cal.get("ift_gradient_gate", {}).get("max_fd_rel_err_pct"),
        "best_cv_step": cal.get("inversion", {}).get("best_cv_step"),
        "outer_4km_wseo": ehf_mod.evaluate_head_metrics(h_ft_3d, wseo_roles["outer_test"], ctx["top"]),
        "outer_4km_usgs": ehf_mod.evaluate_head_metrics(h_ft_3d, usgs_roles["outer_test"], ctx["top"]),
        "all_wseo": ehf_mod.evaluate_head_metrics(h_ft_3d, ctx["wseo_obs"], ctx["top"]),
        "all_usgs": ehf_mod.evaluate_head_metrics(h_ft_3d, ctx["usgs_obs"], ctx["top"]),
        "temporal_post2016_wseo": ehf_mod.evaluate_head_metrics(h_ft_3d, wseo_post2016, ctx["top"]),
        "gradients": {
            "usgs_all": ehf_mod.evaluate_gradient_triplets(h_ss, triplets_usgs_all, delr_m=delr_m),
            "usgs_outer_4km": ehf_mod.evaluate_gradient_triplets(h_ss, triplets_usgs_outer, delr_m=delr_m),
            "wseo_post2016": ehf_mod.evaluate_gradient_triplets(h_ss, triplets_wseo_post, delr_m=delr_m),
        },
        "jac": evaluate_jac_live(ctx, h_ss, qx_ss, qy_ss),
        "jac_seasonal_swings_ft": jac_swings,
        "springs": evaluate_springs(ctx, wt_m),
        "grid_audit": evaluate_grid_audit_checkpoints(ctx, h_ss, wt_m, q_riv_ss),
        "stream_flux_cfs": stream_flux,
        "water_budget_cfs": ss_budget,
        "clim_q_evt_cfs": clim_q_evt,
    }


def print_comparison_table(models: dict[str, dict[str, Any]]) -> None:
    keys = list(models.keys())
    col_w = 14
    hdr = f"{'Metric':34s} | " + " | ".join(f"{k:>{col_w}s}" for k in keys)
    print("\n" + "=" * len(hdr))
    print("PROJECT #4 (M8) 2x2 FACTORIAL ABLATION — STANDARDIZED BLIND SCORECARD")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    def row(label: str, fn) -> None:
        vals = []
        for k in keys:
            v = fn(models[k])
            vals.append(f"{str(v):>{col_w}s}")
        print(f"{label:34s} | " + " | ".join(vals))

    row("Resolution (m)", lambda m: f"{m['delr_m']:.0f} m")
    row("PRISM + EVT", lambda m: f"{int(m['use_prism'])}/{int(m['use_evt'])} (t3={m['drn_t3_scale']})")
    row("Inversion / Wall (s)", lambda m: f"{m['inversion_s'] or '-'} / {m['runtime_s'] or '-'}")
    row("Peak VRAM (GB)", lambda m: f"{m['peak_vram_gb']:.2f}" if m['peak_vram_gb'] else "-")
    print("-" * len(hdr))
    row("Outer 4km WSEO MedAE (ft)", lambda m: m["outer_4km_wseo"]["medae_ft"])
    row("Outer 4km WSEO RMSE (ft)", lambda m: m["outer_4km_wseo"]["rmse_ft"])
    row("Outer 4km WSEO Bias (ft)", lambda m: f"{m['outer_4km_wseo']['bias_ft']:+.2f}")
    row("Outer 4km USGS MedAE (ft)", lambda m: m["outer_4km_usgs"]["medae_ft"])
    row("Outer 4km USGS RMSE (ft)", lambda m: m["outer_4km_usgs"]["rmse_ft"])
    row("Outer 4km USGS Bias (ft)", lambda m: f"{m['outer_4km_usgs']['bias_ft']:+.2f}")
    row("Post-2016 WSEO MedAE (ft)", lambda m: m["temporal_post2016_wseo"]["medae_ft"])
    row("Post-2016 WSEO RMSE (ft)", lambda m: m["temporal_post2016_wseo"]["rmse_ft"])
    print("-" * len(hdr))
    row("Grad USGS All (deg / fac)", lambda m: f"{m['gradients']['usgs_all'].get('median_angle_err_deg')} / {m['gradients']['usgs_all'].get('median_grad_factor_err')}")
    row("Grad USGS Outer (deg / fac)", lambda m: f"{m['gradients']['usgs_outer_4km'].get('median_angle_err_deg')} / {m['gradients']['usgs_outer_4km'].get('median_grad_factor_err')}")
    row("Grad WSEO Post16 (deg / fac)", lambda m: f"{m['gradients']['wseo_post2016'].get('median_angle_err_deg')} / {m['gradients']['wseo_post2016'].get('median_grad_factor_err')}")
    print("-" * len(hdr))
    row("JAC Live-4 MedAE (ft)", lambda m: m["jac"]["jac_live4"].get("medae_live_ft"))
    row("JAC Live-8 MedAE (ft)", lambda m: m["jac"]["jac_live8"].get("medae_live_ft"))
    row("JAC JH1-JH3 Grad / Az (deg)", lambda m: f"{m['jac']['jac_grad_jh1_jh3']:.5f} / {m['jac']['jac_az_l2_deg']}")
    row("JAC Swing JH-1..4 Med (ft)", lambda m: (
        round(float(np.median([v["median_annual_swing_ft"] for v in m["jac_seasonal_swings_ft"].values()])), 2)
        if m["jac_seasonal_swings_ft"] else "-"
    ))
    print("-" * len(hdr))
    row("Springs Med DTW (all/al/mt)", lambda m: f"{m['springs']['median_dtw_ft']}/{m['springs']['alluvial_median_dtw_ft']}/{m['springs']['mountain_median_dtw_ft']}")
    row("Springs >50 ft (of 434)", lambda m: m["springs"]["count_gt_50ft"])
    row("B3 Flood10 (cells / ha)", lambda m: f"{m['grid_audit']['b3_flood10_cells']} / {m['grid_audit']['b3_flood10_ha']}")
    row("C3 Flood10 (cells / ha)", lambda m: f"{m['grid_audit']['c3_flood10_cells']} / {m['grid_audit']['c3_flood10_ha']}")
    row("D2 Flat Creek Gap (ft)", lambda m: m["grid_audit"]["d2_flat_gap_ft"])
    row("D1 Kelly Bias (all/out ft)", lambda m: f"{m['grid_audit']['d1_kelly_bias_all_ft']}/{m['grid_audit']['d1_kelly_bias_outer_ft']}")
    row("D3 Drift Med DTW (ft)", lambda m: m["grid_audit"]["d3_drift_median_dtw_ft"])
    row("B6 Snake Flux (cfs)", lambda m: m["grid_audit"]["b6_snake_flux_cfs"])
    print("-" * len(hdr))
    for rname in ("snake_upper", "snake_lower", "gros_ventre", "fish_creek", "flat_creek_lower", "spring_creek"):
        row(f"RIV {rname} (cfs)", lambda m, rn=rname: f"{m['stream_flux_cfs'].get(rn, 0.0):+.1f}")
    row("EVT Outflow SS (cfs)", lambda m: f"{m['water_budget_cfs'].get('evt_out_cfs', 0.0):.1f}")
    row("DRN Outflow SS (cfs)", lambda m: f"{m['water_budget_cfs'].get('drn_out_cfs', 0.0):.1f}")
    print("=" * len(hdr))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Create/refresh symlink /hd2/cache/powjh-water-map/eval_runs/m8_ensemble -> /hd2/cache/powjh-water-map/m8_ensemble
    EVAL_SYMLINK.parent.mkdir(parents=True, exist_ok=True)
    if EVAL_SYMLINK.is_symlink() or EVAL_SYMLINK.exists():
        if EVAL_SYMLINK.is_symlink():
            EVAL_SYMLINK.unlink()
    if not EVAL_SYMLINK.exists():
        os.symlink(OUT_DIR, EVAL_SYMLINK)

    candidates = [
        ("M7", Path("/hd2/cache/powjh-water-map/backup_m7_final"), Path("/hd2/cache/powjh-water-map/backup_m7_final"), "gpu_flow_233sp.npz"),
        ("M8a", Path("/hd2/cache/powjh-water-map/backup_m7_final"), Path("/hd2/cache/powjh-water-map/m8_runs/m8a"), "gpu_flow_ss_and_4q.npz"),
        ("M8b", Path("/hd2/cache/powjh-water-map/m8_runs/grid_50m"), Path("/hd2/cache/powjh-water-map/m8_runs/m8b"), "gpu_flow_ss_and_4q.npz"),
        ("M8", Path("/hd2/cache/powjh-water-map/m8_runs/grid_50m"), Path("/hd2/cache/powjh-water-map/m8_runs/m8"), "gpu_flow_ss_and_4q.npz"),
    ]

    results: dict[str, dict[str, Any]] = {}
    for label, gdir, rdir, npz_name in candidates:
        if (rdir / npz_name).is_file():
            print(f"[EVAL] Scoring {label} from {rdir / npz_name}...")
            results[label] = evaluate_model_variant(label, gdir, rdir, npz_name)
        else:
            print(f"[EVAL] Skipping {label} (not yet present: {rdir / npz_name})")

    payload = {
        "generated_at": utc_now_iso(),
        "models": results,
    }
    out_json = OUT_DIR / "m8_ablation_scorecard.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OUT] Wrote {out_json}")
    if results:
        print_comparison_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
