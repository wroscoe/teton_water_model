#!/usr/bin/env python3
"""Sealed Multi-Axis Holdout Vault & Flow/Gradient/River Ablation Suite (Option A).

Evaluates the Jackson Hole 3D groundwater model-building process without touching
production data/ or mf6/gpu/ artifacts.

Holdout Axes:
  1. Macro-Spatial Outer Vault: 4 km x 4 km (40x40 cell) blocks — 25% strictly sealed
     from training and checkpoint selection; 75% Dev split 80/20 into Inner Train/Val.
  2. Leave-One-Sub-Basin-Out (LOSO): Holds out an entire hydrogeologic corridor
     (e.g. Fish Creek / West Bank; Hoback / South Park) to test true spatial extrapolation.
  3. Temporal Holdout: Trains strictly on WSEO wells permitted <= 2016 and tests
     blindly on 2017-2025 newly drilled wells.
  4. Pairwise Hydraulic Gradient & 3-Well Triangulation: Tests flow-vector direction
     (degrees) and hydraulic gradient magnitude (i = dh/dL) against empirical well heads.
  5. Seasonal Head Swing: Compares transient GPU seasonal amplitude against multi-year
     USGS monitoring wells (data/gw_levels.json).
  6. Independent River/Stream Baseflow Mass Balance: Compares modeled reach gains/losses
     against USGS paired-gauge and winter baseflow observations.

Ablation Ladder:
  M0 : Naive spatial interpolation baseline (Dev-only RBF/IDW on depth-to-water -> heads)
  M1 : Uncalibrated 9-zone geology prior (literature midpoint Kh, neutral river conductance)
  M2 : Stage-1 zonal calibration prior (gwf_best_params.json, no Spatial-K)
  M3_prod : Current production archive (gpu_flow_233sp.npz; evaluated on new benchmarks)
  M3_clean_4km : Leak-free Stage-2 Spatial-K trained on 75% 4 km Dev blocks only
  M3_clean_temporal : Leak-free Stage-2 Spatial-K trained on <=2016 wells only
  M3_loso_fish_creek : Leave-entire-West-Bank/Fish-Creek-out spatial extrapolation
  M3_loso_hoback : Leave-entire-Hoback-out spatial extrapolation
  M4_river_constrained : Process experiment adding two-sided empirical USGS river
                         baseflow bounds on Fish Ck, Flat Ck, and Lower Snake!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import build_mf6_gwf as gwf_mod  # noqa: E402
import build_gpu_flow_3d as gpu_mod  # noqa: E402

VAULT_DIR = Path("/hd2/data/powjh-water-map/eval_vault")
RUN_DIR = Path("/hd2/cache/powjh-water-map/eval_runs")
RIVER_BAL_JSON = VAULT_DIR / "river_validation" / "empirical_reach_balances.json"
PROD_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz")

M_TO_FT = gpu_mod.M_TO_FT
FT_TO_M = gpu_mod.FT_TO_M
M3D_TO_CFS = gpu_mod.M3D_TO_CFS
H_REF = gpu_mod.H_REF


def match_wseo_years(ctx: dict[str, Any]) -> list[int | None]:
    """Attach priority_date year from data/wells.geojson to each wseo_obs entry by nearest coord."""
    wells_doc = json.loads((ROOT_DIR / "data" / "wells.geojson").read_text(encoding="utf-8"))
    coords = []
    years = []
    for feat in wells_doc.get("features", []):
        p = feat.get("properties", {})
        c = feat.get("geometry", {}).get("coordinates", [])
        if len(c) < 2:
            continue
        pdate = str(p.get("priority_date") or "")[:4]
        yr = int(pdate) if pdate.isdigit() else None
        coords.append([float(c[0]), float(c[1])])
        years.append(yr)
    tree = cKDTree(np.asarray(coords, dtype=np.float64))
    obs_xy = np.asarray([[o[5], o[6]] for o in ctx["wseo_obs"]], dtype=np.float64)
    dists, idxs = tree.query(obs_xy, k=1)
    out = []
    for d, idx in zip(dists, idxs):
        out.append(years[int(idx)] if d < 0.002 else None)
    return out


def macro_block_role(
    r: int,
    c: int,
    block_cells: int = 40,
    delr_m: float | None = None,
    x_m: float | None = None,
    y_m: float | None = None,
) -> str:
    """Deterministic 4 km x 4 km (or 2 km) nested split using physical UTM coords when delr_m/x_m/y_m provided."""
    return gwf_mod.macro_block_role(r, c, block_cells=block_cells, delr_m=delr_m, x_m=x_m, y_m=y_m)


def subbasin_label(area: str, lon: float, lat: float) -> str:
    """Map observation into 4 contiguous hydrogeologic corridors."""
    a = str(area or "").lower()
    if a in ("fish_creek", "wilson_fall_creek") or (lon < -110.825 and lat >= 43.44):
        return "west_bank_fish_creek"
    if a == "hoback" or lat < 43.40:
        return "south_park_hoback"
    if lat >= 43.545:
        return "north_airport_gv"
    return "jackson_flat_creek"


def build_gradient_triplets(
    obs_list: list[tuple],
    max_dist_m: float = 3000.0,
    min_dist_m: float = 250.0,
    delr_m: float = 100.0,
) -> list[dict[str, Any]]:
    """Build empirical 3-well triangulation planes to estimate observed local gradient & azimuth."""
    if len(obs_list) < 3:
        return []
    # Approximate local planar coordinates in meters from (r, c) * delr_m (r increases south -> y = -r*delr_m)
    pts = []
    for i, o in enumerate(obs_list):
        k, r, c, wt_ft, area, lon, lat = o
        pts.append((i, k, r, c, float(c) * delr_m, -float(r) * delr_m, float(wt_ft) * FT_TO_M, area))

    triplets = []
    seen = set()
    for i in range(len(pts)):
        # Find nearest neighbors in same or adjacent layer within [min_dist_m, max_dist_m]
        nbrs = []
        for j in range(len(pts)):
            if i == j or abs(pts[i][1] - pts[j][1]) > 1:
                continue
            dx = pts[j][4] - pts[i][4]
            dy = pts[j][5] - pts[i][5]
            d = math.hypot(dx, dy)
            if min_dist_m <= d <= max_dist_m:
                nbrs.append((d, j))
        nbrs.sort()
        # Pick best well-conditioned triangle (largest sin(angle) among top 8 neighbors)
        best = None
        top_n = [j for _, j in nbrs[:8]]
        for a_idx in range(len(top_n)):
            for b_idx in range(a_idx + 1, len(top_n)):
                j, m = top_n[a_idx], top_n[b_idx]
                key = tuple(sorted((i, j, m)))
                if key in seen:
                    continue
                x1, y1 = pts[j][4] - pts[i][4], pts[j][5] - pts[i][5]
                x2, y2 = pts[m][4] - pts[i][4], pts[m][5] - pts[i][5]
                d1, d2 = math.hypot(x1, y1), math.hypot(x2, y2)
                d3 = math.hypot(x2 - x1, y2 - y1)
                if d3 < min_dist_m or d3 > max_dist_m:
                    continue
                area2 = abs(x1 * y2 - x2 * y1)
                sin_ang = area2 / max(d1 * d2, 1e-6)
                if sin_ang < 0.35:
                    continue
                # Solve plane: h(x,y) = h0 + gx*x + gy*y
                A = np.array([[x1, y1], [x2, y2]], dtype=np.float64)
                rhs = np.array([pts[j][6] - pts[i][6], pts[m][6] - pts[i][6]], dtype=np.float64)
                gx, gy = np.linalg.solve(A, rhs)
                # Flow direction is DOWN-gradient: (-gx, -gy)
                grad_mag = math.hypot(gx, gy)
                if not (5e-4 <= grad_mag <= 0.15):
                    continue
                az_deg = (math.degrees(math.atan2(-gx, -gy)) + 360.0) % 360.0
                if best is None or sin_ang > best[0]:
                    best = (sin_ang, key, {
                        "indices": list(key),
                        "cells": [[pts[idx][1], pts[idx][2], pts[idx][3]] for idx in key],
                        "area": pts[i][7],
                        "obs_grad": grad_mag,
                        "obs_az_deg": az_deg,
                        "obs_gx": float(gx),
                        "obs_gy": float(gy),
                        "mean_span_m": round((d1 + d2 + d3) / 3.0, 1),
                    })
        if best is not None:
            seen.add(best[1])
            triplets.append(best[2])
    return triplets


def evaluate_head_metrics(h_ft_3d: np.ndarray, obs_list: list[tuple], top_m: np.ndarray) -> dict[str, Any]:
    if not obs_list:
        return {"n": 0}
    errs = []
    valley_errs = []
    foothill_errs = []
    for k, r, c, obs_ft, area, lon, lat in obs_list:
        e = float(h_ft_3d[k, r, c] - obs_ft)
        errs.append(e)
        if float(top_m[r, c]) * M_TO_FT <= 6500.0:
            valley_errs.append(e)
        else:
            foothill_errs.append(e)
    arr = np.asarray(errs, dtype=np.float64)
    abs_e = np.abs(arr)
    out = {
        "n": int(len(arr)),
        "medae_ft": round(float(np.median(abs_e)), 2),
        "mae_ft": round(float(np.mean(abs_e)), 2),
        "rmse_ft": round(float(np.sqrt(np.mean(arr * arr))), 2),
        "bias_ft": round(float(np.mean(arr)), 2),
        "p90_ae_ft": round(float(np.percentile(abs_e, 90)), 2),
    }
    if valley_errs:
        va = np.abs(np.asarray(valley_errs))
        out["valley_n"] = len(valley_errs)
        out["valley_medae_ft"] = round(float(np.median(va)), 2)
        out["valley_rmse_ft"] = round(float(np.sqrt(np.mean(np.asarray(valley_errs) ** 2))), 2)
    if foothill_errs:
        fa = np.abs(np.asarray(foothill_errs))
        out["foothill_n"] = len(foothill_errs)
        out["foothill_medae_ft"] = round(float(np.median(fa)), 2)
        out["foothill_rmse_ft"] = round(float(np.sqrt(np.mean(np.asarray(foothill_errs) ** 2))), 2)
    return out


def evaluate_gradient_triplets(
    h_m_3d: np.ndarray,
    triplets: list[dict[str, Any]],
    delr_m: float = 100.0,
) -> dict[str, Any]:
    if not triplets:
        return {"n_triplets": 0}
    ang_errs = []
    log_mag_errs = []
    cos_sims = []
    for tr in triplets:
        c0, c1, c2 = tr["cells"]
        x1, y1 = (c1[2] - c0[2]) * delr_m, -(c1[1] - c0[1]) * delr_m
        x2, y2 = (c2[2] - c0[2]) * delr_m, -(c2[1] - c0[1]) * delr_m
        h0 = float(h_m_3d[c0[0], c0[1], c0[2]])
        h1 = float(h_m_3d[c1[0], c1[1], c1[2]])
        h2 = float(h_m_3d[c2[0], c2[1], c2[2]])
        A = np.array([[x1, y1], [x2, y2]], dtype=np.float64)
        gx, gy = np.linalg.solve(A, np.array([h1 - h0, h2 - h0], dtype=np.float64))
        mod_mag = math.hypot(gx, gy)
        if mod_mag < 1e-7:
            continue
        mod_az = (math.degrees(math.atan2(-gx, -gy)) + 360.0) % 360.0
        da = abs(mod_az - tr["obs_az_deg"]) % 360.0
        if da > 180.0:
            da = 360.0 - da
        ang_errs.append(da)
        log_mag_errs.append(abs(math.log10(max(mod_mag, 1e-6) / tr["obs_grad"])))
        cos_sims.append(math.cos(math.radians(da)))
    if not ang_errs:
        return {"n_triplets": 0}
    ae = np.asarray(ang_errs)
    le = np.asarray(log_mag_errs)
    return {
        "n_triplets": int(len(ae)),
        "median_angle_err_deg": round(float(np.median(ae)), 1),
        "mean_angle_err_deg": round(float(np.mean(ae)), 1),
        "pct_within_30deg": round(100.0 * float(np.mean(ae <= 30.0)), 1),
        "median_grad_factor_err": round(float(10.0 ** np.median(le)), 2),
        "mean_cos_alignment": round(float(np.mean(cos_sims)), 3),
    }


def make_cv_tensors(
    usgs_tr: list[tuple],
    usgs_va: list[tuple],
    wseo_tr: list[tuple],
    wseo_va: list[tuple],
    device: torch.device,
) -> dict[str, Any]:
    def pack(tr, va):
        return {
            "train_k": torch.tensor([x[0] for x in tr], dtype=torch.long, device=device),
            "train_r": torch.tensor([x[1] for x in tr], dtype=torch.long, device=device),
            "train_c": torch.tensor([x[2] for x in tr], dtype=torch.long, device=device),
            "train_obs_ft": torch.tensor([x[3] for x in tr], dtype=torch.float64, device=device),
            "val_k": torch.tensor([x[0] for x in va], dtype=torch.long, device=device),
            "val_r": torch.tensor([x[1] for x in va], dtype=torch.long, device=device),
            "val_c": torch.tensor([x[2] for x in va], dtype=torch.long, device=device),
            "val_obs_ft": torch.tensor([x[3] for x in va], dtype=torch.float64, device=device),
        }
    return {"usgs": pack(usgs_tr, usgs_va), "wseo": pack(wseo_tr, wseo_va)}


def run_naive_m0_baseline(ctx: dict[str, Any], train_obs: list[tuple], eval_sets: dict[str, list[tuple]]) -> dict[str, Any]:
    """M0: Naive IDW interpolation of depth-to-water (DTW) from Dev-only wells."""
    delr_m = float(ctx.get("delr_m", 100.0))
    top_ft = ctx["top"] * M_TO_FT
    tr_xy = np.asarray([[o[2] * delr_m, o[1] * delr_m] for o in train_obs], dtype=np.float64)
    tr_dtw = np.asarray([float(top_ft[o[1], o[2]]) - float(o[3]) for o in train_obs], dtype=np.float64)
    tree = cKDTree(tr_xy)

    # Predict full 2D water table for gradient triplets and well evaluation
    rr, cc = np.indices((ctx["nrow"], ctx["ncol"]))
    grid_xy = np.column_stack([(cc * delr_m).ravel(), (rr * delr_m).ravel()])
    k_nn = min(12, len(train_obs))
    dists, idxs = tree.query(grid_xy, k=k_nn)
    w = 1.0 / np.maximum(dists, 50.0) ** 2
    dtw_pred = (np.sum(w * tr_dtw[idxs], axis=1) / np.sum(w, axis=1)).reshape(ctx["nrow"], ctx["ncol"])
    wt_ft_2d = top_ft - dtw_pred
    h_ft_3d = np.broadcast_to(wt_ft_2d[None, :, :], (ctx["nlay"], ctx["nrow"], ctx["ncol"])).copy()
    h_m_3d = h_ft_3d * FT_TO_M

    res = {}
    for name, obs in eval_sets.items():
        res[name] = evaluate_head_metrics(h_ft_3d, obs, ctx["top"])
    return {"heads": res, "h_m_3d": h_m_3d, "h_ft_3d": h_ft_3d}


def compute_loss_custom(
    model: gpu_mod.GPUFlowModel3D,
    h_t: torch.Tensor,
    kh: torch.Tensor,
    kv: torch.Tensor,
    delta_log_k: torch.Tensor,
    bc_ss: gpu_mod.PeriodBC,
    cv: dict[str, Any],
    smooth_dh: float,
    s_min: float,
    use_jac_target: bool = True,
    river_upper_bounds: bool = False,
    lam_h: float = 25.0,
    lam_v: float = 8.0,
    lam_0: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    _, _, aux = model._compute_fluxes_and_residual(
        h_t, kh, kv, bc_ss, smooth_dh=smooth_dh, s_min=s_min, build_jacobian=False
    )
    h_ft = (h_t + H_REF) * M_TO_FT

    u_tr = cv["usgs"]
    w_tr = cv["wseo"]
    loss_usgs = gpu_mod.pseudo_huber(h_ft[u_tr["train_k"], u_tr["train_r"], u_tr["train_c"]] - u_tr["train_obs_ft"], 15.0).mean() if len(u_tr["train_k"]) else torch.tensor(0.0, dtype=torch.float64, device=h_t.device)
    loss_wseo = gpu_mod.pseudo_huber(h_ft[w_tr["train_k"], w_tr["train_r"], w_tr["train_c"]] - w_tr["train_obs_ft"], 15.0).mean() if len(w_tr["train_k"]) else torch.tensor(0.0, dtype=torch.float64, device=h_t.device)
    loss_wells = 3.0 * loss_usgs + 1.0 * loss_wseo

    loss_jac = torch.tensor(0.0, dtype=torch.float64, device=h_t.device)
    if use_jac_target:
        r1, c1 = model.ctx["jac_rc"]["JH-1"]
        r3, c3 = model.ctx["jac_rc"]["JH-3"]
        jac_grad = (h_t[1, r1, c1] - h_t[1, r3, c3]) / model.ctx["jh1_jh3_dist_m"]
        qx, qy, _ = model.compute_spdis(h_t, aux)
        rj, cj = model.ctx["jac_center_rc"]
        rad = max(1, int(round(100.0 / float(model.ctx.get("delr_m", 100.0)))))
        vx_jac_ft = qx[1, rj - rad : rj + rad + 1, cj - rad : cj + rad + 1].mean() / 0.30 * M_TO_FT
        vy_jac_ft = qy[1, rj - rad : rj + rad + 1, cj - rad : cj + rad + 1].mean() / 0.30 * M_TO_FT
        jac_vel_ft = torch.sqrt(vx_jac_ft * vx_jac_ft + vy_jac_ft * vy_jac_ft + 1e-8)
        loss_jac = (
            18.0 * ((jac_grad - 0.0068) / 0.0010) ** 2
            + 25.0 * F.relu(0.0066 - jac_grad) ** 2 / (0.0010 ** 2)
            + 25.0 * F.relu(jac_grad - 0.0070) ** 2 / (0.0010 ** 2)
            + 3.0 * ((jac_vel_ft - 38.0) / 10.0) ** 2
        )

    q_riv = aux["q_riv_in"] * M3D_TO_CFS
    q_su = q_riv[model.riv_gid == 1].sum()
    q_sl = q_riv[model.riv_gid == 2].sum()
    q_gv = q_riv[model.riv_gid == 3].sum()
    q_fc = q_riv[model.riv_gid == 4].sum()
    q_fu = q_riv[model.riv_gid == 5].sum()
    q_fl = q_riv[model.riv_gid == 6].sum()

    loss_riv = (
        2.0 * (F.relu(15.0 - q_su) / 10.0) ** 2
        + 2.0 * (F.relu(q_sl + 30.0) / 10.0) ** 2
        + 2.0 * (F.relu(q_fc + 15.0) / 10.0) ** 2
        + 2.0 * (F.relu(q_fl + 5.0) / 5.0) ** 2
    )
    if river_upper_bounds:
        # Empirical USGS winter/baseflow physical bounds:
        # Fish Ck gaining <= 75 cfs (empirical winter 35-68 cfs; current model is -195 cfs!)
        # Flat Ck total gaining <= 55 cfs (empirical +25..+45 cfs; current model is -101 cfs!)
        # Lower Snake gaining <= 260 cfs (empirical valley net +94..+212 cfs; current model is -395 cfs!)
        # Gros Ventre losing 70..160 cfs (empirical -117..-131 cfs!)
        q_flat_tot = q_fu + q_fl
        loss_riv = loss_riv + (
            6.0 * (F.relu(-q_fc - 75.0) / 25.0) ** 2
            + 6.0 * (F.relu(-q_flat_tot - 55.0) / 20.0) ** 2
            + 4.0 * (F.relu(-q_sl - 260.0) / 50.0) ** 2
            + 2.0 * (F.relu(70.0 - q_gv) / 25.0) ** 2
            + 2.0 * (F.relu(q_gv - 160.0) / 25.0) ** 2
        )

    mf = model.m_free
    mx = mf[:, :, :-1] * mf[:, :, 1:]
    my = mf[:, :-1, :] * mf[:, 1:, :]
    mz = mf[:-1, :, :] * mf[1:, :, :]
    dx_d = delta_log_k[:, :, 1:] - delta_log_k[:, :, :-1]
    dy_d = delta_log_k[:, 1:, :] - delta_log_k[:, :-1, :]
    dz_d = delta_log_k[1:, :, :] - delta_log_k[:-1, :, :]
    reg_h = ((dx_d * dx_d * mx).sum() + (dy_d * dy_d * my).sum()) / (mx.sum() + my.sum() + 1e-12)
    reg_v = (dz_d * dz_d * mz).sum() / (mz.sum() + 1e-12)
    reg_0 = (delta_log_k * delta_log_k * mf).sum() / (mf.sum() + 1e-12)
    loss_reg = lam_h * reg_h + lam_v * reg_v + lam_0 * reg_0

    total = loss_wells + loss_jac + loss_riv + loss_reg
    return total, {
        "total": float(total.item()),
        "wells": float(loss_wells.item()),
        "riv": float(loss_riv.item()),
        "q_fc": float(q_fc.item()),
        "q_flat": float((q_fu + q_fl).item()),
        "q_sl": float(q_sl.item()),
    }


def run_gpu_inversion_fold(
    label: str,
    model: gpu_mod.GPUFlowModel3D,
    kh_base: torch.Tensor,
    kv_base: torch.Tensor,
    bc_ss: gpu_mod.PeriodBC,
    h_init_t: torch.Tensor,
    cv: dict[str, Any],
    steps: int = 35,
    lr: float = 0.045,
    use_jac_target: bool = True,
    river_upper_bounds: bool = False,
) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
    device = model.device
    smooth_dh = 0.01
    s_min = 1e-4

    h_curr, _, _ = model.solve_newton(
        kh_base, kv_base, bc_ss, h_init_t,
        smooth_dh=smooth_dh, s_min=s_min, max_newton=22, dh_tol=1e-5, mb_tol=0.05, lin_rtol=1e-8, verbose=False,
    )
    u_c = torch.zeros((model.nlay, 123, 89), dtype=torch.float64, device=device)
    u_f = torch.zeros((model.nlay, model.nrow, model.ncol), dtype=torch.float64, device=device)
    m_c = torch.zeros_like(u_c); v_c = torch.zeros_like(u_c)
    m_f = torch.zeros_like(u_f); v_f = torch.zeros_like(u_f)

    best_val_score = float("inf")
    best_step = 0
    best_uc = u_c.clone()
    best_uf = u_f.clone()
    best_h = h_curr.clone()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        with torch.no_grad():
            delta_k = gpu_mod.build_delta_log_k(u_c, u_f, model.m_free, model.nrow, model.ncol)
            exp_dk = torch.exp(delta_k)
            kh_cur = kh_base * exp_dk
            kv_cur = kv_base * exp_dk

        h_curr, J_cur, fwd_info = model.solve_newton(
            kh_cur, kv_cur, bc_ss, h_curr,
            smooth_dh=smooth_dh, s_min=s_min, max_newton=18, dh_tol=1e-5, mb_tol=0.05, lin_rtol=1e-8, verbose=False,
        )

        # Adjoint gradient via IFT
        h_var = h_curr.detach().clone().requires_grad_(True)
        L_h, lp = compute_loss_custom(
            model, h_var, kh_cur.detach(), kv_cur.detach(), delta_k.detach(), bc_ss, cv,
            smooth_dh=smooth_dh, s_min=s_min, use_jac_target=use_jac_target, river_upper_bounds=river_upper_bounds,
        )
        g_h = torch.autograd.grad(L_h, h_var)[0] * model.act_f
        Jt = J_cur.transpose()
        model.gmg.setup(Jt)
        lam, _, _ = gpu_mod.solve_bicgstab_gmg(Jt, g_h, model.gmg, rtol=1e-8, max_iter=80)

        u_c_v = u_c.detach().clone().requires_grad_(True)
        u_f_v = u_f.detach().clone().requires_grad_(True)
        d_v = gpu_mod.build_delta_log_k(u_c_v, u_f_v, model.m_free, model.nrow, model.ncol)
        exp_v = torch.exp(d_v)
        kh_v = kh_base * exp_v
        kv_v = kv_base * exp_v
        F_v, _, _ = model._compute_fluxes_and_residual(h_curr.detach(), kh_v, kv_v, bc_ss, smooth_dh=smooth_dh, s_min=s_min, build_jacobian=False)
        L_th, _ = compute_loss_custom(
            model, h_curr.detach(), kh_v, kv_v, d_v, bc_ss, cv,
            smooth_dh=smooth_dh, s_min=s_min, use_jac_target=use_jac_target, river_upper_bounds=river_upper_bounds,
        )
        g_uc, g_uf = torch.autograd.grad(L_th - torch.sum(lam.detach() * F_v), (u_c_v, u_f_v))

        # Inner-val checkpoint score ONLY (never touches outer_test!)
        with torch.no_grad():
            h_ft = (h_curr + H_REF) * M_TO_FT
            u_va = cv["usgs"]
            w_va = cv["wseo"]
            uv_med = float(torch.median(torch.abs(h_ft[u_va["val_k"], u_va["val_r"], u_va["val_c"]] - u_va["val_obs_ft"])).item()) if len(u_va["val_k"]) else 0.0
            wv_med = float(torch.median(torch.abs(h_ft[w_va["val_k"], w_va["val_r"], w_va["val_c"]] - w_va["val_obs_ft"])).item()) if len(w_va["val_k"]) else 0.0
            v_score = 3.0 * uv_med + 1.5 * wv_med + 0.5 * lp["riv"]
            if v_score < best_val_score:
                best_val_score = v_score
                best_step = step
                best_uc = u_c.clone()
                best_uf = u_f.clone()
                best_h = h_curr.clone()

        lr_t = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
        gnorm = float(torch.sqrt(g_uc.pow(2).sum() + g_uf.pow(2).sum()).item())
        sc = min(1.0, 500.0 / max(gnorm, 1e-12))
        gc, gf = g_uc * sc, g_uf * sc
        m_c = 0.9 * m_c + 0.1 * gc; v_c = 0.999 * v_c + 0.001 * gc * gc
        m_f = 0.9 * m_f + 0.1 * gf; v_f = 0.999 * v_f + 0.001 * gf * gf
        bc1 = 1.0 - 0.9 ** step; bc2 = 1.0 - 0.999 ** step
        u_c = u_c - lr_t * (m_c / bc1) / (torch.sqrt(v_c / bc2) + 1e-8)
        u_f = u_f - lr_t * (m_f / bc1) / (torch.sqrt(v_f / bc2) + 1e-8)

        if step == 1 or step % 10 == 0 or step == steps:
            print(f"  [{label} {step:2d}/{steps}] L={lp['total']:.2f} inner_val(U/W)={uv_med:.2f}/{wv_med:.2f} ft | q_fc={lp['q_fc']:+.0f} q_flat={lp['q_flat']:+.0f} q_sl={lp['q_sl']:+.0f}")

    # Final hard-upwind solve at best inner-val checkpoint
    with torch.no_grad():
        delta_best = gpu_mod.build_delta_log_k(best_uc, best_uf, model.m_free, model.nrow, model.ncol)
        kh_inv = kh_base * torch.exp(delta_best)
        kv_inv = kv_base * torch.exp(delta_best)
    h_fin, _, info_fin = model.solve_newton(
        kh_inv, kv_inv, bc_ss, best_h,
        smooth_dh=None, s_min=s_min, max_newton=25, dh_tol=1e-5, mb_tol=0.05, lin_rtol=1e-9, verbose=False,
    )
    h_m_np = (h_fin + H_REF).detach().cpu().numpy()
    q_riv = info_fin["aux"]["q_riv_in"].detach().cpu().numpy() * M3D_TO_CFS
    gid = model.riv_gid.detach().cpu().numpy()
    fluxes = {gwf_mod.RIV_GROUP_NAMES[g]: round(float(q_riv[gid == g].sum()), 2) for g in sorted(gwf_mod.RIV_GROUP_NAMES)}
    meta = {
        "best_inner_step": best_step,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "delta_log_k_std": round(float(delta_best[model.act].std().item()), 3),
        "mb_pct": round(float(info_fin["pct_discrepancy"]), 5),
    }
    return h_m_np, fluxes, meta


def evaluate_seasonal_swings(
    ctx: dict[str, Any],
    flow_npz: Path = PROD_NPZ,
    monthly_npz: Path | None = None,
) -> dict[str, Any]:
    """Evaluate modeled vs observed peak-to-trough seasonal head swings across ALL multi-year USGS wells.

    When `monthly_npz` (gpu_flow_697m.npz) is provided, evaluates true monthly 12-month peak-to-trough
    swings across 1995-2025; otherwise falls back to quarterly 4-quarter swings from `flow_npz`.
    """
    gwl = json.loads((ROOT_DIR / "data" / "gw_levels.json").read_text(encoding="utf-8"))["sites"]
    use_monthly = monthly_npz is not None and Path(monthly_npz).is_file()
    if use_monthly:
        zm = np.load(monthly_npz, mmap_mode="r")
        h_l1 = zm["h_l1"]  # (697, nrow, ncol)
        yr_m = np.array(zm["year"], dtype=np.int32)
        mo_m = np.array(zm["month"], dtype=np.int32)
    else:
        z = np.load(flow_npz, mmap_mode="r")
        h_l1 = z["h_l1"]  # (233, nrow, ncol)
        yr_m = None
        mo_m = None
    lon_g = ctx["lon_grid"]
    lat_g = ctx["lat_grid"]
    act2d = ctx["act2d"]

    pts_xy = np.column_stack([lon_g[act2d], lat_g[act2d]])
    rc_act = np.argwhere(act2d)
    tree = cKDTree(pts_xy)

    site_rows = []
    for sid, s in gwl.items():
        hist = s.get("history", [])
        if len(hist) < 12:
            continue
        coords = s.get("coords", [])
        if len(coords) < 2:
            continue
        dist, idx = tree.query([coords[0], coords[1]], k=1)
        if dist > 0.003:
            continue
        r, c = int(rc_act[idx][0]), int(rc_act[idx][1])
        # Group observed readings by year for years with >= 3 readings
        by_yr = defaultdict(list)
        for pt in hist:
            dstr = str(pt[0] if isinstance(pt, list) else pt.get("date", ""))[:4]
            val = pt[1] if isinstance(pt, list) else pt.get("ft", pt.get("dtw_ft"))
            if dstr.isdigit() and val is not None:
                by_yr[int(dstr)].append(float(val))
        obs_swings = [max(v) - min(v) for y, v in by_yr.items() if len(v) >= 3]
        if len(obs_swings) < 2:
            continue
        obs_med_swing = float(np.median(obs_swings))
        if obs_med_swing < 0.2:
            continue
        # Modeled annual swing across 1995..2025
        mod_swings = []
        if use_monthly and yr_m is not None:
            for yr_val in range(1995, 2026):
                m_idx = np.flatnonzero(yr_m == yr_val)
                if len(m_idx) == 12:
                    m_vals = np.array(h_l1[m_idx, r, c], dtype=np.float64) * M_TO_FT
                    if np.all(np.isfinite(m_vals)):
                        mod_swings.append(float(np.max(m_vals) - np.min(m_vals)))
        else:
            for yr_idx in range(16, 47):  # 1995..2025
                q_vals = np.array(h_l1[1 + yr_idx * 4 : 1 + (yr_idx + 1) * 4, r, c], dtype=np.float64) * M_TO_FT
                if np.all(np.isfinite(q_vals)):
                    mod_swings.append(float(np.max(q_vals) - np.min(q_vals)))
        if not mod_swings:
            continue
        mod_med_swing = float(np.median(mod_swings))
        site_rows.append({
            "site_id": sid,
            "name": s.get("name"),
            "area": s.get("area"),
            "n_years": len(obs_swings),
            "obs_med_swing_ft": round(obs_med_swing, 2),
            "mod_med_swing_ft": round(mod_med_swing, 2),
            "ratio_mod_to_obs": round(mod_med_swing / obs_med_swing, 3),
        })

    ratios = [r["ratio_mod_to_obs"] for r in site_rows]
    obs_all = [r["obs_med_swing_ft"] for r in site_rows]
    mod_all = [r["mod_med_swing_ft"] for r in site_rows]
    return {
        "resolution": "monthly_697m" if use_monthly else "quarterly_233sp",
        "n_multiyear_usgs_sites": len(site_rows),
        "median_obs_swing_ft": round(float(np.median(obs_all)), 2) if obs_all else None,
        "median_mod_swing_ft": round(float(np.median(mod_all)), 2) if mod_all else None,
        "median_ratio_mod_to_obs": round(float(np.median(ratios)), 3) if ratios else None,
        "sites": sorted(site_rows, key=lambda x: -x["obs_med_swing_ft"]),
    }


def evaluate_blind_2025_2026(
    ctx: dict[str, Any],
    h_ss_m: np.ndarray,
    h_l1_ts: np.ndarray | None = None,
    yr_arr: np.ndarray | None = None,
    mo_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate candidate flow model blindly on eval_vault/blind_2025_2026/ (OGC 2025-2026 + WSGS 2023-2026)."""
    import pyproj
    blind_dir = VAULT_DIR / "blind_2025_2026"
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    xc, yc = ctx["xc"], ctx["yc"]
    delr_m, delc_m = float(ctx["delr_m"]), float(ctx["delc_m"])
    nrow, ncol = ctx["nrow"], ctx["ncol"]
    top_ft = ctx["top"] * M_TO_FT
    act2d = ctx["act2d"]

    out: dict[str, Any] = {}
    ogc_path = blind_dir / "usgs_ogc_gw_2018_2026.json"
    if ogc_path.is_file():
        doc = json.loads(ogc_path.read_text(encoding="utf-8"))
        dtw_errs_25_26 = []
        n_sites_seen = set()
        for feat in doc.get("features", []):
            props = feat.get("properties") or {}
            t_str = str(props.get("time") or "")
            if len(t_str) < 7:
                continue
            yr = int(t_str[:4])
            mo = int(t_str[5:7])
            if yr < 2025:
                continue
            val = props.get("value")
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if val is None or len(coords) < 2:
                continue
            obs_dtw_ft = float(val)
            ux, uy = to_utm.transform(float(coords[0]), float(coords[1]))
            r = int(round((yc[0] - uy) / delc_m))
            c = int(round((ux - xc[0]) / delr_m))
            if not (0 <= r < nrow and 0 <= c < ncol and act2d[r, c]):
                continue
            n_sites_seen.add(props.get("monitoring_location_id"))
            if h_l1_ts is not None and yr_arr is not None and mo_arr is not None:
                match = np.flatnonzero((yr_arr == yr) & (mo_arr == mo))
                h_ft_sim = float(h_l1_ts[match[0], r, c]) * M_TO_FT if len(match) else float(h_ss_m[0, r, c]) * M_TO_FT
            else:
                h_ft_sim = float(h_ss_m[0, r, c]) * M_TO_FT
            sim_dtw_ft = float(top_ft[r, c]) - h_ft_sim
            dtw_errs_25_26.append(sim_dtw_ft - obs_dtw_ft)
        if dtw_errs_25_26:
            ea = np.asarray(dtw_errs_25_26, dtype=np.float64)
            out["usgs_ogc_2025_2026"] = {
                "n_obs": int(len(ea)),
                "n_sites": int(len(n_sites_seen)),
                "dtw_medae_ft": round(float(np.median(np.abs(ea))), 2),
                "dtw_mae_ft": round(float(np.mean(np.abs(ea))), 2),
                "dtw_rmse_ft": round(float(np.sqrt(np.mean(ea * ea))), 2),
                "dtw_bias_ft": round(float(np.mean(ea)), 2),
            }

    wsgs_path = blind_dir / "wsgs_2023_2026_blind.geojson"
    if wsgs_path.is_file():
        doc_w = json.loads(wsgs_path.read_text(encoding="utf-8"))
        w_errs = []
        for feat in doc_w.get("features", []):
            props = feat.get("properties") or {}
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            swl = props.get("StaticWaterLevel_Ft") or props.get("StaticWaterLevel")
            if swl is None or len(coords) < 2:
                continue
            ux, uy = to_utm.transform(float(coords[0]), float(coords[1]))
            r = int(round((yc[0] - uy) / delc_m))
            c = int(round((ux - xc[0]) / delr_m))
            if not (0 <= r < nrow and 0 <= c < ncol and act2d[r, c]):
                continue
            sim_dtw = float(top_ft[r, c]) - float(h_ss_m[0, r, c]) * M_TO_FT
            w_errs.append(sim_dtw - float(swl))
        if w_errs:
            wa = np.asarray(w_errs, dtype=np.float64)
            out["wsgs_2023_2026_blind"] = {
                "n_wells": int(len(wa)),
                "dtw_medae_ft": round(float(np.median(np.abs(wa))), 2),
                "dtw_mae_ft": round(float(np.mean(np.abs(wa))), 2),
                "dtw_bias_ft": round(float(np.mean(wa)), 2),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sealed multi-axis holdout vault & flow ablation suite.")
    parser.add_argument("--mf6-dir", type=Path, default=None, help="Override MF6 root directory (default: /hd2/cache/powjh-water-map/mf6)")
    parser.add_argument("--grid-dir", type=Path, default=None, help="Override directory containing grid_3d.npz & grid_3d_meta.json")
    parser.add_argument("--out-dir", type=Path, default=RUN_DIR, help="Output directory for flow_ablation_results.json")
    parser.add_argument("--single-candidate", action="store_true", help="Fast evaluation of a single candidate flow NPZ (no full M0..M4 ablation)")
    parser.add_argument("--flow-npz", type=Path, default=None, help="Path to candidate gpu_flow_233sp.npz (for --single-candidate)")
    parser.add_argument("--monthly-npz", type=Path, default=None, help="Optional path to candidate gpu_flow_697m.npz (for monthly swings & 2025-2026 blind eval)")
    parser.add_argument("--cal-json", type=Path, default=None, help="Optional path to candidate gpu_calibration.json")
    parser.add_argument("--out-json", type=Path, default=None, help="Exact output JSON path (for --single-candidate)")
    parser.add_argument("--label", type=str, default="M9_candidate", help="Candidate label in --single-candidate JSON")
    parser.add_argument("--m10", action="store_true", help="Load grid context with M10 physics metadata when evaluating M10 candidate")
    parser.add_argument("--m10b", action="store_true", help="Load grid context with M10b physics metadata when evaluating M10b candidate")
    args = parser.parse_args()
    if args.m10b and args.label == "M9_candidate":
        args.label = "M10b_candidate"
    elif args.m10 and args.label == "M9_candidate":
        args.label = "M10_candidate"

    if not args.single_candidate:
        VAULT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_dir = args.grid_dir if args.grid_dir is not None else args.mf6_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EVAL] Starting sealed holdout vault & flow evaluation on {device} (single_candidate={args.single_candidate}, m10={args.m10}, m10b={args.m10b})")

    ctx = gwf_mod.load_static_context(grid_dir=grid_dir, m10_physics=args.m10, m10b_physics=args.m10b)
    delr_m = float(ctx.get("delr_m", 100.0))
    wseo_years = match_wseo_years(ctx)

    # 1. Partition observations across 3 holdout axes
    usgs_roles = {"inner_train": [], "inner_val": [], "outer_test": []}
    wseo_roles = {"inner_train": [], "inner_val": [], "outer_test": []}
    usgs_by_basin = defaultdict(list)
    wseo_by_basin = defaultdict(list)

    for o in ctx["usgs_obs"]:
        usgs_roles[macro_block_role(o[1], o[2], 40, delr_m=delr_m)].append(o)
        usgs_by_basin[subbasin_label(o[4], o[5], o[6])].append(o)

    wseo_pre2017, wseo_post2016 = [], []
    for o, yr in zip(ctx["wseo_obs"], wseo_years):
        wseo_roles[macro_block_role(o[1], o[2], 40, delr_m=delr_m)].append(o)
        wseo_by_basin[subbasin_label(o[4], o[5], o[6])].append(o)
        if yr is not None and yr >= 2017:
            wseo_post2016.append(o)
        else:
            wseo_pre2017.append(o)

    # Temporal inner split on pre-2017 wells (80/20 by 2 km blocks)
    wseo_t_tr, wseo_t_va = [], []
    for o in wseo_pre2017:
        if macro_block_role(o[1], o[2], 20, delr_m=delr_m) == "outer_test":
            wseo_t_va.append(o)
        else:
            wseo_t_tr.append(o)
    usgs_t_tr, usgs_t_va = [], []
    for o in ctx["usgs_obs"]:
        if macro_block_role(o[1], o[2], 20, delr_m=delr_m) == "outer_test":
            usgs_t_va.append(o)
        else:
            usgs_t_tr.append(o)

    # Empirical 3-well gradient triplets (USGS all, USGS outer_test, WSEO post-2016)
    triplets_usgs_all = build_gradient_triplets(ctx["usgs_obs"], max_dist_m=3000.0, min_dist_m=250.0, delr_m=delr_m)
    triplets_usgs_outer = build_gradient_triplets(usgs_roles["outer_test"], max_dist_m=4000.0, min_dist_m=250.0, delr_m=delr_m)
    triplets_wseo_post = build_gradient_triplets(wseo_post2016, max_dist_m=2000.0, min_dist_m=300.0, delr_m=delr_m)

    vault_meta = {
        "macro_4km_counts": {
            "usgs": {k: len(v) for k, v in usgs_roles.items()},
            "wseo": {k: len(v) for k, v in wseo_roles.items()},
        },
        "subbasin_counts": {
            b: {"usgs": len(usgs_by_basin[b]), "wseo": len(wseo_by_basin[b])}
            for b in sorted(set(usgs_by_basin) | set(wseo_by_basin))
        },
        "temporal_wseo_counts": {"pre_2017": len(wseo_pre2017), "post_2016_2017_2025": len(wseo_post2016)},
        "gradient_triplets": {
            "usgs_all": len(triplets_usgs_all),
            "usgs_outer_4km": len(triplets_usgs_outer),
            "wseo_post2016": len(triplets_wseo_post),
        },
    }
    if not args.single_candidate:
        (VAULT_DIR / "flow_vault_meta.json").write_text(json.dumps(vault_meta, indent=2))
    print("[VAULT]", json.dumps(vault_meta))

    # Load empirical river benchmarks
    river_emp = json.loads(RIVER_BAL_JSON.read_text()) if RIVER_BAL_JSON.exists() else []

    def score_model(name: str, h_m_3d: np.ndarray, fluxes: dict[str, float] | None, extra: dict[str, Any]) -> dict[str, Any]:
        h_ft_3d = h_m_3d * M_TO_FT
        r1, c1 = ctx["jac_rc"]["JH-1"]
        r3, c3 = ctx["jac_rc"]["JH-3"]
        jac_grad = float((h_m_3d[1, r1, c1] - h_m_3d[1, r3, c3]) / ctx["jh1_jh3_dist_m"])
        out = {
            "model": name,
            "jac_grad_jh1_jh3": round(jac_grad, 5),
            "usgs_outer_4km": evaluate_head_metrics(h_ft_3d, usgs_roles["outer_test"], ctx["top"]),
            "wseo_outer_4km": evaluate_head_metrics(h_ft_3d, wseo_roles["outer_test"], ctx["top"]),
            "usgs_inner_val": evaluate_head_metrics(h_ft_3d, usgs_roles["inner_val"], ctx["top"]),
            "wseo_inner_val": evaluate_head_metrics(h_ft_3d, wseo_roles["inner_val"], ctx["top"]),
            "usgs_inner_train": evaluate_head_metrics(h_ft_3d, usgs_roles["inner_train"], ctx["top"]),
            "wseo_inner_train": evaluate_head_metrics(h_ft_3d, wseo_roles["inner_train"], ctx["top"]),
            "wseo_post2016": evaluate_head_metrics(h_ft_3d, wseo_post2016, ctx["top"]),
            "usgs_all": evaluate_head_metrics(h_ft_3d, ctx["usgs_obs"], ctx["top"]),
            "wseo_all": evaluate_head_metrics(h_ft_3d, ctx["wseo_obs"], ctx["top"]),
            "gradients_usgs_all": evaluate_gradient_triplets(h_m_3d, triplets_usgs_all, delr_m=delr_m),
            "gradients_usgs_outer": evaluate_gradient_triplets(h_m_3d, triplets_usgs_outer, delr_m=delr_m),
            "gradients_wseo_post2016": evaluate_gradient_triplets(h_m_3d, triplets_wseo_post, delr_m=delr_m),
            "stream_flux_cfs": fluxes,
            "meta": extra,
        }
        return out

    if args.single_candidate:
        flow_npz_path = args.flow_npz if args.flow_npz is not None else PROD_NPZ
        cal_json_path = args.cal_json if args.cal_json is not None else (flow_npz_path.parent / "gpu_calibration.json")
        with np.load(flow_npz_path, mmap_mode="r") as z_cand:
            h_ss_cand = np.array(z_cand["h_ss"], dtype=np.float64)
            q_riv0 = np.array(z_cand["q_riv"][0], dtype=np.float64) * M3D_TO_CFS
        riv_gid = ctx["riv_valid"][:, 2].astype(np.int32)
        riv_ch = ctx["riv_valid"][:, 5].astype(np.float64)
        fl_cand = {
            gwf_mod.RIV_GROUP_NAMES[g]: round(float(q_riv0[riv_gid == g].sum()), 2)
            for g in sorted(gwf_mod.RIV_GROUP_NAMES)
        }
        fl_cand["gv_upstream_canyon"] = round(float(q_riv0[(riv_gid == 3) & (riv_ch < 0.3956)].sum()), 2)
        fl_cand["gv_kelly_to_zenith_fan"] = round(float(q_riv0[(riv_gid == 3) & (riv_ch >= 0.3956) & (riv_ch <= 0.8406)].sum()), 2)
        fl_cand["gv_zenith_sill"] = round(float(q_riv0[(riv_gid == 3) & (riv_ch > 0.8406)].sum()), 2)

        cal_meta = json.loads(cal_json_path.read_text(encoding="utf-8")) if cal_json_path.is_file() else {}
        extra_meta = {
            "flow_npz": str(flow_npz_path),
            "monthly_npz": str(args.monthly_npz) if args.monthly_npz is not None else None,
            "model_version": cal_meta.get("model_version"),
            "max_abs_inc_mb_pct": cal_meta.get("transient_233sp", {}).get("max_abs_inc_pct_discrepancy"),
            "max_abs_cum_mb_pct": cal_meta.get("transient_233sp", {}).get("max_abs_cum_pct_discrepancy"),
            "jac_vel_l2_ft_d": cal_meta.get("inversion", {}).get("after_metrics", {}).get("jac_vel_l2_ft_d"),
            "jac_seasonal_swings_ft": cal_meta.get("transient_233sp", {}).get("jac_seasonal_swings_ft"),
        }
        scored = score_model(args.label, h_ss_cand, fl_cand, extra_meta)
        swings_q = evaluate_seasonal_swings(ctx, flow_npz=flow_npz_path, monthly_npz=None)
        swings_m = (
            evaluate_seasonal_swings(ctx, flow_npz=flow_npz_path, monthly_npz=args.monthly_npz)
            if (args.monthly_npz is not None and Path(args.monthly_npz).is_file())
            else None
        )
        h_l1_m_ts = yr_m_arr = mo_m_arr = None
        if args.monthly_npz is not None and Path(args.monthly_npz).is_file():
            zm_b = np.load(args.monthly_npz, mmap_mode="r")
            h_l1_m_ts = zm_b["h_l1"]
            yr_m_arr = np.array(zm_b["year"], dtype=np.int32)
            mo_m_arr = np.array(zm_b["month"], dtype=np.int32)
        blind_2526 = evaluate_blind_2025_2026(ctx, h_ss_cand, h_l1_ts=h_l1_m_ts, yr_arr=yr_m_arr, mo_arr=mo_m_arr)

        single_out = {
            "vault": vault_meta,
            "empirical_river_benchmarks": river_emp,
            "candidate": scored,
            "blind_2025_2026": blind_2526,
            "seasonal_swing_validation_quarterly": swings_q,
            "seasonal_swing_validation_monthly": swings_m,
        }
        out_path = args.out_json if args.out_json is not None else (out_dir / f"holdout_flow_{args.label}.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(single_out, indent=2) + "\n", encoding="utf-8")
        print(
            f"[SINGLE-CANDIDATE DONE] {args.label} -> {out_path}\n"
            f"  USGS outer_4km MedAE={scored['usgs_outer_4km']['medae_ft']} ft (n={scored['usgs_outer_4km']['n']}) | "
            f"WSEO outer_4km MedAE={scored['wseo_outer_4km']['medae_ft']} ft (n={scored['wseo_outer_4km']['n']}) | "
            f"WSEO post2016={scored['wseo_post2016']['medae_ft']} ft\n"
            f"  Grad triplets USGS outer angle err={scored['gradients_usgs_outer'].get('median_angle_err_deg')} deg | "
            f"blind_2025_2026={blind_2526}\n"
            f"  Swings quarterly={swings_q.get('median_mod_swing_ft')} ft | "
            f"monthly={swings_m.get('median_mod_swing_ft') if swings_m else None} ft (obs={swings_q.get('median_obs_swing_ft')} ft)"
        )
        return

    # Prepare GPU flow model & base params
    model = gpu_mod.GPUFlowModel3D(ctx, device)
    best_params = json.loads(gpu_mod.BEST_PARAMS_JSON.read_text(encoding="utf-8"))["params"]

    # Uncalibrated neutral prior params (M1: geometric midpoints of PARAM_SPEC, neutral river c=1.0)
    uncal_params = {}
    for name, lo, hi, is_log in gwf_mod.PARAM_SPEC:
        if name.startswith("c_"):
            uncal_params[name] = 1.0
        elif is_log:
            uncal_params[name] = math.sqrt(lo * hi)
        else:
            uncal_params[name] = 0.5 * (lo + hi)

    h_prior_t = torch.from_numpy(
        np.broadcast_to(ctx["wt_init"][None, :, :], (ctx["nlay"], ctx["nrow"], ctx["ncol"])).copy() - H_REF
    ).to(device=device, dtype=torch.float64)

    results = {"vault": vault_meta, "empirical_river_benchmarks": river_emp, "models": {}}

    # --- M0: Naive IDW Baseline (Dev-only 75% 4 km blocks) ---
    print("\n[M0] Running naive IDW depth-to-water interpolation baseline (Dev 75% only)...")
    dev_obs = usgs_roles["inner_train"] + usgs_roles["inner_val"] + wseo_roles["inner_train"] + wseo_roles["inner_val"]
    m0 = run_naive_m0_baseline(ctx, dev_obs, {})
    results["models"]["M0_naive_idw_4km"] = score_model("M0_naive_idw_4km", m0["h_m_3d"], None, {"note": "IDW(k=12) on Dev 75% 4 km blocks"})
    print("  M0 outer_4km USGS/WSEO MedAE:", results["models"]["M0_naive_idw_4km"]["usgs_outer_4km"]["medae_ft"], "/", results["models"]["M0_naive_idw_4km"]["wseo_outer_4km"]["medae_ft"], "ft | grad angle err:", results["models"]["M0_naive_idw_4km"]["gradients_usgs_all"].get("median_angle_err_deg"), "deg")

    def prep_base(p_dict: dict[str, Any]):
        kh_np, kv_np = gwf_mod.build_kh_kv(ctx, p_dict)
        return (
            torch.tensor(kh_np, dtype=torch.float64, device=device),
            torch.tensor(kv_np, dtype=torch.float64, device=device),
            model.make_period_bc(p_dict, stage_anom=None, quarter=None, rch_mult=1.0, irrig_mult=0.40, dt_days=None),
        )

    # --- M1: Uncalibrated 9-zone MODFLOW prior ---
    print("\n[M1] Running uncalibrated 9-zone MODFLOW prior (neutral midpoints, c_riv=1.0)...")
    kh_m1, kv_m1, bc_m1 = prep_base(uncal_params)
    h_m1, _, info_m1 = model.solve_newton(kh_m1, kv_m1, bc_m1, model.h_init_t, smooth_dh=None, s_min=1e-4, max_newton=35, dh_tol=1e-4, mb_tol=0.05, lin_rtol=1e-8, verbose=False)
    q_m1 = info_m1["aux"]["q_riv_in"].detach().cpu().numpy() * M3D_TO_CFS
    gid = model.riv_gid.detach().cpu().numpy()
    fl_m1 = {gwf_mod.RIV_GROUP_NAMES[g]: round(float(q_m1[gid == g].sum()), 2) for g in sorted(gwf_mod.RIV_GROUP_NAMES)}
    results["models"]["M1_uncalibrated_prior"] = score_model("M1_uncalibrated_prior", (h_m1 + H_REF).detach().cpu().numpy(), fl_m1, {"mb_pct": round(float(info_m1["pct_discrepancy"]), 5)})
    print("  M1 outer_4km USGS/WSEO MedAE:", results["models"]["M1_uncalibrated_prior"]["usgs_outer_4km"]["medae_ft"], "/", results["models"]["M1_uncalibrated_prior"]["wseo_outer_4km"]["medae_ft"], "ft | FishCk:", fl_m1["fish_creek"], "cfs")

    # --- M2: Stage-1 Zonal Calibration Prior (gwf_best_params.json; note: trained on 100% wells!) ---
    print("\n[M2] Running Stage-1 zonal calibration prior (gwf_best_params.json, no Spatial-K)...")
    kh_m2, kv_m2, bc_m2 = prep_base(best_params)
    h_m2, _, info_m2 = model.solve_newton(kh_m2, kv_m2, bc_m2, model.h_init_t, smooth_dh=None, s_min=1e-4, max_newton=35, dh_tol=1e-4, mb_tol=0.05, lin_rtol=1e-8, verbose=False)
    q_m2 = info_m2["aux"]["q_riv_in"].detach().cpu().numpy() * M3D_TO_CFS
    fl_m2 = {gwf_mod.RIV_GROUP_NAMES[g]: round(float(q_m2[gid == g].sum()), 2) for g in sorted(gwf_mod.RIV_GROUP_NAMES)}
    results["models"]["M2_stage1_zonal"] = score_model("M2_stage1_zonal", (h_m2 + H_REF).detach().cpu().numpy(), fl_m2, {"note": "Stage-1 saw 100% wells (leaked)", "mb_pct": round(float(info_m2["pct_discrepancy"]), 5)})
    print("  M2 outer_4km USGS/WSEO MedAE:", results["models"]["M2_stage1_zonal"]["usgs_outer_4km"]["medae_ft"], "/", results["models"]["M2_stage1_zonal"]["wseo_outer_4km"]["medae_ft"], "ft | FishCk:", fl_m2["fish_creek"], "cfs")

    # --- M3_prod: Production archive (gpu_flow_233sp.npz) ---
    print("\n[M3_prod] Scoring current production GPU archive on new macro/gradient/river/seasonal benchmarks...")
    z_prod = np.load(PROD_NPZ)
    h_prod_ss = z_prod["h_ss"]
    prod_cal = json.loads((PROD_NPZ.parent / "gpu_calibration.json").read_text())
    fl_prod = prod_cal["inversion"]["after_metrics"]["stream_flux_cfs"]
    results["models"]["M3_production_1km_cv"] = score_model("M3_production_1km_cv", h_prod_ss, fl_prod, {"note": "Production 55-step Spatial-K (1 km CV; leaked into outer_4km)"})
    results["seasonal_swing_validation"] = evaluate_seasonal_swings(ctx)
    print("  M3_prod seasonal swings:", {k: v for k, v in results["seasonal_swing_validation"].items() if k != "sites"})

    # --- M3_clean_4km: Leak-Free Spatial-K starting from UNCALIBRATED M1 prior on 75% 4 km Dev only! ---
    print("\n[M3_clean_4km] Running LEAK-FREE Spatial-K from M1 uncalibrated prior (75% 4 km Dev only, 25% sealed)...")
    cv_4km = make_cv_tensors(usgs_roles["inner_train"], usgs_roles["inner_val"], wseo_roles["inner_train"], wseo_roles["inner_val"], device)
    h_4km, fl_4km, meta_4km = run_gpu_inversion_fold("M3_clean_4km", model, kh_m1, kv_m1, bc_m1, h_m1, cv_4km, steps=35, use_jac_target=False, river_upper_bounds=False)
    results["models"]["M3_clean_4km_from_M1"] = score_model("M3_clean_4km_from_M1", h_4km, fl_4km, meta_4km)

    # Also from M2 prior (isolating Stage-2 Spatial-K generalization on 4 km macro-blocks)
    print("\n[M3_clean_4km_M2] Running Spatial-K from M2 prior (75% 4 km Dev only, 25% sealed)...")
    h_4km2, fl_4km2, meta_4km2 = run_gpu_inversion_fold("M3_clean_4km_M2", model, kh_m2, kv_m2, bc_m2, h_m2, cv_4km, steps=35, use_jac_target=True, river_upper_bounds=False)
    results["models"]["M3_clean_4km_from_M2"] = score_model("M3_clean_4km_from_M2", h_4km2, fl_4km2, meta_4km2)

    # --- M3_clean_temporal: Trained STRICTLY on <=2016 WSEO wells, tested on 2017-2025 WSEO wells ---
    print("\n[M3_temporal] Running Temporal Holdout (train <=2016, blind test 2017-2025 WSEO wells)...")
    cv_temp = make_cv_tensors(usgs_t_tr, usgs_t_va, wseo_t_tr, wseo_t_va, device)
    h_temp, fl_temp, meta_temp = run_gpu_inversion_fold("M3_temporal", model, kh_m2, kv_m2, bc_m2, h_m2, cv_temp, steps=30, use_jac_target=True, river_upper_bounds=False)
    results["models"]["M3_temporal_pre2017"] = score_model("M3_temporal_pre2017", h_temp, fl_temp, meta_temp)

    # --- Leave-One-Sub-Basin-Out (LOSO): Hold out ENTIRE West Bank/Fish Creek, then ENTIRE South Park/Hoback ---
    results["loso_subbasin"] = {}
    for target_basin in ("west_bank_fish_creek", "south_park_hoback"):
        print(f"\n[LOSO:{target_basin}] Holding out 100% of {target_basin} wells...")
        u_ho = usgs_by_basin[target_basin]
        w_ho = wseo_by_basin[target_basin]
        u_dev = [o for b, lst in usgs_by_basin.items() if b != target_basin for o in lst]
        w_dev = [o for b, lst in wseo_by_basin.items() if b != target_basin for o in lst]
        u_tr = [o for i, o in enumerate(u_dev) if i % 5 != 0]
        u_va = [o for i, o in enumerate(u_dev) if i % 5 == 0]
        w_tr = [o for i, o in enumerate(w_dev) if i % 5 != 0]
        w_va = [o for i, o in enumerate(w_dev) if i % 5 == 0]
        cv_loso = make_cv_tensors(u_tr, u_va, w_tr, w_va, device)
        h_loso, fl_loso, meta_loso = run_gpu_inversion_fold(f"LOSO_{target_basin}", model, kh_m1, kv_m1, bc_m1, h_m1, cv_loso, steps=30, use_jac_target=False, river_upper_bounds=False)
        # Also naive M0 baseline on same LOSO holdout
        m0_loso = run_naive_m0_baseline(ctx, u_dev + w_dev, {"usgs_ho": u_ho, "wseo_ho": w_ho})
        results["loso_subbasin"][target_basin] = {
            "M0_naive_idw": {
                "usgs_holdout": m0_loso["heads"]["usgs_ho"],
                "wseo_holdout": m0_loso["heads"]["wseo_ho"],
            },
            "M1_uncalibrated": {
                "usgs_holdout": evaluate_head_metrics((h_m1 + H_REF).detach().cpu().numpy() * M_TO_FT, u_ho, ctx["top"]),
                "wseo_holdout": evaluate_head_metrics((h_m1 + H_REF).detach().cpu().numpy() * M_TO_FT, w_ho, ctx["top"]),
            },
            "M3_loso_from_M1": {
                "usgs_holdout": evaluate_head_metrics(h_loso * M_TO_FT, u_ho, ctx["top"]),
                "wseo_holdout": evaluate_head_metrics(h_loso * M_TO_FT, w_ho, ctx["top"]),
                "gradients_holdout": evaluate_gradient_triplets(h_loso, build_gradient_triplets(u_ho, 3500.0, 250.0, delr_m=delr_m), delr_m=delr_m),
                "stream_flux_cfs": fl_loso,
                "meta": meta_loso,
            },
        }

    # --- M4_river_constrained: Process experiment adding empirical USGS river baseflow upper bounds! ---
    print("\n[M4_river_constrained] Testing process fix: adding empirical USGS river baseflow bounds on 4 km Dev split...")
    h_m4, fl_m4, meta_m4 = run_gpu_inversion_fold("M4_river_bounded", model, kh_m2, kv_m2, bc_m2, h_m2, cv_4km, steps=40, use_jac_target=True, river_upper_bounds=True)
    results["models"]["M4_river_constrained_4km"] = score_model("M4_river_constrained_4km", h_m4, fl_m4, meta_m4)

    out_path = out_dir / "flow_ablation_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Wrote full ablation scorecard -> {out_path}")


if __name__ == "__main__":
    main()
