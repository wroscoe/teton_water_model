#!/usr/bin/env python3
"""Phase B (Project #1): 64-Member Sobol GPU Flow & Transport Ensemble for Jackson Hole.

Runs on M8a (100 m 6x490x355 + PRISM 800 m SWB + Differentiable MODFLOW EVT) without
touching live promoted M7 (data/* or /hd2/cache/powjh-water-map/mf6/*).

Pipeline:
  1. Verify exact M8a baseline parity (<0.01 ft), run M8a PFAS baseline diagnostic
     comparing UNFIXED vs FIXED `is_gaining_reach` (adding 1=snake_upper, 8=spring_creek),
     and calibrate baseline PFAS mass scalar M_part_baseline on Feb 2020 JAC anchors.
  2. Generate N=64 scrambled Sobol draws (d=14, seed=20261214) spanning alluvial/drift/
     bedrock K, vertical anisotropy, JAC L1 trap, Snake/Spring & tributary streambed
     conductances, PRISM recharge, EVT scale, smooth 3D structural log-K fields, plus
     paired PFAS & Nitrate transport parameters.
  3. For each member (streaming in GPU VRAM — no 10 GB disk bloat):
     - Warm-started GPU steady-state + 4Q seasonal climatology solve (smooth_dh=None, MB<0.05%)
     - 3D GPU PFAS RWPT+IST ensemble (220k particles, 1979-2026, FIXED is_gaining_reach)
     - 3D GPU Valley Nitrate RWPT+denitrification ensemble (300k particles, 1986-2026)
  4. 50 m Discretization Cross-Check: compare M8 (50 m) - M8a (100 m) head difference
     against ensemble parametric spread by valley region.
  5. Strict Zero-Leakage Posterior Weighting & Blind Coverage Calibration:
     - Tempered GLUE weights strictly on inner_train + inner_val wells + paired-gauge
       river fluxes (NEVER outer_test), tuned via bisection to ESS in [20, 30] (target 24).
     - Estimate observation/sub-grid noise sigma_obs strictly from inner_val.
     - Test parametric-only & total-predictive 80%/90% coverage, CRPS, and weighted
       ensemble mean MedAE/RMSE blindly on sealed outer_test (n=639 WSEO, n=23 USGS).
  6. Compute posterior Water-Table & Flow-Direction Uncertainty maps, PFAS & Nitrate
     exceedance probability maps, and PII-free Optimal Next-20 Well-Testing Targets
     (PFAS, Nitrate, and Head/Flow-Direction + West Bank crossing VOI).

Outputs (strictly inside /hd2/cache/powjh-water-map/m8_ensemble/):
  - ensemble_fields.npz
  - ensemble_summary.json
  - optimal_next20_targets.json

Run with:
  /srv/work/powjh-water-map/.venv-gpu/bin/python scripts/run_gpu_ensemble.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.special import erf
from scipy.stats import norm
from scipy.stats.qmc import Sobol
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import build_gpu_flow_3d as gpu_mod  # noqa: E402
import build_mf6_gwf as gwf_mod  # noqa: E402
import eval_m8_ablation as eval_mod  # noqa: E402
import run_gpu_pfas_3d as pfas_mod  # noqa: E402

M_TO_FT = gwf_mod.M_TO_FT
FT_TO_M = gwf_mod.FT_TO_M
M3D_TO_CFS = gwf_mod.M3D_TO_CFS
H_REF = gpu_mod.H_REF

M7_BACKUP_DIR = Path("/hd2/cache/powjh-water-map/backup_m7_final")
M8A_DIR = Path("/hd2/cache/powjh-water-map/m8_runs/m8a")
M8_50M_DIR = Path("/hd2/cache/powjh-water-map/m8_runs/m8")
GRID_50M_DIR = Path("/hd2/cache/powjh-water-map/m8_runs/grid_50m")
OUT_DIR = Path("/hd2/cache/powjh-water-map/m8_ensemble")
WELLS_GEOJSON = ROOT_DIR / "data" / "wells.geojson"
SEPTIC_GEOJSON = ROOT_DIR / "data" / "septic_systems.geojson"
STORY_JSON = ROOT_DIR / "data" / "pfas_airport_story.json"
SOURCES_CAT_JSON = Path("/hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json")
SCORECARD_JSON = OUT_DIR / "m8_ablation_scorecard.json"

FORBIDDEN_PII_TOKENS = ("FirstName", "LastName", "Company", "CreatedBy", "FacilityName")

# 50 m PFAS sub-grid (matches run_gpu_pfas_3d.py)
X_MIN_50 = pfas_mod.X_MIN_50
X_MAX_50 = pfas_mod.X_MAX_50
Y_MIN_50 = pfas_mod.Y_MIN_50
Y_MAX_50 = pfas_mod.Y_MAX_50
DX_50 = pfas_mod.DX_50
NX_50 = pfas_mod.NX_50
NY_50 = pfas_mod.NY_50


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def assert_no_pii_text(text: str, label: str) -> None:
    for tok in FORBIDDEN_PII_TOKENS:
        if tok in text:
            raise AssertionError(f"PII token {tok!r} detected in {label}!")


def sanitize_road_corridor(addr: str | None) -> str:
    """Extract road corridor name ONLY — strip all house numbers and unit identifiers."""
    if not addr:
        return "Unpaved / Rural Corridor"
    s = str(addr).strip()
    s = re.sub(r"^\s*Near\s+", "", s, flags=re.IGNORECASE)
    # Strip leading numeric street address (e.g., '3655 ', '4405-A ', '120 ')
    s = re.sub(r"^\s*\d+[A-Za-z0-9\-/]*\s+", "", s)
    # Strip any trailing unit/apt numbers
    s = re.sub(r"\b(?:Unit|Apt|Lot|Ste|Suite|#)\s*[A-Za-z0-9\-]+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" ,")
    return s if s else "Rural Corridor"


def binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-9, 1.0 - 1e-9)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def weighted_quantile_2d(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Compute weighted quantile q in [0,1] along axis=0 of values (M, ...) with weights (M,)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    orig_shape = values.shape[1:]
    flat = values.reshape(values.shape[0], -1)  # (M, N)
    M, N = flat.shape
    out = np.empty(N, dtype=np.float32)
    # Process in chunks to keep memory modest
    chunk = 50_000
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        blk = flat[:, s:e]
        order = np.argsort(blk, axis=0)
        sorted_v = np.take_along_axis(blk, order, axis=0)
        sorted_w = w[order]
        cdf = np.cumsum(sorted_w, axis=0) - 0.5 * sorted_w
        # Linear interpolation at quantile q
        idx_hi = np.clip(np.argmax(cdf >= q, axis=0), 0, M - 1)
        idx_lo = np.maximum(idx_hi - 1, 0)
        cols = np.arange(e - s)
        c_lo = cdf[idx_lo, cols]
        c_hi = cdf[idx_hi, cols]
        v_lo = sorted_v[idx_lo, cols]
        v_hi = sorted_v[idx_hi, cols]
        frac = np.where(c_hi > c_lo + 1e-12, np.clip((q - c_lo) / np.maximum(c_hi - c_lo, 1e-12), 0.0, 1.0), 0.0)
        out[s:e] = (v_lo + frac * (v_hi - v_lo)).astype(np.float32)
    return out.reshape(orig_shape)


def weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    return float(weighted_quantile_2d(np.asarray(values, dtype=np.float64)[:, None], weights, q)[0])


def gaussian_mixture_quantiles(
    means: np.ndarray,  # (M, N)
    weights: np.ndarray,  # (M,)
    sigma_obs: np.ndarray | float,  # scalar or (N,)
    qs: list[float],
) -> dict[float, np.ndarray]:
    """Invert Gaussian mixture CDF F_j(y) = sum_i w_i Phi((y - mu_{i,j})/sigma_j) = q."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mu = np.asarray(means, dtype=np.float64)
    M, N = mu.shape
    sig = np.broadcast_to(np.asarray(sigma_obs, dtype=np.float64), (N,)).copy()
    sig = np.maximum(sig, 1e-6)
    lo0 = mu.min(axis=0) - 4.5 * sig
    hi0 = mu.max(axis=0) + 4.5 * sig
    inv_s2 = 1.0 / (math.sqrt(2.0) * sig[None, :])

    out: dict[float, np.ndarray] = {}
    for q in qs:
        lo = lo0.copy()
        hi = hi0.copy()
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            z = (mid[None, :] - mu) * inv_s2
            cdf = np.tensordot(w, 0.5 * (1.0 + erf(z)), axes=(0, 0))
            too_low = cdf < q
            lo = np.where(too_low, mid, lo)
            hi = np.where(too_low, hi, mid)
        out[q] = 0.5 * (lo + hi)
    return out


def gaussian_mixture_crps(
    y_obs: np.ndarray,  # (N,)
    means: np.ndarray,  # (M, N)
    weights: np.ndarray,  # (M,)
    sigma_obs: np.ndarray | float,
) -> np.ndarray:
    """Exact closed-form CRPS for a weighted Gaussian mixture (Grimit et al. 2006)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mu = np.asarray(means, dtype=np.float64)  # (M, N)
    y = np.asarray(y_obs, dtype=np.float64)   # (N,)
    M, N = mu.shape
    sig = np.broadcast_to(np.asarray(sigma_obs, dtype=np.float64), (N,)).copy()
    sig = np.maximum(sig, 1e-6)

    def _A(d: np.ndarray, s: np.ndarray) -> np.ndarray:
        z = d / s
        phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
        return d * (2.0 * Phi - 1.0) + 2.0 * s * phi

    # Term 1: sum_i w_i A(y - mu_i, sig)
    t1 = np.tensordot(w, _A(y[None, :] - mu, sig[None, :]), axes=(0, 0))
    # Term 2: 0.5 * sum_i sum_j w_i w_j A(mu_i - mu_j, sqrt(2)*sig)
    s2 = math.sqrt(2.0) * sig
    t2 = np.zeros(N, dtype=np.float64)
    for i in range(M):
        if w[i] < 1e-12:
            continue
        diff = mu[i : i + 1, :] - mu  # (M, N)
        t2 += w[i] * np.tensordot(w, _A(diff, s2[None, :]), axes=(0, 0))
    return t1 - 0.5 * t2


# =============================================================================
# 1. Sobol Parameter Design (N = 64, d = 14, seed = 20261214)
# =============================================================================

def generate_sobol_ensemble_params(
    base_params: dict[str, float],
    n_members: int = 64,
    seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Generate balanced scrambled Sobol ensemble draws per Phase B spec."""
    m_pow = int(round(math.log2(n_members)))
    assert (1 << m_pow) == n_members, "n_members must be a power of 2 for Sobol balance"
    sobol = Sobol(d=14, scramble=True, seed=seed)
    U = np.clip(sobol.random_base2(m=m_pow), 1e-4, 1.0 - 1e-4)

    draws: list[dict[str, Any]] = []
    for i in range(n_members):
        u = U[i]
        d_alluv = float(np.clip(norm.ppf(u[0]) * 0.22, -0.65, 0.65))
        d_drift = float(np.clip(norm.ppf(u[1]) * 0.35, -1.00, 1.00))
        d_bed = float(np.clip(norm.ppf(u[2]) * 0.45, -1.20, 1.20))
        log10_kh_kv = math.log10(4.0) + float(u[3]) * (math.log10(25.0) - math.log10(4.0))
        log10_k7_l1 = math.log10(0.06) + float(u[4]) * (math.log10(0.60) - math.log10(0.06))
        log10_c_snk = math.log10(0.45) + float(u[5]) * (math.log10(2.20) - math.log10(0.45))
        log10_c_trb = math.log10(0.50) + float(u[6]) * (math.log10(2.00) - math.log10(0.50))
        rch_prism_mult = float(np.clip(1.0 + norm.ppf(u[7]) * 0.18, 0.65, 1.45))
        evt_scale_mult = float(0.55 + u[8] * (1.60 - 0.55))
        struct_rho_v = float(0.50 + 0.35 * u[9])  # vertical correlation of 3D structural log-K field
        pfas_source_mult = float(np.clip(math.exp(norm.ppf(u[10]) * 0.35), 0.45, 2.20))
        pfas_awi_ret = float(0.04 + u[11] * (0.22 - 0.04))
        septic_n_load_mult = float(np.clip(1.0 + norm.ppf(u[12]) * 0.25, 0.55, 1.55))
        denit_k_mult = float(np.clip(math.exp(norm.ppf(u[13]) * 0.40), 0.35, 2.80))

        p = dict(base_params)
        m_alluv = 10.0 ** d_alluv
        m_drift = 10.0 ** d_drift
        m_bed = 10.0 ** d_bed
        m_snk = 10.0 ** log10_c_snk
        m_trb = 10.0 ** log10_c_trb

        for k in ("k1", "k2", "k3", "k7", "k8"):
            p[k] = float(base_params[k]) * m_alluv
        p["k4"] = float(base_params["k4"]) * m_drift
        p["k5"] = float(base_params["k5"]) * m_bed
        p["k6"] = float(base_params["k6"]) * m_bed
        p["k9"] = min(float(base_params["k9"]) * m_bed, 1.0)  # Strict Bedrock Butte cap <= 1.0 m/d
        p["kh_kv"] = 10.0 ** log10_kh_kv
        p["k7_l1_mult"] = 10.0 ** log10_k7_l1

        for k in ("c_snake_upper", "c_snake_lower", "c_spring_creek"):
            p[k] = float(base_params[k]) * m_snk
        for k in ("c_gros_ventre", "c_fish_creek", "c_flat_creek", "c_flat_creek_upper", "c_hoback", "c_mountain_tribs"):
            p[k] = float(base_params[k]) * m_trb

        p["rch_scale"] = rch_prism_mult
        p["evt_scale"] = evt_scale_mult
        p["d_ext_scale"] = evt_scale_mult

        draws.append({
            "member_id": i,
            "flow_params": p,
            "sobol_meta": {
                "log10_k_alluv_mult": round(d_alluv, 4),
                "log10_k_drift_mult": round(d_drift, 4),
                "log10_k_bedrock_mult": round(d_bed, 4),
                "kh_kv": round(p["kh_kv"], 3),
                "k7_l1_mult": round(p["k7_l1_mult"], 4),
                "c_snake_spring_mult": round(m_snk, 4),
                "c_tribs_mult": round(m_trb, 4),
                "rch_prism_mult": round(rch_prism_mult, 4),
                "evt_scale_mult": round(evt_scale_mult, 4),
                "struct_rho_v": round(struct_rho_v, 4),
                "pfas_source_mult": round(pfas_source_mult, 4),
                "pfas_awi_ret": round(pfas_awi_ret, 4),
                "septic_n_load_mult": round(septic_n_load_mult, 4),
                "denit_k_mult": round(denit_k_mult, 4),
            },
        })
    return draws


def sample_structural_delta_log_k(
    member_id: int,
    rho_v: float,
    m_free: torch.Tensor,
    nlay: int,
    nrow: int,
    ncol: int,
    device: torch.device,
    sigma_k: float = 0.25,
    base_seed: int = 20261214,
) -> torch.Tensor:
    """Zero-mean smooth 2D/3D random Gaussian field on (nlay, 123, 89), smoothed 2x with 3x3 Gaussian."""
    rng = np.random.default_rng(base_seed + 1000 + member_id)
    z2d = rng.standard_normal((1, 123, 89))
    z3d = rng.standard_normal((nlay, 123, 89))
    zc = rho_v * z2d + math.sqrt(max(1.0 - rho_v * rho_v, 0.0)) * z3d
    u_t = torch.tensor(zc, dtype=torch.float64, device=device)
    u_t = gpu_mod.gaussian_smooth_3x3(gpu_mod.gaussian_smooth_3x3(u_t))
    up = F.interpolate(u_t.unsqueeze(0), size=(nrow, ncol), mode="bilinear", align_corners=False).squeeze(0)
    mask = m_free > 0.5
    vals = up[mask]
    mean_v = vals.mean()
    std_v = vals.std().clamp(min=1e-6)
    dk = ((up - mean_v) / std_v) * sigma_k
    return dk * m_free


# =============================================================================
# 2. Fast GPU Flow Solver Helper (SS + 4Q Climatology)
# =============================================================================

def build_climatology_4q(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    hist_qs = [q for q in ctx["forcing"]["quarters"] if int(q["year"]) <= 2025]
    gage_keys = list(hist_qs[0]["stage_anom_m"].keys())
    clim_ndays = [90.25, 91.0, 92.0, 92.0]
    out = []
    for qq in (1, 2, 3, 4):
        sub_q = [q for q in hist_qs if int(q["quarter"]) == qq]
        out.append({
            "quarter": qq,
            "ndays": clim_ndays[qq - 1],
            "stage_anom_m": {gk: float(np.mean([float(q["stage_anom_m"][gk]) for q in sub_q])) for gk in gage_keys},
            "rch_mult": float(np.mean([float(q["rch_mult"]) for q in sub_q])),
            "irrig_mult": float(np.mean([float(q["irrig_mult"]) for q in sub_q])),
        })
    return out


@torch.no_grad()
def solve_newton_clean(
    model: gpu_mod.GPUFlowModel3D,
    kh: torch.Tensor,
    kv: torch.Tensor,
    bc: gpu_mod.PeriodBC,
    h_init_t: torch.Tensor,
    smooth_dh: float | None = None,
    s_min: float = 1e-4,
    max_newton: int = 16,
    dh_tol: float = 2e-3,
    mb_tol: float = 0.04,
    lin_rtol: float = 1e-7,
    lin_max_iter: int = 80,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact Newton-BiCGSTAB-GMG solver with 99.996% cell-convergence early exit (smooth_dh=None)."""
    h_t = (h_init_t * model.act_f).clone()
    max_dh = 1e9
    n_big = 999999
    converged = False
    it = 0
    for it in range(1, max_newton + 1):
        F_res, J, aux = model._compute_fluxes_and_residual(
            h_t, kh, kv, bc, smooth_dh=smooth_dh, s_min=s_min, build_jacobian=True
        )
        assert J is not None
        res_l2 = float(torch.linalg.vector_norm(F_res).item())
        pct_mb, tin, tout = model.compute_mass_balance_pct(aux, bc)
        res_ok_strict = res_l2 < 5e-2 * max(1.0, math.sqrt(tin))
        res_ok_bulk = res_l2 < 0.25 * max(1.0, math.sqrt(tin))
        if it > 1 and abs(pct_mb) < mb_tol and (
            (max_dh < dh_tol and res_ok_strict)
            or (it >= 4 and abs(pct_mb) < 0.015 and n_big <= 40 and res_ok_bulk)
        ):
            converged = True
            break
        if res_l2 < 1e-6:
            converged = True
            break
        model.gmg.setup(J)
        cur_rtol = lin_rtol if res_l2 < 1e3 else (min(1e-5, max(lin_rtol, 1e-5)) if res_l2 < 1e5 else 1e-4)
        dh, _, _ = gpu_mod.solve_bicgstab_gmg(J, -F_res, model.gmg, rtol=cur_rtol, max_iter=lin_max_iter)
        raw_max = float(dh.abs().max().item())
        alpha = 1.0
        best_h, best_r = h_t, res_l2
        acc = False
        for _ in range(6):
            h_try = (h_t + alpha * dh) * model.act_f
            F_try, _, _ = model._compute_fluxes_and_residual(
                h_try, kh, kv, bc, smooth_dh=smooth_dh, s_min=s_min, build_jacobian=False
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
            h_t = best_h if best_r < res_l2 else (h_t + 0.5 * dh) * model.act_f
            max_dh = alpha * raw_max
            n_big = int(((alpha * dh).abs() > dh_tol).sum().item())

    F_res, _, aux = model._compute_fluxes_and_residual(
        h_t, kh, kv, bc, smooth_dh=smooth_dh, s_min=s_min, build_jacobian=False
    )
    pct_mb, tin, tout = model.compute_mass_balance_pct(aux, bc)
    return h_t, {
        "converged": converged or (abs(pct_mb) < mb_tol),
        "newton_iters": it,
        "pct_discrepancy": pct_mb,
        "aux": aux,
    }


def solve_member_ss_and_4q(
    model: gpu_mod.GPUFlowModel3D,
    ctx: dict[str, Any],
    params: dict[str, float],
    dlk_total: torch.Tensor,
    h_warm_t: torch.Tensor,
    clim_4q: list[dict[str, Any]],
) -> dict[str, Any]:
    """Solve SS + 4Q seasonal climatology with smooth_dh=None and strict MB < 0.05% check."""
    device = model.device
    kh_np, kv_np = gwf_mod.build_kh_kv(ctx, params)
    exp_dk = torch.exp(dlk_total)
    kh = torch.tensor(kh_np, dtype=torch.float64, device=device) * exp_dk
    kv = torch.tensor(kv_np, dtype=torch.float64, device=device) * exp_dk

    bc_ss = model.make_period_bc(params, stage_anom=None, quarter=None, rch_mult=1.0, irrig_mult=0.40, dt_days=None)
    h_ss_t, info_ss = solve_newton_clean(
        model, kh, kv, bc_ss, h_warm_t,
        smooth_dh=None, s_min=1e-4, max_newton=16, dh_tol=1e-3, mb_tol=0.04, lin_rtol=1e-7, lin_max_iter=80,
    )
    if abs(info_ss["pct_discrepancy"]) >= 0.045:
        h_sm, _ = solve_newton_clean(
            model, kh, kv, bc_ss, h_ss_t,
            smooth_dh=0.01, s_min=1e-4, max_newton=8, dh_tol=3e-3, mb_tol=0.04, lin_rtol=1e-7, lin_max_iter=80,
        )
        h_ss_t, info_ss = solve_newton_clean(
            model, kh, kv, bc_ss, h_sm,
            smooth_dh=None, s_min=1e-4, max_newton=14, dh_tol=1e-3, mb_tol=0.04, lin_rtol=1e-8, lin_max_iter=90,
        )

    qx_ss, qy_ss, qz_ss = model.compute_spdis(h_ss_t, info_ss["aux"])
    q_riv_ss = info_ss["aux"]["q_riv_in"]
    q_evt_ss = info_ss["aux"]["q_evt_in"]
    q_drn_ss = info_ss["aux"]["q_drn_in"]
    q_ghb_ss = info_ss["aux"]["q_ghb_in"]

    # 4Q Seasonal Climatology (Q1..Q4)
    nlay, nrow, ncol = model.nlay, model.nrow, model.ncol
    qx_4q = torch.empty((4, nlay, nrow, ncol), dtype=torch.float32, device=device)
    qy_4q = torch.empty((4, nlay, nrow, ncol), dtype=torch.float32, device=device)
    qz_4q = torch.empty((4, nlay, nrow, ncol), dtype=torch.float32, device=device)
    h_l1_4q = torch.empty((4, nrow, ncol), dtype=torch.float32, device=device)
    sat_l1_4q = torch.empty((4, nrow, ncol), dtype=torch.float32, device=device)
    q_riv_4q = torch.empty((4, model.n_riv), dtype=torch.float32, device=device)

    h_prev = h_ss_t.clone()
    s_prev = info_ss["aux"]["s"].clone()
    mb_4q: list[float] = []
    conv_4q: list[bool] = []
    evt_4q_cfs: list[float] = []

    for qi, cq in enumerate(clim_4q):
        bc_q = model.make_period_bc(
            params,
            stage_anom=cq["stage_anom_m"],
            quarter=int(cq["quarter"]),
            rch_mult=float(cq["rch_mult"]),
            irrig_mult=float(cq["irrig_mult"]),
            dt_days=float(cq["ndays"]),
            h_old_t=h_prev,
            s_old=s_prev,
        )
        h_q, info_q = solve_newton_clean(
            model, kh, kv, bc_q, h_prev,
            smooth_dh=None, s_min=1e-4, max_newton=12, dh_tol=2e-3, mb_tol=0.04, lin_rtol=1e-7, lin_max_iter=80,
        )
        if abs(info_q["pct_discrepancy"]) >= 0.045:
            # 2-substep smooth->hard continuation for stiff spring snowmelt (Q2)
            hp, sp = h_prev.clone(), s_prev.clone()
            for _ in range(2):
                bc_s = model.make_period_bc(
                    params,
                    stage_anom=cq["stage_anom_m"],
                    quarter=int(cq["quarter"]),
                    rch_mult=float(cq["rch_mult"]),
                    irrig_mult=float(cq["irrig_mult"]),
                    dt_days=float(cq["ndays"]) / 2.0,
                    h_old_t=hp,
                    s_old=sp,
                )
                h_sm, _ = solve_newton_clean(
                    model, kh, kv, bc_s, hp,
                    smooth_dh=0.01, s_min=1e-4, max_newton=7, dh_tol=5e-3, mb_tol=0.04, lin_rtol=1e-7, lin_max_iter=80,
                )
                hp, info_q = solve_newton_clean(
                    model, kh, kv, bc_s, h_sm,
                    smooth_dh=None, s_min=1e-4, max_newton=10, dh_tol=2e-3, mb_tol=0.04, lin_rtol=1e-8, lin_max_iter=95,
                )
                sp = info_q["aux"]["s"]
            h_q = hp

        qx_q, qy_q, qz_q = model.compute_spdis(h_q, info_q["aux"])
        qx_4q[qi] = qx_q.to(torch.float32)
        qy_4q[qi] = qy_q.to(torch.float32)
        qz_4q[qi] = qz_q.to(torch.float32)
        h_l1_4q[qi] = (h_q[0] + H_REF).to(torch.float32)
        sat_l1_4q[qi] = info_q["aux"]["s"][0].to(torch.float32)
        q_riv_4q[qi] = info_q["aux"]["q_riv_in"].to(torch.float32)

        mb_4q.append(float(info_q["pct_discrepancy"]))
        conv_4q.append(abs(float(info_q["pct_discrepancy"])) < 0.05)
        evt_4q_cfs.append(float((-info_q["aux"]["q_evt_in"]).sum().item() * M3D_TO_CFS))
        h_prev = h_q
        s_prev = info_q["aux"]["s"]

    ss_mb = float(info_ss["pct_discrepancy"])
    all_ok = (abs(ss_mb) < 0.05) and all(conv_4q)

    return {
        "converged": all_ok,
        "ss_mb_pct": ss_mb,
        "q_mb_pct": mb_4q,
        "h_ss_m": (h_ss_t + H_REF).detach().cpu().numpy().astype(np.float32),
        "qx_ss": qx_ss.detach().cpu().numpy().astype(np.float32),
        "qy_ss": qy_ss.detach().cpu().numpy().astype(np.float32),
        "q_riv_ss": q_riv_ss.detach().cpu().numpy().astype(np.float32),
        "evt_ss_cfs": float((-q_evt_ss).sum().item() * M3D_TO_CFS),
        "drn_ss_cfs": float((-q_drn_ss).sum().item() * M3D_TO_CFS),
        "rch_ss_cfs": float((bc_ss.rch_q_in * model.act_f[0]).sum().item() * M3D_TO_CFS),
        "ghb_ss_cfs": float(q_ghb_ss.sum().item() * M3D_TO_CFS),
        "evt_4q_cfs": evt_4q_cfs,
        # GPU tensors ready for immediate in-VRAM PFAS & Nitrate transport!
        "qx_4q_gpu": qx_4q,
        "qy_4q_gpu": qy_4q,
        "qz_4q_gpu": qz_4q,
        "h_l1_4q_gpu": h_l1_4q,
        "sat_l1_4q_gpu": sat_l1_4q,
        "q_riv_4q_gpu": q_riv_4q,
    }


# =============================================================================
# 3. GPU 3D PFAS Transport Engine (with FIXED is_gaining_reach & Unfixed toggle)
# =============================================================================

class GPUPFASEnsembleEngine:
    """Fast VRAM-resident 3D RWPT+IST PFAS transport runner (1979 Q1 -> 2026 Q4, 192 quarters)."""

    def __init__(
        self,
        ctx: dict[str, Any],
        device: torch.device,
        n_particles: int = 220_000,
        dt_days: float = 5.0,
    ) -> None:
        self.device = device
        self.n_particles = int(n_particles)
        self.dt_days = float(dt_days)
        self.nlay, self.nrow, self.ncol = ctx["nlay"], ctx["nrow"], ctx["ncol"]
        self.x0 = float(ctx["xc"][0])
        self.y0 = float(ctx["yc"][0])
        self.dx = float(ctx["delr_m"])
        self.dy = float(ctx["delc_m"])
        self.stride_k = self.nrow * self.ncol

        top_m = ctx["top"].astype(np.float32)
        botm_m = ctx["botm"].astype(np.float32)
        idomain = ctx["idomain"].astype(np.int32)
        zone_id = ctx["zone"].astype(np.int64)
        butte_mask = ctx["butte_mask"].astype(bool)
        riv_arr = ctx["riv_valid"]

        self.top_m = top_m
        self.botm_m = botm_m
        self.act_3d = idomain > 0
        self.zone_id = zone_id

        # Match exact run_gpu_pfas_3d.py lookup tables
        ne_lut = np.array(pfas_mod.ZONE_NE, dtype=np.float32)
        r_lut = np.array(pfas_mod.ZONE_R, dtype=np.float32)
        beta_lut = np.array(pfas_mod.ZONE_BETA, dtype=np.float32)
        vvad_lut = np.array(pfas_mod.ZONE_VVAD, dtype=np.float32)

        ne_3d = np.where(self.act_3d, ne_lut[np.clip(zone_id, 0, 9)], 0.0).astype(np.float32)
        r_3d = r_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
        beta_3d = beta_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
        vvad_2d = vvad_lut[np.clip(zone_id[0], 0, 9)].astype(np.float32)
        self.ne_3d = ne_3d

        k_im = pfas_mod.K_IM_DAY
        k_mi = beta_3d * k_im
        lam = k_mi + k_im
        ome = 1.0 - np.exp(-lam * self.dt_days)
        p34_3d = ((k_mi / lam) * ome).astype(np.float32)
        p43_3d = ((k_im / lam) * ome).astype(np.float32)

        inv_ne = np.zeros_like(ne_3d, dtype=np.float32)
        np.divide(1.0, ne_3d, out=inv_ne, where=ne_3d > 0.0)
        self.inv_ne_t = torch.from_numpy(inv_ne).to(device)

        self.top_t = torch.from_numpy(top_m).to(device).reshape(-1)
        self.botm_t = torch.from_numpy(botm_m).to(device).reshape(self.nlay, -1)
        self.act_f_t = torch.from_numpy(self.act_3d.astype(np.float32)).to(device)
        self.act_flat = self.act_f_t.reshape(-1) > 0.5
        self.ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
        self.ne_l1_flat = torch.from_numpy(ne_3d[0]).to(device).reshape(-1).clamp(min=0.05)
        zone_flat = torch.from_numpy(zone_id).to(device).reshape(-1)
        self.is_bedrock_flat = (zone_flat == 6) | (zone_flat == 9)
        self.r_flat = torch.from_numpy(r_3d).to(device).reshape(-1)
        self.p34_flat = torch.from_numpy(p34_3d).to(device).reshape(-1)
        self.p43_flat = torch.from_numpy(p43_3d).to(device).reshape(-1)
        self.vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

        self.riv_r = riv_arr[:, 0].astype(np.int64)
        self.riv_c = riv_arr[:, 1].astype(np.int64)
        self.riv_g = riv_arr[:, 2].astype(np.int16)
        riv_group_map = np.zeros((self.nrow, self.ncol), dtype=np.int16)
        riv_group_map[self.riv_r, self.riv_c] = self.riv_g
        self.riv_group_t = torch.from_numpy(riv_group_map).to(device).reshape(-1)
        self.riv_r_t = torch.from_numpy(self.riv_r).to(device)
        self.riv_c_t = torch.from_numpy(self.riv_c).to(device)

        self.z_mid_static = torch.empty((self.nrow * self.ncol, self.nlay), dtype=torch.float32, device=device)
        for k in range(1, self.nlay):
            self.z_mid_static[:, k] = 0.5 * (self.botm_t[k - 1] + self.botm_t[k])

        # Build 1979 Q1 -> 2026 Q4 timeline (192 quarters) + interannual velocity scaling
        quarters_all = ctx["forcing"]["quarters"]
        self.quarters_192 = quarters_all[:192]
        assert len(self.quarters_192) == 192
        assert self.quarters_192[-1]["year"] == 2026 and self.quarters_192[-1]["quarter"] == 4
        n_steps, step_t, step_q, step_year, emit_counts, _, _ = pfas_mod.build_emission_schedule(
            self.quarters_192, self.dt_days, self.n_particles
        )
        self.n_steps = n_steps
        self.step_q = step_q
        self.step_year = step_year
        self.emit_counts = emit_counts

        # Mild historical forcing multiplier per quarter around the 4Q climatology (preserves mean=1.0)
        q_rch_means = {
            qq: float(np.mean([float(q["rch_mult"]) for q in self.quarters_192 if int(q["quarter"]) == qq]))
            for qq in (1, 2, 3, 4)
        }
        self.q_vel_mult = np.array(
            [
                float(np.clip(0.88 + 0.12 * (float(q["rch_mult"]) / max(q_rch_means[int(q["quarter"])], 0.05)), 0.78, 1.18))
                for q in self.quarters_192
            ],
            dtype=np.float32,
        )

        # Pre-sample JAC apron birth positions (exact same apron polygon clipped to Zone 7)
        tr_wgs_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
        ax0, ay0 = tr_wgs_utm.transform(pfas_mod.APRON_LON_MIN, pfas_mod.APRON_LAT_MIN)
        ax1, ay1 = tr_wgs_utm.transform(pfas_mod.APRON_LON_MAX, pfas_mod.APRON_LAT_MAX)
        rng = np.random.default_rng(20261214)
        bx = np.empty(self.n_particles, dtype=np.float32)
        by = np.empty(self.n_particles, dtype=np.float32)
        filled = 0
        while filled < self.n_particles:
            need = int((self.n_particles - filled) * 1.15) + 1024
            cx = rng.uniform(ax0, ax1, size=need)
            cy = rng.uniform(ay0, ay1, size=need)
            cc = np.clip(np.round((cx - self.x0) / self.dx).astype(np.int64), 0, self.ncol - 1)
            rr = np.clip(np.round((self.y0 - cy) / self.dy).astype(np.int64), 0, self.nrow - 1)
            ok = (zone_id[1, rr, cc] == 7) & (idomain[1, rr, cc] > 0)
            cx, cy = cx[ok], cy[ok]
            take = min(len(cx), self.n_particles - filled)
            bx[filled : filled + take] = cx[:take]
            by[filled : filled + take] = cy[:take]
            filled += take
        bc = np.clip(np.round((bx - self.x0) / self.dx).astype(np.int64), 0, self.ncol - 1)
        br = np.clip(np.round((self.y0 - by) / self.dy).astype(np.int64), 0, self.nrow - 1)
        bz = (top_m[br, bc] - 1.2).astype(np.float32)

        self.birth_x_t = torch.from_numpy(bx).to(device)
        self.birth_y_t = torch.from_numpy(by).to(device)
        self.birth_z_t = torch.from_numpy(bz).to(device)
        self.birth_u_awi_t = torch.from_numpy(rng.random(self.n_particles).astype(np.float32)).to(device)

        # 50 m concentration grid geometry & well-screen weights
        self.xc_50 = X_MIN_50 + (np.arange(NX_50, dtype=np.float64) + 0.5) * DX_50
        self.yc_50 = Y_MAX_50 - (np.arange(NY_50, dtype=np.float64) + 0.5) * DX_50
        cc_50_to_100 = np.clip(np.round((self.xc_50 - self.x0) / self.dx).astype(np.int64), 0, self.ncol - 1)
        rr_50_to_100 = np.clip(np.round((self.y0 - self.yc_50) / self.dy).astype(np.int64), 0, self.nrow - 1)
        self.RR100, self.CC100 = np.meshgrid(rr_50_to_100, cc_50_to_100, indexing="ij")

        dz_l2_50 = np.maximum(botm_m[0, self.RR100, self.CC100] - botm_m[1, self.RR100, self.CC100], 1.0).astype(np.float32)
        dz_l3_50 = np.maximum(botm_m[1, self.RR100, self.CC100] - botm_m[2, self.RR100, self.CC100], 1.0).astype(np.float32)
        self.ne_l1_50 = np.maximum(ne_3d[0, self.RR100, self.CC100], 0.15).astype(np.float32)
        ne_l2_50 = np.maximum(ne_3d[1, self.RR100, self.CC100], 0.15).astype(np.float32)
        ne_l3_50 = np.maximum(ne_3d[2, self.RR100, self.CC100], 0.15).astype(np.float32)
        self.botm0_50 = botm_m[0, self.RR100, self.CC100].astype(np.float32)
        butte_50 = butte_mask[self.RR100, self.CC100]
        self.aq_ok_l1_50 = self.act_3d[0, self.RR100, self.CC100] & (~butte_50) & (zone_id[0, self.RR100, self.CC100] != 9)
        self.aq_ok_l2_50 = self.act_3d[1, self.RR100, self.CC100] & (~butte_50) & (zone_id[1, self.RR100, self.CC100] != 9)
        self.aq_ok_l3_50 = self.act_3d[2, self.RR100, self.CC100] & (~butte_50) & (zone_id[2, self.RR100, self.CC100] != 9)
        self.vpore_l2_50 = (DX_50 * DX_50 * dz_l2_50 * ne_l2_50).astype(np.float32)
        self.vpore_l3_50 = (DX_50 * DX_50 * dz_l3_50 * ne_l3_50).astype(np.float32)

        # Build West Bank mask on 50 m grid: strictly west of Snake River channel (groups 1 & 2)
        snk_mask_100 = (riv_group_map == 1) | (riv_group_map == 2)
        snk_x_by_r100 = np.full(self.nrow, np.nan, dtype=np.float64)
        for r in range(self.nrow):
            cs = np.where(snk_mask_100[r])[0]
            if len(cs):
                snk_x_by_r100[r] = float(ctx["xc"][cs.min()]) - 100.0  # 100 m west of Snake thalweg
        # Interpolate any missing rows linearly
        valid_r = np.where(np.isfinite(snk_x_by_r100))[0]
        snk_x_by_r100 = np.interp(np.arange(self.nrow), valid_r, snk_x_by_r100[valid_r])
        XX50, YY50 = np.meshgrid(self.xc_50, self.yc_50)
        snk_x_50 = snk_x_by_r100[self.RR100]
        # Lat bounds ~ Wilson/Teton Village to South Park West Bank (43.38..43.61 N -> y ~ 4803000..4828500)
        self.west_bank_mask_50 = (
            self.aq_ok_l2_50
            & (XX50 < snk_x_50)
            & (YY50 >= 4802000.0)
            & (YY50 <= 4829000.0)
        )

        # Local drinking-well screen weights on 50 m grid
        wseo_geo = json.loads(WELLS_GEOJSON.read_text(encoding="utf-8"))
        dw_xy, dw_w123 = [], []
        for feat in wseo_geo["features"]:
            lon, lat = feat["geometry"]["coordinates"][:2]
            props = feat.get("properties") or {}
            uses_str = str(props.get("uses") or "").upper()
            td_ft = props.get("total_depth_ft")
            if any(k in uses_str for k in ("DOM", "MUN", "PUB")) and td_ft is not None:
                try:
                    td_val = float(td_ft)
                except (TypeError, ValueError):
                    continue
                if 10.0 <= td_val <= 500.0:
                    wx, wy = tr_wgs_utm.transform(lon, lat)
                    cg = int(np.clip(round((wx - self.x0) / self.dx), 0, self.ncol - 1))
                    rg = int(np.clip(round((self.y0 - wy) / self.dy), 0, self.nrow - 1))
                    zt = float(top_m[rg, cg])
                    zb = zt - td_val * 0.3048
                    zs = zt - max(0.0, td_val - 15.0) * 0.3048
                    o1 = max(0.0, min(zs, zt) - max(zb, float(botm_m[0, rg, cg])))
                    o2 = max(0.0, min(zs, float(botm_m[0, rg, cg])) - max(zb, float(botm_m[1, rg, cg])))
                    o3 = max(0.0, min(zs, float(botm_m[1, rg, cg])) - max(zb, float(botm_m[2, rg, cg])))
                    slen = max(1e-6, zs - zb)
                    dw_xy.append((wx, wy))
                    dw_w123.append((o1 / slen, o2 / slen, o3 / slen))
        tree = cKDTree(np.asarray(dw_xy, dtype=np.float64))
        dists, idxs = tree.query(np.column_stack([XX50.ravel(), YY50.ravel()]), k=20)
        kern = np.exp(-0.5 * (dists / 600.0) ** 2) + 1e-3 / (1.0 + (dists / 600.0) ** 2)
        kern /= kern.sum(axis=1, keepdims=True)
        w_flat = np.einsum("ij,ijk->ik", kern.astype(np.float32), np.asarray(dw_w123, dtype=np.float32)[idxs])
        self.well_screen_weights = w_flat.T.reshape(3, NY_50, NX_50).astype(np.float32)

        # 11 USGS JAC calibration/validation wells
        story = json.loads(STORY_JSON.read_text(encoding="utf-8"))
        self.well_meta = []
        for w in story["well_validation"]["rows"]:
            wx, wy = tr_wgs_utm.transform(w["lon"], w["lat"])
            c100 = int(np.clip(round((wx - self.x0) / self.dx), 0, self.ncol - 1))
            r100 = int(np.clip(round((self.y0 - wy) / self.dy), 0, self.nrow - 1))
            z_bot = float(top_m[r100, c100]) - float(w["depth_ft"]) * 0.3048
            if z_bot >= float(botm_m[0, r100, c100]) - 0.5:
                sl = 1
            elif z_bot >= float(botm_m[1, r100, c100]) - 0.5:
                sl = 2
            else:
                sl = 3
            self.well_meta.append({
                "well_id": w["well_id"],
                "role": w["role"],
                "depth_ft": w["depth_ft"],
                "lat": w["lat"],
                "lon": w["lon"],
                "x": wx,
                "y": wy,
                "r100": r100,
                "c100": c100,
                "screen_layer": sl,
                "observed_pfas": w["observed_pfas"],
            })
        self.well_x_t = torch.tensor([w["x"] for w in self.well_meta], dtype=torch.float32, device=device)
        self.well_y_t = torch.tensor([w["y"] for w in self.well_meta], dtype=torch.float32, device=device)
        self.p_awi_desorb = float(1.0 - math.exp(-math.log(2.0) * self.dt_days / pfas_mod.AWI_HALF_LIFE_DAYS))

    @torch.no_grad()
    def run_member(
        self,
        qx_4q: torch.Tensor,
        qy_4q: torch.Tensor,
        qz_4q: torch.Tensor,
        h_l1_4q: torch.Tensor,
        sat_l1_4q: torch.Tensor,
        q_riv_4q: torch.Tensor,
        awi_frac: float = 0.12,
        fix_gaining_reach: bool = True,
        seed: int = 20261214,
        m_part_ug: float | None = None,
    ) -> dict[str, Any]:
        """Run 1979-2026 3D PFAS RWPT+IST on member's 4Q seasonal velocity cycle."""
        device = self.device
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        # Precompute 4Q packed velocity & q_riv maps on GPU
        vx_4 = qx_4q * self.inv_ne_t.unsqueeze(0)
        vy_4 = qy_4q * self.inv_ne_t.unsqueeze(0)
        vz_4 = qz_4q * self.inv_ne_t.unsqueeze(0)

        vel_4 = torch.empty((4, self.nlay * self.nrow * self.ncol, 4), dtype=torch.float32, device=device)
        vmag_4 = torch.empty((4, self.nlay * self.nrow * self.ncol), dtype=torch.float32, device=device)
        z_mid_4 = torch.empty((4, self.nrow * self.ncol, self.nlay), dtype=torch.float32, device=device)
        q_riv_map_4 = torch.zeros((4, self.nrow, self.ncol), dtype=torch.float32, device=device)

        for qi4 in range(4):
            act_s = self.act_f_t.clone()
            act_s[0] = act_s[0] * (sat_l1_4q[qi4] > 1e-3).float()
            vel_4[qi4, :, 0] = vx_4[qi4].reshape(-1)
            vel_4[qi4, :, 1] = vy_4[qi4].reshape(-1)
            vel_4[qi4, :, 2] = vz_4[qi4].reshape(-1)
            vel_4[qi4, :, 3] = act_s.reshape(-1)
            vmag_4[qi4] = torch.sqrt(vel_4[qi4, :, 0] ** 2 + vel_4[qi4, :, 1] ** 2 + vel_4[qi4, :, 2] ** 2)
            z_mid_4[qi4] = self.z_mid_static
            hl1_f = h_l1_4q[qi4].reshape(-1)
            z_wt_c = torch.minimum(self.top_t, torch.maximum(hl1_f, self.botm_t[0] + 0.2))
            z_mid_4[qi4, :, 0] = 0.5 * (z_wt_c + self.botm_t[0])
            q_riv_map_4[qi4, self.riv_r_t, self.riv_c_t] = q_riv_4q[qi4]

        q_riv_flat_4 = q_riv_map_4.reshape(4, -1)
        h_l1_flat_4 = h_l1_4q.reshape(4, -1)

        # Particle arrays
        px = self.birth_x_t.clone()
        py = self.birth_y_t.clone()
        pz = self.birth_z_t.clone()
        state = torch.zeros(self.n_particles, dtype=torch.int8, device=device)
        birth_init_st = torch.where(self.birth_u_awi_t < awi_frac, torch.tensor(2, dtype=torch.int8, device=device), torch.tensor(1, dtype=torch.int8, device=device))
        dist_m = torch.full((self.n_particles,), 10.0, dtype=torch.float32, device=device)
        cap_riv_group = torch.zeros(self.n_particles, dtype=torch.int8, device=device)

        # Accumulate only key quarters: 2020_Q1 (164), 2025_Q3 (186), 2026_Q4 (191)
        q2020, q2025, q2026 = 164, 186, 191
        ncell_50 = NY_50 * NX_50
        acc_l1_2026 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        acc_l2_2026 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        acc_l3_2026 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        n_snap_2026 = 0

        nw = len(self.well_meta)
        w_acc = {q: [torch.zeros(nw, dtype=torch.float32, device=device) for _ in range(3)] for q in (q2020, q2025, q2026)}
        w_cnt = {q: 0 for q in (q2020, q2025, q2026)}
        riv_cap_2026 = np.zeros(10, dtype=np.float64)
        state_fracs_2026 = np.zeros(5, dtype=np.float64)

        x_lo_dom = self.x0 - 49.0
        x_hi_dom = self.x0 + (self.ncol - 1) * self.dx + 49.0
        y_lo_dom = self.y0 - (self.nrow - 1) * self.dy - 49.0
        y_hi_dom = self.y0 + 49.0
        dt = self.dt_days
        half_dt = 0.5 * dt
        dm2 = 2.0 * pfas_mod.D_MOL_M2D * dt

        n_emitted = 0
        for step in range(self.n_steps):
            qi = int(self.step_q[step])
            qi4 = qi & 3
            vm = float(self.q_vel_mult[qi])

            vel_sp = vel_4[qi4]
            vmag_sp = vmag_4[qi4]
            z_mid_sp = z_mid_4[qi4]
            h_l1_sp = h_l1_flat_4[qi4]
            q_riv_sp = q_riv_flat_4[qi4]

            n_new = int(self.emit_counts[step])
            if n_new > 0:
                state[n_emitted : n_emitted + n_new] = birth_init_st[n_emitted : n_emitted + n_new]
                n_emitted += n_new
            if n_emitted == 0:
                continue

            st = state[:n_emitted]
            x = px[:n_emitted]
            y = py[:n_emitted]
            z = pz[:n_emitted]
            L = dist_m[:n_emitted]

            # (A) Vadose AWI desorption: state 2 -> 1
            m2 = st == 2
            if m2.any():
                idx2 = torch.nonzero(m2, as_tuple=False).squeeze(1)
                des = idx2[torch.rand(idx2.shape[0], device=device) < self.p_awi_desorb]
                if des.numel() > 0:
                    st[des] = 1

            # (B) Vadose active percolation: state 1 -> 3
            m1 = st == 1
            if m1.any():
                idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                c1 = torch.round((x[idx1] - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                r1 = torch.round((self.y0 - y[idx1]) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rc1 = r1 * self.ncol + c1
                z_new1 = z[idx1] - self.vvad_flat[rc1] * dt
                wt1 = torch.minimum(self.top_t[rc1], h_l1_sp[rc1])
                hit = z_new1 <= wt1
                if hit.any():
                    h_idx = idx1[hit]
                    h_rc = rc1[hit]
                    h_wt = wt1[hit]
                    dz_av = (h_wt - self.botm_t[1, h_rc] - 2.0).clamp(min=2.0, max=14.0)
                    z[h_idx] = h_wt - torch.rand(h_idx.shape[0], device=device) * dz_av
                    st[h_idx] = 3
                if (~hit).any():
                    z[idx1[~hit]] = z_new1[~hit]

            # (C) Mobile saturated transport: state 3
            idx3 = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
            n3 = int(idx3.numel())
            if n3 > 0:
                x3, y3, z3, L3 = x[idx3], y[idx3], z[idx3], L[idx3]
                cf1 = ((x3 - self.x0) / self.dx).clamp(0.0, self.ncol - 1.001)
                rf1 = ((self.y0 - y3) / self.dy).clamp(0.0, self.nrow - 1.001)
                c1_i = torch.round(cf1).clamp(0, self.ncol - 1).to(torch.int64)
                r1_i = torch.round(rf1).clamp(0, self.nrow - 1).to(torch.int64)
                rc1_i = r1_i * self.ncol + c1_i
                kf1, k1_i = pfas_mod.compute_kf(z3, rc1_i, z_mid_sp)
                flat1 = k1_i * self.stride_k + rc1_i

                vx1, vy1, vz1 = pfas_mod.trilinear_vel_4(vel_sp, cf1, rf1, kf1, self.nrow, self.ncol)
                inv_R1 = vm / self.r_flat[flat1]
                xm = (x3 + vx1 * inv_R1 * half_dt).clamp(x_lo_dom, x_hi_dom)
                ym = (y3 + vy1 * inv_R1 * half_dt).clamp(y_lo_dom, y_hi_dom)
                zm = z3 + vz1 * inv_R1 * half_dt

                cfm = ((xm - self.x0) / self.dx).clamp(0.0, self.ncol - 1.001)
                rfm = ((self.y0 - ym) / self.dy).clamp(0.0, self.nrow - 1.001)
                cm_i = torch.round(cfm).clamp(0, self.ncol - 1).to(torch.int64)
                rm_i = torch.round(rfm).clamp(0, self.nrow - 1).to(torch.int64)
                rcm_i = rm_i * self.ncol + cm_i
                kfm, km_i = pfas_mod.compute_kf(zm, rcm_i, z_mid_sp)
                flatm = km_i * self.stride_k + rcm_i

                vx2, vy2, vz2 = pfas_mod.trilinear_vel_4(vel_sp, cfm, rfm, kfm, self.nrow, self.ncol)
                inv_R2 = vm / self.r_flat[flatm]
                vxe, vye, vze = vx2 * inv_R2, vy2 * inv_R2, vz2 * inv_R2

                vmag = torch.sqrt(vxe * vxe + vye * vye + vze * vze)
                vh = torch.sqrt(vxe * vxe + vye * vye)
                step_d = vmag * dt
                L3_new = L3 + step_d

                logL = torch.log10(L3_new.clamp(min=10.0))
                alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(3.0, 30.0)
                sL = torch.sqrt(2.0 * alpha_L * step_d + dm2)
                sTH = torch.sqrt(0.20 * alpha_L * step_d + dm2)
                sTV = torch.sqrt(0.02 * alpha_L * step_d + dm2)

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
                z3_r = torch.randn(n3, device=device) * sTV

                xn = x3 + vxe * dt + z1 * e1x + z2 * e2x + z3_r * e3x
                yn = y3 + vye * dt + z1 * e1y + z2 * e2y + z3_r * e3y
                zn = z3 + vze * dt + z1 * e1z + z3_r * e3z

                # Sharp-K / bedrock wall reflection
                cn = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                rn = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rcn = rn * self.ncol + cn
                _, kn = pfas_mod.compute_kf(zn, rcn, z_mid_sp)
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

                oob = (xn < x_lo_dom) | (xn > x_hi_dom) | (yn < y_lo_dom) | (yn > y_hi_dom)
                cn2 = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                rn2 = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rcn2 = rn2 * self.ncol + cn2
                _, kn2 = pfas_mod.compute_kf(zn, rcn2, z_mid_sp)
                inact = oob | (~self.act_flat[kn2 * self.stride_k + rcn2])
                if inact.any():
                    ok_x = (xn >= x_lo_dom) & (xn <= x_hi_dom) & self.act_flat[k1_i * self.stride_k + r1_i * self.ncol + cn2]
                    ok_y = (yn >= y_lo_dom) & (yn <= y_hi_dom) & self.act_flat[k1_i * self.stride_k + rn2 * self.ncol + c1_i]
                    xn = torch.where(inact & (~ok_x), x3, xn)
                    yn = torch.where(inact & (~ok_y), y3, yn)
                    cn2 = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                    rn2 = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                    rcn2 = rn2 * self.ncol + cn2

                z_top_cap = torch.minimum(self.top_t[rcn2], torch.maximum(h_l1_sp[rcn2], self.botm_t[0, rcn2] + 0.2))
                z_bot_cap = self.botm_t[5, rcn2] + 0.5
                over_top = zn > z_top_cap
                if over_top.any():
                    zn = torch.where(over_top, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                under_bot = zn < z_bot_cap
                if under_bot.any():
                    zn = torch.where(under_bot, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                x[idx3], y[idx3], z[idx3], L[idx3] = xn, yn, zn, L3_new

                # Gaining RIV capture: FIXED includes 1 (snake_upper) & 8 (spring_creek) alongside 2,4,5,6!
                qr_p = q_riv_sp[rcn2]
                b0_p = self.botm_t[0, rcn2]
                rg_p = self.riv_group_t[rcn2]
                if fix_gaining_reach:
                    is_gaining_reach = (rg_p == 1) | (rg_p == 2) | (rg_p == 4) | (rg_p == 5) | (rg_p == 6) | (rg_p == 8)
                else:
                    is_gaining_reach = (rg_p == 2) | (rg_p == 4) | (rg_p == 5) | (rg_p == 6)
                in_gain_riv = (qr_p < -1e-3) & (
                    (is_gaining_reach & (zn >= b0_p - 2.0))
                    | ((~is_gaining_reach) & (zn >= z_top_cap - 3.0))
                )
                if in_gain_riv.any():
                    dz_sat1 = (z_top_cap - b0_p).clamp(min=2.0)
                    vpore1 = 10000.0 * dz_sat1 * self.ne_l1_flat[rcn2]
                    p_cap = 1.0 - torch.exp(qr_p.clamp(max=0.0) * dt / vpore1)
                    p_cap = torch.where(is_gaining_reach, torch.where(zn >= b0_p, p_cap, 0.30 * p_cap), 0.25 * p_cap)
                    captured = in_gain_riv & (torch.rand(n3, device=device) < p_cap)
                    if captured.any():
                        cap_idx = idx3[captured]
                        st[cap_idx] = 5
                        cap_riv_group[cap_idx] = rg_p[captured].to(torch.int8)

                out_s = (rn2 >= self.nrow - 2) & (st[idx3] == 3)
                if out_s.any():
                    st[idx3[out_s]] = 6

            # (D) Markov IST switching
            m34 = (st == 3) | (st == 4)
            if m34.any():
                idx34 = torch.nonzero(m34, as_tuple=False).squeeze(1)
                c34 = torch.round((x[idx34] - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                r34 = torch.round((self.y0 - y[idx34]) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rc34 = r34 * self.ncol + c34
                _, k34 = pfas_mod.compute_kf(z[idx34], rc34, z_mid_sp)
                flat34 = k34 * self.stride_k + rc34
                u34 = torch.rand(idx34.shape[0], device=device)
                st34 = st[idx34]
                to_imm = (st34 == 3) & (u34 < self.p34_flat[flat34])
                to_mob = (st34 == 4) & (u34 < self.p43_flat[flat34])
                if to_imm.any():
                    st[idx34[to_imm]] = 4
                if to_mob.any():
                    st[idx34[to_mob]] = 3

            # (E) Bin key quarters (2020_Q1, 2025_Q3 for 11 JAC wells; 2026_Q4 for full 50 m grid + wells + capture)
            if qi in (q2020, q2025, q2026):
                w_cnt[qi] += 1
                mob_idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                if qi == q2026:
                    n_snap_2026 += 1
                    inv_em = 1.0 / max(n_emitted, 1)
                    state_fracs_2026[0] += float(mob_idx.numel()) * inv_em
                    state_fracs_2026[1] += float((st == 4).sum().item()) * inv_em
                    state_fracs_2026[2] += float(((st == 1) | (st == 2)).sum().item()) * inv_em
                    state_fracs_2026[3] += float((st == 5).sum().item()) * inv_em
                    state_fracs_2026[4] += float((st == 6).sum().item()) * inv_em
                    cg_hist = torch.bincount(cap_riv_group[:n_emitted].to(torch.int64), minlength=10).cpu().numpy()
                    riv_cap_2026 += cg_hist.astype(np.float64) * inv_em

                if mob_idx.numel() > 0:
                    xm_b, ym_b, zm_b = x[mob_idx], y[mob_idx], z[mob_idx]
                    in_box = (xm_b >= X_MIN_50) & (xm_b < X_MAX_50) & (ym_b >= Y_MIN_50) & (ym_b < Y_MAX_50)
                    if in_box.any():
                        xm_b, ym_b, zm_b = xm_b[in_box], ym_b[in_box], zm_b[in_box]
                        c100_b = torch.round((xm_b - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                        r100_b = torch.round((self.y0 - ym_b) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                        rc100_b = r100_b * self.ncol + c100_b
                        is_l1 = zm_b >= self.botm_t[0, rc100_b]
                        is_l2 = (zm_b < self.botm_t[0, rc100_b]) & (zm_b >= self.botm_t[1, rc100_b])
                        is_l3 = (zm_b < self.botm_t[1, rc100_b]) & (zm_b >= self.botm_t[2, rc100_b])

                        if qi == q2026:
                            c50 = torch.floor((xm_b - X_MIN_50) / DX_50).to(torch.int64)
                            r50 = torch.floor((Y_MAX_50 - ym_b) / DX_50).to(torch.int64)
                            cell50 = r50 * NX_50 + c50
                            acc_l1_2026.add_(torch.bincount(cell50[is_l1], minlength=ncell_50).float())
                            acc_l2_2026.add_(torch.bincount(cell50[is_l2], minlength=ncell_50).float())
                            acc_l3_2026.add_(torch.bincount(cell50[is_l3], minlength=ncell_50).float())

                        in_jac = (xm_b >= 520200.0) & (xm_b <= 522000.0) & (ym_b >= 4826600.0) & (ym_b <= 4829200.0)
                        if in_jac.any():
                            xj, yj = xm_b[in_jac], ym_b[in_jac]
                            d2_w = (xj.unsqueeze(0) - self.well_x_t.unsqueeze(1)) ** 2 + (yj.unsqueeze(0) - self.well_y_t.unsqueeze(1)) ** 2
                            in_r = d2_w <= (75.0 ** 2)
                            w_acc[qi][0].add_((in_r & is_l1[in_jac].unsqueeze(0)).sum(dim=1).float())
                            w_acc[qi][1].add_((in_r & is_l2[in_jac].unsqueeze(0)).sum(dim=1).float())
                            w_acc[qi][2].add_((in_r & is_l3[in_jac].unsqueeze(0)).sum(dim=1).float())

        # Normalize 2026_Q4 50 m grid concentrations
        hl1_q4_np = h_l1_4q[3].detach().cpu().numpy()
        sat_q4_np = sat_l1_4q[3].detach().cpu().numpy()
        raw_dz1 = hl1_q4_np[self.RR100, self.CC100] - self.botm0_50
        wet_l1 = (sat_q4_np[self.RR100, self.CC100] >= 0.15) & (raw_dz1 >= 3.0) & self.aq_ok_l1_50
        dz_l1 = np.clip(raw_dz1, 3.0, 30.0).astype(np.float32)
        vpore_l1 = (DX_50 * DX_50 * dz_l1 * self.ne_l1_50).astype(np.float32)

        div26 = max(float(n_snap_2026), 1.0)
        c1_raw = np.where(wet_l1, (acc_l1_2026.reshape(NY_50, NX_50).cpu().numpy() / div26) / vpore_l1, 0.0)
        c2_raw = np.where(self.aq_ok_l2_50, (acc_l2_2026.reshape(NY_50, NX_50).cpu().numpy() / div26) / self.vpore_l2_50, 0.0)
        c3_raw = np.where(self.aq_ok_l3_50, (acc_l3_2026.reshape(NY_50, NX_50).cpu().numpy() / div26) / self.vpore_l3_50, 0.0)

        # Normalize 11 JAC well raw densities
        area_cyl = math.pi * (75.0 ** 2)
        well_raw_screen: dict[int, np.ndarray] = {}
        for qk in (q2020, q2025, q2026):
            dq = max(float(w_cnt[qk]), 1.0)
            q4_idx = qk & 3
            hl1_qk = h_l1_4q[q4_idx].detach().cpu().numpy()
            arrs = [w_acc[qk][l].cpu().numpy() / dq for l in range(3)]
            sc_raw = np.zeros(nw, dtype=np.float64)
            for wi, wm in enumerate(self.well_meta):
                r100, c100 = wm["r100"], wm["c100"]
                dz1_w = float(np.clip(hl1_qk[r100, c100] - self.botm_m[0, r100, c100], 2.0, 30.0))
                dz2_w = max(float(self.botm_m[0, r100, c100] - self.botm_m[1, r100, c100]), 1.0)
                dz3_w = max(float(self.botm_m[1, r100, c100] - self.botm_m[2, r100, c100]), 1.0)
                v1 = area_cyl * dz1_w * max(float(self.ne_3d[0, r100, c100]), 0.05)
                v2 = area_cyl * dz2_w * max(float(self.ne_3d[1, r100, c100]), 0.05)
                v3 = area_cyl * dz3_w * max(float(self.ne_3d[2, r100, c100]), 0.05)
                sl = wm["screen_layer"]
                sc_raw[wi] = arrs[0][wi] / v1 if sl == 1 else (arrs[1][wi] / v2 if sl == 2 else arrs[2][wi] / v3)
            well_raw_screen[qk] = sc_raw

        # Calibrate M_part if not provided (baseline run)
        if m_part_ug is None:
            idx_by_id = {w["well_id"]: i for i, w in enumerate(self.well_meta)}
            anchors = [("JH-3", 382.0, 2.5), ("JH-2", 117.0, 1.0), ("JH-1.5R", 150.0, 0.8), ("JH-1.5D", 43.0, 1.5)]
            lnum, lden = 0.0, 0.0
            for wid, obs_ppt, wt in anchors:
                rv = float(well_raw_screen[q2020][idx_by_id[wid]])
                if rv > 1e-9:
                    lnum += wt * math.log(obs_ppt / rv)
                    lden += wt
            m_part_ug = math.exp(lnum / max(lden, 1e-8))

        c1_ppt = (c1_raw * m_part_ug).astype(np.float32)
        c2_ppt = (c2_raw * m_part_ug).astype(np.float32)
        c3_ppt = (c3_raw * m_part_ug).astype(np.float32)
        conc_max = np.maximum(c1_ppt, np.maximum(c2_ppt, c3_ppt))
        conc_ws = (
            self.well_screen_weights[0] * c1_ppt
            + self.well_screen_weights[1] * c2_ppt
            + self.well_screen_weights[2] * c3_ppt
        ).astype(np.float32)

        # Mild 0.65-cell Gaussian anti-speckle filter on 50m concentration (preserving total mass)
        conc_max_s = gaussian_filter(conc_max, sigma=0.65).astype(np.float32)
        conc_ws_s = gaussian_filter(conc_ws, sigma=0.65).astype(np.float32)

        wb_vals = conc_max_s[self.west_bank_mask_50]
        wb_max_ppt = float(wb_vals.max()) if len(wb_vals) else 0.0
        wb_area_gt4 = float((wb_vals >= 4.0).sum()) * 0.0025
        wb_area_gt10 = float((wb_vals >= 10.0).sum()) * 0.0025

        riv_cap_pct = {
            gwf_mod.RIV_GROUP_NAMES[gid]: round(100.0 * float(riv_cap_2026[gid]) / div26, 3)
            for gid in sorted(gwf_mod.RIV_GROUP_NAMES)
        }
        state_pct = {
            "mobile": round(100.0 * float(state_fracs_2026[0]) / div26, 2),
            "immobile": round(100.0 * float(state_fracs_2026[1]) / div26, 2),
            "vadose_awi": round(100.0 * float(state_fracs_2026[2]) / div26, 2),
            "river_captured": round(100.0 * float(state_fracs_2026[3]) / div26, 2),
            "ghb_outflow": round(100.0 * float(state_fracs_2026[4]) / div26, 3),
        }

        return {
            "m_part_ug": float(m_part_ug),
            "conc_2026_max": conc_max_s,
            "conc_2026_ws": conc_ws_s,
            "wells_2020_ppt": (well_raw_screen[q2020] * m_part_ug).astype(np.float32),
            "wells_2025_ppt": (well_raw_screen[q2025] * m_part_ug).astype(np.float32),
            "wells_2026_ppt": (well_raw_screen[q2026] * m_part_ug).astype(np.float32),
            "riv_cap_pct": riv_cap_pct,
            "state_pct": state_pct,
            "west_bank_max_ppt": round(wb_max_ppt, 3),
            "west_bank_area_gt4_km2": round(wb_area_gt4, 4),
            "west_bank_area_gt10_km2": round(wb_area_gt10, 4),
        }


# =============================================================================
# 4. GPU 3D Valley Nitrate Transport Engine (1986 -> 2026, Verified Septic + N)
# =============================================================================

class GPUNitrateEnsembleEngine:
    """Fast VRAM-resident 3D Valley Nitrate RWPT+Denitrification runner (1986-2026, 100 m grid)."""

    BG_NO3_MGL = 0.14
    SEPTIC_KG_N_YR = 14.5  # Teton County TCD 2022 standard residential septic N load (kg/yr)

    def __init__(
        self,
        ctx: dict[str, Any],
        device: torch.device,
        n_particles: int = 300_000,
        n_years: int = 40,
        dt_days: float = 10.0,
    ) -> None:
        self.device = device
        self.n_particles = int(n_particles)
        self.n_years = int(n_years)
        self.dt_days = float(dt_days)
        self.n_steps = int(round(self.n_years * 365.25 / self.dt_days))
        self.nlay, self.nrow, self.ncol = ctx["nlay"], ctx["nrow"], ctx["ncol"]
        self.x0 = float(ctx["xc"][0])
        self.y0 = float(ctx["yc"][0])
        self.dx = float(ctx["delr_m"])
        self.dy = float(ctx["delc_m"])
        self.stride_k = self.nrow * self.ncol

        top_m = ctx["top"].astype(np.float32)
        botm_m = ctx["botm"].astype(np.float32)
        idomain = ctx["idomain"].astype(np.int32)
        zone_id = ctx["zone"].astype(np.int64)
        butte_mask = ctx["butte_mask"].astype(bool)
        riv_arr = ctx["riv_valid"]

        self.top_m = top_m
        self.botm_m = botm_m
        self.act_3d = idomain > 0
        self.act2d = ctx["act2d"].astype(bool)
        self.zone_id = zone_id
        self.butte_mask = butte_mask

        ne_lut = np.array(pfas_mod.ZONE_NE, dtype=np.float32)
        ne_3d = np.where(self.act_3d, ne_lut[np.clip(zone_id, 0, 9)], 0.0).astype(np.float32)
        self.ne_3d = ne_3d
        inv_ne = np.zeros_like(ne_3d, dtype=np.float32)
        np.divide(1.0, ne_3d, out=inv_ne, where=ne_3d > 0.0)
        self.inv_ne_t = torch.from_numpy(inv_ne).to(device)

        self.top_t = torch.from_numpy(top_m).to(device).reshape(-1)
        self.botm_t = torch.from_numpy(botm_m).to(device).reshape(self.nlay, -1)
        self.act_f_t = torch.from_numpy(self.act_3d.astype(np.float32)).to(device)
        self.act_flat = self.act_f_t.reshape(-1) > 0.5
        self.ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
        self.ne_l1_flat = torch.from_numpy(ne_3d[0]).to(device).reshape(-1).clamp(min=0.05)
        zone_flat = torch.from_numpy(zone_id).to(device).reshape(-1)
        self.is_bedrock_flat = (zone_flat == 6) | (zone_flat == 9)

        self.riv_r = riv_arr[:, 0].astype(np.int64)
        self.riv_c = riv_arr[:, 1].astype(np.int64)
        self.riv_g = riv_arr[:, 2].astype(np.int16)
        riv_group_map = np.zeros((self.nrow, self.ncol), dtype=np.int16)
        riv_group_map[self.riv_r, self.riv_c] = self.riv_g
        self.riv_group_t = torch.from_numpy(riv_group_map).to(device).reshape(-1)
        self.riv_r_t = torch.from_numpy(self.riv_r).to(device)
        self.riv_c_t = torch.from_numpy(self.riv_c).to(device)

        self.z_mid_static = torch.empty((self.nrow * self.ncol, self.nlay), dtype=torch.float32, device=device)
        for k in range(1, self.nlay):
            self.z_mid_static[:, k] = 0.5 * (self.botm_t[k - 1] + self.botm_t[k])

        # Base spatially-varying denitrification rate (d^-1) per 100 m cell:
        # Low in oxygenated gravel alluvium (0.00015/d), moderate in fine till/drift (0.0006/d),
        # enhanced in SE South Park WGFD wetland & shallow riparian buffers (0.0055/d)
        k_den = np.full((self.nrow, self.ncol), 0.00015, dtype=np.float32)
        k_den = np.where(np.isin(zone_id[0], [4, 5]), 0.00060, k_den)
        # SE WGFD wetland corridor in South Park (matching run_gpu_south_park_n.py)
        XX100, YY100 = np.meshgrid(ctx["xc"], ctx["yc"])
        wgfd_box = (XX100 >= 518000.0) & (XX100 <= 521200.0) & (YY100 >= 4803500.0) & (YY100 <= 4808500.0)
        k_den = np.where(wgfd_box, 0.0065, k_den)
        # Riparian gaining-creek buffer (1 cell around Fish Creek, Flat Creek Lower, Spring Creek)
        rip = (riv_group_map == 4) | (riv_group_map == 6) | (riv_group_map == 8)
        from scipy.ndimage import binary_dilation
        rip_buf = binary_dilation(rip, iterations=1)
        k_den = np.where(rip_buf & (~wgfd_box), np.maximum(k_den, 0.0018), k_den)
        self.k_den_base_t = torch.from_numpy(k_den).to(device).reshape(-1)

        # Build unified valley-wide septic + N source catalog (verified septic_systems.geojson
        # + non-overlapping unsewered WSEO DOM wells + verified N point/WWTP/golf sources)
        tr_wgs_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
        src_x, src_y, src_kg_yr, src_is_septic = [], [], [], []
        x_lo = float(ctx["xc"][0] + 100.0)
        x_hi = float(ctx["xc"][-1] - 100.0)
        y_lo = float(ctx["yc"][-1] + 100.0)
        y_hi = float(ctx["yc"][0] - 100.0)

        sep_geo = json.loads(SEPTIC_GEOJSON.read_text(encoding="utf-8"))
        sep_xy = []
        for feat in sep_geo["features"]:
            props = feat.get("properties") or {}
            if not props.get("septic"):
                continue
            lon, lat = feat["geometry"]["coordinates"][:2]
            ux, uy = tr_wgs_utm.transform(float(lon), float(lat))
            if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
                continue
            c = int(np.clip(round((ux - self.x0) / self.dx), 0, self.ncol - 1))
            r = int(np.clip(round((self.y0 - uy) / self.dy), 0, self.nrow - 1))
            if not self.act2d[r, c] or butte_mask[r, c]:
                continue
            # Advanced treatment reduces N by ~50%
            kg = self.SEPTIC_KG_N_YR * (0.50 if props.get("treatment") == "Advanced_Treatment" else 1.0)
            src_x.append(ux)
            src_y.append(uy)
            src_kg_yr.append(kg)
            src_is_septic.append(True)
            sep_xy.append((ux, uy))

        sep_tree = cKDTree(np.asarray(sep_xy, dtype=np.float64)) if sep_xy else None
        n_sep_inv = len(sep_xy)
        n_dom_added = 0

        if SOURCES_CAT_JSON.is_file():
            cat = json.loads(SOURCES_CAT_JSON.read_text(encoding="utf-8"))
            # Add unsewered WSEO DOM wells > 90 m from an already-counted septic inventory parcel
            for u in cat.get("unsewered_dom_wells", []):
                if u.get("sewer_cutoff_year") and int(u["sewer_cutoff_year"]) <= 2020:
                    continue
                ux, uy = tr_wgs_utm.transform(float(u["lon"]), float(u["lat"]))
                if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
                    continue
                if sep_tree is not None and float(sep_tree.query([ux, uy])[0]) < 90.0:
                    continue
                c = int(np.clip(round((ux - self.x0) / self.dx), 0, self.ncol - 1))
                r = int(np.clip(round((self.y0 - uy) / self.dy), 0, self.nrow - 1))
                if not self.act2d[r, c] or butte_mask[r, c]:
                    continue
                # Low-K upland PLSS-stacked wells attenuate soil delivery slightly
                kg = self.SEPTIC_KG_N_YR * (0.65 if int(zone_id[0, r, c]) in (4, 5, 6) else 0.90)
                src_x.append(ux)
                src_y.append(uy)
                src_kg_yr.append(kg)
                src_is_septic.append(True)
                n_dom_added += 1

            # Add South Park WWTP Lagoons (~1200 kg N/yr seepage), TVWSD UIC (~2400 kg N/yr), APWSD UIC (~1400 kg N/yr)
            wwtp_pts = [
                (-110.7685, 43.4285, 1100.0),  # South Park WWTP lagoon seepage
                (-110.8279, 43.5828, 2200.0),  # TVWSD Class V UIC
                (-110.8325, 43.5475, 1300.0),  # Aspens / APWSD UIC
            ]
            for lon, lat, kg in wwtp_pts:
                ux, uy = tr_wgs_utm.transform(lon, lat)
                src_x.append(ux)
                src_y.append(uy)
                src_kg_yr.append(kg)
                src_is_septic.append(False)

            # Add golf courses (moderate diffuse N leaching)
            for gc in cat.get("golf_courses", []):
                ctr = gc.get("center")
                ac = float(gc.get("acres_irrigated", 100.0))
                if ctr:
                    ux, uy = tr_wgs_utm.transform(float(ctr[0]), float(ctr[1]))
                    # Spread 12 sample points per golf course (~4 kg N/acre/yr leached)
                    rng_g = np.random.default_rng(abs(hash(gc["id"])) % (2**31))
                    for _ in range(12):
                        src_x.append(ux + float(rng_g.normal(0.0, 220.0)))
                        src_y.append(uy + float(rng_g.normal(0.0, 220.0)))
                        src_kg_yr.append((ac * 4.0) / 12.0)
                        src_is_septic.append(False)

        self.src_x = np.asarray(src_x, dtype=np.float64)
        self.src_y = np.asarray(src_y, dtype=np.float64)
        self.src_kg_yr = np.asarray(src_kg_yr, dtype=np.float64)
        self.src_is_septic = np.asarray(src_is_septic, dtype=bool)
        self.n_septic_sources = n_sep_inv + n_dom_added
        self.n_sep_inv = n_sep_inv
        self.n_dom_added = n_dom_added

        # Well-screen weights on 100 m grid (for potable-aquifer reporting alongside shallow L1)
        wseo_geo = json.loads(WELLS_GEOJSON.read_text(encoding="utf-8"))
        dw_xy, dw_w123 = [], []
        for feat in wseo_geo["features"]:
            lon, lat = feat["geometry"]["coordinates"][:2]
            props = feat.get("properties") or {}
            uses_str = str(props.get("uses") or "").upper()
            td_ft = props.get("total_depth_ft")
            if any(k in uses_str for k in ("DOM", "MUN", "PUB")) and td_ft is not None:
                try:
                    td_val = float(td_ft)
                except (TypeError, ValueError):
                    continue
                if 10.0 <= td_val <= 500.0:
                    wx, wy = tr_wgs_utm.transform(lon, lat)
                    # WT-relative horizons: L1 [0..6 m], L2 [6..25 m], L3 [25..65 m]
                    # (matches shallow domestic drinking-water screens in Hoback/Fish Creek/South Park)
                    swl = props.get("static_water_level_ft")
                    dtw = float(swl) if (swl is not None and 0.0 <= float(swl) <= td_val) else min(15.0, td_val * 0.4)
                    sub_bot_m = max(1.0, (td_val - dtw) * 0.3048)
                    sub_top_m = max(0.0, sub_bot_m - 4.5)
                    o1 = max(0.0, min(sub_bot_m, 6.0) - max(sub_top_m, 0.0))
                    o2 = max(0.0, min(sub_bot_m, 25.0) - max(sub_top_m, 6.0))
                    o3 = max(0.0, min(sub_bot_m, 65.0) - max(sub_top_m, 25.0))
                    tot = max(o1 + o2 + o3, 1e-6)
                    dw_xy.append((wx, wy))
                    dw_w123.append((o1 / tot, o2 / tot, o3 / tot))
        tree = cKDTree(np.asarray(dw_xy, dtype=np.float64))
        dists, idxs = tree.query(np.column_stack([XX100.ravel(), YY100.ravel()]), k=16)
        kern = np.exp(-0.5 * (dists / 800.0) ** 2) + 1e-3 / (1.0 + (dists / 800.0) ** 2)
        kern /= kern.sum(axis=1, keepdims=True)
        wf = np.einsum("ij,ijk->ik", kern.astype(np.float32), np.asarray(dw_w123, dtype=np.float32)[idxs])
        self.ws_weights_100 = wf.T.reshape(3, self.nrow, self.ncol).astype(np.float32)

        # Pre-sample steady emission schedule across n_steps (uniform births/step over 40 yrs)
        self.births_per_step = self.n_particles // self.n_steps
        self.n_total_emit = self.births_per_step * self.n_steps
        # Sample source indices proportional to base annual mass
        probs = self.src_kg_yr / self.src_kg_yr.sum()
        rng = np.random.default_rng(20261215)
        s_idx = rng.choice(len(self.src_x), size=self.n_total_emit, replace=True, p=probs)
        bx = (self.src_x[s_idx] + rng.normal(0.0, 22.0, size=self.n_total_emit)).astype(np.float32)
        by = (self.src_y[s_idx] + rng.normal(0.0, 22.0, size=self.n_total_emit)).astype(np.float32)
        self.birth_x_t = torch.from_numpy(bx).to(device)
        self.birth_y_t = torch.from_numpy(by).to(device)
        self.birth_is_septic_t = torch.from_numpy(self.src_is_septic[s_idx]).to(device)
        # Base mass per particle in GRAMS of NO3-N emitted during one dt_days step:
        # Total mass/step (g) = sum(src_kg_yr) * 1000 * (dt_days / 365.25), split across births_per_step
        self.base_g_per_particle = float(self.src_kg_yr.sum() * 1000.0 * (self.dt_days / 365.25) / self.births_per_step)
        # Mild IST for NO3- (beta=0.08, k_im=1/365 d^-1)
        k_im = 1.0 / 365.0
        k_mi = 0.08 * k_im
        lam = k_mi + k_im
        ome = 1.0 - math.exp(-lam * self.dt_days)
        self.p34 = float((k_mi / lam) * ome)
        self.p43 = float((k_im / lam) * ome)

    @torch.no_grad()
    def run_member(
        self,
        qx_4q: torch.Tensor,
        qy_4q: torch.Tensor,
        qz_4q: torch.Tensor,
        h_l1_4q: torch.Tensor,
        sat_l1_4q: torch.Tensor,
        q_riv_4q: torch.Tensor,
        septic_n_load_mult: float = 1.0,
        denit_k_mult: float = 1.0,
        seed: int = 20261215,
    ) -> dict[str, Any]:
        """Run 40-year 3D Valley Nitrate RWPT+Denitrification on member's 4Q velocity cycle."""
        device = self.device
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        vx_4 = qx_4q * self.inv_ne_t.unsqueeze(0)
        vy_4 = qy_4q * self.inv_ne_t.unsqueeze(0)
        vz_4 = qz_4q * self.inv_ne_t.unsqueeze(0)

        vel_4 = torch.empty((4, self.nlay * self.nrow * self.ncol, 4), dtype=torch.float32, device=device)
        vmag_4 = torch.empty((4, self.nlay * self.nrow * self.ncol), dtype=torch.float32, device=device)
        z_mid_4 = torch.empty((4, self.nrow * self.ncol, self.nlay), dtype=torch.float32, device=device)
        q_riv_map_4 = torch.zeros((4, self.nrow, self.ncol), dtype=torch.float32, device=device)
        for qi4 in range(4):
            act_s = self.act_f_t.clone()
            act_s[0] = act_s[0] * (sat_l1_4q[qi4] > 1e-3).float()
            vel_4[qi4, :, 0] = vx_4[qi4].reshape(-1)
            vel_4[qi4, :, 1] = vy_4[qi4].reshape(-1)
            vel_4[qi4, :, 2] = vz_4[qi4].reshape(-1)
            vel_4[qi4, :, 3] = act_s.reshape(-1)
            vmag_4[qi4] = torch.sqrt(vel_4[qi4, :, 0] ** 2 + vel_4[qi4, :, 1] ** 2 + vel_4[qi4, :, 2] ** 2)
            z_mid_4[qi4] = self.z_mid_static
            hl1_f = h_l1_4q[qi4].reshape(-1)
            z_wt_c = torch.minimum(self.top_t, torch.maximum(hl1_f, self.botm_t[0] + 0.2))
            z_mid_4[qi4, :, 0] = 0.5 * (z_wt_c + self.botm_t[0])
            q_riv_map_4[qi4, self.riv_r_t, self.riv_c_t] = q_riv_4q[qi4]

        q_riv_flat_4 = q_riv_map_4.reshape(4, -1)
        h_l1_flat_4 = h_l1_4q.reshape(4, -1)
        k_den_flat = self.k_den_base_t * float(denit_k_mult)

        N = self.n_total_emit
        px = self.birth_x_t.clone()
        py = self.birth_y_t.clone()
        pz = torch.zeros(N, dtype=torch.float32, device=device)
        # Soil-zone attenuation (~20% baseline vadose N loss scaled slightly by denit_k_mult)
        soil_tx = float(math.exp(-0.22 * math.sqrt(max(denit_k_mult, 0.1))))
        pw = torch.where(
            self.birth_is_septic_t,
            torch.full((N,), self.base_g_per_particle * float(septic_n_load_mult) * soil_tx, dtype=torch.float32, device=device),
            torch.full((N,), self.base_g_per_particle * (0.5 + 0.5 * float(septic_n_load_mult)) * soil_tx, dtype=torch.float32, device=device),
        )
        state = torch.zeros(N, dtype=torch.int8, device=device)  # 0=unborn, 3=mobile, 4=immobile, 5=riv, 6=ghb

        # Accumulate final 2 years (last 73 steps = 8 quarters) for smooth 2026 equilibrium snapshot
        ncell = self.nrow * self.ncol
        acc_g_l1 = torch.zeros(ncell, dtype=torch.float32, device=device)
        acc_g_l2 = torch.zeros(ncell, dtype=torch.float32, device=device)
        acc_g_l3 = torch.zeros(ncell, dtype=torch.float32, device=device)
        snap_start = self.n_steps - 73
        n_snaps = 0

        x_lo_dom = self.x0 - 49.0
        x_hi_dom = self.x0 + (self.ncol - 1) * self.dx + 49.0
        y_lo_dom = self.y0 - (self.nrow - 1) * self.dy - 49.0
        y_hi_dom = self.y0 + 49.0
        dt = self.dt_days
        half_dt = 0.5 * dt
        dm2 = 2.0 * 5.0e-5 * dt

        n_emitted = 0
        for step in range(self.n_steps):
            qi4 = int((step * dt) / 91.3125) & 3
            vel_sp = vel_4[qi4]
            vmag_sp = vmag_4[qi4]
            z_mid_sp = z_mid_4[qi4]
            h_l1_sp = h_l1_flat_4[qi4]
            q_riv_sp = q_riv_flat_4[qi4]

            # Emit new batch right into upper saturated water-table mixing zone (0..6 m below WT)
            e0 = n_emitted
            e1 = n_emitted + self.births_per_step
            c_e = torch.round((px[e0:e1] - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
            r_e = torch.round((self.y0 - py[e0:e1]) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
            rc_e = r_e * self.ncol + c_e
            wt_e = torch.minimum(self.top_t[rc_e], torch.maximum(h_l1_sp[rc_e], self.botm_t[0, rc_e] + 0.5))
            mix_d = (wt_e - self.botm_t[1, rc_e] - 1.0).clamp(min=1.0, max=6.0)
            pz[e0:e1] = wt_e - torch.rand(self.births_per_step, device=device) * mix_d
            state[e0:e1] = 3
            n_emitted = e1

            st = state[:n_emitted]
            x = px[:n_emitted]
            y = py[:n_emitted]
            z = pz[:n_emitted]
            w_g = pw[:n_emitted]

            idx3 = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
            n3 = int(idx3.numel())
            if n3 > 0:
                x3, y3, z3 = x[idx3], y[idx3], z[idx3]
                cf1 = ((x3 - self.x0) / self.dx).clamp(0.0, self.ncol - 1.001)
                rf1 = ((self.y0 - y3) / self.dy).clamp(0.0, self.nrow - 1.001)
                c1_i = torch.round(cf1).clamp(0, self.ncol - 1).to(torch.int64)
                r1_i = torch.round(rf1).clamp(0, self.nrow - 1).to(torch.int64)
                rc1_i = r1_i * self.ncol + c1_i
                kf1, k1_i = pfas_mod.compute_kf(z3, rc1_i, z_mid_sp)
                flat1 = k1_i * self.stride_k + rc1_i

                vx1, vy1, vz1 = pfas_mod.trilinear_vel_4(vel_sp, cf1, rf1, kf1, self.nrow, self.ncol)
                xm = (x3 + vx1 * half_dt).clamp(x_lo_dom, x_hi_dom)
                ym = (y3 + vy1 * half_dt).clamp(y_lo_dom, y_hi_dom)
                zm = z3 + vz1 * half_dt

                cfm = ((xm - self.x0) / self.dx).clamp(0.0, self.ncol - 1.001)
                rfm = ((self.y0 - ym) / self.dy).clamp(0.0, self.nrow - 1.001)
                cm_i = torch.round(cfm).clamp(0, self.ncol - 1).to(torch.int64)
                rm_i = torch.round(rfm).clamp(0, self.nrow - 1).to(torch.int64)
                rcm_i = rm_i * self.ncol + cm_i
                kfm, _ = pfas_mod.compute_kf(zm, rcm_i, z_mid_sp)
                vx2, vy2, vz2 = pfas_mod.trilinear_vel_4(vel_sp, cfm, rfm, kfm, self.nrow, self.ncol)

                vmag = torch.sqrt(vx2 * vx2 + vy2 * vy2 + vz2 * vz2)
                vh = torch.sqrt(vx2 * vx2 + vy2 * vy2)
                step_d = vmag * dt

                # Local scale dispersivity (aL=6 m, aTH=0.8 m, aTV=0.06 m — matching Hoback/SP/FC models)
                sL = torch.sqrt(2.0 * 6.0 * step_d + dm2)
                sTH = torch.sqrt(2.0 * 0.8 * step_d + dm2)
                sTV = torch.sqrt(2.0 * 0.06 * step_d + dm2)

                inv_vm = torch.where(vmag > 1e-7, 1.0 / vmag.clamp(min=1e-7), torch.zeros_like(vmag))
                inv_vh = torch.where(vh > 1e-7, 1.0 / vh.clamp(min=1e-7), torch.zeros_like(vh))
                e1x = torch.where(vmag > 1e-7, vx2 * inv_vm, torch.ones_like(vx2))
                e1y = torch.where(vmag > 1e-7, vy2 * inv_vm, torch.zeros_like(vy2))
                e1z = torch.where(vmag > 1e-7, vz2 * inv_vm, torch.zeros_like(vz2))
                e2x = torch.where(vh > 1e-7, -vy2 * inv_vh, torch.zeros_like(vx2))
                e2y = torch.where(vh > 1e-7, vx2 * inv_vh, torch.ones_like(vy2))
                e3x = -e1z * e2y
                e3y = e1z * e2x
                e3z = e1x * e2y - e1y * e2x

                z1 = torch.randn(n3, device=device) * sL
                z2 = torch.randn(n3, device=device) * sTH
                z3_r = torch.randn(n3, device=device) * sTV

                xn = x3 + vx2 * dt + z1 * e1x + z2 * e2x + z3_r * e3x
                yn = y3 + vy2 * dt + z1 * e1y + z2 * e2y + z3_r * e3y
                zn = z3 + vz2 * dt + z1 * e1z + z3_r * e3z

                # Reject bedrock wall / inactive crossings
                oob = (xn < x_lo_dom) | (xn > x_hi_dom) | (yn < y_lo_dom) | (yn > y_hi_dom)
                cn2 = torch.round((xn - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                rn2 = torch.round((self.y0 - yn) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                rcn2 = rn2 * self.ncol + cn2
                _, kn2 = pfas_mod.compute_kf(zn, rcn2, z_mid_sp)
                flat_n2 = kn2 * self.stride_k + rcn2
                bad = oob | (~self.act_flat[flat_n2]) | ((~self.is_bedrock_flat[flat1]) & self.is_bedrock_flat[flat_n2])
                if bad.any():
                    xn = torch.where(bad, x3, xn)
                    yn = torch.where(bad, y3, yn)
                    zn = torch.where(bad, z3, zn)
                    cn2 = torch.where(bad, c1_i, cn2)
                    rn2 = torch.where(bad, r1_i, rn2)
                    rcn2 = rn2 * self.ncol + cn2

                z_top_cap = torch.minimum(self.top_t[rcn2], torch.maximum(h_l1_sp[rcn2], self.botm_t[0, rcn2] + 0.2))
                z_bot_cap = self.botm_t[5, rcn2] + 0.5
                zn = torch.where(zn > z_top_cap, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                zn = torch.where(zn < z_bot_cap, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                x[idx3], y[idx3], z[idx3] = xn, yn, zn

                # First-order denitrification (enhanced in shallow riparian/wetland/till zones)
                d_below_wt = (z_top_cap - zn).clamp(min=0.0)
                depth_fac = torch.where(d_below_wt < 15.0, torch.ones_like(d_below_wt), torch.full_like(d_below_wt, 0.35))
                w_g[idx3] = w_g[idx3] * torch.exp(-k_den_flat[rcn2] * depth_fac * dt)

                # Gaining RIV capture (with FIXED is_gaining_reach: 1,2,4,5,6,8)
                qr_p = q_riv_sp[rcn2]
                b0_p = self.botm_t[0, rcn2]
                rg_p = self.riv_group_t[rcn2]
                is_gr = (rg_p == 1) | (rg_p == 2) | (rg_p == 4) | (rg_p == 5) | (rg_p == 6) | (rg_p == 8)
                in_gain = (qr_p < -1e-3) & ((is_gr & (zn >= b0_p - 2.0)) | ((~is_gr) & (zn >= z_top_cap - 3.0)))
                if in_gain.any():
                    dz_s1 = (z_top_cap - b0_p).clamp(min=2.0)
                    vp1 = 10000.0 * dz_s1 * self.ne_l1_flat[rcn2]
                    p_cap = 1.0 - torch.exp(qr_p.clamp(max=0.0) * dt / vp1)
                    p_cap = torch.where(is_gr, torch.where(zn >= b0_p, p_cap, 0.30 * p_cap), 0.25 * p_cap)
                    cap = in_gain & (torch.rand(n3, device=device) < p_cap)
                    if cap.any():
                        st[idx3[cap]] = 5

                out_s = (rn2 >= self.nrow - 2) & (st[idx3] == 3)
                if out_s.any():
                    st[idx3[out_s]] = 6

            # Weak IST switching
            m34 = (st == 3) | (st == 4)
            if m34.any():
                idx34 = torch.nonzero(m34, as_tuple=False).squeeze(1)
                u34 = torch.rand(idx34.shape[0], device=device)
                st34 = st[idx34]
                to_im = (st34 == 3) & (u34 < self.p34)
                to_mb = (st34 == 4) & (u34 < self.p43)
                if to_im.any():
                    st[idx34[to_im]] = 4
                if to_mb.any():
                    st[idx34[to_mb]] = 3

            # Accumulate final 2 years (WT-relative horizons L1: 0-6m, L2: 6-25m, L3: 25-65m)
            if step >= snap_start:
                n_snaps += 1
                mob = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                if mob.numel() > 0:
                    xm, ym, zm, wm_g = x[mob], y[mob], z[mob], w_g[mob]
                    cm = torch.round((xm - self.x0) / self.dx).clamp(0, self.ncol - 1).to(torch.int64)
                    rm = torch.round((self.y0 - ym) / self.dy).clamp(0, self.nrow - 1).to(torch.int64)
                    rcm = rm * self.ncol + cm
                    wt_m_p = torch.minimum(self.top_t[rcm], torch.maximum(h_l1_sp[rcm], self.botm_t[0, rcm] + 0.2))
                    d_wt = (wt_m_p - zm).clamp(min=0.0)
                    m_l1 = d_wt < 6.0
                    m_l2 = (d_wt >= 6.0) & (d_wt < 25.0)
                    m_l3 = (d_wt >= 25.0) & (d_wt < 65.0)
                    if m_l1.any():
                        acc_g_l1.scatter_add_(0, rcm[m_l1], wm_g[m_l1])
                    if m_l2.any():
                        acc_g_l2.scatter_add_(0, rcm[m_l2], wm_g[m_l2])
                    if m_l3.any():
                        acc_g_l3.scatter_add_(0, rcm[m_l3], wm_g[m_l3])

        div = max(float(n_snaps), 1.0)
        ne_eff = np.maximum(self.ne_3d[0], 0.12).astype(np.float32)
        ok_aq = self.act2d & (~self.butte_mask) & (self.zone_id[0] != 9)
        vp1 = 10000.0 * 6.0 * ne_eff
        vp2 = 10000.0 * 19.0 * np.maximum(self.ne_3d[1], 0.12).astype(np.float32)
        vp3 = 10000.0 * 40.0 * np.maximum(self.ne_3d[2], 0.10).astype(np.float32)

        c1 = np.where(ok_aq, (acc_g_l1.reshape(self.nrow, self.ncol).cpu().numpy() / div) / vp1, 0.0)
        c2 = np.where(ok_aq, (acc_g_l2.reshape(self.nrow, self.ncol).cpu().numpy() / div) / vp2, 0.0)
        c3 = np.where(ok_aq, (acc_g_l3.reshape(self.nrow, self.ncol).cpu().numpy() / div) / vp3, 0.0)

        # Mild 0.6-cell Gaussian anti-speckle smoothing + ambient background 0.14 mg/L
        c1_s = np.where(ok_aq, gaussian_filter(c1, sigma=0.60) + self.BG_NO3_MGL, 0.0).astype(np.float32)
        c2_s = np.where(ok_aq, gaussian_filter(c2, sigma=0.60) + self.BG_NO3_MGL, 0.0).astype(np.float32)
        c3_s = np.where(ok_aq, gaussian_filter(c3, sigma=0.60) + self.BG_NO3_MGL, 0.0).astype(np.float32)
        c_ws = (
            self.ws_weights_100[0] * c1_s
            + self.ws_weights_100[1] * c2_s
            + self.ws_weights_100[2] * c3_s
        ).astype(np.float32)
        c_upper = np.maximum(c1_s, c_ws)

        return {
            "no3_l1_mgl": c1_s,
            "no3_ws_mgl": c_ws,
            "no3_upper_mgl": c_upper,
        }


# =============================================================================
# 5. Posterior Weighting, Blind Coverage, Regional Summaries & Next-20 Optimizer
# =============================================================================

def compute_posterior_weights_zero_leakage(
    h_usgs_dev: np.ndarray,      # (M, N_u_dev) ft
    obs_usgs_dev: np.ndarray,    # (N_u_dev,) ft
    h_wseo_dev: np.ndarray,      # (M, N_w_dev) ft
    obs_wseo_dev: np.ndarray,    # (N_w_dev,) ft
    stream_fluxes: list[dict[str, float]],
    jac_grads: np.ndarray,       # (M,)
    converged: np.ndarray,       # (M,) bool
    target_ess: float = 24.0,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Compute tempered GLUE weights strictly on inner_train + inner_val + paired-gauge rivers."""
    M = h_usgs_dev.shape[0]
    nll = np.zeros(M, dtype=np.float64)

    def _huber_mean(err: np.ndarray, delta: float) -> float:
        a = np.abs(err)
        return float(np.mean(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

    # Empirical paired-gauge river consistency windows (cfs, + losing / - gaining)
    riv_targets = [
        ("snake_upper", 35.0, 22.0),       # 15..55 cfs losing
        ("snake_lower", -190.0, 75.0),     # -270..-100 cfs gaining
        ("gros_ventre", 130.0, 38.0),      # 80..170 cfs losing
        ("fish_creek", -55.0, 24.0),       # -80..-25 cfs gaining
        ("flat_creek_lower", -52.0, 15.0), # -65..-35 cfs gaining
        ("spring_creek", -22.0, 14.0),     # -40..-5 cfs gaining
    ]

    for i in range(M):
        if not converged[i]:
            nll[i] = 1e9
            continue
        eu = h_usgs_dev[i] - obs_usgs_dev
        ew = h_wseo_dev[i] - obs_wseo_dev
        # Normalize each component so heads & river fluxes are well-balanced
        lu = _huber_mean(eu, 12.0) / (8.0 ** 2)
        lw = _huber_mean(ew, 15.0) / (10.0 ** 2)
        sf = stream_fluxes[i]
        lriv = sum(((sf.get(k, tgt) - tgt) / sd) ** 2 for k, tgt, sd in riv_targets) / len(riv_targets)
        ljac = ((float(jac_grads[i]) - 0.0068) / 0.0014) ** 2
        nll[i] = 1.6 * lu + 1.4 * lw + 0.75 * lriv + 0.35 * ljac

    valid = converged & np.isfinite(nll)
    n_valid = int(valid.sum())
    assert n_valid >= min(20, M), f"Too few converged ensemble members ({n_valid})!"
    nll_shift = nll - np.min(nll[valid])

    def _weights_for_T(T: float) -> tuple[np.ndarray, float]:
        lw = np.where(valid, -nll_shift / T, -1e9)
        lw -= np.max(lw)
        w = np.exp(lw)
        w = np.where(valid, w, 0.0)
        w /= w.sum()
        ess = float(1.0 / np.sum(w * w))
        return w, ess

    # Bisection on log10(T) to hit ESS == target_ess (clamped to valid range)
    tgt = min(target_ess, float(n_valid) - 1.0)
    lo, hi = -4.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, ess_m = _weights_for_T(10.0 ** mid)
        if ess_m < tgt:
            lo = mid
        else:
            hi = mid
    T_opt = 10.0 ** (0.5 * (lo + hi))
    w_opt, ess_opt = _weights_for_T(T_opt)
    return w_opt, float(T_opt), float(ess_opt), nll


def build_valley_region_masks(ctx: dict[str, Any]) -> dict[str, np.ndarray]:
    """Define clean, non-overlapping & named valley region masks on (490, 355) for uncertainty reporting."""
    act = ctx["act2d"].astype(bool)
    lon = ctx["lon_grid"]
    lat = ctx["lat_grid"]
    z0 = ctx["zone"][0]
    top = ctx["top"]
    z_rf = ctx["z_riv_floor"]

    alluv = act & np.isin(z0, [1, 2, 3, 7, 8])
    foothill = act & (np.isin(z0, [5, 6, 9]) | (top > z_rf + 65.0))
    bench_drift = act & (z0 == 4) & (~foothill)

    airport_sg = act & (lon >= -110.80) & (lon <= -110.69) & (lat >= 43.54) & (lat <= 43.65) & alluv
    west_bank = act & (lon >= -110.92) & (lon <= -110.80) & (lat >= 43.46) & (lat <= 43.61) & alluv
    south_park = act & (lon >= -110.84) & (lon <= -110.73) & (lat >= 43.38) & (lat <= 43.47) & alluv
    hoback = act & (lon >= -110.80) & (lon <= -110.71) & (lat >= 43.29) & (lat <= 43.37) & alluv

    return {
        "Valley Floor (Alluvium)": alluv,
        "Airport / Spring Gulch": airport_sg,
        "West Bank / Wilson": west_bank,
        "South Park": south_park,
        "Hoback Junction": hoback,
        "Benches / Glacial Drift": bench_drift,
        "Foothills / Bedrock": foothill,
    }


def build_nitrate_subregions(ctx: dict[str, Any]) -> dict[str, np.ndarray]:
    act = ctx["act2d"].astype(bool) & (~ctx["butte_mask"].astype(bool)) & (ctx["zone"][0] != 9)
    lon = ctx["lon_grid"]
    lat = ctx["lat_grid"]
    return {
        "Hoback Junction": act & (lon >= -110.78) & (lon <= -110.72) & (lat >= 43.30) & (lat <= 43.36),
        "South Park / Pub Place": act & (lon >= -110.83) & (lon <= -110.74) & (lat >= 43.38) & (lat <= 43.46),
        "Wilson / Fish Creek": act & (lon >= -110.90) & (lon <= -110.81) & (lat >= 43.47) & (lat <= 43.60),
        "Downtown / Flat Creek": act & (lon >= -110.81) & (lon <= -110.72) & (lat >= 43.46) & (lat <= 43.52),
        "Moose / Airport": act & (lon >= -110.78) & (lon <= -110.68) & (lat >= 43.55) & (lat <= 43.68),
    }


def optimize_next20_targets(
    ctx: dict[str, Any],
    weights: np.ndarray,
    h_wt_all_m: np.ndarray,        # (M, 490, 355)
    h_spread_ft: np.ndarray,       # (490, 355)
    az_circ_std_deg: np.ndarray,   # (490, 355)
    pfas_all_50: np.ndarray,       # (M, 680, 400)
    pfas_prob4_50: np.ndarray,     # (680, 400)
    pfas_prob10_50: np.ndarray,    # (680, 400)
    pfas_p50_50: np.ndarray,       # (680, 400)
    pfas_p90_50: np.ndarray,       # (680, 400)
    wb_max_pfas_m: np.ndarray,     # (M,)
    no3_all_100: np.ndarray,       # (M, 490, 355)
    no3_prob2_100: np.ndarray,     # (490, 355)
    no3_prob5_100: np.ndarray,     # (490, 355)
    no3_prob10_100: np.ndarray,    # (490, 355)
    no3_p50_100: np.ndarray,       # (490, 355)
    no3_p90_100: np.ndarray,       # (490, 355)
    xc_50: np.ndarray,
    yc_50: np.ndarray,
) -> dict[str, Any]:
    """Compute strictly PII-free Top-20 Well-Testing Targets on 1 km x 1 km UTM cells."""
    tr_wgs_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    tr_utm_wgs = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
    jx_c, jy_c = tr_wgs_utm.transform(-110.7376, 43.6039)

    # Load domestic/public wells strictly PII-free (permit_id, coords, sanitized road corridor ONLY)
    wseo_geo = json.loads(WELLS_GEOJSON.read_text(encoding="utf-8"))
    dom_wells: list[dict[str, Any]] = []
    for feat in wseo_geo["features"]:
        props = feat.get("properties") or {}
        uses_str = str(props.get("uses") or "").upper()
        if not any(k in uses_str for k in ("DOM", "MUN", "PUB")):
            continue
        lon, lat = feat["geometry"]["coordinates"][:2]
        ux, uy = tr_wgs_utm.transform(float(lon), float(lat))
        dom_wells.append({
            "x": ux,
            "y": uy,
            "lon": float(lon),
            "lat": float(lat),
            "permit_id": str(props.get("wr_number") or f"P{props.get('permit_no', '')}"),
            "road": sanitize_road_corridor(props.get("address")),
            "area": str(props.get("area") or "valley"),
        })
    dw_xy = np.array([[w["x"], w["y"]] for w in dom_wells], dtype=np.float64)
    dw_tree = cKDTree(dw_xy)

    # 1 km x 1 km UTM grid cells covering the 490 x 355 100 m model domain (10x10 blocks)
    nrow, ncol = ctx["nrow"], ctx["ncol"]
    xc, yc = ctx["xc"], ctx["yc"]
    act2d = ctx["act2d"].astype(bool) & (~ctx["butte_mask"].astype(bool)) & (ctx["zone"][0] != 9)
    nb_r = nrow // 10  # 49
    nb_c = ncol // 10  # 35

    w_norm = weights / weights.sum()
    y_wb = np.log10(1.0 + wb_max_pfas_m)
    y_wb_mean = float(np.sum(w_norm * y_wb))
    var_y_wb = float(np.sum(w_norm * (y_wb - y_wb_mean) ** 2))
    sigma_m_pfas = 0.15  # log10(1+ppt) lab/sampling noise floor

    # Valley-wide plume scalar for head/flow covariance VOI: normalized West Bank PFAS + valley high-NO3 area
    no3_high_area = np.sum(no3_all_100 >= 2.0, axis=(1, 2)).astype(np.float64)
    y_no3 = (no3_high_area - np.sum(w_norm * no3_high_area)) / max(float(np.sqrt(np.sum(w_norm * (no3_high_area - np.sum(w_norm * no3_high_area)) ** 2))), 1e-6)
    y_pfas_z = (y_wb - y_wb_mean) / max(math.sqrt(var_y_wb), 1e-6)

    def _area_label(lon_c: float, lat_c: float) -> str:
        if lat_c < 43.37:
            return "Hoback Junction"
        if lat_c < 43.465 and lon_c > -110.835:
            return "South Park / Hwy 89"
        if lon_c < -110.805 and lat_c >= 43.465 and lat_c <= 43.61:
            return "West Bank / Wilson"
        if lat_c >= 43.54 and lon_c >= -110.805:
            return "Airport / Spring Gulch / Moose"
        if lat_c >= 43.465 and lat_c < 43.54 and lon_c >= -110.805:
            return "Jackson / Flat Creek"
        return "Valley Fringe"

    pfas_candidates: list[dict[str, Any]] = []
    no3_candidates: list[dict[str, Any]] = []
    head_candidates: list[dict[str, Any]] = []

    for br in range(nb_r):
        r0, r1 = br * 10, min(nrow, (br + 1) * 10)
        for bc in range(nb_c):
            c0, c1 = bc * 10, min(ncol, (bc + 1) * 10)
            sub_act = act2d[r0:r1, c0:c1]
            if int(sub_act.sum()) < 20:
                continue

            ux_c = float(np.mean(xc[c0:c1]))
            uy_c = float(np.mean(yc[r0:r1]))
            lon_c, lat_c = tr_utm_wgs.transform(ux_c, uy_c)
            cell_id = f"UTM1KM_E{int(math.floor(ux_c / 1000.0))}_N{int(math.floor(uy_c / 1000.0))}"

            idxs_1km = dw_tree.query_ball_point([ux_c, uy_c], r=1000.0)
            n_dom_1km = len(idxs_1km)
            if n_dom_1km == 0:
                continue

            roads = Counter(dom_wells[j]["road"] for j in idxs_1km)
            top_road = roads.most_common(1)[0][0]
            # Sort nearest 3 permit IDs deterministically
            d_near = sorted((math.hypot(dom_wells[j]["x"] - ux_c, dom_wells[j]["y"] - uy_c), dom_wells[j]["permit_id"]) for j in idxs_1km)
            sample_permits = [pid for _, pid in d_near[:3]]
            region_name = _area_label(lon_c, lat_c)
            exp_wt = math.log2(2.0 + n_dom_1km)

            # --- 1. PFAS Candidate (exclude monitored JAC apron < 1.0 km) ---
            dist_jac_km = math.hypot(ux_c - jx_c, uy_c - jy_c) / 1000.0
            if dist_jac_km >= 1.0 and X_MIN_50 <= ux_c < X_MAX_50 and Y_MIN_50 <= uy_c < Y_MAX_50:
                c50_0 = int(np.clip(math.floor((ux_c - 500.0 - X_MIN_50) / DX_50), 0, NX_50 - 1))
                c50_1 = int(np.clip(math.ceil((ux_c + 500.0 - X_MIN_50) / DX_50), c50_0 + 1, NX_50))
                r50_0 = int(np.clip(math.floor((Y_MAX_50 - (uy_c + 500.0)) / DX_50), 0, NY_50 - 1))
                r50_1 = int(np.clip(math.ceil((Y_MAX_50 - (uy_c - 500.0)) / DX_50), r50_0 + 1, NY_50))

                # Cell-level representative concentration per member (90th percentile across 1 km block to avoid single-pixel artifacts)
                sub_pfas_m = np.percentile(pfas_all_50[:, r50_0:r50_1, c50_0:c50_1], 90, axis=(1, 2))
                p4 = float(np.sum(w_norm * (sub_pfas_m >= 4.0)))
                p10 = float(np.sum(w_norm * (sub_pfas_m >= 10.0)))
                pfas_p50 = weighted_quantile_1d(sub_pfas_m, w_norm, 0.50)
                pfas_p90 = weighted_quantile_1d(sub_pfas_m, w_norm, 0.90)

                if p4 >= 0.01 or pfas_p90 >= 1.5:
                    hb4 = float(binary_entropy(np.array([p4]))[0])
                    score_pfas = hb4 * exp_wt

                    # Ensemble covariance VOI for West Bank / Snake River crossing risk
                    x_c = np.log10(1.0 + sub_pfas_m)
                    x_mean = float(np.sum(w_norm * x_c))
                    var_x = float(np.sum(w_norm * (x_c - x_mean) ** 2))
                    cov_xy = float(np.sum(w_norm * (x_c - x_mean) * (y_wb - y_wb_mean)))
                    voi_wb_frac = (cov_xy * cov_xy) / ((var_x + sigma_m_pfas ** 2) * max(var_y_wb, 1e-9)) if var_y_wb > 1e-9 else 0.0
                    voi_wb_pct = round(100.0 * float(np.clip(voi_wb_frac, 0.0, 1.0)), 2)

                    pfas_candidates.append({
                        "cell_id": cell_id,
                        "region": region_name,
                        "road_corridor": top_road,
                        "lat": round(lat_c, 5),
                        "lon": round(lon_c, 5),
                        "dist_jac_km": round(dist_jac_km, 2),
                        "n_dom_wells_1km": n_dom_1km,
                        "sample_permit_ids": sample_permits,
                        "p_ge_4ppt": round(p4, 4),
                        "p_ge_10ppt": round(p10, 4),
                        "p50_ppt": round(pfas_p50, 2),
                        "p90_ppt": round(pfas_p90, 2),
                        "entropy_bits": round(hb4, 4),
                        "score": round(score_pfas, 4),
                        "west_bank_voi_pct": voi_wb_pct,
                    })

            # --- 2. Nitrate Candidate ---
            sub_no3_m = np.percentile(no3_all_100[:, r0:r1, c0:c1][:, sub_act], 90, axis=1)
            pn2 = float(np.sum(w_norm * (sub_no3_m >= 2.0)))
            pn5 = float(np.sum(w_norm * (sub_no3_m >= 5.0)))
            pn10 = float(np.sum(w_norm * (sub_no3_m >= 10.0)))
            n_p50 = weighted_quantile_1d(sub_no3_m, w_norm, 0.50)
            n_p90 = weighted_quantile_1d(sub_no3_m, w_norm, 0.90)
            if pn2 >= 0.01 or pn10 >= 0.005 or n_p90 >= 1.5:
                hb2 = float(binary_entropy(np.array([pn2]))[0])
                hb10 = float(binary_entropy(np.array([pn10]))[0])
                score_no3 = hb2 * exp_wt + hb10
                no3_candidates.append({
                    "cell_id": cell_id,
                    "region": region_name,
                    "road_corridor": top_road,
                    "lat": round(lat_c, 5),
                    "lon": round(lon_c, 5),
                    "n_dom_wells_1km": n_dom_1km,
                    "sample_permit_ids": sample_permits,
                    "p_ge_2mgl": round(pn2, 4),
                    "p_ge_5mgl": round(pn5, 4),
                    "p_ge_10mgl": round(pn10, 4),
                    "p50_mgl": round(n_p50, 2),
                    "p90_mgl": round(n_p90, 2),
                    "entropy_2mgl_bits": round(hb2, 4),
                    "entropy_10mgl_bits": round(hb10, 4),
                    "score": round(score_no3, 4),
                })

            # --- 3. Groundwater Head / Flow-Direction Candidate (wet alluvial/terrace/drift aquifer cells only) ---
            sub_aq = sub_act & np.isin(ctx["zone"][0, r0:r1, c0:c1], [1, 2, 3, 4, 7, 8]) & (az_circ_std_deg[r0:r1, c0:c1] <= 180.0)
            if int(sub_aq.sum()) >= 20 and n_dom_1km >= 5:
                h_sp_cell = float(np.nanmedian(h_spread_ft[r0:r1, c0:c1][sub_aq]))
                az_cell = float(np.nanmedian(np.clip(az_circ_std_deg[r0:r1, c0:c1][sub_aq], 0.0, 180.0)))
                h_m_vec = np.nanmean(h_wt_all_m[:, r0:r1, c0:c1][:, sub_aq], axis=1) * M_TO_FT
                h_mu = float(np.sum(w_norm * h_m_vec))
                h_sd = math.sqrt(max(float(np.sum(w_norm * (h_m_vec - h_mu) ** 2)), 1e-9))
                corr_pfas = abs(float(np.sum(w_norm * ((h_m_vec - h_mu) / h_sd) * y_pfas_z))) if var_y_wb > 1e-9 else 0.0
                corr_no3 = abs(float(np.sum(w_norm * ((h_m_vec - h_mu) / h_sd) * y_no3)))
                plume_cov_wt = 1.0 + 0.5 * max(corr_pfas, corr_no3)
                score_head = h_sp_cell * (1.0 + az_cell / 30.0) * exp_wt * plume_cov_wt
                head_candidates.append({
                    "cell_id": cell_id,
                    "region": region_name,
                    "road_corridor": top_road,
                    "lat": round(lat_c, 5),
                    "lon": round(lon_c, 5),
                    "n_dom_wells_1km": n_dom_1km,
                    "sample_permit_ids": sample_permits,
                    "h_p10_p90_spread_ft": round(h_sp_cell, 2),
                    "az_circ_std_deg": round(az_cell, 2),
                    "plume_corr_pfas": round(corr_pfas, 3),
                    "plume_corr_no3": round(corr_no3, 3),
                    "score": round(score_head, 2),
                })

    pfas_top20 = sorted(pfas_candidates, key=lambda d: (-d["score"], -d["west_bank_voi_pct"]))[:20]
    for rk, item in enumerate(pfas_top20, 1):
        item["rank"] = rk

    pfas_west_bank_voi_top10 = sorted(pfas_candidates, key=lambda d: (-d["west_bank_voi_pct"], -d["score"]))[:10]
    for rk, item in enumerate(pfas_west_bank_voi_top10, 1):
        item["voi_rank"] = rk

    no3_top20 = sorted(no3_candidates, key=lambda d: -d["score"])[:20]
    for rk, item in enumerate(no3_top20, 1):
        item["rank"] = rk

    head_top20 = sorted(head_candidates, key=lambda d: -d["score"])[:20]
    for rk, item in enumerate(head_top20, 1):
        item["rank"] = rk

    return {
        "generated_at": utc_now_iso(),
        "privacy_guarantee": "Strict zero-PII: 1 km UTM cells, anonymized road corridors (street numbers stripped), well counts, and public WSEO permit_id references only.",
        "n_candidate_cells": {
            "pfas": len(pfas_candidates),
            "nitrate": len(no3_candidates),
            "head_flow": len(head_candidates),
        },
        "top20_pfas": pfas_top20,
        "top10_pfas_west_bank_voi": pfas_west_bank_voi_top10,
        "top20_nitrate": no3_top20,
        "top20_head_flow": head_top20,
    }


# =============================================================================
# 6. Main Driver
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase B: 64-Member Sobol GPU Flow & Transport Ensemble on M8a")
    parser.add_argument("--n-members", type=int, default=64, help="Number of Sobol ensemble members (power of 2, default 64)")
    parser.add_argument("--pfas-particles", type=int, default=220_000, help="PFAS particles per member (default 220,000)")
    parser.add_argument("--no3-particles", type=int, default=300_000, help="Nitrate particles per member (default 300,000)")
    parser.add_argument("--target-ess", type=float, default=24.0, help="Target GLUE Effective Sample Size (default 24.0)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Phase B: {args.n_members}-Member Sobol GPU Ensemble on M8a ({gpu_name}) ===")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load M8a static context (from backup_m7_final — NEVER touches live mf6/)
    ctx = gwf_mod.load_static_context(grid_dir=M7_BACKUP_DIR, use_prism=True)
    ctx["use_prism"] = True
    base_params = dict(json.loads((M7_BACKUP_DIR / "gwf_best_params.json").read_text(encoding="utf-8"))["params"])
    model = gpu_mod.GPUFlowModel3D(
        ctx, device, use_evt=True, drn_t3_scale=0.25, evt_alpha=0.85, evt_dext_scale=1.0
    )
    cv = gpu_mod.build_spatial_cv_split(ctx, device)
    clim_4q = build_climatology_4q(ctx)

    z_m8a = np.load(M8A_DIR / "gpu_flow_ss_and_4q.npz")
    h_m8a_np = z_m8a["h_ss"].astype(np.float64)
    dlk_m8a_t = torch.tensor(z_m8a["delta_log_k"].astype(np.float64), device=device)
    h_m8a_t = torch.tensor(h_m8a_np - H_REF, dtype=torch.float64, device=device)

    # Initialize transport engines
    pfas_eng = GPUPFASEnsembleEngine(ctx, device, n_particles=args.pfas_particles, dt_days=7.5)
    no3_eng = GPUNitrateEnsembleEngine(ctx, device, n_particles=args.no3_particles, n_years=40, dt_days=10.0)
    print(
        f"[INIT] Grid {model.nlay}x{model.nrow}x{model.ncol} | PFAS {args.pfas_particles:,} part (1979-2026) | "
        f"NO3 {args.no3_particles:,} part ({no3_eng.n_septic_sources} septic sources: {no3_eng.n_sep_inv} inv + {no3_eng.n_dom_added} dom)"
    )

    # 2. M8a Baseline Solve + PFAS Unfixed-vs-Fixed `is_gaining_reach` Diagnostic!
    print("\n[BASELINE] Solving M8a SS+4Q parity & running PFAS is_gaining_reach UNFIXED vs FIXED diagnostic...")
    t_b0 = time.perf_counter()
    base_flow = solve_member_ss_and_4q(model, ctx, base_params, dlk_m8a_t, h_m8a_t, clim_4q)
    parity_max_ft = float(np.max(np.abs(base_flow["h_ss_m"] - h_m8a_np)) * M_TO_FT)
    print(
        f"  [M8a Parity] max|dh|={parity_max_ft:.5f} ft | SS MB={base_flow['ss_mb_pct']:+.5f}% | "
        f"4Q MB={[round(x, 4) for x in base_flow['q_mb_pct']]} ({time.perf_counter()-t_b0:.1f}s)"
    )

    t_p0 = time.perf_counter()
    pfas_base_fixed = pfas_eng.run_member(
        base_flow["qx_4q_gpu"], base_flow["qy_4q_gpu"], base_flow["qz_4q_gpu"],
        base_flow["h_l1_4q_gpu"], base_flow["sat_l1_4q_gpu"], base_flow["q_riv_4q_gpu"],
        awi_frac=0.12, fix_gaining_reach=True, seed=20261214, m_part_ug=None,
    )
    m_part_baseline = pfas_base_fixed["m_part_ug"]
    pfas_base_unfixed = pfas_eng.run_member(
        base_flow["qx_4q_gpu"], base_flow["qy_4q_gpu"], base_flow["qz_4q_gpu"],
        base_flow["h_l1_4q_gpu"], base_flow["sat_l1_4q_gpu"], base_flow["q_riv_4q_gpu"],
        awi_frac=0.12, fix_gaining_reach=False, seed=20261214, m_part_ug=m_part_baseline,
    )
    print(
        f"  [PFAS Bug-Fix Diagnostic] ({time.perf_counter()-t_p0:.1f}s) M_part_baseline={m_part_baseline:.2f} ug/part\n"
        f"    UNFIXED (2,4,5,6): snake_upper={pfas_base_unfixed['riv_cap_pct']['snake_upper']:.3f}%, "
        f"spring_creek={pfas_base_unfixed['riv_cap_pct']['spring_creek']:.3f}%, "
        f"snake_lower={pfas_base_unfixed['riv_cap_pct']['snake_lower']:.3f}%, "
        f"total_riv={pfas_base_unfixed['state_pct']['river_captured']:.2f}%, "
        f"WB_max={pfas_base_unfixed['west_bank_max_ppt']:.2f} ppt (area>=4: {pfas_base_unfixed['west_bank_area_gt4_km2']:.3f} km2)\n"
        f"    FIXED (+1, +8)   : snake_upper={pfas_base_fixed['riv_cap_pct']['snake_upper']:.3f}%, "
        f"spring_creek={pfas_base_fixed['riv_cap_pct']['spring_creek']:.3f}%, "
        f"snake_lower={pfas_base_fixed['riv_cap_pct']['snake_lower']:.3f}%, "
        f"total_riv={pfas_base_fixed['state_pct']['river_captured']:.2f}%, "
        f"WB_max={pfas_base_fixed['west_bank_max_ppt']:.2f} ppt (area>=4: {pfas_base_fixed['west_bank_area_gt4_km2']:.3f} km2)"
    )

    t_n0 = time.perf_counter()
    no3_base = no3_eng.run_member(
        base_flow["qx_4q_gpu"], base_flow["qy_4q_gpu"], base_flow["qz_4q_gpu"],
        base_flow["h_l1_4q_gpu"], base_flow["sat_l1_4q_gpu"], base_flow["q_riv_4q_gpu"],
        septic_n_load_mult=1.0, denit_k_mult=1.0, seed=20261215,
    )
    no3_sub_masks = build_nitrate_subregions(ctx)
    print(f"  [NO3 Baseline] ({time.perf_counter()-t_n0:.1f}s) Subregion 2026 max / p95 (mg/L):")
    for sname, smask in no3_sub_masks.items():
        vals = no3_base["no3_upper_mgl"][smask]
        print(f"    {sname:24s}: max={vals.max():5.2f} | p95={np.percentile(vals, 95):4.2f} | >2:{(vals>=2).sum()*0.01:.2f} km2 | >10:{(vals>=10).sum()*0.01:.2f} km2")

    # Release baseline GPU flow tensors before 64-member loop
    del base_flow
    torch.cuda.empty_cache()

    # 3. Generate 64 Sobol Draws & Run Streaming Flow + PFAS + Nitrate Ensemble
    M = int(args.n_members)
    draws = generate_sobol_ensemble_params(base_params, n_members=M, seed=20261214)

    # Pre-extract observation indices (CPU numpy)
    def _obs_idx(obs_list: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k = np.array([o[0] for o in obs_list], dtype=np.int64)
        r = np.array([o[1] for o in obs_list], dtype=np.int64)
        c = np.array([o[2] for o in obs_list], dtype=np.int64)
        y = np.array([o[3] for o in obs_list], dtype=np.float64)
        roles = np.array([gwf_mod.macro_block_role(o[1], o[2], 40, delr_m=ctx["delr_m"]) for o in obs_list])
        return k, r, c, y, roles

    uk, ur, uc, uy, u_role = _obs_idx(ctx["usgs_obs"])
    wk, wr, wc, wy, w_role = _obs_idx(ctx["wseo_obs"])
    riv_gid_np = ctx["riv_valid"][:, 2].astype(int)
    r1_j, c1_j = ctx["jac_rc"]["JH-1"]
    r3_j, c3_j = ctx["jac_rc"]["JH-3"]
    rj_c, cj_c = ctx["jac_center_rc"]

    # Compact ensemble storage arrays in host RAM
    nrow, ncol = model.nrow, model.ncol
    h_wt_all_m = np.empty((M, nrow, ncol), dtype=np.float32)
    h_l2_all_m = np.empty((M, nrow, ncol), dtype=np.float32)
    qx_l1_all = np.empty((M, nrow, ncol), dtype=np.float32)
    qy_l1_all = np.empty((M, nrow, ncol), dtype=np.float32)
    qx_l2_all = np.empty((M, nrow, ncol), dtype=np.float32)
    qy_l2_all = np.empty((M, nrow, ncol), dtype=np.float32)

    h_usgs_all_ft = np.empty((M, len(uy)), dtype=np.float64)
    h_wseo_all_ft = np.empty((M, len(wy)), dtype=np.float64)
    jac_grads = np.empty(M, dtype=np.float64)
    jac_vels = np.empty(M, dtype=np.float64)
    jac_azs = np.empty(M, dtype=np.float64)
    converged = np.zeros(M, dtype=bool)
    member_records: list[dict[str, Any]] = []
    stream_fluxes_list: list[dict[str, float]] = []

    pfas_max_all = np.empty((M, NY_50, NX_50), dtype=np.float32)
    pfas_ws_all = np.empty((M, NY_50, NX_50), dtype=np.float32)
    pfas_w2020_all = np.empty((M, len(pfas_eng.well_meta)), dtype=np.float32)
    pfas_w2025_all = np.empty((M, len(pfas_eng.well_meta)), dtype=np.float32)
    pfas_w2026_all = np.empty((M, len(pfas_eng.well_meta)), dtype=np.float32)
    wb_max_pfas = np.empty(M, dtype=np.float64)
    wb_area4_pfas = np.empty(M, dtype=np.float64)
    wb_area10_pfas = np.empty(M, dtype=np.float64)
    pfas_riv_cap_list: list[dict[str, float]] = []

    no3_upper_all = np.empty((M, nrow, ncol), dtype=np.float32)
    no3_ws_all = np.empty((M, nrow, ncol), dtype=np.float32)

    print(f"\n[ENSEMBLE] Running {M} Sobol members (Flow SS+4Q + PFAS 3D + Valley NO3 3D)...")
    t_ens0 = time.perf_counter()
    for i, draw in enumerate(draws):
        tm0 = time.perf_counter()
        sm = draw["sobol_meta"]
        dk_struct = sample_structural_delta_log_k(
            member_id=i,
            rho_v=sm["struct_rho_v"],
            m_free=model.m_free,
            nlay=model.nlay,
            nrow=nrow,
            ncol=ncol,
            device=device,
            sigma_k=0.25,
            base_seed=20261214,
        )
        dlk_tot = torch.clamp(dlk_m8a_t + dk_struct, -1.8, 1.8) * model.m_free
        # Belt-and-suspenders Zone 9 bedrock butte guard
        dlk_tot = torch.where(model.zone == 9, torch.zeros_like(dlk_tot), dlk_tot)

        fl = solve_member_ss_and_4q(model, ctx, draw["flow_params"], dlk_tot, h_m8a_t, clim_4q)
        converged[i] = bool(fl["converged"])

        h_ss_m = fl["h_ss_m"]
        wt_m = eval_mod.compute_wt_elevation_m(h_ss_m.astype(np.float64), ctx["top"], ctx["botm"], ctx["idomain"])
        h_wt_all_m[i] = wt_m.astype(np.float32)
        h_l2_all_m[i] = h_ss_m[1]
        qx_l1_all[i] = fl["qx_ss"][0]
        qy_l1_all[i] = fl["qy_ss"][0]
        qx_l2_all[i] = fl["qx_ss"][1]
        qy_l2_all[i] = fl["qy_ss"][1]

        h_usgs_all_ft[i] = h_ss_m[uk, ur, uc] * M_TO_FT
        h_wseo_all_ft[i] = h_ss_m[wk, wr, wc] * M_TO_FT

        jac_grads[i] = float((h_ss_m[1, r1_j, c1_j] - h_ss_m[1, r3_j, c3_j]) / ctx["jh1_jh3_dist_m"])
        vx_j = float(np.mean(fl["qx_ss"][1, rj_c - 1 : rj_c + 2, cj_c - 1 : cj_c + 2]) / 0.30 * M_TO_FT)
        vy_j = float(np.mean(fl["qy_ss"][1, rj_c - 1 : rj_c + 2, cj_c - 1 : cj_c + 2]) / 0.30 * M_TO_FT)
        jac_vels[i] = float(math.hypot(vx_j, vy_j))
        jac_azs[i] = float((math.degrees(math.atan2(vx_j, vy_j)) + 360.0) % 360.0)

        qr_ss = fl["q_riv_ss"]
        sf = {
            gwf_mod.RIV_GROUP_NAMES[gid]: round(float(qr_ss[riv_gid_np == gid].sum() * M3D_TO_CFS), 2)
            for gid in sorted(gwf_mod.RIV_GROUP_NAMES)
        }
        stream_fluxes_list.append(sf)

        # PFAS 3D transport on member's 4Q flow field (with FIXED is_gaining_reach!)
        m_part_i = m_part_baseline * float(sm["pfas_source_mult"])
        pf = pfas_eng.run_member(
            fl["qx_4q_gpu"], fl["qy_4q_gpu"], fl["qz_4q_gpu"],
            fl["h_l1_4q_gpu"], fl["sat_l1_4q_gpu"], fl["q_riv_4q_gpu"],
            awi_frac=float(sm["pfas_awi_ret"]),
            fix_gaining_reach=True,
            seed=20261214 + 2000 + i,
            m_part_ug=m_part_i,
        )
        pfas_max_all[i] = pf["conc_2026_max"]
        pfas_ws_all[i] = pf["conc_2026_ws"]
        pfas_w2020_all[i] = pf["wells_2020_ppt"]
        pfas_w2025_all[i] = pf["wells_2025_ppt"]
        pfas_w2026_all[i] = pf["wells_2026_ppt"]
        wb_max_pfas[i] = pf["west_bank_max_ppt"]
        wb_area4_pfas[i] = pf["west_bank_area_gt4_km2"]
        wb_area10_pfas[i] = pf["west_bank_area_gt10_km2"]
        pfas_riv_cap_list.append(pf["riv_cap_pct"])

        # Valley Nitrate 3D transport on member's 4Q flow field
        nf = no3_eng.run_member(
            fl["qx_4q_gpu"], fl["qy_4q_gpu"], fl["qz_4q_gpu"],
            fl["h_l1_4q_gpu"], fl["sat_l1_4q_gpu"], fl["q_riv_4q_gpu"],
            septic_n_load_mult=float(sm["septic_n_load_mult"]),
            denit_k_mult=float(sm["denit_k_mult"]),
            seed=20261215 + 3000 + i,
        )
        no3_upper_all[i] = nf["no3_upper_mgl"]
        no3_ws_all[i] = nf["no3_ws_mgl"]

        el_m = time.perf_counter() - tm0
        u_dev_m = u_role != "outer_test"
        w_dev_m = w_role != "outer_test"
        u_dev_medae = float(np.median(np.abs(h_usgs_all_ft[i, u_dev_m] - uy[u_dev_m])))
        w_dev_medae = float(np.median(np.abs(h_wseo_all_ft[i, w_dev_m] - wy[w_dev_m])))

        member_records.append({
            "member_id": i,
            "converged": bool(fl["converged"]),
            "ss_mb_pct": round(fl["ss_mb_pct"], 5),
            "max_4q_mb_pct": round(max(abs(x) for x in fl["q_mb_pct"]), 5),
            "usgs_dev_medae_ft": round(u_dev_medae, 2),
            "wseo_dev_medae_ft": round(w_dev_medae, 2),
            "jac_grad": round(jac_grads[i], 5),
            "jac_vel_ft_d": round(jac_vels[i], 2),
            "jac_az_deg": round(jac_azs[i], 1),
            "stream_flux_cfs": sf,
            "evt_ss_cfs": round(fl["evt_ss_cfs"], 2),
            "drn_ss_cfs": round(fl["drn_ss_cfs"], 2),
            "rch_ss_cfs": round(fl["rch_ss_cfs"], 2),
            "pfas_riv_cap_pct": pf["riv_cap_pct"],
            "pfas_west_bank_max_ppt": pf["west_bank_max_ppt"],
            "pfas_west_bank_area_gt4_km2": pf["west_bank_area_gt4_km2"],
            "sobol": sm,
            "elapsed_s": round(el_m, 2),
        })

        # Free per-member GPU tensors promptly
        del fl, pf, nf, dk_struct, dlk_tot
        if (i + 1) % 2 == 0 or i == 0 or i == M - 1:
            eta_min = ((time.perf_counter() - t_ens0) / (i + 1)) * (M - i - 1) / 60.0
            print(
                f"  [M{i:02d}/{M-1:02d}] {el_m:4.1f}s | conv={int(converged[i])} MB={member_records[-1]['ss_mb_pct']:+.4f}%/{member_records[-1]['max_4q_mb_pct']:.4f}% | "
                f"Dev U/W={u_dev_medae:.2f}/{w_dev_medae:.2f} ft | SU={sf['snake_upper']:+.0f} SL={sf['snake_lower']:+.0f} SC={sf['spring_creek']:+.0f} | "
                f"PFAS cap(SU/SC)={pfas_riv_cap_list[-1]['snake_upper']:.1f}/{pfas_riv_cap_list[-1]['spring_creek']:.1f}% WB={wb_max_pfas[i]:.1f} ppt | ETA={eta_min:.1f}m",
                flush=True,
            )

    ens_elapsed = time.perf_counter() - t_ens0
    n_conv = int(converged.sum())
    print(f"\n[ENSEMBLE COMPLETE] {n_conv}/{M} converged (MB < 0.05%) in {ens_elapsed/60.0:.1f} min")

    # 4. Strict Zero-Leakage Posterior Weighting (ONLY inner_train + inner_val + paired-gauge fluxes!)
    u_dev = u_role != "outer_test"
    u_val = u_role == "inner_val"
    u_out = u_role == "outer_test"
    w_dev = w_role != "outer_test"
    w_val = w_role == "inner_val"
    w_out = w_role == "outer_test"

    weights, temp_T, ess, nll_arr = compute_posterior_weights_zero_leakage(
        h_usgs_all_ft[:, u_dev], uy[u_dev],
        h_wseo_all_ft[:, w_dev], wy[w_dev],
        stream_fluxes_list, jac_grads, converged, target_ess=args.target_ess,
    )
    for i in range(M):
        member_records[i]["posterior_weight"] = round(float(weights[i]), 6)
        member_records[i]["nll_dev"] = round(float(nll_arr[i]), 4)

    print(f"[POSTERIOR] ESS = {ess:.2f} (target={args.target_ess:.1f}) | T = {temp_T:.4f} | max_w = {weights.max():.4f}")

    # 5. Blind Uncertainty Calibration Check on Sealed outer_test (n=639 WSEO + n=23 USGS)
    # Estimate sigma_obs STRICTLY from inner_val residuals (NEVER touching outer_test!)
    def _eval_blind_calibration(
        label: str,
        h_all: np.ndarray,
        obs: np.ndarray,
        m_val: np.ndarray,
        m_out: np.ndarray,
        k_arr: np.ndarray,
        r_arr: np.ndarray,
        c_arr: np.ndarray,
    ) -> dict[str, Any]:
        # Ensemble weighted mean and parametric std on inner_val & outer_test
        mu_val = np.tensordot(weights, h_all[:, m_val], axes=(0, 0))
        var_val = np.tensordot(weights, (h_all[:, m_val] - mu_val[None, :]) ** 2, axes=(0, 0))
        res_val = obs[m_val] - mu_val
        mad_val = float(1.4826 * np.median(np.abs(res_val)))
        # Trimmed std (90th pct) to check heavy-tail sensitivity
        abs_r = np.abs(res_val)
        p90_cut = float(np.percentile(abs_r, 90))
        # Estimate observation + sub-grid noise sigma_obs from inner_val ONLY
        # Use robust MAD-based scale AND also test valley/foothill split on inner_val!
        sigma_obs_global = math.sqrt(max(mad_val ** 2 - float(np.median(var_val)), 0.25))

        # Check valley vs foothill stratification strictly on inner_val
        is_fh_all = ctx["top"][r_arr, c_arr] > (ctx["z_riv_floor"][r_arr, c_arr] + 65.0)
        is_fh_val = is_fh_all[m_val]
        is_fh_out = is_fh_all[m_out]
        if int((~is_fh_val).sum()) >= 10 and int(is_fh_val.sum()) >= 5:
            mad_v = float(1.4826 * np.median(np.abs(res_val[~is_fh_val])))
            mad_f = float(1.4826 * np.median(np.abs(res_val[is_fh_val])))
            sig_v = math.sqrt(max(mad_v ** 2 - float(np.median(var_val[~is_fh_val])), 0.25))
            sig_f = math.sqrt(max(mad_f ** 2 - float(np.median(var_val[is_fh_val])), 0.25))
            sigma_obs_out = np.where(is_fh_out, sig_f, sig_v)
        else:
            sig_v, sig_f = sigma_obs_global, sigma_obs_global
            sigma_obs_out = np.full(int(m_out.sum()), sigma_obs_global, dtype=np.float64)

        # Evaluate BLINDLY on sealed outer_test
        h_out = h_all[:, m_out]  # (M, N_out)
        y_out = obs[m_out]
        mu_out = np.tensordot(weights, h_out, axes=(0, 0))
        sd_out = np.sqrt(np.tensordot(weights, (h_out - mu_out[None, :]) ** 2, axes=(0, 0)))

        # Parametric-only weighted quantiles on outer_test
        pq05 = weighted_quantile_2d(h_out, weights, 0.05)
        pq10 = weighted_quantile_2d(h_out, weights, 0.10)
        pq50 = weighted_quantile_2d(h_out, weights, 0.50)
        pq90 = weighted_quantile_2d(h_out, weights, 0.90)
        pq95 = weighted_quantile_2d(h_out, weights, 0.95)
        param_cov80 = float(np.mean((y_out >= pq10) & (y_out <= pq90))) * 100.0
        param_cov90 = float(np.mean((y_out >= pq05) & (y_out <= pq95))) * 100.0

        # Total predictive (Gaussian mixture convolving member means with inner_val sigma_obs)
        qs_list = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
        tq = gaussian_mixture_quantiles(h_out, weights, sigma_obs_out, qs_list)
        tot_cov80 = float(np.mean((y_out >= tq[0.10]) & (y_out <= tq[0.90]))) * 100.0
        tot_cov90 = float(np.mean((y_out >= tq[0.05]) & (y_out <= tq[0.95]))) * 100.0

        # Also evaluate with global scalar sigma_obs
        tq_g = gaussian_mixture_quantiles(h_out, weights, sigma_obs_global, [0.05, 0.10, 0.90, 0.95])
        tot_cov80_g = float(np.mean((y_out >= tq_g[0.10]) & (y_out <= tq_g[0.90]))) * 100.0
        tot_cov90_g = float(np.mean((y_out >= tq_g[0.05]) & (y_out <= tq_g[0.95]))) * 100.0

        # Calibration curve across nominal central intervals & quantile PIT
        cal_curve = []
        for nom_p, qlo, qhi in [(20, 0.40, 0.60), (40, 0.30, 0.70), (60, 0.20, 0.80), (80, 0.10, 0.90), (90, 0.05, 0.95)]:
            emp = float(np.mean((y_out >= tq[qlo]) & (y_out <= tq[qhi]))) * 100.0
            emp_p = float(np.mean((y_out >= weighted_quantile_2d(h_out, weights, qlo)) & (y_out <= weighted_quantile_2d(h_out, weights, qhi)))) * 100.0
            cal_curve.append({"nominal_pct": nom_p, "total_pred_pct": round(emp, 2), "parametric_only_pct": round(emp_p, 2)})

        crps_tot = float(np.mean(gaussian_mixture_crps(y_out, h_out, weights, sigma_obs_out)))
        crps_param = float(np.mean(gaussian_mixture_crps(y_out, h_out, weights, 0.01)))

        err_ens = mu_out - y_out
        return {
            "dataset": label,
            "n_inner_val": int(m_val.sum()),
            "n_outer_test": int(m_out.sum()),
            "sigma_obs_global_ft": round(sigma_obs_global, 2),
            "sigma_obs_valley_ft": round(sig_v, 2),
            "sigma_obs_foothill_ft": round(sig_f, 2),
            "inner_val_mad_ft": round(mad_val, 2),
            "outer_test_ens_mean_medae_ft": round(float(np.median(np.abs(err_ens))), 2),
            "outer_test_ens_mean_mae_ft": round(float(np.mean(np.abs(err_ens))), 2),
            "outer_test_ens_mean_rmse_ft": round(float(np.sqrt(np.mean(err_ens ** 2))), 2),
            "outer_test_ens_mean_bias_ft": round(float(np.mean(err_ens)), 2),
            "outer_test_ens_median_medae_ft": round(float(np.median(np.abs(pq50 - y_out))), 2),
            "outer_test_mean_param_std_ft": round(float(np.mean(sd_out)), 2),
            "outer_test_mean_param_p10_p90_ft": round(float(np.mean(pq90 - pq10)), 2),
            "outer_test_mean_total_p10_p90_ft": round(float(np.mean(tq[0.90] - tq[0.10])), 2),
            "parametric_only_cov80_pct": round(param_cov80, 2),
            "parametric_only_cov90_pct": round(param_cov90, 2),
            "total_pred_cov80_pct": round(tot_cov80, 2),
            "total_pred_cov90_pct": round(tot_cov90, 2),
            "total_pred_global_sig_cov80_pct": round(tot_cov80_g, 2),
            "total_pred_global_sig_cov90_pct": round(tot_cov90_g, 2),
            "crps_total_ft": round(crps_tot, 3),
            "crps_param_ft": round(crps_param, 3),
            "calibration_curve": cal_curve,
        }

    cal_wseo = _eval_blind_calibration("WSEO_outer_test", h_wseo_all_ft, wy, w_val, w_out, wk, wr, wc)
    cal_usgs = _eval_blind_calibration("USGS_outer_test", h_usgs_all_ft, uy, u_val, u_out, uk, ur, uc)
    print(
        f"\n[BLIND OUTER_TEST CALIBRATION]\n"
        f"  WSEO (n={cal_wseo['n_outer_test']}): EnsMean MedAE={cal_wseo['outer_test_ens_mean_medae_ft']} ft, RMSE={cal_wseo['outer_test_ens_mean_rmse_ft']} ft | "
        f"Param cov 80/90={cal_wseo['parametric_only_cov80_pct']}/{cal_wseo['parametric_only_cov90_pct']}% | "
        f"Total cov 80/90={cal_wseo['total_pred_cov80_pct']}/{cal_wseo['total_pred_cov90_pct']}% | CRPS={cal_wseo['crps_total_ft']} ft\n"
        f"  USGS (n={cal_usgs['n_outer_test']}): EnsMean MedAE={cal_usgs['outer_test_ens_mean_medae_ft']} ft, RMSE={cal_usgs['outer_test_ens_mean_rmse_ft']} ft | "
        f"Param cov 80/90={cal_usgs['parametric_only_cov80_pct']}/{cal_usgs['parametric_only_cov90_pct']}% | "
        f"Total cov 80/90={cal_usgs['total_pred_cov80_pct']}/{cal_usgs['total_pred_cov90_pct']}% | CRPS={cal_usgs['crps_total_ft']} ft"
    )

    # 6. Water-Table & Flow-Direction Uncertainty Maps
    act2d = ctx["act2d"].astype(bool)
    h_wt_mean_m = np.tensordot(weights, h_wt_all_m, axes=(0, 0)).astype(np.float32)
    h_wt_std_ft = (np.sqrt(np.maximum(np.tensordot(weights, (h_wt_all_m - h_wt_mean_m[None, :, :]) ** 2, axes=(0, 0)), 0.0)) * M_TO_FT).astype(np.float32)
    h_wt_p10_m = weighted_quantile_2d(h_wt_all_m, weights, 0.10)
    h_wt_p90_m = weighted_quantile_2d(h_wt_all_m, weights, 0.90)
    h_wt_spread_ft = ((h_wt_p90_m - h_wt_p10_m) * M_TO_FT).astype(np.float32)

    h_l2_mean_m = np.tensordot(weights, h_l2_all_m, axes=(0, 0)).astype(np.float32)
    h_l2_std_ft = (np.sqrt(np.maximum(np.tensordot(weights, (h_l2_all_m - h_l2_mean_m[None, :, :]) ** 2, axes=(0, 0)), 0.0)) * M_TO_FT).astype(np.float32)
    h_l2_spread_ft = ((weighted_quantile_2d(h_l2_all_m, weights, 0.90) - weighted_quantile_2d(h_l2_all_m, weights, 0.10)) * M_TO_FT).astype(np.float32)

    def _flow_uncertainty(qx_a: np.ndarray, qy_a: np.ndarray, ne_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Darcy speed (ft/d) & azimuth (rad)
        spd_m = np.hypot(qx_a, qy_a) * M_TO_FT
        # Pore velocity speed (ft/d) is also useful; report Darcy speed (ft/d) as specified
        valid_v = spd_m > 1e-6
        cos_t = np.where(valid_v, qy_a / np.maximum(np.hypot(qx_a, qy_a), 1e-9), 0.0)
        sin_t = np.where(valid_v, qx_a / np.maximum(np.hypot(qx_a, qy_a), 1e-9), 0.0)
        w_sum_v = np.maximum(np.tensordot(weights, valid_v.astype(np.float64), axes=(0, 0)), 1e-9)
        C_bar = np.tensordot(weights, cos_t, axes=(0, 0)) / w_sum_v
        S_bar = np.tensordot(weights, sin_t, axes=(0, 0)) / w_sum_v
        R = np.clip(np.hypot(C_bar, S_bar), 1e-9, 1.0)
        az_std = (np.sqrt(-2.0 * np.log(R)) * (180.0 / math.pi)).astype(np.float32)
        az_mean = ((np.degrees(np.arctan2(S_bar, C_bar)) + 360.0) % 360.0).astype(np.float32)
        spd_med = weighted_quantile_2d(spd_m, weights, 0.50)
        spd_iqr = (weighted_quantile_2d(spd_m, weights, 0.75) - weighted_quantile_2d(spd_m, weights, 0.25)).astype(np.float32)
        return az_std, az_mean, spd_med, spd_iqr

    az_std_l1, az_mean_l1, darcy_med_l1, darcy_iqr_l1 = _flow_uncertainty(qx_l1_all, qy_l1_all, ctx["ne_3d"][0])
    az_std_l2, az_mean_l2, darcy_med_l2, darcy_iqr_l2 = _flow_uncertainty(qx_l2_all, qy_l2_all, ctx["ne_3d"][1])

    # Mask inactive cells
    for arr in (h_wt_mean_m, h_wt_std_ft, h_wt_spread_ft, h_l2_mean_m, h_l2_std_ft, h_l2_spread_ft, az_std_l1, az_std_l2, darcy_med_l1, darcy_med_l2):
        arr[~act2d] = np.nan

    # 7. 50 m Discretization Cross-Check: M8 (50 m) - M8a (100 m)
    z_m8 = np.load(M8_50M_DIR / "gpu_flow_ss_and_4q.npz")
    z_g50 = np.load(GRID_50M_DIR / "grid_3d.npz")
    wt_m8_50 = eval_mod.compute_wt_elevation_m(
        z_m8["h_ss"].astype(np.float64),
        z_g50["top_m"].astype(np.float64),
        z_g50["botm_m"].astype(np.float64),
        z_g50["idomain"].astype(np.int32),
    )
    # 2x2 downsample 980x710 -> 490x355
    wt_m8_100 = np.nanmean(wt_m8_50.reshape(nrow, 2, ncol, 2), axis=(1, 3))
    wt_m8a_100 = eval_mod.compute_wt_elevation_m(h_m8a_np, ctx["top"], ctx["botm"], ctx["idomain"])
    diff_50_100_ft = np.where(act2d, (wt_m8_100 - wt_m8a_100) * M_TO_FT, np.nan).astype(np.float32)

    region_masks = build_valley_region_masks(ctx)
    region_uncertainty: dict[str, Any] = {}
    for rname, rmask in region_masks.items():
        if not rmask.any():
            continue
        hs = h_wt_std_ft[rmask]
        hsp = h_wt_spread_ft[rmask]
        az2 = az_std_l2[rmask]
        az1 = az_std_l1[rmask]
        d50 = np.abs(diff_50_100_ft[rmask])
        d50_v = d50[np.isfinite(d50)]
        region_uncertainty[rname] = {
            "n_cells": int(rmask.sum()),
            "area_km2": round(float(rmask.sum()) * 0.01, 2),
            "h_wt_std_median_ft": round(float(np.nanmedian(hs)), 2),
            "h_wt_std_p90_ft": round(float(np.nanpercentile(hs, 90)), 2),
            "h_wt_p10_p90_median_ft": round(float(np.nanmedian(hsp)), 2),
            "h_wt_p10_p90_p90_ft": round(float(np.nanpercentile(hsp, 90)), 2),
            "az_l2_circ_std_median_deg": round(float(np.nanmedian(az2)), 1),
            "az_l1_circ_std_median_deg": round(float(np.nanmedian(az1)), 1),
            "pct_rock_solid_lt10deg": round(float(np.nanmean(az2 < 10.0) * 100.0), 1),
            "pct_ambiguous_gt35deg": round(float(np.nanmean(az2 > 35.0) * 100.0), 1),
            "darcy_l2_median_ft_d": round(float(np.nanmedian(darcy_med_l2[rmask])), 2),
            "darcy_l2_iqr_median_ft_d": round(float(np.nanmedian(darcy_iqr_l2[rmask])), 2),
            "discretization_50m_vs_100m_med_abs_ft": round(float(np.median(d50_v)), 2) if len(d50_v) else None,
            "discretization_50m_vs_100m_p90_abs_ft": round(float(np.percentile(d50_v, 90)), 2) if len(d50_v) else None,
            "ratio_disc_to_param_std": round(float(np.median(d50_v) / max(float(np.nanmedian(hs)), 0.01)), 2) if len(d50_v) else None,
        }

    # 8. Posterior PFAS Probability Fields & Summary
    pfas_prob4 = np.tensordot(weights, (pfas_max_all >= 4.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    pfas_prob10 = np.tensordot(weights, (pfas_max_all >= 10.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    pfas_p50 = weighted_quantile_2d(pfas_max_all, weights, 0.50)
    pfas_p90 = weighted_quantile_2d(pfas_max_all, weights, 0.90)

    pfas_ws_prob4 = np.tensordot(weights, (pfas_ws_all >= 4.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    pfas_ws_prob10 = np.tensordot(weights, (pfas_ws_all >= 10.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    pfas_ws_p50 = weighted_quantile_2d(pfas_ws_all, weights, 0.50)
    pfas_ws_p90 = weighted_quantile_2d(pfas_ws_all, weights, 0.90)

    p_wb_ge4 = float(np.sum(weights * (wb_max_pfas >= 4.0)))
    p_wb_ge10 = float(np.sum(weights * (wb_max_pfas >= 10.0)))
    su_cap_arr = np.array([d["snake_upper"] for d in pfas_riv_cap_list], dtype=np.float64)
    sc_cap_arr = np.array([d["spring_creek"] for d in pfas_riv_cap_list], dtype=np.float64)
    sl_cap_arr = np.array([d["snake_lower"] for d in pfas_riv_cap_list], dtype=np.float64)
    fc_cap_arr = np.array([d["fish_creek"] for d in pfas_riv_cap_list], dtype=np.float64)
    tot_cap_arr = np.array([sum(d.values()) for d in pfas_riv_cap_list], dtype=np.float64)

    pfas_wells_summary = []
    for wi, wm in enumerate(pfas_eng.well_meta):
        pfas_wells_summary.append({
            "well_id": wm["well_id"],
            "role": wm["role"],
            "layer": f"L{wm['screen_layer']}",
            "observed_pfas": wm["observed_pfas"],
            "ens_2020_p10_ppt": round(weighted_quantile_1d(pfas_w2020_all[:, wi], weights, 0.10), 2),
            "ens_2020_p50_ppt": round(weighted_quantile_1d(pfas_w2020_all[:, wi], weights, 0.50), 2),
            "ens_2020_p90_ppt": round(weighted_quantile_1d(pfas_w2020_all[:, wi], weights, 0.90), 2),
            "ens_2025_p50_ppt": round(weighted_quantile_1d(pfas_w2025_all[:, wi], weights, 0.50), 2),
            "ens_2026_p50_ppt": round(weighted_quantile_1d(pfas_w2026_all[:, wi], weights, 0.50), 2),
            "ens_2026_p90_ppt": round(weighted_quantile_1d(pfas_w2026_all[:, wi], weights, 0.90), 2),
            "p_2026_ge4ppt": round(float(np.sum(weights * (pfas_w2026_all[:, wi] >= 4.0))), 3),
        })

    # 9. Posterior Valley Nitrate Probability Fields & Sub-Region Summary
    no3_prob2 = np.tensordot(weights, (no3_upper_all >= 2.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    no3_prob5 = np.tensordot(weights, (no3_upper_all >= 5.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    no3_prob10 = np.tensordot(weights, (no3_upper_all >= 10.0).astype(np.float32), axes=(0, 0)).astype(np.float32)
    no3_p50 = weighted_quantile_2d(no3_upper_all, weights, 0.50)
    no3_p90 = weighted_quantile_2d(no3_upper_all, weights, 0.90)

    nitrate_regions_summary: dict[str, Any] = {}
    for sname, smask in no3_sub_masks.items():
        # Member-level max & area>=2/5/10 in subregion
        sub_m = no3_upper_all[:, smask]
        m_max = sub_m.max(axis=1)
        m_a2 = (sub_m >= 2.0).sum(axis=1) * 0.01
        m_a5 = (sub_m >= 5.0).sum(axis=1) * 0.01
        m_a10 = (sub_m >= 10.0).sum(axis=1) * 0.01
        nitrate_regions_summary[sname] = {
            "p50_peak_mgl": round(weighted_quantile_1d(m_max, weights, 0.50), 2),
            "p90_peak_mgl": round(weighted_quantile_1d(m_max, weights, 0.90), 2),
            "area_p_ge2_gt50pct_km2": round(float((no3_prob2[smask] >= 0.50).sum()) * 0.01, 2),
            "area_p_ge5_gt50pct_km2": round(float((no3_prob5[smask] >= 0.50).sum()) * 0.01, 2),
            "area_p_ge10_gt50pct_km2": round(float((no3_prob10[smask] >= 0.50).sum()) * 0.01, 2),
            "area_ge2_p10_p50_p90_km2": [
                round(weighted_quantile_1d(m_a2, weights, 0.10), 2),
                round(weighted_quantile_1d(m_a2, weights, 0.50), 2),
                round(weighted_quantile_1d(m_a2, weights, 0.90), 2),
            ],
            "area_ge5_p10_p50_p90_km2": [
                round(weighted_quantile_1d(m_a5, weights, 0.10), 2),
                round(weighted_quantile_1d(m_a5, weights, 0.50), 2),
                round(weighted_quantile_1d(m_a5, weights, 0.90), 2),
            ],
            "area_ge10_p10_p50_p90_km2": [
                round(weighted_quantile_1d(m_a10, weights, 0.10), 2),
                round(weighted_quantile_1d(m_a10, weights, 0.50), 2),
                round(weighted_quantile_1d(m_a10, weights, 0.90), 2),
            ],
            "max_prob_ge2": round(float(no3_prob2[smask].max()), 3),
            "max_prob_ge10": round(float(no3_prob10[smask].max()), 3),
        }

    # 10. Optimal Next-20 Well-Testing Targets Optimizer (STRICTLY PII-FREE!)
    print("\n[OPTIMIZER] Computing Optimal Next-20 Well-Testing Targets (PFAS, Nitrate, Head/Flow + West Bank VOI)...")
    next20 = optimize_next20_targets(
        ctx=ctx,
        weights=weights,
        h_wt_all_m=h_wt_all_m,
        h_spread_ft=h_wt_spread_ft,
        az_circ_std_deg=az_std_l2,
        pfas_all_50=pfas_max_all,
        pfas_prob4_50=pfas_prob4,
        pfas_prob10_50=pfas_prob10,
        pfas_p50_50=pfas_p50,
        pfas_p90_50=pfas_p90,
        wb_max_pfas_m=wb_max_pfas,
        no3_all_100=no3_upper_all,
        no3_prob2_100=no3_prob2,
        no3_prob5_100=no3_prob5,
        no3_prob10_100=no3_prob10,
        no3_p50_100=no3_p50,
        no3_p90_100=no3_p90,
        xc_50=pfas_eng.xc_50,
        yc_50=pfas_eng.yc_50,
    )
    next20_txt = json.dumps(next20, indent=2) + "\n"
    assert_no_pii_text(next20_txt, "optimal_next20_targets.json")
    write_atomic(out_dir / "optimal_next20_targets.json", next20_txt.encode("utf-8"))

    # 11. Save Compact Posterior Fields NPZ (for Report Rendering & Phase C)
    np.savez_compressed(
        out_dir / "ensemble_fields.npz",
        xc=ctx["xc"].astype(np.float64),
        yc=ctx["yc"].astype(np.float64),
        lon_grid=ctx["lon_grid"].astype(np.float32),
        lat_grid=ctx["lat_grid"].astype(np.float32),
        act2d=act2d,
        weights=weights.astype(np.float64),
        h_wt_mean_m=h_wt_mean_m,
        h_wt_std_ft=h_wt_std_ft,
        h_wt_spread_ft=h_wt_spread_ft,
        h_l2_mean_m=h_l2_mean_m,
        h_l2_std_ft=h_l2_std_ft,
        h_l2_spread_ft=h_l2_spread_ft,
        az_std_l1_deg=az_std_l1,
        az_mean_l1_deg=az_mean_l1,
        az_std_l2_deg=az_std_l2,
        az_mean_l2_deg=az_mean_l2,
        darcy_med_l1_ftd=darcy_med_l1,
        darcy_iqr_l1_ftd=darcy_iqr_l1,
        darcy_med_l2_ftd=darcy_med_l2,
        darcy_iqr_l2_ftd=darcy_iqr_l2,
        diff_50m_minus_100m_ft=diff_50_100_ft,
        # PFAS 50 m fields
        xc_50=pfas_eng.xc_50.astype(np.float64),
        yc_50=pfas_eng.yc_50.astype(np.float64),
        west_bank_mask_50=pfas_eng.west_bank_mask_50,
        pfas_prob4=pfas_prob4,
        pfas_prob10=pfas_prob10,
        pfas_p50=pfas_p50,
        pfas_p90=pfas_p90,
        pfas_ws_prob4=pfas_ws_prob4,
        pfas_ws_prob10=pfas_ws_prob10,
        pfas_ws_p50=pfas_ws_p50,
        pfas_ws_p90=pfas_ws_p90,
        pfas_base_unfixed=pfas_base_unfixed["conc_2026_max"],
        pfas_base_fixed=pfas_base_fixed["conc_2026_max"],
        # Member-level PFAS capture & West Bank arrays for histograms
        su_cap_pct=su_cap_arr.astype(np.float32),
        sc_cap_pct=sc_cap_arr.astype(np.float32),
        sl_cap_pct=sl_cap_arr.astype(np.float32),
        wb_max_pfas_ppt=wb_max_pfas.astype(np.float32),
        # Nitrate 100 m fields
        no3_prob2=no3_prob2,
        no3_prob5=no3_prob5,
        no3_prob10=no3_prob10,
        no3_p50=no3_p50,
        no3_p90=no3_p90,
    )

    # 12. Assemble Complete Machine-Readable Summary JSON for Carbon (Phase C)
    scorecard = json.loads(SCORECARD_JSON.read_text(encoding="utf-8")) if SCORECARD_JSON.is_file() else {}
    m7_sc = scorecard.get("models", {}).get("M7", {})
    m8a_sc = scorecard.get("models", {}).get("M8a", {})
    m8_sc = scorecard.get("models", {}).get("M8", {})

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
    total_wall_s = time.perf_counter() - t_wall0

    summary = {
        "generated_at": utc_now_iso(),
        "gpu_device": gpu_name,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_wall_seconds": round(total_wall_s, 1),
        "base_model": "M8a (100 m 6x490x355 + PRISM 800 m SWB + Differentiable MODFLOW EVT)",
        "m8a_parity_max_diff_ft": round(parity_max_ft, 5),
        "ensemble_design": {
            "n_members": M,
            "n_converged": n_conv,
            "sobol_dim": 14,
            "sobol_seed": 20261214,
            "pfas_particles_per_member": args.pfas_particles,
            "no3_particles_per_member": args.no3_particles,
            "septic_sources_total": no3_eng.n_septic_sources,
            "septic_sources_inventory": no3_eng.n_sep_inv,
            "septic_sources_unsewered_dom": no3_eng.n_dom_added,
        },
        "posterior_weighting": {
            "zero_leakage_strict": True,
            "calibration_data": "inner_train + inner_val wells (USGS n=140, WSEO n=2711) + 6 paired-gauge river fluxes + JAC gradient; outer_test NEVER touched",
            "temperature_T": round(temp_T, 5),
            "ess": round(ess, 2),
            "target_ess": args.target_ess,
            "max_weight": round(float(weights.max()), 5),
            "min_nonzero_weight": round(float(weights[weights > 0].min()), 6),
        },
        "blind_outer_test_calibration": {
            "wseo": cal_wseo,
            "usgs": cal_usgs,
            "deterministic_comparison_outer_test": {
                "M7_wseo_medae_ft": m7_sc.get("outer_4km_wseo", {}).get("medae_ft"),
                "M7_wseo_rmse_ft": m7_sc.get("outer_4km_wseo", {}).get("rmse_ft"),
                "M7_usgs_medae_ft": m7_sc.get("outer_4km_usgs", {}).get("medae_ft"),
                "M7_usgs_rmse_ft": m7_sc.get("outer_4km_usgs", {}).get("rmse_ft"),
                "M8a_wseo_medae_ft": m8a_sc.get("outer_4km_wseo", {}).get("medae_ft"),
                "M8a_wseo_rmse_ft": m8a_sc.get("outer_4km_wseo", {}).get("rmse_ft"),
                "M8a_usgs_medae_ft": m8a_sc.get("outer_4km_usgs", {}).get("medae_ft"),
                "M8a_usgs_rmse_ft": m8a_sc.get("outer_4km_usgs", {}).get("rmse_ft"),
                "M8_50m_wseo_medae_ft": m8_sc.get("outer_4km_wseo", {}).get("medae_ft"),
                "M8_50m_usgs_medae_ft": m8_sc.get("outer_4km_usgs", {}).get("medae_ft"),
                "EnsMean_wseo_medae_ft": cal_wseo["outer_test_ens_mean_medae_ft"],
                "EnsMean_wseo_rmse_ft": cal_wseo["outer_test_ens_mean_rmse_ft"],
                "EnsMean_usgs_medae_ft": cal_usgs["outer_test_ens_mean_medae_ft"],
                "EnsMean_usgs_rmse_ft": cal_usgs["outer_test_ens_mean_rmse_ft"],
            },
        },
        "discretization_50m_vs_100m": {
            "all_active_med_abs_ft": round(float(np.nanmedian(np.abs(diff_50_100_ft))), 2),
            "all_active_p90_abs_ft": round(float(np.nanpercentile(np.abs(diff_50_100_ft[np.isfinite(diff_50_100_ft)]), 90)), 2),
            "all_active_param_std_med_ft": round(float(np.nanmedian(h_wt_std_ft)), 2),
            "valley_floor_med_abs_ft": region_uncertainty["Valley Floor (Alluvium)"]["discretization_50m_vs_100m_med_abs_ft"],
            "valley_floor_param_std_med_ft": region_uncertainty["Valley Floor (Alluvium)"]["h_wt_std_median_ft"],
        },
        "regional_head_flow_uncertainty": region_uncertainty,
        "pfas_bugfix_diagnostic_m8a": {
            "m_part_baseline_ug": round(m_part_baseline, 2),
            "unfixed_2456": {
                "riv_cap_pct": pfas_base_unfixed["riv_cap_pct"],
                "state_pct": pfas_base_unfixed["state_pct"],
                "west_bank_max_ppt": pfas_base_unfixed["west_bank_max_ppt"],
                "west_bank_area_gt4_km2": pfas_base_unfixed["west_bank_area_gt4_km2"],
                "west_bank_area_gt10_km2": pfas_base_unfixed["west_bank_area_gt10_km2"],
                "area_ge4_km2": round(float((pfas_base_unfixed["conc_2026_max"] >= 4.0).sum()) * 0.0025, 3),
                "area_ge10_km2": round(float((pfas_base_unfixed["conc_2026_max"] >= 10.0).sum()) * 0.0025, 3),
            },
            "fixed_124568": {
                "riv_cap_pct": pfas_base_fixed["riv_cap_pct"],
                "state_pct": pfas_base_fixed["state_pct"],
                "west_bank_max_ppt": pfas_base_fixed["west_bank_max_ppt"],
                "west_bank_area_gt4_km2": pfas_base_fixed["west_bank_area_gt4_km2"],
                "west_bank_area_gt10_km2": pfas_base_fixed["west_bank_area_gt10_km2"],
                "area_ge4_km2": round(float((pfas_base_fixed["conc_2026_max"] >= 4.0).sum()) * 0.0025, 3),
                "area_ge10_km2": round(float((pfas_base_fixed["conc_2026_max"] >= 10.0).sum()) * 0.0025, 3),
            },
        },
        "pfas_ensemble_2026": {
            "p_west_bank_ge_4ppt": round(p_wb_ge4, 4),
            "p_west_bank_ge_10ppt": round(p_wb_ge10, 4),
            "west_bank_max_ppt_p10_p50_p90": [
                round(weighted_quantile_1d(wb_max_pfas, weights, 0.10), 2),
                round(weighted_quantile_1d(wb_max_pfas, weights, 0.50), 2),
                round(weighted_quantile_1d(wb_max_pfas, weights, 0.90), 2),
            ],
            "west_bank_area_ge4_p10_p50_p90_km2": [
                round(weighted_quantile_1d(wb_area4_pfas, weights, 0.10), 3),
                round(weighted_quantile_1d(wb_area4_pfas, weights, 0.50), 3),
                round(weighted_quantile_1d(wb_area4_pfas, weights, 0.90), 3),
            ],
            "plume_area_p_ge4_gt50pct_km2": round(float((pfas_prob4 >= 0.50).sum()) * 0.0025, 3),
            "plume_area_p_ge4_gt10pct_km2": round(float((pfas_prob4 >= 0.10).sum()) * 0.0025, 3),
            "plume_area_p_ge10_gt50pct_km2": round(float((pfas_prob10 >= 0.50).sum()) * 0.0025, 3),
            "river_capture_pct_p10_p50_p90": {
                "snake_upper": [round(weighted_quantile_1d(su_cap_arr, weights, q), 3) for q in (0.10, 0.50, 0.90)],
                "spring_creek": [round(weighted_quantile_1d(sc_cap_arr, weights, q), 3) for q in (0.10, 0.50, 0.90)],
                "snake_lower": [round(weighted_quantile_1d(sl_cap_arr, weights, q), 3) for q in (0.10, 0.50, 0.90)],
                "fish_creek": [round(weighted_quantile_1d(fc_cap_arr, weights, q), 3) for q in (0.10, 0.50, 0.90)],
                "total_riv": [round(weighted_quantile_1d(tot_cap_arr, weights, q), 3) for q in (0.10, 0.50, 0.90)],
            },
            "jac_wells_11": pfas_wells_summary,
        },
        "nitrate_ensemble_2026": {
            "valley_area_p_ge2_gt50pct_km2": round(float((no3_prob2 >= 0.50).sum()) * 0.01, 2),
            "valley_area_p_ge5_gt50pct_km2": round(float((no3_prob5 >= 0.50).sum()) * 0.01, 2),
            "valley_area_p_ge10_gt50pct_km2": round(float((no3_prob10 >= 0.50).sum()) * 0.01, 2),
            "subregions": nitrate_regions_summary,
        },
        "next20_summary": {
            "top5_pfas": next20["top20_pfas"][:5],
            "top5_pfas_west_bank_voi": next20["top10_pfas_west_bank_voi"][:5],
            "top5_nitrate": next20["top20_nitrate"][:5],
            "top5_head_flow": next20["top20_head_flow"][:5],
        },
        "members": member_records,
    }

    sum_txt = json.dumps(summary, indent=2) + "\n"
    assert_no_pii_text(sum_txt, "ensemble_summary.json")
    write_atomic(out_dir / "ensemble_summary.json", sum_txt.encode("utf-8"))

    print(f"\n[DONE] Saved ensemble_fields.npz, ensemble_summary.json, optimal_next20_targets.json -> {out_dir}")
    print(f"       Total wall time: {total_wall_s/60.0:.1f} min | Peak VRAM: {peak_vram_gb:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
