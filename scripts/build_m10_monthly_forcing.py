#!/home/dev/.venv/bin/python
"""Build M10 mass-conserving monthly hydroclimatic forcing (1 SS + 696 months =
697 stress periods, 1979-01 .. 2036-12) strictly from local cached raw data and
M10 physical priors (zero network calls, zero holdout leakage).

Read-only local inputs:
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/nwis_sites_expanded.rdb
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/nwis_dv_*.rdb (12 gauges)
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/ogc_rating_*.json (6 primary gauges)
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/awdb_snotel_daily.json (4 SNOTEL stations)
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/openmeteo_jac_daily.json (JAC daily)
  - /hd2/cache/powjh-water-map/mf6/forcing/prism_800m/prism_normals_cropped.npz (800 m PRISM)
  - /hd2/data/powjh-water-map/inputs/m10_science_priors/surface_water_transfers_and_diversions.json

Output:
  - /hd2/cache/powjh-water-map/m10_runs/forcing/forcing_monthly_1979_2036.json

Key M10 First-Principles Upgrades (m10_architecture_plan.md Section 3B.2):
  1. Monthly rated river stages: Continuous paired 00060+00065 power-law rating
     curves applied to daily infilled NWIS discharges and aggregated monthly.
  2. PRISM-bias-corrected continuous daily snow + soil-bucket + ET water balance
     across 3 elevation bands (valley <= 2050 m, foothill 2050-2350 m, mountain
     > 2350 m), spun up cleanly with zero artificial Jan 1 SWE reset.
     Each band's monthly deep percolation is normalized by its 1979-2025
     day-weighted mean so dimensionless weights (swb_weight_valley,
     swb_weight_foothill, swb_weight_mountain) have exact mean = 1.0000 and
     preserve strict SS-vs-transient mass conservation!
  3. Metered surface-water transfers & winter thaw wells from TCD (2019) /
     USGS SIR 2016-5160 priors:
     - South Park Supply Ditch (~55 cfs GV -> Flat Ck, mid-May to Sep)
     - Flat Creek 14 diversions (~52 cfs gross / ~33.8 cfs net, May-Sep)
     - Jackson winter thaw wells (~7.0 cfs Nov-Mar, 3 municipal cells)
     - Mass-conserving irrigation schedule [0,0,0,0, 0.35,1.45,1.55,0.90,0.35, 0,0,0]
       (12-month mean = 0.383333 == SS irrig_mult).

Zero PII, zero emojis, zero network calls, zero mutation of /mf6/forcing/* or /m9_runs/*.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
RAW_DIR_DEFAULT = Path("/hd2/cache/powjh-water-map/mf6/forcing/raw")
PRISM_NPZ_DEFAULT = Path("/hd2/cache/powjh-water-map/mf6/forcing/prism_800m/prism_normals_cropped.npz")
PRIORS_SW_DEFAULT = Path("/hd2/data/powjh-water-map/inputs/m10_science_priors/surface_water_transfers_and_diversions.json")
OUT_JSON_DEFAULT = Path("/hd2/cache/powjh-water-map/m10_runs/forcing/forcing_monthly_1979_2036.json")

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
IN_TO_MM = 25.4

START_YEAR = 1979
HIST_END_YEAR = 2026
NORM_END_YEAR = 2025  # 1979-2025 complete 47-year climatological normalization period
PROJ_START_YEAR = 2027
PROJ_END_YEAR = 2036
PROJ_SOURCE_START_YEAR = 2016  # 2016..2025 -> 2027..2036 (offset = -11)

DV_START_DATE = "1979-01-01"
HIST_FULL_END_DATE = "2026-12-31"
DV_CACHE_END_DATE = "2026-12-07"

PRIMARY_GAUGES: dict[str, str] = {
    "13013650": "Snake River at Moose, WY",
    "13015000": "Gros Ventre River at Zenith, WY",
    "13016450": "Fish Creek at Wilson, WY",
    "13018350": "Flat Creek below Cache Creek, near Jackson, WY",
    "13018750": "Snake River below Flat Creek, near Jackson, WY",
    "13019500": "Hoback River near Jackson, WY",
}

HELPER_GAUGES: dict[str, str] = {
    "13011000": "Snake River near Moran, WY",
    "13011500": "Pacific Creek at Moran, WY",
    "13011900": "Buffalo Fork above Lava Creek, near Moran, WY",
    "13014500": "Gros Ventre River at Kelly, WY",
    "13018000": "Flat Creek near Jackson, WY",
    "13018300": "Cache Creek near Jackson, WY",
}

ALL_GAUGES: dict[str, str] = {**PRIMARY_GAUGES, **HELPER_GAUGES}

SNOTEL_STATIONS: dict[str, str] = {
    "689:WY:SNTL": "Phillips Bench (8200 ft)",
    "506:WY:SNTL": "Gros Ventre Summit (8750 ft)",
    "314:WY:SNTL": "Base Camp (7030 ft)",
    "497:WY:SNTL": "Granite Creek (6770 ft)",
}

LOW_ELEV_SNOTEL: tuple[str, ...] = ("314:WY:SNTL", "497:WY:SNTL")
HIGH_ELEV_SNOTEL: tuple[str, ...] = ("689:WY:SNTL", "506:WY:SNTL")

# Representative PRISM 800 m sample points across 3 elevation bands
BAND_PRISM_PTS: dict[str, list[tuple[str, float, float]]] = {
    "valley": [
        ("Wilson_WestBank", -110.870, 43.500),
        ("Jackson_Floor", -110.760, 43.480),
        ("JAC_Airport", -110.737, 43.603),
        ("South_Park", -110.780, 43.420),
        ("Moose_Terrace", -110.716, 43.650),
    ],
    "foothill": [
        ("Kelly_Terrace", -110.630, 43.625),
        ("Teton_Village_Bench", -110.835, 43.585),
        ("Cache_Creek_Mouth", -110.720, 43.470),
        ("Hoback_Foothill", -110.700, 43.315),
    ],
    "mountain": [
        ("Teton_Range_East", -110.905, 43.560),
        ("Gros_Ventre_Upland", -110.575, 43.585),
        ("Snow_King_Upper", -110.745, 43.455),
        ("Hoback_Divide", -110.620, 43.340),
    ],
}

VALLEY_THAW_THRESHOLD_F = 40.0
VALLEY_THAW_THRESHOLD_C = (VALLEY_THAW_THRESHOLD_F - 32.0) * 5.0 / 9.0
VALLEY_DDF_MM_C_DAY = 3.8
FOOTHILL_DDF_MM_C_DAY = 3.5
MOUNTAIN_DDF_MM_C_DAY = 3.5

DAYS_IN_MONTH_NORM = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Read-Only Cached NWIS Site Metadata, Daily Discharges & Infill
# ---------------------------------------------------------------------------

def load_nwis_site_metadata(raw_dir: Path) -> dict[str, dict[str, Any]]:
    cache_path = raw_dir / "nwis_sites_expanded.rdb"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cached NWIS site metadata: {cache_path}")
    lines = [ln for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    header = lines[0].split("\t")
    col = {name: i for i, name in enumerate(header)}

    meta: dict[str, dict[str, Any]] = {}
    for ln in lines[2:]:
        parts = ln.split("\t")
        if len(parts) <= col["site_no"]:
            continue
        site_no = parts[col["site_no"]].strip()

        def _flt(key: str) -> float | None:
            i = col.get(key)
            if i is None or i >= len(parts):
                return None
            v = parts[i].strip()
            if not v:
                return None
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else None
            except ValueError:
                return None

        alt_ft = _flt("alt_va")
        meta[site_no] = {
            "site_no": site_no,
            "station_nm": parts[col["station_nm"]].strip() if col.get("station_nm", 999) < len(parts) else ALL_GAUGES.get(site_no, ""),
            "lat": _flt("dec_lat_va"),
            "lon": _flt("dec_long_va"),
            "coord_datum": parts[col["dec_coord_datum_cd"]].strip() if col.get("dec_coord_datum_cd", 999) < len(parts) else "",
            "alt_ft": alt_ft,
            "alt_m": round(alt_ft * FT_TO_M, 3) if alt_ft is not None else None,
            "alt_datum": parts[col["alt_datum_cd"]].strip() if col.get("alt_datum_cd", 999) < len(parts) else "",
            "drain_area_sqmi": _flt("drain_area_va"),
            "is_primary": site_no in PRIMARY_GAUGES,
        }
    return meta


def load_nwis_dv_site(raw_dir: Path, site_no: str) -> pd.Series:
    cache_path = raw_dir / f"nwis_dv_{site_no}.rdb"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cached NWIS daily file: {cache_path}")
    lines = [ln for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return pd.Series(dtype=float, name=site_no)
    header = lines[0].split("\t")
    val_cols = [i for i, h in enumerate(header) if h.endswith("_00060_00003") and not h.endswith("_cd")]
    dt_idx = header.index("datetime")
    col_data: dict[int, dict[str, float]] = {i: {} for i in val_cols}
    for ln in lines[2:]:
        parts = ln.split("\t")
        if len(parts) <= dt_idx:
            continue
        dstr = parts[dt_idx].strip()
        if not dstr:
            continue
        for ci in val_cols:
            if ci >= len(parts):
                continue
            raw = parts[ci].strip()
            if not raw:
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            if not math.isfinite(val) or val <= -9999.0 or val < 0.0:
                continue
            col_data[ci][dstr] = val

    ordered_cols = sorted(val_cols, key=lambda ci: len(col_data[ci]), reverse=True)
    merged: dict[str, float] = {}
    for ci in ordered_cols:
        for dstr, val in col_data[ci].items():
            if dstr not in merged:
                merged[dstr] = val
    s = pd.Series(merged, name=site_no, dtype=float)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def load_all_nwis_dv(raw_dir: Path) -> pd.DataFrame:
    full_idx = pd.date_range(DV_START_DATE, DV_CACHE_END_DATE, freq="D")
    series_map = {site_no: load_nwis_dv_site(raw_dir, site_no).reindex(full_idx) for site_no in ALL_GAUGES}
    return pd.DataFrame(series_map, index=full_idx)


def _fit_ols_predict(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    log_transform: bool = True,
    include_season: bool = True,
    min_floor: float = 1.0,
) -> tuple[pd.Series, dict[str, Any]]:
    cols = [target] + predictors
    sub = df[cols].dropna()
    if log_transform:
        sub = sub[(sub > 0).all(axis=1)]
    if len(sub) < 30:
        raise RuntimeError(f"Insufficient overlap ({len(sub)}) for {target} ~ {predictors}")

    def _design(frame: pd.DataFrame) -> np.ndarray:
        feats = [np.ones(len(frame), dtype=float)]
        for p in predictors:
            v = frame[p].to_numpy(dtype=float)
            feats.append(np.log(np.maximum(v, 0.1)) if log_transform else v)
        if include_season:
            doy = frame.index.day_of_year.to_numpy(dtype=float)
            ang = 2.0 * np.pi * doy / 365.25
            feats.extend([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)])
        return np.column_stack(feats)

    X_tr = _design(sub)
    y_raw = sub[target].to_numpy(dtype=float)
    y_tr = np.log(np.maximum(y_raw, 0.1)) if log_transform else y_raw
    beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    yhat_tr = X_tr @ beta
    resid = y_tr - yhat_tr
    ss_res_t = float(np.sum(resid**2))
    ss_tot_t = float(np.sum((y_tr - np.mean(y_tr)) ** 2))
    r2_trans = 1.0 - ss_res_t / ss_tot_t if ss_tot_t > 0 else 0.0

    smear = float(np.mean(np.exp(resid))) if log_transform else 1.0
    yhat_cfs = np.exp(yhat_tr) * smear if log_transform else np.maximum(yhat_tr, min_floor)
    ss_res_c = float(np.sum((y_raw - yhat_cfs) ** 2))
    ss_tot_c = float(np.sum((y_raw - np.mean(y_raw)) ** 2))
    r2_cfs = 1.0 - ss_res_c / ss_tot_c if ss_tot_c > 0 else 0.0

    pred_mask = df[predictors].notna().all(axis=1)
    if log_transform:
        pred_mask = pred_mask & (df[predictors] > 0).all(axis=1)
    pred = pd.Series(np.nan, index=df.index, dtype=float)
    if pred_mask.any():
        yp = _design(df.loc[pred_mask]) @ beta
        yp_cfs = np.exp(yp) * smear if log_transform else yp
        pred.loc[pred_mask] = np.maximum(yp_cfs, min_floor)

    diag = {
        "target": target,
        "predictors": predictors,
        "mode": "log_ols" if log_transform else "linear_ols",
        "include_season": include_season,
        "n_overlap_days": int(len(sub)),
        "r2_cfs": round(r2_cfs, 4),
        "r2_model_space": round(r2_trans, 4),
        "smearing_factor": round(smear, 4),
    }
    return pred, diag


def infill_daily_discharge(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = raw_df.copy()
    diagnostics: dict[str, Any] = {}

    for h in ("13011000", "13011500", "13011900", "13018300"):
        df[h] = df[h].interpolate(method="time", limit=14)

    for h, preds in [
        ("13011500", ["13011900", "13018300"]),
        ("13011900", ["13011500", "13018300"]),
        ("13018300", ["13011900", "13018750"]),
        ("13011000", ["13018750", "13011900"]),
    ]:
        if df[h].isna().any():
            pred, _ = _fit_ols_predict(df, h, preds, log_transform=True, include_season=True, min_floor=1.0)
            df[h] = df[h].fillna(pred)
            if df[h].isna().any():
                doy_med = df[h].groupby(df.index.day_of_year).transform("median")
                df[h] = df[h].fillna(doy_med)

    pred_8750, d_8750 = _fit_ols_predict(
        df, "13018750", ["13011000", "13011500", "13011900", "13018300"],
        log_transform=False, include_season=True, min_floor=500.0,
    )
    d_8750["days_infilled"] = int(df["13018750"].isna().sum())
    df["13018750"] = df["13018750"].fillna(pred_8750)
    diagnostics["13018750"] = d_8750

    pred_ml, d_ml = _fit_ols_predict(
        df, "13013650", ["13011000", "13011500", "13011900"],
        log_transform=False, include_season=True, min_floor=200.0,
    )
    pred_mg, d_mg = _fit_ols_predict(
        df, "13013650", ["13011000", "13011500", "13011900"],
        log_transform=True, include_season=True, min_floor=200.0,
    )
    pred_moose, d_moose = (pred_ml, d_ml) if d_ml["r2_cfs"] >= d_mg["r2_cfs"] else (pred_mg, d_mg)
    d_moose["days_infilled"] = int(df["13013650"].isna().sum())
    df["13013650"] = df["13013650"].fillna(pred_moose)
    diagnostics["13013650"] = d_moose

    pred_gv_k, d_gv_k = _fit_ols_predict(
        df, "13015000", ["13014500"], log_transform=True, include_season=False, min_floor=5.0,
    )
    pred_gv_r, d_gv_r = _fit_ols_predict(
        df, "13015000", ["13011900", "13018300", "13013650", "13018750"],
        log_transform=True, include_season=False, min_floor=5.0,
    )
    miss_b = int(df["13015000"].isna().sum())
    df["13015000"] = df["13015000"].fillna(pred_gv_k)
    miss_a = int(df["13015000"].isna().sum())
    df["13015000"] = df["13015000"].fillna(pred_gv_r)
    diagnostics["13015000"] = {
        "primary_kelly": {**d_gv_k, "days_infilled": miss_b - miss_a},
        "fallback_regional": {**d_gv_r, "days_infilled": miss_a},
        "days_infilled": miss_b,
    }

    pred_fc_p, d_fc_p = _fit_ols_predict(
        df, "13018350", ["13018000", "13018300"], log_transform=True, include_season=False, min_floor=10.0,
    )
    pred_fc_c, d_fc_c = _fit_ols_predict(
        df, "13018350", ["13018300", "13018750", "13013650"], log_transform=True, include_season=True, min_floor=10.0,
    )
    miss_b = int(df["13018350"].isna().sum())
    df["13018350"] = df["13018350"].fillna(pred_fc_p)
    miss_a = int(df["13018350"].isna().sum())
    df["13018350"] = df["13018350"].fillna(pred_fc_c)
    diagnostics["13018350"] = {
        "primary_flat_plus_cache": {**d_fc_p, "days_infilled": miss_b - miss_a},
        "fallback_cache_regional": {**d_fc_c, "days_infilled": miss_a},
        "days_infilled": miss_b,
    }

    pred_fish, d_fish = _fit_ols_predict(
        df, "13016450", ["13013650", "13018750", "13018300", "13011900"],
        log_transform=True, include_season=True, min_floor=15.0,
    )
    d_fish["days_infilled"] = int(df["13016450"].isna().sum())
    df["13016450"] = df["13016450"].fillna(pred_fish)
    diagnostics["13016450"] = d_fish

    pred_hob, d_hob = _fit_ols_predict(
        df, "13019500", ["13011900", "13011500", "13018300", "13018750"],
        log_transform=True, include_season=True, min_floor=40.0,
    )
    d_hob["days_infilled"] = int(df["13019500"].isna().sum())
    df["13019500"] = df["13019500"].fillna(pred_hob)
    diagnostics["13019500"] = d_hob

    full_idx = pd.date_range(DV_START_DATE, HIST_FULL_END_DATE, freq="D")
    out = df[list(PRIMARY_GAUGES.keys())].reindex(full_idx)
    for g in PRIMARY_GAUGES:
        hist_part = out.loc["1979-01-01":"2025-12-31", g]
        doy_med = hist_part.groupby(hist_part.index.day_of_year).median()
        obs_dec = out.loc["2026-12-01":"2026-12-07", g]
        clim_dec = np.array([float(doy_med.loc[d.day_of_year]) for d in obs_dec.index])
        ratio = float(np.clip(obs_dec.mean() / max(float(np.mean(clim_dec)), 1.0), 0.5, 2.0))
        tail_idx = out.loc["2026-12-08":"2026-12-31"].index
        out.loc[tail_idx, g] = [float(doy_med.loc[d.day_of_year]) * ratio for d in tail_idx]
        assert int(out[g].isna().sum()) == 0, f"NaNs remain in daily Q for {g}"

    return out, diagnostics


# ---------------------------------------------------------------------------
# 2. Rating Curves from Cached OGC Continuous Paired 00060 + 00065
# ---------------------------------------------------------------------------

def fit_rating_curve(site_no: str, pairs: list[dict[str, Any]], daily_q: pd.Series) -> dict[str, Any]:
    rating_note = "2021-2025 paired continuous 00060+00065 (cached)"
    if site_no == "13018750":
        yr2023 = [p for p in pairs if str(p.get("time", "")).startswith("2023")]
        if len(yr2023) >= 50:
            pairs = yr2023
            rating_note = "2023 unshifted open-water paired 00060+00065 (excludes 2024 low-flow control shift)"

    q = np.array([p["q_cfs"] for p in pairs], dtype=float)
    h = np.array([p["stage_ft"] for p in pairs], dtype=float)

    def power_law(qv: np.ndarray, c0: float, a: float, b: float) -> np.ndarray:
        return c0 + a * np.power(np.maximum(qv, 0.1), b)

    h_span = float(np.max(h) - np.min(h))
    q_med = float(np.median(q))
    p0 = [float(np.min(h)) - 0.5, max(h_span / max(q_med**0.35, 1.0), 1e-4), 0.35]
    bounds = ([-50.0, 1e-6, 0.05], [500.0, 500.0, 1.25])

    popt0, _ = curve_fit(power_law, q, h, p0=p0, bounds=bounds, maxfev=30000)
    res0 = h - power_law(q, *popt0)
    mad = float(np.median(np.abs(res0 - np.median(res0))))
    sigma = max(1.4826 * mad, 0.08)
    inlier = np.abs(res0) <= 3.5 * sigma
    if int(np.sum(inlier)) >= max(20, int(0.8 * len(q))):
        q_use, h_use = q[inlier], h[inlier]
        n_trimmed = int(len(q) - np.sum(inlier))
    else:
        q_use, h_use = q, h
        n_trimmed = 0

    popt, _ = curve_fit(power_law, q_use, h_use, p0=popt0, bounds=bounds, maxfev=40000)
    c0, a, b = float(popt[0]), float(popt[1]), float(popt[2])
    h_pred = power_law(q_use, c0, a, b)
    r2 = 1.0 - float(np.sum((h_use - h_pred) ** 2)) / max(float(np.sum((h_use - np.mean(h_use)) ** 2)), 1e-12)
    rmse_ft = float(np.sqrt(np.mean((h_use - h_pred) ** 2)))

    daily_stage = c0 + a * np.power(np.maximum(daily_q.to_numpy(dtype=float), 0.1), b)
    ds_s = pd.Series(daily_stage, index=daily_q.index)
    h_winter_mean = float(ds_s[ds_s.index.month.isin([1, 2])].mean())
    h_june_mean = float(ds_s[ds_s.index.month == 6].mean())
    h_nov_mean = float(ds_s[ds_s.index.month == 11].mean())
    h_overall_mean = float(ds_s.mean())
    h_winter_p15 = float(ds_s[ds_s.index.month.isin([1, 2])].quantile(0.15))
    h_june_p90 = float(ds_s[ds_s.index.month == 6].quantile(0.90))

    return {
        "site_no": site_no,
        "station_nm": PRIMARY_GAUGES[site_no],
        "formula": "stage_ft = c0 + a * (Q_cfs ** b)",
        "note": rating_note,
        "c0": round(c0, 6),
        "a": round(a, 6),
        "b": round(b, 6),
        "r2": round(r2, 4),
        "rmse_ft": round(rmse_ft, 4),
        "n_pairs": int(len(q_use)),
        "n_outliers_trimmed": n_trimmed,
        "mean_stage_ft_1979_2026": round(h_overall_mean, 4),
        "winter_to_june_mean_swing_ft": round(h_june_mean - h_winter_mean, 3),
        "winter_to_june_p15_p90_swing_ft": round(h_june_p90 - h_winter_p15, 3),
        "nov_mean_anom_ft": round(h_nov_mean - h_overall_mean, 3),
    }


def load_all_rating_curves(raw_dir: Path, daily_q: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    curves: dict[str, dict[str, Any]] = {}
    daily_stage_map: dict[str, np.ndarray] = {}
    for g in PRIMARY_GAUGES:
        pairs = json.loads((raw_dir / f"ogc_rating_{g}.json").read_text(encoding="utf-8"))
        rc = fit_rating_curve(g, pairs, daily_q[g])
        curves[g] = rc
        qv = np.maximum(daily_q[g].to_numpy(dtype=float), 0.1)
        daily_stage_map[g] = rc["c0"] + rc["a"] * np.power(qv, rc["b"])
    return curves, pd.DataFrame(daily_stage_map, index=daily_q.index)


# ---------------------------------------------------------------------------
# 3. Cached SNOTEL + PRISM-Bias-Corrected 3-Band Continuous Daily SWB
# ---------------------------------------------------------------------------

def load_snotel_daily(raw_dir: Path, raw_dv: pd.DataFrame) -> pd.DataFrame:
    raw_records = json.loads((raw_dir / "awdb_snotel_daily.json").read_text(encoding="utf-8"))
    full_idx = pd.date_range(DV_START_DATE, HIST_FULL_END_DATE, freq="D")
    wteq_df = pd.DataFrame(index=full_idx, dtype=float)
    tavg_df = pd.DataFrame(index=full_idx, dtype=float)

    for trip in SNOTEL_STATIONS:
        st_data = raw_records.get(trip, {})
        w_dict = st_data.get("WTEQ", {})
        t_dict = st_data.get("TAVG", {})
        if w_dict:
            s = pd.Series(w_dict, dtype=float)
            s.index = pd.to_datetime(s.index)
            s = s[s >= 0.0]
            wteq_df[trip] = s.reindex(full_idx)
        if t_dict:
            s = pd.Series(t_dict, dtype=float)
            s.index = pd.to_datetime(s.index)
            s = s[(s >= -60.0) & (s <= 110.0)]
            tavg_df[trip] = s.reindex(full_idx)

    wteq_interp = wteq_df.interpolate(method="time", limit=10)
    all4 = wteq_interp.dropna()
    all4_mean = all4.mean(axis=1)
    scale_factors = {
        trip: float(all4[trip].mean() / max(float(all4_mean.mean()), 1e-6))
        for trip in wteq_interp.columns
    }

    def _combine(cols: list[str]) -> pd.Series:
        vals = wteq_interp[cols].to_numpy(dtype=float)
        wts = np.array([scale_factors[c] for c in cols], dtype=float)
        valid = np.isfinite(vals)
        num = np.where(valid, vals, 0.0).sum(axis=1)
        den = np.where(valid, wts[None, :], 0.0).sum(axis=1)
        arr = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        return pd.Series(arr, index=full_idx)

    raw_basin = _combine(list(wteq_interp.columns))
    low_cols = [c for c in LOW_ELEV_SNOTEL if c in wteq_interp.columns]
    high_cols = [c for c in HIGH_ELEV_SNOTEL if c in wteq_interp.columns]
    raw_low = _combine(low_cols)
    raw_high = _combine(high_cols)

    def _backfill_and_tail(series: pd.Series) -> pd.Series:
        first_obs = series.first_valid_index()
        s = series.interpolate(method="time", limit=30)
        if first_obs is not None and first_obs > full_idx[0]:
            obs_sub = s.loc[first_obs:"2025-12-31"]
            doy_clim = obs_sub.groupby(obs_sub.index.day_of_year).median()
            clim_peak = float(doy_clim.max())
            yr_scales: dict[int, float] = {}
            xs, ys = [], []
            for yr in range(first_obs.year + 1, 2026):
                pk = float(s.loc[f"{yr}-01-01":f"{yr}-12-31"].max())
                q_mj = raw_dv.loc[f"{yr}-05-01":f"{yr}-07-31", ["13011900", "13018300"]].mean()
                if math.isfinite(pk) and pk > 0 and q_mj.notna().all():
                    xs.append([1.0, float(q_mj["13011900"]), float(q_mj["13018300"])])
                    ys.append(pk)
            if len(xs) >= 10:
                coef, *_ = np.linalg.lstsq(np.asarray(xs), np.asarray(ys), rcond=None)
                for yr in range(START_YEAR, first_obs.year + 1):
                    q_mj = raw_dv.loc[f"{yr}-05-01":f"{yr}-07-31", ["13011900", "13018300"]].mean()
                    if q_mj.notna().all():
                        pred_pk = float(np.dot(coef, [1.0, float(q_mj["13011900"]), float(q_mj["13018300"])]))
                        yr_scales[yr] = float(np.clip(pred_pk / max(clim_peak, 1.0), 0.45, 1.80))
            pre_mask = s.index < first_obs
            s.loc[pre_mask] = [
                float(doy_clim.get(d.day_of_year, 0.0)) * yr_scales.get(d.year, 1.0)
                for d in s.index[pre_mask]
            ]
        last_obs = series.last_valid_index()
        if last_obs is not None and last_obs < full_idx[-1]:
            obs_sub = s.loc["1981-01-01":"2025-12-31"]
            doy_clim = obs_sub.groupby(obs_sub.index.day_of_year).median()
            tail_idx = s.index[s.index > last_obs]
            base_obs = float(s.loc[last_obs])
            base_clim = float(doy_clim.get(last_obs.day_of_year, base_obs))
            s.loc[tail_idx] = [
                max(0.0, base_obs + (float(doy_clim.get(d.day_of_year, base_clim)) - base_clim))
                for d in tail_idx
            ]
        return s.interpolate(method="time").bfill().ffill()

    out = pd.DataFrame(index=full_idx)
    out["wteq_in"] = _backfill_and_tail(raw_basin)
    out["low_wteq_in"] = _backfill_and_tail(raw_low)
    out["high_wteq_in"] = _backfill_and_tail(raw_high)
    out["tavg_f"] = tavg_df.mean(axis=1).interpolate(method="time").bfill().ffill()
    out["low_tavg_f"] = tavg_df[low_cols].mean(axis=1).interpolate(method="time").bfill().ffill()

    dw = (-out["wteq_in"].diff().fillna(0.0)).clip(lower=0.0, upper=4.0)
    dw_low = (-out["low_wteq_in"].diff().fillna(0.0)).clip(lower=0.0, upper=4.0)
    dw_high = (-out["high_wteq_in"].diff().fillna(0.0)).clip(lower=0.0, upper=4.0)
    out["snotel_melt_mm"] = dw * IN_TO_MM
    out["snotel_low_elev_melt_mm"] = dw_low * IN_TO_MM
    out["snotel_high_elev_melt_mm"] = dw_high * IN_TO_MM
    return out


def _interp_monthly_to_doy(monthly_vals: np.ndarray, doy: np.ndarray) -> np.ndarray:
    m_doy = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
    m_doy_ext = np.concatenate([[m_doy[-1] - 365.0], m_doy, [m_doy[0] + 365.0]])
    v_ext = np.concatenate([[monthly_vals[-1]], monthly_vals, [monthly_vals[0]]])
    return np.interp(doy, m_doy_ext, v_ext)


def _run_daily_snow_soil_et_band(
    precip_mm: np.ndarray,
    tmean_c: np.ndarray,
    tmax_c: np.ndarray,
    pet_mm_d: np.ndarray,
    s_max_mm: float,
    ddf_mm_c_d: float,
    use_40f_gate: bool,
    t_snow_c: float = 0.5,
    spinup_days: int = 730,
) -> dict[str, np.ndarray]:
    """Run continuous daily snow + soil-moisture bucket + actual ET water balance.

    Spins up for 2 full calendar years by prepending the first `spinup_days`
    before day 0 (zero artificial Jan 1 SWE reset!).
    """
    n = len(precip_mm)
    # Build spinup prefix using first 2 years (1979-1980) to equilibrate winter SWE & soil storage
    pre_n = min(spinup_days, n)
    p_ext = np.concatenate([precip_mm[:pre_n], precip_mm])
    tm_ext = np.concatenate([tmean_c[:pre_n], tmean_c])
    tx_ext = np.concatenate([tmax_c[:pre_n], tmax_c])
    pet_ext = np.concatenate([pet_mm_d[:pre_n], pet_mm_d])

    tx_f_ext = tx_ext * 9.0 / 5.0 + 32.0
    tx10_f_ext = pd.Series(tx_f_ext).rolling(10, min_periods=1).mean().to_numpy(dtype=np.float64)

    n_ext = len(p_ext)
    snow_in = np.where(tm_ext <= t_snow_c, p_ext, 0.0)
    rain_in = np.where(tm_ext > t_snow_c, p_ext, 0.0)

    swe = 0.0
    sm = 0.5 * s_max_mm
    melt_ext = np.zeros(n_ext, dtype=np.float64)
    swe_ext = np.zeros(n_ext, dtype=np.float64)
    aet_ext = np.zeros(n_ext, dtype=np.float64)
    perc_ext = np.zeros(n_ext, dtype=np.float64)
    sm_ext = np.zeros(n_ext, dtype=np.float64)

    for i in range(n_ext):
        swe += snow_in[i]
        melt = 0.0
        if swe > 0.0:
            if use_40f_gate:
                if tx10_f_ext[i] >= VALLEY_THAW_THRESHOLD_F:
                    eff_t = max(tm_ext[i], 0.35 * max(tx_ext[i], 0.0))
                    melt = min(swe, ddf_mm_c_d * max(eff_t, 0.35))
            else:
                if tm_ext[i] > -0.5 or tx_ext[i] > 2.5:
                    eff_t = max(tm_ext[i] + 0.5, 0.30 * max(tx_ext[i] - 1.0, 0.0))
                    melt = min(swe, ddf_mm_c_d * max(eff_t, 0.0))
        swe -= melt
        w_in = rain_in[i] + melt

        # Soil-moisture bucket with water-limited actual ET:
        # E_act(t) = PET_PRISM(t) * min(1, S(t) / (0.6 * S_max))
        # Modest 5% cobble/gravel macropore preferential bypass during liquid input
        bypass = 0.05 * w_in
        sm_pre = sm + (w_in - bypass)
        et_fac = min(1.0, sm_pre / max(0.6 * s_max_mm, 1e-6))
        aet = min(sm_pre, pet_ext[i] * et_fac)
        sm_after_et = max(0.0, sm_pre - aet)
        excess = max(0.0, sm_after_et - s_max_mm)
        sm = sm_after_et - excess
        perc = excess + bypass

        melt_ext[i] = melt
        swe_ext[i] = swe
        aet_ext[i] = aet
        perc_ext[i] = perc
        sm_ext[i] = sm

    sl = slice(pre_n, n_ext)
    return {
        "precip_mm": p_ext[sl],
        "rain_mm": rain_in[sl],
        "snow_mm": snow_in[sl],
        "melt_mm": melt_ext[sl],
        "swe_mm": swe_ext[sl],
        "aet_mm": aet_ext[sl],
        "perc_mm": perc_ext[sl],
        "sm_mm": sm_ext[sl],
        "tmax10_f": tx10_f_ext[sl],
        "tmax_f": tx_f_ext[sl],
    }


def build_prism_corrected_3band_swb_daily(
    raw_dir: Path,
    prism_npz: Path,
    snotel_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build PRISM-bias-corrected continuous daily snow/soil/ET SWB across 3 bands:
      - valley   (<= 2,050 m)
      - foothill (2,050 - 2,350 m)
      - mountain (> 2,350 m)
    """
    merged = json.loads((raw_dir / "openmeteo_jac_daily.json").read_text(encoding="utf-8"))
    raw_idx = pd.to_datetime(merged["time"])
    df = pd.DataFrame(
        {
            "era5_precip_mm": pd.to_numeric(pd.Series(merged["precipitation_sum"]), errors="coerce").to_numpy(),
            "era5_snowfall_cm": pd.to_numeric(pd.Series(merged["snowfall_sum"]), errors="coerce").to_numpy(),
            "era5_temp_c": pd.to_numeric(pd.Series(merged["temperature_2m_mean"]), errors="coerce").to_numpy(),
        },
        index=raw_idx,
    ).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    full_idx = pd.date_range(DV_START_DATE, HIST_FULL_END_DATE, freq="D")
    last_om_dt = df.index.max()
    hist_sub = df.loc["1979-01-01":"2025-12-31"]
    doy_p = hist_sub["era5_precip_mm"].groupby(hist_sub.index.day_of_year).mean()
    doy_s = hist_sub["era5_snowfall_cm"].groupby(hist_sub.index.day_of_year).mean()
    doy_t = hist_sub["era5_temp_c"].groupby(hist_sub.index.day_of_year).median()

    df = df.reindex(full_idx)
    tail_mask = df.index > last_om_dt
    df.loc[tail_mask, "era5_precip_mm"] = [float(doy_p.loc[d.day_of_year]) for d in df.index[tail_mask]]
    df.loc[tail_mask, "era5_snowfall_cm"] = [float(doy_s.loc[d.day_of_year]) for d in df.index[tail_mask]]
    df.loc[tail_mask, "era5_temp_c"] = [float(doy_t.loc[d.day_of_year]) for d in df.index[tail_mask]]

    df["era5_precip_mm"] = df["era5_precip_mm"].fillna(0.0).clip(lower=0.0)
    df["era5_snowfall_cm"] = df["era5_snowfall_cm"].fillna(0.0).clip(lower=0.0)
    df["era5_temp_c"] = df["era5_temp_c"].interpolate(method="time").bfill().ffill()

    # Sample PRISM 800 m monthly normals (ppt, tmean, tmax, pet0_mm_d) for the 3 elevation bands
    band_prism: dict[str, dict[str, np.ndarray]] = {}
    with np.load(prism_npz) as pr:
        tr = pr["transform_6"]  # [dx, 0, x0, 0, dy, y0]
        ny, nx = pr["tmean"].shape[1], pr["tmean"].shape[2]
        for bname, pts in BAND_PRISM_PTS.items():
            ppt_s, tm_s, tx_s, pet_s = [], [], [], []
            for _, lon, lat in pts:
                col = int(np.clip(round((lon - float(tr[2])) / float(tr[0])), 0, nx - 1))
                row = int(np.clip(round((lat - float(tr[5])) / float(tr[4])), 0, ny - 1))
                ppt_s.append(np.array(pr["ppt"][:, row, col], dtype=np.float64))
                tm_s.append(np.array(pr["tmean"][:, row, col], dtype=np.float64))
                tx_s.append(np.array(pr["tmax"][:, row, col], dtype=np.float64))
                pet_s.append(np.array(pr["pet0_mm_d"][:, row, col], dtype=np.float64))
            band_prism[bname] = {
                "ppt_m": np.mean(ppt_s, axis=0),
                "tmean_m": np.mean(tm_s, axis=0),
                "tmax_m": np.mean(tx_s, axis=0),
                "pet0_m_d": np.mean(pet_s, axis=0),
            }

    # ERA5 1979-2025 climatological annual mean precip & monthly mean temp
    norm_sub = df.loc["1979-01-01":f"{NORM_END_YEAR}-12-31"]
    n_norm_yrs = NORM_END_YEAR - START_YEAR + 1
    era5_ann_ppt_mm = float(norm_sub["era5_precip_mm"].sum() / n_norm_yrs)
    era5_m_tmean_c = norm_sub.groupby(norm_sub.index.month)["era5_temp_c"].mean().to_numpy(dtype=np.float64)
    era5_m_ppt_mm = (norm_sub.groupby(norm_sub.index.month)["era5_precip_mm"].sum() / n_norm_yrs).to_numpy(dtype=np.float64)

    doy = df.index.day_of_year.to_numpy(dtype=np.float64)
    era5_p_arr = df["era5_precip_mm"].to_numpy(dtype=np.float64)
    era5_t_arr = df["era5_temp_c"].to_numpy(dtype=np.float64)

    # Run continuous daily snow + soil-bucket + ET water balance for each band
    band_configs = {
        "valley": {"s_max_mm": 65.0, "ddf": VALLEY_DDF_MM_C_DAY, "use_40f_gate": True, "t_snow_c": 0.5},
        "foothill": {"s_max_mm": 60.0, "ddf": FOOTHILL_DDF_MM_C_DAY, "use_40f_gate": False, "t_snow_c": 0.5},
        "mountain": {"s_max_mm": 55.0, "ddf": MOUNTAIN_DDF_MM_C_DAY, "use_40f_gate": False, "t_snow_c": 0.5},
    }

    swb_meta: dict[str, Any] = {
        "era5_mean_annual_ppt_mm_1979_2025": round(era5_ann_ppt_mm, 2),
        "bands": {},
    }

    for bname, cfg in band_configs.items():
        bp = band_prism[bname]
        prism_ann_ppt_mm = float(np.sum(bp["ppt_m"]))
        # Monthly PRISM / ERA5 bias factor (clipped smoothly so seasonal cycle & annual total match PRISM 800 m)
        m_ratio = np.clip(bp["ppt_m"] / np.maximum(era5_m_ppt_mm, 5.0), 0.35, 1.85)
        raw_ratio_d = _interp_monthly_to_doy(m_ratio, doy)
        # Re-normalize scalar so 1979-2025 annual precip EXACTLY equals PRISM 800 m band annual precip
        p_prelim = era5_p_arr * raw_ratio_d
        norm_mask = df.index.year <= NORM_END_YEAR
        prelim_ann = float(p_prelim[norm_mask].sum() / n_norm_yrs)
        scalar_fix = prism_ann_ppt_mm / max(prelim_ann, 1.0)
        p_band = p_prelim * scalar_fix

        tmean_off_d = _interp_monthly_to_doy(bp["tmean_m"] - era5_m_tmean_c, doy)
        tmax_off_d = _interp_monthly_to_doy(bp["tmax_m"] - era5_m_tmean_c, doy)
        pet_d = np.maximum(0.0, _interp_monthly_to_doy(bp["pet0_m_d"], doy))

        tm_band = era5_t_arr + tmean_off_d
        tx_band = era5_t_arr + tmax_off_d

        res = _run_daily_snow_soil_et_band(
            precip_mm=p_band,
            tmean_c=tm_band,
            tmax_c=tx_band,
            pet_mm_d=pet_d,
            s_max_mm=cfg["s_max_mm"],
            ddf_mm_c_d=cfg["ddf"],
            use_40f_gate=cfg["use_40f_gate"],
            t_snow_c=cfg["t_snow_c"],
        )
        # Blend mountain/foothill percolation gently with SNOTEL snowpack melt timing so high-elevation
        # interannual snowpack dynamics (Phillips Bench / GV Summit / Base Camp / Granite Ck) are preserved
        if bname == "mountain":
            snotel_m = snotel_daily["snotel_high_elev_melt_mm"].to_numpy(dtype=np.float64)
            snotel_ann = float(snotel_m[norm_mask].sum() / n_norm_yrs)
            perc_ann = float(res["perc_mm"][norm_mask].sum() / n_norm_yrs)
            snotel_scaled = snotel_m * (perc_ann / max(snotel_ann, 1.0))
            perc_final = 0.65 * res["perc_mm"] + 0.35 * snotel_scaled
        elif bname == "foothill":
            snotel_l = snotel_daily["snotel_low_elev_melt_mm"].to_numpy(dtype=np.float64)
            snotel_ann = float(snotel_l[norm_mask].sum() / n_norm_yrs)
            perc_ann = float(res["perc_mm"][norm_mask].sum() / n_norm_yrs)
            snotel_scaled = snotel_l * (perc_ann / max(snotel_ann, 1.0))
            perc_final = 0.75 * res["perc_mm"] + 0.25 * snotel_scaled
        else:
            perc_final = res["perc_mm"]

        df[f"{bname}_ppt_mm"] = res["precip_mm"]
        df[f"{bname}_rain_mm"] = res["rain_mm"]
        df[f"{bname}_melt_mm"] = res["melt_mm"]
        df[f"{bname}_swe_mm"] = res["swe_mm"]
        df[f"{bname}_aet_mm"] = res["aet_mm"]
        df[f"{bname}_perc_mm"] = perc_final

        if bname == "valley":
            df["tmean_valley_c"] = tm_band
            df["tmax_valley_f"] = res["tmax_f"]
            df["tmax10_valley_f"] = res["tmax10_f"]
            df["is_thaw_gate_open"] = (res["tmax10_f"] >= VALLEY_THAW_THRESHOLD_F).astype(int)

        ann_ppt = float(res["precip_mm"][norm_mask].sum() / n_norm_yrs)
        ann_melt = float(res["melt_mm"][norm_mask].sum() / n_norm_yrs)
        ann_aet = float(res["aet_mm"][norm_mask].sum() / n_norm_yrs)
        ann_perc = float(perc_final[norm_mask].sum() / n_norm_yrs)
        ann_pet = float(pet_d[norm_mask].sum() / n_norm_yrs)
        swb_meta["bands"][bname] = {
            "prism_annual_ppt_mm": round(prism_ann_ppt_mm, 2),
            "bias_factor_overall": round(prism_ann_ppt_mm / max(era5_ann_ppt_mm, 1.0), 4),
            "s_max_mm": cfg["s_max_mm"],
            "ddf_mm_c_d": cfg["ddf"],
            "use_40f_gate": cfg["use_40f_gate"],
            "annual_1979_2025_ppt_mm": round(ann_ppt, 2),
            "annual_1979_2025_melt_mm": round(ann_melt, 2),
            "annual_1979_2025_pet_mm": round(ann_pet, 2),
            "annual_1979_2025_aet_mm": round(ann_aet, 2),
            "annual_1979_2025_perc_mm": round(ann_perc, 2),
            "perc_over_ppt_frac": round(ann_perc / max(ann_ppt, 1.0), 4),
        }

    swb_meta["vadose_lag_formula_months"] = "tau_vad(r,c) = clip(d_vad_m / 8.0, 0.10, 2.0)"
    swb_meta["note"] = (
        "PRISM-bias-corrected continuous daily snow/soil-bucket/ET SWB (1979-2026 with 2-yr spinup, "
        "zero artificial Jan 1 SWE reset). Monthly deep percolation per band is normalized by its "
        "1979-2025 day-weighted mean so swb_weight_{valley,foothill,mountain} have exact mean = 1.0000 "
        "and preserve strict SS-vs-transient recharge conservation."
    )
    return df, swb_meta


# ---------------------------------------------------------------------------
# 4. Monthly Assembly (SP 1 SS + SP 2..697 = 696 Months, 1979-01 .. 2036-12)
# ---------------------------------------------------------------------------

def month_bounds(year: int, month: int) -> tuple[dt.date, dt.date, int, float]:
    ndays = calendar.monthrange(year, month)[1]
    d0 = dt.date(year, month, 1)
    d1 = dt.date(year, month, ndays)
    days_in_year = 366 if calendar.isleap(year) else 365
    doy_mid = (d0.timetuple().tm_yday - 1) + ndays / 2.0
    year_mid = round(year + doy_mid / days_in_year, 5)
    return d0, d1, ndays, year_mid


def build_monthly_forcing(
    site_meta: dict[str, dict[str, Any]],
    daily_q: pd.DataFrame,
    daily_stage_ft: pd.DataFrame,
    rating_curves: dict[str, dict[str, Any]],
    infill_diag: dict[str, Any],
    snotel_daily: pd.DataFrame,
    swb_daily: pd.DataFrame,
    swb_meta: dict[str, Any],
    sw_transfers: dict[str, Any],
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    # Extract physical schedules from M10 science priors
    irrig_list = [float(x) for x in sw_transfers["mass_conserving_irrigation_schedule"]["monthly_irrig_mult_jan_dec"]]
    assert len(irrig_list) == 12
    ss_irrig_mult = float(np.mean(irrig_list))

    sp_ditch_list = [float(x) for x in sw_transfers["south_park_supply_ditch"]["monthly_cfs_jan_dec"]]
    fc_div_gross_list = [float(x) for x in sw_transfers["flat_creek_diversions"]["monthly_gross_cfs_jan_dec"]]
    fc_div_net_list = [float(x) for x in sw_transfers["flat_creek_diversions"]["monthly_net_consumptive_cfs_jan_dec"]]
    thaw_wells_list = [float(x) for x in sw_transfers["jackson_winter_thaw_wells"]["monthly_cfs_jan_dec"]]

    annual_peak_swe = {
        yr: float(snotel_daily.loc[f"{yr}-01-01":f"{yr}-12-31", "wteq_in"].max())
        for yr in range(START_YEAR, HIST_END_YEAR + 1)
    }

    hist_rows: list[dict[str, Any]] = []
    for yr in range(START_YEAR, HIST_END_YEAR + 1):
        for mo in range(1, 13):
            d0, d1, ndays, year_mid = month_bounds(yr, mo)
            s0, s1 = d0.isoformat(), d1.isoformat()

            q_sl = daily_q.loc[s0:s1]
            st_sl = daily_stage_ft.loc[s0:s1]
            sn_sl = snotel_daily.loc[s0:s1]
            sw_sl = swb_daily.loc[s0:s1]
            assert len(q_sl) == ndays and len(sn_sl) == ndays and len(sw_sl) == ndays

            q_dict = {g: float(q_sl[g].mean()) for g in PRIMARY_GAUGES}
            stage_dict = {g: float(st_sl[g].mean()) for g in PRIMARY_GAUGES}

            val_perc_mm = float(sw_sl["valley_perc_mm"].sum())
            fth_perc_mm = float(sw_sl["foothill_perc_mm"].sum())
            mtn_perc_mm = float(sw_sl["mountain_perc_mm"].sum())

            val_melt_mm = float(sw_sl["valley_melt_mm"].sum())
            val_rain_mm = float(sw_sl["valley_rain_mm"].sum())
            val_aet_mm = float(sw_sl["valley_aet_mm"].sum())
            val_ppt_mm = float(sw_sl["valley_ppt_mm"].sum())
            val_swe_max = float(sw_sl["valley_swe_mm"].max())
            val_swe_end = float(sw_sl["valley_swe_mm"].iloc[-1])

            snotel_melt_mm = float(sn_sl["snotel_melt_mm"].sum())
            snotel_low_melt_mm = float(sn_sl["snotel_low_elev_melt_mm"].sum())
            snotel_m_max_swe = float(sn_sl["wteq_in"].max())

            mi = mo - 1
            hist_rows.append({
                "year": yr,
                "month": mo,
                "quarter": mi // 3 + 1,
                "month_in_quarter": mi % 3 + 1,
                "start_date": s0,
                "end_date": s1,
                "ndays": ndays,
                "year_mid": year_mid,
                "q_cfs_raw": q_dict,
                "stage_ft_raw": stage_dict,
                "val_rate_mm_d": val_perc_mm / float(ndays),
                "fth_rate_mm_d": fth_perc_mm / float(ndays),
                "mtn_rate_mm_d": mtn_perc_mm / float(ndays),
                "mfr_rate_mm_d": snotel_melt_mm / float(ndays),
                "val_perc_mm": val_perc_mm,
                "fth_perc_mm": fth_perc_mm,
                "mtn_perc_mm": mtn_perc_mm,
                "valley_melt_mm": val_melt_mm,
                "valley_rain_mm": val_rain_mm,
                "valley_aet_mm": val_aet_mm,
                "valley_ppt_mm": val_ppt_mm,
                "valley_swe_max_mm": val_swe_max,
                "valley_swe_end_mm": val_swe_end,
                "valley_tmax_mean_f": float(sw_sl["tmax_valley_f"].mean()),
                "valley_tmax10_max_f": float(sw_sl["tmax10_valley_f"].max()),
                "days_tmax10_ge_40f": int(sw_sl["is_thaw_gate_open"].sum()),
                "snotel_melt_mm": snotel_melt_mm,
                "snotel_low_elev_melt_mm": snotel_low_melt_mm,
                "snotel_peak_swe_in": annual_peak_swe[yr],
                "snotel_m_max_swe_in": snotel_m_max_swe,
                "jac_precip_mm": float(sw_sl["era5_precip_mm"].sum()),
                "jac_tmean_c": float(sw_sl["tmean_valley_c"].mean()),
                "irrig_mult": irrig_list[mi],
                "south_park_supply_ditch_cfs": sp_ditch_list[mi],
                "flat_creek_diversions_cfs": fc_div_gross_list[mi],
                "flat_creek_net_consumptive_cfs": fc_div_net_list[mi],
                "jackson_thaw_wells_cfs": thaw_wells_list[mi],
            })

    assert len(hist_rows) == 576

    # Day-weighted long-term means:
    # - Stage/Q over full 1979-2026 (matches steady-state stage_anom_m zero mean)
    # - SWB band weights normalized strictly over 1979-2025 (47 complete years) so mean == 1.0000
    tot_days_all = float(sum(r["ndays"] for r in hist_rows))
    norm_rows = [r for r in hist_rows if r["year"] <= NORM_END_YEAR]
    tot_days_norm = float(sum(r["ndays"] for r in norm_rows))

    steady_q = {
        g: float(sum(r["q_cfs_raw"][g] * r["ndays"] for r in hist_rows) / tot_days_all)
        for g in PRIMARY_GAUGES
    }
    steady_stage_ft = {
        g: float(sum(r["stage_ft_raw"][g] * r["ndays"] for r in hist_rows) / tot_days_all)
        for g in PRIMARY_GAUGES
    }

    mean_val_rate = float(sum(r["val_rate_mm_d"] * r["ndays"] for r in norm_rows) / tot_days_norm)
    mean_fth_rate = float(sum(r["fth_rate_mm_d"] * r["ndays"] for r in norm_rows) / tot_days_norm)
    mean_mtn_rate = float(sum(r["mtn_rate_mm_d"] * r["ndays"] for r in norm_rows) / tot_days_norm)
    mean_mfr_rate = float(sum(r["mfr_rate_mm_d"] * r["ndays"] for r in norm_rows) / tot_days_norm)

    months_out: list[dict[str, Any]] = []
    hist_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    sp_index = 2

    for r in hist_rows:
        w_val = r["val_rate_mm_d"] / max(mean_val_rate, 1e-12)
        w_fth = r["fth_rate_mm_d"] / max(mean_fth_rate, 1e-12)
        w_mtn = r["mtn_rate_mm_d"] / max(mean_mtn_rate, 1e-12)
        mfr_mult = r["mfr_rate_mm_d"] / max(mean_mfr_rate, 1e-12)
        # Basin-composite rch_mult (area-weighted ~43% valley, 22% foothill, 35% mountain)
        rch_mult = 0.43 * w_val + 0.22 * w_fth + 0.35 * w_mtn

        entry = {
            "sp_index": sp_index,
            "year": r["year"],
            "month": r["month"],
            "quarter": r["quarter"],
            "month_in_quarter": r["month_in_quarter"],
            "start_date": r["start_date"],
            "end_date": r["end_date"],
            "ndays": r["ndays"],
            "year_mid": r["year_mid"],
            "is_projected": False,
            "q_cfs": {g: round(r["q_cfs_raw"][g], 2) for g in PRIMARY_GAUGES},
            "stage_ft": {g: round(r["stage_ft_raw"][g], 3) for g in PRIMARY_GAUGES},
            "stage_anom_m": {
                g: round((r["stage_ft_raw"][g] - steady_stage_ft[g]) * FT_TO_M, 4)
                for g in PRIMARY_GAUGES
            },
            # Mass-conserving dimensionless 3-band SWB recharge weights (1979-2025 mean == 1.0000!)
            "swb_weight_valley": round(w_val, 5),
            "swb_weight_foothill": round(w_fth, 5),
            "swb_weight_mountain": round(w_mtn, 5),
            "rch_mult": round(rch_mult, 5),
            "valley_thaw_mult": round(w_val, 5),
            "mfr_melt_mult": round(mfr_mult, 5),
            # Physical canal & thaw-well schedules (strictly SS-mass-conserving)
            "irrig_mult": round(r["irrig_mult"], 4),
            "south_park_supply_ditch_cfs": round(r["south_park_supply_ditch_cfs"], 2),
            "flat_creek_diversions_cfs": round(r["flat_creek_diversions_cfs"], 2),
            "flat_creek_net_consumptive_cfs": round(r["flat_creek_net_consumptive_cfs"], 2),
            "jackson_thaw_wells_cfs": round(r["jackson_thaw_wells_cfs"], 2),
            # Physical SWB diagnostics (mm)
            "valley_perc_mm": round(r["val_perc_mm"], 2),
            "foothill_perc_mm": round(r["fth_perc_mm"], 2),
            "mountain_perc_mm": round(r["mtn_perc_mm"], 2),
            "valley_thaw_melt_mm": round(r["valley_melt_mm"], 2),
            "valley_thaw_rch_mm": round(r["val_perc_mm"], 2),
            "valley_rain_mm": round(r["valley_rain_mm"], 2),
            "valley_aet_mm": round(r["valley_aet_mm"], 2),
            "valley_ppt_mm": round(r["valley_ppt_mm"], 2),
            "valley_swe_max_mm": round(r["valley_swe_max_mm"], 2),
            "valley_swe_end_mm": round(r["valley_swe_end_mm"], 2),
            "valley_tmax_mean_f": round(r["valley_tmax_mean_f"], 2),
            "valley_tmax10_max_f": round(r["valley_tmax10_max_f"], 2),
            "days_tmax10_ge_40f": r["days_tmax10_ge_40f"],
            "snotel_melt_mm": round(r["snotel_melt_mm"], 2),
            "snotel_low_elev_melt_mm": round(r["snotel_low_elev_melt_mm"], 2),
            "snotel_peak_swe_in": round(r["snotel_peak_swe_in"], 2),
            "snotel_m_max_swe_in": round(r["snotel_m_max_swe_in"], 2),
            "jac_precip_mm": round(r["jac_precip_mm"], 2),
            "jac_tmean_c": round(r["jac_tmean_c"], 2),
        }
        months_out.append(entry)
        hist_lookup[(r["year"], r["month"])] = entry
        sp_index += 1

    # Append 120 projected months (2027-01 .. 2036-12) repeating 2016-01 .. 2025-12
    offset = PROJ_START_YEAR - PROJ_SOURCE_START_YEAR
    for yr in range(PROJ_START_YEAR, PROJ_END_YEAR + 1):
        src_yr = yr - offset
        for mo in range(1, 13):
            d0, d1, ndays, year_mid = month_bounds(yr, mo)
            src = hist_lookup[(src_yr, mo)]
            scale_days = float(ndays) / float(src["ndays"])
            mi = mo - 1
            months_out.append({
                "sp_index": sp_index,
                "year": yr,
                "month": mo,
                "quarter": mi // 3 + 1,
                "month_in_quarter": mi % 3 + 1,
                "start_date": d0.isoformat(),
                "end_date": d1.isoformat(),
                "ndays": ndays,
                "year_mid": year_mid,
                "is_projected": True,
                "projected_from_year": src_yr,
                "q_cfs": dict(src["q_cfs"]),
                "stage_ft": dict(src["stage_ft"]),
                "stage_anom_m": dict(src["stage_anom_m"]),
                "swb_weight_valley": src["swb_weight_valley"],
                "swb_weight_foothill": src["swb_weight_foothill"],
                "swb_weight_mountain": src["swb_weight_mountain"],
                "rch_mult": src["rch_mult"],
                "valley_thaw_mult": src["valley_thaw_mult"],
                "mfr_melt_mult": src["mfr_melt_mult"],
                "irrig_mult": round(irrig_list[mi], 4),
                "south_park_supply_ditch_cfs": round(sp_ditch_list[mi], 2),
                "flat_creek_diversions_cfs": round(fc_div_gross_list[mi], 2),
                "flat_creek_net_consumptive_cfs": round(fc_div_net_list[mi], 2),
                "jackson_thaw_wells_cfs": round(thaw_wells_list[mi], 2),
                "valley_perc_mm": round(src["valley_perc_mm"] * scale_days, 2),
                "foothill_perc_mm": round(src["foothill_perc_mm"] * scale_days, 2),
                "mountain_perc_mm": round(src["mountain_perc_mm"] * scale_days, 2),
                "valley_thaw_melt_mm": round(src["valley_thaw_melt_mm"] * scale_days, 2),
                "valley_thaw_rch_mm": round(src["valley_thaw_rch_mm"] * scale_days, 2),
                "valley_rain_mm": round(src["valley_rain_mm"] * scale_days, 2),
                "valley_aet_mm": round(src["valley_aet_mm"] * scale_days, 2),
                "valley_ppt_mm": round(src["valley_ppt_mm"] * scale_days, 2),
                "valley_swe_max_mm": src["valley_swe_max_mm"],
                "valley_swe_end_mm": src["valley_swe_end_mm"],
                "valley_tmax_mean_f": src["valley_tmax_mean_f"],
                "valley_tmax10_max_f": src["valley_tmax10_max_f"],
                "days_tmax10_ge_40f": src["days_tmax10_ge_40f"],
                "snotel_melt_mm": round(src["snotel_melt_mm"] * scale_days, 2),
                "snotel_low_elev_melt_mm": round(src["snotel_low_elev_melt_mm"] * scale_days, 2),
                "snotel_peak_swe_in": src["snotel_peak_swe_in"],
                "snotel_m_max_swe_in": src["snotel_m_max_swe_in"],
                "jac_precip_mm": round(src["jac_precip_mm"] * scale_days, 2),
                "jac_tmean_c": src["jac_tmean_c"],
            })
            sp_index += 1

    # Climatological summaries (1979-2025)
    norm_months = [m for m in months_out if (not m["is_projected"]) and int(m["year"]) <= NORM_END_YEAR]
    hist_months = [m for m in months_out if not m["is_projected"]]

    def _monthly_mean(key: str) -> dict[str, float]:
        return {
            f"M{mo:02d}": round(float(np.mean([m[key] for m in norm_months if m["month"] == mo])), 4)
            for mo in range(1, 13)
        }

    stage_swing_audit: dict[str, Any] = {}
    for g in PRIMARY_GAUGES:
        m_anom_ft = {
            mo: float(np.mean([m["stage_anom_m"][g] * M_TO_FT for m in hist_months if m["month"] == mo]))
            for mo in range(1, 13)
        }
        ann_swings = []
        for yr in range(START_YEAR, HIST_END_YEAR + 1):
            yr_vals = [m["stage_anom_m"][g] * M_TO_FT for m in hist_months if m["year"] == yr]
            ann_swings.append(max(yr_vals) - min(yr_vals))
        stage_swing_audit[g] = {
            "station_nm": PRIMARY_GAUGES[g],
            "mean_jan_feb_to_jun_swing_ft": round(m_anom_ft[6] - 0.5 * (m_anom_ft[1] + m_anom_ft[2]), 3),
            "median_annual_monthly_swing_ft": round(float(np.median(ann_swings)), 3),
            "p90_annual_monthly_swing_ft": round(float(np.percentile(ann_swings, 90)), 3),
            "nov_mean_anom_ft": round(m_anom_ft[11], 3),
            "jun_mean_anom_ft": round(m_anom_ft[6], 3),
            "monthly_mean_anom_ft": {f"M{mo:02d}": round(m_anom_ft[mo], 3) for mo in range(1, 13)},
        }

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_version": "m10_monthly_forcing_v1",
        "pii_free": True,
        "period": {
            "steady_state": "SP 1 (1979-01 .. 2026-12 stage mean; 1979-2025 SWB mean = 1.0000)",
            "historical": "1979-01 .. 2026-12 (576 months, SP 2..577)",
            "projected": "2027-01 .. 2036-12 (120 months, SP 578..697, repeating observed 2016-01 .. 2025-12)",
            "total_stress_periods": 1 + len(months_out),
            "total_months": len(months_out),
            "total_quarters_equivalent": len(months_out) // 3,
            "substeps_per_quarter": 3,
            "sp_index_min": months_out[0]["sp_index"],
            "sp_index_max": months_out[-1]["sp_index"],
        },
        "irrigation_schedule": {
            "monthly_multipliers": {f"M{mo:02d}": irrig_list[mo - 1] for mo in range(1, 13)},
            "monthly_multipliers_list": irrig_list,
            "ss_mean_irrig_mult": round(ss_irrig_mult, 6),
            "ss_equals_transient_mean": True,
            "m9_season_boost_removed": True,
            "nwb_lat_threshold_removed": True,
        },
        "surface_water_transfers": {
            "south_park_supply_ditch_cfs_jan_dec": sp_ditch_list,
            "flat_creek_diversions_gross_cfs_jan_dec": fc_div_gross_list,
            "flat_creek_diversions_net_cfs_jan_dec": fc_div_net_list,
            "flat_creek_return_fraction": float(sw_transfers["flat_creek_diversions"]["return_fraction"]),
            "jackson_thaw_wells_cfs_jan_dec": thaw_wells_list,
            "jackson_thaw_wells_annual_mean_cfs": round(float(np.mean(thaw_wells_list)), 4),
            "jackson_thaw_wells_cells": sw_transfers["jackson_winter_thaw_wells"]["wel_cells"],
        },
        "swb_3band_model": swb_meta,
        "stage_swing_audit": stage_swing_audit,
        "gauges": {g: site_meta.get(g, {"site_no": g, "station_nm": PRIMARY_GAUGES[g]}) for g in PRIMARY_GAUGES},
        "helper_gauges": {g: site_meta.get(g, {"site_no": g, "station_nm": HELPER_GAUGES[g]}) for g in HELPER_GAUGES},
        "snotel_stations": SNOTEL_STATIONS,
        "infill_diagnostics": infill_diag,
        "rating_curves": rating_curves,
        "steady_state_means": {
            "sp_index": 1,
            "period": "1979-01 .. 2025-12 (SWB) / 1979-01 .. 2026-12 (stage)",
            "q_cfs": {g: round(steady_q[g], 2) for g in PRIMARY_GAUGES},
            "stage_ft": {g: round(steady_stage_ft[g], 4) for g in PRIMARY_GAUGES},
            "dH_m": {g: 0.0 for g in PRIMARY_GAUGES},
            "swb_weight_valley": 1.0,
            "swb_weight_foothill": 1.0,
            "swb_weight_mountain": 1.0,
            "rch_mult": 1.0,
            "mfr_melt_mult": 1.0,
            "irrig_mult": round(ss_irrig_mult, 6),
            "swb_weight_valley_by_month": _monthly_mean("swb_weight_valley"),
            "swb_weight_foothill_by_month": _monthly_mean("swb_weight_foothill"),
            "swb_weight_mountain_by_month": _monthly_mean("swb_weight_mountain"),
            "rch_mult_by_month": _monthly_mean("rch_mult"),
            "mfr_melt_mult_by_month": _monthly_mean("mfr_melt_mult"),
            "irrig_mult_by_month": {f"M{mo:02d}": irrig_list[mo - 1] for mo in range(1, 13)},
        },
        "local_cache_input_sha256": input_hashes,
        "months": months_out,
    }


def validate_monthly_output(data: dict[str, Any]) -> None:
    months = data["months"]
    assert data["period"]["total_stress_periods"] == 697
    assert len(months) == 696
    assert months[0]["sp_index"] == 2 and months[-1]["sp_index"] == 697
    assert sum(1 for m in months if not m["is_projected"]) == 576
    assert sum(1 for m in months if m["is_projected"]) == 120

    def _check_finite(obj: Any, path: str = "") -> None:
        if obj is None:
            raise ValueError(f"None found at {path}")
        if isinstance(obj, float) and not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj} at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _check_finite(v, f"{path}[{idx}]")

    _check_finite(months, "months")
    _check_finite(data["rating_curves"], "rating_curves")
    _check_finite(data["steady_state_means"], "steady_state_means")
    _check_finite(data["swb_3band_model"], "swb_3band_model")

    # Strict 1979-2025 day-weighted mass conservation checks
    norm = [m for m in months if (not m["is_projected"]) and int(m["year"]) <= NORM_END_YEAR]
    w_norm = float(sum(m["ndays"] for m in norm))
    for key in ("swb_weight_valley", "swb_weight_foothill", "swb_weight_mountain", "rch_mult", "mfr_melt_mult"):
        wm = float(sum(m[key] * m["ndays"] for m in norm) / w_norm)
        assert abs(wm - 1.0) < 0.002, f"{key} 1979-2025 weighted mean {wm:.5f} != 1.0"

    # Strict SS == transient irrigation schedule parity
    ss_irr = float(data["irrigation_schedule"]["ss_mean_irrig_mult"])
    tr_irr = float(np.mean([m["irrig_mult"] for m in norm]))
    assert abs(tr_irr - ss_irr) < 1e-4, f"Transient irrig_mult mean {tr_irr} != SS {ss_irr}"

    # Stage anomaly zero-mean check across 1979-2026
    hist = [m for m in months if not m["is_projected"]]
    w_hist = float(sum(m["ndays"] for m in hist))
    for g in PRIMARY_GAUGES:
        st_m = float(sum(m["stage_anom_m"][g] * m["ndays"] for m in hist) / w_hist)
        assert abs(st_m) < 0.002, f"stage_anom_m weighted mean for {g} is {st_m} != 0.0"

    # Physical sanity on PRISM-bias-corrected valley percolation (should be ~70-180 mm/yr, NOT M9's 283-451 mm/yr!)
    vb = data["swb_3band_model"]["bands"]["valley"]
    assert 60.0 <= vb["annual_1979_2025_perc_mm"] <= 200.0, f"Valley SWB perc out of physical bounds: {vb}"
    assert vb["annual_1979_2025_aet_mm"] >= 250.0, f"Valley SWB AET unrealistically low: {vb}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build M10 mass-conserving monthly forcing (697 SPs, 1979-2036).")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR_DEFAULT)
    parser.add_argument("--prism-npz", type=Path, default=PRISM_NPZ_DEFAULT)
    parser.add_argument("--priors-sw-json", type=Path, default=PRIORS_SW_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    args = parser.parse_args()

    input_hashes: dict[str, str] = {}
    for p in sorted(args.raw_dir.iterdir()):
        if p.is_file():
            input_hashes[f"raw/{p.name}"] = sha256_file(p)
    input_hashes[f"prism_800m/{args.prism_npz.name}"] = sha256_file(args.prism_npz)
    input_hashes[f"m10_science_priors/{args.priors_sw_json.name}"] = sha256_file(args.priors_sw_json)

    sw_transfers = json.loads(args.priors_sw_json.read_text(encoding="utf-8"))
    site_meta = load_nwis_site_metadata(args.raw_dir)
    raw_dv = load_all_nwis_dv(args.raw_dir)
    daily_q, infill_diag = infill_daily_discharge(raw_dv)
    rating_curves, daily_stage_ft = load_all_rating_curves(args.raw_dir, daily_q)
    snotel_daily = load_snotel_daily(args.raw_dir, raw_dv)
    swb_daily, swb_meta = build_prism_corrected_3band_swb_daily(args.raw_dir, args.prism_npz, snotel_daily)

    payload = build_monthly_forcing(
        site_meta=site_meta,
        daily_q=daily_q,
        daily_stage_ft=daily_stage_ft,
        rating_curves=rating_curves,
        infill_diag=infill_diag,
        snotel_daily=snotel_daily,
        swb_daily=swb_daily,
        swb_meta=swb_meta,
        sw_transfers=sw_transfers,
        input_hashes=input_hashes,
    )
    validate_monthly_output(payload)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)

    print(f"[DONE] Wrote {args.out_json} ({args.out_json.stat().st_size / 1024:.1f} KiB)")
    print(f"[OK] Stress periods: {payload['period']['total_stress_periods']} (1 SS + {payload['period']['total_months']} months)")
    print("[OK] 3-Band PRISM-Corrected SWB Summary (1979-2025):")
    for bname, bm in payload["swb_3band_model"]["bands"].items():
        print(
            f"  {bname:9s}: PPT={bm['annual_1979_2025_ppt_mm']:.1f} mm/yr (bias={bm['bias_factor_overall']:.3f}) | "
            f"AET={bm['annual_1979_2025_aet_mm']:.1f} mm/yr | PERC={bm['annual_1979_2025_perc_mm']:.1f} mm/yr "
            f"({100.0 * bm['perc_over_ppt_frac']:.1f}%)"
        )
    print("[OK] Monthly valley SWB weights:", payload["steady_state_means"]["swb_weight_valley_by_month"])
    print("[OK] Monthly foothill SWB weights:", payload["steady_state_means"]["swb_weight_foothill_by_month"])
    print("[OK] Monthly mountain SWB weights:", payload["steady_state_means"]["swb_weight_mountain_by_month"])
    print(f"[OK] Mass-conserving irrig_mult: SS={payload['irrigation_schedule']['ss_mean_irrig_mult']:.4f}")


if __name__ == "__main__":
    main()
