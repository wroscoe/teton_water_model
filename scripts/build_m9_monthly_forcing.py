#!/home/dev/.venv/bin/python
"""Build M9 monthly hydroclimatic forcing (1 SS + 696 months = 697 stress periods,
1979-01 .. 2036-12) strictly from local cached raw data (zero network calls).

Read-only local inputs:
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/nwis_sites_expanded.rdb
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/nwis_dv_*.rdb (12 gauges)
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/ogc_rating_*.json (6 primary gauges)
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/awdb_snotel_daily.json (4 SNOTEL stations)
  - /hd2/cache/powjh-water-map/mf6/forcing/raw/openmeteo_jac_daily.json (JAC daily)
  - /hd2/cache/powjh-water-map/mf6/forcing/prism_800m/prism_normals_cropped.npz (800 m PRISM)

Output:
  - /hd2/cache/powjh-water-map/m9_runs/forcing/forcing_monthly_1979_2036.json

Key M9 Physics Upgrades (m9_architecture_plan.md Section 2.1.5):
  1. Monthly rated river stages: Apply the 6 USGS continuous paired 00060+00065
     power-law rating curves to daily infilled NWIS discharges and aggregate
     monthly (preserving true winter-to-June stage swings & November low-flow
     anomalies).
  2. Daily 10-day moving-average >40.0 F (4.444 C) valley-floor snowmelt gate
     (WB-04): Reconstruct daily valley-floor Tmax (elev <= 2,050 m) by pairing
     Open-Meteo ERA5 daily JAC temperatures with PRISM 800 m valley-floor
     Tmax/Tmean diurnal offsets and low-elevation SNOTEL (Base Camp + Granite
     Creek) snowpack context. Release valley-floor snowmelt (DDF = 4.5 mm/C/d)
     strictly when the 10-day trailing moving average reaches >= 40.0 F.
  3. Monthly flood-irrigation schedule:
     [0, 0, 0, 0, 0.55, 1.50, 1.40, 0.85, 0.30, 0, 0, 0] (Jan..Dec),
     paired with 1.65x northern West Bank factor (lat >= 43.535) metadata.

Zero PII, zero emojis, zero network calls, zero mutation of /mf6/forcing/*.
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
OUT_JSON_DEFAULT = Path("/hd2/cache/powjh-water-map/m9_runs/forcing/forcing_monthly_1979_2036.json")

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
IN_TO_MM = 25.4

START_YEAR = 1979
HIST_END_YEAR = 2026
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

# Valley-floor reference points (elev <= 2,050 m) for PRISM 800 m Tmax/Tmean diurnal offset
VALLEY_FLOOR_PRISM_PTS: list[tuple[str, float, float]] = [
    ("Wilson_WestBank", -110.870, 43.500),
    ("Jackson_Floor", -110.760, 43.480),
    ("JAC_Airport", -110.737, 43.603),
    ("South_Park", -110.780, 43.420),
]

# Monthly flood-irrigation schedule (m9_architecture_plan.md Section 2.1.5)
IRRIG_MULT_BY_MONTH: dict[int, float] = {
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.55,
    6: 1.50,
    7: 1.40,
    8: 0.85,
    9: 0.30,
    10: 0.0,
    11: 0.0,
    12: 0.0,
}

VALLEY_THAW_THRESHOLD_F = 40.0
VALLEY_THAW_THRESHOLD_C = (VALLEY_THAW_THRESHOLD_F - 32.0) * 5.0 / 9.0
VALLEY_THAW_DDF_MM_C_DAY = 4.5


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
    """Mirror fetch_mf6_forcing.py physically coupled infill and extend Dec 8..31 2026
    via 1979-2025 day-of-year climatological median anchored smoothly to Dec 1..7 2026."""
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

    # Extend Dec 8..31, 2026 cleanly using 1979-2025 DOY median scaled by Dec 1..7 2026 ratio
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

    # Evaluate daily rated stage across full 1979-2026 series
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
# 3. Cached SNOTEL + Open-Meteo + PRISM Valley-Floor >40 F Snowmelt Gate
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
    raw_low = _combine(low_cols)

    # Backfill pre-1980-09-30 via Buffalo Fork + Cache Creek runoff regression (exact fetch_mf6_forcing method)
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
        # Extend Dec 8..31 2026 cleanly from Dec 7 value + climatological Dec SWE accumulation rate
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
    out["tavg_f"] = tavg_df.mean(axis=1).interpolate(method="time").bfill().ffill()
    out["low_tavg_f"] = tavg_df[low_cols].mean(axis=1).interpolate(method="time").bfill().ffill()

    dw = (-out["wteq_in"].diff().fillna(0.0)).clip(lower=0.0, upper=4.0)
    dw_low = (-out["low_wteq_in"].diff().fillna(0.0)).clip(lower=0.0, upper=4.0)
    out["snotel_melt_mm"] = dw * IN_TO_MM
    out["snotel_low_elev_melt_mm"] = dw_low * IN_TO_MM
    return out


def build_valley_floor_snowmelt_daily(
    raw_dir: Path,
    prism_npz: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct daily valley-floor Tmax/Tmean and snowpack (elev <= 2,050 m)
    with a strict 10-day moving-average >= 40.0 F (4.444 C) melt gate (WB-04)."""
    merged = json.loads((raw_dir / "openmeteo_jac_daily.json").read_text(encoding="utf-8"))
    raw_idx = pd.to_datetime(merged["time"])
    df = pd.DataFrame(
        {
            "precip_mm": pd.to_numeric(pd.Series(merged["precipitation_sum"]), errors="coerce").to_numpy(),
            "snowfall_cm": pd.to_numeric(pd.Series(merged["snowfall_sum"]), errors="coerce").to_numpy(),
            "temp_c": pd.to_numeric(pd.Series(merged["temperature_2m_mean"]), errors="coerce").to_numpy(),
        },
        index=raw_idx,
    ).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Extend Dec 2..31, 2026 cleanly using 1979-2025 DOY climatology (avoids 1-day Dec scaling artifacts)
    full_idx = pd.date_range(DV_START_DATE, HIST_FULL_END_DATE, freq="D")
    last_om_dt = df.index.max()
    hist_sub = df.loc["1979-01-01":"2025-12-31"]
    doy_p = hist_sub["precip_mm"].groupby(hist_sub.index.day_of_year).mean()
    doy_s = hist_sub["snowfall_cm"].groupby(hist_sub.index.day_of_year).mean()
    doy_t = hist_sub["temp_c"].groupby(hist_sub.index.day_of_year).median()

    df = df.reindex(full_idx)
    tail_mask = df.index > last_om_dt
    df.loc[tail_mask, "precip_mm"] = [float(doy_p.loc[d.day_of_year]) for d in df.index[tail_mask]]
    df.loc[tail_mask, "snowfall_cm"] = [float(doy_s.loc[d.day_of_year]) for d in df.index[tail_mask]]
    df.loc[tail_mask, "temp_c"] = [float(doy_t.loc[d.day_of_year]) for d in df.index[tail_mask]]

    df["precip_mm"] = df["precip_mm"].fillna(0.0).clip(lower=0.0)
    df["snowfall_cm"] = df["snowfall_cm"].fillna(0.0).clip(lower=0.0)
    df["temp_c"] = df["temp_c"].interpolate(method="time").bfill().ffill()

    # Calibrate valley-floor Tmax & Tmean diurnal/elevation offsets from PRISM 800 m normals
    with np.load(prism_npz) as pr:
        tr = pr["transform_6"]  # [dx, 0, x0, 0, dy, y0]
        tmax_stack = []
        tmean_stack = []
        for _, lon, lat in VALLEY_FLOOR_PRISM_PTS:
            col = int(round((lon - float(tr[2])) / float(tr[0])))
            row = int(round((lat - float(tr[5])) / float(tr[4])))
            tmax_stack.append(np.array(pr["tmax"][:, row, col], dtype=float))
            tmean_stack.append(np.array(pr["tmean"][:, row, col], dtype=float))
    prism_tmax_m = np.mean(tmax_stack, axis=0)    # 12 monthly normals (C)
    prism_tmean_m = np.mean(tmean_stack, axis=0)  # 12 monthly normals (C)
    om_m_c = df.loc["1979-01-01":"2025-12-31"].groupby(df.loc["1979-01-01":"2025-12-31"].index.month)["temp_c"].mean().to_numpy()

    m_doy = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
    m_doy_ext = np.concatenate([[m_doy[-1] - 365.0], m_doy, [m_doy[0] + 365.0]])
    doy = df.index.day_of_year.to_numpy(dtype=float)

    tmax_off = prism_tmax_m - om_m_c
    tmean_off = prism_tmean_m - om_m_c
    tmax_off_d = np.interp(doy, m_doy_ext, np.concatenate([[tmax_off[-1]], tmax_off, [tmax_off[0]]]))
    tmean_off_d = np.interp(doy, m_doy_ext, np.concatenate([[tmean_off[-1]], tmean_off, [tmean_off[0]]]))

    tmean_val_c = df["temp_c"].to_numpy(dtype=float) + tmean_off_d
    tmax_val_c = df["temp_c"].to_numpy(dtype=float) + tmax_off_d
    tmax_val_f = tmax_val_c * 9.0 / 5.0 + 32.0
    tmax10_f = pd.Series(tmax_val_f, index=df.index).rolling(10, min_periods=1).mean().to_numpy(dtype=float)

    # Snowpack accumulation & strict >= 40.0 F 10-day moving average melt release (DDF = 4.5 mm/C/d)
    precip_arr = df["precip_mm"].to_numpy(dtype=float)
    snow_cm_arr = df["snowfall_cm"].to_numpy(dtype=float)
    snow_swe = np.minimum(precip_arr, snow_cm_arr * (10.0 / 7.0))
    snow_swe = np.where(tmean_val_c <= 0.0, precip_arr, snow_swe)
    rain_mm = np.maximum(0.0, precip_arr - snow_swe)

    swe = 80.0  # Typical Jan 1 valley-floor snowpack (~80 mm SWE)
    valley_melt = np.zeros(len(df), dtype=float)
    valley_swe = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        swe += snow_swe[i]
        if tmax10_f[i] >= VALLEY_THAW_THRESHOLD_F and swe > 0.0:
            # Effective above-freezing melt driver driven by daytime valley warmth
            eff_t_c = max(tmean_val_c[i], 0.35 * max(tmax_val_c[i], 0.0))
            melt = min(swe, VALLEY_THAW_DDF_MM_C_DAY * max(eff_t_c, 0.5))
            swe -= melt
            valley_melt[i] = melt
        valley_swe[i] = swe

    df["tmean_valley_c"] = tmean_val_c
    df["tmax_valley_f"] = tmax_val_f
    df["tmax10_valley_f"] = tmax10_f
    df["rain_mm"] = rain_mm
    df["valley_thaw_melt_mm"] = valley_melt
    df["valley_swe_mm"] = valley_swe
    # Thawed valley liquid water reaching soil/vadose zone
    df["valley_thaw_rch_mm"] = valley_melt + np.where(tmax10_f >= VALLEY_THAW_THRESHOLD_F, rain_mm, 0.0)
    df["is_thaw_gate_open"] = (tmax10_f >= VALLEY_THAW_THRESHOLD_F).astype(int)

    model_meta = {
        "threshold_f": VALLEY_THAW_THRESHOLD_F,
        "threshold_c": round(VALLEY_THAW_THRESHOLD_C, 4),
        "ddf_mm_per_c_day": VALLEY_THAW_DDF_MM_C_DAY,
        "moving_average_days": 10,
        "elevation_zone": "valley_floor (elev <= 2,050 m)",
        "prism_reference_points": [name for name, _, _ in VALLEY_FLOOR_PRISM_PTS],
        "prism_valley_tmax_monthly_f": [round(float(c * 9.0 / 5.0 + 32.0), 2) for c in prism_tmax_m],
        "prism_valley_tmean_monthly_f": [round(float(c * 9.0 / 5.0 + 32.0), 2) for c in prism_tmean_m],
        "vadose_lag_formula_months": "tau_vad(r,c) = clip(d_vad_m / 10.0, 0.05, 1.5)",
        "note": (
            "Pairs cached Open-Meteo ERA5 daily JAC temperatures with PRISM 800 m valley-floor Tmax "
            "diurnal offsets (matching Jackson/Wilson daily max air temperature) so the 10-day moving "
            "average crosses 40.0 F in late March/April (e.g. 1998-03-18 and 2002-03-26) prior to "
            "high-mountain river runoff."
        ),
    }
    return df, model_meta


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
    valley_daily: pd.DataFrame,
    valley_model_meta: dict[str, Any],
    input_hashes: dict[str, str],
) -> dict[str, Any]:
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
            vl_sl = valley_daily.loc[s0:s1]

            assert len(q_sl) == ndays and len(sn_sl) == ndays and len(vl_sl) == ndays

            q_dict = {g: float(q_sl[g].mean()) for g in PRIMARY_GAUGES}
            stage_dict = {g: float(st_sl[g].mean()) for g in PRIMARY_GAUGES}

            valley_thaw_melt_mm = float(vl_sl["valley_thaw_melt_mm"].sum())
            valley_thaw_rch_mm = float(vl_sl["valley_thaw_rch_mm"].sum())
            valley_rain_mm = float(vl_sl["rain_mm"].sum())
            valley_swe_max_mm = float(vl_sl["valley_swe_mm"].max())
            valley_swe_end_mm = float(vl_sl["valley_swe_mm"].iloc[-1])
            jac_precip_mm = float(vl_sl["precip_mm"].sum())
            jac_tmean_c = float(vl_sl["temp_c"].mean())
            valley_tmax_mean_f = float(vl_sl["tmax_valley_f"].mean())
            valley_tmax10_max_f = float(vl_sl["tmax10_valley_f"].max())
            days_ge_40f = int(vl_sl["is_thaw_gate_open"].sum())

            snotel_melt_mm = float(sn_sl["snotel_melt_mm"].sum())
            snotel_low_melt_mm = float(sn_sl["snotel_low_elev_melt_mm"].sum())
            snotel_m_max_swe = float(sn_sl["wteq_in"].max())

            # Un-smeared monthly water input (m9-flow applies spatially varying DTW vadose lag)
            # Combine 50% valley-floor thawed liquid recharge + 50% mountain SNOTEL melt (rate mm/day)
            raw_rch_rate_mm_d = (0.50 * valley_thaw_rch_mm + 0.50 * snotel_melt_mm) / float(ndays)
            valley_rate_mm_d = valley_thaw_rch_mm / float(ndays)
            mfr_rate_mm_d = snotel_melt_mm / float(ndays)

            hist_rows.append({
                "year": yr,
                "month": mo,
                "quarter": (mo - 1) // 3 + 1,
                "month_in_quarter": (mo - 1) % 3 + 1,
                "start_date": s0,
                "end_date": s1,
                "ndays": ndays,
                "year_mid": year_mid,
                "q_cfs_raw": q_dict,
                "stage_ft_raw": stage_dict,
                "raw_rch_rate_mm_d": raw_rch_rate_mm_d,
                "valley_rate_mm_d": valley_rate_mm_d,
                "mfr_rate_mm_d": mfr_rate_mm_d,
                "valley_thaw_melt_mm": valley_thaw_melt_mm,
                "valley_thaw_rch_mm": valley_thaw_rch_mm,
                "valley_rain_mm": valley_rain_mm,
                "valley_swe_max_mm": valley_swe_max_mm,
                "valley_swe_end_mm": valley_swe_end_mm,
                "valley_tmax_mean_f": valley_tmax_mean_f,
                "valley_tmax10_max_f": valley_tmax10_max_f,
                "days_tmax10_ge_40f": days_ge_40f,
                "snotel_melt_mm": snotel_melt_mm,
                "snotel_low_elev_melt_mm": snotel_low_melt_mm,
                "snotel_peak_swe_in": annual_peak_swe[yr],
                "snotel_m_max_swe_in": snotel_m_max_swe,
                "jac_precip_mm": jac_precip_mm,
                "jac_tmean_c": jac_tmean_c,
                "irrig_mult": IRRIG_MULT_BY_MONTH[mo],
            })

    assert len(hist_rows) == 576, f"Expected 576 historical months, got {len(hist_rows)}"

    # Day-weighted long-term 1979-2026 means for exact steady-state consistency
    ndays_hist = np.array([r["ndays"] for r in hist_rows], dtype=float)
    tot_days = float(np.sum(ndays_hist))

    steady_q = {
        g: float(np.sum([r["q_cfs_raw"][g] * r["ndays"] for r in hist_rows]) / tot_days)
        for g in PRIMARY_GAUGES
    }
    steady_stage_ft = {
        g: float(np.sum([r["stage_ft_raw"][g] * r["ndays"] for r in hist_rows]) / tot_days)
        for g in PRIMARY_GAUGES
    }

    mean_rch_rate = float(np.sum([r["raw_rch_rate_mm_d"] * r["ndays"] for r in hist_rows]) / tot_days)
    mean_val_rate = float(np.sum([r["valley_rate_mm_d"] * r["ndays"] for r in hist_rows]) / tot_days)
    mean_mfr_rate = float(np.sum([r["mfr_rate_mm_d"] * r["ndays"] for r in hist_rows]) / tot_days)

    months_out: list[dict[str, Any]] = []
    hist_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    sp_index = 2  # SP 1 is steady state; SP 2..697 are 696 monthly transient stress periods

    for r in hist_rows:
        rch_mult = r["raw_rch_rate_mm_d"] / max(mean_rch_rate, 1e-12)
        val_mult = r["valley_rate_mm_d"] / max(mean_val_rate, 1e-12)
        mfr_mult = r["mfr_rate_mm_d"] / max(mean_mfr_rate, 1e-12)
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
            "rch_mult": round(rch_mult, 4),
            "valley_thaw_mult": round(val_mult, 4),
            "mfr_melt_mult": round(mfr_mult, 4),
            "irrig_mult": r["irrig_mult"],
            "valley_thaw_melt_mm": round(r["valley_thaw_melt_mm"], 2),
            "valley_thaw_rch_mm": round(r["valley_thaw_rch_mm"], 2),
            "valley_thaw_rch_m_d": round(r["valley_thaw_rch_mm"] / 1000.0 / float(r["ndays"]), 6),
            "valley_rain_mm": round(r["valley_rain_mm"], 2),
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

    # Append 120 projected months (2027-01 .. 2036-12) repeating observed 2016-01 .. 2025-12
    offset = PROJ_START_YEAR - PROJ_SOURCE_START_YEAR  # 11 years
    for yr in range(PROJ_START_YEAR, PROJ_END_YEAR + 1):
        src_yr = yr - offset
        for mo in range(1, 13):
            d0, d1, ndays, year_mid = month_bounds(yr, mo)
            src = hist_lookup[(src_yr, mo)]
            # Recompute daily rate if leap-year Feb length differs (28 vs 29)
            scale_days = float(ndays) / float(src["ndays"])
            months_out.append({
                "sp_index": sp_index,
                "year": yr,
                "month": mo,
                "quarter": (mo - 1) // 3 + 1,
                "month_in_quarter": (mo - 1) % 3 + 1,
                "start_date": d0.isoformat(),
                "end_date": d1.isoformat(),
                "ndays": ndays,
                "year_mid": year_mid,
                "is_projected": True,
                "projected_from_year": src_yr,
                "q_cfs": dict(src["q_cfs"]),
                "stage_ft": dict(src["stage_ft"]),
                "stage_anom_m": dict(src["stage_anom_m"]),
                "rch_mult": src["rch_mult"],
                "valley_thaw_mult": src["valley_thaw_mult"],
                "mfr_melt_mult": src["mfr_melt_mult"],
                "irrig_mult": IRRIG_MULT_BY_MONTH[mo],
                "valley_thaw_melt_mm": round(src["valley_thaw_melt_mm"] * scale_days, 2),
                "valley_thaw_rch_mm": round(src["valley_thaw_rch_mm"] * scale_days, 2),
                "valley_thaw_rch_m_d": src["valley_thaw_rch_m_d"],
                "valley_rain_mm": round(src["valley_rain_mm"] * scale_days, 2),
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

    # Climatological summaries by month (1979-2026)
    hist_months = [m for m in months_out if not m["is_projected"]]
    rch_by_m = {
        f"M{mo:02d}": round(float(np.mean([m["rch_mult"] for m in hist_months if m["month"] == mo])), 4)
        for mo in range(1, 13)
    }
    val_thaw_by_m = {
        f"M{mo:02d}": round(float(np.mean([m["valley_thaw_rch_mm"] for m in hist_months if m["month"] == mo])), 2)
        for mo in range(1, 13)
    }
    val_mult_by_m = {
        f"M{mo:02d}": round(float(np.mean([m["valley_thaw_mult"] for m in hist_months if m["month"] == mo])), 4)
        for mo in range(1, 13)
    }
    mfr_mult_by_m = {
        f"M{mo:02d}": round(float(np.mean([m["mfr_melt_mult"] for m in hist_months if m["month"] == mo])), 4)
        for mo in range(1, 13)
    }
    stage_swing_audit: dict[str, Any] = {}
    for g in PRIMARY_GAUGES:
        m_anom_ft = {
            mo: float(np.mean([m["stage_anom_m"][g] * M_TO_FT for m in hist_months if m["month"] == mo]))
            for mo in range(1, 13)
        }
        # Annual peak-month minus winter-min-month swing across 1979-2026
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

    # Audit 1998 & 2002 WB-04 snowmelt pulse
    snowmelt_audit: dict[str, Any] = {}
    for yr in (1998, 2002):
        sub_d = valley_daily.loc[f"{yr}-02-01":f"{yr}-06-01"]
        first_40 = sub_d[sub_d["tmax10_valley_f"] >= VALLEY_THAW_THRESHOLD_F].index.min()
        m_map = {m["month"]: m for m in hist_months if m["year"] == yr}
        snowmelt_audit[str(yr)] = {
            "first_day_10d_ma_ge_40f": str(first_40.date()) if pd.notna(first_40) else None,
            "mar_valley_thaw_melt_mm": m_map[3]["valley_thaw_melt_mm"],
            "apr_valley_thaw_melt_mm": m_map[4]["valley_thaw_melt_mm"],
            "may_valley_thaw_melt_mm": m_map[5]["valley_thaw_melt_mm"],
            "mar_apr_valley_thaw_rch_mm": round(m_map[3]["valley_thaw_rch_mm"] + m_map[4]["valley_thaw_rch_mm"], 2),
            "mar_days_ge_40f": m_map[3]["days_tmax10_ge_40f"],
            "apr_days_ge_40f": m_map[4]["days_tmax10_ge_40f"],
            "mar_snotel_melt_mm": m_map[3]["snotel_melt_mm"],
            "apr_snotel_melt_mm": m_map[4]["snotel_melt_mm"],
            "may_snotel_melt_mm": m_map[5]["snotel_melt_mm"],
            "jun_snotel_melt_mm": m_map[6]["snotel_melt_mm"],
        }

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_version": "m9_monthly_forcing_v1",
        "pii_free": True,
        "period": {
            "steady_state": "SP 1 (1979-01 .. 2026-12 day-weighted long-term mean)",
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
            "monthly_multipliers": {f"M{mo:02d}": IRRIG_MULT_BY_MONTH[mo] for mo in range(1, 13)},
            "monthly_multipliers_list": [IRRIG_MULT_BY_MONTH[mo] for mo in range(1, 13)],
            "northern_west_bank_irrig_factor": 1.65,
            "northern_west_bank_lat_min": 43.535,
            "annual_mean_multiplier": round(float(np.mean(list(IRRIG_MULT_BY_MONTH.values()))), 4),
        },
        "valley_thaw_model": valley_model_meta,
        "snowmelt_1998_2002_audit": snowmelt_audit,
        "stage_swing_audit": stage_swing_audit,
        "gauges": {g: site_meta.get(g, {"site_no": g, "station_nm": PRIMARY_GAUGES[g]}) for g in PRIMARY_GAUGES},
        "helper_gauges": {g: site_meta.get(g, {"site_no": g, "station_nm": HELPER_GAUGES[g]}) for g in HELPER_GAUGES},
        "snotel_stations": SNOTEL_STATIONS,
        "infill_diagnostics": infill_diag,
        "rating_curves": rating_curves,
        "steady_state_means": {
            "sp_index": 1,
            "period": "1979-01 .. 2026-12",
            "q_cfs": {g: round(steady_q[g], 2) for g in PRIMARY_GAUGES},
            "stage_ft": {g: round(steady_stage_ft[g], 4) for g in PRIMARY_GAUGES},
            "dH_m": {g: 0.0 for g in PRIMARY_GAUGES},
            "rch_mult": 1.0,
            "valley_thaw_mult": 1.0,
            "mfr_melt_mult": 1.0,
            "rch_mult_by_month": rch_by_m,
            "valley_thaw_rch_mm_by_month": val_thaw_by_m,
            "valley_thaw_mult_by_month": val_mult_by_m,
            "mfr_melt_mult_by_month": mfr_mult_by_m,
            "irrig_mult_by_month": {f"M{mo:02d}": IRRIG_MULT_BY_MONTH[mo] for mo in range(1, 13)},
        },
        "local_cache_input_sha256": input_hashes,
        "months": months_out,
    }


def validate_monthly_output(data: dict[str, Any]) -> None:
    months = data["months"]
    assert data["period"]["total_stress_periods"] == 697
    assert len(months) == 696, f"Expected 696 months, got {len(months)}"
    assert months[0]["sp_index"] == 2 and months[-1]["sp_index"] == 697
    assert months[0]["year"] == 1979 and months[0]["month"] == 1
    assert months[-1]["year"] == 2036 and months[-1]["month"] == 12
    assert sum(1 for m in months if not m["is_projected"]) == 576
    assert sum(1 for m in months if m["is_projected"]) == 120

    def _check_finite(obj: Any, path: str = "") -> None:
        if obj is None:
            raise ValueError(f"None found at {path}")
        if isinstance(obj, float):
            if not math.isfinite(obj):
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
    _check_finite(data["stage_swing_audit"], "stage_swing_audit")

    # Verify day-weighted means across 576 historical months == 1.0 (rch) and 0.0 (stage_anom)
    hist = [m for m in months if not m["is_projected"]]
    w = np.array([m["ndays"] for m in hist], dtype=float)
    w_sum = float(np.sum(w))
    rch_mean = float(np.sum([m["rch_mult"] * m["ndays"] for m in hist]) / w_sum)
    val_mean = float(np.sum([m["valley_thaw_mult"] * m["ndays"] for m in hist]) / w_sum)
    mfr_mean = float(np.sum([m["mfr_melt_mult"] * m["ndays"] for m in hist]) / w_sum)
    assert abs(rch_mean - 1.0) < 0.002, f"rch_mult weighted mean {rch_mean} != 1.0"
    assert abs(val_mean - 1.0) < 0.002, f"valley_thaw_mult weighted mean {val_mean} != 1.0"
    assert abs(mfr_mean - 1.0) < 0.002, f"mfr_melt_mult weighted mean {mfr_mean} != 1.0"
    for g in PRIMARY_GAUGES:
        st_mean = float(np.sum([m["stage_anom_m"][g] * m["ndays"] for m in hist]) / w_sum)
        assert abs(st_mean) < 0.002, f"stage_anom_m weighted mean for {g} is {st_mean} != 0.0"

    # Verify WB-04 >40 F snowmelt pulse is strongly present in Mar/Apr 1998 and 2002
    sm = data["snowmelt_1998_2002_audit"]
    for yr in ("1998", "2002"):
        assert sm[yr]["mar_valley_thaw_melt_mm"] > 40.0, f"Weak Mar {yr} snowmelt: {sm[yr]}"
        assert sm[yr]["apr_valley_thaw_melt_mm"] > 120.0, f"Weak Apr {yr} snowmelt: {sm[yr]}"
        assert sm[yr]["mar_valley_thaw_melt_mm"] + sm[yr]["apr_valley_thaw_melt_mm"] > 250.0
        assert sm[yr]["may_valley_thaw_melt_mm"] < 25.0, f"Expected valley snowpack mostly depleted by May {yr}: {sm[yr]}"

    # Verify stage swings on Snake @ Moose (13013650) & Snake blw Flat (13018750)
    sw_moose = data["stage_swing_audit"]["13013650"]["median_annual_monthly_swing_ft"]
    sw_blwflat = data["stage_swing_audit"]["13018750"]["median_annual_monthly_swing_ft"]
    assert 3.0 <= sw_moose <= 5.5, f"Unexpected Moose monthly swing: {sw_moose} ft"
    assert 4.2 <= sw_blwflat <= 7.0, f"Unexpected Snake blw Flat monthly swing: {sw_blwflat} ft"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build M9 monthly hydroclimatic forcing (697 SPs, 1979-2036).")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR_DEFAULT)
    parser.add_argument("--prism-npz", type=Path, default=PRISM_NPZ_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    args = parser.parse_args()

    # Record SHA-256 of cached raw inputs (strictly read-only)
    input_hashes: dict[str, str] = {}
    for p in sorted(args.raw_dir.iterdir()):
        if p.is_file():
            input_hashes[f"raw/{p.name}"] = sha256_file(p)
    input_hashes[f"prism_800m/{args.prism_npz.name}"] = sha256_file(args.prism_npz)

    site_meta = load_nwis_site_metadata(args.raw_dir)
    raw_dv = load_all_nwis_dv(args.raw_dir)
    daily_q, infill_diag = infill_daily_discharge(raw_dv)
    rating_curves, daily_stage_ft = load_all_rating_curves(args.raw_dir, daily_q)
    snotel_daily = load_snotel_daily(args.raw_dir, raw_dv)
    valley_daily, valley_model_meta = build_valley_floor_snowmelt_daily(args.raw_dir, args.prism_npz)

    payload = build_monthly_forcing(
        site_meta=site_meta,
        daily_q=daily_q,
        daily_stage_ft=daily_stage_ft,
        rating_curves=rating_curves,
        infill_diag=infill_diag,
        snotel_daily=snotel_daily,
        valley_daily=valley_daily,
        valley_model_meta=valley_model_meta,
        input_hashes=input_hashes,
    )
    validate_monthly_output(payload)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)

    print(f"[DONE] Wrote {args.out_json} ({args.out_json.stat().st_size / 1024:.1f} KiB)")
    print(f"[OK] Stress periods: {payload['period']['total_stress_periods']} (1 SS + {payload['period']['total_months']} months)")
    print("[OK] Snowmelt >40 F audit:", json.dumps(payload["snowmelt_1998_2002_audit"], indent=2))
    print("[OK] Monthly stage swings (ft):")
    for g, sw in payload["stage_swing_audit"].items():
        print(
            f"  {g} ({sw['station_nm']}): median_annual_swing={sw['median_annual_monthly_swing_ft']:.2f} ft, "
            f"Jan/Feb->Jun={sw['mean_jan_feb_to_jun_swing_ft']:.2f} ft, "
            f"Jun={sw['jun_mean_anom_ft']:+.2f} ft, Nov={sw['nov_mean_anom_ft']:+.2f} ft"
        )


if __name__ == "__main__":
    main()
