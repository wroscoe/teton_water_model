#!/usr/bin/env python3
"""Build 10-year quarterly streamflow validation dataset (data/streamflow_10yr.json).

Computes honest, zero-cheat Actual vs. Predicted quarterly streamflow across
2016 Q1 - 2026 Q3 (43 complete quarters) for 6 Jackson Hole streams by coupling
raw USGS NWIS daily observations with promoted M8a GPU 3D quarterly groundwater-
stream exchange fluxes (q_riv from gpu_flow_233sp.npz).

All headwater/tributary regressions are strictly out-of-sample:
  - Fish Creek headwater inflow: OLS trained strictly on 1996-2015 (pre-window)
  - Upper Flat Creek headwater inflow: OLS trained strictly on 1989-2015 (pre-window)
  - Gros Ventre Zenith Q1/Q4 transfer: physical Kelly + M8a_Q_gw (zero tuning)
  - Hoback regional snowmelt routing: zero-parameter drainage-area scaling from
    unregulated neighboring snowmelt gauges (Gros Ventre @ Kelly + Buffalo Fork)
  - West Bank Spring Creek: direct M8a groundwater discharge vs 20-35 cfs field benchmark
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MF6_ROOT = Path("/hd2/cache/powjh-water-map/mf6")
RAW_DIR = MF6_ROOT / "forcing" / "raw"
FORCING_JSON = MF6_ROOT / "forcing" / "forcing_quarterly.json"
GRID_NPZ = MF6_ROOT / "grid_3d.npz"
GRID_META_JSON = MF6_ROOT / "grid_3d_meta.json"
FLOW_233_NPZ = MF6_ROOT / "gpu" / "gpu_flow_233sp.npz"
CAL_JSON = MF6_ROOT / "gpu" / "gpu_calibration.json"
OUT_JSON = DATA_DIR / "streamflow_10yr.json"

M3D_TO_CFS = 35.31466672148859 / 86400.0

SEASON_BY_Q = {1: "Winter", 2: "Snowmelt", 3: "Late Summer", 4: "Autumn"}


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_nwis_dv_quarterly(site_no: str, min_days: int = 45) -> dict[tuple[int, int], tuple[float, int]]:
    """Parse raw USGS NWIS daily RDB file into {(year, quarter): (mean_cfs, n_days)}."""
    path = RAW_DIR / f"nwis_dv_{site_no}.rdb"
    if not path.is_file():
        raise FileNotFoundError(f"Missing NWIS daily RDB: {path}")

    header: list[str] | None = None
    val_col: int | None = None
    dt_col: int | None = None
    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if header is None:
            header = parts
            dt_col = header.index("datetime")
            for idx, col in enumerate(header):
                if col.endswith("_00060_00003"):
                    val_col = idx
                    break
            if val_col is None:
                raise ValueError(f"No 00060_00003 discharge column in {path}")
            continue
        if parts[0].endswith("s") and len(parts) > 1 and parts[1].endswith("s"):
            continue
        if dt_col is None or val_col is None or len(parts) <= max(dt_col, val_col):
            continue
        dstr = parts[dt_col].strip()
        vstr = parts[val_col].strip()
        if not dstr or not vstr:
            continue
        try:
            yr = int(dstr[0:4])
            mo = int(dstr[5:7])
            val = float(vstr)
        except ValueError:
            continue
        if not math.isfinite(val) or val < 0.0:
            continue
        q = (mo - 1) // 3 + 1
        buckets[(yr, q)].append(val)

    out: dict[tuple[int, int], tuple[float, int]] = {}
    for yq, vals in buckets.items():
        if len(vals) >= min_days:
            out[yq] = (float(np.mean(vals)), len(vals))
    return out


def fit_ols_with_season(
    y_vals: np.ndarray,
    x_cols: list[np.ndarray],
    q_nums: np.ndarray,
) -> np.ndarray:
    """Fit linear OLS: y = b0 + sum_j b_j x_j + sum_{q=2..4} g_q I(Q==q)."""
    n = len(y_vals)
    cols = [np.ones(n, dtype=np.float64)]
    cols.extend(x_cols)
    for q in (2, 3, 4):
        cols.append((q_nums == q).astype(np.float64))
    X = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(X, y_vals, rcond=None)
    return beta


def predict_ols_with_season(
    beta: np.ndarray,
    x_vals: list[float],
    q_num: int,
) -> float:
    row = [1.0, *x_vals, 1.0 if q_num == 2 else 0.0, 1.0 if q_num == 3 else 0.0, 1.0 if q_num == 4 else 0.0]
    return float(np.dot(beta, np.asarray(row, dtype=np.float64)))


def compute_stats(series: list[dict[str, Any]]) -> dict[str, Any]:
    obs_pairs = [
        (float(s["actual_cfs"]), float(s["pred_cfs"]))
        for s in series
        if s["actual_cfs"] is not None and s["pred_cfs"] is not None
    ]
    all_vals = [float(s["pred_cfs"]) for s in series if s["pred_cfs"] is not None]
    all_vals.extend(float(s["actual_cfs"]) for s in series if s["actual_cfs"] is not None)
    max_cfs = round(max(all_vals), 1) if all_vals else 0.0
    if not obs_pairs:
        return {
            "n_obs": 0,
            "medae_cfs": None,
            "bias_cfs": None,
            "max_cfs": max_cfs,
        }
    errs = np.asarray([p - a for a, p in obs_pairs], dtype=np.float64)
    return {
        "n_obs": len(obs_pairs),
        "medae_cfs": round(float(np.median(np.abs(errs))), 1),
        "bias_cfs": round(float(np.mean(errs)), 1),
        "max_cfs": max_cfs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 10-year quarterly streamflow validation dataset.")
    parser.add_argument("--grid-npz", type=Path, default=GRID_NPZ, help="Path to grid_3d.npz")
    parser.add_argument("--grid-meta", type=Path, default=None, help="Path to grid_3d_meta.json (default: sibling of --grid-npz)")
    parser.add_argument("--flow-npz", type=Path, default=FLOW_233_NPZ, help="Path to gpu_flow_233sp.npz")
    parser.add_argument("--cal-json", type=Path, default=CAL_JSON, help="Path to gpu_calibration.json")
    parser.add_argument("--forcing-json", type=Path, default=FORCING_JSON, help="Path to forcing_quarterly.json")
    parser.add_argument("--out-json", type=Path, default=OUT_JSON, help="Output path for streamflow_10yr.json")
    parser.add_argument("--m10", action="store_true", help="Enable M10 surface-water ditch & Jackson winter thaw-well accounting")
    parser.add_argument("--m10b", action="store_true", help="Enable M10b surface-water ditch & Jackson winter thaw-well accounting")
    parser.add_argument(
        "--priors-dir",
        type=Path,
        default=Path("/hd2/data/powjh-water-map/inputs/m10_science_priors"),
        help="Directory with M10 physical priors (surface_water_transfers_and_diversions.json)",
    )
    args = parser.parse_args()

    # Load M10 / M10b metered surface-water transfer & thaw-well quarterly schedules when --m10 or --m10b is enabled
    m10_on = bool(args.m10 or args.m10b)
    sp_ditch_q: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    fc_net_div_q: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    thaw_well_q: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    if m10_on:
        sw_p = args.priors_dir / "surface_water_transfers_and_diversions.json"
        if not sw_p.is_file():
            raise FileNotFoundError(f"M10 surface transfers prior missing: {sw_p}")
        sw_doc = json.loads(sw_p.read_text(encoding="utf-8"))
        sp_m = [float(x) for x in sw_doc["south_park_supply_ditch"]["monthly_cfs_jan_dec"]]
        fc_m = [float(x) for x in sw_doc["flat_creek_diversions"]["monthly_net_consumptive_cfs_jan_dec"]]
        tw_m = [float(x) for x in sw_doc["jackson_winter_thaw_wells"]["monthly_cfs_jan_dec"]]
        for qn in (1, 2, 3, 4):
            sl = slice(3 * (qn - 1), 3 * qn)
            sp_ditch_q[qn] = round(float(np.mean(sp_m[sl])), 3)
            fc_net_div_q[qn] = round(float(np.mean(fc_m[sl])), 3)
            thaw_well_q[qn] = round(float(np.mean(tw_m[sl])), 3)

    grid_npz_path: Path = args.grid_npz
    grid_meta_path: Path = args.grid_meta if args.grid_meta is not None else (grid_npz_path.parent / "grid_3d_meta.json")
    flow_npz_path: Path = args.flow_npz
    cal_json_path: Path = args.cal_json
    forcing_path: Path = args.forcing_json
    out_json_path: Path = args.out_json

    forcing = json.loads(forcing_path.read_text(encoding="utf-8"))
    grid_meta = json.loads(grid_meta_path.read_text(encoding="utf-8"))
    cal_meta = json.loads(cal_json_path.read_text(encoding="utf-8")) if cal_json_path.is_file() else {}
    model_version = str(cal_meta.get("model_version", "M8a"))

    # Map (year, quarter) -> SP index (1..232 in gpu_flow_233sp.npz, where index 0 is SS)
    fq_by_yq: dict[tuple[int, int], tuple[int, dict[str, Any]]] = {}
    for idx_q, qrec in enumerate(forcing["quarters"]):
        fq_by_yq[(int(qrec["year"]), int(qrec["quarter"]))] = (idx_q + 1, qrec)

    # Load RIV cells and compute exact reach masks aligned to USGS gauge anchors
    grid = np.load(grid_npz_path)
    riv_cells = grid["riv_cells"]  # columns: row, col, group_id, thalweg_m, rbot_m, chainage_frac, cell_len_m, width_m
    gid = riv_cells[:, 2].astype(np.int32)
    ch = riv_cells[:, 5].astype(np.float64)
    riv_anchors = grid_meta["riv"]["rivers"]

    ch_moose = float(riv_anchors["snake"]["gage_anchors"]["13013650"]["chainage_frac"])
    ch_blw_flat = float(riv_anchors["snake"]["gage_anchors"]["13018750"]["chainage_frac"])
    ch_kelly = float(riv_anchors["gros_ventre"]["gage_anchors"]["13014500"]["chainage_frac"])
    ch_zenith = float(riv_anchors["gros_ventre"]["gage_anchors"]["13015000"]["chainage_frac"])
    ch_fish_wilson = float(riv_anchors["fish_creek"]["gage_anchors"]["13016450"]["chainage_frac"])
    ch_flat_cache = float(riv_anchors["flat_creek"]["gage_anchors"]["13018350"]["chainage_frac"])
    ch_hoback = float(riv_anchors["hoback"]["gage_anchors"]["13019500"]["chainage_frac"])

    # Masks on riv_cells:
    # Note: In MODFLOW q_riv_in: (+) = river loses to aquifer, (-) = aquifer discharges into river.
    # So groundwater gain added to streamflow is Q_gw = -q_riv_in * M3D_TO_CFS.
    mask_snake_reach = np.isin(gid, [1, 2]) & (ch >= ch_moose) & (ch <= ch_blw_flat)
    mask_spring_creek = gid == 8
    mask_snake_plus_sc = mask_snake_reach | mask_spring_creek
    mask_gv_reach = (gid == 3) & (ch >= ch_kelly) & (ch <= ch_zenith)
    mask_fish_above_wilson = (gid == 4) & (ch <= ch_fish_wilson)
    mask_flat_above_cache = np.isin(gid, [5, 6]) & (ch <= ch_flat_cache)
    mask_hoback_above_gauge = (gid == 7) & (ch <= ch_hoback)

    # Read ONLY q_riv from gpu_flow_233sp.npz (fast mmap)
    with np.load(flow_npz_path, mmap_mode="r") as f233:
        q_riv_all = np.array(f233["q_riv"], dtype=np.float64)  # (233, n_riv)

    def gw_gain_cfs(sp_idx: int, mask: np.ndarray) -> float:
        return float(-q_riv_all[sp_idx, mask].sum() * M3D_TO_CFS)

    # Load raw NWIS daily observations aggregated to quarterly means
    # Note: Hoback 13019500 started 2022-05-12 (50 days in 2022 Q2), so min_days=45 captures 2022 Q2 cleanly.
    q_moose = load_nwis_dv_quarterly("13013650", min_days=60)
    q_kelly = load_nwis_dv_quarterly("13014500", min_days=60)
    q_zenith = load_nwis_dv_quarterly("13015000", min_days=60)
    q_fish = load_nwis_dv_quarterly("13016450", min_days=60)
    q_cache = load_nwis_dv_quarterly("13018300", min_days=60)
    q_flat = load_nwis_dv_quarterly("13018350", min_days=60)
    q_blw_flat = load_nwis_dv_quarterly("13018750", min_days=60)
    q_hoback = load_nwis_dv_quarterly("13019500", min_days=45)
    q_buffalo = load_nwis_dv_quarterly("13011900", min_days=60)

    # -------------------------------------------------------------------------
    # Strictly Pre-2016 Out-of-Sample Headwater Models (ZERO 2016-2026 leakage)
    # -------------------------------------------------------------------------
    # A. Fish Creek headwater/canal inflow (1996-2015) on Cache Ck + Snake Moose
    fc_y, fc_x1, fc_x2, fc_q = [], [], [], []
    for yr in range(1996, 2016):
        for qn in (1, 2, 3, 4):
            yq = (yr, qn)
            if yq in q_fish and yq in q_cache and yq in q_moose and yq in fq_by_yq:
                sp_idx, _ = fq_by_yq[yq]
                gw_fc = gw_gain_cfs(sp_idx, mask_fish_above_wilson)
                fc_y.append(q_fish[yq][0] - gw_fc)
                fc_x1.append(q_cache[yq][0])
                fc_x2.append(q_moose[yq][0])
                fc_q.append(qn)
    beta_fish_hw = fit_ols_with_season(
        np.asarray(fc_y), [np.asarray(fc_x1), np.asarray(fc_x2)], np.asarray(fc_q)
    )

    # B. Upper Flat Creek headwater inflow (1989-2015) on Cache Ck
    fl_y, fl_x1, fl_q = [], [], []
    for yr in range(1989, 2016):
        for qn in (1, 2, 3, 4):
            yq = (yr, qn)
            if yq in q_flat and yq in q_cache and yq in fq_by_yq:
                sp_idx, _ = fq_by_yq[yq]
                gw_fl = gw_gain_cfs(sp_idx, mask_flat_above_cache)
                m10_flat_adj = (sp_ditch_q[qn] - fc_net_div_q[qn] + thaw_well_q[qn]) if m10_on else 0.0
                fl_y.append(q_flat[yq][0] - q_cache[yq][0] - gw_fl - m10_flat_adj)
                fl_x1.append(q_cache[yq][0])
                fl_q.append(qn)
    beta_flat_hw = fit_ols_with_season(
        np.asarray(fl_y), [np.asarray(fl_x1)], np.asarray(fl_q)
    )

    # -------------------------------------------------------------------------
    # Build 43 Complete Quarters: 2016 Q1 .. 2026 Q3
    # -------------------------------------------------------------------------
    target_yqs: list[tuple[int, int]] = []
    for yr in range(2016, 2027):
        for qn in (1, 2, 3, 4):
            if yr == 2026 and qn == 4:
                continue
            target_yqs.append((yr, qn))
    assert len(target_yqs) == 43

    quarters_out: list[dict[str, Any]] = []
    series_snake: list[dict[str, Any]] = []
    series_gv: list[dict[str, Any]] = []
    series_fish: list[dict[str, Any]] = []
    series_flat: list[dict[str, Any]] = []
    series_hoback: list[dict[str, Any]] = []
    series_spring: list[dict[str, Any]] = []

    # Hoback drainage area = 563 sq mi; Gros Ventre @ Kelly = 622 sq mi; Buffalo Fork = 330 sq mi
    # Zero-parameter drainage-area regional snowmelt routing from neighboring unregulated basins.
    HOBACK_DA_RATIO = 563.0 / (622.0 + 330.0)

    for idx, (yr, qn) in enumerate(target_yqs):
        yq = (yr, qn)
        sp_idx, qrec = fq_by_yq[yq]
        quarters_out.append({
            "index": idx,
            "id": f"{yr}Q{qn}",
            "year": yr,
            "quarter": qn,
            "label": f"{yr} Q{qn}",
            "season": SEASON_BY_Q[qn],
            "snotel_peak_swe_in": round(float(qrec["snotel_peak_swe_in"]), 2),
            "jac_precip_mm": round(float(qrec["jac_precip_mm"]), 1),
        })

        # Observed helper inflows
        moose_obs = q_moose[yq][0] if yq in q_moose else float(qrec["q_cfs"]["13013650"])
        kelly_obs = q_kelly[yq][0] if yq in q_kelly else 0.0
        cache_obs = q_cache[yq][0] if yq in q_cache else 0.0
        buff_obs = q_buffalo[yq][0] if yq in q_buffalo else 0.0
        fish_obs = q_fish[yq][0] if yq in q_fish else None
        flat_obs = q_flat[yq][0] if yq in q_flat else None
        blw_flat_obs = q_blw_flat[yq][0] if yq in q_blw_flat else None

        # 2. Gros Ventre @ Zenith (13015000): seasonal gauge (Q2/Q3 observed, Q1/Q4 seasonal_offline)
        gw_gv = gw_gain_cfs(sp_idx, mask_gv_reach)  # negative = losing fan
        ditch_gv_to_flat = sp_ditch_q[qn] if m10_on else 0.0
        gv_pred = max(0.0, kelly_obs - ditch_gv_to_flat + gw_gv)
        if qn in (2, 3) and yq in q_zenith:
            gv_act: float | None = round(q_zenith[yq][0], 1)
            gv_stat = "observed"
            gv_for_snake = q_zenith[yq][0]
        else:
            gv_act = None
            gv_stat = "seasonal_offline"
            gv_for_snake = gv_pred
        gv_row: dict[str, Any] = {
            "actual_cfs": gv_act,
            "actual_status": gv_stat,
            "pred_cfs": round(gv_pred, 1),
            "gw_cfs": round(gw_gv, 1),
            "upstream_cfs": round(kelly_obs, 1),
        }
        if m10_on:
            gv_row["ditch_export_cfs"] = round(ditch_gv_to_flat, 1)
        series_gv.append(gv_row)

        # 1. Snake River below Flat Creek (13018750)
        gw_snake = gw_gain_cfs(sp_idx, mask_snake_plus_sc)
        snake_up = moose_obs + gv_for_snake + (fish_obs or 0.0) + (flat_obs or 0.0)
        snake_pred = max(0.0, snake_up + gw_snake)
        series_snake.append({
            "actual_cfs": round(blw_flat_obs, 1) if blw_flat_obs is not None else None,
            "actual_status": "observed" if blw_flat_obs is not None else "missing",
            "pred_cfs": round(snake_pred, 1),
            "gw_cfs": round(gw_snake, 1),
            "upstream_cfs": round(snake_up, 1),
        })

        # 3. Fish Creek at Wilson (13016450)
        gw_fish = gw_gain_cfs(sp_idx, mask_fish_above_wilson)
        fish_up = max(0.0, predict_ols_with_season(beta_fish_hw, [cache_obs, moose_obs], qn))
        fish_pred = max(0.0, fish_up + gw_fish)
        series_fish.append({
            "actual_cfs": round(fish_obs, 1) if fish_obs is not None else None,
            "actual_status": "observed" if fish_obs is not None else "missing",
            "pred_cfs": round(fish_pred, 1),
            "gw_cfs": round(gw_fish, 1),
            "upstream_cfs": round(fish_up, 1),
        })

        # 4. Flat Creek below Cache Creek (13018350)
        gw_flat = gw_gain_cfs(sp_idx, mask_flat_above_cache)
        upper_flat_hw = max(0.0, predict_ols_with_season(beta_flat_hw, [cache_obs], qn))
        flat_net_transfer = (sp_ditch_q[qn] - fc_net_div_q[qn] + thaw_well_q[qn]) if m10_on else 0.0
        flat_up = cache_obs + upper_flat_hw + flat_net_transfer
        flat_pred = max(0.0, flat_up + gw_flat)
        flat_row: dict[str, Any] = {
            "actual_cfs": round(flat_obs, 1) if flat_obs is not None else None,
            "actual_status": "observed" if flat_obs is not None else "missing",
            "pred_cfs": round(flat_pred, 1),
            "gw_cfs": round(gw_flat, 1),
            "upstream_cfs": round(flat_up, 1),
        }
        if m10_on:
            flat_row["ditch_import_cfs"] = round(sp_ditch_q[qn], 1)
            flat_row["diversion_net_loss_cfs"] = round(fc_net_div_q[qn], 1)
            flat_row["thaw_well_cfs"] = round(thaw_well_q[qn], 1)
        series_flat.append(flat_row)

        # 5. Hoback River near Jackson (13019500): observed 2022 Q2 - 2026 Q3
        gw_hoback = gw_gain_cfs(sp_idx, mask_hoback_above_gauge)
        hoback_up = max(0.0, HOBACK_DA_RATIO * (kelly_obs + buff_obs))
        hoback_pred = max(0.0, hoback_up + gw_hoback)
        if (yr > 2022 or (yr == 2022 and qn >= 2)) and yq in q_hoback:
            hb_act: float | None = round(q_hoback[yq][0], 1)
            hb_stat = "observed"
        else:
            hb_act = None
            hb_stat = "pre_gauge"
        series_hoback.append({
            "actual_cfs": hb_act,
            "actual_status": hb_stat,
            "pred_cfs": round(hoback_pred, 1),
            "gw_cfs": round(gw_hoback, 1),
            "upstream_cfs": round(hoback_up, 1),
        })

        # 6. West Bank Spring Creek (ungauged benchmark, gid=8)
        gw_sc = gw_gain_cfs(sp_idx, mask_spring_creek)
        series_spring.append({
            "actual_cfs": None,
            "actual_status": "ungauged_benchmark",
            "pred_cfs": round(max(0.0, gw_sc), 1),
            "gw_cfs": round(gw_sc, 1),
            "upstream_cfs": 0.0,
        })

    streams_out: list[dict[str, Any]] = [
        {
            "id": "snake_below_flat",
            "name": "Snake River below Flat Creek",
            "reach_subtitle": "Valley-wide mainstem balance (Moose -> Flat Creek Confluence)",
            "gauge_id": "13018750",
            "gauge_url": "https://waterdata.usgs.gov/monitoring-location/13018750/",
            "category": "mainstem",
            "formula_label": f"Moose (13013650) + GV@Zenith + Fish Ck + Flat Ck + {model_version} GW Gain (Snake + Spring Ck)",
            "gw_role": "Net gaining mainstem (+180 to +240 cfs regional aquifer discharge in lower reach, offsetting upper-reach losses)",
            "stats": compute_stats(series_snake),
            "series": series_snake,
        },
        {
            "id": "gros_ventre_zenith",
            "name": "Gros Ventre River at Zenith",
            "reach_subtitle": "Alluvial fan losing reach (Kelly 13014500 -> Zenith 13015000)",
            "gauge_id": "13015000",
            "gauge_url": "https://waterdata.usgs.gov/monitoring-location/13015000/",
            "category": "tributary",
            "formula_label": (
                f"Kelly (13014500) - South Park Supply Ditch (55 cfs May-Sep) + {model_version} GW Loss (Gros Ventre fan)"
                if m10_on
                else f"Kelly (13014500) + {model_version} GW Loss (Gros Ventre fan)"
            ),
            "gw_role": "Major losing alluvial fan (~90-140 cfs recharge from river into the Jackson Hole aquifer)",
            "stats": compute_stats(series_gv),
            "series": series_gv,
        },
        {
            "id": "fish_creek_wilson",
            "name": "Fish Creek at Wilson",
            "reach_subtitle": "West Bank spring-fed corridor above Wilson gauge",
            "gauge_id": "13016450",
            "gauge_url": "https://waterdata.usgs.gov/monitoring-location/13016450/",
            "category": "tributary",
            "formula_label": f"Pre-2016 Headwater OLS (1996-2015 on Cache Ck + Moose) + {model_version} GW Gain (Fish Ck)",
            "gw_role": "Strongly gaining spring creek (~55-75 cfs aquifer discharge sustaining baseflow year-round)",
            "stats": compute_stats(series_fish),
            "series": series_fish,
        },
        {
            "id": "flat_creek_cache",
            "name": "Flat Creek below Cache Creek",
            "reach_subtitle": "National Elk Refuge & Town of Jackson corridor",
            "gauge_id": "13018350",
            "gauge_url": "https://waterdata.usgs.gov/monitoring-location/13018350/",
            "category": "tributary",
            "formula_label": (
                f"Cache Ck (13018300) + Pre-2016 Upper Flat OLS + South Park Ditch - Diversions + 7 cfs Winter Thaw Wells + {model_version} GW Gain"
                if m10_on
                else f"Cache Ck (13018300) + Pre-2016 Upper Flat Headwater OLS (1989-2015) + {model_version} GW Gain"
            ),
            "gw_role": "Losing upper fan transitioning to strong lower spring-fed gaining reach through Town of Jackson",
            "stats": compute_stats(series_flat),
            "series": series_flat,
        },
        {
            "id": "hoback_jackson",
            "name": "Hoback River near Jackson",
            "reach_subtitle": "Southern canyon tributary (continuous USGS gauge since May 2022)",
            "gauge_id": "13019500",
            "gauge_url": "https://waterdata.usgs.gov/monitoring-location/13019500/",
            "category": "tributary",
            "formula_label": f"Zero-Parameter Drainage-Area Snowmelt Routing (Kelly + Buffalo Fork) + {model_version} GW Gain",
            "gw_role": "Snowmelt-dominated mountain river with modest alluvial-canyon groundwater gain (~4-7 cfs)",
            "stats": compute_stats(series_hoback),
            "series": series_hoback,
        },
        {
            "id": "spring_creek_wb",
            "name": "West Bank Spring Creek",
            "reach_subtitle": "Ungauged groundwater-fed spring creek (Wilson / Spring Creek bench)",
            "gauge_id": "ungauged_benchmark",
            "gauge_url": "https://waterdata.usgs.gov/wy/nwis/rt",
            "category": "tributary",
            "formula_label": f"Direct {model_version} Groundwater Discharge (West Bank Spring Creek gid=8)",
            "gw_role": "100% groundwater-fed spring creek; compared directly against 20-35 cfs Teton County/USGS field benchmark",
            "benchmark_range_cfs": [20.0, 35.0],
            "stats": compute_stats(series_spring),
            "series": series_spring,
        },
    ]

    payload: dict[str, Any] = {
        "version": 1,
        "generated_at": _utc_now_iso(),
        "model_version": model_version,
        "window": "2016 Q1 – 2026 Q3",
        "partial_note": (
            "Covers 43 complete calendar quarters (2016 Q1 – 2026 Q3). 2026 Q4 is excluded because the local "
            "NWIS daily archive ends Dec 7, 2026 (incomplete quarter). Gros Ventre at Zenith (13015000) operates "
            "seasonally in Q2–Q3 (marked seasonal_offline in Q1/Q4), Hoback near Jackson (13019500) began continuous "
            "recording May 12, 2022 (pre_gauge prior to 2022 Q2), and West Bank Spring Creek is an ungauged spring "
            "creek benchmarked against 20–35 cfs field estimates."
        ),
        "quarters": quarters_out,
        "streams": streams_out,
    }
    if m10_on:
        payload["m10_surface_transfers_quarterly_cfs"] = {
            "south_park_supply_ditch_gv_to_flat": {f"Q{q}": sp_ditch_q[q] for q in (1, 2, 3, 4)},
            "flat_creek_diversions_net_consumptive": {f"Q{q}": fc_net_div_q[q] for q in (1, 2, 3, 4)},
            "jackson_winter_thaw_wells": {f"Q{q}": thaw_well_q[q] for q in (1, 2, 3, 4)},
        }

    out_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_bytes(out_bytes)
    print(f"Wrote {out_json_path} ({len(out_bytes) / 1024:.1f} KB) | 43 quarters, 6 streams:")
    for st in streams_out:
        s = st["stats"]
        print(
            f"  - {st['id']:20s}: n_obs={s['n_obs']:2d} | MedAE={str(s['medae_cfs']):>6s} cfs | "
            f"bias={str(s['bias_cfs']):>7s} cfs | max={s['max_cfs']:6.1f} cfs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
