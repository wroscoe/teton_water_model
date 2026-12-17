#!/home/dev/.venv/bin/python
"""Prepare NAVD88-ported M9 calibration and blind holdout datasets from the
West Bank (2005) and GRTE Kelly (2026) studies with full provenance and
strict zero-leakage 4 km x 4 km spatial block partitioning.

STRICT IMMUTABILITY CONTRACT:
  Original study archives under:
    - /hd2/data/powjh-water-map/studies/west_bank_2005/ (NGVD29 + invariant DTW)
    - /hd2/data/powjh-water-map/studies/grte_kelly_2026/ (verified native NAVD88)
  are opened strictly read-only. SHA-256 digests of every CSV/JSON file in both
  study directories are computed before and after export and recorded in the
  manifests to prove zero mutation.

OUTPUTS:
  1. M9 Calibration Inputs (/hd2/data/powjh-water-map/inputs/m9_calibration/):
     - west_bank_dev_calibration_navd88.json & .csv  (40 Dev wells: 34 inner_train, 6 inner_val; 0 outer_test)
     - tucker_ranch_reservoirs_drn_navd88.json       (WSEO 10159Res / 10160Res DRN cells, NAVD88)
     - gros_ventre_gerber2012_seepage_targets.json   (USGS SIR 2012-5178 7-reach Oct 2008 seepage targets)
     - calibration_manifest.json                     (SHA-256 audit + zero-leakage proof)

  2. Sealed Blind Holdout Vault (/hd2/data/powjh-water-map/eval_vault/studies_holdout_navd88/):
     - west_bank_outer_holdout_navd88.json & .csv    (10 sealed outer_test West Bank wells incl. TCT-C1..C6)
     - kelly_2026_outer_holdout_navd88.json & .csv   (ALL 6 Kelly wells + WQ/declines/K benchmarks; 100% outer_test)
     - west_bank_full50_tagged_eval_navd88.json & .csv (All 50 WB wells tagged with split_role for post-hoc eval)
     - holdout_manifest.json                         (SHA-256 audit + disjointness proof)

Zero PII, zero emojis, deterministic output.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
STUDIES_ROOT = Path("/hd2/data/powjh-water-map/studies")
WB_STUDY_DIR = STUDIES_ROOT / "west_bank_2005"
KELLY_STUDY_DIR = STUDIES_ROOT / "grte_kelly_2026"
RIVER_VAL_JSON = Path("/hd2/data/powjh-water-map/eval_vault/river_validation/empirical_reach_balances.json")
GRID_NPZ_DEFAULT = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")

CAL_OUT_DIR_DEFAULT = Path("/hd2/data/powjh-water-map/inputs/m9_calibration")
HOLDOUT_OUT_DIR_DEFAULT = Path("/hd2/data/powjh-water-map/eval_vault/studies_holdout_navd88")

# Canonical UTM 12N grid origin (matches build_mf6_grid.py & build_mf6_gwf.py)
X_MIN_GRID = 504500.0
Y_MAX_GRID = 4837000.0
BLOCK_M = 4000.0

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

WB_PDF_BASENAME = "Teton Co West Bank GW Study.pdf"
KELLY_PDF_BASENAME = "GRTE_Kelly_GW_Assessment_Presentation_12_10_2026.pdf"

DATUM_METHOD_REGIONAL_WB = "ngvd29_plus_empirical_3dep_median_shift_4.47ft"
DATUM_METHOD_3DEP_DTW = "3dep_navd88_bilinear_minus_invariant_dtw"
DATUM_METHOD_KELLY_NAVD88 = "verified_native_navd88_via_3dep_dtw_and_usgs_13014500"

MANDATORY_PROVENANCE_KEYS = (
    "original_datum",
    "target_datum",
    "datum_shift_ft",
    "datum_method",
    "source_study_id",
    "source_dataset",
    "source_pdf",
    "source_pages",
    "pii_free",
)

FORBIDDEN_SURNAMES = (
    "fehrenback",
    "schwab",
    "kellet",
    "piper",
    "sayers",
    "studley",
    "ablondi",
    "harmon",
    "stockdale",
    "carr",
    "beesley",
    "larson",
)

FORBIDDEN_PII_FIELDS = (
    "firstname",
    "lastname",
    "company",
    "createdby",
    "facilityname",
)

# Expected deterministic split sets from m9_architecture_plan.md Section 1.3
EXPECTED_WB_OUTER_TEST = frozenset({
    "TCT-B7", "TCT-C1", "TCT-C2", "TCT-C3", "TCT-C4",
    "TCT-C5", "TCT-C6", "TCT-D6", "TCT-R1", "TCT-R2",
})
EXPECTED_WB_INNER_VAL = frozenset({
    "TCT-C7", "TCT-D1", "TCT-D2", "TCT-D3", "TCT-D5", "TCT-D7",
})
EXPECTED_KELLY_WELLS = frozenset({
    "TW1", "TW2", "NPS-BH-65", "NPS-DOM-140", "KELLY-SCH-2", "KELLY-SCH-3",
})


# ---------------------------------------------------------------------------
# Security, Privacy, Hashing & Spatial Helpers
# ---------------------------------------------------------------------------

def assert_clean_text(text: str, context: str) -> None:
    """Reject any homeowner surname, WSEO PII field token, emoji, or host PDF path leak."""
    low = text.lower()
    for name in FORBIDDEN_SURNAMES:
        if re.search(rf"\b{re.escape(name)}\b", low):
            raise AssertionError(f"Forbidden surname '{name}' detected in {context}")
    for tok in FORBIDDEN_PII_FIELDS:
        if re.search(rf'["\']?{re.escape(tok)}["\']?\s*[:=,]', low):
            raise AssertionError(f"Forbidden PII field token '{tok}' detected in {context}")
    for ch in text:
        cp = ord(ch)
        if (0x1F300 <= cp <= 0x1FAFF) or (0x2600 <= cp <= 0x27BF) or cp == 0xFE0F:
            raise AssertionError(f"Emoji codepoint U+{cp:04X} detected in {context}")
    if "/hd2/data/powjh-water-map/inputs/" in text and ".pdf" in text:
        raise AssertionError(f"Absolute host PDF path detected in {context}; use basename only")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_study_hashes(study_dir: Path) -> dict[str, str]:
    """Hash every CSV and JSON file inside a study directory (read-only audit)."""
    digests: dict[str, str] = {}
    for ext in ("*.csv", "*.json"):
        for p in sorted(study_dir.rglob(ext)):
            rel = str(p.relative_to(STUDIES_ROOT))
            digests[rel] = sha256_file(p)
    return digests


def macro_block_role_utm(x_m: float, y_m: float, block_m: float = BLOCK_M) -> tuple[str, int, int]:
    """Exact replica of scripts/build_mf6_gwf.py:macro_block_role_utm."""
    br = int(math.floor((Y_MAX_GRID - float(y_m)) / float(block_m)))
    bc = int(math.floor((float(x_m) - X_MIN_GRID) / float(block_m)))
    h = int.from_bytes(hashlib.md5(f"jh_macro4km_{br}_{bc}".encode("utf-8")).digest()[:4], "little") % 20
    if h < 5:
        role = "outer_test"
    elif h < 8:
        role = "inner_val"
    else:
        role = "inner_train"
    return role, br, bc


def bilinear_sample(arr2d: np.ndarray, xc: np.ndarray, yc: np.ndarray, ux: float, uy: float) -> float:
    """Bilinear sample 2D grid (row_order north->south, col_order west->east, 100 m spacing)."""
    delr = float(xc[1] - xc[0])
    delc = float(yc[0] - yc[1])
    c = (float(ux) - float(xc[0])) / delr
    r = (float(yc[0]) - float(uy)) / delc
    c0, r0 = int(math.floor(c)), int(math.floor(r))
    dc, dr = c - c0, r - r0
    ny, nx = arr2d.shape
    vals: list[float] = []
    wts: list[float] = []
    for rr, wr in ((r0, 1.0 - dr), (r0 + 1, dr)):
        for cc, wc in ((c0, 1.0 - dc), (c0 + 1, dc)):
            if 0 <= rr < ny and 0 <= cc < nx:
                v = float(arr2d[rr, cc])
                if math.isfinite(v) and abs(v) < 1e15:
                    vals.append(v)
                    wts.append(wr * wc)
    if not vals or sum(wts) <= 0.0:
        return float("nan")
    return sum(v * w for v, w in zip(vals, wts)) / sum(wts)


def utm_to_rc(xc: np.ndarray, yc: np.ndarray, ux: float, uy: float) -> tuple[int, int]:
    delr = float(xc[1] - xc[0])
    delc = float(yc[0] - yc[1])
    c = int(round((float(ux) - float(xc[0])) / delr))
    r = int(round((float(yc[0]) - float(uy)) / delc))
    return r, c


def make_provenance(
    *,
    original_datum: str,
    datum_shift_ft: float,
    datum_method: str,
    source_study_id: str,
    source_dataset: str,
    source_pdf: str,
    source_pages: str,
) -> dict[str, Any]:
    assert "/" not in source_pdf, f"source_pdf must be basename only, got {source_pdf}"
    return {
        "original_datum": original_datum,
        "target_datum": "NAVD88",
        "datum_shift_ft": round(float(datum_shift_ft), 3),
        "datum_method": datum_method,
        "source_study_id": source_study_id,
        "source_dataset": source_dataset,
        "source_pdf": source_pdf,
        "source_pages": source_pages,
        "pii_free": True,
    }


def assert_record_provenance(rec: dict[str, Any], ctx: str) -> None:
    for k in MANDATORY_PROVENANCE_KEYS:
        if k not in rec:
            raise AssertionError(f"Missing provenance field '{k}' in {ctx}")
    if rec["target_datum"] != "NAVD88":
        raise AssertionError(f"Expected target_datum='NAVD88' in {ctx}, got {rec['target_datum']}")
    if rec["pii_free"] is not True:
        raise AssertionError(f"Expected pii_free=True in {ctx}")


def write_json_clean(path: Path, payload: Any) -> str:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    assert_clean_text(text, str(path.name))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def write_csv_clean(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            clean_r = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, float) and not math.isfinite(v):
                    v = ""
                clean_r[k] = "" if v is None else v
            writer.writerow(clean_r)
    text = tmp.read_text(encoding="utf-8")
    assert_clean_text(text, str(path.name))
    tmp.replace(path)
    return sha256_file(path)


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# West Bank 2005 Processing
# ---------------------------------------------------------------------------

def process_west_bank(
    grid: dict[str, np.ndarray],
) -> dict[str, Any]:
    ds_dir = WB_STUDY_DIR / "datasets"
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]

    appc_df = pd.read_csv(ds_dir / "monitoring_wells_master_appc_p65.csv")
    assert len(appc_df) == 50, f"Expected 50 West Bank App C wells, got {len(appc_df)}"

    # Step 1: Compute empirical Jackson Hole regional NGVD29 -> NAVD88 shift across all 50 App C wells
    shifts: list[float] = []
    top_3dep_ft_map: dict[str, float] = {}
    for _, row in appc_df.iterrows():
        wid = str(row["well_id"]).strip()
        ux, uy = float(row["utm_e_m"]), float(row["utm_n_m"])
        t_m = bilinear_sample(top_m, xc, yc, ux, uy)
        t_ft = t_m * M_TO_FT
        top_3dep_ft_map[wid] = t_ft
        shifts.append(t_ft - float(row["surface_elev_ft"]))

    shifts_arr = np.asarray(shifts, dtype=float)
    shift_med_exact = float(np.median(shifts_arr))
    shift_med_ft = round(shift_med_exact, 3)  # 4.469 ft
    shift_q25 = float(np.percentile(shifts_arr, 25))
    shift_q75 = float(np.percentile(shifts_arr, 75))
    shift_mean = float(np.mean(shifts_arr))
    shift_std = float(np.std(shifts_arr))

    assert 4.40 <= shift_med_ft <= 4.55, f"Unexpected empirical NGVD29->NAVD88 shift: {shift_med_ft} ft"

    datum_audit = {
        "n_wells_audited": int(len(shifts_arr)),
        "empirical_median_shift_ft": shift_med_ft,
        "empirical_median_shift_ft_exact": round(shift_med_exact, 4),
        "iqr_ft": [round(shift_q25, 4), round(shift_q75, 4)],
        "mean_shift_ft": round(shift_mean, 4),
        "std_shift_ft": round(shift_std, 4),
        "min_shift_ft": round(float(np.min(shifts_arr)), 4),
        "max_shift_ft": round(float(np.max(shifts_arr)), 4),
        "note": (
            "Median(3DEP_NAVD88_bilinear_top_ft - AppC_NGVD29_surface_elev_ft) across all 50 West Bank "
            "monitoring wells (+4.469 ft, IQR [+3.91, +5.45] ft). Sub-100m terrace/road relief causes "
            "local outliers (e.g. TC-8 +21.27 ft); well head_navd88_ft uses grid-consistent top_m - dtw_ft "
            "while head_navd88_regional_ft uses head_ngvd29_ft + 4.469 ft."
        ),
    }

    # Step 2: Load & deduplicate Appendix D hydrographs (19,930 rows, 49 wells; TC-12 omitted; TC-11 dedup)
    appd_raw = pd.read_csv(ds_dir / "appendix_d_hydrographs_49wells_p68_92.csv")
    n_appd_raw = len(appd_raw)
    appd_df = appd_raw.drop_duplicates(subset=["well_id", "date"], keep="first").copy()
    n_appd_dedup = len(appd_df)
    appd_df["date_dt"] = pd.to_datetime(appd_df["date"])
    appd_df["year"] = appd_df["date_dt"].dt.year
    appd_df["month"] = appd_df["date_dt"].dt.month
    appd_df["ym"] = appd_df["date_dt"].dt.strftime("%Y-%m")

    # Per-well App D stats & monthly aggregates
    appd_well_stats: dict[str, dict[str, Any]] = {}
    appd_monthly_by_well: dict[str, list[dict[str, Any]]] = {}

    # Build quick lookup from App C
    appc_meta: dict[str, dict[str, Any]] = {}
    for _, row in appc_df.iterrows():
        wid = str(row["well_id"]).strip()
        ux, uy = float(row["utm_e_m"]), float(row["utm_n_m"])
        role, br, bc = macro_block_role_utm(ux, uy)
        r, c = utm_to_rc(xc, yc, ux, uy)
        t_ft = top_3dep_ft_map[wid]
        surf_ngvd = float(row["surface_elev_ft"])
        appc_meta[wid] = {
            "row": row,
            "ux": ux,
            "uy": uy,
            "role": role,
            "br": br,
            "bc": bc,
            "grid_row": r,
            "grid_col": c,
            "top_3dep_ft": t_ft,
            "top_3dep_m": t_ft * FT_TO_M,
            "surf_ngvd_ft": surf_ngvd,
            "local_shift_ft": round(t_ft - surf_ngvd, 3),
        }

    for wid, grp in appd_df.groupby("well_id"):
        wid_s = str(wid).strip()
        meta = appc_meta[wid_s]
        # Annual peak-to-trough swings (years with >= 6 months observed spanning at least 180 days)
        yr_swings: list[float] = []
        for yr, yg in grp.groupby("year"):
            span_days = int((yg["date_dt"].max() - yg["date_dt"].min()).days)
            if yg["month"].nunique() >= 6 and span_days >= 180:
                yr_swings.append(float(yg["dtw_ft"].max() - yg["dtw_ft"].min()))

        appd_well_stats[wid_s] = {
            "appd_n_obs": int(len(grp)),
            "appd_start_date": str(grp["date"].min()),
            "appd_end_date": str(grp["date"].max()),
            "appd_dtw_median_ft": round(float(grp["dtw_ft"].median()), 3),
            "appd_dtw_mean_ft": round(float(grp["dtw_ft"].mean()), 3),
            "appd_dtw_min_ft": round(float(grp["dtw_ft"].min()), 3),
            "appd_dtw_max_ft": round(float(grp["dtw_ft"].max()), 3),
            "appd_10yr_range_ft": round(float(grp["dtw_ft"].max() - grp["dtw_ft"].min()), 3),
            "appd_annual_swing_median_ft": round(float(np.median(yr_swings)), 3) if yr_swings else None,
            "appd_annual_swing_mean_ft": round(float(np.mean(yr_swings)), 3) if yr_swings else None,
            "appd_n_complete_years": int(len(yr_swings)),
            "source_pages": f"p. {int(grp['source_page'].iloc[0])}",
        }

        m_rows: list[dict[str, Any]] = []
        for (yr, mo), mg in grp.groupby(["year", "month"]):
            dtw_med = float(mg["dtw_ft"].median())
            dtw_min = float(mg["dtw_ft"].min())
            dtw_max = float(mg["dtw_ft"].max())
            head_grid_ft = meta["top_3dep_ft"] - dtw_med
            head_ngvd_ft = meta["surf_ngvd_ft"] - dtw_med
            head_reg_ft = head_ngvd_ft + shift_med_ft
            rec = {
                "well_id": wid_s,
                "split_role": meta["role"],
                "year": int(yr),
                "month": int(mo),
                "year_month": f"{int(yr):04d}-{int(mo):02d}",
                "n_obs": int(len(mg)),
                "dtw_ft": round(dtw_med, 3),
                "dtw_min_ft": round(dtw_min, 3),
                "dtw_max_ft": round(dtw_max, 3),
                "head_navd88_ft": round(head_grid_ft, 3),
                "head_navd88_m": round(head_grid_ft * FT_TO_M, 4),
                "head_navd88_regional_ft": round(head_reg_ft, 3),
                "head_navd88_regional_m": round(head_reg_ft * FT_TO_M, 4),
                "regional_datum_shift_ft": shift_med_ft,
                "regional_datum_method": DATUM_METHOD_REGIONAL_WB,
                **make_provenance(
                    original_datum="DTW_DATUM_INVARIANT",
                    datum_shift_ft=meta["local_shift_ft"],
                    datum_method=DATUM_METHOD_3DEP_DTW,
                    source_study_id="west_bank_2005",
                    source_dataset="appendix_d_hydrographs_49wells_p68_92",
                    source_pdf=WB_PDF_BASENAME,
                    source_pages=f"p. {int(mg['source_page'].iloc[0])}",
                ),
            }
            assert_record_provenance(rec, f"appd_monthly:{wid_s}:{yr}-{mo:02d}")
            m_rows.append(rec)
        appd_monthly_by_well[wid_s] = m_rows

    # Step 3: Build ported 50-well master table
    all_wb_wells: list[dict[str, Any]] = []
    for _, row in appc_df.iterrows():
        wid = str(row["well_id"]).strip()
        meta = appc_meta[wid]
        r, c = meta["grid_row"], meta["grid_col"]
        active_cell = bool(0 <= r < idom0.shape[0] and 0 <= c < idom0.shape[1] and idom0[r, c] > 0)
        z0 = int(zone0[r, c]) if active_cell else -1

        hi_dtw = _opt_float(row.get("highest_dtw_ft"))
        lo_dtw = _opt_float(row.get("lowest_dtw_ft"))
        rng_ft = _opt_float(row.get("seasonal_range_ft"))
        wdepth = _opt_float(row.get("well_depth_ft"))
        surf_ngvd = meta["surf_ngvd_ft"]
        t_ft = meta["top_3dep_ft"]

        ad = appd_well_stats.get(wid)
        if ad is not None:
            dtw_ref = float(ad["appd_dtw_median_ft"])
            dtw_source = "appendix_d_10yr_median"
        elif hi_dtw is not None and lo_dtw is not None:
            dtw_ref = 0.5 * (hi_dtw + lo_dtw)
            dtw_source = "appendix_c_midpoint"
        else:
            raise RuntimeError(f"Well {wid} has neither Appendix D nor Appendix C DTW")

        head_ngvd = surf_ngvd - dtw_ref
        head_grid_navd88 = t_ft - dtw_ref
        head_reg_navd88 = head_ngvd + shift_med_ft

        rec: dict[str, Any] = {
            "well_id": wid,
            "permit_no": str(row.get("permit_no", "")).strip(),
            "utm_e_m": round(meta["ux"], 2),
            "utm_n_m": round(meta["uy"], 2),
            "lon": round(float(row["lon"]), 6),
            "lat": round(float(row["lat"]), 6),
            "grid_row": r,
            "grid_col": c,
            "active_grid_cell": active_cell,
            "m8a_zone_l1": z0,
            "macro_block_br": meta["br"],
            "macro_block_bc": meta["bc"],
            "split_role": meta["role"],
            "eligible_for_ift_loss": bool(meta["role"] == "inner_train"),
            "surface_elev_ngvd29_ft": round(surf_ngvd, 3),
            "top_m_3dep_bilinear_m": round(meta["top_3dep_m"], 4),
            "top_m_3dep_bilinear_navd88_ft": round(t_ft, 3),
            "local_dem_shift_ft": meta["local_shift_ft"],
            "regional_datum_shift_ft": shift_med_ft,
            "well_depth_ft": round(wdepth, 2) if wdepth is not None else None,
            "dtw_ft": round(dtw_ref, 3),
            "dtw_source": dtw_source,
            "highest_dtw_ft": round(hi_dtw, 3) if hi_dtw is not None else None,
            "lowest_dtw_ft": round(lo_dtw, 3) if lo_dtw is not None else None,
            "seasonal_range_ft": round(rng_ft, 3) if rng_ft is not None else None,
            "head_ngvd29_ft": round(head_ngvd, 3),
            "head_navd88_ft": round(head_grid_navd88, 3),
            "head_navd88_m": round(head_grid_navd88 * FT_TO_M, 4),
            "head_navd88_regional_ft": round(head_reg_navd88, 3),
            "head_navd88_regional_m": round(head_reg_navd88 * FT_TO_M, 4),
            "head_highest_navd88_ft": round(t_ft - hi_dtw, 3) if hi_dtw is not None else None,
            "head_lowest_navd88_ft": round(t_ft - lo_dtw, 3) if lo_dtw is not None else None,
            "head_highest_navd88_regional_ft": round((surf_ngvd - hi_dtw) + shift_med_ft, 3) if hi_dtw is not None else None,
            "head_lowest_navd88_regional_ft": round((surf_ngvd - lo_dtw) + shift_med_ft, 3) if lo_dtw is not None else None,
            "in_app_d": bool(ad is not None),
            "appd_n_obs": ad["appd_n_obs"] if ad else 0,
            "appd_dtw_median_ft": ad["appd_dtw_median_ft"] if ad else None,
            "appd_dtw_mean_ft": ad["appd_dtw_mean_ft"] if ad else None,
            "appd_dtw_min_ft": ad["appd_dtw_min_ft"] if ad else None,
            "appd_dtw_max_ft": ad["appd_dtw_max_ft"] if ad else None,
            "appd_10yr_range_ft": ad["appd_10yr_range_ft"] if ad else None,
            "appd_annual_swing_median_ft": ad["appd_annual_swing_median_ft"] if ad else None,
            "appd_annual_swing_mean_ft": ad["appd_annual_swing_mean_ft"] if ad else None,
            "appd_n_complete_years": ad["appd_n_complete_years"] if ad else 0,
            "regional_datum_method": DATUM_METHOD_REGIONAL_WB,
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=meta["local_shift_ft"],
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="west_bank_2005",
                source_dataset="monitoring_wells_master_appc_p65+appendix_d_hydrographs_49wells_p68_92",
                source_pdf=WB_PDF_BASENAME,
                source_pages=f"p. 65; {ad['source_pages']}" if ad else "p. 65",
            ),
        }
        assert_record_provenance(rec, f"wb_well:{wid}")
        all_wb_wells.append(rec)

    # Verify exact split counts match architecture specification
    outer_ids = {w["well_id"] for w in all_wb_wells if w["split_role"] == "outer_test"}
    val_ids = {w["well_id"] for w in all_wb_wells if w["split_role"] == "inner_val"}
    train_ids = {w["well_id"] for w in all_wb_wells if w["split_role"] == "inner_train"}

    assert outer_ids == EXPECTED_WB_OUTER_TEST, f"outer_test mismatch: {outer_ids ^ EXPECTED_WB_OUTER_TEST}"
    assert val_ids == EXPECTED_WB_INNER_VAL, f"inner_val mismatch: {val_ids ^ EXPECTED_WB_INNER_VAL}"
    assert len(train_ids) == 34 and len(val_ids) == 6 and len(outer_ids) == 10
    assert (train_ids | val_ids).isdisjoint(outer_ids)

    # Step 4: Cross-section snapshots (strictly filter chart_mode == "elevation" for elevations,
    # paired with chart_mode == "dtw" / surface_elev - wt for datum-invariant dtw_ft)
    cs_df = pd.read_csv(ds_dir / "cross_sections_36charts_p24_48.csv")
    cs_elev = cs_df[(cs_df["chart_mode"] == "elevation") & (~cs_df["is_stream"])].copy()
    cs_dtw = cs_df[(cs_df["chart_mode"] == "dtw") & (~cs_df["is_stream"])].copy()

    # Build lookup for surface_elevation in elevation mode (NGVD29) and dtw in dtw mode
    surf_lookup: dict[tuple[str, int, str], float] = {}
    for _, r in cs_elev[cs_elev["series"] == "surface_elevation"].iterrows():
        surf_lookup[(str(r["transect"]), int(r["year"]), str(r["station_id"]).strip())] = float(r["y_val_ft"])

    dtw_mode_lookup: dict[tuple[str, int, str, str], float] = {}
    for _, r in cs_dtw[cs_dtw["series"].isin(["early_summer", "late_fall"])].iterrows():
        dtw_mode_lookup[(str(r["transect"]), int(r["year"]), str(r["station_id"]).strip(), str(r["series"]))] = float(r["y_val_ft"])

    cs_snapshots_all: list[dict[str, Any]] = []
    dtw_parity_diffs: list[float] = []
    for _, r in cs_elev[cs_elev["series"].isin(["early_summer", "late_fall"])].iterrows():
        wid = str(r["station_id"]).strip()
        if wid not in appc_meta:
            continue
        meta = appc_meta[wid]
        transect = str(r["transect"])
        yr = int(r["year"])
        series = str(r["series"])
        wt_ngvd = float(r["y_val_ft"])
        surf_cs = surf_lookup.get((transect, yr, wid), meta["surf_ngvd_ft"])
        dtw_from_elev = surf_cs - wt_ngvd
        dtw_direct = dtw_mode_lookup.get((transect, yr, wid, series))
        if dtw_direct is not None:
            dtw_parity_diffs.append(abs(dtw_from_elev - dtw_direct))
            dtw_val = dtw_direct
        else:
            dtw_val = dtw_from_elev

        head_grid_ft = meta["top_3dep_ft"] - dtw_val
        head_reg_ft = wt_ngvd + shift_med_ft
        snap = {
            "well_id": wid,
            "split_role": meta["role"],
            "transect": transect,
            "year": yr,
            "season": series,
            "snapshot_date": str(r["snapshot_date"]),
            "dtw_ft": round(dtw_val, 3),
            "wt_elev_ngvd29_ft": round(wt_ngvd, 3),
            "surface_elev_cs_ngvd29_ft": round(surf_cs, 3),
            "head_navd88_ft": round(head_grid_ft, 3),
            "head_navd88_m": round(head_grid_ft * FT_TO_M, 4),
            "head_navd88_regional_ft": round(head_reg_ft, 3),
            "head_navd88_regional_m": round(head_reg_ft * FT_TO_M, 4),
            "regional_datum_shift_ft": shift_med_ft,
            "regional_datum_method": DATUM_METHOD_REGIONAL_WB,
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=meta["local_shift_ft"],
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="west_bank_2005",
                source_dataset="cross_sections_36charts_p24_48",
                source_pdf=WB_PDF_BASENAME,
                source_pages=f"p. {int(r['source_page'])}",
            ),
        }
        assert_record_provenance(snap, f"wb_cs:{transect}:{yr}:{series}:{wid}")
        cs_snapshots_all.append(snap)

    # Step 5: Calibration gradient targets strictly inside inner_train (zero outer_test endpoints!)
    gt_df = pd.read_csv(ds_dir / "gradient_and_summary_tables_p14_17_53.csv")
    inner_train_grad_pairs: list[dict[str, Any]] = []
    for _, r in gt_df.iterrows():
        wf = str(r["well_from"]).strip() if pd.notna(r["well_from"]) else ""
        wt = str(r["well_to"]).strip() if pd.notna(r["well_to"]) else ""
        if wf in train_ids and wt in train_ids:
            m_f, m_t = appc_meta[wf], appc_meta[wt]
            dist_m = math.hypot(m_t["ux"] - m_f["ux"], m_t["uy"] - m_f["uy"])
            grec = {
                "table_id": str(r["table_id"]),
                "entity": str(r["entity"]),
                "well_from": wf,
                "well_to": wt,
                "well_from_role": m_f["role"],
                "well_to_role": m_t["role"],
                "pair_distance_m": round(dist_m, 2),
                "metric": str(r["metric"]),
                "date": str(r["date"]),
                "value_num": _opt_float(r["value_num"]),
                "value_text": str(r["value_text"]) if pd.notna(r["value_text"]) else "",
                "notes": str(r["notes"]) if pd.notna(r["notes"]) else "",
                **make_provenance(
                    original_datum="DTW_DATUM_INVARIANT",
                    datum_shift_ft=0.0,
                    datum_method=DATUM_METHOD_REGIONAL_WB,
                    source_study_id="west_bank_2005",
                    source_dataset="gradient_and_summary_tables_p14_17_53",
                    source_pdf=WB_PDF_BASENAME,
                    source_pages=f"p. {int(r['source_page'])}",
                ),
            }
            assert_record_provenance(grec, f"wb_grad:{wf}->{wt}")
            inner_train_grad_pairs.append(grec)

    # Explicitly ensure TCT-A4 -> TCT-A5 Wilson target (7.7-11.3 ft/1,000 ft, center 9.2) is documented
    a4_m, a5_m = appc_meta["TCT-A4"], appc_meta["TCT-A5"]
    b9_m, b10_m = appc_meta["TCT-B9"], appc_meta["TCT-B10"]
    key_ift_gradient_targets = [
        {
            "pair_id": "wilson_tct_a4_to_a5",
            "claim_id": "WB-08",
            "well_from": "TCT-A4",
            "well_to": "TCT-A5",
            "well_from_role": a4_m["role"],
            "well_to_role": a5_m["role"],
            "well_from_rc": [a4_m["grid_row"], a4_m["grid_col"]],
            "well_to_rc": [a5_m["grid_row"], a5_m["grid_col"]],
            "well_from_utm": [round(a4_m["ux"], 2), round(a4_m["uy"], 2)],
            "well_to_utm": [round(a5_m["ux"], 2), round(a5_m["uy"], 2)],
            "pair_distance_m": round(math.hypot(a5_m["ux"] - a4_m["ux"], a5_m["uy"] - a4_m["uy"]), 2),
            "target_band_ft_per_1000ft": [7.7, 11.3],
            "target_center_ft_per_1000ft": 9.2,
            **make_provenance(
                original_datum="DTW_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_REGIONAL_WB,
                source_study_id="west_bank_2005",
                source_dataset="gradient_and_summary_tables_p14_17_53",
                source_pdf=WB_PDF_BASENAME,
                source_pages="pp. 33-36",
            ),
        },
        {
            "pair_id": "tucker_ranch_tct_b9_to_b10",
            "claim_id": "WB-12",
            "well_from": "TCT-B9",
            "well_to": "TCT-B10",
            "well_from_role": b9_m["role"],
            "well_to_role": b10_m["role"],
            "well_from_rc": [b9_m["grid_row"], b9_m["grid_col"]],
            "well_to_rc": [b10_m["grid_row"], b10_m["grid_col"]],
            "well_from_utm": [round(b9_m["ux"], 2), round(b9_m["uy"], 2)],
            "well_to_utm": [round(b10_m["ux"], 2), round(b10_m["uy"], 2)],
            "pair_distance_m": round(math.hypot(b10_m["ux"] - b9_m["ux"], b10_m["uy"] - b9_m["uy"]), 2),
            "target_band_ft_per_1000ft": [1.4, 3.3],
            "target_center_ft_per_1000ft": 2.35,
            **make_provenance(
                original_datum="DTW_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_REGIONAL_WB,
                source_study_id="west_bank_2005",
                source_dataset="gradient_and_summary_tables_p14_17_53",
                source_pdf=WB_PDF_BASENAME,
                source_pages="p. 48",
            ),
        },
    ]

    # Step 6: Tucker Ranch Reservoirs DRN cells (WSEO 10159Res & 10160Res)
    lon_grid, lat_grid = grid["lon_grid"], grid["lat_grid"]
    reservoir_specs = [
        {
            "reservoir_id": "tucker_ranch_upper_10159res",
            "name": "Tucker Ranch Reservoir No. 23 (Upper)",
            "wseo_permit": "10159Res",
            "spillway_elev_ngvd29_ft": 6186.0,
            "spillway_elev_navd88_ft": round(6186.0 + shift_med_ft, 2),
            "spillway_elev_navd88_m": round((6186.0 + shift_med_ft) * FT_TO_M, 3),
            "row_range": [177, 180],
            "col_range": [92, 94],
            "top_m_threshold": 1887.6,
            "drn_type": 4,
            "cond_m2d": 3200.0,
        },
        {
            "reservoir_id": "tucker_ranch_lower_10160res",
            "name": "Tucker Ranch Reservoir No. 24 (Lower)",
            "wseo_permit": "10160Res",
            "spillway_elev_ngvd29_ft": 6184.0,
            "spillway_elev_navd88_ft": round(6184.0 + shift_med_ft, 2),
            "spillway_elev_navd88_m": round((6184.0 + shift_med_ft) * FT_TO_M, 3),
            "row_range": [181, 182],
            "col_range": [91, 92],
            "top_m_threshold": 1886.8,
            "drn_type": 4,
            "cond_m2d": 3200.0,
        },
    ]
    drn_cells_all: list[dict[str, Any]] = []
    reservoirs_out: list[dict[str, Any]] = []
    for spec in reservoir_specs:
        r0, r1 = spec["row_range"]
        c0, c1 = spec["col_range"]
        cells: list[dict[str, Any]] = []
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                tm = float(top_m[rr, cc])
                if idom0[rr, cc] > 0 and tm <= spec["top_m_threshold"]:
                    ux, uy = float(xc[cc]), float(yc[rr])
                    role_cell, br_c, bc_c = macro_block_role_utm(ux, uy)
                    assert role_cell != "outer_test", f"Tucker Ranch DRN cell ({rr},{cc}) fell in outer_test!"
                    cell_rec = {
                        "reservoir_id": spec["reservoir_id"],
                        "wseo_permit": spec["wseo_permit"],
                        "row": int(rr),
                        "col": int(cc),
                        "lay": 0,
                        "utm_e_m": round(ux, 2),
                        "utm_n_m": round(uy, 2),
                        "lon": round(float(lon_grid[rr, cc]), 6),
                        "lat": round(float(lat_grid[rr, cc]), 6),
                        "split_role": role_cell,
                        "top_m_3dep_navd88": round(tm, 3),
                        "top_ft_3dep_navd88": round(tm * M_TO_FT, 2),
                        "spillway_elev_ngvd29_ft": spec["spillway_elev_ngvd29_ft"],
                        "dtw_ft": round(tm * M_TO_FT - spec["spillway_elev_navd88_ft"], 3),
                        "head_navd88_ft": spec["spillway_elev_navd88_ft"],
                        "head_navd88_regional_ft": spec["spillway_elev_navd88_ft"],
                        "elev_m": spec["spillway_elev_navd88_m"],
                        "cond_m2d": spec["cond_m2d"],
                        "drn_type": spec["drn_type"],
                        **make_provenance(
                            original_datum="NGVD29",
                            datum_shift_ft=shift_med_ft,
                            datum_method=DATUM_METHOD_REGIONAL_WB,
                            source_study_id="west_bank_2005",
                            source_dataset="tucker_ranch_reservoirs_wseo_10159res_10160res",
                            source_pdf=WB_PDF_BASENAME,
                            source_pages="pp. 14, 29-31, 45-49, 52-53, 60",
                        ),
                    }
                    assert_record_provenance(cell_rec, f"tucker_drn:{rr},{cc}")
                    cells.append(cell_rec)
                    drn_cells_all.append(cell_rec)
        assert len(cells) >= 4, f"Expected >=4 pond cells for {spec['reservoir_id']}, got {len(cells)}"
        pond_tops_ft = [c["top_ft_3dep_navd88"] for c in cells]
        reservoirs_out.append({
            **spec,
            "n_cells": len(cells),
            "pond_3dep_navd88_ft_range": [round(min(pond_tops_ft), 2), round(max(pond_tops_ft), 2)],
            "pond_3dep_navd88_ft_median": round(float(np.median(pond_tops_ft)), 2),
            "cells": cells,
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=shift_med_ft,
                datum_method=DATUM_METHOD_REGIONAL_WB,
                source_study_id="west_bank_2005",
                source_dataset="tucker_ranch_reservoirs_wseo_10159res_10160res",
                source_pdf=WB_PDF_BASENAME,
                source_pages="pp. 14, 29-31, 45-49, 52-53, 60",
            ),
        })

    # Partition Dev (40) vs Outer Holdout (10)
    dev_wells = [w for w in all_wb_wells if w["split_role"] in ("inner_train", "inner_val")]
    outer_wells = [w for w in all_wb_wells if w["split_role"] == "outer_test"]
    dev_ids = {w["well_id"] for w in dev_wells}
    assert len(dev_wells) == 40 and len(outer_wells) == 10
    assert dev_ids.isdisjoint(outer_ids)

    dev_monthly = [r for wid in sorted(dev_ids) for r in appd_monthly_by_well.get(wid, [])]
    outer_monthly = [r for wid in sorted(outer_ids) for r in appd_monthly_by_well.get(wid, [])]
    all_monthly = [r for wid in sorted(appd_monthly_by_well) for r in appd_monthly_by_well[wid]]

    dev_cs = [s for s in cs_snapshots_all if s["well_id"] in dev_ids]
    outer_cs = [s for s in cs_snapshots_all if s["well_id"] in outer_ids]

    # Verify zero outer_test leakage in dev payloads
    assert all(w["split_role"] != "outer_test" for w in dev_wells)
    assert all(m["split_role"] != "outer_test" for m in dev_monthly)
    assert all(s["split_role"] != "outer_test" for s in dev_cs)

    # Village Flats summary (all 6 wells TCT-C1..C6 are outer_test)
    vf_wells = [w for w in outer_wells if w["well_id"] in {"TCT-C1", "TCT-C2", "TCT-C3", "TCT-C4", "TCT-C5", "TCT-C6"}]
    vf_swings = [w["seasonal_range_ft"] for w in vf_wells if w["seasonal_range_ft"] is not None]

    return {
        "shift_med_ft": shift_med_ft,
        "datum_audit": datum_audit,
        "appd_dedup_audit": {
            "raw_rows": n_appd_raw,
            "dedup_rows": n_appd_dedup,
            "duplicates_removed": n_appd_raw - n_appd_dedup,
            "unique_wells": int(appd_df["well_id"].nunique()),
            "omitted_well": "TC-12",
            "date_range": [str(appd_df["date"].min()), str(appd_df["date"].max())],
            "cross_section_dtw_vs_elev_median_diff_ft": round(float(np.median(dtw_parity_diffs)), 4) if dtw_parity_diffs else 0.0,
        },
        "all_wells": all_wb_wells,
        "dev_wells": dev_wells,
        "outer_wells": outer_wells,
        "dev_monthly": dev_monthly,
        "outer_monthly": outer_monthly,
        "all_monthly": all_monthly,
        "dev_cs": dev_cs,
        "outer_cs": outer_cs,
        "all_cs": cs_snapshots_all,
        "inner_train_grad_pairs": inner_train_grad_pairs,
        "key_ift_gradient_targets": key_ift_gradient_targets,
        "tucker_reservoirs": reservoirs_out,
        "tucker_drn_cells": drn_cells_all,
        "village_flats_outer_summary": {
            "well_ids": [w["well_id"] for w in vf_wells],
            "n_wells": len(vf_wells),
            "appc_mean_swing_ft": round(float(np.mean(vf_swings)), 2),
            "appc_min_swing_ft": round(float(min(vf_swings)), 2),
            "appc_max_swing_ft": round(float(max(vf_swings)), 2),
        },
        "tct_b9_dev_ref": next(w for w in dev_wells if w["well_id"] == "TCT-B9"),
    }


# ---------------------------------------------------------------------------
# GRTE Kelly 2026 Processing (100% Blind Holdout for Wells + Gerber 2012 Seepage)
# ---------------------------------------------------------------------------

def process_kelly(
    grid: dict[str, np.ndarray],
) -> dict[str, Any]:
    ds_dir = KELLY_STUDY_DIR / "datasets"
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]

    sites_df = pd.read_csv(ds_dir / "kelly_sites_and_demand_p06_20_25.csv")
    wq_df = pd.read_csv(ds_dir / "water_quality_and_nitrate_p40_41_42.csv")
    declines_df = pd.read_csv(ds_dir / "well_construction_declines_p22.csv")
    gerber_df = pd.read_csv(ds_dir / "gros_ventre_seepage_gerber2012_p19.csv")
    lith_json = json.loads((ds_dir / "test_well_lithology_ert_aquifer_props_p26_29_35_36.json").read_text(encoding="utf-8"))
    aquifer_props = lith_json["meta"]["pumping_yields_and_hydraulic_props_p35_36"]

    # Extract pre-pumping static NAVD88 heads from transducer timeseries
    tw1_resp = pd.read_csv(ds_dir / "tw1_nearby_wells_response_p34.csv")
    tw2_resp = pd.read_csv(ds_dir / "tw2_nearby_wells_response_p32.csv")
    bh_ts = pd.read_csv(ds_dir / "bonney_house_gvr_timeseries_p21.csv")

    # Compute pre-pumping heads (first 10 samples before pump start for pumped wells;
    # overall median for quiet observation wells)
    pre_pump_heads: dict[str, dict[str, Any]] = {}
    for wid in ("TW1", "TW2", "NPS-BH-65", "KELLY-SCH-2", "KELLY-SCH-3"):
        if wid == "TW1":
            sub = tw1_resp[tw1_resp["well_id"] == "TW1"]
            h_stat = float(sub.head(10)["water_level_ft"].median())
            h_max = float(sub["water_level_ft"].max())
            src = "tw1_nearby_wells_response_p34 (pre-pumping first 10 samples)"
            pg = "p. 34"
        elif wid == "TW2":
            sub = tw2_resp[tw2_resp["well_id"] == "TW2"]
            h_stat = float(sub.head(10)["water_level_ft"].median())
            h_max = float(sub["water_level_ft"].max())
            src = "tw2_nearby_wells_response_p32 (pre-pumping first 10 samples)"
            pg = "p. 32"
        elif wid == "NPS-BH-65":
            sub_p21 = bh_ts[bh_ts["series_id"] == "NPS-BH-65"]
            sub_p32 = tw2_resp[tw2_resp["well_id"] == "NPS-BH-65"]
            h_stat = float(sub_p32["water_level_ft"].median())
            h_max = float(sub_p32["water_level_ft"].max())
            src = "tw2_nearby_wells_response_p32 + bonney_house_gvr_timeseries_p21"
            pg = "pp. 21, 32, 34"
            pre_pump_heads[wid] = {
                "head_navd88_ft": round(h_stat, 3),
                "head_p21_median_ft": round(float(sub_p21["value"].median()), 3),
                "head_p21_range_ft": [round(float(sub_p21["value"].min()), 3), round(float(sub_p21["value"].max()), 3)],
                "head_max_ft": round(h_max, 3),
                "source": src,
                "pages": pg,
            }
            continue
        else:
            sub_p32 = tw2_resp[tw2_resp["well_id"] == wid]
            sub_p34 = tw1_resp[tw1_resp["well_id"] == wid]
            h_stat = round(0.5 * (float(sub_p32["water_level_ft"].median()) + float(sub_p34["water_level_ft"].median())), 3)
            h_max = max(float(sub_p32["water_level_ft"].max()), float(sub_p34["water_level_ft"].max()))
            src = "tw2_nearby_wells_response_p32 + tw1_nearby_wells_response_p34"
            pg = "pp. 32, 34"
        pre_pump_heads[wid] = {
            "head_navd88_ft": round(h_stat, 3),
            "head_max_ft": round(h_max, 3),
            "source": src,
            "pages": pg,
        }

    wq_by_id = {str(r["source_id"]).strip(): r for _, r in wq_df.iterrows()}
    dec_by_id = {str(r["well_id"]).strip(): r for _, r in declines_df.iterrows()}

    kelly_wells: list[dict[str, Any]] = []
    kelly_sw_sites: list[dict[str, Any]] = []

    for _, row in sites_df.iterrows():
        sid = str(row["site_id"]).strip()
        stype = str(row["site_type"]).strip()
        ux, uy = float(row["utm_e_m"]), float(row["utm_n_m"])
        role, br, bc = macro_block_role_utm(ux, uy)
        r, c = utm_to_rc(xc, yc, ux, uy)
        t_m = bilinear_sample(top_m, xc, yc, ux, uy)
        t_ft = t_m * M_TO_FT
        active_cell = bool(0 <= r < idom0.shape[0] and 0 <= c < idom0.shape[1] and idom0[r, c] > 0)
        z0 = int(zone0[r, c]) if active_cell else -1

        if stype in ("test_well", "monitoring_well"):
            assert role == "outer_test", f"Expected Kelly well {sid} in outer_test block (1,6), got {role} ({br},{bc})"
            ph = pre_pump_heads.get(sid)
            h_navd88 = ph["head_navd88_ft"] if ph else None
            dtw_ft = round(t_ft - h_navd88, 3) if h_navd88 is not None else None
            rep_swl = 42.0 if sid in ("TW1", "TW2") else None
            # For NPS-DOM-140 (no transducer timeseries in PDF; has decline + nitrate benchmarks),
            # preserve dtw_ft=None explicitly while keeping reported_swl_bgs_ft & benchmarks.
            ap = aquifer_props.get(sid, {})
            wq = wq_by_id.get(sid)
            dec = dec_by_id.get(sid)
            pages = ["pp. 6, 20, 25"]
            if ph:
                pages.append(ph["pages"])
            if ap:
                pages.append("pp. 26, 35-36")
            if wq is not None:
                pages.append("pp. 40-42")
            if dec is not None:
                pages.append("p. 22")

            wrec: dict[str, Any] = {
                "well_id": sid,
                "site_name": str(row["site_name"]).strip(),
                "site_type": stype,
                "aquifer_unit": str(row["aquifer_unit"]).strip(),
                "utm_e_m": round(ux, 2),
                "utm_n_m": round(uy, 2),
                "lon": round(float(row["lon"]), 6),
                "lat": round(float(row["lat"]), 6),
                "grid_row": r,
                "grid_col": c,
                "active_grid_cell": active_cell,
                "m8a_zone_l1": z0,
                "macro_block_br": br,
                "macro_block_bc": bc,
                "split_role": role,
                "eligible_for_ift_loss": False,
                "top_m_3dep_bilinear_m": round(t_m, 4),
                "top_m_3dep_bilinear_navd88_ft": round(t_ft, 3),
                "well_depth_ft": _opt_float(row.get("well_depth_ft")),
                "screen_top_ft": _opt_float(row.get("screen_top_ft")),
                "screen_bot_ft": _opt_float(row.get("screen_bot_ft")),
                "head_navd88_ft": h_navd88,
                "head_navd88_m": round(h_navd88 * FT_TO_M, 4) if h_navd88 is not None else None,
                "dtw_ft": dtw_ft,
                "reported_swl_bgs_ft": rep_swl,
                "head_source": ph["source"] if ph else "none_in_pdf_transducer_timeseries",
                "pumping_T_ft2_day_min": ap.get("T_ft2_day_min"),
                "pumping_T_ft2_day_max": ap.get("T_ft2_day_max"),
                "pumping_K_ft_day_min": ap.get("K_ft_day_min"),
                "pumping_K_ft_day_max": ap.get("K_ft_day_max"),
                "historical_decline_ft": _opt_float(dec["decline_ft"]) if dec is not None else None,
                "historical_decline_period": str(dec["comparison_period"]) if dec is not None else None,
                "nitrate_mg_l": _opt_float(wq["nitrate_mg_l"]) if wq is not None else None,
                "notes": str(row["notes"]).strip() if pd.notna(row["notes"]) else "",
                **make_provenance(
                    original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                    datum_shift_ft=0.0,
                    datum_method=DATUM_METHOD_KELLY_NAVD88,
                    source_study_id="grte_kelly_2026",
                    source_dataset="kelly_sites_and_demand_p06_20_25+p21_22_26_32_34_35_36_40_42",
                    source_pdf=KELLY_PDF_BASENAME,
                    source_pages="; ".join(pages),
                ),
            }
            assert_record_provenance(wrec, f"kelly_well:{sid}")
            kelly_wells.append(wrec)
        else:
            wq = wq_by_id.get(sid)
            srec = {
                "site_id": sid,
                "site_name": str(row["site_name"]).strip(),
                "site_type": stype,
                "utm_e_m": round(ux, 2),
                "utm_n_m": round(uy, 2),
                "lon": round(float(row["lon"]), 6),
                "lat": round(float(row["lat"]), 6),
                "grid_row": r,
                "grid_col": c,
                "macro_block_br": br,
                "macro_block_bc": bc,
                "split_role": role,
                "top_m_3dep_bilinear_navd88_ft": round(t_ft, 3),
                "nitrate_mg_l": _opt_float(wq["nitrate_mg_l"]) if wq is not None else None,
                "notes": str(row["notes"]).strip() if pd.notna(row["notes"]) else "",
                **make_provenance(
                    original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                    datum_shift_ft=0.0,
                    datum_method=DATUM_METHOD_KELLY_NAVD88,
                    source_study_id="grte_kelly_2026",
                    source_dataset="kelly_sites_and_demand_p06_20_25",
                    source_pdf=KELLY_PDF_BASENAME,
                    source_pages="pp. 6, 20, 41-42",
                ),
            }
            assert_record_provenance(srec, f"kelly_sw:{sid}")
            kelly_sw_sites.append(srec)

    assert {w["well_id"] for w in kelly_wells} == EXPECTED_KELLY_WELLS
    assert all(w["split_role"] == "outer_test" for w in kelly_wells)

    # Water-quality & nitrate benchmarks (all 10 records)
    wq_benchmarks: list[dict[str, Any]] = []
    for _, r in wq_df.iterrows():
        rec = {
            "bar_index": int(r["bar_index"]),
            "source_id": str(r["source_id"]).strip(),
            "source_label": str(r["source_label"]).strip(),
            "category": str(r["category"]).strip(),
            "data_origin": str(r["data_origin"]).strip(),
            "nitrate_mg_l": float(r["nitrate_mg_l"]),
            "nitrate_mg_l_vector_raw": float(r["nitrate_mg_l_vector_raw"]),
            "epa_mcl_mg_l": float(r["epa_mcl_mg_l"]),
            "exceeds_mcl": bool(r["exceeds_mcl"]),
            "notes": str(r["notes"]).strip(),
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="water_quality_and_nitrate_p40_41_42",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="pp. 40-42",
            ),
        }
        assert_record_provenance(rec, f"kelly_wq:{rec['source_id']}")
        wq_benchmarks.append(rec)

    # Historical well declines (all 4 records)
    decline_records: list[dict[str, Any]] = []
    for _, r in declines_df.iterrows():
        rec = {
            "well_id": str(r["well_id"]).strip(),
            "well_name": str(r["well_name"]).strip(),
            "drilled_year": int(r["drilled_year"]),
            "is_nearby_proxy": bool(r["is_nearby_proxy"]),
            "decline_ft": float(r["decline_ft"]),
            "comparison_period": str(r["comparison_period"]).strip(),
            "notes": str(r["notes"]).strip(),
            **make_provenance(
                original_datum="DTW_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="well_construction_declines_p22",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="p. 22",
            ),
        }
        assert_record_provenance(rec, f"kelly_decline:{rec['well_id']}")
        decline_records.append(rec)

    # Bonney-to-School head drop benchmark
    bh_h = pre_pump_heads["NPS-BH-65"]["head_navd88_ft"]
    sch2_h = pre_pump_heads["KELLY-SCH-2"]["head_navd88_ft"]
    sch3_h = pre_pump_heads["KELLY-SCH-3"]["head_navd88_ft"]
    bonney_to_school_drop = {
        "nps_bh_65_head_navd88_ft": bh_h,
        "kelly_sch_2_head_navd88_ft": sch2_h,
        "kelly_sch_3_head_navd88_ft": sch3_h,
        "drop_to_sch2_ft": round(bh_h - sch2_h, 2),
        "drop_to_sch3_ft": round(bh_h - sch3_h, 2),
        "mean_drop_ft": round(bh_h - 0.5 * (sch2_h + sch3_h), 2),
    }

    # Gros Ventre Gerber et al. (2012) USGS SIR 2012-5178 7-reach Oct 2008 seepage targets
    # (Streamflow seepage is a regional USGS surface-water flux benchmark, NOT a Kelly well!)
    reaches_out: list[dict[str, Any]] = []
    for _, r in gerber_df.iterrows():
        sd = _opt_float(r.get("stream_delta_cfs"))
        rgt = _opt_float(r.get("reach_group_total_cfs"))
        rec = {
            "reach_id": str(r["reach_id"]).strip(),
            "upstream_site": str(r["upstream_site"]).strip(),
            "downstream_site": str(r["downstream_site"]).strip(),
            "survey_date": str(r["survey_date"]).strip(),
            "stream_delta_cfs": sd,
            "mf6_q_riv_target_cfs": (-sd if sd is not None else None),
            "stream_delta_cfs_per_mi": _opt_float(r.get("stream_delta_cfs_per_mi")),
            "flow_regime": str(r["flow_regime"]).strip(),
            "reach_group_total_cfs": rgt,
            "mf6_group_q_riv_target_cfs": (-rgt if rgt is not None else None),
            "m8a_chainage_start": float(r["m8a_chainage_start"]),
            "m8a_chainage_end": float(r["m8a_chainage_end"]),
            "notes": str(r["notes"]).strip(),
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="gros_ventre_seepage_gerber2012_p19",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="p. 19 (citing USGS SIR 2012-5178, Gerber et al., 2012)",
            ),
        }
        assert_record_provenance(rec, f"gerber_reach:{rec['reach_id']}")
        reaches_out.append(rec)

    emp_gv_ref = None
    if RIVER_VAL_JSON.exists():
        emp_list = json.loads(RIVER_VAL_JSON.read_text(encoding="utf-8"))
        for item in emp_list:
            if "Gros Ventre" in str(item.get("reach", "")):
                emp_gv_ref = item
                break

    # Three physical M9 sub-reach calibration targets (convention: q_riv > 0 losing stream -> aquifer,
    # q_riv < 0 gaining stream <- aquifer)
    regime_targets = [
        {
            "regime_id": "gv_upstream_canyon",
            "label": "Gros Ventre Upstream Canyon (Site 1 -> Kelly USGS 13014500)",
            "gid": 3,
            "chainage_start": 0.0,
            "chainage_end": 0.3956,
            "flow_regime": "gaining",
            "observed_stream_delta_cfs": 43.0,
            "mf6_q_riv_target_cfs": -43.0,
            "acceptance_band_stream_delta_cfs": [20.0, 65.0],
            "acceptance_band_mf6_q_riv_cfs": [-65.0, -20.0],
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="gros_ventre_seepage_gerber2012_p19",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="p. 19",
            ),
        },
        {
            "regime_id": "gv_kelly_to_zenith_fan",
            "label": "Gros Ventre Kelly-to-Zenith Alluvial Fan (Sites 2->7; Sites 3->6 -97 cfs + Sites 6->7 -22 cfs)",
            "gid": 3,
            "chainage_start": 0.3956,
            "chainage_end": 0.8406,
            "flow_regime": "losing",
            "observed_stream_delta_cfs": -119.0,
            "subreach_breakdown_cfs": {"sites_3_to_6_ch_0.3956_0.68": -97.0, "sites_6_to_7_ch_0.68_0.8406": -22.0},
            "mf6_q_riv_target_cfs": 119.0,
            "acceptance_band_stream_delta_cfs": [-145.0, -90.0],
            "acceptance_band_mf6_q_riv_cfs": [90.0, 145.0],
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="gros_ventre_seepage_gerber2012_p19",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="p. 19",
            ),
        },
        {
            "regime_id": "gv_zenith_sill",
            "label": "Gros Ventre Zenith Structural Sill to Snake Confluence (Sites 7->8)",
            "gid": 3,
            "chainage_start": 0.8406,
            "chainage_end": 1.0,
            "flow_regime": "gaining",
            "observed_stream_delta_cfs": 42.0,
            "mf6_q_riv_target_cfs": -42.0,
            "acceptance_band_stream_delta_cfs": [20.0, 60.0],
            "acceptance_band_mf6_q_riv_cfs": [-60.0, -20.0],
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="gros_ventre_seepage_gerber2012_p19",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="p. 19",
            ),
        },
    ]

    return {
        "kelly_wells": kelly_wells,
        "kelly_sw_sites": kelly_sw_sites,
        "wq_benchmarks": wq_benchmarks,
        "decline_records": decline_records,
        "aquifer_props": aquifer_props,
        "bonney_to_school_drop": bonney_to_school_drop,
        "gerber_reaches": reaches_out,
        "gerber_regimes": regime_targets,
        "empirical_reach_balance_ref": emp_gv_ref,
    }


# ---------------------------------------------------------------------------
# Main Export Pipeline
# ---------------------------------------------------------------------------

WB_WELL_CSV_FIELDS = [
    "well_id", "permit_no", "split_role", "eligible_for_ift_loss",
    "macro_block_br", "macro_block_bc", "grid_row", "grid_col",
    "utm_e_m", "utm_n_m", "lon", "lat", "active_grid_cell", "m8a_zone_l1",
    "surface_elev_ngvd29_ft", "top_m_3dep_bilinear_m", "top_m_3dep_bilinear_navd88_ft",
    "local_dem_shift_ft", "regional_datum_shift_ft", "well_depth_ft",
    "dtw_ft", "dtw_source", "highest_dtw_ft", "lowest_dtw_ft", "seasonal_range_ft",
    "head_ngvd29_ft", "head_navd88_ft", "head_navd88_m",
    "head_navd88_regional_ft", "head_navd88_regional_m",
    "head_highest_navd88_ft", "head_lowest_navd88_ft",
    "head_highest_navd88_regional_ft", "head_lowest_navd88_regional_ft",
    "in_app_d", "appd_n_obs", "appd_dtw_median_ft", "appd_dtw_mean_ft",
    "appd_dtw_min_ft", "appd_dtw_max_ft", "appd_10yr_range_ft",
    "appd_annual_swing_median_ft", "appd_annual_swing_mean_ft", "appd_n_complete_years",
    "regional_datum_method",
    *MANDATORY_PROVENANCE_KEYS,
]

KELLY_WELL_CSV_FIELDS = [
    "well_id", "site_name", "site_type", "aquifer_unit",
    "split_role", "eligible_for_ift_loss",
    "macro_block_br", "macro_block_bc", "grid_row", "grid_col",
    "utm_e_m", "utm_n_m", "lon", "lat", "active_grid_cell", "m8a_zone_l1",
    "top_m_3dep_bilinear_m", "top_m_3dep_bilinear_navd88_ft",
    "well_depth_ft", "screen_top_ft", "screen_bot_ft",
    "head_navd88_ft", "head_navd88_m", "dtw_ft", "reported_swl_bgs_ft", "head_source",
    "pumping_T_ft2_day_min", "pumping_T_ft2_day_max",
    "pumping_K_ft_day_min", "pumping_K_ft_day_max",
    "historical_decline_ft", "historical_decline_period", "nitrate_mg_l", "notes",
    *MANDATORY_PROVENANCE_KEYS,
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NAVD88-ported M9 calibration and blind holdout datasets.")
    parser.add_argument("--grid-npz", type=Path, default=GRID_NPZ_DEFAULT)
    parser.add_argument("--cal-out-dir", type=Path, default=CAL_OUT_DIR_DEFAULT)
    parser.add_argument("--holdout-out-dir", type=Path, default=HOLDOUT_OUT_DIR_DEFAULT)
    args = parser.parse_args()

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Pre-run SHA-256 snapshot of untouched original study archives
    wb_hashes_before = snapshot_study_hashes(WB_STUDY_DIR)
    kelly_hashes_before = snapshot_study_hashes(KELLY_STUDY_DIR)
    print(
        f"[AUDIT] Captured pre-run SHA-256 digests: west_bank_2005={len(wb_hashes_before)} files, "
        f"grte_kelly_2026={len(kelly_hashes_before)} files"
    )

    # 2. Load read-only grid_3d.npz
    with np.load(args.grid_npz) as g:
        grid = {
            "xc": np.array(g["xc"]),
            "yc": np.array(g["yc"]),
            "top_m": np.array(g["top_m"]),
            "idomain": np.array(g["idomain"]),
            "zone_id": np.array(g["zone_id"]),
            "lon_grid": np.array(g["lon_grid"]),
            "lat_grid": np.array(g["lat_grid"]),
        }

    # 3. Process both studies
    wb = process_west_bank(grid)
    kel = process_kelly(grid)

    cal_dir: Path = args.cal_out_dir
    hold_dir: Path = args.holdout_out_dir
    cal_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    cal_hashes: dict[str, dict[str, Any]] = {}
    hold_hashes: dict[str, dict[str, Any]] = {}

    # -----------------------------------------------------------------------
    # A. Calibration Outputs (/hd2/data/powjh-water-map/inputs/m9_calibration/)
    # -----------------------------------------------------------------------
    wb_dev_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "M9 calibration/validation West Bank 2005 Dev wells ONLY (34 inner_train + 6 inner_val; 0 outer_test)",
            "split_contract": "macro_block_role_utm(4000m, EPSG:26912); strictly excludes all 10 outer_test West Bank wells and all 6 Kelly wells",
            "n_wells_total": len(wb["dev_wells"]),
            "n_inner_train": sum(1 for w in wb["dev_wells"] if w["split_role"] == "inner_train"),
            "n_inner_val": sum(1 for w in wb["dev_wells"] if w["split_role"] == "inner_val"),
            "n_outer_test": 0,
            "n_monthly_records": len(wb["dev_monthly"]),
            "n_cross_section_snapshots": len(wb["dev_cs"]),
            "datum_audit": wb["datum_audit"],
            "appendix_d_audit": wb["appd_dedup_audit"],
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=wb["shift_med_ft"],
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="west_bank_2005",
                source_dataset="west_bank_dev_calibration_navd88",
                source_pdf=WB_PDF_BASENAME,
                source_pages="pp. 14, 17, 24-48, 65, 68-92",
            ),
        },
        "wells": wb["dev_wells"],
        "monthly_dtw_series": wb["dev_monthly"],
        "cross_section_snapshots": wb["dev_cs"],
        "key_ift_gradient_targets": wb["key_ift_gradient_targets"],
        "inner_train_gradient_table_rows": wb["inner_train_grad_pairs"],
    }
    p_wb_dev_json = cal_dir / "west_bank_dev_calibration_navd88.json"
    p_wb_dev_csv = cal_dir / "west_bank_dev_calibration_navd88.csv"
    cal_hashes[p_wb_dev_json.name] = {
        "sha256": write_json_clean(p_wb_dev_json, wb_dev_payload),
        "n_wells": len(wb["dev_wells"]),
        "n_monthly_records": len(wb["dev_monthly"]),
        "n_cross_section_snapshots": len(wb["dev_cs"]),
    }
    cal_hashes[p_wb_dev_csv.name] = {
        "sha256": write_csv_clean(p_wb_dev_csv, wb["dev_wells"], WB_WELL_CSV_FIELDS),
        "n_rows": len(wb["dev_wells"]),
    }

    tucker_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "Tucker Ranch Reservoirs No. 23 & 24 (WSEO 10159Res / 10160Res) spillway DRN targets ported NGVD29 -> NAVD88 (+4.469 ft)",
            "drn_type": 4,
            "drn_type_label": "excavated_spillway_reservoir_drain",
            "exempt_from_drn_t3_scale": True,
            "n_reservoirs": len(wb["tucker_reservoirs"]),
            "n_drn_cells": len(wb["tucker_drn_cells"]),
            "datum_audit": wb["datum_audit"],
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=wb["shift_med_ft"],
                datum_method=DATUM_METHOD_REGIONAL_WB,
                source_study_id="west_bank_2005",
                source_dataset="tucker_ranch_reservoirs_drn_navd88",
                source_pdf=WB_PDF_BASENAME,
                source_pages="pp. 14, 29-31, 45-49, 52-53, 60",
            ),
        },
        "reservoirs": wb["tucker_reservoirs"],
        "drn_cells": wb["tucker_drn_cells"],
        "tct_b9_inner_train_reference": {
            "well_id": wb["tct_b9_dev_ref"]["well_id"],
            "split_role": wb["tct_b9_dev_ref"]["split_role"],
            "grid_row": wb["tct_b9_dev_ref"]["grid_row"],
            "grid_col": wb["tct_b9_dev_ref"]["grid_col"],
            "jun_1998_dtw_ft": 8.34,
            "nov_1998_dtw_ft": 12.23,
            "appc_dtw_range_ft": [wb["tct_b9_dev_ref"]["highest_dtw_ft"], wb["tct_b9_dev_ref"]["lowest_dtw_ft"]],
            "b9_to_b10_gradient_target_ft_per_1000ft": [1.4, 3.3],
        },
    }
    p_tucker = cal_dir / "tucker_ranch_reservoirs_drn_navd88.json"
    cal_hashes[p_tucker.name] = {
        "sha256": write_json_clean(p_tucker, tucker_payload),
        "n_reservoirs": len(wb["tucker_reservoirs"]),
        "n_drn_cells": len(wb["tucker_drn_cells"]),
    }

    gerber_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "Gros Ventre River 7-reach Oct 22 2008 synoptic seepage run (Gerber et al., 2012, USGS SIR 2012-5178) for M9 3-regime river seepage physics (K-05); zero Kelly groundwater well data included",
            "sign_conventions": {
                "stream_delta_cfs": "+ gaining stream (groundwater discharging into river), - losing stream (river recharging aquifer)",
                "mf6_q_riv_target_cfs": "+ river recharging aquifer (losing reach), - groundwater discharging into river (gaining reach)",
            },
            "net_kelly_to_mouth_stream_delta_cfs": -77.0,
            "net_kelly_to_mouth_mf6_q_riv_cfs": 77.0,
            "n_reaches": len(kel["gerber_reaches"]),
            "n_regimes": len(kel["gerber_regimes"]),
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="gros_ventre_gerber2012_seepage_targets",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="p. 19 (citing USGS SIR 2012-5178, Gerber et al., 2012)",
            ),
        },
        "regime_targets": kel["gerber_regimes"],
        "reaches_7": kel["gerber_reaches"],
        "empirical_reach_balance_cross_reference": kel["empirical_reach_balance_ref"],
    }
    p_gerber = cal_dir / "gros_ventre_gerber2012_seepage_targets.json"
    cal_hashes[p_gerber.name] = {
        "sha256": write_json_clean(p_gerber, gerber_payload),
        "n_reaches": len(kel["gerber_reaches"]),
        "n_regimes": len(kel["gerber_regimes"]),
    }

    # -----------------------------------------------------------------------
    # B. Sealed Holdout Vault (/hd2/data/powjh-water-map/eval_vault/studies_holdout_navd88/)
    # -----------------------------------------------------------------------
    wb_outer_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED BLIND HOLDOUT: 10 outer_test 4 km block West Bank wells (incl. entire 6-well Village Flats TCT-C1..C6 transect). Strictly off-limits to M9 training/calibration.",
            "sealed_holdout": True,
            "n_wells": len(wb["outer_wells"]),
            "n_monthly_records": len(wb["outer_monthly"]),
            "n_cross_section_snapshots": len(wb["outer_cs"]),
            "village_flats_summary": wb["village_flats_outer_summary"],
            "datum_audit": wb["datum_audit"],
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=wb["shift_med_ft"],
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="west_bank_2005",
                source_dataset="west_bank_outer_holdout_navd88",
                source_pdf=WB_PDF_BASENAME,
                source_pages="pp. 24-48, 65, 68-92",
            ),
        },
        "wells": wb["outer_wells"],
        "monthly_dtw_series": wb["outer_monthly"],
        "cross_section_snapshots": wb["outer_cs"],
    }
    p_wb_out_json = hold_dir / "west_bank_outer_holdout_navd88.json"
    p_wb_out_csv = hold_dir / "west_bank_outer_holdout_navd88.csv"
    hold_hashes[p_wb_out_json.name] = {
        "sha256": write_json_clean(p_wb_out_json, wb_outer_payload),
        "n_wells": len(wb["outer_wells"]),
        "n_monthly_records": len(wb["outer_monthly"]),
        "n_cross_section_snapshots": len(wb["outer_cs"]),
    }
    hold_hashes[p_wb_out_csv.name] = {
        "sha256": write_csv_clean(p_wb_out_csv, wb["outer_wells"], WB_WELL_CSV_FIELDS),
        "n_rows": len(wb["outer_wells"]),
    }

    kelly_outer_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED BLIND HOLDOUT: ALL 6 GRTE Kelly 2026 wells + WQ/nitrate/declines/pumping-test K benchmarks (100% outer_test block br=1, bc=6). Strictly off-limits to M9 training/calibration.",
            "sealed_holdout": True,
            "n_wells": len(kel["kelly_wells"]),
            "n_outer_test": sum(1 for w in kel["kelly_wells"] if w["split_role"] == "outer_test"),
            "n_wq_benchmarks": len(kel["wq_benchmarks"]),
            "n_historical_declines": len(kel["decline_records"]),
            "datum_verification": (
                "Verified already in NAVD88 (datum_shift_ft = 0.0): TW2 3DEP 6,665.15 ft minus pre-pumping head "
                "6,624.15 ft = 41.0 ft DTW matching reported ~42 ft SWL; NPS-BH-65 6,623.22-6,623.62 ft; "
                "USGS-13014500 alt_datum_cd = NAVD88."
            ),
            **make_provenance(
                original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_KELLY_NAVD88,
                source_study_id="grte_kelly_2026",
                source_dataset="kelly_2026_outer_holdout_navd88",
                source_pdf=KELLY_PDF_BASENAME,
                source_pages="pp. 6, 20-22, 25-26, 31-36, 40-42",
            ),
        },
        "wells": kel["kelly_wells"],
        "surface_water_sites": kel["kelly_sw_sites"],
        "bonney_to_school_head_drop": kel["bonney_to_school_drop"],
        "aquifer_hydraulic_properties": kel["aquifer_props"],
        "historical_declines": kel["decline_records"],
        "water_quality_benchmarks": kel["wq_benchmarks"],
    }
    p_kel_out_json = hold_dir / "kelly_2026_outer_holdout_navd88.json"
    p_kel_out_csv = hold_dir / "kelly_2026_outer_holdout_navd88.csv"
    hold_hashes[p_kel_out_json.name] = {
        "sha256": write_json_clean(p_kel_out_json, kelly_outer_payload),
        "n_wells": len(kel["kelly_wells"]),
        "n_wq_benchmarks": len(kel["wq_benchmarks"]),
    }
    hold_hashes[p_kel_out_csv.name] = {
        "sha256": write_csv_clean(p_kel_out_csv, kel["kelly_wells"], KELLY_WELL_CSV_FIELDS),
        "n_rows": len(kel["kelly_wells"]),
    }

    wb_full50_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "Post-hoc evaluation ONLY: All 50 NAVD88-ported West Bank wells tagged with split_role (34 inner_train, 6 inner_val, 10 outer_test) for WB-01..WB-12 reporting alongside separate outer_test vs dev metrics.",
            "sealed_eval_only": True,
            "n_wells_total": len(wb["all_wells"]),
            "split_counts": {
                "inner_train": sum(1 for w in wb["all_wells"] if w["split_role"] == "inner_train"),
                "inner_val": sum(1 for w in wb["all_wells"] if w["split_role"] == "inner_val"),
                "outer_test": sum(1 for w in wb["all_wells"] if w["split_role"] == "outer_test"),
            },
            "datum_audit": wb["datum_audit"],
            "appendix_d_audit": wb["appd_dedup_audit"],
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=wb["shift_med_ft"],
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="west_bank_2005",
                source_dataset="west_bank_full50_tagged_eval_navd88",
                source_pdf=WB_PDF_BASENAME,
                source_pages="pp. 24-48, 65, 68-92",
            ),
        },
        "wells": wb["all_wells"],
        "monthly_dtw_series": wb["all_monthly"],
        "cross_section_snapshots": wb["all_cs"],
    }
    p_wb_full_json = hold_dir / "west_bank_full50_tagged_eval_navd88.json"
    p_wb_full_csv = hold_dir / "west_bank_full50_tagged_eval_navd88.csv"
    hold_hashes[p_wb_full_json.name] = {
        "sha256": write_json_clean(p_wb_full_json, wb_full50_payload),
        "n_wells": len(wb["all_wells"]),
        "n_monthly_records": len(wb["all_monthly"]),
        "n_cross_section_snapshots": len(wb["all_cs"]),
    }
    hold_hashes[p_wb_full_csv.name] = {
        "sha256": write_csv_clean(p_wb_full_csv, wb["all_wells"], WB_WELL_CSV_FIELDS),
        "n_rows": len(wb["all_wells"]),
    }

    # -----------------------------------------------------------------------
    # C. Post-run SHA-256 Immutability Verification & Manifests
    # -----------------------------------------------------------------------
    wb_hashes_after = snapshot_study_hashes(WB_STUDY_DIR)
    kelly_hashes_after = snapshot_study_hashes(KELLY_STUDY_DIR)
    assert wb_hashes_before == wb_hashes_after, "MUTATION DETECTED in studies/west_bank_2005!"
    assert kelly_hashes_before == kelly_hashes_after, "MUTATION DETECTED in studies/grte_kelly_2026!"

    dev_well_ids = sorted(w["well_id"] for w in wb["dev_wells"])
    outer_wb_well_ids = sorted(w["well_id"] for w in wb["outer_wells"])
    kelly_well_ids = sorted(w["well_id"] for w in kel["kelly_wells"])

    split_audit = {
        "block_size_m": BLOCK_M,
        "hash_scheme": "jh_macro4km_{br}_{bc} (MD5 uint32 LE % 20: <5 outer_test, <8 inner_val, >=8 inner_train)",
        "west_bank_inner_train_ids": sorted(w["well_id"] for w in wb["dev_wells"] if w["split_role"] == "inner_train"),
        "west_bank_inner_val_ids": sorted(w["well_id"] for w in wb["dev_wells"] if w["split_role"] == "inner_val"),
        "west_bank_outer_test_ids": outer_wb_well_ids,
        "kelly_outer_test_ids": kelly_well_ids,
        "dev_vs_outer_overlap_count": len(set(dev_well_ids) & (set(outer_wb_well_ids) | set(kelly_well_ids))),
        "outer_test_wells_in_calibration_dir": 0,
        "kelly_wells_in_calibration_dir": 0,
        "disjoint_verified": True,
    }
    assert split_audit["dev_vs_outer_overlap_count"] == 0

    original_study_sha256 = {
        **wb_hashes_after,
        **kelly_hashes_after,
    }

    cal_manifest = {
        "generated_at": now_utc,
        "manifest_type": "m9_calibration_inputs",
        "original_studies_immutable_verified": True,
        "zero_outer_test_leakage_verified": True,
        "split_audit": split_audit,
        "west_bank_datum_audit": wb["datum_audit"],
        "outputs": cal_hashes,
        "original_study_input_sha256": original_study_sha256,
        **make_provenance(
            original_datum="NGVD29",
            datum_shift_ft=wb["shift_med_ft"],
            datum_method=DATUM_METHOD_3DEP_DTW,
            source_study_id="west_bank_2005",
            source_dataset="calibration_manifest",
            source_pdf=WB_PDF_BASENAME,
            source_pages="pp. 14, 17, 24-48, 65, 68-92; Kelly p. 19 (Gerber 2012 seepage)",
        ),
    }
    write_json_clean(cal_dir / "calibration_manifest.json", cal_manifest)

    hold_manifest = {
        "generated_at": now_utc,
        "manifest_type": "m9_sealed_blind_holdout_vault",
        "original_studies_immutable_verified": True,
        "zero_outer_test_leakage_verified": True,
        "split_audit": split_audit,
        "west_bank_datum_audit": wb["datum_audit"],
        "kelly_datum_audit": {
            "datum_shift_ft": 0.0,
            "original_datum": "NAVD88_VERIFIED_UNSTATED_IN_PDF",
            "target_datum": "NAVD88",
            "datum_method": DATUM_METHOD_KELLY_NAVD88,
            "tw2_3dep_minus_prepump_dtw_ft": next(w["dtw_ft"] for w in kel["kelly_wells"] if w["well_id"] == "TW2"),
            "tw2_reported_swl_ft": 42.0,
        },
        "outputs": hold_hashes,
        "original_study_input_sha256": original_study_sha256,
        **make_provenance(
            original_datum="NAVD88_VERIFIED_UNSTATED_IN_PDF",
            datum_shift_ft=0.0,
            datum_method=DATUM_METHOD_KELLY_NAVD88,
            source_study_id="grte_kelly_2026",
            source_dataset="holdout_manifest",
            source_pdf=KELLY_PDF_BASENAME,
            source_pages="West Bank pp. 24-48, 65, 68-92; Kelly pp. 6, 20-22, 25-26, 31-36, 40-42",
        ),
    }
    write_json_clean(hold_dir / "holdout_manifest.json", hold_manifest)

    print(f"[DONE] Calibration outputs written to {cal_dir}: {list(cal_hashes.keys()) + ['calibration_manifest.json']}")
    print(f"[DONE] Holdout outputs written to {hold_dir}: {list(hold_hashes.keys()) + ['holdout_manifest.json']}")
    print(
        f"[OK] West Bank shift={wb['shift_med_ft']:+.3f} ft (IQR {wb['datum_audit']['iqr_ft']}), "
        f"Dev={len(wb['dev_wells'])} (34 train, 6 val), Outer={len(wb['outer_wells'])}, "
        f"Kelly Outer={len(kel['kelly_wells'])}/6, Tucker DRN cells={len(wb['tucker_drn_cells'])}, "
        f"Gerber reaches={len(kel['gerber_reaches'])}, SHA-256 immutability=PASS"
    )


if __name__ == "__main__":
    main()
