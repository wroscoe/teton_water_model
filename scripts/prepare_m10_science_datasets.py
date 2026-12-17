#!/home/dev/.venv/bin/python
"""Prepare NAVD88-ported M10 generalizable physical priors and sealed Tier A
virgin blind holdouts from the 6 newly extracted M10 study archives with full
9-key provenance, SHA-256 immutability audits across all 8 study folders, and
mathematically verified zero-leakage partitioning.

STRICT IMMUTABILITY CONTRACT:
  All 8 study archives under /hd2/data/powjh-water-map/studies/:
    - grte_kelly_2026 (untouched existing)
    - west_bank_2005  (untouched existing)
    - usgs_fish_creek_2005_2009
    - usgs_jac_2025_5006
    - usgs_teton_county_1995
    - usgs_fish_creek_nutrients_2013_2016
    - tcd_flat_creek_transfers_2019
    - tcd_septic_and_hoback_csm_2022_2024
  are opened strictly read-only and verified via pre/post SHA-256 digests.

OUTPUTS:
  1. Physical Priors & Forcing (/hd2/data/powjh-water-map/inputs/m10_science_priors/):
     - streambed_and_upper_seepage_priors.json
     - surface_water_transfers_and_diversions.json
     - basin_thickness_and_stratigraphy_priors.json
     - vadose_nitrogen_and_source_priors.json
     - priors_manifest.json

  2. Sealed Tier A Virgin Blind Holdouts (/hd2/data/powjh-water-map/eval_vault/m10_virgin_holdout_navd88/):
     - jac_sir2025_5006_wy2016_2020_holdout_navd88.{json,csv}
     - fish_creek_lower_seepage_and_2006_flux_holdout_navd88.{json,csv}
     - wrir95_4204_outer4km_wells_holdout_navd88.{json,csv}
     - fish_creek_sir2013_5117_gw_nitrate_holdout_navd88.{json,csv}
     - corrected_reach_balance_2016_2026_holdout_navd88.json
     - virgin_holdout_manifest.json

Zero PII, zero forbidden surnames, zero emojis, zero /hd2/ host path leaks.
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
# Paths, Constants & Provenance Contract
# ---------------------------------------------------------------------------
STUDIES_ROOT = Path("/hd2/data/powjh-water-map/studies")
GRID_NPZ_DEFAULT = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
FORCING_RAW_DIR = Path("/hd2/cache/powjh-water-map/mf6/forcing/raw")

PRIORS_OUT_DEFAULT = Path("/hd2/data/powjh-water-map/inputs/m10_science_priors")
VIRGIN_OUT_DEFAULT = Path("/hd2/data/powjh-water-map/eval_vault/m10_virgin_holdout_navd88")

ALL_8_STUDIES = (
    "grte_kelly_2026",
    "west_bank_2005",
    "usgs_fish_creek_2005_2009",
    "usgs_jac_2025_5006",
    "usgs_teton_county_1995",
    "usgs_fish_creek_nutrients_2013_2016",
    "tcd_flat_creek_transfers_2019",
    "tcd_septic_and_hoback_csm_2022_2024",
)

# Canonical UTM 12N 4 km spatial block hash (exact match to build_mf6_gwf.py & prepare_m9_study_datasets.py)
X_MIN_GRID = 504500.0
Y_MAX_GRID = 4837000.0
BLOCK_M = 4000.0

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT = 4.469  # Verified across 50 West Bank wells in M9 audit

DATUM_METHOD_NATIVE_NAVD88 = "stated_native_navd88"
DATUM_METHOD_3DEP_DTW = "3dep_navd88_bilinear_minus_invariant_dtw"
DATUM_METHOD_REGIONAL_NGVD29 = "ngvd29_plus_empirical_3dep_median_shift_4.469ft"
DATUM_METHOD_INVARIANT = "invariant_flux_or_concentration_anchored_to_3dep_navd88_grid"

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


# ---------------------------------------------------------------------------
# Security, Provenance, Hashing & Grid Helpers
# ---------------------------------------------------------------------------

def assert_clean_text(text: str, context: str) -> None:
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
    if "/hd2/" in text:
        raise AssertionError(f"Host path '/hd2/' leaked in {context}")
    if "/srv/work/" in text:
        raise AssertionError(f"Host path '/srv/work/' leaked in {context}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_all_8_studies() -> dict[str, str]:
    digests: dict[str, str] = {}
    for slug in ALL_8_STUDIES:
        sdir = STUDIES_ROOT / slug
        assert sdir.exists(), f"Expected study folder missing: {slug}"
        for ext in ("*.csv", "*.json"):
            for p in sorted(sdir.rglob(ext)):
                digests[str(p.relative_to(STUDIES_ROOT))] = sha256_file(p)
    return digests


def macro_block_role_utm(x_m: float, y_m: float, block_m: float = BLOCK_M) -> tuple[str, int, int]:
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
            raise AssertionError(f"Missing provenance key '{k}' in {ctx}")
    if rec["target_datum"] != "NAVD88":
        raise AssertionError(f"Expected target_datum='NAVD88' in {ctx}, got {rec['target_datum']}")
    if rec["pii_free"] is not True:
        raise AssertionError(f"Expected pii_free=True in {ctx}")
    if "/" in str(rec["source_pdf"]):
        raise AssertionError(f"source_pdf contains path separator in {ctx}: {rec['source_pdf']}")


def write_json_clean(path: Path, payload: Any) -> str:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    assert_clean_text(text, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def write_csv_clean(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, float) and not math.isfinite(v):
                    v = ""
                clean[k] = "" if v is None else v
            w.writerow(clean)
    text = tmp.read_text(encoding="utf-8")
    assert_clean_text(text, path.name)
    tmp.replace(path)
    return sha256_file(path)


def _opt_float(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


def _load_study_json(study_id: str, ds_slug: str) -> dict[str, Any]:
    p = STUDIES_ROOT / study_id / "datasets" / f"{ds_slug}.json"
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Fish Creek 2005-2009 Partition (R1-R3 & 2005 -> Priors; R4-R6 & 2006 -> Virgin)
# ---------------------------------------------------------------------------
def process_fish_creek_2005_2009(grid: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    seep_raw = _load_study_json("usgs_fish_creek_2005_2009", "seepage_runs_aug_nov_2004")["records"]
    vs2dh_raw = _load_study_json("usgs_fish_creek_2005_2009", "vs2dh_streambed_hydraulic_params")["records"]
    flux_raw = _load_study_json("usgs_fish_creek_2005_2009", "monthly_streambed_fluxes_2005_2006")["records"]

    # Enrich streambed anisotropy rules (priors only)
    vs2dh_priors: list[dict[str, Any]] = []
    for r in vs2dh_raw:
        rr, cc = utm_to_rc(xc, yc, r["utm_e_m"], r["utm_n_m"])
        t_m = bilinear_sample(top_m, xc, yc, r["utm_e_m"], r["utm_n_m"])
        rec = {
            **r,
            "grid_row": rr,
            "grid_col": cc,
            "top_m_3dep_bilinear_navd88_ft": round(t_m * M_TO_FT, 3) if math.isfinite(t_m) else None,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_fish_creek_2005_2009",
                source_dataset="vs2dh_streambed_hydraulic_params",
                source_pdf="usgs_sir_2009_5160.pdf",
                source_pages="pp. 24, 27",
            ),
        }
        assert_record_provenance(rec, f"vs2dh:{r['cross_section_id']}")
        vs2dh_priors.append(rec)

    seep_priors: list[dict[str, Any]] = []
    seep_virgin: list[dict[str, Any]] = []
    for r in seep_raw:
        rr, cc = utm_to_rc(xc, yc, r["mid_utm_e_m"], r["mid_utm_n_m"])
        t_m = bilinear_sample(top_m, xc, yc, r["mid_utm_e_m"], r["mid_utm_n_m"])
        rec = {
            **r,
            "grid_row": rr,
            "grid_col": cc,
            "top_m_3dep_bilinear_navd88_ft": round(t_m * M_TO_FT, 3) if math.isfinite(t_m) else None,
            "split_partition": "priors_reaches_1_3" if r["reach_id"] in ("R1", "R2", "R3") else "virgin_holdout_reaches_4_6",
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_fish_creek_2005_2009",
                source_dataset="seepage_runs_aug_nov_2004",
                source_pdf="usgs_sir_2005_5133.pdf",
                source_pages=f"p. {r['source_page']}",
            ),
        }
        assert_record_provenance(rec, f"seep:{r['record_id']}")
        if r["reach_id"] in ("R1", "R2", "R3"):
            seep_priors.append(rec)
        else:
            seep_virgin.append(rec)

    flux_priors_2005: list[dict[str, Any]] = []
    flux_virgin_2006: list[dict[str, Any]] = []
    for r in flux_raw:
        rr, cc = utm_to_rc(xc, yc, r["utm_e_m"], r["utm_n_m"])
        t_m = bilinear_sample(top_m, xc, yc, r["utm_e_m"], r["utm_n_m"])
        is_2006 = str(r["year_month"]) >= "2006-01"
        rec = {
            **r,
            "grid_row": rr,
            "grid_col": cc,
            "top_m_3dep_bilinear_navd88_ft": round(t_m * M_TO_FT, 3) if math.isfinite(t_m) else None,
            "primary_holdout_section": bool(is_2006 and r["cross_section_id"] in ("resors_bridge", "wilson")),
            "split_partition": "virgin_holdout_2006" if is_2006 else "priors_2005",
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_fish_creek_2005_2009",
                source_dataset="monthly_streambed_fluxes_2005_2006",
                source_pdf="usgs_sir_2009_5160.pdf",
                source_pages="p. 41",
            ),
        }
        assert_record_provenance(rec, f"flux:{r['record_id']}")
        if is_2006:
            flux_virgin_2006.append(rec)
        else:
            flux_priors_2005.append(rec)

    assert len(seep_priors) == 6 and len(seep_virgin) == 6
    assert all(r["reach_id"] in ("R1", "R2", "R3") for r in seep_priors)
    assert all(r["reach_id"] in ("R4", "R5", "R6") for r in seep_virgin)
    assert all(r["year_month"] < "2006-01" for r in flux_priors_2005)
    assert all(r["year_month"] >= "2006-01" for r in flux_virgin_2006)

    priors_part = {
        "vs2dh_streambed_params": vs2dh_priors,
        "anisotropy_slope_facies_rule": {
            "high_gradient_cobble_kv_kh": 1.0,
            "mid_gradient_gravel_kv_kh": 0.20,
            "low_gradient_silty_qfp_kv_kh": 0.05,
            "floodplain_soil_cap_k_m_s": 1.0e-8,
            "floodplain_soil_cap_k_m_d": round(1.0e-8 * 86400.0, 6),
            "streambed_porosity": 0.35,
        },
        "upper_seepage_reaches_1_3_2004": seep_priors,
        "monthly_fluxes_2005_jun_dec": flux_priors_2005,
    }
    virgin_part = {
        "lower_seepage_reaches_4_6_2004": seep_virgin,
        "monthly_fluxes_2006_all_sections": flux_virgin_2006,
        "monthly_fluxes_2006_resors_and_wilson": [r for r in flux_virgin_2006 if r["primary_holdout_section"]],
    }
    return priors_part, virgin_part


# ---------------------------------------------------------------------------
# 2. USGS SIR 2025-5006 JAC Partition (WY 2011-2015 -> Priors; WY 2016-2020 -> Virgin)
# ---------------------------------------------------------------------------
def process_jac_2025_5006(grid: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    idom0 = grid["idomain"][0]
    wells_raw = _load_study_json("usgs_jac_2025_5006", "jha_wells_construction_table1_1")["records"]
    wl_raw = _load_study_json("usgs_jac_2025_5006", "jha_water_levels_2011_2020_table1_2")["records"]
    grad_raw = _load_study_json("usgs_jac_2025_5006", "jha_gradients_azimuths_velocities_table1_6")["records"]
    wq_raw = _load_study_json("usgs_jac_2025_5006", "jha_wq_nutrients_ions_benzotriazole_2011_2020")["records"]

    well_grid_meta: dict[str, dict[str, Any]] = {}
    wells_ported: list[dict[str, Any]] = []
    for w in wells_raw:
        ux, uy = float(w["utm_e_m"]), float(w["utm_n_m"])
        rr, cc = utm_to_rc(xc, yc, ux, uy)
        t_m = bilinear_sample(top_m, xc, yc, ux, uy)
        t_ft = t_m * M_TO_FT
        role, br, bc = macro_block_role_utm(ux, uy)
        active = bool(0 <= rr < idom0.shape[0] and 0 <= cc < idom0.shape[1] and idom0[rr, cc] > 0)
        meta_w = {
            **w,
            "grid_row": rr,
            "grid_col": cc,
            "active_grid_cell": active,
            "macro_block_br": br,
            "macro_block_bc": bc,
            "split_role_spatial": role,
            "top_m_3dep_bilinear_navd88_ft": round(t_ft, 3),
            "dem_minus_surveyed_lsd_ft": round(t_ft - float(w["land_surface_navd88_ft"]), 3),
            **make_provenance(
                original_datum="NAVD88",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_NATIVE_NAVD88,
                source_study_id="usgs_jac_2025_5006",
                source_dataset="jha_wells_construction_table1_1",
                source_pdf="sir20255006.pdf",
                source_pages="Table 1.1 CSV",
            ),
        }
        assert_record_provenance(meta_w, f"jha_well:{w['well_id']}")
        wells_ported.append(meta_w)
        well_grid_meta[w["well_id"]] = meta_w

    wl_priors: list[dict[str, Any]] = []
    wl_virgin: list[dict[str, Any]] = []
    for r in wl_raw:
        is_virgin = str(r["date"]) >= "2015-10-01"
        wm = well_grid_meta.get(r["well_id"], {})
        h_ft = float(r["head_navd88_ft"])
        rec = {
            **r,
            "grid_row": wm.get("grid_row"),
            "grid_col": wm.get("grid_col"),
            "active_grid_cell": wm.get("active_grid_cell"),
            "top_m_3dep_bilinear_navd88_ft": wm.get("top_m_3dep_bilinear_navd88_ft"),
            "head_navd88_m": round(h_ft * FT_TO_M, 4),
            "split_partition": "virgin_wy2016_2020" if is_virgin else "priors_wy2011_2015",
            **make_provenance(
                original_datum="NAVD88",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_NATIVE_NAVD88,
                source_study_id="usgs_jac_2025_5006",
                source_dataset="jha_water_levels_2011_2020_table1_2",
                source_pdf="sir20255006.pdf",
                source_pages="Table 1.2 CSV",
            ),
        }
        assert_record_provenance(rec, f"jha_wl:{r['record_id']}")
        if is_virgin:
            wl_virgin.append(rec)
        else:
            wl_priors.append(rec)

    grad_priors: list[dict[str, Any]] = []
    grad_virgin: list[dict[str, Any]] = []
    for r in grad_raw:
        is_virgin = str(r["event_date"]) >= "2015-10-01"
        rec = {
            **r,
            "split_partition": "virgin_wy2016_2020" if is_virgin else "priors_wy2011_2015",
            **make_provenance(
                original_datum="NAVD88",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_NATIVE_NAVD88,
                source_study_id="usgs_jac_2025_5006",
                source_dataset="jha_gradients_azimuths_velocities_table1_6",
                source_pdf="sir20255006.pdf",
                source_pages="Table 1.6 CSV; XML Table 4",
            ),
        }
        assert_record_provenance(rec, f"jha_grad:{r['record_id']}")
        if is_virgin:
            grad_virgin.append(rec)
        else:
            grad_priors.append(rec)

    wq_priors: list[dict[str, Any]] = []
    wq_virgin: list[dict[str, Any]] = []
    for r in wq_raw:
        is_virgin = str(r["sample_date"]) >= "2015-10-01"
        wm = well_grid_meta.get(r["well_id"], {})
        rec = {
            **r,
            "grid_row": wm.get("grid_row"),
            "grid_col": wm.get("grid_col"),
            "split_partition": "virgin_wy2016_2020" if is_virgin else "priors_wy2011_2015",
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_jac_2025_5006",
                source_dataset="jha_wq_nutrients_ions_benzotriazole_2011_2020",
                source_pdf="sir20255006.pdf",
                source_pages="Tables 1.7-1.8 CSV; XML Table 7",
            ),
        }
        assert_record_provenance(rec, f"jha_wq:{r['record_id']}")
        if is_virgin:
            wq_virgin.append(rec)
        else:
            wq_priors.append(rec)

    assert all(r["date"] < "2015-10-01" for r in wl_priors)
    assert all(r["date"] >= "2015-10-01" for r in wl_virgin)
    assert all(r["event_date"] < "2015-10-01" for r in grad_priors)
    assert all(r["event_date"] >= "2015-10-01" for r in grad_virgin)
    assert all(r["sample_date"] < "2015-10-01" for r in wq_priors)
    assert all(r["sample_date"] >= "2015-10-01" for r in wq_virgin)

    # Summary azimuth / gradient stats for WY 2011-2015 priors (strictly pre-WY2016!)
    p_grads = [r["gradient_calc_ft_ft"] for r in grad_priors if r["gradient_calc_ft_ft"] is not None]
    p_azs = [r["flow_azimuth_deg"] for r in grad_priors if r["flow_azimuth_deg"] is not None]
    p_vlo = [r["vel_low_k_ft_d"] for r in grad_priors if r["vel_low_k_ft_d"] is not None]
    p_vhi = [r["vel_high_k_ft_d"] for r in grad_priors if r["vel_high_k_ft_d"] is not None]

    priors_part = {
        "wells_metadata": wells_ported,
        "wy2011_2015_water_levels": wl_priors,
        "wy2011_2015_gradients_azimuths": grad_priors,
        "wy2011_2015_summary": {
            "n_wl_obs": len(wl_priors),
            "n_gradient_rows": len(grad_priors),
            "gradient_median_ft_ft": round(float(np.median(p_grads)), 5),
            "gradient_iqr_ft_ft": [round(float(np.percentile(p_grads, 25)), 5), round(float(np.percentile(p_grads, 75)), 5)],
            "flow_azimuth_median_deg": round(float(np.median(p_azs)), 2),
            "flow_azimuth_range_deg": [round(float(np.min(p_azs)), 2), round(float(np.max(p_azs)), 2)],
            "vel_low_k_median_ft_d": round(float(np.median(p_vlo)), 2),
            "vel_high_k_median_ft_d": round(float(np.median(p_vhi)), 2),
        },
    }
    virgin_part = {
        "wells_metadata": wells_ported,
        "wy2016_2020_water_levels": wl_virgin,
        "wy2016_2020_gradients_azimuths": grad_virgin,
        "wy2016_2020_water_quality": wq_virgin,
    }
    return priors_part, virgin_part


# ---------------------------------------------------------------------------
# 3. WRIR 95-4204 + AMT/TDEM + Formation K/T Partition (inner -> Priors; outer_test -> Virgin)
# ---------------------------------------------------------------------------
def process_teton_county_1995(grid: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]

    amt_raw = _load_study_json("usgs_teton_county_1995", "amt_tdem_aquifer_base_depths")["records"]
    kt_raw = _load_study_json("usgs_teton_county_1995", "formation_transmissivity_and_k_priors")["records"]
    wells_raw = _load_study_json("usgs_teton_county_1995", "wrir95_wells_water_levels_and_jul_oct_1993")["records"]

    amt_ported: list[dict[str, Any]] = []
    for r in amt_raw:
        rr, cc = utm_to_rc(xc, yc, r["utm_e_m"], r["utm_n_m"])
        t_m = bilinear_sample(top_m, xc, yc, r["utm_e_m"], r["utm_n_m"])
        active = bool(0 <= rr < idom0.shape[0] and 0 <= cc < idom0.shape[1] and idom0[rr, cc] > 0)
        rec = {
            **r,
            "grid_row": rr,
            "grid_col": cc,
            "active_grid_cell": active,
            "top_m_3dep_bilinear_navd88_m": round(t_m, 3) if math.isfinite(t_m) else None,
            "aquifer_base_elev_navd88_m": round(t_m - float(r["aquifer_base_best_m"]), 3) if math.isfinite(t_m) else None,
            **make_provenance(
                original_datum="DEPTH_BELOW_LAND_SURFACE",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_teton_county_1995",
                source_dataset="amt_tdem_aquifer_base_depths",
                source_pdf="wrir_95_4204_report.pdf",
                source_pages="Table 6 (p. 45); Nolan et al. 1998",
            ),
        }
        assert_record_provenance(rec, f"amt:{r['sounding_id']}")
        amt_ported.append(rec)

    kt_ported: list[dict[str, Any]] = []
    for r in kt_raw:
        rec = {
            **r,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_teton_county_1995",
                source_dataset="formation_transmissivity_and_k_priors",
                source_pdf="wrir_95_4204_report.pdf",
                source_pages="Table 4 (pp. 22-31); Jorgensen 1998/1999; Cox HA-558; Pierce PP 1835; Taboga 2014",
            ),
        }
        assert_record_provenance(rec, f"kt:{r['unit_family_id']}")
        kt_ported.append(rec)

    dev_wells: list[dict[str, Any]] = []
    outer_wells: list[dict[str, Any]] = []
    for w in wells_raw:
        ux, uy = float(w["utm_e_m"]), float(w["utm_n_m"])
        role, br, bc = macro_block_role_utm(ux, uy)
        rr, cc = utm_to_rc(xc, yc, ux, uy)
        active = bool(0 <= rr < idom0.shape[0] and 0 <= cc < idom0.shape[1] and idom0[rr, cc] > 0)
        z0 = int(zone0[rr, cc]) if active else -1
        t_m = bilinear_sample(top_m, xc, yc, ux, uy)
        t_ft = t_m * M_TO_FT if math.isfinite(t_m) else None
        dtw_ft = float(w["dtw_ft"])
        surf_ngvd = _opt_float(w.get("surface_elev_ngvd29_ft"))
        head_ngvd = _opt_float(w.get("head_ngvd29_ft"))

        if t_ft is not None:
            head_navd88_ft = round(t_ft - dtw_ft, 3)
            shift_ft = round(t_ft - surf_ngvd, 3) if surf_ngvd is not None else REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT
            d_method = DATUM_METHOD_3DEP_DTW
        elif head_ngvd is not None:
            head_navd88_ft = round(head_ngvd + REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT, 3)
            shift_ft = REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT
            d_method = DATUM_METHOD_REGIONAL_NGVD29
        else:
            head_navd88_ft = None
            shift_ft = REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT
            d_method = DATUM_METHOD_3DEP_DTW

        head_reg_ft = round(head_ngvd + REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT, 3) if head_ngvd is not None else None
        rec = {
            **w,
            "grid_row": rr,
            "grid_col": cc,
            "active_grid_cell": active,
            "m8a_zone_l1": z0,
            "macro_block_br": br,
            "macro_block_bc": bc,
            "split_role": role,
            "eligible_for_ift_loss": bool(role == "inner_train" and active),
            "top_m_3dep_bilinear_navd88_ft": round(t_ft, 3) if t_ft is not None else None,
            "head_navd88_ft": head_navd88_ft,
            "head_navd88_m": round(head_navd88_ft * FT_TO_M, 4) if head_navd88_ft is not None else None,
            "head_navd88_regional_ft": head_reg_ft,
            "regional_datum_shift_ft": REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT,
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=shift_ft,
                datum_method=d_method,
                source_study_id="usgs_teton_county_1995",
                source_dataset="wrir95_wells_water_levels_and_jul_oct_1993",
                source_pdf="wrir_95_4204_report.pdf",
                source_pages=str(w["source_pages"]),
            ),
        }
        assert_record_provenance(rec, f"wrir95:{w['record_id']}")
        if role == "outer_test":
            outer_wells.append(rec)
        else:
            dev_wells.append(rec)

    assert all(w["split_role"] in ("inner_train", "inner_val") for w in dev_wells)
    assert all(w["split_role"] == "outer_test" for w in outer_wells)
    assert {w["record_id"] for w in dev_wells}.isdisjoint({w["record_id"] for w in outer_wells})

    priors_part = {
        "amt_tdem_soundings": amt_ported,
        "formation_k_t_sy_priors": kt_ported,
        "wrir95_dev_wells_navd88": dev_wells,
        "wrir95_dev_split_counts": {
            "inner_train": sum(1 for w in dev_wells if w["split_role"] == "inner_train"),
            "inner_val": sum(1 for w in dev_wells if w["split_role"] == "inner_val"),
            "outer_test": 0,
            "active_grid_inner_train": sum(1 for w in dev_wells if w["split_role"] == "inner_train" and w["active_grid_cell"]),
            "active_grid_inner_val": sum(1 for w in dev_wells if w["split_role"] == "inner_val" and w["active_grid_cell"]),
        },
    }
    virgin_part = {
        "wrir95_outer_test_wells_navd88": outer_wells,
        "n_outer_test_total": len(outer_wells),
        "n_outer_test_active_grid": sum(1 for w in outer_wells if w["active_grid_cell"]),
        "n_outer_test_table8_jul_oct": sum(1 for w in outer_wells if w["in_table8_jul_oct_1993"]),
    }
    return priors_part, virgin_part


# ---------------------------------------------------------------------------
# 4. Fish Creek Nutrients 2013-2016 + TCD Septic 2022 + Hoback CSM 2024
#    (SIR 2016-5160 + TCD 2022 + Hoback CSM -> Priors; ALL 10 SIR 2013-5117 GW -> Virgin)
# ---------------------------------------------------------------------------
def process_nutrients_and_septic(grid: dict[str, np.ndarray]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    idom0 = grid["idomain"][0]

    sites_13 = _load_study_json("usgs_fish_creek_nutrients_2013_2016", "sir2013_5117_gw_sw_sites_table1")["records"]
    t9_13 = _load_study_json("usgs_fish_creek_nutrients_2013_2016", "sir2013_5117_nutrient_concentrations_table9")["records"]
    budget_16 = _load_study_json("usgs_fish_creek_nutrients_2013_2016", "sir2016_5160_watershed_nutrient_inputs_tables1_8")["records"]
    septic_22 = _load_study_json("tcd_septic_and_hoback_csm_2022_2024", "tcd_septic_lysimeter_and_mw_attenuation_2022")["records"]
    hob_wq_24 = _load_study_json("tcd_septic_and_hoback_csm_2022_2024", "hoback_csm_2024_and_tcd_wq_2021_benchmarks")["records"]

    # Map each individual GW site in SIR 2013-5117 Table 1 to its Table 9 nutrient row
    t9_by_member: dict[str, dict[str, Any]] = {}
    for row in t9_13:
        for mid in str(row["member_site_ids"]).split(","):
            t9_by_member[mid.strip()] = row

    virgin_gw_nitrate: list[dict[str, Any]] = []
    for s in sites_13:
        if "groundwater" not in str(s["site_type"]):
            continue
        sid = str(s["site_id"])
        ux, uy = float(s["utm_e_m"]), float(s["utm_n_m"])
        rr, cc = utm_to_rc(xc, yc, ux, uy)
        active = bool(0 <= rr < idom0.shape[0] and 0 <= cc < idom0.shape[1] and idom0[rr, cc] > 0)
        role, br, bc = macro_block_role_utm(ux, uy)
        t_m = bilinear_sample(top_m, xc, yc, ux, uy)
        t_ft = t_m * M_TO_FT
        dtw_ft = _opt_float(s.get("mean_dtw_ft"))
        alt_ngvd = _opt_float(s.get("altitude_ft"))
        shift_ft = round(t_ft - alt_ngvd, 3) if alt_ngvd is not None else REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT
        head_navd88_ft = round(t_ft - dtw_ft, 3) if dtw_ft is not None else round(t_ft, 3)
        head_reg_ft = round((alt_ngvd - (dtw_ft or 0.0)) + REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT, 3) if alt_ngvd is not None else None
        nut = t9_by_member[sid]
        rec = {
            "record_id": f"sir2013_5117_gw_{sid}",
            "site_id": sid,
            "usgs_site_no": s["usgs_site_no"],
            "station_name": s["station_name"],
            "site_type": s["site_type"],
            "table9_group": nut["table9_group"],
            "lat": s["lat"],
            "lon": s["lon"],
            "utm_e_m": ux,
            "utm_n_m": uy,
            "grid_row": rr,
            "grid_col": cc,
            "active_grid_cell": active,
            "macro_block_br": br,
            "macro_block_bc": bc,
            "split_role_spatial": role,
            "well_depth_m": s["well_depth_m"],
            "dtw_ft": dtw_ft,
            "mean_dtw_m": s["mean_dtw_m"],
            "altitude_ngvd29_ft": alt_ngvd,
            "top_m_3dep_bilinear_navd88_ft": round(t_ft, 3),
            "head_navd88_ft": head_navd88_ft,
            "head_navd88_m": round(head_navd88_ft * FT_TO_M, 4),
            "head_navd88_regional_ft": head_reg_ft,
            "n_nutrient_samples": nut["n_samples"],
            "no3_min_mg_l": nut["no3_min_mg_l"],
            "no3_median_mg_l": nut["no3_median_mg_l"],
            "no3_max_mg_l": nut["no3_max_mg_l"],
            "po4_median_mg_l": nut["po4_median_mg_l"],
            "molar_np_median": nut["molar_np_median"],
            "isotope_notes": nut["isotope_notes"],
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=shift_ft,
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="usgs_fish_creek_nutrients_2013_2016",
                source_dataset="sir2013_5117_gw_sw_sites_table1+sir2013_5117_nutrient_concentrations_table9",
                source_pdf="usgs_sir_2013_5117.pdf",
                source_pages="pp. 23, 37-38, 43-45",
            ),
        }
        assert_record_provenance(rec, f"sir2013_gw:{sid}")
        virgin_gw_nitrate.append(rec)
    assert len(virgin_gw_nitrate) == 10, f"Expected 10 SIR 2013-5117 GW sites, got {len(virgin_gw_nitrate)}"

    # Priors: TCD 2022 vadose attenuation + SIR 2016-5160 budget shares + Hoback CSM / TCD WQ 2021
    septic_priors = []
    for r in septic_22:
        rec = {
            **r,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_septic_and_hoback_csm_2022_2024",
                source_dataset="tcd_septic_lysimeter_and_mw_attenuation_2022",
                source_pdf="tcd_septic_exec_2022.pdf",
                source_pages=str(r["source_pages"]),
            ),
        }
        assert_record_provenance(rec, f"tcd_septic:{r['site_id']}")
        septic_priors.append(rec)

    budget_priors = []
    for r in budget_16:
        rec = {
            **r,
            **make_provenance(
                original_datum="NAVD88",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_NATIVE_NAVD88,
                source_study_id="usgs_fish_creek_nutrients_2013_2016",
                source_dataset="sir2016_5160_watershed_nutrient_inputs_tables1_8",
                source_pdf="usgs_sir_2016_5160.pdf",
                source_pages=str(r["source_pages"]),
            ),
        }
        assert_record_provenance(rec, f"sir2016_budget:{r['source_category_id']}")
        budget_priors.append(rec)

    hob_priors = []
    for r in hob_wq_24:
        rec = {
            **r,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_septic_and_hoback_csm_2022_2024",
                source_dataset="hoback_csm_2024_and_tcd_wq_2021_benchmarks",
                source_pdf=str(r["source_pdf"]),
                source_pages=str(r["source_pages"]),
            ),
        }
        assert_record_provenance(rec, f"hob_wq:{r['benchmark_id']}")
        hob_priors.append(rec)

    priors_part = {
        "tcd_2022_vadose_attenuation_model": {
            "mean_nh3_nitrification_frac": 0.971,
            "mean_lysimeter_tn_removal_frac": 0.462,
            "mean_lysimeter_tp_removal_frac": 0.714,
            "mean_lysimeter_cl_removal_frac": 0.074,
            "depth_aware_delivery_formula": "f_vad(r,c) = 1.0 - 0.462 * clip((d_vad_m(r,c) - 0.8) / 4.2, 0.0, 1.0)",
            "d_vad_bypass_m": 0.8,
            "d_vad_full_removal_span_m": 4.2,
            "winter_cold_season_attenuation_multiplier": 0.65,
            "empirical_sites": septic_priors,
        },
        "sir2016_5160_watershed_nutrient_shares": budget_priors,
        "hoback_csm_2024_and_tcd_wq_2021_priors": hob_priors,
    }
    return priors_part, virgin_gw_nitrate


# ---------------------------------------------------------------------------
# 5. Surface-Water Transfers Priors & Ditch-Corrected 2016-2026 Reach Balances (Virgin)
# ---------------------------------------------------------------------------
def _read_nwis_rdb_daily(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith("USGS\t"):
            continue
        parts = ln.split("\t")
        if len(parts) < 4:
            continue
        d = parts[2].strip()
        v = _opt_float(parts[3])
        if d and v is not None:
            out[d] = v
    return out


def process_transfers_and_reach_balances(grid: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    xc, yc, top_m = grid["xc"], grid["yc"], grid["top_m"]
    lon_g, lat_g, riv = grid["lon_grid"], grid["lat_grid"], grid["riv_cells"]

    transfers_raw = _load_study_json("tcd_flat_creek_transfers_2019", "surface_transfers_diversions_and_thaw_wells")["records"]
    climate_raw = _load_study_json("tcd_flat_creek_transfers_2019", "jackson_climate_normals_1948_2019_table1")["records"]
    budget_16 = _load_study_json("usgs_fish_creek_nutrients_2013_2016", "sir2016_5160_watershed_nutrient_inputs_tables1_8")["records"]

    # Pick 3 evenly spaced active Flat Creek (gid == 5) cells inside Town of Jackson for the 3 winter thaw wells
    fc_jxn: list[tuple[int, int, float, float, float, float, float]] = []
    for row in riv:
        r, c, gid = int(row[0]), int(row[1]), int(row[2])
        if gid in (5, 6):
            la, lo = float(lat_g[r, c]), float(lon_g[r, c])
            if 43.470 <= la <= 43.492 and -110.780 <= lo <= -110.750:
                fc_jxn.append((r, c, la, lo, float(xc[c]), float(yc[r]), float(top_m[r, c])))
    fc_jxn.sort(key=lambda t: t[0])  # north to south through Town of Jackson
    assert len(fc_jxn) >= 3, f"Expected >=3 Flat Creek cells in Town of Jackson, found {len(fc_jxn)}"
    idxs = [len(fc_jxn) // 6, len(fc_jxn) // 2, (5 * len(fc_jxn)) // 6]
    thaw_well_cells = []
    for i, k in enumerate(idxs, 1):
        r, c, la, lo, ux, uy, tm = fc_jxn[k]
        thaw_well_cells.append({
            "thaw_well_id": f"jackson_thaw_well_{i}",
            "grid_row": r,
            "grid_col": c,
            "lay": 0,
            "lat": round(la, 6),
            "lon": round(lo, 6),
            "utm_e_m": round(ux, 2),
            "utm_n_m": round(uy, 2),
            "top_m_3dep_navd88": round(tm, 3),
            "winter_pumping_cfs_per_well": round(7.0 / 3.0, 4),
            "active_months": [11, 12, 1, 2, 3],
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="surface_transfers_diversions_and_thaw_wells",
                source_pdf="tcd_flat_creek_plan_2019.pdf",
                source_pages="pp. 20-21",
            ),
        })

    # Monthly schedules (index 0 = Jan .. 11 = Dec)
    # South Park Supply Ditch: mid-May (0.5 * 55 = 27.5 cfs) through September (55.0 cfs)
    spsd_monthly_cfs = [0.0, 0.0, 0.0, 0.0, 27.5, 55.0, 55.0, 55.0, 55.0, 0.0, 0.0, 0.0]
    # 14 Flat Creek irrigation diversions below NER: May (0.5 * 52 = 26.0) through Sept (52.0 cfs), 35% return flow
    fc_div_monthly_cfs = [0.0, 0.0, 0.0, 0.0, 26.0, 52.0, 52.0, 52.0, 52.0, 0.0, 0.0, 0.0]
    fc_div_return_frac = 0.35
    # Jackson winter thaw wells: 7.0 cfs Nov-Mar
    thaw_monthly_cfs = [7.0, 7.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 7.0]
    # Strict SS == Transient mass-conserving irrigation weight schedule (mean = 0.383333)
    irrig_mult_12mo = [0.0, 0.0, 0.0, 0.0, 0.35, 1.45, 1.55, 0.90, 0.35, 0.0, 0.0, 0.0]

    snake_div_rec = next(r for r in budget_16 if r["source_category_id"] == "snake_river_diversions")
    transfers_ported = [
        {
            **r,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="surface_transfers_diversions_and_thaw_wells",
                source_pdf=str(r["source_pdf"]),
                source_pages=str(r["source_pages"]),
            ),
        }
        for r in transfers_raw
    ]
    climate_ported = [
        {
            **r,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="jackson_climate_normals_1948_2019_table1",
                source_pdf="tcd_flat_creek_plan_2019.pdf",
                source_pages="p. 20",
            ),
        }
        for r in climate_raw
    ]

    priors_transfers = {
        "south_park_supply_ditch": {
            "from_stream": "gros_ventre",
            "to_stream": "flat_creek_ner_north",
            "peak_cfs": 55.0,
            "monthly_cfs_jan_dec": spsd_monthly_cfs,
            "annual_mean_cfs": round(float(np.mean(spsd_monthly_cfs)), 3),
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="surface_transfers_diversions_and_thaw_wells",
                source_pdf="tcd_flat_creek_plan_2019.pdf",
                source_pages="p. 20",
            ),
        },
        "flat_creek_diversions": {
            "n_headgates": 14,
            "peak_gross_cfs": 52.0,
            "return_fraction": fc_div_return_frac,
            "monthly_gross_cfs_jan_dec": fc_div_monthly_cfs,
            "monthly_net_consumptive_cfs_jan_dec": [round(v * (1.0 - fc_div_return_frac), 3) for v in fc_div_monthly_cfs],
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="surface_transfers_diversions_and_thaw_wells",
                source_pdf="tcd_flat_creek_plan_2019.pdf",
                source_pages="p. 20",
            ),
        },
        "west_bank_snake_canal_diversions": {
            "granite_creek_supplemental_annual_mft3": 2000.0,
            "annual_mean_cfs": round(2000.0e6 / (365.25 * 86400.0), 2),
            "april_no3_mg_l": 0.04,
            "annual_n_input_lb": snake_div_rec["n_total_lb_yr"],
            "annual_p_input_lb": snake_div_rec["p_total_lb_yr"],
            **make_provenance(
                original_datum="NAVD88",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_NATIVE_NAVD88,
                source_study_id="usgs_fish_creek_nutrients_2013_2016",
                source_dataset="sir2016_5160_watershed_nutrient_inputs_tables1_8",
                source_pdf="usgs_sir_2016_5160.pdf",
                source_pages="p. 31 (Table 6)",
            ),
        },
        "jackson_winter_thaw_wells": {
            "total_winter_cfs": 7.0,
            "n_wells": 3,
            "monthly_cfs_jan_dec": thaw_monthly_cfs,
            "annual_mean_cfs": round(float(np.mean(thaw_monthly_cfs)), 3),
            "wel_cells": thaw_well_cells,
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="surface_transfers_diversions_and_thaw_wells",
                source_pdf="tcd_flat_creek_plan_2019.pdf",
                source_pages="pp. 20-21",
            ),
        },
        "mass_conserving_irrigation_schedule": {
            "monthly_irrig_mult_jan_dec": irrig_mult_12mo,
            "ss_mean_irrig_mult": round(float(np.mean(irrig_mult_12mo)), 6),
        },
        "town_of_jackson_climate_normals_1948_2019": {
            "annual_precip_in": 15.84,
            "annual_precip_mm": 402.34,
            "annual_snowfall_in": 76.8,
            "monthly_records": climate_ported,
        },
        "all_transfers_records": transfers_ported,
    }

    # Compute out-of-sample 2016-2026 corrected reach balances from cached NWIS daily RDBs
    q_kelly = _read_nwis_rdb_daily(FORCING_RAW_DIR / "nwis_dv_13014500.rdb")
    q_zenith = _read_nwis_rdb_daily(FORCING_RAW_DIR / "nwis_dv_13015000.rdb")
    q_cache = _read_nwis_rdb_daily(FORCING_RAW_DIR / "nwis_dv_13018300.rdb")
    q_flat = _read_nwis_rdb_daily(FORCING_RAW_DIR / "nwis_dv_13018350.rdb")

    gv_dates = sorted(d for d in (set(q_kelly) & set(q_zenith)) if d >= "2016-01-01")
    gv_records: list[dict[str, Any]] = []
    for d in gv_dates:
        mo = int(d[5:7])
        ditch = spsd_monthly_cfs[mo - 1]
        raw_diff = q_zenith[d] - q_kelly[d]
        corr_gw = raw_diff + ditch  # Add back South Park Supply Ditch export so result = true GW gain(+)/loss(-)
        gv_records.append({"date": d, "month": mo, "kelly_cfs": q_kelly[d], "zenith_cfs": q_zenith[d], "ditch_cfs": ditch, "raw_diff_cfs": raw_diff, "corrected_gw_exchange_cfs": corr_gw})

    fc_dates = sorted(d for d in (set(q_cache) & set(q_flat)) if d >= "2016-01-01")
    fc_records: list[dict[str, Any]] = []
    for d in fc_dates:
        mo = int(d[5:7])
        ditch_in = spsd_monthly_cfs[mo - 1]
        div_net = fc_div_monthly_cfs[mo - 1] * (1.0 - fc_div_return_frac)
        thaw = thaw_monthly_cfs[mo - 1]
        raw_diff = q_flat[d] - q_cache[d]
        # True GW+upper-tributary gain = BlwCache - Cache - thaw_wells - ditch_import + net_diversions
        corr_gw = raw_diff - thaw - ditch_in + div_net
        fc_records.append({"date": d, "month": mo, "flat_blw_cache_cfs": q_flat[d], "cache_cfs": q_cache[d], "thaw_cfs": thaw, "ditch_in_cfs": ditch_in, "div_net_cfs": div_net, "raw_diff_cfs": raw_diff, "corrected_gw_exchange_cfs": corr_gw})

    def _summarize_reach(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        vals = [r[key] for r in rows]
        by_mo = {}
        for mo in range(1, 13):
            mv = [r[key] for r in rows if r["month"] == mo]
            by_mo[f"{mo:02d}"] = {"n_days": len(mv), "median_cfs": round(float(np.median(mv)), 2), "mean_cfs": round(float(np.mean(mv)), 2)} if mv else {"n_days": 0, "median_cfs": None, "mean_cfs": None}
        irrig = [r[key] for r in rows if r["month"] in (5, 6, 7, 8, 9)]
        non_irrig = [r[key] for r in rows if r["month"] not in (5, 6, 7, 8, 9)]
        winter = [r[key] for r in rows if r["month"] in (11, 12, 1, 2, 3)]
        return {
            "n_days": len(vals),
            "date_range": [rows[0]["date"], rows[-1]["date"]] if rows else None,
            "all_median_cfs": round(float(np.median(vals)), 2) if vals else None,
            "all_mean_cfs": round(float(np.mean(vals)), 2) if vals else None,
            "irrig_may_sep_n": len(irrig),
            "irrig_may_sep_median_cfs": round(float(np.median(irrig)), 2) if irrig else None,
            "non_irrig_oct_apr_n": len(non_irrig),
            "non_irrig_oct_apr_median_cfs": round(float(np.median(non_irrig)), 2) if non_irrig else None,
            "winter_nov_mar_n": len(winter),
            "winter_nov_mar_median_cfs": round(float(np.median(winter)), 2) if winter else None,
            "by_calendar_month": by_mo,
        }

    # Monthly aggregated time series (2016-01..2026-12) for direct comparison with M8a/M9/M10 monthly river fluxes
    def _monthly_series(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            buckets.setdefault(r["date"][:7], []).append(r)
        out = []
        for ym in sorted(buckets):
            b = buckets[ym]
            rec = {
                "record_id": f"corr_reach_{prefix}_{ym}",
                "reach_id": prefix,
                "year_month": ym,
                "n_days": len(b),
                "raw_diff_median_cfs": round(float(np.median([x["raw_diff_cfs"] for x in b])), 2),
                "corrected_gw_exchange_median_cfs": round(float(np.median([x["corrected_gw_exchange_cfs"] for x in b])), 2),
                "corrected_gw_exchange_mean_cfs": round(float(np.mean([x["corrected_gw_exchange_cfs"] for x in b])), 2),
                **make_provenance(
                    original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                    datum_shift_ft=0.0,
                    datum_method=DATUM_METHOD_INVARIANT,
                    source_study_id="tcd_flat_creek_transfers_2019",
                    source_dataset="corrected_reach_balance_2016_2026_holdout_navd88",
                    source_pdf="tcd_flat_creek_plan_2019.pdf",
                    source_pages="pp. 20-21 (combined with USGS NWIS daily 13014500, 13015000, 13018300, 13018350)",
                ),
            }
            assert_record_provenance(rec, f"corr_reach:{prefix}:{ym}")
            out.append(rec)
        return out

    virgin_reach_balances = {
        "gros_ventre_zenith_minus_kelly_plus_ditch": {
            "formula": "gw_exchange_cfs = Q_zenith(13015000) - Q_kelly(13014500) + Q_south_park_supply_ditch",
            "sign_convention": "negative = net losing reach (river recharging aquifer); positive = net gaining reach",
            "raw_uncorrected_summary": _summarize_reach(gv_records, "raw_diff_cfs"),
            "ditch_corrected_summary": _summarize_reach(gv_records, "corrected_gw_exchange_cfs"),
            "monthly_targets_2016_2026": _monthly_series(gv_records, "gros_ventre"),
        },
        "flat_creek_blwcache_minus_cache_minus_thaw_plus_net_div": {
            "formula": "gw_exchange_cfs = Q_flat_blw_cache(13018350) - Q_cache(13018300) - Q_thaw_wells - Q_south_park_supply_ditch + Q_flat_diversions_net",
            "sign_convention": "positive = net groundwater + upper-Flat gain into Flat Creek",
            "raw_uncorrected_summary": _summarize_reach(fc_records, "raw_diff_cfs"),
            "transfer_corrected_summary": _summarize_reach(fc_records, "corrected_gw_exchange_cfs"),
            "monthly_targets_2016_2026": _monthly_series(fc_records, "flat_creek"),
        },
    }
    return priors_transfers, virgin_reach_balances


# ---------------------------------------------------------------------------
# Main Export & Zero-Leakage Audit
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare M10 NAVD88 science priors and sealed Tier A virgin holdouts.")
    parser.add_argument("--grid-npz", type=Path, default=GRID_NPZ_DEFAULT)
    parser.add_argument("--priors-out-dir", type=Path, default=PRIORS_OUT_DEFAULT)
    parser.add_argument("--virgin-out-dir", type=Path, default=VIRGIN_OUT_DEFAULT)
    args = parser.parse_args()

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Pre-run SHA-256 snapshot of ALL 8 study archives
    hashes_before = snapshot_all_8_studies()
    print(f"[AUDIT] Pre-run SHA-256 captured across all 8 study archives ({len(hashes_before)} CSV/JSON files).")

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
            "riv_cells": np.array(g["riv_cells"]),
        }

    # 3. Process all 6 new M10 studies
    fc_priors, fc_virgin = process_fish_creek_2005_2009(grid)
    jac_priors, jac_virgin = process_jac_2025_5006(grid)
    wrir_priors, wrir_virgin = process_teton_county_1995(grid)
    nut_priors, sir13_virgin_gw = process_nutrients_and_septic(grid)
    xfer_priors, reach_virgin = process_transfers_and_reach_balances(grid)

    # 4. Programmatic Zero-Leakage & Disjointness Proof across record_ids
    prior_record_ids: set[str] = set()
    for r in fc_priors["upper_seepage_reaches_1_3_2004"]:
        prior_record_ids.add(r["record_id"])
    for r in fc_priors["monthly_fluxes_2005_jun_dec"]:
        prior_record_ids.add(r["record_id"])
    for r in jac_priors["wy2011_2015_water_levels"]:
        prior_record_ids.add(r["record_id"])
    for r in jac_priors["wy2011_2015_gradients_azimuths"]:
        prior_record_ids.add(r["record_id"])
    for r in wrir_priors["wrir95_dev_wells_navd88"]:
        prior_record_ids.add(r["record_id"])

    virgin_record_ids: set[str] = set()
    for r in fc_virgin["lower_seepage_reaches_4_6_2004"]:
        virgin_record_ids.add(r["record_id"])
    for r in fc_virgin["monthly_fluxes_2006_all_sections"]:
        virgin_record_ids.add(r["record_id"])
    for r in jac_virgin["wy2016_2020_water_levels"]:
        virgin_record_ids.add(r["record_id"])
    for r in jac_virgin["wy2016_2020_gradients_azimuths"]:
        virgin_record_ids.add(r["record_id"])
    for r in jac_virgin["wy2016_2020_water_quality"]:
        virgin_record_ids.add(r["record_id"])
    for r in wrir_virgin["wrir95_outer_test_wells_navd88"]:
        virgin_record_ids.add(r["record_id"])
    for r in sir13_virgin_gw:
        virgin_record_ids.add(r["record_id"])
    for r in reach_virgin["gros_ventre_zenith_minus_kelly_plus_ditch"]["monthly_targets_2016_2026"]:
        virgin_record_ids.add(r["record_id"])
    for r in reach_virgin["flat_creek_blwcache_minus_cache_minus_thaw_plus_net_div"]["monthly_targets_2016_2026"]:
        virgin_record_ids.add(r["record_id"])

    overlap_ids = sorted(prior_record_ids & virgin_record_ids)
    assert len(overlap_ids) == 0, f"LEAKAGE DETECTED: overlapping record_ids: {overlap_ids[:10]}"

    priors_dir: Path = args.priors_out_dir
    virgin_dir: Path = args.virgin_out_dir
    priors_dir.mkdir(parents=True, exist_ok=True)
    virgin_dir.mkdir(parents=True, exist_ok=True)

    priors_hashes: dict[str, Any] = {}
    virgin_hashes: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # A. Write Priors (/hd2/data/powjh-water-map/inputs/m10_science_priors/)
    # -----------------------------------------------------------------------
    p1_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "M10 generalizable streambed anisotropy rules (SIR 2009-5160 Table 2), Fish Creek upper Reaches 1-3 (SIR 2005-5133), and 2005 monthly fluxes ONLY (zero Reaches 4-6, zero 2006 fluxes).",
            "n_vs2dh_sections": len(fc_priors["vs2dh_streambed_params"]),
            "n_upper_seepage_reaches_1_3": len(fc_priors["upper_seepage_reaches_1_3_2004"]),
            "n_monthly_fluxes_2005": len(fc_priors["monthly_fluxes_2005_jun_dec"]),
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_fish_creek_2005_2009",
                source_dataset="streambed_and_upper_seepage_priors",
                source_pdf="usgs_sir_2005_5133.pdf; usgs_sir_2009_5160.pdf",
                source_pages="SIR 2005-5133 pp. 11, 15-19; SIR 2009-5160 pp. 24, 27, 41",
            ),
        },
        **fc_priors,
    }
    p1 = priors_dir / "streambed_and_upper_seepage_priors.json"
    priors_hashes[p1.name] = {"sha256": write_json_clean(p1, p1_payload), "n_seepage_r1_3": len(fc_priors["upper_seepage_reaches_1_3_2004"]), "n_flux_2005": len(fc_priors["monthly_fluxes_2005_jun_dec"])}

    p2_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "M10 physical surface-water transfers (55 cfs South Park Supply Ditch GV->Flat, 52 cfs Flat Ck diversions, 7 cfs Jackson winter thaw wells, West Bank Snake canals) & Town of Jackson 1948-2019 climate normals.",
            "n_thaw_well_cells": len(xfer_priors["jackson_winter_thaw_wells"]["wel_cells"]),
            "annual_jackson_precip_mm": xfer_priors["town_of_jackson_climate_normals_1948_2019"]["annual_precip_mm"],
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="surface_water_transfers_and_diversions",
                source_pdf="tcd_flat_creek_plan_2019.pdf; usgs_sir_2016_5160.pdf",
                source_pages="Flat Creek Plan pp. 20-23; SIR 2016-5160 p. 31",
            ),
        },
        **xfer_priors,
    }
    p2 = priors_dir / "surface_water_transfers_and_diversions.json"
    priors_hashes[p2.name] = {"sha256": write_json_clean(p2, p2_payload), "n_transfers": len(xfer_priors["all_transfers_records"]), "n_thaw_well_cells": len(xfer_priors["jackson_winter_thaw_wells"]["wel_cells"])}

    p3_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "M10 basin thickness soundings (AMT/TDEM), WSGS lithologic K/T/Sy priors, SIR 2025-5006 WY 2011-2015 ONLY JAC priors, and WRIR 95-4204 inner_train/inner_val ONLY NAVD88 wells (0 outer_test, 0 WY 2016-2020).",
            "n_amt_tdem_soundings": len(wrir_priors["amt_tdem_soundings"]),
            "n_formation_kt_priors": len(wrir_priors["formation_k_t_sy_priors"]),
            "n_wrir95_dev_wells": len(wrir_priors["wrir95_dev_wells_navd88"]),
            "n_jac_wy2011_2015_wl": len(jac_priors["wy2011_2015_water_levels"]),
            "n_jac_wy2011_2015_gradients": len(jac_priors["wy2011_2015_gradients_azimuths"]),
            **make_provenance(
                original_datum="NGVD29 (WRIR 95-4204); NAVD88 (SIR 2025-5006)",
                datum_shift_ft=REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT,
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="usgs_teton_county_1995; usgs_jac_2025_5006",
                source_dataset="basin_thickness_and_stratigraphy_priors",
                source_pdf="wrir_95_4204_report.pdf; sir20255006.pdf",
                source_pages="WRIR 95-4204 Tables 4, 5, 6, 8; SIR 2025-5006 Tables 1.1, 1.2, 1.6 (WY 2011-2015 only)",
            ),
        },
        **wrir_priors,
        "jac_sir2025_5006_wy2011_2015_priors": jac_priors,
    }
    p3 = priors_dir / "basin_thickness_and_stratigraphy_priors.json"
    priors_hashes[p3.name] = {
        "sha256": write_json_clean(p3, p3_payload),
        "n_amt_tdem": len(wrir_priors["amt_tdem_soundings"]),
        "n_wrir95_dev": len(wrir_priors["wrir95_dev_wells_navd88"]),
        "n_jac_wy2011_2015_wl": len(jac_priors["wy2011_2015_water_levels"]),
    }

    p4_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "M10 vadose nitrogen attenuation priors (TCD 2022 46.2% lysimeter TN removal), Fish Creek watershed N/P source shares (SIR 2016-5160), and Hoback CSM 2024 / TCD WQ 2021 priors (ZERO SIR 2013-5117 GW nitrate!).",
            "n_septic_sites": len(nut_priors["tcd_2022_vadose_attenuation_model"]["empirical_sites"]),
            "n_budget_categories": len(nut_priors["sir2016_5160_watershed_nutrient_shares"]),
            "n_hoback_wq_priors": len(nut_priors["hoback_csm_2024_and_tcd_wq_2021_priors"]),
            **make_provenance(
                original_datum="NAVD88 (SIR 2016-5160); FLUX_OR_CONC_DATUM_INVARIANT (TCD/Hoback)",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_septic_and_hoback_csm_2022_2024; usgs_fish_creek_nutrients_2013_2016",
                source_dataset="vadose_nitrogen_and_source_priors",
                source_pdf="tcd_septic_exec_2022.pdf; usgs_sir_2016_5160.pdf; 2024-1211_Final_Hoback_Junction_CSM_Report.pdf",
                source_pages="TCD Septic pp. 2-5; SIR 2016-5160 Tables 1-8; Hoback CSM pp. 12-13, 32",
            ),
        },
        **nut_priors,
    }
    p4 = priors_dir / "vadose_nitrogen_and_source_priors.json"
    priors_hashes[p4.name] = {"sha256": write_json_clean(p4, p4_payload), "n_budget_categories": len(nut_priors["sir2016_5160_watershed_nutrient_shares"])}

    # -----------------------------------------------------------------------
    # B. Write Sealed Tier A Virgin Holdouts (/hd2/data/powjh-water-map/eval_vault/m10_virgin_holdout_navd88/)
    # -----------------------------------------------------------------------
    # B1. JAC SIR 2025-5006 WY 2016-2020
    v1_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED TIER A VIRGIN BLIND HOLDOUT: USGS SIR 2025-5006 WY 2016-2020 (date >= 2015-10-01) JHA water levels, 3-point gradients & flow azimuths, and groundwater WQ/nitrate/benzotriazole. Strictly off-limits to Step 3B and all build_*/run_gpu_* scripts.",
            "sealed_virgin_holdout": True,
            "date_cutoff_inclusive": "2015-10-01",
            "n_water_levels": len(jac_virgin["wy2016_2020_water_levels"]),
            "n_gradients_azimuths": len(jac_virgin["wy2016_2020_gradients_azimuths"]),
            "n_wq_samples": len(jac_virgin["wy2016_2020_water_quality"]),
            **make_provenance(
                original_datum="NAVD88",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_NATIVE_NAVD88,
                source_study_id="usgs_jac_2025_5006",
                source_dataset="jac_sir2025_5006_wy2016_2020_holdout_navd88",
                source_pdf="sir20255006.pdf",
                source_pages="Tables 1.1, 1.2, 1.6, 1.7, 1.8 CSV; XML Tables 4 & 7 (WY 2016-2020 only)",
            ),
        },
        **jac_virgin,
    }
    v1_json = virgin_dir / "jac_sir2025_5006_wy2016_2020_holdout_navd88.json"
    v1_csv = virgin_dir / "jac_sir2025_5006_wy2016_2020_holdout_navd88.csv"
    v1_fields = list(jac_virgin["wy2016_2020_water_levels"][0].keys())
    virgin_hashes[v1_json.name] = {"sha256": write_json_clean(v1_json, v1_payload), "n_wl": len(jac_virgin["wy2016_2020_water_levels"]), "n_grad": len(jac_virgin["wy2016_2020_gradients_azimuths"]), "n_wq": len(jac_virgin["wy2016_2020_water_quality"])}
    virgin_hashes[v1_csv.name] = {"sha256": write_csv_clean(v1_csv, jac_virgin["wy2016_2020_water_levels"], v1_fields), "n_rows": len(jac_virgin["wy2016_2020_water_levels"])}

    # B2. Fish Creek Lower Reaches 4-6 & 2006 Streambed Fluxes
    v2_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED TIER A VIRGIN BLIND HOLDOUT: Fish Creek SIR 2005-5133 Reaches 4-6 (Aug & Nov 2004) + SIR 2009-5160 WY 2006 (date >= 2006-01-01) monthly streambed fluxes at Resor's Bridge & Wilson.",
            "sealed_virgin_holdout": True,
            "n_lower_reaches_4_6": len(fc_virgin["lower_seepage_reaches_4_6_2004"]),
            "n_2006_flux_all": len(fc_virgin["monthly_fluxes_2006_all_sections"]),
            "n_2006_flux_resors_wilson": len(fc_virgin["monthly_fluxes_2006_resors_and_wilson"]),
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="usgs_fish_creek_2005_2009",
                source_dataset="fish_creek_lower_seepage_and_2006_flux_holdout_navd88",
                source_pdf="usgs_sir_2005_5133.pdf; usgs_sir_2009_5160.pdf",
                source_pages="SIR 2005-5133 pp. 16-19 (R4-R6); SIR 2009-5160 p. 41 (2006)",
            ),
        },
        **fc_virgin,
    }
    v2_json = virgin_dir / "fish_creek_lower_seepage_and_2006_flux_holdout_navd88.json"
    v2_csv = virgin_dir / "fish_creek_lower_seepage_and_2006_flux_holdout_navd88.csv"
    v2_csv_rows = [
        {
            "record_id": r["record_id"],
            "metric_kind": "seepage_reach_gw_gain_cfs",
            "location_id": r["reach_id"],
            "period": r["run_season"],
            "value": r["gw_gain_cfs"],
            "uncertainty": r["gw_gain_err_cfs"],
            "units": "cfs",
            "grid_row": r["grid_row"],
            "grid_col": r["grid_col"],
            **{k: r[k] for k in MANDATORY_PROVENANCE_KEYS},
        }
        for r in fc_virgin["lower_seepage_reaches_4_6_2004"]
    ] + [
        {
            "record_id": r["record_id"],
            "metric_kind": "monthly_streambed_flux_m3_d_per_m",
            "location_id": r["cross_section_id"],
            "period": r["year_month"],
            "value": r["flux_m3_d_per_m"],
            "uncertainty": None,
            "units": "m3/d/m",
            "grid_row": r["grid_row"],
            "grid_col": r["grid_col"],
            **{k: r[k] for k in MANDATORY_PROVENANCE_KEYS},
        }
        for r in fc_virgin["monthly_fluxes_2006_all_sections"]
    ]
    virgin_hashes[v2_json.name] = {"sha256": write_json_clean(v2_json, v2_payload), "n_reaches_4_6": len(fc_virgin["lower_seepage_reaches_4_6_2004"]), "n_flux_2006": len(fc_virgin["monthly_fluxes_2006_all_sections"])}
    virgin_hashes[v2_csv.name] = {"sha256": write_csv_clean(v2_csv, v2_csv_rows, list(v2_csv_rows[0].keys())), "n_rows": len(v2_csv_rows)}

    # B3. WRIR 95-4204 outer_4km Wells
    v3_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED TIER A VIRGIN BLIND HOLDOUT: WRIR 95-4204 georeferenced wells in macro_block_role_utm == outer_test (jh_macro4km MD5 < 5), ported NGVD29 -> NAVD88, including Jul->Oct 1993 seasonal drawdowns.",
            "sealed_virgin_holdout": True,
            "n_wells_outer_test": wrir_virgin["n_outer_test_total"],
            "n_wells_outer_test_active_grid": wrir_virgin["n_outer_test_active_grid"],
            "n_table8_jul_oct_1993": wrir_virgin["n_outer_test_table8_jul_oct"],
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT,
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="usgs_teton_county_1995",
                source_dataset="wrir95_4204_outer4km_wells_holdout_navd88",
                source_pdf="wrir_95_4204_report.pdf",
                source_pages="Tables 5 & 8 (pp. 33-42, 53)",
            ),
        },
        "wells": wrir_virgin["wrir95_outer_test_wells_navd88"],
    }
    v3_json = virgin_dir / "wrir95_4204_outer4km_wells_holdout_navd88.json"
    v3_csv = virgin_dir / "wrir95_4204_outer4km_wells_holdout_navd88.csv"
    v3_fields = list(wrir_virgin["wrir95_outer_test_wells_navd88"][0].keys())
    virgin_hashes[v3_json.name] = {"sha256": write_json_clean(v3_json, v3_payload), "n_wells": len(wrir_virgin["wrir95_outer_test_wells_navd88"])}
    virgin_hashes[v3_csv.name] = {"sha256": write_csv_clean(v3_csv, wrir_virgin["wrir95_outer_test_wells_navd88"], v3_fields), "n_rows": len(wrir_virgin["wrir95_outer_test_wells_navd88"])}

    # B4. SIR 2013-5117 All 10 Shallow GW/Spring Nitrate Holdout
    v4_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED TIER A VIRGIN BLIND HOLDOUT: ALL 10 Fish Creek shallow groundwater wells & springs (A-R1D-W1, A-R3D-W1, A-Wck-W1, GW-1..GW-7) from USGS SIR 2013-5117 (2007-2011 dissolved nitrate, orthophosphate, mean DTW & NAVD88 heads).",
            "sealed_virgin_holdout": True,
            "n_gw_sites": len(sir13_virgin_gw),
            **make_provenance(
                original_datum="NGVD29",
                datum_shift_ft=REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT,
                datum_method=DATUM_METHOD_3DEP_DTW,
                source_study_id="usgs_fish_creek_nutrients_2013_2016",
                source_dataset="fish_creek_sir2013_5117_gw_nitrate_holdout_navd88",
                source_pdf="usgs_sir_2013_5117.pdf",
                source_pages="pp. 23, 37-38, 43-45",
            ),
        },
        "sites": sir13_virgin_gw,
    }
    v4_json = virgin_dir / "fish_creek_sir2013_5117_gw_nitrate_holdout_navd88.json"
    v4_csv = virgin_dir / "fish_creek_sir2013_5117_gw_nitrate_holdout_navd88.csv"
    v4_fields = list(sir13_virgin_gw[0].keys())
    virgin_hashes[v4_json.name] = {"sha256": write_json_clean(v4_json, v4_payload), "n_sites": len(sir13_virgin_gw)}
    virgin_hashes[v4_csv.name] = {"sha256": write_csv_clean(v4_csv, sir13_virgin_gw, v4_fields), "n_rows": len(sir13_virgin_gw)}

    # B5. Corrected 2016-2026 Reach Balances (Gros Ventre + Flat Creek)
    v5_payload = {
        "meta": {
            "generated_at": now_utc,
            "purpose": "SEALED TIER A VIRGIN BLIND HOLDOUT: Out-of-sample 2016-2026 transfer-corrected seasonal reach-balance targets for Gros Ventre (Zenith - Kelly + South Park Supply Ditch) and Flat Creek (BlwCache - Cache - thaw_wells - ditch_in + net_diversions).",
            "sealed_virgin_holdout": True,
            "n_gv_months": len(reach_virgin["gros_ventre_zenith_minus_kelly_plus_ditch"]["monthly_targets_2016_2026"]),
            "n_fc_months": len(reach_virgin["flat_creek_blwcache_minus_cache_minus_thaw_plus_net_div"]["monthly_targets_2016_2026"]),
            **make_provenance(
                original_datum="FLUX_OR_CONC_DATUM_INVARIANT",
                datum_shift_ft=0.0,
                datum_method=DATUM_METHOD_INVARIANT,
                source_study_id="tcd_flat_creek_transfers_2019",
                source_dataset="corrected_reach_balance_2016_2026_holdout_navd88",
                source_pdf="tcd_flat_creek_plan_2019.pdf",
                source_pages="pp. 20-21 (paired with USGS NWIS 13014500, 13015000, 13018300, 13018350)",
            ),
        },
        **reach_virgin,
    }
    v5_json = virgin_dir / "corrected_reach_balance_2016_2026_holdout_navd88.json"
    virgin_hashes[v5_json.name] = {
        "sha256": write_json_clean(v5_json, v5_payload),
        "n_gv_months": len(reach_virgin["gros_ventre_zenith_minus_kelly_plus_ditch"]["monthly_targets_2016_2026"]),
        "n_fc_months": len(reach_virgin["flat_creek_blwcache_minus_cache_minus_thaw_plus_net_div"]["monthly_targets_2016_2026"]),
    }

    # -----------------------------------------------------------------------
    # C. Post-Run SHA-256 Immutability Verification & Both Manifests
    # -----------------------------------------------------------------------
    hashes_after = snapshot_all_8_studies()
    assert hashes_before == hashes_after, "IMMUTABILITY VIOLATION: one or more study archive files changed!"

    zero_leakage_audit = {
        "record_id_overlap_with_priors": len(overlap_ids),
        "n_prior_record_ids": len(prior_record_ids),
        "n_virgin_record_ids": len(virgin_record_ids),
        "outer_test_count": 0,
        "wy2016_2020_jac_count": 0,
        "sir2013_5117_gw_count": 0,
        "fish_creek_reaches_4_6_count": 0,
        "fish_creek_2006_flux_count": 0,
        "disjoint_verified": True,
    }

    priors_manifest = {
        "generated_at": now_utc,
        "manifest_type": "m10_science_priors",
        "all_8_studies_immutable_verified": True,
        "zero_leakage_audit": zero_leakage_audit,
        "outputs": priors_hashes,
        "original_study_input_sha256": hashes_after,
        **make_provenance(
            original_datum="MIXED_PORTED_TO_NAVD88",
            datum_shift_ft=REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT,
            datum_method=DATUM_METHOD_3DEP_DTW,
            source_study_id="m10_six_studies",
            source_dataset="priors_manifest",
            source_pdf="usgs_sir_2005_5133.pdf; usgs_sir_2009_5160.pdf; sir20255006.pdf; wrir_95_4204_report.pdf; usgs_sir_2016_5160.pdf; tcd_flat_creek_plan_2019.pdf; tcd_septic_exec_2022.pdf",
            source_pages="See individual dataset provenance",
        ),
    }
    write_json_clean(priors_dir / "priors_manifest.json", priors_manifest)

    virgin_manifest = {
        "generated_at": now_utc,
        "manifest_type": "m10_tier_a_virgin_blind_holdout_navd88",
        "sealed_holdout_firewall": "NEVER read by Step 3B or any build_*/run_gpu_* training/forcing/grid/transport script; opened ONLY by scripts/eval_m10_virgin_and_tierb.py.",
        "all_8_studies_immutable_verified": True,
        "zero_leakage_audit": zero_leakage_audit,
        "outputs": virgin_hashes,
        "original_study_input_sha256": hashes_after,
        **make_provenance(
            original_datum="MIXED_PORTED_TO_NAVD88",
            datum_shift_ft=REGIONAL_NGVD29_TO_NAVD88_SHIFT_FT,
            datum_method=DATUM_METHOD_3DEP_DTW,
            source_study_id="m10_six_studies",
            source_dataset="virgin_holdout_manifest",
            source_pdf="sir20255006.pdf; usgs_sir_2005_5133.pdf; usgs_sir_2009_5160.pdf; wrir_95_4204_report.pdf; usgs_sir_2013_5117.pdf; tcd_flat_creek_plan_2019.pdf",
            source_pages="See individual dataset provenance",
        ),
    }
    write_json_clean(virgin_dir / "virgin_holdout_manifest.json", virgin_manifest)

    summary = {
        "all_8_studies_hashed": len(hashes_after),
        "zero_leakage_audit": zero_leakage_audit,
        "priors_files": sorted(priors_hashes.keys()),
        "virgin_holdout_files": sorted(virgin_hashes.keys()),
        "counts": {
            "priors_fish_creek_r1_3": len(fc_priors["upper_seepage_reaches_1_3_2004"]),
            "priors_fish_creek_2005_flux": len(fc_priors["monthly_fluxes_2005_jun_dec"]),
            "priors_jac_wy2011_2015_wl": len(jac_priors["wy2011_2015_water_levels"]),
            "priors_jac_wy2011_2015_grad": len(jac_priors["wy2011_2015_gradients_azimuths"]),
            "priors_wrir95_dev_wells": len(wrir_priors["wrir95_dev_wells_navd88"]),
            "priors_amt_tdem_soundings": len(wrir_priors["amt_tdem_soundings"]),
            "priors_formation_kt_units": len(wrir_priors["formation_k_t_sy_priors"]),
            "virgin_jac_wy2016_2020_wl": len(jac_virgin["wy2016_2020_water_levels"]),
            "virgin_jac_wy2016_2020_grad": len(jac_virgin["wy2016_2020_gradients_azimuths"]),
            "virgin_jac_wy2016_2020_wq": len(jac_virgin["wy2016_2020_water_quality"]),
            "virgin_fish_creek_r4_6": len(fc_virgin["lower_seepage_reaches_4_6_2004"]),
            "virgin_fish_creek_2006_flux": len(fc_virgin["monthly_fluxes_2006_all_sections"]),
            "virgin_wrir95_outer_test_wells": len(wrir_virgin["wrir95_outer_test_wells_navd88"]),
            "virgin_sir2013_5117_gw_nitrate": len(sir13_virgin_gw),
            "virgin_corr_reach_gv_months": len(reach_virgin["gros_ventre_zenith_minus_kelly_plus_ditch"]["monthly_targets_2016_2026"]),
            "virgin_corr_reach_fc_months": len(reach_virgin["flat_creek_blwcache_minus_cache_minus_thaw_plus_net_div"]["monthly_targets_2016_2026"]),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
