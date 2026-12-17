#!/usr/bin/env python3
"""Render the unified Tufte warm-paper HTML validation report for out-of-sample
hydrogeologic studies (GRTE Kelly 2026 & WSEO West Bank 2005) vs. M8a.

Stages all validation figures, extraction QA overlays, and downloadable CSV/JSON
datasets into /hd2/cache/powjh-water-map/eval_runs/studies_validation/ so the
report is served cleanly on :8141 at http://homegpu:8141/studies_validation/.

Run with:
    /home/dev/.venv/bin/python scripts/render_studies_validation_report.py
"""

from __future__ import annotations

import html
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LightSource
import numpy as np

REPO_ROOT = Path("/srv/work/powjh-water-map")
STUDIES_ROOT = Path("/hd2/data/powjh-water-map/studies")
KELLY_DIR = STUDIES_ROOT / "grte_kelly_2026"
WB_DIR = STUDIES_ROOT / "west_bank_2005"

GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
FLOW_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz")
DEPLOY_MANIFEST = REPO_ROOT / "data" / "deploy_manifest.json"

OUT_DIR = Path("/hd2/cache/powjh-water-map/eval_runs/studies_validation")
ASSETS_DIR = OUT_DIR / "assets"
DOWNLOADS_DIR = OUT_DIR / "downloads"

FT_PER_M = 1.0 / 0.3048

# Tufte warm-paper palette
C_PAPER = "#f7f6f2"
C_SURFACE = "#fbfaf7"
C_INK = "#1f1d1a"
C_MUTED = "#5c574f"
C_RULE = "#d8d1c4"
C_RIVER = "#2c5d7c"
C_TERRACOTTA = "#a84a28"
C_MOSS = "#4a6b53"
C_AMBER = "#9e6b24"

VERDICT_META = {
    "SUPPORTED": {
        "label": "Supported",
        "cls": "supported",
        "order": 0,
    },
    "PARTIALLY_SUPPORTED": {
        "label": "Partially Supported",
        "cls": "partial",
        "order": 1,
    },
    "MODEL_BLIND_SPOT": {
        "label": "Model Blind Spot",
        "cls": "blind",
        "order": 2,
    },
    "REFUTED": {
        "label": "Refuted",
        "cls": "refuted",
        "order": 3,
    },
}

VALIDATION_FIGURES = [
    {
        "file": "val_overview_valley_map.png",
        "study_id": "all",
        "study_label": "Cross-Study Overview",
        "title": "Valley-Wide Blind Holdout Footprints & M8a Potentiometric Contours",
        "caption": (
            "Jackson Hole 3DEP hillshade with M8a steady-state Layer 1 water-table contours "
            "(ft NAVD88), primary river network, and insets for all 6 Kelly (2026) wells / "
            "Gerber (2012) seepage reach in the NE Gros Ventre fan and all 50 West Bank (2005) "
            "monitoring wells colored by peak shallow depth-to-water."
        ),
        "claims": ["K-01", "K-02", "K-05", "WB-01", "WB-02", "WB-05"],
    },
    {
        "file": "val_kelly_stratigraphy_k_declines.png",
        "study_id": "grte_kelly_2026",
        "study_label": "GRTE Kelly (2026)",
        "title": "Kelly Stratigraphy, Hydraulic Conductivity (K) & 48-Year Water-Level Trends",
        "caption": (
            "Comparison of M8a 6-layer vertical stacking ([1,1,1,5,5,6]) and horizontal K against "
            "NPS Test Well 1 & Test Well 2 lithology and pumping-test K (Teewinot blind parity at "
            "11.3 vs. 7.2-11.8 ft/d; shallow Zone 1 overprediction ~150x at TW1), plus 1979-2026 "
            "M8a heads vs. Slide 22 construction-to-Fall-2026 declines."
        ),
        "claims": ["K-01", "K-03", "K-04", "K-07"],
    },
    {
        "file": "val_kelly_seepage_and_pumping.png",
        "study_id": "grte_kelly_2026",
        "study_label": "GRTE Kelly (2026)",
        "title": "Gros Ventre Seepage Run (Gerber 2012) & TW1/TW2 Leaky Pumping Analysis",
        "caption": (
            "Oct 2008 Gerber et al. (2012) sub-reach gains/losses vs. M8a SP 120 q_riv along "
            "Gros Ventre chainage (net -72.4 vs. -77 cfs Kelly-to-Zenith loss; missed upstream "
            "and Zenith sill gains), alongside extracted Slide 31/33 1-minute pumping curves vs. "
            "Hantush-Jacob analytical drawdown."
        ),
        "claims": ["K-05", "K-06", "K-08"],
    },
    {
        "file": "val_kelly_nitrate_gap_vectors.png",
        "study_id": "grte_kelly_2026",
        "study_label": "GRTE Kelly (2026)",
        "title": "Kelly Nitrate Spatial Gradient, Unsewered Gap Parcels & M8a WNW Flow Field",
        "caption": (
            "M8a 283 deg WNW shallow flow vectors across Kelly townsite overlaid with Slide 41/42 "
            "nitrate measurements (TW1/TW2 0.11-0.16 mg/L, School #3 6.6 mg/L, private max 17 mg/L) "
            "and the 79 unsewered outside_gap_points omitted from M8a VPL1 (39 directly upgradient "
            "of School #3, 0 upgradient of TW1/TW2)."
        ),
        "claims": ["K-02", "K-09", "K-10"],
    },
    {
        "file": "val_wb_50well_head_dtw_parity.png",
        "study_id": "west_bank_2005",
        "study_label": "West Bank (2005)",
        "title": "50-Well Blind Holdout Head/DTW Parity, Datum Audit & WDEQ <4 ft Setback Map",
        "caption": (
            "214 contemporaneous well-date pairs across 50 completely unseen West Bank wells: "
            "R^2 = 0.9937 and MedAE = 2.81 ft after removing the +4.47 ft NAVD88-NGVD29 shift, "
            "datum-invariant DTW MedAE = 2.88 ft, and <4 ft WDEQ septic setback classification."
        ),
        "claims": ["WB-01", "WB-02", "WB-10"],
    },
    {
        "file": "val_wb_cross_sections_6transects.png",
        "study_id": "west_bank_2005",
        "study_label": "West Bank (2005)",
        "title": "All 6 West Bank Cross-Section Transects: Study Snapshots vs. M8a (1998/2002)",
        "caption": (
            "2x3 transect comparison of vector-extracted June/November water-table profiles against "
            "M8a SP 78/80 heads, illustrating westward Snake-to-Fish-Creek tilt, absence of Wilson "
            "pond mounding, local Village Flats ditch mounds, and the unmodeled 4-5 ft Tucker Ranch "
            "Reservoir drain at TCT-B9."
        ),
        "claims": ["WB-05", "WB-11", "WB-12"],
    },
    {
        "file": "val_wb_seasonal_amplitude_snowmelt.png",
        "study_id": "west_bank_2005",
        "study_label": "West Bank (2005)",
        "title": "Seasonal Amplitude Collapse (N->S Attenuation) & >40 F Early-Spring Snowmelt Pulse",
        "caption": (
            "48-well Appendix D seasonal ranges (6.83 ft median; 11.8 ft Village Flats to 6.1 ft "
            "Wilson) vs. M8a SP 64-104 compressed swings (3.90 ft median; 0.34x on Village Flats), "
            "plus extracted p. 11 daily TCT-A3 >40 F 10-day temperature thaw pulse missed by "
            "91-day quarterly stress periods."
        ),
        "claims": ["WB-03", "WB-04"],
    },
    {
        "file": "val_wb_gradients_azimuth_riv_flux.png",
        "study_id": "west_bank_2005",
        "study_label": "West Bank (2005)",
        "title": "Hydraulic Gradients, Snake/Fish Creek Exchange & SSW Plume Flow Azimuths",
        "caption": (
            "Blind parity on regional NE-to-SW gradients (C2->A2 4.15 vs. 4.07-4.28 ft/1,000 ft) "
            "and SSW flow azimuth (201.6 deg vs. 200-210 deg), contrasted with the refuted flat "
            "local Wilson TCT-A4->A5 gradient (3.0 vs. 7.7-11.3 ft/1,000 ft) and seasonal "
            "Snake River / Fish Creek q_riv flux switching."
        ),
        "claims": ["WB-06", "WB-07", "WB-08", "WB-09"],
    },
]

QA_OVERLAY_METADATA = {
    # Kelly (9)
    "qa_p20_monitored_wells_georef.png": (
        "grte_kelly_2026", "Slide 20", "kelly_sites_and_demand_p06_20_25",
        "Two-anchor north-up georeferencing of 6 Kelly wells & USGS 13014500",
        "TW1-TW2 114.7 vs 115 ft; TW2-Bonney 551.6 vs 550 ft",
    ),
    "qa_p21_bonney_house_gvr.png": (
        "grte_kelly_2026", "Slide 21", "bonney_house_gvr_timeseries_p21",
        "Bonney House Well elevation vs. Gros Ventre River flow (Sep 10 - Oct 15, 2026)",
        "864 hourly pairs; grid err 0.053 pt",
    ),
    "qa_p22_well_declines.png": (
        "grte_kelly_2026", "Slide 22", "well_construction_declines_p22",
        "Fall 2026 water-level declines since construction (4 Kelly wells)",
        "4 vector bars; max err 0.0012 ft",
    ),
    "qa_p26_lithology.png": (
        "grte_kelly_2026", "Slide 26", "test_well_lithology_ert_aquifer_props_p26_29_35_36",
        "TW1 (0-195 ft) and TW2 (0-287 ft) vector lithology & screen intervals",
        "15 intervals; tick err 0.0001 pt",
    ),
    "qa_p31_tw2_pumping.png": (
        "grte_kelly_2026", "Slide 31", "tw2_pumping_step_24hr_p31",
        "Test Well 2 step (66-124 gpm) & 24-hr (125 gpm) CTM marker centroids",
        "4,560 pts; grid err 0.060 pt; max 125.6 ft",
    ),
    "qa_p32_tw2_obs.png": (
        "grte_kelly_2026", "Slide 32", "tw2_nearby_wells_response_p32",
        "TW2 pumping vs. Bonney House & Kelly School #2/#3 water levels",
        "276 pts/series; grid err 0.054 pt",
    ),
    "qa_p33_tw1_pumping.png": (
        "grte_kelly_2026", "Slide 33", "tw1_pumping_step_24hr_p33",
        "Test Well 1 step & 24-hr (45 gpm, 11-hr boundary drop) CTM centroids",
        "4,413 pts; grid err 0.055 pt; drop at 668 min",
    ),
    "qa_p34_tw1_obs.png": (
        "grte_kelly_2026", "Slide 34", "tw1_nearby_wells_response_p34",
        "TW1 pumping vs. Bonney House & Kelly School #2/#3 water levels",
        "240 pts/series; grid err 0.040 pt",
    ),
    "qa_p42_nitrate_bars.png": (
        "grte_kelly_2026", "Slide 42", "water_quality_and_nitrate_p40_41_42",
        "Cross-source nitrate comparison bars (0.11 to 17.0 mg/L + 10 mg/L MCL)",
        "10 bars; bars 1-9 max err 0.0034 mg/L",
    ),
    # West Bank (13)
    "qa_xsec_p24_village_flats_1998.png": (
        "west_bank_2005", "p. 24", "cross_sections_36charts_p24_48",
        "Village Flats 1998 Elevation & DTW Excel SCN vector markers",
        "36 charts MedAE 0.0055 ft (MaxAE 0.036 ft)",
    ),
    "qa_xsec_p33_wilson_snake_1998.png": (
        "west_bank_2005", "p. 33", "cross_sections_36charts_p24_48",
        "Wilson to Snake River 1998 Elevation & DTW vector markers",
        "Surface-WT vs DTW verified <0.04 ft",
    ),
    "qa_xsec_p45_parallel_snake_1998.png": (
        "west_bank_2005", "p. 45", "cross_sections_36charts_p24_48",
        "Parallel to Snake River 1998 Elevation & DTW (Tucker Ranch TCT-B9)",
        "TCT-B9 4-5 ft drain verified to 0.006 ft",
    ),
    "qa_ts_p10_tctd1_snake_2002.png": (
        "west_bank_2005", "p. 10", "streamflow_snowmelt_well_timeseries_p07_12_16_17",
        "Daily TCT-D1 & TCT-B5 vs. Snake River at Moose (2002)",
        "365 daily vector pts/series",
    ),
    "qa_ts_p11_tcta3_temp_snowmelt_1998.png": (
        "west_bank_2005", "p. 11", "streamflow_snowmelt_well_timeseries_p07_12_16_17",
        "Daily TCT-A3 vs. Air Temp & 10-day moving avg >40 F threshold (1998)",
        "365 daily pts + 356 moving-avg pts",
    ),
    "qa_ts_p12_tcta3_fish_1998.png": (
        "west_bank_2005", "p. 12", "streamflow_snowmelt_well_timeseries_p07_12_16_17",
        "Daily TCT-A3 & TCT-A4 vs. Fish Creek discharge (1998)",
        "365 daily vector pts/series",
    ),
    "qa_p49_tctb9_june1999.png": (
        "west_bank_2005", "p. 49", "hourly_pumping_and_thiem_p18_21_49_51",
        "TCT-B9 June 1999 hourly pumping drawdown events (permits sanitized)",
        "720 hourly vector pts; 0 PII",
    ),
    "qa_p51_thiem_drawdown.png": (
        "west_bank_2005", "p. 51", "hourly_pumping_and_thiem_p18_21_49_51",
        "Thiem steady-state drawdown vs. radial distance (3 aquifer curves)",
        "36 pts; analytical MedAE 0.0076 ft",
    ),
    "qa_appd_p68_tcta1_a2.png": (
        "west_bank_2005", "p. 68", "appendix_d_hydrographs_49wells_p68_92",
        "Appendix D CV red-mask digitization: TCT-A1 & TCT-A2 (1994-2004)",
        "Jan 1 gridlines anchored; MedAE 0.085 ft",
    ),
    "qa_appd_p75_tctb9_b10.png": (
        "west_bank_2005", "p. 75", "appendix_d_hydrographs_49wells_p68_92",
        "Appendix D CV digitization: TCT-B9 (Tucker Ranch) & TCT-B10",
        "Continuous vs. dotted gap mask verified",
    ),
    "qa_appd_p78_tctc3_c4.png": (
        "west_bank_2005", "p. 78", "appendix_d_hydrographs_49wells_p68_92",
        "Appendix D CV digitization: Village Flats TCT-C3 & TCT-C4 (high swing)",
        "Captures -5..20 ft axis & 13-15 ft range",
    ),
    "qa_appd_p92_tc14_15.png": (
        "west_bank_2005", "p. 92", "appendix_d_hydrographs_49wells_p68_92",
        "Appendix D CV digitization: TC-14 (0..10 ft) & TC-15 (-5..20 ft)",
        "Verified against App. C extrema",
    ),
    "qa_appd_contact_sheet.png": (
        "west_bank_2005", "pp. 68-92", "appendix_d_hydrographs_49wells_p68_92",
        "Contact-sheet QA summary across all 49 unique Appendix D hydrographs",
        "41 unclipped wells MedAE 0.085 ft; xsec MedAE 0.213 ft",
    ),
}

M9_ROADMAP = [
    {
        "priority": "P0",
        "title": "Ingest Outside-Survey Unsewered Parcels (79 Kelly Gap Points) into 3D Nitrate Transport",
        "claims": ["K-10", "K-09"],
        "todo_ref": "docs/m9_model_todo.md Item #1",
        "target_files": "scripts/run_gpu_valley_1915_2026.py",
        "m8a_failure": (
            "M8a VPL1 predicts 0.00 mg/L nitrate at Kelly School #3 (observed 6.6 mg/L; private "
            "max 17.0 mg/L) because septic_systems.geojson truncates at lon -110.6789 near Moose."
        ),
        "m9_action": (
            "Feed deduplicated outside_gap_points (675 valley parcels, including 79 in Kelly; 39 "
            "directly upgradient of School #3 along M8a's 283 deg WNW flow field) with vadose "
            "attenuation and slope-diversion logic; keep TW1/TW2 (<0.5 mg/L) as upgradient "
            "negative controls."
        ),
        "verification_gate": (
            "TW1/TW2 < 0.5 mg/L, NPS-DOM-140 ~0.5-1.5 mg/L, Kelly School #3 within 3-9 mg/L "
            "without regressing South Park / Fish Creek / Hoback gates."
        ),
    },
    {
        "priority": "P0",
        "title": "Subdivide Coarse Alluvial Zones on Fine-Grained Valley Margins (Kelly Terrace & Wilson Piedmont)",
        "claims": ["K-04", "WB-08", "K-02"],
        "todo_ref": "New M9 Flow Upgrade (Validated by Both Refuted Claims)",
        "target_files": "scripts/build_mf6_grid.py, scripts/build_gpu_flow_3d.py",
        "m8a_failure": (
            "Zone 1 lumps Bull Lake till/outwash terrace silt with active river cobbles (TW1 "
            "kh = 1,287-1,506 vs. 2.8-16.8 ft/d, ~150x high); uniform Zone 8 (~1,080 ft/d) "
            "flattens Wilson TCT-A4->A5 gradient from 7.7-11.3 to 3.0 ft/1,000 ft."
        ),
        "m9_action": (
            "Use WSGS 1:24k surficial geology (data/geology_detailed.geojson Qg2/gbl/top and "
            "Wilson landslide/fine-alluvium polygons) to split terrace/piedmont margins into "
            "lower-K sub-zones (priors 10-80 ft/d at Kelly terrace, 50-200 ft/d at Wilson margin) "
            "while retaining Zone 5 Teewinot (~11 ft/d) and bulk Zone 8 T (~120k-195k ft^2/d)."
        ),
        "verification_gate": (
            "TW1 L0-L2 kh within 5-50 ft/d; Bonney-to-School head drop steepens from 6.6 toward "
            "17.5 ft; Wilson TCT-A4->A5 gradient increases into 6.5-12.0 ft/1,000 ft."
        ),
    },
    {
        "priority": "P0",
        "title": "Upgrade Transient Flow from Quarterly (91-day) to Monthly Stress Periods + Degree-Day Snowmelt & Rated River Stages",
        "claims": ["WB-03", "WB-04", "WB-02", "K-06", "K-07"],
        "todo_ref": "New M9 Transient Upgrade (Resolves Seasonal Compression & Early Thaw)",
        "target_files": "scripts/build_gpu_flow_3d.py, scripts/fetch_prism_climate.py",
        "m8a_failure": (
            "91-day quarterly SPs compress West Bank seasonal swing to 0.59x (0.34x on Village "
            "Flats: 4.0 vs. 11.8 ft), cause 9/43 false negatives on <4 ft WDEQ septic setback, "
            "and completely smear the late-Mar/early-Apr >40 F valley-floor snowmelt pulse."
        ),
        "m9_action": (
            "Switch transient flow to monthly (30-day) stress periods; drive Snake River RIV "
            "stages directly from monthly USGS 13013650/13018750 rating curves; add a daily "
            "38-40 F degree-day valley snowmelt gate in fetch_prism_climate.py; calibrate Village "
            "Flats Sy and May-Jul flood-irrigation recharge against all 49 Appendix D hydrographs."
        ),
        "verification_gate": (
            "48-well median swing ratio rises from 0.59x to 0.85-1.15x; Village Flats swing >8 ft; "
            "<4 ft WDEQ setback recall >= 90%; TCT-A3 reproduces March-April pre-runoff rise."
        ),
    },
    {
        "priority": "P1",
        "title": "Add Excavated Gravel-Pit / Amenity Reservoir Spillway DRN Cells (Tucker Ranch 10159Res/10160Res)",
        "claims": ["WB-12", "WB-01", "WB-02"],
        "todo_ref": "New M9 Boundary Upgrade",
        "target_files": "scripts/build_mf6_grid.py",
        "m8a_failure": (
            "Zero excavated-lake DRN cells exist in M8a, leaving TCT-B9 5.0 ft too shallow in "
            "June 1998 (3.33 vs. 8.34 ft DTW) and missing the flattened 1.4-3.3 ft/1,000 ft "
            "B9->B10 gradient."
        ),
        "m9_action": (
            "Encode spillway-controlled excavated reservoirs (starting with Tucker Ranch Nos. 23 "
            "& 24 at ~6,190.5 and 6,188.5 ft NAVD88 after +4.47 ft datum conversion) as MODFLOW "
            "DRN cells along the excavated lake footprints."
        ),
        "verification_gate": (
            "TCT-B9 simulated June 1998 DTW within 7.0-9.5 ft (eliminating the <4 ft false "
            "positive) and B9->B10 gradient within 1.5-3.5 ft/1,000 ft."
        ),
    },
    {
        "priority": "P1",
        "title": "Refine Gros Ventre & West Bank Stream-Aquifer Boundaries (Gerber Sub-Reaches, Upper Fish Creek & Irrigation Ditches)",
        "claims": ["K-05", "WB-05", "WB-06", "WB-11"],
        "todo_ref": "New M9 River/Ditch Calibration Targets",
        "target_files": "scripts/build_mf6_grid.py, scripts/build_gpu_flow_3d.py",
        "m8a_failure": (
            "Gros Ventre misses +43 cfs upstream canyon gain and +42 cfs Zenith bedrock-sill gain; "
            "Fish Creek headwater stops 480 m east of Village Flats crossing; November Snake "
            "Phillips->Hwy 22 stays losing (+7.9 cfs/mi) instead of neutral; ditch mounds smoothed."
        ),
        "m9_action": (
            "Add Gerber (2012) sub-reach flux targets (+43, -119, +42 cfs) and Zenith low-K "
            "sill constriction; extend gid=4 Fish Creek/Lake Creek RIV headwater northwest to "
            "E=512,250, N=4,824,000; add seasonal May-Sep ditch seepage (Bennie Linn, Granite "
            "Creek Supplemental, Sebastian Ditch) and bank-resolved Snake RIV diagnostics."
        ),
        "verification_gate": (
            "Gros Ventre reproduces upstream gain, fan loss, and Zenith gain signs; Village Flats "
            "Snake-to-Fish-Creek head drop within 4-7 ft; Nov Phillips->Hwy 22 flux within +/-3 cfs/mi."
        ),
    },
    {
        "priority": "P2",
        "title": "Add Sub-Grid Well-Interference Screening, Kelly Teewinot Aquitard Split & 56-Well Blind Benchmark Suite",
        "claims": ["K-01", "K-03", "K-08", "WB-01", "WB-07", "WB-09", "WB-10"],
        "todo_ref": "docs/m9_model_todo.md Verification Checklist + eval_holdout_flow.py",
        "target_files": "scripts/eval_holdout_flow.py, scripts/build_mf6_grid.py",
        "m8a_failure": (
            "100 m (328 ft) grid cells place TW1 and TW2 (115 ft apart) in one cell and average "
            "the 60 ft clay-rich upper Teewinot aquitard with TW2's 31 ft productive bed; "
            "neither study's 56 wells were in M8a's automated regression suite."
        ),
        "m9_action": (
            "Increase L2/L3 vertical anisotropy (kh/kv ~25-50) beneath Kelly to capture the clay-rich "
            "Teewinot aquitard; pair 100 m M9 heads with an analytical Peaceman/Hantush sub-grid "
            "drawdown estimator for well-interference screening; register all 50 West Bank wells "
            "(NAVD88-adjusted) + 6 Kelly wells + p. 14 gradients as permanent blind benchmarks."
        ),
        "verification_gate": (
            "West Bank 50-well DTW RMSE < 2.5 ft (down from 4.49 ft), C2->A2 gradient within 5%, "
            "SSW azimuth within 195-210 deg, and Teewinot kh retained at 8-12 ft/d."
        ),
    },
]


def esc(v: Any) -> str:
    return html.escape(str(v if v is not None else "--"))


def fmt_metric_value(val: Any) -> str:
    if val is None:
        return "--"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        if abs(val) >= 10:
            return f"{val:.2f}"
        return f"{val:.3f}".rstrip("0").rstrip(".")
    if isinstance(val, list):
        if len(val) == 2 and all(isinstance(x, (int, float)) for x in val):
            return f"{fmt_metric_value(val[0])} to {fmt_metric_value(val[1])}"
        return ", ".join(fmt_metric_value(x) for x in val)
    if isinstance(val, dict):
        parts = []
        for k, v in list(val.items())[:4]:
            parts.append(f"{k}: {fmt_metric_value(v)}")
        return "; ".join(parts)
    return str(val)


def humanize_key(k: str) -> str:
    replacements = {
        "m8a_": "M8a ",
        "m8_": "M8a ",
        "tw1_": "TW1 ",
        "tw2_": "TW2 ",
        "dtw": "DTW",
        "swl": "SWL",
        "medae": "MedAE",
        "rmse": "RMSE",
        "iqr": "IQR",
        "ft2": "ft^2",
        "ft_d": "ft/d",
        "ftd": "ft/d",
        "ft_per_1000ft": "ft/1,000 ft",
        "ft_per_km": "ft/km",
        "mg_l": "mg/L",
        "cfs_per_mi": "cfs/mi",
        "gpd_per_ft": "gpd/ft",
        "vpl1": "VPL1",
        "ff3d": "FF3D",
        "appc": "App. C",
        "appd": "App. D",
        "tctb9": "TCT-B9",
        "tcta3": "TCT-A3",
        "sch3": "School #3",
        "gvr": "GVR",
        "no3": "NO3",
        "sp120": "SP 120",
        "r2": "R^2",
        "degF": "deg F",
        "deg": "deg",
    }
    s = k
    for old, new in replacements.items():
        s = s.replace(old, new)
    s = s.replace("_", " ").strip()
    return s[0].upper() + s[1:] if s else s


def summarize_metrics_dict(d: dict[str, Any], max_rows: int = 6) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for k, v in d.items():
        if isinstance(v, dict):
            # Flatten compactly for known nested objects
            sub_items = []
            for sk, sv in v.items():
                if isinstance(sv, dict):
                    continue
                if sk in (
                    "row", "col", "dist_m", "study_drilled_year",
                    "m8a_baseline_year", "m8a_drop_q3_to_2026q3_ft",
                    "m8a_drop_q2_to_2026q4_ft", "m8a_1979_2026_range_ft",
                    "m8a_mean_seasonal_swing_ft",
                ):
                    continue
                sub_items.append(f"{sk.replace('_', ' ')}={fmt_metric_value(sv)}")
            if sub_items:
                rows.append((humanize_key(k), ", ".join(sub_items[:4])))
        else:
            rows.append((humanize_key(k), fmt_metric_value(v)))
        if len(rows) >= max_rows:
            break
    return rows


def render_overview_valley_map(out_path: Path) -> None:
    """Render Tufte warm-paper valley-wide overview map + Kelly & West Bank insets."""
    g = np.load(GRID_NPZ)
    xc = g["xc"]  # (355,) easting m
    yc = g["yc"]  # (490,) northing m (north -> south)
    top_m = g["top_m"]  # (490, 355)
    idomain = g["idomain"][0]  # (490, 355)
    riv_cells = g["riv_cells"]  # (4368, 8)

    with np.load(FLOW_NPZ) as fl:
        h_ss_l1 = fl["h_ss"][0].copy()  # (490, 355) meters NAVD88

    kelly_sites = json.loads(
        (KELLY_DIR / "datasets" / "kelly_sites_and_demand_p06_20_25.json").read_text()
    )["records"]
    wb_wells = json.loads(
        (WB_DIR / "datasets" / "monitoring_wells_master_appc_p65.json").read_text()
    )["records"]

    # Convert grid coordinates to km for clean Tufte axis ticks
    xc_km = xc / 1000.0
    yc_km = yc / 1000.0
    extent_km = [xc_km[0] - 0.05, xc_km[-1] + 0.05, yc_km[-1] - 0.05, yc_km[0] + 0.05]

    # Hillshade on 3DEP top_m
    top_fill = np.where(np.isfinite(top_m), top_m, np.nanmedian(top_m))
    ls = LightSource(azdeg=315, altdeg=40)
    hs = ls.hillshade(top_fill, vert_exag=2.0, dx=100.0, dy=100.0)
    # Warm-paper tinted shaded relief (very subtle outside active aquifer)
    active = idomain > 0
    rgb = np.zeros((*hs.shape, 3), dtype=float)
    # Warm parchment base tinted by hillshade
    base_active = np.array([0.969, 0.965, 0.949])
    base_mtn = np.array([0.915, 0.905, 0.882])
    shade = 0.78 + 0.22 * hs
    for ch in range(3):
        rgb[:, :, ch] = np.where(active, base_active[ch] * shade, base_mtn[ch] * (0.72 + 0.28 * hs))
    rgb = np.clip(rgb, 0.0, 1.0)

    # Water table in ft NAVD88 (masked outside active valley/foothill aquifer to avoid alpine contour clutter)
    valley_mask = active & np.isfinite(h_ss_l1) & (h_ss_l1 > 1000.0) & (top_m < 2320.0)
    wt_ft = np.where(valley_mask, h_ss_l1 * FT_PER_M, np.nan)

    # River coordinates grouped by group_id
    def riv_xy(gids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        mask = np.isin(riv_cells[:, 2].astype(int), gids)
        rows = riv_cells[mask, 0].astype(int)
        cols = riv_cells[mask, 1].astype(int)
        ch = riv_cells[mask, 5]
        order = np.argsort(ch)
        return xc_km[cols[order]], yc_km[rows[order]]

    halo = dict(boxstyle="round,pad=0.18", facecolor=C_PAPER, edgecolor="none", alpha=0.84)

    fig = plt.figure(figsize=(14.0, 8.6), dpi=180, facecolor=C_PAPER)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.05], height_ratios=[0.96, 1.16],
                          wspace=0.16, hspace=0.28, left=0.055, right=0.975, top=0.895, bottom=0.07)

    ax_main = fig.add_subplot(gs[:, 0])
    ax_kelly = fig.add_subplot(gs[0, 1])
    ax_wb = fig.add_subplot(gs[1, 1])

    def style_map_ax(ax: plt.Axes) -> None:
        ax.set_facecolor(C_PAPER)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(C_RULE)
            ax.spines[sp].set_linewidth(0.8)
        ax.tick_params(colors=C_MUTED, labelsize=8, length=3)

    # --- Panel A: Valley-Wide Overview ---
    style_map_ax(ax_main)
    ax_main.imshow(rgb, extent=extent_km, origin="upper", aspect="equal", interpolation="bilinear")

    ax_main.contour(xc_km, yc_km, active.astype(float), levels=[0.5],
                    colors=[C_MUTED], linewidths=0.7, linestyles=":", alpha=0.7)

    levels_main = np.arange(5900, 6900, 100)
    cs = ax_main.contour(xc_km, yc_km, wt_ft, levels=levels_main,
                         colors=[C_RIVER], linewidths=0.6, alpha=0.45)
    ax_main.clabel(cs, levels=levels_main[::2], fmt="%d ft", fontsize=6.5, inline=True, colors=C_RIVER)

    for gids, lw, alpha in [
        ([1, 2], 1.6, 0.85),
        ([3], 1.3, 0.85),
        ([4], 1.1, 0.85),
        ([5, 6], 1.0, 0.70),
        ([7], 1.1, 0.70),
    ]:
        rx, ry = riv_xy(gids)
        ax_main.scatter(rx, ry, s=lw * 1.6, color=C_RIVER, alpha=alpha, edgecolors="none", zorder=3)

    k_wells = [s for s in kelly_sites if s["site_type"] in ("test_well", "monitoring_well", "public_supply_well")]
    ax_main.scatter(
        [s["utm_e_m"] / 1000.0 for s in k_wells],
        [s["utm_n_m"] / 1000.0 for s in k_wells],
        s=36, color=C_TERRACOTTA, edgecolor=C_PAPER, linewidth=0.6, zorder=6,
        label="Study 1: Kelly wells (n = 6, 2026)",
    )
    ax_main.scatter(
        [w["utm_e_m"] / 1000.0 for w in wb_wells],
        [w["utm_n_m"] / 1000.0 for w in wb_wells],
        s=22, color=C_MOSS, edgecolor=C_PAPER, linewidth=0.45, zorder=5,
        label="Study 2: West Bank wells (n = 50, 1994-2004)",
    )

    kelly_box = (519.8, 4822.2, 14.2, 10.6)
    wb_box = (508.5, 4804.0, 11.2, 24.5)
    for (bx, by, bw, bh), col, lbl, ly in [
        (kelly_box, C_TERRACOTTA, "Inset B: Kelly & Gros Ventre Fan", 4833.5),
        (wb_box, C_MOSS, "Inset C: West Bank (50 wells)", 4802.2),
    ]:
        rect = mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor=col,
                                  linewidth=1.3, linestyle="--", zorder=7)
        ax_main.add_patch(rect)
        ax_main.text(bx, ly, lbl, fontsize=7.6, fontweight="bold", color=col,
                     ha="left", va="bottom" if ly > by else "top", bbox=halo, zorder=8)

    ax_main.text(520.3, 4815.5, "Snake River", fontsize=7.5, color=C_RIVER,
                 rotation=58, ha="center", va="center", style="italic")
    ax_main.text(526.8, 4828.3, "Gros Ventre R.", fontsize=7.2, color=C_RIVER,
                 rotation=18, ha="center", va="center", style="italic")
    ax_main.text(510.0, 4817.5, "Fish Ck", fontsize=7.0, color=C_RIVER,
                 rotation=75, ha="center", va="center", style="italic")
    ax_main.text(522.0, 4805.0, "Flat Ck", fontsize=7.0, color=C_RIVER,
                 rotation=40, ha="center", va="center", style="italic")
    ax_main.text(522.6, 4813.8, "Jackson", fontsize=7.8, color=C_INK, fontweight="bold", bbox=halo)

    ax_main.set_xlim(504.5, 539.5)
    ax_main.set_ylim(4789.0, 4836.5)
    ax_main.set_xlabel("UTM Zone 12N Easting (km)", fontsize=8.5, color=C_MUTED)
    ax_main.set_ylabel("UTM Zone 12N Northing (km)", fontsize=8.5, color=C_MUTED)
    ax_main.set_title("A. Jackson Hole M8a Domain & Blind Holdout Footprints",
                      fontsize=10, fontweight="bold", color=C_INK, loc="left", pad=8)
    ax_main.legend(loc="lower right", frameon=True, facecolor=C_SURFACE, edgecolor=C_RULE,
                   fontsize=7.5, borderpad=0.5)

    # --- Panel B: Kelly & Gros Ventre Fan Inset ---
    style_map_ax(ax_kelly)
    ax_kelly.imshow(rgb, extent=extent_km, origin="upper", aspect="equal", interpolation="bilinear")
    levels_k = np.arange(6300, 6800, 25)
    csk = ax_kelly.contour(xc_km, yc_km, wt_ft, levels=levels_k,
                           colors=[C_RIVER], linewidths=0.6, alpha=0.45)
    ax_kelly.clabel(csk, levels=levels_k[::2], fmt="%d", fontsize=6.5, inline=True, colors=C_RIVER)

    gv_mask = riv_cells[:, 2].astype(int) == 3
    gv_rows = riv_cells[gv_mask, 0].astype(int)
    gv_cols = riv_cells[gv_mask, 1].astype(int)
    gv_ch = riv_cells[gv_mask, 5]
    gv_x = xc_km[gv_cols]
    gv_y = yc_km[gv_rows]
    m_up = gv_ch < 0.3956
    m_mid = (gv_ch >= 0.3956) & (gv_ch <= 0.8406)
    m_dn = gv_ch > 0.8406
    ax_kelly.scatter(gv_x[m_up], gv_y[m_up], s=11, color=C_MOSS, zorder=4, label="Gerber +43 cfs gain (Sites 1-2)")
    ax_kelly.scatter(gv_x[m_mid], gv_y[m_mid], s=11, color=C_TERRACOTTA, zorder=4, label="Gerber -119 cfs fan loss (Sites 2-7)")
    ax_kelly.scatter(gv_x[m_dn], gv_y[m_dn], s=11, color=C_RIVER, zorder=4, label="Gerber +42 cfs Zenith gain (Sites 7-8)")

    sx, sy = riv_xy([1, 2])
    ax_kelly.scatter(sx, sy, s=6, color=C_RIVER, alpha=0.45, zorder=3)

    # Place labels cleanly inside bounds with halos
    label_targets = {
        "TW1": (530.8, 4832.15, "TW1 / TW2 (test wells)", "left"),
        "NPS-BH-65": (531.0, 4828.9, "NPS-BH-65", "left"),
        "KELLY-SCH-3": (525.5, 4830.6, "Kelly School #2/#3", "right"),
        "NPS-DOM-140": (526.6, 4832.15, "NPS-DOM-140", "right"),
        "USGS-13014500": (529.7, 4827.5, "USGS 13014500 (Kelly)", "right"),
    }
    for s in kelly_sites:
        sid = s["site_id"]
        x, y = s["utm_e_m"] / 1000.0, s["utm_n_m"] / 1000.0
        if s["site_type"] == "streamgage":
            ax_kelly.scatter([x], [y], s=44, marker="^", color=C_INK, edgecolor=C_PAPER, linewidth=0.6, zorder=7)
        elif s["site_type"] in ("test_well", "monitoring_well", "public_supply_well"):
            col = C_TERRACOTTA if s["site_type"] == "test_well" else C_AMBER
            ax_kelly.scatter([x], [y], s=36, color=col, edgecolor=C_PAPER, linewidth=0.6, zorder=7)
        if sid in label_targets:
            tx, ty, lbl, ha_mode = label_targets[sid]
            ax_kelly.annotate(
                lbl, xy=(x, y), xytext=(tx, ty),
                fontsize=6.9, fontweight="bold" if sid == "TW1" else "normal", color=C_INK,
                bbox=halo, ha=ha_mode, va="center",
                arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.65), zorder=8,
            )

    zen_x = xc_km[158]
    zen_y = yc_km[137]
    ax_kelly.scatter([zen_x], [zen_y], s=40, marker="^", color=C_RIVER, edgecolor=C_PAPER, linewidth=0.6, zorder=7)
    ax_kelly.annotate("USGS 13015000\n(Zenith)", xy=(zen_x, zen_y), xytext=(520.2, 4825.6),
                      fontsize=6.9, color=C_RIVER, bbox=halo, ha="left",
                      arrowprops=dict(arrowstyle="-", color=C_RIVER, lw=0.65), zorder=8)

    ax_kelly.set_xlim(519.4, 535.4)
    ax_kelly.set_ylim(4822.2, 4833.2)
    ax_kelly.set_xlabel("UTM Easting (km)", fontsize=8, color=C_MUTED)
    ax_kelly.set_ylabel("UTM Northing (km)", fontsize=8, color=C_MUTED)
    ax_kelly.set_title("B. GRTE Kelly (2026) & Gros Ventre Seepage Reach",
                       fontsize=9.5, fontweight="bold", color=C_TERRACOTTA, loc="left", pad=7)
    ax_kelly.legend(loc="lower right", frameon=True, facecolor=C_SURFACE, edgecolor=C_RULE,
                    fontsize=6.7, borderpad=0.4, markerscale=1.1)

    # --- Panel C: West Bank 50-Well Network Inset ---
    style_map_ax(ax_wb)
    ax_wb.imshow(rgb, extent=extent_km, origin="upper", aspect="equal", interpolation="bilinear")
    levels_wb = np.arange(5950, 6450, 40)
    csw = ax_wb.contour(xc_km, yc_km, wt_ft, levels=levels_wb,
                        colors=[C_RIVER], linewidths=0.55, alpha=0.42)
    ax_wb.clabel(csw, levels=levels_wb[::2], fmt="%d", fontsize=6.2, inline=True, colors=C_RIVER)

    for gids, lw in [([1, 2], 1.7), ([4], 1.2)]:
        rx, ry = riv_xy(gids)
        ax_wb.scatter(rx, ry, s=lw * 2.2, color=C_RIVER, alpha=0.82, edgecolors="none", zorder=3)

    lt4 = [w for w in wb_wells if w["highest_dtw_ft"] is not None and w["highest_dtw_ft"] < 4.0]
    bw45 = [w for w in wb_wells if w["highest_dtw_ft"] is not None and 4.0 <= w["highest_dtw_ft"] < 5.0]
    gt5 = [w for w in wb_wells if w["highest_dtw_ft"] is None or w["highest_dtw_ft"] >= 5.0]

    ax_wb.scatter([w["utm_e_m"] / 1000.0 for w in lt4], [w["utm_n_m"] / 1000.0 for w in lt4],
                  s=28, color=C_TERRACOTTA, edgecolor=C_PAPER, linewidth=0.5, zorder=6,
                  label=f"Peak DTW < 4 ft (n = {len(lt4)}, WDEQ setback)")
    ax_wb.scatter([w["utm_e_m"] / 1000.0 for w in bw45], [w["utm_n_m"] / 1000.0 for w in bw45],
                  s=28, color=C_AMBER, edgecolor=C_PAPER, linewidth=0.5, zorder=6,
                  label=f"Peak DTW 4-5 ft (n = {len(bw45)})")
    ax_wb.scatter([w["utm_e_m"] / 1000.0 for w in gt5], [w["utm_n_m"] / 1000.0 for w in gt5],
                  s=36, marker="s", color=C_MOSS, edgecolor=C_PAPER, linewidth=0.6, zorder=7,
                  label=f"Peak DTW > 5 ft / hand (n = {len(gt5)})")

    wb_by_id = {w["well_id"]: w for w in wb_wells}
    wb_annots = [
        ("TCT-D3", "TCT-D3\n(bench >9 ft)", (506.0, 4825.8), "left"),
        ("TCT-C4", "Village Flats\n(13-15 ft swing)", (519.2, 4824.8), "left"),
        ("TCT-B9", "TCT-B9\n(Tucker Ranch drain)", (518.6, 4819.3), "left"),
        ("TCT-A4", "TCT-A4/A5\n(steep Wilson grad)", (505.5, 4814.5), "left"),
    ]
    for wid, txt, (tx, ty), ha in wb_annots:
        if wid in wb_by_id:
            w = wb_by_id[wid]
            x, y = w["utm_e_m"] / 1000.0, w["utm_n_m"] / 1000.0
            ax_wb.annotate(
                txt, xy=(x, y), xytext=(tx, ty),
                fontsize=6.9, color=C_INK, bbox=halo, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.65), zorder=8,
            )

    ax_wb.set_xlim(504.8, 529.5)
    ax_wb.set_ylim(4804.0, 4828.6)
    ax_wb.set_xlabel("UTM Easting (km)", fontsize=8, color=C_MUTED)
    ax_wb.set_ylabel("UTM Northing (km)", fontsize=8, color=C_MUTED)
    ax_wb.set_title("C. WSEO West Bank (2005): 50 Blind Monitoring Wells",
                    fontsize=9.5, fontweight="bold", color=C_MOSS, loc="left", pad=7)
    ax_wb.legend(loc="lower right", frameon=True, facecolor=C_SURFACE, edgecolor=C_RULE,
                 fontsize=6.4, borderpad=0.35)

    fig.suptitle(
        "Out-of-Sample Hydrogeologic Validation Footprints vs. M8a Potentiometric Surface",
        fontsize=13, fontweight="bold", fontfamily="serif", color=C_INK, x=0.06, ha="left", y=0.965,
    )
    fig.text(
        0.06, 0.933,
        "56 blind holdout wells (0/56 calibrated in M8a): 6 Kelly wells (NPS WRD Dec 2026) + 50 West Bank wells (WSEO May 2005); M8a steady-state Layer 1 contours (ft NAVD88).",
        fontsize=8.5, color=C_MUTED, ha="left",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=C_PAPER)
    plt.close(fig)


def stage_assets_and_downloads(
    kelly_manifest: dict[str, Any], wb_manifest: dict[str, Any]
) -> dict[str, int]:
    """Copy all validation figures, QA overlays, and CSV/JSON datasets into eval_runs/studies_validation."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (DOWNLOADS_DIR / "grte_kelly_2026").mkdir(parents=True, exist_ok=True)
    (DOWNLOADS_DIR / "west_bank_2005").mkdir(parents=True, exist_ok=True)

    counts = {"val_plots": 0, "qa_overlays": 0, "downloads": 0}

    for study_dir, study_id in [(KELLY_DIR, "grte_kelly_2026"), (WB_DIR, "west_bank_2005")]:
        # Copy validation plots
        for p in sorted((study_dir / "m8a_plots").glob("val_*.png")):
            shutil.copy2(p, ASSETS_DIR / p.name)
            counts["val_plots"] += 1

        # Copy QA overlays
        for p in sorted((study_dir / "qa_overlays").glob("qa_*.png")):
            shutil.copy2(p, ASSETS_DIR / p.name)
            counts["qa_overlays"] += 1

        # Copy top-level JSON metadata + all CSV/JSON datasets
        dl_study = DOWNLOADS_DIR / study_id
        for meta_name in ("manifest.json", "claims_evaluation.json"):
            shutil.copy2(study_dir / meta_name, dl_study / meta_name)
            counts["downloads"] += 1
        for p in sorted((study_dir / "datasets").glob("*")):
            if p.suffix in (".csv", ".json"):
                shutil.copy2(p, dl_study / p.name)
                counts["downloads"] += 1

    # Overview map counts as a validation figure too
    counts["val_plots"] += 1
    return counts


def format_qa_summary(ds: dict[str, Any]) -> str:
    qm = ds.get("qa_metrics") or {}
    if qm.get("value_range_check"):
        return str(qm["value_range_check"])
    parts = []
    if "elev_minus_wt_vs_dtw_med_err_ft" in qm:
        parts.append(
            f"36 charts; Elev-WT vs DTW MedAE {qm['elev_minus_wt_vs_dtw_med_err_ft']:.4f} ft "
            f"(MaxAE {qm['elev_minus_wt_vs_dtw_max_err_ft']:.4f} ft)"
        )
    if "thiem_analytical_med_err_ft" in qm:
        parts.append(
            f"{qm.get('charts_extracted', 10)} charts; Thiem analytical MedAE "
            f"{qm['thiem_analytical_med_err_ft']:.4f} ft; 5 private permits sanitized"
        )
    if "appc_range_med_abs_diff_ft" in qm:
        parts.append(
            f"49 unique wells (TC-11 dup removed); App. C range MedAE "
            f"{qm['appc_range_med_abs_diff_ft']:.3f} ft; xsec MedAE {qm['xsec_snapshot_med_abs_err_ft']:.3f} ft"
        )
    if "well_count" in qm:
        parts.append(
            f"{qm['well_count']} wells ({qm.get('in_app_d_count', 49)} in App. D); "
            f"{qm.get('peak_dtw_lt_4ft_count', 43)} peak <4 ft, {qm.get('peak_dtw_lt_5ft_count', 47)} peak <5 ft"
        )
    if "p14_gradient_rows" in qm:
        parts.append(
            f"p.14 gradients ({qm['p14_gradient_rows']} rows), p.17 snapshots ({qm['p17_snapshot_rows']}), "
            f"p.53 transects ({qm['p53_transect_rows']})"
        )
    if "charts_extracted" in qm and not parts:
        parts.append(f"{qm['charts_extracted']} daily/rating vector charts extracted")
    return "; ".join(parts) if parts else str(qm.get("method", "Verified"))


def render_html(
    kelly_manifest: dict[str, Any],
    kelly_eval: dict[str, Any],
    wb_manifest: dict[str, Any],
    wb_eval: dict[str, Any],
    deploy_gzip_bytes: int,
) -> str:
    all_claims = list(kelly_eval["claims"]) + list(wb_eval["claims"])
    totals = {
        "total": len(all_claims),
        "SUPPORTED": sum(1 for c in all_claims if c["verdict"] == "SUPPORTED"),
        "PARTIALLY_SUPPORTED": sum(1 for c in all_claims if c["verdict"] == "PARTIALLY_SUPPORTED"),
        "MODEL_BLIND_SPOT": sum(1 for c in all_claims if c["verdict"] == "MODEL_BLIND_SPOT"),
        "REFUTED": sum(1 for c in all_claims if c["verdict"] == "REFUTED"),
    }

    study_short = {
        "grte_kelly_2026": "GRTE Kelly (2026)",
        "west_bank_2005": "West Bank (2005)",
    }

    # Build lookup of dataset info by (study_id, slug)
    ds_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for m in (kelly_manifest, wb_manifest):
        for ds in m["datasets"]:
            ds_lookup[(m["study_id"], ds["slug"])] = ds

    # Build figure metadata map for lightbox & claim cards
    fig_by_file = {f["file"]: f for f in VALIDATION_FIGURES}

    # --- Quick Scorecard Table Rows ---
    score_rows_html = []
    for c in all_claims:
        vm = VERDICT_META[c["verdict"]]
        score_rows_html.append(f"""
        <tr class="score-row" data-study="{esc(c['study_id'])}" data-verdict="{esc(c['verdict'])}">
          <td class="num"><a class="claim-jump" href="#claim-{esc(c['claim_id'])}">{esc(c['claim_id'])}</a></td>
          <td><span class="study-tag study-{esc(c['study_id'])}">{esc(study_short[c['study_id']])}</span></td>
          <td><strong>{esc(c['title'])}</strong><div class="row-cat">{esc(c['category'])} &middot; {esc(c['source_pages'])}</div></td>
          <td><span class="verdict-pill verdict-{vm['cls']}">{esc(vm['label'])}</span></td>
          <td class="row-delta">{esc(c['m8a_result_summary'][:170])}{'...' if len(c['m8a_result_summary']) > 170 else ''}</td>
        </tr>""")

    # --- Validation Figures HTML ---
    val_figs_html = []
    for f in VALIDATION_FIGURES:
        claims_badges = " ".join(
            f'<span class="mini-chip">{esc(cid)}</span>' for cid in f["claims"]
        )
        val_figs_html.append(f"""
        <figure class="fig-card" data-fig-study="{esc(f['study_id'])}">
          <button type="button" class="fig-btn lightbox-trigger"
                  data-lb-group="validation"
                  data-lb-src="assets/{esc(f['file'])}"
                  data-lb-title="{esc(f['title'])}"
                  data-lb-meta="{esc(f['study_label'])} | Claims: {esc(', '.join(f['claims']))}"
                  data-lb-caption="{esc(f['caption'])}">
            <img src="assets/{esc(f['file'])}" alt="{esc(f['title'])}" />
            <span class="zoom-hint">Click to zoom</span>
          </button>
          <figcaption>
            <div class="fig-head">
              <span class="study-tag study-{esc(f['study_id'])}">{esc(f['study_label'])}</span>
              <span class="fig-claims">{claims_badges}</span>
            </div>
            <h3>{esc(f['title'])}</h3>
            <p>{esc(f['caption'])}</p>
          </figcaption>
        </figure>""")

    # --- Detailed Claim Cards HTML ---
    claim_cards_html = []
    for c in all_claims:
        vm = VERDICT_META[c["verdict"]]
        study_kv = summarize_metrics_dict(c.get("study_metrics") or {}, max_rows=6)
        m8a_kv = summarize_metrics_dict(c.get("m8a_metrics") or {}, max_rows=6)

        study_kv_html = "".join(
            f'<tr><th>{esc(k)}</th><td class="num">{esc(v)}</td></tr>' for k, v in study_kv
        )
        m8a_kv_html = "".join(
            f'<tr><th>{esc(k)}</th><td class="num">{esc(v)}</td></tr>' for k, v in m8a_kv
        )

        # Related datasets download chips
        dl_chips = []
        for slug in c.get("related_datasets") or []:
            ds = ds_lookup.get((c["study_id"], slug))
            if ds:
                csv_name = Path(ds["csv_file"]).name
                json_name = Path(ds["json_file"]).name
                dl_chips.append(
                    f'<span class="ds-chip">'
                    f'<span class="ds-slug">{esc(slug)}</span> '
                    f'<a href="downloads/{esc(c["study_id"])}/{esc(csv_name)}" download>CSV</a>'
                    f'<a href="downloads/{esc(c["study_id"])}/{esc(json_name)}" download>JSON</a>'
                    f'</span>'
                )

        plot_file = c.get("validation_plot") or ""
        plot_meta = fig_by_file.get(plot_file, {})
        plot_thumb_html = ""
        if plot_file and (ASSETS_DIR / plot_file).exists():
            plot_thumb_html = f"""
            <button type="button" class="claim-thumb lightbox-trigger"
                    data-lb-group="validation"
                    data-lb-src="assets/{esc(plot_file)}"
                    data-lb-title="{esc(plot_meta.get('title', c['title']))}"
                    data-lb-meta="{esc(c['claim_id'])} | {esc(study_short[c['study_id']])} | {esc(c['source_pages'])}"
                    data-lb-caption="{esc(plot_meta.get('caption', c['m8a_result_summary']))}">
              <img src="assets/{esc(plot_file)}" alt="Validation figure for {esc(c['claim_id'])}" />
              <span>Inspect figure: {esc(plot_file)}</span>
            </button>"""

        claim_cards_html.append(f"""
        <article class="claim-card verdict-border-{vm['cls']}" id="claim-{esc(c['claim_id'])}"
                 data-study="{esc(c['study_id'])}" data-verdict="{esc(c['verdict'])}">
          <header class="claim-head">
            <div class="claim-meta-row">
              <span class="claim-id num">{esc(c['claim_id'])}</span>
              <span class="study-tag study-{esc(c['study_id'])}">{esc(study_short[c['study_id']])}</span>
              <span class="claim-cat">{esc(c['category'])}</span>
              <span class="claim-pages num">Source: {esc(c['source_pages'])}</span>
              <span class="verdict-pill verdict-{vm['cls']}">{esc(vm['label'])}</span>
            </div>
            <h3>{esc(c['title'])}</h3>
          </header>

          <div class="claim-compare-grid">
            <div class="claim-col">
              <h4>Study Empirical Claim ({esc(c['source_pages'])})</h4>
              <p class="claim-prose">{esc(c['study_claim'])}</p>
              <table class="kv-table"><tbody>{study_kv_html}</tbody></table>
            </div>
            <div class="claim-col">
              <h4>M8a Measured Result</h4>
              <p class="claim-prose">{esc(c['m8a_result_summary'])}</p>
              <table class="kv-table"><tbody>{m8a_kv_html}</tbody></table>
              <p class="method-note"><strong>M8a query:</strong> {esc(c['m8a_test_method'])}</p>
            </div>
          </div>

          <div class="claim-analysis-grid">
            <div class="analysis-box">
              <h4>Physical &amp; Numerical Root-Cause Analysis</h4>
              <p>{esc(c['root_cause_analysis'])}</p>
            </div>
            <div class="analysis-box fix-box">
              <h4>Concrete M9 Fix Recommendation</h4>
              <p>{esc(c['m9_fix_recommendation'])}</p>
            </div>
          </div>

          <footer class="claim-foot">
            <div class="claim-datasets">
              <span class="foot-label">Extracted Datasets:</span>
              {''.join(dl_chips)}
            </div>
            {plot_thumb_html}
          </footer>
        </article>""")

    # --- Data Catalog Tables ---
    def render_dataset_table(manifest: dict[str, Any]) -> str:
        sid = manifest["study_id"]
        rows = []
        total_rows = 0
        for ds in manifest["datasets"]:
            rc = int(ds["row_count"])
            total_rows += rc
            pages = ", ".join(str(p) for p in ds.get("source_pages") or [])
            if len(pages) > 28:
                sp = ds["source_pages"]
                pages = f"{sp[0]}-{sp[-1]} ({len(sp)} pp.)"
            csv_name = Path(ds["csv_file"]).name
            json_name = Path(ds["json_file"]).name
            qa_str = format_qa_summary(ds)
            rows.append(f"""
            <tr>
              <td>
                <strong>{esc(ds['title'])}</strong>
                <div class="mono-slug">{esc(ds['slug'])}</div>
              </td>
              <td class="num">{esc(pages)}</td>
              <td class="num">{rc:,}</td>
              <td><span class="method-pill">{esc(ds['extraction_method'])}</span></td>
              <td class="qa-cell">{esc(qa_str)}</td>
              <td class="dl-cell">
                <a class="dl-btn" href="downloads/{esc(sid)}/{esc(csv_name)}" download>CSV</a>
                <a class="dl-btn" href="downloads/{esc(sid)}/{esc(json_name)}" download>JSON</a>
              </td>
            </tr>""")
        return f"""
        <div class="catalog-block">
          <div class="catalog-head">
            <div>
              <h3>{esc(manifest['title'])}</h3>
              <p class="catalog-sub">
                {esc(manifest['authors'])} &middot; Published {esc(manifest['publication_date'])} &middot;
                {manifest['page_count']} pages &middot; {len(manifest['datasets'])} datasets ({total_rows:,} total rows) &middot;
                <code>pii_free: true</code>
              </p>
            </div>
            <div class="catalog-meta-dls">
              <a class="dl-btn dl-meta" href="downloads/{esc(sid)}/manifest.json" download>manifest.json</a>
              <a class="dl-btn dl-meta" href="downloads/{esc(sid)}/claims_evaluation.json" download>claims_evaluation.json</a>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Dataset &amp; Slug</th>
                  <th class="num">PDF Pages</th>
                  <th class="num">Rows</th>
                  <th>Extraction Method</th>
                  <th>QA Verification Metric</th>
                  <th>Download</th>
                </tr>
              </thead>
              <tbody>{''.join(rows)}</tbody>
            </table>
          </div>
        </div>"""

    # --- QA Overlay Gallery (all 22 qa_*.png) ---
    qa_files = sorted(ASSETS_DIR.glob("qa_*.png"))
    qa_cards_html = []
    kelly_qa_count = 0
    wb_qa_count = 0
    for qpath in qa_files:
        fname = qpath.name
        meta = QA_OVERLAY_METADATA.get(fname)
        if meta:
            sid, page_lbl, slug, title, qa_badge = meta
        else:
            sid = "grte_kelly_2026" if "p2" in fname or "p3" in fname or "p42" in fname else "west_bank_2005"
            page_lbl, slug, title, qa_badge = "PDF", fname, fname, "Verified"
        if sid == "grte_kelly_2026":
            kelly_qa_count += 1
        else:
            wb_qa_count += 1
        qa_cards_html.append(f"""
        <figure class="qa-card" data-qa-study="{esc(sid)}">
          <button type="button" class="qa-btn lightbox-trigger"
                  data-lb-group="qa"
                  data-lb-src="assets/{esc(fname)}"
                  data-lb-title="{esc(title)}"
                  data-lb-meta="{esc(study_short[sid])} | {esc(page_lbl)} | {esc(slug)}"
                  data-lb-caption="{esc(qa_badge)}">
            <img src="assets/{esc(fname)}" alt="{esc(title)}" />
            <span class="zoom-hint">Zoom QA</span>
          </button>
          <figcaption>
            <div class="qa-top-row">
              <span class="study-tag study-{esc(sid)}">{esc(study_short[sid])}</span>
              <span class="qa-page num">{esc(page_lbl)}</span>
            </div>
            <h4>{esc(title)}</h4>
            <div class="qa-badge">{esc(qa_badge)}</div>
          </figcaption>
        </figure>""")

    # --- M9 Roadmap Table & Cards ---
    m9_rows_html = []
    for idx, item in enumerate(M9_ROADMAP, start=1):
        claim_tags = " ".join(f'<span class="mini-chip">{esc(c)}</span>' for c in item["claims"])
        p_cls = item["priority"].lower()
        m9_rows_html.append(f"""
        <tr>
          <td class="num"><span class="prio-pill prio-{p_cls}">{esc(item['priority'])}</span></td>
          <td>
            <strong>{idx}. {esc(item['title'])}</strong>
            <div class="row-cat">{esc(item['todo_ref'])} &middot; <code>{esc(item['target_files'])}</code></div>
            <div class="m9-claims-inline">{claim_tags}</div>
          </td>
          <td>{esc(item['m8a_failure'])}</td>
          <td>{esc(item['m9_action'])}</td>
          <td>{esc(item['verification_gate'])}</td>
        </tr>""")

    # Proportion bar percentages
    p_sup = totals["SUPPORTED"] / totals["total"] * 100.0
    p_par = totals["PARTIALLY_SUPPORTED"] / totals["total"] * 100.0
    p_bli = totals["MODEL_BLIND_SPOT"] / totals["total"] * 100.0
    p_ref = totals["REFUTED"] / totals["total"] * 100.0

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    kelly_counts = kelly_eval["summary"]
    wb_counts = wb_eval["summary"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='2' fill='%232c5d7c'/%3E%3C/svg%3E" />
<title>Out-of-Sample Hydrogeologic Studies vs. M8a Model Validation</title>
<style>
  :root {{
    --paper: {C_PAPER};
    --surface: {C_SURFACE};
    --ink: {C_INK};
    --muted: {C_MUTED};
    --rule: {C_RULE};
    --river: {C_RIVER};
    --terracotta: {C_TERRACOTTA};
    --moss: {C_MOSS};
    --amber: {C_AMBER};
    --supported-bg: #e7efe9;
    --partial-bg: #f6eedf;
    --blind-bg: #e4edf3;
    --refuted-bg: #f5e5e0;
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 15px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }}

  .num {{ font-variant-numeric: tabular-nums; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.86em;
    background: #efece4;
    padding: 0.1em 0.35em;
    border-radius: 3px;
    color: var(--ink);
    word-break: break-word;
  }}

  .page {{
    max-width: 1340px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }}

  /* Header */
  .site-header {{
    border-bottom: 2px solid var(--ink);
    padding-bottom: 18px;
    margin-bottom: 22px;
  }}
  .eyebrow {{
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--river);
    font-weight: 700;
    margin-bottom: 6px;
  }}
  h1, h2, h3, h4 {{
    font-family: Georgia, "Times New Roman", serif;
    color: var(--ink);
    margin: 0;
    font-weight: 600;
  }}
  h1 {{
    font-size: clamp(1.65rem, 2.8vw, 2.3rem);
    line-height: 1.18;
    letter-spacing: -0.01em;
    margin-bottom: 8px;
  }}
  .subtitle {{
    color: var(--muted);
    max-width: 960px;
    font-size: 15px;
    margin: 0 0 12px;
  }}
  .meta-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 18px;
    font-size: 12.5px;
    color: var(--muted);
    padding-top: 8px;
    border-top: 1px solid var(--rule);
  }}
  .meta-strip strong {{ color: var(--ink); }}

  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-top: 3px solid var(--river);
    padding: 13px 14px;
    border-radius: 2px;
  }}
  .kpi-card.kpi-moss {{ border-top-color: var(--moss); }}
  .kpi-card.kpi-amber {{ border-top-color: var(--amber); }}
  .kpi-card.kpi-terra {{ border-top-color: var(--terracotta); }}
  .kpi-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .kpi-val {{
    font-family: Georgia, serif;
    font-size: 24px;
    font-weight: 700;
    line-height: 1.15;
    color: var(--ink);
    margin-bottom: 5px;
  }}
  .kpi-desc {{
    font-size: 12.5px;
    color: var(--muted);
    line-height: 1.4;
  }}

  /* Proportion bar */
  .verdict-bar-wrap {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 14px 16px;
    margin-bottom: 22px;
  }}
  .verdict-bar-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px 16px;
    margin-bottom: 8px;
  }}
  .verdict-bar-title {{
    font-family: Georgia, serif;
    font-size: 15px;
    font-weight: 600;
  }}
  .verdict-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 16px;
    font-size: 12.5px;
    color: var(--muted);
  }}
  .legend-dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 5px;
    vertical-align: -1px;
  }}
  .bar-track {{
    display: flex;
    height: 14px;
    width: 100%;
    border-radius: 2px;
    overflow: hidden;
    background: #ebe6db;
  }}
  .bar-seg {{ height: 100%; }}
  .seg-supported {{ background: var(--moss); }}
  .seg-partial {{ background: var(--amber); }}
  .seg-blind {{ background: var(--river); }}
  .seg-refuted {{ background: var(--terracotta); }}

  /* Executive Synthesis */
  .synthesis-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 24px;
  }}
  .synth-box {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 16px 18px;
  }}
  .synth-box h2 {{
    font-size: 16px;
    margin-bottom: 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--rule);
  }}
  .synth-box.synth-good h2 {{ color: var(--moss); }}
  .synth-box.synth-fix h2 {{ color: var(--terracotta); }}
  .synth-box ul {{
    margin: 0;
    padding-left: 18px;
    font-size: 14px;
  }}
  .synth-box li {{ margin-bottom: 6px; }}
  .synth-box li:last-child {{ margin-bottom: 0; }}

  /* Primary Tabs + Verdict Chips */
  .controls-bar {{
    position: sticky;
    top: 0;
    z-index: 30;
    background: var(--paper);
    border-top: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    padding: 12px 0;
    margin-bottom: 22px;
  }}
  .tab-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .tab-btn {{
    appearance: none;
    background: var(--surface);
    border: 1px solid var(--rule);
    color: var(--ink);
    padding: 8px 14px;
    font-size: 13.5px;
    font-weight: 600;
    cursor: pointer;
    border-radius: 2px;
    transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
  }}
  .tab-btn:hover {{ border-color: var(--river); color: var(--river); }}
  .tab-btn.active {{
    background: var(--river);
    border-color: var(--river);
    color: #fff;
  }}

  .chip-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 8px;
    font-size: 12.5px;
  }}
  .chip-label {{
    color: var(--muted);
    font-weight: 600;
    margin-right: 4px;
  }}
  .chip-btn {{
    appearance: none;
    background: var(--surface);
    border: 1px solid var(--rule);
    color: var(--muted);
    padding: 4px 10px;
    font-size: 12.5px;
    font-weight: 600;
    border-radius: 999px;
    cursor: pointer;
  }}
  .chip-btn:hover {{ border-color: var(--ink); color: var(--ink); }}
  .chip-btn.active {{ background: var(--ink); border-color: var(--ink); color: #fff; }}
  .chip-btn.chip-supported.active {{ background: var(--moss); border-color: var(--moss); }}
  .chip-btn.chip-partial.active {{ background: var(--amber); border-color: var(--amber); }}
  .chip-btn.chip-blind.active {{ background: var(--river); border-color: var(--river); }}
  .chip-btn.chip-refuted.active {{ background: var(--terracotta); border-color: var(--terracotta); }}
  .filter-status {{
    margin-left: auto;
    color: var(--muted);
    font-size: 12.5px;
  }}

  .panel-hidden {{ display: none !important; }}

  /* Section Headings */
  .sec-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px 16px;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 6px;
    margin: 26px 0 14px;
  }}
  .sec-head h2 {{ font-size: 19px; }}
  .sec-head p {{ margin: 0; font-size: 13px; color: var(--muted); }}

  /* Tables */
  .table-wrap {{
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--rule);
    background: var(--surface);
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  table.data-table th {{
    text-align: left;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    background: #f1eee6;
    border-bottom: 1px solid var(--rule);
    padding: 9px 10px;
    white-space: nowrap;
  }}
  table.data-table td {{
    padding: 9px 10px;
    border-bottom: 1px solid #e7e2d8;
    vertical-align: top;
  }}
  table.data-table tr:last-child td {{ border-bottom: none; }}
  table.data-table th.num, table.data-table td.num {{ text-align: right; white-space: nowrap; }}
  .row-cat {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .row-delta {{ color: var(--muted); max-width: 440px; }}
  .claim-jump {{
    font-weight: 700;
    color: var(--river);
    text-decoration: none;
  }}
  .claim-jump:hover {{ text-decoration: underline; }}

  /* Pills & Tags */
  .verdict-pill {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 3px 8px;
    border-radius: 2px;
    white-space: nowrap;
  }}
  .verdict-supported {{ background: var(--supported-bg); color: var(--moss); border: 1px solid #bfd3c4; }}
  .verdict-partial {{ background: var(--partial-bg); color: var(--amber); border: 1px solid #dfd0ae; }}
  .verdict-blind {{ background: var(--blind-bg); color: var(--river); border: 1px solid #bdd1df; }}
  .verdict-refuted {{ background: var(--refuted-bg); color: var(--terracotta); border: 1px solid #dfbeb4; }}

  .study-tag {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 2px;
    white-space: nowrap;
  }}
  .study-grte_kelly_2026 {{ background: #f3e6e1; color: var(--terracotta); }}
  .study-west_bank_2005 {{ background: #e5eee7; color: var(--moss); }}
  .study-all {{ background: #e5edf3; color: var(--river); }}

  .mini-chip {{
    display: inline-block;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
    background: #efece4;
    color: var(--ink);
    padding: 1px 6px;
    border-radius: 2px;
    margin-right: 3px;
  }}

  .prio-pill {{
    display: inline-block;
    font-weight: 700;
    font-size: 11.5px;
    padding: 2px 8px;
    border-radius: 2px;
  }}
  .prio-p0 {{ background: var(--terracotta); color: #fff; }}
  .prio-p1 {{ background: var(--amber); color: #fff; }}
  .prio-p2 {{ background: var(--river); color: #fff; }}

  /* Validation Figure Grid */
  .fig-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 12px;
  }}
  .fig-card {{
    margin: 0;
    background: var(--surface);
    border: 1px solid var(--rule);
    display: flex;
    flex-direction: column;
  }}
  .fig-btn, .qa-btn {{
    position: relative;
    display: block;
    width: 100%;
    padding: 0;
    border: none;
    background: var(--paper);
    cursor: zoom-in;
    overflow: hidden;
    border-bottom: 1px solid var(--rule);
  }}
  .fig-btn img, .qa-btn img {{
    display: block;
    width: 100%;
    height: auto;
    transition: transform 0.18s ease;
  }}
  .fig-btn:hover img, .qa-btn:hover img {{ transform: scale(1.015); }}
  .zoom-hint {{
    position: absolute;
    right: 8px;
    bottom: 8px;
    background: rgba(31, 29, 26, 0.82);
    color: #fff;
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 2px;
    letter-spacing: 0.03em;
  }}
  .fig-card figcaption {{
    padding: 12px 14px 14px;
    flex: 1;
  }}
  .fig-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
  }}
  .fig-card h3 {{ font-size: 15.5px; margin-bottom: 5px; }}
  .fig-card p {{ margin: 0; font-size: 13px; color: var(--muted); line-height: 1.48; }}

  /* Detailed Claim Cards */
  .claims-list {{
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .claim-card {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-left: 4px solid var(--river);
    padding: 16px 18px;
  }}
  .verdict-border-supported {{ border-left-color: var(--moss); }}
  .verdict-border-partial {{ border-left-color: var(--amber); }}
  .verdict-border-blind {{ border-left-color: var(--river); }}
  .verdict-border-refuted {{ border-left-color: var(--terracotta); }}

  .claim-head {{
    border-bottom: 1px solid var(--rule);
    padding-bottom: 10px;
    margin-bottom: 12px;
  }}
  .claim-meta-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 10px;
    margin-bottom: 6px;
  }}
  .claim-id {{
    font-weight: 800;
    font-size: 13px;
    color: var(--ink);
    background: #ece8de;
    padding: 2px 7px;
    border-radius: 2px;
  }}
  .claim-cat {{ font-size: 12.5px; color: var(--muted); font-weight: 600; }}
  .claim-pages {{ font-size: 12px; color: var(--muted); }}
  .claim-meta-row .verdict-pill {{ margin-left: auto; }}
  .claim-head h3 {{ font-size: 17.5px; line-height: 1.28; }}

  .claim-compare-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 12px;
  }}
  .claim-col {{
    background: var(--paper);
    border: 1px solid #e5dfd2;
    padding: 12px 14px;
  }}
  .claim-col h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--river);
    margin-bottom: 6px;
  }}
  .claim-prose {{ margin: 0 0 10px; font-size: 13.8px; line-height: 1.5; }}
  .method-note {{
    margin: 9px 0 0;
    font-size: 12px;
    color: var(--muted);
    border-top: 1px dashed var(--rule);
    padding-top: 7px;
  }}

  table.kv-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.2px;
  }}
  table.kv-table th, table.kv-table td {{
    padding: 4px 6px;
    border-top: 1px solid #e7e2d7;
    vertical-align: top;
  }}
  table.kv-table th {{
    text-align: left;
    font-weight: 600;
    color: var(--muted);
    width: 48%;
  }}
  table.kv-table td {{ text-align: right; color: var(--ink); font-weight: 500; }}

  .claim-analysis-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 12px;
  }}
  .analysis-box {{
    padding: 10px 13px;
    background: #f4f1ea;
    border: 1px solid #e3ddd0;
  }}
  .fix-box {{
    background: #f3f6f4;
    border-color: #d1ded5;
  }}
  .analysis-box h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink);
    margin-bottom: 5px;
  }}
  .fix-box h4 {{ color: var(--moss); }}
  .analysis-box p {{ margin: 0; font-size: 13.2px; line-height: 1.48; }}

  .claim-foot {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px 16px;
    padding-top: 10px;
    border-top: 1px solid var(--rule);
  }}
  .claim-datasets {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    font-size: 12px;
  }}
  .foot-label {{ color: var(--muted); font-weight: 600; }}
  .ds-chip {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #efece4;
    border: 1px solid var(--rule);
    padding: 2px 7px;
    border-radius: 2px;
  }}
  .ds-slug {{ font-family: ui-monospace, monospace; font-size: 11px; color: var(--ink); }}
  .ds-chip a {{
    color: var(--river);
    font-weight: 700;
    text-decoration: none;
    font-size: 11px;
  }}
  .ds-chip a:hover {{ text-decoration: underline; }}

  .claim-thumb {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--paper);
    border: 1px solid var(--rule);
    padding: 4px 10px 4px 4px;
    cursor: zoom-in;
    font-size: 12px;
    color: var(--river);
    font-weight: 600;
  }}
  .claim-thumb:hover {{ border-color: var(--river); }}
  .claim-thumb img {{
    width: 68px;
    height: 42px;
    object-fit: cover;
    display: block;
    border: 1px solid var(--rule);
  }}

  /* Data Catalog */
  .catalog-block {{ margin-bottom: 24px; }}
  .catalog-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 10px 16px;
    margin-bottom: 10px;
  }}
  .catalog-head h3 {{ font-size: 17px; margin-bottom: 3px; }}
  .catalog-sub {{ margin: 0; font-size: 12.8px; color: var(--muted); }}
  .catalog-meta-dls {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .mono-slug {{
    font-family: ui-monospace, monospace;
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .method-pill {{
    display: inline-block;
    font-family: ui-monospace, monospace;
    font-size: 11px;
    background: #efece4;
    padding: 2px 6px;
    border-radius: 2px;
    white-space: nowrap;
  }}
  .qa-cell {{ font-size: 12.3px; color: var(--muted); max-width: 340px; }}
  .dl-cell {{ white-space: nowrap; }}
  .dl-btn {{
    display: inline-block;
    padding: 3px 8px;
    font-size: 11.5px;
    font-weight: 700;
    color: var(--river);
    background: var(--paper);
    border: 1px solid var(--river);
    border-radius: 2px;
    text-decoration: none;
    margin-right: 4px;
  }}
  .dl-btn:hover {{ background: var(--river); color: #fff; }}
  .dl-meta {{ border-color: var(--muted); color: var(--ink); }}

  /* QA Gallery */
  .qa-subfilter {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 12px;
  }}
  .qa-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
  }}
  .qa-card {{
    margin: 0;
    background: var(--surface);
    border: 1px solid var(--rule);
    display: flex;
    flex-direction: column;
  }}
  .qa-card figcaption {{ padding: 10px 12px 12px; flex: 1; }}
  .qa-top-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5px;
  }}
  .qa-page {{ font-size: 11.5px; font-weight: 700; color: var(--muted); }}
  .qa-card h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 13px;
    font-weight: 600;
    line-height: 1.35;
    margin-bottom: 5px;
  }}
  .qa-badge {{
    font-size: 11.5px;
    color: var(--moss);
    background: var(--supported-bg);
    padding: 3px 7px;
    border-radius: 2px;
    display: inline-block;
  }}

  .m9-claims-inline {{ margin-top: 5px; }}

  /* Footer */
  .site-footer {{
    margin-top: 42px;
    padding-top: 16px;
    border-top: 1px solid var(--rule);
    font-size: 12.5px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px 18px;
  }}

  /* Lightbox Modal */
  .lb-backdrop {{
    position: fixed;
    inset: 0;
    z-index: 1000;
    background: rgba(24, 22, 19, 0.90);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 18px;
  }}
  .lb-backdrop.hidden {{ display: none; }}
  .lb-dialog {{
    background: var(--surface);
    color: var(--ink);
    max-width: 96vw;
    max-height: 94vh;
    width: 1180px;
    display: flex;
    flex-direction: column;
    border: 1px solid var(--rule);
    border-radius: 3px;
    overflow: hidden;
  }}
  .lb-toolbar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px 14px;
    padding: 10px 14px;
    background: var(--paper);
    border-bottom: 1px solid var(--rule);
  }}
  .lb-title-wrap {{ min-width: 0; flex: 1; }}
  .lb-title {{ font-family: Georgia, serif; font-size: 15.5px; font-weight: 600; }}
  .lb-meta {{ font-size: 12px; color: var(--muted); }}
  .lb-actions {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
  .lb-btn {{
    appearance: none;
    background: var(--surface);
    border: 1px solid var(--rule);
    color: var(--ink);
    padding: 5px 10px;
    font-size: 12.5px;
    font-weight: 600;
    border-radius: 2px;
    cursor: pointer;
  }}
  .lb-btn:hover {{ border-color: var(--river); color: var(--river); }}
  .lb-btn.lb-close {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .lb-stage {{
    flex: 1;
    overflow: auto;
    background: #ece9e0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 14px;
    min-height: 260px;
  }}
  .lb-stage img {{
    max-width: 100%;
    max-height: 74vh;
    height: auto;
    width: auto;
    display: block;
    box-shadow: 0 2px 14px rgba(0, 0, 0, 0.14);
    background: var(--paper);
  }}
  .lb-stage.zoomed {{
    align-items: flex-start;
    justify-content: flex-start;
  }}
  .lb-stage.zoomed img {{
    max-width: none;
    max-height: none;
    width: 145%;
  }}
  .lb-caption {{
    padding: 10px 14px;
    background: var(--paper);
    border-top: 1px solid var(--rule);
    font-size: 13px;
    color: var(--muted);
  }}

  /* Responsive */
  @media (max-width: 1060px) {{
    .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    .qa-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  @media (max-width: 820px) {{
    .page {{ padding: 18px 14px 48px; }}
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .synthesis-grid, .fig-grid, .claim-compare-grid, .claim-analysis-grid {{
      grid-template-columns: 1fr;
    }}
    .qa-grid {{ grid-template-columns: 1fr; }}
    .controls-bar {{ position: static; }}
    .claim-meta-row .verdict-pill {{ margin-left: 0; }}
    .filter-status {{ margin-left: 0; width: 100%; }}
  }}
  @media (max-width: 480px) {{
    .kpi-grid {{ grid-template-columns: 1fr; }}
    .tab-btn {{ flex: 1 1 auto; text-align: center; padding: 7px 10px; font-size: 12.5px; }}
    .claim-card {{ padding: 13px 12px; }}
    .claim-col {{ padding: 10px; }}
    .claim-thumb {{ width: 100%; }}
    .ds-chip {{ max-width: 100%; flex-wrap: wrap; }}
    .lb-dialog {{ width: 100%; max-width: 100%; }}
  }}
</style>
</head>
<body>
<div class="page">
  <header class="site-header">
    <div class="eyebrow">Jackson Hole Groundwater Model (M8a) &middot; Blind Out-of-Sample Empirical Audit</div>
    <h1>Hydrogeologic Studies Extraction &amp; M8a Model Validation</h1>
    <p class="subtitle">
      Independent quantitative evaluation of the 6-layer M8a 3D MODFLOW / GPU flow and transport model
      against <strong>22 empirical claims</strong> and <strong>56 blind holdout wells</strong> digitized
      from two primary agency hydrogeologic studies: the <em>NPS Grand Teton National Park Kelly
      Groundwater Assessment</em> (Dec 10, 2026) and the <em>Wyoming State Engineer&apos;s Office
      West Bank Snake River Hydrology Study</em> (May 24, 2005).
    </p>
    <div class="meta-strip">
      <span><strong>Study 1:</strong> Gilkerson &amp; Karlsson (NPS WRD, 2026; 46 pp., 10 datasets, 10 claims)</span>
      <span><strong>Study 2:</strong> Langstaff &amp; Wilber (WSEO, 2005; 92 pp., 6 datasets, 12 claims)</span>
      <span class="num"><strong>App Bundle Impact:</strong> 0 B added ({deploy_gzip_bytes:,} / 1,048,576 B)</span>
      <span><strong>Privacy:</strong> <code>pii_free: true</code> (0 homeowner surnames)</span>
      <span class="num"><strong>Generated:</strong> {esc(generated_utc)}</span>
    </div>
  </header>

  <section class="kpi-grid" aria-label="Executive scorecard metrics">
    <div class="kpi-card">
      <div class="kpi-label">Blind Empirical Claims</div>
      <div class="kpi-val num">{totals['total']} Claims</div>
      <div class="kpi-desc num">
        {kelly_counts['total_claims']} Kelly (2026) + {wb_counts['total_claims']} West Bank (2005).
        {totals['SUPPORTED']} Supported, {totals['PARTIALLY_SUPPORTED']} Partially Supported,
        {totals['MODEL_BLIND_SPOT']} Blind Spots, {totals['REFUTED']} Refuted.
      </div>
    </div>
    <div class="kpi-card kpi-moss">
      <div class="kpi-label">100% Blind Holdout Wells</div>
      <div class="kpi-val num">56 Wells</div>
      <div class="kpi-desc num">
        0 / 50 West Bank wells had SWL in <code>wells.geojson</code>; 0 / 6 Kelly 2026 wells
        existed during M8a calibration. 214 cross-section snapshot pairs + 49 10-yr hydrographs.
      </div>
    </div>
    <div class="kpi-card kpi-moss">
      <div class="kpi-label">Strongest Blind Parity</div>
      <div class="kpi-val num">R&sup2; = 0.9937</div>
      <div class="kpi-desc num">
        West Bank head MedAE 2.81 ft (+4.47 ft NAVD88 shift), DTW MedAE 2.88 ft;
        Teewinot K 11.3 vs. 7.2-11.8 ft/d; West Bank T 178.7k vs. 119k-196k ft&sup2;/d;
        SSW azimuth 201.6&deg;.
      </div>
    </div>
    <div class="kpi-card kpi-terra">
      <div class="kpi-label">Refuted Physics (2 Claims)</div>
      <div class="kpi-val num">K-04 &amp; WB-08</div>
      <div class="kpi-desc num">
        Uniform coarse alluvial zones overpredict Kelly terrace shallow K by ~150&times;
        (1,287-1,506 vs. 2.8-16.8 ft/d) and flatten Wilson TCT-A4&rarr;A5 gradient 3&times;
        (3.0 vs. 7.7-11.3 ft/1,000 ft).
      </div>
    </div>
    <div class="kpi-card kpi-amber">
      <div class="kpi-label">Model Blind Spots (4 Claims)</div>
      <div class="kpi-val num">K-10, WB-12, +2</div>
      <div class="kpi-desc num">
        Kelly nitrate reads 0.00 vs. 6.6-17 mg/L (79 unsewered gap parcels omitted);
        Tucker Ranch drain missed (5.0 ft shallow); 91-day SPs miss hourly storms (K-06)
        &amp; &gt;40&deg;F thaw pulse (WB-04).
      </div>
    </div>
  </section>

  <section class="verdict-bar-wrap" aria-label="Verdict distribution across 22 claims">
    <div class="verdict-bar-head">
      <div class="verdict-bar-title">Combined Verdict Tally Across All 22 Blind Claims</div>
      <div class="verdict-legend num">
        <span><i class="legend-dot seg-supported"></i><strong>{totals['SUPPORTED']}</strong> Supported ({p_sup:.0f}%)</span>
        <span><i class="legend-dot seg-partial"></i><strong>{totals['PARTIALLY_SUPPORTED']}</strong> Partially Supported ({p_par:.0f}%)</span>
        <span><i class="legend-dot seg-blind"></i><strong>{totals['MODEL_BLIND_SPOT']}</strong> Model Blind Spot ({p_bli:.0f}%)</span>
        <span><i class="legend-dot seg-refuted"></i><strong>{totals['REFUTED']}</strong> Refuted ({p_ref:.0f}%)</span>
      </div>
    </div>
    <div class="bar-track" role="img" aria-label="8 Supported, 8 Partially Supported, 4 Model Blind Spot, 2 Refuted">
      <div class="bar-seg seg-supported" style="width: {p_sup:.2f}%"></div>
      <div class="bar-seg seg-partial" style="width: {p_par:.2f}%"></div>
      <div class="bar-seg seg-blind" style="width: {p_bli:.2f}%"></div>
      <div class="bar-seg seg-refuted" style="width: {p_ref:.2f}%"></div>
    </div>
  </section>

  <section class="synthesis-grid" aria-label="Executive synthesis">
    <div class="synth-box synth-good">
      <h2>What M8a Nails Out-of-Sample</h2>
      <ul>
        <li><strong>Regional potentiometric surface &amp; flow vectors (WB-01, WB-07, WB-09, K-02):</strong> Across 50 unseen West Bank wells spanning 349 ft of relief, M8a matches water-table elevations to <span class="num">2.81 ft</span> MedAE (<span class="num">R&sup2; = 0.9937</span> after removing the <span class="num">+4.47 ft</span> NAVD88-NGVD29 shift), reproduces regional NE-to-SW gradients within <span class="num">&lt;6%</span> (<span class="num">4.15</span> vs. <span class="num">4.07-4.28 ft/1,000 ft</span>), and predicts both West Bank SSW flow (<span class="num">201.6&deg;</span> vs. <span class="num">200-210&deg;</span>) and Kelly WNW flow (<span class="num">281-285&deg;</span>).</li>
        <li><strong>Deep Teewinot &amp; bulk alluvial aquifer properties (K-01, K-03, WB-10):</strong> Blind Zone 5 Teewinot <span class="num">kh = 11.3 ft/d</span> lands squarely inside TW2&apos;s measured <span class="num">7.2-11.8 ft/d</span> with the Valley Fill / Teewinot contact at <span class="num">187 ft</span> bgs (drilled <span class="num">185 ft</span>); West Bank bulk L0-L2 transmissivity (<span class="num">178,696 ft&sup2;/d</span>) falls inside ESA (1989)&apos;s <span class="num">119k-196k ft&sup2;/d</span> range.</li>
        <li><strong>Primary river sinks &amp; upgradient nitrate control (K-05, WB-06, K-09):</strong> M8a reproduces net Gros Ventre Kelly-to-Zenith loss (<span class="num">-72.4</span> vs. <span class="num">-77 cfs</span>), Fish Creek perennial gain (<span class="num">-81 to -89 cfs</span>), Hwy 22 Snake River June loss (<span class="num">+11.8</span> vs. <span class="num">+13 cfs/mi</span>), and clean upgradient nitrate east of Kelly (<span class="num">0.00</span> vs. <span class="num">0.11-0.16 mg/L</span>).</li>
      </ul>
    </div>
    <div class="synth-box synth-fix">
      <h2>Where M8a Fails or Is Blind &amp; Top M9 Priorities</h2>
      <ul>
        <li><strong>P0 &middot; Kelly septic nitrate blind spot (K-10):</strong> <code>valley_plumes_2026_init.bin</code> predicts <span class="num">0.00 mg/L</span> at Kelly School #3 (measured <span class="num">6.6 mg/L</span>; private max <span class="num">17 mg/L</span>) because <code>septic_systems.geojson</code> stops at Moose (<span class="num">-110.6789</span>). M8a&apos;s own WNW flow field routes <span class="num">39</span> of the <span class="num">79</span> unsewered <code>outside_gap_points</code> directly into School #3, directly validating <code>docs/m9_model_todo.md</code> Item #1.</li>
        <li><strong>P0 &middot; Lumped coarse alluvial zones on fine margins (K-04, WB-08):</strong> Zone 1 homogenizes Bull Lake till/terrace silt with river cobbles (<span class="num">~150&times;</span> K overprediction at TW1), and uniform Zone 8 flattens the steep Wilson piedmont gradient (<span class="num">3.0</span> vs. <span class="num">7.7-11.3 ft/1,000 ft</span>). Subdividing terrace/piedmont margins using WSGS 1:24k geology fixes both.</li>
        <li><strong>P0/P1 &middot; 91-day quarterly damping &amp; missing local boundaries (WB-03, WB-04, WB-12, K-06):</strong> Quarterly stress periods compress West Bank seasonal swing to <span class="num">0.59&times;</span> (<span class="num">0.34&times;</span> on Village Flats) and smear both the <span class="num">&gt;40&deg;F</span> early-spring thaw pulse and hourly storm spikes; adding monthly SPs, rated river stages, degree-day snowmelt, and Tucker Ranch spillway <code>DRN</code> cells closes the remaining gap.</li>
      </ul>
    </div>
  </section>

  <nav class="controls-bar" aria-label="Report sections and filters">
    <div class="tab-row" role="tablist">
      <button type="button" class="tab-btn active" role="tab" aria-selected="true" data-tab="all">All Claims (22)</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="grte_kelly_2026">GRTE Kelly (2026)</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="west_bank_2005">West Bank (2005)</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="data_qa">Extracted Data &amp; QA Overlays</button>
      <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="m9_fixes">Prioritized M9 Fixes</button>
    </div>
    <div class="chip-row" id="verdict-filter-bar">
      <span class="chip-label">Filter by verdict:</span>
      <button type="button" class="chip-btn active" data-verdict="ALL">All Verdicts (<span class="num" id="cnt-ALL">{totals['total']}</span>)</button>
      <button type="button" class="chip-btn chip-supported" data-verdict="SUPPORTED">Supported (<span class="num" id="cnt-SUPPORTED">{totals['SUPPORTED']}</span>)</button>
      <button type="button" class="chip-btn chip-partial" data-verdict="PARTIALLY_SUPPORTED">Partially Supported (<span class="num" id="cnt-PARTIALLY_SUPPORTED">{totals['PARTIALLY_SUPPORTED']}</span>)</button>
      <button type="button" class="chip-btn chip-blind" data-verdict="MODEL_BLIND_SPOT">Model Blind Spot (<span class="num" id="cnt-MODEL_BLIND_SPOT">{totals['MODEL_BLIND_SPOT']}</span>)</button>
      <button type="button" class="chip-btn chip-refuted" data-verdict="REFUTED">Refuted (<span class="num" id="cnt-REFUTED">{totals['REFUTED']}</span>)</button>
      <span class="filter-status num" id="filter-status">Showing 22 of 22 claims</span>
    </div>
  </nav>

  <!-- CLAIMS VIEW (shared across All / Kelly / West Bank tabs) -->
  <main id="panel-claims">
    <section>
      <div class="sec-head">
        <h2 id="scorecard-heading">Claims vs. M8a Quick Scorecard</h2>
        <p>Click any Claim ID to jump to its detailed empirical evidence, root-cause analysis, and M9 fix.</p>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th class="num">ID</th>
              <th>Study</th>
              <th>Empirical Claim &amp; Source Pages</th>
              <th>Verdict</th>
              <th>M8a Result Summary</th>
            </tr>
          </thead>
          <tbody id="scorecard-tbody">
            {''.join(score_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <div class="sec-head">
        <h2 id="figures-heading">Study vs. M8a Validation Figures (8 Tufte Plates)</h2>
        <p>Click any plate to open the zoomable high-resolution lightbox (Esc / Left / Right supported).</p>
      </div>
      <div class="fig-grid" id="validation-figures-grid">
        {''.join(val_figs_html)}
      </div>
    </section>

    <section>
      <div class="sec-head">
        <h2 id="cards-heading">Detailed Empirical Claim Evaluations</h2>
        <p>Primary-source quantitative claims paired with M8a measurements, root-cause physics, and M9 engineering actions.</p>
      </div>
      <div class="claims-list" id="claims-cards-list">
        {''.join(claim_cards_html)}
      </div>
    </section>
  </main>

  <!-- EXTRACTED DATA & QA OVERLAYS PANEL -->
  <section id="panel-data-qa" class="panel-hidden">
    <div class="sec-head">
      <h2>Extracted Machine-Readable Data Catalog (16 Datasets)</h2>
      <p>Promotion-ready, zero-PII CSV &amp; JSON datasets archived outside git <code>data/</code> and staged for direct download.</p>
    </div>
    {render_dataset_table(kelly_manifest)}
    {render_dataset_table(wb_manifest)}

    <div class="sec-head">
      <h2>Extraction Visual QA Overlay Gallery ({len(qa_files)} Overlays)</h2>
      <p>Vector curves, CTM marker centroids, and OpenCV color masks plotted back over original PDF pages with residual checks.</p>
    </div>
    <div class="qa-subfilter" role="group" aria-label="Filter QA overlays by study">
      <button type="button" class="chip-btn active" data-qa-filter="all">All Overlays ({len(qa_files)})</button>
      <button type="button" class="chip-btn" data-qa-filter="grte_kelly_2026">GRTE Kelly 2026 ({kelly_qa_count})</button>
      <button type="button" class="chip-btn" data-qa-filter="west_bank_2005">West Bank 2005 ({wb_qa_count})</button>
    </div>
    <div class="qa-grid" id="qa-overlay-grid">
      {''.join(qa_cards_html)}
    </div>
  </section>

  <!-- PRIORITIZED M9 FIXES PANEL -->
  <section id="panel-m9-fixes" class="panel-hidden">
    <div class="sec-head">
      <h2>Prioritized M9 Engineering Roadmap</h2>
      <p>Concrete model upgrades synthesized from all 22 blind claims and cross-referenced to <code>docs/m9_model_todo.md</code>.</p>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th class="num">Priority</th>
            <th>M9 Upgrade, TODO Reference &amp; Target Scripts</th>
            <th>Quantified M8a Deficit</th>
            <th>Concrete Implementation Action</th>
            <th>Blind Verification Gate</th>
          </tr>
        </thead>
        <tbody>
          {''.join(m9_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <footer class="site-footer">
    <span>
      Primary Sources: NPS Water Resources Division (Dec 10, 2026) &amp; Wyoming State Engineer&apos;s Office (May 24, 2005).
      All private residential owner PII stripped (<code>pii_free: true</code>).
    </span>
    <span class="num">
      Served from <code>/hd2/cache/powjh-water-map/eval_runs/studies_validation/</code> &middot; 8 validation plots &middot; {len(qa_files)} QA overlays &middot; 16 datasets
    </span>
  </footer>
</div>

<!-- Zoomable Lightbox Modal -->
<div class="lb-backdrop hidden" id="lightbox" role="dialog" aria-modal="true" aria-labelledby="lb-title">
  <div class="lb-dialog">
    <div class="lb-toolbar">
      <div class="lb-title-wrap">
        <div class="lb-title" id="lb-title"></div>
        <div class="lb-meta num" id="lb-meta"></div>
      </div>
      <div class="lb-actions">
        <button type="button" class="lb-btn" id="lb-prev" aria-label="Previous image">Prev</button>
        <span class="lb-meta num" id="lb-counter"></span>
        <button type="button" class="lb-btn" id="lb-next" aria-label="Next image">Next</button>
        <button type="button" class="lb-btn" id="lb-zoom">Zoom 145%</button>
        <button type="button" class="lb-btn lb-close" id="lb-close" aria-label="Close lightbox">Close (Esc)</button>
      </div>
    </div>
    <div class="lb-stage" id="lb-stage">
      <img id="lb-img" alt="" />
    </div>
    <div class="lb-caption" id="lb-caption"></div>
  </div>
</div>

<script>
(function () {{
  const state = {{
    tab: "all",
    verdict: "ALL",
    qaStudy: "all",
    lbItems: [],
    lbIndex: 0,
    lbZoomed: false,
  }};

  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  const chipBtns = Array.from(document.querySelectorAll("#verdict-filter-bar .chip-btn"));
  const qaFilterBtns = Array.from(document.querySelectorAll("[data-qa-filter]"));
  const verdictBar = document.getElementById("verdict-filter-bar");
  const filterStatus = document.getElementById("filter-status");

  const panelClaims = document.getElementById("panel-claims");
  const panelDataQa = document.getElementById("panel-data-qa");
  const panelM9 = document.getElementById("panel-m9-fixes");

  const scoreRows = Array.from(document.querySelectorAll(".score-row"));
  const claimCards = Array.from(document.querySelectorAll(".claim-card"));
  const figCards = Array.from(document.querySelectorAll(".fig-card"));
  const qaCards = Array.from(document.querySelectorAll(".qa-card"));

  function updateVerdictCounts(studyFilter) {{
    const counts = {{ ALL: 0, SUPPORTED: 0, PARTIALLY_SUPPORTED: 0, MODEL_BLIND_SPOT: 0, REFUTED: 0 }};
    claimCards.forEach((card) => {{
      const s = card.dataset.study;
      if (studyFilter === "all" || s === studyFilter) {{
        counts.ALL += 1;
        counts[card.dataset.verdict] += 1;
      }}
    }});
    Object.keys(counts).forEach((k) => {{
      const el = document.getElementById("cnt-" + k);
      if (el) el.textContent = String(counts[k]);
    }});
    return counts.ALL;
  }}

  function applyFilters() {{
    const isClaimsTab = state.tab === "all" || state.tab === "grte_kelly_2026" || state.tab === "west_bank_2005";

    panelClaims.classList.toggle("panel-hidden", !isClaimsTab);
    panelDataQa.classList.toggle("panel-hidden", state.tab !== "data_qa");
    panelM9.classList.toggle("panel-hidden", state.tab !== "m9_fixes");
    verdictBar.classList.toggle("panel-hidden", !isClaimsTab);

    tabBtns.forEach((b) => {{
      const active = b.dataset.tab === state.tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    }});

    if (isClaimsTab) {{
      const studyTotal = updateVerdictCounts(state.tab);
      let shown = 0;

      scoreRows.forEach((row) => {{
        const matchStudy = state.tab === "all" || row.dataset.study === state.tab;
        const matchVerdict = state.verdict === "ALL" || row.dataset.verdict === state.verdict;
        row.classList.toggle("panel-hidden", !(matchStudy && matchVerdict));
      }});

      claimCards.forEach((card) => {{
        const matchStudy = state.tab === "all" || card.dataset.study === state.tab;
        const matchVerdict = state.verdict === "ALL" || card.dataset.verdict === state.verdict;
        const vis = matchStudy && matchVerdict;
        card.classList.toggle("panel-hidden", !vis);
        if (vis) shown += 1;
      }});

      figCards.forEach((fc) => {{
        const fs = fc.dataset.figStudy;
        const vis = state.tab === "all" || fs === "all" || fs === state.tab;
        fc.classList.toggle("panel-hidden", !vis);
      }});

      filterStatus.textContent = "Showing " + shown + " of " + studyTotal + " claims";
    }}

    if (state.tab === "data_qa") {{
      qaCards.forEach((card) => {{
        const vis = state.qaStudy === "all" || card.dataset.qaStudy === state.qaStudy;
        card.classList.toggle("panel-hidden", !vis);
      }});
    }}
  }}

  tabBtns.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      state.tab = btn.dataset.tab;
      applyFilters();
    }});
  }});

  chipBtns.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      state.verdict = btn.dataset.verdict;
      chipBtns.forEach((c) => c.classList.toggle("active", c === btn));
      applyFilters();
    }});
  }});

  qaFilterBtns.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      state.qaStudy = btn.dataset.qaFilter;
      qaFilterBtns.forEach((c) => c.classList.toggle("active", c === btn));
      applyFilters();
    }});
  }});

  // Lightbox logic
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lb-img");
  const lbTitle = document.getElementById("lb-title");
  const lbMeta = document.getElementById("lb-meta");
  const lbCaption = document.getElementById("lb-caption");
  const lbCounter = document.getElementById("lb-counter");
  const lbStage = document.getElementById("lb-stage");
  const lbZoomBtn = document.getElementById("lb-zoom");

  function collectGroupItems(group) {{
    const selector = group === "qa"
      ? ".qa-card:not(.panel-hidden) .lightbox-trigger"
      : ".fig-card:not(.panel-hidden) .lightbox-trigger";
    const els = Array.from(document.querySelectorAll(selector));
    const seen = new Set();
    const items = [];
    els.forEach((el) => {{
      const src = el.dataset.lbSrc;
      if (!seen.has(src)) {{
        seen.add(src);
        items.push({{
          src,
          title: el.dataset.lbTitle || "",
          meta: el.dataset.lbMeta || "",
          caption: el.dataset.lbCaption || "",
        }});
      }}
    }});
    return items;
  }}

  function renderLightbox() {{
    const item = state.lbItems[state.lbIndex];
    if (!item) return;
    lbImg.src = item.src;
    lbImg.alt = item.title;
    lbTitle.textContent = item.title;
    lbMeta.textContent = item.meta;
    lbCaption.textContent = item.caption;
    lbCounter.textContent = (state.lbIndex + 1) + " / " + state.lbItems.length;
    state.lbZoomed = false;
    lbStage.classList.remove("zoomed");
    lbZoomBtn.textContent = "Zoom 145%";
  }}

  function openLightbox(trigger) {{
    const group = trigger.dataset.lbGroup || "validation";
    let items = collectGroupItems(group);
    const targetSrc = trigger.dataset.lbSrc;
    let idx = items.findIndex((it) => it.src === targetSrc);
    if (idx < 0) {{
      items = [{{
        src: targetSrc,
        title: trigger.dataset.lbTitle || "",
        meta: trigger.dataset.lbMeta || "",
        caption: trigger.dataset.lbCaption || "",
      }}];
      idx = 0;
    }}
    state.lbItems = items;
    state.lbIndex = idx;
    renderLightbox();
    lb.classList.remove("hidden");
    document.body.style.overflow = "hidden";
  }}

  function closeLightbox() {{
    lb.classList.add("hidden");
    document.body.style.overflow = "";
  }}

  document.addEventListener("click", (ev) => {{
    const trigger = ev.target.closest(".lightbox-trigger");
    if (trigger) {{
      ev.preventDefault();
      openLightbox(trigger);
    }}
  }});

  document.getElementById("lb-close").addEventListener("click", closeLightbox);
  document.getElementById("lb-prev").addEventListener("click", () => {{
    if (!state.lbItems.length) return;
    state.lbIndex = (state.lbIndex - 1 + state.lbItems.length) % state.lbItems.length;
    renderLightbox();
  }});
  document.getElementById("lb-next").addEventListener("click", () => {{
    if (!state.lbItems.length) return;
    state.lbIndex = (state.lbIndex + 1) % state.lbItems.length;
    renderLightbox();
  }});
  lbZoomBtn.addEventListener("click", () => {{
    state.lbZoomed = !state.lbZoomed;
    lbStage.classList.toggle("zoomed", state.lbZoomed);
    lbZoomBtn.textContent = state.lbZoomed ? "Fit to Window" : "Zoom 145%";
  }});
  lb.addEventListener("click", (ev) => {{
    if (ev.target === lb) closeLightbox();
  }});
  document.addEventListener("keydown", (ev) => {{
    if (lb.classList.contains("hidden")) return;
    if (ev.key === "Escape") closeLightbox();
    else if (ev.key === "ArrowLeft") document.getElementById("lb-prev").click();
    else if (ev.key === "ArrowRight") document.getElementById("lb-next").click();
  }});

  applyFilters();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    kelly_manifest = json.loads((KELLY_DIR / "manifest.json").read_text())
    kelly_eval = json.loads((KELLY_DIR / "claims_evaluation.json").read_text())
    wb_manifest = json.loads((WB_DIR / "manifest.json").read_text())
    wb_eval = json.loads((WB_DIR / "claims_evaluation.json").read_text())

    deploy_gzip_bytes = 1004945
    if DEPLOY_MANIFEST.exists():
        dm = json.loads(DEPLOY_MANIFEST.read_text())
        deploy_gzip_bytes = int(dm["totals"]["initial_map_load_gzip_bytes"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Render cross-study overview map
    overview_path = ASSETS_DIR / "val_overview_valley_map.png"
    render_overview_valley_map(overview_path)

    # 2. Stage all plots, QA overlays, and downloadable datasets
    counts = stage_assets_and_downloads(kelly_manifest, wb_manifest)

    # 3. Render static HTML dashboard
    html_text = render_html(
        kelly_manifest, kelly_eval, wb_manifest, wb_eval, deploy_gzip_bytes
    )
    index_path = OUT_DIR / "index.html"
    index_path.write_text(html_text, encoding="utf-8")

    print(f"Rendered {overview_path}")
    print(f"Rendered {index_path} ({len(html_text):,} bytes)")
    print(
        f"Staged: {counts['val_plots']} validation plots, "
        f"{counts['qa_overlays']} QA overlays, {counts['downloads']} downloadable files."
    )
    print("Live URL: http://homegpu:8141/studies_validation/")


if __name__ == "__main__":
    main()
