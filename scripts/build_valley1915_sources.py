#!/usr/bin/env python3
"""
Build 1915-2026 Historical Contaminant Source Catalog & Verified Sources GeoJSON
for the 112-Year Holistic Jackson Hole Valley 3D GPU Contaminant Model
(1915-2026 Historical + 2027-2036 Scenario A/B).

Reads:
  - /hd2/cache/powjh-water-map/valley30yr/teton_sources_harvest.json
  - /hd2/cache/powjh-water-map/valley1915/historical_research_1915_2026.json
  - /srv/work/powjh-water-map/data/wells.geojson
  - /srv/work/powjh-water-map/data/impaired_streams.geojson
  - /srv/work/powjh-water-map/data/ecoli_jackson_story.json
  - /hd2/cache/powjh-water-map/mf6/grid_3d.npz

Writes (strict file ownership):
  - /srv/work/powjh-water-map/data/verified_sources.geojson  (128 features, ZERO personal PII)
  - /hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json

Preserves EVERY cleanup rule from the retired 30-year source builder (build_valley30yr_sources.py, removed; see git history) (Carbon Sections 2.2 & 2.3):
  - All 6 sewered polygon masks (with pre-sewer well cutoff timing for 1915-2026)
  - Full harvest cleanup, deduplication, status reconciliation & coordinate overrides
    (Wilson Gas resolved 2024-07-23, Colter Bay moved out of valley, Gunsight Pass moved
    out of valley, Grand Targhee excluded, Fireside Resort Hwy 390 + city="Wilson",
    Teton Pass repeater excluded, Whispering Pines Private Tank PII anonymization,
    geothermal UIC exclusion, strict zero-PII regex & token audit)
  - Full 1915-2026 historical start/end dates, Teton County Census & pre-1960 unrecorded
    settlement deficit (Est track), Town of Jackson Pre-1978 Flat Creek sewer outfall
    (1919-1978), National Elk Refuge Winter Feedground, Antelope Flats / Mormon Row
    pre-1950 ranching, Kelly Flood May 18, 1927 reset, Early Auto/Fuel Era (1919-1995),
    Post-WWII Pesticides schedule (strictly ZERO 1915-1945, -50% 1972 DDT ban), and
    calibrated pre-submodel bridge sources (South Park <1990 & Fish Creek <1995) with
    Carbon's exact g N/d loading rates for zero-cliff handoff.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, Polygon

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HARVEST_JSON = Path("/hd2/cache/powjh-water-map/valley30yr/teton_sources_harvest.json")
HIST_RESEARCH_JSON = Path("/hd2/cache/powjh-water-map/valley1915/historical_research_1915_2026.json")
WELLS_GEOJSON = Path("/srv/work/powjh-water-map/data/wells.geojson")
IMPAIRED_GEOJSON = Path("/srv/work/powjh-water-map/data/impaired_streams.geojson")
ECOLI_STORY_JSON = Path("/srv/work/powjh-water-map/data/ecoli_jackson_story.json")
SP_MODEL_JSON = Path("/srv/work/powjh-water-map/data/gpu_south_park_n.json")
GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")

# Parcel-level wastewater inventory (scripts/fetch_septic.py): Nelson Engineering & Alder
# Environmental (2018) Sewer Lines & Wastewater Treatment map, all classified parcels (WGS84).
SEPTIC_INVENTORY_POLYS = Path("/hd2/cache/powjh-water-map/septic/inventory_polygons_wgs84.geojson")
SEPTIC_TYPES = ("Septic_Buried", "Septic_Raised", "Multiple_Types", "Advanced_Treatment")
SEPTIC_COVERAGE_BUFFER_M = 100.0   # WSEO well points are often PLSS/road-side; treat within 100 m of a mapped parcel as covered
SEPTIC_YEAR_MATCH_RADIUS_M = 150.0  # nearest DOM well used for install year when none lies on the parcel
SEPTIC_NEIGHBORHOOD_RADIUS_M = 1000.0  # else: median priority year of DOM wells within 1 km (local build-out era)
SEPTIC_FALLBACK_YEAR = 1985         # install year when no DOM well is within 1 km either

OUT_GEOJSON = Path("/srv/work/powjh-water-map/data/verified_sources.geojson")
OUT_CATALOG = Path("/hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json")

# EPSG:3857 / WGS84 valley bounds (exact shared contract)
LAT_MIN, LAT_MAX = 43.2427882, 43.6871832
LON_MIN, LON_MAX = -110.9541547, -110.4949359

# Unit conversion: 1 lb/yr -> g/day (453.59237 / 365.25)
LB_YR_TO_G_DAY = 453.59237 / 365.25

# Known UI categories in static/verified_sources.js SOURCE_CATEGORIES
VALID_UI_CATEGORIES = frozenset({
    "pfas", "lust_open", "lust_resolved", "ust", "uic", "vrp", "wypdes", "golf", "wwtp", "ecoli_event",
})

# Forbidden PII keys & personal-residence anonymization map (preserved verbatim)
FORBIDDEN_PII_KEYS = {
    "owner", "owner_name", "dbo_Owners.Name", "applicant", "first_name",
    "last_name", "Volunteer", "VOL_CONT", "VOL_EMAIL", "VOL_PH", "VOL_M_ADD",
    "CON_CONTAC", "CONS_PH", "Proj_Manag", "Mail_Comp", "MAIL_ADD",
    "MAIL_CITY", "MAIL_ST", "MAIL_ZIP", "CONSULTANT",
}

PERSONAL_NAME_REPLACEMENTS: dict[str, str] = {
    "betty parks": "Historic Petroleum Release 0-000905 (Jackson)",
    "james brown": "Historic Petroleum Release 0-001334 (Jackson)",
    "frederick w  lutz": "Historic Petroleum Release 0-001998 (Jackson)",
    "frederick w lutz": "Historic Petroleum Release 0-001998 (Jackson)",
    "charles liesinger estate": "Historic Petroleum Release 0-003932 (Jackson)",
    "fleming residence": "Private Residential UST Facility (West Bank)",
    "petersen residence/whispering pines": "Whispering Pines Private Tank",
    "petersen residence": "Whispering Pines Private Tank",
    "randy foster home": "Private Class V Septic UIC (West Bank)",
    "lavern and price millward": "Private Class V Septic UIC (West Bank)",
    "earl downs": "Historic Industrial Drain UIC (Jackson)",
    "walker and carpenter": "Commercial Petroleum Site 0-003777 (Jackson)",
    "ian schroth": "Commercial Petroleum Site (Bondurant)",
}

# ---------------------------------------------------------------------------
# Carbon Section 2.1 / 2.2 — Seven Sewered Service Area Polygons (WGS84 lon, lat)
# ---------------------------------------------------------------------------
SEWERED_POLYGONS: dict[str, dict[str, Any]] = {
    "town_of_jackson": {
        "label": "Town of Jackson Municipal Sewer",
        "effective_year": 1975,
        "early_core_year": 1919,
        "coords": [
            (-110.8130, 43.4500),
            (-110.7850, 43.4500),
            (-110.7850, 43.4620),
            (-110.7750, 43.4660),
            (-110.7550, 43.4680),
            (-110.7380, 43.4740),
            (-110.7380, 43.4920),
            (-110.7580, 43.4950),
            (-110.7740, 43.4920),
            (-110.7930, 43.4850),
            (-110.8065, 43.4780),
            (-110.8130, 43.4710),
            (-110.8130, 43.4500),
        ],
        # Explicit cutout for unsewered Hi Country Subdivision
        "exclude_coords": [
            [
                (-110.8082, 43.4650),
                (-110.8035, 43.4650),
                (-110.8035, 43.4694),
                (-110.8082, 43.4694),
                (-110.8082, 43.4650),
            ],
        ],
    },
    "rafter_j_west_flat_creek": {
        "label": "Rafter J Ranch Sewer District (West of Flat Creek)",
        "effective_year": 1982,
        "coords": [
            (-110.8032, 43.4290),
            (-110.7830, 43.4290),
            (-110.7815, 43.4380),
            (-110.7830, 43.4480),
            (-110.8032, 43.4480),
            (-110.8032, 43.4290),
        ],
    },
    "melody_ranch_west_flat_creek": {
        "label": "Melody Ranch ISD (incl. Valley View & SP Service Ctr)",
        "effective_year": 1995,
        # Stepped along Hwy 89: covers Melody Ranch + Valley View + SP Service Center
        # while keeping Big Trails & SP Village outside the exterior shell
        "coords": [
            (-110.7935, 43.4065),
            (-110.7730, 43.4065),
            (-110.7730, 43.4293),
            (-110.7787, 43.4293),
            (-110.7777, 43.4258),
            (-110.7777, 43.42335),
            (-110.7784, 43.42335),
            (-110.7784, 43.4216),
            (-110.7935, 43.4216),
            (-110.7935, 43.4065),
        ],
        # Explicit cutout keeping unsewered Pub Place, O Bar B, and South Hwy 89 unmasked
        "exclude_coords": [
            [
                (-110.77825, 43.41685),
                (-110.77495, 43.41685),
                (-110.77495, 43.42205),
                (-110.77675, 43.42205),
                (-110.77675, 43.42325),
                (-110.77825, 43.42325),
                (-110.77825, 43.41685),
            ],
        ],
    },
    "three_creek_ranch_isd": {
        "label": "3 Creek Ranch Sewer District (Residential Parcels)",
        "effective_year": 2004,
        "coords": [
            (-110.8270, 43.4292),
            (-110.8135, 43.4292),
            (-110.8135, 43.4495),
            (-110.8270, 43.4495),
            (-110.8270, 43.4292),
        ],
    },
    "tvwsd": {
        "label": "Teton Village Water & Sewer District (TVWSD)",
        "effective_year": 1975,
        "formed_year": 1969,
        "coords": [
            (-110.8420, 43.5760),
            (-110.8180, 43.5760),
            (-110.8180, 43.5960),
            (-110.8420, 43.5960),
            (-110.8420, 43.5760),
        ],
    },
    "apwsd": {
        "label": "Aspens / Teton Pines Water & Sewer District (APWSD)",
        "effective_year": 1985,
        "formed_year": 1972,
        "coords": [
            (-110.8640, 43.5120),
            (-110.8380, 43.5120),
            (-110.8380, 43.5320),
            (-110.8640, 43.5320),
            (-110.8640, 43.5120),
        ],
    },
    "wilson_commercial_core_post2010": {
        "label": "Wilson Sewer District Commercial Core (Post-2010)",
        "effective_year": 2010,
        "coords": [
            (-110.8805, 43.4945),
            (-110.8685, 43.4945),
            (-110.8685, 43.5030),
            (-110.8805, 43.5030),
            (-110.8805, 43.4945),
        ],
    },
}

# ---------------------------------------------------------------------------
# All 5 Jackson Hole Golf Courses — Fairway Polygons & Exact Opening Years
# ---------------------------------------------------------------------------
GOLF_COURSES: list[dict[str, Any]] = [
    {
        "id": "golf_jh_golf_tennis",
        "name": "Jackson Hole Golf & Tennis Club",
        "opened_year": 1964,
        "start_year": 1964,
        "acres_irrigated": 145.0,
        "nitrate_modeled_in": "valley_rwpt",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.7515, 43.5675],
        "coords": [
            (-110.7610, 43.5595),
            (-110.7430, 43.5595),
            (-110.7420, 43.5755),
            (-110.7600, 43.5755),
            (-110.7610, 43.5595),
        ],
    },
    {
        "id": "golf_teton_pines",
        "name": "Teton Pines Country Club",
        "opened_year": 1987,
        "start_year": 1987,
        "acres_irrigated": 100.0,
        "nitrate_modeled_in": "gpu_fish_creek_n",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.8465, 43.5240],
        "coords": [
            (-110.8540, 43.5175),
            (-110.8390, 43.5175),
            (-110.8390, 43.5305),
            (-110.8540, 43.5305),
            (-110.8540, 43.5175),
        ],
    },
    {
        "id": "golf_3_creek_ranch",
        "name": "3 Creek Ranch Golf Club",
        "opened_year": 2004,
        "start_year": 2004,
        "acres_irrigated": 155.0,
        "nitrate_modeled_in": "valley_rwpt",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.8225, 43.4385],
        "coords": [
            (-110.8335, 43.4295),
            (-110.8125, 43.4295),
            (-110.8125, 43.4475),
            (-110.8335, 43.4475),
            (-110.8335, 43.4295),
        ],
    },
    {
        "id": "golf_snake_river_sporting",
        "name": "Snake River Sporting Club",
        "opened_year": 2007,
        "start_year": 2007,
        "acres_irrigated": 140.0,
        "nitrate_modeled_in": "valley_rwpt",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.7810, 43.2710],
        "coords": [
            (-110.7925, 43.2615),
            (-110.7695, 43.2615),
            (-110.7695, 43.2805),
            (-110.7925, 43.2805),
            (-110.7925, 43.2615),
        ],
    },
    {
        "id": "golf_shooting_star",
        "name": "Shooting Star Jackson Hole",
        "opened_year": 2009,
        "start_year": 2009,
        "acres_irrigated": 121.0,
        "nitrate_modeled_in": "gpu_fish_creek_n",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.8285, 43.5740],
        "coords": [
            (-110.8360, 43.5665),
            (-110.8210, 43.5665),
            (-110.8210, 43.5815),
            (-110.8360, 43.5815),
            (-110.8360, 43.5665),
        ],
    },
]

# ---------------------------------------------------------------------------
# Coordinate & Status Overrides (Carbon Section 2.3 — preserved verbatim)
# ---------------------------------------------------------------------------
LUST_OVERRIDES: dict[str, dict[str, Any]] = {
    "0-001098": {
        "name": "Wilson Gas (Station 22)",
        "status": "Resolved",
        "date_resolved": "2024-07-23",
        "lat": 43.497899,
        "lon": -110.875997,
        "qa_note": "Reconciled EPA Open -> WDEQ Resolved 2024-07-23; active through mid-2024 then decaying.",
    },
    "0-001607": {
        "name": "Colter Bay Fleet Fueling Facility",
        "status": "Resolved",
        "date_resolved": "2018-07-25",
        "lat": 43.913531,
        "lon": -110.635133,
        "qa_note": "Overrode erroneous EPA Moose coords & Open flag with WDEQ Colter Bay coords (outside valley domain).",
    },
    "0-005159": {
        "name": "Gunsight Pass Ranch",
        "status": "Open",
        "lat": 43.559444,
        "lon": -110.278611,
        "qa_note": "Overrode erroneous EPA valley geocode with WDEQ Gros Ventre coords (outside valley domain).",
    },
    "0-004164": {
        "name": "Fireside Resort (Hwy 390)",
        "address": "2780 N. Moose-Wilson Rd, Wilson",
        "city": "Wilson",
        "status": "Open",
        "lat": 43.52030,
        "lon": -110.84069,
        "public_conc_confirmed": False,
        "screening_tier": "open_lust_unverified_extent",
        "notes": (
            "WDEQ STP lists facility 0-004164 as an open in_project LUST release at 2780 N Moose Wilson Rd (Hwy 390, Wilson). "
            "Groundwater concentration and plume extent are modeled from WDEQ in_project status pending public-records monitoring logs."
        ),
        "qa_note": "Overrode erroneous Moran coord (43.832,-110.402) using exact parcel/WSEO coords for 2780 N Moose Wilson Rd (43.52030,-110.84069, verified on z=17 satellite imagery across from Teton Pines); flagged public_conc_confirmed=False pending WDEQ monitoring logs.",
    },
    "0-002413": {
        "name": "Teton Pass Radio Repeater 754603",
        "status": "Resolved",
        "date_resolved": "1991-11-20",
        "lat": 43.49750,
        "lon": -110.95550,
        "qa_note": "Overrode Jackson centroid geocode to Teton Pass summit (outside valley alluvial domain).",
    },
    "0-003436": {
        "name": "Teton Texaco / Downtown Cache St LUST Core",
        "status": "Open",
        "lat": 43.484706,
        "lon": -110.762408,
        "modeled_in": "gpu_jackson_benzene",
        "qa_note": "Primary source of audited 25 m gpu_jackson_benzene.npz sub-model; release onset ~1986 (discovered 1989); excluded from coarse complement post-1989 to prevent double-counting.",
    },
    "0-001517": {
        "address": "1005 S Highway 89, Jackson",
        "lat": 43.466494,
        "lon": -110.793735,
        "qa_note": "E-911/parcel audit: relocated Maverik Country Store #28 14,699 m north from erroneous Hoback cliff coord (43.344950,-110.722207) to 1005 S Highway 89, Jackson (43.466494,-110.793735).",
    },
    "0-001276": {
        "address": "~5 Miles South of Jackson, S Hwy 89 (South Park corridor estimate)",
        "lat": 43.418471,
        "lon": -110.775583,
        "notes": "Location refined to ~5 miles south of Jackson along the S Hwy 89 South Park corridor (replacing erroneous Downtown Jackson centroid geocode).",
        "qa_note": "E-911/parcel audit: relocated Max's Mobil 6,824 m south from erroneous Downtown Jackson coord (43.479490,-110.766520) to ~5 Miles South of Jackson, S Hwy 89 corridor (43.418471,-110.775583).",
    },
    "0-003158": {
        "address": "1140 W Highway 22, Jackson",
        "lat": 43.474097,
        "lon": -110.789710,
        "qa_note": "E-911/parcel audit: relocated Teton Gables Motel 1,226 m north from wrong-highway S Hwy 89 coord (43.463381,-110.793304) to 1140 W Highway 22, Jackson (43.474097,-110.789710).",
    },
    "0-001316": {
        "address": "7255 S Highway 89, Jackson",
        "lat": 43.381179,
        "lon": -110.747729,
        "qa_note": "E-911/parcel audit: relocated Evans Construction, Inc. 710 m north from erroneous Evans MHP coord (43.375177,-110.744725) to 7255 S Highway 89, Jackson (43.381179,-110.747729).",
    },
    "0-003949": {
        "address": "8405 E Ditch Creek Rd, Kelly",
        "lat": 43.670520,
        "lon": -110.597135,
        "qa_note": "E-911/parcel audit: relocated Teton Science School 643 m NE from sagebrush offset (43.666982,-110.603456) to 8405 E Ditch Creek Rd, Kelly (43.670520,-110.597135).",
    },
    "0-003724": {
        "address": "5355 W Highway 22, Wilson",
        "lat": 43.498239,
        "lon": -110.870452,
        "qa_note": "E-911/parcel audit: relocated Sleeping Indian Motel 353 m east from Fish Creek Inn offset (43.498148,-110.874830) to 5355 W Highway 22, Wilson (43.498239,-110.870452).",
    },
    "0-002521": {
        "address": "7652 Granite Loop Rd, Teton Village",
        "lat": 43.590869,
        "lon": -110.826005,
        "qa_note": "E-911/parcel audit: refined Jackson Hole Mountain Resort ~184 m to 7652 Granite Loop Rd, Teton Village (43.590869,-110.826005).",
    },
    "0-005127": {
        "address": "4525 N Fish Creek Rd, Wilson",
        "lat": 43.545423,
        "lon": -110.859355,
        "qa_note": "E-911/parcel audit: refined Former Toppan Estate ~175 m to 4525 N Fish Creek Rd, Wilson (43.545423,-110.859355).",
    },
    "0-003112": {
        "address": "340 N Cache St, Jackson",
        "lat": 43.483742,
        "lon": -110.761897,
        "qa_note": "E-911/parcel audit: refined Bridger Teton NF Supervisors Office ~152 m to 340 N Cache St, Jackson (43.483742,-110.761897).",
    },
    "0-000905": {
        "address": "P.O. Box 101, Jackson (Town of Jackson centroid)",
        "notes": (
            "WDEQ STP lists only a P.O. Box mailing address (P.O. Box 101, Jackson) for this resolved historic "
            "petroleum release; plotted at the Town of Jackson centroid pending WDEQ WYIMS file review."
        ),
        "qa_note": "Added transparent centroid disclaimer for P.O. Box-only historic LUST 0-000905 pending WDEQ WYIMS file review.",
    },
}

UIC_OVERRIDES: list[dict[str, Any]] = [
    {
        "permit_no": "13-021",
        "name_match": "snake river rv park",
        "lat": 43.340851,
        "lon": -110.723462,
        "address": "9705 S Hwy 89, Jackson — Snake River Cabins & RV Village (Sec 14)",
        "start_year": 1983,
        "nitrate_modeled_in": "gpu_hoback_nitrate",
        "notes": (
            "WDEQ Class V Septic UIC 13-021 (legacy permit WQD 83-186R, active since 1983) at "
            "9705 S Hwy 89 — Snake River Cabins & RV Village, Sec 14 (5,946 ft Hwy 89 floodplain). "
            "Coordinates verified via Teton County E-911/parcel audit (fixing 1,685 m north offset in Sec 11 "
            "and original erroneous WDEQ GIS west canyon-wall point at 43.341159, -110.731099). "
            "Nitrate modeled in high-resolution gpu_hoback_nitrate sub-model; ammonia/E. coli retained in valley_rwpt."
        ),
        "qa_note": (
            "E-911/parcel audit: updated uic_13-021 from prior Sec 11 override (43.3560,-110.7238) 1,685 m south "
            "to verified 9705 S Hwy 89 parcel (43.340851,-110.723462, Snake River Cabins & RV Village, Sec 14, "
            "5,946 ft), keeping start_year=1983 (legacy WQD 83-186R) and nitrate_modeled_in='gpu_hoback_nitrate'."
        ),
    },
    {
        "permit_no": "13-512",
        "name_match": "broken arrow",
        "lat": 43.292333,
        "lon": -110.666607,
        "address": "13055 S Highway 191, Jackson (T38N R115W S5 NENW)",
        "notes": (
            "Broken Arrow Ranch (City Kids Wilderness Project) Class V Septic UIC 13-512 at 13055 S Hwy 191 "
            "(T38N R115W S5 NENW, Hoback River valley floor). Relocated 9,449 m south from erroneous 1-Township "
            "WDEQ typo on a 7,934 ft USFS ridge onto active alluvial aquifer."
        ),
        "qa_note": (
            "E-911/parcel audit: relocated uic_13-512 (Broken Arrow Ranch — City Kids Wilderness Project) "
            "9,449 m south from 1-Township WDEQ typo on 7,934 ft USFS ridge (43.377262,-110.670688) to "
            "13055 S Highway 191, Jackson / T38N R115W S5 NENW (43.292333,-110.666607); flips mf6_active=True."
        ),
    },
    {
        "permit_no": "16-316",
        "name_match": "gros ventre river ranch",
        "lat": 43.635910,
        "lon": -110.572063,
        "address": "9750 E Upper Gros Ventre Rd, Kelly",
        "qa_note": (
            "E-911/parcel audit: relocated uic_16-316 (Gros Ventre River Ranch) 659 m SE off 22.1 deg USFS "
            "slope (43.638560,-110.580926) onto ranch valley floor at 9750 E Upper Gros Ventre Rd, Kelly "
            "(43.635910,-110.572063)."
        ),
    },
    {
        "permit_no": "16-433",
        "name_match": "moose enterprises",
        "lat": 43.656578,
        "lon": -110.710822,
        "address": "12170 Dornan Rd, Moose (Dornan's)",
        "qa_note": (
            "E-911/parcel audit: relocated uic_16-433 (Moose Enterprises Inc. / Dornan's) 576 m east across "
            "Snake River from GTNP HQ (43.655926,-110.717920) to 12170 Dornan Rd, Moose (43.656578,-110.710822)."
        ),
    },
    {
        "permit_no": "5E3-98-1",
        "name_match": "camp creek",
        "lat": 43.301536,
        "lon": -110.669296,
        "address": "12330 S Highway 191, Jackson (Camp Creek Inn lodge parcel)",
        "qa_note": (
            "E-911/parcel audit: relocated uic_5E3-98-1_camp_creek (Camp Creek Inn) 682 m NW off Bridger-Teton "
            "NF slope (43.297205,-110.663326) to 12330 S Highway 191, Jackson (43.301536,-110.669296)."
        ),
    },
    {
        "permit_no": "13-119",
        "name_match": "flat creek motel",
        "lat": 43.505162,
        "lon": -110.757527,
        "address": "1755 N Hwy 89, Jackson",
        "qa_note": (
            "E-911/parcel audit: relocated uic_13-119 (Flat Creek Motel) to verified 1755 N Hwy 89 parcel "
            "(43.505162,-110.757527), excluding 4 erroneous 6,495 ft cliff rows from averaged centroid."
        ),
    },
    {
        "permit_no": "WQD 88-359",
        "name_match": "crystal valley view",
        "lat": 43.471171,
        "lon": -110.785233,
        "address": "1040 Smith Ln / S32 NESE corridor, Jackson",
        "qa_note": (
            "E-911/parcel audit: relocated uic_WQD 88-359 (Crystal Valley View Apartments) 784 m south off "
            "29.4 deg East Gros Ventre Butte cliff (43.478221,-110.784883) to 1040 Smith Ln / S32 NESE "
            "corridor, Jackson (43.471171,-110.785233)."
        ),
    },
    {
        "permit_no": "WQD 82-240",
        "name_match": "private class v septic",
        "lat": 43.510700,
        "lon": -110.854350,
        "address": "Nethercott Ln / T41N R117W S14 SESW, Wilson",
        "qa_note": (
            "E-911/parcel audit: relocated uic_WQD 82-240 (Private Class V Septic UIC, West Bank) 633 m SW "
            "from Section 14 centroid (43.516101,-110.851860) to Nethercott Ln / T41N R117W S14 SESW, Wilson "
            "(43.510700,-110.854350)."
        ),
    },
    {
        "permit_no": "5C4-98-1",
        "name_match": "snow king",
        "lat": 43.4728,
        "lon": -110.7582,
        "address": "Snow King Resort, Jackson, WY",
        "qa_note": (
            "Overrode erroneous WDEQ GIS Horse Creek coords (43.349287,-110.717302) to "
            "Snow King Resort, Jackson (43.4728,-110.7582); preserved emits_plume=False, "
            "status='Expired', contaminants=['benzene'], load_tier='low'."
        ),
    },
    {
        "permit_no": "13-136",
        "name_match": "teton science schools",
        "lat": 43.51196,
        "lon": -110.84221,
        "address": "2150 N. Moose-Wilson Rd, Wilson (Former Mad Dog Ranch)",
        "status": "Resolved (Connected to Public Sewer 2025–2026)",
        "resolved_year": 2026,
        "end_year": 2026,
        "date_resolved": "2026-01-01",
        "notes": (
            "Teton Science Schools Wilson Campus (formerly Mad Dog Ranch, 2150 N. Moose-Wilson Rd; "
            "distinct from TSS main Jackson/Coyote Canyon campus at 700 Coyote Canyon Rd). "
            "Coordinates corrected ~380 m east from WDEQ GIS west-of-road point to actual parcel "
            "on east side of WY-390. Connected to public sewer and old septic decommissioned "
            "(2025–2026) alongside the Mad Dog Community Garden project; WDEQ registry still lists "
            "permit 13-136 as Authorized."
        ),
        "qa_note": (
            "Moved uic_13-136 ~380 m east onto 2150 N. Moose-Wilson Rd (43.51196,-110.84221, "
            "Mad Dog Ranch / TSS Wilson Campus) and marked resolved_year=2026 per TSS public "
            "sewer connection & septic decommissioning (2025–2026)."
        ),
    },
    {
        "permit_no": "15-370",
        "name_match": "aspens pines",
        "address": "4745 W. Willowbrook Ln, Wilson (APWSD WWTP & Injection Wells, SW of Teton Pines)",
        "notes": (
            "APWSD wastewater treatment plant and 5 Class V effluent injection wells (RECHARGE WELL 1–5; "
            "WYS-039-040 / WDEQ 15-370) at 4745 W. Willowbrook Ln, immediately SW of Teton Pines Golf "
            "Course (~1 mi south of The Aspens condos, which pipe sewage south to this plant). "
            "Aspens built 1971–1972."
        ),
        "qa_note": (
            "Added verified street address (4745 W. Willowbrook Ln, Wilson) and location note "
            "for APWSD WWTP & 5 Class V injection wells (confirmed via z=17 satellite imagery & "
            "22 WSEO well records at 4745 W. Willowbrook Ln)."
        ),
    },
    {
        "permit_no": "18-209",
        "name_match": "old west cabins",
        "lat": 43.394660,
        "lon": -110.750936,
        "address": "5755 S Hwy 89, Jackson (Game Creek)",
        "nitrate_modeled_in": "gpu_south_park_n",
        "qa_note": (
            "Added verified E-911 street address (5755 S Hwy 89, Jackson) and linked to 50 m "
            "South Park GPU reactive nitrogen sub-model (Tag 1)."
        ),
    },
]

WYPDES_EXCLUDED_PERMITS = {
    "WY0024708": "Grand Targhee Resort is in Alta, WY (west of Teton Range); WDEQ outfall coords (43.473,-110.575) are erroneous.",
}

VRP_OVERRIDES: dict[str, dict[str, Any]] = {
    "58.156": {
        "lat": 43.502590,
        "lon": -110.827889,
        "address": "1360 N Walton Ranch Rd, Jackson (corral dipping-vat UCA ~2,900 ft N of Hwy 22)",
        "notes": (
            "Walton Ranch WDEQ VRP 58.156 (Open, pesticides — historic corral livestock dipping-vat UCA "
            "~2,900 ft N of Hwy 22 at 1360 N Walton Ranch Rd). Relocated 2,165 m SW from 1,878-acre parcel "
            "centroid to verified UCA location."
        ),
        "qa_note": (
            "E-911/parcel audit: relocated vrp_58.156 (Walton Ranch) 2,165 m SW from 1,878-ac parcel centroid "
            "(43.519480,-110.814541) to corral dipping-vat UCA at 1360 N Walton Ranch Rd, Jackson "
            "(43.502590,-110.827889)."
        ),
    },
    "58.048": {
        "lat": 43.543330,
        "lon": -110.780270,
        "address": "Bar BC Ranch, SW 1/4 Sec 4 & NE 1/4 Sec 5 T41N R116W",
        "qa_note": (
            "E-911/parcel audit: relocated vrp_58.048 (Bar BC Ranch, Closed) 3,200 m SW from erroneous "
            "JH Golf & Tennis geocode (43.563446,-110.751911) to Bar BC Ranch SW 1/4 Sec 4 & NE 1/4 Sec 5 "
            "T41N R116W (43.543330,-110.780270)."
        ),
    },
}

WYPDES_OVERRIDES: dict[str, dict[str, Any]] = {
    "WY0049484": {
        "lat": 43.466070,
        "lon": -110.788610,
        "address": "Flat Creek Outfalls 001–004 (anchored at Outfall #2), Jackson",
        "notes": (
            "Jackson Thaw Well Project (WY0049484) covers 4 Flat Creek thermal thaw-well outfalls "
            "(Outfall 001: 43.45839, -110.79716; Outfall 002: 43.46607, -110.78861; "
            "Outfall 003: 43.47276, -110.77491; Outfall 004: 43.46097, -110.79402). "
            "Anchored on Outfall #2 directly on Flat Creek rather than averaging all 4 outfalls onto a hillside parcel."
        ),
        "qa_note": (
            "E-911/DEM audit: anchored wypdes_WY0049484 (Jackson Thaw Well Project) on actual Flat Creek "
            "Outfall #2 (43.466070,-110.788610) instead of 4-outfall mean (43.464548,-110.788675 on 13.1 deg slope)."
        ),
    },
}

UST_OVERRIDES: dict[str, dict[str, Any]] = {
    "0-003569": {
        "lat": 43.475631,
        "lon": -110.773702,
        "address": "580 W Broadway Ave, Jackson",
        "qa_note": (
            "E-911/parcel audit: relocated ust_0-003569 (Wrangler Petroleum) 1,028 m SW off 29.7 deg Saddle "
            "Butte hillside (DMS-rounded 43.483333,-110.766667) to 580 W Broadway Ave, Jackson "
            "(43.475631,-110.773702)."
        ),
    },
    "0-003983": {
        "lat": 43.476195,
        "lon": -110.772517,
        "address": "560 W Broadway Ave, Jackson",
        "qa_note": (
            "E-911/parcel audit: relocated ust_0-003983 (Cowboy Exxon) 522 m SW off duplicate Loaf 'N Jug "
            "cluster (43.479780,-110.768344) to 560 W Broadway Ave, Jackson (43.476195,-110.772517)."
        ),
    },
}

# Teton County Census population anchors (1915-2026)
CENSUS_ANCHORS: dict[int, int] = {
    1915: 1500,
    1920: 1650,
    1930: 2003,
    1940: 2543,
    1950: 2593,
    1960: 3062,
    1970: 4823,
    1980: 9355,
    1990: 11172,
    2000: 18357,
    2010: 21298,
    2020: 23331,
    2026: 23600,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sanitize_name(raw: str | None, fallback: str) -> str:
    if not raw:
        return fallback
    s = re.sub(r"\s+", " ", str(raw)).strip()
    low = s.lower()
    for pname, repl in PERSONAL_NAME_REPLACEMENTS.items():
        if pname in low:
            return repl
    if re.search(r"\b[a-z][a-z'\-]+\s+residence\b", low):
        parts = [p.strip() for p in re.split(r"[/—\-]+", s) if p.strip()]
        non_res = [p for p in parts if "residence" not in p.lower()]
        if non_res:
            return f"{non_res[0]} Private Facility"
        return f"Private Residential Facility ({fallback})"
    if re.search(r"\b[a-z][a-z'\-]+\s+home\b", low) and not re.search(
        r"\b(mobile|motor|nursing|group|foster|funeral|retirement|manufactured|country)\s+home\b|\bhome\s+(depot|park|ranch|owners|hoa)\b",
        low,
    ):
        return f"Private Residential Facility ({fallback})"
    return s


def canonical_alt_id(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip().upper()
    if s.startswith("WY"):
        s = s[2:]
    return s


def in_valley_bounds(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    return (LAT_MIN <= lat <= LAT_MAX) and (LON_MIN <= lon <= LON_MAX)


def parse_year(date_str: str | None, default: int | None = None) -> int | None:
    if not date_str:
        return default
    m = re.search(r"(18\d{2}|19\d{2}|20\d{2})", str(date_str))
    return int(m.group(1)) if m else default


def parse_year_frac(date_str: str | None) -> float | None:
    if not date_str:
        return None
    s = str(date_str).strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        doy = (datetime(yr, mo, dy) - datetime(yr, 1, 1)).days
        return round(yr + doy / 365.25, 3)
    yr = parse_year(s)
    return float(yr) if yr is not None else None


def build_septic_inventory_records(
    wells_gj: dict[str, Any],
    sewer_polys: dict[str, Polygon],
    legacy_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace the WSEO-domestic-well septic proxy with the mapped septic inventory where it exists.

    Records keep the `unsewered_dom_wells` schema (lon, lat, year, depth_ft, sewer_cutoff_year,
    sewer_zone) and add origin / treatment / inventory_as_of / year_source.

      inventory_2018        every mapped septic system (buried, raised, multiple, advanced) and every
                            'Unknown' parcel outside a sewered polygon; located at the parcel interior
                            point; install year from the earliest DOM well on the parcel, else the
                            nearest within 150 m, else the median of DOM wells within 1 km, else 1985
      pre_sewer_dom         DOM wells inside SEWERED_POLYGONS drilled before the district's effective
                            year and not on a mapped septic parcel (historic septic, cut off at sewer)
      wseo_post_inventory   DOM wells drilled after the inventory year (2015 West Bank, 2018 elsewhere)
                            inside coverage and not on a sewered (Public) parcel: systems permitted
                            since the map
      wseo_dom_proxy        DOM wells outside inventory coverage (legacy proxy, unchanged)
    Pre-inventory DOM wells inside coverage are dropped: the map says what is on those parcels.
    """
    from shapely import STRtree
    from shapely.geometry import shape as shp_shape
    from shapely import transform as shp_transform
    from shapely.ops import unary_union

    inv = json.loads(SEPTIC_INVENTORY_POLYS.read_text())
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    polys_utm, props = [], []
    for f in inv["features"]:
        g = shp_shape(f["geometry"])
        polys_utm.append(shp_transform(g, lambda a: np.column_stack(to_utm.transform(a[:, 0], a[:, 1]))))
        props.append(f["properties"])
    tree = STRtree(polys_utm)
    coverage = unary_union([g.buffer(SEPTIC_COVERAGE_BUFFER_M) for g in polys_utm])

    def sewer_zone_of(pt_ll: Point) -> tuple[str | None, int | None]:
        for sk, spoly in sewer_polys.items():
            if spoly.contains(pt_ll):
                return sk, int(SEWERED_POLYGONS[sk]["effective_year"])
        return None, None

    # Mapped septic systems
    sys_idx = []
    for i, pr in enumerate(props):
        t = pr["treatment"]
        if t in SEPTIC_TYPES:
            sys_idx.append(i)
        elif t == "Unknown":
            sk, eff = sewer_zone_of(Point(*pr["pt"]))
            if sk is None or eff > int(pr["inventory_as_of"]):
                sys_idx.append(i)
    sys_set = set(sys_idx)

    # DOM wells -> parcel
    wells = []
    for ft in wells_gj["features"]:
        pr = ft["properties"]
        if "DOM" not in str(pr.get("uses") or "").upper():
            continue
        lon, lat = ft["geometry"]["coordinates"][:2]
        if not in_valley_bounds(lat, lon):
            continue
        ux, uy = to_utm.transform(lon, lat)
        pu = Point(ux, uy)
        hits = [int(j) for j in tree.query(pu, predicate="within")]
        parcel = min(hits, key=lambda j: polys_utm[j].area) if hits else None
        wells.append({
            "lon": float(lon), "lat": float(lat), "ux": ux, "uy": uy,
            "year": parse_year(pr.get("priority_date"), 2000) or 2000,
            "depth_ft": float(pr.get("total_depth_ft") or 80.0),
            "parcel": parcel, "covered": coverage.contains(pu),
        })
    well_xy = np.array([[w["ux"], w["uy"]] for w in wells]) if wells else np.zeros((0, 2))
    well_tree = STRtree([Point(x, y) for x, y in well_xy])

    on_parcel: dict[int, list[int]] = {}
    for k, w in enumerate(wells):
        if w["parcel"] is not None:
            on_parcel.setdefault(w["parcel"], []).append(k)

    records: list[dict[str, Any]] = []
    year_src = Counter()
    for i in sys_idx:
        pr = props[i]
        lon, lat = pr["pt"]
        ks = on_parcel.get(i, [])
        if ks:
            k = min(ks, key=lambda kk: wells[kk]["year"])
            year, depth, ysrc = wells[k]["year"], wells[k]["depth_ft"], "dom_well_on_parcel"
        else:
            ux, uy = to_utm.transform(lon, lat)
            near = [int(j) for j in well_tree.query(Point(ux, uy).buffer(SEPTIC_YEAR_MATCH_RADIUS_M))]
            if near:
                k = min(near, key=lambda kk: (wells[kk]["ux"] - ux) ** 2 + (wells[kk]["uy"] - uy) ** 2)
                year, depth, ysrc = wells[k]["year"], wells[k]["depth_ft"], "nearest_dom_well_150m"
            else:
                hood = [int(j) for j in well_tree.query(Point(ux, uy).buffer(SEPTIC_NEIGHBORHOOD_RADIUS_M))]
                if hood:
                    year = int(np.median([wells[kk]["year"] for kk in hood]))
                    depth = float(np.median([wells[kk]["depth_ft"] for kk in hood]))
                    ysrc = "median_dom_wells_1km"
                else:
                    year, depth, ysrc = SEPTIC_FALLBACK_YEAR, 80.0, "fallback_1985"
        year = min(year, int(pr["inventory_as_of"]))
        year_src[ysrc] += 1
        sk, eff = sewer_zone_of(Point(lon, lat))
        cutoff = eff if (sk is not None and eff > int(pr["inventory_as_of"])) else None
        records.append({
            "lon": round(float(lon), 6), "lat": round(float(lat), 6), "year": int(year),
            "depth_ft": round(float(depth), 1), "sewer_cutoff_year": cutoff, "sewer_zone": sk,
            "origin": "inventory_2018", "treatment": pr["treatment"],
            "inventory_as_of": int(pr["inventory_as_of"]), "year_source": ysrc,
        })

    origin_counts = Counter()
    for w in wells:
        pt_ll = Point(w["lon"], w["lat"])
        sk, eff = sewer_zone_of(pt_ll)
        if sk is not None and w["year"] >= eff:
            continue  # always sewered
        base = {"lon": round(w["lon"], 6), "lat": round(w["lat"], 6), "year": int(w["year"]),
                "depth_ft": w["depth_ft"], "sewer_cutoff_year": eff if sk else None, "sewer_zone": sk,
                "treatment": None, "inventory_as_of": None, "year_source": "wseo_priority_date"}
        if not w["covered"]:
            records.append({**base, "origin": "wseo_dom_proxy"})
            origin_counts["wseo_dom_proxy"] += 1
            continue
        parcel = w["parcel"]
        p_type = props[parcel]["treatment"] if parcel is not None else None
        ref = parcel if parcel is not None else int(tree.nearest(Point(w["ux"], w["uy"])))
        inv_year = int(props[ref]["inventory_as_of"])
        if parcel is not None and parcel in sys_set:
            continue  # represented by the mapped system
        if sk is not None and w["year"] < eff:
            records.append({**base, "origin": "pre_sewer_dom"})
            origin_counts["pre_sewer_dom"] += 1
            continue
        if w["year"] > inv_year and p_type != "Public":
            records.append({**base, "origin": "wseo_post_inventory"})
            origin_counts["wseo_post_inventory"] += 1
            continue
        origin_counts["dropped_pre_inventory_covered"] += 1

    def active_count(recs, year):
        return sum(1 for r in recs if r["year"] <= year and (r["sewer_cutoff_year"] is None or year < r["sewer_cutoff_year"]))

    cov_ll = lambda r: coverage.contains(Point(*to_utm.transform(r["lon"], r["lat"])))  # noqa: E731
    legacy_cov = [r for r in legacy_records if cov_ll(r)]
    new_cov = [r for r in records if r["origin"] != "wseo_dom_proxy"]
    stats = {
        "source": "Nelson Engineering & Alder Environmental (2018) Sewer Lines & Wastewater Treatment map (scripts/fetch_septic.py)",
        "mapped_systems": len(sys_idx),
        "mapped_by_treatment": dict(Counter(props[i]["treatment"] for i in sys_idx)),
        "install_year_source": dict(year_src),
        "well_records_by_origin": dict(origin_counts),
        "records_total": len(records),
        "legacy_records_total": len(legacy_records),
        "covered_area_records": {"legacy": len(legacy_cov), "inventory": len(new_cov)},
        "covered_area_active": {str(y): {"legacy": active_count(legacy_cov, y), "inventory": active_count(new_cov, y)}
                                for y in (1975, 1995, 2010, 2018, 2026)},
        "active_total": {str(y): {"legacy": active_count(legacy_records, y), "inventory": active_count(records, y)}
                         for y in (1975, 1995, 2010, 2018, 2026)},
    }
    return records, stats


def strip_pii_dict(obj: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in obj.items():
        if k in FORBIDDEN_PII_KEYS or "owner" in k.lower() or "email" in k.lower() or "phone" in k.lower():
            continue
        out[k] = v
    return out


def interp_yearly(knots: list[tuple[float, float]], y_start: int = 1915, y_end: int = 2036) -> dict[str, float]:
    xs = np.array([k[0] for k in knots], dtype=np.float64)
    ys = np.array([k[1] for k in knots], dtype=np.float64)
    out: dict[str, float] = {}
    for y in range(y_start, y_end + 1):
        out[str(y)] = round(float(np.interp(float(y), xs, ys)), 5)
    return out


# ---------------------------------------------------------------------------
# Historical Schedules & Polygons (1915-2026 + 2027-2036)
# ---------------------------------------------------------------------------
def build_census_and_deficit(wseo_dom_by_year: dict[str, int]) -> dict[str, Any]:
    """Interpolate Teton County Census 1915-2026 and compute pre-1960 unrecorded settlement deficit."""
    anchor_yrs = np.array(sorted(CENSUS_ANCHORS.keys()), dtype=np.float64)
    anchor_pop = np.array([CENSUS_ANCHORS[int(y)] for y in anchor_yrs], dtype=np.float64)

    pop_by_year: dict[str, int] = {}
    for y in range(1915, 2027):
        pop_by_year[str(y)] = int(round(float(np.interp(float(y), anchor_yrs, anchor_pop))))
    for y in range(2027, 2037):
        pop_by_year[str(y)] = 23600

    # Taper fraction for unrecorded pre-Groundwater-Act (1947/1957) settlement deficit -> 0 by 1975
    deficit_taper: dict[str, float] = {}
    unrecorded_hh: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1957:
            taper = 1.0
        elif y < 1975:
            taper = max(0.0, (1975.0 - y) / (1975.0 - 1957.0))
        else:
            taper = 0.0
        deficit_taper[str(y)] = round(taper, 4)

        total_hh = pop_by_year[str(y)] / 3.0
        rec_dom = wseo_dom_by_year.get(str(min(y, 2026)), 0)
        unrec = max(0.0, total_hh - rec_dom) * taper
        unrecorded_hh[str(y)] = round(unrec, 1)

    return {
        "anchors": {str(k): v for k, v in sorted(CENSUS_ANCHORS.items())},
        "by_year": pop_by_year,
        "unrecorded_deficit_taper_by_year": deficit_taper,
        "estimated_unrecorded_households_by_year": unrecorded_hh,
        "note": (
            "Wyoming Groundwater Act enacted 1947/1957; pre-1960 WSEO DOM permits undercount "
            "homesteads & town lots. Deficit tapers linearly 1958->1974 to 0.0 in 1975 (Est track only)."
        ),
    }


def build_historic_unrecorded_settlements(is_mf6_active_fn: Any) -> list[dict[str, Any]]:
    """Define the 5 Est-track historic unrecorded settlement polygons/centers (1915-2026)."""

    # 1. Town of Jackson pre-sewer cesspools/outhouses (1915-1974)
    toj_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1918:
            v = 1.00
        elif y <= 1955:
            v = 0.65  # downtown core connects to 1919 Flat Creek sewer; outlying blocks on cesspools
        elif y <= 1974:
            v = 0.65 * (1975.0 - y) / (1975.0 - 1955.0)
        else:
            v = 0.0
        toj_act[str(y)] = round(v, 4)

    # 2. Wilson historic core (1915-2009; commercial core sewered 2010+)
    wil_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1957:
            v = 1.00
        elif y <= 1974:
            v = 1.00 - 0.65 * ((y - 1957.0) / (1975.0 - 1957.0))
        elif y <= 2009:
            # Residual unrecorded historic commercial/townsite septics pre-2010 Wilson sewer
            v = 0.35 * (2010.0 - y) / (2010.0 - 1974.0)
        else:
            v = 0.0
        wil_act[str(y)] = round(v, 4)

    # 3. Kelly townsite historic (1915-2026; sharp May 18, 1927 Kelly Flood reset + partial post-1928 recovery)
    kelly_deficit_act: dict[str, float] = {}
    kelly_rel_pop: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1926:
            pop_rel = 1.00
        elif y == 1927:
            # May 18, 1927 Kelly Flood destroys townsite (only schoolhouse & church survive)
            pop_rel = 0.10
        elif y <= 1945:
            pop_rel = 0.15 + 0.15 * ((y - 1928.0) / 17.0)
        elif y <= 1974:
            pop_rel = 0.30 + 0.15 * ((y - 1945.0) / 29.0)
        else:
            pop_rel = 0.45 + 0.15 * min(1.0, (y - 1975.0) / 51.0)
        kelly_rel_pop[str(y)] = round(pop_rel, 4)

        taper = 1.0 if y <= 1957 else (max(0.0, (1975.0 - y) / 18.0) if y < 1975 else 0.0)
        kelly_deficit_act[str(y)] = round(pop_rel * taper, 4)

    # 4. South Park & West Bank early hay/cattle homesteads (1915-1974)
    spwb_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1957:
            v = 1.00
        elif y <= 1974:
            v = (1975.0 - y) / (1975.0 - 1957.0)
        else:
            v = 0.0
        spwb_act[str(y)] = round(v, 4)

    # 5. Hoback historic camps & ranches (1920-1974)
    hob_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y < 1920:
            v = 0.0
        elif y <= 1957:
            v = 1.00
        elif y <= 1974:
            v = (1975.0 - y) / (1975.0 - 1957.0)
        else:
            v = 0.0
        hob_act[str(y)] = round(v, 4)

    settlements = [
        {
            "id": "town_jackson_pre_sewer",
            "name": "Town of Jackson Pre-Sewer Cesspools & Outhouses",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 1974,
            "taper_zero_year": 1975,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.36,
            "center": [-110.7625, 43.4799],
            "mf6_active": is_mf6_active_fn(43.4799, -110.7625),
            "coords": [
                (-110.7850, 43.4680),
                (-110.7450, 43.4680),
                (-110.7450, 43.4900),
                (-110.7850, 43.4900),
                (-110.7850, 43.4680),
            ],
            "activity_by_year": toj_act,
            "notes": "Unsewered downtown/fringe cesspools and privies outside early 1919 Flat Creek sewer trunk; eliminated by 1975-1978 full municipal sewering.",
        },
        {
            "id": "wilson_historic_core",
            "name": "Wilson Historic Core (Pre-2010 Commercial Sewer)",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 2009,
            "sewered_year": 2010,
            "taper_zero_year": 2010,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.14,
            "center": [-110.8745, 43.4988],
            "mf6_active": is_mf6_active_fn(43.4988, -110.8745),
            "coords": [
                (-110.8815, 43.4935),
                (-110.8675, 43.4935),
                (-110.8675, 43.5035),
                (-110.8815, 43.5035),
                (-110.8815, 43.4935),
            ],
            "activity_by_year": wil_act,
            "notes": "Historic Wilson crossing & commercial core cesspools/septics; unrecorded deficit tapers by 1975, residual pre-sewer commercial core ends 2010.",
        },
        {
            "id": "kelly_townsite_historic",
            "name": "Kelly Townsite Historic (May 18, 1927 Flood Reset)",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 2026,
            "taper_zero_year": 1975,
            "flood_reset_date": "1927-05-18",
            "flood_reset_year": 1927.38,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.12,
            "center": [-110.6230, 43.6235],
            "mf6_active": is_mf6_active_fn(43.6235, -110.6230),
            "coords": [
                (-110.6350, 43.6170),
                (-110.6100, 43.6170),
                (-110.6100, 43.6300),
                (-110.6350, 43.6300),
                (-110.6350, 43.6170),
            ],
            "activity_by_year": kelly_deficit_act,
            "relative_population_by_year": kelly_rel_pop,
            "notes": "Early Gros Ventre fan townsite wiped out by May 18, 1927 Kelly Flood (1925 Gros Ventre Slide dam failure); partial post-1928 recovery and WSEO permitting transition by 1975.",
        },
        {
            "id": "south_park_westbank_homesteads",
            "name": "South Park & West Bank Early Hay/Cattle Homesteads",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 1974,
            "taper_zero_year": 1975,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.28,
            "center": [-110.8050, 43.4350],
            "mf6_active": is_mf6_active_fn(43.4350, -110.8050),
            "coords": [
                (-110.8600, 43.3950),
                (-110.7720, 43.3950),
                (-110.7720, 43.4550),
                (-110.8550, 43.5250),
                (-110.8800, 43.5250),
                (-110.8600, 43.3950),
            ],
            "activity_by_year": spwb_act,
            "notes": "Pre-Groundwater-Act ranch homesteads & hay meadows across South Park and West Bank bench; transitions to recorded WSEO DOM wells by 1975.",
        },
        {
            "id": "hoback_historic_camps",
            "name": "Hoback Junction Historic Camps & Ranches",
            "track": "estimated",
            "start_year": 1920,
            "end_year": 1974,
            "taper_zero_year": 1975,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.10,
            "center": [-110.7350, 43.3260],
            "mf6_active": is_mf6_active_fn(43.3260, -110.7350),
            "coords": [
                (-110.7500, 43.3150),
                (-110.7200, 43.3150),
                (-110.7200, 43.3400),
                (-110.7500, 43.3400),
                (-110.7500, 43.3150),
            ],
            "activity_by_year": hob_act,
            "notes": "Historic Hoback confluence camps, dude ranches, and highway stops (1920-1974); transitions to WSEO DOM well tracking by 1975.",
        },
    ]
    return settlements


def build_historic_landscape_sources(is_mf6_active_fn: Any) -> list[dict[str, Any]]:
    """Non-regulatory historical landscape sources kept in sources_catalog_1915.json for GPU transport."""
    return [
        {
            "id": "elk_refuge_feedground",
            "name": "National Elk Refuge Winter Feedground",
            "track": "estimated",
            "source_type": "wildlife_feedground",
            "start_year": 1912,
            "end_year": 2036,
            "lon": -110.7280,
            "lat": 43.5120,
            "mf6_active": is_mf6_active_fn(43.5120, -110.7280),
            "coords": [
                (-110.7500, 43.4950),
                (-110.7000, 43.4950),
                (-110.7000, 43.5450),
                (-110.7500, 43.5450),
                (-110.7500, 43.4950),
            ],
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "load_g_n_day": 6500.0,
            "seasonal_weights": {"1": 2.0, "2": 0.4, "3": 0.1, "4": 1.5},
            "notes": "Established 1912; winter supplemental feedground concentrating 3,000-10,000 elk north of Jackson (diffuse winter manure/nitrate/bacteria baseline).",
        },
        {
            "id": "antelope_flats_homesteads",
            "name": "Antelope Flats / Mormon Row Historic Homesteads & Flood-Irrigated Ranches",
            "track": "estimated",
            "source_type": "ag_ranch",
            "start_year": 1915,
            "active_peak_end_year": 1950,
            "post_1950_multiplier": 0.05,
            "end_year": 2036,
            "lon": -110.6650,
            "lat": 43.6550,
            "mf6_active": is_mf6_active_fn(43.6550, -110.6650),
            "lat_min": 43.62,
            "east_of_snake_river": True,
            "coords": [
                (-110.7050, 43.6200),
                (-110.6000, 43.6200),
                (-110.6000, 43.6850),
                (-110.7050, 43.6850),
                (-110.7050, 43.6200),
            ],
            "contaminants": ["nitrate", "ecoli"],
            "notes": "Mormon Row / Antelope Flats hay & cattle homesteads active 1915-1950; drops to 0.05x after 1950 Grand Teton National Park expansion.",
        },
    ]


def build_early_fuel_era(is_mf6_active_fn: Any) -> dict[str, Any]:
    """Early Auto/Fuel Era (1919-1998) Est-track screening clusters & bare-steel UST curve."""
    mult = interp_yearly([
        (1915, 0.00),
        (1918, 0.00),
        (1919, 0.02),   # Kelly Mercantile 550-gal buried tank
        (1924, 0.02),
        (1925, 0.06),   # Early Broadway/Cache stations
        (1940, 0.11),
        (1954, 0.18),
        (1955, 0.22),   # Bare-steel UST surge begins
        (1965, 0.50),
        (1975, 0.80),
        (1978, 0.90),   # Bare-steel leak peak era (1978-1992)
        (1986, 1.00),
        (1990, 1.00),
        (1992, 0.92),
        (1995, 0.55),
        (1998, 0.15),   # Federal/WDEQ 1998 UST upgrade mandate
        (1999, 0.00),
        (2036, 0.00),
    ])
    # Enforce exact zero before 1919 and from 1999 onward
    for y in range(1915, 1919):
        mult[str(y)] = 0.0
    for y in range(1999, 2037):
        mult[str(y)] = 0.0

    return {
        "track": "estimated",
        "contaminants": ["benzene"],
        "start_year": 1919,
        "peak_years": [1978, 1992],
        "ust_upgrade_mandate_year": 1998,
        "bare_steel_multiplier_by_year": mult,
        "clusters": [
            {
                "id": "downtown_broadway_cache_early_stations",
                "name": "Historic Downtown Broadway / Cache St Fuel Stations",
                "lon": -110.7625,
                "lat": 43.4810,
                "radius_m": 350.0,
                "mf6_active": is_mf6_active_fn(43.4810, -110.7625),
                "start_year": 1925,
                "end_year": 1998,
                "weight": 0.55,
                "track": "estimated",
            },
            {
                "id": "west_broadway_auto_row_early",
                "name": "West Broadway / Flat Creek Historic Auto & Bulk Fuel Corridor",
                "lon": -110.7850,
                "lat": 43.4730,
                "radius_m": 400.0,
                "mf6_active": is_mf6_active_fn(43.4730, -110.7850),
                "start_year": 1945,
                "end_year": 1998,
                "weight": 0.25,
                "track": "estimated",
            },
            {
                "id": "wilson_early_fuel_stations",
                "name": "Historic Wilson Highway 22 Fuel Stations",
                "lon": -110.8755,
                "lat": 43.4980,
                "radius_m": 200.0,
                "mf6_active": is_mf6_active_fn(43.4980, -110.8755),
                "start_year": 1928,
                "end_year": 1998,
                "weight": 0.15,
                "track": "estimated",
            },
            {
                "id": "kelly_mercantile_550gal_1919",
                "name": "Historic Kelly Mercantile 550-gal Buried Fuel Tank",
                "lon": -110.6235,
                "lat": 43.6238,
                "radius_m": 60.0,
                "mf6_active": is_mf6_active_fn(43.6238, -110.6235),
                "start_year": 1919,
                "end_year": 1927.38,
                "weight": 0.05,
                "relative_strength": 0.05,
                "track": "estimated",
                "notes": "First buried fuel tank in Jackson Hole (1919); tiny trace eliminated by May 18, 1927 Kelly Flood.",
            },
        ],
    }


def build_pesticides_schedule() -> dict[str, Any]:
    """Post-WWII synthetic pesticides schedule (strictly ZERO 1915-1945, -50% step at 1972 DDT ban)."""
    norm_peak: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1945:
            v = 0.0
        elif y <= 1968:
            # 1946 -> 1968 post-WWII 2,4-D & DDT ag/mosquito fogging ramp
            v = float(np.interp(float(y), [1946.0, 1955.0, 1968.0], [0.12, 0.55, 1.00]))
        elif y <= 1971:
            v = float(np.interp(float(y), [1968.0, 1971.0], [1.00, 0.88]))
        elif y == 1972:
            # Exact -50% step at 1972 federal DDT ban (0.88 -> 0.44)
            v = 0.44
        elif y <= 1995:
            # Transition into targeted herbicide & modern turf/lawn IPM
            v = float(np.interp(float(y), [1972.0, 1985.0, 1995.0], [0.44, 0.34, 0.30]))
        else:
            v = 0.30
        norm_peak[str(y)] = round(v, 5)

    # Also normalized so 1996-2026 baseline = 1.00 (seamless match to 30-yr valley RWPT scale)
    base_1996 = norm_peak["1996"]
    norm_1996 = {y_k: round(val / base_1996, 5) for y_k, val in norm_peak.items()}
    norm_1996_scen_b = {
        y_k: (round(val * 0.5, 5) if int(y_k) >= 2027 else val)
        for y_k, val in norm_1996.items()
    }

    return {
        "zero_before_year": 1946,
        "peak_year": 1968,
        "ddt_ban_year": 1972,
        "ddt_ban_step_ratio": 0.50,
        "golf_turf_start_year": 1964,
        "ag_mosquito_normalized_to_1968_peak": norm_peak,
        "ag_mosquito_multiplier_rel_1996": norm_1996,
        "ag_mosquito_multiplier_rel_1996_scen_b": norm_1996_scen_b,
        "notes": (
            "Strictly 0.0 across 1915-1945 (pre-synthetic pesticide era). Post-WWII 2,4-D & DDT "
            "ag/mosquito spraying ramps 1946-1968, drops -50% at 1972 federal DDT ban (0.88->0.44), "
            "then transitions smoothly into modern golf/lawn IPM by 1995."
        ),
    }


def build_ranching_irrigation_schedule() -> dict[str, Any]:
    """Valley ranching/flood-irrigation multiplier (1.35x 1915-1965 -> 1.00x 1995-2026) + Antelope Flats."""
    valley_mult: dict[str, float] = {}
    antelope_mult: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1965:
            vm = 1.35
        elif y < 1995:
            vm = 1.35 - 0.35 * ((y - 1965.0) / 30.0)
        else:
            vm = 1.00
        valley_mult[str(y)] = round(vm, 5)
        antelope_mult[str(y)] = 1.00 if y <= 1950 else 0.05

    return {
        "valley_multiplier_by_year": valley_mult,
        "antelope_flats_mormon_row": {
            "lat_min": 43.62,
            "east_of_snake_river": True,
            "gtnp_expansion_year": 1950,
            "bbox_wgs84": [-110.7050, 43.6200, -110.6000, 43.6850],
            "multiplier_by_year": antelope_mult,
            "notes": "Active homestead flood-irrigated hay/cattle 1915-1950; drops to 0.05x after 1950 GTNP expansion.",
        },
        "usace_snake_river_levees": {
            "start_year": 1959,
            "end_year": 1964,
            "length_miles": 24.5,
        },
        "kelly_flood": {
            "date": "1927-05-18",
            "year_frac": 1927.38,
        },
    }


def build_pre_submodel_bridge_sources(
    unsewered_dom_wells: list[dict[str, Any]],
    tr_wgs_utm: Transformer,
) -> dict[str, Any]:
    """
    Calibrated pre-submodel bridge loading schedules with Carbon's EXACT g N/d rates
    so Neon-Model achieves ZERO cliff at 1990 (South Park) and 1995 (Fish Creek)!

    Grounded directly in:
      - data/gpu_south_park_n.json["model_info"]["handoff_1990_g_n_day"] (when present)
        with Carbon Section 2.1 fallback values:
          wwtp_lagoons:       8,300.0 g N/d (1978-1990, verified)
          hwy89_corridor_ver: 4,800.0 g N/d (1960-1990, verified)
          unsewered_dom_ver:  5,200.0 g N/d (1956-1990, verified)
          ag_elk_est:         5,500.0 g N/d (1915-1990, estimated)
      - scripts/run_gpu_fish_creek_n.py (1 lb/yr = 1.241868227 g/d):
          TVWSD UIC (1995.0):     2,200 lb/yr * 1.00  =  2,732.1 g N/d
          APWSD UIC (1995.0):       550 lb/yr * 1.00  =    683.0 g N/d
          West Bank Septics:     20,000 lb/yr * 0.68  = 16,889.4 g N/d
          Teton Pines Golf:      20,000*0.45*0.20     =  2,235.4 g N/d
          West Bank Lawns:       52,000 lb/yr * 0.12  =  7,749.3 g N/d
          Livestock (SRR/FC):   206,000 lb/yr * 0.045 = 11,512.1 g N/d
    """
    sp_bbox_utm = [514000.0, 4802500.0, 521500.0, 4813500.0]

    # --- South Park (< 1990) exact handoff rates ---
    sp_handoff_defaults = {
        "wwtp_lagoons": 8300.0,
        "hwy89_corridor_ver": 4800.0,
        "unsewered_dom_ver": 5200.0,
        "ag_elk_est": 5500.0,
    }
    sp_handoff = dict(sp_handoff_defaults)
    sp_handoff_source = "section_2_1_fallback"
    if SP_MODEL_JSON.exists():
        try:
            with open(SP_MODEL_JSON) as f_sp:
                sp_meta = json.load(f_sp).get("model_info", {})
            h90 = sp_meta.get("handoff_1990_g_n_day")
            if isinstance(h90, dict) and any(h90.get(k) is not None for k in sp_handoff_defaults):
                for k in sp_handoff_defaults:
                    if h90.get(k) is not None:
                        sp_handoff[k] = float(h90[k])
                sp_handoff_source = "gpu_south_park_n.json"
        except Exception:
            pass

    sp_wwtp_1990_g_d = round(sp_handoff["wwtp_lagoons"], 2)
    sp_septic_1990_g_d = round(sp_handoff["hwy89_corridor_ver"], 2)
    sp_dom_1990_g_d = round(sp_handoff["unsewered_dom_ver"], 2)
    sp_ag_elk_1990_g_d = round(sp_handoff["ag_elk_est"], 2)

    # WWTP lagoons: OFF before 1978, ON at 1978.0 (~83.6% of 1990 rate, matching pop 1978->1990) -> exact 1990 rate
    sp_wwtp_g_d_by_year: dict[str, float] = {}
    for y in range(1915, 1991):
        if y < 1978:
            val = 0.0
        else:
            frac = (y - 1978.0) / (1990.0 - 1978.0)
            val = sp_wwtp_1990_g_d * (0.836 + 0.164 * frac)
        sp_wwtp_g_d_by_year[str(y)] = round(val, 2)

    # Verified S. Hwy 89 corridor septics (Pub Pl / O Bar B / SP Village / Big Trails / N & S Hwy 89): ramps 1960 -> exact 1990 rate
    sp_septic_g_d_by_year: dict[str, float] = {}
    for y in range(1915, 1991):
        if y < 1960:
            val = 0.0
        else:
            frac = float(np.interp(float(y), [1960.0, 1970.0, 1980.0, 1990.0], [0.06, 0.25, 0.51, 1.00]))
            val = sp_septic_1990_g_d * frac
        sp_septic_g_d_by_year[str(y)] = round(val, 2)

    # Verified unsewered WSEO DOM wells inside SP_50m (1956-1990): exact WSEO priority_date buildout & sewer cutoffs
    sp_dom_wells_in_bbox: list[dict[str, Any]] = []
    for w in unsewered_dom_wells:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if sp_bbox_utm[0] <= ux <= sp_bbox_utm[2] and sp_bbox_utm[1] <= uy <= sp_bbox_utm[3]:
            sp_dom_wells_in_bbox.append(w)

    sp_dom_active_by_year: dict[int, int] = {}
    for y in range(1915, 1991):
        cnt = sum(
            1
            for w in sp_dom_wells_in_bbox
            if int(w["year"]) <= y and (w["sewer_cutoff_year"] is None or y < int(w["sewer_cutoff_year"]))
        )
        sp_dom_active_by_year[y] = cnt
    sp_dom_active_2026 = sum(
        1
        for w in sp_dom_wells_in_bbox
        if int(w["year"]) <= 2026 and (w["sewer_cutoff_year"] is None or 2026 < int(w["sewer_cutoff_year"]))
    )
    sp_dom_1990_cnt = max(sp_dom_active_by_year[1990], 1)
    sp_dom_g_d_by_year: dict[str, float] = {}
    for y in range(1915, 1991):
        if y < 1956:
            sp_dom_g_d_by_year[str(y)] = 0.0
        else:
            sp_dom_g_d_by_year[str(y)] = round(sp_dom_1990_g_d * (sp_dom_active_by_year[y] / sp_dom_1990_cnt), 2)

    # Estimated South Park non-point bridge (1915-1990): SP Elk Feedground + SP irrigated ag + lower Flat Creek urban fringe
    w_elk = 1000.0 / 5500.0
    w_ag = 4050.0 / 5500.0
    w_urb = 450.0 / 5500.0
    ag_1990_rmult = 1.35 - 0.35 * ((1990.0 - 1965.0) / 30.0)
    sp_ag_elk_g_d_by_year: dict[str, float] = {}
    sp_elk_by_yr: dict[str, float] = {}
    sp_ag_by_yr: dict[str, float] = {}
    sp_urb_by_yr: dict[str, float] = {}
    for y in range(1915, 1991):
        elk_m = 1.0
        ag_raw = 1.35 if y <= 1965 else (1.35 - 0.35 * ((y - 1965.0) / 30.0))
        ag_m = ag_raw / ag_1990_rmult
        urb_m = float(np.interp(float(y), [1915.0, 1950.0, 1970.0, 1980.0, 1990.0], [0.05, 0.15, 0.43, 0.84, 1.00]))
        v_elk = round(sp_ag_elk_1990_g_d * w_elk * elk_m, 2)
        v_ag = round(sp_ag_elk_1990_g_d * w_ag * ag_m, 2)
        v_urb = round(sp_ag_elk_1990_g_d * w_urb * urb_m, 2)
        sp_elk_by_yr[str(y)] = v_elk
        sp_ag_by_yr[str(y)] = v_ag
        sp_urb_by_yr[str(y)] = v_urb
        sp_ag_elk_g_d_by_year[str(y)] = round(v_elk + v_ag + v_urb, 2)
    # Lock exact 1990 sum to handoff target
    sp_ag_elk_g_d_by_year["1990"] = sp_ag_elk_1990_g_d

    # --- Fish Creek (< 1995) exact handoff rates ---
    fc_tvwsd_1995_g_d = round(2200.0 * LB_YR_TO_G_DAY, 2)                 # 2,732.11 g N/d
    fc_apwsd_1995_g_d = round(550.0 * LB_YR_TO_G_DAY, 2)                  # 683.03 g N/d
    fc_septic_1995_g_d = round(20000.0 * 0.68 * LB_YR_TO_G_DAY, 2)        # 16,889.41 g N/d
    fc_tp_golf_1995_g_d = round(20000.0 * 0.45 * 0.20 * LB_YR_TO_G_DAY, 2)  # 2,235.36 g N/d
    fc_lawns_1995_g_d = round(52000.0 * 0.12 * LB_YR_TO_G_DAY, 2)         # 7,749.26 g N/d
    fc_livestock_1995_g_d = round(206000.0 * 0.045 * LB_YR_TO_G_DAY, 2)   # 11,512.12 g N/d

    fc_tvwsd_by_yr: dict[str, float] = {}
    fc_apwsd_by_yr: dict[str, float] = {}
    fc_septic_by_yr: dict[str, float] = {}
    fc_tp_by_yr: dict[str, float] = {}
    fc_lawns_by_yr: dict[str, float] = {}
    fc_livestock_by_yr: dict[str, float] = {}

    for y in range(1915, 1996):
        # TVWSD UIC (1969-1995)
        if y < 1969:
            fc_tvwsd_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1969.0, 1978.0, 1988.0, 1995.0], [0.25, 0.55, 0.82, 1.00]))
            fc_tvwsd_by_yr[str(y)] = round(fc_tvwsd_1995_g_d * frac, 2)

        # APWSD UIC (1972-1995)
        if y < 1972:
            fc_apwsd_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1972.0, 1980.0, 1988.0, 1995.0], [0.25, 0.55, 0.80, 1.00]))
            fc_apwsd_by_yr[str(y)] = round(fc_apwsd_1995_g_d * frac, 2)

        # West Bank Septics (1955-1995)
        if y < 1955:
            fc_septic_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1955.0, 1965.0, 1975.0, 1985.0, 1995.0], [0.05, 0.14, 0.36, 0.72, 1.00]))
            fc_septic_by_yr[str(y)] = round(fc_septic_1995_g_d * frac, 2)

        # Teton Pines Golf (1987-1995; Shooting Star does not open until 2009)
        if y < 1987:
            fc_tp_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1987.0, 1989.0, 1995.0], [0.60, 1.00, 1.00]))
            fc_tp_by_yr[str(y)] = round(fc_tp_golf_1995_g_d * frac, 2)

        # West Bank Lawns (1965-1995)
        if y < 1965:
            fc_lawns_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1965.0, 1975.0, 1985.0, 1995.0], [0.05, 0.25, 0.62, 1.00]))
            fc_lawns_by_yr[str(y)] = round(fc_lawns_1995_g_d * frac, 2)

        # Livestock on Snake River Ranch / lower Fish Creek floodplain (1915-1995)
        rmult = 1.35 if y <= 1965 else (1.35 - 0.35 * ((y - 1965.0) / 30.0))
        fc_livestock_by_yr[str(y)] = round(fc_livestock_1995_g_d * rmult, 2)

    return {
        "south_park_pre1990": {
            "submodel_id": "gpu_south_park_n",
            "handoff_year": 1990,
            "handoff_source": sp_handoff_source,
            "subdomain_utm_bbox": sp_bbox_utm,
            "sources": {
                "wwtp_lagoons": {
                    "id": "bridge_sp_wwtp_1978_1990",
                    "name": "Town of Jackson WWTP Lagoons (Pre-1990 Bridge)",
                    "permit_no": "WY0021458",
                    "track": "verified",
                    "species": "nh4_n",
                    "contaminants": ["ammonia", "nitrate"],
                    "start_year": 1978,
                    "end_year": 1990,
                    "handoff_load_g_n_day": sp_wwtp_1990_g_d,
                    "load_g_n_day_by_year": sp_wwtp_g_d_by_year,
                    "release_depth_m_bgs": 2.0,
                    "notes": "Town of Jackson WWTP bentonite clay (1978) and GCL (1995) lagoons with unverified liner integrity (pre-1990 bridge).",
                    "lagoon_cells_wgs84": [
                        {"cell": "Cell 1", "lon_min": -110.7826, "lon_max": -110.7800, "lat_min": 43.3983, "lat_max": 43.4002, "weight": 1.4},
                        {"cell": "Cell 2", "lon_min": -110.7800, "lon_max": -110.7778, "lat_min": 43.3982, "lat_max": 43.4004, "weight": 4.4},
                        {"cell": "Cell 3A/B", "lon_min": -110.7778, "lon_max": -110.7758, "lat_min": 43.3982, "lat_max": 43.4001, "weight": 2.8},
                        {"cell": "Cell 4", "lon_min": -110.7758, "lon_max": -110.7740, "lat_min": 43.3981, "lat_max": 43.3995, "weight": 0.7},
                        {"cell": "Cell 5", "lon_min": -110.7740, "lon_max": -110.7724, "lat_min": 43.3981, "lat_max": 43.3991, "weight": 0.3},
                    ],
                },
                "hwy89_septics": {
                    "id": "bridge_sp_hwy89_septics_1960_1990",
                    "name": "South Hwy 89 / Pub Place / O Bar B / SP Village / Big Trails Septics (Pre-1990 Bridge)",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1960,
                    "end_year": 1990,
                    "handoff_load_g_n_day": sp_septic_1990_g_d,
                    "load_g_n_day_by_year": sp_septic_g_d_by_year,
                    "release_depth_m_bgs": 1.2,
                    "subclusters": [
                        {"name": "pub_core", "center": [-110.7765, 43.4206], "radius_m": 140.0, "weight": 34.0},
                        {"name": "o_bar_b", "center": [-110.7775, 43.4223], "radius_m": 110.0, "weight": 18.0},
                        {"name": "sp_village", "center": [-110.7790, 43.4260], "radius_m": 180.0, "weight": 14.0},
                        {"name": "big_trails", "center": [-110.7835, 43.4253], "radius_m": 260.0, "weight": 9.0},
                        {"name": "north_hwy89", "center": [-110.7825, 43.4298], "radius_m": 190.0, "weight": 13.0},
                        {"name": "south_hwy89", "center": [-110.7762, 43.4180], "radius_m": 150.0, "weight": 12.0},
                    ],
                },
                "sp_unsewered_doms": {
                    "id": "bridge_sp_unsewered_doms_1956_1990",
                    "name": "South Park Unsewered Subdivisions & WSEO DOM Wells (Pre-1990 Bridge)",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1956,
                    "end_year": 1990,
                    "handoff_load_g_n_day": sp_dom_1990_g_d,
                    "load_g_n_day_by_year": sp_dom_g_d_by_year,
                    "active_sp_dom_wells_1990": int(sp_dom_active_by_year[1990]),
                    "active_sp_dom_wells_2026": int(sp_dom_active_2026),
                    "release_depth_m_bgs": 1.2,
                    "notes": (
                        "Corrected unsewered WSEO DOM wells inside SP_50m (incl. Hi Country, North Meadow, "
                        "South Park Ranches; excluding sewered ToJ/Cottonwood, Rafter J, Melody Ranch/Valley View/"
                        "SP Service Center, and 3 Creek Ranch residential), scaled to Tag 3 1990 handoff rate."
                    ),
                },
                "sp_ag_elk": {
                    "id": "bridge_sp_ag_elk_1915_1990",
                    "name": "South Park Elk Feedground, Irrigated Ag & Lower Flat Creek Urban Fringe (Pre-1990 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1915,
                    "end_year": 1990,
                    "handoff_load_g_n_day": sp_ag_elk_1990_g_d,
                    "load_g_n_day_by_year": sp_ag_elk_g_d_by_year,
                    "components": {
                        "elk_feedground": {
                            "name": "South Park Elk Feedground (5855 S Hwy 89)",
                            "share_1990": round(w_elk, 5),
                            "handoff_load_g_n_day": round(sp_ag_elk_1990_g_d * w_elk, 2),
                            "nh3_shallow_g_n_day_1990": 140.0,
                            "load_g_n_day_by_year": sp_elk_by_yr,
                            "seasonal_weights": {"1": 2.0, "2": 0.4, "3": 0.1, "4": 1.5},
                            "center": [-110.7600, 43.3930],
                            "coords": [
                                (-110.7680, 43.3890),
                                (-110.7520, 43.3890),
                                (-110.7520, 43.3970),
                                (-110.7680, 43.3970),
                                (-110.7680, 43.3890),
                            ],
                        },
                        "irrigated_ag": {
                            "name": "South Park Irrigated Ag / Ranching (SP_50m irrig_mask)",
                            "share_1990": round(w_ag, 5),
                            "handoff_load_g_n_day": round(sp_ag_elk_1990_g_d * w_ag, 2),
                            "load_g_n_day_by_year": sp_ag_by_yr,
                            "uses_irrig_mask": True,
                        },
                        "flat_creek_urban_margin": {
                            "name": "Lower Flat Creek Urban / MS4 Margin",
                            "share_1990": round(w_urb, 5),
                            "handoff_load_g_n_day": round(sp_ag_elk_1990_g_d * w_urb, 2),
                            "load_g_n_day_by_year": sp_urb_by_yr,
                            "center": [-110.7965, 43.4575],
                            "coords": [
                                (-110.8050, 43.4500),
                                (-110.7880, 43.4500),
                                (-110.7880, 43.4650),
                                (-110.8050, 43.4650),
                                (-110.8050, 43.4500),
                            ],
                        },
                    },
                },
            },
        },
        "fish_creek_pre1995": {
            "submodel_id": "gpu_fish_creek_n",
            "handoff_year": 1995,
            "subdomain_utm_bbox": [505500.0, 4810500.0, 517500.0, 4828500.0],
            "ambient_bg_no3_mgl": 0.14,
            "sources": {
                "livestock": {
                    "id": "bridge_fc_livestock_1915_1995",
                    "name": "Snake River Ranch / Lower Fish Creek Livestock (Pre-1995 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ecoli"],
                    "start_year": 1915,
                    "end_year": 1995,
                    "f_leach": 0.045,
                    "applied_1995_lb_yr": 206000.0,
                    "handoff_load_g_n_day": fc_livestock_1995_g_d,
                    "load_g_n_day_by_year": fc_livestock_by_yr,
                    "seasonal_weights": {"1": 0.20, "2": 1.20, "3": 2.00, "4": 0.60},
                    "mf6_row_range": [150, 245],
                },
                "tvwsd_uic": {
                    "id": "bridge_fc_tvwsd_1969_1995",
                    "name": "TVWSD Class V UIC (WYS-039-042, Pre-1995 Bridge)",
                    "permit_no": "13-369",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1969,
                    "end_year": 1995,
                    "center": [-110.8279, 43.5828],
                    "spread_m": 140.0,
                    "handoff_load_g_n_day": fc_tvwsd_1995_g_d,
                    "load_g_n_day_by_year": fc_tvwsd_by_yr,
                    "seasonal_weights": {"1": 1.25, "2": 0.65, "3": 1.00, "4": 1.10},
                },
                "apwsd_uic": {
                    "id": "bridge_fc_apwsd_1972_1995",
                    "name": "APWSD Class V UIC (WYS-039-040, Pre-1995 Bridge)",
                    "permit_no": "15-370",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1972,
                    "end_year": 1995,
                    "center": [-110.83946, 43.52522],
                    "spread_m": 75.0,
                    "handoff_load_g_n_day": fc_apwsd_1995_g_d,
                    "load_g_n_day_by_year": fc_apwsd_by_yr,
                    "seasonal_weights": {"1": 1.15, "2": 0.80, "3": 1.15, "4": 0.90},
                },
                "west_bank_septics": {
                    "id": "bridge_fc_septics_1955_1995",
                    "name": "Wilson / West Bank Unsewered Septics (Pre-1995 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1955,
                    "end_year": 1995,
                    "applied_1995_lb_yr": 20000.0,
                    "f_deliv_mean": 0.68,
                    "f_deliv_seasonal": {"1": 0.82, "2": 0.54, "3": 0.54, "4": 0.82},
                    "handoff_load_g_n_day": fc_septic_1995_g_d,
                    "load_g_n_day_by_year": fc_septic_by_yr,
                },
                "teton_pines_golf": {
                    "id": "bridge_fc_teton_pines_1987_1995",
                    "name": "Teton Pines Golf Course (Pre-1995 Bridge)",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "pesticides"],
                    "start_year": 1987,
                    "end_year": 1995,
                    "f_leach": 0.20,
                    "applied_1995_lb_yr": 9000.0,
                    "handoff_load_g_n_day": fc_tp_golf_1995_g_d,
                    "load_g_n_day_by_year": fc_tp_by_yr,
                    "seasonal_weights": {"1": 0.20, "2": 1.60, "3": 1.80, "4": 0.40},
                    "center": [-110.8465, 43.5240],
                    "coords": GOLF_COURSES[1]["coords"],
                },
                "west_bank_lawns": {
                    "id": "bridge_fc_lawns_1965_1995",
                    "name": "West Bank Residential Lawns & Parks (Pre-1995 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "pesticides"],
                    "start_year": 1965,
                    "end_year": 1995,
                    "f_leach": 0.12,
                    "applied_1995_lb_yr": 52000.0,
                    "handoff_load_g_n_day": fc_lawns_1995_g_d,
                    "load_g_n_day_by_year": fc_lawns_by_yr,
                    "seasonal_weights": {"1": 0.20, "2": 1.60, "3": 1.80, "4": 0.40},
                },
            },
        },
    }


def infer_uic_start_year(permit_no: str, low_label: str, pstat: str) -> tuple[int, str | None]:
    """Assign historically accurate start years for Class V UIC facilities."""
    if "teton village water" in low_label:
        return 1969, "TVWSD formed 1969 (WYS-039-042 / WDEQ 13-369); Teton Village opened 1965."
    if "aspens pines" in low_label or "teton pines injection" in low_label:
        return 1972, "APWSD Class V injection wellfield (WYS-039-040 / WDEQ 15-370); Aspens built 1971-1972."
    if "sporting club" in low_label:
        return 2007, "Snake River Sporting Club developed 2007."
    if "gros ventre campgr" in low_label:
        return 1965, "NPS Gros Ventre Campground wastewater system (built mid-1960s)."
    if "moose treatment plant" in low_label:
        return 1975, "NPS Grand Teton Moose Treatment Plant."

    # Check explicit legacy WQD/UIC 2-digit permit year (e.g., WQD 79-593R-, WQD 82-240, UIC 91-121)
    m = re.search(r"\b(?:WQD|UIC)\s+(7\d|8\d|9\d)-", permit_no.upper())
    if m:
        return 1900 + int(m.group(1)), None

    return (1990 if pstat == "Authorized" else 1992), None


def uic_facility_slug(sanitized_name: str) -> str:
    """Deterministic, PII-safe facility slug derived strictly from sanitized UIC name."""
    low = sanitized_name.lower()
    known_slugs = (
        ("snow king", "snow_king"),
        ("jackson hole ski", "jh_ski"),
        ("camp creek", "camp_creek"),
        ("gros ventre", "gros_ventre_campgrnd"),
        ("indian springs", "indian_springs"),
        ("teton science", "teton_science_school"),
        ("private class v septic", "private_west_bank"),
    )
    for token, slug in known_slugs:
        if token in low:
            return slug
    cleaned = re.sub(
        r"^(?:septic\s+system|industrial\s+drain|wwtp)\s*(?:—|-|\(|\)|:)*\s*",
        "",
        low,
    )
    tokens = [t for t in re.split(r"[^a-z0-9]+", cleaned) if t and t not in ("the", "of", "and", "inc", "llc", "corp")]
    return "_".join(tokens[:4])[:28] or "site"


def build_hoback_nitrate_sources(
    verified_anchors: list[dict[str, Any]],
    clean_uics: list[dict[str, Any]],
    is_mf6_active_fn: Any,
) -> dict[str, Any]:
    """Audited Hoback Junction nitrate source catalog for run_gpu_hoback_nitrate.py."""
    anchors_by_id = {a["id"]: a for a in verified_anchors}
    uics_by_id = {u["id"]: u for u in clean_uics}
    hoback_rv = anchors_by_id["wdeq_nov_6016_20_hoback_rv"]
    hoback_mkt = anchors_by_id["swf_2016_0034_hoback_market_septic"]
    srv_rv = uics_by_id["uic_13-021"]

    return {
        "submodel_id": "gpu_hoback_nitrate",
        "species": "no3_n",
        "source_document": "WDEQ Dec 2024 Hoback Junction Conceptual Site Model (CSM)",
        "csm_project_area": {
            "id": "hoback_csm_161ac",
            "name": "Hoback Junction WDEQ Dec 2024 CSM Project Area",
            "plss": "T39N R116W S23/26/27",
            "area_acres": 161,
            "verified_county_permitted_septic_lots": 77,
            "estimated_unknown_status_septic_systems": 136,
            "total_septic_systems": 213,
            "verified_share": round(77 / 213, 4),
            "estimated_share": round(136 / 213, 4),
            "center": [-110.7306, 43.3245],
            "mf6_active": is_mf6_active_fn(43.3245, -110.7306),
            "bbox_wgs84": [-110.7420, 43.3175, -110.7220, 43.3325],
            "notes": (
                "WDEQ Dec 2024 CSM 161-acre Hoback Junction Project Area (T39N R116W S23/26/27): "
                "77 county-permitted verified septic lots + 136 unknown-status estimated septic systems "
                "= 213 total onsite wastewater systems on shallow Snake/Hoback alluvial fan."
            ),
        },
        "commercial_anchors": [
            {
                "id": hoback_rv["id"],
                "name": hoback_rv["name"],
                "permit_no": hoback_rv.get("permit_no", "SWF1999-0114 · NOV 6016-20"),
                "lat": hoback_rv["lat"],
                "lon": hoback_rv["lon"],
                "mf6_active": hoback_rv["mf6_active"],
                "track": hoback_rv["track"],
                "start_year": hoback_rv["start_year"],
                "end_year": hoback_rv["end_year"],
                "resolved_year": hoback_rv["resolved_year"],
                "design_gpd": 1950,
                "nov_2020_measured_gpd_range": [1681, 2106],
                "modeled_in": hoback_rv["modeled_in"],
                "emits_plume": hoback_rv["emits_plume"],
                "status": hoback_rv["status"],
            },
            {
                "id": hoback_mkt["id"],
                "name": hoback_mkt["name"],
                "permit_no": hoback_mkt.get("permit_no", "SWF2016-0034"),
                "lat": hoback_mkt["lat"],
                "lon": hoback_mkt["lon"],
                "mf6_active": hoback_mkt["mf6_active"],
                "track": hoback_mkt["track"],
                "start_year": hoback_mkt["start_year"],
                "end_year": hoback_mkt["end_year"],
                "resolved_year": hoback_mkt["resolved_year"],
                "design_gpd": 1700,
                "avg_2017_2020_gpd_range": [704, 1423],
                "historical_well_peak_no3_n_mgl": 59.4,
                "historical_well_peak_year": 2004,
                "distinct_from_open_lust_id": "0-001453",
                "modeled_in": hoback_mkt["modeled_in"],
                "emits_plume": hoback_mkt["emits_plume"],
                "status": hoback_mkt["status"],
            },
        ],
        "upgradient_uic_sources": [
            {
                "id": srv_rv["id"],
                "permit_no": srv_rv["permit_no"],
                "legacy_permit_no": "WQD 83-186R",
                "name": srv_rv["name"],
                "address": "9705 S Hwy 89 — Snake River Cabins & RV Village (Sec 14)",
                "elevation_ft": 5946,
                "lat": srv_rv["lat"],
                "lon": srv_rv["lon"],
                "original_erroneous_coords": [43.341159, -110.731099],
                "mf6_active": srv_rv["mf6_active"],
                "track": srv_rv["track"],
                "start_year": srv_rv["start_year"],
                "end_year": srv_rv["end_year"],
                "resolved_year": srv_rv["resolved_year"],
                "modeled_in": srv_rv["modeled_in"],
                "nitrate_modeled_in": srv_rv["nitrate_modeled_in"],
                "emits_plume": srv_rv["emits_plume"],
                "load_tier": srv_rv["load_tier"],
                "status": srv_rv["status"],
            },
        ],
    }


def main() -> None:
    with open(HARVEST_JSON) as f:
        hv = json.load(f)
    with open(HIST_RESEARCH_JSON) as f:
        hist_research = json.load(f)

    # Load MF6 active L1 mask to test whether points fall on active aquifer grid
    g = np.load(GRID_NPZ)
    xc, yc = g["xc"], g["yc"]
    idom0 = g["idomain"][0]
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)

    def is_mf6_active(lat: float, lon: float) -> bool:
        ux, uy = tr_wgs_utm.transform(lon, lat)
        c = int(round((ux - xc[0]) / (xc[1] - xc[0])))
        r = int(round((yc[0] - uy) / (yc[0] - yc[1])))
        if 0 <= r < idom0.shape[0] and 0 <= c < idom0.shape[1]:
            return bool(idom0[r, c] > 0)
        return False

    qa_log: dict[str, Any] = {
        "overrides_applied": [],
        "excluded_out_of_valley": [],
        "excluded_uic_subtypes": {},
        "uic_dedup_raw_to_clean": {},
        "pii_fields_stripped": sorted(FORBIDDEN_PII_KEYS),
        "pii_audit_passed": False,
        "timeline_span": "1915-2026 (112 years) + 2027-2036 A/B",
    }

    # -----------------------------------------------------------------------
    # 1. Build lookup tables for LUST coordinate backfill
    # -----------------------------------------------------------------------
    coord_lookup: dict[str, tuple[float, float, str]] = {}
    for r in hv["epa_ust_facilities"]:
        aid = canonical_alt_id(r.get("Facility_ID"))
        if aid and r.get("Latitude") and r.get("Longitude"):
            coord_lookup[aid] = (float(r["Latitude"]), float(r["Longitude"]), "epa_ust_facilities")
    for r in hv["wdeq_stp_gis"]:
        aid = canonical_alt_id(r.get("AltFacilit"))
        if aid and r.get("Latitude") and r.get("Longitude"):
            coord_lookup[aid] = (float(r["Latitude"]), float(r["Longitude"]), "wdeq_stp_gis")
    for r in hv["epa_lust_releases"]:
        aid = canonical_alt_id(r.get("Facility_ID"))
        if aid and aid not in coord_lookup and r.get("Latitude") and r.get("Longitude"):
            coord_lookup[aid] = (float(r["Latitude"]), float(r["Longitude"]), "epa_lust_releases")

    # -----------------------------------------------------------------------
    # 2. Reconcile & Deduplicate LUSTs (WDEQ in_project + resolved + EPA LUST)
    # -----------------------------------------------------------------------
    lust_by_id: dict[str, dict[str, Any]] = {}

    for r in hv["epa_lust_releases"]:
        aid = canonical_alt_id(r.get("Facility_ID")) or str(r.get("LUST_ID"))
        st = "Open" if str(r.get("Status", "")).lower() == "open" else "Resolved"
        lust_by_id[aid] = {
            "alt_id": aid,
            "name": sanitize_name(r.get("Name"), f"LUST Site {aid}"),
            "city": str(r.get("City") or "").strip(),
            "status": st,
            "date_resolved": None,
            "lat": float(r["Latitude"]) if r.get("Latitude") is not None else None,
            "lon": float(r["Longitude"]) if r.get("Longitude") is not None else None,
            "coord_source": "epa_lust_releases",
            "source_agency": "EPA/WDEQ STP",
            "modeled_in": "domenico_site",
        }

    for r in hv["wdeq_stp_spreadsheets"]["resolved"]:
        aid = canonical_alt_id(r.get("AltFacilityId"))
        rec = lust_by_id.get(aid, {
            "alt_id": aid,
            "name": sanitize_name(r.get("dbo_Facilities.Name"), f"LUST Site {aid}"),
            "city": str(r.get("City") or "").strip(),
            "source_agency": "WDEQ STP",
            "modeled_in": "domenico_site",
        })
        rec["name"] = sanitize_name(r.get("dbo_Facilities.Name") or rec.get("name"), f"LUST Site {aid}")
        rec["status"] = "Resolved"
        rec["date_resolved"] = str(r.get("DateResolved") or "").strip() or rec.get("date_resolved")
        if r.get("Latitude") is not None and r.get("Longitude") is not None:
            rec["lat"] = float(r["Latitude"])
            rec["lon"] = float(r["Longitude"])
            rec["coord_source"] = "wdeq_stp_resolved"
        elif aid in coord_lookup:
            rec["lat"], rec["lon"], rec["coord_source"] = coord_lookup[aid]
        lust_by_id[aid] = rec

    for r in hv["wdeq_stp_spreadsheets"]["in_project"]:
        aid = canonical_alt_id(r.get("AltFacilityId"))
        rec = lust_by_id.get(aid, {
            "alt_id": aid,
            "name": sanitize_name(r.get("dbo_Facilities.Name"), f"LUST Site {aid}"),
            "city": str(r.get("City") or "").strip(),
            "source_agency": "WDEQ STP",
            "modeled_in": "domenico_site",
        })
        rec["name"] = sanitize_name(r.get("dbo_Facilities.Name") or rec.get("name"), f"LUST Site {aid}")
        rec["status"] = "Open"
        rec["date_resolved"] = None
        if r.get("Latitude") is not None and r.get("Longitude") is not None:
            rec["lat"] = float(r["Latitude"])
            rec["lon"] = float(r["Longitude"])
            rec["coord_source"] = "wdeq_stp_in_project"
        elif aid in coord_lookup:
            rec["lat"], rec["lon"], rec["coord_source"] = coord_lookup[aid]
        lust_by_id[aid] = rec

    for aid, ov in LUST_OVERRIDES.items():
        if aid in lust_by_id:
            for k, v in ov.items():
                if k != "qa_note":
                    lust_by_id[aid][k] = v
            if "lat" in ov or "lon" in ov:
                lust_by_id[aid]["coord_source"] = "section_2_3_override"
            qa_log["overrides_applied"].append({
                "id": f"lust_{aid}",
                "alt_id": aid,
                "name": ov.get("name") or lust_by_id[aid]["name"],
                "note": ov["qa_note"],
            })

    table_c5d_confirmed_open_lusts = frozenset({
        "0-003436", "0-001916", "0-002019", "0-001061", "0-001453",
    })

    clean_lusts: list[dict[str, Any]] = []
    for aid, rec in sorted(lust_by_id.items()):
        lat, lon = rec.get("lat"), rec.get("lon")
        if not in_valley_bounds(lat, lon):
            qa_log["excluded_out_of_valley"].append({
                "source_type": "lust",
                "id": aid,
                "name": rec["name"],
                "lat": lat,
                "lon": lon,
            })
            continue
        res_yr = parse_year(rec.get("date_resolved"))
        res_yr_frac = parse_year_frac(rec.get("date_resolved"))
        # Historical 1982-1992 release start years; Teton Texaco = 1986; shut off at exact DateResolved
        if rec["status"] == "Open":
            if aid == "0-003436":
                start_yr = 1986
            elif aid in ("0-002019", "0-001453", "0-001061"):
                start_yr = 1988
            elif aid == "0-004164":
                start_yr = 2012
            else:
                start_yr = 1992
            if aid in table_c5d_confirmed_open_lusts:
                rec["public_conc_confirmed"] = True
            elif "public_conc_confirmed" not in rec:
                rec["public_conc_confirmed"] = False
        else:
            start_yr = max(1982, (res_yr - 8) if res_yr else 1988)
        rec["id"] = f"lust_{aid}"
        rec["start_year"] = start_yr
        rec["resolved_year"] = res_yr
        rec["resolved_year_frac"] = res_yr_frac
        rec["mf6_active"] = is_mf6_active(lat, lon)
        rec["contaminants"] = ["benzene"]
        rec["emits_plume"] = True
        rec["track"] = "verified"
        rec["source_type"] = "lust_open" if rec["status"] == "Open" else "lust_resolved"
        rec["category"] = rec["source_type"]
        clean_lusts.append(strip_pii_dict(rec))

    # -----------------------------------------------------------------------
    # 3. Clean & Deduplicate WDEQ Class V UICs (301 raw rows -> 36 clean)
    # -----------------------------------------------------------------------
    excluded_sub_counts = Counter()
    uic_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    status_rank = {
        "Authorized": 5, "Pending": 4, "Expired": 3,
        "Deficient": 2, "Terminated": 1, "Withdrawn": 0, "Denied": 0,
    }

    for r in hv["wdeq_uic_class_v"]:
        fs = str(r.get("FederalSub") or "")
        m = re.search(r"\b(5[A-Z]\d?)\b", fs)
        subcode = m.group(1) if m else "OTHER"
        if subcode in ("5C2", "5C3", "5B4", "5B6", "5H1", "5H3"):
            excluded_sub_counts[subcode] += 1
            continue
        lat, lon = r.get("Latitude"), r.get("Longitude")
        if not in_valley_bounds(lat, lon):
            qa_log["excluded_out_of_valley"].append({
                "source_type": "uic", "id": r.get("PermitNumb"), "lat": lat, "lon": lon
            })
            continue
        fac = str(r.get("FacilityNa") or "").strip()
        comp = str(r.get("CompanyNam") or "").strip()
        norm_key = re.sub(r"[^a-z0-9]+", "", (fac + comp).lower())[:36]
        gkey = (norm_key, subcode)
        uic_groups.setdefault(gkey, []).append(r)

    clean_uics: list[dict[str, Any]] = []
    for gkey, rows in sorted(uic_groups.items()):
        rows_sorted = sorted(rows, key=lambda x: status_rank.get(str(x.get("PermitStat")), -1), reverse=True)
        best = rows_sorted[0]
        pstat = str(best.get("PermitStat") or "")
        if pstat in ("Withdrawn", "Denied"):
            continue
        fs = str(best.get("FederalSub") or "")
        m = re.search(r"\b(5[A-Z]\d?)\b", fs)
        subcode = m.group(1) if m else "5F"
        lat = float(np.mean([float(x["Latitude"]) for x in rows]))
        lon = float(np.mean([float(x["Longitude"]) for x in rows]))
        raw_label = f"{best.get('FacilityNa') or ''} — {best.get('CompanyNam') or ''}".strip(" —")
        low = raw_label.lower()
        name = sanitize_name(raw_label, f"Class V UIC {subcode}")

        if pstat == "Terminated" and ("airport" in low or "snake river mobile home" in low):
            continue

        modeled_in = "valley_rwpt"
        if "teton village water" in low or "aspens pines" in low or "teton pines injection" in low:
            modeled_in = "gpu_fish_creek_n"

        if subcode in ("5D", "5F"):
            contams = ["nitrate", "ammonia", "ecoli"]
            emits_plume = True
            if any(k in low for k in (
                "wwtp", "treatment plant", "gros ventre campground", "evans mobile",
                "sporting club", "flat creek motel", "rv park", "teton village", "aspens pines",
            )):
                load_tier = "high"
            else:
                load_tier = "moderate"
        else:
            contams = ["benzene"]
            emits_plume = False
            load_tier = "low"

        pno = str(best.get("PermitNumb") or "")
        start_yr, hist_note = infer_uic_start_year(pno, low, pstat)
        uic_rec: dict[str, Any] = {
            "id": f"uic_{pno or gkey[0]}",
            "permit_no": pno,
            "name": name,
            "subtype": subcode,
            "status": pstat,
            "n_wells_merged": len(rows),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "contaminants": contams,
            "emits_plume": emits_plume,
            "load_tier": load_tier,
            "start_year": start_yr,
            "end_year": 2036 if pstat in ("Authorized", "Expired", "Pending") else 2012,
            "resolved_year": 2012 if pstat == "Terminated" else None,
            "modeled_in": modeled_in,
            "source_agency": "WDEQ Class V UIC",
            "track": "verified",
            "source_type": f"uic_{subcode.lower()}",
            "category": "uic",
        }
        if hist_note:
            uic_rec["notes"] = hist_note
        clean_uics.append(uic_rec)

    # Disambiguate duplicate template PermitNumb IDs (e.g., 5C4-98-1 x2, 5E3-98-1 x5)
    # while keeping permit_no verbatim and using strictly PII-safe sanitized facility slugs.
    uic_id_counts = Counter(u["id"] for u in clean_uics)
    seen_uic_ids: set[str] = set()
    for u in clean_uics:
        base_id = u["id"]
        if uic_id_counts[base_id] > 1:
            slug = uic_facility_slug(u["name"])
            cand = f"{base_id}_{slug}"
            suffix = 2
            while cand in seen_uic_ids:
                cand = f"{base_id}_{slug}_{suffix}"
                suffix += 1
            u["id"] = cand
        seen_uic_ids.add(u["id"])

    # Apply audited UIC coordinate & metadata overrides (matching LUST_OVERRIDES provenance logging)
    for ov in UIC_OVERRIDES:
        pno_target = ov["permit_no"]
        name_match = str(ov.get("name_match") or "").lower()
        matches = [
            u for u in clean_uics
            if u["permit_no"] == pno_target and (not name_match or name_match in u["name"].lower())
        ]
        assert len(matches) == 1, (
            f"UIC_OVERRIDES target permit_no={pno_target!r}, name_match={name_match!r} "
            f"matched {len(matches)} records (expected 1)"
        )
        u = matches[0]
        for k, v in ov.items():
            if k not in ("permit_no", "name_match", "qa_note"):
                u[k] = round(float(v), 6) if k in ("lat", "lon") else v
        u["mf6_active"] = is_mf6_active(u["lat"], u["lon"])
        u["coord_source"] = "uic_geocode_override"
        qa_log["overrides_applied"].append({
            "id": u["id"],
            "permit_no": u["permit_no"],
            "name": u["name"],
            "note": ov["qa_note"],
        })

    qa_log["excluded_uic_subtypes"] = dict(excluded_sub_counts)
    qa_log["uic_dedup_raw_to_clean"] = {
        "raw_rows": len(hv["wdeq_uic_class_v"]),
        "clean_facilities": len(clean_uics),
    }

    # -----------------------------------------------------------------------
    # 4. Clean WDEQ VRP Sites (7 rows)
    # -----------------------------------------------------------------------
    clean_vrps: list[dict[str, Any]] = []
    for r in hv["wdeq_vrp_sites"]:
        lat, lon = float(r["POINT_Y"]), float(r["POINT_X"])
        if not in_valley_bounds(lat, lon):
            continue
        contam_txt = str(r.get("CONTAMINAN") or "").lower()
        contam_med = str(r.get("CONTAM_MED") or "").strip()
        contam_med_l = contam_med.lower()
        contams: list[str] = []
        if "pesticid" in contam_txt:
            contams.append("pesticides")
        if any(tok in contam_txt for tok in ("pce", "arsenic", "dioxin")):
            contams.append("solvents_metals")
        is_gw_petroleum = (
            (
                "petroleum" in contam_txt
                or "fuel" in contam_txt
                or "btex" in contam_txt
                or "gasoline" in contam_txt
                or "diesel" in contam_txt
            )
            and ("oil/grease" not in contam_txt)
            and (contam_med_l != "soil")
        )
        if is_gw_petroleum:
            contams.append("benzene")
        if not contams:
            contams = ["solvents_other"]
        emits_plume = bool(is_gw_petroleum or ("pesticides" in contams and "groundwater" in contam_med_l))
        accep_yr = int(r.get("ACCEP_YR") or 2005)
        cl_yr = int(r.get("VRP_CL_YR") or 0)
        status = str(r.get("STATUS") or "Open")
        vrp_rec: dict[str, Any] = {
            "id": f"vrp_{r.get('VRP_Number')}",
            "vrp_number": str(r.get("VRP_Number")),
            "name": sanitize_name(r.get("Site_Name"), f"VRP {r.get('VRP_Number')}"),
            "status": status,
            "contaminant_text": str(r.get("CONTAMINAN") or ""),
            "contaminated_medium": contam_med,
            "contaminants": contams,
            "emits_plume": emits_plume,
            "start_year": max(1985, accep_yr - 4),
            "closed_year": cl_yr if cl_yr > 0 else None,
            "resolved_year": cl_yr if cl_yr > 0 else None,
            "end_year": cl_yr if cl_yr > 0 else None,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "modeled_in": "domenico_site" if is_gw_petroleum else "valley_rwpt",
            "source_agency": "WDEQ VRP",
            "track": "verified",
            "source_type": "vrp_site",
            "category": "vrp",
        }
        if contam_med_l == "soil":
            vrp_rec["notes"] = (
                "WDEQ VRP contaminated medium is Soil only (no confirmed groundwater plume); "
                "plotted as inventory marker only (0 modeled groundwater plume)."
            )
        vrp_no = vrp_rec["vrp_number"]
        if vrp_no in VRP_OVERRIDES:
            ov = VRP_OVERRIDES[vrp_no]
            for k, v in ov.items():
                if k != "qa_note":
                    vrp_rec[k] = round(float(v), 6) if k in ("lat", "lon") else v
            vrp_rec["mf6_active"] = is_mf6_active(vrp_rec["lat"], vrp_rec["lon"])
            vrp_rec["coord_source"] = "vrp_geocode_override"
            qa_log["overrides_applied"].append({
                "id": vrp_rec["id"],
                "vrp_number": vrp_no,
                "name": vrp_rec["name"],
                "note": ov["qa_note"],
            })
        clean_vrps.append(vrp_rec)

    # -----------------------------------------------------------------------
    # 5. Clean WYPDES Outfalls (exact historical start years!)
    # -----------------------------------------------------------------------
    wypdes_start_years = {
        "WY0000019": (1958, "USFWS Jackson National Fish Hatchery established 1958."),
        "WY0021458": (1978, "South Park WWTP Lagoons (WY0021458) — bentonite clay (1978) and GCL (1995) lagoons with unverified liner integrity, replacing pre-1978 downtown Flat Creek sewer outfall."),
        "WY0049484": (1990, None),
        "WY0052094": (2004, "3 Creek Ranch development opened 2004."),
        "WY0095320": (2005, "Snake River Mobile Home Park MBR system."),
        "WY0096440": (2020, "Astoria Hot Springs Park opened 2020."),
    }

    wypdes_by_permit: dict[str, list[dict[str, Any]]] = {}
    for r in hv["wdeq_wypdes_outfalls"]:
        pno = str(r.get("WYPermitNu") or "").strip()
        if pno in WYPDES_EXCLUDED_PERMITS:
            qa_log["overrides_applied"].append({
                "id": pno, "name": r.get("FacilityNa"), "note": WYPDES_EXCLUDED_PERMITS[pno]
            })
            qa_log["excluded_out_of_valley"].append({
                "source_type": "wypdes", "id": pno, "name": r.get("FacilityNa")
            })
            continue
        wypdes_by_permit.setdefault(pno, []).append(r)

    clean_wypdes: list[dict[str, Any]] = []
    for pno, rows in sorted(wypdes_by_permit.items()):
        r0 = rows[0]
        lat = float(np.mean([float(x["Latitude_O"]) for x in rows]))
        lon = float(np.mean([float(x["Longitude_"]) for x in rows]))
        if not in_valley_bounds(lat, lon):
            continue
        ptype = str(r0.get("PermitType") or "")
        modeled_in = "gpu_south_park_n" if pno == "WY0021458" else "valley_rwpt"
        if pno in ("WY0021458", "WY0095320"):
            contams = ["nitrate", "ammonia"]
        elif pno == "WY0000019":
            contams = ["nitrate"]
        else:
            contams = ["thermal_industrial"]
        start_yr, hist_note = wypdes_start_years.get(pno, (1990, None))
        wy_rec: dict[str, Any] = {
            "id": f"wypdes_{pno}",
            "permit_no": pno,
            "name": sanitize_name(r0.get("FacilityNa"), f"WYPDES {pno}"),
            "permit_type": ptype,
            "receiving_water": str(r0.get("ReceivingW") or ""),
            "status": str(r0.get("PermitStat") or "In Effect"),
            "n_outfalls": len(rows),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "contaminants": contams,
            "start_year": start_yr,
            "modeled_in": modeled_in,
            "source_agency": "WDEQ WYPDES",
            "track": "verified",
            "source_type": "wypdes_outfall",
            "category": "wwtp" if pno == "WY0021458" else "wypdes",
        }
        if pno == "WY0021458":
            wy_rec["subtitle"] = "South Park WWTP Lagoons (WY0021458)"
        if hist_note:
            wy_rec["notes"] = hist_note
        if pno in WYPDES_OVERRIDES:
            ov = WYPDES_OVERRIDES[pno]
            for k, v in ov.items():
                if k != "qa_note":
                    wy_rec[k] = round(float(v), 6) if k in ("lat", "lon") else v
            wy_rec["mf6_active"] = is_mf6_active(wy_rec["lat"], wy_rec["lon"])
            wy_rec["coord_source"] = "wypdes_geocode_override"
            qa_log["overrides_applied"].append({
                "id": wy_rec["id"],
                "permit_no": pno,
                "name": wy_rec["name"],
                "note": ov["qa_note"],
            })
        clean_wypdes.append(wy_rec)

    # -----------------------------------------------------------------------
    # 6. Clean EPA UST Facilities (registered tank inventory markers; 0 plume)
    # -----------------------------------------------------------------------
    lust_ids_set = {x["alt_id"] for x in clean_lusts}
    clean_usts: list[dict[str, Any]] = []
    for r in hv["epa_ust_facilities"]:
        aid = canonical_alt_id(r.get("Facility_ID"))
        lat, lon = r.get("Latitude"), r.get("Longitude")
        if not in_valley_bounds(lat, lon):
            continue
        open_u = int(r.get("Open_USTs") or 0)
        closed_u = int(r.get("Closed_USTs") or 0)
        if open_u == 0 and closed_u == 0:
            continue
        has_lust = aid in lust_ids_set
        ust_rec: dict[str, Any] = {
            "id": f"ust_{aid}",
            "alt_id": aid,
            "name": sanitize_name(r.get("Name"), f"UST Facility {aid}"),
            "open_usts": open_u,
            "closed_usts": closed_u,
            "has_lust_record": has_lust,
            "status": str(r.get("Facility_Status") or ""),
            "start_year": 1988,
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "mf6_active": is_mf6_active(float(lat), float(lon)),
            "contaminants": ["benzene"],
            "emits_plume": False,
            "modeled_in": "inventory_only",
            "track": "estimated",
            "source_type": "ust_facility",
            "category": "ust",
        }
        if open_u > 0 and not has_lust:
            ust_rec["notes"] = (
                "Active registered UST with no confirmed WDEQ LUST release; "
                "plotted as inventory marker only (0 modeled plume)."
            )
        if aid in UST_OVERRIDES:
            ov = UST_OVERRIDES[aid]
            for k, v in ov.items():
                if k != "qa_note":
                    ust_rec[k] = round(float(v), 6) if k in ("lat", "lon") else v
            ust_rec["mf6_active"] = is_mf6_active(ust_rec["lat"], ust_rec["lon"])
            ust_rec["coord_source"] = "ust_geocode_override"
            qa_log["overrides_applied"].append({
                "id": ust_rec["id"],
                "alt_id": aid,
                "name": ust_rec["name"],
                "note": ov["qa_note"],
            })
        clean_usts.append(ust_rec)

    # -----------------------------------------------------------------------
    # 7. Sub-model & Historic Verified Anchors (+ toj_pre1978_sewer!)
    # -----------------------------------------------------------------------
    with open(ECOLI_STORY_JSON) as f:
        ecoli_story = json.load(f)
    wc = ecoli_story.get("wellfield_center", [-110.7449, 43.4815])
    wc_lon, wc_lat = (
        (float(wc[0]), float(wc[1])) if isinstance(wc, (list, tuple)) else (float(wc["lon"]), float(wc["lat"]))
    )

    verified_anchors: list[dict[str, Any]] = [
        {
            "id": "jac_afff_pfas",
            "name": "Jackson Hole Airport (JAC) AFFF PFAS Source",
            "status": "Remediated (Oct 2023 AFFF Elimination)",
            "lat": 43.6039,
            "lon": -110.7376,
            "mf6_active": True,
            "contaminants": ["pfas"],
            "start_year": 1979,
            "end_year": 2023.75,
            "date_resolved": "2023-10-01",
            "resolved_year": 2023,
            "legacy_plume_active": True,
            "active_years": "1979 – Oct 2023",
            "modeled_in": "gpu_pfas_3d",
            "source_agency": "JAC / WDEQ / EPA",
            "track": "verified",
            "source_type": "pfas_afff_source",
            "category": "pfas",
            "notes": "FAA Part 139 AFFF PFAS releases began 1979 (strictly zero 1915-1978); eliminated October 2023 (2023.75). Legacy groundwater PFAS plume remains active 2024-2036.",
        },
        {
            "id": "toj_wellfield_ecoli_2026",
            "name": "Town of Jackson Wellfield (PWSID WY5600213 E. coli Boil Advisory)",
            "status": "Resolved (Sep 26, 2026 — 44-hr Advisory Lifted)",
            "lat": wc_lat,
            "lon": wc_lon,
            "mf6_active": True,
            "contaminants": ["ecoli"],
            "start_year": 2026,
            "date_resolved": "2026-09-26",
            "resolved_year": 2026,
            "resolved_year_frac": 2026.737,
            "end_year": 2026,
            "modeled_in": "valley_rwpt",
            "source_agency": "Town of Jackson / EPA R8",
            "track": "verified",
            "source_type": "ecoli_event",
            "category": "ecoli_event",
        },
        {
            "id": "toj_pre1978_sewer",
            "name": "Town of Jackson Pre-1978 Municipal Sewer / Flat Creek Outfall",
            "status": "Resolved",
            "lat": 43.4715,
            "lon": -110.7795,
            "mf6_active": is_mf6_active(43.4715, -110.7795),
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "start_year": 1919,
            "closed_year": 1978,
            "resolved_year": 1978,
            "end_year": 1978,
            "date_resolved": "1978-01-01",
            "receiving_water": "Flat Creek (pre-1978 downtown outfall)",
            "modeled_in": "valley_rwpt",
            "source_agency": "EPA 1977 EIS / Town of Jackson",
            "track": "verified",
            "source_type": "wwtp",
            "category": "wwtp",
            "notes": (
                "Documented in 1977 EPA EIS: early downtown Jackson municipal sewer lines (1919) "
                "discharged primary/raw wastewater to Flat Creek until shut off in 1978 when South Park "
                "WWTP aerated lagoons (WY0021458) came online."
            ),
        },
        {
            "id": "wdeq_nov_6016_20_hoback_rv",
            "permit_no": "SWF1999-0114 · NOV 6016-20",
            "name": "Hoback RV Park — Commercial Septic & 2020–2021 NOV (10755 S Hwy 89)",
            "status": "Active — Commercial Septic (NOV 6016-20 Leachfield & Brine Upgraded 2021)",
            "lat": 43.3250,
            "lon": -110.7307,
            "mf6_active": is_mf6_active(43.3250, -110.7307),
            "contaminants": ["nitrate"],
            "modeled_in": "gpu_hoback_nitrate",
            "emits_plume": True,
            "load_tier": "high",
            "start_year": 1999,
            "end_year": 2036,
            "resolved_year": None,
            "source_agency": "WDEQ WQD / Teton County (SWF1999-0114 · NOV 6016-20)",
            "track": "verified",
            "source_type": "commercial_septic_nov",
            "category": "uic",
            "notes": (
                "WDEQ NOV Docket 6016-20: Feb–Apr 2020 surfacing effluent (1,681–2,106 gpd > 2,000 gpd "
                "UIC threshold) and unpermitted subsurface RO brine disposal. Permitted brine holding tank "
                "(20-232, Sept 2020), replacement leachfield (Dec 2020), old leachfield abandoned July 2, "
                "2021, Settlement Agreement Feb 25, 2022 funding Hoback Water & Sewer District organization."
            ),
        },
        {
            "id": "swf_2016_0034_hoback_market_septic",
            "permit_no": "SWF2016-0034",
            "name": "Hoback Market — Commercial Drainfield (10880 S Hwy 89)",
            "status": "Active — Commercial Septic (1,700 gpd SWF2016-0034)",
            "lat": 43.3224,
            "lon": -110.7305,
            "mf6_active": is_mf6_active(43.3224, -110.7305),
            "contaminants": ["nitrate"],
            "modeled_in": "gpu_hoback_nitrate",
            "emits_plume": True,
            "load_tier": "high",
            "start_year": 1998,
            "end_year": 2036,
            "resolved_year": None,
            "source_agency": "Teton County / WDEQ CSM (SWF1998-0077 · SWF2016-0034)",
            "track": "verified",
            "source_type": "commercial_septic",
            "category": "uic",
            "notes": (
                "Design capacity 1,700 gpd (2,000-gal tank SWF2016-0034; drainfield under paved parking "
                "lot; 2017–2020 avg 704–1,423 gpd). Historical drinking-water well reached 59.4 mg/L NO3-N "
                "(2004) before treatment. Distinct from Open LUST 0-001453."
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # 8. WSEO Wells Growth & Sewered-Mask Filtering (1915-2026, 112 years!)
    # -----------------------------------------------------------------------
    sewer_polys: dict[str, Polygon] = {}
    for sk, sv in SEWERED_POLYGONS.items():
        excl = sv.get("exclude_coords")
        if excl:
            holes = [excl] if isinstance(excl[0][0], (int, float)) else excl
            spoly = Polygon(sv["coords"], holes=holes)
        else:
            spoly = Polygon(sv["coords"])
        assert spoly.is_valid, f"Invalid sewered polygon geometry for {sk!r}!"
        sewer_polys[sk] = spoly
    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)

    total_wells_by_year = {str(y): 0 for y in range(1915, 2027)}
    dom_wells_by_year = {str(y): 0 for y in range(1915, 2027)}
    unsewered_dom_by_year = {str(y): 0 for y in range(1915, 2027)}
    unsewered_dom_wells: list[dict[str, Any]] = []
    sewered_dom_counts = Counter()

    for ft in wells_gj["features"]:
        props = ft["properties"]
        lon, lat = ft["geometry"]["coordinates"][:2]
        yr = parse_year(props.get("priority_date"), 2000) or 2000
        for y in range(max(1915, yr), 2027):
            total_wells_by_year[str(y)] += 1

        uses = str(props.get("uses") or "").upper()
        if "DOM" not in uses:
            continue
        if not in_valley_bounds(lat, lon):
            continue
        for y in range(max(1915, yr), 2027):
            dom_wells_by_year[str(y)] += 1

        pt = Point(lon, lat)
        sewer_zone = None
        sewer_eff_yr = None
        for sk, spoly in sewer_polys.items():
            if spoly.contains(pt):
                sewer_zone = sk
                sewer_eff_yr = SEWERED_POLYGONS[sk]["effective_year"]
                break

        # If well was drilled AFTER or AT the sewer district's effective year, it was always sewered
        if sewer_zone and yr >= sewer_eff_yr:
            sewered_dom_counts[f"{sewer_zone}_always_sewered"] += 1
            continue

        # Otherwise active as unsewered septic from yr until sewer_cutoff_year (or permanently if None)
        cutoff = sewer_eff_yr if sewer_zone else None
        unsewered_dom_wells.append({
            "lon": round(float(lon), 6),
            "lat": round(float(lat), 6),
            "year": yr,
            "depth_ft": float(props.get("total_depth_ft") or 80.0),
            "sewer_cutoff_year": cutoff,
            "sewer_zone": sewer_zone,
        })
        if sewer_zone:
            sewered_dom_counts[f"{sewer_zone}_pre_cutoff"] += 1

        y_end_active = min(2027, cutoff) if cutoff is not None else 2027
        for y in range(max(1915, yr), y_end_active):
            unsewered_dom_by_year[str(y)] += 1

    # Swap the DOM-well septic proxy for the mapped 2018 septic inventory where it has coverage
    legacy_unsewered_dom_wells = unsewered_dom_wells
    unsewered_dom_wells, septic_swap_stats = build_septic_inventory_records(
        wells_gj, sewer_polys, legacy_unsewered_dom_wells)
    unsewered_dom_by_year = {str(y): 0 for y in range(1915, 2027)}
    for r in unsewered_dom_wells:
        y_end_active = min(2027, r["sewer_cutoff_year"]) if r["sewer_cutoff_year"] is not None else 2027
        for y in range(max(1915, r["year"]), y_end_active):
            unsewered_dom_by_year[str(y)] += 1

    # Build historical schedules, settlements, landscape sources, and pre-submodel bridges
    census_block = build_census_and_deficit(dom_wells_by_year)
    historic_settlements = build_historic_unrecorded_settlements(is_mf6_active)
    historic_landscape_sources = build_historic_landscape_sources(is_mf6_active)
    early_fuel_era = build_early_fuel_era(is_mf6_active)
    pesticides_schedule = build_pesticides_schedule()
    ranching_schedule = build_ranching_irrigation_schedule()
    bridge_sources = build_pre_submodel_bridge_sources(unsewered_dom_wells, tr_wgs_utm)
    hoback_nitrate_sources = build_hoback_nitrate_sources(verified_anchors, clean_uics, is_mf6_active)

    # -----------------------------------------------------------------------
    # 9. Build data/verified_sources.geojson (128 features, ZERO PII!)
    # -----------------------------------------------------------------------
    features: list[dict[str, Any]] = []

    def add_point_feature(rec: dict[str, Any]) -> None:
        props = strip_pii_dict({k: v for k, v in rec.items() if k not in ("lat", "lon", "coords")})
        assert props.get("category") in VALID_UI_CATEGORIES, (
            f"Invalid category {props.get('category')!r} on feature {props.get('id') or props.get('alt_id')}"
        )
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [rec["lon"], rec["lat"]]},
            "properties": props,
        })

    for rec in verified_anchors:
        add_point_feature(rec)
    for rec in clean_lusts:
        add_point_feature(rec)
    for rec in clean_uics:
        add_point_feature(rec)
    for rec in clean_vrps:
        add_point_feature(rec)
    for rec in clean_wypdes:
        add_point_feature(rec)

    for gc in GOLF_COURSES:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": gc["center"]},
            "properties": {
                "id": gc["id"],
                "name": gc["name"],
                "opened_year": gc["opened_year"],
                "start_year": gc["start_year"],
                "acres_irrigated": gc["acres_irrigated"],
                "contaminants": ["nitrate", "pesticides"],
                "nitrate_modeled_in": gc["nitrate_modeled_in"],
                "pesticides_modeled_in": gc["pesticides_modeled_in"],
                "source_agency": "Teton County / USGS SIR 2013-5117",
                "track": "verified",
                "source_type": "golf_course",
                "category": "golf",
                "status": "Active",
            },
        })

    for rec in clean_usts:
        if rec["open_usts"] > 0 and not rec["has_lust_record"]:
            add_point_feature(rec)

    n_verified = sum(1 for ft in features if ft["properties"].get("track") == "verified")
    n_estimated = sum(1 for ft in features if ft["properties"].get("track") == "estimated")
    assert len(features) == 128, f"Expected 128 features in verified_sources.geojson, got {len(features)}"
    assert n_verified == 111 and n_estimated == 17, f"Expected 111 verified + 17 estimated, got {n_verified} + {n_estimated}"

    all_feature_ids = [ft["properties"].get("id") for ft in features]
    assert all(isinstance(fid, str) and bool(fid.strip()) for fid in all_feature_ids), (
        "Every feature in verified_sources.geojson must have a non-empty string 'id'!"
    )
    dup_feature_ids = sorted(fid for fid, cnt in Counter(all_feature_ids).items() if cnt > 1)
    assert not dup_feature_ids, f"Duplicate feature IDs in verified_sources.geojson: {dup_feature_ids}"

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "timeline_span": "1915-2026 (112 years) + 2027-2036 A/B",
            "description": "Cleaned & deduplicated Jackson Hole valley contaminant sources with 1915-2026 historical dates (Zero Personal PII).",
            "counts": {
                "verified_anchors": len(verified_anchors),
                "lust_open_in_valley": sum(1 for x in clean_lusts if x["status"] == "Open"),
                "lust_resolved_in_valley": sum(1 for x in clean_lusts if x["status"] == "Resolved"),
                "uic_clean_facilities": len(clean_uics),
                "vrp_sites": len(clean_vrps),
                "wypdes_facilities": len(clean_wypdes),
                "golf_courses": len(GOLF_COURSES),
                "ust_open_screening_non_lust": sum(1 for x in clean_usts if x["open_usts"] > 0 and not x["has_lust_record"]),
                "verified_track_features": n_verified,
                "estimated_track_features": n_estimated,
                "total_features": len(features),
            },
        },
        "features": features,
    }

    # -----------------------------------------------------------------------
    # 10. Strict Zero-PII Audit on serialized verified_sources.geojson!
    # -----------------------------------------------------------------------
    raw_txt = json.dumps(geojson)
    low_txt = raw_txt.lower()
    forbidden_substrings = [
        "betty parks", "james brown", "frederick w", "liesinger", "fleming residence",
        "petersen", "randy foster", "millward", "earl downs", "gwen hansen", "ian schroth",
        "\"owner\"", "\"owner_name\"", "\"applicant\"", "\"first_name\"", "\"last_name\"",
        "\"vol_email\"", "\"dbo_owners.name\"", "\"volunteer\"", "\"consultant\"",
        "\"mail_add\"", "\"cons_ph\"", "\"con_contac\"", "\"vol_ph\"",
    ]
    for bad in forbidden_substrings:
        assert bad not in low_txt, f"PII AUDIT FAILED: found forbidden token {bad!r} in verified_sources.geojson!"
    res_match = re.search(r"\b[a-z][a-z'\-]+\s+residence\b", low_txt)
    assert not res_match, f"PII AUDIT FAILED: found residential surname pattern {res_match.group(0)!r}!"
    for idx, ft in enumerate(features):
        nm_low = str(ft["properties"].get("name") or "").lower()
        if re.search(r"\b[a-z][a-z'\-]+\s+home\b", nm_low) and not re.search(
            r"\b(mobile|motor|nursing|group|foster|funeral|retirement|manufactured|country)\s+home\b|\bhome\s+(depot|park|ranch|owners|hoa)\b",
            nm_low,
        ):
            raise AssertionError(f"PII AUDIT FAILED: found personal home name {nm_low!r} in feature #{idx}!")
    qa_log["pii_audit_passed"] = True

    OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_GEOJSON, "w") as f:
        json.dump(geojson, f, separators=(",", ":"))

    # -----------------------------------------------------------------------
    # 11. Write /hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json
    # -----------------------------------------------------------------------
    # Verify exact zero-cliff continuity on bridge sources & strict zero rules
    assert all(pesticides_schedule["ag_mosquito_normalized_to_1968_peak"][str(y)] == 0.0 for y in range(1915, 1946))
    assert abs(
        pesticides_schedule["ag_mosquito_normalized_to_1968_peak"]["1972"]
        / pesticides_schedule["ag_mosquito_normalized_to_1968_peak"]["1971"]
        - 0.5
    ) < 1e-6
    assert len(total_wells_by_year) == 112
    assert total_wells_by_year["1949"] == 32
    assert total_wells_by_year["1959"] == 64
    assert total_wells_by_year["1979"] == 953
    assert total_wells_by_year["2026"] == 5847

    catalog = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeline_span": "1915-2026 (112 years) + 2027-2036 A/B",
        "start_year": 1915,
        "end_year": 2026,
        "projection_end_year": 2036,
        "sewered_polygons": SEWERED_POLYGONS,
        "golf_courses": GOLF_COURSES,
        "lusts": clean_lusts,
        "uics": clean_uics,
        "vrps": clean_vrps,
        "wypdes": clean_wypdes,
        "usts": clean_usts,
        "anchors": verified_anchors,
        "historic_unrecorded_settlements": historic_settlements,
        "historic_landscape_sources": historic_landscape_sources,
        "early_fuel_era": early_fuel_era,
        "pesticides_historical_schedule": pesticides_schedule,
        "ranching_irrigation_schedule": ranching_schedule,
        "bridge_sources": bridge_sources,
        "hoback_nitrate_sources": hoback_nitrate_sources,
        "census_teton_county": census_block,
        "unsewered_dom_wells": unsewered_dom_wells,
        "septic_inventory_swap": septic_swap_stats,
        "wseo_total_wells_by_year": total_wells_by_year,
        "wseo_dom_wells_by_year": dom_wells_by_year,
        "wseo_unsewered_dom_by_year": unsewered_dom_by_year,
        "sewered_dom_counts": dict(sewered_dom_counts),
        "key_historical_milestones": hist_research.get("key_historical_milestones", []),
        "harvest_qa": qa_log,
    }
    OUT_CATALOG.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CATALOG, "w") as f:
        json.dump(catalog, f)

    print("=== build_valley1915_sources.py COMPLETE ===")
    print(f"  verified_sources.geojson: {OUT_GEOJSON.stat().st_size:,} B | {len(features)} features ({n_verified} verified + {n_estimated} estimated) | PII audit PASSED")
    print(f"  sources_catalog_1915.json: {OUT_CATALOG.stat().st_size:,} B | 112 years (1915..2026)")
    print(f"  WSEO total wells: 1915={total_wells_by_year['1915']}, 1918={total_wells_by_year['1918']}, 1949={total_wells_by_year['1949']}, 1959={total_wells_by_year['1959']}, 1979={total_wells_by_year['1979']}, 2026={total_wells_by_year['2026']}")
    print(f"  LUSTs in valley: {geojson['metadata']['counts']['lust_open_in_valley']} Open, {geojson['metadata']['counts']['lust_resolved_in_valley']} Resolved")
    print(f"  UICs cleaned: {len(hv['wdeq_uic_class_v'])} raw -> {len(clean_uics)} unique facilities (excluded: {dict(excluded_sub_counts)})")
    print(f"  VRPs: {len(clean_vrps)} | WYPDES: {len(clean_wypdes)} | Golf courses: {len(GOLF_COURSES)} | Anchors: {len(verified_anchors)}")
    print(f"  Septic inventory swap: {json.dumps(septic_swap_stats)}")
    print(f"  Unsewered DOM wells (incl. pre-sewer cutoff): {len(unsewered_dom_wells)} | active 1996={unsewered_dom_by_year['1996']} | active 2026={unsewered_dom_by_year['2026']}")
    sp_s = bridge_sources["south_park_pre1990"]["sources"]
    print(
        f"  Bridge 1990 South Park (g N/d, src={bridge_sources['south_park_pre1990']['handoff_source']}): "
        f"WWTP={sp_s['wwtp_lagoons']['handoff_load_g_n_day']}, "
        f"Hwy89={sp_s['hwy89_septics']['handoff_load_g_n_day']}, "
        f"UnseweredDOM={sp_s['sp_unsewered_doms']['handoff_load_g_n_day']} "
        f"(n1990={sp_s['sp_unsewered_doms']['active_sp_dom_wells_1990']}, n2026={sp_s['sp_unsewered_doms']['active_sp_dom_wells_2026']}), "
        f"AgElk={sp_s['sp_ag_elk']['handoff_load_g_n_day']}"
    )
    fc_s = bridge_sources["fish_creek_pre1995"]["sources"]
    print(
        "  Bridge 1995 Fish Creek (g N/d): "
        f"TVWSD={fc_s['tvwsd_uic']['handoff_load_g_n_day']}, "
        f"APWSD={fc_s['apwsd_uic']['handoff_load_g_n_day']}, "
        f"Septics={fc_s['west_bank_septics']['handoff_load_g_n_day']}, "
        f"TetonPines={fc_s['teton_pines_golf']['handoff_load_g_n_day']}, "
        f"Lawns={fc_s['west_bank_lawns']['handoff_load_g_n_day']}, "
        f"Livestock={fc_s['livestock']['handoff_load_g_n_day']}"
    )


if __name__ == "__main__":
    main()
