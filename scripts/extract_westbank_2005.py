#!/home/dev/.venv/bin/python
"""Extract all structured datasets and QA overlays from the Wyoming SEO
West Bank Snake River Hydrology Study (May 24, 2005).

Input PDF:
    /hd2/data/powjh-water-map/inputs/Teton Co West Bank GW Study.pdf

Outputs written under /hd2/data/powjh-water-map/studies/west_bank_2005/:
    manifest.json
    datasets/monitoring_wells_master_appc_p65.{csv,json}
    datasets/gradient_and_summary_tables_p14_17_53.{csv,json}
    datasets/cross_sections_36charts_p24_48.{csv,json}
    datasets/streamflow_snowmelt_well_timeseries_p07_12_16_17.{csv,json}
    datasets/hourly_pumping_and_thiem_p18_21_49_51.{csv,json}
    datasets/appendix_d_hydrographs_49wells_p68_92.{csv,json}
    qa_overlays/qa_*.png

Privacy / hygiene:
    Zero WSEO owner or private citizen surnames; zero emojis.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from pypdf import PdfReader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from pdf_hydrograph_digitizer import (  # noqa: E402
    AxisSpec,
    SeriesSpec,
    detect_excel_plot_frames,
    detect_welldata_plot_boxes,
    digitize_welldata_hydrograph,
    extract_excel_vector_chart,
    extract_excel_vector_page,
    extract_xsec_markers,
    lookup_dtw_at_date,
    render_pdf_page_png,
    render_raster_qa_overlay,
    render_vector_qa_overlay,
)

PDF_PATH = Path("/hd2/data/powjh-water-map/inputs/Teton Co West Bank GW Study.pdf")
OUT_ROOT = Path("/hd2/data/powjh-water-map/studies/west_bank_2005")
DATA_DIR = OUT_ROOT / "datasets"
QA_DIR = OUT_ROOT / "qa_overlays"
RENDER_CACHE = Path("/hd2/cache/powjh-water-map/studies_research/westbank_300dpi_cache")

STUDY_ID = "west_bank_2005"

FORBIDDEN_SURNAMES = [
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
]


def assert_clean_text(text: str, context: str) -> None:
    low = text.lower()
    for name in FORBIDDEN_SURNAMES:
        if re.search(rf"\b{re.escape(name)}\b", low):
            raise AssertionError(f"Forbidden surname '{name}' detected in {context}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_dataset(
    slug: str,
    title: str,
    source_pages: list[int],
    extraction_method: str,
    units: dict[str, str],
    qa_metrics: dict[str, Any],
    records: list[dict[str, Any]],
    csv_columns: list[str],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / f"{slug}.csv"
    json_path = DATA_DIR / f"{slug}.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)

    meta: dict[str, Any] = {
        "study_id": STUDY_ID,
        "slug": slug,
        "title": title,
        "source_pages": source_pages,
        "extraction_method": extraction_method,
        "units": units,
        "pii_free": True,
        "qa_metrics": qa_metrics,
    }
    if extra_meta:
        meta.update(extra_meta)

    payload = {"meta": meta, "records": records}
    json_txt = json.dumps(payload, indent=2)
    assert_clean_text(json_txt, f"{slug}.json")
    json_path.write_text(json_txt, encoding="utf-8")
    assert_clean_text(csv_path.read_text(encoding="utf-8"), f"{slug}.csv")

    return {
        "slug": slug,
        "title": title,
        "source_pages": source_pages,
        "extraction_method": extraction_method,
        "csv_file": f"datasets/{slug}.csv",
        "json_file": f"datasets/{slug}.json",
        "row_count": len(records),
        "columns": csv_columns,
        "qa_metrics": qa_metrics,
    }


# ---------------------------------------------------------------------------
# Verified Appendix D 50-plot calibration table (pp. 68-92)
# (page, slot, well_id, y_top_ft, y_bot_ft, last_grid_year, qc_caption, is_clipped)
# ---------------------------------------------------------------------------

APPD_SPEC: list[tuple[int, str, str, float, float, int, str, bool]] = [
    (68, "top", "TCT-A1", 0.0, 15.0, 2004, "", False),
    (68, "bot", "TCT-A2", -5.0, 15.0, 2004, "Jul 1995 hand measurement suspected incorrect", False),
    (69, "top", "TCT-A3", 0.0, 15.0, 2004, "", False),
    (69, "bot", "TCT-A4", 0.0, 10.0, 2004, "", False),
    (70, "top", "TCT-A5", 0.0, 12.0, 2004, "Abnormal lows suspected from local groundwater withdrawals", False),
    (70, "bot", "TCT-A6", 0.0, 15.0, 2004, "", False),
    (71, "top", "TCT-A7", 0.0, 15.0, 2004, "2003 data suspect due to nearby construction", False),
    (71, "bot", "TCT-B1", 0.0, 20.0, 2004, "", False),
    (72, "top", "TCT-B2", 0.0, 20.0, 2004, "", False),
    (72, "bot", "TCT-B3", 0.0, 20.0, 2004, "", False),
    (73, "top", "TCT-B4", 0.0, 20.0, 2004, "", False),
    (73, "bot", "TCT-B5", 0.0, 15.0, 2004, "", False),
    (74, "top", "TCT-B6", 0.0, 15.0, 2004, "", False),
    (74, "bot", "TCT-B7", 0.0, 20.0, 2003, "Instrument removed by Aspen Pines staff; last gridline 2003.0", True),
    (75, "top", "TCT-B9", 0.0, 20.0, 2004, "Buried by landscaping; near Tucker Ranch Reservoirs 10159Res/10160Res", False),
    (75, "bot", "TCT-B10", 0.0, 20.0, 2004, "", False),
    (76, "top", "TCT-B11", 0.0, 15.0, 2004, "", False),
    (76, "bot", "TCT-B12", 0.0, 20.0, 2004, "Recorder malfunctioned 1996-1999", True),
    (77, "top", "TCT-C1", 0.0, 20.0, 2004, "", False),
    (77, "bot", "TCT-C2", 0.0, 20.0, 2004, "", False),
    (78, "top", "TCT-C3", -5.0, 20.0, 2004, "", False),
    (78, "bot", "TCT-C4", 0.0, 20.0, 2004, "Data clipped at top outside transducer range", True),
    (79, "top", "TCT-C5", -5.0, 20.0, 2004, "Data clipped at bottom outside transducer range", True),
    (79, "bot", "TCT-C6", 0.0, 20.0, 2004, "Data clipped at bottom outside transducer range", True),
    (80, "top", "TCT-C7", 0.0, 20.0, 2004, "", False),
    (80, "bot", "TCT-D1", 0.0, 20.0, 2004, "", False),
    (81, "top", "TCT-D2", -5.0, 20.0, 2004, "Data clipped at top outside transducer range", True),
    (81, "bot", "TCT-D3", 0.0, 40.0, 2004, "Data clipped at top; recorder lost data and was replaced", True),
    (82, "top", "TCT-D5", 0.0, 20.0, 2004, "", False),
    (82, "bot", "TCT-D6", 0.0, 20.0, 2004, "", False),
    (83, "top", "TCT-D7", 0.0, 20.0, 2004, "", False),
    (83, "bot", "TCT-E1", 0.0, 20.0, 2004, "", False),
    (84, "top", "TCT-E2", 0.0, 20.0, 2004, "Suspect data in 2001", False),
    (84, "bot", "TCT-R1", 0.0, 20.0, 2004, "", False),
    (85, "top", "TCT-R2", -5.0, 10.0, 2004, "", False),
    (85, "bot", "TC-1", 0.0, 15.0, 2004, "", False),
    (86, "top", "TC-2", 0.0, 15.0, 2004, "Suspect data in 1997; App. C Highest DTW marked '0.04?'", True),
    (86, "bot", "TC-3", 0.0, 20.0, 2004, "", False),
    (87, "top", "TC-4", 0.0, 15.0, 2004, "", False),
    (87, "bot", "TC-5", 0.0, 15.0, 2004, "", False),
    (88, "top", "TC-6", 0.0, 20.0, 2004, "", False),
    (88, "bot", "TC-7", 0.0, 15.0, 2004, "", False),
    (89, "top", "TC-8", 0.0, 15.0, 2004, "", False),
    (89, "bot", "TC-9", 0.0, 15.0, 2004, "", False),
    (90, "top", "TC-10", -5.0, 10.0, 2004, "", False),
    (90, "bot", "TC-11", 0.0, 20.0, 2004, "", False),
    (91, "top", "TC-11_DUP", 0.0, 20.0, 2004, "Duplicate plot of TC-11 (p. 90 bot); TC-12 omitted from report", True),
    (91, "bot", "TC-13", 0.0, 20.0, 2004, "", False),
    (92, "top", "TC-14", 0.0, 10.0, 2004, "", False),
    (92, "bot", "TC-15", -5.0, 20.0, 2004, "", False),
]


# ---------------------------------------------------------------------------
# 1. Appendix C Master Well Table (p. 65)
# ---------------------------------------------------------------------------


def extract_app_c_wells(reader: PdfReader) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    txt = reader.pages[64].extract_text() or ""
    utm_to_wgs = Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    appd_wells = {row[2] for row in APPD_SPEC if row[2] != "TC-11_DUP"}
    appd_notes = {row[2]: row[6] for row in APPD_SPEC if row[2] != "TC-11_DUP"}

    pattern = re.compile(
        r"^(TCT-[A-Z]\d+|TC-\d+)\s+(\d+)\s+([\d,]+)\s+([\d,]+)\s+([\d.]+)\s+([\d.]+)(?:\s+([-?\d.]+)\s+([-?\d.]+))?"
    )
    records: list[dict[str, Any]] = []
    for raw_line in txt.splitlines():
        line = raw_line.strip()
        m = pattern.match(line)
        if not m:
            continue
        well_id = m.group(1)
        permit_no = m.group(2)
        utm_n = float(m.group(3).replace(",", ""))
        utm_e = float(m.group(4).replace(",", ""))
        elev_ft = float(m.group(5))
        depth_ft = float(m.group(6))
        hi_raw = m.group(7)
        lo_raw = m.group(8)
        qc_parts: list[str] = []
        hi_val: float | None = None
        lo_val: float | None = None
        if hi_raw is not None:
            if "?" in hi_raw:
                qc_parts.append(f"App. C Highest DTW flagged '{hi_raw}'")
            hi_val = float(hi_raw.replace("?", ""))
        else:
            qc_parts.append("Highest/Lowest DTW blank in App. C (no continuous recorder)")
        if lo_raw is not None:
            lo_val = float(lo_raw.replace("?", ""))

        if well_id == "TC-12":
            qc_parts.append("Omitted from Appendix D (p. 91 top printed duplicate TC-11)")
        if appd_notes.get(well_id):
            qc_parts.append(appd_notes[well_id])

        lon, lat = utm_to_wgs.transform(utm_e, utm_n)
        rng = round(lo_val - hi_val, 3) if (hi_val is not None and lo_val is not None) else None

        records.append(
            {
                "well_id": well_id,
                "permit_no": permit_no,
                "utm_n_m": round(utm_n, 1),
                "utm_e_m": round(utm_e, 1),
                "lon": round(lon, 6),
                "lat": round(lat, 6),
                "surface_elev_ft": round(elev_ft, 2),
                "well_depth_ft": round(depth_ft, 2),
                "highest_dtw_ft": hi_val,
                "lowest_dtw_ft": lo_val,
                "seasonal_range_ft": rng,
                "in_app_d": well_id in appd_wells,
                "qc_notes": "; ".join(qc_parts),
            }
        )

    assert len(records) == 50, f"Expected 50 Appendix C wells, parsed {len(records)}"
    qa = {
        "method": "direct_pdf_text_parse_and_pyproj_utm12n",
        "well_count": len(records),
        "in_app_d_count": sum(1 for r in records if r["in_app_d"]),
        "utm_e_range_m": [min(r["utm_e_m"] for r in records), max(r["utm_e_m"] for r in records)],
        "utm_n_range_m": [min(r["utm_n_m"] for r in records), max(r["utm_n_m"] for r in records)],
        "peak_dtw_lt_5ft_count": sum(
            1 for r in records if r["highest_dtw_ft"] is not None and r["highest_dtw_ft"] < 5.0
        ),
        "peak_dtw_lt_4ft_count": sum(
            1 for r in records if r["highest_dtw_ft"] is not None and r["highest_dtw_ft"] < 4.0
        ),
    }
    entry = write_dataset(
        slug="monitoring_wells_master_appc_p65",
        title="Appendix C Master Table of 50 Teton County West Bank Monitoring Wells (1994-2004)",
        source_pages=[65],
        extraction_method="structured_table_georef",
        units={
            "utm_n_m": "m (EPSG:26912 NAD83 UTM Zone 12N)",
            "utm_e_m": "m (EPSG:26912 NAD83 UTM Zone 12N)",
            "lon": "degrees East (EPSG:4326)",
            "lat": "degrees North (EPSG:4326)",
            "surface_elev_ft": "ft (study datum / NGVD29-surveyed)",
            "well_depth_ft": "ft below land surface",
            "highest_dtw_ft": "ft below land surface (minimum DTW)",
            "lowest_dtw_ft": "ft below land surface (maximum DTW)",
            "seasonal_range_ft": "ft (lowest_dtw_ft - highest_dtw_ft)",
        },
        qa_metrics=qa,
        records=records,
        csv_columns=[
            "well_id",
            "permit_no",
            "utm_n_m",
            "utm_e_m",
            "lon",
            "lat",
            "surface_elev_ft",
            "well_depth_ft",
            "highest_dtw_ft",
            "lowest_dtw_ft",
            "seasonal_range_ft",
            "in_app_d",
            "qc_notes",
        ],
    )
    return records, entry


# ---------------------------------------------------------------------------
# 2. Gradient, Snapshot Dates, and Transect Summary Tables (pp. 14, 17, 53)
# ---------------------------------------------------------------------------


def extract_summary_tables() -> dict[str, Any]:
    records: list[dict[str, Any]] = []

    # p. 14 Hydraulic Gradient Table (ft per 1,000 ft)
    p14_rows = [
        ("C2 to B4", "TCT-C2", "TCT-B4", 4.44, 4.69, 4.67, 4.69, 4.58, 4.78, 4.56),
        ("B4 to A2", "TCT-B4", "TCT-A2", 3.75, 3.78, 3.52, 3.68, 3.50, 3.60, 3.48),
        ("C2 to A2", "TCT-C2", "TCT-A2", 4.13, 4.28, 4.15, 4.24, 4.09, 4.25, 4.07),
    ]
    dates_p14 = ["1998-06-05", "1998-11-17", "1999-07-21", "1999-12-15", "2002-06-24", "2002-11-27"]
    for label, w_from, w_to, topo, *vals in p14_rows:
        records.append(
            {
                "table_id": "p14_hydraulic_gradient",
                "source_page": 14,
                "entity": label,
                "well_from": w_from,
                "well_to": w_to,
                "metric": "topographic_gradient_ft_per_1000ft",
                "date": "static",
                "value_num": topo,
                "value_text": f"{topo:.2f}",
                "notes": "Calculated from surveyed well surface elevations",
            }
        )
        for d_iso, v in zip(dates_p14, vals):
            records.append(
                {
                    "table_id": "p14_hydraulic_gradient",
                    "source_page": 14,
                    "entity": label,
                    "well_from": w_from,
                    "well_to": w_to,
                    "metric": "hydraulic_gradient_ft_per_1000ft",
                    "date": d_iso,
                    "value_num": v,
                    "value_text": f"{v:.2f}",
                    "notes": "Contemporaneous cross-section snapshot gradient",
                }
            )

    # Additional text-cited hydraulic gradients (pp. 36, 37, 44, 45, 48)
    cited_grads = [
        (36, "A1 to TC-1", "TCT-A1", "TC-1", "hydraulic_gradient_range_summer_ft_per_1000ft", "1998-2002", 4.85, "4.4-5.3", "Early summer SSW gradient"),
        (36, "A1 to TC-1", "TCT-A1", "TC-1", "hydraulic_gradient_range_fall_ft_per_1000ft", "1998-2002", 3.90, "3.5-4.3", "Late fall SSW gradient"),
        (36, "A4 to A5", "TCT-A4", "TCT-A5", "hydraulic_gradient_range_ft_per_1000ft", "1998-2002", 9.50, "7.7-11.3", "Steep local Wilson gradient near Fish Creek (low-K alluvium/landslide)"),
        (37, "A4 to TC-4", "TCT-A4", "TC-4", "hydraulic_gradient_range_ft_per_1000ft", "1998-2002", 3.625, "3.53-3.72", "Wilson North-South gradient"),
        (44, "B5 to B11", "TCT-B5", "TCT-B11", "hydraulic_gradient_mean_summer_ft_per_1000ft", "1998-2002", 3.49, "3.49", "Hwy 390 early summer mean"),
        (44, "B5 to B11", "TCT-B5", "TCT-B11", "hydraulic_gradient_mean_fall_ft_per_1000ft", "1998-2002", 3.25, "3.25", "Hwy 390 late fall mean"),
        (44, "B11 to A7", "TCT-B11", "TCT-A7", "hydraulic_gradient_mean_summer_ft_per_1000ft", "1998-2002", 3.98, "3.98", "Hwy 390 early summer mean"),
        (44, "B11 to A7", "TCT-B11", "TCT-A7", "hydraulic_gradient_mean_fall_ft_per_1000ft", "1998-2002", 3.85, "3.85", "Hwy 390 late fall mean"),
        (45, "B10 to A2", "TCT-B10", "TCT-A2", "hydraulic_gradient_mean_summer_ft_per_1000ft", "1998-2002", 3.70, "3.7", "Parallel to Snake River uniform gradient"),
        (45, "B10 to A2", "TCT-B10", "TCT-A2", "hydraulic_gradient_mean_fall_ft_per_1000ft", "1998-2002", 3.60, "3.6", "Parallel to Snake River uniform gradient"),
        (48, "B9 to B10", "TCT-B9", "TCT-B10", "hydraulic_gradient_range_ft_per_1000ft", "1998-2002", 2.35, "1.4-3.3", "Flattened by Tucker Ranch Reservoir drain at TCT-B9"),
    ]
    for pg, ent, wf, wt, met, dstr, vnum, vtxt, note in cited_grads:
        records.append(
            {
                "table_id": "text_cited_gradients",
                "source_page": pg,
                "entity": ent,
                "well_from": wf,
                "well_to": wt,
                "metric": met,
                "date": dstr,
                "value_num": vnum,
                "value_text": vtxt,
                "notes": note,
            }
        )

    # p. 17 Snapshot Dates & Times Table
    p17_snaps = [
        ("1998_early_summer", "1998-06-05", "6/5/98 1300", "6/4/98 0940", "6/5/98 1300", "6/2/98 (hand)"),
        ("1998_late_fall", "1998-11-17", "11/17/98 1040", "11/16/98 1450", "11/17/98 1100", "11/17/98 (hand)"),
        ("1999_early_summer", "1999-07-21", "7/21/99 0855", "7/22/99 0815 (printed 7/22/98 typo)", "7/21/99 0900", "7/14/99 (hand)"),
        ("1999_late_fall", "1999-12-15", "12/15/99 1100", "11/30/99 0845", "12/15/99 1100", "12/7/99 (hand)"),
        ("2002_early_summer", "2002-06-24", "6/24/02 1600", "6/26/02 1345", "6/24/02 1600", "6/17/02 (hand)"),
        ("2002_late_fall", "2002-11-27", "11/27/02 1040", "11/26/02 1425", "11/27/02 1100", "11/19/02 (hand)"),
    ]
    for snap_id, d_iso, snake_t, fish_t, well_t, b7_t in p17_snaps:
        records.append(
            {
                "table_id": "p17_snapshot_timestamps",
                "source_page": 17,
                "entity": snap_id,
                "well_from": "",
                "well_to": "",
                "metric": "snapshot_timestamps",
                "date": d_iso,
                "value_num": "",
                "value_text": f"Snake@Moose={snake_t}; Fish@Wilson={fish_t}; Wells={well_t}; TCT-B7={b7_t}",
                "notes": "Contemporaneous cross-section snapshot timing",
            }
        )

    # p. 53 Summary Depths to Water Table (5 cross-sections)
    p53_rows = [
        ("Village Flats", "5 of 6 wells < 4 ft", "8 to 13 ft", 13.0, "Up to 13 ft", "TCT-C2 in summer; TCT-C5 in fall"),
        ("Phillips Creek", "2 of 6 wells < 4 ft", "6 to 13 ft", 6.0, "Up to 6 ft", "TCT-B9 anti-mound"),
        ("Highway 390", "5 of 6 < 4 ft", "6 to 10 ft", 6.0, "Up to 6 ft", "Doubtful TCT-B11"),
        ("Wilson to Snake", "4 of 7 < 4 ft", "3 to 8 ft", 5.0, "Up to 5 ft", "No"),
        ("Wilson North-South", "5 of 5 < 4 ft", "3 to 6 ft", 3.0, "Up to 3 ft", "TCT-A4? Roots in TCT-A6"),
    ]
    for line_name, es, lf, rng_num, rng_txt, mound in p53_rows:
        records.append(
            {
                "table_id": "p53_transect_dtw_summary",
                "source_page": 53,
                "entity": line_name,
                "well_from": "",
                "well_to": "",
                "metric": "transect_dtw_summary",
                "date": "1998-2002",
                "value_num": rng_num,
                "value_text": f"EarlySummer={es}; LateFall={lf}; Range={rng_txt}; Mounding={mound}",
                "notes": "Report Conclusions Table p. 53",
            }
        )

    return write_dataset(
        slug="gradient_and_summary_tables_p14_17_53",
        title="Hydraulic Gradient Table (p. 14), Cross-Section Snapshot Timestamps (p. 17), and Transect DTW Summary (p. 53)",
        source_pages=[14, 17, 36, 37, 44, 45, 48, 53],
        extraction_method="structured_table_georef",
        units={"hydraulic_gradient": "ft per 1,000 ft", "seasonal_range": "ft"},
        qa_metrics={
            "method": "direct_pdf_text_verification",
            "p14_gradient_rows": 21,
            "p17_snapshot_rows": 6,
            "p53_transect_rows": 5,
            "cited_gradient_rows": 11,
        },
        records=records,
        csv_columns=[
            "table_id",
            "source_page",
            "entity",
            "well_from",
            "well_to",
            "metric",
            "date",
            "value_num",
            "value_text",
            "notes",
        ],
    )


# ---------------------------------------------------------------------------
# 3. All 36 Cross-Section Vector Charts (pp. 24-48)
# ---------------------------------------------------------------------------

XSEC_SPECS: list[dict[str, Any]] = [
    # Village Flats (Easting 512000..516500; Elev 6230..6274; DTW -24..20 inv)
    {"transect": "village_flats", "year": 1998, "mode": "elevation", "page": 24, "fi": 0, "x": (512000, 516500, False), "y": (6230, 6274, False), "x_coord": "utm_e_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "village_flats", "year": 1998, "mode": "dtw", "page": 25, "fi": 0, "x": (512000, 516500, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "village_flats", "year": 1999, "mode": "elevation", "page": 25, "fi": 1, "x": (512000, 516500, False), "y": (6230, 6274, False), "x_coord": "utm_e_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "village_flats", "year": 1999, "mode": "dtw", "page": 26, "fi": 0, "x": (512000, 516500, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "village_flats", "year": 2002, "mode": "elevation", "page": 26, "fi": 1, "x": (512000, 516500, False), "y": (6230, 6274, False), "x_coord": "utm_e_m", "dates": ("2002-06-24", "2002-11-27")},
    {"transect": "village_flats", "year": 2002, "mode": "dtw", "page": 27, "fi": 0, "x": (512000, 516500, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("2002-06-24", "2002-11-27")},
    # Phillips Creek (Easting 511000..515500; Elev 6172..6216; DTW -24..20 inv)
    {"transect": "phillips_creek", "year": 1998, "mode": "elevation", "page": 29, "fi": 0, "x": (511000, 515500, False), "y": (6172, 6216, False), "x_coord": "utm_e_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "phillips_creek", "year": 1998, "mode": "dtw", "page": 29, "fi": 1, "x": (511000, 515500, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "phillips_creek", "year": 1999, "mode": "elevation", "page": 30, "fi": 0, "x": (511000, 515500, False), "y": (6172, 6216, False), "x_coord": "utm_e_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "phillips_creek", "year": 1999, "mode": "dtw", "page": 30, "fi": 1, "x": (511000, 515500, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "phillips_creek", "year": 2002, "mode": "elevation", "page": 31, "fi": 0, "x": (511000, 515500, False), "y": (6172, 6216, False), "x_coord": "utm_e_m", "dates": ("2002-06-24", "2002-11-27")},
    {"transect": "phillips_creek", "year": 2002, "mode": "dtw", "page": 31, "fi": 1, "x": (511000, 515500, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("2002-06-24", "2002-11-27")},
    # Wilson to Snake River (Easting 509500..514000; Elev 6118..6162; DTW -24..20 inv)
    {"transect": "wilson_to_snake", "year": 1998, "mode": "elevation", "page": 33, "fi": 0, "x": (509500, 514000, False), "y": (6118, 6162, False), "x_coord": "utm_e_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "wilson_to_snake", "year": 1998, "mode": "dtw", "page": 34, "fi": 0, "x": (509500, 514000, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "wilson_to_snake", "year": 1999, "mode": "elevation", "page": 34, "fi": 1, "x": (509500, 514000, False), "y": (6118, 6162, False), "x_coord": "utm_e_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "wilson_to_snake", "year": 1999, "mode": "dtw", "page": 35, "fi": 0, "x": (509500, 514000, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "wilson_to_snake", "year": 2002, "mode": "elevation", "page": 35, "fi": 1, "x": (509500, 514000, False), "y": (6118, 6162, False), "x_coord": "utm_e_m", "dates": ("2002-06-24", "2002-11-27")},
    {"transect": "wilson_to_snake", "year": 2002, "mode": "dtw", "page": 36, "fi": 0, "x": (509500, 514000, False), "y": (-24, 20, True), "x_coord": "utm_e_m", "dates": ("2002-06-24", "2002-11-27")},
    # Wilson North-South (Northing 4813500..4818000; Elev 6108..6152; DTW -12..32 inv)
    {"transect": "wilson_ns", "year": 1998, "mode": "elevation", "page": 38, "fi": 0, "x": (4813500, 4818000, False), "y": (6108, 6152, False), "x_coord": "utm_n_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "wilson_ns", "year": 1998, "mode": "dtw", "page": 38, "fi": 1, "x": (4813500, 4818000, False), "y": (-12, 32, True), "x_coord": "utm_n_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "wilson_ns", "year": 1999, "mode": "elevation", "page": 39, "fi": 0, "x": (4813500, 4818000, False), "y": (6108, 6152, False), "x_coord": "utm_n_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "wilson_ns", "year": 1999, "mode": "dtw", "page": 39, "fi": 1, "x": (4813500, 4818000, False), "y": (-12, 32, True), "x_coord": "utm_n_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "wilson_ns", "year": 2002, "mode": "elevation", "page": 40, "fi": 0, "x": (4813500, 4818000, False), "y": (6108, 6152, False), "x_coord": "utm_n_m", "dates": ("2002-06-24", "2002-11-27")},
    {"transect": "wilson_ns", "year": 2002, "mode": "dtw", "page": 40, "fi": 1, "x": (4813500, 4818000, False), "y": (-12, 32, True), "x_coord": "utm_n_m", "dates": ("2002-06-24", "2002-11-27")},
    # Highway 390 (Northing 4816300..4821300; Elev 6148..6216; DTW -24..20 inv)
    {"transect": "highway_390", "year": 1998, "mode": "elevation", "page": 41, "fi": 0, "x": (4816300, 4821300, False), "y": (6148, 6216, False), "x_coord": "utm_n_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "highway_390", "year": 1998, "mode": "dtw", "page": 42, "fi": 0, "x": (4816300, 4821300, False), "y": (-24, 20, True), "x_coord": "utm_n_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "highway_390", "year": 1999, "mode": "elevation", "page": 42, "fi": 1, "x": (4816300, 4821300, False), "y": (6148, 6216, False), "x_coord": "utm_n_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "highway_390", "year": 1999, "mode": "dtw", "page": 43, "fi": 0, "x": (4816300, 4821300, False), "y": (-24, 20, True), "x_coord": "utm_n_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "highway_390", "year": 2002, "mode": "elevation", "page": 43, "fi": 1, "x": (4816300, 4821300, False), "y": (6148, 6216, False), "x_coord": "utm_n_m", "dates": ("2002-06-24", "2002-11-27")},
    {"transect": "highway_390", "year": 2002, "mode": "dtw", "page": 44, "fi": 0, "x": (4816300, 4821300, False), "y": (-24, 20, True), "x_coord": "utm_n_m", "dates": ("2002-06-24", "2002-11-27")},
    # Parallel to Snake River (Dist from TCT-B9 4000..-500 reversed -> min=-500, max=4000, inverted=True; Elev 6144..6204; DTW -24..20 inv)
    {"transect": "parallel_to_snake", "year": 1998, "mode": "elevation", "page": 45, "fi": 0, "x": (-500, 4000, True), "y": (6144, 6204, False), "x_coord": "dist_from_b9_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "parallel_to_snake", "year": 1998, "mode": "dtw", "page": 46, "fi": 0, "x": (-500, 4000, True), "y": (-24, 20, True), "x_coord": "dist_from_b9_m", "dates": ("1998-06-05", "1998-11-17")},
    {"transect": "parallel_to_snake", "year": 1999, "mode": "elevation", "page": 46, "fi": 1, "x": (-500, 4000, True), "y": (6144, 6204, False), "x_coord": "dist_from_b9_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "parallel_to_snake", "year": 1999, "mode": "dtw", "page": 47, "fi": 0, "x": (-500, 4000, True), "y": (-24, 20, True), "x_coord": "dist_from_b9_m", "dates": ("1999-07-21", "1999-12-15")},
    {"transect": "parallel_to_snake", "year": 2002, "mode": "elevation", "page": 47, "fi": 1, "x": (-500, 4000, True), "y": (6144, 6204, False), "x_coord": "dist_from_b9_m", "dates": ("2002-06-24", "2002-11-27")},
    {"transect": "parallel_to_snake", "year": 2002, "mode": "dtw", "page": 48, "fi": 0, "x": (-500, 4000, True), "y": (-24, 20, True), "x_coord": "dist_from_b9_m", "dates": ("2002-06-24", "2002-11-27")},
]


def _build_transect_station_map(wells: list[dict[str, Any]]) -> dict[str, list[tuple[str, float]]]:
    wmap = {w["well_id"]: w for w in wells}
    b9 = wmap["TCT-B9"]

    def dist_b9(wid: str) -> float:
        w = wmap[wid]
        return math.hypot(w["utm_e_m"] - b9["utm_e_m"], w["utm_n_m"] - b9["utm_n_m"])

    return {
        "village_flats": [
            ("Fish Creek", 512274.0),
            ("TCT-C6", wmap["TCT-C6"]["utm_e_m"]),
            ("TCT-C5", wmap["TCT-C5"]["utm_e_m"]),
            ("TCT-C4", wmap["TCT-C4"]["utm_e_m"]),
            ("TCT-C3", wmap["TCT-C3"]["utm_e_m"]),
            ("TCT-C2", wmap["TCT-C2"]["utm_e_m"]),
            ("TCT-C1", wmap["TCT-C1"]["utm_e_m"]),
            ("Snake River", 516310.0),
        ],
        "phillips_creek": [
            ("Fish Creek", 511712.0),
            ("TCT-B7", wmap["TCT-B7"]["utm_e_m"]),
            ("TCT-B6", wmap["TCT-B6"]["utm_e_m"]),
            ("TCT-B5", wmap["TCT-B5"]["utm_e_m"]),
            ("TCT-B4", wmap["TCT-B4"]["utm_e_m"]),
            ("TCT-B9", wmap["TCT-B9"]["utm_e_m"]),
            ("TCT-B1", wmap["TCT-B1"]["utm_e_m"]),
            ("Snake River", 514304.0),
            ("TCT-B12", wmap["TCT-B12"]["utm_e_m"]),
        ],
        "wilson_to_snake": [
            ("TC-2", wmap["TC-2"]["utm_e_m"]),
            ("Fish Creek", 510356.0),
            ("TCT-A5", wmap["TCT-A5"]["utm_e_m"]),
            ("TCT-A4", wmap["TCT-A4"]["utm_e_m"]),
            ("TCT-A3", wmap["TCT-A3"]["utm_e_m"]),
            ("TCT-A2", wmap["TCT-A2"]["utm_e_m"]),
            ("TC-1", wmap["TC-1"]["utm_e_m"]),
            ("TCT-A1", wmap["TCT-A1"]["utm_e_m"]),
            ("Snake River", 512947.0),
            ("TC-11", wmap["TC-11"]["utm_e_m"]),
        ],
        "wilson_ns": [
            ("TC-4", wmap["TC-4"]["utm_n_m"]),
            ("TCT-E2", wmap["TCT-E2"]["utm_n_m"]),
            ("TCT-A5", wmap["TCT-A5"]["utm_n_m"]),
            ("TCT-A4", wmap["TCT-A4"]["utm_n_m"]),
            ("TCT-A6", wmap["TCT-A6"]["utm_n_m"]),
        ],
        "highway_390": [
            ("TCT-A1", wmap["TCT-A1"]["utm_n_m"]),
            ("TCT-A7", wmap["TCT-A7"]["utm_n_m"]),
            ("TCT-B11", wmap["TCT-B11"]["utm_n_m"]),
            ("TCT-B5", wmap["TCT-B5"]["utm_n_m"]),
            ("TCT-B6", wmap["TCT-B6"]["utm_n_m"]),
            ("TCT-R2", wmap["TCT-R2"]["utm_n_m"]),
        ],
        "parallel_to_snake": [
            ("TCT-A2", dist_b9("TCT-A2")),
            ("TCT-B11", dist_b9("TCT-B11")),
            ("TCT-B10", dist_b9("TCT-B10")),
            ("TCT-B9", 0.0),
        ],
    }


def _match_station(x_val: float, candidates: list[tuple[str, float]]) -> str:
    best_name, best_dist = min(
        ((name, abs(x_val - cx)) for name, cx in candidates), key=lambda t: t[1]
    )
    if best_dist <= 260.0:
        return best_name
    return f"STA_{int(round(x_val))}"


def extract_cross_sections(
    reader: PdfReader, wells: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    station_map = _build_transect_station_map(wells)
    page_cache: dict[int, tuple[tuple[float, float], list[Any], list[tuple[float, float, float, float]]]] = {}

    records: list[dict[str, Any]] = []
    # For consistency check: (transect, year, station_id, series) -> {"elevation": val, "dtw": val, "surface": val}
    check_map: dict[tuple[str, int, str], dict[str, float]] = {}

    qa_targets = {
        (24, 0): ("qa_xsec_p24_village_flats_1998.png", "QA Overlay: Village Flats Elevation Cross Section (1998, p. 24)"),
        (33, 0): ("qa_xsec_p33_wilson_snake_1998.png", "QA Overlay: Wilson to Snake River Elevation Cross Section (1998, p. 33)"),
        (45, 0): ("qa_xsec_p45_parallel_snake_1998.png", "QA Overlay: Parallel to Snake River Elevation Cross Section (1998, p. 45)"),
    }

    for spec in XSEC_SPECS:
        pno = spec["page"]
        if pno not in page_cache:
            ps, prims = extract_excel_vector_page(reader, pno)
            frames = detect_excel_plot_frames(prims)
            page_cache[pno] = (ps, prims, frames)
        ps, prims, frames = page_cache[pno]
        frame = frames[spec["fi"]]
        x_ax = AxisSpec(spec["x"][0], spec["x"][1], inverted=spec["x"][2])
        y_ax = AxisSpec(spec["y"][0], spec["y"][1], inverted=spec["y"][2])
        markers = extract_xsec_markers(prims, frame, x_ax, y_ax)

        cands = station_map[spec["transect"]]
        es_date, lf_date = spec["dates"]

        for series_key, pts in markers.items():
            snap_date = (
                es_date
                if series_key == "early_summer"
                else lf_date
                if series_key == "late_fall"
                else "static"
            )
            for pt in pts:
                sta = _match_station(pt["x_val"], cands)
                records.append(
                    {
                        "transect": spec["transect"],
                        "year": spec["year"],
                        "chart_mode": spec["mode"],
                        "source_page": pno,
                        "station_id": sta,
                        "is_stream": sta in ("Fish Creek", "Snake River"),
                        "series": series_key,
                        "snapshot_date": snap_date,
                        "x_coord_type": spec["x_coord"],
                        "x_val": round(pt["x_val"], 2),
                        "y_val_ft": round(pt["y_val"], 3),
                        "x_pdf": pt["x_pdf"],
                        "y_pdf": pt["y_pdf"],
                    }
                )
                ck = (spec["transect"], spec["year"], sta)
                slot = check_map.setdefault(ck, {})
                if spec["mode"] == "elevation":
                    slot[f"elev_{series_key}"] = pt["y_val"]
                else:
                    slot[f"dtw_{series_key}"] = pt["y_val"]

        if (pno, spec["fi"]) in qa_targets:
            fname, qtitle = qa_targets[(pno, spec["fi"])]
            counts = ", ".join(f"{k}={len(v)}" for k, v in markers.items() if v)
            render_vector_qa_overlay(
                PDF_PATH,
                pno,
                ps[1],
                frame,
                markers,
                QA_DIR / fname,
                title=qtitle,
                caption=f"Vector marker centroid extraction | frame={tuple(round(v, 2) for v in frame)} | {counts}",
                dpi=200,
                cache_dir=RENDER_CACHE,
            )

    # Verify internal consistency: Surface_Elev - Water_Elev == DTW
    diffs: list[float] = []
    for (tr, yr, sta), d in check_map.items():
        if "elev_surface_elevation" not in d:
            continue
        surf = d["elev_surface_elevation"]
        for ser in ("early_summer", "late_fall"):
            if f"elev_{ser}" in d and f"dtw_{ser}" in d:
                calc_dtw = surf - d[f"elev_{ser}"]
                diffs.append(abs(calc_dtw - d[f"dtw_{ser}"]))

    max_diff = round(max(diffs), 4) if diffs else None
    med_diff = round(float(np.median(diffs)), 4) if diffs else None
    # Verify surface elevations match App C table
    w_elev = {w["well_id"]: w["surface_elev_ft"] for w in wells}
    surf_errs = [
        abs(r["y_val_ft"] - w_elev[r["station_id"]])
        for r in records
        if r["chart_mode"] == "elevation"
        and r["series"] == "surface_elevation"
        and r["station_id"] in w_elev
    ]

    qa = {
        "method": "excel_scn_vector_marker_centroids",
        "charts_extracted": len(XSEC_SPECS),
        "transect_count": 6,
        "years": [1998, 1999, 2002],
        "modes": ["elevation", "dtw"],
        "elev_minus_wt_vs_dtw_pairs": len(diffs),
        "elev_minus_wt_vs_dtw_med_err_ft": med_diff,
        "elev_minus_wt_vs_dtw_max_err_ft": max_diff,
        "surface_vs_appc_med_err_ft": round(float(np.median(surf_errs)), 4) if surf_errs else None,
        "surface_vs_appc_max_err_ft": round(max(surf_errs), 4) if surf_errs else None,
        "qa_overlays": [
            "qa_overlays/qa_xsec_p24_village_flats_1998.png",
            "qa_overlays/qa_xsec_p33_wilson_snake_1998.png",
            "qa_overlays/qa_xsec_p45_parallel_snake_1998.png",
        ],
    }

    entry = write_dataset(
        slug="cross_sections_36charts_p24_48",
        title="All 36 West Bank Cross-Section Charts (6 Transects x 3 Years x Elevation & DTW, pp. 24-48)",
        source_pages=sorted({s["page"] for s in XSEC_SPECS}),
        extraction_method="pdf_excel_scn_vector",
        units={
            "x_val": "m (UTM Easting, UTM Northing, or distance from TCT-B9)",
            "y_val_ft": "ft (water/surface elevation ft or depth to water ft)",
        },
        qa_metrics=qa,
        records=records,
        csv_columns=[
            "transect",
            "year",
            "chart_mode",
            "source_page",
            "station_id",
            "is_stream",
            "series",
            "snapshot_date",
            "x_coord_type",
            "x_val",
            "y_val_ft",
            "x_pdf",
            "y_pdf",
        ],
    )
    entry["qa_overlay_file"] = "qa_overlays/qa_xsec_p24_village_flats_1998.png"
    return records, entry


# ---------------------------------------------------------------------------
# 4. Main-Body Daily Streamflow, Snowmelt, Well & Gage Time Series (pp. 7-12, 16-17)
# ---------------------------------------------------------------------------


def _day_to_iso(year: int, day_offset: float) -> str:
    d = dt.date(year, 1, 1) + dt.timedelta(days=int(round(day_offset)))
    return d.isoformat()


def extract_daily_timeseries(reader: PdfReader) -> dict[str, Any]:
    # Each spec defines (chart_id, page, fi, year_or_base_date, x_span_days, y_left, y_right, series_specs, units_map, qa_png)
    # Note: Excel category X axis for 365 daily points 1/1..12/31 maps index 0..364 across frame width
    specs: list[dict[str, Any]] = [
        {
            "chart_id": "p07_teton_vs_laramie_1998",
            "page": 7,
            "fi": 0,
            "base_date": dt.date(1998, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(0.0, 9.0, inverted=True),
            "y_right": None,
            "series": [
                SeriesSpec("TCT-A2", "dashed_fill", rgb=(1.0, 0.0, 0.0), y_axis_name="left"),
                SeriesSpec("Laramie Co. No. 8", "polyline", rgb=(0.2, 0.604, 0.396), min_lw=0.8, y_axis_name="left"),
                SeriesSpec("King No. 3 (Laramie Co.)", "dashed_fill", rgb=(0.2, 0.396, 1.0), y_axis_name="left"),
            ],
            "units": {"TCT-A2": "ft_below_min", "Laramie Co. No. 8": "ft_below_min", "King No. 3 (Laramie Co.)": "ft_below_min"},
        },
        {
            "chart_id": "p08_top_fish_granite_snake_2002",
            "page": 8,
            "fi": 0,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(1.0, 1000.0, inverted=False, log10=True),
            "y_right": AxisSpec(10.0, 10000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("Fish @ Wilson", "polyline", rgb=(0.0, 0.502, 0.502), min_lw=0.6, y_axis_name="left"),
                SeriesSpec("Granite @ Moose", "polyline", rgb=(0.502, 0.0, 0.502), min_lw=0.6, y_axis_name="left"),
                SeriesSpec("Snake @ Moose", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.6, y_axis_name="right"),
            ],
            "units": {"Fish @ Wilson": "cfs", "Granite @ Moose": "cfs", "Snake @ Moose": "cfs"},
        },
        {
            "chart_id": "p08_bot_tongue_snake_2002",
            "page": 8,
            "fi": 1,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(10.0, 1000.0, inverted=False, log10=True),
            "y_right": AxisSpec(10.0, 10000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("Tongue @ Dayton", "polyline", rgb=(0.604, 0.2, 0.396), min_lw=0.6, y_axis_name="left"),
                SeriesSpec("Snake @ Moose", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.6, y_axis_name="right"),
            ],
            "units": {"Tongue @ Dayton": "cfs", "Snake @ Moose": "cfs"},
        },
        {
            "chart_id": "p09_top_bighorn_tctb5_snake_2002",
            "page": 9,
            "fi": 0,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(4.0, 12.0, inverted=True),
            "y_right": AxisSpec(100.0, 10000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("TCT-B5", "polyline", rgb=(0.0, 0.502, 0.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("BigHorn @ Basin", "polyline", rgb=(0.2, 0.396, 1.0), min_lw=0.7, y_axis_name="right"),
                SeriesSpec("Snake @ Moose", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.7, y_axis_name="right"),
            ],
            "units": {"TCT-B5": "dtw_ft", "BigHorn @ Basin": "cfs", "Snake @ Moose": "cfs"},
        },
        {
            "chart_id": "p09_bot_jackson_lake_snake_2002",
            "page": 9,
            "fi": 1,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(100.0, 10000.0, inverted=False, log10=True),
            "y_right": AxisSpec(100.0, 10000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("Snake @ Moose", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Jackson Lake Outflow", "polyline", rgb=(0.2, 0.396, 1.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Jackson Lake Inflow @ Flag Ranch", "polyline", rgb=(1.0, 0.604, 0.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Inflow 4-day Mov Avg", "polyline", gray=0.0, min_lw=0.7, y_axis_name="left"),
            ],
            "units": {
                "Snake @ Moose": "cfs",
                "Jackson Lake Outflow": "cfs",
                "Jackson Lake Inflow @ Flag Ranch": "cfs",
                "Inflow 4-day Mov Avg": "cfs",
            },
        },
        {
            "chart_id": "p10_top_tctd1_snake_2002",
            "page": 10,
            "fi": 0,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(3.0, 11.0, inverted=True),
            "y_right": AxisSpec(100.0, 10000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("TCT-D1", "polyline", rgb=(0.0, 0.0, 1.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Snake @ Moose", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.7, y_axis_name="right"),
            ],
            "units": {"TCT-D1": "dtw_ft", "Snake @ Moose": "cfs"},
            "qa_png": ("qa_ts_p10_tctd1_snake_2002.png", "QA Overlay: TCT-D1 DTW vs. Snake River @ Moose (2002, p. 10 top)"),
        },
        {
            "chart_id": "p10_bot_tctb5_snake_2002",
            "page": 10,
            "fi": 1,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(4.0, 12.0, inverted=True),
            "y_right": AxisSpec(100.0, 10000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("TCT-B5", "polyline", rgb=(0.0, 0.2, 0.396), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Snake @ Moose", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.7, y_axis_name="right"),
            ],
            "units": {"TCT-B5": "dtw_ft", "Snake @ Moose": "cfs"},
        },
        {
            "chart_id": "p11_top_tcta3_temp_snowmelt_1998",
            "page": 11,
            "fi": 0,
            "base_date": dt.date(1998, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(0.0, 100.0, inverted=False),
            "y_right": AxisSpec(0.0, 10.0, inverted=True),
            "series": [
                SeriesSpec("Air Temp Daily", "marker_triangle", rgb=(0.604, 0.8, 1.0), y_axis_name="left"),
                SeriesSpec("Air Temp 10d Mov Avg", "polyline", gray=0.0, min_lw=0.6, y_axis_name="left"),
                SeriesSpec("TCT-A3", "polyline", rgb=(0.0, 0.502, 0.0), min_lw=0.9, y_axis_name="right"),
            ],
            "units": {"Air Temp Daily": "deg_F", "Air Temp 10d Mov Avg": "deg_F", "TCT-A3": "dtw_ft"},
            "qa_png": ("qa_ts_p11_tcta3_temp_snowmelt_1998.png", "QA Overlay: TCT-A3 vs. Air Temp & 10-Day Mov Avg >40 F Snowmelt Pulse (1998, p. 11 top)"),
        },
        {
            "chart_id": "p11_bot_tcta3_temp_snowmelt_2002",
            "page": 11,
            "fi": 1,
            "base_date": dt.date(2002, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(0.0, 100.0, inverted=False),
            "y_right": AxisSpec(0.0, 10.0, inverted=True),
            "series": [
                SeriesSpec("Air Temp Daily", "marker_triangle", rgb=(1.0, 1.0, 0.0), y_axis_name="left"),
                SeriesSpec("Air Temp 10d Mov Avg", "polyline", gray=0.0, min_lw=0.6, y_axis_name="left"),
                SeriesSpec("TCT-A3", "polyline", rgb=(0.0, 0.502, 0.0), min_lw=0.9, y_axis_name="right"),
            ],
            "units": {"Air Temp Daily": "deg_F", "Air Temp 10d Mov Avg": "deg_F", "TCT-A3": "dtw_ft"},
        },
        {
            "chart_id": "p12_top_tcta3_fish_creek_1998",
            "page": 12,
            "fi": 0,
            "base_date": dt.date(1998, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(3.0, 9.0, inverted=True),
            "y_right": AxisSpec(10.0, 1000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("TCT-A3", "polyline", rgb=(0.0, 0.0, 1.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Fish Creek", "polyline", rgb=(1.0, 0.396, 0.0), min_lw=0.7, y_axis_name="right"),
            ],
            "units": {"TCT-A3": "dtw_ft", "Fish Creek": "cfs"},
            "qa_png": ("qa_ts_p12_tcta3_fish_1998.png", "QA Overlay: TCT-A3 DTW vs. Fish Creek Discharge (1998, p. 12 top)"),
        },
        {
            "chart_id": "p12_bot_tcta4_fish_creek_1998",
            "page": 12,
            "fi": 1,
            "base_date": dt.date(1998, 1, 1),
            "x_max_days": 364.0,
            "y_left": AxisSpec(0.0, 5.0, inverted=True),
            "y_right": AxisSpec(10.0, 1000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("TCT-A4", "polyline", rgb=(0.0, 0.502, 0.0), min_lw=0.7, y_axis_name="left"),
                SeriesSpec("Fish Creek", "polyline", rgb=(1.0, 0.396, 0.0), min_lw=0.7, y_axis_name="right"),
            ],
            "units": {"TCT-A4": "dtw_ft", "Fish Creek": "cfs"},
        },
        {
            "chart_id": "p16_snake_standardized_gage_heights_1995_2004",
            "page": 16,
            "fi": 0,
            "base_date": dt.date(1995, 1, 1),
            "x_max_days": float((dt.date(2004, 12, 29) - dt.date(1995, 1, 1)).days),
            "y_left": AxisSpec(0.0, 10.0, inverted=False),
            "y_right": None,
            "series": [
                SeriesSpec("Snake @ Moose", "marker_circle", rgb=(0.2, 0.604, 0.396), y_axis_name="left"),
                SeriesSpec("Snake @ Moran", "marker_square", rgb=(0.2, 0.396, 1.0), y_axis_name="left"),
                SeriesSpec("Snake Below Flat Creek", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.5, y_axis_name="left"),
            ],
            "units": {
                "Snake @ Moose": "gage_height_above_min_ft",
                "Snake @ Moran": "gage_height_above_min_ft",
                "Snake Below Flat Creek": "gage_height_above_min_ft",
            },
        },
        {
            "chart_id": "p17_snake_moose_gage_vs_discharge_1995_2004",
            "page": 17,
            "fi": 0,
            "base_date": dt.date(1995, 4, 6),
            "x_max_days": float((dt.date(2004, 4, 27) - dt.date(1995, 4, 6)).days),
            "y_left": AxisSpec(4.0, 16.0, inverted=False),
            "y_right": AxisSpec(100.0, 100000.0, inverted=False, log10=True),
            "series": [
                SeriesSpec("Moose Gage Height", "polyline", rgb=(0.0, 0.502, 0.0), min_lw=0.5, y_axis_name="left"),
                SeriesSpec("Moose Discharge", "marker_circle", rgb=(0.2, 0.396, 1.0), y_axis_name="right"),
            ],
            "units": {"Moose Gage Height": "gage_height_ft", "Moose Discharge": "cfs"},
        },
    ]

    page_cache: dict[int, Any] = {}
    records: list[dict[str, Any]] = []
    chart_counts: dict[str, dict[str, int]] = {}

    for sp in specs:
        pno = sp["page"]
        if pno not in page_cache:
            ps, prims = extract_excel_vector_page(reader, pno)
            frames = detect_excel_plot_frames(prims)
            page_cache[pno] = (ps, prims, frames)
        ps, prims, frames = page_cache[pno]
        frame = frames[sp["fi"]]
        x_ax = AxisSpec(0.0, sp["x_max_days"], inverted=False)
        res = extract_excel_vector_chart(
            prims, frame, x_ax, sp["y_left"], sp["series"], y_right=sp["y_right"]
        )
        chart_counts[sp["chart_id"]] = {k: len(v) for k, v in res.items()}

        for sname, pts in res.items():
            unit = sp["units"][sname]
            for pt in pts:
                d_iso = (sp["base_date"] + dt.timedelta(days=int(round(pt["x_val"])))).isoformat()
                records.append(
                    {
                        "chart_id": sp["chart_id"],
                        "source_page": pno,
                        "series_name": sname,
                        "date": d_iso,
                        "day_offset": round(pt["x_val"], 2),
                        "value": round(pt["y_val"], 4),
                        "units": unit,
                    }
                )

        if "qa_png" in sp:
            fname, qtitle = sp["qa_png"]
            summary = ", ".join(f"{k}={len(v)}" for k, v in res.items())
            render_vector_qa_overlay(
                PDF_PATH,
                pno,
                ps[1],
                frame,
                res,
                QA_DIR / fname,
                title=qtitle,
                caption=f"Excel SCN vector extraction | frame={tuple(round(v, 2) for v in frame)} | {summary}",
                dpi=200,
                cache_dir=RENDER_CACHE,
            )

    qa = {
        "method": "excel_scn_vector_polylines_and_markers",
        "charts_extracted": len(specs),
        "series_point_counts": chart_counts,
        "qa_overlays": [
            "qa_overlays/qa_ts_p10_tctd1_snake_2002.png",
            "qa_overlays/qa_ts_p11_tcta3_temp_snowmelt_1998.png",
            "qa_overlays/qa_ts_p12_tcta3_fish_1998.png",
        ],
    }

    entry = write_dataset(
        slug="streamflow_snowmelt_well_timeseries_p07_12_16_17",
        title="Main-Body Daily Well, Streamflow, Air Temperature Snowmelt & Snake River Gage Time Series (pp. 7-12, 16-17)",
        source_pages=[7, 8, 9, 10, 11, 12, 16, 17],
        extraction_method="pdf_excel_scn_vector",
        units={"dtw_ft": "ft below land surface", "cfs": "cubic feet per second", "deg_F": "degrees Fahrenheit", "gage_height_ft": "ft"},
        qa_metrics=qa,
        records=records,
        csv_columns=["chart_id", "source_page", "series_name", "date", "day_offset", "value", "units"],
    )
    entry["qa_overlay_file"] = "qa_overlays/qa_ts_p11_tcta3_temp_snowmelt_1998.png"
    return entry


# ---------------------------------------------------------------------------
# 5. Hourly 5-Day Plots (pp. 18-22), TCT-B9 June 1999 (p. 49), & Thiem (p. 51)
# ---------------------------------------------------------------------------


def extract_hourly_and_thiem(reader: PdfReader) -> dict[str, Any]:
    wilson_village_series = [
        SeriesSpec("TCT-A5", "dashed_fill", rgb=(0.502, 0.0, 0.0)),
        SeriesSpec("TCT-A2", "polyline", rgb=(1.0, 0.604, 0.0), min_lw=0.8),
        SeriesSpec("TCT-A1", "dashed_fill", rgb=(1.0, 0.0, 0.0)),
        SeriesSpec("TCT-C6", "dashed_fill", rgb=(0.8, 0.604, 1.0)),
        SeriesSpec("TCT-C3", "dashed_fill", rgb=(0.2, 0.396, 1.0)),
        SeriesSpec("TCT-C2", "polyline", rgb=(0.0, 0.8, 1.0), min_lw=0.8),
        SeriesSpec("TCT-C1", "dashed_fill", rgb=(0.502, 0.0, 0.502)),
    ]
    phillips_series = [
        SeriesSpec("TCT-B6", "polyline", rgb=(0.2, 0.604, 0.396), min_lw=0.8),
        SeriesSpec("TCT-B5", "dashed_fill", rgb=(0.2, 0.396, 1.0)),
        SeriesSpec("TCT-B4", "polyline", rgb=(0.0, 0.8, 1.0), min_lw=0.8),
        SeriesSpec("TCT-B1", "dashed_fill", rgb=(0.502, 0.0, 0.502)),
    ]

    hourly_specs = [
        ("p18_hourly_wilson_village_jul1999", 18, 0, dt.datetime(1999, 7, 18, 0), 120.0, (0.0, 8.0), wilson_village_series),
        ("p19_top_hourly_phillips_jul1999", 19, 0, dt.datetime(1999, 7, 18, 0), 120.0, (2.0, 10.0), phillips_series),
        ("p19_bot_hourly_wilson_village_dec1999", 19, 1, dt.datetime(1999, 12, 12, 0), 120.0, (3.0, 11.0), wilson_village_series),
        ("p20_top_hourly_phillips_dec1999", 20, 0, dt.datetime(1999, 12, 12, 0), 120.0, (4.0, 12.0), phillips_series),
        ("p20_bot_hourly_wilson_village_jun2002", 20, 1, dt.datetime(2002, 6, 21, 0), 120.0, (0.0, 8.0), wilson_village_series),
        ("p21_top_hourly_phillips_jun2002", 21, 0, dt.datetime(2002, 6, 21, 0), 120.0, (2.0, 10.0), phillips_series),
        ("p21_bot_hourly_wilson_village_nov2002", 21, 1, dt.datetime(2002, 11, 24, 0), 120.0, (3.0, 11.0), wilson_village_series),
        ("p22_top_hourly_phillips_nov2002", 22, 0, dt.datetime(2002, 11, 24, 0), 120.0, (4.0, 12.0), phillips_series),
    ]

    page_cache: dict[int, Any] = {}
    records: list[dict[str, Any]] = []
    chart_counts: dict[str, int] = {}

    for cid, pno, fi, t0, hours_span, (y0, y1), sspecs in hourly_specs:
        if pno not in page_cache:
            ps, prims = extract_excel_vector_page(reader, pno)
            frames = detect_excel_plot_frames(prims)
            page_cache[pno] = (ps, prims, frames)
        ps, prims, frames = page_cache[pno]
        frame = frames[fi]
        res = extract_excel_vector_chart(
            prims, frame, AxisSpec(0.0, hours_span, False), AxisSpec(y0, y1, True), sspecs
        )
        n_tot = 0
        for sname, pts in res.items():
            n_tot += len(pts)
            for pt in pts:
                ts = (t0 + dt.timedelta(hours=pt["x_val"])).strftime("%Y-%m-%dT%H:%M")
                records.append(
                    {
                        "chart_id": cid,
                        "source_page": pno,
                        "series_name": sname,
                        "x_axis_label": ts,
                        "x_numeric": round(pt["x_val"], 3),
                        "x_units": "hours_since_start",
                        "value": round(pt["y_val"], 4),
                        "y_units": "dtw_ft",
                    }
                )
        chart_counts[cid] = n_tot

    # Page 49: TCT-B9 June 1999 hourly pumping drawdown (X: 1-Jun-99 00:00 .. 1-Jul-99 00:00 = 30 days)
    # Nearby permitted high-capacity wells referenced strictly by permit ID (PII-free):
    # UW-142191 (500 gpm), UW-146986 (500 gpm), UW-150219 (500 gpm), UW-99760 (250 gpm), UW-125158 (150 gpm)
    ps49, prims49 = extract_excel_vector_page(reader, 49)
    frame49 = detect_excel_plot_frames(prims49)[0]
    res49 = extract_excel_vector_chart(
        prims49,
        frame49,
        AxisSpec(0.0, 30.0, False),
        AxisSpec(8.0, 12.0, True),
        [SeriesSpec("TCT-B9", "polyline", rgb=(0.2, 0.396, 1.0), min_lw=0.3)],
    )
    t0_49 = dt.datetime(1999, 6, 1, 0)
    for pt in res49["TCT-B9"]:
        ts = (t0_49 + dt.timedelta(days=pt["x_val"])).strftime("%Y-%m-%dT%H:%M")
        records.append(
            {
                "chart_id": "p49_tctb9_june1999_pumping",
                "source_page": 49,
                "series_name": "TCT-B9",
                "x_axis_label": ts,
                "x_numeric": round(pt["x_val"], 4),
                "x_units": "days_since_1999_06_01",
                "value": round(pt["y_val"], 4),
                "y_units": "dtw_ft",
            }
        )
    chart_counts["p49_tctb9_june1999_pumping"] = len(res49["TCT-B9"])
    render_vector_qa_overlay(
        PDF_PATH,
        49,
        ps49[1],
        frame49,
        res49,
        QA_DIR / "qa_p49_tctb9_june1999.png",
        title="QA Overlay: TCT-B9 June 1999 Hourly Hydrograph (p. 49)",
        caption=(
            f"Vector polyline n={len(res49['TCT-B9'])} | "
            f"DTW range {min(p['y_val'] for p in res49['TCT-B9']):.2f}..{max(p['y_val'] for p in res49['TCT-B9']):.2f} ft | "
            f"Nearby permits: UW-142191, UW-146986, UW-150219, UW-99760, UW-125158"
        ),
        dpi=200,
        cache_dir=RENDER_CACHE,
    )

    # Page 51: Thiem steady-state drawdown vs distance (0..7000 ft, 0..12 ft inverted)
    ps51, prims51 = extract_excel_vector_page(reader, 51)
    frame51 = detect_excel_plot_frames(prims51)[0]
    res51 = extract_excel_vector_chart(
        prims51,
        frame51,
        AxisSpec(0.0, 7000.0, False),
        AxisSpec(0.0, 12.0, True),
        [
            SeriesSpec("T=500,000 gpd/ft (confined)", "marker_square", rgb=(0.2, 0.396, 1.0)),
            SeriesSpec("K=5,000 gpd/ft2; b=100 ft", "marker_circle", rgb=(1.0, 0.0, 0.0)),
            SeriesSpec("K=5,000 gpd/ft2; b=50 ft", "polyline", rgb=(1.0, 0.0, 0.0), min_lw=0.4),
        ],
    )
    # Cross-check extracted Thiem points against exact analytical Thiem formula from pp. 50-51:
    # Confined: s = Q * 527.7 * log10(r2/r) / T, Q=1750 gpm, r2=6000 ft, T=500,000 gpd/ft
    thiem_errs: list[float] = []
    for sname, pts in res51.items():
        for pt in pts:
            r_ft = pt["x_val"]
            s_ft = pt["y_val"]
            if r_ft > 20.0 and r_ft <= 6050.0:
                if "T=500,000" in sname:
                    s_true = 1750.0 * 527.7 * math.log10(6000.0 / r_ft) / 500000.0
                    thiem_errs.append(abs(s_ft - s_true))
                elif "b=100" in sname:
                    h1_sq = 100.0**2 - 1750.0 * 1055.0 * math.log10(6000.0 / r_ft) / 5000.0
                    s_true = 100.0 - math.sqrt(max(h1_sq, 0.0))
                    thiem_errs.append(abs(s_ft - s_true))
                elif "b=50" in sname:
                    h1_sq = 50.0**2 - 1750.0 * 1055.0 * math.log10(6000.0 / r_ft) / 5000.0
                    s_true = 50.0 - math.sqrt(max(h1_sq, 0.0))
                    thiem_errs.append(abs(s_ft - s_true))
            records.append(
                {
                    "chart_id": "p51_thiem_drawdown_vs_distance",
                    "source_page": 51,
                    "series_name": sname,
                    "x_axis_label": f"{round(r_ft, 1)} ft",
                    "x_numeric": round(r_ft, 2),
                    "x_units": "distance_ft",
                    "value": round(s_ft, 4),
                    "y_units": "drawdown_ft",
                }
            )
    chart_counts["p51_thiem_drawdown_vs_distance"] = sum(len(v) for v in res51.values())
    max_thiem_err = round(max(thiem_errs), 4) if thiem_errs else None
    med_thiem_err = round(float(np.median(thiem_errs)), 4) if thiem_errs else None
    render_vector_qa_overlay(
        PDF_PATH,
        51,
        ps51[1],
        frame51,
        res51,
        QA_DIR / "qa_p51_thiem_drawdown.png",
        title="QA Overlay: Thiem Steady-State Drawdown vs. Distance (Q=1,750 gpm, p. 51)",
        caption=(
            f"Vector markers/curves extracted | analytical Thiem check (n={len(thiem_errs)}): "
            f"MedAE={med_thiem_err:.4f} ft, MaxAE={max_thiem_err:.4f} ft"
        ),
        dpi=200,
        cache_dir=RENDER_CACHE,
    )

    qa = {
        "method": "excel_scn_vector_polylines_and_thiem_markers",
        "charts_extracted": len(hourly_specs) + 2,
        "chart_point_counts": chart_counts,
        "thiem_analytical_med_err_ft": med_thiem_err,
        "thiem_analytical_max_err_ft": max_thiem_err,
        "p49_nearby_permits_sanitized": ["UW-142191", "UW-146986", "UW-150219", "UW-99760", "UW-125158"],
        "qa_overlays": [
            "qa_overlays/qa_p49_tctb9_june1999.png",
            "qa_overlays/qa_p51_thiem_drawdown.png",
        ],
    }

    entry = write_dataset(
        slug="hourly_pumping_and_thiem_p18_21_49_51",
        title="5-Day Hourly Well Hydrographs (pp. 18-22), TCT-B9 June 1999 Pumping Events (p. 49), and Thiem Drawdown Curves (p. 51)",
        source_pages=[18, 19, 20, 21, 22, 49, 51],
        extraction_method="pdf_excel_scn_vector",
        units={"dtw_ft": "ft below land surface", "drawdown_ft": "ft", "distance_ft": "ft"},
        qa_metrics=qa,
        records=records,
        csv_columns=[
            "chart_id",
            "source_page",
            "series_name",
            "x_axis_label",
            "x_numeric",
            "x_units",
            "value",
            "y_units",
        ],
    )
    entry["qa_overlay_file"] = "qa_overlays/qa_p51_thiem_drawdown.png"
    return entry


# ---------------------------------------------------------------------------
# 6. Appendix D Raster Hydrographs (49 unique wells + dup TC-11 verification, pp. 68-92)
# ---------------------------------------------------------------------------


def extract_appendix_d(
    wells: list[dict[str, Any]], xsec_records: list[dict[str, Any]]
) -> dict[str, Any]:
    appc_by_id = {w["well_id"]: w for w in wells}

    # Build lookup of exact vector cross-section DTWs: (well_id, date_iso) -> dtw_ft
    xsec_dtw_map: dict[tuple[str, str], list[float]] = {}
    for r in xsec_records:
        if r["chart_mode"] == "dtw" and r["series"] in ("early_summer", "late_fall") and not r["is_stream"]:
            xsec_dtw_map.setdefault((r["station_id"], r["snapshot_date"]), []).append(r["y_val_ft"])

    records: list[dict[str, Any]] = []
    well_summaries: dict[str, dict[str, Any]] = {}
    dup_tc11_check: dict[str, Any] = {}
    tc11_raw_p90: list[dict[str, Any]] | None = None

    qa_pages = {
        68: ("qa_appd_p68_tcta1_a2.png", "Appendix D QA Overlay (p. 68): TCT-A1 & TCT-A2"),
        75: ("qa_appd_p75_tctb9_b10.png", "Appendix D QA Overlay (p. 75): TCT-B9 (Tucker Ranch Drain) & TCT-B10"),
        78: ("qa_appd_p78_tctc3_c4.png", "Appendix D QA Overlay (p. 78): TCT-C3 & TCT-C4 (Village Flats)"),
        92: ("qa_appd_p92_tc14_15.png", "Appendix D QA Overlay (p. 92): TC-14 & TC-15 (-5..20 ft)"),
    }
    page_panels_for_qa: dict[int, list[dict[str, Any]]] = {}
    page_rgb_cache: dict[int, np.ndarray] = {}

    # Group by page to render each page once at 300 DPI
    by_page: dict[int, list[tuple[int, str, str, float, float, int, str, bool]]] = {}
    for row in APPD_SPEC:
        by_page.setdefault(row[0], []).append(row)

    xsec_abs_errs: list[float] = []
    appc_range_diffs_unclipped: list[float] = []
    appc_min_diffs_unclipped: list[float] = []
    appc_max_diffs_unclipped: list[float] = []

    for pno in sorted(by_page.keys()):
        rgb = render_pdf_page_png(PDF_PATH, pno, dpi=300, cache_dir=RENDER_CACHE)
        boxes = detect_welldata_plot_boxes(rgb)
        if pno in qa_pages:
            page_rgb_cache[pno] = rgb
            page_panels_for_qa[pno] = []

        for _, slot, wid, y_top, y_bot, last_yr, qc_note, is_clipped in by_page[pno]:
            assert slot in boxes, f"Missing plot box {slot} on Appendix D p. {pno} ({wid})"
            dig = digitize_welldata_hydrograph(
                rgb,
                boxes[slot],
                y_top_ft=y_top,
                y_bot_ft=y_bot,
                last_grid_year=last_yr,
                sample_step_days=7,
            )

            if wid == "TC-11":
                tc11_raw_p90 = dig["raw_columns"]
            if wid == "TC-11_DUP":
                # Quantitatively verify p. 91 top is a duplicate of p. 90 bot TC-11
                if tc11_raw_p90:
                    n_cmp = min(len(tc11_raw_p90), len(dig["raw_columns"]))
                    diffs_dup = [
                        abs(tc11_raw_p90[i]["dtw_ft"] - dig["raw_columns"][i]["dtw_ft"])
                        for i in range(n_cmp)
                    ]
                    dup_tc11_check = {
                        "p90_bot_cols": len(tc11_raw_p90),
                        "p91_top_cols": len(dig["raw_columns"]),
                        "median_abs_diff_ft": round(float(np.median(diffs_dup)), 4),
                        "p90_range_ft": well_summaries["TC-11"]["seasonal_range_ft"],
                        "p91_range_ft": dig["seasonal_range_ft"],
                        "omitted_from_unique_series": True,
                        "note": "TC-11 printed twice (p. 90 bot and p. 91 top); TC-12 omitted from Appendix D.",
                    }
                continue

            appc = appc_by_id[wid]
            hi_c = appc["highest_dtw_ft"]
            lo_c = appc["lowest_dtw_ft"]
            rng_c = appc["seasonal_range_ft"]

            min_diff = (
                round(dig["min_dtw_ft"] - hi_c, 3)
                if (hi_c is not None and dig["min_dtw_ft"] is not None)
                else None
            )
            max_diff = (
                round(dig["max_dtw_ft"] - lo_c, 3)
                if (lo_c is not None and dig["max_dtw_ft"] is not None)
                else None
            )
            rng_diff = (
                round(dig["seasonal_range_ft"] - rng_c, 3)
                if (rng_c is not None and dig["seasonal_range_ft"] is not None)
                else None
            )

            if not is_clipped and rng_diff is not None:
                appc_range_diffs_unclipped.append(abs(rng_diff))
                if min_diff is not None:
                    appc_min_diffs_unclipped.append(abs(min_diff))
                if max_diff is not None:
                    appc_max_diffs_unclipped.append(abs(max_diff))

            # Cross-check against exact vector cross-section dates for this well
            well_xsec_errs: list[float] = []
            for (xw, xdate), xvals in xsec_dtw_map.items():
                if xw != wid:
                    continue
                xmean = float(np.mean(xvals))
                d_iso = dt.date.fromisoformat(xdate)
                dtw_cv, is_gap = lookup_dtw_at_date(dig["raw_columns"], d_iso, max_window_days=8.0)
                if dtw_cv is not None and not is_gap:
                    err = abs(dtw_cv - xmean)
                    well_xsec_errs.append(err)
                    xsec_abs_errs.append(err)

            well_summaries[wid] = {
                "page": pno,
                "slot": slot,
                "y_axis_ft": [y_top, y_bot],
                "last_grid_year": last_yr,
                "start_date": dig["start_date"],
                "end_date": dig["end_date"],
                "sampled_points": len(dig["sampled_points"]),
                "continuous_cols": dig["continuous_col_count"],
                "gap_cols": dig["gap_col_count"],
                "cv_min_dtw_ft": dig["min_dtw_ft"],
                "cv_max_dtw_ft": dig["max_dtw_ft"],
                "cv_median_dtw_ft": dig["median_dtw_ft"],
                "seasonal_range_ft": dig["seasonal_range_ft"],
                "appc_highest_dtw_ft": hi_c,
                "appc_lowest_dtw_ft": lo_c,
                "appc_range_ft": rng_c,
                "diff_min_vs_appc_ft": min_diff,
                "diff_max_vs_appc_ft": max_diff,
                "diff_range_vs_appc_ft": rng_diff,
                "xsec_med_abs_err_ft": round(float(np.median(well_xsec_errs)), 3) if well_xsec_errs else None,
                "is_clipped_or_malfunction": is_clipped,
                "qc_note": qc_note,
            }

            for pt in dig["sampled_points"]:
                records.append(
                    {
                        "well_id": wid,
                        "source_page": pno,
                        "date": pt["date"],
                        "decimal_year": pt["decimal_year"],
                        "dtw_ft": pt["dtw_ft"],
                        "is_interpolated_gap": pt["is_interpolated_gap"],
                    }
                )

            if pno in qa_pages:
                cap = (
                    f"Y=[{y_top:g},{y_bot:g}] ft | Grid={dig['grid_years'][0]}..{dig['grid_years'][-1]} "
                    f"(dx={dig['dx_per_year_px']:.1f} px/yr) | "
                    f"CV min/max={dig['min_dtw_ft']:.2f}/{dig['max_dtw_ft']:.2f} ft vs "
                    f"App.C={hi_c}/{lo_c} ft (dRange={rng_diff} ft)"
                )
                page_panels_for_qa[pno].append(
                    {
                        "title": f"{wid} (p. {pno} {slot}) - {dig['start_date']} to {dig['end_date']}",
                        "digitized": dig,
                        "caption": cap,
                    }
                )

    for pno, (fname, ptitle) in qa_pages.items():
        render_raster_qa_overlay(
            page_rgb_cache[pno],
            page_panels_for_qa[pno],
            QA_DIR / fname,
            page_title=ptitle,
        )

    # Render contact-sheet QA summary across all 49 wells: CV seasonal range vs App. C range
    _render_appd_contact_sheet(well_summaries, QA_DIR / "qa_appd_contact_sheet.png")

    qa = {
        "method": "cv_rgba_red_mask_jan1_gridline_anchored",
        "unique_wells_digitized": len(well_summaries),
        "total_sampled_points": len(records),
        "duplicate_tc11_verification": dup_tc11_check,
        "omitted_well_in_report": "TC-12",
        "unclipped_wells_checked": len(appc_range_diffs_unclipped),
        "appc_range_med_abs_diff_ft": round(float(np.median(appc_range_diffs_unclipped)), 3),
        "appc_min_med_abs_diff_ft": round(float(np.median(appc_min_diffs_unclipped)), 3),
        "appc_max_med_abs_diff_ft": round(float(np.median(appc_max_diffs_unclipped)), 3),
        "xsec_snapshot_comparisons": len(xsec_abs_errs),
        "xsec_snapshot_med_abs_err_ft": round(float(np.median(xsec_abs_errs)), 3) if xsec_abs_errs else None,
        "qa_overlays": [
            "qa_overlays/qa_appd_p68_tcta1_a2.png",
            "qa_overlays/qa_appd_p75_tctb9_b10.png",
            "qa_overlays/qa_appd_p78_tctc3_c4.png",
            "qa_overlays/qa_appd_p92_tc14_15.png",
            "qa_overlays/qa_appd_contact_sheet.png",
        ],
    }

    entry = write_dataset(
        slug="appendix_d_hydrographs_49wells_p68_92",
        title="Appendix D Digitized 1994-2004 Hydrographs for All 49 Unique Monitoring Wells (pp. 68-92)",
        source_pages=list(range(68, 93)),
        extraction_method="cv_rgba_red_mask",
        units={"dtw_ft": "ft below land surface", "decimal_year": "calendar year"},
        qa_metrics=qa,
        records=records,
        csv_columns=["well_id", "source_page", "date", "decimal_year", "dtw_ft", "is_interpolated_gap"],
        extra_meta={"well_summaries": well_summaries},
    )
    entry["qa_overlay_file"] = "qa_overlays/qa_appd_contact_sheet.png"
    return entry


def _render_appd_contact_sheet(
    well_summaries: dict[str, dict[str, Any]], out_png: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=160)
    fig.patch.set_facecolor("#f7f6f2")
    for ax in (ax1, ax2):
        ax.set_facecolor("#fbfaf7")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#b8b0a0")
        ax.spines["bottom"].set_color("#b8b0a0")
        ax.grid(True, color="#e6dfd2", lw=0.6)

    # Panel 1: CV digitized seasonal range vs App. C table range
    uncl_x, uncl_y, cl_x, cl_y = [], [], [], []
    for wid, s in well_summaries.items():
        if s["appc_range_ft"] is None or s["seasonal_range_ft"] is None:
            continue
        if s["is_clipped_or_malfunction"]:
            cl_x.append(s["appc_range_ft"])
            cl_y.append(s["seasonal_range_ft"])
        else:
            uncl_x.append(s["appc_range_ft"])
            uncl_y.append(s["seasonal_range_ft"])

    ax1.plot([0, 23], [0, 23], color="#5c574f", lw=1.0, ls="--", label="1:1 parity")
    ax1.scatter(uncl_x, uncl_y, color="#2c5d7c", s=34, alpha=0.88, label=f"Unclipped wells (n={len(uncl_x)})")
    ax1.scatter(cl_x, cl_y, color="#a84a28", marker="^", s=40, alpha=0.88, label=f"Clipped/suspect caption (n={len(cl_x)})")
    med_err = float(np.median(np.abs(np.array(uncl_y) - np.array(uncl_x))))
    ax1.set_title("Appendix D CV Digitization vs. Appendix C Seasonal Range", fontsize=10.5, fontweight="bold", color="#1f1d1a")
    ax1.set_xlabel("Appendix C Table Range: Lowest - Highest DTW (ft)", fontsize=9, color="#3a3630")
    ax1.set_ylabel("CV-Digitized Hydrograph Range (ft)", fontsize=9, color="#3a3630")
    ax1.set_xlim(0, 23)
    ax1.set_ylim(0, 23)
    ax1.text(
        0.04,
        0.87,
        f"Unclipped MedAE = {med_err:.2f} ft\n(49 unique wells; TC-11 dup removed)",
        transform=ax1.transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f7f6f2", ec="#d8d1c4"),
    )
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#fbfaf7", edgecolor="#d8d1c4")

    # Panel 2: Per-well CV min/max range vs App C min/max residuals bar chart
    wids = [w for w, s in well_summaries.items() if not s["is_clipped_or_malfunction"] and s["diff_range_vs_appc_ft"] is not None]
    diffs = [well_summaries[w]["diff_range_vs_appc_ft"] for w in wids]
    order = np.argsort(diffs)
    wids_s = [wids[i] for i in order]
    diffs_s = [diffs[i] for i in order]
    colors = ["#2c5d7c" if abs(v) <= 0.75 else "#9e6b24" for v in diffs_s]
    y_pos = np.arange(len(wids_s))
    ax2.barh(y_pos, diffs_s, color=colors, height=0.72, alpha=0.9)
    ax2.axvline(0.0, color="#1f1d1a", lw=0.8)
    ax2.axvline(-0.75, color="#a84a28", lw=0.7, ls=":")
    ax2.axvline(0.75, color="#a84a28", lw=0.7, ls=":")
    ax2.set_yticks(y_pos[::2])
    ax2.set_yticklabels(wids_s[::2], fontsize=6.5)
    ax2.set_xlabel("CV Range minus App. C Range (ft)", fontsize=9, color="#3a3630")
    ax2.set_title("Per-Well Range Residual (Unclipped Appendix D Wells)", fontsize=10.5, fontweight="bold", color="#1f1d1a")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    reader = PdfReader(str(PDF_PATH))
    print(f"Loaded {PDF_PATH.name} ({len(reader.pages)} pages)")

    wells, ds1 = extract_app_c_wells(reader)
    print(f"[1/6] {ds1['slug']}: {ds1['row_count']} wells")

    ds2 = extract_summary_tables()
    print(f"[2/6] {ds2['slug']}: {ds2['row_count']} table records")

    xsec_records, ds3 = extract_cross_sections(reader, wells)
    print(
        f"[3/6] {ds3['slug']}: {ds3['row_count']} markers across 36 charts | "
        f"Elev-WT vs DTW MedAE={ds3['qa_metrics']['elev_minus_wt_vs_dtw_med_err_ft']} ft, "
        f"MaxAE={ds3['qa_metrics']['elev_minus_wt_vs_dtw_max_err_ft']} ft"
    )

    ds4 = extract_daily_timeseries(reader)
    print(f"[4/6] {ds4['slug']}: {ds4['row_count']} points across {ds4['qa_metrics']['charts_extracted']} charts")

    ds5 = extract_hourly_and_thiem(reader)
    print(
        f"[5/6] {ds5['slug']}: {ds5['row_count']} points | "
        f"Thiem MedAE={ds5['qa_metrics']['thiem_analytical_med_err_ft']} ft"
    )

    ds6 = extract_appendix_d(wells, xsec_records)
    print(
        f"[6/6] {ds6['slug']}: {ds6['row_count']} points across "
        f"{ds6['qa_metrics']['unique_wells_digitized']} unique wells | "
        f"App.C Range MedAE={ds6['qa_metrics']['appc_range_med_abs_diff_ft']} ft | "
        f"Cross-Section Snapshot MedAE={ds6['qa_metrics']['xsec_snapshot_med_abs_err_ft']} ft"
    )

    manifest = {
        "study_id": STUDY_ID,
        "title": "West Bank Snake River Hydrology Study, Teton County, Wyoming (May 24, 2005)",
        "authors": "George Langstaff & PJ Wilber (Wyoming State Engineer's Office, Ground Water Division)",
        "publication_date": "2005-05-24",
        "source_pdf": str(PDF_PATH),
        "source_pdf_sha256": sha256_file(PDF_PATH),
        "page_count": len(reader.pages),
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": [ds1, ds2, ds3, ds4, ds5, ds6],
    }
    m_txt = json.dumps(manifest, indent=2)
    assert_clean_text(m_txt, "manifest.json")
    (OUT_ROOT / "manifest.json").write_text(m_txt, encoding="utf-8")
    print(f"Wrote {OUT_ROOT / 'manifest.json'}")


if __name__ == "__main__":
    main()
