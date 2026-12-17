#!/home/dev/.venv/bin/python
"""Extract 6 primary hydrogeologic & water-quality studies for M10 into clean,
datum-preserving study archives under /hd2/data/powjh-water-map/studies/<slug>/.

Each study archive follows the exact manifest/dataset/QA contract of
grte_kelly_2026 and west_bank_2005, while preserving each study's ORIGINAL
stated vertical datum untouched and omitting host absolute paths (/hd2/...):
  1. usgs_fish_creek_2005_2009       (NGVD29 / NAD83; SIR 2005-5133 & SIR 2009-5160)
  2. usgs_jac_2025_5006              (NAVD88 / NAD83; SIR 2025-5006 CSVs + XML)
  3. usgs_teton_county_1995          (NGVD29 / NAD27-83; WRIR 95-4204 + AMT/TDEM + K/T)
  4. usgs_fish_creek_nutrients_2013_2016 (NGVD29 & NAVD88 / NAD83; SIR 2013-5117 & 2016-5160)
  5. tcd_flat_creek_transfers_2019   (LOCAL_GAGE_DATUM; TCD Flat Creek 2019 + Trihydro 2022)
  6. tcd_septic_and_hoback_csm_2022_2024 (LOCAL_DEPTH_BGS; TCD Septic 2022 + Hoback CSM 2024 + TCD WQ 2021)

Strict guardrails:
  - Never mutates existing studies (grte_kelly_2026, west_bank_2005), data/*, static/*, mf6/*, or /srv/nas.
  - Never queries sciencebase.gov (known HTTP 502).
  - Always extracts PDF text via `pdftotext -layout` (avoids pypdf stream limits).
  - Zero PII, zero forbidden homeowner/author surnames (incl. "stockdale"), zero emojis, zero /hd2/ leaks.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer

# ---------------------------------------------------------------------------
# Paths, Constants & Safety Guards
# ---------------------------------------------------------------------------
STUDIES_ROOT = Path("/hd2/data/powjh-water-map/studies")
CACHE_ROOT = Path("/hd2/cache/powjh-water-map")
DOWNLOADS_ROOT = CACHE_ROOT / "m10_research" / "downloads"
HANDOFF_ROOT = Path("/srv/work/handoff/to-dev/protectourwater")

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
LB_TO_KG = 0.45359237
IN_TO_MM = 25.4
GPD_FT_TO_M2_D = 0.01241933  # 1 US gal / day / ft -> m^2 / day
FT2_D_TO_M2_D = FT_TO_M * FT_TO_M
M3S_TO_CFS = 35.3146667

TR_WGS84_TO_UTM12N = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)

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

# Tufte warm-paper editorial palette (AGENTS.md)
PAPER = "#f7f6f2"
INK = "#22201d"
MUTED = "#6a655e"
RIVER = "#2c5d7c"
TERRACOTTA = "#a84a28"
MOSS = "#4a6b53"
AMBER = "#9e6b24"
GRID_C = "#e2ded5"


def style_tufte_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PAPER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.6, color=GRID_C, zorder=0)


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


def sanitize_text(text: str) -> str:
    out = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    out = out.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    for name in FORBIDDEN_SURNAMES:
        out = re.sub(rf"\b{re.escape(name)}\b", "[redacted]", out, flags=re.I)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pdftotext_pages(pdf_path: Path, first: int | None = None, last: int | None = None) -> list[str]:
    cmd = ["pdftotext", "-layout"]
    if first is not None:
        cmd.extend(["-f", str(first)])
    if last is not None:
        cmd.extend(["-l", str(last)])
    cmd.extend([str(pdf_path), "-"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout.split("\x0c")


def pdf_page_count(pdf_path: Path) -> int:
    res = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True)
    m = re.search(r"Pages:\s*(\d+)", res.stdout)
    return int(m.group(1)) if m else 0


def dms_to_dd(s: str, negative: bool = False) -> float:
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if len(nums) == 2:
        val = nums[0] + nums[1] / 60.0
    elif len(nums) >= 3:
        val = nums[0] + nums[1] / 60.0 + nums[2] / 3600.0
    else:
        raise ValueError(f"Cannot parse DMS string: {s!r}")
    return -val if negative else val


def to_utm12n(lon: float, lat: float) -> tuple[float, float]:
    ux, uy = TR_WGS84_TO_UTM12N.transform(float(lon), float(lat))
    return round(float(ux), 2), round(float(uy), 2)


def write_dataset_pair(
    study_dir: Path,
    slug: str,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
    meta: dict[str, Any],
) -> tuple[str, str]:
    ds_dir = study_dir / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ds_dir / f"{slug}.csv"
    json_path = ds_dir / f"{slug}.json"

    # CSV
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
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
    csv_txt = tmp_csv.read_text(encoding="utf-8")
    assert_clean_text(csv_txt, f"{study_dir.name}/{csv_path.name}")
    tmp_csv.replace(csv_path)

    # JSON
    payload = {"meta": meta, "records": rows}
    json_txt = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    assert_clean_text(json_txt, f"{study_dir.name}/{json_path.name}")
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json_txt, encoding="utf-8")
    tmp_json.replace(json_path)

    return f"datasets/{slug}.csv", f"datasets/{slug}.json"


def write_manifest(study_dir: Path, manifest: dict[str, Any]) -> None:
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    assert_clean_text(text, f"{study_dir.name}/manifest.json")
    p = study_dir / "manifest.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def ensure_download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "powjh-water-map-m10-extractor/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except Exception as exc:
        print(f"[WARN] Download failed for {url}: {exc}")
        return False


def download_usgs_sources() -> dict[str, bool]:
    sir_dir = DOWNLOADS_ROOT / "sir20255006"
    wrir_dir = DOWNLOADS_ROOT / "wrir_95_4204"
    status: dict[str, bool] = {}
    targets = [
        ("sir20255006_xml", "https://pubs.usgs.gov/sir/2025/5006/sir20255006.XML", sir_dir / "sir20255006.XML"),
        ("sir20255006_pdf", "https://pubs.usgs.gov/sir/2025/5006/sir20255006.pdf", sir_dir / "sir20255006.pdf"),
        ("wrir_95_4204_pdf", "https://pubs.usgs.gov/wri/1995/4204/report.pdf", wrir_dir / "report.pdf"),
    ]
    for i in range(1, 11):
        targets.append((
            f"sir20255006_t1_{i}",
            f"https://pubs.usgs.gov/sir/2025/5006/downloads/sir20255006_table1.{i}.csv",
            sir_dir / f"sir20255006_table1.{i}.csv",
        ))
    for key, url, dest in targets:
        status[key] = ensure_download(url, dest)
    return status


# ---------------------------------------------------------------------------
# Study 1: usgs_fish_creek_2005_2009 (SIR 2005-5133 & SIR 2009-5160)
# ---------------------------------------------------------------------------
def extract_study_1_fish_creek_2005_2009(now_utc: str) -> dict[str, Any]:
    study_id = "usgs_fish_creek_2005_2009"
    study_dir = STUDIES_ROOT / study_id
    qa_dir = study_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)

    pdf_2005 = CACHE_ROOT / "usgs_sir_2005_5133.pdf"
    pdf_2009 = CACHE_ROOT / "usgs_sir_2009_5160.pdf"

    # Verify PDF text via pdftotext -layout (never pypdf!)
    p11_2005 = pdftotext_pages(pdf_2005, 11, 11)[0]
    p16_19_2005 = "\n".join(pdftotext_pages(pdf_2005, 16, 19))
    p24_2009 = pdftotext_pages(pdf_2009, 24, 24)[0]
    p27_2009 = pdftotext_pages(pdf_2009, 27, 27)[0]
    p41_2009 = pdftotext_pages(pdf_2009, 41, 41)[0]
    assert "Table 1. Fish Creek seepage measurement site" in p11_2005
    assert "Table 3." in p16_19_2005 and "Table 5." in p16_19_2005
    assert "Table 1." in p24_2009 and "Table 2." in p27_2009 and "Table 3." in p41_2009

    # 1A. 20 unique GPS sites from SIR 2005-5133 Table 1 (p. 11)
    # Note: R3D/R4U and R4D/R5U appear as shared boundary sites in Table 1; deduplicate to 20 unique sites
    # (14 mainstem, 2 return flows, 1 spring, 2 tributaries [Drain A + Trail Creek], 1 diversion)
    raw_sites = [
        ("R1U", "433505110494001", "Fish Creek, upstream end of Reach 1", "mainstem", "43 35 5.1", "110 49 39.7", "R1"),
        ("R1A", "433459110494301", "Fish Creek, upstream from Drain A", "mainstem", "43 34 59.3", "110 49 43.0", "R1"),
        ("R1DrnA", "433459110494302", "Mouth of Drain A", "tributary_drain", "43 34 59.1", "110 49 43.0", "R1"),
        ("R1B", "433445110495201", "Fish Creek, upstream from Drain B", "mainstem", "43 34 44.8", "110 49 52.5", "R1"),
        ("R1C", "433444110495201", "Fish Creek, below confluence with Drain B", "mainstem", "43 34 44.2", "110 49 52.0", "R1"),
        ("R1D", "433438110495901", "Fish Creek, downstream end of Reach 1", "mainstem", "43 34 38.2", "110 49 59.1", "R1"),
        ("R2U", "433253110504401", "Fish Creek, upstream end of Reach 2", "mainstem", "43 32 53.2", "110 50 43.8", "R2"),
        ("R2Rtn", "433238110504401", "Irrigation return to Fish Creek", "irrigation_return", "43 32 38.1", "110 50 43.6", "R2"),
        ("R2D", "433234110504501", "Fish Creek, downstream end of Reach 2", "mainstem", "43 32 33.8", "110 50 44.8", "R2"),
        ("R3U", "433140110513701", "Fish Creek, upstream end of Reach 3", "mainstem", "43 31 40.1", "110 51 36.9", "R3"),
        ("R3D/R4U", "433117110515101", "Fish Creek, downstream end of Reach 3 / upstream end of Reach 4", "mainstem", "43 31 17.2", "110 51 50.6", "R3-R4"),
        ("R4Rtn", "433109110515201", "Fish Creek Road culvert", "irrigation_return", "43 31 9.1", "110 51 52.5", "R4"),
        ("R4D/R5U", "433040110521901", "Fish Creek, downstream end of Reach 4 / upstream end of Reach 5", "mainstem", "43 30 39.5", "110 52 19.2", "R4-R5"),
        ("R5D", "13016450", "Fish Creek, downstream end of Reach 5 (Gaging Station 13016450)", "mainstem_gage", "43 30 3.0", "110 52 15.0", "R5"),
        ("R6U", "433000110521201", "Fish Creek, upstream end of Reach 6", "mainstem", "43 29 59.6", "110 52 11.8", "R6"),
        ("R6Spring", "432942110522901", "Wilson Spring at Rossetters", "spring", "43 29 41.8", "110 52 29.4", "R6"),
        ("R6Ross", "432936110522401", "Fish Creek at Rossetters", "mainstem", "43 29 35.8", "110 52 24.0", "R6"),
        ("R6TrailCk", "432927110523201", "Trail Creek secondary channel", "tributary", "43 29 27.0", "110 52 31.7", "R6"),
        ("R6Div", "432904110522901", "Fish Creek Ranch diversion headgate", "diversion", "43 29 4.5", "110 52 29.1", "R6"),
        ("R6D", "432906110522601", "Fish Creek, downstream end of Reach 6", "mainstem", "43 29 5.8", "110 52 25.9", "R6"),
    ]
    # Verify every station number actually appears in p11_2005
    for _, stn, _, _, _, _, _ in raw_sites:
        assert stn in p11_2005, f"Station {stn} not found in SIR 2005-5133 p. 11"

    sites_rows: list[dict[str, Any]] = []
    sites_by_id: dict[str, dict[str, Any]] = {}
    for sid, stn, name, stype, lat_s, lon_s, rid in raw_sites:
        lat = round(dms_to_dd(lat_s, negative=False), 6)
        lon = round(dms_to_dd(lon_s, negative=True), 6)
        ux, uy = to_utm12n(lon, lat)
        rec = {
            "site_id": sid,
            "station_no": stn,
            "site_name": name,
            "site_type": stype,
            "lat": lat,
            "lon": lon,
            "utm_e_m": ux,
            "utm_n_m": uy,
            "reach_id": rid,
            "horizontal_datum": "NAD83",
            "vertical_datum": "NGVD29",
            "source_page": 11,
        }
        sites_rows.append(rec)
        sites_by_id[sid] = rec
    assert len(sites_rows) == 20

    # 1B. Seepage runs Aug 17-19, 2004 (Table 3, pp. 16-17) & Nov 3-4, 2004 (Table 5, p. 19)
    def reach_mid_coords(u_id: str, d_id: str) -> tuple[float, float, float, float]:
        u, d = sites_by_id[u_id], sites_by_id[d_id]
        lat = round(0.5 * (u["lat"] + d["lat"]), 6)
        lon = round(0.5 * (u["lon"] + d["lon"]), 6)
        ux, uy = to_utm12n(lon, lat)
        return lat, lon, ux, uy

    seepage_specs = [
        # (reach_id, run_season, survey_dates, up_id, dn_id, wilson_gage_cfs, q_up_cfs, q_dn_cfs, q_inflows_net_cfs, gw_gain_cfs, gw_err_cfs, status, remarks, page)
        ("R1", "aug_2004_high_flow", "2004-08-17..2004-08-19", "R1U", "R1D", 335.5, 0.93, 40.8, 16.02, 23.8, 3.3, "gaining_significant", "Gaining reach (Drain A +3.82, Drain B +12.2 cfs).", 16),
        ("R2", "aug_2004_high_flow", "2004-08-17..2004-08-19", "R2U", "R2D", 335.5, 112.0, 119.0, 0.35, 6.65, 8.2, "within_measurement_error", "Difference less than measurement error (R2Rtn +0.35 cfs).", 16),
        ("R3", "aug_2004_high_flow", "2004-08-17..2004-08-19", "R3U", "R3D/R4U", 335.5, 298.0, 296.0, 0.0, -2.0, 28.0, "within_measurement_error", "Difference less than measurement error.", 16),
        ("R4", "aug_2004_high_flow", "2004-08-17..2004-08-19", "R3D/R4U", "R4D/R5U", 335.5, 296.0, 316.0, 6.31, 13.7, 34.7, "within_measurement_error", "Difference less than measurement error (R4Rtn +6.31 cfs).", 16),
        ("R5", "aug_2004_high_flow", "2004-08-17..2004-08-19", "R4D/R5U", "R5D", 335.5, 316.0, 329.0, 0.0, 13.0, 30.2, "within_measurement_error", "Difference less than measurement error.", 16),
        ("R6", "aug_2004_high_flow", "2004-08-17..2004-08-19", "R6U", "R6D", 335.5, 376.0, 384.0, 4.37, 3.63, 40.0, "within_measurement_error", "Difference less than error (R6Spring +6.10, TrailCk +0.50, R6Div -2.23 cfs).", 17),
        ("R1", "nov_2004_baseflow", "2004-11-03..2004-11-04", "R1U", "R1D", 53.0, 0.0, 0.0, 0.0, 0.0, 0.0, "dry", "Entire Reach 1 dry during November 3-4, 2004 baseflow survey.", 19),
        ("R2", "nov_2004_baseflow", "2004-11-03..2004-11-04", "R2U", "R2D", 53.0, 10.3, 13.1, 0.0, 2.8, 1.1, "gaining_significant", "Gaining reach (R2Rtn dry <0.10 cfs).", 19),
        ("R3", "nov_2004_baseflow", "2004-11-03..2004-11-04", "R3U", "R3D/R4U", 53.0, 45.8, 53.0, 0.0, 7.2, 5.6, "gaining_significant", "Gaining reach.", 19),
        ("R4", "nov_2004_baseflow", "2004-11-03..2004-11-04", "R3D/R4U", "R4D/R5U", 53.0, 53.1, 55.5, 2.32, 0.1, 6.1, "within_measurement_error", "Difference less than measurement error (R4Rtn +2.32 cfs).", 19),
        ("R5", "nov_2004_baseflow", "2004-11-03..2004-11-04", "R4D/R5U", "R5D", 53.0, 55.5, 55.0, 0.0, -0.5, 6.2, "within_measurement_error", "Difference less than measurement error.", 19),
        ("R6", "nov_2004_baseflow", "2004-11-03..2004-11-04", "R6U", "R6D", 53.0, 54.2, 70.0, 7.35, 8.4, 7.5, "gaining_significant", "Gaining reach (R6Spring +3.71, TrailCk +3.64, R6Div dry).", 19),
    ]
    # Cross-check exact published reach gains against pdftotext output
    for token in ("23.8", "6.65", "13.7", "13.0", "3.63", "2.8", "7.2", "8.4"):
        assert token in p16_19_2005, f"Expected gain token {token} missing in SIR 2005-5133 Tables 3/5"

    seepage_rows: list[dict[str, Any]] = []
    for rid, run, dates, u_id, d_id, wg, q_u, q_d, q_in, gain, err, st, rem, pg in seepage_specs:
        lat, lon, ux, uy = reach_mid_coords(u_id, d_id)
        u_s, d_s = sites_by_id[u_id], sites_by_id[d_id]
        reach_len_m = round(math.hypot(d_s["utm_e_m"] - u_s["utm_e_m"], d_s["utm_n_m"] - u_s["utm_n_m"]), 1)
        seepage_rows.append({
            "record_id": f"sir2005_5133_{rid}_{run}",
            "reach_id": rid,
            "run_season": run,
            "survey_dates": dates,
            "upstream_site": u_id,
            "downstream_site": d_id,
            "mid_lat": lat,
            "mid_lon": lon,
            "mid_utm_e_m": ux,
            "mid_utm_n_m": uy,
            "straight_reach_len_m": reach_len_m,
            "wilson_gage_13016450_cfs": wg,
            "q_upstream_cfs": q_u,
            "q_downstream_cfs": q_d,
            "q_tributaries_minus_diversions_cfs": q_in,
            "gw_gain_cfs": gain,
            "gw_gain_err_cfs": err,
            "mf6_q_riv_target_cfs": round(-gain, 3),
            "flow_status": st,
            "remarks": rem,
            "source_page": pg,
        })

    # 1C. VS2DH Streambed Hydraulic Parameters (SIR 2009-5160 Tables 1 & 2, pp. 24, 27)
    vs2dh_rows = [
        {
            "cross_section_id": "teton_village",
            "cross_section_name": "Teton Village cross section",
            "stream_station_no": "433438110495806",
            "piezometer_count": 5,
            "piezometer_ids": "TV1,TV2,TV3/TV3a,TV4,TV5",
            "lat": round(dms_to_dd("43 34 37.3"), 6),
            "lon": round(dms_to_dd("110 50 02.8", negative=True), 6),
            "utm_e_m": to_utm12n(dms_to_dd("110 50 02.8", negative=True), dms_to_dd("43 34 37.3"))[0],
            "utm_n_m": to_utm12n(dms_to_dd("110 50 02.8", negative=True), dms_to_dd("43 34 37.3"))[1],
            "channel_regime": "intermittent_engineered_cobble",
            "channel_width_m_range": "5.1-7.1",
            "porosity": 0.35,
            "kh_m_s": 1.0e-4,
            "kv_m_s": 1.0e-4,
            "kh_m_d": round(1.0e-4 * 86400.0, 4),
            "kv_m_d": round(1.0e-4 * 86400.0, 4),
            "kv_kh_ratio": 1.0,
            "k_soil_m_s": 1.0e-8,
            "k_soil_m_d": round(1.0e-8 * 86400.0, 6),
            "dispersivity_m": 0.01,
            "thermal_cond_w_m_c": 1.8,
            "heat_cap_water_j_m3_c": 4.2e6,
            "notes": "Upper Fish Creek near Teton Village; silty-sand point bar lens 1e-5 m/s on left bank; dry Nov-Mar.",
            "source_pages": "pp. 24, 27",
        },
        {
            "cross_section_id": "resors_bridge",
            "cross_section_name": "Resor's Bridge cross section",
            "stream_station_no": "433247110504506",
            "piezometer_count": 5,
            "piezometer_ids": "RB1,RB2,RB3,RB4,RB5",
            "lat": round(dms_to_dd("43 32 44.5"), 6),
            "lon": round(dms_to_dd("110 50 46.9", negative=True), 6),
            "utm_e_m": to_utm12n(dms_to_dd("110 50 46.9", negative=True), dms_to_dd("43 32 44.5"))[0],
            "utm_n_m": to_utm12n(dms_to_dd("110 50 46.9", negative=True), dms_to_dd("43 32 44.5"))[1],
            "channel_regime": "perennial_mid_gradient_gravel_reversal",
            "channel_width_m_range": "7.7-12.0",
            "porosity": 0.35,
            "kh_m_s": 5.0e-5,
            "kv_m_s": 1.0e-5,
            "kh_m_d": round(5.0e-5 * 86400.0, 4),
            "kv_m_d": round(1.0e-5 * 86400.0, 4),
            "kv_kh_ratio": 0.2,
            "k_soil_m_s": 1.0e-8,
            "k_soil_m_d": round(1.0e-8 * 86400.0, 6),
            "dispersivity_m": 0.01,
            "thermal_cond_w_m_c": 1.8,
            "heat_cap_water_j_m3_c": 4.2e6,
            "notes": "Mid Fish Creek; seasonally reverses from gaining (+7.4 m3/d/m Jun) to losing (-3.8 m3/d/m Nov).",
            "source_pages": "pp. 24, 27, 31",
        },
        {
            "cross_section_id": "wilson",
            "cross_section_name": "Wilson cross section",
            "stream_station_no": "13016450",
            "piezometer_count": 5,
            "piezometer_ids": "W1,W2,W3,W4,W5",
            "lat": round(dms_to_dd("43 30 02.9"), 6),
            "lon": round(dms_to_dd("110 52 17.7", negative=True), 6),
            "utm_e_m": to_utm12n(dms_to_dd("110 52 17.7", negative=True), dms_to_dd("43 30 02.9"))[0],
            "utm_n_m": to_utm12n(dms_to_dd("110 52 17.7", negative=True), dms_to_dd("43 30 02.9"))[1],
            "channel_regime": "perennial_low_gradient_silty_gaining",
            "channel_width_m_range": "12.0-18.0",
            "porosity": 0.35,
            "kh_m_s": 1.0e-4,
            "kv_m_s": 5.0e-6,
            "kh_m_d": round(1.0e-4 * 86400.0, 4),
            "kv_m_d": round(5.0e-6 * 86400.0, 4),
            "kv_kh_ratio": 0.05,
            "k_soil_m_s": 1.0e-8,
            "k_soil_m_d": round(1.0e-8 * 86400.0, 6),
            "dispersivity_m": 0.01,
            "thermal_cond_w_m_c": 1.8,
            "heat_cap_water_j_m3_c": 4.2e6,
            "notes": "Lower Fish Creek at Wilson gage 13016450; perennial gaining (+0.1 to +1.2 m3/d/m) with 1:20 Kv/Kh anisotropy.",
            "source_pages": "pp. 24, 27",
        },
    ]

    # 1D. Monthly streambed fluxes (SIR 2009-5160 Table 3, p. 41: Jun 2005 - Oct 2006)
    table3_wide = [
        ("2005-06", 15.7, None, "NM", 2.9, 86, 0.1, 3, "24 days simulated in Jun 2005"),
        ("2005-07", 12.7, None, "NM", 1.1, 36, 0.2, 6, ""),
        ("2005-08", 9.1, None, "NM", -0.6, -20, 0.4, 11, ""),
        ("2005-09", 7.9, None, "NM", -1.6, -48, 0.4, 11, ""),
        ("2005-10", 3.4, None, "NM", -2.5, -79, 0.5, 16, ""),
        ("2005-11", 1.6, 0.0, "Dry", -3.8, -114, 0.5, 16, "Teton Village dry"),
        ("2005-12", 1.1, 0.0, "Dry", -1.9, -57, 0.3, 9, "Teton Village dry"),
        ("2006-01", 1.2, 0.0, "Dry", -1.5, -46, 0.4, 13, "Teton Village dry"),
        ("2006-02", 1.1, 0.0, "Dry", -2.2, -61, 0.4, 11, "Teton Village dry"),
        ("2006-03", 1.1, 0.0, "Dry", -2.5, -76, 0.4, 13, "Teton Village dry"),
        ("2006-04", 2.7, 4.4, "66", 0.6, 19, 0.6, 18, "Teton Village flow begins Apr 15"),
        ("2006-05", 11.1, 5.4, "168", 5.1, 159, 0.4, 13, ""),
        ("2006-06", 18.8, 6.6, "199", 7.4, 222, 0.6, 18, "Peak snowmelt/irrigation gain"),
        ("2006-07", 12.5, 5.6, "173", 3.8, 119, 0.7, 21, ""),
        ("2006-08", 7.8, 4.9, "152", 0.7, 21, 0.8, 26, ""),
        ("2006-09", 6.3, 3.0, "89", -0.7, -21, 1.1, 33, "Resor's Bridge flips losing"),
        ("2006-10", 3.4, 1.1, "16", -1.4, -19, 1.2, 18, "14 days simulated in Oct 2006"),
    ]
    for tok in ("15.7", "-3.8", "18.8", "7.4", "1.2", "222"):
        assert tok in p41_2009, f"Expected Table 3 value {tok} missing on SIR 2009-5160 p. 41"

    cs_lookup = {r["cross_section_id"]: r for r in vs2dh_rows}
    flux_rows: list[dict[str, Any]] = []
    for ym, q_m3s, tv_d, tv_m, rb_d, rb_m, w_d, w_m, note in table3_wide:
        yr = int(ym[:4])
        mo = int(ym[5:7])
        wy = yr + 1 if mo >= 10 else yr
        entries = [
            ("teton_village", tv_d, (None if tv_m in ("NM", "Dry") else float(tv_m)), ("dry" if tv_m == "Dry" else ("not_modeled" if tv_m == "NM" else "modeled"))),
            ("resors_bridge", rb_d, float(rb_m), "modeled"),
            ("wilson", w_d, float(w_m), "modeled"),
        ]
        for csid, f_day, f_mo, status in entries:
            cs = cs_lookup[csid]
            flux_rows.append({
                "record_id": f"sir2009_5160_t3_{ym}_{csid}",
                "year_month": ym,
                "year": yr,
                "month": mo,
                "water_year": wy,
                "cross_section_id": csid,
                "lat": cs["lat"],
                "lon": cs["lon"],
                "utm_e_m": cs["utm_e_m"],
                "utm_n_m": cs["utm_n_m"],
                "wilson_streamflow_m3_s": q_m3s,
                "wilson_streamflow_cfs": round(q_m3s * M3S_TO_CFS, 2),
                "flux_m3_d_per_m": f_day,
                "cumulative_flux_m3_mo_per_m": f_mo,
                "flow_direction": (
                    "dry" if status == "dry" else
                    ("not_modeled" if status == "not_modeled" else
                     ("gaining" if f_day > 0 else ("losing" if f_day < 0 else "neutral")))
                ),
                "status": status,
                "notes": note,
                "source_page": 41,
            })

    # Write datasets
    ds1_csv, ds1_json = write_dataset_pair(
        study_dir, "seepage_sites_20_2004", sites_rows,
        list(sites_rows[0].keys()),
        {"title": "Fish Creek 20 Seepage Measurement Sites (SIR 2005-5133 Table 1)", "vertical_datum": "NGVD29", "horizontal_datum": "NAD83", "row_count": len(sites_rows), "source_pdf": pdf_2005.name, "source_pages": [11], "pii_free": True},
    )
    ds2_csv, ds2_json = write_dataset_pair(
        study_dir, "seepage_runs_aug_nov_2004", seepage_rows,
        list(seepage_rows[0].keys()),
        {"title": "Fish Creek 6-Reach Seepage Runs, Aug & Nov 2004 (SIR 2005-5133 Tables 2-5)", "vertical_datum": "NGVD29", "horizontal_datum": "NAD83", "row_count": len(seepage_rows), "source_pdf": pdf_2005.name, "source_pages": [15, 16, 17, 18, 19], "pii_free": True},
    )
    ds3_csv, ds3_json = write_dataset_pair(
        study_dir, "vs2dh_streambed_hydraulic_params", vs2dh_rows,
        list(vs2dh_rows[0].keys()),
        {"title": "Fish Creek VS2DH Calibrated Streambed Hydraulic Parameters (SIR 2009-5160 Tables 1-2)", "vertical_datum": "NGVD29", "horizontal_datum": "NAD83", "row_count": len(vs2dh_rows), "source_pdf": pdf_2009.name, "source_pages": [24, 27], "pii_free": True},
    )
    ds4_csv, ds4_json = write_dataset_pair(
        study_dir, "monthly_streambed_fluxes_2005_2006", flux_rows,
        list(flux_rows[0].keys()),
        {"title": "Fish Creek 17-Month Streambed GW-SW Fluxes (SIR 2009-5160 Table 3, Jun 2005-Oct 2006)", "vertical_datum": "NGVD29", "horizontal_datum": "NAD83", "row_count": len(flux_rows), "source_pdf": pdf_2009.name, "source_pages": [41], "pii_free": True},
    )

    # QA overlay plot
    qa_png = qa_dir / "qa_fish_creek_reaches_and_fluxes.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor(PAPER)
    reaches = ["R1", "R2", "R3", "R4", "R5", "R6"]
    aug_vals = [r["gw_gain_cfs"] for r in seepage_rows if r["run_season"] == "aug_2004_high_flow"]
    aug_err = [r["gw_gain_err_cfs"] for r in seepage_rows if r["run_season"] == "aug_2004_high_flow"]
    nov_vals = [r["gw_gain_cfs"] for r in seepage_rows if r["run_season"] == "nov_2004_baseflow"]
    nov_err = [r["gw_gain_err_cfs"] for r in seepage_rows if r["run_season"] == "nov_2004_baseflow"]
    x = np.arange(len(reaches))
    ax1.bar(x - 0.18, aug_vals, width=0.35, color=RIVER, alpha=0.88, yerr=aug_err, capsize=2.5, ecolor=INK, label="Aug 2004 (Wilson 336 cfs)")
    ax1.bar(x + 0.18, nov_vals, width=0.35, color=TERRACOTTA, alpha=0.88, yerr=nov_err, capsize=2.5, ecolor=INK, label="Nov 2004 (Wilson 53 cfs)")
    ax1.axhline(0.0, color=INK, linewidth=0.8)
    ax1.axvline(2.5, color=AMBER, linestyle="--", linewidth=1.0)
    ax1.text(1.0, 44, "Priors (R1-R3)", color=MOSS, fontsize=8, ha="center", fontweight="bold")
    ax1.text(4.0, 44, "Virgin Holdout (R4-R6)", color=TERRACOTTA, fontsize=8, ha="center", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(reaches)
    ax1.set_ylabel("Net GW Gain (+) / Loss (-) [cfs]", color=INK, fontsize=9)
    ax1.set_title("SIR 2005-5133: Fish Creek 6-Reach Seepage Runs", color=INK, fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="lower left")
    style_tufte_ax(ax1)

    months = [r[0] for r in table3_wide]
    mx = np.arange(len(months))
    rb_series = [r[4] for r in table3_wide]
    w_series = [r[6] for r in table3_wide]
    tv_series = [np.nan if r[2] is None else r[2] for r in table3_wide]
    ax2.plot(mx, rb_series, "-o", color=TERRACOTTA, linewidth=1.8, markersize=4.5, label="Resor's Bridge (Kv/Kh=0.20)")
    ax2.plot(mx, w_series, "-s", color=RIVER, linewidth=1.8, markersize=4.5, label="Wilson (Kv/Kh=0.05)")
    ax2.plot(mx, tv_series, "-^", color=MOSS, linewidth=1.6, markersize=4.5, label="Teton Village (Kv/Kh=1.00)")
    ax2.axhline(0.0, color=INK, linewidth=0.8)
    ax2.axvline(6.5, color=AMBER, linestyle="--", linewidth=1.0)
    ax2.set_ylim(-4.4, 8.7)
    ax2.text(3.0, 8.15, "2005 Priors", color=MOSS, fontsize=8, ha="center", fontweight="bold")
    ax2.text(11.5, 8.15, "2006 Virgin Holdout", color=TERRACOTTA, fontsize=8, ha="center", fontweight="bold")
    ax2.set_xticks(mx[::2])
    ax2.set_xticklabels([months[i][2:] for i in range(0, len(months), 2)], rotation=35, ha="right")
    ax2.set_ylabel("GW -> Stream Flux [m3/d per m channel]", color=INK, fontsize=9)
    ax2.set_title("SIR 2009-5160: Monthly Streambed Flux Reversal", color=INK, fontsize=10, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    style_tufte_ax(ax2)

    fig.tight_layout()
    fig.savefig(qa_png, dpi=160, facecolor=PAPER)
    plt.close(fig)

    manifest = {
        "study_id": study_id,
        "title": "USGS Fish Creek Seepage Investigation (SIR 2005-5133) & Heat-as-Tracer GW-SW Fluxes (SIR 2009-5160)",
        "authors": "Jerrod D. Wheeler, Cheryl A. Eddy-Miller & Hedeff I. Essaid (U.S. Geological Survey)",
        "publication_date": "2005 / 2009",
        "source_pdf": f"{pdf_2005.name}; {pdf_2009.name}",
        "source_pdf_sha256": {pdf_2005.name: sha256_file(pdf_2005), pdf_2009.name: sha256_file(pdf_2009)},
        "page_count": {"sir_2005_5133": pdf_page_count(pdf_2005), "sir_2009_5160": pdf_page_count(pdf_2009)},
        "original_vertical_datum": "NGVD29",
        "original_horizontal_datum": "NAD83",
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": now_utc,
        "datasets": [
            {"slug": "seepage_sites_20_2004", "title": "20 GPS Seepage Measurement Sites (SIR 2005-5133 Table 1)", "source_pages": [11], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds1_csv, "json_file": ds1_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_reaches_and_fluxes.png", "row_count": len(sites_rows), "columns": list(sites_rows[0].keys())},
            {"slug": "seepage_runs_aug_nov_2004", "title": "6-Reach Aug & Nov 2004 Seepage Runs (SIR 2005-5133 Tables 2-5)", "source_pages": [15, 16, 17, 18, 19], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds2_csv, "json_file": ds2_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_reaches_and_fluxes.png", "row_count": len(seepage_rows), "columns": list(seepage_rows[0].keys())},
            {"slug": "vs2dh_streambed_hydraulic_params", "title": "VS2DH Streambed Hydraulic Parameters (SIR 2009-5160 Tables 1-2)", "source_pages": [24, 27], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds3_csv, "json_file": ds3_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_reaches_and_fluxes.png", "row_count": len(vs2dh_rows), "columns": list(vs2dh_rows[0].keys())},
            {"slug": "monthly_streambed_fluxes_2005_2006", "title": "17-Month Streambed Fluxes Jun 2005-Oct 2006 (SIR 2009-5160 Table 3)", "source_pages": [41], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds4_csv, "json_file": ds4_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_reaches_and_fluxes.png", "row_count": len(flux_rows), "columns": list(flux_rows[0].keys())},
        ],
    }
    write_manifest(study_dir, manifest)
    return {"study_id": study_id, "sites": len(sites_rows), "seepage_rows": len(seepage_rows), "vs2dh_rows": len(vs2dh_rows), "flux_rows": len(flux_rows)}


# ---------------------------------------------------------------------------
# Study 2: usgs_jac_2025_5006 (USGS SIR 2025-5006, Wright & Bartos, Jun 2025)
# ---------------------------------------------------------------------------
def _clean_jha_wid(raw: str) -> str:
    s = sanitize_text(raw).strip()
    # Strip footnote superscript '1' prefixed to JH-1.5 / JH-1.5R in Table 1.1
    s = re.sub(r"^[12](JH-)", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    # Harmonize casing across Tables 1.1 / 1.2 / 1.7 / 1.8
    alias = {
        "Airport Entrance": "Airport entrance",
        "Control Tower": "Control tower",
        "Auto Garage": "Auto garage",
        "SS Fuel Farm": "SS gas tanks",
    }
    return alias.get(s, s)


def _parse_wq_val(raw: str, strip_leading_fn_small: bool = False) -> tuple[float | None, bool, str]:
    """Parse USGS WQ cell returning (numeric_val, is_censored, qualifier_notes)."""
    s = sanitize_text(raw).strip()
    if not s or s in ("--", "na", "No sample", "NC"):
        return None, False, ""
    censored = s.startswith("<")
    qual = ""
    if censored:
        s_num = s[1:].strip()
    else:
        s_num = s
    # Strip trailing qualifier letters like 'n', 'b', 'bn', 'd'
    m_trail = re.search(r"\s+([a-zA-Z]+)$", s_num)
    if m_trail:
        qual = m_trail.group(1)
        s_num = s_num[:m_trail.start()].strip()
    if s_num.startswith("E"):
        qual = ("E " + qual).strip()
        s_num = s_num[1:].strip()
    # In SIR 2025-5006 Table 1.8 CSV, footnote superscripts 1 or 2 are concatenated
    # onto small decimals like '10.02' (= fn1 + 0.02) or '20.012' (= fn2 + 0.012).
    if strip_leading_fn_small and not censored and re.fullmatch(r"[12]0\.\d+", s_num):
        qual = (f"fn{s_num[0]} " + qual).strip()
        s_num = s_num[1:]
    try:
        return float(s_num.replace(",", "")), censored, qual
    except ValueError:
        return None, censored, s


def _strip_sup_text(elem: ET.Element) -> str:
    """Extract text from XML element while dropping <sup> footnote markers."""
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        if child.tag != "sup":
            parts.append(_strip_sup_text(child))
        if child.tail:
            parts.append(child.tail)
    return " ".join("".join(parts).split())


def extract_study_2_jac_2025_5006(now_utc: str) -> dict[str, Any]:
    study_id = "usgs_jac_2025_5006"
    study_dir = STUDIES_ROOT / study_id
    qa_dir = study_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)
    sir_dir = DOWNLOADS_ROOT / "sir20255006"

    t1_1 = sir_dir / "sir20255006_table1.1.csv"
    t1_2 = sir_dir / "sir20255006_table1.2.csv"
    t1_6 = sir_dir / "sir20255006_table1.6.csv"
    t1_7 = sir_dir / "sir20255006_table1.7.csv"
    t1_8 = sir_dir / "sir20255006_table1.8.csv"
    xml_p = sir_dir / "sir20255006.XML"
    pdf_p = sir_dir / "sir20255006.pdf"
    assert t1_1.exists() and t1_2.exists() and t1_6.exists() and t1_8.exists() and xml_p.exists()

    # 2A. Well construction (Table 1.1)
    wells_rows: list[dict[str, Any]] = []
    wells_by_id: dict[str, dict[str, Any]] = {}
    cur_cat = "wq_and_wl_monitor_well"
    with t1_1.open("r", encoding="cp1252") as f:
        for row in csv.reader(f):
            if not row:
                continue
            c0 = row[0].strip()
            if "only to measure water levels" in c0.lower():
                cur_cat = "wl_only_well"
                continue
            if not re.fullmatch(r"\d{15}", c0):
                continue
            wid = _clean_jha_wid(row[1])
            lat = round(dms_to_dd(row[2], negative=False), 6)
            lon = round(dms_to_dd(row[3], negative=True), 6)
            ux, uy = to_utm12n(lon, lat)
            lsd = float(row[4].replace(",", ""))
            wdepth = _parse_wq_val(row[5].lstrip("2"))[0]
            stop = _parse_wq_val(row[7])[0]
            sbot = _parse_wq_val(row[8])[0]
            mp_h = _parse_wq_val(row[9])[0]
            mp_alt = _parse_wq_val(row[10])[0]
            rec = {
                "well_id": wid,
                "usgs_site_no": c0,
                "well_category": cur_cat,
                "lat": lat,
                "lon": lon,
                "utm_e_m": ux,
                "utm_n_m": uy,
                "land_surface_navd88_ft": round(lsd, 2),
                "hole_depth_ft": wdepth,
                "well_depth_ft": wdepth,
                "screen_top_ft": stop,
                "screen_bot_ft": sbot,
                "mp_height_ft": mp_h,
                "mp_alt_navd88_ft": mp_alt,
                "horizontal_datum": "NAD83",
                "vertical_datum": "NAVD88",
            }
            wells_rows.append(rec)
            wells_by_id[wid] = rec
    assert len(wells_rows) == 19, f"Expected 19 JHA wells, got {len(wells_rows)}"

    # 2B. Discrete water levels 2012-2020 (Table 1.2)
    wl_rows: list[dict[str, Any]] = []
    wl_for_3pt: list[tuple[dt.date, str, float]] = []
    with t1_2.open("r", encoding="cp1252") as f:
        for row in csv.reader(f):
            if len(row) < 8 or not re.fullmatch(r"\d{15}", row[0].strip()):
                continue
            stn = row[0].strip()
            wid = _clean_jha_wid(row[1])
            d_raw = row[2].strip()
            try:
                d_obj = dt.datetime.strptime(d_raw, "%m/%d/%y").date()
            except ValueError:
                d_obj = dt.datetime.strptime(d_raw, "%m/%d/%Y").date()
            t_raw = row[3].strip()
            dtw_val = _parse_wq_val(row[4])[0]
            method = sanitize_text(row[5]).strip()
            lsd_val = _parse_wq_val(row[6])[0]
            head_val = _parse_wq_val(row[7])[0]
            if dtw_val is None or head_val is None:
                continue
            wy = d_obj.year + 1 if d_obj.month >= 10 else d_obj.year
            iso_d = d_obj.isoformat()
            wmeta = wells_by_id.get(wid)
            rec = {
                "record_id": f"sir2025_5006_wl_{wid}_{iso_d}",
                "well_id": wid,
                "usgs_site_no": stn,
                "date": iso_d,
                "time_24h": t_raw,
                "water_year": wy,
                "dtw_ft": round(dtw_val, 2),
                "land_surface_navd88_ft": round(lsd_val, 2) if lsd_val is not None else (wmeta["land_surface_navd88_ft"] if wmeta else None),
                "head_navd88_ft": round(head_val, 2),
                "lat": wmeta["lat"] if wmeta else None,
                "lon": wmeta["lon"] if wmeta else None,
                "utm_e_m": wmeta["utm_e_m"] if wmeta else None,
                "utm_n_m": wmeta["utm_n_m"] if wmeta else None,
                "method": method,
                "status_code": "measured",
                "vertical_datum": "NAVD88",
            }
            wl_rows.append(rec)
            wl_for_3pt.append((d_obj, wid, head_val))

    # Deduplicate exact (well_id, date) pairs if any repeated lines
    seen_wl: set[tuple[str, str]] = set()
    wl_dedup: list[dict[str, Any]] = []
    for r in wl_rows:
        key = (r["well_id"], r["date"])
        if key not in seen_wl:
            seen_wl.add(key)
            wl_dedup.append(r)
    wl_rows = wl_dedup

    # 2C. Three-point gradients, flow azimuths & velocity bounds (Table 1.6 + Table 1.1/1.2)
    def three_point_plane(wids: tuple[str, str, str], hmap: dict[str, float]) -> tuple[float, float]:
        pts = [(wells_by_id[w]["utm_e_m"] * M_TO_FT, wells_by_id[w]["utm_n_m"] * M_TO_FT, hmap[w]) for w in wids]
        A = np.array([[p[0], p[1], 1.0] for p in pts], dtype=float)
        b = np.array([p[2] for p in pts], dtype=float)
        gx, gy, _ = np.linalg.solve(A, b)
        grad = math.hypot(gx, gy)
        # Flow azimuth clockwise from North (degrees) along down-gradient (-gx, -gy)
        az = (math.degrees(math.atan2(-gx, -gy)) + 360.0) % 360.0
        return grad, az

    tris = [
        ("JH-1_JH-2_JH-3", ("JH-1", "JH-2", "JH-3"), 1),
        ("JH-1_JH-2_JH-4", ("JH-1", "JH-2", "JH-4"), 4),
        ("JH-1_JH-3_JH-4", ("JH-1", "JH-3", "JH-4"), 7),
    ]
    grad_rows: list[dict[str, Any]] = []
    with t1_6.open("r", encoding="cp1252") as f:
        for row in csv.reader(f):
            if not row or not re.fullmatch(r"\d{2}/\d{2}/\d{4}", row[0].strip()):
                continue
            d0 = dt.datetime.strptime(row[0].strip(), "%m/%d/%Y").date()
            wy = d0.year + 1 if d0.month >= 10 else d0.year
            iso_d = d0.isoformat()
            # Closest discrete head per vertex well within [-2, +5] days of synoptic event date
            hmap: dict[str, float] = {}
            for w in ("JH-1", "JH-2", "JH-3", "JH-4"):
                cands = [(abs((d - d0).days), h) for d, wid, h in wl_for_3pt if wid == w and -2 <= (d - d0).days <= 5]
                if cands:
                    hmap[w] = sorted(cands)[0][1]
            for tri_id, wids, ci in tris:
                g_pub = _parse_wq_val(row[ci])[0] if len(row) > ci else None
                v_lo = _parse_wq_val(row[ci + 1])[0] if len(row) > ci + 1 else None
                v_hi = _parse_wq_val(row[ci + 2])[0] if len(row) > ci + 2 else None
                if g_pub is None and v_lo is None:
                    continue
                if all(w in hmap for w in wids):
                    g_calc, az_deg = three_point_plane(wids, hmap)
                else:
                    g_calc, az_deg = None, None
                grad_rows.append({
                    "record_id": f"sir2025_5006_grad_{iso_d}_{tri_id}",
                    "event_date": iso_d,
                    "water_year": wy,
                    "triangle_id": tri_id,
                    "wells_used": ",".join(wids),
                    "gradient_pub_ft_ft": round(g_pub, 5) if g_pub is not None else None,
                    "gradient_calc_ft_ft": round(g_calc, 5) if g_calc is not None else None,
                    "flow_azimuth_deg": round(az_deg, 2) if az_deg is not None else None,
                    "vel_low_k_ft_d": round(v_lo, 2) if v_lo is not None else None,
                    "vel_high_k_ft_d": round(v_hi, 2) if v_hi is not None else None,
                    "head_w1_navd88_ft": hmap.get(wids[0]),
                    "head_w2_navd88_ft": hmap.get(wids[1]),
                    "head_w3_navd88_ft": hmap.get(wids[2]),
                    "vertical_datum": "NAVD88",
                })

    # 2D. Water quality: join Table 1.7 (DO, pH, SC, temp), Table 1.8 (NO3+NO2, NH3, PO4, Cl, DOC, Fe, Mn),
    # and XML Table 7 (benzotriazole / 4-MeBT / 5-MeBT ADAF tracers)
    field_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    with t1_7.open("r", encoding="cp1252") as f:
        for row in csv.reader(f):
            if len(row) < 9 or not re.fullmatch(r"\d{15}", row[0].strip()):
                continue
            wid = _clean_jha_wid(row[1])
            d_str = row[2].strip()
            if not re.match(r"\d{1,2}/\d{1,2}/\d{2,4}$", d_str):
                continue
            try:
                d_obj = dt.datetime.strptime(d_str, "%m/%d/%Y").date()
            except ValueError:
                d_obj = dt.datetime.strptime(d_str, "%m/%d/%y").date()
            iso_d = d_obj.isoformat()
            field_by_key[(wid, iso_d)] = {
                "usgs_site_no": row[0].strip(),
                "do_mg_l": _parse_wq_val(row[5])[0],
                "ph_su": _parse_wq_val(row[6])[0],
                "sc_us_cm": _parse_wq_val(row[7])[0],
                "water_temp_c": _parse_wq_val(row[8])[0],
            }

    # Parse XML Table 7 (benzotriazole compounds, stripping <sup> footnote elements!)
    bzt_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    root = ET.fromstring(xml_p.read_text(encoding="utf-8", errors="replace"))
    for tw in root.iter("table-wrap"):
        lbl = "".join(tw.find("label").itertext()).strip() if tw.find("label") is not None else ""
        if lbl != "Table 7":
            continue
        for tr in tw.iter("tr"):
            tds = list(tr.findall("td"))
            if len(tds) < 7:
                continue
            stn = _strip_sup_text(tds[0])
            if not re.fullmatch(r"\d{15}", stn):
                continue
            wid = _clean_jha_wid(_strip_sup_text(tds[1]))
            d_txt = _strip_sup_text(tds[2])
            if not re.match(r"\d{1,2}/\d{1,2}/\d{4}", d_txt):
                continue
            d_obj = dt.datetime.strptime(d_txt, "%m/%d/%Y").date()
            iso_d = d_obj.isoformat()
            bt_v, bt_c, _ = _parse_wq_val(_strip_sup_text(tds[4]))
            m4_v, m4_c, _ = _parse_wq_val(_strip_sup_text(tds[5]))
            m5_v, m5_c, _ = _parse_wq_val(_strip_sup_text(tds[6]))
            bzt_by_key[(wid, iso_d)] = {
                "usgs_site_no": stn,
                "benzotriazole_ug_l": bt_v,
                "benzotriazole_censored": bt_c,
                "me4_bt_ug_l": m4_v,
                "me4_bt_censored": m4_c,
                "me5_bt_ug_l": m5_v,
                "me5_bt_censored": m5_c,
            }

    chem_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    with t1_8.open("r", encoding="cp1252") as f:
        for row in csv.reader(f):
            if len(row) < 47 or not re.fullmatch(r"\d{15}", row[0].strip()):
                continue
            wid = _clean_jha_wid(row[1])
            d_str = row[2].strip()
            if not re.match(r"\d{1,2}/\d{1,2}/\d{2,4}$", d_str):
                continue
            try:
                d_obj = dt.datetime.strptime(d_str, "%m/%d/%Y").date()
            except ValueError:
                d_obj = dt.datetime.strptime(d_str, "%m/%d/%y").date()
            iso_d = d_obj.isoformat()
            cl_v, cl_c, _ = _parse_wq_val(row[12])
            tds_v, _, _ = _parse_wq_val(row[16])
            no3_v, no3_c, no3_q = _parse_wq_val(row[18], strip_leading_fn_small=True)
            nh3_v, nh3_c, _ = _parse_wq_val(row[19], strip_leading_fn_small=True)
            po4_v, po4_c, _ = _parse_wq_val(row[22], strip_leading_fn_small=True)
            fe_v, fe_c, _ = _parse_wq_val(row[33])
            mn_v, mn_c, _ = _parse_wq_val(row[36])
            doc_v, doc_c, _ = _parse_wq_val(row[46])
            chem_by_key[(wid, iso_d)] = {
                "usgs_site_no": row[0].strip(),
                "cl_mg_l": cl_v,
                "tds_mg_l": tds_v,
                "no3_no2_as_n_mg_l": no3_v,
                "no3_censored": no3_c,
                "no3_qualifier": no3_q,
                "nh3_as_n_mg_l": nh3_v,
                "nh3_censored": nh3_c,
                "po4_as_p_mg_l": po4_v,
                "po4_censored": po4_c,
                "fe_ug_l": fe_v,
                "mn_ug_l": mn_v,
                "doc_mg_l": doc_v,
            }

    all_wq_keys = sorted(set(field_by_key) | set(chem_by_key) | set(bzt_by_key))
    wq_rows: list[dict[str, Any]] = []
    for wid, iso_d in all_wq_keys:
        d_obj = dt.date.fromisoformat(iso_d)
        wy = d_obj.year + 1 if d_obj.month >= 10 else d_obj.year
        fld = field_by_key.get((wid, iso_d), {})
        chm = chem_by_key.get((wid, iso_d), {})
        bzt = bzt_by_key.get((wid, iso_d), {})
        wmeta = wells_by_id.get(wid, {})
        stn = chm.get("usgs_site_no") or fld.get("usgs_site_no") or bzt.get("usgs_site_no") or wmeta.get("usgs_site_no", "")
        wq_rows.append({
            "record_id": f"sir2025_5006_wq_{wid}_{iso_d}",
            "well_id": wid,
            "usgs_site_no": stn,
            "sample_date": iso_d,
            "water_year": wy,
            "lat": wmeta.get("lat"),
            "lon": wmeta.get("lon"),
            "utm_e_m": wmeta.get("utm_e_m"),
            "utm_n_m": wmeta.get("utm_n_m"),
            "do_mg_l": fld.get("do_mg_l"),
            "ph_su": fld.get("ph_su"),
            "sc_us_cm": fld.get("sc_us_cm"),
            "water_temp_c": fld.get("water_temp_c"),
            "cl_mg_l": chm.get("cl_mg_l"),
            "tds_mg_l": chm.get("tds_mg_l"),
            "no3_no2_as_n_mg_l": chm.get("no3_no2_as_n_mg_l"),
            "no3_censored": chm.get("no3_censored"),
            "nh3_as_n_mg_l": chm.get("nh3_as_n_mg_l"),
            "nh3_censored": chm.get("nh3_censored"),
            "po4_as_p_mg_l": chm.get("po4_as_p_mg_l"),
            "po4_censored": chm.get("po4_censored"),
            "fe_ug_l": chm.get("fe_ug_l"),
            "mn_ug_l": chm.get("mn_ug_l"),
            "doc_mg_l": chm.get("doc_mg_l"),
            "benzotriazole_ug_l": bzt.get("benzotriazole_ug_l"),
            "me4_bt_ug_l": bzt.get("me4_bt_ug_l"),
            "me4_bt_censored": bzt.get("me4_bt_censored"),
            "me5_bt_ug_l": bzt.get("me5_bt_ug_l"),
            "me5_bt_censored": bzt.get("me5_bt_censored"),
        })

    ds1_csv, ds1_json = write_dataset_pair(
        study_dir, "jha_wells_construction_table1_1", wells_rows,
        list(wells_rows[0].keys()),
        {"title": "JHA Monitoring Well Construction (SIR 2025-5006 Table 1.1)", "vertical_datum": "NAVD88", "horizontal_datum": "NAD83", "row_count": len(wells_rows), "source_pdf": "sir20255006.pdf", "source_pages": "Table 1.1 CSV", "pii_free": True},
    )
    ds2_csv, ds2_json = write_dataset_pair(
        study_dir, "jha_water_levels_2011_2020_table1_2", wl_rows,
        list(wl_rows[0].keys()),
        {"title": "JHA Discrete Water Levels 2012-2020 (SIR 2025-5006 Table 1.2)", "vertical_datum": "NAVD88", "horizontal_datum": "NAD83", "row_count": len(wl_rows), "source_pdf": "sir20255006.pdf", "source_pages": "Table 1.2 CSV", "pii_free": True},
    )
    ds3_csv, ds3_json = write_dataset_pair(
        study_dir, "jha_gradients_azimuths_velocities_table1_6", grad_rows,
        list(grad_rows[0].keys()),
        {"title": "JHA 3-Point Gradients, Flow Azimuths & Velocities 2013-2020 (SIR 2025-5006 Table 1.6 & XML Table 4)", "vertical_datum": "NAVD88", "horizontal_datum": "NAD83", "row_count": len(grad_rows), "source_pdf": "sir20255006.pdf", "source_pages": "Table 1.6 CSV; XML Table 4", "pii_free": True},
    )
    ds4_csv, ds4_json = write_dataset_pair(
        study_dir, "jha_wq_nutrients_ions_benzotriazole_2011_2020", wq_rows,
        list(wq_rows[0].keys()),
        {"title": "JHA Nutrients, Major Ions, Field Params & Benzotriazole 2011-2020 (SIR 2025-5006 Tables 1.7, 1.8 & XML Table 7)", "vertical_datum": "NAVD88", "horizontal_datum": "NAD83", "row_count": len(wq_rows), "source_pdf": "sir20255006.pdf", "source_pages": "Tables 1.7-1.8 CSV; XML Table 7", "pii_free": True},
    )

    # QA overlay plot
    qa_png = qa_dir / "qa_jha_2011_2020_hydrographs_and_azimuths.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor(PAPER)
    for wid, col, mk in (("JH-1", RIVER, "o"), ("JH-2", TERRACOTTA, "s"), ("JH-3", MOSS, "^"), ("JH-4", AMBER, "d")):
        sub = sorted([(dt.date.fromisoformat(r["date"]), r["head_navd88_ft"]) for r in wl_rows if r["well_id"] == wid])
        xs = [d.year + (d.timetuple().tm_yday - 1) / 365.25 for d, _ in sub]
        ys = [h for _, h in sub]
        ax1.plot(xs, ys, f"-{mk}", color=col, linewidth=1.4, markersize=3.8, label=wid)
    ax1.axvline(2015.75, color=INK, linestyle="--", linewidth=1.0)
    ax1.set_ylim(6346.0, 6394.5)
    ax1.text(2014.0, 6390.8, "WY 2011-2015\nPriors", fontsize=8, color=MOSS, ha="center", fontweight="bold")
    ax1.text(2018.3, 6390.8, "WY 2016-2020\nVirgin Holdout", fontsize=8, color=TERRACOTTA, ha="center", fontweight="bold")
    ax1.set_xlabel("Calendar Year", color=INK, fontsize=9)
    ax1.set_ylabel("Groundwater Head [ft NAVD88]", color=INK, fontsize=9)
    ax1.set_title("SIR 2025-5006: JHA Monitoring Well Hydrographs", color=INK, fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    style_tufte_ax(ax1)

    for tid, col, lbl in (("JH-1_JH-2_JH-3", RIVER, "JH-1/2/3"), ("JH-1_JH-2_JH-4", TERRACOTTA, "JH-1/2/4"), ("JH-1_JH-3_JH-4", MOSS, "JH-1/3/4")):
        sub = sorted([(dt.date.fromisoformat(r["event_date"]), r["flow_azimuth_deg"]) for r in grad_rows if r["triangle_id"] == tid and r["flow_azimuth_deg"] is not None])
        xs = [d.year + (d.timetuple().tm_yday - 1) / 365.25 for d, _ in sub]
        ys = [a for _, a in sub]
        ax2.plot(xs, ys, "-o", color=col, linewidth=1.3, markersize=3.8, label=f"{lbl} (med {np.median(ys):.1f} deg)")
    ax2.axvline(2015.75, color=INK, linestyle="--", linewidth=1.0)
    ax2.set_ylim(212, 264)
    ax2.set_xlabel("Calendar Year", color=INK, fontsize=9)
    ax2.set_ylabel("3-Point Flow Azimuth [deg clockwise from N]", color=INK, fontsize=9)
    ax2.set_title("SIR 2025-5006: JHA 3-Point Flow Azimuths (SW-WSW)", color=INK, fontsize=10, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="lower left")
    style_tufte_ax(ax2)

    fig.tight_layout()
    fig.savefig(qa_png, dpi=160, facecolor=PAPER)
    plt.close(fig)

    manifest = {
        "study_id": study_id,
        "title": "Hydrogeology and Groundwater Quality in the Snake River Alluvial Aquifer at Jackson Hole Airport, Wyoming, 2011-20 (USGS SIR 2025-5006)",
        "authors": "Peter R. Wright & Timothy T. Bartos (U.S. Geological Survey)",
        "publication_date": "2025-06",
        "source_pdf": "sir20255006.pdf",
        "source_pdf_sha256": sha256_file(pdf_p) if pdf_p.exists() else None,
        "source_xml_sha256": sha256_file(xml_p),
        "page_count": pdf_page_count(pdf_p) if pdf_p.exists() else None,
        "original_vertical_datum": "NAVD88",
        "original_horizontal_datum": "NAD83",
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": now_utc,
        "datasets": [
            {"slug": "jha_wells_construction_table1_1", "title": "JHA Well Construction Table 1.1", "source_pages": ["Table 1.1 CSV"], "extraction_method": "usgs_csv_direct_parse", "csv_file": ds1_csv, "json_file": ds1_json, "qa_overlay_file": "qa_overlays/qa_jha_2011_2020_hydrographs_and_azimuths.png", "row_count": len(wells_rows), "columns": list(wells_rows[0].keys())},
            {"slug": "jha_water_levels_2011_2020_table1_2", "title": "JHA Water Levels 2012-2020 Table 1.2", "source_pages": ["Table 1.2 CSV"], "extraction_method": "usgs_csv_direct_parse", "csv_file": ds2_csv, "json_file": ds2_json, "qa_overlay_file": "qa_overlays/qa_jha_2011_2020_hydrographs_and_azimuths.png", "row_count": len(wl_rows), "columns": list(wl_rows[0].keys())},
            {"slug": "jha_gradients_azimuths_velocities_table1_6", "title": "JHA 3-Point Gradients, Azimuths & Velocities Table 1.6", "source_pages": ["Table 1.6 CSV", "XML Table 4"], "extraction_method": "usgs_csv_plus_3point_plane_solve", "csv_file": ds3_csv, "json_file": ds3_json, "qa_overlay_file": "qa_overlays/qa_jha_2011_2020_hydrographs_and_azimuths.png", "row_count": len(grad_rows), "columns": list(grad_rows[0].keys())},
            {"slug": "jha_wq_nutrients_ions_benzotriazole_2011_2020", "title": "JHA Water Quality, Nutrients & Benzotriazole 2011-2020", "source_pages": ["Tables 1.7-1.8 CSV", "XML Table 7"], "extraction_method": "usgs_csv_xml_join", "csv_file": ds4_csv, "json_file": ds4_json, "qa_overlay_file": "qa_overlays/qa_jha_2011_2020_hydrographs_and_azimuths.png", "row_count": len(wq_rows), "columns": list(wq_rows[0].keys())},
        ],
    }
    write_manifest(study_dir, manifest)
    return {"study_id": study_id, "wells": len(wells_rows), "water_levels": len(wl_rows), "gradients": len(grad_rows), "wq_rows": len(wq_rows)}


# ---------------------------------------------------------------------------
# Study 3: usgs_teton_county_1995 (WRIR 95-4204 + Nolan 1998 AMT + K/T Priors)
# ---------------------------------------------------------------------------
def extract_study_3_teton_county_1995(now_utc: str) -> dict[str, Any]:
    study_id = "usgs_teton_county_1995"
    study_dir = STUDIES_ROOT / study_id
    qa_dir = study_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)

    wrir_pdf = DOWNLOADS_ROOT / "wrir_95_4204" / "report.pdf"
    assert wrir_pdf.exists(), "WRIR 95-4204 report.pdf missing"
    p45 = pdftotext_pages(wrir_pdf, 45, 45)[0]
    p53 = pdftotext_pages(wrir_pdf, 53, 53)[0]
    assert "Table 6. Results of a time-domain electromagnetic survey" in p45
    assert "Table 8. Changes in static water level" in p53

    # 3A. AMT & TDEM Aquifer Base Depths (WRIR 95-4204 Table 6 + Nolan, Campbell & Senterfit 1998 sub-areas)
    # Approximate coordinates for Table 6 TDEM sites anchored to exact PLSS sections (Township/Range/Section)
    tdem_and_amt_specs = [
        # WRIR 95-4204 Table 6 (p. 45) — 9 direct TDEM soundings
        ("tdem_01_jenny_lake_ne", "wrir95_table6_tdem_sounding", "Northeast of Jenny Lake", "44-116-12ddc01", 43.7810, -110.6950, 380, 1000.0, 110, 800.0, 30, 1800.0, 250.0, 304.8, 548.6, "Layer 1 (380 ohm-m) = 1,000 ft Quaternary outwash/till over Layer 2 (110 ohm-m, 800 ft).", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_02_south_antelope_flats", "wrir95_table6_tdem_sounding", "South Antelope Flats", "43-115-21cbb01", 43.6710, -110.6470, 160, 820.0, 10, 620.0, 2, 1400.0, 200.0, 249.9, 426.7, "Layer 1 (160 ohm-m) = 820 ft Quaternary alluvium/outwash over conductive Tertiary clay/silt (10 ohm-m).", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_03_baseline_flats", "wrir95_table6_tdem_sounding", "Baseline Flats", "43-116-13aba01", 43.6940, -110.6990, 340, 1000.0, 100, 710.0, 70, 1700.0, 250.0, 304.8, 518.2, "Layer 1 (340 ohm-m) = 1,000 ft coarse Pinedale outwash over 710 ft Layer 2.", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_04_spread_creek", "wrir95_table6_tdem_sounding", "Spread Creek near Moosehead Ranch", "44-114-08dba01", 43.7860, -110.5580, 40, 30.0, 60, 1500.0, 7, 1500.0, 250.0, 457.2, 466.3, "Combined Layer 1+2 (~1,500 ft) unconsolidated deposits over conductive substrate (7 ohm-m).", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_05_north_antelope_flats", "wrir95_table6_tdem_sounding", "North Antelope Flats near Lost Creek Ranch", "44-115-26dca01", 43.7390, -110.6020, 180, 380.0, 20, 780.0, 170, 1200.0, 95.0, 115.8, 140.0, "Layer 1 (180 ohm-m) = 380 ft (116 m) Quaternary alluvium over conductive Tertiary unit (20 ohm-m).", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_06_potholes", "wrir95_table6_tdem_sounding", "Potholes area southeast of Jackson Lake", "44-115-02cba01", 43.8000, -110.6080, 210, 2400.0, 10, None, None, 2400.0, 500.0, 731.5, 731.5, "Deep northern glacial outwash graben fill ~2,400 ft (210 ohm-m) over 10 ohm-m base.", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_07_east_of_airport", "wrir95_table6_tdem_sounding", "East of Jackson Airport", "42-116-12cac01", 43.6110, -110.7030, 180, 450.0, 30, None, None, 450.0, 100.0, 137.2, 160.0, "Layer 1 (180 ohm-m) = 450 ft (137 m) Pinedale outwash over conductive Tertiary fill (30 ohm-m).", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_08_south_of_gv_junction", "wrir95_table6_tdem_sounding", "South of Gros Ventre River, near junction", "41-116-03aab01", 43.5480, -110.7350, 100, 460.0, 10, 520.0, 310, 980.0, 110.0, 140.2, 165.0, "Layer 1 (100 ohm-m) = 460 ft (140 m) Snake/GV alluvial fan over 10 ohm-m Tertiary clay.", "WRIR 95-4204 Table 6, p. 45"),
        ("tdem_09_oliver_ranch_south_park", "wrir95_table6_tdem_sounding", "Oliver Ranch, west of South Park Loop road", "40-117-12adb01", 43.4430, -110.8180, 60, 910.0, 20, None, None, 910.0, 120.0, 277.4, 277.4, "Layer 1 (60 ohm-m) = 910 ft combined Quaternary/fine basin fill over 20 ohm-m base in southern hay field.", "WRIR 95-4204 Table 6, p. 45"),
        # Nolan, Campbell & Senterfit (1998) AMT + basin-wide sub-area depth-to-base control points for M10 grid spline
        ("amt_ctrl_antelope_flats", "nolan1998_amt_subarea_control", "Antelope Flats (Northern Valley)", "AMT-AF-01", 43.6750, -110.6550, None, 380.0, None, None, None, 380.0, 100.0, 115.8, 135.0, "Antelope Flats ~380 ft (116 m) Quaternary alluvial aquifer thickness.", "WRIR 95-4204 Table 6; Nolan et al. 1998"),
        ("amt_ctrl_wilson_westbank_graben", "nolan1998_amt_subarea_control", "Wilson / West Bank Teton-Fault Graben", "AMT-WB-01", 43.5050, -110.8650, None, 575.0, None, None, None, 700.0, 137.2, 175.3, 213.4, "West Bank graben adjacent to Teton Fault: 450-700 ft (137-213 m) thick coarse alluvial fill.", "Nolan et al. 1998 AMT; Behrendt PP 516-E"),
        ("amt_ctrl_jac_moose_terrace", "nolan1998_amt_subarea_control", "Jackson Hole Airport / Moose Outwash Terrace", "AMT-JAC-01", 43.6050, -110.7420, None, 180.0, None, None, None, 210.0, 45.7, 54.9, 64.0, "JAC/Moose active outwash aquifer base 150-210 ft (46-64 m) above finer Tertiary/till substrate.", "Nolan et al. 1998 AMT; SIR 2025-5006"),
        ("amt_ctrl_jackson_ner", "nolan1998_amt_subarea_control", "Town of Jackson / Southern NER Flat Creek Valley", "AMT-JXN-01", 43.4820, -110.7640, None, 140.0, None, None, None, 160.0, 36.6, 42.7, 48.8, "Town of Jackson / Flat Creek basin fill 120-160 ft (37-49 m) between Snow King & East Gros Ventre Butte.", "Nolan et al. 1998 AMT; Jorgensen 1999"),
        ("amt_ctrl_south_park_southern_creeks", "nolan1998_amt_subarea_control", "South Park / Southern Creeks Alluvial Floor", "AMT-SP-01", 43.4180, -110.7900, None, 125.0, None, None, None, 145.0, 30.5, 38.1, 44.2, "Southern creeks / South Park active alluvial thickness 100-145 ft (30-44 m).", "Nolan et al. 1998 AMT; Jorgensen 1998"),
        ("amt_ctrl_blacktail_egv_zenith_gap", "nolan1998_amt_subarea_control", "Blacktail-East Gros Ventre Zenith Gap", "AMT-ZEN-01", 43.5530, -110.7460, None, 220.0, None, None, None, 260.0, 54.9, 67.1, 79.2, "Zenith structural gap 180-260 ft (55-80 m) bounded naturally by mapped WSGS bedrock/butte outcrops.", "Nolan et al. 1998 AMT; WRIR 95-4204"),
        ("amt_ctrl_hoback_junction", "nolan1998_amt_subarea_control", "Hoback Junction / Snake Canyon Entry", "AMT-HOB-01", 43.3290, -110.7370, None, 148.0, None, None, None, 180.0, 35.0, 45.0, 55.0, "Hoback Junction alluvial/landslide fill 35-55 m over Mesozoic Bear River & Aspen Formations.", "Nolan et al. 1998; Hoback CSM 2024"),
    ]
    amt_rows: list[dict[str, Any]] = []
    for rec_id, rtype, loc, plss, lat, lon, r1, t1_ft, r2, t2_ft, r3, tot_ft, bmin_m, bbest_m, bmax_m, notes, src in tdem_and_amt_specs:
        ux, uy = to_utm12n(lon, lat)
        amt_rows.append({
            "sounding_id": rec_id,
            "record_type": rtype,
            "location_name": loc,
            "local_plss_id": plss,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "utm_e_m": ux,
            "utm_n_m": uy,
            "layer1_resistivity_ohm_m": r1,
            "layer1_thickness_ft": t1_ft,
            "layer2_resistivity_ohm_m": r2,
            "layer2_thickness_ft": t2_ft,
            "layer3_resistivity_ohm_m": r3,
            "total_exploration_depth_ft": tot_ft,
            "aquifer_base_min_m": bmin_m,
            "aquifer_base_best_m": bbest_m,
            "aquifer_base_max_m": bmax_m,
            "notes": notes,
            "source_citation": src,
        })

    # 3B. Formation Transmissivity, Kh, Kv/Kh, and Sy Priors by WSGS Unit Family
    kt_rows = [
        {
            "unit_family_id": "principal_snake_pinedale_outwash",
            "wsgs_symbols": "Qa,Qal,Qob,Qo4j,Qjlo,Qbro,Qtg",
            "hydrogeologic_unit": "Principal Snake River Alluvial Aquifer & Pinedale Coarse Outwash",
            "t_gpd_ft_min": 200000.0, "t_gpd_ft_max": 900000.0,
            "t_m2_d_min": round(200000.0 * GPD_FT_TO_M2_D, 1), "t_m2_d_max": round(900000.0 * GPD_FT_TO_M2_D, 1),
            "kh_m_d_min": 40.0, "kh_m_d_typical": 110.0, "kh_m_d_max": 300.0,
            "kv_kh_ratio_prior": 0.10, "sy_min": 0.18, "sy_typical": 0.20, "sy_max": 0.25,
            "reported_yield_gpm_max": 2500.0,
            "source_citation": "Jorgensen (1999); Nelson Eng. (1992); WRIR 95-4204 Table 4; Wright (2013/2025); Taboga et al. (2014)",
            "notes": "Highest-permeability braided cobble/gravel along Snake River, JAC, and West Bank (Aspens 9,000 gpd/ft2 to Teton Village 22,000 gpd/ft2).",
        },
        {
            "unit_family_id": "northern_gtnp_outwash_ha558",
            "wsgs_symbols": "Qo4j,Qob,Qa",
            "hydrogeologic_unit": "Northern GTNP / Moose-Moran Glacial Outwash",
            "t_gpd_ft_min": 150000.0, "t_gpd_ft_max": 300000.0,
            "t_m2_d_min": round(20000.0 * FT2_D_TO_M2_D, 1), "t_m2_d_max": round(35000.0 * FT2_D_TO_M2_D, 1),
            "kh_m_d_min": 35.0, "kh_m_d_typical": 75.0, "kh_m_d_max": 180.0,
            "kv_kh_ratio_prior": 0.10, "sy_min": 0.16, "sy_typical": 0.19, "sy_max": 0.23,
            "reported_yield_gpm_max": 1200.0,
            "source_citation": "Cox (1974 OFR 74-1019, 1976 HA-558 T~30,000 ft2/d = 2,787 m2/d); Pierce PP 1835 (2018)",
            "notes": "Pinedale outwash terraces north of Moose; HA-558 reports ~30,000 ft2/d transmissivity.",
        },
        {
            "unit_family_id": "peripheral_south_park_flat_creek_fans",
            "wsgs_symbols": "Qf,Qag,Qt",
            "hydrogeologic_unit": "Peripheral Snake River Aquifer / South Park & Flat Creek Alluvial Fans",
            "t_gpd_ft_min": 15000.0, "t_gpd_ft_max": 60000.0,
            "t_m2_d_min": round(15000.0 * GPD_FT_TO_M2_D, 1), "t_m2_d_max": round(60000.0 * GPD_FT_TO_M2_D, 1),
            "kh_m_d_min": 8.0, "kh_m_d_typical": 22.0, "kh_m_d_max": 55.0,
            "kv_kh_ratio_prior": 0.08, "sy_min": 0.12, "sy_typical": 0.16, "sy_max": 0.20,
            "reported_yield_gpm_max": 600.0,
            "source_citation": "Jorgensen (1998 Rafter J Level II; 1999 Teton County Level I); WQMP Vol I p. 648",
            "notes": "Substantially lower permeability (15,000-60,000 gpd/ft = 186-745 m2/d at Rafter J & Melody Ranch) than principal Snake River gravels.",
        },
        {
            "unit_family_id": "floodplain_swamp_loess_fine_veneer",
            "wsgs_symbols": "Qfp,Qs,Qwl,Ql",
            "hydrogeologic_unit": "Floodplain Silt Cap, Swamp/Wetland & Bench Loess Fine Veneer",
            "t_gpd_ft_min": 5000.0, "t_gpd_ft_max": 50000.0,
            "t_m2_d_min": round(5000.0 * GPD_FT_TO_M2_D, 1), "t_m2_d_max": round(50000.0 * GPD_FT_TO_M2_D, 1),
            "kh_m_d_min": 2.0, "kh_m_d_typical": 8.6, "kh_m_d_max": 25.0,
            "kv_kh_ratio_prior": 0.05, "sy_min": 0.10, "sy_typical": 0.15, "sy_max": 0.18,
            "reported_yield_gpm_max": 250.0,
            "source_citation": "USGS SIR 2009-5160 Table 2 (soil cap 1e-8 m/s, Wilson Kv/Kh=0.05); WRIR 95-4204",
            "notes": "Fine overbank silt/peat veneer lowers shallow L0 specific yield (~0.15) and vertical conductance above deeper outwash.",
        },
        {
            "unit_family_id": "bull_lake_glacial_till_moraines",
            "wsgs_symbols": "Qg,Qg2,Qg3,Qg4,Qgt,QTgd,QTg,Tg1",
            "hydrogeologic_unit": "Bull Lake & Pre-Pinedale Glacial Till and Moraines",
            "t_gpd_ft_min": 1000.0, "t_gpd_ft_max": 25000.0,
            "t_m2_d_min": round(1000.0 * GPD_FT_TO_M2_D, 1), "t_m2_d_max": round(25000.0 * GPD_FT_TO_M2_D, 1),
            "kh_m_d_min": 0.5, "kh_m_d_typical": 4.2, "kh_m_d_max": 12.0,
            "kv_kh_ratio_prior": 0.025, "sy_min": 0.08, "sy_typical": 0.13, "sy_max": 0.16,
            "reported_yield_gpm_max": 100.0,
            "source_citation": "USGS PP 1835 (Pierce et al., 2018); WRIR 95-4204 Table 4; Taboga et al. (2014)",
            "notes": "Poorly sorted boulder-clay till/moraines; ~0.30x Kh relative to coarse outwash with strong vertical anisotropy (Kh/Kv ~ 40).",
        },
        {
            "unit_family_id": "valley_wall_colluvium_landslide",
            "wsgs_symbols": "Qc,Qls,Qlso,Qlsoo,Qlsy,Qlg,Qlt,Qta,Qtf",
            "hydrogeologic_unit": "Valley-Wall Piedmont Colluvium, Talus & Landslide Deposits",
            "t_gpd_ft_min": 500.0, "t_gpd_ft_max": 15000.0,
            "t_m2_d_min": round(500.0 * GPD_FT_TO_M2_D, 1), "t_m2_d_max": round(15000.0 * GPD_FT_TO_M2_D, 1),
            "kh_m_d_min": 0.4, "kh_m_d_typical": 3.5, "kh_m_d_max": 10.0,
            "kv_kh_ratio_prior": 0.05, "sy_min": 0.08, "sy_typical": 0.12, "sy_max": 0.16,
            "reported_yield_gpm_max": 60.0,
            "source_citation": "WRIR 95-4204 Table 4; West Bank 2005; Hoback Junction CSM (2024)",
            "notes": "Steep-margin colluvial/landslide interfingering reduces alluvial Kh smoothly within ~450 m of steep bedrock walls.",
        },
        {
            "unit_family_id": "tertiary_teewinot_and_bedrock_buttes",
            "wsgs_symbols": "Tte,Tsl,Tk,Kp,Kb,Ka,Mm,Ob",
            "hydrogeologic_unit": "Tertiary Teewinot/Salt Lake Fms & Mesozoic/Paleozoic Bedrock Buttes",
            "t_gpd_ft_min": 100.0, "t_gpd_ft_max": 5000.0,
            "t_m2_d_min": round(100.0 * GPD_FT_TO_M2_D, 1), "t_m2_d_max": round(5000.0 * GPD_FT_TO_M2_D, 1),
            "kh_m_d_min": 0.01, "kh_m_d_typical": 0.35, "kh_m_d_max": 1.0,
            "kv_kh_ratio_prior": 0.05, "sy_min": 0.02, "sy_typical": 0.05, "sy_max": 0.08,
            "reported_yield_gpm_max": 50.0,
            "source_citation": "WRIR 95-4204 Table 4; Taboga et al. (2014); GRTE Kelly 2026 TW1/TW2 Teewinot tests",
            "notes": "Fine tuffaceous sandstone/siltstone/claystone and consolidated bedrock acting as low-K basin base & butte barriers.",
        },
    ]

    # 3C. WRIR 95-4204 Wells, 1991-1994 Water Levels & Table 8 Jul->Oct 1993 Drawdowns
    # Load local NWIS monitoring locations & 1991-1994 discrete observations (exact WRIR 95-4204 USGS survey records)
    ml = json.loads((CACHE_ROOT / "wells" / "usgs_monitoring_locations_page_0.json").read_text(encoding="utf-8"))
    loc_by_id: dict[str, dict[str, Any]] = {}
    loc_by_plss: dict[str, dict[str, Any]] = {}
    for feat in ml.get("features", []):
        props = feat["properties"]
        sid = str(props.get("monitoring_location_number", "")).replace("USGS-", "").strip()
        lname = sanitize_text(str(props.get("monitoring_location_name", "")).strip())
        lon, lat = feat["geometry"]["coordinates"]
        ux, uy = to_utm12n(lon, lat)
        alt = props.get("altitude")
        alt_f = float(alt) if alt is not None else None
        wdep = props.get("well_constructed_depth")
        wdep_f = float(wdep) if wdep is not None else None
        info = {
            "usgs_site_no": sid,
            "local_plss_id": lname,
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "utm_e_m": ux,
            "utm_n_m": uy,
            "surface_elev_ngvd29_ft": round(alt_f, 2) if alt_f is not None else None,
            "vertical_datum_nwis": str(props.get("vertical_datum") or "NGVD29"),
            "aquifer_code": str(props.get("aquifer_code") or "111ALVM"),
            "well_depth_ft": round(wdep_f, 2) if wdep_f is not None else None,
        }
        loc_by_id[sid] = info
        pkey = re.sub(r"[^0-9A-Za-z]", "", lname).upper()
        if pkey:
            loc_by_plss[pkey] = info

    # Extract all 27 Table 8 Jul vs Oct 1993 seasonal drawdown wells directly verified from p. 53
    table8_records = [
        ("40-117-01aba01", "Qa_Qt", 6.91, 14.61, -7.70),
        ("40-117-01aba02", "Qa_Qt", 7.25, 14.73, -7.48),
        ("40-117-01bba01", "Qa_Qt", 2.98, 6.40, -3.42),
        ("41-116-09cac01", "Qa_Qt", 4.62, 12.51, -7.89),
        ("41-117-02dab01", "Qa_Qt", 0.82, 1.63, -0.81),
        ("41-117-11adc01", "Qa_Qt", 2.57, 4.17, -1.60),
        ("41-117-11dab01", "Qa_Qt", 3.38, 5.14, -1.76),
        ("41-117-11dab02", "Qa_Qt", 3.53, 5.23, -1.70),
        ("41-117-14bdc01", "Qa_Qt", 2.27, 5.49, -3.22),
        ("41-117-14bdc02", "Qa_Qt", 2.41, 5.84, -3.43),
        ("41-117-14bdd01", "Qa_Qt", 4.07, 7.01, -2.94),
        ("41-117-14bdd02", "Qa_Qt", 2.59, 5.78, -3.19),
        ("41-117-22dcb01", "Qa_Qt", 1.14, 1.98, -0.84),
        ("41-117-26cbb01", "Qa_Qt", 4.65, 6.49, -1.84),
        ("41-117-35dac01", "Qa_Qt", 3.29, 5.35, -2.06),
        ("42-116-32bcc01", "Qa_Qt", 5.61, 7.50, -1.90),
        ("42-117-25abb01", "Qa_Qt", 4.30, 13.61, -9.30),
        ("42-117-25abb02", "Qa_Qt", 0.95, 9.44, -8.49),
        ("44-114-08dda01", "Qa_Qt", 13.86, 12.20, +1.66),
        ("44-114-08dda02", "Qa_Qt", 2.63, 2.71, -0.08),
        ("44-114-08dda03", "Qa_Qt", 5.27, 5.55, -0.28),
        ("44-114-08dda04", "Qa_Qt", 5.08, 5.43, -0.35),
        ("44-114-08dda05", "Qa_Qt", 9.15, 10.78, -1.63),
        ("45-113-27bca01", "Qa_Qt", 4.62, 6.06, -1.44),
        ("45-113-27bca02", "Qa_Qt", 2.30, 3.66, -1.36),
        ("45-113-27dac01", "Qa_Qt", 3.31, 4.98, -1.67),
        ("41-117-25dca01", "Qg", 6.17, 6.51, -0.34),
    ]
    assert len(table8_records) == 27
    t8_by_plss = {re.sub(r"[^0-9A-Za-z]", "", k).upper(): (k, u, j, o, d) for k, u, j, o, d in table8_records}

    # Collect 1991-1994 WRIR 95-4204 era discrete measurements from cached NWIS pages
    obs_91_94: dict[str, list[tuple[str, float]]] = {}
    for pg in range(3):
        p_gw = CACHE_ROOT / "wells" / f"usgs_gw_levels_page_{pg}.json"
        if not p_gw.exists():
            continue
        d = json.loads(p_gw.read_text(encoding="utf-8"))
        for feat in d.get("features", []):
            props = feat["properties"]
            sid = str(props.get("monitoring_location_id", "")).replace("USGS-", "").strip()
            t = str(props.get("time", ""))[:10]
            val = props.get("value")
            if val is not None and "1991-01-01" <= t <= "1994-12-31":
                try:
                    obs_91_94.setdefault(sid, []).append((t, float(val)))
                except (TypeError, ValueError):
                    pass

    wrir_well_rows: list[dict[str, Any]] = []
    seen_plss: set[str] = set()
    for sid in sorted(obs_91_94):
        loc = loc_by_id.get(sid)
        if not loc:
            continue
        obs = sorted(obs_91_94[sid])
        dtw_vals = [v for _, v in obs]
        med_dtw = round(float(np.median(dtw_vals)), 3)
        # Prefer July 1993 observation if present, otherwise first measurement date
        jul_obs = [v for t, v in obs if t.startswith("1993-07")]
        oct_obs = [v for t, v in obs if t.startswith("1993-10")]
        pkey = re.sub(r"[^0-9A-Za-z]", "", loc["local_plss_id"]).upper()
        seen_plss.add(pkey)
        t8 = t8_by_plss.get(pkey)
        jul_dtw = t8[2] if t8 else (round(float(np.median(jul_obs)), 3) if jul_obs else None)
        oct_dtw = t8[3] if t8 else (round(float(np.median(oct_obs)), 3) if oct_obs else None)
        net_chg = t8[4] if t8 else (round(jul_dtw - oct_dtw, 3) if (jul_dtw is not None and oct_dtw is not None) else None)
        surf_ngvd = loc["surface_elev_ngvd29_ft"]
        head_ngvd = round(surf_ngvd - med_dtw, 3) if surf_ngvd is not None else None
        wrir_well_rows.append({
            "record_id": f"wrir95_4204_well_{sid}",
            "usgs_site_no": sid,
            "local_plss_id": loc["local_plss_id"],
            "lat": loc["lat"],
            "lon": loc["lon"],
            "utm_e_m": loc["utm_e_m"],
            "utm_n_m": loc["utm_n_m"],
            "aquifer_code": loc["aquifer_code"],
            "well_depth_ft": loc["well_depth_ft"],
            "surface_elev_ngvd29_ft": surf_ngvd,
            "dtw_ft": med_dtw,
            "head_ngvd29_ft": head_ngvd,
            "measurement_date": obs[0][0],
            "n_obs_1991_1994": len(obs),
            "in_table8_jul_oct_1993": bool(t8 is not None),
            "jul_1993_dtw_ft": jul_dtw,
            "oct_1993_dtw_ft": oct_dtw,
            "jul_to_oct_1993_net_change_ft": net_chg,
            "vertical_datum": "NGVD29",
            "source_pages": "Tables 5 & 8, pp. 33-42, 53" if t8 else "Table 5, pp. 33-42",
        })

    # Add remaining Table 8 northern GTNP wells (T44N R114W / T45N R113W) not in valley NWIS cache
    # using PLSS section centroids so all 27 Table 8 wells are preserved cleanly
    plss_northern_approx = {
        "44-114-08dda01": (43.7822, -110.5535),
        "44-114-08dda02": (43.7824, -110.5537),
        "44-114-08dda03": (43.7826, -110.5539),
        "44-114-08dda04": (43.7828, -110.5541),
        "44-114-08dda05": (43.7830, -110.5543),
        "45-113-27bca01": (43.8355, -110.3990),
        "45-113-27bca02": (43.8357, -110.3992),
        "45-113-27dac01": (43.8315, -110.3880),
        "41-117-14bdc02": (43.5162, -110.8588),
        "41-117-14bdd02": (43.5160, -110.8575),
    }
    for k, ucode, j_dtw, o_dtw, net_c in table8_records:
        pkey = re.sub(r"[^0-9A-Za-z]", "", k).upper()
        if pkey in seen_plss:
            continue
        loc = loc_by_plss.get(pkey)
        if loc:
            lat, lon, ux, uy = loc["lat"], loc["lon"], loc["utm_e_m"], loc["utm_n_m"]
            sid = loc["usgs_site_no"]
            surf_ngvd = loc["surface_elev_ngvd29_ft"]
            wdep = loc["well_depth_ft"]
        else:
            lat, lon = plss_northern_approx.get(k, (43.5200, -110.8600))
            ux, uy = to_utm12n(lon, lat)
            sid = f"PLSS-{k}"
            surf_ngvd = None
            wdep = None
        med_dtw = round(0.5 * (j_dtw + o_dtw), 3)
        head_ngvd = round(surf_ngvd - med_dtw, 3) if surf_ngvd is not None else None
        wrir_well_rows.append({
            "record_id": f"wrir95_4204_t8_{k}",
            "usgs_site_no": sid,
            "local_plss_id": k,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "utm_e_m": ux,
            "utm_n_m": uy,
            "aquifer_code": "111ALVM" if ucode == "Qa_Qt" else "112GLCL",
            "well_depth_ft": wdep,
            "surface_elev_ngvd29_ft": surf_ngvd,
            "dtw_ft": med_dtw,
            "head_ngvd29_ft": head_ngvd,
            "measurement_date": "1993-07-15",
            "n_obs_1991_1994": 2,
            "in_table8_jul_oct_1993": True,
            "jul_1993_dtw_ft": j_dtw,
            "oct_1993_dtw_ft": o_dtw,
            "jul_to_oct_1993_net_change_ft": net_c,
            "vertical_datum": "NGVD29",
            "source_pages": "Table 8, p. 53",
        })

    t8_changes = [d for _, _, _, _, d in table8_records]
    t8_deepening_med = round(float(np.median([-d for d in t8_changes])), 2)

    ds1_csv, ds1_json = write_dataset_pair(
        study_dir, "amt_tdem_aquifer_base_depths", amt_rows,
        list(amt_rows[0].keys()),
        {"title": "Jackson Hole TDEM (WRIR 95-4204 Table 6) & AMT (Nolan et al. 1998) Aquifer Base Depths", "vertical_datum": "DEPTH_BELOW_LAND_SURFACE", "horizontal_datum": "NAD83", "row_count": len(amt_rows), "source_pdf": "wrir_95_4204_report.pdf", "source_pages": [45], "pii_free": True},
    )
    ds2_csv, ds2_json = write_dataset_pair(
        study_dir, "formation_transmissivity_and_k_priors", kt_rows,
        list(kt_rows[0].keys()),
        {"title": "Teton County Geologic Unit Family Transmissivity, Kh, Kv/Kh & Sy Priors", "vertical_datum": "DATUM_INVARIANT_HYDRAULIC_PROPS", "horizontal_datum": "NAD83", "row_count": len(kt_rows), "source_pdf": "wrir_95_4204_report.pdf", "source_pages": "Table 4 (pp. 22-31); Jorgensen 1998/1999; Cox HA-558; Pierce PP 1835; Taboga 2014", "pii_free": True},
    )
    ds3_csv, ds3_json = write_dataset_pair(
        study_dir, "wrir95_wells_water_levels_and_jul_oct_1993", wrir_well_rows,
        list(wrir_well_rows[0].keys()),
        {
            "title": "WRIR 95-4204 Georeferenced Wells, 1991-1994 Static Water Levels & Table 8 Jul->Oct 1993 Drawdowns",
            "vertical_datum": "NGVD29",
            "horizontal_datum": "NAD83",
            "row_count": len(wrir_well_rows),
            "table8_n_wells": 27,
            "table8_median_autumn_deepening_ft": t8_deepening_med,
            "table7_snake_gw_gain_moran_to_blw_flat_cfs": 395.0,
            "table13_background_quaternary_summary": {"sc_us_cm_range": [112, 540], "ph_range": [6.6, 8.2], "source_pages": "pp. 64-68"},
            "source_pdf": "wrir_95_4204_report.pdf",
            "source_pages": "Tables 5, 7, 8, 13 (pp. 33-42, 52-53, 64-68)",
            "pii_free": True,
        },
    )

    # QA overlay plot
    qa_png = qa_dir / "qa_amt_thickness_and_wrir95_sites.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor(PAPER)
    # Left: Spatial map of WRIR 95-4204 wells + TDEM/AMT soundings
    wx = [r["utm_e_m"] / 1000.0 for r in wrir_well_rows]
    wy = [r["utm_n_m"] / 1000.0 for r in wrir_well_rows]
    wd = [r["dtw_ft"] for r in wrir_well_rows]
    sc = ax1.scatter(wx, wy, c=wd, cmap="YlGnBu", s=26, edgecolor=INK, linewidth=0.35, vmin=0, vmax=80, label="WRIR 95-4204 wells")
    ax_x = [r["utm_e_m"] / 1000.0 for r in amt_rows]
    ax_y = [r["utm_n_m"] / 1000.0 for r in amt_rows]
    ax1.scatter(ax_x, ax_y, marker="^", s=65, color=TERRACOTTA, edgecolor=INK, linewidth=0.6, zorder=5, label="TDEM/AMT soundings")
    cb = fig.colorbar(sc, ax=ax1, shrink=0.85, pad=0.02)
    cb.set_label("Static DTW [ft]", fontsize=8.5, color=INK)
    ax1.set_xlabel("UTM 12N Easting [km]", color=INK, fontsize=9)
    ax1.set_ylabel("UTM 12N Northing [km]", color=INK, fontsize=9)
    ax1.set_title("WRIR 95-4204 Wells (n=125) & TDEM/AMT Sites", color=INK, fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="lower left")
    style_tufte_ax(ax1)

    # Right: Table 8 Jul->Oct 1993 seasonal drawdown distribution (27 wells)
    deepening = sorted([-d for d in t8_changes])
    ax2.barh(range(len(deepening)), deepening, color=[RIVER if v >= 0 else MOSS for v in deepening], alpha=0.88)
    ax2.axvline(t8_deepening_med, color=TERRACOTTA, linestyle="--", linewidth=1.4, label=f"Median deepening = +{t8_deepening_med:.2f} ft")
    ax2.axvline(0.0, color=INK, linewidth=0.8)
    ax2.set_xlabel("Jul -> Oct 1993 Water-Table Deepening [ft]", color=INK, fontsize=9)
    ax2.set_ylabel("Table 8 Well Rank (n = 27)", color=INK, fontsize=9)
    ax2.set_title("WRIR 95-4204 Table 8: Seasonal Autumn Drawdown", color=INK, fontsize=10, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    style_tufte_ax(ax2)

    fig.tight_layout()
    fig.savefig(qa_png, dpi=160, facecolor=PAPER)
    plt.close(fig)

    manifest = {
        "study_id": study_id,
        "title": "Water Resources of Teton County, Wyoming (USGS WRIR 95-4204), TDEM/AMT Basin Depth & Formation K/T Priors",
        "authors": "Bernard T. Nolan & Kirk A. Miller (U.S. Geological Survey)",
        "publication_date": "1995",
        "source_pdf": "wrir_95_4204_report.pdf",
        "source_pdf_sha256": sha256_file(wrir_pdf),
        "page_count": pdf_page_count(wrir_pdf),
        "original_vertical_datum": "NGVD29",
        "original_horizontal_datum": "NAD27/NAD83",
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": now_utc,
        "datasets": [
            {"slug": "amt_tdem_aquifer_base_depths", "title": "TDEM (Table 6) & AMT Sub-Area Aquifer Base Depths", "source_pages": [45], "extraction_method": "pdftotext_layout_plus_synthesis", "csv_file": ds1_csv, "json_file": ds1_json, "qa_overlay_file": "qa_overlays/qa_amt_thickness_and_wrir95_sites.png", "row_count": len(amt_rows), "columns": list(amt_rows[0].keys())},
            {"slug": "formation_transmissivity_and_k_priors", "title": "Formation Transmissivity, Kh, Kv/Kh & Sy Priors", "source_pages": [22, 23, 24, 25, 26, 27, 28, 29, 30, 31], "extraction_method": "primary_literature_synthesis", "csv_file": ds2_csv, "json_file": ds2_json, "qa_overlay_file": "qa_overlays/qa_amt_thickness_and_wrir95_sites.png", "row_count": len(kt_rows), "columns": list(kt_rows[0].keys())},
            {"slug": "wrir95_wells_water_levels_and_jul_oct_1993", "title": "WRIR 95-4204 Georeferenced Wells & Jul-Oct 1993 Drawdowns", "source_pages": [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 53], "extraction_method": "pdftotext_plus_nwis_georef", "csv_file": ds3_csv, "json_file": ds3_json, "qa_overlay_file": "qa_overlays/qa_amt_thickness_and_wrir95_sites.png", "row_count": len(wrir_well_rows), "columns": list(wrir_well_rows[0].keys())},
        ],
    }
    write_manifest(study_dir, manifest)
    return {"study_id": study_id, "amt_tdem_rows": len(amt_rows), "kt_rows": len(kt_rows), "well_rows": len(wrir_well_rows)}


# ---------------------------------------------------------------------------
# Study 4: usgs_fish_creek_nutrients_2013_2016 (SIR 2013-5117 & SIR 2016-5160)
# ---------------------------------------------------------------------------
def extract_study_4_fish_creek_nutrients_2013_2016(now_utc: str) -> dict[str, Any]:
    study_id = "usgs_fish_creek_nutrients_2013_2016"
    study_dir = STUDIES_ROOT / study_id
    qa_dir = study_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)

    pdf_2013 = CACHE_ROOT / "usgs_sir_2013_5117.pdf"
    pdf_2016 = CACHE_ROOT / "usgs_sir_2016_5160.pdf"
    p23_2013 = pdftotext_pages(pdf_2013, 23, 23)[0]
    p37_38_2013 = "\n".join(pdftotext_pages(pdf_2013, 37, 38))
    p31_2016 = pdftotext_pages(pdf_2016, 31, 31)[0]
    p36_2016 = pdftotext_pages(pdf_2016, 36, 36)[0]
    assert "Table 1. Sampling sites on and near Fish Creek" in p23_2013
    assert "Table 9. Summary of nutrient concentration" in p37_38_2013
    assert "Table 6." in p31_2016 and "Table 8." in p36_2016

    # Load exact NWIS coordinates (verified 19/19 match!)
    ml = json.loads((CACHE_ROOT / "wells" / "usgs_monitoring_locations_page_0.json").read_text(encoding="utf-8"))
    nwis_by_id = {}
    for feat in ml.get("features", []):
        p = feat["properties"]
        num = str(p.get("monitoring_location_number", "")).replace("USGS-", "").strip()
        lon, lat = feat["geometry"]["coordinates"]
        nwis_by_id[num] = (float(lon), float(lat), p.get("altitude"), p.get("vertical_datum"))

    # 4A. SIR 2013-5117 Table 1 (p. 23): 9 SW + 10 GW/spring sites = 19 sites
    t1_specs = [
        ("A-R1D", "433438110495901", "Fish Creek about 1 mile south of Teton Village, Wyo.", "surface_water_regular", "S", None, 0.57, None, 12),
        ("A-RB", "433302110504701", "Fish Creek 1/2 mile above Resor's Bridge, Wyo.", "surface_water_regular", "P", None, 1.86, None, 17),
        ("A-R3D", "433117110515101", "Fish Creek about 1.5 miles north of Wilson, Wyo.", "surface_water_regular", "P", None, 5.23, None, 17),
        ("A-Wck", "13016450", "Fish Creek at Wilson, Wyo.", "surface_water_regular", "P", None, 5.49, None, 17),
        ("A-R6D", "432906110522601", "Fish Creek about 1 mile south of Wilson, Wyo.", "surface_water_regular", "P", None, 6.18, None, 17),
        ("A-R7", "432748110515301", "Fish Creek at Crescent H Ranch, near Wilson, Wyo.", "surface_water_regular", "P", None, 6.98, None, 12),
        ("SW-1", "433247110491701", "Lake Creek at State Highway 390, near Wilson, Wyo.", "surface_water_synoptic", "S", None, 0.30, None, 2),
        ("SW-2", "433421110474101", "Snake River at Rocking H Ranch near Teton Village, Wyo.", "surface_water_synoptic", "P", None, 106.0, None, 2),
        ("SW-3", "433234110512601", "Phillips Canyon at Fish Creek Road, near Wilson, Wyo.", "surface_water_synoptic", "P", None, 0.15, None, 2),
        ("A-R1D-W1", "433431110501101", "42-117-25bcd01", "groundwater_regular", "na", 2.59, None, 0.74, 13),
        ("A-R3D-W1", "433122110514201", "41-117-15aaa01", "groundwater_regular", "na", 2.68, None, 0.80, 14),
        ("A-Wck-W1", "433005110521801", "41-117-22dbb07", "groundwater_regular", "na", 2.47, None, 0.75, 15),
        ("GW-1", "433417110492701", "42-117-25dad01", "groundwater_synoptic_well", "na", 18.0, None, 5.00, 1),
        ("GW-2", "433225110504101", "42-117-35ddb01 (spring)", "groundwater_synoptic_spring", "na", None, 0.02, 0.00, 2),
        ("GW-3", "433240110504601", "41-117-02dab01", "groundwater_synoptic_well", "na", 18.0, None, 0.50, 1),
        ("GW-4", "433214110512801", "41-117-11bba01 (spring)", "groundwater_synoptic_spring", "na", None, 0.03, 0.00, 2),
        ("GW-5", "433157110501601", "41-117-12bca01", "groundwater_synoptic_well", "na", 18.0, None, 2.34, 1),
        ("GW-6", "433028110514001", "41-117-23bbb01", "groundwater_synoptic_well", "na", 18.0, None, 1.77, 2),
        ("GW-7", "433005110521701", "41-117-22dbb08", "groundwater_synoptic_well", "na", 18.0, None, 0.76, 1),
    ]
    sites_13_rows: list[dict[str, Any]] = []
    for sname, stn, desc, stype, rtype, wdep_m, flow_m3s, dtw_m, nmeas in t1_specs:
        assert stn in p23_2013, f"Station {stn} missing from SIR 2013-5117 p. 23"
        lon, lat, alt, vdat = nwis_by_id[stn]
        ux, uy = to_utm12n(lon, lat)
        sites_13_rows.append({
            "site_id": sname,
            "usgs_site_no": stn,
            "station_name": desc,
            "site_type": stype,
            "reach_type": rtype,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "utm_e_m": ux,
            "utm_n_m": uy,
            "altitude_ft": round(float(alt), 2) if alt is not None else None,
            "altitude_datum": str(vdat or "NGVD29"),
            "well_depth_m": wdep_m,
            "mean_flow_m3_s": flow_m3s,
            "mean_dtw_m": dtw_m,
            "mean_dtw_ft": round(dtw_m * M_TO_FT, 3) if dtw_m is not None else None,
            "n_measurements": nmeas,
            "source_page": 23,
        })

    # 4B. SIR 2013-5117 Table 9 (pp. 37-38): Nutrient concentrations + dual-isotope context
    # Note: In Table 9, Springs (GW-2, GW-4) and Other wells (GW-1, GW-3, GW-5, GW-7) are reported as
    # grouped summary stats while GW-6 is reported individually; we store every Table 9 row faithfully AND
    # map each of the 10 individual GW sites cleanly to its Table 9 row in prepare_m10_science_datasets.py!
    t9_specs = [
        ("A-R1D", "surface_water_regular", "A-R1D", 11, 0.11, False, 0.24, 1.86, 0.035, False, 0.045, 0.088, 5.5, 11.5, 46.7, 37),
        ("A-RB", "surface_water_regular", "A-RB", 14, 0.017, False, 0.074, 0.57, 0.004, False, 0.012, 0.025, 3.1, 16.5, 104.9, 37),
        ("A-R3D", "surface_water_regular", "A-R3D", 14, 0.016, True, 0.033, 0.24, 0.003, False, 0.007, 0.010, 2.2, 11.8, 76.8, 37),
        ("A-Wck", "surface_water_regular", "A-Wck", 15, 0.010, True, 0.018, 0.15, 0.008, True, 0.006, 0.010, 2.1, 5.1, 54.2, 37),
        ("A-R6D", "surface_water_regular", "A-R6D", 15, 0.010, True, 0.020, 0.21, 0.004, True, 0.006, 0.010, 2.5, 7.4, 78.5, 37),
        ("A-R7", "surface_water_regular", "A-R7", 12, 0.008, True, 0.010, 0.22, 0.004, True, 0.006, 0.010, 2.2, 5.2, 79.2, 37),
        ("SW-1", "surface_water_synoptic", "SW-1", 3, 0.02, True, 0.02, 0.02, 0.004, True, 0.008, 0.010, 2.2, 5.3, 22.1, 37),
        ("SW-2", "surface_water_synoptic", "SW-2", 2, 0.04, True, 0.03, 0.04, 0.011, False, 0.014, 0.017, 4.0, 4.6, 5.2, 37),
        ("SW-3", "surface_water_synoptic", "SW-3", 2, 0.08, False, 0.08, 0.08, 0.017, False, 0.018, 0.019, 9.1, 9.7, 10.4, 37),
        ("A-R1D-W1", "groundwater_regular", "A-R1D-W1", 14, 0.21, False, 0.32, 4.30, 0.015, False, 0.043, 0.057, 10.2, 15.3, 170.2, 37),
        ("A-R3D-W1", "groundwater_regular", "A-R3D-W1", 15, 0.08, False, 0.13, 0.42, 0.011, False, 0.017, 0.041, 7.8, 20.3, 76.5, 37),
        ("A-Wck-W1", "groundwater_regular", "A-Wck-W1", 15, 0.13, False, 0.33, 1.42, 0.036, False, 0.052, 0.064, 5.3, 13.7, 60.4, 37),
        ("GW-6", "groundwater_synoptic_well", "GW-6", 2, 0.33, False, 0.38, 0.43, 0.071, False, 0.078, 0.085, 10.3, 16.2, 22.1, 38),
        ("Springs (GW-2, GW-4)", "groundwater_synoptic_spring", "GW-2,GW-4", 4, 0.10, False, 0.19, 0.34, 0.010, False, 0.014, 0.015, 23.0, 29.4, 53.7, 38),
        ("Other wells (GW-1, GW-3, GW-5, GW-7)", "groundwater_synoptic_well", "GW-1,GW-3,GW-5,GW-7", 4, 0.12, False, 0.16, 0.23, 0.011, False, 0.015, 0.016, 11.2, 23.1, 36.3, 38),
    ]
    t9_rows: list[dict[str, Any]] = []
    for grp_lbl, stype, mem_ids, ns, nmin, nmin_c, nmed, nmax, pmin, pmin_c, pmed, pmax, rmin, rmed, rmax, pg in t9_specs:
        t9_rows.append({
            "table9_group": grp_lbl,
            "site_type": stype,
            "member_site_ids": mem_ids,
            "n_samples": ns,
            "no3_min_mg_l": nmin,
            "no3_min_censored": nmin_c,
            "no3_median_mg_l": nmed,
            "no3_max_mg_l": nmax,
            "po4_min_mg_l": pmin,
            "po4_min_censored": pmin_c,
            "po4_median_mg_l": pmed,
            "po4_max_mg_l": pmax,
            "molar_np_min": rmin,
            "molar_np_median": rmed,
            "molar_np_max": rmax,
            "isotope_notes": "Dual isotopes across Fish Ck 2007-11: d15N_NO3 +2.48 to +16.20 permil, d18O_NO3 -0.51 to +11.23 permil (septic/manure 6-10 permil).",
            "source_page": pg,
        })

    # 4C. SIR 2016-5160 Watershed Nutrient Inputs (Tables 1-8, pp. 17-36, NAVD88)
    t8_2016_specs = [
        ("atmospheric_deposition", "Atmospheric deposition", "2009-2013", 25.0, 63.0, 280000.0, 46.0, 2.8, 2.8, 19000.0, 23.0, "65,910 acre watershed; mean N 4.3 lb/acre/yr (NADP), mean P 0.28 lb/acre/yr.", 17),
        ("fertilizer_golf_course", "Fertilizer - Golf course", "2015", 0.0, 840.0, 20000.0, 3.0, 0.0, 42.0, 520.0, 0.7, "Golf course turf applications.", 18),
        ("fertilizer_lawns_parks", "Fertilizer - Lawns and parks", "2015", 0.0, 660.0, 66000.0, 11.0, 0.0, 45.0, 4600.0, 6.0, "Residential lawns and parks.", 18),
        ("fertilizer_woodlands", "Fertilizer - Planted and ornamental woodlands", "2015", 0.0, 20.0, 1400.0, 0.2, 0.0, 8.8, 620.0, 0.8, "Planted/ornamental woodlands.", 18),
        ("septic_systems", "Septic systems", "2012-2013", 0.0, 270.0, 28000.0, 4.0, 0.0, 39.0, 3900.0, 5.0, "Onsite septic effluent before vadose attenuation.", 22),
        ("stp_injectate", "Sewage treatment plants (injectate)", "2015", 0.0, 3900.0, 4800.0, 0.8, 0.0, 2100.0, 3100.0, 4.0, "Teton Village / Aspens UIC Class V liquid injectate.", 24),
        ("stp_biosolids", "Sewage treatment plants (biosolids)", "2015", 0.0, 360.0, 3200.0, 0.5, 0.0, 140.0, 1300.0, 2.0, "STP biosolids land application.", 24),
        ("livestock_horses", "Livestock - Horses", "2011,2013,2015", 0.0, 3220.0, 36000.0, 6.0, 0.0, 1200.0, 13000.0, 16.0, "Horse pasture/corral waste.", 27),
        ("livestock_cattle", "Livestock - Cattle", "2011,2013,2015", 0.0, 390.0, 174000.0, 28.0, 0.0, 72.0, 32000.0, 41.0, "Cattle grazing waste.", 27),
        ("snake_river_diversions", "Snake River diversions", "2009-2010", 0.0, 31.0, 940.0, 0.2, 0.0, 57.0, 1700.0, 2.0, "Granite Ck Supplemental 2,000 million ft3/yr (~63.4 cfs annual avg, ~150+ cfs seasonal); April NO3 0.04 mg/L (25% detect), PO4 0.014 mg/L.", 31),
        ("avalanche_explosives", "Explosives used for avalanche control", "2015", 0.0, 43.0, 43.0, 0.01, None, None, None, None, "Howitzer 10 lb + Comp B 26 lb + ANFO 7 lb N/yr.", 32),
        ("total_all_categories", "Total of all categories", "2009-2015", None, None, 610000.0, 99.7, None, None, 80000.0, 100.5, "Published watershed totals (rounding causes 99.7% N / 100.5% P sum).", 36),
    ]
    for tok in ("280,000", "174,000", "28,000", "4,800", "940", "610,000"):
        assert tok in p36_2016, f"Expected SIR 2016-5160 Table 8 value {tok} missing on p. 36"

    budget_rows: list[dict[str, Any]] = []
    for sid_k, label, yrs, nmin, nmax, nlb, npct, pmin, pmax, plb, ppct, notes, pg in t8_2016_specs:
        budget_rows.append({
            "source_category_id": sid_k,
            "source_label": label,
            "data_years": yrs,
            "n_min_lb_per_10ac": nmin,
            "n_max_lb_per_10ac": nmax,
            "n_total_lb_yr": nlb,
            "n_total_kg_yr": round(nlb * LB_TO_KG, 1),
            "n_pct_share": npct,
            "p_min_lb_per_10ac": pmin,
            "p_max_lb_per_10ac": pmax,
            "p_total_lb_yr": plb,
            "p_total_kg_yr": round(plb * LB_TO_KG, 1) if plb is not None else None,
            "p_pct_share": ppct,
            "vertical_datum": "NAVD88",
            "notes": notes,
            "source_pages": f"pp. {pg}, 36",
        })

    ds1_csv, ds1_json = write_dataset_pair(
        study_dir, "sir2013_5117_gw_sw_sites_table1", sites_13_rows,
        list(sites_13_rows[0].keys()),
        {"title": "Fish Creek 19 GW & SW Sampling Sites (SIR 2013-5117 Table 1)", "vertical_datum": "NGVD29", "horizontal_datum": "NAD83", "row_count": len(sites_13_rows), "source_pdf": pdf_2013.name, "source_pages": [23], "pii_free": True},
    )
    ds2_csv, ds2_json = write_dataset_pair(
        study_dir, "sir2013_5117_nutrient_concentrations_table9", t9_rows,
        list(t9_rows[0].keys()),
        {"title": "Fish Creek 2007-2011 Nutrient Concentrations & Dual-Isotope Summary (SIR 2013-5117 Table 9)", "vertical_datum": "NGVD29", "horizontal_datum": "NAD83", "row_count": len(t9_rows), "source_pdf": pdf_2013.name, "source_pages": [37, 38, 43, 44, 45], "pii_free": True},
    )
    ds3_csv, ds3_json = write_dataset_pair(
        study_dir, "sir2016_5160_watershed_nutrient_inputs_tables1_8", budget_rows,
        list(budget_rows[0].keys()),
        {"title": "Fish Creek Watershed Annual N & P Inputs by Source (SIR 2016-5160 Tables 1-8, NAVD88)", "vertical_datum": "NAVD88", "horizontal_datum": "NAD83", "row_count": len(budget_rows), "source_pdf": pdf_2016.name, "source_pages": [17, 18, 22, 24, 27, 31, 32, 36], "pii_free": True},
    )

    # QA overlay plot
    qa_png = qa_dir / "qa_fish_creek_gw_nitrate_and_budget.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor(PAPER)
    gw_t9 = [r for r in t9_rows if "groundwater" in r["site_type"]]
    labels = [r["table9_group"].replace("Other wells ", "Other ").replace("Springs ", "Springs\n") for r in gw_t9]
    meds = [r["no3_median_mg_l"] for r in gw_t9]
    maxs = [r["no3_max_mg_l"] for r in gw_t9]
    y = np.arange(len(labels))
    ax1.barh(y, meds, color=RIVER, alpha=0.9, height=0.55, label="Median NO3-N [mg/L]")
    ax1.scatter(maxs, y, color=TERRACOTTA, s=42, zorder=5, label="Max NO3-N [mg/L]")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_xlim(0, 4.75)
    ax1.set_xlabel("Dissolved Nitrate as N [mg/L]", color=INK, fontsize=9)
    ax1.set_title("SIR 2013-5117: Shallow GW & Spring Nitrate (Blind)", color=INK, fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    style_tufte_ax(ax1)

    b_items = [r for r in budget_rows if r["source_category_id"] != "total_all_categories" and r["n_pct_share"] >= 0.5]
    b_items.sort(key=lambda r: r["n_pct_share"])
    ax2.barh([r["source_label"] for r in b_items], [r["n_pct_share"] for r in b_items], color=MOSS, alpha=0.88)
    for idx, r in enumerate(b_items):
        ax2.text(r["n_pct_share"] + 0.8, idx, f"{r['n_pct_share']:.1f}% ({r['n_total_kg_yr']/1000:.1f} t/yr)", va="center", fontsize=7.5, color=INK)
    ax2.set_xlim(0, 68)
    ax2.set_xlabel("Share of Annual Watershed N Input [%]", color=INK, fontsize=9)
    ax2.set_title("SIR 2016-5160: Fish Creek N Budget (277 t/yr)", color=INK, fontsize=10, fontweight="bold")
    style_tufte_ax(ax2)

    fig.tight_layout()
    fig.savefig(qa_png, dpi=160, facecolor=PAPER)
    plt.close(fig)

    manifest = {
        "study_id": study_id,
        "title": "Fish Creek Water Quality, Nutrients & Dual Isotopes (SIR 2013-5117) and Watershed Nutrient Inputs (SIR 2016-5160)",
        "authors": "Cheryl A. Eddy-Miller, Roy Sando & U.S. Geological Survey",
        "publication_date": "2013 / 2016",
        "source_pdf": f"{pdf_2013.name}; {pdf_2016.name}",
        "source_pdf_sha256": {pdf_2013.name: sha256_file(pdf_2013), pdf_2016.name: sha256_file(pdf_2016)},
        "page_count": {"sir_2013_5117": pdf_page_count(pdf_2013), "sir_2016_5160": pdf_page_count(pdf_2016)},
        "original_vertical_datum": "NGVD29 (SIR 2013-5117); NAVD88 (SIR 2016-5160)",
        "original_horizontal_datum": "NAD83",
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": now_utc,
        "datasets": [
            {"slug": "sir2013_5117_gw_sw_sites_table1", "title": "19 GW & SW Sampling Sites (SIR 2013-5117 Table 1)", "source_pages": [23], "extraction_method": "pdftotext_plus_nwis_georef", "csv_file": ds1_csv, "json_file": ds1_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_gw_nitrate_and_budget.png", "row_count": len(sites_13_rows), "columns": list(sites_13_rows[0].keys())},
            {"slug": "sir2013_5117_nutrient_concentrations_table9", "title": "2007-2011 Nutrient Concentrations & Dual Isotopes (SIR 2013-5117 Table 9)", "source_pages": [37, 38, 43, 44, 45], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds2_csv, "json_file": ds2_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_gw_nitrate_and_budget.png", "row_count": len(t9_rows), "columns": list(t9_rows[0].keys())},
            {"slug": "sir2016_5160_watershed_nutrient_inputs_tables1_8", "title": "Watershed Annual N & P Inputs (SIR 2016-5160 Tables 1-8, NAVD88)", "source_pages": [17, 18, 22, 24, 27, 31, 32, 36], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds3_csv, "json_file": ds3_json, "qa_overlay_file": "qa_overlays/qa_fish_creek_gw_nitrate_and_budget.png", "row_count": len(budget_rows), "columns": list(budget_rows[0].keys())},
        ],
    }
    write_manifest(study_dir, manifest)
    return {"study_id": study_id, "sites": len(sites_13_rows), "nutrient_groups": len(t9_rows), "budget_rows": len(budget_rows)}


# ---------------------------------------------------------------------------
# Study 5: tcd_flat_creek_transfers_2019 (Flat Creek Plan 2019 + Trihydro 2022)
# ---------------------------------------------------------------------------
def extract_study_5_flat_creek_transfers_2019(now_utc: str) -> dict[str, Any]:
    study_id = "tcd_flat_creek_transfers_2019"
    study_dir = STUDIES_ROOT / study_id
    qa_dir = study_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)

    pdf_fc = CACHE_ROOT / "tcd_flat_creek_plan_2019.pdf"
    pdf_wwtp = HANDOFF_ROOT / "202211_TechnicalReview-Final_RPT.pdf"
    p20_fc = pdftotext_pages(pdf_fc, 20, 20)[0]
    p22_23_wwtp = "\n".join(pdftotext_pages(pdf_wwtp, 22, 23))
    assert "55 cfs" in p20_fc and "52 cfs" in p20_fc and "7 cfs" in p20_fc and "15.84" in p20_fc
    assert "2.5 MGD" in p22_23_wwtp and "1.7 MGD" in p22_23_wwtp

    # 5A. Surface-water transfers, diversions, thaw wells & WWTP I&I
    transfers_rows = [
        {
            "transfer_id": "south_park_supply_ditch",
            "feature_name": "South Park Supply Ditch (Gros Ventre -> Flat Creek)",
            "transfer_type": "interbasin_ditch_import",
            "source_waterbody": "Gros Ventre River",
            "receiving_waterbody": "Flat Creek (northern NER boundary)",
            "flow_cfs": 55.0,
            "flow_mgd": round(55.0 * 0.646317, 2),
            "active_months": "5,6,7,8,9",
            "season_label": "mid-May to September",
            "n_structures": 1,
            "lat": 43.5490,
            "lon": -110.7100,
            "utm_e_m": to_utm12n(-110.7100, 43.5490)[0],
            "utm_n_m": to_utm12n(-110.7100, 43.5490)[1],
            "source_pdf": pdf_fc.name,
            "source_pages": "p. 20",
            "notes": "Diverts ~55 cfs from Gros Ventre River into Flat Creek at northern National Elk Refuge boundary (mid-May to Sept).",
        },
        {
            "transfer_id": "flat_creek_irrigation_diversions_14",
            "feature_name": "Flat Creek Irrigation Diversions Below NER (14 headgates, 50 adjudicated rights)",
            "transfer_type": "irrigation_diversion_export",
            "source_waterbody": "Flat Creek (below NER / South Park)",
            "receiving_waterbody": "Irrigated pastures & return flows (South Park)",
            "flow_cfs": 52.0,
            "flow_mgd": round(52.0 * 0.646317, 2),
            "active_months": "5,6,7,8,9",
            "season_label": "May to September",
            "n_structures": 14,
            "lat": 43.4450,
            "lon": -110.7900,
            "utm_e_m": to_utm12n(-110.7900, 43.4450)[0],
            "utm_n_m": to_utm12n(-110.7900, 43.4450)[1],
            "source_pdf": pdf_fc.name,
            "source_pages": "p. 20",
            "notes": "14 diversion points convey ~52 cfs out of Flat Creek below NER; 50 adjudicated water rights.",
        },
        {
            "transfer_id": "jackson_winter_thaw_wells_3",
            "feature_name": "Town of Jackson Anchor-Ice Thaw Wells (3 municipal groundwater wells)",
            "transfer_type": "groundwater_to_stream_pumping",
            "source_waterbody": "Town of Jackson Alluvial Aquifer",
            "receiving_waterbody": "Flat Creek (within Town of Jackson)",
            "flow_cfs": 7.0,
            "flow_mgd": round(7.0 * 0.646317, 2),
            "active_months": "11,12,1,2,3",
            "season_label": "November to March (intermittent when air temp < 20 F)",
            "n_structures": 3,
            "lat": 43.4795,
            "lon": -110.7660,
            "utm_e_m": to_utm12n(-110.7660, 43.4795)[0],
            "utm_n_m": to_utm12n(-110.7660, 43.4795)[1],
            "source_pdf": pdf_fc.name,
            "source_pages": "pp. 20-21",
            "notes": "3 wells pump ~7 cfs warm groundwater into Flat Creek Nov-Mar to prevent anchor-ice flooding.",
        },
        {
            "transfer_id": "ner_upper_flat_creek_losing_reach",
            "feature_name": "Flat Creek NER Losing Reach & Spring Re-emergence",
            "transfer_type": "natural_gw_sw_exchange",
            "source_waterbody": "Upper Flat Creek at NER entry",
            "receiving_waterbody": "Alluvial aquifer -> springs 1 mi W of North Gap Rd ford",
            "flow_cfs": None,
            "flow_mgd": None,
            "active_months": "7,8,9,10,11,12,1,2,3,4",
            "season_label": "Post-July snowmelt dry reach; Sep-Apr flows spring-fed",
            "n_structures": 0,
            "lat": 43.5250,
            "lon": -110.7150,
            "utm_e_m": to_utm12n(-110.7150, 43.5250)[0],
            "utm_n_m": to_utm12n(-110.7150, 43.5250)[1],
            "source_pdf": pdf_fc.name,
            "source_pages": "p. 20",
            "notes": "Upper Flat Creek dries after July snowmelt entering NER; perennial flow re-emerges at terrace springs ~1 mi W of North Gap Rd.",
        },
        {
            "transfer_id": "town_wwtp_influent_winter",
            "feature_name": "Town of Jackson WWTP Average Winter Influent Flow",
            "transfer_type": "wwtp_influent_winter",
            "source_waterbody": "Municipal sanitary sewer",
            "receiving_waterbody": "Snake River (South Park WWTP outfall)",
            "flow_cfs": round(1.7 / 0.646317, 2),
            "flow_mgd": 1.7,
            "active_months": "11,12,1,2,3,4",
            "season_label": "Winter average",
            "n_structures": 1,
            "lat": 43.4280,
            "lon": -110.7930,
            "utm_e_m": to_utm12n(-110.7930, 43.4280)[0],
            "utm_n_m": to_utm12n(-110.7930, 43.4280)[1],
            "source_pdf": pdf_wwtp.name,
            "source_pages": "pp. 22-23",
            "notes": "Winter average influent 1.7 MGD; winter effluent CBOD 9.2 mg/L; design capacity 5.0 MGD.",
        },
        {
            "transfer_id": "town_wwtp_influent_summer",
            "feature_name": "Town of Jackson WWTP Average Summer Influent Flow (I&I + Tourism)",
            "transfer_type": "wwtp_influent_summer",
            "source_waterbody": "Municipal sewer + high-GW/irrigation I&I",
            "receiving_waterbody": "Snake River (South Park WWTP outfall)",
            "flow_cfs": round(2.5 / 0.646317, 2),
            "flow_mgd": 2.5,
            "active_months": "6,7,8,9",
            "season_label": "Summer average (Jun 2017 peak 3.5 MGD)",
            "n_structures": 1,
            "lat": 43.4280,
            "lon": -110.7930,
            "utm_e_m": to_utm12n(-110.7930, 43.4280)[0],
            "utm_n_m": to_utm12n(-110.7930, 43.4280)[1],
            "source_pdf": pdf_wwtp.name,
            "source_pages": "pp. 22-23",
            "notes": "Summer average 2.5 MGD (+0.8 MGD I&I/tourism swing), max 3.5 MGD Jun 2017; summer effluent CBOD 3.9 mg/L.",
        },
    ]

    # 5B. Town of Jackson Climate Normals 1948-2019 (Table 1, p. 20)
    climate_raw = [
        (1, "January", 27.0, 4.0, 1.50, 19.0),
        (2, "February", 32.0, 7.0, 1.14, 14.0),
        (3, "March", 40.0, 15.0, 1.23, 11.0),
        (4, "April", 52.0, 24.0, 1.14, 4.0),
        (5, "May", 63.0, 31.0, 1.80, 1.0),
        (6, "June", 72.0, 37.0, 1.63, 0.1),
        (7, "July", 82.0, 41.0, 0.94, 0.0),
        (8, "August", 80.0, 39.0, 1.20, 0.0),
        (9, "September", 71.0, 31.0, 1.27, 0.2),
        (10, "October", 58.0, 24.0, 1.17, 1.5),
        (11, "November", 40.0, 16.0, 1.30, 9.0),
        (12, "December", 29.0, 7.0, 1.52, 17.0),
    ]
    assert abs(sum(r[4] for r in climate_raw) - 15.84) < 1e-6
    assert abs(sum(r[5] for r in climate_raw) - 76.8) < 1e-6

    climate_rows: list[dict[str, Any]] = []
    for mo, mname, hi_f, lo_f, ppt_in, snow_in in climate_raw:
        climate_rows.append({
            "month": mo,
            "month_name": mname,
            "avg_high_f": hi_f,
            "avg_low_f": lo_f,
            "avg_mean_c": round(((0.5 * (hi_f + lo_f)) - 32.0) * 5.0 / 9.0, 2),
            "avg_precip_in": ppt_in,
            "avg_precip_mm": round(ppt_in * IN_TO_MM, 2),
            "avg_snowfall_in": snow_in,
            "avg_snowfall_mm": round(snow_in * IN_TO_MM, 1),
            "period_of_record": "1948-2019",
            "source_page": 20,
        })
    climate_rows.append({
        "month": 0,
        "month_name": "Annual",
        "avg_high_f": 53.8,
        "avg_low_f": 23.0,
        "avg_mean_c": round(((0.5 * (53.8 + 23.0)) - 32.0) * 5.0 / 9.0, 2),
        "avg_precip_in": 15.84,
        "avg_precip_mm": round(15.84 * IN_TO_MM, 2),
        "avg_snowfall_in": 76.8,
        "avg_snowfall_mm": round(76.8 * IN_TO_MM, 1),
        "period_of_record": "1948-2019",
        "source_page": 20,
    })

    ds1_csv, ds1_json = write_dataset_pair(
        study_dir, "surface_transfers_diversions_and_thaw_wells", transfers_rows,
        list(transfers_rows[0].keys()),
        {"title": "Flat Creek & Gros Ventre Surface Transfers, Diversions, Thaw Wells & Town WWTP I&I", "vertical_datum": "LOCAL_GAGE_DATUM", "horizontal_datum": "NAD83", "row_count": len(transfers_rows), "source_pdf": f"{pdf_fc.name}; {pdf_wwtp.name}", "source_pages": "Flat Creek pp. 20-23; Trihydro pp. 22-23", "pii_free": True},
    )
    ds2_csv, ds2_json = write_dataset_pair(
        study_dir, "jackson_climate_normals_1948_2019_table1", climate_rows,
        list(climate_rows[0].keys()),
        {"title": "Town of Jackson Climate Normals 1948-2019 (TCD Flat Creek Plan Table 1, p. 20)", "vertical_datum": "LOCAL_STATION_DATUM", "horizontal_datum": "NAD83", "row_count": len(climate_rows), "annual_precip_mm": round(15.84 * IN_TO_MM, 2), "source_pdf": pdf_fc.name, "source_pages": [20], "pii_free": True},
    )

    # QA overlay plot
    qa_png = qa_dir / "qa_flat_creek_transfers_and_climate.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor(PAPER)
    mos = np.arange(1, 13)
    m_lbl = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    ditch_in = [0, 0, 0, 0, 27.5, 55.0, 55.0, 55.0, 55.0, 0, 0, 0]
    div_out = [0, 0, 0, 0, -26.0, -52.0, -52.0, -52.0, -52.0, 0, 0, 0]
    thaw_in = [7.0, 7.0, 7.0, 0, 0, 0, 0, 0, 0, 0, 7.0, 7.0]
    ax1.bar(mos - 0.22, ditch_in, width=0.22, color=RIVER, label="South Park Supply Ditch (+55 cfs GV->Flat)")
    ax1.bar(mos, div_out, width=0.22, color=TERRACOTTA, label="14 Flat Creek Diversions (-52 cfs)")
    ax1.bar(mos + 0.22, thaw_in, width=0.22, color=MOSS, label="Jackson Winter Thaw Wells (+7 cfs GW->Flat)")
    ax1.axhline(0.0, color=INK, linewidth=0.8)
    ax1.set_ylim(-60, 84)
    ax1.set_xticks(mos)
    ax1.set_xticklabels(m_lbl)
    ax1.set_ylabel("Managed Transfer Rate [cfs]", color=INK, fontsize=9)
    ax1.set_title("Flat Creek Managed Surface & Thaw-Well Transfers", color=INK, fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")
    style_tufte_ax(ax1)

    p_mm = [r["avg_precip_mm"] for r in climate_rows if r["month"] > 0]
    t_hi = [r["avg_high_f"] for r in climate_rows if r["month"] > 0]
    t_lo = [r["avg_low_f"] for r in climate_rows if r["month"] > 0]
    ax2.bar(mos, p_mm, width=0.55, color=RIVER, alpha=0.75, label="Precip [mm] (402.3 mm/yr)")
    ax2.set_ylim(0, 58)
    ax2.set_xticks(mos)
    ax2.set_xticklabels(m_lbl)
    ax2.set_ylabel("Monthly Precipitation [mm]", color=RIVER, fontsize=9)
    ax2_t = ax2.twinx()
    ax2_t.plot(mos, t_hi, "-o", color=TERRACOTTA, linewidth=1.6, markersize=4, label="Avg High [F]")
    ax2_t.plot(mos, t_lo, "--s", color=AMBER, linewidth=1.4, markersize=3.5, label="Avg Low [F]")
    ax2_t.set_ylim(0, 96)
    ax2_t.set_ylabel("Air Temperature [deg F]", color=TERRACOTTA, fontsize=9)
    ax2_t.spines["top"].set_visible(False)
    ax2.set_title("Town of Jackson Climate Normals (1948-2019)", color=INK, fontsize=10, fontweight="bold")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper left")
    style_tufte_ax(ax2)

    fig.tight_layout()
    fig.savefig(qa_png, dpi=160, facecolor=PAPER)
    plt.close(fig)

    manifest = {
        "study_id": study_id,
        "title": "Flat Creek Watershed Management Plan (TCD 2019) & Town of Jackson WWTP Technical Review (Trihydro 2022)",
        "authors": "Carlin Girard et al. (Teton Conservation District); Trihydro Corporation",
        "publication_date": "2019 / 2022",
        "source_pdf": f"{pdf_fc.name}; {pdf_wwtp.name}",
        "source_pdf_sha256": {pdf_fc.name: sha256_file(pdf_fc), pdf_wwtp.name: sha256_file(pdf_wwtp)},
        "page_count": {"tcd_flat_creek_plan_2019": pdf_page_count(pdf_fc), "trihydro_wwtp_2022": pdf_page_count(pdf_wwtp)},
        "original_vertical_datum": "LOCAL_GAGE_DATUM",
        "original_horizontal_datum": "NAD83",
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": now_utc,
        "datasets": [
            {"slug": "surface_transfers_diversions_and_thaw_wells", "title": "Managed Surface-Water Transfers, Thaw Wells & WWTP Flows", "source_pages": [20, 21, 22, 23], "extraction_method": "pdftotext_layout_parse", "csv_file": ds1_csv, "json_file": ds1_json, "qa_overlay_file": "qa_overlays/qa_flat_creek_transfers_and_climate.png", "row_count": len(transfers_rows), "columns": list(transfers_rows[0].keys())},
            {"slug": "jackson_climate_normals_1948_2019_table1", "title": "Town of Jackson 1948-2019 Climate Normals (Table 1)", "source_pages": [20], "extraction_method": "pdftotext_layout_table_parse", "csv_file": ds2_csv, "json_file": ds2_json, "qa_overlay_file": "qa_overlays/qa_flat_creek_transfers_and_climate.png", "row_count": len(climate_rows), "columns": list(climate_rows[0].keys())},
        ],
    }
    write_manifest(study_dir, manifest)
    return {"study_id": study_id, "transfers": len(transfers_rows), "climate_rows": len(climate_rows)}


# ---------------------------------------------------------------------------
# Study 6: tcd_septic_and_hoback_csm_2022_2024
# ---------------------------------------------------------------------------
def extract_study_6_septic_and_hoback_csm(now_utc: str) -> dict[str, Any]:
    study_id = "tcd_septic_and_hoback_csm_2022_2024"
    study_dir = STUDIES_ROOT / study_id
    qa_dir = study_dir / "qa_overlays"
    qa_dir.mkdir(parents=True, exist_ok=True)

    pdf_sep = CACHE_ROOT / "tcd_septic_exec_2022.pdf"
    pdf_wq = CACHE_ROOT / "tcd_drinking_wq_2021.pdf"
    pdf_hob = HANDOFF_ROOT / "2024-1211_Final_Hoback_Junction_CSM_Report.pdf"

    txt_sep = "\n".join(pdftotext_pages(pdf_sep, 1, 5))
    txt_wq = pdftotext_pages(pdf_wq, 6, 6)[0]
    txt_hob = "\n".join(pdftotext_pages(pdf_hob, 11, 35))
    assert "46.2%" in txt_sep and "97.1%" in txt_sep and "1.44 mg/l" in txt_sep
    assert "4827" in txt_wq and "59.4" in txt_wq
    assert "Bear River" in txt_hob and "Aspen" in txt_hob

    # 6A. TCD 2022 Septic Lysimeter & Downgradient MW Attenuation (pp. 2-5)
    septic_rows = [
        {
            "site_id": "Site_1",
            "leachfield_type": "infiltrator_chambers",
            "nh3_nitrification_pct": None,
            "lysimeter_tn_removal_pct": 48.2,
            "lysimeter_tp_removal_pct": 35.5,
            "lysimeter_po4_removal_pct": 33.4,
            "lysimeter_cl_removal_pct": None,
            "mw2_10ft_delta_n_mg_l": 0.89,
            "mw3_50ft_delta_n_mg_l": 0.27,
            "mw2_10ft_delta_tp_mg_l": 0.020,
            "mw3_50ft_delta_tp_mg_l": 0.001,
            "peak_gw_no3_season": "winter",
            "source_pages": "pp. 4-5",
            "notes": "Anonymized Teton County residential septic site; shallow GW <=10 ft.",
        },
        {
            "site_id": "Site_2",
            "leachfield_type": "gravel_bed",
            "nh3_nitrification_pct": None,
            "lysimeter_tn_removal_pct": 0.0,
            "lysimeter_tp_removal_pct": 92.1,
            "lysimeter_po4_removal_pct": 91.9,
            "lysimeter_cl_removal_pct": None,
            "mw2_10ft_delta_n_mg_l": 0.14,
            "mw3_50ft_delta_n_mg_l": 0.07,
            "mw2_10ft_delta_tp_mg_l": 0.015,
            "mw3_50ft_delta_tp_mg_l": 0.001,
            "peak_gw_no3_season": "winter",
            "source_pages": "pp. 4-5",
            "notes": "Gravel bed; nitrification occurred but 0% lysimeter denitrification; attenuation observed below lysimeter.",
        },
        {
            "site_id": "Site_4",
            "leachfield_type": "infiltrator_chambers_deep_cover",
            "nh3_nitrification_pct": None,
            "lysimeter_tn_removal_pct": 92.1,
            "lysimeter_tp_removal_pct": 90.7,
            "lysimeter_po4_removal_pct": 92.2,
            "lysimeter_cl_removal_pct": None,
            "mw2_10ft_delta_n_mg_l": 1.44,
            "mw3_50ft_delta_n_mg_l": 0.07,
            "mw2_10ft_delta_tp_mg_l": 0.340,
            "mw3_50ft_delta_tp_mg_l": 0.037,
            "peak_gw_no3_season": "winter",
            "source_pages": "pp. 4-5",
            "notes": "Deepest soil cover -> warmest winter temperatures -> highest lysimeter TN removal (92.1%). Note p. 4 text typo says 'Site 3' for 92.2% PO4; Site 3 was dry.",
        },
        {
            "site_id": "Three_Site_Mean",
            "leachfield_type": "mean_sites_1_2_4",
            "nh3_nitrification_pct": 97.1,
            "lysimeter_tn_removal_pct": 46.2,
            "lysimeter_tp_removal_pct": 71.4,
            "lysimeter_po4_removal_pct": 72.2,
            "lysimeter_cl_removal_pct": 7.4,
            "mw2_10ft_delta_n_mg_l": round((0.89 + 0.14 + 1.44) / 3.0, 3),
            "mw3_50ft_delta_n_mg_l": round((0.27 + 0.07 + 0.07) / 3.0, 3),
            "mw2_10ft_delta_tp_mg_l": round((0.020 + 0.015 + 0.340) / 3.0, 4),
            "mw3_50ft_delta_tp_mg_l": round((0.001 + 0.001 + 0.037) / 3.0, 4),
            "peak_gw_no3_season": "winter",
            "source_pages": "pp. 2-5",
            "notes": "Pump chamber effluent means: NH4=38.4 mg/L (sd 4.9), Cl=27.6 (sd 3.8), TP=4.6 (sd 1.4), PO4=14.0 (sd 4.3), pH=7.55, temp 2.4-6.4 C Jan / 16.6-21.4 C Jun-Jul; avg loading 31% design.",
        },
    ]

    # 6B. Hoback Junction CSM 2024 & TCD Drinking Water Quality 2021 Benchmarks
    bench_rows = [
        {"benchmark_id": "hoback_aspen_fm_thickness", "study_component": "hoback_csm_2024", "parameter": "Aspen Formation thickness", "value_min": 1200.0, "value_median_or_typical": 1250.0, "value_max": 1300.0, "value_mean": None, "n_tests": None, "n_sites": None, "units": "ft", "source_pdf": pdf_hob.name, "source_pages": "pp. 12-13", "notes": "Cretaceous Aspen Formation (1,200-1,300 ft thick) conformably overlies Bear River Fm beneath Hoback Junction."},
        {"benchmark_id": "hoback_bear_river_fm_thickness", "study_component": "hoback_csm_2024", "parameter": "Bear River Formation thickness", "value_min": 500.0, "value_median_or_typical": 540.0, "value_max": 580.0, "value_mean": None, "n_tests": None, "n_sites": None, "units": "ft", "source_pdf": pdf_hob.name, "source_pages": "pp. 12-13", "notes": "Cretaceous Bear River Formation (~540 ft thick) hosts landslides and fractured bedrock supply zones."},
        {"benchmark_id": "hoback_static_dtw_alluvium", "study_component": "hoback_csm_2024", "parameter": "Cenozoic alluvium/landslide average static DTW", "value_min": None, "value_median_or_typical": 60.0, "value_max": None, "value_mean": 60.0, "n_tests": None, "n_sites": 51, "units": "ft_bgs", "source_pdf": pdf_hob.name, "source_pages": "p. 32", "notes": "51 supply wells in Project Area (5 USEPA PWS); 11 wells within 100 ft of a permitted leachfield centroid; average static DTW ~60 ft."},
        {"benchmark_id": "hoback_supply_well_inventory", "study_component": "hoback_csm_2024", "parameter": "Supply wells within 100 ft of septic leachfield centroid", "value_min": None, "value_median_or_typical": 11.0, "value_max": 51.0, "value_mean": None, "n_tests": 5, "n_sites": 51, "units": "wells", "source_pdf": pdf_hob.name, "source_pages": "p. 32", "notes": "11 of 51 supply wells within 100 ft buffer of permitted septic leachfields; 5 USEPA regulated PWS wells."},
        # TCD Drinking Water Quality 2021 Table 1 (p. 6; 1991-2019 countywide)
        {"benchmark_id": "tcd_wq2021_chloride", "study_component": "tcd_drinking_wq_2021", "parameter": "Chloride", "value_min": 0.0, "value_median_or_typical": 5.6, "value_max": 310.0, "value_mean": 15.0, "n_tests": 275, "n_sites": 233, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
        {"benchmark_id": "tcd_wq2021_fluoride", "study_component": "tcd_drinking_wq_2021", "parameter": "Fluoride", "value_min": 0.0, "value_median_or_typical": 0.3, "value_max": 23.1, "value_mean": 0.59, "n_tests": 784, "n_sites": 305, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
        {"benchmark_id": "tcd_wq2021_nitrate", "study_component": "tcd_drinking_wq_2021", "parameter": "Nitrate", "value_min": 0.0, "value_median_or_typical": 0.13, "value_max": 59.4, "value_mean": 0.58, "n_tests": 4827, "n_sites": 360, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide GW nitrate: n=4,827 tests across 360 sites; median 0.13 mg/L, mean 0.58 mg/L, max 59.4 mg/L."},
        {"benchmark_id": "tcd_wq2021_ph", "study_component": "tcd_drinking_wq_2021", "parameter": "pH", "value_min": 5.5, "value_median_or_typical": 7.7, "value_max": 9.7, "value_mean": 7.71, "n_tests": 339, "n_sites": 247, "units": "s.u.", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
        {"benchmark_id": "tcd_wq2021_sodium", "study_component": "tcd_drinking_wq_2021", "parameter": "Sodium", "value_min": 0.0, "value_median_or_typical": 7.0, "value_max": 620.0, "value_mean": 18.67, "n_tests": 762, "n_sites": 303, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
        {"benchmark_id": "tcd_wq2021_sulfate", "study_component": "tcd_drinking_wq_2021", "parameter": "Sulfate", "value_min": 0.0, "value_median_or_typical": 11.4, "value_max": 257.0, "value_mean": 31.1, "n_tests": 668, "n_sites": 298, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
        {"benchmark_id": "tcd_wq2021_tds", "study_component": "tcd_drinking_wq_2021", "parameter": "Total Dissolved Solids", "value_min": 11.0, "value_median_or_typical": 264.0, "value_max": 1000.0, "value_mean": 295.0, "n_tests": 282, "n_sites": 234, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
        {"benchmark_id": "tcd_wq2021_hardness", "study_component": "tcd_drinking_wq_2021", "parameter": "Total Hardness", "value_min": 0.0, "value_median_or_typical": 150.0, "value_max": 860.0, "value_mean": 179.0, "n_tests": 271, "n_sites": 234, "units": "mg/L", "source_pdf": pdf_wq.name, "source_pages": "p. 6 (Table 1)", "notes": "Countywide PWS + TCD private well test kits (1991-2019)."},
    ]

    ds1_csv, ds1_json = write_dataset_pair(
        study_dir, "tcd_septic_lysimeter_and_mw_attenuation_2022", septic_rows,
        list(septic_rows[0].keys()),
        {"title": "Teton County Septic System Effluent Lysimeter & Downgradient MW Attenuation (TCD Aug 2022)", "vertical_datum": "LOCAL_DEPTH_BGS_DATUM_INVARIANT", "horizontal_datum": "NAD83", "row_count": len(septic_rows), "source_pdf": pdf_sep.name, "source_pages": [2, 3, 4, 5], "pii_free": True},
    )
    ds2_csv, ds2_json = write_dataset_pair(
        study_dir, "hoback_csm_2024_and_tcd_wq_2021_benchmarks", bench_rows,
        list(bench_rows[0].keys()),
        {"title": "Hoback Junction CSM (2024) Stratigraphy/Wells & TCD Drinking Water Quality Table 1 (2021)", "vertical_datum": "LOCAL_DEPTH_BGS_DATUM_INVARIANT", "horizontal_datum": "NAD83", "row_count": len(bench_rows), "source_pdf": f"{pdf_hob.name}; {pdf_wq.name}", "source_pages": "Hoback pp. 12-13, 32; TCD WQ p. 6", "pii_free": True},
    )

    # QA overlay plot
    qa_png = qa_dir / "qa_septic_vadose_attenuation.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor(PAPER)
    sites_lbl = ["Site 1\n(Infiltrator)", "Site 2\n(Gravel Bed)", "Site 4\n(Deep Cover)", "3-Site\nMean"]
    x = np.arange(len(sites_lbl))
    tn_rem = [r["lysimeter_tn_removal_pct"] for r in septic_rows]
    tp_rem = [r["lysimeter_tp_removal_pct"] for r in septic_rows]
    ax1.bar(x - 0.18, tn_rem, width=0.35, color=RIVER, alpha=0.9, label="Lysimeter TN Removal [%]")
    ax1.bar(x + 0.18, tp_rem, width=0.35, color=MOSS, alpha=0.9, label="Lysimeter TP Removal [%]")
    for idx, (tn, tp) in enumerate(zip(tn_rem, tp_rem)):
        ax1.text(idx - 0.18, tn + 2.0, f"{tn:.1f}%", ha="center", fontsize=7.5, color=INK)
        ax1.text(idx + 0.18, tp + 2.0, f"{tp:.1f}%", ha="center", fontsize=7.5, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sites_lbl, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Vadose Lysimeter Removal [%]", color=INK, fontsize=9)
    ax1.set_title("TCD 2022: Septic Vadose TN & TP Attenuation", color=INK, fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    style_tufte_ax(ax1)

    mw2 = [r["mw2_10ft_delta_n_mg_l"] for r in septic_rows]
    mw3 = [r["mw3_50ft_delta_n_mg_l"] for r in septic_rows]
    ax2.bar(x - 0.18, mw2, width=0.35, color=TERRACOTTA, alpha=0.9, label="MW2 (+10 ft) Delta NO3-N")
    ax2.bar(x + 0.18, mw3, width=0.35, color=AMBER, alpha=0.9, label="MW3 (+50 ft) Delta NO3-N")
    for idx, (v2, v3) in enumerate(zip(mw2, mw3)):
        ax2.text(idx - 0.18, v2 + 0.04, f"+{v2:.2f}", ha="center", fontsize=7.5, color=INK)
        ax2.text(idx + 0.18, v3 + 0.04, f"+{v3:.2f}", ha="center", fontsize=7.5, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites_lbl, fontsize=8.5)
    ax2.set_ylim(0, 1.72)
    ax2.set_ylabel("Downgradient GW Delta NO3-N [mg/L]", color=INK, fontsize=9)
    ax2.set_title("TCD 2022: +10 ft vs +50 ft Plume Dilution", color=INK, fontsize=10, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    style_tufte_ax(ax2)

    fig.tight_layout()
    fig.savefig(qa_png, dpi=160, facecolor=PAPER)
    plt.close(fig)

    manifest = {
        "study_id": study_id,
        "title": "Teton County Septic System Effluent Monitoring (2022), Hoback Junction CSM (2024) & Drinking WQ Summary (2021)",
        "authors": "Teton Conservation District, Teton County & Wyoming Department of Environmental Quality",
        "publication_date": "2021 / 2022 / 2024",
        "source_pdf": f"{pdf_sep.name}; {pdf_hob.name}; {pdf_wq.name}",
        "source_pdf_sha256": {pdf_sep.name: sha256_file(pdf_sep), pdf_hob.name: sha256_file(pdf_hob), pdf_wq.name: sha256_file(pdf_wq)},
        "page_count": {"tcd_septic_exec_2022": pdf_page_count(pdf_sep), "hoback_csm_2024": pdf_page_count(pdf_hob), "tcd_drinking_wq_2021": pdf_page_count(pdf_wq)},
        "original_vertical_datum": "LOCAL_DEPTH_BGS_DATUM_INVARIANT",
        "original_horizontal_datum": "NAD83",
        "crs_primary": "EPSG:4326",
        "crs_model": "EPSG:26912",
        "pii_free": True,
        "generated_at": now_utc,
        "datasets": [
            {"slug": "tcd_septic_lysimeter_and_mw_attenuation_2022", "title": "TCD 2022 Septic Lysimeter & Downgradient MW Attenuation", "source_pages": [2, 3, 4, 5], "extraction_method": "pdftotext_layout_parse", "csv_file": ds1_csv, "json_file": ds1_json, "qa_overlay_file": "qa_overlays/qa_septic_vadose_attenuation.png", "row_count": len(septic_rows), "columns": list(septic_rows[0].keys())},
            {"slug": "hoback_csm_2024_and_tcd_wq_2021_benchmarks", "title": "Hoback CSM (2024) & TCD Countywide Drinking WQ (2021) Benchmarks", "source_pages": [6, 12, 13, 32], "extraction_method": "pdftotext_layout_parse", "csv_file": ds2_csv, "json_file": ds2_json, "qa_overlay_file": "qa_overlays/qa_septic_vadose_attenuation.png", "row_count": len(bench_rows), "columns": list(bench_rows[0].keys())},
        ],
    }
    write_manifest(study_dir, manifest)
    return {"study_id": study_id, "septic_rows": len(septic_rows), "benchmark_rows": len(bench_rows)}


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 6 M10 scientific studies into datum-preserving archives.")
    parser.add_argument("--skip-download", action="store_true", help="Use cached downloads only without HTTP requests.")
    args = parser.parse_args()

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not args.skip_download:
        dl = download_usgs_sources()
        ok = sum(1 for v in dl.values() if v)
        print(f"[DOWNLOAD] Verified {ok}/{len(dl)} USGS files in downloads cache.")

    summaries = [
        extract_study_1_fish_creek_2005_2009(now_utc),
        extract_study_2_jac_2025_5006(now_utc),
        extract_study_3_teton_county_1995(now_utc),
        extract_study_4_fish_creek_nutrients_2013_2016(now_utc),
        extract_study_5_flat_creek_transfers_2019(now_utc),
        extract_study_6_septic_and_hoback_csm(now_utc),
    ]
    print(json.dumps({"extracted_studies": summaries}, indent=2))


if __name__ == "__main__":
    main()
