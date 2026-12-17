#!/usr/bin/env python3
"""Stdlib-only validation tests for out-of-sample hydrogeologic studies
(GRTE Kelly 2026 & WSEO West Bank 2005) and the served HTML report.

Run under system Python 3.12 (stdlib only):
    PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s tests -p "*_test.py" -v
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import unittest
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDIES_ROOT = Path("/hd2/data/powjh-water-map/studies")
KELLY_DIR = STUDIES_ROOT / "grte_kelly_2026"
WB_DIR = STUDIES_ROOT / "west_bank_2005"
REPORT_DIR = Path("/hd2/cache/powjh-water-map/eval_runs/studies_validation")
DEPLOY_MANIFEST = REPO_ROOT / "data" / "deploy_manifest.json"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
VALID_VERDICTS = {
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "MODEL_BLIND_SPOT",
    "REFUTED",
}

FORBIDDEN_PII_KEYS = {
    "firstname",
    "lastname",
    "company",
    "facilityname",
    "createdby",
    "first_name",
    "last_name",
    "owner",
    "owner_name",
    "applicant",
}

FORBIDDEN_SURNAMES_RE = re.compile(
    r"\b("
    r"fehrenback|schwab|kellet|piper|sayers|"
    r"studley|ablondi|harmon|stockdale|carr|beesley|larson"
    r")\b",
    re.IGNORECASE,
)

FORBIDDEN_PII_TOKENS_RE = re.compile(
    r"\b(FirstName|LastName|CreatedBy|FacilityName)\b"
)

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


class _LinkAndImgParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.img_srcs: list[str] = []
        self.a_hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "img":
            src = attr_map.get("src")
            if src:
                self.img_srcs.append(src)
        elif tag == "a":
            href = attr_map.get("href")
            if href:
                self.a_hrefs.append(href)


def _walk_json_keys(obj: Any, found: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_PII_KEYS:
                found.append(str(k))
            _walk_json_keys(v, found)
    elif isinstance(obj, list):
        for item in obj:
            _walk_json_keys(item, found)


class StudiesValidationTest(unittest.TestCase):
    def test_01_directory_and_schema_completeness(self) -> None:
        for study_dir, expected_id, min_datasets in (
            (KELLY_DIR, "grte_kelly_2026", 10),
            (WB_DIR, "west_bank_2005", 6),
        ):
            manifest_path = study_dir / "manifest.json"
            eval_path = study_dir / "claims_evaluation.json"
            self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
            self.assertTrue(eval_path.is_file(), f"Missing {eval_path}")

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            claims_eval = json.loads(eval_path.read_text(encoding="utf-8"))

            self.assertEqual(manifest.get("study_id"), expected_id)
            self.assertIs(manifest.get("pii_free"), True)
            self.assertEqual(claims_eval.get("study_id"), expected_id)
            self.assertIs(claims_eval.get("pii_free"), True)
            self.assertIs(claims_eval.get("blind_out_of_sample"), True)

            datasets = manifest.get("datasets") or []
            self.assertGreaterEqual(len(datasets), min_datasets)

            for ds in datasets:
                csv_path = study_dir / ds["csv_file"]
                json_path = study_dir / ds["json_file"]
                self.assertTrue(csv_path.is_file(), f"Missing CSV {csv_path}")
                self.assertGreater(csv_path.stat().st_size, 0)
                self.assertTrue(json_path.is_file(), f"Missing JSON {json_path}")
                self.assertGreater(json_path.stat().st_size, 0)

                payload = json.loads(json_path.read_text(encoding="utf-8"))
                self.assertIs(payload.get("meta", {}).get("pii_free"), True)
                self.assertEqual(len(payload.get("records") or []), ds["row_count"])

                qa_file = ds.get("qa_overlay_file")
                if qa_file:
                    qa_path = study_dir / qa_file
                    self.assertTrue(qa_path.is_file(), f"Missing QA PNG {qa_path}")
                    with qa_path.open("rb") as fh:
                        self.assertEqual(fh.read(8), PNG_MAGIC, f"Invalid PNG {qa_path}")

                for extra_qa in (ds.get("qa_metrics") or {}).get("qa_overlays") or []:
                    qa_path = study_dir / extra_qa
                    self.assertTrue(qa_path.is_file(), f"Missing QA PNG {qa_path}")
                    with qa_path.open("rb") as fh:
                        self.assertEqual(fh.read(8), PNG_MAGIC, f"Invalid PNG {qa_path}")

            # Check all M8a validation plots referenced by claims exist and are valid PNGs
            plot_files = {c["validation_plot"] for c in claims_eval["claims"] if c.get("validation_plot")}
            self.assertGreaterEqual(len(plot_files), 3)
            for pf in plot_files:
                p = study_dir / "m8a_plots" / pf
                self.assertTrue(p.is_file(), f"Missing M8a plot {p}")
                with p.open("rb") as fh:
                    self.assertEqual(fh.read(8), PNG_MAGIC, f"Invalid PNG {p}")

    def test_02_kelly_extraction_fidelity_invariants(self) -> None:
        # Slide 21: Bonney House vs Gros Ventre River hourly time series
        p21 = json.loads(
            (KELLY_DIR / "datasets" / "bonney_house_gvr_timeseries_p21.json").read_text(encoding="utf-8")
        )["records"]
        well_vals = [float(r["value"]) for r in p21 if r["series_id"] == "NPS-BH-65"]
        riv_vals = [float(r["value"]) for r in p21 if r["series_id"] != "NPS-BH-65"]
        self.assertGreaterEqual(len(well_vals), 500)
        self.assertGreaterEqual(len(riv_vals), 500)
        self.assertGreaterEqual(min(well_vals), 6623.2)
        self.assertLessEqual(max(well_vals), 6623.7)
        self.assertGreaterEqual(min(riv_vals), 0.0)
        self.assertLessEqual(max(riv_vals), 600.0)

        # Slide 31: TW2 pumping test
        p31 = json.loads(
            (KELLY_DIR / "datasets" / "tw2_pumping_step_24hr_p31.json").read_text(encoding="utf-8")
        )["records"]
        self.assertGreaterEqual(len(p31), 1000)
        tw2_24 = [
            float(r["drawdown_ft"])
            for r in p31
            if r["well_id"] == "TW2" and "24" in str(r["test_phase"]).lower()
        ]
        self.assertGreaterEqual(len(tw2_24), 500)
        self.assertGreaterEqual(max(tw2_24), 120.0)
        self.assertLessEqual(max(tw2_24), 130.0)

        # Slide 33: TW1 pumping test with 11-hr abrupt boundary drop
        p33_doc = json.loads(
            (KELLY_DIR / "datasets" / "tw1_pumping_step_24hr_p33.json").read_text(encoding="utf-8")
        )
        p33 = p33_doc["records"]
        self.assertGreaterEqual(len(p33), 1000)
        tw1_24 = [
            (float(r["elapsed_min"]), float(r["drawdown_ft"]))
            for r in p33
            if r["well_id"] == "TW1" and "24" in str(r["test_phase"]).lower()
        ]
        self.assertGreaterEqual(len(tw1_24), 500)
        self.assertGreaterEqual(max(dd for _, dd in tw1_24), 85.0)
        onset = float(p33_doc["meta"]["qa_metrics"]["tw1_abrupt_drop_onset_min"])
        self.assertGreaterEqual(onset, 600.0)
        self.assertLessEqual(onset, 720.0)

        # Slide 42: 10 nitrate bars matching expected reference values within 0.05 mg/L
        p42 = json.loads(
            (KELLY_DIR / "datasets" / "water_quality_and_nitrate_p40_41_42.json").read_text(encoding="utf-8")
        )["records"]
        expected_no3 = [0.11, 0.16, 0.13, 0.76, 1.38, 1.83, 1.54, 1.41, 6.6, 17.0]
        self.assertEqual(len(p42), 10)
        for rec, exp in zip(p42, expected_no3):
            self.assertAlmostEqual(float(rec["nitrate_mg_l"]), exp, delta=0.05)

    def test_03_westbank_extraction_fidelity_invariants(self) -> None:
        # Appendix C: exact 50 wells inside M8a UTM bounds
        appc = json.loads(
            (WB_DIR / "datasets" / "monitoring_wells_master_appc_p65.json").read_text(encoding="utf-8")
        )["records"]
        self.assertEqual(len(appc), 50)
        for w in appc:
            self.assertGreaterEqual(float(w["utm_e_m"]), 504500.0)
            self.assertLessEqual(float(w["utm_e_m"]), 540000.0)
            self.assertGreaterEqual(float(w["utm_n_m"]), 4788000.0)
            self.assertLessEqual(float(w["utm_n_m"]), 4837000.0)

        # Cross-sections: 36 charts (6 transects x 3 years x 2 modes) & Surface - Water ~= DTW within 0.15 ft
        xsec_doc = json.loads(
            (WB_DIR / "datasets" / "cross_sections_36charts_p24_48.json").read_text(encoding="utf-8")
        )
        xsec = xsec_doc["records"]
        combos = {(r["transect"], int(r["year"]), r["chart_mode"]) for r in xsec}
        self.assertEqual(len(combos), 36)
        self.assertEqual(len({r["transect"] for r in xsec}), 6)
        self.assertEqual({int(r["year"]) for r in xsec}, {1998, 1999, 2002})
        self.assertEqual({r["chart_mode"] for r in xsec}, {"elevation", "dtw"})

        # Directly verify Surface_Elev - Water_Elev vs DTW from records
        surf_map: dict[tuple[str, int, str], float] = {}
        wt_map: dict[tuple[str, int, str, str], float] = {}
        dtw_map: dict[tuple[str, int, str, str], float] = {}
        for r in xsec:
            if r.get("is_stream"):
                continue
            key_base = (r["transect"], int(r["year"]), r["station_id"])
            if r["chart_mode"] == "elevation":
                if r["series"] == "surface_elevation":
                    surf_map[key_base] = float(r["y_val_ft"])
                elif r["series"] in ("early_summer", "late_fall"):
                    wt_map[(*key_base, r["series"])] = float(r["y_val_ft"])
            elif r["chart_mode"] == "dtw" and r["series"] in ("early_summer", "late_fall"):
                dtw_map[(*key_base, r["series"])] = float(r["y_val_ft"])

        errs = []
        for k, dtw_val in dtw_map.items():
            base = k[:3]
            if base in surf_map and k in wt_map:
                errs.append(abs((surf_map[base] - wt_map[k]) - dtw_val))
        self.assertGreaterEqual(len(errs), 200)
        self.assertLess(max(errs), 0.15)
        self.assertLess(statistics.median(errs), 0.05)

        # Appendix D: 49 unique wells, TC-12 noted absent, range MedAE < 0.75 ft vs App. C
        appd_doc = json.loads(
            (WB_DIR / "datasets" / "appendix_d_hydrographs_49wells_p68_92.json").read_text(encoding="utf-8")
        )
        appd = appd_doc["records"]
        unique_wells = {r["well_id"] for r in appd}
        self.assertEqual(len(unique_wells), 49)
        self.assertNotIn("TC-12", unique_wells)
        self.assertNotIn("TC-11_DUP", unique_wells)
        qm = appd_doc["meta"]["qa_metrics"]
        self.assertEqual(qm.get("omitted_well_in_report"), "TC-12")
        self.assertIs(qm.get("duplicate_tc11_verification", {}).get("omitted_from_unique_series"), True)
        self.assertLess(float(qm["appc_range_med_abs_diff_ft"]), 0.75)

    def test_04_scorecard_22_claims_completeness(self) -> None:
        kelly_eval = json.loads((KELLY_DIR / "claims_evaluation.json").read_text(encoding="utf-8"))
        wb_eval = json.loads((WB_DIR / "claims_evaluation.json").read_text(encoding="utf-8"))

        self.assertEqual(len(kelly_eval["claims"]), 10)
        self.assertEqual(len(wb_eval["claims"]), 12)
        self.assertEqual([c["claim_id"] for c in kelly_eval["claims"]], [f"K-{i:02d}" for i in range(1, 11)])
        self.assertEqual([c["claim_id"] for c in wb_eval["claims"]], [f"WB-{i:02d}" for i in range(1, 13)])

        combined = {v: 0 for v in VALID_VERDICTS}
        for doc in (kelly_eval, wb_eval):
            counts = {v: 0 for v in VALID_VERDICTS}
            for c in doc["claims"]:
                verdict = c["verdict"]
                self.assertIn(verdict, VALID_VERDICTS)
                counts[verdict] += 1
                combined[verdict] += 1
                for req in (
                    "source_pages",
                    "study_claim",
                    "m8a_result_summary",
                    "root_cause_analysis",
                    "m9_fix_recommendation",
                ):
                    self.assertTrue(str(c.get(req) or "").strip(), f"{c['claim_id']} missing {req}")

            s = doc["summary"]
            self.assertEqual(s["total_claims"], len(doc["claims"]))
            self.assertEqual(s["supported"], counts["SUPPORTED"])
            self.assertEqual(s["partially_supported"], counts["PARTIALLY_SUPPORTED"])
            self.assertEqual(s["model_blind_spot"], counts["MODEL_BLIND_SPOT"])
            self.assertEqual(s["refuted"], counts["REFUTED"])

        self.assertEqual(sum(combined.values()), 22)
        self.assertEqual(combined["SUPPORTED"], 8)
        self.assertEqual(combined["PARTIALLY_SUPPORTED"], 8)
        self.assertEqual(combined["MODEL_BLIND_SPOT"], 4)
        self.assertEqual(combined["REFUTED"], 2)

    def test_05_ironclad_zero_pii_and_zero_emoji_scan(self) -> None:
        scan_roots = [KELLY_DIR, WB_DIR, REPORT_DIR]
        scanned_files = 0
        for root in scan_roots:
            self.assertTrue(root.is_dir(), f"Missing directory {root}")
            for p in sorted(root.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in (".json", ".csv", ".html"):
                    continue
                scanned_files += 1
                text = p.read_text(encoding="utf-8")

                # 1. Zero emoji codepoints
                em = EMOJI_RE.search(text)
                self.assertIsNone(em, f"Emoji found in {p}: {em.group(0) if em else ''}")

                # 2. Zero forbidden private surnames
                sm = FORBIDDEN_SURNAMES_RE.search(text)
                self.assertIsNone(sm, f"Forbidden surname found in {p}: {sm.group(0) if sm else ''}")

                # 3. Zero forbidden WSEO PII field tokens
                tm = FORBIDDEN_PII_TOKENS_RE.search(text)
                self.assertIsNone(tm, f"Forbidden PII token found in {p}: {tm.group(0) if tm else ''}")

                # 4. Zero forbidden PII keys in JSON or CSV header
                if p.suffix.lower() == ".json":
                    bad_keys: list[str] = []
                    _walk_json_keys(json.loads(text), bad_keys)
                    self.assertEqual(bad_keys, [], f"Forbidden JSON PII keys in {p}: {bad_keys}")
                elif p.suffix.lower() == ".csv":
                    with p.open("r", encoding="utf-8", newline="") as fh:
                        reader = csv.reader(fh)
                        header = next(reader, [])
                    bad_cols = [c for c in header if c.strip().lower() in FORBIDDEN_PII_KEYS]
                    self.assertEqual(bad_cols, [], f"Forbidden CSV PII columns in {p}: {bad_cols}")

        # 2x(manifest+claims+datasets) in studies + staged downloads + index.html
        self.assertGreaterEqual(scanned_files, 70)

    def test_06_app_bundle_zero_impact_html_links_and_http_8141(self) -> None:
        # 1. App bundle budget unchanged
        self.assertTrue(DEPLOY_MANIFEST.is_file())
        dm = json.loads(DEPLOY_MANIFEST.read_text(encoding="utf-8"))
        self.assertLessEqual(int(dm["totals"]["initial_map_load_gzip_bytes"]), 1048576)

        # 2. HTML exists and all relative <img> and <a> targets exist & are non-empty
        index_html = REPORT_DIR / "index.html"
        self.assertTrue(index_html.is_file(), f"Missing {index_html}")
        raw_html = index_html.read_text(encoding="utf-8")

        parser = _LinkAndImgParser()
        parser.feed(raw_html)

        self.assertGreaterEqual(len(parser.img_srcs), 30)
        checked_imgs: set[str] = set()
        for src in parser.img_srcs:
            if src.startswith(("http://", "https://", "data:")):
                continue
            target = (REPORT_DIR / src).resolve()
            self.assertTrue(target.is_file(), f"Broken <img src='{src}'> -> {target}")
            self.assertGreater(target.stat().st_size, 0)
            checked_imgs.add(src)

        # Confirm all 8 validation plots + 22 QA overlays are linked
        val_imgs = {s for s in checked_imgs if s.startswith("assets/val_")}
        qa_imgs = {s for s in checked_imgs if s.startswith("assets/qa_")}
        self.assertEqual(len(val_imgs), 8)
        self.assertEqual(len(qa_imgs), 22)

        dl_hrefs: set[str] = set()
        for href in parser.a_hrefs:
            if href.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target = (REPORT_DIR / href).resolve()
            self.assertTrue(target.is_file(), f"Broken <a href='{href}'> -> {target}")
            self.assertGreater(target.stat().st_size, 0)
            if href.startswith("downloads/"):
                dl_hrefs.add(href)
        self.assertGreaterEqual(len(dl_hrefs), 36)

        # 3. Live HTTP :8141 check (closes connection cleanly to avoid ResourceWarning)
        url = "http://127.0.0.1:8141/studies_validation/"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                self.assertIn("Hydrogeologic Studies Extraction", body)
                self.assertIn("K-10", body)
                self.assertIn("WB-12", body)
        except urllib.error.URLError as exc:
            self.fail(f"Live :8141 server unavailable at {url}: {exc}")


if __name__ == "__main__":
    unittest.main()
