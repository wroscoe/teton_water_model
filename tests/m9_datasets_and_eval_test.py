#!/usr/bin/env python3
"""Stdlib-only validation tests for M9 datum-ported datasets, zero-leakage
split, M9 transport/wastewater contracts, zero deploy_manifest bloat, and
the M8a vs. M9 evaluation report served on :8141/m9_eval/.

Run under system Python 3.12 (stdlib only):
    PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s tests -p "*_test.py" -v
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import struct
import subprocess
import unittest
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDIES_ROOT = Path("/hd2/data/powjh-water-map/studies")
CALIB_DIR = Path("/hd2/data/powjh-water-map/inputs/m9_calibration")
HOLDOUT_DIR = Path("/hd2/data/powjh-water-map/eval_vault/studies_holdout_navd88")
M9_TRANSPORT_DIR = Path("/hd2/cache/powjh-water-map/m9_runs/transport")
M9_EVAL_DIR = Path("/hd2/cache/powjh-water-map/m9_runs/eval")
M9_REPORT_DIR = Path("/hd2/cache/powjh-water-map/eval_runs/m9_eval")
DEPLOY_MANIFEST = REPO_ROOT / "data" / "deploy_manifest.json"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

REQUIRED_PROVENANCE_FIELDS = (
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


class _HtmlAssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.img_srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            amap = dict(attrs)
            src = amap.get("src")
            if src:
                self.img_srcs.append(src)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _walk_json_keys(obj: Any, found: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_PII_KEYS:
                found.append(str(k))
            _walk_json_keys(v, found)
    elif isinstance(obj, list):
        for item in obj:
            _walk_json_keys(item, found)


class M9DatasetsAndEvalTest(unittest.TestCase):
    def test_01_raw_studies_sha256_immutability(self) -> None:
        cal_manifest_p = CALIB_DIR / "calibration_manifest.json"
        self.assertTrue(cal_manifest_p.is_file(), f"Missing {cal_manifest_p}")
        cal_manifest = json.loads(cal_manifest_p.read_text(encoding="utf-8"))
        self.assertIs(cal_manifest.get("original_studies_immutable_verified"), True)
        digests = cal_manifest.get("original_study_input_sha256") or {}
        self.assertGreaterEqual(len(digests), 20, "Expected SHA-256 table of raw study inputs")
        for rel_path, expected_sha in digests.items():
            full_p = STUDIES_ROOT / rel_path
            self.assertTrue(full_p.is_file(), f"Original study input missing: {full_p}")
            actual_sha = _sha256_file(full_p)
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"Original study archive mutated: {rel_path}",
            )

    def test_02_zero_outer_test_leakage(self) -> None:
        cal_manifest = json.loads((CALIB_DIR / "calibration_manifest.json").read_text(encoding="utf-8"))
        ho_manifest = json.loads((HOLDOUT_DIR / "holdout_manifest.json").read_text(encoding="utf-8"))
        self.assertIs(cal_manifest.get("zero_outer_test_leakage_verified"), True)
        self.assertIs(ho_manifest.get("zero_outer_test_leakage_verified"), True)

        sa = cal_manifest["split_audit"]
        self.assertEqual(sa["dev_vs_outer_overlap_count"], 0)
        self.assertEqual(sa["outer_test_wells_in_calibration_dir"], 0)
        self.assertEqual(sa["kelly_wells_in_calibration_dir"], 0)
        self.assertIs(sa["disjoint_verified"], True)

        outer_wb_ids = set(sa["west_bank_outer_test_ids"])
        kelly_ids = set(sa["kelly_outer_test_ids"])
        self.assertEqual(len(outer_wb_ids), 10)
        self.assertEqual(len(kelly_ids), 6)

        dev_json = json.loads((CALIB_DIR / "west_bank_dev_calibration_navd88.json").read_text(encoding="utf-8"))
        dev_wells = dev_json.get("wells") or []
        self.assertEqual(len(dev_wells), 40)
        dev_ids = {str(w["well_id"]) for w in dev_wells}
        self.assertEqual(len(dev_ids & outer_wb_ids), 0, "outer_test WB well leaked into calibration JSON")
        self.assertEqual(len(dev_ids & kelly_ids), 0, "Kelly well leaked into calibration JSON")
        for w in dev_wells:
            self.assertIn(w.get("split_role"), ("inner_train", "inner_val"))

        with (CALIB_DIR / "west_bank_dev_calibration_navd88.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 40)
        csv_ids = {r["well_id"] for r in rows}
        self.assertEqual(len(csv_ids & outer_wb_ids), 0)
        self.assertEqual(len(csv_ids & kelly_ids), 0)

    def test_03_datum_provenance_fields(self) -> None:
        checks = [
            (CALIB_DIR / "west_bank_dev_calibration_navd88.json", "wells", "NAVD88"),
            (HOLDOUT_DIR / "west_bank_outer_holdout_navd88.json", "wells", "NAVD88"),
            (HOLDOUT_DIR / "kelly_2026_outer_holdout_navd88.json", "wells", "NAVD88"),
        ]
        for path, list_key, expected_target in checks:
            data = json.loads(path.read_text(encoding="utf-8"))
            meta = data.get("meta") or {}
            for field in REQUIRED_PROVENANCE_FIELDS:
                self.assertIn(field, meta, f"Missing provenance meta.{field} in {path.name}")
            self.assertEqual(meta["target_datum"], expected_target)
            self.assertIs(meta["pii_free"], True)
            self.assertNotIn("/hd2/", str(meta["source_pdf"]))
            recs = data.get(list_key) or []
            self.assertGreater(len(recs), 0)
            for rec in recs:
                for field in REQUIRED_PROVENANCE_FIELDS:
                    self.assertIn(field, rec, f"Missing record.{field} in {path.name}")
                self.assertEqual(rec["target_datum"], expected_target)
                self.assertIs(rec["pii_free"], True)
                self.assertNotIn("/hd2/", str(rec["source_pdf"]))
                if path.name.startswith("kelly_"):
                    self.assertEqual(float(rec["datum_shift_ft"]), 0.0)
                else:
                    self.assertIn("dtw_ft", rec)
                    self.assertIn("head_navd88_ft", rec)

        cal_manifest = json.loads((CALIB_DIR / "calibration_manifest.json").read_text(encoding="utf-8"))
        shift = float(cal_manifest["west_bank_datum_audit"]["empirical_median_shift_ft"])
        self.assertAlmostEqual(shift, 4.469, places=2)

    def test_04_zero_pii_and_zero_emojis(self) -> None:
        files_to_scan: list[Path] = []
        for d in (CALIB_DIR, HOLDOUT_DIR, M9_EVAL_DIR, M9_REPORT_DIR):
            if d.is_dir():
                for ext in ("*.json", "*.csv", "*.html"):
                    files_to_scan.extend(sorted(d.glob(ext)))
        self.assertGreater(len(files_to_scan), 8)
        for p in files_to_scan:
            text = p.read_text(encoding="utf-8")
            self.assertIsNone(
                FORBIDDEN_SURNAMES_RE.search(text),
                f"Forbidden homeowner surname found in {p}",
            )
            self.assertIsNone(
                FORBIDDEN_PII_TOKENS_RE.search(text),
                f"Forbidden PII token found in {p}",
            )
            self.assertIsNone(
                EMOJI_RE.search(text),
                f"Emoji codepoint found in {p}",
            )
            if p.suffix == ".json":
                obj = json.loads(text)
                bad_keys: list[str] = []
                _walk_json_keys(obj, bad_keys)
                self.assertEqual(bad_keys, [], f"Forbidden PII keys {bad_keys} in {p}")

    def test_05_zero_deploy_manifest_bloat_and_binary_contracts(self) -> None:
        manifest = json.loads(DEPLOY_MANIFEST.read_text(encoding="utf-8"))
        init_gz = int(manifest["totals"]["initial_map_load_gzip_bytes"])
        self.assertLess(
            init_gz,
            1_048_576,
            f"deploy_manifest initial_map_load_gzip_bytes {init_gz:,} >= 1 MiB budget!",
        )
        # Verify M9 VPL1 retains nc=6 unchanged
        vpl_p = M9_TRANSPORT_DIR / "valley_plumes_2026_init.bin"
        self.assertTrue(vpl_p.is_file(), f"Missing M9 VPL1 {vpl_p}")
        with vpl_p.open("rb") as f:
            hdr_vpl = struct.unpack("<4sHHHHBBBBddddIIIIII8s", f.read(80))
        self.assertEqual(hdr_vpl[0], b"VPL1")
        self.assertEqual((hdr_vpl[3], hdr_vpl[4], hdr_vpl[5], hdr_vpl[6], hdr_vpl[7]), (360, 480, 6, 4, 2))

        # Verify M9 WWF1 on-demand wastewater binary contract (64-byte header, 2ch x 4h, uint16 0.01%)
        wwf_p = M9_TRANSPORT_DIR / "wastewater_fraction_2026.bin"
        self.assertTrue(wwf_p.is_file(), f"Missing M9 WWF1 {wwf_p}")
        with wwf_p.open("rb") as f:
            hdr_wwf = struct.unpack("<4sHHHHBBHddddIII4s", f.read(64))
        self.assertEqual(hdr_wwf[0], b"WWF1")
        self.assertEqual(hdr_wwf[1], 1)
        self.assertEqual((hdr_wwf[3], hdr_wwf[4]), (360, 480))
        self.assertEqual((hdr_wwf[5], hdr_wwf[6], hdr_wwf[7]), (2, 4, 100))

    def test_06_m9_transport_and_eval_gates(self) -> None:
        tr_p = M9_EVAL_DIR / "holdout_transport_m9.json"
        kelly_p = M9_EVAL_DIR / "kelly_claims_m9.json"
        wb_p = M9_EVAL_DIR / "westbank_claims_m9.json"
        for p in (tr_p, kelly_p, wb_p):
            self.assertTrue(p.is_file(), f"Missing M9 eval output {p}")

        tr = json.loads(tr_p.read_text(encoding="utf-8"))
        kh = tr["kelly_and_hwy189_benchmark"]
        cand = kh["candidate"]
        m8a = kh["m8a"]

        # TODO #3: Hwy 189 north-Jackson phantom PFAS streak eliminated (< 0.10 ppt)
        self.assertGreater(m8a["hwy189_north_jackson_pfas_hol_max_ppt"], 2.0)
        self.assertLess(cand["hwy189_north_jackson_pfas_hol_max_ppt"], 0.10)

        # TODO #1: Blind Kelly TW1/TW2 stay clean (< 0.35 mg/L), School #3 rises cleanly vs M8a
        self.assertLess(cand["kelly_nitrate_sites"]["TW1"]["site_hol_max_h_plus_bg"], 0.35)
        self.assertLess(cand["kelly_nitrate_sites"]["TW2"]["site_hol_max_h_plus_bg"], 0.35)
        self.assertGreater(
            cand["kelly_nitrate_sites"]["KELLY-SCH-3"]["site_hol_max_h_plus_bg"],
            1.5,
        )
        self.assertGreater(
            cand["kelly_nitrate_sites"]["KELLY-SCH-3"]["site_hol_max_h_plus_bg"],
            m8a["kelly_nitrate_sites"]["KELLY-SCH-3"]["site_hol_max_h_plus_bg"] * 10.0,
        )

        # TODO #2: 3D % Wastewater 24-site cross-check
        wwc = tr["wastewater_3d_24site_crosscheck"]
        self.assertIs(wwc.get("available"), True)
        self.assertEqual(wwc.get("n_sites"), 24)
        self.assertGreaterEqual(wwc["spearman_total_ws_vs_cz_cons"]["rho"], 0.70)
        self.assertLessEqual(wwc["clean_controls_pct_ws"]["kelly_tw1"], 0.05)
        self.assertLessEqual(wwc["clean_controls_pct_ws"]["jac_jh1"], 0.05)

        # Zero REFUTED study claims in M9 across both Kelly and West Bank
        kelly_m9 = json.loads(kelly_p.read_text(encoding="utf-8"))
        wb_m9 = json.loads(wb_p.read_text(encoding="utf-8"))
        self.assertEqual(kelly_m9["summary"]["refuted"], 0)
        self.assertEqual(wb_m9["summary"]["refuted"], 0)

    def test_07_m9_report_integrity_and_http_200(self) -> None:
        html_p = M9_REPORT_DIR / "index.html"
        metrics_p = M9_REPORT_DIR / "m9_vs_m8a_metrics.json"
        self.assertTrue(html_p.is_file(), f"Missing M9 report {html_p}")
        self.assertTrue(metrics_p.is_file(), f"Missing M9 metrics JSON {metrics_p}")

        html_txt = html_p.read_text(encoding="utf-8")
        # All 22 study claims must appear in the rendered scorecard
        for i in range(1, 11):
            self.assertIn(f"K-{i:02d}", html_txt)
        for i in range(1, 13):
            self.assertIn(f"WB-{i:02d}", html_txt)

        # Honest trade-off reporting required in report
        self.assertIn("13.98", html_txt)
        self.assertIn("6.92", html_txt)

        parser = _HtmlAssetParser()
        parser.feed(html_txt)
        self.assertGreaterEqual(len(parser.img_srcs), 4, "Expected >= 4 embedded comparison figures")
        for src in parser.img_srcs:
            img_p = (M9_REPORT_DIR / src).resolve()
            self.assertTrue(img_p.is_file(), f"Broken report image: {src}")
            with img_p.open("rb") as f:
                self.assertEqual(f.read(8), PNG_MAGIC, f"Invalid PNG magic in {src}")

        # Verify :8141/m9_eval/ serves HTTP 200 cleanly
        url = "http://127.0.0.1:8141/m9_eval/"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8", errors="replace")
                self.assertIn("M8a vs. M9", body)
        except urllib.error.URLError as exc:
            self.fail(f"Failed to fetch {url}: {exc}")

    def test_08_cli_help_and_streamflow_ids_nonzero(self) -> None:
        # Regression: unescaped % in argparse help crashes --help
        venv_py = Path("/home/dev/.venv/bin/python")
        if venv_py.is_file():
            proc = subprocess.run(
                [str(venv_py), str(REPO_ROOT / "scripts" / "run_gpu_valley_1915_2026.py"), "--help"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, f"--help failed: {proc.stderr}")
            self.assertIn("--m9-transport", proc.stdout)

        # Regression: all 5 plotted stream IDs must exist with medae_cfs > 0 in both M8a & M9 streamflow_10yr.json
        expected_stream_ids = (
            "gros_ventre_zenith",
            "snake_below_flat",
            "hoback_jackson",
            "fish_creek_wilson",
            "flat_creek_cache",
        )
        for sf_path in (
            REPO_ROOT / "data" / "streamflow_10yr.json",
            Path("/hd2/cache/powjh-water-map/m9_runs/flow/streamflow_10yr.json"),
        ):
            self.assertTrue(sf_path.is_file(), f"Missing {sf_path}")
            sf = json.loads(sf_path.read_text(encoding="utf-8"))
            by_id = {s["id"]: s.get("stats", {}) for s in sf.get("streams", [])}
            for sid in expected_stream_ids:
                self.assertIn(sid, by_id, f"Stream ID {sid!r} missing from {sf_path}")
                medae = float(by_id[sid]["medae_cfs"])
                self.assertGreater(medae, 0.0, f"Stream ID {sid!r} medae_cfs={medae} <= 0 in {sf_path}")


if __name__ == "__main__":
    unittest.main()
