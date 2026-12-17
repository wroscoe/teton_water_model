#!/usr/bin/env python3
"""Stdlib-only validation tests for M10b scientific evaluation, 78-file study
archive SHA-256 immutability, static anti-leakage firewall, M10b physics &
transport invariants, binary header contracts, CLI --help health, zero PII/emoji
hygiene, and live :8141/m10b_eval/ 4-way report integrity.

Run under system Python 3.12 (stdlib only):
    PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s tests -p "*_test.py" -v
"""

from __future__ import annotations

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
VIRGIN_DIR = Path("/hd2/data/powjh-water-map/eval_vault/m10_virgin_holdout_navd88")
M10B_FLOW_DIR = Path("/hd2/cache/powjh-water-map/m10b_runs/flow")
M10B_TRANS_DIR = Path("/hd2/cache/powjh-water-map/m10b_runs/transport")
M10B_REPORT_DIR = Path("/hd2/cache/powjh-water-map/eval_runs/m10b_eval")
DEPLOY_MANIFEST = REPO_ROOT / "data" / "deploy_manifest.json"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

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

FIREWALL_FORBIDDEN_TOKENS = (
    "m10_virgin_holdout_navd88",
    "studies_holdout_navd88",
    "blind_2025_2026",
    "c_gv3_reach",
)

MODEL_SCRIPTS_TO_AUDIT = (
    "scripts/build_m10_monthly_forcing.py",
    "scripts/build_mf6_grid.py",
    "scripts/build_mf6_gwf.py",
    "scripts/build_gpu_flow_3d.py",
    "scripts/run_gpu_pfas_3d.py",
    "scripts/run_gpu_fish_creek_n.py",
    "scripts/run_gpu_south_park_n.py",
    "scripts/run_gpu_hoback_nitrate.py",
    "scripts/run_gpu_valley_1915_2026.py",
)


class _HtmlImgParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.img_srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            src = dict(attrs).get("src")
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


class M10bEvalTest(unittest.TestCase):
    def test_01_all_78_raw_study_files_sha256_immutable(self) -> None:
        vm_p = VIRGIN_DIR / "virgin_holdout_manifest.json"
        self.assertTrue(vm_p.is_file(), f"Missing {vm_p}")
        vm = json.loads(vm_p.read_text(encoding="utf-8"))
        self.assertIs(vm.get("all_8_studies_immutable_verified"), True)
        digests = vm.get("original_study_input_sha256") or {}
        self.assertEqual(len(digests), 78, f"Expected 78 study SHA-256 digests, got {len(digests)}")
        for rel_path, expected_sha in digests.items():
            full_p = STUDIES_ROOT / rel_path
            self.assertTrue(full_p.is_file(), f"Study file missing: {full_p}")
            self.assertEqual(
                _sha256_file(full_p),
                expected_sha,
                f"Raw study archive mutated: {rel_path}",
            )

    def test_02_static_anti_leakage_and_antihack_firewall(self) -> None:
        for rel in MODEL_SCRIPTS_TO_AUDIT:
            script_p = REPO_ROOT / rel
            self.assertTrue(script_p.is_file(), f"Missing model script {script_p}")
            src = script_p.read_text(encoding="utf-8")
            for tok in FIREWALL_FORBIDDEN_TOKENS:
                self.assertNotIn(
                    tok,
                    src,
                    f"FIREWALL VIOLATION: forbidden token {tok!r} found in {rel}",
                )

    def test_03_m10b_physics_mbu_zone9_and_balluv_invariants(self) -> None:
        cal_p = M10B_FLOW_DIR / "gpu_calibration.json"
        self.assertTrue(cal_p.is_file(), f"Missing {cal_p}")
        cal = json.loads(cal_p.read_text(encoding="utf-8"))
        self.assertEqual(cal.get("model_version"), "M10b")
        self.assertIs(cal.get("m10b_physics"), True)
        self.assertIs(cal.get("m10b_calibration"), True)
        self.assertIs(cal["inversion"].get("optimize_gv3_cond"), False)

        # Zone 9 active bedrock butte cells: zero optimization drift and Kh <= 1.0 m/d
        z9_drift = float(cal["inversion"].get("delta_log_k_stats", {}).get("zone9_butte_max_abs", 99.0))
        self.assertEqual(z9_drift, 0.0, f"Zone 9 butte delta_log_k not locked: {z9_drift}")

        wb = cal.get("water_balance_audit") or {}
        rch_ratio = float(wb.get("transient_to_ss_rch_ratio", 0.0))
        self.assertGreaterEqual(rch_ratio, 0.97)
        self.assertLessEqual(rch_ratio, 1.03)

        mbu = cal.get("mbu_audit") or {}
        self.assertEqual(int(mbu.get("n_canyons", 0)), 11)
        self.assertEqual(float(mbu.get("kelly_mfr_q_m3d", 99.0)), 0.0)
        gv_mbu = float((mbu.get("per_canyon_cfs") or {}).get("gros_ventre_kelly", 0.0))
        self.assertGreaterEqual(gv_mbu, 12.0)
        self.assertLessEqual(gv_mbu, 32.0)
        mbu_ratio = float(mbu.get("ratio_transient_1979_2025_to_ss", 0.0))
        self.assertGreaterEqual(mbu_ratio, 0.97)
        self.assertLessEqual(mbu_ratio, 1.03)

        # Check B_alluv landmarks & Zone 9 max Kh from m10b_4way_metrics.json (stdlib-only)
        metrics_p = M10B_REPORT_DIR / "m10b_4way_metrics.json"
        self.assertTrue(metrics_p.is_file(), f"Missing {metrics_p}")
        metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
        z9_kh = float(metrics["water_balance_4way"]["m10b"]["zone9_butte_max_kh_m_d"])
        self.assertLessEqual(z9_kh, 1.0, f"Zone 9 max Kh too high: {z9_kh}")

        lms = {r["site"]: r["m10b"] for r in metrics["b_alluv_diagnostics"]["landmarks"]}
        self.assertTrue(45.0 <= lms["TW2 (Kelly)"]["b_alluv_m"] <= 75.0, f"TW2 B_alluv out of range: {lms['TW2 (Kelly)']}")
        self.assertEqual(lms["TW2 (Kelly)"]["zone_stack"][3], 5, "TW2 L4 (idx 3) should be Zone 5 Teewinot")
        self.assertGreaterEqual(lms["JH-2 (Airport)"]["b_alluv_m"], 120.0)
        self.assertGreaterEqual(lms["Zenith (GV Sill)"]["b_alluv_m"], 90.0)
        self.assertGreaterEqual(lms["Village Flats"]["b_alluv_m"], 125.0)

    def test_04_live_data_isolation_and_m10b_binary_contracts(self) -> None:
        manifest = json.loads(DEPLOY_MANIFEST.read_text(encoding="utf-8"))
        init_gz = int(manifest["totals"]["initial_map_load_gzip_bytes"])
        self.assertLess(init_gz, 1_048_576, f"deploy_manifest initial load {init_gz:,} >= 1 MiB")

        vpl_p = M10B_TRANS_DIR / "valley_plumes_2026_init.bin"
        self.assertTrue(vpl_p.is_file(), f"Missing M10b VPL1 {vpl_p}")
        with vpl_p.open("rb") as f:
            hdr_vpl = struct.unpack("<4sHHHHBBBBddddIIIIII8s", f.read(80))
        self.assertEqual(hdr_vpl[0], b"VPL1")
        self.assertEqual((hdr_vpl[3], hdr_vpl[4], hdr_vpl[5], hdr_vpl[6], hdr_vpl[7]), (360, 480, 6, 4, 2))

        wwf_p = M10B_TRANS_DIR / "wastewater_fraction_2026.bin"
        self.assertTrue(wwf_p.is_file(), f"Missing M10b WWF1 {wwf_p}")
        with wwf_p.open("rb") as f:
            hdr_wwf = struct.unpack("<4sHHHHBBHddddIII4s", f.read(64))
        self.assertEqual(hdr_wwf[0], b"WWF1")
        self.assertEqual(hdr_wwf[1], 1)
        self.assertEqual((hdr_wwf[3], hdr_wwf[4], hdr_wwf[5], hdr_wwf[6], hdr_wwf[7]), (360, 480, 2, 4, 100))

        ff3d_p = M10B_FLOW_DIR / "flow_field_3d.bin"
        self.assertTrue(ff3d_p.is_file(), f"Missing M10b FF3D {ff3d_p}")
        with ff3d_p.open("rb") as f:
            hdr_ff = struct.unpack("<4sHHHHfffffHHH26x", f.read(64))
        self.assertEqual(hdr_ff[0], b"FF3D")
        self.assertEqual((hdr_ff[1], hdr_ff[2], hdr_ff[3], hdr_ff[4]), (1, 3, 174, 240))

    def test_05_cli_help_exit_zero_all_m10b_scripts(self) -> None:
        venv_py = Path("/home/dev/.venv/bin/python")
        gpu_py = REPO_ROOT / ".venv-gpu" / "bin" / "python"
        if venv_py.is_file():
            for rel in ("scripts/eval_m10_virgin_and_tierb.py", "scripts/render_m10b_eval_report.py"):
                proc = subprocess.run(
                    [str(venv_py), str(REPO_ROOT / rel), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, f"{rel} --help failed: {proc.stderr}")
        if gpu_py.is_file():
            for rel in (
                "scripts/run_gpu_pfas_3d.py",
                "scripts/run_gpu_fish_creek_n.py",
                "scripts/run_gpu_south_park_n.py",
                "scripts/run_gpu_hoback_nitrate.py",
                "scripts/run_gpu_valley_1915_2026.py",
            ):
                proc = subprocess.run(
                    [str(gpu_py), str(REPO_ROOT / rel), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                self.assertEqual(proc.returncode, 0, f"{rel} --help failed: {proc.stderr}")

    def test_06_4way_metrics_gates_hygiene_and_live_http_200(self) -> None:
        metrics_p = M10B_REPORT_DIR / "m10b_4way_metrics.json"
        html_p = M10B_REPORT_DIR / "index.html"
        self.assertTrue(metrics_p.is_file(), f"Missing {metrics_p}")
        self.assertTrue(html_p.is_file(), f"Missing {html_p}")

        metrics_txt = metrics_p.read_text(encoding="utf-8")
        html_txt = html_p.read_text(encoding="utf-8")
        for label, txt in (("m10b_4way_metrics.json", metrics_txt), ("index.html", html_txt)):
            self.assertNotIn("/hd2/", txt, f"Host /hd2/ path leaked into {label}")
            self.assertNotIn("/srv/work/", txt, f"Host /srv/work/ path leaked into {label}")
            self.assertIsNone(FORBIDDEN_SURNAMES_RE.search(txt), f"Forbidden surname in {label}")
            self.assertIsNone(FORBIDDEN_PII_TOKENS_RE.search(txt), f"Forbidden PII token in {label}")
            self.assertIsNone(EMOJI_RE.search(txt), f"Emoji found in {label}")

        metrics = json.loads(metrics_txt)
        bad_keys: list[str] = []
        _walk_json_keys(metrics, bad_keys)
        self.assertEqual(bad_keys, [], f"Forbidden PII keys {bad_keys} in m10b_4way_metrics.json")
        self.assertIs(metrics.get("pii_free"), True)

        for mk in ("m8a", "m9", "m10", "m10b"):
            self.assertIn(mk, metrics["water_balance_4way"])
            self.assertIn(mk, metrics["tier_b_development_touched"]["scorecard_22_claims"])
            self.assertIn(mk, metrics["tier_a_virgin_blind_holdouts"]["wrir95_4204_outer4km_wells"]["models"])

        gates = metrics["promotion_gates"]["gates"]
        self.assertEqual([g["id"] for g in gates], [f"G{i}" for i in range(1, 9)])
        self.assertIs(gates[0]["passed"], True, f"G1 Mass & Physics Integrity failed: {gates[0]}")

        for i in range(1, 11):
            self.assertIn(f"K-{i:02d}", html_txt)
        for i in range(1, 13):
            self.assertIn(f"WB-{i:02d}", html_txt)
        for i in range(1, 9):
            self.assertIn(f"G{i}", html_txt)

        parser = _HtmlImgParser()
        parser.feed(html_txt)
        self.assertEqual(len(parser.img_srcs), 5, f"Expected 5 figures, got {parser.img_srcs}")
        for src in parser.img_srcs:
            img_p = (M10B_REPORT_DIR / src).resolve()
            self.assertTrue(img_p.is_file(), f"Broken report image: {src}")
            self.assertGreater(img_p.stat().st_size, 25_000, f"Figure too small: {src}")
            with img_p.open("rb") as f:
                self.assertEqual(f.read(8), PNG_MAGIC, f"Invalid PNG magic in {src}")

        url = "http://127.0.0.1:8141/m10b_eval/"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8", errors="replace")
                self.assertIn("M8a vs. M9 vs. M10 vs. M10b", body)
        except urllib.error.URLError as exc:
            self.fail(f"Failed to fetch {url}: {exc}")


if __name__ == "__main__":
    unittest.main()
