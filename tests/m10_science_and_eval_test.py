#!/usr/bin/env python3
"""Stdlib-only validation tests for M10 scientific study archives, zero-leakage
firewall, NAVD88 provenance, M10 physics/transport contracts, zero deploy bloat,
CLI --help health, and the live :8141/m10_eval/ 3-way report.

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
PRIORS_DIR = Path("/hd2/data/powjh-water-map/inputs/m10_science_priors")
VIRGIN_DIR = Path("/hd2/data/powjh-water-map/eval_vault/m10_virgin_holdout_navd88")
M10_FLOW_DIR = Path("/hd2/cache/powjh-water-map/m10_runs/flow")
M10_TRANS_DIR = Path("/hd2/cache/powjh-water-map/m10_runs/transport")
M10_EVAL_DIR = Path("/hd2/cache/powjh-water-map/m10_runs/eval")
M10_REPORT_DIR = Path("/hd2/cache/powjh-water-map/eval_runs/m10_eval")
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

FIREWALL_FORBIDDEN_TOKENS = (
    "m10_virgin_holdout_navd88",
    "studies_holdout_navd88",
    "blind_2025_2026",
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


def _collect_record_ids(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        rid = obj.get("record_id")
        if isinstance(rid, str) and rid:
            out.add(rid)
        for v in obj.values():
            _collect_record_ids(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_record_ids(item, out)


class M10ScienceAndEvalTest(unittest.TestCase):
    def test_01_all_78_raw_study_files_sha256_immutable(self) -> None:
        vm_p = VIRGIN_DIR / "virgin_holdout_manifest.json"
        self.assertTrue(vm_p.is_file(), f"Missing {vm_p}")
        vm = json.loads(vm_p.read_text(encoding="utf-8"))
        self.assertIs(vm.get("all_8_studies_immutable_verified"), True)
        digests = vm.get("original_study_input_sha256") or {}
        self.assertEqual(len(digests), 78, f"Expected 78 raw study SHA-256 digests, got {len(digests)}")
        for rel_path, expected_sha in digests.items():
            full_p = STUDIES_ROOT / rel_path
            self.assertTrue(full_p.is_file(), f"Study file missing: {full_p}")
            self.assertEqual(
                _sha256_file(full_p),
                expected_sha,
                f"Raw study archive mutated: {rel_path}",
            )

    def test_02_static_anti_leakage_firewall_across_model_scripts(self) -> None:
        for rel in MODEL_SCRIPTS_TO_AUDIT:
            script_p = REPO_ROOT / rel
            self.assertTrue(script_p.is_file(), f"Missing model script {script_p}")
            src = script_p.read_text(encoding="utf-8")
            for tok in FIREWALL_FORBIDDEN_TOKENS:
                self.assertNotIn(
                    tok,
                    src,
                    f"FIREWALL VIOLATION: forbidden holdout token {tok!r} found in {rel}",
                )

    def test_03_priors_vs_virgin_holdout_disjointness(self) -> None:
        pm = json.loads((PRIORS_DIR / "priors_manifest.json").read_text(encoding="utf-8"))
        vm = json.loads((VIRGIN_DIR / "virgin_holdout_manifest.json").read_text(encoding="utf-8"))
        for label, man in (("priors", pm), ("virgin", vm)):
            zla = man.get("zero_leakage_audit") or {}
            self.assertEqual(zla.get("record_id_overlap_with_priors", 0), 0, f"{label} overlap != 0")
            self.assertIs(zla.get("disjoint_verified"), True, f"{label} disjoint_verified != True")

        prior_ids: set[str] = set()
        for p in sorted(PRIORS_DIR.glob("*.json")):
            if p.name == "priors_manifest.json":
                continue
            _collect_record_ids(json.loads(p.read_text(encoding="utf-8")), prior_ids)

        virgin_ids: set[str] = set()
        for p in sorted(VIRGIN_DIR.glob("*.json")):
            if p.name == "virgin_holdout_manifest.json":
                continue
            _collect_record_ids(json.loads(p.read_text(encoding="utf-8")), virgin_ids)

        self.assertGreater(len(prior_ids), 100)
        self.assertGreater(len(virgin_ids), 500)
        self.assertEqual(len(prior_ids & virgin_ids), 0, "Shared record_id between priors and virgin holdouts!")

    def test_04_navd88_provenance_zero_pii_emojis_and_host_paths(self) -> None:
        # Check 9-key NAVD88 provenance on all non-manifest JSONs in priors & virgin dirs
        for folder in (PRIORS_DIR, VIRGIN_DIR):
            for p in sorted(folder.glob("*.json")):
                if p.name.endswith("_manifest.json"):
                    continue
                obj = json.loads(p.read_text(encoding="utf-8"))
                meta = obj.get("meta") or {}
                for field in REQUIRED_PROVENANCE_FIELDS:
                    self.assertIn(field, meta, f"Missing meta.{field} in {p.name}")
                self.assertEqual(meta["target_datum"], "NAVD88", f"Bad target_datum in {p.name}")
                self.assertIs(meta["pii_free"], True, f"pii_free != True in {p.name}")
                self.assertNotIn("/hd2/", str(meta["source_pdf"]))

        # Scan all priors, virgin holdouts, and M10 report artifacts for PII, surnames, emojis, and /hd2/ leaks
        files_to_scan: list[Path] = []
        for d in (PRIORS_DIR, VIRGIN_DIR, M10_REPORT_DIR):
            if d.is_dir():
                for ext in ("*.json", "*.csv", "*.html"):
                    files_to_scan.extend(sorted(d.glob(ext)))
        self.assertGreaterEqual(len(files_to_scan), 12)
        for p in files_to_scan:
            text = p.read_text(encoding="utf-8")
            self.assertIsNone(FORBIDDEN_SURNAMES_RE.search(text), f"Forbidden surname in {p}")
            self.assertIsNone(FORBIDDEN_PII_TOKENS_RE.search(text), f"Forbidden PII token in {p}")
            self.assertIsNone(EMOJI_RE.search(text), f"Emoji found in {p}")
            if p.parent == M10_REPORT_DIR:
                self.assertNotIn("/hd2/", text, f"Host /hd2/ path leaked into report file {p.name}")
                self.assertNotIn("/srv/work/", text, f"Host /srv/work/ path leaked into report file {p.name}")
            if p.suffix == ".json":
                bad_keys: list[str] = []
                _walk_json_keys(json.loads(text), bad_keys)
                self.assertEqual(bad_keys, [], f"Forbidden PII keys {bad_keys} in {p}")

    def test_05_m10_physics_telemetry_and_streamflow_nonzero(self) -> None:
        cal_p = M10_FLOW_DIR / "gpu_calibration.json"
        self.assertTrue(cal_p.is_file(), f"Missing {cal_p}")
        cal = json.loads(cal_p.read_text(encoding="utf-8"))
        self.assertIs(cal.get("m10_physics"), True)
        self.assertIs(cal.get("m10_calibration"), True)
        self.assertIs(cal["inversion"].get("optimize_gv3_cond"), False)
        z9_max = float(cal["inversion"].get("delta_log_k_stats", {}).get("zone9_butte_max_abs", 99.0))
        self.assertEqual(z9_max, 0.0, f"Zone 9 butte delta_log_k not locked: {z9_max}")
        wb = cal.get("water_balance_audit") or {}
        ratio = float(wb.get("transient_to_ss_rch_ratio", 0.0))
        self.assertGreaterEqual(ratio, 0.95, f"M10 RCH ratio too low: {ratio}")
        self.assertLessEqual(ratio, 1.05, f"M10 RCH ratio too high: {ratio}")

        sf_p = M10_FLOW_DIR / "streamflow_10yr.json"
        self.assertTrue(sf_p.is_file(), f"Missing {sf_p}")
        sf = json.loads(sf_p.read_text(encoding="utf-8"))
        by_id = {s["id"]: s.get("stats", {}) for s in sf.get("streams", [])}
        for sid in (
            "gros_ventre_zenith",
            "snake_below_flat",
            "hoback_jackson",
            "fish_creek_wilson",
            "flat_creek_cache",
        ):
            self.assertIn(sid, by_id, f"Missing stream ID {sid}")
            self.assertGreater(float(by_id[sid]["medae_cfs"]), 0.0, f"Stream {sid} medae_cfs <= 0")

    def test_06_zero_deploy_manifest_bloat_and_binary_contracts(self) -> None:
        manifest = json.loads(DEPLOY_MANIFEST.read_text(encoding="utf-8"))
        init_gz = int(manifest["totals"]["initial_map_load_gzip_bytes"])
        self.assertLess(init_gz, 1_048_576, f"deploy_manifest initial load {init_gz:,} >= 1 MiB")

        vpl_p = M10_TRANS_DIR / "valley_plumes_2026_init.bin"
        self.assertTrue(vpl_p.is_file(), f"Missing M10 VPL1 {vpl_p}")
        with vpl_p.open("rb") as f:
            hdr_vpl = struct.unpack("<4sHHHHBBBBddddIIIIII8s", f.read(80))
        self.assertEqual(hdr_vpl[0], b"VPL1")
        self.assertEqual((hdr_vpl[3], hdr_vpl[4], hdr_vpl[5], hdr_vpl[6], hdr_vpl[7]), (360, 480, 6, 4, 2))

        wwf_p = M10_TRANS_DIR / "wastewater_fraction_2026.bin"
        self.assertTrue(wwf_p.is_file(), f"Missing M10 WWF1 {wwf_p}")
        with wwf_p.open("rb") as f:
            hdr_wwf = struct.unpack("<4sHHHHBBHddddIII4s", f.read(64))
        self.assertEqual(hdr_wwf[0], b"WWF1")
        self.assertEqual(hdr_wwf[1], 1)
        self.assertEqual((hdr_wwf[3], hdr_wwf[4], hdr_wwf[5], hdr_wwf[6], hdr_wwf[7]), (360, 480, 2, 4, 100))

        ff3d_p = M10_TRANS_DIR / "flow_field_3d.bin"
        self.assertTrue(ff3d_p.is_file(), f"Missing M10 FF3D {ff3d_p}")
        with ff3d_p.open("rb") as f:
            hdr_ff = struct.unpack("<4sHHHHfffffHHH26x", f.read(64))
        self.assertEqual(hdr_ff[0], b"FF3D")
        self.assertEqual((hdr_ff[1], hdr_ff[2], hdr_ff[3], hdr_ff[4]), (1, 3, 174, 240))

    def test_07_cli_help_exit_zero(self) -> None:
        venv_py = Path("/home/dev/.venv/bin/python")
        gpu_py = REPO_ROOT / ".venv-gpu" / "bin" / "python"
        if venv_py.is_file():
            for rel in ("scripts/eval_m10_virgin_and_tierb.py", "scripts/render_m10_eval_report.py"):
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

    def test_08_m10_report_integrity_and_http_200(self) -> None:
        html_p = M10_REPORT_DIR / "index.html"
        metrics_p = M10_REPORT_DIR / "m10_3way_metrics.json"
        self.assertTrue(html_p.is_file(), f"Missing M10 report {html_p}")
        self.assertTrue(metrics_p.is_file(), f"Missing M10 metrics JSON {metrics_p}")

        html_txt = html_p.read_text(encoding="utf-8")
        self.assertIn("Tier A", html_txt)
        self.assertIn("Tier B", html_txt)
        self.assertIn("SIR 2025-5006", html_txt)
        self.assertIn("WRIR 95-4204", html_txt)
        self.assertIn("SIR 2013-5117", html_txt)
        for i in range(1, 11):
            self.assertIn(f"K-{i:02d}", html_txt)
        for i in range(1, 13):
            self.assertIn(f"WB-{i:02d}", html_txt)

        parser = _HtmlImgParser()
        parser.feed(html_txt)
        self.assertGreaterEqual(len(parser.img_srcs), 5, f"Expected >= 5 figures, got {len(parser.img_srcs)}")
        for src in parser.img_srcs:
            img_p = (M10_REPORT_DIR / src).resolve()
            self.assertTrue(img_p.is_file(), f"Broken report image: {src}")
            with img_p.open("rb") as f:
                self.assertEqual(f.read(8), PNG_MAGIC, f"Invalid PNG magic in {src}")

        url = "http://127.0.0.1:8141/m10_eval/"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8", errors="replace")
                self.assertIn("M8a vs. M9 vs. M10", body)
        except urllib.error.URLError as exc:
            self.fail(f"Failed to fetch {url}: {exc}")


if __name__ == "__main__":
    unittest.main()
