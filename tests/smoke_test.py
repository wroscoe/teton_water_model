#!/usr/bin/env python3
"""Smoke test suite for powjh-water-map data schemas, privacy, and HTTP server."""

from __future__ import annotations

import gzip
from html.parser import HTMLParser
import http.client
import json
import math
import sqlite3
import struct
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import server  # noqa: E402

FORBIDDEN_WELL_PII_KEYS = {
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


class DataSchemaAndPrivacyTests(unittest.TestCase):
    def _load_json(self, filename: str):
        path = DATA_DIR / filename
        self.assertTrue(path.is_file(), f"Missing data file: {filename}")
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_expected_files_exist(self) -> None:
        for name in server.EXPECTED_DATA_FILES:
            p = DATA_DIR / name
            self.assertTrue(p.is_file(), f"Expected data file missing: {name}")
            self.assertGreater(p.stat().st_size, 10, f"Data file unexpectedly empty: {name}")

    def test_briefing_schema(self) -> None:
        doc = self._load_json("briefing.json")
        self.assertIsInstance(doc, dict)
        for key in ("organization", "focus_areas", "tcd_studies", "sources"):
            self.assertIn(key, doc, f"briefing.json missing key: {key}")
        org = doc["organization"]
        self.assertIsInstance(org, dict)
        self.assertTrue(org.get("name"))
        self.assertTrue(org.get("summary"))
        self.assertGreaterEqual(len(org.get("pillars", [])), 1)
        self.assertGreaterEqual(len(org.get("event_questions", [])), 1)
        self.assertGreaterEqual(len(doc["focus_areas"]), 1)
        for area in doc["focus_areas"]:
            self.assertIn("id", area)
            self.assertIn("name", area)
            self.assertIn("center", area)
            self.assertEqual(len(area["center"]), 2)
        self.assertGreaterEqual(len(doc["tcd_studies"]), 1)
        self.assertGreaterEqual(len(doc["sources"]), 1)

    def test_docs_synthesis_schema(self) -> None:
        doc = self._load_json("docs_synthesis.json")
        self.assertIsInstance(doc, dict)
        for key in (
            "generated_at",
            "corpus_dir",
            "summary",
            "labels",
            "financials",
            "documents",
            "actions",
            "risks",
        ):
            self.assertIn(key, doc, f"docs_synthesis.json missing key: {key}")

        self.assertEqual(len(doc["documents"]), 36)
        self.assertGreaterEqual(len(doc["actions"]), 80)
        self.assertGreaterEqual(len(doc["risks"]), 68)
        self.assertEqual(len(doc["financials"]), 3)

        summary = doc["summary"]
        self.assertIsInstance(summary, dict)
        for key in (
            "document_count",
            "total_pages",
            "action_count",
            "risk_count",
            "area_risk_matrix",
            "actions_takeaways",
            "risks_takeaways",
        ):
            self.assertIn(key, summary, f"docs_synthesis.json summary missing key: {key}")

        sample_doc = doc["documents"][0]
        for key in ("filename", "title", "date", "pages", "area", "summary"):
            self.assertIn(key, sample_doc)

        sample_action = doc["actions"][0]
        for key in (
            "id",
            "date",
            "title",
            "category",
            "actor",
            "actor_group",
            "area",
            "status",
            "summary",
            "source_doc",
        ):
            self.assertIn(key, sample_action)

        sample_risk = doc["risks"][0]
        for key in (
            "id",
            "title",
            "severity",
            "category",
            "area",
            "summary",
            "evidence",
            "affected_receptors",
            "mitigation_status",
            "source_doc",
        ):
            self.assertIn(key, sample_risk)
        self.assertIsInstance(sample_risk["evidence"], list)

        sample_fin = doc["financials"][0]
        for key in (
            "year",
            "revenue",
            "expenses",
            "program_expenses",
            "management_expenses",
            "fundraising_expenses",
            "net_assets_eoy",
            "employees",
        ):
            self.assertIn(key, sample_fin)

    def test_wq_stations_and_timeseries_schema(self) -> None:
        wq = self._load_json("wq_stations.geojson")
        self.assertEqual(wq.get("type"), "FeatureCollection")
        feats = wq.get("features", [])
        self.assertGreater(len(feats), 50)
        sample = feats[0]
        self.assertEqual(sample.get("type"), "Feature")
        self.assertEqual(sample.get("geometry", {}).get("type"), "Point")
        props = sample.get("properties", {})
        for key in ("id", "name", "org", "metrics"):
            self.assertIn(key, props)

        ts = self._load_json("wq_timeseries.json")
        self.assertIsInstance(ts, dict)
        self.assertIn("parameters", ts)
        self.assertIn("series", ts)
        self.assertGreater(len(ts["series"]), 10)

    def test_impaired_streams_and_usgs_snapshot_schema(self) -> None:
        imp = self._load_json("impaired_streams.geojson")
        self.assertEqual(imp.get("type"), "FeatureCollection")
        self.assertGreater(len(imp.get("features", [])), 0)
        props = imp["features"][0]["properties"]
        self.assertIn("au_id", props)
        self.assertIn("on_303d", props)

        snap = self._load_json("usgs_live_snapshot.json")
        self.assertIsInstance(snap, dict)
        sites = server._extract_snapshot_sites(snap)
        self.assertGreater(len(sites), 5)

    def test_wells_schema_and_zero_pii(self) -> None:
        wells = self._load_json("wells.geojson")
        self.assertEqual(wells.get("type"), "FeatureCollection")
        feats = wells.get("features", [])
        self.assertGreater(len(feats), 1000)

        for idx, feat in enumerate(feats):
            props = feat.get("properties") or {}
            lower_keys = {str(k).lower() for k in props.keys()}
            leaked = lower_keys & FORBIDDEN_WELL_PII_KEYS
            self.assertFalse(
                leaked,
                f"PII key(s) {sorted(leaked)} found in wells.geojson feature #{idx}",
            )

        summary = self._load_json("wells_summary.json")
        self.assertEqual(summary.get("total_wells"), len(feats))
        self.assertIn("by_area", summary)
        self.assertIn("wilson_fall_creek", summary["by_area"])

    def test_springs_and_gw_levels_schema(self) -> None:
        springs = self._load_json("springs.geojson")
        self.assertEqual(springs.get("type"), "FeatureCollection")
        self.assertGreater(len(springs.get("features", [])), 10)

        gw = self._load_json("gw_levels.json")
        self.assertIsInstance(gw, dict)
        self.assertIn("sites", gw)
        self.assertGreater(len(gw["sites"]), 10)
        first_site = next(iter(gw["sites"].values()))
        self.assertIn("coords", first_site)
        self.assertIn("history", first_site)

    def test_septic_inventory_schema_and_privacy(self) -> None:
        geo = self._load_json("septic_systems.geojson")
        self.assertEqual(geo.get("type"), "FeatureCollection")
        feats = geo.get("features", [])
        self.assertGreater(len(feats), 1000)
        allowed = {"Septic_Buried", "Septic_Raised", "Multiple_Types", "Advanced_Treatment", "Unknown"}
        forbidden = FORBIDDEN_WELL_PII_KEYS | {"address", "mailing", "acctval", "landval", "impsval"}
        for idx, f in enumerate(feats):
            props = f.get("properties", {})
            self.assertIn(props.get("treatment"), allowed)
            self.assertIn(props.get("inventory_as_of"), (2015, 2018))
            lon, lat = f["geometry"]["coordinates"]
            self.assertTrue(-111.1 < lon < -110.5 and 43.2 < lat < 43.8, f"septic #{idx} outside valley")
            leaked = {k.lower() for k in props} & forbidden
            self.assertFalse(leaked, f"PII key(s) {sorted(leaked)} in septic_systems.geojson #{idx}")

        summary = self._load_json("septic_summary.json")
        counts = summary["inventory"]["class_counts"]
        n_septic = sum(counts[t] for t in ("Septic_Buried", "Septic_Raised", "Multiple_Types", "Advanced_Treatment"))
        self.assertEqual(n_septic, summary["inventory"]["septic_systems"])
        self.assertEqual(len(feats), n_septic + counts["Unknown"])
        self.assertGreater(len(summary["permits_per_year"]["rows"]), 5)

    def test_geology_layers_and_legend_schema(self) -> None:
        detailed = self._load_json("geology_detailed.geojson")
        self.assertEqual(detailed.get("type"), "FeatureCollection")
        self.assertGreater(len(detailed.get("features", [])), 50)
        detailed_props = detailed["features"][0]["properties"]
        for key in ("symbol", "unit_name", "scale", "source", "color_hex"):
            self.assertIn(key, detailed_props)

        bedrock = self._load_json("geology_bedrock.geojson")
        self.assertEqual(bedrock.get("type"), "FeatureCollection")
        self.assertGreater(len(bedrock.get("features", [])), 10)
        self.assertIn("symbol", bedrock["features"][0]["properties"])
        self.assertIn("color_hex", bedrock["features"][0]["properties"])

        surficial = self._load_json("geology_surficial_100k.geojson")
        self.assertEqual(surficial.get("type"), "FeatureCollection")
        self.assertGreater(len(surficial.get("features", [])), 50)
        self.assertIn("map_unit", surficial["features"][0]["properties"])
        self.assertIn("color_hex", surficial["features"][0]["properties"])

        aquifers = self._load_json("aquifers.geojson")
        self.assertEqual(aquifers.get("type"), "FeatureCollection")
        self.assertGreater(len(aquifers.get("features", [])), 10)
        self.assertIn("hs_unit", aquifers["features"][0]["properties"])

        faults = self._load_json("faults.geojson")
        self.assertEqual(faults.get("type"), "FeatureCollection")
        self.assertGreater(len(faults.get("features", [])), 10)
        self.assertIn("name", faults["features"][0]["properties"])

        landslides = self._load_json("landslides.geojson")
        self.assertEqual(landslides.get("type"), "FeatureCollection")
        self.assertGreater(len(landslides.get("features", [])), 10)
        self.assertIn("type", landslides["features"][0]["properties"])

        legend = self._load_json("geology_legend.json")
        for key in ("coverage_note", "detailed", "bedrock", "surficial", "aquifers", "faults"):
            self.assertIn(key, legend, f"geology_legend.json missing key: {key}")
            self.assertTrue(legend[key], f"geology_legend.json[{key}] is empty")

    def test_analog_vectorized_mbtiles_and_catalog(self) -> None:
        analog = self._load_json("geology_analog_vectorized.geojson")
        self.assertEqual(analog.get("type"), "FeatureCollection")
        feats = analog.get("features", [])
        self.assertGreater(len(feats), 500)
        sample_props = feats[0]["properties"]
        for key in ("symbol", "unit_name", "color_hex", "source_tier", "quad_id", "unit_confidence"):
            self.assertIn(key, sample_props)

        catalog = self._load_json("geology_unit_catalog.json")
        self.assertIsInstance(catalog, dict)
        self.assertGreater(len(catalog), 100)

        mbtiles = DATA_DIR / "geology.mbtiles"
        self.assertTrue(mbtiles.is_file())
        con = sqlite3.connect(f"file:{mbtiles}?mode=ro", uri=True)
        try:
            tile_count = con.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
            self.assertGreater(tile_count, 1000)
            meta = dict(con.execute("SELECT name, value FROM metadata").fetchall())
            self.assertEqual(meta.get("format"), "pbf")
        finally:
            con.close()

    def test_hydro_3d_and_zero_pii(self) -> None:
        wells3d = self._load_json("wells_3d.json")
        cols = [str(c).lower() for c in wells3d.get("columns", [])]
        self.assertFalse(set(cols) & FORBIDDEN_WELL_PII_KEYS)
        self.assertGreater(len(wells3d.get("rows", [])), 5000)
        self.assertIn("landmarks", wells3d)
        self.assertIn("summary", wells3d)

        terrain = self._load_json("terrain_3d.json")
        self.assertIn("regions", terrain)
        for reg in ("wilson_fall_creek", "fish_creek", "flat_creek", "hoback", "all_valley"):
            self.assertIn(reg, terrain["regions"])

        presets = self._load_json("cross_sections_presets.json")
        self.assertGreaterEqual(len(presets.get("presets", [])), 5)

        meta = self._load_json("hydro_grid_meta.json")
        grid_bin = DATA_DIR / "hydro_grid.bin"
        expected_bytes = int(meta["nx"]) * int(meta["ny"]) * 2 * 3
        self.assertEqual(grid_bin.stat().st_size, expected_bytes)

    def test_flow_field_binary_and_meta(self) -> None:
        meta = self._load_json("flow_field_meta.json")
        self.assertEqual(meta.get("version"), 1)
        self.assertEqual(meta.get("bbox"), [-111.06, 43.25, -110.5, 43.68])
        self.assertEqual(meta.get("nx"), 560)
        self.assertEqual(meta.get("ny"), 430)
        self.assertEqual(meta.get("dx_deg"), 0.001)
        self.assertEqual(meta.get("dy_deg"), 0.001)
        self.assertEqual(meta.get("row_order"), "north_to_south")
        self.assertEqual(meta.get("col_order"), "west_to_east")
        self.assertEqual(meta.get("registration"), "cell_center")
        self.assertEqual(meta.get("total_bytes"), 2408000)

        bin_path = DATA_DIR / "flow_field.bin"
        self.assertTrue(bin_path.is_file())
        raw = bin_path.read_bytes()
        self.assertEqual(len(raw), 2408000)

        layers = meta.get("layers") or {}
        expected_layers = {
            "vx_cm_day": (0, 481600, "int16"),
            "vy_cm_day": (481600, 481600, "int16"),
            "wt_ft_x2": (963200, 481600, "uint16"),
            "vadose_ft_x4": (1444800, 481600, "uint16"),
            "geol_class": (1926400, 240800, "uint8"),
            "stream_capture": (2167200, 240800, "uint8"),
        }
        self.assertEqual(set(layers.keys()), set(expected_layers.keys()))
        for name, (off, length, dtype) in expected_layers.items():
            lyr = layers[name]
            self.assertEqual(lyr.get("offset"), off)
            self.assertEqual(lyr.get("byte_length"), length)
            self.assertEqual(lyr.get("dtype"), dtype)
            self.assertIn("scale", lyr)
            self.assertIn("units", lyr)

        hydro_classes = meta.get("hydro_classes") or {}
        self.assertEqual(set(hydro_classes.keys()), {"1", "2", "3", "4", "5", "6"})
        for cid, hc in hydro_classes.items():
            self.assertEqual(hc.get("id"), int(cid))
            for key in ("label", "k_ft_day", "ne", "v_vad_ft_day", "porosity_note"):
                self.assertIn(key, hc)

        stream_regimes = meta.get("stream_regimes") or {}
        self.assertEqual(set(stream_regimes.keys()), {str(i) for i in range(10)})
        for code_s, reg in stream_regimes.items():
            self.assertEqual(reg.get("code"), int(code_s))
            for key in ("key", "stream_id", "label", "gaining", "d_cap_ft", "base_prob"):
                self.assertIn(key, reg)

        presets = meta.get("contaminant_presets") or []
        self.assertEqual(
            [p.get("id") for p in presets],
            ["nitrate", "ecoli", "phosphorus", "benzene", "pfas"],
        )
        for p in presets:
            for key in (
                "id",
                "label",
                "short_label",
                "color_hex",
                "retardation_by_class",
                "half_life_days",
                "vadose_attenuation_mode",
                "vadose_atten_factor",
                "vadose_lambda_ft",
                "max_plume_thickness_ft",
                "mcl_label",
                "local_evidence",
            ):
                self.assertIn(key, p)
            self.assertEqual(set(p["retardation_by_class"].keys()), {"1", "2", "3", "4", "5", "6"})

        scenarios = meta.get("release_scenarios") or []
        self.assertEqual(
            [s.get("id") for s in scenarios],
            ["wilson_septic", "tvwsd_uic", "hoback_septic", "pub_place", "mogul_benzene", "jac_pfas"],
        )
        west, _, _, north = meta["bbox"]
        nx, ny = meta["nx"], meta["ny"]
        dx_deg, dy_deg = meta["dx_deg"], meta["dy_deg"]
        for sc in scenarios:
            r = int((north - sc["lat"]) / dy_deg)
            c = int((sc["lon"] - west) / dx_deg)
            idx = r * nx + c
            gcls = raw[1926400 + idx]
            wt_raw = struct.unpack_from("<H", raw, 963200 + idx * 2)[0]
            vx_raw = struct.unpack_from("<h", raw, idx * 2)[0]
            vy_raw = struct.unpack_from("<h", raw, 481600 + idx * 2)[0]
            self.assertIn(gcls, (1, 2, 3, 4, 5, 6), f"Scenario {sc['id']} not active")
            self.assertGreater(wt_raw, 0, f"Scenario {sc['id']} missing water table")
            self.assertGreater(abs(vx_raw) + abs(vy_raw), 0, f"Scenario {sc['id']} zero velocity")

        geol_bytes = raw[1926400:2167200]
        self.assertLessEqual(max(geol_bytes), 6)
        active_in_bin = sum(1 for b in geol_bytes if b > 0)

        stream_bytes = raw[2167200:2408000]
        self.assertEqual(len(stream_bytes), 240800)
        self.assertLessEqual(max(stream_bytes), 9)
        stream_nonzero = sum(1 for b in stream_bytes if b > 0)
        self.assertGreater(stream_nonzero, 2000)

        cal = meta.get("calibration_stats") or {}
        self.assertEqual(cal.get("active_cells"), active_in_bin)
        self.assertGreater(active_in_bin, 40000)
        sc_counts = cal.get("stream_cell_counts") or {}
        self.assertEqual(set(sc_counts.keys()), {str(i) for i in range(10)})
        self.assertEqual(sum(sc_counts.values()), 240800)
        self.assertEqual(sum(v for k, v in sc_counts.items() if k != "0"), stream_nonzero)
        self.assertIsNotNone(cal.get("usgs_mae_ft"))
        self.assertIsNotNone(cal.get("usgs_median_ae_ft"))
        self.assertIn("velocity_ft_day", cal)
        self.assertIn("scenario_trajectories", cal)
        self.assertEqual(set(cal["scenario_trajectories"].keys()), {s["id"] for s in scenarios})
        self.assertTrue(cal.get("calibration_notes"))
        self.assertIn("jac_outwash_calibration", cal)
        self.assertTrue(cal.get("model_caveats"))

    def test_risk_simulations_schema(self) -> None:
        doc = self._load_json("risk_simulations.json")
        docs_syn = self._load_json("docs_synthesis.json")
        all_doc_risk_ids = {r["id"] for r in docs_syn["risks"]}
        self.assertEqual(len(all_doc_risk_ids), 68)

        for key in ("version", "generated_at", "validation_summary", "scenarios", "outside_model_risks", "risk_index"):
            self.assertIn(key, doc, f"risk_simulations.json missing key: {key}")

        scenarios = doc["scenarios"]
        self.assertEqual(len(scenarios), 11)
        expected_ids = [
            "wilson_septic",
            "wilson_edmiston_ecoli",
            "tvwsd_uic",
            "apwsd_uic",
            "evans_mhp",
            "hoback_septic",
            "pub_place",
            "jackson_wwtp",
            "northern_south_park",
            "mogul_benzene",
            "jac_pfas",
        ]
        self.assertEqual([s["id"] for s in scenarios], expected_ids)

        sim_risk_ids: set[str] = set()
        for sc in scenarios:
            for key in (
                "id",
                "label",
                "lon",
                "lat",
                "default_contaminant",
                "alternate_contaminants",
                "default_release_level",
                "default_depth_ft",
                "default_days",
                "recommended_transect_id",
                "risk_ids",
                "narrative",
                "expected_behavior",
                "benchmark_metrics",
                "published_validation",
            ):
                self.assertIn(key, sc, f"scenario {sc.get('id')} missing {key}")

            bm = sc["benchmark_metrics"]
            for bkey in (
                "stream_discharge_summary",
                "by_stream_y1",
                "by_stream_y5",
                "underflow_pct_y5",
                "y1_mean_mi",
                "y5_mean_mi",
                "y1_wells",
                "y5_wells",
                "earliest_well_day",
            ):
                self.assertIn(bkey, bm, f"scenario {sc['id']} benchmark_metrics missing {bkey}")

            pv = sc["published_validation"]
            for pkey in ("published_benchmark", "model_output", "agreement", "discrepancy_note", "citation"):
                self.assertIn(pkey, pv, f"scenario {sc['id']} published_validation missing {pkey}")
                self.assertTrue(pv[pkey], f"scenario {sc['id']} published_validation.{pkey} empty")
            self.assertIn(pv["agreement"], ("matches", "partial", "differs"))

            sim_risk_ids.update(sc["risk_ids"])

        outside = doc["outside_model_risks"]
        self.assertEqual(len(outside), 5)
        outside_risk_ids: set[str] = set()
        for grp in outside:
            for key in ("id", "label", "reason", "risk_count", "risk_ids", "risks"):
                self.assertIn(key, grp)
            self.assertEqual(grp["risk_count"], len(grp["risk_ids"]))
            for rid in grp["risk_ids"]:
                self.assertNotIn(rid, outside_risk_ids, f"Duplicate outside risk {rid}")
                outside_risk_ids.add(rid)

        self.assertEqual(len(sim_risk_ids), 37)
        self.assertEqual(len(outside_risk_ids), 31)
        self.assertEqual(sim_risk_ids & outside_risk_ids, set())
        self.assertEqual(sim_risk_ids | outside_risk_ids, all_doc_risk_ids)
        self.assertEqual(set(doc["risk_index"].keys()), all_doc_risk_ids)

        vs = doc["validation_summary"]
        self.assertEqual(vs.get("total_document_risks"), 68)
        self.assertEqual(vs.get("simulated_risk_count"), 37)
        self.assertEqual(vs.get("outside_model_risk_count"), 31)
        self.assertIn("flow_field_calibration", vs)
        self.assertIsNotNone(vs["flow_field_calibration"].get("usgs_mae_ft"))

    def test_deploy_manifest_schema(self) -> None:
        doc = self._load_json("deploy_manifest.json")
        self.assertIsInstance(doc, dict)
        for key in (
            "generated_at",
            "bundle_dir",
            "target_url",
            "spaces_region",
            "totals",
            "categories",
            "files",
            "feature_matrix",
        ):
            self.assertIn(key, doc, f"deploy_manifest.json missing key: {key}")

        self.assertEqual(doc["target_url"], "/water/")
        self.assertEqual(doc["spaces_region"], "sfo3")

        totals = doc["totals"]
        self.assertEqual(totals.get("tile_count"), 3843)
        self.assertGreater(totals.get("tile_bytes", 0), 10_000_000)
        self.assertGreater(totals.get("raw_bytes", 0), 20_000_000)
        self.assertGreater(totals.get("initial_map_load_gzip_bytes", 0), 200_000)
        self.assertLess(totals.get("initial_map_load_gzip_bytes", 0), 1_048_576)

        cat_ids = {c["id"] for c in doc["categories"]}
        for required_cat in (
            "app_shell",
            "vendor_libs",
            "core_data",
            "lazy_geology_data",
            "mvt_tiles",
            "social_media",
        ):
            self.assertIn(required_cat, cat_ids)

        statuses = {f["status"] for f in doc["feature_matrix"]}
        self.assertIn("full", statuses)
        self.assertIn("direct_cors", statuses)
        custom_cs = next(
            (f for f in doc["feature_matrix"] if "Cross-Section" in f.get("feature", "") and "Custom" in f.get("feature", "")),
            None,
        )
        self.assertIsNotNone(custom_cs)
        self.assertEqual(custom_cs["status"], "full")
        self.assertIn("hydro_grid.bin", custom_cs["status_label"])

        ff3d_entry = next(
            (f for f in doc["files"] if f.get("path") == "data/flow_field_3d.bin"),
            None,
        )
        self.assertIsNotNone(ff3d_entry, "deploy_manifest.json missing data/flow_field_3d.bin")
        self.assertEqual(ff3d_entry.get("raw_bytes"), 542944)
        self.assertLess(ff3d_entry.get("gzip_bytes", 999_999), 115_000)
        self.assertEqual(ff3d_entry.get("load_stage"), "on_demand_tab")

        bz_site_entry = next(
            (f for f in doc["files"] if f.get("path") == "data/benzene_plumes_site.json"),
            None,
        )
        self.assertIsNotNone(bz_site_entry, "deploy_manifest.json missing data/benzene_plumes_site.json")
        self.assertEqual(bz_site_entry.get("load_stage"), "on_demand_tab")
        self.assertLess(bz_site_entry.get("raw_bytes", 999_999), 60_000)
        self.assertLess(bz_site_entry.get("gzip_bytes", 999_999), 20_000)

        hb_entry = next(
            (f for f in doc["files"] if f.get("path") == "data/gpu_hoback_nitrate.json"),
            None,
        )
        self.assertIsNotNone(hb_entry, "deploy_manifest.json missing data/gpu_hoback_nitrate.json")
        self.assertEqual(hb_entry.get("load_stage"), "on_demand_tab")
        self.assertLess(hb_entry.get("raw_bytes", 999_999), 120_000)
        self.assertLess(hb_entry.get("gzip_bytes", 999_999), 40_000)

    def test_pfas_3d_comparison_datasets_schema(self) -> None:
        mf6 = self._load_json("mf6_pfas_3d.json")
        self.assertIsInstance(mf6, dict)
        for key in ("generated_at", "model_info", "calibration_metrics", "well_verification_11", "quarterly_summary"):
            self.assertIn(key, mf6, f"mf6_pfas_3d.json missing key: {key}")
        self.assertEqual(len(mf6["well_verification_11"]), 11)
        self.assertGreaterEqual(len(mf6["quarterly_summary"]), 230)
        self.assertGreater(float(mf6["model_info"]["gwt_runtime_s"]), 100.0)
        self.assertIn("2026_today", mf6["calibration_metrics"]["plume_milestones"])
        self.assertIn("2036_outlook", mf6["calibration_metrics"]["plume_milestones"])

        gpu = self._load_json("gpu_pfas_3d.json")
        self.assertIsInstance(gpu, dict)
        for key in ("generated_at", "model_info", "calibration_metrics", "well_verification_11", "quarterly_summary"):
            self.assertIn(key, gpu, f"gpu_pfas_3d.json missing key: {key}")
        self.assertEqual(len(gpu["well_verification_11"]), 11)
        self.assertGreaterEqual(len(gpu["quarterly_summary"]), 230)
        self.assertGreater(float(gpu["model_info"]["transport_2m_s"]), 1.0)
        self.assertIn("before_after_cv", gpu["calibration_metrics"])
        self.assertIn("residential_corridor_sep2025", gpu["model_info"])

        mf6_ids = {w["well_id"] for w in mf6["well_verification_11"]}
        gpu_ids = {w["well_id"] for w in gpu["well_verification_11"]}
        self.assertEqual(mf6_ids, gpu_ids)

    def test_gpu_3d_studies_schema(self) -> None:
        fc = self._load_json("gpu_fish_creek_n.json")
        for key in (
            "generated_at",
            "model_info",
            "ab_summary_2036",
            "fish_creek_loads",
            "wilson_wells",
            "calibration_wells",
            "quarterly_a",
            "quarterly_b",
        ):
            self.assertIn(key, fc, f"gpu_fish_creek_n.json missing key: {key}")
        self.assertEqual(len(fc["calibration_wells"]), 7)
        self.assertIn("today_2026", fc["fish_creek_loads"])
        fc_added = fc["fish_creek_loads"]["today_2026"]["source_pct_added"]
        self.assertAlmostEqual(sum(fc_added.values()), 100.0, delta=0.2)
        self.assertGreater(fc["ab_summary_2036"]["fc_added_reduction_pct"], 30.0)

        sp = self._load_json("gpu_south_park_n.json")
        for key in (
            "generated_at",
            "model_info",
            "pub_place_timeseries_cal",
            "well_verification",
            "quarterly_summary",
        ):
            self.assertIn(key, sp, f"gpu_south_park_n.json missing key: {key}")
        self.assertEqual(len(sp["pub_place_timeseries_cal"]), 6)
        sp_info = sp["model_info"]
        self.assertEqual(sp_info["dry_l1_stalled_particles"], 0)
        self.assertLess(float(sp_info["stoichiometry_max_err_pct"]), 0.1)
        sp_max_no3 = float(sp_info["max_2026_no3_l1"])
        self.assertGreaterEqual(sp_max_no3, 14.0, f"SP 2026 NO3 L1 peak too low: {sp_max_no3}")
        self.assertLessEqual(sp_max_no3, 26.0, f"SP 2026 NO3 L1 peak too high: {sp_max_no3}")
        sp_denit = float(sp_info["wwtp_fate_2026"]["pct_denitrified"])
        self.assertGreaterEqual(sp_denit, 10.0, f"SP WGFD wetland denit too low: {sp_denit}")
        self.assertLessEqual(sp_denit, 28.0, f"SP WGFD wetland denit too high: {sp_denit}")
        wwtp_wells = [w for w in sp["well_verification"] if w.get("group") == "wwtp_nh3"]
        self.assertEqual(len(wwtp_wells), 6)
        self.assertIn("scenario_b_recovery", sp_info)
        sp_rec = sp_info["scenario_b_recovery"]
        sp_mcl_yr = float(sp_rec["pub_place_below_10mgl_mcl_year"])
        self.assertGreaterEqual(sp_mcl_yr, 2029.0, f"Pub Place <10 mg/L year too early: {sp_mcl_yr}")
        self.assertLessEqual(sp_mcl_yr, 2034.0, f"Pub Place <10 mg/L year too late: {sp_mcl_yr}")
        sp_pp_36b = float(sp_rec["pub_place_2036_b_mgl"])
        self.assertGreaterEqual(sp_pp_36b, 1.5, f"Pub Place 2036B too low: {sp_pp_36b}")
        self.assertLessEqual(sp_pp_36b, 7.0, f"Pub Place 2036B too high: {sp_pp_36b}")
        nh3_peaks = sp_info["nh3_2026_peaks"]
        self.assertLess(
            float(nh3_peaks["ver_ws"]),
            float(nh3_peaks["ver_l1"]),
            f"SP NH3 WS must be < L1: {nh3_peaks}",
        )
        old_west = next(
            (w for w in sp["well_verification"] if "Old West Cabins" in str(w.get("short") or w.get("id") or "")),
            None,
        )
        self.assertIsNotNone(old_west, "Missing Old West Cabins entry in well_verification")
        ow_lat = float(old_west["lat"])
        ow_lon = float(old_west["lon"])
        self.assertLess(ow_lat, 43.40, f"Old West Cabins lat misplaced: {ow_lat}")
        self.assertLess(abs(ow_lat - 43.39466), 0.005, f"Old West Cabins lat drift: {ow_lat}")
        self.assertLess(abs(ow_lon - (-110.75094)), 0.005, f"Old West Cabins lon drift: {ow_lon}")
        sp_raw_text = (DATA_DIR / "gpu_south_park_n.json").read_text(encoding="utf-8")
        self.assertNotIn("unlined", sp_raw_text.lower(), "gpu_south_park_n.json must not label WWTP lagoons 'unlined'")

        jb = self._load_json("gpu_jackson_benzene.json")
        for key in (
            "generated_at",
            "grid_and_physics",
            "flow_solves",
            "scenarios",
            "sensitivity",
        ):
            self.assertIn(key, jb, f"gpu_jackson_benzene.json missing key: {key}")
        for sk in ("S0_0gpm", "S1_150gpm", "S2_400gpm"):
            self.assertIn(sk, jb["scenarios"])
            self.assertIn(sk, jb["flow_solves"])
            self.assertLess(abs(float(jb["flow_solves"][sk]["mass_balance_pct"])), 1e-6)
        gp_jb = jb["grid_and_physics"]
        self.assertEqual(float(gp_jb["dx_m"]), 10.0)
        self.assertEqual(float(gp_jb["b_mix_m"]), 2.5)
        m_dot = float(jb["calibration"]["calibrated_m_dot_g_day"])
        self.assertGreaterEqual(m_dot, 15.0)
        self.assertLessEqual(m_dot, 75.0)
        s0_wsk_budget = float(jb["scenarios"]["S0_0gpm"]["steady_dewater_budget"]["wsk_well_ppb"])
        s0_wsk_rec = float(jb["receptors"]["S0_0gpm"]["wsk_well_ppb"])
        self.assertLess(s0_wsk_budget, 0.5)
        self.assertLess(s0_wsk_rec, 0.5)
        for sk in ("S1_150gpm", "S2_400gpm"):
            sump_ppb = float(jb["scenarios"][sk]["steady_dewater_budget"]["sump_raw_ppb"])
            self.assertGreater(sump_ppb, 5.0, f"{sk} sump_raw_ppb too low: {sump_ppb}")
            self.assertLess(sump_ppb, 500.0, f"{sk} sump_raw_ppb too high: {sump_ppb}")
        self.assertIn("biodegradation_half_life", jb["sensitivity"])
        self.assertIn("t_half_7d", jb["sensitivity"]["biodegradation_half_life"])
        self.assertIn("t_half_20d", jb["sensitivity"]["biodegradation_half_life"])
        self.assertIn("secondary_50_s_millward_100ppb_smear", jb["sensitivity"])
        self.assertIn("cumulative_3site_750gpm_on_mogul_plume", jb["sensitivity"])

    def test_export_static_bundle_script(self) -> None:
        scripts_dir = str(ROOT_DIR / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import export_static_bundle  # noqa: E402

        with tempfile.TemporaryDirectory(prefix="powjh_spaces_test_") as tmp:
            out_dir = Path(tmp) / "dist"
            manifest = export_static_bundle.export_static_bundle(
                root_dir=ROOT_DIR,
                out_dir=out_dir,
                manifest_path=None,
                include_legacy_geology=True,
            )
            self.assertEqual(manifest["totals"]["tile_count"], 3843)
            self.assertTrue((out_dir / "index.html").is_file())
            for js_name in (
                "home.js",
                "wiki.js",
                "how_it_works.js",
                "wiki_methodology.js",
                "valley_plumes.js",
                "verified_sources.js",
                "transect_slicer.js",
                "transect_modal.js",
                "records.js",
                "deploy.js",
                "well_testing_data.js",
                "well_testing_logic.js",
                "well_testing.js",
                "site_search.js",
            ):
                self.assertTrue((out_dir / js_name).is_file(), f"Missing exported JS: {js_name}")
            self.assertTrue((out_dir / "data" / "public_records_guide.json").is_file())
            self.assertTrue((out_dir / "data" / "deploy_manifest.json").is_file())
            self.assertTrue((out_dir / "data" / "flow_field.bin").is_file())
            self.assertTrue((out_dir / "data" / "flow_field_3d.bin").is_file())
            self.assertTrue((out_dir / "flow_model_3d.js").is_file())
            self.assertTrue((out_dir / "data" / "hydro_grid.bin").is_file())
            self.assertTrue((out_dir / "data" / "hydro_grid_meta.json").is_file())
            self.assertTrue((out_dir / "data" / "valley_plumes_2026_init.bin").is_file())
            self.assertTrue((out_dir / "data" / "plumes" / "hist_nitrate.bin").is_file())
            self.assertTrue((out_dir / "data" / "verified_sources.geojson").is_file())
            self.assertTrue((out_dir / "data" / "valley_30yr_summary.json").is_file())
            self.assertTrue((out_dir / "data" / "mf6_pfas_3d.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_pfas_3d.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_fish_creek_n.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_south_park_n.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_jackson_benzene.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_hoback_nitrate.json").is_file())
            self.assertTrue((out_dir / "data" / "benzene_plumes_site.json").is_file())
            bz_manifest_entry = next(
                (f for f in manifest["files"] if f.get("path") == "data/benzene_plumes_site.json"),
                None,
            )
            self.assertIsNotNone(bz_manifest_entry, "Exported manifest missing data/benzene_plumes_site.json")
            self.assertEqual(bz_manifest_entry.get("load_stage"), "on_demand_tab")
            self.assertLess(bz_manifest_entry.get("raw_bytes", 999_999), 60_000)
            self.assertLess(bz_manifest_entry.get("gzip_bytes", 999_999), 20_000)
            hb_manifest_entry = next(
                (f for f in manifest["files"] if f.get("path") == "data/gpu_hoback_nitrate.json"),
                None,
            )
            self.assertIsNotNone(hb_manifest_entry, "Exported manifest missing data/gpu_hoback_nitrate.json")
            self.assertEqual(hb_manifest_entry.get("load_stage"), "on_demand_tab")
            self.assertLess(hb_manifest_entry.get("raw_bytes", 999_999), 120_000)
            self.assertLess(hb_manifest_entry.get("gzip_bytes", 999_999), 40_000)
            self.assertTrue((out_dir / "media" / "card_pfas.png").is_file())
            self.assertFalse((out_dir / "media" / "flow_vectors").exists())
            self.assertFalse((out_dir / "flow_gallery.html").exists())
            self.assertLess(manifest["totals"]["initial_map_load_gzip_bytes"], 1_048_576)
            self.assertFalse((out_dir / "data" / "geology.mbtiles").exists())
            self.assertFalse((out_dir / "data" / "geology_analog_vectorized.geojson").exists())

            sample_tile = out_dir / "tiles" / "geology" / "12" / "787" / "1498.pbf"
            self.assertTrue(sample_tile.is_file())
            tile_bytes = sample_tile.read_bytes()
            self.assertEqual(tile_bytes[:2], b"\x1f\x8b")
            store = server.GeologyTilesStore(DATA_DIR / "geology.mbtiles")
            try:
                expected_tile = store.get_tile(12, 787, 1498)
            finally:
                store.close()
            self.assertEqual(tile_bytes, expected_tile)

    def test_valley_30yr_plumes_and_sources_schema(self) -> None:
        # 1. Verify Tier 1 VPL1 magic & non-gzip raw bytes
        t1_path = DATA_DIR / "valley_plumes_2026_init.bin"
        self.assertTrue(t1_path.is_file())
        t1_hdr = t1_path.read_bytes()[:4]
        self.assertEqual(t1_hdr, b"VPL1")
        self.assertNotEqual(t1_hdr[:2], b"\x1f\x8b")

        # 2. Verify all 6 Tier 2 VPH2 histories & non-gzip raw bytes
        for name in ("nitrate", "pfas", "ammonia", "benzene", "pesticides", "ecoli"):
            p = DATA_DIR / "plumes" / f"hist_{name}.bin"
            self.assertTrue(p.is_file(), f"Missing Tier 2 binary: {p}")
            hdr = p.read_bytes()[:4]
            self.assertEqual(hdr, b"VPH2", f"Bad magic in {p}: {hdr!r}")
            self.assertNotEqual(hdr[:2], b"\x1f\x8b", f"Unexpected gzip header in {p}")

        # Verify no .bin file under data/ is pre-gzipped
        for bin_path in sorted(DATA_DIR.rglob("*.bin")):
            self.assertNotEqual(
                bin_path.read_bytes()[:2],
                b"\x1f\x8b",
                f"Binary file {bin_path} must be raw uncompressed bytes",
            )

        # 3. Verify verified_sources.geojson schema and zero PII
        vsrc = self._load_json("verified_sources.geojson")
        self.assertEqual(vsrc.get("type"), "FeatureCollection")
        feats = vsrc.get("features") or []
        self.assertGreaterEqual(len(feats), 100)
        forbidden_source_pii = FORBIDDEN_WELL_PII_KEYS | {
            "consultant",
            "cons_ph",
            "con_contac",
            "mail_add",
            "vol_email",
            "vol_ph",
            "volunteer",
        }
        for idx, feat in enumerate(feats):
            props = feat.get("properties") or {}
            lower_keys = {str(k).lower() for k in props.keys()}
            leaked = lower_keys & forbidden_source_pii
            self.assertFalse(
                leaked,
                f"PII key(s) {sorted(leaked)} found in verified_sources.geojson feature #{idx}",
            )

        # 4. Verify valley_30yr_summary.json schema
        summary = self._load_json("valley_30yr_summary.json")
        for key in (
            "generated_at",
            "model_id",
            "grid",
            "tracks",
            "horizons",
            "quantization",
            "binary_manifest",
            "calibration_parity",
            "harvest_qa",
            "annual_history_1996_2026",
            "annual_scenario_a_2027_2036",
            "annual_scenario_b_2027_2036",
        ):
            self.assertIn(key, summary, f"valley_30yr_summary.json missing key: {key}")

        self.assertEqual(len(summary["quantization"]), 6)
        self.assertEqual(len(summary["annual_history_1996_2026"]), 31)
        self.assertEqual(summary["annual_history_1996_2026"][0]["year"], 1996)
        self.assertEqual(summary["annual_history_1996_2026"][-1]["year"], 2026)
        self.assertEqual(len(summary["annual_scenario_a_2027_2036"]), 10)
        self.assertEqual(len(summary["annual_scenario_b_2027_2036"]), 10)
        self.assertTrue(summary["harvest_qa"].get("pii_audit_passed"))

    def test_valley_112yr_timeline_invariants_and_ui_defaults(self) -> None:
        # 1. Decode Tier 1 VPL1 header & TOC (48 chunks = 6 contam x 4 horizons x 2 tracks)
        #    Confirm full-res 360x480 8-bit VPL1 integrity & exact E. coli 2026 wellfield peak
        t1_raw = (DATA_DIR / "valley_plumes_2026_init.bin").read_bytes()
        self.assertGreaterEqual(len(t1_raw), 400_000, f"Tier 1 VPL1 unexpectedly small ({len(t1_raw)} B)")
        t1_hdr = struct.unpack_from("<4sHHHHBBBBddddIIIIII8s", t1_raw, 0)
        self.assertEqual(t1_hdr[0], b"VPL1")
        t1_nx, t1_ny, t1_nc, t1_nh, t1_nt = t1_hdr[3], t1_hdr[4], t1_hdr[5], t1_hdr[6], t1_hdr[7]
        self.assertEqual((t1_nx, t1_ny, t1_nc, t1_nh, t1_nt), (360, 480, 6, 4, 2))
        t1_contam_off = t1_hdr[16]
        t1_toc_off = t1_hdr[17]
        t1_total_runs = 0
        for cid in range(6):
            cid_runs = 0
            for h in range(4):
                for tr in range(2):
                    idx = (cid * 4 + h) * 2 + tr
                    _, _, n_runs = struct.unpack_from("<III", t1_raw, t1_toc_off + idx * 12)
                    cid_runs += n_runs
            if cid == 3:
                self.assertEqual(cid_runs, 0, "Tier 1 VPL1 cid=3 (benzene) must have zero runs (rendered site-scale)")
            else:
                self.assertGreater(cid_runs, 0, f"Tier 1 VPL1 has zero runs for cid={cid}")
            t1_total_runs += cid_runs
        self.assertGreater(t1_total_runs, 10_000)

        # Verify VPL1 full-res 2026 E. coli Town Wellfield (row=221, col=163, L1 verified) >= 800 CFU
        _, t1_e_cmin, t1_e_cmax, _, _, _ = struct.unpack_from("<12sfffff", t1_raw, t1_contam_off + 5 * 32)
        t1_e_ti = (5 * 4 + 0) * 2 + 0
        t1_e_off, _, t1_e_runs = struct.unpack_from("<III", t1_raw, t1_toc_off + t1_e_ti * 12)
        t1_target_pix = 221 * t1_nx + 163
        t1_wf_q = 0
        pos_t1 = t1_e_off
        for _ in range(t1_e_runs):
            st_p = t1_raw[pos_t1] | (t1_raw[pos_t1 + 1] << 8) | (t1_raw[pos_t1 + 2] << 16)
            rlen_t1 = t1_raw[pos_t1 + 3]
            pos_t1 += 4
            if st_p <= t1_target_pix < st_p + rlen_t1:
                t1_wf_q = t1_raw[pos_t1 + (t1_target_pix - st_p)]
                break
            pos_t1 += rlen_t1
        t1_wf_cfu = (
            0.0
            if t1_wf_q == 0
            else 10.0 ** (math.log10(t1_e_cmin) + (t1_wf_q - 1.0) / 254.0 * (math.log10(t1_e_cmax) - math.log10(t1_e_cmin)))
        )
        self.assertGreaterEqual(t1_wf_cfu, 500.0, f"VPL1 2026 Town Wellfield E. coli too low: {t1_wf_cfu:.1f}")

        # 2. Verify all 6 VPH2 headers (79 steps std / 81 benzene, t_fork_idx=59, 180x240, 4-bit anchored),
        #    strict historical zeros, 2025 vs 2026 E. coli causality, size targets (< 4.5 MB raw, < 2.0 MB gz),
        #    and tablet RAM budget
        expected_hist_years = sorted(
            set(range(1915, 1976, 5))
            | set(range(1976, 1995, 2))
            | {1918, 1919, 1945, 1946, 1978, 1979, 1995}
            | set(range(1996, 2027))
        )
        self.assertEqual(len(expected_hist_years), 59)

        def _popcount4(m: int) -> int:
            return ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)

        def _hrank(h: int, h_mask: int) -> int:
            return _popcount4(h_mask & ((1 << h) - 1))

        contam_names = ("nitrate", "pfas", "ammonia", "benzene", "pesticides", "ecoli")
        total_vph2_raw = 0
        total_vph2_gz = 0
        for cid, name in enumerate(contam_names):
            raw = (DATA_DIR / "plumes" / f"hist_{name}.bin").read_bytes()
            total_vph2_raw += len(raw)
            total_vph2_gz += len(gzip.compress(raw, compresslevel=6))

            hdr = struct.unpack_from("<4sHHHHHHHHHBB2sffffIII16s10s", raw, 0)
            (
                magic,
                ver,
                h_cid,
                n_h,
                n_tr,
                q_bits,
                n_steps,
                t_fork,
                nx,
                ny,
                q_adv_bin,
                q_mcl_bin,
                _,
                c_min,
                c_max,
                c_adv,
                c_mcl,
                steps_meta_off,
                toc_off,
                payload_off,
                u4_to_u8_bytes,
                _,
            ) = hdr

            expected_steps = 81 if name == "benzene" else 79
            self.assertEqual(magic, b"VPH2")
            self.assertEqual(ver, 2)
            self.assertEqual(h_cid, cid)
            self.assertEqual((n_h, n_tr, q_bits, nx, ny), (4, 2, 4, 180, 240))
            self.assertEqual((q_adv_bin, q_mcl_bin), (6, 11))
            self.assertEqual(n_steps, expected_steps, f"{name}: expected {expected_steps} steps, got {n_steps}")
            self.assertEqual(t_fork, 59, f"{name}: expected t_fork_idx=59, got {t_fork}")
            self.assertGreater(payload_off, toc_off)

            # Verify anchored 4-bit -> 8-bit LUT preserves exact advisory & MCL contours
            lmin_c = math.log10(c_min)
            lspan_c = math.log10(c_max) - lmin_c
            q_adv_u8 = int(round(1.0 + 254.0 * (math.log10(c_adv) - lmin_c) / lspan_c))
            q_mcl_u8 = int(round(1.0 + 254.0 * (math.log10(c_mcl) - lmin_c) / lspan_c))
            u4_to_u8 = list(u4_to_u8_bytes)
            self.assertEqual(u4_to_u8[0], 0)
            self.assertLess(u4_to_u8[5], q_adv_u8)
            self.assertGreaterEqual(u4_to_u8[6], q_adv_u8)
            self.assertLess(u4_to_u8[10], q_mcl_u8)
            self.assertGreaterEqual(u4_to_u8[11], q_mcl_u8)

            # Verify steps_meta years, scenario tags, h_mask, and toc_base_idx
            step_rows: list[tuple[int, int, int, int]] = []
            running_toc = 0
            for s in range(n_steps):
                yr_f, qtr, tag, h_mask, _, t_base = struct.unpack_from("<fBBBBI", raw, steps_meta_off + s * 12)
                yr_i = int(round(yr_f))
                self.assertEqual(qtr, 4)
                self.assertEqual(t_base, running_toc)
                if s < 59:
                    self.assertEqual(yr_i, expected_hist_years[s])
                    self.assertEqual(tag, 0)
                    expected_mask = 0b1001 if yr_i < 1996 else 0b1111
                    self.assertEqual(h_mask, expected_mask)
                elif s < 69:
                    self.assertEqual(yr_i, 2027 + (s - 59))
                    self.assertEqual(tag, 1)
                    self.assertEqual(h_mask, 0b1111)
                elif s < 79:
                    self.assertEqual(yr_i, 2027 + (s - 69))
                    self.assertEqual(tag, 2)
                    self.assertEqual(h_mask, 0b1111)
                elif s == 79:
                    self.assertEqual(yr_i, 2026)
                    self.assertEqual(tag, 3)
                    self.assertEqual(h_mask, 0b1111)
                else:
                    self.assertEqual(yr_i, 2026)
                    self.assertEqual(tag, 4)
                    self.assertEqual(h_mask, 0b1111)
                step_rows.append((yr_i, tag, h_mask, t_base))
                running_toc += _popcount4(h_mask) * n_tr

            # Strict historical zero guards: PFAS 1915-1978, Pesticides 1915-1945, E. coli Ver 1915-1918
            if name == "pfas":
                for yr_i, tag, h_mask, t_base in step_rows:
                    if tag == 0 and yr_i <= 1978:
                        for p_i in range(_popcount4(h_mask) * n_tr):
                            _, length, n_runs = struct.unpack_from("<III", raw, toc_off + (t_base + p_i) * 12)
                            self.assertEqual((length, n_runs), (0, 0), f"PFAS yr {yr_i} must be strictly 0")
            if name == "pesticides":
                for yr_i, tag, h_mask, t_base in step_rows:
                    if tag == 0 and yr_i <= 1945:
                        for p_i in range(_popcount4(h_mask) * n_tr):
                            _, length, n_runs = struct.unpack_from("<III", raw, toc_off + (t_base + p_i) * 12)
                            self.assertEqual((length, n_runs), (0, 0), f"Pesticides yr {yr_i} must be strictly 0")
            if name == "ecoli":
                for yr_i, tag, h_mask, t_base in step_rows:
                    if tag == 0 and yr_i <= 1918:
                        for h_bit in range(4):
                            if h_mask & (1 << h_bit):
                                t_i = t_base + _hrank(h_bit, h_mask) * n_tr + 0
                                _, length, n_runs = struct.unpack_from("<III", raw, toc_off + t_i * 12)
                                self.assertEqual((length, n_runs), (0, 0), f"E. coli verified yr {yr_i} must be strictly 0")

                # Decode Town Wellfield coarse cell (221//2=110, 163//2=81) L1 verified E. coli in 2025 vs 2026
                target_pix_c = (221 // 2) * nx + (163 // 2)

                def _decode_ecoli_vph2_pix(want_yr: int) -> float:
                    row = next(r for r in step_rows if r[0] == want_yr and r[1] == 0)
                    _, _, h_mask_e, t_base_e = row
                    t_i = t_base_e + _hrank(0, h_mask_e) * n_tr + 0
                    off_e, _, n_runs_e = struct.unpack_from("<III", raw, toc_off + t_i * 12)
                    pos_e = off_e
                    for _ in range(n_runs_e):
                        st_p, rlen_e = struct.unpack_from("<HB", raw, pos_e)
                        pos_e += 3
                        n_bytes_e = (rlen_e + 1) >> 1
                        if st_p <= target_pix_c < st_p + rlen_e:
                            j = target_pix_c - st_p
                            packed_b = raw[pos_e + (j >> 1)]
                            nib = (packed_b & 0x0F) if (j & 1) == 0 else ((packed_b >> 4) & 0x0F)
                            q_val = u4_to_u8[nib]
                            return 0.0 if q_val == 0 else 10.0 ** (lmin_c + (q_val - 1.0) / 254.0 * lspan_c)
                        pos_e += n_bytes_e
                    return 0.0

                wf_2025 = _decode_ecoli_vph2_pix(2025)
                wf_2026 = _decode_ecoli_vph2_pix(2026)
                self.assertEqual(wf_2025, 0.0, f"2025 Town Wellfield E. coli backward leak: {wf_2025:.3f}")
                self.assertGreaterEqual(wf_2026, 500.0, f"2026 Town Wellfield E. coli advisory too low: {wf_2026:.1f}")

        # Compact VPH2 size & tablet RAM budget assertions (< 4.5 MB raw, < 2.0 MB gzip, < 12 MB tablet RAM)
        self.assertLess(total_vph2_raw, 4_500_000, f"Total VPH2 raw {total_vph2_raw:,} >= 4.5 MB")
        self.assertLess(total_vph2_gz, 2_000_000, f"Total VPH2 gzip {total_vph2_gz:,} >= 2.0 MB")
        self.assertLess(total_vph2_raw + 4_000_000, 12_000_000)

        # 3. Verify 112-year summary JSON fields & backward compatibility
        summary = self._load_json("valley_30yr_summary.json")
        self.assertEqual(summary.get("tier2_format"), "VPH2")
        self.assertEqual(summary.get("tier2_n_steps_std"), 79)
        self.assertEqual(summary.get("tier2_n_steps_bz"), 81)
        self.assertEqual(summary.get("tier2_t_fork_idx"), 59)
        self.assertEqual(summary.get("timeline_start_year"), 1915)
        self.assertEqual(summary.get("timeline_end_year"), 2026)
        self.assertEqual(summary.get("projection_end_year"), 2036)
        self.assertEqual(summary.get("t_fork_idx"), 112)
        self.assertEqual(summary.get("t_2026_idx"), 111)
        self.assertEqual(summary.get("n_steps_std"), 132)
        self.assertEqual(summary.get("n_steps_bz"), 134)

        hist112 = summary.get("annual_history_1915_2026") or []
        hist31 = summary.get("annual_history_1996_2026") or []
        self.assertEqual(len(hist112), 112)
        self.assertEqual(hist112[0]["year"], 1915)
        self.assertEqual(hist112[-1]["year"], 2026)
        self.assertEqual(len(hist31), 31)
        self.assertEqual(hist31, hist112[81:])

        inv = summary.get("historical_invariants") or {}
        self.assertEqual(inv.get("pfas_1915_1978_max"), 0.0)
        self.assertEqual(inv.get("pesticides_1915_1945_max"), 0.0)
        self.assertEqual(inv.get("ecoli_ver_1915_1918_max"), 0.0)
        self.assertLess(float(inv.get("ecoli_wellfield_2025_cfu", 999.0)), 1.0)
        self.assertGreaterEqual(float(inv.get("ecoli_wellfield_2026_cfu", 0.0)), 500.0)
        self.assertEqual(inv.get("dry_stalled_max"), 0)
        self.assertTrue(inv.get("zero_dilution_parity_all"))
        self.assertGreaterEqual(len(summary.get("era_milestones") or []), 10)
        self.assertIn("mass_balance", summary.get("hydrology_1915_1978") or {})

        # 3b. Scientific regression guards (P1-1, P1-2, P2-2): no cap-switch cliffs or single-cell zone-5 pins
        by_yr = {r["year"]: r["contaminants"] for r in hist112}
        scen_a_2036 = summary["annual_scenario_a_2027_2036"][-1]["contaminants"]
        scen_b_2036 = summary["annual_scenario_b_2027_2036"][-1]["contaminants"]

        # Pre-1919 Verified E. coli strictly 0.0; 2009 Wilson pre-cutoff stays above 2010 post-cutoff
        for yr_e in (1915, 1916, 1917, 1918):
            self.assertEqual(by_yr[yr_e]["ecoli"]["ver_peak_l1"], 0.0)
        self.assertGreater(by_yr[2009]["ecoli"]["ver_area_gt_mcl_km2"], by_yr[2010]["ecoli"]["ver_area_gt_mcl_km2"])
        self.assertGreater(by_yr[2009]["ecoli"]["ver_wells_gt_mcl"], by_yr[2010]["ecoli"]["ver_wells_gt_mcl"])

        # No 1989->1990 nitrate conc_cap_early cliff; no 35.0 mg/L zone-5 flatline in 1995/2000 or 2036B
        self.assertLess(by_yr[1989]["nitrate"]["hol_peak_l1"], 16.0)
        # The 1990 seam is the South Park handoff: Verified is strictly monotonic and Holistic stays within 3 mg/L.
        sp_seam = summary["historical_invariants"]["seam_checks"]["south_park_1989_to_1990"]
        self.assertGreaterEqual(sp_seam["sp_no3_ver_peak_1990_mgL"], sp_seam["sp_no3_ver_peak_1989_mgL"])
        self.assertLess(abs(sp_seam["sp_no3_ver_peak_1990_mgL"] - sp_seam["sp_no3_hol_peak_1989_mgL"]), 3.0)
        self.assertLess(by_yr[1995]["nitrate"]["ver_peak_l1"], 20.0)
        self.assertLess(by_yr[2000]["nitrate"]["ver_peak_l1"], 20.0)
        self.assertGreaterEqual(by_yr[2026]["nitrate"]["ver_peak_l1"], 15.0)
        self.assertLessEqual(by_yr[2026]["nitrate"]["ver_peak_l1"], 26.0)
        self.assertLess(scen_b_2036["nitrate"]["ver_peak_l1"], 25.0)
        self.assertLess(scen_b_2036["nitrate"]["ver_area_gt_mcl_km2"], scen_a_2036["nitrate"]["ver_area_gt_mcl_km2"] * 0.4)
        self.assertLess(scen_b_2036["nitrate"]["ver_wells_gt_adv"], scen_a_2036["nitrate"]["ver_wells_gt_adv"] * 0.4)

        cal_parity = summary.get("calibration_parity") or {}
        self.assertTrue(
            (cal_parity.get("south_park_nitrate_ammonia") or {}).get("zero_dilution_verified") is True,
            "South Park nitrate/ammonia zero_dilution_verified must be True",
        )

        # Decode VPL1 cid=2 (ammonia) L1 vs WS and verify WS != L1 (max(ws) < max(l1) and differing pixels > 0)
        def _decode_vpl1_plane(cid_i: int, h_i: int, tr_i: int) -> bytearray:
            idx_p = (cid_i * 4 + h_i) * 2 + tr_i
            off_p, _, runs_p = struct.unpack_from("<III", t1_raw, t1_toc_off + idx_p * 12)
            out_p = bytearray(t1_nx * t1_ny)
            pos_p = off_p
            for _ in range(runs_p):
                st_p = t1_raw[pos_p] | (t1_raw[pos_p + 1] << 8) | (t1_raw[pos_p + 2] << 16)
                rlen_p = t1_raw[pos_p + 3]
                pos_p += 4
                out_p[st_p : st_p + rlen_p] = t1_raw[pos_p : pos_p + rlen_p]
                pos_p += rlen_p
            return out_p

        for tr_i, tr_lbl in ((0, "verified"), (1, "holistic")):
            nh3_l1_q = _decode_vpl1_plane(2, 0, tr_i)
            nh3_ws_q = _decode_vpl1_plane(2, 3, tr_i)
            nh3_diff_px = sum(1 for a, b in zip(nh3_l1_q, nh3_ws_q) if a != b)
            self.assertGreater(nh3_diff_px, 0, f"VPL1 cid=2 ({tr_lbl}) WS must differ from L1")
            self.assertLess(
                max(nh3_ws_q),
                max(nh3_l1_q),
                f"VPL1 cid=2 ({tr_lbl}) max(WS)={max(nh3_ws_q)} must be < max(L1)={max(nh3_l1_q)}",
            )

        # Walton Ranch pesticides VRP (start 2007): localized plume (~4-10 ppb), not pinned at 25.0 cap
        self.assertLess(by_yr[2007]["pesticides"]["ver_peak_l1"], 15.0)
        self.assertGreaterEqual(by_yr[2026]["pesticides"]["ver_peak_l1"], 3.5)
        self.assertLessEqual(by_yr[2026]["pesticides"]["ver_peak_l1"], 12.0)

        # Smooth 1979-1995 PFAS screening proxy ramp (no 1990 step cliff; 1978 strictly 0)
        self.assertEqual(by_yr[1978]["pfas"]["hol_peak_l1"], 0.0)
        self.assertGreater(by_yr[1989]["pfas"]["hol_area_gt_adv_km2"], by_yr[1989]["pfas"]["ver_area_gt_adv_km2"])

        # 4. Verify initial map load gzip budget (< 1.0 MiB)
        manifest = self._load_json("deploy_manifest.json")
        self.assertLess(manifest["totals"]["initial_map_load_gzip_bytes"], 1_048_576)

        # 5. Verify UI defaults: Geology: Off, Light basemap default, Close ✕ button in transect modal
        index_html = (ROOT_DIR / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="btn-toggle-geology"', index_html)
        self.assertIn("Geology: Off", index_html)
        self.assertIn('class="basemap-btn is-active" data-basemap="light" aria-pressed="true"', index_html)
        self.assertIn('min="1915"', index_html)

        map_js = (ROOT_DIR / "static" / "map.js").read_text(encoding="utf-8")
        self.assertIn('setBasemap("light")', map_js)

        transect_js = (ROOT_DIR / "static" / "transect_modal.js").read_text(encoding="utf-8")
        self.assertIn("Close ✕", transect_js)
        self.assertIn('id="tm-btn-close"', transect_js)

    def test_hoback_nitrate_submodel_and_valley_splice_invariants(self) -> None:
        # 1. Validate data/gpu_hoback_nitrate.json schema & physics/calibration invariants
        hb = self._load_json("gpu_hoback_nitrate.json")
        for key in (
            "generated_at",
            "model_id",
            "grid",
            "hydrostratigraphy",
            "flow_calibration",
            "transport_config",
            "calibration_benchmarks",
            "source_attribution_2026",
            "monitors",
            "annual_series",
        ):
            self.assertIn(key, hb, f"gpu_hoback_nitrate.json missing key: {key}")

        flow_cal = hb["flow_calibration"]
        ss = flow_cal["steady_state"]
        self.assertTrue(ss.get("converged"))
        self.assertLess(abs(float(ss["mass_balance_pct"])), 1e-4)
        for qk in ("Q1", "Q2", "Q3", "Q4"):
            qs = flow_cal["seasonal"][qk]
            self.assertTrue(qs.get("converged"), f"Hoback {qk} flow solve did not converge")
            self.assertLess(abs(float(qs["mass_balance_pct"])), 1e-4, f"Hoback {qk} mass balance exceeded 1e-4%")

        tcfg = hb["transport_config"]
        self.assertEqual(int(tcfg["dry_l1_stalled_particles"]), 0)

        bm26 = hb["calibration_benchmarks"]["2026_summary"]
        core_l1 = float(bm26["csm_bench_hol_l1_peak_mgl"])
        core_ws = float(bm26["csm_bench_hol_ws_peak_mgl"])
        self.assertGreaterEqual(core_l1, 10.0, f"Hoback CSM L1 peak too low: {core_l1}")
        self.assertLessEqual(core_l1, 25.0, f"Hoback CSM L1 peak too high: {core_l1}")
        self.assertGreaterEqual(core_ws, 10.0, f"Hoback CSM WS peak too low: {core_ws}")
        self.assertLessEqual(core_ws, 25.0, f"Hoback CSM WS peak too high: {core_ws}")
        self.assertLess(float(bm26["phantom_canyon_wall_max_mgl"]), 1.0)

        jw_l1 = float(hb["monitors"]["jw_subdivision"]["no3_2026_hol_l1_mgl"])
        self.assertGreaterEqual(jw_l1, 7.5, f"J-W Subdivision L1 peak too low: {jw_l1}")
        self.assertLessEqual(jw_l1, 15.0, f"J-W Subdivision L1 peak too high: {jw_l1}")
        self.assertLess(float(hb["monitors"]["phantom_canyon_wall"]["no3_2026_hol_l1_mgl"]), 1.0)

        bm36 = hb["calibration_benchmarks"]["2036_ab_remediation"]
        self.assertGreaterEqual(float(bm36["csm_service_peak_drop_pct"]), 60.0)

        # 2. Decode Tier 1 VPL1 cid=0 (nitrate) at Hoback CSM Core and old phantom canyon-wall point
        t1_raw = (DATA_DIR / "valley_plumes_2026_init.bin").read_bytes()
        t1_hdr = struct.unpack_from("<4sHHHHBBBBddddIIIIII8s", t1_raw, 0)
        self.assertEqual(t1_hdr[0], b"VPL1")
        nx, ny = t1_hdr[3], t1_hdr[4]
        xmin, ymin, dx, dy = t1_hdr[9], t1_hdr[10], t1_hdr[11], t1_hdr[12]
        ymax = ymin + ny * dy
        contam_off = t1_hdr[16]
        toc_off = t1_hdr[17]

        def _lonlat_to_3857(lon: float, lat: float) -> tuple[float, float]:
            x_m = lon * 20037508.34 / 180.0
            y_m = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) / (math.pi / 180.0) * 20037508.34 / 180.0
            return x_m, y_m

        def _decode_vpl1_nitrate(horizon_idx: int, track_idx: int) -> list[float]:
            _, cmin, cmax, _, _, _ = struct.unpack_from("<12sfffff", t1_raw, contam_off + 0 * 32)
            lmin = math.log10(cmin)
            lspan = math.log10(cmax) - lmin
            ti = (0 * 4 + horizon_idx) * 2 + track_idx
            off, _, n_runs = struct.unpack_from("<III", t1_raw, toc_off + ti * 12)
            grid = [0.0] * (nx * ny)
            pos = off
            for _ in range(n_runs):
                st_p = t1_raw[pos] | (t1_raw[pos + 1] << 8) | (t1_raw[pos + 2] << 16)
                rlen = t1_raw[pos + 3]
                pos += 4
                for j in range(rlen):
                    q = t1_raw[pos + j]
                    if q > 0:
                        grid[st_p + j] = 10.0 ** (lmin + (q - 1.0) / 254.0 * lspan)
                pos += rlen
            return grid

        l1_hol = _decode_vpl1_nitrate(0, 1)
        ws_hol = _decode_vpl1_nitrate(3, 1)

        # Hoback CSM Core bbox: 43.318-43.329 N, -110.735 to -110.727 W
        x0, y0 = _lonlat_to_3857(-110.735, 43.318)
        x1, y1 = _lonlat_to_3857(-110.727, 43.329)
        c0 = max(0, int(math.floor((x0 - xmin) / dx)))
        c1 = min(nx - 1, int(math.ceil((x1 - xmin) / dx)))
        r0 = max(0, int(math.floor((ymax - y1) / dy)))
        r1 = min(ny - 1, int(math.ceil((ymax - y0) / dy)))
        vpl1_csm_l1_peak = max(l1_hol[r * nx + c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
        vpl1_csm_ws_peak = max(ws_hol[r * nx + c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
        self.assertGreaterEqual(
            vpl1_csm_l1_peak,
            10.0,
            f"VPL1 Hoback CSM Core holistic L1 peak too low: {vpl1_csm_l1_peak:.3f} mg/L",
        )
        self.assertGreaterEqual(
            vpl1_csm_ws_peak,
            10.0,
            f"VPL1 Hoback CSM Core holistic WS peak too low: {vpl1_csm_ws_peak:.3f} mg/L",
        )

        # Old phantom canyon-wall point (43.3361, -110.7277) must be < 1.0 mg/L
        px, py = _lonlat_to_3857(-110.7277, 43.3361)
        pc = int((px - xmin) / dx)
        pr = int((ymax - py) / dy)
        phantom_l1 = l1_hol[pr * nx + pc]
        self.assertLess(
            phantom_l1,
            1.0,
            f"VPL1 phantom canyon-wall point (43.3361, -110.7277) still elevated: {phantom_l1:.3f} mg/L",
        )

        # 3. Validate valley_30yr_summary.json calibration_parity['hoback_junction_nitrate']
        summary = self._load_json("valley_30yr_summary.json")
        cal_parity = summary.get("calibration_parity") or {}
        self.assertIn("hoback_junction_nitrate", cal_parity)
        cal_hb = cal_parity["hoback_junction_nitrate"]
        self.assertIs(cal_hb.get("zero_dilution_verified"), True)
        self.assertEqual(cal_hb.get("summary_file"), "gpu_hoback_nitrate.json")
        self.assertGreaterEqual(float(cal_hb["csm_bench_2026_hol_l1_peak_mgL"]), 10.0)
        self.assertGreaterEqual(float(cal_hb["csm_bench_2026_hol_ws_peak_mgL"]), 10.0)
        self.assertLess(float(cal_hb["phantom_canyon_wall_2026_hol_l1_mgL"]), 1.0)
        self.assertGreaterEqual(float(cal_hb["submodel_2036_ab_csm_drop_pct"]), 60.0)

    def test_explorer_ui_structure_invariants(self) -> None:
        html_text = (ROOT_DIR / "static" / "index.html").read_text(encoding="utf-8")
        void_tags = {
            "area", "base", "br", "col", "embed", "hr", "img", "input",
            "link", "meta", "param", "source", "track", "wbr",
        }

        class _DomInspector(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.stack: list[tuple[str, dict[str, str | None]]] = []
                self.attrs_by_id: dict[str, dict[str, str | None]] = {}
                self.ancestors_by_id: dict[str, list[dict[str, str | None]]] = {}
                self.explore_modes: list[str] = []
                self.plume_styles: list[str] = []
                self.flow_depths: list[str] = []

            def _in_id(self, target_id: str) -> bool:
                return any(a.get("id") == target_id for _, a in self.stack)

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                ad = dict(attrs)
                el_id = ad.get("id")
                if el_id:
                    self.attrs_by_id[el_id] = ad
                    self.ancestors_by_id[el_id] = [a for _, a in self.stack]
                if self._in_id("explore-mode-bar") and ad.get("data-explore-mode"):
                    self.explore_modes.append(str(ad["data-explore-mode"]))
                if self._in_id("plume-style-bar") and ad.get("data-plume-style"):
                    self.plume_styles.append(str(ad["data-plume-style"]))
                if self._in_id("flow-depth-bar") and ad.get("data-flow-depth"):
                    self.flow_depths.append(str(ad["data-flow-depth"]))
                if tag not in void_tags:
                    self.stack.append((tag, ad))

            def handle_endtag(self, tag: str) -> None:
                for i in range(len(self.stack) - 1, -1, -1):
                    if self.stack[i][0] == tag:
                        del self.stack[i:]
                        break

        dom = _DomInspector()
        dom.feed(html_text)

        self.assertIn("explore-mode-bar", dom.attrs_by_id)
        self.assertEqual(dom.explore_modes, ["timeline", "flow3d", "lab"])

        self.assertIn("map-stage", dom.attrs_by_id)
        self.assertIn("transect-dock", dom.attrs_by_id)
        dock_ancestors = dom.ancestors_by_id["transect-dock"]
        stage_ancestors = dom.ancestors_by_id["map-stage"]
        self.assertTrue(dock_ancestors, "#transect-dock must have a parent container")
        self.assertTrue(stage_ancestors, "#map-stage must have a parent container")
        self.assertIn("explore-main", (dock_ancestors[-1].get("class") or "").split())
        self.assertIn("explore-main", (stage_ancestors[-1].get("class") or "").split())
        self.assertIs(
            dock_ancestors[-1],
            stage_ancestors[-1],
            "#transect-dock must be a direct sibling of #map-stage inside .explore-main",
        )
        self.assertFalse(
            any(a.get("id") == "map-stage" for a in dock_ancestors),
            "#transect-dock must be outside #map-stage",
        )

        self.assertIn("plume-style-bar", dom.attrs_by_id)
        self.assertEqual(dom.plume_styles, ["multilayer", "hazard"])
        self.assertIn("hazard-band-legend", dom.attrs_by_id)

        self.assertIn("toggle-sync-wells-year", dom.attrs_by_id)
        self.assertIn("checked", dom.attrs_by_id["toggle-sync-wells-year"])

        self.assertIn("toggle-show-mitigated", dom.attrs_by_id)
        self.assertNotIn("checked", dom.attrs_by_id["toggle-show-mitigated"])

        self.assertIn("flow-depth-bar", dom.attrs_by_id)
        self.assertEqual(dom.flow_depths, ["all3", "shallow", "mid", "deep", "off"])

    def test_verified_sources_lifecycle_and_presets_drilled_years(self) -> None:
        vsrc = self._load_json("verified_sources.geojson")
        feats = vsrc.get("features") or []
        self.assertEqual(len(feats), 128)
        verified_feats = [f for f in feats if (f.get("properties") or {}).get("track") == "verified"]
        estimated_feats = [f for f in feats if (f.get("properties") or {}).get("track") == "estimated"]
        self.assertEqual(len(verified_feats), 111)
        self.assertEqual(len(estimated_feats), 17)

        # Zero duplicate feature IDs across all 128 features
        feat_ids = [str((f.get("properties") or {}).get("id") or "") for f in feats]
        self.assertTrue(all(feat_ids), "Empty feature id in verified_sources.geojson")
        self.assertEqual(
            len(feat_ids),
            len(set(feat_ids)),
            f"Duplicate feature IDs in verified_sources.geojson: {len(feat_ids) - len(set(feat_ids))}",
        )
        by_id = {(f.get("properties") or {}).get("id"): f for f in feats}

        # uic_13-021 verified via E-911/parcel audit at 9705 S Hwy 89, Sec 14 (43.340851)
        uic_13_021 = by_id.get("uic_13-021")
        self.assertIsNotNone(uic_13_021, "Missing uic_13-021 in verified_sources.geojson")
        lat_13_021 = float(uic_13_021["geometry"]["coordinates"][1])
        self.assertGreater(lat_13_021, 43.338)
        self.assertLess(lat_13_021, 43.345)

        # E-911/parcel/DEM audit spot-checks (Broken Arrow, Walton Ranch, Wrangler, Maverik #28)
        uic_13_512 = by_id.get("uic_13-512")
        self.assertIsNotNone(uic_13_512, "Missing uic_13-512 in verified_sources.geojson")
        self.assertLess(float(uic_13_512["geometry"]["coordinates"][1]), 43.30)
        self.assertIs(uic_13_512["properties"].get("mf6_active"), True)

        vrp_walton = by_id.get("vrp_58.156")
        self.assertIsNotNone(vrp_walton, "Missing vrp_58.156 in verified_sources.geojson")
        self.assertLess(float(vrp_walton["geometry"]["coordinates"][1]), 43.51)

        ust_wrangler = by_id.get("ust_0-003569")
        self.assertIsNotNone(ust_wrangler, "Missing ust_0-003569 in verified_sources.geojson")
        self.assertLess(float(ust_wrangler["geometry"]["coordinates"][1]), 43.478)

        lust_maverik = by_id.get("lust_0-001517")
        self.assertIsNotNone(lust_maverik, "Missing lust_0-001517 in verified_sources.geojson")
        self.assertGreater(float(lust_maverik["geometry"]["coordinates"][1]), 43.46)

        # Snow King UIC moved off Horse Creek to Jackson (lat > 43.460)
        snow_king = by_id.get("uic_5C4-98-1_snow_king")
        self.assertIsNotNone(snow_king, "Missing uic_5C4-98-1_snow_king in verified_sources.geojson")
        self.assertGreater(float(snow_king["geometry"]["coordinates"][1]), 43.460)

        # Hoback RV Park & Hoback Market commercial septic sources wired into gpu_hoback_nitrate
        for hb_src_id in ("wdeq_nov_6016_20_hoback_rv", "swf_2016_0034_hoback_market_septic"):
            hb_feat = by_id.get(hb_src_id)
            self.assertIsNotNone(hb_feat, f"Missing {hb_src_id} in verified_sources.geojson")
            hb_props = hb_feat.get("properties") or {}
            self.assertIs(hb_props.get("emits_plume"), True, f"{hb_src_id} must have emits_plume=True")
            self.assertEqual(hb_props.get("modeled_in"), "gpu_hoback_nitrate")

        categories = {f.get("properties", {}).get("category") for f in feats}
        self.assertIn("ecoli_event", categories)

        jac = next(
            (f for f in feats if (f.get("properties") or {}).get("id") == "jac_afff_pfas"),
            None,
        )
        self.assertIsNotNone(jac, "Missing jac_afff_pfas feature in verified_sources.geojson")
        self.assertIs(jac["properties"].get("legacy_plume_active"), True)

        missing_resolved_year: list[str] = []
        for feat in feats:
            props = feat.get("properties") or {}
            status_l = str(props.get("status") or "").lower()
            if any(tok in status_l for tok in ("resolved", "terminated", "closed")):
                if props.get("resolved_year") is None:
                    missing_resolved_year.append(str(props.get("id") or props.get("name")))
        self.assertEqual(
            missing_resolved_year,
            [],
            f"Resolved/terminated/closed sources missing resolved_year: {missing_resolved_year}",
        )

        presets_doc = self._load_json("cross_sections_presets.json")
        presets = presets_doc.get("presets") or []
        self.assertGreaterEqual(len(presets), 5)
        total_projected_wells = 0
        for preset in presets:
            wells = preset.get("wells") or []
            self.assertGreater(len(wells), 0, f"Preset {preset.get('id')} has no projected wells")
            for w in wells:
                total_projected_wells += 1
                self.assertIn("priority_date", w)
                self.assertIn("drilled_year", w)
                dy = w["drilled_year"]
                self.assertIsInstance(dy, int)
                self.assertNotIsInstance(dy, bool)
                self.assertGreaterEqual(dy, 1800)
                self.assertLessEqual(dy, 2099)
        self.assertGreater(total_projected_wells, 1000)

    def test_hygiene_zero_legacy_scroll_or_local_paths(self) -> None:
        text_exts = {".html", ".css", ".js", ".mjs", ".json", ".svg", ".txt", ".md"}
        targets = [
            ROOT_DIR / "server.py",
            DATA_DIR / "deploy_manifest.json",
            *(
                p
                for p in sorted((ROOT_DIR / "static").rglob("*"))
                if p.is_file() and p.suffix.lower() in text_exts
            ),
        ]
        for path in targets:
            content = path.read_text(encoding="utf-8")
            lower = content.lower()
            for forbidden in ("tetonscroll", "tscroll"):
                self.assertNotIn(
                    forbidden,
                    lower,
                    f"Forbidden legacy reference {forbidden!r} found in {path.relative_to(ROOT_DIR)}",
                )

        manifest_text = (DATA_DIR / "deploy_manifest.json").read_text(encoding="utf-8")
        for local_prefix in ("/hd2/", "/srv/work/"):
            self.assertNotIn(
                local_prefix,
                manifest_text,
                f"Local filesystem path {local_prefix!r} leaked into data/deploy_manifest.json",
            )


class ServerHttpSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.servers = server.create_servers(["127.0.0.1"], 0, base_dir=ROOT_DIR)
        cls.srv = cls.servers[0]
        cls.host, cls.port = cls.srv.server_address[:2]
        cls.base_url = f"http://{cls.host}:{cls.port}"
        cls.thread = threading.Thread(
            target=cls.srv.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.thread.join(timeout=2.0)

    def _get(self, path: str, *, accept_gzip: bool = False) -> tuple[int, dict[str, str], bytes]:
        headers = {"Accept-Encoding": "gzip"} if accept_gzip else {}
        req = urllib.request.Request(f"{self.base_url}{path}", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            if resp_headers.get("content-encoding") == "gzip":
                raw = gzip.decompress(raw)
            return resp.status, resp_headers, raw

    def test_bind_guard_rejects_wildcard(self) -> None:
        with self.assertRaises(ValueError):
            server.parse_bind_list("0.0.0.0")
        with self.assertRaises(ValueError):
            server.parse_bind_list("::")

    def test_root_index_html(self) -> None:
        status, headers, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        text = body.decode("utf-8")
        self.assertIn("Teton County Water Explorer", text)
        self.assertIn("./app.js", text)
        for needle in (
            "site-title-link",
            "site-search",
            "site-search-input",
            "btn-site-search-open",
            "tab-explore",
            "tab-point-source-lab",
            "tab-testing",
            "tab-wiki",
            "btn-nav-menu",
            "nav-menu-popover",
            "view-home",
            "view-explore",
            "view-wells3d",
            "view-wiki",
            "view-testing",
            "focus-story-card",
            'property="og:image"',
            'name="twitter:card"',
            "media/og_preview.png",
        ):
            self.assertIn(needle, text)
        og_status, og_headers, og_body = self._get("/media/og_preview.png")
        self.assertEqual(og_status, 200)
        self.assertIn("image/png", og_headers.get("content-type", ""))
        self.assertGreater(len(og_body), 20_000)

    def test_api_health(self) -> None:
        status, _, body = self._get("/api/health")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload.get("status"), "ok")
        self.assertEqual(payload.get("missing_expected_files"), [])
        self.assertGreaterEqual(payload.get("available_count", 0), len(server.EXPECTED_DATA_FILES))
        self.assertIn("gpu_hoback_nitrate.json", payload.get("files", {}))
        self.assertTrue(payload["files"]["gpu_hoback_nitrate.json"].get("exists"))

    def test_api_usgs_live(self) -> None:
        status, _, body = self._get("/api/usgs-live")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn(payload.get("source"), ("live", "snapshot"))
        self.assertIsInstance(payload.get("sites"), list)
        self.assertGreater(payload.get("site_count", 0), 0)

    def test_data_endpoints(self) -> None:
        endpoints = (
            ("/data/briefing.json", dict),
            ("/data/docs_synthesis.json", dict),
            ("/data/wq_stations.geojson", dict),
            ("/data/wells.geojson", dict),
            ("/data/geology_detailed.geojson", dict),
            ("/data/geology_bedrock.geojson", dict),
            ("/data/geology_unit_catalog.json", dict),
            ("/data/wells_3d.json", dict),
            ("/data/terrain_3d.json", dict),
            ("/data/cross_sections_presets.json", dict),
            ("/data/flow_field_meta.json", dict),
            ("/data/risk_simulations.json", dict),
            ("/data/deploy_manifest.json", dict),
            ("/data/mf6_pfas_3d.json", dict),
            ("/data/gpu_pfas_3d.json", dict),
            ("/data/gpu_fish_creek_n.json", dict),
            ("/data/gpu_south_park_n.json", dict),
            ("/data/gpu_jackson_benzene.json", dict),
            ("/data/gpu_hoback_nitrate.json", dict),
            ("/data/benzene_plumes_site.json", dict),
            ("/data/verified_sources.geojson", dict),
            ("/data/valley_30yr_summary.json", dict),
        )
        for path, expected_type in endpoints:
            status, headers, body = self._get(path, accept_gzip=True)
            self.assertEqual(status, 200, f"Unexpected status for {path}")
            self.assertEqual(headers.get("content-encoding"), "gzip", f"Expected gzip on {path}")
            parsed = json.loads(body.decode("utf-8"))
            self.assertIsInstance(parsed, expected_type)

        # Verify nested /data/plumes/*.bin and Tier 1 binary serve cleanly
        for bin_path, expected_magic in (
            ("/data/valley_plumes_2026_init.bin", b"VPL1"),
            ("/data/plumes/hist_nitrate.bin", b"VPH2"),
            ("/data/plumes/hist_pfas.bin", b"VPH2"),
        ):
            st_b, hdrs_b, body_b = self._get(bin_path, accept_gzip=True)
            self.assertEqual(st_b, 200, f"Unexpected status for {bin_path}")
            self.assertEqual(body_b[:4], expected_magic)

    def test_flow_field_binary_endpoint(self) -> None:
        req_gz = urllib.request.Request(
            f"{self.base_url}/data/flow_field.bin",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_gz, timeout=15) as resp:
            wire_bytes = resp.read()
            headers = {k.lower(): v for k, v in resp.headers.items()}
            self.assertEqual(resp.status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            self.assertEqual(headers.get("content-type"), "application/octet-stream")
            self.assertLess(len(wire_bytes), 750_000)
            body = gzip.decompress(wire_bytes)
            self.assertEqual(len(body), 2408000)

        status_raw, headers_raw, body_raw = self._get("/data/flow_field.bin", accept_gzip=False)
        self.assertEqual(status_raw, 200)
        self.assertNotEqual(headers_raw.get("content-encoding"), "gzip")
        self.assertEqual(len(body_raw), 2408000)
        self.assertEqual(body_raw, body)

    def test_flow_field_3d_binary_endpoint(self) -> None:
        bin_path = DATA_DIR / "flow_field_3d.bin"
        self.assertTrue(bin_path.is_file(), "Missing data/flow_field_3d.bin")
        self.assertEqual(bin_path.stat().st_size, 542944)

        status_raw, headers_raw, body_raw = self._get("/data/flow_field_3d.bin", accept_gzip=False)
        self.assertEqual(status_raw, 200)
        self.assertEqual(headers_raw.get("content-type"), "application/octet-stream")
        self.assertEqual(int(headers_raw.get("content-length", "0")), 542944)
        self.assertEqual(len(body_raw), 542944)
        self.assertEqual(body_raw[:4], b"FF3D")

        req_gz = urllib.request.Request(
            f"{self.base_url}/data/flow_field_3d.bin",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_gz, timeout=15) as resp:
            wire_bytes = resp.read()
            headers_gz = {k.lower(): v for k, v in resp.headers.items()}
            self.assertEqual(resp.status, 200)
            self.assertEqual(headers_gz.get("content-encoding"), "gzip")
            self.assertEqual(headers_gz.get("content-type"), "application/octet-stream")
            self.assertLess(len(wire_bytes), 115_000)
            self.assertEqual(gzip.decompress(wire_bytes), body_raw)

        st_h, _, body_h = self._get("/api/health")
        self.assertEqual(st_h, 200)
        health = json.loads(body_h.decode("utf-8"))
        self.assertIn("flow_field_3d.bin", health.get("files", {}))
        ff3d_meta = health["files"]["flow_field_3d.bin"]
        self.assertTrue(ff3d_meta.get("exists"))
        self.assertEqual(ff3d_meta.get("size_bytes"), 542944)
        self.assertNotIn("flow_field_3d.bin", health.get("missing_expected_files", []))

    def test_benzene_site_plumes_invariants(self) -> None:
        # 1. File exists, serves HTTP 200 via test server, and is listed in /api/health
        bz_path = DATA_DIR / "benzene_plumes_site.json"
        self.assertTrue(bz_path.is_file(), "Missing data/benzene_plumes_site.json")

        st, hdrs, body = self._get("/data/benzene_plumes_site.json", accept_gzip=True)
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("content-encoding"), "gzip")
        bz = json.loads(body.decode("utf-8"))

        st_h, _, body_h = self._get("/api/health")
        self.assertEqual(st_h, 200)
        health = json.loads(body_h.decode("utf-8"))
        self.assertIn("benzene_plumes_site.json", health.get("files", {}))
        self.assertTrue(health["files"]["benzene_plumes_site.json"].get("exists"))
        self.assertNotIn("benzene_plumes_site.json", health.get("missing_expected_files", []))

        # 2. Site-scale Domenico model & site inventory invariants
        model = bz.get("model") or {}
        reporting_floor = model.get("reporting_floor_ugL", model.get("c_min_ugL"))
        self.assertEqual(float(reporting_floor), 0.5)
        self.assertEqual(float(model.get("b_mix_m")), 2.5)

        counts = bz.get("counts") or {}
        sites = bz.get("sites") or []
        lust_open = [s for s in sites if s.get("category") == "lust_open"]
        lust_resolved = [s for s in sites if s.get("category") == "lust_resolved"]
        vrp_sites = [s for s in sites if s.get("category") == "vrp"]
        early_fuel = [s for s in sites if s.get("category") == "early_fuel"]

        self.assertEqual(counts.get("lust_open"), 6)
        self.assertEqual(len(lust_open), 6)
        self.assertEqual(counts.get("lust_resolved"), 46)
        self.assertEqual(len(lust_resolved), 46)
        self.assertEqual(counts.get("vrp_closed_gw"), 4)
        self.assertEqual(len(vrp_sites), 4)
        for v in vrp_sites:
            self.assertEqual(str(v.get("status") or "").lower(), "closed")
        self.assertEqual(counts.get("early_fuel_clusters"), 4)
        self.assertEqual(len(early_fuel), 4)
        for ef in early_fuel:
            self.assertIsNotNone(ef.get("resolved_year"))
            self.assertLessEqual(int(ef["resolved_year"]), 1998)
            for yr_pt, c_pt in zip(ef.get("years") or [], ef.get("c0_base") or []):
                if int(yr_pt) >= 1998:
                    self.assertEqual(float(c_pt), 0.0, f"Early fuel {ef['id']} non-zero at year {yr_pt}")

        dw_grids = bz.get("dewatering_grids") or {}
        for dw_key in ("dewatering_150", "dewatering_400"):
            self.assertIn(dw_key, dw_grids, f"Missing embedded {dw_key} dewatering scenario")
            dw = dw_grids[dw_key]
            self.assertEqual(dw.get("replaces_site_id"), "0-003436")
            self.assertEqual(float(dw.get("dx_m")), 10.0)
            self.assertGreater(len(dw.get("l1_sparse") or []), 0)

        # 3. verified_sources.geojson petroleum & non-emitting UST guards
        vsrc = json.loads((DATA_DIR / "verified_sources.geojson").read_text(encoding="utf-8"))
        feats = vsrc.get("features") or []

        walton = next((f for f in feats if (f.get("properties") or {}).get("id") == "vrp_58.156"), None)
        self.assertIsNotNone(walton, "Missing vrp_58.156 in verified_sources.geojson")
        self.assertNotIn("benzene", walton["properties"].get("contaminants") or [])

        ust_feats = [f for f in feats if (f.get("properties") or {}).get("category") == "ust"]
        self.assertEqual(len(ust_feats), 17)
        for uf in ust_feats:
            self.assertIs(uf["properties"].get("emits_plume"), False)

        fireside = next(
            (
                f
                for f in feats
                if (f.get("properties") or {}).get("alt_id") == "0-004164"
                or (f.get("properties") or {}).get("id") == "0-004164"
            ),
            None,
        )
        self.assertIsNotNone(fireside, "Missing 0-004164 in verified_sources.geojson")
        self.assertIs(fireside["properties"].get("public_conc_confirmed"), False)

        # 4. valley_30yr_summary.json 2026 benzene & calibration parity invariants
        summary = json.loads((DATA_DIR / "valley_30yr_summary.json").read_text(encoding="utf-8"))
        row_2026 = next((r for r in summary.get("annual_history_1915_2026", []) if r.get("year") == 2026), None)
        self.assertIsNotNone(row_2026, "Missing 2026 row in valley_30yr_summary.json")
        bz2026 = row_2026["contaminants"]["benzene"]
        self.assertLess(float(bz2026["ver_area_gt_mcl_km2"]), 0.05)
        self.assertLess(float(bz2026["hol_area_gt_mcl_km2"]), 0.05)
        self.assertLessEqual(int(bz2026["ver_wells_gt_mcl"]), 15)
        self.assertLessEqual(int(bz2026["hol_wells_gt_mcl"]), 15)
        self.assertEqual(bz2026["hol_area_gt_adv_km2"], bz2026["ver_area_gt_adv_km2"])
        self.assertEqual(bz2026["hol_area_gt_mcl_km2"], bz2026["ver_area_gt_mcl_km2"])
        self.assertEqual(bz2026["hol_wells_gt_adv"], bz2026["ver_wells_gt_adv"])
        self.assertEqual(bz2026["hol_wells_gt_mcl"], bz2026["ver_wells_gt_mcl"])
        self.assertEqual(bz2026["hol_peak_l1"], bz2026["ver_peak_l1"])

        cal_bz = summary["calibration_parity"]["downtown_jackson_benzene"]
        self.assertLess(float(cal_bz["wsk_well_ppb"]), 0.5)
        self.assertEqual(float(cal_bz["dx_m"]), 10.0)

    def test_geology_vector_tiles_endpoint(self) -> None:
        status, headers, body = self._get("/tiles/geology/12/787/1498.pbf", accept_gzip=True)
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("content-type"), "application/vnd.mapbox-vector-tile")
        self.assertEqual(headers.get("content-encoding"), "gzip")
        self.assertGreater(len(body), 500)

        status_raw, headers_raw, body_raw = self._get("/tiles/geology/12/787/1498.pbf", accept_gzip=False)
        self.assertEqual(status_raw, 200)
        self.assertEqual(body_raw, body)
        self.assertNotEqual(headers_raw.get("content-encoding"), "gzip")

        status_empty, _, body_empty = self._get("/tiles/geology/12/0/0.pbf", accept_gzip=True)
        self.assertEqual(status_empty, 204)
        self.assertEqual(body_empty, b"")

    def test_http_range_partial_content(self) -> None:
        raw_bin = (DATA_DIR / "flow_field.bin").read_bytes()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15)
        try:
            conn.request("GET", "/data/flow_field.bin", headers={"Range": "bytes=0-15"})
            resp = conn.getresponse()
            body = resp.read()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            self.assertEqual(resp.status, 206)
            self.assertEqual(headers.get("accept-ranges"), "bytes")
            self.assertEqual(headers.get("content-range"), f"bytes 0-15/{len(raw_bin)}")
            self.assertEqual(headers.get("content-length"), "16")
            self.assertEqual(body, raw_bin[:16])

            # Also verify Range works even when Accept-Encoding: gzip is sent (browser <video> behavior)
            conn.request(
                "GET",
                "/data/flow_field.bin",
                headers={"Range": "bytes=16-31", "Accept-Encoding": "gzip"},
            )
            resp2 = conn.getresponse()
            body2 = resp2.read()
            headers2 = {k.lower(): v for k, v in resp2.getheaders()}
            self.assertEqual(resp2.status, 206)
            self.assertEqual(headers2.get("content-range"), f"bytes 16-31/{len(raw_bin)}")
            self.assertEqual(body2, raw_bin[16:32])

            # Unsatisfiable range -> 416
            conn.request("GET", "/data/flow_field.bin", headers={"Range": "bytes=99999999-100000010"})
            resp3 = conn.getresponse()
            resp3.read()
            headers3 = {k.lower(): v for k, v in resp3.getheaders()}
            self.assertEqual(resp3.status, 416)
            self.assertEqual(headers3.get("content-range"), f"bytes */{len(raw_bin)}")
        finally:
            conn.close()

    def test_pfas_and_deploy_routes_assets(self) -> None:
        status, _, html = self._get("/")
        self.assertEqual(status, 200)
        text = html.decode("utf-8")
        for needle in (
            "site-title-link",
            "site-search",
            "site-search-input",
            "btn-site-search-open",
            "tab-explore",
            "tab-point-source-lab",
            "tab-testing",
            "tab-wiki",
            "btn-nav-menu",
            "nav-menu-popover",
            "view-home",
            "view-explore",
            "view-wells3d",
            "view-wiki",
            "view-testing",
            "view-data-sources",
            "view-model-testing",
            "view-testing-targets",
            "view-streamflow",
            "view-wastewater",
            "focus-story-card",
        ):
            self.assertIn(needle, text)

        for js_path in (
            "/home.js",
            "/wiki.js",
            "/how_it_works.js",
            "/wiki_methodology.js",
            "/valley_plumes.js",
            "/verified_sources.js",
            "/transect_slicer.js",
            "/transect_modal.js",
            "/records.js",
            "/deploy.js",
            "/well_testing_data.js",
            "/well_testing_logic.js",
            "/well_testing.js",
            "/docs_subnav.js",
            "/data_sources.js",
            "/lightbox.js",
            "/model_testing.js",
            "/testing_targets_map.js",
            "/streamflow.js",
            "/wastewater_map.js",
            "/site_search.js",
        ):
            st, hdrs, body = self._get(js_path, accept_gzip=True)
            self.assertEqual(st, 200, f"Expected 200 for {js_path}")
            self.assertIn("javascript", hdrs.get("content-type", ""))
            self.assertGreater(len(body), 1000)

        # Home page Tools and Stories card thumbnails + Model Testing visuals tracked in git
        for card in ("capture", "flow3d", "hoback", "lab", "mogul", "pfas", "pubplace", "wells3d"):
            media_path = f"/media/card_{card}.png"
            st_m, hdrs_m, body_m = self._get(media_path, accept_gzip=False)
            self.assertEqual(st_m, 200, f"Expected 200 for {media_path}")
            self.assertEqual(hdrs_m.get("content-type"), "image/png")
            self.assertGreater(len(body_m), 50_000)

        for ev in (
            "m8_ablation",
            "prism_recharge",
            "wt_uncertainty",
            "flow_dir_confidence",
            "blind_calibration",
            "pfas_prob4",
            "pfas_prob10",
            "pfas_capture_diag",
            "nitrate_valley",
            "nitrate_wilson",
            "nitrate_south_park",
            "nitrate_hoback",
            "nitrate_regional_bars",
        ):
            media_path = f"/media/eval_{ev}.png"
            st_m, hdrs_m, body_m = self._get(media_path, accept_gzip=False)
            self.assertEqual(st_m, 200, f"Expected 200 for {media_path}")
            self.assertEqual(hdrs_m.get("content-type"), "image/png")
            self.assertGreater(len(body_m), 20_000)

        for ov in ("pfas", "nitrate", "head_flow"):
            ov_path = f"/media/target_overlay_{ov}.png"
            st_o, hdrs_o, body_o = self._get(ov_path, accept_gzip=False)
            self.assertEqual(st_o, 200, f"Expected 200 for {ov_path}")
            self.assertEqual(hdrs_o.get("content-type"), "image/png")
            self.assertGreater(len(body_o), 2_000)

        # New M8a page datasets (zero PII + required schema keys)
        for data_name, req_keys in (
            ("data_sources_catalog.json", ("totals", "groups")),
            ("model_testing_summary.json", ("ablation_models", "ensemble", "pfas_ensemble", "next20_targets")),
            ("testing_targets_map.json", ("version", "overlay_bounds", "overlays", "categories", "targets")),
            ("streamflow_10yr.json", ("quarters", "streams", "model_version")),
            ("wastewater_gap_summary.json", ("inventory", "reconciliation", "gaps", "dtw_by_class", "outside_gap_points")),
        ):
            st_j, _, body_j = self._get(f"/data/{data_name}", accept_gzip=True)
            self.assertEqual(st_j, 200, f"Expected 200 for /data/{data_name}")
            parsed_j = json.loads(body_j.decode("utf-8"))
            for rk in req_keys:
                self.assertIn(rk, parsed_j, f"{data_name} missing {rk}")

        # Wastewater & Septic Polygons endpoint + 12,334 parity + zero PII + on_demand_tab manifest budget
        st_ww, hdrs_ww, body_ww = self._get("/data/wastewater_polygons.geojson", accept_gzip=True)
        self.assertEqual(st_ww, 200, "Expected 200 for /data/wastewater_polygons.geojson")
        self.assertEqual(hdrs_ww.get("content-encoding"), "gzip")
        ww_doc = json.loads(body_ww.decode("utf-8"))
        self.assertEqual(ww_doc.get("type"), "FeatureCollection")
        self.assertEqual(len(ww_doc.get("features", [])), 12334)
        ww_forbidden = FORBIDDEN_WELL_PII_KEYS | {"pidn", "address", "st_address", "street_num", "impsval", "acctval", "landval"}
        for idx, feat in enumerate(ww_doc["features"][::100]):
            props = feat.get("properties") or {}
            leaked = {k.lower() for k in props} & ww_forbidden
            self.assertFalse(leaked, f"PII key(s) {sorted(leaked)} in wastewater_polygons.geojson #{idx}")

        manifest = json.loads((ROOT_DIR / "data" / "deploy_manifest.json").read_text(encoding="utf-8"))
        self.assertLess(manifest["totals"]["initial_map_load_gzip_bytes"], 1_048_576)
        manifest_by_path = {f["path"]: f for f in manifest.get("files", [])}
        self.assertEqual(manifest_by_path["data/wastewater_polygons.geojson"]["load_stage"], "on_demand_tab")
        self.assertEqual(manifest_by_path["data/wastewater_gap_summary.json"]["load_stage"], "on_demand_tab")
        self.assertEqual(manifest_by_path["data/testing_targets_map.json"]["load_stage"], "on_demand_tab")

    def test_ecoli_story_json_endpoint(self) -> None:
        status, _, html = self._get("/")
        self.assertEqual(status, 200)
        text = html.decode("utf-8")
        for needle in ("site-title-link", "tab-explore", "tab-wiki"):
            self.assertIn(needle, text)

        st_json, hdrs_json, body_json = self._get("/data/ecoli_jackson_story.json", accept_gzip=True)
        self.assertEqual(st_json, 200)
        self.assertEqual(hdrs_json.get("content-encoding"), "gzip")
        story = json.loads(body_json.decode("utf-8"))
        self.assertEqual(story.get("pwsid"), "WY5600213")
        self.assertEqual(story.get("advisory_duration_hours"), 44)
        self.assertEqual(story.get("confirmed_illnesses"), 0)
        self.assertGreaterEqual(len(story.get("wellfield_permits", [])), 5)
        self.assertGreaterEqual(len(story.get("timeline", [])), 5)

    def test_base_path_subpath_deployment(self) -> None:
        servers = server.create_servers(
            ["127.0.0.1"], 0, base_dir=ROOT_DIR, base_path="/water"
        )
        srv = servers[0]
        host, port = srv.server_address[:2]
        thread = threading.Thread(
            target=srv.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        thread.start()

        def raw_get(path: str, *, accept_gzip: bool = False):
            conn = http.client.HTTPConnection(host, port, timeout=15)
            try:
                headers = {"Accept-Encoding": "gzip"} if accept_gzip else {}
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, resp_headers, body
            finally:
                conn.close()

        try:
            status, headers, _ = raw_get("/water")
            self.assertEqual(status, 308)
            self.assertEqual(headers.get("location"), "/water/")

            status, headers, body = raw_get("/water/")
            self.assertEqual(status, 200)
            self.assertIn("text/html", headers.get("content-type", ""))
            self.assertIn("./app.js", body.decode("utf-8"))

            status, _, body = raw_get("/water/api/health")
            self.assertEqual(status, 200)
            health = json.loads(body.decode("utf-8"))
            self.assertEqual(health.get("status"), "ok")

            status, headers, body = raw_get(
                "/water/data/risk_simulations.json", accept_gzip=True
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            parsed = json.loads(gzip.decompress(body).decode("utf-8"))
            self.assertIsInstance(parsed, dict)
            self.assertEqual(len(parsed.get("scenarios", [])), 11)

            status, headers, body = raw_get(
                "/water/tiles/geology/12/787/1498.pbf", accept_gzip=True
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            self.assertGreater(len(gzip.decompress(body)), 500)

            status, _, _ = raw_get("/")
            self.assertEqual(status, 404)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
