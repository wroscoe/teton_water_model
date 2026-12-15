import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  WW_SEPTIC_CLASSES,
  WW_SUB_AREA_BOUNDS,
  WW_TREATMENT_META,
  WW_TREATMENT_ORDER,
  classifyDtwRisk,
  formatGapSummaryMetrics,
  matchesWastewaterFilter,
} from "../static/wastewater_map.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const POLYS_PATH = path.join(ROOT, "data", "wastewater_polygons.geojson");
const SUMMARY_PATH = path.join(ROOT, "data", "wastewater_gap_summary.json");

const FORBIDDEN_PII_KEYS = new Set([
  "owner",
  "owner_name",
  "first_name",
  "firstname",
  "last_name",
  "lastname",
  "company",
  "createdby",
  "facilityname",
  "facility_name",
  "pidn",
  "street_num",
  "st_name",
  "st_address",
  "address",
  "address2",
  "mailing",
  "mail_add",
  "accountno",
  "tax_id",
  "impsval",
  "acctval",
  "landval",
]);

function assertNoForbiddenKeys(obj, ctx = "root") {
  if (Array.isArray(obj)) {
    for (let i = 0; i < obj.length; i++) {
      if (obj[i] && typeof obj[i] === "object") {
        assertNoForbiddenKeys(obj[i], `${ctx}[${i}]`);
      }
    }
    return;
  }
  if (obj && typeof obj === "object") {
    for (const [k, v] of Object.entries(obj)) {
      const kl = k.toLowerCase();
      assert.equal(FORBIDDEN_PII_KEYS.has(kl), false, `Forbidden PII key "${k}" at ${ctx}`);
      if (v && typeof v === "object") {
        assertNoForbiddenKeys(v, `${ctx}.${k}`);
      }
    }
  }
}

test("WW_TREATMENT_META & WW_SUB_AREA_BOUNDS define all 7 classes and 10 sub-area views", () => {
  assert.equal(WW_TREATMENT_ORDER.length, 7);
  for (const cls of WW_TREATMENT_ORDER) {
    const meta = WW_TREATMENT_META[cls];
    assert.ok(meta, `Missing metadata for ${cls}`);
    assert.ok(meta.label && meta.fill && meta.stroke);
  }
  assert.equal(WW_SEPTIC_CLASSES.length, 4);
  for (const key of [
    "all",
    "alta",
    "moran",
    "kelly",
    "teton_village",
    "wilson",
    "south_fall_creek",
    "jackson",
    "south_park",
    "hoback",
  ]) {
    const b = WW_SUB_AREA_BOUNDS[key];
    assert.ok(b, `Missing sub-area bounds for ${key}`);
    assert.equal(b.center.length, 2);
    assert.ok(b.zoom >= 10 && b.zoom <= 16);
  }
});

test("classifyDtwRisk enforces Title 9 (<=4 ft) and WQMP (<=8 ft) thresholds", () => {
  assert.equal(classifyDtwRisk(null).level, "outside");
  assert.equal(classifyDtwRisk(undefined).level, "outside");
  assert.equal(classifyDtwRisk(2.5).level, "critical");
  assert.equal(classifyDtwRisk(4.0).level, "critical");
  assert.equal(classifyDtwRisk(4.1).level, "priority");
  assert.equal(classifyDtwRisk(8.0).level, "priority");
  assert.equal(classifyDtwRisk(12.5).level, "moderate");
  assert.equal(classifyDtwRisk(38.0).level, "deep");
});

test("matchesWastewaterFilter handles class sets, gap modes, and sub-area filters", () => {
  const septicProp = { i: 0, t: "Septic_Buried", sa: 4, g: "multi_addr_septic" };
  const vacantUnsew = { i: 1, t: "VacantLot_Undeveloped", sa: 6, g: "vacant_built_unsewered" };
  const unknownProp = { i: 2, t: "Unknown", sa: 8, g: "unknown_likely_septic" };
  const publicProp = { i: 3, t: "Public", sa: 6 };

  const septicOnly = new Set(WW_SEPTIC_CLASSES);
  assert.equal(matchesWastewaterFilter(septicProp, { classes: septicOnly, gap: "all" }), true);
  assert.equal(matchesWastewaterFilter(publicProp, { classes: septicOnly, gap: "all" }), false);

  assert.equal(matchesWastewaterFilter(vacantUnsew, { classes: septicOnly, gap: "vacant_built" }), true);
  assert.equal(matchesWastewaterFilter(septicProp, { classes: septicOnly, gap: "vacant_built" }), false);

  assert.equal(matchesWastewaterFilter(unknownProp, { classes: septicOnly, gap: "unknown_likely" }), true);
  assert.equal(matchesWastewaterFilter(septicProp, { classes: septicOnly, gap: "multi_addr" }), true);
  assert.equal(matchesWastewaterFilter(septicProp, { classes: septicOnly, gap: "outside_survey" }), false);

  assert.equal(matchesWastewaterFilter(septicProp, { classes: septicOnly, gap: "all", subAreaIdx: 4 }), true);
  assert.equal(matchesWastewaterFilter(septicProp, { classes: septicOnly, gap: "all", subAreaIdx: 6 }), false);
});

test("data/wastewater_polygons.geojson has exact 12,334 feature parity, valid geometries, and zero PII", () => {
  const doc = JSON.parse(fs.readFileSync(POLYS_PATH, "utf8"));
  assert.equal(doc.type, "FeatureCollection");
  assert.equal(doc.meta.pii_free, true);
  assert.equal(doc.features.length, 12334);
  assert.equal(doc.meta.feature_count, 12334);

  let pointCount = 0;
  let polyCount = 0;
  const classCounts = new Map();

  for (let idx = 0; idx < doc.features.length; idx++) {
    const f = doc.features[idx];
    const g = f.geometry;
    const p = f.properties;
    assert.ok(g && g.type !== "GeometryCollection", `Feature #${idx} must not be GeometryCollection`);
    if (g.type === "Point") {
      pointCount++;
      assert.equal(p.k, "point");
    } else {
      assert.ok(g.type === "Polygon" || g.type === "MultiPolygon", `Unexpected geom type ${g.type}`);
      polyCount++;
    }
    assert.equal(p.i, idx);
    assert.ok(WW_TREATMENT_ORDER.includes(p.t), `Unknown class ${p.t}`);
    assert.ok(p.y === 2015 || p.y === 2018);
    assert.ok(p.s === "east" || p.s === "west");
    assert.equal(typeof p.sa, "number");
    assert.equal(typeof p.sd, "number");
    for (const k of Object.keys(p)) {
      assert.equal(FORBIDDEN_PII_KEYS.has(k.toLowerCase()), false, `PII key ${k} in feature #${idx}`);
    }
    classCounts.set(p.t, (classCounts.get(p.t) || 0) + 1);
  }

  assert.equal(pointCount, 2097);
  assert.equal(polyCount, 10237);
  assert.equal(
    (classCounts.get("Septic_Buried") || 0) +
      (classCounts.get("Septic_Raised") || 0) +
      (classCounts.get("Multiple_Types") || 0) +
      (classCounts.get("Advanced_Treatment") || 0),
    1988
  );
  assert.equal(classCounts.get("Unknown"), 283);
  assert.equal(classCounts.get("Public"), 8604);
  assert.equal(classCounts.get("VacantLot_Undeveloped"), 1459);
});

test("data/wastewater_gap_summary.json satisfies reconciliation invariants, DTW physics, and zero PII", () => {
  const sum = JSON.parse(fs.readFileSync(SUMMARY_PATH, "utf8"));
  assert.equal(sum.pii_free, true);
  assertNoForbiddenKeys(sum, "summary");

  assert.equal(sum.inventory.total_features, 12334);
  assert.equal(sum.inventory.mapped_septic_total, 1988);
  assert.equal(sum.reconciliation.mapped_2015_2018, 1988);
  assert.ok(sum.reconciliation.estimated_countywide_low >= 3000);
  assert.ok(sum.reconciliation.estimated_countywide_high >= sum.reconciliation.estimated_countywide_low);

  // Raised leachfields sit over dramatically shallower water tables than buried systems
  assert.ok(
    sum.dtw_by_class.Septic_Raised.median_ft < 12.0,
    `Expected Raised median DTW < 12 ft, got ${sum.dtw_by_class.Septic_Raised.median_ft}`
  );
  assert.ok(
    sum.dtw_by_class.Septic_Buried.median_ft > 25.0,
    `Expected Buried median DTW > 25 ft, got ${sum.dtw_by_class.Septic_Buried.median_ft}`
  );

  // Outside gap points array parity and compact tuple shape [lon, lat, sa_idx, in_hull, has_well, dtw_ft]
  assert.equal(sum.outside_gap_points.length, sum.gaps.outside_survey.total_unsewered_improved);
  assert.ok(sum.outside_gap_points.length >= 1100);
  for (const row of sum.outside_gap_points.slice(0, 25)) {
    assert.equal(row.length, 6);
    assert.ok(row[0] < -110.0 && row[0] > -111.5);
    assert.ok(row[1] > 43.0 && row[1] < 44.3);
    assert.ok(row[3] === 0 || row[3] === 1);
    assert.ok(row[4] === 0 || row[4] === 1);
  }

  // Sub-area breakdown sums reconcile cleanly
  const sumMappedSeptic = sum.sub_area_breakdown.reduce((acc, r) => acc + r.mapped_septic, 0);
  const sumOutside = sum.sub_area_breakdown.reduce((acc, r) => acc + r.outside_unsewered, 0);
  assert.equal(sumMappedSeptic, 1988);
  assert.equal(sumOutside, sum.gaps.outside_survey.total_unsewered_improved);

  // Formatter produces clean UI scorecard structure
  const formatted = formatGapSummaryMetrics(sum);
  assert.equal(formatted.totalFeatures, 12334);
  assert.equal(formatted.mappedSeptic, 1988);
  assert.ok(formatted.cards.vacant_built.headline);
  assert.ok(formatted.cards.outside_survey.headline);
  assert.ok(formatted.cards.unknown_likely.headline);
  assert.ok(formatted.cards.multi_addr.headline);
  assert.equal(formatted.subAreaRows.length, 9);
});
