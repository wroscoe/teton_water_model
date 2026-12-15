import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  TT_CATEGORY_ORDER,
  TT_CATEGORY_META,
  filterTargets,
  formatTargetPrimaryMetric,
  formatTargetSecondaryMetric,
  buildTestingTargetsSummary,
} from "../static/testing_targets_map.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DATA_PATH = path.join(ROOT, "data", "testing_targets_map.json");
const STATIC_DIR = path.join(ROOT, "static");

const FORBIDDEN_PII_KEYS = new Set([
  "firstname",
  "lastname",
  "company",
  "createdby",
  "facilityname",
  "owner",
  "owner_name",
  "first_name",
  "last_name",
  "email",
  "street_num",
  "st_address",
  "pidn",
]);

function assertNoPiiKeys(obj, pathStr = "$") {
  if (Array.isArray(obj)) {
    obj.forEach((v, i) => assertNoPiiKeys(v, `${pathStr}[${i}]`));
    return;
  }
  if (obj && typeof obj === "object") {
    for (const [k, v] of Object.entries(obj)) {
      assert.equal(
        FORBIDDEN_PII_KEYS.has(k.toLowerCase()),
        false,
        `Forbidden PII key "${k}" at ${pathStr}.${k}`
      );
      assertNoPiiKeys(v, `${pathStr}.${k}`);
    }
  }
}

test("data/testing_targets_map.json has 70 ranked targets (10+20+20+20), valid Teton County 1 km squares, and zero PII", () => {
  const raw = fs.readFileSync(DATA_PATH, "utf8");
  assert.ok(raw.length < 80 * 1024, `testing_targets_map.json raw size ${raw.length} >= 80 KB`);
  // Strict zero email & zero street-number pattern in road_corridor
  assert.equal(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i.test(raw), false, "Email pattern found in testing_targets_map.json");

  const doc = JSON.parse(raw);
  assertNoPiiKeys(doc);

  assert.equal(doc.version, 1);
  assert.ok(doc.privacy_guarantee && doc.privacy_guarantee.length > 20);
  assert.equal(Array.isArray(doc.overlay_bounds), true);
  assert.equal(doc.overlay_bounds.length, 2);
  assert.deepEqual(Object.keys(doc.overlays).sort(), ["head_flow", "nitrate", "pfas"]);

  assert.equal(Array.isArray(doc.targets), true);
  assert.equal(doc.targets.length, 70);

  const byCat = { west_bank_pfas: 0, pfas: 0, nitrate: 0, head_flow: 0 };
  const uids = new Set();

  for (const t of doc.targets) {
    assert.ok(t.uid && !uids.has(t.uid), `Duplicate or missing uid: ${t.uid}`);
    uids.add(t.uid);
    assert.ok(byCat[t.category] !== undefined, `Unknown category: ${t.category}`);
    byCat[t.category] += 1;

    assert.ok(t.lat >= 43.2 && t.lat <= 43.8, `lat out of Teton County bounds: ${t.lat}`);
    assert.ok(t.lon >= -111.1 && t.lon <= -110.4, `lon out of Teton County bounds: ${t.lon}`);
    assert.equal(Array.isArray(t.square_poly), true);
    assert.equal(t.square_poly.length, 4, `square_poly must have 4 corners for ${t.uid}`);
    for (const corner of t.square_poly) {
      assert.equal(corner.length, 2);
      assert.ok(corner[0] >= 43.2 && corner[0] <= 43.8, `corner lat out of bounds: ${corner}`);
      assert.ok(corner[1] >= -111.1 && corner[1] <= -110.4, `corner lon out of bounds: ${corner}`);
    }

    assert.ok(typeof t.why_test === "string" && t.why_test.length > 40, `why_test too short for ${t.uid}`);
    assert.equal(/^\d+\s+/.test(t.road_corridor), false, `Street number leaked in road_corridor: ${t.road_corridor}`);
    assert.ok(Array.isArray(t.sample_permit_ids) && t.sample_permit_ids.length <= 3);
    assert.ok(Array.isArray(t.also_in));
  }

  assert.deepEqual(byCat, { west_bank_pfas: 10, pfas: 20, nitrate: 20, head_flow: 20 });
});

test("pure helpers in testing_targets_map.js filter, format metrics, and summarize cleanly", () => {
  const doc = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));

  assert.deepEqual(TT_CATEGORY_ORDER, ["all", "west_bank_pfas", "pfas", "nitrate", "head_flow"]);
  for (const cid of TT_CATEGORY_ORDER) {
    assert.ok(TT_CATEGORY_META[cid]?.label);
  }

  const allTargets = filterTargets(doc.targets, "all");
  assert.equal(allTargets.length, 70);
  assert.equal(allTargets[0].category, "west_bank_pfas");
  assert.equal(allTargets[0].rank, 1);

  const wb = filterTargets(doc.targets, "west_bank_pfas");
  assert.equal(wb.length, 10);
  assert.ok(formatTargetPrimaryMetric(wb[0]).startsWith("WB VOI "));
  assert.ok(formatTargetSecondaryMetric(wb[0]).includes("ppt"));

  const pfas = filterTargets(doc.targets, "pfas");
  assert.equal(pfas.length, 20);
  assert.ok(formatTargetPrimaryMetric(pfas[0]).startsWith("P(>=4 ppt) "));
  assert.ok(formatTargetSecondaryMetric(pfas[0]).includes("ppt"));

  const no3 = filterTargets(doc.targets, "nitrate");
  assert.equal(no3.length, 20);
  assert.ok(formatTargetPrimaryMetric(no3[0]).startsWith("P(>=2 mg/L) "));
  assert.ok(formatTargetSecondaryMetric(no3[0]).includes("mg/L"));

  const hf = filterTargets(doc.targets, "head_flow");
  assert.equal(hf.length, 20);
  assert.ok(formatTargetPrimaryMetric(hf[0]).startsWith("WT Spread "));
  assert.ok(formatTargetSecondaryMetric(hf[0]).includes("Dir SD "));

  const summary = buildTestingTargetsSummary(doc, "nitrate");
  assert.equal(summary.activeCategory, "nitrate");
  assert.equal(summary.visibleCount, 20);
  assert.equal(summary.counts.all, 70);
  assert.equal(summary.counts.west_bank_pfas, 10);
  assert.ok(summary.visibleWellsSum > 0);
  assert.equal(summary.topTarget.uid, no3[0].uid);
});

test("zero-emoji invariant across static/lightbox.js and static/testing_targets_map.js", () => {
  const emojiRe = /\p{Extended_Pictographic}/u;
  for (const fname of ["lightbox.js", "testing_targets_map.js"]) {
    const src = fs.readFileSync(path.join(STATIC_DIR, fname), "utf8");
    assert.equal(emojiRe.test(src), false, `Unexpected emoji found in static/${fname}`);
  }
});
