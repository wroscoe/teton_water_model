import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { createFlowField } from "../static/flow_model.js";
import { createFlowField3D } from "../static/flow_model_3d.js";
import {
  CAPTURE_DEPTH_PRESETS,
  CAPTURE_TIERS,
  createCaptureZoneAnalysis,
  evaluateUpgradientSources,
} from "../static/capture_zone.js";
import {
  AMMONIA_HAZARD_BAND_TIERS,
  HAZARD_BAND_TIERS,
  compositeHazardBands,
  parseTier1Buffer,
} from "../static/valley_plumes.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, "..", "data");

function loadArrayBuffer(filePath) {
  const buf = fs.readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

test("createCaptureZoneAnalysis computes valid 1/5/15-yr upgradient zones on real MODFLOW 6 fields", () => {
  const meta = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "flow_field_meta.json"), "utf8"));
  const ff = createFlowField(meta, loadArrayBuffer(path.join(DATA_DIR, "flow_field.bin")));
  const ff3d = createFlowField3D(loadArrayBuffer(path.join(DATA_DIR, "flow_field_3d.bin")));
  const sources = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "verified_sources.geojson"), "utf8"));

  // Wilson (Fish Creek Rd) domestic well (95 ft)
  const wilson = createCaptureZoneAnalysis({
    flowField: ff,
    flowField3d: ff3d,
    lon: -110.8695,
    lat: 43.4855,
    depthKey: "mid",
  });
  assert.equal(wilson.valid, true);
  assert.ok(wilson.speedFtDay > 1, `expected realistic flow speed, got ${wilson.speedFtDay}`);
  assert.ok(wilson.zone1YrAcres > 0 && wilson.zone5YrAcres >= wilson.zone1YrAcres);
  assert.ok(wilson.zone15YrAcres >= wilson.zone5YrAcres);
  assert.ok(wilson.flowlines.length >= 10);

  // Target point itself must classify into Tier 1 (1-year zone)
  const selfHit = wilson.classifyPoint(-110.8695, 43.4855);
  assert.equal(selfHit.inZone, true);
  assert.equal(selfHit.tier, 1);

  // Upgradient source scanner runs cleanly and finds verified sites upgradient of Wilson
  const upWilson = evaluateUpgradientSources(wilson, sources);
  assert.ok(Array.isArray(upWilson.activeSources));
  assert.ok(upWilson.counts.total >= 1, `expected >=1 upgradient site above Wilson, got ${upWilson.counts.total}`);

  // Hoback bench fallback (2D vxMDay/vyMDay when 95ft is vadose) must have non-zero speed & reach
  const hoback = createCaptureZoneAnalysis({
    flowField: ff,
    flowField3d: ff3d,
    lon: -110.7332,
    lat: 43.3265,
    depthKey: "mid",
  });
  assert.equal(hoback.valid, true);
  assert.ok(hoback.speedFtDay > 0.1, `expected non-zero Hoback speed, got ${hoback.speedFtDay}`);
  assert.ok(hoback.reach5YrMi > 0.05, `expected non-zero Hoback 5-yr reach, got ${hoback.reach5YrMi}`);

  // Deep 320 ft capture zone should have smaller reach than 95 ft mid zone at same point
  const wilsonDeep = createCaptureZoneAnalysis({
    flowField: ff,
    flowField3d: ff3d,
    lon: -110.8695,
    lat: 43.4855,
    depthKey: "deep",
  });
  assert.equal(wilsonDeep.valid, true);
  assert.ok(wilsonDeep.reach5YrMi <= wilson.reach5YrMi + 0.5);

  // Out-of-aquifer mountain point fails gracefully
  const mountain = createCaptureZoneAnalysis({
    flowField: ff,
    flowField3d: ff3d,
    lon: -110.99,
    lat: 43.75,
    depthKey: "mid",
  });
  assert.equal(mountain.valid, false);
  assert.equal(CAPTURE_TIERS.length, 3);
  assert.ok(CAPTURE_DEPTH_PRESETS.shallow && CAPTURE_DEPTH_PRESETS.mid && CAPTURE_DEPTH_PRESETS.deep);
});

test("compositeHazardBands supports distinct warm Nitrate vs cool teal Ammonia hazard palettes", () => {
  const tier1 = parseTier1Buffer(loadArrayBuffer(path.join(DATA_DIR, "valley_plumes_2026_init.bin")));
  const nitrateMeta = tier1.contamMeta.find((m) => m.id === "nitrate");
  const ammoniaMeta = tier1.contamMeta.find((m) => m.id === "ammonia");
  assert.ok(nitrateMeta && ammoniaMeta);
  assert.equal(HAZARD_BAND_TIERS.length, 4);
  assert.equal(AMMONIA_HAZARD_BAND_TIERS.length, 4);
  assert.notEqual(HAZARD_BAND_TIERS[2].color, AMMONIA_HAZARD_BAND_TIERS[2].color);

  const nx = 4;
  const ny = 1;
  const nVer = new Uint8Array([0, nitrateMeta.tables.qMcl + 5, 0, nitrateMeta.tables.qAdv + 2]);
  const aVer = new Uint8Array([0, 0, ammoniaMeta.tables.q3Mcl + 5, ammoniaMeta.tables.q3Mcl + 5]);
  const outImg32 = new Uint32Array(4);
  const outTierGrid = new Uint8Array(4);
  const outAltTierGrid = new Uint8Array(4);

  compositeHazardBands({
    nx,
    ny,
    planes: [
      { verBuf: nVer, totBuf: nVer, tables: nitrateMeta.tables, useAltPalette: false },
      { verBuf: aVer, totBuf: aVer, tables: ammoniaMeta.tables, useAltPalette: true },
    ],
    isHolistic: false,
    outImg32,
    outTierGrid,
    outAltTierGrid,
  });

  // Pixel 0: empty
  assert.equal(outImg32[0], 0);
  // Pixel 1: Nitrate > MCL -> warm crimson in outTierGrid, 0 in outAltTierGrid
  assert.equal(outTierGrid[1], 3);
  assert.equal(outAltTierGrid[1], 0);
  assert.equal(outImg32[1], nitrateMeta.tables.lutHazardSolid[nVer[1]]);
  // Pixel 2: Ammonia Severe Core -> cool dark teal in outAltTierGrid, 0 in outTierGrid
  assert.equal(outTierGrid[2], 0);
  assert.equal(outAltTierGrid[2], 4);
  assert.equal(outImg32[2], ammoniaMeta.tables.lutHazardAltSolid[aVer[2]]);
  assert.notEqual(outImg32[1], outImg32[2]);
  // Pixel 3: Overlap where Ammonia Tier 4 beats Nitrate Tier 2 -> Ammonia wins in outAltTierGrid
  assert.equal(outTierGrid[3], 0);
  assert.equal(outAltTierGrid[3], 4);
  assert.equal(outImg32[3], ammoniaMeta.tables.lutHazardAltSolid[aVer[3]]);
});
