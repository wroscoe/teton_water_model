import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { createFlowField } from "../static/flow_model.js";
import { createFlowField3D } from "../static/flow_model_3d.js";
import { createCaptureZoneAnalysis, evaluateUpgradientSources } from "../static/capture_zone.js";
import { parseTier1Buffer, sampleTier1Summary } from "../static/valley_plumes.js";
import {
  FACILITY_HYDRO_DEFAULTS,
  classifyWastewaterSource,
  computeSepticVadoseDelivery,
  evaluateCaptureWaterQuality,
  scoreConstituentLikelihoods,
} from "../static/capture_water_quality.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const DATA_DIR = path.join(ROOT_DIR, "data");

function loadArrayBuffer(filePath) {
  const buf = fs.readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

const meta = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "flow_field_meta.json"), "utf8"));
const ff = createFlowField(meta, loadArrayBuffer(path.join(DATA_DIR, "flow_field.bin")));
const ff3d = createFlowField3D(loadArrayBuffer(path.join(DATA_DIR, "flow_field_3d.bin")));
const septicGeojson = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "septic_systems.geojson"), "utf8"));
const gapSummary = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "wastewater_gap_summary.json"), "utf8"));
const verifiedSources = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "verified_sources.geojson"), "utf8"));
const wqStations = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "wq_stations.geojson"), "utf8"));
const tier1 = parseTier1Buffer(loadArrayBuffer(path.join(DATA_DIR, "valley_plumes_2026_init.bin")));

function runAt(lon, lat, depthKey = "mid") {
  const analysis = createCaptureZoneAnalysis({
    flowField: ff,
    flowField3d: ff3d,
    lon,
    lat,
    depthKey,
  });
  const upgradient = evaluateUpgradientSources(analysis, verifiedSources);
  const vplSummary = sampleTier1Summary(tier1, lat, lon, { depthKey });
  const wq = evaluateCaptureWaterQuality({
    analysis,
    flowField: ff,
    flowField3d: ff3d,
    septicGeojson,
    wastewaterGapSummary: gapSummary,
    verifiedSourcesGeojson: verifiedSources,
    upgradientSources: upgradient,
    wqStationsGeojson: wqStations,
    vplSummary,
    depthKey,
  });
  return { analysis, upgradient, vplSummary, wq };
}

test("1. Wilson (95 ft): advection-path weightGrid & calibrated valley-gravel wastewater share", () => {
  const { analysis, upgradient, wq } = runAt(-110.8695, 43.4855, "mid");
  assert.equal(analysis.valid, true);
  assert.ok(analysis.weightGrid instanceof Float32Array);
  assert.ok(analysis.cellAreaM2 > 5000);
  assert.ok(analysis.meanAdvLengthM > 5000);
  assert.ok(analysis.riverAttenPct >= 0 && analysis.riverAttenPct <= 100);
  assert.ok(analysis.weightAt(-110.8695, 43.4855) > 0);

  // Integral of w_ij * dA should approximately equal attenuated mean advection path length
  let integral = 0;
  for (let i = 0; i < analysis.weightGrid.length; i++) {
    integral += analysis.weightGrid[i] * analysis.cellAreaM2;
  }
  const expectedIntegral = analysis.meanAdvLengthM * (1 - analysis.riverAttenPct / 100);
  assert.ok(
    Math.abs(integral - expectedIntegral) / Math.max(1, expectedIntegral) < 0.05,
    `integral ${integral} should closely match attenuated mean path ${expectedIntegral}`
  );

  // Enriched upgradient sources carry non-PII fields & weights
  assert.ok(upgradient.activeSources.length >= 3);
  for (const s of upgradient.activeSources) {
    assert.ok("sourceType" in s && "loadTier" in s && "weight" in s);
  }

  assert.equal(wq.valid, true);
  assert.equal(wq.dilution.regimeId, "high");
  assert.ok(wq.septicCounts.permitted > 200);
  assert.ok(wq.sanitaryFacilities.length >= 2);
  assert.ok(wq.pctTotal[0] <= wq.pctTotal[1] && wq.pctTotal[1] <= wq.pctTotal[2]);
  assert.ok(wq.pctTotal[1] >= 1.5 && wq.pctTotal[1] <= 10.0, `unexpected Wilson pctTotal mid: ${wq.pctTotal[1]}`);
  assert.equal(wq.constituents.length, 7);
});

test("2. Hoback bench (95 ft): low-flow bench elevated septic/commercial load, vadose lag & soil bacterial filtration", () => {
  const { wq, vplSummary } = runAt(-110.7295, 43.3245, "mid");
  assert.equal(wq.valid, true);
  assert.equal(wq.dilution.regimeId, "low");
  assert.ok(wq.septicCounts.total >= 20);
  assert.ok(wq.pctTotal[1] >= 2.0, `expected elevated Hoback wastewater share, got ${wq.pctTotal[1]}`);
  assert.ok(wq.vadose.avgVadoseLagYr >= 0.5, `expected Hoback vadose lag >= 0.5 yr, got ${wq.vadose.avgVadoseLagYr}`);
  assert.ok(vplSummary.nitrateWS >= 2.0);
  const byId = Object.fromEntries(wq.constituents.map((c) => [c.id, c]));
  assert.equal(byId.nitrate.tier, "likely");
  assert.equal(byId.coliform.tier, "low");
  assert.match(byId.coliform.reason, /unsaturated soil filters bacteria/i);
});

test("3. JAC Airport PFAS corridor: VPL1 PFAS flagged Likely while wastewater share stays minimal", () => {
  const { wq, vplSummary } = runAt(-110.739, 43.6, "mid");
  assert.equal(wq.valid, true);
  assert.ok(vplSummary.ready && vplSummary.pfas >= 4.0, `expected JAC PFAS >= 4 ppt, got ${vplSummary.pfas}`);
  assert.ok(wq.pctTotal[1] < 1.0, `expected minimal wastewater share near JAC, got ${wq.pctTotal[1]}`);
  const byId = Object.fromEntries(wq.constituents.map((c) => [c.id, c]));
  assert.equal(byId.pfas.tier, "likely");
});

test("4. Game Creek hillside (95 ft): low-flow margin with outside-2018 gap points & minerals flagged", () => {
  const { wq } = runAt(-110.742, 43.3955, "mid");
  assert.equal(wq.valid, true);
  assert.equal(wq.dilution.regimeId, "low");
  assert.ok(wq.septicCounts.outsideGap >= 1, `expected outside_gap unsewered parcels, got ${wq.septicCounts.outsideGap}`);
  assert.ok(wq.pctTotal[1] < 2.0);
  const byId = Object.fromEntries(wq.constituents.map((c) => [c.id, c]));
  assert.equal(byId.minerals.tier, "likely");
});

test("5. Depth monotonicity (shallow > mid > deep for domestic septics) & deep-screen normalization", () => {
  const s25 = runAt(-110.8695, 43.4855, "shallow").wq;
  const s95 = runAt(-110.8695, 43.4855, "mid").wq;
  const s320 = runAt(-110.8695, 43.4855, "deep").wq;

  assert.ok(
    s25.pctSeptic[1] > s95.pctSeptic[1] && s95.pctSeptic[1] > s320.pctSeptic[1],
    `expected shallow (${s25.pctSeptic[1]}) > mid (${s95.pctSeptic[1]}) > deep (${s320.pctSeptic[1]})`
  );

  // Synthetic check for deep-screen (APWSD screenM=28 m) normalization vs shallow gallery
  const synthAnalysis = {
    valid: true,
    lon: -110.85,
    lat: 43.52,
    depthKey: "mid",
    waterTableDepthFt: 15,
    speedFtDay: 10,
    geolClass: 2,
    isMountainFlank: false,
    losingRiverOriginPct: 0,
    meanAdvLengthM: 4000,
    riverAttenPct: 0,
    classifyPoint: () => ({ inZone: true, tier: 2, travelDays: 600, travelYears: 1.6, distanceMi: 1.0 }),
    weightAt: () => 5e-4,
  };
  const apwsdFc = {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        geometry: { type: "Point", coordinates: [-110.85, 43.53] },
        properties: { id: "uic_15-370", name: "APWSD", source_type: "uic_5d", subtype: "5D", status: "Authorized" },
      },
    ],
  };
  const apShallow = evaluateCaptureWaterQuality({ analysis: synthAnalysis, verifiedSourcesGeojson: apwsdFc, depthKey: "shallow" });
  const apMid = evaluateCaptureWaterQuality({ analysis: synthAnalysis, verifiedSourcesGeojson: apwsdFc, depthKey: "mid" });
  const apDeep = evaluateCaptureWaterQuality({ analysis: synthAnalysis, verifiedSourcesGeojson: apwsdFc, depthKey: "deep" });
  assert.ok(apMid.pctUic[1] > apShallow.pctUic[1], "APWSD deep 5D well should couple more strongly at 95 ft than 25 ft");
  assert.ok(apMid.pctUic[1] > apDeep.pctUic[1], "APWSD ~100 ft 5D screen should couple more strongly at 95 ft than 320 ft");
  assert.equal(FACILITY_HYDRO_DEFAULTS["uic_15-370"].screenM, 28);
});

test("6. 5A/5K industrial drains & terminated/resolved/non-sewage facilities contribute strictly 0% sewage", () => {
  assert.equal(classifyWastewaterSource({ id: "uic_5C4", source_type: "uic_5a", subtype: "5A", status: "Terminated" }), "industrial_drain_5ak");
  assert.equal(classifyWastewaterSource({ id: "uic_5C3", source_type: "uic_5k", subtype: "5K", status: "Authorized" }), "industrial_drain_5ak");
  assert.equal(classifyWastewaterSource({ id: "uic_13-136", source_type: "uic_5f", subtype: "5F", status: "Resolved (Connected to Public Sewer 2025–2026)" }), "excluded");
  assert.equal(classifyWastewaterSource({ id: "uic_UIC 99-215", source_type: "uic_5d", subtype: "5D", status: "Terminated" }), "excluded");
  assert.equal(classifyWastewaterSource({ id: "uic_5E3-98-1_gros_ventre_campgrnd", source_type: "uic_5f", subtype: "5F", status: "Expired" }), "excluded");
  assert.equal(classifyWastewaterSource({ id: "toj_pre1978_sewer", source_type: "wwtp", status: "Resolved" }), "excluded");
  assert.equal(classifyWastewaterSource({ id: "wypdes_WY0000019", source_type: "wypdes_outfall", category: "wypdes", status: "In Effect" }), "excluded");
  assert.equal(classifyWastewaterSource({ id: "wypdes_WY0096440", source_type: "wypdes_outfall", category: "wypdes", status: "In Effect" }), "excluded");
  assert.equal(classifyWastewaterSource({ id: "wypdes_WY0021458", source_type: "wypdes_outfall", category: "wwtp", status: "In Effect" }), "wwtp_seepage");

  const synthAnalysis = {
    valid: true,
    lon: -110.76,
    lat: 43.47,
    depthKey: "mid",
    waterTableDepthFt: 25,
    speedFtDay: 8,
    geolClass: 2,
    isMountainFlank: false,
    losingRiverOriginPct: 0,
    meanAdvLengthM: 2500,
    riverAttenPct: 0,
    classifyPoint: () => ({ inZone: true, tier: 1, travelDays: 90, travelYears: 0.25, distanceMi: 0.3 }),
    weightAt: () => 2e-3,
  };
  const zeroFlowFc = {
    type: "FeatureCollection",
    features: [
      { type: "Feature", geometry: { type: "Point", coordinates: [-110.76, 43.475] }, properties: { id: "uic_5C4", source_type: "uic_5a", subtype: "5A", status: "Authorized" } },
      { type: "Feature", geometry: { type: "Point", coordinates: [-110.76, 43.476] }, properties: { id: "uic_13-136", source_type: "uic_5f", subtype: "5F", status: "Resolved (Connected to Public Sewer)" } },
      { type: "Feature", geometry: { type: "Point", coordinates: [-110.76, 43.477] }, properties: { id: "wypdes_WY0000019", source_type: "wypdes_outfall", category: "wypdes", status: "In Effect" } },
      { type: "Feature", geometry: { type: "Point", coordinates: [-110.76, 43.478] }, properties: { id: "toj_pre1978_sewer", source_type: "wwtp", status: "Resolved" } },
    ],
  };
  const res = evaluateCaptureWaterQuality({ analysis: synthAnalysis, verifiedSourcesGeojson: zeroFlowFc, depthKey: "mid" });
  assert.deepEqual(res.pctUic, [0, 0, 0]);
  assert.deepEqual(res.pctTotal, [0, 0, 0]);
  assert.equal(res.sanitaryFacilities.length, 0);
  assert.equal(res.industrialDrains5ak.length, 1);
  const voc = res.constituents.find((c) => c.id === "vocs");
  assert.equal(voc.tier, "possible");
});

test("7. VPL1 never-contradict override, zero PII in outputs, and zero emojis in modules", () => {
  const scored = scoreConstituentLikelihoods({
    estNo3: [0.14, 0.14, 0.14],
    pctTotal: [0, 0, 0],
    septicCounts: { total: 0, tier1: 0, tier2: 0, tier3: 0 },
    vplSummary: { ready: true, active: true, nitrateDepth: 4.2, nitrateWS: 4.8, pfas: 0, ammonia: 0, ecoli: 0, pesticides: 0 },
  });
  const no3 = scored.find((c) => c.id === "nitrate");
  assert.equal(no3.tier, "likely");

  // Zero PII keys serialized anywhere in evaluateCaptureWaterQuality output
  const { wq } = runAt(-110.8695, 43.4855, "mid");
  const jsonText = JSON.stringify(wq);
  for (const forbidden of ["pidn", "FirstName", "LastName", "CreatedBy", "FacilityName", "@gmail", "@yahoo"]) {
    assert.ok(!jsonText.includes(forbidden), `PII token "${forbidden}" leaked into capture water quality output`);
  }

  // Zero emojis in new/modified capture modules
  const emojiRe = /\p{Extended_Pictographic}/u;
  for (const rel of ["static/capture_water_quality.js", "static/capture_zone.js"]) {
    const src = fs.readFileSync(path.join(ROOT_DIR, rel), "utf8");
    assert.ok(!emojiRe.test(src), `Emoji found in ${rel}`);
  }
});

test("8. Steep glacial-till hillside (East GV Butte N): strong slope bypass, multi-year lag, low coliform & lower % Septic than flat gravel", () => {
  const { wq: hill } = runAt(-110.7420, 43.5350, "mid");
  const { wq: flat } = runAt(-110.8695, 43.4855, "mid");
  assert.equal(hill.valid, true);
  assert.ok(hill.vadose.deliveryPct < 70, `expected hillside deliveryPct < 70, got ${hill.vadose.deliveryPct}`);
  assert.ok(hill.vadose.divertPct >= 30, `expected hillside divertPct >= 30, got ${hill.vadose.divertPct}`);
  assert.ok(hill.vadose.avgVadoseLagYr >= 5, `expected hillside avgVadoseLagYr >= 5, got ${hill.vadose.avgVadoseLagYr}`);
  const byId = Object.fromEntries(hill.constituents.map((c) => [c.id, c]));
  assert.equal(byId.coliform.tier, "low");
  assert.ok(
    hill.vadose.deliveryPct < flat.vadose.deliveryPct,
    `expected hillside delivery (${hill.vadose.deliveryPct}%) below flat gravel (${flat.vadose.deliveryPct}%)`
  );

  // Controlled comparison: identical septic flux on steep till vs flat gravel yields strictly lower % Septic
  const makeFlowMock = (dtwFt, geolClass, slopeFtPerDegLon) => ({
    _sampleFast(lon, _lat, out6) {
      out6[0] = 0;
      out6[1] = -1;
      out6[2] = 6200 + (lon + 110.75) * slopeFtPerDegLon;
      out6[3] = dtwFt;
      out6[4] = geolClass;
      out6[5] = 1.0;
      return true;
    },
  });
  const synthAnalysis = {
    valid: true,
    lon: -110.75,
    lat: 43.53,
    depthKey: "mid",
    waterTableDepthFt: 120,
    speedFtDay: 4,
    geolClass: 4,
    isMountainFlank: true,
    losingRiverOriginPct: 0,
    meanAdvLengthM: 2000,
    riverAttenPct: 0,
    classifyPoint: () => ({ inZone: true, tier: 1, travelDays: 120, travelYears: 0.33, distanceMi: 0.2 }),
    weightAt: () => 2e-3,
  };
  const synthSeptics = {
    type: "FeatureCollection",
    features: Array.from({ length: 12 }, (_, i) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: [-110.75 + i * 0.0002, 43.535] },
      properties: { id: `s_${i}`, septic: true, treatment: "Septic_Buried" },
    })),
  };
  // ~0.25 slope at lat 43.53 (~264,700 ft/deg lon => 66,000 ft/deg)
  const tillWq = evaluateCaptureWaterQuality({
    analysis: synthAnalysis,
    flowField: makeFlowMock(120, 4, 66000),
    septicGeojson: synthSeptics,
    depthKey: "mid",
  });
  const flatWq = evaluateCaptureWaterQuality({
    analysis: synthAnalysis,
    flowField: makeFlowMock(12, 2, 0),
    septicGeojson: synthSeptics,
    depthKey: "mid",
  });
  assert.ok(
    tillWq.pctSeptic[1] < flatWq.pctSeptic[1],
    `expected steep till % Septic (${tillWq.pctSeptic[1]}) < flat gravel % Septic (${flatWq.pctSeptic[1]})`
  );
  assert.ok(tillWq.vadose.deliveryPct < 70 && flatWq.vadose.deliveryPct > 99);

  // Direct helper unit check
  const tillVd = computeSepticVadoseDelivery({
    fallbackDtwFt: 120,
    fallbackGeolClass: 4,
    fallbackSlope: 0.28,
  });
  const flatVd = computeSepticVadoseDelivery({
    fallbackDtwFt: 12,
    fallbackGeolClass: 2,
    fallbackSlope: 0.01,
  });
  assert.ok(tillVd.fPerc[1] < 0.7 && flatVd.fPerc[1] > 0.98);
  assert.ok(tillVd.tVadYr >= 3.5);
});

test("9. Fractured-bedrock bacterial bypass (Astoria Bedrock) vs deep unfractured porous bench (Hoback / South Park)", () => {
  const { wq: bedrock } = runAt(-110.7441, 43.3012, "mid");
  const { wq: hoback } = runAt(-110.7295, 43.3245, "mid");
  const { wq: southParkBench } = runAt(-110.77593, 43.42017, "mid");

  assert.equal(bedrock.valid, true);
  assert.ok(bedrock.vadose.bedrockT1Count >= 1, `expected bedrockT1Count >= 1 at Astoria Bedrock, got ${bedrock.vadose.bedrockT1Count}`);
  const bedColi = bedrock.constituents.find((c) => c.id === "coliform");
  const hobColi = hoback.constituents.find((c) => c.id === "coliform");
  const spColi = southParkBench.constituents.find((c) => c.id === "coliform");
  assert.equal(bedColi.tier, "likely");
  assert.equal(hobColi.tier, "low");
  assert.equal(spColi.tier, "low");
});

test("10. ET solute conservation invariant (pctConservative >= pctTotal across Low/Mid/High) & zero PII in vadose outputs", () => {
  const sites = [
    [-110.8695, 43.4855],
    [-110.7295, 43.3245],
    [-110.7420, 43.5350],
    [-110.7441, 43.3012],
    [-110.7420, 43.3955],
  ];
  for (const [lon, lat] of sites) {
    const { wq } = runAt(lon, lat, "mid");
    assert.equal(wq.valid, true);
    assert.ok(Array.isArray(wq.pctConservative) && wq.pctConservative.length === 3);
    assert.deepEqual(wq.dilution.pctConservative, wq.pctConservative);
    for (let b = 0; b < 3; b++) {
      assert.ok(
        wq.pctConservative[b] >= wq.pctTotal[b] - 1e-12,
        `ET solute conservation violated at (${lon},${lat}) bound ${b}: pctConservative=${wq.pctConservative[b]} < pctTotal=${wq.pctTotal[b]}`
      );
    }
    const jsonText = JSON.stringify(wq);
    for (const forbidden of ["pidn", "FirstName", "LastName", "CreatedBy", "FacilityName", "@gmail", "@yahoo"]) {
      assert.ok(!jsonText.includes(forbidden), `PII token "${forbidden}" leaked at (${lon},${lat})`);
    }
  }
});

test("11. Foothill-contact source-Darcy normalization (no valley-plume un-dilution) & strict Low<=Mid<=High monotonicity", () => {
  // P120991.0W sits on low-K glacial-till margin (N Fish Creek Rd) adjacent to high-K valley gravel;
  // its UIC share must stay strictly below the valley-gravel plume right below TVWSD (Jensen Canyon Rd)
  // at the matching horizon (was 55.7% with High < Mid inversion before fix).
  const { wq: marginShallow } = runAt(-110.87423, 43.50708, "shallow");
  const { wq: valleyShallow } = runAt(-110.83094, 43.58013, "shallow");
  const { wq: marginMid } = runAt(-110.87422, 43.51432, "mid");
  const { wq: valleyMid } = runAt(-110.83094, 43.58013, "mid");
  const { wq: mathesonMargin } = runAt(-110.81085, 43.41998, "shallow");

  assert.equal(marginShallow.valid, true);
  assert.ok(
    marginShallow.pctUic[1] < valleyShallow.pctUic[1] && marginMid.pctUic[1] < valleyMid.pctUic[1],
    `expected foothill margin UIC% < valley TVWSD plume, got shallow ${marginShallow.pctUic[1].toFixed(2)}% vs ${valleyShallow.pctUic[1].toFixed(2)}%, mid ${marginMid.pctUic[1].toFixed(2)}% vs ${valleyMid.pctUic[1].toFixed(2)}%`
  );
  assert.ok(
    marginMid.pctTotal[1] < 15 && marginShallow.pctTotal[1] < 25,
    `expected corrected margin pctTotal well below old 45-56% artifact, got mid=${marginMid.pctTotal[1].toFixed(2)}%, shallow=${marginShallow.pctTotal[1].toFixed(2)}%`
  );

  for (const wq of [marginShallow, valleyShallow, marginMid, valleyMid, mathesonMargin]) {
    for (const key of ["pctTotal", "pctSeptic", "pctUic", "pctConservative", "estNo3"]) {
      const a = wq[key];
      assert.ok(
        a[0] <= a[1] + 1e-12 && a[1] <= a[2] + 1e-12,
        `non-monotonic ${key} bounds: [${a.map((v) => v.toFixed(4)).join(", ")}]`
      );
    }
  }
});
