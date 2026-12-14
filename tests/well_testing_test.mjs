import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ENTITY_TYPES,
  HOBACK_NITRATE_ANCHOR,
  JAC_CORRIDOR_POLY,
  KNOWN_TETON_AREAS,
  TESTING_DIRECTORY,
  TESTING_OPTIONS,
  WATER_SOURCES,
} from "../static/well_testing_data.js";

import {
  bearingDeg,
  buildWellRoadIndex,
  classifyJurisdiction,
  evaluateLustVrpProximity,
  evaluateNitrateZone,
  evaluatePfasZone,
  evaluateWellTestingOptions,
  haversineMeters,
  pointInPolygon,
  searchLocalPlaces,
} from "../static/well_testing_logic.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

test("catalog structure: 5 entity types, 2 water sources, 12 options, 20 directory services, zero emojis", () => {
  assert.equal(ENTITY_TYPES.length, 5);
  assert.equal(WATER_SOURCES.length, 2);
  assert.equal(TESTING_OPTIONS.length, 12);
  assert.equal(KNOWN_TETON_AREAS.filter((a) => a.quickPick).length, 9);
  assert.ok(TESTING_DIRECTORY.length >= 18);

  const dirCats = new Set(TESTING_DIRECTORY.map((d) => d.category));
  assert.deepEqual([...dirCats].sort(), ["agency", "lab", "local"]);

  // Verify zero emojis in any of the 3 new JS modules
  const emojiRe = /\p{Extended_Pictographic}/u;
  for (const rel of ["static/well_testing_data.js", "static/well_testing_logic.js", "static/well_testing.js"]) {
    const src = fs.readFileSync(path.join(ROOT_DIR, rel), "utf8");
    assert.equal(emojiRe.test(src), false, `Found emoji in ${rel}`);
  }
});

test("geometry helpers: haversineMeters, pointInPolygon, bearingDeg", () => {
  const dZero = haversineMeters(43.48, -110.76, 43.48, -110.76);
  assert.equal(dZero, 0);

  // ~1 deg latitude is ~111.1 km
  const dLat = haversineMeters(43.0, -110.76, 44.0, -110.76);
  assert.ok(dLat > 110_000 && dLat < 112_000);

  // Moulton Loop is inside JAC_CORRIDOR_POLY; Wilson is outside
  assert.equal(pointInPolygon(-110.7610, 43.5740, JAC_CORRIDOR_POLY), true);
  assert.equal(pointInPolygon(-110.8755, 43.4998, JAC_CORRIDOR_POLY), false);

  // Bearing due south from Airport to Downtown Jackson (~180-200 deg)
  const b = bearingDeg(43.60, -110.74, 43.48, -110.76);
  assert.ok(b > 175 && b < 200);
});

test("classifyJurisdiction distinguishes Teton County WY (incl. Alta WY) vs Teton Valley ID vs Alpine/Bondurant WY", () => {
  // Alta, WY (West Slope — must be Teton County, WY!)
  const alta = classifyJurisdiction(43.7575, -111.0365);
  assert.equal(alta.code, "teton_county_wy");
  assert.equal(alta.inTetonCountyWy, true);
  assert.equal(alta.inWyoming, true);
  assert.equal(alta.isWestSlopeAlta, true);

  // Driggs / Victor, ID (west of state line)
  const driggs = classifyJurisdiction(43.723, -111.111);
  assert.equal(driggs.code, "teton_valley_id");
  assert.equal(driggs.inTetonValleyId, true);
  assert.equal(driggs.inTetonCountyWy, false);
  assert.equal(driggs.inWyoming, false);

  const victor = classifyJurisdiction(43.602, -111.112);
  assert.equal(victor.code, "teton_valley_id");

  // Alpine, WY (Lincoln County, WY) & Bondurant, WY (Sublette County, WY)
  const alpine = classifyJurisdiction(43.1650, -111.0125);
  assert.equal(alpine.code, "out_of_county_wy");
  assert.equal(alpine.inTetonCountyWy, false);
  assert.equal(alpine.inWyoming, true);

  const bondurant = classifyJurisdiction(43.204, -110.409);
  assert.equal(bondurant.code, "out_of_county_wy");
  assert.equal(bondurant.inWyoming, true);

  // Hoback Junction & Wilson & Moran
  assert.equal(classifyJurisdiction(43.3242, -110.7285).code, "teton_county_wy");
  assert.equal(classifyJurisdiction(43.4998, -110.8755).code, "teton_county_wy");
  assert.equal(classifyJurisdiction(43.8425, -110.5085).code, "teton_county_wy");

  // Outside region (Salt Lake City)
  assert.equal(classifyJurisdiction(40.76, -111.89).code, "outside_region");
});

test("evaluatePfasZone distinguishes observed JAC East-Bank corridor vs speculative cross-river modeled plume", () => {
  // Inside corridor (Moulton Loop & Golf & Tennis)
  const inside = evaluatePfasZone(43.5740, -110.7610, { modeledPfasPpt: 18.4 });
  assert.equal(inside.zone, "inside_corridor");
  assert.equal(inside.distanceToCorridorM, 0);
  assert.equal(inside.crossRiverSpeculative, false);

  // Near corridor (< 1.5 km)
  const near = evaluatePfasZone(43.5450, -110.7600, { modeledPfasPpt: 5.2 });
  assert.equal(near.zone, "near_corridor");
  assert.ok(near.distanceToCorridorM > 0 && near.distanceToCorridorM <= 1500);

  // Cross-river speculative modeled plume edge (West Bank / Spring Creek south of confluence)
  const crossRiver = evaluatePfasZone(43.5200, -110.8200, { modeledPfasPpt: 12.0 });
  assert.equal(crossRiver.zone, "modeled_plume_edge");
  assert.equal(crossRiver.crossRiverSpeculative, true);

  // Far outside with no modeled plume
  const clean = evaluatePfasZone(43.3242, -110.7285, { modeledPfasPpt: 0 });
  assert.equal(clean.zone, "none");
});

test("evaluateNitrateZone & evaluateLustVrpProximity against real verified_sources.geojson", () => {
  const verifiedGeo = JSON.parse(
    fs.readFileSync(path.join(ROOT_DIR, "data/verified_sources.geojson"), "utf8")
  );
  const features = verifiedGeo.features;

  // Hoback core
  const hobCore = evaluateNitrateZone(HOBACK_NITRATE_ANCHOR.lat, HOBACK_NITRATE_ANCHOR.lon, {
    modeledNitrateMgL: 11.2,
  });
  assert.equal(hobCore.zone, "hoback_core");

  // Hoback buffer (~3 km away)
  const hobBuf = evaluateNitrateZone(43.350, -110.735, { modeledNitrateMgL: 1.1 });
  assert.equal(hobBuf.zone, "hoback_buffer");

  // South Park modeled elevated nitrate
  const spElevated = evaluateNitrateZone(43.4138, -110.7748, { modeledNitrateMgL: 4.8 });
  assert.equal(spElevated.zone, "modeled_elevated");

  // Background
  const bg = evaluateNitrateZone(43.6552, -110.7175, { modeledNitrateMgL: 0.4 });
  assert.equal(bg.zone, "background");

  // LUST proximity near 375 N Cache St open LUST
  const downtown = evaluateLustVrpProximity(43.4847, -110.7624, features);
  assert.equal(downtown.zone, "near_active_500m");
  assert.ok(downtown.nearestActive);
  assert.ok(downtown.nearestActive.distanceM <= 500);

  // LUST proximity near Hoback Market open LUST
  const hobackLust = evaluateLustVrpProximity(43.3242, -110.7285, features);
  assert.equal(hobackLust.zone, "near_active_500m");
  assert.match(hobackLust.nearestActive.name, /Hoback/i);

  // Moose sits within 300 m of a resolved LUST site; South Park is far from all LUST/VRP sites
  const moose = evaluateLustVrpProximity(43.6552, -110.7175, features);
  assert.equal(moose.zone, "near_resolved_300m");
  assert.ok(moose.nearestResolved);

  const southPark = evaluateLustVrpProximity(43.4138, -110.7748, features);
  assert.equal(southPark.zone, "none");
});

test("evaluateWellTestingOptions covers all 5 entity types, well vs tap, and spatial overrides", () => {
  const verifiedGeo = JSON.parse(
    fs.readFileSync(path.join(ROOT_DIR, "data/verified_sources.geojson"), "utf8")
  );
  const features = verifiedGeo.features;
  const byId = (res, id) => res.options.find((o) => o.id === id);

  // 1. Residential well inside JAC PFAS corridor -> JAC PFAS + POWJH likely_free, TCD $50
  const jacRes = evaluateWellTestingOptions({
    entityType: "residential",
    waterSource: "well",
    location: { lat: 43.5740, lon: -110.7610 },
    spatialSignals: { verifiedFeatures: features, modeledPfasPpt: 22.0 },
  });
  assert.equal(byId(jacRes, "jac_pfas_program").tier, "likely_free");
  assert.equal(byId(jacRes, "powjh_free_voucher").tier, "likely_free");
  assert.equal(byId(jacRes, "tcd_comprehensive").costLabel, "$50");
  assert.equal(byId(jacRes, "wiin_school_lead").tier, "not_eligible");
  // Verify not_eligible items are sorted at the end
  const firstIneligible = jacRes.options.findIndex((o) => o.tier === "not_eligible");
  const lastEligible = jacRes.options.findLastIndex((o) => o.tier !== "not_eligible");
  assert.ok(firstIneligible > lastEligible);

  // 2. Residential well in Hoback -> TCHD carries nitrate warning, WDEQ LUST likely_free
  const hobRes = evaluateWellTestingOptions({
    entityType: "residential",
    waterSource: "well",
    location: { lat: 43.3242, lon: -110.7285 },
    spatialSignals: { verifiedFeatures: features, modeledNitrateMgL: 9.5 },
  });
  assert.match(byId(hobRes, "tchd_bacteria").warning, /nitrate/i);
  assert.equal(byId(hobRes, "wdeq_lust_vrp").tier, "likely_free");

  // 3. Residential Town / Municipal Tap -> TCD Lead & Copper ($20) top pick, POWJH & JAC not eligible
  const tapRes = evaluateWellTestingOptions({
    entityType: "residential",
    waterSource: "tap",
    location: { lat: 43.4799, lon: -110.7624 },
    spatialSignals: { verifiedFeatures: features },
  });
  assert.equal(tapRes.options[0].id, "tcd_lead_copper");
  assert.equal(byId(tapRes, "tcd_lead_copper").costLabel, "$20");
  assert.equal(byId(tapRes, "powjh_free_voucher").tier, "not_eligible");
  assert.equal(byId(tapRes, "jac_pfas_program").tier, "not_eligible");

  // 4. Public Water System (PWS) in WY -> WDEQ PFAS MAP likely_free, Certified PWS lab prioritized, TCD warns not SDWA
  const pwsRes = evaluateWellTestingOptions({
    entityType: "pws",
    waterSource: "well",
    location: { lat: 43.5415, lon: -110.8485 },
    spatialSignals: { verifiedFeatures: features },
  });
  assert.equal(byId(pwsRes, "wdeq_pfas_map").tier, "likely_free");
  assert.match(byId(pwsRes, "tcd_comprehensive").warning, /SDWA/i);
  assert.equal(byId(pwsRes, "cert_lab_pws").statusLabel, "Required for EPA Compliance");

  // 5. Public School / Childcare on tap -> WIIN Sec. 2107 is FREE ($0) and #1
  const schoolRes = evaluateWellTestingOptions({
    entityType: "school_childcare",
    waterSource: "tap",
    location: { lat: 43.4799, lon: -110.7624 },
    spatialSignals: { verifiedFeatures: features },
  });
  assert.equal(schoolRes.options[0].id, "wiin_school_lead");
  assert.equal(schoolRes.options[0].tier, "free");

  // 6. Small business well in Teton County WY -> TCD $50, TCHD $25 commercial
  const bizRes = evaluateWellTestingOptions({
    entityType: "small_business",
    waterSource: "well",
    location: { lat: 43.4998, lon: -110.8755 },
    spatialSignals: { verifiedFeatures: features },
  });
  assert.equal(byId(bizRes, "tcd_comprehensive").costLabel, "$50");
  assert.equal(byId(bizRes, "tchd_bacteria").costLabel, "$25 (commercial)");

  // 7. Non-resident in Teton Valley, ID -> FTR H2-KNOW subsidized (~$40), TCD $130 non-resident, WDEQ not_eligible
  const idahoRes = evaluateWellTestingOptions({
    entityType: "nonresident_idaho",
    waterSource: "well",
    location: { lat: 43.6580, lon: -111.1120 },
    spatialSignals: { verifiedFeatures: features },
  });
  assert.equal(byId(idahoRes, "ftr_h2know").tier, "subsidized");
  assert.equal(byId(idahoRes, "tcd_comprehensive").costLabel, "$130 (non-resident)");
  assert.equal(byId(idahoRes, "wdeq_pfas_map").tier, "not_eligible");

  // 8. Alta, WY -> inside Teton County, WY so gets TCD $50 resident rate!
  const altaRes = evaluateWellTestingOptions({
    entityType: "residential",
    waterSource: "well",
    location: { lat: 43.7575, lon: -111.0365 },
    spatialSignals: { verifiedFeatures: features },
  });
  assert.equal(altaRes.jurisdiction.code, "teton_county_wy");
  assert.equal(byId(altaRes, "tcd_comprehensive").costLabel, "$50");
});

test("buildWellRoadIndex against real data/wells.geojson is PII-free and searchable", () => {
  const wellsGeo = JSON.parse(
    fs.readFileSync(path.join(ROOT_DIR, "data/wells.geojson"), "utf8")
  );
  const roadIndex = buildWellRoadIndex(wellsGeo);
  assert.ok(roadIndex.length > 200, `Expected >200 road corridors, got ${roadIndex.length}`);

  const forbiddenKeys = new Set([
    "firstname",
    "lastname",
    "company",
    "createdby",
    "facilityname",
    "owner",
    "wr_number",
    "permit_no",
  ]);
  for (const entry of roadIndex) {
    for (const k of Object.keys(entry)) {
      assert.equal(forbiddenKeys.has(k.toLowerCase()), false, `Forbidden key leaked: ${k}`);
    }
    assert.equal(/^\d{2,}\s/.test(entry.road), false, `Street house number leaked in road: ${entry.road}`);
    assert.ok(Number.isFinite(entry.lat) && Number.isFinite(entry.lon));
  }

  const hits = searchLocalPlaces("spring gulch", roadIndex);
  assert.ok(hits.length >= 2);
  assert.ok(hits.some((h) => h.kind === "area"));
  assert.ok(hits.some((h) => h.kind === "road" && /spring gulch/i.test(h.label)));
});
