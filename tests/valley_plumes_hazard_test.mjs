import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  CONTAMINANT_NAMES,
  HAZARD_BAND_TIERS,
  buildContaminantTables,
  compositeHazardBands,
  createValleyPlumesController,
  evalBenzeneSiteConcentration,
  getHazardBandSpecs,
  parseTier1Buffer,
  parseTier2Buffer,
  prepareBenzeneSiteData,
  sampleBenzeneSitesAtLatLng,
} from "../static/valley_plumes.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, "..", "data");
const TIER1_PATH = path.join(DATA_DIR, "valley_plumes_2026_init.bin");
const PLUMES_DIR = path.join(DATA_DIR, "plumes");
const BENZENE_SITE_PATH = path.join(DATA_DIR, "benzene_plumes_site.json");

function readArrayBuffer(filePath) {
  const buf = fs.readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function unpackRgba(packed) {
  const u32 = new Uint32Array([packed >>> 0]);
  const u8 = new Uint8Array(u32.buffer);
  return [u8[0], u8[1], u8[2], u8[3]];
}

test("VPL1 and VPH2 metadata build exact qToHazardTier & strictly monotonic qToRiskScore for all 6 contaminants", () => {
  const tier1 = parseTier1Buffer(readArrayBuffer(TIER1_PATH));
  assert.equal(tier1.contamMeta.length, 6);

  for (const meta of tier1.contamMeta) {
    assert.ok(CONTAMINANT_NAMES.includes(meta.id), `Unexpected contaminant ${meta.id}`);

    // Cross-check against real VPH2 Tier 2 metadata when present
    const t2Path = path.join(PLUMES_DIR, `hist_${meta.id}.bin`);
    if (fs.existsSync(t2Path)) {
      const t2 = parseTier2Buffer(readArrayBuffer(t2Path), meta.id);
      assert.equal(t2.format, "VPH2");
      assert.ok(Math.abs(t2.cAdv - meta.cAdv) / meta.cAdv < 1e-5, `${meta.id} cAdv mismatch VPL1 vs VPH2`);
      assert.ok(Math.abs(t2.cMcl - meta.cMcl) / meta.cMcl < 1e-5, `${meta.id} cMcl mismatch VPL1 vs VPH2`);
      const t2Tables = buildContaminantTables({
        color: meta.color,
        cMin: t2.cMin,
        cMax: t2.cMax,
        cAdv: t2.cAdv,
        cMcl: t2.cMcl,
      });
      assert.equal(t2Tables.qAdv, meta.tables.qAdv, `${meta.id} qAdv mismatch VPL1 vs VPH2`);
      assert.equal(t2Tables.qMcl, meta.tables.qMcl, `${meta.id} qMcl mismatch VPL1 vs VPH2`);
      assert.equal(t2Tables.q3Mcl, meta.tables.q3Mcl, `${meta.id} q3Mcl mismatch VPL1 vs VPH2`);
    }

    const { qAdv, qMcl, q3Mcl, qToConc, qToHazardTier, qToRiskScore, lutHazardSolid } = meta.tables;

    // Ordering and clamp invariants
    assert.ok(qAdv >= 2 && qAdv < qMcl, `${meta.id}: expected 2 <= qAdv (${qAdv}) < qMcl (${qMcl})`);
    assert.ok(qMcl < q3Mcl && q3Mcl <= 254, `${meta.id}: expected qMcl (${qMcl}) < q3Mcl (${q3Mcl}) <= 254`);

    // Quantized concentration at boundaries closely matches cAdv, cMcl, and 3*cMcl
    assert.ok(
      Math.abs(qToConc[qAdv] - meta.cAdv) / meta.cAdv < 0.04,
      `${meta.id}: qToConc[qAdv]=${qToConc[qAdv]} vs cAdv=${meta.cAdv}`
    );
    assert.ok(
      Math.abs(qToConc[qMcl] - meta.cMcl) / meta.cMcl < 0.04,
      `${meta.id}: qToConc[qMcl]=${qToConc[qMcl]} vs cMcl=${meta.cMcl}`
    );
    assert.ok(
      Math.abs(qToConc[q3Mcl] - 3 * meta.cMcl) / (3 * meta.cMcl) < 0.04,
      `${meta.id}: qToConc[q3Mcl]=${qToConc[q3Mcl]} vs 3*cMcl=${3 * meta.cMcl}`
    );

    // Exact tier transitions at every boundary
    assert.equal(qToHazardTier[0], 0);
    assert.equal(qToHazardTier[1], 1);
    assert.equal(qToHazardTier[qAdv - 1], 1);
    assert.equal(qToHazardTier[qAdv], 2);
    assert.equal(qToHazardTier[qMcl - 1], 2);
    assert.equal(qToHazardTier[qMcl], 3);
    assert.equal(qToHazardTier[q3Mcl - 1], 3);
    assert.equal(qToHazardTier[q3Mcl], 4);
    assert.equal(qToHazardTier[255], 4);

    // Exact RGBA palette verification on lutHazardSolid
    assert.equal(lutHazardSolid[0], 0);
    assert.deepEqual(unpackRgba(lutHazardSolid[1]), [110, 147, 181, 122]);
    assert.deepEqual(unpackRgba(lutHazardSolid[qAdv]), [227, 157, 37, 199]);
    assert.deepEqual(unpackRgba(lutHazardSolid[qMcl]), [201, 59, 43, 219]);
    assert.deepEqual(unpackRgba(lutHazardSolid[q3Mcl]), [122, 22, 56, 235]);

    // Strict monotonicity of qToRiskScore across 0..255
    assert.equal(qToRiskScore[0], 0);
    for (let q = 1; q < 256; q++) {
      assert.ok(
        qToRiskScore[q] > qToRiskScore[q - 1],
        `${meta.id}: qToRiskScore[${q}] (${qToRiskScore[q]}) not > qToRiskScore[${q - 1}] (${qToRiskScore[q - 1]})`
      );
    }
  }
});

test("Multi-contaminant Hazard Bands compositing picks Tier 4 over Tier 2 and distinguishes solid vs stipple", () => {
  const tier1 = parseTier1Buffer(readArrayBuffer(TIER1_PATH));
  const nitrateMeta = tier1.contamMeta.find((m) => m.id === "nitrate");
  const pfasMeta = tier1.contamMeta.find((m) => m.id === "pfas");

  const nx = 4;
  const ny = 2;
  const nPix = nx * ny;

  const nitVer = new Uint8Array(nPix);
  const nitTot = new Uint8Array(nPix);
  const pfasVer = new Uint8Array(nPix);
  const pfasTot = new Uint8Array(nPix);

  // Pixel 0 (r=0,c=0): empty
  // Pixel 1 (r=0,c=1): Nitrate Tier 2 (verified), PFAS Tier 4 (verified) -> PFAS Tier 4 solid wins
  nitVer[1] = nitrateMeta.tables.qAdv;
  nitTot[1] = nitrateMeta.tables.qAdv;
  pfasVer[1] = pfasMeta.tables.q3Mcl;
  pfasTot[1] = pfasMeta.tables.q3Mcl;

  // Pixel 2 (r=0,c=2): Nitrate Tier 2 (verified), PFAS Tier 4 (estimated-only: ver=0, tot=q3Mcl) -> Tier 4 estHi ((0+2)&1===0)
  nitVer[2] = nitrateMeta.tables.qAdv + 5;
  nitTot[2] = nitrateMeta.tables.qAdv + 5;
  pfasVer[2] = 0;
  pfasTot[2] = pfasMeta.tables.q3Mcl;

  // Pixel 3 (r=0,c=3): same as Pixel 2 but odd checkerboard ((0+3)&1===1) -> Tier 4 estLo
  nitVer[3] = nitrateMeta.tables.qAdv + 5;
  nitTot[3] = nitrateMeta.tables.qAdv + 5;
  pfasVer[3] = 0;
  pfasTot[3] = pfasMeta.tables.q3Mcl;

  // Pixel 4 (r=1,c=0): Nitrate Tier 3 (verified), PFAS Tier 1 (verified) -> Nitrate Tier 3 solid wins
  nitVer[4] = nitrateMeta.tables.qMcl;
  nitTot[4] = nitrateMeta.tables.qMcl;
  pfasVer[4] = 1;
  pfasTot[4] = 1;

  const outImg32 = new Uint32Array(nPix);
  const outTierGrid = new Uint8Array(nPix);

  compositeHazardBands({
    nx,
    ny,
    planes: [
      { verBuf: nitVer, totBuf: nitTot, tables: nitrateMeta.tables },
      { verBuf: pfasVer, totBuf: pfasTot, tables: pfasMeta.tables },
    ],
    isHolistic: true,
    outImg32,
    outTierGrid,
  });

  assert.equal(outTierGrid[0], 0);
  assert.equal(outImg32[0], 0);

  assert.equal(outTierGrid[1], 4);
  assert.deepEqual(unpackRgba(outImg32[1]), [122, 22, 56, 235]);

  assert.equal(outTierGrid[2], 4);
  assert.deepEqual(unpackRgba(outImg32[2]), [122, 22, 56, 218]);

  assert.equal(outTierGrid[3], 4);
  assert.deepEqual(unpackRgba(outImg32[3]), [122, 22, 56, 160]);

  assert.equal(outTierGrid[4], 3);
  assert.deepEqual(unpackRgba(outImg32[4]), [201, 59, 43, 219]);
});

test("renderStyle toggles cleanly between multilayer and hazard without throwing or leaking RAM", async () => {
  const tier1Raw = readArrayBuffer(TIER1_PATH);

  // Minimal mock canvas & fetch for exercising full controller init + recomposite in Node
  const prevDocument = globalThis.document;
  const prevFetch = globalThis.fetch;

  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, "canvas");
      const canvas = {
        width: 0,
        height: 0,
        getContext() {
          return {
            createImageData(w, h) {
              return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
            },
            putImageData() {},
          };
        },
      };
      return canvas;
    },
  };

  globalThis.fetch = async (url) => {
    const s = String(url);
    if (s.includes("valley_plumes_2026_init.bin")) {
      return { ok: true, status: 200, arrayBuffer: async () => tier1Raw.slice(0) };
    }
    return { ok: false, status: 404, json: async () => null };
  };

  try {
    const ctrl = createValleyPlumesController({ basePath: "http://127.0.0.1" });
    await ctrl.init();

    assert.equal(ctrl.getState().renderStyle, "multilayer");
    ctrl.setState({ contaminants: ["nitrate", "pfas"], confidence: "holistic" });
    ctrl.sampleAtLatLng(43.4799, -110.7624);

    // First toggle to hazard allocates reusable hazardTierGrid once
    ctrl.setState({ renderStyle: "hazard" });
    assert.equal(ctrl.getState().renderStyle, "hazard");
    ctrl.sampleAtLatLng(43.4799, -110.7624);
    const ramAfterFirstHazard = ctrl.getMemoryUsageBytes();
    assert.ok(ramAfterFirstHazard > 0);

    // Toggle back and forth 40 times: memory must remain flat (zero leaks)
    for (let i = 0; i < 40; i++) {
      ctrl.setState({ renderStyle: i % 2 === 0 ? "multilayer" : "hazard" });
      ctrl.sampleAtLatLng(43.4799, -110.7624);
    }
    const ramAfterToggles = ctrl.getMemoryUsageBytes();
    assert.equal(ramAfterToggles, ramAfterFirstHazard, "RAM grew after repeated renderStyle toggles");

    // Verify dynamic Hazard Legend helper on controller and standalone export
    const nitSpec = ctrl.getHazardBandSpecs(["nitrate"]);
    assert.equal(nitSpec.mode, "single");
    assert.equal(nitSpec.label, "Nitrate");
    assert.equal(nitSpec.unit, "mg/L");
    assert.equal(nitSpec.cAdv, 2);
    assert.equal(nitSpec.cMcl, 10);
    assert.equal(nitSpec.c3Mcl, 30);
    assert.equal(nitSpec.bands.length, 4);
    assert.equal(nitSpec.bands[0].rangeLabel, "< 2 mg/L");
    assert.equal(nitSpec.bands[1].rangeLabel, "2–10 mg/L");
    assert.equal(nitSpec.bands[2].rangeLabel, "10–30 mg/L");
    assert.equal(nitSpec.bands[3].rangeLabel, "≥ 30 mg/L");

    const multiSpec = getHazardBandSpecs(["nitrate", "pfas"]);
    assert.equal(multiSpec.mode, "multi");
    assert.equal(multiSpec.contaminants.length, 2);
    assert.equal(multiSpec.bands[3].rangeLabel, "≥ 3× MCL");
    assert.equal(HAZARD_BAND_TIERS.length, 4);

    ctrl.destroy();
  } finally {
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevFetch === undefined) delete globalThis.fetch;
    else globalThis.fetch = prevFetch;
  }
});

test("Site-scale Domenico benzene math: 375 N Cache ambient/dewatering, WSK/Walton zeros, NFA closure, early-fuel cutoff", () => {
  const raw = JSON.parse(fs.readFileSync(BENZENE_SITE_PATH, "utf8"));
  const siteData = prepareBenzeneSiteData(raw);
  assert.ok(siteData && siteData._prepared, "prepareBenzeneSiteData must prepare benzene_plumes_site.json");

  // 1. 375 N Cache (43.484706, -110.762408) 2026 ambient > 300 ug/L, smearThicknessFt < 10, L2 === 0, L3 === 0
  const cacheLat = 43.484706;
  const cacheLon = -110.762408;
  const cacheAmb = sampleBenzeneSitesAtLatLng(cacheLat, cacheLon, {
    siteData,
    year: 2026,
    horizon: "L1",
    confidence: "verified",
  });
  assert.ok(cacheAmb.conc > 300, `Expected 375 N Cache 2026 ambient > 300 ug/L, got ${cacheAmb.conc}`);
  assert.ok(
    cacheAmb.smearThicknessFt < 10,
    `Expected smearThicknessFt < 10 ft, got ${cacheAmb.smearThicknessFt}`
  );
  assert.equal(cacheAmb.dominantSiteId, "0-003436");
  assert.equal(
    evalBenzeneSiteConcentration(cacheLat, cacheLon, { siteData, year: 2026, horizon: "L2", confidence: "verified" }),
    0,
    "375 N Cache 2026 ambient L2 must be strictly 0"
  );
  assert.equal(
    evalBenzeneSiteConcentration(cacheLat, cacheLon, { siteData, year: 2026, horizon: "L3", confidence: "verified" }),
    0,
    "375 N Cache 2026 ambient L3 must be strictly 0"
  );

  // 2. dewatering_150 & dewatering_400 swap 0-003436 cleanly (5-50 ug/L at 375 N Cache; M8a 400 gpm = 93% capture)
  for (const scenario of ["dewatering_150", "dewatering_400"]) {
    const dwSample = sampleBenzeneSitesAtLatLng(cacheLat, cacheLon, {
      siteData,
      year: 2026,
      scenario,
      horizon: "L1",
      confidence: "verified",
    });
    assert.equal(dwSample.dewateringKey, scenario);
    assert.ok(
      dwSample.conc >= 5 && dwSample.conc <= 50,
      `Expected ${scenario} at 375 N Cache within 5-50 ug/L, got ${dwSample.conc}`
    );
    assert.equal(dwSample.sitesHit.length, 1, `${scenario} must replace ambient 0-003436 without double-counting`);
    assert.equal(dwSample.sitesHit[0].id, "0-003436");
  }

  // 3. West Snow King Well (43.4735, -110.7734) 2026 === 0
  assert.equal(
    evalBenzeneSiteConcentration(43.4735, -110.7734, { siteData, year: 2026, horizon: "L1", confidence: "holistic" }),
    0,
    "West Snow King Well must be strictly 0 in 2026"
  );

  // 4. Walton Ranch vrp_58.156 (43.502590, -110.827889) 2026 === 0
  assert.equal(
    evalBenzeneSiteConcentration(43.502590, -110.827889, { siteData, year: 2026, horizon: "L1", confidence: "holistic" }),
    0,
    "Walton Ranch vrp_58.156 must be strictly 0 for benzene in 2026"
  );

  // 5. Wilson Gas 0-001098 > 5 ug/L in 2020 and === 0 in 2026 (post-2024 NFA closure)
  const wilsonSite = siteData.sites.find((s) => s.id === "0-001098");
  assert.ok(wilsonSite, "Missing 0-001098 Wilson Gas site in benzene_plumes_site.json");
  const wilson2020 = evalBenzeneSiteConcentration(wilsonSite.lat, wilsonSite.lon, {
    siteData,
    year: 2020,
    horizon: "L1",
    confidence: "verified",
  });
  const wilson2026 = evalBenzeneSiteConcentration(wilsonSite.lat, wilsonSite.lon, {
    siteData,
    year: 2026,
    horizon: "L1",
    confidence: "verified",
  });
  assert.ok(wilson2020 > 5, `Expected Wilson Gas 0-001098 > 5 ug/L in 2020, got ${wilson2020}`);
  assert.equal(wilson2026, 0, `Expected Wilson Gas 0-001098 === 0 in 2026 (post-2024 NFA), got ${wilson2026}`);

  // 6. Early Fuel clusters === 0 in 1998+ (Holistic === Verified in 2026)
  const earlyFuelSites = siteData.sites.filter((s) => s.category === "early_fuel");
  assert.equal(earlyFuelSites.length, 4);
  for (const ef of earlyFuelSites) {
    for (const yr of [1998, 2005, 2026]) {
      const sample = sampleBenzeneSitesAtLatLng(ef.lat, ef.lon, {
        siteData,
        year: yr,
        horizon: "L1",
        confidence: "holistic",
      });
      assert.equal(sample.est, 0, `Early fuel cluster ${ef.id} must have est === 0 in ${yr}, got ${sample.est}`);
    }
    const ver2026 = evalBenzeneSiteConcentration(ef.lat, ef.lon, {
      siteData,
      year: 2026,
      horizon: "L1",
      confidence: "verified",
    });
    const hol2026 = evalBenzeneSiteConcentration(ef.lat, ef.lon, {
      siteData,
      year: 2026,
      horizon: "L1",
      confidence: "holistic",
    });
    assert.equal(hol2026, ver2026, `Holistic must equal Verified in 2026 at ${ef.id}`);
  }
  const cacheHol2026 = evalBenzeneSiteConcentration(cacheLat, cacheLon, {
    siteData,
    year: 2026,
    horizon: "L1",
    confidence: "holistic",
  });
  assert.equal(cacheHol2026, cacheAmb.conc, "Holistic must equal Verified in 2026 at 375 N Cache");
});
