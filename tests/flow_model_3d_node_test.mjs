#!/usr/bin/env node
// Node.js ESM test suite for static/flow_model_3d.js (FF3D v1 binary contract & sampler)
// Usage: node --test tests/flow_model_3d_node_test.mjs

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import { FLOW_3D_LEVELS, createFlowField3D } from "../static/flow_model_3d.js";
import { M_TO_FT, mulberry32 } from "../static/flow_model.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const REAL_FF3D_PATH = path.join(ROOT_DIR, "data", "flow_field_3d.bin");

const CM_TO_FT = M_TO_FT / 100.0;

/**
 * Build a synthetic FF3D v1 binary payload matching <4sHHHHfffffHHH26x.
 * Optionally wraps inside a larger backing buffer at a custom leading byteOffset
 * (including odd offsets like 7) to verify alignment handling.
 */
function buildSyntheticFF3D({
  nx = 4,
  ny = 4,
  nLevels = 3,
  version = 1,
  bbox = [0, 0, 4, 4],
  scaleCmDay = 1.0,
  depthsFt = [25, 95, 320],
  leadOffset = 0,
  magic = "FF3D",
  populate = null,
} = {}) {
  const cellCount = nx * ny;
  const totalBytes = 64 + cellCount + nLevels * 2 * cellCount * 2;
  const backing = new ArrayBuffer(leadOffset + totalBytes + 13);
  const view = new DataView(backing, leadOffset, totalBytes);
  const bytes = new Uint8Array(backing, leadOffset, totalBytes);

  for (let i = 0; i < 4; i++) {
    view.setUint8(i, magic.charCodeAt(i));
  }
  view.setUint16(4, version, true);
  view.setUint16(6, nLevels, true);
  view.setUint16(8, nx, true);
  view.setUint16(10, ny, true);
  view.setFloat32(12, bbox[0], true);
  view.setFloat32(16, bbox[1], true);
  view.setFloat32(20, bbox[2], true);
  view.setFloat32(24, bbox[3], true);
  view.setFloat32(28, scaleCmDay, true);
  for (let k = 0; k < 3; k++) {
    view.setUint16(32 + k * 2, depthsFt[k] ?? 0, true);
  }

  const satBits = new Uint8Array(cellCount);
  const vxLevels = Array.from({ length: nLevels }, () => new Int16Array(cellCount));
  const vyLevels = Array.from({ length: nLevels }, () => new Int16Array(cellCount));

  if (typeof populate === "function") {
    populate({ nx, ny, nLevels, satBits, vxLevels, vyLevels });
  }

  bytes.set(satBits, 64);
  let off = 64 + cellCount;
  for (let k = 0; k < nLevels; k++) {
    for (let i = 0; i < cellCount; i++) {
      view.setInt16(off + i * 2, vxLevels[k][i], true);
    }
    off += cellCount * 2;
    for (let i = 0; i < cellCount; i++) {
      view.setInt16(off + i * 2, vyLevels[k][i], true);
    }
    off += cellCount * 2;
  }

  return {
    backing,
    viewBytes: bytes,
    totalBytes,
    rawBuffer: leadOffset === 0 ? backing.slice(0, totalBytes) : null,
  };
}

describe("FLOW_3D_LEVELS metadata", () => {
  it("exports canonical 3 depth levels (25 ft, 95 ft, 320 ft) with light & dark palettes", () => {
    assert.equal(FLOW_3D_LEVELS.length, 3);
    assert.deepEqual(
      FLOW_3D_LEVELS.map((l) => l.depthFt),
      [25, 95, 320]
    );
    assert.deepEqual(
      FLOW_3D_LEVELS.map((l) => l.id),
      ["shallow", "mid", "deep"]
    );
    assert.equal(FLOW_3D_LEVELS[0].colorLight, "#c97a00");
    assert.equal(FLOW_3D_LEVELS[1].colorLight, "#1472a4");
    assert.equal(FLOW_3D_LEVELS[2].colorLight, "#a62c6f");
    assert.equal(FLOW_3D_LEVELS[0].colorDark, "#f0b429");
    assert.equal(FLOW_3D_LEVELS[1].colorDark, "#38bdf8");
    assert.equal(FLOW_3D_LEVELS[2].colorDark, "#f472b6");
  });
});

describe("FF3D v1 binary parser & alignment", () => {
  it("parses canonical FF3D ArrayBuffer zero-copy and exposes expected properties", () => {
    const { rawBuffer } = buildSyntheticFF3D({
      nx: 6,
      ny: 4,
      bbox: [-110.95, 43.30, -110.65, 43.65],
      scaleCmDay: 1.0,
      depthsFt: [25, 95, 320],
      populate: ({ satBits, vxLevels, vyLevels }) => {
        satBits[0] = 0b111;
        vxLevels[0][0] = 150;
        vyLevels[0][0] = -250;
        vxLevels[1][0] = 400;
        vyLevels[1][0] = -600;
        vxLevels[2][0] = 50;
        vyLevels[2][0] = -80;
      },
    });

    const f3d = createFlowField3D(rawBuffer);
    assert.equal(f3d.nx, 6);
    assert.equal(f3d.ny, 4);
    assert.equal(f3d.nLevels, 3);
    assert.deepEqual(f3d.depthsFt, [25, 95, 320]);
    assert.ok(Math.abs(f3d.bbox[0] - -110.95) < 1e-5);
    assert.ok(Math.abs(f3d.bbox[1] - 43.30) < 1e-5);
    assert.ok(Math.abs(f3d.bbox[2] - -110.65) < 1e-5);
    assert.ok(Math.abs(f3d.bbox[3] - 43.65) < 1e-5);
    assert.equal(f3d.satBits.length, 24);
    assert.equal(f3d.vxLevels.length, 3);
    assert.equal(f3d.vyLevels.length, 3);
    assert.equal(f3d.vxLevels[0].buffer, rawBuffer, "aligned FF3D Int16Array should be zero-copy");
    assert.equal(f3d.vxLevels[1][0], 400);
    assert.equal(f3d.vyLevels[2][0], -80);
  });

  it("handles non-zero odd byteOffset views and odd cell counts cleanly", () => {
    // 3x3 = 9 cells (odd) + leadOffset = 7 (odd) tests both unaligned start and unaligned Int16 planes
    const { viewBytes } = buildSyntheticFF3D({
      nx: 3,
      ny: 3,
      bbox: [10, 20, 13, 23],
      scaleCmDay: 2.5,
      depthsFt: [25, 95, 320],
      leadOffset: 7,
      populate: ({ satBits, vxLevels, vyLevels }) => {
        // Center cell (r=1, c=1) -> idx=4, center=(11.5, 21.5)
        satBits[4] = 0b110; // dry at level 0, saturated at levels 1 & 2
        vxLevels[1][4] = 120; // 120 * 2.5 = 300 cm/day
        vyLevels[1][4] = -160; // -160 * 2.5 = -400 cm/day => speed 500 cm/day
        vxLevels[2][4] = -40; // -100 cm/day
        vyLevels[2][4] = 0;
      },
    });

    assert.equal(viewBytes.byteOffset, 7);
    const f3d = createFlowField3D(viewBytes);
    assert.equal(f3d.nx, 3);
    assert.equal(f3d.ny, 3);
    assert.equal(f3d.scaleCmDay, 2.5);

    const s0 = f3d.sampleLevel(0, 11.5, 21.5);
    assert.equal(s0.active, false);

    const s1 = f3d.sampleLevel(1, 11.5, 21.5);
    assert.equal(s1.active, true);
    assert.ok(Math.abs(s1.vxCmDay - 300) < 1e-6);
    assert.ok(Math.abs(s1.vyCmDay - -400) < 1e-6);
    assert.ok(Math.abs(s1.speedFtDay - 500 * CM_TO_FT) < 1e-6);

    const s2 = f3d.sampleLevel(2, 11.5, 21.5);
    assert.equal(s2.active, true);
    assert.ok(Math.abs(s2.vxCmDay - -100) < 1e-6);
    assert.ok(Math.abs(s2.azimuthDeg - 270) < 1e-6);
  });

  it("rejects invalid magic or truncated buffers cleanly", () => {
    const badMagic = buildSyntheticFF3D({ magic: "BAD!" });
    assert.throws(() => createFlowField3D(badMagic.viewBytes), /Invalid FF3D magic/);

    const truncated = new Uint8Array(40);
    assert.throws(() => createFlowField3D(truncated), /too small/);

    const shortPayload = buildSyntheticFF3D({ nx: 4, ny: 4 }).viewBytes.subarray(0, 100);
    assert.throws(() => createFlowField3D(shortPayload), /truncated/);
  });
});

describe("Strict satBits vadose masking, bilinear interpolation & azimuth", () => {
  const { rawBuffer } = buildSyntheticFF3D({
    nx: 4,
    ny: 4,
    bbox: [0, 0, 4, 4],
    scaleCmDay: 1.0,
    populate: ({ nx, satBits, vxLevels, vyLevels }) => {
      const set = (r, c, mask, l0, l1, l2) => {
        const idx = r * nx + c;
        satBits[idx] = mask;
        if (l0) {
          vxLevels[0][idx] = l0[0];
          vyLevels[0][idx] = l0[1];
        }
        if (l1) {
          vxLevels[1][idx] = l1[0];
          vyLevels[1][idx] = l1[1];
        }
        if (l2) {
          vxLevels[2][idx] = l2[0];
          vyLevels[2][idx] = l2[1];
        }
      };

      // Top-left 2x2 saturated at level 1 with 4 cardinal directions
      // (0,0) center=(0.5, 3.5): East (+200, 0) -> 90 deg
      // (0,1) center=(1.5, 3.5): North (0, +200) -> 0 deg
      // (1,0) center=(0.5, 2.5): South (0, -200) -> 180 deg
      // (1,1) center=(1.5, 2.5): West (-200, 0) -> 270 deg
      set(0, 0, 0b111, [100, 100], [200, 0], [-50, -50]);
      set(0, 1, 0b110, [999, 999], [0, 200], [0, -100]); // Level 0 is VADOSE/DRY even though raw vx/vy non-zero!
      set(1, 0, 0b111, [-100, -100], [0, -200], [0, -60]);
      set(1, 1, 0b010, [500, 500], [-200, 0], [888, 888]); // Only Level 1 saturated; L0 & L2 dry!
    },
  });

  const f3d = createFlowField3D(rawBuffer);

  it("enforces strict satBits masking without bleeding velocity into adjacent vadose cells", () => {
    const out3 = new Float64Array(3);

    // Cell (0,1) center=(1.5, 3.5) is dry at level 0, saturated at levels 1 & 2
    assert.equal(f3d._sampleLevelFast(0, 1.5, 3.5, out3), false);
    assert.deepEqual(Array.from(out3), [0, 0, 0]);
    assert.equal(f3d.sampleLevel(0, 1.5, 3.5).active, false);

    // Point inside dry cell (0,1) right next to active cell (0,0) boundary (lon=1.01, lat=3.5) MUST stay dry!
    assert.equal(f3d._sampleLevelFast(0, 1.01, 3.5, out3), false);
    assert.equal(f3d.sampleLevel(0, 1.01, 3.5).active, false);

    // Cell (1,1) center=(1.5, 2.5): L0 dry, L1 active, L2 dry
    assert.equal(f3d.sampleLevel(0, 1.5, 2.5).active, false);
    assert.equal(f3d.sampleLevel(1, 1.5, 2.5).active, true);
    assert.equal(f3d.sampleLevel(2, 1.5, 2.5).active, false);

    // Outside bbox & NaN
    assert.equal(f3d._sampleLevelFast(1, -0.1, 2.0, out3), false);
    assert.equal(f3d._sampleLevelFast(1, 4.1, 2.0, out3), false);
    assert.equal(f3d._sampleLevelFast(1, NaN, 2.0, out3), false);
    assert.equal(f3d._sampleLevelFast(5, 0.5, 3.5, out3), false);
  });

  it("computes exact compass azimuths (+vx=East, +vy=North) across cardinal & diagonal vectors", () => {
    assert.ok(Math.abs(f3d.sampleLevel(1, 0.5, 3.5).azimuthDeg - 90) < 1e-6, "East -> 90°");
    assert.ok(Math.abs(f3d.sampleLevel(1, 1.5, 3.5).azimuthDeg - 0) < 1e-6, "North -> 0°");
    assert.ok(Math.abs(f3d.sampleLevel(1, 0.5, 2.5).azimuthDeg - 180) < 1e-6, "South -> 180°");
    assert.ok(Math.abs(f3d.sampleLevel(1, 1.5, 2.5).azimuthDeg - 270) < 1e-6, "West -> 270°");

    // Level 0 at (0,0): (+100, +100) -> NE 45°; at (1,0): (-100, -100) -> SW 225°
    assert.ok(Math.abs(f3d.sampleLevel(0, 0.5, 3.5).azimuthDeg - 45) < 1e-6, "NE -> 45°");
    assert.ok(Math.abs(f3d.sampleLevel(0, 0.5, 2.5).azimuthDeg - 225) < 1e-6, "SW -> 225°");
  });

  it("bilinearly interpolates across saturated corners and matches _sampleLevelFast", () => {
    const out3 = new Float64Array(3);

    // Midpoint between (0,0) [200, 0] and (0,1) [0, 200] at (1.0, 3.5) -> [100, 100], az 45°
    const sMid = f3d.sampleLevel(1, 1.0, 3.5);
    assert.equal(sMid.active, true);
    assert.ok(Math.abs(sMid.vxCmDay - 100) < 1e-6);
    assert.ok(Math.abs(sMid.vyCmDay - 100) < 1e-6);
    assert.ok(Math.abs(sMid.azimuthDeg - 45) < 1e-6);
    assert.ok(Math.abs(sMid.speedFtDay - Math.hypot(100, 100) * CM_TO_FT) < 1e-6);

    assert.equal(f3d._sampleLevelFast(1, 1.0, 3.5, out3), true);
    assert.ok(Math.abs(out3[0] - sMid.vxCmDay) < 1e-6);
    assert.ok(Math.abs(out3[1] - sMid.vyCmDay) < 1e-6);
    assert.ok(Math.abs(out3[2] - Math.hypot(100, 100)) < 1e-6);

    // Center of all 4 active corners at (1.0, 3.0): [200,0]+[0,200]+[0,-200]+[-200,0] = [0, 0]
    const sCenter = f3d.sampleLevel(1, 1.0, 3.0);
    assert.equal(sCenter.active, true);
    assert.ok(Math.abs(sCenter.vxCmDay) < 1e-6);
    assert.ok(Math.abs(sCenter.vyCmDay) < 1e-6);

    // Active cell (0,0) at level 0 near dry neighbor (0,1) at (0.8, 3.5):
    // Only (0,0) is saturated at level 0 -> renormalizes cleanly to [100, 100], NOT dragged toward 0 or 999!
    const sEdge = f3d.sampleLevel(0, 0.8, 3.5);
    assert.equal(sEdge.active, true);
    assert.ok(Math.abs(sEdge.vxCmDay - 100) < 1e-6);
    assert.ok(Math.abs(sEdge.vyCmDay - 100) < 1e-6);
  });
});

describe("sampleLevelActiveRandom", () => {
  const { rawBuffer } = buildSyntheticFF3D({
    nx: 20,
    ny: 20,
    bbox: [-110.9, 43.3, -110.7, 43.5],
    populate: ({ nx, satBits, vxLevels, vyLevels }) => {
      // Single isolated active cell for level 0 at (r=10, c=10): lon in [-110.80, -110.79], lat in [43.39, 43.40]
      satBits[10 * nx + 10] = 0b111;
      vxLevels[0][10 * nx + 10] = 100;
      vyLevels[0][10 * nx + 10] = -100;

      // Broader saturated band for level 1 & 2 across r=4..14, c=4..14
      for (let r = 4; r <= 14; r++) {
        for (let c = 4; c <= 14; c++) {
          const idx = r * nx + c;
          satBits[idx] |= 0b110;
          vxLevels[1][idx] = 200;
          vyLevels[1][idx] = -250;
          vxLevels[2][idx] = 30;
          vyLevels[2][idx] = -40;
        }
      }
    },
  });

  const f3d = createFlowField3D(rawBuffer);

  it("samples active cells uniformly within viewport bbox (array & object) and tight-zoom fallback", () => {
    const rng = mulberry32(424242);

    // Sparse single-cell fallback for level 0 inside large bbox
    const wideBox = [-110.9, 43.3, -110.7, 43.5];
    for (let i = 0; i < 10; i++) {
      const pt = f3d.sampleLevelActiveRandom(0, rng, wideBox);
      assert.ok(pt, "expected fallback to find single active cell for level 0");
      assert.ok(pt.lon >= -110.80 && pt.lon <= -110.79);
      assert.ok(pt.lat >= 43.39 && pt.lat <= 43.40);
      assert.equal(f3d.sampleLevel(0, pt.lon, pt.lat).active, true);
    }

    // Sub-viewport object bbox for level 1
    const subObj = { west: -110.85, south: 43.36, east: -110.76, north: 43.44 };
    for (let i = 0; i < 25; i++) {
      const pt = f3d.sampleLevelActiveRandom(1, rng, subObj);
      assert.ok(pt);
      assert.ok(pt.lon >= subObj.west && pt.lon <= subObj.east);
      assert.ok(pt.lat >= subObj.south && pt.lat <= subObj.north);
      assert.equal(f3d.sampleLevel(1, pt.lon, pt.lat).active, true);
    }

    // Full-domain (no viewBbox)
    const ptFull = f3d.sampleLevelActiveRandom(2, rng, null);
    assert.ok(ptFull);
    assert.equal(f3d.sampleLevel(2, ptFull.lon, ptFull.lat).active, true);
  });

  it("returns null when viewport contains zero saturated cells for levelIdx", () => {
    const rng = mulberry32(999);
    // Dry corner (r=0..2, c=0..2 -> lon [-110.90, -110.87], lat [43.47, 43.50])
    assert.equal(f3d.sampleLevelActiveRandom(0, rng, [-110.9, 43.47, -110.87, 43.5]), null);
    assert.equal(f3d.sampleLevelActiveRandom(1, rng, [-110.9, 43.47, -110.87, 43.5]), null);
    // Outside domain completely
    assert.equal(f3d.sampleLevelActiveRandom(1, rng, [-112.0, 44.0, -111.5, 44.5]), null);
  });
});

if (fs.existsSync(REAL_FF3D_PATH)) {
  describe("Real data/flow_field_3d.bin integration", () => {
    it("loads real FF3D binary with monotonic saturation counts (25 < 95 < 320 ft)", () => {
      const buf = fs.readFileSync(REAL_FF3D_PATH);
      const f3d = createFlowField3D(buf);
      assert.equal(f3d.nLevels, 3);
      assert.deepEqual(f3d.depthsFt, [25, 95, 320]);
      assert.ok(f3d.activeCounts[0] > 0);
      assert.ok(f3d.activeCounts[1] > f3d.activeCounts[0]);
      assert.ok(f3d.activeCounts[2] >= f3d.activeCounts[1]);
    });
  });
}
