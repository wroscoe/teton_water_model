// Upgradient Capture-Zone ("Where Does My Water Come From?") Engine & Leaflet Overlay.
// Performs deterministic backward RK2 advection-dispersion particle tracking (-vx, -vy)
// on the MODFLOW 6 3D/2D valley groundwater velocity fields to delineate EPA-style
// 1-Year, 5-Year, and 15-Year Wellhead Protection / Capture Zones and scan upgradient
// verified regulatory contaminant sources.

import { M_TO_FT, getHydroClassInfo, mulberry32 } from "./flow_model.js";
import { formatLatLonCompass, metersPerDegLat, metersPerDegLon } from "./shared.js";

const CM_TO_M = 0.01;
const M_TO_MI = 1 / 1609.344;
const SQ_M_TO_ACRES = 1 / 4046.8564224;
const SQ_M_TO_SQ_MI = 1 / 2589988.110336;
const RAD_TO_DEG = 180 / Math.PI;
const MAX_DPR = 2;

export const CAPTURE_DEPTH_PRESETS = Object.freeze({
  shallow: Object.freeze({
    key: "shallow",
    levelIdx: 0,
    depthFt: 25,
    label: "Shallow (25 ft)",
    shortLabel: "25 ft",
    speedFallbackScale: 1.0,
    note: "Shallow water table / hand-dug & irrigation wells",
  }),
  mid: Object.freeze({
    key: "mid",
    levelIdx: 1,
    depthFt: 95,
    label: "Typical Well (95 ft)",
    shortLabel: "95 ft",
    speedFallbackScale: 0.92,
    note: "Primary domestic drinking-water well screen zone",
  }),
  deep: Object.freeze({
    key: "deep",
    levelIdx: 2,
    depthFt: 320,
    label: "Deep Well (320 ft)",
    shortLabel: "320 ft",
    speedFallbackScale: 0.45,
    note: "Deep alluvial & confined basin-fill wells",
  }),
});

export const CAPTURE_TIERS = Object.freeze([
  Object.freeze({
    tier: 1,
    id: "1yr",
    maxDays: 365,
    label: "1-Year Zone",
    shortLabel: "1-Yr Critical",
    range: "0–1 yr travel",
    fillRgba: [201, 59, 43, 96],
    strokeHex: "#9c2419",
    chipHex: "#c93b2b",
    dash: null,
  }),
  Object.freeze({
    tier: 2,
    id: "5yr",
    maxDays: 1825,
    label: "5-Year Zone",
    shortLabel: "5-Yr Priority",
    range: "1–5 yr travel",
    fillRgba: [217, 130, 24, 78],
    strokeHex: "#a85d08",
    chipHex: "#d98218",
    dash: null,
  }),
  Object.freeze({
    tier: 3,
    id: "15yr",
    maxDays: 5475,
    label: "15-Year Recharge Area",
    shortLabel: "15-Yr Upgradient",
    range: "5–15 yr travel",
    fillRgba: [44, 110, 145, 62],
    strokeHex: "#245c7a",
    chipHex: "#2c6e91",
    dash: [5, 4],
  }),
]);

export const CAPTURE_LOCATION_PRESETS = Object.freeze([
  Object.freeze({ id: "wilson", label: "Wilson (Fish Creek Rd)", lon: -110.8695, lat: 43.4855 }),
  Object.freeze({ id: "south_park", label: "South Park / Pub Place", lon: -110.7748, lat: 43.4138 }),
  Object.freeze({ id: "jackson", label: "Jackson", lon: -110.7685, lat: 43.4745 }),
  Object.freeze({ id: "teton_village", label: "Teton Village / Aspens", lon: -110.8485, lat: 43.5415 }),
  Object.freeze({ id: "hoback", label: "Hoback", lon: -110.7332, lat: 43.3265 }),
  Object.freeze({ id: "moose", label: "Moose / Kelly Bench", lon: -110.7185, lat: 43.6512 }),
]);

const MS_EDGES = [
  [],
  [3, 2],
  [2, 1],
  [3, 1],
  [0, 1],
  [0, 3, 2, 1],
  [0, 2],
  [0, 3],
  [3, 0],
  [0, 2],
  [3, 2, 0, 1],
  [0, 1],
  [3, 1],
  [1, 2],
  [2, 3],
  [],
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function createGaussianRng(rng) {
  let spare = null;
  return function randn() {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = rng();
    while (v <= 1e-12) v = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const angle = 2.0 * Math.PI * v;
    spare = mag * Math.sin(angle);
    return mag * Math.cos(angle);
  };
}

export function degToCompass8(deg) {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const norm = ((Number(deg) % 360) + 360) % 360;
  return dirs[Math.round(norm / 45) % 8];
}

export function degToCompass16(deg) {
  const dirs = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
  ];
  const norm = ((Number(deg) % 360) + 360) % 360;
  return dirs[Math.round(norm / 22.5) % 16];
}

export function formatTravelTime(days) {
  const d = Math.max(0, Number(days) || 0);
  if (d < 14) return "< 2 wk";
  if (d < 45) {
    const rd = Math.round(d);
    return `~${rd} ${rd === 1 ? "day" : "days"}`;
  }
  if (d < 340) return `~${Math.max(1, Math.round(d / 30.4))} mo`;
  const yr = d / 365.25;
  return yr < 10 ? `~${yr.toFixed(1)} yr` : `~${Math.round(yr)} yr`;
}

/**
 * Compute deterministic backward capture zone (1-yr, 5-yr, 15-yr EPA WHPA zones)
 * from a user-selected point (lon, lat) and well depth preset.
 */
export function createCaptureZoneAnalysis({
  flowField,
  flowField3d = null,
  lon,
  lat,
  depthKey = "mid",
  maxYears = 15,
  numParticles = 240,
  dtDays = 5,
  seed = 20260501,
} = {}) {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const preset = CAPTURE_DEPTH_PRESETS[depthKey] || CAPTURE_DEPTH_PRESETS.mid;
  const targetLon = Number(lon);
  const targetLat = Number(lat);

  const s0 = flowField && Number.isFinite(targetLon) && Number.isFinite(targetLat)
    ? flowField.sampleAt(targetLon, targetLat)
    : { active: false };

  if (!s0 || !s0.active) {
    return {
      valid: false,
      reason: "Selected point is outside the modeled Teton Valley / Jackson Hole valley-floor aquifer.",
      lon: targetLon,
      lat: targetLat,
      depthKey: preset.key,
      depthFt: preset.depthFt,
      computeMs: 0,
      weightGrid: null,
      cellAreaM2: 0,
      meanAdvLengthM: 0,
      riverAttenPct: 0,
      weightAt: () => 0,
      classifyPoint: () => ({ inZone: false, tier: 0, travelDays: Infinity, travelYears: Infinity }),
    };
  }

  const scratch3d = new Float64Array(3);
  let usedFallbackFromDryShallow = false;

  // Check whether 3D level is saturated at the target point
  let has3dAtStart = false;
  if (flowField3d && typeof flowField3d._sampleLevelFast === "function") {
    has3dAtStart = flowField3d._sampleLevelFast(preset.levelIdx, targetLon, targetLat, scratch3d);
    if (!has3dAtStart && preset.key === "shallow") {
      usedFallbackFromDryShallow = true;
    }
  }

  // Unified velocity sampler returning { active, vxMday, vyMday, speedMday, geolClass, streamCode }
  function sampleVelocity(pLon, pLat) {
    const s2d = flowField.sampleAt(pLon, pLat);
    if (!s2d || !s2d.active) return null;
    if (flowField3d && typeof flowField3d._sampleLevelFast === "function") {
      if (flowField3d._sampleLevelFast(preset.levelIdx, pLon, pLat, scratch3d)) {
        const vxM = scratch3d[0] * CM_TO_M;
        const vyM = scratch3d[1] * CM_TO_M;
        const spdM = scratch3d[2] * CM_TO_M;
        if (spdM > 1e-5) {
          return {
            active: true,
            vxMday: vxM,
            vyMday: vyM,
            speedMday: spdM,
            geolClass: s2d.geolClass,
            streamCode: s2d.streamCode,
          };
        }
      }
    }
    const scale = preset.speedFallbackScale;
    const vxM = (Number(s2d.vxMDay ?? s2d.vxMday ?? (s2d.vxCmDay * CM_TO_M)) || 0) * scale;
    const vyM = (Number(s2d.vyMDay ?? s2d.vyMday ?? (s2d.vyCmDay * CM_TO_M)) || 0) * scale;
    const spdM = Math.hypot(vxM, vyM);
    return {
      active: true,
      vxMday: vxM,
      vyMday: vyM,
      speedMday: spdM,
      geolClass: s2d.geolClass,
      streamCode: s2d.streamCode,
    };
  }

  const v0 = sampleVelocity(targetLon, targetLat);
  const speedFtDay0 = v0 ? v0.speedMday * M_TO_FT : (Number(s0.speedFtDay) || 0);
  // Forward flow direction (degrees CW from North), then add 180° for "where water comes FROM"
  const forwardAzDeg = v0 && v0.speedMday > 1e-6
    ? ((Math.atan2(v0.vxMday, v0.vyMday) * RAD_TO_DEG) + 360) % 360
    : Number(s0.azimuthDeg) || 180;
  const flowFromDeg = (forwardAzDeg + 180) % 360;
  const flowFromCompass = degToCompass16(flowFromDeg);
  const hydroInfo = getHydroClassInfo(s0.geolClass, flowField?.meta);

  const N = clamp(Math.floor(numParticles), 80, 480);
  const maxDays = Math.max(365, Math.round(maxYears * 365.25));
  const dt = clamp(Number(dtDays) || 5, 2, 10);
  const nSteps = Math.ceil(maxDays / dt);
  const rng = mulberry32(seed >>> 0);
  const randn = createGaussianRng(rng);

  const mLon0 = metersPerDegLon(targetLat);
  const mLat0 = metersPerDegLat(targetLat);

  // Record every step (dt = 5 days) so fast outwash cells are never skipped between samples
  const recordEvery = 1;
  const maxRecPerParticle = nSteps + 2;
  const recLon = new Float32Array(N * maxRecPerParticle);
  const recLat = new Float32Array(N * maxRecPerParticle);
  const recDay = new Uint16Array(N * maxRecPerParticle);
  const recAdvWt = new Float32Array(N * maxRecPerParticle);
  const recCount = new Uint16Array(N);
  const streamCaptureDepthFt = 150;

  let minLon = targetLon;
  let maxLon = targetLon;
  let minLat = targetLat;
  let maxLat = targetLat;

  const reachMaxM = [0, 0, 0]; // 1yr, 5yr, 15yr
  let boundaryOrigins = 0;
  let losingRiverOrigins = 0;
  let totalAdvDist = 0;
  let totalAttenAdvDist = 0;
  const flowlines = [];
  const flowlineStep = Math.max(1, Math.floor(N / 32));

  for (let i = 0; i < N; i++) {
    // Even angular seed ring around wellhead capture radius (20..65 m)
    const ang = ((i + rng() * 0.5) / N) * Math.PI * 2;
    const radM = 18 + Math.sqrt(rng()) * 48;
    let pLon = targetLon + (Math.cos(ang) * radM) / mLon0;
    let pLat = targetLat + (Math.sin(ang) * radM) / mLat0;

    const baseIdx = i * maxRecPerParticle;
    let kRec = 0;
    recLon[baseIdx] = pLon;
    recLat[baseIdx] = pLat;
    recDay[baseIdx] = 0;
    recAdvWt[baseIdx] = 0;
    kRec = 1;

    const keepLine = (i % flowlineStep) === 0 && flowlines.length < 32;
    const linePts = keepLine ? [[pLon, pLat, 0]] : null;

    let day = 0;
    let surv = 1.0;
    let particleTouchedLosing = false;
    for (let step = 1; step <= nSteps; step++) {
      const v1 = sampleVelocity(pLon, pLat);
      if (!v1 || v1.speedMday < 0.005) {
        boundaryOrigins++;
        break;
      }

      // Reverse velocity (-vx, -vy) to step UPGRADIENT
      const mLon = metersPerDegLon(pLat);
      const mLat = metersPerDegLat(pLat);
      const bvx1 = -v1.vxMday;
      const bvy1 = -v1.vyMday;

      // RK2 midpoint
      const midLon = pLon + (bvx1 * dt * 0.5) / mLon;
      const midLat = pLat + (bvy1 * dt * 0.5) / mLat;
      const v2 = sampleVelocity(midLon, midLat) || v1;
      const bvx = -v2.vxMday;
      const bvy = -v2.vyMday;
      const spd = Math.hypot(bvx, bvy);
      if (spd < 0.005) {
        boundaryOrigins++;
        break;
      }

      const ux = bvx / spd;
      const uy = bvy / spd;
      const ds = spd * dt;

      // Realistic aquifer macro-dispersivity scaled by geology class
      // (broad enough to capture areal facilities like aprons/lagoons encoded as single points)
      const isFine = v2.geolClass === 3 || v2.geolClass === 4 || v2.geolClass === 6;
      const alphaL = isFine ? 12.0 : 20.0;
      const alphaT = isFine ? 5.0 : 8.5;
      const sigmaL = Math.sqrt(2.0 * alphaL * ds);
      const sigmaT = Math.sqrt(2.0 * alphaT * ds) + 0.25 * Math.sqrt(dt);

      const dL = ds + randn() * sigmaL;
      const dT = randn() * sigmaT;

      let dxM = ux * dL - uy * dT;
      let dyM = uy * dL + ux * dT;

      let nextLon = pLon + dxM / mLon;
      let nextLat = pLat + dyM / mLat;
      let checkNext = flowField.sampleAt(nextLon, nextLat);
      if (!checkNext || !checkNext.active) {
        // Reflect transverse dispersion off canyon/margin boundary before stopping particle
        dxM = ux * ds;
        dyM = uy * ds;
        nextLon = pLon + dxM / mLon;
        nextLat = pLat + dyM / mLat;
        checkNext = flowField.sampleAt(nextLon, nextLat);
        if (!checkNext || !checkNext.active) {
          boundaryOrigins++;
          break;
        }
      }

      pLon = nextLon;
      pLat = nextLat;
      day = step * dt;

      // Per-particle river/sink survival attenuation after >60 d (step > 12)
      const sc = checkNext.streamCode;
      if (step > 12) {
        if (sc === 6) {
          surv = Math.min(surv, 0.35);
        }
        if (preset.depthFt <= streamCaptureDepthFt && (sc === 4 || sc === 5)) {
          surv *= 0.85;
        }
      }
      const effAdvDist = ds * surv;
      totalAdvDist += ds;
      totalAttenAdvDist += effAdvDist;

      if (pLon < minLon) minLon = pLon;
      if (pLon > maxLon) maxLon = pLon;
      if (pLat < minLat) minLat = pLat;
      if (pLat > maxLat) maxLat = pLat;

      const distM = Math.hypot((pLon - targetLon) * mLon0, (pLat - targetLat) * mLat0);
      if (day <= 365 && distM > reachMaxM[0]) reachMaxM[0] = distM;
      if (day <= 1825 && distM > reachMaxM[1]) reachMaxM[1] = distM;
      if (distM > reachMaxM[2]) reachMaxM[2] = distM;

      if (step % recordEvery === 0 && kRec < maxRecPerParticle) {
        recLon[baseIdx + kRec] = pLon;
        recLat[baseIdx + kRec] = pLat;
        recDay[baseIdx + kRec] = Math.min(65535, Math.round(day));
        recAdvWt[baseIdx + kRec] = effAdvDist;
        kRec++;
      }
      if (linePts && (step % 36 === 0 || step === nSteps)) {
        linePts.push([pLon, pLat, day]);
      }

      // Track losing-river influence without artificially blocking underflow across the reach
      if (sc === 6 && day > 60 && !particleTouchedLosing) {
        losingRiverOrigins++;
        particleTouchedLosing = true;
      }
    }

    recCount[i] = kRec;
    if (linePts && linePts.length >= 2) {
      // Reverse so flowline runs FROM upgradient recharge -> INTO user's well
      linePts.reverse();
      flowlines.push(linePts);
    }
  }

  // Build local 110 m raster grid covering the capture zone with comfortable padding
  const cellM = 110;
  const padM = 380;
  const gMinLon = minLon - padM / mLon0;
  const gMaxLon = maxLon + padM / mLon0;
  const gMinLat = minLat - padM / mLat0;
  const gMaxLat = maxLat + padM / mLat0;

  const spanXM = Math.max(cellM * 6, (gMaxLon - gMinLon) * mLon0);
  const spanYM = Math.max(cellM * 6, (gMaxLat - gMinLat) * mLat0);
  const nx = clamp(Math.ceil(spanXM / cellM), 12, 220);
  const ny = clamp(Math.ceil(spanYM / cellM), 12, 220);
  const nPix = nx * ny;
  const dLon = (gMaxLon - gMinLon) / nx;
  const dLat = (gMaxLat - gMinLat) / ny;
  const cellAreaM2 = (dLon * mLon0) * (dLat * mLat0);

  // Per-tier visitation density + minimum travel day + advection-path-length density
  const hits1 = new Float32Array(nPix);
  const hits5 = new Float32Array(nPix);
  const hits15 = new Float32Array(nPix);
  const rawAdvLen = new Float32Array(nPix);
  const minDayGrid = new Uint16Array(nPix);
  minDayGrid.fill(65535);

  for (let i = 0; i < N; i++) {
    const baseIdx = i * maxRecPerParticle;
    const cnt = recCount[i];
    for (let k = 0; k < cnt; k++) {
      const lonP = recLon[baseIdx + k];
      const latP = recLat[baseIdx + k];
      const d = recDay[baseIdx + k];
      const c = clamp(Math.floor((lonP - gMinLon) / dLon), 0, nx - 1);
      const r = clamp(Math.floor((gMaxLat - latP) / dLat), 0, ny - 1);
      const idx = r * nx + c;
      if (d < minDayGrid[idx]) minDayGrid[idx] = d;
      if (d <= 365) hits1[idx] += 1;
      if (d <= 1825) hits5[idx] += 1;
      hits15[idx] += 1;
      rawAdvLen[idx] += recAdvWt[baseIdx + k];
    }
  }

  // Smooth visitation grids (2-pass separable 3x3 Gaussian blur [1,2,1]/4)
  // so capture zones form organic, continuous, gap-free hydrogeologic envelopes
  function smoothField(src) {
    const tmp = new Float32Array(nPix);
    const dst = new Float32Array(nPix);
    for (let pass = 0; pass < 2; pass++) {
      const inp = pass === 0 ? src : dst;
      for (let r = 0; r < ny; r++) {
        const ro = r * nx;
        for (let c = 0; c < nx; c++) {
          const l = c > 0 ? inp[ro + c - 1] : 0;
          const m = inp[ro + c];
          const rt = c + 1 < nx ? inp[ro + c + 1] : 0;
          tmp[ro + c] = (l + 2 * m + rt) * 0.25;
        }
      }
      for (let r = 0; r < ny; r++) {
        const ro = r * nx;
        for (let c = 0; c < nx; c++) {
          const u = r > 0 ? tmp[ro - nx + c] : 0;
          const m = tmp[ro + c];
          const dn = r + 1 < ny ? tmp[ro + nx + c] : 0;
          dst[ro + c] = (u + 2 * m + dn) * 0.25;
        }
      }
    }
    return dst;
  }

  const sm1 = smoothField(hits1);
  const sm5 = smoothField(hits5);
  const sm15 = smoothField(hits15);
  // Integral-preserving 2-pass [1,2,1]/4 smoothed advection-path-density weightGrid (m^-1)
  const smAdvLen = smoothField(rawAdvLen);
  const weightGrid = new Float32Array(nPix);
  const invWeightNorm = cellAreaM2 > 0 ? 1 / (N * cellAreaM2) : 0;
  for (let p = 0; p < nPix; p++) {
    weightGrid[p] = smAdvLen[p] * invWeightNorm;
  }
  const meanAdvLengthM = N > 0 ? totalAdvDist / N : 0;
  const riverAttenPct =
    totalAdvDist > 0 ? clamp(((totalAdvDist - totalAttenAdvDist) / totalAdvDist) * 100, 0, 100) : 0;

  // Stamp the wellhead cell itself into tier 1 so the origin is always enclosed cleanly
  const c0 = clamp(Math.floor((targetLon - gMinLon) / dLon), 0, nx - 1);
  const r0 = clamp(Math.floor((gMaxLat - targetLat) / dLat), 0, ny - 1);
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      const rr = r0 + dr;
      const cc = c0 + dc;
      if (rr >= 0 && rr < ny && cc >= 0 && cc < nx) {
        const idx = rr * nx + cc;
        sm1[idx] = Math.max(sm1[idx], 1.5);
        sm5[idx] = Math.max(sm5[idx], 1.5);
        sm15[idx] = Math.max(sm15[idx], 1.5);
        if (minDayGrid[idx] === 65535) minDayGrid[idx] = 30;
      }
    }
  }

  // Classify each cell into discrete tier grid: 0=outside, 1=15yr, 2=5yr, 3=1yr
  // Preserve direct particle hits so 2-pass smoothing never erases valid sparse corridor hits
  const threshold = 0.22;
  const thresholdOuter = 0.12;
  const tierGrid = new Uint8Array(nPix);
  let cells1 = 0;
  let cells5 = 0;
  let cells15 = 0;
  for (let p = 0; p < nPix; p++) {
    if (sm1[p] >= threshold || hits1[p] >= 2) {
      tierGrid[p] = 3;
      cells1++;
      cells5++;
      cells15++;
    } else if (sm5[p] >= threshold || hits5[p] >= 2) {
      tierGrid[p] = 2;
      cells5++;
      cells15++;
    } else if (sm15[p] >= thresholdOuter || hits15[p] >= 1) {
      tierGrid[p] = 1;
      cells15++;
    }
  }

  // Estimate smoothed travel days for any grid cell (falling back to nearest populated neighbor or distance/speed)
  function estimateCellDays(c, r, tierCode) {
    const idx = r * nx + c;
    if (minDayGrid[idx] < 65535) return minDayGrid[idx];
    let best = 65535;
    for (let dr = -2; dr <= 2; dr++) {
      const rr = r + dr;
      if (rr < 0 || rr >= ny) continue;
      for (let dc = -2; dc <= 2; dc++) {
        const cc = c + dc;
        if (cc < 0 || cc >= nx) continue;
        const d = minDayGrid[rr * nx + cc];
        if (d < best) best = d;
      }
    }
    if (best < 65535) return best;
    return tierCode === 3 ? 180 : tierCode === 2 ? 900 : 3200;
  }

  function classifyPoint(pLon, pLat) {
    const distM = Math.hypot((pLon - targetLon) * mLon0, (pLat - targetLat) * mLat0);
    if (pLon < gMinLon || pLon > gMaxLon || pLat < gMinLat || pLat > gMaxLat) {
      return { inZone: false, tier: 0, travelDays: Infinity, travelYears: Infinity, distanceMi: distM * M_TO_MI };
    }
    const c = clamp(Math.floor((pLon - gMinLon) / dLon), 0, nx - 1);
    const r = clamp(Math.floor((gMaxLat - pLat) / dLat), 0, ny - 1);
    let code = tierGrid[r * nx + c];

    // Small 1-cell (~110 m) tolerance so sources sitting right on the edge of the capture polygon are caught
    if (code === 0) {
      for (let dr = -1; dr <= 1; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= ny) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const cc = c + dc;
          if (cc < 0 || cc >= nx) continue;
          const nb = tierGrid[rr * nx + cc];
          if (nb > code) code = nb;
        }
      }
    }

    if (code === 0) {
      return { inZone: false, tier: 0, travelDays: Infinity, travelYears: Infinity, distanceMi: distM * M_TO_MI };
    }
    // Map tierGrid code (3=1yr, 2=5yr, 1=15yr) -> user-facing tier (1=1yr, 2=5yr, 3=15yr)
    const userTier = code === 3 ? 1 : code === 2 ? 2 : 3;
    const travelDays = estimateCellDays(c, r, code);
    return {
      inZone: true,
      tier: userTier,
      travelDays,
      travelYears: travelDays / 365.25,
      distanceMi: distM * M_TO_MI,
    };
  }

  function weightAt(pLon, pLat) {
    if (pLon < gMinLon || pLon > gMaxLon || pLat < gMinLat || pLat > gMaxLat) {
      return 0;
    }
    const c = clamp(Math.floor((pLon - gMinLon) / dLon), 0, nx - 1);
    const r = clamp(Math.floor((gMaxLat - pLat) / dLat), 0, ny - 1);
    const w = weightGrid[r * nx + c];
    if (w > 0) return w;
    if (classifyPoint(pLon, pLat).inZone) {
      let maxNb = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= ny) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const cc = c + dc;
          if (cc < 0 || cc >= nx) continue;
          const nw = weightGrid[rr * nx + cc];
          if (nw > maxNb) maxNb = nw;
        }
      }
      return 0.4 * maxNb;
    }
    return 0;
  }

  const computeMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;

  return {
    valid: true,
    lon: targetLon,
    lat: targetLat,
    depthKey: preset.key,
    depthFt: preset.depthFt,
    depthLabel: preset.label,
    usedFallbackFromDryShallow,
    waterTableDepthFt: Number(s0.vadoseFt) || 0,
    groundFt: Number(s0.groundFt) || 0,
    wtFt: Number(s0.wtFt) || 0,
    speedFtDay: speedFtDay0,
    forwardAzDeg,
    flowFromDeg,
    flowFromCompass,
    geolLabel: hydroInfo?.label || "Alluvial Aquifer",
    geolClass: Number(s0.geolClass) || 0,
    isMountainFlank: Number(s0.geolClass) === 6 || (Number(s0.groundFt) || 0) > 7415,
    boundaryOriginPct: Math.round((boundaryOrigins / N) * 100),
    losingRiverOriginPct: Math.round((losingRiverOrigins / N) * 100),
    weightGrid,
    cellAreaM2,
    meanAdvLengthM,
    riverAttenPct,
    weightAt,
    zone1YrAcres: cells1 * cellAreaM2 * SQ_M_TO_ACRES,
    zone5YrAcres: cells5 * cellAreaM2 * SQ_M_TO_ACRES,
    zone15YrAcres: cells15 * cellAreaM2 * SQ_M_TO_ACRES,
    zone1YrSqMi: cells1 * cellAreaM2 * SQ_M_TO_SQ_MI,
    zone5YrSqMi: cells5 * cellAreaM2 * SQ_M_TO_SQ_MI,
    zone15YrSqMi: cells15 * cellAreaM2 * SQ_M_TO_SQ_MI,
    reach1YrMi: reachMaxM[0] * M_TO_MI,
    reach5YrMi: reachMaxM[1] * M_TO_MI,
    reach15YrMi: reachMaxM[2] * M_TO_MI,
    grid: {
      nx,
      ny,
      west: gMinLon,
      east: gMaxLon,
      south: gMinLat,
      north: gMaxLat,
      tierGrid,
    },
    flowlines,
    computeMs,
    classifyPoint,
  };
}

/**
 * Intersect verified regulatory sources (verified_sources.geojson) with the
 * computed upgradient capture zone, ranking active potential threats by travel time.
 */
export function evaluateUpgradientSources(analysis, sourcesGeojson) {
  const empty = {
    activeSources: [],
    mitigatedSources: [],
    counts: { total: 0, tier1: 0, tier2: 0, tier3: 0, mitigated: 0 },
    contaminantTags: [],
    highlightIds: new Set(),
  };
  if (!analysis || !analysis.valid || !sourcesGeojson || !Array.isArray(sourcesGeojson.features)) {
    return empty;
  }

  const activeSources = [];
  const mitigatedSources = [];
  const contamSet = new Set();
  const highlightIds = new Set();

  for (const feat of sourcesGeojson.features) {
    const geom = feat?.geometry;
    if (!geom || geom.type !== "Point" || !Array.isArray(geom.coordinates) || geom.coordinates.length < 2) {
      continue;
    }
    const [sLon, sLat] = geom.coordinates;
    const hit = analysis.classifyPoint(Number(sLon), Number(sLat));
    if (!hit.inZone) continue;

    const p = feat.properties || {};
    const statusStr = String(p.status || "").toLowerCase();
    const isResolved =
      Boolean(p.date_resolved || p.resolved_year) &&
      !p.legacy_plume_active &&
      !statusStr.includes("open") &&
      !statusStr.includes("active") &&
      !statusStr.includes("authorized");

    const contams = Array.isArray(p.contaminants) ? p.contaminants.map((c) => String(c).toLowerCase()) : [];
    const entry = {
      id: p.id || p.permit_id || p.name || `${sLon},${sLat}`,
      name: p.name || "Public-Record Regulatory Site",
      category: p.category || p.source_type || "site",
      sourceType: p.source_type || "",
      agency: p.source_agency || "",
      status: p.status || (isResolved ? "Resolved" : "Active"),
      loadTier: p.load_tier || "",
      subtype: p.subtype || "",
      nWellsMerged: p.n_wells_merged != null ? Number(p.n_wells_merged) : null,
      permitNo: p.permit_no || "",
      weight: typeof analysis.weightAt === "function" ? analysis.weightAt(Number(sLon), Number(sLat)) : 0,
      contaminants: contams,
      tier: hit.tier,
      travelDays: hit.travelDays,
      travelYears: hit.travelYears,
      travelLabel: formatTravelTime(hit.travelDays),
      distanceMi: hit.distanceMi,
      lon: Number(sLon),
      lat: Number(sLat),
      isResolved,
      feature: feat,
    };

    if (isResolved) {
      mitigatedSources.push(entry);
    } else {
      activeSources.push(entry);
      highlightIds.add(entry.id);
      for (const c of contams) contamSet.add(c);
    }
  }

  activeSources.sort((a, b) => a.tier - b.tier || a.travelDays - b.travelDays || a.distanceMi - b.distanceMi);
  mitigatedSources.sort((a, b) => a.travelDays - b.travelDays);

  let tier1 = 0;
  let tier2 = 0;
  let tier3 = 0;
  for (const s of activeSources) {
    if (s.tier === 1) tier1++;
    else if (s.tier === 2) tier2++;
    else tier3++;
  }

  return {
    activeSources,
    mitigatedSources,
    counts: {
      total: activeSources.length,
      tier1,
      tier2,
      tier3,
      mitigated: mitigatedSources.length,
    },
    contaminantTags: Array.from(contamSet),
    highlightIds,
  };
}

/**
 * Leaflet canvas overlay that renders the 1-yr / 5-yr / 15-yr upgradient capture zones,
 * marching-squares outlines, animated flowlines into the user's location, upgradient source
 * highlight rings, and the user's location pin.
 */
export function createCaptureZoneOverlay(map) {
  if (!map || typeof L === "undefined") {
    return {
      setAnalysis: () => {},
      setUpgradientSeptics: () => {},
      setShowSeptics: () => {},
      clear: () => {},
      setActive: () => {},
      destroy: () => {},
    };
  }

  let canvas = null;
  let ctx = null;
  let offCanvas = null;
  let offCtx = null;
  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let active = false;
  let isInteracting = false;
  let rafId = null;
  let currentAnalysis = null;
  let currentUpgradient = null;
  let currentUpgradientSeptics = [];
  let showSeptics = true;
  let animPhase = 0;
  let lastFrameMs = 0;

  function syncLayout() {
    if (!canvas || !map) return;
    const size = map.getSize();
    cssW = Math.max(1, Math.round(size.x));
    cssH = Math.max(1, Math.round(size.y));
    dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    const pw = Math.round(cssW * dpr);
    const ph = Math.round(cssH * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    const topLeft = map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(canvas, topLeft);
  }

  function clearCanvas() {
    if (!ctx || !canvas) return;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
    canvas.style.visibility = "hidden";
  }

  function rebuildOffscreen(analysis) {
    if (!analysis || !analysis.valid || !analysis.grid) {
      offCanvas = null;
      offCtx = null;
      return;
    }
    const { nx, ny, tierGrid } = analysis.grid;
    if (!offCanvas) {
      offCanvas = document.createElement("canvas");
      offCtx = offCanvas.getContext("2d");
    }
    offCanvas.width = nx;
    offCanvas.height = ny;
    const img = offCtx.createImageData(nx, ny);
    const data = img.data;

    // tierGrid codes: 1 = 15yr (blue), 2 = 5yr (amber), 3 = 1yr (crimson)
    const rgbaByCode = [
      null,
      CAPTURE_TIERS[2].fillRgba,
      CAPTURE_TIERS[1].fillRgba,
      CAPTURE_TIERS[0].fillRgba,
    ];

    for (let p = 0; p < tierGrid.length; p++) {
      const code = tierGrid[p];
      if (!code) continue;
      const c = rgbaByCode[code];
      const o = p * 4;
      data[o] = c[0];
      data[o + 1] = c[1];
      data[o + 2] = c[2];
      data[o + 3] = c[3];
    }
    offCtx.putImageData(img, 0, 0);
  }

  function interpEdge(edge, c, r, v00, v10, v11, v01, iso) {
    const frac = (a, b) => {
      const den = b - a;
      if (Math.abs(den) < 1e-6) return 0.5;
      return clamp((iso - a) / den, 0.08, 0.92);
    };
    if (edge === 0) return [c + frac(v00, v10), r];
    if (edge === 1) return [c + 1, r + frac(v10, v11)];
    if (edge === 2) return [c + frac(v01, v11), r + 1];
    return [c, r + frac(v00, v01)];
  }

  function drawContours(analysis, ptNW, ptSE) {
    const { nx, ny, tierGrid } = analysis.grid;
    const scaleX = (ptSE.x - ptNW.x) / nx;
    const scaleY = (ptSE.y - ptNW.y) / ny;
    const ox = ptNW.x + 0.5 * scaleX;
    const oy = ptNW.y + 0.5 * scaleY;

    const contourSpecs = [
      { thr: 1, iso: 0.5, color: CAPTURE_TIERS[2].strokeHex, width: 1.5, dash: [5, 4], halo: false },
      { thr: 2, iso: 1.5, color: CAPTURE_TIERS[1].strokeHex, width: 1.75, dash: null, halo: true },
      { thr: 3, iso: 2.5, color: CAPTURE_TIERS[0].strokeHex, width: 2.0, dash: null, halo: true },
    ];

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const spec of contourSpecs) {
      const segs = [];
      for (let r = 0; r < ny - 1; r++) {
        const ro = r * nx;
        const nro = ro + nx;
        for (let c = 0; c < nx - 1; c++) {
          const v00 = tierGrid[ro + c];
          const v10 = tierGrid[ro + c + 1];
          const v11 = tierGrid[nro + c + 1];
          const v01 = tierGrid[nro + c];
          const mask =
            (v00 >= spec.thr ? 8 : 0) |
            (v10 >= spec.thr ? 4 : 0) |
            (v11 >= spec.thr ? 2 : 0) |
            (v01 >= spec.thr ? 1 : 0);
          if (mask === 0 || mask === 15) continue;
          const edges = MS_EDGES[mask];
          for (let e = 0; e < edges.length; e += 2) {
            const pA = interpEdge(edges[e], c, r, v00, v10, v11, v01, spec.iso);
            const pB = interpEdge(edges[e + 1], c, r, v00, v10, v11, v01, spec.iso);
            segs.push(ox + pA[0] * scaleX, oy + pA[1] * scaleY, ox + pB[0] * scaleX, oy + pB[1] * scaleY);
          }
        }
      }
      if (!segs.length) continue;
      ctx.beginPath();
      for (let s = 0; s < segs.length; s += 4) {
        ctx.moveTo(segs[s], segs[s + 1]);
        ctx.lineTo(segs[s + 2], segs[s + 3]);
      }
      ctx.setLineDash(spec.dash || []);
      if (spec.halo) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
        ctx.lineWidth = spec.width + 1.4;
        ctx.stroke();
      }
      ctx.strokeStyle = spec.color;
      ctx.lineWidth = spec.width;
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }

  function drawTargetPin(x, y, label, coordText = "") {
    ctx.save();
    // Crosshair arms
    ctx.strokeStyle = "rgba(24, 34, 42, 0.72)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(x - 13, y);
    ctx.lineTo(x - 6.5, y);
    ctx.moveTo(x + 6.5, y);
    ctx.lineTo(x + 13, y);
    ctx.moveTo(x, y - 13);
    ctx.lineTo(x, y - 6.5);
    ctx.moveTo(x, y + 6.5);
    ctx.lineTo(x, y + 13);
    ctx.stroke();

    // High-contrast circular pin
    ctx.beginPath();
    ctx.arc(x, y, 7.2, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = "#145374";
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(x, y, 2.8, 0, Math.PI * 2);
    ctx.fillStyle = "#145374";
    ctx.fill();

    if (label) {
      const titleFont = '700 11px ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      const subFont = '500 9.8px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      ctx.font = titleFont;
      const tw1 = ctx.measureText(label).width;
      let tw2 = 0;
      if (coordText) {
        ctx.font = subFont;
        tw2 = ctx.measureText(coordText).width;
      }
      const padX = 7;
      const boxW = Math.max(tw1, tw2) + padX * 2;
      const boxH = coordText ? 31 : 20;
      let lx = x + 13;
      if (lx + boxW > cssW - 8 && x - 13 - boxW >= 8) {
        lx = x - 13 - boxW;
      }
      lx = clamp(lx, 8, Math.max(8, cssW - boxW - 8));
      const ly = clamp(y - boxH / 2, 8, Math.max(8, cssH - boxH - 8));
      ctx.fillStyle = "rgba(255, 255, 255, 0.95)";
      ctx.strokeStyle = "rgba(20, 83, 116, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") {
        ctx.roundRect(lx, ly, boxW, boxH, 4);
      } else {
        ctx.rect(lx, ly, boxW, boxH);
      }
      ctx.fill();
      ctx.stroke();
      ctx.textBaseline = "middle";
      ctx.font = titleFont;
      ctx.fillStyle = "#122633";
      if (coordText) {
        ctx.fillText(label, lx + padX, ly + 10);
        ctx.font = subFont;
        ctx.fillStyle = "#434a46";
        ctx.fillText(coordText, lx + padX, ly + 22.5);
      } else {
        ctx.fillText(label, lx + padX, ly + boxH / 2);
      }
    }
    ctx.restore();
  }

  function drawFrame() {
    if (!ctx || !canvas || !active || !currentAnalysis || isInteracting) {
      return;
    }
    syncLayout();
    canvas.style.visibility = "visible";

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const coordDigits = cssW < 480 ? 3 : 4;

    if (!currentAnalysis.valid) {
      if (Number.isFinite(currentAnalysis.lat) && Number.isFinite(currentAnalysis.lon)) {
        const tgt = map.latLngToContainerPoint([currentAnalysis.lat, currentAnalysis.lon]);
        drawTargetPin(tgt.x, tgt.y, "Outside aquifer", formatLatLonCompass(currentAnalysis.lat, currentAnalysis.lon, coordDigits));
      }
      ctx.restore();
      return;
    }

    const g = currentAnalysis.grid;
    const ptNW = map.latLngToContainerPoint([g.north, g.west]);
    const ptSE = map.latLngToContainerPoint([g.south, g.east]);
    const drawW = ptSE.x - ptNW.x;
    const drawH = ptSE.y - ptNW.y;

    // 1. Soft filled time-of-travel zones
    if (offCanvas && drawW > 0 && drawH > 0) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offCanvas, ptNW.x, ptNW.y, drawW, drawH);
      ctx.restore();
      drawContours(currentAnalysis, ptNW, ptSE);
    }

    // 2. Subtle curved upgradient streamlines + animated pulses flowing TOWARD user's well
    const lines = currentAnalysis.flowlines || [];
    if (lines.length) {
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let li = 0; li < lines.length; li++) {
        const pts = lines[li];
        if (!pts || pts.length < 2) continue;
        const scr = pts.map(([lo, la]) => map.latLngToContainerPoint([la, lo]));
        ctx.beginPath();
        ctx.moveTo(scr[0].x, scr[0].y);
        for (let k = 1; k < scr.length; k++) {
          ctx.lineTo(scr[k].x, scr[k].y);
        }
        ctx.strokeStyle = "rgba(20, 68, 94, 0.24)";
        ctx.lineWidth = 1.15;
        ctx.stroke();

        // Moving water pulse traveling from upgradient origin (idx 0) -> user's well (last idx)
        const frac = (animPhase + (li * 0.37) % 1) % 1;
        const segFloat = frac * (scr.length - 1);
        const idx = Math.min(scr.length - 2, Math.floor(segFloat));
        const t = segFloat - idx;
        const px = scr[idx].x + (scr[idx + 1].x - scr[idx].x) * t;
        const py = scr[idx].y + (scr[idx + 1].y - scr[idx].y) * t;
        ctx.beginPath();
        ctx.arc(px, py, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(20, 83, 116, 0.72)";
        ctx.fill();
      }
      ctx.restore();
    }

    // 2.5. Upgradient septic / unsewered parcel markers inside capture zone (tier > 0)
    if (showSeptics && currentUpgradientSeptics.length > 0) {
      ctx.save();
      for (let i = 0; i < currentUpgradientSeptics.length; i++) {
        const s = currentUpgradientSeptics[i];
        if (!s || !(s.tier > 0)) continue;
        const sp = map.latLngToContainerPoint([s.lat, s.lon]);
        if (sp.x < -8 || sp.x > cssW + 8 || sp.y < -8 || sp.y > cssH + 8) continue;
        if (s.kind === "permitted") {
          const rad = s.tier === 1 ? 3.2 : 2.4;
          const alpha = s.tier === 1 ? 0.80 : s.tier === 2 ? 0.62 : 0.42;
          ctx.beginPath();
          ctx.arc(sp.x, sp.y, rad, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(168, 74, 40, ${alpha})`;
          ctx.fill();
          ctx.strokeStyle = `rgba(247, 246, 242, ${(alpha * 0.92).toFixed(2)})`;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        } else {
          const alpha = s.tier === 1 ? 0.88 : s.tier === 2 ? 0.68 : 0.48;
          ctx.beginPath();
          ctx.arc(sp.x, sp.y, 2.2, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(247, 246, 242, ${alpha})`;
          ctx.fill();
          ctx.strokeStyle = `rgba(158, 107, 36, ${alpha})`;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // 3. Highlight rings around active verified regulatory sources inside the capture zone
    const upSources = currentUpgradient?.activeSources || [];
    for (let i = 0; i < upSources.length; i++) {
      const s = upSources[i];
      const sp = map.latLngToContainerPoint([s.lat, s.lon]);
      if (sp.x < -18 || sp.x > cssW + 18 || sp.y < -18 || sp.y > cssH + 18) continue;
      const tierColor = s.tier === 1 ? "#c93b2b" : s.tier === 2 ? "#c76e0a" : "#1f6185";
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, 9.5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.lineWidth = 3.2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(sp.x, sp.y, 9.0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 255, 255, 0.22)";
      ctx.fill();
      ctx.strokeStyle = tierColor;
      ctx.lineWidth = 2.0;
      ctx.stroke();

      // Inner diamond badge on sanitary UIC / WWTP facilities to distinguish from domestic septics
      const st = String(s.sourceType || "").toLowerCase();
      const isSanitaryFac =
        st === "uic_5d" ||
        st === "uic_5f" ||
        st === "commercial_septic" ||
        st === "commercial_septic_nov" ||
        s.category === "wwtp" ||
        s.id === "wypdes_WY0095320";
      if (isSanitaryFac) {
        const d = 3.5;
        ctx.beginPath();
        ctx.moveTo(sp.x, sp.y - d);
        ctx.lineTo(sp.x + d, sp.y);
        ctx.lineTo(sp.x, sp.y + d);
        ctx.lineTo(sp.x - d, sp.y);
        ctx.closePath();
        ctx.fillStyle = tierColor;
        ctx.fill();
        ctx.strokeStyle = "#f7f6f2";
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
    }

    // 4. Target well / home pin with on-map lat/lon coordinates
    const tgt = map.latLngToContainerPoint([currentAnalysis.lat, currentAnalysis.lon]);
    drawTargetPin(tgt.x, tgt.y, "Your Location", formatLatLonCompass(currentAnalysis.lat, currentAnalysis.lon, coordDigits));

    ctx.restore();
  }

  function tick(now) {
    if (!active || !currentAnalysis || !currentAnalysis.valid) {
      rafId = null;
      return;
    }
    const dtSec = lastFrameMs ? Math.min(0.1, (now - lastFrameMs) / 1000) : 0.016;
    lastFrameMs = now;
    animPhase = (animPhase + dtSec * 0.22) % 1;
    if (!isInteracting) {
      drawFrame();
    }
    rafId = requestAnimationFrame(tick);
  }

  function syncLoop() {
    if (active && currentAnalysis && currentAnalysis.valid) {
      if (rafId === null) {
        lastFrameMs = 0;
        rafId = requestAnimationFrame(tick);
      }
    } else if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  const CaptureLayer = L.Layer.extend({
    onAdd(targetMap) {
      let flowPane = targetMap.getPane("flowPane");
      if (!flowPane) {
        flowPane = targetMap.createPane("flowPane");
        flowPane.style.zIndex = "395";
        flowPane.style.pointerEvents = "none";
      }
      canvas = L.DomUtil.create("canvas", "capture-zone-canvas");
      canvas.style.position = "absolute";
      canvas.style.top = "0";
      canvas.style.left = "0";
      canvas.style.pointerEvents = "none";
      canvas.style.zIndex = "5";
      canvas.style.visibility = "hidden";
      flowPane.appendChild(canvas);
      ctx = canvas.getContext("2d");

      targetMap.on("movestart zoomstart", onInteractStart);
      targetMap.on("moveend zoomend resize", onInteractEnd);
      syncLayout();
      if (active && currentAnalysis) {
        drawFrame();
        syncLoop();
      }
    },
    onRemove(targetMap) {
      targetMap.off("movestart zoomstart", onInteractStart);
      targetMap.off("moveend zoomend resize", onInteractEnd);
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (canvas && canvas.parentNode) {
        canvas.parentNode.removeChild(canvas);
      }
      canvas = null;
      ctx = null;
    },
  });

  function onInteractStart() {
    isInteracting = true;
    clearCanvas();
  }

  function onInteractEnd() {
    isInteracting = false;
    if (active && currentAnalysis) {
      drawFrame();
    }
  }

  const layer = new CaptureLayer();
  layer.addTo(map);

  return {
    setAnalysis(analysis, upgradient = null, opts = null) {
      const hasCoords = analysis && Number.isFinite(analysis.lat) && Number.isFinite(analysis.lon);
      currentAnalysis = hasCoords ? analysis : null;
      currentUpgradient = upgradient || null;
      if (opts && "upgradientSeptics" in opts) {
        currentUpgradientSeptics = Array.isArray(opts.upgradientSeptics) ? opts.upgradientSeptics : [];
      } else if (!hasCoords) {
        currentUpgradientSeptics = [];
      }
      if (opts && "showSeptics" in opts) {
        showSeptics = Boolean(opts.showSeptics);
      }
      if (currentAnalysis) {
        if (currentAnalysis.valid) {
          rebuildOffscreen(currentAnalysis);
        } else {
          offCanvas = null;
          offCtx = null;
        }
        if (active) {
          drawFrame();
          syncLoop();
        }
      } else {
        clearCanvas();
        syncLoop();
      }
    },
    setUpgradientSeptics(list) {
      currentUpgradientSeptics = Array.isArray(list) ? list : [];
      if (active && currentAnalysis) {
        drawFrame();
      }
    },
    setShowSeptics(flag) {
      showSeptics = Boolean(flag);
      if (active && currentAnalysis) {
        drawFrame();
      }
    },
    clear() {
      currentAnalysis = null;
      currentUpgradient = null;
      currentUpgradientSeptics = [];
      clearCanvas();
      syncLoop();
    },
    setActive(flag) {
      active = Boolean(flag);
      if (!active) {
        clearCanvas();
        syncLoop();
      } else if (currentAnalysis) {
        drawFrame();
        syncLoop();
      }
    },
    destroy() {
      active = false;
      clearCanvas();
      syncLoop();
      map.removeLayer(layer);
    },
  };
}
