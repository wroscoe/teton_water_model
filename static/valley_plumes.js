// Binary Decoder + Tablet-Safe Multi-Contaminant 3D Plume Canvas Engine for Leaflet
// Decodes Carbon's VPL1 (Tier 1 2026 full-res 360x480 8-bit init) & VPH2/VPH1 (Tier 2 lazy-loaded
// 1915-2036 per contaminant: VPH2-L1WS 180x240 4-bit anchored nibble-RLE + backward-compatible VPH1),
// composites with max-normalized exceedance dominance + Tufte diagonal weave + verified/holistic
// confidence stippling, and renders zero-freeze viewport-sized HiDPI canvas + viewport-clipped
// Marching Squares MCL contours in flowPane.

import { appUrl, hexToRgb } from "./shared.js";

const MERC_R = 6378137.0;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MAX_DPR = 2;
const MAX_ALPHA_U8 = 174; // <= 0.68 max opacity so basemap roads & parcels stay legible
const WEAVE_NORM_THRESHOLD = 0.35;
const CONTOUR_DEBOUNCE_MS = 100;
const TIER2_RAM_CAP_BYTES = 24 * 1024 * 1024; // 24 MiB Tier 2 cap keeps total JS TypedArray RAM < 35 MB on tablets
const DEFAULT_MIN_HIST_YEAR = 1915;
const MAX_SIM_YEAR = 2036;

const IS_LITTLE_ENDIAN = (() => {
  const u32 = new Uint32Array([0x0a0b0c0d]);
  return new Uint8Array(u32.buffer)[0] === 0x0d;
})();

function packRgba(r, g, b, a) {
  return IS_LITTLE_ENDIAN
    ? (((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0
    : (((r & 255) << 24) | ((g & 255) << 16) | ((b & 255) << 8) | (a & 255)) >>> 0;
}

export const CONTAMINANT_NAMES = Object.freeze([
  "nitrate",
  "pfas",
  "ammonia",
  "benzene",
  "pesticides",
  "ecoli",
]);

export const CONTAMINANT_DEFS = Object.freeze([
  Object.freeze({
    cid: 0,
    id: "nitrate",
    name: "Nitrate (NO₃-N)",
    shortLabel: "Nitrate",
    unit: "mg/L",
    color: "#a84a28",
    contourColor: "#6e2a12",
    weaveOffset: 0,
    defaultMin: 0.2,
    defaultMax: 40.0,
    defaultAdv: 2.0,
    defaultMcl: 10.0,
    mclLabel: "10 mg/L EPA MCL",
  }),
  Object.freeze({
    cid: 1,
    id: "pfas",
    name: "PFAS (PFOA+PFOS)",
    shortLabel: "PFAS",
    unit: "ppt",
    color: "#2b5c8f",
    contourColor: "#16395e",
    weaveOffset: 1,
    defaultMin: 0.2,
    defaultMax: 500.0,
    defaultAdv: 1.0,
    defaultMcl: 4.0,
    mclLabel: "4 ppt EPA MCL",
  }),
  Object.freeze({
    cid: 2,
    id: "ammonia",
    name: "Ammonia (NH₃-N)",
    shortLabel: "Ammonia",
    unit: "mg/L",
    color: "#b8821c",
    contourColor: "#754f09",
    weaveOffset: 2,
    defaultMin: 0.02,
    defaultMax: 50.0,
    defaultAdv: 0.1,
    defaultMcl: 0.5,
    mclLabel: "0.5 mg/L WY Class I",
  }),
  Object.freeze({
    cid: 3,
    id: "benzene",
    name: "Benzene (BTEX)",
    shortLabel: "Benzene",
    unit: "µg/L",
    color: "#8c2d52",
    contourColor: "#571430",
    weaveOffset: 3,
    defaultMin: 0.5,
    defaultMax: 2500.0,
    defaultAdv: 1.0,
    defaultMcl: 5.0,
    mclLabel: "5 µg/L EPA MCL",
  }),
  Object.freeze({
    cid: 4,
    id: "pesticides",
    name: "Pesticides (Turf/Ag)",
    shortLabel: "Pesticides",
    unit: "µg/L",
    color: "#4a7342",
    contourColor: "#294723",
    weaveOffset: 1,
    defaultMin: 0.01,
    defaultMax: 200.0,
    defaultAdv: 0.2,
    defaultMcl: 1.0,
    mclLabel: "1.0 µg/L TCD screening",
  }),
  Object.freeze({
    cid: 5,
    id: "ecoli",
    name: "E. coli / Pathogens",
    shortLabel: "E. coli",
    unit: "CFU/100mL",
    color: "#1d7a74",
    contourColor: "#0c4c48",
    weaveOffset: 2,
    defaultMin: 2.0,
    defaultMax: 5000.0,
    defaultAdv: 63.0,
    defaultMcl: 126.0,
    mclLabel: "126 CFU/100mL WY",
  }),
]);

export const HORIZON_DEFS = Object.freeze([
  Object.freeze({ idx: 0, id: "L1", label: "L1 Shallow (Water Table)", depthNote: "0–49 ft below WT" }),
  Object.freeze({ idx: 1, id: "L2", label: "L2 Mid Alluvium", depthNote: "L1 botm to −49.2 ft" }),
  Object.freeze({ idx: 2, id: "L3", label: "L3 Deep Alluvium", depthNote: "−49.2 to −114.8 ft" }),
  Object.freeze({ idx: 3, id: "WS", label: "Well-Screen Max (L1–L3)", depthNote: "Composite peak" }),
]);

export const HAZARD_BAND_TIERS = Object.freeze([
  Object.freeze({
    tier: 1,
    id: "trace",
    label: "Trace (< Advisory)",
    shortLabel: "Trace",
    color: "#6e93b5",
    rgb: Object.freeze([110, 147, 181]),
    alphaSolid: 122,
    alphaEstHi: 104,
    alphaEstLo: 56,
    opacity: 0.48,
  }),
  Object.freeze({
    tier: 2,
    id: "advisory",
    label: "Advisory (Adv – MCL)",
    shortLabel: "Advisory",
    color: "#e39d25",
    rgb: Object.freeze([227, 157, 37]),
    alphaSolid: 199,
    alphaEstHi: 178,
    alphaEstLo: 112,
    opacity: 0.78,
  }),
  Object.freeze({
    tier: 3,
    id: "mcl",
    label: "Exceeds MCL (1× – 3×)",
    shortLabel: "Exceeds MCL",
    color: "#c93b2b",
    rgb: Object.freeze([201, 59, 43]),
    alphaSolid: 219,
    alphaEstHi: 200,
    alphaEstLo: 138,
    opacity: 0.86,
  }),
  Object.freeze({
    tier: 4,
    id: "severe",
    label: "Severe Core (≥ 3× MCL)",
    shortLabel: "Severe Core",
    color: "#7a1638",
    rgb: Object.freeze([122, 22, 56]),
    alphaSolid: 235,
    alphaEstHi: 218,
    alphaEstLo: 160,
    opacity: 0.92,
  }),
]);

export const AMMONIA_HAZARD_BAND_TIERS = Object.freeze([
  Object.freeze({
    tier: 1,
    id: "trace",
    label: "Trace (< Advisory)",
    shortLabel: "Trace",
    color: "#72b8b0",
    rgb: Object.freeze([114, 184, 176]),
    alphaSolid: 122,
    alphaEstHi: 104,
    alphaEstLo: 56,
    opacity: 0.48,
  }),
  Object.freeze({
    tier: 2,
    id: "advisory",
    label: "Advisory (Adv – Class I)",
    shortLabel: "Advisory",
    color: "#1ca691",
    rgb: Object.freeze([28, 166, 145]),
    alphaSolid: 199,
    alphaEstHi: 178,
    alphaEstLo: 112,
    opacity: 0.78,
  }),
  Object.freeze({
    tier: 3,
    id: "mcl",
    label: "Exceeds Class I (1× – 3×)",
    shortLabel: "Exceeds Class I",
    color: "#0d746b",
    rgb: Object.freeze([13, 116, 107]),
    alphaSolid: 219,
    alphaEstHi: 200,
    alphaEstLo: 138,
    opacity: 0.86,
  }),
  Object.freeze({
    tier: 4,
    id: "severe",
    label: "Severe Core (≥ 3× Class I)",
    shortLabel: "Severe Core",
    color: "#064042",
    rgb: Object.freeze([6, 64, 66]),
    alphaSolid: 235,
    alphaEstHi: 218,
    alphaEstLo: 160,
    opacity: 0.92,
  }),
]);

const CID_BY_NAME = new Map(CONTAMINANT_DEFS.map((d) => [d.id, d.cid]));

function formatThresholdVal(v) {
  const num = Number(v);
  if (!Number.isFinite(num)) return "—";
  if (Math.abs(num - Math.round(num)) < 1e-3) {
    return Math.round(num).toLocaleString("en-US");
  }
  const rounded = Number(num.toPrecision(3));
  return String(rounded);
}

export function getHazardBandSpecs(contaminantIds = null, metaList = null) {
  const sourceList =
    Array.isArray(metaList) && metaList.length
      ? metaList
      : CONTAMINANT_DEFS.map((d) => ({
          ...d,
          cMin: d.defaultMin,
          cMax: d.defaultMax,
          cAdv: d.defaultAdv,
          cMcl: d.defaultMcl,
        }));
  const byId = new Map(sourceList.map((m) => [m.id, m]));
  const ids =
    contaminantIds === null || contaminantIds === undefined
      ? CONTAMINANT_NAMES.slice()
      : normalizeContaminantList(contaminantIds);

  const items = [];
  for (const id of ids) {
    const m = byId.get(id);
    if (!m) continue;
    const cMin = Number(m.cMin ?? m.defaultMin);
    const cAdv = Number(m.cAdv ?? m.defaultAdv);
    const cMcl = Number(m.cMcl ?? m.defaultMcl);
    const c3Mcl = 3.0 * cMcl;
    const unit = m.unit || "";
    const fmtMin = formatThresholdVal(cMin);
    const fmtAdv = formatThresholdVal(cAdv);
    const fmtMcl = formatThresholdVal(cMcl);
    const fmt3Mcl = formatThresholdVal(c3Mcl);
    items.push({
      cid: m.cid,
      id: m.id,
      label: m.shortLabel || m.name || m.id,
      name: m.name || m.shortLabel || m.id,
      unit,
      color: m.color,
      cMin,
      cAdv,
      cMcl,
      c3Mcl,
      formatted: {
        cMin: `${fmtMin} ${unit}`.trim(),
        cAdv: `${fmtAdv} ${unit}`.trim(),
        cMcl: `${fmtMcl} ${unit}`.trim(),
        c3Mcl: `${fmt3Mcl} ${unit}`.trim(),
      },
      cAdvText: `${fmtAdv} ${unit}`.trim(),
      cMclText: `${fmtMcl} ${unit}`.trim(),
      c3MclText: `${fmt3Mcl} ${unit}`.trim(),
    });
  }

  const single = items.length === 1 ? items[0] : null;
  const bands = HAZARD_BAND_TIERS.map((t) => {
    let rangeLabel = "";
    if (single) {
      const fAdv = formatThresholdVal(single.cAdv);
      const fMcl = formatThresholdVal(single.cMcl);
      const f3 = formatThresholdVal(single.c3Mcl);
      const u = single.unit ? ` ${single.unit}` : "";
      if (t.tier === 1) rangeLabel = `< ${fAdv}${u}`;
      else if (t.tier === 2) rangeLabel = `${fAdv}–${fMcl}${u}`;
      else if (t.tier === 3) rangeLabel = `${fMcl}–${f3}${u}`;
      else rangeLabel = `≥ ${f3}${u}`;
    } else {
      if (t.tier === 1) rangeLabel = "< Advisory";
      else if (t.tier === 2) rangeLabel = "Advisory – 1× MCL";
      else if (t.tier === 3) rangeLabel = "1× – 3× MCL";
      else rangeLabel = "≥ 3× MCL";
    }
    return {
      tier: t.tier,
      id: t.id,
      label: t.label,
      shortLabel: t.shortLabel,
      color: t.color,
      rgb: t.rgb,
      opacity: t.opacity,
      rangeLabel,
    };
  });

  return {
    mode: single ? "single" : "multi",
    label: single ? single.label : items.length > 1 ? "Max-Hazard Composite" : "None",
    unit: single ? single.unit : "× MCL",
    cAdv: single ? single.cAdv : null,
    cMcl: single ? single.cMcl : null,
    c3Mcl: single ? single.c3Mcl : null,
    cAdvText: single ? single.cAdvText : "Advisory",
    cMclText: single ? single.cMclText : "1× MCL",
    c3MclText: single ? single.c3MclText : "3× MCL",
    contaminants: items,
    bands,
  };
}

export function lonLatToMerc3857(lon, lat) {
  const clampedLat = Math.max(-85.05112878, Math.min(85.05112878, Number(lat)));
  const x = MERC_R * Number(lon) * DEG2RAD;
  const y = MERC_R * Math.log(Math.tan(Math.PI * 0.25 + (clampedLat * DEG2RAD) * 0.5));
  return [x, y];
}

export function merc3857ToLonLat(x, y) {
  const lon = (Number(x) / MERC_R) * RAD2DEG;
  const lat = (2 * Math.atan(Math.exp(Number(y) / MERC_R)) - Math.PI * 0.5) * RAD2DEG;
  return [lon, lat];
}

// ---- Exact WGS84 / GRS80 <-> UTM Zone 12N (EPSG:26912) & Site-Scale Benzene Domenico Math ----

const UTM12_A = 6378137.0;
const UTM12_F = 1.0 / 298.257222101;
const UTM12_E2 = UTM12_F * (2.0 - UTM12_F);
const UTM12_EP2 = UTM12_E2 / (1.0 - UTM12_E2);
const UTM12_K0 = 0.9996;
const UTM12_LON0 = -111.0 * DEG2RAD;
const UTM12_M0 = 1.0 - UTM12_E2 / 4.0 - (3.0 * UTM12_E2 * UTM12_E2) / 64.0 - (5.0 * UTM12_E2 * UTM12_E2 * UTM12_E2) / 256.0;
const UTM12_M2 = (3.0 * UTM12_E2) / 8.0 + (3.0 * UTM12_E2 * UTM12_E2) / 32.0 + (45.0 * UTM12_E2 * UTM12_E2 * UTM12_E2) / 1024.0;
const UTM12_M4 = (15.0 * UTM12_E2 * UTM12_E2) / 256.0 + (45.0 * UTM12_E2 * UTM12_E2 * UTM12_E2) / 1024.0;
const UTM12_M6 = (35.0 * UTM12_E2 * UTM12_E2 * UTM12_E2) / 3072.0;
const UTM12_E1 = (1.0 - Math.sqrt(1.0 - UTM12_E2)) / (1.0 + Math.sqrt(1.0 - UTM12_E2));

const M_TO_FT = 3.28084;

export const BENZENE_SITE_DEFAULTS = Object.freeze({
  formula: "dual_regime_3d_domenico_bioscreen",
  b_mix_m: 2.5,
  aL_m: 4.0,
  aT_m: 0.5,
  aV_m: 0.02,
  c_thresh_ugL: 250.0,
  x_core_max_m: 45.0,
  collar_min_dx_m: -14.0,
  collar_x0_m: 0.25,
  collar_sigma_m: 4.5,
  riv_decay_m: 14.0,
  c_min_ugL: 0.5,
  c_adv_ugL: 1.0,
  c_mcl_ugL: 5.0,
  c_max_ugL: 2500.0,
});

const PREPARED_SITE_DATA_CACHE = new WeakMap();
let defaultBenzeneSiteData = null;

/**
 * Exact WGS84/NAD83 -> UTM Zone 12N (EPSG:26912) Transverse Mercator (< 0.01 m error in Jackson Hole).
 * Returns [ux, uy] in meters.
 */
export function latLngToUtm12n(lat, lon) {
  const phi = Number(lat) * DEG2RAD;
  const lam = Number(lon) * DEG2RAD;
  const sinPhi = Math.sin(phi);
  const cosPhi = Math.cos(phi);
  const tanPhi = Math.tan(phi);
  const N = UTM12_A / Math.sqrt(1.0 - UTM12_E2 * sinPhi * sinPhi);
  const T = tanPhi * tanPhi;
  const C = UTM12_EP2 * cosPhi * cosPhi;
  const A = cosPhi * (lam - UTM12_LON0);
  const A2 = A * A;
  const M =
    UTM12_A *
    (UTM12_M0 * phi -
      UTM12_M2 * Math.sin(2.0 * phi) +
      UTM12_M4 * Math.sin(4.0 * phi) -
      UTM12_M6 * Math.sin(6.0 * phi));
  const ux =
    500000.0 +
    UTM12_K0 *
      N *
      (A +
        ((1.0 - T + C) * A2 * A) / 6.0 +
        ((5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * UTM12_EP2) * A2 * A2 * A) / 120.0);
  const uy =
    UTM12_K0 *
    (M +
      N *
        tanPhi *
        (A2 / 2.0 +
          ((5.0 - T + 9.0 * C + 4.0 * C * C) * A2 * A2) / 24.0 +
          ((61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * UTM12_EP2) * A2 * A2 * A2) / 720.0));
  return [ux, uy];
}

/**
 * Inverse UTM Zone 12N (EPSG:26912) -> [lat, lon] in degrees (< 0.001 m round-trip error).
 */
export function utm12nToLatLng(ux, uy) {
  const x = Number(ux) - 500000.0;
  const y = Number(uy);
  const mu = y / (UTM12_K0 * UTM12_A * UTM12_M0);
  const e1 = UTM12_E1;
  const e1_2 = e1 * e1;
  const e1_3 = e1_2 * e1;
  const e1_4 = e1_2 * e1_2;
  const phi1 =
    mu +
    ((3.0 * e1) / 2.0 - (27.0 * e1_3) / 32.0) * Math.sin(2.0 * mu) +
    ((21.0 * e1_2) / 16.0 - (55.0 * e1_4) / 32.0) * Math.sin(4.0 * mu) +
    ((151.0 * e1_3) / 96.0) * Math.sin(6.0 * mu) +
    ((1097.0 * e1_4) / 512.0) * Math.sin(8.0 * mu);
  const sin1 = Math.sin(phi1);
  const cos1 = Math.cos(phi1);
  const tan1 = Math.tan(phi1);
  const s2 = 1.0 - UTM12_E2 * sin1 * sin1;
  const N1 = UTM12_A / Math.sqrt(s2);
  const T1 = tan1 * tan1;
  const C1 = UTM12_EP2 * cos1 * cos1;
  const R1 = (UTM12_A * (1.0 - UTM12_E2)) / (s2 * Math.sqrt(s2));
  const D = x / (N1 * UTM12_K0);
  const D2 = D * D;
  const lat =
    (phi1 -
      ((N1 * tan1) / R1) *
        (D2 / 2.0 -
          ((5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1 * C1 - 9.0 * UTM12_EP2) * D2 * D2) / 24.0 +
          ((61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1 * T1 - 252.0 * UTM12_EP2 - 3.0 * C1 * C1) * D2 * D2 * D2) /
            720.0)) *
    RAD2DEG;
  const lon =
    (UTM12_LON0 +
      (D -
        ((1.0 + 2.0 * T1 + C1) * D2 * D) / 6.0 +
        ((5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1 * C1 + 8.0 * UTM12_EP2 + 24.0 * T1 * T1) * D2 * D2 * D) / 120.0) /
        cos1) *
    RAD2DEG;
  return [lat, lon];
}

/**
 * Abramowitz & Stegun (7.1.26) erf(x) approximation (max absolute error <= 1.5e-7).
 */
export function erfApprox(x) {
  if (x === 0) return 0.0;
  const sign = x < 0 ? -1.0 : 1.0;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

/**
 * Piecewise-linear site source C0(year) matching scripts/build_benzene_site_plumes.py.
 * Strictly 0 if year < start_year, year >= resolved_year (when non-null), or c0 < cMin.
 */
export function evalSiteC0AtYear(site, year, scenario = "historical", cMin = 0.5) {
  if (!site) return 0.0;
  const yr = Number(year);
  if (!Number.isFinite(yr)) return 0.0;
  if (site.start_year != null && yr < Number(site.start_year)) return 0.0;
  if (site.resolved_year !== null && site.resolved_year !== undefined && yr >= Number(site.resolved_year)) {
    return 0.0;
  }
  const years = site.years;
  const sc = normalizeScenario(scenario);
  const useMit = sc === "mitigated" && yr > 2026.0;
  const vals = useMit && Array.isArray(site.c0_mit) && site.c0_mit.length ? site.c0_mit : site.c0_base;
  if (!Array.isArray(years) || !years.length || !Array.isArray(vals) || !vals.length) return 0.0;

  let c0 = 0.0;
  if (yr <= years[0]) {
    c0 = yr === years[0] ? Number(vals[0]) : 0.0;
  } else if (yr >= years[years.length - 1]) {
    c0 = Number(vals[vals.length - 1]);
  } else {
    for (let i = 0; i < years.length - 1; i++) {
      const y0 = years[i];
      const y1 = years[i + 1];
      if (yr >= y0 && yr <= y1) {
        if (y1 === y0) {
          c0 = Number(vals[i + 1]);
        } else {
          const t = (yr - y0) / (y1 - y0);
          c0 = Number(vals[i]) + t * (Number(vals[i + 1]) - Number(vals[i]));
        }
        break;
      }
    }
  }
  return c0 >= cMin ? c0 : 0.0;
}

function buildDomenicoSiteEval(site, c0, params = BENZENE_SITE_DEFAULTS) {
  const cMin = Number(params?.c_min_ugL ?? BENZENE_SITE_DEFAULTS.c_min_ugL);
  const aL = Number(params?.aL_m ?? BENZENE_SITE_DEFAULTS.aL_m);
  const aT = Number(params?.aT_m ?? BENZENE_SITE_DEFAULTS.aT_m);
  const aV = Number(params?.aV_m ?? BENZENE_SITE_DEFAULTS.aV_m);
  const bMix = Number(params?.b_mix_m ?? BENZENE_SITE_DEFAULTS.b_mix_m);
  const cThresh = Number(params?.c_thresh_ugL ?? BENZENE_SITE_DEFAULTS.c_thresh_ugL);
  const xCoreMax = Number(params?.x_core_max_m ?? BENZENE_SITE_DEFAULTS.x_core_max_m);
  const x0 = Number(params?.collar_x0_m ?? BENZENE_SITE_DEFAULTS.collar_x0_m);
  const minDx = Number(params?.collar_min_dx_m ?? BENZENE_SITE_DEFAULTS.collar_min_dx_m);
  const sigCol = Number(params?.collar_sigma_m ?? BENZENE_SITE_DEFAULTS.collar_sigma_m);
  const rivDec = Number(params?.riv_decay_m ?? BENZENE_SITE_DEFAULTS.riv_decay_m);

  const vbz = Number(site.vbz_md);
  const wSrc = Number(site.w_src_m);
  const tOx = Number(site.t_half_ox_d);
  const tCore = Number(site.t_half_core_d);
  const xCut = site.x_cut_m !== null && site.x_cut_m !== undefined ? Number(site.x_cut_m) : null;

  const lamOx = Math.LN2 / tOx;
  const lamCore = Math.LN2 / tCore;
  const gOx = (Math.sqrt(1.0 + (4.0 * lamOx * aL) / vbz) - 1.0) / (2.0 * aL);
  const gCore = (Math.sqrt(1.0 + (4.0 * lamCore * aL) / vbz) - 1.0) / (2.0 * aL);
  const xCore = c0 > cThresh ? Math.min(xCoreMax, Math.log(c0 / cThresh) / Math.max(gCore, 1e-9)) : 0.0;

  return {
    site,
    c0,
    cMin,
    aT,
    aV,
    halfW: 0.5 * wSrc,
    halfB: 0.5 * bMix,
    x0,
    minDx,
    inv2Sig2: 1.0 / (2.0 * sigCol * sigCol),
    rivDec,
    gOx,
    gCore,
    xCore,
    xCut,
    ux: Number(site.ux),
    uy: Number(site.uy),
    fx: site._fx !== undefined ? site._fx : Math.sin(Number(site.az_rad)),
    fy: site._fy !== undefined ? site._fy : Math.cos(Number(site.az_rad)),
    maxRad: Number(site.max_rad_m) || 120,
    maxRadSq: (Number(site.max_rad_m) || 120) * (Number(site.max_rad_m) || 120),
    isVerified: site.track === "verified",
  };
}

function evalDomenicoPrecompPos(xp, yp, p) {
  const aFac =
    xp <= p.xCore
      ? Math.exp(-p.gCore * xp)
      : Math.exp(-p.gCore * p.xCore - p.gOx * (xp - p.xCore));
  const denY = 2.0 * Math.sqrt(p.aT * xp);
  const fy = 0.5 * (erfApprox((yp + p.halfW) / denY) - erfApprox((yp - p.halfW) / denY));
  const fz = erfApprox(p.halfB / (2.0 * Math.sqrt(p.aV * xp)));
  let c = p.c0 * aFac * fy * fz;
  if (p.xCut !== null && xp > p.xCut) {
    c *= Math.exp(-(xp - p.xCut) / p.rivDec);
  }
  return c;
}

function evalDomenicoPrecomp(dx, dy, p) {
  if (dx < p.minDx) return 0.0;
  let out;
  if (dx >= p.x0) {
    out = evalDomenicoPrecompPos(dx, dy, p);
  } else {
    const cEdge = evalDomenicoPrecompPos(p.x0, dy, p);
    const d = p.x0 - dx;
    out = cEdge * Math.exp(-d * d * p.inv2Sig2);
  }
  return out >= p.cMin ? out : 0.0;
}

/**
 * Exact Dual-Regime 3D Domenico (BIOSCREEN-style) concentration (µg/L) at local plume
 * coordinates (dx = downgradient m, dy = transverse m, z = 0 smear centerline),
 * matching scripts/build_benzene_site_plumes.py identically.
 */
export function evalSiteDomenico(dx, dy, c0, site, params = BENZENE_SITE_DEFAULTS) {
  const cMin = Number(params?.c_min_ugL ?? BENZENE_SITE_DEFAULTS.c_min_ugL);
  if (!(Number(c0) >= cMin) || !site) return 0.0;
  const p = buildDomenicoSiteEval(site, Number(c0), params);
  return evalDomenicoPrecomp(Number(dx), Number(dy), p);
}

/**
 * Decode a compact 10 m sparse dewatering grid from data/benzene_plumes_site.json
 * into dense Float32Array (l1, l2) once on load.
 */
export function decodeBenzeneDewateringGrid(rawGrid) {
  if (!rawGrid || typeof rawGrid !== "object") return null;
  if (rawGrid._decoded && rawGrid.l1 instanceof Float32Array && rawGrid.l2 instanceof Float32Array) {
    return rawGrid;
  }
  const nx = Number(rawGrid.nx) || 0;
  const ny = Number(rawGrid.ny) || 0;
  const dxM = Number(rawGrid.dx_m) || 10.0;
  const nCells = nx * ny;
  const l1 = new Float32Array(nCells);
  const l2 = new Float32Array(nCells);

  const cMinQ = Number(rawGrid.quant_c_min) > 0 ? Number(rawGrid.quant_c_min) : 0.5;
  const cMaxQ = Number(rawGrid.quant_c_max) > cMinQ ? Number(rawGrid.quant_c_max) : 1000.0;
  const lmin = Math.log10(cMinQ);
  const lspan = Math.log10(cMaxQ) - lmin;

  const decodeSparse = (pairs, outArr) => {
    let count = 0;
    if (!Array.isArray(pairs)) return 0;
    for (let i = 0; i < pairs.length; i++) {
      const pair = pairs[i];
      if (!pair || pair.length < 2) continue;
      const idx = pair[0] | 0;
      const q = pair[1] | 0;
      if (idx < 0 || idx >= nCells || q < 1) continue;
      outArr[idx] = Math.pow(10.0, lmin + ((Math.min(255, q) - 1) / 254.0) * lspan);
      count++;
    }
    return count;
  };

  const nL1 = decodeSparse(rawGrid.l1_sparse, l1);
  const nL2 = decodeSparse(rawGrid.l2_sparse, l2);
  const xMinUtm = Number(rawGrid.x_min_utm);
  const yMaxUtm = Number(rawGrid.y_max_utm);
  const xMaxUtm = xMinUtm + nx * dxM;
  const yMinUtm = yMaxUtm - ny * dxM;

  return {
    ...rawGrid,
    _decoded: true,
    nx,
    ny,
    dx_m: dxM,
    x_min_utm: xMinUtm,
    x_max_utm: xMaxUtm,
    y_min_utm: yMinUtm,
    y_max_utm: yMaxUtm,
    l1,
    l2,
    hasL1: nL1 > 0,
    hasL2: nL2 > 0,
    byteLength: l1.byteLength + l2.byteLength,
  };
}

/**
 * Prepare and cache parsed benzene_plumes_site.json (precomputes site trig & decodes dewatering grids once).
 */
export function prepareBenzeneSiteData(rawData) {
  if (!rawData || typeof rawData !== "object") return null;
  if (rawData._prepared) return rawData;
  const cached = PREPARED_SITE_DATA_CACHE.get(rawData);
  if (cached) return cached;

  const model = Object.freeze({
    ...BENZENE_SITE_DEFAULTS,
    ...(rawData.model && typeof rawData.model === "object" ? rawData.model : {}),
  });
  const bMixM = Number(model.b_mix_m) || BENZENE_SITE_DEFAULTS.b_mix_m;
  const smearThicknessFt = +(bMixM * M_TO_FT).toFixed(1);

  const sites = Array.isArray(rawData.sites)
    ? rawData.sites.map((s) => {
        const az = Number(s.az_rad) || 0;
        const maxRad = Number(s.max_rad_m) || 120;
        const lat = Number(s.lat);
        const cosLat = Math.max(0.1, Math.cos(lat * DEG2RAD));
        return {
          ...s,
          _fx: Math.sin(az),
          _fy: Math.cos(az),
          _maxRadSq: maxRad * maxRad,
          _dLatDeg: (maxRad + 15.0) / 111320.0,
          _dLonDeg: (maxRad + 15.0) / (111320.0 * cosLat),
        };
      })
    : [];

  const rawDwMap = rawData.dewatering_grids || rawData.dewatering?.scenarios || {};
  const dewateringDecoded = {};
  let dewateringBytes = 0;
  for (const [k, rawGrid] of Object.entries(rawDwMap)) {
    const dec = decodeBenzeneDewateringGrid(rawGrid);
    if (dec) {
      dewateringDecoded[k] = dec;
      dewateringBytes += dec.byteLength;
    }
  }

  const prepared = {
    ...rawData,
    _prepared: true,
    model,
    smearThicknessM: bMixM,
    smearThicknessFt,
    sites,
    dewateringDecoded,
    dewateringBytes,
  };
  PREPARED_SITE_DATA_CACHE.set(rawData, prepared);
  return prepared;
}

export function setBenzeneSiteData(data) {
  defaultBenzeneSiteData = data ? prepareBenzeneSiteData(data) : null;
  return defaultBenzeneSiteData;
}

export function getBenzeneSiteData() {
  return defaultBenzeneSiteData;
}

function resolveActiveDewateringKey(year, scenario, dewateringGpm) {
  const yr = year === undefined || year === null ? 2026 : Number(year);
  if (Math.round(yr) !== 2026) return null;
  const sc = normalizeScenario(scenario);
  const gpm = Number(dewateringGpm) || 0;
  if (sc === "dewatering_400" || gpm === 400) return "dewatering_400";
  if (sc === "dewatering_150" || gpm === 150) return "dewatering_150";
  return null;
}

function bilinearSampleDwArray(arr, nx, ny, cf, rf) {
  const c0 = Math.floor(cf);
  const r0 = Math.floor(rf);
  const c1 = c0 + 1;
  const r1 = r0 + 1;
  const wx = cf - c0;
  const wy = rf - r0;
  const v00 = r0 >= 0 && r0 < ny && c0 >= 0 && c0 < nx ? arr[r0 * nx + c0] : 0.0;
  const v10 = r0 >= 0 && r0 < ny && c1 >= 0 && c1 < nx ? arr[r0 * nx + c1] : 0.0;
  const v01 = r1 >= 0 && r1 < ny && c0 >= 0 && c0 < nx ? arr[r1 * nx + c0] : 0.0;
  const v11 = r1 >= 0 && r1 < ny && c1 >= 0 && c1 < nx ? arr[r1 * nx + c1] : 0.0;
  if (v00 === 0 && v10 === 0 && v01 === 0 && v11 === 0) return 0.0;
  return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11);
}

/**
 * Sample a decoded 10 m dewatering grid at UTM 12N (ux, uy) for horizon (0=L1, 1=L2, 2=L3, 3=WS).
 */
export function sampleDewateringGridAtUtm(dwGrid, ux, uy, horizon = 0, cMin = 0.5) {
  if (!dwGrid || !dwGrid._decoded) return 0.0;
  const h = normalizeHorizon(horizon);
  if (h === 2) return 0.0; // L3 strictly 0
  if (ux < dwGrid.x_min_utm || ux > dwGrid.x_max_utm || uy < dwGrid.y_min_utm || uy > dwGrid.y_max_utm) {
    return 0.0;
  }
  const cf = (ux - dwGrid.x_min_utm) / dwGrid.dx_m - 0.5;
  const rf = (dwGrid.y_max_utm - uy) / dwGrid.dx_m - 0.5;
  let val = 0.0;
  if (h === 0) {
    if (dwGrid.hasL1) val = bilinearSampleDwArray(dwGrid.l1, dwGrid.nx, dwGrid.ny, cf, rf);
  } else if (h === 1) {
    if (dwGrid.hasL2) val = bilinearSampleDwArray(dwGrid.l2, dwGrid.nx, dwGrid.ny, cf, rf);
  } else {
    const v1 = dwGrid.hasL1 ? bilinearSampleDwArray(dwGrid.l1, dwGrid.nx, dwGrid.ny, cf, rf) : 0.0;
    const v2 = dwGrid.hasL2 ? bilinearSampleDwArray(dwGrid.l2, dwGrid.nx, dwGrid.ny, cf, rf) : 0.0;
    val = v1 >= v2 ? v1 : v2;
  }
  return val >= cMin ? val : 0.0;
}

/**
 * Evaluate exact site-scale benzene concentration at WGS84 (lat, lon) across all active
 * eligible sites (and active 10 m dewatering grid when 150/400 GPM at 2026).
 */
export function sampleBenzeneSitesAtLatLng(lat, lon, opts = {}) {
  const isRawSiteData = opts && typeof opts === "object" && Array.isArray(opts.sites);
  const cfg = isRawSiteData ? { siteData: opts } : opts || {};
  const rawSiteData = cfg.siteData || defaultBenzeneSiteData;
  const siteData = rawSiteData ? prepareBenzeneSiteData(rawSiteData) : null;

  const model = siteData ? siteData.model : BENZENE_SITE_DEFAULTS;
  const cMin = Number(model.c_min_ugL ?? 0.5);
  const cMax = Number(model.c_max_ugL ?? 2500.0);
  const smearThicknessM = siteData ? siteData.smearThicknessM : BENZENE_SITE_DEFAULTS.b_mix_m;
  const smearThicknessFt = siteData ? siteData.smearThicknessFt : +(BENZENE_SITE_DEFAULTS.b_mix_m * M_TO_FT).toFixed(1);

  const empty = {
    ver: 0.0,
    est: 0.0,
    tot: 0.0,
    conc: 0.0,
    estOnly: false,
    dewateringKey: null,
    smearThicknessM,
    smearThicknessFt,
    dominantSiteId: null,
    dominantSiteName: null,
    sitesHit: [],
  };

  if (!siteData || !Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) {
    return empty;
  }

  const year = cfg.year === undefined || cfg.year === null ? 2026 : Number(cfg.year);
  const scenario = normalizeScenario(cfg.scenario ?? "historical");
  const horizon = normalizeHorizon(cfg.horizon ?? 0);
  const confidence = normalizeConfidence(cfg.confidence ?? "verified");
  const isHolistic = confidence === "holistic";
  const dewateringGpm = Number(cfg.dewateringGpm) || 0;

  // L3 strictly 0 everywhere
  if (horizon === 2) {
    return empty;
  }

  const dwKey = resolveActiveDewateringKey(year, scenario, dewateringGpm);
  const dwGrid = dwKey ? siteData.dewateringDecoded[dwKey] || null : null;
  const replacesId = dwGrid ? dwGrid.replaces_site_id || "0-003436" : null;

  const [ux, uy] = latLngToUtm12n(lat, lon);

  // L2 strictly 0 everywhere EXCEPT dewatering_400 / dewatering_150 L2 grid if non-zero
  if (horizon === 1) {
    if (!dwGrid || !dwGrid.hasL2) {
      return { ...empty, dewateringKey: dwKey };
    }
    const cDwL2 = sampleDewateringGridAtUtm(dwGrid, ux, uy, 1, cMin);
    if (cDwL2 < cMin) {
      return { ...empty, dewateringKey: dwKey };
    }
    const capped = Math.min(cMax, cDwL2);
    return {
      ver: capped,
      est: 0.0,
      tot: capped,
      conc: capped,
      estOnly: false,
      dewateringKey: dwKey,
      smearThicknessM,
      smearThicknessFt,
      dominantSiteId: replacesId,
      dominantSiteName: `${replacesId} (${dwGrid.pump_gpm} GPM Dewatering L2)`,
      sitesHit: [{ id: replacesId, name: `${replacesId} (${dwGrid.pump_gpm} GPM Dewatering L2)`, track: "verified", conc: capped }],
    };
  }

  let ver = 0.0;
  let est = 0.0;
  let dominantSiteId = null;
  let dominantSiteName = null;
  let dominantConc = 0.0;
  const sitesHit = [];

  // 1) Active 10 m dewatering grid (replaces 0-003436 at 2026)
  if (dwGrid) {
    const cDw = sampleDewateringGridAtUtm(dwGrid, ux, uy, horizon, cMin);
    if (cDw >= cMin) {
      ver += cDw;
      const dwLabel = `Teton Texaco / Cache St (${dwGrid.pump_gpm} GPM Dewatering)`;
      sitesHit.push({ id: replacesId, name: dwLabel, track: "verified", conc: cDw });
      if (cDw > dominantConc) {
        dominantConc = cDw;
        dominantSiteId = replacesId;
        dominantSiteName = dwLabel;
      }
    }
  }

  // 2) Eligible Domenico sites
  const sites = siteData.sites;
  for (let i = 0; i < sites.length; i++) {
    const s = sites[i];
    if (replacesId && s.id === replacesId) continue;
    const isVer = s.track === "verified";
    if (!isHolistic && !isVer) continue;

    const east = ux - s.ux;
    const north = uy - s.uy;
    if (east * east + north * north > s._maxRadSq) continue;

    const c0 = evalSiteC0AtYear(s, year, scenario, cMin);
    if (c0 < cMin) continue;

    const dx = east * s._fx + north * s._fy;
    const dy = east * s._fy - north * s._fx;
    const p = buildDomenicoSiteEval(s, c0, model);
    const c = evalDomenicoPrecomp(dx, dy, p);
    if (c < cMin) continue;

    if (isVer) {
      ver += c;
    } else {
      est += c;
    }
    sitesHit.push({ id: s.id, name: s.name, track: s.track, conc: c });
    if (c > dominantConc) {
      dominantConc = c;
      dominantSiteId = s.id;
      dominantSiteName = s.name;
    }
  }

  ver = ver >= cMin ? Math.min(cMax, ver) : 0.0;
  est = est >= cMin ? Math.min(cMax, est) : 0.0;
  const totRaw = ver + est;
  const tot = totRaw >= cMin ? Math.min(cMax, totRaw) : 0.0;
  const conc = isHolistic ? tot : ver;
  const estOnly = isHolistic && tot >= cMin && ver < cMin;

  return {
    ver,
    est,
    tot,
    conc,
    estOnly,
    dewateringKey: dwKey,
    smearThicknessM,
    smearThicknessFt,
    dominantSiteId,
    dominantSiteName,
    sitesHit,
  };
}

/**
 * Convenience numeric concentration evaluator for site-scale benzene (µg/L).
 */
export function evalBenzeneSiteConcentration(lat, lon, opts = {}) {
  return sampleBenzeneSitesAtLatLng(lat, lon, opts).conc;
}

function resolveAssetUrl(relPath, basePath = "") {
  const clean = String(relPath || "").replace(/^\/+/, "");
  if (basePath) {
    const bp = String(basePath).replace(/\/+$/, "");
    return `${bp}/${clean}`;
  }
  return appUrl(clean);
}

function readAscii(view, offset, len) {
  let out = "";
  for (let i = 0; i < len; i++) {
    const code = view.getUint8(offset + i);
    if (code === 0) break;
    out += String.fromCharCode(code);
  }
  return out.trim();
}

function normalizeHorizon(h) {
  if (typeof h === "number" && Number.isInteger(h) && h >= 0 && h <= 3) return h;
  const s = String(h ?? "L1").trim().toUpperCase();
  if (s === "L1" || s === "0" || s === "SHALLOW") return 0;
  if (s === "L2" || s === "1" || s === "MID") return 1;
  if (s === "L3" || s === "2" || s === "DEEP") return 2;
  if (s === "WS" || s === "3" || s === "WELL" || s === "MAX" || s === "COMPOSITE") return 3;
  return 0;
}

function normalizeConfidence(c) {
  if (c === 0 || c === "0" || c === "verified" || c === "verified_only") return "verified";
  if (c === 1 || c === "1" || c === "holistic" || c === "total" || c === "holistic_total") return "holistic";
  return "verified";
}

function normalizeRenderStyle(rs) {
  const s = String(rs ?? "multilayer").trim().toLowerCase();
  if (s === "hazard" || s === "hazard_bands" || s === "bands" || s === "post") return "hazard";
  return "multilayer";
}

function normalizeScenario(sc) {
  const s = String(sc ?? "historical").trim().toLowerCase();
  if (s === "mitigated" || s === "b" || s === "mitigated_b" || s === "scenario_b") return "mitigated";
  if (s === "baseline" || s === "a" || s === "baseline_a" || s === "scenario_a") return "baseline";
  if (s === "dewatering_150" || s === "150" || s === "150gpm") return "dewatering_150";
  if (s === "dewatering_400" || s === "400" || s === "400gpm") return "dewatering_400";
  return "historical";
}

function normalizeContaminantList(input) {
  const out = [];
  const seen = new Set();
  const pushName = (raw) => {
    const k = String(raw || "").trim().toLowerCase();
    if (CID_BY_NAME.has(k) && !seen.has(k)) {
      seen.add(k);
      out.push(k);
    }
  };
  if (Array.isArray(input) || input instanceof Set) {
    for (const item of input) pushName(item);
  } else if (input && typeof input === "object") {
    for (const [k, v] of Object.entries(input)) {
      if (v) pushName(k);
    }
  }
  out.sort((a, b) => CID_BY_NAME.get(a) - CID_BY_NAME.get(b));
  return out;
}

function detectTocBase(tocOffsets, tocLens, payloadOff, totalBytes) {
  let minNonZeroOff = Infinity;
  let maxAbsEnd = 0;
  let countNonEmpty = 0;
  for (let i = 0; i < tocLens.length; i++) {
    const len = tocLens[i];
    if (len > 0) {
      countNonEmpty++;
      const off = tocOffsets[i];
      if (off < minNonZeroOff) minNonZeroOff = off;
      if (off + len > maxAbsEnd) maxAbsEnd = off + len;
    }
  }
  if (!countNonEmpty) return payloadOff;
  if (minNonZeroOff < payloadOff) return payloadOff;
  if (minNonZeroOff >= payloadOff && payloadOff + maxAbsEnd > totalBytes && maxAbsEnd <= totalBytes) {
    return 0;
  }
  if (minNonZeroOff === payloadOff) return 0;
  return payloadOff;
}

/**
 * Sparse Run-Length Decoder matching Carbon's VPL1/VPH1 spec.
 * Each run: [pix_u24_le (3B), len_u8 (1B), payload (len B)]
 */
export function decodeRunsIntoScratch(bytes, byteOffset, byteLen, nRuns, scratch) {
  scratch.fill(0);
  if (!bytes || !byteLen || !nRuns) return;
  let p = byteOffset;
  const end = Math.min(bytes.length, byteOffset + byteLen);
  const maxPix = scratch.length;
  for (let i = 0; i < nRuns; i++) {
    if (p + 4 > end) break;
    const pix = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
    const len = bytes[p + 3];
    p += 4;
    if (p + len > end) break;
    if (pix + len <= maxPix) {
      scratch.set(bytes.subarray(p, p + len), pix);
    } else if (pix < maxPix) {
      scratch.set(bytes.subarray(p, p + (maxPix - pix)), pix);
    }
    p += len;
  }
}

function sampleTier1RunPixel(tier1, cid, horizon, track, targetPix) {
  if (!tier1 || cid < 0 || cid >= tier1.nContam) return 0;
  const h = Math.max(0, Math.min(tier1.nHorizons - 1, horizon));
  const tr = Math.max(0, Math.min(tier1.nTracks - 1, track));
  const idx = (cid * tier1.nHorizons + h) * tier1.nTracks + tr;
  const off = tier1.tocBase + tier1.tocOffsets[idx];
  const len = tier1.tocLens[idx];
  const runs = tier1.tocRuns[idx];
  const bytes = tier1.bytes;
  if (!bytes || !len || !runs) return 0;
  let p = off;
  const end = Math.min(bytes.length, off + len);
  for (let i = 0; i < runs; i++) {
    if (p + 4 > end) break;
    const pix = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
    const rlen = bytes[p + 3];
    p += 4;
    if (p + rlen > end) break;
    if (targetPix >= pix && targetPix < pix + rlen) {
      return bytes[p + (targetPix - pix)];
    }
    p += rlen;
  }
  return 0;
}

/**
 * Lightweight 2026 Tier-1 point summary across all modeled contaminants without
 * mutating active map rendering scratch arrays. Returns null values if tier1 is unloaded.
 */
export function sampleTier1Summary(tier1, lat, lon, opts = {}) {
  const depthKey = String(opts?.depthKey || "mid").toLowerCase();
  const hDepth =
    Number.isInteger(opts?.horizon)
      ? Math.max(0, Math.min(3, opts.horizon))
      : depthKey === "shallow"
        ? 0
        : depthKey === "deep"
          ? 2
          : depthKey === "ws"
            ? 3
            : 1;
  const siteData = opts?.benzeneSiteData || defaultBenzeneSiteData || null;
  let benzene = null;
  if (siteData && Number.isFinite(Number(lat)) && Number.isFinite(Number(lon))) {
    const bz = sampleBenzeneSitesAtLatLng(lat, lon, {
      siteData,
      year: 2026,
      scenario: "historical",
      horizon: hDepth,
      confidence: "holistic",
      dewateringGpm: 0,
    });
    benzene = bz && Number.isFinite(bz.conc) ? bz.conc : 0;
  }
  if (!tier1 || !Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) {
    return {
      ready: false,
      active: false,
      nitrate: null,
      nitrateDepth: null,
      nitrateWS: null,
      pfas: null,
      pfasDepth: null,
      ammonia: null,
      ecoli: null,
      pesticides: null,
      benzene,
    };
  }
  const [mx, my] = lonLatToMerc3857(lon, lat);
  const col = Math.floor((mx - tier1.xMin) / tier1.dx);
  const row = Math.floor((tier1.yMax - my) / tier1.dy);
  if (col < 0 || col >= tier1.nx || row < 0 || row >= tier1.ny) {
    return {
      ready: true,
      active: false,
      nitrate: null,
      nitrateDepth: null,
      nitrateWS: null,
      pfas: null,
      pfasDepth: null,
      ammonia: null,
      ecoli: null,
      pesticides: null,
      benzene,
    };
  }
  const pix = row * tier1.nx + col;
  if (tier1.activeMap[pix] < 0) {
    return {
      ready: true,
      active: false,
      nitrate: null,
      nitrateDepth: null,
      nitrateWS: null,
      pfas: null,
      pfasDepth: null,
      ammonia: null,
      ecoli: null,
      pesticides: null,
      benzene,
    };
  }
  const tr = opts?.track !== undefined ? opts.track : tier1.nTracks > 1 ? 1 : 0;
  const hWs = Math.min(3, tier1.nHorizons - 1);
  const readConc = (cid, h) => {
    const meta = tier1.contamMeta[cid];
    if (!meta || !meta.tables) return null;
    const q = sampleTier1RunPixel(tier1, cid, h, tr, pix);
    return meta.tables.qToConc[q];
  };
  const nitrateDepth = readConc(0, hDepth);
  const nitrateWS = readConc(0, hWs);
  const pfasDepth = readConc(1, hDepth);
  const pfasWS = readConc(1, hWs);
  return {
    ready: true,
    active: true,
    nitrate: nitrateDepth,
    nitrateDepth,
    nitrateWS,
    pfas: pfasWS,
    pfasDepth,
    ammonia: readConc(2, hWs),
    pesticides: readConc(4, hWs),
    ecoli: readConc(5, hWs),
    benzene,
  };
}

function popcount4(mask) {
  const m = mask & 0x0f;
  return ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1);
}

function resolveVph2Horizon(reqH, hMask) {
  if ((hMask & (1 << reqH)) !== 0) return reqH;
  // For pre-1996 frames (h_mask = 0b1001: L1 + Well Screen), map L2/L3 cleanly to WS (3), else L1 (0)
  if (reqH !== 0 && (hMask & (1 << 3)) !== 0) return 3;
  if ((hMask & 1) !== 0) return 0;
  for (let h = 0; h < 4; h++) {
    if ((hMask & (1 << h)) !== 0) return h;
  }
  return 0;
}

function horizonRankInMask(h, hMask) {
  if ((hMask & (1 << h)) === 0) return -1;
  return popcount4(hMask & ((1 << h) - 1));
}

/**
 * Deterministic fallback builder for VPH2 anchored 4-bit -> 8-bit lookup table,
 * matching scripts/build_compact_valley_plumes.py exactly.
 */
export function buildAnchoredU4ToU8(cMin, cMax, cAdv, cMcl) {
  const lmin = Math.log10(cMin > 0 ? cMin : 0.01);
  const lspan = Math.log10(cMax > cMin ? cMax : (cMin || 0.01) * 1000) - lmin;
  const qAdv = Math.max(2, Math.min(253, Math.round(1 + (254 * (Math.log10(cAdv) - lmin)) / lspan)));
  const qMcl = Math.max(qAdv + 5, Math.min(254, Math.round(1 + (254 * (Math.log10(cMcl) - lmin)) / lspan)));

  const u8ToU4 = new Uint8Array(256);
  for (let q = 1; q < 256; q++) {
    let b;
    if (q < qAdv) {
      b = 1 + Math.min(4, Math.floor((5 * (q - 1)) / Math.max(1, qAdv - 1)));
    } else if (q < qMcl) {
      b = 6 + Math.min(4, Math.floor((5 * (q - qAdv)) / Math.max(1, qMcl - qAdv)));
    } else {
      b = 11 + Math.min(4, Math.floor((5 * (q - qMcl)) / Math.max(1, 256 - qMcl)));
    }
    u8ToU4[q] = b;
  }

  const u4ToU8 = new Uint8Array(16);
  for (let b = 1; b < 16; b++) {
    let first = -1;
    let last = -1;
    for (let q = 1; q < 256; q++) {
      if (u8ToU4[q] === b) {
        if (first < 0) first = q;
        last = q;
      }
    }
    if (first >= 0) {
      u4ToU8[b] = Math.max(1, Math.min(255, (first + last + 1) >> 1));
    }
  }
  return u4ToU8;
}

/**
 * Sparse Nibble-Packed Run-Length Decoder for VPH2 (180x240 4-bit anchored).
 * Each run: [pix_u16_le (2B), len_u8 (1B), packed_nibbles ((len+1)>>1 B)]
 */
export function decodeVph2RunsIntoCoarse(bytes, byteOffset, byteLen, nRuns, u4ToU8, outCoarse) {
  outCoarse.fill(0);
  if (!bytes || !byteLen || !nRuns) return;
  let p = byteOffset;
  const end = Math.min(bytes.length, byteOffset + byteLen);
  const maxPix = outCoarse.length;
  for (let i = 0; i < nRuns; i++) {
    if (p + 3 > end) break;
    const pix = bytes[p] | (bytes[p + 1] << 8);
    const rlen = bytes[p + 2];
    p += 3;
    const nBytes = (rlen + 1) >> 1;
    if (p + nBytes > end) break;
    const lim = pix + rlen <= maxPix ? rlen : Math.max(0, maxPix - pix);
    let j = 0;
    let bp = p;
    while (j + 1 < lim) {
      const b = bytes[bp++];
      outCoarse[pix + j] = u4ToU8[b & 0x0f];
      outCoarse[pix + j + 1] = u4ToU8[(b >> 4) & 0x0f];
      j += 2;
    }
    if (j < lim) {
      const b = bytes[bp];
      outCoarse[pix + j] = u4ToU8[b & 0x0f];
    }
    p += nBytes;
  }
}

/**
 * Bilinear upsample from coarse (nxC x nyC, e.g. 180x240) into full (nxF x nyF, e.g. 360x480),
 * clamped to 0..255 and strictly masked by activeMap (>= 0).
 */
export function upsampleCoarseToFull(coarse, nxC, nyC, outFull, nxF, nyF, activeMap) {
  if (nxC === nxF && nyC === nyF) {
    for (let p = 0; p < outFull.length; p++) {
      outFull[p] = activeMap && activeMap[p] < 0 ? 0 : coarse[p];
    }
    return;
  }

  // Fast exact cell-center 2x bilinear path (180x240 -> 360x480)
  if (nxF === nxC * 2 && nyF === nyC * 2) {
    let p = 0;
    for (let rf = 0; rf < nyF; rf++) {
      const rc = rf >> 1;
      const oddR = rf & 1;
      const rNear = rc;
      const rFar = oddR ? (rc + 1 < nyC ? rc + 1 : rc) : (rc > 0 ? rc - 1 : 0);
      const rowNear = rNear * nxC;
      const rowFar = rFar * nxC;
      for (let cf = 0; cf < nxF; cf++, p++) {
        if (activeMap && activeMap[p] < 0) {
          outFull[p] = 0;
          continue;
        }
        const cc = cf >> 1;
        const oddC = cf & 1;
        const cNear = cc;
        const cFar = oddC ? (cc + 1 < nxC ? cc + 1 : cc) : (cc > 0 ? cc - 1 : 0);
        const v00 = coarse[rowNear + cNear];
        const v10 = coarse[rowNear + cFar];
        const v01 = coarse[rowFar + cNear];
        const v11 = coarse[rowFar + cFar];
        if ((v00 | v10 | v01 | v11) === 0) {
          outFull[p] = 0;
        } else {
          const val = (9 * v00 + 3 * v10 + 3 * v01 + v11 + 8) >> 4;
          outFull[p] = val > 255 ? 255 : val;
        }
      }
    }
    return;
  }

  // General bilinear fallback
  const scaleY = nyC / nyF;
  const scaleX = nxC / nxF;
  let p = 0;
  for (let rf = 0; rf < nyF; rf++) {
    const sy = Math.max(0, Math.min(nyC - 1, (rf + 0.5) * scaleY - 0.5));
    const r0 = Math.floor(sy);
    const r1 = Math.min(nyC - 1, r0 + 1);
    const wy = sy - r0;
    const wy0 = 1 - wy;
    const row0 = r0 * nxC;
    const row1 = r1 * nxC;
    for (let cf = 0; cf < nxF; cf++, p++) {
      if (activeMap && activeMap[p] < 0) {
        outFull[p] = 0;
        continue;
      }
      const sx = Math.max(0, Math.min(nxC - 1, (cf + 0.5) * scaleX - 0.5));
      const c0 = Math.floor(sx);
      const c1 = Math.min(nxC - 1, c0 + 1);
      const wx = sx - c0;
      const wx0 = 1 - wx;
      const v =
        wy0 * (wx0 * coarse[row0 + c0] + wx * coarse[row0 + c1]) +
        wy * (wx0 * coarse[row1 + c0] + wx * coarse[row1 + c1]);
      outFull[p] = Math.max(0, Math.min(255, Math.round(v)));
    }
  }
}

export function buildContaminantTables(meta) {
  const cMin = Number(meta.cMin) > 0 ? Number(meta.cMin) : 0.01;
  const cMax = Number(meta.cMax) > cMin ? Number(meta.cMax) : cMin * 1000;
  const cAdv = Number(meta.cAdv) > 0 ? Number(meta.cAdv) : cMin * 5;
  const cMcl = Number(meta.cMcl) > 0 ? Number(meta.cMcl) : cAdv * 4;
  const logMin = Math.log10(cMin);
  const logSpan = Math.log10(cMax) - logMin;

  const qToConc = new Float32Array(256);
  const qToNormAdv = new Float32Array(256);
  qToConc[0] = 0;
  qToNormAdv[0] = 0;
  for (let q = 1; q < 256; q++) {
    const conc = Math.pow(10, logMin + ((q - 1) / 254) * logSpan);
    qToConc[q] = conc;
    qToNormAdv[q] = conc / cAdv;
  }

  const concToQ = (c) => {
    if (!(c > 0)) return 0;
    if (c <= cMin) return 1;
    if (c >= cMax) return 255;
    return Math.max(1, Math.min(255, Math.round(1 + (254 * (Math.log10(c) - logMin)) / logSpan)));
  };

  const qAdv = concToQ(cAdv);
  const qMcl = concToQ(cMcl);
  const q3Mcl = Math.min(254, Math.max(qMcl + 1, concToQ(3.0 * cMcl)));
  const qDisp = 1; // Every nonzero quantized cell is >= c_min display floor

  const [r, g, b] = hexToRgb(meta.color || "#2b5c8f");
  // Subtle tint lift for low-level plumes, deepening toward MCL/max
  const lutSolid = new Uint32Array(256);
  const lutEstHi = new Uint32Array(256);
  const lutEstLo = new Uint32Array(256);

  // Hazard Bands tables ("Post Style" high-opacity 4-tier classification)
  const qToHazardTier = new Uint8Array(256);
  const qToRiskScore = new Float32Array(256);
  const lutHazardSolid = new Uint32Array(256);
  const lutHazardEstHi = new Uint32Array(256);
  const lutHazardEstLo = new Uint32Array(256);
  const lutHazardAltSolid = new Uint32Array(256);
  const lutHazardAltEstHi = new Uint32Array(256);
  const lutHazardAltEstLo = new Uint32Array(256);

  const tierSolidPacked = [
    0,
    packRgba(110, 147, 181, 122),
    packRgba(227, 157, 37, 199),
    packRgba(201, 59, 43, 219),
    packRgba(122, 22, 56, 235),
  ];
  const tierEstHiPacked = [
    0,
    packRgba(110, 147, 181, 104),
    packRgba(227, 157, 37, 178),
    packRgba(201, 59, 43, 200),
    packRgba(122, 22, 56, 218),
  ];
  const tierEstLoPacked = [
    0,
    packRgba(110, 147, 181, 56),
    packRgba(227, 157, 37, 112),
    packRgba(201, 59, 43, 138),
    packRgba(122, 22, 56, 160),
  ];

  // Distinct cool teal-emerald 4-tier hazard palette (used for Ammonia alongside Nitrate)
  const altTierSolidPacked = [
    0,
    packRgba(114, 184, 176, 122),
    packRgba(28, 166, 145, 199),
    packRgba(13, 116, 107, 219),
    packRgba(6, 64, 66, 235),
  ];
  const altTierEstHiPacked = [
    0,
    packRgba(114, 184, 176, 104),
    packRgba(28, 166, 145, 178),
    packRgba(13, 116, 107, 200),
    packRgba(6, 64, 66, 218),
  ];
  const altTierEstLoPacked = [
    0,
    packRgba(114, 184, 176, 56),
    packRgba(28, 166, 145, 112),
    packRgba(13, 116, 107, 138),
    packRgba(6, 64, 66, 160),
  ];

  lutSolid[0] = 0;
  lutEstHi[0] = 0;
  lutEstLo[0] = 0;
  qToHazardTier[0] = 0;
  qToRiskScore[0] = 0;
  lutHazardSolid[0] = 0;
  lutHazardEstHi[0] = 0;
  lutHazardEstLo[0] = 0;
  lutHazardAltSolid[0] = 0;
  lutHazardAltEstHi[0] = 0;
  lutHazardAltEstLo[0] = 0;

  for (let q = 1; q < 256; q++) {
    const t = (q - 1) / 254;
    // Perceptual ramp: gentle visibility near floor, clear knee near advisory & MCL, cap at 174/255 (0.68)
    const normMcl = Math.min(1, q / Math.max(1, qMcl));
    const curve = 0.16 + 0.56 * Math.pow(normMcl, 0.78) + 0.28 * Math.pow(t, 0.9);
    const alphaSolid = Math.max(24, Math.min(MAX_ALPHA_U8, Math.round(curve * MAX_ALPHA_U8)));

    // Gently deepen chroma at high exceedance (> MCL)
    const exceedBoost = q >= qMcl ? Math.min(1, (q - qMcl) / Math.max(1, 255 - qMcl)) : 0;
    const rr = Math.max(0, Math.round(r * (1 - 0.16 * exceedBoost)));
    const gg = Math.max(0, Math.round(g * (1 - 0.16 * exceedBoost)));
    const bb = Math.max(0, Math.round(b * (1 - 0.16 * exceedBoost)));

    lutSolid[q] = packRgba(rr, gg, bb, alphaSolid);
    // Estimated/screening-only checkerboard stipple (visibly lighter & textured)
    const alphaEstHi = Math.max(18, Math.min(120, Math.round(alphaSolid * 0.64)));
    const alphaEstLo = Math.max(6, Math.min(54, Math.round(alphaSolid * 0.24)));
    lutEstHi[q] = packRgba(rr, gg, bb, alphaEstHi);
    lutEstLo[q] = packRgba(rr, gg, bb, alphaEstLo);

    // Hazard tier + strictly monotonic risk score
    let tier = 1;
    let frac = 0;
    if (q < qAdv) {
      tier = 1;
      frac = (q - 1) / Math.max(1, qAdv - 1);
    } else if (q < qMcl) {
      tier = 2;
      frac = (q - qAdv) / Math.max(1, qMcl - qAdv);
    } else if (q < q3Mcl) {
      tier = 3;
      frac = (q - qMcl) / Math.max(1, q3Mcl - qMcl);
    } else {
      tier = 4;
      frac = (q - q3Mcl) / Math.max(1, 255 - q3Mcl);
    }
    qToHazardTier[q] = tier;
    qToRiskScore[q] = tier + 0.99 * frac;
    lutHazardSolid[q] = tierSolidPacked[tier];
    lutHazardEstHi[q] = tierEstHiPacked[tier];
    lutHazardEstLo[q] = tierEstLoPacked[tier];
    lutHazardAltSolid[q] = altTierSolidPacked[tier];
    lutHazardAltEstHi[q] = altTierEstHiPacked[tier];
    lutHazardAltEstLo[q] = altTierEstLoPacked[tier];
  }

  return {
    qToConc,
    qToNormAdv,
    qAdv,
    qMcl,
    q3Mcl,
    qDisp,
    lutSolid,
    lutEstHi,
    lutEstLo,
    qToHazardTier,
    qToRiskScore,
    lutHazardSolid,
    lutHazardEstHi,
    lutHazardEstLo,
    lutHazardAltSolid,
    lutHazardAltEstHi,
    lutHazardAltEstLo,
  };
}

/**
 * Pure multi-contaminant Hazard Bands compositor.
 * Picks the checked contaminant with maximum qToRiskScore[qDisp] per pixel, writes hazardTierGrid[p],
 * and outputs prepacked ABGR pixels (solid when verified-backed, checkerboard stipple when estimated-boosted).
 */
export function compositeHazardBands({ nx, ny, planes, isHolistic, outImg32, outTierGrid, outAltTierGrid = null }) {
  const k = planes ? planes.length : 0;
  const nPix = nx * ny;
  if (k === 0) {
    outImg32.fill(0);
    outTierGrid.fill(0);
    if (outAltTierGrid) outAltTierGrid.fill(0);
    return;
  }

  if (k === 1) {
    const pl = planes[0];
    const verBuf = pl.verBuf;
    const dispBuf = isHolistic ? pl.totBuf : verBuf;
    const tierArr = pl.tables.qToHazardTier;
    const useAlt = Boolean(pl.useAltPalette && pl.tables.lutHazardAltSolid);
    const lutSolid = useAlt ? pl.tables.lutHazardAltSolid : pl.tables.lutHazardSolid;
    const lutEstHi = useAlt ? pl.tables.lutHazardAltEstHi : pl.tables.lutHazardEstHi;
    const lutEstLo = useAlt ? pl.tables.lutHazardAltEstLo : pl.tables.lutHazardEstLo;
    const targetTierGrid = useAlt && outAltTierGrid ? outAltTierGrid : outTierGrid;
    if (useAlt && outAltTierGrid) outTierGrid.fill(0);
    else if (outAltTierGrid) outAltTierGrid.fill(0);

    if (!isHolistic) {
      for (let p = 0; p < nPix; p++) {
        const q = dispBuf[p];
        if (!q) {
          targetTierGrid[p] = 0;
          outImg32[p] = 0;
        } else {
          targetTierGrid[p] = tierArr[q];
          outImg32[p] = lutSolid[q];
        }
      }
    } else {
      let p = 0;
      for (let r = 0; r < ny; r++) {
        for (let c = 0; c < nx; c++, p++) {
          const qDisp = dispBuf[p];
          if (!qDisp) {
            targetTierGrid[p] = 0;
            outImg32[p] = 0;
            continue;
          }
          targetTierGrid[p] = tierArr[qDisp];
          if (verBuf[p] >= qDisp) {
            outImg32[p] = lutSolid[qDisp];
          } else {
            outImg32[p] = ((r + c) & 1) === 0 ? lutEstHi[qDisp] : lutEstLo[qDisp];
          }
        }
      }
    }
    return;
  }

  const verBufs = new Array(k);
  const dispBufs = new Array(k);
  const riskArrs = new Array(k);
  const tierArrs = new Array(k);
  const solidLuts = new Array(k);
  const estHiLuts = new Array(k);
  const estLoLuts = new Array(k);
  const isAltArr = new Uint8Array(k);

  for (let i = 0; i < k; i++) {
    const pl = planes[i];
    const useAlt = Boolean(pl.useAltPalette && pl.tables.lutHazardAltSolid);
    isAltArr[i] = useAlt ? 1 : 0;
    verBufs[i] = pl.verBuf;
    dispBufs[i] = isHolistic ? pl.totBuf : pl.verBuf;
    riskArrs[i] = pl.tables.qToRiskScore;
    tierArrs[i] = pl.tables.qToHazardTier;
    solidLuts[i] = useAlt ? pl.tables.lutHazardAltSolid : pl.tables.lutHazardSolid;
    estHiLuts[i] = useAlt ? pl.tables.lutHazardAltEstHi : pl.tables.lutHazardEstHi;
    estLoLuts[i] = useAlt ? pl.tables.lutHazardAltEstLo : pl.tables.lutHazardEstLo;
  }

  let p = 0;
  for (let r = 0; r < ny; r++) {
    for (let c = 0; c < nx; c++, p++) {
      let bestIdx = -1;
      let bestRisk = 0;
      let bestQ = 0;

      for (let i = 0; i < k; i++) {
        const q = dispBufs[i][p];
        if (q === 0) continue;
        const risk = riskArrs[i][q];
        if (risk > bestRisk) {
          bestRisk = risk;
          bestIdx = i;
          bestQ = q;
        }
      }

      if (bestIdx < 0) {
        outTierGrid[p] = 0;
        if (outAltTierGrid) outAltTierGrid[p] = 0;
        outImg32[p] = 0;
        continue;
      }

      const tierVal = tierArrs[bestIdx][bestQ];
      if (outAltTierGrid && isAltArr[bestIdx]) {
        outTierGrid[p] = 0;
        outAltTierGrid[p] = tierVal;
      } else {
        outTierGrid[p] = tierVal;
        if (outAltTierGrid) outAltTierGrid[p] = 0;
      }
      if (!isHolistic || verBufs[bestIdx][p] >= bestQ) {
        outImg32[p] = solidLuts[bestIdx][bestQ];
      } else {
        outImg32[p] = ((r + c) & 1) === 0 ? estHiLuts[bestIdx][bestQ] : estLoLuts[bestIdx][bestQ];
      }
    }
  }
}

export function parseTier1Buffer(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 80) {
    throw new Error("Tier 1 VPL1 binary is truncated or empty.");
  }
  const view = new DataView(arrayBuffer);
  const bytes = new Uint8Array(arrayBuffer);
  const magic = readAscii(view, 0, 4);
  if (magic !== "VPL1") {
    throw new Error(`Invalid Tier 1 magic "${magic}" (expected "VPL1").`);
  }

  const version = view.getUint16(4, true);
  const flags = view.getUint16(6, true);
  const nx = view.getUint16(8, true);
  const ny = view.getUint16(10, true);
  const nContam = view.getUint8(12);
  const nHorizons = view.getUint8(13);
  const nTracks = view.getUint8(14);

  const xMin = view.getFloat64(16, true);
  const yMin = view.getFloat64(24, true);
  const dx = view.getFloat64(32, true);
  const dy = view.getFloat64(40, true);

  const nActive = view.getUint32(48, true);
  const bitsetOff = view.getUint32(52, true);
  const l1BotmOff = view.getUint32(56, true);
  const contamMetaOff = view.getUint32(60, true);
  const tocOff = view.getUint32(64, true);
  const payloadOff = view.getUint32(68, true);

  const nPix = nx * ny;
  const bitsetLen = Math.ceil(nPix / 8);
  const bitset = bytes.subarray(bitsetOff, bitsetOff + bitsetLen);

  // Build O(1) pixel -> k_act lookup table
  const activeMap = new Int32Array(nPix);
  activeMap.fill(-1);
  let kAct = 0;
  for (let p = 0; p < nPix; p++) {
    if ((bitset[p >> 3] & (1 << (p & 7))) !== 0) {
      activeMap[p] = kAct++;
    }
  }

  // L1 bottom elevation (ft NAVD88 * 2)
  const l1BotmFtX2 = new Uint16Array(nActive);
  for (let k = 0; k < nActive; k++) {
    const pos = l1BotmOff + (k << 1);
    l1BotmFtX2[k] = pos + 2 <= bytes.length ? view.getUint16(pos, true) : 0;
  }

  // Contaminant metadata (nContam x 32B)
  const contamMeta = [];
  for (let cid = 0; cid < nContam; cid++) {
    const off = contamMetaOff + cid * 32;
    const rawId = readAscii(view, off, 12).toLowerCase();
    const def = CONTAMINANT_DEFS[cid] || CONTAMINANT_DEFS[0];
    const id = rawId || def.id;
    const cMin = view.getFloat32(off + 12, true);
    const cMax = view.getFloat32(off + 16, true);
    const cAdv = view.getFloat32(off + 20, true);
    const cMcl = view.getFloat32(off + 24, true);
    const unitScale = view.getFloat32(off + 28, true) || 1.0;
    const merged = {
      ...def,
      cid,
      id,
      cMin: Number.isFinite(cMin) && cMin > 0 ? cMin : def.defaultMin,
      cMax: Number.isFinite(cMax) && cMax > 0 ? cMax : def.defaultMax,
      cAdv: Number.isFinite(cAdv) && cAdv > 0 ? cAdv : def.defaultAdv,
      cMcl: Number.isFinite(cMcl) && cMcl > 0 ? cMcl : def.defaultMcl,
      unitScale,
    };
    contamMeta.push({
      ...merged,
      tables: buildContaminantTables(merged),
    });
  }

  // TOC: (nContam * nHorizons * nTracks) x 12B
  const tocCount = nContam * nHorizons * nTracks;
  const tocOffsets = new Uint32Array(tocCount);
  const tocLens = new Uint32Array(tocCount);
  const tocRuns = new Uint32Array(tocCount);
  for (let i = 0; i < tocCount; i++) {
    const pos = tocOff + i * 12;
    tocOffsets[i] = view.getUint32(pos, true);
    tocLens[i] = view.getUint32(pos + 4, true);
    tocRuns[i] = view.getUint32(pos + 8, true);
  }
  const tocBase = detectTocBase(tocOffsets, tocLens, payloadOff, bytes.length);

  const xMax = xMin + nx * dx;
  const yMax = yMin + ny * dy;
  const [lonNW, latNW] = merc3857ToLonLat(xMin, yMax);
  const [lonSE, latSE] = merc3857ToLonLat(xMax, yMin);

  return {
    version,
    flags,
    nx,
    ny,
    nPix,
    nContam,
    nHorizons,
    nTracks,
    xMin,
    yMin,
    xMax,
    yMax,
    dx,
    dy,
    latNW,
    lonNW,
    latSE,
    lonSE,
    nActive,
    activeCountFound: kAct,
    activeMap,
    l1BotmFtX2,
    contamMeta,
    tocOffsets,
    tocLens,
    tocRuns,
    tocBase,
    bytes,
    byteLength: arrayBuffer.byteLength,
  };
}

export function parseTier2Buffer(arrayBuffer, expectedName) {
  if (!arrayBuffer || arrayBuffer.byteLength < 80) {
    throw new Error(`Tier 2 binary (${expectedName}) is truncated or empty.`);
  }
  const view = new DataView(arrayBuffer);
  const bytes = new Uint8Array(arrayBuffer);
  const magic = readAscii(view, 0, 4);

  if (magic === "VPH2") {
    const version = view.getUint16(4, true);
    const cid = view.getUint16(6, true);
    const nHorizons = view.getUint16(8, true);
    const nTracks = view.getUint16(10, true);
    const quantBits = view.getUint16(12, true);
    const nSteps = view.getUint16(14, true);
    const tForkIdx = view.getUint16(16, true);
    const nx = view.getUint16(18, true);
    const ny = view.getUint16(20, true);
    const qAdvBin = view.getUint8(22);
    const qMclBin = view.getUint8(23);

    const cMin = view.getFloat32(26, true);
    const cMax = view.getFloat32(30, true);
    const cAdv = view.getFloat32(34, true);
    const cMcl = view.getFloat32(38, true);

    const stepsMetaOff = view.getUint32(42, true);
    const tocOff = view.getUint32(46, true);
    const payloadOff = view.getUint32(50, true);

    let u4ToU8 = new Uint8Array(16);
    let anyLutNonZero = false;
    for (let i = 0; i < 16; i++) {
      const v = bytes[54 + i];
      u4ToU8[i] = v;
      if (v > 0) anyLutNonZero = true;
    }
    if (!anyLutNonZero) {
      u4ToU8 = buildAnchoredU4ToU8(cMin, cMax, cAdv, cMcl);
    }

    const steps = new Array(nSteps);
    let totalPlanes = 0;
    for (let s = 0; s < nSteps; s++) {
      const pos = stepsMetaOff + s * 12;
      const hMask = view.getUint8(pos + 6);
      const tocBaseIdx = view.getUint32(pos + 8, true);
      const planesThisStep = popcount4(hMask) * nTracks;
      if (tocBaseIdx + planesThisStep > totalPlanes) {
        totalPlanes = tocBaseIdx + planesThisStep;
      }
      steps[s] = {
        index: s,
        year: view.getFloat32(pos, true),
        quarter: view.getUint8(pos + 4),
        scenarioTag: view.getUint8(pos + 5),
        hMask,
        tocBaseIdx,
      };
    }

    const tocOffsets = new Uint32Array(totalPlanes);
    const tocLens = new Uint32Array(totalPlanes);
    const tocRuns = new Uint32Array(totalPlanes);
    for (let i = 0; i < totalPlanes; i++) {
      const pos = tocOff + i * 12;
      tocOffsets[i] = view.getUint32(pos, true);
      tocLens[i] = view.getUint32(pos + 4, true);
      tocRuns[i] = view.getUint32(pos + 8, true);
    }
    const tocBase = detectTocBase(tocOffsets, tocLens, payloadOff, bytes.length);

    return {
      format: "VPH2",
      name: expectedName,
      version,
      cid,
      nHorizons,
      nTracks,
      quantBits,
      nSteps,
      tForkIdx,
      nx,
      ny,
      qAdvBin,
      qMclBin,
      cMin,
      cMax,
      cAdv,
      cMcl,
      u4ToU8,
      steps,
      tocOffsets,
      tocLens,
      tocRuns,
      tocBase,
      bytes,
      byteLength: arrayBuffer.byteLength,
    };
  }

  if (magic !== "VPH1") {
    throw new Error(`Invalid Tier 2 magic "${magic}" for ${expectedName} (expected "VPH2" or "VPH1").`);
  }

  const version = view.getUint16(4, true);
  const cid = view.getUint8(6);
  const nHorizons = view.getUint8(7);
  const nTracks = view.getUint8(8);
  const nSteps = view.getUint16(10, true);
  const tForkIdx = view.getUint16(12, true);
  const nx = view.getUint16(14, true);
  const ny = view.getUint16(16, true);

  const cMin = view.getFloat32(20, true);
  const cMax = view.getFloat32(24, true);
  const cAdv = view.getFloat32(28, true);
  const cMcl = view.getFloat32(32, true);

  const stepsMetaOff = view.getUint32(36, true);
  const tocOff = view.getUint32(40, true);
  const payloadOff = view.getUint32(44, true);

  const steps = new Array(nSteps);
  for (let s = 0; s < nSteps; s++) {
    const pos = stepsMetaOff + s * 8;
    steps[s] = {
      index: s,
      year: view.getFloat32(pos, true),
      quarter: view.getUint8(pos + 4),
      scenarioTag: view.getUint8(pos + 5),
      hMask: 0x0f,
      tocBaseIdx: s * nHorizons * nTracks,
    };
  }

  const tocCount = nSteps * nHorizons * nTracks;
  const tocOffsets = new Uint32Array(tocCount);
  const tocLens = new Uint32Array(tocCount);
  const tocRuns = new Uint32Array(tocCount);
  for (let i = 0; i < tocCount; i++) {
    const pos = tocOff + i * 12;
    tocOffsets[i] = view.getUint32(pos, true);
    tocLens[i] = view.getUint32(pos + 4, true);
    tocRuns[i] = view.getUint32(pos + 8, true);
  }
  const tocBase = detectTocBase(tocOffsets, tocLens, payloadOff, bytes.length);

  return {
    format: "VPH1",
    name: expectedName,
    version,
    cid,
    nHorizons,
    nTracks,
    quantBits: 8,
    nSteps,
    tForkIdx,
    nx,
    ny,
    cMin,
    cMax,
    cAdv,
    cMcl,
    u4ToU8: null,
    steps,
    tocOffsets,
    tocLens,
    tocRuns,
    tocBase,
    bytes,
    byteLength: arrayBuffer.byteLength,
  };
}

export function selectTier2StepSpan(t2, year, scenario, dewateringGpm) {
  if (!t2 || !t2.steps || !t2.steps.length) {
    return { loIdx: -1, hiIdx: -1, alpha: 0 };
  }
  const steps = t2.steps;

  // Benzene dewatering stress cases (scenario_tag 3 = 150 GPM, 4 = 400 GPM)
  if (t2.cid === 3) {
    const wantTag =
      scenario === "dewatering_400" || Number(dewateringGpm) === 400
        ? 4
        : scenario === "dewatering_150" || Number(dewateringGpm) === 150
          ? 3
          : 0;
    if (wantTag === 3 || wantTag === 4) {
      for (let i = 0; i < steps.length; i++) {
        if (steps[i].scenarioTag === wantTag) {
          return { loIdx: i, hiIdx: i, alpha: 0 };
        }
      }
    }
  }

  const yr = Number(year);
  const targetTag = yr > 2026.001 ? (scenario === "mitigated" ? 2 : 1) : 0;

  // Search strictly within the same scenarioTag (never interpolate across scenarioTag boundaries!)
  let loIdx = -1;
  let loYr = -Infinity;
  let hiIdx = -1;
  let hiYr = Infinity;
  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    if (st.scenarioTag !== targetTag) continue;
    const sy = st.year;
    if (Math.abs(sy - yr) < 1e-4) {
      return { loIdx: i, hiIdx: i, alpha: 0 };
    }
    if (sy < yr && sy > loYr) {
      loYr = sy;
      loIdx = i;
    } else if (sy > yr && sy < hiYr) {
      hiYr = sy;
      hiIdx = i;
    }
  }

  if (loIdx >= 0 && hiIdx >= 0) {
    const span = hiYr - loYr;
    const alpha = span > 1e-6 ? Math.max(0, Math.min(1, (yr - loYr) / span)) : 0;
    return { loIdx, hiIdx, alpha };
  }
  if (loIdx >= 0) return { loIdx, hiIdx: loIdx, alpha: 0 };
  if (hiIdx >= 0) return { loIdx: hiIdx, hiIdx, alpha: 0 };

  // Fallback across all non-dewatering steps (nearest single step, no cross-tag blending)
  let bestIdx = -1;
  let bestDiff = Infinity;
  for (let i = 0; i < steps.length; i++) {
    if (steps[i].scenarioTag > 2) continue;
    const diff = Math.abs(steps[i].year - yr);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  const idx = bestIdx >= 0 ? bestIdx : 0;
  return { loIdx: idx, hiIdx: idx, alpha: 0 };
}

// Standard 16-case Marching Squares edge table (edges: 0=top, 1=right, 2=bottom, 3=left)
const MS_EDGES = [
  [],
  [3, 2],
  [2, 1],
  [3, 1],
  [0, 1],
  [3, 0, 2, 1],
  [0, 2],
  [3, 0],
  [3, 0],
  [0, 2],
  [3, 2, 0, 1],
  [0, 1],
  [3, 1],
  [2, 1],
  [3, 2],
  [],
];

function interpEdge(edge, c, r, q00, q10, q11, q01, thr) {
  const frac = (a, b) => {
    const d = b - a;
    if (Math.abs(d) < 1e-6) return 0.5;
    const t = (thr - a) / d;
    return t < 0 ? 0 : t > 1 ? 1 : t;
  };
  switch (edge) {
    case 0: // top (00 -> 10)
      return [c + frac(q00, q10), r];
    case 1: // right (10 -> 11)
      return [c + 1, r + frac(q10, q11)];
    case 2: // bottom (01 -> 11)
      return [c + frac(q01, q11), r + 1];
    default: // left (00 -> 01)
      return [c, r + frac(q00, q01)];
  }
}

export function createValleyPlumesController({ basePath = "" } = {}) {
  let tier1 = null;
  let summary = null;
  let initPromise = null;
  let initialized = false;
  let initError = null;

  // Tier 2 sparse binary cache (kept strictly raw Uint8Array in memory)
  const tier2Map = new Map(); // name -> parsedTier2
  const inflightMap = new Map(); // name -> { promise, controller }

  // On-demand high-resolution site-scale benzene dataset (data/benzene_plumes_site.json)
  let benzeneSiteData = null;
  let benzeneSiteInflight = null; // { promise, controller }
  let benzeneSiteFetchAttempted = false;

  // Reusable small offscreen canvas & contour scratch for site-scale benzene overlay
  let siteTmpCanvas = null;
  let siteTmpCtx = null;
  let siteTmpImageData = null;
  let siteTmpImg32 = null;
  let siteContourGrid = null;

  // Reusable scratch buffers for compositing (allocated on init)
  // 2 tracks x 6 contaminants max, lazily allocated only as needed
  let scratchVer = null; // Array<Uint8Array>(6)
  let scratchTot = null; // Array<Uint8Array>(6)
  let activeDecodedTrack = null; // Uint8Array(6) tracks which buffers were decoded for current frame
  let vph2CoarseLo = null; // Reusable Uint8Array(nx*ny) for VPH2 coarse plane decode
  let vph2CoarseHi = null; // Reusable Uint8Array(nx*ny) for VPH2 keyframe linear blend
  let hazardTierGrid = null; // Reusable Uint8Array(nPix) for Hazard Bands compositing & contours
  let hazardAltTierGrid = null; // Reusable Uint8Array(nPix) for distinct Ammonia hazard contours

  // Reusable 3-horizon vertical column cache for fast transect slicing
  let colCacheKey = "";
  let colCache = null; // Map<cid, { ver: [Uint8Array, Uint8Array, Uint8Array], tot: [Uint8Array, Uint8Array, Uint8Array] }>

  // Offscreen fixed-size 360x480 composition canvas
  let offCanvas = null;
  let offCtx = null;
  let offImageData = null;
  let offImg32 = null;

  // Leaflet map + layer state
  let map = null;
  let leafletLayer = null;
  let visCanvas = null;
  let visCtx = null;
  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let isZooming = false;
  let isPanning = false;
  let rafId = null;
  let contourTimer = null;
  let compositeDirty = true;

  // Controller state
  const state = {
    contaminants: ["nitrate"],
    year: 2026,
    scenario: "historical",
    horizon: 0, // 0=L1, 1=L2, 2=L3, 3=WS
    confidence: "verified", // "verified" | "holistic"
    renderStyle: "multilayer", // "multilayer" | "hazard"
    distinctHazardColors: false, // When true in hazard mode, Ammonia renders with distinct teal-emerald tiers
    dewateringGpm: 0, // 0 | 150 | 400
    scrubbing: false,
    visible: true,
  };

  const listeners = new Set();

  function notify() {
    const snap = getState();
    for (const fn of listeners) {
      try {
        fn(snap);
      } catch (err) {
        console.error("[valley_plumes] subscriber error:", err);
      }
    }
  }

  function ensureOffscreen(nx, ny) {
    if (typeof document === "undefined") return;
    if (!offCanvas) {
      offCanvas = document.createElement("canvas");
      offCanvas.width = nx;
      offCanvas.height = ny;
      offCtx = offCanvas.getContext("2d");
      offImageData = offCtx.createImageData(nx, ny);
      offImg32 = new Uint32Array(offImageData.data.buffer);
    } else if (offCanvas.width !== nx || offCanvas.height !== ny) {
      offCanvas.width = nx;
      offCanvas.height = ny;
      offImageData = offCtx.createImageData(nx, ny);
      offImg32 = new Uint32Array(offImageData.data.buffer);
    }
  }

  function ensureScratchFor(cid) {
    if (!tier1) return null;
    if (!scratchVer) {
      scratchVer = new Array(tier1.nContam).fill(null);
      scratchTot = new Array(tier1.nContam).fill(null);
      activeDecodedTrack = new Uint8Array(tier1.nContam);
    }
    if (!scratchVer[cid]) {
      scratchVer[cid] = new Uint8Array(tier1.nPix);
    }
    if (!scratchTot[cid]) {
      scratchTot[cid] = new Uint8Array(tier1.nPix);
    }
    return { ver: scratchVer[cid], tot: scratchTot[cid] };
  }

  function getActiveBenzeneSiteData() {
    return benzeneSiteData || defaultBenzeneSiteData;
  }

  function setControllerBenzeneSiteData(rawData) {
    benzeneSiteData = rawData ? prepareBenzeneSiteData(rawData) : null;
    if (benzeneSiteData) {
      benzeneSiteFetchAttempted = true;
    }
    colCacheKey = "";
    compositeDirty = true;
    scheduleDraw();
    notify();
    return benzeneSiteData;
  }

  function loadBenzeneSiteData({ force = false } = {}) {
    const active = getActiveBenzeneSiteData();
    if (active && !force) {
      if (!benzeneSiteData) benzeneSiteData = active;
      return Promise.resolve(active);
    }
    if (benzeneSiteInflight) return benzeneSiteInflight.promise;
    if (benzeneSiteFetchAttempted && !force) return Promise.resolve(null);

    benzeneSiteFetchAttempted = true;
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const url = resolveAssetUrl("data/benzene_plumes_site.json", basePath);
    const promise = fetch(url, {
      headers: { Accept: "application/json" },
      signal: controller ? controller.signal : undefined,
    })
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
        return resp.json();
      })
      .then((json) => {
        const prepared = prepareBenzeneSiteData(json);
        benzeneSiteData = prepared;
        benzeneSiteInflight = null;
        colCacheKey = "";
        compositeDirty = true;
        scheduleDraw();
        notify();
        return prepared;
      })
      .catch((err) => {
        benzeneSiteInflight = null;
        if (err && err.name === "AbortError") {
          benzeneSiteFetchAttempted = false;
          return null;
        }
        console.warn("[valley_plumes] Site-scale benzene load failed:", err);
        notify();
        return null;
      });

    benzeneSiteInflight = { promise, controller };
    notify();
    return promise;
  }

  function needsTier2For(name) {
    // Benzene uses on-demand high-resolution site-scale Domenico + 10 m dewatering grids
    if (name === "benzene") return false;
    if (state.year !== 2026) return true;
    if (state.scenario === "mitigated" || state.scenario === "dewatering_150" || state.scenario === "dewatering_400") {
      return true;
    }
    return false;
  }

  function getMinHistYear() {
    let minYr = DEFAULT_MIN_HIST_YEAR;
    for (const t2 of tier2Map.values()) {
      const firstYr = Number(t2?.steps?.[0]?.year);
      if (Number.isFinite(firstYr) && firstYr > 0 && firstYr < minYr) {
        minYr = Math.floor(firstYr);
      }
    }
    const hist = summary?.annual_history_1915_2026 || summary?.annual_history_1996_2026;
    if (Array.isArray(hist) && hist.length) {
      const sumFirst = Number(hist[0]?.year);
      if (Number.isFinite(sumFirst) && sumFirst > 0 && sumFirst < minYr) {
        minYr = Math.floor(sumFirst);
      }
    }
    return minYr;
  }

  function touchTier2(name) {
    if (!tier2Map.has(name)) return;
    const entry = tier2Map.get(name);
    tier2Map.delete(name);
    tier2Map.set(name, entry);
  }

  function getTier2CachedBytes() {
    let bytes = 0;
    for (const t2 of tier2Map.values()) {
      bytes += t2.byteLength || 0;
    }
    return bytes;
  }

  function evictTier2Entry(name) {
    if (!tier2Map.has(name)) return false;
    tier2Map.delete(name);
    const cid = CID_BY_NAME.get(name);
    if (cid !== undefined && colCache && colCache.has(cid)) {
      colCache.delete(cid);
      colCacheKey = "";
    }
    return true;
  }

  function enforceTier2MemoryCap(protectedName = null) {
    let totalBytes = getTier2CachedBytes();
    if (totalBytes <= TIER2_RAM_CAP_BYTES) return;

    const checkedSet = new Set(state.contaminants);
    if (protectedName) checkedSet.add(protectedName);

    // Evict least-recently-used unchecked Tier 2 buffers first (oldest keys in Map order)
    for (const candidate of Array.from(tier2Map.keys())) {
      if (totalBytes <= TIER2_RAM_CAP_BYTES) break;
      if (checkedSet.has(candidate)) continue;
      const t2 = tier2Map.get(candidate);
      const sz = t2 ? t2.byteLength || 0 : 0;
      if (evictTier2Entry(candidate)) {
        totalBytes -= sz;
      }
    }
  }

  function loadTier2(name) {
    if (!CID_BY_NAME.has(name)) return Promise.resolve(null);
    if (tier2Map.has(name)) {
      touchTier2(name);
      return Promise.resolve(tier2Map.get(name));
    }
    const existing = inflightMap.get(name);
    if (existing) return existing.promise;

    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const url = resolveAssetUrl(`data/plumes/hist_${name}.bin`, basePath);
    const promise = fetch(url, {
      signal: controller ? controller.signal : undefined,
    })
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
        return resp.arrayBuffer();
      })
      .then((buf) => {
        const parsed = parseTier2Buffer(buf, name);
        tier2Map.delete(name);
        tier2Map.set(name, parsed);
        enforceTier2MemoryCap(name);
        inflightMap.delete(name);
        colCacheKey = "";
        compositeDirty = true;
        if (activeDecodedTrack) activeDecodedTrack.fill(0);
        scheduleDraw();
        notify();
        return parsed;
      })
      .catch((err) => {
        inflightMap.delete(name);
        if (err && err.name === "AbortError") return null;
        console.warn(`[valley_plumes] Tier 2 load failed for ${name}:`, err);
        notify();
        return null;
      });

    inflightMap.set(name, { promise, controller });
    notify();
    return promise;
  }

  function triggerNeededTier2Fetches() {
    for (const name of state.contaminants) {
      if (name === "benzene") {
        if (!getActiveBenzeneSiteData() && !benzeneSiteInflight && !benzeneSiteFetchAttempted) {
          loadBenzeneSiteData();
        }
        continue;
      }
      if (needsTier2For(name) && !tier2Map.has(name)) {
        loadTier2(name);
      }
    }
  }

  function ensureVph2CoarseScratch(nPixCoarse) {
    if (!vph2CoarseLo || vph2CoarseLo.length !== nPixCoarse) {
      vph2CoarseLo = new Uint8Array(nPixCoarse);
      vph2CoarseHi = new Uint8Array(nPixCoarse);
    }
  }

  function decodeVph2SingleStep(t2, stepIdx, horizon, track, outCoarse) {
    const st = t2.steps[stepIdx];
    const hEff = resolveVph2Horizon(Math.max(0, Math.min(t2.nHorizons - 1, horizon)), st.hMask);
    const rank = horizonRankInMask(hEff, st.hMask);
    if (rank < 0) {
      outCoarse.fill(0);
      return;
    }
    const tr = Math.max(0, Math.min(t2.nTracks - 1, track));
    const idx = st.tocBaseIdx + rank * t2.nTracks + tr;
    const off = t2.tocBase + t2.tocOffsets[idx];
    const len = t2.tocLens[idx];
    const runs = t2.tocRuns[idx];
    decodeVph2RunsIntoCoarse(t2.bytes, off, len, runs, t2.u4ToU8, outCoarse);
  }

  function decodeContaminantPlane(cid, horizon, track, outScratch) {
    if (!tier1) {
      outScratch.fill(0);
      return false;
    }
    const name = tier1.contamMeta[cid]?.id || CONTAMINANT_NAMES[cid];
    const useTier2 = needsTier2For(name) && tier2Map.has(name);

    if (useTier2) {
      touchTier2(name);
      const t2 = tier2Map.get(name);
      const span = selectTier2StepSpan(t2, state.year, state.scenario, state.dewateringGpm);
      if (span.loIdx < 0) {
        outScratch.fill(0);
        return false;
      }

      if (t2.format === "VPH2") {
        const nPixCoarse = t2.nx * t2.ny;
        ensureVph2CoarseScratch(nPixCoarse);
        decodeVph2SingleStep(t2, span.loIdx, horizon, track, vph2CoarseLo);
        if (span.hiIdx !== span.loIdx && span.alpha > 0) {
          decodeVph2SingleStep(t2, span.hiIdx, horizon, track, vph2CoarseHi);
          const a = span.alpha;
          const b = 1 - a;
          for (let i = 0; i < nPixCoarse; i++) {
            const vLo = vph2CoarseLo[i];
            const vHi = vph2CoarseHi[i];
            if ((vLo | vHi) === 0) {
              vph2CoarseLo[i] = 0;
            } else {
              vph2CoarseLo[i] = Math.max(0, Math.min(255, Math.round(vLo * b + vHi * a)));
            }
          }
        }
        upsampleCoarseToFull(vph2CoarseLo, t2.nx, t2.ny, outScratch, tier1.nx, tier1.ny, tier1.activeMap);
        return true;
      }

      // Backward-compatible VPH1 full-res 8-bit decode
      const h = Math.max(0, Math.min(t2.nHorizons - 1, horizon));
      const tr = Math.max(0, Math.min(t2.nTracks - 1, track));
      const idx = (span.loIdx * t2.nHorizons + h) * t2.nTracks + tr;
      const off = t2.tocBase + t2.tocOffsets[idx];
      const len = t2.tocLens[idx];
      const runs = t2.tocRuns[idx];
      decodeRunsIntoScratch(t2.bytes, off, len, runs, outScratch);
      return true;
    }

    // Tier 1 (2026 baseline snapshot — immediate zero-wait full-res 360x480 8-bit rendering)
    const h = Math.max(0, Math.min(tier1.nHorizons - 1, horizon));
    const tr = Math.max(0, Math.min(tier1.nTracks - 1, track));
    const idx = (cid * tier1.nHorizons + h) * tier1.nTracks + tr;
    const off = tier1.tocBase + tier1.tocOffsets[idx];
    const len = tier1.tocLens[idx];
    const runs = tier1.tocRuns[idx];
    decodeRunsIntoScratch(tier1.bytes, off, len, runs, outScratch);
    return true;
  }

  function recompositeOffscreen() {
    if (!tier1 || !offImg32) return;
    compositeDirty = false;

    const checkedCids = state.contaminants
      .map((name) => CID_BY_NAME.get(name))
      .filter((cid) => cid !== undefined && cid < tier1.nContam);

    const nPix = tier1.nPix;
    const nx = tier1.nx;
    const isHolistic = state.confidence === "holistic";
    const horizon = state.horizon;

    if (checkedCids.length === 0) {
      offImg32.fill(0);
      if (hazardTierGrid) hazardTierGrid.fill(0);
      if (hazardAltTierGrid) hazardAltTierGrid.fill(0);
      offCtx.putImageData(offImageData, 0, 0);
      return;
    }

    // Decode checked contaminants into reusable scratch arrays
    for (let i = 0; i < checkedCids.length; i++) {
      const cid = checkedCids[i];
      const sc = ensureScratchFor(cid);
      decodeContaminantPlane(cid, horizon, 0, sc.ver);
      if (isHolistic && tier1.nTracks > 1) {
        decodeContaminantPlane(cid, horizon, 1, sc.tot);
      }
      activeDecodedTrack[cid] = isHolistic ? 2 : 1;
    }

    // High-opacity "Post Style" 4-tier Hazard Bands mode
    if (state.renderStyle === "hazard") {
      if (!hazardTierGrid || hazardTierGrid.length !== nPix) {
        hazardTierGrid = new Uint8Array(nPix);
      }
      const useDistinct = Boolean(state.distinctHazardColors);
      if (useDistinct && (!hazardAltTierGrid || hazardAltTierGrid.length !== nPix)) {
        hazardAltTierGrid = new Uint8Array(nPix);
      } else if (!useDistinct && hazardAltTierGrid) {
        hazardAltTierGrid.fill(0);
      }
      const planes = new Array(checkedCids.length);
      const useHolistic = isHolistic && tier1.nTracks > 1;
      for (let i = 0; i < checkedCids.length; i++) {
        const cid = checkedCids[i];
        const meta = tier1.contamMeta[cid];
        planes[i] = {
          verBuf: scratchVer[cid],
          totBuf: useHolistic ? scratchTot[cid] : scratchVer[cid],
          tables: meta.tables,
          useAltPalette: useDistinct && meta.id === "ammonia",
        };
      }
      compositeHazardBands({
        nx,
        ny: tier1.ny,
        planes,
        isHolistic: useHolistic,
        outImg32: offImg32,
        outTierGrid: hazardTierGrid,
        outAltTierGrid: useDistinct ? hazardAltTierGrid : null,
      });
      offCtx.putImageData(offImageData, 0, 0);
      return;
    }

    // Fast path: single contaminant selected
    if (checkedCids.length === 1) {
      const cid = checkedCids[0];
      const tables = tier1.contamMeta[cid].tables;
      const lutSolid = tables.lutSolid;
      const ver = scratchVer[cid];

      if (!isHolistic || tier1.nTracks < 2) {
        for (let p = 0; p < nPix; p++) {
          const q = ver[p];
          offImg32[p] = q ? lutSolid[q] : 0;
        }
      } else {
        const tot = scratchTot[cid];
        const lutEstHi = tables.lutEstHi;
        const lutEstLo = tables.lutEstLo;
        const qDisp = tables.qDisp;
        let p = 0;
        const ny = tier1.ny;
        for (let r = 0; r < ny; r++) {
          for (let c = 0; c < nx; c++, p++) {
            const qt = tot[p];
            if (!qt) {
              offImg32[p] = 0;
              continue;
            }
            const qv = ver[p];
            if (qv >= qDisp) {
              offImg32[p] = lutSolid[qt];
            } else {
              offImg32[p] = ((r + c) & 1) === 0 ? lutEstHi[qt] : lutEstLo[qt];
            }
          }
        }
      }

      offCtx.putImageData(offImageData, 0, 0);
      return;
    }

    // Multi-contaminant path: max-normalized exceedance dominance + Tufte diagonal weave
    const k = checkedCids.length;
    const verBufs = new Array(k);
    const totBufs = new Array(k);
    const normArrs = new Array(k);
    const solidLuts = new Array(k);
    const estHiLuts = new Array(k);
    const estLoLuts = new Array(k);
    const qDisps = new Uint8Array(k);
    const cidOffsets = new Uint8Array(k);

    for (let i = 0; i < k; i++) {
      const cid = checkedCids[i];
      const meta = tier1.contamMeta[cid];
      verBufs[i] = scratchVer[cid];
      totBufs[i] = isHolistic && tier1.nTracks > 1 ? scratchTot[cid] : scratchVer[cid];
      normArrs[i] = meta.tables.qToNormAdv;
      solidLuts[i] = meta.tables.lutSolid;
      estHiLuts[i] = meta.tables.lutEstHi;
      estLoLuts[i] = meta.tables.lutEstLo;
      qDisps[i] = meta.tables.qDisp;
      cidOffsets[i] = meta.weaveOffset ?? cid;
    }

    const ny = tier1.ny;
    let p = 0;
    for (let r = 0; r < ny; r++) {
      for (let c = 0; c < nx; c++, p++) {
        let i1 = -1;
        let n1 = 0;
        let q1 = 0;
        let i2 = -1;
        let n2 = 0;
        let q2 = 0;

        for (let i = 0; i < k; i++) {
          const q = totBufs[i][p];
          if (q === 0) continue;
          const norm = normArrs[i][q];
          if (norm > n1) {
            i2 = i1;
            n2 = n1;
            q2 = q1;
            i1 = i;
            n1 = norm;
            q1 = q;
          } else if (norm > n2) {
            i2 = i;
            n2 = norm;
            q2 = q;
          }
        }

        if (i1 < 0) {
          offImg32[p] = 0;
          continue;
        }

        // Tufte diagonal weave when >= 2 contaminants overlap above 0.35 normalized advisory
        let pickIdx = i1;
        let pickQ = q1;
        if (i2 >= 0 && n2 >= WEAVE_NORM_THRESHOLD && (((r + c + cidOffsets[i2]) & 3) === 0)) {
          pickIdx = i2;
          pickQ = q2;
        }

        if (isHolistic && verBufs[pickIdx][p] < qDisps[pickIdx]) {
          offImg32[p] = ((r + c) & 1) === 0 ? estHiLuts[pickIdx][pickQ] : estLoLuts[pickIdx][pickQ];
        } else {
          offImg32[p] = solidLuts[pickIdx][pickQ];
        }
      }
    }

    offCtx.putImageData(offImageData, 0, 0);
  }

  function drawContoursViewport(ptNW, ptSE) {
    if (!tier1 || !visCtx || !map) return;
    if (state.scrubbing || isZooming || isPanning) return;

    const checkedCids = state.contaminants
      .map((name) => CID_BY_NAME.get(name))
      .filter((cid) => cid !== undefined && cid < tier1.nContam);
    if (!checkedCids.length) return;

    const nx = tier1.nx;
    const ny = tier1.ny;
    const bounds = map.getBounds();
    const [vxMin, vyMin] = lonLatToMerc3857(bounds.getWest(), bounds.getSouth());
    const [vxMax, vyMax] = lonLatToMerc3857(bounds.getEast(), bounds.getNorth());

    const cStart = Math.max(0, Math.floor((vxMin - tier1.xMin) / tier1.dx) - 1);
    const cEnd = Math.min(nx - 2, Math.ceil((vxMax - tier1.xMin) / tier1.dx) + 1);
    const rStart = Math.max(0, Math.floor((tier1.yMax - vyMax) / tier1.dy) - 1);
    const rEnd = Math.min(ny - 2, Math.ceil((tier1.yMax - vyMin) / tier1.dy) + 1);
    if (cEnd < cStart || rEnd < rStart) return;

    const scaleX = (ptSE.x - ptNW.x) / nx;
    const scaleY = (ptSE.y - ptNW.y) / ny;
    const ox = ptNW.x + 0.5 * scaleX;
    const oy = ptNW.y + 0.5 * scaleY;
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;

    visCtx.save();
    visCtx.lineCap = "round";
    visCtx.lineJoin = "round";

    if (state.renderStyle === "hazard") {
      const traceHazardGrid = (grid, hazardLevels) => {
        if (!grid || grid.length !== nx * ny) return;
        for (let lv = 0; lv < hazardLevels.length; lv++) {
          const spec = hazardLevels[lv];
          const thr = spec.thr;
          const iso = spec.iso;
          const segs = [];
          for (let r = rStart; r <= rEnd; r++) {
            const rowOff = r * nx;
            const nextRowOff = rowOff + nx;
            for (let c = cStart; c <= cEnd; c++) {
              const v00 = grid[rowOff + c];
              const v10 = grid[rowOff + c + 1];
              const v11 = grid[nextRowOff + c + 1];
              const v01 = grid[nextRowOff + c];

              const mask =
                (v00 >= thr ? 8 : 0) |
                (v10 >= thr ? 4 : 0) |
                (v11 >= thr ? 2 : 0) |
                (v01 >= thr ? 1 : 0);
              if (mask === 0 || mask === 15) continue;

              const edges = MS_EDGES[mask];
              for (let e = 0; e < edges.length; e += 2) {
                const pA = interpEdge(edges[e], c, r, v00, v10, v11, v01, iso);
                const pB = interpEdge(edges[e + 1], c, r, v00, v10, v11, v01, iso);
                segs.push(
                  ox + pA[0] * scaleX,
                  oy + pA[1] * scaleY,
                  ox + pB[0] * scaleX,
                  oy + pB[1] * scaleY
                );
              }
            }
          }
          if (!segs.length) continue;

          visCtx.beginPath();
          for (let s = 0; s < segs.length; s += 4) {
            visCtx.moveTo(segs[s], segs[s + 1]);
            visCtx.lineTo(segs[s + 2], segs[s + 3]);
          }
          visCtx.setLineDash(spec.dash || []);
          if (spec.halo) {
            visCtx.strokeStyle = "rgba(255, 255, 255, 0.72)";
            visCtx.lineWidth = 2.8;
            visCtx.stroke();
          }
          visCtx.strokeStyle = spec.color;
          visCtx.lineWidth = spec.width;
          visCtx.stroke();
        }
      };

      traceHazardGrid(hazardTierGrid, [
        { thr: 2, iso: 1.5, color: "#9e640c", width: 1.1, dash: [4, 3], halo: false },
        { thr: 3, iso: 2.5, color: "#7c1d13", width: 1.65, dash: null, halo: true },
        { thr: 4, iso: 3.5, color: "#47091e", width: 1.85, dash: null, halo: false },
      ]);
      if (state.distinctHazardColors && hazardAltTierGrid) {
        traceHazardGrid(hazardAltTierGrid, [
          { thr: 2, iso: 1.5, color: "#0c6e62", width: 1.1, dash: [4, 3], halo: false },
          { thr: 3, iso: 2.5, color: "#074742", width: 1.65, dash: null, halo: true },
          { thr: 4, iso: 3.5, color: "#022224", width: 1.85, dash: null, halo: false },
        ]);
      }
      visCtx.setLineDash([]);
      visCtx.restore();
      return;
    }

    for (let i = 0; i < checkedCids.length; i++) {
      const cid = checkedCids[i];
      const meta = tier1.contamMeta[cid];
      const qMcl = meta.tables.qMcl;
      const buf = isHolistic ? scratchTot[cid] : scratchVer[cid];
      if (!buf) continue;

      const segs = [];
      for (let r = rStart; r <= rEnd; r++) {
        const rowOff = r * nx;
        const nextRowOff = rowOff + nx;
        for (let c = cStart; c <= cEnd; c++) {
          const q00 = buf[rowOff + c];
          const q10 = buf[rowOff + c + 1];
          const q11 = buf[nextRowOff + c + 1];
          const q01 = buf[nextRowOff + c];

          const mask =
            (q00 >= qMcl ? 8 : 0) |
            (q10 >= qMcl ? 4 : 0) |
            (q11 >= qMcl ? 2 : 0) |
            (q01 >= qMcl ? 1 : 0);
          if (mask === 0 || mask === 15) continue;

          const edges = MS_EDGES[mask];
          for (let e = 0; e < edges.length; e += 2) {
            const pA = interpEdge(edges[e], c, r, q00, q10, q11, q01, qMcl);
            const pB = interpEdge(edges[e + 1], c, r, q00, q10, q11, q01, qMcl);
            segs.push(
              ox + pA[0] * scaleX,
              oy + pA[1] * scaleY,
              ox + pB[0] * scaleX,
              oy + pB[1] * scaleY
            );
          }
        }
      }

      if (!segs.length) continue;

      // Subtle white contrast halo
      visCtx.beginPath();
      for (let s = 0; s < segs.length; s += 4) {
        visCtx.moveTo(segs[s], segs[s + 1]);
        visCtx.lineTo(segs[s + 2], segs[s + 3]);
      }
      visCtx.strokeStyle = "rgba(255, 255, 255, 0.58)";
      visCtx.lineWidth = 2.6;
      visCtx.stroke();

      // Crisp MCL contour line
      visCtx.strokeStyle = meta.contourColor || meta.color;
      visCtx.lineWidth = 1.35;
      visCtx.stroke();
    }

    visCtx.restore();
  }

  function syncCanvasSize() {
    if (!map || !visCanvas || !visCtx) return;
    const size = map.getSize();
    cssW = Math.max(1, Math.round(size.x));
    cssH = Math.max(1, Math.round(size.y));
    dpr = Math.min((typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1, MAX_DPR);

    const pixW = Math.max(1, Math.round(cssW * dpr));
    const pixH = Math.max(1, Math.round(cssH * dpr));
    if (visCanvas.width !== pixW || visCanvas.height !== pixH) {
      visCanvas.width = pixW;
      visCanvas.height = pixH;
    }
    visCanvas.style.width = `${cssW}px`;
    visCanvas.style.height = `${cssH}px`;

    const topLeft = map.containerPointToLayerPoint([0, 0]);
    if (typeof L !== "undefined" && L.DomUtil) {
      L.DomUtil.setTransform(visCanvas, topLeft, 1);
    }
    visCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  const BZ_HAZARD_SOLID = [
    0,
    packRgba(110, 147, 181, 122),
    packRgba(227, 157, 37, 199),
    packRgba(201, 59, 43, 219),
    packRgba(122, 22, 56, 235),
  ];
  const BZ_HAZARD_EST_HI = [
    0,
    packRgba(110, 147, 181, 104),
    packRgba(227, 157, 37, 178),
    packRgba(201, 59, 43, 200),
    packRgba(122, 22, 56, 218),
  ];
  const BZ_HAZARD_EST_LO = [
    0,
    packRgba(110, 147, 181, 56),
    packRgba(227, 157, 37, 112),
    packRgba(201, 59, 43, 138),
    packRgba(122, 22, 56, 160),
  ];

  function ensureSiteTmpCanvas(minW, minH) {
    if (typeof document === "undefined") return false;
    const reqW = Math.max(1, Math.min(cssW || 1024, minW));
    const reqH = Math.max(1, Math.min(cssH || 1024, minH));
    if (!siteTmpCanvas) {
      siteTmpCanvas = document.createElement("canvas");
      siteTmpCanvas.width = reqW;
      siteTmpCanvas.height = reqH;
      siteTmpCtx = siteTmpCanvas.getContext("2d");
      siteTmpImageData = siteTmpCtx.createImageData(reqW, reqH);
      siteTmpImg32 = new Uint32Array(siteTmpImageData.data.buffer);
    } else if (siteTmpCanvas.width < reqW || siteTmpCanvas.height < reqH) {
      const nextW = Math.max(siteTmpCanvas.width, reqW);
      const nextH = Math.max(siteTmpCanvas.height, reqH);
      siteTmpCanvas.width = nextW;
      siteTmpCanvas.height = nextH;
      siteTmpImageData = siteTmpCtx.createImageData(nextW, nextH);
      siteTmpImg32 = new Uint32Array(siteTmpImageData.data.buffer);
    }
    return true;
  }

  function ensureSiteContourGrid(n) {
    if (!siteContourGrid || siteContourGrid.length < n) {
      siteContourGrid = new Float32Array(n);
    }
    return siteContourGrid;
  }

  function getBenzeneMeta() {
    if (tier1 && tier1.contamMeta && tier1.contamMeta[3]) {
      return tier1.contamMeta[3];
    }
    const def = CONTAMINANT_DEFS[3];
    const merged = {
      ...def,
      cMin: def.defaultMin,
      cMax: def.defaultMax,
      cAdv: def.defaultAdv,
      cMcl: def.defaultMcl,
      unitScale: 1.0,
    };
    return { ...merged, tables: buildContaminantTables(merged) };
  }

  function collectVisibleBenzeneItems() {
    const siteData = getActiveBenzeneSiteData();
    if (!siteData || !map || !state.contaminants.includes("benzene")) return null;

    const horizon = state.horizon;
    if (horizon === 2) return null; // L3 strictly 0 everywhere

    const model = siteData.model || BENZENE_SITE_DEFAULTS;
    const cMin = Number(model.c_min_ugL ?? 0.5);
    const cMax = Number(model.c_max_ugL ?? 2500.0);
    const isHolistic = state.confidence === "holistic";
    const dwKey = resolveActiveDewateringKey(state.year, state.scenario, state.dewateringGpm);
    const dwGrid = dwKey ? siteData.dewateringDecoded[dwKey] || null : null;
    const replacesId = dwGrid ? dwGrid.replaces_site_id || "0-003436" : null;

    // L2 strictly 0 everywhere except dewatering L2 grid if non-zero
    if (horizon === 1 && (!dwGrid || !dwGrid.hasL2)) {
      return null;
    }

    const items = [];
    const padPx = 4;

    if (dwGrid && (horizon === 1 ? dwGrid.hasL2 : dwGrid.hasL1 || dwGrid.hasL2)) {
      const b = dwGrid.bounds_wgs84;
      const pNW = map.latLngToContainerPoint([b[1][0], b[0][1]]);
      const pSE = map.latLngToContainerPoint([b[0][0], b[1][1]]);
      const x0 = Math.floor(Math.min(pNW.x, pSE.x)) - padPx;
      const x1 = Math.ceil(Math.max(pNW.x, pSE.x)) + padPx;
      const y0 = Math.floor(Math.min(pNW.y, pSE.y)) - padPx;
      const y1 = Math.ceil(Math.max(pNW.y, pSE.y)) + padPx;
      if (x1 >= 0 && x0 <= cssW && y1 >= 0 && y0 <= cssH) {
        items.push({
          kind: "dewatering",
          dwGrid,
          isVerified: true,
          bx0: Math.max(0, x0),
          by0: Math.max(0, y0),
          bx1: Math.min(cssW, x1),
          by1: Math.min(cssH, y1),
        });
      }
    }

    if (horizon !== 1) {
      const sites = siteData.sites;
      for (let i = 0; i < sites.length; i++) {
        const s = sites[i];
        if (replacesId && s.id === replacesId) continue;
        if (!isHolistic && s.track !== "verified") continue;

        const c0 = evalSiteC0AtYear(s, state.year, state.scenario, cMin);
        if (c0 < cMin) continue;

        const pNW = map.latLngToContainerPoint([s.lat + s._dLatDeg, s.lon - s._dLonDeg]);
        const pSE = map.latLngToContainerPoint([s.lat - s._dLatDeg, s.lon + s._dLonDeg]);
        const x0 = Math.floor(Math.min(pNW.x, pSE.x)) - padPx;
        const x1 = Math.ceil(Math.max(pNW.x, pSE.x)) + padPx;
        const y0 = Math.floor(Math.min(pNW.y, pSE.y)) - padPx;
        const y1 = Math.ceil(Math.max(pNW.y, pSE.y)) + padPx;
        if (x1 < 0 || x0 > cssW || y1 < 0 || y0 > cssH) continue;

        items.push({
          kind: "domenico",
          site: s,
          evalParams: buildDomenicoSiteEval(s, c0, model),
          isVerified: s.track === "verified",
          bx0: Math.max(0, x0),
          by0: Math.max(0, y0),
          bx1: Math.min(cssW, x1),
          by1: Math.min(cssH, y1),
        });
      }
    }

    if (!items.length) return null;
    return { items, model, cMin, cMax, isHolistic, horizon };
  }

  function mergeOverlappingItemBoxes(items) {
    const clusters = items.map((it) => ({
      bx0: it.bx0,
      by0: it.by0,
      bx1: it.bx1,
      by1: it.by1,
      items: [it],
    }));
    let merged = true;
    while (merged) {
      merged = false;
      for (let i = 0; i < clusters.length; i++) {
        const a = clusters[i];
        for (let j = i + 1; j < clusters.length; j++) {
          const b = clusters[j];
          if (a.bx0 <= b.bx1 && a.bx1 >= b.bx0 && a.by0 <= b.by1 && a.by1 >= b.by0) {
            a.bx0 = Math.min(a.bx0, b.bx0);
            a.by0 = Math.min(a.by0, b.by0);
            a.bx1 = Math.max(a.bx1, b.bx1);
            a.by1 = Math.max(a.by1, b.by1);
            for (let k = 0; k < b.items.length; k++) a.items.push(b.items[k]);
            clusters.splice(j, 1);
            merged = true;
            break;
          }
        }
        if (merged) break;
      }
    }
    return clusters;
  }

  function drawBenzeneSitesFill(bundle) {
    if (!bundle || !visCtx || !map) return;
    const { items, cMin, cMax, isHolistic, horizon } = bundle;
    const zoom = typeof map.getZoom === "function" ? map.getZoom() : 14;
    const isHazard = state.renderStyle === "hazard";
    const meta = getBenzeneMeta();
    const tables = meta.tables;
    const cAdv = Number(meta.cAdv) || 1.0;
    const cMcl = Number(meta.cMcl) || 5.0;
    const c3Mcl = 3.0 * cMcl;
    const logMin = Math.log10(meta.cMin > 0 ? meta.cMin : 0.5);
    const logSpan = Math.log10((meta.cMax > meta.cMin ? meta.cMax : 2500.0)) - logMin;
    const invLogSpan254 = 254.0 / logSpan;

    // Native screen resolution: 1 CSS px at street zoom (>= 15) and valley-wide zoom (<= 12,
    // with 2x2 subpixel peak inside exact pixel cell so thin 20-35 m plumes stay crisp without
    // fake inflation), 2 CSS px at intermediate zoom (13-14).
    const step = zoom >= 15 || zoom <= 12 ? 1 : 2;
    const subSample2x2 = zoom <= 12;

    const clusters = mergeOverlappingItemBoxes(items);

    const evalClusterAtUtm = (clItems, ux, uy) => {
      let ver = 0.0;
      let est = 0.0;
      for (let i = 0; i < clItems.length; i++) {
        const it = clItems[i];
        let c = 0.0;
        if (it.kind === "dewatering") {
          c = sampleDewateringGridAtUtm(it.dwGrid, ux, uy, horizon, cMin);
        } else {
          const p = it.evalParams;
          const east = ux - p.ux;
          const north = uy - p.uy;
          if (east * east + north * north <= p.maxRadSq) {
            const dx = east * p.fx + north * p.fy;
            const dy = east * p.fy - north * p.fx;
            c = evalDomenicoPrecomp(dx, dy, p);
          }
        }
        if (c >= cMin) {
          if (it.isVerified) ver += c;
          else est += c;
        }
      }
      if (ver > cMax) ver = cMax;
      if (est > cMax) est = cMax;
      const tot = ver + est > cMax ? cMax : ver + est;
      return [ver, tot];
    };

    const hazardTierOf = (c) => {
      if (c < cMin) return 0;
      if (c < cAdv) return 1;
      if (c < cMcl) return 2;
      if (c < c3Mcl) return 3;
      return 4;
    };

    visCtx.save();
    visCtx.imageSmoothingEnabled = step > 1;

    for (let ci = 0; ci < clusters.length; ci++) {
      const cl = clusters[ci];
      const boxW = cl.bx1 - cl.bx0;
      const boxH = cl.by1 - cl.by0;
      if (boxW <= 0 || boxH <= 0) continue;

      const gw = Math.max(1, Math.ceil(boxW / step));
      const gh = Math.max(1, Math.ceil(boxH / step));
      if (!ensureSiteTmpCanvas(gw, gh)) continue;

      // Exact local affine mapping from CSS px -> UTM 12N (< 2 cm accuracy over site box)
      const ll00 = map.containerPointToLatLng([cl.bx0, cl.by0]);
      const ll10 = map.containerPointToLatLng([cl.bx0 + boxW, cl.by0]);
      const ll01 = map.containerPointToLatLng([cl.bx0, cl.by0 + boxH]);
      const [ux00, uy00] = latLngToUtm12n(ll00.lat, ll00.lng);
      const [ux10, uy10] = latLngToUtm12n(ll10.lat, ll10.lng);
      const [ux01, uy01] = latLngToUtm12n(ll01.lat, ll01.lng);
      const duxDpx = (ux10 - ux00) / boxW;
      const duyDpx = (uy10 - uy00) / boxW;
      const duxDpy = (ux01 - ux00) / boxH;
      const duyDpy = (uy01 - uy00) / boxH;

      const stride = siteTmpCanvas.width;
      const img32 = siteTmpImg32;
      const clItems = cl.items;
      let anyDrawn = false;

      for (let r = 0; r < gh; r++) {
        const pyOff = (r + 0.5) * step;
        const rowUx0 = ux00 + pyOff * duxDpy;
        const rowUy0 = uy00 + pyOff * duyDpy;
        const rowBase = r * stride;
        for (let c = 0; c < gw; c++) {
          const pxOff = (c + 0.5) * step;
          let ver = 0.0;
          let tot = 0.0;

          if (!subSample2x2) {
            const ux = rowUx0 + pxOff * duxDpx;
            const uy = rowUy0 + pxOff * duyDpx;
            [ver, tot] = evalClusterAtUtm(clItems, ux, uy);
          } else {
            // 2x2 subpixel peak strictly inside this 1x1 CSS pixel footprint
            for (let sy = -0.25; sy <= 0.25; sy += 0.5) {
              const sUx0 = rowUx0 + sy * duxDpy;
              const sUy0 = rowUy0 + sy * duyDpy;
              for (let sx = -0.25; sx <= 0.25; sx += 0.5) {
                const ux = sUx0 + (pxOff + sx) * duxDpx;
                const uy = sUy0 + (pxOff + sx) * duyDpx;
                const [sv, st] = evalClusterAtUtm(clItems, ux, uy);
                if (sv > ver) ver = sv;
                if (st > tot) tot = st;
              }
            }
          }

          const disp = isHolistic ? tot : ver;
          if (disp < cMin) {
            img32[rowBase + c] = 0;
            continue;
          }

          anyDrawn = true;
          if (isHazard) {
            const tier = hazardTierOf(disp);
            const verTier = hazardTierOf(ver);
            if (!isHolistic || verTier >= tier) {
              img32[rowBase + c] = BZ_HAZARD_SOLID[tier];
            } else {
              img32[rowBase + c] = ((r + c) & 1) === 0 ? BZ_HAZARD_EST_HI[tier] : BZ_HAZARD_EST_LO[tier];
            }
          } else {
            const qRaw = Math.round(1 + (Math.log10(disp) - logMin) * invLogSpan254);
            const q = qRaw < 1 ? 1 : qRaw > 255 ? 255 : qRaw;
            if (!isHolistic || ver >= cMin) {
              img32[rowBase + c] = tables.lutSolid[q];
            } else {
              img32[rowBase + c] = ((r + c) & 1) === 0 ? tables.lutEstHi[q] : tables.lutEstLo[q];
            }
          }
        }
      }

      if (anyDrawn) {
        siteTmpCtx.putImageData(siteTmpImageData, 0, 0, 0, 0, gw, gh);
        visCtx.drawImage(siteTmpCanvas, 0, 0, gw, gh, cl.bx0, cl.by0, gw * step, gh * step);
      }
    }

    visCtx.restore();
  }

  function strokeContourSegments(segs, spec) {
    if (!segs.length) return;
    visCtx.beginPath();
    for (let s = 0; s < segs.length; s += 4) {
      visCtx.moveTo(segs[s], segs[s + 1]);
      visCtx.lineTo(segs[s + 2], segs[s + 3]);
    }
    visCtx.setLineDash(spec.dash || []);
    if (spec.halo) {
      visCtx.strokeStyle = spec.haloColor || "rgba(255, 255, 255, 0.72)";
      visCtx.lineWidth = spec.haloWidth || 2.6;
      visCtx.stroke();
    }
    visCtx.strokeStyle = spec.color;
    visCtx.lineWidth = spec.width;
    visCtx.stroke();
  }

  function drawBenzeneSitesContours(bundle) {
    if (!bundle || !visCtx || !map) return;
    if (state.scrubbing || isZooming || isPanning) return;

    const { items, model, cMin, horizon } = bundle;
    const zoom = typeof map.getZoom === "function" ? map.getZoom() : 14;
    const isHazard = state.renderStyle === "hazard";
    const aT = Number(model.aT_m ?? 0.5);

    const levels = isHazard
      ? [
          { thr: 1.0, color: "#9e640c", width: 1.1, dash: [4, 3], halo: false },
          {
            thr: 5.0,
            color: "#7c1d13",
            width: zoom <= 12 ? 1.2 : 1.55,
            dash: null,
            halo: true,
            haloColor: "rgba(255, 255, 255, 0.72)",
            haloWidth: zoom <= 12 ? 2.1 : 2.6,
          },
          { thr: 15.0, color: "#47091e", width: zoom <= 12 ? 1.25 : 1.75, dash: null, halo: false },
        ]
      : [
          {
            thr: 5.0,
            color: "#571430",
            width: zoom <= 12 ? 1.2 : 1.35,
            dash: null,
            halo: true,
            haloColor: zoom <= 12 ? "rgba(255, 255, 255, 0.65)" : "rgba(255, 255, 255, 0.58)",
            haloWidth: zoom <= 12 ? 2.0 : 2.4,
          },
        ];

    const segsByLevel = levels.map(() => []);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];

      if (it.kind === "dewatering") {
        const dw = it.dwGrid;
        // 5 m bilinear grid padded by 1 ring of zeros for closed crisp contours
        const gStep = 5.0;
        const nCol = Math.ceil((dw.nx * dw.dx_m) / gStep) + 3;
        const nRow = Math.ceil((dw.ny * dw.dx_m) / gStep) + 3;
        const grid = ensureSiteContourGrid(nCol * nRow);
        const ux0 = dw.x_min_utm - gStep;
        const uy0 = dw.y_max_utm + gStep;
        let maxVal = 0.0;
        for (let r = 0; r < nRow; r++) {
          const uy = uy0 - r * gStep;
          const roff = r * nCol;
          for (let c = 0; c < nCol; c++) {
            const ux = ux0 + c * gStep;
            const v = sampleDewateringGridAtUtm(dw, ux, uy, horizon, cMin);
            grid[roff + c] = v;
            if (v > maxVal) maxVal = v;
          }
        }
        if (maxVal < levels[0].thr) continue;

        for (let lv = 0; lv < levels.length; lv++) {
          const thr = levels[lv].thr;
          if (maxVal < thr) continue;
          const segs = segsByLevel[lv];
          for (let r = 0; r < nRow - 1; r++) {
            const r0 = r * nCol;
            const r1 = r0 + nCol;
            for (let c = 0; c < nCol - 1; c++) {
              const v00 = grid[r0 + c];
              const v10 = grid[r0 + c + 1];
              const v11 = grid[r1 + c + 1];
              const v01 = grid[r1 + c];
              const mask =
                (v00 >= thr ? 8 : 0) |
                (v10 >= thr ? 4 : 0) |
                (v11 >= thr ? 2 : 0) |
                (v01 >= thr ? 1 : 0);
              if (mask === 0 || mask === 15) continue;
              const edges = MS_EDGES[mask];
              for (let e = 0; e < edges.length; e += 2) {
                const pA = interpEdge(edges[e], c, r, v00, v10, v11, v01, thr);
                const pB = interpEdge(edges[e + 1], c, r, v00, v10, v11, v01, thr);
                const [latA, lonA] = utm12nToLatLng(ux0 + pA[0] * gStep, uy0 - pA[1] * gStep);
                const [latB, lonB] = utm12nToLatLng(ux0 + pB[0] * gStep, uy0 - pB[1] * gStep);
                const scA = map.latLngToContainerPoint([latA, lonA]);
                const scB = map.latLngToContainerPoint([latB, lonB]);
                segs.push(scA.x, scA.y, scB.x, scB.y);
              }
            }
          }
        }
        continue;
      }

      // Domenico site: aligned local 5 m grid (2.5 m for very compact <= 80 m plumes)
      const p = it.evalParams;
      if (p.c0 < levels[0].thr) continue;
      const gStep = p.maxRad <= 80 ? 2.5 : 5.0;
      const dxMin = Math.floor((p.minDx - gStep) / gStep) * gStep;
      const dxMax = Math.ceil((p.maxRad + gStep) / gStep) * gStep;
      const halfY = Math.ceil(
        (Math.max(25.0, p.halfW + 3.5 * Math.sqrt(2.0 * aT * Math.max(p.maxRad, 10.0))) + gStep) / gStep
      ) * gStep;

      const nCol = Math.floor((dxMax - dxMin) / gStep) + 1;
      const nRow = Math.floor((2.0 * halfY) / gStep) + 1;
      const grid = ensureSiteContourGrid(nCol * nRow);
      let maxVal = 0.0;
      for (let r = 0; r < nRow; r++) {
        const dy = -halfY + r * gStep;
        const roff = r * nCol;
        for (let c = 0; c < nCol; c++) {
          const dx = dxMin + c * gStep;
          const v = evalDomenicoPrecomp(dx, dy, p);
          grid[roff + c] = v;
          if (v > maxVal) maxVal = v;
        }
      }
      if (maxVal < levels[0].thr) continue;

      for (let lv = 0; lv < levels.length; lv++) {
        const thr = levels[lv].thr;
        if (maxVal < thr) continue;
        const segs = segsByLevel[lv];
        for (let r = 0; r < nRow - 1; r++) {
          const r0 = r * nCol;
          const r1 = r0 + nCol;
          for (let c = 0; c < nCol - 1; c++) {
            const v00 = grid[r0 + c];
            const v10 = grid[r0 + c + 1];
            const v11 = grid[r1 + c + 1];
            const v01 = grid[r1 + c];
            const mask =
              (v00 >= thr ? 8 : 0) |
              (v10 >= thr ? 4 : 0) |
              (v11 >= thr ? 2 : 0) |
              (v01 >= thr ? 1 : 0);
            if (mask === 0 || mask === 15) continue;
            const edges = MS_EDGES[mask];
            for (let e = 0; e < edges.length; e += 2) {
              const pA = interpEdge(edges[e], c, r, v00, v10, v11, v01, thr);
              const pB = interpEdge(edges[e + 1], c, r, v00, v10, v11, v01, thr);
              const dxA = dxMin + pA[0] * gStep;
              const dyA = -halfY + pA[1] * gStep;
              const dxB = dxMin + pB[0] * gStep;
              const dyB = -halfY + pB[1] * gStep;
              const [latA, lonA] = utm12nToLatLng(
                p.ux + dxA * p.fx + dyA * p.fy,
                p.uy + dxA * p.fy - dyA * p.fx
              );
              const [latB, lonB] = utm12nToLatLng(
                p.ux + dxB * p.fx + dyB * p.fy,
                p.uy + dxB * p.fy - dyB * p.fx
              );
              const scA = map.latLngToContainerPoint([latA, lonA]);
              const scB = map.latLngToContainerPoint([latB, lonB]);
              segs.push(scA.x, scA.y, scB.x, scB.y);
            }
          }
        }
      }
    }

    visCtx.save();
    visCtx.lineCap = "round";
    visCtx.lineJoin = "round";
    for (let lv = 0; lv < levels.length; lv++) {
      strokeContourSegments(segsByLevel[lv], levels[lv]);
    }
    visCtx.setLineDash([]);
    visCtx.restore();
  }

  function renderViewportNow() {
    rafId = null;
    if (!map || !visCanvas || !visCtx) return;

    syncCanvasSize();
    visCtx.clearRect(0, 0, cssW, cssH);

    if (!state.visible || !tier1 || !offCanvas || state.contaminants.length === 0) {
      visCanvas.style.visibility = "hidden";
      return;
    }
    visCanvas.style.visibility = "visible";

    if (compositeDirty) {
      recompositeOffscreen();
    }

    const ptNW = map.latLngToContainerPoint([tier1.latNW, tier1.lonNW]);
    const ptSE = map.latLngToContainerPoint([tier1.latSE, tier1.lonSE]);
    const drawW = ptSE.x - ptNW.x;
    const drawH = ptSE.y - ptNW.y;
    if (drawW <= 0 || drawH <= 0) return;

    visCtx.save();
    visCtx.imageSmoothingEnabled = true;
    visCtx.drawImage(offCanvas, ptNW.x, ptNW.y, drawW, drawH);
    visCtx.restore();

    const bzBundle = collectVisibleBenzeneItems();
    if (bzBundle) {
      drawBenzeneSitesFill(bzBundle);
    }

    drawContoursViewport(ptNW, ptSE);

    if (bzBundle) {
      drawBenzeneSitesContours(bzBundle);
    }
  }

  function scheduleDraw() {
    if (!map || !visCanvas) return;
    if (rafId !== null) return;
    if (typeof requestAnimationFrame === "function") {
      rafId = requestAnimationFrame(renderViewportNow);
    } else {
      renderViewportNow();
    }
  }

  function scheduleContourRepaint() {
    clearTimeout(contourTimer);
    contourTimer = setTimeout(() => {
      contourTimer = null;
      scheduleDraw();
    }, CONTOUR_DEBOUNCE_MS);
  }

  function onZoomAnim(e) {
    if (!map || !visCanvas || typeof L === "undefined") return;
    isZooming = true;
    const scale = map.getZoomScale(e.zoom);
    const topLeftLatLng = map.containerPointToLatLng([0, 0]);
    const offset = map._latLngToNewLayerPoint(topLeftLatLng, e.zoom, e.center);
    L.DomUtil.setTransform(visCanvas, offset, scale);
  }

  function onZoomStart() {
    isZooming = true;
  }

  function onZoomEnd() {
    isZooming = false;
    scheduleDraw();
  }

  function onMoveStart() {
    isPanning = true;
  }

  function onMoveEnd() {
    isPanning = false;
    scheduleDraw();
  }

  function onResize() {
    scheduleDraw();
  }

  function createLeafletLayer() {
    if (typeof L === "undefined") {
      throw new Error("Leaflet (L) is not available.");
    }
    const PlumeLayer = L.Layer.extend({
      onAdd(targetMap) {
        map = targetMap;
        let flowPane = targetMap.getPane("flowPane");
        if (!flowPane) {
          flowPane = targetMap.createPane("flowPane");
          flowPane.style.zIndex = "395";
          flowPane.style.pointerEvents = "none";
        }
        visCanvas = L.DomUtil.create("canvas", "valley-plumes-canvas leaflet-zoom-animated");
        visCanvas.style.position = "absolute";
        visCanvas.style.top = "0";
        visCanvas.style.left = "0";
        visCanvas.style.pointerEvents = "none";
        flowPane.appendChild(visCanvas);
        visCtx = visCanvas.getContext("2d");

        targetMap.on("zoomanim", onZoomAnim);
        targetMap.on("zoomstart", onZoomStart);
        targetMap.on("zoomend", onZoomEnd);
        targetMap.on("movestart", onMoveStart);
        targetMap.on("moveend", onMoveEnd);
        targetMap.on("resize", onResize);

        scheduleDraw();
      },
      onRemove(targetMap) {
        if (rafId !== null && typeof cancelAnimationFrame === "function") {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        clearTimeout(contourTimer);
        contourTimer = null;

        targetMap.off("zoomanim", onZoomAnim);
        targetMap.off("zoomstart", onZoomStart);
        targetMap.off("zoomend", onZoomEnd);
        targetMap.off("movestart", onMoveStart);
        targetMap.off("moveend", onMoveEnd);
        targetMap.off("resize", onResize);

        if (visCanvas && visCanvas.parentNode) {
          visCanvas.parentNode.removeChild(visCanvas);
        }
        visCanvas = null;
        visCtx = null;
        map = null;
      },
    });
    return new PlumeLayer();
  }

  function latLngToGridPixel(lat, lon) {
    if (!tier1 || !Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) {
      return null;
    }
    const [mx, my] = lonLatToMerc3857(lon, lat);
    const col = Math.floor((mx - tier1.xMin) / tier1.dx);
    const row = Math.floor((tier1.yMax - my) / tier1.dy);
    if (col < 0 || col >= tier1.nx || row < 0 || row >= tier1.ny) {
      return null;
    }
    const pix = row * tier1.nx + col;
    const kAct = tier1.activeMap[pix];
    return { row, col, pix, kAct, active: kAct >= 0 };
  }

  function ensureColumnCache() {
    if (!tier1) return null;
    const key = [
      state.contaminants.join(","),
      state.year,
      state.scenario,
      state.confidence,
      state.dewateringGpm,
      Array.from(tier2Map.keys()).sort().join(","),
    ].join("|");
    if (colCache && colCacheKey === key) return colCache;

    if (!colCache) colCache = new Map();
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;
    const checkedCids = state.contaminants
      .map((name) => CID_BY_NAME.get(name))
      .filter((cid) => cid !== undefined && cid < tier1.nContam);

    for (const cid of checkedCids) {
      if (cid === 3) continue; // Benzene uses analytical site-scale + 10 m dewatering sampler
      let entry = colCache.get(cid);
      if (!entry) {
        entry = {
          ver: [new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix)],
          tot: [new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix)],
        };
        colCache.set(cid, entry);
      }
      for (let h = 0; h < 3; h++) {
        decodeContaminantPlane(cid, h, 0, entry.ver[h]);
        if (isHolistic) {
          decodeContaminantPlane(cid, h, 1, entry.tot[h]);
        }
      }
    }
    colCacheKey = key;
    return colCache;
  }

  // ---- Public API ----

  async function init() {
    if (initialized && tier1) {
      return { meta: getMeta(), summary };
    }
    if (initPromise) return initPromise;

    initError = null;
    const binUrl = resolveAssetUrl("data/valley_plumes_2026_init.bin", basePath);
    const sumUrl = resolveAssetUrl("data/valley_30yr_summary.json", basePath);

    initPromise = Promise.all([
      fetch(binUrl).then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${binUrl}`);
        return resp.arrayBuffer();
      }),
      fetch(sumUrl, { headers: { Accept: "application/json" } })
        .then((resp) => (resp.ok ? resp.json() : null))
        .catch(() => null),
    ])
      .then(([binBuf, sumJson]) => {
        tier1 = parseTier1Buffer(binBuf);
        summary = sumJson || null;
        ensureOffscreen(tier1.nx, tier1.ny);
        initialized = true;
        compositeDirty = true;
        colCacheKey = "";
        triggerNeededTier2Fetches();
        scheduleDraw();
        notify();
        return { meta: getMeta(), summary };
      })
      .catch((err) => {
        initError = err;
        initPromise = null;
        throw err;
      });

    return initPromise;
  }

  function attachToMap(leafletMap) {
    if (!leafletMap) return;
    if (map === leafletMap && leafletLayer) return;
    detachFromMap();
    leafletLayer = createLeafletLayer();
    leafletLayer.addTo(leafletMap);
  }

  function detachFromMap() {
    if (map && leafletLayer) {
      map.removeLayer(leafletLayer);
    }
    leafletLayer = null;
  }

  function setState(patch = {}) {
    if (!patch || typeof patch !== "object") return getState();

    let needsRecomposite = false;
    let needsDrawOnly = false;
    const wasScrubbing = state.scrubbing;

    if (patch.contaminants !== undefined) {
      const next = normalizeContaminantList(patch.contaminants);
      if (next.join(",") !== state.contaminants.join(",")) {
        state.contaminants = next;
        for (const name of next) touchTier2(name);
        enforceTier2MemoryCap();
        needsRecomposite = true;
      }
    }
    if (patch.year !== undefined) {
      const minHistYear = getMinHistYear();
      const rawYr = Number(patch.year);
      const yr = Math.max(minHistYear, Math.min(MAX_SIM_YEAR, Number.isFinite(rawYr) ? rawYr : 2026));
      if (yr !== state.year) {
        state.year = yr;
        needsRecomposite = true;
      }
    }
    if (patch.scenario !== undefined) {
      const sc = normalizeScenario(patch.scenario);
      if (sc !== state.scenario) {
        state.scenario = sc;
        needsRecomposite = true;
      }
    }
    if (patch.horizon !== undefined) {
      const h = normalizeHorizon(patch.horizon);
      if (h !== state.horizon) {
        state.horizon = h;
        needsRecomposite = true;
      }
    }
    if (patch.confidence !== undefined) {
      const cf = normalizeConfidence(patch.confidence);
      if (cf !== state.confidence) {
        state.confidence = cf;
        needsRecomposite = true;
      }
    }
    if (patch.renderStyle !== undefined) {
      const rs = normalizeRenderStyle(patch.renderStyle);
      if (rs !== state.renderStyle) {
        state.renderStyle = rs;
        needsRecomposite = true;
      }
    }
    if (patch.distinctHazardColors !== undefined) {
      const dhc = Boolean(patch.distinctHazardColors);
      if (dhc !== state.distinctHazardColors) {
        state.distinctHazardColors = dhc;
        needsRecomposite = true;
      }
    }
    if (patch.dewateringGpm !== undefined) {
      const gpm = Number(patch.dewateringGpm) || 0;
      if (gpm !== state.dewateringGpm) {
        state.dewateringGpm = gpm;
        needsRecomposite = true;
      }
    }
    if (patch.visible !== undefined) {
      const vis = Boolean(patch.visible);
      if (vis !== state.visible) {
        state.visible = vis;
        needsDrawOnly = true;
      }
    }
    if (patch.scrubbing !== undefined) {
      state.scrubbing = Boolean(patch.scrubbing);
    }

    triggerNeededTier2Fetches();

    if (needsRecomposite) {
      compositeDirty = true;
      colCacheKey = "";
      if (activeDecodedTrack) activeDecodedTrack.fill(0);
      scheduleDraw();
    } else if (needsDrawOnly) {
      scheduleDraw();
    }

    if (wasScrubbing && !state.scrubbing) {
      scheduleContourRepaint();
    }

    notify();
    return getState();
  }

  function getState() {
    const loadingList = Array.from(inflightMap.keys());
    if (benzeneSiteInflight && !loadingList.includes("benzene")) {
      loadingList.push("benzene");
    }
    return {
      contaminants: state.contaminants.slice(),
      year: state.year,
      scenario: state.scenario,
      horizon: state.horizon,
      horizonId: HORIZON_DEFS[state.horizon]?.id || "L1",
      confidence: state.confidence,
      renderStyle: state.renderStyle,
      distinctHazardColors: state.distinctHazardColors,
      dewateringGpm: state.dewateringGpm,
      scrubbing: state.scrubbing,
      visible: state.visible,
      initialized,
      error: initError ? String(initError.message || initError) : null,
      loadingContaminants: loadingList,
      loadedTier2: Array.from(tier2Map.keys()),
      benzeneSiteLoaded: Boolean(getActiveBenzeneSiteData()),
    };
  }

  function subscribe(fn) {
    if (typeof fn !== "function") return () => {};
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  function concToQuantU8(conc, meta) {
    const cMin = Number(meta.cMin) > 0 ? Number(meta.cMin) : 0.5;
    const cMax = Number(meta.cMax) > cMin ? Number(meta.cMax) : 2500.0;
    if (!(conc >= cMin)) return 0;
    if (conc >= cMax) return 255;
    const lmin = Math.log10(cMin);
    const lspan = Math.log10(cMax) - lmin;
    return Math.max(1, Math.min(255, Math.round(1 + (254 * (Math.log10(conc) - lmin)) / lspan)));
  }

  function hazardTierForConc(conc, meta) {
    const cMin = Number(meta.cMin) > 0 ? Number(meta.cMin) : 0.5;
    const cAdv = Number(meta.cAdv) > 0 ? Number(meta.cAdv) : 1.0;
    const cMcl = Number(meta.cMcl) > 0 ? Number(meta.cMcl) : 5.0;
    if (conc < cMin) return 0;
    if (conc < cAdv) return 1;
    if (conc < cMcl) return 2;
    if (conc < 3.0 * cMcl) return 3;
    return 4;
  }

  function buildBenzeneSampleRec(bz, meta, isHolistic) {
    const verified = bz.ver;
    const total = isHolistic ? bz.tot : bz.ver;
    const displayValue = bz.conc;
    const qVer = concToQuantU8(verified, meta);
    const qTot = concToQuantU8(total, meta);
    const mclMultiple = meta.cMcl > 0 ? displayValue / meta.cMcl : 0;
    const normAdv = meta.cAdv > 0 ? displayValue / meta.cAdv : 0;
    return {
      cid: 3,
      id: meta.id,
      label: meta.shortLabel,
      name: meta.name,
      unit: meta.unit,
      color: meta.color,
      qVerified: qVer,
      qTotal: qTot,
      verified,
      total,
      displayValue,
      ver: bz.ver,
      tot: total,
      conc: displayValue,
      estOnly: bz.estOnly,
      mcl: meta.cMcl,
      adv: meta.cAdv,
      mclMultiple,
      normAdv,
      hazardTier: hazardTierForConc(displayValue, meta),
      exceedsMcl: displayValue >= meta.cMcl,
      exceedsAdv: displayValue >= meta.cAdv,
      isEstimatedOnly: bz.estOnly,
      smearThicknessFt: bz.smearThicknessFt,
      siteId: bz.dominantSiteId,
      siteName: bz.dominantSiteName,
      dewateringKey: bz.dewateringKey,
    };
  }

  function sampleAtLatLng(lat, lon) {
    const loc = latLngToGridPixel(lat, lon);
    const activeSiteData = getActiveBenzeneSiteData();
    const hasBenzeneChecked = state.contaminants.includes("benzene");

    if (!loc || !loc.active) {
      if (hasBenzeneChecked && activeSiteData) {
        const meta = getBenzeneMeta();
        const isHolistic = state.confidence === "holistic";
        const bz = sampleBenzeneSitesAtLatLng(lat, lon, {
          siteData: activeSiteData,
          year: state.year,
          scenario: state.scenario,
          horizon: state.horizon,
          confidence: state.confidence,
          dewateringGpm: state.dewateringGpm,
        });
        if (bz.conc > 0) {
          const rec = buildBenzeneSampleRec(bz, meta, isHolistic);
          return {
            active: true,
            row: loc ? loc.row : -1,
            col: loc ? loc.col : -1,
            l1BotmFt: null,
            horizon: HORIZON_DEFS[state.horizon]?.id || "L1",
            year: state.year,
            scenario: state.scenario,
            confidence: state.confidence,
            values: { [meta.id]: rec },
            activeContaminants: [rec],
          };
        }
      }
      return {
        active: false,
        row: loc ? loc.row : -1,
        col: loc ? loc.col : -1,
        l1BotmFt: null,
        horizon: HORIZON_DEFS[state.horizon]?.id || "L1",
        year: state.year,
        scenario: state.scenario,
        confidence: state.confidence,
        values: {},
        activeContaminants: [],
      };
    }

    if (compositeDirty) {
      recompositeOffscreen();
    }

    const l1BotmFt = tier1.l1BotmFtX2[loc.kAct] / 2.0;
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;
    const values = {};
    const activeContaminants = [];

    const needTrackLevel = isHolistic ? 2 : 1;
    for (const name of state.contaminants) {
      const cid = CID_BY_NAME.get(name);
      if (cid === undefined || cid >= tier1.nContam) continue;
      const meta = tier1.contamMeta[cid];

      if (cid === 3) {
        const bz = sampleBenzeneSitesAtLatLng(lat, lon, {
          siteData: activeSiteData,
          year: state.year,
          scenario: state.scenario,
          horizon: state.horizon,
          confidence: state.confidence,
          dewateringGpm: state.dewateringGpm,
        });
        const rec = buildBenzeneSampleRec(bz, meta, isHolistic);
        values[meta.id] = rec;
        if (rec.displayValue > 0) activeContaminants.push(rec);
        continue;
      }

      const sc = ensureScratchFor(cid);
      if (activeDecodedTrack[cid] < needTrackLevel) {
        decodeContaminantPlane(cid, state.horizon, 0, sc.ver);
        if (isHolistic) decodeContaminantPlane(cid, state.horizon, 1, sc.tot);
        activeDecodedTrack[cid] = needTrackLevel;
      }

      const qVer = sc.ver[loc.pix];
      const qTot = isHolistic ? sc.tot[loc.pix] : qVer;
      const verified = meta.tables.qToConc[qVer];
      const total = meta.tables.qToConc[qTot];
      const displayValue = isHolistic ? total : verified;
      const mclMultiple = meta.cMcl > 0 ? displayValue / meta.cMcl : 0;
      const normAdv = meta.cAdv > 0 ? displayValue / meta.cAdv : 0;
      const isEstimatedOnly = isHolistic && qTot >= meta.tables.qDisp && qVer < meta.tables.qDisp;

      const rec = {
        cid,
        id: meta.id,
        label: meta.shortLabel,
        name: meta.name,
        unit: meta.unit,
        color: meta.color,
        qVerified: qVer,
        qTotal: qTot,
        verified,
        total,
        displayValue,
        mcl: meta.cMcl,
        adv: meta.cAdv,
        mclMultiple,
        normAdv,
        hazardTier: meta.tables.qToHazardTier[isHolistic ? qTot : qVer],
        exceedsMcl: displayValue >= meta.cMcl,
        exceedsAdv: displayValue >= meta.cAdv,
        isEstimatedOnly,
      };
      values[meta.id] = rec;
      if (displayValue > 0) activeContaminants.push(rec);
    }

    activeContaminants.sort((a, b) => b.normAdv - a.normAdv);

    return {
      active: true,
      row: loc.row,
      col: loc.col,
      l1BotmFt,
      horizon: HORIZON_DEFS[state.horizon]?.id || "L1",
      year: state.year,
      scenario: state.scenario,
      confidence: state.confidence,
      values,
      activeContaminants,
    };
  }

  function sampleVerticalColumn(lat, lon) {
    const loc = latLngToGridPixel(lat, lon);
    const activeSiteData = getActiveBenzeneSiteData();
    const hasBenzeneChecked = state.contaminants.includes("benzene");

    if (!loc || !loc.active) {
      if (hasBenzeneChecked && activeSiteData) {
        const meta = getBenzeneMeta();
        const isHolistic = state.confidence === "holistic";
        const bzL1 = sampleBenzeneSitesAtLatLng(lat, lon, {
          siteData: activeSiteData,
          year: state.year,
          scenario: state.scenario,
          horizon: 0,
          confidence: state.confidence,
          dewateringGpm: state.dewateringGpm,
        });
        const bzL2 = sampleBenzeneSitesAtLatLng(lat, lon, {
          siteData: activeSiteData,
          year: state.year,
          scenario: state.scenario,
          horizon: 1,
          confidence: state.confidence,
          dewateringGpm: state.dewateringGpm,
        });
        if (bzL1.conc > 0 || bzL2.conc > 0) {
          const horizons = { L1: {}, L2: {}, L3: {} };
          const bList = [bzL1, bzL2, { ver: 0, tot: 0, conc: 0, estOnly: false, smearThicknessFt: bzL1.smearThicknessFt }];
          const hNames = ["L1", "L2", "L3"];
          for (let h = 0; h < 3; h++) {
            const bz = bList[h];
            const verified = bz.ver;
            const total = isHolistic ? bz.tot : bz.ver;
            const conc = bz.conc;
            const qVer = concToQuantU8(verified, meta);
            const qTot = concToQuantU8(total, meta);
            const rec = {
              cid: 3,
              id: meta.id,
              label: meta.shortLabel,
              unit: meta.unit,
              color: meta.color,
              q: isHolistic ? qTot : qVer,
              qVerified: qVer,
              qTotal: qTot,
              conc,
              verified,
              total,
              mcl: meta.cMcl,
              adv: meta.cAdv,
              mclMultiple: meta.cMcl > 0 ? conc / meta.cMcl : 0,
              normAdv: meta.cAdv > 0 ? conc / meta.cAdv : 0,
              exceedsMcl: conc >= meta.cMcl,
              exceedsAdv: conc >= meta.cAdv,
              isEstimatedOnly: bz.estOnly,
            };
            if (h === 0) rec.smearThicknessFt = bzL1.smearThicknessFt;
            horizons[hNames[h]][meta.id] = rec;
          }
          return { active: true, l1BotmFt: null, horizons };
        }
      }
      return {
        active: false,
        l1BotmFt: null,
        horizons: { L1: {}, L2: {}, L3: {} },
      };
    }

    const cache = ensureColumnCache();
    const l1BotmFt = tier1.l1BotmFtX2[loc.kAct] / 2.0;
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;
    const hNames = ["L1", "L2", "L3"];
    const horizons = { L1: {}, L2: {}, L3: {} };

    for (const name of state.contaminants) {
      const cid = CID_BY_NAME.get(name);
      if (cid === undefined || cid >= tier1.nContam) continue;
      const meta = tier1.contamMeta[cid];

      if (cid === 3) {
        const bzL1 = sampleBenzeneSitesAtLatLng(lat, lon, {
          siteData: activeSiteData,
          year: state.year,
          scenario: state.scenario,
          horizon: 0,
          confidence: state.confidence,
          dewateringGpm: state.dewateringGpm,
        });
        const bzL2 = sampleBenzeneSitesAtLatLng(lat, lon, {
          siteData: activeSiteData,
          year: state.year,
          scenario: state.scenario,
          horizon: 1,
          confidence: state.confidence,
          dewateringGpm: state.dewateringGpm,
        });
        const bList = [
          bzL1,
          bzL2,
          { ver: 0, tot: 0, conc: 0, estOnly: false, smearThicknessFt: bzL1.smearThicknessFt },
        ];
        for (let h = 0; h < 3; h++) {
          const bz = bList[h];
          const verified = bz.ver;
          const total = isHolistic ? bz.tot : bz.ver;
          const conc = bz.conc;
          const qVer = concToQuantU8(verified, meta);
          const qTot = concToQuantU8(total, meta);
          const rec = {
            cid: 3,
            id: meta.id,
            label: meta.shortLabel,
            unit: meta.unit,
            color: meta.color,
            q: isHolistic ? qTot : qVer,
            qVerified: qVer,
            qTotal: qTot,
            conc,
            verified,
            total,
            mcl: meta.cMcl,
            adv: meta.cAdv,
            mclMultiple: meta.cMcl > 0 ? conc / meta.cMcl : 0,
            normAdv: meta.cAdv > 0 ? conc / meta.cAdv : 0,
            exceedsMcl: conc >= meta.cMcl,
            exceedsAdv: conc >= meta.cAdv,
            isEstimatedOnly: bz.estOnly,
          };
          if (h === 0) rec.smearThicknessFt = bzL1.smearThicknessFt;
          horizons[hNames[h]][meta.id] = rec;
        }
        continue;
      }

      const entry = cache?.get(cid);
      if (!entry) continue;

      for (let h = 0; h < 3; h++) {
        const qVer = entry.ver[h][loc.pix];
        const qTot = isHolistic ? entry.tot[h][loc.pix] : qVer;
        const verified = meta.tables.qToConc[qVer];
        const total = meta.tables.qToConc[qTot];
        const conc = isHolistic ? total : verified;
        const isEstimatedOnly = isHolistic && qTot >= meta.tables.qDisp && qVer < meta.tables.qDisp;

        horizons[hNames[h]][meta.id] = {
          cid,
          id: meta.id,
          label: meta.shortLabel,
          unit: meta.unit,
          color: meta.color,
          q: isHolistic ? qTot : qVer,
          qVerified: qVer,
          qTotal: qTot,
          conc,
          verified,
          total,
          mcl: meta.cMcl,
          adv: meta.cAdv,
          mclMultiple: meta.cMcl > 0 ? conc / meta.cMcl : 0,
          normAdv: meta.cAdv > 0 ? conc / meta.cAdv : 0,
          exceedsMcl: conc >= meta.cMcl,
          exceedsAdv: conc >= meta.cAdv,
          isEstimatedOnly,
        };
      }
    }

    return {
      active: true,
      l1BotmFt,
      horizons,
    };
  }

  function getMemoryUsageBytes() {
    let total = 0;
    if (tier1) {
      total += tier1.byteLength;
      total += tier1.activeMap.byteLength;
      total += tier1.l1BotmFtX2.byteLength;
    }
    for (const t2 of tier2Map.values()) {
      total += t2.byteLength;
    }
    if (benzeneSiteData && benzeneSiteData.dewateringBytes) {
      total += benzeneSiteData.dewateringBytes;
    }
    if (scratchVer) {
      for (const b of scratchVer) if (b) total += b.byteLength;
    }
    if (scratchTot) {
      for (const b of scratchTot) if (b) total += b.byteLength;
    }
    if (vph2CoarseLo) total += vph2CoarseLo.byteLength;
    if (vph2CoarseHi) total += vph2CoarseHi.byteLength;
    if (hazardTierGrid) total += hazardTierGrid.byteLength;
    if (siteContourGrid) total += siteContourGrid.byteLength;
    if (siteTmpImageData) total += siteTmpImageData.data.byteLength;
    if (colCache) {
      for (const entry of colCache.values()) {
        for (const b of entry.ver) total += b.byteLength;
        for (const b of entry.tot) total += b.byteLength;
      }
    }
    if (offImageData) {
      total += offImageData.data.byteLength;
    }
    return total;
  }

  function getMeta() {
    if (!tier1) return { initialized: false, summary };
    return {
      initialized: true,
      version: tier1.version,
      flags: tier1.flags,
      nx: tier1.nx,
      ny: tier1.ny,
      nActive: tier1.nActive,
      nContam: tier1.nContam,
      nHorizons: tier1.nHorizons,
      nTracks: tier1.nTracks,
      xMin: tier1.xMin,
      yMin: tier1.yMin,
      xMax: tier1.xMax,
      yMax: tier1.yMax,
      dx: tier1.dx,
      dy: tier1.dy,
      bounds: [
        [tier1.latSE, tier1.lonNW],
        [tier1.latNW, tier1.lonSE],
      ],
      summary,
    };
  }

  function getContaminantDefs() {
    if (tier1 && tier1.contamMeta.length) {
      return tier1.contamMeta.map((m) => ({
        cid: m.cid,
        id: m.id,
        name: m.name,
        shortLabel: m.shortLabel,
        unit: m.unit,
        color: m.color,
        contourColor: m.contourColor,
        cMin: m.cMin,
        cMax: m.cMax,
        cAdv: m.cAdv,
        cMcl: m.cMcl,
        unitScale: m.unitScale,
        mclLabel: m.mclLabel,
      }));
    }
    return CONTAMINANT_DEFS.map((d) => ({
      cid: d.cid,
      id: d.id,
      name: d.name,
      shortLabel: d.shortLabel,
      unit: d.unit,
      color: d.color,
      contourColor: d.contourColor,
      cMin: d.defaultMin,
      cMax: d.defaultMax,
      cAdv: d.defaultAdv,
      cMcl: d.defaultMcl,
      unitScale: 1.0,
      mclLabel: d.mclLabel,
    }));
  }

  function getHazardBandSpecsForController(contaminantIds = state.contaminants) {
    return getHazardBandSpecs(contaminantIds, tier1 ? tier1.contamMeta : null);
  }

  function abortPendingDownloads() {
    for (const { controller } of inflightMap.values()) {
      if (controller) controller.abort();
    }
    inflightMap.clear();
    if (benzeneSiteInflight && benzeneSiteInflight.controller) {
      benzeneSiteInflight.controller.abort();
    }
    benzeneSiteInflight = null;
  }

  function destroy() {
    abortPendingDownloads();
    detachFromMap();
    listeners.clear();
    colCache = null;
    colCacheKey = "";
    siteTmpCanvas = null;
    siteTmpCtx = null;
    siteTmpImageData = null;
    siteTmpImg32 = null;
    siteContourGrid = null;
  }

  function samplePointSummary(lat, lon, opts = {}) {
    return sampleTier1Summary(tier1, lat, lon, {
      ...opts,
      benzeneSiteData: opts?.benzeneSiteData || getActiveBenzeneSiteData(),
    });
  }

  return {
    init,
    attachToMap,
    detachFromMap,
    setState,
    getState,
    subscribe,
    sampleAtLatLng,
    sampleVerticalColumn,
    samplePointSummary,
    getMemoryUsageBytes,
    getMeta,
    getContaminantDefs,
    getHazardBandSpecs: getHazardBandSpecsForController,
    loadTier2,
    loadBenzeneSiteData,
    setBenzeneSiteData: setControllerBenzeneSiteData,
    getBenzeneSiteData: getActiveBenzeneSiteData,
    abortPendingDownloads,
    destroy,
  };
}
