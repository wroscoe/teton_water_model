// Docked Below-Map Draw-a-Transect Cross-Section Split-Pane for Desktop & Tablet (>= 760px ONLY)
// Features 2-click interactive corridor drawing + draggable A/B markers on Leaflet,
// 5 valley presets + custom client-side slicing (< 5 ms), rich Tufte SVG profile
// (10m 3DEP ground, surficial geology ribbon, faults, water table, use-colored wells),
// well-year timeline sync, and live-synced 3D vertical contaminant plume bands (L1, L2, L3)
// with Contaminant Hue & Regulatory Hazard Band rendering via valleyPlumes.

import {
  METERS_PER_DEG_LAT,
  WILSON_DATUM_FT,
  esc,
  fetchJson,
  fmtNum,
  metersPerDegLon,
  positionFloatingTip,
  renderWellTooltipCard,
  showToast,
} from "./shared.js";
import { createTransectSlicer } from "./transect_slicer.js";

const PHONE_MEDIA_QUERY = "(max-width: 759px)";
const FEET_PER_MILE = 5280.0;
const SNAKE_BRIDGE_DATUM_FT = 6160.7;
const L2_THICKNESS_FT = 49.21; // 15.0 m below L1 bottom (b0_ft)
const L3_BOTTOM_OFFSET_FT = 114.83; // 35.0 m below L1 bottom (20.0 m L3 thickness)

const WELL_USE_STYLE = Object.freeze({
  domestic: { color: "#2c5d7c", label: "Domestic" },
  monitoring: { color: "#8c2d52", label: "Monitoring" },
  municipal: { color: "#1d7a74", label: "Municipal" },
  irr_stock: { color: "#4a7342", label: "Irr/Stock" },
  other: { color: "#6d6961", label: "Other" },
});

const HAZARD_BAND_COLORS = Object.freeze({
  trace: "#6e93b5",
  advisory: "#e39d25",
  mcl: "#c93b2b",
  severe: "#7a1638",
});

const HAZARD_BAND_OUTLINES = Object.freeze({
  trace: "#3c5a75",
  advisory: "#9e640c",
  mcl: "#7c1d13",
  severe: "#47091e",
});

const BENZENE_MIN_CONC = 0.5;
const BENZENE_MCL_CONC = 5.0;
const BENZENE_DEFAULT_SMEAR_FT = 8.2;
const BENZENE_MIN_SMEAR_PX = 2.5;
const BENZENE_MULTILAYER_FILL = "#8c2d52";
const BENZENE_MULTILAYER_OUTLINE = "#571430";
const BENZENE_CORRIDOR_SAMPLE_FRAC = 0.3;

function parseYear(val) {
  if (val === null || val === undefined || val === "") return null;
  if (typeof val === "number") {
    return Number.isFinite(val) && val >= 1800 && val <= 2100 ? Math.trunc(val) : null;
  }
  const m = String(val).trim().match(/^(\d{4})/);
  if (!m) return null;
  const yr = Number(m[1]);
  return Number.isFinite(yr) && yr >= 1800 && yr <= 2100 ? yr : null;
}

function getHazardBandColor(rec, valleyPlumes) {
  if (!rec) return HAZARD_BAND_COLORS.trace;
  if (rec.hazardColor) return rec.hazardColor;
  if (valleyPlumes && typeof valleyPlumes.getHazardColor === "function") {
    const c = valleyPlumes.getHazardColor(rec);
    if (c) return c;
  }
  const mclMult = Number(rec.mclMultiple) || 0;
  const normAdv = Number(rec.normAdv) || 0;
  if (mclMult >= 3.0) return HAZARD_BAND_COLORS.severe;
  if (mclMult >= 1.0 || rec.exceedsMcl) return HAZARD_BAND_COLORS.mcl;
  if (normAdv >= 1.0 || rec.exceedsAdv) return HAZARD_BAND_COLORS.advisory;
  return HAZARD_BAND_COLORS.trace;
}

function getHazardBandOutlineColor(rec) {
  if (!rec) return HAZARD_BAND_OUTLINES.mcl;
  const mclMult = Number(rec.mclMultiple) || 0;
  const normAdv = Number(rec.normAdv) || 0;
  if (mclMult >= 3.0) return HAZARD_BAND_OUTLINES.severe;
  if (mclMult >= 1.0 || rec.exceedsMcl) return HAZARD_BAND_OUTLINES.mcl;
  if (normAdv >= 1.0 || rec.exceedsAdv) return HAZARD_BAND_OUTLINES.advisory;
  return HAZARD_BAND_OUTLINES.trace;
}

function computeTransectPerpOffset(transect, halfWidthM) {
  const hw = Number(halfWidthM) || 500;
  if (!(hw > 0)) return null;
  let lon1;
  let lat1;
  let lon2;
  let lat2;
  if (Array.isArray(transect?.start) && Array.isArray(transect?.end)) {
    [lon1, lat1] = transect.start;
    [lon2, lat2] = transect.end;
  } else {
    const lonArr = transect?.profile?.lon;
    const latArr = transect?.profile?.lat;
    if (!Array.isArray(lonArr) || lonArr.length < 2 || !Array.isArray(latArr) || latArr.length < 2) {
      return null;
    }
    lon1 = lonArr[0];
    lat1 = latArr[0];
    lon2 = lonArr[lonArr.length - 1];
    lat2 = latArr[latArr.length - 1];
  }
  const midLat = (lat1 + lat2) * 0.5;
  const mLon = metersPerDegLon(midLat);
  const dx = (lon2 - lon1) * mLon;
  const dy = (lat2 - lat1) * METERS_PER_DEG_LAT;
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return null;
  const offsetM = BENZENE_CORRIDOR_SAMPLE_FRAC * hw;
  const px = (-dy / len) * offsetM;
  const py = (dx / len) * offsetM;
  return {
    dLon: px / mLon,
    dLat: py / METERS_PER_DEG_LAT,
    offsetM,
  };
}

function pickMaxBenzeneRec(a, b, c) {
  let best = null;
  let bestConc = 0;
  for (const rec of [a, b, c]) {
    const conc = Number(rec?.conc) || 0;
    if (conc > bestConc) {
      best = rec;
      bestConc = conc;
    }
  }
  return best;
}

function zeroBenzeneRec(rec) {
  return {
    ...rec,
    conc: 0,
    q: 0,
    qVerified: 0,
    qTotal: 0,
    verified: 0,
    total: 0,
    mclMultiple: 0,
    normAdv: 0,
    exceedsMcl: false,
    exceedsAdv: false,
  };
}

function isPhoneViewport() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia(PHONE_MEDIA_QUERY).matches;
}

function classifyWellUse(w) {
  if (!w) return WELL_USE_STYLE.other;
  const uses = String(w.uses || "").toUpperCase();
  if (w.src === "usgs" || uses.includes("MON") || uses.includes("TST")) {
    return WELL_USE_STYLE.monitoring;
  }
  if (uses.includes("MUN") || uses.includes("PUB")) {
    return WELL_USE_STYLE.municipal;
  }
  if (uses.includes("DOM")) {
    return WELL_USE_STYLE.domestic;
  }
  if (uses.includes("IRR") || uses.includes("STK")) {
    return WELL_USE_STYLE.irr_stock;
  }
  return WELL_USE_STYLE.other;
}

function niceStep(range, targetTicks = 6) {
  if (!Number.isFinite(range) || range <= 0) return 100;
  const raw = range / targetTicks;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  if (norm <= 1.2) return 1 * mag;
  if (norm <= 2.4) return 2 * mag;
  if (norm <= 3.5) return 2.5 * mag;
  if (norm <= 6.5) return 5 * mag;
  return 10 * mag;
}

function computeCorridorPolygon(startLonLat, endLonLat, halfWidthM) {
  const [lon1, lat1] = startLonLat;
  const [lon2, lat2] = endLonLat;
  const midLat = (lat1 + lat2) * 0.5;
  const mLon = metersPerDegLon(midLat);
  const dx = (lon2 - lon1) * mLon;
  const dy = (lat2 - lat1) * METERS_PER_DEG_LAT;
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return null;
  const px = (-dy / len) * halfWidthM;
  const py = (dx / len) * halfWidthM;
  const dLon = px / mLon;
  const dLat = py / METERS_PER_DEG_LAT;
  return [
    [lat1 + dLat, lon1 + dLon],
    [lat2 + dLat, lon2 + dLon],
    [lat2 - dLat, lon2 - dLon],
    [lat1 - dLat, lon1 - dLon],
  ];
}

function sampleProfileAtDistMi(transect, distMi) {
  const p = transect?.profile || {};
  const distArr = p.dist_mi || [];
  const lonArr = p.lon || [];
  const latArr = p.lat || [];
  const groundArr = p.ground_ft || [];
  const wtArr = p.wt_ft || [];
  const totalMi = Math.max(0.05, Number(transect?.length_mi) || (distArr.length ? distArr[distArr.length - 1] : 1));
  const target = Math.max(0, Math.min(totalMi, Number(distMi) || 0));

  if (distArr.length >= 2) {
    let lo = 0;
    let hi = distArr.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (distArr[mid] <= target) lo = mid;
      else hi = mid;
    }
    const d0 = distArr[lo];
    const d1 = distArr[hi];
    const frac = d1 > d0 ? (target - d0) / (d1 - d0) : 0;
    const hasCoords = lonArr.length === distArr.length && latArr.length === distArr.length;
    const linFrac = totalMi > 0 ? target / totalMi : 0;
    const lon = hasCoords
      ? lonArr[lo] + (lonArr[hi] - lonArr[lo]) * frac
      : transect.start[0] + (transect.end[0] - transect.start[0]) * linFrac;
    const lat = hasCoords
      ? latArr[lo] + (latArr[hi] - latArr[lo]) * frac
      : transect.start[1] + (transect.end[1] - transect.start[1]) * linFrac;
    const g0 = groundArr[lo];
    const g1 = groundArr[hi];
    const groundFt = g0 != null && g1 != null ? g0 + (g1 - g0) * frac : (g0 ?? g1 ?? null);
    const w0 = wtArr[lo];
    const w1 = wtArr[hi];
    const wtFt = w0 != null && w1 != null ? Number(w0) + (Number(w1) - Number(w0)) * frac : null;
    return { distMi: target, idx: frac < 0.5 ? lo : hi, lon, lat, groundFt, wtFt };
  }

  return {
    distMi: target,
    idx: 0,
    lon: transect?.start?.[0] ?? -110.87,
    lat: transect?.start?.[1] ?? 43.5,
    groundFt: null,
    wtFt: null,
  };
}

function findGeolSegmentAtMi(segments, distMi) {
  if (!Array.isArray(segments) || !segments.length) return null;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (distMi >= Number(seg.start_mi) && distMi <= Number(seg.end_mi) + 1e-4) {
      return seg;
    }
  }
  return segments[segments.length - 1];
}

function fmtConc(val) {
  if (val == null || !Number.isFinite(val) || val <= 0) return "—";
  if (val >= 100) return Math.round(val).toLocaleString("en-US");
  if (val >= 10) return val.toFixed(1).replace(/\.0$/, "");
  if (val >= 1) return val.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  return val.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

function dismissMapToast() {
  const el = typeof document !== "undefined" ? document.getElementById("map-toast") : null;
  if (!el) return;
  clearTimeout(el._timer);
  el.classList.add("is-hidden");
}

function injectDefaultStyles() {
  if (typeof document === "undefined" || document.getElementById("transect-modal-styles")) return;
  const style = document.createElement("style");
  style.id = "transect-modal-styles";
  style.textContent = `
    .tm-modal {
      position: relative;
      width: 100%;
      height: 100%;
      display: flex;
      flex-direction: column;
      background: var(--surface, #ffffff);
      border: none;
      border-radius: 0;
      box-shadow: none;
      color: var(--ink, #1d2320);
      font-family: var(--font-sans, system-ui, sans-serif);
      overflow: hidden;
    }
    .tm-modal.is-hidden {
      display: none !important;
    }
    @media (max-width: 759px) {
      .tm-modal { display: none !important; }
    }
    .tm-header {
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
      gap: 5px;
      padding: 6px 10px;
      background: var(--paper, #f7f6f2);
      border-bottom: 1px solid var(--border, #d8d5cd);
    }
    .tm-header-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: nowrap;
      gap: 8px;
      width: 100%;
      min-width: 0;
    }
    .tm-btn-close {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      height: 26px;
      padding: 0 9px;
      border: 1px solid var(--border-strong, #bbb6aa);
      border-radius: 3px;
      background: var(--surface, #ffffff);
      color: var(--ink, #1d2320);
      font-size: 11.5px;
      font-weight: 600;
      white-space: nowrap;
      cursor: pointer;
      flex-shrink: 0;
    }
    .tm-btn-close:hover {
      background: #fbeee8;
      border-color: var(--terracotta, #a84a28);
      color: var(--terracotta, #a84a28);
    }
    .tm-title-wrap {
      display: flex;
      flex-direction: column;
      min-width: 0;
      flex: 1 1 auto;
    }
    .tm-title {
      margin: 0;
      font-size: 13px;
      font-weight: 650;
      color: var(--ink, #1d2320);
      line-height: 1.22;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .tm-sub {
      font-size: 11px;
      color: var(--ink-muted, #5a625e);
      font-variant-numeric: tabular-nums;
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: nowrap;
      min-width: 0;
      overflow: hidden;
      margin-top: 1px;
    }
    .tm-sub > #tm-meta {
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      min-width: 0;
    }
    .tm-sync-pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 1px 6px;
      border-radius: 3px;
      background: var(--surface, #ffffff);
      border: 1px solid var(--border, #d8d5cd);
      font-size: 10.5px;
      color: var(--ink-secondary, #434a46);
      white-space: nowrap;
      flex-shrink: 0;
    }
    .tm-swatch {
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
    }
    .tm-controls {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: nowrap;
      min-width: 0;
      overflow-x: auto;
      scrollbar-width: none;
    }
    .tm-controls::-webkit-scrollbar {
      display: none;
    }
    .tm-select {
      font-size: 11.5px;
      height: 24px;
      padding: 2px 6px;
      border: 1px solid var(--border-strong, #bbb6aa);
      border-radius: 3px;
      background: var(--surface, #ffffff);
      flex: 1 1 130px;
      min-width: 105px;
      max-width: 215px;
    }
    .tm-seg {
      display: inline-flex;
      flex-shrink: 0;
      border: 1px solid var(--border-strong, #bbb6aa);
      border-radius: 3px;
      overflow: hidden;
      background: var(--surface, #ffffff);
    }
    .tm-seg button {
      border: 0;
      border-right: 1px solid var(--border, #d8d5cd);
      background: transparent;
      padding: 2px 6px;
      height: 22px;
      font-size: 11px;
      white-space: nowrap;
      cursor: pointer;
      color: var(--ink-secondary, #434a46);
    }
    .tm-seg button:last-child { border-right: 0; }
    .tm-seg button.is-active {
      background: var(--ink, #1d2320);
      color: #ffffff;
      font-weight: 600;
    }
    .tm-check {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 11px;
      white-space: nowrap;
      flex-shrink: 0;
      color: var(--ink-secondary, #434a46);
      cursor: pointer;
      user-select: none;
    }
    .tm-btn {
      font-size: 11px;
      height: 24px;
      padding: 0 7px;
      border: 1px solid var(--border-strong, #bbb6aa);
      border-radius: 3px;
      background: var(--surface, #ffffff);
      white-space: nowrap;
      flex-shrink: 0;
      cursor: pointer;
      color: var(--ink, #1d2320);
    }
    .tm-btn:hover { background: var(--surface-hover, #ebe8df); }
    .tm-btn.is-active {
      background: var(--terracotta, #a84a28);
      border-color: var(--terracotta, #a84a28);
      color: #ffffff;
    }
    @media (max-width: 1120px) {
      .tm-controls {
        gap: 4px;
      }
      .tm-select {
        font-size: 11px;
        min-width: 96px;
        max-width: 168px;
        padding: 2px 4px;
      }
      .tm-seg button {
        padding: 2px 5px;
        font-size: 10.5px;
      }
      .tm-check {
        font-size: 10.5px;
        gap: 3px;
      }
      .tm-btn {
        font-size: 10.5px;
        padding: 0 6px;
      }
    }
    .tm-body {
      position: relative;
      flex: 1 1 0%;
      min-height: 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      padding: 6px 10px 8px;
      background: var(--surface, #ffffff);
    }
    .tm-readout {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-shrink: 0;
      gap: 6px 10px;
      flex-wrap: wrap;
      font-size: 11px;
      padding: 4px 8px;
      margin-bottom: 5px;
      background: var(--surface-subtle, #f0eee7);
      border: 1px solid var(--border, #d8d5cd);
      border-radius: 3px;
      font-variant-numeric: tabular-nums;
      min-height: 24px;
    }
    .tm-readout-group {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .tm-plume-chip {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 1px 5px;
      border-radius: 2px;
      background: #ffffff;
      border: 1px solid var(--border, #d8d5cd);
      font-size: 10.5px;
    }
    .tm-plume-chip.is-mcl {
      border-color: var(--terracotta, #a84a28);
      font-weight: 600;
    }
    .tm-svg-stage {
      position: relative;
      width: 100%;
      flex: 1 1 0%;
      min-height: 0;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    #tm-svg-host {
      width: 100%;
      height: 100%;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .tm-svg {
      display: block;
      width: 100%;
      height: 100%;
      max-width: 100%;
      max-height: 100%;
      user-select: none;
    }
    .tm-axis-tick {
      font-size: 10px;
      fill: #5a625e;
      font-family: var(--font-mono, monospace);
    }
    .tm-geol-code {
      font-size: 9px;
      font-weight: 600;
      fill: #1d2320;
      pointer-events: none;
    }
    .tm-fault-label {
      font-size: 9px;
      fill: #8c5a18;
      font-weight: 600;
      paint-order: stroke;
      stroke: rgba(255, 255, 255, 0.9);
      stroke-width: 2.5px;
      stroke-linejoin: round;
    }
    .tm-landmark-label {
      font-size: 9.5px;
      fill: #1d2320;
      font-weight: 600;
      paint-order: stroke;
      stroke: rgba(255, 255, 255, 0.9);
      stroke-width: 2.5px;
      stroke-linejoin: round;
    }
    .tm-datum-label {
      font-size: 9px;
      font-weight: 600;
    }
    .tm-horizon-tag {
      font-size: 9px;
      font-family: var(--font-mono, monospace);
      fill: #434a46;
      font-weight: 600;
    }
    .tm-footer-key {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex: 0 0 auto;
      gap: 3px 10px;
      flex-wrap: wrap;
      margin-top: 4px;
      font-size: 10.5px;
      line-height: 1.28;
      color: var(--ink-muted, #5a625e);
    }
    .tm-key-list {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      flex-wrap: wrap;
    }
    .tm-key-item {
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .tm-key-line {
      display: inline-block;
      width: 14px;
      height: 2px;
    }
    .tm-marker-pill {
      width: 24px;
      height: 24px;
      border-radius: 50%;
      background: #1d2320;
      color: #ffffff;
      border: 2px solid #ffffff;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
      font-weight: 700;
      font-size: 12px;
      line-height: 20px;
      text-align: center;
      cursor: grab;
    }
    .tm-marker-pill:active { cursor: grabbing; }
    .tm-marker-pill.is-b { background: #a84a28; }
    .is-transect-draw { cursor: crosshair !important; }
    .tm-status {
      padding: 18px 12px;
      text-align: center;
      color: var(--ink-muted, #5a625e);
      font-size: 12.5px;
    }
    .tm-well-tip {
      position: absolute;
      top: 0;
      left: 0;
      z-index: 20;
      pointer-events: none;
      background: #ffffff;
      border: 1px solid var(--border-strong, #bbb6aa);
      border-radius: 4px;
      padding: 7px 9px;
      box-shadow: 0 6px 18px rgba(29, 35, 32, 0.18);
      font-size: 11.5px;
      max-width: 290px;
    }
  `;
  document.head.appendChild(style);
}

export function createTransectModal({
  map = null,
  valleyPlumes = null,
  transectSlicer = null,
  loadPresets = null,
  loadWells3d = null,
  loadFaults = null,
  basePath = "",
  container = null,
  containerEl = null,
  wellYearMap = null,
  getWellYear = null,
  onDrawModeChange = null,
  onOpenChange = null,
  onStateChange = null,
} = {}) {
  const slicer =
    transectSlicer ||
    createTransectSlicer({
      loadWells3d,
      loadFaults,
      basePath,
    });

  let presetsPromise = null;
  let presetsList = [];
  let fallbackWellYearMap = null;
  let fallbackWellYearPromise = null;

  const state = {
    open: false,
    expanded: false,
    drawMode: false,
    drawPointA: null, // [lon, lat]
    corridorM: 500,
    ve: 10,
    showPlumes: true,
    wellMaxYear: null,
    activePresetId: "custom",
    activeTransect: null,
    activeEndpoints: null, // { start: [lon, lat], end: [lon, lat] }
    loading: false,
    error: "",
    chartProj: null,
    wellsById: new Map(),
    hoveredDistMi: null,
  };

  let dockEl = null;
  let modalEl = null;
  let els = {};
  let mapLayerGroup = null;
  let previewLayerGroup = null;
  let markerA = null;
  let markerB = null;
  let corridorPolyLayer = null;
  let centerlineLayer = null;
  let unsubscribePlumes = null;
  let mediaQuery = null;
  let sliceToken = 0;
  let destroyed = false;

  function syncMapSize() {
    if (!map || typeof map.invalidateSize !== "function") return;
    map.invalidateSize({ pan: false });
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => {
        if (!destroyed && map && typeof map.invalidateSize === "function") {
          map.invalidateSize({ pan: false });
        }
      });
    }
  }

  function ensureFallbackWellYearMap() {
    if (fallbackWellYearMap || fallbackWellYearPromise || typeof loadWells3d !== "function" || isPhoneViewport()) {
      return fallbackWellYearPromise;
    }
    fallbackWellYearPromise = Promise.resolve(loadWells3d())
      .then((doc) => {
        const mapById = new Map();
        const cols = Array.isArray(doc?.columns) ? doc.columns : [];
        const rows = Array.isArray(doc?.rows) ? doc.rows : [];
        const iId = cols.indexOf("id");
        const iPrio = cols.indexOf("priority_date");
        const iDrilled = cols.indexOf("drilled_year");
        if (iId >= 0 && (iPrio >= 0 || iDrilled >= 0)) {
          for (let r = 0; r < rows.length; r++) {
            const row = rows[r];
            const wid = row[iId];
            if (wid == null) continue;
            const yr =
              (iDrilled >= 0 ? parseYear(row[iDrilled]) : null) ??
              (iPrio >= 0 ? parseYear(row[iPrio]) : null);
            if (yr !== null) mapById.set(String(wid), yr);
          }
        }
        fallbackWellYearMap = mapById;
        if (!destroyed && state.open && state.wellMaxYear !== null && state.activeTransect) {
          renderProfile();
        }
        return fallbackWellYearMap;
      })
      .catch(() => {
        fallbackWellYearPromise = null;
        return null;
      });
    return fallbackWellYearPromise;
  }

  function resolveWellYear(w) {
    if (!w) return null;
    const direct = parseYear(w.drilled_year) ?? parseYear(w.priority_date);
    if (direct !== null) return direct;
    if (typeof getWellYear === "function") {
      const fromCb = parseYear(getWellYear(w));
      if (fromCb !== null) return fromCb;
    }
    if (wellYearMap && w.id != null) {
      const key = String(w.id);
      const raw = wellYearMap instanceof Map ? wellYearMap.get(key) : wellYearMap[key];
      const fromMap = parseYear(raw);
      if (fromMap !== null) return fromMap;
    }
    if (fallbackWellYearMap && w.id != null) {
      const fromFb = fallbackWellYearMap.get(String(w.id));
      if (fromFb !== undefined) return fromFb;
    }
    return null;
  }

  function loadPresetsOnce() {
    if (isPhoneViewport()) return Promise.resolve([]);
    if (presetsPromise) return presetsPromise;
    const loader =
      typeof loadPresets === "function"
        ? Promise.resolve(loadPresets())
        : fetchJson(basePath ? `${basePath.replace(/\/+$/, "")}/data/cross_sections_presets.json` : "data/cross_sections_presets.json");
    presetsPromise = loader
      .then((doc) => {
        presetsList = Array.isArray(doc?.presets) ? doc.presets : [];
        populatePresetSelect();
        return presetsList;
      })
      .catch((err) => {
        presetsPromise = null;
        console.warn("[transect_modal] Failed to load presets:", err);
        return [];
      });
    return presetsPromise;
  }

  function ensureModalDom() {
    if (modalEl || typeof document === "undefined") return;
    injectDefaultStyles();

    const hostEl =
      containerEl ||
      container ||
      document.getElementById("transect-dock") ||
      document.getElementById("transect-modal");

    if (hostEl && hostEl.id !== "transect-modal") {
      dockEl = hostEl;
      dockEl.classList.toggle("is-hidden", !state.open);
      dockEl.classList.toggle("is-expanded", state.expanded);

      const inner = document.createElement("div");
      inner.id = "transect-modal";
      inner.className = "tm-modal";
      inner.setAttribute("role", "region");
      inner.setAttribute("aria-label", "Cross-Section Transect Profile");
      inner.classList.toggle("is-hidden", !state.open);
      inner.classList.toggle("is-expanded", state.expanded);
      dockEl.innerHTML = "";
      dockEl.appendChild(inner);
      modalEl = inner;
    } else if (hostEl) {
      dockEl = hostEl;
      modalEl = hostEl;
      modalEl.classList.add("tm-modal");
      modalEl.classList.toggle("is-hidden", !state.open);
      modalEl.classList.toggle("is-expanded", state.expanded);
    } else {
      modalEl = document.createElement("div");
      modalEl.id = "transect-modal";
      modalEl.className = "tm-modal is-hidden";
      modalEl.setAttribute("role", "region");
      modalEl.setAttribute("aria-label", "Cross-Section Transect Profile");
      const hostParent = document.getElementById("map-stage") || document.body;
      hostParent.appendChild(modalEl);
      dockEl = modalEl;
    }

    modalEl.innerHTML = `
      <div class="tm-header">
        <div class="tm-header-top">
          <div class="tm-title-wrap">
            <h3 class="tm-title" id="tm-title">Valley Hydrogeologic Cross-Section</h3>
            <div class="tm-sub">
              <span id="tm-meta"></span>
              <span id="tm-sync-pill" class="tm-sync-pill is-hidden"></span>
            </div>
          </div>
          <button type="button" id="tm-btn-close" class="tm-btn-close" aria-label="Close transect and clear map line" title="Close cross-section and clear transect from map">Close ✕</button>
        </div>
        <div class="tm-controls">
          <select id="tm-preset-select" class="tm-select" aria-label="Select cross-section corridor">
            <option value="custom">Custom Drawn</option>
          </select>
          <div id="tm-corridor-seg" class="tm-seg" role="group" aria-label="Corridor half-width">
            <button type="button" data-corridor="250">±250m</button>
            <button type="button" data-corridor="500" class="is-active">±500m</button>
            <button type="button" data-corridor="1000">±1km</button>
          </div>
          <div id="tm-ve-seg" class="tm-seg" role="group" aria-label="Vertical exaggeration">
            <button type="button" data-ve="5">5×</button>
            <button type="button" data-ve="10" class="is-active">10×</button>
            <button type="button" data-ve="20">20×</button>
          </div>
          <label class="tm-check">
            <input type="checkbox" id="tm-plume-toggle" checked />
            <span>3D Plumes</span>
          </label>
          <button type="button" id="tm-btn-draw" class="tm-btn" title="Draw new A→B line on map">Draw A→B</button>
          <button type="button" id="tm-btn-expand" class="tm-btn" title="Toggle modal height">Expand</button>
        </div>
      </div>
      <div class="tm-body" id="tm-body">
        <div class="tm-readout" id="tm-readout">
          <span class="tm-readout-group">Move cursor over profile to inspect elevation, geology, and L1/L2/L3 plume concentrations. Drag markers A &amp; B on the map to re-slice live.</span>
        </div>
        <div class="tm-svg-stage" id="tm-svg-stage">
          <div id="tm-svg-host"></div>
          <div id="tm-well-tip" class="tm-well-tip is-hidden" aria-hidden="true"></div>
        </div>
        <div class="tm-footer-key" id="tm-footer-key"></div>
      </div>
    `;

    els = {
      title: modalEl.querySelector("#tm-title"),
      meta: modalEl.querySelector("#tm-meta"),
      syncPill: modalEl.querySelector("#tm-sync-pill"),
      presetSelect: modalEl.querySelector("#tm-preset-select"),
      corridorSeg: modalEl.querySelector("#tm-corridor-seg"),
      veSeg: modalEl.querySelector("#tm-ve-seg"),
      plumeToggle: modalEl.querySelector("#tm-plume-toggle"),
      btnDraw: modalEl.querySelector("#tm-btn-draw"),
      btnExpand: modalEl.querySelector("#tm-btn-expand"),
      btnClose: modalEl.querySelector("#tm-btn-close"),
      body: modalEl.querySelector("#tm-body"),
      readout: modalEl.querySelector("#tm-readout"),
      svgStage: modalEl.querySelector("#tm-svg-stage"),
      svgHost: modalEl.querySelector("#tm-svg-host"),
      wellTip: modalEl.querySelector("#tm-well-tip"),
      footerKey: modalEl.querySelector("#tm-footer-key"),
    };

    bindModalEvents();
    populatePresetSelect();
  }

  function populatePresetSelect() {
    if (!els.presetSelect) return;
    const opts = presetsList.map(
      (p) => `<option value="${esc(p.id)}">${esc(p.short_label || p.title || p.id)}</option>`
    );
    opts.push(`<option value="custom">Custom Drawn</option>`);
    els.presetSelect.innerHTML = opts.join("");
    els.presetSelect.value = state.activePresetId || "custom";
  }

  function updateSeg(containerEl, attr, val) {
    if (!containerEl) return;
    containerEl.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("is-active", b.getAttribute(attr) === String(val));
    });
  }

  function notifyStateChange() {
    if (typeof onStateChange === "function") {
      onStateChange({
        open: state.open,
        expanded: state.expanded,
        drawMode: state.drawMode,
        corridorM: state.corridorM,
        ve: state.ve,
        showPlumes: state.showPlumes,
        wellMaxYear: state.wellMaxYear,
        activePresetId: state.activePresetId,
        endpoints: state.activeEndpoints,
        supported: !isPhoneViewport(),
      });
    }
  }

  function applyDisplayOptions({ corridorM, ve, showPlumes, expanded } = {}) {
    if (corridorM != null && [250, 500, 1000].includes(Number(corridorM))) {
      state.corridorM = Number(corridorM);
      updateSeg(els.corridorSeg, "data-corridor", state.corridorM);
    }
    if (ve != null && [5, 10, 20].includes(Number(ve))) {
      state.ve = Number(ve);
      updateSeg(els.veSeg, "data-ve", state.ve);
    }
    if (typeof showPlumes === "boolean") {
      state.showPlumes = showPlumes;
      if (els.plumeToggle) els.plumeToggle.checked = state.showPlumes;
    }
    if (typeof expanded === "boolean") {
      state.expanded = expanded;
      if (dockEl) dockEl.classList.toggle("is-expanded", state.expanded);
      if (modalEl && modalEl !== dockEl) modalEl.classList.toggle("is-expanded", state.expanded);
      if (els.btnExpand) els.btnExpand.textContent = state.expanded ? "Compact" : "Expand";
      syncMapSize();
    }
  }

  function bindModalEvents() {
    els.presetSelect.addEventListener("change", () => {
      const val = els.presetSelect.value;
      if (val === "custom") {
        startDrawMode();
      } else {
        openPreset(val);
      }
    });

    els.corridorSeg.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-corridor]");
      if (!btn) return;
      const val = Number(btn.getAttribute("data-corridor"));
      if (!val || val === state.corridorM) return;
      state.corridorM = val;
      updateSeg(els.corridorSeg, "data-corridor", val);
      updateMapCorridorGeometry();
      if (state.activePresetId !== "custom") {
        renderProfile();
      } else if (state.activeEndpoints) {
        sliceAndRender(state.activeEndpoints.start, state.activeEndpoints.end, {
          corridorM: state.corridorM,
          presetId: "custom",
        });
      }
      notifyStateChange();
    });

    els.veSeg.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-ve]");
      if (!btn) return;
      const val = Number(btn.getAttribute("data-ve"));
      if (!val || val === state.ve) return;
      state.ve = val;
      updateSeg(els.veSeg, "data-ve", val);
      renderProfile();
      notifyStateChange();
    });

    els.plumeToggle.addEventListener("change", () => {
      state.showPlumes = els.plumeToggle.checked;
      renderPlumeLayerOnly();
      if (state.hoveredDistMi != null) updateHoverReadout(state.hoveredDistMi);
      notifyStateChange();
    });

    els.btnDraw.addEventListener("click", () => {
      toggleDrawMode();
    });

    els.btnExpand.addEventListener("click", () => {
      state.expanded = !state.expanded;
      if (dockEl) dockEl.classList.toggle("is-expanded", state.expanded);
      if (modalEl && modalEl !== dockEl) modalEl.classList.toggle("is-expanded", state.expanded);
      els.btnExpand.textContent = state.expanded ? "Compact" : "Expand";
      syncMapSize();
      if (state.activeTransect) renderProfile();
      notifyStateChange();
    });

    els.btnClose.addEventListener("click", () => {
      close({ clearMap: true });
    });
  }

  // ---- Leaflet Map Drawing & Draggable A/B Markers ----

  function ensureMapLayers() {
    if (!map || typeof L === "undefined") return false;
    if (!mapLayerGroup) mapLayerGroup = L.layerGroup().addTo(map);
    if (!previewLayerGroup) previewLayerGroup = L.layerGroup().addTo(map);
    return true;
  }

  function createEndpointIcon(letter, isB = false) {
    return L.divIcon({
      className: "",
      html: `<div class="tm-marker-pill${isB ? " is-b" : ""}">${letter}</div>`,
      iconSize: [24, 24],
      iconAnchor: [12, 12],
    });
  }

  function updateMapCorridorGeometry(startOverride = null, endOverride = null) {
    if (!ensureMapLayers()) return;
    const start = startOverride || state.activeEndpoints?.start;
    const end = endOverride || state.activeEndpoints?.end;
    if (!start || !end) return;

    const polyCoords = computeCorridorPolygon(start, end, state.corridorM);
    if (corridorPolyLayer) {
      if (polyCoords) corridorPolyLayer.setLatLngs(polyCoords);
    } else if (polyCoords) {
      corridorPolyLayer = L.polygon(polyCoords, {
        color: "#2c5d7c",
        weight: 1.1,
        dashArray: "4 3",
        fillColor: "#2c5d7c",
        fillOpacity: 0.1,
        interactive: false,
      }).addTo(mapLayerGroup);
    }

    const lineCoords = [
      [start[1], start[0]],
      [end[1], end[0]],
    ];
    if (centerlineLayer) {
      centerlineLayer.setLatLngs(lineCoords);
    } else {
      centerlineLayer = L.polyline(lineCoords, {
        color: "#1d2320",
        weight: 2.2,
        opacity: 0.9,
        interactive: false,
      }).addTo(mapLayerGroup);
    }
  }

  function placeDraggableEndpoints(start, end) {
    if (!ensureMapLayers()) return;
    clearMapGraphics();
    state.activeEndpoints = { start: [start[0], start[1]], end: [end[0], end[1]] };
    updateMapCorridorGeometry(start, end);

    const onDrag = () => {
      if (!markerA || !markerB) return;
      const a = markerA.getLatLng();
      const b = markerB.getLatLng();
      updateMapCorridorGeometry([a.lng, a.lat], [b.lng, b.lat]);
    };

    const onDragEnd = () => {
      if (!markerA || !markerB) return;
      const a = markerA.getLatLng();
      const b = markerB.getLatLng();
      state.activePresetId = "custom";
      if (els.presetSelect) els.presetSelect.value = "custom";
      state.activeEndpoints = { start: [a.lng, a.lat], end: [b.lng, b.lat] };
      updateMapCorridorGeometry();
      if (!state.open) setOpen(true);
      sliceAndRender([a.lng, a.lat], [b.lng, b.lat], {
        corridorM: state.corridorM,
        presetId: "custom",
      });
      notifyStateChange();
    };

    const onMarkerClick = (e) => {
      if (e?.originalEvent) e.originalEvent._waterMapHandled = true;
      if (typeof L !== "undefined" && L.DomEvent) L.DomEvent.stopPropagation(e);
      if (!state.open && state.activeTransect && !isPhoneViewport()) {
        setOpen(true);
      }
    };

    markerA = L.marker([start[1], start[0]], {
      icon: createEndpointIcon("A", false),
      draggable: true,
      zIndexOffset: 900,
    })
      .on("drag", onDrag)
      .on("dragend", onDragEnd)
      .on("click", onMarkerClick)
      .addTo(mapLayerGroup);

    markerB = L.marker([end[1], end[0]], {
      icon: createEndpointIcon("B", true),
      draggable: true,
      zIndexOffset: 900,
    })
      .on("drag", onDrag)
      .on("dragend", onDragEnd)
      .on("click", onMarkerClick)
      .addTo(mapLayerGroup);
  }

  function clearPreview() {
    if (previewLayerGroup) previewLayerGroup.clearLayers();
  }

  function clearMapGraphics() {
    clearPreview();
    if (mapLayerGroup) mapLayerGroup.clearLayers();
    markerA = null;
    markerB = null;
    corridorPolyLayer = null;
    centerlineLayer = null;
    state.activeEndpoints = null;
  }

  function updateDrawPreview(hoverLatLng) {
    if (!state.drawMode || !state.drawPointA || !hoverLatLng || !ensureMapLayers()) return;
    clearPreview();
    const a = state.drawPointA;
    const b = [hoverLatLng.lng, hoverLatLng.lat];

    const poly = computeCorridorPolygon(a, b, state.corridorM);
    if (poly) {
      L.polygon(poly, {
        color: "#a84a28",
        weight: 1.2,
        dashArray: "5 4",
        fillColor: "#a84a28",
        fillOpacity: 0.08,
        interactive: false,
      }).addTo(previewLayerGroup);
    }
    L.polyline(
      [
        [a[1], a[0]],
        [b[1], b[0]],
      ],
      {
        color: "#a84a28",
        weight: 2,
        dashArray: "6 4",
        interactive: false,
      }
    ).addTo(previewLayerGroup);
    L.marker([a[1], a[0]], {
      icon: createEndpointIcon("A", false),
      interactive: false,
    }).addTo(previewLayerGroup);
  }

  function onMapContainerClickCapture(ev) {
    if (!state.drawMode || !map) return;
    if (ev.target && ev.target.closest && ev.target.closest(".leaflet-control-container")) {
      return;
    }
    ev.preventDefault();
    ev.stopPropagation();

    const latlng = map.mouseEventToLatLng(ev);
    if (!latlng) return;

    if (!state.drawPointA) {
      state.drawPointA = [latlng.lng, latlng.lat];
      updateDrawPreview(latlng);
      showToast("Point A placed — click Point B to slice cross-section (Esc to cancel)", 4000);
    } else {
      const start = state.drawPointA;
      const end = [latlng.lng, latlng.lat];
      cancelDrawMode();
      dismissMapToast();
      openCustom({
        lon1: start[0],
        lat1: start[1],
        lon2: end[0],
        lat2: end[1],
        corridorM: state.corridorM,
      });
    }
  }

  function onMapMouseMove(e) {
    if (!state.drawMode || !state.drawPointA || !e?.latlng) return;
    updateDrawPreview(e.latlng);
  }

  function onDocumentKeyDown(e) {
    if (e.key !== "Escape") return;
    if (state.drawMode) {
      cancelDrawMode();
    } else if (state.open) {
      close({ clearMap: true });
    }
  }

  function setDrawMode(enabled) {
    const next = Boolean(enabled);
    if (next && isPhoneViewport()) {
      return false;
    }
    if (state.drawMode === next) return state.drawMode;
    state.drawMode = next;
    state.drawPointA = null;
    clearPreview();

    if (map) {
      const containerEl = map.getContainer();
      if (containerEl) {
        containerEl.classList.toggle("is-transect-draw", next);
        if (next) {
          containerEl.addEventListener("click", onMapContainerClickCapture, true);
        } else {
          containerEl.removeEventListener("click", onMapContainerClickCapture, true);
        }
      }
      if (next) {
        map.on("mousemove", onMapMouseMove);
      } else {
        map.off("mousemove", onMapMouseMove);
      }
    }

    if (els.btnDraw) {
      els.btnDraw.classList.toggle("is-active", next);
      els.btnDraw.textContent = next ? "Cancel Draw" : "Draw A→B";
    }
    if (next) {
      showToast("Draw Transect: click Point A on the map, then Point B (Esc to cancel)", 4200);
      // Warm up hydro_grid.bin while user places points A & B so B-click slices in <5ms!
      slicer.preload().catch(() => {});
      loadPresetsOnce();
    } else {
      dismissMapToast();
    }
    if (typeof onDrawModeChange === "function") onDrawModeChange(next);
    return next;
  }

  function setOpen(flag) {
    const next = Boolean(flag);
    if (next && isPhoneViewport()) return false;
    ensureModalDom();
    state.open = next;
    if (dockEl) {
      dockEl.classList.toggle("is-hidden", !next);
    }
    if (modalEl && modalEl !== dockEl) {
      modalEl.classList.toggle("is-hidden", !next);
    }
    syncMapSize();
    if (typeof onOpenChange === "function") onOpenChange(next);
    return next;
  }

  // ---- Slicing & Profile Rendering ----

  async function sliceAndRender(start, end, { corridorM = state.corridorM, presetId = "custom", title = null } = {}) {
    if (isPhoneViewport()) return null;
    ensureModalDom();
    const token = ++sliceToken;
    state.loading = true;
    state.error = "";
    state.activePresetId = presetId;
    if (els.presetSelect) els.presetSelect.value = presetId;
    if (!state.activeTransect && els.svgHost) {
      els.svgHost.innerHTML = `<div class="tm-status">Loading 10 m terrain, water table &amp; well index…</div>`;
    }

    try {
      const transect = await slicer.computeTransect({
        lon1: start[0],
        lat1: start[1],
        lon2: end[0],
        lat2: end[1],
        corridorM,
        samples: 180,
        title,
      });
      if (token !== sliceToken || destroyed || isPhoneViewport()) return null;
      state.activeTransect = transect;
      state.loading = false;
      renderProfile();
      return transect;
    } catch (err) {
      if (err && err.name === "AbortError") return null;
      if (token !== sliceToken) return null;
      state.loading = false;
      state.error = err?.message || "Could not compute cross-section";
      if (els.svgHost) {
        els.svgHost.innerHTML = `<div class="tm-status" style="color:#a84a28;">${esc(state.error)}</div>`;
      }
      return null;
    }
  }

  function updateSyncPill() {
    if (!els.syncPill) return;
    if (!valleyPlumes) {
      els.syncPill.classList.add("is-hidden");
      return;
    }
    const ps = valleyPlumes.getState();
    const defs = valleyPlumes.getContaminantDefs();
    const defMap = new Map(defs.map((d) => [d.id, d]));

    const scLabel =
      ps.dewateringGpm > 0
        ? `Dewater ${ps.dewateringGpm} GPM`
        : ps.year > 2026
          ? ps.scenario === "mitigated"
            ? "Mitigated B"
            : "Baseline A"
          : "Historical";
    const confLabel = ps.confidence === "holistic" ? "All sources" : "Documented sources";

    const isHazardStyle = ps.renderStyle === "hazard";
    const swatches = isHazardStyle
      ? [
          HAZARD_BAND_COLORS.trace,
          HAZARD_BAND_COLORS.advisory,
          HAZARD_BAND_COLORS.mcl,
          HAZARD_BAND_COLORS.severe,
        ]
          .map((hex) => `<span class="tm-swatch" style="background:${hex};"></span>`)
          .join("")
      : ps.contaminants
          .map((id) => {
            const d = defMap.get(id);
            return d
              ? `<span class="tm-swatch" style="background:${esc(d.color)};" title="${esc(d.shortLabel)}"></span>`
              : "";
          })
          .join("");

    const styleSuffix = isHazardStyle ? " · Hazard" : "";
    els.syncPill.innerHTML = `${swatches}<span>${Math.round(ps.year)} · ${esc(scLabel)} · ${esc(confLabel)}${styleSuffix}</span>`;
    els.syncPill.classList.remove("is-hidden");
  }

  function sampleColumnWithBenzeneCorridor(lat, lon, perpOffset, includeBenzene) {
    const center = valleyPlumes.sampleVerticalColumn(lat, lon);
    if (!includeBenzene || !perpOffset) {
      if (center?.horizons?.L3?.benzene && Number(center.horizons.L3.benzene.conc) > 0) {
        return {
          ...center,
          horizons: {
            ...center.horizons,
            L3: {
              ...center.horizons.L3,
              benzene: zeroBenzeneRec(center.horizons.L3.benzene),
            },
          },
        };
      }
      return center;
    }

    const sidePos = valleyPlumes.sampleVerticalColumn(lat + perpOffset.dLat, lon + perpOffset.dLon);
    const sideNeg = valleyPlumes.sampleVerticalColumn(lat - perpOffset.dLat, lon - perpOffset.dLon);

    const maxL1Bz = pickMaxBenzeneRec(
      center?.horizons?.L1?.benzene,
      sidePos?.horizons?.L1?.benzene,
      sideNeg?.horizons?.L1?.benzene
    );
    const maxL2Bz = pickMaxBenzeneRec(
      center?.horizons?.L2?.benzene,
      sidePos?.horizons?.L2?.benzene,
      sideNeg?.horizons?.L2?.benzene
    );

    const hasBzL1 = Boolean(maxL1Bz && Number(maxL1Bz.conc) >= BENZENE_MIN_CONC);
    const hasBzL2 = Boolean(maxL2Bz && Number(maxL2Bz.conc) >= BENZENE_MIN_CONC);

    const baseHorizons = center?.horizons || { L1: {}, L2: {}, L3: {} };
    const nextL1 = { ...(baseHorizons.L1 || {}) };
    const nextL2 = { ...(baseHorizons.L2 || {}) };
    const nextL3 = { ...(baseHorizons.L3 || {}) };

    if (maxL1Bz) nextL1.benzene = maxL1Bz;
    if (hasBzL2) {
      nextL2.benzene = maxL2Bz;
    } else if (nextL2.benzene) {
      nextL2.benzene = zeroBenzeneRec(nextL2.benzene);
    }
    if (nextL3.benzene) {
      nextL3.benzene = zeroBenzeneRec(nextL3.benzene);
    }

    const active = Boolean(center?.active || hasBzL1 || hasBzL2);
    const l1BotmFt =
      center?.l1BotmFt ??
      (sidePos?.active ? sidePos.l1BotmFt : null) ??
      (sideNeg?.active ? sideNeg.l1BotmFt : null) ??
      null;

    return {
      ...center,
      active,
      l1BotmFt,
      horizons: {
        L1: nextL1,
        L2: nextL2,
        L3: nextL3,
      },
    };
  }

  function buildPlumeSvgContent(transect, proj) {
    if (!state.showPlumes || !valleyPlumes || !transect?.profile || !proj) {
      return "";
    }
    const ps = valleyPlumes.getState();
    if (!ps.initialized || !ps.contaminants.length) {
      return "";
    }
    const isHazardStyle = ps.renderStyle === "hazard";
    const includeBenzene = ps.contaminants.includes("benzene");

    const p = transect.profile;
    const distArr = p.dist_mi || [];
    const lonArr = p.lon || [];
    const latArr = p.lat || [];
    const groundArr = p.ground_ft || [];
    const wtArr = p.wt_ft || [];
    const n = distArr.length;
    if (n < 2) return "";

    const { xOf, yOf, padL, plotW, padT, plotH } = proj;
    const clampY = (py) => Math.max(padT, Math.min(padT + plotH, py));
    const perpOffset = includeBenzene ? computeTransectPerpOffset(transect, state.corridorM) : null;

    // Sample vertical columns across all transect stations (with ±0.30*hw lateral peak sampling for benzene only)
    const cols = new Array(n);
    for (let i = 0; i < n; i++) {
      cols[i] = sampleColumnWithBenzeneCorridor(latArr[i], lonArr[i], perpOffset, includeBenzene);
    }

    const parts = [];
    const layerSpecs = [
      { key: "L1", getTop: (i, b0) => Math.max(b0 + 2, wtArr[i] ?? groundArr[i] ?? b0 + 40), getBot: (_, b0) => b0 },
      { key: "L2", getTop: (_, b0) => b0, getBot: (_, b0) => b0 - L2_THICKNESS_FT },
      { key: "L3", getTop: (_, b0) => b0 - L2_THICKNESS_FT, getBot: (_, b0) => b0 - L3_BOTTOM_OFFSET_FT },
    ];

    // Pass 1: Draw full-depth L1, L2, L3 vertical plume slabs for NON-BENZENE contaminants
    // so deep L1 Nitrate/PFAS is never hidden behind a shallow benzene smear and benzene never stretches across L1/L2/L3.
    for (const spec of layerSpecs) {
      for (let i = 0; i < n - 1; i++) {
        const c0 = cols[i];
        const c1 = cols[i + 1];
        if (!c0?.active && !c1?.active) continue;

        const cRef = c0?.active ? c0 : c1;
        const hVals = cRef.horizons[spec.key];
        if (!hVals) continue;

        // Pick dominant active non-benzene contaminant (highest MCL multiple in hazard style, else normalized advisory)
        let best = null;
        for (const rec of Object.values(hVals)) {
          if (!rec || rec.id === "benzene" || rec.conc <= 0) continue;
          if (!best) {
            best = rec;
          } else if (isHazardStyle) {
            if (
              rec.mclMultiple > best.mclMultiple ||
              (rec.mclMultiple === best.mclMultiple && rec.normAdv > best.normAdv)
            ) {
              best = rec;
            }
          } else if (rec.normAdv > best.normAdv) {
            best = rec;
          }
        }
        if (!best) continue;

        const b0_0 = c0?.active && c0.l1BotmFt != null ? c0.l1BotmFt : c1?.l1BotmFt;
        const b0_1 = c1?.active && c1.l1BotmFt != null ? c1.l1BotmFt : c0?.l1BotmFt;
        if (b0_0 == null || b0_1 == null) continue;
        const zTop0 = spec.getTop(i, b0_0);
        const zBot0 = spec.getBot(i, b0_0);
        const zTop1 = spec.getTop(i + 1, b0_1);
        const zBot1 = spec.getBot(i + 1, b0_1);

        const x0 = xOf(distArr[i]);
        const x1 = xOf(distArr[i + 1]);
        const yt0 = clampY(yOf(zTop0));
        const yb0 = clampY(yOf(zBot0));
        const yt1 = clampY(yOf(zTop1));
        const yb1 = clampY(yOf(zBot1));
        if (yb0 <= yt0 + 0.3 && yb1 <= yt1 + 0.3) continue;

        const fillColor = isHazardStyle ? getHazardBandColor(best, valleyPlumes) : best.color;
        const tMcl = Math.min(1, best.mclMultiple);
        const tAdv = Math.min(1, best.normAdv);
        const baseOpacity = isHazardStyle
          ? Math.max(0.24, Math.min(0.68, 0.24 + 0.20 * Math.pow(tAdv, 0.7) + 0.24 * Math.pow(tMcl, 0.8)))
          : Math.max(0.16, Math.min(0.64, 0.16 + 0.24 * Math.pow(tAdv, 0.7) + 0.24 * Math.pow(tMcl, 0.8)));
        const opacity = best.isEstimatedOnly ? baseOpacity * 0.58 : baseOpacity;

        const pts = `${x0.toFixed(1)},${yt0.toFixed(1)} ${x1.toFixed(1)},${yt1.toFixed(1)} ${x1.toFixed(1)},${yb1.toFixed(1)} ${x0.toFixed(1)},${yb0.toFixed(1)}`;
        parts.push(`<polygon points="${pts}" fill="${esc(fillColor)}" fill-opacity="${opacity.toFixed(2)}" stroke="none" />`);

        if (best.isEstimatedOnly) {
          parts.push(`<polygon points="${pts}" fill="url(#tm-est-hatch)" fill-opacity="0.55" stroke="none" />`);
        }
        if (best.exceedsMcl) {
          parts.push(
            `<line x1="${x0.toFixed(1)}" y1="${yt0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${yt1.toFixed(1)}" stroke="${esc(fillColor)}" stroke-width="1.3" stroke-opacity="0.9" />`
          );
        }
      }
    }

    // Subtle horizon interface hairlines (L1/L2 at b0_ft, L2/L3 at b0_ft - 49.21, L3 bot at b0_ft - 114.83)
    const buildHorizonLine = (offsetFt) => {
      const segs = [];
      let cur = [];
      for (let i = 0; i < n; i++) {
        if (cols[i]?.active && cols[i].l1BotmFt != null) {
          cur.push([xOf(distArr[i]), yOf(cols[i].l1BotmFt - offsetFt)]);
        } else if (cur.length >= 2) {
          segs.push(cur);
          cur = [];
        } else {
          cur = [];
        }
      }
      if (cur.length >= 2) segs.push(cur);
      return segs;
    };

    const l1l2Segs = buildHorizonLine(0);
    const l2l3Segs = buildHorizonLine(L2_THICKNESS_FT);
    const l3BotSegs = buildHorizonLine(L3_BOTTOM_OFFSET_FT);

    for (const [segs, dash, op] of [
      [l1l2Segs, "3 3", "0.42"],
      [l2l3Segs, "2 3", "0.35"],
      [l3BotSegs, "1.5 3", "0.28"],
    ]) {
      for (const pts of segs) {
        const d = pts.map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join(" ");
        parts.push(`<path d="${d}" fill="none" stroke="#434a46" stroke-width="0.75" stroke-dasharray="${dash}" stroke-opacity="${op}" />`);
      }
    }

    // Pass 2: Shallow Water-Table Benzene Smear Band (L1: [wt - smearFt, wt]) + Optional Localized L2 Cone (conc >= 0.5).
    // L3 benzene stays 0 and is never rendered.
    if (includeBenzene) {
      const getStationB0 = (idx) => {
        if (idx < 0 || idx >= n) return null;
        if (cols[idx]?.l1BotmFt != null) return cols[idx].l1BotmFt;
        if (idx > 0 && cols[idx - 1]?.l1BotmFt != null) return cols[idx - 1].l1BotmFt;
        if (idx + 1 < n && cols[idx + 1]?.l1BotmFt != null) return cols[idx + 1].l1BotmFt;
        return null;
      };
      const getStationWt = (idx, b0) => Math.max(b0 + 2, wtArr[idx] ?? groundArr[idx] ?? b0 + 40);

      const calcSmearY = (wtElev, l1Bot, smearThickFt) => {
        const yTop = clampY(yOf(wtElev));
        const yL1Bot = clampY(yOf(l1Bot));
        const smearBotElev = Math.max(l1Bot, wtElev - smearThickFt);
        const yBotRaw = clampY(yOf(smearBotElev));
        const minVisBot = Math.min(padT + plotH, yTop + BENZENE_MIN_SMEAR_PX);
        const yBot = Math.min(padT + plotH, Math.min(Math.max(yL1Bot, minVisBot), Math.max(yBotRaw, minVisBot)));
        return [yTop, yBot];
      };

      const flushOutlineRun = (run) => {
        if (!run || !run.cells.length) return;
        const cells = run.cells;
        const topPts = [[cells[0].xL, cells[0].ytL]];
        for (let k = 0; k < cells.length; k++) {
          topPts.push([cells[k].xR, cells[k].ytR]);
        }
        const botPts = [];
        for (let k = cells.length - 1; k >= 0; k--) {
          botPts.push([cells[k].xR, cells[k].ybR]);
        }
        botPts.push([cells[0].xL, cells[0].ybL]);
        const ring = topPts
          .concat(botPts)
          .map((pt) => `${pt[0].toFixed(1)},${pt[1].toFixed(1)}`)
          .join(" ");
        parts.push(
          `<polygon points="${ring}" fill="none" stroke="${esc(run.color)}" stroke-width="1.2" stroke-opacity="0.95" stroke-linejoin="round" />`
        );
      };

      const renderBenzeneBand = (horizonKey) => {
        let outlineRun = null;
        for (let i = 0; i < n; i++) {
          const bz = cols[i]?.horizons?.[horizonKey]?.benzene;
          const conc = Number(bz?.conc) || 0;
          if (!bz || conc < BENZENE_MIN_CONC) {
            if (outlineRun) {
              flushOutlineRun(outlineRun);
              outlineRun = null;
            }
            continue;
          }

          const b0Cur = getStationB0(i);
          if (b0Cur == null) {
            if (outlineRun) {
              flushOutlineRun(outlineRun);
              outlineRun = null;
            }
            continue;
          }

          const xL = i === 0 ? xOf(distArr[0]) : 0.5 * (xOf(distArr[i - 1]) + xOf(distArr[i]));
          const xR = i === n - 1 ? xOf(distArr[n - 1]) : 0.5 * (xOf(distArr[i]) + xOf(distArr[i + 1]));
          const b0Prev = getStationB0(i - 1);
          const b0Next = getStationB0(i + 1);
          const b0L = b0Prev != null ? 0.5 * (b0Prev + b0Cur) : b0Cur;
          const b0R = b0Next != null ? 0.5 * (b0Cur + b0Next) : b0Cur;

          let ytL;
          let ybL;
          let ytR;
          let ybR;
          if (horizonKey === "L1") {
            const wtCur = getStationWt(i, b0Cur);
            const wtL = b0Prev != null ? 0.5 * (getStationWt(i - 1, b0Prev) + wtCur) : wtCur;
            const wtR = b0Next != null ? 0.5 * (wtCur + getStationWt(i + 1, b0Next)) : wtCur;
            const smearFt = Number(bz.smearThicknessFt) > 0 ? Number(bz.smearThicknessFt) : BENZENE_DEFAULT_SMEAR_FT;
            [ytL, ybL] = calcSmearY(wtL, b0L, smearFt);
            [ytR, ybR] = calcSmearY(wtR, b0R, smearFt);
          } else {
            ytL = clampY(yOf(b0L));
            ybL = clampY(yOf(b0L - L2_THICKNESS_FT));
            ytR = clampY(yOf(b0R));
            ybR = clampY(yOf(b0R - L2_THICKNESS_FT));
          }

          if (ybL <= ytL + 0.3 && ybR <= ytR + 0.3) continue;

          const fillColor = isHazardStyle ? getHazardBandColor(bz, valleyPlumes) : BENZENE_MULTILAYER_FILL;
          const tMcl = Math.min(1, Number(bz.mclMultiple) || conc / BENZENE_MCL_CONC);
          const tAdv = Math.min(1, Number(bz.normAdv) || conc);
          const baseOpacity = isHazardStyle
            ? Math.max(0.5, Math.min(0.9, 0.5 + 0.18 * Math.pow(tAdv, 0.7) + 0.22 * Math.pow(tMcl, 0.8)))
            : Math.max(0.42, Math.min(0.86, 0.42 + 0.22 * Math.pow(tAdv, 0.7) + 0.22 * Math.pow(tMcl, 0.8)));
          const opacity = bz.isEstimatedOnly ? baseOpacity * 0.65 : baseOpacity;

          const pts = `${xL.toFixed(1)},${ytL.toFixed(1)} ${xR.toFixed(1)},${ytR.toFixed(1)} ${xR.toFixed(1)},${ybR.toFixed(1)} ${xL.toFixed(1)},${ybL.toFixed(1)}`;
          parts.push(`<polygon points="${pts}" fill="${esc(fillColor)}" fill-opacity="${opacity.toFixed(2)}" stroke="none" />`);
          if (bz.isEstimatedOnly) {
            parts.push(`<polygon points="${pts}" fill="url(#tm-est-hatch)" fill-opacity="0.55" stroke="none" />`);
          }

          if (conc >= BENZENE_MCL_CONC) {
            const outColor = isHazardStyle ? getHazardBandOutlineColor(bz) : BENZENE_MULTILAYER_OUTLINE;
            const cell = { i, xL, xR, ytL, ybL, ytR, ybR };
            if (outlineRun && outlineRun.lastIdx === i - 1 && outlineRun.color === outColor) {
              outlineRun.cells.push(cell);
              outlineRun.lastIdx = i;
            } else {
              if (outlineRun) flushOutlineRun(outlineRun);
              outlineRun = { color: outColor, lastIdx: i, cells: [cell] };
            }
          } else if (outlineRun) {
            flushOutlineRun(outlineRun);
            outlineRun = null;
          }
        }
        if (outlineRun) flushOutlineRun(outlineRun);
      };

      renderBenzeneBand("L1");
      renderBenzeneBand("L2");
    }

    // Right-edge layer tags (L1 / L2 / L3) at the rightmost active station
    let lastActIdx = -1;
    for (let i = n - 1; i >= 0; i--) {
      if (cols[i]?.active && cols[i].l1BotmFt != null) {
        lastActIdx = i;
        break;
      }
    }
    if (lastActIdx >= 0) {
      const b0 = cols[lastActIdx].l1BotmFt;
      const topZ = wtArr[lastActIdx] ?? groundArr[lastActIdx] ?? b0 + 35;
      const tagX = Math.min(padL + plotW - 6, xOf(distArr[lastActIdx]) + 18);
      const tags = [
        { label: "L1", z: (topZ + b0) * 0.5 },
        { label: "L2", z: b0 - L2_THICKNESS_FT * 0.5 },
        { label: "L3", z: b0 - (L2_THICKNESS_FT + L3_BOTTOM_OFFSET_FT) * 0.5 },
      ];
      for (const tg of tags) {
        const py = yOf(tg.z);
        if (py >= padT + 10 && py <= padT + plotH - 6) {
          parts.push(`<text x="${tagX.toFixed(1)}" y="${(py + 3).toFixed(1)}" text-anchor="end" class="tm-horizon-tag">${tg.label}</text>`);
        }
      }
    }

    return parts.join("");
  }

  function renderPlumeLayerOnly() {
    updateSyncPill();
    if (!state.open || !state.activeTransect || !state.chartProj || !els.svgHost) return;
    const g = els.svgHost.querySelector("#tm-plume-layer");
    if (!g) {
      renderProfile();
      return;
    }
    g.innerHTML = buildPlumeSvgContent(state.activeTransect, state.chartProj);
  }

  function renderProfile() {
    const t = state.activeTransect;
    if (!t || !els.svgHost) return;

    updateSyncPill();

    const corridorWells = (t.wells || []).filter((w) => Math.abs(Number(w.offset_m) || 0) <= state.corridorM);
    if (
      state.wellMaxYear !== null &&
      !fallbackWellYearMap &&
      corridorWells.some((w) => w.drilled_year == null && w.priority_date == null)
    ) {
      ensureFallbackWellYearMap();
    }
    const visibleWells =
      state.wellMaxYear !== null
        ? corridorWells.filter((w) => {
            const yr = resolveWellYear(w);
            return yr !== null && yr <= state.wellMaxYear;
          })
        : corridorWells;

    state.wellsById.clear();
    for (const w of visibleWells) {
      if (w.id != null) state.wellsById.set(String(w.id), w);
    }

    els.title.textContent = t.title || "Valley Cross-Section";
    const wellWord = visibleWells.length === 1 ? "well" : "wells";
    const wellCountText =
      state.wellMaxYear !== null
        ? `${visibleWells.length} ${wellWord} ≤ ${state.wellMaxYear}`
        : `${visibleWells.length} ${wellWord}`;
    els.meta.textContent = `${t.direction || ""} · ${fmtNum(t.length_mi, 2)} mi · ±${state.corridorM.toLocaleString("en-US")} m corridor · ${wellCountText}`;

    const distArr = t.profile?.dist_mi || [];
    const groundArr = t.profile?.ground_ft || [];
    const wtArr = t.profile?.wt_ft || [];
    const totalMi = Math.max(0.05, Number(t.length_mi) || (distArr.length ? distArr[distArr.length - 1] : 1));

    const validGround = groundArr.filter((v) => v != null && Number.isFinite(Number(v)));
    const validWt = wtArr.filter((v) => v != null && Number.isFinite(Number(v)));
    const gMin = validGround.length ? Math.min(...validGround) : 6000;
    const gMax = validGround.length ? Math.max(...validGround) : 7000;
    const wtMin = validWt.length ? Math.min(...validWt) : gMin;

    const botElevs = visibleWells
      .map((w) => w.bottom_elev_ft)
      .filter((v) => v != null && Number.isFinite(Number(v)))
      .sort((a, b) => a - b);
    const p2Bot = botElevs.length ? botElevs[Math.max(0, Math.floor(botElevs.length * 0.02))] : gMin - 160;

    // Ensure room for L1/L2/L3 (down to ~160 ft below WT)
    const dataZMin = Math.floor(Math.min(gMin - 170, wtMin - 165, p2Bot - 45) / 50) * 50;
    const dataZMax = Math.ceil((gMax + 80) / 50) * 50;
    const dataSpanFt = Math.max(250, dataZMax - dataZMin);

    const svgW = 1020;
    const padL = 62;
    const padR = 28;
    const padT = 44;
    const padB = 26;
    const plotW = svgW - padL - padR;

    const totalFt = totalMi * FEET_PER_MILE;
    const pxPerFtTarget = (plotW / totalFt) * state.ve;
    const neededH = dataSpanFt * pxPerFtTarget;

    const minPlotH = state.expanded ? 260 : 160;
    const maxPlotH = state.expanded ? 345 : 210;

    let plotH;
    let yMin = dataZMin;
    let yMax = dataZMax;
    if (neededH < minPlotH) {
      plotH = minPlotH;
      const winSpan = plotH / pxPerFtTarget;
      const midZ = (dataZMin + dataZMax) * 0.5;
      yMin = Math.floor((midZ - winSpan * 0.5) / 50) * 50;
      yMax = yMin + winSpan;
      if (yMin > dataZMin) {
        yMin = dataZMin;
        yMax = yMin + winSpan;
      }
    } else if (neededH <= maxPlotH) {
      plotH = Math.round(neededH);
    } else {
      plotH = maxPlotH;
      const winSpan = plotH / pxPerFtTarget;
      yMin = dataZMin;
      yMax = yMin + winSpan;

      // Never clip the ground surface, water table, or shallow smear band off the top
      // on short or high-VE transects where winSpan is smaller than the depth span
      // between deep well bottoms and the land surface.
      const wtMax = validWt.length ? Math.max(...validWt) : gMax;
      const targetTop =
        gMax - gMin <= 300
          ? Math.min(dataZMax, Math.ceil((gMax + 35) / 50) * 50)
          : Math.min(dataZMax, Math.ceil(Math.max(gMin + 120, wtMax + 35) / 50) * 50);

      if (yMax < targetTop) {
        yMax = targetTop;
        const minVisibleBot = Math.max(
          dataZMin,
          Math.floor((Math.min(wtMin, gMin) - 120) / 50) * 50
        );
        yMin = Math.min(minVisibleBot, yMax - winSpan);
      }
    }

    const svgH = padT + plotH + padB;
    const xOf = (mi) => padL + (mi / totalMi) * plotW;
    const yOf = (ft) => padT + ((yMax - ft) / (yMax - yMin)) * plotH;
    const clampY = (py) => Math.max(padT, Math.min(padT + plotH, py));
    const groundAtMi = (mi) => sampleProfileAtDistMi(t, mi)?.groundFt ?? gMin;

    state.chartProj = {
      width: svgW,
      height: svgH,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      xMin: 0,
      xMax: totalMi,
      yMin,
      yMax,
      xOf,
      yOf,
    };

    // Ground path & subsurface fill
    const groundPts = [];
    for (let i = 0; i < distArr.length; i++) {
      if (groundArr[i] == null) continue;
      groundPts.push([xOf(distArr[i]), yOf(groundArr[i])]);
    }
    const groundLineD = groundPts
      .map((pt, i) => `${i === 0 ? "M" : "L"}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`)
      .join(" ");
    const subsurfacePolyD = groundPts.length
      ? `${groundLineD} L${groundPts[groundPts.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${groundPts[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`
      : "";

    // Surficial geology ribbon (15px directly under ground)
    const ribbonDepthPx = 15;
    const geolSegments = t.geol_segments || [];
    const ribbonPaths = [];
    const ribbonLabels = [];
    const seenGeol = new Map();

    for (let sIdx = 0; sIdx < geolSegments.length; sIdx++) {
      const seg = geolSegments[sIdx];
      const s0 = Math.max(0, Number(seg.start_mi));
      const s1 = Math.min(totalMi, Number(seg.end_mi));
      if (s1 <= s0) continue;
      if (seg.symbol && !seenGeol.has(seg.symbol)) {
        seenGeol.set(seg.symbol, seg);
      }

      const ptsTop = [[xOf(s0), yOf(groundAtMi(s0))]];
      for (let i = 0; i < distArr.length; i++) {
        if (distArr[i] > s0 && distArr[i] < s1 && groundArr[i] != null) {
          ptsTop.push([xOf(distArr[i]), yOf(groundArr[i])]);
        }
      }
      ptsTop.push([xOf(s1), yOf(groundAtMi(s1))]);

      const topStr = ptsTop.map((pt, i) => `${i === 0 ? "M" : "L"}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join(" ");
      const botStr = ptsTop
        .slice()
        .reverse()
        .map((pt) => `L${pt[0].toFixed(1)},${(pt[1] + ribbonDepthPx).toFixed(1)}`)
        .join(" ");
      ribbonPaths.push(
        `<path d="${topStr} ${botStr} Z" fill="${esc(seg.color_hex || "#d9d6ce")}" fill-opacity="0.82" stroke="none" />`
      );

      if (xOf(s1) - xOf(s0) >= 28 && seg.symbol) {
        const midMi = (s0 + s1) * 0.5;
        const lx = xOf(midMi);
        const ly = yOf(groundAtMi(midMi)) + 11;
        if (ly > padT + 9 && ly < padT + plotH - 6) {
          ribbonLabels.push(
            `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" class="tm-geol-code">${esc(seg.symbol)}</text>`
          );
        }
      }
    }

    // Water table line
    let wtPathsHtml = "";
    if (wtArr.length) {
      const segs = [];
      let cur = [];
      for (let i = 0; i < distArr.length; i++) {
        const v = wtArr[i];
        if (v != null && Number.isFinite(Number(v))) {
          cur.push([xOf(distArr[i]), yOf(Number(v))]);
        } else if (cur.length >= 2) {
          segs.push(cur);
          cur = [];
        } else {
          cur = [];
        }
      }
      if (cur.length >= 2) segs.push(cur);
      wtPathsHtml = segs
        .map((pts) => {
          const d = pts.map((pt, i) => `${i === 0 ? "M" : "L"}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join(" ");
          return `<path d="${d}" fill="none" stroke="#ffffff" stroke-width="3.2" stroke-opacity="0.72" />
                  <path d="${d}" fill="none" stroke="#2c5d7c" stroke-width="1.9" stroke-dasharray="6 3" />`;
        })
        .join("");
    }

    // Elevation & distance grid
    const yStep = niceStep(yMax - yMin, 5);
    let yGridHtml = "";
    for (let z = Math.ceil(yMin / yStep) * yStep; z <= yMax + 0.01; z += yStep) {
      const py = yOf(z);
      if (py < padT - 1 || py > padT + plotH + 1) continue;
      yGridHtml += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e3e0d8" stroke-width="0.7" />
        <text x="${padL - 7}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" class="tm-axis-tick">${Math.round(z).toLocaleString("en-US")}'</text>`;
    }

    const xStep = niceStep(totalMi, 7);
    let xGridHtml = "";
    for (let m = 0; m <= totalMi + 1e-6; m += xStep) {
      const px = xOf(m);
      xGridHtml += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="#eceae2" stroke-width="0.6" />
        <text x="${px.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" class="tm-axis-tick">${fmtNum(m, xStep < 1 ? 1 : 0)} mi</text>`;
    }

    // Datums (Wilson & Snake River Bridge)
    let datumsHtml = "";
    for (const dm of [
      { elev: WILSON_DATUM_FT, label: "Wilson 6,151'", color: "#9e6b24", dy: 10 },
      { elev: SNAKE_BRIDGE_DATUM_FT, label: "Snake R. 6,161'", color: "#2c5d7c", dy: -3 },
    ]) {
      if (dm.elev < yMin || dm.elev > yMax) continue;
      const py = yOf(dm.elev);
      datumsHtml += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="${dm.color}" stroke-width="0.9" stroke-dasharray="2 3" stroke-opacity="0.7" />
        <text x="${padL + 4}" y="${(py + dm.dy).toFixed(1)}" text-anchor="start" class="tm-datum-label" fill="${dm.color}">${esc(dm.label)}</text>`;
    }

    // Fault crossings: deduplicate repeated names within 1.0 km (0.6214 mi) +
    // greedy 2-row horizontal x-interval collision avoidance (keeping all dashed lines + <title>)
    const shortenFaultName = (raw) => {
      const s = String(raw || "Fault").trim();
      if (/normal fault\s*\(500k bedrock\)/i.test(s)) return "500k fault";
      if (/thrust fault\s*\(500k bedrock\)/i.test(s)) return "500k thrust";
      if (/teton fault\s*\(southern section\)/i.test(s)) return "Teton F. (S)";
      if (/teton fault\s*\(central section\)/i.test(s)) return "Teton F. (C)";
      if (/teton fault\s*\(northern section\)/i.test(s)) return "Teton F. (N)";
      if (/phillips valley fault\s*\(southern section\)/i.test(s)) return "Phillips Valley F. (S)";
      if (/phillips valley fault/i.test(s)) return "Phillips Valley F.";
      if (/east gros ventre fault/i.test(s)) return "E. Gros Ventre F.";
      if (/hoback fault/i.test(s)) return "Hoback F.";
      if (/dotted fault/i.test(s)) return "Dotted F.";
      return s
        .replace(/\s*\(500k bedrock\)/i, " (500k)")
        .replace(/\s*\(southern section\)/i, " (S)")
        .replace(/\s*\(northern section\)/i, " (N)")
        .replace(/\s*\(central section\)/i, " (C)")
        .replace(/\s+fault\b/i, " F.");
    };

    const normalizeFaultKey = (raw) =>
      String(raw || "fault")
        .toLowerCase()
        .replace(/\s*\([^)]*\)\s*/g, " ")
        .replace(/\bfault\b/g, "")
        .replace(/[^a-z0-9]+/g, " ")
        .trim();

    const overlapsOccupied = (intervals, x0, x1, pad = 6) => {
      for (let i = 0; i < intervals.length; i++) {
        const [ox0, ox1] = intervals[i];
        if (x0 - pad < ox1 && x1 + pad > ox0) return true;
      }
      return false;
    };

    let faultsHtml = "";
    const rawFaults = (t.fault_crossings || []).slice().sort((a, b) => a.dist_mi - b.dist_mi);
    const FAULT_DEDUP_MI = 1.0 / 1.609344; // 1.0 km
    const FAULT_MIN_SLOT_PX = 68;
    const faultOccupiedRows = [[], []];
    const lastLabeledDistByKey = new Map();
    let lastDrawnLineX = -1e9;
    let lastDrawnLineKey = "";

    for (const f of rawFaults) {
      const fx = xOf(f.dist_mi);
      const rawName = String(f.name || "Fault").trim();
      const normKey = normalizeFaultKey(rawName);

      // Skip exact-pixel duplicate crossings of the same fault (e.g. twin polyline vertices)
      if (normKey === lastDrawnLineKey && Math.abs(fx - lastDrawnLineX) < 1.5) {
        continue;
      }
      lastDrawnLineX = fx;
      lastDrawnLineKey = normKey;

      const fyG = yOf(groundAtMi(f.dist_mi));
      const fyTop = Math.max(padT + 2, fyG - 10);
      const fyBot = padT + plotH;
      const shortFault = shortenFaultName(rawName);
      const prevLabeledDist = lastLabeledDistByKey.get(normKey);
      const isDuplicateNearby =
        prevLabeledDist != null && Math.abs(f.dist_mi - prevLabeledDist) < FAULT_DEDUP_MI;

      let labelEl = "";
      if (!isDuplicateNearby) {
        const estW = Math.max(44, shortFault.length * 5.8 + 10);
        const slotW = Math.max(estW, FAULT_MIN_SLOT_PX);
        let anchor = "start";
        let lx = fx + 3;
        let span0 = lx;
        let span1 = lx + slotW;
        if (fx + 3 + estW > padL + plotW - 4) {
          anchor = "end";
          lx = fx - 3;
          span0 = lx - slotW;
          span1 = lx;
        }
        const textFitsPlot =
          anchor === "start"
            ? lx + estW <= padL + plotW - 2
            : lx - estW >= padL + 2;

        if (textFitsPlot) {
          const midMi = Math.max(
            0,
            Math.min(totalMi, (((anchor === "start" ? lx + estW * 0.5 : lx - estW * 0.5) - padL) / plotW) * totalMi)
          );
          const fyGMid = yOf(groundAtMi(midMi));

          let chosenTier = -1;
          for (let tier = 0; tier < 2; tier++) {
            const candY = padT + 12 + tier * 13;
            const hitsRibbonAtFx = candY >= fyG - 3 && candY <= fyG + ribbonDepthPx + 6;
            const hitsRibbonAtMid = candY >= fyGMid - 3 && candY <= fyGMid + ribbonDepthPx + 6;
            if (!hitsRibbonAtFx && !hitsRibbonAtMid && !overlapsOccupied(faultOccupiedRows[tier], span0, span1, 4)) {
              chosenTier = tier;
              break;
            }
          }
          // Fallback when terrain rises near top of plot: allow tier 0 if still collision-free horizontally
          if (chosenTier === -1 && fyG > padT + 14 && !overlapsOccupied(faultOccupiedRows[0], span0, span1, 4)) {
            chosenTier = 0;
          }

          if (chosenTier >= 0) {
            faultOccupiedRows[chosenTier].push([span0, span1]);
            lastLabeledDistByKey.set(normKey, f.dist_mi);
            const labelY = padT + 12 + chosenTier * 13;
            labelEl = `<text x="${lx.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="${anchor}" class="tm-fault-label">${esc(shortFault)}</text>`;
          }
        }
      }

      const tipTitle = `${rawName} (${fmtNum(f.dist_mi, 2)} mi)`;
      faultsHtml += `<g>
        <title>${esc(tipTitle)}</title>
        <line x1="${fx.toFixed(1)}" y1="${fyTop.toFixed(1)}" x2="${fx.toFixed(1)}" y2="${fyBot.toFixed(1)}" stroke="#9e6b24" stroke-width="1.2" stroke-dasharray="4 3" stroke-opacity="0.85" />
        <line x1="${fx.toFixed(1)}" y1="${fyTop.toFixed(1)}" x2="${fx.toFixed(1)}" y2="${fyBot.toFixed(1)}" stroke="transparent" stroke-width="8" />
        ${labelEl}
      </g>`;
    }

    // Landmarks in top margin with 2-row x-interval collision avoidance
    let landmarksHtml = "";
    const lms = (t.landmarks || []).slice().sort((a, b) => a.dist_mi - b.dist_mi);
    const lmOccupiedRows = [[], []];
    for (const lm of lms) {
      const lx = xOf(lm.dist_mi);
      const ly = clampY(yOf(groundAtMi(lm.dist_mi)));
      const lmText = String(lm.label || lm.id || "").trim();
      const estW = Math.max(40, lmText.length * 5.8 + 8);
      const anchor = lx < padL + 54 ? "start" : lx > padL + plotW - 54 ? "end" : "middle";
      const span0 = anchor === "start" ? lx : anchor === "end" ? lx - estW : lx - estW * 0.5;
      const span1 = anchor === "start" ? lx + estW : anchor === "end" ? lx : lx + estW * 0.5;

      let lmRow = -1;
      for (let tier = 0; tier < 2; tier++) {
        if (!overlapsOccupied(lmOccupiedRows[tier], span0, span1, 4)) {
          lmRow = tier;
          break;
        }
      }
      if (lmRow >= 0) {
        lmOccupiedRows[lmRow].push([span0, span1]);
      }
      const textY = padT - 8 - Math.max(0, lmRow) * 12;
      landmarksHtml += `<g>
        <title>${esc(lmText)} (${fmtNum(lm.dist_mi, 2)} mi)</title>
        <line x1="${lx.toFixed(1)}" y1="${(lmRow >= 0 ? textY + 3 : padT).toFixed(1)}" x2="${lx.toFixed(1)}" y2="${ly.toFixed(1)}" stroke="#5a625e" stroke-width="0.8" stroke-dasharray="1.5 2" />
        <circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="2.2" fill="#1d2320" />
        ${lmRow >= 0 ? `<text x="${lx.toFixed(1)}" y="${textY.toFixed(1)}" text-anchor="${anchor}" class="tm-landmark-label">${esc(lmText)}</text>` : ""}
      </g>`;
    }

    // Projected wells color-coded by use
    const wellsHtml = [];
    for (const w of visibleWells) {
      if (w.ground_elev_ft == null) continue;
      const wx = xOf(w.dist_mi);
      const yTop = clampY(yOf(w.ground_elev_ft));
      const hasBot = w.bottom_elev_ft != null;
      const hasWat = w.water_elev_ft != null;
      const yBotRaw = hasBot ? yOf(w.bottom_elev_ft) : hasWat ? yOf(w.water_elev_ft) : yTop + 5;
      const yBot = clampY(yBotRaw);
      const useStyle = classifyWellUse(w);

      let inner = "";
      if (hasWat && hasBot && w.water_elev_ft > w.bottom_elev_ft) {
        const yWat = clampY(yOf(w.water_elev_ft));
        inner += `<line x1="${wx.toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yWat.toFixed(1)}" stroke="#9a968c" stroke-width="1.2" />`;
        inner += `<line x1="${wx.toFixed(1)}" y1="${yWat.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${useStyle.color}" stroke-width="1.9" />`;
        inner += `<polygon points="${(wx - 2.3).toFixed(1)},${(yWat - 2.8).toFixed(1)} ${(wx + 2.3).toFixed(1)},${(yWat - 2.8).toFixed(1)} ${wx.toFixed(1)},${(yWat + 0.6).toFixed(1)}" fill="${useStyle.color}" />`;
      } else {
        inner += `<line x1="${wx.toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${useStyle.color}" stroke-width="1.5" />`;
      }
      inner += `<circle cx="${wx.toFixed(1)}" cy="${yTop.toFixed(1)}" r="1.8" fill="${useStyle.color}" />`;
      inner += `<line class="tm-well-hit" x1="${wx.toFixed(1)}" y1="${Math.max(padT, yTop - 4).toFixed(1)}" x2="${wx.toFixed(1)}" y2="${Math.min(padT + plotH, Math.max(yBot + 4, yTop + 10)).toFixed(1)}" stroke="transparent" stroke-width="8" />`;

      wellsHtml.push(`<g class="tm-well" data-well-id="${esc(w.id)}" style="cursor:pointer;">${inner}</g>`);
    }

    const plumeLayerHtml = buildPlumeSvgContent(t, state.chartProj);

    els.svgHost.innerHTML = `
      <svg id="tm-svg" class="tm-svg" viewBox="0 0 ${svgW} ${svgH}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Cross-section profile with 3D contaminant plumes">
        <defs>
          <clipPath id="tm-plot-clip">
            <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" />
          </clipPath>
          <pattern id="tm-est-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" stroke="#ffffff" stroke-width="2" />
          </pattern>
        </defs>

        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#d8d5cd" stroke-width="1" />
        ${yGridHtml}
        ${xGridHtml}

        <g clip-path="url(#tm-plot-clip)">
          ${subsurfacePolyD ? `<path d="${subsurfacePolyD}" fill="#f3f1ea" />` : ""}
          <g id="tm-plume-layer">${plumeLayerHtml}</g>
          ${ribbonPaths.join("")}
          ${ribbonLabels.join("")}
          ${datumsHtml}
          ${faultsHtml}
          ${wtPathsHtml}
          ${groundLineD ? `<path d="${groundLineD}" fill="none" stroke="#1d2320" stroke-width="1.8" stroke-linejoin="round" />` : ""}
          <g id="tm-wells-layer">${wellsHtml.join("")}</g>
          <g id="tm-cursor-layer" class="is-hidden" style="pointer-events:none;">
            <line id="tm-cursor-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1d2320" stroke-width="1" stroke-dasharray="2 2" stroke-opacity="0.7" />
            <circle id="tm-cursor-gdot" cx="${padL}" cy="${padT}" r="3" fill="#1d2320" stroke="#ffffff" stroke-width="1" />
            <circle id="tm-cursor-wdot" cx="${padL}" cy="${padT}" r="3" fill="#2c5d7c" stroke="#ffffff" stroke-width="1" class="is-hidden" />
          </g>
        </g>

        ${landmarksHtml}

        <!-- Endpoint A / B badges -->
        <text x="${padL}" y="${padT - 31}" text-anchor="start" class="tm-landmark-label">A</text>
        <text x="${padL + plotW}" y="${padT - 31}" text-anchor="end" class="tm-landmark-label" fill="#a84a28">B</text>
      </svg>
    `;

    // Compact legend footer
    const wellKeyHtml = Object.values(WELL_USE_STYLE)
      .map(
        (u) => `<span class="tm-key-item"><span class="tm-swatch" style="background:${u.color};"></span>${esc(u.label)}</span>`
      )
      .join("");
    const geolKeyHtml = Array.from(seenGeol.values())
      .slice(0, 7)
      .map(
        (g) =>
          `<span class="tm-key-item" title="${esc(g.name || "")}"><span class="tm-swatch" style="background:${esc(g.color_hex || "#d9d6ce")};border:1px solid #9a968c;"></span>${esc(g.symbol)}</span>`
      )
      .join("");
    els.footerKey.innerHTML = `
      <span class="tm-key-list">
        <span class="tm-key-item"><span class="tm-key-line" style="background:#1d2320;"></span>Ground (10m 3DEP)</span>
        <span class="tm-key-item"><span class="tm-key-line" style="border-top:2px dashed #2c5d7c;height:0;"></span>Water table</span>
        <span class="tm-key-item"><span class="tm-key-line" style="border-top:1.5px dashed #9e6b24;height:0;"></span>Fault</span>
        ${wellKeyHtml}
      </span>
      <span class="tm-key-list">${geolKeyHtml}</span>
    `;

    bindSvgInteractions();
    if (state.hoveredDistMi != null) {
      updateHoverReadout(state.hoveredDistMi);
    }
  }

  function updateHoverReadout(distMi) {
    const t = state.activeTransect;
    const proj = state.chartProj;
    if (!t || !proj || !els.readout) return;

    const pt = sampleProfileAtDistMi(t, distMi);
    const seg = findGeolSegmentAtMi(t.geol_segments, pt.distMi);

    // Move SVG crosshair
    const curG = els.svgHost?.querySelector("#tm-cursor-layer");
    const curLine = els.svgHost?.querySelector("#tm-cursor-line");
    const gDot = els.svgHost?.querySelector("#tm-cursor-gdot");
    const wDot = els.svgHost?.querySelector("#tm-cursor-wdot");
    if (curG && curLine && gDot && wDot) {
      const px = proj.xOf(pt.distMi);
      curG.classList.remove("is-hidden");
      curLine.setAttribute("x1", px.toFixed(1));
      curLine.setAttribute("x2", px.toFixed(1));
      if (pt.groundFt != null) {
        gDot.setAttribute("cx", px.toFixed(1));
        gDot.setAttribute("cy", Math.max(proj.padT, Math.min(proj.padT + proj.plotH, proj.yOf(pt.groundFt))).toFixed(1));
        gDot.classList.remove("is-hidden");
      } else {
        gDot.classList.add("is-hidden");
      }
      if (pt.wtFt != null) {
        wDot.setAttribute("cx", px.toFixed(1));
        wDot.setAttribute("cy", Math.max(proj.padT, Math.min(proj.padT + proj.plotH, proj.yOf(pt.wtFt))).toFixed(1));
        wDot.classList.remove("is-hidden");
      } else {
        wDot.classList.add("is-hidden");
      }
    }

    const dtw = pt.groundFt != null && pt.wtFt != null ? Math.max(0, pt.groundFt - pt.wtFt) : null;
    const leftItems = [
      `<strong>${fmtNum(pt.distMi, 2)} mi</strong>`,
      `Ground: <strong>${pt.groundFt != null ? `${Math.round(pt.groundFt).toLocaleString("en-US")}'` : "—"}</strong>`,
      `WT: <strong>${pt.wtFt != null ? `${Math.round(pt.wtFt).toLocaleString("en-US")}'` : "—"}</strong>${dtw != null ? ` (${fmtNum(dtw, 0)}' bls)` : ""}`,
      seg?.symbol ? `Rock: <strong>${esc(seg.symbol)}</strong>` : "",
    ].filter(Boolean);

    // Sample live L1 / L2 / L3 contaminant concentrations (with ±0.30*hw corridor peak sampling for benzene)
    const plumeChips = [];
    if (valleyPlumes && state.showPlumes) {
      const ps = valleyPlumes.getState?.() || {};
      const isHazardStyle = ps.renderStyle === "hazard";
      const includeBenzene = Array.isArray(ps.contaminants) && ps.contaminants.includes("benzene");
      const perpOffset = includeBenzene ? computeTransectPerpOffset(t, state.corridorM) : null;
      const col = sampleColumnWithBenzeneCorridor(pt.lat, pt.lon, perpOffset, includeBenzene);
      if (col.active) {
        const l1Bz = col.horizons.L1?.benzene;
        if (l1Bz && Number(l1Bz.conc) >= BENZENE_MIN_CONC) {
          const bzColor = isHazardStyle ? getHazardBandColor(l1Bz, valleyPlumes) : BENZENE_MULTILAYER_FILL;
          const bzMcl = l1Bz.exceedsMcl || Number(l1Bz.conc) >= BENZENE_MCL_CONC;
          const mclBadge = bzMcl ? ` (${fmtNum(l1Bz.mclMultiple || l1Bz.conc / BENZENE_MCL_CONC, 1)}× MCL)` : "";
          const estTag = l1Bz.isEstimatedOnly ? " est." : "";
          plumeChips.push(
            `<span class="tm-plume-chip${bzMcl ? " is-mcl" : ""}">
              <span class="tm-swatch" style="background:${esc(bzColor)};"></span>
              <span><strong>L1 smear</strong> ${esc(l1Bz.label)}: ${fmtConc(l1Bz.conc)} ${esc(l1Bz.unit)}${mclBadge}${estTag}</span>
            </span>`
          );
        }
        for (const hKey of ["L1", "L2", "L3"]) {
          const hVals = col.horizons[hKey] || {};
          const hits = Object.values(hVals)
            .filter((r) => {
              if (!r || r.conc <= 0) return false;
              if (r.id === "benzene") {
                if (hKey === "L1" || hKey === "L3") return false;
                return Number(r.conc) >= BENZENE_MIN_CONC;
              }
              return true;
            })
            .sort((a, b) =>
              isHazardStyle
                ? (b.mclMultiple - a.mclMultiple) || (b.normAdv - a.normAdv)
                : b.normAdv - a.normAdv
            );
          if (!hits.length) continue;
          const top = hits[0];
          const chipColor = isHazardStyle
            ? getHazardBandColor(top, valleyPlumes)
            : top.id === "benzene"
              ? BENZENE_MULTILAYER_FILL
              : top.color;
          const extra = hits.length > 1 ? ` +${hits.length - 1}` : "";
          const mclBadge = top.exceedsMcl ? ` (${fmtNum(top.mclMultiple, 1)}× MCL)` : "";
          const estTag = top.isEstimatedOnly ? " est." : "";
          plumeChips.push(
            `<span class="tm-plume-chip${top.exceedsMcl ? " is-mcl" : ""}">
              <span class="tm-swatch" style="background:${esc(chipColor)};"></span>
              <span><strong>${hKey}</strong> ${esc(top.label)}: ${fmtConc(top.conc)} ${esc(top.unit)}${mclBadge}${estTag}${extra}</span>
            </span>`
          );
        }
      }
    }

    els.readout.innerHTML = `
      <span class="tm-readout-group">${leftItems.join(" · ")}</span>
      <span class="tm-readout-group">${plumeChips.length ? plumeChips.join("") : `<span style="color:#5a625e;">No active plume above floor at cursor</span>`}</span>
    `;
  }

  function bindSvgInteractions() {
    const svgEl = els.svgHost?.querySelector("#tm-svg");
    if (!svgEl) return;

    svgEl.addEventListener("mousemove", (e) => {
      const proj = state.chartProj;
      if (!proj) return;
      let vx;
      const ctm = typeof svgEl.getScreenCTM === "function" ? svgEl.getScreenCTM() : null;
      if (ctm && ctm.a) {
        vx = (e.clientX - ctm.e) / ctm.a;
      } else {
        const rect = svgEl.getBoundingClientRect();
        if (rect.width <= 0) return;
        vx = ((e.clientX - rect.left) / rect.width) * proj.width;
      }
      if (vx >= proj.padL && vx <= proj.padL + proj.plotW) {
        const distMi = ((vx - proj.padL) / proj.plotW) * (proj.xMax - proj.xMin);
        state.hoveredDistMi = distMi;
        updateHoverReadout(distMi);
      }

      const wellG = e.target.closest(".tm-well");
      if (wellG && els.wellTip) {
        const wid = wellG.getAttribute("data-well-id");
        const w = state.wellsById.get(String(wid));
        if (w) {
          els.wellTip.innerHTML = renderWellTooltipCard(w, {
            includeOffset: true,
            showBottomElev: true,
            deltaWilson: true,
            fallbackLabel: "Projected Well",
          });
          els.wellTip.classList.remove("is-hidden");
          positionFloatingTip(els.wellTip, els.svgStage, e.clientX, e.clientY);
          return;
        }
      }
      if (els.wellTip) els.wellTip.classList.add("is-hidden");
    });

    svgEl.addEventListener("mouseleave", () => {
      state.hoveredDistMi = null;
      const curG = els.svgHost?.querySelector("#tm-cursor-layer");
      if (curG) curG.classList.add("is-hidden");
      if (els.wellTip) els.wellTip.classList.add("is-hidden");
    });
  }

  // ---- Public Actions ----

  function startDrawMode() {
    if (isPhoneViewport()) return false;
    ensureModalDom();
    return setDrawMode(true);
  }

  function cancelDrawMode() {
    return setDrawMode(false);
  }

  function toggleDrawMode() {
    return state.drawMode ? cancelDrawMode() : startDrawMode();
  }

  async function openPreset(presetId = null, opts = {}) {
    if (isPhoneViewport()) return null;
    ensureModalDom();
    cancelDrawMode();
    applyDisplayOptions(opts);
    setOpen(true);

    const presets = await loadPresetsOnce();
    if (!presets.length) return null;
    const preset = (presetId ? presets.find((p) => p.id === presetId) : null) || presets[0];
    if (!preset) return null;

    state.activePresetId = preset.id;
    if (els.presetSelect) els.presetSelect.value = preset.id;
    state.activeTransect = preset;
    if (Array.isArray(preset.start) && Array.isArray(preset.end)) {
      placeDraggableEndpoints(preset.start, preset.end);
      if (map && opts.fitBounds !== false) {
        if (typeof map.invalidateSize === "function") {
          map.invalidateSize({ pan: false });
        }
        const b = L.latLngBounds([
          [preset.start[1], preset.start[0]],
          [preset.end[1], preset.end[0]],
        ]);
        map.fitBounds(b.pad(0.28), { padding: [36, 36] });
      }
    }
    renderProfile();
    notifyStateChange();
    // Preload hydro_grid.bin in background so dragging A or B re-slices in < 5ms
    slicer.preload().catch(() => {});
    return preset;
  }

  async function openCustom({
    lon1,
    lat1,
    lon2,
    lat2,
    corridorM = state.corridorM,
    ve = undefined,
    showPlumes = undefined,
    expanded = undefined,
    title = null,
  }) {
    if (isPhoneViewport()) return null;
    ensureModalDom();
    cancelDrawMode();
    applyDisplayOptions({ corridorM, ve, showPlumes, expanded });
    setOpen(true);
    loadPresetsOnce();
    placeDraggableEndpoints([lon1, lat1], [lon2, lat2]);
    const res = await sliceAndRender([lon1, lat1], [lon2, lat2], {
      corridorM: state.corridorM,
      presetId: "custom",
      title,
    });
    notifyStateChange();
    return res;
  }

  function close({ clearMap = false } = {}) {
    const wasOpen = state.open;
    cancelDrawMode();
    dismissMapToast();
    setOpen(false);
    if (clearMap) clearMapGraphics();
    if (wasOpen) notifyStateChange();
  }

  function setWellMaxYear(maxYear) {
    const next =
      maxYear === null || maxYear === undefined || maxYear === "" || !Number.isFinite(Number(maxYear))
        ? null
        : Math.round(Number(maxYear));
    if (next === state.wellMaxYear) return state.wellMaxYear;
    state.wellMaxYear = next;
    if (state.open && state.activeTransect) {
      renderProfile();
    }
    return state.wellMaxYear;
  }

  function refreshPlumes() {
    if (state.open) {
      renderPlumeLayerOnly();
      if (state.hoveredDistMi != null) updateHoverReadout(state.hoveredDistMi);
    }
  }

  function onMediaChange(e) {
    if (e.matches) {
      // Viewport dropped below 760px: abort any in-flight hydro_grid.bin download and close cleanly
      slicer.abort();
      close({ clearMap: true });
    }
  }

  // Wire live plume subscription & viewport guard
  if (valleyPlumes && typeof valleyPlumes.subscribe === "function") {
    unsubscribePlumes = valleyPlumes.subscribe(() => {
      if (!destroyed && state.open) {
        renderPlumeLayerOnly();
        if (state.hoveredDistMi != null) updateHoverReadout(state.hoveredDistMi);
      }
    });
  }

  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    mediaQuery = window.matchMedia(PHONE_MEDIA_QUERY);
    if (typeof mediaQuery.addEventListener === "function") {
      mediaQuery.addEventListener("change", onMediaChange);
    } else if (typeof mediaQuery.addListener === "function") {
      mediaQuery.addListener(onMediaChange);
    }
  }

  if (typeof document !== "undefined") {
    document.addEventListener("keydown", onDocumentKeyDown);
  }

  function destroy() {
    destroyed = true;
    slicer.abort();
    close({ clearMap: true });
    if (unsubscribePlumes) {
      unsubscribePlumes();
      unsubscribePlumes = null;
    }
    if (mediaQuery) {
      if (typeof mediaQuery.removeEventListener === "function") {
        mediaQuery.removeEventListener("change", onMediaChange);
      } else if (typeof mediaQuery.removeListener === "function") {
        mediaQuery.removeListener(onMediaChange);
      }
    }
    if (typeof document !== "undefined") {
      document.removeEventListener("keydown", onDocumentKeyDown);
    }
  }

  return {
    isSupported: () => !isPhoneViewport(),
    startDrawMode,
    cancelDrawMode,
    toggleDrawMode,
    isDrawMode: () => state.drawMode,
    openPreset,
    openCustom,
    close,
    isOpen: () => state.open,
    clearMapGraphics,
    setWellMaxYear,
    refreshPlumes,
    getState: () => ({
      open: state.open,
      expanded: state.expanded,
      drawMode: state.drawMode,
      corridorM: state.corridorM,
      ve: state.ve,
      showPlumes: state.showPlumes,
      wellMaxYear: state.wellMaxYear,
      activePresetId: state.activePresetId,
      endpoints: state.activeEndpoints,
      supported: !isPhoneViewport(),
    }),
    destroy,
  };
}
