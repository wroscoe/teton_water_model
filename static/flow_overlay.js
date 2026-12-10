// Earth.nullschool-style animated groundwater streamlines & contaminant plume overlay for Leaflet.
// Renders two stacked HiDPI canvases inside Leaflet's flowPane (zIndex 395, pointer-events: none)
// so well hover tooltips and clicks (wellsPane 410) remain 100% unobstructed.

import {
  createPlumeSimulation,
  evaluateImpactedWells,
  M_TO_FT,
  mulberry32,
} from "./flow_model.js";
import { formatLatLonCompass, hexToRgb, metersPerDegLat, metersPerDegLon } from "./shared.js";

const DEG_TO_RAD = Math.PI / 180;
const CM_TO_FT = M_TO_FT / 100.0;
const NUM_STREAM_PARTICLES_2D = 1500;
const NUM_STREAM_PARTICLES_SINGLE_3D = 1500;
const NUM_STREAM_PARTICLES_PER_LEVEL_ALL3 = 600;
const MAX_STREAM_PARTICLES = 1800;
const MAX_DPR = 2;

const STREAM_3D_HEX = Object.freeze({
  light: Object.freeze(["#c97a00", "#1472a4", "#a62c6f"]),
  dark: Object.freeze(["#f0b429", "#38bdf8", "#f472b6"]),
});

const LEVEL_INDEX_BY_MODE = Object.freeze({
  shallow: 0,
  mid: 1,
  deep: 2,
});

function normalizeDepthMode(mode) {
  if (mode === null || mode === undefined || mode === false) return "off";
  const s = String(mode).trim().toLowerCase();
  if (!s || s === "off" || s === "none" || s === "false") return "off";
  if (s === "shallow" || s === "25" || s === "25ft" || s === "0") return "shallow";
  if (s === "mid" || s === "95" || s === "95ft" || s === "1") return "mid";
  if (s === "deep" || s === "320" || s === "320ft" || s === "2") return "deep";
  if (s === "all3" || s === "all" || s === "layered" || s === "3") return "all3";
  return "off";
}

function normalizeBasemapTone(tone) {
  const s = String(tone || "light").trim().toLowerCase();
  return s === "dark" || s === "satellite" ? "dark" : "light";
}

function buildRgbaStyle(hex, alpha) {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

const STREAM_3D_STROKE_STYLES = Object.freeze({
  light: Object.freeze({
    single: Object.freeze([
      buildRgbaStyle(STREAM_3D_HEX.light[0], 0.86),
      buildRgbaStyle(STREAM_3D_HEX.light[1], 0.86),
      buildRgbaStyle(STREAM_3D_HEX.light[2], 0.86),
    ]),
    all3: Object.freeze([
      buildRgbaStyle(STREAM_3D_HEX.light[0], 0.92),
      buildRgbaStyle(STREAM_3D_HEX.light[1], 0.84),
      buildRgbaStyle(STREAM_3D_HEX.light[2], 0.78),
    ]),
  }),
  dark: Object.freeze({
    single: Object.freeze([
      buildRgbaStyle(STREAM_3D_HEX.dark[0], 0.88),
      buildRgbaStyle(STREAM_3D_HEX.dark[1], 0.88),
      buildRgbaStyle(STREAM_3D_HEX.dark[2], 0.88),
    ]),
    all3: Object.freeze([
      buildRgbaStyle(STREAM_3D_HEX.dark[0], 0.94),
      buildRgbaStyle(STREAM_3D_HEX.dark[1], 0.86),
      buildRgbaStyle(STREAM_3D_HEX.dark[2], 0.80),
    ]),
  }),
});

const CONTAMINANT_HEX = {
  nitrate: "#a84a28",
  ecoli: "#8c2d52",
  phosphorus: "#4a6b53",
  benzene: "#9e6b24",
  pfas: "#6b4c9a",
};

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function emptyImpacted() {
  return {
    count: 0,
    earliestDay: null,
    maxRelConcPct: 0,
    dischargedPct: 0,
    wells: [],
  };
}

/**
 * Create a cached 48x48 offscreen radial density halo sprite for soft plume clouds.
 */
function createHaloSprite(hexColor) {
  const [r, g, b] = hexToRgb(hexColor);
  const size = 48;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const half = size / 2;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, `rgba(${r}, ${g}, ${b}, 0.22)`);
  grad.addColorStop(0.45, `rgba(${r}, ${g}, ${b}, 0.10)`);
  grad.addColorStop(1.0, `rgba(${r}, ${g}, ${b}, 0.0)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  return c;
}

export function createMapFlowOverlay({
  map,
  flowStore,
  getFlowField,
  getFlowField3D,
  flowField3D = null,
  streamDepthMode = null,
  basemapTone: initialBasemapTone = "light",
  getWellIndex,
  onWellClick,
  onPlumeUpdate,
}) {
  if (!map || !flowStore) {
    throw new Error("createMapFlowOverlay requires { map, flowStore }");
  }

  // Ensure flowPane exists at zIndex 395 (above streamsPane 380, below wellsPane 410)
  let flowPane = map.getPane("flowPane");
  if (!flowPane) {
    flowPane = map.createPane("flowPane");
    flowPane.style.zIndex = "395";
    flowPane.style.pointerEvents = "none";
  }

  let container = null;
  let streamCanvas = null;
  let plumeCanvas = null;
  let streamCtx = null;
  let plumeCtx = null;

  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let isActive = true;
  let isInteracting = false;
  let rafId = null;
  let lastFrameMs = 0;
  let destroyed = false;

  // Cached simulation & 3D flow state
  let overrideField2d = null;
  let overrideField3d = flowField3D || null;
  let explicitDepthMode = streamDepthMode !== null && streamDepthMode !== undefined
    ? normalizeDepthMode(streamDepthMode)
    : null;
  let basemapTone = normalizeBasemapTone(initialBasemapTone);
  let currentSim = null;
  let currentSimKey = "";
  let currentSimField = null;
  let lastFrame = null;
  let lastImpacted = emptyImpacted();

  // Cached radial halo sprites keyed by hex color
  const haloSpriteCache = new Map();
  function getHaloSprite(hex) {
    let spr = haloSpriteCache.get(hex);
    if (!spr) {
      spr = createHaloSprite(hex);
      haloSpriteCache.set(hex, spr);
    }
    return spr;
  }

  // Streamline particle pool (typed arrays for zero-GC 60fps animation)
  const pLon = new Float64Array(MAX_STREAM_PARTICLES);
  const pLat = new Float64Array(MAX_STREAM_PARTICLES);
  const pPrevX = new Float32Array(MAX_STREAM_PARTICLES);
  const pPrevY = new Float32Array(MAX_STREAM_PARTICLES);
  const pAge = new Float32Array(MAX_STREAM_PARTICLES);
  const pMaxAge = new Float32Array(MAX_STREAM_PARTICLES);
  const pAlive = new Uint8Array(MAX_STREAM_PARTICLES);
  const pHasPrev = new Uint8Array(MAX_STREAM_PARTICLES);
  const levelHasViewportCells = new Uint8Array(3);
  const sampleBuf = new Float64Array(6);
  const midBuf = new Float64Array(6);
  const sampleBuf3 = new Float64Array(3);
  const midBuf3 = new Float64Array(3);
  const streamRng = mulberry32(20261208);

  // Per-frame segment buckets (2D: 3 speed tiers; 3D: 1 reused segment buffer per pass)
  // Each segment stores [x0, y0, x1, y1]
  const segSlow = new Float32Array(NUM_STREAM_PARTICLES_2D * 4);
  const segMod = new Float32Array(NUM_STREAM_PARTICLES_2D * 4);
  const segFast = new Float32Array(NUM_STREAM_PARTICLES_2D * 4);
  const seg3d = new Float32Array(MAX_STREAM_PARTICLES * 4);

  function readField() {
    if (overrideField2d) return overrideField2d;
    return typeof getFlowField === "function" ? getFlowField() : null;
  }

  function readField3D() {
    if (overrideField3d) return overrideField3d;
    return typeof getFlowField3D === "function" ? getFlowField3D() : null;
  }

  function getActiveDepthMode(st = flowStore.getState()) {
    if (explicitDepthMode !== null) return explicitDepthMode;
    if (st && st.streamDepthMode !== undefined && st.streamDepthMode !== null) {
      return normalizeDepthMode(st.streamDepthMode);
    }
    return "off";
  }

  function resolveStreamBackend(st = flowStore.getState()) {
    const mode = getActiveDepthMode(st);
    const f3d = readField3D();
    const f2d = readField();
    if (mode !== "off") {
      if (f3d) return { kind: "3d", mode, field3d: f3d };
      if (f2d) return { kind: "2d", mode: "2d", field2d: f2d };
      return { kind: "none", mode: "off" };
    }
    if (st && st.streamlinesEnabled && f2d) {
      return { kind: "2d", mode: "2d", field2d: f2d };
    }
    return { kind: "none", mode: "off" };
  }

  function readWellIndex() {
    return typeof getWellIndex === "function" ? getWellIndex() : null;
  }

  function getContaminantColor(sim, state) {
    const id = String(sim?.contaminant?.id || state?.contaminantId || "nitrate").toLowerCase();
    return CONTAMINANT_HEX[id] || sim?.contaminant?.color || "#a84a28";
  }

  function getViewportBbox() {
    const b = map.getBounds();
    const padLon = (b.getEast() - b.getWest()) * 0.04;
    const padLat = (b.getNorth() - b.getSouth()) * 0.04;
    return [
      b.getWest() - padLon,
      b.getSouth() - padLat,
      b.getEast() + padLon,
      b.getNorth() + padLat,
    ];
  }

  function clearStreamCanvas() {
    if (!streamCtx || !streamCanvas) return;
    streamCtx.save();
    streamCtx.setTransform(1, 0, 0, 1, 0, 0);
    streamCtx.clearRect(0, 0, streamCanvas.width, streamCanvas.height);
    streamCtx.restore();
  }

  function clearPlumeCanvas() {
    if (!plumeCtx || !plumeCanvas) return;
    plumeCtx.save();
    plumeCtx.setTransform(1, 0, 0, 1, 0, 0);
    plumeCtx.clearRect(0, 0, plumeCanvas.width, plumeCanvas.height);
    plumeCtx.restore();
    plumeCanvas.style.visibility = "hidden";
  }

  function seedParticle(i, ff, viewBbox, staggerAge) {
    const s = ff.sampleActiveRandom(streamRng, viewBbox);
    if (!s || !s.active) {
      pAlive[i] = 0;
      pHasPrev[i] = 0;
      return false;
    }
    pLon[i] = s.lon;
    pLat[i] = s.lat;
    const maxLife = 68 + streamRng() * 92; // 68..160 frames (~1.1s..2.7s)
    pMaxAge[i] = maxLife;
    pAge[i] = staggerAge ? streamRng() * maxLife : 0;
    pAlive[i] = 1;
    const pt = map.latLngToContainerPoint([s.lat, s.lon]);
    pPrevX[i] = pt.x;
    pPrevY[i] = pt.y;
    pHasPrev[i] = 1;
    return true;
  }

  function seedParticle3D(i, f3d, levelIdx, viewBbox, staggerAge) {
    const s = f3d.sampleLevelActiveRandom(levelIdx, streamRng, viewBbox);
    if (!s) {
      pAlive[i] = 0;
      pHasPrev[i] = 0;
      return false;
    }
    pLon[i] = s.lon;
    pLat[i] = s.lat;
    const maxLife = levelIdx === 2
      ? 92 + streamRng() * 108
      : 68 + streamRng() * 92;
    pMaxAge[i] = maxLife;
    pAge[i] = staggerAge ? streamRng() * maxLife : 0;
    pAlive[i] = 1;
    const pt = map.latLngToContainerPoint([s.lat, s.lon]);
    pPrevX[i] = pt.x;
    pPrevY[i] = pt.y;
    pHasPrev[i] = 1;
    return true;
  }

  function seedParticleRange3D(startIdx, count, f3d, levelIdx, viewBbox) {
    if (levelIdx >= f3d.nLevels) {
      levelHasViewportCells[levelIdx] = 0;
      for (let i = startIdx; i < startIdx + count; i++) {
        pAlive[i] = 0;
        pHasPrev[i] = 0;
      }
      return;
    }
    const probe = f3d.sampleLevelActiveRandom(levelIdx, streamRng, viewBbox);
    if (!probe) {
      levelHasViewportCells[levelIdx] = 0;
      for (let i = startIdx; i < startIdx + count; i++) {
        pAlive[i] = 0;
        pHasPrev[i] = 0;
      }
      return;
    }
    levelHasViewportCells[levelIdx] = 1;
    pLon[startIdx] = probe.lon;
    pLat[startIdx] = probe.lat;
    const maxLife0 = levelIdx === 2 ? 92 + streamRng() * 108 : 68 + streamRng() * 92;
    pMaxAge[startIdx] = maxLife0;
    pAge[startIdx] = streamRng() * maxLife0;
    pAlive[startIdx] = 1;
    const pt0 = map.latLngToContainerPoint([probe.lat, probe.lon]);
    pPrevX[startIdx] = pt0.x;
    pPrevY[startIdx] = pt0.y;
    pHasPrev[startIdx] = 1;

    for (let i = startIdx + 1; i < startIdx + count; i++) {
      seedParticle3D(i, f3d, levelIdx, viewBbox, true);
    }
  }

  function reseedAllStreamParticles() {
    clearStreamCanvas();
    pAlive.fill(0);
    pHasPrev.fill(0);
    levelHasViewportCells.fill(0);
    if (cssW <= 0 || cssH <= 0) return;

    const backend = resolveStreamBackend();
    if (backend.kind === "none") return;

    const viewBbox = getViewportBbox();

    if (backend.kind === "3d") {
      const f3d = backend.field3d;
      if (backend.mode === "all3") {
        // Partition: [0..599] Deep (2), [600..1199] Mid (1), [1200..1799] Shallow (0)
        const perLvl = NUM_STREAM_PARTICLES_PER_LEVEL_ALL3;
        seedParticleRange3D(0, perLvl, f3d, 2, viewBbox);
        seedParticleRange3D(perLvl, perLvl, f3d, 1, viewBbox);
        seedParticleRange3D(perLvl * 2, perLvl, f3d, 0, viewBbox);
      } else {
        const lvl = LEVEL_INDEX_BY_MODE[backend.mode] ?? 1;
        seedParticleRange3D(0, NUM_STREAM_PARTICLES_SINGLE_3D, f3d, lvl, viewBbox);
      }
      return;
    }

    const ff = backend.field2d;
    // Quick probe: if viewport has zero active cells, don't waste 1500 reservoir scans
    const probe = ff.sampleActiveRandom(streamRng, viewBbox);
    if (!probe || !probe.active) {
      return;
    }
    pLon[0] = probe.lon;
    pLat[0] = probe.lat;
    pMaxAge[0] = 68 + streamRng() * 92;
    pAge[0] = streamRng() * pMaxAge[0];
    pAlive[0] = 1;
    const pt0 = map.latLngToContainerPoint([probe.lat, probe.lon]);
    pPrevX[0] = pt0.x;
    pPrevY[0] = pt0.y;
    pHasPrev[0] = 1;

    for (let i = 1; i < NUM_STREAM_PARTICLES_2D; i++) {
      seedParticle(i, ff, viewBbox, true);
    }
  }

  function syncCanvasLayout() {
    if (!container || !streamCanvas || !plumeCanvas) return;
    const size = map.getSize();
    cssW = Math.max(0, Math.round(size.x));
    cssH = Math.max(0, Math.round(size.y));
    dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);

    const topLeft = map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(container, topLeft);
    container.style.width = `${cssW}px`;
    container.style.height = `${cssH}px`;

    const pixW = Math.max(1, Math.round(cssW * dpr));
    const pixH = Math.max(1, Math.round(cssH * dpr));

    for (const c of [streamCanvas, plumeCanvas]) {
      if (c.width !== pixW || c.height !== pixH) {
        c.width = pixW;
        c.height = pixH;
      }
      c.style.width = `${cssW}px`;
      c.style.height = `${cssH}px`;
    }

    streamCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    plumeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  const QUANTITY_RENDER_PRESETS = {
    small: { numParticles: 160, haloScale: 0.72, alphaScale: 0.72 },
    medium: { numParticles: 360, haloScale: 1.0, alphaScale: 1.0 },
    large: { numParticles: 650, haloScale: 1.3, alphaScale: 1.22 },
  };

  function getQuantityPreset(st) {
    const q = String(st?.sourceQuantity || "medium").toLowerCase();
    return QUANTITY_RENDER_PRESETS[q] || QUANTITY_RENDER_PRESETS.medium;
  }

  function makeSimKey(st) {
    return [
      Number(st.lon).toFixed(6),
      Number(st.lat).toFixed(6),
      st.releaseLevel,
      Number(st.customDepthFt).toFixed(1),
      st.contaminantId,
      String(st.sourceQuantity || "medium").toLowerCase(),
    ].join("|");
  }

  function ensureSimulation(forceRebuild = false) {
    const st = flowStore.getState();
    const ff = readField();
    if (!ff || !st.plumeEnabled) {
      if (!st.plumeEnabled) {
        lastImpacted = emptyImpacted();
        lastFrame = null;
      }
      return null;
    }

    const key = makeSimKey(st);
    if (forceRebuild || !currentSim || currentSimKey !== key || currentSimField !== ff) {
      const qPreset = getQuantityPreset(st);
      currentSim = createPlumeSimulation(ff, {
        lon: st.lon,
        lat: st.lat,
        releaseLevel: st.releaseLevel,
        customDepthFt: st.customDepthFt,
        contaminantId: st.contaminantId,
        numParticles: qPreset.numParticles,
        maxDays: 1825,
        dtDays: 2,
        snapshotStepDays: 15,
        seed: 20260401,
      });
      currentSimKey = key;
      currentSimField = ff;
    }
    return currentSim;
  }

  function drawPlume() {
    if (!plumeCtx || cssW <= 0 || cssH <= 0) return;
    clearPlumeCanvas();

    const st = flowStore.getState();
    if (!st.plumeEnabled || isInteracting) {
      if (!st.plumeEnabled) {
        lastFrame = null;
        lastImpacted = emptyImpacted();
      }
      return;
    }

    const ff = readField();
    if (!ff) return;

    const sim = ensureSimulation(false);
    if (!sim) return;

    plumeCanvas.style.visibility = "visible";
    const ctx = plumeCtx;
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const srcPt = map.latLngToContainerPoint([st.lat, st.lon]);

    const coordDigits = cssW < 480 ? 3 : 4;

    if (!sim.valid) {
      lastFrame = sim.getFrameAtDay(st.timeDays);
      lastImpacted = emptyImpacted();
      // Draw subtle muted crosshair pin so user sees where they clicked outside aquifer
      drawSourcePin(ctx, srcPt.x, srcPt.y, "#6e736f", "Outside aquifer", formatLatLonCompass(st.lat, st.lon, coordDigits));
      ctx.restore();
      notifyPlumeUpdate(sim, lastFrame, lastImpacted);
      return;
    }

    const frame = sim.getFrameAtDay(st.timeDays);
    const wellIndex = readWellIndex();
    const impacted = evaluateImpactedWells(wellIndex, sim, st.timeDays);
    lastFrame = frame;
    lastImpacted = impacted;

    const hex = getContaminantColor(sim, st);
    const [cr, cg, cb] = hexToRgb(hex);
    const haloSprite = getHaloSprite(hex);
    const zoom = map.getZoom();

    const pts = frame.particles;
    const count = frame.count;
    const stride = frame.stride || 5;
    const streamCodes = frame.streamCodes || null;

    // 1. Soft density halo around active saturated particles
    const qPreset = getQuantityPreset(st);
    const haloRadius = clamp((10 + (zoom - 11) * 2.2) * qPreset.haloScale, 7, 28);
    const haloSize = haloRadius * 2;
    for (let i = 0; i < count; i++) {
      const off = i * stride;
      const phase = pts[off + 4];
      if (phase !== 1) continue;
      const mass = pts[off + 3];
      if (mass < 0.02) continue;
      const p = map.latLngToContainerPoint([pts[off + 1], pts[off]]);
      if (p.x < -haloSize || p.x > cssW + haloSize || p.y < -haloSize || p.y > cssH + haloSize) {
        continue;
      }
      ctx.globalAlpha = clamp((0.14 + 0.42 * mass) * qPreset.alphaScale, 0.08, 0.68);
      ctx.drawImage(haloSprite, p.x - haloRadius, p.y - haloRadius, haloSize, haloSize);
    }
    ctx.globalAlpha = 1;

    // 2. Crisp individual particles (vadose = phase 0, saturated = phase 1, discharged = phase 2)
    const dotBaseR = clamp(2.3 + (zoom - 12) * 0.18, 2.2, 3.2);
    for (let i = 0; i < count; i++) {
      const off = i * stride;
      const lon = pts[off];
      const lat = pts[off + 1];
      const mass = pts[off + 3];
      const phase = pts[off + 4];
      if (mass < 0.015 && phase !== 2) continue;

      const p = map.latLngToContainerPoint([lat, lon]);
      if (p.x < -12 || p.x > cssW + 12 || p.y < -12 || p.y > cssH + 12) continue;

      if (phase === 0) {
        // Vadose percolation: warm amber rings/dots descending to water table
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.7, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(158, 107, 36, 0.34)";
        ctx.fill();
        ctx.lineWidth = 1.1;
        ctx.strokeStyle = "rgba(158, 107, 36, 0.88)";
        ctx.stroke();
      } else if (phase === 1) {
        // Saturated plume particle: crisp colored dot scaled by remaining mass
        const alpha = clamp(0.18 + 0.70 * mass, 0.18, 0.88);
        const r = dotBaseR * (0.88 + 0.24 * clamp(mass, 0, 1));
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(3)})`;
        ctx.fill();
        if (mass > 0.25) {
          ctx.lineWidth = 0.55;
          ctx.strokeStyle = `rgba(255, 255, 255, ${(alpha * 0.55).toFixed(3)})`;
          ctx.stroke();
        }
      } else {
        const sc = streamCodes ? streamCodes[i] : 0;
        if (sc > 0) {
          // Stream baseflow discharge (phase === 2 && sc > 0): crisp river-blue hollow ring
          ctx.beginPath();
          ctx.arc(p.x, p.y, 3.1, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255, 255, 255, 0.78)";
          ctx.fill();
          ctx.lineWidth = 1.45;
          ctx.strokeStyle = "rgba(44, 93, 124, 0.90)";
          ctx.stroke();
        } else {
          // Generic domain boundary exit (phase === 2 && sc === 0): subtle hollow diamond
          const d = 3.2;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y - d);
          ctx.lineTo(p.x + d, p.y);
          ctx.lineTo(p.x, p.y + d);
          ctx.lineTo(p.x - d, p.y);
          ctx.closePath();
          ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
          ctx.fill();
          ctx.lineWidth = 1.15;
          ctx.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, 0.68)`;
          ctx.stroke();
        }
      }
    }

    // 3. Highlight rings around impacted drinking-water wells (r = 7 px)
    if (impacted && impacted.wells && impacted.wells.length > 0) {
      for (let i = 0; i < impacted.wells.length; i++) {
        const w = impacted.wells[i];
        const wp = map.latLngToContainerPoint([w.lat, w.lon]);
        if (wp.x < -14 || wp.x > cssW + 14 || wp.y < -14 || wp.y > cssH + 14) continue;

        // Subtle outer paper halo so ring reads crisply against geology fills
        ctx.beginPath();
        ctx.arc(wp.x, wp.y, 7.6, 0, Math.PI * 2);
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
        ctx.stroke();

        // Crisp terracotta ring
        ctx.beginPath();
        ctx.arc(wp.x, wp.y, 7.0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(168, 74, 40, 0.14)";
        ctx.fill();
        ctx.lineWidth = 1.65;
        ctx.strokeStyle = "#a84a28";
        ctx.stroke();
      }
    }

    // 4. Clean crisp source pin at release point with coordinates
    if (srcPt.x >= -60 && srcPt.x <= cssW + 60 && srcPt.y >= -60 && srcPt.y <= cssH + 60) {
      drawSourcePin(ctx, srcPt.x, srcPt.y, hex, "Source", formatLatLonCompass(st.lat, st.lon, coordDigits));
    }

    ctx.restore();
    notifyPlumeUpdate(sim, frame, impacted);
  }

  function drawSourcePin(ctx, x, y, colorHex, label, coordText = "") {
    // Subtle crosshair ticks
    ctx.strokeStyle = "rgba(29, 35, 32, 0.65)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(x - 11, y);
    ctx.lineTo(x - 5.5, y);
    ctx.moveTo(x + 5.5, y);
    ctx.lineTo(x + 11, y);
    ctx.moveTo(x, y - 11);
    ctx.lineTo(x, y - 5.5);
    ctx.moveTo(x, y + 5.5);
    ctx.lineTo(x, y + 11);
    ctx.stroke();

    // Outer white halo
    ctx.beginPath();
    ctx.arc(x, y, 6.2, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = colorHex;
    ctx.stroke();

    // Crisp center dot
    ctx.beginPath();
    ctx.arc(x, y, 2.3, 0, Math.PI * 2);
    ctx.fillStyle = "#1d2320";
    ctx.fill();

    // Compact Tufte label tag (2-line with coordinates, edge-aware flip)
    if (label) {
      const titleFont = '600 10.5px ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      const subFont = '500 9.4px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      ctx.font = titleFont;
      const tw1 = ctx.measureText(label).width;
      let tw2 = 0;
      if (coordText) {
        ctx.font = subFont;
        tw2 = ctx.measureText(coordText).width;
      }
      const padX = 6;
      const boxW = Math.max(tw1, tw2) + padX * 2;
      const boxH = coordText ? 29 : 16;
      let lx = x + 11;
      if (lx + boxW > cssW - 8 && x - 11 - boxW >= 8) {
        lx = x - 11 - boxW;
      }
      lx = clamp(lx, 8, Math.max(8, cssW - boxW - 8));
      const ly = clamp(y - boxH / 2, 8, Math.max(8, cssH - boxH - 8));

      ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
      ctx.strokeStyle = "rgba(29, 35, 32, 0.28)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") {
        ctx.roundRect(lx, ly, boxW, boxH, 3);
      } else {
        ctx.rect(lx, ly, boxW, boxH);
      }
      ctx.fill();
      ctx.stroke();

      ctx.textBaseline = "middle";
      ctx.font = titleFont;
      ctx.fillStyle = "#1d2320";
      if (coordText) {
        ctx.fillText(label, lx + padX, ly + 9.5);
        ctx.font = subFont;
        ctx.fillStyle = "#434a46";
        ctx.fillText(coordText, lx + padX, ly + 21);
      } else {
        ctx.fillText(label, lx + padX, ly + boxH / 2 + 0.5);
      }
    }
  }

  function notifyPlumeUpdate(sim, frame, impacted) {
    if (typeof onPlumeUpdate === "function") {
      onPlumeUpdate({ sim, frame, impacted });
    }
  }

  function advectAndDraw3DLevelPass(
    sCtx,
    f3d,
    levelIdx,
    startIdx,
    count,
    viewBbox,
    proj,
    dtNorm,
    strokeStyle,
    lineWidth
  ) {
    if (!levelHasViewportCells[levelIdx] || levelIdx >= f3d.nLevels) return;

    const { pCx, pCy, lon0, pxPerDegLon, mercFactor, mercY0, invMLon, invMLat, metersPerPx } = proj;
    const padPx = 18;
    const endIdx = startIdx + count;
    let nSeg = 0;

    for (let i = startIdx; i < endIdx; i++) {
      if (!pAlive[i] || pAge[i] >= pMaxAge[i]) {
        seedParticle3D(i, f3d, levelIdx, viewBbox, false);
        continue;
      }

      const lon = pLon[i];
      const lat = pLat[i];

      if (!f3d._sampleLevelFast(levelIdx, lon, lat, sampleBuf3)) {
        seedParticle3D(i, f3d, levelIdx, viewBbox, false);
        continue;
      }

      const vx = sampleBuf3[0];
      const vy = sampleBuf3[1];
      const spCm = sampleBuf3[2];
      if (spCm < 0.5) {
        seedParticle3D(i, f3d, levelIdx, viewBbox, false);
        continue;
      }

      // Sqrt visual speed compression: keeps slow 2 ft/d deep flow gliding smoothly
      // alongside 39 ft/d outwash jets while preserving true velocity direction & relative contrast.
      const invSp = 1.0 / spCm;
      const ux = vx * invSp;
      const uy = vy * invSp;
      const spFt = spCm * CM_TO_FT;
      const visPx = clamp(0.42 * Math.sqrt(Math.max(0.15, spFt)), 0.38, 3.2) * dtNorm;
      const stepM = visPx * metersPerPx;

      // RK2 midpoint advection
      const midLon = lon + ux * (stepM * 0.5) * invMLon;
      const midLat = lat + uy * (stepM * 0.5) * invMLat;

      let ux2 = ux;
      let uy2 = uy;
      let stepM2 = stepM;
      if (f3d._sampleLevelFast(levelIdx, midLon, midLat, midBuf3) && midBuf3[2] >= 0.5) {
        const invSp2 = 1.0 / midBuf3[2];
        ux2 = midBuf3[0] * invSp2;
        uy2 = midBuf3[1] * invSp2;
        const spFt2 = midBuf3[2] * CM_TO_FT;
        stepM2 = clamp(0.42 * Math.sqrt(Math.max(0.15, spFt2)), 0.38, 3.2) * dtNorm * metersPerPx;
      }

      const nextLon = lon + ux2 * stepM2 * invMLon;
      const nextLat = lat + uy2 * stepM2 * invMLat;

      const x1 = pCx + (nextLon - lon0) * pxPerDegLon;
      const mercY1 = Math.log(Math.tan(Math.PI * 0.25 + nextLat * DEG_TO_RAD * 0.5));
      const y1 = pCy - (mercY1 - mercY0) * mercFactor;

      if (x1 < -padPx || x1 > cssW + padPx || y1 < -padPx || y1 > cssH + padPx) {
        seedParticle3D(i, f3d, levelIdx, viewBbox, false);
        continue;
      }

      if (pHasPrev[i]) {
        const x0 = pPrevX[i];
        const y0 = pPrevY[i];
        const segDist = Math.hypot(x1 - x0, y1 - y0);
        if (segDist > 0.10 && segDist < 42) {
          const off = nSeg * 4;
          seg3d[off] = x0;
          seg3d[off + 1] = y0;
          seg3d[off + 2] = x1;
          seg3d[off + 3] = y1;
          nSeg++;
        }
      }

      pLon[i] = nextLon;
      pLat[i] = nextLat;
      pPrevX[i] = x1;
      pPrevY[i] = y1;
      pHasPrev[i] = 1;
      pAge[i] += dtNorm;
    }

    if (nSeg > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nSeg; k++) {
        const off = k * 4;
        sCtx.moveTo(seg3d[off], seg3d[off + 1]);
        sCtx.lineTo(seg3d[off + 2], seg3d[off + 3]);
      }
      sCtx.lineWidth = lineWidth;
      sCtx.strokeStyle = strokeStyle;
      sCtx.stroke();
    }
  }

  function stepStreamlines3D(dtMs, f3d, mode) {
    if (!f3d || !streamCtx || cssW <= 0 || cssH <= 0) return;

    const sCtx = streamCtx;
    sCtx.save();
    sCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Soft trail fade
    sCtx.globalCompositeOperation = "destination-out";
    sCtx.fillStyle = "rgba(0, 0, 0, 0.085)";
    sCtx.fillRect(0, 0, cssW, cssH);
    sCtx.globalCompositeOperation = "source-over";
    sCtx.lineCap = "round";

    const center = map.getCenter();
    const lat0 = center.lat;
    const lon0 = center.lng;
    const zoom = map.getZoom();
    const worldScale = 256 * Math.pow(2, zoom);
    const pxPerDegLon = worldScale / 360;
    const mercFactor = worldScale / (2 * Math.PI);
    const mercY0 = Math.log(Math.tan(Math.PI * 0.25 + lat0 * DEG_TO_RAD * 0.5));
    const pC = map.latLngToContainerPoint(center);
    const mLon = metersPerDegLon(lat0);
    const mLat = metersPerDegLat(lat0);

    const proj = {
      pCx: pC.x,
      pCy: pC.y,
      lon0,
      pxPerDegLon,
      mercFactor,
      mercY0,
      invMLon: 1.0 / mLon,
      invMLat: 1.0 / mLat,
      metersPerPx: mLon / pxPerDegLon,
    };

    const dtNorm = clamp(dtMs / 16.667, 0.5, 2.2);
    const viewBbox = getViewportBbox();
    const toneStyles = STREAM_3D_STROKE_STYLES[basemapTone] || STREAM_3D_STROKE_STYLES.light;

    if (mode === "all3") {
      // 3 batched .stroke() passes in strict painter's order: Deep [2] -> Mid [1] -> Shallow [0]
      const perLvl = NUM_STREAM_PARTICLES_PER_LEVEL_ALL3;
      advectAndDraw3DLevelPass(sCtx, f3d, 2, 0, perLvl, viewBbox, proj, dtNorm, toneStyles.all3[2], 1.35);
      advectAndDraw3DLevelPass(sCtx, f3d, 1, perLvl, perLvl, viewBbox, proj, dtNorm, toneStyles.all3[1], 1.48);
      advectAndDraw3DLevelPass(sCtx, f3d, 0, perLvl * 2, perLvl, viewBbox, proj, dtNorm, toneStyles.all3[0], 1.62);
    } else {
      const lvl = LEVEL_INDEX_BY_MODE[mode] ?? 1;
      advectAndDraw3DLevelPass(
        sCtx,
        f3d,
        lvl,
        0,
        NUM_STREAM_PARTICLES_SINGLE_3D,
        viewBbox,
        proj,
        dtNorm,
        toneStyles.single[lvl],
        1.5
      );
    }

    sCtx.restore();
  }

  function stepStreamlines(dtMs) {
    const backend = resolveStreamBackend();
    if (backend.kind === "none") return;
    if (backend.kind === "3d") {
      stepStreamlines3D(dtMs, backend.field3d, backend.mode);
      return;
    }

    const ff = backend.field2d;
    if (!ff || !streamCtx || cssW <= 0 || cssH <= 0) return;

    const sCtx = streamCtx;
    sCtx.save();
    sCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Earth.nullschool-style soft fade of previous trails
    sCtx.globalCompositeOperation = "destination-out";
    sCtx.fillStyle = "rgba(0, 0, 0, 0.095)";
    sCtx.fillRect(0, 0, cssW, cssH);
    sCtx.globalCompositeOperation = "source-over";

    // Compute exact zero-allocation Mercator screen projection relative to map center
    const center = map.getCenter();
    const lat0 = center.lat;
    const lon0 = center.lng;
    const zoom = map.getZoom();
    const worldScale = 256 * Math.pow(2, zoom);
    const pxPerDegLon = worldScale / 360;
    const mercFactor = worldScale / (2 * Math.PI);
    const mercY0 = Math.log(Math.tan(Math.PI * 0.25 + lat0 * DEG_TO_RAD * 0.5));
    const pC = map.latLngToContainerPoint(center);
    const mLon = metersPerDegLon(lat0);
    const mLat = metersPerDegLat(lat0);
    const invMLon = 1.0 / mLon;
    const invMLat = 1.0 / mLat;
    const metersPerPx = mLon / pxPerDegLon;

    // Frame-rate normalized multiplier (target ~1.35 px/frame at median 12 ft/d)
    const dtNorm = clamp(dtMs / 16.667, 0.5, 2.2);
    const dtSimDays = 0.34 * metersPerPx * dtNorm;
    const maxStepM = 5.2 * metersPerPx; // prevent jagged jumps in ultra-fast cells

    const viewBbox = getViewportBbox();
    const sampleFast = typeof ff._sampleFast === "function" ? ff._sampleFast : null;
    const padPx = 18;

    let nSlow = 0;
    let nMod = 0;
    let nFast = 0;

    for (let i = 0; i < NUM_STREAM_PARTICLES_2D; i++) {
      if (!pAlive[i] || pAge[i] >= pMaxAge[i]) {
        seedParticle(i, ff, viewBbox, false);
        continue;
      }

      const lon = pLon[i];
      const lat = pLat[i];

      let vx;
      let vy;
      if (sampleFast) {
        if (!sampleFast(lon, lat, sampleBuf)) {
          seedParticle(i, ff, viewBbox, false);
          continue;
        }
        vx = sampleBuf[0];
        vy = sampleBuf[1];
      } else {
        const s = ff.sampleAt(lon, lat);
        if (!s || !s.active) {
          seedParticle(i, ff, viewBbox, false);
          continue;
        }
        vx = s.vxMDay;
        vy = s.vyMDay;
      }

      const speedMDay = Math.hypot(vx, vy);
      if (speedMDay < 0.02) {
        seedParticle(i, ff, viewBbox, false);
        continue;
      }

      // RK2 midpoint advection for smooth curved streamlines along Fish Creek / Flat Creek / Hoback
      let stepM = speedMDay * dtSimDays;
      let effDt = dtSimDays;
      if (stepM > maxStepM) {
        effDt = maxStepM / speedMDay;
        stepM = maxStepM;
      }

      const halfDt = effDt * 0.5;
      const midLon = lon + vx * halfDt * invMLon;
      const midLat = lat + vy * halfDt * invMLat;

      let vx2 = vx;
      let vy2 = vy;
      if (sampleFast) {
        if (sampleFast(midLon, midLat, midBuf)) {
          vx2 = midBuf[0];
          vy2 = midBuf[1];
        }
      } else {
        const sm = ff.sampleAt(midLon, midLat);
        if (sm && sm.active) {
          vx2 = sm.vxMDay;
          vy2 = sm.vyMDay;
        }
      }

      const nextLon = lon + vx2 * effDt * invMLon;
      const nextLat = lat + vy2 * effDt * invMLat;

      // Exact zero-allocation Mercator screen projection matching Leaflet latLngToContainerPoint
      const x1 = pC.x + (nextLon - lon0) * pxPerDegLon;
      const mercY1 = Math.log(Math.tan(Math.PI * 0.25 + nextLat * DEG_TO_RAD * 0.5));
      const y1 = pC.y - (mercY1 - mercY0) * mercFactor;

      if (x1 < -padPx || x1 > cssW + padPx || y1 < -padPx || y1 > cssH + padPx) {
        seedParticle(i, ff, viewBbox, false);
        continue;
      }

      if (pHasPrev[i]) {
        const x0 = pPrevX[i];
        const y0 = pPrevY[i];
        const segDist = Math.hypot(x1 - x0, y1 - y0);
        if (segDist > 0.12 && segDist < 42) {
          const speedFtDay = speedMDay * M_TO_FT;
          if (speedFtDay > 25.0) {
            const off = nFast * 4;
            segFast[off] = x0;
            segFast[off + 1] = y0;
            segFast[off + 2] = x1;
            segFast[off + 3] = y1;
            nFast++;
          } else if (speedFtDay > 10.0) {
            const off = nMod * 4;
            segMod[off] = x0;
            segMod[off + 1] = y0;
            segMod[off + 2] = x1;
            segMod[off + 3] = y1;
            nMod++;
          } else {
            const off = nSlow * 4;
            segSlow[off] = x0;
            segSlow[off + 1] = y0;
            segSlow[off + 2] = x1;
            segSlow[off + 3] = y1;
            nSlow++;
          }
        }
      }

      pLon[i] = nextLon;
      pLat[i] = nextLat;
      pPrevX[i] = x1;
      pPrevY[i] = y1;
      pHasPrev[i] = 1;
      pAge[i] += dtNorm;
    }

    sCtx.lineCap = "round";

    // Tier 1: slow glacial till / foothill drift
    if (nSlow > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nSlow; k++) {
        const off = k * 4;
        sCtx.moveTo(segSlow[off], segSlow[off + 1]);
        sCtx.lineTo(segSlow[off + 2], segSlow[off + 3]);
      }
      sCtx.lineWidth = 1.1;
      sCtx.strokeStyle = "rgba(44, 102, 138, 0.44)";
      sCtx.stroke();
    }

    // Tier 2: moderate alluvial flow (10–25 ft/d)
    if (nMod > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nMod; k++) {
        const off = k * 4;
        sCtx.moveTo(segMod[off], segMod[off + 1]);
        sCtx.lineTo(segMod[off + 2], segMod[off + 3]);
      }
      sCtx.lineWidth = 1.38;
      sCtx.strokeStyle = "rgba(36, 93, 128, 0.66)";
      sCtx.stroke();
    }

    // Tier 3: fast coarse-gravel jets (> 25 ft/d)
    if (nFast > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nFast; k++) {
        const off = k * 4;
        sCtx.moveTo(segFast[off], segFast[off + 1]);
        sCtx.lineTo(segFast[off + 2], segFast[off + 3]);
      }
      sCtx.lineWidth = 1.75;
      sCtx.strokeStyle = "rgba(21, 71, 102, 0.84)";
      sCtx.stroke();
    }

    sCtx.restore();
  }

  function shouldAnimate() {
    if (destroyed || !isActive || isInteracting || document.hidden) return false;
    return resolveStreamBackend().kind !== "none";
  }

  function stopLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    lastFrameMs = 0;
  }

  function tick(nowMs) {
    rafId = null;
    if (!shouldAnimate()) return;
    const dtMs = lastFrameMs ? nowMs - lastFrameMs : 16.667;
    lastFrameMs = nowMs;
    stepStreamlines(dtMs);
    rafId = requestAnimationFrame(tick);
  }

  function syncLoop() {
    if (resolveStreamBackend().kind === "none") {
      clearStreamCanvas();
    }
    if (shouldAnimate()) {
      if (rafId === null) {
        lastFrameMs = 0;
        rafId = requestAnimationFrame(tick);
      }
    } else {
      stopLoop();
    }
  }

  // ---- Custom Leaflet Layer inside flowPane ----
  const FlowCanvasLayer = L.Layer.extend({
    onAdd(targetMap) {
      container = L.DomUtil.create("div", "flow-overlay-host");
      container.style.position = "absolute";
      container.style.top = "0";
      container.style.left = "0";
      container.style.pointerEvents = "none";

      streamCanvas = document.createElement("canvas");
      streamCanvas.className = "flow-stream-canvas";
      streamCanvas.style.position = "absolute";
      streamCanvas.style.top = "0";
      streamCanvas.style.left = "0";
      streamCanvas.style.pointerEvents = "none";

      plumeCanvas = document.createElement("canvas");
      plumeCanvas.className = "flow-plume-canvas";
      plumeCanvas.style.position = "absolute";
      plumeCanvas.style.top = "0";
      plumeCanvas.style.left = "0";
      plumeCanvas.style.pointerEvents = "none";

      container.appendChild(streamCanvas);
      container.appendChild(plumeCanvas);
      flowPane.appendChild(container);

      streamCtx = streamCanvas.getContext("2d");
      plumeCtx = plumeCanvas.getContext("2d");

      syncCanvasLayout();

      targetMap.on("movestart zoomstart", handleMoveStart);
      targetMap.on("moveend zoomend viewreset resize", handleMoveEnd);
    },

    onRemove(targetMap) {
      targetMap.off("movestart zoomstart", handleMoveStart);
      targetMap.off("moveend zoomend viewreset resize", handleMoveEnd);
      stopLoop();
      if (container && container.parentNode) {
        container.parentNode.removeChild(container);
      }
      container = null;
      streamCanvas = null;
      plumeCanvas = null;
      streamCtx = null;
      plumeCtx = null;
    },
  });

  function handleMoveStart() {
    isInteracting = true;
    stopLoop();
    clearStreamCanvas();
    clearPlumeCanvas();
  }

  function handleMoveEnd() {
    isInteracting = false;
    syncCanvasLayout();
    if (resolveStreamBackend().kind !== "none") {
      reseedAllStreamParticles();
    } else {
      clearStreamCanvas();
    }
    drawPlume();
    syncLoop();
  }

  function handleVisibilityChange() {
    if (document.hidden) {
      stopLoop();
    } else {
      syncLoop();
    }
  }

  const layer = new FlowCanvasLayer();
  layer.addTo(map);
  document.addEventListener("visibilitychange", handleVisibilityChange);
  if (resolveStreamBackend().kind !== "none") {
    reseedAllStreamParticles();
    syncLoop();
  }

  const unsubscribe = flowStore.subscribe((next, prev, changedKeys) => {
    if (destroyed) return;

    const streamToggled = changedKeys.includes("streamlinesEnabled");
    const depthModeChanged = changedKeys.includes("streamDepthMode");
    const plumeToggled = changedKeys.includes("plumeEnabled");
    const simParamsChanged =
      changedKeys.includes("lon") ||
      changedKeys.includes("lat") ||
      changedKeys.includes("releaseLevel") ||
      changedKeys.includes("customDepthFt") ||
      changedKeys.includes("contaminantId");
    const timeChanged = changedKeys.includes("timeDays");

    if (depthModeChanged) {
      explicitDepthMode = next.streamDepthMode !== undefined && next.streamDepthMode !== null
        ? normalizeDepthMode(next.streamDepthMode)
        : null;
    }

    if (streamToggled || depthModeChanged) {
      if (resolveStreamBackend(next).kind !== "none") {
        syncCanvasLayout();
        reseedAllStreamParticles();
      } else {
        clearStreamCanvas();
      }
      syncLoop();
    }

    if (plumeToggled || simParamsChanged || timeChanged) {
      if (next.plumeEnabled) {
        if (simParamsChanged || plumeToggled) {
          ensureSimulation(false);
        }
        drawPlume();
      } else {
        clearPlumeCanvas();
        lastFrame = null;
        lastImpacted = emptyImpacted();
        notifyPlumeUpdate(null, null, lastImpacted);
      }
    }
  });

  function setFlowField(field2d) {
    overrideField2d = field2d || null;
    refreshPlume(true);
  }

  function setFlowField3D(field3d) {
    overrideField3d = field3d || null;
    syncCanvasLayout();
    if (resolveStreamBackend().kind !== "none") {
      reseedAllStreamParticles();
    } else {
      clearStreamCanvas();
    }
    syncLoop();
  }

  function setStreamDepthMode(mode) {
    const nextMode = normalizeDepthMode(mode);
    if (explicitDepthMode === nextMode) return nextMode;
    explicitDepthMode = nextMode;
    syncCanvasLayout();
    if (resolveStreamBackend().kind !== "none") {
      reseedAllStreamParticles();
    } else {
      clearStreamCanvas();
    }
    syncLoop();
    return nextMode;
  }

  function getStreamDepthMode() {
    return getActiveDepthMode();
  }

  function setBasemapTone(tone) {
    const nextTone = normalizeBasemapTone(tone);
    if (nextTone === basemapTone) return basemapTone;
    basemapTone = nextTone;
    clearStreamCanvas();
    return basemapTone;
  }

  function setActive(active) {
    isActive = Boolean(active);
    if (!isActive) {
      stopLoop();
      return;
    }
    syncCanvasLayout();
    const st = flowStore.getState();
    if (resolveStreamBackend(st).kind !== "none") {
      reseedAllStreamParticles();
    }
    if (st.plumeEnabled && readField()) {
      drawPlume();
    }
    syncLoop();
  }

  function refreshPlume(forceRebuild = false) {
    syncCanvasLayout();
    const st = flowStore.getState();
    if (resolveStreamBackend(st).kind !== "none") {
      reseedAllStreamParticles();
    }
    if (st.plumeEnabled && readField()) {
      ensureSimulation(forceRebuild);
      drawPlume();
    } else {
      clearPlumeCanvas();
    }
    syncLoop();
  }

  function getCurrentSimulation() {
    return currentSim;
  }

  function getImpactedSummary() {
    return lastImpacted;
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    stopLoop();
    unsubscribe();
    document.removeEventListener("visibilitychange", handleVisibilityChange);
    if (map.hasLayer(layer)) {
      map.removeLayer(layer);
    }
  }

  return {
    setActive,
    setFlowField,
    setFlowField3D,
    setStreamDepthMode,
    getStreamDepthMode,
    setBasemapTone,
    refreshPlume,
    getCurrentSimulation,
    getImpactedSummary,
    destroy,
    _onWellClick: onWellClick || null,
  };
}
