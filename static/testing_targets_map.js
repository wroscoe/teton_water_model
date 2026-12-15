// Interactive Priority Well Testing Map (#testing-targets)
// Shows where new certified private well tests reduce ensemble groundwater uncertainty most
// across West Bank PFAS, PFAS Plume Edge, Nitrate (NO3-N), and Water Table / Flow.
// Strictly zero PII: 1 km UTM cells, anonymized corridors, well counts, and public permit IDs only.

import { appUrl, esc, fmtNum } from "./shared.js";
import {
  addValleyTownLabelsLayer,
  createBasemapTileLayers,
  createStandardPanes,
} from "./map_layers.js";
import { bindDocsSubnav, renderDocsSubnavHtml } from "./docs_subnav.js";

export const TT_DEFAULT_CAMERA = Object.freeze({ lat: 43.495, lon: -110.785, z: 11 });

export const TT_CATEGORY_ORDER = Object.freeze([
  "all",
  "west_bank_pfas",
  "pfas",
  "nitrate",
  "head_flow",
]);

export const TT_CATEGORY_META = Object.freeze({
  all: Object.freeze({
    id: "all",
    label: "All Combined",
    shortLabel: "All",
    color: "#2c5d7c",
    stroke: "#1d2320",
    overlayKey: "all",
    contams: ["pfas", "nitrate"],
    explainer:
      "Showing all 70 ranked 1 km priority corridors across West Bank PFAS sentinels, PFAS plume edge, valley nitrate, and water-table / flow uncertainty. Click any square or corridor below to inspect why testing there matters.",
    legendTitle: "Combined Uncertainty Surfaces",
    legendScale: "Blue/terracotta: PFAS P(>=4 ppt) · Amber/terracotta: Nitrate P(>=2 mg/L)",
  }),
  west_bank_pfas: Object.freeze({
    id: "west_bank_pfas",
    label: "West Bank PFAS",
    shortLabel: "WB PFAS",
    color: "#a84a28",
    stroke: "#6f2513",
    overlayKey: "pfas",
    contams: ["pfas"],
    explainer:
      "Top 10 sentinel corridors where a single certified PFAS test explains the largest share of ensemble variance on whether airport PFAS crosses under the Snake River into West Bank domestic wells.",
    legendTitle: "2026 PFAS P(>= 4 ppt EPA MCL)",
    legendScale: "5% (soft blue) → 50% (river blue) → 90%+ (terracotta)",
  }),
  pfas: Object.freeze({
    id: "pfas",
    label: "PFAS Plume Edge",
    shortLabel: "PFAS Edge",
    color: "#2c5d7c",
    stroke: "#18394f",
    overlayKey: "pfas",
    contams: ["pfas"],
    explainer:
      "Top 20 corridors along the uncertain 2026 EPA 4 ppt plume margin ranked by binary decision entropy H(P >= 4 ppt) weighted by domestic well density within 1 km.",
    legendTitle: "2026 PFAS P(>= 4 ppt EPA MCL)",
    legendScale: "5% (soft blue) → 50% (river blue) → 90%+ (terracotta)",
  }),
  nitrate: Object.freeze({
    id: "nitrate",
    label: "Nitrate (NO₃-N)",
    shortLabel: "Nitrate",
    color: "#9e6b24",
    stroke: "#684412",
    overlayKey: "nitrate",
    contams: ["nitrate"],
    explainer:
      "Top 20 corridors across Fish Creek, South Park, and Hoback Junction where a private well nitrate test best resolves whether shallow groundwater exceeds 2 mg/L elevated or 10 mg/L EPA MCL.",
    legendTitle: "2026 Nitrate P(>= 2 & >= 10 mg/L)",
    legendScale: "5% P>=2 (soft amber) → High P>=2 (amber) → P>=10 MCL (terracotta)",
  }),
  head_flow: Object.freeze({
    id: "head_flow",
    label: "Water Table / Flow",
    shortLabel: "Water Table",
    color: "#4a6b53",
    stroke: "#2d4534",
    overlayKey: "head_flow",
    contams: ["pfas", "nitrate"],
    explainer:
      "Top 20 corridors where measuring static depth to water tightens the widest ensemble water-table spreads (p10–p90) and constrains Layer 2 groundwater flow direction.",
    legendTitle: "Valley Head & Flow Uncertainty",
    legendScale: "5–15 ft / 15° SD (moss) → 20 ft / 30° SD (amber) → 35+ ft / 50° SD (terracotta)",
  }),
});

const CATEGORY_PRIORITY = Object.freeze({
  west_bank_pfas: 0,
  pfas: 1,
  nitrate: 2,
  head_flow: 3,
});

function fmtNumFixed(val, decimals = 1) {
  const n = Number(val);
  return Number.isFinite(n) ? n.toFixed(decimals) : "—";
}

function fmtPctProb(val, decimals = 0) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  const pct = n <= 1.0 && n >= 0 ? n * 100 : n;
  return `${pct.toFixed(decimals)}%`;
}

/**
 * Pure helper: filter and deterministically sort targets for the active category.
 */
export function filterTargets(targets, category = "all") {
  if (!Array.isArray(targets)) return [];
  const cat = TT_CATEGORY_ORDER.includes(category) ? category : "all";
  const list = cat === "all" ? targets.slice() : targets.filter((t) => t?.category === cat);
  return list.sort((a, b) => {
    const pa = CATEGORY_PRIORITY[a?.category] ?? 9;
    const pb = CATEGORY_PRIORITY[b?.category] ?? 9;
    if (pa !== pb) return pa - pb;
    return (Number(a?.rank) || 999) - (Number(b?.rank) || 999);
  });
}

/**
 * Pure helper: concise tabular primary metric label for a target cell.
 */
export function formatTargetPrimaryMetric(target) {
  if (!target || typeof target !== "object") return "—";
  const m = target.metrics || {};
  if (target.category === "west_bank_pfas") {
    return `WB VOI ${fmtNumFixed(m.west_bank_voi_pct, 1)}%`;
  }
  if (target.category === "pfas") {
    return `P(>=4 ppt) ${fmtPctProb(m.p_ge_4ppt, 0)}`;
  }
  if (target.category === "nitrate") {
    return `P(>=2 mg/L) ${fmtPctProb(m.p_ge_2mgl, 0)}`;
  }
  if (target.category === "head_flow") {
    return `WT Spread ${fmtNumFixed(m.h_p10_p90_spread_ft, 1)} ft`;
  }
  return "—";
}

/**
 * Pure helper: concise tabular secondary metric label for a target cell.
 */
export function formatTargetSecondaryMetric(target) {
  if (!target || typeof target !== "object") return "—";
  const m = target.metrics || {};
  if (target.category === "west_bank_pfas") {
    return `P(>=4) ${fmtPctProb(m.p_ge_4ppt, 0)} · p50 ${fmtNumFixed(m.p50_ppt, 1)} ppt`;
  }
  if (target.category === "pfas") {
    return `p50 ${fmtNumFixed(m.p50_ppt, 1)} / p90 ${fmtNumFixed(m.p90_ppt, 1)} ppt`;
  }
  if (target.category === "nitrate") {
    return `p50 ${fmtNumFixed(m.p50_mgl, 1)} / p90 ${fmtNumFixed(m.p90_mgl, 1)} mg/L`;
  }
  if (target.category === "head_flow") {
    const corrMax = Math.max(Math.abs(Number(m.plume_corr_pfas) || 0), Math.abs(Number(m.plume_corr_no3) || 0));
    return `Dir SD ${fmtNumFixed(m.az_circ_std_deg, 1)}° · |r| ${corrMax.toFixed(2)}`;
  }
  return "—";
}

/**
 * Pure helper: summarize visible targets and per-category counts from testing_targets_map.json.
 */
export function buildTestingTargetsSummary(doc, activeCategory = "all") {
  const all = Array.isArray(doc?.targets) ? doc.targets : [];
  const counts = { all: all.length, west_bank_pfas: 0, pfas: 0, nitrate: 0, head_flow: 0 };
  const uniqueCells = new Set();
  for (const t of all) {
    if (t?.category && counts[t.category] !== undefined) counts[t.category] += 1;
    if (t?.cell_id) uniqueCells.add(t.cell_id);
  }
  const visible = filterTargets(all, activeCategory);
  const visCells = new Map();
  for (const t of visible) {
    if (t?.cell_id && !visCells.has(t.cell_id)) {
      visCells.set(t.cell_id, Number(t.n_dom_wells_1km) || 0);
    }
  }
  let totalUniqueWells = 0;
  for (const w of visCells.values()) totalUniqueWells += w;

  return {
    activeCategory: TT_CATEGORY_ORDER.includes(activeCategory) ? activeCategory : "all",
    counts,
    totalUniqueCells: uniqueCells.size,
    visibleCount: visible.length,
    visibleUniqueCells: visCells.size,
    visibleWellsSum: totalUniqueWells,
    topTarget: visible[0] || null,
  };
}

function copyTextToClipboard(text) {
  if (typeof navigator !== "undefined" && navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(text).then(
      () => true,
      () => false
    );
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return Promise.resolve(Boolean(ok));
  } catch {
    return Promise.resolve(false);
  }
}

const COPY_ICON_SVG = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5.5" y="5.5" width="8" height="8" rx="1.2"/><path d="M10.5 5.5V3.7A1.2 1.2 0 0 0 9.3 2.5H3.7A1.2 1.2 0 0 0 2.5 3.7v5.6a1.2 1.2 0 0 0 1.2 1.2h1.8"/></svg>`;
const CHECK_ICON_SVG = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.2 8.4l3.1 3.1 6.5-6.8"/></svg>`;

export function createTestingTargetsView(
  rootEl,
  {
    onOpenExplorerAt = null,
    onOpenWellTesting = null,
    onOpenSubmitWell = null,
    onNavigateHome = null,
    onNavigateView = null,
    onStateChange = null,
  } = {}
) {
  let initialized = false;
  let active = false;
  let loading = false;
  let dataLoaded = false;

  let map = null;
  let targetsRenderer = null;
  let wellsRenderer = null;
  let cleanupPointerGuards = null;
  let basemapGroup = null;
  let overlayGroup = null;
  let squaresGroup = null;
  let labelsGroup = null;
  let wellsGroup = null;
  let cleanupSubnav = null;

  let doc = null;
  let wellsCache = null;

  const targetByUid = new Map();
  const polyByUid = new Map();

  const state = {
    cat: "all",
    ov: true,
    wells: false,
    bm: "light",
    center: { lat: TT_DEFAULT_CAMERA.lat, lon: TT_DEFAULT_CAMERA.lon },
    zoom: TT_DEFAULT_CAMERA.z,
    sel: null,
  };

  let pendingHydrate = null;
  let suppressNotify = false;

  function emitStateChange() {
    if (suppressNotify || typeof onStateChange !== "function") return;
    onStateChange(getState());
  }

  function getState() {
    if (map) {
      const c = map.getCenter();
      state.center = { lat: Number(c.lat.toFixed(4)), lon: Number(c.lng.toFixed(4)) };
      state.zoom = Number(map.getZoom().toFixed(2));
    }
    return {
      cat: state.cat,
      ov: state.ov,
      wells: state.wells,
      bm: state.bm,
      center: { ...state.center },
      zoom: state.zoom,
      sel: state.sel,
    };
  }

  function buildShell() {
    if (!rootEl) return;
    rootEl.innerHTML = `
      <div class="tt-layout">
        <div id="tt-drawer-backdrop" class="drawer-backdrop is-hidden" aria-hidden="true"></div>
        <aside id="tt-rail" class="tt-rail" aria-label="Priority well testing controls">
          <div class="ww-rail-mobile-head mobile-only">
            <span class="ww-rail-mobile-title">Priority Testing Targets</span>
            <button type="button" id="tt-btn-close-rail" class="btn-text">Close</button>
          </div>

          <header class="ww-header">
            <p class="ww-kicker">VALUE OF INFORMATION · 64-MEMBER ENSEMBLE</p>
            <h2 class="ww-title">Priority Well Testing Map</h2>
            <p class="ww-lead">
              70 ranked 1 km corridors where a single certified private well test reduces groundwater model
              uncertainty the most—grouped by contaminant, strictly zero PII.
            </p>
            <div class="ww-header-actions">
              <button type="button" id="tt-btn-home" class="btn-link">← Home</button>
              <button type="button" id="tt-btn-model-testing" class="btn-link">← How We Test</button>
            </div>
            <div id="tt-subnav-host" class="ww-subnav-host"></div>
          </header>

          <section class="ww-section" aria-labelledby="tt-cat-heading">
            <h3 id="tt-cat-heading" class="ww-heading">Contaminant / Goal Filter</h3>
            <div id="tt-cat-pills" class="tt-cat-pills" role="tablist" aria-label="Filter priority targets by contaminant"></div>
            <p id="tt-cat-explainer" class="micro-note tt-cat-explainer"></p>
          </section>

          <section id="tt-inspector-slot" class="ww-section tt-inspector-slot is-hidden" aria-live="polite" aria-label="Selected target corridor details"></section>

          <section class="ww-section" aria-labelledby="tt-list-heading">
            <div class="ww-section-head">
              <h3 id="tt-list-heading" class="ww-heading">Ranked Corridors</h3>
              <span id="tt-list-count" class="micro-note num"></span>
            </div>
            <div id="tt-list" class="tt-list" role="list" aria-label="Ranked priority well testing corridors">
              <p class="micro-note">Loading ranked corridors…</p>
            </div>
          </section>

          <section class="ww-section" aria-labelledby="tt-overlays-heading">
            <h3 id="tt-overlays-heading" class="ww-heading">Overlays &amp; Basemap</h3>
            <div class="ww-overlay-list" role="group" aria-label="Map overlays">
              <label class="layer-row">
                <input type="checkbox" id="tt-ov-surface" checked>
                <span class="plume-swatch" style="background:#2c5d7c;" aria-hidden="true"></span>
                <span class="layer-label">Ensemble Uncertainty Surface</span>
                <span class="layer-count num">M8a</span>
              </label>
              <label class="layer-row">
                <input type="checkbox" id="tt-ov-wells">
                <span class="swatch swatch-dot" style="background:#4f6b7d;border:1px solid #ffffff;" aria-hidden="true"></span>
                <span class="layer-label">WSEO Domestic Wells</span>
                <span class="layer-count num" id="tt-count-wells">5,847</span>
              </label>
            </div>

            <div class="ww-field">
              <span class="subcontrol-label">Basemap</span>
              <div id="tt-basemap-bar" class="segmented ww-seg-4" role="group" aria-label="Basemap style">
                <button type="button" class="segmented-btn is-active" data-tt-bm="light" aria-pressed="true">Light</button>
                <button type="button" class="segmented-btn" data-tt-bm="usgs" aria-pressed="false">USGS</button>
                <button type="button" class="segmented-btn" data-tt-bm="terrain" aria-pressed="false">Terrain</button>
                <button type="button" class="segmented-btn" data-tt-bm="satellite" aria-pressed="false">Satellite</button>
              </div>
            </div>
          </section>

          <footer class="ww-sources">
            <h3 class="ww-heading">Privacy &amp; Provenance</h3>
            <p id="tt-privacy-note" class="micro-note">
              Strict zero-PII: 1 km UTM cells, street-number-stripped road corridors, domestic well counts, and public WSEO permit IDs only.
            </p>
          </footer>
        </aside>

        <div class="tt-map-stage">
          <div id="tt-map" class="tt-map" aria-label="Interactive priority well testing targets map"></div>
          <button type="button" id="tt-mobile-filter-btn" class="ww-mobile-filter-btn mobile-only" aria-expanded="false" aria-controls="tt-rail">
            Priority Corridors &amp; Filters
          </button>
          <div id="tt-map-status" class="ww-map-status num" role="status" aria-live="polite">
            Loading 70 priority testing corridors…
          </div>
          <div id="tt-legend" class="tt-legend" aria-label="Map legend"></div>
        </div>
      </div>
    `;

    const subHost = rootEl.querySelector("#tt-subnav-host");
    if (subHost) {
      subHost.innerHTML = renderDocsSubnavHtml("testing-targets");
      cleanupSubnav = bindDocsSubnav(subHost, (viewKey) => {
        if (typeof onNavigateView === "function") onNavigateView(viewKey);
      });
    }

    bindShellEvents();
  }

  function setMobileDrawerOpen(isOpen) {
    const rail = rootEl?.querySelector("#tt-rail");
    const backdrop = rootEl?.querySelector("#tt-drawer-backdrop");
    const btn = rootEl?.querySelector("#tt-mobile-filter-btn");
    if (!rail) return;
    rail.classList.toggle("is-open", isOpen);
    backdrop?.classList.toggle("is-hidden", !isOpen);
    btn?.setAttribute("aria-expanded", String(isOpen));
  }

  function bindShellEvents() {
    rootEl.querySelector("#tt-btn-home")?.addEventListener("click", () => {
      if (typeof onNavigateHome === "function") onNavigateHome();
      else window.location.hash = "#home";
    });
    rootEl.querySelector("#tt-btn-model-testing")?.addEventListener("click", () => {
      if (typeof onNavigateView === "function") onNavigateView("model-testing");
      else window.location.hash = "#model-testing";
    });

    rootEl.querySelector("#tt-mobile-filter-btn")?.addEventListener("click", () => {
      const rail = rootEl.querySelector("#tt-rail");
      setMobileDrawerOpen(!rail?.classList.contains("is-open"));
    });
    rootEl.querySelector("#tt-btn-close-rail")?.addEventListener("click", () => setMobileDrawerOpen(false));
    rootEl.querySelector("#tt-drawer-backdrop")?.addEventListener("click", () => setMobileDrawerOpen(false));

    rootEl.querySelector("#tt-cat-pills")?.addEventListener("click", (ev) => {
      const btn = ev.target?.closest?.("button[data-tt-cat]");
      if (!btn) return;
      const nextCat = btn.getAttribute("data-tt-cat");
      if (!nextCat || !TT_CATEGORY_ORDER.includes(nextCat) || nextCat === state.cat) return;
      state.cat = nextCat;
      // Keep selection if still visible; otherwise clear so user sees fresh category overview
      if (state.sel && nextCat !== "all") {
        const cur = targetByUid.get(state.sel);
        if (!cur || cur.category !== nextCat) state.sel = null;
      }
      renderCategoryControls();
      renderRankedList();
      renderInspector();
      refreshMapOverlays();
      refreshMapTargets();
      renderLegend();
      emitStateChange();
    });

    rootEl.querySelector("#tt-list")?.addEventListener("click", (ev) => {
      const btn = ev.target?.closest?.("button[data-tt-uid]");
      if (!btn) return;
      const uid = btn.getAttribute("data-tt-uid");
      if (!uid) return;
      selectTarget(uid, { fly: true });
      setMobileDrawerOpen(false);
    });

    rootEl.querySelector("#tt-ov-surface")?.addEventListener("change", (ev) => {
      state.ov = Boolean(ev.target.checked);
      refreshMapOverlays();
      renderLegend();
      emitStateChange();
    });

    rootEl.querySelector("#tt-ov-wells")?.addEventListener("change", (ev) => {
      state.wells = Boolean(ev.target.checked);
      refreshWellsLayer();
      emitStateChange();
    });

    rootEl.querySelector("#tt-basemap-bar")?.addEventListener("click", (ev) => {
      const btn = ev.target?.closest?.("button[data-tt-bm]");
      if (!btn) return;
      const bm = btn.getAttribute("data-tt-bm");
      if (!bm || bm === state.bm) return;
      setBasemap(bm);
      emitStateChange();
    });

    rootEl.querySelector("#tt-inspector-slot")?.addEventListener("click", async (ev) => {
      const closeBtn = ev.target?.closest?.("#tt-btn-close-inspector");
      if (closeBtn) {
        state.sel = null;
        renderInspector();
        syncListSelection();
        refreshTargetStyles();
        emitStateChange();
        return;
      }

      const copyBtn = ev.target?.closest?.("#tt-btn-copy-coords");
      if (copyBtn) {
        const coordText = copyBtn.getAttribute("data-coords") || "";
        if (!coordText) return;
        const ok = await copyTextToClipboard(coordText);
        if (ok) {
          copyBtn.innerHTML = CHECK_ICON_SVG;
          copyBtn.classList.add("is-copied");
          window.setTimeout(() => {
            if (copyBtn.isConnected) {
              copyBtn.innerHTML = COPY_ICON_SVG;
              copyBtn.classList.remove("is-copied");
            }
          }, 1400);
        }
        return;
      }

      const crossBtn = ev.target?.closest?.("button[data-tt-switch-uid]");
      if (crossBtn) {
        const uid = crossBtn.getAttribute("data-tt-switch-uid");
        const target = uid ? targetByUid.get(uid) : null;
        if (target) {
          if (state.cat !== "all" && state.cat !== target.category) {
            state.cat = target.category;
            renderCategoryControls();
            refreshMapOverlays();
          }
          selectTarget(uid, { fly: false });
          renderRankedList();
          renderLegend();
        }
        return;
      }

      const testBtn = ev.target?.closest?.("a[data-tt-well-testing]");
      if (testBtn && typeof onOpenWellTesting === "function") {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
        ev.preventDefault();
        const t = state.sel ? targetByUid.get(state.sel) : null;
        onOpenWellTesting(
          t
            ? { entity: "residential", src: "well", lat: t.lat, lon: t.lon, label: t.road_corridor }
            : {}
        );
        return;
      }

      const submitBtn = ev.target?.closest?.("button[data-tt-submit-well]");
      if (submitBtn) {
        if (typeof onOpenSubmitWell === "function") onOpenSubmitWell();
        else if (typeof onNavigateHome === "function") onNavigateHome();
        else window.location.hash = "#home";
        return;
      }

      const expBtn = ev.target?.closest?.("button[data-tt-open-explorer]");
      if (expBtn) {
        const t = state.sel ? targetByUid.get(state.sel) : null;
        const meta = TT_CATEGORY_META[t?.category || state.cat] || TT_CATEGORY_META.all;
        if (typeof onOpenExplorerAt === "function" && t) {
          onOpenExplorerAt({
            lat: t.lat,
            lon: t.lon,
            zoom: 13,
            contaminants: meta.contams || ["pfas", "nitrate"],
          });
        } else if (t) {
          window.location.hash = `#explore?c=${t.lat.toFixed(4)},${t.lon.toFixed(4)}&z=13&contams=${(meta.contams || ["pfas"]).join(",")}`;
        }
      }
    });
  }

  function initMap() {
    if (map || typeof window === "undefined" || !window.L) return;
    const L = window.L;
    const mapEl = rootEl.querySelector("#tt-map");
    if (!mapEl) return;

    map = L.map(mapEl, {
      preferCanvas: true,
      center: [state.center.lat, state.center.lon],
      zoom: state.zoom,
      minZoom: 9,
      maxZoom: 17,
      zoomControl: true,
    });

    createStandardPanes(map);
    const targetsPane = map.createPane("targetsPane");
    targetsPane.style.zIndex = "435";
    const labelsPane = map.createPane("targetLabelsPane");
    labelsPane.style.zIndex = "455";
    labelsPane.style.pointerEvents = "none";

    const PassThroughCanvas = L.Canvas.extend({
      _initContainer() {
        const c = (this._container = document.createElement("canvas"));
        c.style.pointerEvents = "none";
        this._ctx = c.getContext("2d");
      },
    });
    targetsRenderer = new PassThroughCanvas({ pane: "targetsPane", padding: 0.4, tolerance: 4 });
    wellsRenderer = new PassThroughCanvas({ pane: "wellsPane", padding: 0.4, tolerance: 3 });

    function findTopHitLayer(layerPoint) {
      if (!targetsRenderer?._map || !targetsRenderer._drawFirst) return null;
      let hit = null;
      for (let o = targetsRenderer._drawFirst; o; o = o.next) {
        const lyr = o.layer;
        if (lyr?.options?.interactive && lyr._containsPoint && lyr._containsPoint(layerPoint)) {
          hit = lyr;
        }
      }
      return hit;
    }

    function restorePointerCursor() {
      document.body.classList.remove("leaflet-dragging");
      document.querySelectorAll(".leaflet-drag-target").forEach((el) => {
        el.classList.remove("leaflet-drag-target");
      });
      if (mapEl) mapEl.style.cursor = "";
    }

    let hoverThrottle = null;
    let lastMouseClient = null;
    function updateHoverFromClient(clientX, clientY) {
      if (!map || !mapEl || map.dragging?.moving() || map._animatingZoom) {
        mapEl?.classList.remove("tt-poly-hit");
        return;
      }
      const rect = mapEl.getBoundingClientRect();
      if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) {
        mapEl.classList.remove("tt-poly-hit");
        return;
      }
      const cp = L.point(clientX - rect.left, clientY - rect.top);
      const lp = map.containerPointToLayerPoint(cp);
      mapEl.classList.toggle("tt-poly-hit", Boolean(lp && findTopHitLayer(lp)));
    }

    map.on("mousemove", (e) => {
      const orig = e.originalEvent;
      if (orig && Number.isFinite(orig.clientX) && Number.isFinite(orig.clientY)) {
        lastMouseClient = { x: orig.clientX, y: orig.clientY };
      }
      if (map.dragging?.moving() || map._animatingZoom || orig?.target?.closest?.(".leaflet-control")) {
        mapEl.classList.remove("tt-poly-hit");
        return;
      }
      if (hoverThrottle) return;
      hoverThrottle = setTimeout(() => {
        hoverThrottle = null;
      }, 32);
      const lp = orig ? map.mouseEventToLayerPoint(orig) : e.layerPoint;
      mapEl.classList.toggle("tt-poly-hit", Boolean(lp && findTopHitLayer(lp)));
    });

    map.on("click", (e) => {
      const orig = e.originalEvent;
      if (orig?.target?.closest?.(".leaflet-control")) return;
      const lp = orig ? map.mouseEventToLayerPoint(orig) : e.layerPoint;
      const hit = lp ? findTopHitLayer(lp) : null;
      if (hit && hit._ttUid) {
        selectTarget(hit._ttUid, { fly: false });
      }
    });

    map.on("dragstart movestart zoomstart mouseout", () => {
      mapEl.classList.remove("tt-poly-hit");
    });
    map.on("dragend", () => {
      restorePointerCursor();
      if (lastMouseClient) {
        requestAnimationFrame(() => updateHoverFromClient(lastMouseClient.x, lastMouseClient.y));
      }
    });

    const onWinRelease = () => {
      if (!active) return;
      if (!map?.dragging?.moving()) restorePointerCursor();
      else requestAnimationFrame(restorePointerCursor);
    };
    window.addEventListener("mouseup", onWinRelease, { passive: true });
    window.addEventListener("pointerup", onWinRelease, { passive: true });
    window.addEventListener("pointercancel", onWinRelease, { passive: true });
    window.addEventListener("blur", onWinRelease, { passive: true });
    cleanupPointerGuards = () => {
      if (hoverThrottle) {
        clearTimeout(hoverThrottle);
        hoverThrottle = null;
      }
      window.removeEventListener("mouseup", onWinRelease);
      window.removeEventListener("pointerup", onWinRelease);
      window.removeEventListener("pointercancel", onWinRelease);
      window.removeEventListener("blur", onWinRelease);
      restorePointerCursor();
    };

    basemapGroup = L.layerGroup().addTo(map);
    setBasemap(state.bm);

    overlayGroup = L.layerGroup().addTo(map);
    wellsGroup = L.layerGroup().addTo(map);
    squaresGroup = L.layerGroup().addTo(map);
    labelsGroup = L.layerGroup().addTo(map);

    addValleyTownLabelsLayer(L, map);

    map.on("zoomend", () => emitStateChange());
    map.on("moveend", () => {
      restorePointerCursor();
      emitStateChange();
    });
  }

  function setBasemap(key) {
    state.bm = ["light", "usgs", "terrain", "satellite"].includes(key) ? key : "light";
    if (map && basemapGroup && window.L) {
      basemapGroup.clearLayers();
      for (const lyr of createBasemapTileLayers(window.L, state.bm)) {
        basemapGroup.addLayer(lyr);
      }
    }
    rootEl?.querySelectorAll("button[data-tt-bm]").forEach((btn) => {
      const isAct = btn.getAttribute("data-tt-bm") === state.bm;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-pressed", String(isAct));
    });
  }

  function setMapStatus(msg) {
    const el = rootEl?.querySelector("#tt-map-status");
    if (el) el.textContent = msg;
  }

  function renderCategoryControls() {
    const host = rootEl?.querySelector("#tt-cat-pills");
    const exp = rootEl?.querySelector("#tt-cat-explainer");
    const sum = buildTestingTargetsSummary(doc, state.cat);
    if (host) {
      host.innerHTML = TT_CATEGORY_ORDER.map((cid) => {
        const meta = TT_CATEGORY_META[cid];
        const isAct = cid === state.cat;
        const cnt = sum.counts[cid] ?? 0;
        return `
          <button
            type="button"
            class="tt-cat-pill${isAct ? " is-active" : ""}"
            role="tab"
            aria-selected="${String(isAct)}"
            data-tt-cat="${esc(cid)}"
            style="--tt-pill-color:${esc(meta.color)};"
          >
            <span class="tt-cat-dot" style="background:${esc(meta.color)};" aria-hidden="true"></span>
            <span>${esc(meta.label)}</span>
            <span class="tt-cat-cnt num">${esc(cnt)}</span>
          </button>
        `;
      }).join("");
    }
    if (exp) {
      const catMeta = doc?.categories?.[state.cat];
      exp.textContent = catMeta?.metric_explainer || TT_CATEGORY_META[state.cat]?.explainer || "";
    }
  }

  function styleForTarget(target, isSelected) {
    const meta = TT_CATEGORY_META[target.category] || TT_CATEGORY_META.pfas;
    return {
      color: isSelected ? "#1d2320" : meta.stroke,
      weight: isSelected ? 2.8 : state.cat === "all" ? 1.3 : 1.7,
      opacity: isSelected ? 1.0 : 0.92,
      fillColor: meta.color,
      fillOpacity: isSelected ? 0.44 : state.cat === "all" ? 0.20 : 0.28,
    };
  }

  function refreshMapOverlays() {
    if (!map || !overlayGroup || !window.L || !doc) return;
    const L = window.L;
    overlayGroup.clearLayers();
    if (!state.ov) return;

    const bounds = doc.overlay_bounds;
    const overlays = doc.overlays || {};
    if (!Array.isArray(bounds) || bounds.length !== 2) return;

    if (state.cat === "all") {
      if (overlays.nitrate) {
        L.imageOverlay(appUrl(overlays.nitrate), bounds, {
          pane: "gwPane",
          opacity: 0.56,
          interactive: false,
        }).addTo(overlayGroup);
      }
      if (overlays.pfas) {
        L.imageOverlay(appUrl(overlays.pfas), bounds, {
          pane: "gwPane",
          opacity: 0.62,
          interactive: false,
        }).addTo(overlayGroup);
      }
    } else {
      const ovKey = TT_CATEGORY_META[state.cat]?.overlayKey || "pfas";
      const rel = overlays[ovKey];
      if (rel) {
        L.imageOverlay(appUrl(rel), bounds, {
          pane: "gwPane",
          opacity: 0.76,
          interactive: false,
        }).addTo(overlayGroup);
      }
    }
  }

  function refreshMapTargets() {
    if (!map || !squaresGroup || !labelsGroup || !window.L || !doc) return;
    const L = window.L;
    squaresGroup.clearLayers();
    labelsGroup.clearLayers();
    polyByUid.clear();

    const visible = filterTargets(doc.targets, state.cat);
    // Draw lower-priority categories first so West Bank PFAS sits on top in "all" mode
    const drawOrder = state.cat === "all" ? visible.slice().reverse() : visible;
    for (const t of drawOrder) {
      if (!Array.isArray(t.square_poly) || t.square_poly.length < 4) continue;
      const poly = L.polygon(t.square_poly, {
        pane: "targetsPane",
        renderer: targetsRenderer,
        interactive: true,
        ...styleForTarget(t, t.uid === state.sel),
      });
      poly._ttUid = t.uid;
      poly.addTo(squaresGroup);
      polyByUid.set(t.uid, poly);
    }

    // Rank pills: all 1..20 on single category, top 5 per category (deduped by spatial center) in "all" mode
    const labeledCells = new Set();
    for (const t of visible) {
      if (state.cat === "all" && t.rank > 5) continue;
      const locKey = `${Math.round(Number(t.lat) * 1000)}_${Math.round(Number(t.lon) * 1000)}`;
      if (labeledCells.has(locKey)) continue;
      labeledCells.add(locKey);
      const meta = TT_CATEGORY_META[t.category] || TT_CATEGORY_META.pfas;
      const isSel = t.uid === state.sel;
      const icon = L.divIcon({
        className: "tt-rank-pill-wrap",
        html: `<span class="tt-rank-pill num${isSel ? " is-selected" : ""}" style="background:${esc(meta.color)};">${esc(t.rank)}</span>`,
        iconSize: [22, 22],
        iconAnchor: [11, 11],
      });
      L.marker([t.lat, t.lon], {
        pane: "targetLabelsPane",
        icon,
        interactive: false,
        keyboard: false,
      }).addTo(labelsGroup);
    }

    const sum = buildTestingTargetsSummary(doc, state.cat);
    const meta = TT_CATEGORY_META[state.cat];
    setMapStatus(
      `${meta.label}: ${fmtNum(sum.visibleCount, 0)} ranked corridors (${fmtNum(sum.visibleUniqueCells, 0)} unique 1 km cells · ${fmtNum(sum.visibleWellsSum, 0)} nearby domestic wells)`
    );
  }

  function refreshTargetStyles() {
    if (!doc) return;
    for (const [uid, poly] of polyByUid.entries()) {
      const t = targetByUid.get(uid);
      if (t) poly.setStyle(styleForTarget(t, uid === state.sel));
    }
    if (state.sel && polyByUid.has(state.sel)) {
      polyByUid.get(state.sel).bringToFront?.();
    }
    // Refresh pills so selected pill ring updates cleanly
    if (map && labelsGroup) {
      refreshMapTargets();
    }
  }

  async function refreshWellsLayer() {
    if (!map || !wellsGroup || !window.L) return;
    const L = window.L;
    wellsGroup.clearLayers();
    if (!state.wells) return;

    try {
      if (!wellsCache) {
        const cntEl = rootEl?.querySelector("#tt-count-wells");
        if (cntEl) cntEl.textContent = "Loading…";
        const resp = await fetch(appUrl("data/wells.geojson"));
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        wellsCache = await resp.json();
      }
      const feats = wellsCache?.features || [];
      let domCount = 0;
      for (const f of feats) {
        const c = f?.geometry?.coordinates;
        if (!Array.isArray(c) || c.length < 2) continue;
        domCount += 1;
        L.circleMarker([c[1], c[0]], {
          pane: "wellsPane",
          renderer: wellsRenderer,
          radius: 2.3,
          color: "#2c4252",
          weight: 0.6,
          fillColor: "#4f6b7d",
          fillOpacity: 0.65,
          interactive: false,
        }).addTo(wellsGroup);
      }
      const cntEl = rootEl?.querySelector("#tt-count-wells");
      if (cntEl) cntEl.textContent = fmtNum(domCount, 0);
    } catch (_err) {
      const cntEl = rootEl?.querySelector("#tt-count-wells");
      if (cntEl) cntEl.textContent = "Error";
    }
  }

  function renderRankedList() {
    const host = rootEl?.querySelector("#tt-list");
    const cntEl = rootEl?.querySelector("#tt-list-count");
    if (!host || !doc) return;
    const rows = filterTargets(doc.targets, state.cat);
    if (cntEl) cntEl.textContent = `${rows.length} corridors`;

    host.innerHTML = rows
      .map((t) => {
        const meta = TT_CATEGORY_META[t.category] || TT_CATEGORY_META.pfas;
        const isSel = t.uid === state.sel;
        return `
          <button
            type="button"
            class="tt-list-item${isSel ? " is-selected" : ""}"
            role="listitem"
            data-tt-uid="${esc(t.uid)}"
          >
            <span class="tt-list-rank num" style="background:${esc(meta.color)};">${esc(t.rank)}</span>
            <span class="tt-list-main">
              <span class="tt-list-corridor">${esc(t.road_corridor)}</span>
              <span class="tt-list-meta">
                ${state.cat === "all" ? `<span class="tt-list-cat" style="color:${esc(meta.color)};">${esc(meta.shortLabel)}</span> · ` : ""}
                ${esc(t.region)} · <span class="num">${esc(fmtNum(t.n_dom_wells_1km, 0))} wells</span>
              </span>
            </span>
            <span class="tt-list-metric num">${esc(formatTargetPrimaryMetric(t))}</span>
          </button>
        `;
      })
      .join("");
  }

  function syncListSelection() {
    if (!rootEl) return;
    rootEl.querySelectorAll("button.tt-list-item").forEach((btn) => {
      const isSel = btn.getAttribute("data-tt-uid") === state.sel;
      btn.classList.toggle("is-selected", isSel);
      if (isSel) {
        btn.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    });
  }

  function renderInspector() {
    const slot = rootEl?.querySelector("#tt-inspector-slot");
    if (!slot) return;
    const t = state.sel ? targetByUid.get(state.sel) : null;
    if (!t) {
      slot.classList.add("is-hidden");
      slot.innerHTML = "";
      return;
    }

    const meta = TT_CATEGORY_META[t.category] || TT_CATEGORY_META.pfas;
    const coordStr = `${Number(t.lat).toFixed(5)}, ${Number(t.lon).toFixed(5)}`;
    const permits = Array.isArray(t.sample_permit_ids) && t.sample_permit_ids.length
      ? t.sample_permit_ids.join(", ")
      : "—";
    const wellTestHref = `#well-testing?lat=${Number(t.lat).toFixed(5)}&lon=${Number(t.lon).toFixed(5)}`;

    const crossHtml =
      Array.isArray(t.also_in) && t.also_in.length
        ? `<div class="tt-cross-row">
            <span class="tt-cross-lbl">Also ranked in:</span>
            ${t.also_in
              .map((oc) => {
                const oMeta = TT_CATEGORY_META[oc];
                if (!oMeta) return "";
                const match = (doc?.targets || []).find(
                  (cand) =>
                    cand.category === oc &&
                    Math.abs(Number(cand.lat) - Number(t.lat)) < 0.002 &&
                    Math.abs(Number(cand.lon) - Number(t.lon)) < 0.002
                );
                const oUid = match ? match.uid : `${oc}:${t.cell_id}`;
                return `<button type="button" class="tt-cross-pill" data-tt-switch-uid="${esc(oUid)}" style="border-color:${esc(oMeta.color)};color:${esc(oMeta.color)};">${esc(oMeta.label)}</button>`;
              })
              .join("")}
          </div>`
        : "";

    slot.classList.remove("is-hidden");
    slot.innerHTML = `
      <div class="tt-insp-card" style="border-left-color:${esc(meta.color)};">
        <div class="tt-insp-head">
          <div class="tt-insp-badges">
            <span class="tt-insp-rank num" style="background:${esc(meta.color)};">Rank #${esc(t.rank)}</span>
            <span class="tt-insp-cat" style="color:${esc(meta.color)};">${esc(meta.label)}</span>
          </div>
          <button type="button" id="tt-btn-close-inspector" class="btn-text" aria-label="Close corridor details">Close</button>
        </div>

        <h4 class="tt-insp-title">${esc(t.road_corridor)}</h4>
        <p class="tt-insp-sub">${esc(t.region)} · <span class="mono">${esc(t.cell_id)}</span></p>

        <p class="tt-insp-why">${esc(t.why_test)}</p>

        <div class="tt-insp-metrics num">
          <div class="tt-insp-metric-box">
            <span class="tt-insp-metric-lbl">Primary Signal</span>
            <strong class="tt-insp-metric-val">${esc(formatTargetPrimaryMetric(t))}</strong>
          </div>
          <div class="tt-insp-metric-box">
            <span class="tt-insp-metric-lbl">Ensemble Range</span>
            <strong class="tt-insp-metric-val">${esc(formatTargetSecondaryMetric(t))}</strong>
          </div>
          <div class="tt-insp-metric-box">
            <span class="tt-insp-metric-lbl">Domestic Wells (1 km)</span>
            <strong class="tt-insp-metric-val">${esc(fmtNum(t.n_dom_wells_1km, 0))}${t.dist_jac_km != null ? ` · ${t.dist_jac_km.toFixed(1)} km JAC` : ""}</strong>
          </div>
          <div class="tt-insp-metric-box">
            <span class="tt-insp-metric-lbl">Public WSEO Permits</span>
            <strong class="tt-insp-metric-val mono" style="font-size:11px;">${esc(permits)}</strong>
          </div>
        </div>

        ${crossHtml}

        <div class="tt-insp-coords num">
          <span>Cell center: <strong>${esc(coordStr)}</strong></span>
          <button type="button" id="tt-btn-copy-coords" class="fsc-copy-icon-btn" data-coords="${esc(coordStr)}" title="Copy cell center coordinates" aria-label="Copy cell center coordinates">
            ${COPY_ICON_SVG}
          </button>
        </div>

        <div class="tt-insp-actions">
          <a href="${esc(wellTestHref)}" class="home-btn-primary tt-insp-cta" data-tt-well-testing="1" style="text-decoration:none;">
            Check Free / Local Well Testing Here →
          </a>
          <div class="tt-insp-secondary-actions">
            <button type="button" class="btn-link" data-tt-submit-well="1">Submit Well Test</button>
            <button type="button" class="btn-link" data-tt-open-explorer="1">Open in Full Explorer →</button>
          </div>
        </div>
      </div>
    `;
  }

  function renderLegend() {
    const el = rootEl?.querySelector("#tt-legend");
    if (!el) return;
    const meta = TT_CATEGORY_META[state.cat] || TT_CATEGORY_META.all;
    const swatches =
      state.cat === "all"
        ? ["west_bank_pfas", "pfas", "nitrate", "head_flow"]
            .map((k) => {
              const m = TT_CATEGORY_META[k];
              return `<span class="tt-leg-item"><span class="tt-leg-sq" style="background:${esc(m.color)};border-color:${esc(m.stroke)};"></span>${esc(m.shortLabel)}</span>`;
            })
            .join("")
        : `<span class="tt-leg-item"><span class="tt-leg-sq" style="background:${esc(meta.color)};border-color:${esc(meta.stroke)};"></span>1 km Ranked Target Cell (#1–#${esc(doc?.categories?.[state.cat]?.count || 20)})</span>`;

    el.innerHTML = `
      <div class="tt-leg-title">${esc(meta.legendTitle)}</div>
      ${state.ov ? `<div class="tt-leg-scale">${esc(meta.legendScale)}</div>` : `<div class="tt-leg-scale">Uncertainty surface hidden</div>`}
      <div class="tt-leg-swatches">${swatches}</div>
    `;
  }

  function selectTarget(uid, { fly = false } = {}) {
    const t = uid ? targetByUid.get(uid) : null;
    if (!t) return;
    state.sel = uid;
    renderInspector();
    syncListSelection();
    refreshTargetStyles();
    if (fly && map) {
      map.flyTo([t.lat, t.lon], Math.max(map.getZoom(), 12.5), { duration: 0.55 });
    }
    emitStateChange();
  }

  function applyHydratePatch(patch) {
    if (!patch || typeof patch !== "object") return;
    suppressNotify = true;
    try {
      if (patch.cat && TT_CATEGORY_ORDER.includes(patch.cat)) {
        state.cat = patch.cat;
      }
      if (typeof patch.ov === "boolean") {
        state.ov = patch.ov;
        const cb = rootEl?.querySelector("#tt-ov-surface");
        if (cb) cb.checked = state.ov;
      }
      if (typeof patch.wells === "boolean") {
        state.wells = patch.wells;
        const cb = rootEl?.querySelector("#tt-ov-wells");
        if (cb) cb.checked = state.wells;
      }
      if (patch.bm) setBasemap(patch.bm);
      if (patch.center && Number.isFinite(patch.center.lat) && Number.isFinite(patch.center.lon)) {
        state.center = { lat: patch.center.lat, lon: patch.center.lon };
      }
      if (Number.isFinite(patch.zoom)) {
        state.zoom = patch.zoom;
      }
      if (patch.sel !== undefined) {
        state.sel = patch.sel && targetByUid.has(patch.sel) ? patch.sel : null;
      }
      if (map && (patch.center || Number.isFinite(patch.zoom))) {
        map.setView([state.center.lat, state.center.lon], state.zoom, { animate: false });
      }
      if (dataLoaded) {
        renderCategoryControls();
        renderRankedList();
        renderInspector();
        refreshMapOverlays();
        refreshMapTargets();
        refreshWellsLayer();
        renderLegend();
      }
    } finally {
      suppressNotify = false;
    }
  }

  async function ensureDataLoaded() {
    if (dataLoaded || loading) return;
    loading = true;
    setMapStatus("Loading 70 priority testing corridors…");
    try {
      const resp = await fetch(appUrl("data/testing_targets_map.json"));
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      doc = await resp.json();
      targetByUid.clear();
      for (const t of doc.targets || []) {
        if (t?.uid) targetByUid.set(t.uid, t);
      }
      dataLoaded = true;
      const privEl = rootEl?.querySelector("#tt-privacy-note");
      if (privEl && doc.privacy_guarantee) privEl.textContent = doc.privacy_guarantee;

      if (pendingHydrate) {
        const p = pendingHydrate;
        pendingHydrate = null;
        applyHydratePatch(p);
      } else {
        renderCategoryControls();
        renderRankedList();
        renderInspector();
        refreshMapOverlays();
        refreshMapTargets();
        refreshWellsLayer();
        renderLegend();
      }
    } catch (err) {
      setMapStatus(`Unable to load priority testing targets (${err?.message || "dataset unavailable"})`);
    } finally {
      loading = false;
    }
  }

  function activate(initialPatch = null) {
    active = true;
    if (!initialized) {
      initialized = true;
      buildShell();
      initMap();
    }
    if (initialPatch) {
      if (dataLoaded) applyHydratePatch(initialPatch);
      else pendingHydrate = { ...initialPatch };
    }
    ensureDataLoaded();
    requestAnimationFrame(() => {
      map?.invalidateSize();
    });
  }

  function deactivate() {
    active = false;
    setMobileDrawerOpen(false);
  }

  function destroy() {
    deactivate();
    cleanupPointerGuards?.();
    cleanupSubnav?.();
    map?.remove();
    map = null;
  }

  return {
    activate,
    deactivate,
    destroy,
    getState,
    selectTarget,
  };
}
