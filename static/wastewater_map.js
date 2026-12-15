// Interactive Teton County Wastewater & Septic Polygons Tool (#wastewater)
// Renders all 12,334 parcel-level wastewater polygons (2015 West Bank / 2018 Valley East)
// plus 1,233 unmapped outside-survey improved parcels on a single Leaflet Canvas renderer,
// with M8a water-table separation risk, 4-bucket missing-septic gap scorecard, and
// click-to-inspect card (centroid lat, lon + copy icon button inside the card).
// Strictly zero PII — no owner names, street addresses, or PIDNs.

import { appUrl, esc, fmtNum } from "./shared.js";
import {
  addValleyTownLabelsLayer,
  createBasemapTileLayers,
  createHighlightMarker,
  createStandardPanes,
} from "./map_layers.js";
import { bindDocsSubnav, renderDocsSubnavHtml } from "./docs_subnav.js";

export const WW_DEFAULT_CAMERA = Object.freeze({ lat: 43.485, lon: -110.80, z: 11 });

export const WW_TREATMENT_ORDER = Object.freeze([
  "Septic_Buried",
  "Septic_Raised",
  "Multiple_Types",
  "Advanced_Treatment",
  "Unknown",
  "Public",
  "VacantLot_Undeveloped",
]);

export const WW_SEPTIC_CLASSES = Object.freeze([
  "Septic_Buried",
  "Septic_Raised",
  "Multiple_Types",
  "Advanced_Treatment",
]);

export const WW_TREATMENT_META = Object.freeze({
  Septic_Buried: Object.freeze({
    id: "Septic_Buried",
    shortCode: "sb",
    label: "Buried Septic",
    fullLabel: "Septic — Buried Leachfield",
    fill: "#a84a28",
    stroke: "#7d3419",
    fillOpacity: 0.62,
    isSeptic: true,
    note: "Conventional subsurface drainfield; typically sited where unsaturated vadose zone exceeds 4 ft.",
  }),
  Septic_Raised: Object.freeze({
    id: "Septic_Raised",
    shortCode: "sr",
    label: "Raised / Mound Septic",
    fullLabel: "Septic — Raised / Mound Leachfield",
    fill: "#9e6b24",
    stroke: "#6e4814",
    fillOpacity: 0.68,
    isSeptic: true,
    note: "Engineered fill mound required where high seasonal water table limits natural soil separation.",
  }),
  Multiple_Types: Object.freeze({
    id: "Multiple_Types",
    shortCode: "mt",
    label: "Multiple Systems",
    fullLabel: "Septic — Multiple Treatment Types",
    fill: "#6b5b73",
    stroke: "#483c4f",
    fillOpacity: 0.68,
    isSeptic: true,
    note: "Parcel with multiple onsite wastewater systems or combined buried/raised leachfields.",
  }),
  Advanced_Treatment: Object.freeze({
    id: "Advanced_Treatment",
    shortCode: "at",
    label: "Advanced Treatment",
    fullLabel: "Advanced / Enhanced Septic Treatment",
    fill: "#4a6b53",
    stroke: "#2f4936",
    fillOpacity: 0.72,
    isSeptic: true,
    note: "Enhanced nitrogen-reducing or aerobic treatment unit (ATU) permitted on sensitive parcels.",
  }),
  Unknown: Object.freeze({
    id: "Unknown",
    shortCode: "un",
    label: "Unknown (Unrecorded)",
    fullLabel: "Unknown Treatment (Structure Present)",
    fill: "#7c6d5c",
    stroke: "#4c4135",
    fillOpacity: 0.58,
    isSeptic: false,
    note: "Developed structure visible in 2015/2018 aerials without a matching county sewer or SWF permit on file.",
  }),
  Public: Object.freeze({
    id: "Public",
    shortCode: "pu",
    label: "Public Sewer",
    fullLabel: "Public / Municipal Sewer Connection",
    fill: "#2c5d7c",
    stroke: "#1d4158",
    fillOpacity: 0.36,
    isSeptic: false,
    note: "Connected to Town of Jackson WWTP, TVWSD, APWSD, Wilson Commercial Core, Rafter J, Melody Ranch, or 3 Creek ISD.",
  }),
  VacantLot_Undeveloped: Object.freeze({
    id: "VacantLot_Undeveloped",
    shortCode: "va",
    label: "Vacant (2015/2018)",
    fullLabel: "Vacant / Undeveloped at 2015–2018 Survey",
    fill: "#c5bfb2",
    stroke: "#8a8376",
    fillOpacity: 0.28,
    isSeptic: false,
    note: "Marked undeveloped in 2015/2018; parcels with assessor building value or post-inventory wells are flagged in the Built-on-Vacant gap layer.",
  }),
});

export const WW_SUB_AREA_BOUNDS = Object.freeze({
  all: Object.freeze({
    key: "all",
    label: "All Teton County / Valley",
    center: [43.485, -110.80],
    zoom: 11,
    bounds: [[43.24, -111.06], [43.88, -110.48]],
  }),
  alta: Object.freeze({
    key: "alta",
    label: "Alta",
    name: "Alta",
    center: [43.752, -111.032],
    zoom: 13,
    bounds: [[43.69, -111.06], [43.82, -110.97]],
  }),
  moran: Object.freeze({
    key: "moran",
    label: "Moran / Buffalo Valley",
    name: "Moran / Buffalo Valley",
    center: [43.842, -110.48],
    zoom: 12,
    bounds: [[43.78, -110.62], [43.91, -110.30]],
  }),
  kelly: Object.freeze({
    key: "kelly",
    label: "Kelly / Moose",
    name: "Kelly / Moose",
    center: [43.628, -110.665],
    zoom: 12,
    bounds: [[43.58, -110.75], [43.69, -110.56]],
  }),
  teton_village: Object.freeze({
    key: "teton_village",
    label: "Teton Village",
    name: "Teton Village",
    center: [43.582, -110.834],
    zoom: 14,
    bounds: [[43.55, -110.86], [43.605, -110.81]],
  }),
  wilson: Object.freeze({
    key: "wilson",
    label: "Wilson / Fish Creek",
    name: "Wilson / Fish Creek",
    center: [43.503, -110.866],
    zoom: 13,
    bounds: [[43.455, -110.91], [43.548, -110.82]],
  }),
  south_fall_creek: Object.freeze({
    key: "south_fall_creek",
    label: "South Fall Creek",
    name: "South Fall Creek",
    center: [43.418, -110.855],
    zoom: 13,
    bounds: [[43.36, -110.90], [43.458, -110.81]],
  }),
  jackson: Object.freeze({
    key: "jackson",
    label: "Jackson / Spring Gulch",
    name: "Jackson / Spring Gulch",
    center: [43.498, -110.768],
    zoom: 12,
    bounds: [[43.45, -110.82], [43.58, -110.70]],
  }),
  south_park: Object.freeze({
    key: "south_park",
    label: "South Park / Game Creek",
    name: "South Park / Game Creek",
    center: [43.415, -110.785],
    zoom: 13,
    bounds: [[43.375, -110.83], [43.452, -110.74]],
  }),
  hoback: Object.freeze({
    key: "hoback",
    label: "Hoback",
    name: "Hoback",
    center: [43.318, -110.735],
    zoom: 13,
    bounds: [[43.24, -110.80], [43.375, -110.64]],
  }),
});

export const WW_GAP_MODES = Object.freeze([
  "all",
  "vacant_built",
  "outside_survey",
  "unknown_likely",
  "multi_addr",
]);

const GAP_FLAG_DESCRIPTIONS = Object.freeze({
  vacant_built_unsewered:
    "Mapped as VacantLot_Undeveloped in 2015/2018, now has assessor building value (impsval > 0) or a post-inventory DOM well and sits >50 m from public sewer outside sewer districts — high-probability unmapped post-inventory septic system.",
  vacant_built_sewer_adj:
    "Mapped as VacantLot_Undeveloped in 2015/2018, now developed within 50 m of public sewer or inside a sewer district — likely connected to public sewer (excluded from unsewered gap total).",
  unknown_likely_septic:
    "Mapped as Unknown (structure present without permit on file) and located >150 m from any public sewer polygon — high-probability legacy septic system.",
  unknown_sewer_edge:
    "Mapped as Unknown within 50 m of a public sewer polygon or inside a sewer district — likely public sewer edge parcel.",
  multi_addr_septic:
    "Mapped septic parcel containing 2 or more E-911 address points — candidate ADU, guest house, or multi-structure septic loading.",
});

/**
 * Pure helper: classify M8a modeled depth-to-water (ft) against Wyoming Title 9 and Teton County WQMP criteria.
 */
export function classifyDtwRisk(dtwFt) {
  if (dtwFt === null || dtwFt === undefined || !Number.isFinite(Number(dtwFt))) {
    return {
      level: "outside",
      badge: "Outside M8a Domain",
      shortBadge: "Outside grid",
      color: "#6b726e",
      note: "Parcel lies outside the active M8a 3D Jackson Hole groundwater grid (e.g., Alta, Moran, or upper Hoback canyon).",
    };
  }
  const v = Number(dtwFt);
  if (v <= 4.0) {
    return {
      level: "critical",
      badge: "Title 9 Minimum (<= 4 ft)",
      shortBadge: "<= 4 ft WT",
      color: "#a84a28",
      note: "At or shallower than Wyoming Title 9 minimum 4 ft vertical separation to seasonal high groundwater.",
    };
  }
  if (v <= 8.0) {
    return {
      level: "priority",
      badge: "WQMP Priority (<= 8 ft)",
      shortBadge: "<= 8 ft WT",
      color: "#9e6b24",
      note: "Within Teton County WQMP §6.3.1 shallow-groundwater inspection priority zone (<= 8 ft depth to water).",
    };
  }
  if (v <= 20.0) {
    return {
      level: "moderate",
      badge: "Moderate (8–20 ft)",
      shortBadge: "8–20 ft WT",
      color: "#2c5d7c",
      note: "Moderate unsaturated vadose zone separation between leachfield and modeled water table.",
    };
  }
  return {
    level: "deep",
    badge: "Deep WT (> 20 ft)",
    shortBadge: "> 20 ft WT",
    color: "#4a6b53",
    note: "Deep modeled water table (> 20 ft below land surface).",
  };
}

/**
 * Pure helper: test whether a wastewater GeoJSON feature property object matches the active filter state.
 */
export function matchesWastewaterFilter(props, filterState = {}) {
  if (!props || typeof props !== "object") return false;
  const activeClasses = filterState.classes;
  const gap = String(filterState.gap || "all");
  const subAreaIdx =
    filterState.subAreaIdx !== undefined && filterState.subAreaIdx !== null && filterState.subAreaIdx !== ""
      ? Number(filterState.subAreaIdx)
      : null;

  if (subAreaIdx !== null && Number.isFinite(subAreaIdx) && Number(props.sa) !== subAreaIdx) {
    return false;
  }

  // Gap focus mode filters directly to the highlighted gap bucket
  if (gap === "vacant_built") {
    return props.g === "vacant_built_unsewered" || props.g === "vacant_built_sewer_adj";
  }
  if (gap === "outside_survey") {
    // Outside-survey points live in the gap summary overlay; dim/hide mapped polygons unless explicitly included
    return false;
  }
  if (gap === "unknown_likely") {
    return props.g === "unknown_likely_septic";
  }
  if (gap === "multi_addr") {
    return props.g === "multi_addr_septic";
  }

  // Standard class filter
  if (activeClasses instanceof Set) {
    return activeClasses.has(props.t);
  }
  if (Array.isArray(activeClasses)) {
    return activeClasses.includes(props.t);
  }
  return true;
}

/**
 * Pure helper: extract formatted scorecard metrics & sub-area rows from wastewater_gap_summary.json.
 */
export function formatGapSummaryMetrics(summaryDoc) {
  const s = summaryDoc && typeof summaryDoc === "object" ? summaryDoc : {};
  const inv = s.inventory || {};
  const rec = s.reconciliation || {};
  const gaps = s.gaps || {};
  const vac = gaps.vacant_built || {};
  const out = gaps.outside_survey || {};
  const unk = gaps.unknown_structures || {};
  const mul = gaps.multi_addr_septic || {};
  const dtw = s.dtw_by_class || {};

  const mapped = Number(rec.mapped_2015_2018 ?? inv.mapped_septic_total ?? 1988);
  const estLow = Number(rec.estimated_countywide_low ?? 3251);
  const estHigh = Number(rec.estimated_countywide_high ?? 3580);
  const trihydro = Number(rec.trihydro_wqmp_2022 ?? 2885);
  const sgRecent = Number(rec.smartgov_new_2023_2025 ?? rec.smartgov_new_2022_2025 ?? 267);

  return {
    totalFeatures: Number(inv.total_features ?? 12334),
    mappedSeptic: mapped,
    estLow,
    estHigh,
    estRangeText: `${fmtNum(estLow, 0)}–${fmtNum(estHigh, 0)}`,
    trihydro2022: trihydro,
    smartgovRecent: sgRecent,
    trihydroCompareText: `vs Trihydro ${fmtNum(trihydro, 0)} (2022) + ${fmtNum(sgRecent, 0)} SmartGov SWF permits (2023–2025)`,
    cards: {
      vacant_built: {
        id: "vacant_built",
        title: 'Built on "Vacant" Lots',
        headline: fmtNum(vac.unsewered_unique_parcels ?? 0, 0),
        unit: "unsewered",
        detail: `+ ${fmtNum(vac.sewer_adj_unique_parcels ?? 0, 0)} sewer-adjacent (post-2015/2018 buildout)`,
      },
      outside_survey: {
        id: "outside_survey",
        title: "Outside 2015/2018 Box",
        headline: fmtNum(out.total_unsewered_improved ?? 0, 0),
        unit: "improved homes",
        detail: `${fmtNum(out.outside_convex_hull ?? 0, 0)} Alta/Moran/Kelly/Hoback + ${fmtNum(out.inside_hull_unmapped_pockets ?? 0, 0)} hillside pockets`,
      },
      unknown_likely: {
        id: "unknown_likely",
        title: '"Unknown" > 150 m Sewer',
        headline: fmtNum(unk.likely_septic_gt_150m ?? 0, 0),
        unit: "likely legacy septic",
        detail: `${fmtNum(unk.likely_septic_dtw_le_8ft ?? 0, 0)} at <= 8 ft WT (${fmtNum(dtw.Unknown?.le_8ft_count ?? 0, 0)} of all 283 Unknown <= 8 ft)`,
      },
      multi_addr: {
        id: "multi_addr",
        title: "2+ Addresses on Septic Lot",
        headline: fmtNum(mul.total_parcels ?? 0, 0),
        unit: "parcels",
        detail: `${fmtNum(mul.res_ag_parcels ?? 0, 0)} Res/Ag ADU candidates (+${fmtNum(mul.extra_address_units ?? 0, 0)} units)`,
      },
    },
    dtwByClass: dtw,
    subAreaRows: Array.isArray(s.sub_area_breakdown) ? s.sub_area_breakdown : [],
    sources: Array.isArray(s.sources) ? s.sources : [],
  };
}

function getFeatureCenterLatLng(feature) {
  const geom = feature && feature.geometry;
  if (!geom) return null;
  if (geom.type === "Point" && Array.isArray(geom.coordinates) && geom.coordinates.length >= 2) {
    return [Number(geom.coordinates[1]), Number(geom.coordinates[0])];
  }
  const ring =
    geom.type === "Polygon"
      ? geom.coordinates?.[0]
      : geom.type === "MultiPolygon"
        ? geom.coordinates?.[0]?.[0]
        : null;
  if (!Array.isArray(ring) || !ring.length) return null;
  let minLat = Infinity;
  let maxLat = -Infinity;
  let minLon = Infinity;
  let maxLon = -Infinity;
  for (const pt of ring) {
    if (!Array.isArray(pt) || pt.length < 2) continue;
    const lon = Number(pt[0]);
    const lat = Number(pt[1]);
    if (lat < minLat) minLat = lat;
    if (lat > maxLat) maxLat = lat;
    if (lon < minLon) minLon = lon;
    if (lon > maxLon) maxLon = lon;
  }
  if (!Number.isFinite(minLat)) return null;
  return [(minLat + maxLat) / 2, (minLon + maxLon) / 2];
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

/**
 * Create and manage the interactive Wastewater & Septic Polygons Tool (#wastewater).
 */
export function createWastewaterMapView(
  rootEl,
  {
    onOpenExplorerAt = null,
    onOpenWellTesting = null,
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
  let septicRenderer = null;
  let wellsRenderer = null;
  let gwRenderer = null;
  let cleanupPointerGuards = null;
  let basemapGroup = null;
  let polygonGroup = null;
  let condoPointGroup = null;
  let outsideGapGroup = null;
  let shallowRingGroup = null;
  let wellsOverlayGroup = null;
  let nitrateOverlayLayer = null;
  let highlightMarker = null;
  let selectedPolyOutline = null;
  let cleanupSubnav = null;

  let polygonsDoc = null;
  let summaryDoc = null;
  let wellsDocCache = null;
  let nitrateImageCache = null;

  // Indexed feature layers for fast filtering & deep-link selection
  const polyEntries = []; // { feature, layer, props, center }
  const pointEntries = []; // { feature, marker, props, center }
  const outsideEntries = []; // { row, idx, marker, center }
  const featureById = new Map();

  // Tool state (mirrored to URL hash)
  const state = {
    classes: new Set(WW_TREATMENT_ORDER),
    gap: "all", // "all" | "vacant_built" | "outside_survey" | "unknown_likely" | "multi_addr"
    sa: "all", // key in WW_SUB_AREA_BOUNDS
    overlays: {
      outside: true,
      shallow: false,
      nitrate: true,
      wells: false,
    },
    basemap: "light",
    center: { lat: WW_DEFAULT_CAMERA.lat, lon: WW_DEFAULT_CAMERA.lon },
    zoom: WW_DEFAULT_CAMERA.z,
    sel: null, // "p:<idx>" or "o:<idx>"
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
    const ov = [];
    if (state.overlays.outside) ov.push("outside");
    if (state.overlays.shallow) ov.push("shallow");
    if (state.overlays.nitrate) ov.push("nitrate");
    if (state.overlays.wells) ov.push("wells");
    return {
      cls: Array.from(state.classes),
      gap: state.gap,
      sa: state.sa,
      ov,
      bm: state.basemap,
      center: { ...state.center },
      zoom: state.zoom,
      sel: state.sel,
    };
  }

  function buildShell() {
    if (!rootEl) return;
    rootEl.innerHTML = `
      <div class="ww-layout">
        <div id="ww-drawer-backdrop" class="drawer-backdrop is-hidden" aria-hidden="true"></div>
        <aside id="ww-rail" class="ww-rail" aria-label="Wastewater and septic polygon controls">
          <div class="ww-rail-mobile-head mobile-only">
            <span class="ww-rail-mobile-title">Wastewater Controls</span>
            <button type="button" id="ww-btn-close-rail" class="btn-text">Close</button>
          </div>

          <header class="ww-header">
            <p class="ww-kicker">TETON COUNTY WASTEWATER &amp; SEPTIC POLYGONS</p>
            <h2 class="ww-title">Mapped Parcels &amp; Missing-Septic Gap Audit</h2>
            <p class="ww-lead">
              All 12,334 parcel-level polygons from the 2015 West Bank / 2018 Valley East inventory,
              cross-checked against post-inventory homes, outside-survey communities, and M8a depth-to-water.
            </p>
            <div class="ww-header-actions">
              <button type="button" id="ww-btn-home" class="btn-link">← Home</button>
              <button type="button" id="ww-btn-explorer" class="btn-link">Open Full Explorer →</button>
            </div>
            <div id="ww-subnav-host" class="ww-subnav-host"></div>
          </header>

          <section id="ww-inspector-slot" class="ww-section ww-inspector-slot is-hidden" aria-live="polite" aria-label="Selected parcel details"></section>

          <section class="ww-section" aria-labelledby="ww-gap-heading">
            <div class="ww-section-head">
              <h3 id="ww-gap-heading" class="ww-heading">Missing-Septic Gap Scorecard</h3>
              <button type="button" id="ww-btn-clear-gap" class="btn-text ww-clear-btn is-hidden">Reset Filter</button>
            </div>
            <div id="ww-reconcile-strip" class="ww-reconcile-strip num">
              Loading countywide reconciliation…
            </div>
            <div id="ww-gap-cards" class="ww-gap-grid" role="group" aria-label="Filter map by gap category"></div>
            <details id="ww-subarea-details" class="ww-details">
              <summary class="ww-details-summary">Sub-Area Gap Breakdown (9 Communities)</summary>
              <div id="ww-subarea-table-wrap" class="ww-table-wrap"></div>
            </details>
          </section>

          <section class="ww-section" aria-labelledby="ww-classes-heading">
            <div class="ww-section-head">
              <h3 id="ww-classes-heading" class="ww-heading">Treatment Class Filter</h3>
              <div class="ww-quick-btns">
                <button type="button" id="ww-btn-septic-only" class="btn-text">Septic Only</button>
                <span class="ww-quick-sep" aria-hidden="true">·</span>
                <button type="button" id="ww-btn-show-all" class="btn-text">Show All</button>
              </div>
            </div>
            <div id="ww-class-list" class="ww-class-list" role="group" aria-label="Treatment class visibility"></div>
            <p class="micro-note ww-dtw-footnote">
              Median DTW = M8a modeled depth to water table. Raised leachfields sit over much shallower groundwater than buried systems.
            </p>
          </section>

          <section class="ww-section" aria-labelledby="ww-overlays-heading">
            <h3 id="ww-overlays-heading" class="ww-heading">Region Jump, Overlays &amp; Basemap</h3>

            <div class="ww-field">
              <label class="subcontrol-label" for="ww-select-subarea">Jump to community</label>
              <select id="ww-select-subarea" class="select-full"></select>
            </div>

            <div class="ww-overlay-list" role="group" aria-label="Map overlays">
              <label class="layer-row">
                <input type="checkbox" id="ww-ov-outside" checked>
                <span class="swatch swatch-dot" style="background:#a84a28;border:1.5px solid #1d2320;" aria-hidden="true"></span>
                <span class="layer-label">Unmapped Outside-Box Homes</span>
                <span class="layer-count num" id="ww-count-outside">1,233</span>
              </label>
              <label class="layer-row">
                <input type="checkbox" id="ww-ov-shallow">
                <span class="swatch swatch-ring" style="border-color:#9e6b24;" aria-hidden="true"></span>
                <span class="layer-label">Shallow Water Table &lt;= 8 ft</span>
                <span class="layer-count num" id="ww-count-shallow">—</span>
              </label>
              <label class="layer-row">
                <input type="checkbox" id="ww-ov-nitrate" checked>
                <span class="plume-swatch" style="background:#a84a28;" aria-hidden="true"></span>
                <span class="layer-label">2026 M8a Nitrate Plume</span>
                <span class="layer-count num">NO₃-N</span>
              </label>
              <label class="layer-row">
                <input type="checkbox" id="ww-ov-wells">
                <span class="swatch swatch-dot" style="background:#2c5d7c;border:1px solid #ffffff;" aria-hidden="true"></span>
                <span class="layer-label">Post-2015/2018 DOM Wells</span>
                <span class="layer-count num" id="ww-count-wells">Lazy</span>
              </label>
            </div>

            <div class="ww-field">
              <span class="subcontrol-label">Basemap</span>
              <div id="ww-basemap-bar" class="segmented ww-seg-4" role="group" aria-label="Basemap style">
                <button type="button" class="segmented-btn is-active" data-ww-bm="light" aria-pressed="true">Light</button>
                <button type="button" class="segmented-btn" data-ww-bm="usgs" aria-pressed="false">USGS</button>
                <button type="button" class="segmented-btn" data-ww-bm="terrain" aria-pressed="false">Terrain</button>
                <button type="button" class="segmented-btn" data-ww-bm="satellite" aria-pressed="false">Satellite</button>
              </div>
            </div>
          </section>

          <footer class="ww-sources">
            <h3 class="ww-heading">Primary Data Sources (Zero PII)</h3>
            <ul id="ww-sources-list" class="ww-sources-list"></ul>
            <p class="micro-note">
              Owner names, street addresses, and parcel IDs are stripped prior to export. Click any parcel or dot to inspect details and copy coordinates.
            </p>
          </footer>
        </aside>

        <div class="ww-map-stage">
          <div id="ww-map" class="ww-map" aria-label="Interactive wastewater and septic polygons map"></div>
          <button type="button" id="ww-mobile-filter-btn" class="ww-mobile-filter-btn mobile-only" aria-expanded="false" aria-controls="ww-rail">
            Filters &amp; Gap Scorecard
          </button>
          <div id="ww-map-status" class="ww-map-status num" role="status" aria-live="polite">
            Loading 12,334 wastewater polygons…
          </div>
        </div>
      </div>
    `;

    // Mount compact docs subnav
    const subHost = rootEl.querySelector("#ww-subnav-host");
    if (subHost) {
      subHost.innerHTML = renderDocsSubnavHtml("wastewater");
      cleanupSubnav = bindDocsSubnav(subHost, (viewKey) => {
        if (typeof onNavigateView === "function") onNavigateView(viewKey);
      });
    }

    // Populate sub-area dropdown
    const saSelect = rootEl.querySelector("#ww-select-subarea");
    if (saSelect) {
      saSelect.innerHTML = Object.values(WW_SUB_AREA_BOUNDS)
        .map((b) => `<option value="${esc(b.key)}">${esc(b.label)}</option>`)
        .join("");
    }

    bindShellEvents();
  }

  function setMobileDrawerOpen(open) {
    const rail = rootEl?.querySelector("#ww-rail");
    const backdrop = rootEl?.querySelector("#ww-drawer-backdrop");
    const btn = rootEl?.querySelector("#ww-mobile-filter-btn");
    if (!rail) return;
    rail.classList.toggle("is-open", open);
    backdrop?.classList.toggle("is-hidden", !open);
    btn?.setAttribute("aria-expanded", String(open));
  }

  function bindShellEvents() {
    rootEl.querySelector("#ww-btn-home")?.addEventListener("click", () => {
      if (typeof onNavigateHome === "function") onNavigateHome();
      else window.location.hash = "#home";
    });
    rootEl.querySelector("#ww-btn-explorer")?.addEventListener("click", () => {
      const c = map ? map.getCenter() : { lat: WW_DEFAULT_CAMERA.lat, lng: WW_DEFAULT_CAMERA.lon };
      const z = map ? map.getZoom() : WW_DEFAULT_CAMERA.z;
      if (typeof onOpenExplorerAt === "function") {
        onOpenExplorerAt({ lat: c.lat, lon: c.lng, zoom: Math.max(11, Math.round(z)), contaminants: ["nitrate"] });
      } else {
        window.location.hash = `#explore?c=${c.lat.toFixed(4)},${c.lng.toFixed(4)}&z=${Math.round(z)}&contams=nitrate`;
      }
    });

    rootEl.querySelector("#ww-mobile-filter-btn")?.addEventListener("click", () => {
      const rail = rootEl.querySelector("#ww-rail");
      setMobileDrawerOpen(!rail?.classList.contains("is-open"));
    });
    rootEl.querySelector("#ww-btn-close-rail")?.addEventListener("click", () => setMobileDrawerOpen(false));
    rootEl.querySelector("#ww-drawer-backdrop")?.addEventListener("click", () => setMobileDrawerOpen(false));

    rootEl.querySelector("#ww-btn-clear-gap")?.addEventListener("click", () => {
      state.gap = "all";
      syncGapCardUI();
      refreshLayerVisibility();
      emitStateChange();
    });

    rootEl.querySelector("#ww-btn-septic-only")?.addEventListener("click", () => {
      state.gap = "all";
      state.classes = new Set(WW_SEPTIC_CLASSES);
      syncGapCardUI();
      syncClassCheckboxesUI();
      refreshLayerVisibility();
      emitStateChange();
    });

    rootEl.querySelector("#ww-btn-show-all")?.addEventListener("click", () => {
      state.gap = "all";
      state.classes = new Set(WW_TREATMENT_ORDER);
      syncGapCardUI();
      syncClassCheckboxesUI();
      refreshLayerVisibility();
      emitStateChange();
    });

    rootEl.querySelector("#ww-select-subarea")?.addEventListener("change", (ev) => {
      const key = String(ev.target.value || "all");
      state.sa = WW_SUB_AREA_BOUNDS[key] ? key : "all";
      flyToSubArea(state.sa);
      emitStateChange();
    });

    rootEl.querySelector("#ww-ov-outside")?.addEventListener("change", (ev) => {
      state.overlays.outside = Boolean(ev.target.checked);
      refreshOutsideGapLayer();
      emitStateChange();
    });

    rootEl.querySelector("#ww-ov-shallow")?.addEventListener("change", (ev) => {
      state.overlays.shallow = Boolean(ev.target.checked);
      refreshShallowHighlightLayer();
      emitStateChange();
    });

    rootEl.querySelector("#ww-ov-nitrate")?.addEventListener("change", (ev) => {
      state.overlays.nitrate = Boolean(ev.target.checked);
      refreshNitrateOverlay();
      emitStateChange();
    });

    rootEl.querySelector("#ww-ov-wells")?.addEventListener("change", (ev) => {
      state.overlays.wells = Boolean(ev.target.checked);
      refreshWellsOverlay();
      emitStateChange();
    });

    rootEl.querySelector("#ww-basemap-bar")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest?.("button[data-ww-bm]");
      if (!btn) return;
      const bm = btn.getAttribute("data-ww-bm");
      if (!bm || bm === state.basemap) return;
      setBasemap(bm);
      emitStateChange();
    });
  }

  function initMap() {
    if (map || typeof window === "undefined" || !window.L) return;
    const L = window.L;
    const mapEl = rootEl.querySelector("#ww-map");
    if (!mapEl) return;

    map = L.map(mapEl, {
      preferCanvas: true,
      center: [state.center.lat, state.center.lon],
      zoom: state.zoom,
      minZoom: 9,
      maxZoom: 18,
      zoomControl: true,
    });

    createStandardPanes(map);

    // Pass-through canvas renderer (matches map.js): pointer-events:none on GPU-composited
    // <canvas> elements prevents Chromium/macOS cursor-loss bugs after click-and-drag pans
    // and keeps stacked panes (wellsPane over septicPane) cleanly hit-testable top-to-bottom.
    const PassThroughCanvas = L.Canvas.extend({
      _initContainer() {
        const c = (this._container = document.createElement("canvas"));
        c.style.pointerEvents = "none";
        this._ctx = c.getContext("2d");
      },
    });
    septicRenderer = new PassThroughCanvas({ pane: "septicPane", padding: 0.4, tolerance: 3 });
    wellsRenderer = new PassThroughCanvas({ pane: "wellsPane", padding: 0.4, tolerance: 5 });
    gwRenderer = new PassThroughCanvas({ pane: "gwPane", padding: 0.4, tolerance: 3 });

    const hitRenderers = [wellsRenderer, septicRenderer];
    function findTopHitLayer(layerPoint) {
      for (const renderer of hitRenderers) {
        if (!renderer?._map || !renderer._drawFirst) continue;
        let hit = null;
        for (let o = renderer._drawFirst; o; o = o.next) {
          const lyr = o.layer;
          if (lyr?.options?.interactive && lyr._containsPoint && lyr._containsPoint(layerPoint)) {
            hit = lyr;
          }
        }
        if (hit) return hit;
      }
      return null;
    }

    function restorePointerCursor() {
      document.body.classList.remove("leaflet-dragging");
      document.querySelectorAll(".leaflet-drag-target").forEach((el) => {
        el.classList.remove("leaflet-drag-target");
      });
      if (mapEl) {
        mapEl.style.cursor = "";
      }
    }

    let hoverThrottle = null;
    let lastMouseClient = null;
    function updateHoverFromClient(clientX, clientY) {
      if (!map || !mapEl || map.dragging?.moving() || map._animatingZoom) {
        mapEl?.classList.remove("ww-poly-hit");
        return;
      }
      const rect = mapEl.getBoundingClientRect();
      if (
        clientX < rect.left ||
        clientX > rect.right ||
        clientY < rect.top ||
        clientY > rect.bottom
      ) {
        mapEl.classList.remove("ww-poly-hit");
        return;
      }
      const cp = L.point(clientX - rect.left, clientY - rect.top);
      const lp = map.containerPointToLayerPoint(cp);
      const hit = lp ? findTopHitLayer(lp) : null;
      mapEl.classList.toggle("ww-poly-hit", Boolean(hit));
    }

    map.on("mousemove", (e) => {
      const orig = e.originalEvent;
      if (orig && Number.isFinite(orig.clientX) && Number.isFinite(orig.clientY)) {
        lastMouseClient = { x: orig.clientX, y: orig.clientY };
      }
      if (map.dragging?.moving() || map._animatingZoom) {
        mapEl.classList.remove("ww-poly-hit");
        return;
      }
      if (orig?.target?.closest?.(".leaflet-control, .leaflet-popup")) {
        mapEl.classList.remove("ww-poly-hit");
        return;
      }
      if (hoverThrottle) return;
      hoverThrottle = setTimeout(() => {
        hoverThrottle = null;
      }, 32);
      const lp = orig ? map.mouseEventToLayerPoint(orig) : e.layerPoint;
      const hit = lp ? findTopHitLayer(lp) : null;
      mapEl.classList.toggle("ww-poly-hit", Boolean(hit));
    });

    map.on("click", (e) => {
      const orig = e.originalEvent;
      if (orig?.target?.closest?.(".leaflet-control, .leaflet-popup")) return;
      const lp = orig ? map.mouseEventToLayerPoint(orig) : e.layerPoint;
      const hit = lp ? findTopHitLayer(lp) : null;
      if (hit) {
        hit.fire("wwclick", { latlng: e.latlng, originalEvent: orig });
      }
    });

    map.on("dragstart movestart zoomstart mouseout", () => {
      mapEl.classList.remove("ww-poly-hit");
    });
    map.on("dragend", () => {
      restorePointerCursor();
      if (lastMouseClient) {
        requestAnimationFrame(() => updateHoverFromClient(lastMouseClient.x, lastMouseClient.y));
      }
    });

    const onWinRelease = () => {
      if (!active) return;
      if (!map?.dragging?.moving()) {
        restorePointerCursor();
      } else {
        requestAnimationFrame(restorePointerCursor);
      }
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
    setBasemap(state.basemap);

    polygonGroup = L.layerGroup().addTo(map);
    condoPointGroup = L.layerGroup().addTo(map);
    shallowRingGroup = L.layerGroup().addTo(map);
    outsideGapGroup = L.layerGroup().addTo(map);
    wellsOverlayGroup = L.layerGroup().addTo(map);

    addValleyTownLabelsLayer(L, map);

    map.on("zoomend", () => {
      syncCondoZoomGate();
      emitStateChange();
    });
    map.on("moveend", () => {
      restorePointerCursor();
      emitStateChange();
    });
  }

  function setBasemap(key) {
    state.basemap = ["light", "usgs", "terrain", "satellite"].includes(key) ? key : "light";
    if (map && basemapGroup && window.L) {
      basemapGroup.clearLayers();
      for (const lyr of createBasemapTileLayers(window.L, state.basemap)) {
        basemapGroup.addLayer(lyr);
      }
    }
    rootEl?.querySelectorAll("button[data-ww-bm]").forEach((btn) => {
      const act = btn.getAttribute("data-ww-bm") === state.basemap;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", String(act));
    });
  }

  function flyToSubArea(key) {
    const spec = WW_SUB_AREA_BOUNDS[key] || WW_SUB_AREA_BOUNDS.all;
    if (map && spec) {
      map.flyTo(spec.center, spec.zoom, { duration: 0.65 });
    }
  }

  function setMapStatus(msg) {
    const el = rootEl?.querySelector("#ww-map-status");
    if (el) el.textContent = msg;
  }

  function styleForPolygon(props) {
    const meta = WW_TREATMENT_META[props.t] || WW_TREATMENT_META.Unknown;
    const isGapFocus = state.gap !== "all";
    let fillColor = meta.fill;
    let color = meta.stroke;
    let fillOpacity = meta.fillOpacity;
    let weight = 0.85;

    if (isGapFocus) {
      weight = 1.5;
      fillOpacity = 0.78;
      if (props.g === "vacant_built_unsewered") {
        fillColor = "#a84a28";
        color = "#5c200d";
      } else if (props.g === "vacant_built_sewer_adj") {
        fillColor = "#2c5d7c";
        color = "#16384d";
        fillOpacity = 0.55;
      } else if (props.g === "unknown_likely_septic") {
        fillColor = "#9e6b24";
        color = "#59380b";
      } else if (props.g === "multi_addr_septic") {
        fillColor = "#6b5b73";
        color = "#3b2e42";
      }
    }

    return {
      color,
      weight,
      opacity: 0.9,
      fillColor,
      fillOpacity,
    };
  }

  function buildDataLayers() {
    if (!map || !window.L || !polygonsDoc) return;
    const L = window.L;
    polygonGroup.clearLayers();
    condoPointGroup.clearLayers();
    outsideGapGroup.clearLayers();
    shallowRingGroup.clearLayers();
    polyEntries.length = 0;
    pointEntries.length = 0;
    outsideEntries.length = 0;
    featureById.clear();

    const features = polygonsDoc.features || [];
    for (const feat of features) {
      const p = feat.properties || {};
      const center = getFeatureCenterLatLng(feat);
      const geom = feat.geometry;
      if (!geom) continue;

      if (geom.type === "Point") {
        const latlng = [geom.coordinates[1], geom.coordinates[0]];
        const meta = WW_TREATMENT_META[p.t] || WW_TREATMENT_META.Public;
        const marker = L.circleMarker(latlng, {
          pane: "septicPane",
          renderer: septicRenderer,
          radius: 3.4,
          color: meta.stroke,
          weight: 0.8,
          fillColor: meta.fill,
          fillOpacity: 0.72,
        });
        marker.on("wwclick", () => {
          selectPolygonFeature(feat, latlng);
        });
        const entry = { feature: feat, marker, props: p, center: latlng };
        pointEntries.push(entry);
        featureById.set(`p:${p.i}`, entry);
      } else {
        const layer = L.geoJSON(feat, {
          pane: "septicPane",
          renderer: septicRenderer,
          style: () => styleForPolygon(p),
        });
        layer.eachLayer((child) => {
          child.on("wwclick", (ev) => {
            const pt = center || (ev.latlng ? [ev.latlng.lat, ev.latlng.lng] : null);
            selectPolygonFeature(feat, pt);
          });
        });
        const entry = { feature: feat, layer, props: p, center };
        polyEntries.push(entry);
        featureById.set(`p:${p.i}`, entry);
      }
    }

    // Outside-survey unsewered improved parcel centroids (strictly zero PII)
    const outPts = (summaryDoc && summaryDoc.outside_gap_points) || [];
    for (let idx = 0; idx < outPts.length; idx++) {
      const row = outPts[idx];
      if (!Array.isArray(row) || row.length < 6) continue;
      const [lon, lat, saIdx, inHull, hasWell, dtwFt] = row;
      const latlng = [lat, lon];
      const marker = L.circleMarker(latlng, {
        pane: "wellsPane",
        renderer: wellsRenderer,
        radius: inHull ? 3.5 : 3.9,
        color: inHull ? "#483c4f" : "#1d2320",
        weight: 1.0,
        fillColor: inHull ? "#6b5b73" : "#a84a28",
        fillOpacity: 0.82,
      });
      marker.on("wwclick", () => {
        selectOutsideGapPoint(idx, row);
      });
      const entry = { idx, row, marker, center: latlng };
      outsideEntries.push(entry);
      featureById.set(`o:${idx}`, entry);
    }

    refreshLayerVisibility();
    refreshOutsideGapLayer();
    refreshShallowHighlightLayer();
  }

  function refreshLayerVisibility() {
    if (!map || !polygonGroup) return;
    let shownPolys = 0;
    const filterState = { classes: state.classes, gap: state.gap };

    for (const entry of polyEntries) {
      const show = matchesWastewaterFilter(entry.props, filterState);
      const has = polygonGroup.hasLayer(entry.layer);
      if (show) {
        shownPolys++;
        entry.layer.setStyle(styleForPolygon(entry.props));
        if (!has) polygonGroup.addLayer(entry.layer);
      } else if (has) {
        polygonGroup.removeLayer(entry.layer);
      }
    }

    syncCondoZoomGate();

    if (state.gap === "outside_survey") {
      // Ensure outside gap points are visible when focused on outside_survey
      if (!state.overlays.outside) {
        state.overlays.outside = true;
        const cb = rootEl.querySelector("#ww-ov-outside");
        if (cb) cb.checked = true;
      }
      refreshOutsideGapLayer();
      setMapStatus(
        `Showing ${fmtNum(outsideEntries.length, 0)} unmapped improved homes outside 2015/2018 survey`
      );
    } else {
      const outNote = state.overlays.outside
        ? ` + ${fmtNum(outsideEntries.length, 0)} outside-box homes`
        : "";
      setMapStatus(`Showing ${fmtNum(shownPolys, 0)} mapped parcels${outNote}`);
    }
  }

  function syncCondoZoomGate() {
    if (!map || !condoPointGroup) return;
    const z = map.getZoom();
    const showZoom = z >= 15;
    const filterState = { classes: state.classes, gap: state.gap };
    for (const entry of pointEntries) {
      const show = showZoom && matchesWastewaterFilter(entry.props, filterState);
      const has = condoPointGroup.hasLayer(entry.marker);
      if (show && !has) condoPointGroup.addLayer(entry.marker);
      else if (!show && has) condoPointGroup.removeLayer(entry.marker);
    }
  }

  function refreshOutsideGapLayer() {
    if (!map || !outsideGapGroup) return;
    const show = state.overlays.outside || state.gap === "outside_survey";
    outsideGapGroup.clearLayers();
    if (!show) return;
    for (const entry of outsideEntries) {
      outsideGapGroup.addLayer(entry.marker);
    }
  }

  function refreshShallowHighlightLayer() {
    if (!map || !shallowRingGroup || !window.L) return;
    const L = window.L;
    shallowRingGroup.clearLayers();
    if (!state.overlays.shallow) return;

    let count = 0;
    for (const entry of polyEntries) {
      const p = entry.props;
      if (p.dtw === undefined || p.dtw === null || p.dtw > 8.0) continue;
      if (!WW_SEPTIC_CLASSES.includes(p.t) && p.t !== "Unknown") continue;
      if (!entry.center) continue;
      count++;
      const isCrit = p.dtw <= 4.0;
      const ring = L.circleMarker(entry.center, {
        pane: "gwPane",
        renderer: gwRenderer,
        radius: isCrit ? 5.2 : 4.2,
        color: isCrit ? "#a84a28" : "#9e6b24",
        weight: isCrit ? 1.8 : 1.3,
        fillColor: isCrit ? "#a84a28" : "#9e6b24",
        fillOpacity: 0.18,
        interactive: false,
      });
      shallowRingGroup.addLayer(ring);
    }
    const cntEl = rootEl.querySelector("#ww-count-shallow");
    if (cntEl) cntEl.textContent = fmtNum(count, 0);
  }

  async function refreshNitrateOverlay() {
    if (!map || !window.L) return;
    const L = window.L;
    if (!state.overlays.nitrate) {
      if (nitrateOverlayLayer && map.hasLayer(nitrateOverlayLayer)) {
        map.removeLayer(nitrateOverlayLayer);
      }
      return;
    }
    try {
      if (!nitrateImageCache) {
        setMapStatus("Loading 2026 M8a Nitrate plume overlay…");
        const [{ parseTier1Buffer, decodeRunsIntoScratch }, resp] = await Promise.all([
          import("./valley_plumes.js"),
          fetch(appUrl("data/valley_plumes_2026_init.bin")),
        ]);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const buf = await resp.arrayBuffer();
        const t1 = parseTier1Buffer(buf);
        // Nitrate (id="nitrate" / cid=0), holistic track (tid=1 includes septic buildout),
        // taking max(L1 shallow, WS well-screen) so both shallow septic & well-screen plumes show clearly.
        const meta = t1.contamMeta.find((m) => m.id === "nitrate") || t1.contamMeta[0];
        const cid = meta ? meta.cid : 0;
        const track = t1.nTracks > 1 ? 1 : 0;
        const wsH = Math.min(3, t1.nHorizons - 1);
        const slotL1 = (cid * t1.nHorizons + 0) * t1.nTracks + track;
        const slotWS = (cid * t1.nHorizons + wsH) * t1.nTracks + track;
        const scratchL1 = new Uint8Array(t1.nPix);
        const scratchWS = new Uint8Array(t1.nPix);
        if (t1.tocLens[slotL1] > 0 && t1.tocRuns[slotL1] > 0) {
          decodeRunsIntoScratch(
            t1.bytes,
            t1.tocBase + t1.tocOffsets[slotL1],
            t1.tocLens[slotL1],
            t1.tocRuns[slotL1],
            scratchL1
          );
        }
        if (t1.tocLens[slotWS] > 0 && t1.tocRuns[slotWS] > 0) {
          decodeRunsIntoScratch(
            t1.bytes,
            t1.tocBase + t1.tocOffsets[slotWS],
            t1.tocLens[slotWS],
            t1.tocRuns[slotWS],
            scratchWS
          );
        }

        const canvas = document.createElement("canvas");
        canvas.width = t1.nx;
        canvas.height = t1.ny;
        const ctx = canvas.getContext("2d");
        const img = ctx.createImageData(t1.nx, t1.ny);
        const data = img.data;
        const lut = meta?.tables?.qToConc;

        for (let p = 0; p < t1.nPix; p++) {
          if (t1.activeMap[p] < 0) continue;
          const q = Math.max(scratchL1[p], scratchWS[p]);
          if (q === 0) continue;
          const conc = lut ? lut[q] : 0;
          if (conc < 0.5) continue;
          const off = p * 4;
          if (conc >= 10.0) {
            data[off] = 158;
            data[off + 1] = 24;
            data[off + 2] = 42;
            data[off + 3] = 225;
          } else if (conc >= 2.0) {
            data[off] = 204;
            data[off + 1] = 68;
            data[off + 2] = 24;
            data[off + 3] = 185;
          } else {
            data[off] = 224;
            data[off + 1] = 128;
            data[off + 2] = 42;
            data[off + 3] = 125;
          }
        }
        ctx.putImageData(img, 0, 0);
        nitrateImageCache = {
          url: canvas.toDataURL("image/png"),
          bounds: [
            [t1.latSE, t1.lonNW],
            [t1.latNW, t1.lonSE],
          ],
        };
      }
      if (!state.overlays.nitrate) return;
      if (!nitrateOverlayLayer) {
        nitrateOverlayLayer = L.imageOverlay(nitrateImageCache.url, nitrateImageCache.bounds, {
          pane: "gwPane",
          opacity: 0.72,
          interactive: false,
        });
      }
      if (!map.hasLayer(nitrateOverlayLayer)) {
        nitrateOverlayLayer.addTo(map);
      }
      refreshLayerVisibility();
    } catch (err) {
      setMapStatus(`Nitrate plume unavailable: ${err.message}`);
    }
  }

  async function refreshWellsOverlay() {
    if (!map || !window.L || !wellsOverlayGroup) return;
    const L = window.L;
    wellsOverlayGroup.clearLayers();
    if (!state.overlays.wells) return;

    try {
      if (!wellsDocCache) {
        setMapStatus("Loading post-inventory DOM wells…");
        const resp = await fetch(appUrl("data/wells.geojson"));
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        wellsDocCache = await resp.json();
      }
      let cnt = 0;
      for (const f of wellsDocCache.features || []) {
        const p = f.properties || {};
        const uses = String(p.uses || "").toUpperCase();
        if (!uses.includes("DOM")) continue;
        const pd = String(p.priority_date || "");
        const yr = pd.length >= 4 ? Number(pd.slice(0, 4)) : 0;
        const coords = f.geometry?.coordinates;
        if (!Array.isArray(coords) || coords.length < 2) continue;
        const lon = Number(coords[0]);
        const lat = Number(coords[1]);
        const cutoff = lon < -110.81 && lat >= 43.38 ? 2015 : 2018;
        if (yr <= cutoff) continue;
        cnt++;
        const m = L.circleMarker([lat, lon], {
          pane: "wellsPane",
          renderer: wellsRenderer,
          radius: 3.2,
          color: "#ffffff",
          weight: 0.9,
          fillColor: "#2c5d7c",
          fillOpacity: 0.9,
        });
        const depthStr = p.total_depth_ft != null ? `${fmtNum(p.total_depth_ft, 0)} ft` : "depth n/a";
        m.bindTooltip(esc(`DOM well (${yr}) · ${depthStr}`), { direction: "top", offset: [0, -4] });
        wellsOverlayGroup.addLayer(m);
      }
      const cntEl = rootEl.querySelector("#ww-count-wells");
      if (cntEl) cntEl.textContent = fmtNum(cnt, 0);
      refreshLayerVisibility();
    } catch (err) {
      setMapStatus(`Wells overlay unavailable: ${err.message}`);
    }
  }

  function clearSelectionHighlight() {
    if (highlightMarker && map) {
      map.removeLayer(highlightMarker);
      highlightMarker = null;
    }
    if (selectedPolyOutline && map) {
      map.removeLayer(selectedPolyOutline);
      selectedPolyOutline = null;
    }
  }

  function renderInspectorCard({
    badgeText,
    badgeColor,
    title,
    subtitle,
    rows,
    dtwFt,
    gapNote,
    lat,
    lon,
  }) {
    const slot = rootEl?.querySelector("#ww-inspector-slot");
    if (!slot) return;
    const dtwInfo = classifyDtwRisk(dtwFt);
    const coordStr = `${Number(lat).toFixed(5)}, ${Number(lon).toFixed(5)}`;

    slot.innerHTML = `
      <div class="ww-inspector-card">
        <div class="ww-inspector-head">
          <div>
            <span class="ww-class-badge" style="background:${esc(badgeColor)};">${esc(badgeText)}</span>
            <h3 class="ww-inspector-title">${esc(title)}</h3>
            <p class="ww-inspector-sub">${esc(subtitle)}</p>
          </div>
          <button type="button" id="ww-close-inspector" class="btn-text" aria-label="Close selected parcel card">Close</button>
        </div>

        <dl class="ww-inspector-grid num">
          ${rows
            .map(
              ([k, v]) => `
            <div class="ww-inspector-kv">
              <dt>${esc(k)}</dt>
              <dd>${esc(v)}</dd>
            </div>`
            )
            .join("")}
        </dl>

        <div class="ww-dtw-pill" style="border-left-color:${esc(dtwInfo.color)};">
          <div class="ww-dtw-pill-head">
            <span class="ww-dtw-pill-label">M8a Depth to Water</span>
            <strong class="num" style="color:${esc(dtwInfo.color)};">${
              dtwFt !== null && dtwFt !== undefined ? `${fmtNum(dtwFt, 1)} ft · ${esc(dtwInfo.badge)}` : esc(dtwInfo.badge)
            }</strong>
          </div>
          <p class="ww-dtw-pill-note">${esc(dtwInfo.note)}</p>
        </div>

        ${gapNote ? `<p class="ww-gap-note">${esc(gapNote)}</p>` : ""}

        <div class="ww-coord-row">
          <span class="ww-coord-label">Centroid</span>
          <code class="ww-coord-val num">${esc(coordStr)}</code>
          <button type="button" id="ww-btn-copy-coord" class="ww-copy-icon-btn" title="Copy coordinates" aria-label="Copy centroid coordinates ${esc(coordStr)}">
            ${COPY_ICON_SVG}
          </button>
        </div>

        <div class="ww-inspector-links">
          <button type="button" id="ww-act-testing" class="btn-link">Check Well Testing Here →</button>
          <button type="button" id="ww-act-explorer" class="btn-link">Open in Full Explorer →</button>
        </div>
      </div>
    `;

    slot.classList.remove("is-hidden");
    slot.scrollIntoView({ behavior: "smooth", block: "nearest" });

    slot.querySelector("#ww-close-inspector")?.addEventListener("click", () => {
      state.sel = null;
      clearSelectionHighlight();
      slot.classList.add("is-hidden");
      slot.innerHTML = "";
      emitStateChange();
    });

    slot.querySelector("#ww-btn-copy-coord")?.addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      const ok = await copyTextToClipboard(coordStr);
      if (ok && btn) {
        btn.innerHTML = CHECK_ICON_SVG;
        btn.classList.add("is-copied");
        setTimeout(() => {
          btn.innerHTML = COPY_ICON_SVG;
          btn.classList.remove("is-copied");
        }, 1600);
      }
    });

    slot.querySelector("#ww-act-testing")?.addEventListener("click", () => {
      if (typeof onOpenWellTesting === "function") {
        onOpenWellTesting({ lat: Number(lat), lon: Number(lon) });
      } else {
        window.location.hash = `#well-testing?lat=${Number(lat).toFixed(5)}&lon=${Number(lon).toFixed(5)}`;
      }
    });

    slot.querySelector("#ww-act-explorer")?.addEventListener("click", () => {
      if (typeof onOpenExplorerAt === "function") {
        onOpenExplorerAt({
          lat: Number(lat),
          lon: Number(lon),
          zoom: 15,
          contaminants: ["nitrate"],
        });
      } else {
        window.location.hash = `#explore?c=${Number(lat).toFixed(4)},${Number(lon).toFixed(4)}&z=15&contams=nitrate`;
      }
    });
  }

  function selectPolygonFeature(feature, latlng) {
    if (!feature) return;
    const p = feature.properties || {};
    const pt = latlng || getFeatureCenterLatLng(feature);
    if (!pt) return;

    state.sel = `p:${p.i}`;
    clearSelectionHighlight();
    if (map && window.L) {
      highlightMarker = createHighlightMarker(window.L, map, pt, 8);
      if (feature.geometry.type !== "Point") {
        selectedPolyOutline = window.L
          .geoJSON(feature, {
            pane: "gaugesPane",
            style: { color: "#1d2320", weight: 2.5, fillOpacity: 0.08, interactive: false },
          })
          .addTo(map);
      }
    }

    const meta = WW_TREATMENT_META[p.t] || WW_TREATMENT_META.Unknown;
    const subAreas = polygonsDoc?.meta?.sub_areas || summaryDoc?.sub_areas || [];
    const saName = subAreas[p.sa] || "Teton County";
    const sideLabel = p.s === "west" ? "West Bank (2015 survey)" : "Valley East (2018 survey)";
    const kindLabel =
      p.k === "point"
        ? "Condo / Unit Point"
        : p.k === "sub-parcel"
          ? "Sub-Parcel Footprint"
          : "Parcel Polygon";

    const rows = [
      ["Sub-Area", saName],
      ["Survey", `${p.y} · ${p.s === "west" ? "West" : "East"}`],
      ["Parcel Area", p.ac > 0 ? `${fmtNum(p.ac, 2)} ac` : "< 0.01 ac"],
      ["Nearest Public Sewer", p.t === "Public" ? "0 m (connected)" : `${fmtNum(p.sd, 0)} m`],
      ["Geometry Kind", kindLabel],
      ["E-911 Addresses", p.an ? `${fmtNum(p.an, 0)} on parcel` : "0 in polygon"],
    ];
    if (p.wn) {
      rows.push(["Post-Inventory DOM Wells", `${fmtNum(p.wn, 0)} drilled > ${p.y}`]);
    }

    renderInspectorCard({
      badgeText: meta.label,
      badgeColor: meta.fill,
      title: meta.fullLabel,
      subtitle: `${saName} · ${sideLabel}`,
      rows,
      dtwFt: p.dtw ?? null,
      gapNote: p.g ? GAP_FLAG_DESCRIPTIONS[p.g] || "" : meta.note,
      lat: pt[0],
      lon: pt[1],
    });

    // On mobile phones, gently open rail so user sees the inspector card
    if (typeof window !== "undefined" && window.innerWidth < 760) {
      setMobileDrawerOpen(true);
    }
    emitStateChange();
  }

  function selectOutsideGapPoint(idx, row) {
    const [lon, lat, saIdx, inHull, hasWell, dtwFt] = row;
    state.sel = `o:${idx}`;
    clearSelectionHighlight();
    if (map && window.L) {
      highlightMarker = createHighlightMarker(window.L, map, [lat, lon], 9);
    }

    const subAreas = summaryDoc?.sub_areas || [];
    const saName = subAreas[saIdx] || "Teton County";
    const hullText = inHull
      ? "Inside 2018 survey convex hull (unmapped hillside / bench pocket)"
      : "Outside 2015/2018 survey footprint";

    renderInspectorCard({
      badgeText: inHull ? "Unmapped Pocket" : "Outside Survey Box",
      badgeColor: inHull ? "#6b5b73" : "#a84a28",
      title: "Unmapped Improved Parcel (Likely Septic)",
      subtitle: `${saName} · >100 m from any 2015/2018 wastewater polygon`,
      rows: [
        ["Sub-Area", saName],
        ["Survey Footprint", inHull ? "Inside-hull pocket" : "Outside convex hull"],
        ["Assessor Status", "Improved (impsval > 0)"],
        ["Sewer District", "Outside OJ / 4A / 4B / 1D"],
        ["DOM Well <= 100 m", hasWell ? "Yes (WSEO record)" : "None within 100 m"],
        ["Record Privacy", "Zero PII (centroid only)"],
      ],
      dtwFt,
      gapNote: `${hullText}. Deduplicated by unique assessor parcel outside municipal and improvement sewer districts (incl. Spring Creek ISD 1D).`,
      lat,
      lon,
    });

    if (typeof window !== "undefined" && window.innerWidth < 760) {
      setMobileDrawerOpen(true);
    }
    emitStateChange();
  }

  function renderRailSummary() {
    if (!summaryDoc || !rootEl) return;
    const m = formatGapSummaryMetrics(summaryDoc);

    // Headline reconciliation strip
    const recEl = rootEl.querySelector("#ww-reconcile-strip");
    if (recEl) {
      recEl.innerHTML = `
        <div class="ww-rec-row">
          <div class="ww-rec-stat">
            <span class="ww-rec-val">${fmtNum(m.mappedSeptic, 0)}</span>
            <span class="ww-rec-lbl">Mapped 2015/2018</span>
          </div>
          <span class="ww-rec-arrow" aria-hidden="true">→</span>
          <div class="ww-rec-stat ww-rec-stat-accent">
            <span class="ww-rec-val">~${esc(m.estRangeText)}</span>
            <span class="ww-rec-lbl">Est. Countywide</span>
          </div>
        </div>
        <p class="ww-rec-sub">${esc(m.trihydroCompareText)}</p>
      `;
    }

    // 4 clickable gap filter cards
    const cardsHost = rootEl.querySelector("#ww-gap-cards");
    if (cardsHost) {
      const order = ["vacant_built", "outside_survey", "unknown_likely", "multi_addr"];
      cardsHost.innerHTML = order
        .map((id) => {
          const c = m.cards[id];
          const isAct = state.gap === id;
          return `
            <button type="button" class="ww-gap-card${isAct ? " is-active" : ""}" data-ww-gap="${esc(id)}" aria-pressed="${isAct}">
              <span class="ww-gap-card-title">${esc(c.title)}</span>
              <span class="ww-gap-card-val num">${esc(c.headline)} <span class="ww-gap-card-unit">${esc(c.unit)}</span></span>
              <span class="ww-gap-card-detail">${esc(c.detail)}</span>
            </button>
          `;
        })
        .join("");

      cardsHost.onclick = (ev) => {
        const btn = ev.target.closest?.("button[data-ww-gap]");
        if (!btn) return;
        const nextGap = btn.getAttribute("data-ww-gap");
        state.gap = state.gap === nextGap ? "all" : nextGap;
        syncGapCardUI();
        refreshLayerVisibility();
        emitStateChange();
      };
    }

    // Sub-area breakdown table
    const tblWrap = rootEl.querySelector("#ww-subarea-table-wrap");
    if (tblWrap) {
      tblWrap.innerHTML = `
        <table class="ww-table num">
          <thead>
            <tr>
              <th>Community</th>
              <th>Mapped</th>
              <th>Outside</th>
              <th>Vacant+</th>
            </tr>
          </thead>
          <tbody>
            ${m.subAreaRows
              .map(
                (r) => `
              <tr>
                <td>${esc(r.name)}</td>
                <td>${fmtNum(r.mapped_septic, 0)}</td>
                <td>${fmtNum(r.outside_unsewered, 0)}</td>
                <td>${fmtNum(r.vacant_built_unsewered, 0)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
    }

    // Treatment class checkboxes + counts + median DTW badges
    const clsHost = rootEl.querySelector("#ww-class-list");
    if (clsHost) {
      const counts = summaryDoc.inventory?.class_counts || {};
      clsHost.innerHTML = WW_TREATMENT_ORDER.map((cls) => {
        const meta = WW_TREATMENT_META[cls];
        const cnt = counts[cls] || 0;
        const dtwStats = m.dtwByClass[cls];
        const med = dtwStats && dtwStats.median_ft != null ? `${fmtNum(dtwStats.median_ft, 1)} ft` : null;
        const checked = state.classes.has(cls);
        return `
          <label class="layer-row ww-class-row">
            <input type="checkbox" data-ww-cls="${esc(cls)}" ${checked ? "checked" : ""}>
            <span class="ww-poly-swatch" style="background:${esc(meta.fill)};border-color:${esc(meta.stroke)};" aria-hidden="true"></span>
            <span class="layer-label">${esc(meta.label)}</span>
            ${med ? `<span class="ww-dtw-badge num" title="Median M8a depth to water">${esc(med)}</span>` : ""}
            <span class="layer-count num">${fmtNum(cnt, 0)}</span>
          </label>
        `;
      }).join("");

      clsHost.onchange = (ev) => {
        const cb = ev.target.closest?.("input[data-ww-cls]");
        if (!cb) return;
        const cls = cb.getAttribute("data-ww-cls");
        if (cb.checked) state.classes.add(cls);
        else state.classes.delete(cls);
        if (state.gap !== "all") {
          state.gap = "all";
          syncGapCardUI();
        }
        refreshLayerVisibility();
        emitStateChange();
      };
    }

    // Update overlay badge counts
    const outCnt = rootEl.querySelector("#ww-count-outside");
    if (outCnt) outCnt.textContent = fmtNum(summaryDoc.gaps?.outside_survey?.total_unsewered_improved ?? 0, 0);

    const shallowSepCnt =
      Number(m.dtwByClass.All_Mapped_Septic?.le_8ft_count ?? 0) +
      Number(m.dtwByClass.Unknown?.le_8ft_count ?? 0);
    const shCnt = rootEl.querySelector("#ww-count-shallow");
    if (shCnt) shCnt.textContent = fmtNum(shallowSepCnt, 0);

    // Sources list
    const srcEl = rootEl.querySelector("#ww-sources-list");
    if (srcEl) {
      srcEl.innerHTML = m.sources
        .map(
          (src) => `
          <li>
            <a href="${esc(src.url)}" target="_blank" rel="noopener">${esc(src.label)}</a>
            <span class="ww-src-agency"> — ${esc(src.agency)}</span>
          </li>`
        )
        .join("");
    }
  }

  function syncGapCardUI() {
    rootEl?.querySelectorAll("button[data-ww-gap]").forEach((btn) => {
      const act = btn.getAttribute("data-ww-gap") === state.gap;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", String(act));
    });
    rootEl?.querySelector("#ww-btn-clear-gap")?.classList.toggle("is-hidden", state.gap === "all");
  }

  function syncClassCheckboxesUI() {
    rootEl?.querySelectorAll("input[data-ww-cls]").forEach((cb) => {
      const cls = cb.getAttribute("data-ww-cls");
      cb.checked = state.classes.has(cls);
    });
  }

  async function ensureDataLoaded() {
    if (dataLoaded || loading) return;
    loading = true;
    setMapStatus("Loading 12,334 wastewater polygons & gap summary…");
    try {
      const [polyResp, sumResp] = await Promise.all([
        fetch(appUrl("data/wastewater_polygons.geojson")),
        fetch(appUrl("data/wastewater_gap_summary.json")),
      ]);
      if (!polyResp.ok) throw new Error(`wastewater_polygons.geojson HTTP ${polyResp.status}`);
      if (!sumResp.ok) throw new Error(`wastewater_gap_summary.json HTTP ${sumResp.status}`);
      [polygonsDoc, summaryDoc] = await Promise.all([polyResp.json(), sumResp.json()]);
      dataLoaded = true;
      renderRailSummary();
      buildDataLayers();
      if (pendingHydrate) {
        applyStateNow(pendingHydrate);
        pendingHydrate = null;
      } else {
        syncGapCardUI();
        syncClassCheckboxesUI();
        if (state.overlays.nitrate) refreshNitrateOverlay();
        if (state.overlays.wells) refreshWellsOverlay();
      }
    } catch (err) {
      setMapStatus(`Could not load wastewater datasets: ${err.message}`);
    } finally {
      loading = false;
    }
  }

  function applyStateNow(next) {
    if (!next || typeof next !== "object") return;
    suppressNotify = true;
    try {
      if (Array.isArray(next.cls) && next.cls.length) {
        const valid = next.cls.filter((c) => WW_TREATMENT_ORDER.includes(c));
        if (valid.length) state.classes = new Set(valid);
      } else if (next.cls === null) {
        state.classes = new Set(WW_TREATMENT_ORDER);
      }
      if (next.gap && WW_GAP_MODES.includes(next.gap)) {
        state.gap = next.gap;
      }
      if (next.sa && WW_SUB_AREA_BOUNDS[next.sa]) {
        state.sa = next.sa;
        const saSel = rootEl?.querySelector("#ww-select-subarea");
        if (saSel) saSel.value = state.sa;
      }
      if (Array.isArray(next.ov)) {
        state.overlays.outside = next.ov.includes("outside");
        state.overlays.shallow = next.ov.includes("shallow");
        state.overlays.nitrate = next.ov.includes("nitrate");
        state.overlays.wells = next.ov.includes("wells");
        const setCb = (id, v) => {
          const el = rootEl?.querySelector(id);
          if (el) el.checked = Boolean(v);
        };
        setCb("#ww-ov-outside", state.overlays.outside);
        setCb("#ww-ov-shallow", state.overlays.shallow);
        setCb("#ww-ov-nitrate", state.overlays.nitrate);
        setCb("#ww-ov-wells", state.overlays.wells);
      }
      if (next.bm) {
        setBasemap(next.bm);
      }
      if (next.center && Number.isFinite(next.center.lat) && Number.isFinite(next.center.lon)) {
        state.center = { lat: next.center.lat, lon: next.center.lon };
      }
      if (Number.isFinite(next.zoom)) {
        state.zoom = next.zoom;
      }
      if (map) {
        if (next.center || Number.isFinite(next.zoom)) {
          map.setView([state.center.lat, state.center.lon], state.zoom, { animate: false });
        } else if (next.sa && next.sa !== "all") {
          const spec = WW_SUB_AREA_BOUNDS[next.sa];
          if (spec) map.setView(spec.center, spec.zoom, { animate: false });
        }
      }

      syncGapCardUI();
      syncClassCheckboxesUI();

      if (dataLoaded) {
        refreshLayerVisibility();
        refreshOutsideGapLayer();
        refreshShallowHighlightLayer();
        refreshNitrateOverlay();
        refreshWellsOverlay();

        if (next.sel && featureById.has(next.sel)) {
          const item = featureById.get(next.sel);
          if (next.sel.startsWith("p:")) {
            selectPolygonFeature(item.feature, item.center);
          } else if (next.sel.startsWith("o:")) {
            selectOutsideGapPoint(item.idx, item.row);
          }
        }
      }
    } finally {
      suppressNotify = false;
    }
  }

  function applyState(next) {
    if (!initialized || !dataLoaded) {
      pendingHydrate = { ...(pendingHydrate || {}), ...(next || {}) };
    }
    if (initialized) {
      applyStateNow(next);
    }
  }

  function activate(hydrated = null) {
    active = true;
    if (!initialized) {
      initialized = true;
      buildShell();
      initMap();
    }
    if (hydrated) {
      applyState(hydrated);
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
    if (cleanupPointerGuards) {
      cleanupPointerGuards();
      cleanupPointerGuards = null;
    }
    if (cleanupSubnav) {
      cleanupSubnav();
      cleanupSubnav = null;
    }
    if (map) {
      map.remove();
      map = null;
    }
  }

  return {
    activate,
    deactivate,
    applyState,
    getState,
    destroy,
    isActive: () => active,
  };
}
