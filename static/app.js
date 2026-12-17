// Main ES module entry point for Teton County Water Explorer (4-Tab Unified Architecture)

import {
  FOCUS_AREAS,
  copyTextToClipboard,
  createMemoLoader,
  esc,
  fetchJson,
  fmtTimestamp,
  formatLatLonDecimal,
  showToast,
} from "./shared.js";
import {
  CAPTURE_PRESET_COORDS,
  LAB_DEFAULT_COORDS,
  buildShareUrl,
  parseUrlHash,
  serializeUrlState,
} from "./url_state.js";
import {
  createFlowReadout,
  renderGeologyLegend,
  renderWellsSummary,
} from "./flow_readout.js";
import { createWaterMap } from "./map.js";
import { createInspector } from "./inspector.js";
import { renderHomePage } from "./home.js";
import { createWikiView } from "./wiki.js";
import { createWellTestingView } from "./well_testing.js";
import { mountDocsSubnav } from "./docs_subnav.js";
import { createDataSourcesView } from "./data_sources.js";
import { createModelTestingView } from "./model_testing.js";
import { createStreamflowView } from "./streamflow.js";
import { createSiteSearch } from "./site_search.js";
import { isLightboxOpen } from "./lightbox.js";
import {
  AMMONIA_HAZARD_BAND_TIERS,
  HAZARD_BAND_TIERS,
  createValleyPlumesController,
  getHazardBandSpecs,
} from "./valley_plumes.js";
import { createVerifiedSourcesLayer } from "./verified_sources.js";
import {
  buildDrinkingWellIndex,
  createFlowStore,
  loadFlowField,
} from "./flow_model.js";
import { FLOW_3D_LEVELS, loadFlowField3D } from "./flow_model_3d.js";
import { attachFlowPlaybackClock, mountFlowTimeline } from "./flow_controls.js";
import { createMapFlowOverlay } from "./flow_overlay.js";
import {
  CAPTURE_DEPTH_PRESETS,
  CAPTURE_LOCATION_PRESETS,
  CAPTURE_TIERS,
  createCaptureZoneAnalysis,
  createCaptureZoneOverlay,
  evaluateUpgradientSources,
} from "./capture_zone.js";
import { evaluateCaptureWaterQuality } from "./capture_water_quality.js";

const $ = (id) => document.getElementById(id);

const PHONE_MEDIA_QUERY = "(max-width: 759px)";
const VALID_VIEWS = [
  "home",
  "explore",
  "wells3d",
  "wiki",
  "testing",
  "data-sources",
  "model-testing",
  "testing-targets",
  "streamflow",
  "wastewater",
];
const PLUME_IDS = ["nitrate", "pfas", "ammonia", "benzene", "pesticides", "ecoli"];

const SCENARIO_EXPLORE_PRESETS = {
  jac_pfas: {
    contaminants: ["pfas"],
    focusArea: "all",
    center: [-110.737, 43.603],
    zoom: 12,
    flowScenarioId: "jac_pfas",
  },
  tvwsd_uic: {
    contaminants: ["nitrate"],
    focusArea: "fish_creek",
    center: [-110.8279, 43.5828],
    zoom: 13,
    flowScenarioId: "tvwsd_uic",
  },
  apwsd_uic: {
    contaminants: ["nitrate"],
    focusArea: "fish_creek",
    center: [-110.83946, 43.52522],
    zoom: 13,
    flowScenarioId: "apwsd_uic",
  },
  wilson_septic: {
    contaminants: ["nitrate"],
    focusArea: "wilson_fall_creek",
    center: [-110.8755, 43.4998],
    zoom: 13,
    flowScenarioId: "wilson_septic",
  },
  wilson_edmiston_ecoli: {
    contaminants: ["ecoli"],
    focusArea: "wilson_fall_creek",
    center: [-110.87424, 43.49986],
    zoom: 14,
    flowScenarioId: "wilson_edmiston_ecoli",
  },
  evans_mhp: {
    contaminants: ["nitrate"],
    focusArea: "flat_creek",
    center: [-110.74402, 43.37647],
    zoom: 13,
    flowScenarioId: "evans_mhp",
  },
  hoback_septic: {
    contaminants: ["nitrate"],
    focusArea: "hoback",
    center: [-110.7295, 43.3245],
    zoom: 13,
    flowScenarioId: "hoback_septic",
  },
  pub_place: {
    contaminants: ["nitrate", "ammonia"],
    focusArea: "flat_creek",
    center: [-110.77593, 43.42017],
    zoom: 13,
    flowScenarioId: "pub_place",
  },
  jackson_wwtp: {
    contaminants: ["ammonia", "nitrate"],
    focusArea: "flat_creek",
    center: [-110.77566, 43.39834],
    zoom: 13,
    flowScenarioId: "jackson_wwtp",
  },
  wwtp_lagoon: {
    contaminants: ["ammonia", "nitrate"],
    focusArea: "flat_creek",
    center: [-110.77566, 43.39834],
    zoom: 13,
    flowScenarioId: "jackson_wwtp",
  },
  northern_south_park: {
    contaminants: ["nitrate"],
    focusArea: "flat_creek",
    center: [-110.795, 43.455],
    zoom: 13,
    flowScenarioId: "northern_south_park",
  },
  mogul_benzene: {
    contaminants: ["benzene"],
    focusArea: "jackson",
    center: [-110.76298, 43.48271],
    zoom: 14,
    flowScenarioId: "mogul_benzene",
  },
  wilson_gas: {
    contaminants: ["benzene"],
    focusArea: "wilson_fall_creek",
    center: [-110.876, 43.4979],
    zoom: 15,
    flowScenarioId: "wilson_septic",
  },
  elk_refuge_ecoli: {
    contaminants: ["ecoli"],
    focusArea: "flat_creek",
    center: [-110.7449, 43.4815],
    zoom: 14,
    flowScenarioId: null,
  },
};

const USGS_LIVE_OGC_URL =
  "https://api.waterdata.usgs.gov/ogcapi/v0/collections/latest-continuous/items?bbox=-111.06,43.25,-110.50,43.68&limit=500&f=json";

const USGS_PARAM_META = {
  "00060": ["Discharge", "ft³/s"],
  "00065": ["Gage height", "ft"],
  "00010": ["Water temperature", "°C"],
  "00095": ["Specific conductance", "µS/cm"],
  "00300": ["Dissolved oxygen", "mg/L"],
  "00400": ["pH", "s.u."],
  "63680": ["Turbidity", "FNU"],
  "72019": ["Depth to water", "ft bls"],
  "00045": ["Precipitation", "in"],
  "99133": ["Nitrate + nitrite", "mg/L as N"],
  "00020": ["Air temperature", "°C"],
  "00055": ["Stream velocity", "ft/s"],
  "62611": ["Groundwater level NAVD88", "ft"],
};

const TETON_CENSUS_POP = [
  [1915, 1500],
  [1920, 1600],
  [1927, 1900],
  [1930, 2003],
  [1940, 2543],
  [1950, 2593],
  [1960, 3062],
  [1970, 4823],
  [1979, 8900],
  [1980, 9355],
  [1990, 11172],
  [1996, 15600],
  [2000, 18251],
  [2010, 21294],
  [2020, 23331],
  [2026, 23600],
  [2036, 25400],
];

const FALLBACK_ERA_MILESTONES = [
  { start: 1915, end: 1915, text: "Homesteads & National Elk Refuge era" },
  { start: 1916, end: 1918, text: "Jackson Lake Dam enlarged — Snake River regulated" },
  { start: 1919, end: 1926, text: "First Town of Jackson sewer discharges to Flat Creek" },
  { start: 1927, end: 1927, text: "Kelly Flood resets Gros Ventre fan" },
  { start: 1928, end: 1933, text: "Post-Kelly Flood ranching & Flat Creek sewer era" },
  { start: 1934, end: 1940, text: "Dust Bowl drought — low Snake River snowpack" },
  { start: 1941, end: 1945, text: "Jackson Hole Airport opens (no AFFF yet)" },
  { start: 1946, end: 1949, text: "Postwar 2,4-D & DDT ranch/ag era begins" },
  { start: 1950, end: 1958, text: "Grand Teton National Park expanded to valley floor" },
  { start: 1959, end: 1963, text: "USACE 24.5-mi Snake River levee buildout (1959–64)" },
  { start: 1964, end: 1964, text: "USACE levees complete · Jackson Hole Golf opens" },
  { start: 1965, end: 1968, text: "Teton Village opens; West Bank buildout starts" },
  { start: 1969, end: 1971, text: "TVWSD Class V UIC online in Teton Village" },
  { start: 1972, end: 1977, text: "DDT ban · The Aspens & APWSD UIC online" },
  { start: 1978, end: 1978, text: "South Park WWTP lagoons & sewered Rafter J online" },
  { start: 1979, end: 1986, text: "JAC AFFF PFAS starts · South Park WWTP online" },
  { start: 1987, end: 1994, text: "Teton Pines opens · valley UST leak peak" },
  { start: 1995, end: 1997, text: "Pub Place nitrate climb · pre-1998 UST era" },
  { start: 1998, end: 2003, text: "Federal UST upgrade deadline · tank replacements" },
  { start: 2004, end: 2009, text: "Golf & suburban West Bank / South Park buildout" },
  { start: 2010, end: 2022, text: "Modern monitoring era · active WDEQ/USGS tracking" },
  { start: 2023, end: 2023, text: "JAC purges AFFF to F3 foam (Oct 2023)" },
  { start: 2024, end: 2025, text: "Wilson Gas LUST resolved (2024) · Pub Place 14.8 mg/L" },
  { start: 2026, end: 2026, text: "" },
];

function estimateTetonPopulation(year) {
  const yr = Number(year) || 2026;
  if (yr <= TETON_CENSUS_POP[0][0]) return TETON_CENSUS_POP[0][1];
  const last = TETON_CENSUS_POP[TETON_CENSUS_POP.length - 1];
  if (yr >= last[0]) return last[1];
  for (let i = 0; i < TETON_CENSUS_POP.length - 1; i++) {
    const [y0, p0] = TETON_CENSUS_POP[i];
    const [y1, p1] = TETON_CENSUS_POP[i + 1];
    if (yr >= y0 && yr <= y1) {
      const frac = y1 > y0 ? (yr - y0) / (y1 - y0) : 0;
      const raw = p0 + frac * (p1 - p0);
      return Math.round(raw / 100) * 100;
    }
  }
  return 23600;
}

function getEraMilestoneText(year, summary) {
  const yr = Math.round(Number(year) || 2026);
  const src = summary?.era_milestones;

  if (Array.isArray(src) && src.length) {
    // Prefer exact year match, then range match, then most recent milestone <= yr
    let rangeHit = null;
    let prevHit = null;
    for (const item of src) {
      if (!item || typeof item !== "object") continue;
      const text = String(item.caption || item.headline || item.label || item.text || item.note || "").trim();
      if (!text) continue;
      const itemYr = item.year != null ? Math.round(Number(item.year)) : null;
      const sYr = item.start_year != null ? Math.round(Number(item.start_year)) : itemYr;
      const eYr = item.end_year != null ? Math.round(Number(item.end_year)) : itemYr;
      if (itemYr === yr) return text;
      if (sYr != null && eYr != null && yr >= sYr && yr <= eYr) {
        rangeHit = text;
      } else if (sYr != null && sYr <= yr) {
        if (!prevHit || sYr >= prevHit.year) prevHit = { year: sYr, text };
      }
    }
    if (rangeHit) return rangeHit;
    if (prevHit && yr < 2026) return prevHit.text;
  } else if (src && typeof src === "object") {
    const exact = src[String(yr)] ?? src[yr];
    if (typeof exact === "string" && exact.trim()) return exact.trim();
    if (exact && typeof exact === "object") {
      const t = String(exact.caption || exact.headline || exact.label || exact.text || exact.note || "").trim();
      if (t) return t;
    }
  }

  for (const m of FALLBACK_ERA_MILESTONES) {
    if (yr >= m.start && yr <= m.end) return m.text;
  }
  return "";
}

function isPhoneViewport() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia(PHONE_MEDIA_QUERY).matches;
}

function normalizeSiteKey(rawId) {
  return String(rawId || "").trim().replace(/^USGS-/i, "");
}

function normalizeUsgsSnapshot(raw) {
  if (!raw || typeof raw !== "object") {
    return { source: "snapshot", fetched_at: "", sites: [] };
  }
  if (Array.isArray(raw.sites)) {
    return { source: raw.source || "snapshot", fetched_at: raw.fetched_at || "", sites: raw.sites };
  }
  const sites = [];
  for (const [mlid, st] of Object.entries(raw.stations || {})) {
    const coords = st?.coords;
    if (!Array.isArray(coords) || coords.length < 2) continue;
    const siteId = normalizeSiteKey(mlid);
    const readings = {};
    let latestTime = "";
    for (const r of Array.isArray(st.readings) ? st.readings : []) {
      const code = String(r.param_code || r.parameter_code || "");
      if (!code) continue;
      const meta = USGS_PARAM_META[code] || [code, ""];
      readings[code] = {
        parameter_code: code,
        label: r.label || r.parameter || meta[0],
        parameter: r.label || r.parameter || meta[0],
        value: r.value,
        unit: r.unit || meta[1],
        time: r.time || "",
      };
      if (r.time && r.time > latestTime) latestTime = r.time;
    }
    sites.push({
      site_id: siteId,
      monitoring_location_id: mlid,
      name: st.name || mlid,
      lat: coords[1],
      lon: coords[0],
      site_type: st.site_type || "Stream",
      readings,
      latest_time: latestTime,
      url: `https://waterdata.usgs.gov/monitoring-location/${siteId}/`,
    });
  }
  return { source: "snapshot", fetched_at: raw.fetched_at || "", sites };
}

function mergeUsgsOgcDirect(ogcPayload, snapshotPayload) {
  const features = Array.isArray(ogcPayload?.features) ? ogcPayload.features : [];
  const snapSites = Array.isArray(snapshotPayload?.sites) ? snapshotPayload.sites : [];
  const snapByKey = new Map(snapSites.map((s) => [normalizeSiteKey(s.site_id || s.monitoring_location_id), s]));
  const sitesByKey = new Map();

  for (const feat of features) {
    if (!feat || typeof feat !== "object") continue;
    const props = feat.properties || {};
    const mlidRaw = String(props.monitoring_location_id || "").trim();
    const key = normalizeSiteKey(mlidRaw);
    if (!key) continue;
    const mlid = /^USGS-/i.test(mlidRaw) ? mlidRaw : `USGS-${key}`;
    const pcode = String(props.parameter_code || "").trim();
    if (!pcode) continue;
    const val = Number(props.value);
    if (props.value === null || props.value === "" || !Number.isFinite(val)) continue;

    const coords = Array.isArray(feat.geometry?.coordinates) ? feat.geometry.coordinates : null;
    const lon = coords && coords.length >= 2 && Number.isFinite(Number(coords[0])) ? Number(coords[0]) : null;
    const lat = coords && coords.length >= 2 && Number.isFinite(Number(coords[1])) ? Number(coords[1]) : null;

    const snap = snapByKey.get(key) || null;
    let site = sitesByKey.get(key);
    if (!site) {
      site = {
        site_id: key,
        monitoring_location_id: mlid,
        name: snap?.name || props.monitoring_location_name || mlid,
        lat: lat ?? snap?.lat ?? null,
        lon: lon ?? snap?.lon ?? null,
        area: snap?.area || "",
        site_type: snap?.site_type || "Stream",
        readings: {},
        latest_time: "",
        url: snap?.url || `https://waterdata.usgs.gov/monitoring-location/${key}/`,
      };
      sitesByKey.set(key, site);
    } else {
      if (site.lat == null && lat != null) site.lat = lat;
      if (site.lon == null && lon != null) site.lon = lon;
    }

    const [metaLabel, metaUnit] = USGS_PARAM_META[pcode] || [pcode, ""];
    const obsTime = String(props.time || "");
    const existing = site.readings[pcode];
    if (!existing || obsTime >= (existing.time || "")) {
      site.readings[pcode] = {
        parameter_code: pcode,
        label: metaLabel,
        parameter: metaLabel,
        value: val,
        raw_value: props.value,
        unit: props.unit_of_measure || metaUnit,
        time: obsTime,
        approval_status: props.approval_status || "",
      };
    }
    if (obsTime && obsTime > site.latest_time) site.latest_time = obsTime;
  }

  if (!sitesByKey.size) return null;

  for (const [key, snap] of snapByKey.entries()) {
    if (!sitesByKey.has(key)) sitesByKey.set(key, snap);
  }

  const sites = Array.from(sitesByKey.values())
    .filter((s) => s.lat != null && s.lon != null)
    .sort((a, b) => String(a.name || a.site_id).localeCompare(String(b.name || b.site_id)));

  return {
    source: "live-direct",
    fetched_at: new Date().toISOString(),
    site_count: sites.length,
    sites,
  };
}

async function fetchDirectUsgsOgc(timeoutMs = 10000) {
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const resp = await fetch(USGS_LIVE_OGC_URL, {
      headers: { Accept: "application/geo+json, application/json" },
      signal: controller ? controller.signal : undefined,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function fmtConc(val) {
  if (val == null || !Number.isFinite(val) || val <= 0) return "0";
  if (val >= 100) return Math.round(val).toLocaleString("en-US");
  if (val >= 10) return val.toFixed(1).replace(/\.0$/, "");
  if (val >= 1) return val.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  return val.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

function formatPlumeArea(areaKm2) {
  const km2 = Number(areaKm2);
  if (!Number.isFinite(km2) || km2 <= 0) return "0 ha (0 ac)";
  if (km2 < 0.1) {
    const ha = km2 * 100;
    const ac = km2 * 247.105381;
    const haStr = ha >= 10 ? ha.toFixed(1) : ha.toFixed(2);
    const acStr = ac >= 10 ? ac.toFixed(1) : ac >= 0.1 ? ac.toFixed(1) : ac.toFixed(2);
    return `${haStr} ha (${acStr} ac)`;
  }
  return `${km2.toFixed(2)} km²`;
}

function parseHashRoute() {
  return parseUrlHash(window.location.hash || "");
}

function init() {
  // Memoized relative-path dataset loaders (base-path & static-host safe)
  const loadWqTimeseries = createMemoLoader("data/wq_timeseries.json");
  const loadWqpStations = createMemoLoader("data/wq_stations.geojson");
  const loadImpairedStreams = createMemoLoader("data/impaired_streams.geojson");
  const loadUnitCatalog = createMemoLoader("data/geology_unit_catalog.json");
  const loadGwLevels = createMemoLoader("data/gw_levels.json");
  const loadSprings = createMemoLoader("data/springs.geojson");
  const loadSeptic = createMemoLoader("data/septic_systems.geojson");
  const loadWastewaterGapSummary = createMemoLoader("data/wastewater_gap_summary.json");
  const loadFaults = createMemoLoader("data/faults.geojson");
  const loadDetailedGeol = createMemoLoader("data/geology_detailed.geojson");
  const loadBedrockGeol = createMemoLoader("data/geology_bedrock.geojson");
  const loadSurficialGeol = createMemoLoader("data/geology_surficial_100k.geojson");
  const loadAquifers = createMemoLoader("data/aquifers.geojson");
  const loadLandslides = createMemoLoader("data/landslides.geojson");
  const loadBriefing = createMemoLoader("data/briefing.json");
  const loadDocsSynthesis = createMemoLoader("data/docs_synthesis.json");
  const loadPfasStory = createMemoLoader("data/pfas_airport_story.json");
  const loadMf6Pfas3d = createMemoLoader("data/mf6_pfas_3d.json");
  const loadGpuPfas3d = createMemoLoader("data/gpu_pfas_3d.json");
  const loadGpuFishCreek = createMemoLoader("data/gpu_fish_creek_n.json");
  const loadGpuSouthPark = createMemoLoader("data/gpu_south_park_n.json");
  const loadGpuHobackNitrate = createMemoLoader("data/gpu_hoback_nitrate.json");
  const loadGpuJacksonBenzene = createMemoLoader("data/gpu_jackson_benzene.json");
  const loadEcoliStory = createMemoLoader("data/ecoli_jackson_story.json");
  const loadPublicRecordsGuide = createMemoLoader("data/public_records_guide.json");
  const loadDeployManifest = createMemoLoader("data/deploy_manifest.json");
  const loadRiskSimulationsRaw = createMemoLoader("data/risk_simulations.json");
  const loadCrossSectionPresets = createMemoLoader("data/cross_sections_presets.json");
  const loadTerrain3d = createMemoLoader("data/terrain_3d.json");
  const loadWells3dRaw = createMemoLoader("data/wells_3d.json");
  const loadValleySummary = createMemoLoader("data/valley_30yr_summary.json");
  const loadDataSourcesCatalog = createMemoLoader("data/data_sources_catalog.json");
  const loadModelTestingSummary = createMemoLoader("data/model_testing_summary.json");
  const loadStreamflow10yr = createMemoLoader("data/streamflow_10yr.json");

  const views = Object.fromEntries(VALID_VIEWS.map((k) => [k, $(`view-${k}`)]));
  const tabs = Object.fromEntries(VALID_VIEWS.map((k) => [k, $(`tab-${k}`)]));
  const FOCUS_VIEW_META = {
    pfas: {
      hash: "#pfas-plume",
      kicker: "Airport PFAS Story · 1979–2036",
      title: "Airport PFAS Plume (1979–2036)",
      desc: "Jackson Hole Airport AFFF releases (1979–Oct 2023) and modeled legacy transport through 2036.",
      tabEl: null,
    },
    pubplace: {
      hash: "#pubplace-story",
      kicker: "South Park & Pub Place Story · 1990–2036",
      title: "Pub Place Nitrate & WWTP Ammonia",
      desc: "Unsewered S. Hwy 89 septic nitrate and Town WWTP lagoon ammonia across South Park.",
      tabEl: null,
    },
    hoback: {
      hash: "#hoback-story",
      kicker: "Hoback Junction Story · 1975–2036",
      title: "Hoback Junction Nitrates",
      desc: "Alluvial bench septic nitrate buildup over fractured shale and 2036 sewer recovery.",
      tabEl: null,
    },
    mogul: {
      hash: "#mogul-benzene",
      kicker: "Downtown Jackson Story · 1986–2026",
      title: "Downtown Jackson Benzene (Mogul / N. Cache)",
      desc: "Shallow 375 N. Cache St. fuel smear zone, Flat Creek boundary, and dewatering capture.",
      tabEl: null,
    },
    flow3d: {
      hash: "#flow-3d",
      kicker: "Focused Map View · 2026 Hydraulics",
      title: "3D Current Groundwater Flow",
      desc: "Animated 2026 velocity streamlines across shallow (25 ft), well-screen (95 ft), and deep (320 ft) aquifer depths.",
      tabEl: null,
    },
    lab: {
      hash: "#point-source-lab",
      kicker: "Focused Map View · 0–5 Yr Screening",
      title: "Point-Source Lab",
      desc: "Click anywhere on the valley floor or pick a preset to simulate downgradient transport and impacted wells.",
      tabEl: $("tab-point-source-lab"),
    },
    capture: {
      hash: "#capture-zone",
      kicker: "Water Source Lab · Upgradient Capture",
      title: "Where Does My Water Come From?",
      desc: "Click your location to trace upgradient groundwater back 1, 5, and 15 years and scan upstream regulatory sites.",
      tabEl: null,
    },
  };
  const focusSelect = $("focus-area-select");
  const btnLayers = $("btn-layers");
  const btnCloseRail = $("btn-close-rail");
  const layerRail = $("layer-rail");
  const railBackdrop = $("rail-backdrop");

  let currentView = "home";
  let focusedView = null; // null (full Explorer) | "pfas" | "flow3d" | "lab"
  let fscSheetState = "half"; // "peek" | "half" | "expanded"
  let explorerSavedState = null;
  let focusPfasStepIdx = 0;
  let focusLabStepIdx = 0;
  let focusAnimTimer = null;
  let focusLabRaf = null;
  let focusLabLoopPauseTimer = null;
  let focusIsAnimating = false;
  let focusLabLatestStats = null;
  let focusLabLocationLabel = "Wilson";
  let focusLabContaminant = "nitrate";
  let focusLabQuantity = "medium";
  let captureOverlay = null;
  let capturePresetId = "wilson";
  let captureLon = -110.8695;
  let captureLat = 43.4855;
  let captureLocationLabel = "Wilson (Fish Creek Rd)";
  let captureDepthKey = "mid";
  let captureAnalysis = null;
  let captureUpgradient = null;
  let captureWaterQuality = null;
  let captureShowSeptics = true;
  let captureLazyLoading = false;
  let captureSepticCache = null;
  let captureGapCache = null;
  let captureWqpCache = null;
  let captureRunSeq = 0;
  let labHydrationSeq = 0;
  let isHydrating = false;
  let urlSyncTimer = null;
  let lastWrittenHash = "";
  let activeSelectionMeta = null;
  let pendingSelection = null;
  let pendingWells3dState = null;
  let pendingWastewaterState = null;
  let pendingTestingTargetsState = null;
  let explorerHydrator = null;
  let explorerInitialized = false;
  let waterMap = null;
  let valleyPlumes = null;
  let verifiedSources = null;
  let transectModal = null;
  let transectModalPromise = null;
  let subsurface3DView = null;
  let subsurface3DModalOpen = false;
  let wells3DToolView = null;
  let wastewaterView = null;
  let testingTargetsView = null;
  let mapFlowOverlay = null;
  let valleySummaryCache = null;

  // Scrubber & explorer UI state
  let exploreMode = "timeline"; // "timeline" | "flow3d" | "lab"
  let syncWellsToYear = true; // default ON: wells drilled <= scrubbed year
  let showMitigatedSources = false; // default OFF: hideMitigated = true
  let currentPlumeStyle = "multilayer"; // "multilayer" | "hazard"
  let currentBasemap = "light";
  let savedFlow3dDepthMode = "all3";
  let savedLabDepthMode = "mid";
  let currentScenarioKey = "historical"; // "historical" | "baseline_2036" | "mitigated_2036" | "dewatering"
  let currentDewateringGpm = 0;
  let currentYear = 2026;
  let scrubberTimer = null;
  let cursorPinned = false;
  let cursorRaf = null;
  let pendingCursorLatLng = null;

  // Flow particle drop & lazy 3-level 3D groundwater flow field
  const flowStore = createFlowStore();
  let loadedFlowField = null;
  let loadedWellIndex = null;
  let flowFieldPromise = null;
  let flowFieldLoading = false;
  let flowFieldError = null;
  let loadedFlowField3D = null;
  let flowField3DPromise = null;
  let flowField3DLoading = false;
  let flowField3DError = null;
  let riskSimsRegistered = false;
  let wells3dSyncedToMap = false;

  const countEls = {
    verifiedSources: $("count-verified-sources"),
    wqp: $("count-wqp"),
    impaired: $("count-impaired"),
    usgsLive: $("count-usgs-live"),
    wells: $("count-wells"),
    gwLevels: $("count-gw-levels"),
    springs: $("count-springs"),
    septic: $("count-septic"),
    unifiedGeol: $("count-geol-unified"),
    detailed: $("count-geol-detailed"),
    bedrock: $("count-geol-bedrock"),
    surficial: $("count-geol-surficial"),
    aquifers: $("count-aquifers"),
    faults: $("count-faults"),
    landslides: $("count-landslides"),
  };

  function setMobileRailOpen(open) {
    layerRail?.classList.toggle("is-open", open);
    railBackdrop?.classList.toggle("is-hidden", !open);
    btnLayers?.setAttribute("aria-expanded", String(open));
  }
  const openMobileRail = () => setMobileRailOpen(true);
  const closeMobileRail = () => setMobileRailOpen(false);

  const loadRiskSimulations = async () => {
    const data = await loadRiskSimulationsRaw();
    if (!riskSimsRegistered && data && Array.isArray(data.scenarios)) {
      riskSimsRegistered = true;
      flowStore.registerScenarios(data.scenarios);
      syncMapScenarioDropdown(data.scenarios);
    }
    return data;
  };

  const loadWells3d = async () => {
    const data = await loadWells3dRaw();
    if (!wells3dSyncedToMap && waterMap) {
      wells3dSyncedToMap = true;
      waterMap.setWellsElevationIndex?.(data);
    }
    return data;
  };

  function syncMapScenarioDropdown(scenarios) {
    const sel = $("select-flow-scenario");
    if (!sel || !Array.isArray(scenarios) || !scenarios.length) return;
    const prevVal = flowStore.getState().scenarioId || sel.value;
    const opts = scenarios.map((s) => {
      const depthStr =
        s.default_release_level === "water_table"
          ? "WT"
          : `${Math.round(Number(s.default_depth_ft) || 4)} ft`;
      return `<option value="${esc(s.id)}">${esc(s.short_label || s.label)} (${esc(depthStr)})</option>`;
    });
    opts.push(`<option value="custom">Custom (Click Map to Drop)</option>`);
    sel.innerHTML = opts.join("");
    const hasPrev = Array.from(sel.options).some((o) => o.value === prevVal);
    sel.value = hasPrev ? prevVal : "custom";
  }

  function ensureFlowField() {
    if (loadedFlowField) return Promise.resolve(loadedFlowField);
    if (!flowFieldPromise) {
      flowFieldLoading = true;
      flowFieldError = null;
      loadRiskSimulations().catch(() => null);
      flowFieldPromise = Promise.all([
        loadFlowField(),
        loadWells3d().catch(() => null),
      ])
        .then(([ff, wells3d]) => {
          loadedWellIndex = wells3d ? buildDrinkingWellIndex(wells3d) : null;
          loadedFlowField = Object.assign(ff, { flowField: ff, wellIndex: loadedWellIndex });
          flowFieldLoading = false;
          if (mapFlowOverlay) mapFlowOverlay.refreshPlume(true);
          return loadedFlowField;
        })
        .catch((err) => {
          flowFieldLoading = false;
          flowFieldError = err;
          flowFieldPromise = null;
          throw err;
        });
    }
    return flowFieldPromise;
  }

  function updateFlow3DStatus(text = null) {
    const el = $("flow-3d-status");
    if (!el) return;
    if (text !== null) {
      el.textContent = text;
      return;
    }
    if (flowField3DLoading) {
      el.textContent = "Loading…";
      return;
    }
    if (flowField3DError && !loadedFlowField3D) {
      el.textContent = "Unavailable";
      return;
    }
    const activeDepth = mapFlowOverlay?.getStreamDepthMode?.() || flowStore.getState().streamDepthMode || "off";
    const labels = {
      all3: "2026 · 3 Levels",
      shallow: "2026 · 25 ft",
      mid: "2026 · 95 ft",
      deep: "2026 · 320 ft",
      off: "2026 · Off",
    };
    el.textContent = labels[activeDepth] || "2026";
  }

  function ensureFlowField3D() {
    if (loadedFlowField3D) return Promise.resolve(loadedFlowField3D);
    if (!flowField3DPromise) {
      flowField3DLoading = true;
      flowField3DError = null;
      updateFlow3DStatus("Loading 3D flow…");
      flowField3DPromise = loadFlowField3D()
        .then((field3d) => {
          loadedFlowField3D = field3d;
          flowField3DLoading = false;
          if (mapFlowOverlay) {
            mapFlowOverlay.setBasemapTone(currentBasemap === "satellite" ? "dark" : "light");
            mapFlowOverlay.setFlowField3D(field3d);
            const wantedDepth = flowStore.getState().streamDepthMode || "off";
            if (exploreMode === "flow3d" || exploreMode === "lab") {
              mapFlowOverlay.setStreamDepthMode(wantedDepth);
            } else {
              mapFlowOverlay.setStreamDepthMode("off");
            }
          }
          updateFlow3DStatus();
          return loadedFlowField3D;
        })
        .catch((err) => {
          flowField3DLoading = false;
          flowField3DError = err;
          flowField3DPromise = null;
          updateFlow3DStatus("Unavailable");
          console.warn("[app] Failed to load flow_field_3d.bin:", err);
          return null;
        });
    }
    return flowField3DPromise;
  }

  function updateFlowDepthLegend() {
    const isDark = currentBasemap === "satellite";
    const legendEl = $("flow-depth-legend");
    if (!legendEl) return;
    for (const lvl of FLOW_3D_LEVELS) {
      const sw = legendEl.querySelector(`[data-flow-level-swatch="${lvl.index}"]`);
      if (sw) {
        sw.style.background = isDark ? lvl.colorDark : lvl.colorLight;
      }
    }
  }

  function updateFlowDepthButtons(depthMode) {
    const bar = $("flow-depth-bar");
    if (!bar) return;
    bar.querySelectorAll("button[data-flow-depth]").forEach((btn) => {
      const active = btn.getAttribute("data-flow-depth") === depthMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    updateFlow3DStatus();
  }

  function applyStreamDepthMode(mode, { remember = true } = {}) {
    const raw = String(mode || "off").trim().toLowerCase();
    const valid = ["off", "shallow", "mid", "deep", "all3"].includes(raw) ? raw : "off";
    if (remember) {
      if (exploreMode === "flow3d" && valid !== "off") {
        savedFlow3dDepthMode = valid;
      } else if (exploreMode === "lab") {
        savedLabDepthMode = valid;
      }
    }
    flowStore.setState({ streamDepthMode: valid, streamlinesEnabled: false });
    if (mapFlowOverlay) {
      mapFlowOverlay.setBasemapTone(currentBasemap === "satellite" ? "dark" : "light");
      mapFlowOverlay.setStreamDepthMode(valid);
    }
    updateFlowDepthButtons(valid);
    if (valid !== "off" && !loadedFlowField3D) {
      ensureFlowField3D();
    }
  }

  function computeWellMaxYear() {
    return exploreMode === "timeline" && syncWellsToYear ? Math.floor(currentYear) : null;
  }

  function updateWellsYearReadout() {
    const lblEl = $("sync-wells-year-label");
    if (lblEl) {
      lblEl.textContent = `Wells drilled ≤ ${Math.floor(currentYear)}`;
    }
    const readoutEl = $("wells-year-readout");
    if (!readoutEl) return;
    const wellsVisible = Boolean($("toggle-wells")?.checked ?? true);
    if (!wellsVisible) {
      readoutEl.textContent = "Wells layer hidden";
      return;
    }
    const stats = waterMap?.getWellStats?.();
    if (!stats || !stats.total) {
      readoutEl.textContent = "Loading wells…";
      return;
    }
    const visTxt = stats.visible.toLocaleString("en-US");
    const totTxt = stats.total.toLocaleString("en-US");
    if (stats.maxYear !== null) {
      readoutEl.textContent = `${visTxt} of ${totTxt} wells drilled ≤ ${stats.maxYear}`;
    } else {
      readoutEl.textContent = `${visTxt} of ${totTxt} wells (all drilled through 2026)`;
    }
  }

  function syncWellsYearFilter() {
    const maxYr = computeWellMaxYear();
    waterMap?.setWellPriorityYearFilter(maxYr);
    transectModal?.setWellMaxYear?.(maxYr);
    updateWellsYearReadout();
  }

  function updateSourcesLifecycleReadout(counts = null) {
    const el = $("sources-lifecycle-readout");
    if (!el) return;
    const sourcesVisible = Boolean($("toggle-verified-sources")?.checked ?? true);
    if (!sourcesVisible) {
      el.textContent = "Developments layer hidden";
      return;
    }
    const c = counts || verifiedSources?.getCounts?.();
    if (!c || !c.total) {
      el.textContent = "Loading source sites…";
      return;
    }
    const yr = Math.min(2026, Math.round(currentYear));
    const visTxt = c.visible.toLocaleString("en-US");
    if (!showMitigatedSources && c.mitigatedHidden > 0) {
      el.textContent = `${visTxt} active · ${c.mitigatedHidden.toLocaleString("en-US")} mitigated hidden`;
    } else if (showMitigatedSources && c.resolved > 0) {
      el.textContent = `${c.active.toLocaleString("en-US")} active · ${c.resolved.toLocaleString("en-US")} mitigated shown`;
    } else {
      el.textContent = `${visTxt} active in ${yr}`;
    }
  }

  function renderHazardBandLegend() {
    const host = $("hazard-band-legend");
    if (!host) return;
    if (currentPlumeStyle !== "hazard") {
      host.classList.add("is-hidden");
      return;
    }
    const checked = focusedView === "pfas" ? ["pfas"] : getCheckedContaminants();
    const spec = valleyPlumes
      ? valleyPlumes.getHazardBandSpecs(checked)
      : getHazardBandSpecs(checked);
    host.classList.remove("is-hidden");
    const bandsHtml = (spec.bands || [])
      .map(
        (b) => `
        <div class="hazard-band-item">
          <span class="hazard-band-chip" style="background:${esc(b.color)};" aria-hidden="true"></span>
          <div class="hazard-band-text">
            <span class="hazard-band-name">${esc(b.shortLabel)}</span>
            <span class="hazard-band-range num">${esc(b.rangeLabel)}</span>
          </div>
        </div>`
      )
      .join("");
    const subNote =
      spec.mode === "single"
        ? `${esc(spec.label)}: Adv ${esc(spec.cAdvText)} · MCL ${esc(spec.cMclText)}`
        : "Normalized to each contaminant's health advisory & EPA MCL";
    host.innerHTML = `
      <div class="hazard-band-legend-head">
        <strong>${esc(spec.label)}</strong>
        <span class="num">${esc(spec.unit || "")}</span>
      </div>
      <div class="hazard-band-grid">${bandsHtml}</div>
      <p class="hazard-band-note num">${subNote}</p>
    `;
  }

  function setPlumeRenderStyle(style) {
    currentPlumeStyle = style === "hazard" ? "hazard" : "multilayer";
    const bar = $("plume-style-bar");
    if (bar) {
      bar.querySelectorAll("button[data-plume-style]").forEach((btn) => {
        const active = btn.getAttribute("data-plume-style") === currentPlumeStyle;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      });
    }
    valleyPlumes?.setState({ renderStyle: currentPlumeStyle });
    transectModal?.refreshPlumes?.();
    renderHazardBandLegend();
  }

  function setExploreMode(mode, { autoPickLab = true } = {}) {
    const validModes = ["timeline", "flow3d", "lab"];
    const nextMode = validModes.includes(mode) ? mode : "timeline";
    exploreMode = nextMode;

    views.explore?.setAttribute("data-mode", exploreMode);

    const modeBar = $("explore-mode-bar");
    if (modeBar) {
      modeBar.querySelectorAll("button[data-explore-mode]").forEach((btn) => {
        const active = btn.getAttribute("data-explore-mode") === exploreMode;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", String(active));
      });
    }

    const captionEl = $("explore-mode-caption");
    const plumesHeading = $("plumes-section-heading");
    const scrubberEl = $("valley-scrubber");

    if (exploreMode === "timeline") {
      if (captionEl) {
        captionEl.textContent = "112-year historical reconstruction (1915–2026) with drilled-by-year wells & source lifecycles.";
      }
      if (plumesHeading) {
        plumesHeading.textContent = "112-Year Contaminant Plumes (1915–2026)";
      }
      scrubberEl?.classList.remove("is-hidden");
      // Turn off streamlines & pause any Point-Source Lab activity
      flowStore.setState({
        streamlinesEnabled: false,
        streamDepthMode: "off",
        pickMode: false,
        playing: false,
        plumeEnabled: false,
      });
      mapFlowOverlay?.setStreamDepthMode("off");
      updateFlowDepthButtons("off");
      syncWellsYearFilter();
    } else if (exploreMode === "flow3d") {
      stopScrubberPlayback();
      if (captionEl) {
        captionEl.textContent = "2026 current state with interactive 3-level groundwater flow (25 ft / 95 ft / 320 ft).";
      }
      if (plumesHeading) {
        plumesHeading.textContent = "2026 Current Contaminant Plumes";
      }
      scrubberEl?.classList.add("is-hidden");
      flowStore.setState({
        pickMode: false,
        playing: false,
        plumeEnabled: false,
        streamlinesEnabled: false,
      });
      if (currentScenarioKey !== "historical" || currentYear !== 2026) {
        currentScenarioKey = "historical";
        setDewateringGpm(0, { syncPlumes: false });
        const sel = $("select-valley-scenario");
        if (sel) sel.value = "historical";
        $("dewatering-gpm-wrap")?.classList.add("is-hidden");
        setScrubberLocked(false);
        syncYearToLayers(2026, { scrubbing: false });
        renderHazardBandLegend();
        transectModal?.refreshPlumes?.();
      } else {
        syncWellsYearFilter();
      }
      const depth = savedFlow3dDepthMode || "all3";
      applyStreamDepthMode(depth, { remember: false });
      ensureFlowField3D();
    } else if (exploreMode === "lab") {
      stopScrubberPlayback();
      if (captionEl) {
        captionEl.textContent = "Click anywhere on the valley floor to release a synthetic contaminant plume (0–5 yr transport).";
      }
      scrubberEl?.classList.add("is-hidden");
      if (currentYear !== 2026) {
        currentScenarioKey = "historical";
        currentDewateringGpm = 0;
        syncYearToLayers(2026, { scrubbing: false });
      } else {
        syncWellsYearFilter();
      }
      ensureFlowField().catch(() => null);
      ensureFlowField3D();
      applyStreamDepthMode(savedLabDepthMode, { remember: false });
      if (autoPickLab) {
        flowStore.setState({ pickMode: true, playing: false });
      }
    }

    updateFlowDepthLegend();
    updateWellsYearReadout();
    updateSourcesLifecycleReadout();
    requestAnimationFrame(() => waterMap?.invalidateSize());
  }

  const inspector = createInspector({
    rootEl: $("inspector"),
    kindEl: $("inspector-kind"),
    titleEl: $("inspector-title"),
    bodyEl: $("inspector-body"),
    closeBtn: $("btn-close-inspector"),
    loadWqTimeseries,
    onClose: () => {
      pendingSelection = null;
      if (waterMap) waterMap.clearSelectionHighlight();
      else {
        activeSelectionMeta = null;
        updateMapCoordsPill();
        scheduleUrlSync();
      }
    },
    onOpenRecords: () => {
      setActiveView("wiki", { wikiSection: "records", updateHash: true });
    },
  });

  // ---- On-Map Coordinate Pill & Universal URL Sharing / Sync ----

  let activeCoordsCopyValue = "";
  let coordsCopyResetTimer = null;

  function updateMapCoordsPill() {
    const pill = $("map-coords-pill");
    const labelEl = $("map-coords-label");
    const valEl = $("map-coords-val");
    const fscCoordsRow = $("fsc-coords-row");
    const fscCoordsVal = $("fsc-coords-val");

    let fscCoordsText = "";
    if (currentView === "explore" && focusedView === "capture" && Number.isFinite(captureLat) && Number.isFinite(captureLon)) {
      fscCoordsText = formatLatLonDecimal(captureLat, captureLon, 4);
    } else if (currentView === "explore" && focusedView === "lab") {
      const st = flowStore.getState();
      if (Number.isFinite(st.lat) && Number.isFinite(st.lon)) {
        fscCoordsText = formatLatLonDecimal(st.lat, st.lon, 4);
      }
    }

    if (fscCoordsRow && fscCoordsVal) {
      if (fscCoordsText) {
        fscCoordsVal.textContent = fscCoordsText;
        fscCoordsRow.classList.remove("is-hidden");
      } else {
        fscCoordsRow.classList.add("is-hidden");
      }
    }

    if (!pill || !labelEl || !valEl) return;

    // Never show the floating on-map coords pill in any tool or focused view;
    // coordinates + copy icon live directly inside the tool details card.
    if (currentView !== "explore" || focusedView || exploreMode === "lab") {
      pill.classList.add("is-hidden");
      activeCoordsCopyValue = fscCoordsText || "";
      return;
    }

    let label = null;
    let lat = null;
    let lon = null;

    if (
      activeSelectionMeta &&
      Number.isFinite(Number(activeSelectionMeta.lat)) &&
      Number.isFinite(Number(activeSelectionMeta.lon))
    ) {
      label = activeSelectionMeta.label || "Selected";
      lat = Number(activeSelectionMeta.lat);
      lon = Number(activeSelectionMeta.lon);
    }

    if (lat === null || lon === null) {
      pill.classList.add("is-hidden");
      activeCoordsCopyValue = "";
      return;
    }

    const decText = formatLatLonDecimal(lat, lon, 4);
    activeCoordsCopyValue = decText;
    labelEl.textContent = label || "Point";
    valEl.textContent = decText;
    pill.classList.remove("is-hidden");
  }

  function buildCurrentUrlHash() {
    const state = {
      view: currentView,
      wikiSection: currentView === "wiki" ? wikiView.getActiveSection() : null,
      wells3d:
        currentView === "wells3d"
          ? wells3DToolView?.getState?.() || pendingWells3dState || {}
          : null,
      testing:
        currentView === "testing"
          ? wellTestingView?.getState?.() || {}
          : null,
      streamflow:
        currentView === "streamflow"
          ? streamflowView?.getState?.() || {}
          : null,
      wastewater:
        currentView === "wastewater"
          ? wastewaterView?.getState?.() || pendingWastewaterState || {}
          : null,
      testingTargets:
        currentView === "testing-targets"
          ? testingTargetsView?.getState?.() || pendingTestingTargetsState || {}
          : null,
      dataSources:
        currentView === "data-sources"
          ? dataSourcesView?.getState?.() || {}
          : null,
      focusView: currentView === "explore" ? focusedView : null,
    };

    if (currentView === "explore") {
      state.basemap = currentBasemap;
      if (waterMap?.map) {
        const c = waterMap.map.getCenter();
        if (c && Number.isFinite(c.lat) && Number.isFinite(c.lng)) {
          state.center = { lat: c.lat, lon: c.lng };
        }
        const z = waterMap.map.getZoom();
        if (Number.isFinite(z)) state.zoom = z;
      }
      if (activeSelectionMeta) {
        if (activeSelectionMeta.kind === "pt") {
          state.sel = { kind: "pt", lat: activeSelectionMeta.lat, lon: activeSelectionMeta.lon };
        } else if (activeSelectionMeta.kind && activeSelectionMeta.id) {
          state.sel = { kind: activeSelectionMeta.kind, id: activeSelectionMeta.id };
        }
      }

      if (isTimelineStory(focusedView)) {
        state.step = focusPfasStepIdx + 1;
      } else if (focusedView === "capture") {
        state.capture = {
          preset: capturePresetId,
          lat: captureLat,
          lon: captureLon,
          depth: captureDepthKey,
        };
      } else if (focusedView === "lab") {
        const st = flowStore.getState();
        state.lab = {
          lat: st.lat,
          lon: st.lon,
          contam: focusLabContaminant,
          qty: focusLabQuantity,
          step: focusLabStepIdx + 1,
        };
      } else if (focusedView === "flow3d") {
        state.depth3d = flowStore.getState().streamDepthMode || "all3";
      } else {
        const st = flowStore.getState();
        const vp = valleyPlumes?.getState?.() || {};
        const tx = transectModal?.getState?.() || null;
        const geolList = [];
        const geolMap = [
          ["toggle-geol-unified", "unified"],
          ["toggle-ngmdb-24k", "ngmdb24k"],
          ["toggle-ngmdb-63k", "ngmdb63k"],
          ["toggle-geol-detailed", "detailed"],
          ["toggle-geol-bedrock", "bedrock"],
          ["toggle-geol-surficial", "surficial"],
          ["toggle-aquifers", "aquifers"],
          ["toggle-faults", "faults"],
          ["toggle-landslides", "landslides"],
        ];
        for (const [elId, key] of geolMap) {
          if ($(elId)?.checked) geolList.push(key);
        }
        state.explore = {
          mode: exploreMode,
          scen: currentScenarioKey,
          gpm: currentDewateringGpm,
          yr: currentYear,
          contams: getCheckedContaminants(),
          hz: vp.horizon || "WS",
          conf: vp.confidence || "holistic",
          style: currentPlumeStyle,
          depth3d: st.streamDepthMode || "off",
          geol: geolList,
          geolOp: Number($("slider-geol-opacity")?.value ?? 55),
          wells: Boolean($("toggle-wells")?.checked ?? true),
          wsync: syncWellsToYear,
          wuse: $("filter-well-use")?.value || "all",
          wdepth: $("filter-well-depth")?.value || "all",
          srcs: Boolean($("toggle-verified-sources")?.checked ?? true),
          mit: showMitigatedSources,
          sstat: $("filter-source-status")?.value || "all",
          wqp: Boolean($("toggle-wqp")?.checked ?? true),
          wqpp: $("filter-wqp-param")?.value || "all",
          imp: Boolean($("toggle-impaired")?.checked ?? true),
          usgs: Boolean($("toggle-usgs-live")?.checked ?? true),
          gw: Boolean($("toggle-gw-levels")?.checked ?? true),
          spr: Boolean($("toggle-springs")?.checked ?? false),
          sep: Boolean($("toggle-septic")?.checked ?? false),
          labPlume: {
            enabled: Boolean(st.plumeEnabled),
            scenarioId: st.scenarioId,
            lat: st.lat,
            lon: st.lon,
            contaminantId: st.contaminantId,
            releaseLevel: st.releaseLevel,
            customDepthFt: st.customDepthFt,
            sourceQuantity: st.sourceQuantity,
            timeDays: st.timeDays,
          },
          transect:
            tx && tx.open
              ? {
                  open: true,
                  preset: tx.activePresetId || "custom",
                  lat1: tx.endpoints?.start?.[1],
                  lon1: tx.endpoints?.start?.[0],
                  lat2: tx.endpoints?.end?.[1],
                  lon2: tx.endpoints?.end?.[0],
                  corridorM: tx.corridorM,
                  ve: tx.ve,
                  showPlumes: tx.showPlumes,
                  expanded: tx.expanded,
                }
              : null,
        };
      }
    }

    return serializeUrlState(state);
  }

  function syncUrlNow({ force = false } = {}) {
    if (urlSyncTimer !== null) {
      clearTimeout(urlSyncTimer);
      urlSyncTimer = null;
    }
    if (isHydrating && !force) return window.location.hash || "#home";
    const nextHash = buildCurrentUrlHash();
    if (window.location.hash !== nextHash) {
      lastWrittenHash = nextHash;
      try {
        window.history.replaceState(null, "", nextHash);
      } catch (_err) {
        // Ignore restricted history API contexts
      }
    }
    return nextHash;
  }

  function scheduleUrlSync(delayMs = 180) {
    if (isHydrating) return;
    if (focusIsAnimating || scrubberTimer !== null || flowStore.getState().playing) return;
    if (urlSyncTimer !== null) clearTimeout(urlSyncTimer);
    urlSyncTimer = setTimeout(() => {
      urlSyncTimer = null;
      syncUrlNow();
    }, delayMs);
  }

  function tryResolvePendingSelection() {
    if (!pendingSelection || currentView !== "explore" || !waterMap) return false;
    const sel = pendingSelection;
    if (sel.kind === "src" && sel.id) {
      const feats = verifiedSources?.getFeatures?.() || [];
      if (!feats.length) return false;
      const target = String(sel.id);
      const found = feats.find((f) => {
        const p = f?.properties || {};
        return (
          String(p.id || "") === target ||
          String(p.permit_id || "") === target ||
          String(p.name || "") === target
        );
      });
      if (!found || !Array.isArray(found.geometry?.coordinates)) return false;
      const latlng = [found.geometry.coordinates[1], found.geometry.coordinates[0]];
      const p = found.properties || {};
      pendingSelection = null;
      waterMap.highlightPoint(latlng, {
        kind: "src",
        id: p.id || p.permit_id || p.name || target,
        label: p.name || p.id || "Regulatory Site",
      });
      inspector.showVerifiedSource(p);
      return true;
    }
    const ok = waterMap.selectFeatureByRef?.(sel);
    if (ok) {
      pendingSelection = null;
      return true;
    }
    return false;
  }

  async function handleShareViewClick(triggerBtn) {
    const hash = syncUrlNow({ force: true });
    const url = buildShareUrl(window.location.href, hash);
    const copied = await copyTextToClipboard(url);
    if (triggerBtn) {
      const orig = triggerBtn.dataset.origLabel || triggerBtn.textContent;
      triggerBtn.dataset.origLabel = orig;
      triggerBtn.textContent = copied ? "Copied!" : "Link Ready";
      triggerBtn.classList.add("is-copied");
      clearTimeout(triggerBtn._copyTimer);
      triggerBtn._copyTimer = setTimeout(() => {
        triggerBtn.textContent = orig;
        triggerBtn.classList.remove("is-copied");
      }, 1800);
    }
    if (copied) {
      showToast("Shareable link copied to clipboard");
    } else {
      showToast("URL updated in address bar — copy to share");
    }
  }

  // ---- Scrubber & Plume Helpers ----

  function stopScrubberPlayback() {
    if (scrubberTimer !== null) {
      clearInterval(scrubberTimer);
      scrubberTimer = null;
    }
    const btn = $("btn-scrubber-play");
    if (btn) {
      btn.textContent = "▶";
      btn.setAttribute("aria-pressed", "false");
      btn.setAttribute("aria-label", "Play 112-year timeline");
      btn.classList.remove("is-playing");
    }
    scheduleUrlSync();
  }

  function getCheckedContaminants() {
    const list = [];
    for (const id of PLUME_IDS) {
      const cb = $(`toggle-plume-${id}`);
      if (cb && cb.checked) list.push(id);
    }
    return list;
  }

  function setCheckedContaminants(ids) {
    const want = new Set(Array.isArray(ids) ? ids.map((s) => String(s).toLowerCase()) : []);
    for (const id of PLUME_IDS) {
      const cb = $(`toggle-plume-${id}`);
      if (cb) cb.checked = want.has(id);
    }
  }

  const TIMELINE_STORIES = {
    pfas: {
      kicker: "Airport PFAS Story · 1979–2036",
      hint: "Directional 3D model · JAC AFFF 1979–2023",
      contaminants: ["pfas"],
      renderStyle: "multilayer",
      horizon: "WS",
      showWells: true,
      hideMitigatedSources: false,
      center: [-110.77, 43.52],
      zoom: 11,
      minYear: 1979,
      maxYear: 2036,
      keyTitle: "PFAS Plume Key (ppt)",
      keyItems: [
        { color: "rgba(43, 92, 143, 0.28)", name: "Trace", range: "1–4 ppt" },
        { color: "rgba(43, 92, 143, 0.58)", name: "Above MCL", range: "4–70 ppt" },
        { color: "#173a5e", name: "EPA MCL Line", range: "4 ppt contour", kind: "contour" },
        { color: "#1d4570", name: "High Core", range: "≥ 70 ppt" },
      ],
      keyNote: "Well-screen composite; JAC filtration keeps treated tap water ND.",
      steps: [
        {
          year: 1979,
          scenario: "baseline_2036",
          badge: "1979",
          title: "FAA Foam Testing Begins at the Airport",
          body: "In 1979, FAA Part 139 certification began requiring regular AFFF firefighting foam tests at Jackson Hole Airport. Foam infiltrated porous Pinedale glacial outwash toward the water table ~95 ft below ground.",
          nextLabel: "Next: Play 1979–1990 →",
        },
        {
          year: 1990,
          scenario: "baseline_2036",
          badge: "1990",
          title: "Fast Southwest Travel in Glacial Outwash",
          body: "Driven by steep hydraulic gradients in coarse Snake River alluvium (~38 ft/day pore velocity), the modeled PFOS plume extends miles southwest of the airport runway while staying west of Downtown Jackson.",
          nextLabel: "Next: Play 1990–2005 →",
        },
        {
          year: 2005,
          scenario: "baseline_2036",
          badge: "2005",
          title: "Deflection Around West Gros Ventre Butte",
          body: "Low-permeability volcanic and sedimentary rock beneath West Gros Ventre Butte acts as a barrier, splitting and steering the groundwater plume southwest toward Wilson and South Park rather than into Jackson.",
          nextLabel: "Next: Play 2005–2016 →",
        },
        {
          year: 2016,
          scenario: "baseline_2036",
          badge: "2016",
          title: "Off-Site Monitoring & Residential Filtration",
          body: "Airport and agency monitoring wells confirm off-site PFOS detections along the downgradient outwash channel. Airport-funded point-of-entry GAC/RO filtration keeps treated residential tap water at non-detect (ND).",
          nextLabel: "Next: Play 2016–2026 →",
        },
        {
          year: 2026,
          scenario: "baseline_2036",
          badge: "2026 Today",
          title: "AFFF Purged (Oct 2023), Legacy Plume Persists",
          body: "Open AFFF testing ended in 2022 and the airport purged all AFFF trucks in October 2023 (switching to fluorine-free F3 foam). No new PFAS is being added, but decades of mass already in the aquifer continue migrating south.",
          nextLabel: "Next: Play 2026–2036 →",
        },
        {
          year: 2036,
          scenario: "baseline_2036",
          badge: "2036 Projected",
          title: "Slow Flushing Without New Source Input",
          body: "With source releases eliminated, modeled peak concentrations near the airport gradually decline while the diluted leading edge keeps moving downgradient. More private well tests along the southern fringe would tighten these projections.",
          nextLabel: "Replay from 1979 ↺",
        },
      ],
    },
    pubplace: {
      kicker: "South Park & Pub Place Story · 1990–2036",
      hint: "50 m reactive N model · Dual hazard zones (NO₃ warm · NH₃ teal)",
      contaminants: ["nitrate", "ammonia"],
      renderStyle: "hazard",
      distinctHazardColors: true,
      horizon: "L1",
      showWells: true,
      hideMitigatedSources: true,
      center: [-110.774, 43.412],
      zoom: 13,
      minYear: 1990,
      maxYear: 2036,
      keyTitle: "Dual Hazard Zones (NO₃-N vs NH₃-N)",
      keyNote: "Dashed outline = Advisory · Solid outline = Exceeds MCL / Class I.",
      steps: [
        {
          year: 1990,
          scenario: "historical",
          badge: "1990",
          title: "S. Hwy 89 Septics & Town WWTP Lagoons",
          body: "About 55 unsewered commercial and residential leachfields along S. Hwy 89, Pub Place, and O Bar B sit on a ~100 ft glacial bench east of Flat Creek, while the Town of Jackson WWTP (1978 bentonite clay & 1995 GCL lagoons, unverified liner integrity) operates to the south.",
          nextLabel: "Next: Play 1990–2004 →",
        },
        {
          year: 2004,
          scenario: "historical",
          badge: "2004",
          title: "Rising Bench Nitrate & Lagoon Ammonia",
          body: "Nitrate accumulates along the unsewered eastern bench (Pub Place raw water rises past 4.8 mg/L), while ammonium seeping beneath the WWTP lagoons nitrifies and migrates southeast toward the WGFD wetlands.",
          nextLabel: "Next: Play 2004–2014 →",
        },
        {
          year: 2014,
          scenario: "historical",
          badge: "2014",
          title: "Approaching the 10 mg/L EPA Limit",
          body: "Continued septic loading pushes Pub Place raw groundwater toward 7–10 mg/L NO₃-N along the east side of Flat Creek, while sewered Rafter J directly to the west stays near background (<0.2 mg/L).",
          nextLabel: "Next: Play 2014–2026 →",
        },
        {
          year: 2026,
          scenario: "historical",
          badge: "2026 Today",
          title: "Pub Place Exceeds MCL; Wetlands Remove ~19% WWTP N",
          body: "Pub Place raw groundwater reaches 14.8 mg/L observed (16.0 mg/L modeled) with the plume extending SSE toward Game Creek and Old West Cabins (5755 S Hwy 89). Downstream WGFD wetlands denitrify ~19% of lagoon nitrogen.",
          nextLabel: "Next: 2036 Status Quo →",
        },
        {
          year: 2036,
          scenario: "baseline_2036",
          badge: "2036 Status Quo",
          title: "Plumes Persist Without Sewer & Liner Upgrades",
          body: "Without municipal sewer connections along S. Hwy 89 or WWTP upgrades, Pub Place nitrate remains above the 10 mg/L drinking-water limit (~15.8 mg/L) and shallow lagoon ammonia stays near 5 mg/L.",
          nextLabel: "Next: Compare 2036 Mitigated →",
        },
        {
          year: 2036,
          scenario: "mitigated_2036",
          badge: "2036 Mitigated",
          title: "Recovery Across a ~3.8-Year Vadose Lag",
          body: "Staggered 2027–2031 S. Hwy 89 sewer hookups (−85%) and WWTP mechanical BNR/liner upgrades (−90%) drop Pub Place below 10 mg/L around 2031 and down to ~2.3 mg/L by 2036, while WWTP-area ammonia falls to about 0.5 mg/L by late 2036.",
          nextLabel: "Replay from 1990 ↺",
        },
      ],
    },
    hoback: {
      kicker: "Hoback Junction Story · 1975–2036",
      hint: "25 m Hoback bench model · Nitrate hazard bands",
      contaminants: ["nitrate"],
      renderStyle: "hazard",
      horizon: "L1",
      showWells: true,
      hideMitigatedSources: true,
      center: [-110.730, 43.329],
      zoom: 13.5,
      minYear: 1975,
      maxYear: 2036,
      keyTitle: "Nitrate Hazard Levels (mg/L NO₃-N)",
      keyNote: "EPA drinking-water MCL: 10 mg/L · Advisory: 2 mg/L",
      steps: [
        {
          year: 1975,
          scenario: "historical",
          badge: "1975",
          title: "Early Bench Homes Above Fractured Shale",
          body: "Hoback Junction sits on a narrow alluvial terrace (~59 ft to groundwater) underlain by low-permeability Aspen/Bear River shale, where domestic wells and septic systems share a confined corridor above the Snake River.",
          nextLabel: "Next: Play 1975–1995 →",
        },
        {
          year: 1995,
          scenario: "historical",
          badge: "1995",
          title: "Septic Density Builds Along the Terrace",
          body: "As ~213 unsewered lots and commercial parcels develop across the bench, slow westward drainage (~263° toward the Snake River) concentrates septic nitrate in the thin saturated gravel.",
          nextLabel: "Next: Play 1995–2010 →",
        },
        {
          year: 2010,
          scenario: "historical",
          badge: "2010",
          title: "Commercial Hotspots Push Past 10 mg/L",
          body: "Higher-density septic loading around Hoback Market (SWF2016-0034) and Hoback RV Park (WDEQ NOV 6016-20) drives localized exceedances above the 10 mg/L EPA drinking-water limit.",
          nextLabel: "Next: Play 2010–2026 →",
        },
        {
          year: 2026,
          scenario: "historical",
          badge: "2026 Today",
          title: "Widespread Terrace Nitrate Exceedances",
          body: "Modeled shallow nitrate reaches 15–20 mg/L across the central Hoback service bench, aligning with community well exceedances that prompted safe-drinking-water advisories and point-of-use reverse osmosis.",
          nextLabel: "Next: 2036 Status Quo →",
        },
        {
          year: 2036,
          scenario: "baseline_2036",
          badge: "2036 Status Quo",
          title: "Chronic Exceedance Without Public Sewer",
          body: "Under continued septic-only operation, shallow bench nitrate holds near ~20 mg/L, leaving private wells reliant on household treatment or bottled water.",
          nextLabel: "Next: Compare 2036 Sewer →",
        },
        {
          year: 2036,
          scenario: "mitigated_2036",
          badge: "2036 Mitigated",
          title: "Hoback Sewer District Cuts Bench Peak ~90%",
          body: "Connecting the service bench to the proposed Hoback Junction Water & Sewer District (0.09 MGD WWTP, −90% septic load) drops modeled bench peaks from ~20 mg/L down to ~2.2 mg/L by 2036.",
          nextLabel: "Replay from 1975 ↺",
        },
      ],
    },
    mogul: {
      kicker: "Downtown Jackson Benzene · 1986–2026",
      hint: "10 m 375 N. Cache St. model · Shallow LNAPL & dewatering",
      contaminants: ["benzene"],
      renderStyle: "multilayer",
      horizon: "L1",
      showWells: true,
      hideMitigatedSources: true,
      center: [-110.7615, 43.4812],
      zoom: 15,
      minYear: 1986,
      maxYear: 2026,
      keyTitle: "Benzene Plume Key (ppb)",
      keyItems: [
        { color: "rgba(140, 45, 82, 0.28)", name: "Dissolved", range: "0.5–5 ppb" },
        { color: "rgba(140, 45, 82, 0.62)", name: "Above MCL", range: "5–50 ppb" },
        { color: "#561430", name: "EPA MCL Line", range: "5 ppb contour", kind: "contour" },
        { color: "#6d1b3d", name: "Smear Core", range: "> 50 ppb" },
      ],
      keyNote: "Shallow water-table smear (~2.5 m thick); WSK well stays ND (<0.5 ppb).",
      steps: [
        {
          year: 1986,
          scenario: "historical",
          gpm: 0,
          badge: "1986",
          title: "Fuel Tank Releases on N. Cache Street",
          body: "Leaking underground storage tanks at 375 N. Cache St. (WDEQ 0-003436, former Teton Texaco / Mogul site) release gasoline hydrocarbons onto the shallow water table beneath Downtown Jackson.",
          nextLabel: "Next: Play 1986–1991 →",
        },
        {
          year: 1991,
          scenario: "historical",
          gpm: 0,
          badge: "1991 Peak",
          title: "Historical Peak Before Tank Removals",
          body: "Prior to 1990 tank removals and soil remediation, shallow groundwater benzene peaks near ~1,040 ppb at the water table and migrates southwest toward gaining Flat Creek.",
          nextLabel: "Next: Play 1991–2004 →",
        },
        {
          year: 2004,
          scenario: "historical",
          gpm: 0,
          badge: "2004",
          title: "Remediation & Fast Aerobic Biodegradation",
          body: "Tank removals, 2003–2004 oxygen-release compound (ORC) treatment, and rapid aerobic decay (t½ ≈ 12 days in oxygenated gravels) shrink the plume; nearby 235 N. Cache (0-004305) reaches closure in 2010.",
          nextLabel: "Next: Play 2004–2026 →",
        },
        {
          year: 2026,
          scenario: "historical",
          gpm: 0,
          badge: "2026 Ambient",
          title: "Residual Smear Stops at Gaining Flat Creek",
          body: "Today's residual smear peaks near ~356 ppb at the source, extends ~230 m (753 ft) above the 5 ppb EPA limit, and terminates at gaining Flat Creek—leaving West Snow King Well (P69746.0W) non-detect (<0.5 ppb).",
          nextLabel: "Next: 150 GPM Dewatering →",
        },
        {
          year: 2026,
          scenario: "dewatering",
          gpm: 150,
          badge: "150 GPM Dewatering",
          title: "Construction Dewatering Captures ~86% of Plume",
          body: "Pumping 150 GPM from a downtown excavation pulls in ~86% of the shallow benzene plume (raw sump water hits ~46 ppb, 9.2× MCL), requiring granular activated carbon (GAC) treatment before discharge.",
          nextLabel: "Next: 400 GPM Dewatering →",
        },
        {
          year: 2026,
          scenario: "dewatering",
          gpm: 400,
          badge: "400 GPM Dewatering",
          title: "Heavy Dewatering: ~91% Capture, Diluted Sump",
          body: "At 400 GPM, hydraulic capture rises to ~91% while higher clean-water inflow dilutes raw sump effluent to ~18.4 ppb (3.7× MCL)—still requiring permitted GAC treatment while keeping West Snow King Well non-detect.",
          nextLabel: "Replay from 1986 ↺",
        },
      ],
    },
  };

  function isTimelineStory(fv) {
    return Boolean(fv && TIMELINE_STORIES[fv]);
  }

  const LAB_STORY_CATALOG = {
    nitrate: {
      label: "Nitrate (NO₃-N)",
      quantities: {
        small: { label: "Small", desc: "1 home septic (~45 g N/d)", scaleNote: "A single household leachfield dilutes quickly in fast gravel flow." },
        medium: { label: "Medium", desc: "10-lot cluster (~450 g N/d)", scaleNote: "A multi-lot cluster sustains a coherent downgradient plume." },
        large: { label: "Large", desc: "50-lot / WWTP scale (~2.5 kg N/d)", scaleNote: "Heavy loading pushes elevated nitrate well past nearby property lines." },
      },
      steps: [
        {
          day: 0,
          badge: "Day 0",
          title: "Nitrate Release Ready to Play",
          body: "Dissolved nitrate moves at full groundwater speed (R = 1.0) with virtually no breakdown in oxygenated Jackson Hole gravels. Pick a quantity above or click anywhere on the valley floor, then press Next.",
          nextLabel: "Next: Play 30 Days →",
        },
        {
          day: 30,
          badge: "30 Days",
          title: "Percolation Into the Water Table",
          body: "Nitrate passes through the unsaturated zone without binding to soil minerals and enters the shallow aquifer, aligning immediately with the local hydraulic gradient.",
          nextLabel: "Next: Play to 6 Months →",
        },
        {
          day: 180,
          badge: "6 Months",
          title: "Fast Alluvial Advection & Creek Capture",
          body: "In coarse glacial gravel, nitrate advances hundreds of meters in six months. Shallow flow near gaining streams can discharge to surface water while deeper streamlines continue down-valley.",
          nextLabel: "Next: Play to 2 Years →",
        },
        {
          day: 730,
          badge: "2 Years",
          title: "Domestic Well-Zone Transit (10 mg/L MCL)",
          body: "Because nitrate does not biodegrade in oxic outwash, concentrations only drop through dispersion and dilution as the plume crosses domestic well screen depths.",
          nextLabel: "Next: Play to 5 Years →",
        },
        {
          day: 1825,
          badge: "5 Years",
          title: "Long-Range Conservative Plume",
          body: "Over five years, nitrate maps the full downgradient corridor from this release point. Try switching to Benzene or E. coli above to see how biodegradation changes the reach.",
          nextLabel: "Replay from Day 0 ↺",
        },
      ],
    },
    pfas: {
      label: "PFAS (PFOA/PFOS)",
      quantities: {
        small: { label: "Small", desc: "Single foam test (~10 gal AFFF)", scaleNote: "Even a small foam release can exceed the 4 ppt EPA MCL far downgradient." },
        medium: { label: "Medium", desc: "Multi-year pad (~100 gal AFFF)", scaleNote: "Repeated discharges create a persistent, mile-scale plume." },
        large: { label: "Large", desc: "Decades of AFFF (~1,000+ gal)", scaleNote: "Large historic releases leave decades of legacy mass in the aquifer." },
      },
      steps: [
        {
          day: 0,
          badge: "Day 0",
          title: "PFAS Release Ready to Play",
          body: "PFAS compounds do not biodegrade in groundwater and have an ultra-low 4 ppt EPA drinking-water limit. Mild sorption (R ≈ 1.4) slows them slightly compared to water, but they persist for decades.",
          nextLabel: "Next: Play 30 Days →",
        },
        {
          day: 30,
          badge: "30 Days",
          title: "Infiltration & Early Sorption",
          body: "PFAS moves down through the vadose zone and enters the water table. Slight adsorption onto soil grains slows the front to about 70% of groundwater velocity.",
          nextLabel: "Next: Play to 6 Months →",
        },
        {
          day: 180,
          badge: "6 Months",
          title: "Persistent Downgradient Core",
          body: "Unlike fuel or bacteria, zero PFAS mass is lost to natural decay. The plume narrows along the dominant outwash flow path without shrinking.",
          nextLabel: "Next: Play to 2 Years →",
        },
        {
          day: 730,
          badge: "2 Years",
          title: "Multi-Well Corridor Exposure (4 ppt MCL)",
          body: "Because health thresholds are measured in parts per trillion, even diluted margins of the 2-year plume remain above drinking-water standards and require GAC or RO filtration.",
          nextLabel: "Next: Play to 5 Years →",
        },
        {
          day: 1825,
          badge: "5 Years",
          title: "Multi-Year Legacy Footprint",
          body: "Five years after release, PFAS remains intact across the downgradient channel. Even after a source is shut off, flushing legacy mass takes many years.",
          nextLabel: "Replay from Day 0 ↺",
        },
      ],
    },
    benzene: {
      label: "Benzene (Fuel Spill)",
      quantities: {
        small: { label: "Small", desc: "Minor leak (~50 gal fuel)", scaleNote: "Oxygenated groundwater rapidly biodegrades small dissolved plumes." },
        medium: { label: "Medium", desc: "UST release (~500 gal fuel)", scaleNote: "Forms a shallow smear zone that stabilizes within a few hundred feet." },
        large: { label: "Large", desc: "Major spill (~5,000 gal fuel)", scaleNote: "Heavy hydrocarbons can deplete oxygen locally and extend the plume farther." },
      },
      steps: [
        {
          day: 0,
          badge: "Day 0",
          title: "Fuel / Benzene Release Ready to Play",
          body: "Gasoline hydrocarbons are lighter than water (LNAPL), staying within the top ~10 ft of the water table. Oxygenated Jackson Hole gravels support rapid aerobic biodegradation (t½ ≈ 12 days).",
          nextLabel: "Next: Play 30 Days →",
        },
        {
          day: 30,
          badge: "30 Days",
          title: "Shallow Water-Table Smear & Fast Decay",
          body: "Dissolved benzene spreads right along the top of the water table while native microbes begin breaking it down rapidly, keeping deeper well screens insulated.",
          nextLabel: "Next: Play to 6 Months →",
        },
        {
          day: 180,
          badge: "6 Months",
          title: "Biodegradation Caps Plume Length",
          body: "By six months, aerobic decay removes most dissolved mass well before it can travel miles down-valley—unlike conservative Nitrate or PFAS.",
          nextLabel: "Next: Play to 2 Years →",
        },
        {
          day: 730,
          badge: "2 Years",
          title: "Stabilized Local Footprint (5 ppb MCL)",
          body: "Ambient benzene plumes typically stabilize short of distant wells, though nearby shallow wells or construction dewatering pumps can still draw in contaminated water.",
          nextLabel: "Next: Play to 5 Years →",
        },
        {
          day: 1825,
          badge: "5 Years",
          title: "Natural Attenuation Complete or Localized",
          body: "Compared to Nitrate or PFAS at the exact same spot, benzene's shallow thickness and fast decay keep its 5-year reach sharply localized.",
          nextLabel: "Replay from Day 0 ↺",
        },
      ],
    },
    ecoli: {
      label: "E. coli (Sewage)",
      quantities: {
        small: { label: "Small", desc: "Failing single septic leachfield", scaleNote: "Localized risk mainly for very close, shallow domestic wells." },
        medium: { label: "Medium", desc: "Sewer main break (~500 gal)", scaleNote: "Short-term pathogen pulse where groundwater is shallow and fast." },
        large: { label: "Large", desc: "Raw sewage overflow (~5,000 gal)", scaleNote: "High acute load near creeks and shallow wells during the first few weeks." },
      },
      steps: [
        {
          day: 0,
          badge: "Day 0",
          title: "E. coli / Sewage Release Ready to Play",
          body: "Bacteria are filtered by unsaturated soil and die off quickly in cold groundwater (t½ ≈ 14 days). The highest risk happens in the first few weeks where the water table is shallow.",
          nextLabel: "Next: Play 30 Days →",
        },
        {
          day: 30,
          badge: "30 Days",
          title: "Peak Acute Window (0 CFU MCL)",
          body: "During the first 30 days, viable bacteria can travel through coarse shallow gravel to nearby wells or creeks before biological die-off eliminates the pulse.",
          nextLabel: "Next: Play to 6 Months →",
        },
        {
          day: 180,
          badge: "6 Months",
          title: "Rapid Biological Die-Off",
          body: "After ~13 half-lives (six months), more than 99.9% of viable E. coli from a single release has died off, shrinking the active plume dramatically.",
          nextLabel: "Next: Play to 2 Years →",
        },
        {
          day: 730,
          badge: "2 Years",
          title: "No Long-Range Pathogen Persistence",
          body: "Unlike nitrate from the same septic or sewer source, E. coli does not survive multi-year aquifer transit. Ongoing detections point to a nearby or continuous source.",
          nextLabel: "Next: Play to 5 Years →",
        },
        {
          day: 1825,
          badge: "5 Years",
          title: "Short-Lived Acute Hazard vs. Long-Term Nutrients",
          body: "At five years, the pathogen signal has long since vanished. Switch to Nitrate at this same spot to see how far dissolved nitrogen travels from the very same sewage source.",
          nextLabel: "Replay from Day 0 ↺",
        },
      ],
    },
    phosphorus: {
      label: "Phosphorus (PO₄)",
      quantities: {
        small: { label: "Small", desc: "Single lawn / leachfield", scaleNote: "Almost all phosphorus binds tightly to soil minerals near the source." },
        medium: { label: "Medium", desc: "Golf fairway / subdivision", scaleNote: "Slow-moving front that can gradually reach nearby creeks." },
        large: { label: "Large", desc: "Large UIC / irrigated ag load", scaleNote: "Long-term loading can saturate local sorption capacity over decades." },
      },
      steps: [
        {
          day: 0,
          badge: "Day 0",
          title: "Phosphorus Release Ready to Play",
          body: "Phosphorus binds strongly to iron, calcium, and clay minerals in aquifer sediments (retardation R = 3.5 in gravel to 9.0 in fine till), moving several times slower than groundwater.",
          nextLabel: "Next: Play 30 Days →",
        },
        {
          day: 30,
          badge: "30 Days",
          title: "Strong Mineral Sorption Near Source",
          body: "Most dissolved phosphate attaches to sediment surfaces near the release point, advancing only a fraction of the distance nitrate covers in 30 days.",
          nextLabel: "Next: Play to 6 Months →",
        },
        {
          day: 180,
          badge: "6 Months",
          title: "Tight, Slow-Moving Nutrient Front",
          body: "At six months, the plume remains compact near the release site. Where groundwater is close to creeks, however, even modest phosphate discharge can fuel algae blooms.",
          nextLabel: "Next: Play to 2 Years →",
        },
        {
          day: 730,
          badge: "2 Years",
          title: "Retarded Travel vs. Groundwater Speed",
          body: "While water and nitrate have moved far down-valley, retarded phosphorus lags far behind—meaning past land-use loading can take years to show up in streams.",
          nextLabel: "Next: Play to 5 Years →",
        },
        {
          day: 1825,
          badge: "5 Years",
          title: "Compact 5-Year Footprint, Long Surface-Water Lag",
          body: "Phosphorus stays much closer to its source than nitrate or PFAS, but because it does not decay, chronic loading near streams builds up a persistent nutrient bank.",
          nextLabel: "Replay from Day 0 ↺",
        },
      ],
    },
  };

  function getActiveLabStory() {
    return LAB_STORY_CATALOG[focusLabContaminant] || LAB_STORY_CATALOG.nitrate;
  }

  const LAB_MAX_DAYS = 1825;
  const LAB_PLAY_DURATION_MS = 10000;
  const LAB_LOOP_PAUSE_MS = 1100;

  function formatLabTimeframe(daysVal) {
    const d = Math.max(0, Math.min(LAB_MAX_DAYS, Number(daysVal) || 0));
    if (d < 1) return "Day 0";
    if (d < 60) return `Day ${Math.round(d)}`;
    if (d < 365) return `Month ${(d / 30.4375).toFixed(1)}`;
    return `Year ${(d / 365).toFixed(1)}`;
  }

  function getLabStepIdxForDay(steps, daysVal) {
    const d = Number(daysVal) || 0;
    let idx = 0;
    for (let i = 0; i < steps.length; i += 1) {
      if (d + 0.5 >= Number(steps[i].day || 0)) idx = i;
    }
    return idx;
  }

  function stopFocusAnimations() {
    if (focusAnimTimer !== null) {
      clearInterval(focusAnimTimer);
      focusAnimTimer = null;
    }
    if (focusLabRaf !== null) {
      cancelAnimationFrame(focusLabRaf);
      focusLabRaf = null;
    }
    if (focusLabLoopPauseTimer !== null) {
      clearTimeout(focusLabLoopPauseTimer);
      focusLabLoopPauseTimer = null;
    }
    focusIsAnimating = false;
  }

  function syncLabTimelineControls(daysVal) {
    if (focusedView !== "lab") return;
    const days = Math.max(0, Math.min(LAB_MAX_DAYS, Number(daysVal) || 0));
    const label = formatLabTimeframe(days);
    const story = getActiveLabStory();
    const steps = story.steps;
    const nextIdx = getLabStepIdxForDay(steps, days);
    const stepChanged = nextIdx !== focusLabStepIdx;
    if (stepChanged) focusLabStepIdx = nextIdx;

    const sliderEl = $("fsc-lab-day-slider");
    if (sliderEl) sliderEl.value = String(Math.round(days));
    const readoutEl = $("fsc-lab-day-readout");
    if (readoutEl) readoutEl.textContent = label;
    const badgeEl = $("fsc-time-badge");
    if (badgeEl) badgeEl.textContent = label;
    const playBtn = $("btn-fsc-lab-play");
    if (playBtn) {
      playBtn.textContent = focusIsAnimating ? "Pause" : days >= LAB_MAX_DAYS - 1 ? "Replay ↺" : "Play";
      playBtn.setAttribute("aria-pressed", String(focusIsAnimating));
      playBtn.classList.toggle("is-playing", focusIsAnimating);
    }

    if (stepChanged) {
      const step = steps[focusLabStepIdx] || steps[0];
      const titleEl = $("fsc-title");
      const bodyEl = $("fsc-body");
      if (titleEl) titleEl.textContent = step.title;
      if (bodyEl) bodyEl.textContent = step.body;
    }

    const metaEl = $("fsc-meta");
    if (metaEl) {
      const metaParts = [];
      if (focusLabLatestStats) {
        if (focusLabLatestStats.travelM > 0) {
          metaParts.push(
            focusLabLatestStats.travelM >= 1000
              ? `${(focusLabLatestStats.travelM / 1609.34).toFixed(2)} mi travel`
              : `${Math.round(focusLabLatestStats.travelM)} m travel`
          );
        }
        metaParts.push(`${focusLabLatestStats.wells} well${focusLabLatestStats.wells === 1 ? "" : "s"} near path`);
      } else {
        metaParts.push("0–5 year continuous plume playback");
      }
      metaEl.textContent = metaParts.join(" · ");
    }
  }

  function startLabAutoPlay({ fromStart = false } = {}) {
    stopFocusAnimations();
    if (focusedView !== "lab") return;
    const st = flowStore.getState();
    let currentDay = fromStart || (Number(st.timeDays) || 0) >= LAB_MAX_DAYS - 1
      ? 0
      : Math.max(0, Math.min(LAB_MAX_DAYS, Number(st.timeDays) || 0));

    focusIsAnimating = true;
    focusLabStepIdx = getLabStepIdxForDay(getActiveLabStory().steps, currentDay);
    flowStore.setState({ timeDays: currentDay, playing: false });
    syncLabTimelineControls(currentDay);

    const daysPerMs = LAB_MAX_DAYS / LAB_PLAY_DURATION_MS;
    let lastTs = performance.now();

    const tick = (now) => {
      if (focusedView !== "lab" || !focusIsAnimating) {
        stopFocusAnimations();
        return;
      }
      const dtMs = Math.min(80, Math.max(0, now - lastTs));
      lastTs = now;
      currentDay = Math.min(LAB_MAX_DAYS, currentDay + dtMs * daysPerMs);
      flowStore.setState({ timeDays: currentDay, playing: false });
      syncLabTimelineControls(currentDay);

      if (currentDay >= LAB_MAX_DAYS) {
        focusLabRaf = null;
        focusLabLoopPauseTimer = setTimeout(() => {
          focusLabLoopPauseTimer = null;
          if (focusedView !== "lab" || !focusIsAnimating) return;
          currentDay = 0;
          lastTs = performance.now();
          flowStore.setState({ timeDays: 0, playing: false });
          syncLabTimelineControls(0);
          focusLabRaf = requestAnimationFrame(tick);
        }, LAB_LOOP_PAUSE_MS);
      } else {
        focusLabRaf = requestAnimationFrame(tick);
      }
    };
    focusLabRaf = requestAnimationFrame(tick);
  }

  const LAB_CONTAM_COLORS = {
    nitrate: "#a84a28",
    pfas: "#6b4c9a",
    benzene: "#9e6b24",
    ecoli: "#8c2d52",
    phosphorus: "#4a6b53",
  };

  function renderFocusStoryKeyHtml(title, items, note = "") {
    const itemsHtml = items
      .map((it) => {
        let cls = "fsc-key-chip";
        let styleAttr = `background:${esc(it.color)};`;
        if (it.kind === "contour") {
          cls = "fsc-key-chip is-contour";
          styleAttr = `border-color:${esc(it.color)};`;
        } else if (it.kind === "ring") {
          cls = "fsc-key-chip is-ring";
          styleAttr = `border-color:${esc(it.color)};`;
        } else if (it.kind === "dot") {
          cls = "fsc-key-chip is-dot";
          styleAttr = `background:${esc(it.color)};`;
        } else if (it.kind === "vadose") {
          cls = "fsc-key-chip is-vadose";
          styleAttr = `border-color:${esc(it.color)};`;
        } else if (it.kind === "well-ring") {
          cls = "fsc-key-chip is-well-ring";
          styleAttr = `border-color:${esc(it.color)};`;
        } else if (it.kind === "diamond") {
          cls = "fsc-key-chip is-diamond";
          styleAttr = `border-color:${esc(it.color)};`;
        } else if (it.kind === "source") {
          cls = "fsc-key-chip is-source";
          styleAttr = `border-color:${esc(it.color)};`;
        }
        return `
          <div class="fsc-key-item">
            <span class="${cls}" style="${styleAttr}" aria-hidden="true"></span>
            <div class="fsc-key-text">
              <span class="fsc-key-name">${esc(it.name)}</span>
              ${it.range ? `<span class="fsc-key-range num">${esc(it.range)}</span>` : ""}
            </div>
          </div>
        `;
      })
      .join("");
    return `
      <div class="fsc-key-head"><span>${esc(title)}</span></div>
      <div class="fsc-key-grid">${itemsHtml}</div>
      ${note ? `<p class="fsc-key-note num">${esc(note)}</p>` : ""}
    `;
  }

  function renderDualHazardKeyHtml(title, rows, note = "") {
    const rowsHtml = rows
      .map(
        (row) => `
        <div class="fsc-dual-row">
          <div class="fsc-dual-label">${esc(row.label)} <span class="num">${esc(row.unit)}</span></div>
          <div class="fsc-dual-bands">
            ${row.tiers
              .map(
                (t) => `
              <div class="fsc-dual-band">
                <span class="fsc-dual-swatch" style="background:${esc(t.color)};" aria-hidden="true"></span>
                <span class="fsc-dual-tier">${esc(t.short)}</span>
                <span class="fsc-dual-range num">${esc(t.range)}</span>
              </div>
            `
              )
              .join("")}
          </div>
        </div>
      `
      )
      .join("");
    return `
      <div class="fsc-key-head"><span>${esc(title)}</span></div>
      <div class="fsc-dual-wrap">${rowsHtml}</div>
      ${note ? `<p class="fsc-key-note num">${esc(note)}</p>` : ""}
    `;
  }

  function getDefaultFocusSheetState(fv) {
    if (fv === "capture" || fv === "flow3d") return "peek";
    return "half";
  }

  function updateFocusSheetToggleLabel() {
    const btn = $("btn-fsc-sheet-toggle");
    if (!btn) return;
    if (fscSheetState === "expanded") {
      btn.textContent = "Map ▾";
      btn.setAttribute("aria-expanded", "true");
    } else if (fscSheetState === "half") {
      btn.textContent = "More ▴";
      btn.setAttribute("aria-expanded", "false");
    } else {
      btn.textContent = "Details ▴";
      btn.setAttribute("aria-expanded", "false");
    }
  }

  function setFocusSheetState(nextState) {
    const valid = nextState === "peek" || nextState === "half" || nextState === "expanded" ? nextState : "half";
    fscSheetState = valid;
    const cardEl = $("focus-story-card");
    if (cardEl) {
      cardEl.setAttribute("data-sheet-state", valid);
      if (valid === "peek") {
        cardEl.scrollTop = 0;
      }
    }
    updateFocusSheetToggleLabel();
  }

  function cycleFocusSheetState() {
    if (focusedView === "capture" || focusedView === "flow3d") {
      setFocusSheetState(fscSheetState === "expanded" ? "peek" : "expanded");
      return;
    }
    if (fscSheetState === "peek") {
      setFocusSheetState("half");
    } else if (fscSheetState === "half") {
      setFocusSheetState("expanded");
    } else {
      setFocusSheetState("peek");
    }
  }

  function getFocusedFitPadding() {
    if (isPhoneViewport()) {
      const cardEl = $("focus-story-card");
      const vh = typeof window !== "undefined" ? window.innerHeight || 720 : 720;
      const cardH =
        cardEl && cardEl.offsetHeight > 40
          ? cardEl.offsetHeight
          : fscSheetState === "peek"
            ? 156
            : Math.round(vh * 0.42);
      const bottomPad = Math.min(Math.round(vh * 0.45), Math.max(120, Math.round(cardH + 18)));
      return { paddingTopLeft: [24, 52], paddingBottomRight: [24, bottomPad] };
    }
    if (typeof window !== "undefined" && window.innerWidth <= 1024) {
      const rightPad = Math.min(350, Math.round(window.innerWidth * 0.44) + 16);
      return { paddingTopLeft: [36, 48], paddingBottomRight: [rightPad, 40] };
    }
    return { paddingTopLeft: [48, 48], paddingBottomRight: [400, 48] };
  }

  function flyToFocusedTarget(target) {
    if (!waterMap) return;
    if (!isPhoneViewport() || !waterMap.map) {
      waterMap.flyToArea(target);
      return;
    }
    let lat = null;
    let lon = null;
    let zoom = 13;
    if (typeof target === "string") {
      const area = FOCUS_AREAS[target] || FOCUS_AREAS.all;
      if (area && Array.isArray(area.center)) {
        lat = Number(area.center[0]);
        lon = Number(area.center[1]);
        zoom = Number(area.zoom) || 11;
      }
    } else if (target && Array.isArray(target.center) && target.center.length >= 2) {
      const a = Number(target.center[0]);
      const b = Number(target.center[1]);
      if (Number.isFinite(a) && Number.isFinite(b)) {
        lat = a < 0 && b > 0 ? b : a;
        lon = a < 0 && b > 0 ? a : b;
        zoom = Number(target.zoom) || 13;
      }
    } else if (target && Number.isFinite(Number(target.lat)) && Number.isFinite(Number(target.lon))) {
      lat = Number(target.lat);
      lon = Number(target.lon);
      zoom = Number(target.zoom) || 13;
    }
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
      waterMap.flyToArea(target);
      return;
    }
    const adjZoom = zoom <= 13.5 ? Math.max(9.5, zoom - 0.5) : zoom;
    const cardEl = $("focus-story-card");
    const vh = typeof window !== "undefined" ? window.innerHeight || 720 : 720;
    const sheetH =
      cardEl && cardEl.offsetHeight > 40
        ? cardEl.offsetHeight
        : fscSheetState === "peek"
          ? 148
          : Math.round(vh * 0.42);
    try {
      const pt = waterMap.map.project([lat, lon], adjZoom);
      const shifted = waterMap.map.unproject([pt.x, pt.y + sheetH * 0.5], adjZoom);
      waterMap.map.flyTo(shifted, adjZoom, { duration: 0.7 });
    } catch (_err) {
      waterMap.flyToArea({ center: [lon, lat], zoom: adjZoom });
    }
  }

  function renderFocusStoryCard() {
    if (!focusedView) return;
    const kickerEl = $("fsc-kicker");
    const badgeEl = $("fsc-time-badge");
    const progWrap = $("fsc-progress-wrap");
    const progFill = $("fsc-progress-fill");
    const labSetupEl = $("fsc-lab-setup");
    const labTimelineEl = $("fsc-lab-timeline");
    const labContamSel = $("fsc-lab-contaminant");
    const labQtyBar = $("fsc-lab-qty-bar");
    const labQtyNote = $("fsc-lab-qty-note");
    const capSetupEl = $("fsc-capture-setup");
    const capPresetSel = $("fsc-capture-preset");
    const capDepthBar = $("fsc-capture-depth-bar");
    const capReportEl = $("fsc-capture-report");
    const flow3dSetupEl = $("fsc-flow3d-setup");
    const flow3dDepthBar = $("fsc-flow3d-depth-bar");
    const mobilePeekEl = $("fsc-mobile-peek-bar");
    const titleEl = $("fsc-title");
    const bodyEl = $("fsc-body");
    const keyEl = $("fsc-key");
    const metaEl = $("fsc-meta");
    const navEl = $("fsc-nav");
    const prevBtn = $("btn-fsc-prev");
    const nextBtn = $("btn-fsc-next");
    const hintEl = $("fsc-hint");

    if (focusedView !== "lab") {
      labTimelineEl?.classList.add("is-hidden");
    }

    if (focusedView !== "capture") {
      capSetupEl?.classList.add("is-hidden");
      capReportEl?.classList.add("is-hidden");
    }
    if (focusedView !== "flow3d") {
      flow3dSetupEl?.classList.add("is-hidden");
    }
    if (mobilePeekEl && focusedView !== "capture" && focusedView !== "lab") {
      mobilePeekEl.classList.add("is-hidden");
      mobilePeekEl.innerHTML = "";
    }

    if (isTimelineStory(focusedView)) {
      labSetupEl?.classList.add("is-hidden");
      const cfg = TIMELINE_STORIES[focusedView];
      const steps = cfg.steps;
      const step = steps[focusPfasStepIdx] || steps[0];
      const pct =
        steps.length > 1
          ? Math.max(0, Math.min(100, (focusPfasStepIdx / (steps.length - 1)) * 100))
          : 100;
      const animPct =
        focusIsAnimating && cfg.maxYear > cfg.minYear
          ? Math.max(0, Math.min(100, ((currentYear - cfg.minYear) / (cfg.maxYear - cfg.minYear)) * 100))
          : pct;
      if (kickerEl) kickerEl.textContent = cfg.kicker;
      if (badgeEl) badgeEl.textContent = focusIsAnimating ? String(currentYear) : step.badge;
      progWrap?.classList.remove("is-hidden");
      if (progFill) progFill.style.width = `${animPct.toFixed(1)}%`;
      if (titleEl) titleEl.textContent = step.title;
      if (bodyEl) bodyEl.textContent = step.body;

      if (keyEl) {
        keyEl.classList.remove("is-hidden");
        if (cfg.renderStyle === "hazard" && cfg.distinctHazardColors) {
          keyEl.innerHTML = renderDualHazardKeyHtml(
            cfg.keyTitle || "Dual Hazard Zones",
            [
              {
                label: "Nitrate (NO₃-N)",
                unit: "mg/L · Bench septic",
                tiers: [
                  { color: HAZARD_BAND_TIERS[0].color, short: "Trace", range: "< 2" },
                  { color: HAZARD_BAND_TIERS[1].color, short: "Adv.", range: "2–10" },
                  { color: HAZARD_BAND_TIERS[2].color, short: "> MCL", range: "10–30" },
                  { color: HAZARD_BAND_TIERS[3].color, short: "Severe", range: "≥ 30" },
                ],
              },
              {
                label: "Ammonia (NH₃-N)",
                unit: "mg/L · WWTP lagoons",
                tiers: [
                  { color: AMMONIA_HAZARD_BAND_TIERS[0].color, short: "Trace", range: "< 0.1" },
                  { color: AMMONIA_HAZARD_BAND_TIERS[1].color, short: "Adv.", range: "0.1–0.5" },
                  { color: AMMONIA_HAZARD_BAND_TIERS[2].color, short: "> Cl. I", range: "0.5–1.5" },
                  { color: AMMONIA_HAZARD_BAND_TIERS[3].color, short: "Severe", range: "≥ 1.5" },
                ],
              },
            ],
            cfg.keyNote || ""
          );
        } else if (cfg.renderStyle === "hazard") {
          const spec = valleyPlumes
            ? valleyPlumes.getHazardBandSpecs(cfg.contaminants)
            : getHazardBandSpecs(cfg.contaminants);
          const hazardItems = (spec.bands || []).map((b) => ({
            color: b.color,
            name: b.shortLabel,
            range: b.rangeLabel,
          }));
          keyEl.innerHTML = renderFocusStoryKeyHtml(cfg.keyTitle || "Hazard Levels", hazardItems, cfg.keyNote || "");
        } else if (Array.isArray(cfg.keyItems) && cfg.keyItems.length) {
          keyEl.innerHTML = renderFocusStoryKeyHtml(cfg.keyTitle || "Plume Color Key", cfg.keyItems, cfg.keyNote || "");
        } else {
          keyEl.classList.add("is-hidden");
        }
      }

      const yrRow = lookupYearSummary(currentYear, step.scenario || "historical");
      const dotsHtml = steps
        .map((_, i) => `<span class="fsc-dot${i === focusPfasStepIdx ? " is-active" : ""}"></span>`)
        .join("");
      const metaParts = [`Step ${focusPfasStepIdx + 1} of ${steps.length}`];
      if (focusedView === "pfas" && yrRow?.pfas?.ver_gt4_km2 != null) {
        metaParts.push(`>4 ppt: ${formatPlumeArea(Number(yrRow.pfas.ver_gt4_km2))}`);
      } else if (focusedView === "mogul" && step.scenario === "dewatering") {
        metaParts.push(step.gpm === 400 ? "400 GPM · 91% capture · 18.4 ppb sump" : "150 GPM · 86% capture · 46.1 ppb sump");
      }
      if (yrRow?.wseo_wells_total != null && focusedView !== "mogul") {
        metaParts.push(`${Number(yrRow.wseo_wells_total).toLocaleString("en-US")} wells`);
      }
      if (metaEl) metaEl.innerHTML = `<span class="fsc-dots">${dotsHtml}</span>${esc(metaParts.join(" · "))}`;
      navEl?.classList.remove("is-hidden");
      if (prevBtn) prevBtn.disabled = focusPfasStepIdx === 0 || focusIsAnimating;
      if (nextBtn) {
        nextBtn.textContent = focusIsAnimating ? `Playing (${currentYear})…` : step.nextLabel;
      }
      if (hintEl) hintEl.textContent = cfg.hint;
    } else if (focusedView === "flow3d") {
      labSetupEl?.classList.add("is-hidden");
      flow3dSetupEl?.classList.remove("is-hidden");
      const activeFlowDepth = flowStore.getState().streamDepthMode || "all3";
      if (flow3dDepthBar) {
        flow3dDepthBar.querySelectorAll("button[data-fsc-flow-depth]").forEach((btn) => {
          const active = btn.getAttribute("data-fsc-flow-depth") === activeFlowDepth;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", String(active));
        });
      }
      const depthBadgeMap = {
        all3: "3 Depths Live",
        shallow: "25 ft Shallow",
        mid: "95 ft Well Zone",
        deep: "320 ft Deep",
      };
      if (kickerEl) kickerEl.textContent = "3D Groundwater Flow · 2026";
      if (badgeEl) badgeEl.textContent = depthBadgeMap[activeFlowDepth] || "3 Depths Live";
      progWrap?.classList.add("is-hidden");
      if (titleEl) titleEl.textContent = "Why Depth Changes Where Groundwater Goes";
      if (bodyEl) {
        bodyEl.textContent =
          "Groundwater in Jackson Hole moves in layered paths rather than one flat sheet. Shallow water (25 ft) drains quickly toward local creeks, domestic well-zone water (95 ft) moves south-southwest through coarse glacial outwash at 10–40 ft/day, and deep basin flow (320 ft) moves slower and can cross beneath rivers.";
      }
      if (keyEl) {
        keyEl.classList.remove("is-hidden");
        keyEl.innerHTML = renderFocusStoryKeyHtml("Flow Depth Key", [
          { color: "#c97a00", name: "25 ft Shallow", range: "Water table / creeks" },
          { color: "#1472a4", name: "95 ft Well Zone", range: "Domestic screen zone" },
          { color: "#a62c6f", name: "320 ft Deep", range: "Confined basin flow" },
        ]);
      }
      if (metaEl) metaEl.innerHTML = "";
      navEl?.classList.add("is-hidden");
      if (hintEl) hintEl.textContent = "MODFLOW 6 directional flow field";
    } else if (focusedView === "lab") {
      const story = getActiveLabStory();
      const steps = story.steps;
      const qInfo = story.quantities[focusLabQuantity] || story.quantities.medium;
      const st = flowStore.getState();
      const days = Math.max(0, Math.min(LAB_MAX_DAYS, Number(st.timeDays) || 0));
      focusLabStepIdx = getLabStepIdxForDay(steps, days);
      const step = steps[focusLabStepIdx] || steps[0];

      labSetupEl?.classList.remove("is-hidden");
      labTimelineEl?.classList.remove("is-hidden");
      progWrap?.classList.add("is-hidden");
      navEl?.classList.add("is-hidden");
      if (labContamSel && labContamSel.value !== focusLabContaminant) {
        labContamSel.value = focusLabContaminant;
      }
      if (labQtyBar) {
        labQtyBar.querySelectorAll("button[data-fsc-qty]").forEach((btn) => {
          const active = btn.getAttribute("data-fsc-qty") === focusLabQuantity;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", String(active));
        });
      }
      if (labQtyNote) {
        labQtyNote.textContent = `${qInfo.label}: ${qInfo.desc} — ${qInfo.scaleNote}`;
      }
      if (mobilePeekEl) {
        mobilePeekEl.innerHTML = `
          <span class="fsc-peek-chip">${esc(story.label || focusLabContaminant)}</span>
          <span class="fsc-peek-chip is-muted">${esc(qInfo.label)}</span>
          <button type="button" class="fsc-peek-change-btn" data-fsc-expand="true">Change</button>
        `;
        mobilePeekEl.classList.remove("is-hidden");
      }

      if (kickerEl) kickerEl.textContent = `Point-Source Lab · ${focusLabLocationLabel}`;
      if (titleEl) titleEl.textContent = step.title;
      if (bodyEl) bodyEl.textContent = step.body;
      if (keyEl) {
        keyEl.classList.remove("is-hidden");
        const cHex = LAB_CONTAM_COLORS[focusLabContaminant] || "#a84a28";
        keyEl.innerHTML = renderFocusStoryKeyHtml(
          "Map Dots & Markers Key",
          [
            { color: cHex, name: story.label, range: "Moving in groundwater", kind: "dot" },
            { color: "#9e6b24", name: "Amber Dot", range: "Sinking above water table", kind: "vadose" },
            { color: "#2c5d7c", name: "Blue-Ring Dot", range: "Discharged into creek", kind: "ring" },
            { color: "#a84a28", name: "Large Orange Ring", range: "Drinking well in path", kind: "well-ring" },
            { color: cHex, name: "Hollow Diamond", range: "Exited model grid", kind: "diamond" },
            { color: cHex, name: "Source Pin", range: "Release origin", kind: "source" },
          ],
          "Blue rings & diamonds stay where particles enter creeks or leave the grid; large rings flag wells whose screen depth intersects the plume."
        );
      }

      syncLabTimelineControls(days);
      if (hintEl) hintEl.textContent = "Click anywhere on the valley floor to move release";
    } else if (focusedView === "capture") {
      labSetupEl?.classList.add("is-hidden");
      capSetupEl?.classList.remove("is-hidden");
      progWrap?.classList.add("is-hidden");
      navEl?.classList.add("is-hidden");

      if (capPresetSel && capPresetSel.value !== capturePresetId) {
        capPresetSel.value = capturePresetId;
      }
      if (capDepthBar) {
        capDepthBar.querySelectorAll("button[data-fsc-depth]").forEach((btn) => {
          const active = btn.getAttribute("data-fsc-depth") === captureDepthKey;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", String(active));
        });
      }

      const depthPreset = CAPTURE_DEPTH_PRESETS[captureDepthKey] || CAPTURE_DEPTH_PRESETS.mid;
      if (kickerEl) kickerEl.textContent = `Water Source Lab · ${captureLocationLabel}`;
      if (badgeEl) badgeEl.textContent = `${depthPreset.shortLabel} Well`;

      if (!captureAnalysis) {
        if (titleEl) titleEl.textContent = "Tracing Upgradient Water Sources…";
        if (bodyEl) bodyEl.textContent = "Loading MODFLOW 6 groundwater flow fields to trace where water at your location originates.";
        capReportEl?.classList.add("is-hidden");
        if (mobilePeekEl) {
          mobilePeekEl.innerHTML = `<span class="fsc-peek-chip is-muted">Tap map</span>`;
          mobilePeekEl.classList.remove("is-hidden");
        }
      } else if (!captureAnalysis.valid) {
        if (titleEl) titleEl.textContent = "Outside Modeled Valley Aquifer";
        if (bodyEl) {
          bodyEl.textContent =
            "That clicked point sits in bedrock uplands outside the modeled valley-floor aquifer. Click anywhere on the Jackson Hole valley floor (Wilson, South Park, Jackson, Teton Village, or Hoback) to trace its capture zone.";
        }
        capReportEl?.classList.add("is-hidden");
        if (mobilePeekEl) {
          mobilePeekEl.innerHTML = `<span class="fsc-peek-chip is-muted">Tap map</span>`;
          mobilePeekEl.classList.remove("is-hidden");
        }
      } else {
        const a = captureAnalysis;
        const up = captureUpgradient || { activeSources: [], mitigatedSources: [], counts: { total: 0, tier1: 0, tier2: 0, tier3: 0, mitigated: 0 } };
        const wq = captureWaterQuality && captureWaterQuality.valid ? captureWaterQuality : null;
        const fmtPct = (v) => {
          const n = Number(v) || 0;
          if (n < 0.05) return "< 0.1%";
          return n < 10 ? `${n.toFixed(1)}%` : `${Math.round(n)}%`;
        };
        const fmtPctRange = (lo, hi) => {
          const aLo = Number(lo) || 0;
          const aHi = Number(hi) || 0;
          if (aHi < 0.05) return "< 0.1%";
          const sLo = aLo < 0.05 ? "<0.1" : aLo.toFixed(1);
          const sHi = aHi < 10 ? aHi.toFixed(1) : String(Math.round(aHi));
          return `${sLo}–${sHi}%`;
        };
        const areaText =
          a.zone15YrSqMi >= 0.3
            ? `${a.zone15YrSqMi.toFixed(2)} sq mi`
            : `${Math.max(1, Math.round(a.zone15YrAcres))} acres`;
        const reach5Str =
          a.reach5YrMi >= 0.2 ? `${a.reach5YrMi.toFixed(1)} mi` : `${Math.round(a.reach5YrMi * 5280)} ft`;
        if (mobilePeekEl) {
          const siteCnt = up.counts?.total ?? 0;
          const siteCls = siteCnt > 0 ? "fsc-peek-chip is-alert fsc-peek-chip-btn" : "fsc-peek-chip is-muted fsc-peek-chip-btn";
          const wwChip = wq && !captureLazyLoading
            ? `<span class="fsc-peek-chip num">${fmtPct(wq.pctTotal[1])} WW</span>`
            : "";
          mobilePeekEl.innerHTML = `
            ${wwChip}
            <span class="fsc-peek-chip num">${a.speedFtDay.toFixed(1)} ft/d</span>
            <span class="fsc-peek-chip num">5-yr ${reach5Str}</span>
            <button type="button" class="${siteCls} num" data-fsc-expand="true">${siteCnt} site${siteCnt === 1 ? "" : "s"}</button>
          `;
          mobilePeekEl.classList.remove("is-hidden");
        }
        if (titleEl) titleEl.textContent = `Water Flows From the ${a.flowFromCompass} (${Math.round(a.flowFromDeg)}°)`;
        if (bodyEl) {
          const dryNote = a.usedFallbackFromDryShallow
            ? ` (Water table here is ~${Math.round(a.waterTableDepthFt)} ft deep, deeper than 25 ft, so flow uses the shallowest saturated horizon.)`
            : "";
          const flankNote = a.isMountainFlank
            ? " Mountain-flank fractured bedrock has sparse well logs and lower calibration certainty than the valley alluvium."
            : "";
          bodyEl.textContent =
            `At ${a.depthLabel.toLowerCase()}, groundwater moves ~${a.speedFtDay.toFixed(1)} ft/day from the ${a.flowFromCompass}. Activities inside the shaded ${areaText} upgradient zone can reach this spot within 1–15 years.${dryNote}${flankNote}`;
        }

        if (capReportEl) {
          capReportEl.classList.remove("is-hidden");

          // 1. 3-tile KPI summary grid
          let kpiHtml = "";
          if (wq) {
            const d = wq.dilution;
            const sepC = wq.septicCounts;
            const sanN = wq.sanitaryFacilities.length;
            const unvParts = [];
            if (sepC.unknown > 0) unvParts.push(`${sepC.unknown} unverified`);
            if (sepC.outsideGap > 0) unvParts.push(`${sepC.outsideGap} outside 2018 survey`);
            const unvNote = unvParts.length ? `<span class="fsc-cap-kpi-note">${esc(unvParts.join(" · "))}</span>` : "";
            let vadoseNote = "";
            if (sepC.total > 0 && wq.vadose) {
              const v = wq.vadose;
              const vParts = [];
              if (v.shallow15Count > 0 && v.deep50Count > 0) {
                vParts.push(`${v.shallow15Count} <15 ft · ${v.deep50Count} >50 ft DTW`);
              } else if (v.shallow15Count > 0) {
                vParts.push(`${v.shallow15Count} <15 ft DTW`);
              } else if (v.deep50Count > 0) {
                vParts.push(`${v.deep50Count} >50 ft DTW`);
              } else if (v.mid50Count > 0) {
                vParts.push(`${v.mid50Count} 15–50 ft DTW`);
              }
              const lagStr =
                v.avgVadoseLagYr < 0.05
                  ? "<0.1 yr"
                  : v.avgVadoseLagYr >= 10
                    ? `${Math.round(v.avgVadoseLagYr)} yr`
                    : `${v.avgVadoseLagYr.toFixed(1)} yr`;
              vParts.push(`${lagStr} soil lag`);
              if (v.divertPct >= 5) {
                vParts.push(`~${Math.round(v.deliveryPct)}% reaches WT`);
              }
              vadoseNote = `<span class="fsc-cap-kpi-sub num">${esc(vParts.join(" · "))}</span>`;
            }
            const extraChips = [];
            if (wq.industrialDrains5ak.length > 0) {
              extraChips.push(`<span class="fsc-cap-chip is-muted">${wq.industrialDrains5ak.length} industrial drain${wq.industrialDrains5ak.length === 1 ? "" : "s"} (5A/5K, 0% sewage)</span>`);
            }
            const fuelCnt = (wq.sourceFlags.openLustCount || 0) + (wq.sourceFlags.vrpCount || 0);
            if (fuelCnt > 0) {
              extraChips.push(`<span class="fsc-cap-chip is-amber">${fuelCnt} active fuel/VRP site${fuelCnt === 1 ? "" : "s"}</span>`);
            }
            const extraChipsHtml = extraChips.length ? `<div class="fsc-cap-chip-row">${extraChips.join("")}</div>` : "";
            const qGwStr = d.qGwM2d[1] >= 1 ? d.qGwM2d[1].toFixed(1) : d.qGwM2d[1].toFixed(2);
            const ratioStr = d.dilutionRatio != null ? ` · 1 : ${d.dilutionRatio.toLocaleString("en-US")}` : "";
            let modelCheckStr = `Est. NO3-N ${wq.estNo3[1].toFixed(2)} mg/L`;
            if (wq.vplSummary?.ready && wq.vplSummary.active) {
              const no3Show = Number(wq.vplSummary.nitrateWS ?? wq.vplSummary.nitrateDepth ?? 0);
              modelCheckStr = `M8a 2026: NO3 ${no3Show.toFixed(2)} mg/L`;
              if ((wq.vplSummary.pfas ?? 0) >= 0.2) {
                modelCheckStr += ` · PFAS ${Number(wq.vplSummary.pfas).toFixed(1)} ppt`;
              }
            }
            kpiHtml = `
              <div class="fsc-cap-kpi-grid">
                <div class="fsc-cap-kpi">
                  <span class="fsc-cap-kpi-lbl">Est. Wastewater Share</span>
                  <span class="fsc-cap-kpi-val num">${captureLazyLoading ? "…" : fmtPct(wq.pctTotal[1])}</span>
                  <span class="fsc-cap-kpi-sub num">${captureLazyLoading ? "Loading septic inventory…" : `Range ${fmtPctRange(wq.pctTotal[0], wq.pctTotal[2])}`}</span>
                  <span class="fsc-cap-kpi-sub num">${fmtPct(wq.pctSeptic[1])} septic · ${fmtPct(wq.pctUic[1])} injection/UIC</span>
                  <span class="fsc-cap-regime-badge is-${esc(d.regimeTone)}">${esc(d.regimeLabel)}</span>
                </div>
                <div class="fsc-cap-kpi">
                  <span class="fsc-cap-kpi-lbl">Upgradient Systems in Flow</span>
                  <span class="fsc-cap-kpi-val num">${captureLazyLoading ? "…" : `${sepC.total.toLocaleString("en-US")} septics · ${sanN} UIC`}</span>
                  <span class="fsc-cap-kpi-sub num">${sepC.tier1} &lt;1 yr · ${sepC.tier2} 1–5 yr · ${sepC.tier3} 5–15 yr</span>
                  ${vadoseNote}
                  ${unvNote}
                  ${extraChipsHtml}
                </div>
                <div class="fsc-cap-kpi">
                  <span class="fsc-cap-kpi-lbl">Dilution &amp; 3D Model Check</span>
                  <span class="fsc-cap-kpi-val num">q<sub>gw</sub> ${qGwStr} m²/d</span>
                  <span class="fsc-cap-kpi-sub num">${esc(depthPreset.shortLabel)} well · WT ~${Math.round(a.waterTableDepthFt)} ft${esc(ratioStr)}</span>
                  <span class="fsc-cap-kpi-sub num">${esc(modelCheckStr)}</span>
                </div>
              </div>
            `;
          } else {
            kpiHtml = `
              <div class="fsc-cap-stats num">
                <div class="fsc-cap-stat">
                  <span class="fsc-cap-stat-val">${a.speedFtDay.toFixed(1)} ft/d</span>
                  <span class="fsc-cap-stat-lbl">Flow speed</span>
                </div>
                <div class="fsc-cap-stat">
                  <span class="fsc-cap-stat-val">~${Math.round(a.waterTableDepthFt)} ft</span>
                  <span class="fsc-cap-stat-lbl">Water table</span>
                </div>
                <div class="fsc-cap-stat">
                  <span class="fsc-cap-stat-val">${reach5Str}</span>
                  <span class="fsc-cap-stat-lbl">5-yr reach</span>
                </div>
              </div>
            `;
          }

          // 2. Map overlay toggle for upgradient septics
          const septicToggleHtml = wq
            ? `
              <div class="fsc-cap-toggle-row">
                <label class="fsc-cap-toggle-lbl">
                  <input type="checkbox" data-cap-toggle-septics="true"${captureShowSeptics ? " checked" : ""} />
                  <span>Show upgradient septics on map (<span class="num">${wq.septicCounts.total.toLocaleString("en-US")}</span>)</span>
                </label>
                ${captureLazyLoading ? `<span class="fsc-cap-loading-note">Loading septic inventory…</span>` : ""}
              </div>
            `
            : "";

          // 3. "What Is Likely to Be in Your Water" section
          let constituentsHtml = "";
          if (wq && wq.constituents.length > 0) {
            const prominent = wq.constituents.filter((c) => c.tier !== "low");
            const lowList = wq.constituents.filter((c) => c.tier === "low");
            const promRows = prominent
              .map((c) => {
                const badgeCls = c.tier === "likely" ? "is-likely" : "is-possible";
                const measHtml = c.measuredNote
                  ? `<span class="fsc-cap-const-meas num">${esc(c.measuredNote)}</span>`
                  : "";
                return `
                  <div class="fsc-cap-const-row">
                    <div class="fsc-cap-const-head">
                      <span class="fsc-cap-const-name">${esc(c.name)}</span>
                      <span class="fsc-cap-const-badge ${badgeCls}">${esc(c.tierLabel)}</span>
                    </div>
                    <p class="fsc-cap-const-reason">${esc(c.reason)}</p>
                    ${measHtml}
                  </div>
                `;
              })
              .join("");

            let lowHtml = "";
            if (lowList.length > 0) {
              const lowNames = lowList.map((c) => c.name).join(", ");
              const lowDetailRows = lowList
                .map(
                  (c) => `
                    <div class="fsc-cap-const-row is-compact">
                      <div class="fsc-cap-const-head">
                        <span class="fsc-cap-const-name">${esc(c.name)}</span>
                        <span class="fsc-cap-const-badge is-low">${esc(c.tierLabel)}</span>
                      </div>
                      <p class="fsc-cap-const-reason">${esc(c.reason)}</p>
                    </div>
                  `
                )
                .join("");
              lowHtml = `
                <details class="fsc-cap-low-details">
                  <summary class="fsc-cap-low-summary">
                    <span class="fsc-cap-const-badge is-low">Low · Background (${lowList.length})</span>
                    <span class="fsc-cap-low-names">${esc(lowNames)}</span>
                  </summary>
                  <div class="fsc-cap-const-list">${lowDetailRows}</div>
                </details>
              `;
            }

            let wqpLineHtml = "";
            if (wq.nearestWqp) {
              const nw = wq.nearestWqp;
              const vals = [];
              if (nw.nitrateN != null) vals.push(`NO3-N ${nw.nitrateN.toFixed(2)} mg/L`);
              if (nw.chloride != null) vals.push(`Cl ${nw.chloride.toFixed(1)} mg/L`);
              if (nw.arsenic != null) vals.push(`As ${nw.arsenic.toFixed(1)} ug/L`);
              if (nw.ecoli != null) vals.push(`E. coli ${nw.ecoli} CFU/100 mL`);
              if (vals.length > 0) {
                wqpLineHtml = `
                  <p class="fsc-cap-wqp-line num">
                    Nearest public WQP ${esc(nw.siteType.toLowerCase())} (${esc(nw.name)}, ${(nw.distM / 1000).toFixed(1)} km): ${esc(vals.join(" · "))}${nw.sampleDate ? ` (${esc(nw.sampleDate.slice(0, 10))})` : ""}
                  </p>
                `;
              }
            }

            constituentsHtml = `
              <div class="fsc-cap-section">
                <div class="fsc-cap-list-head">
                  <span>What Is Likely to Be in Your Water</span>
                  <span class="num">${prominent.length} flagged · ${lowList.length} background</span>
                </div>
                <div class="fsc-cap-const-list">${promRows || '<p class="fsc-cap-empty">No elevated contaminant pathways flagged; all 7 groups sit near valley background.</p>'}</div>
                ${lowHtml}
                ${wqpLineHtml}
              </div>
            `;
          }

          // 4. Expandable dilution math & assumptions
          let mathHtml = "";
          if (wq) {
            const d = wq.dilution;
            const facLines = wq.sanitaryFacilities.length
              ? wq.sanitaryFacilities
                  .map(
                    (f) =>
                      `<li>${esc(f.name)} — ${f.flowGpdMid.toLocaleString("en-US")} gpd mid, ${f.effluentNMid.toFixed(1)} mg/L N, ${f.screenM} m screen</li>`
                  )
                  .join("")
              : "<li>None in active capture zone</li>";
            const v = wq.vadose;
            const pctConsMid = Array.isArray(d.pctConservative) ? d.pctConservative[1] : wq.pctTotal[1];
            const lagMathStr = v
              ? v.avgVadoseLagYr < 0.05
                ? "&lt;0.1 yr"
                : v.avgVadoseLagYr >= 10
                  ? `${Math.round(v.avgVadoseLagYr)} yr`
                  : `${v.avgVadoseLagYr.toFixed(1)} yr`
              : "";
            const vadoseMathHtml = v
              ? `
                    <span>Percolation to WT: ~${Math.round(v.deliveryPct)}% (${Math.round(v.divertPct)}% slope bypass · ${Math.round(v.etLossPct)}% ET)</span>
                    <span>Soil transit lag: ${lagMathStr}</span>
                    <span>Conservative solute share: ${fmtPct(pctConsMid)}</span>`
              : "";
            mathHtml = `
              <details class="fsc-cap-math-details">
                <summary class="fsc-cap-mit-summary">Show dilution math &amp; assumptions</summary>
                <div class="fsc-cap-math-body num">
                  <div class="fsc-cap-math-grid">
                    <span>Darcy q<sub>0</sub>: ${d.q0Mday.toFixed(3)} m/d</span>
                    <span>Porosity n<sub>e</sub>: ${d.neEff.toFixed(2)}</span>
                    <span>Pore v: ${d.vPoreMday.toFixed(2)} m/d</span>
                    <span>Mix b<sub>mix</sub>: ${d.bMixM[2]}–${d.bMixM[0]} m</span>
                    <span>Dilution q<sub>gw</sub>: ${d.qGwM2d[2].toFixed(2)}–${d.qGwM2d[0].toFixed(2)} m²/d</span>
                    <span>Mean path L: ${Math.round(d.meanAdvLengthM).toLocaleString("en-US")} m</span>
                    <span>River atten: ${d.riverAttenPct.toFixed(1)}%</span>
                    <span>Vadose N factor: ${d.vadoseN[0].toFixed(2)}–${d.vadoseN[2].toFixed(2)}</span>${vadoseMathHtml}
                  </div>
                  <p class="fsc-cap-math-note">
                    Domestic septic flow: 160 / 246 / 360 gpd (Low / Mid / High) at 42 mg/L raw N (0.5x N for Advanced Treatment); +8.5% post-2018 gap on High bound.
                  </p>
                  <div class="fsc-cap-math-facs">
                    <span class="fsc-cap-math-subhead">Active sanitary UIC / WWTP sites included:</span>
                    <ul>${facLines}</ul>
                  </div>
                  <p class="fsc-cap-math-cite">
                    Sources: Trihydro 2024 WQMP; Nelson Eng. &amp; Alder Env. 2018; WDEQ Class V UIC; USGS SIR 2013-5184 &amp; 2009-5160; M8a 3D Transport.
                  </p>
                </div>
              </details>
            `;
          }

          // 5. Existing clickable upgradient sources list + mitigated sites + well-testing CTA
          let listHtml = "";
          if (up.activeSources.length > 0) {
            const items = up.activeSources
              .map((s, idx) => {
                const tierCls = s.tier === 1 ? "is-t1" : s.tier === 2 ? "is-t2" : "is-t3";
                const contamStr = s.contaminants.length ? s.contaminants.map((c) => c.toUpperCase()).join(", ") : s.category;
                return `
                  <button type="button" class="fsc-cap-src-btn" data-cap-src-idx="${idx}">
                    <span class="fsc-cap-src-main">
                      <span class="fsc-cap-src-name">${esc(s.name)}</span>
                      <span class="fsc-cap-src-sub num">${esc(contamStr)} · ${s.distanceMi.toFixed(2)} mi upgradient</span>
                    </span>
                    <span class="fsc-cap-tier-pill ${tierCls} num">${esc(s.travelLabel)}</span>
                  </button>
                `;
              })
              .join("");
            listHtml = `
              <div class="fsc-cap-list-head">
                <span>Upstream Mapped Sites (${up.counts.total})</span>
                <span class="num">${up.counts.tier1} in 1-yr · ${up.counts.tier2} in 5-yr</span>
              </div>
              <div class="fsc-cap-list">${items}</div>
            `;
          } else {
            listHtml = `
              <div class="fsc-cap-list-head">
                <span>Upstream Mapped Sites (0 active)</span>
                <span class="num">${up.counts.mitigated} historical</span>
              </div>
              <p class="fsc-cap-empty">No open WDEQ/EPA regulatory sites fall inside this 15-year capture zone. Watch for unmapped private septic systems, turf/fertilizer, or fuel storage inside the shaded upgradient area.</p>
            `;
          }
          let mitHtml = "";
          if (up.mitigatedSources && up.mitigatedSources.length > 0) {
            const mitItems = up.mitigatedSources
              .map((s, idx) => {
                const contamStr = s.contaminants.length ? s.contaminants.map((c) => c.toUpperCase()).join(", ") : s.category;
                return `
                  <button type="button" class="fsc-cap-src-btn is-mit" data-cap-mit-idx="${idx}">
                    <span class="fsc-cap-src-main">
                      <span class="fsc-cap-src-name">${esc(s.name)}</span>
                      <span class="fsc-cap-src-sub num">${esc(contamStr)} · ${esc(s.status)}</span>
                    </span>
                    <span class="fsc-cap-tier-pill is-mit num">${esc(s.travelLabel)}</span>
                  </button>
                `;
              })
              .join("");
            mitHtml = `
              <details class="fsc-cap-mit-details">
                <summary class="fsc-cap-mit-summary num">Historical / Resolved Sites (${up.mitigatedSources.length})</summary>
                <div class="fsc-cap-list">${mitItems}</div>
              </details>
            `;
          }
          const testingCtaHtml = `
            <div class="fsc-cap-testing-cta">
              <button type="button" class="btn-link fsc-cap-testing-btn" data-cap-open-testing="true">
                Check well testing eligibility at this spot →
              </button>
            </div>
          `;
          capReportEl.innerHTML = `${kpiHtml}${septicToggleHtml}${constituentsHtml}${mathHtml}${listHtml}${mitHtml}${testingCtaHtml}`;
        }
      }

      if (keyEl) {
        keyEl.classList.remove("is-hidden");
        keyEl.innerHTML = renderFocusStoryKeyHtml(
          "Capture Zone Key",
          [
            { color: CAPTURE_TIERS[0].chipHex, name: "1-Year Zone", range: "Immediate concern" },
            { color: CAPTURE_TIERS[1].chipHex, name: "5-Year Zone", range: "Priority protection" },
            { color: CAPTURE_TIERS[2].chipHex, name: "15-Year Area", range: "Recharge zone" },
            { color: "#a84a28", name: "Upgradient Septic", range: "Mapped parcel dot" },
            { color: "#c93b2b", name: "Ringed Site", range: "UIC / regulatory site", kind: "ring" },
          ],
          "Animated blue dots show groundwater flowing upgradient → into your location."
        );
      }

      if (metaEl) metaEl.innerHTML = "";
      if (hintEl) hintEl.textContent = "Click anywhere on the valley floor to check your location";
    }
    updateFocusSheetToggleLabel();
  }

  function refreshCaptureWaterQuality(analysis, upgradient) {
    if (!analysis || !analysis.valid) {
      captureWaterQuality = null;
      return null;
    }
    const vplSummary =
      valleyPlumes && typeof valleyPlumes.samplePointSummary === "function"
        ? valleyPlumes.samplePointSummary(analysis.lat, analysis.lon, { depthKey: captureDepthKey })
        : null;
    captureWaterQuality = evaluateCaptureWaterQuality({
      analysis,
      flowField: loadedFlowField,
      flowField3d: loadedFlowField3D,
      septicGeojson: captureSepticCache,
      wastewaterGapSummary: captureGapCache,
      upgradientSources: upgradient,
      wqStationsGeojson: captureWqpCache,
      vplSummary,
      benzenePpb: vplSummary?.benzene ?? null,
      depthKey: captureDepthKey,
    });
    return captureWaterQuality;
  }

  function runCaptureZoneAnalysis({ fitBounds = false } = {}) {
    if (!loadedFlowField) return;
    const seq = captureRunSeq;
    const analysis = createCaptureZoneAnalysis({
      flowField: loadedFlowField,
      flowField3d: loadedFlowField3D,
      lon: captureLon,
      lat: captureLat,
      depthKey: captureDepthKey,
      maxYears: 15,
      numParticles: 240,
    });
    captureAnalysis = analysis;
    const features = verifiedSources?.getFeatures?.() || [];
    captureUpgradient = evaluateUpgradientSources(analysis, { type: "FeatureCollection", features });

    const needsLazy =
      !captureSepticCache ||
      !captureGapCache ||
      !captureWqpCache ||
      !(valleyPlumes?.getMeta?.()?.initialized);
    captureLazyLoading = Boolean(analysis.valid && !captureSepticCache);

    const wq = refreshCaptureWaterQuality(analysis, captureUpgradient);
    if (captureOverlay) {
      captureOverlay.setActive(focusedView === "capture");
      captureOverlay.setAnalysis(analysis, captureUpgradient, {
        upgradientSeptics: wq?.upgradientSeptics || [],
        showSeptics: captureShowSeptics,
      });
    }
    renderFocusStoryCard();
    updateMapCoordsPill();
    scheduleUrlSync();

    if (analysis.valid && needsLazy) {
      Promise.all([
        captureSepticCache ? Promise.resolve(captureSepticCache) : loadSeptic().catch(() => null),
        captureGapCache ? Promise.resolve(captureGapCache) : loadWastewaterGapSummary().catch(() => null),
        captureWqpCache ? Promise.resolve(captureWqpCache) : loadWqpStations().catch(() => null),
        valleyPlumes && !valleyPlumes.getMeta?.()?.initialized
          ? valleyPlumes.init().catch(() => null)
          : Promise.resolve(null),
      ])
        .then(([septicData, gapData, wqpData]) => {
          if (septicData) captureSepticCache = septicData;
          if (gapData) captureGapCache = gapData;
          if (wqpData) captureWqpCache = wqpData;
          captureLazyLoading = false;
          if (focusedView !== "capture" || seq !== captureRunSeq || captureAnalysis !== analysis) {
            return;
          }
          const updatedWq = refreshCaptureWaterQuality(analysis, captureUpgradient);
          if (captureOverlay) {
            captureOverlay.setAnalysis(analysis, captureUpgradient, {
              upgradientSeptics: updatedWq?.upgradientSeptics || [],
              showSeptics: captureShowSeptics,
            });
          }
          renderFocusStoryCard();
        })
        .catch(() => {
          captureLazyLoading = false;
        });
    }

    if (fitBounds && analysis.valid && analysis.grid && waterMap?.map) {
      const g = analysis.grid;
      try {
        const fitPad = getFocusedFitPadding();
        waterMap.map.fitBounds(
          [
            [g.south, g.west],
            [g.north, g.east],
          ],
          { ...fitPad, maxZoom: 14, animate: true }
        );
      } catch (_err) {
        flyToFocusedTarget({ center: [captureLon, captureLat], zoom: 12.5 });
      }
    }
  }

  function stepTimelineStoryTo(nextIdx, { animate = true } = {}) {
    stopFocusAnimations();
    if (!isTimelineStory(focusedView)) return;
    const cfg = TIMELINE_STORIES[focusedView];
    const steps = cfg.steps;
    const clamped = Math.max(0, Math.min(steps.length - 1, nextIdx));
    const step = steps[clamped];
    const targetYear = step.year;
    const targetScenario = step.scenario || "historical";
    const targetGpm = Number(step.gpm) || 0;

    currentScenarioKey = targetScenario;
    currentDewateringGpm = targetGpm;

    if (!animate || targetYear <= currentYear) {
      focusPfasStepIdx = clamped;
      syncYearToLayers(targetYear, { scrubbing: false });
      renderFocusStoryCard();
      scheduleUrlSync();
      return;
    }
    focusIsAnimating = true;
    renderFocusStoryCard();
    const storyKey = focusedView;
    const span = Math.max(1, targetYear - currentYear);
    const stepMs = Math.max(70, Math.min(140, Math.round(1450 / span)));
    focusAnimTimer = setInterval(() => {
      if (focusedView !== storyKey) {
        stopFocusAnimations();
        return;
      }
      const nextYr = Math.min(targetYear, currentYear + 1);
      syncYearToLayers(nextYr, { scrubbing: false });
      if (nextYr >= targetYear) {
        stopFocusAnimations();
        focusPfasStepIdx = clamped;
        scheduleUrlSync();
      }
      renderFocusStoryCard();
    }, stepMs);
  }

  function stepLabStoryTo(nextIdx, { animate = true } = {}) {
    stopFocusAnimations();
    const steps = getActiveLabStory().steps;
    const clamped = Math.max(0, Math.min(steps.length - 1, nextIdx));
    const targetDay = steps[clamped].day;
    const startDay = Math.max(0, Number(flowStore.getState().timeDays) || 0);
    if (!animate || targetDay <= startDay) {
      focusLabStepIdx = clamped;
      flowStore.setState({ timeDays: targetDay, playing: false });
      renderFocusStoryCard();
      scheduleUrlSync();
      return;
    }
    focusIsAnimating = true;
    renderFocusStoryCard();
    const durationMs = 1350;
    const t0 = performance.now();
    const tick = (now) => {
      if (focusedView !== "lab") {
        stopFocusAnimations();
        return;
      }
      const frac = Math.min(1, (now - t0) / durationMs);
      // Smooth ease-out curve across the timeframe
      const eased = 1 - Math.pow(1 - frac, 2);
      const dayNow = startDay + (targetDay - startDay) * eased;
      flowStore.setState({ timeDays: dayNow, playing: false });
      if (frac >= 1) {
        stopFocusAnimations();
        focusLabStepIdx = clamped;
        flowStore.setState({ timeDays: targetDay, playing: false });
        scheduleUrlSync();
      } else {
        focusLabRaf = requestAnimationFrame(tick);
      }
      renderFocusStoryCard();
    };
    focusLabRaf = requestAnimationFrame(tick);
  }

  function syncFocusedOverlayLayers() {
    if (!waterMap) return;
    if (focusedView) {
      waterMap.setLayerVisible("wqp", false);
      waterMap.setLayerVisible("impaired", false);
      waterMap.setLayerVisible("usgsLive", false);
      waterMap.setLayerVisible("gwLevels", false);
      waterMap.setLayerVisible("springs", false);
      waterMap.setLayerVisible("septic", false);
      if (focusedView === "flow3d" || focusedView === "lab" || focusedView === "capture") {
        waterMap.setLayerVisible("wells", false);
      } else if (isTimelineStory(focusedView)) {
        const cfg = TIMELINE_STORIES[focusedView];
        waterMap.setLayerVisible("wells", Boolean(cfg.showWells));
      }
    } else {
      waterMap.setLayerVisible("wqp", Boolean($("toggle-wqp")?.checked));
      waterMap.setLayerVisible("impaired", Boolean($("toggle-impaired")?.checked));
      waterMap.setLayerVisible("usgsLive", Boolean($("toggle-usgs-live")?.checked));
      waterMap.setLayerVisible("gwLevels", Boolean($("toggle-gw-levels")?.checked));
      waterMap.setLayerVisible("springs", Boolean($("toggle-springs")?.checked));
      waterMap.setLayerVisible("septic", Boolean($("toggle-septic")?.checked));
      waterMap.setLayerVisible("wells", Boolean($("toggle-wells")?.checked));
    }
  }

  function applyFocusedView(fv, { skipFly = false, hydratedParams = null } = {}) {
    const nextFv = fv && FOCUS_VIEW_META[fv] ? fv : null;
    if (nextFv && !focusedView && explorerInitialized) {
      explorerSavedState = {
        contaminants: getCheckedContaminants(),
        horizon: valleyPlumes?.getState()?.horizon || "WS",
        plumeStyle: currentPlumeStyle,
        scenarioKey: currentScenarioKey,
        year: currentYear,
        exploreMode,
        wellsChecked: Boolean($("toggle-wells")?.checked),
        sourcesChecked: Boolean($("toggle-verified-sources")?.checked),
        showMitigated: showMitigatedSources,
      };
    }

    const prevFv = focusedView;
    stopFocusAnimations();
    focusedView = nextFv;
    document.body.classList.toggle("is-focus-view", Boolean(focusedView));
    document.body.classList.toggle("is-focus-pfas", isTimelineStory(focusedView));

    if (!focusedView) {
      captureOverlay?.setActive(false);
      captureOverlay?.clear();
      views.explore?.removeAttribute("data-focus-view");
      $("focus-story-card")?.removeAttribute("data-sheet-state");
      if (prevFv && explorerInitialized) {
        const sliderEl = $("valley-year-slider");
        if (sliderEl) sliderEl.min = "1915";
        const saved = explorerSavedState;
        const restoreContams =
          saved && Array.isArray(saved.contaminants) && saved.contaminants.length
            ? saved.contaminants
            : ["nitrate", "pfas"];
        setCheckedContaminants(restoreContams);
        const restoreWells = saved ? saved.wellsChecked : true;
        const cbWells = $("toggle-wells");
        if (cbWells) cbWells.checked = restoreWells;
        const restoreSources = saved ? saved.sourcesChecked : true;
        const cbSrc = $("toggle-verified-sources");
        if (cbSrc) cbSrc.checked = restoreSources;
        valleyPlumes?.setState({
          contaminants: restoreContams,
          horizon: saved?.horizon || "WS",
          renderStyle: saved?.plumeStyle || "multilayer",
          distinctHazardColors: false,
        });
        setPlumeRenderStyle(saved?.plumeStyle || "multilayer");
        verifiedSources?.setFilter({
          visible: restoreSources,
          activeContaminants: restoreContams,
          filterByContaminant: false,
          hideMitigated: !showMitigatedSources,
        });
        syncFocusedOverlayLayers();
        const restoreScen = saved?.scenarioKey || "historical";
        const restoreYr = saved?.year ?? 2026;
        const restoreMode = saved?.exploreMode || "timeline";
        setExploreMode(restoreMode, { autoPickLab: false });
        applyValleyScenario(restoreScen, { flyToDewatering: false });
        if (restoreYr !== currentYear) {
          syncYearToLayers(restoreYr, { scrubbing: false });
        }
        renderHazardBandLegend();
        explorerSavedState = null;
        updateMapCoordsPill();
        requestAnimationFrame(() => waterMap?.invalidateSize());
      }
      return;
    }

    const meta = FOCUS_VIEW_META[focusedView];
    views.explore?.setAttribute("data-focus-view", focusedView);
    if (isPhoneViewport()) {
      setFocusSheetState(getDefaultFocusSheetState(focusedView));
    }
    const kickerEl = $("focus-banner-kicker");
    const titleEl = $("focus-banner-title");
    const descEl = $("focus-banner-desc");
    if (kickerEl) kickerEl.textContent = meta.kicker;
    if (titleEl) titleEl.textContent = meta.title;
    if (descEl) descEl.textContent = meta.desc;

    if (!explorerInitialized) return;
    transectModal?.close?.();
    if (focusedView !== "capture") {
      captureOverlay?.setActive(false);
      captureOverlay?.clear();
    }

    if (isTimelineStory(focusedView)) {
      const cfg = TIMELINE_STORIES[focusedView];
      const stepIdx =
        hydratedParams?.step != null
          ? Math.max(0, Math.min(cfg.steps.length - 1, Number(hydratedParams.step) - 1))
          : 0;
      const targetStep = cfg.steps[stepIdx];
      setExploreMode("timeline", { autoPickLab: false });
      currentScenarioKey = targetStep.scenario || "historical";
      currentDewateringGpm = Number(targetStep.gpm) || 0;
      const sliderEl = $("valley-year-slider");
      if (sliderEl) {
        sliderEl.min = String(cfg.minYear);
        sliderEl.max = String(cfg.maxYear);
      }
      setScrubberLocked(false);
      valleyPlumes?.setState({
        contaminants: [...cfg.contaminants],
        confidence: "holistic",
        horizon: cfg.horizon || "WS",
        renderStyle: cfg.renderStyle || "multilayer",
        distinctHazardColors: Boolean(cfg.distinctHazardColors),
      });
      verifiedSources?.setFilter({
        visible: true,
        activeContaminants: [...cfg.contaminants],
        filterByContaminant: true,
        hideMitigated: Boolean(cfg.hideMitigatedSources),
      });
      syncFocusedOverlayLayers();
      focusPfasStepIdx = stepIdx;
      currentYear = targetStep.year;
      syncYearToLayers(currentYear, { scrubbing: false });
      renderHazardBandLegend();
      renderFocusStoryCard();
      updateMapCoordsPill();
      requestAnimationFrame(() => {
        waterMap?.invalidateSize();
        if (!skipFly) flyToFocusedTarget({ center: cfg.center, zoom: cfg.zoom });
      });
    } else if (focusedView === "flow3d") {
      setExploreMode("flow3d", { autoPickLab: false });
      valleyPlumes?.setState({ contaminants: [] });
      verifiedSources?.setFilter({ visible: false });
      syncFocusedOverlayLayers();
      const targetDepth3d = hydratedParams?.depth3d || "all3";
      applyStreamDepthMode(targetDepth3d, { remember: false });
      ensureFlowField3D();
      renderFocusStoryCard();
      updateMapCoordsPill();
      requestAnimationFrame(() => {
        waterMap?.invalidateSize();
        if (!skipFly) flyToFocusedTarget("all");
      });
    } else if (focusedView === "lab") {
      const hLab = hydratedParams || {};
      setExploreMode("lab", { autoPickLab: true });
      valleyPlumes?.setState({ contaminants: [] });
      verifiedSources?.setFilter({ visible: false });
      syncFocusedOverlayLayers();
      syncWellsYearFilter();
      applyStreamDepthMode("off", { remember: false });
      if (hLab.contam && LAB_STORY_CATALOG[hLab.contam]) {
        focusLabContaminant = hLab.contam;
      }
      if (hLab.qty && ["small", "medium", "large"].includes(hLab.qty)) {
        focusLabQuantity = hLab.qty;
      }
      const labSteps = getActiveLabStory().steps;
      const targetLabIdx =
        hLab.step != null
          ? Math.max(0, Math.min(labSteps.length - 1, Number(hLab.step) - 1))
          : 0;
      const targetLabDay =
        hLab.day != null && Number.isFinite(Number(hLab.day))
          ? Number(hLab.day)
          : labSteps[targetLabIdx].day;
      const hasCustomCoord = Number.isFinite(hLab.lat) && Number.isFinite(hLab.lon);
      focusLabStepIdx = targetLabIdx;
      focusLabLatestStats = null;
      focusLabLocationLabel = hasCustomCoord
        ? `Custom (${hLab.lat.toFixed(3)}° N, ${Math.abs(hLab.lon).toFixed(3)}° W)`
        : "Wilson";
      const targetContam = focusLabContaminant;
      const targetQty = focusLabQuantity;
      const seq = ++labHydrationSeq;
      if (hasCustomCoord) {
        flowStore.dropAt(hLab.lon, hLab.lat, {
          scenarioId: "custom",
          contaminantId: targetContam,
          sourceQuantity: targetQty,
          plumeEnabled: true,
          pickMode: true,
          playing: false,
          timeDays: targetLabDay,
        });
      } else {
        flowStore.setState({
          contaminantId: targetContam,
          sourceQuantity: targetQty,
          plumeEnabled: true,
          pickMode: true,
          playing: false,
          timeDays: targetLabDay,
        });
      }
      const prefersReducedMotion =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
      const hasExplicitStep = hLab.step != null || (hLab.day != null && Number.isFinite(Number(hLab.day)));
      Promise.all([ensureFlowField().catch(() => null), loadRiskSimulations().catch(() => null)])
        .then(() => {
          if (focusedView !== "lab" || seq !== labHydrationSeq) return;
          if (hasCustomCoord) {
            flowStore.dropAt(hLab.lon, hLab.lat, {
              scenarioId: "custom",
              contaminantId: targetContam,
              sourceQuantity: targetQty,
              plumeEnabled: true,
              pickMode: true,
              playing: false,
              timeDays: targetLabDay,
            });
          } else {
            flowStore.applyScenario("wilson_septic");
            flowStore.setState({
              contaminantId: targetContam,
              sourceQuantity: targetQty,
              plumeEnabled: true,
              pickMode: true,
              playing: false,
              timeDays: targetLabDay,
            });
          }
          renderFocusStoryCard();
          updateMapCoordsPill();
          if (!prefersReducedMotion) {
            startLabAutoPlay({ fromStart: !hasExplicitStep });
          }
        })
        .catch(() => null);
      renderFocusStoryCard();
      updateMapCoordsPill();
      requestAnimationFrame(() => {
        waterMap?.invalidateSize();
        if (!skipFly) {
          const flyLon = hasCustomCoord ? hLab.lon : -110.875;
          const flyLat = hasCustomCoord ? hLab.lat : 43.488;
          flyToFocusedTarget({ center: [flyLon, flyLat], zoom: 13 });
        }
      });
    } else if (focusedView === "capture") {
      const hCap = hydratedParams || {};
      if (hCap.depth && CAPTURE_DEPTH_PRESETS[hCap.depth]) {
        captureDepthKey = hCap.depth;
      }
      if (Number.isFinite(hCap.lat) && Number.isFinite(hCap.lon)) {
        captureLat = hCap.lat;
        captureLon = hCap.lon;
        capturePresetId = hCap.preset || "custom";
        const matchedPreset = CAPTURE_LOCATION_PRESETS.find((p) => p.id === capturePresetId);
        captureLocationLabel =
          matchedPreset && capturePresetId !== "custom"
            ? matchedPreset.label
            : `${captureLat.toFixed(3)}° N, ${Math.abs(captureLon).toFixed(3)}° W`;
      } else if (hCap.preset && CAPTURE_PRESET_COORDS[hCap.preset]) {
        const matchedPreset = CAPTURE_LOCATION_PRESETS.find((p) => p.id === hCap.preset);
        capturePresetId = hCap.preset;
        captureLat = CAPTURE_PRESET_COORDS[hCap.preset].lat;
        captureLon = CAPTURE_PRESET_COORDS[hCap.preset].lon;
        captureLocationLabel = matchedPreset ? matchedPreset.label : hCap.preset;
      }
      setExploreMode("timeline", { autoPickLab: false });
      valleyPlumes?.setState({ contaminants: [], distinctHazardColors: false });
      verifiedSources?.setFilter({
        visible: true,
        filterByContaminant: false,
        hideMitigated: true,
      });
      syncFocusedOverlayLayers();
      applyStreamDepthMode("off", { remember: false });
      flowStore.setState({
        plumeEnabled: false,
        playing: false,
        pickMode: true,
      });
      captureOverlay?.setActive(true);
      renderFocusStoryCard();
      updateMapCoordsPill();
      const seq = ++captureRunSeq;
      Promise.all([ensureFlowField().catch(() => null), ensureFlowField3D().catch(() => null)])
        .then(() => {
          if (focusedView !== "capture" || seq !== captureRunSeq) return;
          runCaptureZoneAnalysis({ fitBounds: !skipFly });
        })
        .catch(() => null);
      requestAnimationFrame(() => {
        waterMap?.invalidateSize();
        if (!skipFly && !captureAnalysis) {
          flyToFocusedTarget({ center: [captureLon, captureLat], zoom: 12.5 });
        }
      });
    }
  }

  function formatYearLabel(year, scenarioKey) {
    const yr = Math.round(Number(year) || 2026);
    if (scenarioKey === "dewatering") {
      return currentDewateringGpm > 0 ? `2026 Dewatering (${currentDewateringGpm} GPM)` : "2026 Dewatering (0 GPM)";
    }
    if (yr === 2026) return "2026 Today";
    if (yr > 2026) {
      if (focusedView === "pfas") return `${yr} Projected`;
      return scenarioKey === "mitigated_2036" ? `${yr} Mitigated` : `${yr} Status Quo`;
    }
    return String(yr);
  }

  function setScrubberLocked(locked) {
    const isLocked = Boolean(locked);
    const tip = isLocked ? "2026 Dewatering Stress Test (150/400 GPM)" : "";
    const scrubberEl = $("valley-scrubber");
    const sliderEl = $("valley-year-slider");
    const playBtn = $("btn-scrubber-play");
    const chipsWrap = $("valley-year-chips");

    if (scrubberEl) {
      scrubberEl.classList.toggle("is-locked", isLocked);
      if (tip) scrubberEl.title = tip;
      else scrubberEl.removeAttribute("title");
    }
    if (sliderEl) {
      sliderEl.disabled = isLocked;
      sliderEl.setAttribute("aria-disabled", String(isLocked));
      if (tip) sliderEl.title = tip;
      else sliderEl.removeAttribute("title");
    }
    if (playBtn) {
      playBtn.disabled = isLocked;
      playBtn.setAttribute("aria-disabled", String(isLocked));
      if (tip) playBtn.title = tip;
      else playBtn.removeAttribute("title");
    }
    if (chipsWrap) {
      chipsWrap.querySelectorAll(".year-chip, .scrubber-chip").forEach((chip) => {
        chip.disabled = isLocked;
        chip.setAttribute("aria-disabled", String(isLocked));
        if (tip) chip.title = tip;
        else chip.removeAttribute("title");
      });
    }
  }

  function lookupYearSummary(year, scenarioKey) {
    const sum = valleySummaryCache;
    if (!sum) return null;
    const yr = Math.round(Number(year) || 2026);
    let arr = sum.annual_history_1915_2026 || sum.annual_history_1996_2026;
    if (yr > 2026) {
      arr =
        scenarioKey === "mitigated_2036"
          ? sum.annual_scenario_b_2027_2036
          : sum.annual_scenario_a_2027_2036;
    }
    if (!Array.isArray(arr) || !arr.length) return null;
    let best = arr[0];
    let bestDiff = Math.abs(Number(best.year) - yr);
    for (let i = 1; i < arr.length; i++) {
      const diff = Math.abs(Number(arr[i].year) - yr);
      if (diff < bestDiff) {
        best = arr[i];
        bestDiff = diff;
      }
    }
    return bestDiff <= 1 ? best : null;
  }

  function updateScrubberReadout() {
    const labelEl = $("valley-year-label");
    const statsEl = $("valley-year-stats");
    const sliderEl = $("valley-year-slider");
    const chipsWrap = $("valley-year-chips");

    if (sliderEl) sliderEl.value = String(currentYear);
    if (labelEl) labelEl.textContent = formatYearLabel(currentYear, currentScenarioKey);

    if (chipsWrap) {
      chipsWrap.querySelectorAll(".year-chip").forEach((chip) => {
        chip.classList.toggle("is-active", Number(chip.getAttribute("data-year")) === currentYear);
      });
    }

    if (!statsEl) return;

    if (currentScenarioKey === "dewatering" && valleySummaryCache?.dewatering_2026_benzene) {
      const dw = valleySummaryCache.dewatering_2026_benzene;
      const rec =
        currentDewateringGpm === 400
          ? dw.dewater_400gpm
          : currentDewateringGpm === 150
            ? dw.dewater_150gpm
            : dw.ambient_0gpm;
      if (rec) {
        const mclWellWord = Number(rec.wells_gt5_ppb) === 1 ? "well" : "wells";
        const areaText = formatPlumeArea(rec.area_gt5_ppb_km2);
        statsEl.textContent = `Downtown Benzene L1 peak: ${Math.round(rec.peak_l1_ppb).toLocaleString("en-US")} ppb · ${rec.wells_gt5_ppb} ${mclWellWord} > 5 ppb MCL · ${areaText} > MCL`;
        return;
      }
    }

    const yrRow = lookupYearSummary(currentYear, currentScenarioKey);
    const loadingList = valleyPlumes?.getState()?.loadingContaminants || [];
    const loadingSuffix = loadingList.length ? ` · Loading ${loadingList.join(", ")}…` : "";

    if (focusedView === "pfas") {
      const pfasParts = [formatYearLabel(currentYear, currentScenarioKey)];
      if (currentYear === 1979) pfasParts.push("FAA AFFF foam testing begins at JAC");
      else if (currentYear < 2023) pfasParts.push("Active airport AFFF firefighting foam era");
      else if (currentYear === 2023) pfasParts.push("AFFF eliminated Oct 2023 (replaced with F3 foam)");
      else if (currentYear <= 2026) pfasParts.push("Legacy plume post-AFFF purge (filtration keeps tap water ND)");
      else pfasParts.push("Projected legacy plume migration & attenuation");
      const pfasObj = yrRow?.pfas;
      if (pfasObj && pfasObj.ver_gt4_km2 != null) {
        pfasParts.push(`>4 ppt MCL: ${formatPlumeArea(Number(pfasObj.ver_gt4_km2))}`);
      }
      if (yrRow && yrRow.wseo_wells_total != null) {
        pfasParts.push(`${Number(yrRow.wseo_wells_total).toLocaleString("en-US")} wells`);
      }
      statsEl.textContent = `${pfasParts.join(" · ")}${loadingSuffix}`;
      return;
    }

    const parts = [formatYearLabel(currentYear, currentScenarioKey)];
    const milestoneText =
      (yrRow && (yrRow.era_note || yrRow.milestone || yrRow.headline)) ||
      getEraMilestoneText(currentYear, valleySummaryCache);
    if (milestoneText && currentYear !== 2026) {
      parts.push(String(milestoneText).trim());
    }

    const popRaw = yrRow?.population ?? yrRow?.teton_population ?? estimateTetonPopulation(currentYear);
    if (Number.isFinite(Number(popRaw)) && Number(popRaw) > 0) {
      parts.push(`pop ~${Math.round(Number(popRaw)).toLocaleString("en-US")}`);
    }

    if (yrRow && yrRow.wseo_wells_total != null) {
      const wellsNum = Number(yrRow.wseo_wells_total);
      const wellsTxt = wellsNum.toLocaleString("en-US");
      const wellWord = wellsNum === 1 ? "well" : "wells";
      parts.push(
        currentYear < 1957
          ? `${wellsTxt} WSEO ${wellWord} (pre-1957 permit act)`
          : `${wellsTxt} ${wellWord}`
      );
    } else if (currentYear < 1957) {
      parts.push("pre-1957 permit act");
    }

    if (currentYear < 1979) {
      parts.push("0 PFAS");
    } else if (yrRow && (yrRow.lust_open_count != null || yrRow.lust_resolved_count != null)) {
      const openLust = Number(yrRow.lust_open_count ?? 0);
      const resLust = Number(yrRow.lust_resolved_count ?? 0);
      if (openLust > 0 || resLust > 0 || currentYear >= 1986) {
        parts.push(`${openLust} open / ${resLust} resolved LUSTs`);
      }
    }

    statsEl.textContent = `${parts.join(" · ")}${loadingSuffix}`;
  }

  function updateQuickYearChips(maxYear) {
    const chipsWrap = $("valley-year-chips");
    if (!chipsWrap) return;
    const years =
      focusedView === "pfas"
        ? [1979, 1990, 2005, 2015, 2023, 2026, 2036]
        : maxYear > 2026
          ? [1915, 1959, 1979, 1996, 2026, 2036]
          : [1915, 1959, 1979, 1996, 2026];
    chipsWrap.innerHTML = years
      .map(
        (yr) =>
          `<button type="button" class="year-chip${yr === currentYear ? " is-active" : ""}" data-year="${yr}">${yr}</button>`
      )
      .join("");
  }

  function mapScenarioToPlumeState(scenarioKey, dewateringGpm) {
    if (scenarioKey === "baseline_2036") return { scenario: "baseline", dewateringGpm: 0 };
    if (scenarioKey === "mitigated_2036") return { scenario: "mitigated", dewateringGpm: 0 };
    if (scenarioKey === "dewatering_400") return { scenario: "dewatering_400", dewateringGpm: 400 };
    if (scenarioKey === "dewatering_150") return { scenario: "dewatering_150", dewateringGpm: 150 };
    if (scenarioKey === "dewatering") {
      if (dewateringGpm === 400) return { scenario: "dewatering_400", dewateringGpm: 400 };
      if (dewateringGpm === 150) return { scenario: "dewatering_150", dewateringGpm: 150 };
      return { scenario: "historical", dewateringGpm: 0 };
    }
    return { scenario: "historical", dewateringGpm: 0 };
  }

  function syncYearToLayers(year, { scrubbing = false } = {}) {
    currentYear = Math.round(Number(year) || 2026);
    const mapped = mapScenarioToPlumeState(currentScenarioKey, currentDewateringGpm);
    if (valleyPlumes) {
      valleyPlumes.setState({
        year: currentYear,
        scenario: mapped.scenario,
        dewateringGpm: mapped.dewateringGpm,
        scrubbing,
      });
    }
    if (verifiedSources) {
      verifiedSources.setFilter({ year: Math.min(2026, currentYear) });
    }
    syncWellsYearFilter();
    updateScrubberReadout();
  }

  function setDewateringGpm(gpm, { syncPlumes = true } = {}) {
    currentDewateringGpm = Number(gpm) || 0;
    const grp = $("dewatering-gpm-group");
    if (grp) {
      grp.querySelectorAll("button[data-gpm]").forEach((btn) => {
        const active = Number(btn.getAttribute("data-gpm")) === currentDewateringGpm;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      });
    }
    if (syncPlumes) {
      syncYearToLayers(2026, { scrubbing: false });
      renderHazardBandLegend();
      transectModal?.refreshPlumes?.();
    }
  }

  function applyValleyScenario(scenarioKey, { flyToDewatering = true, dewateringGpm = null } = {}) {
    stopScrubberPlayback();
    let requestedGpm = dewateringGpm != null && Number.isFinite(Number(dewateringGpm)) ? Number(dewateringGpm) : null;
    let normalizedKey = scenarioKey;
    if (scenarioKey === "dewatering_150") {
      normalizedKey = "dewatering";
      if (requestedGpm === null) requestedGpm = 150;
    } else if (scenarioKey === "dewatering_400") {
      normalizedKey = "dewatering";
      if (requestedGpm === null) requestedGpm = 400;
    }
    const validKeys = ["historical", "baseline_2036", "mitigated_2036", "dewatering"];
    const next = validKeys.includes(normalizedKey) ? normalizedKey : "historical";
    currentScenarioKey = next;

    const sel = $("select-valley-scenario");
    if (sel && sel.value !== next) sel.value = next;

    const sliderEl = $("valley-year-slider");
    const dewWrap = $("dewatering-gpm-wrap");
    const is2036 = next === "baseline_2036" || next === "mitigated_2036";
    const isDewater = next === "dewatering";

    if (dewWrap) dewWrap.classList.toggle("is-hidden", !isDewater);

    if (is2036) {
      if (sliderEl) sliderEl.max = "2036";
      currentYear = 2036;
      updateQuickYearChips(2036);
      setScrubberLocked(false);
      setDewateringGpm(0, { syncPlumes: false });
    } else if (isDewater) {
      if (sliderEl) sliderEl.max = "2026";
      currentYear = 2026;
      updateQuickYearChips(2026);
      setScrubberLocked(true);
      // Automatically enable Benzene for Downtown Dewatering Stress Test
      const benzCb = $("toggle-plume-benzene");
      if (benzCb && !benzCb.checked) {
        benzCb.checked = true;
      }
      const checked = focusedView === "pfas" ? ["pfas"] : getCheckedContaminants();
      if (valleyPlumes) valleyPlumes.setState({ contaminants: checked });
      if (verifiedSources) verifiedSources.setFilter({ activeContaminants: checked });
      const targetGpm =
        requestedGpm !== null
          ? requestedGpm
          : currentDewateringGpm === 150 || currentDewateringGpm === 400
            ? currentDewateringGpm
            : 150;
      setDewateringGpm(targetGpm, { syncPlumes: false });
      if (flyToDewatering && waterMap) {
        waterMap.flyToLatLng(43.4815, -110.7625, 14);
      }
    } else {
      if (sliderEl) sliderEl.max = "2026";
      if (currentYear > 2026) currentYear = 2026;
      updateQuickYearChips(2026);
      setScrubberLocked(false);
      setDewateringGpm(0, { syncPlumes: false });
    }

    syncYearToLayers(currentYear, { scrubbing: false });
    renderHazardBandLegend();
    transectModal?.refreshPlumes?.();
  }

  function renderCursorReadout(latlng) {
    const pill = $("plume-cursor-pill");
    if (!pill || !valleyPlumes || !latlng) return;
    const sample = valleyPlumes.sampleAtLatLng(latlng.lat, latlng.lng);
    if (!sample || !sample.active || !sample.activeContaminants.length) {
      if (!cursorPinned) {
        pill.classList.add("is-hidden");
      } else {
        pill.innerHTML = `<span class="plume-cursor-muted">No active plume above display floor (${latlng.lat.toFixed(4)}°N, ${Math.abs(latlng.lng).toFixed(4)}°W)</span>`;
        pill.classList.remove("is-hidden");
      }
      return;
    }

    const items = sample.activeContaminants.slice(0, 3).map((rec) => {
      const mclTag = rec.exceedsMcl
        ? ` <span class="plume-cursor-mcl">${rec.mclMultiple.toFixed(1)}× MCL</span>`
        : "";
      const estTag = rec.isEstimatedOnly ? ` <span class="plume-cursor-est">est.</span>` : "";
      return `<span class="plume-cursor-item">
        <span class="plume-cursor-dot" style="background:${esc(rec.color)};"></span>
        <strong>${esc(rec.label)}</strong> ${fmtConc(rec.displayValue)} ${esc(rec.unit)}${mclTag}${estTag}
      </span>`;
    });

    pill.innerHTML = `
      <span class="plume-cursor-horizon">${esc(sample.horizon)} · ${Math.round(sample.year)}</span>
      ${items.join("")}
    `;
    pill.classList.remove("is-hidden");
  }

  // ---- Lazy Transect Modal (STRICT >= 760px GUARD — never loads hydro_grid.bin on phone!) ----

  async function ensureTransectModal() {
    if (isPhoneViewport()) return null;
    if (transectModal) return transectModal;
    if (!explorerInitialized || !waterMap) return null;
    if (!transectModalPromise) {
      transectModalPromise = import("./transect_modal.js")
        .then(({ createTransectModal }) => {
          if (isPhoneViewport()) return null;
          transectModal = createTransectModal({
            map: waterMap.map,
            valleyPlumes,
            loadPresets: loadCrossSectionPresets,
            loadWells3d,
            loadFaults,
            containerEl: $("transect-dock"),
            getWellYear: (w) => {
              const ym = waterMap?.getWellYearMap?.();
              if (!ym || !w) return null;
              const key = w.id ?? w.wr_number;
              return key != null ? ym.get(String(key)) ?? null : null;
            },
            onDrawModeChange: (active) => {
              for (const btnId of ["btn-draw-transect", "btn-rail-draw-transect"]) {
                const btn = $(btnId);
                if (!btn) continue;
                btn.classList.toggle("is-active", active);
                btn.setAttribute("aria-pressed", String(active));
                btn.textContent = active ? "Cancel Draw" : "Draw Cross-Section";
              }
            },
            onOpenChange: () => {
              requestAnimationFrame(() => waterMap?.invalidateSize());
              scheduleUrlSync();
            },
            onStateChange: () => {
              scheduleUrlSync();
            },
          });
          transectModal.setWellMaxYear?.(computeWellMaxYear());
          return transectModal;
        })
        .catch((err) => {
          transectModalPromise = null;
          console.error("[app] Failed to load transect_modal.js:", err);
          showToast("Unable to load cross-section tool.");
          return null;
        });
    }
    return transectModalPromise;
  }

  // ---- Lazy 3D Subsurface Modal (Three.js loads ONLY when opened!) ----

  async function open3DSubsurfaceModal() {
    const modal = $("subsurface-3d-modal");
    const root = $("subsurface-3d-root");
    if (!modal || !root) return;
    subsurface3DModalOpen = true;
    modal.classList.remove("is-hidden");
    try {
      if (!subsurface3DView) {
        const { createSubsurface3DView } = await import("./subsurface_3d.js");
        subsurface3DView = createSubsurface3DView(root, {
          loadTerrain3d,
          loadWells3d,
        });
      }
      subsurface3DView.setActive(true);
      await subsurface3DView.init();
    } catch (err) {
      root.innerHTML = `<p class="briefing-p">Unable to load 3D subsurface viewer (${esc(err?.message || "unknown error")}).</p>`;
    }
  }

  function close3DSubsurfaceModal() {
    const modal = $("subsurface-3d-modal");
    subsurface3DModalOpen = false;
    modal?.classList.add("is-hidden");
    subsurface3DView?.setActive?.(false);
  }

  // ---- Lazy Explorer Initialization ----

  function ensureExplorerInitialized() {
    if (explorerInitialized) return;
    explorerInitialized = true;

    waterMap = createWaterMap({
      containerId: "map",
      inspector,
      onCountsChange: (key, text) => {
        if (countEls[key]) countEls[key].textContent = text;
      },
      onSelectionChange: (meta) => {
        if (meta && !isHydrating) pendingSelection = null;
        activeSelectionMeta = meta;
        updateMapCoordsPill();
        scheduleUrlSync();
      },
      onPlumeDropClick: (latlng) => {
        if (!latlng) return;
        if (focusedView === "lab") {
          stopFocusAnimations();
          ++labHydrationSeq;
          focusLabStepIdx = 0;
          focusLabLatestStats = null;
          focusLabLocationLabel = `Custom (${latlng.lat.toFixed(3)}° N, ${Math.abs(latlng.lng).toFixed(3)}° W)`;
          flowStore.dropAt(latlng.lng, latlng.lat, {
            scenarioId: "custom",
            contaminantId: focusLabContaminant,
            sourceQuantity: focusLabQuantity,
            plumeEnabled: true,
            pickMode: true,
            playing: false,
            timeDays: 0,
          });
          triggerFlowFieldLoad();
          if (isPhoneViewport() && fscSheetState === "expanded") {
            setFocusSheetState("half");
          }
          renderFocusStoryCard();
          updateMapCoordsPill();
          scheduleUrlSync();
          if (!window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
            startLabAutoPlay({ fromStart: true });
          }
          return;
        }
        if (focusedView === "capture") {
          capturePresetId = "custom";
          captureLon = latlng.lng;
          captureLat = latlng.lat;
          captureLocationLabel = `${latlng.lat.toFixed(3)}° N, ${Math.abs(latlng.lng).toFixed(3)}° W`;
          if (isPhoneViewport()) {
            setFocusSheetState("peek");
          }
          updateMapCoordsPill();
          scheduleUrlSync();
          const seq = ++captureRunSeq;
          Promise.all([ensureFlowField().catch(() => null), ensureFlowField3D().catch(() => null)])
            .then(() => {
              if (focusedView === "capture" && seq === captureRunSeq) {
                runCaptureZoneAnalysis({ fitBounds: false });
              }
            })
            .catch(() => null);
          return;
        }
        flowStore.dropAt(latlng.lng, latlng.lat, {
          scenarioId: "custom",
          plumeEnabled: true,
          pickMode: false,
        });
        triggerFlowFieldLoad();
        updateMapCoordsPill();
        scheduleUrlSync();
        showToast(`Particle drop set to ${latlng.lat.toFixed(4)}° N, ${Math.abs(latlng.lng).toFixed(4)}° W.`);
      },
    });
    waterMap.map.on("moveend", () => scheduleUrlSync());
    waterMap.map.on("zoomend", () => scheduleUrlSync());

    syncWellsToYear = Boolean($("toggle-sync-wells-year")?.checked ?? true);
    showMitigatedSources = Boolean($("toggle-show-mitigated")?.checked ?? false);
    waterMap.setWellPriorityYearFilter(computeWellMaxYear());

    // 0. Explorer Data Loading Gate — hold interaction until plumes, sources & wells finish loading
    const exploreViewEl = views.explore;
    const mapStageEl = $("map-stage");
    let loadingGateEl = null;
    const gateSteps = { plumes: "pending", sources: "pending", wells: "pending" };
    let gateDismissed = false;

    function renderLoadingGate() {
      if (!loadingGateEl) return;
      const doneCount = Object.values(gateSteps).filter((s) => s === "done" || s === "error").length;
      const pct = Math.round((doneCount / 3) * 100);
      const iconFor = (st) => (st === "done" ? "✓" : st === "error" ? "!" : "…");
      const clsFor = (st) => (st === "done" ? "is-done" : st === "error" ? "is-err" : "is-wait");
      const bar = loadingGateEl.querySelector(".elg-bar-fill");
      if (bar) bar.style.width = `${Math.max(12, pct)}%`;
      for (const [k, st] of Object.entries(gateSteps)) {
        const row = loadingGateEl.querySelector(`[data-elg-step="${k}"]`);
        if (row) {
          row.className = `elg-step ${clsFor(st)}`;
          const badge = row.querySelector(".elg-badge");
          if (badge) badge.textContent = iconFor(st);
        }
      }
    }

    function dismissLoadingGate() {
      if (gateDismissed) return;
      gateDismissed = true;
      exploreViewEl?.classList.remove("is-loading-data");
      if (loadingGateEl) {
        const el = loadingGateEl;
        el.classList.add("is-fading");
        loadingGateEl = null;
        setTimeout(() => el.remove(), 220);
      }
      waterMap?.invalidateSize();
    }

    function markGateStep(key, status) {
      gateSteps[key] = status;
      renderLoadingGate();
      const allDone = Object.values(gateSteps).every((s) => s === "done" || s === "error");
      if (allDone) {
        requestAnimationFrame(() => dismissLoadingGate());
      }
    }

    if (mapStageEl) {
      exploreViewEl?.classList.add("is-loading-data");
      loadingGateEl = document.createElement("div");
      loadingGateEl.className = "explorer-loading-gate";
      loadingGateEl.setAttribute("role", "status");
      loadingGateEl.setAttribute("aria-live", "polite");
      loadingGateEl.innerHTML = `
        <div class="elg-card">
          <p class="elg-kicker">Teton County Water Explorer</p>
          <h3 class="elg-title">Loading 3D Groundwater Model &amp; Agency Data</h3>
          <div class="elg-bar"><div class="elg-bar-fill" style="width:12%"></div></div>
          <ul class="elg-steps">
            <li class="elg-step is-wait" data-elg-step="plumes"><span class="elg-badge">…</span><span>3D Contaminant Plumes (1915–2026)</span></li>
            <li class="elg-step is-wait" data-elg-step="sources"><span class="elg-badge">…</span><span>Public-Record Source Sites (WDEQ / EPA)</span></li>
            <li class="elg-step is-wait" data-elg-step="wells"><span class="elg-badge">…</span><span>WSEO Wells &amp; Water Quality Stations</span></li>
          </ul>
        </div>
      `;
      mapStageEl.appendChild(loadingGateEl);
      // Safety ceiling so slow networks never permanently lock the UI
      setTimeout(() => dismissLoadingGate(), 15000);
    }

    // 1. 112-Year Contaminant Plumes Engine
    valleyPlumes = createValleyPlumesController();
    const initialContams = getCheckedContaminants();
    valleyPlumes.setState({
      contaminants: initialContams.length ? initialContams : ["nitrate", "pfas"],
      confidence: "holistic",
      horizon: "WS",
      scenario: "historical",
      year: 2026,
      dewateringGpm: 0,
      renderStyle: currentPlumeStyle,
    });
    valleyPlumes.attachToMap(waterMap.map);
    captureOverlay = createCaptureZoneOverlay(waterMap.map);
    valleyPlumes.subscribe(() => {
      updateScrubberReadout();
    });
    valleyPlumes
      .init()
      .then(({ summary }) => {
        if (summary) valleySummaryCache = summary;
        updateScrubberReadout();
        renderHazardBandLegend();
        if (isTimelineStory(focusedView)) renderFocusStoryCard();
        markGateStep("plumes", "done");
      })
      .catch((err) => {
        console.warn("[app] Failed to initialize valley plumes:", err);
        markDataUnavailable();
        const statsEl = $("valley-year-stats");
        if (statsEl) statsEl.textContent = "Datasets not hosted on this preview · see How the Model Works";
        markGateStep("plumes", "error");
      });

    // 2. Verified Contamination Source Pins
    verifiedSources = createVerifiedSourcesLayer({
      map: waterMap.map,
      interceptClick: (e) => waterMap.interceptPlumePick(e),
      onSelectSource: (props, latlng) => {
        waterMap.highlightPoint(latlng, {
          kind: "src",
          id: props?.id || props?.permit_id || props?.name || null,
          label: props?.name || props?.id || "Regulatory Site",
        });
        inspector.showVerifiedSource(props);
      },
      onCountsChange: (counts) => {
        if (countEls.verifiedSources) {
          countEls.verifiedSources.textContent = counts.visible
            ? counts.visible.toLocaleString("en-US")
            : "0";
        }
        updateSourcesLifecycleReadout(counts);
        if (focusedView === "capture" && captureAnalysis?.valid) {
          const features = verifiedSources?.getFeatures?.() || [];
          captureUpgradient = evaluateUpgradientSources(captureAnalysis, { type: "FeatureCollection", features });
          const updatedWq = refreshCaptureWaterQuality(captureAnalysis, captureUpgradient);
          captureOverlay?.setAnalysis(captureAnalysis, captureUpgradient, {
            upgradientSeptics: updatedWq?.upgradientSeptics || [],
            showSeptics: captureShowSeptics,
          });
          renderFocusStoryCard();
        }
      },
    });
    const initialConfMode =
      $("btn-conf-verified")?.classList.contains("is-active") ? "verified" : "holistic";
    verifiedSources.setFilter({
      visible: Boolean($("toggle-verified-sources")?.checked ?? true),
      status: $("filter-source-status")?.value || "all",
      confidence: initialConfMode,
      year: currentYear,
      hideMitigated: !showMitigatedSources,
      linkPinsToContaminantFilter: false,
      activeContaminants: initialContams,
    });
    verifiedSources
      .load()
      .then(() => {
        markGateStep("sources", "done");
        tryResolvePendingSelection();
      })
      .catch((err) => {
        console.warn("[app] Failed to load verified sources:", err);
        if (countEls.verifiedSources) countEls.verifiedSources.textContent = "—";
        markDataUnavailable();
        markGateStep("sources", "error");
      });

    // 3. Cursor & tap concentration readout on Leaflet map
    waterMap.map.on("mousemove", (e) => {
      if (!e?.latlng) return;
      pendingCursorLatLng = e.latlng;
      if (cursorRaf !== null) return;
      cursorRaf = requestAnimationFrame(() => {
        cursorRaf = null;
        if (pendingCursorLatLng) {
          cursorPinned = false;
          renderCursorReadout(pendingCursorLatLng);
        }
      });
    });
    waterMap.map.on("mouseout", () => {
      pendingCursorLatLng = null;
      if (!cursorPinned) {
        $("plume-cursor-pill")?.classList.add("is-hidden");
      }
    });
    waterMap.map.on("click", (e) => {
      if (e?.latlng) {
        cursorPinned = true;
        renderCursorReadout(e.latlng);
      }
    });

    // 3b. Wire 3-Mode Explorer Bar, Plume Style Toggle, and 3-Level Flow Depth Controls
    $("explore-mode-bar")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-explore-mode]");
      if (!btn) return;
      const mode = btn.getAttribute("data-explore-mode");
      if (mode) {
        setExploreMode(mode, { autoPickLab: true });
        updateMapCoordsPill();
        scheduleUrlSync();
      }
    });

    $("plume-style-bar")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-plume-style]");
      if (!btn) return;
      setPlumeRenderStyle(btn.getAttribute("data-plume-style") || "multilayer");
      scheduleUrlSync();
    });

    $("flow-depth-bar")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-flow-depth]");
      if (!btn) return;
      applyStreamDepthMode(btn.getAttribute("data-flow-depth") || "off", { remember: true });
      scheduleUrlSync();
    });

    // 4. Wire 6 Plume Checkboxes
    for (const id of PLUME_IDS) {
      const cb = $(`toggle-plume-${id}`);
      if (!cb) continue;
      cb.addEventListener("change", () => {
        const activeList = getCheckedContaminants();
        valleyPlumes.setState({ contaminants: activeList });
        verifiedSources.setFilter({ activeContaminants: activeList });
        renderHazardBandLegend();
        scheduleUrlSync();
      });
    }

    // 5. Confidence Mode Toggle
    const confBtns = [$("btn-conf-holistic"), $("btn-conf-verified")].filter(Boolean);
    confBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-conf") || "holistic";
        confBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        valleyPlumes.setState({ confidence: mode });
        verifiedSources.setFilter({ confidence: mode });
        scheduleUrlSync();
      });
    });

    // 6. Depth Horizon Selector
    const depthBtns = [
      $("btn-depth-ws"),
      $("btn-depth-l1"),
      $("btn-depth-l2"),
      $("btn-depth-l3"),
    ].filter(Boolean);
    depthBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const depth = btn.getAttribute("data-depth") || "WS";
        depthBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        valleyPlumes.setState({ horizon: depth });
        scheduleUrlSync();
      });
    });

    // 7. Scenario Selector & Dewatering GPM buttons
    $("select-valley-scenario")?.addEventListener("change", (e) => {
      applyValleyScenario(e.target.value, { flyToDewatering: true });
      scheduleUrlSync();
    });

    $("dewatering-gpm-group")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-gpm]");
      if (!btn) return;
      setDewateringGpm(Number(btn.getAttribute("data-gpm")) || 0, { syncPlumes: true });
      scheduleUrlSync();
    });

    // 8. Verified Sources, Mitigated Toggle & Well-Year Sync Controls
    $("toggle-verified-sources")?.addEventListener("change", (e) => {
      verifiedSources.setFilter({ visible: e.target.checked });
      updateSourcesLifecycleReadout();
      scheduleUrlSync();
    });
    $("toggle-show-mitigated")?.addEventListener("change", (e) => {
      showMitigatedSources = Boolean(e.target.checked);
      verifiedSources.setFilter({ hideMitigated: !showMitigatedSources });
      scheduleUrlSync();
    });
    $("filter-source-status")?.addEventListener("change", (e) => {
      verifiedSources.setFilter({ status: e.target.value });
      scheduleUrlSync();
    });
    $("toggle-sync-wells-year")?.addEventListener("change", (e) => {
      syncWellsToYear = Boolean(e.target.checked);
      syncWellsYearFilter();
      scheduleUrlSync();
    });

    // 9. 112-Year Time Scrubber, Play/Pause, and Quick Year Chips
    const yearSlider = $("valley-year-slider");
    yearSlider?.addEventListener("input", () => {
      if (currentScenarioKey === "dewatering") {
        yearSlider.value = "2026";
        return;
      }
      stopScrubberPlayback();
      syncYearToLayers(Number(yearSlider.value), { scrubbing: true });
    });
    yearSlider?.addEventListener("change", () => {
      if (currentScenarioKey === "dewatering") {
        yearSlider.value = "2026";
        return;
      }
      syncYearToLayers(Number(yearSlider.value), { scrubbing: false });
      scheduleUrlSync();
    });

    $("valley-year-chips")?.addEventListener("click", (e) => {
      if (currentScenarioKey === "dewatering") return;
      const btn = e.target.closest("button[data-year]");
      if (!btn || btn.disabled) return;
      stopScrubberPlayback();
      syncYearToLayers(Number(btn.getAttribute("data-year")), { scrubbing: false });
      scheduleUrlSync();
    });

    $("btn-scrubber-play")?.addEventListener("click", () => {
      if (currentScenarioKey === "dewatering") return;
      if (scrubberTimer !== null) {
        stopScrubberPlayback();
        return;
      }
      const btn = $("btn-scrubber-play");
      const minYear = Number($("valley-year-slider")?.min || 1915);
      const maxYr = Number($("valley-year-slider")?.max || 2026);
      if (currentYear >= maxYr) {
        syncYearToLayers(minYear, { scrubbing: false });
      }
      if (btn) {
        btn.textContent = "❚❚";
        btn.setAttribute("aria-pressed", "true");
        btn.setAttribute("aria-label", "Pause timeline");
        btn.classList.add("is-playing");
      }
      scrubberTimer = setInterval(() => {
        const minNow = Number($("valley-year-slider")?.min || 1915);
        const maxNow = Number($("valley-year-slider")?.max || 2026);
        const nextYr = currentYear >= maxNow ? minNow : currentYear + 1;
        syncYearToLayers(nextYr, { scrubbing: false });
      }, 340);
    });

    // 10. Top-Right & Rail Transect + 3D Modal Buttons (strict <760px guard on transect!)
    const closeTabletRailIfNeeded = () => {
      if (typeof window !== "undefined" && window.matchMedia("(max-width: 900px)").matches) {
        closeMobileRail();
      }
    };
    const handleDrawTransectClick = async () => {
      if (isPhoneViewport()) return;
      closeTabletRailIfNeeded();
      const modal = await ensureTransectModal();
      modal?.toggleDrawMode();
    };
    const handleOpenPresetsClick = async () => {
      if (isPhoneViewport()) return;
      closeTabletRailIfNeeded();
      const modal = await ensureTransectModal();
      modal?.openPreset();
    };
    $("btn-draw-transect")?.addEventListener("click", handleDrawTransectClick);
    $("btn-rail-draw-transect")?.addEventListener("click", handleDrawTransectClick);
    $("btn-open-presets")?.addEventListener("click", handleOpenPresetsClick);
    $("btn-rail-open-presets")?.addEventListener("click", handleOpenPresetsClick);
    $("rail-transect-presets")?.addEventListener("click", async (e) => {
      if (isPhoneViewport()) return;
      const chip = e.target.closest("button[data-transect-preset]");
      if (!chip) return;
      closeTabletRailIfNeeded();
      const presetId = chip.getAttribute("data-transect-preset");
      const modal = await ensureTransectModal();
      modal?.openPreset(presetId || null);
    });
    $("btn-open-3d-modal")?.addEventListener("click", () => {
      open3DSubsurfaceModal();
    });
    $("btn-close-3d-modal")?.addEventListener("click", close3DSubsurfaceModal);
    $("subsurface-3d-modal")?.addEventListener("click", (e) => {
      if (e.target === $("subsurface-3d-modal")) close3DSubsurfaceModal();
    });

    // 11. Point-Source Lab & 3-Level Flow Overlay (flow_overlay.js)
    const flowTogglePlume = $("toggle-flow-plume");
    const flowCountPlume = $("count-flow-plume");
    const flowScenarioSelect = $("select-flow-scenario");
    const flowDropBtn = $("btn-flow-drop");
    const flowResetBtn = $("btn-lab-reset");
    const flowContaminantSelect = $("select-flow-contaminant");
    const flowLevelSelect = $("select-flow-level");
    const flowDepthWrap = $("flow-depth-wrap");
    const flowDepthInput = $("input-flow-depth");
    const flowTimelineSlot = $("flow-timeline-slot");
    const flowReadoutEl = $("flow-readout");

    function handleImpactedWellClick(well) {
      if (!well) return;
      closeMobileRail();
      waterMap.flyToLatLng(well.lat, well.lon, 15);
      waterMap.highlightPoint([well.lat, well.lon], {
        kind: "well",
        id: well.id,
        label: well.id ? `Well ${well.id}` : "WSEO Well",
      });
      const fullProps = waterMap.findWellPropsById(well.id);
      inspector.showWell(
        fullProps || {
          id: well.id,
          wr_number: well.id,
          address: well.address,
          uses: well.uses,
          total_depth_ft: well.total_depth_ft,
          static_water_level_ft: well.static_water_level_ft,
          yield_gpm: well.yield_gpm,
        }
      );
    }

    const flowReadout = createFlowReadout(flowReadoutEl, {
      onWellClick: handleImpactedWellClick,
      maxWells: 8,
      compact: true,
    });

    function updateFlowReadout(sim, frame, impacted, { force = false } = {}) {
      const st = flowStore.getState();
      if (!st.plumeEnabled) {
        if (flowCountPlume) flowCountPlume.textContent = st.pickMode ? "Click map" : "Ready";
        flowReadout.clear();
        return;
      }
      if (flowFieldLoading && !loadedFlowField) {
        if (flowCountPlume) flowCountPlume.textContent = "…";
        flowReadout.clear("Loading Jackson Hole Darcy flow grid…");
        return;
      }
      if (flowFieldError && !loadedFlowField) {
        if (flowCountPlume) flowCountPlume.textContent = "err";
        flowReadout.clear(`Unable to load flow field (${flowFieldError.message || "network error"}).`);
        return;
      }
      if (!sim) return;
      if (!sim.valid) {
        if (flowCountPlume) flowCountPlume.textContent = "0 wells";
        flowReadout.render({ sim, state: st, force });
        return;
      }
      const count = impacted?.count ?? 0;
      if (flowCountPlume) flowCountPlume.textContent = `${count} well${count === 1 ? "" : "s"}`;
      flowReadout.render({ sim, frame, impacted, state: st, force });
      if (focusedView === "lab") {
        focusLabLatestStats = {
          wells: count,
          travelM: Number(frame?.meanDistM ?? frame?.p50DistM ?? 0),
        };
        syncLabTimelineControls(st.timeDays);
      }
    }

    function triggerFlowFieldLoad() {
      if (loadedFlowField) return;
      updateFlowReadout(null, null, null, { force: true });
      ensureFlowField().catch(() => {
        updateFlowReadout(null, null, null, { force: true });
        showToast("Failed to load groundwater flow field.");
      });
    }

    mapFlowOverlay = createMapFlowOverlay({
      map: waterMap.map,
      flowStore,
      getFlowField: () => loadedFlowField,
      getFlowField3D: () => loadedFlowField3D,
      basemapTone: currentBasemap === "satellite" ? "dark" : "light",
      getWellIndex: () => loadedWellIndex,
      onWellClick: handleImpactedWellClick,
      onPlumeUpdate: ({ sim, frame, impacted }) => updateFlowReadout(sim, frame, impacted),
    });
    mapFlowOverlay.setActive(currentView === "explore");

    function syncFlowControlsFromStore(st) {
      if (flowTogglePlume) flowTogglePlume.checked = Boolean(st.plumeEnabled);
      if (flowScenarioSelect) {
        const hasOpt = Array.from(flowScenarioSelect.options).some((o) => o.value === st.scenarioId);
        flowScenarioSelect.value = hasOpt ? st.scenarioId : "custom";
      }
      if (flowDropBtn) {
        flowDropBtn.classList.toggle("is-active", Boolean(st.pickMode));
        flowDropBtn.setAttribute("aria-pressed", String(Boolean(st.pickMode)));
        flowDropBtn.textContent = st.pickMode ? "Click Map…" : "Drop on Map";
      }
      waterMap.setPlumePickMode(Boolean(st.pickMode));
      if (flowContaminantSelect) flowContaminantSelect.value = st.contaminantId || "nitrate";
      if (flowLevelSelect) flowLevelSelect.value = st.releaseLevel || "surface_4ft";
      flowDepthWrap?.classList.toggle("is-hidden", st.releaseLevel !== "deep_custom");
      if (flowDepthInput && document.activeElement !== flowDepthInput) {
        flowDepthInput.value = String(Math.round(Number(st.customDepthFt) || 20));
      }
    }

    attachFlowPlaybackClock(flowStore, { baseFullCycleSec: 36 });
    if (flowTimelineSlot) {
      mountFlowTimeline(flowTimelineSlot, flowStore, { compact: true, onInteract: triggerFlowFieldLoad });
    }

    flowStore.subscribe((next, _prev, changedKeys) => {
      syncFlowControlsFromStore(next);
      if (next.plumeEnabled && !loadedFlowField) triggerFlowFieldLoad();
      if (
        (!next.plumeEnabled && changedKeys.includes("plumeEnabled")) ||
        (changedKeys.includes("pickMode") && !next.plumeEnabled)
      ) {
        updateFlowReadout(null, null, null, { force: true });
      } else if (changedKeys.includes("playing") && !next.playing && next.plumeEnabled) {
        const sim = mapFlowOverlay.getCurrentSimulation();
        if (sim) {
          updateFlowReadout(sim, sim.getFrameAtDay(next.timeDays), mapFlowOverlay.getImpactedSummary(), { force: true });
        }
      }
      if (changedKeys.some((k) => ["plumeEnabled", "lat", "lon"].includes(k))) {
        updateMapCoordsPill();
      }
      if (!next.playing && changedKeys.some((k) => k !== "pickMode")) {
        scheduleUrlSync();
      }
    });
    syncFlowControlsFromStore(flowStore.getState());

    flowResetBtn?.addEventListener("click", () => {
      flowStore.setState({
        plumeEnabled: false,
        playing: false,
        timeDays: 0,
        pickMode: exploreMode === "lab",
      });
      updateFlowReadout(null, null, null, { force: true });
      showToast("Point-source lab reset. Click anywhere on the valley floor to drop a plume.");
    });
    flowTogglePlume?.addEventListener("change", () => {
      const on = flowTogglePlume.checked;
      const cur = flowStore.getState();
      flowStore.setState({ plumeEnabled: on, pickMode: on ? cur.pickMode : false, playing: on ? cur.playing : false });
      if (on) triggerFlowFieldLoad();
    });
    flowScenarioSelect?.addEventListener("change", () => {
      const val = flowScenarioSelect.value;
      if (val === "custom") {
        flowStore.setState({ scenarioId: "custom", plumeEnabled: true, pickMode: true, playing: false });
        triggerFlowFieldLoad();
        closeMobileRail();
        showToast("Click anywhere on the map to drop a contaminant plume.");
        return;
      }
      if (flowStore.applyScenario(val)) {
        const st = flowStore.getState();
        triggerFlowFieldLoad();
        waterMap.flyToLatLng(st.lat, st.lon, 13);
      }
    });
    flowDropBtn?.addEventListener("click", () => {
      const cur = flowStore.getState();
      const nextPick = !cur.pickMode;
      flowStore.setState({ pickMode: nextPick, plumeEnabled: nextPick ? true : cur.plumeEnabled, playing: false });
      if (nextPick) {
        triggerFlowFieldLoad();
        closeMobileRail();
        showToast("Click anywhere on the map to drop a contaminant release.");
      }
    });
    flowContaminantSelect?.addEventListener("change", () => {
      flowStore.setState({ contaminantId: flowContaminantSelect.value, plumeEnabled: true });
      triggerFlowFieldLoad();
    });
    flowLevelSelect?.addEventListener("change", () => {
      flowStore.setState({ releaseLevel: flowLevelSelect.value, plumeEnabled: true });
      triggerFlowFieldLoad();
    });
    if (flowDepthInput) {
      const applyDepth = () => {
        const val = Number(flowDepthInput.value);
        if (!Number.isFinite(val)) return;
        flowStore.setState({ customDepthFt: Math.max(4, Math.min(500, val)), plumeEnabled: true });
        triggerFlowFieldLoad();
      };
      flowDepthInput.addEventListener("change", applyDepth);
      flowDepthInput.addEventListener("input", applyDepth);
    }

    // 12. Existing Water Quality, Wells, Geology & Basemap Layers
    const LAZY_LAYERS = {
      gwLevels: [loadGwLevels, "setGwLevelsData", null],
      springs: [loadSprings, "setSpringsData", "springs"],
      septic: [loadSeptic, "setSepticData", "septic systems"],
      detailed: [loadDetailedGeol, "setDetailedData", "detailed geology"],
      bedrock: [loadBedrockGeol, "setBedrockData", "bedrock geology"],
      surficial: [loadSurficialGeol, "setSurficialData", "surficial geology"],
      aquifers: [loadAquifers, "setAquifersData", "aquifers"],
      landslides: [loadLandslides, "setLandslidesData", "landslides"],
    };

    const lazyLoaded = new Set();
    async function ensureLazyLayer(key) {
      const spec = LAZY_LAYERS[key];
      if (!spec || lazyLoaded.has(key)) return;
      const [loader, setterName, label] = spec;
      const countEl = countEls[key];
      lazyLoaded.add(key);
      if (countEl) countEl.textContent = "…";
      try {
        waterMap[setterName](await loader());
        if (key === "gwLevels" || key === "springs") tryResolvePendingSelection();
      } catch {
        lazyLoaded.delete(key);
        if (countEl) countEl.textContent = "err";
        if (label) showToast(`Failed to load ${label} layer.`);
      }
    }

    const GEOL_LAYER_BINDINGS = [
      ["toggle-geol-unified", "unifiedGeol"],
      ["toggle-ngmdb-24k", "ngmdb24k"],
      ["toggle-ngmdb-63k", "ngmdb63k"],
      ["toggle-geol-detailed", "detailed"],
      ["toggle-geol-bedrock", "bedrock"],
      ["toggle-geol-surficial", "surficial"],
      ["toggle-aquifers", "aquifers"],
      ["toggle-faults", "faults"],
      ["toggle-landslides", "landslides"],
    ];
    const GEOL_LAYER_SET = new Set(GEOL_LAYER_BINDINGS.map(([, k]) => k));
    let savedGeolIds = ["toggle-geol-unified", "toggle-faults"];

    const btnToggleGeology = $("btn-toggle-geology");
    const cbGeologyQuick = $("toggle-geology-quick");

    function isAnyGeologyVisible() {
      return GEOL_LAYER_BINDINGS.some(([elId]) => Boolean($(elId)?.checked));
    }

    function syncGeologyQuickUI() {
      const on = isAnyGeologyVisible();
      if (btnToggleGeology) {
        btnToggleGeology.classList.toggle("is-active", on);
        btnToggleGeology.setAttribute("aria-pressed", String(on));
        btnToggleGeology.textContent = on ? "Geology: On" : "Geology: Off";
      }
      if (cbGeologyQuick) cbGeologyQuick.checked = on;
    }

    function setAllGeologyVisible(show) {
      if (!show) {
        const active = GEOL_LAYER_BINDINGS.filter(([elId]) => Boolean($(elId)?.checked)).map(([elId]) => elId);
        if (active.length) savedGeolIds = active;
        for (const [elId, layerKey] of GEOL_LAYER_BINDINGS) {
          const cb = $(elId);
          if (cb) cb.checked = false;
          waterMap.setLayerVisible(layerKey, false);
        }
      } else {
        const toRestore = savedGeolIds.length ? savedGeolIds : ["toggle-geol-unified", "toggle-faults"];
        for (const [elId, layerKey] of GEOL_LAYER_BINDINGS) {
          if (!toRestore.includes(elId)) continue;
          const cb = $(elId);
          if (cb) cb.checked = true;
          waterMap.setLayerVisible(layerKey, true);
          if (LAZY_LAYERS[layerKey]) ensureLazyLayer(layerKey);
        }
      }
      syncGeologyQuickUI();
    }

    btnToggleGeology?.addEventListener("click", () => {
      setAllGeologyVisible(!isAnyGeologyVisible());
      scheduleUrlSync();
    });
    cbGeologyQuick?.addEventListener("change", () => {
      setAllGeologyVisible(Boolean(cbGeologyQuick.checked));
      scheduleUrlSync();
    });

    for (const [elId, layerKey] of [
      ["toggle-wqp", "wqp"],
      ["toggle-impaired", "impaired"],
      ["toggle-usgs-live", "usgsLive"],
      ["toggle-wells", "wells"],
      ["toggle-gw-levels", "gwLevels"],
      ["toggle-springs", "springs"],
      ["toggle-septic", "septic"],
      ...GEOL_LAYER_BINDINGS,
    ]) {
      const cb = $(elId);
      if (!cb) continue;
      cb.addEventListener("change", () => {
        waterMap.setLayerVisible(layerKey, cb.checked);
        if (cb.checked && LAZY_LAYERS[layerKey]) ensureLazyLayer(layerKey);
        if (GEOL_LAYER_SET.has(layerKey)) syncGeologyQuickUI();
        if (layerKey === "wells") updateWellsYearReadout();
        scheduleUrlSync();
      });
    }
    syncGeologyQuickUI();

    const wqpSelect = $("filter-wqp-param");
    const wqpScaleNote = $("wqp-scale-note");
    if (wqpScaleNote) wqpScaleNote.textContent = waterMap.WQP_PARAM_SCALE_NOTES.all || "";
    wqpSelect?.addEventListener("change", () => {
      if (wqpScaleNote) wqpScaleNote.textContent = waterMap.setWqpParamFilter(wqpSelect.value);
      scheduleUrlSync();
    });

    $("filter-well-use")?.addEventListener("change", (e) => {
      waterMap.setWellFilters({ use: e.target.value });
      updateWellsYearReadout();
      scheduleUrlSync();
    });
    $("filter-well-depth")?.addEventListener("change", (e) => {
      waterMap.setWellFilters({ depth: e.target.value });
      updateWellsYearReadout();
      scheduleUrlSync();
    });

    const opacitySlider = $("slider-geol-opacity");
    const opacityVal = $("geol-opacity-val");
    opacitySlider?.addEventListener("input", () => {
      const pct = Number(opacitySlider.value);
      if (opacityVal) opacityVal.textContent = `${pct}%`;
      waterMap.setGeologyOpacity(pct / 100);
      scheduleUrlSync();
    });

    const basemapBtns = Array.from(document.querySelectorAll(".basemap-btn"));
    function applyBasemapUi(nextBasemap) {
      const bm = ["light", "usgs", "terrain", "satellite"].includes(nextBasemap) ? nextBasemap : "light";
      currentBasemap = bm;
      waterMap.setBasemap(bm);
      mapFlowOverlay?.setBasemapTone(bm === "satellite" ? "dark" : "light");
      updateFlowDepthLegend();
      basemapBtns.forEach((b) => {
        const active = (b.getAttribute("data-basemap") || "light") === bm;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
    }
    basemapBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        applyBasemapUi(btn.getAttribute("data-basemap") || "light");
        scheduleUrlSync();
      });
    });

    explorerHydrator = {
      setBasemap: applyBasemapUi,
      setGeologyLayers: (keys) => {
        const want = new Set(Array.isArray(keys) ? keys : []);
        const keyMap = {
          unified: "unifiedGeol",
          ngmdb24k: "ngmdb24k",
          ngmdb63k: "ngmdb63k",
          detailed: "detailed",
          bedrock: "bedrock",
          surficial: "surficial",
          aquifers: "aquifers",
          faults: "faults",
          landslides: "landslides",
        };
        const wantLayerKeys = new Set(Array.from(want).map((k) => keyMap[k] || k));
        for (const [elId, layerKey] of GEOL_LAYER_BINDINGS) {
          const on = wantLayerKeys.has(layerKey);
          const cb = $(elId);
          if (cb) cb.checked = on;
          waterMap.setLayerVisible(layerKey, on);
          if (on && LAZY_LAYERS[layerKey]) ensureLazyLayer(layerKey);
        }
        syncGeologyQuickUI();
      },
      setGeologyOpacity: (pct) => {
        const clamped = Math.max(0, Math.min(100, Math.round(Number(pct))));
        if (opacitySlider) opacitySlider.value = String(clamped);
        if (opacityVal) opacityVal.textContent = `${clamped}%`;
        waterMap.setGeologyOpacity(clamped / 100);
      },
      setLayerToggle: (elId, layerKey, on) => {
        const cb = $(elId);
        if (cb) cb.checked = Boolean(on);
        waterMap.setLayerVisible(layerKey, Boolean(on));
        if (on && LAZY_LAYERS[layerKey]) ensureLazyLayer(layerKey);
        if (layerKey === "wells") updateWellsYearReadout();
      },
      setWqpParam: (val) => {
        if (wqpSelect) wqpSelect.value = val;
        if (wqpScaleNote) wqpScaleNote.textContent = waterMap.setWqpParamFilter(val);
      },
      setWellFilters: ({ use, depth }) => {
        if (use !== undefined && $("filter-well-use")) $("filter-well-use").value = use;
        if (depth !== undefined && $("filter-well-depth")) $("filter-well-depth").value = depth;
        waterMap.setWellFilters({ use, depth });
        updateWellsYearReadout();
      },
      ensureLazyLayer,
    };

    // 13. Bootstrap default Explorer overlays (NO wells_3d.json — stays < 1.0 MiB initial gzip!)
    (async () => {
      const [legend, unitCatalog] = await Promise.all([
        fetchJson("data/geology_legend.json").catch(() => null),
        loadUnitCatalog().catch(() => null),
      ]);
      if (unitCatalog) waterMap.setGeologyUnitCatalog?.(unitCatalog);
      if (legend) {
        waterMap.setLegendColorMap(legend);
        renderGeologyLegend($("geol-legend-container"), legend);
      } else {
        const legEl = $("geol-legend-container");
        if (legEl) legEl.innerHTML = `<p class="micro-note">Legend file not available.</p>`;
      }

      waterMap.setLayerVisible("unifiedGeol", Boolean($("toggle-geol-unified")?.checked));
      waterMap.setLayerVisible("faults", Boolean($("toggle-faults")?.checked));
      waterMap.setLayerVisible("ngmdb24k", Boolean($("toggle-ngmdb-24k")?.checked));

      const loadUsgsLive = async () => {
        try {
          return await fetchJson("api/usgs-live");
        } catch {
          const [snapRaw, ogcRaw] = await Promise.all([
            fetchJson("data/usgs_live_snapshot.json").catch(() => null),
            fetchDirectUsgsOgc().catch(() => null),
          ]);
          const normalizedSnap = normalizeUsgsSnapshot(snapRaw);
          if (ogcRaw) {
            const merged = mergeUsgsOgcDirect(ogcRaw, normalizedSnap);
            if (merged && merged.sites.length) return merged;
          }
          if (normalizedSnap.sites.length) return normalizedSnap;
          throw new Error("USGS feed unavailable");
        }
      };

      const jobs = [
        loadWqpStations()
          .then((d) => {
            waterMap.setWqpData(d);
            tryResolvePendingSelection();
          })
          .catch(() => {
            if (countEls.wqp) countEls.wqp.textContent = "—";
          }),
        loadImpairedStreams()
          .then((d) => waterMap.setImpairedStreamsData(d))
          .catch(() => {
            if (countEls.impaired) countEls.impaired.textContent = "—";
          }),
        loadUsgsLive()
          .then((payload) => {
            waterMap.setUsgsLiveData(payload);
            tryResolvePendingSelection();
            const noteEl = $("usgs-status-note");
            if (noteEl) {
              if (payload.source === "live-direct") {
                noteEl.textContent = `Live USGS OGC (direct · ${fmtTimestamp(payload.fetched_at)})`;
              } else if (payload.source === "live") {
                noteEl.textContent = `Live USGS OGC (${fmtTimestamp(payload.fetched_at)})`;
              } else {
                noteEl.textContent = `Cached snapshot (${fmtTimestamp(payload.fetched_at)})`;
              }
            }
          })
          .catch(() => {
            const noteEl = $("usgs-status-note");
            if (noteEl) noteEl.textContent = "USGS feed unavailable";
          }),
        fetchJson("data/wells.geojson")
          .then((d) => {
            waterMap.setWellsData(d);
            syncWellsYearFilter();
            markGateStep("wells", "done");
            tryResolvePendingSelection();
          })
          .catch(() => {
            if (countEls.wells) countEls.wells.textContent = "—";
            updateWellsYearReadout();
            markGateStep("wells", "error");
          }),
        fetchJson("data/wells_summary.json")
          .then((s) => renderWellsSummary($("wells-summary-container"), s))
          .catch(() => {
            const el = $("wells-summary-container");
            if (el) el.innerHTML = `<p class="micro-note">Summary unavailable.</p>`;
          }),
        loadFaults()
          .then((d) => waterMap.setFaultsData(d))
          .catch(() => {
            if (countEls.faults) countEls.faults.textContent = "—";
          }),
      ];

      if ($("toggle-gw-levels")?.checked) jobs.push(ensureLazyLayer("gwLevels"));
      await Promise.allSettled(jobs);
      syncFocusedOverlayLayers();
    })();

    // Initialize default Timeline mode visuals without triggering lazy 3D flow download
    views.explore?.setAttribute("data-mode", exploreMode);
    updateFlowDepthLegend();
    renderHazardBandLegend();
    updateWellsYearReadout();
    updateSourcesLifecycleReadout();
  }

  // ---- Cross-Tab Explorer Deep-Link Handler ----

  function openExplore(opts = {}) {
    const {
      focusView: reqFocusView = null,
      mode = null,
      plumeStyle = null,
      contaminants = null,
      focusArea = null,
      center = null,
      zoom = null,
      bbox = null,
      scenario = null,
      dewateringGpm = null,
      scenarioId = null,
      variantId = null,
      year = null,
      showWells = false,
      showSources = false,
      openCrossSection = false,
      transectPreset = null,
      dropPlume = false,
    } = opts || {};

    setActiveView("explore", {
      updateHash: true,
      focusView: reqFocusView || null,
      skipFocusFly: Boolean(bbox || center || focusArea || scenarioId),
    });
    ensureExplorerInitialized();

    const scenKey = scenarioId ? String(scenarioId).trim() : null;
    const scenPreset = scenKey ? SCENARIO_EXPLORE_PRESETS[scenKey] || null : null;

    if (!reqFocusView) {
      const targetMode = mode || (scenKey || dropPlume ? "lab" : "timeline");
      setExploreMode(targetMode, { autoPickLab: !(scenKey || dropPlume) });
    }

    if (plumeStyle) {
      setPlumeRenderStyle(plumeStyle);
    }

    const effContaminants =
      Array.isArray(contaminants) && contaminants.length
        ? contaminants
        : scenPreset?.contaminants || null;
    const effFocusArea = focusArea || scenPreset?.focusArea || null;
    const effCenter = center || scenPreset?.center || null;
    const effZoom = zoom ?? scenPreset?.zoom ?? null;

    if (Array.isArray(effContaminants) && effContaminants.length) {
      setCheckedContaminants(effContaminants);
      const checked = focusedView === "pfas" ? ["pfas"] : getCheckedContaminants();
      valleyPlumes?.setState({ contaminants: checked });
      verifiedSources?.setFilter({ activeContaminants: checked });
      renderHazardBandLegend();
    }

    if (scenario) {
      applyValleyScenario(scenario, {
        flyToDewatering: !effCenter && !bbox && !effFocusArea,
        dewateringGpm,
      });
    }

    if (year != null && Number.isFinite(Number(year))) {
      syncYearToLayers(Number(year), { scrubbing: false });
    }

    if (showWells) {
      const cb = $("toggle-wells");
      if (cb && !cb.checked) {
        cb.checked = true;
        waterMap?.setLayerVisible("wells", true);
        updateWellsYearReadout();
      }
    }

    if (showSources) {
      const cb = $("toggle-verified-sources");
      if (cb && !cb.checked) {
        cb.checked = true;
        verifiedSources?.setFilter({ visible: true });
      }
    }

    if (focusSelect && effFocusArea) {
      const hasOpt = Array.from(focusSelect.options).some((o) => o.value === effFocusArea);
      focusSelect.value = hasOpt ? effFocusArea : "all";
    }

    requestAnimationFrame(() => {
      waterMap?.invalidateSize();
      if (bbox) {
        waterMap?.flyToArea({ bbox });
      } else if (effCenter) {
        waterMap?.flyToArea({ center: effCenter, zoom: effZoom || 13 });
      } else if (effFocusArea && FOCUS_AREAS[effFocusArea]) {
        waterMap?.flyToArea(effFocusArea);
      }

      if (openCrossSection && !isPhoneViewport()) {
        ensureTransectModal().then((m) => m?.openPreset(transectPreset || null));
      }

      if (scenKey) {
        const flowTargetId = scenPreset?.flowScenarioId ?? scenKey;
        loadRiskSimulations()
          .then((simData) => {
            const applied = flowTargetId ? flowStore.applyScenario(flowTargetId) : false;
            if (applied) {
              if (variantId && typeof flowStore.applyVariant === "function") {
                flowStore.applyVariant(variantId);
              }
              flowStore.setState({ plumeEnabled: true, pickMode: false });
              const st = flowStore.getState();
              ensureFlowField().catch(() => null);
              if (!effCenter && Number.isFinite(st.lat) && Number.isFinite(st.lon)) {
                waterMap?.flyToLatLng(st.lat, st.lon, 13);
              }
              const scenObj = simData?.scenarios?.find((s) => s.id === flowTargetId);
              showToast(`Simulating ${scenObj?.short_label || scenObj?.label || scenKey} in Explorer.`);
            } else if (Array.isArray(effCenter) && effCenter.length >= 2) {
              flowStore.dropAt(effCenter[0], effCenter[1], {
                scenarioId: "custom",
                contaminantId: Array.isArray(effContaminants) && effContaminants[0] ? effContaminants[0] : "nitrate",
                releaseLevel: "surface_4ft",
                plumeEnabled: true,
                pickMode: false,
              });
              ensureFlowField().catch(() => null);
              showToast(`Highlighted ${scenKey.replaceAll("_", " ")} in Explorer.`);
            }
          })
          .catch(() => null);
      } else if (dropPlume && Array.isArray(effCenter) && effCenter.length >= 2) {
        flowStore.dropAt(effCenter[0], effCenter[1], {
          scenarioId: "custom",
          contaminantId: Array.isArray(effContaminants) && effContaminants[0] ? effContaminants[0] : "ecoli",
          releaseLevel: "surface_4ft",
          plumeEnabled: true,
          pickMode: false,
        });
        ensureFlowField().catch(() => null);
        showToast("Dropped screening plume on map.");
      }
    });
  }

  // ---- Home, Posts & Wiki Views ----

  let homeRendered = false;
  let homeSummaryRequested = false;
  let dataUnavailable = false;
  let mapDataNoticeEl = null;

  function showMapDataNotice() {
    const stage = $("map-stage");
    if (!stage || mapDataNoticeEl) return;
    const el = document.createElement("div");
    el.className = "map-data-notice";
    el.setAttribute("role", "status");
    el.innerHTML = `
      <div class="map-data-notice-text">
        <strong>Model datasets not hosted on this code preview.</strong>
        Large 3D plume binaries (<code>data/</code>) are excluded from GitHub; basemap and town labels work here, and the full explainer is available offline.
      </div>
      <div class="map-data-notice-actions">
        <button type="button" class="btn-action btn-action-sm" data-notice-hiw="1">How the Model Works →</button>
        <button type="button" class="btn-link" data-notice-close="1" aria-label="Dismiss notice">Dismiss</button>
      </div>
    `;
    el.addEventListener("click", (ev) => {
      if (ev.target.closest?.("[data-notice-hiw]")) {
        setActiveView("wiki", { wikiSection: "how-it-works", updateHash: true });
      } else if (ev.target.closest?.("[data-notice-close]")) {
        el.remove();
        mapDataNoticeEl = null;
      }
    });
    stage.appendChild(el);
    mapDataNoticeEl = el;
  }

  function markDataUnavailable() {
    if (dataUnavailable) return;
    dataUnavailable = true;
    if (typeof document !== "undefined") {
      document.documentElement.dataset.dataUnavailable = "1";
    }
    if (homeRendered) renderHomeWithSummary();
    const statsEl = $("valley-year-stats");
    if (statsEl && /Loading 112-year/i.test(statsEl.textContent || "")) {
      statsEl.textContent = "Datasets not hosted on this preview · see How the Model Works";
    }
    if (currentView === "explore") showMapDataNotice();
  }

  function openLegacyStoryTarget(slug) {
    const s = String(slug || "").trim().toLowerCase();
    if (s === "pfas") {
      setActiveView("explore", { focusView: "pfas", updateHash: true });
      return;
    }
    if (s === "fish-creek" || s === "fish_creek") {
      openExplore({ contaminants: ["nitrate"], focusArea: "fish_creek" });
      return;
    }
    if (s === "south-park" || s === "south_park" || s === "pubplace") {
      setActiveView("explore", { focusView: "pubplace", updateHash: true });
      return;
    }
    if (s === "hoback" || s === "hoback-nitrate") {
      setActiveView("explore", { focusView: "hoback", updateHash: true });
      return;
    }
    if (s === "jackson-benzene" || s === "jackson_benzene" || s === "benzene" || s === "mogul") {
      setActiveView("explore", { focusView: "mogul", updateHash: true });
      return;
    }
    if (s === "ecoli" || s === "e-coli") {
      openExplore({ contaminants: ["ecoli"], focusArea: "flat_creek" });
      return;
    }
    setActiveView("explore", { focusView: "pfas", updateHash: true });
  }

  async function ensureWells3DToolActive(initialPatch = null) {
    const root = $("wells3d-root");
    if (!root) return;
    if (initialPatch) pendingWells3dState = { ...initialPatch };
    try {
      if (!wells3DToolView) {
        const { createSubsurface3DView } = await import("./subsurface_3d.js");
        wells3DToolView = createSubsurface3DView(root, {
          loadTerrain3d,
          loadWells3d,
          initialState: pendingWells3dState,
          onStateChange: () => scheduleUrlSync(),
        });
      } else if (initialPatch) {
        wells3DToolView.applyState(initialPatch, { silent: true });
      }
      wells3DToolView.setActive(true);
      await wells3DToolView.init();
    } catch (err) {
      root.innerHTML = `<p class="briefing-p">Unable to load 3D well map (${esc(err?.message || "unknown error")}).</p>`;
    }
  }

  async function ensureWastewaterActive(initialPatch = null) {
    const root = $("wastewater-root");
    if (!root) return;
    if (initialPatch) pendingWastewaterState = { ...initialPatch };
    try {
      if (!wastewaterView) {
        const { createWastewaterMapView } = await import("./wastewater_map.js");
        wastewaterView = createWastewaterMapView(root, {
          onOpenExplorerAt: (opts) => {
            openExplore({
              contaminants: opts?.contaminants || ["nitrate"],
              center: opts?.lon != null && opts?.lat != null ? [opts.lon, opts.lat] : undefined,
              zoom: opts?.zoom || 14,
            });
          },
          onOpenWellTesting: (ts) => setActiveView("testing", { testingState: ts || {}, updateHash: true }),
          onNavigateHome: () => setActiveView("home", { updateHash: true, focusView: null }),
          onNavigateView: navigateDocView,
          onStateChange: () => {
            if (currentView === "wastewater" && !isHydrating) {
              scheduleUrlSync(180);
            }
          },
        });
      }
      wastewaterView.activate(pendingWastewaterState);
      pendingWastewaterState = null;
    } catch (err) {
      root.innerHTML = `<p class="briefing-p">Unable to load wastewater &amp; septic polygons tool (${esc(err?.message || "unknown error")}).</p>`;
    }
  }

  async function ensureTestingTargetsActive(initialPatch = null) {
    const root = $("testing-targets-root");
    if (!root) return;
    if (initialPatch) pendingTestingTargetsState = { ...initialPatch };
    try {
      if (!testingTargetsView) {
        const { createTestingTargetsView } = await import("./testing_targets_map.js");
        testingTargetsView = createTestingTargetsView(root, {
          onOpenExplorerAt: (opts) => {
            openExplore({
              contaminants: opts?.contaminants || ["pfas", "nitrate"],
              center: opts?.lon != null && opts?.lat != null ? [opts.lon, opts.lat] : undefined,
              zoom: opts?.zoom || 13,
            });
          },
          onOpenWellTesting: (ts) => setActiveView("testing", { testingState: ts || {}, updateHash: true }),
          onOpenSubmitWell: () => {
            setActiveView("home", { updateHash: true, focusView: null });
            flashAndScrollTarget("home-contribute-card");
          },
          onNavigateHome: () => setActiveView("home", { updateHash: true, focusView: null }),
          onNavigateView: navigateDocView,
          onStateChange: () => {
            if (currentView === "testing-targets" && !isHydrating) {
              scheduleUrlSync(180);
            }
          },
        });
      }
      testingTargetsView.activate(pendingTestingTargetsState);
      pendingTestingTargetsState = null;
    } catch (err) {
      root.innerHTML = `<p class="briefing-p">Unable to load priority well testing map (${esc(err?.message || "unknown error")}).</p>`;
    }
  }

  function renderHomeWithSummary() {
    renderHomePage($("home-root"), {
      summary: valleySummaryCache,
      dataUnavailable,
      onOpenExplore: (opts) => openExplore(opts),
      onOpenFocusView: (fv) => setActiveView("explore", { focusView: fv, updateHash: true }),
      onOpenWells3D: () => setActiveView("wells3d", { updateHash: true }),
      onOpenWiki: (sec) => setActiveView("wiki", { wikiSection: sec || "how-it-works", updateHash: true }),
      onOpenWellTesting: () => setActiveView("testing", { updateHash: true }),
      onOpenDataSources: () => setActiveView("data-sources", { updateHash: true }),
      onOpenModelTesting: () => setActiveView("model-testing", { updateHash: true }),
      onOpenTestingTargets: (tt) => setActiveView("testing-targets", { testingTargetsState: tt || null, updateHash: true }),
      onOpenStreamflow: () => setActiveView("streamflow", { updateHash: true }),
      onOpenWastewater: () => setActiveView("wastewater", { updateHash: true }),
    });
  }
  function ensureHomeRendered() {
    if (!homeRendered) {
      homeRendered = true;
      renderHomeWithSummary();
    }
    if (!valleySummaryCache && !homeSummaryRequested) {
      homeSummaryRequested = true;
      loadValleySummary()
        .then((sum) => {
          if (sum) {
            valleySummaryCache = sum;
            renderHomeWithSummary();
          }
        })
        .catch(() => {
          markDataUnavailable();
        });
    }
  }

  const navigateDocView = (targetView) => {
    setActiveView(targetView, { updateHash: true, focusView: null });
  };

  const wikiView = createWikiView($("wiki-root"), {
    loadBriefing,
    loadDocsSynthesis,
    loadRiskSimulations,
    loadPublicRecordsGuide,
    loadValleySummary,
    loadDeployManifest,
    onOpenExplore: (opts) => openExplore(opts),
    onOpenPost: (slug) => openLegacyStoryTarget(slug),
    onNavigateView: navigateDocView,
    onSectionChange: (sec) => {
      const nextHash = sec ? `#wiki/${encodeURIComponent(sec)}` : "#wiki";
      if (window.location.hash !== nextHash) {
        lastWrittenHash = nextHash;
        window.history.replaceState(null, "", nextHash);
      }
    },
  });

  mountDocsSubnav($("testing-docs-subnav"), "testing", navigateDocView);

  const wellTestingView = createWellTestingView($("testing-root"), {
    onStateChange: () => {
      if (currentView === "testing" && !isHydrating) {
        scheduleUrlSync(160);
      }
    },
    onOpenExplorerAt: ({ lat, lon, contaminants } = {}) => {
      const hasPt = Number.isFinite(Number(lat)) && Number.isFinite(Number(lon));
      openExplore({
        contaminants: Array.isArray(contaminants) && contaminants.length ? contaminants : ["nitrate", "pfas"],
        center: hasPt ? [Number(lon), Number(lat)] : null,
        zoom: hasPt ? 13 : 11,
      });
    },
    onOpenSubmitWell: () => {
      setActiveView("home", { updateHash: true, focusView: null });
      flashAndScrollTarget("home-contribute-card");
    },
    onOpenTestingTargets: (tt) =>
      setActiveView("testing-targets", { testingTargetsState: tt || null, updateHash: true }),
  });

  const dataSourcesView = createDataSourcesView($("data-sources-root"), {
    loadCatalog: loadDataSourcesCatalog,
    onNavigateView: navigateDocView,
    onOpenWikiSection: (sec) => setActiveView("wiki", { wikiSection: sec || "our-data", updateHash: true }),
    onOpenExplore: (opts) => openExplore(opts || {}),
    onStateChange: () => {
      if (currentView === "data-sources" && !isHydrating) {
        scheduleUrlSync(160);
      }
    },
  });

  const modelTestingView = createModelTestingView($("model-testing-root"), {
    loadSummary: loadModelTestingSummary,
    onNavigateView: navigateDocView,
    onOpenWellTesting: (ts) => setActiveView("testing", { testingState: ts || {}, updateHash: true }),
    onOpenTestingTargets: (tt) => setActiveView("testing-targets", { testingTargetsState: tt || null, updateHash: true }),
    onOpenExplore: (opts) => openExplore(opts || {}),
    onOpenWikiSection: (sec) => setActiveView("wiki", { wikiSection: sec || "methodology", updateHash: true }),
  });

  const streamflowView = createStreamflowView($("streamflow-root"), {
    loadStreamflow: loadStreamflow10yr,
    onStateChange: () => {
      if (currentView === "streamflow" && !isHydrating) {
        scheduleUrlSync(160);
      }
    },
    onNavigateView: navigateDocView,
  });

  // ---- View Switching & Hash Sync ----

  function setActiveView(
    viewName,
    {
      updateHash = true,
      postSlug = null,
      wikiSection = null,
      testingState = null,
      streamflowState = null,
      wastewaterState = null,
      testingTargetsState = null,
      dataSourcesState = null,
      openTransect = false,
      open3d = false,
      exploreMode: requestedExploreMode = null,
      focusView: requestedFocusView = null,
      skipFocusFly = false,
      hydratedParams = null,
    } = {}
  ) {
    const targetView = VALID_VIEWS.includes(viewName) ? viewName : "home";
    const nextFocusView =
      targetView === "explore" && requestedFocusView && FOCUS_VIEW_META[requestedFocusView]
        ? requestedFocusView
        : null;
    currentView = targetView;
    const isExplore = targetView === "explore";
    const isWells3D = targetView === "wells3d";
    const isWiki = targetView === "wiki";
    const isTesting = targetView === "testing";
    const isDataSources = targetView === "data-sources";
    const isModelTesting = targetView === "model-testing";
    const isTestingTargets = targetView === "testing-targets";
    const isStreamflow = targetView === "streamflow";
    const isWastewater = targetView === "wastewater";
    const isHome = targetView === "home";

    for (const key of VALID_VIEWS) {
      const active = key === targetView;
      views[key]?.classList.toggle("is-hidden", !active);
      const tabActive = active && !(key === "explore" && nextFocusView);
      tabs[key]?.classList.toggle("is-active", tabActive);
      tabs[key]?.setAttribute("aria-selected", String(tabActive));
    }
    for (const [fvKey, meta] of Object.entries(FOCUS_VIEW_META)) {
      const tabActive = isExplore && nextFocusView === fvKey;
      meta.tabEl?.classList.toggle("is-active", tabActive);
      meta.tabEl?.setAttribute("aria-selected", String(tabActive));
    }
    updateNavMenuActiveState(targetView, nextFocusView);

    btnLayers?.classList.toggle("is-hidden", !isExplore);
    document.body.classList.toggle("is-non-map", !isExplore && !isWastewater && !isTestingTargets);
    if (!isExplore) {
      stopFocusAnimations();
      document.body.classList.remove("is-focus-view");
      document.body.classList.remove("is-focus-pfas");
    }

    if (!isExplore) {
      stopScrubberPlayback();
      closeMobileRail();
      close3DSubsurfaceModal();
      mapFlowOverlay?.setActive(false);
      captureOverlay?.setActive(false);
      pendingSelection = null;
      const st = flowStore.getState();
      if (st.pickMode || st.playing) {
        flowStore.setState({ pickMode: false, playing: false });
      }
    }
    if (isWiki && wikiSection) {
      wikiView.selectSection(wikiSection, { notifyParent: false });
    }

    wikiView.setActive(isWiki);
    if (!isWells3D) {
      wells3DToolView?.setActive?.(false);
    }
    if (!isStreamflow) {
      streamflowView?.deactivate?.();
    }
    if (!isWastewater) {
      wastewaterView?.deactivate?.();
    }
    if (!isTestingTargets) {
      testingTargetsView?.deactivate?.();
    }

    if (isTesting && testingState) {
      wellTestingView.applyState(testingState);
    }
    if (isStreamflow && streamflowState) {
      streamflowView.applyState(streamflowState);
    }
    if (isDataSources && dataSourcesState) {
      dataSourcesView.applyState(dataSourcesState);
    }

    if (updateHash && !isHydrating) {
      let nextHash = `#${targetView}`;
      if (isWells3D) {
        nextHash = "#wells-3d";
      } else if (isTesting) {
        nextHash = serializeUrlState({ view: "testing", testing: wellTestingView.getState() });
      } else if (isStreamflow) {
        nextHash = serializeUrlState({ view: "streamflow", streamflow: streamflowView.getState() });
      } else if (isWastewater) {
        nextHash = serializeUrlState({
          view: "wastewater",
          wastewater: wastewaterView?.getState?.() || wastewaterState || {},
        });
      } else if (isTestingTargets) {
        nextHash = serializeUrlState({
          view: "testing-targets",
          testingTargets: testingTargetsView?.getState?.() || testingTargetsState || {},
        });
      } else if (isDataSources) {
        nextHash = serializeUrlState({
          view: "data-sources",
          dataSources: dataSourcesView?.getState?.() || dataSourcesState || {},
        });
      } else if (isModelTesting) {
        nextHash = "#model-testing";
      } else if (isExplore && nextFocusView) {
        nextHash = FOCUS_VIEW_META[nextFocusView].hash;
      } else if (isWiki) {
        const sec = wikiSection || wikiView.getActiveSection();
        nextHash = sec ? `#wiki/${encodeURIComponent(sec)}` : "#wiki";
      }
      if (window.location.hash !== nextHash) {
        lastWrittenHash = nextHash;
        window.history.replaceState(null, "", nextHash);
      }
    }

    if (isHome) {
      ensureHomeRendered();
    } else if (isWells3D) {
      ensureWells3DToolActive(hydratedParams);
    } else if (isTesting) {
      wellTestingView.activate();
    } else if (isDataSources) {
      dataSourcesView.activate();
    } else if (isModelTesting) {
      modelTestingView.activate();
    } else if (isStreamflow) {
      streamflowView.activate();
    } else if (isWastewater) {
      ensureWastewaterActive(wastewaterState || hydratedParams);
    } else if (isTestingTargets) {
      ensureTestingTargetsActive(testingTargetsState || hydratedParams);
    } else if (isExplore) {
      ensureExplorerInitialized();
      applyFocusedView(nextFocusView, { skipFly: skipFocusFly, hydratedParams });
      if (!nextFocusView && requestedExploreMode && requestedExploreMode !== exploreMode) {
        setExploreMode(requestedExploreMode, { autoPickLab: !hydratedParams });
      }
      if (dataUnavailable) showMapDataNotice();
      requestAnimationFrame(() => {
        waterMap?.invalidateSize();
        mapFlowOverlay?.setActive(true);
        if (!nextFocusView && openTransect && !hydratedParams?.transect && !isPhoneViewport()) {
          ensureTransectModal().then((m) => m?.openPreset());
        }
        if (!nextFocusView && open3d) {
          open3DSubsurfaceModal();
        }
      });
    }
    updateMapCoordsPill();
    if (updateHash && !isHydrating) {
      scheduleUrlSync(220);
    }
  }

  function hydrateFromParsedRoute(parsed, { syncAfter = true } = {}) {
    if (!parsed) return;
    isHydrating = true;
    try {
      const p = parsed.params || {};
      pendingSelection = p.sel ? { ...p.sel } : null;

      if (parsed.view === "explore" && parsed.scenarioId) {
        openExplore({
          scenarioId: parsed.scenarioId,
          mode: parsed.exploreMode || "lab",
          focusView: parsed.focusView || null,
        });
        return;
      }

      setActiveView(parsed.view, {
        updateHash: false,
        postSlug: parsed.postSlug || null,
        wikiSection: parsed.wikiSection || null,
        testingState: parsed.testing || null,
        streamflowState: parsed.streamflow || null,
        wastewaterState: parsed.wastewater || null,
        testingTargetsState: parsed.testingTargets || null,
        dataSourcesState: parsed.dataSources || null,
        openTransect: Boolean(parsed.openTransect),
        open3d: Boolean(parsed.open3d),
        exploreMode: parsed.exploreMode || null,
        focusView: parsed.focusView || null,
        skipFocusFly: Boolean(parsed.hasCamera),
        hydratedParams: p,
      });

      if (parsed.view !== "explore") {
        return;
      }

      // Shared map basemap
      if (p.basemap && explorerHydrator) {
        explorerHydrator.setBasemap(p.basemap);
      }

      // Full Explorer (#explore) detailed hydration
      if (!parsed.focusView) {
        // 1. Pre-seed 3D depth before setExploreMode / ensureFlowField3D resolves
        if (p.depth3d) {
          if ((p.mode || exploreMode) === "flow3d" && p.depth3d !== "off") {
            savedFlow3dDepthMode = p.depth3d;
          } else if ((p.mode || exploreMode) === "lab") {
            savedLabDepthMode = p.depth3d;
          }
        }
        const targetMode = p.mode || "timeline";
        setExploreMode(targetMode, { autoPickLab: false });
        if (p.depth3d && (targetMode === "flow3d" || targetMode === "lab")) {
          applyStreamDepthMode(p.depth3d, { remember: true });
        }

        // 2. Scenario first, then year & contaminants (so applyValleyScenario cannot clobber them)
        if (p.scen) {
          applyValleyScenario(p.scen, {
            flyToDewatering: !parsed.hasCamera,
            dewateringGpm: p.gpm ?? null,
          });
        } else if (p.gpm != null) {
          setDewateringGpm(p.gpm, { syncPlumes: true });
        }
        if (p.yr != null) {
          syncYearToLayers(p.yr, { scrubbing: false });
        }
        if (Array.isArray(p.contams)) {
          setCheckedContaminants(p.contams);
          valleyPlumes?.setState({ contaminants: p.contams });
          verifiedSources?.setFilter({ activeContaminants: p.contams });
        }
        if (p.hz) {
          valleyPlumes?.setState({ horizon: p.hz });
          ["btn-depth-ws", "btn-depth-l1", "btn-depth-l2", "btn-depth-l3"].forEach((btnId) => {
            const btn = $(btnId);
            if (!btn) return;
            const active = (btn.getAttribute("data-depth") || "WS") === p.hz;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", String(active));
          });
        }
        if (p.conf) {
          valleyPlumes?.setState({ confidence: p.conf });
          verifiedSources?.setFilter({ confidence: p.conf });
          [$("btn-conf-holistic"), $("btn-conf-verified")].filter(Boolean).forEach((btn) => {
            const active = (btn.getAttribute("data-conf") || "holistic") === p.conf;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", String(active));
          });
        }
        if (p.style) {
          setPlumeRenderStyle(p.style);
        } else {
          renderHazardBandLegend();
        }

        // 3. Layer & filter toggles
        if (explorerHydrator) {
          if (Array.isArray(p.geol)) explorerHydrator.setGeologyLayers(p.geol);
          if (p.geolOp != null) explorerHydrator.setGeologyOpacity(p.geolOp);
          if (typeof p.wells === "boolean") explorerHydrator.setLayerToggle("toggle-wells", "wells", p.wells);
          if (typeof p.wsync === "boolean") {
            syncWellsToYear = p.wsync;
            if ($("toggle-sync-wells-year")) $("toggle-sync-wells-year").checked = p.wsync;
            syncWellsYearFilter();
          }
          if (p.wuse || p.wdepth) {
            explorerHydrator.setWellFilters({ use: p.wuse, depth: p.wdepth });
          }
          if (typeof p.srcs === "boolean") {
            if ($("toggle-verified-sources")) $("toggle-verified-sources").checked = p.srcs;
            verifiedSources?.setFilter({ visible: p.srcs });
            updateSourcesLifecycleReadout();
          }
          if (typeof p.mit === "boolean") {
            showMitigatedSources = p.mit;
            if ($("toggle-show-mitigated")) $("toggle-show-mitigated").checked = p.mit;
            verifiedSources?.setFilter({ hideMitigated: !p.mit });
            updateSourcesLifecycleReadout();
          }
          if (p.sstat) {
            if ($("filter-source-status")) $("filter-source-status").value = p.sstat;
            verifiedSources?.setFilter({ status: p.sstat });
          }
          if (typeof p.wqp === "boolean") explorerHydrator.setLayerToggle("toggle-wqp", "wqp", p.wqp);
          if (p.wqpp) explorerHydrator.setWqpParam(p.wqpp);
          if (typeof p.imp === "boolean") explorerHydrator.setLayerToggle("toggle-impaired", "impaired", p.imp);
          if (typeof p.usgs === "boolean") explorerHydrator.setLayerToggle("toggle-usgs-live", "usgsLive", p.usgs);
          if (typeof p.gw === "boolean") explorerHydrator.setLayerToggle("toggle-gw-levels", "gwLevels", p.gw);
          if (typeof p.spr === "boolean") explorerHydrator.setLayerToggle("toggle-springs", "springs", p.spr);
          if (typeof p.sep === "boolean") explorerHydrator.setLayerToggle("toggle-septic", "septic", p.sep);
        }

        // 4. Explorer Lab plume drop state
        const wantPlume =
          p.plume === true ||
          (targetMode === "lab" &&
            p.plume !== false &&
            (p.lscen || Number.isFinite(p.lat) || p.lcontam || p.lrel || p.lqty || p.day != null));
        if (wantPlume) {
          ensureFlowField().catch(() => null);
          loadRiskSimulations()
            .then(() => {
              if (currentView !== "explore" || focusedView) return;
              if (p.lscen && p.lscen !== "custom") {
                flowStore.applyScenario(p.lscen);
              }
              const patch = { plumeEnabled: true, pickMode: false, playing: false };
              if (p.lcontam) patch.contaminantId = p.lcontam;
              if (p.lrel) patch.releaseLevel = p.lrel;
              if (p.ldepth != null) patch.customDepthFt = p.ldepth;
              if (p.lqty) patch.sourceQuantity = p.lqty;
              if (p.day != null) patch.timeDays = p.day;
              if (Number.isFinite(p.lat) && Number.isFinite(p.lon)) {
                flowStore.dropAt(p.lon, p.lat, {
                  scenarioId: p.lscen || "custom",
                  ...patch,
                });
              } else {
                flowStore.setState(patch);
              }
              updateMapCoordsPill();
            })
            .catch(() => null);
        }

        // 5. Open Transect dock state (without clobbering shared camera)
        if (p.transect && !isPhoneViewport()) {
          const tx = p.transect;
          ensureTransectModal().then((m) => {
            if (!m || currentView !== "explore" || focusedView) return;
            if (tx.preset === "custom" && Number.isFinite(tx.lat1) && Number.isFinite(tx.lon1)) {
              m.openCustom({
                lon1: tx.lon1,
                lat1: tx.lat1,
                lon2: tx.lon2,
                lat2: tx.lat2,
                corridorM: tx.corridorM,
                ve: tx.ve,
                showPlumes: tx.showPlumes,
                expanded: tx.expanded,
              });
            } else if (tx.preset) {
              m.openPreset(tx.preset, {
                fitBounds: !parsed.hasCamera,
                corridorM: tx.corridorM,
                ve: tx.ve,
                showPlumes: tx.showPlumes,
                expanded: tx.expanded,
              });
            }
          });
        }
      }

      // Shared map camera (takes precedence over default focus/preset flyTo)
      if (parsed.hasCamera && waterMap?.map) {
        const curC = waterMap.map.getCenter();
        const targetLat = p.center?.lat ?? curC.lat;
        const targetLon = p.center?.lon ?? curC.lng;
        const targetZoom = p.zoom ?? waterMap.map.getZoom();
        waterMap.map.setView([targetLat, targetLon], targetZoom, { animate: false });
        requestAnimationFrame(() => {
          waterMap?.invalidateSize();
          waterMap?.map?.setView([targetLat, targetLon], targetZoom, { animate: false });
        });
      }

      // Attempt immediate selection resolution (also re-attempted as async datasets resolve)
      if (pendingSelection) {
        if (pendingSelection.kind === "gw" && explorerHydrator) {
          explorerHydrator.ensureLazyLayer("gwLevels");
        } else if (pendingSelection.kind === "spring" && explorerHydrator) {
          explorerHydrator.ensureLazyLayer("springs");
        }
        tryResolvePendingSelection();
      }
      updateMapCoordsPill();
    } finally {
      isHydrating = false;
    }
    if (syncAfter) {
      syncUrlNow();
    }
  }

  function flashAndScrollTarget(anchorId) {
    if (!anchorId) return false;
    const target = document.getElementById(anchorId);
    if (!target) return false;
    requestAnimationFrame(() => {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
      target.classList.remove("is-search-target");
      void target.offsetWidth;
      target.classList.add("is-search-target");
      window.setTimeout(() => target.classList.remove("is-search-target"), 1900);
    });
    return true;
  }

  // ---- Global "All Tools" Navigation Popover ----
  const navMenuWrap = $("nav-menu-wrap");
  const btnNavMenu = $("btn-nav-menu");
  const navMenuPopover = $("nav-menu-popover");
  const NAV_MENU_ACTIVE_VIEWS = new Set([
    "wells3d",
    "streamflow",
    "wastewater",
    "testing-targets",
    "model-testing",
    "data-sources",
  ]);
  const NAV_MENU_ACTIVE_FOCUS = new Set([
    "capture",
    "flow3d",
    "pfas",
    "pubplace",
    "hoback",
    "mogul",
  ]);
  let navMenuOpen = false;

  function isNavMenuOpen() {
    return navMenuOpen;
  }

  function closeNavMenu({ returnFocus = false } = {}) {
    if (!navMenuOpen && navMenuPopover?.classList.contains("is-hidden")) return;
    navMenuOpen = false;
    navMenuPopover?.classList.add("is-hidden");
    btnNavMenu?.setAttribute("aria-expanded", "false");
    if (returnFocus) btnNavMenu?.focus();
  }

  function openNavMenu() {
    if (!navMenuPopover) return;
    siteSearch?.close?.({ blurInput: false });
    navMenuOpen = true;
    navMenuPopover.classList.remove("is-hidden");
    btnNavMenu?.setAttribute("aria-expanded", "true");
  }

  function updateNavMenuActiveState(viewName, focusName) {
    const isActive =
      NAV_MENU_ACTIVE_VIEWS.has(viewName) ||
      (viewName === "explore" && NAV_MENU_ACTIVE_FOCUS.has(focusName));
    btnNavMenu?.classList.toggle("is-active", isActive);
    if (!navMenuPopover) return;
    const currentHash =
      viewName === "explore" && focusName && FOCUS_VIEW_META[focusName]
        ? FOCUS_VIEW_META[focusName].hash
        : viewName === "explore"
          ? "#explore"
          : viewName === "wells3d"
            ? "#wells-3d"
            : viewName === "testing"
              ? "#well-testing"
              : `#${viewName}`;
    navMenuPopover.querySelectorAll("a[data-nav-hash]").forEach((a) => {
      const h = a.getAttribute("data-nav-hash");
      const match =
        h === currentHash ||
        (viewName === "wiki" && h && window.location.hash.startsWith(h));
      a.classList.toggle("is-current", Boolean(match));
      if (match) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  }

  btnNavMenu?.addEventListener("click", (e) => {
    e.stopPropagation();
    if (navMenuOpen) closeNavMenu();
    else openNavMenu();
  });

  navMenuPopover?.addEventListener("click", (e) => {
    const submitLink = e.target.closest?.("a[data-nav-submit-well]");
    if (submitLink) {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button === 1) return;
      e.preventDefault();
      closeNavMenu();
      close3DSubsurfaceModal();
      closeMobileRail();
      setActiveView("home", { updateHash: true, focusView: null });
      flashAndScrollTarget("home-contribute-card");
      return;
    }
    const navLink = e.target.closest?.("a[data-nav-hash]");
    if (!navLink) return;
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button === 1) return;
    const targetHash = navLink.getAttribute("data-nav-hash");
    if (!targetHash) return;
    e.preventDefault();
    closeNavMenu();
    close3DSubsurfaceModal();
    closeMobileRail();
    const parsed = parseUrlHash(targetHash);
    if (window.location.hash !== targetHash) {
      lastWrittenHash = targetHash;
      try {
        window.history.pushState(null, "", targetHash);
      } catch (_err) {
        window.location.hash = targetHash;
      }
    }
    hydrateFromParsedRoute(parsed, { syncAfter: false });
  });

  document.addEventListener("pointerdown", (e) => {
    if (!navMenuOpen) return;
    if (navMenuWrap?.contains(e.target)) return;
    closeNavMenu();
  });

  // Guided Stories Bridge inside #view-explore layer rail
  $("rail-section-mode")?.addEventListener("click", (e) => {
    const chip = e.target.closest?.("button[data-rail-focus]");
    if (!chip) return;
    const fv = chip.getAttribute("data-rail-focus");
    if (!fv || !FOCUS_VIEW_META[fv]) return;
    setActiveView("explore", { focusView: fv, updateHash: true });
    closeMobileRail();
  });

  const siteSearch = createSiteSearch({
    rootEl: $("site-search"),
    mobileTriggerEl: $("btn-site-search-open"),
    loadCatalog: loadDataSourcesCatalog,
    isPhoneViewport,
    onOpen: () => closeNavMenu(),
    onSelect: (item) => {
      if (!item) return;
      if (item.external && item.url) {
        window.open(item.url, "_blank", "noopener,noreferrer");
        return;
      }
      close3DSubsurfaceModal();
      closeMobileRail();
      const targetHash = item.hash || "#home";
      const parsed = parseUrlHash(targetHash);
      if (window.location.hash !== targetHash) {
        lastWrittenHash = targetHash;
        try {
          window.history.pushState(null, "", targetHash);
        } catch (_err) {
          window.location.hash = targetHash;
        }
      }
      hydrateFromParsedRoute(parsed, { syncAfter: false });

      if (item.scrollTarget) {
        if (parsed.view === "wiki") {
          wikiView.scrollToAnchor(item.scrollTarget);
        } else if (parsed.view === "testing" && item.scrollTarget === "wt-directory-section") {
          wellTestingView.scrollToDirectory();
        } else if (parsed.view === "model-testing") {
          modelTestingView.scrollToAnchor(item.scrollTarget);
        } else {
          flashAndScrollTarget(item.scrollTarget);
        }
      }
    },
  });

  // ---- Topbar & Global Event Listeners ----

  $("btn-share-view")?.addEventListener("click", (e) => {
    handleShareViewClick(e.currentTarget);
  });
  $("btn-fsc-share")?.addEventListener("click", (e) => {
    handleShareViewClick(e.currentTarget);
  });
  $("btn-copy-coords")?.addEventListener("click", async (e) => {
    if (!activeCoordsCopyValue) return;
    const btn = e.currentTarget;
    const ok = await copyTextToClipboard(activeCoordsCopyValue);
    if (btn) {
      btn.textContent = ok ? "Copied!" : "Copy";
      btn.classList.toggle("is-copied", ok);
      clearTimeout(coordsCopyResetTimer);
      coordsCopyResetTimer = setTimeout(() => {
        btn.textContent = "Copy";
        btn.classList.remove("is-copied");
      }, 1500);
    }
    showToast(ok ? `Coordinates copied: ${activeCoordsCopyValue}` : `Coordinates: ${activeCoordsCopyValue}`);
  });
  $("btn-fsc-copy-coords")?.addEventListener("click", async (e) => {
    const text = $("fsc-coords-val")?.textContent?.trim() || activeCoordsCopyValue;
    if (!text) return;
    const btn = e.currentTarget;
    const ok = await copyTextToClipboard(text);
    if (btn) {
      btn.classList.toggle("is-copied", ok);
      clearTimeout(coordsCopyResetTimer);
      coordsCopyResetTimer = setTimeout(() => {
        btn.classList.remove("is-copied");
      }, 1400);
    }
    showToast(ok ? `Coordinates copied: ${text}` : `Coordinates: ${text}`);
  });

  $("site-title-link")?.addEventListener("click", (e) => {
    e.preventDefault();
    setActiveView("home", { updateHash: true, focusView: null });
    closeMobileRail();
  });

  for (const key of VALID_VIEWS) {
    tabs[key]?.addEventListener("click", () => setActiveView(key, { updateHash: true, focusView: null }));
  }
  for (const [fvKey, meta] of Object.entries(FOCUS_VIEW_META)) {
    meta.tabEl?.addEventListener("click", () =>
      setActiveView("explore", { focusView: fvKey, updateHash: true })
    );
  }
  $("btn-open-full-explorer")?.addEventListener("click", () => {
    setActiveView("explore", { focusView: null, updateHash: true });
    closeMobileRail();
  });
  $("btn-fsc-home")?.addEventListener("click", () => {
    setActiveView("home", { focusView: null, updateHash: true });
  });
  $("btn-wells3d-home")?.addEventListener("click", () => {
    setActiveView("home", { focusView: null, updateHash: true });
  });
  $("btn-wells3d-explore")?.addEventListener("click", () => {
    setActiveView("explore", { focusView: null, updateHash: true });
  });
  $("btn-fsc-explore")?.addEventListener("click", () => {
    setActiveView("explore", { focusView: null, updateHash: true });
  });
  $("btn-fsc-next")?.addEventListener("click", () => {
    if (isPhoneViewport() && fscSheetState === "expanded") {
      setFocusSheetState("half");
    }
    if (isTimelineStory(focusedView)) {
      const steps = TIMELINE_STORIES[focusedView].steps;
      if (focusIsAnimating) {
        const nextIdx = Math.min(steps.length - 1, focusPfasStepIdx + 1);
        stepTimelineStoryTo(nextIdx, { animate: false });
        return;
      }
      if (focusPfasStepIdx >= steps.length - 1) {
        stepTimelineStoryTo(0, { animate: false });
      } else {
        stepTimelineStoryTo(focusPfasStepIdx + 1, { animate: true });
      }
    } else if (focusedView === "lab") {
      const steps = getActiveLabStory().steps;
      if (focusIsAnimating) {
        const nextIdx = Math.min(steps.length - 1, focusLabStepIdx + 1);
        stepLabStoryTo(nextIdx, { animate: false });
        return;
      }
      if (focusLabStepIdx >= steps.length - 1) {
        stepLabStoryTo(0, { animate: false });
      } else {
        stepLabStoryTo(focusLabStepIdx + 1, { animate: true });
      }
    }
  });
  $("btn-fsc-lab-play")?.addEventListener("click", () => {
    if (focusedView !== "lab") return;
    if (focusIsAnimating) {
      stopFocusAnimations();
      syncLabTimelineControls(flowStore.getState().timeDays);
      scheduleUrlSync();
    } else {
      const curDay = Number(flowStore.getState().timeDays) || 0;
      startLabAutoPlay({ fromStart: curDay >= LAB_MAX_DAYS - 1 });
    }
  });
  $("fsc-lab-day-slider")?.addEventListener("input", (e) => {
    if (focusedView !== "lab") return;
    const day = Math.max(0, Math.min(LAB_MAX_DAYS, Number(e.target.value) || 0));
    stopFocusAnimations();
    flowStore.setState({ timeDays: day, playing: false });
    syncLabTimelineControls(day);
  });
  $("fsc-lab-day-slider")?.addEventListener("change", () => {
    if (focusedView !== "lab") return;
    scheduleUrlSync();
  });
  $("fsc-lab-contaminant")?.addEventListener("change", (e) => {
    const val = String(e.target.value || "nitrate").toLowerCase();
    if (!LAB_STORY_CATALOG[val]) return;
    stopFocusAnimations();
    ++labHydrationSeq;
    focusLabContaminant = val;
    focusLabStepIdx = 0;
    focusLabLatestStats = null;
    flowStore.setState({
      contaminantId: focusLabContaminant,
      sourceQuantity: focusLabQuantity,
      plumeEnabled: true,
      pickMode: true,
      playing: false,
      timeDays: 0,
    });
    renderFocusStoryCard();
    scheduleUrlSync();
    if (!window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
      startLabAutoPlay({ fromStart: true });
    }
  });
  $("fsc-lab-qty-bar")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-fsc-qty]");
    if (!btn) return;
    const qty = String(btn.getAttribute("data-fsc-qty") || "medium").toLowerCase();
    if (!["small", "medium", "large"].includes(qty)) return;
    stopFocusAnimations();
    ++labHydrationSeq;
    focusLabQuantity = qty;
    focusLabStepIdx = 0;
    focusLabLatestStats = null;
    flowStore.setState({
      contaminantId: focusLabContaminant,
      sourceQuantity: focusLabQuantity,
      plumeEnabled: true,
      pickMode: true,
      playing: false,
      timeDays: 0,
    });
    renderFocusStoryCard();
    scheduleUrlSync();
    if (!window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
      startLabAutoPlay({ fromStart: true });
    }
  });
  $("fsc-capture-preset")?.addEventListener("change", (e) => {
    const id = String(e.target.value || "wilson");
    const preset = CAPTURE_LOCATION_PRESETS.find((p) => p.id === id);
    if (!preset) return;
    capturePresetId = preset.id;
    captureLon = preset.lon;
    captureLat = preset.lat;
    captureLocationLabel = preset.label;
    if (isPhoneViewport()) {
      setFocusSheetState("peek");
    }
    updateMapCoordsPill();
    scheduleUrlSync();
    const seq = ++captureRunSeq;
    Promise.all([ensureFlowField().catch(() => null), ensureFlowField3D().catch(() => null)])
      .then(() => {
        if (focusedView === "capture" && seq === captureRunSeq) {
          runCaptureZoneAnalysis({ fitBounds: true });
        }
      })
      .catch(() => null);
  });
  $("fsc-capture-depth-bar")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-fsc-depth]");
    if (!btn) return;
    const dk = String(btn.getAttribute("data-fsc-depth") || "mid");
    if (!CAPTURE_DEPTH_PRESETS[dk]) return;
    captureDepthKey = dk;
    scheduleUrlSync();
    const seq = ++captureRunSeq;
    Promise.all([ensureFlowField().catch(() => null), ensureFlowField3D().catch(() => null)])
      .then(() => {
        if (focusedView === "capture" && seq === captureRunSeq) {
          runCaptureZoneAnalysis({ fitBounds: false });
        }
      })
      .catch(() => null);
  });
  $("fsc-capture-report")?.addEventListener("change", (e) => {
    const chk = e.target.closest("input[data-cap-toggle-septics]");
    if (!chk) return;
    captureShowSeptics = Boolean(chk.checked);
    captureOverlay?.setShowSeptics?.(captureShowSeptics);
  });
  $("fsc-capture-report")?.addEventListener("click", (e) => {
    const testBtn = e.target.closest("button[data-cap-open-testing]");
    if (testBtn) {
      setActiveView("testing", {
        updateHash: true,
        testingState: {
          entity: "residential",
          src: "well",
          lat: captureLat,
          lon: captureLon,
          depthKey: captureDepthKey,
          label: captureLocationLabel || "Selected capture point",
        },
      });
      return;
    }
    const btn = e.target.closest("button[data-cap-src-idx], button[data-cap-mit-idx]");
    if (!btn || !captureUpgradient) return;
    const isMit = btn.hasAttribute("data-cap-mit-idx");
    const idx = Number(btn.getAttribute(isMit ? "data-cap-mit-idx" : "data-cap-src-idx"));
    const list = isMit ? captureUpgradient.mitigatedSources : captureUpgradient.activeSources;
    const item = list?.[idx];
    if (!item || !item.feature) return;
    const latlng = typeof L !== "undefined" ? L.latLng(item.lat, item.lon) : { lat: item.lat, lng: item.lon };
    const props = item.feature.properties || {};
    waterMap?.highlightPoint(latlng, {
      kind: "src",
      id: props.id || props.permit_id || props.name || null,
      label: props.name || props.id || "Regulatory Site",
    });
    if (isPhoneViewport()) {
      setFocusSheetState("peek");
    }
    inspector.showVerifiedSource(props);
  });
  $("fsc-flow3d-depth-bar")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-fsc-flow-depth]");
    if (!btn) return;
    const mode = String(btn.getAttribute("data-fsc-flow-depth") || "all3").toLowerCase();
    if (!["all3", "shallow", "mid", "deep"].includes(mode)) return;
    applyStreamDepthMode(mode, { remember: false });
    renderFocusStoryCard();
    scheduleUrlSync();
  });
  $("fsc-mobile-peek-bar")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-fsc-expand]");
    if (!btn) return;
    setFocusSheetState("expanded");
  });
  {
    const sheetBar = $("fsc-sheet-bar");
    let sheetTouchStartY = null;
    let sheetSwipedRecently = false;
    const handleSheetClick = () => {
      if (sheetSwipedRecently) {
        sheetSwipedRecently = false;
        return;
      }
      cycleFocusSheetState();
    };
    $("btn-fsc-sheet-handle")?.addEventListener("click", handleSheetClick);
    $("btn-fsc-sheet-toggle")?.addEventListener("click", handleSheetClick);
    if (sheetBar) {
      sheetBar.addEventListener(
        "touchstart",
        (e) => {
          if (e.touches && e.touches.length === 1) {
            sheetTouchStartY = e.touches[0].clientY;
          }
        },
        { passive: true }
      );
      sheetBar.addEventListener(
        "touchend",
        (e) => {
          if (sheetTouchStartY === null) return;
          const touch = e.changedTouches && e.changedTouches[0];
          const dy = touch ? touch.clientY - sheetTouchStartY : 0;
          sheetTouchStartY = null;
          if (Math.abs(dy) < 24) return;
          sheetSwipedRecently = true;
          const isPeekDefault = focusedView === "capture" || focusedView === "flow3d";
          if (dy < 0) {
            // Swipe up -> expand
            if (fscSheetState === "peek") {
              setFocusSheetState(isPeekDefault ? "expanded" : "half");
            } else if (fscSheetState === "half") {
              setFocusSheetState("expanded");
            }
          } else {
            // Swipe down -> collapse
            if (fscSheetState === "expanded") {
              setFocusSheetState(isPeekDefault ? "peek" : "half");
            } else if (fscSheetState === "half") {
              setFocusSheetState("peek");
            }
          }
        },
        { passive: true }
      );
    }
  }
  $("btn-fsc-prev")?.addEventListener("click", () => {
    if (isTimelineStory(focusedView) && focusPfasStepIdx > 0) {
      stepTimelineStoryTo(focusPfasStepIdx - 1, { animate: false });
    } else if (focusedView === "lab" && focusLabStepIdx > 0) {
      stepLabStoryTo(focusLabStepIdx - 1, { animate: false });
    }
  });

  focusSelect?.addEventListener("change", () => {
    const val = focusSelect.value;
    if (!FOCUS_AREAS[val]) return;
    if (currentView === "explore" && focusedView) {
      waterMap?.flyToArea(val);
    } else {
      openExplore({ focusArea: val });
    }
    closeMobileRail();
  });

  btnLayers?.addEventListener("click", () => {
    if (layerRail?.classList.contains("is-open")) {
      closeMobileRail();
    } else {
      if (currentView !== "explore") setActiveView("explore", { updateHash: true });
      openMobileRail();
    }
  });
  btnCloseRail?.addEventListener("click", closeMobileRail);
  railBackdrop?.addEventListener("click", closeMobileRail);

  window.addEventListener("hashchange", () => {
    closeNavMenu();
    if (window.location.hash && window.location.hash === lastWrittenHash) return;
    const route = parseHashRoute();
    hydrateFromParsedRoute(route, { syncAfter: false });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (isLightboxOpen()) {
        return;
      }
      if (siteSearch?.isOpen?.()) {
        return;
      }
      if (isNavMenuOpen()) {
        e.preventDefault();
        closeNavMenu({ returnFocus: true });
        return;
      }
      if (subsurface3DModalOpen) {
        close3DSubsurfaceModal();
        return;
      }
      if (flowStore.getState().pickMode && focusedView !== "capture" && focusedView !== "lab") {
        flowStore.setState({ pickMode: false });
      }
      closeMobileRail();
      inspector.hide();
    }
  });

  // Boot initial route (default: #home when data/ exists; auto-route bare URL to #wiki/how-it-works on code-only preview)
  const hadInitialHash = Boolean(window.location.hash);
  const initialRoute = parseHashRoute();
  lastWrittenHash = window.location.hash || "";
  hydrateFromParsedRoute(initialRoute, { syncAfter: hadInitialHash && !initialRoute.hasQuery });
  if (!hadInitialHash && initialRoute.view === "home") {
    loadValleySummary().catch(() => {
      markDataUnavailable();
      if (currentView === "home" && !window.location.hash) {
        setActiveView("wiki", { wikiSection: "how-it-works", updateHash: true });
      }
    });
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
