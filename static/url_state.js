// Pure, zero-dependency universal URL hash-query codec for Teton County Water Explorer.
// Encodes/decodes canonical #<route>?k=v state across Stories, Tools, Full Explorer,
// 3D Well Map, Wiki, and Home while preserving subpath deployments (/teton_water_model/,
// /water/, or root /) and legacy hash aliases.

export const BOUNDS = Object.freeze({
  minLat: 42.8,
  maxLat: 44.3,
  minLon: -111.5,
  maxLon: -110.0,
  minZoom: 9,
  maxZoom: 18,
  minYear: 1915,
  maxYear: 2036,
});

export const VALID_PLUME_IDS = Object.freeze([
  "nitrate",
  "pfas",
  "ammonia",
  "benzene",
  "pesticides",
  "ecoli",
]);

export const DEFAULT_EXPLORE_CONTAMS = Object.freeze(["nitrate", "pfas"]);

export const VALID_GEOL_KEYS = Object.freeze([
  "unified",
  "ngmdb24k",
  "ngmdb63k",
  "detailed",
  "bedrock",
  "surficial",
  "aquifers",
  "faults",
  "landslides",
]);

export const VALID_BASEMAPS = Object.freeze(["light", "usgs", "terrain", "satellite"]);
export const VALID_HORIZONS = Object.freeze(["WS", "L1", "L2", "L3"]);
export const VALID_LAB_CONTAMS = Object.freeze(["nitrate", "pfas", "benzene", "ecoli", "phosphorus"]);
export const VALID_LAB_QTYS = Object.freeze(["small", "medium", "large"]);
export const VALID_LAB_RELEASES = Object.freeze(["surface_4ft", "water_table", "deep_custom"]);
export const VALID_DEPTH3D = Object.freeze(["all3", "shallow", "mid", "deep", "off"]);
export const VALID_CAPTURE_DEPTHS = Object.freeze(["shallow", "mid", "deep"]);
export const VALID_CAPTURE_PRESETS = Object.freeze([
  "wilson",
  "south_park",
  "jackson",
  "teton_village",
  "hoback",
  "moose",
  "custom",
]);
export const VALID_WELLS3D_REGIONS = Object.freeze([
  "wilson_fall_creek",
  "fish_creek",
  "flat_creek",
  "hoback",
  "all_valley",
]);
export const VALID_WELLS3D_FILTERS = Object.freeze(["all", "depth_swl", "domestic", "deep"]);
export const VALID_TESTING_ENTITIES = Object.freeze([
  "residential",
  "small_business",
  "pws",
  "school_childcare",
  "nonresident_idaho",
]);
export const VALID_TESTING_SOURCES = Object.freeze(["well", "tap"]);
export const VALID_STREAMFLOW_SCALES = Object.freeze(["per_stream", "log", "linear"]);
export const VALID_STREAMFLOW_MODES = Object.freeze(["total", "gw"]);
export const VALID_WASTEWATER_CLASSES = Object.freeze([
  "Septic_Buried",
  "Septic_Raised",
  "Multiple_Types",
  "Advanced_Treatment",
  "Unknown",
  "Public",
  "VacantLot_Undeveloped",
]);
export const VALID_WASTEWATER_GAPS = Object.freeze([
  "all",
  "vacant_built",
  "outside_survey",
  "unknown_likely",
  "multi_addr",
]);
export const VALID_WASTEWATER_SUBAREAS = Object.freeze([
  "all",
  "alta",
  "moran",
  "kelly",
  "teton_village",
  "wilson",
  "south_fall_creek",
  "jackson",
  "south_park",
  "hoback",
]);
export const VALID_WASTEWATER_OVERLAYS = Object.freeze(["outside", "shallow", "nitrate", "wells"]);
export const DEFAULT_WASTEWATER_CAMERA = Object.freeze({ lat: 43.485, lon: -110.8, z: 11 });
export const VALID_TESTING_TARGET_CATS = Object.freeze([
  "all",
  "west_bank_pfas",
  "pfas",
  "nitrate",
  "head_flow",
]);
export const DEFAULT_TESTING_TARGETS_CAMERA = Object.freeze({ lat: 43.495, lon: -110.785, z: 11 });

export const CAPTURE_PRESET_COORDS = Object.freeze({
  wilson: Object.freeze({ lat: 43.4855, lon: -110.8695 }),
  south_park: Object.freeze({ lat: 43.4138, lon: -110.7748 }),
  jackson: Object.freeze({ lat: 43.4745, lon: -110.7685 }),
  teton_village: Object.freeze({ lat: 43.5415, lon: -110.8485 }),
  hoback: Object.freeze({ lat: 43.3265, lon: -110.7332 }),
  moose: Object.freeze({ lat: 43.6512, lon: -110.7185 }),
});

export const LAB_DEFAULT_COORDS = Object.freeze({ lat: 43.4998, lon: -110.8755 });

export const DEFAULT_VIEW_CAMERAS = Object.freeze({
  explore: Object.freeze({ lat: 43.475, lon: -110.82, z: 11 }),
  pfas: Object.freeze({ lat: 43.52, lon: -110.77, z: 11 }),
  pubplace: Object.freeze({ lat: 43.412, lon: -110.774, z: 13 }),
  hoback: Object.freeze({ lat: 43.329, lon: -110.73, z: 13.5 }),
  mogul: Object.freeze({ lat: 43.4812, lon: -110.7615, z: 15 }),
  flow3d: Object.freeze({ lat: 43.475, lon: -110.82, z: 11 }),
  lab: Object.freeze({ lat: 43.488, lon: -110.875, z: 13 }),
  capture: Object.freeze({ lat: 43.4855, lon: -110.8695, z: 12.5 }),
});

export const FOCUS_HASH_BY_KEY = Object.freeze({
  pfas: "#pfas-plume",
  pubplace: "#pubplace-story",
  hoback: "#hoback-story",
  mogul: "#mogul-benzene",
  flow3d: "#flow-3d",
  lab: "#point-source-lab",
  capture: "#capture-zone",
});

export const STORY_STEP_COUNTS = Object.freeze({
  pfas: 6,
  pubplace: 6,
  hoback: 6,
  mogul: 6,
});

const WIKI_SECTIONS = new Set([
  "how-it-works",
  "briefing",
  "actions",
  "risks",
  "records",
  "our-data",
  "methodology",
  "deploy",
]);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function roundNum(v, decimals) {
  const f = Math.pow(10, decimals);
  return Math.round(v * f) / f;
}

function fmtTrim(v, decimals) {
  const s = Number(v).toFixed(decimals);
  return s.replace(/\.0+$/, "").replace(/(\.\d*[1-9])0+$/, "$1");
}

function parseFinite(raw) {
  if (raw === null || raw === undefined || raw === "") return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function parseLatLonPair(raw) {
  if (!raw || typeof raw !== "string") return null;
  const parts = raw.split(",");
  if (parts.length !== 2) return null;
  const lat = parseFinite(parts[0].trim());
  const lon = parseFinite(parts[1].trim());
  if (lat === null || lon === null) return null;
  if (lat < BOUNDS.minLat || lat > BOUNDS.maxLat || lon < BOUNDS.minLon || lon > BOUNDS.maxLon) {
    return null;
  }
  return { lat, lon };
}

function parseCoord(latRaw, lonRaw) {
  const lat = parseFinite(latRaw);
  const lon = parseFinite(lonRaw);
  if (lat === null || lon === null) return null;
  if (lat < BOUNDS.minLat || lat > BOUNDS.maxLat || lon < BOUNDS.minLon || lon > BOUNDS.maxLon) {
    return null;
  }
  return { lat, lon };
}

function normalizeBasemap(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "topo" || s === "terrain") return "terrain";
  if (s === "sat" || s === "satellite") return "satellite";
  if (s === "usgs") return "usgs";
  if (s === "light") return "light";
  return null;
}

function normalizeCaptureDepth(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "shallow" || s === "25" || s === "25ft") return "shallow";
  if (s === "mid" || s === "95" || s === "95ft") return "mid";
  if (s === "deep" || s === "320" || s === "320ft") return "deep";
  return null;
}

function normalizeDepth3d(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "all3" || s === "all" || s === "3") return "all3";
  if (s === "shallow" || s === "25" || s === "25ft") return "shallow";
  if (s === "mid" || s === "95" || s === "95ft") return "mid";
  if (s === "deep" || s === "320" || s === "320ft") return "deep";
  if (s === "off" || s === "none" || s === "0") return "off";
  return null;
}

function normalizeScenario(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "historical") return { scen: "historical", gpm: null };
  if (s === "baseline_2036" || s === "baseline") return { scen: "baseline_2036", gpm: null };
  if (s === "mitigated_2036" || s === "mitigated") return { scen: "mitigated_2036", gpm: null };
  if (s === "dewatering") return { scen: "dewatering", gpm: null };
  if (s === "dewatering_150" || s === "150gpm") return { scen: "dewatering", gpm: 150 };
  if (s === "dewatering_400" || s === "400gpm") return { scen: "dewatering", gpm: 400 };
  return null;
}

function parseBoolFlag(raw) {
  if (raw === null || raw === undefined || raw === "") return null;
  const s = String(raw).trim().toLowerCase();
  if (s === "1" || s === "true" || s === "on" || s === "yes") return true;
  if (s === "0" || s === "false" || s === "off" || s === "no") return false;
  return null;
}

function parseSelection(raw) {
  if (!raw || typeof raw !== "string") return null;
  const idx = raw.indexOf(":");
  if (idx <= 0) return null;
  const kind = raw.slice(0, idx).trim().toLowerCase();
  const val = raw.slice(idx + 1).trim();
  if (!val) return null;
  if (kind === "pt") {
    const pt = parseLatLonPair(val);
    return pt ? { kind: "pt", lat: pt.lat, lon: pt.lon } : null;
  }
  if (["src", "well", "wqp", "usgs", "gw", "spring"].includes(kind)) {
    return { kind, id: val };
  }
  return null;
}

function serializeSelection(sel) {
  if (!sel || typeof sel !== "object") return null;
  if (sel.kind === "pt" && Number.isFinite(sel.lat) && Number.isFinite(sel.lon)) {
    return `pt:${sel.lat.toFixed(5)},${sel.lon.toFixed(5)}`;
  }
  if (["src", "well", "wqp", "usgs", "gw", "spring"].includes(sel.kind) && sel.id) {
    return `${sel.kind}:${String(sel.id).trim()}`;
  }
  return null;
}

function matchCapturePreset(lat, lon) {
  for (const [id, pt] of Object.entries(CAPTURE_PRESET_COORDS)) {
    if (Math.abs(lat - pt.lat) < 1e-4 && Math.abs(lon - pt.lon) < 1e-4) {
      return id;
    }
  }
  return null;
}

/**
 * Parse a location hash (e.g. "#capture-zone?lat=43.4910&lon=-110.8610&depth=deep")
 * into a normalized route + validated view params object.
 */
export function parseUrlHash(rawHash = "") {
  const cleaned = String(rawHash || "").replace(/^#/, "").trim();
  const qIdx = cleaned.indexOf("?");
  const routeRaw = (qIdx >= 0 ? cleaned.slice(0, qIdx) : cleaned).trim();
  const queryRaw = qIdx >= 0 ? cleaned.slice(qIdx + 1) : "";
  const lower = routeRaw.toLowerCase();
  const sp = new URLSearchParams(queryRaw);

  // 1. Match canonical & legacy routes
  let base = { view: "home", focusView: null };

  if (!lower || lower === "home") {
    base = { view: "home", focusView: null };
  } else if (lower === "pfas-plume" || lower === "pfas-map" || lower === "explore/pfas") {
    base = { view: "explore", focusView: "pfas" };
  } else if (
    lower === "pubplace-story" ||
    lower === "pub-place-story" ||
    lower === "south-park-story" ||
    lower === "pubplace"
  ) {
    base = { view: "explore", focusView: "pubplace" };
  } else if (lower === "hoback-story" || lower === "hoback-nitrate" || lower === "hoback") {
    base = { view: "explore", focusView: "hoback" };
  } else if (
    lower === "mogul-benzene" ||
    lower === "benzene-story" ||
    lower === "jackson-benzene-story" ||
    lower === "mogul"
  ) {
    base = { view: "explore", focusView: "mogul" };
  } else if (
    lower === "flow-3d" ||
    lower === "current-flow" ||
    lower === "3d-flow" ||
    lower === "flow3d" ||
    lower === "explore/flow3d"
  ) {
    base = { view: "explore", focusView: "flow3d" };
  } else if (
    lower === "point-source-lab" ||
    lower === "point-source" ||
    lower === "lab" ||
    lower === "explore/lab"
  ) {
    base = { view: "explore", focusView: "lab" };
  } else if (
    lower === "capture-zone" ||
    lower === "water-source" ||
    lower === "water-source-lab" ||
    lower === "where-water-comes-from" ||
    lower === "explore/capture"
  ) {
    base = { view: "explore", focusView: "capture" };
  } else if (lower === "explore" || lower === "map" || lower === "explore/timeline") {
    base = { view: "explore", focusView: null, exploreMode: "timeline" };
  } else if (lower === "simulations" || lower.startsWith("simulations/")) {
    const parts = routeRaw.split("/");
    base = {
      view: "explore",
      exploreMode: "lab",
      focusView: "lab",
      scenarioId: parts[1] ? decodeURIComponent(parts[1]).trim() : null,
    };
  } else if (lower === "sections" || lower === "subsurface") {
    base = { view: "explore", focusView: null, openTransect: true };
  } else if (lower === "wells-3d" || lower === "3d-wells" || lower === "wells3d" || lower === "3d") {
    base = { view: "wells3d", focusView: null };
  } else if (
    lower === "well-testing" ||
    lower === "water-testing" ||
    lower === "test-well" ||
    lower === "free-testing" ||
    lower === "qualify" ||
    lower === "testing"
  ) {
    base = { view: "testing", focusView: null };
  } else if (lower === "posts" || lower.startsWith("posts/")) {
    const slug = lower.startsWith("posts/") ? decodeURIComponent(routeRaw.slice(6)).trim().toLowerCase() : "";
    if (slug === "pfas") base = { view: "explore", focusView: "pfas" };
    else if (slug === "ecoli") base = { view: "explore", focusView: "lab" };
    else base = { view: "home", focusView: null };
  } else if (lower === "pfas") {
    base = { view: "explore", focusView: "pfas" };
  } else if (lower === "ecoli" || lower === "town-water") {
    base = { view: "explore", focusView: null, exploreMode: "timeline" };
  } else if (lower === "models" || lower.startsWith("models/")) {
    base = { view: "explore", focusView: null, exploreMode: "timeline" };
  } else if (lower === "wiki" || lower.startsWith("wiki/")) {
    const sec = lower.startsWith("wiki/") ? decodeURIComponent(routeRaw.slice(5)).trim().toLowerCase() : null;
    base = { view: "wiki", focusView: null, wikiSection: sec && WIKI_SECTIONS.has(sec) ? sec : sec || null };
  } else if (
    lower === "briefing" ||
    lower === "actions" ||
    lower === "risks" ||
    lower === "records" ||
    lower === "our-data" ||
    lower === "methodology" ||
    lower === "deploy"
  ) {
    base = { view: "wiki", focusView: null, wikiSection: lower };
  } else if (lower === "data-sources" || lower === "datasets") {
    base = { view: "data-sources", focusView: null };
  } else if (
    lower === "model-testing" ||
    lower === "how-we-test" ||
    lower === "validation" ||
    lower === "confidence"
  ) {
    base = { view: "model-testing", focusView: null };
  } else if (
    lower === "testing-targets" ||
    lower === "priority-testing" ||
    lower === "next-20" ||
    lower === "where-to-test" ||
    lower === "model-gaps" ||
    lower === "testing-map"
  ) {
    base = { view: "testing-targets", focusView: null };
  } else if (
    lower === "streamflow" ||
    lower === "streams" ||
    lower === "stream-timeline" ||
    lower === "rivers-cfs"
  ) {
    base = { view: "streamflow", focusView: null };
  } else if (
    lower === "wastewater" ||
    lower === "septic-map" ||
    lower === "wastewater-map" ||
    lower === "septic-polygons"
  ) {
    base = { view: "wastewater", focusView: null };
  } else if (lower === "septic") {
    base = { view: "wiki", focusView: null, wikiSection: "our-data" };
  } else if (lower === "data-requests" || lower === "prr") {
    base = { view: "wiki", focusView: null, wikiSection: "records" };
  } else if (lower === "how-it-works" || lower === "explainer" || lower === "how" || lower === "model-guide") {
    base = { view: "wiki", focusView: null, wikiSection: "how-it-works" };
  } else if (lower === "calibration" || lower === "methods") {
    base = { view: "wiki", focusView: null, wikiSection: "methodology" };
  }

  // 2. Decode query parameters cleanly by view type
  const params = {};
  if (base.view === "explore") {
    const camCenter = parseLatLonPair(sp.get("c"));
    const zoomNum = parseFinite(sp.get("z"));
    if (camCenter) params.center = camCenter;
    if (zoomNum !== null) params.zoom = roundNum(clamp(zoomNum, BOUNDS.minZoom, BOUNDS.maxZoom), 2);

    const bm = normalizeBasemap(sp.get("bm"));
    if (bm) params.basemap = bm;

    const sel = parseSelection(sp.get("sel"));
    if (sel) params.sel = sel;

    const fv = base.focusView;
    if (fv && STORY_STEP_COUNTS[fv]) {
      const stepNum = parseFinite(sp.get("step"));
      if (stepNum !== null) {
        params.step = clamp(Math.round(stepNum), 1, STORY_STEP_COUNTS[fv]);
      }
    } else if (fv === "capture") {
      const presetRaw = String(sp.get("preset") || "").trim().toLowerCase();
      const coord = parseCoord(sp.get("lat"), sp.get("lon"));
      if (coord) {
        params.lat = coord.lat;
        params.lon = coord.lon;
        const matched = matchCapturePreset(coord.lat, coord.lon);
        params.preset = VALID_CAPTURE_PRESETS.includes(presetRaw)
          ? presetRaw
          : matched || "custom";
      } else if (presetRaw && CAPTURE_PRESET_COORDS[presetRaw]) {
        params.preset = presetRaw;
        params.lat = CAPTURE_PRESET_COORDS[presetRaw].lat;
        params.lon = CAPTURE_PRESET_COORDS[presetRaw].lon;
      }
      const depth = normalizeCaptureDepth(sp.get("depth"));
      if (depth) params.depth = depth;
    } else if (fv === "lab") {
      const coord = parseCoord(sp.get("lat"), sp.get("lon"));
      if (coord) {
        params.lat = coord.lat;
        params.lon = coord.lon;
      }
      const contam = String(sp.get("contam") || "").trim().toLowerCase();
      if (VALID_LAB_CONTAMS.includes(contam)) params.contam = contam;
      const qty = String(sp.get("qty") || "").trim().toLowerCase();
      if (VALID_LAB_QTYS.includes(qty)) params.qty = qty;
      const stepNum = parseFinite(sp.get("step"));
      if (stepNum !== null) params.step = clamp(Math.round(stepNum), 1, 5);
      const dayNum = parseFinite(sp.get("day"));
      if (dayNum !== null) params.day = roundNum(clamp(dayNum, 0, 1825), 1);
    } else if (fv === "flow3d") {
      const d3 = normalizeDepth3d(sp.get("depth3d"));
      if (d3) params.depth3d = d3;
    } else {
      // Full Explorer (#explore)
      const modeRaw = String(sp.get("mode") || "").trim().toLowerCase();
      if (["timeline", "flow3d", "lab"].includes(modeRaw)) {
        params.mode = modeRaw;
        base.exploreMode = modeRaw;
      }
      const scenObj = normalizeScenario(sp.get("scen"));
      if (scenObj) {
        params.scen = scenObj.scen;
        if (scenObj.gpm !== null) params.gpm = scenObj.gpm;
      }
      const gpmNum = parseFinite(sp.get("gpm"));
      if (gpmNum !== null && [0, 150, 400].includes(Math.round(gpmNum))) {
        params.gpm = Math.round(gpmNum);
      }
      const yrNum = parseFinite(sp.get("yr"));
      if (yrNum !== null) {
        params.yr = clamp(Math.round(yrNum), BOUNDS.minYear, BOUNDS.maxYear);
      }
      const contamsRaw = sp.get("contams");
      if (contamsRaw !== null) {
        const s = contamsRaw.trim().toLowerCase();
        if (s === "none" || s === "") {
          params.contams = [];
        } else {
          const list = s
            .split(",")
            .map((x) => x.trim())
            .filter((x) => VALID_PLUME_IDS.includes(x));
          params.contams = Array.from(new Set(list));
        }
      }
      const hzRaw = String(sp.get("hz") || "").trim().toUpperCase();
      if (VALID_HORIZONS.includes(hzRaw)) params.hz = hzRaw;
      const confRaw = String(sp.get("conf") || "").trim().toLowerCase();
      if (confRaw === "holistic" || confRaw === "verified") params.conf = confRaw;
      const styleRaw = String(sp.get("style") || "").trim().toLowerCase();
      if (styleRaw === "multilayer" || styleRaw === "hazard") params.style = styleRaw;

      const d3 = normalizeDepth3d(sp.get("depth3d"));
      if (d3) params.depth3d = d3;

      // Layer & filter toggles
      const geolRaw = sp.get("geol");
      if (geolRaw !== null) {
        const s = geolRaw.trim().toLowerCase();
        if (s === "none" || s === "") {
          params.geol = [];
        } else {
          params.geol = Array.from(
            new Set(
              s
                .split(",")
                .map((x) => x.trim())
                .filter((x) => VALID_GEOL_KEYS.includes(x))
            )
          );
        }
      }
      const geolOp = parseFinite(sp.get("geolOp"));
      if (geolOp !== null) params.geolOp = clamp(Math.round(geolOp), 0, 100);

      for (const [qKey, pKey] of [
        ["wells", "wells"],
        ["wsync", "wsync"],
        ["srcs", "srcs"],
        ["mit", "mit"],
        ["wqp", "wqp"],
        ["imp", "imp"],
        ["usgs", "usgs"],
        ["gw", "gw"],
        ["spr", "spr"],
        ["sep", "sep"],
        ["plume", "plume"],
      ]) {
        const bv = parseBoolFlag(sp.get(qKey));
        if (bv !== null) params[pKey] = bv;
      }

      const wuse = String(sp.get("wuse") || "").trim().toLowerCase();
      if (["all", "domestic", "monitoring", "stock_irrigation", "municipal"].includes(wuse)) {
        params.wuse = wuse;
      }
      const wdepth = String(sp.get("wdepth") || "").trim().toLowerCase();
      if (["all", "shallow", "mid", "deep"].includes(wdepth)) {
        params.wdepth = wdepth;
      }
      const sstat = String(sp.get("sstat") || "").trim().toLowerCase();
      if (["all", "active", "resolved"].includes(sstat)) {
        params.sstat = sstat;
      }
      const wqpp = String(sp.get("wqpp") || "").trim();
      if (wqpp) params.wqpp = wqpp;

      // Explorer Lab plume params
      const lscen = String(sp.get("lscen") || "").trim().toLowerCase();
      if (lscen) params.lscen = lscen;
      const coord = parseCoord(sp.get("lat"), sp.get("lon"));
      if (coord) {
        params.lat = coord.lat;
        params.lon = coord.lon;
      }
      const lcontam = String(sp.get("lcontam") || "").trim().toLowerCase();
      if (VALID_LAB_CONTAMS.includes(lcontam)) params.lcontam = lcontam;
      const lrel = String(sp.get("lrel") || "").trim().toLowerCase();
      if (VALID_LAB_RELEASES.includes(lrel)) params.lrel = lrel;
      const ldepth = parseFinite(sp.get("ldepth"));
      if (ldepth !== null) params.ldepth = clamp(Math.round(ldepth), 4, 500);
      const lqty = String(sp.get("lqty") || "").trim().toLowerCase();
      if (VALID_LAB_QTYS.includes(lqty)) params.lqty = lqty;
      const dayNum = parseFinite(sp.get("day"));
      if (dayNum !== null) params.day = roundNum(clamp(dayNum, 0, 1825), 1);

      // Transect params
      const tx = String(sp.get("tx") || "").trim();
      if (tx) {
        const txObj = { preset: tx };
        if (tx === "custom") {
          const txa = parseLatLonPair(sp.get("txa"));
          const txb = parseLatLonPair(sp.get("txb"));
          if (txa && txb) {
            txObj.lat1 = txa.lat;
            txObj.lon1 = txa.lon;
            txObj.lat2 = txb.lat;
            txObj.lon2 = txb.lon;
          } else {
            txObj.invalid = true;
          }
        }
        const txw = parseFinite(sp.get("txw"));
        if (txw !== null && [250, 500, 1000].includes(Math.round(txw))) txObj.corridorM = Math.round(txw);
        const txve = parseFinite(sp.get("txve"));
        if (txve !== null && [5, 10, 20].includes(Math.round(txve))) txObj.ve = Math.round(txve);
        const txp = parseBoolFlag(sp.get("txp"));
        if (txp !== null) txObj.showPlumes = txp;
        const txx = parseBoolFlag(sp.get("txx"));
        if (txx !== null) txObj.expanded = txx;
        if (!txObj.invalid) {
          params.transect = txObj;
          base.openTransect = true;
        }
      }
    }
  } else if (base.view === "wells3d") {
    const reg = String(sp.get("reg") || "").trim().toLowerCase();
    if (VALID_WELLS3D_REGIONS.includes(reg)) params.reg = reg;
    const ve = parseFinite(sp.get("ve"));
    if (ve !== null && [1, 2, 4, 7, 10].includes(Math.round(ve))) params.ve = Math.round(ve);
    const op = parseFinite(sp.get("op"));
    if (op !== null) params.op = clamp(Math.round(op), 0, 100);
    const wf = String(sp.get("wf") || "").trim().toLowerCase();
    if (VALID_WELLS3D_FILTERS.includes(wf)) params.wf = wf;
    for (const key of ["geol", "wt", "wil"]) {
      const bv = parseBoolFlag(sp.get(key));
      if (bv !== null) params[key] = bv;
    }
    const camRaw = sp.get("cam");
    if (camRaw) {
      const nums = camRaw.split(",").map((s) => parseFinite(s.trim()));
      if (nums.length === 6 && nums.every((n) => n !== null && Math.abs(n) < 1000)) {
        params.cam = nums.map((n) => roundNum(n, 3));
      }
    }
    const wellId = String(sp.get("well") || "").trim();
    if (wellId) params.well = wellId;
  } else if (base.view === "testing") {
    const entityRaw = String(sp.get("entity") || "").trim().toLowerCase();
    const entity = VALID_TESTING_ENTITIES.includes(entityRaw) ? entityRaw : "residential";
    const srcRaw = String(sp.get("src") || "").trim().toLowerCase();
    const src = VALID_TESTING_SOURCES.includes(srcRaw) ? srcRaw : "well";
    const area = String(sp.get("area") || "").trim().toLowerCase();
    const coord = parseCoord(sp.get("lat"), sp.get("lon"));
    const q = String(sp.get("q") || "").trim();

    const testing = {
      entity,
      src,
      area: area || "",
      lat: coord ? coord.lat : null,
      lon: coord ? coord.lon : null,
      q,
    };
    base.testing = testing;
    Object.assign(params, testing);
  } else if (base.view === "streamflow") {
    const qRaw = String(sp.get("q") || "").trim().toUpperCase();
    const qMatch = /^(\d{4})-?Q([1-4])$/.exec(qRaw);
    const q = qMatch ? `${qMatch[1]}-Q${qMatch[2]}` : "";
    const streamRaw = String(sp.get("stream") || "").trim().toLowerCase();
    const stream = /^[a-z0-9_-]{1,48}$/.test(streamRaw) ? streamRaw : "";
    const scaleRaw = String(sp.get("scale") || "").trim().toLowerCase();
    const scale = VALID_STREAMFLOW_SCALES.includes(scaleRaw) ? scaleRaw : "per_stream";
    const modeRaw = String(sp.get("mode") || "").trim().toLowerCase();
    const mode = VALID_STREAMFLOW_MODES.includes(modeRaw) ? modeRaw : "total";

    const streamflow = { q, stream, scale, mode };
    base.streamflow = streamflow;
    Object.assign(params, streamflow);
  } else if (base.view === "wastewater") {
    const ww = {};
    const clsRaw = sp.get("cls");
    if (clsRaw !== null) {
      const s = clsRaw.trim();
      if (s) {
        const list = s
          .split(",")
          .map((x) => x.trim())
          .filter((x) => VALID_WASTEWATER_CLASSES.includes(x));
        if (list.length) ww.cls = Array.from(new Set(list));
      }
    }
    const gapRaw = String(sp.get("gap") || "").trim().toLowerCase();
    ww.gap = VALID_WASTEWATER_GAPS.includes(gapRaw) ? gapRaw : "all";
    const saRaw = String(sp.get("sa") || "").trim().toLowerCase();
    ww.sa = VALID_WASTEWATER_SUBAREAS.includes(saRaw) ? saRaw : "all";
    const ovRaw = sp.get("ov");
    if (ovRaw !== null) {
      const s = ovRaw.trim().toLowerCase();
      if (s === "none" || s === "") {
        ww.ov = [];
      } else {
        ww.ov = Array.from(
          new Set(
            s
              .split(",")
              .map((x) => x.trim())
              .filter((x) => VALID_WASTEWATER_OVERLAYS.includes(x))
          )
        );
      }
    } else {
      ww.ov = ["outside", "nitrate"];
    }
    const bm = normalizeBasemap(sp.get("bm"));
    if (bm) ww.bm = bm;
    const camCenter = parseLatLonPair(sp.get("c"));
    const zoomNum = parseFinite(sp.get("z"));
    if (camCenter) {
      ww.center = camCenter;
      params.center = camCenter;
    }
    if (zoomNum !== null) {
      ww.zoom = roundNum(clamp(zoomNum, BOUNDS.minZoom, BOUNDS.maxZoom), 2);
      params.zoom = ww.zoom;
    }
    const selRaw = String(sp.get("sel") || "").trim();
    if (/^[po]:\d+$/.test(selRaw)) {
      ww.sel = selRaw;
    }
    base.wastewater = ww;
    Object.assign(params, ww);
  } else if (base.view === "testing-targets") {
    const tt = {};
    const catRaw = String(sp.get("cat") || "").trim().toLowerCase();
    tt.cat = VALID_TESTING_TARGET_CATS.includes(catRaw) ? catRaw : "all";
    const ovBool = parseBoolFlag(sp.get("ov"));
    tt.ov = ovBool === null ? true : ovBool;
    const wellsBool = parseBoolFlag(sp.get("wells"));
    tt.wells = wellsBool === null ? false : wellsBool;
    const bm = normalizeBasemap(sp.get("bm"));
    if (bm) tt.bm = bm;
    const camCenter = parseLatLonPair(sp.get("c"));
    const zoomNum = parseFinite(sp.get("z"));
    if (camCenter) {
      tt.center = camCenter;
      params.center = camCenter;
    }
    if (zoomNum !== null) {
      tt.zoom = roundNum(clamp(zoomNum, BOUNDS.minZoom, BOUNDS.maxZoom), 2);
      params.zoom = tt.zoom;
    }
    const selRaw = String(sp.get("sel") || "").trim();
    if (/^(west_bank_pfas|pfas|nitrate|head_flow):UTM1KM_E\d+_N\d+(?:_\d+)?$/.test(selRaw)) {
      tt.sel = selRaw;
    }
    base.testingTargets = tt;
    Object.assign(params, tt);
  } else if (base.view === "data-sources") {
    const dsRaw = String(sp.get("ds") || "").trim();
    const ds = /^[a-z0-9_-]{1,64}$/i.test(dsRaw) ? dsRaw : "";
    const q = String(sp.get("q") || "").trim();
    const dataSources = { ds, q };
    base.dataSources = dataSources;
    Object.assign(params, dataSources);
  }

  return {
    ...base,
    params,
    hasQuery: queryRaw.length > 0,
    hasCamera: Boolean(params.center || params.zoom !== undefined),
  };
}

/**
 * Serialize a normalized app state snapshot into a minimal canonical hash string.
 * Omits all parameters that match their view's default value.
 */
export function serializeUrlState(state = {}) {
  const view = String(state.view || "home").toLowerCase();
  if (view === "home") return "#home";

  if (view === "wiki") {
    const sec = String(state.wikiSection || "").trim().toLowerCase();
    return sec ? `#wiki/${encodeURIComponent(sec)}` : "#wiki";
  }

  if (view === "data-sources") {
    const dsState = state.dataSources || {};
    const dsSp = new URLSearchParams();
    const dsRaw = String(dsState.ds || "").trim();
    if (/^[a-z0-9_-]{1,64}$/i.test(dsRaw)) dsSp.set("ds", dsRaw);
    const qRaw = String(dsState.q || "").trim();
    if (qRaw) dsSp.set("q", qRaw);
    const qs = dsSp.toString();
    return qs ? `#data-sources?${qs}` : "#data-sources";
  }
  if (view === "model-testing") return "#model-testing";

  const sp = new URLSearchParams();

  if (view === "streamflow") {
    const sf = state.streamflow || {};
    const qRaw = String(sf.q || "").trim().toUpperCase();
    const qMatch = /^(\d{4})-?Q([1-4])$/.exec(qRaw);
    if (qMatch) sp.set("q", `${qMatch[1]}-Q${qMatch[2]}`);
    const streamRaw = String(sf.stream || "").trim().toLowerCase();
    if (/^[a-z0-9_-]{1,48}$/.test(streamRaw)) sp.set("stream", streamRaw);
    const scaleRaw = String(sf.scale || "per_stream").trim().toLowerCase();
    if (VALID_STREAMFLOW_SCALES.includes(scaleRaw) && scaleRaw !== "per_stream") {
      sp.set("scale", scaleRaw);
    }
    const modeRaw = String(sf.mode || "total").trim().toLowerCase();
    if (VALID_STREAMFLOW_MODES.includes(modeRaw) && modeRaw !== "total") {
      sp.set("mode", modeRaw);
    }
    const qs = sp.toString();
    return qs ? `#streamflow?${qs}` : "#streamflow";
  }

  if (view === "wastewater") {
    const ww = state.wastewater || {};
    if (Array.isArray(ww.cls) && ww.cls.length > 0) {
      const cleanCls = Array.from(new Set(ww.cls.filter((c) => VALID_WASTEWATER_CLASSES.includes(c))));
      if (cleanCls.length > 0 && cleanCls.length < VALID_WASTEWATER_CLASSES.length) {
        sp.set("cls", cleanCls.join(","));
      }
    }
    if (ww.gap && VALID_WASTEWATER_GAPS.includes(ww.gap) && ww.gap !== "all") {
      sp.set("gap", ww.gap);
    }
    if (ww.sa && VALID_WASTEWATER_SUBAREAS.includes(ww.sa) && ww.sa !== "all") {
      sp.set("sa", ww.sa);
    }
    if (Array.isArray(ww.ov)) {
      const cleanOv = Array.from(new Set(ww.ov.filter((x) => VALID_WASTEWATER_OVERLAYS.includes(x))));
      const isDefaultOv =
        cleanOv.length === 2 && cleanOv.includes("outside") && cleanOv.includes("nitrate");
      if (!isDefaultOv) {
        sp.set("ov", cleanOv.length ? cleanOv.join(",") : "none");
      }
    }
    const bm = normalizeBasemap(ww.bm || state.basemap);
    if (bm && bm !== "light") sp.set("bm", bm);

    const cLat = parseFinite(ww.center?.lat ?? state.center?.lat);
    const cLon = parseFinite(ww.center?.lon ?? state.center?.lon);
    const z = parseFinite(ww.zoom ?? state.zoom);
    const zoomChanged = z !== null && Math.abs(z - DEFAULT_WASTEWATER_CAMERA.z) >= 0.05;
    const centerChanged =
      cLat !== null &&
      cLon !== null &&
      (Math.abs(cLat - DEFAULT_WASTEWATER_CAMERA.lat) >= 0.0002 ||
        Math.abs(cLon - DEFAULT_WASTEWATER_CAMERA.lon) >= 0.0002);
    if (centerChanged || (zoomChanged && cLat !== null && cLon !== null)) {
      sp.set("c", `${cLat.toFixed(4)},${cLon.toFixed(4)}`);
    }
    if (zoomChanged) {
      sp.set("z", fmtTrim(clamp(z, BOUNDS.minZoom, BOUNDS.maxZoom), 2));
    }
    if (typeof ww.sel === "string" && /^[po]:\d+$/.test(ww.sel)) {
      sp.set("sel", ww.sel);
    }
    const qs = sp.toString();
    return qs ? `#wastewater?${qs}` : "#wastewater";
  }

  if (view === "testing-targets") {
    const tt = state.testingTargets || {};
    const catRaw = String(tt.cat || "all").trim().toLowerCase();
    if (VALID_TESTING_TARGET_CATS.includes(catRaw) && catRaw !== "all") {
      sp.set("cat", catRaw);
    }
    if (tt.ov === false) sp.set("ov", "0");
    if (tt.wells === true) sp.set("wells", "1");
    const bm = normalizeBasemap(tt.bm || state.basemap);
    if (bm && bm !== "light") sp.set("bm", bm);

    const cLat = parseFinite(tt.center?.lat ?? state.center?.lat);
    const cLon = parseFinite(tt.center?.lon ?? state.center?.lon);
    const z = parseFinite(tt.zoom ?? state.zoom);
    const zoomChanged = z !== null && Math.abs(z - DEFAULT_TESTING_TARGETS_CAMERA.z) >= 0.05;
    const centerChanged =
      cLat !== null &&
      cLon !== null &&
      (Math.abs(cLat - DEFAULT_TESTING_TARGETS_CAMERA.lat) >= 0.0002 ||
        Math.abs(cLon - DEFAULT_TESTING_TARGETS_CAMERA.lon) >= 0.0002);
    if (centerChanged || (zoomChanged && cLat !== null && cLon !== null)) {
      sp.set("c", `${cLat.toFixed(4)},${cLon.toFixed(4)}`);
    }
    if (zoomChanged) {
      sp.set("z", fmtTrim(clamp(z, BOUNDS.minZoom, BOUNDS.maxZoom), 2));
    }
    if (
      typeof tt.sel === "string" &&
      /^(west_bank_pfas|pfas|nitrate|head_flow):UTM1KM_E\d+_N\d+(?:_\d+)?$/.test(tt.sel)
    ) {
      sp.set("sel", tt.sel);
    }
    const qs = sp.toString();
    return qs ? `#testing-targets?${qs}` : "#testing-targets";
  }

  if (view === "testing") {
    const t = state.testing || {};
    const entity = String(t.entity || "residential").trim().toLowerCase();
    if (VALID_TESTING_ENTITIES.includes(entity) && entity !== "residential") {
      sp.set("entity", entity);
    }
    const src = String(t.src || "well").trim().toLowerCase();
    if (VALID_TESTING_SOURCES.includes(src) && src !== "well") {
      sp.set("src", src);
    }
    const area = String(t.area || "").trim().toLowerCase();
    if (area) sp.set("area", area);
    const lat = parseFinite(t.lat);
    const lon = parseFinite(t.lon);
    if (
      lat !== null &&
      lon !== null &&
      lat >= BOUNDS.minLat &&
      lat <= BOUNDS.maxLat &&
      lon >= BOUNDS.minLon &&
      lon <= BOUNDS.maxLon
    ) {
      sp.set("lat", lat.toFixed(5));
      sp.set("lon", lon.toFixed(5));
    }
    const q = String(t.q || "").trim();
    if (q) sp.set("q", q);
    const qs = sp.toString();
    return qs ? `#well-testing?${qs}` : "#well-testing";
  }

  if (view === "wells3d") {
    const w3 = state.wells3d || {};
    if (w3.reg && VALID_WELLS3D_REGIONS.includes(w3.reg) && w3.reg !== "wilson_fall_creek") {
      sp.set("reg", w3.reg);
    }
    if (w3.ve !== undefined && [1, 2, 4, 7, 10].includes(Number(w3.ve)) && Number(w3.ve) !== 4) {
      sp.set("ve", String(Math.round(Number(w3.ve))));
    }
    if (w3.op !== undefined && Number.isFinite(Number(w3.op)) && Math.round(Number(w3.op)) !== 58) {
      sp.set("op", String(clamp(Math.round(Number(w3.op)), 0, 100)));
    }
    if (w3.wf && VALID_WELLS3D_FILTERS.includes(w3.wf) && w3.wf !== "all") {
      sp.set("wf", w3.wf);
    }
    if (w3.geol === false) sp.set("geol", "0");
    if (w3.wt === false) sp.set("wt", "0");
    if (w3.wil === false) sp.set("wil", "0");
    if (Array.isArray(w3.cam) && w3.cam.length === 6 && w3.cam.every((n) => Number.isFinite(Number(n)))) {
      sp.set("cam", w3.cam.map((n) => fmtTrim(Number(n), 3)).join(","));
    }
    if (w3.well) sp.set("well", String(w3.well).trim());
    const qs = sp.toString();
    return qs ? `#wells-3d?${qs}` : "#wells-3d";
  }

  // Explore / Story / Tool map views
  const fv = state.focusView && FOCUS_HASH_BY_KEY[state.focusView] ? state.focusView : null;
  const routeHash = fv ? FOCUS_HASH_BY_KEY[fv] : "#explore";
  const defCam = DEFAULT_VIEW_CAMERAS[fv || "explore"] || DEFAULT_VIEW_CAMERAS.explore;

  if (fv && STORY_STEP_COUNTS[fv]) {
    const step = clamp(Math.round(Number(state.step) || 1), 1, STORY_STEP_COUNTS[fv]);
    if (step !== 1) sp.set("step", String(step));
  } else if (fv === "capture") {
    const cap = state.capture || {};
    const lat = parseFinite(cap.lat);
    const lon = parseFinite(cap.lon);
    const preset = String(cap.preset || "").trim().toLowerCase();
    const matched = lat !== null && lon !== null ? matchCapturePreset(lat, lon) : null;
    if (preset && CAPTURE_PRESET_COORDS[preset] && (matched === preset || lat === null)) {
      if (preset !== "wilson") sp.set("preset", preset);
    } else if (lat !== null && lon !== null) {
      sp.set("lat", lat.toFixed(5));
      sp.set("lon", lon.toFixed(5));
    }
    const depth = normalizeCaptureDepth(cap.depth);
    if (depth && depth !== "mid") sp.set("depth", depth);
  } else if (fv === "lab") {
    const lab = state.lab || {};
    const lat = parseFinite(lab.lat);
    const lon = parseFinite(lab.lon);
    if (
      lat !== null &&
      lon !== null &&
      (Math.abs(lat - LAB_DEFAULT_COORDS.lat) >= 1e-4 || Math.abs(lon - LAB_DEFAULT_COORDS.lon) >= 1e-4)
    ) {
      sp.set("lat", lat.toFixed(5));
      sp.set("lon", lon.toFixed(5));
    }
    if (lab.contam && VALID_LAB_CONTAMS.includes(lab.contam) && lab.contam !== "nitrate") {
      sp.set("contam", lab.contam);
    }
    if (lab.qty && VALID_LAB_QTYS.includes(lab.qty) && lab.qty !== "medium") {
      sp.set("qty", lab.qty);
    }
    const step = clamp(Math.round(Number(lab.step) || 1), 1, 5);
    if (step !== 1) sp.set("step", String(step));
  } else if (fv === "flow3d") {
    if (state.depth3d && state.depth3d !== "all3") {
      sp.set("depth3d", state.depth3d);
    }
  } else {
    // Full Explorer (#explore)
    const ex = state.explore || {};
    const mode = ["timeline", "flow3d", "lab"].includes(ex.mode) ? ex.mode : "timeline";
    if (mode !== "timeline") sp.set("mode", mode);

    const scen = ex.scen || "historical";
    if (scen !== "historical") sp.set("scen", scen);
    if (scen === "dewatering" && [0, 150, 400].includes(Number(ex.gpm))) {
      sp.set("gpm", String(Number(ex.gpm)));
    }
    const defYr = scen === "baseline_2036" || scen === "mitigated_2036" ? 2036 : 2026;
    const yr = parseFinite(ex.yr);
    if (yr !== null && Math.round(yr) !== defYr) {
      sp.set("yr", String(clamp(Math.round(yr), BOUNDS.minYear, BOUNDS.maxYear)));
    }
    if (Array.isArray(ex.contams)) {
      const cleanC = ex.contams.filter((c) => VALID_PLUME_IDS.includes(c));
      const sameDefault =
        cleanC.length === DEFAULT_EXPLORE_CONTAMS.length &&
        DEFAULT_EXPLORE_CONTAMS.every((c) => cleanC.includes(c));
      if (!sameDefault) {
        sp.set("contams", cleanC.length ? cleanC.join(",") : "none");
      }
    }
    if (ex.hz && VALID_HORIZONS.includes(ex.hz) && ex.hz !== "WS") sp.set("hz", ex.hz);
    if (ex.conf && (ex.conf === "verified" || ex.conf === "holistic") && ex.conf !== "holistic") {
      sp.set("conf", ex.conf);
    }
    if (ex.style && (ex.style === "hazard" || ex.style === "multilayer") && ex.style !== "multilayer") {
      sp.set("style", ex.style);
    }
    if (mode === "flow3d" && ex.depth3d && ex.depth3d !== "all3") {
      sp.set("depth3d", ex.depth3d);
    } else if (mode === "lab" && ex.depth3d && ex.depth3d !== "mid") {
      sp.set("depth3d", ex.depth3d);
    }

    // Layer & filter toggles (only non-default)
    if (Array.isArray(ex.geol) && ex.geol.length > 0) {
      const cleanG = ex.geol.filter((g) => VALID_GEOL_KEYS.includes(g));
      if (cleanG.length) sp.set("geol", cleanG.join(","));
    }
    if (ex.geolOp !== undefined && Math.round(Number(ex.geolOp)) !== 55) {
      sp.set("geolOp", String(clamp(Math.round(Number(ex.geolOp)), 0, 100)));
    }
    if (ex.wells === false) sp.set("wells", "0");
    if (ex.wsync === false) sp.set("wsync", "0");
    if (ex.wuse && ex.wuse !== "all") sp.set("wuse", ex.wuse);
    if (ex.wdepth && ex.wdepth !== "all") sp.set("wdepth", ex.wdepth);
    if (ex.srcs === false) sp.set("srcs", "0");
    if (ex.mit === true) sp.set("mit", "1");
    if (ex.sstat && ex.sstat !== "all") sp.set("sstat", ex.sstat);
    if (ex.wqp === false) sp.set("wqp", "0");
    if (ex.wqpp && ex.wqpp !== "all") sp.set("wqpp", ex.wqpp);
    if (ex.imp === false) sp.set("imp", "0");
    if (ex.usgs === false) sp.set("usgs", "0");
    if (ex.gw === false) sp.set("gw", "0");
    if (ex.spr === true) sp.set("spr", "1");
    if (ex.sep === true) sp.set("sep", "1");

    // Explorer Lab plume state
    const ep = ex.labPlume;
    if (ep && (mode === "lab" || ep.enabled)) {
      if (mode !== "lab" && ep.enabled) sp.set("plume", "1");
      if (mode === "lab" && !ep.enabled) sp.set("plume", "0");
      if (ep.enabled) {
        if (ep.scenarioId && ep.scenarioId !== "wilson_septic") sp.set("lscen", ep.scenarioId);
        if (
          Number.isFinite(ep.lat) &&
          Number.isFinite(ep.lon) &&
          (ep.scenarioId === "custom" ||
            Math.abs(ep.lat - LAB_DEFAULT_COORDS.lat) >= 1e-4 ||
            Math.abs(ep.lon - LAB_DEFAULT_COORDS.lon) >= 1e-4)
        ) {
          sp.set("lat", ep.lat.toFixed(5));
          sp.set("lon", ep.lon.toFixed(5));
        }
        if (ep.contaminantId && ep.contaminantId !== "nitrate") sp.set("lcontam", ep.contaminantId);
        if (ep.releaseLevel && ep.releaseLevel !== "surface_4ft") sp.set("lrel", ep.releaseLevel);
        if (ep.releaseLevel === "deep_custom" && Number.isFinite(ep.customDepthFt)) {
          sp.set("ldepth", String(clamp(Math.round(ep.customDepthFt), 4, 500)));
        }
        if (ep.sourceQuantity && ep.sourceQuantity !== "medium") sp.set("lqty", ep.sourceQuantity);
        if (Number.isFinite(ep.timeDays) && Math.round(ep.timeDays) !== 365) {
          sp.set("day", fmtTrim(clamp(ep.timeDays, 0, 1825), 1));
        }
      }
    }

    // Open Transect state
    const tx = ex.transect;
    if (tx && tx.open) {
      if (tx.preset && tx.preset !== "custom") {
        sp.set("tx", tx.preset);
      } else if (
        Number.isFinite(tx.lat1) &&
        Number.isFinite(tx.lon1) &&
        Number.isFinite(tx.lat2) &&
        Number.isFinite(tx.lon2)
      ) {
        sp.set("tx", "custom");
        sp.set("txa", `${tx.lat1.toFixed(5)},${tx.lon1.toFixed(5)}`);
        sp.set("txb", `${tx.lat2.toFixed(5)},${tx.lon2.toFixed(5)}`);
      }
      if (sp.has("tx")) {
        if (tx.corridorM && Number(tx.corridorM) !== 500) sp.set("txw", String(Math.round(Number(tx.corridorM))));
        if (tx.ve && Number(tx.ve) !== 10) sp.set("txve", String(Math.round(Number(tx.ve))));
        if (tx.showPlumes === false) sp.set("txp", "0");
        if (tx.expanded === true) sp.set("txx", "1");
      }
    }
  }

  // Shared map camera, basemap & selection params
  const bm = normalizeBasemap(state.basemap);
  if (bm && bm !== "light") sp.set("bm", bm);

  const cLat = parseFinite(state.center?.lat);
  const cLon = parseFinite(state.center?.lon);
  const z = parseFinite(state.zoom);
  const zoomChanged = z !== null && Math.abs(z - defCam.z) >= 0.05;
  const centerChanged =
    cLat !== null &&
    cLon !== null &&
    (Math.abs(cLat - defCam.lat) >= 0.0002 || Math.abs(cLon - defCam.lon) >= 0.0002);
  if (centerChanged || (zoomChanged && cLat !== null && cLon !== null)) {
    sp.set("c", `${cLat.toFixed(4)},${cLon.toFixed(4)}`);
  }
  if (zoomChanged) {
    sp.set("z", fmtTrim(clamp(z, BOUNDS.minZoom, BOUNDS.maxZoom), 2));
  }

  const selStr = serializeSelection(state.sel);
  if (selStr) sp.set("sel", selStr);

  const qs = sp.toString();
  return qs ? `${routeHash}?${qs}` : routeHash;
}

/**
 * Construct a full shareable URL preserving origin, pathname (subpaths like
 * /teton_water_model/ or /water/), and search params while replacing the hash.
 */
export function buildShareUrl(baseHref, hashStr) {
  const cleanHash = String(hashStr || "#home").startsWith("#")
    ? String(hashStr || "#home")
    : `#${hashStr}`;
  const u = new URL(String(baseHref || "http://localhost/"));
  u.hash = cleanHash;
  return u.href;
}
