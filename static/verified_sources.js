// Verified Contamination Sources Layer for Leaflet (Cached geometric SVG divIcons)
// Renders WYDEQ / EPA / County verified point sources with distinct geometric shapes by category,
// strict temporal lifecycle (appear when opened, hide when mitigated unless toggled), and legacy plume support.

import { esc, fetchJson } from "./shared.js";

export const SOURCE_CATEGORIES = Object.freeze({
  pfas: Object.freeze({
    id: "pfas",
    label: "PFAS / AFFF Site",
    shortLabel: "PFAS",
    color: "#2b5c8f",
    stroke: "#ffffff",
    radius: 6.4,
    weight: 1.8,
    defaultContaminants: ["pfas"],
  }),
  lust_open: Object.freeze({
    id: "lust_open",
    label: "Active LUST (Open Release)",
    shortLabel: "LUST Open",
    color: "#8c2d52",
    stroke: "#ffffff",
    radius: 5.8,
    weight: 1.6,
    defaultContaminants: ["benzene"],
  }),
  lust_resolved: Object.freeze({
    id: "lust_resolved",
    label: "Resolved LUST (NFA / Closed)",
    shortLabel: "LUST Closed",
    color: "#a8778a",
    stroke: "#ffffff",
    radius: 4.3,
    weight: 1.1,
    dashArray: "2 2",
    defaultContaminants: ["benzene"],
  }),
  ust: Object.freeze({
    id: "ust",
    label: "Underground Storage Tank (UST)",
    shortLabel: "UST",
    color: "#7a5e52",
    stroke: "#ffffff",
    radius: 4.1,
    weight: 1.1,
    defaultContaminants: ["benzene"],
  }),
  uic: Object.freeze({
    id: "uic",
    label: "Class V Injection Well (UIC)",
    shortLabel: "UIC",
    color: "#b8821c",
    stroke: "#ffffff",
    radius: 5.0,
    weight: 1.3,
    defaultContaminants: ["nitrate", "ammonia", "ecoli"],
  }),
  vrp: Object.freeze({
    id: "vrp",
    label: "WYDEQ Remediation / VRP",
    shortLabel: "VRP",
    color: "#6b3f73",
    stroke: "#ffffff",
    radius: 5.8,
    weight: 1.6,
    defaultContaminants: ["benzene", "pfas", "nitrate"],
  }),
  wypdes: Object.freeze({
    id: "wypdes",
    label: "WYPDES Permitted Discharge",
    shortLabel: "WYPDES",
    color: "#1d7a74",
    stroke: "#ffffff",
    radius: 5.2,
    weight: 1.4,
    defaultContaminants: ["nitrate", "ammonia", "ecoli"],
  }),
  golf: Object.freeze({
    id: "golf",
    label: "Golf Course / Turf Facility",
    shortLabel: "Golf",
    color: "#4a7342",
    stroke: "#ffffff",
    radius: 5.4,
    weight: 1.4,
    defaultContaminants: ["nitrate", "pesticides"],
  }),
  wwtp: Object.freeze({
    id: "wwtp",
    label: "Wastewater Treatment / Lagoon",
    shortLabel: "WWTP",
    color: "#a84a28",
    stroke: "#ffffff",
    radius: 6.0,
    weight: 1.6,
    defaultContaminants: ["nitrate", "ammonia", "ecoli"],
  }),
  ecoli_event: Object.freeze({
    id: "ecoli_event",
    label: "E. coli / Boil Advisory Event",
    shortLabel: "E. coli Event",
    color: "#8c2d52",
    stroke: "#ffffff",
    radius: 6.2,
    weight: 1.8,
    defaultContaminants: ["ecoli"],
  }),
});

function extractYear(raw) {
  if (raw === null || raw === undefined || raw === "") return null;
  if (typeof raw === "number" && Number.isFinite(raw)) {
    const y = Math.floor(raw);
    return y >= 1800 && y <= 2100 ? y : null;
  }
  const m = String(raw).match(/\b(1[89]\d{2}|20\d{2})\b/);
  return m ? Number(m[1]) : null;
}

function isResolvedStatusRaw(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (!s) return false;
  return (
    s === "resolved" ||
    s === "closed" ||
    s === "terminated" ||
    s === "nfa" ||
    s === "no further action" ||
    s === "remediated" ||
    s === "inactive" ||
    s.includes("closed") ||
    s.includes("resolved") ||
    s.includes("terminated") ||
    s.includes("remediated") ||
    s.includes("no further action") ||
    s.includes("nfa")
  );
}

function extractResolvedYear(props) {
  if (!props || typeof props !== "object") return null;
  const direct =
    extractYear(props.resolved_year) ??
    extractYear(props.resolved_year_frac) ??
    extractYear(props.date_resolved) ??
    extractYear(props.closed_year) ??
    extractYear(props.date_closed) ??
    extractYear(props.closure_date);
  if (direct !== null) return direct;

  if (props.end_year !== null && props.end_year !== undefined && props.end_year !== "") {
    const endYr = extractYear(props.end_year);
    if (endYr !== null && (endYr < 2036 || isResolvedStatusRaw(props.status))) {
      return endYr;
    }
  }
  return null;
}

function normalizeCategory(props) {
  const raw = String(
    props.category || props.source_category || props.type || props.source_type || ""
  )
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, "_");
  const srcType = String(props.source_type || "")
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, "_");

  if (
    raw === "ecoli_event" ||
    raw.includes("ecoli") ||
    raw.includes("boil_advisory") ||
    srcType.includes("ecoli") ||
    srcType.includes("boil_advisory")
  ) {
    return "ecoli_event";
  }
  if (raw in SOURCE_CATEGORIES) return raw;
  if (raw.includes("pfas") || raw.includes("afff") || raw.includes("airport")) return "pfas";
  if (raw.includes("lust") || raw.includes("leaking")) {
    const resolved =
      raw.includes("resolved") ||
      raw.includes("closed") ||
      raw.includes("nfa") ||
      isResolvedStatusRaw(props.status) ||
      extractResolvedYear(props) !== null;
    return resolved ? "lust_resolved" : "lust_open";
  }
  if (raw === "ust" || raw.includes("storage_tank")) return "ust";
  if (raw.includes("uic") || raw.includes("injection")) return "uic";
  if (raw.includes("vrp") || raw.includes("voluntary_remediation") || raw.includes("brownfield")) return "vrp";
  if (raw.includes("wypdes") || raw.includes("npdes") || raw.includes("discharge")) return "wypdes";
  if (raw.includes("golf") || raw.includes("turf")) return "golf";
  if (raw.includes("wwtp") || raw.includes("wastewater") || raw.includes("sewer") || raw.includes("lagoon")) {
    return "wwtp";
  }
  return "uic";
}

export function buildSourceMarkerSvg(category, variant = "active") {
  const catDef = SOURCE_CATEGORIES[category] || SOURCE_CATEGORIES.uic;
  const isMitigated = variant === "mitigated";
  const isDim = variant === "dim";
  const isLegacy = variant === "legacy" || variant === "legacy-emph";
  const isEmph = variant === "active-emph" || variant === "legacy-emph";

  const color = isMitigated && (category === "lust_open" || category === "lust_resolved")
    ? "#a8778a"
    : catDef.color;
  const stroke = catDef.stroke || "#ffffff";
  const fillOpacity = isMitigated ? "0.45" : isDim ? "0.34" : "0.94";
  const strokeOpacity = isMitigated ? "0.82" : isDim ? "0.52" : "0.98";
  const dashAttr = isMitigated ? ' stroke-dasharray="2.4 1.8"' : "";

  if (category === "pfas" && isLegacy) {
    const size = 20;
    const starPts =
      "12,4.2 13.94,9.33 19.42,9.59 15.14,13.02 16.58,18.31 12,15.3 7.42,18.31 8.86,13.02 4.58,9.59 10.06,9.33";
    const svg =
      `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" style="display:block;overflow:visible;pointer-events:auto;">` +
      `<circle cx="12" cy="12" r="10.8" fill="none" stroke="#4a6b53" stroke-width="1.5" stroke-dasharray="3.2 2" stroke-opacity="0.9"/>` +
      `<circle cx="12" cy="12" r="8.6" fill="none" stroke="#9e6b24" stroke-width="1.4" stroke-opacity="0.92"/>` +
      `<polygon points="${starPts}" fill="${color}" fill-opacity="0.96" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round"/>` +
      `</svg>`;
    return { svg, size };
  }

  const size = category === "ust" ? 14 : 16;
  const emphRing = isEmph && !isMitigated && !isDim
    ? `<circle cx="10" cy="10" r="9.2" fill="none" stroke="${color}" stroke-width="1.25" stroke-opacity="0.48"/>`
    : "";

  let shape = "";
  switch (category) {
    case "golf":
      shape =
        `<path d="M6.4 3.2 V16.8" stroke="${stroke}" stroke-width="3.2" stroke-linecap="round" stroke-opacity="${strokeOpacity}"/>` +
        `<path d="M6.4 3.4 V16.6" stroke="#2c4527" stroke-width="1.5" stroke-linecap="round" stroke-opacity="${strokeOpacity}"/>` +
        `<polygon points="6.8,3.6 16.6,7.4 6.8,11.2" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.4" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "lust_open":
    case "lust_resolved":
      shape =
        `<polygon points="10,2.4 17.6,10 10,17.6 2.4,10" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "ust":
      shape =
        `<polygon points="10,3.0 17.0,10 10,17.0 3.0,10" fill="none" stroke="${stroke}" stroke-width="3.6" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"/>` +
        `<polygon points="10,3.0 17.0,10 10,17.0 3.0,10" fill="#f7f6f2" fill-opacity="${isMitigated ? "0.4" : "0.86"}" stroke="${color}" stroke-width="2.1" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "uic":
      shape =
        `<polygon points="10,2.4 16.6,6.2 16.6,13.8 10,17.6 3.4,13.8 3.4,6.2" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "wwtp":
      shape =
        `<rect x="3.4" y="3.4" width="13.2" height="13.2" rx="1.6" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.6" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "pfas": {
      const starPts =
        "10,2.2 11.94,7.33 17.42,7.59 13.14,11.02 14.58,16.31 10,13.3 5.42,16.31 6.86,11.02 2.58,7.59 8.06,7.33";
      shape =
        `<polygon points="${starPts}" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    }
    case "vrp":
      shape =
        `<polygon points="10,2.4 17.6,16.4 2.4,16.4" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "wypdes":
      shape =
        `<polygon points="2.4,3.6 17.6,3.6 10,17.6" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
    case "ecoli_event":
      shape =
        `<circle cx="10" cy="10" r="7.2" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.7" stroke-opacity="${strokeOpacity}"${dashAttr}/>` +
        `<path d="M10 5.9 V14.1 M5.9 10 H14.1" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" stroke-opacity="${strokeOpacity}"/>`;
      break;
    default:
      shape =
        `<circle cx="10" cy="10" r="6.4" fill="${color}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="1.5" stroke-opacity="${strokeOpacity}"${dashAttr}/>`;
      break;
  }

  const svg =
    `<svg width="${size}" height="${size}" viewBox="0 0 20 20" aria-hidden="true" style="display:block;overflow:visible;pointer-events:auto;">` +
    emphRing +
    shape +
    `</svg>`;
  return { svg, size };
}

const ICON_CACHE = new Map();

function getCachedSourceIcon(category, variant) {
  const key = `${category}|${variant}`;
  let icon = ICON_CACHE.get(key);
  if (icon) return icon;
  const { svg, size } = buildSourceMarkerSvg(category, variant);
  icon = L.divIcon({
    className: "verified-source-pin-icon",
    html: svg,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
  ICON_CACHE.set(key, icon);
  return icon;
}

function detectGeothermal(props, category) {
  if (props.is_geothermal === true || props.geothermal === true) return true;
  if (props.is_geothermal === false || props.geothermal === false) return false;
  if (category !== "uic") return false;
  const hay = [
    props.subtype,
    props.uic_type,
    props.uic_class,
    props.well_type,
    props.facility_type,
    props.description,
    props.name,
    props.site_name,
  ]
    .filter(Boolean)
    .join(" ");
  return /geothermal|heat\s*pump|ground[\s-]*source|closed[\s-]*loop\s*heat/i.test(hay);
}

function extractContaminants(props, category) {
  const raw = props.contaminants ?? props.contaminant_ids ?? props.contaminant;
  const list = [];
  if (Array.isArray(raw)) {
    for (const item of raw) {
      const k = String(item || "").trim().toLowerCase();
      if (k) list.push(k);
    }
  } else if (typeof raw === "string" && raw.trim()) {
    for (const part of raw.split(/[;,|/]+/)) {
      const k = part.trim().toLowerCase();
      if (k) list.push(k);
    }
  }
  if (list.length) return list;
  const def = SOURCE_CATEGORIES[category];
  return def ? def.defaultContaminants.slice() : [];
}

function markHandled(e) {
  if (e && e.originalEvent) {
    e.originalEvent._waterMapHandled = true;
  }
  if (typeof L !== "undefined" && L.DomEvent) {
    L.DomEvent.stopPropagation(e);
  }
}

export function createVerifiedSourcesLayer({
  map = null,
  pane = "verifiedSourcesPane",
  paneZIndex = 475,
  url = "data/verified_sources.geojson",
  onSelectSource = null,
  onCountsChange = null,
  interceptClick = null,
} = {}) {
  let attachedMap = null;
  let layerGroup = null;
  let loadPromise = null;
  let rawGeojson = null;
  let normalizedFeatures = [];

  const filter = {
    visible: true,
    status: "all", // "all" | "active" | "resolved"
    confidence: "holistic", // "holistic" | "verified"
    hideGeothermal: true,
    year: 2026,
    activeContaminants: null, // Set<string> | null
    categories: null, // Set<string> | null (optional explicit category whitelist)
    hideMitigated: true, // true = hide resolved/mitigated sites at/after resolvedYear; false = show muted dashed
    linkPinsToContaminantFilter: false, // false = show all active developments regardless of plume checkboxes
    filterByContaminant: false, // false = do not hide non-matching; true = hide non-matching
  };

  let lastCounts = {
    total: 0,
    visible: 0,
    active: 0,
    resolved: 0,
    mitigatedHidden: 0,
    notYetOpened: 0,
    geothermalHidden: 0,
    estimatedHidden: 0,
    byCategory: {},
  };

  function ensurePaneAndGroup(targetMap) {
    if (!targetMap || typeof L === "undefined") return;
    let paneEl = targetMap.getPane(pane);
    if (!paneEl) {
      paneEl = targetMap.createPane(pane);
    }
    paneEl.style.zIndex = String(paneZIndex);
    if (!layerGroup) {
      layerGroup = L.layerGroup();
    }
  }

  function normalizeFeatures(geojson) {
    const feats = Array.isArray(geojson?.features) ? geojson.features : [];
    const out = [];
    for (let i = 0; i < feats.length; i++) {
      const f = feats[i];
      const coords = f?.geometry?.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const lon = Number(coords[0]);
      const lat = Number(coords[1]);
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;

      const props = f.properties || {};
      const baseCategory = normalizeCategory(props);
      const isGeothermal = detectGeothermal(props, baseCategory);
      const resolvedYear = extractResolvedYear(props);
      const startYear = extractYear(
        props.start_year ??
          props.opened_year ??
          props.date_discovered ??
          props.release_year ??
          props.year_opened ??
          props.year_start
      );
      const legacyPlumeActive =
        props.legacy_plume_active !== undefined
          ? Boolean(props.legacy_plume_active)
          : props.id === "jac_afff_pfas";
      const baseResolved =
        baseCategory === "lust_resolved" ||
        isResolvedStatusRaw(props.status) ||
        resolvedYear !== null;
      const contaminants = extractContaminants(props, baseCategory);
      const trackVal = String(props.track || props.confidence || "").trim().toLowerCase();
      const isEstimated = trackVal === "estimated";

      out.push({
        feature: f,
        props,
        latlng: [lat, lon],
        baseCategory,
        isGeothermal,
        isEstimated,
        resolvedYear,
        startYear,
        legacyPlumeActive,
        baseResolved,
        contaminants,
        marker: null,
        inGroup: false,
        iconKey: "",
        tipText: "",
        currentEval: null,
      });
    }
    return out;
  }

  function evaluateRecordAtYear(rec, yr) {
    const notYetOpened = rec.startYear !== null && yr < rec.startYear;
    if (notYetOpened) {
      return {
        notYetOpened: true,
        isResolvedAtYear: false,
        isMitigated: false,
        effectiveResolved: false,
        isLegacyPlume: false,
        effectiveCategory: rec.baseCategory,
        statusLabel: `Opened ${rec.startYear}`,
        statusNote: `Opened ${rec.startYear}`,
      };
    }

    let isResolvedAtYear = false;
    let isLegacyPlume = false;
    let effectiveCategory = rec.baseCategory;
    let statusLabel = "";

    const resolvedDateStr = rec.props.date_resolved ? String(rec.props.date_resolved).trim() : "";

    if (rec.resolvedYear !== null) {
      if (yr >= rec.resolvedYear) {
        if (rec.legacyPlumeActive) {
          isLegacyPlume = true;
          isResolvedAtYear = false;
          statusLabel = "Legacy Plume — AFFF Halted Oct 2023";
        } else {
          isResolvedAtYear = true;
          if (effectiveCategory === "lust_open") effectiveCategory = "lust_resolved";
          statusLabel = resolvedDateStr ? `Mitigated ${resolvedDateStr}` : `Mitigated ${rec.resolvedYear}`;
        }
      } else {
        isResolvedAtYear = false;
        if (effectiveCategory === "lust_resolved") effectiveCategory = "lust_open";
        statusLabel = `Active in ${yr} (mitigated ${rec.resolvedYear})`;
      }
    } else if (rec.baseResolved) {
      if (rec.legacyPlumeActive) {
        isLegacyPlume = true;
        isResolvedAtYear = false;
        statusLabel = "Legacy Plume — AFFF Halted Oct 2023";
      } else {
        isResolvedAtYear = true;
        statusLabel = resolvedDateStr ? `Mitigated ${resolvedDateStr}` : "Resolved / Closed";
      }
    } else {
      isResolvedAtYear = false;
      statusLabel = String(rec.props.status || "Active").trim();
    }

    return {
      notYetOpened: false,
      isResolvedAtYear,
      isMitigated: isResolvedAtYear,
      effectiveResolved: isResolvedAtYear,
      isLegacyPlume,
      effectiveCategory,
      statusLabel,
      statusNote: statusLabel,
    };
  }

const CATEGORY_Z_OFFSET = Object.freeze({
  pfas: 600,
  ecoli_event: 520,
  lust_open: 440,
  wwtp: 400,
  vrp: 360,
  wypdes: 260,
  golf: 220,
  uic: 180,
  lust_resolved: 60,
  ust: 0,
});

function computeSourceZOffset(rec, evalState) {
  const cat = evalState?.effectiveCategory || rec.baseCategory;
  let z = CATEGORY_Z_OFFSET[cat] ?? 100;
  if (evalState?.isLegacyPlume) z += 120;
  if (evalState?.isResolvedAtYear) z -= 80;
  if (rec.isEstimated) z -= 80;
  return z;
}

  function ensureRecordMarker(rec, icon, tipText, zIndexOffset = 0) {
    if (!rec.marker) {
      const marker = L.marker(rec.latlng, {
        pane,
        icon,
        riseOnHover: true,
        zIndexOffset,
      });
      marker.bindTooltip(tipText, {
        direction: "top",
        offset: [0, -9],
      });
      marker.on("click", (e) => {
        if (typeof interceptClick === "function" && interceptClick(e)) {
          return;
        }
        markHandled(e);
        if (typeof onSelectSource === "function") {
          const ev = rec.currentEval || evaluateRecordAtYear(rec, Number(filter.year) || 2026);
          const catDef = SOURCE_CATEGORIES[ev.effectiveCategory] || SOURCE_CATEGORIES.uic;
          onSelectSource(
            {
              ...rec.props,
              _category: ev.effectiveCategory,
              _categoryLabel: catDef.label,
              _color: catDef.color,
              _resolved: ev.isResolvedAtYear,
              _isMitigated: ev.isMitigated,
              _isLegacyPlume: ev.isLegacyPlume,
              _resolvedYear: rec.resolvedYear,
              _startYear: rec.startYear,
              _statusNote: ev.statusLabel,
              _isGeothermal: rec.isGeothermal,
              _contaminants: rec.contaminants,
            },
            rec.latlng,
            rec.feature
          );
        }
      });
      rec.marker = marker;
      rec.tipText = tipText;
    } else if (rec.tipText !== tipText) {
      rec.marker.setTooltipContent(tipText);
      rec.tipText = tipText;
    }
    return rec.marker;
  }

  function render() {
    const counts = {
      total: normalizedFeatures.length,
      visible: 0,
      active: 0,
      resolved: 0,
      mitigatedHidden: 0,
      notYetOpened: 0,
      geothermalHidden: 0,
      estimatedHidden: 0,
      byCategory: {},
    };

    if (!layerGroup || !attachedMap) {
      lastCounts = counts;
      if (typeof onCountsChange === "function") onCountsChange(counts);
      return;
    }

    if (!filter.visible) {
      if (attachedMap.hasLayer(layerGroup)) {
        attachedMap.removeLayer(layerGroup);
      }
      lastCounts = counts;
      if (typeof onCountsChange === "function") onCountsChange(counts);
      return;
    }

    if (!attachedMap.hasLayer(layerGroup)) {
      layerGroup.addTo(attachedMap);
    }

    const yr = Number(filter.year) || 2026;
    const activeContamSet = filter.activeContaminants;
    const catWhitelist = filter.categories;

    for (let i = 0; i < normalizedFeatures.length; i++) {
      const rec = normalizedFeatures[i];
      let shouldShow = true;
      let evalState = null;

      if (filter.hideGeothermal && rec.isGeothermal) {
        counts.geothermalHidden++;
        shouldShow = false;
      } else if (filter.confidence === "verified" && rec.isEstimated) {
        counts.estimatedHidden++;
        shouldShow = false;
      } else {
        evalState = evaluateRecordAtYear(rec, yr);
        rec.currentEval = evalState;

        if (evalState.notYetOpened) {
          counts.notYetOpened++;
          shouldShow = false;
        } else {
          if (evalState.isResolvedAtYear) counts.resolved++;
          else counts.active++;

          if (filter.status === "active" && evalState.isResolvedAtYear) {
            counts.mitigatedHidden++;
            shouldShow = false;
          } else if (filter.status === "resolved" && !evalState.isResolvedAtYear) {
            shouldShow = false;
          } else if (filter.hideMitigated && filter.status !== "resolved" && evalState.isResolvedAtYear) {
            counts.mitigatedHidden++;
            shouldShow = false;
          } else if (catWhitelist && catWhitelist.size > 0 && !catWhitelist.has(evalState.effectiveCategory)) {
            shouldShow = false;
          }
        }
      }

      let matchesContam = false;
      if (shouldShow && activeContamSet && activeContamSet.size > 0 && rec.contaminants.length > 0) {
        matchesContam = rec.contaminants.some((c) => activeContamSet.has(c));
        if (filter.filterByContaminant && !matchesContam) {
          shouldShow = false;
        }
      }

      if (!shouldShow) {
        if (rec.inGroup && rec.marker) {
          layerGroup.removeLayer(rec.marker);
          rec.inGroup = false;
        }
        continue;
      }

      const effectiveCategory = evalState.effectiveCategory;
      const catDef = SOURCE_CATEGORIES[effectiveCategory] || SOURCE_CATEGORIES.uic;
      counts.visible++;
      counts.byCategory[effectiveCategory] = (counts.byCategory[effectiveCategory] || 0) + 1;

      const hasActiveContamFilter = Boolean(activeContamSet && activeContamSet.size > 0);
      let variant = "active";
      if (evalState.isLegacyPlume) {
        variant = hasActiveContamFilter && matchesContam ? "legacy-emph" : "legacy";
      } else if (evalState.isResolvedAtYear) {
        variant = "mitigated";
      } else if (filter.linkPinsToContaminantFilter && hasActiveContamFilter && !matchesContam) {
        variant = "dim";
      } else if (hasActiveContamFilter && matchesContam) {
        variant = "active-emph";
      }

      const iconKey = `${effectiveCategory}|${variant}`;
      const icon = getCachedSourceIcon(effectiveCategory, variant);

      const p = rec.props;
      const title = p.name || p.site_name || p.facility_name || p.title || p.id || catDef.label;
      const agency = p.agency || p.source_agency || p.registry || "";
      const tipParts = [title, catDef.shortLabel];
      if (evalState.statusLabel) tipParts.push(evalState.statusLabel);
      if (agency) tipParts.push(agency);
      const tipText = esc(tipParts.join(" · "));

      const zOff = computeSourceZOffset(rec, evalState);
      const marker = ensureRecordMarker(rec, icon, tipText, zOff);
      if (rec.zIndexOffset !== zOff) {
        marker.setZIndexOffset(zOff);
        rec.zIndexOffset = zOff;
      }
      if (rec.iconKey !== iconKey) {
        marker.setIcon(icon);
        rec.iconKey = iconKey;
      }
      if (!rec.inGroup) {
        layerGroup.addLayer(marker);
        rec.inGroup = true;
      }
    }

    lastCounts = counts;
    if (typeof onCountsChange === "function") onCountsChange(counts);
  }

  function attachToMap(leafletMap) {
    if (!leafletMap) return;
    if (attachedMap === leafletMap) return;
    detachFromMap();
    attachedMap = leafletMap;
    ensurePaneAndGroup(leafletMap);
    render();
  }

  function detachFromMap() {
    if (attachedMap && layerGroup && attachedMap.hasLayer(layerGroup)) {
      attachedMap.removeLayer(layerGroup);
    }
    attachedMap = null;
  }

  async function load() {
    if (rawGeojson) return rawGeojson;
    if (loadPromise) return loadPromise;
    loadPromise = fetchJson(url)
      .then((geojson) => {
        setData(geojson);
        return geojson;
      })
      .catch((err) => {
        loadPromise = null;
        throw err;
      });
    return loadPromise;
  }

  function setData(geojson) {
    if (layerGroup) layerGroup.clearLayers();
    rawGeojson = geojson || { type: "FeatureCollection", features: [] };
    normalizedFeatures = normalizeFeatures(rawGeojson);
    render();
  }

  function setFilter(patch = {}) {
    if (!patch || typeof patch !== "object") return getFilter();
    if (patch.visible !== undefined) filter.visible = Boolean(patch.visible);
    if (patch.status !== undefined) {
      const s = String(patch.status).toLowerCase();
      filter.status = s === "active" || s === "resolved" ? s : "all";
    }
    if (patch.confidence !== undefined) {
      const c = String(patch.confidence).trim().toLowerCase();
      filter.confidence = c === "verified" || c === "verified_only" ? "verified" : "holistic";
    }
    if (patch.hideGeothermal !== undefined) filter.hideGeothermal = Boolean(patch.hideGeothermal);
    if (patch.year !== undefined) filter.year = Number(patch.year) || 2026;
    if (patch.hideMitigated !== undefined) {
      filter.hideMitigated = Boolean(patch.hideMitigated);
    } else if (patch.hideResolvedAfterYear !== undefined) {
      filter.hideMitigated = Boolean(patch.hideResolvedAfterYear);
    }
    if (patch.linkPinsToContaminantFilter !== undefined) {
      filter.linkPinsToContaminantFilter = Boolean(patch.linkPinsToContaminantFilter);
    }
    if (patch.filterByContaminant !== undefined) {
      filter.filterByContaminant = Boolean(patch.filterByContaminant);
    }
    if (patch.activeContaminants !== undefined) {
      if (patch.activeContaminants === null) {
        filter.activeContaminants = null;
      } else if (patch.activeContaminants instanceof Set) {
        filter.activeContaminants = new Set(Array.from(patch.activeContaminants, (s) => String(s).toLowerCase()));
      } else if (Array.isArray(patch.activeContaminants)) {
        filter.activeContaminants = new Set(patch.activeContaminants.map((s) => String(s).toLowerCase()));
      }
    }
    if (patch.categories !== undefined) {
      if (patch.categories === null) {
        filter.categories = null;
      } else if (patch.categories instanceof Set || Array.isArray(patch.categories)) {
        filter.categories = new Set(Array.from(patch.categories, (s) => String(s).toLowerCase()));
      }
    }
    render();
    return getFilter();
  }

  function getFilter() {
    return {
      visible: filter.visible,
      status: filter.status,
      confidence: filter.confidence,
      hideGeothermal: filter.hideGeothermal,
      year: filter.year,
      activeContaminants: filter.activeContaminants ? Array.from(filter.activeContaminants) : null,
      categories: filter.categories ? Array.from(filter.categories) : null,
      hideMitigated: filter.hideMitigated,
      hideResolvedAfterYear: filter.hideMitigated,
      linkPinsToContaminantFilter: filter.linkPinsToContaminantFilter,
      filterByContaminant: filter.filterByContaminant,
    };
  }

  function getCounts() {
    return {
      ...lastCounts,
      byCategory: { ...lastCounts.byCategory },
    };
  }

  function getFeatures() {
    return normalizedFeatures.map((r) => r.feature);
  }

  function getCategories() {
    return SOURCE_CATEGORIES;
  }

  function destroy() {
    if (layerGroup) layerGroup.clearLayers();
    detachFromMap();
    layerGroup = null;
    normalizedFeatures = [];
    rawGeojson = null;
  }

  if (map) {
    attachToMap(map);
  }

  return {
    load,
    setData,
    attachToMap,
    detachFromMap,
    setFilter,
    getFilter,
    getCounts,
    getFeatures,
    getCategories,
    destroy,
  };
}
