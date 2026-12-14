// Pure zero-DOM eligibility, spatial screening, and road-index logic for #well-testing.
// Imports only static data from ./well_testing_data.js so it can be unit-tested directly in Node.

import {
  ENTITY_TYPES,
  HOBACK_NITRATE_ANCHOR,
  JAC_CORRIDOR_POLY,
  KNOWN_TETON_AREAS,
  TESTING_OPTIONS,
  WATER_SOURCES,
} from "./well_testing_data.js";

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const EARTH_RADIUS_M = 6371008.8;

const VALID_ENTITY_IDS = new Set(ENTITY_TYPES.map((e) => e.id));
const VALID_SOURCE_IDS = new Set(WATER_SOURCES.map((s) => s.id));

// Wyoming / Idaho state line longitude near Teton County / Alta / Driggs
const WY_ID_STATE_LINE_LON = -111.0467;

export function haversineMeters(lat1, lon1, lat2, lon2) {
  const a1 = Number(lat1);
  const o1 = Number(lon1);
  const a2 = Number(lat2);
  const o2 = Number(lon2);
  if (![a1, o1, a2, o2].every(Number.isFinite)) return Infinity;
  const dLat = (a2 - a1) * DEG_TO_RAD;
  const dLon = (o2 - o1) * DEG_TO_RAD;
  const sinLat = Math.sin(dLat / 2);
  const sinLon = Math.sin(dLon / 2);
  const h =
    sinLat * sinLat +
    Math.cos(a1 * DEG_TO_RAD) * Math.cos(a2 * DEG_TO_RAD) * sinLon * sinLon;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)));
}

export function pointInPolygon(lon, lat, ring) {
  const x = Number(lon);
  const y = Number(lat);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Array.isArray(ring) || ring.length < 3) {
    return false;
  }
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = Number(ring[i][0]);
    const yi = Number(ring[i][1]);
    const xj = Number(ring[j][0]);
    const yj = Number(ring[j][1]);
    const intersect =
      yi > y !== yj > y &&
      x < ((xj - xi) * (y - yi)) / (yj - yi || 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function bearingDeg(lat1, lon1, lat2, lon2) {
  const phi1 = Number(lat1) * DEG_TO_RAD;
  const phi2 = Number(lat2) * DEG_TO_RAD;
  const dLam = (Number(lon2) - Number(lon1)) * DEG_TO_RAD;
  if (![phi1, phi2, dLam].every(Number.isFinite)) return 0;
  const y = Math.sin(dLam) * Math.cos(phi2);
  const x =
    Math.cos(phi1) * Math.sin(phi2) -
    Math.sin(phi1) * Math.cos(phi2) * Math.cos(dLam);
  return ((Math.atan2(y, x) * RAD_TO_DEG) + 360) % 360;
}

function distancePointToSegmentMeters(lat, lon, lonA, latA, lonB, latB) {
  const mPerDegLat = 111132.0;
  const mPerDegLon = 111320.0 * Math.cos(lat * DEG_TO_RAD);
  const ax = (lonA - lon) * mPerDegLon;
  const ay = (latA - lat) * mPerDegLat;
  const bx = (lonB - lon) * mPerDegLon;
  const by = (latB - lat) * mPerDegLat;
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 <= 1e-9) return Math.hypot(ax, ay);
  const t = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / len2));
  const px = ax + t * dx;
  const py = ay + t * dy;
  return Math.hypot(px, py);
}

export function distancePointToPolygonMeters(lat, lon, ring) {
  if (!Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon)) || !Array.isArray(ring) || ring.length < 3) {
    return Infinity;
  }
  if (pointInPolygon(lon, lat, ring)) return 0;
  let minD = Infinity;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % ring.length];
    const d = distancePointToSegmentMeters(lat, lon, a[0], a[1], b[0], b[1]);
    if (d < minD) minD = d;
  }
  return minD;
}

/**
 * Classify a geographic coordinate into local water-testing jurisdictions:
 * - "teton_county_wy" (includes Jackson Hole, Wilson, Hoback, Moose, Kelly, Moran, and Alta, WY)
 * - "teton_valley_id" (Driggs, Victor, Tetonia — Teton County, Idaho west of WY/ID state line)
 * - "out_of_county_wy" (Alpine / Star Valley, Bondurant / Sublette County, Dubois / Fremont County, rest of WY)
 * - "outside_region"
 */
export function classifyJurisdiction(lat, lon) {
  const la = Number(lat);
  const lo = Number(lon);
  if (!Number.isFinite(la) || !Number.isFinite(lo)) return null;

  // Teton County, ID (west of WY/ID state line -111.0467)
  if (lo < WY_ID_STATE_LINE_LON && lo >= -111.45 && la >= 43.40 && la <= 44.15) {
    return {
      code: "teton_valley_id",
      label: "Teton Valley, ID (Teton County, ID)",
      state: "ID",
      county: "Teton County, ID",
      inTetonCountyWy: false,
      inTetonValleyId: true,
      inWyoming: false,
    };
  }

  // Teton County, WY (east of WY/ID state line, north of Lincoln/Sublette border ~43.235, west of Continental Divide ~-110.05)
  // Note: Bondurant / Hoback Rim in Sublette County sits south of ~43.27 east of -110.55.
  const inTetonWyMain =
    lo >= WY_ID_STATE_LINE_LON &&
    lo <= -110.05 &&
    la >= 43.23 &&
    la <= 44.50 &&
    !(la < 43.27 && lo > -110.55);

  if (inTetonWyMain) {
    const isAlta = lo < -110.90 && la >= 43.65;
    return {
      code: "teton_county_wy",
      label: isAlta ? "Alta, WY (Teton County, WY — West Slope)" : "Teton County, WY",
      state: "WY",
      county: "Teton County, WY",
      inTetonCountyWy: true,
      inTetonValleyId: false,
      inWyoming: true,
      isWestSlopeAlta: isAlta,
    };
  }

  // Elsewhere in Wyoming (e.g., Alpine / Lincoln County, Bondurant / Sublette County, Dubois / Fremont County)
  if (lo >= WY_ID_STATE_LINE_LON && lo <= -104.05 && la >= 41.0 && la <= 45.0) {
    let countyNote = "Wyoming (outside Teton County)";
    if (la < 43.23 && lo < -110.65) {
      countyNote = "Lincoln County, WY (Alpine / Star Valley)";
    } else if (la < 43.27 && lo >= -110.65) {
      countyNote = "Sublette County, WY (Bondurant / Hoback Rim)";
    }
    return {
      code: "out_of_county_wy",
      label: countyNote,
      state: "WY",
      county: countyNote,
      inTetonCountyWy: false,
      inTetonValleyId: false,
      inWyoming: true,
    };
  }

  return {
    code: "outside_region",
    label: "Outside Teton County / Teton Valley",
    state: "",
    county: "",
    inTetonCountyWy: false,
    inTetonValleyId: false,
    inWyoming: false,
  };
}

/**
 * Evaluate PFAS screening zone, preserving the honest distinction between:
 * 1) Observed Jackson Hole Airport (JAC) East-Bank Eligibility Corridor
 * 2) Near-corridor buffer (<= 1.5 km)
 * 3) Modeled plume edge (noting unconfirmed cross-river screening uncertainty per docs/pfas_high_core_falsification.md)
 */
export function evaluatePfasZone(lat, lon, { modeledPfasPpt = null } = {}) {
  const la = Number(lat);
  const lo = Number(lon);
  const modPpt = Number.isFinite(Number(modeledPfasPpt)) ? Number(modeledPfasPpt) : null;

  if (!Number.isFinite(la) || !Number.isFinite(lo)) {
    return {
      zone: "none",
      distanceToCorridorM: null,
      modeledPfasPpt: modPpt,
      crossRiverSpeculative: false,
      label: "Set location to screen",
      detail: "Pick an area or click the map to check JAC PFAS corridor overlap.",
    };
  }

  const distM = distancePointToPolygonMeters(la, lo, JAC_CORRIDOR_POLY);

  if (distM === 0) {
    return {
      zone: "inside_corridor",
      distanceToCorridorM: 0,
      modeledPfasPpt: modPpt,
      crossRiverSpeculative: false,
      label: "Inside JAC East-Bank PFAS Corridor",
      detail:
        modPpt !== null && modPpt >= 1
          ? `Inside observed JAC East-Bank PFAS eligibility corridor (modeled screening ~${modPpt.toFixed(1)} ppt). Confirm exact parcel eligibility with JAC.`
          : "Inside observed Jackson Hole Airport East-Bank PFAS eligibility corridor. Confirm exact parcel eligibility directly with JAC.",
    };
  }

  if (distM <= 1500) {
    return {
      zone: "near_corridor",
      distanceToCorridorM: Math.round(distM),
      modeledPfasPpt: modPpt,
      crossRiverSpeculative: false,
      label: `Near JAC PFAS Corridor (${(distM / 1000).toFixed(2)} km)`,
      detail:
        modPpt !== null && modPpt >= 1
          ? `Within ${(distM / 1000).toFixed(2)} km of JAC's East-Bank corridor boundary (modeled ~${modPpt.toFixed(1)} ppt). Confirm parcel status with JAC and WDEQ PFAS MAP.`
          : `Within ${(distM / 1000).toFixed(2)} km of JAC's East-Bank corridor boundary. Confirm parcel eligibility with JAC or WDEQ PFAS MAP.`,
    };
  }

  if (modPpt !== null && modPpt >= 2.0) {
    const crossRiverSpeculative = lo < -110.788 || la < 43.548;
    return {
      zone: "modeled_plume_edge",
      distanceToCorridorM: Math.round(distM),
      modeledPfasPpt: modPpt,
      crossRiverSpeculative,
      label: crossRiverSpeculative
        ? `Modeled Cross-River PFAS Estimate (~${modPpt.toFixed(1)} ppt — Unconfirmed)`
        : `Modeled PFAS Screening Edge (~${modPpt.toFixed(1)} ppt)`,
      detail: crossRiverSpeculative
        ? "Outside JAC's observed East-Bank corridor. Prototype model shows cross-river migration, which is unconfirmed by field sampling and sensitive to Snake River capture assumptions."
        : "Outside JAC's observed East-Bank corridor, with low-level modeled screening values. Confirm eligibility with WDEQ PFAS MAP or consider independent EPA 533/537.1 testing.",
    };
  }

  return {
    zone: "none",
    distanceToCorridorM: Math.round(distM),
    modeledPfasPpt: modPpt,
    crossRiverSpeculative: false,
    label: "Outside JAC PFAS Corridor",
    detail: "No JAC airport PFAS corridor overlap at this point.",
  };
}

/**
 * Evaluate Nitrate screening zone (Hoback Junction CSM core/buffer + modeled elevated nitrate).
 */
export function evaluateNitrateZone(lat, lon, { modeledNitrateMgL = null } = {}) {
  const la = Number(lat);
  const lo = Number(lon);
  const modN = Number.isFinite(Number(modeledNitrateMgL)) ? Number(modeledNitrateMgL) : null;

  if (!Number.isFinite(la) || !Number.isFinite(lo)) {
    return {
      zone: "background",
      distanceToHobackM: null,
      modeledNitrateMgL: modN,
      label: "Set location to screen",
      detail: "Pick an area or click the map to screen Hoback and septic nitrate corridors.",
    };
  }

  const distM = haversineMeters(la, lo, HOBACK_NITRATE_ANCHOR.lat, HOBACK_NITRATE_ANCHOR.lon);

  if (distM <= HOBACK_NITRATE_ANCHOR.coreKm * 1000) {
    return {
      zone: "hoback_core",
      distanceToHobackM: Math.round(distM),
      modeledNitrateMgL: modN,
      label: "Hoback Junction Nitrate Priority Zone",
      detail:
        modN !== null && modN >= 1
          ? `Inside Hoback Junction high-nitrate alluvial terrace (modeled ~${modN.toFixed(1)} mg/L NO3-N; EPA MCL 10 mg/L). Test nitrate — bacteria-only kits miss it.`
          : "Inside Hoback Junction high-nitrate alluvial terrace (documented exceedances >10 mg/L EPA MCL). Ensure your test includes nitrate.",
    };
  }

  if (distM <= HOBACK_NITRATE_ANCHOR.bufferKm * 1000) {
    return {
      zone: "hoback_buffer",
      distanceToHobackM: Math.round(distM),
      modeledNitrateMgL: modN,
      label: `Near Hoback Nitrate Zone (${(distM / 1000).toFixed(1)} km)`,
      detail: "Within 4 km of Hoback Junction nitrate hotspot. Include nitrate in any private well test.",
    };
  }

  if (modN !== null && modN >= 2.0) {
    return {
      zone: "modeled_elevated",
      distanceToHobackM: Math.round(distM),
      modeledNitrateMgL: modN,
      label: `Modeled Elevated Nitrate (~${modN.toFixed(1)} mg/L)`,
      detail: `Model screens ~${modN.toFixed(1)} mg/L NO3-N (>=2 mg/L advisory screening level; EPA MCL 10 mg/L). Include nitrate in your test panel.`,
    };
  }

  return {
    zone: "background",
    distanceToHobackM: Math.round(distM),
    modeledNitrateMgL: modN,
    label: "Background Nitrate Screening",
    detail:
      modN !== null && modN > 0.1
        ? `Modeled ~${modN.toFixed(1)} mg/L NO3-N (below 2 mg/L advisory). Still recommend annual bacteria + nitrate check for private wells.`
        : "No mapped nitrate hotspot here; still test private wells routinely for nitrate and bacteria.",
  };
}

function isOpenLustOrVrp(props) {
  if (!props || typeof props !== "object") return false;
  const cat = String(props.category || props.source_type || "").toLowerCase();
  const status = String(props.status || "").toLowerCase();
  if (cat === "lust_open") return true;
  if (cat === "vrp") {
    return status.includes("open") || status.includes("active");
  }
  return false;
}

function isResolvedLustOrVrp(props) {
  if (!props || typeof props !== "object") return false;
  const cat = String(props.category || props.source_type || "").toLowerCase();
  const status = String(props.status || "").toLowerCase();
  if (cat === "lust_resolved") return true;
  if (cat === "vrp") {
    return status.includes("closed") || status.includes("resolved");
  }
  return false;
}

/**
 * Evaluate proximity to WDEQ Storage Tank (LUST) and Voluntary Remediation (VRP) sites.
 */
export function evaluateLustVrpProximity(
  lat,
  lon,
  verifiedFeatures = [],
  { modeledBenzenePpb = null } = {}
) {
  const la = Number(lat);
  const lo = Number(lon);
  const modBz = Number.isFinite(Number(modeledBenzenePpb)) ? Number(modeledBenzenePpb) : null;

  if (!Number.isFinite(la) || !Number.isFinite(lo)) {
    return {
      zone: "none",
      nearestActive: null,
      nearestResolved: null,
      modeledBenzenePpb: modBz,
      label: "Set location to screen",
      detail: "Pick an area or click the map to check proximity to open WDEQ fuel/solvent sites.",
    };
  }

  let nearestActive = null;
  let nearestResolved = null;

  for (const feat of verifiedFeatures || []) {
    const geom = feat?.geometry;
    const props = feat?.properties;
    if (!geom || geom.type !== "Point" || !Array.isArray(geom.coordinates) || geom.coordinates.length < 2) {
      continue;
    }
    const fLon = Number(geom.coordinates[0]);
    const fLat = Number(geom.coordinates[1]);
    if (!Number.isFinite(fLat) || !Number.isFinite(fLon)) continue;

    const active = isOpenLustOrVrp(props);
    const resolved = !active && isResolvedLustOrVrp(props);
    if (!active && !resolved) continue;

    const d = haversineMeters(la, lo, fLat, fLon);
    const rec = {
      id: props.alt_id || props.id || "",
      name: props.name || props.id || "WDEQ Site",
      category: props.category || "",
      status: props.status || "",
      distanceM: Math.round(d),
    };

    if (active) {
      if (!nearestActive || d < nearestActive.distanceM) nearestActive = rec;
    } else if (resolved) {
      if (!nearestResolved || d < nearestResolved.distanceM) nearestResolved = rec;
    }
  }

  if ((nearestActive && nearestActive.distanceM <= 500) || (modBz !== null && modBz >= 1.0)) {
    const siteTxt = nearestActive
      ? `${nearestActive.name} (${nearestActive.distanceM} m)`
      : `modeled benzene ~${modBz.toFixed(1)} ppb`;
    return {
      zone: "near_active_500m",
      nearestActive,
      nearestResolved,
      modeledBenzenePpb: modBz,
      label: `Within 500 m of Open WDEQ Site`,
      detail: `Close to open WDEQ site: ${siteTxt}. Ask WDEQ Storage Tank / VRP about off-site receptor sampling or test EPA 524.2 VOCs.`,
    };
  }

  if ((nearestActive && nearestActive.distanceM <= 1200) || (modBz !== null && modBz >= 0.5)) {
    const siteTxt = nearestActive
      ? `${nearestActive.name} (${nearestActive.distanceM} m)`
      : `modeled benzene ~${modBz.toFixed(1)} ppb`;
    return {
      zone: "near_active_1200m",
      nearestActive,
      nearestResolved,
      modeledBenzenePpb: modBz,
      label: `Within 1.2 km of Open WDEQ Site`,
      detail: `Nearby open WDEQ site: ${siteTxt}. Check plume direction with WDEQ or consider EPA 524.2 VOC testing if downgradient.`,
    };
  }

  if (nearestResolved && nearestResolved.distanceM <= 300) {
    return {
      zone: "near_resolved_300m",
      nearestActive,
      nearestResolved,
      modeledBenzenePpb: modBz,
      label: `Within 300 m of Closed WDEQ Site`,
      detail: `Near resolved/closed site ${nearestResolved.name} (${nearestResolved.distanceM} m). Public closure records are on file with WDEQ; private VOC testing is optional if concerned.`,
    };
  }

  return {
    zone: "none",
    nearestActive,
    nearestResolved,
    modeledBenzenePpb: modBz,
    label: "No Adjacent Open LUST / VRP",
    detail: nearestActive
      ? `Nearest open WDEQ LUST/VRP site is ${nearestActive.name} (${(nearestActive.distanceM / 1000).toFixed(1)} km away).`
      : "No open WDEQ fuel or remediation site within 1.2 km.",
  };
}

function titleCaseRoad(str) {
  return String(str || "")
    .trim()
    .replace(/\s+/g, " ")
    .replace(/(^|[\s\-\/])([a-z])/g, (_, sep, ch) => sep + ch.toUpperCase());
}

/**
 * Build a strictly PII-free road/corridor centroid index from wells.geojson.
 * Reads ONLY geometry coordinates and properties.address, strips all street/house numbers,
 * and aggregates wells into road-level centroids. Never touches owner or permit fields.
 */
export function buildWellRoadIndex(wellsGeojson) {
  const features = Array.isArray(wellsGeojson?.features) ? wellsGeojson.features : [];
  const groups = new Map();

  for (const feat of features) {
    const geom = feat?.geometry;
    const rawAddr = feat?.properties?.address;
    if (
      !rawAddr ||
      typeof rawAddr !== "string" ||
      !geom ||
      geom.type !== "Point" ||
      !Array.isArray(geom.coordinates) ||
      geom.coordinates.length < 2
    ) {
      continue;
    }
    const lon = Number(geom.coordinates[0]);
    const lat = Number(geom.coordinates[1]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;

    // Split "3655 S Trl Dr, Jackson" -> road part + optional town part
    const parts = rawAddr.split(",").map((s) => s.trim()).filter(Boolean);
    if (!parts.length) continue;

    let roadRaw = parts[0]
      .replace(/^near\s+/i, "")
      .replace(/^\d+[a-z]?(?:\s*-\s*\d+[a-z]?)?\s+/i, "")
      .replace(/\s+/g, " ")
      .trim();

    if (!roadRaw || roadRaw.length < 3 || /^\d+$/.test(roadRaw)) continue;

    const townRaw = parts.length > 1 ? titleCaseRoad(parts[parts.length - 1]) : "";
    const roadClean = titleCaseRoad(roadRaw);
    const key = `${roadClean.toLowerCase()}|${townRaw.toLowerCase()}`;

    let acc = groups.get(key);
    if (!acc) {
      acc = {
        road: roadClean,
        town: townRaw,
        sumLat: 0,
        sumLon: 0,
        count: 0,
      };
      groups.set(key, acc);
    }
    acc.sumLat += lat;
    acc.sumLon += lon;
    acc.count += 1;
  }

  const out = [];
  for (const [key, acc] of groups.entries()) {
    const label = acc.town ? `${acc.road}, ${acc.town}` : acc.road;
    out.push({
      id: `road:${key}`,
      label,
      road: acc.road,
      town: acc.town,
      lat: Number((acc.sumLat / acc.count).toFixed(5)),
      lon: Number((acc.sumLon / acc.count).toFixed(5)),
      count: acc.count,
      kind: "road",
    });
  }

  out.sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
  return out;
}

/**
 * Search curated Teton areas and PII-free WSEO road corridors.
 */
export function searchLocalPlaces(query, roadIndex = [], limit = 12) {
  const q = String(query || "").trim().toLowerCase();
  const tokens = q.split(/\s+/).filter(Boolean);

  if (!tokens.length) {
    return KNOWN_TETON_AREAS.slice(0, limit).map((a) => ({
      id: a.id,
      areaId: a.id,
      label: a.label,
      sublabel: a.region,
      lat: a.lat,
      lon: a.lon,
      kind: "area",
    }));
  }

  const matches = [];

  for (const area of KNOWN_TETON_AREAS) {
    const hay = `${area.label} ${area.region} ${area.id.replace(/_/g, " ")}`.toLowerCase();
    if (tokens.every((t) => hay.includes(t))) {
      const starts = area.label.toLowerCase().startsWith(q) ? 0 : 1;
      matches.push({
        id: area.id,
        areaId: area.id,
        label: area.label,
        sublabel: area.region,
        lat: area.lat,
        lon: area.lon,
        kind: "area",
        _score: starts * 10 - (area.quickPick ? 5 : 0),
      });
    }
  }

  for (const rd of roadIndex || []) {
    const hay = `${rd.label} ${rd.road} ${rd.town}`.toLowerCase();
    if (tokens.every((t) => hay.includes(t))) {
      const starts = rd.road.toLowerCase().startsWith(q) ? 0 : 1;
      matches.push({
        id: rd.id,
        areaId: "",
        label: rd.label,
        sublabel: `Road corridor (${rd.count} ${rd.count === 1 ? "well" : "wells"} indexed)`,
        lat: rd.lat,
        lon: rd.lon,
        kind: "road",
        _score: 20 + starts * 10 - Math.min(8, Math.log2(rd.count + 1)),
      });
    }
  }

  matches.sort((a, b) => a._score - b._score || a.label.localeCompare(b.label));
  return matches.slice(0, limit).map(({ _score, ...rest }) => rest);
}

const TIER_BASE_RANK = Object.freeze({
  free: 0,
  likely_free: 1,
  subsidized: 2,
  check: 3,
  standard: 4,
  not_eligible: 9,
});

/**
 * Deterministic well & tap water testing eligibility and cost evaluator.
 * Evaluates all 12 TESTING_OPTIONS for the user's entityType, waterSource, location, and spatialSignals.
 */
export function evaluateWellTestingOptions({
  entityType = "residential",
  waterSource = "well",
  location = null,
  spatialSignals = null,
} = {}) {
  const entity = VALID_ENTITY_IDS.has(entityType) ? entityType : "residential";
  const src = VALID_SOURCE_IDS.has(waterSource) ? waterSource : "well";

  const hasCoords =
    location &&
    Number.isFinite(Number(location.lat)) &&
    Number.isFinite(Number(location.lon));
  const lat = hasCoords ? Number(location.lat) : null;
  const lon = hasCoords ? Number(location.lon) : null;

  const jurisdiction = hasCoords ? classifyJurisdiction(lat, lon) : null;

  // Determine effective residency / state flags when location is unset vs set
  const inTetonCountyWy = jurisdiction
    ? jurisdiction.inTetonCountyWy
    : entity !== "nonresident_idaho";
  const inTetonValleyId = jurisdiction
    ? jurisdiction.inTetonValleyId
    : entity === "nonresident_idaho";
  const inWyoming = jurisdiction
    ? jurisdiction.inWyoming
    : entity !== "nonresident_idaho";
  const isAltaWy = Boolean(jurisdiction?.isWestSlopeAlta);

  // Spatial signals (either precomputed or computed from coordinates + raw metrics)
  const pfasZone =
    spatialSignals?.pfasZone ||
    evaluatePfasZone(lat, lon, {
      modeledPfasPpt: spatialSignals?.modeledPfasPpt ?? null,
    });
  const nitrateZone =
    spatialSignals?.nitrateZone ||
    evaluateNitrateZone(lat, lon, {
      modeledNitrateMgL: spatialSignals?.modeledNitrateMgL ?? null,
    });
  const lustZone =
    spatialSignals?.lustZone ||
    evaluateLustVrpProximity(lat, lon, spatialSignals?.verifiedFeatures || [], {
      modeledBenzenePpb: spatialSignals?.modeledBenzenePpb ?? null,
    });

  const isElevatedNitrate =
    nitrateZone.zone === "hoback_core" ||
    nitrateZone.zone === "hoback_buffer" ||
    nitrateZone.zone === "modeled_elevated";
  const isPfasHot =
    pfasZone.zone === "inside_corridor" ||
    pfasZone.zone === "near_corridor" ||
    pfasZone.zone === "modeled_plume_edge";
  const isLustHot =
    lustZone.zone === "near_active_500m" ||
    lustZone.zone === "near_active_1200m";

  const evaluated = TESTING_OPTIONS.map((opt) => {
    let tier = "standard";
    let statusLabel = "Standard Fee";
    let costLabel = opt.baseCostLabel;
    let why = "";
    let warning = "";
    let boost = 0; // lower sorts earlier within same tier

    switch (opt.id) {
      case "powjh_free_voucher": {
        if (src === "tap") {
          tier = "not_eligible";
          statusLabel = "Private Wells Only";
          costLabel = "Not applicable (tap hookup)";
          why = "POWJH free well-testing vouchers are designated for private residential wells rather than municipal tap hookups.";
        } else if (!inTetonCountyWy) {
          tier = "not_eligible";
          statusLabel = "Teton County, WY Only";
          costLabel = "Not eligible (outside county)";
          why = "POWJH EPA Environmental Education vouchers cover Teton County, WY private wells only.";
        } else if (entity === "residential") {
          tier = "likely_free";
          statusLabel = "Likely Free — Confirm Window";
          costLabel = "$0 (free TCD kit voucher)";
          why = isElevatedNitrate
            ? "Teton County residential well in a priority nitrate area — contact POWJH to check active EPA grant vouchers covering the $50 TCD Comprehensive Kit."
            : "Teton County residential wells qualify for POWJH grant-funded vouchers covering the $50 TCD Comprehensive Well Kit when voucher pools are open.";
          boost = isElevatedNitrate ? -2 : 0;
        } else if (entity === "small_business") {
          tier = "check";
          statusLabel = "Confirm With POWJH";
          costLabel = "$0 if eligible / else $50 at TCD";
          why = "POWJH grant vouchers prioritize private residential wells; confirm whether small commercial domestic wells are included in the current round, or purchase the $50 TCD kit directly.";
          boost = 3;
        } else {
          tier = "not_eligible";
          statusLabel = "Not Eligible";
          costLabel = "Not eligible (residential focus)";
          why =
            entity === "pws"
              ? "Public Water Systems cannot use informational vouchers to satisfy EPA Region 8 SDWA compliance monitoring."
              : "POWJH vouchers target private residential wells in Teton County, WY; schools/childcare should use the free WIIN Sec. 2107 lead program.";
        }
        break;
      }

      case "tcd_comprehensive": {
        if (entity === "pws") {
          tier = "check";
          statusLabel = "Screening Only (Not SDWA)";
          costLabel = inTetonCountyWy ? "$50 (screening only)" : "$130 (non-resident)";
          why = "Available for informational baseline checks, but does NOT satisfy EPA Region 8 Public Water System compliance schedules.";
          warning = "TCD kits are informational screening only and do NOT count toward EPA Region 8 Safe Drinking Water Act (SDWA) compliance reporting.";
          boost = 5;
        } else if (inTetonCountyWy) {
          tier = "subsidized";
          statusLabel = src === "well" ? "Subsidized Local Kit" : "Subsidized (Full Panel)";
          costLabel = "$50";
          if (src === "tap") {
            why = "Available to Teton County residents for $50 if you want a full chemistry/nitrate/arsenic baseline, though the $20 TCD Lead & Copper kit is usually the primary check for municipal tap plumbing.";
            boost = 4;
          } else {
            why = isElevatedNitrate
              ? "Best all-around subsidized well kit for Teton County, WY ($50; or $0 with a POWJH voucher) — covers nitrate, bacteria, arsenic, lead, and metals."
              : "Teton County, WY resident rate ($50) covers bacteria, nitrate/nitrite, arsenic, lead, copper, hardness, and major ions.";
            boost = isElevatedNitrate ? -2 : -1;
          }
          if (isAltaWy) {
            why += " Alta, WY is inside Teton County, WY and qualifies for the $50 resident rate.";
          }
        } else {
          tier = "standard";
          statusLabel = "Non-Resident Rate";
          costLabel = "$130 (non-resident)";
          why = "TCD sells Comprehensive Well Test Kits to non-residents (Teton Valley, ID or out-of-county WY) at full unsubsidized cost ($130).";
          boost = 3;
        }
        break;
      }

      case "tcd_lead_copper": {
        if (entity === "pws") {
          tier = "check";
          statusLabel = "Screening Only (Not LCR)";
          costLabel = inTetonCountyWy ? "$20 (screening only)" : "$40 (non-resident)";
          why = "Useful for quick informational plumbing checks, but Public Water Systems must use an EPA Region 8–certified lab for formal Lead and Copper Rule (LCR) compliance.";
          warning = "Does NOT satisfy EPA Region 8 Lead and Copper Rule compliance monitoring.";
          boost = 6;
        } else if (inTetonCountyWy) {
          tier = "subsidized";
          statusLabel = src === "tap" ? "Top Pick for Tap Plumbing" : "Subsidized Plumbing Kit";
          costLabel = "$20";
          why =
            src === "tap"
              ? "Best low-cost test for Town of Jackson or shared municipal tap hookups ($20 Teton County resident rate) — checks first-draw lead and copper from indoor pipes and fixtures."
              : "Optional $20 first-draw plumbing kit for Teton County residents (note: lead and copper are already included in TCD's $50 Comprehensive Well Kit).";
          boost = src === "tap" ? -3 : 3;
        } else {
          tier = "standard";
          statusLabel = "Non-Resident Rate";
          costLabel = "$40 (non-resident)";
          why = "Non-resident lead & copper first-draw plumbing kit available from TCD in Jackson ($40).";
          boost = src === "tap" ? 0 : 5;
        }
        break;
      }

      case "tchd_bacteria": {
        const isCommercialRate = entity === "small_business" || entity === "pws" || entity === "school_childcare";
        if (inTetonCountyWy) {
          tier = isCommercialRate ? "standard" : "subsidized";
          statusLabel = "Local Lab (Bacteria Only)";
          costLabel = isCommercialRate ? "$25 (commercial)" : "$20";
          why =
            entity === "pws"
              ? "State-certified local lab for Total Coliform and E. coli ($25 commercial). Confirm EPA Region 8 RTCR reporting forms and Mon–Tue before 2:00 PM drop-off cutoff."
              : "Fast local Total Coliform & E. coli check at 460 E. Pearl Ave. Drop off samples Mon–Tue 8:00 AM–2:00 PM using TCHD sterile bottles.";
          boost = src === "well" ? 2 : 5;
        } else {
          tier = "standard";
          statusLabel = "Drop-Off in Jackson";
          costLabel = isCommercialRate ? "$25 (commercial)" : "$20";
          why = "Open to regional drop-offs in Jackson Mon–Tue before 2:00 PM using TCHD sterile bottles; Idaho residents can also check Eastern Idaho Public Health or Teton Microbiology.";
          boost = 4;
        }
        if (isElevatedNitrate || isPfasHot) {
          warning =
            "Bacteria ONLY — does NOT test nitrate, PFAS, arsenic, lead, or benzene. " +
            (isElevatedNitrate
              ? "Because this area has elevated nitrate risk, pair with a TCD Comprehensive ($50) or certified nitrate test."
              : "Because this area is near the JAC PFAS corridor, test PFAS separately via JAC or WDEQ.");
        }
        break;
      }

      case "jac_pfas_program": {
        if (src === "tap") {
          tier = "not_eligible";
          statusLabel = "Private Wells Only";
          costLabel = "Not eligible (municipal tap)";
          why = "JAC's Voluntary PFAS Program covers eligible private drinking-water wells downgradient of the airport. Town of Jackson municipal water is tested separately by Town Public Works.";
        } else if (!inTetonCountyWy) {
          tier = "not_eligible";
          statusLabel = "Outside JAC Corridor";
          costLabel = "Not eligible (outside corridor)";
          why = "Applies only to private wells inside the Jackson Hole Airport downgradient PFAS eligibility boundary in Teton County, WY.";
        } else if (pfasZone.zone === "inside_corridor") {
          tier = "likely_free";
          statusLabel = "Likely Free — Confirm Parcel";
          costLabel = "$0 (testing + GAC filtration if >=4 ppt)";
          why = "This location falls inside the observed JAC East-Bank PFAS corridor. Contact the Airport Board PFAS line ((307) 733-7695 / community@jhairport.org) to verify exact parcel eligibility for free testing and whole-house filtration.";
          boost = -4;
        } else if (pfasZone.zone === "near_corridor") {
          tier = "check";
          statusLabel = "Near Boundary — Confirm Parcel";
          costLabel = "$0 if inside JAC boundary";
          why = `Within ${(pfasZone.distanceToCorridorM / 1000).toFixed(2)} km of JAC's East-Bank corridor. Call JAC ((307) 733-7695) to verify whether your parcel sits inside the current voluntary testing boundary.`;
          boost = -1;
        } else if (pfasZone.zone === "modeled_plume_edge") {
          tier = "check";
          statusLabel = "Outside Observed Corridor";
          costLabel = "Confirm with JAC / WDEQ";
          why = "Outside JAC's observed East-Bank eligibility polygon, though the prototype model shows screening-level PFAS here. Confirm eligibility with JAC or apply to WDEQ PFAS MAP.";
          warning =
            "JAC's observed eligibility corridor currently stops at the east bank / Snake River confluence. Modeled cross-river PFAS values are unconfirmed screening estimates sensitive to river-capture assumptions.";
          boost = 2;
        } else {
          tier = "not_eligible";
          statusLabel = "Outside JAC Boundary";
          costLabel = "Not eligible (outside boundary)";
          why = hasCoords
            ? "This point is outside Jackson Hole Airport's downgradient PFAS eligibility boundary."
            : "Only covers private wells inside the downgradient Jackson Hole Airport PFAS boundary (Moulton Loop, Trap Club, Golf & Tennis / W. Sagebrush). Set a location above to check.";
        }
        break;
      }

      case "wdeq_pfas_map": {
        if (!inWyoming) {
          tier = "not_eligible";
          statusLabel = "Wyoming Only";
          costLabel = "Not eligible (Wyoming program)";
          why = "WDEQ's EPA EC-SDC PFAS Monitoring Assistance Program covers Wyoming Public Water Systems and Wyoming private wells only.";
        } else if (entity === "pws") {
          tier = "likely_free";
          statusLabel = "Likely Free — Confirm Window";
          costLabel = "$0 (EPA EC-SDC grant)";
          why = "All Wyoming Public Water Systems statewide are eligible for free certified PFAS sampling under WDEQ's EPA EC-SDC Monitoring Assistance Program (email WDEQPFAS@hgl.com to confirm current sampling window).";
          boost = -4;
        } else if (entity === "school_childcare" && src === "well") {
          tier = "likely_free";
          statusLabel = "Likely Free — Confirm Window";
          costLabel = "$0 (EPA EC-SDC grant)";
          why = "Wyoming schools and childcare facilities served by a well (often classified as NTNC Public Water Systems) can request free PFAS monitoring via WDEQ / HGL (WDEQPFAS@hgl.com).";
          boost = -2;
        } else if (src === "tap") {
          tier = "not_eligible";
          statusLabel = "Wells & PWS Only";
          costLabel = "Not applicable (municipal tap)";
          why = "Targets Wyoming Public Water System sources and private drinking-water wells rather than individual municipal customer taps.";
        } else if (isPfasHot) {
          tier = "likely_free";
          statusLabel = "Likely Free — Priority Area";
          costLabel = "$0 (confirm grant window)";
          why = "Private wells near known or suspected PFAS sources in Wyoming are prioritized under WDEQ's EC-SDC grant. Contact WDEQPFAS@hgl.com to confirm active enrollment.";
          boost = -2;
        } else {
          tier = "check";
          statusLabel = "Check Grant Eligibility";
          costLabel = "$0 if selected (WY grant)";
          why = "Wyoming private wells can inquire with WDEQ PFAS MAP (WDEQPFAS@hgl.com), though priority goes to Public Water Systems and private wells near known or suspected PFAS sources.";
          boost = 3;
        }
        break;
      }

      case "wdeq_lust_vrp": {
        if (!inWyoming || src === "tap") {
          tier = "not_eligible";
          statusLabel = !inWyoming ? "Wyoming Only" : "Private Wells Only";
          costLabel = "Not applicable";
          why = !inWyoming
            ? "WDEQ Storage Tank (LUST) and VRP off-site receptor monitoring applies to sites regulated in Wyoming."
            : "Applies to private or PWS groundwater wells near active WDEQ fuel or remediation sites, not indoor municipal taps.";
        } else if (lustZone.zone === "near_active_500m") {
          tier = "likely_free";
          statusLabel = "Likely Free — Contact WDEQ";
          costLabel = "$0 if covered as receptor";
          const siteLabel = lustZone.nearestActive
            ? `${lustZone.nearestActive.name} (${lustZone.nearestActive.distanceM} m)`
            : "an active WDEQ release site";
          why = `Within 500 m of open WDEQ site ${siteLabel}. Call WDEQ Lander Regional Office ((307) 332-3144) to ask whether your well is in the active off-site receptor monitoring network.`;
          boost = -3;
        } else if (lustZone.zone === "near_active_1200m") {
          tier = "check";
          statusLabel = "Confirm With WDEQ";
          costLabel = "$0 if in plume boundary";
          const siteLabel = lustZone.nearestActive
            ? `${lustZone.nearestActive.name} (${lustZone.nearestActive.distanceM} m)`
            : "a nearby open WDEQ site";
          why = `Within 1.2 km of open WDEQ site ${siteLabel}. Confirm groundwater flow direction and receptor boundaries with WDEQ before paying for private VOC testing.`;
          boost = 0;
        } else if (lustZone.zone === "near_resolved_300m") {
          tier = "check";
          statusLabel = "Site Closed — Request File";
          costLabel = "Public file free / private VOC ~$150–$250";
          why = `Near closed/resolved WDEQ site ${lustZone.nearestResolved?.name || ""} (${lustZone.nearestResolved?.distanceM ?? ""} m). Closure status means agency-funded sampling has typically ended; request the closure record or order EPA 524.2 independently.`;
          boost = 4;
        } else {
          tier = "not_eligible";
          statusLabel = "No Adjacent Open Site";
          costLabel = "Not applicable here";
          why = hasCoords
            ? "No open WDEQ LUST or VRP remediation site falls within 1.2 km of this location."
            : "Only applies when a well sits near an open WDEQ LUST or VRP investigation. Set a location above to screen nearby sites.";
        }
        break;
      }

      case "wiin_school_lead": {
        if (entity === "school_childcare" && inWyoming) {
          tier = "free";
          statusLabel = "Free Federal Grant";
          costLabel = "$0 (WIIN Sec. 2107)";
          why = "Wyoming public schools and licensed childcare facilities qualify for free fixture-by-fixture lead testing under EPA/WDEQ's WIIN Act Section 2107 grant (covers both well and municipal tap outlets).";
          boost = -5;
        } else if (entity === "school_childcare" && !inWyoming) {
          tier = "check";
          statusLabel = "Check State WIIN Program";
          costLabel = "$0 (via Idaho DEQ WIIN grant)";
          why = "Idaho public schools and licensed childcare facilities have an equivalent EPA WIIN Sec. 2107 lead program administered through Idaho DEQ ((208) 528-2650).";
          boost = -2;
        } else {
          tier = "not_eligible";
          statusLabel = "Schools & Childcare Only";
          costLabel = "Not eligible";
          why = "Federal WIIN Section 2107 funding is restricted by statute to public schools and state-licensed childcare facilities.";
        }
        break;
      }

      case "ftr_h2know": {
        if (inTetonValleyId) {
          tier = src === "well" ? "subsidized" : "check";
          statusLabel = src === "well" ? "Teton Valley, ID Subsidy" : "Wells Primary (ID)";
          costLabel = "~$40 (seasonal)";
          why =
            src === "well"
              ? "Best low-cost well testing option for Driggs, Victor, and Tetonia, ID residents (~$40 seasonal subsidized kit through Friends of the Teton River in Driggs)."
              : "H2-KNOW is designed primarily for private wells in Teton Valley, ID; contact Friends of the Teton River to ask about tap screening options.";
          boost = src === "well" ? -3 : 2;
        } else if (isAltaWy) {
          tier = "check";
          statusLabel = "Idaho Watershed Neighbor";
          costLabel = "~$40 (ID) / Use TCD $50 (WY)";
          why = "Alta, WY borders Driggs, ID, but as a Teton County, WY parcel you qualify directly for Teton Conservation District's $50 Comprehensive Well Kit (and POWJH vouchers).";
          boost = 4;
        } else {
          tier = "not_eligible";
          statusLabel = "Teton Valley, ID Only";
          costLabel = "Not eligible (Idaho watershed)";
          why = "Friends of the Teton River's H2-KNOW program serves the Teton Valley, Idaho watershed (Driggs, Victor, Tetonia).";
        }
        break;
      }

      case "cert_lab_pfas": {
        tier = "standard";
        statusLabel = isPfasHot ? "Independent Certified Backup" : "Paid Certified Lab";
        costLabel = "~$335–$600";
        why = isPfasHot
          ? "Independent EPA Method 537.1 / 533 lab analysis (e.g., Eurofins, Energy Labs, Pace, Tap Score). Check free JAC or WDEQ PFAS programs above first before paying out-of-pocket."
          : "Independent certified EPA 537.1 / 533 PFAS panel available to any well or tap owner who wants baseline PFAS verification outside free agency corridors.";
        boost = isPfasHot ? 1 : 4;
        break;
      }

      case "cert_lab_vocs": {
        tier = "standard";
        statusLabel = isLustHot ? "Recommended Fuel/VOC Panel" : "Paid Certified Lab";
        costLabel = "~$150–$250";
        why = isLustHot
          ? "EPA Method 524.2 tests benzene, BTEX, and 50+ volatile organic fuel/solvent compounds — ask WDEQ about free receptor monitoring first, or order independently if you want fast personal verification."
          : "Independent EPA Method 524.2 VOC/benzene panel (Energy Labs, IML, Pace) if you suspect fuel storage, heating-oil tanks, or solvent contamination.";
        boost = isLustHot ? 0 : 5;
        break;
      }

      case "cert_lab_pws": {
        tier = "standard";
        statusLabel = entity === "pws" ? "Required for EPA Compliance" : "Optional Certified Panel";
        costLabel = "~$150–$600+ (by schedule)";
        if (entity === "pws") {
          why = "Wyoming Public Water Systems report directly to U.S. EPA Region 8 and must submit all SDWA compliance samples (RTCR bacteria, nitrate, Pb/Cu, IOCs, VOCs) through an EPA Region 8–certified lab.";
          boost = -4;
        } else {
          why = "Full EPA-certified chain-of-custody lab panels (Energy Labs, IML, Pace) — useful for real-estate transactions, legal documentation, or comprehensive baseline testing, though TCD ($50) is much cheaper for routine private screening.";
          boost = 6;
        }
        break;
      }

      default:
        break;
    }

    const sortKey = (TIER_BASE_RANK[tier] ?? 5) * 100 + boost;

    return {
      ...opt,
      tier,
      statusLabel,
      costLabel,
      why,
      warning,
      sortKey,
    };
  });

  evaluated.sort((a, b) => a.sortKey - b.sortKey || a.name.localeCompare(b.name));

  // Build concise plain-English headline summary
  const headlineSummary = buildHeadlineSummary({
    entity,
    src,
    inTetonCountyWy,
    inTetonValleyId,
    inWyoming,
    hasCoords,
    pfasZone,
    nitrateZone,
    lustZone,
  });

  const matrixRows = evaluated.map((opt) => ({
    id: opt.id,
    name: opt.name,
    tier: opt.tier,
    statusLabel: opt.statusLabel,
    costLabel: opt.costLabel,
    epaCompliance: opt.epaCompliance,
    analytes: opt.analytes,
  }));

  return {
    entityType: entity,
    waterSource: src,
    jurisdiction,
    signals: {
      pfasZone,
      nitrateZone,
      lustZone,
    },
    headlineSummary,
    options: evaluated,
    matrixRows,
  };
}

function buildHeadlineSummary({
  entity,
  src,
  inTetonCountyWy,
  inTetonValleyId,
  inWyoming,
  hasCoords,
  pfasZone,
  nitrateZone,
  lustZone,
}) {
  const parts = [];

  if (entity === "school_childcare") {
    parts.push(
      inWyoming
        ? "Wyoming public schools and licensed childcare facilities qualify for free fixture-by-fixture lead testing ($0) via EPA/WDEQ WIIN Sec. 2107."
        : "Public schools and licensed childcare facilities in Idaho can request free lead testing ($0) via Idaho DEQ's WIIN Sec. 2107 program."
    );
    if (src === "well" && inWyoming) {
      parts.push("If served by a well, also check WDEQ's free PFAS Monitoring Assistance Program ($0).");
    }
  } else if (entity === "pws") {
    parts.push(
      inWyoming
        ? "Public Water Systems in Wyoming must use an EPA Region 8–certified lab for SDWA compliance (~$150–$600+ depending on schedule), and qualify statewide for free PFAS testing ($0) through WDEQ's EC-SDC grant."
        : "Public Water Systems in Idaho must follow Idaho DEQ certified-lab compliance schedules."
    );
  } else if (src === "tap") {
    if (inTetonCountyWy) {
      parts.push(
        "For Town of Jackson or shared tap hookups, start with Teton Conservation District's $20 Lead & Copper plumbing kit (checks indoor pipes and fixtures) and review the Town Water Division's annual CCR."
      );
    } else {
      parts.push(
        "For municipal or shared tap hookups outside Teton County, WY, check your water utility's Consumer Confidence Report and use a lead/copper first-draw kit ($40 non-resident at TCD or certified mail-in lab)."
      );
    }
  } else if (inTetonValleyId) {
    parts.push(
      "In Teton Valley, ID (Driggs/Victor), start with Friends of the Teton River's seasonal H2-KNOW subsidized well kit (~$40), or use TCD's non-resident kit ($130) or a certified regional lab year-round."
    );
  } else if (!inTetonCountyWy && inWyoming) {
    parts.push(
      "Outside Teton County, WY (e.g., Alpine or Bondurant), TCD kits are available at the non-resident rate ($130); check WDEQ PFAS MAP ($0 if near a suspected source) or EPA-certified regional labs (Energy Labs, IML)."
    );
  } else if (!inTetonCountyWy) {
    parts.push(
      "Outside Teton County, WY and Teton Valley, ID, use your local conservation district, county health department, or an EPA-certified drinking-water lab."
    );
  } else {
    // Teton County, WY private residential or small business well
    if (entity === "residential") {
      parts.push(
        "Start by checking POWJH for a free TCD voucher ($0 when grant pools are open), or pick up Teton Conservation District's subsidized Comprehensive Well Test Kit ($50 — covers bacteria, nitrate, arsenic, lead, and metals)."
      );
    } else {
      parts.push(
        "Small commercial wells (<25 people/day, <15 connections) in Teton County, WY can use TCD's $50 Comprehensive Well Kit for informational screening and TCHD ($25) for local bacteria checks."
      );
    }
  }

  // Add targeted contaminant callouts based on spatial signals
  if (src === "well" && pfasZone.zone === "inside_corridor" && inTetonCountyWy) {
    parts.push(
      "PFAS priority: This spot sits inside JAC's East-Bank corridor — contact JAC ((307) 733-7695) to confirm parcel eligibility for free PFAS testing and filtration ($0)."
    );
  } else if (src === "well" && pfasZone.zone === "near_corridor" && inTetonCountyWy) {
    parts.push(
      "PFAS check: Within 1.5 km of JAC's East-Bank corridor — verify parcel status with JAC and WDEQ PFAS MAP before paying for private PFAS testing."
    );
  }

  if (src === "well" && (nitrateZone.zone === "hoback_core" || nitrateZone.zone === "hoback_buffer")) {
    parts.push(
      "Nitrate priority: Near Hoback Junction's high-nitrate terrace — make sure your test includes nitrate (TCHD's $20 lab tests bacteria only)."
    );
  }

  if (src === "well" && lustZone.zone === "near_active_500m" && inWyoming) {
    parts.push(
      `Fuel/VOC check: Within 500 m of open WDEQ site ${lustZone.nearestActive?.name || ""} — ask WDEQ ((307) 332-3144) about free off-site receptor sampling.`
    );
  }

  if (!hasCoords) {
    parts.push("Pick an area or click the map to screen PFAS, Hoback nitrate, and nearby open WDEQ site eligibility.");
  }

  return parts.join(" ");
}
