// Pure, zero-DOM, zero-PII hydrogeologic wastewater-share & constituent-likelihood
// analyzer for the "Where My Water Comes From" (#capture-zone) tool.
// Uses advection-path-density weights w_ij (m^-1) from createCaptureZoneAnalysis()
// to combine local Darcy dilution flux with upgradient septic and Class V UIC / WWTP
// flows across Low / Mid / High physical uncertainty bounds.

import { metersPerDegLat, metersPerDegLon } from "./shared.js";

const GPD_TO_M3D = 0.00378541;
const FT_TO_M = 0.3048;
const BG_NITRATE_MGL = 0.14;
const SEPTIC_RAW_N_MGL = 42.0;
const DOMESTIC_FLOW_GPD = Object.freeze([160, 246, 360]);
const POST_2018_GAP_MULT = Object.freeze([1.0, 1.0, 1.085]);
const UNKNOWN_WEIGHTS = Object.freeze([0.4, 0.67, 0.85]);
const OUTSIDE_GAP_WEIGHTS = Object.freeze([0.6, 0.85, 1.0]);
const PERMITTED_WEIGHTS = Object.freeze([1.0, 1.0, 1.0]);

// Index 1..6 = hydrogeologic classes 1..6 (0 = fallback)
const POROSITY_BY_CLASS = Object.freeze([0.24, 0.28, 0.26, 0.24, 0.18, 0.12, 0.06]);
const RECHARGE_BY_CLASS = Object.freeze([0.00055, 0.00055, 0.00055, 0.00055, 0.0004, 0.0003, 0.0003]);

// 4-mechanism vadose-zone & hillside delivery parameters (index 1..6 = geolClass 1..6)
export const F_ET_WATER = Object.freeze([0, 0.96, 0.94, 0.92, 0.87, 0.85, 0.90]);
export const D_MAX_SLOPE = Object.freeze([0, 0.10, 0.25, 0.35, 0.62, 0.72, 0.58]);
export const SLOPE_CRIT = 0.16;
export const L_DIV_FT = 45.0;
export const V_VAD_SOL_FTD = Object.freeze([0, 3.0, 2.0, 1.5, 0.08, 0.05, 0.12]);
export const V_VAD_BACT_FTD = Object.freeze([0, 4.0, 2.2, 3.0, 0.8, 0.4, 1.5]);
export const LAMBDA_ECOLI_FT = Object.freeze([0, 4.0, 3.2, 3.5, 2.2, 2.0, 26.0]);

const _DEFAULT_VAD_SCRATCH = {
  s0: new Float64Array(6),
  s1: new Float64Array(6),
  s2: new Float64Array(6),
};

// Mixing thickness bMix [Low%, Mid%, High%] (m) and vertical coupling factors
// (larger bMix => more dilution => Low % bound; smaller bMix => High % bound)
const DEPTH_MIX_PARAMS = Object.freeze({
  shallow: Object.freeze({
    levelIdx: 0,
    speedFallbackScale: 1.0,
    bMix: Object.freeze([9.0, 6.0, 4.0]),
    gammaSurf: Object.freeze([0.85, 0.95, 1.0]),
    gammaDeep5D: Object.freeze([0.15, 0.25, 0.4]),
  }),
  mid: Object.freeze({
    levelIdx: 1,
    speedFallbackScale: 0.92,
    bMix: Object.freeze([14.0, 10.0, 7.0]),
    gammaSurf: Object.freeze([0.55, 0.72, 0.9]),
    gammaDeep5D: Object.freeze([0.65, 0.85, 1.0]),
  }),
  deep: Object.freeze({
    levelIdx: 2,
    speedFallbackScale: 0.45,
    bMix: Object.freeze([36.0, 26.0, 18.0]),
    gammaSurf: Object.freeze([0.1, 0.2, 0.35]),
    gammaDeep5D: Object.freeze([0.15, 0.25, 0.4]),
  }),
});

export const FACILITY_HYDRO_DEFAULTS = Object.freeze({
  "uic_13-369": Object.freeze({
    label: "TVWSD Class V UIC",
    flowGpd: Object.freeze([750000, 936000, 1170000]),
    effluentN: Object.freeze([2.0, 3.0, 4.5]),
    screenM: 15,
    isDeep5D: false,
  }),
  "uic_15-370": Object.freeze({
    label: "APWSD Injection Wells",
    flowGpd: Object.freeze([180000, 240000, 320000]),
    effluentN: Object.freeze([2.0, 3.0, 4.5]),
    screenM: 28,
    isDeep5D: true,
  }),
  "uic_11-062": Object.freeze({
    label: "NPS Moose WWTP UIC",
    flowGpd: Object.freeze([15000, 25000, 45000]),
    effluentN: Object.freeze([6.0, 10.0, 15.0]),
    screenM: 15,
    isDeep5D: false,
  }),
  wypdes_WY0021458: Object.freeze({
    label: "Jackson WWTP Lagoon Seepage",
    flowGpd: Object.freeze([95000, 138000, 185000]),
    effluentN: Object.freeze([15.0, 20.0, 26.0]),
    screenM: 12,
    isDeep5D: false,
  }),
  wypdes_WY0095320: Object.freeze({
    label: "SRMHP MBR Outfall",
    flowGpd: Object.freeze([15000, 25000, 40000]),
    effluentN: Object.freeze([6.0, 10.0, 15.0]),
    screenM: 12,
    isDeep5D: false,
  }),
  swf_2016_0034_hoback_market_septic: Object.freeze({
    label: "Hoback Market Commercial Septic",
    flowGpd: Object.freeze([704, 1200, 1700]),
    effluentN: Object.freeze([24.0, 28.6, 42.0]),
    screenM: 6,
    isDeep5D: false,
  }),
  wdeq_nov_6016_20_hoback_rv: Object.freeze({
    label: "Hoback RV Park Commercial Septic",
    flowGpd: Object.freeze([1200, 1850, 2500]),
    effluentN: Object.freeze([24.0, 28.6, 42.0]),
    screenM: 6,
    isDeep5D: false,
  }),
  _uic_5f_high: Object.freeze({
    label: "Large Commercial Septic UIC (5F)",
    flowGpd: Object.freeze([2500, 5000, 8500]),
    effluentN: Object.freeze([24.0, 28.6, 42.0]),
    screenM: 6,
    isDeep5D: false,
  }),
  _uic_5f_mod: Object.freeze({
    label: "Commercial Septic UIC (5F)",
    flowGpd: Object.freeze([1500, 2500, 4500]),
    effluentN: Object.freeze([24.0, 28.6, 42.0]),
    screenM: 6,
    isDeep5D: false,
  }),
});

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function ensureMonotonic3(arr) {
  if (arr[0] > arr[1]) arr[0] = arr[1];
  if (arr[2] < arr[1]) arr[2] = arr[1];
  return arr;
}

function sampleFlowFast(flowField, lon, lat, out6) {
  if (!flowField) return false;
  if (typeof flowField._sampleFast === "function") {
    return flowField._sampleFast(lon, lat, out6);
  }
  if (typeof flowField.sampleAt === "function") {
    const s = flowField.sampleAt(lon, lat);
    if (!s || !s.active) return false;
    out6[0] = s.vxMDay || 0;
    out6[1] = s.vyMDay || 0;
    out6[2] = s.wtFt || 0;
    out6[3] = s.vadoseFt || 0;
    out6[4] = s.geolClass || 0;
    out6[5] = s.vVadFtDay || 0;
    return true;
  }
  return false;
}

/**
 * Pure 4-mechanism vadose-zone & hillside septic delivery model:
 * A. Evapotranspiration (water loss only; conservative solutes conserved)
 * B. Perched lateral slope diversion (reduces both water and solute delivery to WT)
 * C. Per-septic vadose nitrogen survival + solute vertical transit lag
 * D. Wetting-front bacterial filtration (with fractured-bedrock bypass for geolClass === 6)
 */
export function computeSepticVadoseDelivery(
  {
    flowField = null,
    lon = 0,
    lat = 0,
    fallbackDtwFt = 20,
    fallbackGeolClass = 2,
    fallbackSlope = 0,
    treatment = "",
  } = {},
  scratch = null
) {
  let s0 = _DEFAULT_VAD_SCRATCH.s0;
  let s1 = _DEFAULT_VAD_SCRATCH.s1;
  let s2 = _DEFAULT_VAD_SCRATCH.s2;
  if (scratch) {
    if (scratch.s0 && scratch.s1 && scratch.s2) {
      s0 = scratch.s0;
      s1 = scratch.s1;
      s2 = scratch.s2;
    } else if (ArrayBuffer.isView(scratch) && scratch.length >= 6) {
      s0 = scratch;
    }
  }

  const fbDtw = fallbackDtwFt != null && Number.isFinite(Number(fallbackDtwFt))
    ? Math.max(0, Number(fallbackDtwFt))
    : 20;
  const fbGeol = fallbackGeolClass != null && Number.isFinite(Number(fallbackGeolClass))
    ? clamp(Math.round(Number(fallbackGeolClass)), 1, 6)
    : 2;
  const fbSlope = fallbackSlope != null && Number.isFinite(Number(fallbackSlope))
    ? Math.max(0, Number(fallbackSlope))
    : 0;

  let dtwFt = fbDtw;
  let g = fbGeol;
  let S = fbSlope;

  if (flowField && sampleFlowFast(flowField, lon, lat, s0)) {
    dtwFt = Math.max(0, s0[3]);
    const sampledG = Math.round(s0[4]);
    g = sampledG >= 1 && sampledG <= 6 ? sampledG : fbGeol;

    const g0 = s0[2] + s0[3];
    const dLon = 0.001;
    const dLat = 0.001;
    const dxFt = (dLon * metersPerDegLon(lat)) / FT_TO_M;
    const dyFt = (dLat * metersPerDegLat(lat)) / FT_TO_M;

    const hasE = sampleFlowFast(flowField, lon + dLon, lat, s1);
    const gE = hasE ? s1[2] + s1[3] : 0;
    const hasW = sampleFlowFast(flowField, lon - dLon, lat, s2);
    const gW = hasW ? s2[2] + s2[3] : 0;

    let hasDx = false;
    let dzdx = 0;
    if (hasE && hasW) {
      dzdx = (gE - gW) / (2 * dxFt);
      hasDx = true;
    } else if (hasE) {
      dzdx = (gE - g0) / dxFt;
      hasDx = true;
    } else if (hasW) {
      dzdx = (g0 - gW) / dxFt;
      hasDx = true;
    }

    const hasN = sampleFlowFast(flowField, lon, lat + dLat, s1);
    const gN = hasN ? s1[2] + s1[3] : 0;
    const hasS = sampleFlowFast(flowField, lon, lat - dLat, s2);
    const gS = hasS ? s2[2] + s2[3] : 0;

    let hasDy = false;
    let dzdy = 0;
    if (hasN && hasS) {
      dzdy = (gN - gS) / (2 * dyFt);
      hasDy = true;
    } else if (hasN) {
      dzdy = (gN - g0) / dyFt;
      hasDy = true;
    } else if (hasS) {
      dzdy = (g0 - gS) / dyFt;
      hasDy = true;
    }

    if (hasDx || hasDy) {
      S = Math.hypot(dzdx, dzdy);
    }
  }

  const lVad = Math.max(0, dtwFt - 4.0);

  // A. Evapotranspiration (water volume fraction reaching water table)
  const fEt = dtwFt < 4 ? 0.96 : (F_ET_WATER[g] || 0.92);

  // B. Perched lateral slope diversion [Low%, Mid%, High%]
  const s2Val = S * S;
  const div =
    (D_MAX_SLOPE[g] || 0.35) *
    (s2Val / (s2Val + SLOPE_CRIT * SLOPE_CRIT)) *
    (1 - Math.exp(-lVad / L_DIV_FT));
  const fPerc = [
    clamp(1 - 1.25 * div, 0.15, 1),
    clamp(1 - div, 0.20, 1),
    clamp(1 - 0.65 * div, 0.35, 1),
  ];

  // C. Per-septic vadose N survival [Low%, Mid%, High%]
  let fVadN;
  if (dtwFt < 4) {
    fVadN = [0.85, 0.95, 1.0];
  } else if (g <= 2) {
    fVadN = [0.55, 0.68, 0.85];
  } else if (g === 3) {
    const fMid = 0.68 - 0.06 * (1 - Math.exp(-lVad / 80.0));
    fVadN = [clamp(fMid - 0.13, 0.42, 0.80), fMid, clamp(fMid + 0.17, 0.68, 0.88)];
  } else {
    const fMid = 0.68 - 0.16 * (1 - Math.exp(-lVad / 60.0));
    fVadN = [clamp(fMid - 0.14, 0.38, 0.80), fMid, clamp(fMid + 0.18, 0.65, 0.90)];
  }

  // Solute vertical transit lag (yr)
  const tVadYr = lVad / ((V_VAD_SOL_FTD[g] || 1.5) * 365.25);

  // D. Bacterial filtration & wetting-front transit (days)
  const lBact = Math.max(0, dtwFt + (treatment === "Septic_Raised" ? 2.0 : 0.0) - 4.0);
  const tVadBactDays = lBact / (V_VAD_BACT_FTD[g] || 2.2);
  const bactVad = Math.exp(-lBact / (LAMBDA_ECOLI_FT[g] || 3.5));

  return {
    dtwFt,
    geolClass: g,
    slope: S,
    fPerc,
    fEt,
    fVadN,
    tVadYr,
    tVadBactDays,
    bactVad,
  };
}

function isInactiveStatus(props) {
  const statusStr = String(props?.status || "").toLowerCase();
  if (
    statusStr.includes("terminated") ||
    statusStr.includes("expired") ||
    statusStr.includes("resolved") ||
    statusStr.includes("remediated")
  ) {
    return true;
  }
  return Boolean(props?.isResolved && !props?.legacy_plume_active);
}

/**
 * Partition verified_sources.geojson features into sanitary wastewater classes,
 * industrial drains (0% sewage), other contaminant sources, or excluded.
 */
export function classifyWastewaterSource(props) {
  if (!props || typeof props !== "object") return "excluded";
  const id = String(props.id || "");
  const st = String(props.source_type || props.sourceType || "").toLowerCase();
  const cat = String(props.category || "").toLowerCase();
  const sub = String(props.subtype || "").toUpperCase();

  if (id === "toj_pre1978_sewer") return "excluded";
  if (st === "uic_5a" || st === "uic_5k" || sub === "5A" || sub === "5K") {
    return "industrial_drain_5ak";
  }
  if (
    st === "pfas_afff_source" ||
    cat === "pfas" ||
    st === "ecoli_event" ||
    cat === "ecoli_event" ||
    st === "lust_open" ||
    st === "lust_resolved" ||
    cat === "lust_open" ||
    cat === "lust_resolved" ||
    st === "ust_facility" ||
    cat === "ust" ||
    st === "vrp_site" ||
    cat === "vrp" ||
    st === "golf_course" ||
    cat === "golf"
  ) {
    return "other_contaminant";
  }

  const inactive = isInactiveStatus(props);

  if (st === "wypdes_outfall" || cat === "wypdes" || cat === "wwtp" || st === "wwtp") {
    if (id === "wypdes_WY0000019") return "excluded";
    if (id === "wypdes_WY0021458" || id === "wypdes_WY0095320") {
      return inactive ? "excluded" : "wwtp_seepage";
    }
    return "excluded";
  }

  if (st === "uic_5d" || sub === "5D") {
    return inactive ? "excluded" : "uic_5d";
  }

  if (
    st === "uic_5f" ||
    sub === "5F" ||
    st === "commercial_septic" ||
    st === "commercial_septic_nov"
  ) {
    return inactive ? "excluded" : "comm_septic_uic";
  }

  return "other_contaminant";
}

function getFacilitySpec(props, wwClass) {
  const id = String(props?.id || "");
  if (FACILITY_HYDRO_DEFAULTS[id]) {
    return FACILITY_HYDRO_DEFAULTS[id];
  }
  if (wwClass === "comm_septic_uic") {
    const tier = String(props?.load_tier || props?.loadTier || "").toLowerCase();
    const merged = Number(props?.n_wells_merged ?? props?.nWellsMerged) || 0;
    return tier === "high" || merged >= 5
      ? FACILITY_HYDRO_DEFAULTS._uic_5f_high
      : FACILITY_HYDRO_DEFAULTS._uic_5f_mod;
  }
  if (wwClass === "uic_5d" || wwClass === "wwtp_seepage") {
    return FACILITY_HYDRO_DEFAULTS["uic_11-062"];
  }
  return null;
}

function findNearestWqpStation(wqStationsGeojson, targetLon, targetLat, maxDistM = 2000) {
  if (!wqStationsGeojson || !Array.isArray(wqStationsGeojson.features)) return null;
  const mLon = metersPerDegLon(targetLat);
  const mLat = metersPerDegLat(targetLat);
  let best = null;
  let bestDist = maxDistM;

  for (const feat of wqStationsGeojson.features) {
    const geom = feat?.geometry;
    if (!geom || geom.type !== "Point" || !Array.isArray(geom.coordinates) || geom.coordinates.length < 2) {
      continue;
    }
    const p = feat.properties || {};
    const siteType = String(p.site_type || "");
    if (siteType !== "Well" && siteType !== "Spring") continue;

    const m = p.metrics || {};
    const readVal = (key) => {
      const rec = m[key];
      if (!rec || typeof rec !== "object") return null;
      const v = rec.latest ?? rec.median ?? rec.max;
      return Number.isFinite(Number(v)) ? Number(v) : null;
    };
    const nitrateN = readVal("nitrate_n");
    const chloride = readVal("chloride");
    const arsenic = readVal("arsenic");
    const ecoli = readVal("ecoli");
    if (nitrateN === null && chloride === null && arsenic === null && ecoli === null) {
      continue;
    }

    const [sLon, sLat] = geom.coordinates;
    const distM = Math.hypot((Number(sLon) - targetLon) * mLon, (Number(sLat) - targetLat) * mLat);
    if (distM <= bestDist) {
      bestDist = distM;
      const sampleDate =
        m.nitrate_n?.latest_date ||
        m.chloride?.latest_date ||
        m.arsenic?.latest_date ||
        m.ecoli?.latest_date ||
        p.date_max ||
        "";
      best = {
        name: String(p.name || "Public WQP Groundwater Station"),
        siteType,
        distM: Math.round(distM),
        nitrateN,
        chloride,
        arsenic,
        ecoli,
        sampleDate: String(sampleDate),
      };
    }
  }
  return best;
}

const TIER_META = Object.freeze({
  likely: Object.freeze({ rank: 0, label: "Likely · Priority to Test" }),
  possible: Object.freeze({ rank: 1, label: "Possible" }),
  low: Object.freeze({ rank: 2, label: "Low · Background" }),
});

function makeConstituent(id, name, tier, reason, measuredNote = "") {
  const meta = TIER_META[tier] || TIER_META.low;
  const item = {
    id,
    name,
    tier,
    tierLabel: meta.label,
    reason,
  };
  if (measuredNote) item.measuredNote = measuredNote;
  return item;
}

/**
 * Score all 7 groundwater constituent classes with deterministic hydrogeologic
 * + M8a 3D plume never-contradict rules, sorted Likely -> Possible -> Low.
 */
export function scoreConstituentLikelihoods({
  estNo3 = [0.14, 0.14, 0.14],
  pctTotal = [0, 0, 0],
  pctConservative = null,
  pctUic = [0, 0, 0],
  septicCounts = { total: 0, tier1: 0, tier2: 0, tier3: 0 },
  vadose = null,
  bactScore = 0,
  directBactUicT1 = false,
  sanitaryUicCount = 0,
  hasMunicipalWastewater = false,
  industrialDrain5akCount = 0,
  sourceFlags = {},
  waterTableDepthFt = 20,
  depthKey = "mid",
  geolClass = 2,
  isMountainFlank = false,
  losingRiverOriginPct = 0,
  vplSummary = null,
  benzenePpb = null,
  nearestWqp = null,
} = {}) {
  const pctCons = Array.isArray(pctConservative) && pctConservative.length >= 3 ? pctConservative : pctTotal;
  const effSeptics = vadose?.effectiveSeptics ?? septicCounts.total;
  const vplNo3Depth = Number.isFinite(Number(vplSummary?.nitrateDepth)) ? Number(vplSummary.nitrateDepth) : null;
  const vplNo3Ws = Number.isFinite(Number(vplSummary?.nitrateWS)) ? Number(vplSummary.nitrateWS) : null;
  const vplNo3Peak = Math.max(vplNo3Depth || 0, vplNo3Ws || 0);
  const vplPfas = Number.isFinite(Number(vplSummary?.pfas)) ? Number(vplSummary.pfas) : null;
  const vplEcoli = Number.isFinite(Number(vplSummary?.ecoli)) ? Number(vplSummary.ecoli) : null;
  const vplPest = Number.isFinite(Number(vplSummary?.pesticides)) ? Number(vplSummary.pesticides) : null;
  const effBenzene = Number.isFinite(Number(benzenePpb))
    ? Number(benzenePpb)
    : Number.isFinite(Number(vplSummary?.benzene))
      ? Number(vplSummary.benzene)
      : 0;

  const items = [];

  // 1. Nitrate (NO3-N) — with VPL1 never-contradict override
  {
    let tier = "low";
    if (
      vplNo3Peak >= 2.0 ||
      estNo3[1] >= 2.0 ||
      estNo3[2] >= 3.5 ||
      pctTotal[1] >= 4.0 ||
      (nearestWqp?.nitrateN != null && nearestWqp.nitrateN >= 2.0)
    ) {
      tier = "likely";
    } else if (
      vplNo3Peak >= 0.8 ||
      estNo3[1] >= 0.8 ||
      pctTotal[1] >= 1.0 ||
      septicCounts.tier1 >= 3 ||
      effSeptics >= 15 ||
      sanitaryUicCount > 0 ||
      (nearestWqp?.nitrateN != null && nearestWqp.nitrateN >= 1.0)
    ) {
      tier = "possible";
    }
    const parts = [];
    if (septicCounts.total > 0 || sanitaryUicCount > 0) {
      parts.push(
        `${septicCounts.total} upgradient septic${septicCounts.total === 1 ? "" : "s"}${
          sanitaryUicCount > 0 ? ` and ${sanitaryUicCount} active sanitary UIC/WWTP site${sanitaryUicCount === 1 ? "" : "s"}` : ""
        }`
      );
    }
    if (vplNo3Peak >= 0.5) {
      parts.push(`M8a 3D model predicts ${vplNo3Peak.toFixed(1)} mg/L NO3-N`);
    } else if (estNo3[1] >= 0.4) {
      parts.push(`dilution balance estimates ~${estNo3[1].toFixed(1)} mg/L NO3-N`);
    }
    const reason = parts.length
      ? `${parts.join("; ")} (EPA MCL 10 mg/L; advisory 2 mg/L).`
      : "Minimal upgradient septic or wastewater nitrogen load; near 0.14 mg/L background.";
    const measuredNote =
      nearestWqp?.nitrateN != null
        ? `Nearest WQP ${nearestWqp.siteType.toLowerCase()} (${(nearestWqp.distM / 1000).toFixed(1)} km): ${nearestWqp.nitrateN.toFixed(2)} mg/L`
        : "";
    items.push(makeConstituent("nitrate", "Nitrate (NO3-N)", tier, reason, measuredNote));
  }

  // 2. Total Coliform / E. coli — vadose filtration & bedrock-fracture bypass
  {
    let tier = "low";
    if (
      (vplEcoli != null && vplEcoli >= 63) ||
      bactScore >= 1.2 ||
      (nearestWqp?.ecoli != null && nearestWqp.ecoli > 0)
    ) {
      tier = "likely";
    } else if (
      bactScore >= 0.15 ||
      (waterTableDepthFt <= 15 && depthKey !== "deep" && (septicCounts.tier1 >= 1 || directBactUicT1)) ||
      (vplEcoli != null && vplEcoli >= 2) ||
      (sourceFlags.ecoliEventTier1 || 0) > 0 ||
      directBactUicT1
    ) {
      tier = "possible";
    }
    let reason;
    if (tier === "likely") {
      if (vadose && vadose.bedrockT1Count > 0) {
        reason = `${vadose.bedrockT1Count} septic system${vadose.bedrockT1Count === 1 ? "" : "s"} within 1-yr travel on fractured bedrock where open fractures can bypass soil filtration; test annually for total coliform and E. coli.`;
      } else if (vadose && vadose.shallowT1Count > 0) {
        reason = `${vadose.shallowT1Count} shallow-water-table septic system${vadose.shallowT1Count === 1 ? "" : "s"} within 1-yr travel (~${Math.round(waterTableDepthFt)} ft water table); test annually for total coliform and E. coli.`;
      } else {
        reason = `${septicCounts.tier1} septic system${septicCounts.tier1 === 1 ? "" : "s"} within 1-yr travel${
          waterTableDepthFt <= 15 ? ` with shallow ~${Math.round(waterTableDepthFt)} ft water table` : ""
        }; test annually for total coliform and E. coli.`;
      }
    } else if (tier === "possible") {
      reason = "Short travel-time upgradient septic activity, shallow water table, or direct injection pathway can bypass soil filtration during snowmelt.";
    } else if (septicCounts.tier1 > 0 && waterTableDepthFt > 15) {
      reason = `${septicCounts.tier1} septic system${septicCounts.tier1 === 1 ? "" : "s"} within 1-yr horizontal distance, but ~${Math.round(waterTableDepthFt)} ft of unsaturated soil filters bacteria before reaching the water table; annual coliform check still advised.`;
    } else {
      reason = "No nearby <1-yr septic cluster or shallow water-table bypass identified; annual wellhead sanitary check still advised.";
    }
    const measuredNote =
      nearestWqp?.ecoli != null
        ? `Nearest WQP ${nearestWqp.siteType.toLowerCase()}: ${nearestWqp.ecoli} CFU/100 mL`
        : "";
    items.push(makeConstituent("coliform", "Total Coliform / E. coli", tier, reason, measuredNote));
  }

  // 3. PFAS ("Forever Chemicals")
  {
    let tier = "low";
    if ((vplPfas != null && vplPfas >= 1.0) || sourceFlags.pfasCount > 0) {
      tier = "likely";
    } else if (
      (vplPfas != null && vplPfas >= 0.2) ||
      hasMunicipalWastewater ||
      pctUic[1] >= 0.5 ||
      pctCons[1] >= 3.0 ||
      effSeptics >= 40
    ) {
      tier = "possible";
    }
    const reason =
      sourceFlags.pfasCount > 0 || (vplPfas != null && vplPfas >= 1.0)
        ? `${sourceFlags.pfasCount > 0 ? "Upgradient AFFF PFAS source in capture zone" : "M8a 3D plume shows elevated PFAS"}${
            vplPfas != null && vplPfas >= 0.2 ? ` (modeled ${vplPfas.toFixed(1)} ppt; EPA MCL 4.0 ppt)` : ""
          }.`
        : tier === "possible"
          ? "Upgradient municipal wastewater injection or dense septic drainage can carry trace household PFAS."
          : "No upgradient AFFF fire-training site or major wastewater PFAS pathway mapped here.";
    items.push(makeConstituent("pfas", 'PFAS ("Forever Chemicals")', tier, reason));
  }

  // 4. Petroleum / VOCs (Benzene, BTEX)
  {
    const nearFuel = (sourceFlags.openLustTier1 || 0) + (sourceFlags.vrpTier12 || 0);
    const distantOpenFuel =
      (sourceFlags.openLustCount || 0) - (sourceFlags.openLustTier1 || 0) +
      (sourceFlags.vrpCount || 0) - (sourceFlags.vrpTier12 || 0);
    const legacyFuel =
      (sourceFlags.resolvedLustCount || 0) + (sourceFlags.ustCount || 0) + (industrialDrain5akCount || 0);
    let tier = "low";
    if (effBenzene >= 0.5 || nearFuel > 0) {
      tier = "likely";
    } else if (distantOpenFuel > 0 || legacyFuel > 0) {
      tier = "possible";
    }
    const reason =
      tier === "likely"
        ? `${nearFuel > 0 ? `${nearFuel} nearby active LUST/VRP fuel or solvent site${nearFuel === 1 ? "" : "s"} upgradient` : "Site-scale benzene smear zone intersects location"}${
            effBenzene >= 0.5 ? ` (modeled ${effBenzene.toFixed(1)} ug/L; EPA MCL 5 ug/L)` : ""
          }.`
        : tier === "possible"
          ? `${distantOpenFuel + legacyFuel} distant or legacy fuel tank, LUST/VRP, or industrial floor-drain UIC (5A/5K) in capture corridor; aerobic decay limits benzene reach, VOC screen advised.`
          : "No active or legacy LUST, VRP, UST, or industrial Class V drain inside the 15-year capture zone.";
    items.push(makeConstituent("vocs", "Petroleum / VOCs (Benzene, BTEX)", tier, reason));
  }

  // 5. Chloride & Wastewater Salts — uses conservative solute share (no ET loss)
  {
    let tier = "low";
    if (pctCons[1] >= 4.0 || (nearestWqp?.chloride != null && nearestWqp.chloride >= 20)) {
      tier = "likely";
    } else if (
      pctCons[1] >= 0.8 ||
      effSeptics >= 15 ||
      sanitaryUicCount > 0 ||
      (nearestWqp?.chloride != null && nearestWqp.chloride >= 10)
    ) {
      tier = "possible";
    }
    const reason =
      tier === "likely"
        ? "Elevated wastewater share and water-softener brine / road-salt inputs typically raise chloride above 2–5 mg/L valley background."
        : tier === "possible"
          ? "Moderate upgradient septic or road corridor density can modestly elevate chloride and dissolved solids."
          : "Low wastewater share; chloride expected near 2–5 mg/L snowmelt background.";
    const measuredNote =
      nearestWqp?.chloride != null
        ? `Nearest WQP ${nearestWqp.siteType.toLowerCase()}: ${nearestWqp.chloride.toFixed(1)} mg/L Cl`
        : "";
    items.push(makeConstituent("chloride", "Chloride & Wastewater Salts", tier, reason, measuredNote));
  }

  // 6. Turf / Ag Nutrients & Pesticides
  {
    const golf = sourceFlags.golfCount || 0;
    let tier = "low";
    if ((vplPest != null && vplPest >= 0.2) || (golf > 0 && depthKey !== "deep")) {
      tier = "likely";
    } else if ((vplPest != null && vplPest >= 0.02) || golf > 0) {
      tier = "possible";
    }
    const reason =
      tier === "likely"
        ? `${golf > 0 ? `${golf} upgradient golf course${golf === 1 ? "" : "s"} in capture corridor` : "M8a 3D model indicates turf/ag pesticide trace"}${
            vplPest != null && vplPest >= 0.02 ? ` (${vplPest.toFixed(2)} ug/L)` : ""
          }.`
        : tier === "possible"
          ? "Upgradient irrigated turf or deep screening attenuation; low-level herbicide/nutrient trace possible."
          : "No golf course or modeled turf pesticide plume in the upgradient flow path.";
    items.push(makeConstituent("pesticides", "Turf / Ag Nutrients & Pesticides", tier, reason));
  }

  // 7. Natural Minerals (Hardness, Iron, Arsenic)
  {
    let tier = "low";
    if (
      (nearestWqp?.arsenic != null && nearestWqp.arsenic >= 5.0) ||
      depthKey === "deep" ||
      isMountainFlank ||
      geolClass >= 4
    ) {
      tier = "likely";
    } else if (
      (nearestWqp?.arsenic != null && nearestWqp.arsenic >= 2.0) ||
      geolClass >= 3 ||
      losingRiverOriginPct >= 15
    ) {
      tier = "possible";
    }
    const reason =
      tier === "likely"
        ? `${depthKey === "deep" ? "Deep basin-fill residence time" : isMountainFlank || geolClass >= 4 ? "Fine glacial till / bedrock margin chemistry" : "Local geothermal/volcanic arsenic signature"} elevates hardness, iron, manganese, or natural arsenic (EPA MCL 10 ug/L).`
        : tier === "possible"
          ? "Snake River volcanic sediment and carbonate gravel commonly contribute moderate hardness and low-level natural arsenic."
          : "Fast, young snowmelt-fed gravel alluvium; natural hardness common, trace arsenic generally below 2 ug/L.";
    const measuredNote =
      nearestWqp?.arsenic != null
        ? `Nearest WQP ${nearestWqp.siteType.toLowerCase()}: ${nearestWqp.arsenic.toFixed(1)} ug/L As`
        : "";
    items.push(makeConstituent("minerals", "Natural Minerals (Hardness, Iron, Arsenic)", tier, reason, measuredNote));
  }

  items.sort((a, b) => TIER_META[a.tier].rank - TIER_META[b.tier].rank);
  return items;
}

/**
 * Full hydrogeologic wastewater-share & constituent assessment for a Capture Zone analysis.
 */
export function evaluateCaptureWaterQuality({
  analysis,
  flowField = null,
  flowField3d = null,
  septicGeojson = null,
  wastewaterGapSummary = null,
  verifiedSourcesGeojson = null,
  upgradientSources = null,
  wqStationsGeojson = null,
  vplSummary = null,
  benzenePpb = null,
  depthKey = null,
} = {}) {
  if (!analysis || !analysis.valid) {
    return {
      valid: false,
      septicCounts: {
        permitted: 0,
        advanced: 0,
        unknown: 0,
        outsideGap: 0,
        total: 0,
        tier1: 0,
        tier2: 0,
        tier3: 0,
      },
      upgradientSeptics: [],
      sanitaryFacilities: [],
      industrialDrains5ak: [],
      otherContaminantSources: [],
      dilution: null,
      vadose: null,
      pctSeptic: [0, 0, 0],
      pctUic: [0, 0, 0],
      pctTotal: [0, 0, 0],
      pctConservative: [0, 0, 0],
      estNo3: [BG_NITRATE_MGL, BG_NITRATE_MGL, BG_NITRATE_MGL],
      nearestWqp: null,
      constituents: [],
      recommendedTestIds: [],
    };
  }

  const dk = String(depthKey || analysis.depthKey || "mid").toLowerCase();
  const mixCfg = DEPTH_MIX_PARAMS[dk] || DEPTH_MIX_PARAMS.mid;
  const geolClass = clamp(Number(analysis.geolClass) || 2, 1, 6);
  const neBase = POROSITY_BY_CLASS[geolClass] || 0.24;
  const neEff = dk === "deep" ? Math.min(neBase, Math.max(0.06, 0.72 * neBase)) : neBase;

  // Receptor pore velocity vPore (m/d) at receptor depth
  let vPore = (Number(analysis.speedFtDay) || 0) * FT_TO_M;
  if (flowField3d && typeof flowField3d._sampleLevelFast === "function") {
    const sc3 = new Float64Array(3);
    if (flowField3d._sampleLevelFast(mixCfg.levelIdx, analysis.lon, analysis.lat, sc3) && sc3[2] > 1e-3) {
      vPore = sc3[2] * 0.01;
    }
  } else if (!(vPore > 0) && flowField && typeof flowField.sampleAt === "function") {
    const s0 = flowField.sampleAt(analysis.lon, analysis.lat);
    if (s0 && s0.active) {
      vPore = (Number(s0.speedFtDay) || 0) * FT_TO_M * mixCfg.speedFallbackScale;
    }
  }

  const q0 = neEff * vPore;
  const rClass = RECHARGE_BY_CLASS[geolClass] || 0.00055;
  const meanAdvLengthM = Number(analysis.meanAdvLengthM) || 0;
  const rechargeFloor = rClass * clamp(meanAdvLengthM, 180, 2500);

  const qGw = [0, 0, 0];
  for (let b = 0; b < 3; b++) {
    qGw[b] = Math.max(q0 * mixCfg.bMix[b], rechargeFloor);
  }

  const dtwFt = Number(analysis.waterTableDepthFt) || 0;
  const weightAt = typeof analysis.weightAt === "function" ? analysis.weightAt : () => 0;
  const vadScratch = {
    s0: new Float64Array(6),
    s1: new Float64Array(6),
    s2: new Float64Array(6),
  };
  const srcFlowBuf = new Float64Array(6);
  const srcFlow3dBuf = new Float64Array(3);

  // Sample local Darcy flux q_k (m/d) at an upgradient source so plumes diluted in
  // high-flow valley gravel cannot artificially "un-dilute" when a capture halo
  // crosses into a low-K foothill margin (qEff = max(q0_receptor, q_source)).
  const sampleSourceDarcyMday = (sLon, sLat, fallbackG) => {
    let gSrc = fallbackG;
    let v2dScaled = 0;
    if (flowField && sampleFlowFast(flowField, sLon, sLat, srcFlowBuf)) {
      const sg = Math.round(srcFlowBuf[4]);
      if (sg >= 1 && sg <= 6) gSrc = sg;
      v2dScaled = Math.hypot(srcFlowBuf[0], srcFlowBuf[1]) * mixCfg.speedFallbackScale;
    }
    let v3d = 0;
    if (flowField3d && typeof flowField3d._sampleLevelFast === "function") {
      if (flowField3d._sampleLevelFast(mixCfg.levelIdx, sLon, sLat, srcFlow3dBuf) && srcFlow3dBuf[2] > 1e-3) {
        v3d = srcFlow3dBuf[2] * 0.01;
      }
    }
    const vSrc = Math.max(v3d, v2dScaled);
    const neB = POROSITY_BY_CLASS[gSrc] || 0.24;
    const neSrc = dk === "deep" ? Math.min(neB, Math.max(0.06, 0.72 * neB)) : neB;
    return neSrc * vSrc;
  };

  // 1. Intersect upgradient domestic septics, unknown structures, and outside-survey unsewered parcels
  const septicCounts = {
    permitted: 0,
    advanced: 0,
    unknown: 0,
    outsideGap: 0,
    total: 0,
    tier1: 0,
    tier2: 0,
    tier3: 0,
  };
  const upgradientSeptics = [];
  const qSep = [0, 0, 0];
  const qSepSol = [0, 0, 0];
  const lNSep = [0, 0, 0];

  let effectiveSeptics = 0;
  let vadFluxW = 0;
  let vadFPercFlux = 0;
  let vadFEtFlux = 0;
  let vadLagYrFlux = 0;
  const vadNFlux = [0, 0, 0];
  let vadKindW = 0;
  let vadFPercKind = 0;
  let vadFEtKind = 0;
  let vadLagYrKind = 0;
  const vadNKind = [0, 0, 0];
  let shallow15Count = 0;
  let mid50Count = 0;
  let deep50Count = 0;
  let shallowT1Count = 0;
  let bedrockT1Count = 0;
  let bactScore = 0;

  const addTier = (tier) => {
    if (tier === 1) septicCounts.tier1++;
    else if (tier === 2) septicCounts.tier2++;
    else if (tier === 3) septicCounts.tier3++;
  };

  const accumulateSeptic = (sLon, sLat, hit, w, kindW, nCredit, treatment, fallbackDtw) => {
    const vd = computeSepticVadoseDelivery(
      {
        flowField,
        lon: sLon,
        lat: sLat,
        fallbackDtwFt: fallbackDtw,
        fallbackGeolClass: geolClass,
        treatment,
      },
      vadScratch
    );

    let qRawMid = 0;
    if (w > 0) {
      const qSrc = sampleSourceDarcyMday(sLon, sLat, vd.geolClass);
      const qEff = Math.max(q0, qSrc);
      for (let b = 0; b < 3; b++) {
        const qGwSep = Math.max(qEff * mixCfg.bMix[b], rechargeFloor);
        const scale = qGwSep > 0 ? qGw[b] / qGwSep : 1.0;
        const qRaw =
          DOMESTIC_FLOW_GPD[b] *
          GPD_TO_M3D *
          w *
          mixCfg.gammaSurf[b] *
          kindW[b] *
          POST_2018_GAP_MULT[b];
        if (b === 1) qRawMid = qRaw * scale;
        const qSol = qRaw * vd.fPerc[b] * scale;
        const qWat = qSol * vd.fEt;
        qSep[b] += qWat;
        qSepSol[b] += qSol;
        lNSep[b] += qSol * SEPTIC_RAW_N_MGL * vd.fVadN[b] * nCredit;
      }
    }

    if (qRawMid > 0) {
      vadFluxW += qRawMid;
      vadFPercFlux += qRawMid * vd.fPerc[1];
      vadFEtFlux += qRawMid * vd.fEt;
      vadLagYrFlux += qRawMid * vd.tVadYr;
      for (let b = 0; b < 3; b++) vadNFlux[b] += qRawMid * vd.fVadN[b];
    }
    const kw = kindW[1];
    vadKindW += kw;
    vadFPercKind += kw * vd.fPerc[1];
    vadFEtKind += kw * vd.fEt;
    vadLagYrKind += kw * vd.tVadYr;
    for (let b = 0; b < 3; b++) vadNKind[b] += kw * vd.fVadN[b];

    effectiveSeptics += vd.fPerc[1] * kw;
    if (vd.dtwFt <= 15) shallow15Count++;
    else if (vd.dtwFt < 50) mid50Count++;
    else deep50Count++;

    if (hit.tier === 1) {
      if (vd.dtwFt <= 15 || (vd.geolClass === 6 && vd.dtwFt <= 45)) {
        shallowT1Count++;
      }
      if (vd.geolClass === 6 && vd.dtwFt <= 45) {
        bedrockT1Count++;
      }
    }

    if (hit.tier === 1 || hit.tier === 2) {
      const travelDays = Number.isFinite(hit.travelDays)
        ? hit.travelDays
        : hit.tier === 1
          ? 180
          : 900;
      bactScore +=
        vd.bactVad *
        Math.exp(-(travelDays + vd.tVadBactDays) / 45.0) *
        kw *
        (vd.geolClass === 6 ? 1.4 : 1.0) *
        mixCfg.gammaSurf[1];
    }
  };

  if (septicGeojson && Array.isArray(septicGeojson.features)) {
    for (const feat of septicGeojson.features) {
      const geom = feat?.geometry;
      if (!geom || geom.type !== "Point" || !Array.isArray(geom.coordinates) || geom.coordinates.length < 2) {
        continue;
      }
      const p = feat.properties || {};
      const isPermitted = Boolean(p.septic);
      const treatment = String(p.treatment || "");
      const isUnknown = !isPermitted && treatment === "Unknown";
      if (!isPermitted && !isUnknown) continue;

      const sLon = Number(geom.coordinates[0]);
      const sLat = Number(geom.coordinates[1]);
      const hit = analysis.classifyPoint(sLon, sLat);
      if (!hit || !hit.inZone) continue;

      const w = weightAt(sLon, sLat);
      if (isPermitted) {
        const isAdv = treatment === "Advanced_Treatment";
        const nCredit = isAdv ? 0.5 : 1.0;
        septicCounts.permitted++;
        if (isAdv) septicCounts.advanced++;
        addTier(hit.tier);
        upgradientSeptics.push({ lon: sLon, lat: sLat, tier: hit.tier, kind: "permitted" });
        accumulateSeptic(sLon, sLat, hit, w, PERMITTED_WEIGHTS, nCredit, treatment, dtwFt);
      } else {
        septicCounts.unknown++;
        addTier(hit.tier);
        upgradientSeptics.push({ lon: sLon, lat: sLat, tier: hit.tier, kind: "unknown" });
        accumulateSeptic(sLon, sLat, hit, w, UNKNOWN_WEIGHTS, 1.0, treatment, dtwFt);
      }
    }
  }

  const outsidePts = wastewaterGapSummary?.outside_gap_points;
  if (Array.isArray(outsidePts)) {
    for (let i = 0; i < outsidePts.length; i++) {
      const pt = outsidePts[i];
      if (!Array.isArray(pt) || pt.length < 2) continue;
      const sLon = Number(pt[0]);
      const sLat = Number(pt[1]);
      const hit = analysis.classifyPoint(sLon, sLat);
      if (!hit || !hit.inZone) continue;

      septicCounts.outsideGap++;
      addTier(hit.tier);
      upgradientSeptics.push({ lon: sLon, lat: sLat, tier: hit.tier, kind: "outside_gap" });
      const w = weightAt(sLon, sLat);
      const ptFallbackDtw = pt.length >= 6 && pt[5] != null && Number.isFinite(Number(pt[5]))
        ? Number(pt[5])
        : dtwFt;
      accumulateSeptic(sLon, sLat, hit, w, OUTSIDE_GAP_WEIGHTS, 1.0, "", ptFallbackDtw);
    }
  }

  septicCounts.total = septicCounts.permitted + septicCounts.unknown + septicCounts.outsideGap;

  let meanFPerc;
  let meanFEt;
  let avgVadoseLagYr;
  let vadoseNMean;
  if (vadFluxW > 0) {
    meanFPerc = vadFPercFlux / vadFluxW;
    meanFEt = vadFEtFlux / vadFluxW;
    avgVadoseLagYr = vadLagYrFlux / vadFluxW;
    vadoseNMean = [vadNFlux[0] / vadFluxW, vadNFlux[1] / vadFluxW, vadNFlux[2] / vadFluxW];
  } else if (vadKindW > 0) {
    meanFPerc = vadFPercKind / vadKindW;
    meanFEt = vadFEtKind / vadKindW;
    avgVadoseLagYr = vadLagYrKind / vadKindW;
    vadoseNMean = [vadNKind[0] / vadKindW, vadNKind[1] / vadKindW, vadNKind[2] / vadKindW];
  } else {
    const recVd = computeSepticVadoseDelivery(
      { flowField, lon: analysis.lon, lat: analysis.lat, fallbackDtwFt: dtwFt, fallbackGeolClass: geolClass },
      vadScratch
    );
    meanFPerc = recVd.fPerc[1];
    meanFEt = recVd.fEt;
    avgVadoseLagYr = recVd.tVadYr;
    vadoseNMean = recVd.fVadN;
  }

  const vadose = {
    effectiveSeptics,
    deliveryPct: meanFPerc * 100,
    divertPct: (1 - meanFPerc) * 100,
    etLossPct: (1 - meanFEt) * 100,
    avgVadoseLagYr,
    vadoseNMean,
    shallow15Count,
    mid50Count,
    deep50Count,
    shallowT1Count,
    bedrockT1Count,
    bactScore,
  };

  // 2. Partition upgradient regulatory sources (sanitary UIC/WWTP vs 5A/5K industrial vs other contaminants)
  const sourceEntries = [];
  if (upgradientSources && (Array.isArray(upgradientSources.activeSources) || Array.isArray(upgradientSources.mitigatedSources))) {
    const all = [
      ...(upgradientSources.activeSources || []),
      ...(upgradientSources.mitigatedSources || []),
    ];
    for (const s of all) {
      const p = s.feature?.properties || s;
      sourceEntries.push({
        props: {
          ...p,
          id: s.id ?? p.id,
          name: s.name ?? p.name,
          category: s.category ?? p.category,
          source_type: p.source_type ?? s.sourceType,
          status: p.status ?? s.status,
          load_tier: p.load_tier ?? s.loadTier,
          subtype: p.subtype ?? s.subtype,
          n_wells_merged: p.n_wells_merged ?? s.nWellsMerged,
          permit_no: p.permit_no ?? s.permitNo,
          isResolved: s.isResolved,
        },
        lon: Number(s.lon),
        lat: Number(s.lat),
        tier: s.tier,
        travelDays: s.travelDays,
        distanceMi: s.distanceMi,
        weight: Number.isFinite(Number(s.weight)) ? Number(s.weight) : weightAt(Number(s.lon), Number(s.lat)),
      });
    }
  } else if (verifiedSourcesGeojson && Array.isArray(verifiedSourcesGeojson.features)) {
    for (const feat of verifiedSourcesGeojson.features) {
      const geom = feat?.geometry;
      if (!geom || geom.type !== "Point" || !Array.isArray(geom.coordinates) || geom.coordinates.length < 2) {
        continue;
      }
      const sLon = Number(geom.coordinates[0]);
      const sLat = Number(geom.coordinates[1]);
      const hit = analysis.classifyPoint(sLon, sLat);
      if (!hit || !hit.inZone) continue;
      sourceEntries.push({
        props: feat.properties || {},
        lon: sLon,
        lat: sLat,
        tier: hit.tier,
        travelDays: hit.travelDays,
        distanceMi: hit.distanceMi,
        weight: weightAt(sLon, sLat),
      });
    }
  }

  const sanitaryFacilities = [];
  const industrialDrains5ak = [];
  const otherContaminantSources = [];
  const sourceFlags = {
    pfasCount: 0,
    ecoliEventCount: 0,
    ecoliEventTier1: 0,
    openLustCount: 0,
    openLustTier1: 0,
    resolvedLustCount: 0,
    ustCount: 0,
    vrpCount: 0,
    vrpTier12: 0,
    golfCount: 0,
    hatcheryCount: 0,
  };
  let hasMunicipalWastewater = false;
  let directBactUicT1 = false;

  const qUic = [0, 0, 0];
  const qUicSol = [0, 0, 0];
  const lNUic = [0, 0, 0];

  for (const item of sourceEntries) {
    const p = item.props;
    const wwClass = classifyWastewaterSource(p);
    if (String(p.id || "") === "wypdes_WY0000019") {
      sourceFlags.hatcheryCount++;
    }
    if (wwClass === "uic_5d" || wwClass === "wwtp_seepage" || wwClass === "comm_septic_uic") {
      if (wwClass === "uic_5d" || wwClass === "wwtp_seepage") {
        hasMunicipalWastewater = true;
      }
      const fac = getFacilitySpec(p, wwClass);
      const w = item.weight > 0 ? item.weight : weightAt(item.lon, item.lat);
      const qFacMid = fac && w > 0 ? fac.flowGpd[1] * GPD_TO_M3D : 0;
      let facVd = null;
      if (wwClass === "comm_septic_uic") {
        facVd = computeSepticVadoseDelivery(
          {
            flowField,
            lon: item.lon,
            lat: item.lat,
            fallbackDtwFt: dtwFt,
            fallbackGeolClass: geolClass,
          },
          vadScratch
        );
      }
      if (item.tier === 1) {
        if (wwClass === "wwtp_seepage" || wwClass === "uic_5d") {
          directBactUicT1 = true;
        } else if (wwClass === "comm_septic_uic" && facVd && facVd.dtwFt <= 15) {
          directBactUicT1 = true;
        }
      }
      if (fac && w > 0) {
        const qSrcFac = sampleSourceDarcyMday(item.lon, item.lat, facVd ? facVd.geolClass : geolClass);
        const qEffFac = Math.max(q0, qSrcFac);
        const gammaFac = fac.isDeep5D ? mixCfg.gammaDeep5D : mixCfg.gammaSurf;
        for (let b = 0; b < 3; b++) {
          const bFac = Math.max(mixCfg.bMix[b], fac.screenM);
          const qGwFac = Math.max(qEffFac * bFac, rechargeFloor);
          const scaleFac = qGwFac > 0 ? qGw[b] / qGwFac : 1.0;
          const qRaw = fac.flowGpd[b] * GPD_TO_M3D * w * gammaFac[b] * scaleFac;
          if (facVd) {
            const qFacSol = qRaw * facVd.fPerc[b];
            const qFacWat = qFacSol * facVd.fEt;
            qUic[b] += qFacWat;
            qUicSol[b] += qFacSol;
            lNUic[b] += qFacSol * fac.effluentN[b];
          } else {
            qUic[b] += qRaw;
            qUicSol[b] += qRaw;
            lNUic[b] += qRaw * fac.effluentN[b];
          }
        }
      }
      sanitaryFacilities.push({
        id: String(p.id || ""),
        name: String(p.name || fac?.label || "Sanitary Injection Facility"),
        wwClass,
        tier: item.tier,
        flowGpdMid: fac ? fac.flowGpd[1] : 0,
        effluentNMid: fac ? fac.effluentN[1] : 0,
        screenM: fac ? fac.screenM : 6,
        qFacM3dMid: qFacMid,
        weight: w,
      });
    } else if (wwClass === "industrial_drain_5ak") {
      industrialDrains5ak.push({
        id: String(p.id || ""),
        name: String(p.name || "Industrial / Stormwater UIC Drain"),
        subtype: String(p.subtype || p.source_type || ""),
        status: String(p.status || ""),
        tier: item.tier,
      });
    } else if (wwClass === "other_contaminant") {
      const st = String(p.source_type || "").toLowerCase();
      const cat = String(p.category || "").toLowerCase();
      if (st === "pfas_afff_source" || cat === "pfas") sourceFlags.pfasCount++;
      else if (st === "ecoli_event" || cat === "ecoli_event") {
        sourceFlags.ecoliEventCount++;
        if (item.tier === 1) sourceFlags.ecoliEventTier1++;
      } else if (st === "lust_open" || cat === "lust_open") {
        sourceFlags.openLustCount++;
        if (item.tier === 1) sourceFlags.openLustTier1++;
      } else if (st === "lust_resolved" || cat === "lust_resolved") sourceFlags.resolvedLustCount++;
      else if (st === "ust_facility" || cat === "ust") sourceFlags.ustCount++;
      else if (st === "vrp_site" || cat === "vrp") {
        sourceFlags.vrpCount++;
        if (item.tier === 1 || item.tier === 2) sourceFlags.vrpTier12++;
      } else if (st === "golf_course" || cat === "golf") sourceFlags.golfCount++;
      otherContaminantSources.push({
        id: String(p.id || ""),
        name: String(p.name || "Regulatory Site"),
        sourceType: st || cat,
        tier: item.tier,
      });
    }
  }

  // 3. Combine fluxes & compute 3-bound [Low, Mid, High] percentages & nitrate
  const pctSeptic = [0, 0, 0];
  const pctUic = [0, 0, 0];
  const pctTotal = [0, 0, 0];
  const pctConservative = [0, 0, 0];
  const estNo3 = [BG_NITRATE_MGL, BG_NITRATE_MGL, BG_NITRATE_MGL];

  for (let b = 0; b < 3; b++) {
    const qTot = qGw[b] + qSep[b] + qUic[b];
    if (qTot > 0) {
      pctSeptic[b] = Math.min(95, (100 * qSep[b]) / qTot);
      pctUic[b] = Math.min(95, (100 * qUic[b]) / qTot);
      pctTotal[b] = Math.min(95, (100 * (qSep[b] + qUic[b])) / qTot);
      pctConservative[b] = Math.min(95, (100 * (qSepSol[b] + qUicSol[b])) / qTot);
      estNo3[b] = BG_NITRATE_MGL + (lNSep[b] + lNUic[b]) / qTot;
    }
  }
  ensureMonotonic3(pctSeptic);
  ensureMonotonic3(pctUic);
  ensureMonotonic3(pctTotal);
  ensureMonotonic3(pctConservative);
  ensureMonotonic3(estNo3);

  const qGwMid = qGw[1];
  const qWwMid = qSep[1] + qUic[1];
  let regimeId = "low";
  let regimeLabel = "Low-Flow Hillside / Margin";
  let regimeTone = "terracotta";
  if (qGwMid >= 6.0) {
    regimeId = "high";
    regimeLabel = "High-Flow Valley Gravel";
    regimeTone = "moss";
  } else if (qGwMid >= 1.2) {
    regimeId = "moderate";
    regimeLabel = "Moderate Fan / Bench";
    regimeTone = "amber";
  }

  const dilutionRatio = qWwMid > 1e-6 ? Math.round(qGwMid / qWwMid) : null;

  // 4. Nearest public WQP groundwater station within 2 km
  const nearestWqp = findNearestWqpStation(wqStationsGeojson, analysis.lon, analysis.lat, 2000);

  // 5. Score 7 constituent likelihoods
  const constituents = scoreConstituentLikelihoods({
    estNo3,
    pctTotal,
    pctConservative,
    pctUic,
    septicCounts,
    vadose,
    bactScore,
    directBactUicT1,
    sanitaryUicCount: sanitaryFacilities.length,
    hasMunicipalWastewater,
    industrialDrain5akCount: industrialDrains5ak.length,
    sourceFlags,
    waterTableDepthFt: dtwFt,
    depthKey: dk,
    geolClass,
    isMountainFlank: Boolean(analysis.isMountainFlank),
    losingRiverOriginPct: Number(analysis.losingRiverOriginPct) || 0,
    vplSummary,
    benzenePpb,
    nearestWqp,
  });

  const recommendedTestIds = constituents
    .filter((c) => c.tier === "likely" || c.tier === "possible")
    .map((c) => c.id);

  return {
    valid: true,
    depthKey: dk,
    septicCounts,
    upgradientSeptics,
    sanitaryFacilities,
    industrialDrains5ak,
    otherContaminantSources,
    sourceFlags,
    vadose,
    dilution: {
      geolClass,
      neEff,
      vPoreMday: vPore,
      q0Mday: q0,
      bMixM: mixCfg.bMix,
      rechargeFloorM2d: rechargeFloor,
      qGwM2d: qGw,
      qSepM2d: qSep,
      qSepSolM2d: qSepSol,
      qUicM2d: qUic,
      qUicSolM2d: qUicSol,
      meanAdvLengthM,
      riverAttenPct: Number(analysis.riverAttenPct) || 0,
      regimeId,
      regimeLabel,
      regimeTone,
      dilutionRatio,
      dtwFt,
      vadoseN: vadose.vadoseNMean,
      pctConservative,
    },
    pctSeptic,
    pctUic,
    pctTotal,
    pctConservative,
    estNo3,
    vplSummary: vplSummary || null,
    nearestWqp,
    constituents,
    recommendedTestIds,
  };
}
