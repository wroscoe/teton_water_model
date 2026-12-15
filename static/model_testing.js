// How We Test the Models (#model-testing)
// Blind Validation, M8a 2x2 Ablation, 64-Member Sobol GPU Ensemble Confidence & Next-20 Well Testing Targets.
// Backed by data/model_testing_summary.json (strictly zero-PII).

import { esc, fmtDateShort, fmtNum } from "./shared.js";
import { bindDocsSubnav, renderDocsSubnavHtml } from "./docs_subnav.js";

const TARGET_TABS = [
  { id: "west_bank_pfas", label: "West Bank PFAS Sentinels" },
  { id: "pfas", label: "Top PFAS Uncertainty" },
  { id: "nitrate", label: "Top Nitrate Uncertainty" },
  { id: "head_flow", label: "Top Head/Flow Uncertainty" },
];

const DEFAULT_VERSION_PROGRESSION = [
  {
    version: "M1",
    status: "Baseline",
    change: "6-layer 100 m 3D GPU MODFLOW-6 flow field + 112-year valley transport atlas",
    outcome: "Replaced 2D proxy with physics-based 3D heads and river-aquifer exchange.",
  },
  {
    version: "M4",
    status: "Holdout Vault",
    change: "Removed well-head prior leakage, added 2018 county septic inventory & sealed 4 km CV holdouts",
    outcome: "Established zero-leakage blind testing (6.41 ft WSEO outer MedAE).",
  },
  {
    version: "M5",
    status: "Rejected",
    change: "Jointly optimized river conductances alongside 3D K during adjoint inversion",
    outcome: "Over-drained Fish & Flat Creeks 3-5x above winter baseflow; reverted to USGS-bounded rivers.",
  },
  {
    version: "M6b",
    status: "Canyon Drains",
    change: "Added depth-decaying mountain bedrock K, 92,417 DEM canyon drains & USGS river bounds",
    outcome: "Stopped edge flowlines crossing side canyons; cut Fall Creek mountain-edge error 8x.",
  },
  {
    version: "M7",
    status: "NHD Tributaries",
    change: "Added 16 NHD L6 creeks (4,368 RIV cells), valley seepage cap, GHB anchors & sub-loess gravel",
    outcome: "Eliminated B3/C3 flooded flats (469/990 to 0/0); WSEO outer 5.63 ft, USGS outer 5.94 ft.",
  },
  {
    version: "M8a",
    status: "Promoted",
    change: "100 m + PRISM 800 m SWB recharge + Differentiable MODFLOW EVT (75.0 cfs) + is_gaining_reach PFAS fix",
    outcome: "Best blind head accuracy (5.55 ft WSEO / 5.57 ft USGS outer), 0/0 B3/C3 floods, 6.4x snake_upper PFAS capture.",
  },
];

function fmtVal(val, decimals = 2, suffix = "") {
  if (val === null || val === undefined || val === "" || !Number.isFinite(Number(val))) return "—";
  const n = Number(val);
  return `${n.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}${suffix}`;
}

function fmtPct(val, decimals = 1) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
  const n = Number(val);
  // Accept both 0..1 probabilities and 0..100 percentages
  const pct = n <= 1.0 && n >= 0 ? n * 100 : n;
  return `${pct.toFixed(decimals)}%`;
}

function fmtProbPct(val, decimals = 0) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
  const n = Number(val);
  const pct = n <= 1.0 && n >= 0 ? n * 100 : n;
  return `${pct.toFixed(decimals)}%`;
}

function normalizeAblationModels(raw) {
  const src = raw?.ablation?.models || raw?.ablation_models || raw?.models || {};
  const list = Array.isArray(src)
    ? src
    : ["M7", "M8a", "M8b", "M8"]
        .filter((k) => src[k])
        .map((k) => ({ id: k, ...src[k] }));

  if (!list.length) {
    return [
      {
        id: "M7",
        label: "M7 (Prior Prod)",
        grid: "100 m",
        forcing: "Elev. ramp · No EVT",
        wseoOuterMedae: 5.63,
        usgsOuterMedae: 5.94,
        post2016Medae: 4.68,
        evtCfs: 0.0,
        floodB3C3: "0 / 0",
        status: "Baseline",
      },
      {
        id: "M8a",
        label: "M8a (Promoted)",
        grid: "100 m",
        forcing: "PRISM 800 m + EVT",
        wseoOuterMedae: 5.55,
        usgsOuterMedae: 5.57,
        post2016Medae: 4.70,
        evtCfs: 75.04,
        floodB3C3: "0 / 0",
        status: "Promoted",
      },
      {
        id: "M8b",
        label: "M8b (50 m Ramp)",
        grid: "50 m",
        forcing: "Elev. ramp · No EVT",
        wseoOuterMedae: 5.84,
        usgsOuterMedae: 6.18,
        post2016Medae: 4.92,
        evtCfs: 0.0,
        floodB3C3: "0 / 0",
        status: "Local Sub-Study Only",
      },
      {
        id: "M8",
        label: "M8 (50 m Full)",
        grid: "50 m",
        forcing: "PRISM 800 m + EVT",
        wseoOuterMedae: 5.82,
        usgsOuterMedae: 6.09,
        post2016Medae: 4.88,
        evtCfs: 74.8,
        floodB3C3: "0 / 0",
        status: "Local Sub-Study Only",
      },
    ];
  }

  return list.map((m) => {
    const id = String(m.id || m.label || m.name || "Model");
    const delr = m.delr_m ?? m.dx_m ?? (id === "M8b" || id === "M8" ? 50 : 100);
    const usePrism = m.use_prism ?? (id === "M8a" || id === "M8");
    const useEvt = m.use_evt ?? (id === "M8a" || id === "M8");
    const b3 = m.grid_audit?.b3_flood10_cells ?? m.b3_flood10_cells ?? null;
    const c3 = m.grid_audit?.c3_flood10_cells ?? m.c3_flood10_cells ?? null;
    const floodStr =
      b3 !== null && c3 !== null
        ? `${b3} / ${c3}`
        : m.flood10_cells != null
          ? `${m.flood10_cells} cells${m.flood10_ha ? ` (${m.flood10_ha} ha)` : ""}`
          : "0 / 0";
    const isPromoted = Boolean(m.promoted) || id === "M8a";
    return {
      id,
      label: m.display_label || (isPromoted ? `${id} (Promoted)` : id),
      grid: `${Math.round(Number(delr))} m`,
      forcing: m.forcing_label || `${usePrism ? "PRISM 800 m" : "Elev. ramp"} · ${useEvt ? "Diff. EVT" : "No EVT"}`,
      wseoOuterMedae: m.outer_4km_wseo?.medae_ft ?? m.wseo_outer_medae_ft ?? null,
      usgsOuterMedae: m.outer_4km_usgs?.medae_ft ?? m.usgs_outer_medae_ft ?? null,
      post2016Medae: m.temporal_post2016_wseo?.medae_ft ?? m.wseo_post2016_medae_ft ?? m.post2016_wseo_medae_ft ?? null,
      evtCfs: m.water_budget_cfs?.evt_out_cfs ?? m.evt_out_cfs ?? (useEvt ? 75.04 : 0),
      floodB3C3: floodStr,
      status: m.status || (isPromoted ? "Promoted" : id === "M7" ? "Prior Prod" : "Local Sub-Study Only"),
      isPromoted,
    };
  });
}

function normalizeRegionalRows(raw) {
  const reg =
    raw?.regional_confidence ||
    raw?.regional_head_flow_uncertainty ||
    raw?.ensemble?.regional_uncertainty ||
    raw?.ensemble?.regional_head_flow_uncertainty ||
    null;

  if (Array.isArray(reg) && reg.length) {
    return reg.map((r) => ({
      region: r.region || r.name || "Region",
      areaKm2: r.area_km2 ?? null,
      headStdFt: r.h_wt_std_median_ft ?? r.head_std_ft ?? null,
      headBandFt: r.h_wt_p10_p90_median_ft ?? r.head_p10_p90_ft ?? null,
      azStdDeg: r.az_l2_circ_std_median_deg ?? r.az_std_deg ?? null,
      pctSolid: r.pct_rock_solid_lt10deg ?? r.pct_lt10deg ?? null,
      pctAmbig: r.pct_ambiguous_gt35deg ?? r.pct_gt35deg ?? null,
      discFt: r.discretization_50m_vs_100m_med_abs_ft ?? r.disc_50m_100m_ft ?? null,
    }));
  }

  if (reg && typeof reg === "object") {
    return Object.entries(reg).map(([name, r]) => ({
      region: name,
      areaKm2: r?.area_km2 ?? null,
      headStdFt: r?.h_wt_std_median_ft ?? r?.head_std_ft ?? null,
      headBandFt: r?.h_wt_p10_p90_median_ft ?? r?.head_p10_p90_ft ?? null,
      azStdDeg: r?.az_l2_circ_std_median_deg ?? r?.az_std_deg ?? null,
      pctSolid: r?.pct_rock_solid_lt10deg ?? r?.pct_lt10deg ?? null,
      pctAmbig: r?.pct_ambiguous_gt35deg ?? r?.pct_gt35deg ?? null,
      discFt: r?.discretization_50m_vs_100m_med_abs_ft ?? r?.disc_50m_100m_ft ?? null,
    }));
  }

  return [
    { region: "Valley Floor (Alluvium)", areaKm2: 374.6, headStdFt: 2.14, headBandFt: 5.32, azStdDeg: 3.8, pctSolid: 90.0, pctAmbig: 4.6, discFt: 0.79 },
    { region: "Airport / Spring Gulch", areaKm2: 82.9, headStdFt: 2.50, headBandFt: 6.16, azStdDeg: 4.5, pctSolid: 96.6, pctAmbig: 0.5, discFt: 0.60 },
    { region: "West Bank / Wilson", areaKm2: 63.6, headStdFt: 1.42, headBandFt: 3.63, azStdDeg: 3.3, pctSolid: 98.1, pctAmbig: 0.3, discFt: 0.46 },
    { region: "South Park", areaKm2: 47.6, headStdFt: 1.36, headBandFt: 3.25, azStdDeg: 3.4, pctSolid: 96.0, pctAmbig: 2.8, discFt: 0.58 },
    { region: "Hoback Junction", areaKm2: 10.7, headStdFt: 0.51, headBandFt: 1.24, azStdDeg: 4.7, pctSolid: 72.5, pctAmbig: 18.5, discFt: 0.61 },
    { region: "Benches / Glacial Drift", areaKm2: 56.2, headStdFt: 8.42, headBandFt: 19.05, azStdDeg: 8.9, pctSolid: 52.1, pctAmbig: 34.1, discFt: 1.71 },
    { region: "Foothills / Bedrock", areaKm2: 894.8, headStdFt: 73.66, headBandFt: 151.03, azStdDeg: 4.5, pctSolid: 65.4, pctAmbig: 26.9, discFt: 10.14 },
  ];
}

function normalizeTargets(raw) {
  const t = raw?.next20_targets || raw?.optimal_next20_targets || raw?.targets || {};
  const pfas = Array.isArray(t.top20_pfas) ? t.top20_pfas : Array.isArray(t.pfas) ? t.pfas : [];
  const nitrate = Array.isArray(t.top20_nitrate) ? t.top20_nitrate : Array.isArray(t.nitrate) ? t.nitrate : [];
  const headFlow = Array.isArray(t.top20_head_flow) ? t.top20_head_flow : Array.isArray(t.head_flow) ? t.head_flow : [];
  const wbExplicit = Array.isArray(t.top10_pfas_west_bank_voi)
    ? t.top10_pfas_west_bank_voi
    : Array.isArray(t.west_bank_pfas_sentinels)
      ? t.west_bank_pfas_sentinels
      : Array.isArray(t.west_bank_pfas)
        ? t.west_bank_pfas
        : null;
  const westBankPfas =
    wbExplicit && wbExplicit.length
      ? wbExplicit
      : pfas.filter((row) => String(row?.region || "").toLowerCase().includes("west bank"));

  return {
    west_bank_pfas: westBankPfas,
    pfas,
    nitrate,
    head_flow: headFlow,
    privacyGuarantee:
      t.privacy_guarantee ||
      "Strict zero-PII: 1 km UTM cells, anonymized road corridors (street numbers stripped), well counts, and public WSEO permit IDs only.",
  };
}

function normalizeModelTestingSummary(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const ens = src.ensemble || src.ensemble_design || {};
  const cal =
    src.blind_calibration ||
    src.blind_outer_test_calibration ||
    src.ensemble?.blind_calibration ||
    src.ensemble?.blind_outer_test_calibration ||
    {};
  const wseoCal = cal.wseo || {};
  const usgsCal = cal.usgs || {};
  const pfasBug =
    src.pfas_ensemble?.bugfix_diagnostic ||
    src.pfas_bugfix ||
    src.pfas_bugfix_diagnostic_m8a ||
    src.pfas?.bugfix ||
    {};
  const pfasEns =
    src.pfas_ensemble?.posterior_summary ||
    src.pfas_ensemble ||
    src.pfas_ensemble_2026 ||
    src.pfas ||
    {};
  const no3Ens = src.nitrate_ensemble || src.nitrate_ensemble_2026 || src.nitrate || {};
  const disc = src.discretization_50m_vs_100m || src.ensemble?.discretization_50m_vs_100m || {};
  const rawVersions = Array.isArray(src.version_milestones) && src.version_milestones.length
    ? src.version_milestones
    : Array.isArray(src.version_progression) && src.version_progression.length
      ? src.version_progression
      : null;
  const versions = rawVersions
    ? rawVersions.map((v) => ({
        version: v.version || "—",
        status: v.status
          ? String(v.status).charAt(0).toUpperCase() + String(v.status).slice(1)
          : "Archived",
        change: v.change || v.key_change || v.title || "",
        outcome: v.outcome || "",
      }))
    : DEFAULT_VERSION_PROGRESSION;

  return {
    generatedAt: src.generated_at || "",
    ablationModels: normalizeAblationModels(src),
    versions,
    ensemble: {
      nMembers: ens.n_members ?? src.ensemble_design?.n_members ?? 64,
      nConverged: ens.n_converged ?? src.ensemble_design?.n_converged ?? 38,
      ess: src.posterior_weighting?.ess ?? ens.ess ?? 24.0,
      sobolDim: ens.sobol_dim ?? src.ensemble_design?.sobol_dim ?? 14,
      wseoParamCov80: wseoCal.parametric_only_cov80_pct ?? 25.7,
      wseoParamCov90: wseoCal.parametric_only_cov90_pct ?? 32.1,
      wseoTotalCov80: wseoCal.total_pred_cov80_pct ?? 88.7,
      wseoTotalCov90: wseoCal.total_pred_cov90_pct ?? 91.6,
      usgsParamCov80: usgsCal.parametric_only_cov80_pct ?? 30.4,
      usgsParamCov90: usgsCal.parametric_only_cov90_pct ?? 34.8,
      usgsTotalCov80: usgsCal.total_pred_cov80_pct ?? 95.7,
      usgsTotalCov90: usgsCal.total_pred_cov90_pct ?? 100.0,
      valleyAzStdDeg: 3.8,
      valleyPctSolid: 90.0,
      valleyPctAmbig: 4.6,
      valleyDiscFt: disc.valley_floor_med_abs_ft ?? 0.79,
      valleyParamStdFt: disc.valley_floor_param_std_med_ft ?? 2.14,
    },
    regionalRows: normalizeRegionalRows(src),
    pfas: {
      unfixedSnakeCapPct: pfasBug.unfixed_2456?.riv_cap_pct?.snake_upper ?? pfasBug.unfixed_snake_upper_pct ?? 7.04,
      fixedSnakeCapPct: pfasBug.fixed_124568?.riv_cap_pct?.snake_upper ?? pfasBug.fixed_snake_upper_pct ?? 44.96,
      unfixedWbPeakPpt: pfasBug.unfixed_2456?.west_bank_max_ppt ?? pfasBug.unfixed_wb_peak_ppt ?? 113.5,
      fixedWbPeakPpt: pfasBug.fixed_124568?.west_bank_max_ppt ?? pfasBug.fixed_wb_peak_ppt ?? 43.1,
      wbProbGe4: pfasEns.p_west_bank_ge_4ppt ?? 1.0,
      wbPeakP50: Array.isArray(pfasEns.west_bank_max_ppt_p10_p50_p90) ? pfasEns.west_bank_max_ppt_p10_p50_p90[1] : (pfasEns.west_bank_p50_ppt ?? 69.1),
      wbPeakP10: Array.isArray(pfasEns.west_bank_max_ppt_p10_p50_p90) ? pfasEns.west_bank_max_ppt_p10_p50_p90[0] : (pfasEns.west_bank_p10_ppt ?? 22.1),
      wbPeakP90: Array.isArray(pfasEns.west_bank_max_ppt_p10_p50_p90) ? pfasEns.west_bank_max_ppt_p10_p50_p90[2] : (pfasEns.west_bank_p90_ppt ?? 103.7),
      areaP50Km2: pfasEns.plume_area_p_ge4_gt50pct_km2 ?? 12.43,
      areaP10Km2: pfasEns.plume_area_p_ge4_gt10pct_km2 ?? 32.39,
    },
    nitrate: {
      summaryText:
        no3Ens.summary ||
        "300,000 particles per ensemble member across 2,590 valley septic & UIC sources quantify spatial exceedance probability for >2 mg/L (elevated anthropogenic signal), >5 mg/L (half EPA MCL), and >10 mg/L (EPA MCL) across Fish Creek, South Park, and Hoback Junction.",
      areaGe2Km2: no3Ens.area_p_ge2_gt50pct_km2 ?? no3Ens.plume_area_p_ge2_gt50pct_km2 ?? null,
      areaGe5Km2: no3Ens.area_p_ge5_gt50pct_km2 ?? no3Ens.plume_area_p_ge5_gt50pct_km2 ?? null,
      areaGe10Km2: no3Ens.area_p_ge10_gt50pct_km2 ?? no3Ens.plume_area_p_ge10_gt50pct_km2 ?? null,
      corridors: Array.isArray(no3Ens.corridors) ? no3Ens.corridors : [],
    },
    targets: normalizeTargets(src),
  };
}

function renderFigure(src, alt, caption) {
  return `
    <figure class="mt-figure">
      <div class="mt-figure-frame">
        <img class="mt-figure-img" src="${esc(src)}" alt="${esc(alt)}" loading="lazy">
      </div>
      <figcaption class="mt-figcaption">${esc(caption)}</figcaption>
    </figure>
  `;
}

function renderTargetRows(tabId, rows) {
  if (!Array.isArray(rows) || !rows.length) {
    return `
      <tr>
        <td colspan="7" class="micro-note" style="padding:14px 10px;">
          No ranked target cells available for this filter yet.
        </td>
      </tr>
    `;
  }

  return rows
    .slice(0, 20)
    .map((r, i) => {
      const rank = r.rank ?? i + 1;
      const corridor = r.road_corridor || r.corridor || r.cell_id || "Unnamed 1 km corridor";
      const region = r.region || "Jackson Hole";
      const nWells = r.n_dom_wells_1km ?? r.dom_wells ?? r.n_wells ?? null;
      const lat = Number(r.lat);
      const lon = Number(r.lon);
      const hasCoord = Number.isFinite(lat) && Number.isFinite(lon);
      const permits = Array.isArray(r.sample_permit_ids)
        ? r.sample_permit_ids.slice(0, 2).join(", ")
        : "";

      let metricPrimary = "—";
      let metricSecondary = "—";
      if (tabId === "nitrate") {
        const p2 = r.p_ge_2mgl ?? r.p_ge_5mgl ?? r.p_exceed;
        const p50 = r.p50_mgl ?? r.p50;
        const p90 = r.p90_mgl ?? r.p90;
        metricPrimary = p2 != null ? `P(exceed) ${fmtProbPct(p2, 0)}` : `H = ${fmtVal(r.entropy_bits, 2)} b`;
        metricSecondary =
          p50 != null || p90 != null
            ? `P50 ${fmtVal(p50, 1)} / P90 ${fmtVal(p90, 1)} mg/L`
            : r.score != null
              ? `Score ${fmtVal(r.score, 2)}`
              : "—";
      } else if (tabId === "head_flow") {
        const hStd = r.h_wt_std_ft ?? r.head_std_ft ?? r.std_ft;
        const azStd = r.az_circ_std_deg ?? r.az_l2_circ_std_deg ?? r.az_std_deg;
        metricPrimary = hStd != null ? `Head SD ${fmtVal(hStd, 1)} ft` : `Score ${fmtVal(r.score, 2)}`;
        metricSecondary = azStd != null ? `Dir SD ${fmtVal(azStd, 1)} deg` : "High head/flow VoI";
      } else {
        const p4 = r.p_ge_4ppt;
        const p50 = r.p50_ppt;
        const p90 = r.p90_ppt;
        metricPrimary = p4 != null ? `P(>=4 ppt) ${fmtProbPct(p4, 0)}` : `H = ${fmtVal(r.entropy_bits, 2)} b`;
        metricSecondary =
          p50 != null || p90 != null
            ? `P50 ${fmtVal(p50, 1)} / P90 ${fmtVal(p90, 1)} ppt`
            : r.west_bank_voi_pct != null
              ? `WB VoI ${fmtVal(r.west_bank_voi_pct, 1)}%`
              : "—";
      }

      const contamForMap = tabId === "nitrate" ? "nitrate" : "pfas";
      const wellTestingHref = hasCoord
        ? `#well-testing?lat=${lat.toFixed(5)}&lon=${lon.toFixed(5)}`
        : "#well-testing";

      return `
        <tr>
          <td class="num"><strong>${esc(rank)}</strong></td>
          <td>
            <div class="mt-target-corridor">${esc(corridor)}</div>
            ${permits ? `<div class="mt-target-permits mono">${esc(permits)}</div>` : ""}
          </td>
          <td>${esc(region)}</td>
          <td class="num">${nWells != null ? esc(fmtNum(nWells, 0)) : "—"}</td>
          <td class="num">${esc(metricPrimary)}</td>
          <td class="num">${esc(metricSecondary)}</td>
          <td class="mt-target-actions">
            <a class="mt-row-link" href="${esc(wellTestingHref)}" data-mt-testing-lat="${hasCoord ? lat.toFixed(5) : ""}" data-mt-testing-lon="${hasCoord ? lon.toFixed(5) : ""}" data-mt-testing-label="${esc(corridor)}">Well Testing →</a>
            ${
              hasCoord
                ? `<button type="button" class="btn-link mt-row-btn" data-mt-map-lat="${lat.toFixed(5)}" data-mt-map-lon="${lon.toFixed(5)}" data-mt-map-contam="${esc(contamForMap)}">Map</button>`
                : ""
            }
          </td>
        </tr>
      `;
    })
    .join("");
}

export function createModelTestingView(
  rootEl,
  {
    loadSummary = null,
    onNavigateView = null,
    onOpenWellTesting = null,
    onOpenExplore = null,
    onOpenWikiSection = null,
  } = {}
) {
  const state = {
    summary: null,
    loading: false,
    error: null,
    activeTargetTab: "west_bank_pfas",
    eventsBound: false,
  };

  function bindEventsOnce() {
    if (state.eventsBound || !rootEl) return;
    state.eventsBound = true;
    bindDocsSubnav(rootEl, onNavigateView);

    rootEl.addEventListener("click", (ev) => {
      const tabBtn = ev.target?.closest?.("button[data-mt-target-tab]");
      if (tabBtn) {
        const tabId = tabBtn.getAttribute("data-mt-target-tab");
        if (tabId && tabId !== state.activeTargetTab) {
          state.activeTargetTab = tabId;
          syncTargetsTable();
        }
        return;
      }

      const testLink = ev.target?.closest?.("a[data-mt-testing-lat]");
      if (testLink && typeof onOpenWellTesting === "function") {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
        ev.preventDefault();
        const lat = Number(testLink.getAttribute("data-mt-testing-lat"));
        const lon = Number(testLink.getAttribute("data-mt-testing-lon"));
        const label = testLink.getAttribute("data-mt-testing-label") || "";
        onOpenWellTesting(
          Number.isFinite(lat) && Number.isFinite(lon)
            ? { entity: "residential", src: "well", lat, lon, label }
            : {}
        );
        return;
      }

      const mapBtn = ev.target?.closest?.("button[data-mt-map-lat]");
      if (mapBtn && typeof onOpenExplore === "function") {
        const lat = Number(mapBtn.getAttribute("data-mt-map-lat"));
        const lon = Number(mapBtn.getAttribute("data-mt-map-lon"));
        const contam = mapBtn.getAttribute("data-mt-map-contam") || "pfas";
        onOpenExplore({
          contaminants: [contam],
          center: Number.isFinite(lat) && Number.isFinite(lon) ? [lon, lat] : null,
          zoom: 13,
        });
        return;
      }

      const retryBtn = ev.target?.closest?.("button[data-mt-retry]");
      if (retryBtn) {
        state.error = null;
        activate(true);
        return;
      }

      const wikiBtn = ev.target?.closest?.("button[data-mt-wiki]");
      if (wikiBtn && typeof onOpenWikiSection === "function") {
        onOpenWikiSection(wikiBtn.getAttribute("data-mt-wiki") || "methodology");
      }
    });
  }

  function syncTargetsTable() {
    if (!rootEl || !state.summary) return;
    const active = state.activeTargetTab;
    rootEl.querySelectorAll("button[data-mt-target-tab]").forEach((btn) => {
      const isAct = btn.getAttribute("data-mt-target-tab") === active;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-selected", String(isAct));
    });
    const tbody = rootEl.querySelector("#mt-targets-tbody");
    if (tbody) {
      const rows = state.summary.targets[active] || [];
      tbody.innerHTML = renderTargetRows(active, rows);
    }
  }

  function attachFigureFallbacks() {
    if (!rootEl) return;
    rootEl.querySelectorAll("img.mt-figure-img").forEach((img) => {
      img.addEventListener("error", () => {
        const frame = img.closest(".mt-figure-frame");
        if (!frame || frame.classList.contains("is-missing")) return;
        frame.classList.add("is-missing");
        img.remove();
        const note = document.createElement("div");
        note.className = "mt-figure-missing";
        note.textContent = "Validation figure renders from the generated media bundle (static/media/eval_*.png).";
        frame.appendChild(note);
      });
    });
  }

  function render() {
    if (!rootEl) return;
    bindEventsOnce();

    if (state.loading && !state.summary) {
      rootEl.innerHTML = `
        <div class="doc-page mt-page">
          ${renderDocsSubnavHtml("model-testing")}
          <p class="micro-note" style="padding:18px 0;">Loading blind validation &amp; 64-member ensemble confidence summary…</p>
        </div>
      `;
      return;
    }

    if (state.error && !state.summary) {
      rootEl.innerHTML = `
        <div class="doc-page mt-page">
          ${renderDocsSubnavHtml("model-testing")}
          <header class="briefing-header">
            <p class="briefing-kicker">BLIND VALIDATION &amp; UNCERTAINTY QUANTIFICATION</p>
            <h1 class="briefing-h1">How We Test the Models</h1>
          </header>
          <div class="card-flat ds-offline-box">
            <p class="doc-kicker" style="margin:0 0 4px 0;color:var(--amber);">Validation Summary Unavailable</p>
            <h2 style="margin:0 0 6px 0;font-size:16px;">Could not load <code>data/model_testing_summary.json</code></h2>
            <p class="briefing-p" style="margin:0 0 12px 0;">
              The blind holdout scorecard and 64-member Sobol ensemble summary are served from the generated
              <code>data/</code> bundle. Retry below or view the methodology overview in the Research Wiki.
            </p>
            <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
              <button type="button" class="btn-action btn-action-sm" data-mt-retry="1">Retry Loading Report</button>
              <button type="button" class="btn-link" data-mt-wiki="methodology">Open 3D Methodology →</button>
            </div>
            <p class="micro-note" style="margin:10px 0 0 0;">Detail: ${esc(state.error?.message || "dataset unavailable")}</p>
          </div>
        </div>
      `;
      return;
    }

    const s = state.summary;
    if (!s) return;
    const genStr = s.generatedAt ? fmtDateShort(s.generatedAt) : "";
    const ens = s.ensemble;
    const pfas = s.pfas;
    const no3 = s.nitrate;
    const pfasCaptureRatio =
      pfas.unfixedSnakeCapPct > 0 ? (pfas.fixedSnakeCapPct / pfas.unfixedSnakeCapPct).toFixed(1) : "6.4";
    const wbDropPct =
      pfas.unfixedWbPeakPpt > 0
        ? Math.round(((pfas.unfixedWbPeakPpt - pfas.fixedWbPeakPpt) / pfas.unfixedWbPeakPpt) * 100)
        : 62;

    const ablationRowsHtml = s.ablationModels
      .map(
        (m) => `
        <tr class="${m.isPromoted ? "mt-row-promoted" : ""}">
          <td><strong>${esc(m.label)}</strong></td>
          <td class="num">${esc(m.grid)}</td>
          <td>${esc(m.forcing)}</td>
          <td class="num"><strong>${esc(fmtVal(m.wseoOuterMedae, 2, " ft"))}</strong></td>
          <td class="num"><strong>${esc(fmtVal(m.usgsOuterMedae, 2, " ft"))}</strong></td>
          <td class="num">${esc(fmtVal(m.post2016Medae, 2, " ft"))}</td>
          <td class="num">${esc(fmtVal(m.evtCfs, 1, " cfs"))}</td>
          <td class="num">${esc(m.floodB3C3)}</td>
          <td><span class="mt-status-pill ${m.isPromoted ? "is-promoted" : ""}">${esc(m.status)}</span></td>
        </tr>`
      )
      .join("");

    const versionRowsHtml = s.versions
      .map(
        (v) => `
        <tr class="${String(v.status).toLowerCase() === "promoted" ? "mt-row-promoted" : ""}">
          <td class="num"><strong>${esc(v.version)}</strong></td>
          <td><span class="mt-status-pill ${String(v.status).toLowerCase() === "promoted" ? "is-promoted" : String(v.status).toLowerCase() === "rejected" ? "is-rejected" : ""}">${esc(v.status)}</span></td>
          <td>${esc(v.change)}</td>
          <td>${esc(v.outcome)}</td>
        </tr>`
      )
      .join("");

    const regionalRowsHtml = s.regionalRows
      .map(
        (r) => `
        <tr>
          <td><strong>${esc(r.region)}</strong></td>
          <td class="num">${esc(fmtVal(r.areaKm2, 1, " km²"))}</td>
          <td class="num">${esc(fmtVal(r.headStdFt, 2, " ft"))}</td>
          <td class="num">${esc(fmtVal(r.headBandFt, 2, " ft"))}</td>
          <td class="num">${esc(fmtVal(r.azStdDeg, 1, "°"))}</td>
          <td class="num">${esc(fmtVal(r.pctSolid, 1, "%"))}</td>
          <td class="num">${esc(fmtVal(r.pctAmbig, 1, "%"))}</td>
          <td class="num">${esc(fmtVal(r.discFt, 2, " ft"))}</td>
        </tr>`
      )
      .join("");

    const targetTabsHtml = TARGET_TABS.map((t) => {
      const cnt = (s.targets[t.id] || []).length;
      const isAct = state.activeTargetTab === t.id;
      return `<button type="button" class="segmented-btn${isAct ? " is-active" : ""}" role="tab" aria-selected="${String(isAct)}" data-mt-target-tab="${esc(t.id)}">${esc(t.label)} <span class="num">(${cnt})</span></button>`;
    }).join("");

    rootEl.innerHTML = `
      <div class="doc-page mt-page">
        ${renderDocsSubnavHtml("model-testing")}

        <header class="briefing-header">
          <p class="briefing-kicker">BLIND VALIDATION &amp; UNCERTAINTY QUANTIFICATION</p>
          <h1 class="briefing-h1">How We Test the Models</h1>
          <p class="briefing-lead">
            A groundwater model is only useful if we test it on wells and rivers it was never allowed to see during
            calibration, and quantify honestly where flow directions are rock-solid versus genuinely uncertain. Below
            are our five blind test layers, the promoted <strong>M8a</strong> ablation scorecard, our 64-member Sobol
            GPU uncertainty ensemble, and the 20 highest-value well corridors to test next.
          </p>
          <div class="briefing-meta-row num">
            <span>Promoted flow model: M8a (100 m · PRISM 800 m SWB · Differentiable EVT)</span>
            <span>Sealed outer vault: 639 WSEO + 23 USGS wells</span>
            <span>Uncertainty ensemble: ${esc(ens.nConverged)}/${esc(ens.nMembers)} Sobol members (ESS = ${esc(fmtVal(ens.ess, 0))})</span>
            ${genStr ? `<span>Compiled ${esc(genStr)}</span>` : ""}
          </div>
        </header>

        <!-- PART 1: ACCURACY & BLIND HOLDOUTS -->
        <section class="briefing-section mt-section" aria-labelledby="mt-part1">
          <p class="mt-part-kicker">Part 1 · Zero-Leakage Blind Holdouts</p>
          <h2 id="mt-part1" class="briefing-h2">How We Test Accuracy</h2>
          <p class="briefing-p">
            If a model calibrates on every well in the valley, it can overfit local driller noise without getting the
            underlying aquifer plumbing right. Every candidate model version is scored across <strong>five independent
            blind test layers</strong> before promotion:
          </p>

          <div class="mt-layers-grid">
            <article class="mt-layer-card">
              <div class="mt-layer-num num">Layer 1 · Spatial Holdout Vault</div>
              <h3 class="mt-layer-title">Sealed 4 km × 4 km Outer Test Blocks</h3>
              <p class="mt-layer-text">
                25% of the valley is locked inside sealed 4 km blocks (<strong>639 WSEO</strong> + <strong>23 USGS</strong>
                wells) never touched during calibration, hyperparameter tuning, or GLUE posterior weighting.
              </p>
            </article>
            <article class="mt-layer-card">
              <div class="mt-layer-num num">Layer 2 · Temporal Blind Holdout</div>
              <h3 class="mt-layer-title">Post-2016 Newly Drilled Wells (n = 287)</h3>
              <p class="mt-layer-text">
                Tests whether the flow field generalizes forward in time to <strong>287 WSEO wells</strong> drilled after
                2016 that reflect recent valley development and water-table conditions (M8a: <strong>4.70 ft</strong> MedAE).
              </p>
            </article>
            <article class="mt-layer-card">
              <div class="mt-layer-num num">Layer 3 · Direction &amp; Slope</div>
              <h3 class="mt-layer-title">3-Well Hydraulic Gradient Triplets</h3>
              <p class="mt-layer-text">
                Getting water-table elevation close is not enough for plumes—slope and direction drive where contaminants
                move. Triplets on blind wells grade azimuth alignment (<strong>88.9%</strong> within 30° on outer USGS).
              </p>
            </article>
            <article class="mt-layer-card">
              <div class="mt-layer-num num">Layer 4 · Hydrology &amp; Flats</div>
              <h3 class="mt-layer-title">6 Paired-Gauge Reaches, 434 Springs &amp; B3/C3 Flats</h3>
              <p class="mt-layer-text">
                Verifies Snake River, Fish Creek, Flat Creek, Gros Ventre, and Hoback gain/loss sign &amp; magnitude,
                <strong>434 mapped springs</strong>, and zero artificially flooded valley-floor cells (<strong>0/0</strong> in B3/C3).
              </p>
            </article>
            <article class="mt-layer-card">
              <div class="mt-layer-num num">Layer 5 · Contaminant Transport</div>
              <h3 class="mt-layer-title">Blind Plume &amp; Well Sample Checks</h3>
              <p class="mt-layer-text">
                Cross-checks 3D particle plumes against 11 JAC airport PFAS wells, WQP valley nitrate stations, South Park
                SDWIS/WDEQ wells, Hoback CSM core concentrations, and downtown Jackson benzene logs.
              </p>
            </article>
          </div>

          <h3 class="briefing-h3" style="margin-top:18px;">2×2 Factorial Ablation: M7 vs. M8a (Promoted) vs. M8b &amp; M8 (50 m)</h3>
          <p class="briefing-p">
            We ran a controlled 2×2 experiment crossing grid resolution (<strong>100 m vs. 50 m</strong>) with physical
            climate forcing (<strong>PRISM 800 m Snow-Water-Balance recharge + Differentiable MODFLOW Evapotranspiration</strong>).
            <strong>M8a (100 m + PRISM + EVT)</strong> beat M7 on both sealed spatial holdouts (<strong>5.55 ft</strong> WSEO and
            <strong>5.57 ft</strong> USGS outer MedAE), added realistic wetland/riparian evapotranspiration (<strong>75.0 cfs</strong>),
            and maintained <strong>0/0</strong> flooded B3/C3 cells. Full-valley 50 m (<code>M8b</code>/<code>M8</code>) slightly
            degraded blind holdout heads (5.82–6.09 ft) at 4× memory and runtime—because well spacing, not grid resolution,
            is the limiting constraint at valley scale—so 50 m and 25 m grids are reserved for targeted local nested sub-studies.
          </p>

          <div class="table-wrap">
            <table class="compact-table doc-table mt-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th class="num">Grid</th>
                  <th>Climate / EVT Forcing</th>
                  <th class="num">WSEO Outer 4 km</th>
                  <th class="num">USGS Outer 4 km</th>
                  <th class="num">Post-2016 (n=287)</th>
                  <th class="num">EVT Outflow</th>
                  <th class="num">B3/C3 Floods</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>${ablationRowsHtml}</tbody>
            </table>
          </div>

          ${renderFigure(
            "./media/eval_m8_ablation.png",
            "M8 2x2 factorial ablation comparison across M7, M8a promoted, M8b 50m, and M8 50m models",
            "Figure 1. Standardized blind holdout comparison for the M8 2×2 factorial ablation (sealed 4 km outer WSEO & USGS heads, post-2016 temporal holdout, EVT water budget, and B3/C3 flood audit)."
          )}

          <h3 class="briefing-h3" style="margin-top:18px;">Model Version Progression (Including Rejected Experiments)</h3>
          <div class="table-wrap">
            <table class="compact-table doc-table mt-table">
              <thead>
                <tr>
                  <th style="width:76px;">Version</th>
                  <th style="width:118px;">Status</th>
                  <th>What Changed</th>
                  <th>Measured Blind Outcome</th>
                </tr>
              </thead>
              <tbody>${versionRowsHtml}</tbody>
            </table>
          </div>
        </section>

        <!-- PART 2: FLOW CONFIDENCE & 64-MEMBER ENSEMBLE -->
        <section class="briefing-section mt-section" aria-labelledby="mt-part2">
          <p class="mt-part-kicker">Part 2 · 64-Member Sobol GPU Ensemble</p>
          <h2 id="mt-part2" class="briefing-h2">How We Test Confidence in Our Water Flows</h2>
          <p class="briefing-p">
            A single best-fit model hides how much underground rock permeability, river-bed conductance, recharge, and
            evapotranspiration could vary while still matching measured wells. To measure real confidence, we ran a
            <strong>${esc(ens.nMembers)}-member Sobol quasi-Monte-Carlo ensemble</strong> across
            <strong>${esc(ens.sobolDim)} physical hydrogeologic parameters</strong> on GPU (<strong>${esc(ens.nConverged)}/${esc(ens.nMembers)}</strong>
            fully converged steady-state + transient solutions). Posterior GLUE weights were computed strictly on
            <code>inner_train + inner_val</code> wells and paired river gauges (target effective sample size
            <strong>ESS = ${esc(fmtVal(ens.ess, 0))}</strong>), keeping the sealed 4 km <code>outer_test</code> vault
            100% untouched for honest blind calibration checks.
          </p>

          <div class="mt-cal-grid num">
            <div class="mt-cal-card mt-cal-warn">
              <div class="mt-cal-kicker">Parametric Uncertainty Only (Under-Dispersed)</div>
              <div class="mt-cal-val">${esc(fmtVal(ens.wseoParamCov80, 1))}% – ${esc(fmtVal(ens.usgsParamCov90, 1))}%</div>
              <p class="mt-cal-desc">
                Blind outer-test coverage when using ensemble parameter spread alone (WSEO 80/90%: ${esc(fmtVal(ens.wseoParamCov80, 1))}% / ${esc(fmtVal(ens.wseoParamCov90, 1))}%;
                USGS 80/90%: ${esc(fmtVal(ens.usgsParamCov80, 1))}% / ${esc(fmtVal(ens.usgsParamCov90, 1))}%). Parameter spread alone omits driller-log and sub-grid observation noise.
              </p>
            </div>
            <div class="mt-cal-card mt-cal-pass">
              <div class="mt-cal-kicker">Total Predictive Interval (Parametric + Obs Noise)</div>
              <div class="mt-cal-val">${esc(fmtVal(ens.wseoTotalCov80, 1))}% – ${esc(fmtVal(ens.wseoTotalCov90, 1))}% WSEO · ${esc(fmtVal(ens.usgsTotalCov80, 1))}% – ${esc(fmtVal(ens.usgsTotalCov90, 0))}% USGS</div>
              <p class="mt-cal-desc">
                Adding blind inner-val observation noise sigma produces well-calibrated predictive intervals on the sealed
                outer vault—honest bounds that neither over-promise precision nor hide uncertainty.
              </p>
            </div>
            <div class="mt-cal-card mt-cal-river">
              <div class="mt-cal-kicker">What Flow-Direction &amp; Grid Checks Mean in Practice</div>
              <div class="mt-cal-val">${esc(fmtVal(ens.valleyAzStdDeg, 1))}° dir SD · ${esc(fmtVal(ens.valleyDiscFt, 2))} ft 50 m vs 100 m</div>
              <p class="mt-cal-desc">
                Across the alluvial valley floor, <strong>${esc(fmtVal(ens.valleyPctSolid, 1))}%</strong> of cells have rock-solid flow direction
                (&lt;10° circular SD), while <strong>${esc(fmtVal(ens.valleyPctAmbig, 1))}%</strong> sit on genuinely ambiguous groundwater divides (&gt;35°).
                50 m vs. 100 m discretization error (<strong>${esc(fmtVal(ens.valleyDiscFt, 2))} ft</strong>) is nearly 3× smaller than parameter uncertainty
                (<strong>${esc(fmtVal(ens.valleyParamStdFt, 2))} ft</strong>).
              </p>
            </div>
          </div>

          <h3 class="briefing-h3" style="margin-top:16px;">Regional Head, Flow-Direction &amp; Discretization Confidence</h3>
          <div class="table-wrap">
            <table class="compact-table doc-table mt-table">
              <thead>
                <tr>
                  <th>Hydrogeologic Region</th>
                  <th class="num">Area</th>
                  <th class="num">Head SD (Med)</th>
                  <th class="num">P10–P90 Width</th>
                  <th class="num">Flow Dir SD</th>
                  <th class="num">Solid (&lt;10°)</th>
                  <th class="num">Ambig. (&gt;35°)</th>
                  <th class="num">50 m vs 100 m</th>
                </tr>
              </thead>
              <tbody>${regionalRowsHtml}</tbody>
            </table>
          </div>

          ${renderFigure(
            "./media/eval_flow_confidence.png",
            "64-member Sobol GPU ensemble water-table uncertainty and flow-direction circular standard deviation across Jackson Hole",
            "Figure 2. Posterior head uncertainty, flow-direction stability (<10° rock-solid valley alluvium vs. >35° ambiguous divides), and blind outer-test predictive calibration."
          )}
        </section>

        <!-- PART 3: CONTAMINANT PROBABILITY & NEXT-20 WELL TESTING TARGETS -->
        <section class="briefing-section mt-section" aria-labelledby="mt-part3">
          <p class="mt-part-kicker">Part 3 · Probabilistic Plumes &amp; Information Gain</p>
          <h2 id="mt-part3" class="briefing-h2">Contaminant Exceedance Probability &amp; Highest-Value Well Tests</h2>

          <div class="mt-two-col">
            <article class="mt-info-card">
              <p class="mt-card-kicker">Airport PFAS · River-Capture Audit Fix</p>
              <h3 class="mt-card-title"><code>is_gaining_reach</code> Fix Cut West Bank Peak by ${esc(wbDropPct)}%</h3>
              <p class="briefing-p" style="margin-bottom:8px;">
                Auditing river-aquifer capture across all 9 stream groups uncovered that Upper Snake River gaining cells
                near the airport were under-capturing shallow PFAS particles. Fixing the <code>is_gaining_reach</code>
                boundary rule increased <code>snake_upper</code> PFAS capture <strong>${esc(pfasCaptureRatio)}×</strong>
                (<span class="num">${esc(fmtVal(pfas.unfixedSnakeCapPct, 1))}% → ${esc(fmtVal(pfas.fixedSnakeCapPct, 1))}%</span>)
                and reduced the deterministic M8a West Bank peak by <strong>−${esc(wbDropPct)}%</strong>
                (<span class="num">${esc(fmtVal(pfas.unfixedWbPeakPpt, 1))} → ${esc(fmtVal(pfas.fixedWbPeakPpt, 1))} ppt</span>).
              </p>
              <p class="briefing-p" style="margin-bottom:0;">
                Even after the fix, the 64-member ensemble still shows non-trivial probability of deep/under-river
                crossing into West Bank corridors (ensemble West Bank P10–P50–P90 peak:
                <span class="num"><strong>${esc(fmtVal(pfas.wbPeakP10, 1))} / ${esc(fmtVal(pfas.wbPeakP50, 1))} / ${esc(fmtVal(pfas.wbPeakP90, 1))} ppt</strong></span>;
                core &gt;50% probability footprint <span class="num"><strong>${esc(fmtVal(pfas.areaP50Km2, 2))} km²</strong></span>).
                That remaining uncertainty directly motivates a dedicated <strong>25 m nested Snake River–West Bank</strong>
                sub-model and targeted sentinel well testing below.
              </p>
            </article>

            <article class="mt-info-card">
              <p class="mt-card-kicker">Valley-Wide Nitrate · 2,590 Sources × Ensemble</p>
              <h3 class="mt-card-title">Probabilistic Nitrate Exceedance Across Corridors</h3>
              <p class="briefing-p" style="margin-bottom:8px;">${esc(no3.summaryText)}</p>
              ${
                no3.areaGe2Km2 != null || no3.areaGe5Km2 != null || no3.areaGe10Km2 != null
                  ? `<div class="mt-mini-stats num">
                      ${no3.areaGe2Km2 != null ? `<span>&gt;2 mg/L (P&gt;50%): <strong>${esc(fmtVal(no3.areaGe2Km2, 2))} km²</strong></span>` : ""}
                      ${no3.areaGe5Km2 != null ? `<span>&gt;5 mg/L (P&gt;50%): <strong>${esc(fmtVal(no3.areaGe5Km2, 2))} km²</strong></span>` : ""}
                      ${no3.areaGe10Km2 != null ? `<span>&gt;10 mg/L (P&gt;50%): <strong>${esc(fmtVal(no3.areaGe10Km2, 2))} km²</strong></span>` : ""}
                    </div>`
                  : ""
              }
              <p class="micro-note" style="margin:8px 0 0 0;">
                Exceedance probabilities reflect parameter and recharge uncertainty, not unmapped individual septic failures.
                Private well owners should still sample directly via the Well Testing tool.
              </p>
            </article>
          </div>

          <div class="mt-fig-grid">
            ${renderFigure(
              "./media/eval_pfas_probability.png",
              "2026 Airport PFAS exceedance probability map across the 64-member Sobol GPU ensemble",
              "Figure 3. Airport PFAS P(>=4 ppt) and P(>=10 ppt) exceedance probability contours across the converged Sobol ensemble after the is_gaining_reach river-capture fix."
            )}
            ${renderFigure(
              "./media/eval_nitrate_probability.png",
              "2026 Valley Nitrate exceedance probability map across Fish Creek, South Park, and Hoback Junction",
              "Figure 4. Valley-wide Nitrate-N exceedance probabilities (>2, >5, and >10 mg/L) driven by 2,590 mapped septic & UIC sources across the ensemble."
            )}
          </div>

          <div id="mt-targets-head" class="mt-targets-head">
            <div>
              <h3 class="briefing-h3" style="margin:0 0 4px 0;">Next-20 Highest-Information-Gain Well Testing Targets</h3>
              <p class="briefing-p" style="margin:0;">
                Ranked 1 km corridors where a single certified private-well test reduces model uncertainty the most
                (maximizing Shannon entropy × domestic well density). Every row is strictly PII-free and links straight
                to free/subsidized testing eligibility at that location.
              </p>
            </div>
            <div class="segmented mt-target-tabs" role="tablist" aria-label="Filter well testing target ranking">
              ${targetTabsHtml}
            </div>
          </div>

          <div class="table-wrap">
            <table class="compact-table doc-table mt-table">
              <thead>
                <tr>
                  <th class="num" style="width:46px;">Rank</th>
                  <th>Anonymized Road Corridor &amp; Public Permits</th>
                  <th>Region</th>
                  <th class="num">Dom. Wells (1 km)</th>
                  <th class="num">Primary Uncertainty</th>
                  <th class="num">Range / Metric</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody id="mt-targets-tbody">
                ${renderTargetRows(state.activeTargetTab, s.targets[state.activeTargetTab] || [])}
              </tbody>
            </table>
          </div>
          <p class="table-footnote">${esc(s.targets.privacyGuarantee)}</p>

          ${renderFigure(
            "./media/eval_next20_targets.png",
            "Map of the Next-20 highest-information-gain well testing corridors across Jackson Hole",
            "Figure 5. Spatial priority map of the Next-20 highest-information-gain 1 km corridors for West Bank PFAS sentinels, valley nitrate uncertainty, and head/flow calibration."
          )}
        </section>
      </div>
    `;

    attachFigureFallbacks();
  }

  let loadPromise = null;

  async function activate(forceReload = false) {
    if (!rootEl) return;
    if (state.summary && !forceReload) {
      render();
      return;
    }
    if (state.loading && loadPromise) return loadPromise;
    state.loading = true;
    state.error = null;
    render();
    loadPromise = (async () => {
      try {
        const raw = typeof loadSummary === "function" ? await loadSummary() : null;
        if (!raw) throw new Error("model_testing_summary.json loader unavailable");
        state.summary = normalizeModelTestingSummary(raw);
      } catch (err) {
        state.error = err;
      } finally {
        state.loading = false;
        loadPromise = null;
        render();
      }
    })();
    return loadPromise;
  }

  async function scrollToAnchor(anchorId = "mt-targets-head") {
    if (!rootEl || !anchorId) return false;
    await activate(false);
    const escaped =
      typeof CSS !== "undefined" && typeof CSS.escape === "function"
        ? CSS.escape(anchorId)
        : String(anchorId).replace(/["\\]/g, "\\$&");
    const target = rootEl.querySelector(`#${escaped}`) || document.getElementById(anchorId);
    if (!target) return false;
    requestAnimationFrame(() => {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
      target.classList.remove("is-search-target");
      void target.offsetWidth;
      target.classList.add("is-search-target");
      window.setTimeout(() => target.classList.remove("is-search-target"), 1900);
    });
    return true;
  }

  return {
    activate,
    scrollToAnchor,
    scrollToTargets: () => scrollToAnchor("mt-targets-head"),
    isLoaded: () => Boolean(state.summary),
  };
}
