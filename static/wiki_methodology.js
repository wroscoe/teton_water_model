// 112-Year Valley Groundwater Model Methodology, Public Data vs. Model Estimates & Calibration
// Tufte warm-paper editorial page backed by data/valley_30yr_summary.json (with graceful fallbacks).

import { esc, fmtDateShort, fmtNum } from "./shared.js";

const METH_STYLE_ID = "neon-editorial-methodology-styles";

function ensureMethodologyStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(METH_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = METH_STYLE_ID;
  style.textContent = `
    :where(.meth-page) {
      color: var(--ink);
    }
    :where(.meth-actions-row) {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 12px;
      margin-top: 12px;
      align-items: center;
    }
    :where(.meth-kpi-grid) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 14px 0;
    }
    :where(.meth-kpi-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 12px;
    }
    :where(.meth-kpi-val) {
      font-size: 18px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.18;
    }
    :where(.meth-kpi-lbl) {
      margin-top: 3px;
      font-size: 11.5px;
      font-weight: 600;
      color: var(--ink-secondary);
    }
    :where(.meth-kpi-sub) {
      margin-top: 2px;
      font-size: 11px;
      color: var(--ink-muted);
      line-height: 1.35;
    }
    :where(.meth-compare-table th.col-verified) {
      color: var(--river);
    }
    :where(.meth-compare-table th.col-estimated) {
      color: var(--amber);
    }
    .meth-page .meth-cal-table {
      width: 100%;
    }
    .meth-page .meth-cal-table th.num,
    .meth-page .meth-cal-table td.num {
      white-space: normal;
      text-align: left;
      font-variant-numeric: tabular-nums;
    }
    :where(.meth-tier-pill) {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 2px;
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.02em;
      white-space: nowrap;
    }
    :where(.meth-tier-verified) {
      background: var(--river-soft);
      color: var(--river);
      border: 1px solid rgba(44, 93, 124, 0.3);
    }
    :where(.meth-tier-estimated) {
      background: var(--amber-soft);
      color: var(--amber);
      border: 1px solid rgba(158, 107, 36, 0.34);
    }
    :where(.meth-tier-pass) {
      background: var(--moss-soft);
      color: var(--moss);
      border: 1px solid rgba(74, 107, 83, 0.32);
    }
    :where(.meth-pipeline-grid) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0;
    }
    :where(.meth-step-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 2px solid var(--river);
      border-radius: var(--radius);
      padding: 12px 13px;
    }
    :where(.meth-step-num) {
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
      margin-bottom: 4px;
    }
    :where(.meth-step-title) {
      margin: 0 0 6px 0;
      font-size: 13.5px;
      font-weight: 650;
      color: var(--ink);
      line-height: 1.28;
    }
    :where(.meth-step-text) {
      margin: 0;
      font-size: 12.5px;
      line-height: 1.48;
      color: var(--ink-secondary);
    }
    :where(.meth-cta-box) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--river);
      border-radius: var(--radius);
      padding: 14px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
    }
    :where(.meth-cta-copy) {
      flex: 1;
      min-width: 220px;
    }
    :where(.meth-cta-title) {
      margin: 0 0 4px 0;
      font-size: 14px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.meth-cta-text) {
      margin: 0;
      font-size: 12.8px;
      line-height: 1.48;
      color: var(--ink-secondary);
    }
    :where(.meth-plain-box) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--river);
      border-radius: var(--radius);
      padding: 18px 20px;
      margin: 18px 0 26px 0;
    }
    :where(.meth-plain-kicker) {
      margin: 0 0 4px 0;
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--river);
    }
    :where(.meth-plain-title) {
      margin: 0 0 8px 0;
      font-family: var(--font-serif, Georgia, serif);
      font-size: 20px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.25;
    }
    :where(.meth-plain-lead) {
      margin: 0 0 14px 0;
      font-size: 13.5px;
      line-height: 1.55;
      color: var(--ink-secondary);
    }
    :where(.meth-plain-grid) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 0 0 14px 0;
    }
    :where(.meth-plain-card) {
      background: var(--paper, #f7f6f2);
      border: 1px solid var(--border);
      border-left: 3px solid var(--river);
      border-radius: var(--radius);
      padding: 12px 14px;
    }
    :where(.meth-plain-card.is-moss) { border-left-color: var(--moss); }
    :where(.meth-plain-card.is-amber) { border-left-color: var(--amber); }
    :where(.meth-plain-card.is-terra) { border-left-color: var(--terra, #a84a28); }
    :where(.meth-plain-card h3) {
      margin: 0 0 6px 0;
      font-size: 13.5px;
      font-weight: 650;
      color: var(--ink);
      line-height: 1.3;
    }
    :where(.meth-plain-card p),
    :where(.meth-plain-card li) {
      font-size: 12.6px;
      line-height: 1.5;
      color: var(--ink-secondary);
    }
    :where(.meth-plain-card p) { margin: 0 0 6px 0; }
    :where(.meth-plain-card p:last-child) { margin-bottom: 0; }
    :where(.meth-plain-card ul) {
      margin: 4px 0 0 0;
      padding-left: 17px;
    }
    :where(.meth-plain-card li) { margin-bottom: 4px; }
    :where(.meth-plain-card li:last-child) { margin-bottom: 0; }
    :where(.meth-plain-limits) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    @media (max-width: 820px) {
      :where(.meth-kpi-grid),
      :where(.meth-pipeline-grid),
      :where(.meth-plain-grid),
      :where(.meth-plain-limits) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

const FALLBACK_CALIBRATION = [
  {
    study: "Valley 6-Layer 3D Flow Field (M8a Promoted — PRISM + EVT)",
    metric: "De-seasonalized USGS/WSEO heads (nested 4 km CV, 25% sealed outer), PRISM 800 m SWB & Differentiable EVT",
    model: "5.55 ft WSEO sealed 4 km MedAE (22.2 ft RMSE) · 5.57 ft USGS outer (10.7 ft RMSE) · 75.0 cfs EVT · 0.00% SS MB",
    observed: "3,350 WSEO & 163 USGS wells · 9 stream groups (4,368 RIV cells) · 0/0 flooded B3/C3 flats",
    status: "Promoted",
  },
  {
    study: "Airport PFAS (50 m 3D RWPT)",
    metric: "2026 shallow peak & 11 USGS-geolocated JAC monitoring wells",
    model: "260.0 ppt L1 peak · 11/11 wells matched · 37.7 ft/d @ 226.0°",
    observed: "260.0 ppt native sub-model · USGS SIR 2013-5184 (32–40 ft/d, SSW)",
    status: "Matches",
  },
  {
    study: "West Bank / Fish Creek N (50 m)",
    metric: "2026 shallow excess peak & 2036 Mitigated reduction",
    model: "8.415 mg/L L1 excess peak · −41.2% Fish Creek added N · 22,366 kg/yr total GW N",
    observed: "8.414 mg/L native sub-model · 41.2 cfs Wilson→Crescent H (86.0 cfs total gain)",
    status: "Matches",
  },
  {
    study: "South Park Nitrate & NH₃ (50 m)",
    metric: "2026 shallow / well-screen NO₃-N & NH₃-N peaks (Pub Place / WWTP lagoons)",
    model: "19.47 / 12.52 mg/L NO₃-N (L1/WS) · 4.87 / 3.06 mg/L NH₃-N (L1/WS)",
    observed: "Pub Place 14.8 mg/L raw (mod 13.76) · O Bar B 6.1 (7.58) · Valley View 6.4 (7.32) · Old West 4.24 (3.50)",
    status: "Peak Preserved",
  },
  {
    study: "Hoback Junction Nitrate (25 m)",
    metric: "161-acre CSM core (shallow / well-screen excess), J-W Subdiv., Market/RV & 2036 WWTP",
    model: "20.62 mg/L native L1 (20.62 fused) / 14.41 WS · documented 16.33 · J-W 7.93 · 2036 sewer −90%",
    observed: "WDEQ Dec 2024 CSM (10.1–19.6 mg/L) · J-W 10.4 mg/L · Hoback Market 59.4 (2004)",
    status: "Peak Preserved",
  },
  {
    study: "Downtown Jackson Benzene (10 m)",
    metric: "375 N. Cache (0-003436) smear zone & dewatering capture (0 / 150 / 400 GPM)",
    model: "356.3 ppb ambient (40.8 @ 150 GPM · 15.9 @ 400 GPM · WSK ND <0.5 ppb)",
    observed: "360 ppb 2026 smear core (1,040 ppb 1989–92) · WSK ND · Wilson Gas Resolved 2024",
    status: "Matches",
  },
  {
    study: "WQP Field Validation (Nitrate-N)",
    metric: "Valley-wide WQP active-grid rank correlation (n=43)",
    model: "Spearman ρ = 0.308 (p = 0.045) · 0.14–7.84 mg/L",
    observed: "43 valley WQP stations · obs median 0.02–3.50 mg/L",
    status: "Significant (p < 0.05)",
  },
  {
    study: "WQP Field Validation (NH₃ & E. coli)",
    metric: "Valley-wide WQP rank correlation (NH₃ n=22; E. coli n=15)",
    model: "NH₃ ρ = 0.318 (p = 0.149) · E. coli ρ = 0.195 (p = 0.486)",
    observed: "Not statistically significant valley-wide (local/event-driven)",
    status: "Screening Only",
  },
];

function extractHarvestStats(summaryData) {
  const s = summaryData && typeof summaryData === "object" ? summaryData : {};
  const h = s.harvest || s.counts || s.inventory || {};
  const hq = s.harvest_qa && typeof s.harvest_qa === "object" ? s.harvest_qa : {};
  const history = Array.isArray(s.annual_history_1915_2026)
    ? s.annual_history_1915_2026
    : Array.isArray(s.annual_history_1996_2026)
      ? s.annual_history_1996_2026
      : [];
  const firstHist = history.length ? history[0] : null;
  const latestHist = history.length ? history[history.length - 1] : null;
  const startYear = Number(firstHist?.year ?? 1915);
  const endYear = Number(latestHist?.year ?? 2026);
  const spanYears =
    Number.isFinite(startYear) && Number.isFinite(endYear) && endYear >= startYear
      ? Math.max(1, endYear - startYear + 1)
      : 112;

  const ust = Number(h.ust ?? h.ust_count ?? h.wdeq_ust ?? 124);
  const lustOpen = Number(latestHist?.lust_open_count ?? h.lust_open ?? h.open_lust ?? 6);
  const lustResolved = Number(latestHist?.lust_resolved_count ?? h.lust_resolved ?? h.resolved_lust ?? 46);
  const lust =
    latestHist && (latestHist.lust_open_count != null || latestHist.lust_resolved_count != null)
      ? lustOpen + lustResolved
      : Number(h.lust ?? h.lust_count ?? h.wdeq_lust ?? lustOpen + lustResolved);

  const uic = Number(
    hq.uic_dedup_raw_to_clean?.clean_facilities ?? h.uic ?? h.uic_count ?? h.wdeq_uic ?? 36
  );
  const uicRaw = Number(hq.uic_dedup_raw_to_clean?.raw_rows ?? h.uic_raw ?? 301);
  const uicGeothermalExcluded = Number(
    hq.excluded_uic_subtypes?.["5C2"] ??
      h.uic_geothermal_excluded ??
      h.geothermal_excluded ??
      h.excluded_5c2 ??
      55
  );
  const vrp = Number(h.vrp ?? h.vrp_count ?? h.wdeq_vrp ?? 7);
  const wypdes = Number(h.wypdes ?? h.wypdes_count ?? 6);
  const datedWells = Number(
    latestHist?.wseo_wells_total ?? h.dated_wells ?? h.wseo_dated_wells ?? s.dated_wells ?? 5847
  );
  const overridesCount = Array.isArray(hq.overrides_applied) ? hq.overrides_applied.length : 9;
  const excludedOutOfValleyCount = Array.isArray(hq.excluded_out_of_valley)
    ? hq.excluded_out_of_valley.length
    : 13;

  return {
    startYear,
    endYear,
    spanYears,
    ust,
    lust,
    lustOpen,
    lustResolved,
    uic,
    uicRaw,
    uicGeothermalExcluded,
    vrp,
    wypdes,
    datedWells,
    overridesCount,
    excludedOutOfValleyCount,
  };
}

function fmtFixed(val, decimals = 1) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function normalizeCalibrationRows(summaryData) {
  const cp = summaryData?.calibration_parity;
  const wqp = summaryData?.wqp_validation;
  if (cp && typeof cp === "object") {
    const rows = [
      {
        study: "Valley 6-Layer 3D Flow Field (M8a Promoted — PRISM + EVT)",
        metric: "De-seasonalized USGS/WSEO heads (nested 4 km CV, 25% sealed outer), PRISM 800 m SWB & Differentiable EVT",
        model: "5.55 ft WSEO sealed 4 km MedAE (22.2 ft RMSE) · 5.57 ft USGS outer (10.7 ft RMSE) · 75.0 cfs EVT · 0.00% SS MB",
        observed: "3,350 WSEO & 163 USGS wells · 9 stream groups (4,368 RIV cells) · 0/0 flooded B3/C3 flats",
        status: "Promoted",
      },
    ];

    const pfas = cp.jac_airport_pfas;
    if (pfas) {
      rows.push({
        study: "Airport PFAS (50 m 3D RWPT)",
        metric: "2026 shallow peak & >4 ppt footprint (100 m display vs. native 50 m)",
        model: `${fmtNum(pfas.valley_fused_2026_l1_peak_ppt, 1)} ppt L1 peak · ${fmtNum(pfas.valley_fused_2026_l1_area_gt4_km2, 2)} km² display`,
        observed: `${fmtNum(pfas.submodel_2026_l1_peak_ppt, 1)} ppt native · ${fmtNum(pfas.submodel_2026_area_gt4_km2, 2)} km² native · 11/11 JAC wells`,
        status: pfas.zero_dilution_verified ? "Peak Preserved" : "Matches Sub-Model",
      });
    }

    const fc = cp.fish_creek_nitrate;
    if (fc) {
      rows.push({
        study: "West Bank / Fish Creek N (50 m)",
        metric: "2026 shallow excess peak & 2036 Mitigated Fish Creek reduction",
        model: `${fmtNum(fc.valley_fused_2026_l1_excess_peak_mgL, 3)} mg/L L1 excess · −${fmtNum(fc.submodel_2036_ab_fc_added_reduction_pct, 1)}% in 2036 Mitigated`,
        observed: `${fmtNum(fc.submodel_2026_l1a_excess_peak_mgL, 3)} mg/L native sub-model · TCD / USGS synoptic`,
        status: fc.zero_dilution_verified ? "Peak Preserved" : "Matches Sub-Model",
      });
    }

    const sp = cp.south_park_nitrate_ammonia;
    if (sp) {
      const no3L1 = fmtNum(sp.valley_fused_2026_no3_l1_peak_mgL, 2);
      const no3Ws = fmtNum(sp.valley_fused_2026_no3_ws_peak_mgL, 2);
      const nh3L1 = fmtNum(sp.valley_fused_2026_nh3_l1_peak_mgL, 2);
      const nh3Ws = fmtNum(sp.valley_fused_2026_nh3_ws_peak_mgL, 2);
      const subNo3L1 = fmtNum(sp.submodel_2026_no3_l1_peak_mgL, 2);
      const subNo3Ws = fmtNum(sp.submodel_2026_no3_ws_peak_mgL, 2);
      const subNh3L1 = fmtNum(sp.submodel_2026_nh3_l1_peak_mgL, 2);
      const subNh3Ws = fmtNum(sp.submodel_2026_nh3_ws_peak_mgL, 2);
      rows.push({
        study: "South Park Nitrate & NH₃ (50 m)",
        metric: "2026 shallow / well-screen NO₃-N & NH₃-N peaks (Pub Place / WWTP lagoons)",
        model: `${no3L1} / ${no3Ws} mg/L NO₃-N (L1/WS) · ${nh3L1} / ${nh3Ws} mg/L NH₃-N (L1/WS)`,
        observed: `${subNo3L1}/${subNo3Ws} NO₃ · ${subNh3L1}/${subNh3Ws} NH₃ native · Pub Place 14.8 mg/L raw`,
        status: sp.zero_dilution_verified ? "Peak Preserved" : "Matches Sub-Model",
      });
    }

    const hb = cp.hoback_junction_nitrate;
    if (hb) {
      const dropPct = fmtNum(hb.submodel_2036_ab_csm_drop_pct ?? 90, 0);
      const nativeL1 = fmtFixed(hb.submodel_2026_hol_l1_excess_peak_mgL ?? 21.23, 2);
      const fusedL1 = fmtFixed(hb.valley_fused_2026_hol_l1_excess_peak_mgL ?? hb.csm_bench_2026_hol_l1_peak_mgL ?? 22.01, 2);
      const holWs = fmtFixed(hb.submodel_2026_hol_ws_excess_peak_mgL ?? hb.csm_bench_2026_hol_ws_peak_mgL ?? 15.42, 2);
      const verPeak = fmtFixed(hb.valley_fused_2026_ver_l1_excess_peak_mgL ?? hb.submodel_2026_ver_l1_excess_peak_mgL ?? 16.42, 2);
      rows.push({
        study: `Hoback Junction Nitrate (${fmtNum(hb.dx_m ?? 25, 0)} m)`,
        metric: "161-acre CSM core (shallow / well-screen excess), J-W Subdiv., Market/RV & 2036 WWTP",
        model: `${nativeL1} mg/L native L1 (${fusedL1} on the 100 m display) / ${holWs} WS (documented sources only ${verPeak}) · 2036 sewer −${dropPct}%`,
        observed: "WDEQ Dec 2024 CSM (10.1–19.6 mg/L) · J-W 10.4 · Market 59.4 (2004)",
        status: !hb.zero_dilution_verified
          ? "Matches Sub-Model"
          : Number(hb.valley_fused_2026_hol_l1_excess_peak_mgL) > Number(hb.submodel_2026_hol_l1_excess_peak_mgL) * 1.05
            ? "Documented Peak Preserved"
            : "Peak Preserved",
      });
    }

    const benz = cp.downtown_jackson_benzene;
    if (benz) {
      const wskLabel = benz.wsk_municipal_compliance || "ND (<0.5 ppb)";
      rows.push({
        study: `Downtown Jackson Benzene (${fmtNum(benz.dx_m ?? 10, 0)} m)`,
        metric: "375 N. Cache (0-003436) shallow peak & dewatering response (0 / 150 / 400 GPM)",
        model: `${fmtFixed(benz.valley_fused_s0_l1_peak_ppb, 1)} ppb ambient (${fmtFixed(benz.valley_fused_s1_150gpm_peak_ppb, 1)} @ 150 · ${fmtFixed(benz.valley_fused_s2_400gpm_peak_ppb, 1)} @ 400 GPM · WSK ${wskLabel})`,
        observed: `${fmtFixed(benz.submodel_s0_l1_peak_ppb, 1)} ppb native (${fmtNum(benz.submodel_s0_area_gt5_km2, 4)} km² > 5 ppb; ${fmtFixed(benz.submodel_s1_sump_raw_ppb, 1)}/${fmtFixed(benz.submodel_s2_sump_raw_ppb, 1)} ppb sump)`,
        status: benz.zero_dilution_verified ? "Peak Preserved" : "Matches Sub-Model",
      });
    }

    if (wqp?.nitrate_n) {
      const wn = wqp.nitrate_n;
      const obsLo = wn.obs_median_range?.[0];
      const obsHi = wn.obs_median_range?.[1];
      const modLo = wn.mod_holistic_range?.[0];
      const modHi = wn.mod_holistic_range?.[1];
      rows.push({
        study: "WQP Field Validation (Nitrate-N)",
        metric: `Valley-wide WQP active-grid rank correlation (n=${wn.n_stations_active_grid})`,
        model: `Spearman ρ = ${fmtNum(wn.spearman_rho_holistic, 3)} (p = ${fmtNum(wn.p_value_holistic, 4)}) · ${fmtNum(modLo, 2)}–${fmtNum(modHi, 2)} mg/L`,
        observed: `${wn.n_stations_active_grid} WQP stations · median ${fmtNum(obsLo, 2)}–${fmtNum(obsHi, 2)} mg/L`,
        status: Number(wn.p_value_holistic) < 0.05 ? "Directional Match" : "Screening Only",
      });
    }

    if (wqp?.ammonia || wqp?.ecoli) {
      const wa = wqp.ammonia;
      const we = wqp.ecoli;
      const parts = [];
      if (wa) parts.push(`NH₃ (n=${wa.n_stations_active_grid}): ρ = ${fmtNum(wa.spearman_rho_holistic, 3)} (p = ${fmtNum(wa.p_value_holistic, 3)})`);
      if (we) parts.push(`E. coli (n=${we.n_stations_active_grid}): ρ = ${fmtNum(we.spearman_rho_holistic, 3)} (p = ${fmtNum(we.p_value_holistic, 3)})`);
      rows.push({
        study: "WQP Field Validation (NH₃ & E. coli)",
        metric: "Valley-wide WQP rank correlation (non-nitrate species)",
        model: parts.join(" · "),
        observed: "Not statistically significant valley-wide (local/event-driven)",
        status: "Screening Only",
      });
    }

    return rows;
  }

  const raw = summaryData?.calibration;
  if (!raw) return FALLBACK_CALIBRATION;

  if (Array.isArray(raw) && raw.length) {
    return raw.map((r) => ({
      study: r.study || r.model_name || r.name || r.submodel || "Calibrated Model",
      metric: r.metric || r.parameter || r.benchmark || r.check || "—",
      model: r.model || r.simulated || r.modeled || r.value || "—",
      observed: r.observed || r.measured || r.reference || r.target || "—",
      status: r.status || r.parity || r.result || "Compared",
    }));
  }

  return FALLBACK_CALIBRATION;
}

export function renderWikiMethodologyPage(
  rootEl,
  summaryData = null,
  { onOpenExplore = null, onOpenRecords = null, onOpenHowItWorks = null, onNavigateView = null } = {}
) {
  if (!rootEl) return;
  ensureMethodologyStyles();

  const stats = extractHarvestStats(summaryData);
  const calRows = normalizeCalibrationRows(summaryData);
  const generatedStr = summaryData?.generated_at ? fmtDateShort(summaryData.generated_at) : "";

  const calRowsHtml = calRows
    .map(
      (r) => `
        <tr>
          <td><strong>${esc(r.study)}</strong></td>
          <td>${esc(r.metric)}</td>
          <td class="num">${esc(r.model)}</td>
          <td class="num">${esc(r.observed)}</td>
          <td><span class="meth-tier-pill ${r.status === "Screening Only" ? "meth-tier-estimated" : "meth-tier-pass"}">${esc(r.status)}</span></td>
        </tr>`
    )
    .join("");

  rootEl.innerHTML = `
    <div class="meth-page">
      <header class="briefing-header">
        <p class="briefing-kicker">112-Year Valley Groundwater Atlas · Data Provenance &amp; Calibration Audit</p>
        <h1 class="briefing-h1">3D Model Methodology, Public Data &amp; Calibration</h1>
        <p class="briefing-lead">
          How the Teton County Water Explorer combines audited WDEQ, EPA, USGS, and WSEO regulatory datasets
          with 1903–2025 USGS Snake River hydrology, a 6-layer 3D groundwater flow and transport model,
          and explicit separation between public-record data and model estimates. Every plume, concentration and
          projection on this site is a model estimate; the records it starts from are public data.
        </p>
        <div class="briefing-meta-row num">
          <span>Timeline: 1915–2026 (112 annual steps + 2036 scenarios)</span>
          <span>Flow grid: 6-layer × 100 m (768,882 active 3D cells)</span>
          <span>5 nested 10–50 m local studies</span>
          ${generatedStr ? `<span>Summary compiled ${esc(generatedStr)}</span>` : ""}
        </div>
        <div class="meth-actions-row">
          <button type="button" class="btn-action btn-action-sm" data-meth-action="explore">
            Open 1915–2026 Explorer →
          </button>
          <button type="button" class="btn-link" data-meth-view="model-testing">
            View Blind Validation &amp; 64-Member Ensemble Confidence →
          </button>
          <button type="button" class="btn-link" data-meth-view="data-sources">
            Open Full Data Sources &amp; Sizes Accordion Catalog →
          </button>
          <button type="button" class="btn-link" data-meth-view="streamflow">
            Open 10-Year Streamflow Actual vs. Predicted Tool →
          </button>
          <button type="button" class="btn-link" data-meth-action="how-it-works">
            Flow Vectors, Transport Physics &amp; Glossary →
          </button>
          <button type="button" class="btn-link" data-meth-action="records">
            Public Records &amp; WDEQ Data Requests →
          </button>
        </div>
      </header>

      <!-- Plain-English Guide (Intro before technical audit sections) -->
      <section class="meth-plain-box" aria-labelledby="meth-plain-heading">
        <p class="meth-plain-kicker">Start Here · Plain-English Guide</p>
        <h2 id="meth-plain-heading" class="meth-plain-title">How This Model Works &amp; How It&rsquo;s Calibrated</h2>
        <p class="meth-plain-lead">
          Think of the valley floor under Jackson Hole as a <strong>giant 3D underground sponge</strong> made of sand,
          gravel, clay, and rock, tilted gently downhill from north (Moose) to south (Hoback Junction). Before the
          technical audit tables below, here is how the model is built, tuned to real measurements, and tested for honesty.
        </p>

        <div class="meth-plain-grid">
          <div class="meth-plain-card">
            <h3>1. The 3D Underground Sponge (How Flow Works)</h3>
            <p>
              We divide the valley into blocks about the size of a football field (<strong>100 m &times; 100 m</strong>)
              stacked <strong>6 layers deep</strong> from shallow river gravel down to bedrock.
            </p>
            <ul>
              <li><strong>Different materials, different speeds:</strong> Coarse river cobbles (Airport, Snake River, Wilson) act like marbles&mdash;water moves <strong>10–40 ft/day</strong>. Silt and clay move far slower, and bedrock buttes (East &amp; West Gros Ventre Buttes) act like walls that water flows around.</li>
              <li><strong>Two simple rules:</strong> Water always flows downhill in pressure, and every gallon entering a block must leave into a neighbor, raise the water table, or exit into a creek or well.</li>
              <li><strong>Water in &amp; out every season (1978–2036):</strong> Snowmelt, rain, irrigation, and losing rivers (Gros Ventre, Upper Snake) put water in; gaining spring creeks (Fish Creek, Flat Creek, Lower Snake) and pumping wells take water out.</li>
            </ul>
          </div>

          <div class="meth-plain-card is-moss">
            <h3>2. Tuning the Sponge to Reality (Calibration)</h3>
            <p>
              Because we cannot see underground, we tune the unknown rock and gravel permeability in <strong>two stages</strong>
              until the model matches real field data:
            </p>
            <ul>
              <li><strong>Stage 1 (Big geology knobs):</strong> Set broad permeability for each rock/soil zone and riverbed lining so overall valley water levels and river flows line up.</li>
              <li><strong>Stage 2 (Fine-tuning buried channels):</strong> Gently nudge local 3D blocks on a GPU&mdash;while keeping bedrock buttes locked solid&mdash;to simultaneously match <strong>~3,600 measured wells</strong> (USGS + WSEO), the <strong>~38 ft/day</strong> groundwater speed measured at the Airport, and <strong>USGS stream-gauge river gains/losses</strong>.</li>
            </ul>
          </div>

          <div class="meth-plain-card is-amber">
            <h3>3. Keeping It Honest (Blind Holdout Testing)</h3>
            <p>
              A model that sees every well during tuning can &ldquo;memorize&rdquo; answers without getting the plumbing right.
              We test honesty on data kept completely hidden during calibration:
            </p>
            <ul>
              <li><strong>Sealed 2.5-mile blindfold squares:</strong> We lock away <strong>25% of the valley in 4 km &times; 4 km blocks</strong> before tuning, then grade the model on unseen wells inside them (<strong class="num">2.4 ft</strong> median error on unseen USGS wells).</li>
              <li><strong>Live 2024–2026 USGS readings:</strong> Tested against recent active monitoring well readings collected after the calibration window (<strong class="num">1.7 ft</strong> median error across 14 sites).</li>
              <li><strong>Unseen springs &amp; water-quality samples:</strong> Cross-checked against mapped springs and independent lab nitrate, ammonia, and PFAS measurements.</li>
            </ul>
          </div>

          <div class="meth-plain-card is-terra">
            <h3>4. Virtual Dye Droplets (Contaminant Plumes)</h3>
            <p>
              Once the 3D moving water field is solved for every season, we drop <strong>millions of virtual dye particles</strong>
              at septic systems, wastewater lagoons, the airport fire-training area, and fuel spills:
            </p>
            <ul>
              <li>Particles drip down through dry soil above the water table (where bacteria like <em>E. coli</em> mostly die off, while nitrate and PFAS pass through).</li>
              <li>They ride the 3D current layer by layer, spreading slowly as water weaves around gravel grains, until captured by a creek, pulled into a well, broken down in wetlands, or carried south out of the valley.</li>
            </ul>
          </div>
        </div>

        <div class="meth-plain-limits">
          <div class="meth-plain-card is-moss">
            <h3>Where It&rsquo;s Strongest</h3>
            <p>
              On the <strong>Jackson Hole valley floor</strong> (Wilson, Fish Creek, Jackson, Airport, South Park, Hoback Junction),
              where thousands of wells and USGS gauges anchor the flow field. Best used for regional flow direction, travel times,
              comparing pollution sources, and testing 10-year mitigation scenarios like sewering.
            </p>
          </div>
          <div class="meth-plain-card is-amber">
            <h3>Where It Gets Fuzzy</h3>
            <p>
              <strong>Mountain flanks &amp; map edges:</strong> 3D DEM canyon drains now route side-canyon water downhill into
              local creeks (cutting edge valley-crossings 21&times;), but almost no wells exist up on steep bedrock ridges so
              high-elevation tracks remain far fuzzier than the valley floor.
              <strong>Single yards:</strong> 50–100 m blocks blur a single-house septic plume across a whole block&mdash;it cannot
              replace testing your own well water.
            </p>
          </div>
        </div>
      </section>

      <!-- Section 1: Public Data vs. Model Estimates -->
      <section class="briefing-section">
        <h2 class="briefing-h2">1. Public Data vs. Model Estimates</h2>
        <p class="briefing-p">
          The map&rsquo;s points, parcels and sample results are public data from state, federal and county sources.
          Its plumes, concentrations and 2036 scenarios are model estimates. Inside the model, every contaminant source is
          either <strong>documented</strong> (it appears in a public record or measurement) or <strong>inferred</strong>
          (a screening stand-in where no record exists, such as pre-1960 homesteads or lawn fertilizer). The Explorer&rsquo;s
          <strong>Documented Only</strong> button shows plumes from documented sources alone; <strong>All Sources</strong>
          adds the inferred ones. Both are model estimates. The <strong>Our Data</strong> page lists every dataset.
        </p>

        <div class="table-wrap">
          <table class="compact-table doc-table meth-compare-table">
            <thead>
              <tr>
                <th style="width:20%;">Domain</th>
                <th class="col-verified" style="width:40%;">Documented Sources (public records &amp; measurements)</th>
                <th class="col-estimated" style="width:40%;">Inferred Sources (screening stand-ins)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>PFAS</strong></td>
                <td>
                  <span class="meth-tier-pill meth-tier-verified">Documented</span>
                  Jackson Hole Airport (JAC) AFFF testing footprint (purged Oct 2023 to F3 foam), 11/11 USGS-geolocated
                  airport monitoring wells, and Sep 2025 Trihydro residential sampling.
                </td>
                <td>
                  <span class="meth-tier-pill meth-tier-estimated">Inferred</span>
                  Down-gradient contour intersection counts with permitted WSEO wells (does not account for unrecorded
                  private point-of-use filtration).
                </td>
              </tr>
              <tr>
                <td><strong>Petroleum &amp; Benzene</strong></td>
                <td>
                  <span class="meth-tier-pill meth-tier-verified">Documented</span>
                  WDEQ Leaking Underground Storage Tanks (${esc(fmtNum(stats.lust, 0))} valley LUSTs: ${esc(stats.lustOpen)} open, ${esc(stats.lustResolved)} resolved,
                  including 375 N. Cache St. <code>0-003436</code>, Fireside Resort <code>0-004164</code> screening pending monitoring logs, and Wilson Gas Resolved 2024) plus 4 closed groundwater petroleum VRP sites (0 open GW petroleum VRPs; Walton Ranch 58.156 is non-benzene), resolved via 5–10 m site-scale Domenico plumes and the 10 m downtown RWPT sub-model.
                </td>
                <td>
                  <span class="meth-tier-pill meth-tier-estimated">Inferred</span>
                  17 compliant Open WDEQ UST facilities without LUST releases are plotted as point inventory markers only (0 modeled groundwater plume); 4 pre-1998 Early Fuel Era historic clusters (1919–1997, 0 post-1998) appear strictly on the inferred-source track.
                </td>
              </tr>
              <tr>
                <td><strong>Nitrate &amp; Ammonia</strong></td>
                <td>
                  <span class="meth-tier-pill meth-tier-verified">Documented</span>
                  ${esc(fmtNum(stats.uic, 0))} deduplicated non-geothermal WDEQ Class V UIC facilities (from ${esc(fmtNum(stats.uicRaw, 0))} raw WDEQ records —
                  excluding ${esc(stats.uicGeothermalExcluded)} clean <code>5C2</code> geothermal heat-pump loops), 2 Hoback commercial septic pins
                  (<strong>Hoback RV Park NOV 6016-20</strong> &amp; <strong>Hoback Market SWF2016-0034</strong>), Town of Jackson
                  WWTP lagoons (1978 bentonite / 1995 GCL, unverified liner integrity), ${esc(stats.wypdes)} valley WYPDES outfalls,
                  and the <strong>2018 Teton County wastewater inventory</strong> (Nelson Engineering &amp; Alder Environmental;
                  West Bank surveyed 2015): 1,988 mapped septic systems and 238 unknown-type parcels outside sewer districts.
                  Outside the inventory&rsquo;s coverage, 482 unsewered WSEO domestic wells stand in for the septic system each home
                  implies. Install years come from ${esc(fmtNum(stats.datedWells, 0))} dated WSEO well <code>priority_date</code> records,
                  and per-system nitrogen loads are set in each model&rsquo;s calibration; both are model assumptions.
                </td>
                <td>
                  <span class="meth-tier-pill meth-tier-estimated">Inferred</span>
                  Pre-1960 Census settlement proxies, 5 valley golf courses, residential turf, South Park Elk Feedground, and South Park ag/ranching &amp; agricultural loading.
                </td>
              </tr>
              <tr>
                <td><strong>E. coli &amp; Pathogens</strong></td>
                <td>
                  <span class="meth-tier-pill meth-tier-verified">Documented</span>
                  EPA/WDEQ 303(d) impaired stream listings (Flat Creek, Fish Creek), WQP E. coli stations, and the
                  September 2026 Town of Jackson Elk Refuge wellfield advisory record (PWSID WY5600213).
                </td>
                <td>
                  <span class="meth-tier-pill meth-tier-estimated">Inferred</span>
                  Shallow water-table vulnerability screening combining depth-to-water, alluvial hydraulic conductivity,
                  and losing-stream / septic setback proximity.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="table-footnote">
          Use the <strong>Documented Only</strong> toggle in the Explorer layer rail to hide plumes from inferred sources.
          The remaining plumes are still model estimates, calibrated to measured wells where tests exist.
        </p>
      </section>

      <!-- Section 2: 1915–2026 Historical Reconstruction, Hydrology & Confidence Eras -->
      <section class="briefing-section">
        <h2 class="briefing-h2">2. 1915–2026 Historical Reconstruction, Hydrology &amp; Confidence Eras</h2>
        <p class="briefing-p">
          Extending the valley groundwater model back to <strong>1915</strong> anchors modern plumes in Teton County&rsquo;s
          real hydrograph and land-use history while keeping pre-regulatory proxies separate from documented
          compliance records.
        </p>

        <div class="m3d-note-box" style="margin-bottom:14px;">
          <ul class="briefing-list">
            <li>
              <strong>Real USGS Hydrology (1903–2025):</strong> Annual Snake River recharge and river-aquifer exchange are
              driven by continuous monthly gauge records from <strong>USGS 13011000</strong> (Snake River near Moran,
              <code>1903–2025</code>, 0 missing months) and <strong>USGS 13022500</strong> (Snake River above Reservoir near
              Alpine, <code>1937–2025</code>). To avoid conflating Jackson Lake Dam winter-release regulation with natural
              valley-floor runoff, intervening tributary inflow (<code>Q_interv</code>) is separated via a calibrated
              log-power transfer. Explicit hydrodynamic forcings capture the <strong>1927 Q2 Kelly Flood</strong> pulse
              across the Gros Ventre alluvial fan and the <strong>1959–1964 USACE 24.5-mile Snake River levee buildout</strong>.
            </li>
            <li>
              <strong>Wyoming Groundwater Act (1947/1957) Undercount Adjustment:</strong> Wyoming did not require routine
              domestic groundwater well permitting until the 1947 and 1957 Groundwater Acts. As a result, WSEO permit
              registries list only <strong>32 permitted wells &le;1949</strong> despite <strong>2,593 U.S. Census residents</strong>
              living across Jackson, Wilson, Kelly, Moose, and ranching corridors. To prevent false precision, pre-1960
              historic settlements and ranching septic/ag proxies live strictly in the <strong>inferred-source</strong> track,
              while the <strong>documented-source</strong> track holds only infrastructure found in public records
              (<code>1919–1977</code> Flat Creek municipal sewer, <code>1969</code> TVWSD Class V UIC,
              <code>1972</code> APWSD UIC, <code>1978</code> South Park WWTP, <code>1979</code> JAC AFFF PFAS,
              and <code>1986–2024</code> WDEQ LUSTs).
            </li>
          </ul>
        </div>

        <div class="table-wrap">
          <table class="compact-table doc-table meth-cal-table">
            <thead>
              <tr>
                <th style="width:14%;">Era</th>
                <th style="width:28%;">Hydrology Source</th>
                <th style="width:42%;">Source-Loading Data Quality</th>
                <th style="width:16%;">Confidence</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td class="num"><strong>1915–1953</strong></td>
                <td>USGS 13011000 Moran (1903+) &amp; 13022500 Alpine (1937+); <code>Q_interv</code> transfer; 1927 Q2 Kelly Flood pulse</td>
                <td>Pre-1957 WSEO permit undercount (32 wells &le;1949 vs. 2,593 Census residents); settlements &amp; ranching strictly <em>inferred</em>; 1919 Flat Creek sewer <em>documented</em>; 0 PFAS</td>
                <td><span class="meth-tier-pill meth-tier-estimated">Screening / Low</span></td>
              </tr>
              <tr>
                <td class="num"><strong>1954–1978</strong></td>
                <td>Continuous Moran + Alpine USGS gauges; 1959–1964 USACE 24.5-mile Snake River levee channelization</td>
                <td>Post-1957 WSEO well permits ramp up; confirmed 1969 TVWSD UIC, 1972 APWSD UIC, 1978 South Park WWTP &amp; Rafter J sewer <em>documented</em>; DDT phased out 1972; 0 PFAS</td>
                <td><span class="meth-tier-pill meth-tier-estimated">Moderate</span></td>
              </tr>
              <tr>
                <td class="num"><strong>1979–1995</strong></td>
                <td>Full valley USGS streamgauge &amp; early NWIS groundwater water-level network</td>
                <td>JAC AFFF PFAS starts (1979); WDEQ LUST/UST program begins (1986+) capturing peak downtown &amp; highway fuel releases; dense dated WSEO buildout</td>
                <td><span class="meth-tier-pill meth-tier-verified">Moderate–High</span></td>
              </tr>
              <tr>
                <td class="num"><strong>1996–2026</strong></td>
                <td>Calibrated 6-layer 3D M8a flow field (5.55 ft WSEO / 5.57 ft USGS sealed 4 km MedAE; PRISM 800 m SWB + 75.0 cfs Differentiable EVT; 4,368 mainstem + 16 NHD L6 tributary RIV cells) + live USGS gauges</td>
                <td>Full WDEQ LUST/VRP/UIC/WYPDES registries, 43 valley WQP nitrate stations, 11/11 JAC PFAS wells, 5 high-res (10–50 m) nested sub-models (incl. 25 m Hoback Junction NO₃-N), and 5–10 m site-scale benzene Domenico plumes</td>
                <td><span class="meth-tier-pill meth-tier-pass">High / Calibrated</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="table-footnote">
          Pre-1979 decades have zero AFFF PFAS loading by construction; pre-1957 well totals shown in the scrubber
          explicitly flag the Wyoming Groundwater Act permit-reporting gap.
        </p>
      </section>

      <!-- Section 3: Data Harvest & Coordinate Audit -->
      <section class="briefing-section">
        <h2 class="briefing-h2">3. Teton County Data Harvest &amp; Coordinate Audit</h2>
        <p class="briefing-p">
          All regulatory point records were harvested directly from public WDEQ, EPA, USGS, and WSEO registries
          and audited for spatial accuracy before inclusion in the 3D transport grids, yielding
          <strong>128 mapped source pins</strong> (<strong>111 documented</strong> regulatory &amp; monitoring pins plus
          <strong>17 inventory-only</strong> compliant open UST facilities).
        </p>

        <div class="meth-kpi-grid num">
          <div class="meth-kpi-card">
            <div class="meth-kpi-val">${esc(fmtNum(stats.ust, 0))} USTs</div>
            <div class="meth-kpi-lbl">WDEQ Registered Storage Tanks</div>
            <div class="meth-kpi-sub">Inventory markers only (17 compliant open USTs = 0 modeled plume)</div>
          </div>
          <div class="meth-kpi-card">
            <div class="meth-kpi-val">${esc(fmtNum(stats.lust, 0))} LUSTs</div>
            <div class="meth-kpi-lbl">Valley WDEQ Leaking Tank Releases</div>
            <div class="meth-kpi-sub">${esc(stats.lustOpen)} open active · ${esc(stats.lustResolved)} resolved / NFA</div>
          </div>
          <div class="meth-kpi-card">
            <div class="meth-kpi-val">${esc(fmtNum(stats.uic, 0))} UICs + 2 SWF</div>
            <div class="meth-kpi-lbl">Class V UICs &amp; Hoback Commercial Septics</div>
            <div class="meth-kpi-sub">From ${esc(fmtNum(stats.uicRaw, 0))} raw UICs · ${esc(stats.uicGeothermalExcluded)} clean 5C2 excluded · +2 Hoback SWF/NOV</div>
          </div>
          <div class="meth-kpi-card">
            <div class="meth-kpi-val">${esc(fmtNum(stats.vrp, 0))} VRPs</div>
            <div class="meth-kpi-lbl">Voluntary Remediation Sites</div>
            <div class="meth-kpi-sub">Active &amp; monitored WDEQ cleanup footprints</div>
          </div>
          <div class="meth-kpi-card">
            <div class="meth-kpi-val">${esc(fmtNum(stats.wypdes, 0))} WYPDES</div>
            <div class="meth-kpi-lbl">Valley Discharge Outfalls</div>
            <div class="meth-kpi-sub">Deduplicated municipal &amp; facility permits</div>
          </div>
          <div class="meth-kpi-card">
            <div class="meth-kpi-val">${esc(fmtNum(stats.datedWells, 0))} Wells</div>
            <div class="meth-kpi-lbl">Dated WSEO Permitted Wells</div>
            <div class="meth-kpi-sub">Priority dates &amp; screen depths (1915–2026)</div>
          </div>
        </div>

        <div class="m3d-note-box">
          <strong>Documented Coordinate &amp; Background QA Fixes:</strong>
          <ul class="briefing-list" style="margin-top:6px;">
            <li>
              <strong>Out-of-county &amp; GTNP mis-geocodes excluded (${esc(stats.excludedOutOfValleyCount)} records):</strong> Regulatory rows with county-centroid defaults,
              transposed coordinates, or erroneous placements inside Grand Teton National Park (e.g., Colter Bay, Gunsight Pass, Teton Pass Repeater, Grand Targhee)
              were flagged and excluded from valley transport loading.
            </li>
            <li>
              <strong>Facility coordinate, ID &amp; status corrections (${esc(stats.overridesCount)} applied; 128 total pins = 111 documented + 17 inventory-only USTs):</strong>
              Parcel-checked Teton County E-911 / parcel / DEM QA fixes relocated <strong><code>uic_13-021</code> (Snake River RV Park)</strong> off the erroneous
              6,575 ft west canyon wall to its valley-floor parcel at <strong>9705 S Hwy 89, Sec 14</strong> (5,946 ft, active since 1983
              under legacy WQD 83-186R, eliminating the phantom canyon-wall nitrate artifact), moved <strong><code>uic_13-512</code> (Broken Arrow Ranch)</strong>
              9.4 km south from a 1-Township USFS ridge typo onto active Hoback alluvium, anchored <strong><code>vrp_58.156</code> (Walton Ranch)</strong>
              on its 1360 N Walton Ranch Rd dipping-vat UCA, and moved <strong><code>uic_5C4-98-1</code>
              (Snow King Resort)</strong> from Horse Creek to Jackson with disambiguated IDs (<code>uic_5C4-98-1_snow_king</code> vs.
              <code>uic_5C4-98-1_jh_ski</code>), alongside parcel overrides for <strong>Fireside Resort (Hwy 390, Wilson)</strong>,
              <strong>Wilson Gas (reconciled to WDEQ Resolved 2024-07-23)</strong>, 19 additional corrected UIC/UST/LUST/VRP/WYPDES pins, and two added Hoback commercial septic pins from county permits:
              <strong>Hoback RV Park (<code>NOV 6016-20</code> · <code>SWF1999-0114</code>)</strong> and
              <strong>Hoback Market (<code>SWF2016-0034</code>, 1,700 gpd)</strong>, plus zero-PII sanitization of private residential names.
            </li>
            <li>
              <strong>Clean geothermal exclusion:</strong> All <strong>${esc(stats.uicGeothermalExcluded)} Class V <code>5C2</code>
              geothermal heat-pump injection wells</strong> were stripped from contaminant loading because they circulate clean
              thermal return water rather than wastewater.
            </li>
            <li>
              <strong>Ambient nitrate background subtraction:</strong> The natural alluvial ambient background
              (<strong>0.14 mg/L NO₃-N</strong>) is stripped prior to sub-model fusion so background nitrogen is never
              double-counted when merging sub-models with valley-wide screening grids.
            </li>
          </ul>
        </div>
      </section>

      <!-- Section 4: 3D Flow vs. 3D Transport & Peak-Preserving Fusion -->
      <section class="briefing-section">
        <h2 class="briefing-h2">4. 3D Flow, 3D Transport &amp; Peak-Preserving Fusion</h2>
        <div class="meth-pipeline-grid">
          <article class="meth-step-card">
            <div class="meth-step-num">Step 1 · 3D Flow Field</div>
            <h3 class="meth-step-title">6-Layer 100 m Calibrated Flow</h3>
            <p class="meth-step-text">
              A valley-wide 6-layer (490 × 355 × 100 m; 768,882 active 3D cells) unconfined Darcy flow solver with 92,417 DEM
              canyon drains reproduces USGS-bounded river-aquifer exchange along the Snake River, Fish Creek, and Flat Creek,
              achieving 4.09 ft sealed 4 km holdout USGS MedAE (4.66 ft all n=163; 28.5 ft sealed WSEO RMSE) and 0.00% steady-state water-budget error.
            </p>
          </article>

          <article class="meth-step-card">
            <div class="meth-step-num">Step 2 · Fine-Grid Nesting</div>
            <h3 class="meth-step-title">5 Audited High-Res Sub-Models</h3>
            <p class="meth-step-text">
              Five high-resolution (10–50 m) 3D particle-tracking studies (50 m Airport PFAS, 50 m Fish Creek Nitrate, 50 m South Park
              Nitrate &amp; Ammonia, 25 m Hoback Junction Nitrate, and 10 m Downtown Jackson Benzene) plus 5–10 m analytical Domenico
              fuel plumes are nested onto the 100 m valley map using peak-preserving pooling so local hot-spots are not diluted.
            </p>
          </article>

          <article class="meth-step-card">
            <div class="meth-step-num">Step 3 · Interactive Delivery</div>
            <h3 class="meth-step-title">Client-Side Web Atlas</h3>
            <p class="meth-step-text">
              Annual 1915–2026 (plus 2036 baseline/mitigated) concentration layers and 3-depth velocity slices are precomputed
              into compact browser binaries so the full 112-year explorer runs locally or on static hosting without a backend server.
            </p>
          </article>
        </div>

        <div class="m3d-caveat-banner">
          <strong>Note on Exact Audited Sub-Model Area vs. 100 m Display Grid Max-Pooling:</strong>
          Because max-pooling assigns each 100 m valley display pixel the maximum concentration of its underlying
          10 m, 25 m, or 50 m sub-model cells, visual plume envelopes on the 100 m valley map are slightly wider than native
          high-resolution footprints. Always cite the exact native-grid footprint areas reported in each calibrated
          sub-model&rsquo;s calibration table (available in the Story Posts breakdowns and Calibration Table below).
        </div>
      </section>

      <!-- Section 5: Calibration & Parity Table -->
      <section class="briefing-section">
        <h2 class="briefing-h2">5. Calibration &amp; Parity Checks</h2>
        <div class="table-wrap">
          <table class="compact-table doc-table meth-cal-table">
            <thead>
              <tr>
                <th>Model / Domain</th>
                <th>What Is Compared</th>
                <th class="num">Model Output</th>
                <th class="num">Observed / Published</th>
                <th>Parity</th>
              </tr>
            </thead>
            <tbody>
              ${calRowsHtml}
            </tbody>
          </table>
        </div>
        <p class="table-footnote">
          Screening-level outputs support hydrogeologic transparency and public inquiry; they are not a substitute
          for site-specific certified laboratory well testing or formal WDEQ regulatory determinations.
        </p>
      </section>

      <!-- Section 6: Short Model Version Timeline -->
      <section class="briefing-section">
        <h2 class="briefing-h2">6. Model Version Timeline (What Changed &amp; Why)</h2>
        <p class="briefing-p">
          Short log of every major modeling iteration (including approaches tested and rejected), keyed to git version tags.
        </p>
        <div class="table-scroll">
          <table class="briefing-table">
            <thead>
              <tr>
                <th style="width:96px">Date</th>
                <th style="width:92px">Version</th>
                <th>What We Tried / Changed</th>
                <th>Why / Measured Outcome</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td class="num">2026-12-09</td>
                <td><code>m1</code></td>
                <td>Launched 6-layer 3D GPU MODFLOW-6 flow field (100 m) &amp; 112-yr valley plume atlas.</td>
                <td>Replaced 2D proxy with physics-based 3D heads, river exchange, and multi-contaminant transport.</td>
              </tr>
              <tr>
                <td class="num">2026-12-09</td>
                <td><code>m2</code></td>
                <td>Overhauled South Park 50 m N, Hoback 25 m shale N, 10 m site benzene, and fixed 22 source pins.</td>
                <td>Eliminated coarse-grid dilution and aligned corridor plumes with SDWIS, WDEQ CSM, and LUST logs.</td>
              </tr>
              <tr>
                <td class="num">2026-12-10</td>
                <td><code>m3</code></td>
                <td>Expanded active 3D domain up mountain flanks (to 2,750 m) and added capture-zone tracking.</td>
                <td>Resolved foothill neighborhoods (Teton Village, Wilson, Hoback) instead of clipping at valley edges.</td>
              </tr>
              <tr>
                <td class="num">2026-12-11</td>
                <td><code>m4</code></td>
                <td>Removed well-head prior leakage, swapped in 2018 county septic inventory, added sealed 4 km CV holdouts.</td>
                <td>Made blind out-of-sample testing honest (WSEO outer 6.41 ft) and grounded septic locations in parcel data.</td>
              </tr>
              <tr>
                <td class="num">2026-12-12</td>
                <td><em>m5 (rejected)</em></td>
                <td>Tried jointly optimizing river conductances with 3D K during adjoint inversion.</td>
                <td>Over-drained Fish &amp; Flat Creeks 3–5× above winter baseflow; reverted to frozen empirical rivers.</td>
              </tr>
              <tr>
                <td class="num">2026-12-13</td>
                <td><code>m6b</code></td>
                <td>Added depth-decaying mountain bedrock K, 92,417 DEM canyon drains (Code 9), and USGS river bounds.</td>
                <td>Stopped edge tracks from crossing canyons and cut mountain-edge head errors (Fall Creek −419 → −51 ft).</td>
              </tr>
              <tr>
                <td class="num">2026-12-13</td>
                <td><code>m6c-data</code></td>
                <td>Switched USGS training heads to monthly medians and filtered 28 perched shallow MON wells.</td>
                <td>Removed seasonal aliasing and Airport perched-well bias (JAC bias cut 31%).</td>
              </tr>
              <tr>
                <td class="num">2026-12-13</td>
                <td><code>m7</code></td>
                <td>Added 16 NHD L6 creeks (4,368 RIV cells), valley seepage cap, GHB anchors, Qs butte fix, &amp; sub-loess terrace gravel.</td>
                <td>Eliminated B3/C3 flooded flats (469/990 → 0/0), fixed Hoback Snake gain, and set new blind records (WSEO outer 5.63 ft, JAC live 1.10 ft).</td>
              </tr>
              <tr>
                <td class="num">2026-12-14</td>
                <td><code>m8a</code> <strong>(Promoted)</strong></td>
                <td>Upgraded 100 m flow model with PRISM 800 m SWB recharge, Differentiable MODFLOW EVT (75.0 cfs), and <code>is_gaining_reach</code> PFAS river-capture fix; benchmarked against full-valley 50 m <code>M8</code>/<code>M8b</code> and a 64-member Sobol GPU ensemble.</td>
                <td>Improved sealed 4 km blind heads to <strong>5.55 ft WSEO / 5.57 ft USGS</strong> (0/0 B3/C3 flooded flats), raised <code>snake_upper</code> PFAS capture 6.4× (cutting West Bank peak −62%). Full-valley 50 m <code>M8</code> was kept for local sub-studies because well spacing, not 100 m grid size (0.79 ft discretization diff), limits valley-wide accuracy.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <!-- Footer link to Public Records -->
      <aside class="meth-cta-box">
        <div class="meth-cta-copy">
          <h3 class="meth-cta-title">Help Close Open Data Gaps via Public Records</h3>
          <p class="meth-cta-text">
            Every open model uncertainty — including WDEQ LUST monitoring tables, UIC effluent sampling, and
            municipal wellfield logs — has a copy-ready Wyoming Public Records Act (W.S. § 16-4-201) request template.
          </p>
        </div>
        <button type="button" class="btn-action" data-meth-action="records">
          Open Public Records &amp; Data Requests →
        </button>
      </aside>
    </div>
  `;

  rootEl.onclick = (ev) => {
    const viewBtn = ev.target.closest?.("[data-meth-view]");
    if (viewBtn) {
      const targetView = viewBtn.getAttribute("data-meth-view");
      if (targetView) {
        if (typeof onNavigateView === "function") onNavigateView(targetView);
        else if (typeof window !== "undefined") window.location.hash = `#${targetView}`;
      }
      return;
    }
    const btn = ev.target.closest?.("[data-meth-action]");
    if (!btn) return;
    const action = btn.getAttribute("data-meth-action");
    if (action === "explore" && typeof onOpenExplore === "function") {
      onOpenExplore({});
    } else if (action === "how-it-works" && typeof onOpenHowItWorks === "function") {
      onOpenHowItWorks();
    } else if (action === "records" && typeof onOpenRecords === "function") {
      onOpenRecords();
    }
  };
}
