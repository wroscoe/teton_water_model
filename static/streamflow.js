// 10-Year Streamflow Timeline: Actual vs. Predicted CFS (#streamflow)
// Interactive paired-bar & 10-year SVG time-series tool backed by data/streamflow_10yr.json.

import { esc, fmtDateShort, safeUrl } from "./shared.js";
import { bindDocsSubnav, renderDocsSubnavHtml } from "./docs_subnav.js";

const SEASON_BY_Q = Object.freeze({
  1: "Winter Baseflow",
  2: "Spring Snowmelt",
  3: "Summer Recession",
  4: "Autumn Baseflow",
});

export const STREAMFLOW_QUICK_JUMPS = Object.freeze([
  Object.freeze({ id: "2017_high_snow", label: "2017 High Snow", targetQ: "2017-Q2" }),
  Object.freeze({ id: "2021_drought", label: "2021 Drought", targetQ: "2021-Q3" }),
  Object.freeze({ id: "2023_wet_spring", label: "2023 Wet Spring", targetQ: "2023-Q2" }),
  Object.freeze({ id: "2025_baseflow", label: "2025 Baseflow", targetQ: "2025-Q1" }),
  Object.freeze({ id: "latest", label: "Latest", targetQ: null }),
]);

/**
 * Format a cfs discharge value with clean tabular numerals.
 * @param {number|null|undefined} val
 * @param {{ signed?: boolean }} [opts]
 * @returns {string}
 */
export function formatCfs(val, { signed = false } = {}) {
  if (val === null || val === undefined || val === "" || !Number.isFinite(Number(val))) {
    return "—";
  }
  const n = Number(val);
  const abs = Math.abs(n);
  const sign = signed ? (n > 0.05 ? "+" : n < -0.05 ? "−" : "") : n < 0 ? "−" : "";
  if (abs >= 1000) {
    return `${sign}${Math.round(abs).toLocaleString("en-US")} cfs`;
  }
  if (abs >= 100) {
    return `${sign}${abs.toFixed(0)} cfs`;
  }
  return `${sign}${abs.toFixed(1).replace(/\.0$/, "")} cfs`;
}

/**
 * Compute and format Predicted − Actual difference (cfs and %).
 * Returns null values and "—" when actualCfs is missing.
 */
export function formatDelta(actualCfs, predictedCfs) {
  if (
    actualCfs === null ||
    actualCfs === undefined ||
    !Number.isFinite(Number(actualCfs)) ||
    predictedCfs === null ||
    predictedCfs === undefined ||
    !Number.isFinite(Number(predictedCfs))
  ) {
    return { deltaCfs: null, deltaPct: null, text: "—", signClass: "is-na" };
  }
  const act = Number(actualCfs);
  const pred = Number(predictedCfs);
  const diff = pred - act;
  const pct = Math.abs(act) > 1e-6 ? (diff / act) * 100 : null;
  const sign = diff > 0.05 ? "+" : diff < -0.05 ? "−" : "";
  const absDiff = Math.abs(diff);
  const diffStr =
    absDiff >= 1000
      ? Math.round(absDiff).toLocaleString("en-US")
      : absDiff >= 100
        ? absDiff.toFixed(0)
        : absDiff.toFixed(1).replace(/\.0$/, "");
  const pctStr =
    pct !== null && Number.isFinite(pct)
      ? ` (${pct > 0.05 ? "+" : pct < -0.05 ? "−" : ""}${Math.abs(pct).toFixed(Math.abs(pct) >= 10 ? 0 : 1)}%)`
      : "";
  const signClass = Math.abs(pct ?? 0) <= 10 ? "is-close" : diff > 0 ? "is-high" : "is-low";
  return {
    deltaCfs: diff,
    deltaPct: pct,
    text: `${sign}${diffStr} cfs${pctStr}`,
    signClass,
  };
}

/**
 * Resolve an honest human-readable badge when actual_cfs is null.
 */
export function getMissingGaugeLabel(status, streamMeta = {}) {
  const s = String(status || "").trim().toLowerCase();
  if (s === "winter_offline" || s === "ice" || s === "seasonal_offline" || s === "winter") {
    return "Winter gauge offline";
  }
  if (s === "pre_gauge" || s === "pre_install" || s === "before_install") {
    return streamMeta.gaugeStartLabel
      ? `Pre-gauge (< ${streamMeta.gaugeStartLabel})`
      : "Pre-gauge (< May 2022)";
  }
  if (
    s === "synoptic" ||
    s === "synoptic_benchmark" ||
    s === "ungauged_benchmark" ||
    s === "ungauged" ||
    streamMeta.isSynoptic
  ) {
    return streamMeta.synopticLabel || "Synoptic benchmark 20–35 cfs";
  }
  if (s && s !== "ok" && s !== "missing" && s !== "null") {
    return String(status);
  }
  return "Gauge offline";
}

/**
 * Pure bar geometry calculation for Total Streamflow (per_stream, log, linear)
 * and Modeled GW Exchange (±cfs diverging bar) modes.
 */
export function computeBarGeometry({
  actualCfs = null,
  predictedCfs = null,
  gwFluxCfs = null,
  streamMaxCfs = 100,
  globalMaxCfs = 10000,
  gwMaxAbsCfs = 300,
  scale = "per_stream",
  mode = "total",
} = {}) {
  const actValid = actualCfs !== null && actualCfs !== undefined && Number.isFinite(Number(actualCfs));
  const predValid = predictedCfs !== null && predictedCfs !== undefined && Number.isFinite(Number(predictedCfs));
  const gwValid = gwFluxCfs !== null && gwFluxCfs !== undefined && Number.isFinite(Number(gwFluxCfs));

  if (mode === "gw") {
    const gwVal = gwValid ? Number(gwFluxCfs) : 0;
    const maxAbs = Math.max(1, Number(gwMaxAbsCfs) || 1, Math.abs(gwVal));
    const halfPct = Math.min(50, (Math.abs(gwVal) / maxAbs) * 50);
    const direction = gwVal > 0.05 ? "gaining" : gwVal < -0.05 ? "losing" : "neutral";
    return {
      mode: "gw",
      gwVal,
      gwValid,
      direction,
      leftPct: direction === "losing" ? 50 - halfPct : 50,
      widthPct: halfPct,
      axisMaxCfs: maxAbs,
      actualMissing: !actValid,
      actualWidthPct: 0,
      predictedWidthPct: 0,
    };
  }

  const actVal = actValid ? Math.max(0, Number(actualCfs)) : null;
  const predVal = predValid ? Math.max(0, Number(predictedCfs)) : null;
  const normScale = ["per_stream", "log", "linear"].includes(scale) ? scale : "per_stream";

  let axisMax = 1;
  let toPct;
  if (normScale === "log") {
    axisMax = Math.max(10, Number(globalMaxCfs) || 10, actVal || 0, predVal || 0);
    const denom = Math.log10(1 + axisMax);
    toPct = (v) => (denom > 0 ? Math.min(100, (Math.log10(1 + Math.max(0, v)) / denom) * 100) : 0);
  } else if (normScale === "linear") {
    axisMax = Math.max(1, Number(globalMaxCfs) || 1, actVal || 0, predVal || 0);
    toPct = (v) => Math.min(100, (Math.max(0, v) / axisMax) * 100);
  } else {
    axisMax = Math.max(1, Number(streamMaxCfs) || 1, actVal || 0, predVal || 0);
    toPct = (v) => Math.min(100, (Math.max(0, v) / axisMax) * 100);
  }

  return {
    mode: "total",
    scale: normScale,
    axisMaxCfs: axisMax,
    actualMissing: !actValid,
    actualWidthPct: actValid ? toPct(actVal) : 0,
    predictedWidthPct: predValid ? toPct(predVal) : 0,
  };
}

/**
 * Find the quarter index for a quick-jump key or quarter string (e.g. "2023-Q2").
 * @param {Array<{id: string}>|Array<string>} quarters
 * @param {string} key
 * @returns {number}
 */
export function findQuickJumpIndex(quarters, key) {
  const list = Array.isArray(quarters) ? quarters : [];
  if (!list.length) return 0;
  const ids = list.map((q) => (typeof q === "string" ? q : String(q?.id || q?.quarter || "")).toUpperCase());
  const k = String(key || "").trim().toLowerCase();
  if (!k || k === "latest") return list.length - 1;

  const preset = STREAMFLOW_QUICK_JUMPS.find((p) => p.id === k);
  const target = (preset?.targetQ || k).toUpperCase().replace(/^(\d{4})Q([1-4])$/, "$1-Q$2");
  const exactIdx = ids.indexOf(target);
  if (exactIdx >= 0) return exactIdx;

  // Fallback: match year prefix if quarter not exact
  const yr = target.slice(0, 4);
  if (/^\d{4}$/.test(yr)) {
    const yrIdx = ids.findIndex((id) => id.startsWith(yr));
    if (yrIdx >= 0) return yrIdx;
  }
  return list.length - 1;
}

function parseQuarterEntry(rawQ, idx, climateArr, climateByQ) {
  if (typeof rawQ === "string") {
    const m = /^(\d{4})-?Q([1-4])$/i.exec(rawQ.trim());
    const year = m ? Number(m[1]) : 2016 + Math.floor(idx / 4);
    const qNum = m ? Number(m[2]) : (idx % 4) + 1;
    const id = `${year}-Q${qNum}`;
    const c = (Array.isArray(climateArr) ? climateArr[idx] : null) || climateByQ?.[id] || {};
    return {
      id,
      year,
      quarterNum: qNum,
      label: `${year} Q${qNum}`,
      season: c.season || SEASON_BY_Q[qNum] || "",
      snotelSweIn: c.snotel_peak_swe_in ?? c.snotel_swe_in ?? c.peak_swe_in ?? null,
      jacPrecipMm: c.jac_precip_mm ?? c.precip_mm ?? null,
      climateNote: c.note || c.label || "",
    };
  }
  const obj = rawQ && typeof rawQ === "object" ? rawQ : {};
  const idRaw = String(obj.id || obj.quarter || obj.q || "").trim();
  const m = /^(\d{4})-?Q([1-4])$/i.exec(idRaw);
  const year = Number(obj.year) || (m ? Number(m[1]) : 2016 + Math.floor(idx / 4));
  const qNum =
    Number(obj.q_num || obj.quarter_num || (typeof obj.quarter === "number" ? obj.quarter : NaN)) ||
    (m ? Number(m[2]) : (idx % 4) + 1);
  const id = `${year}-Q${qNum}`;
  return {
    id,
    year,
    quarterNum: qNum,
    label: obj.label || `${year} Q${qNum}`,
    season: obj.season || SEASON_BY_Q[qNum] || "",
    snotelSweIn: obj.snotel_peak_swe_in ?? obj.snotel_swe_in ?? obj.peak_swe_in ?? null,
    jacPrecipMm: obj.jac_precip_mm ?? obj.precip_mm ?? null,
    climateNote: obj.note || obj.climate_note || "",
  };
}

function medianOf(arr) {
  const vals = arr.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!vals.length) return null;
  const mid = Math.floor(vals.length / 2);
  return vals.length % 2 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
}

/**
 * Normalize data/streamflow_10yr.json into a clean canonical dataset.
 */
export function normalizeStreamflowData(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const rawQuarters = Array.isArray(src.quarters) ? src.quarters : [];
  const climateArr = Array.isArray(src.climate) ? src.climate : null;
  const climateByQ = src.climate && !Array.isArray(src.climate) ? src.climate : src.quarter_meta || null;
  const quarters = rawQuarters.map((q, i) => parseQuarterEntry(q, i, climateArr, climateByQ));

  const aquiferPositive = String(src.gw_sign_convention || "").toLowerCase() === "aquifer_positive";
  const rawStreams = Array.isArray(src.streams) ? src.streams : [];

  const streams = rawStreams.map((st, sIdx) => {
    const series = Array.isArray(st?.series) ? st.series : null;
    const nQ = quarters.length || (series ? series.length : (st?.predicted_cfs?.length || 0));

    const actualArr = [];
    const predArr = [];
    const gwArr = [];
    const statusArr = [];

    for (let i = 0; i < nQ; i++) {
      const pt = series ? series[i] || {} : null;
      const aRaw = pt ? pt.actual_cfs : st?.actual_cfs?.[i];
      const pRaw = pt ? (pt.predicted_cfs ?? pt.pred_cfs) : (st?.predicted_cfs?.[i] ?? st?.pred_cfs?.[i]);
      const gRaw = pt
        ? (pt.gw_gain_cfs ?? pt.gw_cfs ?? pt.gw_exchange_cfs ?? pt.gw_flux_cfs ?? pt.m8a_gw_cfs)
        : (st?.gw_gain_cfs?.[i] ?? st?.gw_cfs?.[i] ?? st?.gw_exchange_cfs?.[i] ?? st?.gw_flux_cfs?.[i] ?? st?.m8a_gw_cfs?.[i]);
      const stRaw = pt ? (pt.actual_status ?? pt.status) : (st?.actual_status?.[i] ?? st?.status?.[i]);

      const aVal = aRaw !== null && aRaw !== undefined && Number.isFinite(Number(aRaw)) ? Number(aRaw) : null;
      const pVal = pRaw !== null && pRaw !== undefined && Number.isFinite(Number(pRaw)) ? Number(pRaw) : null;
      const gNum = gRaw !== null && gRaw !== undefined && Number.isFinite(Number(gRaw)) ? Number(gRaw) : null;
      const gVal = gNum === null ? null : aquiferPositive ? -gNum : gNum;

      actualArr.push(aVal);
      predArr.push(pVal);
      gwArr.push(gVal);
      statusArr.push(stRaw || (aVal === null ? (st?.is_synoptic ? "synoptic_benchmark" : "missing") : "ok"));
    }

    const maxCfs = Math.max(
      1,
      ...actualArr.filter((v) => v !== null),
      ...predArr.filter((v) => v !== null)
    );
    const maxGwAbs = Math.max(1, ...gwArr.filter((v) => v !== null).map((v) => Math.abs(v)));

    // Compute 10-year MedAE & bias if not provided
    const absErrs = [];
    const signedErrs = [];
    for (let i = 0; i < nQ; i++) {
      if (actualArr[i] !== null && predArr[i] !== null) {
        const diff = predArr[i] - actualArr[i];
        absErrs.push(Math.abs(diff));
        signedErrs.push(diff);
      }
    }
    const stats = st?.stats || st?.summary || {};
    const medaeCfs = stats.medae_cfs ?? medianOf(absErrs);
    const biasCfs =
      stats.bias_cfs ??
      (signedErrs.length ? signedErrs.reduce((a, b) => a + b, 0) / signedErrs.length : null);
    const gaugeId = String(st?.usgs_site_id || st?.gauge_id || st?.site_id || "").trim();
    const isGaugeNumeric = /^\d{6,}$/.test(gaugeId.replace(/^USGS-/i, ""));
    const cleanGauge = isGaugeNumeric ? gaugeId.replace(/^USGS-/i, "") : "";
    const gaugeUrl = isGaugeNumeric
      ? safeUrl(
          st?.usgs_url ||
            st?.gauge_url ||
            `https://waterdata.usgs.gov/monitoring-location/${cleanGauge}/`
        )
      : "";
    const benchRange =
      Array.isArray(st?.benchmark_range_cfs) && st.benchmark_range_cfs.length === 2
        ? `Synoptic benchmark ${Math.round(st.benchmark_range_cfs[0])}–${Math.round(st.benchmark_range_cfs[1])} cfs`
        : null;

    return {
      id: String(st?.id || `stream_${sIdx}`),
      name: String(st?.name || `Stream ${sIdx + 1}`).trim(),
      reach: String(st?.reach || st?.reach_subtitle || st?.subtitle || "").trim(),
      gaugeId: cleanGauge,
      gaugeUrl,
      isSynoptic: Boolean(st?.is_synoptic) || !isGaugeNumeric,
      synopticLabel: st?.synoptic_label || st?.synoptic_benchmark_label || benchRange || "Synoptic benchmark 20–35 cfs",
      gaugeStartLabel: st?.gauge_start_label || "May 2022",
      formula: String(st?.formula || st?.formula_label || st?.equation || "Upstream + M8a GW = Predicted").trim(),
      notes: String(st?.notes || st?.gw_role || st?.description || "").trim(),
      actualCfs: actualArr,
      predictedCfs: predArr,
      gwGainCfs: gwArr,
      status: statusArr,
      maxCfs,
      maxGwAbs,
      nValid: absErrs.length,
      medaeCfs,
      biasCfs,
    };
  });

  const globalMaxCfs = Math.max(10, ...streams.map((s) => s.maxCfs));
  const globalMaxGwAbs = Math.max(10, ...streams.map((s) => s.maxGwAbs));

  return {
    generatedAt: src.generated_at || "",
    modelVersion: src.model_version || "M8a",
    subtitle:
      src.subtitle ||
      src.partial_note ||
      "Quarterly USGS gauge discharge compared against routed upstream inflow plus M8a 3D groundwater-river exchange.",
    quarters,
    streams,
    globalMaxCfs,
    globalMaxGwAbs,
  };
}

function renderDetailSparklineSvg(stream, quarters, activeIdx) {
  const n = quarters.length;
  if (!n || !stream) return "";

  const W = 760;
  const H = 220;
  const padL = 56;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const yMax = Math.max(10, stream.maxCfs * 1.08);
  const xFor = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
  const yFor = (v) => padT + plotH - (Math.max(0, v) / yMax) * plotH;

  // Build predicted polyline
  const predPts = [];
  for (let i = 0; i < n; i++) {
    const v = stream.predictedCfs[i];
    if (v !== null) predPts.push(`${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}`);
  }

  // Build actual path segments (break cleanly across null gaps!)
  const actualSegs = [];
  let curSeg = [];
  const actualDots = [];
  for (let i = 0; i < n; i++) {
    const v = stream.actualCfs[i];
    if (v !== null) {
      const x = xFor(i).toFixed(1);
      const y = yFor(v).toFixed(1);
      curSeg.push(`${curSeg.length === 0 ? "M" : "L"}${x},${y}`);
      actualDots.push(`<circle cx="${x}" cy="${y}" r="2.6" fill="#2c5d7c" data-sf-pick-q="${i}" class="sf-svg-dot" />`);
    } else if (curSeg.length) {
      actualSegs.push(curSeg.join(" "));
      curSeg = [];
    }
  }
  if (curSeg.length) actualSegs.push(curSeg.join(" "));

  // Y gridlines (4 ticks)
  const yTicks = [0, 0.33, 0.67, 1.0].map((f) => {
    const val = yMax * f;
    const y = yFor(val);
    const lbl = val >= 1000 ? `${(val / 1000).toFixed(1).replace(/\.0$/, "")}k` : `${Math.round(val)}`;
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e3dfd6" stroke-width="1" />
      <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="sf-svg-tick">${esc(lbl)}</text>
    `;
  });

  // X year ticks (Q1 of each year)
  const xTicks = [];
  for (let i = 0; i < n; i++) {
    if (quarters[i].quarterNum === 1) {
      const x = xFor(i);
      xTicks.push(`
        <line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + 4}" stroke="#bbb6aa" stroke-width="1" />
        <text x="${x.toFixed(1)}" y="${H - 12}" text-anchor="middle" class="sf-svg-tick">${esc(quarters[i].year)}</text>
      `);
    }
  }

  // Clickable invisible columns to scrub directly from chart
  const colW = n > 1 ? plotW / (n - 1) : plotW;
  const hitZones = quarters
    .map(
      (q, i) =>
        `<rect x="${Math.max(padL, xFor(i) - colW / 2).toFixed(1)}" y="${padT}" width="${colW.toFixed(1)}" height="${plotH}" fill="transparent" class="sf-svg-hit" data-sf-pick-q="${i}"><title>${esc(q.label)}: Actual ${esc(formatCfs(stream.actualCfs[i]))} · Predicted ${esc(formatCfs(stream.predictedCfs[i]))}</title></rect>`
    )
    .join("");

  const activeX = xFor(activeIdx);
  const actNow = stream.actualCfs[activeIdx];
  const predNow = stream.predictedCfs[activeIdx];

  return `
    <svg class="sf-detail-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="10-year Actual vs Predicted discharge chart for ${esc(stream.name)}">
      ${yTicks.join("")}
      ${xTicks.join("")}
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#bbb6aa" stroke-width="1" />
      ${predPts.length ? `<polyline points="${predPts.join(" ")}" fill="none" stroke="#a84a28" stroke-width="2" stroke-linejoin="round" />` : ""}
      ${actualSegs.map((d) => `<path d="${d}" fill="none" stroke="#2c5d7c" stroke-width="2.2" stroke-linejoin="round" />`).join("")}
      ${actualDots.join("")}
      <line x1="${activeX.toFixed(1)}" y1="${padT}" x2="${activeX.toFixed(1)}" y2="${padT + plotH}" stroke="#1d2320" stroke-width="1.2" stroke-dasharray="3,2" />
      ${predNow !== null ? `<circle cx="${activeX.toFixed(1)}" cy="${yFor(predNow).toFixed(1)}" r="4.5" fill="#a84a28" stroke="#ffffff" stroke-width="1.5" />` : ""}
      ${actNow !== null ? `<circle cx="${activeX.toFixed(1)}" cy="${yFor(actNow).toFixed(1)}" r="4.5" fill="#2c5d7c" stroke="#ffffff" stroke-width="1.5" />` : ""}
      ${hitZones}
    </svg>
  `;
}

export function createStreamflowView(
  rootEl,
  {
    loadStreamflow = null,
    onStateChange = null,
    onNavigateView = null,
  } = {}
) {
  const state = {
    data: null,
    loading: false,
    error: null,
    isActive: false,
    quarterIdx: 0,
    selectedStreamId: "",
    scale: "per_stream", // "per_stream" | "log" | "linear"
    mode: "total", // "total" | "gw"
    pendingState: null,
    playTimer: null,
    eventsBound: false,
    shellRendered: false,
  };

  function emitStateChange() {
    if (typeof onStateChange === "function") {
      onStateChange(getState());
    }
  }

  function stopPlayback() {
    if (state.playTimer !== null) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    const playBtn = rootEl?.querySelector("#sf-btn-play");
    if (playBtn) {
      playBtn.textContent = "Play";
      playBtn.setAttribute("aria-pressed", "false");
    }
  }

  function startPlayback() {
    if (!state.data?.quarters?.length) return;
    stopPlayback();
    const playBtn = rootEl?.querySelector("#sf-btn-play");
    if (playBtn) {
      playBtn.textContent = "Pause";
      playBtn.setAttribute("aria-pressed", "true");
    }
    state.playTimer = setInterval(() => {
      if (!state.isActive || !state.data?.quarters?.length) {
        stopPlayback();
        return;
      }
      state.quarterIdx = (state.quarterIdx + 1) % state.data.quarters.length;
      updateDynamicUi();
    }, 450);
  }

  function setQuarterIdx(nextIdx, { notify = true } = {}) {
    if (!state.data?.quarters?.length) return;
    const maxIdx = state.data.quarters.length - 1;
    state.quarterIdx = Math.max(0, Math.min(maxIdx, Math.round(nextIdx)));
    updateDynamicUi();
    if (notify) emitStateChange();
  }

  function applyPendingOrDefaults() {
    if (!state.data) return;
    const p = state.pendingState || {};
    state.pendingState = null;

    if (p.scale && ["per_stream", "log", "linear"].includes(p.scale)) {
      state.scale = p.scale;
    }
    if (p.mode && ["total", "gw"].includes(p.mode)) {
      state.mode = p.mode;
    }
    if (p.q) {
      state.quarterIdx = findQuickJumpIndex(state.data.quarters, p.q);
    } else if (state.quarterIdx <= 0 || state.quarterIdx >= state.data.quarters.length) {
      state.quarterIdx = Math.max(0, state.data.quarters.length - 1);
    }
    if (p.stream && state.data.streams.some((s) => s.id === p.stream)) {
      state.selectedStreamId = p.stream;
    } else if (!state.selectedStreamId && state.data.streams.length) {
      state.selectedStreamId = state.data.streams[0].id;
    }
  }

  function bindEventsOnce() {
    if (state.eventsBound || !rootEl) return;
    state.eventsBound = true;
    bindDocsSubnav(rootEl, onNavigateView);

    rootEl.addEventListener("input", (ev) => {
      if (ev.target?.id === "sf-quarter-slider") {
        stopPlayback();
        setQuarterIdx(Number(ev.target.value), { notify: true });
      }
    });

    rootEl.addEventListener("click", (ev) => {
      const pickQ = ev.target?.closest?.("[data-sf-pick-q]");
      if (pickQ) {
        stopPlayback();
        setQuarterIdx(Number(pickQ.getAttribute("data-sf-pick-q")), { notify: true });
        return;
      }

      const btn = ev.target?.closest?.("button");
      if (btn) {
        if (btn.id === "sf-btn-play") {
          if (state.playTimer !== null) {
            stopPlayback();
            emitStateChange();
          } else {
            startPlayback();
          }
          return;
        }
        if (btn.id === "sf-btn-prev") {
          stopPlayback();
          setQuarterIdx(state.quarterIdx - 1, { notify: true });
          return;
        }
        if (btn.id === "sf-btn-next") {
          stopPlayback();
          setQuarterIdx(state.quarterIdx + 1, { notify: true });
          return;
        }
        const jumpId = btn.getAttribute("data-sf-jump");
        if (jumpId && state.data) {
          stopPlayback();
          setQuarterIdx(findQuickJumpIndex(state.data.quarters, jumpId), { notify: true });
          return;
        }
        const modeVal = btn.getAttribute("data-sf-mode");
        if (modeVal && ["total", "gw"].includes(modeVal)) {
          state.mode = modeVal;
          updateDynamicUi();
          emitStateChange();
          return;
        }
        const scaleVal = btn.getAttribute("data-sf-scale");
        if (scaleVal && ["per_stream", "log", "linear"].includes(scaleVal)) {
          state.scale = scaleVal;
          updateDynamicUi();
          emitStateChange();
          return;
        }
        if (btn.hasAttribute("data-sf-retry")) {
          state.error = null;
          activate(true);
          return;
        }
      }

      // Row click-to-inspect (ignore external link clicks)
      if (ev.target?.closest?.("a")) return;
      const row = ev.target?.closest?.("[data-sf-stream-row]");
      if (row) {
        const sid = row.getAttribute("data-sf-stream-row");
        if (sid && sid !== state.selectedStreamId) {
          state.selectedStreamId = sid;
          updateDynamicUi();
          emitStateChange();
        }
      }
    });

    if (typeof document !== "undefined") {
      document.addEventListener("keydown", (ev) => {
        if (!state.isActive || !state.data?.quarters?.length) return;
        const tag = String(ev.target?.tagName || "").toUpperCase();
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        if (ev.key === "ArrowLeft") {
          ev.preventDefault();
          stopPlayback();
          setQuarterIdx(state.quarterIdx - 1, { notify: true });
        } else if (ev.key === "ArrowRight") {
          ev.preventDefault();
          stopPlayback();
          setQuarterIdx(state.quarterIdx + 1, { notify: true });
        }
      });
    }
  }

  function updateDynamicUi() {
    if (!rootEl || !state.data || !state.shellRendered) return;
    const d = state.data;
    const q = d.quarters[state.quarterIdx] || { id: "", label: "—", season: "" };

    // Sync slider & quarter badge
    const slider = rootEl.querySelector("#sf-quarter-slider");
    if (slider) slider.value = String(state.quarterIdx);
    const qReadout = rootEl.querySelector("#sf-quarter-readout");
    if (qReadout) {
      qReadout.innerHTML = `<strong>${esc(q.label)}</strong>${q.season ? ` <span class="sf-q-season">· ${esc(q.season)}</span>` : ""}`;
    }
    const ctxEl = rootEl.querySelector("#sf-climate-badges");
    if (ctxEl) {
      const badges = [];
      if (q.snotelSweIn !== null && q.snotelSweIn !== undefined && Number.isFinite(Number(q.snotelSweIn))) {
        badges.push(`<span class="sf-ctx-badge num">SNOTEL Peak SWE: <strong>${esc(Number(q.snotelSweIn).toFixed(1))} in</strong></span>`);
      }
      if (q.jacPrecipMm !== null && q.jacPrecipMm !== undefined && Number.isFinite(Number(q.jacPrecipMm))) {
        badges.push(`<span class="sf-ctx-badge num">JAC Precip: <strong>${esc(Math.round(Number(q.jacPrecipMm)))} mm</strong></span>`);
      }
      if (q.climateNote) {
        badges.push(`<span class="sf-ctx-badge">${esc(q.climateNote)}</span>`);
      }
      ctxEl.innerHTML = badges.join("");
    }

    // Quick-jump active states
    rootEl.querySelectorAll("button[data-sf-jump]").forEach((btn) => {
      const jid = btn.getAttribute("data-sf-jump");
      const targetIdx = findQuickJumpIndex(d.quarters, jid);
      const isAct = targetIdx === state.quarterIdx;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-pressed", String(isAct));
    });

    // Mode & Scale buttons + legend
    rootEl.querySelectorAll("button[data-sf-mode]").forEach((btn) => {
      const act = btn.getAttribute("data-sf-mode") === state.mode;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", String(act));
    });
    const scaleWrap = rootEl.querySelector("#sf-scale-wrap");
    if (scaleWrap) scaleWrap.classList.toggle("is-hidden", state.mode === "gw");
    rootEl.querySelectorAll("button[data-sf-scale]").forEach((btn) => {
      const act = btn.getAttribute("data-sf-scale") === state.scale;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", String(act));
    });
    const legendEl = rootEl.querySelector("#sf-legend");
    if (legendEl) {
      legendEl.innerHTML =
        state.mode === "gw"
          ? `
            <span class="sf-legend-item"><span class="sf-swatch sf-swatch-gain" aria-hidden="true"></span> Gaining Reach (GW &rarr; Stream, +cfs)</span>
            <span class="sf-legend-item"><span class="sf-swatch sf-swatch-lose" aria-hidden="true"></span> Losing Reach (Stream &rarr; Aquifer, &minus;cfs)</span>
          `
          : `
            <span class="sf-legend-item"><span class="sf-swatch sf-swatch-actual" aria-hidden="true"></span> Actual (USGS Gauge, cfs)</span>
            <span class="sf-legend-item"><span class="sf-swatch sf-swatch-pred" aria-hidden="true"></span> Predicted (Routed + M8a GW, cfs)</span>
          `;
    }

    // Update each stream row in-place so bar widths smoothly transition (180ms)!
    for (const st of d.streams) {
      const row = rootEl.querySelector(`[data-sf-stream-row="${CSS.escape(st.id)}"]`);
      if (!row) continue;
      const isSelected = st.id === state.selectedStreamId;
      row.classList.toggle("is-selected", isSelected);
      row.setAttribute("aria-selected", String(isSelected));

      const act = st.actualCfs[state.quarterIdx];
      const pred = st.predictedCfs[state.quarterIdx];
      const gw = st.gwGainCfs[state.quarterIdx];
      const status = st.status[state.quarterIdx];

      const geom = computeBarGeometry({
        actualCfs: act,
        predictedCfs: pred,
        gwFluxCfs: gw,
        streamMaxCfs: st.maxCfs,
        globalMaxCfs: d.globalMaxCfs,
        gwMaxAbsCfs: d.globalMaxGwAbs,
        scale: state.scale,
        mode: state.mode,
      });

      const totalWrap = row.querySelector(".sf-bars-total");
      const gwWrap = row.querySelector(".sf-bars-gw");
      const axisMaxEl = row.querySelector(".sf-axis-max");

      if (state.mode === "gw") {
        totalWrap?.classList.add("is-hidden");
        gwWrap?.classList.remove("is-hidden");
        const gwBar = row.querySelector(".sf-bar-gw-fill");
        const gwTag = row.querySelector(".sf-gw-dir-tag");
        if (gwBar) {
          gwBar.style.left = `${geom.leftPct.toFixed(2)}%`;
          gwBar.style.width = `${Math.max(geom.gwValid ? 0.6 : 0, geom.widthPct).toFixed(2)}%`;
          gwBar.classList.toggle("is-gaining", geom.direction === "gaining");
          gwBar.classList.toggle("is-losing", geom.direction === "losing");
        }
        if (gwTag) {
          gwTag.textContent =
            geom.direction === "gaining"
              ? `Gaining ${formatCfs(gw, { signed: true })}`
              : geom.direction === "losing"
                ? `Losing ${formatCfs(gw, { signed: true })}`
                : "Near neutral (0 cfs)";
        }
        if (axisMaxEl) {
          axisMaxEl.textContent = `±${formatCfs(geom.axisMaxCfs)}`;
        }
      } else {
        totalWrap?.classList.remove("is-hidden");
        gwWrap?.classList.add("is-hidden");

        const actBar = row.querySelector(".sf-bar-actual");
        const missPill = row.querySelector(".sf-missing-pill");
        const predBar = row.querySelector(".sf-bar-pred");

        if (geom.actualMissing) {
          actBar?.classList.add("is-hidden");
          if (missPill) {
            missPill.classList.remove("is-hidden");
            missPill.textContent = getMissingGaugeLabel(status, st);
          }
        } else {
          missPill?.classList.add("is-hidden");
          if (actBar) {
            actBar.classList.remove("is-hidden");
            actBar.style.width = `${Math.max(1.2, geom.actualWidthPct).toFixed(2)}%`;
          }
        }
        if (predBar) {
          predBar.style.width = `${pred !== null ? Math.max(1.2, geom.predictedWidthPct).toFixed(2) : 0}%`;
        }
        if (axisMaxEl) {
          const scaleHint =
            state.scale === "log" ? "log10 max" : state.scale === "linear" ? "shared max" : "reach max";
          axisMaxEl.textContent = `${scaleHint}: ${formatCfs(geom.axisMaxCfs)}`;
        }
      }

      // Right-column numeric readouts
      const actNum = row.querySelector(".sf-val-actual");
      const predNum = row.querySelector(".sf-val-pred");
      const deltaNum = row.querySelector(".sf-val-delta");
      const gwBadge = row.querySelector(".sf-val-gw");
      const delta = formatDelta(act, pred);

      if (actNum) actNum.textContent = formatCfs(act);
      if (predNum) predNum.textContent = formatCfs(pred);
      if (deltaNum) {
        deltaNum.textContent = delta.text;
        deltaNum.className = `sf-val-delta num ${delta.signClass}`;
      }
      if (gwBadge) {
        const gwCls = gw > 0.05 ? "is-gaining" : gw < -0.05 ? "is-losing" : "";
        gwBadge.className = `sf-val-gw num ${gwCls}`;
        gwBadge.textContent = `M8a GW ${formatCfs(gw, { signed: true })}`;
      }
    }

    // Update 10-year click-to-inspect detail panel
    const detailHost = rootEl.querySelector("#sf-detail-panel");
    const selStream = d.streams.find((s) => s.id === state.selectedStreamId) || d.streams[0];
    if (detailHost && selStream) {
      const actNow = selStream.actualCfs[state.quarterIdx];
      const predNow = selStream.predictedCfs[state.quarterIdx];
      const gwNow = selStream.gwGainCfs[state.quarterIdx];
      const deltaNow = formatDelta(actNow, predNow);
      detailHost.innerHTML = `
        <div class="sf-detail-head">
          <div>
            <p class="sf-detail-kicker">10-Year Time Series · Click chart to scrub</p>
            <h3 class="sf-detail-title">${esc(selStream.name)}${selStream.reach ? ` — ${esc(selStream.reach)}` : ""}</h3>
            <p class="sf-detail-eq mono">${esc(selStream.formula)}</p>
          </div>
          <div class="sf-detail-stats num">
            <div class="sf-detail-stat">
              <span class="sf-detail-stat-k">10-Yr MedAE</span>
              <span class="sf-detail-stat-v">${esc(formatCfs(selStream.medaeCfs))}</span>
            </div>
            <div class="sf-detail-stat">
              <span class="sf-detail-stat-k">Mean Bias</span>
              <span class="sf-detail-stat-v">${esc(formatCfs(selStream.biasCfs, { signed: true }))}</span>
            </div>
            <div class="sf-detail-stat">
              <span class="sf-detail-stat-k">${esc(q.label)} Actual / Pred</span>
              <span class="sf-detail-stat-v">${esc(formatCfs(actNow))} / ${esc(formatCfs(predNow))}</span>
            </div>
            <div class="sf-detail-stat">
              <span class="sf-detail-stat-k">Delta · M8a GW</span>
              <span class="sf-detail-stat-v">${esc(deltaNow.text)} · ${esc(formatCfs(gwNow, { signed: true }))}</span>
            </div>
          </div>
        </div>
        <div class="sf-detail-chart-wrap">
          ${renderDetailSparklineSvg(selStream, d.quarters, state.quarterIdx)}
        </div>
        ${selStream.notes ? `<p class="micro-note" style="margin:6px 0 0 0;">${esc(selStream.notes)}</p>` : ""}
      `;
    }
  }

  function renderShell() {
    if (!rootEl) return;
    bindEventsOnce();

    if (state.loading && !state.data) {
      state.shellRendered = false;
      rootEl.innerHTML = `
        <div class="doc-page sf-page">
          ${renderDocsSubnavHtml("streamflow")}
          <p class="micro-note" style="padding:18px 0;">Loading 10-year USGS streamflow actual vs. predicted timeline…</p>
        </div>
      `;
      return;
    }

    if (state.error && !state.data) {
      state.shellRendered = false;
      rootEl.innerHTML = `
        <div class="doc-page sf-page">
          ${renderDocsSubnavHtml("streamflow")}
          <header class="briefing-header">
            <p class="briefing-kicker">10-YEAR STREAMFLOW VALIDATION · 2016 Q1 – 2026 Q3</p>
            <h1 class="briefing-h1">Streamflow Timeline: Actual vs. Predicted CFS</h1>
          </header>
          <div class="card-flat ds-offline-box">
            <p class="doc-kicker" style="margin:0 0 4px 0;color:var(--amber);">Streamflow Dataset Unavailable</p>
            <h2 style="margin:0 0 6px 0;font-size:16px;">Could not load <code>data/streamflow_10yr.json</code></h2>
            <p class="briefing-p" style="margin:0 0 12px 0;">
              The 43-quarter USGS gauge vs. M8a routed streamflow series is served from the generated <code>data/</code> bundle.
              Retry once the data build finishes.
            </p>
            <button type="button" class="btn-action btn-action-sm" data-sf-retry="1">Retry Loading Streamflow</button>
            <p class="micro-note" style="margin:10px 0 0 0;">Detail: ${esc(state.error?.message || "dataset unavailable")}</p>
          </div>
        </div>
      `;
      return;
    }

    const d = state.data;
    if (!d || !d.quarters.length) return;
    const firstQ = d.quarters[0]?.label || "2016 Q1";
    const lastQ = d.quarters[d.quarters.length - 1]?.label || "2026 Q3";
    const genStr = d.generatedAt ? fmtDateShort(d.generatedAt) : "";

    // Build year ticks along scrubber
    const yearTicksHtml = d.quarters
      .map((q, idx) => {
        if (q.quarterNum !== 1) return "";
        const pct = d.quarters.length > 1 ? (idx / (d.quarters.length - 1)) * 100 : 0;
        return `<span class="sf-year-tick num" style="left:${pct.toFixed(2)}%">${esc(q.year)}</span>`;
      })
      .join("");

    const quickJumpsHtml = STREAMFLOW_QUICK_JUMPS.map(
      (j) => `<button type="button" class="sf-jump-pill" data-sf-jump="${esc(j.id)}" aria-pressed="false">${esc(j.label)}</button>`
    ).join("");

    const rowsHtml = d.streams
      .map((st) => {
        const gaugeMarkup = st.gaugeUrl
          ? `<a class="sf-gauge-link mono" href="${esc(st.gaugeUrl)}" target="_blank" rel="noopener">USGS ${esc(st.gaugeId)} →</a>`
          : `<span class="sf-synoptic-tag">Synoptic Benchmark</span>`;
        return `
          <div class="sf-row" role="option" tabindex="0" aria-selected="false" data-sf-stream-row="${esc(st.id)}">
            <div class="sf-col-name">
              <div class="sf-stream-title">${esc(st.name)}</div>
              ${st.reach ? `<div class="sf-stream-reach">${esc(st.reach)}</div>` : ""}
              <div class="sf-stream-meta">${gaugeMarkup}</div>
              <div class="sf-stream-formula">${esc(st.formula)}</div>
            </div>

            <div class="sf-col-bars">
              <div class="sf-bars-total">
                <div class="sf-bar-lane">
                  <span class="sf-lane-lbl">Act</span>
                  <div class="sf-track">
                    <div class="sf-bar sf-bar-actual" style="width:0%"></div>
                    <div class="sf-missing-pill is-hidden"></div>
                  </div>
                </div>
                <div class="sf-bar-lane">
                  <span class="sf-lane-lbl">Pred</span>
                  <div class="sf-track">
                    <div class="sf-bar sf-bar-pred" style="width:0%"></div>
                  </div>
                </div>
              </div>

              <div class="sf-bars-gw is-hidden">
                <div class="sf-gw-track">
                  <div class="sf-gw-zero" aria-hidden="true"></div>
                  <div class="sf-bar-gw-fill" style="left:50%;width:0%"></div>
                </div>
                <div class="sf-gw-dir-tag num"></div>
              </div>

              <div class="sf-axis-foot">
                <span class="sf-axis-max num"></span>
                <span class="sf-inspect-hint">Inspect 10-yr curve →</span>
              </div>
            </div>

            <div class="sf-col-nums num">
              <div class="sf-num-pair">
                <span class="sf-num-k">Actual</span>
                <span class="sf-val-actual">—</span>
              </div>
              <div class="sf-num-pair">
                <span class="sf-num-k">Predicted</span>
                <span class="sf-val-pred">—</span>
              </div>
              <div class="sf-num-pair">
                <span class="sf-num-k">Delta</span>
                <span class="sf-val-delta">—</span>
              </div>
              <div class="sf-val-gw">M8a GW —</div>
            </div>
          </div>
        `;
      })
      .join("");

    rootEl.innerHTML = `
      <div class="doc-page sf-page">
        ${renderDocsSubnavHtml("streamflow")}

        <header class="briefing-header">
          <p class="briefing-kicker">10-YEAR STREAMFLOW VALIDATION · ${esc(firstQ)} – ${esc(lastQ)}</p>
          <h1 class="briefing-h1">Streamflow Timeline: Actual vs. Predicted CFS</h1>
          <p class="briefing-lead">
            ${esc(d.subtitle)} Scrub quarter by quarter across 10 years of wet snowpacks, drought summers, and winter
            baseflow—or click any river row below to inspect its full 43-quarter hydrograph.
          </p>
          <div class="briefing-meta-row num">
            <span>Model: ${esc(d.modelVersion)} (PRISM 800 m SWB + Differentiable EVT)</span>
            <span>${esc(d.quarters.length)} quarterly steps · ${esc(d.streams.length)} valley reaches</span>
            ${genStr ? `<span>Compiled ${esc(genStr)}</span>` : ""}
          </div>
        </header>

        <!-- Scrubber & Controls Card -->
        <section class="sf-scrubber-card" aria-label="10-year timeline controls">
          <div class="sf-scrubber-top">
            <div class="sf-transport-btns">
              <button type="button" id="sf-btn-play" class="btn-action btn-action-sm" aria-pressed="false">Play</button>
              <button type="button" id="sf-btn-prev" class="btn-secondary sf-step-btn" aria-label="Previous quarter">← Prev</button>
              <button type="button" id="sf-btn-next" class="btn-secondary sf-step-btn" aria-label="Next quarter">Next →</button>
            </div>
            <div id="sf-quarter-readout" class="sf-quarter-readout num"></div>
            <div id="sf-climate-badges" class="sf-climate-badges"></div>
          </div>

          <div class="sf-slider-block">
            <label for="sf-quarter-slider" class="sr-only">Select quarter between ${esc(firstQ)} and ${esc(lastQ)}</label>
            <input type="range" id="sf-quarter-slider" class="sf-quarter-slider" min="0" max="${Math.max(0, d.quarters.length - 1)}" step="1" value="${state.quarterIdx}">
            <div class="sf-year-ticks" aria-hidden="true">${yearTicksHtml}</div>
          </div>

          <div class="sf-jumps-row" role="group" aria-label="Hydrologic event quick jumps">
            <span class="sf-jumps-lbl">Quick jumps:</span>
            ${quickJumpsHtml}
          </div>
        </section>

        <!-- Mode, Scale & Legend Toolbar -->
        <div class="sf-controls-bar">
          <div class="sf-control-group">
            <span class="sf-ctrl-label">Metric</span>
            <div class="segmented" role="group" aria-label="Streamflow display mode">
              <button type="button" class="segmented-btn" data-sf-mode="total" aria-pressed="true">Total Streamflow (cfs)</button>
              <button type="button" class="segmented-btn" data-sf-mode="gw" aria-pressed="false">Modeled GW Exchange (±cfs)</button>
            </div>
          </div>

          <div id="sf-scale-wrap" class="sf-control-group">
            <span class="sf-ctrl-label">Bar Scale</span>
            <div class="segmented" role="group" aria-label="Horizontal bar scaling">
              <button type="button" class="segmented-btn" data-sf-scale="per_stream" aria-pressed="true">Per-Stream Scale</button>
              <button type="button" class="segmented-btn" data-sf-scale="log" aria-pressed="false">Shared Log10</button>
              <button type="button" class="segmented-btn" data-sf-scale="linear" aria-pressed="false">Shared Linear</button>
            </div>
          </div>

          <div id="sf-legend" class="sf-legend" aria-label="Bar color key"></div>
        </div>

        <!-- 6-Stream Paired Horizontal Bar Chart -->
        <section class="sf-chart-card" aria-label="Actual vs Predicted discharge by river reach">
          <div class="sf-rows" role="listbox" aria-label="Select a river to inspect its 10-year time series">
            ${rowsHtml}
          </div>
        </section>

        <!-- Click-to-Inspect 10-Year Detail Panel -->
        <section id="sf-detail-panel" class="sf-detail-card" aria-live="polite" aria-label="Selected stream 10-year hydrograph"></section>
      </div>
    `;

    state.shellRendered = true;
    updateDynamicUi();
  }

  function applyState(next = {}) {
    if (!next || typeof next !== "object") return;
    if (state.data) {
      state.pendingState = { ...next };
      applyPendingOrDefaults();
      if (state.shellRendered) updateDynamicUi();
    } else {
      state.pendingState = { ...(state.pendingState || {}), ...next };
    }
  }

  function getState() {
    const q = state.data?.quarters?.[state.quarterIdx]?.id || state.pendingState?.q || "";
    return {
      q,
      stream: state.selectedStreamId || state.pendingState?.stream || "",
      scale: state.scale,
      mode: state.mode,
    };
  }

  async function activate(forceReload = false) {
    state.isActive = true;
    if (!rootEl) return;
    if (state.data && !forceReload) {
      applyPendingOrDefaults();
      if (!state.shellRendered) renderShell();
      else updateDynamicUi();
      return;
    }
    if (state.loading) return;
    state.loading = true;
    state.error = null;
    renderShell();
    try {
      const raw = typeof loadStreamflow === "function" ? await loadStreamflow() : null;
      if (!raw) throw new Error("streamflow_10yr.json loader unavailable");
      state.data = normalizeStreamflowData(raw);
      applyPendingOrDefaults();
    } catch (err) {
      state.error = err;
    } finally {
      state.loading = false;
      renderShell();
    }
  }

  function deactivate() {
    state.isActive = false;
    stopPlayback();
  }

  return {
    activate,
    deactivate,
    applyState,
    getState,
    isLoaded: () => Boolean(state.data),
  };
}
