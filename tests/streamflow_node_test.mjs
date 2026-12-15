import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  computeBarGeometry,
  findQuickJumpIndex,
  formatCfs,
  formatDelta,
  getMissingGaugeLabel,
  normalizeStreamflowData,
} from "../static/streamflow.js";
import {
  filterCatalogGroups,
  formatBytesHuman,
  normalizeDataSourcesCatalog,
} from "../static/data_sources.js";
import {
  DOCS_SUBNAV_ITEMS,
  renderDocsSubnavHtml,
} from "../static/docs_subnav.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = path.resolve(__dirname, "../static");

test("computeBarGeometry: per_stream, log, linear, missing-gauge null, and gw modes", () => {
  // Per-stream scale lets 60 cfs Flat Creek use its full track alongside 11,258 cfs Snake
  const flatPerStream = computeBarGeometry({
    actualCfs: 54,
    predictedCfs: 60,
    streamMaxCfs: 60,
    globalMaxCfs: 11258,
    scale: "per_stream",
    mode: "total",
  });
  assert.equal(flatPerStream.actualMissing, false);
  assert.equal(Math.round(flatPerStream.actualWidthPct), 90);
  assert.equal(Math.round(flatPerStream.predictedWidthPct), 100);

  // Shared linear puts 60 cfs tiny relative to 11,258 cfs Snake
  const flatLinear = computeBarGeometry({
    actualCfs: 54,
    predictedCfs: 60,
    streamMaxCfs: 60,
    globalMaxCfs: 11258,
    scale: "linear",
    mode: "total",
  });
  assert.ok(flatLinear.predictedWidthPct < 1.0);
  assert.ok(flatLinear.actualWidthPct < flatLinear.predictedWidthPct);

  // Shared log10 makes 60 cfs clearly visible (~44% of log10(11259))
  const flatLog = computeBarGeometry({
    actualCfs: 54,
    predictedCfs: 60,
    streamMaxCfs: 60,
    globalMaxCfs: 11258,
    scale: "log",
    mode: "total",
  });
  assert.ok(flatLog.predictedWidthPct > 40 && flatLog.predictedWidthPct < 50);

  // Null actual returns actualMissing=true and width 0 (never a misleading 0 cfs bar)
  const missingAct = computeBarGeometry({
    actualCfs: null,
    predictedCfs: 42,
    streamMaxCfs: 80,
    globalMaxCfs: 11258,
    scale: "per_stream",
    mode: "total",
  });
  assert.equal(missingAct.actualMissing, true);
  assert.equal(missingAct.actualWidthPct, 0);
  assert.ok(missingAct.predictedWidthPct > 50);

  // GW exchange diverging mode: gaining (+) extends right from 50%, losing (-) extends left from 50%
  const gwGain = computeBarGeometry({
    gwFluxCfs: 241.1,
    gwMaxAbsCfs: 300,
    mode: "gw",
  });
  assert.equal(gwGain.direction, "gaining");
  assert.equal(gwGain.leftPct, 50);
  assert.ok(gwGain.widthPct > 35 && gwGain.widthPct <= 50);

  const gwLose = computeBarGeometry({
    gwFluxCfs: -131.4,
    gwMaxAbsCfs: 300,
    mode: "gw",
  });
  assert.equal(gwLose.direction, "losing");
  assert.ok(gwLose.leftPct < 50 && gwLose.leftPct > 20);
  assert.ok(Math.abs(gwLose.leftPct + gwLose.widthPct - 50) < 1e-6);
});

test("streamflow formatters, missing-gauge labels, and quick jumps", () => {
  assert.equal(formatCfs(null), "—");
  assert.equal(formatCfs(11258.4), "11,258 cfs");
  assert.equal(formatCfs(60.3), "60.3 cfs");
  assert.equal(formatCfs(-41.6, { signed: true }), "−41.6 cfs");
  assert.equal(formatCfs(72.8, { signed: true }), "+72.8 cfs");

  const dMissing = formatDelta(null, 45);
  assert.equal(dMissing.text, "—");
  assert.equal(dMissing.deltaCfs, null);

  const dClose = formatDelta(100, 105);
  assert.equal(dClose.signClass, "is-close");
  assert.ok(dClose.text.includes("+5 cfs"));
  assert.ok(dClose.text.includes("+5.0%"));

  assert.equal(getMissingGaugeLabel("winter_offline"), "Winter gauge offline");
  assert.equal(getMissingGaugeLabel("pre_gauge"), "Pre-gauge (< May 2022)");
  assert.equal(
    getMissingGaugeLabel("synoptic_benchmark", { synopticLabel: "Synoptic benchmark 20–35 cfs" }),
    "Synoptic benchmark 20–35 cfs"
  );

  const quarters = [
    { id: "2016-Q1" },
    { id: "2017-Q2" },
    { id: "2021-Q3" },
    { id: "2023-Q2" },
    { id: "2025-Q1" },
    { id: "2026-Q3" },
  ];
  assert.equal(findQuickJumpIndex(quarters, "2017_high_snow"), 1);
  assert.equal(findQuickJumpIndex(quarters, "2021_drought"), 2);
  assert.equal(findQuickJumpIndex(quarters, "2023_wet_spring"), 3);
  assert.equal(findQuickJumpIndex(quarters, "2025_baseflow"), 4);
  assert.equal(findQuickJumpIndex(quarters, "latest"), 5);
  assert.equal(findQuickJumpIndex(quarters, "2023-Q2"), 3);
});

test("normalizeStreamflowData handles sign conventions and computes 10-yr MedAE", () => {
  const norm = normalizeStreamflowData({
    gw_sign_convention: "aquifer_positive",
    quarters: ["2023-Q1", "2023-Q2", "2023-Q3"],
    streams: [
      {
        id: "fish_creek",
        name: "Fish Creek",
        usgs_site_id: "13016450",
        actual_cfs: [null, 200, 120],
        predicted_cfs: [55, 210, 110],
        gw_flux_cfs: [-45, -80, -60],
        actual_status: ["winter_offline", "ok", "ok"],
      },
    ],
  });
  assert.equal(norm.quarters.length, 3);
  assert.equal(norm.streams.length, 1);
  const fc = norm.streams[0];
  assert.equal(fc.actualCfs[0], null);
  assert.equal(fc.gwGainCfs[1], 80); // flipped from aquifer_positive to stream-gaining positive
  assert.equal(fc.medaeCfs, 10);
  assert.equal(fc.biasCfs, 0);
  assert.ok(fc.gaugeUrl.includes("13016450"));

  // Verify exact Track 1 build_streamflow_10yr.py contract (series[{pred_cfs, gw_cfs, actual_status}], ungauged_benchmark)
  const track1 = normalizeStreamflowData({
    model_version: "M8a",
    partial_note: "Covers 43 complete calendar quarters.",
    quarters: [
      { index: 0, id: "2023Q1", year: 2023, quarter: 1, label: "2023 Q1", season: "Winter", snotel_peak_swe_in: 38.4, jac_precip_mm: 92.1 },
      { index: 1, id: "2023Q2", year: 2023, quarter: 2, label: "2023 Q2", season: "Snowmelt", snotel_peak_swe_in: 38.4, jac_precip_mm: 141.0 },
    ],
    streams: [
      {
        id: "gros_ventre_zenith",
        name: "Gros Ventre River at Zenith",
        reach_subtitle: "Kelly -> Zenith",
        gauge_id: "13015000",
        gauge_url: "https://waterdata.usgs.gov/monitoring-location/13015000/",
        formula_label: "Kelly + M8a GW Loss",
        gw_role: "Major losing alluvial fan",
        stats: { n_obs: 1, medae_cfs: 14.5, bias_cfs: -14.5, max_cfs: 1500.0 },
        series: [
          { actual_cfs: null, actual_status: "seasonal_offline", pred_cfs: 120.5, gw_cfs: -95.2, upstream_cfs: 215.7 },
          { actual_cfs: 1480.0, actual_status: "observed", pred_cfs: 1465.5, gw_cfs: -130.1, upstream_cfs: 1595.6 },
        ],
      },
      {
        id: "spring_creek_wb",
        name: "West Bank Spring Creek",
        reach_subtitle: "Ungauged spring creek",
        gauge_id: "ungauged_benchmark",
        formula_label: "Direct M8a GW Discharge",
        benchmark_range_cfs: [20.0, 35.0],
        series: [
          { actual_cfs: null, actual_status: "ungauged_benchmark", pred_cfs: 22.4, gw_cfs: 22.4, upstream_cfs: 0.0 },
          { actual_cfs: null, actual_status: "ungauged_benchmark", pred_cfs: 26.8, gw_cfs: 26.8, upstream_cfs: 0.0 },
        ],
      },
    ],
  });
  assert.equal(track1.quarters[0].id, "2023-Q1");
  assert.equal(track1.quarters[0].snotelSweIn, 38.4);
  assert.equal(track1.streams[0].predictedCfs[0], 120.5);
  assert.equal(track1.streams[0].gwGainCfs[0], -95.2);
  assert.equal(getMissingGaugeLabel(track1.streams[0].status[0], track1.streams[0]), "Winter gauge offline");
  assert.equal(track1.streams[1].isSynoptic, true);
  assert.equal(track1.streams[1].gaugeUrl, "");
  assert.equal(getMissingGaugeLabel(track1.streams[1].status[0], track1.streams[1]), "Synoptic benchmark 20–35 cfs");
});

test("data_sources.js formatBytesHuman, normalization, and accordion filtering", () => {
  assert.equal(formatBytesHuman(null), "—");
  assert.equal(formatBytesHuman(-1), "—");
  assert.equal(formatBytesHuman(0), "0 B");
  assert.equal(formatBytesHuman(512), "512 B");
  assert.equal(formatBytesHuman(1536), "1.5 KB");
  assert.equal(formatBytesHuman(5 * 1024 * 1024), "5 MB");
  assert.equal(formatBytesHuman(2.45 * 1024 * 1024 * 1024), "2.45 GB");

  const catalog = normalizeDataSourcesCatalog({
    groups: [
      {
        id: "hydro",
        title: "Hydrology & Gauges",
        items: [
          {
            id: "usgs_gauges",
            name: "USGS Stream Gauges",
            agency: "USGS",
            count_label: "6 valley gauges",
            app_bytes: 120000,
            raw_mb: 14.5,
            what: "Continuous daily and quarterly river discharge.",
            how_used: "Validates M8a river-aquifer exchange.",
            url: "https://waterdata.usgs.gov/",
          },
          {
            id: "prism_swb",
            name: "PRISM 800 m Climate Grids",
            agency: "OSU PRISM",
            count_label: "43 quarters",
            app_bytes: 45000,
            raw_gb: 1.2,
            what: "Monthly precipitation and temperature rasters.",
            how_used: "Drives M8a Snow-Water-Balance recharge and EVT.",
          },
        ],
      },
      {
        id: "regs",
        title: "Regulatory & Wells",
        items: [
          {
            id: "wseo_wells",
            name: "WSEO Permitted Wells",
            agency: "WSEO",
            feature_count: 5847,
            count_unit: "wells",
            app_mb: 2.6,
            what: "Driller completion depths and static water levels (zero PII).",
            how_used: "Calibrates 3D hydraulic conductivity and blind 4 km holdouts.",
          },
        ],
      },
    ],
  });

  assert.equal(catalog.summary.datasetsCount, 3);
  assert.equal(catalog.summary.ownerPiiStored, 0);

  assert.equal(filterCatalogGroups(catalog.groups, "").length, 2);
  const prismMatches = filterCatalogGroups(catalog.groups, "prism evt");
  assert.equal(prismMatches.length, 1);
  assert.equal(prismMatches[0].items.length, 1);
  assert.equal(prismMatches[0].items[0].id, "prism_swb");

  const noneMatches = filterCatalogGroups(catalog.groups, "nonexistent_token_xyz");
  assert.equal(noneMatches.length, 0);
});

test("docs_subnav renders all 7 links and marks active view with aria-current=page", () => {
  assert.equal(DOCS_SUBNAV_ITEMS.length, 7);
  const html = renderDocsSubnavHtml("streamflow");
  assert.ok(html.includes('href="#wiki"'));
  assert.ok(html.includes('href="#data-sources"'));
  assert.ok(html.includes('href="#model-testing"'));
  assert.ok(html.includes('href="#testing-targets"'));
  assert.ok(html.includes('href="#streamflow"'));
  assert.ok(html.includes('href="#wastewater"'));
  assert.ok(html.includes('href="#well-testing"'));
  assert.ok(html.includes('data-docs-nav-view="streamflow" aria-current="page"'));
});

test("zero-emoji invariant across all new and edited Track 2 UI modules", () => {
  const emojiRe = /\p{Extended_Pictographic}/u;
  const files = [
    "docs_subnav.js",
    "data_sources.js",
    "lightbox.js",
    "model_testing.js",
    "testing_targets_map.js",
    "streamflow.js",
    "wastewater_map.js",
    "home.js",
    "wiki.js",
    "wiki_data.js",
    "wiki_methodology.js",
  ];
  for (const fname of files) {
    const src = fs.readFileSync(path.join(STATIC_DIR, fname), "utf8");
    assert.equal(
      emojiRe.test(src),
      false,
      `Unexpected emoji found in static/${fname}`
    );
  }
});
