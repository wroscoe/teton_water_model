import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  SEARCH_CATEGORIES,
  STATIC_SEARCH_ITEMS,
  buildSiteSearchIndex,
  highlightSearchMatches,
  normalizeSearchText,
  searchSiteItems,
} from "../static/site_search.js";
import { parseUrlHash } from "../static/url_state.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

const catalogRaw = JSON.parse(
  fs.readFileSync(path.join(ROOT_DIR, "data", "data_sources_catalog.json"), "utf8")
);
const streamflowRaw = JSON.parse(
  fs.readFileSync(path.join(ROOT_DIR, "data", "streamflow_10yr.json"), "utf8")
);
const presetsRaw = JSON.parse(
  fs.readFileSync(path.join(ROOT_DIR, "data", "cross_sections_presets.json"), "utf8")
);

const VALID_STREAM_IDS = new Set((streamflowRaw.streams || []).map((s) => s.id));
const VALID_TRANSECT_IDS = new Set((presetsRaw.presets || []).map((p) => p.id));

// Match Unicode emoji pictographs while allowing editorial symbols (→, ↑, ↓, §, ·, –, —, ₃, ₄)
const EMOJI_RE = /[\p{Extended_Pictographic}]/u;
const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/;

test("STATIC_SEARCH_ITEMS integrity: unique IDs, valid categories, valid routes, zero PII/emails/emojis", () => {
  assert.ok(STATIC_SEARCH_ITEMS.length >= 60, `Expected >= 60 curated items, got ${STATIC_SEARCH_ITEMS.length}`);
  const seenIds = new Set();

  for (const item of STATIC_SEARCH_ITEMS) {
    assert.ok(item.id && typeof item.id === "string", "Item missing id");
    assert.ok(!seenIds.has(item.id), `Duplicate static search item id: ${item.id}`);
    seenIds.add(item.id);

    assert.ok(SEARCH_CATEGORIES[item.category], `Invalid category "${item.category}" on ${item.id}`);
    assert.ok(item.title && item.title.length >= 3, `Invalid title on ${item.id}`);

    const blob = [item.id, item.title, item.subtitle || "", ...(item.keywords || []), ...(item.aliases || [])].join(" ");
    assert.equal(EMAIL_RE.test(blob), false, `Email address found in search item ${item.id}`);
    assert.equal(EMOJI_RE.test(blob), false, `Emoji found in search item ${item.id}`);

    if (item.external) {
      assert.ok(typeof item.url === "string" && item.url.startsWith("https://"), `Invalid external url on ${item.id}`);
    } else {
      assert.ok(typeof item.hash === "string" && item.hash.startsWith("#"), `Missing internal hash on ${item.id}`);
      const parsed = parseUrlHash(item.hash);
      assert.ok(parsed && parsed.view, `Hash failed to parse on ${item.id}: ${item.hash}`);
      if (item.hash !== "#home") {
        assert.notEqual(parsed.view, "home", `Unexpected fallback to home for ${item.id}: ${item.hash}`);
      }
      if (parsed.view === "streamflow" && parsed.streamflow?.stream) {
        assert.ok(
          VALID_STREAM_IDS.has(parsed.streamflow.stream),
          `Invalid stream ID "${parsed.streamflow.stream}" in ${item.id}`
        );
      }
      if (parsed.params?.transect?.preset && parsed.params.transect.preset !== "custom") {
        assert.ok(
          VALID_TRANSECT_IDS.has(parsed.params.transect.preset),
          `Invalid transect preset "${parsed.params.transect.preset}" in ${item.id}`
        );
      }
    }
  }

  // Verify Next-20 targets resource entry exists with exact anchor target
  const next20 = STATIC_SEARCH_ITEMS.find((it) => it.id === "res-next20-targets");
  assert.ok(next20, "Missing res-next20-targets search item");
  assert.equal(next20.category, "Resource");
  assert.equal(next20.hash, "#model-testing");
  assert.equal(next20.scrollTarget, "mt-targets-head");
});

test("buildSiteSearchIndex hydrates all 25 datasets from data_sources_catalog.json without duplicates", () => {
  const staticIndex = buildSiteSearchIndex();
  const hydratedIndex = buildSiteSearchIndex({ catalog: catalogRaw });

  const catalogDatasetIds = [];
  for (const grp of catalogRaw.groups || []) {
    for (const ds of grp.items || []) {
      catalogDatasetIds.push(ds.id);
    }
  }
  assert.equal(catalogDatasetIds.length, 25, "Expected 25 datasets in data_sources_catalog.json");

  const hydratedIds = new Set(hydratedIndex.map((it) => it.id));
  assert.equal(hydratedIds.size, hydratedIndex.length, "Hydrated index contains duplicate IDs");
  assert.ok(hydratedIndex.length > staticIndex.length, "Hydration should expand dataset entries");

  for (const dsId of catalogDatasetIds) {
    const entry = hydratedIndex.find((it) => it.id === `ds:${dsId}`);
    assert.ok(entry, `Missing hydrated dataset entry ds:${dsId}`);
    assert.equal(entry.category, "Dataset");
    assert.equal(entry.hash, `#data-sources?ds=${encodeURIComponent(dsId)}`);
    const parsed = parseUrlHash(entry.hash);
    assert.equal(parsed.view, "data-sources");
    assert.equal(parsed.dataSources.ds, dsId);
  }
});

test("empty-focus Quick Jump order prioritizes Tools, Well Testing, and Submit Well Test", () => {
  const idx = buildSiteSearchIndex({ catalog: catalogRaw });
  const quick = searchSiteItems(idx, "");
  assert.equal(quick.length, 10);
  assert.ok(quick.every((r) => r.isQuickJump === true));

  assert.equal(quick[0].id, "tool-capture");
  assert.equal(quick[1].id, "tool-explore");
  assert.equal(quick[2].id, "tool-lab");
  assert.equal(quick[3].id, "tool-wastewater");
  assert.equal(quick[4].id, "res-well-testing");
  assert.equal(quick[5].id, "tool-flow3d");
  assert.equal(quick[6].id, "res-submit-well");
  assert.equal(quick[7].id, "tool-wells3d");
  assert.equal(quick[8].id, "tool-streamflow");
  assert.equal(quick[9].id, "story-pfas");
});

test("ranking & relevance across key user queries, chemical subscripts, and typos", () => {
  const idx = buildSiteSearchIndex({ catalog: catalogRaw });

  // Broad & specific domain queries
  const pfasIds = searchSiteItems(idx, "pfas", { limit: 6 }).map((r) => r.id);
  assert.equal(pfasIds[0], "story-pfas");
  assert.ok(pfasIds.slice(0, 4).includes("res-test-jac-pfas"));
  assert.ok(pfasIds.slice(0, 6).includes("layer-pfas"));

  const wellIds = searchSiteItems(idx, "well", { limit: 5 }).map((r) => r.id);
  assert.ok(wellIds.slice(0, 4).includes("tool-capture"));
  assert.ok(wellIds.slice(0, 4).includes("res-well-testing"));
  assert.ok(wellIds.slice(0, 4).includes("tool-wells3d"));

  const wellTestIds = searchSiteItems(idx, "well testing", { limit: 5 }).map((r) => r.id);
  assert.equal(wellTestIds[0], "res-well-testing");
  assert.equal(wellTestIds[1], "res-testing-dir");

  assert.equal(searchSiteItems(idx, "submit well test")[0]?.id, "res-submit-well");
  assert.equal(searchSiteItems(idx, "septic")[0]?.id, "tool-wastewater");
  assert.equal(searchSiteItems(idx, "hoback")[0]?.id, "story-hoback");
  assert.equal(searchSiteItems(idx, "pub place")[0]?.id, "story-pubplace");
  assert.equal(searchSiteItems(idx, "mogul")[0]?.id, "story-mogul");
  assert.equal(searchSiteItems(idx, "stream")[0]?.id, "tool-streamflow");
  assert.equal(searchSiteItems(idx, "river")[0]?.id, "tool-streamflow");
  assert.equal(searchSiteItems(idx, "river cfs")[0]?.id, "tool-streamflow");
  assert.equal(searchSiteItems(idx, "accuracy")[0]?.id, "page-model-testing");
  assert.equal(searchSiteItems(idx, "csv")[0]?.id, "page-data-sources");
  assert.equal(searchSiteItems(idx, "wseo")[0]?.id, "ds:wseo_wells");
  assert.equal(searchSiteItems(idx, "glossary")[0]?.id, "topic-glossary");
  assert.equal(searchSiteItems(idx, "next 20")[0]?.id, "res-next20-targets");
  assert.equal(searchSiteItems(idx, "most valuable well tests")[0]?.id, "res-next20-targets");

  // Subscript normalization
  assert.equal(normalizeSearchText("NO₃-N / NH₃-N"), "no3 n nh3 n");
  assert.ok(searchSiteItems(idx, "NO₃").some((r) => r.id === "layer-nitrate"));
  assert.ok(searchSiteItems(idx, "NH₃").some((r) => r.id === "layer-ammonia"));

  // Typo tolerance (edit distance <= 1 for tokens >= 4 chars)
  const bzTypo = searchSiteItems(idx, "benezene", { limit: 5 }).map((r) => r.id);
  assert.ok(bzTypo.includes("story-mogul"), `Expected story-mogul for "benezene", got ${bzTypo}`);
  assert.ok(bzTypo.includes("layer-benzene"), `Expected layer-benzene for "benezene", got ${bzTypo}`);

  const no3Typo = searchSiteItems(idx, "nitrte", { limit: 6 }).map((r) => r.id);
  assert.ok(no3Typo.includes("layer-nitrate"), `Expected layer-nitrate for "nitrte", got ${no3Typo}`);
});

test("highlightSearchMatches is XSS-safe and wraps matched tokens cleanly", () => {
  const malicious = '<script>alert("pfas")</script> & PFAS <img src=x onerror=alert(1)>';
  const html = highlightSearchMatches(malicious, ["pfas"]);

  assert.equal(html.includes("<script>"), false);
  assert.equal(html.includes("<img"), false);
  assert.ok(html.includes("&lt;script&gt;"));
  assert.ok(html.includes("&lt;img src=x onerror=alert(1)&gt;"));
  assert.ok(html.includes('<mark class="ss-mark">pfas</mark>'));
  assert.ok(html.includes('<mark class="ss-mark">PFAS</mark>'));

  // Only <mark class="ss-mark"> and </mark> tags may appear
  const stripped = html.replaceAll('<mark class="ss-mark">', "").replaceAll("</mark>", "");
  assert.equal(stripped.includes("<"), false);
  assert.equal(stripped.includes(">"), false);
});
