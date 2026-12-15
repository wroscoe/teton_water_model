// Interactive "Qualify for a Free or Subsidized Water Quality Test" page (#well-testing).
// One-question-at-a-time wizard -> scroll-to-zoom click-to-pin map -> personalized results,
// with the complete directory of well testing services always listed below for everyone.
// Plain native ES module + vendored Leaflet; Tufte warm-paper editorial design, zero emojis.

import { addValleyTownLabelsLayer, createBasemapTileLayers } from "./map_layers.js";
import { appUrl, esc, fetchJson, safeUrl } from "./shared.js";
import {
  decodeRunsIntoScratch,
  evalBenzeneSiteConcentration,
  lonLatToMerc3857,
  parseTier1Buffer,
  prepareBenzeneSiteData,
} from "./valley_plumes.js";
import {
  ENTITY_TYPES,
  HOBACK_NITRATE_ANCHOR,
  JAC_CORRIDOR_POLY,
  KNOWN_TETON_AREAS,
  TESTING_DIRECTORY,
  WATER_SOURCES,
} from "./well_testing_data.js";
import { evaluateWellTestingOptions } from "./well_testing_logic.js";

const DEFAULT_MAP_CENTER = [43.475, -110.805];
const DEFAULT_MAP_ZOOM = 10;

const AREA_BY_ID = new Map(KNOWN_TETON_AREAS.map((a) => [a.id, a]));
const ENTITY_BY_ID = new Map(ENTITY_TYPES.map((e) => [e.id, e]));
const SOURCE_BY_ID = new Map(WATER_SOURCES.map((s) => [s.id, s]));

const TIER_CLASS = Object.freeze({
  free: "wt-pill-free",
  likely_free: "wt-pill-likely-free",
  subsidized: "wt-pill-subsidized",
  check: "wt-pill-check",
  standard: "wt-pill-standard",
  not_eligible: "wt-pill-ineligible",
});

const DIR_CAT_LABELS = Object.freeze({
  all: "All Services",
  local: "Local Programs",
  agency: "State & Federal Agencies",
  lab: "Certified Labs",
});

function telHref(phoneStr) {
  const digits = String(phoneStr || "").replace(/[^\d+]/g, "");
  return digits ? `tel:${digits}` : "";
}

function mailHref(emailStr) {
  const clean = String(emailStr || "").trim();
  return clean && clean.includes("@") ? `mailto:${encodeURIComponent(clean)}` : "";
}

function analyteCellClass(text) {
  const s = String(text || "").toLowerCase();
  if (s.startsWith("yes")) return "wt-cell-yes";
  if (s === "no") return "wt-cell-no";
  return "wt-cell-partial";
}

function decodeTier1Plane(tier1, cid, horizon, track) {
  const h = Math.max(0, Math.min(tier1.nHorizons - 1, horizon));
  const tr = Math.max(0, Math.min(tier1.nTracks - 1, track));
  const idx = (cid * tier1.nHorizons + h) * tier1.nTracks + tr;
  const off = tier1.tocBase + tier1.tocOffsets[idx];
  const len = tier1.tocLens[idx];
  const runs = tier1.tocRuns[idx];
  const out = new Uint8Array(tier1.nPix);
  if (len > 0 && runs > 0) {
    decodeRunsIntoScratch(tier1.bytes, off, len, runs, out);
  }
  return out;
}

export function createWellTestingView(
  rootEl,
  {
    loadVerifiedSources = null,
    onStateChange = null,
    onOpenExplorerAt = null,
    onOpenSubmitWell = null,
    onOpenTestingTargets = null,
  } = {}
) {
  const state = {
    step: "entity", // "entity" | "source" | "map" | "results"
    entity: "residential",
    entityChosen: false,
    src: "well",
    srcChosen: false,
    area: "",
    lat: null,
    lon: null,
    locationLabel: "",
    q: "",
    dirCategory: "all",
    showNotEligible: false,
  };

  let initialized = false;
  let dataLoadStarted = false;
  let silentSync = false;

  // Lazy-loaded screening datasets
  let verifiedFeatures = [];
  let plumeSampler = null;
  let benzeneSiteData = null;

  // Map references
  let map = null;
  let pinMarker = null;
  let lustLayerGroup = null;
  let mapReady = false;

  // Cached DOM nodes
  let els = {};

  function notifyState() {
    if (silentSync || typeof onStateChange !== "function") return;
    onStateChange(getState());
  }

  function getState() {
    return {
      entity: state.entity,
      src: state.src,
      area: state.area || "",
      lat: Number.isFinite(state.lat) ? state.lat : null,
      lon: Number.isFinite(state.lon) ? state.lon : null,
      q: state.q || "",
    };
  }

  function needsSourceStep() {
    return state.entity !== "pws";
  }

  function sampleModelAt(lat, lon) {
    let modeledPfasPpt = null;
    let modeledNitrateMgL = null;
    let modeledBenzenePpb = null;

    if (plumeSampler && Number.isFinite(lat) && Number.isFinite(lon)) {
      const { tier1, pfasMeta, pfasL1, pfasWS, nitrateMeta, nitrateL1, nitrateWS } = plumeSampler;
      const [mx, my] = lonLatToMerc3857(lon, lat);
      const col = Math.floor((mx - tier1.xMin) / tier1.dx);
      const row = Math.floor((tier1.yMax - my) / tier1.dy);
      if (col >= 0 && col < tier1.nx && row >= 0 && row < tier1.ny) {
        const pix = row * tier1.nx + col;
        if (tier1.activeMap[pix] >= 0) {
          if (pfasMeta && pfasL1 && pfasWS) {
            const c1 = pfasMeta.tables.qToConc[pfasL1[pix]] || 0;
            const c2 = pfasMeta.tables.qToConc[pfasWS[pix]] || 0;
            modeledPfasPpt = Math.max(c1, c2);
          }
          if (nitrateMeta && nitrateL1 && nitrateWS) {
            const n1 = nitrateMeta.tables.qToConc[nitrateL1[pix]] || 0;
            const n2 = nitrateMeta.tables.qToConc[nitrateWS[pix]] || 0;
            modeledNitrateMgL = Math.max(n1, n2);
          }
        }
      }
    }

    if (benzeneSiteData && Number.isFinite(lat) && Number.isFinite(lon)) {
      try {
        const bz = evalBenzeneSiteConcentration(lat, lon, {
          siteData: benzeneSiteData,
          year: 2026,
          scenario: "historical",
          horizon: 3,
          confidence: "holistic",
        });
        if (Number.isFinite(bz)) modeledBenzenePpb = bz;
      } catch {
        // Fallback silently
      }
    }

    return { modeledPfasPpt, modeledNitrateMgL, modeledBenzenePpb };
  }

  function startLazyDataLoads() {
    if (dataLoadStarted) return;
    dataLoadStarted = true;

    const vsPromise = (
      typeof loadVerifiedSources === "function"
        ? loadVerifiedSources()
        : fetchJson("data/verified_sources.geojson")
    )
      .then((geo) => {
        verifiedFeatures = Array.isArray(geo?.features) ? geo.features : [];
        renderLustMapMarkers();
        if (state.step === "results") updateEvaluationUI();
      })
      .catch(() => null);

    const tier1Url = appUrl("data/valley_plumes_2026_init.bin");
    const tier1Promise = fetch(tier1Url)
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.arrayBuffer();
      })
      .then((buf) => {
        const tier1 = parseTier1Buffer(buf);
        const track = tier1.nTracks > 1 ? 1 : 0;
        const wsH = Math.min(3, tier1.nHorizons - 1);
        const pfasMeta = tier1.contamMeta.find((m) => m.id === "pfas") || null;
        const nitrateMeta = tier1.contamMeta.find((m) => m.id === "nitrate") || null;
        plumeSampler = {
          tier1,
          pfasMeta,
          pfasL1: pfasMeta ? decodeTier1Plane(tier1, pfasMeta.cid, 0, track) : null,
          pfasWS: pfasMeta ? decodeTier1Plane(tier1, pfasMeta.cid, wsH, track) : null,
          nitrateMeta,
          nitrateL1: nitrateMeta ? decodeTier1Plane(tier1, nitrateMeta.cid, 0, track) : null,
          nitrateWS: nitrateMeta ? decodeTier1Plane(tier1, nitrateMeta.cid, wsH, track) : null,
        };
        if (state.step === "results") updateEvaluationUI();
      })
      .catch(() => null);

    const bzPromise = fetchJson("data/benzene_plumes_site.json")
      .then((raw) => {
        benzeneSiteData = prepareBenzeneSiteData(raw);
        if (state.step === "results") updateEvaluationUI();
      })
      .catch(() => null);

    Promise.allSettled([vsPromise, tier1Promise, bzPromise]);
  }

  function renderShell() {
    if (!rootEl) return;

    const entityButtonsHtml = ENTITY_TYPES.map((ent) => {
      return `
        <button
          type="button"
          class="wt-choice-card"
          data-wt-entity="${esc(ent.id)}"
        >
          <span class="wt-choice-body">
            <span class="wt-choice-title">${esc(ent.label)}</span>
            <span class="wt-choice-desc">${esc(ent.summary)}</span>
          </span>
          <span class="wt-choice-arrow" aria-hidden="true">→</span>
        </button>
      `;
    }).join("");

    const sourceButtonsHtml = WATER_SOURCES.map((ws) => {
      return `
        <button
          type="button"
          class="wt-choice-card wt-choice-card-lg"
          data-wt-src="${esc(ws.id)}"
        >
          <span class="wt-choice-body">
            <span class="wt-choice-title">${esc(ws.label)}</span>
            <span class="wt-choice-desc">${esc(ws.summary)}</span>
          </span>
          <span class="wt-choice-arrow" aria-hidden="true">→</span>
        </button>
      `;
    }).join("");

    const dirFilterHtml = Object.entries(DIR_CAT_LABELS)
      .map(([cat, label]) => {
        const active = state.dirCategory === cat;
        return `<button type="button" class="segmented-btn${active ? " is-active" : ""}" data-wt-dir-cat="${esc(cat)}" aria-pressed="${active ? "true" : "false"}">${esc(label)}</button>`;
      })
      .join("");

    rootEl.innerHTML = `
      <div class="wt-page">
        <header class="briefing-header wt-header">
          <div class="wt-header-top">
            <p class="briefing-kicker">TETON COUNTY &amp; TETON VALLEY · WATER TESTING CHECK</p>
            <a href="#wt-directory-heading" id="wt-jump-dir" class="wt-jump-link">All Testing Services ↓</a>
          </div>
          <h1 class="briefing-h1">Qualify for a Free Water Quality Test</h1>
          <p class="briefing-lead">
            Answer two quick questions and click your location on the map to see which free programs,
            subsidized local kits, or EPA-certified labs apply to you—and what each one costs.
          </p>
          <div class="wt-bridge-strip" role="note">
            <span class="wt-bridge-lead">Already have a lab report?</span>
            <button type="button" class="btn-link wt-bridge-btn" data-wt-submit-well="1">Submit your test to improve the model →</button>
            <span class="wt-bridge-sep" aria-hidden="true">·</span>
            <button type="button" class="btn-link wt-bridge-btn" data-wt-testing-targets="1">See where tests help most →</button>
          </div>
        </header>

        <section class="wt-wizard" aria-label="Step-by-step well testing eligibility check">
          <nav class="wt-progress" id="wt-progress" aria-label="Eligibility check progress"></nav>

          <!-- STEP 1: ENTITY -->
          <div class="wt-stage" id="wt-stage-entity" data-wt-stage="entity">
            <div class="wt-stage-head">
              <span class="wt-step-num num" id="wt-entity-step-lbl">Question 1 of 3</span>
              <h2 class="wt-stage-title">Who uses this water?</h2>
              <p class="wt-stage-sub">Select your property or organization type to continue.</p>
            </div>
            <div class="wt-choice-list" id="wt-entity-grid" role="group" aria-label="Property or entity type">
              ${entityButtonsHtml}
            </div>
            <details class="wt-pws-details">
              <summary>Not sure if a business, lodge, or HOA well is a Public Water System?</summary>
              <div class="wt-pws-body">
                <p>
                  Under federal Safe Drinking Water Act (SDWA) rules, a well or spring is regulated as a
                  <strong>Public Water System (PWS)</strong> if it serves <strong>at least 25 people per day for at least 60 days per year</strong>
                  (such as a restaurant, lodge, guest ranch, campground, church, or workplace) OR has <strong>15 or more service connections</strong>
                  (such as an HOA or subdivision shared well).
                </p>
                <p>
                  Wyoming is the only U.S. state without state SDWA primacy: all Wyoming PWS compliance samples are regulated directly by
                  <strong>U.S. EPA Region 8</strong> (<a href="tel:3033126010">(303) 312-6010</a> ·
                  <a href="mailto:r8dwu@epa.gov">r8dwu@epa.gov</a>) and must be analyzed by an EPA Region 8–certified lab.
                </p>
              </div>
            </details>
          </div>

          <!-- STEP 2: WATER SOURCE -->
          <div class="wt-stage is-hidden" id="wt-stage-source" data-wt-stage="source">
            <div class="wt-stage-nav">
              <button type="button" class="btn-text wt-back-btn" data-wt-back="entity">← Back</button>
              <span class="wt-step-num num">Question 2 of 3</span>
            </div>
            <div class="wt-stage-head">
              <h2 class="wt-stage-title">Where does your water come from?</h2>
              <p class="wt-stage-sub">Private wells and municipal tap hookups qualify for different testing programs.</p>
            </div>
            <div class="wt-choice-list wt-choice-list-2col" id="wt-source-bar" role="group" aria-label="Water source">
              ${sourceButtonsHtml}
            </div>
          </div>

          <!-- STEP 3: MAP LOCATION -->
          <div class="wt-stage is-hidden" id="wt-stage-map" data-wt-stage="map">
            <div class="wt-stage-nav">
              <button type="button" class="btn-text wt-back-btn" id="wt-map-back-btn">← Back</button>
              <span class="wt-step-num num" id="wt-map-step-lbl">Question 3 of 3</span>
            </div>
            <div class="wt-stage-head wt-stage-head-compact">
              <h2 class="wt-stage-title">Click your location on the map</h2>
              <p class="wt-stage-sub">Scroll to zoom in, drag to pan, then click your property or well to see your results.</p>
            </div>
            <div class="wt-map-panel">
              <div id="wt-leaflet-map" class="wt-map-canvas wt-map-canvas-lg" aria-label="Interactive well testing location map"></div>
              <div class="wt-map-legend" aria-label="Screening map key">
                <span class="wt-legend-item"><span class="wt-legend-swatch wt-sw-pfas" aria-hidden="true"></span>JAC East-Bank PFAS Corridor</span>
                <span class="wt-legend-item"><span class="wt-legend-swatch wt-sw-nitrate" aria-hidden="true"></span>Hoback CSM Nitrate Zone</span>
                <span class="wt-legend-item"><span class="wt-legend-swatch wt-sw-lust" aria-hidden="true"></span>Open WDEQ LUST / VRP</span>
              </div>
            </div>
          </div>

          <!-- STEP 4: RESULTS -->
          <div class="wt-results-stage is-hidden" id="wt-stage-results" data-wt-stage="results">
            <div class="wt-summary-bar" id="wt-summary-bar"></div>

            <section class="wt-signals-section" aria-label="Geographic screening readout">
              <div class="wt-signals-bar" id="wt-signals-bar"></div>
            </section>

            <section class="wt-options-section" aria-labelledby="wt-options-heading">
              <div class="wt-section-head">
                <div>
                  <h2 id="wt-options-heading" class="briefing-h2 wt-h2-clean">Your Testing Options &amp; Estimated Costs</h2>
                  <p class="micro-note wt-sub-note">Sorted by lowest out-of-pocket cost and highest relevance. Always confirm parcel boundaries, grant windows, and fees directly with the agency.</p>
                </div>
                <label class="wt-toggle-ineligible">
                  <input type="checkbox" id="wt-toggle-show-ineligible">
                  <span id="wt-toggle-ineligible-label">Show not-eligible programs</span>
                </label>
              </div>

              <div id="wt-headline-banner" class="wt-headline-banner" role="status" aria-live="polite"></div>
              <div id="wt-options-list" class="wt-options-list"></div>
              <div id="wt-results-contribute-strip" class="wt-results-contribute-strip">
                <p class="wt-results-contribute-text">Once your lab results come back, sharing anonymized results helps sharpen predictions for neighbors.</p>
                <div class="wt-results-contribute-actions">
                  <button type="button" class="home-btn-secondary wt-btn-sm" data-wt-submit-well="1">Submit Well Test →</button>
                  <button type="button" class="btn-link" data-wt-testing-targets="1">Priority Testing Map →</button>
                </div>
              </div>
              <div id="wt-ineligible-wrap" class="wt-ineligible-wrap is-hidden"></div>
            </section>

            <section class="wt-matrix-section" aria-labelledby="wt-matrix-heading">
              <h2 id="wt-matrix-heading" class="briefing-h2">Quick Comparison Matrix: What Each Test Covers</h2>
              <p class="briefing-p wt-matrix-lead">
                No single low-cost test covers everything. The local Health Department ($20) tests <strong>bacteria only</strong>,
                while TCD's Comprehensive Kit ($50) covers bacteria, nitrate, and metals — neither includes PFAS or fuel VOCs/benzene.
              </p>
              <div class="table-wrap">
                <table class="compact-table doc-table wt-matrix-table">
                  <thead>
                    <tr>
                      <th scope="col">Program / Lab</th>
                      <th scope="col">Your Est. Cost</th>
                      <th scope="col">EPA / Regulatory Use</th>
                      <th scope="col">Bacteria</th>
                      <th scope="col">Nitrate</th>
                      <th scope="col">Metals (Pb/As)</th>
                      <th scope="col">PFAS</th>
                      <th scope="col">Benzene / VOCs</th>
                    </tr>
                  </thead>
                  <tbody id="wt-matrix-tbody"></tbody>
                </table>
              </div>
            </section>
          </div>
        </section>

        <!-- ALWAYS VISIBLE AT BOTTOM FOR EVERYONE -->
        <section class="wt-directory-section" id="wt-directory-section" aria-labelledby="wt-directory-heading">
          <div class="wt-section-head wt-dir-head">
            <div>
              <h2 id="wt-directory-heading" class="briefing-h2 wt-h2-clean">All Well Testing Services (Directory for Everyone)</h2>
              <p class="micro-note wt-sub-note">Complete contact reference for local programs, state &amp; federal agencies, and EPA Region 8–certified commercial laboratories.</p>
            </div>
          </div>
          <div class="wt-dir-controls">
            <div class="segmented wt-dir-seg" id="wt-dir-cat-bar" role="group" aria-label="Filter directory by category">
              ${dirFilterHtml}
            </div>
            <div class="wt-dir-search-wrap">
              <label class="sr-only" for="wt-dir-search">Filter directory</label>
              <input
                type="search"
                id="wt-dir-search"
                class="wt-input wt-input-sm"
                placeholder="Filter by lab, town, PFAS, nitrate, EPA, ID…"
                value="${esc(state.q)}"
              >
            </div>
          </div>
          <div id="wt-dir-count" class="micro-note wt-dir-count num"></div>
          <div id="wt-dir-grid" class="wt-dir-grid"></div>
        </section>

        <footer class="wt-footer-note" aria-label="Data sources and eligibility caveats">
          <h3 class="wt-footer-title">Primary Sources &amp; Honesty Caveat</h3>
          <p>
            Program rules, fees, and contacts are compiled from primary agency sources: Teton Conservation District (TCD),
            Protect Our Water Jackson Hole (POWJH), Teton County Health Department Water Lab, Jackson Hole Airport Board PFAS Program,
            Wyoming DEQ Water Quality &amp; Storage Tank Programs (LUST/VRP, WIIN Sec. 2107, EPA EC-SDC PFAS MAP),
            U.S. EPA Region 8 Wyoming Drinking Water Program, Friends of the Teton River (H2-KNOW), and USGS/WSEO well records.
          </p>
          <p>
            <strong>Verify before sampling:</strong> Free grant voucher pools, agency sampling windows, parcel eligibility boundaries,
            and commercial lab fees change periodically. Spatial screening here combines documented agency boundaries and open WDEQ sites
            with directional prototype groundwater models — it is a planning guide, not a guarantee of free coverage or a substitute for
            confirming eligibility directly with the administering agency.
          </p>
        </footer>
      </div>
    `;

    els = {
      jumpDir: rootEl.querySelector("#wt-jump-dir"),
      progress: rootEl.querySelector("#wt-progress"),
      stageEntity: rootEl.querySelector("#wt-stage-entity"),
      stageSource: rootEl.querySelector("#wt-stage-source"),
      stageMap: rootEl.querySelector("#wt-stage-map"),
      stageResults: rootEl.querySelector("#wt-stage-results"),
      entityGrid: rootEl.querySelector("#wt-entity-grid"),
      sourceBar: rootEl.querySelector("#wt-source-bar"),
      mapBackBtn: rootEl.querySelector("#wt-map-back-btn"),
      mapStepLbl: rootEl.querySelector("#wt-map-step-lbl"),
      mapEl: rootEl.querySelector("#wt-leaflet-map"),
      summaryBar: rootEl.querySelector("#wt-summary-bar"),
      signalsBar: rootEl.querySelector("#wt-signals-bar"),
      headlineBanner: rootEl.querySelector("#wt-headline-banner"),
      optionsList: rootEl.querySelector("#wt-options-list"),
      ineligibleWrap: rootEl.querySelector("#wt-ineligible-wrap"),
      toggleShowIneligible: rootEl.querySelector("#wt-toggle-show-ineligible"),
      toggleIneligibleLabel: rootEl.querySelector("#wt-toggle-ineligible-label"),
      matrixTbody: rootEl.querySelector("#wt-matrix-tbody"),
      dirSection: rootEl.querySelector("#wt-directory-section"),
      dirCatBar: rootEl.querySelector("#wt-dir-cat-bar"),
      dirSearch: rootEl.querySelector("#wt-dir-search"),
      dirCount: rootEl.querySelector("#wt-dir-count"),
      dirGrid: rootEl.querySelector("#wt-dir-grid"),
    };

    bindEvents();
    renderStepUI();
    renderDirectory();
  }

  function initMap() {
    if (mapReady || !els.mapEl || typeof L === "undefined") return;
    mapReady = true;

    map = L.map(els.mapEl, {
      center: DEFAULT_MAP_CENTER,
      zoom: DEFAULT_MAP_ZOOM,
      zoomControl: true,
      scrollWheelZoom: true,
    });

    const baseLayers = createBasemapTileLayers(L, "light");
    baseLayers.forEach((layer) => layer.addTo(map));

    if (!map.getPane("townLabelsPane")) {
      const p = map.createPane("townLabelsPane");
      p.style.zIndex = "460";
      p.style.pointerEvents = "none";
    }
    addValleyTownLabelsLayer(L, map, { pane: "townLabelsPane" });

    // JAC East-Bank PFAS Eligibility Corridor polygon
    const jacLatLngs = JAC_CORRIDOR_POLY.map(([lon, lat]) => [lat, lon]);
    L.polygon(jacLatLngs, {
      color: "#2c5d7c",
      weight: 2,
      dashArray: "5 4",
      fillColor: "#2c5d7c",
      fillOpacity: 0.14,
    })
      .bindTooltip("JAC East-Bank PFAS Eligibility Corridor (confirm parcel with JAC)", {
        sticky: true,
      })
      .addTo(map);

    // Hoback Junction CSM Nitrate Zone ring (2.2 km core)
    L.circle([HOBACK_NITRATE_ANCHOR.lat, HOBACK_NITRATE_ANCHOR.lon], {
      radius: HOBACK_NITRATE_ANCHOR.coreKm * 1000,
      color: "#a84a28",
      weight: 2,
      dashArray: "5 4",
      fillColor: "#a84a28",
      fillOpacity: 0.11,
    })
      .bindTooltip("Hoback Junction CSM High-Nitrate Terrace (2.2 km core)", {
        sticky: true,
      })
      .addTo(map);

    lustLayerGroup = L.layerGroup().addTo(map);
    renderLustMapMarkers();

    map.on("click", (e) => {
      if (!e?.latlng) return;
      pickLocationAndShowResults({
        lat: Number(e.latlng.lat.toFixed(5)),
        lon: Number(e.latlng.lng.toFixed(5)),
        label: "Pinned location",
      });
    });

    syncMapPin({ panMap: false });
  }

  function renderLustMapMarkers() {
    if (!lustLayerGroup || typeof L === "undefined") return;
    lustLayerGroup.clearLayers();
    for (const feat of verifiedFeatures) {
      const props = feat?.properties || {};
      const cat = String(props.category || "").toLowerCase();
      const status = String(props.status || "").toLowerCase();
      const isOpen =
        cat === "lust_open" ||
        (cat === "vrp" && (status.includes("open") || status.includes("active")));
      if (!isOpen) continue;
      const coords = feat?.geometry?.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const lon = Number(coords[0]);
      const lat = Number(coords[1]);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;

      const marker = L.circleMarker([lat, lon], {
        radius: 6,
        color: "#ffffff",
        weight: 1.5,
        fillColor: "#8c2d52",
        fillOpacity: 0.92,
      });
      const label = props.name || props.id || "Open WDEQ Site";
      const sub = props.alt_id ? `WDEQ ${props.alt_id} · ${props.status || "Open"}` : props.status || "Open";
      marker.bindTooltip(`${label} (${sub})`, { direction: "top" });
      marker.on("click", (ev) => {
        L.DomEvent.stopPropagation(ev);
        pickLocationAndShowResults({
          lat: Number(lat.toFixed(5)),
          lon: Number(lon.toFixed(5)),
          label: `Near ${label}`,
        });
      });
      marker.addTo(lustLayerGroup);
    }
  }

  function makePinIcon() {
    return L.divIcon({
      className: "wt-pin-icon",
      html: `<svg width="26" height="34" viewBox="0 0 26 34" aria-hidden="true"><path d="M13 1C6.9 1 2 5.9 2 12c0 8.2 11 20.5 11 20.5S24 20.2 24 12C24 5.9 19.1 1 13 1z" fill="#a84a28" stroke="#ffffff" stroke-width="2"/><circle cx="13" cy="12" r="4.2" fill="#f7f6f2"/></svg>`,
      iconSize: [26, 34],
      iconAnchor: [13, 33],
    });
  }

  function syncMapPin({ panMap = false } = {}) {
    if (!map || typeof L === "undefined") return;
    if (Number.isFinite(state.lat) && Number.isFinite(state.lon)) {
      const latlng = [state.lat, state.lon];
      if (!pinMarker) {
        pinMarker = L.marker(latlng, {
          draggable: true,
          icon: makePinIcon(),
          zIndexOffset: 600,
        }).addTo(map);
        pinMarker.on("dragend", () => {
          const pos = pinMarker.getLatLng();
          pickLocationAndShowResults({
            lat: Number(pos.lat.toFixed(5)),
            lon: Number(pos.lng.toFixed(5)),
            label: "Pinned location",
          });
        });
      } else {
        pinMarker.setLatLng(latlng);
      }
      if (panMap) {
        const targetZoom = Math.max(map.getZoom(), 11);
        map.setView(latlng, targetZoom, { animate: false });
      }
    } else if (pinMarker) {
      map.removeLayer(pinMarker);
      pinMarker = null;
      if (panMap) {
        map.setView(DEFAULT_MAP_CENTER, DEFAULT_MAP_ZOOM, { animate: false });
      }
    }
  }

  function refreshMapViewport({ panMap = false } = {}) {
    initMap();
    if (!map) return;
    requestAnimationFrame(() => {
      map.invalidateSize();
      syncMapPin({ panMap });
    });
    setTimeout(() => {
      map?.invalidateSize();
    }, 150);
  }

  function pickLocationAndShowResults({ lat, lon, area = "", label = "" } = {}) {
    state.lat = Number(Number(lat).toFixed(5));
    state.lon = Number(Number(lon).toFixed(5));
    state.area = area || "";
    state.locationLabel = label || (area && AREA_BY_ID.get(area)?.label) || "Pinned location";
    state.entityChosen = true;
    state.srcChosen = true;
    state.step = "results";
    syncMapPin({ panMap: false });
    renderStepUI();
    notifyState();
    scrollToWizardTop();
  }

  function scrollToWizardTop() {
    const viewSection = rootEl?.closest?.("#view-testing");
    if (viewSection && typeof viewSection.scrollTo === "function") {
      viewSection.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function setStep(nextStep, { panMap = false } = {}) {
    state.step = nextStep;
    renderStepUI({ panMap });
  }

  function renderProgressBar() {
    if (!els.progress) return;
    const includeSource = needsSourceStep();
    const hasLocation = Number.isFinite(state.lat) && Number.isFinite(state.lon);

    const steps = [
      { id: "entity", num: 1, label: "Who", done: state.entityChosen || state.step !== "entity", reachable: true },
      ...(includeSource
        ? [
            {
              id: "source",
              num: 2,
              label: "Water Source",
              done: state.srcChosen || state.step === "map" || state.step === "results",
              reachable: state.entityChosen || state.step !== "entity",
            },
          ]
        : []),
      {
        id: "map",
        num: includeSource ? 3 : 2,
        label: "Map Location",
        done: hasLocation && state.step === "results",
        reachable: state.entityChosen && (!includeSource || state.srcChosen || state.step === "map" || state.step === "results"),
      },
      {
        id: "results",
        num: includeSource ? 4 : 3,
        label: "Your Costs",
        done: false,
        reachable: hasLocation,
      },
    ];

    els.progress.innerHTML = steps
      .map((s, idx) => {
        const isCurrent = state.step === s.id;
        const cls = [
          "wt-prog-step",
          isCurrent ? "is-current" : "",
          s.done && !isCurrent ? "is-done" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const sep = idx < steps.length - 1 ? `<span class="wt-prog-sep" aria-hidden="true">/</span>` : "";
        if (s.reachable && !isCurrent) {
          return `<button type="button" class="${cls}" data-wt-goto="${esc(s.id)}"><span class="wt-prog-n num">${s.num}</span>${esc(s.label)}</button>${sep}`;
        }
        return `<span class="${cls}"${isCurrent ? ' aria-current="step"' : ""}><span class="wt-prog-n num">${s.num}</span>${esc(s.label)}</span>${sep}`;
      })
      .join("");
  }

  function renderStepUI({ panMap = false } = {}) {
    if (!initialized) return;

    renderProgressBar();

    // Highlight current choice selections when revisiting Step 1 or Step 2
    els.entityGrid?.querySelectorAll("button[data-wt-entity]").forEach((b) => {
      const active = state.entityChosen && b.getAttribute("data-wt-entity") === state.entity;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    els.sourceBar?.querySelectorAll("button[data-wt-src]").forEach((b) => {
      const active = state.srcChosen && b.getAttribute("data-wt-src") === state.src;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });

    if (els.mapStepLbl) {
      els.mapStepLbl.textContent = needsSourceStep() ? "Question 3 of 3" : "Question 2 of 2";
    }

    els.stageEntity?.classList.toggle("is-hidden", state.step !== "entity");
    els.stageSource?.classList.toggle("is-hidden", state.step !== "source");
    els.stageMap?.classList.toggle("is-hidden", state.step !== "map");
    els.stageResults?.classList.toggle("is-hidden", state.step !== "results");

    if (state.step === "map") {
      refreshMapViewport({ panMap });
    } else if (state.step === "results") {
      updateEvaluationUI();
    }

    if (els.dirSearch && els.dirSearch.value !== state.q) {
      els.dirSearch.value = state.q;
    }
  }

  function bindEvents() {
    // Jump smoothly to directory at bottom
    els.jumpDir?.addEventListener("click", (ev) => {
      ev.preventDefault();
      els.dirSection?.scrollIntoView({ behavior: "smooth", block: "start" });
    });

    // Progress breadcrumb navigation
    els.progress?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-wt-goto]");
      if (!btn) return;
      const target = btn.getAttribute("data-wt-goto");
      if (!target) return;
      setStep(target, { panMap: target === "map" });
    });

    // Step 1: Entity selection -> advance immediately
    els.entityGrid?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-wt-entity]");
      if (!btn) return;
      const ent = btn.getAttribute("data-wt-entity");
      if (!ent) return;
      state.entity = ent;
      state.entityChosen = true;
      if (ent === "pws") {
        state.src = "well";
        state.srcChosen = true;
        setStep("map", { panMap: true });
      } else {
        setStep("source");
      }
      notifyState();
    });

    // Step 2: Water source selection -> advance immediately to map
    els.sourceBar?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-wt-src]");
      if (!btn) return;
      const src = btn.getAttribute("data-wt-src");
      if (!src) return;
      state.src = src;
      state.srcChosen = true;
      setStep("map", { panMap: true });
      notifyState();
    });

    // Step 2 back -> Step 1, plus Submit Well / Priority Testing bridge buttons
    rootEl.addEventListener("click", (ev) => {
      const submitBtn = ev.target.closest("button[data-wt-submit-well]");
      if (submitBtn) {
        if (typeof onOpenSubmitWell === "function") onOpenSubmitWell();
        return;
      }
      const targetsBtn = ev.target.closest("button[data-wt-testing-targets]");
      if (targetsBtn) {
        if (typeof onOpenTestingTargets === "function") onOpenTestingTargets();
        return;
      }
      const backBtn = ev.target.closest("button[data-wt-back]");
      if (!backBtn) return;
      const target = backBtn.getAttribute("data-wt-back");
      if (target) setStep(target);
    });

    // Step 3 (Map) back -> Step 2 (or Step 1 if PWS)
    els.mapBackBtn?.addEventListener("click", () => {
      setStep(needsSourceStep() ? "source" : "entity");
    });

    // Summary bar actions in Results stage
    els.summaryBar?.addEventListener("click", (ev) => {
      const gotoBtn = ev.target.closest("button[data-wt-goto]");
      if (gotoBtn) {
        const target = gotoBtn.getAttribute("data-wt-goto");
        if (target) setStep(target, { panMap: target === "map" });
        return;
      }
      const resetBtn = ev.target.closest("button[data-wt-reset]");
      if (resetBtn) {
        state.entity = "residential";
        state.entityChosen = false;
        state.src = "well";
        state.srcChosen = false;
        state.area = "";
        state.lat = null;
        state.lon = null;
        state.locationLabel = "";
        syncMapPin({ panMap: true });
        setStep("entity");
        notifyState();
      }
    });

    // Show/hide not-eligible toggle
    els.toggleShowIneligible?.addEventListener("change", () => {
      state.showNotEligible = Boolean(els.toggleShowIneligible.checked);
      if (els.ineligibleWrap) {
        els.ineligibleWrap.classList.toggle("is-hidden", !state.showNotEligible);
      }
    });

    // Open in Explorer Map link inside signals bar
    els.signalsBar?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-wt-open-explorer]");
      if (!btn || typeof onOpenExplorerAt !== "function") return;
      onOpenExplorerAt({
        lat: state.lat,
        lon: state.lon,
        contaminants: ["nitrate", "pfas", "benzene"],
      });
    });

    // Directory category filter
    els.dirCatBar?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-wt-dir-cat]");
      if (!btn) return;
      const cat = btn.getAttribute("data-wt-dir-cat");
      if (!cat || cat === state.dirCategory) return;
      state.dirCategory = cat;
      els.dirCatBar.querySelectorAll("button[data-wt-dir-cat]").forEach((b) => {
        const active = b.getAttribute("data-wt-dir-cat") === state.dirCategory;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderDirectory();
    });

    // Directory search
    els.dirSearch?.addEventListener("input", () => {
      state.q = els.dirSearch.value;
      renderDirectory();
      notifyState();
    });
  }

  function renderOptionCardHtml(opt) {
    const pillCls = TIER_CLASS[opt.tier] || "wt-pill-standard";
    const contactLinks = [];
    if (opt.contact?.phone) {
      const href = telHref(opt.contact.phone);
      contactLinks.push(
        `<a class="wt-contact-link num" href="${esc(href)}">Call ${esc(opt.contact.phone)}</a>`
      );
    }
    if (opt.contact?.email) {
      const href = mailHref(opt.contact.email);
      contactLinks.push(
        `<a class="wt-contact-link" href="${esc(href)}">${esc(opt.contact.email)}</a>`
      );
    }
    if (opt.contact?.url) {
      const href = safeUrl(opt.contact.url);
      if (href) {
        contactLinks.push(
          `<a class="wt-contact-link wt-contact-link-primary" href="${esc(href)}" target="_blank" rel="noopener">${esc(opt.contact.urlLabel || "Program Website")} →</a>`
        );
      }
    }

    return `
      <article class="wt-option-card wt-tier-${esc(opt.tier)}">
        <div class="wt-option-top">
          <div class="wt-option-title-wrap">
            <span class="wt-pill ${pillCls}">${esc(opt.statusLabel)}</span>
            <h3 class="wt-option-title">${esc(opt.name)}</h3>
            <p class="wt-option-provider">${esc(opt.provider)}</p>
          </div>
          <div class="wt-option-cost-box">
            <span class="wt-option-cost-lbl">Est. Cost</span>
            <span class="wt-option-cost num">${esc(opt.costLabel)}</span>
          </div>
        </div>

        <p class="wt-option-why">${esc(opt.why)}</p>

        ${
          opt.warning
            ? `<div class="wt-option-warning" role="note"><strong>Important caveat:</strong> ${esc(opt.warning)}</div>`
            : ""
        }

        <dl class="wt-option-scope">
          <div class="wt-scope-row">
            <dt>Covers</dt>
            <dd>${esc(opt.covers)}</dd>
          </div>
          <div class="wt-scope-row">
            <dt>Misses / Limits</dt>
            <dd>${esc(opt.misses)}</dd>
          </div>
          ${
            opt.contact?.hours
              ? `<div class="wt-scope-row"><dt>How to Proceed</dt><dd>${esc(opt.contact.hours)}</dd></div>`
              : ""
          }
        </dl>

        <div class="wt-option-foot">
          <div class="wt-option-actions">${contactLinks.join("")}</div>
          <p class="wt-option-cite">Source: ${esc(opt.sourceCitation)}</p>
        </div>
      </article>
    `;
  }

  function updateEvaluationUI() {
    if (!initialized) return;

    const hasCoords = Number.isFinite(state.lat) && Number.isFinite(state.lon);
    const modelSamples = hasCoords ? sampleModelAt(state.lat, state.lon) : {};

    const result = evaluateWellTestingOptions({
      entityType: state.entity,
      waterSource: state.src,
      location: hasCoords ? { lat: state.lat, lon: state.lon } : null,
      spatialSignals: {
        verifiedFeatures,
        ...modelSamples,
      },
    });

    // 0. Answer Summary Bar
    if (els.summaryBar) {
      const entObj = ENTITY_BY_ID.get(state.entity) || ENTITY_TYPES[0];
      const srcObj = SOURCE_BY_ID.get(state.src) || WATER_SOURCES[0];
      const locText = hasCoords
        ? `${state.locationLabel && state.locationLabel !== "Pinned location" ? `${state.locationLabel} · ` : ""}${state.lat.toFixed(4)}, ${state.lon.toFixed(4)}`
        : "Not pinned";

      els.summaryBar.innerHTML = `
        <div class="wt-summary-items">
          <button type="button" class="wt-summary-chip" data-wt-goto="entity" title="Change property or entity type">
            <span class="wt-summary-k">Who</span>
            <span class="wt-summary-v">${esc(entObj.shortLabel)}</span>
          </button>
          ${
            needsSourceStep()
              ? `
                <button type="button" class="wt-summary-chip" data-wt-goto="source" title="Change water source">
                  <span class="wt-summary-k">Source</span>
                  <span class="wt-summary-v">${esc(srcObj.label)}</span>
                </button>
              `
              : ""
          }
          <button type="button" class="wt-summary-chip" data-wt-goto="map" title="Move your pin on the map">
            <span class="wt-summary-k">Location</span>
            <span class="wt-summary-v num">${esc(locText)}</span>
          </button>
        </div>
        <div class="wt-summary-actions">
          <button type="button" class="btn-icon wt-btn-sm" data-wt-goto="map">Move Pin on Map</button>
          <button type="button" class="btn-text wt-btn-sm" data-wt-reset="true">Start Over</button>
        </div>
      `;
    }

    // 1. Geographic Screening Readout Bar (4 chips + Explorer link)
    if (els.signalsBar) {
      const jur = result.jurisdiction;
      const pfas = result.signals.pfasZone;
      const nit = result.signals.nitrateZone;
      const lust = result.signals.lustZone;

      const jurTone = !jur
        ? "neutral"
        : jur.inTetonCountyWy
          ? "moss"
          : jur.inTetonValleyId
            ? "river"
            : "amber";
      const pfasTone =
        pfas.zone === "inside_corridor"
          ? "terracotta"
          : pfas.zone === "near_corridor" || pfas.zone === "modeled_plume_edge"
            ? "amber"
            : "neutral";
      const nitTone =
        nit.zone === "hoback_core"
          ? "terracotta"
          : nit.zone === "hoback_buffer" || nit.zone === "modeled_elevated"
            ? "amber"
            : "neutral";
      const lustTone =
        lust.zone === "near_active_500m"
          ? "terracotta"
          : lust.zone === "near_active_1200m" || lust.zone === "near_resolved_300m"
            ? "amber"
            : "neutral";

      els.signalsBar.innerHTML = `
        <div class="wt-signal-chip wt-tone-${jurTone}">
          <span class="wt-signal-k">Jurisdiction</span>
          <span class="wt-signal-v">${esc(jur ? jur.label : "Not pinned (assuming Teton County, WY)")}</span>
        </div>
        <div class="wt-signal-chip wt-tone-${pfasTone}" title="${esc(pfas.detail)}">
          <span class="wt-signal-k">PFAS Corridor &amp; Model</span>
          <span class="wt-signal-v num">${esc(pfas.label)}</span>
        </div>
        <div class="wt-signal-chip wt-tone-${nitTone}" title="${esc(nit.detail)}">
          <span class="wt-signal-k">Nitrate Zone</span>
          <span class="wt-signal-v num">${esc(nit.label)}</span>
        </div>
        <div class="wt-signal-chip wt-tone-${lustTone}" title="${esc(lust.detail)}">
          <span class="wt-signal-k">Active WDEQ LUST / VRP</span>
          <span class="wt-signal-v num">${esc(lust.label)}</span>
        </div>
        <div class="wt-signal-action">
          <button type="button" class="btn-link wt-open-explorer-btn" data-wt-open-explorer="true">
            Open in Explorer Map →
          </button>
        </div>
      `;
    }

    // 2. Headline Recommendation Banner
    if (els.headlineBanner) {
      els.headlineBanner.innerHTML = `
        <span class="wt-headline-kicker">Summary for Your Selection</span>
        <p class="wt-headline-text">${esc(result.headlineSummary)}</p>
      `;
    }

    // 3. Options Cards (separate eligible/applicable vs not_eligible)
    const activeOpts = result.options.filter((o) => o.tier !== "not_eligible");
    const ineligibleOpts = result.options.filter((o) => o.tier === "not_eligible");

    if (els.optionsList) {
      els.optionsList.innerHTML = activeOpts.map(renderOptionCardHtml).join("");
    }
    if (els.toggleIneligibleLabel) {
      els.toggleIneligibleLabel.textContent = `Show not-eligible programs (${ineligibleOpts.length})`;
    }
    if (els.toggleShowIneligible) {
      els.toggleShowIneligible.checked = state.showNotEligible;
    }
    if (els.ineligibleWrap) {
      if (ineligibleOpts.length > 0) {
        els.ineligibleWrap.innerHTML = `
          <h3 class="wt-ineligible-heading">Not Eligible for Current Selection (${ineligibleOpts.length})</h3>
          <div class="wt-options-list wt-options-list-muted">
            ${ineligibleOpts.map(renderOptionCardHtml).join("")}
          </div>
        `;
        els.ineligibleWrap.classList.toggle("is-hidden", !state.showNotEligible);
      } else {
        els.ineligibleWrap.innerHTML = "";
        els.ineligibleWrap.classList.add("is-hidden");
      }
    }

    // 4. Quick Comparison Matrix Table
    if (els.matrixTbody) {
      els.matrixTbody.innerHTML = result.matrixRows
        .map((row) => {
          const mutedCls = row.tier === "not_eligible" ? ' class="wt-row-muted"' : "";
          return `
            <tr${mutedCls}>
              <td>
                <strong>${esc(row.name)}</strong>
                <div class="wt-matrix-status">${esc(row.statusLabel)}</div>
              </td>
              <td class="num">${esc(row.costLabel)}</td>
              <td>${esc(row.epaCompliance)}</td>
              <td class="${analyteCellClass(row.analytes.bacteria)}">${esc(row.analytes.bacteria)}</td>
              <td class="${analyteCellClass(row.analytes.nitrate)}">${esc(row.analytes.nitrate)}</td>
              <td class="${analyteCellClass(row.analytes.metals)}">${esc(row.analytes.metals)}</td>
              <td class="${analyteCellClass(row.analytes.pfas)}">${esc(row.analytes.pfas)}</td>
              <td class="${analyteCellClass(row.analytes.benzene)}">${esc(row.analytes.benzene)}</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  function renderDirectory() {
    if (!els.dirGrid) return;
    const q = String(state.q || "").trim().toLowerCase();
    const tokens = q.split(/\s+/).filter(Boolean);

    const filtered = TESTING_DIRECTORY.filter((item) => {
      if (state.dirCategory !== "all" && item.category !== state.dirCategory) return false;
      if (!tokens.length) return true;
      const hay = `${item.name} ${item.role} ${item.address} ${item.analytes} ${item.notes} ${item.email || ""} ${item.phone || ""}`.toLowerCase();
      return tokens.every((t) => hay.includes(t));
    });

    if (els.dirCount) {
      els.dirCount.textContent = `Showing ${filtered.length} of ${TESTING_DIRECTORY.length} services`;
    }

    if (!filtered.length) {
      els.dirGrid.innerHTML = `<p class="briefing-p">No directory services match "${esc(state.q)}". Clear the search filter to view all ${TESTING_DIRECTORY.length} services.</p>`;
      return;
    }

    els.dirGrid.innerHTML = filtered
      .map((item) => {
        const catBadge =
          item.category === "local"
            ? "Local Program"
            : item.category === "agency"
              ? "State / Federal Agency"
              : "Certified Lab";
        const links = [];
        if (item.phone) {
          links.push(`<a class="wt-dir-link num" href="${esc(telHref(item.phone))}">${esc(item.phone)}</a>`);
        }
        if (item.email) {
          links.push(`<a class="wt-dir-link" href="${esc(mailHref(item.email))}">${esc(item.email)}</a>`);
        }
        if (item.emailSecondary) {
          links.push(`<a class="wt-dir-link" href="${esc(mailHref(item.emailSecondary))}">${esc(item.emailSecondary)}</a>`);
        }
        const webHref = safeUrl(item.url);
        if (webHref) {
          links.push(`<a class="wt-dir-link wt-dir-link-web" href="${esc(webHref)}" target="_blank" rel="noopener">Website →</a>`);
        }

        return `
          <article class="wt-dir-card">
            <div class="wt-dir-card-top">
              <span class="wt-dir-badge wt-dir-badge-${esc(item.category)}">${esc(catBadge)}</span>
              <h3 class="wt-dir-name">${esc(item.name)}</h3>
              <p class="wt-dir-role">${esc(item.role)}</p>
            </div>
            <dl class="wt-dir-meta">
              ${item.address ? `<div><dt>Location</dt><dd>${esc(item.address)}</dd></div>` : ""}
              ${item.hours ? `<div><dt>Hours / Access</dt><dd>${esc(item.hours)}</dd></div>` : ""}
              <div><dt>Analytes / Scope</dt><dd>${esc(item.analytes)}</dd></div>
              ${item.phoneSecondary ? `<div><dt>Other Lines</dt><dd class="num">${esc(item.phoneSecondary)}</dd></div>` : ""}
            </dl>
            ${item.notes ? `<p class="wt-dir-notes">${esc(item.notes)}</p>` : ""}
            <div class="wt-dir-links">${links.join("")}</div>
          </article>
        `;
      })
      .join("");
  }

  function applyState(testingState = {}) {
    if (!testingState || typeof testingState !== "object") return;
    silentSync = true;
    try {
      const validEntity = ENTITY_TYPES.some((e) => e.id === testingState.entity);
      const hasExplicitEntity = validEntity && testingState.entity !== "residential";
      state.entity = validEntity ? testingState.entity : "residential";

      const validSrc = WATER_SOURCES.some((s) => s.id === testingState.src);
      const hasExplicitSrc = validSrc && testingState.src !== "well";
      state.src = validSrc ? testingState.src : "well";

      const areaObj = testingState.area ? AREA_BY_ID.get(testingState.area) : null;
      const latNum =
        testingState.lat !== null && testingState.lat !== undefined && testingState.lat !== ""
          ? Number(testingState.lat)
          : NaN;
      const lonNum =
        testingState.lon !== null && testingState.lon !== undefined && testingState.lon !== ""
          ? Number(testingState.lon)
          : NaN;

      if (Number.isFinite(latNum) && Number.isFinite(lonNum)) {
        state.lat = Number(latNum.toFixed(5));
        state.lon = Number(lonNum.toFixed(5));
        state.area = areaObj ? areaObj.id : "";
        state.locationLabel = areaObj ? areaObj.label : testingState.label || "Pinned location";
      } else if (areaObj) {
        state.lat = areaObj.lat;
        state.lon = areaObj.lon;
        state.area = areaObj.id;
        state.locationLabel = areaObj.label;
      } else {
        state.lat = null;
        state.lon = null;
        state.area = "";
        state.locationLabel = "";
      }

      state.q = typeof testingState.q === "string" ? testingState.q : "";

      // Deep links with coordinates jump straight to results; bare #well-testing starts at Step 1
      if (Number.isFinite(state.lat) && Number.isFinite(state.lon)) {
        state.entityChosen = true;
        state.srcChosen = true;
        state.step = "results";
      } else if (hasExplicitEntity || hasExplicitSrc) {
        state.entityChosen = true;
        state.srcChosen = hasExplicitSrc || state.entity === "pws";
        state.step = state.srcChosen ? "map" : "source";
      } else {
        state.entityChosen = false;
        state.srcChosen = false;
        state.step = "entity";
      }

      if (initialized) {
        renderStepUI({ panMap: state.step === "map" });
        renderDirectory();
      }
    } finally {
      silentSync = false;
    }
  }

  function activate() {
    if (!initialized) {
      initialized = true;
      renderShell();
    }
    startLazyDataLoads();
    if (state.step === "map") {
      refreshMapViewport({ panMap: false });
    } else if (state.step === "results") {
      updateEvaluationUI();
    }
  }

  function scrollToDirectory() {
    if (!initialized) {
      initialized = true;
      renderShell();
    }
    const sec = els.dirSection || rootEl?.querySelector("#wt-directory-section");
    if (!sec) return false;
    requestAnimationFrame(() => {
      sec.scrollIntoView({ behavior: "smooth", block: "start" });
      sec.classList.remove("is-search-target");
      void sec.offsetWidth;
      sec.classList.add("is-search-target");
      window.setTimeout(() => sec.classList.remove("is-search-target"), 1900);
    });
    return true;
  }

  return {
    activate,
    applyState,
    getState,
    scrollToDirectory,
  };
}
