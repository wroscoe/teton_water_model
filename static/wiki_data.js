// Our Data: what on the site is public-record data and what is a model estimate,
// plus the 2018 Teton County septic (small wastewater facility) inventory.
// Septic figures come from data/septic_summary.json (scripts/fetch_septic.py).

import { esc, fmtNum } from "./shared.js";

const DATA_STYLE_ID = "wiki-data-page-styles";

const TYPE_ROWS = [
  ["Septic_Buried", "Buried leachfield"],
  ["Septic_Raised", "Raised (mound) system"],
  ["Multiple_Types", "Multiple system types"],
  ["Advanced_Treatment", "Advanced treatment"],
  ["Unknown", "Unknown type"],
  ["Public", "Public sewer"],
  ["VacantLot_Undeveloped", "Vacant / undeveloped"],
];

function ensureDataStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(DATA_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = DATA_STYLE_ID;
  style.textContent = `
    :where(.data-pill) {
      display: inline-block;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.02em;
      padding: 1px 7px;
      border-radius: 9px;
      border: 1px solid currentColor;
      white-space: nowrap;
    }
    :where(.data-pill-public) { color: #2c5d7c; }
    :where(.data-pill-model) { color: #9e6b24; }
    :where(.data-page .num, .data-page td.num) { font-variant-numeric: tabular-nums; }
    :where(.data-src) { color: #6b6a64; font-size: 0.9em; }
  `;
  document.head.appendChild(style);
}

const PUBLIC = '<span class="data-pill data-pill-public">Public record</span>';
const MODEL = '<span class="data-pill data-pill-model">Model estimate</span>';

function link(url, label) {
  return `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(label)}</a>`;
}

function n(v) {
  return v == null || v === "" ? "—" : esc(fmtNum(Number(v), 0));
}

function septicTypeTable(inv) {
  const byArea = inv?.class_counts_by_area || {};
  const east = byArea.valley_2018 || {};
  const west = byArea.west_bank_2015 || {};
  const total = inv?.class_counts || {};
  const rows = TYPE_ROWS.map(
    ([key, label]) => `
      <tr>
        <td>${esc(label)}</td>
        <td class="num">${n(east[key] ?? 0)}</td>
        <td class="num">${n(west[key] ?? 0)}</td>
        <td class="num"><strong>${n(total[key] ?? 0)}</strong></td>
      </tr>`
  ).join("");
  return `
    <div class="table-wrap">
      <table class="compact-table doc-table">
        <thead>
          <tr>
            <th>Wastewater type (parcel)</th>
            <th class="num">Valley, as of 2018</th>
            <th class="num">West Bank, as of 2015</th>
            <th class="num">Total</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

function permitTable(permits) {
  const rows = (permits?.rows || []).filter((r) => Number(r.year) >= 2016);
  if (!rows.length) return "";
  const body = rows
    .map(
      (r) => `
      <tr>
        <td class="num">${esc(r.year)}</td>
        <td class="num">${n(r.residential)}</td>
        <td class="num">${r.commercial == null ? "—" : n(r.commercial)}</td>
        <td class="num">${r.repair == null ? "—" : n(r.repair)}</td>
      </tr>`
    )
    .join("");
  return `
    <div class="table-wrap">
      <table class="compact-table doc-table">
        <thead>
          <tr><th class="num">Year</th><th class="num">Residential</th><th class="num">Commercial</th><th class="num">Repair</th></tr>
        </thead>
        <tbody>${body}</tbody>
      </table>
    </div>`;
}

export function renderDataPage(rootEl, septic, opts = {}) {
  if (!rootEl) return;
  ensureDataStyles();
  const inv = septic?.inventory || null;
  const wqmp = septic?.wqmp_2024 || null;
  const per = wqmp?.per_system_assumptions || {};
  const permits = septic?.permits_per_year || null;
  const t9 = septic?.title9_sizing || null;
  const effl = septic?.tcd_effluent_study_2022 || null;
  const qa = inv?.qa || {};
  const lg18 = inv?.legend_2018_east || {};
  const lg15 = inv?.legend_2015_west || {};
  const septicCount = inv?.septic_systems;
  const unknownCount = inv?.class_counts?.Unknown;
  const permitsSince2019 = (permits?.rows || [])
    .filter((r) => Number(r.year) >= 2019)
    .reduce((s, r) => s + (Number(r.residential) || 0), 0);
  const flows = t9?.design_flow_gpd_by_bedrooms || {};

  rootEl.innerHTML = `
    <div class="data-page">
      <header class="briefing-header">
        <p class="briefing-kicker">Data Provenance · What Is Measured and What Is Modeled</p>
        <h1 class="briefing-h1">Our Data: Public Records and Model Estimates</h1>
        <p class="briefing-lead">
          Everything this site draws as a point, line, parcel or measurement comes from a public source: state and federal
          agencies, Teton County and the Teton Conservation District. Everything it draws as a plume, a concentration
          surface, a capture zone or a 2036 scenario is a model estimate computed from those records. The estimates are
          compared with measured wells and streams, but they are not measurements.
        </p>
        <div class="meth-actions-row" style="display:flex;flex-wrap:wrap;gap:8px 12px;margin-top:12px;">
          <button type="button" class="btn-action btn-action-sm" data-data-view="data-sources">Open Full Data Sources &amp; Sizes Accordion Catalog →</button>
          <button type="button" class="btn-link" data-data-view="model-testing">View Blind Validation &amp; 64-Member Ensemble Confidence →</button>
          <button type="button" class="btn-link" data-data-view="streamflow">Open 10-Year Streamflow Actual vs. Predicted Tool →</button>
          <button type="button" class="btn-link" data-data-action="methodology">3D Model Methodology &amp; Calibration →</button>
          <button type="button" class="btn-link" data-data-action="records">Public Records &amp; Data Requests →</button>
        </div>
      </header>

      <section class="briefing-section">
        <h2 class="briefing-h2">1. What you see on the map</h2>
        <div class="table-wrap">
          <table class="compact-table doc-table">
            <thead>
              <tr><th style="width:26%;">Layer</th><th style="width:16%;">Kind</th><th>Where it comes from</th></tr>
            </thead>
            <tbody>
              <tr><td>Wells (5,847)</td><td>${PUBLIC}</td><td>Wyoming State Engineer&rsquo;s Office (WSEO) groundwater permits: location, use, depth, priority date. Owner names are never stored.</td></tr>
              <tr><td>Septic systems (${n(inv?.septic_or_unknown_points)})</td><td>${PUBLIC}</td><td>Teton County 2018 wastewater inventory map (section 3). The parcel type was read from the county&rsquo;s own map service.</td></tr>
              <tr><td>Source sites (128 pins)</td><td>${PUBLIC}</td><td>Wyoming DEQ leaking and registered storage tanks, Class V injection wells, voluntary remediation sites, discharge permits; EPA; county septic permits and violation notices.</td></tr>
              <tr><td>Water-quality samples</td><td>${PUBLIC}</td><td>EPA/USGS Water Quality Portal stations, public water system tests (SDWIS, WDEQ), USGS monitoring wells.</td></tr>
              <tr><td>Streams, impaired reaches, geology, terrain</td><td>${PUBLIC}</td><td>USGS National Hydrography Dataset, WDEQ 303(d) list, USGS geologic maps, USGS 3DEP elevation.</td></tr>
              <tr><td>River flow and recharge history</td><td>${PUBLIC}</td><td>USGS stream gauges 13011000 (Moran, 1903&ndash;) and 13022500 (Alpine, 1937&ndash;).</td></tr>
              <tr><td>Contaminant plumes, 1915&ndash;2036</td><td>${MODEL}</td><td>3D groundwater flow and particle-transport models run on the records above.</td></tr>
              <tr><td>Concentrations at a well or point</td><td>${MODEL}</td><td>Read from the modeled plumes; compared with measured samples where they exist.</td></tr>
              <tr><td>Capture zones, flow arrows</td><td>${MODEL}</td><td>Computed from the calibrated groundwater flow model.</td></tr>
              <tr><td>2036 scenarios (baseline vs. mitigated)</td><td>${MODEL}</td><td>Projections under stated assumptions about growth and sewer connections.</td></tr>
            </tbody>
          </table>
        </div>
        <p class="briefing-p">
          Inside the models, each contaminant source is either <strong>documented</strong> (it appears in a public record,
          such as a permitted injection well, a reported tank leak or a mapped septic system) or <strong>inferred</strong>
          (a screening stand-in where no record exists, such as pre-1960 homesteads or lawn fertilizer). The Explorer&rsquo;s
          <strong>Documented Only</strong> button hides plumes from inferred sources. Either way, the plume itself is a model estimate.
        </p>
      </section>

      <section class="briefing-section">
        <h2 class="briefing-h2">2. Gaps in the public record</h2>
        <ul class="briefing-list">
          <li><strong>Wells before 1957.</strong> Wyoming did not require domestic well permits until the 1947 and 1957 Groundwater Acts, so the early record lists far fewer wells than people lived here.</li>
          <li><strong>Private wells are rarely tested.</strong> Most modeled concentrations at homes cannot be checked against a sample.</li>
          <li><strong>Septic system sizes and newer systems.</strong> Locations come from the 2018 map. System sizes, and systems permitted since the map, are not published (section 3).</li>
        </ul>
      </section>

      <section class="briefing-section">
        <h2 class="briefing-h2">3. Septic systems: the 2018 county inventory</h2>
        ${
          inv
            ? `
        <p class="briefing-p">
          In 2018 Nelson Engineering and Alder Environmental mapped how every parcel in the valley handles wastewater, for
          Teton County, the Teton Conservation District and Friends of Fish Creek. The valley east of the Snake River is shown
          as of 2018 and the West Bank as of 2015. The map runs from the airport to south of Hoback Junction; Kelly, Moran,
          Buffalo Valley and Alta are not included. The county publishes the map as a PDF and through its map service.
          <span class="data-src">${link(inv.pdf || "https://www.tetonconservation.org/septic-sewer-map", "TCD septic & sewer map")}</span>
        </p>
        <p class="briefing-p">
          The map service shares the parcel shapes but not the wastewater type, which it uses only to color its own map.
          We asked the service to draw each type in its own color and read the type of each of the
          ${n(inv.unique_features)} parcels from those images. The result matches the printed legend to within 3 systems in
          every septic class (for example ${n(lg18.Septic_Buried)} buried systems east of the river on the legend, and
          ${n(inv.class_counts_by_area?.valley_2018?.Septic_Buried)} in our copy). ${n(qa.inherited_from_covering_parcel)}
          small overlapping shapes took the type of the parcel around them. No owner names or addresses are stored.
        </p>
        ${septicTypeTable(inv)}
        <p class="table-footnote">
          ${n(septicCount)} septic systems plus ${n(unknownCount)} parcels of unknown type are shown on the map as
          &ldquo;Septic Systems (2018).&rdquo; Printed legend, West Bank 2015: ${n(lg15.Septic_Buried)} buried,
          ${n((Number(lg15.Septic_Raised) || 0) + (Number(lg15.Raised_and_Buried) || 0))} raised or raised-and-buried, ${n(lg15.Unknown)} unknown.
          Public-sewer and vacant counts run higher than the printed legend&rsquo;s (${n(lg18.Public)} public east of the river)
          because the map service also holds thousands of small shapes and point markers, mostly on sewered land, that the
          legend does not count; the septic counts are unaffected.
        </p>

        <h3 class="briefing-h3" style="margin-top:14px;">Permits since the map</h3>
        <p class="briefing-p">
          The county&rsquo;s public permit report gives the number of small wastewater facility permits issued each year, but
          not where. About ${n(permitsSince2019)} residential permits were issued from 2019 through 2025, so the map
          undercounts today&rsquo;s systems. Permits moved from SmartGov to SepOS in May 2025, which has no public view.
          <span class="data-src">${link(permits?.url || "https://co-teton-wy.smartgovcommunity.com/Public/ReportsView", "Teton County SmartGov reports")}</span>
        </p>
        ${permitTable(permits)}

        <h3 class="briefing-h3" style="margin-top:14px;">How much nitrogen one system adds</h3>
        <p class="briefing-p">
          The county&rsquo;s 2024 Water Quality Management Plan assumes ${n(per.people)} people per home using
          ${n(per.gpd_per_person)} gallons a day each, with effluent at ${n(per.effluent_total_n_mg_l)} mg/L total nitrogen:
          about ${n(per.flow_gpd)} gallons and ${esc(per.n_lb_per_yr ?? "—")} lb of nitrogen per system per year. It counted
          ${n(wqmp?.swf_mapped_2022_07_11)} permitted systems as of July 2022.
          <span class="data-src">${link(wqmp?.url || "https://www.tetoncountywy.gov/DocumentCenter/View/29618/2024-Water-Quality-Plan-Final", "2024 Water Quality Management Plan")}</span>
        </p>
        <p class="briefing-p">
          County rules (Title 9, 2021) size new systems by bedrooms: ${n(flows["1"])} gallons a day for one bedroom up to
          ${n(flows["6"])} for six, with at least ${n(t9?.groundwater_separation_ft)} ft between the leachfield and seasonal
          high groundwater.
          <span class="data-src">${link(t9?.url || "https://www.tetoncountywy.gov/1843/Title-9---Small-Wastewater", "Title 9 regulations")}</span>
          ${
            effl
              ? `The conservation district&rsquo;s 2022 study of four working systems measured total nitrogen
          ${esc((effl.n_increase_mg_l_10ft || []).join("–"))} mg/L above background 10 ft downhill of the leachfield and
          ${esc((effl.n_increase_mg_l_50ft || []).join("–"))} mg/L at 50 ft.
          <span class="data-src">${link(effl.url, "TCD effluent study")}</span>`
              : ""
          }
        </p>

        <h3 class="briefing-h3" style="margin-top:14px;">How the models use it</h3>
        <ul class="briefing-list">
          <li><strong>Where:</strong> septic loading now starts at the mapped systems instead of at domestic wells, which the models used as a stand-in before. Outside the map&rsquo;s coverage, unsewered domestic wells still stand in.</li>
          <li><strong>When:</strong> install years are estimated from the oldest well permit on the same parcel, or the nearest one. Systems added after the map are represented by domestic wells drilled since then.</li>
          <li><strong>How much:</strong> per-system nitrogen loads are model assumptions set in each model&rsquo;s calibration, with the 2024 plan&rsquo;s figure above as the county&rsquo;s reference; actual system sizes are not public.</li>
          <li><strong>Calibrated areas:</strong> the Fish Creek, South Park and Hoback Junction studies keep their documented commercial and cluster sources. South Park and Hoback loads were re-fitted to measured wells after the switch; one South Park well (Old West Cabins) is still modeled below its measured level.</li>
        </ul>
        <p class="briefing-p">
          Because domestic wells were the old stand-in, every modeled septic plume used to start exactly at a well. Starting
          plumes at the mapped parcels lowered modeled bacteria and ammonia at wells (wells over the E. coli limit fell from
          176 to 18, and over the ammonia advisory from 55 to 8) and improved rank agreement with measured ammonia
          (Spearman &rho; 0.25 to 0.32, still not significant with 22 stations). Rank agreement with measured nitrate fell
          from &rho; 0.31 to 0.24 and is no longer significant (p = 0.12, 43 stations). Most of that drop came with
          re-running the sub-models on the current flow field (24 of the 43 stations are in the Fish Creek area); the
          septic map itself moved it by only about 0.01. Agreement with the few E. coli samples did not change.
        </p>

        <h3 class="briefing-h3" style="margin-top:14px;">Still missing</h3>
        <p class="briefing-p">
          System size (bedrooms, design flow, leachfield area), install dates, and the location of every permit since 2016.
          The <button type="button" class="btn-link" data-data-action="records">Public Records</button> page has a copy-ready
          request to Teton County for that export.
        </p>
            `
            : `<p class="briefing-p">The septic inventory summary (<code>data/septic_summary.json</code>) could not be loaded.</p>`
        }
      </section>
    </div>
  `;

  rootEl.addEventListener("click", (ev) => {
    const viewBtn = ev.target.closest?.("[data-data-view]");
    if (viewBtn) {
      const targetView = viewBtn.getAttribute("data-data-view");
      if (targetView) {
        if (typeof opts.onNavigateView === "function") opts.onNavigateView(targetView);
        else if (typeof window !== "undefined") window.location.hash = `#${targetView}`;
      }
      return;
    }
    const btn = ev.target.closest?.("[data-data-action]");
    if (!btn) return;
    const action = btn.getAttribute("data-data-action");
    if (action === "records" && typeof opts.onOpenRecords === "function") opts.onOpenRecords();
    if (action === "methodology" && typeof opts.onOpenMethodology === "function") opts.onOpenMethodology();
  });
}
