// Data Sources Catalog (#data-sources)
// Tufte warm-paper expandable accordion inventory backed by data/data_sources_catalog.json.

import { esc, fmtDateShort, fmtNum, safeUrl } from "./shared.js";
import { bindDocsSubnav, renderDocsSubnavHtml } from "./docs_subnav.js";

/**
 * Format a byte count into a clean human-readable string (tabular-numeral friendly).
 * @param {number|null|undefined} bytes
 * @returns {string}
 */
export function formatBytesHuman(bytes) {
  if (bytes === null || bytes === undefined || bytes === "") return "—";
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let idx = 0;
  let val = n;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  if (idx === 0) return `${Math.round(val)} B`;
  const decimals = val >= 100 ? 0 : val >= 10 ? 1 : 2;
  return `${val.toFixed(decimals).replace(/\.0+$/, "").replace(/(\.\d*[1-9])0+$/, "$1")} ${units[idx]}`;
}

function bytesFromFields(obj, prefix) {
  if (!obj || typeof obj !== "object") return null;
  const direct = obj[`${prefix}_bytes`] ?? obj[`${prefix}_size_bytes`];
  if (direct != null && Number.isFinite(Number(direct))) return Number(direct);
  const kb = obj[`${prefix}_kb`] ?? obj[`${prefix}_size_kb`];
  if (kb != null && Number.isFinite(Number(kb))) return Number(kb) * 1024;
  const mb = obj[`${prefix}_mb`] ?? obj[`${prefix}_size_mb`];
  if (mb != null && Number.isFinite(Number(mb))) return Number(mb) * 1024 * 1024;
  const gb = obj[`${prefix}_gb`] ?? obj[`${prefix}_size_gb`];
  if (gb != null && Number.isFinite(Number(gb))) return Number(gb) * 1024 * 1024 * 1024;
  return null;
}

function normalizeItem(raw, idx) {
  const it = raw && typeof raw === "object" ? raw : {};
  const appBytes = bytesFromFields(it, "app") ?? bytesFromFields(it, "web");
  const rawBytes = bytesFromFields(it, "raw") ?? bytesFromFields(it, "cache");
  const appLabel =
    it.app_size_label ||
    it.app_size ||
    (appBytes != null ? formatBytesHuman(appBytes) : null);
  const rawLabel =
    it.raw_size_label ||
    it.raw_size ||
    (rawBytes != null ? formatBytesHuman(rawBytes) : null);

  let countLabel = it.count_label || it.sample_count_label || it.records_label || "";
  if (!countLabel) {
    const numCount = it.feature_count ?? it.sample_count ?? it.record_count ?? it.count ?? null;
    const unit = it.count_unit || it.unit || "records";
    if (numCount != null && Number.isFinite(Number(numCount))) {
      countLabel = `${fmtNum(Number(numCount), 0)} ${unit}`;
    } else if (typeof it.counts === "string") {
      countLabel = it.counts;
    }
  }

  const rawUrl = String(it.url || it.source_url || it.primary_url || it.href || "").trim();
  const isInternalHash = /^#[a-z0-9/_-]+$/i.test(rawUrl);
  const primaryUrl = isInternalHash ? rawUrl : safeUrl(rawUrl);
  const extraLinks = Array.isArray(it.links)
    ? it.links
        .map((l) => {
          const u = String(l?.url || l?.href || "").trim();
          const ok = /^#[a-z0-9/_-]+$/i.test(u) ? u : safeUrl(u);
          return {
            label: String(l?.label || l?.title || "Primary source").trim(),
            url: ok,
            internal: /^#/.test(ok),
          };
        })
        .filter((l) => l.url)
    : [];
  const links = extraLinks.length
    ? extraLinks
    : primaryUrl
      ? [
          {
            label: String(
              it.source_label ||
                it.url_label ||
                (isInternalHash ? "Open in Explorer" : "Primary agency source")
            ).trim(),
            url: primaryUrl,
            internal: isInternalHash,
          },
        ]
      : [];

  const files = Array.isArray(it.files)
    ? it.files.map((f) => (typeof f === "string" ? f : f?.path || f?.name || "")).filter(Boolean)
    : Array.isArray(it.app_files)
      ? it.app_files.map((f) => (typeof f === "string" ? f : f?.path || f?.name || "")).filter(Boolean)
      : [];

  const what = String(
    it.what || it.whats_in_it || it.summary || it.description || "Primary public hydrologic or geologic dataset."
  ).trim();
  const howBigParts = [];
  if (it.how_big) howBigParts.push(String(it.how_big).trim());
  else if (it.size_summary) howBigParts.push(String(it.size_summary).trim());
  else {
    if (countLabel) howBigParts.push(countLabel);
    const sizeBits = [];
    if (appLabel && appLabel !== "—") sizeBits.push(`Web app bundle: ${appLabel}`);
    if (rawLabel && rawLabel !== "—") sizeBits.push(`Raw research cache: ${rawLabel}`);
    if (sizeBits.length) howBigParts.push(sizeBits.join(" · "));
  }
  const howBig = howBigParts.join(" — ") || "Compact normalized web dataset.";

  const howUsed = String(
    it.how_used || it.how_we_use_it || it.usage || it.model_role || "Normalized for map layers and 3D groundwater modeling."
  ).trim();

  return {
    id: String(it.id || `ds-${idx}`),
    name: String(it.name || it.title || `Dataset ${idx + 1}`).trim(),
    agency: String(it.agency || it.provider || it.source || "Public Record").trim(),
    countLabel: String(countLabel || "—"),
    appBytes,
    rawBytes,
    appLabel: appLabel || "—",
    rawLabel: rawLabel || "—",
    what,
    howBig,
    howUsed,
    period: String(it.temporal_coverage || it.period || it.vintage || "").trim(),
    format: String(it.format || "").trim(),
    license: String(it.license || it.access || "").trim(),
    piiStatus: String(it.pii_status || it.privacy || "").trim(),
    files,
    links,
    tags: Array.isArray(it.tags) ? it.tags.map((t) => String(t)) : [],
  };
}

/**
 * Normalize raw JSON payload from data/data_sources_catalog.json into a canonical structure.
 */
export function normalizeDataSourcesCatalog(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const rawGroups = Array.isArray(src.groups)
    ? src.groups
    : Array.isArray(src.categories)
      ? src.categories
      : [];

  const groups = rawGroups.map((g, gIdx) => {
    const rawItems = Array.isArray(g?.items)
      ? g.items
      : Array.isArray(g?.datasets)
        ? g.datasets
        : [];
    const items = rawItems.map((it, i) => normalizeItem(it, i));
    const appSum = items.reduce((acc, it) => acc + (it.appBytes || 0), 0);
    const rawSum = items.reduce((acc, it) => acc + (it.rawBytes || 0), 0);
    return {
      id: String(g?.id || `group-${gIdx}`),
      title: String(g?.title || g?.name || `Group ${gIdx + 1}`).trim(),
      description: String(g?.description || g?.summary || g?.subtitle || "").trim(),
      items,
      appBytes: bytesFromFields(g, "app") ?? (appSum > 0 ? appSum : null),
      rawBytes: bytesFromFields(g, "raw") ?? (rawSum > 0 ? rawSum : null),
    };
  });

  const s = src.summary || src.totals || {};
  const totalDatasets =
    Number(s.datasets_count ?? s.dataset_count ?? s.total_datasets) ||
    groups.reduce((acc, g) => acc + g.items.length, 0);

  const computedAppBytes = groups.reduce(
    (acc, g) => acc + g.items.reduce((a, it) => a + (it.appBytes || 0), 0),
    0
  );
  const computedRawBytes = groups.reduce(
    (acc, g) => acc + g.items.reduce((a, it) => a + (it.rawBytes || 0), 0),
    0
  );

  const appTotalBytes =
    bytesFromFields(s, "app_data") ??
    bytesFromFields(s, "app") ??
    bytesFromFields(s, "web_app") ??
    computedAppBytes;
  const rawTotalBytes =
    bytesFromFields(s, "raw_cache") ??
    bytesFromFields(s, "raw") ??
    computedRawBytes;

  return {
    generatedAt: src.generated_at || s.generated_at || "",
    summary: {
      datasetsCount: totalDatasets,
      appSizeLabel:
        s.app_data_human || s.app_size_label || s.web_app_size_label || formatBytesHuman(appTotalBytes),
      rawSizeLabel:
        s.raw_cache_human || s.raw_size_label || s.raw_cache_size_label || formatBytesHuman(rawTotalBytes),
      ownerPiiStored: s.owner_pii_stored ?? 0,
      privacyNote:
        s.privacy_note ||
        "WSEO well owner names (FirstName, LastName, Company, CreatedBy, FacilityName) and private residential names are never requested or stored.",
    },
    groups,
  };
}

/**
 * Filter catalog groups by free-text query across names, agencies, descriptions, usage, files, and tags.
 * @param {Array} groups
 * @param {string} query
 * @returns {Array}
 */
export function filterCatalogGroups(groups, query = "") {
  const list = Array.isArray(groups) ? groups : [];
  const tokens = String(query || "")
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (!tokens.length) {
    return list.filter((g) => Array.isArray(g?.items) && g.items.length > 0);
  }

  const out = [];
  for (const grp of list) {
    const items = Array.isArray(grp?.items) ? grp.items : [];
    const grpText = `${grp?.title || ""} ${grp?.description || ""}`.toLowerCase();
    const matched = items.filter((it) => {
      const hay = [
        grpText,
        it?.name,
        it?.title,
        it?.agency,
        it?.source,
        it?.countLabel,
        it?.what,
        it?.whats_in_it,
        it?.description,
        it?.howBig,
        it?.how_big,
        it?.howUsed,
        it?.how_used,
        it?.period,
        it?.format,
        ...(Array.isArray(it?.tags) ? it.tags : []),
        ...(Array.isArray(it?.files) ? it.files : []),
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return tokens.every((tok) => hay.includes(tok));
    });
    if (matched.length) {
      out.push({ ...grp, items: matched });
    }
  }
  return out;
}

function renderSizeBadges(item) {
  const parts = [];
  if (item.appLabel && item.appLabel !== "—") {
    parts.push(`<span class="ds-size-chip ds-size-app num" title="Normalized web app footprint">app ${esc(item.appLabel)}</span>`);
  }
  if (item.rawLabel && item.rawLabel !== "—") {
    parts.push(`<span class="ds-size-chip ds-size-raw num" title="Raw upstream research cache">raw ${esc(item.rawLabel)}</span>`);
  }
  if (!parts.length) {
    parts.push(`<span class="ds-size-chip num">—</span>`);
  }
  return parts.join("");
}

function renderAccordionItem(item, isOpen) {
  const linksHtml = item.links
    .map((l) =>
      l.internal
        ? `<a class="ds-ext-link" href="${esc(l.url)}">${esc(l.label)} →</a>`
        : `<a class="ds-ext-link" href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.label)} →</a>`
    )
    .join("");

  const filesHtml = item.files.length
    ? `<div class="ds-file-list"><span class="ds-file-label">App files:</span> ${item.files
        .slice(0, 6)
        .map((f) => `<code>${esc(f)}</code>`)
        .join(" ")}${item.files.length > 6 ? ` <span class="micro-note">+${item.files.length - 6} more</span>` : ""}</div>`
    : "";

  const metaBits = [
    item.period ? `Coverage: ${item.period}` : "",
    item.format ? `Format: ${item.format}` : "",
    item.license ? `Access: ${item.license}` : "",
    item.piiStatus ? `Privacy: ${item.piiStatus}` : "",
  ].filter(Boolean);

  return `
    <details class="ds-acc"${isOpen ? " open" : ""} data-ds-item="${esc(item.id)}">
      <summary class="ds-acc-summary">
        <span class="ds-acc-chevron" aria-hidden="true"></span>
        <span class="ds-acc-main">
          <span class="ds-acc-name">${esc(item.name)}</span>
          <span class="ds-agency-tag">${esc(item.agency)}</span>
        </span>
        <span class="ds-acc-meta">
          <span class="ds-count-badge num">${esc(item.countLabel)}</span>
          <span class="ds-size-group">${renderSizeBadges(item)}</span>
        </span>
      </summary>
      <div class="ds-acc-body">
        <div class="ds-acc-cols">
          <div class="ds-acc-col">
            <h4 class="ds-acc-col-title">What&rsquo;s in it</h4>
            <p class="ds-acc-col-text">${esc(item.what)}</p>
          </div>
          <div class="ds-acc-col">
            <h4 class="ds-acc-col-title">How big it is</h4>
            <p class="ds-acc-col-text num">${esc(item.howBig)}</p>
          </div>
          <div class="ds-acc-col">
            <h4 class="ds-acc-col-title">How we use it</h4>
            <p class="ds-acc-col-text">${esc(item.howUsed)}</p>
          </div>
        </div>
        ${filesHtml}
        ${
          metaBits.length || linksHtml
            ? `<div class="ds-acc-foot">
                <span class="ds-acc-foot-meta">${esc(metaBits.join(" · "))}</span>
                <span class="ds-acc-foot-links">${linksHtml}</span>
              </div>`
            : ""
        }
      </div>
    </details>
  `;
}

export function createDataSourcesView(
  rootEl,
  {
    loadCatalog = null,
    onNavigateView = null,
    onOpenWikiSection = null,
    onOpenExplore = null,
    onStateChange = null,
  } = {}
) {
  const state = {
    catalog: null,
    loading: false,
    error: null,
    query: "",
    selectedDs: "",
    pendingState: null,
    allExpanded: false,
    eventsBound: false,
  };
  let loadPromise = null;

  function getState() {
    return {
      ds: state.selectedDs || "",
      q: String(state.query || "").trim(),
    };
  }

  function notifyStateChange() {
    if (typeof onStateChange === "function") {
      onStateChange(getState());
    }
  }

  function focusDatasetItem(dsId) {
    if (!rootEl || !dsId) return false;
    const escaped =
      typeof CSS !== "undefined" && typeof CSS.escape === "function"
        ? CSS.escape(dsId)
        : String(dsId).replace(/["\\]/g, "\\$&");
    const el = rootEl.querySelector(`details[data-ds-item="${escaped}"]`);
    if (!el) return false;
    el.open = true;
    requestAnimationFrame(() => {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.classList.remove("is-search-target");
      void el.offsetWidth;
      el.classList.add("is-search-target");
      window.setTimeout(() => el.classList.remove("is-search-target"), 1900);
    });
    return true;
  }

  function applyPendingOrState(nextState) {
    if (!nextState || typeof nextState !== "object") return;
    const nextDs = typeof nextState.ds === "string" ? nextState.ds.trim() : "";
    const hasExplicitQ = typeof nextState.q === "string";
    const nextQ = hasExplicitQ ? nextState.q.trim() : "";

    state.selectedDs = nextDs;
    if (hasExplicitQ) {
      state.query = nextQ;
    } else if (nextDs) {
      state.query = "";
    }

    if (!state.catalog) {
      state.pendingState = { ds: nextDs, q: state.query };
      return;
    }
    state.pendingState = null;

    const inp = rootEl?.querySelector("#ds-filter-input");
    if (inp && inp.value !== state.query) {
      inp.value = state.query;
    }
    renderListOnly();
    if (nextDs) {
      focusDatasetItem(nextDs);
    }
  }

  function bindEventsOnce() {
    if (state.eventsBound || !rootEl) return;
    state.eventsBound = true;
    bindDocsSubnav(rootEl, onNavigateView);

    rootEl.addEventListener("input", (ev) => {
      if (ev.target?.id === "ds-filter-input") {
        state.query = ev.target.value || "";
        renderListOnly();
        notifyStateChange();
      }
    });

    rootEl.addEventListener("toggle", (ev) => {
      const det = ev.target;
      if (det && det.matches?.("details.ds-acc")) {
        const itemId = det.getAttribute("data-ds-item") || "";
        if (det.open) {
          state.selectedDs = itemId;
          notifyStateChange();
        } else if (state.selectedDs === itemId) {
          state.selectedDs = "";
          notifyStateChange();
        }
      }
    }, true);

    rootEl.addEventListener("click", (ev) => {
      const btn = ev.target?.closest?.("button");
      if (!btn) return;
      if (btn.id === "ds-toggle-all") {
        state.allExpanded = !state.allExpanded;
        rootEl.querySelectorAll("details.ds-acc").forEach((el) => {
          el.open = state.allExpanded;
        });
        btn.textContent = state.allExpanded ? "Collapse All" : "Expand All";
        btn.setAttribute("aria-pressed", String(state.allExpanded));
        return;
      }
      if (btn.id === "ds-clear-filter") {
        state.query = "";
        const inp = rootEl.querySelector("#ds-filter-input");
        if (inp) inp.value = "";
        renderListOnly();
        notifyStateChange();
        return;
      }
      if (btn.hasAttribute("data-ds-retry")) {
        state.error = null;
        activate(true);
        return;
      }
      const wikiSec = btn.getAttribute("data-ds-wiki");
      if (wikiSec && typeof onOpenWikiSection === "function") {
        onOpenWikiSection(wikiSec);
        return;
      }
      if (btn.hasAttribute("data-ds-explore") && typeof onOpenExplore === "function") {
        onOpenExplore({});
      }
    });
  }

  function renderListOnly() {
    if (!rootEl || !state.catalog) return;
    const listHost = rootEl.querySelector("#ds-groups-host");
    const countEl = rootEl.querySelector("#ds-match-count");
    const clearBtn = rootEl.querySelector("#ds-clear-filter");
    if (!listHost) return;

    const filtered = filterCatalogGroups(state.catalog.groups, state.query);
    const totalShown = filtered.reduce((acc, g) => acc + g.items.length, 0);
    const totalAll = state.catalog.groups.reduce((acc, g) => acc + g.items.length, 0);

    if (countEl) {
      countEl.textContent = state.query.trim()
        ? `Showing ${totalShown} of ${totalAll} datasets`
        : `${totalAll} datasets across ${state.catalog.groups.length} groups`;
    }
    if (clearBtn) {
      clearBtn.classList.toggle("is-hidden", !state.query.trim());
    }

    if (!filtered.length) {
      listHost.innerHTML = `
        <div class="ds-empty">
          <p class="briefing-p" style="margin:0 0 8px 0;">No datasets match <strong>&ldquo;${esc(state.query.trim())}&rdquo;</strong>.</p>
          <button type="button" class="btn-link" id="ds-clear-filter-inline" data-ds-clear="1">Clear filter</button>
        </div>
      `;
      listHost.querySelector("#ds-clear-filter-inline")?.addEventListener("click", () => {
        state.query = "";
        const inp = rootEl.querySelector("#ds-filter-input");
        if (inp) inp.value = "";
        renderListOnly();
      });
      return;
    }

    const autoOpen = state.allExpanded || Boolean(state.query.trim());
    listHost.innerHTML = filtered
      .map((grp, idx) => {
        const subBits = [];
        if (grp.appBytes != null && grp.appBytes > 0) subBits.push(`app ${formatBytesHuman(grp.appBytes)}`);
        if (grp.rawBytes != null && grp.rawBytes > 0) subBits.push(`raw ${formatBytesHuman(grp.rawBytes)}`);
        return `
          <section class="ds-group" aria-labelledby="ds-grp-${esc(grp.id)}">
            <div class="ds-group-head">
              <div>
                <h2 id="ds-grp-${esc(grp.id)}" class="ds-group-title">${idx + 1}. ${esc(grp.title)}</h2>
                ${grp.description ? `<p class="ds-group-desc">${esc(grp.description)}</p>` : ""}
              </div>
              <div class="ds-group-stats num">
                <span>${grp.items.length} ${grp.items.length === 1 ? "dataset" : "datasets"}</span>
                ${subBits.length ? `<span>· ${esc(subBits.join(" · "))}</span>` : ""}
              </div>
            </div>
            <div class="ds-acc-list">
              ${grp.items.map((it) => renderAccordionItem(it, autoOpen || (Boolean(state.selectedDs) && it.id === state.selectedDs))).join("")}
            </div>
          </section>
        `;
      })
      .join("");
  }

  function render() {
    if (!rootEl) return;
    bindEventsOnce();

    if (state.loading && !state.catalog) {
      rootEl.innerHTML = `
        <div class="doc-page ds-page">
          ${renderDocsSubnavHtml("data-sources")}
          <p class="micro-note" style="padding:18px 0;">Loading Teton County open data catalog…</p>
        </div>
      `;
      return;
    }

    if (state.error && !state.catalog) {
      rootEl.innerHTML = `
        <div class="doc-page ds-page">
          ${renderDocsSubnavHtml("data-sources")}
          <header class="briefing-header">
            <p class="briefing-kicker">TETON COUNTY WATER EXPLORER · OPEN DATA INVENTORY</p>
            <h1 class="briefing-h1">Data Sources</h1>
          </header>
          <div class="card-flat ds-offline-box">
            <p class="doc-kicker" style="margin:0 0 4px 0;color:var(--amber);">Data Catalog Unavailable</p>
            <h2 style="margin:0 0 6px 0;font-size:16px;">Could not load <code>data/data_sources_catalog.json</code></h2>
            <p class="briefing-p" style="margin:0 0 12px 0;">
              This inventory is generated alongside the normalized <code>data/</code> bundle. If you are viewing a
              code-only preview or the dataset build is still running, retry below or read the provenance overview in the Research Wiki.
            </p>
            <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
              <button type="button" class="btn-action btn-action-sm" data-ds-retry="1">Retry Loading Catalog</button>
              <button type="button" class="btn-link" data-ds-wiki="our-data">Open Our Data (Public vs. Modeled) →</button>
              <button type="button" class="btn-link" data-ds-wiki="records">Public Records Requests →</button>
            </div>
            <p class="micro-note" style="margin:10px 0 0 0;">Detail: ${esc(state.error?.message || "dataset unavailable")}</p>
          </div>
        </div>
      `;
      return;
    }

    const cat = state.catalog;
    if (!cat) return;
    const sum = cat.summary;
    const genStr = cat.generatedAt ? fmtDateShort(cat.generatedAt) : "";

    rootEl.innerHTML = `
      <div class="doc-page ds-page">
        ${renderDocsSubnavHtml("data-sources")}

        <header class="briefing-header">
          <p class="briefing-kicker">TETON COUNTY WATER EXPLORER · OPEN DATA INVENTORY</p>
          <h1 class="briefing-h1">Data Sources</h1>
          <p class="briefing-lead">
            Every public federal, state, and Teton County dataset powering the groundwater model and interactive map,
            grouped by discipline with exact record counts, web-app vs. raw-cache sizes, and how each layer is used.
            Click any row to expand full provenance details and primary agency links.
          </p>
          ${
            genStr
              ? `<div class="briefing-meta-row num">
                  <span>Catalog compiled ${esc(genStr)}</span>
                  <span>Strict zero-PII export policy</span>
                </div>`
              : ""
          }
        </header>

        <section class="ds-kpi-strip num" aria-label="Open data inventory totals">
          <div class="ds-kpi-card">
            <div class="ds-kpi-val">${esc(fmtNum(sum.datasetsCount, 0))}</div>
            <div class="ds-kpi-lbl">Datasets Tracked</div>
            <div class="ds-kpi-sub">${cat.groups.length} primary source groups</div>
          </div>
          <div class="ds-kpi-card">
            <div class="ds-kpi-val">${esc(sum.appSizeLabel)}</div>
            <div class="ds-kpi-lbl">Web App Footprint</div>
            <div class="ds-kpi-sub">Compact normalized <code>data/</code> bundle</div>
          </div>
          <div class="ds-kpi-card">
            <div class="ds-kpi-val">${esc(sum.rawSizeLabel)}</div>
            <div class="ds-kpi-lbl">Raw Research Cache</div>
            <div class="ds-kpi-sub">Upstream DEMs, PRISM, quads &amp; 3D archives</div>
          </div>
          <div class="ds-kpi-card ds-kpi-moss">
            <div class="ds-kpi-val">${esc(fmtNum(sum.ownerPiiStored, 0))}</div>
            <div class="ds-kpi-lbl">Owner PII Stored</div>
            <div class="ds-kpi-sub">Well owner &amp; homeowner names stripped</div>
          </div>
        </section>

        <div class="ds-toolbar" role="search" aria-label="Filter data sources">
          <div class="ds-search-wrap">
            <label for="ds-filter-input" class="sr-only">Filter datasets by name, agency, or usage</label>
            <input type="search" id="ds-filter-input" class="ds-search-input" placeholder="Filter by dataset, agency (USGS, WDEQ, WSEO, PRISM), or use…" value="${esc(state.query)}">
            <button type="button" id="ds-clear-filter" class="btn-text ds-clear-btn${state.query.trim() ? "" : " is-hidden"}">Clear</button>
          </div>
          <div class="ds-toolbar-right">
            <span id="ds-match-count" class="ds-match-count num"></span>
            <button type="button" id="ds-toggle-all" class="btn-secondary ds-expand-btn" aria-pressed="${String(state.allExpanded)}">${state.allExpanded ? "Collapse All" : "Expand All"}</button>
          </div>
        </div>

        <div id="ds-groups-host" class="ds-groups-host"></div>

        <aside class="ds-privacy-foot">
          <p class="briefing-p" style="margin:0 0 8px 0;">
            <strong>Privacy &amp; Public Records Policy:</strong> ${esc(sum.privacyNote)}
          </p>
          <div class="meth-actions-row" style="margin-top:0;">
            <button type="button" class="btn-link" data-ds-wiki="our-data">Public Records vs. Model Estimates →</button>
            <button type="button" class="btn-link" data-ds-wiki="records">Request Missing Agency Data (W.S. § 16-4-201) →</button>
            <button type="button" class="btn-link" data-ds-explore="1">Inspect Layers in Explorer →</button>
          </div>
        </aside>
      </div>
    `;

    renderListOnly();
  }

  async function activate(forceReload = false) {
    if (!rootEl) return;
    if (state.catalog && !forceReload) {
      render();
      if (state.pendingState) {
        const pending = state.pendingState;
        state.pendingState = null;
        applyPendingOrState(pending);
      } else if (state.selectedDs) {
        focusDatasetItem(state.selectedDs);
      }
      return;
    }
    if (state.loading && loadPromise) return loadPromise;
    state.loading = true;
    state.error = null;
    render();
    loadPromise = (async () => {
      try {
        const raw = typeof loadCatalog === "function" ? await loadCatalog() : null;
        if (!raw) throw new Error("data_sources_catalog.json loader unavailable");
        state.catalog = normalizeDataSourcesCatalog(raw);
      } catch (err) {
        state.error = err;
      } finally {
        state.loading = false;
        loadPromise = null;
        render();
        if (state.catalog && state.pendingState) {
          const pending = state.pendingState;
          state.pendingState = null;
          applyPendingOrState(pending);
        } else if (state.catalog && state.selectedDs) {
          focusDatasetItem(state.selectedDs);
        }
      }
    })();
    return loadPromise;
  }

  return {
    activate,
    applyState: applyPendingOrState,
    getState,
    isLoaded: () => Boolean(state.catalog),
  };
}
