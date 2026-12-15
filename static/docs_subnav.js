// Shared Tufte editorial pill sub-navigation strip across Research, Data, Validation & Streamflow pages.
// Keeps the primary topbar clean at 4 tabs while linking all documentation & analytical views.

import { esc } from "./shared.js";

export const DOCS_SUBNAV_ITEMS = Object.freeze([
  Object.freeze({ view: "wiki", hash: "#wiki", label: "Research Wiki" }),
  Object.freeze({ view: "data-sources", hash: "#data-sources", label: "Data Sources" }),
  Object.freeze({ view: "model-testing", hash: "#model-testing", label: "How We Test" }),
  Object.freeze({ view: "testing-targets", hash: "#testing-targets", label: "Priority Testing Map" }),
  Object.freeze({ view: "streamflow", hash: "#streamflow", label: "Streamflow (10-Yr)" }),
  Object.freeze({ view: "wastewater", hash: "#wastewater", label: "Wastewater Map" }),
  Object.freeze({ view: "testing", hash: "#well-testing", label: "Well Testing" }),
]);

/**
 * Render the Tufte horizontal pill navigation strip as HTML.
 * @param {string} activeView One of "wiki" | "data-sources" | "model-testing" | "streamflow" | "testing"
 * @returns {string}
 */
export function renderDocsSubnavHtml(activeView = "") {
  const active = String(activeView || "").trim().toLowerCase();
  const pills = DOCS_SUBNAV_ITEMS.map((item) => {
    const isAct = item.view === active;
    return `<a href="${esc(item.hash)}" class="docs-subnav-pill${isAct ? " is-active" : ""}" data-docs-nav-view="${esc(item.view)}"${isAct ? ' aria-current="page"' : ""}>${esc(item.label)}</a>`;
  }).join("");

  return `
    <nav class="docs-subnav" aria-label="Research, data, and validation pages">
      <div class="docs-subnav-track">${pills}</div>
    </nav>
  `;
}

/**
 * Attach delegated click handling to any docs-subnav inside rootEl.
 * Returns a cleanup function.
 */
export function bindDocsSubnav(rootEl, onNavigateView) {
  if (!rootEl || typeof rootEl.addEventListener !== "function") return () => {};
  const handler = (ev) => {
    const link = ev.target?.closest?.("a[data-docs-nav-view]");
    if (!link) return;
    // Allow modifier-click / new-tab open natively
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey || ev.button === 1) return;
    const targetView = link.getAttribute("data-docs-nav-view");
    if (!targetView) return;
    if (typeof onNavigateView === "function") {
      ev.preventDefault();
      onNavigateView(targetView);
    }
  };
  rootEl.addEventListener("click", handler);
  return () => rootEl.removeEventListener("click", handler);
}

/**
 * Mount and wire the docs-subnav directly into a host element (e.g., #testing-docs-subnav).
 */
export function mountDocsSubnav(hostEl, activeView, onNavigateView) {
  if (!hostEl) return () => {};
  hostEl.innerHTML = renderDocsSubnavHtml(activeView);
  return bindDocsSubnav(hostEl, onNavigateView);
}
