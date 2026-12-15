// How the Groundwater Model Works — Two-Part Guide
// Part I: Plain-English Layperson Explainer with Custom SVG Visuals
// Part II: Technical Reference for Hydrogeologists & Environmental Consultants (MODFLOW 6 / PEST++ / RWPT)

import { esc, fmtNum } from "./shared.js";

const HIW_STYLE_ID = "powjh-how-it-works-styles";

function ensureHowItWorksStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(HIW_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = HIW_STYLE_ID;
  style.textContent = `
    :where(.hiw-page) {
      color: var(--ink);
    }
    :where(.hiw-jump-bar) {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 12px;
      margin: 14px 0 20px 0;
      padding: 10px 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
    }
    :where(.hiw-jump-tabs) {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .hiw-jump-btn {
      padding: 6px 12px;
      border-radius: var(--radius);
      border: 1px solid var(--border-strong);
      background: var(--paper);
      color: var(--ink);
      font-size: 12.2px;
      font-weight: 600;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    }
    .hiw-jump-btn:hover {
      background: var(--river-soft);
      border-color: var(--river);
      color: var(--river);
    }
    .hiw-jump-btn.is-primary {
      background: var(--river);
      border-color: var(--river);
      color: #ffffff;
    }
    .hiw-jump-btn.is-primary:hover {
      background: #224b66;
      border-color: #224b66;
      color: #ffffff;
    }
    :where(.hiw-part-banner) {
      margin: 26px 0 14px 0;
      padding: 14px 16px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--river);
      border-radius: var(--radius);
    }
    :where(.hiw-part-banner.is-tech) {
      margin-top: 38px;
      border-left-color: #3f4b56;
      background: #f2f1ec;
    }
    :where(.hiw-part-kicker) {
      margin: 0 0 4px 0;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--river);
    }
    :where(.hiw-part-banner.is-tech .hiw-part-kicker) {
      color: #3f4b56;
    }
    :where(.hiw-part-title) {
      margin: 0 0 4px 0;
      font-size: 19px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.25;
    }
    :where(.hiw-part-sub) {
      margin: 0;
      font-size: 13px;
      color: var(--ink-secondary);
      line-height: 1.48;
    }
    :where(.hiw-two-col) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 13px 14px;
    }
    :where(.hiw-card.is-accent-river) {
      border-top: 2px solid var(--river);
    }
    :where(.hiw-card.is-accent-amber) {
      border-top: 2px solid var(--amber);
    }
    :where(.hiw-card.is-accent-moss) {
      border-top: 2px solid var(--moss);
    }
    :where(.hiw-card.is-accent-terra) {
      border-top: 2px solid var(--terracotta);
    }
    :where(.hiw-card-kicker) {
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--ink-muted);
      margin: 0 0 4px 0;
    }
    :where(.hiw-card h4) {
      margin: 0 0 6px 0;
      font-size: 14px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.hiw-card p, .hiw-card li) {
      font-size: 12.6px;
      line-height: 1.52;
      color: var(--ink-secondary);
    }
    :where(.hiw-card p) {
      margin: 0;
    }
    :where(.hiw-card ul) {
      margin: 6px 0 0 0;
      padding-left: 18px;
    }
    :where(.hiw-card li) {
      margin-bottom: 4px;
    }
    :where(.hiw-figure) {
      margin: 14px 0 18px 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px 14px 10px 14px;
    }
    :where(.hiw-figure-title) {
      margin: 0 0 8px 0;
      font-size: 12.8px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.hiw-svg-wrap) {
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }
    :where(.hiw-svg-wrap svg) {
      display: block;
      width: 100%;
      height: auto;
      min-width: 540px;
    }
    :where(.hiw-figcaption) {
      margin-top: 8px;
      padding-top: 7px;
      border-top: 1px solid var(--border);
      font-size: 11.6px;
      color: var(--ink-muted);
      line-height: 1.45;
    }
    :where(.hiw-species-grid) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-species-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 12px;
    }
    :where(.hiw-species-head) {
      display: flex;
      align-items: center;
      gap: 7px;
      margin-bottom: 5px;
    }
    :where(.hiw-swatch) {
      width: 10px;
      height: 10px;
      border-radius: 2px;
      flex-shrink: 0;
    }
    :where(.hiw-species-name) {
      font-size: 12.8px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.hiw-species-meta) {
      font-size: 11px;
      color: var(--ink-muted);
      margin-bottom: 4px;
    }
    :where(.hiw-species-body) {
      margin: 0;
      font-size: 12px;
      color: var(--ink-secondary);
      line-height: 1.45;
    }
    :where(.hiw-swatch-demo) {
      display: inline-block;
      width: 28px;
      height: 12px;
      border-radius: 2px;
      vertical-align: middle;
      margin-right: 6px;
      border: 1px solid rgba(26, 33, 39, 0.24);
    }
    :where(.hiw-swatch-solid) {
      background: rgba(154, 62, 42, 0.68);
    }
    :where(.hiw-swatch-stipple) {
      background: repeating-linear-gradient(
        -45deg,
        rgba(154, 62, 42, 0.42) 0,
        rgba(154, 62, 42, 0.42) 2px,
        rgba(247, 246, 242, 0.85) 2px,
        rgba(247, 246, 242, 0.85) 5px
      );
    }
    :where(.hiw-eq-block) {
      margin: 10px 0 14px 0;
      padding: 11px 14px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--river);
      border-radius: var(--radius);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      line-height: 1.55;
      color: var(--ink);
      overflow-x: auto;
    }
    :where(.hiw-eq-label) {
      display: block;
      font-family: var(--font-sans);
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      margin-bottom: 4px;
    }
    :where(.hiw-kpi-strip) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-kpi) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 11px;
    }
    :where(.hiw-kpi-val) {
      font-size: 16px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.2;
    }
    :where(.hiw-kpi-lbl) {
      margin-top: 3px;
      font-size: 11px;
      font-weight: 600;
      color: var(--ink-secondary);
    }
    :where(.hiw-kpi-sub) {
      margin-top: 2px;
      font-size: 10.5px;
      color: var(--ink-muted);
      line-height: 1.3;
    }
    :where(.hiw-pill) {
      display: inline-block;
      padding: 1.5px 6px;
      border-radius: 2px;
      font-size: 10.5px;
      font-weight: 600;
      white-space: nowrap;
    }
    :where(.hiw-pill-pass) {
      background: var(--moss-soft);
      color: var(--moss);
      border: 1px solid rgba(74, 107, 83, 0.32);
    }
    :where(.hiw-pill-tech) {
      background: var(--river-soft);
      color: var(--river);
      border: 1px solid rgba(44, 93, 124, 0.3);
    }
    :where(.hiw-table-wrap) {
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      margin: 10px 0 16px 0;
    }
    :where(.hiw-note-box) {
      margin: 12px 0 16px 0;
      padding: 11px 14px;
      background: var(--paper-alt, #efede7);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      font-size: 12.4px;
      color: var(--ink-secondary);
      line-height: 1.52;
    }
    :where(.hiw-cal-list) {
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
      margin: 12px 0 18px 0;
    }
    :where(.hiw-cal-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--river);
      border-radius: var(--radius);
      padding: 13px 15px;
    }
    :where(.hiw-cal-head) {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
      padding-bottom: 7px;
      border-bottom: 1px solid var(--border);
    }
    :where(.hiw-cal-title-wrap) {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    :where(.hiw-cal-title) {
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
    }
    :where(.hiw-cal-head-right) {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    :where(.hiw-cal-cols) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }
    :where(.hiw-cal-col h5) {
      margin: 0 0 4px 0;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--ink-muted);
    }
    :where(.hiw-cal-col p) {
      margin: 0;
      font-size: 12.1px;
      line-height: 1.48;
      color: var(--ink-secondary);
    }
    :where(.hiw-pill-warn) {
      background: var(--amber-soft);
      color: var(--amber);
      border: 1px solid rgba(158, 107, 36, 0.34);
    }
    :where(.hiw-pill-muted) {
      background: var(--paper-alt, #efede7);
      color: var(--ink-secondary);
      border: 1px solid var(--border-strong);
    }
    :where(.hiw-three-col) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 11px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-discrepancy-box) {
      margin: 14px 0 18px 0;
      padding: 14px 16px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--amber);
      border-radius: var(--radius);
    }
    :where(.hiw-discrepancy-box h4) {
      margin: 0 0 6px 0;
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
    }
    :where(.hiw-discrepancy-box p) {
      margin: 0 0 10px 0;
      font-size: 12.6px;
      line-height: 1.52;
      color: var(--ink-secondary);
    }
    :where(.hiw-glossary-controls) {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 12px;
      margin: 10px 0 12px 0;
    }
    :where(.hiw-glossary-input) {
      flex: 1 1 240px;
      max-width: 380px;
      padding: 6px 10px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius);
      background: var(--surface);
      color: var(--ink);
      font-size: 12.5px;
      font-family: inherit;
    }
    :where(.hiw-glossary-input:focus) {
      outline: 2px solid rgba(44, 93, 124, 0.25);
      border-color: var(--river);
    }
    :where(.hiw-glossary-group-title) {
      margin: 16px 0 8px 0;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
    }
    :where(.hiw-glossary-grid) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 9px;
      margin: 0 0 12px 0;
    }
    :where(.hiw-glossary-item) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 9px 11px;
    }
    :where(.hiw-glossary-term) {
      font-size: 12.6px;
      font-weight: 700;
      color: var(--ink);
      margin-bottom: 3px;
    }
    :where(.hiw-glossary-def) {
      margin: 0;
      font-size: 12px;
      line-height: 1.46;
      color: var(--ink-secondary);
    }
    :where(.hiw-details) {
      margin: 16px 0 18px 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 14px;
    }
    :where(.hiw-details summary) {
      cursor: pointer;
      font-size: 12.6px;
      font-weight: 650;
      color: var(--ink);
      list-style: none;
    }
    :where(.hiw-details summary::-webkit-details-marker) {
      display: none;
    }
    :where(.hiw-details summary::before) {
      content: "▸ ";
      color: var(--river);
    }
    :where(.hiw-details[open] summary::before) {
      content: "▾ ";
    }
    :where(.hiw-details-body) {
      margin-top: 10px;
      padding-top: 9px;
      border-top: 1px solid var(--border);
      font-size: 12.2px;
      line-height: 1.5;
      color: var(--ink-secondary);
    }
    @media (max-width: 820px) {
      :where(.hiw-cal-cols),
      :where(.hiw-three-col),
      :where(.hiw-glossary-grid) {
        grid-template-columns: 1fr;
        gap: 9px;
      }
      :where(.hiw-two-col) {
        grid-template-columns: 1fr;
      }
      :where(.hiw-species-grid) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.hiw-kpi-strip) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }
    @media (max-width: 540px) {
      :where(.hiw-species-grid) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Visual 1: Layered Sand-and-Gravel Basin Cross-Section SVG (Plain English)
// ---------------------------------------------------------------------------
function svgValleyBasinDiagram() {
  return `
    <svg viewBox="0 0 760 286" role="img" aria-label="Cross-section diagram of Jackson Hole's 6-layer alluvial gravel aquifer and West Gros Ventre Butte">
      <defs>
        <pattern id="hiw-gravel-pat" width="12" height="10" patternUnits="userSpaceOnUse">
          <circle cx="3" cy="3" r="1.1" fill="#8b7d66" opacity="0.32" />
          <circle cx="9" cy="7" r="1.4" fill="#8b7d66" opacity="0.26" />
          <circle cx="7" cy="2" r="0.8" fill="#8b7d66" opacity="0.24" />
        </pattern>
        <pattern id="hiw-rock-pat" width="14" height="14" patternUnits="userSpaceOnUse">
          <path d="M0 14 L14 0 M-4 4 L4 -4 M10 18 L18 10" stroke="#7d776b" stroke-width="0.9" opacity="0.35" />
        </pattern>
        <marker id="hiw-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#2c5d7c" />
        </marker>
      </defs>

      <!-- Sky / paper backdrop -->
      <rect x="0" y="0" width="760" height="286" fill="#f7f6f2" rx="4" />

      <!-- Bedrock floor & mountain flanks -->
      <path d="M0,48 L95,126 L155,148 L368,152 L420,96 L486,96 L520,150 L628,146 L700,118 L760,56 L760,268 L0,268 Z" fill="#dcd7cc" />
      <path d="M0,48 L95,126 L155,148 L368,152 L420,96 L486,96 L520,150 L628,146 L700,118 L760,56 L760,268 L0,268 Z" fill="url(#hiw-rock-pat)" />

      <!-- Alluvial aquifer basin fill (west + east of West Gros Ventre Butte) -->
      <!-- West valley (Wilson / Fish Creek / Snake River) -->
      <path d="M126,138 L374,148 L368,246 L170,246 Z" fill="#e9e2d2" />
      <!-- Layer 1 shallow gravel (saturated tint below water table) -->
      <path d="M138,142 L374,148 L372,175 L150,175 Z" fill="#cfe0ea" opacity="0.72" />
      <!-- Layers 2-3 main drinking-water gravel -->
      <path d="M150,175 L372,175 L370,214 L162,214 Z" fill="#b4cfe0" opacity="0.78" />
      <!-- Layers 4-6 deeper cobble/sand -->
      <path d="M162,214 L370,214 L368,246 L170,246 Z" fill="#9fb9cb" opacity="0.62" />
      <path d="M126,138 L374,148 L368,246 L170,246 Z" fill="url(#hiw-gravel-pat)" />

      <!-- East valley (Flat Creek / Town of Jackson) -->
      <path d="M512,146 L654,138 L628,236 L520,236 Z" fill="#e9e2d2" />
      <path d="M514,150 L646,144 L640,175 L516,175 Z" fill="#cfe0ea" opacity="0.72" />
      <path d="M516,175 L640,175 L633,210 L518,210 Z" fill="#b4cfe0" opacity="0.78" />
      <path d="M518,210 L633,210 L628,236 L520,236 Z" fill="#9fb9cb" opacity="0.62" />
      <path d="M512,146 L654,138 L628,236 L520,236 Z" fill="url(#hiw-gravel-pat)" />

      <!-- West Gros Ventre Butte highlight -->
      <path d="M372,150 L422,94 L486,94 L516,150 L520,246 L368,246 Z" fill="#cfc9bc" stroke="#7c7568" stroke-width="1.2" />
      <path d="M372,150 L422,94 L486,94 L516,150 L520,246 L368,246 Z" fill="url(#hiw-rock-pat)" />

      <!-- Ground surface line -->
      <path d="M0,48 L95,126 L138,142 L374,148 L422,94 L486,94 L516,150 L654,138 L700,118 L760,56" fill="none" stroke="#3b372f" stroke-width="2" />

      <!-- Water table dashed line -->
      <path d="M138,150 Q245,154 373,156" fill="none" stroke="#1f5578" stroke-width="1.8" stroke-dasharray="5,3" />
      <path d="M516,157 Q580,155 645,150" fill="none" stroke="#1f5578" stroke-width="1.8" stroke-dasharray="5,3" />

      <!-- Snake River & Fish Creek & Flat Creek channel dips -->
      <ellipse cx="212" cy="144" rx="11" ry="4" fill="#3b7ca5" />
      <ellipse cx="305" cy="147" rx="22" ry="5.5" fill="#2c5d7c" />
      <ellipse cx="578" cy="145" rx="13" ry="4" fill="#3b7ca5" />

      <!-- Sample domestic wells drawing from L2-L3 -->
      <line x1="184" y1="143" x2="184" y2="196" stroke="#222a30" stroke-width="1.6" />
      <rect x="181.5" y="184" width="5" height="12" fill="#2c5d7c" stroke="#ffffff" stroke-width="0.7" />
      <circle cx="184" cy="141" r="2.6" fill="#222a30" />

      <line x1="552" y1="146" x2="552" y2="202" stroke="#222a30" stroke-width="1.6" />
      <rect x="549.5" y="188" width="5" height="14" fill="#2c5d7c" stroke="#ffffff" stroke-width="0.7" />
      <circle cx="552" cy="144" r="2.6" fill="#222a30" />

      <!-- Underground flow arrows (placed cleanly clear of layer labels) -->
      <path d="M148,162 L176,164" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#hiw-arr-blue)" />
      <path d="M332,198 L360,196" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#hiw-arr-blue)" />
      <path d="M624,188 C598,191 574,191 542,188" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#hiw-arr-blue)" />

      <!-- Snowmelt runoff arrows on flanks -->
      <path d="M46,66 L86,102" fill="none" stroke="#4a7c9b" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#hiw-arr-blue)" />
      <path d="M718,74 L676,108" fill="none" stroke="#4a7c9b" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#hiw-arr-blue)" />

      <!-- Labels -->
      <text x="14" y="34" font-size="11.5" font-weight="700" fill="#2c3338">Teton Range (West)</text>
      <text x="14" y="48" font-size="10" fill="#5e656b">Snowmelt recharge</text>
      <text x="615" y="34" font-size="11.5" font-weight="700" fill="#2c3338">Gros Ventre / Snow King</text>
      <text x="642" y="48" font-size="10" fill="#5e656b">Mountain runoff</text>

      <text x="212" y="131" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2c5d7c">Fish Creek</text>
      <text x="305" y="132" text-anchor="middle" font-size="11" font-weight="700" fill="#1e4964">Snake River</text>
      <text x="578" y="131" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2c5d7c">Flat Creek / Jackson</text>

      <!-- Butte callout -->
      <text x="444" y="128" text-anchor="middle" font-size="11" font-weight="700" fill="#2c2a26">W. Gros Ventre</text>
      <text x="444" y="142" text-anchor="middle" font-size="11" font-weight="700" fill="#2c2a26">Butte</text>
      <text x="444" y="159" text-anchor="middle" font-size="9.5" fill="#58544c">Low-K bedrock</text>
      <text x="444" y="171" text-anchor="middle" font-size="9.5" fill="#58544c">splits flow</text>

      <!-- Layer labels on right/inside -->
      <text x="270" y="169" text-anchor="middle" font-size="10" font-weight="600" fill="#1b3a4f">Layer 1 · Shallow gravel (~92 ft)</text>
      <text x="270" y="200" text-anchor="middle" font-size="10" font-weight="600" fill="#153245">Layers 2–3 · Main well zone (~115 ft)</text>
      <text x="270" y="234" text-anchor="middle" font-size="9.8" fill="#1c3547">Layers 4–6 · Deep glacial fill (~525 ft)</text>

      <text x="148" y="120" text-anchor="middle" font-size="9.5" font-weight="600" fill="#222a30">Domestic well</text>
      <line x1="158" y1="124" x2="181" y2="140" stroke="#5f666c" stroke-width="0.9" />

      <!-- Bottom legend strip -->
      <line x1="16" y1="268" x2="36" y2="268" stroke="#1f5578" stroke-width="1.8" stroke-dasharray="5,3" />
      <text x="42" y="272" font-size="10" fill="#444c52">Water table</text>

      <rect x="122" y="263" width="12" height="9" fill="#b4cfe0" stroke="#7f9cb0" stroke-width="0.8" />
      <text x="139" y="272" font-size="10" fill="#444c52">Porous sand &amp; gravel (fast flow)</text>

      <rect x="322" y="263" width="12" height="9" fill="#cfc9bc" stroke="#7c7568" stroke-width="0.8" />
      <text x="339" y="272" font-size="10" fill="#444c52">Tight bedrock (barrier)</text>

      <rect x="476" y="263" width="6" height="10" fill="#2c5d7c" />
      <text x="488" y="272" font-size="10" fill="#444c52">Well screen (water intake)</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 2: River Underflow & Depth Layers SVG (Plain English)
// ---------------------------------------------------------------------------
function svgRiverUnderflowDiagram() {
  return `
    <svg viewBox="0 0 760 258" role="img" aria-label="Longitudinal diagram showing how a plume sinks under a losing river reach and rises back up toward a domestic well in a gaining reach">
      <defs>
        <linearGradient id="hiw-plume-grad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#9a3e2a" stop-opacity="0.72" />
          <stop offset="55%" stop-color="#2c5d7c" stop-opacity="0.58" />
          <stop offset="100%" stop-color="#2c5d7c" stop-opacity="0.28" />
        </linearGradient>
        <marker id="hiw-arr-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#1d445d" />
        </marker>
        <marker id="hiw-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#8f3222" />
        </marker>
      </defs>

      <rect x="0" y="0" width="760" height="258" fill="#f7f6f2" rx="4" />

      <!-- Land surface sloping left (north) to right (south) -->
      <path d="M0,78 L250,92 L322,102 L408,102 L462,96 L760,114 L760,236 L0,236 Z" fill="#e9e2d2" />
      <!-- Saturated aquifer -->
      <path d="M0,96 L250,104 L462,108 L760,124 L760,214 L0,214 Z" fill="#c6dce9" opacity="0.72" />
      <!-- Bedrock floor thinning toward south -->
      <path d="M0,214 L490,214 L630,192 L760,186 L760,236 L0,236 Z" fill="#d0cabd" stroke="#857e70" stroke-width="1" />

      <!-- Ground surface & water table -->
      <path d="M0,78 L250,92 L322,102 L408,102 L462,96 L760,114" fill="none" stroke="#3b372f" stroke-width="1.8" />
      <path d="M0,96 L250,104 L462,108 L760,124" fill="none" stroke="#1f5578" stroke-width="1.6" stroke-dasharray="5,3" />

      <!-- Losing River Channel (left-center) -->
      <path d="M292,98 Q365,116 432,98 Z" fill="#2c6b92" />

      <!-- Plume body sinking beneath losing river and rising at gaining/well zone -->
      <path d="M98,96 C158,108 245,134 362,158 C465,176 555,168 625,146 C645,140 662,135 678,136 L678,158 C610,180 480,196 358,184 C236,166 156,130 92,108 Z" fill="url(#hiw-plume-grad)" />

      <!-- Source icon on left (Airport / Septic / Tank) -->
      <rect x="64" y="64" width="60" height="16" rx="2" fill="#9a3e2a" />
      <text x="94" y="75.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">Source</text>
      <path d="M94,82 L94,95" stroke="#8f3222" stroke-width="1.8" marker-end="url(#hiw-arr-red)" />

      <!-- Downward clean river seepage arrows (losing reach) -->
      <path d="M338,109 L338,134" stroke="#1d445d" stroke-width="1.6" marker-end="url(#hiw-arr-dark)" />
      <path d="M366,112 L366,138" stroke="#1d445d" stroke-width="1.6" marker-end="url(#hiw-arr-dark)" />
      <path d="M394,109 L394,134" stroke="#1d445d" stroke-width="1.6" marker-end="url(#hiw-arr-dark)" />

      <!-- Plume travel trajectory arrow -->
      <path d="M126,110 C215,138 292,164 365,170 C455,176 540,164 612,148" fill="none" stroke="#8f3222" stroke-width="1.7" stroke-dasharray="4,2" marker-end="url(#hiw-arr-red)" />

      <!-- Upward groundwater flow + domestic well on right -->
      <path d="M555,194 L575,168" stroke="#1d445d" stroke-width="1.5" marker-end="url(#hiw-arr-dark)" />
      <path d="M618,186 L628,156" stroke="#1d445d" stroke-width="1.5" marker-end="url(#hiw-arr-dark)" />

      <!-- Domestic well drawing from L2 -->
      <line x1="636" y1="106" x2="636" y2="162" stroke="#1d242a" stroke-width="2" />
      <rect x="633" y="142" width="6" height="18" fill="#9a3e2a" stroke="#ffffff" stroke-width="0.8" />
      <rect x="626" y="94" width="20" height="12" rx="1.5" fill="#49535c" />

      <!-- Step callout badges -->
      <g>
        <rect x="18" y="14" width="212" height="40" rx="3" fill="#ffffff" stroke="#d5d1c6" />
        <text x="28" y="29" font-size="10.5" font-weight="700" fill="#8f3222">1. Enters shallow water table</text>
        <text x="28" y="44" font-size="9.8" fill="#525a61">Moves downhill with groundwater.</text>
      </g>

      <g>
        <rect x="256" y="14" width="228" height="40" rx="3" fill="#ffffff" stroke="#d5d1c6" />
        <text x="266" y="29" font-size="10.5" font-weight="700" fill="#1e4964">2. Losing river pushes it deeper</text>
        <text x="266" y="44" font-size="9.8" fill="#525a61">River water sinks into gravel, riding on top.</text>
      </g>

      <g>
        <rect x="510" y="14" width="232" height="40" rx="3" fill="#ffffff" stroke="#d5d1c6" />
        <text x="520" y="29" font-size="10.5" font-weight="700" fill="#2c3338">3. Rises into wells &amp; springs</text>
        <text x="520" y="44" font-size="9.8" fill="#525a61">Bedrock rises &amp; wells pull deep flow up.</text>
      </g>

      <!-- Labels inside diagram -->
      <text x="364" y="88" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e4964">Snake River (Losing Reach)</text>
      <text x="364" y="169" text-anchor="middle" font-size="9.6" font-weight="600" fill="#ffffff" style="text-shadow: 0 1px 2px rgba(15,35,50,0.65);">Plume passes 40–100 ft below riverbed</text>
      <text x="636" y="88" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d242a">Well (60–150 ft)</text>
      <text x="692" y="218" text-anchor="middle" font-size="9.8" fill="#524d45">Shallower bedrock</text>

      <text x="16" y="250" font-size="10" fill="#525a61">Direction of valley groundwater flow: North (up-valley) → South (down-valley toward Wilson &amp; Hoback)</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 3: 112-Year Historical Timeline & Confidence Eras SVG (Plain English)
// ---------------------------------------------------------------------------
function svgTimelineErasDiagram() {
  return `
    <svg viewBox="0 0 760 198" role="img" aria-label="Timeline from 1915 to 2036 showing the 4 data confidence eras and key Jackson Hole milestones">
      <rect x="0" y="0" width="760" height="198" fill="#f7f6f2" rx="4" />

      <!-- 4 Era Bands (x=24..736, span=121 yrs 1915..2036 => 5.884 px/yr) -->
      <!-- Era 1: 1915-1958 (43 yrs -> 24..277) -->
      <rect x="24" y="92" width="253" height="22" fill="#e5d9c3" stroke="#c7b595" />
      <!-- Era 2: 1959-1995 (37 yrs -> 277..495) -->
      <rect x="277" y="92" width="218" height="22" fill="#d9e3ea" stroke="#adc2d1" />
      <!-- Era 3: 1996-2026 (31 yrs -> 495..677) -->
      <rect x="495" y="92" width="182" height="22" fill="#b8d0df" stroke="#5d8ba8" />
      <!-- Era 4: 2027-2036 (10 yrs -> 677..736) -->
      <rect x="677" y="92" width="59" height="22" fill="#cfe0d3" stroke="#6f9478" />

      <!-- Era band labels inside bars -->
      <text x="150" y="106.5" text-anchor="middle" font-size="10" font-weight="700" fill="#5e4926">Historical (1915–1958)</text>
      <text x="386" y="106.5" text-anchor="middle" font-size="10" font-weight="700" fill="#2c516b">Buildout (1959–1995)</text>
      <text x="586" y="106.5" text-anchor="middle" font-size="10" font-weight="700" fill="#173a52">Calibrated (1996–2026)</text>
      <text x="706" y="106.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2f5238">A / B</text>

      <!-- Today vertical marker at 2026 (x=677) -->
      <line x1="677" y1="68" x2="677" y2="124" stroke="#9a3e2a" stroke-width="2" />
      <text x="677" y="62" text-anchor="middle" font-size="10" font-weight="700" fill="#9a3e2a">2026 Today</text>

      <!-- Milestone ticks & non-overlapping staggered labels (top row + bottom row) -->
      <!-- 1919 (x=48) top -->
      <line x1="48" y1="74" x2="48" y2="92" stroke="#5a6066" stroke-width="1" />
      <circle cx="48" cy="92" r="2.6" fill="#2c3338" />
      <text x="48" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c3338">1919</text>
      <text x="48" y="66" text-anchor="middle" font-size="9" fill="#545b61">Flat Ck sewer</text>

      <!-- 1927 (x=95) bottom -->
      <line x1="95" y1="114" x2="95" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="95" cy="114" r="2.6" fill="#2c5d7c" />
      <text x="95" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1f4c69">1927</text>
      <text x="95" y="157" text-anchor="middle" font-size="9" fill="#545b61">Kelly Flood</text>

      <!-- 1946 (x=206) top -->
      <line x1="206" y1="74" x2="206" y2="92" stroke="#5a6066" stroke-width="1" />
      <circle cx="206" cy="92" r="2.6" fill="#4a6b53" />
      <text x="206" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#35523d">1946</text>
      <text x="206" y="66" text-anchor="middle" font-size="9" fill="#545b61">2,4-D / DDT era</text>

      <!-- 1959 (x=283) bottom -->
      <line x1="283" y1="114" x2="283" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="283" cy="114" r="2.6" fill="#2c3338" />
      <text x="283" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c3338">1959–64</text>
      <text x="283" y="157" text-anchor="middle" font-size="9" fill="#545b61">USACE Levees</text>

      <!-- 1969 (x=342) top -->
      <line x1="342" y1="74" x2="342" y2="92" stroke="#5a6066" stroke-width="1" />
      <circle cx="342" cy="92" r="2.6" fill="#2c3338" />
      <text x="342" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c3338">1969</text>
      <text x="342" y="66" text-anchor="middle" font-size="9" fill="#545b61">TVWSD UIC</text>

      <!-- 1978 (x=395) bottom -->
      <line x1="395" y1="114" x2="395" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="395" cy="114" r="2.6" fill="#9e6b24" />
      <text x="395" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7d5317">1978</text>
      <text x="395" y="157" text-anchor="middle" font-size="9" fill="#545b61">South Park WWTP</text>

      <!-- 1979 (x=422 offset right slightly for legibility, line to 401) top -->
      <line x1="401" y1="92" x2="424" y2="74" stroke="#5a6066" stroke-width="1" />
      <circle cx="401" cy="92" r="2.6" fill="#2c5d7c" />
      <text x="430" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e4964">1979</text>
      <text x="430" y="66" text-anchor="middle" font-size="9" fill="#545b61">JAC PFAS begins</text>

      <!-- 1996 (x=495) bottom -->
      <line x1="495" y1="114" x2="495" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="495" cy="114" r="2.6" fill="#173a52" />
      <text x="495" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#173a52">1996</text>
      <text x="495" y="157" text-anchor="middle" font-size="9" fill="#545b61">Modern monitoring</text>

      <!-- 2023 (x=640) bottom -->
      <line x1="659" y1="114" x2="632" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="659" cy="114" r="2.6" fill="#2c5d7c" />
      <text x="626" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e4964">Oct 2023</text>
      <text x="626" y="157" text-anchor="middle" font-size="9" fill="#545b61">AFFF halted</text>

      <!-- 2036 (x=736) bottom -->
      <text x="722" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2f5238">2036</text>
      <text x="722" y="157" text-anchor="middle" font-size="9" fill="#545b61">Outlook</text>

      <!-- Axis endpoints & note -->
      <text x="24" y="185" font-size="9.5" fill="#5a6066">Confidence increases from left to right as USGS gauges, WSEO well permits (1957+), and WDEQ/EPA sampling expand.</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 4: Hydraulic Gradient, Darcy Flux & Seepage Velocity SVG
// ---------------------------------------------------------------------------
function svgFlowVectorsGradientsDiagram() {
  return `
    <svg viewBox="0 0 760 252" role="img" aria-label="Diagram showing hydraulic head slope (gradient), Darcy flux versus faster pore seepage velocity, and depth-dependent flow vectors across losing and gaining reaches">
      <defs>
        <marker id="hiw-arr-vec" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#2c5d7c" />
        </marker>
        <marker id="hiw-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#9e6b24" />
        </marker>
      </defs>

      <rect x="0" y="0" width="760" height="252" fill="#f7f6f2" rx="4" />

      <!-- Left panel: Head Gradient -> Darcy Flux -> Seepage Velocity -->
      <rect x="14" y="14" width="356" height="224" rx="4" fill="#ffffff" stroke="#d5d1c6" />
      <text x="26" y="34" font-size="11" font-weight="700" fill="#1e4964">1. From Water Levels to Map Flow Vectors</text>

      <!-- Two piezometers showing h1 > h2 -->
      <line x1="34" y1="68" x2="352" y2="94" stroke="#5b554b" stroke-width="1.4" />
      <path d="M34,86 L352,130 L352,188 L34,188 Z" fill="#d5e5ef" opacity="0.72" />
      <line x1="34" y1="86" x2="352" y2="130" stroke="#1f5578" stroke-width="2" stroke-dasharray="5,3" />

      <!-- Well A (h1) -->
      <line x1="88" y1="54" x2="88" y2="156" stroke="#222a30" stroke-width="2" />
      <rect x="85" y="138" width="6" height="16" fill="#2c5d7c" />
      <circle cx="88" cy="93.5" r="3" fill="#1f5578" />
      <text x="88" y="49" text-anchor="middle" font-size="9.5" font-weight="700" fill="#222a30">Well A (h₁)</text>

      <!-- Well B (h2) -->
      <line x1="278" y1="68" x2="278" y2="168" stroke="#222a30" stroke-width="2" />
      <rect x="275" y="150" width="6" height="16" fill="#2c5d7c" />
      <circle cx="278" cy="119.5" r="3" fill="#1f5578" />
      <text x="278" y="63" text-anchor="middle" font-size="9.5" font-weight="700" fill="#222a30">Well B (h₂)</text>

      <!-- Delta h and Delta L bracket -->
      <line x1="88" y1="93.5" x2="278" y2="93.5" stroke="#9a3e2a" stroke-width="1" stroke-dasharray="3,2" />
      <line x1="278" y1="93.5" x2="278" y2="119.5" stroke="#9a3e2a" stroke-width="1.6" />
      <text x="290" y="109" font-size="9.5" font-weight="700" fill="#9a3e2a">Δh</text>
      <text x="183" y="88" text-anchor="middle" font-size="9.2" fill="#9a3e2a">ΔL · Gradient i = Δh / ΔL</text>

      <!-- Darcy flux vs faster seepage velocity arrow -->
      <path d="M108,142 L170,150" stroke="#9e6b24" stroke-width="2.2" marker-end="url(#hiw-arr-amber)" />
      <text x="108" y="164" font-size="9.2" font-weight="600" fill="#7c5218">Darcy flux q = −K · i</text>

      <path d="M108,125 L234,142" stroke="#2c5d7c" stroke-width="2.4" marker-end="url(#hiw-arr-vec)" />
      <text x="116" y="119" font-size="9.5" font-weight="700" fill="#1e4964">Seepage velocity v = q / nₑ (faster in pores)</text>

      <!-- Bottom formula summary -->
      <rect x="26" y="196" width="332" height="32" rx="3" fill="#f7f6f2" stroke="#e2dfd6" />
      <text x="35" y="210" font-size="9.4" font-weight="600" fill="#2c3338">Example (JAC Outwash): K ≈ 780 m/d, i = 0.0069, nₑ = 0.30</text>
      <text x="35" y="222" font-size="9.2" fill="#525a61">Pore water moves ~38–39 ft/day (3.3× faster than bulk Darcy flux).</text>

      <!-- Right panel: 3 Depth Horizons & Vertical Gradients -->
      <rect x="386" y="14" width="360" height="224" rx="4" fill="#ffffff" stroke="#d5d1c6" />
      <text x="398" y="34" font-size="11" font-weight="700" fill="#1e4964">2. Depth Shear &amp; Vertical Gradients (3D Model)</text>

      <!-- Three horizontal depth bands -->
      <rect x="400" y="48" width="332" height="44" fill="#fbf5e9" stroke="#e5d6b7" />
      <rect x="400" y="92" width="332" height="48" fill="#edf4f8" stroke="#c3d7e4" />
      <rect x="400" y="140" width="332" height="48" fill="#f3eef5" stroke="#d4c6dc" />

      <text x="410" y="64" font-size="10" font-weight="700" fill="#8b5a14">25 ft Shallow (L1)</text>
      <text x="410" y="79" font-size="9.1" fill="#5b5449">Masked where dry (vadose &gt; 25 ft); river exchange</text>
      <path d="M626,64 L692,68" stroke="#9e6b24" stroke-width="2" marker-end="url(#hiw-arr-amber)" />
      <path d="M668,72 L674,88" stroke="#2c5d7c" stroke-width="1.3" stroke-dasharray="2,2" marker-end="url(#hiw-arr-vec)" />

      <text x="410" y="109" font-size="10" font-weight="700" fill="#1e4964">95 ft Well Zone (L2–L3)</text>
      <text x="410" y="124" font-size="9.1" fill="#46525c">Peak gravel velocity; splits around bedrock buttes</text>
      <path d="M614,113 L714,116" stroke="#2c5d7c" stroke-width="2.4" marker-end="url(#hiw-arr-vec)" />

      <text x="410" y="157" font-size="10" font-weight="700" fill="#6b3461">320 ft Deep Fill (L4–L6)</text>
      <text x="410" y="172" font-size="9.1" fill="#544b57">Slower glacial fill / fractured bedrock; azimuth shear</text>
      <path d="M642,163 L686,161" stroke="#6b3461" stroke-width="1.8" marker-end="url(#hiw-arr-vec)" />

      <rect x="400" y="196" width="332" height="32" rx="3" fill="#f7f6f2" stroke="#e2dfd6" />
      <text x="409" y="210" font-size="9.3" font-weight="600" fill="#2c3338">Vertical gradient iᵥ = −Δh/Δz (Kₕ / Kᵥ = 9.0 anisotropy)</text>
      <text x="409" y="222" font-size="9.1" fill="#525a61">Downward under losing rivers; upward near gaining creeks &amp; wells.</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 5: Industry-Software Equivalence & Pipeline SVG (Consultant Ref)
// ---------------------------------------------------------------------------
function svgArchitectureEquivalenceDiagram() {
  return `
    <svg viewBox="0 0 760 226" role="img" aria-label="Technical pipeline mapping USGS MODFLOW 6, PEST++, and MT3D-USGS / MODPATH concepts to our 3D groundwater flow, regularized K calibration, particle transport, and browser visualization">
      <defs>
        <marker id="hiw-arr-pipe" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#465563" />
        </marker>
      </defs>

      <rect x="0" y="0" width="760" height="226" fill="#f7f6f2" rx="4" />

      <!-- Row Headers -->
      <text x="16" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 1 · 3D FLOW SOLVER</text>
      <text x="206" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 2 · CALIBRATION</text>
      <text x="396" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 3 · 3D TRANSPORT</text>
      <text x="586" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 4 · MAP DELIVERY</text>

      <!-- Stage 1 Box -->
      <rect x="14" y="32" width="166" height="106" rx="4" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.5" />
      <text x="24" y="51" font-size="11.2" font-weight="700" fill="#1e4964">3D Finite-Volume Flow</text>
      <text x="24" y="67" font-size="9.8" fill="#3a4248">6 × 490 × 355 (100 m)</text>
      <text x="24" y="81" font-size="9.8" fill="#3a4248">768,882 active 3D cells</text>
      <text x="24" y="95" font-size="9.8" fill="#3a4248">488 quarterly periods</text>
      <text x="24" y="111" font-size="9.5" font-weight="600" fill="#2f5238">0.000% mass-balance err</text>
      <text x="24" y="126" font-size="9.2" fill="#636b73">Rivers · Recharge · Wells</text>

      <!-- Arrow 1->2 -->
      <line x1="180" y1="85" x2="201" y2="85" stroke="#465563" stroke-width="1.6" marker-end="url(#hiw-arr-pipe)" />

      <!-- Stage 2 Box -->
      <rect x="204" y="32" width="166" height="106" rx="4" fill="#ffffff" stroke="#4a6b53" stroke-width="1.5" />
      <text x="214" y="51" font-size="11.2" font-weight="700" fill="#2f5238">Regularized K Inversion</text>
      <text x="214" y="67" font-size="9.8" fill="#3a4248">9 geologic zones + smooth</text>
      <text x="214" y="81" font-size="9.8" fill="#3a4248">cell-by-cell K refinement</text>
      <text x="214" y="95" font-size="9.8" fill="#3a4248">163 USGS + 3,460 WSEO</text>
      <text x="214" y="111" font-size="9.5" font-weight="600" fill="#2f5238">USGS MedAE 6.8 → 4.1 ft</text>
      <text x="214" y="126" font-size="9.2" fill="#636b73">20% spatial holdout CV</text>

      <!-- Arrow 2->3 -->
      <line x1="370" y1="85" x2="391" y2="85" stroke="#465563" stroke-width="1.6" marker-end="url(#hiw-arr-pipe)" />

      <!-- Stage 3 Box -->
      <rect x="394" y="32" width="166" height="106" rx="4" fill="#ffffff" stroke="#9a3e2a" stroke-width="1.5" />
      <text x="404" y="51" font-size="10.8" font-weight="700" fill="#80301e">3D Particle Tracking</text>
      <text x="404" y="67" font-size="9.8" fill="#3a4248">Advection + Xu-Eckstein</text>
      <text x="404" y="81" font-size="9.8" fill="#3a4248">Dispersion + Sorption (R)</text>
      <text x="404" y="95" font-size="9.8" fill="#3a4248">Dual-domain tailing + decay</text>
      <text x="404" y="111" font-size="9.5" font-weight="600" fill="#2f5238">5 nested 10–50 m studies</text>
      <text x="404" y="126" font-size="9.2" fill="#636b73">Site peaks preserved</text>

      <!-- Arrow 3->4 -->
      <line x1="560" y1="85" x2="581" y2="85" stroke="#465563" stroke-width="1.6" marker-end="url(#hiw-arr-pipe)" />

      <!-- Stage 4 Box -->
      <rect x="584" y="32" width="162" height="106" rx="4" fill="#ffffff" stroke="#6c757d" stroke-width="1.5" />
      <text x="594" y="51" font-size="11.2" font-weight="700" fill="#2c3338">Interactive Web Atlas</text>
      <text x="594" y="67" font-size="9.8" fill="#3a4248">112-yr plumes (4 horizons)</text>
      <text x="594" y="81" font-size="9.8" fill="#3a4248">3-depth flow streamlines</text>
      <text x="594" y="95" font-size="9.8" fill="#3a4248">1/5/15-yr capture zones</text>
      <text x="594" y="111" font-size="9.5" font-weight="600" fill="#2f5238">Documented vs. inferred toggle</text>
      <text x="594" y="126" font-size="9.2" fill="#636b73">Open code &amp; data (MIT)</text>

      <!-- Industry Software Equivalents Row -->
      <rect x="14" y="152" width="166" height="58" rx="3" fill="#edf2f5" stroke="#c3d3de" />
      <text x="24" y="168" font-size="9.5" font-weight="700" fill="#2c5d7c">STANDARD EQUIVALENT</text>
      <text x="24" y="183" font-size="10" font-weight="600" fill="#232b32">USGS MODFLOW 6 (GWF)</text>
      <text x="24" y="197" font-size="9.2" fill="#525b63">Unconfined Newton + STO</text>

      <rect x="204" y="152" width="166" height="58" rx="3" fill="#eef3ef" stroke="#c5d6c9" />
      <text x="214" y="168" font-size="9.5" font-weight="700" fill="#3e6147">STANDARD EQUIVALENT</text>
      <text x="214" y="183" font-size="10" font-weight="600" fill="#232b32">PEST++ / Pilot Points</text>
      <text x="214" y="197" font-size="9.2" fill="#525b63">Tikhonov-regularized K</text>

      <rect x="394" y="152" width="166" height="58" rx="3" fill="#f6eeec" stroke="#dfc4be" />
      <text x="404" y="168" font-size="9.5" font-weight="700" fill="#8f3222">STANDARD EQUIVALENT</text>
      <text x="404" y="183" font-size="9.3" font-weight="600" fill="#232b32">MT3D-USGS / RW3D / MODPATH</text>
      <text x="404" y="197" font-size="9.2" fill="#525b63">Advection · Dispersion · LGR</text>

      <rect x="584" y="152" width="162" height="58" rx="3" fill="#f0efe9" stroke="#d4d0c5" />
      <text x="594" y="168" font-size="9.5" font-weight="700" fill="#4f5860">STANDARD EQUIVALENT</text>
      <text x="594" y="183" font-size="10" font-weight="600" fill="#232b32">GMS / Visual MODFLOW View</text>
      <text x="594" y="197" font-size="9.2" fill="#525b63">Static browser GIS layers</text>
    </svg>
  `;
}

const GLOSSARY_GROUPS = [
  {
    title: "Hydrogeology, Flow & Transport Terms",
    items: [
      {
        term: "Hydraulic head (h)",
        def: "Total groundwater energy elevation (feet or meters above NAVD88 sea level) measured as the water level inside a piezometer or static well. Groundwater always flows from higher hydraulic head toward lower hydraulic head.",
      },
      {
        term: "Hydraulic gradient (i = −∇h)",
        def: "The slope of the water table or potentiometric surface: head drop divided by distance (dimensionless, e.g., 0.0069 ≈ 36.5 ft/mi at Jackson Hole Airport). Vertical gradient (i_v = −Δh/Δz) drives water downward beneath losing rivers or upward toward gaining creeks and pumping wells.",
      },
      {
        term: "Darcy flux (q) vs. Seepage velocity (v)",
        def: "Darcy flux (q = −K·i) is bulk volumetric flow per unit cross-sectional area of aquifer (gravel plus pores). Actual groundwater pore speed — called average linear or seepage velocity (v = q / n_e) — is faster because water only moves through open pore spaces (n_e).",
      },
      {
        term: "Hydraulic conductivity (K_h, K_v) & Anisotropy",
        def: "How easily water moves through sediment or rock (m/d or ft/d). Horizontal conductivity (K_h) is modeled 9× larger than vertical conductivity (K_v) because layered gravel and silt beds transmit water much more easily sideways than straight down.",
      },
      {
        term: "Effective porosity (n_e) & Specific yield (S_y)",
        def: "n_e is the fraction of interconnected pore space that carries moving groundwater (0.28–0.30 in coarse outwash; 0.03–0.06 in fractured bedrock). S_y is the volume of water drained per unit decline in an unconfined water table.",
      },
      {
        term: "Advection & Mechanical Dispersion (α_L, α_T)",
        def: "Advection moves dissolved chemicals along the average flow vector. Dispersion spreads a plume lengthwise (α_L), sideways (α_TH), and vertically (α_TV) due to irregular gravel pathways; this model scales dispersivity with travel distance using Xu & Eckstein (1995).",
      },
      {
        term: "Retardation factor (R)",
        def: "Ratio of groundwater velocity to chemical travel speed (v_chemical = v / R). Conservative nitrate has R = 1.0 (moves at full water speed); PFAS (R = 1.4) and benzene (R = 1.6–2.0) sorb to sediment grains or organic carbon and move slower than water.",
      },
      {
        term: "Dual-domain / Immobile-storage tailing (IST)",
        def: "Physical process where dissolved contaminants diffuse out of fast gravel channels (mobile domain) into slow silt/sand pockets (immobile domain) and then bleed back out for years after a surface source is shut off. Parameterized by capacity ratio (β) and exchange rate (k_im).",
      },
      {
        term: "Losing vs. Gaining river reach",
        def: "A losing reach sits above the surrounding water table and leaks river water downward into the aquifer (Upper Snake, Gros Ventre fan). A gaining reach sits below the water table and receives groundwater discharge (Fish Creek, Lower Snake, Lower Flat Creek).",
      },
      {
        term: "Vadose (unsaturated) zone",
        def: "Partially air-filled soil and gravel between the ground surface and the water table. Water percolates roughly vertically through this zone before reaching groundwater, adding a multi-year lag for septic nitrate and filtering out short-lived bacteria.",
      },
      {
        term: "Wellhead capture zone (1-, 5-, 15-year)",
        def: "Upgradient land area from which groundwater is expected to reach a target well within 1, 5, or 15 years, traced by integrating backward along the modeled velocity field (−v_x, −v_y) with transverse spreading.",
      },
      {
        term: "LNAPL & Smear zone",
        def: "Light Non-Aqueous Phase Liquid — fuel (gasoline/diesel) lighter than water that floats near the water table. As seasonal water tables rise and fall, fuel smears across a thin zone (modeled as a 2.5 m mixing band) that slowly dissolves benzene into passing groundwater.",
      },
      {
        term: "RWPT (Random-Walk Particle Tracking) & Domenico model",
        def: "RWPT simulates 3D contaminant transport by moving millions of virtual solute packets via advection plus random dispersive steps (comparable to MODPATH/RW3D). The Domenico model is a classic 3D analytical steady-state equation used here for compact 5–10 m leaking-tank benzene plumes.",
      },
      {
        term: "MedAE, MAE, RMSE & Bias",
        def: "Calibration error metrics comparing modeled vs. observed well heads. MedAE (median absolute error) shows typical valley-floor error; MAE (mean absolute error) and RMSE (root-mean-square error) capture large foothill/outlier errors; negative bias means modeled water levels average below observed levels.",
      },
    ],
  },
  {
    title: "Wyoming & Federal Regulatory / Study Acronyms",
    items: [
      {
        term: "WSEO (Wyoming State Engineer's Office)",
        def: "State agency that permits groundwater wells and records drill dates, depths, static water levels, and lithology logs (5,847 Teton County wells mapped here with owner names stripped).",
      },
      {
        term: "WDEQ / SHWD",
        def: "Wyoming Department of Environmental Quality and its Solid & Hazardous Waste Division, which regulates underground fuel tanks, spills, landfills, and cleanups.",
      },
      {
        term: "LUST, UST & NFA",
        def: "Leaking Underground Storage Tank (confirmed fuel release), Underground Storage Tank (registered tank inventory, no confirmed leak), and No Further Action (regulatory closure after remediation or monitoring).",
      },
      {
        term: "Class V UIC & 5C2 geothermal wells",
        def: "EPA/WDEQ Underground Injection Control permits for shallow wastewater disposal (e.g., large septic/leachfields or treated effluent). Subtype 5C2 wells are clean closed/open geothermal heat-pump loops excluded from contaminant loading.",
      },
      {
        term: "VRP & UCA",
        def: "WDEQ Voluntary Remediation Program for supervised site cleanups, and Use Control Area (recorded institutional groundwater-use restriction).",
      },
      {
        term: "WYPDES, SWF & NOV",
        def: "Wyoming Pollutant Discharge Elimination System (surface-water outfall permits), Small Wastewater Facility permit (county/state commercial septic), and Notice of Violation (formal enforcement action).",
      },
      {
        term: "PWS, PWSID & MCL",
        def: "Public Water System, its EPA identification number (e.g., WY5600213 for Town of Jackson), and Maximum Contaminant Level (enforceable federal drinking-water limit: 10 mg/L Nitrate-N, 4 ppt PFOA/PFOS, 5 ppb Benzene).",
      },
      {
        term: "WQP & USGS NWIS",
        def: "Federal Water Quality Portal (645 Teton County monitoring stations) and USGS National Water Information System (stream gauges and 163 groundwater head observation sites).",
      },
      {
        term: "CSM, GWUDI, RTCR & GWR",
        def: "Conceptual Site Model (e.g., WDEQ Dec 2024 Hoback CSM); Groundwater Under the Direct Influence of surface water; EPA Revised Total Coliform Rule; and EPA Ground Water Rule.",
      },
      {
        term: "Local Districts & Sites (JAC, TCD, POWJH, TVWSD, APWSD, HJWSD, WSK, WGFD)",
        def: "Jackson Hole Airport (JAC), Teton Conservation District (TCD), Protect Our Water Jackson Hole (POWJH), Teton Village / Aspens / Hoback Junction Water & Sewer Districts (TVWSD, APWSD, HJWSD), West Snow King municipal well (WSK), and Wyoming Game & Fish Department (WGFD).",
      },
    ],
  },
];

export function renderHowItWorksPage(
  container,
  summary = null,
  { onOpenExplore = null, onOpenWikiSection = null } = {}
) {
  if (!container) return;
  ensureHowItWorksStyles();

  const inv = summary?.historical_invariants || {};
  const exp = summary?.export_stats || {};
  const hydro = summary?.hydrology_1915_1978 || {};
  const cp = summary?.calibration_parity || {};
  const wqp = summary?.wqp_validation || {};

  const totalVphMb = exp.tier2_total_raw_bytes
    ? fmtNum(exp.tier2_total_raw_bytes / 1_000_000, 1)
    : "3.3";
  const totalVphGzMb = exp.tier2_total_gzip_bytes
    ? fmtNum(exp.tier2_total_gzip_bytes / 1_000_000, 1)
    : "1.5";
  const tier1Kb = exp.tier1_raw_bytes
    ? fmtNum(exp.tier1_raw_bytes / 1000, 0)
    : "512";
  const seamMedM =
    hydro?.seam_1978q4_to_1979q1?.wet_l1_median_abs_diff_m != null
      ? fmtNum(hydro.seam_1978q4_to_1979q1.wet_l1_median_abs_diff_m, 2)
      : "0.13";
  const seamMeanM =
    hydro?.seam_1978q4_to_1979q1?.wet_l1_mean_abs_diff_m != null
      ? fmtNum(hydro.seam_1978q4_to_1979q1.wet_l1_mean_abs_diff_m, 2)
      : "0.26";
  const peakVram = inv.peak_vram_gib != null ? fmtNum(inv.peak_vram_gib, 2) : "3.80";

  // Live sub-model & WQP metrics with Dec 2026 fallbacks
  const hbNativeL1 = fmtNum(cp.hoback_junction_nitrate?.submodel_2026_hol_l1_excess_peak_mgL ?? 21.23, 2);
  const hbFusedL1 = fmtNum(cp.hoback_junction_nitrate?.valley_fused_2026_hol_l1_excess_peak_mgL ?? 22.01, 2);
  const hbWs = fmtNum(cp.hoback_junction_nitrate?.submodel_2026_hol_ws_excess_peak_mgL ?? 15.42, 2);
  const hbVerL1 = fmtNum(cp.hoback_junction_nitrate?.submodel_2026_ver_l1_excess_peak_mgL ?? 16.42, 2);
  const wqpNo3N = wqp.nitrate_n?.n_stations_active_grid ?? 43;
  const wqpNo3Rho = fmtNum(wqp.nitrate_n?.spearman_rho_holistic ?? 0.305, 3);
  const wqpNo3P = fmtNum(wqp.nitrate_n?.p_value_holistic ?? 0.0466, 4);
  const wqpNo3ModRange = wqp.nitrate_n?.mod_holistic_range
    ? `${fmtNum(wqp.nitrate_n.mod_holistic_range[0], 2)}–${fmtNum(wqp.nitrate_n.mod_holistic_range[1], 2)}`
    : "0.14–9.90";
  const wqpNh3N = wqp.ammonia?.n_stations_active_grid ?? 22;
  const wqpNh3Rho = fmtNum(wqp.ammonia?.spearman_rho_holistic ?? 0.254, 3);
  const wqpNh3P = fmtNum(wqp.ammonia?.p_value_holistic ?? 0.2544, 3);
  const wqpEcN = wqp.ecoli?.n_stations_active_grid ?? 15;
  const wqpEcRho = fmtNum(wqp.ecoli?.spearman_rho_holistic ?? 0.195, 3);
  const wqpEcP = fmtNum(wqp.ecoli?.p_value_holistic ?? 0.4858, 3);

  const glossaryHtml = GLOSSARY_GROUPS.map(
    (grp) => `
      <div class="hiw-glossary-group" data-glossary-group>
        <h4 class="hiw-glossary-group-title">${esc(grp.title)}</h4>
        <div class="hiw-glossary-grid">
          ${grp.items
            .map(
              (item) => `
              <div class="hiw-glossary-item" data-glossary-item="${esc((item.term + " " + item.def).toLowerCase())}">
                <div class="hiw-glossary-term">${esc(item.term)}</div>
                <p class="hiw-glossary-def">${esc(item.def)}</p>
              </div>`
            )
            .join("")}
        </div>
      </div>`
  ).join("");

  container.innerHTML = `
    <div class="doc-page hiw-page">
      <header class="doc-header">
        <p class="doc-kicker">MODEL EXPLAINER · LAYPERSON GUIDE &amp; HYDROGEOLOGY TECHNICAL REFERENCE</p>
        <h1 class="doc-title">How the Groundwater Model Works</h1>
        <p class="doc-subtitle">
          A two-part guide to the Teton County Water Explorer. <strong>Part I</strong> explains how underground water
          and contaminant plumes move through Jackson Hole in plain English. <strong>Part II</strong> documents the
          flow vectors, hydraulic gradients, transport mechanisms, full calibration residuals (including tail errors and
          known weaknesses), why site-scale field measurements can differ from regional model outputs, and a searchable
          glossary of hydrogeologic and regulatory terms.
        </p>

        <div class="hiw-jump-bar" role="navigation" aria-label="Page sections">
          <div class="hiw-jump-tabs">
            <button type="button" class="hiw-jump-btn is-primary" data-hiw-scroll="hiw-layperson">
              Part I · Plain English
            </button>
            <button type="button" class="hiw-jump-btn" data-hiw-scroll="hiw-flow-vectors">
              Flow Vectors &amp; Gradients
            </button>
            <button type="button" class="hiw-jump-btn" data-hiw-scroll="hiw-transport">
              Transport Mechanisms
            </button>
            <button type="button" class="hiw-jump-btn" data-hiw-scroll="hiw-calibration">
              Calibration &amp; Empirical Gaps
            </button>
            <button type="button" class="hiw-jump-btn" data-hiw-scroll="hiw-glossary">
              Glossary
            </button>
          </div>
          <div class="hiw-jump-tabs">
            <button type="button" class="btn-action btn-action-sm" data-hiw-explore="all">
              Open 112-Year Explorer →
            </button>
            <button type="button" class="btn-link" data-hiw-wiki="methodology">
              Data Audit &amp; Parity
            </button>
            <button type="button" class="btn-link" data-hiw-wiki="records">
              Public Records
            </button>
          </div>
        </div>
      </header>

      <!-- =================================================================
           PART I — PLAIN-ENGLISH GUIDE
           ================================================================= -->
      <div id="hiw-layperson" class="hiw-part-banner">
        <p class="hiw-part-kicker">Part I · For Residents, Decision-Makers &amp; Journalists</p>
        <h2 class="hiw-part-title">How Underground Water Moves in Jackson Hole (Plain English)</h2>
        <p class="hiw-part-sub">
          You don&rsquo;t need a geology degree to read these maps. At its core, the model does the same two things
          you would do if you dropped food coloring into a slow-moving stream: first map the current, then watch where the dye goes.
        </p>
      </div>

      <section class="doc-section">
        <h3 class="doc-section-title">1. Two Steps: Map the Current First, Then Drop Virtual Dye</h3>
        <div class="hiw-two-col">
          <div class="hiw-card is-accent-river">
            <p class="hiw-card-kicker">Step 1 · Groundwater Flow</p>
            <h4>Which way and how fast does the water move?</h4>
            <p>
              Beneath the pastures, rivers, and roads of Jackson Hole sits a deep trough of glacial cobbles, gravel, and sand
              soaked with water like a giant sponge. Water enters from snowmelt, mountain streams, irrigation ditches, and
              riverbanks, then flows steadily downhill from north to south toward Wilson, South Park, and Hoback. We calculate
              that 3D underground current for every season from <strong>1915 to 2036</strong> using real USGS Snake River gauge records.
            </p>
          </div>
          <div class="hiw-card is-accent-terra">
            <p class="hiw-card-kicker">Step 2 · Contaminant Tracking</p>
            <h4>Where do pollutants ride inside that current?</h4>
            <p>
              Once we know the underground speed and direction at every depth, we release millions of tiny virtual
              &ldquo;droplets&rdquo; wherever pollution enters the ground&mdash;airport firefighting foam, septic drainfields,
              wastewater lagoons, leaking fuel tanks, fertilized turf, or sewage spills. Each chemical obeys its own real-world
              behavior: some break down in weeks (<em>E. coli</em>), some slowly biodegrade (benzene), and some persist for
              decades (nitrate and PFAS).
            </p>
          </div>
        </div>

        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 1 — Jackson Hole as a 6-Layer Sand-and-Gravel Basin</p>
          <div class="hiw-svg-wrap">${svgValleyBasinDiagram()}</div>
          <figcaption class="hiw-figcaption">
            The valley aquifer is divided into <strong>6 stacked underground layers</strong>. Most streams interact with
            Layer 1 (shallow gravel), while most private drinking-water wells pull from Layers 2–3 (about 55 to 160 ft deep).
            Solid rock barriers like <strong>West Gros Ventre Butte</strong> force underground water to split and detour around them.
          </figcaption>
        </figure>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">2. Why Doesn&rsquo;t the Snake River Just Wash Plumes Downstream?</h3>
        <p class="doc-prose">
          One of the most surprising facts about Jackson Hole groundwater is that a plume starting on one side of a river
          (like PFAS from the Jackson Hole Airport) can travel <em>underneath</em> the Snake River and still appear in wells
          miles downstream. That happens because the Snake River behaves differently in different stretches of the valley:
        </p>
        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 2 — How a Plume Sinks Under a Losing River and Rises Toward Wells</p>
          <div class="hiw-svg-wrap">${svgRiverUnderflowDiagram()}</div>
          <figcaption class="hiw-figcaption">
            In <strong>losing reaches</strong> (upper Snake and Gros Ventre), river water leaks downward into coarse gravel,
            forming a cleaner cushion on top that pushes deeper groundwater plumes 40–100 ft below the riverbed. Farther south
            in <strong>gaining reaches</strong> (near Wilson, Fish Creek, and South Park), shallower bedrock and pumping wells
            pull that deeper water back upward toward domestic well screens and spring creeks.
          </figcaption>
        </figure>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">3. Six Contaminants, One Unified Map</h3>
        <p class="doc-prose">
          In the <button type="button" class="btn-link" data-hiw-explore="all">Explorer</button>, you can turn any combination
          of these six substances on or off and scrub across 112 years of history. Each substance travels at a different speed
          and persists for a different length of time:
        </p>
        <div class="hiw-species-grid">
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#9a3e2a"></span>
              <span class="hiw-species-name">Nitrate (NO₃-N)</span>
            </div>
            <div class="hiw-species-meta">Lasts decades · EPA limit 10 mg/L</div>
            <p class="hiw-species-body">
              Comes from septic tanks, wastewater injection/lagoons, livestock, and lawn/golf fertilizer. Moves freely with water
              and accumulates across multiple decades of valley growth.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#2c5d7c"></span>
              <span class="hiw-species-name">PFAS (PFOA/PFOS)</span>
            </div>
            <div class="hiw-species-meta">&ldquo;Forever chemicals&rdquo; · EPA limit 4 ppt</div>
            <p class="hiw-species-body">
              Entered the ground from airport firefighting foam (1979–Oct 2023) plus smaller commercial/septic traces. Does not
              break down naturally; slightly slowed by gravel grains and slowly bleeds out of fine silt pockets.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#9e6b24"></span>
              <span class="hiw-species-name">Ammonia (NH₃-N)</span>
            </div>
            <div class="hiw-species-meta">Short-lived · WY Class I 0.5 mg/L</div>
            <p class="hiw-species-body">
              Seepage from clay- and geosynthetic-lined sewage lagoons with unverified liner integrity (and Jackson&rsquo;s pre-1978 Flat Creek outfall). Rapidly converts to nitrate
              when oxygen is present, so it stays tightly concentrated near the source.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#8c2d52"></span>
              <span class="hiw-species-name">Benzene / Fuel Tanks</span>
            </div>
            <div class="hiw-species-meta">Site-scale (70–470 ft) · EPA limit 5 ppb</div>
            <p class="hiw-species-body">
              Leaks from underground fuel tanks (gas stations, maintenance yards). Naturally broken down by microbes in
              oxygen-rich gravel (half-life ~7–12 days; 32–40 days inside oxygen-depleted fuel cores), keeping active plumes
              localized unless construction dewatering pulls water toward an excavation.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#4a6b53"></span>
              <span class="hiw-species-name">Pesticides / Turf</span>
            </div>
            <div class="hiw-species-meta">Seasonal–multi-year · Screening 1 ppb</div>
            <p class="hiw-species-body">
              Strictly zero before 1946; reflects post-WWII 2,4-D/DDT applications (dropping after the 1972 DDT ban), golf
              courses from their exact opening years (1964–2009), and documented remediation sites.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#1f7a6e"></span>
              <span class="hiw-species-name">E. coli Bacteria</span>
            </div>
            <div class="hiw-species-meta">Days–weeks · 0 CFU drinking water</div>
            <p class="hiw-species-body">
              Dies off rapidly in soil and cold water (half-life ~2 weeks), so it only threatens wells where the water table
              is very shallow (&lt;15 ft) or near acute summer spills and wellhead pathways.
            </p>
          </div>
        </div>

        <div class="hiw-two-col" style="margin-top:12px;">
          <div class="hiw-card is-accent-river">
            <p class="hiw-card-kicker">Valley-Scale Persistent Plumes</p>
            <h4>PFAS &amp; Nitrate (Miles across the valley)</h4>
            <p class="doc-prose" style="margin:0;">
              <strong>PFAS</strong> (&ldquo;forever chemicals&rdquo;) and <strong>Nitrate</strong> do not rapidly biodegrade in oxic
              alluvial gravel, so their plumes accumulate over decades and travel miles downgradient on the 50–100 m
              regional transport grids.
            </p>
          </div>
          <div class="hiw-card is-accent-moss">
            <p class="hiw-card-kicker">Site-Scale Biodegradable Plumes</p>
            <h4>Benzene / Fuel Tanks (70–470 ft) &amp; E. coli Die-Off</h4>
            <p class="doc-prose" style="margin:0;">
              <strong>Benzene</strong> breaks down rapidly in oxygenated gravel (half-life 7–12 days; 32–40 days in oxygen-depleted fuel cores)
              and <strong>E. coli</strong> dies off in weeks (half-life ~14 days). Active 2026 leaking-tank benzene plumes stay tightly
              localized within <strong>67–468 ft (20.5–142.8 m)</strong> of confirmed releases (2.68 acres valley-wide &gt;5 ppb)
              and are resolved at <strong>5–10 m site scale</strong> rather than smeared across 100 m regional blocks.
            </p>
          </div>
        </div>

        <div class="hiw-note-box">
          <strong>Reading Solid vs. Stippled Shading on the Map:</strong> every plume is a model estimate, not a measurement.
          <span style="margin-left:6px;"><span class="hiw-swatch-demo hiw-swatch-solid"></span><strong>Solid fill (documented sources)</strong></span>
          means the modeled plume starts at a source taken from a public record (WYDEQ, EPA, USGS, WSEO, Teton County).
          <span style="margin-left:8px;"><span class="hiw-swatch-demo hiw-swatch-stipple"></span><strong>Hatched stipple (inferred sources)</strong></span>
          means the source itself is inferred from Census population, septic density, or land use where no public record exists.
          Use the <strong>Documented Only</strong> toggle in the Explorer anytime to hide plumes from inferred sources.
        </div>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">4. 112 Years of History &amp; Honest Guardrails</h3>
        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 3 — Four Historical Confidence Eras (1915–2036)</p>
          <div class="hiw-svg-wrap">${svgTimelineErasDiagram()}</div>
          <figcaption class="hiw-figcaption">
            Historical years use real USGS Snake River gauge records back to 1915, historical Teton County Census counts,
            and documented infrastructure dates (such as the 1959–1964 USACE levees and 1978 South Park WWTP switchover).
            Confidence is highest in <strong>1996–2026</strong>, where agency sampling directly anchors the model.
          </figcaption>
        </figure>

        <div class="hiw-two-col">
          <div class="hiw-card is-accent-moss">
            <p class="hiw-card-kicker">What This Model Is Built For</p>
            <h4>Regional patterns &amp; testing priorities</h4>
            <ul>
              <li>Understanding which direction groundwater flows beneath your neighborhood and at what depth.</li>
              <li>Seeing which communities sit downgradient of septic clusters, UIC injection wells, LUSTs, or airport foam.</li>
              <li>Comparing 10-year outcomes (2036 Baseline vs. Mitigated sewer/treatment upgrades).</li>
              <li>Identifying public records to request from WYDEQ, EPA, or Teton County.</li>
            </ul>
          </div>
          <div class="hiw-card is-accent-amber">
            <p class="hiw-card-kicker">What This Model Cannot Replace</p>
            <h4>Your own well test, mountain-edge canyons &amp; site engineering</h4>
            <ul>
              <li><strong>Individual tap safety:</strong> Two wells 200 ft apart can tap different gravel lenses or depths. Always test your own well through a certified lab.</li>
              <li><strong>Mountain flanks &amp; map edges:</strong> 3D terrain-derived canyon drains now route side-canyon groundwater downhill into local creeks (reducing edge valley-crossings 21&times;), but almost all real wells sit on the valley floor, so steep bedrock ridges remain far fuzzier than valley-floor neighborhoods.</li>
              <li><strong>Site remediation design:</strong> The valley grid uses 100 m (~328 ft) blocks (10–50 m in focus studies)&mdash;too coarse for designing an excavation trench or septic setback.</li>
              <li><strong>Legal attribution:</strong> Screening proxies highlight where monitoring is needed; they are not proof of regulatory violation.</li>
            </ul>
          </div>
        </div>

        <div class="hiw-two-col" style="margin-top:12px;">
          <div class="hiw-card is-accent-river">
            <p class="hiw-card-kicker">Plain-English Calibration</p>
            <h4>How we tune the underground &ldquo;sponge&rdquo;</h4>
            <p class="doc-prose" style="margin:0;">
              Because we cannot see underground, we adjust rock and gravel permeability in two steps: first setting broad
              zones (river cobbles, silt, clay, bedrock) and riverbed leakiness, then gently nudging local 3D blocks on a GPU
              until the model matches <strong>~3,600 real wells</strong> (USGS + WSEO), the <strong>~38 ft/day</strong>
              groundwater speed measured at the Airport, and real <strong>USGS river gains &amp; losses</strong> on Fish Creek,
              Flat Creek, the Gros Ventre, and the Snake&mdash;while keeping bedrock buttes locked solid.
            </p>
          </div>
          <div class="hiw-card is-accent-moss">
            <p class="hiw-card-kicker">Keeping It Honest</p>
            <h4>Blindfolded holdout testing</h4>
            <p class="doc-prose" style="margin:0;">
              Before tuning starts, we lock away <strong>25% of the valley in 4 km &times; 4 km blindfold squares</strong> so
              the model never sees any wells inside them, then grade it strictly on those hidden areas (<strong>4.1 ft</strong>
              median error on unseen USGS wells; <strong>6.4 ft</strong> median / <strong>28.5 ft</strong> RMSE on 644 unseen WSEO
              wells). We also score it against <strong>433 unseen springs</strong>, historical <strong>USGS Airport medians</strong>
              (<strong>2.0 ft</strong> median error), and independent water-quality tests.
            </p>
          </div>
        </div>
      </section>

      <!-- =================================================================
           PART II — TECHNICAL REFERENCE FOR HYDROGEOLOGISTS & CONSULTANTS
           ================================================================= -->
      <div id="hiw-technical" class="hiw-part-banner is-tech">
        <p class="hiw-part-kicker">Part II · Technical Reference for Hydrogeologists &amp; Environmental Consultants</p>
        <h2 class="hiw-part-title">Flow Vectors, Gradients, Transport Mechanisms, Calibration &amp; Field Limits</h2>
        <p class="hiw-part-sub">
          Written in standard hydrogeology terms for practitioners familiar with <strong>MODFLOW 6</strong>,
          <strong>MT3D-USGS / MODPATH</strong>, <strong>PEST++</strong>, and <strong>GMS / FEFLOW</strong>.
          Every parameter, residual, and caveat below comes directly from the open Python modeling scripts and calibration
          files in this repository&mdash;including tail errors, non-significant correlations, and places where site-scale
          empirical data should override this regional model.
        </p>
      </div>

      <!-- SECTION 5: FLOW VECTORS & HYDRAULIC GRADIENTS -->
      <section id="hiw-flow-vectors" class="doc-section">
        <h3 class="doc-section-title">5. Flow Vectors, Hydraulic Gradients &amp; Velocity Fields</h3>
        <div class="hiw-kpi-strip num">
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">0.30 ft/d</div>
            <div class="hiw-kpi-lbl">Domain Median Velocity</div>
            <div class="hiw-kpi-sub">p25 0.07 (bedrock) · p75 4.4 · p95 25.6 ft/d</div>
          </div>
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">0.0068</div>
            <div class="hiw-kpi-lbl">JAC Airport Gradient</div>
            <div class="hiw-kpi-sub">~35.7 ft/mi · 37.6 ft/d @ 224.8&deg;</div>
          </div>
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">4.66 ft</div>
            <div class="hiw-kpi-lbl">All-USGS MedAE (n=163)</div>
            <div class="hiw-kpi-sub">Sealed 4 km: 4.09 MedAE · 11.7 RMSE (all: 12.6)</div>
          </div>
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">0.00%</div>
            <div class="hiw-kpi-lbl">SS Water-Budget Error</div>
            <div class="hiw-kpi-sub">233 SPs + 92,417 DEM canyon drains</div>
          </div>
        </div>

        <p class="doc-prose">
          The animated streamlines, hover speed readouts, and wellhead capture zones in the Explorer are all derived from
          one underlying 3D groundwater flow solution (6 layers, 100 m horizontal grid, unconfined/convertible finite-volume
          formulation equivalent to <strong>USGS MODFLOW 6</strong>). For every active cell and quarterly season, the flow
          solver computes hydraulic head <em>h</em> (feet/meters above NAVD88 sea level), then derives three quantities:
        </p>

        <div class="hiw-eq-block">
          <span class="hiw-eq-label">From Hydraulic Head to Map Flow Vectors (3D Darcy&rsquo;s Law &rarr; Seepage Velocity)</span>
          1. <strong>Hydraulic Gradient:</strong>&nbsp; i = &minus;&nabla;h &nbsp;(horizontal i<sub>h</sub> = &minus;&Delta;h/&Delta;L;&nbsp; vertical i<sub>v</sub> = &minus;&Delta;h/&Delta;z)<br>
          2. <strong>Specific Discharge (Darcy Flux):</strong>&nbsp; q<sub>x</sub> = &minus;K<sub>h</sub> (&part;h/&part;x), &nbsp; q<sub>y</sub> = &minus;K<sub>h</sub> (&part;h/&part;y), &nbsp; q<sub>z</sub> = &minus;K<sub>v</sub> (&part;h/&part;z)<br>
          3. <strong>Average Linear (Seepage) Velocity:</strong>&nbsp; v = q / n<sub>e</sub> &nbsp;(actual pore-water speed plotted on the map)<br>
          &bull; Governing 3D flow balance: &nabla;&middot;[K(x)&middot;s(h)&middot;&nabla;h] + q<sub>RIV</sub>(h) + q<sub>GHB</sub>(h) + q<sub>RCH</sub> + q<sub>WEL</sub> = [S<sub>y</sub>&middot;&part;s/&part;h + S<sub>s</sub>&middot;b&middot;s(h)]&middot;(&part;h/&part;t), with horizontal-to-vertical anisotropy K<sub>h</sub>/K<sub>v</sub> = 9.0.
        </div>

        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 4 — Hydraulic Gradient, Darcy Flux vs. Seepage Velocity &amp; 3D Depth Shear</p>
          <div class="hiw-svg-wrap">${svgFlowVectorsGradientsDiagram()}</div>
          <figcaption class="hiw-figcaption">
            <strong>Why seepage velocity exceeds Darcy flux:</strong> Water only moves through open pore space (effective
            porosity <em>n<sub>e</sub></em> = 0.24–0.30 in gravel, 0.03–0.06 in fractured bedrock), so actual travel speed
            <em>v = q / n<sub>e</sub></em> is 3.3&times; to 16&times; faster than bulk Darcy flux. Vertical head gradients
            (<em>i<sub>v</sub></em>) push shallow plumes downward beneath losing rivers and lift them upward toward gaining
            creeks and pumping wells.
          </figcaption>
        </figure>

        <h4 style="margin:16px 0 8px 0;font-size:13.5px;color:var(--ink);">How the App&rsquo;s Three Velocity Products Differ</h4>
        <p class="doc-prose">
          Consultants inspecting the Explorer should note that three related velocity representations are used across
          different views, and two explicit display/stability heuristics apply to the interactive map overlays:
        </p>
        <div class="hiw-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Velocity Product</th>
                <th>Where Used</th>
                <th>How Vectors Are Computed</th>
                <th>Important Simplifications / Heuristics</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>1. Full 3D Transient Face Fluxes</strong><br><span class="micro-note">6 layers &times; 100 m &times; 488 quarters</span></td>
                <td>112-year contaminant plume modeling &amp; 5 fine-grid sub-models</td>
                <td>Exact 3D finite-volume cell-face Darcy fluxes (<em>q<sub>x</sub>, q<sub>y</sub>, q<sub>z</sub></em>) divided by zone <em>n<sub>e</sub></em>, trilinearly interpolated in 3D at every time step.</td>
                <td>Quarterly (91.25-day) stress periods damp short May–June snowmelt stage spikes (~7&times; smaller swing than instantaneous peak-to-trough).</td>
              </tr>
              <tr>
                <td><strong>2. 3-Depth Interactive Streamlines</strong><br><span class="micro-note">25 ft / 95 ft / 320 ft below ground</span></td>
                <td>&ldquo;3D Flow&rdquo; animated streamlines &amp; depth-selectable capture zones</td>
                <td>2026 annual-mean 3D pore velocities extracted at 25 ft (shallow L1), 95 ft (well zone L2), and 320 ft (deep L3–L5) below land surface.</td>
                <td>Annual mean (not seasonal); cells where the water table sits deeper than 25 ft are masked dry on the shallow slice.</td>
              </tr>
              <tr>
                <td><strong>3. 2D Transmissivity-Weighted Field</strong><br><span class="micro-note">Capture zones &amp; spill lab</span></td>
                <td>2D flow readout, Point-Source Lab, and fallback capture-zone tracking</td>
                <td>Transmissivity-weighted average of Layers 1–3 pore velocity (falling back to Layers 4–6 where shallow terraces are dry).</td>
                <td><strong>Explicit display cap &amp; tributary/canyon drains:</strong> Speeds above <code>65 ft/d</code> are softly capped toward <code>85 ft/d</code>; active gaining DEM canyon drains (3,553 cells) plus gaining NHD Layer 6 tributary cells (874 cells; 4,427 Code 9 cells total) terminate side-canyon and tributary tracks at local mountain creeks rather than letting them cross valleys.</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h4 style="margin:16px 0 8px 0;font-size:13.5px;color:var(--ink);">Stream-Aquifer Exchange Budget &amp; Backward Capture-Zone Tracking</h4>
        <div class="hiw-two-col">
          <div class="hiw-card">
            <p class="hiw-card-kicker">Modeled Steady-State River &amp; Tributary Exchange (M8a PRISM + EVT Budget)</p>
            <h4>Losing (+) vs. Gaining (&minus;) Reaches (9 Stream Groups, 4,368 RIV Cells + 75.0 cfs EVT)</h4>
            <div class="hiw-table-wrap" style="margin:6px 0 4px 0;">
              <table class="data-table num" style="font-size:11.8px;">
                <thead>
                  <tr><th>River / Creek Reach</th><th>Net Flux (cfs)</th><th>Dominant Regime</th></tr>
                </thead>
                <tbody>
                  <tr><td>Gros Ventre River</td><td>+131.4 cfs</td><td>Losing (recharges Kelly fan)</td></tr>
                  <tr><td>Mountain Tributaries (14 NHD L6 creeks)</td><td>+88.0 cfs</td><td>Net losing (alluvial-fan recharge)</td></tr>
                  <tr><td>Upper Snake (Moose–Wilson)</td><td>+41.6 cfs</td><td>Losing (river &rarr; gravel)</td></tr>
                  <tr><td>Upper Flat Creek (Elk Refuge fan)</td><td>+8.9 cfs</td><td>Losing (perched fan above springs)</td></tr>
                  <tr><td>Lower Snake (Wilson–Hoback)</td><td>&minus;241.1 cfs</td><td>Strongly gaining</td></tr>
                  <tr><td>Fish Creek (West Bank)</td><td>&minus;72.8 cfs</td><td>Gaining (USGS-bounded)</td></tr>
                  <tr><td>Lower Flat Creek (Refuge–Jackson–SP)</td><td>&minus;53.0 cfs</td><td>Gaining (spring head &rarr; SP)</td></tr>
                  <tr><td>Spring Creek &amp; Refuge Nowlin Creek</td><td>&minus;20.1 cfs</td><td>Gaining (valley spring creeks)</td></tr>
                  <tr><td>Hoback River</td><td>&minus;5.5 cfs</td><td>Gaining</td></tr>
                  <tr><td>Differentiable Riparian EVT + DEM Drains</td><td>&minus;75.0 / &minus;28.6 cfs</td><td>Shallow wetland ET &amp; canyon drains</td></tr>
                </tbody>
              </table>
            </div>
            <p class="micro-note">Positive = river water infiltrating into aquifer; negative = groundwater discharging into stream or riparian ET (PRISM 800 m recharge +171.7 cfs; GHB inflow +59.8 cfs; 0.00% steady-state mass balance error). Individual river cells can locally differ from reach totals depending on riverbed elevation vs. adjacent water table.</p>
          </div>
          <div class="hiw-card">
            <p class="hiw-card-kicker">Upgradient Capture-Zone Engine</p>
            <h4>How 1-, 5- &amp; 15-Year Capture Zones Are Traced</h4>
            <ul>
              <li><strong>Backward particle tracking:</strong> Releases a fan of virtual particles around the clicked well and steps backward in time along <code>(&minus;v<sub>x</sub>, &minus;v<sub>y</sub>)</code> using 2nd-order Runge-Kutta integration plus transverse lateral dispersion.</li>
              <li><strong>Depth presets:</strong> Uses the 25 ft, 95 ft, or 320 ft velocity slice so shallow vs. deep wells reflect depth-dependent direction and speed differences.</li>
              <li><strong>What it omits:</strong> Uses the 2026 annual-mean horizontal field without adding a custom local pumping cone of depression (so high-capacity municipal wells or construction dewatering pull a wider capture envelope than the ambient regional trace).</li>
            </ul>
          </div>
        </div>
      </section>

      <!-- SECTION 6: GRID, HYDRAULIC ZONES & BOUNDARIES -->
      <section id="hiw-grid-zones" class="doc-section">
        <h3 class="doc-section-title">6. 3D Grid Discretization, 9 Hydraulic Zones &amp; Boundary Conditions</h3>
        <p class="doc-prose">
          The regional flow grid covers the Jackson Hole alluvial basin and surrounding foothill recharge flanks from
          Moose to Hoback Junction in <strong>NAD83 / UTM Zone 12N (EPSG:26912)</strong>: <code>6 layers &times; 490 rows &times; 355 columns</code>
          at <strong>100 m &times; 100 m</strong> horizontal spacing (35.5 km &times; 49.0 km), with <strong>128,147 active cells per layer</strong>
          (<strong>768,882 active 3D cells</strong>) spanning elevations from <strong>1,768 m to 2,760 m</strong> (5,800–9,056 ft).
        </p>

        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Layer</th>
                <th>Hydrogeologic Role</th>
                <th>Median Thickness</th>
                <th>Range (Min–Max)</th>
                <th>Active Cells</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>L1</strong></td>
                <td>Shallow water-table alluvium, river-aquifer exchange (RIV), shallow wells &amp; vadose interface</td>
                <td>28.0 m (91.9 ft)</td>
                <td>18.0 – 59.2 m</td>
                <td>128,147</td>
              </tr>
              <tr>
                <td><strong>L2</strong></td>
                <td>Upper-middle drinking-water gravel (primary WSEO domestic &amp; JAC monitoring well screens)</td>
                <td>15.0 m (49.2 ft)</td>
                <td>15.0 m uniform</td>
                <td>128,147</td>
              </tr>
              <tr>
                <td><strong>L3</strong></td>
                <td>Lower drinking-water gravel &amp; municipal production screen horizon</td>
                <td>20.0 m (65.6 ft)</td>
                <td>20.0 m uniform</td>
                <td>128,147</td>
              </tr>
              <tr>
                <td><strong>L4</strong></td>
                <td>Intermediate glacial outwash / deep underflow beneath river channels</td>
                <td>35.0 m (114.8 ft)</td>
                <td>35.0 m uniform</td>
                <td>128,147</td>
              </tr>
              <tr>
                <td><strong>L5</strong></td>
                <td>Deep alluvial trough fill (thickens in central Snake River graben)</td>
                <td>45.0 m (147.6 ft)</td>
                <td>45.0 – 144.8 m</td>
                <td>128,147</td>
              </tr>
              <tr>
                <td><strong>L6</strong></td>
                <td>Basal cobble / fractured bedrock floor transition</td>
                <td>80.0 m (262.5 ft)</td>
                <td>80.0 m uniform</td>
                <td>128,147</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h4 style="margin:16px 0 8px 0;font-size:13.5px;color:var(--ink);">9-Zone Hydraulic Property Prior (Before Spatial-K Calibration)</h4>
        <p class="doc-prose">
          Mapped directly from WSGS 1:24k/1:100k surficial and 1:500k bedrock geology plus published USGS studies
          (Wright 2013; Nelson 1992). All zones use a vertical anisotropy ratio of <strong>K<sub>h</sub> / K<sub>v</sub> = 9.0</strong>.
          During Stage 2 calibration, cell-by-cell conductivity is smoothly adjusted around these priors (bounded within
          &plusmn;1.14 in natural log space, i.e., ~0.32&times; to 3.1&times;), except Zone 9 bedrock buttes which stay strictly locked.
        </p>

        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Zone</th>
                <th>Hydrogeologic Unit (WSGS Mapping)</th>
                <th>Prior K<sub>h</sub> (m/d)</th>
                <th>Prior K<sub>h</sub> (ft/d)</th>
                <th>Porosity n<sub>e</sub></th>
                <th>Specific Yield S<sub>y</sub></th>
                <th>Vadose v<sub>vad</sub> (m/d)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>1</strong></td>
                <td>Coarse Snake River Alluvium / Outwash (<em>Qal, Qag, Qa, Qao</em>)</td>
                <td>300</td>
                <td>984</td>
                <td>0.28</td>
                <td>0.26</td>
                <td>0.80</td>
              </tr>
              <tr>
                <td><strong>2</strong></td>
                <td>Floodplain / Overbank Alluvium (<em>Qfp, Qal2, Qac</em>)</td>
                <td>240</td>
                <td>787</td>
                <td>0.26</td>
                <td>0.24</td>
                <td>0.80</td>
              </tr>
              <tr>
                <td><strong>3</strong></td>
                <td>Alluvial Fan &amp; Terrace Gravel (<em>Qtg, Qf, Qaf</em>)</td>
                <td>105</td>
                <td>344</td>
                <td>0.24</td>
                <td>0.22</td>
                <td>0.80</td>
              </tr>
              <tr>
                <td><strong>4</strong></td>
                <td>Glacial Drift, Moraine &amp; Loess (<em>Qg, Qgm, Ql, Qgt</em>)</td>
                <td>65</td>
                <td>213</td>
                <td>0.18</td>
                <td>0.16</td>
                <td>0.30</td>
              </tr>
              <tr>
                <td><strong>5</strong></td>
                <td>Colluvium, Landslide &amp; Tertiary Basin Fill (<em>Qls, Qc, Tte, Tcd</em>)</td>
                <td>14</td>
                <td>46</td>
                <td>0.12</td>
                <td>0.10</td>
                <td>0.15</td>
              </tr>
              <tr>
                <td><strong>6</strong></td>
                <td>Fractured Sedimentary / Paleozoic Bedrock (<em>Mm, Dd, IPt, Pzs</em>)</td>
                <td>1.6</td>
                <td>5.2</td>
                <td>0.06</td>
                <td>0.03</td>
                <td>0.15</td>
              </tr>
              <tr>
                <td><strong>7</strong></td>
                <td>JAC Pinedale Glacial Outwash Terrace (Wright 2013; L1 &times;0.08, L3 till &times;0.012)</td>
                <td>780</td>
                <td>2,559</td>
                <td>0.30</td>
                <td>0.30</td>
                <td>1.00</td>
              </tr>
              <tr>
                <td><strong>8</strong></td>
                <td>West Bank / Fish Creek Alluvium (Nelson 1992)</td>
                <td>415</td>
                <td>1,362</td>
                <td>0.28</td>
                <td>0.26</td>
                <td>0.80</td>
              </tr>
              <tr>
                <td><strong>9</strong></td>
                <td>Bedrock Buttes (W/E GV Butte, Blacktail, Snow King; L2–L6, <em>locked</em>)</td>
                <td>0.30</td>
                <td>1.0</td>
                <td>0.03</td>
                <td>0.03</td>
                <td>0.15</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="hiw-note-box">
          <strong>Boundary Conditions &amp; 1915–2036 Hydrologic Forcing:</strong>
          <strong>Rivers (2,459 RIV cells)</strong> across 7 reaches use stage hydrographs anchored to USGS gauges
          (<code>13011000</code> Moran, <code>13022500</code> Alpine, <code>13013650</code> Moose, <code>13018750</code> Flat Ck,
          <code>13016450</code> Fish Ck, <code>13015000</code> Gros Ventre, <code>13019500</code> Hoback), with pre-1959
          conductance ramping smoothly across the 1959–1964 USACE levee construction and an explicit +0.83 m stage pulse for the
          1927 Q2 Kelly Flood. <strong>Valley inflow/outflow (136 GHB cells)</strong> specifies head-dependent flow at the northern
          (116 cells) and southern (20 cells) basin necks. <strong>Recharge (RCH)</strong> combines base precipitation
          (<code>0.00024 m/d</code>), a <code>0.60</code> orographic mountain-flank boost, and <code>0.0030 m/d</code> seasonal
          irrigation seepage (8,550 irrigated cells). <strong>Wells (WEL)</strong> include Town of Jackson municipal wells
          (incl. West Snow King at &minus;538 gpm), Elk Refuge wells, and Teton Village / Aspens Class V injection wells.
          For 1915–1978, tributary stages and recharge are reconstructed from unregulated intervening runoff
          <code>Q<sub>interv</sub> = max(Q<sub>Alpine</sub> &minus; Q<sub>Moran</sub>, 10 cfs)</code> (R<sup>2</sup> = 0.82–0.996)
          to prevent Jackson Lake Dam winter-release bias.
        </div>
      </section>

      <!-- SECTION 7: CONTAMINANT TRANSPORT MECHANISMS -->
      <section id="hiw-transport" class="doc-section">
        <h3 class="doc-section-title">7. Contaminant Transport Mechanisms</h3>
        <p class="doc-prose">
          Once the 3D velocity field is solved, contaminant transport is simulated with 3D <strong>Random-Walk Particle Tracking (RWPT)</strong>
          (conceptually equivalent to <strong>MODPATH + RW3D / MT3D-USGS</strong> without grid-based numerical dispersion), paired
          with a 5–10 m analytical <strong>3D Domenico</strong> model for compact fuel-tank benzene plumes. Every dissolved chemical
          is governed by six explicit physical and biogeochemical mechanisms:
        </p>

        <div class="hiw-eq-block">
          <span class="hiw-eq-label">3D Advection–Dispersion–Retardation–Decay &amp; Dual-Domain Tailing</span>
          X(t + &Delta;t) = X(t) + [ v(X)/R + &nabla;&middot;D(v)/R ]&Delta;t + &radic;(2 D(v) &Delta;t / R) &middot; &xi;, &nbsp;&nbsp; &xi; ~ N(0, I<sub>3</sub>)<br>
          &bull; <strong>Scale-dependent dispersivity (Xu &amp; Eckstein 1995):</strong> &alpha;<sub>L</sub> = 0.83 (log<sub>10</sub> L)<sup>2.414</sup> clamped to 2.5–22.0 m; transverse horizontal &alpha;<sub>TH</sub> = 0.12 &alpha;<sub>L</sub>; vertical &alpha;<sub>TV</sub> = 0.012 &alpha;<sub>L</sub>.<br>
          &bull; <strong>First-order decay / biodegradation:</strong> particle solute mass decays continuously via w(t + &Delta;t) = w(t)&middot;e<sup>&minus;&lambda;&Delta;t</sup> (with &lambda; = ln 2 / t<sub>1/2</sub>).
        </div>

        <div class="hiw-three-col">
          <div class="hiw-card is-accent-river">
            <p class="hiw-card-kicker">1. Advection &amp; Dispersion</p>
            <h4>Pore-water movement &amp; spreading</h4>
            <p>
              Particles ride the trilinearly interpolated 3D seepage velocity <code>v = q / n<sub>e</sub></code> and spread
              longitudinally, laterally, and vertically according to scale-dependent gravel dispersivity
              (<code>&alpha;<sub>L</sub> = 2.5–22 m</code>; <code>5.0 m</code> in 25 m Hoback shale) plus molecular diffusion.
            </p>
          </div>
          <div class="hiw-card is-accent-amber">
            <p class="hiw-card-kicker">2. Sorption &amp; Dual-Domain Tailing</p>
            <h4>Retardation (R) &amp; slow silt bleed-out</h4>
            <p>
              Sorption slows travel by <code>1/R</code> (nitrate 1.0, PFAS 1.4, benzene 1.6–2.0). For PFAS and nitrate, a
              two-state mobile/immobile exchange (capacity ratio <code>&beta;</code>, rate <code>k<sub>im</sub></code>)
              captures solute diffusing into fine silt lenses and bleeding back out for years after source shutoff.
            </p>
          </div>
          <div class="hiw-card is-accent-moss">
            <p class="hiw-card-kicker">3. Reactions &amp; Vadose Filtration</p>
            <h4>Biodegradation, nitrification &amp; soil lag</h4>
            <p>
              Nitrate is conservative in oxic gravel (with wetland denitrification in South Park); ammonia nitrifies to
              nitrate; benzene switches from fast oxic decay (7–12 d) to slower oxygen-depleted core decay (32–40 d);
              <em>E. coli</em> decays (14 d) and attenuates exponentially through unsaturated soil (<code>exp(&minus;d<sub>vad</sub>/4 ft)</code>).
            </p>
          </div>
        </div>

        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Contaminant</th>
                <th>Retardation (R)</th>
                <th>Decay / Reaction Kinetics</th>
                <th>Dual-Domain Tailing &amp; Vadose</th>
                <th>Nested Fine-Grid Model</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Nitrate (NO<sub>3</sub>-N)</strong></td>
                <td>1.0 (conservative)</td>
                <td>No decay in oxic gravel; explicit 18.2% wetland denitrification in SE South Park</td>
                <td>Weak matrix tailing (&beta;=0.08 valley, &beta;=0.12 Hoback shale, k<sub>im</sub>=1/365 d<sup>&minus;1</sup>); ~3.8 yr vadose lag in South Park drift</td>
                <td>50 m Fish Creek; 50 m South Park (coupled N); 25 m Hoback Junction (4-layer gravel over fractured Aspen/Bear River shale)</td>
              </tr>
              <tr>
                <td><strong>PFAS (PFOA/PFOS)</strong></td>
                <td>1.4</td>
                <td>Non-degrading (k = 0); surface release strictly 0 before 1979 &amp; halted Oct 2023</td>
                <td>Dual-domain gravel/silt tailing (k<sub>im</sub>=0.00137 d<sup>&minus;1</sup>, ~2 yr exchange) + air-water interface vadose retention (12%, 3 yr t<sub>1/2</sub>)</td>
                <td>50 m Jackson Hole Airport 3D plume (compared with 11 JAC monitoring wells)</td>
              </tr>
              <tr>
                <td><strong>Ammonia (NH<sub>3</sub>-N)</strong></td>
                <td>1.0–1.4</td>
                <td>Aerobic nitrification k = 0.025 d<sup>&minus;1</sup> (t<sub>1/2</sub> &approx; 28 d); coupled mass-conserving NH<sub>4</sub><sup>+</sup>&rarr;NO<sub>3</sub><sup>&minus;</sup> in South Park</td>
                <td>None (short-lived near source; distinct shallow vs. well-screen vertical weighting)</td>
                <td>50 m South Park Town WWTP lagoons &amp; WGFD wetlands</td>
              </tr>
              <tr>
                <td><strong>Benzene / Fuel</strong></td>
                <td>1.6 (alluvium)<br>2.0 (till/bedrock)</td>
                <td>Dual-regime biodegradation: t<sub>1/2</sub> = 7–12 d in oxic fringe; 32–40 d inside O<sub>2</sub>-depleted smear core (&gt;250 ppb)</td>
                <td>Shallow LNAPL smear mixing thickness b<sub>mix</sub> = 2.5 m; 46 resolved sites shut off at closure date; 17 compliant USTs = 0 plume</td>
                <td>10 m Downtown Jackson (375 N. Cache St., 0/150/400 GPM dewatering) + 5–10 m analytical 3D Domenico for 6 open releases</td>
              </tr>
              <tr>
                <td><strong>Pesticides / Turf</strong></td>
                <td>1.5–2.0 (screening)</td>
                <td>Lumped first-order t<sub>1/2</sub> = 180 d; strictly 0 before 1946; &minus;50% at 1972 DDT ban</td>
                <td>Root-zone leaching proxies (golf courses turn on at documented opening years 1964–2009)</td>
                <td>100 m regional screening grid + Walton Ranch VRP footprint</td>
              </tr>
              <tr>
                <td><strong>E. coli Bacteria</strong></td>
                <td>1.15–3.2 (by soil)</td>
                <td>Rapid die-off t<sub>1/2</sub> = 14 d; late-summer 72-day vulnerability bursts (&Delta;t = 2 d)</td>
                <td>Strong unsaturated filtration exp(&minus;d<sub>vad</sub>/4 ft); negligible where depth-to-water &gt; 15 ft unless direct wellhead pathway</td>
                <td>100 m valley bursts + analytical Theis drawdown screening at Elk Refuge wellfield</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p class="micro-note">
          <strong>Fine-Grid Nesting Without Coarse-Cell Dilution:</strong> Where a 10–50 m local sub-model overlaps the 100 m
          valley display grid, valley-grid background sources inside that footprint are masked off and the sub-model&rsquo;s
          concentrations are mapped via peak-preserving pooling so hot-spot concentrations are not diluted across 100 m cells.
          (Note: this makes mapped 100 m visual contours slightly wider than the native fine-grid plume area; always cite native
          areas from the calibration tables.)
        </p>
      </section>

      <!-- SECTION 8: CALIBRATION & FULL RESIDUAL DIAGNOSTICS -->
      <section id="hiw-calibration" class="doc-section">
        <h3 class="doc-section-title">8. Calibration Process, Full Residual Diagnostics &amp; Pollutant Benchmarks</h3>
        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 5 — End-to-End Modeling Pipeline &amp; Industry Software Equivalents</p>
          <div class="hiw-svg-wrap">${svgArchitectureEquivalenceDiagram()}</div>
          <figcaption class="hiw-figcaption">
            The workflow mirrors standard consulting practice&mdash;a MODFLOW-6-equivalent 3D finite-volume flow solver,
            two-stage regularized hydraulic conductivity calibration (analogous to PEST++ with pilot points), 3D Lagrangian
            particle tracking with nested fine grids, and static browser visualization.
          </figcaption>
        </figure>

        <div class="hiw-two-col">
          <div class="hiw-card">
            <p class="hiw-card-kicker">Stage 1 · Zonal Parameter Calibration</p>
            <h4>23 physical parameters across geology, rivers &amp; recharge</h4>
            <p>
              First calibrated 9 zone horizontal conductivities (K<sub>1</sub>–K<sub>9</sub>), vertical anisotropy
              (K<sub>h</sub>/K<sub>v</sub>), 6 reach riverbed conductance multipliers, recharge/irrigation rates, and
              stream thalweg offsets (134 evaluations in USGS MODFLOW 6) against 163 USGS observation wells, 3,460 WSEO
              static water levels, JAC airport gradient/velocity, and losing/gaining river fluxes.
            </p>
          </div>
          <div class="hiw-card">
            <p class="hiw-card-kicker">Stage 2 · Regularized Cell-by-Cell K Refinement</p>
            <h4>Analogous to dense PEST++ pilot points with Tikhonov smoothing</h4>
            <p>
              Next refined hydraulic conductivity smoothly across all active 3D cells using exact adjoint gradients of
              head error (55 optimization steps with 3D spatial smoothness penalties &lambda;<sub>h</sub>=25, &lambda;<sub>v</sub>=8,
              &lambda;<sub>0</sub>=1.5), holding 20% of wells out as an independent spatial cross-validation set and keeping
              bedrock buttes locked at 0.30 m/d.
            </p>
          </div>
        </div>

        <h4 style="margin:16px 0 8px 0;font-size:13.5px;color:var(--ink);">Full Hydraulic Head Calibration Residuals (Not Just Medians)</h4>
        <p class="doc-prose">
          Median absolute error (MedAE) reflects typical valley-floor performance, while mean absolute error (MAE),
          root-mean-square error (RMSE), and signed bias expose large foothill and perched-well outliers. All four metrics
          are reported below for both the training set and the 20% spatially held-out validation wells:
        </p>
        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Observation Dataset</th>
                <th>Prior MedAE</th>
                <th>Calibrated MedAE</th>
                <th>Calibrated MAE</th>
                <th>Calibrated RMSE</th>
                <th>Mean Bias (Mod &minus; Obs)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>USGS NWIS Wells — All (n = 163)</strong></td>
                <td>10.52 ft</td>
                <td><strong>4.71 ft</strong></td>
                <td>8.14 ft</td>
                <td>12.60 ft</td>
                <td>&minus;5.01 ft</td>
              </tr>
              <tr>
                <td><strong>USGS NWIS Wells — Sealed 4 km Outer Holdout (n = 23)</strong></td>
                <td>6.46 ft</td>
                <td><strong>5.57 ft</strong></td>
                <td>7.28 ft</td>
                <td>10.67 ft</td>
                <td>&minus;4.23 ft</td>
              </tr>
              <tr>
                <td><strong>WSEO Permitted Wells — All (n = 3,350)</strong></td>
                <td>7.31 ft</td>
                <td><strong>5.93 ft</strong></td>
                <td>10.58 ft</td>
                <td>18.54 ft</td>
                <td>&minus;2.09 ft</td>
              </tr>
              <tr>
                <td><strong>WSEO Permitted Wells — Sealed 4 km Outer Holdout (n = 639)</strong></td>
                <td>5.94 ft</td>
                <td><strong>5.55 ft</strong></td>
                <td>11.30 ft</td>
                <td>22.20 ft</td>
                <td>&minus;0.95 ft</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="micro-note">
          <strong>Why RMSE and WSEO MAE are much larger than MedAE:</strong> WSEO driller static levels mix single-day
          readings across 70+ years, perched foothill water tables, and steep valley-margin slopes where one 100 m cell spans
          20–80 ft of surface relief. Negative mean bias indicates modeled water tables sit slightly below reported static
          levels on average, especially along mountain flanks and alluvial fans.
        </p>

        <h4 style="margin:16px 0 8px 0;font-size:13.5px;color:var(--ink);">Valley-Wide Concentration &amp; Transient Diagnostics (Including Non-Significant Results)</h4>
        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Diagnostic Check</th>
                <th>Observed Benchmark</th>
                <th>Modeled Result</th>
                <th>Interpretation</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>JAC Airport Gradient &amp; Velocity (JH-1 &rarr; JH-3)</strong></td>
                <td>USGS SIR 2013-5184 (32–40 ft/d, SSW)</td>
                <td>Grad <strong>0.00681</strong> · L2 vel <strong>37.7 ft/d</strong> · Azimuth <strong>226.6&deg;</strong> (M8a)</td>
                <td><span class="hiw-pill hiw-pill-pass">Calibrated</span></td>
              </tr>
              <tr>
                <td><strong>JAC Seasonal Water-Table Swing (JH-1–JH-4)</strong></td>
                <td>7.55–8.78 ft peak-to-trough</td>
                <td>1.20–1.22 ft quarterly mean swing (M8a PRISM + EVT)</td>
                <td><span class="hiw-pill hiw-pill-warn">~7&times; Damped (Quarterly Avg)</span></td>
              </tr>
              <tr>
                <td><strong>WQP Valley-Wide Nitrate-N (n = ${esc(wqpNo3N)} stations)</strong></td>
                <td>Obs median 0.02–3.50 mg/L</td>
                <td>Spearman &rho; = <strong>${esc(wqpNo3Rho)}</strong> (p = ${esc(wqpNo3P)}); mod ${esc(wqpNo3ModRange)} mg/L</td>
                <td><span class="hiw-pill hiw-pill-tech">${Number(wqp.nitrate_n?.p_value_holistic ?? 1) < 0.05 ? "Directional Rank Match" : "Not Significant (Screening)"}</span></td>
              </tr>
              <tr>
                <td><strong>WQP Valley-Wide Ammonia (n = ${esc(wqpNh3N)} stations)</strong></td>
                <td>Obs median 0.01–0.76 mg/L</td>
                <td>Spearman &rho; = ${esc(wqpNh3Rho)} (p = ${esc(wqpNh3P)})</td>
                <td><span class="hiw-pill hiw-pill-muted">Not Significant Valley-Wide</span></td>
              </tr>
              <tr>
                <td><strong>WQP Valley-Wide E. coli (n = ${esc(wqpEcN)} stations)</strong></td>
                <td>Obs median 0–162 CFU/100 mL</td>
                <td>Spearman &rho; = ${esc(wqpEcRho)} (p = ${esc(wqpEcP)})</td>
                <td><span class="hiw-pill hiw-pill-muted">Not Significant (Event-Driven)</span></td>
              </tr>
              <tr>
                <td><strong>1978 Q4 &rarr; 1979 Q1 Historical Flow Seam</strong></td>
                <td>Seasonal Q4&rarr;Q1 baseline 0.78 m</td>
                <td>Wet L1 median |&Delta;h| = <strong>${esc(seamMedM)} m</strong> (mean ${esc(seamMeanM)} m)</td>
                <td><span class="hiw-pill hiw-pill-pass">Continuous</span></td>
              </tr>
            </tbody>
          </table>
        </div>

        <h4 id="hiw-calibration-data" style="margin:20px 0 8px 0;font-size:14px;color:var(--ink);">Calibration Data &amp; Known Data Gaps by Pollutant</h4>
        <p class="doc-prose">
          Public lab coverage varies dramatically across Teton County. Five corridors have direct monitoring-well time
          series (<strong>Fish Creek</strong>, <strong>South Park</strong>, and <strong>Hoback Junction</strong> for
          Nitrate/Ammonia; <strong>Jackson Hole Airport</strong> for PFAS; and <strong>Downtown Jackson</strong> for
          Benzene), backed by <strong>128 mapped source pins</strong> (111 public-record regulatory/monitoring pins plus 17
          inventory-only compliant underground tank facilities). Valley-wide <strong>Pesticides</strong> and pre-1957
          septic loading rely primarily on registries and screening proxies.
        </p>

        <div class="hiw-cal-list num">
          <!-- 1. Nitrate -->
          <article class="hiw-cal-card" style="border-left-color:#9a3e2a;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#9a3e2a;"></span>
                <h4 class="hiw-cal-title">Nitrate (NO<sub>3</sub>-N)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Multi-Corridor Calibrated</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="nitrate">Inspect Nitrate →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>USGS SIR 2013-5172</strong> (Fish Creek nitrogen load &amp; well network) &amp; <strong>USGS GQ-1160 / GQ-705</strong>
                  (Camp Davis &amp; Munger Mtn 1:24k geology); <strong>WDEQ Dec 2024 Hoback Conceptual Site Model</strong>
                  (161-acre core: 77 county-permitted + 136 unknown-status septics = 213 systems); <strong>EPA SDWIS</strong> &amp;
                  <strong>WDEQ</strong> public water system tests (Pub Place, O Bar B, Valley View); <strong>WQP</strong>
                  (645 stations); <strong>WDEQ Class V UIC</strong> inventory (36 non-geothermal facilities, incl. Teton Village 1969+,
                  Aspens 1972+, and relocated <code>uic_13-021</code> at 9705 S Hwy 89) + <strong>2 Hoback commercial septic pins</strong>
                  (Hoback RV Park Notice of Violation <code>6016-20</code> &amp; Hoback Market <code>SWF2016-0034</code>);
                  <strong>WSEO</strong> well permits (5,847 total; 2,668 unsewered domestic); <strong>Teton County 2018 wastewater
                  inventory</strong> (1,988 mapped septic systems + 283 unknown-type parcels, Nelson Engineering &amp; Alder Environmental),
                  used for septic locations in the valley model and all three nitrogen studies.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed vs. Modeled Benchmarks</h5>
                <p>
                  <strong>Fish Creek (50 m, 7 USGS wells):</strong> A-R1D-W1 (obs med 0.32 / max 4.3 mg/L vs. mod 0.43),
                  A-Wck-W1 (0.33 vs. 0.45), Wilson-NE (0.38 vs. 0.38), TetonPines-N (0.23 vs. 0.22), plus M7 load budget
                  (22,366 kg/yr total; 11,607 kg/yr added; 41.2 cfs Wilson&rarr;Crescent H / 86.0 cfs total gain; 2026 excess peak 8.41 mg/L).<br>
                  <strong>South Park (50 m):</strong> Untreated raw groundwater at <strong>Pub Place</strong> (1995: 2.45 &rarr;
                  Mar 2024: 14.8 mg/L vs. mod 13.76 cal / 14.38 in 2026; note Pub Place installed tap treatment reducing finished
                  water to 3.3 mg/L by Aug 2025), <strong>O Bar B</strong> (6.1 vs. 7.86 cal / 7.58 in 2026), <strong>Valley View</strong>
                  (6.4 vs. 6.51 cal / 7.32 in 2026), <strong>Old West Cabins</strong> (4.24 vs. 3.50 — inside the 2.5–5.5 mg/L benchmark at the 1.25 kg N/d parcel ceiling),
                  <strong>USGS-432730110474601</strong> (3.5 mg/L stormwater grab vs. 0.07 mod — uncaptured urban spike),
                  and sewered <strong>Rafter J control</strong> (0.2 vs. 0.17 mg/L). 2026 peak 19.47 L1 / 12.51 well-screen mg/L.<br>
                  <strong>Hoback Junction (25 m, fractured shale):</strong> 8–12 m gravel bench over Cretaceous Aspen &amp;
                  Bear River Shales (K = 2.2–4.6 m/d, n<sub>e</sub> = 0.055–0.070, westward 263&deg; flow). Native 25 m excess
                  peak <strong>${esc(hbNativeL1)} mg/L</strong> L1 (<strong>${esc(hbFusedL1)} mg/L</strong> on the 100 m valley display;
                  <strong>${esc(hbWs)} mg/L</strong> well-screen; documented sources only ${esc(hbVerL1)} mg/L) vs. WDEQ CSM 10.1–19.6 mg/L;
                  J-W Subdiv. 7.93 vs. 10.4 mg/L; Horse Creek / Hog Island 2.1–5.5 vs. 2.3–6.9 mg/L; 2036 sewer scenario drops
                  core peak ~90% to ~2.0 mg/L.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Pre-1957 residential septic loading before Wyoming&rsquo;s Groundwater Act (Census proxy strictly on
                  <em>Estimated</em> track), 136 unknown-status residential septics in Hoback (<em>Estimated</em> track),
                  discrete &lt;25 m fracture channeling in Hoback shales (approximated as equivalent continuum K<sub>h</sub>/n<sub>e</sub>),
                  private domestic wells outside public monitoring networks, and parcel-level fertilizer leaching rates
                  (assumed 20% golf, 12% residential lawn, 4.5% livestock).
                </p>
              </div>
            </div>
          </article>

          <!-- 2. PFAS -->
          <article class="hiw-cal-card" style="border-left-color:#2c5d7c;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#2c5d7c;"></span>
                <h4 class="hiw-cal-title">PFAS (PFOA / PFOS)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Site-Calibrated (11 JAC Wells)</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="pfas">Inspect PFAS →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>Jackson Hole Airport Board (JAC)</strong> &amp; <strong>WDEQ</strong> PFAS Site Investigation
                  monitoring reports (2019–2025); <strong>USGS SIR 2013-5184</strong> (airport aquifer gradient &amp; seepage
                  velocity 32–40 ft/d); FAA Part 139 firefighting foam (AFFF) operational timeline (1979 start through Oct 2023
                  fluorine-free transition); WDEQ UIC/septic records for non-airport screening proxies.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed vs. Modeled Benchmarks</h5>
                <p>
                  <strong>11 airport monitoring wells:</strong> upgradient non-detects (Control Tower, JH-1, JH-DI1) match
                  modeled 0.0 ppt; downgradient detections (JH-3 peak 382 ppt PFOS Feb 2020; JH-1.5R 21–190 ppt; JH-1.5D ~43 ppt;
                  JH-2 117 ppt PFOS / 11.5 ppt PFOA; plus JH-3DR, JH-2.5, JH-3.5, JH-4R &gt; 4 ppt EPA limit). Under promoted
                  <strong>M8a</strong> with <code>snake_upper</code> + <code>spring_creek</code> gaining-reach capture fixed,
                  2026 L1–L3 peak is <strong>82.0 ppt</strong> (native 50 m footprint &gt;4 ppt = 16.91 km&sup2;; &gt;10 ppt = 6.85 km&sup2;;
                  West Bank peak <strong>41.1 ppt</strong>; cumulative river capture <strong>63.9%</strong> by 2026 and <strong>78.6%</strong> by 2036).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Exact annual 1979–2023 foam release volumes (inversely estimated from 2020–2024 wells; implied cumulative
                  ~14.9 kg PFOS), private domestic well sampling along the West Bank crossing corridor (John Dodge / Queens / Prince Pl),
                  PFAS precursor transformations, and diffuse non-airport septic/commercial traces (<em>Estimated</em> track).
                </p>
              </div>
            </div>
          </article>

          <!-- 3. Ammonia -->
          <article class="hiw-cal-card" style="border-left-color:#9e6b24;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#9e6b24;"></span>
                <h4 class="hiw-cal-title">Ammonia (NH<sub>3</sub>-N)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Site-Calibrated (6 South Park Wells)</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="ammonia">Inspect Ammonia →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>Town of Jackson Wastewater Treatment Plant (WWTP)</strong> &amp; <strong>WDEQ</strong> groundwater
                  compliance monitoring (1978 bentonite clay &amp; 1995 geosynthetic clay liner aeration lagoons Cells 1–5 with
                  unverified liner integrity); <strong>Wyoming Game &amp; Fish Department (WGFD)</strong> South Park habitat
                  wells; <strong>WYPDES</strong> permits (6 facilities); historical 1919–1978 Flat Creek outfall records.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed vs. Modeled Benchmarks</h5>
                <p>
                  <strong>6 downgradient monitoring wells:</strong> WWTP #4 (0.40–4.75, mean 1.4 mg/L), WWTP #5 (1.80–7.50,
                  mean 4.8), WWTP #7 (0.55–7.75, mean 4.9), WWTP #8 (0.80–3.50, mean 2.0), WGF #2 (3.50–5.30, mean 4.4),
                  and WGF #3 (1.30–2.10, mean 1.7 mg/L)&mdash;all above Wyoming&rsquo;s 0.50 mg/L Class I standard.
                  2026 modeled peak: <strong>4.85 mg/L</strong> shallow L1 / <strong>3.17 mg/L</strong> well-screen weighted.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Valley-wide WQP correlation is not statistically significant (p = ${esc(wqpNh3P)}), so ammonia predictions
                  outside the South Park WWTP corridor are screening-only. Recent post-2015 lagoon liner seepage rates and
                  seasonal dissolved-oxygen swings need updated WDEQ records (<button type="button" class="btn-link" data-hiw-wiki="records">Public Records</button>).
                </p>
              </div>
            </div>
          </article>

          <!-- 4. Benzene / Fuel -->
          <article class="hiw-cal-card" style="border-left-color:#8c2d52;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#8c2d52;"></span>
                <h4 class="hiw-cal-title">Benzene / Fuel Releases (LUST)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Site-Scale 5–10 m (6 Open / 46 Resolved)</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="benzene">Inspect Benzene →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>WDEQ Solid &amp; Hazardous Waste Division</strong> leaking underground storage tank database
                  (<strong>52 valley releases</strong>: <strong>6 Open</strong> + <strong>46 Resolved</strong> with No Further
                  Action dates, incl. 375 N. Cache St. <code>0-003436</code> former Teton Texaco / Mogul site, Fireside Resort
                  <code>0-004164</code> open, Wilson Gas <code>0-001098</code> resolved Jul 2024); 4 closed groundwater petroleum
                  VRPs (Walton Ranch <code>58.156</code> is non-benzene); 17 compliant open USTs plotted as point inventory only
                  (0 modeled plume).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed vs. Modeled Benchmarks</h5>
                <p>
                  <strong>Downtown Jackson (10 m sub-model, 375 N. Cache):</strong> Calibrated to 360 ppb 2026 smear core
                  (modeled <strong>356.3 ppb</strong> ambient peak; 44.0 g/d dissolution; 1989–1992 historical peak 1,040 ppb).
                  Ambient &gt;5 ppb reach extends <strong>230 m (753 ft)</strong> and terminates at gaining Flat Creek, leaving
                  West Snow King municipal well non-detect (&lt;0.5 ppb, matching Town compliance tests). Construction dewatering
                  at 150 / 400 GPM pulls raw sump water to 46.1 / 18.4 ppb (requiring granular activated carbon treatment).
                  All 6 open releases span 67–468 ft (2.68 acres valley-wide &gt;5 ppb).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  <strong>Fireside Resort (<code>0-004164</code>)</strong> is an open WDEQ site without digitized public
                  concentration tables, so its plume footprint is a screening estimate pending monitoring logs. Pre-1998
                  Early Fuel Era clusters sit strictly on the <em>Estimated</em> track.
                </p>
              </div>
            </div>
          </article>

          <!-- 5. Pesticides / Turf -->
          <article class="hiw-cal-card" style="border-left-color:#4a6b53;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#4a6b53;"></span>
                <h4 class="hiw-cal-title">Pesticides / Turf</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-warn">Screening Proxy + 5 Golf / 1 VRP</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="pesticides">Inspect Pesticides →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>WDEQ Voluntary Remediation Program</strong> (<strong>Walton Ranch VRP 58.156</strong>, documented
                  livestock-dipping-pit pesticide, arsenic, PCE &amp; dioxin site); Teton County opening dates for all
                  <strong>5 irrigated golf courses</strong> (661 total acres, 1964–2009); USGS NAWQA/WQP screening records;
                  1972 federal DDT ban timeline.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed vs. Modeled Benchmarks</h5>
                <p>
                  Public groundwater pesticide lab detections in Teton County are sparse. Public records anchor exact site
                  footprints and opening dates (Walton Ranch scaled to a localized 6.1 ppb screening plume; 1915–1945 strictly
                  0.0 ppb).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  <strong>Lowest public lab coverage among the 6 pollutants.</strong> Golf-turf, residential herbicide, and
                  1946–1984 agricultural 2,4-D/DDT applications are literature screening proxies (<em>Estimated</em> track).
                  Multi-residue well sampling is needed to calibrate concentrations directly.
                </p>
              </div>
            </div>
          </article>

          <!-- 6. E. coli -->
          <article class="hiw-cal-card" style="border-left-color:#1f7a6e;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#1f7a6e;"></span>
                <h4 class="hiw-cal-title">E. coli Bacteria</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-tech">Event-Anchored + 20 Impaired Streams</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="ecoli">Inspect E. coli →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>Town of Jackson</strong> &amp; <strong>EPA Region 8</strong> Revised Total Coliform Rule &amp; Ground
                  Water Rule notices (<code>WY5600213</code>, Sep 2026 boil-water advisory); <strong>WDEQ / EPA CWA &sect; 303(d)</strong>
                  impaired-streams layer (20 reaches, incl. Flat Creek &amp; Fish Creek); WQP &amp; TCD bacteria sampling;
                  USGS WRI 95-4204 wellfield study.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed vs. Modeled Benchmarks</h5>
                <p>
                  Anchored to the Sep 2026 Elk Refuge wellfield advisory (modeled strictly in 2026, paired with analytical
                  Theis drawdown screening), Wyoming&rsquo;s 126 CFU/100 mL recreation threshold, the 1978 Flat Creek sewer
                  switchover, and Wilson&rsquo;s 2010 municipal sewer connection.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Because bacteria die off within weeks and filter out quickly in unsaturated soil, valley maps represent peak
                  late-summer vulnerability bursts rather than continuous plumes; valley-wide WQP correlation is not significant
                  (p = ${esc(wqpEcP)}).
                </p>
              </div>
            </div>
          </article>
        </div>
      </section>

      <!-- SECTION 9: WHY EMPIRICAL FIELD DATA MAY DIFFER -->
      <section id="hiw-empirical-gaps" class="doc-section">
        <h3 class="doc-section-title">9. Why Your Empirical Field Data May Differ From This Model</h3>
        <p class="doc-prose">
          This atlas is a <strong>regional screening and transparency tool</strong>, not a site-specific Phase II remedial
          model. Environmental consultants, drillers, and well owners comparing empirical monitoring-well measurements against
          the map will encounter local discrepancies for seven concrete physical and data reasons:
        </p>

        <div class="hiw-card">
          <ul>
            <li>
              <strong>1. Sub-100 m Paleochannels, Clay Lenses &amp; Fractures:</strong> A 100 m (&sim;328 ft) regional grid cell
              averages across buried cobble channels, thin silt/clay aquitards, and discrete bedrock fractures. Local site
              flow directions can rotate 20&deg;–60&deg; and local velocities can vary 2&times;–5&times; relative to a 100 m block.
              For remedial design or dewatering permits, build a local 3–15 m MODFLOW 6 child grid using regional heads only as
              outer boundary conditions.
            </li>
            <li>
              <strong>2. Quarterly Averaging vs. Spring Snowmelt Transients:</strong> 91.25-day stress periods reproduce
              seasonal water budgets but damp May–June runoff spikes (~1.2 ft modeled swing vs. ~7.6–8.8 ft observed at JAC).
              During peak runoff or irrigation ditch openings, local hydraulic gradients can steepen sharply or temporarily
              reverse between losing and gaining conditions.
            </li>
            <li>
              <strong>3. WSEO Static-Level Noise &amp; Foothill/Perched Errors:</strong> WSEO driller static water levels
              (3,460 wells) span 70+ years of single-day measurements across different seasons and screen depths. That produces
              large foothill/margin RMSE (65 ft WSEO / 33 ft USGS) even where valley-floor median error is 4–6 ft, and perched
              lenses above the regional water table are not resolved separately.
            </li>
            <li>
              <strong>4. Well Screen Elevation vs. Mapped Horizon:</strong> Concentration varies strongly with depth (e.g.,
              high shallow nitrate above a clean deeper gravel zone, or a PFAS plume sinking 40–100 ft below a losing river).
              Compare field samples against the closest depth horizon (<em>Water Table L1</em>, <em>Mid L2</em>, <em>Deep L3</em>,
              or <em>Well Screen</em>), and check the actual screen interval rather than total borehole depth.
            </li>
            <li>
              <strong>5. Local Pumping, Dewatering &amp; Unmapped Irrigation Ditches:</strong> Only major municipal wells
              (Town of Jackson / Elk Refuge / West Snow King) and large UIC discharges are explicitly pumped in the regional
              flow solver. Local subdivision supply wells, construction dewatering, or unmapped leaky ditches can bend local
              flow vectors substantially.
            </li>
            <li>
              <strong>6. Non-Uniqueness &amp; Unmeasured Source Loading:</strong> In groundwater inverse modeling, different
              combinations of hydraulic conductivity and recharge can match the same water levels; similarly, private septic
              occupancy, turf fertilizer rates, and historical spill volumes carry wide uncertainty outside the five directly
              monitored corridors (and full multi-component redox chemistry like PHREEQC/PHT3D is not simulated).
            </li>
            <li>
              <strong>7. Visual Envelope Widening on the 100 m Display Grid:</strong> Peak-preserving pooling keeps maximum
              local concentrations accurate when displaying 10–50 m sub-models on the 100 m valley map, which makes visual
              plume edges appear slightly wider than native fine-grid contours.
            </li>
          </ul>
        </div>

        <div class="hiw-discrepancy-box">
          <h4>Spot an Empirical Discrepancy? Help Recalibrate the Model</h4>
          <p>
            Local piezometer networks, synoptic water-level rounds, slug/pumping tests, and private well lab results are the
            single fastest way to catch regional errors and sharpen local gradients, K zones, and plume boundaries. If your
            field data disagrees with the model&mdash;whether in flow direction, hydraulic gradient, water-table depth, or
            concentration&mdash;send even anonymized summary points (approximate location, screen interval, measurement date,
            and observed value) to
            <a href="mailto:will@cornsnow.com?subject=Empirical%20Model%20Discrepancy%20%2F%20Field%20Data">will@cornsnow.com</a>
            or open an issue on
            <a href="https://github.com/wroscoe/teton_water_model" target="_blank" rel="noopener">GitHub</a>.
            Owner names and exact street addresses are never published.
          </p>
          <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
            <a class="btn-action btn-action-sm" href="mailto:will@cornsnow.com?subject=Empirical%20Model%20Discrepancy%20%2F%20Field%20Data" style="text-decoration:none;">
              Report Empirical Discrepancy →
            </a>
            <a class="btn-link" href="https://github.com/wroscoe/teton_water_model" target="_blank" rel="noopener">
              Inspect Open Scripts &amp; Data on GitHub ↗
            </a>
          </div>
        </div>
      </section>

      <!-- SECTION 10: GLOSSARY OF TERMS & ACRONYMS -->
      <section id="hiw-glossary" class="doc-section">
        <h3 class="doc-section-title">10. Glossary of Hydrogeologic, Regulatory &amp; Model Terms</h3>
        <p class="doc-prose">
          Plain-language definitions for the hydrogeology terminology and Wyoming/federal agency acronyms used across this
          wiki and the Explorer.
        </p>

        <div class="hiw-glossary-controls">
          <input
            type="search"
            class="hiw-glossary-input"
            data-hiw-glossary-filter
            placeholder="Filter terms (e.g. gradient, Darcy, IST, WSEO, UIC, LUST, RMSE)…"
            aria-label="Filter glossary terms"
          />
          <span class="micro-note" data-hiw-glossary-count>Showing all terms</span>
        </div>

        <div data-hiw-glossary-list>
          ${glossaryHtml}
        </div>

        <details class="hiw-details">
          <summary>Software Implementation &amp; Static Browser Delivery Notes (For Developers &amp; Auditors)</summary>
          <div class="hiw-details-body">
            <ul style="margin:0;padding-left:18px;">
              <li>
                <strong>Numerical Verification:</strong> The PyTorch CUDA finite-volume flow solver runs in IEEE
                <code>float64</code> (damped Newton-Raphson, dh<sub>tol</sub> = 10<sup>&minus;4</sup> m, preconditioned
                BiCGSTAB rtol = 10<sup>&minus;8</sup>, peak transport VRAM <code>${esc(peakVram)} GiB</code> on an RTX PRO
                5000 Blackwell). Adjoint gradients pass centered finite-difference verification (&epsilon; = 10<sup>&minus;4</sup>)
                within <code>0.0001%</code> relative error; transient mass balance is <code>0.00000%</code> across all 488
                quarterly stress periods.
              </li>
              <li>
                <strong>Browser Packaging:</strong> To run client-side on phones and tablets with zero backend compute,
                precomputed 2026 full-resolution 4-horizon concentration snapshots are packed into Tier 1 binary
                <code>VPL1</code> (<code>${esc(tier1Kb)} KB</code> raw, 360&times;480 8-bit log-quantized), while the full
                1915–2036 timeline uses Tier 2 <code>VPH2</code> run-length-encoded binaries (<code>${esc(totalVphMb)} MB</code>
                raw / <code>${esc(totalVphGzMb)} MB</code> gzip across all 6 species, &lt;10 MB browser RAM). Full unquantized
                <code>float32</code> concentration arrays and <code>float64</code> head/flux archives are generated reproducibly
                by the Python scripts in <code>scripts/</code>.
              </li>
            </ul>
          </div>
        </details>

        <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:16px;">
          <button type="button" class="btn-action" data-hiw-explore="all">Explore the 112-Year Plume Map →</button>
          <button type="button" class="hiw-jump-btn" data-hiw-wiki="methodology">View Data Harvest &amp; Parity Audit</button>
          <button type="button" class="hiw-jump-btn" data-hiw-wiki="records">Copy Public Records Requests</button>
        </div>
      </section>
    </div>
  `;

  // Live glossary filter
  const filterInput = container.querySelector("[data-hiw-glossary-filter]");
  const countEl = container.querySelector("[data-hiw-glossary-count]");
  if (filterInput) {
    const items = Array.from(container.querySelectorAll("[data-glossary-item]"));
    const groups = Array.from(container.querySelectorAll("[data-glossary-group]"));
    const updateFilter = () => {
      const q = filterInput.value.trim().toLowerCase();
      let visible = 0;
      items.forEach((el) => {
        const hay = el.getAttribute("data-glossary-item") || "";
        const match = !q || hay.includes(q);
        el.style.display = match ? "" : "none";
        if (match) visible += 1;
      });
      groups.forEach((grp) => {
        const anyVisible = Array.from(grp.querySelectorAll("[data-glossary-item]")).some(
          (el) => el.style.display !== "none"
        );
        grp.style.display = anyVisible ? "" : "none";
      });
      if (countEl) {
        countEl.textContent = q
          ? `Showing ${visible} of ${items.length} terms`
          : `Showing all ${items.length} terms`;
      }
    };
    filterInput.addEventListener("input", updateFilter);
    updateFilter();
  }

  container.addEventListener("click", (e) => {
    const scrollBtn = e.target.closest("[data-hiw-scroll]");
    if (scrollBtn) {
      const targetId = scrollBtn.getAttribute("data-hiw-scroll");
      const el = targetId ? container.querySelector(`#${targetId}`) : null;
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      return;
    }
    const expBtn = e.target.closest("[data-hiw-explore]");
    if (expBtn && typeof onOpenExplore === "function") {
      onOpenExplore({ focusArea: "all" });
      return;
    }
    const polBtn = e.target.closest("[data-hiw-explore-pollutant]");
    if (polBtn && typeof onOpenExplore === "function") {
      const pol = polBtn.getAttribute("data-hiw-explore-pollutant");
      onOpenExplore({ focusArea: "all", contaminants: pol ? [pol] : undefined });
      return;
    }
    const wikiBtn = e.target.closest("[data-hiw-wiki]");
    if (wikiBtn && typeof onOpenWikiSection === "function") {
      onOpenWikiSection(wikiBtn.getAttribute("data-hiw-wiki"));
    }
  });
}
