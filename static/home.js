// Home Page for Teton County Water Explorer (Visual-First 4-Band Tufte Editorial Layout)

import { esc, fmtNum } from "./shared.js";

const HOME_STYLE_ID = "neon-editorial-home-styles";

const HERO_PREVIEWS = Object.freeze([
  Object.freeze({
    id: "flow3d",
    tabLabel: "Water Flow",
    image: "./media/card_flow3d.png",
    alt: "Animated 3-level groundwater flow streamlines moving south through Jackson Hole valley gravels",
    caption:
      "Underground water moves south through valley gravels at 10–40 ft/day, shifting direction by depth.",
    actionLabel: "Open 3D Flow →",
    focus: "flow3d",
  }),
  Object.freeze({
    id: "capture",
    tabLabel: "Your Well Source",
    image: "./media/card_capture.png",
    alt: "Upgradient 1-year, 5-year, and 15-year groundwater capture zones showing where local drinking water comes from",
    caption:
      "Click any home to trace where its drinking water traveled over the past 1, 5, and 15 years.",
    actionLabel: "Trace Your Water Source →",
    focus: "capture",
  }),
  Object.freeze({
    id: "pfas",
    tabLabel: "PFAS & Nitrate",
    image: "./media/card_pfas.png",
    alt: "Modeled airport firefighting foam PFAS plume moving south past West Gros Ventre Butte",
    caption:
      "Follow airport firefighting foam (PFAS) and septic nitrate moving beneath Teton County.",
    actionLabel: "Open PFAS Story →",
    focus: "pfas",
  }),
]);

const TOOL_JUMP_PILLS = Object.freeze([
  Object.freeze({ idx: 0, label: "1. Water Source" }),
  Object.freeze({ idx: 1, label: "2. Spill Lab" }),
  Object.freeze({ idx: 2, label: "3. 3D Flow" }),
  Object.freeze({ idx: 3, label: "4. 3D Wells" }),
  Object.freeze({ idx: 4, label: "5. Streamflow" }),
  Object.freeze({ idx: 5, label: "6. Septic Map" }),
  Object.freeze({ idx: 6, label: "7. Priority Testing" }),
]);

function ensureHomeStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(HOME_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = HOME_STYLE_ID;
  style.textContent = `
    :where(.home-page) {
      max-width: 1180px;
      margin: 0 auto;
      padding: 24px 24px 60px 24px;
      color: var(--ink);
    }

    /* ---- Band 1: Above-the-Fold Split Visual Hero ---- */
    :where(.home-hero) {
      padding-bottom: 28px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 28px;
    }
    :where(.home-hero-grid) {
      display: grid;
      grid-template-columns: minmax(0, 0.88fr) minmax(0, 1.12fr);
      gap: 30px;
      align-items: center;
    }
    :where(.home-hero-copy) {
      min-width: 0;
    }
    :where(.home-kicker) {
      margin: 0 0 9px 0;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--river);
    }
    :where(.home-title) {
      margin: 0 0 12px 0;
      font-size: clamp(25px, 3.1vw, 35px);
      font-weight: 680;
      letter-spacing: -0.022em;
      line-height: 1.14;
      color: var(--ink);
      text-wrap: balance;
    }
    :where(.home-lead) {
      margin: 0 0 18px 0;
      max-width: 48ch;
      font-size: 14.8px;
      line-height: 1.55;
      color: var(--ink-secondary);
    }
    :where(.home-cta-row) {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }
    :where(.home-reassurance) {
      margin: 0;
      font-size: 12.2px;
      line-height: 1.45;
      color: var(--ink-muted);
    }

    /* Right column: Interactive Visual Preview Card */
    :where(.home-hero-visual) {
      min-width: 0;
    }
    :where(.home-preview-card) {
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: 5px;
      overflow: hidden;
      box-shadow: 0 6px 20px rgba(29, 35, 32, 0.06);
    }
    :where(.home-preview-tabs) {
      display: flex;
      align-items: stretch;
      border-bottom: 1px solid var(--border);
      background: var(--surface-subtle);
      padding: 4px;
      gap: 4px;
    }
    :where(.home-preview-tab) {
      flex: 1 1 0;
      border: 1px solid transparent;
      border-radius: 3px;
      background: transparent;
      color: var(--ink-secondary);
      padding: 6px 8px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      text-overflow: ellipsis;
      overflow: hidden;
      transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
    }
    :where(.home-preview-tab:hover) {
      color: var(--ink);
      background: rgba(255, 255, 255, 0.65);
    }
    :where(.home-preview-tab.is-active) {
      background: var(--surface);
      border-color: var(--border);
      color: var(--river);
      box-shadow: 0 1px 2px rgba(29, 35, 32, 0.07);
    }
    :where(.home-preview-stage-btn) {
      display: block;
      position: relative;
      width: 100%;
      padding: 0;
      border: 0;
      border-bottom: 1px solid var(--border);
      background: #e9e6dd;
      aspect-ratio: 16 / 10.6;
      overflow: hidden;
      cursor: pointer;
    }
    :where(.home-preview-stage-btn.is-missing) {
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 18px;
      text-align: center;
      background: #efede7;
    }
    :where(.home-preview-img) {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: cover;
      transition: transform 240ms ease;
    }
    :where(.home-preview-stage-btn:hover .home-preview-img) {
      transform: scale(1.018);
    }
    :where(.home-preview-caption-bar) {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px 14px;
      padding: 10px 13px;
      background: var(--surface);
    }
    :where(.home-preview-caption) {
      margin: 0;
      font-size: 12.3px;
      line-height: 1.42;
      color: var(--ink-secondary);
      flex: 1 1 auto;
    }
    :where(.home-preview-action) {
      flex: 0 0 auto;
      font-size: 12.3px;
      font-weight: 600;
      white-space: nowrap;
    }

    :where(.home-preview-banner) {
      margin: 0 0 18px 0;
      padding: 11px 14px;
      background: #f5f2ea;
      border: 1px solid rgba(158, 107, 36, 0.32);
      border-left: 4px solid var(--amber);
      border-radius: var(--radius);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 14px;
      font-size: 12.6px;
      color: var(--ink-secondary);
      line-height: 1.45;
    }

    /* ---- Band 2: Interactive Water Tools & Valley Water Stories ---- */
    :where(.home-section) {
      margin-bottom: 30px;
    }
    :where(.home-section-head) {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px 12px;
      flex-wrap: wrap;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 12px;
    }
    :where(.home-section-title) {
      margin: 0;
      font-size: 16px;
      font-weight: 650;
      color: var(--ink);
      letter-spacing: -0.01em;
    }
    :where(.home-section-sub) {
      margin: 0;
      font-size: 12.4px;
      color: var(--ink-muted);
    }

    /* Tools shelf toolbar: 7 numbered jump pills + prev/next/pause/expand */
    :where(.home-shelf-toolbar) {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px 12px;
      flex-wrap: wrap;
      margin-bottom: 11px;
    }
    :where(.home-tools-pills) {
      display: flex;
      align-items: center;
      gap: 5px;
      flex-wrap: nowrap;
      overflow-x: auto;
      scrollbar-width: none;
      max-width: 100%;
      padding: 1px 0;
    }
    :where(.home-tools-pills::-webkit-scrollbar) {
      display: none;
    }
    :where(.home-tool-pill) {
      flex: 0 0 auto;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--surface);
      color: var(--ink-secondary);
      padding: 3px 9px;
      font-size: 11.4px;
      font-weight: 550;
      cursor: pointer;
      white-space: nowrap;
      transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    }
    :where(.home-tool-pill:hover) {
      border-color: var(--river);
      color: var(--river);
      background: var(--surface-subtle);
    }
    :where(.home-tool-pill.is-active) {
      background: var(--river);
      border-color: var(--river);
      color: #ffffff;
    }
    :where(.home-shelf-controls) {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      flex-shrink: 0;
    }
    :where(.home-shelf-ctrl-btn) {
      height: 26px;
      padding: 0 8px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius);
      background: var(--surface);
      color: var(--ink-secondary);
      font-size: 11.4px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      white-space: nowrap;
      transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    }
    :where(.home-shelf-ctrl-btn:hover) {
      background: var(--surface-subtle);
      border-color: var(--river);
      color: var(--river);
    }
    :where(.home-shelf-ctrl-btn[aria-pressed="true"]),
    :where(.home-shelf-ctrl-btn[aria-expanded="true"]) {
      background: var(--river-soft);
      border-color: var(--river);
      color: var(--river);
    }
    :where(.home-shelf-ctrl-icon) {
      min-width: 26px;
      padding: 0 6px;
      font-size: 14px;
      line-height: 1;
    }

    :where(.home-card-shelf) {
      display: flex;
      flex-wrap: nowrap;
      gap: 14px;
      overflow-x: auto;
      scroll-snap-type: x proximity;
      padding-bottom: 6px;
      scrollbar-width: thin;
      scrollbar-color: var(--border-strong) transparent;
    }
    :where(.home-card-shelf.is-autoscrolling) {
      scroll-snap-type: none;
    }
    :where(.home-card-shelf > .home-do-card) {
      flex: 0 0 calc((100% - 42px) / 3.3);
      min-width: 245px;
      scroll-snap-align: start;
    }
    :where(.home-card-shelf.is-expanded-grid) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      overflow-x: visible;
      scroll-snap-type: none;
      padding-bottom: 0;
    }
    :where(.home-card-shelf.is-expanded-grid > .home-do-card) {
      flex: none;
      min-width: 0;
      width: auto;
      max-width: none;
    }

    /* Stories 4-column desktop grid (no auto-scroll, zero clipping) */
    :where(.home-stories-grid) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
    }

    :where(.home-do-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      display: flex;
      flex-direction: column;
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    :where(.home-do-card:hover) {
      border-color: var(--river);
      box-shadow: 0 4px 14px rgba(29, 35, 32, 0.07);
    }
    :where(.home-do-card.is-highlighted) {
      border-color: var(--river);
      box-shadow: 0 0 0 2px rgba(44, 93, 124, 0.22);
    }
    :where(.home-do-thumb-btn) {
      display: block;
      width: 100%;
      padding: 0;
      border: 0;
      border-bottom: 1px solid var(--border);
      background: var(--surface-subtle);
      aspect-ratio: 16 / 10;
      overflow: hidden;
      cursor: pointer;
    }
    :where(.home-do-thumb-btn.is-missing) {
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 14px;
      text-align: center;
      background: #efede7;
    }
    :where(.home-story-missing-note) {
      font-size: 11.5px;
      color: var(--ink-muted);
      line-height: 1.4;
      max-width: 26ch;
    }
    :where(.home-do-thumb-img) {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: cover;
      transition: transform 220ms ease;
    }
    :where(.home-do-card:hover .home-do-thumb-img) {
      transform: scale(1.02);
    }
    :where(.home-do-body) {
      padding: 12px 14px 13px 14px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex: 1;
    }
    :where(.home-do-step) {
      font-size: 10.4px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
    }
    :where(.home-do-title) {
      margin: 0;
      font-size: 14px;
      font-weight: 650;
      color: var(--ink);
      line-height: 1.28;
    }
    :where(.home-do-text) {
      margin: 0;
      font-size: 12.6px;
      line-height: 1.48;
      color: var(--ink-secondary);
      flex: 1;
    }
    :where(.home-do-foot) {
      margin-top: 3px;
    }

    /* ---- Band 3: Community Action (2-Column Strip) ---- */
    :where(.home-action-grid) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 32px;
    }
    :where(.home-action-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--moss);
      border-radius: var(--radius);
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    :where(.home-action-card-contribute) {
      border-left-color: var(--river);
    }
    :where(.home-action-kicker) {
      margin: 0;
      font-size: 10.4px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--moss);
    }
    :where(.home-action-card-contribute .home-action-kicker) {
      color: var(--river);
    }
    :where(.home-action-title) {
      margin: 0;
      font-size: 16px;
      font-weight: 650;
      line-height: 1.25;
      color: var(--ink);
    }
    :where(.home-action-desc) {
      margin: 0;
      font-size: 12.8px;
      line-height: 1.52;
      color: var(--ink-secondary);
      flex: 1;
    }
    :where(.home-action-desc a) {
      color: var(--river);
      font-weight: 600;
      text-decoration: underline;
      text-underline-offset: 2px;
    }
    :where(.home-action-btns) {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px 14px;
      margin-top: 4px;
    }

    /* ---- Band 4: Under the Hood (Technical Deep Dive) ---- */
    :where(.home-tech-section) {
      padding-top: 24px;
      border-top: 2px solid var(--border);
      margin-bottom: 24px;
    }
    :where(.home-tech-header) {
      margin-bottom: 14px;
    }
    :where(.home-tech-kicker) {
      margin: 0 0 5px 0;
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-muted);
    }
    :where(.home-tech-heading) {
      margin: 0;
      font-size: 17px;
      font-weight: 650;
      color: var(--ink);
      letter-spacing: -0.01em;
    }
    :where(.home-tech-grid) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    :where(.home-tech-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 2px solid var(--river);
      border-radius: var(--radius);
      padding: 13px 14px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    :where(.home-tech-card:hover) {
      border-color: var(--river);
      box-shadow: 0 4px 14px rgba(29, 35, 32, 0.06);
    }
    :where(.home-tech-title) {
      margin: 0;
      font-size: 14px;
      font-weight: 650;
      color: var(--ink);
      line-height: 1.28;
    }
    :where(.home-tech-text) {
      margin: 0;
      font-size: 12.3px;
      line-height: 1.48;
      color: var(--ink-secondary);
      flex: 1;
    }

    /* ---- Footer & License ---- */
    :where(.home-data-footer) {
      margin-top: 24px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      color: var(--ink-muted);
      font-size: 12.2px;
      line-height: 1.55;
    }
    :where(.home-data-footer-label) {
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--ink-muted);
      margin: 0 0 10px 0;
    }
    :where(.home-data-cols) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px 22px;
      margin: 0 0 16px 0;
    }
    :where(.home-data-col-title) {
      margin: 0 0 6px 0;
      font-size: 11.8px;
      font-weight: 650;
      color: var(--ink-secondary);
    }
    :where(.home-data-bullets) {
      margin: 0;
      padding-left: 16px;
      display: flex;
      flex-direction: column;
      gap: 5px;
      color: var(--ink-muted);
      font-size: 11.9px;
      line-height: 1.48;
    }
    :where(.home-data-bullets strong) {
      color: var(--ink-secondary);
      font-weight: 600;
    }
    :where(.home-accuracy-note) {
      margin: 0 0 12px 0;
      padding: 10px 13px;
      border-left: 3px solid var(--border-strong);
      background: var(--surface-subtle);
      border-radius: 0 var(--radius) var(--radius) 0;
      color: var(--ink-secondary);
      font-size: 12px;
      line-height: 1.55;
      max-width: 92ch;
    }
    :where(.home-accuracy-note strong) {
      color: var(--ink);
    }
    :where(.home-data-footer-links) {
      display: flex;
      flex-wrap: wrap;
      gap: 6px 16px;
      margin-top: 8px;
      align-items: center;
    }
    :where(.home-data-footer-links .btn-link) {
      font-size: 12px;
      color: var(--ink-secondary);
    }
    :where(.home-license-line) {
      margin: 14px 0 0 0;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      line-height: 1.4;
      color: var(--ink-muted);
    }
    :where(.home-license-line a) {
      color: var(--river);
      text-decoration: underline;
      text-underline-offset: 2px;
    }
    :where(.home-license-line a:hover) {
      color: #1f445c;
    }
    :where(.home-shelf-swipe-hint) {
      display: none;
    }

    @media (max-width: 1023px) {
      :where(.home-stories-grid) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.home-tech-grid) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.home-card-shelf.is-expanded-grid) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 900px) {
      :where(.home-hero-grid) {
        grid-template-columns: 1fr;
        gap: 18px;
      }
      :where(.home-action-grid) {
        grid-template-columns: 1fr;
      }
      :where(.home-data-cols) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.home-card-shelf > .home-do-card) {
        flex: 0 0 min(300px, 78%);
        min-width: 245px;
      }
    }

    @media (max-width: 759px) {
      :where(.home-page) {
        padding: 12px 12px calc(44px + env(safe-area-inset-bottom, 0px)) 12px;
      }
      :where(.home-hero) {
        padding-bottom: 16px;
        margin-bottom: 18px;
      }
      :where(.home-hero-grid) {
        gap: 14px;
      }
      :where(.home-kicker) {
        font-size: 9.8px;
        margin-bottom: 5px;
      }
      :where(.home-title) {
        font-size: 21px;
        line-height: 1.16;
        margin-bottom: 7px;
      }
      :where(.home-lead) {
        font-size: 13px;
        line-height: 1.45;
        margin-bottom: 11px;
      }
      :where(.home-cta-row) {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin-bottom: 9px;
      }
      :where(.home-reassurance) {
        font-size: 11.4px;
      }
      :where(.home-preview-tab) {
        padding: 6px 5px;
        font-size: 11px;
      }
      :where(.home-preview-stage-btn) {
        aspect-ratio: 5 / 4;
      }
      :where(.home-preview-caption-bar) {
        flex-direction: column;
        align-items: flex-start;
        gap: 4px;
        padding: 9px 11px;
      }
      :where(.home-preview-caption) {
        font-size: 11.8px;
      }
      :where(.home-section) {
        margin-bottom: 22px;
      }
      :where(.home-section-head) {
        gap: 3px 10px;
        margin-bottom: 9px;
      }
      :where(.home-section-sub) {
        flex: 1 0 100%;
        font-size: 11.8px;
      }
      :where(.home-shelf-swipe-hint) {
        display: inline-flex;
        align-items: center;
        font-size: 11px;
        font-weight: 600;
        color: var(--river);
        letter-spacing: 0.02em;
      }
      :where(.home-shelf-toolbar) {
        gap: 6px;
        margin-bottom: 9px;
      }
      :where(.home-card-shelf) {
        margin-left: -12px;
        margin-right: -12px;
        padding-left: 12px;
        padding-right: 12px;
        padding-bottom: 8px;
        gap: 10px;
        scroll-padding-left: 12px;
        scroll-snap-type: x mandatory;
        -webkit-overflow-scrolling: touch;
      }
      :where(.home-card-shelf.is-expanded-grid) {
        margin-left: 0;
        margin-right: 0;
        padding-left: 0;
        padding-right: 0;
        grid-template-columns: 1fr;
      }
      :where(.home-card-shelf > .home-do-card) {
        flex: 0 0 78vw;
        min-width: 244px;
        max-width: 310px;
        scroll-snap-align: start;
      }
      :where(.home-stories-grid) {
        display: flex;
        flex-wrap: nowrap;
        overflow-x: auto;
        margin-left: -12px;
        margin-right: -12px;
        padding-left: 12px;
        padding-right: 12px;
        padding-bottom: 8px;
        gap: 10px;
        scroll-padding-left: 12px;
        scroll-snap-type: x mandatory;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
      }
      :where(.home-stories-grid::-webkit-scrollbar) {
        display: none;
      }
      :where(.home-stories-grid > .home-do-card) {
        flex: 0 0 78vw;
        min-width: 244px;
        max-width: 310px;
        scroll-snap-align: start;
      }
      :where(.home-do-body) {
        padding: 11px 12px 12px 12px;
        gap: 5px;
      }
      :where(.home-do-foot .btn-link),
      :where(.home-data-footer-links .btn-link) {
        display: inline-flex;
        align-items: center;
        min-height: 38px;
        padding: 5px 2px;
        font-size: 12.6px;
      }
      :where(.home-tech-grid),
      :where(.home-data-cols) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

function extractSummaryMetrics(summary) {
  const s = summary && typeof summary === "object" ? summary : {};
  const counts = s.counts || s.harvest || s.inventory || {};
  const hq = s.harvest_qa && typeof s.harvest_qa === "object" ? s.harvest_qa : {};
  const history = Array.isArray(s.annual_history_1915_2026)
    ? s.annual_history_1915_2026
    : Array.isArray(s.annual_history_1996_2026)
      ? s.annual_history_1996_2026
      : [];
  const firstHist = history.length ? history[0] : null;
  const lastHist = history.length ? history[history.length - 1] : null;

  const startYear = Number(firstHist?.year ?? s.start_year ?? s.year_min ?? s.years?.[0] ?? 1915);
  const endYear = Number(
    lastHist?.year ??
      s.end_year ??
      s.year_max ??
      (Array.isArray(s.years) ? s.years[s.years.length - 1] : 2026)
  );
  const spanYears =
    Number.isFinite(startYear) && Number.isFinite(endYear) && endYear >= startYear
      ? Math.max(1, endYear - startYear + 1)
      : 112;

  const datedWells = Number(
    lastHist?.wseo_wells_total ??
      counts.dated_wells ??
      counts.wseo_dated_wells ??
      s.dated_wells ??
      5847
  );
  const contaminantCount = Array.isArray(s.quantization)
    ? s.quantization.length
    : Array.isArray(s.contaminants)
      ? s.contaminants.length
      : Number(counts.contaminants ?? s.contaminant_count ?? 6);
  const lustOpen = Number(lastHist?.lust_open_count ?? counts.lust_open ?? 6);
  const lustResolved = Number(lastHist?.lust_resolved_count ?? counts.lust_resolved ?? 46);
  const lustCount =
    lastHist && (lastHist.lust_open_count != null || lastHist.lust_resolved_count != null)
      ? lustOpen + lustResolved
      : Number(counts.lust ?? counts.lust_sites ?? counts.wdeq_lust ?? 52);
  const uicCount = Number(
    hq.uic_dedup_raw_to_clean?.clean_facilities ??
      counts.uic ??
      counts.uic_sites ??
      counts.wdeq_uic ??
      36
  );

  return {
    yearsText: `${spanYears} Years (${startYear}–${endYear})`,
    wellsText: `${fmtNum(datedWells, 0)} Dated Wells`,
    layersText: `${fmtNum(contaminantCount, 0)} Contaminant Layers`,
    sitesText: `${fmtNum(lustCount, 0)} Valley LUSTs · ${fmtNum(uicCount, 0)} UICs`,
    sitesSub: `${fmtNum(lustOpen, 0)} open / ${fmtNum(lustResolved, 0)} resolved LUSTs, plus 7 VRPs & 6 WYPDES outfalls`,
  };
}

export function renderHomePage(
  rootEl,
  {
    summary = null,
    dataUnavailable = false,
    onOpenExplore = null,
    onOpenFocusView = null,
    onOpenWells3D = null,
    onOpenWiki = null,
    onOpenWellTesting = null,
    onOpenDataSources = null,
    onOpenModelTesting = null,
    onOpenTestingTargets = null,
    onOpenStreamflow = null,
    onOpenWastewater = null,
  } = {}
) {
  if (!rootEl) return;
  ensureHomeStyles();

  const metrics = extractSummaryMetrics(summary);
  const defaultPreview = HERO_PREVIEWS[0];

  const heroTabsHtml = HERO_PREVIEWS.map((p, i) => {
    const active = i === 0;
    return `<button type="button" class="home-preview-tab${active ? " is-active" : ""}" role="tab" aria-selected="${active ? "true" : "false"}" data-hero-tab="${esc(p.id)}">${esc(p.tabLabel)}</button>`;
  }).join("");

  const toolPillsHtml = TOOL_JUMP_PILLS.map((pill, i) => {
    return `<button type="button" class="home-tool-pill${i === 0 ? " is-active" : ""}" data-tool-jump="${pill.idx}">${esc(pill.label)}</button>`;
  }).join("");

  rootEl.innerHTML = `
    <div class="home-page">
      <!-- BAND 1: Above-the-Fold Split Visual Hero -->
      <header class="home-hero">
        <div class="home-hero-grid">
          <div class="home-hero-copy">
            <p class="home-kicker">INTERACTIVE GROUNDWATER MAP · JACKSON HOLE &amp; TETON COUNTY</p>
            <h1 class="home-title">See where Jackson Hole’s groundwater flows — and what’s in it.</h1>
            <p class="home-lead">
              See where local wells draw their water, track underground contamination plumes, and check free testing options in your neighborhood.
            </p>
            <div class="home-cta-row">
              <button type="button" class="home-btn-primary" data-home-action="explore-all">
                Open Interactive Map →
              </button>
              <button type="button" class="home-btn-secondary" data-home-action="well-testing">
                Check Free Well Testing →
              </button>
            </div>
            <p class="home-reassurance">
              Public prototype built from Wyoming &amp; federal water records · 5,800+ local wells mapped
            </p>
          </div>

          <div class="home-hero-visual">
            <div class="home-preview-card">
              <div class="home-preview-tabs" role="tablist" aria-label="Preview groundwater maps">
                ${heroTabsHtml}
              </div>
              <button type="button" id="home-preview-stage" class="home-preview-stage-btn" data-home-focus="${esc(defaultPreview.focus)}" aria-label="${esc(defaultPreview.actionLabel)}">
                <img id="home-preview-img" class="home-preview-img" src="${esc(defaultPreview.image)}" alt="${esc(defaultPreview.alt)}" loading="eager" decoding="async">
              </button>
              <div class="home-preview-caption-bar">
                <p id="home-preview-caption" class="home-preview-caption">${esc(defaultPreview.caption)}</p>
                <button type="button" id="home-preview-action" class="btn-link home-preview-action" data-home-focus="${esc(defaultPreview.focus)}">${esc(defaultPreview.actionLabel)}</button>
              </div>
            </div>
          </div>
        </div>
      </header>

      ${
        dataUnavailable
          ? `<div class="home-preview-banner" role="status">
              <div>
                <strong>Static code preview:</strong> Large 3D plume binaries (<code>data/</code>) are excluded from this preview. The <strong>How the Model Works</strong> explainer and methodology work in full here.
              </div>
              <button type="button" class="btn-action btn-action-sm" data-home-wiki="how-it-works">
                Read How the Model Works →
              </button>
            </div>`
          : ""
      }

      <!-- BAND 2A: Plain-English Interactive Water Tools (exact order 1 -> 7) -->
      <section class="home-section" aria-labelledby="home-tools-heading">
        <div class="home-section-head">
          <h2 id="home-tools-heading" class="home-section-title">Interactive Water Tools</h2>
          <span class="home-shelf-swipe-hint mobile-only" aria-hidden="true">Swipe →</span>
          <p class="home-section-sub">Explore local groundwater movement, spills, river flows, septic areas, and priority testing zones</p>
        </div>

        <div class="home-shelf-toolbar">
          <div id="home-tools-pills" class="home-tools-pills" role="group" aria-label="Jump to interactive water tool">
            ${toolPillsHtml}
          </div>
          <div class="home-shelf-controls" role="group" aria-label="Tool shelf controls">
            <button type="button" id="btn-home-shelf-prev" class="home-shelf-ctrl-btn home-shelf-ctrl-icon" aria-label="Previous tool card">‹</button>
            <button type="button" id="btn-home-shelf-next" class="home-shelf-ctrl-btn home-shelf-ctrl-icon" aria-label="Next tool card">›</button>
            <button type="button" id="btn-home-shelf-pause" class="home-shelf-ctrl-btn" aria-pressed="false">Pause</button>
            <button type="button" id="btn-home-shelf-expand" class="home-shelf-ctrl-btn" aria-expanded="false">Show all 7</button>
          </div>
        </div>

        <div id="home-tools-shelf" class="home-card-shelf" role="list" aria-label="Interactive groundwater tools">
          <article class="home-do-card" role="listitem" data-tool-card="0">
            <button type="button" class="home-do-thumb-btn" data-home-focus="capture" aria-label="Open Where My Water Comes From tool">
              <img class="home-do-thumb-img" src="./media/card_capture.png" alt="Upgradient 1-year, 5-year, and 15-year groundwater capture zones showing where local drinking water comes from" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">1. Water Source · 1–15 Yr</span>
              <h3 class="home-do-title">Where My Water Comes From</h3>
              <p class="home-do-text">
                Click your home or well to trace where its drinking water traveled over the past 1, 5, and 15 years.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="capture">Trace Water Source →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem" data-tool-card="1">
            <button type="button" class="home-do-thumb-btn" data-home-focus="lab" aria-label="Open Point-Source Lab tool">
              <img class="home-do-thumb-img" src="./media/card_lab.png" alt="Simulated 2-year nitrate plume moving south from Wilson along Fish Creek" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">2. Spill Simulator · 0–5 Yr</span>
              <h3 class="home-do-title">Point-Source Lab</h3>
              <p class="home-do-text">
                Drop a simulated spill anywhere on the valley floor and watch how groundwater carries it over five years.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="lab">Open Spill Lab →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem" data-tool-card="2">
            <button type="button" class="home-do-thumb-btn" data-home-focus="flow3d" aria-label="Open 3D Current Groundwater Flow tool">
              <img class="home-do-thumb-img" src="./media/card_flow3d.png" alt="Animated 3-level 2026 groundwater flow streamlines across Jackson Hole" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">3. 3D Flow · Three Depths</span>
              <h3 class="home-do-title">3D Current Groundwater Flow</h3>
              <p class="home-do-text">
                Watch animated groundwater currents across shallow (25 ft), domestic well (95 ft), and deep (320 ft) levels.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="flow3d">Open 3D Flow →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem" data-tool-card="3">
            <button type="button" class="home-do-thumb-btn" data-home-action="wells3d" aria-label="Open 3D Well Map tool">
              <img class="home-do-thumb-img" src="./media/card_wells3d.png" alt="3D subsurface view of Jackson Hole terrain, water table, and 5,847 local wells" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">4. 3D Subsurface · 5,847 Wells</span>
              <h3 class="home-do-title">3D Well Map</h3>
              <p class="home-do-text">
                Orbit Jackson Hole terrain in 3D to compare local well depths, water levels, and underground gravel layers.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="wells3d">Open 3D Well Map →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem" data-tool-card="4">
            <button type="button" class="home-do-thumb-btn" data-home-action="streamflow" aria-label="Open 10-Year Streamflow Timeline tool">
              <svg class="home-do-thumb-img" viewBox="0 0 320 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Paired horizontal bar chart comparing measured river flow against modeled groundwater and runoff across Snake River, Gros Ventre, Fish Creek, and Flat Creek">
                <rect width="320" height="200" fill="#f7f6f2"/>
                <rect x="0" y="0" width="320" height="32" fill="#f0eee7"/>
                <line x1="0" y1="32" x2="320" y2="32" stroke="#d8d5cd" stroke-width="1"/>
                <text x="16" y="20" fill="#2c5d7c" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.8">10-YEAR STREAMFLOW · 2016–2026</text>
                <text x="304" y="20" text-anchor="end" fill="#5a625e" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.6" font-weight="600">MEASURED vs MODELED</text>
                <rect x="16" y="42" width="288" height="142" rx="3" fill="#ffffff" stroke="#d8d5cd" stroke-width="1"/>
                <rect x="26" y="51" width="9" height="7" rx="1" fill="#2c5d7c"/>
                <text x="39" y="58" fill="#434a46" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.5" font-weight="600">Measured River Flow</text>
                <rect x="142" y="51" width="9" height="7" rx="1" fill="#a84a28"/>
                <text x="155" y="58" fill="#434a46" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.5" font-weight="600">Modeled GW + Runoff</text>
                <line x1="26" y1="65" x2="294" y2="65" stroke="#ebe8df" stroke-width="1"/>
                <text x="26" y="81" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="600">Snake (Flat)</text>
                <rect x="96" y="72" width="164" height="7" rx="1.5" fill="#2c5d7c"/>
                <rect x="96" y="81" width="158" height="7" rx="1.5" fill="#a84a28"/>
                <text x="292" y="83" text-anchor="end" fill="#5a625e" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2">8,420</text>
                <text x="26" y="109" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="600">Gros Ventre</text>
                <rect x="96" y="100" width="124" height="7" rx="1.5" fill="#2c5d7c"/>
                <rect x="96" y="109" width="118" height="7" rx="1.5" fill="#a84a28"/>
                <text x="292" y="111" text-anchor="end" fill="#5a625e" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2">1,490</text>
                <text x="26" y="137" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="600">Fish Creek</text>
                <rect x="96" y="128" width="146" height="7" rx="1.5" fill="#2c5d7c"/>
                <rect x="96" y="137" width="140" height="7" rx="1.5" fill="#a84a28"/>
                <text x="292" y="139" text-anchor="end" fill="#5a625e" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2">214</text>
                <text x="26" y="165" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="600">Flat Creek</text>
                <rect x="96" y="156" width="132" height="7" rx="1.5" fill="#2c5d7c"/>
                <rect x="96" y="165" width="128" height="7" rx="1.5" fill="#a84a28"/>
                <text x="292" y="167" text-anchor="end" fill="#5a625e" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2">64</text>
              </svg>
            </button>
            <div class="home-do-body">
              <span class="home-do-step">5. Rivers · 2016–2026</span>
              <h3 class="home-do-title">10-Year Streamflow Timeline</h3>
              <p class="home-do-text">
                Compare ten years of measured river flows against modeled groundwater exchange across six valley rivers and creeks.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="streamflow">Open Streamflow Timeline →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem" data-tool-card="5">
            <button type="button" class="home-do-thumb-btn" data-home-action="wastewater" aria-label="Open Wastewater and Septic Polygons tool">
              <svg class="home-do-thumb-img" viewBox="0 0 320 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Parcel map showing buried septic, raised leachfields, public sewer, and unmapped homes outside the 2018 Teton County survey">
                <rect width="320" height="200" fill="#f7f6f2"/>
                <rect x="0" y="0" width="320" height="32" fill="#f0eee7"/>
                <line x1="0" y1="32" x2="320" y2="32" stroke="#d8d5cd" stroke-width="1"/>
                <text x="16" y="20" fill="#2c5d7c" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.8">WASTEWATER POLYGONS · 12,334 PARCELS</text>
                <text x="304" y="20" text-anchor="end" fill="#a84a28" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="700">GAP AUDIT</text>
                <rect x="16" y="42" width="288" height="142" rx="3" fill="#ffffff" stroke="#d8d5cd" stroke-width="1"/>
                <path d="M168 42 C164 78, 152 108, 146 140 C142 160, 140 172, 138 184" fill="none" stroke="#9dbbd0" stroke-width="6" stroke-linecap="round" opacity="0.55"/>
                <polygon points="34,54 78,54 84,82 34,82" fill="#a84a28" fill-opacity="0.62" stroke="#7d3419" stroke-width="1"/>
                <polygon points="84,54 128,54 126,82 84,82" fill="#9e6b24" fill-opacity="0.68" stroke="#6e4814" stroke-width="1"/>
                <polygon points="34,86 78,86 74,116 34,116" fill="#9e6b24" fill-opacity="0.68" stroke="#6e4814" stroke-width="1"/>
                <polygon points="82,86 124,86 118,116 78,116" fill="#4a6b53" fill-opacity="0.7" stroke="#2f4936" stroke-width="1"/>
                <polygon points="34,120 82,120 78,148 34,148" fill="#a84a28" fill-opacity="0.62" stroke="#7d3419" stroke-width="1"/>
                <polygon points="86,120 132,120 128,148 82,148" fill="#7c6d5c" fill-opacity="0.58" stroke="#4c4135" stroke-width="1"/>
                <polygon points="184,54 234,54 234,84 180,84" fill="#2c5d7c" fill-opacity="0.38" stroke="#1d4158" stroke-width="1"/>
                <polygon points="238,54 288,54 288,84 238,84" fill="#2c5d7c" fill-opacity="0.38" stroke="#1d4158" stroke-width="1"/>
                <polygon points="178,88 228,88 226,118 174,118" fill="#2c5d7c" fill-opacity="0.38" stroke="#1d4158" stroke-width="1"/>
                <polygon points="232,88 288,88 288,118 230,118" fill="#c5bfb2" fill-opacity="0.45" stroke="#8a8376" stroke-width="1" stroke-dasharray="3 2"/>
                <polygon points="170,122 222,122 220,148 166,148" fill="#a84a28" fill-opacity="0.62" stroke="#7d3419" stroke-width="1"/>
                <polygon points="226,122 288,122 288,148 224,148" fill="#6b5b73" fill-opacity="0.66" stroke="#483c4f" stroke-width="1"/>
                <circle cx="250" cy="102" r="4.2" fill="#a84a28" stroke="#1d2320" stroke-width="1.2"/>
                <circle cx="268" cy="105" r="4.2" fill="#a84a28" stroke="#1d2320" stroke-width="1.2"/>
                <circle cx="144" cy="68" r="4" fill="#a84a28" stroke="#1d2320" stroke-width="1.2"/>
                <rect x="24" y="156" width="272" height="22" rx="2" fill="#f7f6f2" stroke="#e2dfd7" stroke-width="1"/>
                <rect x="32" y="164" width="8" height="7" rx="1" fill="#a84a28"/>
                <text x="44" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8" font-weight="600">Buried</text>
                <rect x="82" y="164" width="8" height="7" rx="1" fill="#9e6b24"/>
                <text x="94" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8" font-weight="600">Raised</text>
                <rect x="132" y="164" width="8" height="7" rx="1" fill="#2c5d7c" fill-opacity="0.6"/>
                <text x="144" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8" font-weight="600">Sewer</text>
                <circle cx="185" cy="167.5" r="3.5" fill="#a84a28" stroke="#1d2320" stroke-width="1"/>
                <text x="193" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8" font-weight="600">1,233 Outside-Box</text>
              </svg>
            </button>
            <div class="home-do-body">
              <span class="home-do-step">6. Septic Map · 12,334 Parcels</span>
              <h3 class="home-do-title">Wastewater &amp; Septic Polygons</h3>
              <p class="home-do-text">
                Inspect buried septic systems, raised leachfields, sewered neighborhoods, and unmapped homes across nine local communities.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="wastewater">Open Septic Map →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem" data-tool-card="6">
            <button type="button" class="home-do-thumb-btn" data-home-action="testing-targets" aria-label="Open Priority Well Testing Map tool">
              <svg class="home-do-thumb-img" viewBox="0 0 320 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Interactive map of 70 ranked 1 km priority well testing corridors across West Bank, PFAS plume edge, nitrate, and water-table uncertainty">
                <rect width="320" height="200" fill="#f7f6f2"/>
                <rect x="0" y="0" width="320" height="32" fill="#f0eee7"/>
                <line x1="0" y1="32" x2="320" y2="32" stroke="#d8d5cd" stroke-width="1"/>
                <text x="16" y="20" fill="#2c5d7c" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.8">PRIORITY WELL TESTING · 70 CORRIDORS</text>
                <text x="304" y="20" text-anchor="end" fill="#a84a28" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.6" font-weight="700">HIGH IMPACT</text>
                <rect x="16" y="42" width="288" height="142" rx="3" fill="#ffffff" stroke="#d8d5cd" stroke-width="1"/>
                <path d="M188 42 C176 74, 152 104, 146 138 C142 158, 138 172, 135 184" fill="none" stroke="#9dbbd0" stroke-width="6" stroke-linecap="round" opacity="0.55"/>
                <ellipse cx="164" cy="94" rx="28" ry="44" transform="rotate(18 164 94)" fill="#2c5d7c" fill-opacity="0.16"/>
                <ellipse cx="96" cy="116" rx="26" ry="18" fill="#9e6b24" fill-opacity="0.18"/>
                <ellipse cx="222" cy="136" rx="30" ry="18" fill="#4a6b53" fill-opacity="0.16"/>
                <rect x="134" y="66" width="24" height="24" fill="#a84a28" fill-opacity="0.34" stroke="#6f2513" stroke-width="1.6"/>
                <circle cx="146" cy="78" r="7.5" fill="#a84a28"/><text x="146" y="81" text-anchor="middle" fill="#ffffff" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2" font-weight="700">1</text>
                <rect x="116" y="88" width="24" height="24" fill="#2c5d7c" fill-opacity="0.30" stroke="#18394f" stroke-width="1.5"/>
                <circle cx="128" cy="100" r="7.5" fill="#2c5d7c"/><text x="128" y="103" text-anchor="middle" fill="#ffffff" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2" font-weight="700">2</text>
                <rect x="78" y="104" width="24" height="24" fill="#9e6b24" fill-opacity="0.30" stroke="#684412" stroke-width="1.5"/>
                <circle cx="90" cy="116" r="7.5" fill="#9e6b24"/><text x="90" y="119" text-anchor="middle" fill="#ffffff" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2" font-weight="700">1</text>
                <rect x="210" y="120" width="24" height="24" fill="#4a6b53" fill-opacity="0.30" stroke="#2d4534" stroke-width="1.5"/>
                <circle cx="222" cy="132" r="7.5" fill="#4a6b53"/><text x="222" y="135" text-anchor="middle" fill="#ffffff" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.2" font-weight="700">1</text>
                <rect x="24" y="156" width="272" height="22" rx="2" fill="#f7f6f2" stroke="#e2dfd7" stroke-width="1"/>
                <rect x="31" y="164" width="8" height="7" rx="1" fill="#a84a28"/>
                <text x="43" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">West Bank</text>
                <rect x="96" y="164" width="8" height="7" rx="1" fill="#2c5d7c"/>
                <text x="108" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">Plume Edge</text>
                <rect x="164" y="164" width="8" height="7" rx="1" fill="#9e6b24"/>
                <text x="176" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">Nitrate</text>
                <rect x="216" y="164" width="8" height="7" rx="1" fill="#4a6b53"/>
                <text x="228" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">Water Table</text>
              </svg>
            </button>
            <div class="home-do-body">
              <span class="home-do-step">7. High-Impact Corridors</span>
              <h3 class="home-do-title">Priority Well Testing Map</h3>
              <p class="home-do-text">
                See which 70 valley corridors gain the most clarity from a single new private well water test.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="testing-targets">Open Priority Testing Map →</button>
              </div>
            </div>
          </article>
        </div>
      </section>

      <!-- BAND 2B: Valley Water Stories (4-column desktop grid, zero clipping) -->
      <section class="home-section" aria-labelledby="home-stories-heading">
        <div class="home-section-head">
          <h2 id="home-stories-heading" class="home-section-title">Valley Water Stories</h2>
          <span class="home-shelf-swipe-hint mobile-only" aria-hidden="true">Swipe →</span>
          <p class="home-section-sub">Guided walkthroughs of major Teton County groundwater events</p>
        </div>
        <div class="home-stories-grid" role="list" aria-label="Valley water stories">
          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="pfas" aria-label="Open Airport PFAS Plume story">
              <img class="home-do-thumb-img" src="./media/card_pfas.png" alt="2026 Airport PFAS groundwater plume from Jackson Hole Airport past West Gros Ventre Butte" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">PFAS · 1979–2036</span>
              <h3 class="home-do-title">Airport PFAS Plume</h3>
              <p class="home-do-text">
                Step through six eras showing how airport firefighting foam moved south past West Gros Ventre Butte.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="pfas">Open PFAS Story →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="pubplace" aria-label="Open South Park and Pub Place story">
              <img class="home-do-thumb-img" src="./media/card_pubplace.png" alt="2026 Pub Place nitrate and treatment lagoon ammonia plumes in South Park" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Nitrate &amp; Ammonia · 1990–2036</span>
              <h3 class="home-do-title">South Park &amp; Pub Place</h3>
              <p class="home-do-text">
                Follow South Highway 89 septic nitrate, treatment lagoon seepage, wetland filtering, and 2036 recovery.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="pubplace">Open South Park Story →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="hoback" aria-label="Open Hoback Junction Nitrates story">
              <img class="home-do-thumb-img" src="./media/card_hoback.png" alt="2026 Hoback Junction alluvial bench nitrate plume above the Snake River" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Nitrate · 1975–2036</span>
              <h3 class="home-do-title">Hoback Junction Nitrates</h3>
              <p class="home-do-text">
                See how roughly 213 unsewered lots concentrate nitrate on a thin gravel terrace, and how sewers cut peaks.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="hoback">Open Hoback Story →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="mogul" aria-label="Open Downtown Jackson Benzene story">
              <img class="home-do-thumb-img" src="./media/card_mogul.png" alt="2026 Downtown Jackson North Cache benzene plume terminating at Flat Creek" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Benzene · 1986–2026</span>
              <h3 class="home-do-title">Downtown Jackson Benzene</h3>
              <p class="home-do-text">
                Follow the 1986 North Cache fuel leak to Flat Creek and see how construction dewatering pulls its path.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="mogul">Open Benzene Story →</button>
              </div>
            </div>
          </article>
        </div>
      </section>

      <!-- BAND 3: Community Action (2-Column Strip) -->
      <section class="home-action-grid" aria-label="Community well testing and data contribution">
        <article class="home-action-card">
          <p class="home-action-kicker">FOR WELL OWNERS &amp; RESIDENTS</p>
          <h2 class="home-action-title">Do You Qualify for a Free Water Test?</h2>
          <p class="home-action-desc">
            Answer two quick questions and click your neighborhood on the map to see free vouchers, $20–$50 local testing kits, and certified labs.
          </p>
          <div class="home-action-btns">
            <button type="button" class="home-btn-primary" data-home-action="well-testing">
              Check Free Well Testing →
            </button>
          </div>
        </article>

        <article id="home-contribute-card" class="home-action-card home-action-card-contribute" aria-labelledby="home-contribute-heading">
          <p class="home-action-kicker">COMMUNITY SCIENCE · ZERO NAMES PUBLISHED</p>
          <h2 id="home-contribute-heading" class="home-action-title">Already Tested Your Well? Share Your Results</h2>
          <p class="home-action-desc">
            Have a private well water test (nitrate, PFAS, benzene, bacteria, or metals)? Submit your lab report, approximate location, and well depth if known to
            <a href="mailto:will@cornsnow.com?subject=Teton%20County%20Well%20Test%20Data">will@cornsnow.com</a>.
            Personal names and exact street addresses are never published.
          </p>
          <div class="home-action-btns">
            <a class="home-btn-primary" href="mailto:will@cornsnow.com?subject=Teton%20County%20Well%20Test%20Data" style="text-decoration:none;">
              Email Well Data →
            </a>
            <button type="button" class="btn-link" data-home-action="testing-targets">
              See where tests help most →
            </button>
          </div>
        </article>
      </section>

      <!-- BAND 4: Under the Hood: Technical Deep Dive -->
      <section class="home-tech-section" aria-labelledby="home-tech-heading">
        <div class="home-tech-header">
          <p class="home-tech-kicker">FOR HYDROGEOLOGISTS, PLANNERS &amp; RESEARCHERS</p>
          <h2 id="home-tech-heading" class="home-tech-heading">Under the Hood: Science, Validation &amp; Open Data</h2>
        </div>

        <div class="home-tech-grid">
          <article class="home-tech-card">
            <span class="home-do-step">PHYSICS &amp; METHODS</span>
            <h3 class="home-tech-title">How the Model Works</h3>
            <p class="home-tech-text">
              Plain-English and technical walkthrough of the 6-layer aquifer grid, velocity streamlines, transport assumptions, and glossary.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-wiki="how-it-works">Read Explainer →</button>
            </div>
          </article>

          <article class="home-tech-card">
            <span class="home-do-step">BLIND HOLDOUTS · 64-MEMBER ENSEMBLE</span>
            <h3 class="home-tech-title">How We Test Accuracy</h3>
            <p class="home-tech-text">
              Inspect 5 blind test layers, M8a vs. M7 ablation scorecard (5.55 ft WSEO / 5.57 ft USGS MedAE), and 13 uncertainty maps.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="model-testing">Open Validation →</button>
            </div>
          </article>

          <article class="home-tech-card">
            <span class="home-do-step">OPEN DATA INVENTORY · ZERO PII</span>
            <h3 class="home-tech-title">Data Sources (25 Datasets)</h3>
            <p class="home-tech-text">
              Browse every USGS, WDEQ, WSEO, PRISM, EPA, and Teton County dataset with file sizes, provenance, and model roles.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="data-sources">Browse Catalog →</button>
            </div>
          </article>

          <article class="home-tech-card">
            <span class="home-do-step">W.S. § 16-4-201 · 68 RISKS</span>
            <h3 class="home-tech-title">Public Records &amp; Risks Wiki</h3>
            <p class="home-tech-text">
              Copy-ready Wyoming Public Records Act templates, watershed briefings, and 68 cataloged groundwater risks.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-wiki="records">Open Wiki &amp; Records →</button>
            </div>
          </article>
        </div>
      </section>

      <footer class="home-data-footer" aria-label="Data sources and accuracy status">
        <p class="home-data-footer-label">Data Sources</p>
        <div class="home-data-cols">
          <div>
            <h3 class="home-data-col-title">Wells &amp; Water Samples</h3>
            <ul class="home-data-bullets">
              <li><strong>${esc(metrics.wellsText)}</strong> (WSEO permits with drill dates, depths, static water levels &amp; completion logs, 1915–2026).</li>
              <li><strong>645 water quality stations</strong> with <strong>5,292 lab sample records</strong> from USGS, WDEQ, EPA, and local monitoring via WQP.</li>
              <li><strong>465 WSGS mapped springs</strong>, <strong>177 USGS groundwater observation wells</strong>, and <strong>12 USGS NWIS stream gauges</strong> (1915–2026).</li>
            </ul>
          </div>
          <div>
            <h3 class="home-data-col-title">Regulatory Sites &amp; Geology</h3>
            <ul class="home-data-bullets">
              <li><strong>128 public-record regulatory sites</strong> (${esc(metrics.sitesText)}; ${esc(metrics.sitesSub)}, plus JAC AFFF PFAS) and <strong>5 WDEQ 303(d) impaired streams</strong>.</li>
              <li><strong>2,271 Teton County septic &amp; sewer records</strong> (Teton County GIS &amp; WDEQ permits) plus Teton County parcel &amp; road geometry (zero owner PII).</li>
              <li><strong>WSGS 1:24k &amp; 1:100k geology maps</strong>, <strong>881 Quaternary faults</strong>, <strong>34 aquifer units</strong>, <strong>1,725 landslides</strong>, and <strong>USGS 10 m 3DEP elevation</strong>.</li>
            </ul>
          </div>
          <div>
            <h3 class="home-data-col-title">Climate, Streams &amp; Reports</h3>
            <ul class="home-data-bullets">
              <li><strong>PRISM 800 m 30-year climate normals</strong> (Oregon State, 1991–2020), <strong>4 NRCS SNOTEL snowpack stations</strong>, and <strong>Open-Meteo ERA5</strong> daily weather (1979–2026).</li>
              <li><strong>USGS National Hydrography Dataset (NHD)</strong> valley rivers, spring creeks, and mountain tributaries.</li>
              <li><strong>36 primary agency &amp; technical reports</strong> (USGS hydrogeologic studies, WDEQ site investigations, JAC PFAS reports, and TCD / POWJH watershed plans).</li>
            </ul>
          </div>
        </div>
        <p class="home-accuracy-note">
          <strong>Accuracy &amp; data status:</strong> Every layer separates public regulatory records from screening estimates
          (unsewered septic buildout, turf/ag loading). The model is largely untested against local private well tests and
          should be read as <strong>directionally accurate</strong> rather than a substitute for sampling your own well.
          Adding local private well test results (concentration, depth, and approximate location) and agency monitoring logs
          is the fastest way to calibrate and improve accuracy into the strongest predictive groundwater tool for Teton County.
        </p>
        <div class="home-data-footer-links">
          <button type="button" class="btn-link" data-home-action="data-sources">Full Data Sources &amp; Sizes →</button>
          <button type="button" class="btn-link" data-home-wiki="methodology">Model Assumptions &amp; Calibration →</button>
          <button type="button" class="btn-link" data-home-wiki="records">Public Records &amp; Well Data Needed →</button>
          <button type="button" class="btn-link" data-home-action="browse-wiki">Research Wiki →</button>
        </div>
        <p class="home-license-line">
          Open source &amp; open data under the <a href="https://github.com/wroscoe/teton_water_model/blob/main/LICENSE" target="_blank" rel="noopener">MIT License</a> &middot; <a href="https://github.com/wroscoe/teton_water_model" target="_blank" rel="noopener">github.com/wroscoe/teton_water_model</a>
        </p>
      </footer>
    </div>
  `;

  // Graceful image fallback on hero preview and tool/story thumbnails
  const attachMissingImgHandler = (img, wrapSelector) => {
    if (!img) return;
    img.addEventListener("error", () => {
      const wrap = img.closest(wrapSelector);
      if (!wrap || wrap.classList.contains("is-missing")) return;
      wrap.classList.add("is-missing");
      img.style.display = "none";
      const note = document.createElement("div");
      note.className = "home-story-missing-note";
      note.textContent = "Preview image hosted with the static media bundle (excluded from code-only preview).";
      wrap.appendChild(note);
    });
  };
  attachMissingImgHandler(rootEl.querySelector("#home-preview-img"), ".home-preview-stage-btn");
  rootEl.querySelectorAll(".home-do-thumb-img").forEach((img) => {
    if (img.tagName.toLowerCase() === "img") {
      attachMissingImgHandler(img, ".home-do-thumb-btn");
    }
  });

  // Hero 3-tab interactive preview switcher
  const previewTabs = Array.from(rootEl.querySelectorAll("button[data-hero-tab]"));
  const previewStage = rootEl.querySelector("#home-preview-stage");
  const previewImg = rootEl.querySelector("#home-preview-img");
  const previewCaption = rootEl.querySelector("#home-preview-caption");
  const previewAction = rootEl.querySelector("#home-preview-action");

  const selectHeroPreview = (previewId) => {
    const item = HERO_PREVIEWS.find((p) => p.id === previewId) || HERO_PREVIEWS[0];
    previewTabs.forEach((btn) => {
      const active = btn.getAttribute("data-hero-tab") === item.id;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    if (previewStage) {
      previewStage.setAttribute("data-home-focus", item.focus);
      previewStage.setAttribute("aria-label", item.actionLabel);
      previewStage.classList.remove("is-missing");
      previewStage.querySelectorAll(".home-story-missing-note").forEach((n) => n.remove());
    }
    if (previewImg) {
      previewImg.style.display = "";
      previewImg.src = item.image;
      previewImg.alt = item.alt;
    }
    if (previewCaption) previewCaption.textContent = item.caption;
    if (previewAction) {
      previewAction.textContent = item.actionLabel;
      previewAction.setAttribute("data-home-focus", item.focus);
    }
  };

  previewTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      selectHeroPreview(btn.getAttribute("data-hero-tab"));
    });
  });

  // Clean up any previous tools-shelf auto-scroll loop before re-initializing
  if (typeof rootEl._cleanupShelfAutoScroll === "function") {
    rootEl._cleanupShelfAutoScroll();
    rootEl._cleanupShelfAutoScroll = null;
  }

  // Band 2A: Tools shelf jump pills, prev/next, pause/resume, show-all-7 & gentle auto-scroll
  const toolsShelf = rootEl.querySelector("#home-tools-shelf");
  const toolPills = Array.from(rootEl.querySelectorAll("button[data-tool-jump]"));
  const toolCards = Array.from(rootEl.querySelectorAll("article[data-tool-card]"));
  const btnPrev = rootEl.querySelector("#btn-home-shelf-prev");
  const btnNext = rootEl.querySelector("#btn-home-shelf-next");
  const btnPause = rootEl.querySelector("#btn-home-shelf-pause");
  const btnExpand = rootEl.querySelector("#btn-home-shelf-expand");

  const prefersReducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let activeToolIdx = 0;
  let userPaused = prefersReducedMotion;
  let isExpanded = false;
  let highlightTimer = null;

  const setActiveToolPill = (idx) => {
    activeToolIdx = Math.max(0, Math.min(toolCards.length - 1, idx));
    toolPills.forEach((p, i) => p.classList.toggle("is-active", i === activeToolIdx));
  };

  const syncPauseBtn = () => {
    if (!btnPause) return;
    btnPause.setAttribute("aria-pressed", String(userPaused));
    btnPause.textContent = userPaused ? "Resume" : "Pause";
  };
  syncPauseBtn();

  const shelfState = {
    el: toolsShelf,
    speedPxSec: 18,
    dir: 1,
    pos: toolsShelf?.scrollLeft || 0,
    hovered: false,
    focused: false,
    pauseUntil: (typeof performance !== "undefined" ? performance.now() : 0) + 1800,
  };

  const pauseAutoScrollFor = (ms) => {
    if (typeof performance !== "undefined") {
      shelfState.pauseUntil = Math.max(shelfState.pauseUntil, performance.now() + ms);
    }
    toolsShelf?.classList.remove("is-autoscrolling");
  };

  const scrollToToolCard = (idx, { pauseMs = 12000 } = {}) => {
    const clamped = Math.max(0, Math.min(toolCards.length - 1, idx));
    setActiveToolPill(clamped);
    pauseAutoScrollFor(pauseMs);
    const card = toolCards[clamped];
    if (!card || !toolsShelf) return;

    toolCards.forEach((c) => c.classList.remove("is-highlighted"));
    card.classList.add("is-highlighted");
    if (highlightTimer) clearTimeout(highlightTimer);
    highlightTimer = setTimeout(() => card.classList.remove("is-highlighted"), 1800);

    if (isExpanded) {
      card.scrollIntoView({ behavior: prefersReducedMotion ? "auto" : "smooth", block: "nearest" });
      return;
    }

    const targetLeft = Math.max(
      0,
      Math.min(
        toolsShelf.scrollWidth - toolsShelf.clientWidth,
        card.offsetLeft - Math.max(0, (toolsShelf.clientWidth - card.offsetWidth) / 2)
      )
    );
    shelfState.pos = targetLeft;
    toolsShelf.scrollTo({
      left: targetLeft,
      behavior: prefersReducedMotion ? "auto" : "smooth",
    });
  };

  toolPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const idx = Number(pill.getAttribute("data-tool-jump"));
      if (Number.isInteger(idx)) scrollToToolCard(idx, { pauseMs: 12000 });
    });
  });

  btnPrev?.addEventListener("click", () => {
    if (isExpanded) {
      scrollToToolCard((activeToolIdx - 1 + toolCards.length) % toolCards.length, { pauseMs: 12000 });
      return;
    }
    pauseAutoScrollFor(8000);
    if (!toolsShelf) return;
    const step = Math.max(260, toolsShelf.clientWidth * 0.65);
    const nextLeft = Math.max(0, toolsShelf.scrollLeft - step);
    shelfState.pos = nextLeft;
    toolsShelf.scrollTo({ left: nextLeft, behavior: prefersReducedMotion ? "auto" : "smooth" });
    setActiveToolPill(Math.max(0, activeToolIdx - 1));
  });

  btnNext?.addEventListener("click", () => {
    if (isExpanded) {
      scrollToToolCard((activeToolIdx + 1) % toolCards.length, { pauseMs: 12000 });
      return;
    }
    pauseAutoScrollFor(8000);
    if (!toolsShelf) return;
    const step = Math.max(260, toolsShelf.clientWidth * 0.65);
    const maxScroll = Math.max(0, toolsShelf.scrollWidth - toolsShelf.clientWidth);
    const nextLeft = Math.min(maxScroll, toolsShelf.scrollLeft + step);
    shelfState.pos = nextLeft;
    toolsShelf.scrollTo({ left: nextLeft, behavior: prefersReducedMotion ? "auto" : "smooth" });
    setActiveToolPill(Math.min(toolCards.length - 1, activeToolIdx + 1));
  });

  btnPause?.addEventListener("click", () => {
    userPaused = !userPaused;
    syncPauseBtn();
    if (userPaused) {
      toolsShelf?.classList.remove("is-autoscrolling");
    } else if (toolsShelf) {
      shelfState.pos = toolsShelf.scrollLeft;
      shelfState.pauseUntil = performance.now() + 250;
    }
  });

  btnExpand?.addEventListener("click", () => {
    isExpanded = !isExpanded;
    toolsShelf?.classList.toggle("is-expanded-grid", isExpanded);
    btnExpand.setAttribute("aria-expanded", String(isExpanded));
    btnExpand.textContent = isExpanded ? "Carousel" : "Show all 7";
    if (isExpanded) {
      toolsShelf?.classList.remove("is-autoscrolling");
    } else if (toolsShelf) {
      shelfState.pos = toolsShelf.scrollLeft;
      pauseAutoScrollFor(1200);
    }
  });

  if (
    toolsShelf &&
    !prefersReducedMotion &&
    typeof window !== "undefined" &&
    typeof window.requestAnimationFrame === "function"
  ) {
    const onEnter = () => {
      shelfState.hovered = true;
      toolsShelf.classList.remove("is-autoscrolling");
    };
    const onLeave = () => {
      shelfState.hovered = false;
      shelfState.pos = toolsShelf.scrollLeft;
      pauseAutoScrollFor(700);
    };
    const onFocusIn = () => {
      shelfState.focused = true;
      toolsShelf.classList.remove("is-autoscrolling");
    };
    const onFocusOut = () => {
      shelfState.focused = false;
      shelfState.pos = toolsShelf.scrollLeft;
      pauseAutoScrollFor(900);
    };
    const onUserScroll = () => {
      shelfState.pos = toolsShelf.scrollLeft;
      pauseAutoScrollFor(4500);
    };

    toolsShelf.addEventListener("pointerenter", onEnter);
    toolsShelf.addEventListener("pointerleave", onLeave);
    toolsShelf.addEventListener("focusin", onFocusIn);
    toolsShelf.addEventListener("focusout", onFocusOut);
    toolsShelf.addEventListener("touchstart", onUserScroll, { passive: true });
    toolsShelf.addEventListener("pointerdown", onUserScroll, { passive: true });
    toolsShelf.addEventListener("wheel", onUserScroll, { passive: true });

    let rafId = 0;
    let lastTs = 0;
    const tick = (now) => {
      rafId = window.requestAnimationFrame(tick);
      if (!lastTs) {
        lastTs = now;
        return;
      }
      const dt = Math.min((now - lastTs) / 1000, 0.1);
      lastTs = now;
      if (document.hidden || rootEl.offsetParent === null) return;
      if (isExpanded || userPaused) {
        toolsShelf.classList.remove("is-autoscrolling");
        return;
      }
      const maxScroll = toolsShelf.scrollWidth - toolsShelf.clientWidth;
      if (maxScroll <= 2) {
        toolsShelf.classList.remove("is-autoscrolling");
        return;
      }
      if (shelfState.hovered || shelfState.focused || now < shelfState.pauseUntil) {
        shelfState.pos = toolsShelf.scrollLeft;
        return;
      }
      toolsShelf.classList.add("is-autoscrolling");
      if (Math.abs(toolsShelf.scrollLeft - shelfState.pos) > 3) {
        shelfState.pos = toolsShelf.scrollLeft;
      }
      shelfState.pos += shelfState.dir * shelfState.speedPxSec * dt;
      if (shelfState.pos >= maxScroll) {
        shelfState.pos = maxScroll;
        shelfState.dir = -1;
        shelfState.pauseUntil = now + 2600;
      } else if (shelfState.pos <= 0) {
        shelfState.pos = 0;
        shelfState.dir = 1;
        shelfState.pauseUntil = now + 2600;
      }
      toolsShelf.scrollLeft = shelfState.pos;
    };
    rafId = window.requestAnimationFrame(tick);

    rootEl._cleanupShelfAutoScroll = () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      if (highlightTimer) clearTimeout(highlightTimer);
      toolsShelf.removeEventListener("pointerenter", onEnter);
      toolsShelf.removeEventListener("pointerleave", onLeave);
      toolsShelf.removeEventListener("focusin", onFocusIn);
      toolsShelf.removeEventListener("focusout", onFocusOut);
      toolsShelf.removeEventListener("touchstart", onUserScroll);
      toolsShelf.removeEventListener("pointerdown", onUserScroll);
      toolsShelf.removeEventListener("wheel", onUserScroll);
      toolsShelf.classList.remove("is-autoscrolling");
    };
  }

  // Event delegation for navigation buttons
  rootEl.onclick = (ev) => {
    const target = ev.target.closest?.("button");
    if (!target) return;

    const action = target.getAttribute("data-home-action");
    if (action === "explore-all") {
      if (typeof onOpenExplore === "function") onOpenExplore({});
      return;
    }
    if (action === "wells3d") {
      if (typeof onOpenWells3D === "function") onOpenWells3D();
      return;
    }
    if (action === "browse-wiki") {
      if (typeof onOpenWiki === "function") onOpenWiki("how-it-works");
      return;
    }
    if (action === "well-testing") {
      if (typeof onOpenWellTesting === "function") onOpenWellTesting();
      return;
    }
    if (action === "data-sources") {
      if (typeof onOpenDataSources === "function") onOpenDataSources();
      else if (typeof window !== "undefined") window.location.hash = "#data-sources";
      return;
    }
    if (action === "model-testing") {
      if (typeof onOpenModelTesting === "function") onOpenModelTesting();
      else if (typeof window !== "undefined") window.location.hash = "#model-testing";
      return;
    }
    if (action === "testing-targets") {
      if (typeof onOpenTestingTargets === "function") onOpenTestingTargets();
      else if (typeof window !== "undefined") window.location.hash = "#testing-targets";
      return;
    }
    if (action === "streamflow") {
      if (typeof onOpenStreamflow === "function") onOpenStreamflow();
      else if (typeof window !== "undefined") window.location.hash = "#streamflow";
      return;
    }
    if (action === "wastewater") {
      if (typeof onOpenWastewater === "function") onOpenWastewater();
      else if (typeof window !== "undefined") window.location.hash = "#wastewater";
      return;
    }

    const focusPage = target.getAttribute("data-home-focus");
    if (focusPage) {
      if (typeof onOpenFocusView === "function") onOpenFocusView(focusPage);
      return;
    }

    const wikiSec = target.getAttribute("data-home-wiki");
    if (wikiSec) {
      if (typeof onOpenWiki === "function") onOpenWiki(wikiSec);
    }
  };
}
