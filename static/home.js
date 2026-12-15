// Home Page for Teton County Water Explorer (Tufte warm-paper editorial style)

import { esc, fmtNum } from "./shared.js";

const HOME_STYLE_ID = "neon-editorial-home-styles";

function ensureHomeStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(HOME_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = HOME_STYLE_ID;
  style.textContent = `
    :where(.home-page) {
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 20px 64px 20px;
      color: var(--ink);
    }
    :where(.home-hero) {
      padding-bottom: 22px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 22px;
    }
    :where(.home-kicker) {
      margin: 0 0 8px 0;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--river);
    }
    :where(.home-title) {
      margin: 0 0 10px 0;
      font-size: clamp(26px, 3.6vw, 36px);
      font-weight: 650;
      letter-spacing: -0.02em;
      line-height: 1.14;
      color: var(--ink);
      text-wrap: balance;
    }
    :where(.home-lead) {
      margin: 0 0 12px 0;
      max-width: 72ch;
      font-size: 15px;
      line-height: 1.58;
      color: var(--ink-secondary);
    }
    :where(.home-proposal-note) {
      margin: 0 0 18px 0;
      padding: 11px 14px;
      max-width: 74ch;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--amber);
      border-radius: var(--radius);
      font-size: 13.4px;
      line-height: 1.54;
      color: var(--ink-secondary);
    }
    :where(.home-proposal-note strong) {
      color: var(--ink);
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
    :where(.home-cta-row) {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    .home-btn-primary {
      background: var(--river);
      border: 1px solid var(--river);
      border-radius: var(--radius);
      color: #ffffff;
      padding: 8px 15px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease;
    }
    .home-btn-primary:hover {
      background: #234c66;
      border-color: #234c66;
      color: #ffffff;
    }
    .home-btn-secondary {
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius);
      color: var(--ink);
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease;
    }
    .home-btn-secondary:hover {
      background: var(--surface-subtle);
      border-color: var(--river);
      color: var(--river);
    }
    :where(.home-kpi-strip) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 28px;
    }
    :where(.home-kpi-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 2px solid var(--river);
      border-radius: var(--radius);
      padding: 12px 14px;
    }
    :where(.home-kpi-val) {
      font-size: 17px;
      font-weight: 700;
      line-height: 1.2;
      color: var(--ink);
      letter-spacing: -0.01em;
    }
    :where(.home-kpi-lbl) {
      margin-top: 4px;
      font-size: 11.8px;
      line-height: 1.38;
      color: var(--ink-muted);
    }
    :where(.home-section) {
      margin-bottom: 30px;
    }
    :where(.home-section-head) {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 14px;
    }
    :where(.home-section-title) {
      margin: 0;
      font-size: 15.5px;
      font-weight: 600;
      color: var(--ink);
    }
    :where(.home-section-sub) {
      margin: 0;
      font-size: 12.2px;
      color: var(--ink-muted);
    }
    :where(.home-highlights-grid) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    :where(.home-story-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    :where(.home-story-media) {
      position: relative;
      background: var(--surface-subtle);
      border-bottom: 1px solid var(--border);
      aspect-ratio: 16 / 10;
      overflow: hidden;
    }
    :where(.home-story-media.is-missing) {
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 16px;
      text-align: center;
      background: #efede7;
    }
    :where(.home-story-missing-note) {
      font-size: 11.8px;
      color: var(--ink-muted);
      line-height: 1.45;
      max-width: 28ch;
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
    :where(.home-story-img) {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    :where(.home-story-kicker-row) {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    :where(.home-story-tag) {
      display: inline-block;
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 2px;
      padding: 2px 7px;
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
      line-height: 1.3;
    }
    :where(.home-story-body) {
      padding: 12px 15px 14px 15px;
      display: flex;
      flex-direction: column;
      flex: 1;
      gap: 7px;
    }
    :where(.home-story-title) {
      margin: 0;
      font-size: 15.5px;
      font-weight: 650;
      line-height: 1.25;
      color: var(--ink);
    }
    :where(.home-story-desc) {
      margin: 0;
      font-size: 13px;
      line-height: 1.5;
      color: var(--ink-secondary);
      flex: 1;
    }
    :where(.home-story-actions) {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding-top: 6px;
      border-top: 1px solid var(--border);
      margin-top: 4px;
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
      flex: 0 0 calc((100% - 28px) / 3);
      min-width: 280px;
      scroll-snap-align: start;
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
      padding: 13px 15px 15px 15px;
      display: flex;
      flex-direction: column;
      gap: 7px;
      flex: 1;
    }
    :where(.home-do-step) {
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
    }
    :where(.home-do-title) {
      margin: 0;
      font-size: 14px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.3;
    }
    :where(.home-do-text) {
      margin: 0;
      font-size: 12.8px;
      line-height: 1.5;
      color: var(--ink-secondary);
      flex: 1;
    }
    :where(.home-do-foot) {
      margin-top: 4px;
    }
    :where(.home-contribute-card) {
      margin: 0 0 28px 0;
      padding: 15px 18px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--river);
      border-radius: var(--radius);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px 20px;
      flex-wrap: wrap;
    }
    :where(.home-contribute-text) {
      flex: 1 1 320px;
      min-width: 0;
    }
    :where(.home-contribute-title) {
      margin: 0 0 4px 0;
      font-size: 14.5px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.home-contribute-desc) {
      margin: 0;
      font-size: 12.8px;
      line-height: 1.5;
      color: var(--ink-secondary);
      max-width: 68ch;
    }
    :where(.home-contribute-desc a) {
      color: var(--river);
      font-weight: 600;
      text-decoration: underline;
      text-underline-offset: 2px;
    }
    :where(.home-contribute-actions) {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    :where(.home-data-footer) {
      margin-top: 28px;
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
    :where(.home-shelf-swipe-hint) {
      display: none;
    }
    @media (max-width: 900px) {
      :where(.home-kpi-strip) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.home-data-cols) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.home-card-shelf > .home-do-card) {
        flex: 0 0 min(320px, 84%);
        min-width: 260px;
      }
    }
    @media (max-width: 759px) {
      :where(.home-page) {
        padding: 14px 12px calc(44px + env(safe-area-inset-bottom, 0px)) 12px;
      }
      :where(.home-hero) {
        padding-bottom: 14px;
        margin-bottom: 16px;
      }
      :where(.home-kicker) {
        font-size: 10px;
        margin-bottom: 5px;
      }
      :where(.home-title) {
        font-size: 22px;
        margin-bottom: 7px;
      }
      :where(.home-lead) {
        font-size: 13.4px;
        line-height: 1.48;
        margin-bottom: 10px;
      }
      :where(.home-cta-row) {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
      }
      .home-btn-primary,
      .home-btn-secondary {
        min-height: 44px;
        padding: 8px 10px;
        font-size: 12.2px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        line-height: 1.25;
      }
      :where(.home-section) {
        margin-bottom: 22px;
      }
      :where(.home-section-head) {
        gap: 3px 10px;
        margin-bottom: 10px;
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
      :where(.home-card-shelf > .home-do-card) {
        flex: 0 0 78vw;
        min-width: 248px;
        max-width: 310px;
        scroll-snap-align: start;
      }
      :where(.home-do-body) {
        padding: 11px 13px 12px 13px;
        gap: 5px;
      }
      :where(.home-do-foot .btn-link),
      :where(.home-data-footer-links .btn-link) {
        display: inline-flex;
        align-items: center;
        min-height: 40px;
        padding: 6px 2px;
        font-size: 12.8px;
      }
      :where(.home-highlights-grid),
      :where(.home-data-cols) {
        grid-template-columns: 1fr;
      }
    }
    @media (max-width: 480px) {
      :where(.home-kpi-strip) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

const HIGHLIGHT_CARDS = [
  {
    id: "pfas",
    tag: "PFAS · 1979–2036",
    title: "Airport PFAS Plume (1979–2036)",
    image: "./media/jac_pfas_3way_2026_today.png",
    alt: "Jackson Hole Airport PFAS 3-way model comparison for 2026",
    summary:
      "Prototype 3D outwash transport past West Gros Ventre Butte checked against 11 JAC monitoring wells (USGS SIR 2013-5184), with airport-funded residential filtration keeping treated tap water at non-detect (ND).",
    exploreOpts: {
      contaminants: ["pfas"],
      focusArea: "all",
      center: [-110.755, 43.575],
      zoom: 12,
    },
    focusStory: "pfas",
  },
  {
    id: "fish-creek",
    tag: "Nitrate · West Bank",
    title: "West Bank & Fish Creek Nitrogen",
    image: "./media/fish_creek_n_2026.png",
    alt: "West Bank and Fish Creek 3D groundwater nitrogen concentration map for 2026",
    summary:
      "Example source-tagged nitrogen model separating TVWSD and APWSD Class V UICs, 30 years of unsewered septic buildout, golf and residential lawn loading, and a hypothetical 2036 mitigation scenario.",
    exploreOpts: {
      contaminants: ["nitrate"],
      focusArea: "fish_creek",
    },
  },
  {
    id: "south-park",
    tag: "Nitrate & NH₃ · South Park",
    title: "South Park Nitrate & WWTP Ammonia",
    image: "./media/south_park_n_2026.png",
    alt: "South Park nitrate and WWTP ammonia 3D groundwater model for 2026",
    summary:
      "Directional scenario of the Pub Place nitrate climb (2.45 → 14.8 mg/L raw groundwater), clay/GCL-lined Town WWTP lagoon ammonia seepage (unverified liner integrity) and nitrification, contrasted with the sewered Rafter J control corridor.",
    exploreOpts: {
      contaminants: ["nitrate", "ammonia"],
      focusArea: "flat_creek",
    },
  },
  {
    id: "jackson-benzene",
    tag: "Benzene · Downtown Jackson",
    title: "Downtown Jackson Benzene & Dewatering",
    image: "./media/jackson_benzene_dewater_2026.png",
    alt: "Downtown Jackson 10 m benzene plume and active construction dewatering model for 2026",
    summary:
      "Site-scale 10 m screening model of the 375 N. Cache St. (WDEQ 0-003436) residual smear zone (230 m ambient reach stopping at Flat Creek; West Snow King Well ND <0.5 ppb), Wilson Gas (Resolved 2024), and 150–400 GPM construction dewatering capture.",
    exploreOpts: {
      contaminants: ["benzene"],
      focusArea: "jackson",
    },
  },
];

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

  rootEl.innerHTML = `
    <div class="home-page">
      <header class="home-hero">
        <p class="home-kicker">DEMO &amp; PROPOSAL · LIVE TETON COUNTY GROUNDWATER MAP</p>
        <h1 class="home-title">Teton County Water Explorer</h1>
        <p class="home-lead">
          This site is a working demo and proposal for building a live, public 3D groundwater map of Teton County.
          It pairs public WDEQ, EPA, USGS, and WSEO records with a 6-layer groundwater flow and contaminant transport
          prototype to show the features a live community tool could offer: interactive groundwater tools, guided map
          stories, a full 112-year timeline, and subsurface cross-sections.
        </p>
        <div class="home-cta-row">
          <button type="button" class="home-btn-primary" data-home-action="explore-all">
            Open Full Explorer →
          </button>
          <button type="button" class="home-btn-secondary" data-home-action="well-testing">
            Check Free Well Testing →
          </button>
          <button type="button" class="home-btn-secondary" data-home-wiki="how-it-works">
            How the Model Works
          </button>
          <button type="button" class="home-btn-secondary" data-home-wiki="records">
            Data Needed to Improve It
          </button>
        </div>
        <div class="home-hero-quicklinks" aria-label="Science, streamflow, and open data quick links">
          <button type="button" class="btn-link" data-home-action="testing-targets">Priority Testing Map</button>
          <span class="home-quicklink-sep" aria-hidden="true">·</span>
          <button type="button" class="btn-link" data-home-action="streamflow">10-Yr Streamflow</button>
          <span class="home-quicklink-sep" aria-hidden="true">·</span>
          <button type="button" class="btn-link" data-home-action="model-testing">How We Test</button>
          <span class="home-quicklink-sep" aria-hidden="true">·</span>
          <button type="button" class="btn-link" data-home-action="data-sources">Data Sources</button>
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

      <section class="home-section" aria-labelledby="home-tools-heading">
        <div class="home-section-head">
          <h2 id="home-tools-heading" class="home-section-title">Tools</h2>
          <span class="home-shelf-swipe-hint mobile-only" aria-hidden="true">Swipe →</span>
          <p class="home-section-sub">Interactive maps for exploring local groundwater flow and testing scenarios</p>
        </div>
        <div class="home-card-shelf" role="list" aria-label="Groundwater tools">
          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="capture" aria-label="Open Where Does My Water Come From lab">
              <img class="home-do-thumb-img" src="./media/card_capture.png" alt="Upgradient 1-year, 5-year, and 15-year groundwater capture zones showing where local drinking water comes from" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Capture Zone · 1–15 Yr</span>
              <h3 class="home-do-title">Where My Water Comes From</h3>
              <p class="home-do-text">
                Click your home or well location to trace upgradient groundwater back 1, 5, and 15 years and see which upstream sites sit in your recharge zone.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="capture">Open Water Source Lab →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="lab" aria-label="Open Point-Source Lab tool">
              <img class="home-do-thumb-img" src="./media/card_lab.png" alt="Simulated 2-year nitrate plume moving south from Wilson along Fish Creek" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Interactive · 0–5 Yr</span>
              <h3 class="home-do-title">Point-Source Lab</h3>
              <p class="home-do-text">
                Pick a contaminant and release quantity, click anywhere on the valley floor, and step through 5 years of modeled transport with contaminant-specific explanations.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="lab">Open Point-Source Lab →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="flow3d" aria-label="Open 3D Current Groundwater Flow tool">
              <img class="home-do-thumb-img" src="./media/card_flow3d.png" alt="Animated 3-level 2026 groundwater flow streamlines across Jackson Hole" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">3D Hydraulics · 2026</span>
              <h3 class="home-do-title">3D Current Groundwater Flow</h3>
              <p class="home-do-text">
                Full-screen animated velocity streamlines showing how groundwater speed and direction change across 25 ft shallow, 95 ft well-zone, and 320 ft deep aquifers.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="flow3d">Open 3D Flow →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-action="wells3d" aria-label="Open 3D Well Map tool">
              <img class="home-do-thumb-img" src="./media/card_wells3d.png" alt="3D subsurface view of Jackson Hole terrain, water table, and 5,847 WSEO wellbores" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">3D Subsurface · 5,847 Wells</span>
              <h3 class="home-do-title">3D Well Map</h3>
              <p class="home-do-text">
                Orbit Jackson Hole terrain and 5,847 WSEO wellbores in 3D to inspect well depths, static water levels, and aquifer geometry.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="wells3d">Open 3D Well Map →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-action="streamflow" aria-label="Open 10-Year Streamflow Actual vs Predicted Timeline tool">
              <svg class="home-do-thumb-img" viewBox="0 0 320 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Paired horizontal bar chart comparing USGS Actual vs M8a Predicted streamflow across Snake River, Fish Creek, and Flat Creek">
                <rect width="320" height="200" fill="#f7f6f2"/>
                <rect x="0" y="0" width="320" height="32" fill="#f0eee7"/>
                <line x1="0" y1="32" x2="320" y2="32" stroke="#d8d5cd" stroke-width="1"/>
                <text x="16" y="20" fill="#2c5d7c" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.8">10-YEAR STREAMFLOW · 2016–2026</text>
                <text x="304" y="20" text-anchor="end" fill="#5a625e" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="600">ACTUAL vs M8a</text>
                <rect x="16" y="42" width="288" height="142" rx="3" fill="#ffffff" stroke="#d8d5cd" stroke-width="1"/>
                <rect x="26" y="51" width="9" height="7" rx="1" fill="#2c5d7c"/>
                <text x="39" y="58" fill="#434a46" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.5" font-weight="600">Actual (USGS cfs)</text>
                <rect x="128" y="51" width="9" height="7" rx="1" fill="#a84a28"/>
                <text x="141" y="58" fill="#434a46" font-family="ui-sans-serif, system-ui, sans-serif" font-size="8.5" font-weight="600">Predicted (Routed + M8a GW)</text>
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
              <span class="home-do-step">43 QUARTERS · USGS vs M8a</span>
              <h3 class="home-do-title">10-Year Streamflow Timeline</h3>
              <p class="home-do-text">
                Scrub 2016–2026 quarterly discharge comparing USGS gauges against routed + M8a groundwater exchange across 6 Teton County rivers and spring creeks.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="streamflow">Open Streamflow Timeline →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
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
              <span class="home-do-step">12,334 Parcels · Gap Audit</span>
              <h3 class="home-do-title">Wastewater &amp; Septic Polygons</h3>
              <p class="home-do-text">
                Inspect all 12,334 mapped wastewater parcels (buried, raised, sewer, unknown, vacant), M8a water-table separation, and unmapped septic gaps across 9 communities.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="wastewater">Open Wastewater Map →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-action="testing-targets" aria-label="Open Priority Well Testing Map tool">
              <svg class="home-do-thumb-img" viewBox="0 0 320 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Interactive map of 70 ranked 1 km priority well testing corridors across West Bank PFAS, PFAS plume edge, nitrate, and water-table uncertainty">
                <rect width="320" height="200" fill="#f7f6f2"/>
                <rect x="0" y="0" width="320" height="32" fill="#f0eee7"/>
                <line x1="0" y1="32" x2="320" y2="32" stroke="#d8d5cd" stroke-width="1"/>
                <text x="16" y="20" fill="#2c5d7c" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.8">PRIORITY WELL TESTING · 70 CORRIDORS</text>
                <text x="304" y="20" text-anchor="end" fill="#a84a28" font-family="ui-sans-serif, system-ui, sans-serif" font-size="9" font-weight="700">VOI MAP</text>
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
                <text x="43" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">WB PFAS</text>
                <rect x="92" y="164" width="8" height="7" rx="1" fill="#2c5d7c"/>
                <text x="104" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">PFAS Edge</text>
                <rect x="160" y="164" width="8" height="7" rx="1" fill="#9e6b24"/>
                <text x="172" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">Nitrate</text>
                <rect x="214" y="164" width="8" height="7" rx="1" fill="#4a6b53"/>
                <text x="226" y="170.5" fill="#1d2320" font-family="ui-sans-serif, system-ui, sans-serif" font-size="7.8" font-weight="600">Water Table</text>
              </svg>
            </button>
            <div class="home-do-body">
              <span class="home-do-step">70 Corridors · Value of Information</span>
              <h3 class="home-do-title">Priority Well Testing Map</h3>
              <p class="home-do-text">
                See where a single certified private well test improves the model most across West Bank PFAS, PFAS plume edge, valley nitrate, and water-table flow divides.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-action="testing-targets">Open Priority Testing Map →</button>
              </div>
            </div>
          </article>
        </div>
      </section>

      <section class="home-section" aria-labelledby="home-stories-heading">
        <div class="home-section-head">
          <h2 id="home-stories-heading" class="home-section-title">Stories</h2>
          <span class="home-shelf-swipe-hint mobile-only" aria-hidden="true">Swipe →</span>
          <p class="home-section-sub">Guided walkthroughs of Teton County groundwater events</p>
        </div>
        <div class="home-card-shelf" role="list" aria-label="Groundwater stories">
          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="pfas" aria-label="Open Airport PFAS Plume story">
              <img class="home-do-thumb-img" src="./media/card_pfas.png" alt="2026 Airport PFAS groundwater plume from Jackson Hole Airport past West Gros Ventre Butte" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">PFAS · 1979–2036</span>
              <h3 class="home-do-title">Airport PFAS Plume</h3>
              <p class="home-do-text">
                Step through six timeframes from 1979 to 2036 explaining how AFFF releases moved past West Gros Ventre Butte.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="pfas">Open PFAS Story →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="pubplace" aria-label="Open Pub Place & South Park Nitrogen story">
              <img class="home-do-thumb-img" src="./media/card_pubplace.png" alt="2026 Pub Place nitrate and Town WWTP lagoon ammonia plumes in South Park" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Nitrate &amp; NH₃ · 1990–2036</span>
              <h3 class="home-do-title">Pub Place &amp; South Park</h3>
              <p class="home-do-text">
                Track S. Hwy 89 septic nitrate, clay/GCL Town WWTP lagoon ammonia, WGFD wetland removal, and 2036 recovery.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="pubplace">Open Pub Place Story →</button>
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
                See how ~213 unsewered lots on a thin gravel terrace over shale concentrate nitrate, and how a sewer district drops peaks ~90%.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="hoback">Open Hoback Story →</button>
              </div>
            </div>
          </article>

          <article class="home-do-card" role="listitem">
            <button type="button" class="home-do-thumb-btn" data-home-focus="mogul" aria-label="Open Downtown Jackson Benzene (Mogul) story">
              <img class="home-do-thumb-img" src="./media/card_mogul.png" alt="2026 Downtown Jackson 375 N. Cache St. benzene plume terminating at Flat Creek" loading="lazy">
            </button>
            <div class="home-do-body">
              <span class="home-do-step">Benzene · 1986–2026</span>
              <h3 class="home-do-title">Downtown Jackson Benzene</h3>
              <p class="home-do-text">
                Follow the 375 N. Cache (Mogul) shallow fuel smear from 1986 to ambient stabilization at Flat Creek and 150/400 GPM dewatering.
              </p>
              <div class="home-do-foot">
                <button type="button" class="btn-link" data-home-focus="mogul">Open Benzene Story →</button>
              </div>
            </div>
          </article>
        </div>
      </section>

      <section class="home-section" aria-labelledby="home-science-heading">
        <div class="home-section-head">
          <h2 id="home-science-heading" class="home-section-title">Science, Testing &amp; Open Data</h2>
          <p class="home-section-sub">Zero-leakage blind validation, uncertainty bounds, and full public data provenance</p>
        </div>
        <div class="home-science-grid">
          <article class="home-science-card">
            <span class="home-do-step">BLIND HOLDOUTS · 64-MEMBER ENSEMBLE</span>
            <h3 class="home-science-title">How We Test the Models</h3>
            <p class="home-science-text">
              Inspect the 5 blind test layers, M8a vs. M7 2×2 ablation scorecard (5.55 ft WSEO / 5.57 ft USGS sealed outer),
              and 13 zoomable high-resolution maps and charts from our 64-member Sobol flow &amp; plume ensemble.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="model-testing">Open Validation &amp; Confidence →</button>
            </div>
          </article>

          <article class="home-science-card">
            <span class="home-do-step">OPEN DATA INVENTORY · ZERO PII</span>
            <h3 class="home-science-title">Data Sources Catalog</h3>
            <p class="home-science-text">
              Browse every USGS, WDEQ, WSEO, PRISM, EPA, and Teton County dataset in an expandable catalog showing what is in it,
              web-app vs. raw cache sizes, and how each layer feeds the model.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="data-sources">Open Data Sources Catalog →</button>
            </div>
          </article>

          <article class="home-science-card">
            <span class="home-do-step">METHODOLOGY · PUBLIC RECORDS</span>
            <h3 class="home-science-title">Research Wiki</h3>
            <p class="home-science-text">
              Read How the Model Works, watershed briefings, 68 cataloged groundwater risks, 3D model methodology, and
              copy-ready Wyoming Public Records Act (W.S. § 16-4-201) requests.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="browse-wiki">Open Research Wiki →</button>
            </div>
          </article>
        </div>
      </section>

      <section id="home-contribute-card" class="home-contribute-card" aria-labelledby="home-contribute-heading">
        <div class="home-contribute-text">
          <h2 id="home-contribute-heading" class="home-contribute-title">Help Improve the Model</h2>
          <p class="home-contribute-desc">
            Have a private well water test (nitrate, PFAS, benzene, bacteria, or metals)? Submit your well test data—including
            lab report, approximate location, and well depth if known—to
            <a href="mailto:will@cornsnow.com?subject=Teton%20County%20Well%20Test%20Data">will@cornsnow.com</a>.
            Personal names and exact street addresses are never published.
          </p>
        </div>
        <div class="home-contribute-actions">
          <a class="home-btn-primary" href="mailto:will@cornsnow.com?subject=Teton%20County%20Well%20Test%20Data" style="text-decoration:none;">
            Email Well Data →
          </a>
          <button type="button" class="btn-link" data-home-action="testing-targets">
            See where well tests help most →
          </button>
          <button type="button" class="btn-link" data-home-action="well-testing">
            Need to test your well first? Check free &amp; local options →
          </button>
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

  // Graceful image fallback (replaces missing media/*.png cleanly on code-only GitHub Pages preview)
  rootEl.querySelectorAll(".home-story-img").forEach((img) => {
    img.addEventListener("error", () => {
      const wrap = img.closest(".home-story-media");
      if (!wrap || wrap.classList.contains("is-missing")) return;
      wrap.classList.add("is-missing");
      img.remove();
      const note = document.createElement("div");
      note.className = "home-story-missing-note";
      note.textContent = "Preview image hosted with the static media bundle (excluded from GitHub code preview).";
      wrap.appendChild(note);
    });
  });

  // Slow, gentle auto-scroll for horizontal card shelves (pauses on hover/touch/wheel/focus & respects reduced motion)
  if (typeof rootEl._cleanupShelfAutoScroll === "function") {
    rootEl._cleanupShelfAutoScroll();
    rootEl._cleanupShelfAutoScroll = null;
  }
  const prefersReducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (!prefersReducedMotion && typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
    const shelves = Array.from(rootEl.querySelectorAll(".home-card-shelf"));
    const cleanups = [];
    const states = shelves.map((el, idx) => {
      const state = {
        el,
        speedPxSec: idx % 2 === 0 ? 18 : 22,
        dir: 1,
        pos: el.scrollLeft || 0,
        hovered: false,
        focused: false,
        pauseUntil: performance.now() + 1400 + idx * 900,
      };
      const pauseFor = (ms) => {
        state.pauseUntil = Math.max(state.pauseUntil, performance.now() + ms);
        el.classList.remove("is-autoscrolling");
      };
      const onEnter = () => { state.hovered = true; el.classList.remove("is-autoscrolling"); };
      const onLeave = () => { state.hovered = false; state.pos = el.scrollLeft; pauseFor(600); };
      const onFocusIn = () => { state.focused = true; el.classList.remove("is-autoscrolling"); };
      const onFocusOut = () => { state.focused = false; state.pos = el.scrollLeft; pauseFor(800); };
      const onUserScroll = () => { state.pos = el.scrollLeft; pauseFor(4000); };

      el.addEventListener("pointerenter", onEnter);
      el.addEventListener("pointerleave", onLeave);
      el.addEventListener("focusin", onFocusIn);
      el.addEventListener("focusout", onFocusOut);
      el.addEventListener("touchstart", onUserScroll, { passive: true });
      el.addEventListener("pointerdown", onUserScroll, { passive: true });
      el.addEventListener("wheel", onUserScroll, { passive: true });
      cleanups.push(() => {
        el.removeEventListener("pointerenter", onEnter);
        el.removeEventListener("pointerleave", onLeave);
        el.removeEventListener("focusin", onFocusIn);
        el.removeEventListener("focusout", onFocusOut);
        el.removeEventListener("touchstart", onUserScroll);
        el.removeEventListener("pointerdown", onUserScroll);
        el.removeEventListener("wheel", onUserScroll);
        el.classList.remove("is-autoscrolling");
      });
      return state;
    });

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

      for (const st of states) {
        const maxScroll = st.el.scrollWidth - st.el.clientWidth;
        if (maxScroll <= 2) {
          st.el.classList.remove("is-autoscrolling");
          continue;
        }
        if (st.hovered || st.focused || now < st.pauseUntil) {
          st.pos = st.el.scrollLeft;
          continue;
        }
        st.el.classList.add("is-autoscrolling");
        // Sync if external scrollbar drag moved scrollLeft
        if (Math.abs(st.el.scrollLeft - st.pos) > 3) {
          st.pos = st.el.scrollLeft;
        }
        st.pos += st.dir * st.speedPxSec * dt;
        if (st.pos >= maxScroll) {
          st.pos = maxScroll;
          st.dir = -1;
          st.pauseUntil = now + 2600;
        } else if (st.pos <= 0) {
          st.pos = 0;
          st.dir = 1;
          st.pauseUntil = now + 2600;
        }
        st.el.scrollLeft = st.pos;
      }
    };
    rafId = window.requestAnimationFrame(tick);
    rootEl._cleanupShelfAutoScroll = () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      for (const fn of cleanups) fn();
    };
  }

  // Event delegation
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

    const exploreIdx = target.getAttribute("data-home-explore-idx");
    if (exploreIdx !== null) {
      const card = HIGHLIGHT_CARDS[Number(exploreIdx)];
      if (card && typeof onOpenExplore === "function") {
        onOpenExplore({ ...card.exploreOpts });
      }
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
