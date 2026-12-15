// Global Search & Autocomplete for Teton County Water Explorer
// Pure ES module (zero external dependencies, Node-testable).
// Strictly zero PII, zero email addresses, zero emojis.

export const SEARCH_CATEGORIES = Object.freeze({
  Tool: Object.freeze({ id: "Tool", label: "Tool", cssClass: "ss-pill-tool" }),
  Resource: Object.freeze({ id: "Resource", label: "Resource", cssClass: "ss-pill-resource" }),
  Story: Object.freeze({ id: "Story", label: "Story", cssClass: "ss-pill-story" }),
  Dataset: Object.freeze({ id: "Dataset", label: "Dataset", cssClass: "ss-pill-dataset" }),
  Guide: Object.freeze({ id: "Guide", label: "Guide", cssClass: "ss-pill-guide" }),
  Area: Object.freeze({ id: "Area", label: "Area", cssClass: "ss-pill-area" }),
});

const SUBSCRIPT_MAP = Object.freeze({
  "₀": "0",
  "₁": "1",
  "₂": "2",
  "₃": "3",
  "₄": "4",
  "₅": "5",
  "₆": "6",
  "₇": "7",
  "₈": "8",
  "₉": "9",
  "⁰": "0",
  "¹": "1",
  "²": "2",
  "³": "3",
  "⁴": "4",
  "⁵": "5",
  "⁶": "6",
  "⁷": "7",
  "⁸": "8",
  "⁹": "9",
});

function freezeItem(item) {
  return Object.freeze({
    ...item,
    aliases: Object.freeze(Array.isArray(item.aliases) ? [...item.aliases] : []),
    keywords: Object.freeze(Array.isArray(item.keywords) ? [...item.keywords] : []),
  });
}

export const STATIC_SEARCH_ITEMS = Object.freeze(
  [
    // =========================================================================
    // Tier 1 — Interactive Tools (tierWeight: 100)
    // =========================================================================
    {
      id: "tool-capture",
      title: "Where My Water Comes From",
      subtitle: "Trace 1-, 5-, and 15-year upgradient well recharge zones and upstream sources",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 25,
      quickJumpRank: 1,
      hash: "#capture-zone",
      aliases: ["well", "my well", "water source", "capture zone"],
      keywords: [
        "well",
        "wells",
        "water source",
        "capture zone",
        "recharge",
        "upgradient",
        "drinking water",
        "home well",
        "where does my water come from",
        "groundwater",
        "my water",
        "upstream",
        "neighborhood",
      ],
    },
    {
      id: "tool-explore",
      title: "112-Year Groundwater & Plume Explorer",
      subtitle: "Interactive valley map: 1915–2036 plumes, 5,847 wells, WQP gauges & geology",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 22,
      quickJumpRank: 2,
      hash: "#explore",
      keywords: [
        "map",
        "explorer",
        "timeline",
        "1915",
        "2026",
        "2036",
        "plumes",
        "wells",
        "groundwater",
        "nitrate",
        "pfas",
        "benzene",
        "geology",
        "interactive map",
        "water map",
        "full map",
        "contamination",
      ],
    },
    {
      id: "tool-lab",
      title: "Point-Source Lab",
      subtitle: "Drop a simulated spill anywhere on the valley floor and track 0–5 yr transport",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 20,
      quickJumpRank: 3,
      hash: "#point-source-lab",
      keywords: [
        "spill",
        "simulator",
        "lab",
        "plume",
        "release",
        "transport",
        "particle",
        "septic",
        "well impact",
        "point source",
        "spill lab",
        "chemical spill",
        "leak",
      ],
    },
    {
      id: "tool-wastewater",
      title: "Wastewater & Septic Polygons (Gap Audit)",
      subtitle: "12,334 parcel polygons, buried vs. raised septic, sewer & unmapped gap audit",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 16,
      quickJumpRank: 4,
      hash: "#wastewater",
      keywords: [
        "septic",
        "septic systems",
        "wastewater",
        "sewer",
        "leachfield",
        "polygons",
        "parcels",
        "gap audit",
        "buried",
        "raised",
        "unsewered",
        "nitrate",
        "2018 inventory",
      ],
    },
    {
      id: "tool-flow3d",
      title: "3D Current Groundwater Flow",
      subtitle: "Animated 2026 velocity streamlines at 25 ft shallow, 95 ft well-zone & 320 ft deep",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 14,
      quickJumpRank: 6,
      hash: "#flow-3d",
      keywords: [
        "flow",
        "streamlines",
        "3d flow",
        "velocity",
        "direction",
        "hydraulics",
        "aquifer",
        "groundwater flow",
        "darcy",
      ],
    },
    {
      id: "tool-wells3d",
      title: "3D Well Map (Subsurface & Terrain)",
      subtitle: "WebGL 3D terrain, water table & 5,847 WSEO well casings across Jackson Hole",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 12,
      quickJumpRank: 8,
      hash: "#wells-3d",
      keywords: [
        "3d wells",
        "well",
        "wells",
        "wellbores",
        "subsurface",
        "terrain",
        "depth",
        "static water level",
        "wseo",
        "casings",
        "webgl",
      ],
    },
    {
      id: "tool-streamflow",
      title: "10-Year Streamflow Timeline (USGS vs. M8a)",
      subtitle: "2016–2026 quarterly river cfs comparing USGS gauges vs. routed + M8a exchange",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 10,
      quickJumpRank: 9,
      hash: "#streamflow",
      aliases: ["river", "rivers", "stream", "streams", "river cfs", "streamflow"],
      keywords: [
        "stream",
        "streams",
        "streamflow",
        "river",
        "rivers",
        "cfs",
        "river cfs",
        "discharge",
        "gauge",
        "gauges",
        "usgs",
        "creek",
        "snake river",
        "fish creek",
        "flat creek",
        "gros ventre",
        "spring creek",
      ],
    },
    {
      id: "tool-transect",
      title: "Cross-Section Transect Slicer",
      subtitle: "Slice valley topography, water table, geology, plumes & wells in vertical profile",
      category: "Tool",
      tierWeight: 100,
      freqBoost: 8,
      hash: "#sections",
      keywords: [
        "cross section",
        "transect",
        "profile",
        "slicer",
        "subsurface",
        "geology",
        "elevation",
        "water table",
        "vertical",
      ],
    },

    // =========================================================================
    // Tier 2 — Resources & Action Programs (tierWeight: 90)
    // =========================================================================
    {
      id: "res-well-testing",
      title: "Qualify for a Free or Subsidized Well Water Test",
      subtitle: "3-step well testing eligibility check for $0 vouchers, $20–$50 kits & certified labs",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 25,
      quickJumpRank: 5,
      hash: "#well-testing",
      aliases: ["well testing", "water testing", "well test", "free well test"],
      keywords: [
        "well testing",
        "water testing",
        "well water test",
        "free test",
        "qualify",
        "voucher",
        "well",
        "test my well",
        "bacteria",
        "nitrate",
        "pfas",
        "lab",
        "cost",
        "free testing",
        "water quality test",
        "safe to drink",
        "is my water safe",
      ],
    },
    {
      id: "res-submit-well",
      title: "Submit Your Well Test Data (Improve the Model)",
      subtitle: "Share anonymized private well lab results to calibrate local groundwater predictions",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 23,
      quickJumpRank: 7,
      hash: "#home",
      scrollTarget: "home-contribute-card",
      keywords: [
        "submit",
        "submit well test",
        "well test data",
        "contribute",
        "share lab report",
        "send results",
        "private well",
        "improve model",
        "calibrate",
        "donate data",
      ],
    },
    {
      id: "res-testing-dir",
      title: "All Well Testing Labs & Programs Directory",
      subtitle: "Complete contact list of local programs, agencies & EPA Region 8–certified labs",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 18,
      hash: "#well-testing",
      scrollTarget: "wt-directory-section",
      keywords: [
        "directory",
        "labs",
        "testing labs",
        "contacts",
        "phone",
        "well testing",
        "certified",
        "programs",
      ],
    },
    {
      id: "res-next20-targets",
      title: "Priority Well Testing Map (Next-20 High-Value Targets)",
      subtitle: "Interactive map of 70 ranked 1 km corridors where well tests cut model uncertainty most",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 17,
      hash: "#testing-targets",
      keywords: [
        "improve model",
        "next 20",
        "information gain",
        "where to test",
        "priority wells",
        "priority testing map",
        "testing targets",
        "sentinel wells",
        "uncertainty",
        "voi",
        "west bank pfas",
        "most valuable well tests",
        "shannon entropy",
      ],
    },
    {
      id: "res-targets-wb-pfas",
      title: "West Bank PFAS Sentinel Corridors (Priority Testing Map)",
      subtitle: "Top 10 high-VOI 1 km corridors resolving Snake River under-river PFAS crossing risk",
      category: "Resource",
      tierWeight: 82,
      freqBoost: 6,
      hash: "#testing-targets?cat=west_bank_pfas",
      keywords: [
        "west bank pfas sentinels",
        "west bank crossing",
        "pfas voi",
        "snake river crossing",
        "priority testing",
        "sentinel corridors",
      ],
    },
    {
      id: "res-targets-nitrate",
      title: "Nitrate Priority Well Testing Corridors (NO₃-N)",
      subtitle: "Top 20 Fish Creek, South Park & Hoback 1 km cells with highest nitrate decision uncertainty",
      category: "Resource",
      tierWeight: 82,
      freqBoost: 5,
      hash: "#testing-targets?cat=nitrate",
      keywords: [
        "nitrate testing targets",
        "nitrate priority",
        "nitrate uncertainty",
        "where to test nitrate",
        "septic nitrate targets",
      ],
    },
    {
      id: "res-targets-head-flow",
      title: "Water-Table & Flow-Direction Priority Monitoring Corridors",
      subtitle: "Top 20 1 km cells where static water-level measurements tighten ensemble flow divides",
      category: "Resource",
      tierWeight: 82,
      freqBoost: 5,
      hash: "#testing-targets?cat=head_flow",
      keywords: [
        "water table targets",
        "head flow uncertainty",
        "static water level monitoring",
        "flow divides",
        "where to measure water table",
      ],
    },
    {
      id: "res-records",
      title: "Public Records & Data Requests (W.S. § 16-4-201)",
      subtitle: "Copy-ready Wyoming Public Records Act drafts for agency well & monitoring data",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 14,
      hash: "#wiki/records",
      keywords: [
        "public records",
        "prr",
        "foia",
        "data request",
        "wyoming",
        "16-4-201",
        "wdeq",
        "agency data",
      ],
    },
    {
      id: "res-test-powjh",
      title: "POWJH Free Well Testing Vouchers ($0)",
      subtitle: "Protect Our Water Jackson Hole free residential well test vouchers",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 14,
      hash: "#well-testing?q=powjh",
      scrollTarget: "wt-directory-section",
      keywords: ["powjh", "voucher", "free well test", "protect our water", "well testing"],
    },
    {
      id: "res-test-jac-pfas",
      title: "JAC Airport Free Voluntary PFAS Testing & Filtration",
      subtitle: "Free residential PFAS sampling & carbon filtration in east-bank corridor",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 13,
      hash: "#well-testing?area=jac_airport",
      keywords: [
        "pfas",
        "pfoa",
        "pfos",
        "jac",
        "airport",
        "free pfas",
        "filtration",
        "carbon filter",
        "moulton loop",
        "well testing",
      ],
    },
    {
      id: "res-test-tcd",
      title: "TCD Comprehensive Well Kit ($50) & Lead/Copper ($20)",
      subtitle: "Teton Conservation District subsidized bacteria, nitrate, metals & lead kits",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 12,
      hash: "#well-testing?q=tcd",
      scrollTarget: "wt-directory-section",
      keywords: [
        "tcd",
        "teton conservation district",
        "comprehensive",
        "50",
        "lead",
        "copper",
        "metals",
        "nitrate",
        "well kit",
      ],
    },
    {
      id: "res-test-tchd",
      title: "TCHD Water Lab — Local Bacteria Test ($20)",
      subtitle: "Teton County Health Department local coliform & E. coli water testing lab",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 11,
      hash: "#well-testing?q=bacteria",
      scrollTarget: "wt-directory-section",
      keywords: [
        "tchd",
        "health department",
        "bacteria",
        "coliform",
        "ecoli",
        "e coli",
        "20",
        "local lab",
      ],
    },
    {
      id: "res-test-wdeq-pfas",
      title: "WDEQ Free Statewide PFAS Monitoring Program",
      subtitle: "Wyoming DEQ voluntary PWS and community PFAS sampling (EPA EC-SDC)",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 10,
      hash: "#well-testing?q=wdeq",
      scrollTarget: "wt-directory-section",
      keywords: ["wdeq", "pfas", "statewide", "wyoming", "ec-sdc", "pws", "free"],
    },
    {
      id: "res-discrepancy",
      title: "Report Empirical Field Discrepancy",
      subtitle: "Document field measurements or local observations that differ from the model",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 10,
      hash: "#wiki/how-it-works",
      scrollTarget: "hiw-empirical-gaps",
      keywords: [
        "discrepancy",
        "report error",
        "field data",
        "empirical",
        "gaps",
        "bug",
        "feedback",
        "wrong",
      ],
    },
    {
      id: "res-test-cert-labs",
      title: "EPA Region 8–Certified PFAS & Benzene (VOC) Labs",
      subtitle: "Commercial EPA 537.1/533 PFAS & 524.2 benzene/VOC compliance labs",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 9,
      hash: "#well-testing?q=524.2",
      scrollTarget: "wt-directory-section",
      keywords: [
        "epa",
        "region 8",
        "524.2",
        "533",
        "537.1",
        "benzene",
        "voc",
        "pfas",
        "eurofins",
        "pace",
        "certified lab",
        "pws",
      ],
    },
    {
      id: "res-test-idaho",
      title: "Friends of the Teton River (H2-KNOW) — Teton Valley, ID",
      subtitle: "Well testing & drinking water resources for Driggs, Victor & Teton Valley",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 8,
      hash: "#well-testing?entity=nonresident_idaho",
      keywords: [
        "idaho",
        "teton valley",
        "driggs",
        "victor",
        "alta",
        "friends of the teton river",
        "h2-know",
        "ftr",
      ],
    },
    {
      id: "res-github",
      title: "Open Source Code & Modeling Scripts (GitHub)",
      subtitle: "MIT-licensed GPU groundwater solver, static web app & reproducible pipelines",
      category: "Resource",
      tierWeight: 90,
      freqBoost: 8,
      url: "https://github.com/wroscoe/teton_water_model",
      external: true,
      keywords: [
        "github",
        "code",
        "open source",
        "mit",
        "scripts",
        "repo",
        "python",
        "modflow",
      ],
    },

    // =========================================================================
    // Tier 3 — Guided Map Stories (tierWeight: 75)
    // =========================================================================
    {
      id: "story-pfas",
      title: "Airport PFAS Plume (1979–2036)",
      subtitle: "Six timeframes of JAC AFFF transport past West Gros Ventre Butte",
      category: "Story",
      tierWeight: 75,
      freqBoost: 15,
      quickJumpRank: 10,
      hash: "#pfas-plume",
      aliases: ["pfas", "pfas plume", "airport pfas"],
      keywords: [
        "pfas",
        "pfoa",
        "pfos",
        "afff",
        "airport",
        "jac",
        "plume",
        "story",
        "1979",
        "2036",
        "west gros ventre butte",
        "firefighting foam",
        "forever chemicals",
      ],
    },
    {
      id: "story-pubplace",
      title: "Pub Place & South Park Nitrogen (1990–2036)",
      subtitle: "S. Hwy 89 septic nitrate (14.8 mg/L), WWTP lagoon ammonia & 2036 recovery",
      category: "Story",
      tierWeight: 75,
      freqBoost: 12,
      hash: "#pubplace-story",
      keywords: [
        "pub place",
        "south park",
        "nitrate",
        "ammonia",
        "nh3",
        "wwtp",
        "lagoon",
        "rafter j",
        "highway 89",
        "story",
        "treatment lagoon",
        "wetlands",
      ],
    },
    {
      id: "story-hoback",
      title: "Hoback Junction Nitrates (1975–2036)",
      subtitle: "~213 unsewered lots on thin gravel terrace over shale & sewer district impact",
      category: "Story",
      tierWeight: 75,
      freqBoost: 10,
      hash: "#hoback-story",
      keywords: [
        "hoback",
        "hoback junction",
        "nitrate",
        "nitrates",
        "septic",
        "sewer district",
        "csm",
        "story",
      ],
    },
    {
      id: "story-mogul",
      title: "Downtown Jackson Benzene / Mogul (1986–2026)",
      subtitle: "375 N. Cache St. LUST fuel smear, Flat Creek termination & dewatering",
      category: "Story",
      tierWeight: 75,
      freqBoost: 10,
      hash: "#mogul-benzene",
      keywords: [
        "mogul",
        "benzene",
        "downtown jackson",
        "375 n cache",
        "cache street",
        "lust",
        "fuel",
        "gas",
        "dewatering",
        "story",
        "fuel leak",
        "gas station",
      ],
    },
    {
      id: "story-fish-creek",
      title: "West Bank & Fish Creek Nitrogen",
      subtitle: "TVWSD & APWSD Class V UICs, septic buildout, golf turf & Fish Creek loads",
      category: "Story",
      tierWeight: 75,
      freqBoost: 8,
      hash: "#explore?contams=nitrate&c=43.5250,-110.8550&z=13",
      keywords: [
        "fish creek",
        "west bank",
        "wilson",
        "teton village",
        "aspens",
        "tvwsd",
        "apwsd",
        "uic",
        "nitrate",
        "nitrogen",
      ],
    },
    {
      id: "story-ecoli-2026",
      title: "Town of Jackson Sept. 2026 E. coli Boil-Water Event",
      subtitle: "WY5600213 44-hour advisory, East Jackson wellfield & Flat Creek corridor",
      category: "Story",
      tierWeight: 75,
      freqBoost: 6,
      hash: "#explore?contams=ecoli&c=43.4815,-110.7449&z=14&srcs=1",
      keywords: [
        "ecoli",
        "e coli",
        "boil water",
        "town of jackson",
        "elk refuge",
        "bacteria",
        "wy5600213",
        "2026",
      ],
    },

    // =========================================================================
    // Tier 4 — Overview, Validation & Data Catalog (tierWeight: 62)
    // =========================================================================
    {
      id: "page-data-sources",
      title: "Data Sources Catalog (25 Datasets)",
      subtitle: "Every USGS, WDEQ, WSEO, PRISM & county dataset, sizes & provenance",
      category: "Dataset",
      tierWeight: 62,
      freqBoost: 14,
      hash: "#data-sources",
      keywords: [
        "data sources",
        "datasets",
        "catalog",
        "csv",
        "geojson",
        "download",
        "open data",
        "files",
        "provenance",
        "zero pii",
        "sizes",
      ],
    },
    {
      id: "page-model-testing",
      title: "How We Test the Models (Validation & Confidence)",
      subtitle: "Blind holdouts, M8a vs. M7 scorecard (5.55 ft MedAE) & 64-member Sobol ensemble",
      category: "Guide",
      tierWeight: 62,
      freqBoost: 12,
      hash: "#model-testing",
      aliases: ["accuracy", "model accuracy", "validation", "confidence"],
      keywords: [
        "model testing",
        "accuracy",
        "validation",
        "confidence",
        "error",
        "medae",
        "m8a",
        "ablation",
        "sobol",
        "ensemble",
        "blind holdout",
        "uncertainty",
      ],
    },
    {
      id: "page-home",
      title: "Home & Valley Overview",
      subtitle: "Tools, guided stories, validation summary & data sources",
      category: "Guide",
      tierWeight: 62,
      freqBoost: 4,
      hash: "#home",
      keywords: ["home", "overview", "start", "landing", "summary"],
    },

    // =========================================================================
    // Tier 5 — Research Wiki Sections & Technical Anchors (tierWeight: 50)
    // =========================================================================
    {
      id: "wiki-how-it-works",
      title: "How the Model Works (Plain-English & Technical)",
      subtitle: "Flow vectors, 6-layer aquifer grid, transport physics & glossary",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 12,
      hash: "#wiki/how-it-works",
      keywords: [
        "how it works",
        "explainer",
        "modflow",
        "physics",
        "aquifer",
        "layers",
        "transport",
        "wiki",
      ],
    },
    {
      id: "wiki-our-data",
      title: "Our Data: Public Records vs. Model Estimates",
      subtitle: "Clear separation between agency records, 2018 septic survey & modeled layers",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 10,
      hash: "#wiki/our-data",
      keywords: [
        "our data",
        "public records",
        "model estimates",
        "documented",
        "inferred",
        "septic",
        "provenance",
        "wiki",
      ],
    },
    {
      id: "wiki-risks",
      title: "Cataloged Water Risks (68 Documented Risks)",
      subtitle: "Every documented groundwater and watershed risk from 36 POWJH reports",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 8,
      hash: "#wiki/risks",
      keywords: ["risks", "68 risks", "hazards", "threats", "inventory", "powjh", "wiki"],
    },
    {
      id: "wiki-briefing",
      title: "Watershed Briefing & TCD / USGS Studies",
      subtitle: "Sub-watershed summaries, drinking-water studies & primary agency findings",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 7,
      hash: "#wiki/briefing",
      keywords: ["briefing", "watershed", "tcd", "usgs", "studies", "reports", "wiki"],
    },
    {
      id: "wiki-methodology",
      title: "3D Model Methodology & Primary Sources",
      subtitle: "MODFLOW-parity GPU solver, calibration benchmarks & published citations",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 6,
      hash: "#wiki/methodology",
      keywords: ["methodology", "methods", "calibration", "modflow", "parity", "citations", "wiki"],
    },
    {
      id: "wiki-actions",
      title: "POWJH Actions, Programs & Financials",
      subtitle: "Local watershed protection programs, advocacy & IRS 990 trajectory",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 5,
      hash: "#wiki/actions",
      keywords: ["actions", "powjh", "programs", "advocacy", "990", "nonprofit", "wiki"],
    },
    {
      id: "topic-glossary",
      title: "Hydrogeology & Water Glossary",
      subtitle: "Plain-English definitions: hydraulic conductivity, vadose zone, MCL, Darcy & more",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 5,
      hash: "#wiki/how-it-works",
      scrollTarget: "hiw-glossary",
      keywords: [
        "glossary",
        "definitions",
        "terms",
        "vadose",
        "mcl",
        "alluvial",
        "retardation",
        "porosity",
        "piezometric",
      ],
    },
    {
      id: "topic-cal-data",
      title: "Calibration Data & Known Data Gaps by Pollutant",
      subtitle: "Observed vs. modeled calibration status for PFAS, nitrate, ammonia, benzene & E. coli",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 4,
      hash: "#wiki/how-it-works",
      scrollTarget: "hiw-calibration-data",
      keywords: [
        "calibration data",
        "data gaps",
        "pollutant",
        "benchmarks",
        "nitrate",
        "pfas",
        "benzene",
        "ammonia",
      ],
    },
    {
      id: "topic-flow-vectors",
      title: "3D Flow Vectors & Darcy Velocity Equations",
      subtitle: "How head gradients and hydraulic conductivity determine 3D groundwater speed",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 4,
      hash: "#wiki/how-it-works",
      scrollTarget: "hiw-flow-vectors",
      keywords: ["flow vectors", "darcy", "velocity", "equations", "head gradient", "seepage"],
    },
    {
      id: "topic-grid-zones",
      title: "6-Layer Grid Geometry & Hydraulic Conductivity (K) Zones",
      subtitle: "100 m horizontal grid, 6 depth layers & 9 mapped geologic K zones",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 3,
      hash: "#wiki/how-it-works",
      scrollTarget: "hiw-grid-zones",
      keywords: [
        "grid zones",
        "6 layer",
        "hydraulic conductivity",
        "k zones",
        "100m",
        "bedrock",
        "outwash",
      ],
    },
    {
      id: "wiki-deploy",
      title: "Static Deployment Playbook & Bundle Budget",
      subtitle: "Zero-backend static architecture, MVT tiles & < 1 MiB initial transfer manifest",
      category: "Guide",
      tierWeight: 50,
      freqBoost: 2,
      hash: "#wiki/deploy",
      keywords: ["deploy", "deployment", "static", "spaces", "github pages", "bundle", "manifest"],
    },

    // =========================================================================
    // Tier 6 — Communities, Layers, Scenarios, Gaps, Streams & Transects (44)
    // =========================================================================
    // 10 Communities
    {
      id: "loc-wilson",
      title: "Wilson & Fall Creek",
      subtitle: "Zoom Explorer map to Wilson, Fish Creek Road & Fall Creek corridor",
      category: "Area",
      tierWeight: 44,
      freqBoost: 6,
      hash: "#explore?c=43.4998,-110.8755&z=13",
      keywords: ["wilson", "fall creek", "west bank", "fish creek", "community", "town"],
    },
    {
      id: "loc-south-park",
      title: "South Park & Pub Place",
      subtitle: "Zoom Explorer map to South Park nitrate & Town WWTP ammonia corridor",
      category: "Area",
      tierWeight: 44,
      freqBoost: 6,
      hash: "#explore?c=43.4138,-110.7748&z=13&contams=nitrate,ammonia",
      keywords: ["south park", "pub place", "rafter j", "highway 89", "wwtp", "community"],
    },
    {
      id: "loc-hoback",
      title: "Hoback Junction",
      subtitle: "Zoom Explorer map to Hoback alluvial terrace & nitrate zone",
      category: "Area",
      tierWeight: 44,
      freqBoost: 5,
      hash: "#explore?c=43.3265,-110.7332&z=13&contams=nitrate",
      keywords: ["hoback", "hoback junction", "nitrate", "septic", "community"],
    },
    {
      id: "loc-jackson",
      title: "Downtown Jackson & Flat Creek",
      subtitle: "Zoom Explorer map to Town of Jackson, Flat Creek & Cache St. LUST corridor",
      category: "Area",
      tierWeight: 44,
      freqBoost: 5,
      hash: "#explore?c=43.4799,-110.7624&z=14&contams=benzene,nitrate",
      keywords: ["jackson", "downtown jackson", "flat creek", "town of jackson", "cache", "community"],
    },
    {
      id: "loc-jac-airport",
      title: "Jackson Hole Airport (JAC) & Moulton Loop",
      subtitle: "Zoom Explorer map to airport PFAS plume & east-bank sentinel corridor",
      category: "Area",
      tierWeight: 44,
      freqBoost: 5,
      hash: "#explore?c=43.5955,-110.7445&z=12&contams=pfas",
      keywords: ["jac", "airport", "moulton loop", "spring gulch", "sagebrush", "pfas", "community"],
    },
    {
      id: "loc-teton-village",
      title: "Teton Village & The Aspens",
      subtitle: "Zoom Explorer map to TVWSD/APWSD UICs, Teton Pines & northern Fish Creek",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?c=43.5550,-110.8400&z=13&contams=nitrate",
      keywords: ["teton village", "aspens", "teton pines", "tvwsd", "apwsd", "west bank", "community"],
    },
    {
      id: "loc-moose-kelly",
      title: "Moose & Kelly Bench",
      subtitle: "Zoom Explorer map to Moose, Kelly & Gros Ventre alluvial fan",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?c=43.6512,-110.7185&z=12",
      keywords: ["moose", "kelly", "gros ventre", "antelope flats", "community"],
    },
    {
      id: "loc-alta",
      title: "Alta & Grand Targhee (West Slope)",
      subtitle: "Zoom Explorer map to Alta, WY on the west slope of the Tetons",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?c=43.7575,-111.0365&z=12",
      keywords: ["alta", "grand targhee", "west slope", "teton canyon", "community"],
    },
    {
      id: "loc-fall-creek",
      title: "South Fall Creek & Red Top Meadows",
      subtitle: "Zoom Explorer map to Fall Creek Road, Mosquito Creek & Red Top Meadows",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?c=43.4280,-110.8690&z=13&contams=nitrate",
      keywords: ["south fall creek", "fall creek", "red top", "mosquito creek", "community"],
    },
    {
      id: "loc-moran",
      title: "Moran & Buffalo Valley",
      subtitle: "Zoom Explorer map to Moran Junction, Buffalo Fork & Pacific Creek",
      category: "Area",
      tierWeight: 44,
      freqBoost: 2,
      hash: "#explore?c=43.8420,-110.5080&z=11",
      keywords: ["moran", "buffalo valley", "buffalo fork", "pacific creek", "community"],
    },

    // Contaminants & Scenarios (12)
    {
      id: "layer-nitrate",
      title: "Nitrate (NO₃-N) Plumes Layer",
      subtitle: "Open Explorer focused on valley-wide septic, UIC & agricultural nitrate plumes",
      category: "Area",
      tierWeight: 44,
      freqBoost: 6,
      hash: "#explore?contams=nitrate",
      keywords: ["nitrate", "no3", "nitrogen", "septic", "plume", "layer", "mcl 10"],
    },
    {
      id: "layer-pfas",
      title: "PFAS (PFOA/PFOS) Plumes Layer",
      subtitle: "Open Explorer focused on 1979–2036 airport AFFF PFAS transport contours",
      category: "Area",
      tierWeight: 44,
      freqBoost: 6,
      hash: "#explore?contams=pfas",
      keywords: ["pfas", "pfoa", "pfos", "forever chemicals", "afff", "plume", "layer"],
    },
    {
      id: "layer-ammonia",
      title: "Ammonia (NH₃-N) Plumes Layer",
      subtitle: "Open Explorer focused on South Park WWTP lagoon ammonia seepage",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?contams=ammonia",
      keywords: ["ammonia", "nh3", "wwtp", "lagoon", "plume", "layer"],
    },
    {
      id: "layer-benzene",
      title: "Benzene / Fuel (LUST) Plumes Layer",
      subtitle: "Open Explorer focused on WDEQ leaking underground storage tank benzene plumes",
      category: "Area",
      tierWeight: 44,
      freqBoost: 5,
      hash: "#explore?contams=benzene",
      keywords: ["benzene", "fuel", "gasoline", "lust", "ust", "hydrocarbon", "plume", "layer"],
    },
    {
      id: "layer-ecoli",
      title: "E. coli Risk Plumes Layer",
      subtitle: "Open Explorer focused on shallow bacteria transport & impaired stream corridors",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?contams=ecoli",
      keywords: ["ecoli", "e coli", "bacteria", "coliform", "pathogen", "plume", "layer"],
    },
    {
      id: "layer-pesticides",
      title: "Pesticides / Turf Plumes Layer",
      subtitle: "Open Explorer focused on historical 2,4-D, ranch & golf turf loading estimates",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?contams=pesticides",
      keywords: ["pesticides", "turf", "golf", "herbicide", "2 4 d", "ddt", "plume", "layer"],
    },
    {
      id: "scen-2036-mitigated",
      title: "2036 Mitigated Scenario (Sewer & Remediation)",
      subtitle: "Compare 2036 groundwater recovery under sewer connections & AFFF shutoff",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?scen=mitigated_2036",
      keywords: ["2036", "mitigated", "scenario", "future", "sewer", "recovery", "projection"],
    },
    {
      id: "scen-2036-baseline",
      title: "2036 Status Quo Scenario (Unmitigated)",
      subtitle: "Project 2036 valley plumes under continued current septic & land-use trends",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?scen=baseline_2036",
      keywords: ["2036", "status quo", "baseline", "scenario", "future", "projection"],
    },
    {
      id: "scen-dewatering",
      title: "Downtown Jackson Dewatering Stress Test (400 GPM)",
      subtitle: "Inspect construction dewatering capture of the 375 N. Cache St. benzene smear",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?scen=dewatering&gpm=400&contams=benzene",
      keywords: ["dewatering", "400 gpm", "150 gpm", "construction", "benzene", "mogul", "jackson"],
    },
    {
      id: "layer-geology",
      title: "1:24k Seamless Geology & Teton Faults Overlay",
      subtitle: "Turn on compiled WSGS/USGS 1:24k bedrock & surficial geology plus 881 faults",
      category: "Area",
      tierWeight: 44,
      freqBoost: 4,
      hash: "#explore?geol=unified,faults",
      keywords: ["geology", "faults", "teton fault", "bedrock", "surficial", "1 24k", "rock units", "wsgs"],
    },
    {
      id: "layer-documented-only",
      title: "Documented Public-Record Sources Only Filter",
      subtitle: "Filter Explorer plumes to documented regulatory records (hiding inferred sources)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?conf=verified",
      keywords: ["documented only", "verified", "public records", "filter", "confidence", "solid fill"],
    },
    {
      id: "layer-wqp-alerts",
      title: "Water Quality Portal (WQP) Alert Stations",
      subtitle: "Highlight surface & groundwater stations with lab detections above advisory levels",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?wqp=1&wqpp=alerts",
      keywords: ["wqp", "alerts", "water quality", "exceedance", "monitoring stations", "lab samples"],
    },

    // 3 Wastewater Gap Presets
    {
      id: "ww-gap-vacant",
      title: "Wastewater Gap: Built on Vacant-Coded Lots",
      subtitle: "Parcels coded VacantLot_Undeveloped in 2018 that now contain homes or wells",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#wastewater?gap=vacant_built",
      keywords: ["wastewater", "septic", "vacant", "gap", "unmapped", "new construction"],
    },
    {
      id: "ww-gap-outside",
      title: "Wastewater Gap: 1,233 Homes Outside 2018 Survey",
      subtitle: "Improved Teton County parcels sitting completely outside the 2018 survey box",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#wastewater?gap=outside_survey",
      keywords: ["wastewater", "septic", "outside survey", "1233", "gap", "unmapped"],
    },
    {
      id: "ww-gap-unknown",
      title: "Wastewater Gap: Unknown Wastewater Classification",
      subtitle: "Mapped county parcels with Unknown treatment type likely operating on septic",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#wastewater?gap=unknown_likely",
      keywords: ["wastewater", "septic", "unknown", "gap", "unclassified"],
    },

    // 6 Streamflow Reaches
    {
      id: "sf-snake",
      title: "Streamflow: Snake River below Flat Creek",
      subtitle: "10-year USGS gauge vs. M8a routed discharge & groundwater exchange (cfs)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#streamflow?stream=snake_below_flat",
      keywords: ["snake river", "streamflow", "cfs", "discharge", "gauge", "usgs", "river"],
    },
    {
      id: "sf-gros-ventre",
      title: "Streamflow: Gros Ventre River at Zenith",
      subtitle: "10-year USGS gauge vs. M8a discharge & losing alluvial fan exchange (cfs)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#streamflow?stream=gros_ventre_zenith",
      keywords: ["gros ventre", "zenith", "streamflow", "cfs", "discharge", "river"],
    },
    {
      id: "sf-fish-creek",
      title: "Streamflow: Fish Creek at Wilson",
      subtitle: "10-year USGS gauge vs. M8a groundwater-fed spring creek discharge (cfs)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#streamflow?stream=fish_creek_wilson",
      keywords: ["fish creek", "wilson", "streamflow", "cfs", "discharge", "creek"],
    },
    {
      id: "sf-flat-creek",
      title: "Streamflow: Flat Creek below Cache Creek",
      subtitle: "10-year USGS gauge vs. M8a discharge through Jackson & Elk Refuge (cfs)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#streamflow?stream=flat_creek_cache",
      keywords: ["flat creek", "cache creek", "streamflow", "cfs", "discharge", "creek"],
    },
    {
      id: "sf-hoback",
      title: "Streamflow: Hoback River near Jackson",
      subtitle: "10-year USGS gauge vs. M8a discharge at Hoback Canyon confluence (cfs)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 2,
      hash: "#streamflow?stream=hoback_jackson",
      keywords: ["hoback river", "hoback", "streamflow", "cfs", "discharge", "river"],
    },
    {
      id: "sf-spring-creek",
      title: "Streamflow: West Bank Spring Creek",
      subtitle: "10-year M8a groundwater emergence vs. synoptic spring creek benchmark (cfs)",
      category: "Area",
      tierWeight: 44,
      freqBoost: 2,
      hash: "#streamflow?stream=spring_creek_wb",
      keywords: ["spring creek", "west bank", "streamflow", "cfs", "synoptic", "baseflow"],
    },

    // 5 Cross-Section Transect Presets
    {
      id: "tx-wilson",
      title: "Cross-Section: Teton Pass to Wilson & Snake River",
      subtitle: "Open vertical profile from Teton Pass foot through Fall Creek & Wilson",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?tx=wilson_teton_pass",
      keywords: ["transect", "cross section", "wilson", "teton pass", "profile", "subsurface"],
    },
    {
      id: "tx-fish",
      title: "Cross-Section: Teton Village (TVWSD) to Fish Creek",
      subtitle: "Open vertical profile from Teton Village through Aspens & Fish Creek",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?tx=fish_creek_tvwsd",
      keywords: ["transect", "cross section", "fish creek", "teton village", "tvwsd", "profile"],
    },
    {
      id: "tx-jackson",
      title: "Cross-Section: Gros Ventre Butte to Downtown Jackson",
      subtitle: "Open vertical profile across Flat Creek, 375 N. Cache St. & East Jackson",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?tx=jackson_flat_creek",
      keywords: ["transect", "cross section", "jackson", "flat creek", "butte", "profile"],
    },
    {
      id: "tx-south-park",
      title: "Cross-Section: South Park / Pub Place to Hoback",
      subtitle: "Open vertical profile from South Park & Pub Place across Snake River to Hoback",
      category: "Area",
      tierWeight: 44,
      freqBoost: 3,
      hash: "#explore?tx=south_park_hoback",
      keywords: ["transect", "cross section", "south park", "pub place", "hoback", "profile"],
    },
    {
      id: "tx-fall-creek",
      title: "Cross-Section: Wilson to South Fall Creek Corridor",
      subtitle: "Open vertical profile along Fall Creek Rd, Mosquito Creek & Red Top",
      category: "Area",
      tierWeight: 44,
      freqBoost: 2,
      hash: "#explore?tx=fall_creek_corridor",
      keywords: ["transect", "cross section", "fall creek", "mosquito creek", "red top", "profile"],
    },

    // =========================================================================
    // Tier 7 — Core Dataset Fallbacks (merged & expanded on catalog load) (38)
    // =========================================================================
    {
      id: "ds:wseo_wells",
      title: "WSEO Permitted Groundwater Wells",
      subtitle: "5,847 permitted wells · Wyoming State Engineer's Office (zero owner PII)",
      category: "Dataset",
      tierWeight: 38,
      freqBoost: 6,
      hash: "#data-sources?ds=wseo_wells",
      keywords: ["wseo", "wells", "permits", "static water level", "depth", "csv", "geojson", "dataset"],
    },
    {
      id: "ds:teton_septic",
      title: "Teton County Septic Systems & Wastewater Polygons Inventory",
      subtitle: "12,334 parcel polygons · 2,271 septic/unknown points (zero owner PII)",
      category: "Dataset",
      tierWeight: 38,
      freqBoost: 5,
      hash: "#data-sources?ds=teton_septic",
      keywords: ["septic", "wastewater", "teton county", "polygons", "parcels", "dataset"],
    },
    {
      id: "ds:wqp_water_quality",
      title: "Water Quality Portal (WQP) Stations & Lab Timeseries",
      subtitle: "645 stations · 85 multi-year lab series (EPA / USGS / WDEQ / TCD)",
      category: "Dataset",
      tierWeight: 38,
      freqBoost: 5,
      hash: "#data-sources?ds=wqp_water_quality",
      keywords: ["wqp", "water quality", "lab samples", "epa", "usgs", "wdeq", "tcd", "dataset"],
    },
    {
      id: "ds:geology_mvt",
      title: "1:24k / 1:62k Geologic Map Vector Tiles & Unit Catalog",
      subtitle: "3,843 MVT tiles (z9–z15) · 514 geologic units (WSGS / USGS / NPS)",
      category: "Dataset",
      tierWeight: 38,
      freqBoost: 4,
      hash: "#data-sources?ds=geology_mvt",
      keywords: ["geology", "mvt", "tiles", "wsgs", "usgs", "nps", "bedrock", "surficial", "dataset"],
    },
    {
      id: "ds:jac_pfas_wells",
      title: "Jackson Hole Airport (JAC) PFAS Sentinel Wells",
      subtitle: "11 airport wells + 15 residential homes (USGS SIR 2013-5184 / JAC / Trihydro)",
      category: "Dataset",
      tierWeight: 38,
      freqBoost: 4,
      hash: "#data-sources?ds=jac_pfas_wells",
      keywords: ["jac", "airport", "pfas", "sentinel wells", "trihydro", "usgs", "dataset"],
    },
    {
      id: "ds:usgs_daily_streamflow",
      title: "USGS NWIS Daily & Historical Streamflow Gauges",
      subtitle: "12 core gauges · 172,787 daily rows (1915–2026 discharge)",
      category: "Dataset",
      tierWeight: 38,
      freqBoost: 4,
      hash: "#data-sources?ds=usgs_daily_streamflow",
      keywords: ["usgs", "nwis", "streamflow", "gauges", "daily", "cfs", "discharge", "dataset"],
    },
  ].map(freezeItem)
);

function escHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/**
 * Normalize text for indexing and matching:
 * lowercase, convert unicode subscripts/superscripts (₃->3, ₄->4), replace punctuation
 * and dashes with spaces, collapse whitespace.
 */
export function normalizeSearchText(str) {
  if (str === null || str === undefined) return "";
  let s = String(str).toLowerCase();
  s = s.replace(/[₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹]/g, (ch) => SUBSCRIPT_MAP[ch] || "");
  s = s.replace(/[^a-z0-9]+/g, " ");
  return s.trim().replace(/\s+/g, " ");
}

function tokenizeNormalized(normStr) {
  if (!normStr) return [];
  return normStr.split(" ").filter(Boolean);
}

/**
 * Fast exact check for Optimal String Alignment (Damerau-Levenshtein) distance <= 1.
 * Handles single substitution, single insertion, single deletion, or adjacent transposition.
 */
function isEditDistanceAtMostOne(a, b) {
  const la = a.length;
  const lb = b.length;
  const diff = Math.abs(la - lb);
  if (diff > 1) return false;
  if (a === b) return true;

  if (la === lb) {
    let firstDiff = -1;
    for (let i = 0; i < la; i++) {
      if (a.charCodeAt(i) !== b.charCodeAt(i)) {
        if (firstDiff === -1) {
          firstDiff = i;
        } else {
          // Check adjacent transposition at firstDiff and firstDiff + 1
          if (
            i === firstDiff + 1 &&
            a.charCodeAt(firstDiff) === b.charCodeAt(i) &&
            a.charCodeAt(i) === b.charCodeAt(firstDiff)
          ) {
            for (let j = i + 1; j < la; j++) {
              if (a.charCodeAt(j) !== b.charCodeAt(j)) return false;
            }
            return true;
          }
          return false;
        }
      }
    }
    return firstDiff !== -1;
  }

  // Insertion or deletion: ensure shorter is `s`, longer is `t`
  const s = la < lb ? a : b;
  const t = la < lb ? b : a;
  let i = 0;
  let j = 0;
  let skipped = false;
  while (i < s.length && j < t.length) {
    if (s.charCodeAt(i) === t.charCodeAt(j)) {
      i += 1;
      j += 1;
    } else if (!skipped) {
      skipped = true;
      j += 1;
    } else {
      return false;
    }
  }
  return true;
}

function prepareIndexEntry(raw) {
  const normTitle = normalizeSearchText(raw.title);
  const normSubtitle = normalizeSearchText(raw.subtitle || "");
  const normAliasesArr = (Array.isArray(raw.aliases) ? raw.aliases : [])
    .map((a) => normalizeSearchText(a))
    .filter(Boolean);
  const normKeywordsArr = (Array.isArray(raw.keywords) ? raw.keywords : [])
    .map((k) => normalizeSearchText(k))
    .filter(Boolean);
  const normKeywords = normKeywordsArr.join(" ");
  const normCategory = normalizeSearchText(raw.category || "");

  const titleWords = tokenizeNormalized(normTitle);
  const aliasWords = tokenizeNormalized(normAliasesArr.join(" "));
  const subtitleWords = tokenizeNormalized(normSubtitle);
  const keywordWords = tokenizeNormalized(normKeywords);
  const allWords = Array.from(
    new Set([...titleWords, ...aliasWords, ...keywordWords, ...subtitleWords, normCategory].filter(Boolean))
  );

  const tierWeight = Number(raw.tierWeight) || 0;
  const freqBoost = Number(raw.freqBoost) || 0;

  return {
    ...raw,
    tierWeight,
    freqBoost,
    basePrior: tierWeight + freqBoost,
    normTitle,
    normSubtitle,
    normAliasesArr,
    normKeywords,
    normKeywordsArr,
    normCategory,
    titleWords,
    aliasWords,
    subtitleWords,
    keywordWords,
    allWords,
  };
}

const CORE_DATASET_BOOST = new Set([
  "wseo_wells",
  "teton_septic",
  "wqp_water_quality",
  "geology_mvt",
  "jac_pfas_wells",
  "usgs_daily_streamflow",
]);

function catalogItemToSearchEntry(ds, groupTitle = "") {
  const rawId = String(ds?.id || "").trim();
  if (!rawId) return null;
  const name = String(ds.name || ds.title || rawId).trim();
  const agency = String(ds.agency || ds.provider || "").trim();
  const countLabel = String(ds.count_label || ds.countLabel || "").trim();
  const sizeLabel = String(ds.size_label || "").trim();
  const whatsIn = String(ds.whats_in_it || ds.what || "").trim();
  const howUsed = String(ds.how_we_use_it || ds.howUsed || "").trim();

  const subBits = [countLabel, agency].filter(Boolean);
  const subtitle = subBits.length ? subBits.join(" · ") : sizeLabel || groupTitle || "Public dataset";

  const kw = [
    rawId.replaceAll("_", " "),
    agency,
    groupTitle,
    countLabel,
    whatsIn,
    howUsed,
    "dataset",
    "data",
  ].filter(Boolean);

  return {
    id: `ds:${rawId}`,
    title: name,
    subtitle,
    category: "Dataset",
    tierWeight: 38,
    freqBoost: CORE_DATASET_BOOST.has(rawId) ? 5 : 2,
    hash: `#data-sources?ds=${encodeURIComponent(rawId)}`,
    datasetId: rawId,
    keywords: kw,
  };
}

/**
 * Build a fast, pre-normalized search index from STATIC_SEARCH_ITEMS and an optional
 * hydrated `data/data_sources_catalog.json` object (deduplicating `ds:<id>` entries).
 */
export function buildSiteSearchIndex({ catalog = null } = {}) {
  const byId = new Map();

  for (const item of STATIC_SEARCH_ITEMS) {
    byId.set(item.id, item);
  }

  const groups = Array.isArray(catalog?.groups)
    ? catalog.groups
    : Array.isArray(catalog?.categories)
      ? catalog.categories
      : [];

  for (const grp of groups) {
    const gTitle = String(grp?.title || grp?.name || "").trim();
    const items = Array.isArray(grp?.items)
      ? grp.items
      : Array.isArray(grp?.datasets)
        ? grp.datasets
        : [];
    for (const ds of items) {
      const entry = catalogItemToSearchEntry(ds, gTitle);
      if (!entry) continue;
      const existing = byId.get(entry.id);
      if (existing) {
        // Merge curated fallback keywords with live catalog metadata
        const mergedKw = Array.from(new Set([...(existing.keywords || []), ...entry.keywords]));
        byId.set(entry.id, {
          ...existing,
          title: entry.title || existing.title,
          subtitle: entry.subtitle || existing.subtitle,
          freqBoost: Math.max(existing.freqBoost || 0, entry.freqBoost || 0),
          keywords: mergedKw,
        });
      } else {
        byId.set(entry.id, entry);
      }
    }
  }

  return Array.from(byId.values()).map(prepareIndexEntry);
}

function scoreTokenForItem(tok, item) {
  let best = 0;

  // 1. Title word exact or prefix match
  for (let i = 0; i < item.titleWords.length; i++) {
    const w = item.titleWords[i];
    if (w === tok) {
      best = Math.max(best, i === 0 ? 54 : 48);
      break;
    }
    if (w.startsWith(tok)) {
      const ratio = tok.length / w.length;
      best = Math.max(best, (i === 0 ? 40 : 34) + ratio * 8);
    }
  }

  // 1b. Canonical alias word exact or prefix match
  if (best < 48 && item.aliasWords?.length) {
    for (let i = 0; i < item.aliasWords.length; i++) {
      const w = item.aliasWords[i];
      if (w === tok) {
        best = Math.max(best, 50);
        break;
      }
      if (w.startsWith(tok)) {
        best = Math.max(best, 36 + (tok.length / w.length) * 6);
      }
    }
  }

  // 2. Keyword word exact or prefix match
  if (best < 40) {
    for (let i = 0; i < item.keywordWords.length; i++) {
      const w = item.keywordWords[i];
      if (w === tok) {
        best = Math.max(best, 28);
        break;
      }
      if (w.startsWith(tok)) {
        best = Math.max(best, 20 + (tok.length / w.length) * 6);
      }
    }
  }

  // 3. Subtitle word exact or prefix match
  if (best < 32) {
    for (let i = 0; i < item.subtitleWords.length; i++) {
      const w = item.subtitleWords[i];
      if (w === tok) {
        best = Math.max(best, 26);
        break;
      }
      if (w.startsWith(tok)) {
        best = Math.max(best, 18 + (tok.length / w.length) * 5);
      }
    }
  }

  // 4. Category match (e.g. "tool", "dataset", "story")
  if (best < 24 && item.normCategory) {
    if (item.normCategory === tok) {
      best = Math.max(best, 22);
    } else if (item.normCategory.startsWith(tok) && tok.length >= 3) {
      best = Math.max(best, 16);
    }
  }

  // 5. Substring match inside title/keywords/subtitle (for compound words like "streamflow" or "wellbores")
  if (best === 0 && tok.length >= 3) {
    if (item.normTitle.includes(tok)) {
      best = 20;
    } else if (item.normKeywords.includes(tok)) {
      best = 14;
    } else if (item.normSubtitle.includes(tok)) {
      best = 12;
    }
  }

  // 6. Fuzzy fallback (Damerau-Levenshtein <= 1) for tokens of length >= 4
  if (best === 0 && tok.length >= 4) {
    for (let i = 0; i < item.titleWords.length; i++) {
      const w = item.titleWords[i];
      if (w.length >= 4 && isEditDistanceAtMostOne(tok, w)) {
        best = Math.max(best, i === 0 ? 40 : 36);
        break;
      }
    }
    if (best === 0) {
      for (let i = 0; i < item.keywordWords.length; i++) {
        const w = item.keywordWords[i];
        if (w.length >= 4 && isEditDistanceAtMostOne(tok, w)) {
          best = Math.max(best, 16);
          break;
        }
      }
    }
    if (best === 0) {
      for (let i = 0; i < item.subtitleWords.length; i++) {
        const w = item.subtitleWords[i];
        if (w.length >= 4 && isEditDistanceAtMostOne(tok, w)) {
          best = Math.max(best, 12);
          break;
        }
      }
    }
  }

  return best;
}

/**
 * Search the pre-normalized index with multi-field scoring, tier priors, and fuzzy typo tolerance.
 * Returns an array of result objects (with `score`, `isQuickJump`, and `matchedTokens`).
 */
export function searchSiteItems(index, query = "", { limit = 12, quickJumpLimit = 10 } = {}) {
  const list = Array.isArray(index) ? index : [];
  const rawQuery = String(query ?? "");

  // Empty query -> curated Quick Jump items
  if (!rawQuery.trim()) {
    return list
      .filter((it) => Number.isFinite(it.quickJumpRank) || it.basePrior >= 80)
      .sort((a, b) => {
        const ra = Number.isFinite(a.quickJumpRank) ? a.quickJumpRank : 9999;
        const rb = Number.isFinite(b.quickJumpRank) ? b.quickJumpRank : 9999;
        if (ra !== rb) return ra - rb;
        if (b.basePrior !== a.basePrior) return b.basePrior - a.basePrior;
        return a.title.localeCompare(b.title);
      })
      .slice(0, quickJumpLimit)
      .map((it) => ({
        ...it,
        score: it.basePrior,
        isQuickJump: true,
        matchedTokens: [],
      }));
  }

  const normQuery = normalizeSearchText(rawQuery);
  const tokens = tokenizeNormalized(normQuery);
  if (!tokens.length) return [];

  const scored = [];
  for (let idx = 0; idx < list.length; idx++) {
    const item = list[idx];
    let tokenSum = 0;
    let allMatched = true;

    for (let t = 0; t < tokens.length; t++) {
      const s = scoreTokenForItem(tokens[t], item);
      if (s <= 0) {
        allMatched = false;
        break;
      }
      tokenSum += s;
    }

    if (!allMatched) continue;

    // Prior weight: Tools & Resources outrank lower tiers on broad/shared queries
    const priorScore = item.basePrior * 0.45;
    let bonus = 0;

    // Exact / prefix / phrase bonuses on title, canonical aliases, and curated keyword phrases
    if (item.normTitle === normQuery) {
      bonus += 75;
    } else if (item.normAliasesArr?.includes(normQuery)) {
      bonus += tokens.length > 1 ? 68 : 26;
    } else if (item.normTitle.startsWith(normQuery)) {
      bonus += tokens.length > 1 ? 34 : 14;
    } else if (tokens.length > 1 && item.normTitle.includes(normQuery)) {
      bonus += 26;
    }

    // Exact multi-word keyword phrase match (helps queries like "well testing", "river cfs", "submit well test")
    if (tokens.length > 1) {
      for (let k = 0; k < item.normKeywordsArr.length; k++) {
        const kw = item.normKeywordsArr[k];
        if (kw === normQuery) {
          bonus += 44;
          break;
        }
        if (kw.includes(normQuery)) {
          bonus += 18;
          break;
        }
      }
    }

    const totalScore = priorScore + tokenSum + bonus;
    scored.push({
      ...item,
      score: totalScore,
      isQuickJump: false,
      matchedTokens: tokens,
    });
  }

  scored.sort((a, b) => {
    if (Math.abs(b.score - a.score) > 1e-6) return b.score - a.score;
    if (b.basePrior !== a.basePrior) return b.basePrior - a.basePrior;
    if (a.title.length !== b.title.length) return a.title.length - b.title.length;
    return a.title.localeCompare(b.title);
  });

  return scored.slice(0, limit);
}

/**
 * XSS-safe HTML highlighter. Every text segment is HTML-escaped; only `<mark class="ss-mark">`
 * tags generated by this helper are emitted.
 */
export function highlightSearchMatches(text, tokens = []) {
  const raw = String(text ?? "");
  if (!raw) return "";

  const tokList = Array.isArray(tokens)
    ? tokens.map((t) => normalizeSearchText(t)).filter(Boolean)
    : tokenizeNormalized(normalizeSearchText(tokens));

  const uniqueToks = Array.from(new Set(tokList)).filter((t) => t.length >= 2 || tokList.length === 1);
  if (!uniqueToks.length) return escHtml(raw);

  const lower = raw.toLowerCase();
  const ranges = [];

  for (const tok of uniqueToks) {
    let pos = 0;
    while (pos < lower.length) {
      const idx = lower.indexOf(tok, pos);
      if (idx === -1) break;
      ranges.push([idx, idx + tok.length]);
      pos = idx + tok.length;
    }
  }

  if (!ranges.length) return escHtml(raw);

  ranges.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  const merged = [];
  for (const [start, end] of ranges) {
    if (!merged.length || start > merged[merged.length - 1][1]) {
      merged.push([start, end]);
    } else if (end > merged[merged.length - 1][1]) {
      merged[merged.length - 1][1] = end;
    }
  }

  let out = "";
  let cursor = 0;
  for (const [start, end] of merged) {
    if (start > cursor) {
      out += escHtml(raw.slice(cursor, start));
    }
    out += `<mark class="ss-mark">${escHtml(raw.slice(start, end))}</mark>`;
    cursor = end;
  }
  if (cursor < raw.length) {
    out += escHtml(raw.slice(cursor));
  }
  return out;
}

function isEditableElement(el) {
  if (!el || typeof el !== "object") return false;
  const tag = String(el.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (el.isContentEditable) return true;
  return false;
}

/**
 * Mount the interactive Global Search & Autocomplete widget in the header.
 */
export function createSiteSearch({
  rootEl,
  mobileTriggerEl = null,
  loadCatalog = null,
  onSelect = null,
  onOpen = null,
  isPhoneViewport = null,
} = {}) {
  if (!rootEl) {
    return {
      open: () => {},
      close: () => {},
      isOpen: () => false,
      refreshCatalog: () => {},
    };
  }

  const inputEl = rootEl.querySelector("#site-search-input");
  const clearBtn = rootEl.querySelector("#site-search-clear");
  const mobileCloseBtn = rootEl.querySelector("#site-search-mobile-close");
  const panelEl = rootEl.querySelector("#site-search-panel");
  const headerEl = rootEl.querySelector("#site-search-header");
  const listboxEl = rootEl.querySelector("#site-search-listbox");
  const countEl = rootEl.querySelector("#site-search-count");

  let index = buildSiteSearchIndex();
  let catalogRequested = false;
  let catalogLoaded = false;
  let openState = false;
  let mobileDrawerOpen = false;
  let results = [];
  let activeIdx = -1;

  const checkPhone = () => {
    if (typeof isPhoneViewport === "function") return Boolean(isPhoneViewport());
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      return window.matchMedia("(max-width: 759px)").matches;
    }
    return false;
  };

  function ensureCatalogHydrated() {
    if (catalogRequested || typeof loadCatalog !== "function") return;
    catalogRequested = true;
    Promise.resolve(loadCatalog())
      .then((catalog) => {
        if (!catalog) return;
        catalogLoaded = true;
        index = buildSiteSearchIndex({ catalog });
        if (openState) {
          renderResults({ keepSelection: true });
        }
      })
      .catch(() => {
        // Static index fallback already active
      });
  }

  function setActiveIndex(nextIdx, { scrollIntoView = false } = {}) {
    if (!results.length) {
      activeIdx = -1;
      inputEl?.removeAttribute("aria-activedescendant");
      return;
    }
    const clamped = Math.max(0, Math.min(results.length - 1, nextIdx));
    activeIdx = clamped;

    const opts = listboxEl ? Array.from(listboxEl.querySelectorAll('[role="option"]')) : [];
    opts.forEach((optEl, idx) => {
      const selected = idx === activeIdx;
      optEl.classList.toggle("is-active", selected);
      optEl.setAttribute("aria-selected", String(selected));
      if (selected && scrollIntoView && typeof optEl.scrollIntoView === "function") {
        optEl.scrollIntoView({ block: "nearest" });
      }
    });

    const activeOpt = opts[activeIdx];
    if (activeOpt && activeOpt.id) {
      inputEl?.setAttribute("aria-activedescendant", activeOpt.id);
    } else {
      inputEl?.removeAttribute("aria-activedescendant");
    }
  }

  function renderResults({ keepSelection = false } = {}) {
    const query = inputEl ? inputEl.value : "";
    const trimmed = query.trim();
    clearBtn?.classList.toggle("is-hidden", !trimmed);

    const prevSelectedId = keepSelection && activeIdx >= 0 ? results[activeIdx]?.id : null;
    results = searchSiteItems(index, query, { limit: 12, quickJumpLimit: 10 });

    if (headerEl) {
      headerEl.textContent = trimmed
        ? `Matches for "${trimmed}"`
        : "Quick Jump — Tools, Testing & Stories";
    }
    if (countEl) {
      if (!trimmed) {
        countEl.textContent = `${index.length} indexed`;
      } else {
        countEl.textContent = `${results.length} ${results.length === 1 ? "result" : "results"}`;
      }
    }

    if (!listboxEl) return;

    if (!results.length) {
      activeIdx = -1;
      inputEl?.removeAttribute("aria-activedescendant");
      listboxEl.innerHTML = `
        <li class="ss-empty" role="presentation">
          <div class="ss-empty-title">No matches for &ldquo;${escHtml(trimmed)}&rdquo;</div>
          <div class="ss-empty-hint">Try searching: PFAS, well testing, septic, Hoback, streamflow, WSEO, or glossary.</div>
        </li>
      `;
      return;
    }

    listboxEl.innerHTML = results
      .map((item, idx) => {
        const catMeta = SEARCH_CATEGORIES[item.category] || {
          label: item.category || "Page",
          cssClass: "ss-pill-guide",
        };
        const optId = `ss-opt-${idx}`;
        const titleHtml = item.matchedTokens?.length
          ? highlightSearchMatches(item.title, item.matchedTokens)
          : escHtml(item.title);
        const subHtml = item.subtitle
          ? item.matchedTokens?.length
            ? highlightSearchMatches(item.subtitle, item.matchedTokens)
            : escHtml(item.subtitle)
          : "";
        const extBadge = item.external ? `<span class="ss-ext-arrow" aria-label="External link">↗</span>` : "";

        return `
          <li
            id="${optId}"
            class="ss-option"
            role="option"
            aria-selected="false"
            data-ss-idx="${idx}"
          >
            <div class="ss-opt-main">
              <div class="ss-opt-title">${titleHtml}${extBadge}</div>
              ${subHtml ? `<div class="ss-opt-sub">${subHtml}</div>` : ""}
            </div>
            <span class="ss-pill ${escHtml(catMeta.cssClass)}">${escHtml(catMeta.label)}</span>
          </li>
        `;
      })
      .join("");

    let nextIdx = 0;
    if (prevSelectedId) {
      const found = results.findIndex((r) => r.id === prevSelectedId);
      if (found >= 0) nextIdx = found;
    }
    setActiveIndex(nextIdx, { scrollIntoView: false });
  }

  function open({ focusInput = true } = {}) {
    ensureCatalogHydrated();
    if (typeof onOpen === "function") onOpen();
    openState = true;
    if (checkPhone()) {
      mobileDrawerOpen = true;
      rootEl.classList.add("is-mobile-open");
      mobileTriggerEl?.setAttribute("aria-expanded", "true");
    }
    panelEl?.classList.remove("is-hidden");
    inputEl?.setAttribute("aria-expanded", "true");
    renderResults();
    if (focusInput && inputEl) {
      inputEl.focus();
      if (inputEl.value) {
        try {
          inputEl.select();
        } catch {
          // Ignore selection errors in non-standard inputs
        }
      }
    }
  }

  function close({ blurInput = false, clearQuery = false } = {}) {
    openState = false;
    mobileDrawerOpen = false;
    rootEl.classList.remove("is-mobile-open");
    mobileTriggerEl?.setAttribute("aria-expanded", "false");
    panelEl?.classList.add("is-hidden");
    inputEl?.setAttribute("aria-expanded", "false");
    inputEl?.removeAttribute("aria-activedescendant");
    activeIdx = -1;
    if (clearQuery && inputEl) {
      inputEl.value = "";
      clearBtn?.classList.add("is-hidden");
    }
    if (blurInput && inputEl && document.activeElement === inputEl) {
      inputEl.blur();
    }
  }

  function selectIndex(idx) {
    const item = results[idx];
    if (!item) return;
    close({ blurInput: true, clearQuery: false });
    if (typeof onSelect === "function") {
      onSelect(item);
    }
  }

  // Input events
  inputEl?.addEventListener("focus", () => {
    ensureCatalogHydrated();
    if (!openState) {
      open({ focusInput: false });
    }
  });

  inputEl?.addEventListener("input", () => {
    if (!openState) {
      open({ focusInput: false });
    } else {
      renderResults();
    }
  });

  inputEl?.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (!openState) {
        open({ focusInput: false });
      } else if (results.length) {
        setActiveIndex((activeIdx + 1) % results.length, { scrollIntoView: true });
      }
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      if (!openState) {
        open({ focusInput: false });
      } else if (results.length) {
        const next = activeIdx <= 0 ? results.length - 1 : activeIdx - 1;
        setActiveIndex(next, { scrollIntoView: true });
      }
      return;
    }
    if (e.key === "Enter") {
      if (openState && results.length) {
        e.preventDefault();
        selectIndex(activeIdx >= 0 ? activeIdx : 0);
      }
      return;
    }
    if (e.key === "Escape") {
      if (openState || mobileDrawerOpen) {
        e.preventDefault();
        e.stopPropagation();
        close({ blurInput: true });
      }
      return;
    }
    if (e.key === "Tab" && openState) {
      close({ blurInput: false });
    }
  });

  // Clear & mobile drawer controls
  clearBtn?.addEventListener("mousedown", (e) => e.preventDefault());
  clearBtn?.addEventListener("click", () => {
    if (inputEl) {
      inputEl.value = "";
      inputEl.focus();
    }
    renderResults();
  });

  mobileCloseBtn?.addEventListener("click", () => {
    close({ blurInput: true });
  });

  mobileTriggerEl?.addEventListener("click", () => {
    if (mobileDrawerOpen) {
      close({ blurInput: true });
    } else {
      open({ focusInput: true });
    }
  });

  // Listbox click & hover delegation
  listboxEl?.addEventListener("mousedown", (e) => {
    const opt = e.target?.closest?.('[role="option"]');
    if (opt) {
      e.preventDefault(); // Keep focus from firing blur before click
    }
  });

  listboxEl?.addEventListener("click", (e) => {
    const opt = e.target?.closest?.('[role="option"]');
    if (!opt) return;
    const idx = Number(opt.getAttribute("data-ss-idx"));
    if (Number.isInteger(idx)) {
      selectIndex(idx);
    }
  });

  listboxEl?.addEventListener("mousemove", (e) => {
    const opt = e.target?.closest?.('[role="option"]');
    if (!opt) return;
    const idx = Number(opt.getAttribute("data-ss-idx"));
    if (Number.isInteger(idx) && idx !== activeIdx) {
      setActiveIndex(idx, { scrollIntoView: false });
    }
  });

  // Click outside closes search
  document.addEventListener("pointerdown", (e) => {
    if (!openState && !mobileDrawerOpen) return;
    if (rootEl.contains(e.target)) return;
    if (mobileTriggerEl && mobileTriggerEl.contains(e.target)) return;
    close({ blurInput: false });
  });

  // Global keyboard shortcuts: Cmd+K / Ctrl+K anywhere, "/" outside inputs, Esc while open
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && !e.altKey && String(e.key || "").toLowerCase() === "k") {
      e.preventDefault();
      if (openState && document.activeElement === inputEl) {
        close({ blurInput: true });
      } else {
        open({ focusInput: true });
      }
      return;
    }

    if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
      if (isEditableElement(e.target) || isEditableElement(document.activeElement)) return;
      e.preventDefault();
      open({ focusInput: true });
      return;
    }

    if (e.key === "Escape" && (openState || mobileDrawerOpen)) {
      e.preventDefault();
      e.stopPropagation();
      close({ blurInput: true });
    }
  });

  return {
    open,
    close,
    isOpen: () => openState || mobileDrawerOpen,
    isCatalogLoaded: () => catalogLoaded,
    refreshCatalog: (catalog) => {
      if (catalog) {
        catalogLoaded = true;
        index = buildSiteSearchIndex({ catalog });
        if (openState) renderResults({ keepSelection: true });
      }
    },
  };
}
