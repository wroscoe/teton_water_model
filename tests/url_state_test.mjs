import test from "node:test";
import assert from "node:assert/strict";

import {
  CAPTURE_PRESET_COORDS,
  DEFAULT_EXPLORE_CONTAMS,
  LAB_DEFAULT_COORDS,
  buildShareUrl,
  parseUrlHash,
  serializeUrlState,
} from "../static/url_state.js";

test("parseUrlHash: bare, home, and wiki routes + legacy aliases", () => {
  assert.equal(parseUrlHash("").view, "home");
  assert.equal(parseUrlHash("#home").view, "home");
  assert.equal(parseUrlHash("#wiki/how-it-works").wikiSection, "how-it-works");
  assert.equal(parseUrlHash("#how-it-works").view, "wiki");
  assert.equal(parseUrlHash("#how-it-works").wikiSection, "how-it-works");
  assert.equal(parseUrlHash("#prr").wikiSection, "records");
  assert.equal(parseUrlHash("#briefing").wikiSection, "briefing");
  assert.equal(parseUrlHash("#pfas").focusView, "pfas");
  assert.equal(parseUrlHash("#posts/pfas").focusView, "pfas");
  assert.equal(parseUrlHash("#water-source").focusView, "capture");
  assert.equal(parseUrlHash("#3d-wells").view, "wells3d");
  assert.equal(parseUrlHash("#simulations/jac_pfas").scenarioId, "jac_pfas");
});

test("serializeUrlState omits defaults for every view", () => {
  assert.equal(serializeUrlState({ view: "home" }), "#home");
  assert.equal(serializeUrlState({ view: "wiki", wikiSection: "records" }), "#wiki/records");
  assert.equal(
    serializeUrlState({
      view: "wells3d",
      wells3d: { reg: "wilson_fall_creek", ve: 4, op: 58, wf: "all", geol: true, wt: true, wil: true },
    }),
    "#wells-3d"
  );
  assert.equal(
    serializeUrlState({
      view: "explore",
      focusView: "pfas",
      step: 1,
      basemap: "light",
      center: { lat: 43.52, lon: -110.77 },
      zoom: 11,
    }),
    "#pfas-plume"
  );
  assert.equal(
    serializeUrlState({
      view: "explore",
      focusView: "capture",
      capture: { preset: "wilson", lat: CAPTURE_PRESET_COORDS.wilson.lat, lon: CAPTURE_PRESET_COORDS.wilson.lon, depth: "mid" },
      basemap: "light",
      center: { lat: 43.4855, lon: -110.8695 },
      zoom: 12.5,
    }),
    "#capture-zone"
  );
  assert.equal(
    serializeUrlState({
      view: "explore",
      focusView: "lab",
      lab: { lat: LAB_DEFAULT_COORDS.lat, lon: LAB_DEFAULT_COORDS.lon, contam: "nitrate", qty: "medium", step: 1 },
      basemap: "light",
      center: { lat: 43.488, lon: -110.875 },
      zoom: 13,
    }),
    "#point-source-lab"
  );
  assert.equal(
    serializeUrlState({
      view: "explore",
      focusView: "flow3d",
      depth3d: "all3",
      basemap: "light",
      center: { lat: 43.475, lon: -110.82 },
      zoom: 11,
    }),
    "#flow-3d"
  );
  assert.equal(
    serializeUrlState({
      view: "explore",
      focusView: null,
      basemap: "light",
      center: { lat: 43.475, lon: -110.82 },
      zoom: 11,
      explore: {
        mode: "timeline",
        scen: "historical",
        yr: 2026,
        contams: [...DEFAULT_EXPLORE_CONTAMS],
        hz: "WS",
        conf: "holistic",
        style: "multilayer",
        geol: [],
        geolOp: 55,
        wells: true,
        wsync: true,
        wuse: "all",
        wdepth: "all",
        srcs: true,
        mit: false,
        sstat: "all",
        wqp: true,
        wqpp: "all",
        imp: true,
        usgs: true,
        gw: true,
        spr: false,
      },
    }),
    "#explore"
  );
});

test("round-trip Capture-Zone custom coordinates, depth, basemap, camera, selection", () => {
  const hash = serializeUrlState({
    view: "explore",
    focusView: "capture",
    capture: { preset: "custom", lat: 43.49102, lon: -110.86104, depth: "deep" },
    basemap: "satellite",
    center: { lat: 43.5012, lon: -110.8555 },
    zoom: 13.5,
    sel: { kind: "src", id: "jac_afff_pfas" },
  });
  assert.ok(hash.startsWith("#capture-zone?"));
  const parsed = parseUrlHash(hash);
  assert.equal(parsed.view, "explore");
  assert.equal(parsed.focusView, "capture");
  assert.equal(parsed.params.preset, "custom");
  assert.equal(parsed.params.lat, 43.49102);
  assert.equal(parsed.params.lon, -110.86104);
  assert.equal(parsed.params.depth, "deep");
  assert.equal(parsed.params.basemap, "satellite");
  assert.equal(parsed.params.center.lat, 43.5012);
  assert.equal(parsed.params.center.lon, -110.8555);
  assert.equal(parsed.params.zoom, 13.5);
  assert.deepEqual(parsed.params.sel, { kind: "src", id: "jac_afff_pfas" });
  assert.equal(parsed.hasCamera, true);
});

test("round-trip Point-Source Lab custom drop, contaminant, quantity, step", () => {
  const hash = serializeUrlState({
    view: "explore",
    focusView: "lab",
    lab: { lat: 43.45512, lon: -110.82134, contam: "pfas", qty: "large", step: 3 },
    center: { lat: 43.4551, lon: -110.8213 },
    zoom: 14,
  });
  const parsed = parseUrlHash(hash);
  assert.equal(parsed.focusView, "lab");
  assert.equal(parsed.params.lat, 43.45512);
  assert.equal(parsed.params.lon, -110.82134);
  assert.equal(parsed.params.contam, "pfas");
  assert.equal(parsed.params.qty, "large");
  assert.equal(parsed.params.step, 3);
  assert.equal(parsed.params.zoom, 14);
});

test("round-trip Stories step & Full Explorer with layers, scenario, and transect", () => {
  const storyHash = serializeUrlState({
    view: "explore",
    focusView: "pubplace",
    step: 4,
    center: { lat: 43.418, lon: -110.771 },
    zoom: 14,
  });
  const pStory = parseUrlHash(storyHash);
  assert.equal(pStory.focusView, "pubplace");
  assert.equal(pStory.params.step, 4);
  assert.equal(pStory.params.zoom, 14);

  const exHash = serializeUrlState({
    view: "explore",
    focusView: null,
    basemap: "terrain",
    center: { lat: 43.4815, lon: -110.7625 },
    zoom: 14.5,
    explore: {
      mode: "timeline",
      scen: "dewatering",
      gpm: 400,
      yr: 2026,
      contams: ["benzene"],
      hz: "L1",
      conf: "verified",
      style: "hazard",
      geol: ["unified", "faults"],
      geolOp: 70,
      wells: false,
      wsync: false,
      wuse: "domestic",
      wdepth: "shallow",
      srcs: true,
      mit: true,
      sstat: "active",
      wqp: false,
      wqpp: "nitrate_n",
      imp: false,
      usgs: false,
      gw: false,
      spr: true,
      transect: {
        open: true,
        preset: "custom",
        lat1: 43.485,
        lon1: -110.875,
        lat2: 43.475,
        lon2: -110.765,
        corridorM: 1000,
        ve: 20,
        showPlumes: false,
        expanded: true,
      },
    },
  });
  const pEx = parseUrlHash(exHash);
  assert.equal(pEx.view, "explore");
  assert.equal(pEx.focusView, null);
  assert.equal(pEx.params.scen, "dewatering");
  assert.equal(pEx.params.gpm, 400);
  assert.deepEqual(pEx.params.contams, ["benzene"]);
  assert.equal(pEx.params.hz, "L1");
  assert.equal(pEx.params.conf, "verified");
  assert.equal(pEx.params.style, "hazard");
  assert.deepEqual(pEx.params.geol, ["unified", "faults"]);
  assert.equal(pEx.params.geolOp, 70);
  assert.equal(pEx.params.wells, false);
  assert.equal(pEx.params.wsync, false);
  assert.equal(pEx.params.wuse, "domestic");
  assert.equal(pEx.params.wdepth, "shallow");
  assert.equal(pEx.params.mit, true);
  assert.equal(pEx.params.spr, true);
  assert.equal(pEx.params.basemap, "terrain");
  assert.equal(pEx.params.transect.preset, "custom");
  assert.equal(pEx.params.transect.lat1, 43.485);
  assert.equal(pEx.params.transect.lon2, -110.765);
  assert.equal(pEx.params.transect.corridorM, 1000);
  assert.equal(pEx.params.transect.ve, 20);
  assert.equal(pEx.params.transect.showPlumes, false);
  assert.equal(pEx.params.transect.expanded, true);
});

test("round-trip 3D Well Map settings, camera, and well ID", () => {
  const hash = serializeUrlState({
    view: "wells3d",
    wells3d: {
      reg: "hoback",
      ve: 7,
      op: 40,
      wf: "domestic",
      geol: false,
      wt: false,
      wil: false,
      cam: [-1.25, 2.5, 4.125, 0.1, -0.2, 0.3],
      well: "P12345.0W",
    },
  });
  const parsed = parseUrlHash(hash);
  assert.equal(parsed.view, "wells3d");
  assert.equal(parsed.params.reg, "hoback");
  assert.equal(parsed.params.ve, 7);
  assert.equal(parsed.params.op, 40);
  assert.equal(parsed.params.wf, "domestic");
  assert.equal(parsed.params.geol, false);
  assert.equal(parsed.params.wt, false);
  assert.equal(parsed.params.wil, false);
  assert.deepEqual(parsed.params.cam, [-1.25, 2.5, 4.125, 0.1, -0.2, 0.3]);
  assert.equal(parsed.params.well, "P12345.0W");
});

test("bounds clamping & invalid query sanitization never throw", () => {
  const bad = parseUrlHash(
    "#capture-zone?lat=999&lon=-500&depth=invalid&z=99&c=foo,bar&sel=bad:123"
  );
  assert.equal(bad.focusView, "capture");
  assert.equal(bad.params.lat, undefined);
  assert.equal(bad.params.lon, undefined);
  assert.equal(bad.params.depth, undefined);
  assert.equal(bad.params.zoom, 18); // clamped to BOUNDS.maxZoom
  assert.equal(bad.params.center, undefined);
  assert.equal(bad.params.sel, undefined);

  const badEx = parseUrlHash("#explore?yr=1800&contams=none&geol=none&hz=NOPE&tx=custom&txa=bad");
  assert.equal(badEx.params.yr, 1915);
  assert.deepEqual(badEx.params.contams, []);
  assert.deepEqual(badEx.params.geol, []);
  assert.equal(badEx.params.hz, undefined);
  assert.equal(badEx.params.transect, undefined);
});

test("buildShareUrl preserves GitHub Pages and reverse-proxy subpaths", () => {
  assert.equal(
    buildShareUrl("https://wroscoe.github.io/teton_water_model/#home", "#capture-zone?depth=deep"),
    "https://wroscoe.github.io/teton_water_model/#capture-zone?depth=deep"
  );
  assert.equal(
    buildShareUrl("http://homegpu:8140/water/#explore", "#pubplace-story?step=4"),
    "http://homegpu:8140/water/#pubplace-story?step=4"
  );
});

test("well-testing route aliases and query state round-trip cleanly", () => {
  for (const alias of ["#well-testing", "#water-testing", "#test-well", "#free-testing", "#qualify", "#testing"]) {
    const parsed = parseUrlHash(alias);
    assert.equal(parsed.view, "testing", `Alias failed: ${alias}`);
    assert.equal(parsed.focusView, null);
    assert.equal(parsed.testing.entity, "residential");
    assert.equal(parsed.testing.src, "well");
  }

  // Defaults omitted on serialize
  assert.equal(
    serializeUrlState({
      view: "testing",
      testing: { entity: "residential", src: "well", area: "", lat: null, lon: null, q: "" },
    }),
    "#well-testing"
  );

  // Turning off default nitrate overlay serializes ov=outside
  assert.equal(
    serializeUrlState({
      view: "wastewater",
      wastewater: { ov: ["outside"] },
    }),
    "#wastewater?ov=outside"
  );

  // Full state round-trip
  const hash = serializeUrlState({
    view: "testing",
    testing: {
      entity: "pws",
      src: "tap",
      area: "moulton_loop",
      lat: 43.574,
      lon: -110.761,
      q: "eurofins",
    },
  });
  assert.ok(hash.startsWith("#well-testing?"));
  const round = parseUrlHash(hash);
  assert.equal(round.view, "testing");
  assert.equal(round.testing.entity, "pws");
  assert.equal(round.testing.src, "tap");
  assert.equal(round.testing.area, "moulton_loop");
  assert.equal(round.testing.lat, 43.574);
  assert.equal(round.testing.lon, -110.761);
  assert.equal(round.testing.q, "eurofins");
});

test("data-sources, model-testing, and streamflow routes, aliases, and query state round-trip cleanly", () => {
  // #data-sources promoted; #datasets aliases to it; #septic remains wiki/our-data
  for (const alias of ["#data-sources", "#datasets"]) {
    const parsed = parseUrlHash(alias);
    assert.equal(parsed.view, "data-sources", `Alias failed: ${alias}`);
    assert.equal(parsed.focusView, null);
    assert.equal(parsed.dataSources.ds, "");
    assert.equal(parsed.dataSources.q, "");
  }
  assert.equal(serializeUrlState({ view: "data-sources" }), "#data-sources");
  assert.equal(
    serializeUrlState({ view: "data-sources", dataSources: { ds: "", q: "" } }),
    "#data-sources"
  );

  // #data-sources?ds=<id>&q=<text> round-trip
  const dsOnlyHash = serializeUrlState({
    view: "data-sources",
    dataSources: { ds: "wseo_wells", q: "" },
  });
  assert.equal(dsOnlyHash, "#data-sources?ds=wseo_wells");
  const dsOnlyParsed = parseUrlHash(dsOnlyHash);
  assert.equal(dsOnlyParsed.view, "data-sources");
  assert.equal(dsOnlyParsed.dataSources.ds, "wseo_wells");
  assert.equal(dsOnlyParsed.dataSources.q, "");

  const dsFullHash = serializeUrlState({
    view: "data-sources",
    dataSources: { ds: "teton_septic", q: "septic polygons" },
  });
  assert.equal(dsFullHash, "#data-sources?ds=teton_septic&q=septic+polygons");
  const dsFullParsed = parseUrlHash(dsFullHash);
  assert.equal(dsFullParsed.view, "data-sources");
  assert.equal(dsFullParsed.dataSources.ds, "teton_septic");
  assert.equal(dsFullParsed.dataSources.q, "septic polygons");

  // Invalid ds param sanitizes safely
  const badDs = parseUrlHash("#data-sources?ds=bad%20id!!&q=usgs");
  assert.equal(badDs.view, "data-sources");
  assert.equal(badDs.dataSources.ds, "");
  assert.equal(badDs.dataSources.q, "usgs");

  const septic = parseUrlHash("#septic");
  assert.equal(septic.view, "wiki");
  assert.equal(septic.wikiSection, "our-data");

  // #model-testing + aliases
  for (const alias of ["#model-testing", "#how-we-test", "#validation", "#confidence"]) {
    const parsed = parseUrlHash(alias);
    assert.equal(parsed.view, "model-testing", `Alias failed: ${alias}`);
    assert.equal(parsed.focusView, null);
  }
  assert.equal(serializeUrlState({ view: "model-testing" }), "#model-testing");

  // #streamflow + aliases + defaults omitted
  for (const alias of ["#streamflow", "#streams", "#stream-timeline", "#rivers-cfs"]) {
    const parsed = parseUrlHash(alias);
    assert.equal(parsed.view, "streamflow", `Alias failed: ${alias}`);
    assert.equal(parsed.focusView, null);
    assert.equal(parsed.streamflow.scale, "per_stream");
    assert.equal(parsed.streamflow.mode, "total");
    assert.equal(parsed.streamflow.q, "");
    assert.equal(parsed.streamflow.stream, "");
  }

  assert.equal(
    serializeUrlState({
      view: "streamflow",
      streamflow: { q: "", stream: "", scale: "per_stream", mode: "total" },
    }),
    "#streamflow"
  );

  // Full streamflow state round-trip
  const sfHash = serializeUrlState({
    view: "streamflow",
    streamflow: {
      q: "2023-Q2",
      stream: "snake_below_flat",
      scale: "log",
      mode: "gw",
    },
  });
  assert.equal(sfHash, "#streamflow?q=2023-Q2&stream=snake_below_flat&scale=log&mode=gw");
  const sfParsed = parseUrlHash(sfHash);
  assert.equal(sfParsed.view, "streamflow");
  assert.equal(sfParsed.streamflow.q, "2023-Q2");
  assert.equal(sfParsed.streamflow.stream, "snake_below_flat");
  assert.equal(sfParsed.streamflow.scale, "log");
  assert.equal(sfParsed.streamflow.mode, "gw");

  // Invalid streamflow params sanitize safely
  const badSf = parseUrlHash("#streamflow?q=bad-q&stream=bad%20id!!&scale=bogus&mode=nope");
  assert.equal(badSf.view, "streamflow");
  assert.equal(badSf.streamflow.q, "");
  assert.equal(badSf.streamflow.stream, "");
  assert.equal(badSf.streamflow.scale, "per_stream");
  assert.equal(badSf.streamflow.mode, "total");
});

test("wastewater route aliases and query state round-trip cleanly while #septic remains wiki/our-data", () => {
  for (const alias of ["#wastewater", "#septic-map", "#wastewater-map", "#septic-polygons"]) {
    const parsed = parseUrlHash(alias);
    assert.equal(parsed.view, "wastewater", `Alias failed: ${alias}`);
    assert.equal(parsed.focusView, null);
    assert.equal(parsed.wastewater.gap, "all");
    assert.equal(parsed.wastewater.sa, "all");
    assert.deepEqual(parsed.wastewater.ov, ["outside", "nitrate"]);
  }

  // Legacy #septic stays wiki/our-data
  const legacySeptic = parseUrlHash("#septic");
  assert.equal(legacySeptic.view, "wiki");
  assert.equal(legacySeptic.wikiSection, "our-data");

  // Defaults omitted on serialize
  assert.equal(
    serializeUrlState({
      view: "wastewater",
      wastewater: {
        cls: [
          "Septic_Buried",
          "Septic_Raised",
          "Multiple_Types",
          "Advanced_Treatment",
          "Unknown",
          "Public",
          "VacantLot_Undeveloped",
        ],
        gap: "all",
        sa: "all",
        ov: ["outside", "nitrate"],
        bm: "light",
        center: { lat: 43.485, lon: -110.8 },
        zoom: 11,
        sel: null,
      },
    }),
    "#wastewater"
  );

  // Turning off default nitrate overlay serializes ov=outside
  assert.equal(
    serializeUrlState({
      view: "wastewater",
      wastewater: { ov: ["outside"] },
    }),
    "#wastewater?ov=outside"
  );

  // Full state round-trip
  const wwHash = serializeUrlState({
    view: "wastewater",
    wastewater: {
      cls: ["Septic_Buried", "Septic_Raised"],
      gap: "vacant_built",
      sa: "wilson",
      ov: ["outside", "shallow", "nitrate"],
      bm: "satellite",
      center: { lat: 43.5031, lon: -110.8662 },
      zoom: 13.5,
      sel: "p:42",
    },
  });
  assert.ok(wwHash.startsWith("#wastewater?"));
  const round = parseUrlHash(wwHash);
  assert.equal(round.view, "wastewater");
  assert.deepEqual(round.wastewater.cls, ["Septic_Buried", "Septic_Raised"]);
  assert.equal(round.wastewater.gap, "vacant_built");
  assert.equal(round.wastewater.sa, "wilson");
  assert.deepEqual(round.wastewater.ov, ["outside", "shallow", "nitrate"]);
  assert.equal(round.wastewater.bm, "satellite");
  assert.equal(round.wastewater.center.lat, 43.5031);
  assert.equal(round.wastewater.center.lon, -110.8662);
  assert.equal(round.wastewater.zoom, 13.5);
  assert.equal(round.wastewater.sel, "p:42");

  // Invalid wastewater params sanitize safely
  const badWw = parseUrlHash("#wastewater?cls=Bogus&gap=nope&sa=mars&ov=none&sel=bad:99&z=99");
  assert.equal(badWw.view, "wastewater");
  assert.equal(badWw.wastewater.cls, undefined);
  assert.equal(badWw.wastewater.gap, "all");
  assert.equal(badWw.wastewater.sa, "all");
  assert.deepEqual(badWw.wastewater.ov, []);
  assert.equal(badWw.wastewater.sel, undefined);
  assert.equal(badWw.wastewater.zoom, 18);
});

test("testing-targets route aliases and query state round-trip cleanly", () => {
  for (const alias of [
    "#testing-targets",
    "#priority-testing",
    "#next-20",
    "#where-to-test",
    "#model-gaps",
    "#testing-map",
  ]) {
    const parsed = parseUrlHash(alias);
    assert.equal(parsed.view, "testing-targets", `Alias failed: ${alias}`);
    assert.equal(parsed.testingTargets.cat, "all");
    assert.equal(parsed.testingTargets.ov, true);
    assert.equal(parsed.testingTargets.wells, false);
  }

  // Default state serializes cleanly without query params
  assert.equal(
    serializeUrlState({
      view: "testing-targets",
      testingTargets: {
        cat: "all",
        ov: true,
        wells: false,
        bm: "light",
        center: { lat: 43.495, lon: -110.785 },
        zoom: 11,
        sel: null,
      },
    }),
    "#testing-targets"
  );

  // Non-default state round-trips faithfully
  const ttHash = serializeUrlState({
    view: "testing-targets",
    testingTargets: {
      cat: "west_bank_pfas",
      ov: false,
      wells: true,
      bm: "terrain",
      center: { lat: 43.5553, lon: -110.8019 },
      zoom: 12.5,
      sel: "west_bank_pfas:UTM1KM_E515_N4822",
    },
  });
  assert.ok(ttHash.startsWith("#testing-targets?"));
  const round = parseUrlHash(ttHash);
  assert.equal(round.view, "testing-targets");
  assert.equal(round.testingTargets.cat, "west_bank_pfas");
  assert.equal(round.testingTargets.ov, false);
  assert.equal(round.testingTargets.wells, true);
  assert.equal(round.testingTargets.bm, "terrain");
  assert.equal(round.testingTargets.center.lat, 43.5553);
  assert.equal(round.testingTargets.center.lon, -110.8019);
  assert.equal(round.testingTargets.zoom, 12.5);
  assert.equal(round.testingTargets.sel, "west_bank_pfas:UTM1KM_E515_N4822");

  // Invalid params sanitize safely
  const badTt = parseUrlHash("#testing-targets?cat=bogus&ov=maybe&wells=nope&sel=bad:cell&z=99");
  assert.equal(badTt.view, "testing-targets");
  assert.equal(badTt.testingTargets.cat, "all");
  assert.equal(badTt.testingTargets.ov, true);
  assert.equal(badTt.testingTargets.wells, false);
  assert.equal(badTt.testingTargets.sel, undefined);
  assert.equal(badTt.testingTargets.zoom, 18);
});
