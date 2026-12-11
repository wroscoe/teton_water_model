#!/usr/bin/env python3
"""Fetch the Teton County parcel-level wastewater inventory (septic vs. sewer) and
write a normalized septic-system point layer for the map and the transport models.

Source: "Sewer Lines & Wastewater Treatment" map, Nelson Engineering and Alder
Environmental for Teton County, Teton Conservation District (TCD) and Friends of
Fish Creek (now POWJH), dated 2018-08-20. Treatment types are as of 2018 east of
the Snake River and as of 2015 west of it. It is served by the Teton County
MapServer (Greenwood Mapping / TerraGIS) as layer `wastewaterpoly`.

How the treatment type is recovered:
  The public WFS returns the parcel geometry but hides the TYPE attribute, and the
  WMS layer is not queryable. The WMS does honour an SLD_BODY whose rules filter on
  TYPE (the county's own legend uses those rules). This script renders the layer
  with one unique colour per TYPE value and reads each feature's colour at a point
  that only that feature covers. Features that lie completely under another feature
  (2 ft "point" circles and small footprints inside larger parcels) are read from a
  second render that draws outlines only, sampled on boundary stretches that no
  other outline is near.

Outputs:
  data/septic_systems.geojson  one Point per inventoried parcel/point whose type is
                               a septic system or unknown (Public sewer and vacant
                               parcels are counted in the summary, not emitted)
  data/septic_summary.json     class counts, QA, permit counts per year, WQMP
                               per-HUC-12 counts, Title 9 sizing rules, sources

Privacy: no owner, mailing or tax fields are read from the county parcel layer;
only the public parcel ID (pidn) is joined.

Raw downloads (WFS GML, WMS tiles) are cached in /hd2/cache/powjh-water-map/septic/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import pickle
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapefile
from lxml import etree
from PIL import Image
from pyproj import Transformer
from shapely import STRtree, normalize, to_wkb
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, shape
from shapely.ops import polylabel, unary_union
from shapely.validation import make_valid

ROOT = Path("/srv/work/powjh-water-map")
DATA = ROOT / "data"
CACHE = Path("/hd2/cache/powjh-water-map/septic")
WMS_CACHE = CACHE / "wms_tiles"
OWNERSHIP_ZIP = Path("/hd2/cache/powjh-water-map/tetonwy/ownership_shp.zip")
NHD_CACHE = Path("/hd2/cache/powjh-water-map/nhd_streams_cache.json")
PERMIT_COUNTS_CSV = CACHE / "smartgov" / "swf_permits_by_year.csv"

MAPSERV = "https://maps.terragis.net/cgi-bin/mapserv76.fcgi"
MAPFILE = "MAP22"
SRS = "EPSG:3739"  # NAD83(HARN) / Wyoming West (ftUS), the county's native CRS
USER_AGENT = "powjh-water-map/1.0 (septic-inventory-pipeline)"
MAX_PX = 3600  # the county WMS refuses WIDTH/HEIGHT above 3600
THROTTLE_S = 1.0

# TYPE values used by the county SLD (GetStyles) and the colour this script assigns each.
TYPES = [
    "Septic_Buried",
    "Septic_Raised",
    "Multiple_Types",
    "Advanced_Treatment",
    "Unknown",
    "Public",
    "VacantLot_Undeveloped",
]
COLORS = {
    "Septic_Buried": (255, 0, 0),
    "Septic_Raised": (0, 255, 0),
    "Multiple_Types": (0, 0, 255),
    "Advanced_Treatment": (255, 255, 0),
    "Unknown": (255, 0, 255),
    "Public": (0, 255, 255),
    "VacantLot_Undeveloped": (0, 0, 0),
}
SEPTIC_TYPES = {"Septic_Buried", "Septic_Raised", "Multiple_Types", "Advanced_Treatment"}
TYPE_LABELS = {
    "Septic_Buried": "Buried leachfield",
    "Septic_Raised": "Raised leachfield",
    "Multiple_Types": "Multiple types",
    "Advanced_Treatment": "Advanced treatment",
    "Unknown": "Unknown (structure present, treatment not on record)",
    "Public": "Public sewer",
    "VacantLot_Undeveloped": "Vacant lot, undeveloped",
}

# The 2015 "West of Snake River" mapping is the West Bank / Fish Creek area north of about
# 43.38 N; parcels west of the river further south (Astoria, Snake River canyon) are in the
# 2018 mapping. With this split the recovered counts match the PDF legend within 3 per class.
WEST_BANK_2015_MIN_LAT = 43.38

# Legend counts printed on the 2018 map PDF (TCD TaskB_MAP_082018_v2), for QA only.
LEGEND_2018_EAST = {"Septic_Buried": 989, "Septic_Raised": 185, "Multiple_Types": 15,
                    "Advanced_Treatment": 7, "Unknown": 183, "Public": 1404,
                    "VacantLot_Undeveloped": 772}
LEGEND_2015_WEST = {"Septic_Buried": 456, "Septic_Raised": 316, "Raised_and_Buried": 19,
                    "Unknown": 99, "VacantLot_Undeveloped": 446,
                    "Teton_Village_Sewer": 1030, "Aspens_Sewer": 987}

# Trihydro (2024) Teton County Water Quality Management Plan, Vol. III Table C-3B:
# septic systems per HUC-12 (parcel centroid; excludes vacant, sewered, no-data parcels),
# 3 people/system, 82 gpd/person, 42 mg/L N.
WQMP_HUC12 = [
    ("Spring Creek-Snake River", "170401030101", 1022, 251412, 32100),
    ("Stewart Draw-Snake River", "170401010510", 460, 113160, 14450),
    ("Porcupine Creek-Snake River", "170401030105", 349, 85854, 10960),
    ("Lower Flat Creek", "170401030205", 303, 74538, 9520),
    ("Woods Creek-Teton River", "170402040204", 143, 35178, 4500),
    ("Fish Creek", "170401030103", 132, 32472, 4150),
    ("Bierer Creek-Gros Ventre River", "170401020305", 116, 28536, 3650),
    ("Hill Creek-Spring Creek", "170402040201", 48, 11808, 1510),
    ("Teton Creek", "170402040203", 47, 11562, 1480),
    ("Spring Creek-Teton Creek", "170402040202", 42, 10332, 1320),
    ("Lake Creek", "170401030102", 41, 10086, 1290),
    ("Nowlin Creek", "170401030201", 36, 8856, 1140),
    ("Poison Creek-Hoback River", "170401030401", 35, 8610, 1100),
    ("Horse Creek", "170401030106", 31, 7626, 980),
    ("Middle Flat Creek", "170401030104", 29, 7134, 920),
    ("Mosquito Creek", "170402040303", 29, 7134, 920),
    ("South Leigh Creek", "170401030203", 17, 4182, 540),
    ("Fall Creek", "170401030107", 5, 1230, 160),
]

GML = "{http://www.opengis.net/gml/3.2}"
WFS = "{http://www.opengis.net/wfs/2.0}"

_last_request = 0.0
OFFLINE = False


def http_get(params: dict[str, str], dest: Path, timeout: int = 240) -> Path:
    """GET the county MapServer with params, caching the body at dest."""
    global _last_request
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if OFFLINE:
        raise SystemExit(f"--offline: missing cache {dest}")
    wait = THROTTLE_S - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    url = MAPSERV + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                ctype = resp.headers.get("Content-Type", "")
            _last_request = time.time()
            if "xml" in ctype and params.get("REQUEST") == "GetMap":
                raise RuntimeError(body[:400].decode("utf-8", "replace"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            return dest
        except Exception as exc:  # retry transient failures with backoff
            _last_request = time.time()
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} after error: {exc}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    return dest


def fetch_wfs(typename: str) -> Path:
    return http_get(
        {"MAP": MAPFILE, "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature",
         "TYPENAMES": f"ms:{typename}"},
        CACHE / "wfs" / f"{typename}.gml",
    )


def parse_gml(path: Path) -> list:
    """Return the shapely geometries (EPSG:3739) of every wfs:member in a GML file."""
    def coords(el):
        vals = [float(v) for v in el.findtext(f"{GML}posList").split()]
        return list(zip(vals[0::2], vals[1::2]))

    out = []
    for _, member in etree.iterparse(str(path), tag=f"{WFS}member"):
        polys = []
        for p in member.iter(f"{GML}Polygon"):
            ext = coords(p.find(f"{GML}exterior/{GML}LinearRing"))
            holes = [coords(i.find(f"{GML}LinearRing")) for i in p.findall(f"{GML}interior")]
            polys.append(Polygon(ext, holes))
        lines = [LineString(coords(ls)) for ls in member.iter(f"{GML}LineString")]
        points = [Point(coords(pt)[0]) if pt.find(f"{GML}posList") is not None
                  else Point(*map(float, pt.findtext(f"{GML}pos").split()))
                  for pt in member.iter(f"{GML}Point")]
        if polys:
            g = polys[0] if len(polys) == 1 else MultiPolygon(polys)
            out.append(g if g.is_valid else make_valid(g))
        elif lines:
            out.append(lines[0] if len(lines) == 1 else unary_union(lines))
        elif points:
            out.append(points[0])
        member.clear()
    return out


def dedupe(geoms: list) -> tuple[list, list[int]]:
    """The county WFS repeats every wastewater feature three times; keep one copy."""
    seen: dict[bytes, int] = {}
    uniq, copies = [], []
    for g in geoms:
        key = to_wkb(normalize(g))
        if key in seen:
            copies[seen[key]] += 1
            continue
        seen[key] = len(uniq)
        uniq.append(g)
        copies.append(1)
    return uniq, copies


def polygon_parts(g) -> list[Polygon]:
    if isinstance(g, Polygon):
        return [] if g.is_empty else [g]
    if isinstance(g, (MultiPolygon, GeometryCollection)):
        return [q for part in g.geoms for q in polygon_parts(part)]
    return []


def best_interior_point(g) -> tuple[Point | None, float]:
    """Pole of inaccessibility of the largest parts of g and its distance to the boundary."""
    best: tuple[Point | None, float] = (None, -1.0)
    for p in sorted(polygon_parts(g), key=lambda q: -q.area)[:3]:
        try:
            pt = polylabel(p, tolerance=0.1)
        except Exception:
            pt = p.representative_point()
        r = p.boundary.distance(pt) if p.contains(pt) else 0.0
        if r > best[1]:
            best = (pt, r)
    return best


def plan_samples(uniq: list) -> dict:
    """Pick, for every feature, a point only it covers (fill pass) or mark it hidden."""
    tree = STRtree(uniq)
    pts, rad, hidden = [], [], []
    for i, g in enumerate(uniq):
        others = [j for j in tree.query(g, predicate="intersects") if j != i]
        visible = g.difference(unary_union([uniq[j] for j in others])) if others else g
        pt, r = best_interior_point(visible)
        is_hidden = pt is None or r < 0.3
        if is_hidden:
            pt, r = best_interior_point(g)
        pts.append((pt.x, pt.y))
        rad.append(r)
        hidden.append(is_hidden)
    return {"pts": np.array(pts), "rad": np.array(rad), "hidden": np.array(hidden)}


def sld_body(mode: str) -> str:
    rules = []
    for t in TYPES:
        hexc = "#%02x%02x%02x" % COLORS[t]
        if mode == "fill":
            sym = f'<PolygonSymbolizer><Fill><CssParameter name="fill">{hexc}</CssParameter></Fill></PolygonSymbolizer>'
        else:
            sym = (f'<PolygonSymbolizer><Stroke><CssParameter name="stroke">{hexc}</CssParameter>'
                   f'<CssParameter name="stroke-width">2</CssParameter></Stroke></PolygonSymbolizer>')
        rules.append(
            f"<Rule><Name>{t}</Name><ogc:Filter><ogc:PropertyIsEqualTo><ogc:PropertyName>TYPE</ogc:PropertyName>"
            f"<ogc:Literal>{t}</ogc:Literal></ogc:PropertyIsEqualTo></ogc:Filter>{sym}</Rule>"
        )
    return ('<StyledLayerDescriptor version="1.0.0" xmlns="http://www.opengis.net/sld" '
            'xmlns:ogc="http://www.opengis.net/ogc"><NamedLayer><Name>wastewaterpoly</Name><UserStyle>'
            f'<FeatureTypeStyle>{"".join(rules)}</FeatureTypeStyle></UserStyle></NamedLayer></StyledLayerDescriptor>')


def get_tile(mode: str, res: float, tx: int, ty: int) -> np.ndarray:
    side = res * MAX_PX
    x0, y0 = tx * side, ty * side
    dest = WMS_CACHE / f"{mode}_{res:g}_{tx}_{ty}.png"
    http_get(
        {"MAP": MAPFILE, "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap",
         "LAYERS": "wastewaterpoly", "STYLES": "", "SRS": SRS,
         "BBOX": f"{x0:.3f},{y0:.3f},{x0 + side:.3f},{y0 + side:.3f}",
         "WIDTH": str(MAX_PX), "HEIGHT": str(MAX_PX), "FORMAT": "image/png",
         "TRANSPARENT": "FALSE", "BGCOLOR": "0xFFFFFF", "SLD_BODY": sld_body(mode)},
        dest,
    )
    return np.asarray(Image.open(dest).convert("RGB"), dtype=np.float64)


# Classification works on "ink" (255 - rgb): the county layer draws at 75% opacity
# and outlines are anti-aliased, so magnitude varies but the ink direction does not.
_INK = {t: 255.0 - np.array(c, dtype=np.float64) for t, c in COLORS.items()}
_INK_DIR = {t: v / np.linalg.norm(v) for t, v in _INK.items()}


def classify_pixel(rgb: np.ndarray) -> tuple[str | None, float]:
    ink = 255.0 - rgb
    mag = np.linalg.norm(ink)
    if mag < 60:  # white or nearly white: nothing drawn here
        return None, 0.0
    d = ink / mag
    best = max(_INK_DIR, key=lambda t: float(d @ _INK_DIR[t]))
    return best, float(d @ _INK_DIR[best])


def pixel_of(x: float, y: float, res: float, tx: int, ty: int) -> tuple[int, int]:
    side = res * MAX_PX
    col = int((x - tx * side) / res)
    row = int(((ty + 1) * side - y) / res)
    return min(max(row, 0), MAX_PX - 1), min(max(col, 0), MAX_PX - 1)


def fill_resolution(r: float) -> float:
    if r >= 6.0:
        return 2.0
    if r >= 1.5:
        return 0.5
    return 0.25


def classify_fill(plan: dict, idx: list[int]) -> dict[int, tuple[str | None, float]]:
    by_tile: dict[tuple, list[int]] = defaultdict(list)
    for i in idx:
        res = fill_resolution(plan["rad"][i])
        x, y = plan["pts"][i]
        side = res * MAX_PX
        by_tile[(res, int(x // side), int(y // side))].append(i)
    print(f"fill pass: {len(idx)} features in {len(by_tile)} tiles")
    out = {}
    for n, ((res, tx, ty), members) in enumerate(sorted(by_tile.items())):
        img = get_tile("fill", res, tx, ty)
        for i in members:
            x, y = plan["pts"][i]
            r0, c0 = pixel_of(x, y, res, tx, ty)
            k = 1 if plan["rad"][i] >= 2.5 * res else 0
            votes = Counter()
            for dr in range(-k, k + 1):
                for dc in range(-k, k + 1):
                    rr, cc = min(max(r0 + dr, 0), MAX_PX - 1), min(max(c0 + dc, 0), MAX_PX - 1)
                    t, _ = classify_pixel(img[rr, cc])
                    votes[t] += 1
            t, v = votes.most_common(1)[0]
            out[i] = (t, v / sum(votes.values()))
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(by_tile)} fill tiles")
    return out


def classify_outline(uniq: list, plan: dict, idx: list[int], res: float = 0.5) -> dict[int, tuple[str | None, float]]:
    """Hidden features: read their outline colour where no other outline is within 3 px."""
    tree = STRtree(uniq)
    side = res * MAX_PX
    samples: dict[int, list[tuple[float, float]]] = {}
    for i in idx:
        g = uniq[i]
        others = [j for j in tree.query(g.buffer(4 * res), predicate="intersects") if j != i]
        near = unary_union([uniq[j].boundary for j in others]) if others else None
        cand = []
        for part in polygon_parts(g):
            ring = part.exterior
            n = max(16, min(200, int(ring.length / res)))
            for k in range(n):
                p = ring.interpolate(k / n, normalized=True)
                if near is None or near.distance(p) >= 3 * res:
                    cand.append((p.x, p.y))
        samples[i] = cand[:: max(1, len(cand) // 24)]
    by_tile: dict[tuple, list[int]] = defaultdict(list)
    for i in idx:
        x, y = plan["pts"][i]
        by_tile[(int(x // side), int(y // side))].append(i)
    print(f"outline pass: {len(idx)} features in {len(by_tile)} tiles")
    out = {}
    for n, ((tx, ty), members) in enumerate(sorted(by_tile.items())):
        img = get_tile("outline", res, tx, ty)
        for i in members:
            votes = Counter()
            for x, y in samples[i]:
                if not (tx * side <= x < (tx + 1) * side and ty * side <= y < (ty + 1) * side):
                    continue
                rr, cc = pixel_of(x, y, res, tx, ty)
                # strongest-ink pixel in a 3x3 window: the 2 px line may straddle pixels
                win = img[max(rr - 1, 0):rr + 2, max(cc - 1, 0):cc + 2].reshape(-1, 3)
                t, _ = classify_pixel(win[np.argmin(win.sum(axis=1))])
                if t is not None:
                    votes[t] += 1
            if votes:
                t, v = votes.most_common(1)[0]
                out[i] = (t, v / sum(votes.values()))
            else:
                out[i] = (None, 0.0)
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(by_tile)} outline tiles")
    return out


def snake_river_side(points_ll: np.ndarray) -> np.ndarray:
    """'west' or 'east' of the Snake River main stem for each (lon, lat).

    The NHD flowline is merged, extended due north and south past the study area, and used
    to split a box around the valley; points in the western piece are 'west'.
    """
    from shapely.ops import linemerge, split
    from shapely.geometry import box
    nhd = json.loads(NHD_CACHE.read_text())
    feats = nhd.get("layer4") or []
    if isinstance(feats, dict):
        feats = feats.get("features", [])
    lines = [shape(f["geometry"]) for f in feats
             if str((f.get("properties") or {}).get("GNIS_NAME") or "").strip() == "Snake River" and f.get("geometry")]
    river = linemerge(unary_union(lines))
    if river.geom_type != "LineString":
        river = max(river.geoms, key=lambda g: g.length)
    coords = list(river.coords)
    if coords[0][1] < coords[-1][1]:
        coords = coords[::-1]  # north -> south
    frame = box(-111.6, 42.9, -110.0, 44.1)
    cut = LineString([(coords[0][0], 44.2)] + coords + [(coords[-1][0], 42.8)])
    pieces = list(split(frame, cut).geoms)
    west = next(p for p in pieces if p.contains(Point(-111.5, 43.5)))
    return np.array(["west" if west.contains(Point(x, y)) else "east" for x, y in points_ll])


def load_parcel_ids(uniq_ll: list) -> list[str | None]:
    """Join the public parcel ID (pidn) only; owner/mailing/tax fields are never read."""
    if not OWNERSHIP_ZIP.exists():
        return [None] * len(uniq_ll)
    z = zipfile.ZipFile(OWNERSHIP_ZIP)
    r = shapefile.Reader(shp=io.BytesIO(z.read("ownership/ownership.shp")),
                         shx=io.BytesIO(z.read("ownership/ownership.shx")),
                         dbf=io.BytesIO(z.read("ownership/ownership.dbf")),
                         encoding="latin-1", encodingErrors="replace")
    names = [f[0] for f in r.fields[1:]]
    pidx = names.index("pidn")
    prj = z.read("ownership/ownership.prj").decode("utf-8", "replace")
    to_ll = None if "GEOGCS" in prj and "PROJCS" not in prj else Transformer.from_crs(
        prj, "EPSG:4326", always_xy=True)
    geoms, pids = [], []
    for sr in r.iterShapeRecords():
        try:
            g = shape(sr.shape.__geo_interface__)
        except Exception:
            continue
        if to_ll is not None:
            from shapely import transform as shp_transform
            g = shp_transform(g, lambda a: np.column_stack(to_ll.transform(a[:, 0], a[:, 1])))
        geoms.append(g)
        pids.append(str(sr.record[pidx]).strip() or None)
    tree = STRtree(geoms)
    out = []
    for p in uniq_ll:
        hits = tree.query(p, predicate="within")
        out.append(pids[int(hits[0])] if len(hits) else None)
    return out


def read_permit_counts() -> list[dict]:
    if not PERMIT_COUNTS_CSV.exists():
        return []
    rows = []
    lines = PERMIT_COUNTS_CSV.read_text().strip().splitlines()
    head = lines[0].split(",")
    for ln in lines[1:]:
        vals = ln.split(",", len(head) - 1)
        rec = dict(zip(head, vals))
        rows.append({"year": int(rec["year"]),
                     "residential": int(rec["swf_residential"] or 0),
                     "commercial": int(rec["swf_commercial"]) if rec.get("swf_commercial") else None,
                     "repair": int(rec["swf_repair"]) if rec.get("swf_repair") else None,
                     "note": rec.get("note") or None})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--offline", action="store_true", help="use cached WFS/WMS only")
    args = ap.parse_args()
    global OFFLINE
    OFFLINE = args.offline

    CACHE.mkdir(parents=True, exist_ok=True)
    print("WFS wastewaterpoly ...")
    raw = parse_gml(fetch_wfs("wastewaterpoly"))
    uniq, copies = dedupe(raw)
    print(f"  {len(raw)} features, {len(uniq)} unique geometries")

    plan_path = CACHE / "sample_plan.pkl"
    if plan_path.exists():
        plan = pickle.loads(plan_path.read_bytes())
        if len(plan["pts"]) != len(uniq):
            plan = None
    else:
        plan = None
    if plan is None:
        print("planning sample points ...")
        plan = plan_samples(uniq)
        plan_path.write_bytes(pickle.dumps(plan))
    hidden = plan["hidden"]

    result = classify_fill(plan, [i for i in range(len(uniq)) if not hidden[i]])
    result.update(classify_outline(uniq, plan, [i for i in range(len(uniq)) if hidden[i]]))

    # Footprints with no clean outline stretch inherit the type of the feature(s) covering them,
    # when those agree (confidence 0.3 marks the inference).
    cover_tree = STRtree(uniq)
    n_inherited = 0
    for i in range(len(uniq)):
        if result.get(i, (None, 0.0))[0] is not None:
            continue
        pt = Point(plan["pts"][i])
        cov = {result.get(int(j), (None, 0.0))[0] for j in cover_tree.query(pt, predicate="within") if int(j) != i}
        cov.discard(None)
        if len(cov) == 1:
            result[i] = (cov.pop(), 0.3)
            n_inherited += 1
    print(f"  inherited type from covering parcel: {n_inherited}")

    # QA: re-read a sample of visible features from the outline tiles already fetched.
    qa_agree = qa_total = 0
    outline_tiles = {tuple(map(float, p.stem.split("_")[1:])) for p in WMS_CACHE.glob("outline_*.png")}
    side = 0.5 * MAX_PX
    visible_in_outline = [i for i in range(len(uniq)) if not hidden[i]
                          and (0.5, float(int(plan["pts"][i][0] // side)), float(int(plan["pts"][i][1] // side))) in outline_tiles]
    if visible_in_outline:
        check = classify_outline(uniq, plan, visible_in_outline[:: max(1, len(visible_in_outline) // 400)])
        for i, (t, _) in check.items():
            if t is not None and result[i][0] is not None:
                qa_total += 1
                qa_agree += int(t == result[i][0])

    to_ll = Transformer.from_crs(SRS, "EPSG:4326", always_xy=True)
    lon, lat = to_ll.transform(plan["pts"][:, 0], plan["pts"][:, 1])
    pts_ll = np.column_stack([lon, lat])
    side_of_river = snake_river_side(pts_ll)
    pids = load_parcel_ids([Point(x, y) for x, y in pts_ll])

    areas = np.array([g.area for g in uniq])  # ft2
    kind = np.where(areas < 50, "point", "parcel").astype(object)
    for i in range(len(uniq)):
        if kind[i] == "parcel" and hidden[i]:
            kind[i] = "sub-parcel"
    counts = Counter()
    counts_area = {"valley_2018": Counter(), "west_bank_2015": Counter()}
    counts_kind = defaultdict(Counter)
    features = []
    low_conf = 0
    for i in range(len(uniq)):
        t, conf = result.get(i, (None, 0.0))
        t = t or "Unclassified"
        counts[t] += 1
        area = "west_bank_2015" if (side_of_river[i] == "west" and pts_ll[i][1] >= WEST_BANK_2015_MIN_LAT) else "valley_2018"
        counts_area[area][t] += 1
        counts_kind[kind[i]][t] += 1
        if conf < 0.6:
            low_conf += 1
        if t not in SEPTIC_TYPES and t != "Unknown":
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(float(pts_ll[i][0]), 6), round(float(pts_ll[i][1]), 6)]},
            "properties": {
                "id": f"swf2018_{i:05d}",
                "treatment": t,
                "septic": t in SEPTIC_TYPES,
                "feature_kind": str(kind[i]),
                "parcel_acres": round(float(areas[i]) / 43560.0, 3) if kind[i] != "point" else None,
                "pidn": pids[i],
                "inventory_as_of": 2015 if area == "west_bank_2015" else 2018,
                "side_of_snake": str(side_of_river[i]),
                "confidence": round(conf, 2),
            },
        })
    features.sort(key=lambda f: f["properties"]["id"])

    n_septic = sum(counts[t] for t in SEPTIC_TYPES)
    gen = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    geo = {
        "type": "FeatureCollection",
        "generated_at": gen,
        "name": "Teton County septic systems (2018 wastewater inventory)",
        "source": ("Nelson Engineering & Alder Environmental (2018-08-20) Sewer Lines & Wastewater Treatment map for "
                   "Teton County, TCD and Friends of Fish Creek; Teton County MapServer layer wastewaterpoly"),
        "labels": {t: TYPE_LABELS[t] for t in TYPES},
        "notes": ("Points are an interior point of each inventoried parcel, not the leachfield location. "
                  "Treatment types are as of 2018 east of the Snake River and 2015 west of it; parcels "
                  "permitted since then are not shown. Kelly, Moran, Buffalo Valley and Alta were not mapped."),
        "features": features,
    }
    summary = {
        "generated_at": gen,
        "title": "Teton County septic (small wastewater facility) inventory",
        "inventory": {
            "source": "Sewer Lines & Wastewater Treatment map (2018-08-20), Nelson Engineering and Alder Environmental "
                      "for Teton County, Teton Conservation District and Friends of Fish Creek",
            "service": f"{MAPSERV}?MAP={MAPFILE} layer wastewaterpoly (WFS geometry; TYPE recovered from WMS SLD renders)",
            "pdf": "https://www.tetonconservation.org/septic-sewer-map",
            "unique_features": len(uniq),
            "wfs_features": len(raw),
            "class_counts": {t: counts.get(t, 0) for t in TYPES + ["Unclassified"]},
            "class_counts_by_area": {s: {t: c.get(t, 0) for t in TYPES + ["Unclassified"]} for s, c in counts_area.items()},
            "west_bank_2015_min_lat": WEST_BANK_2015_MIN_LAT,
            "class_counts_by_kind": {k: dict(v) for k, v in counts_kind.items()},
            "septic_systems": n_septic,
            "septic_or_unknown_points": len(features),
            "legend_2018_east": LEGEND_2018_EAST,
            "legend_2015_west": LEGEND_2015_WEST,
            "qa": {
                "low_confidence_features": low_conf,
                "inherited_from_covering_parcel": n_inherited,
                "fill_vs_outline_agreement": round(qa_agree / qa_total, 4) if qa_total else None,
                "fill_vs_outline_checked": qa_total,
                "method": "unique-colour SLD renders; fill colour at an uncovered interior point, or outline colour for fully covered features",
            },
        },
        "wqmp_2024": {
            "source": "Trihydro (2024) Teton County Water Quality Management Plan, Vol. II App. C-2 and Vol. III Table C-3B",
            "url": "https://www.tetoncountywy.gov/DocumentCenter/View/29618/2024-Water-Quality-Plan-Final",
            "swf_mapped_2022_07_11": 2885,
            "per_system_assumptions": {"people": 3, "gpd_per_person": 82, "effluent_total_n_mg_l": 42,
                                       "flow_gpd": 246, "n_lb_per_yr": 31.4},
            "huc12": [{"name": n, "huc12": h, "systems": s, "flow_gpd": q, "n_lb_yr": l} for n, h, s, q, l in WQMP_HUC12],
            "tcd_inspections_2017_2019": {"systems": 264, "malfunctioning": 11, "malfunction_pct": 4.2,
                                          "tank_fill": {"100%": 1, "75-100%": 29, "50-75%": 21, "25-50%": 80, "0-25%": 133}},
        },
        "permits_per_year": {
            "source": "Teton County SmartGov public report 'Permit Statistics By Application Type' (no login)",
            "url": "https://co-teton-wy.smartgovcommunity.com/Public/ReportsView",
            "note": "SmartGov holds few SWF permits before 2016; SWF intake moved to SepOS (SOS Systems) in May 2025.",
            "rows": read_permit_counts(),
        },
        "title9_sizing": {
            "source": "Teton County Title 9 Small Wastewater Facility Regulations (adopted 2021-12-21)",
            "url": "https://www.tetoncountywy.gov/1843/Title-9---Small-Wastewater",
            "design_flow_gpd_by_bedrooms": {"1": 150, "2": 280, "3": 390, "4": 470, "5": 550, "6": 630, "each_additional": 80},
            "min_tank_gal": "1,000 up to 4 bedrooms, +250 per additional bedroom",
            "absorption_area": "design flow / loading rate, 0.30-0.80 gpd/ft2 by percolation rate (Table 5)",
            "groundwater_separation_ft": 4,
            "state_threshold_gpd": 2000,
        },
        "tcd_effluent_study_2022": {
            "source": "Nelson Engineering & Alder Environmental (2022) Teton County Septic System Effluent Monitoring Study",
            "url": "https://www.tetonconservation.org/septic-monitoring-study",
            "n_increase_mg_l_10ft": [0.14, 1.44],
            "n_increase_mg_l_50ft": [0.07, 0.27],
        },
    }
    # Full classified polygon layer (all types, incl. Public and Vacant) for the model catalog.
    # Cache only: it is large and the map uses the point layer.
    from shapely import set_precision
    from shapely import transform as shp_transform
    from shapely.geometry import mapping
    poly_feats = []
    for i, g in enumerate(uniq):
        t, conf = result.get(i, (None, 0.0))
        gll = shp_transform(g, lambda a: np.column_stack(to_ll.transform(a[:, 0], a[:, 1])))
        gll = set_precision(gll, 1e-6)
        if gll.is_empty:
            continue
        poly_feats.append({"type": "Feature", "geometry": mapping(gll), "properties": {
            "idx": i, "treatment": t or "Unclassified", "feature_kind": str(kind[i]),
            "side_of_snake": str(side_of_river[i]), "confidence": round(conf, 2),
            "inventory_as_of": 2015 if (side_of_river[i] == "west" and pts_ll[i][1] >= WEST_BANK_2015_MIN_LAT) else 2018,
            "pt": [round(float(pts_ll[i][0]), 6), round(float(pts_ll[i][1]), 6)]}})
    (CACHE / "inventory_polygons_wgs84.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "generated_at": gen, "features": poly_feats}, separators=(",", ":")))

    (DATA / "septic_systems.geojson").write_text(json.dumps(geo, separators=(",", ":")) + "\n")
    (DATA / "septic_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["inventory"]["class_counts"], indent=1))
    print("by area:", json.dumps(summary["inventory"]["class_counts_by_area"]))
    print("qa:", summary["inventory"]["qa"])
    print(f"wrote {len(features)} points to data/septic_systems.geojson")
    return 0


if __name__ == "__main__":
    sys.exit(main())
