#!/usr/bin/env python3
"""Build Teton County Wastewater & Septic Polygons web datasets with strict zero-PII enforcement.

Inputs:
  - /hd2/cache/powjh-water-map/septic/inventory_polygons_wgs84.geojson (12,334 features)
  - /hd2/cache/powjh-water-map/tetonwy/ownership_shp.zip
      * address.shp: geometry, community, msag_city, pidn (in-memory join key ONLY, dropped before export)
      * ownership.shp: geometry, pidn (in-memory join key ONLY), impsval > 0, accttype, tax_dist
  - data/wells.geojson (5,847 WSEO permitted wells)
  - data/septic_summary.json
  - data/flow_field.bin + data/flow_field_meta.json (M8a depth-to-water vadose_ft_x4)
  - /hd2/cache/powjh-water-map/septic/smartgov/swf_permits_by_year.csv
  - SEWERED_POLYGONS from scripts/build_valley1915_sources.py

Outputs:
  - data/wastewater_polygons.geojson (all 12,334 features, compact zero-PII properties)
  - data/wastewater_gap_summary.json (gap scorecard, sub-area reconciliation, DTW stats,
    outside-survey unsewered parcel centroids, SmartGov permit counts — strictly zero PII)
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import math
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import shapefile
from pyproj import Transformer
from shapely import STRtree
from shapely import transform as shp_transform_vec
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Point,
    Polygon,
    mapping,
    shape,
)
from shapely.ops import unary_union
from shapely.validation import make_valid

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CACHE_SEPTIC = Path("/hd2/cache/powjh-water-map/septic")
INVENTORY_GEOJSON = CACHE_SEPTIC / "inventory_polygons_wgs84.geojson"
SMARTGOV_CSV = CACHE_SEPTIC / "smartgov" / "swf_permits_by_year.csv"
OWNERSHIP_ZIP = Path("/hd2/cache/powjh-water-map/tetonwy/ownership_shp.zip")
WELLS_GEOJSON = DATA_DIR / "wells.geojson"
SEPTIC_SUMMARY_JSON = DATA_DIR / "septic_summary.json"
FLOW_BIN = DATA_DIR / "flow_field.bin"
FLOW_META_JSON = DATA_DIR / "flow_field_meta.json"

OUT_POLYGONS = DATA_DIR / "wastewater_polygons.geojson"
OUT_SUMMARY = DATA_DIR / "wastewater_gap_summary.json"

# Import SEWERED_POLYGONS from build_valley1915_sources.py
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_valley1915_sources import SEWERED_POLYGONS  # noqa: E402

TREATMENT_ORDER = (
    "Septic_Buried",
    "Septic_Raised",
    "Multiple_Types",
    "Advanced_Treatment",
    "Unknown",
    "Public",
    "VacantLot_Undeveloped",
)
SEPTIC_CLASSES = frozenset(
    {"Septic_Buried", "Septic_Raised", "Multiple_Types", "Advanced_Treatment"}
)

# Guard 2: Sewer districts & Spring Creek ISD (1D connects to Town WWTP via Gros Ventre Utility; Trihydro 2024 WQMP §4.1.3)
SEWER_TAX_DISTS = frozenset({"OJ", "4A", "4B", "1D"})

SUB_AREAS = [
    "Alta",
    "Moran / Buffalo Valley",
    "Kelly / Moose",
    "Teton Village",
    "Wilson / Fish Creek",
    "South Fall Creek",
    "Jackson / Spring Gulch",
    "South Park / Game Creek",
    "Hoback",
]
SUB_AREA_TO_IDX = {name: idx for idx, name in enumerate(SUB_AREAS)}

# Forbidden PII keys audited before writing output
FORBIDDEN_PII_KEYS = frozenset(
    {
        "owner",
        "owner_name",
        "first_name",
        "firstname",
        "last_name",
        "lastname",
        "company",
        "createdby",
        "facilityname",
        "facility_name",
        "pidn",
        "street_num",
        "st_name",
        "st_address",
        "address",
        "address2",
        "mailing",
        "mail_add",
        "accountno",
        "tax_id",
        "impsval",
        "acctval",
        "landval",
    }
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _xform_geom(geom: Any, transformer: Transformer) -> Any:
    def _fn(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        out = np.empty_like(coords, dtype=np.float64)
        out[:, 0] = xs
        out[:, 1] = ys
        if coords.shape[1] > 2:
            out[:, 2:] = coords[:, 2:]
        return out

    return shp_transform_vec(geom, _fn)


def _normalize_to_polygonal(geom: Any) -> Polygon | MultiPolygon:
    """Normalize Polygon, MultiPolygon, or GeometryCollection into a valid Polygon/MultiPolygon."""
    g = geom
    if isinstance(g, GeometryCollection):
        polys = [sub for sub in g.geoms if isinstance(sub, (Polygon, MultiPolygon)) and not sub.is_empty]
        if not polys:
            raise ValueError("GeometryCollection contains no Polygon/MultiPolygon")
        g = unary_union(polys) if len(polys) > 1 else polys[0]
    if not g.is_valid:
        g = make_valid(g)
        if isinstance(g, GeometryCollection):
            polys = [sub for sub in g.geoms if isinstance(sub, (Polygon, MultiPolygon)) and not sub.is_empty]
            g = unary_union(polys) if len(polys) > 1 else polys[0]
    if not isinstance(g, (Polygon, MultiPolygon)):
        raise ValueError(f"Expected Polygon/MultiPolygon after normalization, got {g.geom_type}")
    return g


def _round_coords_recursive(coords: Any, decimals: int = 5) -> Any:
    if isinstance(coords, (tuple, list)):
        if coords and isinstance(coords[0], (int, float)):
            return [round(float(coords[0]), decimals), round(float(coords[1]), decimals)]
        return [_round_coords_recursive(c, decimals) for c in coords]
    return coords


def _clean_ring(ring: list[list[float]]) -> list[list[float]]:
    """Drop consecutive duplicate points after rounding and ensure closed ring >= 4 coords."""
    if not ring:
        return []
    out = [ring[0]]
    for pt in ring[1:]:
        if pt[0] != out[-1][0] or pt[1] != out[-1][1]:
            out.append(pt)
    if out and (out[0][0] != out[-1][0] or out[0][1] != out[-1][1]):
        out.append(out[0])
    return out


def _clean_poly_coords(poly_coords: list[Any]) -> list[Any] | None:
    if not poly_coords:
        return None
    ext = _clean_ring(poly_coords[0])
    if len(ext) < 4:
        return None
    rings = [ext]
    for hole in poly_coords[1:]:
        ch = _clean_ring(hole)
        if len(ch) >= 4:
            rings.append(ch)
    return rings


def _geom_to_compact_geojson(geom: Polygon | MultiPolygon, *, simplify_tol: float = 2e-5) -> dict[str, Any]:
    """Simplify gently with preserve_topology=True and round to 5 decimals without collapsing rings."""
    cand = geom.simplify(simplify_tol, preserve_topology=True) if simplify_tol > 0 else geom
    if cand.is_empty or not isinstance(cand, (Polygon, MultiPolygon)):
        cand = geom

    def _encode(g: Polygon | MultiPolygon) -> dict[str, Any] | None:
        raw = mapping(g)
        gtype = raw["type"]
        rounded = _round_coords_recursive(raw["coordinates"], 5)
        if gtype == "Polygon":
            cleaned = _clean_poly_coords(rounded)
            if cleaned is None:
                return None
            return {"type": "Polygon", "coordinates": cleaned}
        if gtype == "MultiPolygon":
            cleaned_polys = []
            for p_coords in rounded:
                cp = _clean_poly_coords(p_coords)
                if cp is not None:
                    cleaned_polys.append(cp)
            if not cleaned_polys:
                return None
            if len(cleaned_polys) == 1:
                return {"type": "Polygon", "coordinates": cleaned_polys[0]}
            return {"type": "MultiPolygon", "coordinates": cleaned_polys}
        return None

    encoded = _encode(cand)
    if encoded is None:
        encoded = _encode(geom)
    if encoded is None:
        # Degenerate sub-meter sliver: construct a minimal 5-decimal triangle around centroid
        c = geom.centroid
        cx, cy = round(c.x, 5), round(c.y, 5)
        d = 1e-5
        encoded = {
            "type": "Polygon",
            "coordinates": [[[cx - d, cy - d], [cx + d, cy - d], [cx, cy + d], [cx - d, cy - d]]],
        }
    return encoded


def assign_sub_area(lon: float, lat: float, msag_city: str = "", community: str = "") -> str:
    """Assign one of the 9 Teton County sub-areas using MSAG city + valley geography."""
    mc = (msag_city or "").strip().upper()
    comm = (community or "").strip().upper()

    if mc == "ALTA" or lon < -110.97:
        return "Alta"
    if mc == "MORAN" or comm == "ORAN" or lat >= 43.75:
        return "Moran / Buffalo Valley"
    if mc in ("KELLY", "MOOSE", "GRAND TETON NATIONAL PARK") or comm == "KELLY":
        return "Kelly / Moose"
    if lat >= 43.605 and lon > -110.76:
        return "Kelly / Moose"
    if mc == "TETON VILLAGE" or comm == "ETON VILLAGE" or (lon <= -110.808 and lat >= 43.545):
        return "Teton Village"
    if mc == "HOBACK" or comm in ("HOBACK", "GRANITE CREEK") or lat < 43.372:
        return "Hoback"
    # West Bank split: Wilson / Fish Creek (north) vs South Fall Creek (south)
    if lon <= -110.815:
        if lat >= 43.455:
            return "Wilson / Fish Creek"
        return "South Fall Creek"
    if mc == "WILSON" or comm in ("ILSON", "ASPENS"):
        return "Wilson / Fish Creek" if lat >= 43.455 else "South Fall Creek"
    # East of Snake River: South Park / Game Creek vs Jackson / Spring Gulch
    if lat < 43.452:
        return "South Park / Game Creek"
    return "Jackson / Spring Gulch"


class FlowFieldDtwSampler:
    """Samples M8a modeled depth-to-water (vadose_ft_x4 / 4.0) from data/flow_field.bin."""

    def __init__(self, bin_path: Path, meta_path: Path) -> None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = bin_path.read_bytes()
        self.lon_min, self.lat_min, self.lon_max, self.lat_max = [float(v) for v in meta["bbox"]]
        self.nx = int(meta["nx"])
        self.ny = int(meta["ny"])
        self.dx = float(meta["dx_deg"])
        self.dy = float(meta["dy_deg"])

        layers = meta["layers"]
        n_cells = self.nx * self.ny

        wt_off = int(layers["wt_ft_x2"]["byte_offset"])
        vad_off = int(layers["vadose_ft_x4"]["byte_offset"])
        geol_off = int(layers["geol_class"]["byte_offset"])

        self.wt_x2 = np.frombuffer(raw, dtype="<u2", count=n_cells, offset=wt_off).reshape((self.ny, self.nx))
        self.vad_x4 = np.frombuffer(raw, dtype="<u2", count=n_cells, offset=vad_off).reshape((self.ny, self.nx))
        self.geol = np.frombuffer(raw, dtype=np.uint8, count=n_cells, offset=geol_off).reshape((self.ny, self.nx))

    def sample(self, lon: float, lat: float) -> float | None:
        if lon < self.lon_min or lon > self.lon_max or lat < self.lat_min or lat > self.lat_max:
            return None
        col = int(math.floor((lon - self.lon_min) / self.dx))
        row = int(math.floor((self.lat_max - lat) / self.dy))
        if col < 0 or col >= self.nx or row < 0 or row >= self.ny:
            return None
        if self.geol[row, col] == 0 or self.wt_x2[row, col] == 0:
            return None
        return round(float(self.vad_x4[row, col]) / 4.0, 1)


def _audit_no_pii_keys(obj: Any, path_prefix: str = "") -> None:
    """Recursively assert that no forbidden PII property key exists anywhere in the output."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_PII_KEYS:
                raise AssertionError(f"PII key {k!r} leaked at {path_prefix}.{k}")
            _audit_no_pii_keys(v, f"{path_prefix}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                _audit_no_pii_keys(item, f"{path_prefix}[{idx}]")


def _load_smartgov_permits(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not csv_path.is_file():
        return rows
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            yr_s = (r.get("year") or "").strip()
            if not yr_s.isdigit():
                continue
            res = int(r["swf_residential"]) if (r.get("swf_residential") or "").strip().isdigit() else 0
            com = int(r["swf_commercial"]) if (r.get("swf_commercial") or "").strip().isdigit() else 0
            rep = int(r["swf_repair"]) if (r.get("swf_repair") or "").strip().isdigit() else 0
            entry: dict[str, Any] = {
                "year": int(yr_s),
                "residential": res,
                "commercial": com,
                "repair": rep,
                "new_total": res + com,
            }
            note = (r.get("note") or "").strip()
            if note:
                entry["note"] = note
            rows.append(entry)
    return rows


def main() -> int:
    print("Building Teton County Wastewater & Septic Polygons datasets (zero PII)...")
    if not INVENTORY_GEOJSON.is_file():
        raise FileNotFoundError(f"Missing inventory GeoJSON: {INVENTORY_GEOJSON}")
    if not OWNERSHIP_ZIP.is_file():
        raise FileNotFoundError(f"Missing ownership shapefile zip: {OWNERSHIP_ZIP}")

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    utm_to_wgs = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    shp_to_utm = Transformer.from_crs("EPSG:3739", "EPSG:32612", always_xy=True)

    dtw_sampler = FlowFieldDtwSampler(FLOW_BIN, FLOW_META_JSON)

    # 1. Build SEWERED_POLYGONS union in UTM
    sewer_polys_utm = []
    for _name, cfg in SEWERED_POLYGONS.items():
        ext = [to_utm.transform(x, y) for x, y in cfg["coords"]]
        holes = [[to_utm.transform(x, y) for x, y in h] for h in cfg.get("exclude_coords", [])]
        sewer_polys_utm.append(Polygon(ext, holes))
    sewer_union_utm = unary_union(sewer_polys_utm)

    # 2. Load 12,334 wastewater inventory polygons
    inv_doc = json.loads(INVENTORY_GEOJSON.read_text(encoding="utf-8"))
    inv_features = inv_doc["features"]
    n_inv = len(inv_features)
    print(f"Loaded {n_inv:,} inventory features from {INVENTORY_GEOJSON.name}")

    inv_wgs: list[Polygon | MultiPolygon] = []
    inv_utm: list[Polygon | MultiPolygon] = []
    inv_meta: list[dict[str, Any]] = []
    for feat in inv_features:
        g_wgs = _normalize_to_polygonal(shape(feat["geometry"]))
        g_utm = _xform_geom(g_wgs, to_utm)
        if not g_utm.is_valid:
            g_utm = _normalize_to_polygonal(g_utm)
        inv_wgs.append(g_wgs)
        inv_utm.append(g_utm)
        inv_meta.append(feat["properties"])

    inv_tree_utm = STRtree(inv_utm)
    pub_utm = [g for g, p in zip(inv_utm, inv_meta) if p["treatment"] == "Public"]
    pub_tree_utm = STRtree(pub_utm)
    survey_hull_utm = unary_union([g.centroid for g in inv_utm]).convex_hull

    # 3. Load ownership.shp & address.shp — STRICT ZERO-PII FIELD WHITELIST ONLY
    #    pidn is used ONLY as an in-memory join/deduplication key and NEVER exported.
    by_pidn: dict[str, dict[str, Any]] = {}
    addr_points_utm: list[Point] = []
    addr_msag: list[str] = []
    addr_comm: list[str] = []
    addr_by_pidn: dict[str, list[tuple[str, str]]] = defaultdict(list)

    with zipfile.ZipFile(OWNERSHIP_ZIP) as zf:
        ro = shapefile.Reader(
            shp=zf.open("ownership/ownership.shp"),
            dbf=zf.open("ownership/ownership.dbf"),
            encoding="latin1",
        )
        ofields = [f[0] for f in ro.fields[1:]]
        i_pidn = ofields.index("pidn")
        i_imp = ofields.index("impsval")
        i_acct = ofields.index("accttype")
        i_td = ofields.index("tax_dist")

        for idx_rec, sr in enumerate(ro.iterShapeRecords()):
            if not sr.shape.points:
                continue
            rec = sr.record
            pidn = str(rec[i_pidn] or "").strip()
            imp_pos = bool(rec[i_imp] is not None and float(rec[i_imp]) > 0)
            acct = str(rec[i_acct] or "").strip()
            td = str(rec[i_td] or "").strip().upper()
            g_utm = _xform_geom(shape(sr.shape.__geo_interface__), shp_to_utm)
            if not g_utm.is_valid:
                g_utm = make_valid(g_utm)
            if isinstance(g_utm, GeometryCollection):
                polys = [sub for sub in g_utm.geoms if isinstance(sub, (Polygon, MultiPolygon))]
                if not polys:
                    continue
                g_utm = unary_union(polys) if len(polys) > 1 else polys[0]
            key = pidn if pidn else f"__anon_{idx_rec}"
            if key not in by_pidn:
                by_pidn[key] = {
                    "imp_pos": imp_pos,
                    "acct": acct,
                    "td": td,
                    "geom": g_utm,
                    "area": g_utm.area,
                }
            else:
                cur = by_pidn[key]
                if imp_pos and not cur["imp_pos"]:
                    cur["imp_pos"] = True
                    if acct:
                        cur["acct"] = acct
                    if td:
                        cur["td"] = td
                if g_utm.area > cur["area"]:
                    cur["geom"] = g_utm
                    cur["area"] = g_utm.area
                if not cur["acct"] and acct:
                    cur["acct"] = acct
                if not cur["td"] and td:
                    cur["td"] = td

        ra = shapefile.Reader(
            shp=zf.open("ownership/address.shp"),
            dbf=zf.open("ownership/address.dbf"),
            encoding="latin1",
        )
        afields = [f[0] for f in ra.fields[1:]]
        a_pidn = afields.index("pidn")
        a_comm = afields.index("community")
        a_msag = afields.index("msag_city")

        for sr in ra.iterShapeRecords():
            if not sr.shape.points:
                continue
            rec = sr.record
            x, y = sr.shape.points[0]
            ux, uy = shp_to_utm.transform(x, y)
            pt = Point(ux, uy)
            pidn = str(rec[a_pidn] or "").strip()
            comm = str(rec[a_comm] or "").strip()
            msag = str(rec[a_msag] or "").strip()
            addr_points_utm.append(pt)
            addr_comm.append(comm)
            addr_msag.append(msag)
            if pidn:
                addr_by_pidn[pidn].append((msag, comm))

    own_keys = list(by_pidn.keys())
    own_geoms = [by_pidn[k]["geom"] for k in own_keys]
    own_tree = STRtree(own_geoms)
    addr_tree = STRtree(addr_points_utm)
    print(f"Indexed {len(own_keys):,} unique ownership parcels and {len(addr_points_utm):,} E-911 address points")

    # 4. Load WSEO DOM wells for post-inventory well cross-check & outside-gap well match
    wells_doc = json.loads(WELLS_GEOJSON.read_text(encoding="utf-8"))
    dom_wells_utm: list[Point] = []
    dom_wells_yr: list[int] = []
    for feat in wells_doc["features"]:
        p = feat.get("properties") or {}
        uses = str(p.get("uses") or "").upper()
        if "DOM" not in uses:
            continue
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        pdate = str(p.get("priority_date") or "")
        yr = int(pdate[:4]) if len(pdate) >= 4 and pdate[:4].isdigit() else 0
        ux, uy = to_utm.transform(float(coords[0]), float(coords[1]))
        dom_wells_utm.append(Point(ux, uy))
        dom_wells_yr.append(yr)
    dom_well_tree = STRtree(dom_wells_utm)

    # Helper: match an inventory polygon to its owning parcel (avoiding boundary slivers)
    def match_ownership_parcel(g_utm: Polygon | MultiPolygon, rep_pt: Point) -> str | None:
        # First check enclosing ownership parcels at representative point
        hits = own_tree.query(rep_pt, predicate="intersects")
        if len(hits) > 0:
            # Prefer smallest enclosing parcel (avoids enclosing HOA common area masking a lot)
            best_ci = min(hits, key=lambda ci: own_geoms[ci].area)
            return own_keys[best_ci]
        # Fallback: max overlap ratio > 0.25
        area_g = g_utm.area
        if area_g <= 0:
            return None
        cands = own_tree.query(g_utm, predicate="intersects")
        best_ci = None
        best_ov = 0.0
        for ci in cands:
            ov = g_utm.intersection(own_geoms[ci]).area
            if ov > best_ov:
                best_ov = ov
                best_ci = ci
        if best_ci is not None and (best_ov / area_g) >= 0.25:
            return own_keys[best_ci]
        return None

    # 5. Process all 12,334 inventory features
    out_features: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    dtw_by_class: dict[str, list[float]] = defaultdict(list)
    sub_area_mapped_septic: Counter[str] = Counter()
    sub_area_mapped_all: Counter[str] = Counter()
    sub_area_vacant_unsewered: Counter[str] = Counter()
    sub_area_vacant_sewer_adj: Counter[str] = Counter()
    sub_area_unknown_likely: Counter[str] = Counter()
    sub_area_multi_addr: Counter[str] = Counter()

    # Deduplicated unique-PIDN tracking for VacantLot_Undeveloped (Guard 3)
    vacant_unsewered_pidns: set[str] = set()
    vacant_sewer_adj_pidns: set[str] = set()
    vacant_unsewered_polys = 0
    vacant_sewer_adj_polys = 0
    vacant_still_undeveloped = 0
    vacant_with_post_inv_well = 0
    vacant_prebuild_addr_only = 0  # Guard 1 diagnostic: has address point(s) but impsval==0 and no post-inv well

    unknown_likely_septic = 0
    unknown_likely_septic_shallow8 = 0
    unknown_likely_septic_shallow4 = 0
    unknown_transition = 0
    unknown_sewer_edge = 0

    multi_addr_total = 0
    multi_addr_res_ag = 0
    multi_addr_comm_exempt = 0
    multi_addr_extra_units = 0

    for idx in range(n_inv):
        g_wgs = inv_wgs[idx]
        g_utm = inv_utm[idx]
        p = inv_meta[idx]

        t = str(p["treatment"])
        y = int(p["inventory_as_of"])
        s = str(p["side_of_snake"])
        kind = str(p.get("feature_kind") or "parcel")

        class_counts[t] += 1

        c_utm = g_utm.representative_point()
        c_lon, c_lat = utm_to_wgs.transform(c_utm.x, c_utm.y)
        acres = round(g_utm.area / 4046.8564224, 2)

        # Match ownership parcel (in memory only!)
        own_key = match_ownership_parcel(g_utm, c_utm)
        own_info = by_pidn.get(own_key) if own_key else None
        imp_pos = bool(own_info["imp_pos"]) if own_info else False
        acct = own_info["acct"] if own_info else ""
        td = own_info["td"] if own_info else ""

        # Address points inside polygon
        addr_hits = addr_tree.query(g_utm, predicate="intersects")
        an = int(len(addr_hits))
        msag_hit = ""
        comm_hit = ""
        if an > 0:
            msag_hit = addr_msag[addr_hits[0]]
            comm_hit = addr_comm[addr_hits[0]]
        elif own_key and own_key in addr_by_pidn:
            msag_hit, comm_hit = addr_by_pidn[own_key][0]

        sub_area_name = assign_sub_area(c_lon, c_lat, msag_hit, comm_hit)
        sa_idx = SUB_AREA_TO_IDX[sub_area_name]
        sub_area_mapped_all[sub_area_name] += 1
        if t in SEPTIC_CLASSES:
            sub_area_mapped_septic[sub_area_name] += 1

        # Post-inventory DOM wells inside polygon
        wn = 0
        for wi in dom_well_tree.query(g_utm, predicate="intersects"):
            if dom_wells_yr[wi] > y:
                wn += 1

        # Distance to nearest Public sewer polygon (meters)
        if t == "Public":
            sd_m = 0
        else:
            nearest_pub = pub_tree_utm.nearest(g_utm)
            sd_m = int(round(g_utm.distance(pub_utm[nearest_pub])))

        in_sewer_dist = (td in SEWER_TAX_DISTS) or bool(sewer_union_utm.intersects(c_utm))

        # Sample M8a DTW
        dtw = dtw_sampler.sample(c_lon, c_lat)
        if dtw is not None:
            dtw_by_class[t].append(dtw)

        # Gap flags
        gap_flag: str | None = None
        if t == "VacantLot_Undeveloped":
            if imp_pos or wn > 0:
                if wn > 0:
                    vacant_with_post_inv_well += 1
                pidn_dedup_key = own_key if (own_key and not own_key.startswith("__anon_")) else f"__poly_{idx}"
                if sd_m > 50 and not in_sewer_dist:
                    gap_flag = "vacant_built_unsewered"
                    vacant_unsewered_polys += 1
                    if pidn_dedup_key not in vacant_unsewered_pidns:
                        vacant_unsewered_pidns.add(pidn_dedup_key)
                        sub_area_vacant_unsewered[sub_area_name] += 1
                else:
                    gap_flag = "vacant_built_sewer_adj"
                    vacant_sewer_adj_polys += 1
                    if pidn_dedup_key not in vacant_sewer_adj_pidns:
                        vacant_sewer_adj_pidns.add(pidn_dedup_key)
                        sub_area_vacant_sewer_adj[sub_area_name] += 1
            else:
                vacant_still_undeveloped += 1
                if an > 0:
                    vacant_prebuild_addr_only += 1
        elif t == "Unknown":
            if in_sewer_dist or sd_m <= 50:
                gap_flag = "unknown_sewer_edge"
                unknown_sewer_edge += 1
            elif sd_m > 150:
                gap_flag = "unknown_likely_septic"
                unknown_likely_septic += 1
                sub_area_unknown_likely[sub_area_name] += 1
                if dtw is not None and dtw <= 8.0:
                    unknown_likely_septic_shallow8 += 1
                if dtw is not None and dtw <= 4.0:
                    unknown_likely_septic_shallow4 += 1
            else:
                unknown_transition += 1
        elif t in SEPTIC_CLASSES and an >= 2:
            gap_flag = "multi_addr_septic"
            multi_addr_total += 1
            multi_addr_extra_units += an - 1
            sub_area_multi_addr[sub_area_name] += 1
            if acct in ("Residential", "Agricultural", "Res Vacant Land", "Mobile Home", ""):
                multi_addr_res_ag += 1
            else:
                multi_addr_comm_exempt += 1

        # Build compact zero-PII feature properties
        props: dict[str, Any] = {
            "i": idx,
            "t": t,
            "y": y,
            "s": s,
            "sa": sa_idx,
            "ac": acres,
            "sd": sd_m,
        }
        if dtw is not None:
            props["dtw"] = dtw
        if gap_flag is not None:
            props["g"] = gap_flag
        if an > 0:
            props["an"] = an
        if wn > 0:
            props["wn"] = wn
        if kind != "parcel":
            props["k"] = kind

        # Geometry encoding: emit Point for 2-ft condo dots, simplified Polygon/MultiPolygon for parcels
        if kind == "point":
            geom_json = {
                "type": "Point",
                "coordinates": [round(c_lon, 5), round(c_lat, 5)],
            }
        else:
            geom_json = _geom_to_compact_geojson(g_wgs, simplify_tol=2.5e-5)

        out_features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": geom_json,
            }
        )

    # 6. Bucket 2: Outside-survey unsewered improved parcels (> 100 m from any wastewaterpoly polygon)
    outside_gap_points: list[list[Any]] = []
    sub_area_outside_all: Counter[str] = Counter()
    sub_area_outside_out_hull: Counter[str] = Counter()
    sub_area_outside_in_hull: Counter[str] = Counter()
    outside_with_well = 0
    outside_dtw_vals: list[float] = []
    outside_excluded_spring_creek_1d = 0
    outside_excluded_sewer_districts = 0

    for own_key, info in by_pidn.items():
        if not info["imp_pos"]:
            continue
        td = info["td"]
        g_utm = info["geom"]
        c_utm = g_utm.representative_point()

        if td == "1D":
            outside_excluded_spring_creek_1d += 1
            continue
        if td in SEWER_TAX_DISTS or sewer_union_utm.intersects(c_utm):
            outside_excluded_sewer_districts += 1
            continue

        ni = inv_tree_utm.nearest(g_utm)
        dist_any = g_utm.distance(inv_utm[ni])
        if dist_any <= 100.0:
            continue

        c_lon, c_lat = utm_to_wgs.transform(c_utm.x, c_utm.y)
        msag_o, comm_o = ("", "")
        if own_key in addr_by_pidn:
            msag_o, comm_o = addr_by_pidn[own_key][0]
        sa_name = assign_sub_area(c_lon, c_lat, msag_o, comm_o)
        sa_idx = SUB_AREA_TO_IDX[sa_name]

        in_hull = 1 if survey_hull_utm.contains(c_utm) else 0
        # Check if a DOM well sits on or within 100 m of this improved parcel
        has_well = 0
        nearest_w_idx = dom_well_tree.nearest(g_utm)
        if g_utm.distance(dom_wells_utm[nearest_w_idx]) <= 100.0:
            has_well = 1
            outside_with_well += 1

        dtw = dtw_sampler.sample(c_lon, c_lat)
        if dtw is not None:
            outside_dtw_vals.append(dtw)

        outside_gap_points.append([round(c_lon, 4), round(c_lat, 4), sa_idx, in_hull, has_well, dtw])
        sub_area_outside_all[sa_name] += 1
        if in_hull:
            sub_area_outside_in_hull[sa_name] += 1
        else:
            sub_area_outside_out_hull[sa_name] += 1

    # Deterministic ordering of outside_gap_points by sub-area then lat/lon
    outside_gap_points.sort(key=lambda row: (row[2], -row[1], row[0]))

    # 7. Compute DTW statistics by treatment class
    dtw_stats_by_class: dict[str, dict[str, Any]] = {}
    for cls in TREATMENT_ORDER:
        vals = dtw_by_class.get(cls, [])
        if vals:
            dtw_stats_by_class[cls] = {
                "in_domain_count": len(vals),
                "median_ft": round(float(statistics.median(vals)), 1),
                "p25_ft": round(float(np.percentile(vals, 25)), 1),
                "p75_ft": round(float(np.percentile(vals, 75)), 1),
                "le_4ft_count": sum(1 for v in vals if v <= 4.0),
                "le_8ft_count": sum(1 for v in vals if v <= 8.0),
            }
        else:
            dtw_stats_by_class[cls] = {
                "in_domain_count": 0,
                "median_ft": None,
                "p25_ft": None,
                "p75_ft": None,
                "le_4ft_count": 0,
                "le_8ft_count": 0,
            }

    # Aggregate mapped septic DTW stats
    all_septic_dtw = [v for c in SEPTIC_CLASSES for v in dtw_by_class.get(c, [])]
    dtw_stats_by_class["All_Mapped_Septic"] = {
        "in_domain_count": len(all_septic_dtw),
        "median_ft": round(float(statistics.median(all_septic_dtw)), 1) if all_septic_dtw else None,
        "le_4ft_count": sum(1 for v in all_septic_dtw if v <= 4.0),
        "le_8ft_count": sum(1 for v in all_septic_dtw if v <= 8.0),
    }

    # 8. Reconciliation totals
    mapped_septic_total = sum(class_counts[c] for c in SEPTIC_CLASSES)
    outside_total = len(outside_gap_points)
    outside_out_hull = sum(1 for r in outside_gap_points if r[3] == 0)
    outside_in_hull = sum(1 for r in outside_gap_points if r[3] == 1)
    vacant_unsewered_unique = len(vacant_unsewered_pidns)
    vacant_sewer_adj_unique = len(vacant_sewer_adj_pidns)

    # Low = mapped septic + outside-survey outside-hull + unsewered built vacant + likely-septic unknown
    # Conservative range matches Carbon's reconciliation:
    #   Low:  mapped (1,988) + outside_all (1,233) + vacant_unsewered (~169) -> ~3,390 (or out-of-hull + 50% in-hull)
    #   Let's compute transparent Low / High bounds directly from the measured buckets:
    #   Low  = mapped_septic + outside_out_hull + vacant_unsewered_unique + round(0.5 * unknown_likely_septic)
    #   Mid  = mapped_septic + outside_total + vacant_unsewered_unique
    #   High = mapped_septic + outside_total + vacant_unsewered_unique + unknown_likely_septic
    est_countywide_low = mapped_septic_total + outside_out_hull + vacant_unsewered_unique + round(0.5 * outside_in_hull)
    est_countywide_high = mapped_septic_total + outside_total + vacant_unsewered_unique + unknown_likely_septic

    smartgov_rows = _load_smartgov_permits(SMARTGOV_CSV)
    smartgov_2019_2025 = sum(r["new_total"] for r in smartgov_rows if 2019 <= r["year"] <= 2025)
    smartgov_2022_2025 = sum(r["new_total"] for r in smartgov_rows if 2022 <= r["year"] <= 2025)
    smartgov_2023_2025 = sum(r["new_total"] for r in smartgov_rows if 2023 <= r["year"] <= 2025)

    # Load Trihydro WQMP total from septic_summary.json if present
    trihydro_wqmp_2022 = 2885
    if SEPTIC_SUMMARY_JSON.is_file():
        ss = json.loads(SEPTIC_SUMMARY_JSON.read_text(encoding="utf-8"))
        trihydro_wqmp_2022 = int(ss.get("wqmp_2024", {}).get("total_septic_systems", 2885))

    # Sub-area breakdown table
    sub_area_breakdown = []
    for idx_sa, name in enumerate(SUB_AREAS):
        sub_area_breakdown.append(
            {
                "id": idx_sa,
                "name": name,
                "mapped_polygons": int(sub_area_mapped_all[name]),
                "mapped_septic": int(sub_area_mapped_septic[name]),
                "outside_unsewered": int(sub_area_outside_all[name]),
                "outside_out_hull": int(sub_area_outside_out_hull[name]),
                "outside_in_hull": int(sub_area_outside_in_hull[name]),
                "vacant_built_unsewered": int(sub_area_vacant_unsewered[name]),
                "vacant_built_sewer_adj": int(sub_area_vacant_sewer_adj[name]),
                "unknown_likely_septic": int(sub_area_unknown_likely[name]),
                "multi_addr_septic": int(sub_area_multi_addr[name]),
            }
        )

    generated_at = _utc_now_iso()

    # 9. Assemble output documents
    polygons_doc: dict[str, Any] = {
        "type": "FeatureCollection",
        "meta": {
            "generated_at": generated_at,
            "source": "Teton County Sewer Lines & Wastewater Treatment map (2018-08-20, Nelson Engineering & Alder Environmental; West Bank 2015 / Valley East 2018) cross-checked against Teton County Assessor/GIS ownership & E-911 (zero PII), WSEO DOM wells, and M8a depth-to-water.",
            "feature_count": len(out_features),
            "sub_areas": SUB_AREAS,
            "treatment_classes": list(TREATMENT_ORDER),
            "pii_free": True,
        },
        "features": out_features,
    }

    summary_doc: dict[str, Any] = {
        "version": 1,
        "generated_at": generated_at,
        "pii_free": True,
        "inventory": {
            "total_features": len(out_features),
            "polygon_features": sum(1 for f in out_features if f["geometry"]["type"] != "Point"),
            "point_features": sum(1 for f in out_features if f["geometry"]["type"] == "Point"),
            "mapped_septic_total": mapped_septic_total,
            "class_counts": {c: int(class_counts[c]) for c in TREATMENT_ORDER},
            "survey_years": {"west_bank": 2015, "valley_east": 2018},
        },
        "reconciliation": {
            "mapped_2015_2018": mapped_septic_total,
            "estimated_countywide_low": est_countywide_low,
            "estimated_countywide_high": est_countywide_high,
            "trihydro_wqmp_2022": trihydro_wqmp_2022,
            "smartgov_new_2019_2025": smartgov_2019_2025,
            "smartgov_new_2022_2025": smartgov_2022_2025,
            "smartgov_new_2023_2025": smartgov_2023_2025,
            "trihydro_plus_smartgov_2023_2025": trihydro_wqmp_2022 + smartgov_2023_2025,
            "trihydro_plus_smartgov_2022_2025": trihydro_wqmp_2022 + smartgov_2022_2025,
            "note": (
                "Reconciles the 2015 West Bank / 2018 Valley East parcel map (1,988 mapped septic systems) "
                "against post-inventory construction, improved parcels outside the 2018 survey footprint "
                "(Alta, Moran/Buffalo Valley, Kelly/Moose, Hoback canyon, hillside pockets), and legacy "
                "Unknown structures >150 m from public sewer. Excludes Town of Jackson (OJ), TVWSD/APWSD "
                "(4A/4B), Spring Creek ISD (1D; connected to Town WWTP via Gros Ventre Utility), and "
                "mapped sewer districts."
            ),
        },
        "gaps": {
            "vacant_built": {
                "unsewered_unique_parcels": vacant_unsewered_unique,
                "unsewered_polygons": vacant_unsewered_polys,
                "sewer_adj_unique_parcels": vacant_sewer_adj_unique,
                "sewer_adj_polygons": vacant_sewer_adj_polys,
                "still_undeveloped_polygons": vacant_still_undeveloped,
                "with_post_inventory_dom_well": vacant_with_post_inv_well,
                "prebuild_addr_without_imps_excluded": vacant_prebuild_addr_only,
                "rule": "VacantLot_Undeveloped polygons with assessor impsval > 0 or a post-inventory DOM well (>2015 west / >2018 east), split at 50 m from Public sewer and outside sewer districts.",
            },
            "outside_survey": {
                "total_unsewered_improved": outside_total,
                "outside_convex_hull": outside_out_hull,
                "inside_hull_unmapped_pockets": outside_in_hull,
                "with_dom_well_100m": outside_with_well,
                "excluded_spring_creek_1d": outside_excluded_spring_creek_1d,
                "excluded_sewer_districts": outside_excluded_sewer_districts,
                "median_dtw_ft": round(float(statistics.median(outside_dtw_vals)), 1) if outside_dtw_vals else None,
                "rule": "Unique improved parcels (impsval > 0, deduplicated by PIDN) >100 m from any wastewaterpoly polygon, excluding tax districts OJ/4A/4B/1D and mapped sewer districts.",
            },
            "unknown_structures": {
                "total_unknown": int(class_counts["Unknown"]),
                "likely_septic_gt_150m": unknown_likely_septic,
                "likely_septic_dtw_le_8ft": unknown_likely_septic_shallow8,
                "likely_septic_dtw_le_4ft": unknown_likely_septic_shallow4,
                "transition_50_to_150m": unknown_transition,
                "sewer_edge_le_50m_or_dist": unknown_sewer_edge,
                "rule": "283 mapped Unknown polygons (structure visible, no permit on file) split by distance to nearest Public sewer polygon.",
            },
            "multi_addr_septic": {
                "total_parcels": multi_addr_total,
                "res_ag_parcels": multi_addr_res_ag,
                "commercial_exempt_parcels": multi_addr_comm_exempt,
                "extra_address_units": multi_addr_extra_units,
                "rule": "Mapped septic polygons containing >=2 E-911 address points (candidate ADU, guest house, or multi-structure septic loading).",
            },
        },
        "dtw_by_class": dtw_stats_by_class,
        "sub_areas": SUB_AREAS,
        "sub_area_breakdown": sub_area_breakdown,
        "outside_gap_schema": ["lon", "lat", "sa_idx", "in_hull", "has_well", "dtw_ft"],
        "outside_gap_points": outside_gap_points,
        "smartgov_permits": smartgov_rows,
        "sources": [
            {
                "label": "Teton County Sewer Lines & Wastewater Treatment Map (2018-08-20)",
                "agency": "Nelson Engineering & Alder Environmental for Teton County, TCD & POWJH",
                "url": "https://www.tetonconservation.org/septic-sewer-map",
            },
            {
                "label": "Teton County Water Quality Management Plan (2024, Vol. III Table C-3B & §4.1.3 / §6.3.1)",
                "agency": "Trihydro Corp. / Teton County Engineering",
                "url": "https://www.tetoncountywy.gov/2522/Water-Quality-Management-Plan",
            },
            {
                "label": "Teton County SmartGov SWF Permit Counts (2008–2025)",
                "agency": "Teton County Planning & Building / Engineering",
                "url": "https://www.tetoncountywy.gov/2522/Water-Quality-Management-Plan",
            },
            {
                "label": "WSEO Permitted Wells & M8a 3D Groundwater Model Depth-to-Water",
                "agency": "Wyoming State Engineer's Office / Explore Teton Water",
                "url": "https://seoweb.wyo.gov/e-Permit/Common/Login.aspx",
            },
        ],
    }

    # Strict zero-PII audit before writing disk
    _audit_no_pii_keys(polygons_doc, "polygons")
    _audit_no_pii_keys(summary_doc, "summary")

    poly_bytes = json.dumps(polygons_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    OUT_POLYGONS.write_bytes(poly_bytes)
    poly_gz = len(gzip.compress(poly_bytes, compresslevel=6))

    sum_bytes = (json.dumps(summary_doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    OUT_SUMMARY.write_bytes(sum_bytes)
    sum_gz = len(gzip.compress(sum_bytes, compresslevel=6))

    print(f"Wrote {OUT_POLYGONS}: {len(poly_bytes)/1024/1024:.2f} MB raw | {poly_gz/1024:.1f} KB gzip ({len(out_features):,} features)")
    print(f"Wrote {OUT_SUMMARY}: {len(sum_bytes)/1024:.1f} KB raw | {sum_gz/1024:.1f} KB gzip ({len(outside_gap_points):,} outside gap points)")
    print("Reconciliation summary:")
    print(f"  Mapped septic (2015/2018): {mapped_septic_total:,}")
    print(f"  Vacant built unsewered:    {vacant_unsewered_unique:,} unique parcels ({vacant_unsewered_polys:,} polys) | sewer-adj: {vacant_sewer_adj_unique:,} unique ({vacant_sewer_adj_polys:,} polys)")
    print(f"  Outside survey (>100m):    {outside_total:,} ({outside_out_hull:,} out-hull, {outside_in_hull:,} in-hull)")
    print(f"  Unknown (>150m septic):    {unknown_likely_septic:,} ({unknown_likely_septic_shallow8:,} <=8ft WT) | transition: {unknown_transition:,} | sewer edge: {unknown_sewer_edge:,}")
    print(f"  Multi-addr septic lots:    {multi_addr_total:,} ({multi_addr_res_ag:,} Res/Ag, {multi_addr_comm_exempt:,} Comm/Exempt)")
    print(f"  Estimated countywide:      {est_countywide_low:,}–{est_countywide_high:,} vs Trihydro {trihydro_wqmp_2022:,} + SmartGov 22-25 ({smartgov_2022_2025:,})")
    print("DTW median by class:")
    for c in ("Septic_Raised", "Septic_Buried", "Unknown", "Public"):
        st = dtw_stats_by_class[c]
        print(f"  {c:22s}: median={st['median_ft']} ft, <=4ft={st['le_4ft_count']}, <=8ft={st['le_8ft_count']} (n={st['in_domain_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
