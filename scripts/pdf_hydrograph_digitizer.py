#!/home/dev/.venv/bin/python
"""Reusable dual-engine PDF chart & hydrograph digitizer.

Supports:
1. Excel SCN/ICC PDF vector chart & cross-section extraction (CTM-aware pypdf
   ContentStream parser with G(0.5) plot-frame detection, linear/inverted/log10
   axes, stitched polylines, filled dashed-line polygons, and batched markers).
2. OpenCV RGBA color-mask raster hydrograph digitization for WellData plots
   (exact frame detection, interior Jan 1 vertical gridline calendar anchoring,
   continuous vs. dotted-gap separation, and visual QA overlay generation).

CLI usage:
    /home/dev/.venv/bin/python scripts/pdf_hydrograph_digitizer.py \
        --pdf "/hd2/data/powjh-water-map/inputs/Teton Co West Bank GW Study.pdf" \
        --mode frames --page 24
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

ColorSpec = tuple[str, tuple[float, ...]]


@dataclass
class VectorPrimitive:
    op: str
    stroke_color: ColorSpec | None
    fill_color: ColorSpec | None
    line_width: float
    dash: tuple[tuple[float, ...], float] | None
    items: list[tuple[Any, ...]]
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]


@dataclass
class AxisSpec:
    min_val: float
    max_val: float
    inverted: bool = False
    log10: bool = False

    def pdf_to_val(self, coord: float, p0: float, p1: float) -> float:
        """Map PDF coordinate in [p0, p1] (bottom->top or left->right) to value.

        For Y axes in PDF space, p0 = frame_y0 (bottom), p1 = frame_y1 (top).
        If inverted=False: p0 -> min_val, p1 -> max_val.
        If inverted=True:  p1 (top) -> min_val, p0 (bottom) -> max_val.
        For X axes in PDF space, p0 = frame_x0 (left), p1 = frame_x1 (right).
        If inverted=False: p0 -> min_val, p1 -> max_val.
        If inverted=True:  p0 (left) -> max_val, p1 (right) -> min_val.
        """
        frac = (coord - p0) / (p1 - p0)
        if self.inverted:
            frac = 1.0 - frac
        if self.log10:
            lo = math.log10(self.min_val)
            hi = math.log10(self.max_val)
            return 10.0 ** (lo + frac * (hi - lo))
        return self.min_val + frac * (self.max_val - self.min_val)

    def val_to_pdf(self, val: float, p0: float, p1: float) -> float:
        if self.log10:
            lo = math.log10(self.min_val)
            hi = math.log10(self.max_val)
            frac = (math.log10(val) - lo) / (hi - lo)
        else:
            frac = (val - self.min_val) / (self.max_val - self.min_val)
        if self.inverted:
            frac = 1.0 - frac
        return p0 + frac * (p1 - p0)


@dataclass
class SeriesSpec:
    name: str
    mode: str  # "polyline", "dashed_fill", "marker_circle", "marker_square", "marker_triangle", "marker_rect", "image"
    rgb: tuple[float, float, float] | None = None
    gray: float | None = None
    color_tol: float = 0.08
    min_lw: float = 0.0
    max_lw: float = 10.0
    y_axis_name: str = "left"  # "left" or "right"


# ---------------------------------------------------------------------------
# Color & CTM helpers
# ---------------------------------------------------------------------------


def _mat_mul(m1: list[float], m2: list[float]) -> list[float]:
    return [
        m1[0] * m2[0] + m1[1] * m2[2],
        m1[0] * m2[1] + m1[1] * m2[3],
        m1[2] * m2[0] + m1[3] * m2[2],
        m1[2] * m2[1] + m1[3] * m2[3],
        m1[4] * m2[0] + m1[5] * m2[2] + m2[4],
        m1[4] * m2[1] + m1[5] * m2[3] + m2[5],
    ]


def _xform(ctm: list[float], x: float, y: float) -> tuple[float, float]:
    return (
        ctm[0] * x + ctm[2] * y + ctm[4],
        ctm[1] * x + ctm[3] * y + ctm[5],
    )


def color_matches(
    col: ColorSpec | None,
    rgb: tuple[float, float, float] | None = None,
    gray: float | None = None,
    tol: float = 0.08,
) -> bool:
    if col is None:
        return False
    space, vals = col
    if rgb is not None:
        if len(vals) == 3:
            return all(abs(a - b) <= tol for a, b in zip(vals, rgb))
        if len(vals) == 1 and rgb[0] == rgb[1] == rgb[2]:
            return abs(vals[0] - rgb[0]) <= tol
        return False
    if gray is not None:
        if len(vals) == 1:
            return abs(vals[0] - gray) <= tol
        if len(vals) == 3:
            return all(abs(v - gray) <= tol for v in vals)
        return False
    return True


def _items_bbox(items: list[tuple[Any, ...]]) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for it in items:
        kind = it[0]
        if kind in ("m", "l"):
            xs.append(it[1])
            ys.append(it[2])
        elif kind == "c":
            xs.extend([it[1][0], it[2][0], it[3][0]])
            ys.extend([it[1][1], it[2][1], it[3][1]])
        elif kind in ("re", "img"):
            xs.extend([it[1], it[1] + it[3]])
            ys.extend([it[2], it[2] + it[4]])
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------------------
# Engine 1: Excel SCN/ICC PDF Vector Extractor
# ---------------------------------------------------------------------------


def extract_excel_vector_page(
    reader: PdfReader, page_num_1based: int
) -> tuple[tuple[float, float], list[VectorPrimitive]]:
    """Parse all painted vector primitives and image placements on a PDF page."""
    page = reader.pages[page_num_1based - 1]
    mb = page.mediabox
    page_size = (float(mb.right) - float(mb.left), float(mb.top) - float(mb.bottom))
    cs = ContentStream(page.get_contents(), reader)

    ctm = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    stroke_col: ColorSpec | None = None
    fill_col: ColorSpec | None = None
    lw = 1.0
    dash: tuple[tuple[float, ...], float] | None = None
    stack: list[tuple[list[float], ColorSpec | None, ColorSpec | None, float, Any]] = []

    cur_items: list[tuple[Any, ...]] = []
    primitives: list[VectorPrimitive] = []

    for operands, op in cs.operations:
        op_s = op.decode("latin1") if isinstance(op, bytes) else str(op)
        if op_s == "q":
            stack.append((list(ctm), stroke_col, fill_col, lw, dash))
        elif op_s == "Q":
            if stack:
                ctm, stroke_col, fill_col, lw, dash = stack.pop()
        elif op_s == "cm":
            ctm = _mat_mul([float(v) for v in operands], ctm)
        elif op_s == "G":
            stroke_col = ("G", (round(float(operands[0]), 4),))
        elif op_s == "g":
            fill_col = ("g", (round(float(operands[0]), 4),))
        elif op_s == "RG":
            stroke_col = ("RG", tuple(round(float(v), 4) for v in operands[:3]))
        elif op_s == "rg":
            fill_col = ("rg", tuple(round(float(v), 4) for v in operands[:3]))
        elif op_s == "SCN":
            nums = tuple(round(float(v), 4) for v in operands if not isinstance(v, str))
            if nums:
                stroke_col = ("SCN", nums)
        elif op_s == "scn":
            nums = tuple(round(float(v), 4) for v in operands if not isinstance(v, str))
            if nums:
                fill_col = ("scn", nums)
        elif op_s == "w":
            lw = float(operands[0])
        elif op_s == "d":
            arr = tuple(round(float(v), 3) for v in operands[0])
            dash = (arr, round(float(operands[1]), 3))
        elif op_s in ("m", "l"):
            x, y = _xform(ctm, float(operands[0]), float(operands[1]))
            cur_items.append((op_s, x, y))
        elif op_s == "c":
            p1 = _xform(ctm, float(operands[0]), float(operands[1]))
            p2 = _xform(ctm, float(operands[2]), float(operands[3]))
            p3 = _xform(ctm, float(operands[4]), float(operands[5]))
            cur_items.append(("c", p1, p2, p3))
        elif op_s == "re":
            rx, ry, rw, rh = [float(v) for v in operands]
            p0 = _xform(ctm, rx, ry)
            p1 = _xform(ctm, rx + rw, ry + rh)
            cur_items.append(
                (
                    "re",
                    min(p0[0], p1[0]),
                    min(p0[1], p1[1]),
                    abs(p1[0] - p0[0]),
                    abs(p1[1] - p0[1]),
                )
            )
        elif op_s == "Do":
            p0 = _xform(ctm, 0.0, 0.0)
            p1 = _xform(ctm, 1.0, 1.0)
            x0, y0 = min(p0[0], p1[0]), min(p0[1], p1[1])
            w_, h_ = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
            bbox = (x0, y0, x0 + w_, y0 + h_)
            primitives.append(
                VectorPrimitive(
                    op="Do",
                    stroke_color=stroke_col,
                    fill_color=fill_col,
                    line_width=lw,
                    dash=dash,
                    items=[("img", x0, y0, w_, h_)],
                    bbox=bbox,
                    centroid=(x0 + w_ * 0.5, y0 + h_ * 0.5),
                )
            )
        elif op_s in ("S", "s", "f", "F", "f*", "B", "B*"):
            if cur_items:
                bbox = _items_bbox(cur_items)
                if bbox is not None:
                    cx = 0.5 * (bbox[0] + bbox[2])
                    cy = 0.5 * (bbox[1] + bbox[3])
                    primitives.append(
                        VectorPrimitive(
                            op=op_s,
                            stroke_color=stroke_col,
                            fill_color=fill_col,
                            line_width=lw,
                            dash=dash,
                            items=list(cur_items),
                            bbox=bbox,
                            centroid=(cx, cy),
                        )
                    )
            cur_items = []
        elif op_s == "n":
            cur_items = []

    return page_size, primitives


def detect_excel_plot_frames(
    primitives: list[VectorPrimitive],
    min_width: float = 150.0,
    min_height: float = 80.0,
) -> list[tuple[float, float, float, float]]:
    """Detect exact Excel plot-area frames (x0, y0, x1, y1), sorted top-to-bottom."""
    frames: list[tuple[float, float, float, float]] = []
    for pr in primitives:
        if (
            pr.op in ("S", "s")
            and color_matches(pr.stroke_color, gray=0.5, tol=0.05)
            and len(pr.items) == 8
            and all(it[0] in ("m", "l") for it in pr.items)
        ):
            w = pr.bbox[2] - pr.bbox[0]
            h = pr.bbox[3] - pr.bbox[1]
            if w >= min_width and h >= min_height:
                frames.append(pr.bbox)

    if not frames:
        # Fallback: thin horizontal gridlines spanning wide width
        hlines = [
            pr.bbox
            for pr in primitives
            if pr.op == "S"
            and pr.line_width <= 0.12
            and len(pr.items) == 2
            and abs(pr.bbox[3] - pr.bbox[1]) < 0.5
            and (pr.bbox[2] - pr.bbox[0]) >= min_width
        ]
        if len(hlines) >= 2:
            x0 = min(b[0] for b in hlines)
            x1 = max(b[2] for b in hlines)
            y0 = min(b[1] for b in hlines)
            y1 = max(b[3] for b in hlines)
            if y1 - y0 >= min_height:
                frames.append((x0, y0, x1, y1))

    # Deduplicate near-identical boxes and sort top-to-bottom (-y1)
    frames.sort(key=lambda b: -b[3])
    dedup: list[tuple[float, float, float, float]] = []
    for f in frames:
        if not any(all(abs(a - b) < 2.0 for a, b in zip(f, g)) for g in dedup):
            dedup.append(f)
    return dedup


def _in_frame(
    x: float, y: float, frame: tuple[float, float, float, float], pad: float = 4.0
) -> bool:
    return (
        frame[0] - pad <= x <= frame[2] + pad
        and frame[1] - pad <= y <= frame[3] + pad
    )


def extract_xsec_markers(
    primitives: list[VectorPrimitive],
    frame: tuple[float, float, float, float],
    x_axis: AxisSpec,
    y_axis: AxisSpec,
    pad: float = 5.0,
) -> dict[str, list[dict[str, float]]]:
    """Extract exact cross-section marker vertices from Excel vector PDF streams.

    Returns dict with keys:
      - 'surface_elevation': maroon filled triangles B* scn~(0.502, 0, 0)
      - 'well_bottom':       red filled horizontal dashes B* re scn~(1, 0, 0)
      - 'early_summer':      blue filled Bezier circles B* c scn~(0.2, 0.396, 1.0)
      - 'late_fall':         blue stroked open squares S re SCN~(0.2, 0.396, 1.0)
    """
    raw: dict[str, list[tuple[float, float]]] = {
        "surface_elevation": [],
        "well_bottom": [],
        "early_summer": [],
        "late_fall": [],
    }

    for pr in primitives:
        # 1. Surface elevation: filled maroon triangles
        if (
            pr.op in ("B*", "B", "f*", "f")
            and color_matches(pr.fill_color, rgb=(0.502, 0.0, 0.0), tol=0.06)
            and any(it[0] == "l" for it in pr.items)
            and len(pr.items) <= 6
        ):
            cx, cy = pr.centroid
            if _in_frame(cx, cy, frame, pad):
                # Triangle marker center: bbox midpoint (matches Excel plot point exact center)
                raw["surface_elevation"].append((cx, cy))

        # 2. Bottom of well: filled red horizontal dash rectangles
        elif (
            pr.op in ("B*", "B", "f*", "f")
            and color_matches(pr.fill_color, rgb=(1.0, 0.0, 0.0), tol=0.06)
            and all(it[0] == "re" for it in pr.items)
        ):
            for it in pr.items:
                _, rx, ry, rw, rh = it
                cx, cy = rx + rw * 0.5, ry + rh * 0.5
                if rw < 15.0 and rh < 15.0 and _in_frame(cx, cy, frame, pad):
                    raw["well_bottom"].append((cx, cy))

        # 3. Early summer: filled blue Bezier circles (light blue or pure blue on p. 38)
        elif (
            pr.op in ("B*", "B", "f*", "f")
            and (
                color_matches(pr.fill_color, rgb=(0.2, 0.396, 1.0), tol=0.06)
                or color_matches(pr.fill_color, rgb=(0.0, 0.0, 1.0), tol=0.06)
            )
            and any(it[0] == "c" for it in pr.items)
        ):
            cx, cy = pr.centroid
            bw = pr.bbox[2] - pr.bbox[0]
            bh = pr.bbox[3] - pr.bbox[1]
            if bw < 15.0 and bh < 15.0 and _in_frame(cx, cy, frame, pad):
                raw["early_summer"].append((cx, cy))

        # 4. Late fall: stroked blue open square rectangles (often batched in 1 S op)
        elif (
            pr.op in ("S", "s")
            and (
                color_matches(pr.stroke_color, rgb=(0.2, 0.396, 1.0), tol=0.06)
                or color_matches(pr.stroke_color, rgb=(0.0, 0.0, 1.0), tol=0.06)
            )
            and all(it[0] == "re" for it in pr.items)
        ):
            for it in pr.items:
                _, rx, ry, rw, rh = it
                cx, cy = rx + rw * 0.5, ry + rh * 0.5
                if 1.0 < rw < 15.0 and 1.0 < rh < 15.0 and _in_frame(cx, cy, frame, pad):
                    raw["late_fall"].append((cx, cy))

    out: dict[str, list[dict[str, float]]] = {}
    for key, pts in raw.items():
        # Deduplicate points within 0.5 pt and sort left-to-right in PDF X
        pts.sort(key=lambda p: p[0])
        dedup: list[tuple[float, float]] = []
        for x_pt, y_pt in pts:
            if not dedup or math.hypot(x_pt - dedup[-1][0], y_pt - dedup[-1][1]) > 0.5:
                dedup.append((x_pt, y_pt))
        out[key] = [
            {
                "x_pdf": round(x_pt, 3),
                "y_pdf": round(y_pt, 3),
                "x_val": x_axis.pdf_to_val(x_pt, frame[0], frame[2]),
                "y_val": y_axis.pdf_to_val(y_pt, frame[1], frame[3]),
            }
            for x_pt, y_pt in dedup
        ]
    return out


def extract_excel_vector_chart(
    primitives: list[VectorPrimitive],
    frame: tuple[float, float, float, float],
    x_axis: AxisSpec,
    y_left: AxisSpec,
    series_specs: list[SeriesSpec],
    y_right: AxisSpec | None = None,
    pad: float = 3.0,
) -> dict[str, list[dict[str, float]]]:
    """Extract one or more named vector series inside an Excel chart plot frame."""
    results: dict[str, list[dict[str, float]]] = {}

    for spec in series_specs:
        y_ax = y_left if spec.y_axis_name == "left" else (y_right or y_left)
        pts_pdf: list[tuple[float, float]] = []

        if spec.mode == "polyline":
            for pr in primitives:
                if pr.op not in ("S", "s"):
                    continue
                if not (spec.min_lw <= pr.line_width <= spec.max_lw):
                    continue
                if not color_matches(
                    pr.stroke_color, rgb=spec.rgb, gray=spec.gray, tol=spec.color_tol
                ):
                    continue
                # Extract m/l vertices inside frame; reject batched marker strokes (many short 2-4 pt subpaths)
                if not any(it[0] in ("m", "l") for it in pr.items):
                    continue
                # Split into contiguous m..l subpaths and keep only curves (not tiny marker outlines)
                subpaths: list[list[tuple[float, float]]] = []
                cur_sp: list[tuple[float, float]] = []
                for it in pr.items:
                    if it[0] == "m":
                        if cur_sp:
                            subpaths.append(cur_sp)
                        cur_sp = [(it[1], it[2])]
                    elif it[0] == "l":
                        cur_sp.append((it[1], it[2]))
                if cur_sp:
                    subpaths.append(cur_sp)
                # Detect batched small markers: many short subpaths each spanning < 12 pt
                max_sp_span = max(
                    (
                        math.hypot(
                            max(p[0] for p in sp) - min(p[0] for p in sp),
                            max(p[1] for p in sp) - min(p[1] for p in sp),
                        )
                        for sp in subpaths
                    ),
                    default=0.0,
                )
                # Detect batched closed marker polygons (e.g. hollow triangles on p. 51):
                # each subpath has >=3 vertices, closes on itself, and spans < 12 pt.
                # Open 2-vertex m/l segments are real Excel polylines and must be kept!
                if len(subpaths) >= 4 and all(
                    len(sp) >= 3
                    and math.hypot(sp[0][0] - sp[-1][0], sp[0][1] - sp[-1][1]) < 0.5
                    for sp in subpaths
                ) and max_sp_span < 12.0:
                    continue
                sub_pts: list[tuple[float, float]] = []
                for sp in subpaths:
                    if len(sp) < 2:
                        continue
                    for x, y in sp:
                        if _in_frame(x, y, frame, pad):
                            sub_pts.append((x, y))
                if len(sub_pts) >= 2:
                    pts_pdf.extend(sub_pts)

        elif spec.mode == "dashed_fill":
            for pr in primitives:
                if pr.op not in ("f", "F", "f*", "B", "B*"):
                    continue
                if not color_matches(
                    pr.fill_color, rgb=spec.rgb, gray=spec.gray, tol=spec.color_tol
                ):
                    continue
                cx, cy = pr.centroid
                bw = pr.bbox[2] - pr.bbox[0]
                bh = pr.bbox[3] - pr.bbox[1]
                # Dash polygons are short segments inside the frame
                if bw < 35.0 and bh < 35.0 and _in_frame(cx, cy, frame, pad):
                    pts_pdf.append((cx, cy))

        elif spec.mode == "marker_circle":
            for pr in primitives:
                if pr.op not in ("B*", "B", "f*", "f", "S", "s"):
                    continue
                col = pr.fill_color if pr.op in ("B*", "B", "f*", "f") else pr.stroke_color
                if not color_matches(col, rgb=spec.rgb, gray=spec.gray, tol=spec.color_tol):
                    continue
                if not any(it[0] == "c" for it in pr.items):
                    continue
                cx, cy = pr.centroid
                if (
                    pr.bbox[2] - pr.bbox[0] < 15.0
                    and pr.bbox[3] - pr.bbox[1] < 15.0
                    and _in_frame(cx, cy, frame, pad)
                ):
                    pts_pdf.append((cx, cy))

        elif spec.mode == "marker_square":
            for pr in primitives:
                if pr.op not in ("S", "s", "B*", "B", "f", "f*"):
                    continue
                col = pr.stroke_color if pr.op in ("S", "s") else pr.fill_color
                if not color_matches(col, rgb=spec.rgb, gray=spec.gray, tol=spec.color_tol):
                    continue
                if not all(it[0] == "re" for it in pr.items):
                    continue
                for it in pr.items:
                    _, rx, ry, rw, rh = it
                    cx, cy = rx + rw * 0.5, ry + rh * 0.5
                    if 0.8 < rw < 15.0 and 0.8 < rh < 15.0 and _in_frame(cx, cy, frame, pad):
                        pts_pdf.append((cx, cy))

        elif spec.mode == "marker_triangle":
            for pr in primitives:
                if pr.op not in ("B*", "B", "f*", "f"):
                    continue
                if not color_matches(
                    pr.fill_color, rgb=spec.rgb, gray=spec.gray, tol=spec.color_tol
                ):
                    continue
                if len(pr.items) <= 6 and any(it[0] == "l" for it in pr.items):
                    cx, cy = pr.centroid
                    if (
                        pr.bbox[2] - pr.bbox[0] < 15.0
                        and pr.bbox[3] - pr.bbox[1] < 15.0
                        and _in_frame(cx, cy, frame, pad)
                    ):
                        pts_pdf.append((cx, cy))

        elif spec.mode == "image":
            for pr in primitives:
                if pr.op != "Do":
                    continue
                cx, cy = pr.centroid
                if (
                    pr.bbox[2] - pr.bbox[0] < 20.0
                    and pr.bbox[3] - pr.bbox[1] < 20.0
                    and _in_frame(cx, cy, frame, pad)
                ):
                    pts_pdf.append((cx, cy))

        # Sort by X and deduplicate near-identical consecutive vertices
        pts_pdf.sort(key=lambda p: (p[0], p[1]))
        dedup: list[tuple[float, float]] = []
        for x_pt, y_pt in pts_pdf:
            if not dedup or (
                abs(x_pt - dedup[-1][0]) > 0.08 or abs(y_pt - dedup[-1][1]) > 0.08
            ):
                # If two points share almost identical X (within 0.08 pt) in a single-valued series,
                # average Y for stitched chunk seams unless vertical step is real
                if dedup and abs(x_pt - dedup[-1][0]) <= 0.08 and abs(y_pt - dedup[-1][1]) <= 0.3:
                    continue
                dedup.append((x_pt, y_pt))

        results[spec.name] = [
            {
                "x_pdf": round(x_pt, 3),
                "y_pdf": round(y_pt, 3),
                "x_val": x_axis.pdf_to_val(x_pt, frame[0], frame[2]),
                "y_val": y_ax.pdf_to_val(y_pt, frame[1], frame[3]),
            }
            for x_pt, y_pt in dedup
        ]

    return results


def render_pdf_page_png(
    pdf_path: str | Path,
    page_num_1based: int,
    dpi: int = 200,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Render a PDF page to RGB uint8 numpy array using pdftoppm."""
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cached = cdir / f"page_{page_num_1based:03d}_{dpi}dpi.png"
        if cached.exists():
            bgr = cv2.imread(str(cached))
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prefix = str(cdir / f"_tmp_p{page_num_1based}_{dpi}")
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-r",
                str(dpi),
                "-f",
                str(page_num_1based),
                "-l",
                str(page_num_1based),
                str(pdf_path),
                prefix,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        matches = sorted(cdir.glob(f"_tmp_p{page_num_1based}_{dpi}*.png"))
        matches[0].rename(cached)
        bgr = cv2.imread(str(cached))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    with tempfile.TemporaryDirectory() as td:
        prefix = f"{td}/p{page_num_1based}"
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-r",
                str(dpi),
                "-f",
                str(page_num_1based),
                "-l",
                str(page_num_1based),
                str(pdf_path),
                prefix,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        img_file = sorted(Path(td).glob(f"p{page_num_1based}*.png"))[0]
        bgr = cv2.imread(str(img_file))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_vector_qa_overlay(
    pdf_path: str | Path,
    page_num_1based: int,
    page_height_pt: float,
    frame: tuple[float, float, float, float],
    series_data: dict[str, list[dict[str, float]]],
    out_png: str | Path,
    title: str,
    caption: str,
    dpi: int = 200,
    cache_dir: str | Path | None = None,
) -> None:
    """Plot extracted PDF vector points/curves back on top of the rasterized PDF page."""
    rgb = render_pdf_page_png(pdf_path, page_num_1based, dpi=dpi, cache_dir=cache_dir)
    img_h, img_w = rgb.shape[:2]
    scale = dpi / 72.0

    def pt_to_px(x_pt: float, y_pt: float) -> tuple[float, float]:
        return (x_pt * scale, (page_height_pt - y_pt) * scale)

    fx0, fy1_px = pt_to_px(frame[0], frame[3])
    fx1, fy0_px = pt_to_px(frame[2], frame[1])

    # Crop around chart with generous margin to show titles, axes, ticks, legend
    pad_x = int(95 * scale)
    pad_top = int(65 * scale)
    pad_bot = int(75 * scale)
    cx0 = max(0, int(fx0 - pad_x))
    cx1 = min(img_w, int(fx1 + pad_x))
    cy0 = max(0, int(fy1_px - pad_top))
    cy1 = min(img_h, int(fy0_px + pad_bot))

    crop = rgb[cy0:cy1, cx0:cx1]
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)
    fig.patch.set_facecolor("#f7f6f2")
    ax.imshow(crop)

    # Frame outline + corner markers
    bx = [fx0 - cx0, fx1 - cx0, fx1 - cx0, fx0 - cx0, fx0 - cx0]
    by = [fy1_px - cy0, fy1_px - cy0, fy0_px - cy0, fy0_px - cy0, fy1_px - cy0]
    ax.plot(bx, by, color="#00b4d8", lw=1.2, ls="--", label="Detected plot frame")
    ax.scatter(bx[:4], by[:4], color="#00b4d8", s=26, zorder=6)

    palette = ["#0077b6", "#d62828", "#2a9d8f", "#e76f51", "#6a4c93", "#e9c46a", "#264653"]
    for idx, (sname, pts) in enumerate(series_data.items()):
        if not pts:
            continue
        col = palette[idx % len(palette)]
        xs = [p["x_pdf"] * scale - cx0 for p in pts]
        ys = [(page_height_pt - p["y_pdf"]) * scale - cy0 for p in pts]
        if len(pts) <= 25:
            ax.scatter(
                xs,
                ys,
                facecolors="none",
                edgecolors=col,
                s=52,
                lw=1.4,
                zorder=7,
                label=f"{sname} (n={len(pts)})",
            )
            ax.plot(xs, ys, color=col, lw=0.9, ls=":", alpha=0.85, zorder=6)
        else:
            ax.plot(
                xs,
                ys,
                color=col,
                lw=1.15,
                ls="--",
                alpha=0.9,
                zorder=7,
                label=f"{sname} (n={len(pts)})",
            )

    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1f1d1a", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#c7bfb0")
    ax.legend(
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        facecolor="#fbfaf7",
        edgecolor="#d8d1c4",
        framealpha=0.92,
    )
    fig.text(
        0.015,
        0.012,
        caption,
        fontsize=8.0,
        color="#3a3630",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fbfaf7", edgecolor="#d8d1c4"),
    )
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Engine 2: OpenCV RGBA Color-Mask Raster Hydrograph Digitizer (WellData)
# ---------------------------------------------------------------------------


def _cluster_indices(idxs: np.ndarray, gap: int = 4) -> list[int]:
    if len(idxs) == 0:
        return []
    groups: list[list[int]] = [[int(idxs[0]), int(idxs[0])]]
    for v in idxs[1:]:
        vi = int(v)
        if vi <= groups[-1][1] + gap:
            groups[-1][1] = vi
        else:
            groups.append([vi, vi])
    return [int(round(0.5 * (a + b))) for a, b in groups]


def detect_welldata_plot_boxes(
    rgb: np.ndarray,
) -> dict[str, tuple[int, int, int, int]]:
    """Detect top and bottom WellData plot axis boxes (x_left, y_top, x_right, y_bot)."""
    h, w = rgb.shape[:2]
    dark = (rgb[:, :, 0] < 65) & (rgb[:, :, 1] < 65) & (rgb[:, :, 2] < 65)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for slot, (ry0, ry1) in [("top", (0, h // 2)), ("bot", (h // 2, h))]:
        sub = dark[ry0:ry1, :]
        col_counts = sub.sum(axis=0)
        vcols = np.where(col_counts > int(0.12 * h))[0]
        vc = _cluster_indices(vcols, gap=4)
        if len(vc) < 2:
            continue
        xl, xr = vc[0], vc[-1]
        sub_box = dark[ry0:ry1, xl : xr + 1]
        row_frac = sub_box.mean(axis=1)
        brows = np.where(row_frac > 0.78)[0]
        if len(brows) < 2:
            continue
        yt = ry0 + int(brows[0])
        yb = ry0 + int(brows[-1])
        boxes[slot] = (xl, yt, xr, yb)
    return boxes


def decimal_year_to_iso(dec_year: float) -> str:
    yr = int(math.floor(dec_year))
    frac = dec_year - yr
    start = dt.date(yr, 1, 1)
    end = dt.date(yr + 1, 1, 1)
    days = (end - start).days
    d = start + dt.timedelta(days=int(round(frac * days)))
    return d.isoformat()


def digitize_welldata_hydrograph(
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    y_top_ft: float,
    y_bot_ft: float,
    last_grid_year: int = 2004,
    sample_step_days: int = 7,
) -> dict[str, Any]:
    """Digitize a single WellData hydrograph plot box via interior Jan 1 gridlines & red color mask."""
    xl, yt, xr, yb = box
    dark = (rgb[:, :, 0] < 65) & (rgb[:, :, 1] < 65) & (rgb[:, :, 2] < 65)

    # Detect interior full-height vertical black Jan 1 gridlines
    inner_dark = dark[yt + 3 : yb - 2, xl + 10 : xr - 9]
    col_frac = inner_dark.mean(axis=0)
    x_grid = [
        c + xl + 10 for c in _cluster_indices(np.where(col_frac > 0.72)[0], gap=4)
    ]
    if len(x_grid) < 2:
        raise ValueError(
            f"Expected >=2 interior Jan 1 vertical gridlines in box {box}, found {len(x_grid)}"
        )

    grid_years = [last_grid_year - (len(x_grid) - 1 - i) for i in range(len(x_grid))]
    diffs = np.diff(x_grid).astype(float)
    dx_yr = float(np.median(diffs))

    def x_px_to_dec_year(x_px: float) -> float:
        if x_px < x_grid[0]:
            return grid_years[0] + (x_px - x_grid[0]) / dx_yr
        if x_px > x_grid[-1]:
            return grid_years[-1] + (x_px - x_grid[-1]) / dx_yr
        # Piecewise-linear between consecutive Jan 1 gridlines for sub-day accuracy
        for i in range(len(x_grid) - 1):
            if x_grid[i] <= x_px <= x_grid[i + 1]:
                span = x_grid[i + 1] - x_grid[i]
                return grid_years[i] + (x_px - x_grid[i]) / max(span, 1.0)
        return grid_years[-1] + (x_px - x_grid[-1]) / dx_yr

    def y_px_to_dtw(y_px: float) -> float:
        return y_top_ft + ((y_px - yt) / float(yb - yt)) * (y_bot_ft - y_top_ft)

    # Isolate red trace pixels strictly inside frame interior
    crop = rgb[yt + 2 : yb - 1, xl + 2 : xr - 1].astype(np.int16)
    r_ch = crop[:, :, 0]
    g_ch = crop[:, :, 1]
    b_ch = crop[:, :, 2]
    red_mask = (r_ch > 155) & ((r_ch - g_ch) > 75) & ((r_ch - b_ch) > 75)

    n_cols = red_mask.shape[1]
    has_red = red_mask.any(axis=0)
    col_y_med = np.full(n_cols, np.nan, dtype=float)
    col_y_min = np.full(n_cols, np.nan, dtype=float)
    col_y_max = np.full(n_cols, np.nan, dtype=float)
    col_span = np.zeros(n_cols, dtype=float)

    for c in range(n_cols):
        if has_red[c]:
            ys = np.where(red_mask[:, c])[0] + (yt + 2)
            col_y_med[c] = float(np.median(ys))
            col_y_min[c] = float(ys[0])
            col_y_max[c] = float(ys[-1])
            col_span[c] = float(ys[-1] - ys[0])

    # Identify dotted missing-data interpolation lines vs continuous Telog curve:
    # A solid curve has near-100% column occupancy (except tiny 1-2 px crossings of black gridlines
    # or hand-measurement squares); dotted lines have periodic 3-6 px red dashes and 4-8 px white gaps
    # giving rolling 25-px occupancy < 0.72!
    # First mark columns blocked by vertical black gridlines or black hand squares so they don't count as gaps
    black_block = dark[yt + 2 : yb - 1, xl + 2 : xr - 1].mean(axis=0) > 0.5
    effective_occ = (has_red | black_block).astype(float)
    win = 25
    kernel = np.ones(win, dtype=float) / win
    roll_occ = np.convolve(effective_occ, kernel, mode="same")

    # Also check short contiguous run lengths of red pixels: dotted lines have runs <= 8 px
    run_len = np.zeros(n_cols, dtype=int)
    c = 0
    while c < n_cols:
        if has_red[c]:
            start = c
            while c < n_cols and has_red[c]:
                c += 1
            run_len[start:c] = c - start
        else:
            c += 1

    is_gap_col = has_red & ((roll_occ < 0.74) & (run_len <= 10))

    # Build full pixel-column records for accurate extrema and snapshot lookup
    # At 300 DPI, the WellData 485x304 raster is upscaled ~2.86x so a 1-px trace is ~3 px wide
    # (half-width ~1.5 px). Using col_y_min + 1.5 and col_y_max - 1.5 preserves sharp daily peaks
    # and troughs inside steep vertical columns without stroke-thickness bias.
    stroke_half_px = 1.5
    raw_cols: list[dict[str, Any]] = []
    for c in range(n_cols):
        if not has_red[c]:
            continue
        x_px = xl + 2 + c
        dec_yr = x_px_to_dec_year(float(x_px))
        y_top_env = min(col_y_med[c], col_y_min[c] + stroke_half_px)
        y_bot_env = max(col_y_med[c], col_y_max[c] - stroke_half_px)
        dtw_med = y_px_to_dtw(col_y_med[c])
        dtw_top = y_px_to_dtw(y_top_env)
        dtw_bot = y_px_to_dtw(y_bot_env)
        raw_cols.append(
            {
                "x_px": int(x_px),
                "y_px": round(col_y_med[c], 2),
                "y_top_px": round(y_top_env, 2),
                "y_bot_px": round(y_bot_env, 2),
                "decimal_year": round(dec_yr, 5),
                "date": decimal_year_to_iso(dec_yr),
                "dtw_ft": round(dtw_med, 3),
                "dtw_min_ft": round(min(dtw_top, dtw_bot), 3),
                "dtw_max_ft": round(max(dtw_top, dtw_bot), 3),
                "is_interpolated_gap": bool(is_gap_col[c]),
            }
        )

    # Continuous-only columns for statistics
    cont_cols = [r for r in raw_cols if not r["is_interpolated_gap"]]
    stat_cols = cont_cols if len(cont_cols) >= 20 else raw_cols

    dtws_med = [r["dtw_ft"] for r in stat_cols]
    dtws_min = [r["dtw_min_ft"] for r in stat_cols]
    dtws_max = [r["dtw_max_ft"] for r in stat_cols]
    min_dtw_ft = float(min(dtws_min)) if dtws_min else float("nan")
    max_dtw_ft = float(max(dtws_max)) if dtws_max else float("nan")
    median_dtw_ft = float(np.median(dtws_med)) if dtws_med else float("nan")

    # Downsample cleanly to ~weekly cadence while preserving exact seasonal/global extrema
    step_yr = sample_step_days / 365.25
    sampled: list[dict[str, Any]] = []
    if raw_cols:
        # Always keep indices of global min, global max, and per-year min/max
        min_keep: set[int] = set()
        max_keep: set[int] = set()
        must_keep: set[int] = {0, len(raw_cols) - 1}
        by_yr: dict[int, list[int]] = {}
        for idx, r in enumerate(raw_cols):
            if not r["is_interpolated_gap"]:
                yr_int = int(math.floor(r["decimal_year"]))
                by_yr.setdefault(yr_int, []).append(idx)
        for yr_idxs in by_yr.values():
            if yr_idxs:
                i_min = min(yr_idxs, key=lambda i: raw_cols[i]["dtw_min_ft"])
                i_max = max(yr_idxs, key=lambda i: raw_cols[i]["dtw_max_ft"])
                min_keep.add(i_min)
                max_keep.add(i_max)
                must_keep.add(i_min)
                must_keep.add(i_max)

        last_dec = -1e9
        for idx, r in enumerate(raw_cols):
            if idx in must_keep or (r["decimal_year"] - last_dec) >= step_yr:
                if idx in min_keep:
                    dtw_out, y_out = r["dtw_min_ft"], r["y_top_px"]
                elif idx in max_keep:
                    dtw_out, y_out = r["dtw_max_ft"], r["y_bot_px"]
                else:
                    dtw_out, y_out = r["dtw_ft"], r["y_px"]
                sampled.append(
                    {
                        "date": r["date"],
                        "decimal_year": r["decimal_year"],
                        "dtw_ft": dtw_out,
                        "is_interpolated_gap": r["is_interpolated_gap"],
                        "x_px": r["x_px"],
                        "y_px": y_out,
                    }
                )
                last_dec = r["decimal_year"]

    return {
        "box_px": {"x_left": xl, "y_top": yt, "x_right": xr, "y_bot": yb},
        "y_top_ft": y_top_ft,
        "y_bot_ft": y_bot_ft,
        "x_grid_px": x_grid,
        "grid_years": grid_years,
        "dx_per_year_px": round(dx_yr, 2),
        "start_date": raw_cols[0]["date"] if raw_cols else None,
        "end_date": raw_cols[-1]["date"] if raw_cols else None,
        "raw_col_count": len(raw_cols),
        "continuous_col_count": len(cont_cols),
        "gap_col_count": len(raw_cols) - len(cont_cols),
        "min_dtw_ft": round(min_dtw_ft, 3) if not math.isnan(min_dtw_ft) else None,
        "max_dtw_ft": round(max_dtw_ft, 3) if not math.isnan(max_dtw_ft) else None,
        "median_dtw_ft": round(median_dtw_ft, 3) if not math.isnan(median_dtw_ft) else None,
        "seasonal_range_ft": (
            round(max_dtw_ft - min_dtw_ft, 3)
            if not (math.isnan(min_dtw_ft) or math.isnan(max_dtw_ft))
            else None
        ),
        "sampled_points": sampled,
        "raw_columns": raw_cols,
    }


def lookup_dtw_at_date(
    raw_columns: list[dict[str, Any]],
    target_date: dt.date,
    max_window_days: float = 10.0,
) -> tuple[float | None, bool]:
    """Interpolate digitized DTW at an exact calendar date from raw pixel columns."""
    if not raw_columns:
        return None, False
    start = dt.date(target_date.year, 1, 1)
    end = dt.date(target_date.year + 1, 1, 1)
    target_dec = target_date.year + (target_date - start).days / float((end - start).days)
    best = min(raw_columns, key=lambda r: abs(r["decimal_year"] - target_dec))
    diff_days = abs(best["decimal_year"] - target_dec) * 365.25
    if diff_days > max_window_days:
        return None, False
    return float(best["dtw_ft"]), bool(best["is_interpolated_gap"])


def render_raster_qa_overlay(
    rgb: np.ndarray,
    panels: list[dict[str, Any]],
    out_png: str | Path,
    page_title: str,
) -> None:
    """Render a side-by-side or stacked QA overlay for 1 or 2 WellData hydrographs."""
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(11.5, 5.2 * n), dpi=150)
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("#f7f6f2")

    img_h, img_w = rgb.shape[:2]
    for ax, p in zip(axes, panels):
        box = p["digitized"]["box_px"]
        xl, yt, xr, yb = box["x_left"], box["y_top"], box["x_right"], box["y_bot"]
        cx0 = max(0, xl - 230)
        cx1 = min(img_w, xr + 110)
        cy0 = max(0, yt - 230)
        cy1 = min(img_h, yb + 180)
        crop = rgb[cy0:cy1, cx0:cx1]
        ax.imshow(crop)

        # Plot frame
        bx = [xl - cx0, xr - cx0, xr - cx0, xl - cx0, xl - cx0]
        by = [yt - cy0, yt - cy0, yb - cy0, yb - cy0, yt - cy0]
        ax.plot(bx, by, color="#00b4d8", lw=1.4, ls="--", label="Detected frame")

        # Jan 1 vertical gridlines
        for xg, yr in zip(p["digitized"]["x_grid_px"], p["digitized"]["grid_years"]):
            ax.axvline(xg - cx0, ymin=0.14, ymax=0.84, color="#2a9d8f", lw=0.8, ls=":", alpha=0.85)
            ax.text(
                xg - cx0,
                yt - cy0 - 12,
                f"Jan {yr}",
                fontsize=6.5,
                color="#1b6b5c",
                ha="center",
                va="bottom",
                rotation=0,
                bbox=dict(boxstyle="square,pad=0.1", fc="#f7f6f2", ec="none", alpha=0.75),
            )

        # Digitized curve overlay
        pts = p["digitized"]["sampled_points"]
        cont_x = [q["x_px"] - cx0 for q in pts if not q["is_interpolated_gap"]]
        cont_y = [q["y_px"] - cy0 for q in pts if not q["is_interpolated_gap"]]
        gap_x = [q["x_px"] - cx0 for q in pts if q["is_interpolated_gap"]]
        gap_y = [q["y_px"] - cy0 for q in pts if q["is_interpolated_gap"]]
        if cont_x:
            ax.scatter(
                cont_x,
                cont_y,
                s=5.5,
                color="#00509d",
                alpha=0.85,
                zorder=6,
                label=f"Continuous Telog (n={len(cont_x)})",
            )
        if gap_x:
            ax.scatter(
                gap_x,
                gap_y,
                s=7.0,
                marker="x",
                color="#e76f51",
                alpha=0.9,
                zorder=6,
                label=f"Flagged gap dash (n={len(gap_x)})",
            )

        ax.set_title(p["title"], fontsize=10.0, fontweight="bold", color="#1f1d1a", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#c7bfb0")
        ax.legend(
            loc="upper right",
            fontsize=7.5,
            frameon=True,
            facecolor="#fbfaf7",
            edgecolor="#d8d1c4",
            framealpha=0.92,
        )
        if p.get("caption"):
            ax.set_xlabel(
                p["caption"],
                fontsize=7.6,
                family="monospace",
                color="#2c2925",
                labelpad=6,
            )

    fig.suptitle(page_title, fontsize=11.5, fontweight="bold", color="#1f1d1a", y=0.995)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF Vector & Raster Hydrograph Digitizer")
    parser.add_argument("--pdf", required=True, help="Path to input PDF")
    parser.add_argument(
        "--mode",
        choices=["frames", "xsec", "raster"],
        default="frames",
        help="Inspection or digitization mode",
    )
    parser.add_argument("--page", type=int, required=True, help="1-based page number")
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--slot", choices=["top", "bot"], default="top")
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=1.0)
    parser.add_argument("--x-inv", action="store_true")
    parser.add_argument("--y-min", type=float, default=0.0)
    parser.add_argument("--y-max", type=float, default=20.0)
    parser.add_argument("--y-inv", action="store_true")
    parser.add_argument("--last-grid-year", type=int, default=2004)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    if args.mode in ("frames", "xsec"):
        reader = PdfReader(args.pdf)
        page_size, prims = extract_excel_vector_page(reader, args.page)
        frames = detect_excel_plot_frames(prims)
        if args.mode == "frames":
            out = {"page": args.page, "page_size": page_size, "frames": frames}
        else:
            f = frames[args.frame_idx]
            x_ax = AxisSpec(args.x_min, args.x_max, inverted=args.x_inv)
            y_ax = AxisSpec(args.y_min, args.y_max, inverted=args.y_inv)
            markers = extract_xsec_markers(prims, f, x_ax, y_ax)
            out = {"page": args.page, "frame": f, "markers": markers}
    else:
        rgb = render_pdf_page_png(args.pdf, args.page, dpi=300)
        boxes = detect_welldata_plot_boxes(rgb)
        box = boxes[args.slot]
        res = digitize_welldata_hydrograph(
            rgb, box, y_top_ft=args.y_min, y_bot_ft=args.y_max, last_grid_year=args.last_grid_year
        )
        res.pop("raw_columns", None)
        out = {"page": args.page, "slot": args.slot, "result": res}

    txt = json.dumps(out, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    else:
        print(txt[:4000])


if __name__ == "__main__":
    main()
