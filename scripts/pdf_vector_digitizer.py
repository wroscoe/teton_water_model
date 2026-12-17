#!/usr/bin/env python3
"""Reusable CTM-aware PDF vector chart, marker, and bar extractor + QA overlay renderer.

Designed for vector charts embedded in presentation/report PDFs (PowerPoint, matplotlib,
Illustrator, etc.) where graphics primitives are nested inside affine `q ... cm ... Q`
transform blocks.

Usage (CLI inspection):
    /home/dev/.venv/bin/python scripts/pdf_vector_digitizer.py \
        --pdf /path/to/report.pdf --page 21 --summary
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import pypdf
from pypdf.generic import ContentStream

RGB = tuple[float, float, float]
BBox = tuple[float, float, float, float]


@dataclass
class VectorPath:
    """Single painted PDF subpath transformed into page-space points."""

    op: str
    stroke_rgb: RGB
    fill_rgb: RGB
    line_width: float
    dash: tuple[tuple[float, ...], float]
    point_ops: str
    points: list[tuple[float, float]]
    bbox: BBox
    centroid: tuple[float, float]


@dataclass
class PlotFrame:
    """Detected chart plot-area bounding box in PDF page points."""

    x0: float
    y0: float
    x1: float
    y1: float
    h_grid_y: list[float] = field(default_factory=list)
    v_grid_x: list[float] = field(default_factory=list)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def contains_point(self, x: float, y: float, margin: float = 1.5) -> bool:
        return (
            (self.x0 - margin) <= x <= (self.x1 + margin)
            and (self.y0 - margin) <= y <= (self.y1 + margin)
        )

    def as_tuple(self) -> BBox:
        return (self.x0, self.y0, self.x1, self.y1)


def mat_mul(m1: Sequence[float], m2: Sequence[float]) -> list[float]:
    """Pre-multiply row-vector 2D affine matrices: [x y 1] * M1 * M2."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return [
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    ]


def apply_ctm(ctm: Sequence[float], x: float, y: float) -> tuple[float, float]:
    """Transform local PDF coordinates (x, y) into page coordinates using CTM."""
    a, b, c, d, e, f = ctm
    return (a * x + c * y + e, b * x + d * y + f)


def rgb_match(c1: RGB, c2: RGB, tol: float = 0.02) -> bool:
    """Return True if two normalized RGB triples are within L-infinity tolerance."""
    return (
        abs(c1[0] - c2[0]) <= tol
        and abs(c1[1] - c2[1]) <= tol
        and abs(c1[2] - c2[2]) <= tol
    )


def _cmyk_to_rgb(c: float, m: float, y: float, k: float) -> RGB:
    r = (1.0 - min(1.0, c + k))
    g = (1.0 - min(1.0, m + k))
    b = (1.0 - min(1.0, y + k))
    return (round(r, 3), round(g, 3), round(b, 3))


def extract_page_vector_paths(
    pdf_path: str | Path,
    page_num: int,
    reader: pypdf.PdfReader | None = None,
) -> tuple[list[VectorPath], tuple[float, float]]:
    """Extract all painted subpaths from 1-indexed `page_num` with full CTM tracking.

    Returns (paths, (page_width_pt, page_height_pt)).
    """
    if reader is None:
        reader = pypdf.PdfReader(str(pdf_path))
    page = reader.pages[page_num - 1]
    mb = page.mediabox
    page_size = (float(mb.width), float(mb.height))

    cs = ContentStream(page.get_contents(), reader)
    stack: list[tuple[list[float], RGB, RGB, float, tuple[tuple[float, ...], float]]] = []
    ctm: list[float] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    stroke_rgb: RGB = (0.0, 0.0, 0.0)
    fill_rgb: RGB = (0.0, 0.0, 0.0)
    line_width: float = 1.0
    dash: tuple[tuple[float, ...], float] = ((), 0.0)

    subpaths: list[list[tuple[str, tuple[float, float]]]] = []
    cur: list[tuple[str, tuple[float, float]]] = []
    paths: list[VectorPath] = []

    for operands, op_bytes in cs.operations:
        op = op_bytes.decode("latin1")
        if op == "q":
            stack.append((list(ctm), stroke_rgb, fill_rgb, line_width, dash))
        elif op == "Q":
            if stack:
                ctm, stroke_rgb, fill_rgb, line_width, dash = stack.pop()
        elif op == "cm":
            ctm = mat_mul([float(v) for v in operands], ctm)
        elif op == "RG":
            stroke_rgb = (
                round(float(operands[0]), 3),
                round(float(operands[1]), 3),
                round(float(operands[2]), 3),
            )
        elif op == "rg":
            fill_rgb = (
                round(float(operands[0]), 3),
                round(float(operands[1]), 3),
                round(float(operands[2]), 3),
            )
        elif op == "G":
            g = round(float(operands[0]), 3)
            stroke_rgb = (g, g, g)
        elif op == "g":
            g = round(float(operands[0]), 3)
            fill_rgb = (g, g, g)
        elif op == "K" and len(operands) == 4:
            stroke_rgb = _cmyk_to_rgb(*(float(v) for v in operands))
        elif op == "k" and len(operands) == 4:
            fill_rgb = _cmyk_to_rgb(*(float(v) for v in operands))
        elif op in ("SCN", "SC") and len(operands) >= 3:
            try:
                stroke_rgb = (
                    round(float(operands[0]), 3),
                    round(float(operands[1]), 3),
                    round(float(operands[2]), 3),
                )
            except (TypeError, ValueError):
                pass
        elif op in ("scn", "sc") and len(operands) >= 3:
            try:
                fill_rgb = (
                    round(float(operands[0]), 3),
                    round(float(operands[1]), 3),
                    round(float(operands[2]), 3),
                )
            except (TypeError, ValueError):
                pass
        elif op == "w":
            line_width = round(float(operands[0]), 3)
        elif op == "d" and len(operands) == 2:
            try:
                arr = tuple(round(float(v), 3) for v in operands[0])
                dash = (arr, round(float(operands[1]), 3))
            except (TypeError, ValueError):
                pass
        elif op == "m":
            if cur:
                subpaths.append(cur)
            cur = [("m", apply_ctm(ctm, float(operands[0]), float(operands[1])))]
        elif op == "l":
            cur.append(("l", apply_ctm(ctm, float(operands[0]), float(operands[1]))))
        elif op == "c":
            # Cubic Bezier: store endpoint (operands[4], operands[5]); for closed circle
            # markers formed by 4 cubic arcs, the 4 endpoints lie exactly on the cardinal
            # extrema (E/N/W/S), so their bbox center is the exact circle center.
            p3 = apply_ctm(ctm, float(operands[4]), float(operands[5]))
            cur.append(("c", p3))
        elif op in ("v", "y") and len(operands) >= 4:
            p_end = apply_ctm(ctm, float(operands[2]), float(operands[3]))
            cur.append(("c", p_end))
        elif op == "re":
            if cur:
                subpaths.append(cur)
                cur = []
            x, y, w, h = [float(v) for v in operands]
            pts = [
                apply_ctm(ctm, x, y),
                apply_ctm(ctm, x + w, y),
                apply_ctm(ctm, x + w, y + h),
                apply_ctm(ctm, x, y + h),
            ]
            subpaths.append([("re", p) for p in pts])
        elif op in ("S", "s", "f", "F", "f*", "B", "B*"):
            if cur:
                subpaths.append(cur)
                cur = []
            for sp in subpaths:
                pts = [p[1] for p in sp]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                paths.append(
                    VectorPath(
                        op=op,
                        stroke_rgb=stroke_rgb,
                        fill_rgb=fill_rgb,
                        line_width=line_width,
                        dash=dash,
                        point_ops="".join(sorted({p[0] for p in sp})),
                        points=pts,
                        bbox=(x0, y0, x1, y1),
                        centroid=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                    )
                )
            subpaths = []
        elif op == "n":
            cur = []
            subpaths = []

    return paths, page_size


def _cluster_coords(vals: Sequence[float], tol: float = 0.5) -> list[float]:
    """Merge nearly identical 1D coordinates within `tol` pts."""
    if not vals:
        return []
    s = sorted(vals)
    groups: list[list[float]] = [[s[0]]]
    for v in s[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def detect_plot_frame_in_region(
    paths: Sequence[VectorPath],
    region_bbox: BBox,
    grid_colors: Sequence[RGB],
    axis_colors: Sequence[RGB] | None = None,
    min_h_len: float = 120.0,
    min_v_len: float = 50.0,
    tol: float = 0.02,
) -> PlotFrame:
    """Detect exact chart plot frame inside `region_bbox` from horizontal/vertical gridlines & axes."""
    rx0, ry0, rx1, ry1 = region_bbox
    all_colors = list(grid_colors) + (list(axis_colors) if axis_colors else [])
    h_lines: list[tuple[float, float, float]] = []
    v_lines: list[tuple[float, float, float]] = []

    for p in paths:
        if p.op not in ("S", "s", "B", "B*"):
            continue
        if not any(rgb_match(p.stroke_rgb, c, tol) for c in all_colors):
            continue
        x0, y0, x1, y1 = p.bbox
        if x0 < rx0 or x1 > rx1 or y0 < ry0 or y1 > ry1:
            continue
        dx = x1 - x0
        dy = y1 - y0
        if dy <= 0.3 and dx >= min_h_len:
            h_lines.append((0.5 * (y0 + y1), x0, x1))
        elif dx <= 0.3 and dy >= min_v_len:
            v_lines.append((0.5 * (x0 + x1), y0, y1))

    if not h_lines:
        raise ValueError(f"No horizontal grid/axis lines detected in region {region_bbox}")

    # Keep the dominant horizontal span (excludes outer chart border boxes)
    spans = Counter((round(x0, 0), round(x1, 0)) for _, x0, x1 in h_lines)
    dom_x0_r, dom_x1_r = spans.most_common(1)[0][0]
    h_sel = [h for h in h_lines if abs(h[1] - dom_x0_r) <= 2.0 and abs(h[2] - dom_x1_r) <= 2.0]

    fx0 = float(np.median([h[1] for h in h_sel]))
    fx1 = float(np.median([h[2] for h in h_sel]))
    h_ys = _cluster_coords([h[0] for h in h_sel], tol=0.5)

    # Filter vertical lines matching the plot's x-range and vertical span
    v_sel = [v for v in v_lines if (fx0 - 2.0) <= v[0] <= (fx1 + 2.0)]
    if v_sel:
        v_ys_bot = min(v[1] for v in v_sel)
        v_ys_top = max(v[2] for v in v_sel)
        fy0 = min(v_ys_bot, h_ys[0])
        fy1 = max(v_ys_top, h_ys[-1])
        v_xs = _cluster_coords([v[0] for v in v_sel], tol=0.5)
    else:
        fy0 = h_ys[0]
        fy1 = h_ys[-1]
        v_xs = []

    return PlotFrame(x0=fx0, y0=fy0, x1=fx1, y1=fy1, h_grid_y=h_ys, v_grid_x=v_xs)


def extract_clipped_polylines(
    paths: Sequence[VectorPath],
    frame: PlotFrame,
    stroke_rgb: RGB,
    tol: float = 0.02,
    margin: float = 1.5,
    min_points: int = 5,
) -> list[list[tuple[float, float]]]:
    """Return polylines matching `stroke_rgb` whose vertices lie inside `frame`."""
    polylines: list[list[tuple[float, float]]] = []
    for p in paths:
        if p.op not in ("S", "s", "B", "B*"):
            continue
        if not rgb_match(p.stroke_rgb, stroke_rgb, tol):
            continue
        if len(p.points) < min_points:
            continue
        # Clip points strictly to the plot frame
        pts_in = [pt for pt in p.points if frame.contains_point(pt[0], pt[1], margin=margin)]
        if len(pts_in) >= min_points:
            polylines.append(pts_in)
    return polylines


def extract_clipped_markers(
    paths: Sequence[VectorPath],
    frame: PlotFrame,
    color_rgb: RGB,
    mode: str = "fill",
    point_ops_filter: str | None = "cm",
    max_marker_size_pt: float = 12.0,
    min_line_width: float = 0.0,
    tol: float = 0.02,
    margin: float = 1.5,
) -> list[tuple[float, float]]:
    """Extract marker centroids inside `frame` matching color, paint mode, and primitive type."""
    pts: list[tuple[float, float]] = []
    for p in paths:
        if mode == "fill":
            if p.op not in ("f", "F", "f*", "B", "B*"):
                continue
            if not rgb_match(p.fill_rgb, color_rgb, tol):
                continue
        elif mode == "stroke":
            if p.op not in ("S", "s", "B", "B*"):
                continue
            if not rgb_match(p.stroke_rgb, color_rgb, tol):
                continue
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if point_ops_filter is not None and p.point_ops != point_ops_filter:
            continue
        if p.line_width < min_line_width:
            continue
        bw = p.bbox[2] - p.bbox[0]
        bh = p.bbox[3] - p.bbox[1]
        if bw > max_marker_size_pt or bh > max_marker_size_pt:
            continue
        cx, cy = p.centroid
        if frame.contains_point(cx, cy, margin=margin):
            pts.append((cx, cy))
    pts.sort(key=lambda t: (t[0], t[1]))
    return pts


def extract_bar_rectangles(
    paths: Sequence[VectorPath],
    region_bbox: BBox,
    fill_rgb: RGB,
    min_width: float = 10.0,
    min_height: float = 0.5,
    tol: float = 0.02,
) -> list[BBox]:
    """Extract filled vertical bar rectangles sorted left-to-right."""
    rx0, ry0, rx1, ry1 = region_bbox
    bars: list[BBox] = []
    for p in paths:
        if p.op not in ("f", "F", "f*", "B", "B*"):
            continue
        if not rgb_match(p.fill_rgb, fill_rgb, tol):
            continue
        x0, y0, x1, y1 = p.bbox
        if x0 < rx0 or x1 > rx1 or y0 < ry0 or y1 > ry1:
            continue
        if (x1 - x0) >= min_width and (y1 - y0) >= min_height:
            bars.append((x0, y0, x1, y1))
    bars.sort(key=lambda b: b[0])
    return bars


def map_linear(val_pt: float, pt0: float, pt1: float, data0: float, data1: float) -> float:
    """Linearly map PDF coordinate `val_pt` from `[pt0, pt1]` to `[data0, data1]`.

    Supports inverted axes (e.g., `data0 > data1` when `pt0 < pt1`).
    """
    return data0 + ((val_pt - pt0) / (pt1 - pt0)) * (data1 - data0)


def axis_tick_roundtrip_error(
    grid_pts: Sequence[float],
    pt0: float,
    pt1: float,
    expected_step_pt: float | None = None,
) -> float:
    """Return max uniform grid spacing deviation (in PDF pts) across detected ticks."""
    if len(grid_pts) < 2:
        return 0.0
    s = sorted(grid_pts)
    n_int = len(s) - 1
    if expected_step_pt is None:
        expected_step_pt = (pt1 - pt0) / n_int
    errs = [abs(s[i] - (pt0 + i * expected_step_pt)) for i in range(len(s))]
    return float(max(errs))


def render_pdf_page_png(
    pdf_path: str | Path,
    page_num: int,
    out_png: str | Path,
    dpi: int = 200,
) -> Path:
    """Render 1-indexed PDF page to PNG at `dpi` via `pdftoppm`."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    prefix = str(out_png.with_suffix(""))
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            str(dpi),
            "-f",
            str(page_num),
            "-l",
            str(page_num),
            "-singlefile",
            str(pdf_path),
            prefix,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return out_png


def pdf_to_img_px(
    x_pt: float,
    y_pt: float,
    page_height_pt: float = 540.0,
    dpi: int = 200,
) -> tuple[float, float]:
    """Map PDF bottom-left points to top-left raster image pixels at `dpi`."""
    scale = dpi / 72.0
    return (x_pt * scale, (page_height_pt - y_pt) * scale)


def render_vector_qa_overlay(
    pdf_path: str | Path,
    page_num: int,
    out_png: str | Path,
    overlays: Sequence[dict[str, Any]],
    plot_frames: Sequence[tuple[str, PlotFrame]] = (),
    caption_lines: Sequence[str] = (),
    page_height_pt: float = 540.0,
    dpi: int = 200,
) -> Path:
    """Render PDF page and draw extracted curves, markers, bars, and plot frames on top.

    Each item in `overlays` is a dict:
      - kind: "line" | "scatter" | "bars" | "rects" | "points_px"
      - pts_pt: list of (x_pt, y_pt) for "line" / "scatter"
      - rects_pt: list of (x0, y0, x1, y1) for "bars" / "rects"
      - pts_px: list of (x_px, y_px) for "points_px" (in 200-DPI image space, or specify src_dpi)
      - color, label, lw, ms, alpha, ls, labels (optional)
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_png = Path(tmpdir) / f"page_{page_num}.png"
        render_pdf_page_png(pdf_path, page_num, raw_png, dpi=dpi)
        img = np.asarray(Image.open(raw_png).convert("RGB"))

    img_h, img_w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150)
    ax.imshow(img, extent=(0, img_w, img_h, 0))
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.axis("off")

    for frame_label, frame in plot_frames:
        px0, py_top = pdf_to_img_px(frame.x0, frame.y1, page_height_pt, dpi)
        px1, py_bot = pdf_to_img_px(frame.x1, frame.y0, page_height_pt, dpi)
        rect = Rectangle(
            (px0, py_top),
            px1 - px0,
            py_bot - py_top,
            fill=False,
            edgecolor="#d926a9",
            linewidth=1.5,
            linestyle="--",
            zorder=5,
        )
        ax.add_patch(rect)
        # Corner crosshairs
        ax.scatter(
            [px0, px1, px0, px1],
            [py_top, py_top, py_bot, py_bot],
            s=36,
            marker="+",
            color="#d926a9",
            linewidths=1.5,
            zorder=6,
        )
        if frame_label:
            ax.text(
                px0 + 4,
                py_top - 6,
                frame_label,
                color="#b01285",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(facecolor="#fbfaf7", edgecolor="#d926a9", alpha=0.9, pad=1.5),
                zorder=8,
            )

    for ov in overlays:
        kind = ov.get("kind", "line")
        color = ov.get("color", "#e11d48")
        label = ov.get("label")
        if kind == "line":
            pts_pt = ov["pts_pt"]
            if not pts_pt:
                continue
            xy = [pdf_to_img_px(x, y, page_height_pt, dpi) for x, y in pts_pt]
            xs, ys = zip(*xy)
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=ov.get("lw", 1.25),
                linestyle=ov.get("ls", "--"),
                alpha=ov.get("alpha", 0.92),
                label=label,
                zorder=7,
            )
        elif kind == "scatter":
            pts_pt = ov["pts_pt"]
            if not pts_pt:
                continue
            xy = [pdf_to_img_px(x, y, page_height_pt, dpi) for x, y in pts_pt]
            xs, ys = zip(*xy)
            ax.scatter(
                xs,
                ys,
                s=ov.get("ms", 8),
                color=color,
                marker=ov.get("marker", "o"),
                facecolors=ov.get("facecolors", "none"),
                edgecolors=color,
                linewidths=ov.get("lw", 0.9),
                alpha=ov.get("alpha", 0.85),
                label=label,
                zorder=7,
            )
        elif kind in ("bars", "rects"):
            rects_pt = ov["rects_pt"]
            bar_labels = ov.get("bar_labels")
            for idx, (x0, y0, x1, y1) in enumerate(rects_pt):
                px0, py_top = pdf_to_img_px(x0, y1, page_height_pt, dpi)
                px1, py_bot = pdf_to_img_px(x1, y0, page_height_pt, dpi)
                ax.add_patch(
                    Rectangle(
                        (px0, py_top),
                        px1 - px0,
                        py_bot - py_top,
                        fill=False,
                        edgecolor=color,
                        linewidth=ov.get("lw", 1.8),
                        linestyle=ov.get("ls", "--"),
                        label=label if idx == 0 else None,
                        zorder=7,
                    )
                )
                if bar_labels and idx < len(bar_labels):
                    ax.text(
                        0.5 * (px0 + px1),
                        py_top - 8,
                        bar_labels[idx],
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        color=color,
                        fontweight="bold",
                        bbox=dict(facecolor="#ffffff", edgecolor=color, alpha=0.85, pad=1.0),
                        zorder=9,
                    )
        elif kind == "points_px":
            src_dpi = float(ov.get("src_dpi", dpi))
            scale = dpi / src_dpi
            pts_px = [(x * scale, y * scale) for x, y in ov["pts_px"]]
            if not pts_px:
                continue
            xs, ys = zip(*pts_px)
            ax.scatter(
                xs,
                ys,
                s=ov.get("ms", 55),
                marker=ov.get("marker", "+"),
                color=color,
                linewidths=ov.get("lw", 1.8),
                label=label,
                zorder=8,
            )
            pt_labels = ov.get("pt_labels")
            if pt_labels:
                for (px, py), txt in zip(pts_px, pt_labels):
                    ax.text(
                        px + 10,
                        py - 10,
                        txt,
                        fontsize=7.2,
                        color="#1f1d1a",
                        fontweight="bold",
                        bbox=dict(facecolor="#fbfaf7", edgecolor=color, alpha=0.92, pad=1.5),
                        zorder=9,
                    )

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            loc="upper right",
            fontsize=7.5,
            frameon=True,
            facecolor="#fbfaf7",
            edgecolor="#5c574f",
            framealpha=0.94,
        )

    if caption_lines:
        cap = "\n".join(caption_lines)
        ax.text(
            14,
            img_h - 14,
            cap,
            ha="left",
            va="bottom",
            fontsize=7.5,
            family="monospace",
            color="#1f1d1a",
            bbox=dict(facecolor="#fbfaf7", edgecolor="#2c5d7c", alpha=0.94, pad=4.0),
            zorder=10,
        )

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PDF vector paths with CTM tracking.")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--page", type=int, required=True, help="1-indexed page number")
    parser.add_argument("--summary", action="store_true", help="Print grouped color/op summary")
    parser.add_argument("--dump-json", help="Optional path to dump all extracted paths as JSON")
    args = parser.parse_args()

    paths, (pw, ph) = extract_page_vector_paths(args.pdf, args.page)
    print(f"Page {args.page}: {pw:.1f} x {ph:.1f} pt, {len(paths)} painted subpaths")

    if args.summary or not args.dump_json:
        ctr = Counter(
            (
                p.op,
                p.stroke_rgb if p.op in ("S", "s", "B", "B*") else None,
                p.fill_rgb if p.op in ("f", "F", "f*", "B", "B*") else None,
                p.point_ops,
            )
            for p in paths
        )
        for key, cnt in ctr.most_common(20):
            sub = [
                p
                for p in paths
                if (
                    p.op,
                    p.stroke_rgb if p.op in ("S", "s", "B", "B*") else None,
                    p.fill_rgb if p.op in ("f", "F", "f*", "B", "B*") else None,
                    p.point_ops,
                )
                == key
            ]
            tot_pts = sum(len(p.points) for p in sub)
            x0 = min(p.bbox[0] for p in sub)
            x1 = max(p.bbox[2] for p in sub)
            y0 = min(p.bbox[1] for p in sub)
            y1 = max(p.bbox[3] for p in sub)
            print(
                f"  cnt={cnt:5d} pts={tot_pts:6d} {key} "
                f"x=[{x0:.2f},{x1:.2f}] y=[{y0:.2f},{y1:.2f}]"
            )

    if args.dump_json:
        payload = [
            {
                "op": p.op,
                "stroke_rgb": p.stroke_rgb,
                "fill_rgb": p.fill_rgb,
                "line_width": p.line_width,
                "point_ops": p.point_ops,
                "n_points": len(p.points),
                "bbox": [round(v, 3) for v in p.bbox],
                "centroid": [round(v, 3) for v in p.centroid],
            }
            for p in paths
        ]
        Path(args.dump_json).write_text(json.dumps(payload, indent=2))
        print(f"Wrote {len(payload)} paths to {args.dump_json}")


if __name__ == "__main__":
    main()
