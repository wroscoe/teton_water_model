#!/usr/bin/env python3
"""Capture clean 16:10 Home-card thumbnails directly from the live map stories.

Captures pure-map screenshots (temporarily hiding the floating story card,
Leaflet zoom buttons, and attribution strip) at 2x scale, then resizes to
800x500 PNGs under static/media/:
  - card_pfas.png    (2026 Airport PFAS plume from JAC past West Gros Ventre Butte)
  - card_flow3d.png  (All 3 depth streamlines zoomed onto Teton Village / Wilson / Jackson)
  - card_lab.png     (Wilson Nitrate Medium at 2 Years showing plume + stream capture + wells)

Usage:
  ~/.venv/bin/python scripts/capture_home_card_thumbs.py [--base-url http://127.0.0.1:8140]
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "static" / "media"

CHROME_CLEANUP_CSS = """
  #focus-story-card,
  .leaflet-control-zoom,
  .leaflet-control-attribution,
  #plume-cursor-pill,
  #map-toast {
    display: none !important;
  }
"""


def _save_thumb(png_bytes: bytes, dest: Path, size: tuple[int, int] = (800, 500)) -> int:
    img = Image.open(BytesIO(png_bytes)).convert("RGB")
    w, h = img.size
    target_ratio = size[0] / size[1]
    if abs((w / h) - target_ratio) > 0.02:
        if w / h > target_ratio:
            nw = int(h * target_ratio)
            x0 = (w - nw) // 2
            img = img.crop((x0, 0, x0 + nw, h))
        else:
            nh = int(w / target_ratio)
            y0 = (h - nh) // 2
            img = img.crop((0, y0, w, y0 + nh))
    img = img.resize(size, Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, format="PNG", optimize=True)
    return dest.stat().st_size


def capture_all(base_url: str) -> None:
    base = base_url.rstrip("/")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--enable-webgl", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        # Viewport 960x600 at 2x DPR gives crisp 16:10 map frame matching the 800x500 card aspect
        ctx = browser.new_context(viewport={"width": 960, "height": 648}, device_scale_factor=2)
        page = ctx.new_page()

        # Hook L.Map so we can frame exact center/zoom cleanly for each thumbnail
        page.add_init_script(
            """
            const hookMap = () => {
              if (window.L && L.Map && !L.Map.__thumbHooked) {
                L.Map.__thumbHooked = true;
                L.Map.addInitHook(function() { window.__THUMB_MAP__ = this; });
              }
            };
            document.addEventListener('DOMContentLoaded', hookMap);
            const iv = setInterval(() => { if (window.L && L.Map) { hookMap(); clearInterval(iv); } }, 5);
            """
        )

        def hide_chrome() -> None:
            page.evaluate(
                """(css) => {
                  let el = document.getElementById('__thumb_hide_chrome');
                  if (!el) {
                    el = document.createElement('style');
                    el.id = '__thumb_hide_chrome';
                    document.head.appendChild(el);
                  }
                  el.textContent = css;
                }""",
                CHROME_CLEANUP_CSS,
            )

        def show_chrome() -> None:
            page.evaluate("() => document.getElementById('__thumb_hide_chrome')?.remove()")

        # 1. Airport PFAS Plume (2026 Today, framed tightly on JAC -> WGV Butte -> Wilson/South Park)
        page.goto(f"{base}/#pfas-plume", wait_until="networkidle")
        page.wait_for_timeout(1600)
        for _ in range(4):
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(80)
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(140)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.525, -110.785], 11.4, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(900)
        raw_pfas = page.locator("#map-stage").screenshot()
        sz_pfas = _save_thumb(raw_pfas, OUT_DIR / "card_pfas.png")
        print(f"card_pfas.png   -> {sz_pfas:,} B")

        # 2. 3D Current Groundwater Flow (All 3 layered, zoomed onto Teton Village / Wilson / Jackson)
        show_chrome()
        page.goto(f"{base}/#flow-3d", wait_until="networkidle")
        page.wait_for_timeout(1500)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.515, -110.805], 11.8, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(1800)
        raw_flow = page.locator("#map-stage").screenshot()
        sz_flow = _save_thumb(raw_flow, OUT_DIR / "card_flow3d.png")
        print(f"card_flow3d.png -> {sz_flow:,} B")

        # 3. Point-Source Lab (Wilson Nitrate Medium at 2 Years, zoomed on Wilson & Fish Creek)
        show_chrome()
        page.goto(f"{base}/#point-source-lab", wait_until="networkidle")
        page.wait_for_timeout(1400)
        for _ in range(3):
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(80)
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(160)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.485, -110.873], 13.4, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(800)
        raw_lab = page.locator("#map-stage").screenshot()
        sz_lab = _save_thumb(raw_lab, OUT_DIR / "card_lab.png")
        print(f"card_lab.png      -> {sz_lab:,} B")

        # 4. Pub Place & South Park Nitrogen (2026 Today, Nitrate + WWTP Ammonia)
        show_chrome()
        page.goto(f"{base}/#pubplace-story", wait_until="networkidle")
        page.wait_for_timeout(1500)
        for _ in range(3):
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(80)
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(140)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.410, -110.772], 13.2, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(900)
        raw_pub = page.locator("#map-stage").screenshot()
        sz_pub = _save_thumb(raw_pub, OUT_DIR / "card_pubplace.png")
        print(f"card_pubplace.png -> {sz_pub:,} B")

        # 5. Hoback Junction Nitrates (2026 Today, Hoback bench)
        show_chrome()
        page.goto(f"{base}/#hoback-story", wait_until="networkidle")
        page.wait_for_timeout(1500)
        for _ in range(3):
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(80)
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(140)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.329, -110.731], 13.8, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(900)
        raw_hb = page.locator("#map-stage").screenshot()
        sz_hb = _save_thumb(raw_hb, OUT_DIR / "card_hoback.png")
        print(f"card_hoback.png   -> {sz_hb:,} B")

        # 6. Downtown Jackson Benzene / Mogul (2026 Ambient, 375 N. Cache -> Flat Creek)
        show_chrome()
        page.goto(f"{base}/#mogul-benzene", wait_until="networkidle")
        page.wait_for_timeout(1500)
        for _ in range(3):
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(80)
            page.locator("#btn-fsc-next").click()
            page.wait_for_timeout(140)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.4812, -110.7625], 15.2, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(900)
        raw_bz = page.locator("#map-stage").screenshot()
        sz_bz = _save_thumb(raw_bz, OUT_DIR / "card_mogul.png")
        print(f"card_mogul.png    -> {sz_bz:,} B")

        # 7. 3D Well Map (Three.js subsurface terrain + 5,847 wellbores)
        show_chrome()
        page.goto(f"{base}/#wells-3d", wait_until="networkidle")
        page.wait_for_timeout(2400)
        canvas_loc = page.locator("#wells3d-root canvas").first
        raw_3d = canvas_loc.screenshot()
        sz_3d = _save_thumb(raw_3d, OUT_DIR / "card_wells3d.png")
        print(f"card_wells3d.png  -> {sz_3d:,} B")

        # 8. Where My Water Comes From (Upgradient 1/5/15-Yr Capture Zone at South Park)
        show_chrome()
        page.goto(f"{base}/#capture-zone", wait_until="networkidle")
        page.wait_for_timeout(1600)
        page.locator("#fsc-capture-preset").select_option("south_park")
        page.wait_for_timeout(1200)
        page.evaluate(
            """() => {
              const m = window.__THUMB_MAP__;
              if (m) m.setView([43.458, -110.768], 12.0, { animate: false });
            }"""
        )
        hide_chrome()
        page.wait_for_timeout(900)
        raw_cap = page.locator("#map-stage").screenshot()
        sz_cap = _save_thumb(raw_cap, OUT_DIR / "card_capture.png")
        print(f"card_capture.png  -> {sz_cap:,} B")

        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture Home guided-story card thumbnails.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8140")
    args = parser.parse_args()
    capture_all(args.base_url)


if __name__ == "__main__":
    main()
