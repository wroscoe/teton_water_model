#!/usr/bin/env python3
"""Unit tests for the FF3D v1 3-level groundwater flow binary (stdlib only)."""

from __future__ import annotations

import array
import gzip
import math
import statistics
import struct
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_PATH = ROOT_DIR / "data" / "flow_field_3d.bin"

HEADER_FMT = "<4sHHHHfffffHHH26x"
EXPECTED_MAGIC = b"FF3D"
EXPECTED_VERSION = 1
EXPECTED_N_LEVELS = 3
EXPECTED_NX = 174
EXPECTED_NY = 240
EXPECTED_N_CELLS = EXPECTED_NX * EXPECTED_NY  # 41,760
EXPECTED_DEPTHS_FT = (25, 95, 320)
EXPECTED_BBOX = (-110.945, 43.244, -110.504, 43.686)
EXPECTED_SAT_OFFSET = 64
EXPECTED_VEL_OFFSET = 64 + EXPECTED_N_CELLS  # 41,824
EXPECTED_TOTAL_BYTES = 542_944
CM_PER_FT = 30.48


def _read_int16_plane(raw: bytes, offset: int, count: int) -> array.array:
    arr = array.array("h")
    arr.frombytes(raw[offset : offset + count * 2])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


class FlowField3DBinaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BIN_PATH.is_file():
            raise FileNotFoundError(f"Missing FF3D binary: {BIN_PATH}")
        cls.raw = BIN_PATH.read_bytes()
        cls.header_size = struct.calcsize(HEADER_FMT)
        fields = struct.unpack_from(HEADER_FMT, cls.raw, 0)
        (
            cls.magic,
            cls.version,
            cls.n_levels,
            cls.nx,
            cls.ny,
            cls.west,
            cls.south,
            cls.east,
            cls.north,
            cls.scale_cm_day,
            d0,
            d1,
            d2,
        ) = fields
        cls.depths_ft = (d0, d1, d2)
        cls.n_cells = cls.nx * cls.ny
        cls.sat_bits = cls.raw[EXPECTED_SAT_OFFSET : EXPECTED_SAT_OFFSET + cls.n_cells]
        cls.vx_levels = []
        cls.vy_levels = []
        for k in range(cls.n_levels):
            base = EXPECTED_VEL_OFFSET + k * 2 * cls.n_cells * 2
            cls.vx_levels.append(_read_int16_plane(cls.raw, base, cls.n_cells))
            cls.vy_levels.append(_read_int16_plane(cls.raw, base + cls.n_cells * 2, cls.n_cells))

    def _cell_index(self, lat: float, lon: float) -> tuple[int, int, int]:
        dx = (self.east - self.west) / self.nx
        dy = (self.north - self.south) / self.ny
        col = int((lon - self.west) / dx)
        row = int((self.north - lat) / dy)
        col = max(0, min(self.nx - 1, col))
        row = max(0, min(self.ny - 1, row))
        return row, col, row * self.nx + col

    def test_exact_size_alignment_and_gzip_budget(self) -> None:
        self.assertEqual(self.header_size, 64)
        self.assertEqual(EXPECTED_SAT_OFFSET % 4, 0)
        self.assertEqual(EXPECTED_VEL_OFFSET, 41_824)
        self.assertEqual(EXPECTED_VEL_OFFSET % 4, 0)
        self.assertEqual(len(self.raw), EXPECTED_TOTAL_BYTES)
        self.assertLess(len(self.raw), 550 * 1024)

        gz_bytes = len(gzip.compress(self.raw, compresslevel=6))
        self.assertLess(gz_bytes, 180 * 1024, f"gzip6 size {gz_bytes} B exceeds 180 KB budget")

    def test_header_fields_and_zero_padding(self) -> None:
        self.assertEqual(self.magic, EXPECTED_MAGIC)
        self.assertEqual(self.version, EXPECTED_VERSION)
        self.assertEqual(self.n_levels, EXPECTED_N_LEVELS)
        self.assertEqual(self.nx, EXPECTED_NX)
        self.assertEqual(self.ny, EXPECTED_NY)
        self.assertEqual(self.n_cells, EXPECTED_N_CELLS)
        self.assertAlmostEqual(self.west, EXPECTED_BBOX[0], places=4)
        self.assertAlmostEqual(self.south, EXPECTED_BBOX[1], places=4)
        self.assertAlmostEqual(self.east, EXPECTED_BBOX[2], places=4)
        self.assertAlmostEqual(self.north, EXPECTED_BBOX[3], places=4)
        self.assertAlmostEqual(self.scale_cm_day, 1.0, places=6)
        self.assertEqual(self.depths_ft, EXPECTED_DEPTHS_FT)
        # Trailing 26 header bytes (38..64) must be strictly zero
        self.assertEqual(self.raw[38:64], b"\x00" * 26)

    def test_sat_bits_hygiene_and_monotonic_saturation(self) -> None:
        counts = [0, 0, 0]
        for b in self.sat_bits:
            self.assertEqual(b & ~0x07, 0, f"Unexpected high bit set in sat_bits: {b:#x}")
            if b & 1:
                counts[0] += 1
            if b & 2:
                counts[1] += 1
            if b & 4:
                counts[2] += 1

        self.assertGreater(counts[0], 0)
        self.assertLess(counts[0], counts[1], "Expected sat(25 ft) < sat(95 ft)")
        self.assertLess(counts[1], counts[2], "Expected sat(95 ft) < sat(320 ft)")
        self.assertLess(counts[2], self.n_cells)

    def test_zero_velocity_on_all_unsaturated_cells_and_int16_headroom(self) -> None:
        for k in range(self.n_levels):
            bit = 1 << k
            vx = self.vx_levels[k]
            vy = self.vy_levels[k]
            max_abs = 0
            sum_vy_sat = 0
            n_sat = 0
            for i in range(self.n_cells):
                x = vx[i]
                y = vy[i]
                if (self.sat_bits[i] & bit) == 0:
                    if x != 0 or y != 0:
                        self.fail(
                            f"Non-zero velocity ({x}, {y}) on unsaturated cell {i} at level {k}"
                        )
                else:
                    n_sat += 1
                    sum_vy_sat += y
                    ax = abs(x)
                    ay = abs(y)
                    if ax > max_abs:
                        max_abs = ax
                    if ay > max_abs:
                        max_abs = ay
            self.assertGreater(n_sat, 0)
            self.assertLess(max_abs, 32_767, f"int16 saturation detected at level {k}")
            # Valley-wide groundwater flows predominantly North -> South (mean vy < 0)
            self.assertLess(sum_vy_sat / n_sat, 0.0, f"Expected southward mean vy at level {k}")

    def test_jac_airport_vadose_and_95ft_outwash_plume(self) -> None:
        _, _, idx = self._cell_index(43.603, -110.737)
        bits = self.sat_bits[idx]

        # Level 0 (25 ft): dry vadose terrace
        self.assertEqual(bits & 1, 0, "JAC Airport should be dry at 25 ft")
        self.assertEqual(self.vx_levels[0][idx], 0)
        self.assertEqual(self.vy_levels[0][idx], 0)

        # Level 1 (95 ft): fast SW outwash (~35-44 ft/d = 1050-1350 cm/d, azimuth 195-235 deg)
        self.assertNotEqual(bits & 2, 0, "JAC Airport should be saturated at 95 ft")
        vx95 = self.vx_levels[1][idx] * self.scale_cm_day
        vy95 = self.vy_levels[1][idx] * self.scale_cm_day
        spd95_cm = math.hypot(vx95, vy95)
        az95 = (math.degrees(math.atan2(vx95, vy95)) + 360.0) % 360.0
        self.assertGreaterEqual(spd95_cm, 1050.0)
        self.assertLessEqual(spd95_cm, 1350.0)
        self.assertGreaterEqual(az95, 195.0)
        self.assertLessEqual(az95, 235.0)

        # Level 2 (320 ft): saturated and much slower than 95 ft outwash
        self.assertNotEqual(bits & 4, 0, "JAC Airport should be saturated at 320 ft")
        spd320_cm = math.hypot(self.vx_levels[2][idx], self.vy_levels[2][idx]) * self.scale_cm_day
        self.assertLess(spd320_cm, 0.25 * spd95_cm)

    def test_deep_aquifer_slowdown_and_directional_shear(self) -> None:
        sp95_all = []
        sp320_all = []
        shear_gt15 = 0
        n_both = 0
        speed_thresh = 0.2 * CM_PER_FT  # ~6.1 cm/d

        vx1, vy1 = self.vx_levels[1], self.vy_levels[1]
        vx2, vy2 = self.vx_levels[2], self.vy_levels[2]

        for i in range(self.n_cells):
            b = self.sat_bits[i]
            s1 = bool(b & 2)
            s2 = bool(b & 4)
            v1 = math.hypot(vx1[i], vy1[i]) * self.scale_cm_day if s1 else 0.0
            v2 = math.hypot(vx2[i], vy2[i]) * self.scale_cm_day if s2 else 0.0
            if s1:
                sp95_all.append(v1)
            if s2:
                sp320_all.append(v2)
            if s1 and s2 and v1 > speed_thresh and v2 > speed_thresh:
                n_both += 1
                cos_a = (vx1[i] * vx2[i] + vy1[i] * vy2[i]) / (v1 * v2)
                cos_a = max(-1.0, min(1.0, cos_a))
                ang = math.degrees(math.acos(cos_a))
                if ang > 15.0:
                    shear_gt15 += 1

        med95 = statistics.median(sp95_all)
        med320 = statistics.median(sp320_all)
        self.assertLess(
            med320,
            0.35 * med95,
            f"Expected 320 ft median ({med320:.1f} cm/d) << 95 ft median ({med95:.1f} cm/d)",
        )
        self.assertGreater(n_both, 1000)
        shear_pct = 100.0 * shear_gt15 / n_both
        self.assertGreater(
            shear_pct,
            5.0,
            f"Expected >5% deep directional shear (>15 deg), got {shear_pct:.2f}%",
        )

    def test_wilson_shallow_saturated_and_mountain_corner_dry(self) -> None:
        _, _, w_idx = self._cell_index(43.5005, -110.8755)
        self.assertEqual(self.sat_bits[w_idx] & 0x07, 0x07, "Wilson floodplain should be saturated at all 3 depths")

        # NW Teton mountain corner (row=0, col=0) must be unsaturated and zero
        self.assertEqual(self.sat_bits[0], 0)
        for k in range(self.n_levels):
            self.assertEqual(self.vx_levels[k][0], 0)
            self.assertEqual(self.vy_levels[k][0], 0)


if __name__ == "__main__":
    unittest.main()
