"""Unit tests for live 2D quadratic darkfield vignette floor & S-toe HDR enhancement."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from app.vision.autonomy import AutonomyController


def _make_vignetted_darkfield_frame(height: int = 720, width: int = 1280) -> np.ndarray:
    """Create a synthetic shifted-patch darkfield frame with realistic purple UVC cast and 24-DN vignette."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = (xx / float(width - 1)) * 2.0 - 1.0  # -1 left .. +1 right
    yn = (yy / float(height - 1)) * 2.0 - 1.0

    # Smooth quadratic vignette: ~36 left -> ~60 center-right -> ~46 right
    g_base = 60.0 - 14.5 * (xn ** 2) + 5.0 * xn - 4.0 * (yn ** 2)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.7, size=(height, width, 1)).astype(np.float32)

    b = g_base + 12.0 + noise[:, :, 0]
    g = g_base + noise[:, :, 0]
    r = g_base + 6.0 + noise[:, :, 0]
    return np.clip(np.stack([b, g, r], axis=-1), 6.0, 255.0).astype(np.uint8)


class TestDarkfieldEnhance(unittest.TestCase):
    def test_vignette_flattening_and_dim_organism_recovery(self) -> None:
        cv2.setNumThreads(1)
        bgr = _make_vignetted_darkfield_frame(720, 1280).astype(np.float32)

        # Dim +18 DN translucent organism near the darker left edge
        dim_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.ellipse(dim_mask, (110, 360), (22, 10), 25, 0, 360, 255, -1)
        bgr[dim_mask > 0] += np.array([18.0, 18.0, 18.0], dtype=np.float32)

        # Bright +190 DN diatom on the right
        bright_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.ellipse(bright_mask, (1080, 200), (35, 14), -20, 0, 360, 255, -1)
        bgr[bright_mask > 0] += np.array([190.0, 190.0, 190.0], dtype=np.float32)

        frame = np.clip(bgr, 0.0, 255.0).astype(np.uint8)
        enh = AutonomyController._enhance_frame_bgr(frame, look_mode="darkfield")
        gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)

        # 1) Every 8-column median must stay flat jet-black (<= 1.0)
        _, w = gray.shape
        col_medians = [float(np.median(gray[:, i * w // 8 : (i + 1) * w // 8])) for i in range(8)]
        self.assertTrue(all(m <= 1.0 for m in col_medians), f"Vignette haze leaked into columns: {col_medians}")

        # 2) Dim left-edge organism must be clearly recovered (>= 40)
        dim_roi = gray[335:385, 80:140]
        self.assertGreaterEqual(int(dim_roi.max()), 40, f"Dim left-edge organism crushed: max={int(dim_roi.max())}")

        # 3) Bright right diatom stays unclipped (<= 240)
        bright_roi = gray[170:230, 1030:1130]
        self.assertLessEqual(int(bright_roi.max()), 240, f"Bright diatom clipped: max={int(bright_roi.max())}")

    def test_large_dark_air_bubble_robustness(self) -> None:
        cv2.setNumThreads(1)
        frame = _make_vignetted_darkfield_frame(720, 1280)

        # Add ~30%-area pitch-black air bubble (DN = 8) in bottom-right corner
        bubble_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.ellipse(bubble_mask, (1060, 560), (430, 320), 0, 0, 360, 255, -1)
        self.assertGreaterEqual(float(np.mean(bubble_mask > 0)), 0.25)
        frame[bubble_mask > 0] = (8, 8, 8)

        enh = AutonomyController._enhance_frame_bgr(frame, look_mode="darkfield")
        gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)

        clean_water = gray[bubble_mask == 0]
        med = float(np.median(clean_water))
        p95 = float(np.percentile(clean_water, 95))
        self.assertLessEqual(med, 2.0, f"Clean water median drifted with large bubble: {med}")
        self.assertLessEqual(p95, 8.0, f"Clean water p95 polluted near large bubble: {p95}")

    def test_mosaic_branch_contract_unchanged(self) -> None:
        cv2.setNumThreads(1)
        # 2600x400 mosaic strip (max dim >= 2500) with black 0 corner padding
        strip = np.zeros((400, 2600, 3), dtype=np.uint8)
        strip[24:376, 32:2568] = (62, 50, 56)  # uniform pond water interior
        cv2.circle(strip, (1300, 200), 18, (235, 235, 235), -1)  # bright diatom

        enh = AutonomyController._enhance_frame_bgr(strip, look_mode="darkfield")
        gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)

        # Padded corners must remain 0
        self.assertEqual(int(enh[0:12, 0:12].max()), 0)
        self.assertEqual(int(enh[-12:, -12:].max()), 0)
        # Interior water median remains jet-black (<= 2.0)
        water_roi = gray[80:320, 200:1000]
        self.assertLessEqual(float(np.median(water_roi)), 2.0)

    def test_live_720p_latency_budget(self) -> None:
        cv2.setNumThreads(1)
        frame = _make_vignetted_darkfield_frame(720, 1280)
        # Warm up class-level cached quadratic basis & LUTs
        AutonomyController._enhance_frame_bgr(frame, look_mode="darkfield")

        timings_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            AutonomyController._enhance_frame_bgr(frame, look_mode="darkfield")
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(timings_ms))
        self.assertLess(med_ms, 90.0, f"Live 720p enhance exceeded 90ms budget: {med_ms:.1f}ms ({timings_ms})")


if __name__ == "__main__":
    unittest.main()
