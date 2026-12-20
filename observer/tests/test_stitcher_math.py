import math
import unittest
import numpy as np

from app.vision.stitcher import measure_xy_matrix_skew, order_grid_plan_ascending_z, orthogonalize_xy_calibration


class TestOrthogonalXYCalibration(unittest.TestCase):
    def test_measure_skew_detects_corrupted_000246_matrix(self):
        # Actual corrupted 10x matrix saved by old loose cos_ang<=0.34 probe on scan_20261218_000246
        bad_mat = np.array([[-0.000995, -0.004971], [0.005655, 0.000534]], dtype=np.float64)
        skew_deg, iso = measure_xy_matrix_skew(bad_mat)
        self.assertGreater(skew_deg, 15.0)
        self.assertGreaterEqual(iso, 1.0)
        self.assertLessEqual(iso, 1.25)

        # Clean orthogonal matrix from scan_20261216_210219 (VERIFIED PASS 81/100)
        good_mat = np.array([[-0.0, -0.004663], [0.005412, -0.000109]], dtype=np.float64)
        skew_g, iso_g = measure_xy_matrix_skew(good_mat)
        self.assertLess(skew_g, 2.0)
        self.assertLess(iso_g, 1.25)

    def test_orthogonalize_rejects_corrupted_17deg_probe(self):
        bad_mat = np.array([[-0.000995, -0.004971], [0.005655, 0.000534]], dtype=np.float64)
        j_bad = np.linalg.inv(bad_mat)
        res = orthogonalize_xy_calibration(j_bad[:, 0], j_bad[:, 1], max_skew_deg=5.0, max_iso_ratio=1.32)
        self.assertIsNone(res)

    def test_orthogonalize_polar_projects_clean_probe_to_zero_skew_both_handedness(self):
        for sgn in (1.0, -1.0):
            ang_x = math.radians(-85.5)
            ang_y = ang_x + sgn * math.radians(90.0 - 3.2)
            nx_true, ny_true = 198.0, 177.0
            vx = np.array([math.cos(ang_x) * nx_true, math.sin(ang_x) * nx_true])
            vy = np.array([math.cos(ang_y) * ny_true, math.sin(ang_y) * ny_true])

            res = orthogonalize_xy_calibration(vx, vy, max_skew_deg=5.0, max_iso_ratio=1.35)
            self.assertIsNotNone(res)
            self.assertAlmostEqual(res["skew_deg"], 3.2, places=3)

            mat = res["mat_deg_per_px"]
            j_orth = res["j_px_per_deg"]
            out_skew, out_iso = measure_xy_matrix_skew(mat)
            self.assertLess(out_skew, 1e-6)
            self.assertAlmostEqual(out_iso, nx_true / ny_true, places=6)
            self.assertAlmostEqual(float(np.linalg.norm(j_orth[:, 0])), nx_true, places=6)
            self.assertAlmostEqual(float(np.linalg.norm(j_orth[:, 1])), ny_true, places=6)
            det_raw = float(vx[0] * vy[1] - vx[1] * vy[0])
            det_orth = float(np.linalg.det(j_orth))
            self.assertEqual(det_raw > 0, det_orth > 0)
            self.assertTrue(np.allclose(mat @ j_orth, np.eye(2), atol=1e-9))

    def test_orthogonalize_rejects_bad_aspect_or_collinear(self):
        self.assertIsNone(orthogonalize_xy_calibration(np.array([200.0, 0.0]), np.array([0.0, 100.0]), max_iso_ratio=1.35))
        self.assertIsNone(orthogonalize_xy_calibration(np.array([150.0, 10.0]), np.array([150.0, 12.0])))
        self.assertIsNone(orthogonalize_xy_calibration(np.array([0.0, 0.0]), np.array([0.0, 150.0])))

    def test_ascending_z_grid_ordering_eliminates_within_row_z_reversals(self):
        # Reproduce exact 36x50 slide geometry & tilt plane from scan_20261218_012120
        plane = (0.60486, -0.11969, -2737.818)
        plan = []
        for r in range(36):
            tx = -19.7 - r * 2.40
            for c in range(50):
                ty = -341.7 + c * 4.09
                plan.append((r, c, tx, ty))

        ordered, row_x_sign, col_y_sign = order_grid_plan_ascending_z(plan, plane)
        self.assertEqual(len(ordered), len(plan))
        self.assertEqual(row_x_sign, 1)
        self.assertEqual(col_y_sign, -1)

        # Verify ZERO within-row downward Z moves and monotonically ascending row-median Z!
        prev_r = None
        prev_z = None
        within_row_down = 0
        row_meds = []
        cur_row_zs = []
        for r, _c, tx, ty in ordered:
            z = plane[0] * tx + plane[1] * ty + plane[2]
            if prev_r == r and prev_z is not None and z < prev_z - 1e-6:
                within_row_down += 1
            if prev_r is not None and r != prev_r:
                row_meds.append(float(np.median(cur_row_zs)))
                cur_row_zs = []
            cur_row_zs.append(z)
            prev_r = r
            prev_z = z
        if cur_row_zs:
            row_meds.append(float(np.median(cur_row_zs)))

        self.assertEqual(within_row_down, 0, "Within-row Z MUST climb monotonically upward with zero downward reversals!")
        for i in range(1, len(row_meds)):
            self.assertGreater(row_meds[i], row_meds[i - 1], "Row median Z must climb monotonically upward!")

    def test_darkfield_suppresses_opaque_shadow_purple_blotch_while_preserving_green(self):
        from app.vision.autonomy import AutonomyController

        # Synthetic brightfield raw frame (pinkish background B=66, G=38, R=56) with:
        # 1) Opaque detritus core having UVC shadow magenta noise (B=20, G=2, R=24)
        # 2) Chlorophyll-green algal patch (B=14, G=48, R=16)
        raw = np.full((240, 320, 3), (66, 38, 56), dtype=np.uint8)
        raw[80:110, 60:90] = (20, 2, 24)      # opaque magenta-noisy shadow core
        raw[80:110, 180:210] = (14, 48, 16)   # emerald green organism
        df = AutonomyController._enhance_frame_bgr(raw, clip_limit=1.70, look_mode="darkfield")
        core = df[86:104, 66:84].mean(axis=(0, 1))
        alga = df[86:104, 186:204].mean(axis=(0, 1))
        # Opaque core must stay low/suppressed (NOT bright purple >35!)
        self.assertLess(float(core[2]), 32.0, f"Opaque shadow core amplified into bright purple: BGR={core}")
        self.assertLess(float(core[0]), 32.0, f"Opaque shadow core amplified into bright purple: BGR={core}")
        # Emerald green organism must stay vividly green (G > R and G > B)
        self.assertGreater(float(alga[1]), float(alga[2]) + 15.0, f"Green alga lost emerald tint: BGR={alga}")

    def test_clip_audit_ledger_roundtrip_and_newest_first(self):
        import tempfile
        from pathlib import Path
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(Path(td) / "encounters")
            rec = EncounterRecorder(cat)
            rec._append_clip_audit({"id": "enc_1", "discarded": True, "reason": "too short"})
            rec._append_clip_audit({"id": "enc_2", "discarded": False, "reason": "saved", "quality_score": 89.5})
            rows = rec.read_clip_audit(limit=10)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["id"], "enc_2")
            self.assertFalse(rows[0]["discarded"])
            self.assertEqual(rows[1]["id"], "enc_1")
            self.assertTrue(rows[1]["discarded"])

    def test_pump_slide_seal_10s_and_hourly_rate_limit(self):
        import tempfile
        from pathlib import Path
        from app.hardware.relay import MAX_DURATION_S, RelayRateLimitError, SHUR01AController

        self.assertLessEqual(MAX_DURATION_S, 10.0)
        with tempfile.TemporaryDirectory() as td:
            now = [10000.0]
            hist_p = Path(td) / "pump_hist.json"
            ctrl = SHUR01AController(history_path=hist_p, max_clears_per_hour=3, wall_time_fn=lambda: now[0])
            # Reject >10.0 s immediately
            with self.assertRaises(ValueError):
                ctrl.start_slide_clear(12.0)
            # Pre-seed 3 clears within last 40 minutes -> 4th clear MUST raise RelayRateLimitError!
            ctrl._clear_timestamps = [now[0] - 2400.0, now[0] - 1200.0, now[0] - 300.0]
            with self.assertRaises(RelayRateLimitError):
                ctrl.start_slide_clear(8.0)
            # Once oldest ages past 60 min, status clears_last_hour drops to 2!
            now[0] += 1300.0
            self.assertEqual(ctrl.get_status()["clears_last_hour"], 2)

    def test_darkfield_multiplicative_vignette_destriping(self):
        import cv2
        import tempfile
        from pathlib import Path
        from app.vision.stitcher import stitch_grid_tiles

        cv2.setNumThreads(1)
        rng = np.random.default_rng(7)
        tw, th = 320, 180
        cols, rows = 5, 3
        step_x = int(round(tw * 0.75))
        step_y = int(round(th * 0.75))
        world_w = cols * step_x + tw + 40
        world_h = rows * step_y + th + 40

        # Dense evenly-distributed darkfield scatterers across world canvas (ground-truth scatter uniform across columns)
        sig_world = np.zeros((world_h, world_w, 3), dtype=np.float32)
        for gy in range(10, world_h - 10, 14):
            for gx in range(10, world_w - 10, 14):
                cx = int(gx + rng.integers(-4, 5))
                cy = int(gy + rng.integers(-4, 5))
                val = float(rng.uniform(26.0, 48.0))
                col = (val * 1.0, val * 1.15, val * 0.95)
                cv2.circle(sig_world, (cx, cy), int(rng.integers(2, 4)), col, -1)
        sig_world = cv2.GaussianBlur(sig_world, (3, 3), 0.7)

        # Synthetic 4x left-to-right optical darkfield vignette (0.25 left third -> 1.0 right two-thirds)
        xs = np.linspace(0.0, 1.0, tw, dtype=np.float32)
        vig_1d = 0.25 + 0.75 * np.clip((xs - 0.10) / 0.45, 0.0, 1.0)
        vig_2d = np.broadcast_to(vig_1d[None, :], (th, tw))
        bg_slope_1d = -5.5 + 8.0 * xs
        base_bg = np.array([60.0, 36.0, 52.0], dtype=np.float32)[None, None, :] + bg_slope_1d[None, :, None]

        with tempfile.TemporaryDirectory():
            tiles = []
            for r in range(rows):
                for c in range(cols):
                    x0 = 10 + c * step_x
                    y0 = 10 + r * step_y
                    patch_sig = sig_world[y0 : y0 + th, x0 : x0 + tw, :]
                    tile_f = base_bg + patch_sig * vig_2d[:, :, None] + rng.normal(0.0, 0.35, (th, tw, 3)).astype(np.float32)
                    tile_u8 = np.clip(tile_f, 0.0, 255.0).astype(np.uint8)
                    tiles.append(
                        {
                            "grid_r": r,
                            "grid_c": c,
                            "nom_px_x": float(c * step_x),
                            "nom_px_y": float(r * step_y),
                            "x_deg": float(c * 3.0),
                            "y_deg": float(r * 2.0),
                            "z_deg": -1415.0,
                            "sharpness": 1200.0,
                            "image": tile_u8,
                        }
                    )

            canvas, meta = stitch_grid_tiles(
                tiles,
                tile_w=tw,
                tile_h=th,
                overlap_frac=0.25,
                objective="10x",
                refine_phase=False,
            )

        self.assertGreaterEqual(float(meta["illum_vignette_ratio"]), 1.5)
        g = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = np.abs(g - cv2.GaussianBlur(g, (21, 21), 0))
        cw = g.shape[1]
        # Interior region across columns should have uniform specimen scatter & flat background
        bin_w = max(24, step_x // 4)
        p98_bins = [
            float(np.percentile(hp[20:-20, bx : bx + bin_w], 98))
            for bx in range(tw // 2, cw - tw // 2 - bin_w, bin_w)
        ]
        self.assertGreaterEqual(len(p98_bins), 4)
        ratio = max(p98_bins) / max(0.5, min(p98_bins))
        self.assertLess(ratio, 1.65, f"Column scatter ripple still too high: ratio={ratio:.2f}, bins={p98_bins}")
        col_med_std = float(np.std(np.median(g[20:-20, 40:-40], axis=0)))
        self.assertLess(col_med_std, 1.2, f"Column background ripple too high: std={col_med_std:.2f}")


if __name__ == "__main__":
    unittest.main()
