import math
import unittest
import numpy as np

from app.vision.stitcher import measure_xy_matrix_skew, orthogonalize_xy_calibration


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


if __name__ == "__main__":
    unittest.main()
