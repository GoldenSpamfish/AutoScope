"""Tests for 40x slide mapping upgrades and the 40x Macro Close-Up filming strategy."""

from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from app.vision.autonomy import AutonomyController, MISSION_PRESETS, detect_oof_macro_shadow
from app.vision.stitcher import SlideMosaicScanner
from app.vision.tracker import TrackedMicrobe


def _make_track(
    track_id: int,
    *,
    diam_um: float,
    um_per_px: float = 0.16,
    cx: float = 960.0,
    cy: float = 540.0,
    speed_um_s: float = 18.0,
    focus_score: float = 1200.0,
    taxon_label: str = "Ciliate",
    taxon_group: str = "ciliate",
    taxon_confidence: float = 0.65,
) -> TrackedMicrobe:
    diam_px = diam_um / um_per_px
    area_px = math.pi * ((diam_px * 0.5) ** 2)
    t = TrackedMicrobe(
        track_id=track_id,
        cx=cx,
        cy=cy,
        bbox=(int(cx - diam_px * 0.5), int(cy - diam_px * 0.5), max(4, int(diam_px)), max(4, int(diam_px))),
        area_px=area_px,
        hits=16,
        misses=0,
        age_frames=16,
        focus_score=focus_score,
        vx_px_s=speed_um_s / um_per_px,
        vy_px_s=0.0,
        taxon_label=taxon_label,
        taxon_group=taxon_group,
        taxon_confidence=taxon_confidence,
    )
    return t


class _DummyCamera40x:
    """Synthetic camera that simulates a tilted 40x biological plane z_sharp(x, y) = a*x + b*y + c."""

    def __init__(self, stage: "_DummyStage40x", plane: tuple[float, float, float]) -> None:
        self.stage = stage
        self.plane = plane
        self._seq = 1
        # Crisp structured biological diatom/biofilm pattern on pearl-white 40x oblique background
        base = np.full((720, 1280, 3), (205, 198, 212), dtype=np.uint8)
        rng = np.random.default_rng(42)
        for _ in range(45):
            px = int(rng.integers(80, 1200))
            py = int(rng.integers(60, 660))
            rad = int(rng.integers(8, 26))
            cv2.circle(base, (px, py), rad, (55, 82, 52), 2)
            cv2.circle(base, (px + 2, py - 2), max(2, rad // 3), (38, 60, 42), -1)
        self._sharp_base = base

    def get_status(self) -> dict:
        return {"streaming": True}

    def _render(self) -> np.ndarray:
        pos = self.stage.get_positions_snapshot()
        x = float(pos["X"])
        y = float(pos["Y"])
        z = float(pos["Z"])
        a, b, c = self.plane
        z_true = a * x + b * y + c
        dz = abs(z - z_true)
        # Shift pattern slightly by stage XY so overlap phase correlation works cleanly
        sx = int(round((x - (-65.0)) * 20.0))
        sy = int(round((y - (-270.0)) * 20.0))
        shifted = np.roll(np.roll(self._sharp_base, sy, axis=0), sx, axis=1)
        if dz < 0.8:
            return shifted.copy()
        sigma = min(18.0, 0.55 * dz)
        k = max(3, int(round(sigma * 3.0)) | 1)
        k = min(k, 41)
        return cv2.GaussianBlur(shifted, (k, k), sigma)

    def get_latest_bgr(self):
        self._seq += 1
        return self._seq, time.monotonic(), self._render()

    def wait_for_bgr_frame(self, last_seq: int, timeout_s: float = 1.0):
        self._seq = max(self._seq + 1, last_seq + 1)
        return self._seq, time.monotonic(), self._render()


class _DummyStage40x:
    def __init__(self, *, effective_z_max: float = -1615.0) -> None:
        self.pos = {"X": -65.0, "Y": -270.0, "Z": -1910.0}
        self.effective_z_max = float(effective_z_max)
        self.z_crash_ceiling_deg = float(effective_z_max)
        self.z_commands: list[float] = []
        self.glide_vels: list[int] = []
        self.cal = {
            "active_objective": "40x",
            "z_up_sign": 1,
            "objectives": {
                "40x": {
                    "um_per_px": 0.16,
                    "deg_per_px_matrix": [[0.00127, 0.0], [0.0, 0.00127]],
                    "focus_band_deg": [-1960.0, -1870.0],
                    "z_ceiling_deg": float(effective_z_max),
                }
            },
        }

    def get_status(self) -> dict:
        return {
            "connected": True,
            "axes": [
                {"name": "X", "online": True, "position_deg": self.pos["X"], "min_deg": -200.0, "max_deg": 100.0, "effective_min_deg": -200.0, "effective_max_deg": 100.0},
                {"name": "Y", "online": True, "position_deg": self.pos["Y"], "min_deg": -450.0, "max_deg": -50.0, "effective_min_deg": -450.0, "effective_max_deg": -50.0},
                {"name": "Z", "online": True, "position_deg": self.pos["Z"], "min_deg": -2500.0, "max_deg": -1500.0, "effective_min_deg": -2500.0, "effective_max_deg": self.effective_z_max},
            ],
            "calibration": self.cal,
        }

    def get_calibration(self) -> dict:
        return self.cal

    def get_positions_snapshot(self) -> dict:
        return dict(self.pos)

    def get_motion_flags(self) -> dict:
        return {"X": False, "Y": False, "Z": False}

    def move_abs(self, axis: str, target_deg: float) -> None:
        if axis == "Z":
            self.z_commands.append(float(target_deg))
        self.pos[axis] = float(target_deg)

    def start_synchronized_glide(self, targets: dict, vels: dict, accel: int = 12) -> None:
        if "Z" in vels:
            self.glide_vels.append(int(vels["Z"]))
        for k, v in targets.items():
            if k == "Z":
                self.z_commands.append(float(v))
            self.pos[k] = float(v)

    def restore_axis_profiles(self, axes) -> None:
        pass

    def update_calibration(self, **kwargs) -> None:
        pass


class _DummyAutonomy40x:
    def __init__(self) -> None:
        self.tilt_received: list[tuple[float, float]] = []

    def get_status(self) -> dict:
        return {"mode": "autonomous", "look_mode": "raw_wb", "focus": {"hold_enabled": False}}

    def set_hold_focus(self, enabled: bool) -> None:
        pass

    def set_mode(self, mode: str, **kwargs) -> None:
        pass

    def set_ai_control(self, active: bool, task: str = "") -> None:
        pass

    def set_slide_tilt_plane(self, a: float, b: float) -> None:
        self.tilt_received.append((float(a), float(b)))


class Test40xMappingAndMacro(unittest.TestCase):
    def test_stitcher_raw_wb_look_serving_and_caching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scans_dir = Path(tmp)
            scan_dir = scans_dir / "scan_20261219_123500"
            scan_dir.mkdir(parents=True)
            raw_img = np.full((360, 640, 3), (200, 185, 212), dtype=np.uint8)
            cv2.circle(raw_img, (320, 180), 40, (60, 90, 55), -1)
            cv2.imwrite(str(scan_dir / "mosaic_raw.jpg"), raw_img)
            cv2.imwrite(str(scan_dir / "mosaic.jpg"), raw_img)
            (scan_dir / "meta.json").write_text(json.dumps({"objective": "40x", "look_mode": "raw_wb"}), encoding="utf-8")

            scanner = SlideMosaicScanner(camera=MagicMock(), stage=MagicMock(), autonomy=MagicMock(), scans_dir=scans_dir)
            p_prev = scanner.get_scan_image_path("scan_20261219_123500", preview=True, look="raw_wb", allow_render=True)
            p_full = scanner.get_scan_image_path("scan_20261219_123500", preview=False, look="raw_wb", allow_render=True)
            self.assertIsNotNone(p_prev)
            self.assertIsNotNone(p_full)
            self.assertEqual(p_prev.name, "preview_raw_wb.jpg")
            self.assertEqual(p_full.name, "mosaic_raw_wb.jpg")
            self.assertTrue(p_prev.exists() and p_full.exists())

    def test_40x_tilt3_scan_ceiling_clamp_and_surface_handoff(self) -> None:
        # True tilted 40x plane: z(x, y) = 0.45 * (x + 65) - 0.25 * (y + 270) - 1905
        # Constant c = -1905 - 0.45*(-65) + 0.25*(-270) = -1905 + 29.25 - 67.5 = -1943.25
        plane = (0.45, -0.25, -1943.25)
        stage = _DummyStage40x(effective_z_max=-1885.0)
        cam = _DummyCamera40x(stage, plane)
        auto = _DummyAutonomy40x()

        with tempfile.TemporaryDirectory() as tmp:
            scanner = SlideMosaicScanner(camera=cam, stage=stage, autonomy=auto, scans_dir=Path(tmp))
            # Fast test overrides for sleep/settle
            scanner._wait_stage_idle = lambda timeout_s=7.0: None  # type: ignore[method-assign]
            orig_grab = scanner._grab_clean_frame
            scanner._grab_clean_frame = lambda settle_s=0.0: orig_grab(0.0)  # type: ignore[method-assign]

            scanner._run_scan_worker(
                "scan_20261219_40x_unit",
                cols=4,
                rows=4,
                overlap=0.22,
                af_mode="tilt3",
                scope_mode="local",
                look_mode_arg="raw_wb",
            )
            st = scanner.get_status()
            self.assertEqual(st["state"], "DONE", msg=f"Scan failed: {st}")
            # Strictly obeyed effective_max_deg - 4.0 safety margin on EVERY Z command!
            self.assertTrue(stage.z_commands)
            self.assertLessEqual(max(stage.z_commands), -1885.0 - 4.0 + 1e-6)
            # Any continuous micro-dive used gentle 40x low-torque velocity (<= 20)
            for v in stage.glide_vels:
                self.assertLessEqual(v, 20)
            # Solved 40x tilt plane handed off to autonomy & saved in meta.json
            meta = scanner.get_scan_meta("scan_20261219_40x_unit")
            self.assertIsNotNone(meta)
            self.assertEqual(meta["look_mode"], "raw_wb")
            self.assertEqual(meta["objective"], "40x")
            self.assertIsNotNone(meta["focus_surface"]["plane"])
            self.assertTrue((Path(tmp) / "scan_20261219_40x_unit" / "mosaic_raw_wb.jpg").exists())
            self.assertTrue(auto.tilt_received)

    def test_macro_40x_preset_and_strict_size_filter(self) -> None:
        self.assertIn("macro_40x", MISSION_PRESETS)
        preset = MISSION_PRESETS["macro_40x"]
        self.assertFalse(preset["camp_xy"])
        self.assertEqual(preset["search_pace"], "balanced")
        self.assertGreaterEqual(float(preset["min_size_um"]), 10.5)

        with tempfile.TemporaryDirectory() as tmp:
            from app.vision.recorder import EncounterCatalog

            cat = EncounterCatalog(data_dir=Path(tmp))
            auto = AutonomyController(camera=MagicMock(), stage=MagicMock(), relay=MagicMock(), catalog=cat)
            auto.set_mission(preset="macro_40x")
            self.assertEqual(auto._zoom_setting, "1.0")

            # Lone 7.0-9.0 um slow/small nano-specks MUST be rejected (not fallen back to!)
            nano1 = _make_track(1, diam_um=7.5, um_per_px=0.16, cx=500.0, cy=400.0)
            nano2 = _make_track(2, diam_um=9.2, um_per_px=0.16, cx=1400.0, cy=700.0)
            out_nanos = auto.filter_macro_candidates(
                [nano1, nano2], objective="40x", um_per_px=0.16, sharp_track_min=520.0, group_frame_um=120.0
            )
            self.assertEqual(out_nanos, [])

            # True 10x-class macro ciliate (>= 10.5 um brightfield core = >= 100 px @ 1080p!) MUST pass
            macro_cil = _make_track(3, diam_um=12.5, um_per_px=0.16, cx=900.0, cy=500.0)
            out_mixed = auto.filter_macro_candidates(
                [nano1, macro_cil], objective="40x", um_per_px=0.16, sharp_track_min=520.0, group_frame_um=120.0
            )
            self.assertEqual([t.track_id for t in out_mixed], [3])

            # Dense 3-organism interacting swarm around a 9.2 um lead MUST pass!
            sw1 = _make_track(10, diam_um=9.2, um_per_px=0.16, cx=800.0, cy=500.0)
            sw2 = _make_track(11, diam_um=7.8, um_per_px=0.16, cx=880.0, cy=520.0)
            sw3 = _make_track(12, diam_um=8.0, um_per_px=0.16, cx=840.0, cy=560.0)
            out_swarm = auto.filter_macro_candidates(
                [sw1, sw2, sw3], objective="40x", um_per_px=0.16, sharp_track_min=520.0, group_frame_um=120.0
            )
            self.assertEqual([t.track_id for t in out_swarm], [10])

    def test_native_40x_map_waypoints_use_zero_parcentric_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            from app.vision.recorder import EncounterCatalog

            root = Path(tmp)
            cat = EncounterCatalog(data_dir=root)
            scans = root / "scans"
            s40 = scans / "scan_20261219_124000"
            s40.mkdir(parents=True)
            (s40 / "meta.json").write_text(
                json.dumps(
                    {
                        "objective": "40x",
                        "tiles": [
                            {"x_deg": -62.5, "y_deg": -268.0, "z_deg": -1920.0, "aoi_score": 45.0, "sharpness": 620.0, "clump_pct": 1.2}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (s40 / "specimens.json").write_text(
                json.dumps(
                    [
                        {"label": "Giant Cosmarium", "x_deg": -65.0, "y_deg": -270.0, "z_deg": -1925.5, "verified": True}
                    ]
                ),
                encoding="utf-8",
            )

            stage = _DummyStage40x(effective_z_max=-1615.0)
            auto = AutonomyController(camera=MagicMock(), stage=stage, relay=MagicMock(), catalog=cat)
            auto._build_patrol_grid_locked()
            # Must contain exact native (-65.0, -270.0) WITHOUT (-0.71, -1.93) 10x->40x parcentric shift!
            self.assertIn((-65.0, -270.0), auto._patrol_waypoints[:4])
            self.assertIn((-62.5, -268.0), auto._patrol_waypoints[:4])
            self.assertIn((-65.0, -270.0), auto._patrol_waypoint_z_hint_native)
            self.assertAlmostEqual(auto._patrol_waypoint_z_hints[(-65.0, -270.0)], -1925.5, places=1)

    def test_oof_macro_shadow_detector_flags_soft_shadow_and_ignores_sharp_or_vignette(self) -> None:
        # 1. Smooth condenser vignetting alone must NOT trigger
        yy, xx = np.mgrid[0:720, 0:1280].astype(np.float32)
        vig = 205.0 - 25.0 * (((xx - 640.0) / 640.0) ** 2 + ((yy - 360.0) / 360.0) ** 2)
        vig_bgr = np.repeat(np.clip(vig, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        self.assertFalse(detect_oof_macro_shadow(vig_bgr)["detected"])

        # 2. Large localized soft out-of-focus macro shadow on vignetted 40x oblique water MUST trigger
        oof_img = vig_bgr.copy()
        cv2.circle(oof_img, (640, 360), 95, (145, 145, 145), -1)
        oof_img = cv2.GaussianBlur(oof_img, (61, 61), 22.0)
        res_oof = detect_oof_macro_shadow(oof_img)
        self.assertTrue(res_oof["detected"], msg=f"Expected OOF shadow detection, got {res_oof}")
        self.assertIsNotNone(res_oof["bbox"])

        # 3. Crisp sharp in-focus high-texture specimen must NOT trigger an unnecessary Z-dive
        sharp_img = vig_bgr.copy()
        cv2.circle(sharp_img, (640, 360), 75, (45, 55, 45), -1)
        for r_k in range(15, 70, 12):
            cv2.circle(sharp_img, (640, 360), r_k, (220, 225, 215), 3)
        self.assertFalse(detect_oof_macro_shadow(sharp_img)["detected"])

    def test_brightfield_vollath_f4_and_bounded_ransac_fallback(self) -> None:
        from app.vision.stitcher import compute_vollath_f4_bio, fit_ransac_focus_surface

        # Brightfield oblique image with illumination gradient + sharp dark diatoms MUST produce positive F4
        yy, xx = np.mgrid[0:360, 0:640].astype(np.float32)
        bf = 215.0 - 20.0 * (xx / 640.0)
        bf_bgr = np.repeat(np.clip(bf, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        for cx_d in range(140, 520, 60):
            cv2.circle(bf_bgr, (cx_d, 180), 9, (50, 75, 48), 2)
        f4_sharp = compute_vollath_f4_bio(bf_bgr)
        f4_blur = compute_vollath_f4_bio(cv2.GaussianBlur(bf_bgr, (25, 25), 8.0))
        self.assertGreater(f4_sharp, 5.0)
        self.assertGreater(f4_sharp, f4_blur * 3.0)

        # Noisy anchors implying an unphysical 3.1 deg/deg cliff MUST NOT bypass max_slope_y!
        noisy = [(-65.1, -242.9, -1878.2), (-65.4, -240.3, -1860.2), (-67.9, -244.9, -1869.2), (-62.4, -242.3, -1869.4)]
        plane, _inl = fit_ransac_focus_surface(noisy, inlier_tol_deg=5.5, max_slope_x=1.4, max_slope_y=0.9)
        self.assertIsNotNone(plane)
        self.assertLessEqual(abs(plane[0]), 1.4)
        self.assertLessEqual(abs(plane[1]), 0.9)

    def test_40x_brightfield_tracker_does_not_meniscus_kill_giant_and_fills_translucent_ring(self) -> None:
        from app.vision.tracker import MicrobeTracker

        tr = MicrobeTracker(min_area_px_full=110.0, max_area_px_full=420000.0)
        bg = np.full((720, 1280, 3), (205, 200, 208), dtype=np.uint8)
        # Static background diatoms anchor ego-motion estimation at (0, 0) like real slide water
        for dx_i, dy_i in ((120, 110), (1120, 130), (160, 610), (1080, 590), (640, 100), (640, 630)):
            cv2.circle(bg, (dx_i, dy_i), 10, (90, 105, 92), -1)
        # Warm up background
        t0 = 100.0
        for k in range(5):
            tr.process(bg, timestamp=t0 + k * 0.05)

        # 1. Giant interior dark organism (~7% of FOV, 240x240 dark body) MUST NOT trigger MENISCUS!
        f_giant = bg.copy()
        cv2.circle(f_giant, (640, 360), 120, (30, 38, 32), -1)
        _tracks, metrics = tr.process(f_giant, timestamp=t0 + 0.30)
        self.assertNotEqual(metrics.get("suppressed"), "MENISCUS")

        # 2. Hollow translucent ciliate ring (140 px outer diameter, bright water interior) MUST report filled body area!
        tr2 = MicrobeTracker(min_area_px_full=110.0, max_area_px_full=420000.0)
        for k in range(5):
            tr2.process(bg, timestamp=t0 + k * 0.05)
        for k in range(4):
            fr = bg.copy()
            cx = 400 + k * 35
            cv2.circle(fr, (cx, 360), 70, (70, 80, 75), 6)  # Thin hollow rim on brightfield water
            tracks2, _m2 = tr2.process(fr, timestamp=t0 + 0.30 + k * 0.05)
        self.assertTrue(tracks2, "Expected hollow brightfield ciliate to be tracked")
        diam_px = 2.0 * math.sqrt(tracks2[0].area_px / math.pi)
        self.assertGreater(diam_px, 105.0, f"Expected convex-hull filled body (~140px), got {diam_px:.1f}px")


if __name__ == "__main__":
    unittest.main()
