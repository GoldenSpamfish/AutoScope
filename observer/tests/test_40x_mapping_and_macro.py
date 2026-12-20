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

    def test_stitch_grid_tiles_40x_sharp_brightfield_and_rect_crop(self) -> None:
        from app.vision.stitcher import stitch_grid_tiles

        # Textured pearl-white brightfield landscape larger than 4x4 grid so real tile shifts overlap cleanly
        rng = np.random.default_rng(7)
        scene = np.full((1800, 3200, 3), (208, 202, 214), dtype=np.uint8)
        for _ in range(260):
            px = int(rng.integers(30, 3170))
            py = int(rng.integers(30, 1770))
            rad = int(rng.integers(6, 22))
            col = (int(rng.integers(30, 85)), int(rng.integers(55, 110)), int(rng.integers(30, 80)))
            cv2.circle(scene, (px, py), rad, col, 2)
            cv2.line(scene, (px - rad, py), (px + rad, py), col, 1)

        tw, th = 640, 360
        step_x = int(round(tw * 0.70))  # 448
        step_y = int(round(th * 0.70))  # 252
        tiles: list[dict] = []
        # Inject coherent sub-step + minor jagged XY jitter (rotation_deg=0) to verify Pass 1.5/2 + outer rect crop
        true_shifts_x = {c: c * 22 for c in range(4)}
        true_shifts_y = {r: r * -14 for r in range(4)}
        for r in range(4):
            for c in range(4):
                tx0 = 80 + c * step_x + true_shifts_x[c]
                ty0 = 120 + r * step_y + true_shifts_y[r]
                tile_img = scene[ty0 : ty0 + th, tx0 : tx0 + tw].copy()
                # Reported nominal coordinates omit the drift & add jagged outer notch on edge col 0/3
                jit_y = (18 if (r == 0 and c == 0) else 0)
                tiles.append(
                    {
                        "image": tile_img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(c * step_x),
                        "nom_px_y": float(r * step_y + jit_y),
                        "x_deg": float(c * 0.5),
                        "y_deg": float(r * 0.5),
                        "z_deg": -1905.0,
                        "sharpness": 12400.0,  # >9000 brightfield diatom reef sharpness MUST NOT be skipped!
                        "aoi_score": 58.0,
                        "clump_pct": 12.0,
                    }
                )

        canvas, meta = stitch_grid_tiles(
            tiles, tw, th, overlap_frac=0.30, refine_phase=True, unidirectional=True, objective="40x"
        )
        self.assertGreater(meta["aligned_tiles"], 4, f"Expected strong 40x NCC locks even with sharpness=12400: {meta}")
        # Rectangular auto-crop must eliminate jagged black corner notches even at rotation_deg=0.0!
        self.assertGreater(int(canvas[0, 0].sum()), 30, "Top-left corner should be cropped solid, not black stair-step")
        self.assertGreater(int(canvas[-1, -1].sum()), 30, "Bottom-right corner should be cropped solid, not black")
        self.assertEqual(len(meta["tiles"]), 16)

    def test_short_sharp_giant_flyby_recorder_cinema_and_ranker(self) -> None:
        from app.vision.quality_ranker import recalibrate_encounters_corpus
        from app.vision.recorder import EncounterCatalog, EncounterRecorder, is_sharp_giant_flyby
        from app.vision.stabilizer import cinema_polish_tripod_clip

        # 1. Classifier unit checks
        giant_ok = {"equiv_diam_um": 17.5, "focus_score": 1900.0, "speed_um_s": 28.0, "net_disp_um": 18.0}
        giant_blur = {"equiv_diam_um": 17.5, "focus_score": 600.0, "speed_um_s": 28.0, "net_disp_um": 18.0}
        tiny_fast = {"equiv_diam_um": 6.0, "focus_score": 2500.0, "speed_um_s": 40.0, "net_disp_um": 24.0}
        giant_static = {"equiv_diam_um": 17.5, "focus_score": 2500.0, "speed_um_s": 30.0, "is_static_bg": True}
        giant_jitter_static = {"equiv_diam_um": 20.0, "focus_score": 10795.0, "speed_um_s": 0.4, "net_disp_um": 1.2, "total_travel_um": 24.0}
        giant_flicker_zero_spd = {"equiv_diam_um": 20.0, "focus_score": 2174.0, "speed_um_s": 0.0, "net_disp_um": 12.5, "total_travel_um": 22.0}
        giant_fiber_jitter = {"equiv_diam_um": 39.7, "major_um": 58.0, "focus_score": 1489.5, "speed_um_s": 6.8, "net_disp_um": 11.8, "total_travel_um": 17.7, "area_pulsation_ratio": 47.4}
        giant_fiber_small_rel_disp = {"equiv_diam_um": 39.7, "major_um": 58.0, "focus_score": 1489.5, "speed_um_s": 6.8, "net_disp_um": 11.8, "total_travel_um": 17.7, "area_pulsation_ratio": 0.4}
        self.assertTrue(is_sharp_giant_flyby(giant_ok, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(giant_blur, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(tiny_fast, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(giant_static, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(giant_jitter_static, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(giant_flicker_zero_spd, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(giant_fiber_jitter, objective="40x"))
        self.assertFalse(is_sharp_giant_flyby(giant_fiber_small_rel_disp, objective="40x"))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cat = EncounterCatalog(data_dir=root)
            rec = EncounterRecorder(cat)
            bg = np.full((360, 640, 3), (205, 200, 208), dtype=np.uint8)
            for idx_b, (dx, dy) in enumerate(((60, 60), (560, 60), (80, 300), (550, 290))):
                cv2.circle(bg, (dx, dy), 5, (90, 95, 90), -1)

            # A. Sharp 0.65s giant flyby MUST be kept & tagged ["giant_flyby", "rare_specimen"]
            rec.start(frame_shape=(360, 640), fps=20.0, objective="40x", track_id=99, sharp_frame_thresh=600.0)
            for k in range(12):
                fr = bg.copy()
                cv2.circle(fr, (140 + k * 28, 180), 48, (35, 55, 38), -1)
                td = {
                    "focus_score": 1950.0,
                    "speed_um_s": 32.0,
                    "equiv_diam_um": 17.5,
                    "major_um": 19.0,
                    "net_disp_um": 18.0 + k * 1.5,
                    "total_travel_um": 18.0 + k * 1.5,
                    "misses": 0,
                }
                rec.write_frame(fr, td, {"X": -65.0, "Y": -242.0, "Z": -1904.0})
                time.sleep(0.052)
            res_keep = rec.stop(discard_if_poor=True, min_duration_s=3.2, min_peak_focus=1150.0, min_med_focus=750.0)
            self.assertIsNotNone(res_keep)
            self.assertFalse(res_keep.get("discarded"), msg=f"Sharp giant flyby wrongly discarded: {res_keep}")
            self.assertIn("giant_flyby", res_keep.get("behavior_tags", []))
            self.assertIn("rare_specimen", res_keep.get("behavior_tags", []))

            # B. Short 0.65s blurry giant MUST still be discarded
            rec.start(frame_shape=(360, 640), fps=20.0, objective="40x", track_id=100, sharp_frame_thresh=600.0)
            for k in range(12):
                td_b = {
                    "focus_score": 520.0,
                    "speed_um_s": 30.0,
                    "equiv_diam_um": 17.5,
                    "net_disp_um": 20.0,
                    "total_travel_um": 20.0,
                    "misses": 0,
                }
                rec.write_frame(bg, td_b, {"X": -65.0, "Y": -242.0, "Z": -1904.0})
                time.sleep(0.052)
            res_blur = rec.stop(discard_if_poor=True, min_duration_s=3.2, min_peak_focus=1150.0, min_med_focus=750.0)
            self.assertTrue(res_blur.get("discarded"), msg="Blurry short clip must remain discarded")

            # C. cinema_polish_tripod_clip with allow_short_giant_flyby=True preserves 0.70s crisp 110px oval swimmer
            avi_fast = root / "giant_fast.avi"
            vw = cv2.VideoWriter(str(avi_fast), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1280, 720))
            bf_bg = np.full((720, 1280, 3), (205, 200, 208), dtype=np.uint8)
            for k in range(14):
                fr_c = bf_bg.copy()
                cx_c = 180 + k * 66
                cv2.ellipse(fr_c, (cx_c, 360), (68, 46), 0, 0, 360, (32, 48, 35), -1)
                cv2.circle(fr_c, (cx_c - 15, 355), 14, (220, 225, 215), 2)
                cv2.circle(fr_c, (cx_c + 18, 365), 12, (220, 225, 215), 2)
                vw.write(fr_c)
            vw.release()
            out_fast = root / "giant_fast.webm"
            c_res = cinema_polish_tripod_clip(
                avi_fast, out_fast, out_size=(1280, 720), min_active_s=2.6, allow_short_giant_flyby=True
            )
            self.assertTrue(c_res.get("ok"), msg=f"Cinema short giant flyby rejected: {c_res}")
            self.assertTrue(c_res.get("giant_flyby"))

            # Static 0.70s giant blob must still be rejected by anti-static check
            avi_stat = root / "giant_static.avi"
            vw_s = cv2.VideoWriter(str(avi_stat), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1280, 720))
            fr_s = bf_bg.copy()
            cv2.ellipse(fr_s, (640, 360), (68, 46), 0, 0, 360, (32, 48, 35), -1)
            for _ in range(14):
                vw_s.write(fr_s)
            vw_s.release()
            c_stat = cinema_polish_tripod_clip(
                avi_stat, root / "giant_stat.webm", out_size=(1280, 720), min_active_s=2.6, allow_short_giant_flyby=True
            )
            self.assertFalse(c_stat.get("ok"), msg="Static 0.7s giant blob must be rejected")

        # D. quality_ranker honors giant_flyby short exemption ONLY when raw_craft_score >= 72 (no low-craft boost!)
        corpus = [
            {"id": "flyby_crisp", "taxon_label": "Holotrich Ciliate", "quality_score": 82.0, "raw_craft_score": 82.0, "duration_s": 0.75, "equiv_diam_um": 20.0, "avg_speed_um_s": 35.0, "started_at": "2026-12-19T10:00:00", "behavior_tags": ["giant_flyby", "1080p"]},
            {"id": "routine_short", "taxon_label": "Ciliate", "quality_score": 82.0, "raw_craft_score": 82.0, "duration_s": 0.75, "equiv_diam_um": 12.0, "avg_speed_um_s": 15.0, "started_at": "2026-12-19T10:05:00", "behavior_tags": ["1080p"]},
            {"id": "flyby_lowcraft", "taxon_label": "Holotrich Ciliate", "quality_score": 55.0, "raw_craft_score": 55.0, "duration_s": 0.75, "equiv_diam_um": 20.0, "avg_speed_um_s": 35.0, "started_at": "2026-12-19T10:10:00", "behavior_tags": ["giant_flyby"]},
            {"id": "long_ref", "taxon_label": "Ciliate", "quality_score": 82.0, "raw_craft_score": 82.0, "duration_s": 10.0, "equiv_diam_um": 12.0, "avg_speed_um_s": 15.0, "started_at": "2026-12-19T10:15:00", "behavior_tags": ["1080p"]},
        ]
        ranked = recalibrate_encounters_corpus(corpus, extract_missing_sigs=False)
        self.assertGreater(ranked["flyby_crisp"]["quality_score"], ranked["routine_short"]["quality_score"])
        self.assertLess(ranked["flyby_lowcraft"]["quality_score"], ranked["routine_short"]["quality_score"])

    def test_40x_orthogonalize_rejects_anisotropic_backlash_and_accepts_isotropic(self) -> None:
        from app.vision.stitcher import orthogonalize_xy_calibration

        # Stalled/severely distorted axis (490 px/deg vs 1043 px/deg => 2.13x) MUST be rejected at max_iso_ratio=1.75
        vx_bad = np.array([-985.0, 345.0], dtype=np.float64)
        vy_bad = np.array([-162.0, -462.0], dtype=np.float64)
        self.assertIsNone(orthogonalize_xy_calibration(vx_bad, vy_bad, max_skew_deg=6.0, max_iso_ratio=1.75))

        # True measured 40x stage kinematics (~1043 vs 725 px/deg => 1.44x) MUST be accepted and projected to 0.0 deg skew
        ang = math.radians(-17.5)
        vx_ok = 1043.0 * np.array([math.cos(ang), -math.sin(ang)], dtype=np.float64)
        vy_ok = 725.0 * np.array([-math.sin(ang), -math.cos(ang)], dtype=np.float64)
        res = orthogonalize_xy_calibration(vx_ok, vy_ok, max_skew_deg=6.0, max_iso_ratio=1.75)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["iso_ratio"], 1.439, delta=0.05)
        self.assertLess(res["skew_deg"], 0.1)

    def test_40x_stitch_recovers_large_95px_offsets_and_reports_ncc_telemetry(self) -> None:
        from app.vision.stitcher import stitch_grid_tiles

        # Build a rich brightfield 1280x720 3x4 (12-tile) mosaic where real tile offsets exceed old 64px / 74px caps
        rng = np.random.default_rng(19)
        scene = np.full((2600, 4800, 3), (210, 204, 215), dtype=np.uint8)
        for _ in range(900):
            px = int(rng.integers(40, 4760))
            py = int(rng.integers(40, 2560))
            rad = int(rng.integers(10, 34))
            col = (int(rng.integers(25, 80)), int(rng.integers(45, 105)), int(rng.integers(30, 80)))
            cv2.circle(scene, (px, py), rad, col, 2)
            cv2.line(scene, (px - rad, py - rad // 2), (px + rad, py + rad // 2), col, 1)

        tw, th = 1280, 720
        step_x = int(round(tw * 0.70))  # 896
        step_y = int(round(th * 0.70))  # 504
        tiles: list[dict] = []
        # Inject coherent rigid rotation + scale error (+82px/row Y beyond old 64px cap) plus +/-14px XL430 jitter
        for r in range(3):
            for c in range(4):
                jit_x = 12 if ((r + c) % 2 == 1) else -10
                jit_y = -14 if (r == 1 and c in (1, 2)) else 8
                true_x = 240 + c * (step_x + 45) - r * 35 + jit_x
                true_y = 140 + r * (step_y + 82) + c * 55 + jit_y
                tile_img = scene[true_y : true_y + th, true_x : true_x + tw].copy()
                tiles.append(
                    {
                        "image": tile_img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(c * step_x),
                        "nom_px_y": float(r * step_y),
                        "x_deg": float(c * 0.8),
                        "y_deg": float(r * 0.6),
                        "z_deg": -1695.0,
                        "sharpness": 3200.0,
                        "aoi_score": 65.0,
                        "clump_pct": 10.0,
                    }
                )

        canvas, meta = stitch_grid_tiles(
            tiles, tw, th, overlap_frac=0.30, refine_phase=True, unidirectional=True, objective="40x"
        )
        self.assertGreaterEqual(meta["aligned_tiles"], 8, msg=f"Expected >=8 aligned tiles with widened caps: {meta}")
        self.assertGreaterEqual(meta["ncc_pairs_tested"], 10)
        self.assertGreaterEqual(meta["ncc_median_peak"], 0.45)
        zero_black_frac = float(np.mean(canvas.sum(axis=2) == 0))
        self.assertEqual(zero_black_frac, 0.0, msg=f"Expected 0 unfilled black pixels after solid crop, got {zero_black_frac}")
        for cy_c, cx_c in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
            self.assertGreater(int(canvas[cy_c, cx_c].sum()), 100, msg=f"Corner ({cy_c},{cx_c}) is not solid!")

    def test_40x_xy_calibration_fresh_readback_with_tick_quantization_and_creep_lag(self) -> None:
        from unittest.mock import patch
        from app.vision.recorder import EncounterCatalog

        rng = np.random.default_rng(77)
        scene = np.full((4000, 5000, 3), (208, 204, 214), dtype=np.uint8)
        for _ in range(1800):
            px = int(rng.integers(30, 4970))
            py = int(rng.integers(30, 3970))
            rad = int(rng.integers(8, 26))
            col = (int(rng.integers(25, 75)), int(rng.integers(45, 95)), int(rng.integers(30, 75)))
            cv2.circle(scene, (px, py), rad, col, 2)
            cv2.line(scene, (px - rad, py), (px + rad, py), col, 1)

        tick_deg = 360.0 / 4096.0  # 0.08789 deg XL430 encoder quantum
        vx_true = np.array([-728.0, 256.0], dtype=np.float64)   # |vx| = 771.7 px/deg
        vy_true = np.array([-266.7, -758.5], dtype=np.float64)  # |vy| = 804.0 px/deg (iso = 1.042, skew = 0.0)

        class _QuantizedLagStage:
            def __init__(self) -> None:
                self.sim_t = 10.0
                self.cur = {"X": -64.0, "Y": -243.0, "Z": -1695.0}
                self.start = dict(self.cur)
                self.tgt = dict(self.cur)
                self.move_t0 = {"X": 0.0, "Y": 0.0, "Z": 0.0}
                self.duration = {"X": 0.35, "Y": 0.35, "Z": 0.35}
                self.is_glide = {"X": False, "Y": False, "Z": False}
                self.glide_called = False
                self.restored_called = False
                self.saved_cal = None

            def advance(self, dt: float) -> None:
                self.sim_t += float(dt)
                for ax in ("X", "Y"):
                    elapsed = self.sim_t - self.move_t0[ax]
                    if self.is_glide[ax]:
                        frac = min(1.0, max(0.0, elapsed / max(0.25, self.duration[ax])))
                        self.cur[ax] = round((self.start[ax] + frac * (self.tgt[ax] - self.start[ax])) / tick_deg) * tick_deg
                    else:
                        if elapsed >= 0.72:
                            self.cur[ax] = self.tgt[ax]
                        elif elapsed >= 0.40:
                            frac = (elapsed - 0.40) / 0.32
                            self.cur[ax] = round((self.start[ax] + frac * (self.tgt[ax] - self.start[ax])) / tick_deg) * tick_deg
                        else:
                            self.cur[ax] = round((self.start[ax] + 0.35 * (self.tgt[ax] - self.start[ax])) / tick_deg) * tick_deg

            def move_abs(self, axis: str, target_deg: float) -> None:
                self.start[axis] = self.cur[axis]
                self.tgt[axis] = round(float(target_deg) / tick_deg) * tick_deg
                self.move_t0[axis] = self.sim_t
                self.duration[axis] = 0.72
                self.is_glide[axis] = False

            def start_synchronized_glide(self, targets_deg: dict, velocities: dict, accel: int = 12) -> dict:
                self.glide_called = True
                out = {}
                for ax, tgt in targets_deg.items():
                    self.start[ax] = self.cur[ax]
                    q_tgt = round(float(tgt) / tick_deg) * tick_deg
                    self.tgt[ax] = q_tgt
                    self.move_t0[ax] = self.sim_t
                    # Real XL430 vel=1 is 1.374 deg/s and stays below Moving_Threshold (ADDR_MOVING=0)
                    self.duration[ax] = max(0.4, abs(q_tgt - self.cur[ax]) / 1.374)
                    self.is_glide[ax] = True
                    out[ax] = round(q_tgt, 3)
                return out

            def restore_axis_profiles(self, axes) -> None:
                self.restored_called = True
                for ax in axes:
                    if ax in self.is_glide:
                        self.is_glide[ax] = False

            def get_positions_snapshot(self) -> dict:
                # Deliberately return stale prior position right after move to prove _fresh_pos(get_status) is used!
                return dict(self.start)

            def get_motion_flags(self) -> dict:
                # Simulate ADDR_MOVING=0 during slow vel=1 continuous glide!
                return {
                    ax: (False if self.is_glide[ax] else ((self.sim_t - self.move_t0[ax]) < 0.35))
                    for ax in ("X", "Y", "Z")
                }

            def get_status(self) -> dict:
                return {
                    "connected": True,
                    "axes": [
                        {"name": ax, "online": True, "position_deg": round(self.cur[ax], 3)}
                        for ax in ("X", "Y", "Z")
                    ],
                    "calibration": self.get_calibration(),
                }

            def get_calibration(self) -> dict:
                return {"active_objective": "40x", "objectives": {"40x": {"um_per_px": 0.16}}}

            def update_calibration(self, **kwargs) -> dict:
                self.saved_cal = kwargs
                return kwargs

        stage = _QuantizedLagStage()

        class _SceneCam:
            def __init__(self) -> None:
                self._seq = 1

            def set_overlay_renderer(self, _fn) -> None:
                pass

            def get_status(self) -> dict:
                return {"streaming": True}

            def _frame(self) -> np.ndarray:
                dx = stage.cur["X"] - (-64.0)
                dy = stage.cur["Y"] - (-243.0)
                shift = dx * vx_true + dy * vy_true
                ox = int(round(2500.0 + float(shift[0])))
                oy = int(round(2200.0 + float(shift[1])))
                img = scene[oy : oy + 720, ox : ox + 1280].copy()
                # Fixed static sensor dust specks & vignette that stay motionless on every frame
                for dx_s, dy_s in ((520, 310), (690, 410), (610, 260), (760, 380)):
                    cv2.circle(img, (dx_s, dy_s), 5, (30, 30, 30), -1)
                return img

            def get_latest_bgr(self):
                self._seq += 1
                return self._seq, stage.sim_t, self._frame()

            def wait_for_bgr_frame(self, last_seq: int, timeout_s: float = 1.0):
                if any(stage.is_glide.values()):
                    stage.advance(0.0694)  # 14.4 FPS camera cadence (~75 px/frame)
                self._seq = max(self._seq + 1, last_seq + 1)
                return self._seq, stage.sim_t, self._frame()

        with tempfile.TemporaryDirectory() as tmp:
            cat = EncounterCatalog(data_dir=Path(tmp))
            auto = AutonomyController(camera=_SceneCam(), stage=stage, relay=MagicMock(), catalog=cat)
            with (
                patch("app.vision.autonomy.time.sleep", side_effect=stage.advance),
                patch("app.vision.autonomy.time.monotonic", side_effect=lambda: stage.sim_t),
            ):
                res = auto.run_xy_calibration(4.0)

        self.assertTrue(stage.glide_called)
        self.assertTrue(stage.restored_called)
        self.assertIsNotNone(stage.saved_cal)
        self.assertLessEqual(res["iso_ratio"], 1.10)
        self.assertLessEqual(res["raw_skew_deg"], 1.5)
        self.assertGreaterEqual(res["actual_steps_deg"]["X"], 0.85)
        self.assertGreaterEqual(res["actual_steps_deg"]["Y"], 0.85)
        self.assertAlmostEqual(res["vx_px_per_deg"], 771.7, delta=30.0)
        self.assertAlmostEqual(res["vy_px_per_deg"], 804.0, delta=30.0)

    def test_stitch_grid_tiles_40x_cancels_6px_static_dust_and_locks_140px_jitter(self) -> None:
        from app.vision.stitcher import stitch_grid_tiles

        # Low-contrast brightfield 40x biological scene (~0.5 highpass std at ds=0.5, matching 150829)
        rng = np.random.default_rng(101)
        scene = np.full((3400, 5600, 3), (206, 204, 212), dtype=np.uint8)
        for _ in range(1400):
            px = int(rng.integers(40, 5560))
            py = int(rng.integers(40, 3360))
            rad = int(rng.integers(8, 28))
            col = (int(rng.integers(184, 198)), int(rng.integers(188, 200)), int(rng.integers(190, 204)))
            cv2.circle(scene, (px, py), rad, col, 2)
            cv2.circle(scene, (px + 2, py), max(2, rad // 3), (182, 185, 192), -1)

        tw, th = 1280, 720
        step_x = int(round(tw * 0.70))  # 896
        step_y = int(round(th * 0.70))  # 504
        tiles: list[dict] = []
        for r in range(4):
            for c in range(4):
                # True tile starts shifted up to +/-120 px from nominal encoder report
                jit_x = 120 if (c % 2 == 1) else (-95 if (r % 2 == 1) else 0)
                jit_y = -85 if (r == 2) else (70 if (c == 3) else 0)
                true_x = 260 + c * step_x + jit_x
                true_y = 180 + r * step_y + jit_y
                tile_img = scene[true_y : true_y + th, true_x : true_x + tw].copy()
                # Stamp an identical crisp 6-px static camera dust ring at (180, 120) inside overlap + interior on EVERY tile!
                cv2.circle(tile_img, (180, 120), 6, (40, 42, 48), 2)
                cv2.circle(tile_img, (180, 120), 3, (125, 128, 134), -1)
                cv2.circle(tile_img, (1080, 560), 6, (45, 48, 52), 2)
                tiles.append(
                    {
                        "image": tile_img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(c * step_x),
                        "nom_px_y": float(r * step_y),
                        "x_deg": float(c * 0.9),
                        "y_deg": float(r * 0.7),
                        "z_deg": -1695.0,
                        "sharpness": 650.0,
                        "aoi_score": 42.0,
                        "clump_pct": 6.0,
                    }
                )

        canvas, meta = stitch_grid_tiles(
            tiles, tw, th, overlap_frac=0.30, refine_phase=True, unidirectional=True, objective="40x"
        )
        self.assertGreaterEqual(meta["aligned_tiles"], 8, msg=f"Expected >=8 aligned tiles with 6px dust + 120px jitter: {meta}")
        self.assertGreaterEqual(meta["ncc_median_peak"], 0.35, msg=f"Expected crisp biological NCC peak after dust subtraction: {meta}")
        self.assertGreater(canvas.shape[0], 1200)

    def test_stitch_grid_tiles_greedy_border_peel_zero_black_on_jagged_corners(self) -> None:
        from app.vision.stitcher import stitch_grid_tiles

        rng = np.random.default_rng(202)
        scene = np.full((3200, 5800, 3), (208, 204, 212), dtype=np.uint8)
        for _ in range(900):
            px = int(rng.integers(30, 5770))
            py = int(rng.integers(30, 3170))
            rad = int(rng.integers(6, 20))
            cv2.circle(scene, (px, py), rad, (95, 110, 100), 2)

        tw, th = 1280, 720
        step_x = int(round(tw * 0.70))  # 896
        step_y = int(round(th * 0.70))  # 504
        tiles: list[dict] = []
        # Reproduce 150829's jagged outer overhangs: +200px corner on (0,4), -90px on (3,0), and top/bottom +/-60px stairsteps!
        for r in range(4):
            for c in range(5):
                off_x = 0
                off_y = 0
                if r == 0 and c == 4:
                    off_x = 200
                    off_y = -60
                elif r == 3 and c == 0:
                    off_x = -90
                    off_y = 55
                elif r == 0 and c == 1:
                    off_y = 50
                elif r == 3 and c == 3:
                    off_y = 60
                elif c == 0 and r == 1:
                    off_x = -55
                px = 200 + c * step_x + off_x
                py = 140 + r * step_y + off_y
                tile_img = scene[py : py + th, px : px + tw].copy()
                tiles.append(
                    {
                        "image": tile_img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(px - 200),
                        "nom_px_y": float(py - 140),
                        "x_deg": float(c * 0.9),
                        "y_deg": float(r * 0.7),
                        "z_deg": -1695.0,
                        "sharpness": 500.0,
                        "aoi_score": 40.0,
                        "clump_pct": 5.0,
                    }
                )

        canvas, meta = stitch_grid_tiles(
            tiles, tw, th, overlap_frac=0.30, refine_phase=False, unidirectional=True, objective="40x"
        )
        uncropped_w = 4 * step_x + 200 + 90 + tw
        uncropped_h = 3 * step_y + 60 + 60 + th
        zero_black_cnt = int((canvas.sum(axis=2) <= 6).sum())
        self.assertEqual(zero_black_cnt, 0, msg=f"Expected 0.000000 black border pixels, got {zero_black_cnt}")
        self.assertGreaterEqual(meta["width_px"], int(uncropped_w * 0.70))
        self.assertGreaterEqual(meta["height_px"], int(uncropped_h * 0.70))

    def test_40x_rotated_motor_rail_grid_bandpass_derotate_and_order(self) -> None:
        from app.vision.stitcher import order_grid_plan_ascending_z, stitch_grid_tiles

        # 1. Verify order_grid_plan_ascending_z on an X-column / Y-row 40x pure motor-rail grid
        plane = (-0.50, 0.62, -1600.0)
        plan = []
        for r in range(4):
            ty = -244.0 + r * 0.701
            for c in range(5):
                tx = -66.0 + c * 0.834
                plan.append((r, c, tx, ty))
        ordered, row_x_sign, col_y_sign = order_grid_plan_ascending_z(plan, plane)
        self.assertEqual(len(ordered), 20)
        # Since dZ/dX = -0.50, columns climb in reverse (-0.834 X step) -> row_x_sign MUST be -1; rows climb in Y -> col_y_sign = +1!
        self.assertEqual(row_x_sign, -1)
        self.assertEqual(col_y_sign, 1)

        # 2. Simulate real -17.7 deg rotated 5x4 motor-rail 40x scan with +/-85 px tick jitter & 6-px static dust ring
        mat_tile = np.array([[0.000931, -0.000298], [0.000445, 0.001391]], dtype=np.float64)
        px_per_deg = np.linalg.inv(mat_tile)
        rng = np.random.default_rng(303)
        scene = np.full((3600, 6200, 3), (206, 204, 212), dtype=np.uint8)
        for _ in range(1800):
            px = int(rng.integers(50, 6150))
            py = int(rng.integers(50, 3550))
            rad = int(rng.integers(10, 34))
            col = (int(rng.integers(178, 196)), int(rng.integers(182, 198)), int(rng.integers(186, 202)))
            cv2.circle(scene, (px, py), rad, col, 3)
            cv2.circle(scene, (px + 4, py - 3), max(4, rad // 2), (176, 180, 188), -1)
        # Realistic shallow brightfield softness on wide structures (20-80 px)
        scene = cv2.GaussianBlur(scene, (5, 5), 1.3)

        tw, th = 1280, 720
        tiles: list[dict] = []
        base_ox, base_oy = 950.0, 1500.0
        for r in range(4):
            for c in range(5):
                x_deg = c * 0.834
                y_deg = r * 0.701
                nom_xy = px_per_deg @ np.array([x_deg, y_deg], dtype=np.float64)
                jit_x = int(rng.integers(-85, 86)) if (r, c) != (0, 0) else 0
                jit_y = int(rng.integers(-75, 76)) if (r, c) != (0, 0) else 0
                true_x = int(round(base_ox + float(nom_xy[0]) + jit_x))
                true_y = int(round(base_oy + float(nom_xy[1]) + jit_y))
                tile_img = scene[true_y : true_y + th, true_x : true_x + tw].copy()
                # Fixed 6-px camera sensor dust ring at identical pixel coords on EVERY tile
                cv2.circle(tile_img, (210, 150), 6, (38, 40, 46), 2)
                cv2.circle(tile_img, (210, 150), 3, (122, 124, 130), -1)
                cv2.circle(tile_img, (980, 520), 6, (42, 44, 50), 2)
                tiles.append(
                    {
                        "image": tile_img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(nom_xy[0]),
                        "nom_px_y": float(nom_xy[1]),
                        "x_deg": float(-66.0 + x_deg),
                        "y_deg": float(-244.0 + y_deg),
                        "z_deg": -1695.0,
                        "sharpness": 850.0,
                        "aoi_score": 45.0,
                        "clump_pct": 6.5,
                    }
                )

        canvas, meta = stitch_grid_tiles(
            tiles, tw, th, overlap_frac=0.30, refine_phase=True, unidirectional=True, objective="40x"
        )
        self.assertGreaterEqual(abs(meta["rotation_deg"]), 14.0, msg=f"Expected ~17.7 deg de-rotation: {meta}")
        self.assertGreaterEqual(meta["aligned_tiles"], 12, msg=f"Expected >=12 aligned tiles on rotated bandpass 40x: {meta}")
        self.assertGreaterEqual(meta["ncc_median_peak"], 0.50, msg=f"Expected >=0.50 NCC median peak on bandpass 40x: {meta}")
        zero_black_cnt = int((canvas.sum(axis=2) <= 6).sum())
        self.assertEqual(zero_black_cnt, 0, msg=f"Expected 0 black border pixels after rotated crop, got {zero_black_cnt}")

    def test_cinema_polish_40x_brightfield_translucent_swimmer_preserved(self) -> None:
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            avi_bf = root / "bf_translucent.avi"
            out_webm = root / "bf_translucent.webm"
            vw = cv2.VideoWriter(str(avi_bf), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            bg = np.full((1080, 1920, 3), 208, dtype=np.uint8)
            for k in range(80):
                fr = bg.copy()
                cx = 420 + k * 5
                cy = 540
                cv2.ellipse(fr, (cx, cy), (44, 28), 0, 0, 360, (188, 188, 188), -1)
                cv2.circle(fr, (cx - 12, cy), 10, (186, 186, 186), 2)
                cv2.circle(fr, (cx + 12, cy), 8, (190, 190, 190), 2)
                vw.write(fr)
            vw.release()
            res = cinema_polish_tripod_clip(
                avi_bf, out_webm, out_size=(1920, 1080), min_active_s=2.4
            )
            self.assertTrue(res.get("ok"), msg=f"Translucent 40x brightfield ciliate (~20 gray relief) must pass: {res}")

    def test_cinema_polish_40x_brightfield_rejects_short_static_filament_z_creep(self) -> None:
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            avi_creep = root / "bf_static_z_creep.avi"
            out_webm = root / "bf_static_z_creep.webm"
            vw = cv2.VideoWriter(str(avi_creep), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            base = np.full((1080, 1920, 3), 206, dtype=np.uint8)
            cv2.line(base, (480, 340), (920, 620), (85, 80, 92), 18)
            cv2.circle(base, (610, 540), 42, (95, 90, 98), -1)
            cv2.circle(base, (610, 540), 26, (150, 148, 152), 4)
            # 1.4s (28 frames) of subtle focus creep (Gaussian blur oscillation -> bright edges shimmer slightly)
            for k in range(28):
                sigma = 0.6 + 2.8 * (k / 27.0)
                fr = cv2.GaussianBlur(base, (0, 0), sigmaX=sigma, sigmaY=sigma)
                vw.write(fr)
            vw.release()
            res = cinema_polish_tripod_clip(
                avi_creep, out_webm, out_size=(1920, 1080), min_active_s=2.4
            )
            self.assertFalse(
                res.get("ok"),
                msg=f"Short brightfield static filament undergoing Z-focus creep must be rejected: {res}",
            )

    def test_cinema_polish_40x_brightfield_lingering_grazer_not_self_erased(self) -> None:
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            avi_linger = root / "bf_lingering_grazer.avi"
            out_webm = root / "bf_lingering_grazer.webm"
            vw = cv2.VideoWriter(str(avi_linger), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            bg = np.full((1080, 1920, 3), 208, dtype=np.uint8)
            # Stationary filament away from the open water path
            cv2.line(bg, (180, 220), (540, 260), (96, 94, 100), 10)
            # 8.0s (160 frames): first ~25% (40f) grazer lingers near (640, 560), then glides 560px smoothly
            for k in range(160):
                fr = bg.copy()
                if k < 40:
                    cx = 640 + int(6 * np.sin(k * 0.25))
                    cy = 560 + int(5 * np.cos(k * 0.25))
                else:
                    cx = 640 + int(round((k - 40) * 4.8))
                    cy = 560 + int(round(18 * np.sin((k - 40) * 0.06)))
                cv2.ellipse(fr, (cx, cy), (42, 26), 0, 0, 360, (185, 186, 188), -1)
                cv2.circle(fr, (cx - 10, cy), 9, (176, 178, 180), 2)
                cv2.circle(fr, (cx + 12, cy), 8, (180, 182, 184), 2)
                vw.write(fr)
            vw.release()
            res = cinema_polish_tripod_clip(
                avi_linger, out_webm, out_size=(1920, 1080), min_active_s=2.4
            )
            self.assertTrue(
                res.get("ok"),
                msg=f"8s brightfield grazer lingering 25% in smooth water must not self-erase: {res}",
            )
            self.assertGreaterEqual(
                float(res.get("trimmed_duration_s", 0.0)),
                4.5,
                msg=f"Expected >=4.5s preserved arc: {res}",
            )


if __name__ == "__main__":
    unittest.main()
