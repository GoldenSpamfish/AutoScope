"""Unit tests for stage-motion-invariant MicrobeTracker, ZFocusChaser, and EncounterRecorder."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from app.vision.autonomy import ZFocusChaser, compute_signed_defocus_cue, extract_focus_peaks
from app.vision.recorder import EncounterCatalog, EncounterRecorder
from app.vision.tracker import MicrobeTracker, draw_tracking_overlay


class TestVisionPipeline(unittest.TestCase):
    def test_stage_motion_compensated_microbe_tracking(self) -> None:
        """Simulate a swimming ciliate over textured brightfield debris while stage pans."""
        rng = np.random.default_rng(42)
        h, w = 480, 640
        # Build a textured static brightfield background (diatoms/debris)
        bg = np.full((h, w, 3), 215, dtype=np.uint8)
        for _ in range(90):
            rx = int(rng.integers(20, w - 20))
            ry = int(rng.integers(20, h - 20))
            rr = int(rng.integers(2, 6))
            cv2.circle(bg, (rx, ry), rr, (165, 170, 165), -1)

        tracker = MicrobeTracker(proc_width=640, min_area_px_full=80.0, diff_threshold=14)
        mx, my = 180.0, 220.0
        tracks = []
        t = 0.0

        for step in range(12):
            # Shift background by +3 px/frame after step 5 to simulate stage panning
            shift_x = 3 * max(0, step - 5)
            M = np.array([[1.0, 0.0, float(shift_x)], [0.0, 1.0, 0.0]], dtype=np.float32)
            frame = cv2.warpAffine(bg, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

            # Swimming ciliate moving at (+14 px/step, +6 px/step)
            mx += 14.0
            my += 6.0
            cv2.ellipse(frame, (int(mx), int(my)), (18, 9), 22, 0, 360, (55, 60, 50), -1)
            cv2.ellipse(frame, (int(mx), int(my)), (18, 9), 22, 0, 360, (25, 25, 25), 1)

            tracks, metrics = tracker.process(frame, t)
            t += 0.05

        self.assertGreaterEqual(len(tracks), 1, "Expected tracker to lock onto swimming microbe")
        best = tracks[0]
        self.assertLess(abs(best.cx - mx), 35.0)
        self.assertLess(abs(best.cy - my), 35.0)
        self.assertGreater(best.focus_score, 10.0)
        self.assertGreater(best.speed_px_s, 40.0)

        # Verify overlay renders cleanly without mutating original frame shape
        ov = draw_tracking_overlay(frame, tracks, best.track_id, "track_dry_run", "CHASE", "▲", True, 0.65)
        self.assertEqual(ov.shape, frame.shape)

    def test_z_focus_chaser_flips_on_defocus_and_tracks(self) -> None:
        # Focus drops for 3 debounced frames -> triggers probe in +direction
        chaser = ZFocusChaser(probe_deg_10x=2.0, drop_ratio=0.85, min_probe_interval_s=0.0)
        # Establish sharp peak (above target_sharp=350)
        self.assertEqual(chaser.step(400.0, "10x", 0.05, target_sharp=350.0), 0.0)
        chaser.step(300.0, "10x", 0.05, target_sharp=350.0)
        chaser.step(300.0, "10x", 0.05, target_sharp=350.0)
        cmd1 = chaser.step(300.0, "10x", 0.05, target_sharp=350.0)
        self.assertGreater(cmd1, 0.0)
        # Suppose focus got WORSE after +probe -> must reverse to negative direction!
        cmd2 = chaser.step(240.0, "10x", 0.05, target_sharp=350.0)
        self.assertLess(cmd2, 0.0)

    def test_encounter_recorder_and_sqlite_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat = EncounterCatalog(data_dir=Path(tmp))
            rec = EncounterRecorder(cat)
            frame = np.full((240, 320, 3), 200, dtype=np.uint8)
            cv2.circle(frame, (160, 120), 14, (40, 50, 40), -1)

            ok, jpg = cv2.imencode(".jpg", frame)
            self.assertTrue(ok)
            enc_id = rec.start(
                frame_shape=(240, 320),
                fps=15.0,
                objective="10x",
                track_id=7,
                preroll_jpegs=[(0.0, jpg.tobytes())],
            )
            for i in range(5):
                rec.write_frame(
                    frame,
                    {"track_id": 7, "bbox": [140, 100, 40, 40], "focus_score": 150.0 + i * 20, "speed_um_s": 65.0, "equiv_diam_um": 42.0},
                    {"X": 1.0, "Y": 2.0, "Z": 0.5},
                )
            done = rec.stop()
            self.assertIsNotNone(done)
            self.assertEqual(done["id"], enc_id)
            self.assertGreaterEqual(done["frame_count"], 6)
            self.assertTrue(Path(done["video_path"]).exists())
            self.assertTrue(Path(done["best_frame_path"]).exists())
            self.assertTrue(Path(done["best_crop_path"]).exists())
            self.assertTrue(Path(done["telemetry_path"]).exists())

            # Verify agent annotation persists in SQLite
            updated = cat.annotate_encounter(
                enc_id,
                taxon_label="Paramecium caudatum",
                taxon_confidence=0.91,
                behavior_tags=["swimming", "ciliary_feeding"],
                agent_notes="Fast helical swimmer at mid-channel depth.",
            )
            self.assertEqual(updated["taxon_label"], "Paramecium caudatum")
            self.assertEqual(updated["behavior_tags"], ["swimming", "ciliary_feeding"])

    def test_extract_focus_peaks_multi_plane(self) -> None:
        """Verify Quick Focus peak extraction separates bottom glass, specimen, and top glass planes."""
        zs = np.linspace(-700.0, 700.0, 180)
        # Simulate 3 distinct focal planes: bottom glass (-520), specimen (-80), top glass (+410)
        sharp = (
            18.0
            + 420.0 * np.exp(-0.5 * ((zs - (-520.0)) / 24.0) ** 2)
            + 260.0 * np.exp(-0.5 * ((zs - (-80.0)) / 28.0) ** 2)
            + 340.0 * np.exp(-0.5 * ((zs - 410.0) / 22.0) ** 2)
        )
        samples = [(float(z), float(s)) for z, s in zip(zs, sharp)]
        peaks = extract_focus_peaks(samples, min_sep_deg=65.0, max_peaks=6)
        self.assertEqual(len(peaks), 3)
        # Ordered sharpest-first: bottom glass (-520) -> top glass (+410) -> specimen (-80)
        self.assertAlmostEqual(peaks[0]["z_deg"], -520.0, delta=20.0)
        self.assertAlmostEqual(peaks[1]["z_deg"], 410.0, delta=20.0)
        self.assertAlmostEqual(peaks[2]["z_deg"], -80.0, delta=20.0)

        # Subtle droplet peak (sharp=130) must still be detected alongside huge condenser diffuser peak (sharp=1200)
        sharp_with_diffuser = (
            95.0
            + 1105.0 * np.exp(-0.5 * ((zs - (-215.0)) / 24.0) ** 2)
            + 45.0 * np.exp(-0.5 * ((zs - 320.0) / 22.0) ** 2)
        )
        peaks2 = extract_focus_peaks([(float(z), float(s)) for z, s in zip(zs, sharp_with_diffuser)], min_sep_deg=65.0)
        self.assertGreaterEqual(len(peaks2), 2)
        self.assertTrue(any(abs(p["z_deg"] - 320.0) <= 25.0 for p in peaks2))

    def test_z_focus_suppression_and_signed_defocus_cue(self) -> None:
        """Verify Z-focus/zoom blur produces zero false microbe tracks, and chromatic R-B cue flips sign."""
        h, w = 240, 320
        sharp_bg = np.full((h, w, 3), 210, dtype=np.uint8)
        cv2.circle(sharp_bg, (100, 110), 12, (60, 60, 60), -1)
        cv2.circle(sharp_bg, (220, 140), 10, (50, 50, 50), -1)

        tracker = MicrobeTracker()
        tracker.process(sharp_bg, 0.0)
        # Simulate Z focus blur burst -> must be suppressed with 0 tracks!
        blurred = cv2.GaussianBlur(sharp_bg, (15, 15), 4.0)
        tracks, metrics = tracker.process(blurred, 0.1, z_moving=True)
        self.assertEqual(len(tracks), 0)
        self.assertEqual(metrics["suppressed"], "FOCUS/ZOOM")

        # Verify signed chromatic defocus cue flips sign when Red is sharper vs Blue is sharper
        red_sharp = np.full((120, 120, 3), 180, dtype=np.uint8)
        cv2.circle(red_sharp, (60, 60), 18, (180, 180, 40), -1)  # crisp R edge, flat B
        blue_sharp = np.full((120, 120, 3), 180, dtype=np.uint8)
        cv2.circle(blue_sharp, (60, 60), 18, (40, 180, 180), -1)  # crisp B edge, flat R
        self.assertGreater(compute_signed_defocus_cue(red_sharp), 0.3)
        self.assertLess(compute_signed_defocus_cue(blue_sharp), -0.3)

    def test_subtle_blurry_swimmer_matched_filter(self) -> None:
        """Verify signed 13x13 matched filter catches a faint -4 gray-level blurry swimmer on noisy brightfield."""
        rng = np.random.default_rng(7)
        h, w = 360, 640
        tracker = MicrobeTracker()
        tracks = []
        for step in range(8):
            noise = rng.normal(0.0, 1.4, size=(h, w)).astype(np.float32)
            base = np.clip(160.0 + noise, 0, 255).astype(np.float32)
            if step >= 2:
                blob = np.zeros((h, w), dtype=np.float32)
                cv2.circle(blob, (200 + step * 18, 180), 12, -4.5, -1)
                base += cv2.GaussianBlur(blob, (15, 15), 0)
            gray = np.clip(base, 0, 255).astype(np.uint8)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            tracks, _m = tracker.process(frame, step * 0.05)
        self.assertGreaterEqual(len(tracks), 1, "Expected matched filter to catch subtle blurry swimmer")

    def test_roi_focus_scorer_dense_debris_vs_frosted_backpane(self) -> None:
        """Verify ROI focus scorer peaks cleanly on dense debris (>50% of box) while rejecting uniform frosted back-pane."""
        from app.vision.autonomy import AutonomyController

        class _Dummy:
            pass

        rng = np.random.default_rng(123)
        h, w = 720, 1280
        # 1. Clean brightfield with a dense organic debris clump filling >70% of a 320x260 ROI box
        sharp_frame = np.full((h, w, 3), 175, dtype=np.uint8)
        roi_box = (820, 60, 320, 260)
        rx, ry, rw, rh = roi_box
        for _ in range(180):
            cx = int(rng.integers(rx + 15, rx + rw - 15))
            cy = int(rng.integers(ry + 15, ry + rh - 15))
            rad = int(rng.integers(6, 22))
            col = int(rng.integers(35, 110))
            cv2.circle(sharp_frame, (cx, cy), rad, (col, col + 5, col + 12), -1)
        blur_frame = cv2.GaussianBlur(sharp_frame, (31, 31), 8.0)

        sc_sharp = AutonomyController._score_frame_or_subject(_Dummy(), sharp_frame, roi_box)
        sc_blur = AutonomyController._score_frame_or_subject(_Dummy(), blur_frame, roi_box)
        self.assertGreater(sc_sharp, 500.0, "Dense sharp debris inside ROI must NEVER be zeroed out")
        self.assertGreater(sc_sharp, sc_blur * 3.0, "Sharp dense debris must score much higher than defocused debris")

        # 2. Uniform frosted back-pane (high uniform texture across entire frame) must still score 0.0
        frosted = np.clip(140.0 + rng.normal(0.0, 28.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
        sc_frosted = AutonomyController._score_frame_or_subject(_Dummy(), frosted, roi_box)
        self.assertEqual(sc_frosted, 0.0, "Uniform frosted back-pane must be rejected even inside ROI mode")

    def test_recorder_quality_gate_webm_star_prune_and_delete(self) -> None:
        """Verify blurry/short clips auto-discard, sharp clips save as browser-native WebM, and star/prune work."""
        with tempfile.TemporaryDirectory() as tmp:
            cat = EncounterCatalog(data_dir=Path(tmp))
            rec = EncounterRecorder(cat)
            frame = np.full((240, 320, 3), 185, dtype=np.uint8)
            cv2.circle(frame, (160, 120), 14, (45, 55, 50), -1)

            # 1. Blurry clip must be auto-discarded (both DB row & folder cleaned up!)
            blur_id = rec.start(frame_shape=(240, 320), fps=20.0, objective="10x", track_id=1)
            for _ in range(15):
                rec.write_frame(
                    frame,
                    {"track_id": 1, "bbox": [140, 100, 40, 40], "focus_score": 95.0, "speed_um_s": 18.0, "net_disp_um": 20.0, "equiv_diam_um": 24.0},
                    {"X": -90.0, "Y": 0.0, "Z": -520.0},
                )
            res_blur = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=240.0)
            self.assertTrue(res_blur["discarded"])
            self.assertIsNone(cat.get_encounter(blur_id))
            self.assertFalse((cat.encounters_dir / blur_id).exists())

            # 1b. Motionless tiny diffraction dust speck (high focus 760, avgV=0, D=7um) must ALSO be discarded!
            dust_id = rec.start(frame_shape=(240, 320), fps=20.0, objective="10x", track_id=9)
            for _ in range(25):
                rec.write_frame(
                    frame,
                    {"track_id": 9, "bbox": [140, 100, 12, 12], "focus_score": 760.0, "speed_um_s": 0.0, "net_disp_um": 0.5, "equiv_diam_um": 7.0},
                    {"X": -90.0, "Y": 0.0, "Z": -520.0},
                )
            res_dust = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=240.0)
            self.assertTrue(res_dust["discarded"])
            self.assertIsNone(cat.get_encounter(dust_id))

            # 2. Sharp, motile clip is kept, produces a browser-playable video, and supports star + prune protection
            sharp_id = rec.start(frame_shape=(240, 320), fps=20.0, objective="10x", track_id=2)
            for _ in range(18):
                rec.write_frame(
                    frame,
                    {
                        "track_id": 2, "bbox": [140, 100, 40, 40], "focus_score": 1850.0,
                        "speed_um_s": 34.0, "net_disp_um": 35.0, "equiv_diam_um": 30.0,
                        "misses": 0, "suppressed": False, "border_clipped": False,
                    },
                    {"X": -72.0, "Y": 0.0, "Z": -495.0},
                )
            done = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=1350.0)
            self.assertFalse(done.get("discarded", False))
            self.assertGreater(done["quality_score"], 50.0)
            self.assertEqual(done["sharp_frames"], 18)

            # 3. Clip with mostly suppressed/border-clipped frames must be auto-discarded even with fake high peakF!
            clip_id = rec.start(frame_shape=(240, 320), fps=20.0, objective="10x", track_id=3)
            for i in range(20):
                rec.write_frame(
                    frame,
                    {
                        "track_id": 3, "bbox": [140, 0, 40, 40], "focus_score": 3000.0,
                        "speed_um_s": 40.0, "net_disp_um": 30.0, "equiv_diam_um": 30.0,
                        "misses": 0, "suppressed": (i < 16), "border_clipped": (i >= 16),
                    },
                    {"X": -72.0, "Y": 0.0, "Z": -495.0},
                )
            res_clip = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=280.0)
            self.assertTrue(res_clip["discarded"])
            self.assertIsNone(cat.get_encounter(clip_id))

            v_info = cat.ensure_browser_video(sharp_id)
            self.assertIsNotNone(v_info)
            self.assertTrue(v_info[0].exists())

            starred = cat.star_encounter(sharp_id, True)
            self.assertTrue(starred["starred"])
            # Pruning even with huge threshold must NEVER delete starred clips!
            pruned = cat.prune_low_quality(min_duration_s=999.0, min_peak_focus=9999.0)
            self.assertEqual(pruned["deleted_count"], 0)
            self.assertTrue(cat.delete_encounter(sharp_id))
            self.assertIsNone(cat.get_encounter(sharp_id))

    def test_foreground_masked_focus_rejects_static_sensor_dust(self) -> None:
        """Verify 2px static sensor dust in empty water scores 0.0 when background-masked, while a live organism scores high."""
        from app.vision.tracker import compute_tenengrad_focus

        bg = np.full((360, 640), 170, dtype=np.uint8)
        cv2.circle(bg, (300, 180), 2, 20, -1)  # Permanent 2-px black sensor dust dot in background!
        # Frame 1: ONLY static sensor dust present (no moving microbe) -> MUST score 0.0!
        sc_dust = compute_tenengrad_focus(bg, (260, 140, 80, 80), bg_small=bg.astype(np.float32))
        self.assertEqual(sc_dust, 0.0)
        # Frame 2: Crisp living oval ciliate enters the ROI -> MUST score high (> 300)!
        live = bg.copy()
        cv2.ellipse(live, (310, 175), (22, 11), 20, 0, 360, 95, -1)
        cv2.ellipse(live, (310, 175), (22, 11), 20, 0, 360, 35, 2)
        sc_live = compute_tenengrad_focus(live, (260, 140, 80, 80), bg_small=bg.astype(np.float32))
        self.assertGreater(sc_live, 300.0)

    def test_multi_microbe_interaction_scoring_outranks_solo_clip(self) -> None:
        """Verify clips with 2+ sharp microbes interacting score higher & auto-tag than a solo swimmer."""
        with tempfile.TemporaryDirectory() as tmp:
            cat = EncounterCatalog(data_dir=Path(tmp))
            rec = EncounterRecorder(cat)
            frame = np.full((240, 320, 3), 185, dtype=np.uint8)
            cv2.circle(frame, (160, 120), 14, (45, 55, 50), -1)

            # Solo swimmer clip
            rec.start(frame_shape=(240, 320), fps=20.0, objective="10x", track_id=10)
            for _ in range(20):
                rec.write_frame(
                    frame,
                    {
                        "track_id": 10, "bbox": [120, 90, 40, 40], "focus_score": 2100.0,
                        "speed_um_s": 28.0, "net_disp_um": 40.0, "equiv_diam_um": 30.0,
                        "misses": 0, "suppressed": False, "border_clipped": False,
                    },
                    {"X": -90.0, "Y": 0.0, "Z": -490.0},
                    scene_dict={"sharp_microbe_count": 1, "close_encounter": False, "turning_event": False},
                )
            solo = rec.stop(discard_if_poor=True, min_duration_s=0.0)

            # Multi-microbe interaction clip (3 sharp microbes + close encounter + avoidance turns!)
            rec.start(frame_shape=(240, 320), fps=20.0, objective="10x", track_id=11)
            for i in range(20):
                rec.write_frame(
                    frame,
                    {
                        "track_id": 11, "bbox": [120, 90, 40, 40], "focus_score": 2100.0,
                        "speed_um_s": 28.0, "net_disp_um": 40.0, "equiv_diam_um": 30.0,
                        "misses": 0, "suppressed": False, "border_clipped": False,
                    },
                    {"X": -90.0, "Y": 0.0, "Z": -490.0},
                    scene_dict={
                        "sharp_microbe_count": 3,
                        "close_encounter": (5 <= i <= 14),
                        "turning_event": (i in (7, 13)),
                    },
                )
            multi = rec.stop(discard_if_poor=True, min_duration_s=0.0)

            self.assertIsNotNone(solo)
            self.assertIsNotNone(multi)
            self.assertGreater(multi["quality_score"], solo["quality_score"] + 15.0)
            self.assertEqual(multi["max_sharp_microbes"], 3)
            self.assertGreaterEqual(multi["interaction_events"], 3)
            self.assertIn("3x_in_focus", multi["behavior_tags"])
            self.assertIn("close_interaction", multi["behavior_tags"])
            self.assertIn("active_maneuvers", multi["behavior_tags"])

    def test_4x_objective_focus_metric_and_diffuser_guard(self) -> None:
        """Verify 4x focus metric scores sharp organisms over moderate background grain while rejecting frosted diffuser."""
        from app.vision.autonomy import compute_focus_metrics
        rng = np.random.default_rng(77)
        h, w = 360, 640

        # 1. Realistic 4x specimen frame: soft condenser texture (bg_med ~100-130) + crisp localized microbe cluster
        bg_soft = cv2.GaussianBlur((175 + rng.normal(0, 7.5, (h, w))).clip(0, 255).astype(np.uint8), (3, 3), 0)
        spec_frame = cv2.cvtColor(bg_soft, cv2.COLOR_GRAY2BGR)
        cv2.circle(spec_frame, (320, 180), 16, (70, 60, 55), -1)
        cv2.circle(spec_frame, (342, 192), 11, (85, 75, 70), -1)
        cv2.circle(spec_frame, (300, 168), 9, (95, 90, 85), -1)

        sc_4x, top4_4x, bg_4x = compute_focus_metrics(spec_frame, objective="4x")
        self.assertGreater(sc_4x, 250.0, f"4x sharp specimen was under-scored: sc={sc_4x}, bg={bg_4x}, top4={top4_4x}")

        # 2. Uniform frosted condenser diffuser frame (high tile_med, low ratio): MUST score 0.0 on BOTH 4x and 10x!
        frosted_gray = (150 + rng.normal(0, 22.0, (h, w))).clip(0, 255).astype(np.uint8)
        frosted_frame = cv2.cvtColor(frosted_gray, cv2.COLOR_GRAY2BGR)
        sc_fr4, _t4, bg_fr4 = compute_focus_metrics(frosted_frame, objective="4x")
        self.assertEqual(sc_fr4, 0.0, f"Frosted diffuser must score 0.0 on 4x (got sc={sc_fr4}, bg={bg_fr4})")

        # 3. Tracker diffuser guard clears tracks and tags suppressed='DIFFUSER'
        tracker = MicrobeTracker(proc_width=320)
        tracker.process(spec_frame, 1.0)
        tracks_blk, metrics_blk = tracker.process(frosted_frame, 1.05, diffuser_blocked=True)
        self.assertEqual(tracks_blk, [])
        self.assertEqual(metrics_blk.get("suppressed"), "DIFFUSER")

    def test_residual_foreground_focus_rejects_static_debris_clump(self) -> None:
        """Verify a sharp high-contrast static brown detritus clump scores 0.0 even with half-res bg_small."""
        from app.vision.tracker import compute_tenengrad_focus
        h, w = 360, 640
        bg_full = np.full((h, w), 175, dtype=np.uint8)
        # Sharp high-contrast static detritus clump in the background!
        cv2.circle(bg_full, (300, 180), 26, 25, -1)
        cv2.circle(bg_full, (322, 194), 16, 40, -1)
        bg_small = cv2.GaussianBlur(
            cv2.resize(bg_full, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (5, 5), 0
        ).astype(np.float32)

        # Frame 1: ONLY static debris (zero moving microbe) -> MUST score 0.0 (never 6882!)
        sc_debris = compute_tenengrad_focus(bg_full, (275, 155, 70, 65), bg_small=bg_small)
        self.assertEqual(sc_debris, 0.0, f"Static debris clump hallucinated focus_score={sc_debris}")

        # Frame 2: Real sharp moving microbe swimming in open water nearby -> MUST score high!
        live_full = bg_full.copy()
        cv2.ellipse(live_full, (150, 180), (18, 10), 20, 0, 360, 75, -1)
        cv2.ellipse(live_full, (150, 180), (14, 7), 20, 0, 360, 125, -1)
        sc_live = compute_tenengrad_focus(live_full, (128, 165, 44, 30), bg_small=bg_small)
        self.assertGreater(sc_live, 800.0, f"Real sharp moving microbe under-scored: {sc_live}")

    def test_meniscus_wall_exclusion_blocks_boundary_artifacts(self) -> None:
        """Verify a drifting diagonal black air-water meniscus/coverslip edge spawns ZERO microbe tracks."""
        tracker = MicrobeTracker(proc_width=320, min_area_px_full=14.0, max_area_px_full=7500.0)
        h, w = 360, 640
        tracks = []
        for i in range(12):
            frame = np.full((h, w, 3), 175, dtype=np.uint8)
            # Thick diagonal black meniscus wall touching left & bottom borders and drifting +2px/frame!
            shift = i * 2
            pts = np.array([[0, 180], [0, h], [340 + shift, h], [0, 145]], dtype=np.int32)
            cv2.fillPoly(frame, [pts], (12, 12, 12))
            tracks, _m = tracker.process(frame, 1.0 + i * 0.05)
        self.assertEqual(len(tracks), 0, f"Drifting black meniscus spoofed tracks: {tracks}")

    def test_backlash_compensated_z_chaser_and_settle_hold(self) -> None:
        """Verify ZFocusChaser applies backlash take-up on reversal and holds 0.0 deg settled after peaking."""
        from app.vision.autonomy import ZFocusChaser
        ch = ZFocusChaser(probe_deg_10x=3.0, min_probe_interval_s=0.0, z_backlash_deg=11.0, settle_hold_s=1.0)
        # Seed crisp peak
        self.assertEqual(ch.step(2000.0, "10x", 0.05), 0.0)
        # 2 noisy drops (<3 streak) must NOT trigger jitter!
        self.assertEqual(ch.step(1500.0, "10x", 0.05), 0.0)
        self.assertEqual(ch.step(1500.0, "10x", 0.05), 0.0)
        # 3rd consecutive drop triggers first +Z probe (+3.0 deg)
        dz1 = ch.step(1500.0, "10x", 0.05, signed_dir_hint=1)
        self.assertAlmostEqual(dz1, 3.0, places=2)
        # If focus WORSENS (1200 < 1500), chaser reverses across 11 deg backlash (-3.45 - 9.35 = -12.8 deg)
        dz2 = ch.step(1200.0, "10x", 0.05)
        self.assertLess(dz2, -10.0, f"Expected backlash-compensated reversal < -10 deg, got {dz2}")
        # During settle hold (sharpness recovered to 1900), Z MUST hold 0.0 deg (zero oscillation!)
        self.assertEqual(ch.step(1900.0, "10x", 0.05), 0.0)

    def test_morphotype_classifier_and_diversity_novelty(self) -> None:
        """Verify real-time morphotype classification, VLM override, and unseen-species novelty priority."""
        from app.vision.classifier import SpeciesDiversityTracker, classify_track_morphology
        g_fast = classify_track_morphology(32.0, 50, 32, 85.0, 90.0, 110.0, 0.65)
        self.assertEqual(g_fast.label, "Fast Ciliate")
        g_para = classify_track_morphology(72.0, 140, 62, 48.0, 80.0, 95.0, 0.65)
        self.assertEqual(g_para.label, "Paramecium-like")
        g_flag = classify_track_morphology(14.0, 22, 18, 42.0, 60.0, 85.0, 0.65)
        self.assertEqual(g_flag.label, "Agile Flagellate")
        g_ov = classify_track_morphology(32.0, 50, 32, 20.0, 30.0, 40.0, 0.65, override_label="Vorticella sp.")
        self.assertEqual(g_ov.label, "Vorticella sp.")

        div = SpeciesDiversityTracker()
        div.record_observation(1, g_fast)
        div.record_saved_clip(g_fast.label)
        div.record_saved_clip(g_fast.label)
        # Unfilmed Paramecium-like must outrank already-filmed Fast Ciliate!
        self.assertGreater(div.novelty_bonus(g_para), div.novelty_bonus(g_fast) + 50.0)

    def test_meniscus_wall_hard_suppression_and_luminous_brightfield(self) -> None:
        """Verify large >4.5% evaporating meniscus walls suppress as MENISCUS and flat-field cleans vignetting."""
        from app.vision.autonomy import AutonomyController
        h, w = 360, 640
        tracker = MicrobeTracker(proc_width=320)
        # Seed background cleanly
        clean = np.full((h, w, 3), 165, dtype=np.uint8)
        tracker.process(clean, 1.0)
        # Diagonal black meniscus wall covering ~18% of FOV + evaporating droplets on left
        men = clean.copy()
        pts = np.array([[160, 0], [260, 0], [w, h], [w - 110, h]], dtype=np.int32)
        cv2.fillPoly(men, [pts], (10, 10, 10))
        cv2.circle(men, (90, 220), 14, (130, 130, 130), -1)
        tracker.process(men, 1.05)  # First frame settles exposure jump
        tracks, metrics = tracker.process(men, 1.10)
        self.assertEqual(tracks, [])
        self.assertEqual(metrics.get("suppressed"), "MENISCUS")

        # Luminous brightfield enhancement must flatten dark vignette corners & keep organism high-contrast
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w * 0.5) / (w * 0.5)) ** 2 + ((yy - h * 0.5) / (h * 0.5)) ** 2
        vig = np.clip(130.0 - 42.0 * r2, 60.0, 140.0).astype(np.uint8)
        raw = cv2.cvtColor(vig, cv2.COLOR_GRAY2BGR)
        cv2.ellipse(raw, (320, 180), (16, 8), 0, 0, 360, (70, 70, 70), -1)
        enh = AutonomyController._enhance_frame_bgr(raw)
        enh_g = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
        corner_l = float(np.mean(enh_g[:20, :20]))
        center_bg = float(np.mean(enh_g[20:60, 280:360]))
        org_min = float(np.min(enh_g[172:188, 304:336]))
        raw_delta = abs(float(np.mean(vig[:20, :20])) - float(np.mean(vig[20:60, 280:360])))
        self.assertGreater(corner_l, 175.0, f"Corner remained dark: {corner_l}")
        self.assertLess(abs(corner_l - center_bg), raw_delta * 0.70, f"Vignette not flattened: corner={corner_l}, center={center_bg}, raw_delta={raw_delta}")
        self.assertLess(org_min, center_bg - 55.0, f"Organism lost contrast: org_min={org_min}, bg={center_bg}")

        # Verify Pseudo-DIC 3D relief and Virtual Rheinberg darkfield color modes render valid distinct looks
        dic_img = AutonomyController._enhance_frame_bgr(raw, look_mode="dic")
        rhein_img = AutonomyController._enhance_frame_bgr(raw, look_mode="rheinberg")
        self.assertEqual(dic_img.shape, raw.shape)
        self.assertEqual(rhein_img.shape, raw.shape)
        # Rheinberg: background water must be deep sapphire blue (B > R and dark), organism must glow bright golden!
        bg_bgr = rhein_img[20:60, 20:60].mean(axis=(0, 1))
        org_bgr = rhein_img[175:185, 310:330].max(axis=(0, 1))
        self.assertGreater(bg_bgr[0], bg_bgr[2] + 20.0, f"Rheinberg water not sapphire blue: {bg_bgr}")
        self.assertLess(bg_bgr[2], 40.0, f"Rheinberg water red channel too bright: {bg_bgr}")
        self.assertGreater(float(org_bgr[2]), 140.0, f"Rheinberg organism did not glow warm gold: {org_bgr}")

    def test_swap_clearance_z_x_and_objective_xy_effective_limits(self) -> None:
        """Verify rotation clearance Z/X/delta persistence and per-objective 40x XY effective limit tightening."""
        from app.hardware.dynamixel import DynamixelStageController

        with tempfile.TemporaryDirectory() as tmp:
            mem = Path(tmp) / "stage_memory.json"
            ctrl = DynamixelStageController(memory_path=mem)
            st = ctrl.set_swap_clearance(
                z_swap_retract_deg=-11800.0,
                swap_drop_delta_deg=6000.0,
                x_swap_min_deg=-82.0,
            )
            cal = st["calibration"]
            self.assertAlmostEqual(cal["z_swap_retract_deg"], -11800.0, places=1)
            self.assertAlmostEqual(cal["swap_drop_delta_deg"], 6000.0, places=1)
            self.assertAlmostEqual(cal["x_swap_min_deg"], -82.0, places=1)

            # Set global X soft limits and narrower 40x XY envelope
            ax_x = ctrl._axes["X"]
            ax_x.min_pos_ticks = ax_x.deg_to_logical_ticks(-117.6)
            ax_x.max_pos_ticks = ax_x.deg_to_logical_ticks(13.1)
            ctrl._calibration["objectives"]["40x"]["xy_bounds_deg"]["x_min"] = -82.0
            ctrl._dirty_memory = True
            ctrl._save_memory_locked(force=True)

            # Reload from disk into a fresh controller and verify persistence + effective limits
            ctrl2 = DynamixelStageController(memory_path=mem)
            st10 = ctrl2.get_status()
            self.assertAlmostEqual(st10["calibration"]["z_swap_retract_deg"], -11800.0, places=1)
            self.assertAlmostEqual(st10["calibration"]["x_swap_min_deg"], -82.0, places=1)
            x10 = next(a for a in st10["axes"] if a["name"] == "X")
            self.assertAlmostEqual(x10["effective_min_deg"], -117.6, delta=0.2)
            self.assertFalse(x10["objective_limited"])

            # Switch to 40x -> effective X min must tighten immediately to -82.0 deg!
            st40 = ctrl2.switch_objective("40x")
            x40 = next(a for a in st40["axes"] if a["name"] == "X")
            self.assertAlmostEqual(x40["effective_min_deg"], -82.0, delta=0.2)
            self.assertAlmostEqual(x40["effective_max_deg"], 13.1, delta=0.2)
            self.assertTrue(x40["objective_limited"])

            # Clear absolute Z & min X
            st_clr = ctrl2.set_swap_clearance(clear_absolute=True, clear_x_min=True)
            self.assertIsNone(st_clr["calibration"]["z_swap_retract_deg"])
            self.assertIsNone(st_clr["calibration"]["x_swap_min_deg"])

    def test_edf_focus_stack_and_tile_stitcher_and_click_goto(self) -> None:
        """Verify EDF focus stacking, phase-correlated mosaic stitching, and Click-to-GoTo mapping."""
        import json
        from app.vision.stitcher import SlideMosaicScanner, fuse_focus_stack_edf, stitch_grid_tiles

        # 1) EDF focus stack: plane A sharp on left, plane B sharp on right -> fused sharp everywhere
        h, w = 180, 320
        base = np.full((h, w, 3), 180, dtype=np.uint8)
        for y in range(20, h - 20, 14):
            cv2.circle(base, (70, y), 4, (40, 60, 80), -1)
            cv2.circle(base, (250, y), 4, (50, 90, 40), -1)
        plane_a = base.copy()
        plane_a[:, w // 2 :] = cv2.GaussianBlur(plane_a[:, w // 2 :], (17, 17), 5.0)
        plane_b = base.copy()
        plane_b[:, : w // 2] = cv2.GaussianBlur(plane_b[:, : w // 2], (17, 17), 5.0)

        fused = fuse_focus_stack_edf([plane_a, plane_b])
        self.assertEqual(fused.shape, base.shape)
        fg = cv2.cvtColor(fused, cv2.COLOR_BGR2GRAY)
        lap_left = float(cv2.Laplacian(fg[:, : w // 2], cv2.CV_64F).var())
        lap_right = float(cv2.Laplacian(fg[:, w // 2 :], cv2.CV_64F).var())
        blur_ref = float(cv2.Laplacian(cv2.cvtColor(plane_a[:, w // 2 :], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        self.assertGreater(lap_left, blur_ref * 4.0)
        self.assertGreater(lap_right, blur_ref * 4.0)

        # 2) Stitch a 2x2 overlapping grid with synthetic stage jitter (+5/-4 px)
        rng = np.random.default_rng(42)
        world = np.full((460, 620, 3), 205, dtype=np.uint8)
        for _ in range(95):
            cx, cy = int(rng.integers(20, 600)), int(rng.integers(20, 440))
            rad = int(rng.integers(4, 16))
            col = tuple(int(v) for v in rng.integers(35, 130, size=3))
            cv2.circle(world, (cx, cy), rad, col, -1)
            cv2.circle(world, (cx, cy), max(2, rad // 2), (235, 235, 225), 1)

        tw, th = 300, 220
        step_x, step_y = int(round(tw * 0.78)), int(round(th * 0.78))
        jitter = {(0, 0): (0, 0), (0, 1): (5, -3), (1, 0): (-4, 4), (1, 1): (3, 5)}
        tiles = []
        for r in range(2):
            for c in range(2):
                jx, jy = jitter[(r, c)]
                x0 = 20 + c * step_x + jx
                y0 = 20 + r * step_y + jy
                crop = world[y0 : y0 + th, x0 : x0 + tw].copy()
                tiles.append(
                    {
                        "grid_r": r,
                        "grid_c": c,
                        "x_deg": -80.0 + c * 4.0,
                        "y_deg": -200.0 + r * 3.0,
                        "z_deg": -500.0 + c * 2.0 + r * 1.5,
                        "sharpness": 1200.0,
                        "nom_px_x": float(c * step_x),
                        "nom_px_y": float(r * step_y),
                        "image": crop,
                    }
                )

        canvas, meta = stitch_grid_tiles(tiles, tw, th, overlap_frac=0.22, refine_phase=True)
        self.assertGreater(canvas.shape[1], tw + 150)
        self.assertGreater(canvas.shape[0], th + 100)
        self.assertEqual(meta["tile_count"], 4)
        self.assertGreaterEqual(meta["aligned_tiles"], 2)

        # 3) Verify Click-to-GoTo mapping recovers stage (X, Y, Z) accurately
        with tempfile.TemporaryDirectory() as tmp:
            scans_dir = Path(tmp)
            sid = "scan_test_01"
            (scans_dir / sid).mkdir(parents=True, exist_ok=True)
            full_meta = {
                "id": sid,
                "deg_per_px_matrix_effective": [[4.0 / step_x, 0.0], [0.0, 3.0 / step_y]],
                **meta,
            }
            (scans_dir / sid / "meta.json").write_text(json.dumps(full_meta), encoding="utf-8")
            scanner = SlideMosaicScanner(camera=None, stage=None, autonomy=None, scans_dir=scans_dir)
            # Click right at tile (0, 0) center -> should recover (-80.0, -200.0, -500.0)
            t0 = meta["tiles"][0]
            pt0 = scanner.map_pixel_to_stage(sid, t0["cx_px"] / meta["width_px"], t0["cy_px"] / meta["height_px"])
            self.assertAlmostEqual(pt0["x_deg"], -80.0, delta=0.2)
            self.assertAlmostEqual(pt0["y_deg"], -200.0, delta=0.2)
            self.assertAlmostEqual(pt0["z_deg"], -500.0, delta=0.2)
            # Click right at tile (1, 1) center -> should recover (-76.0, -197.0, -496.5)
            t3 = meta["tiles"][-1]
            pt3 = scanner.map_pixel_to_stage(sid, t3["cx_px"] / meta["width_px"], t3["cy_px"] / meta["height_px"])
            self.assertAlmostEqual(pt3["x_deg"], -76.0, delta=0.2)
            self.assertAlmostEqual(pt3["y_deg"], -197.0, delta=0.2)
            self.assertAlmostEqual(pt3["z_deg"], -496.5, delta=0.2)

    def test_tilt_plane_fit_auto_full_slide_grid_and_lan_readonly(self) -> None:
        """Verify 3-point slide-tilt plane solver, auto-fit full-slide grid sizing, and LAN read-only guard."""
        from app.vision.stitcher import compute_auto_full_slide_grid, fit_slide_tilt_plane
        from app.server import _is_local_client

        # 1) Exact 3D plane z = 0.5*x - 0.25*y - 100
        pts = [(-80.0, -250.0, 0.5 * (-80.0) - 0.25 * (-250.0) - 100.0),
               (-80.0, -150.0, 0.5 * (-80.0) - 0.25 * (-150.0) - 100.0),
               (-30.0, -200.0, 0.5 * (-30.0) - 0.25 * (-200.0) - 100.0)]
        plane = fit_slide_tilt_plane(pts)
        self.assertIsNotNone(plane)
        a, b, c = plane
        self.assertAlmostEqual(a, 0.5, places=4)
        self.assertAlmostEqual(b, -0.25, places=4)
        self.assertAlmostEqual(c, -100.0, places=4)
        # Collinear points must return None cleanly
        self.assertIsNone(fit_slide_tilt_plane([(0, 0, 1), (1, 1, 2), (2, 2, 3)]))

        # 2) Auto full-slide grid sizing on rotated camera (~4x/5x FOV steps)
        cols, rows = compute_auto_full_slide_grid(
            85.0, 225.0, np.array([-1.2, 16.0]), np.array([-7.5, -1.0]), max_cols=20, max_rows=20, max_tiles=140
        )
        self.assertGreaterEqual(cols, 10)
        self.assertGreaterEqual(rows, 8)
        self.assertLessEqual(cols * rows, 140)

        # 3) LAN read-only client check
        class _DummyClient:
            def __init__(self, host): self.host = host
        class _DummyReq:
            def __init__(self, host): self.client = _DummyClient(host)
        self.assertTrue(_is_local_client(_DummyReq("127.0.0.1")))
        self.assertTrue(_is_local_client(_DummyReq("::1")))
        self.assertFalse(_is_local_client(_DummyReq("192.168.50.88")))

    def test_dense_specimen_not_blacked_out_while_frosted_rejected(self) -> None:
        """Dense real focal plane (>50% debris/algae tiles) must score high while uniform frosted diffuser scores 0."""
        from app.vision.autonomy import compute_focus_metrics
        rng = np.random.default_rng(123)
        h, w = 360, 640

        # 1. Dense sharp biological debris/algae covering ~65% of the frame (leaves clean water gaps in corners)
        dense = np.full((h, w, 3), 185, dtype=np.uint8)
        for cx in range(110, 540, 32):
            for cy in range(60, 300, 28):
                cv2.circle(dense, (cx, cy), 10, (55, 65, 45), -1)
                cv2.circle(dense, (cx + 6, cy - 4), 5, (30, 40, 25), 2)
        sc_dense, t4_d, med_d = compute_focus_metrics(dense, objective="10x")
        self.assertGreater(med_d, 85.0, "Test setup should have high median tile gradient (>85)")
        self.assertGreater(sc_dense, 400.0, f"Dense sharp focal plane was blacked out: sc={sc_dense}, med={med_d}, top4={t4_d}")

        # 2. Uniform frosted diffuser across 100% of tiles MUST still score 0.0 on 10x and 40x
        frosted = cv2.cvtColor((150 + rng.normal(0, 22.0, (h, w))).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        sc_f10, _, _ = compute_focus_metrics(frosted, objective="10x")
        sc_f40, _, _ = compute_focus_metrics(frosted, objective="40x")
        self.assertEqual(sc_f10, 0.0)
        self.assertEqual(sc_f40, 0.0)

        # 3. Single tiny off-center microbe speck on clean water MUST still produce a strong focus peak
        sparse = np.full((h, w, 3), 182, dtype=np.uint8)
        cv2.circle(sparse, (510, 285), 9, (45, 50, 45), -1)
        sc_sparse, _, _ = compute_focus_metrics(sparse, objective="10x")
        self.assertGreater(sc_sparse, 80.0, f"Sparse off-center microbe under-scored: {sc_sparse}")

    def test_quick_focus_v2_stale_limits_stays_in_local_bubble_and_handles_empty(self) -> None:
        """Quick Focus v2 must NEVER fly to stale Z limits; it stays in a safe local bubble, finds peaks, and returns to start on empty water."""
        import threading
        from app.vision.autonomy import AutonomyController

        class _FakeAxis:
            servo_id = 3
            online = True
            profile_velocity = 35
            profile_acceleration = 14
            def deg_to_logical_ticks(self, d: float) -> int: return int(round(d * 10))

        class _FakeStage:
            def __init__(self, start_z: float, stale_lo: float, stale_hi: float):
                self._lock = threading.RLock()
                self._connected = True
                self._z_pwm_cap = 420
                self.stop_generation = 0
                self.z_crash_ceiling_deg = None
                self.z = float(start_z)
                self.stale_lo = float(stale_lo)
                self.stale_hi = float(stale_hi)
                self.visited_z: list[float] = [self.z]
                self.recorded: list[float] = []
                self._ax = _FakeAxis()
                self._target_z = self.z

            def get_status(self):
                return {
                    "connected": True,
                    "axes": [{"name": "Z", "online": True, "position_deg": self.z, "min_deg": self.stale_lo, "max_deg": self.stale_hi}],
                    "calibration": {
                        "active_objective": "10x",
                        "z_up_sign": 1,
                        "objectives": {"10x": {"z_floor_deg": None, "z_ceiling_deg": None, "focus_band_deg": None}},
                    },
                }

            def get_calibration(self):
                return self.get_status()["calibration"]

            def read_axis_live(self, axis: str):
                # Advance smoothly toward _target_z during watched sweeps (~4 deg per camera frame)
                diff = self._target_z - self.z
                if abs(diff) > 0.1:
                    step = max(-4.0, min(4.0, diff))
                    self.z += step
                    self.visited_z.append(self.z)
                moving = abs(self._target_z - self.z) > 0.5
                return self.z, moving, False

            def move_axis_and_wait(self, axis: str, target_deg: float, **kwargs):
                self.z = float(target_deg)
                self._target_z = self.z
                self.visited_z.append(self.z)
                return self.z

            def _require_axis_online_locked(self, axis: str): return self._ax
            def _write2_locked(self, *args): pass
            def _write4_locked(self, *args): pass
            def _halt_axis_locked(self, ax): self._target_z = self.z
            def _command_logical_ticks_locked(self, ax, ticks, clamp_limits=True):
                self._target_z = ticks / 10.0

            def record_focus_sample(self, z_deg: float, reset: bool = False):
                self.recorded.append(z_deg)

        class _FakeCamera:
            def __init__(self, stage: _FakeStage, peak_z: float | None):
                self.stage = stage
                self.peak_z = peak_z
                self.seq = 0

            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True}

            def _make_frame(self):
                # Advance stage slightly during watched glides
                self.stage.read_axis_live("Z")
                img = np.full((360, 640, 3), 182, dtype=np.uint8)
                if self.peak_z is not None:
                    dz = abs(self.stage.z - self.peak_z)
                    if dz < 28.0:
                        cv2.circle(img, (320, 180), 22, (35, 40, 35), -1)
                        cv2.circle(img, (355, 195), 14, (45, 50, 45), -1)
                        sigma = max(0.01, dz * 0.65)
                        if sigma > 0.4:
                            img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
                return img

            def get_latest_bgr(self):
                self.seq += 1
                return self.seq, 0.0, self._make_frame()

            def wait_for_bgr_frame(self, prev_seq: int, timeout_s: float = 0.1):
                self.seq += 1
                return self.seq, 0.0, self._make_frame()

        # Case 1: Stale 10x limits [-286, +497] while Z = -3557, real peak at -3525 (+32 deg away)
        with tempfile.TemporaryDirectory() as tmp:
            stage = _FakeStage(start_z=-3557.0, stale_lo=-286.5, stale_hi=496.8)
            cam = _FakeCamera(stage, peak_z=-3525.0)
            cat = EncounterCatalog(Path(tmp))
            auto = AutonomyController(cam, stage, relay=None, catalog=cat)
            auto._z_backlash_deg = 0.0

            # Full-range MUST be blocked when limits are stale
            with self.assertRaises(RuntimeError):
                auto.quick_focus(full_range=True)

            # Normal Quick Focus MUST stay inside [-3637, -3477] and lock onto -3525!
            res = auto.quick_focus()
            self.assertTrue(res["found"])
            self.assertAlmostEqual(res["z_deg"], -3525.0, delta=4.5)
            self.assertGreaterEqual(min(stage.visited_z), -3637.5, "Moved outside safe local bubble (low)")
            self.assertLessEqual(max(stage.visited_z), -3476.5, "Moved outside safe local bubble (high) toward stale limits!")

            # Case 2: Empty water bubble -> returns cleanly back to start Z (-3557) with found=False
            stage2 = _FakeStage(start_z=-3557.0, stale_lo=-286.5, stale_hi=496.8)
            cam2 = _FakeCamera(stage2, peak_z=None)
            auto2 = AutonomyController(cam2, stage2, relay=None, catalog=cat)
            auto2._z_backlash_deg = 0.0
            res2 = auto2.quick_focus()
            self.assertFalse(res2["found"])
            self.assertAlmostEqual(stage2.z, -3557.0, delta=0.5)

    def test_raw_map_post_filter_darkfield_and_lazy_cache(self) -> None:
        """Verify SlideMosaicScanner serves raw master and lazily renders/caches darkfield, dic, brightfield, rheinberg."""
        from app.vision.stitcher import SlideMosaicScanner
        with tempfile.TemporaryDirectory() as tmp:
            scans_dir = Path(tmp) / "scans"
            sdir = scans_dir / "scan_df_test"
            sdir.mkdir(parents=True)
            # Synthetic physical darkfield mosaic: faint uneven dark background + bright glowing organisms
            raw = np.full((360, 640, 3), (26, 22, 18), dtype=np.uint8)
            cv2.circle(raw, (320, 180), 22, (175, 220, 240), 3)
            cv2.circle(raw, (180, 120), 12, (120, 235, 145), -1)
            cv2.imwrite(str(sdir / "mosaic_raw.jpg"), raw, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            cv2.imwrite(str(sdir / "mosaic.jpg"), raw, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            cv2.imwrite(str(sdir / "preview.jpg"), raw, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            scanner = SlideMosaicScanner(camera=None, stage=None, autonomy=None, scans_dir=scans_dir)
            p_raw = scanner.get_scan_image_path("scan_df_test", preview=False, look="raw")
            self.assertEqual(p_raw.name, "mosaic_raw.jpg")

            for look in ("darkfield", "brightfield", "dic", "rheinberg"):
                p_prev = scanner.get_scan_image_path("scan_df_test", preview=True, look=look)
                p_full = scanner.get_scan_image_path("scan_df_test", preview=False, look=look)
                self.assertIsNotNone(p_prev)
                self.assertTrue(p_prev.exists())
                self.assertTrue(p_full.exists())
                img_out = cv2.imread(str(p_full))
                self.assertEqual(img_out.shape, raw.shape)
                if look == "darkfield":
                    # Background pedestal must be darker (jet-black) while organism stays bright!
                    bg_mean = float(np.mean(img_out[10:40, 10:40]))
                    org_max = float(np.max(img_out[105:135, 165:195]))
                    self.assertLess(bg_mean, 12.0)
                    self.assertGreater(org_max, 180.0)

    def test_empirical_shading_flattener_erases_darkfield_puck_grid(self) -> None:
        """2-stage empirical shading + exposure flattener must erase asymmetric off-center darkfield puck grid seams."""
        from app.vision.stitcher import stitch_grid_tiles
        tw, th = 320, 180
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        # Strong asymmetric darkfield puck illumination ramp (+40 brightness left-to-right + rib shadow)
        puck_ramp = 95.0 + 28.0 * ((xx / tw) - 0.5) * 2.0 - 16.0 * ((yy / th) - 0.5) * 2.0
        tiles = []
        step_x = tw * 0.78
        step_y = th * 0.78
        for r in range(3):
            for c in range(3):
                # Add per-tile auto-exposure drift too (+6 / -6 brightness shift)
                ae_drift = 7.0 if ((r + c) % 2 == 0) else -7.0
                img = np.clip(puck_ramp + ae_drift, 0, 255).astype(np.uint8)
                bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                tiles.append({
                    "image": bgr, "grid_r": r, "grid_c": c,
                    "nom_px_x": c * step_x, "nom_px_y": r * step_y,
                    "x_deg": float(c), "y_deg": float(r), "z_deg": 0.0, "sharpness": 50.0,
                })
        canvas, _meta = stitch_grid_tiles(tiles, tw, th, overlap_frac=0.22, refine_phase=False)
        # Interior stitched canvas should be completely uniform (< 3.0 std vs ~18.0 raw ramp+drift std!)
        inner = canvas[30:-30, 30:-30, 0].astype(np.float32)
        self.assertLess(float(np.std(inner)), 3.0, f"Grid shading leaked into mosaic: std={float(np.std(inner)):.2f}")

    def test_fly_through_line_scan_bidirectional_and_terrain_z(self) -> None:
        """Verify Fly-Through Line-Scan executes bidirectional lawn-mower rows, Z terrain-following, restores profiles, and stitches."""
        import time
        from app.vision.stitcher import SlideMosaicScanner

        class _MockFlyStage:
            def __init__(self):
                self.pos = {"X": -60.0, "Y": -240.0, "Z": -3560.0}
                self.targets = dict(self.pos)
                self.glides = []
                self.restored_count = 0
                self.z_streams = []

            def get_status(self):
                return {
                    "connected": True,
                    "axes": [
                        {"name": "X", "position_deg": self.pos["X"], "min_deg": -115.0, "max_deg": -5.0},
                        {"name": "Y", "position_deg": self.pos["Y"], "min_deg": -385.0, "max_deg": -95.0},
                        {"name": "Z", "position_deg": self.pos["Z"], "min_deg": -3850.0, "max_deg": -3280.0},
                    ],
                    "calibration": {
                        "active_objective": "10x",
                        "objectives": {
                            "10x": {
                                "um_per_px": 0.65,
                                "deg_per_px_matrix": [[0.0, -0.004], [0.006, 0.0]],
                                "focus_band_deg": None,
                            }
                        },
                    },
                }

            def get_positions_snapshot(self):
                return dict(self.pos)

            def get_motion_flags(self):
                return {k: abs(self.targets[k] - self.pos[k]) > 0.3 for k in ("X", "Y", "Z")}

            def move_abs(self, axis: str, target_deg: float):
                self.pos[axis] = float(target_deg)
                self.targets[axis] = float(target_deg)

            def start_synchronized_glide(self, targets_deg, velocities, accel=12):
                self.glides.append((dict(self.pos), dict(targets_deg), dict(velocities)))
                for k, v in targets_deg.items():
                    self.targets[k] = float(v)

            def step_glide(self):
                for k in ("X", "Y"):
                    diff = self.targets[k] - self.pos[k]
                    if abs(diff) > 0.01:
                        self.pos[k] += max(-1.8, min(1.8, diff))

            def stream_delta_deg(self, dx_deg=0.0, dy_deg=0.0, dz_deg=0.0, allow_z_channel_clamp=True):
                self.pos["Z"] += float(dz_deg)
                self.targets["Z"] = self.pos["Z"]
                self.z_streams.append(float(dz_deg))

            def restore_axis_profiles(self, axes=("X", "Y")):
                self.restored_count += 1

        class _MockFlyCamera:
            def __init__(self, st: _MockFlyStage):
                self.st = st
                self.seq = 0
                self.canvas = np.full((900, 1400, 3), 40, dtype=np.uint8)
                rng = np.random.default_rng(7)
                for _ in range(120):
                    cx, cy = int(rng.integers(50, 1350)), int(rng.integers(50, 850))
                    cv2.circle(self.canvas, (cx, cy), int(rng.integers(5, 16)), (210, 230, 240), -1)

            def get_status(self): return {"streaming": True}

            def _frame(self):
                self.st.step_glide()
                x_off = int(np.clip(700 + (self.st.pos["Y"] + 240.0) * 15, 0, 1400 - 320))
                y_off = int(np.clip(450 + (self.st.pos["X"] + 60.0) * 15, 0, 900 - 180))
                return self.canvas[y_off : y_off + 180, x_off : x_off + 320].copy()

            def get_latest_bgr(self):
                self.seq += 1
                return self.seq, 0.0, self._frame()

            def wait_for_bgr_frame(self, prev_seq, timeout_s=0.1):
                self.seq += 1
                return self.seq, 0.0, self._frame()

        class _MockAutonomy:
            def get_status(self): return {"mode": "observe", "look_mode": "raw", "focus": {"hold_enabled": False}}
            def set_hold_focus(self, on): pass
            def set_mode(self, *a, **kw): pass
            def set_ai_control(self, *a, **kw): pass

        with tempfile.TemporaryDirectory() as tmp:
            st = _MockFlyStage()
            cam = _MockFlyCamera(st)
            scanner = SlideMosaicScanner(camera=cam, stage=st, autonomy=_MockAutonomy(), scans_dir=Path(tmp))
            scanner._wait_stage_idle = lambda timeout_s=7.0: None
            res = scanner.start_scan(cols=4, rows=3, overlap=0.20, autofocus_mode="fly_fast", scope="local", look_mode="raw")
            sid = res["active_scan_id"]
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                cur = scanner.get_status()
                if not cur["running"]:
                    break
                time.sleep(0.05)
            final = scanner.get_status()
            self.assertEqual(final["state"], "DONE", f"Fly-Through Fast failed: {final}")
            self.assertEqual(len(st.glides), 3, "Expected 3 continuous row glides (1 per row)")
            # Bidirectional check on fly_fast: row 0 flies +Y, row 1 flies -Y, row 2 flies +Y
            dy0 = st.glides[0][1]["Y"] - st.glides[0][0]["Y"]
            dy1 = st.glides[1][1]["Y"] - st.glides[1][0]["Y"]
            dy2 = st.glides[2][1]["Y"] - st.glides[2][0]["Y"]
            self.assertGreater(dy0, 0.0)
            self.assertLess(dy1, 0.0)
            self.assertGreater(dy2, 0.0)
            self.assertGreaterEqual(st.restored_count, 3)
            self.assertTrue((Path(tmp) / sid / "mosaic_raw.jpg").exists())

            # Unidirectional check on quality `fly`: EVERY row captures +Y (0.0 px alternating-row comb teeth!)
            st_uni = _MockFlyStage()
            cam_uni = _MockFlyCamera(st_uni)
            scanner_uni = SlideMosaicScanner(camera=cam_uni, stage=st_uni, autonomy=_MockAutonomy(), scans_dir=Path(tmp))
            scanner_uni._wait_stage_idle = lambda timeout_s=7.0: None
            res_u = scanner_uni.start_scan(cols=4, rows=3, overlap=0.20, autofocus_mode="fly", scope="local", look_mode="raw")
            sid_u = res_u["active_scan_id"]
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if not scanner_uni.get_status()["running"]:
                    break
                time.sleep(0.05)
            self.assertEqual(scanner_uni.get_status()["state"], "DONE")
            cap_glides = [g for g in st_uni.glides if "Y" in g[1] and "X" not in g[1]]
            self.assertEqual(len(cap_glides), 3)
            for g in cap_glides:
                self.assertGreater(g[1]["Y"] - g[0]["Y"], 0.0, "Unidirectional fly must capture every row in +Y!")
            self.assertTrue((Path(tmp) / sid_u / "mosaic_raw.jpg").exists())

    def test_darkfield_teeming_bio_plane_never_triggers_diffuser_gate(self) -> None:
        """Teeming darkfield microbe plane (high tile_med > 340) MUST NOT trip is_diffuser, while frosted sand-grain MUST."""
        from app.vision.autonomy import analyze_focus_frame

        rng = np.random.default_rng(2026)
        # 1. Teeming darkfield biological plane: 65 crisp glowing microbes across all 48 tiles (tile_med > 340!)
        bio = np.full((720, 1280, 3), 138, dtype=np.uint8)
        for _ in range(75):
            cx = int(rng.integers(60, 1220))
            cy = int(rng.integers(50, 670))
            r = int(rng.integers(7, 16))
            cv2.circle(bio, (cx, cy), r, (245, 248, 252), -1)
        fm_bio = analyze_focus_frame(bio, objective="10x")
        self.assertFalse(fm_bio["is_diffuser"], f"Teeming bio plane falsely flagged as diffuser: {fm_bio}")
        self.assertGreater(fm_bio["specimen_score"], 500.0)
        self.assertGreaterEqual(fm_bio["rich_tiles"], 12)

        # 2. Uniform fine frosted glass pixel grain: MUST still be rejected as diffuser!
        frosted = np.clip(180 + rng.normal(0, 14.0, (720, 1280, 3)), 0, 255).astype(np.uint8)
        fm_fr = analyze_focus_frame(frosted, objective="10x")
        self.assertTrue(fm_fr["is_diffuser"], f"Uniform frosted grain failed diffuser rejection: {fm_fr}")
        self.assertEqual(fm_fr["specimen_score"], 0.0)

    def test_find_bio_plane_prefers_living_microbes_over_static_bubble(self) -> None:
        """Autonomous find_bio_plane() MUST pick the living biological plane (-3439) over a static glaring bubble wall (-3530)."""
        import threading
        from app.vision.autonomy import AutonomyController

        class _BioStage:
            def __init__(self):
                self._lock = threading.RLock()
                self._connected = True
                self._z_pwm_cap = 380
                self.stop_generation = 0
                self.z_crash_ceiling_deg = -3250.0
                self.z = -3560.0
                self.goal_z = -3560.0
                self.recorded = []
                self.memorized = 0

                class _Ax:
                    servo_id = 3
                    online = True
                    profile_velocity = 40
                    profile_acceleration = 12
                    def deg_to_logical_ticks(self, d): return int(round(d * 10))
                self.ax = _Ax()

            def _require_axis_online_locked(self, axis): return self.ax
            def _write2_locked(self, *a): pass
            def _write4_locked(self, *a): pass
            def _halt_axis_locked(self, ax): self.goal_z = self.z
            def _command_logical_ticks_locked(self, ax, ticks, clamp_limits=True):
                self.goal_z = max(-3620.0, min(-3350.0, ticks / 10.0))

            def read_axis_live(self, axis):
                if abs(self.goal_z - self.z) > 1.0:
                    step = 5.5 if self.goal_z > self.z else -5.5
                    self.z = self.goal_z if abs(self.goal_z - self.z) <= abs(step) else (self.z + step)
                    return self.z, True, False
                self.z = self.goal_z
                return self.z, False, False

            def move_axis_and_wait(self, axis, target_deg, **kw):
                self.z = max(-3620.0, min(-3350.0, float(target_deg)))
                self.goal_z = self.z
                return self.z

            def get_status(self):
                return {
                    "connected": True,
                    "axes": [{"name": "Z", "online": True, "position_deg": self.z, "min_deg": -3620.0, "max_deg": -3350.0}],
                    "calibration": {
                        "active_objective": "10x",
                        "z_up_sign": 1,
                        "objectives": {"10x": {"um_per_px": 0.65, "z_floor_deg": -3620.0, "z_ceiling_deg": -3350.0}},
                    },
                }

            def get_calibration(self): return self.get_status()["calibration"]
            def get_positions_snapshot(self): return {"X": 0.0, "Y": 0.0, "Z": self.z}
            def record_focus_sample(self, z_deg, reset=False): self.recorded.append((z_deg, reset))
            def memorize_objective_focus(self, include_parcentric_xy=False): self.memorized += 1

        class _BioCamera:
            def __init__(self, st: _BioStage):
                self.st = st
                self.seq = 0
                self.t_step = 0

            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True}

            def _frame(self):
                self.st.read_axis_live("Z")
                self.t_step += 1
                img = np.full((360, 640, 3), 128, dtype=np.uint8)
                # Plane A (-3530): blazing static white air-bubble ring (high glare, 0 motion!)
                dz_bub = abs(self.st.z - (-3530.0))
                if dz_bub < 22.0:
                    cv2.circle(img, (200, 175), 68, (254, 254, 254), 16)
                    if dz_bub > 1.2:
                        img = cv2.GaussianBlur(img, (0, 0), sigmaX=dz_bub * 0.6)
                # Plane B (-3439): teeming living biological plane with moving swimming microbes!
                dz_bio = abs(self.st.z - (-3439.0))
                if dz_bio < 22.0:
                    for k in range(10):
                        mx = int((110 + k * 46 + self.t_step * (4 if k % 2 == 0 else -5)) % 560) + 40
                        my = int((90 + (k * 37) % 180 + self.t_step * (3 if k % 3 == 0 else -3)) % 280) + 40
                        cv2.circle(img, (mx, my), 7, (242, 246, 250), -1)
                    if dz_bio > 1.2:
                        img = cv2.GaussianBlur(img, (0, 0), sigmaX=dz_bio * 0.6)
                return img

            def get_latest_bgr(self):
                self.seq += 1
                return self.seq, 0.0, self._frame()

            def wait_for_bgr_frame(self, prev_seq, timeout_s=0.1):
                self.seq += 1
                return self.seq, 0.0, self._frame()

        with tempfile.TemporaryDirectory() as tmp:
            st = _BioStage()
            cam = _BioCamera(st)
            auto = AutonomyController(cam, st, relay=None, catalog=EncounterCatalog(Path(tmp)))
            auto._z_backlash_deg = 0.0
            res = auto.find_bio_plane()
            self.assertTrue(res["found"])
            self.assertTrue(res["confirmed_life"], f"Expected confirmed life on bio plane: {res}")
            self.assertGreaterEqual(res["moving_organisms"], 2)
            self.assertAlmostEqual(res["z_deg"], -3439.0, delta=5.0, msg=f"Picked wrong plane instead of bio plane: {res}")
            self.assertGreaterEqual(st.memorized, 1)

    def test_user_roi_1080p_norm_mapping_and_release_snapshot(self) -> None:
        """Normalized ROI coords MUST map accurately onto native 1920x1080 (including Digital Zoom) and freeze release snapshot."""
        from app.vision.autonomy import AutonomyController

        class _SnapCam:
            def __init__(self):
                self.frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
                cv2.circle(self.frame, (960, 540), 40, (250, 250, 250), -1)
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True}
            def get_latest_bgr(self): return 1, 0.0, self.frame

        class _StubStage:
            def get_status(self):
                return {
                    "connected": False,
                    "axes": [
                        {"name": "X", "online": False, "min_deg": None, "max_deg": None},
                        {"name": "Y", "online": False, "min_deg": None, "max_deg": None},
                        {"name": "Z", "online": False, "min_deg": None, "max_deg": None},
                    ],
                    "calibration": {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}},
                }
            def get_calibration(self): return self.get_status()["calibration"]
            def get_positions_snapshot(self): return {"X": 0.0, "Y": 0.0, "Z": 0.0}

        with tempfile.TemporaryDirectory() as tmp:
            cam = _SnapCam()
            auto = AutonomyController(cam, _StubStage(), relay=None, catalog=EncounterCatalog(Path(tmp)))
            auto._mode = "observe"
            # Simulate 2.0x zoomed view centered on (960, 540): rect = (480, 270, 960, 540)
            auto._last_view_rect = (480, 270, 960, 540)
            auto.set_user_roi(
                x=640, y=360, w=120, h=80, auto_focus=False,
                norm_x=0.45, norm_y=0.40, norm_w=0.10, norm_h=0.20,
            )
            roi = auto._public_user_roi()
            # Expected native 1080p coords: x=480+0.45*960=912, y=270+0.40*540=486, w=96, h=108
            self.assertEqual(roi["bbox"], [912, 486, 96, 108])
            # Release snapshot must preserve the bright white microbe even if camera clears afterwards!
            cam.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            cap = auto._user_roi["capture_bgr"]
            self.assertGreater(int(np.max(cap[486:594, 912:1008])), 240)

    def test_empty_water_ghost_pruned_and_clump_rim_consolidated(self) -> None:
        """Missed empty-water ghost tracks must vanish within 3 misses, and static debris rim shimmer must not spawn 5 boxes."""
        from app.vision.tracker import MicrobeTracker, _confidence_color_bgr, _short_taxon_label, draw_tracking_overlay

        tr = MicrobeTracker(proc_width=640, min_area_px_full=40.0, diff_threshold=8)
        h, w = 360, 640
        bg = np.full((h, w, 3), 130, dtype=np.uint8)
        # Put a large static bright algal clump at (480, 220)
        cv2.circle(bg, (480, 220), 42, (245, 245, 245), -1)
        tr.process(bg, 0.0)

        # Swim a real organism cleanly across open water for 6 frames
        tracks = []
        for k in range(1, 7):
            f = bg.copy()
            cv2.circle(f, (120 + k * 14, 150), 9, (250, 250, 250), -1)
            tracks, _ = tr.process(f, k * 0.06)
        self.assertGreaterEqual(len(tracks), 1)
        self.assertGreaterEqual(tracks[0].confidence, 0.65)

        # Now organism vanishes -> empty water for 4 frames -> ghost box MUST be pruned!
        for k in range(7, 11):
            tracks, _ = tr.process(bg.copy(), k * 0.06)
        self.assertEqual(len(tracks), 0, f"Empty-water ghost track lingered: {tracks}")

        # Now shimmer 4 spots around the rim of the SAME large static clump -> at most 1 consolidated track!
        for k in range(11, 17):
            f = bg.copy()
            off = 1 if (k % 2 == 0) else -1
            for dx, dy in [(-38, 0), (38, 0), (0, -38), (0, 38)]:
                cv2.circle(f, (480 + dx, 220 + dy), 7, (250 if off > 0 else 190,) * 3, -1)
            tracks, _ = tr.process(f, k * 0.06)
        self.assertLessEqual(len(tracks), 1, f"Single static debris clump spawned {len(tracks)} boxes!")

        # Verify confidence gradient & compact labels + clean overlay render
        c_low = _confidence_color_bgr(0.38)
        c_high = _confidence_color_bgr(0.98)
        self.assertGreater(c_low[2], c_low[0], "Low confidence should be warm amber (R > B)")
        self.assertGreater(c_high[1], c_high[2], "High confidence should be emerald green (G > R)")
        self.assertEqual(_short_taxon_label("Amoeba / Crawler"), "Amoeba")
        ov = draw_tracking_overlay(bg, tracks, None, "observe", "OBSERVE", "=", False, 0.65)
        self.assertEqual(ov.shape, bg.shape)

    def test_mission_presets_z_profile_and_dive_boost(self) -> None:
        """Verify AI Mission presets persist & update controller state, Z-profile preserves narrow peaks, and ZFocusChaser scales dive steps."""
        from app.vision.autonomy import AutonomyController, MISSION_PRESETS

        class _StubCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False}

        class _StubSt:
            def get_status(self):
                return {
                    "connected": False,
                    "axes": [
                        {"name": "X", "online": False, "min_deg": None, "max_deg": None},
                        {"name": "Y", "online": False, "min_deg": None, "max_deg": None},
                        {"name": "Z", "online": False, "min_deg": None, "max_deg": None},
                    ],
                    "calibration": {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}},
                }
            def get_calibration(self): return self.get_status()["calibration"]

        with tempfile.TemporaryDirectory() as tmp:
            auto = AutonomyController(_StubCam(), _StubSt(), relay=None, catalog=EncounterCatalog(Path(tmp)))
            st = auto.set_mission(preset="macro_hunter")
            self.assertEqual(st["mission"]["preset"], "macro_hunter")
            self.assertEqual(st["mission"]["target_pref"], "big_fast")
            self.assertEqual(st["mission"]["z_strategy"], "dive_oof")
            self.assertGreaterEqual(st["mission"]["min_size_um"], 20.0)
            self.assertIn("z_layer_patrol", st["mission_presets"])

            # Verify Z-profile downsampler preserves narrow peak maximum!
            raw_samples = [(float(z), 2500.0 if abs(z - (-3420)) <= 2 else 30.0) for z in range(-3600, -3300, 1)]
            prof = AutonomyController._downsample_z_profile(raw_samples, max_pts=60)
            self.assertLessEqual(len(prof), 60)
            self.assertGreaterEqual(max(p[1] for p in prof), 2499.0)

            # Verify ZFocusChaser dive_boost scales soft acquisition step cleanly
            ch = ZFocusChaser(probe_deg_10x=3.0, min_probe_interval_s=0.0)
            for _ in range(3):
                dz = ch.step(50.0, "10x", 0.05, signed_dir_hint=-1, target_sharp=700.0, dive_boost=2.5)
            self.assertLess(dz, -8.0, f"Expected decisive downward dive step > 8 deg, got {dz}")

    def test_click_focus_detection_hits_box_and_locks_across_1080p_zoom(self) -> None:
        """Clicking inside a detected microbe's HUD box (including 1080p/Digital Zoom) must hit & lock that exact track."""
        from app.vision.autonomy import AutonomyController
        from app.vision.tracker import TrackedMicrobe

        class _ClickCam:
            def __init__(self):
                self.frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True}
            def get_latest_bgr(self): return 1, 0.0, self.frame

        class _ClickStage:
            def get_status(self):
                return {
                    "connected": False,
                    "axes": [
                        {"name": "X", "online": False, "homed": False, "min_deg": None, "max_deg": None},
                        {"name": "Y", "online": False, "homed": False, "min_deg": None, "max_deg": None},
                        {"name": "Z", "online": False, "homed": False, "min_deg": None, "max_deg": None},
                    ],
                    "calibration": {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}},
                }
            def get_calibration(self): return self.get_status()["calibration"]
            def get_positions_snapshot(self): return {"X": 0.0, "Y": 0.0, "Z": 0.0}

        with tempfile.TemporaryDirectory() as tmp:
            auto = AutonomyController(_ClickCam(), _ClickStage(), relay=None, catalog=EncounterCatalog(Path(tmp)))
            auto._last_view_rect = (0, 0, 1920, 1080)
            t1 = TrackedMicrobe(track_id=17, bbox=(900, 500, 120, 80), cx=960.0, cy=540.0, area_px=4200.0, focus_score=180.0, confidence=0.88)
            t2 = TrackedMicrobe(track_id=42, bbox=(200, 180, 60, 60), cx=230.0, cy=210.0, area_px=1200.0, focus_score=400.0, confidence=0.92)
            auto._tracks = [t1, t2]
            # Click dead-center of t1 (0.50, 0.50) -> must select track #17!
            res = auto.click_focus_detection(0.50, 0.50, auto_focus=False, track_xy=False)
            self.assertEqual(res["hit"], "track")
            self.assertEqual(res["track_id"], 17)
            self.assertEqual(auto._locked_id, 17)

    def test_zero_blindness_in_glide_pursuit_and_agile_kalman(self) -> None:
        """During xy_moving=True stage pans, locked fast swimmer must retain its track ID and stay locked within <15px."""
        import math
        from app.vision.tracker import MicrobeTracker

        tr = MicrobeTracker(proc_width=640, min_area_px_full=40.0, diff_threshold=8)
        h, w = 360, 640
        rng = np.random.default_rng(123)
        # Textured darkfield world larger than FOV so stage panning shifts background realistically
        world = np.full((h + 240, w + 240, 3), 24, dtype=np.uint8)
        for _ in range(90):
            wx, wy = int(rng.integers(20, w + 220)), int(rng.integers(20, h + 220))
            cv2.circle(world, (wx, wy), int(rng.integers(2, 5)), (95, 100, 105), -1)

        def _render(cam_x: float, cam_y: float, org_wx: float, org_wy: float) -> np.ndarray:
            ix, iy = int(round(cam_x)), int(round(cam_y))
            img = world[iy : iy + h, ix : ix + w].copy()
            ox = int(round(org_wx - cam_x))
            oy = int(round(org_wy - cam_y))
            cv2.ellipse(img, (ox, oy), (14, 7), 12.0, 0, 360, (245, 250, 255), -1)
            return img

        cam_x, cam_y = 100.0, 100.0
        org_x, org_y = 260.0, 260.0
        dt = 0.05  # 20 fps
        vx, vy = 220.0, 80.0  # fast swimmer (~234 px/s!)
        # 1) Stationary acquisition (5 frames) -> verify agile Kalman spins up velocity fast!
        tr.process(_render(cam_x, cam_y, org_x, org_y), 0.0)
        locked_id = None
        tracks = []
        for k in range(1, 6):
            org_x += vx * dt
            org_y += vy * dt
            tracks, _ = tr.process(_render(cam_x, cam_y, org_x, org_y), k * dt)
        self.assertGreaterEqual(len(tracks), 1)
        locked_id = tracks[0].track_id
        self.assertGreater(tracks[0].vx_px_s, 140.0, f"Agile Kalman velocity lagged: vx={tracks[0].vx_px_s:.1f}")

        # 2) Active high-speed stage pan chasing the swimmer (6 frames with xy_moving=True!)
        pan_vx, pan_vy = 200.0, 75.0
        for k in range(6, 12):
            cam_x += pan_vx * dt
            cam_y += pan_vy * dt
            org_x += vx * dt
            org_y += vy * dt
            # Stage moves (+pan_vx*dt, +pan_vy*dt) -> image background shifts (-pan_vx*dt, -pan_vy*dt)
            exp_shift = (-pan_vx * dt, -pan_vy * dt)
            tracks, m = tr.process(
                _render(cam_x, cam_y, org_x, org_y),
                k * dt,
                xy_moving=True,
                locked_id=locked_id,
                expected_shift_px=exp_shift,
            )
            self.assertEqual(m["suppressed"], "XY-CHASE", f"Expected XY-CHASE on frame {k}, got {m}")
            lt = next((t for t in tracks if t.track_id == locked_id), None)
            self.assertIsNotNone(lt, f"Lost locked track #{locked_id} during XY glide on frame {k}!")
            gt_x, gt_y = org_x - cam_x, org_y - cam_y
            err = math.hypot(lt.cx - gt_x, lt.cy - gt_y)
            self.assertLess(err, 15.0, f"In-glide tracking error too large on frame {k}: {err:.1f}px")

    def test_backlash_state_observer_streaming_and_hysteresis(self) -> None:
        """Backlash State Observer must add exact take-up on reversal, zero double-backlash while mid-deadband, and ignore sub-threshold noise."""
        from app.vision.autonomy import AutonomyController

        class _Cam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False}

        class _St:
            def get_status(self): return {"connected": False, "axes": [], "calibration": {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}}}
            def get_calibration(self): return self.get_status()["calibration"]

        with tempfile.TemporaryDirectory() as tmp:
            auto = AutonomyController(_Cam(), _St(), relay=None, catalog=EncounterCatalog(Path(tmp)))
            auto._xy_backlash_deg = {"X": 1.40, "Y": 1.00}
            # Engage + flank cleanly: motor moves 0 -> +2.0 -> slide = +1.30
            auto._sync_xy_slide_observer({"X": 0.0, "Y": 0.0}, 0.0)
            auto._sync_xy_slide_observer({"X": 2.0, "Y": 0.0}, 0.1)
            self.assertAlmostEqual(auto._xy_slide_pos["X"], 1.30, places=3)

            # 1) Same direction (+1.0 slide) -> exact +1.0 motor (zero extra backlash)
            dm_same = auto._slide_delta_to_motor_delta("X", 1.0, cur_motor=2.0, reverse_thresh=0.18)
            self.assertAlmostEqual(dm_same, 1.0, places=3)

            # 2) Tiny opposite noise (-0.10 < 0.18) -> 0.0 (no backlash chatter!)
            dm_noise = auto._slide_delta_to_motor_delta("X", -0.10, cur_motor=2.0, reverse_thresh=0.18)
            self.assertEqual(dm_noise, 0.0)

            # 3) Real reversal (-1.0 slide) -> motor must cross full 1.40 backlash + 1.0 = -2.40 -> goal = -0.40!
            dm_rev = auto._slide_delta_to_motor_delta("X", -1.0, cur_motor=2.0, reverse_thresh=0.18)
            self.assertAlmostEqual(dm_rev, -2.40, places=3)
            goal_motor = 2.0 + dm_rev  # -0.40

            # 4) 80ms later: motor moved halfway across deadband to +1.10 (slide still +1.30!), controller STILL asks for -1.0 slide!
            auto._sync_xy_slide_observer({"X": 1.10, "Y": 0.0}, 0.18)
            self.assertAlmostEqual(auto._xy_slide_pos["X"], 1.30, places=3)  # Slide didn't move inside deadband!
            dm_mid = auto._slide_delta_to_motor_delta("X", -1.0, cur_motor=1.10, reverse_thresh=0.18)
            self.assertAlmostEqual(1.10 + dm_mid, goal_motor, places=3, msg="Mid-reversal goal drifted (double-backlash or pullback)!")

    def test_xy_pan_blur_never_triggers_focus_zoom_and_missed_kalman_clamped(self) -> None:
        """XY pan motion blur (>50% sharpness drop) MUST NOT latch FOCUS/ZOOM, and missed tracks MUST damp & clamp in-frame."""
        from app.vision.tracker import MicrobeTracker, TrackedMicrobe

        tr = MicrobeTracker(proc_width=640, min_area_px_full=40.0, diff_threshold=8)
        h, w = 360, 640
        bg = np.full((h, w, 3), 24, dtype=np.uint8)
        rng = np.random.default_rng(77)
        for _ in range(70):
            cv2.circle(bg, (int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))), 3, (110, 110, 110), -1)

        tr.process(bg, 0.0)
        tracks = []
        for k in range(1, 5):
            f = bg.copy()
            cv2.circle(f, (200 + k * 14, 180), 9, (250, 250, 250), -1)
            tracks, _ = tr.process(f, k * 0.05)
        self.assertGreaterEqual(len(tracks), 1)
        tid = tracks[0].track_id

        # Simulate sharp-to-blurry XY pan frame (>60% sharpness drop with z_moving=False, xy_moving=True!)
        f_blur = bg.copy()
        cv2.circle(f_blur, (200 + 5 * 14, 180), 9, (250, 250, 250), -1)
        f_blur = cv2.GaussianBlur(f_blur, (7, 7), 2.5)
        tracks_pan, m_pan = tr.process(f_blur, 0.25, xy_moving=True, z_moving=False, locked_id=tid, expected_shift_px=(-12.0, 0.0))
        self.assertNotEqual(m_pan["suppressed"], "FOCUS/ZOOM", f"XY pan blur falsely latched FOCUS/ZOOM: {m_pan}")

        # Verify missed-frame Kalman velocity damping + hard sensor-bound clamping (never coasts to cx=3882!)
        tm = TrackedMicrobe(track_id=99, bbox=(600, 160, 30, 30), cx=615.0, cy=175.0, area_px=600.0, focus_score=500.0)
        tm._kf.statePost[2, 0] = 1800.0
        tm._kf.statePost[3, 0] = -1200.0
        for step_m in range(1, 10):
            tm.misses = step_m
            tm.predict(0.08, (0.0, 0.0), frame_shape=(h, w))
            self.assertGreaterEqual(tm.cx, 0.0)
            self.assertLessEqual(tm.cx, w - 1)
            self.assertGreaterEqual(tm.cy, 0.0)
            self.assertLessEqual(tm.cy, h - 1)
        self.assertLess(tm.speed_px_s, 20.0, f"Missed track velocity failed to damp: {tm.speed_px_s:.1f} px/s")

    def test_z_move_suppresses_xy_shift_and_razor_sharp_skips_z_probe(self) -> None:
        """Z-only focus moves must NEVER spoof XY-JOG shift teleports, and razor-sharp darkfield swimmers skip Z probes."""
        from app.vision.autonomy import ZFocusChaser
        from app.vision.tracker import MicrobeTracker

        tr = MicrobeTracker(proc_width=640, min_area_px_full=40.0, diff_threshold=8)
        h, w = 360, 640
        bg = np.full((h, w, 3), 24, dtype=np.uint8)
        rng = np.random.default_rng(108)
        for _ in range(70):
            cv2.circle(bg, (int(rng.integers(30, w - 30)), int(rng.integers(30, h - 30))), 4, (130, 130, 130), -1)
        tr.process(bg, 0.0)
        # Artificially shift frame by +30 px while declaring z_moving=True, xy_moving=False -> MUST report 0.0 XY shift!
        M = np.float32([[1, 0, 30], [0, 1, 15]])
        shifted = cv2.warpAffine(bg, M, (w, h))
        _tracks, m_z = tr.process(shifted, 0.05, xy_moving=False, z_moving=True)
        self.assertEqual(m_z["stage_shift_px"], [0.0, 0.0])
        self.assertNotEqual(m_z["suppressed"], "XY-JOG")

        # ZFocusChaser must NOT fire probes on already crisp darkfield targets (e.g. F=2,600 after 7,108),
        # while rescuing when a 12,000-peak swimmer genuinely dives blurry below 950 (e.g. F=650)!
        ch = ZFocusChaser(probe_deg_10x=0.85, min_probe_interval_s=0.0, z_backlash_deg=0.0, settle_hold_s=1.0)
        self.assertEqual(ch.step(7108.0, "10x", 0.05, target_sharp=700.0), 0.0)
        for _ in range(6):
            self.assertEqual(ch.step(2600.0, "10x", 0.05, target_sharp=700.0), 0.0)
        ch2 = ZFocusChaser(probe_deg_10x=0.85, min_probe_interval_s=0.0, z_backlash_deg=0.0, settle_hold_s=1.0)
        ch2.step(12000.0, "10x", 0.05, target_sharp=700.0)
        ch2.step(650.0, "10x", 0.05, target_sharp=700.0)
        ch2.step(650.0, "10x", 0.05, target_sharp=700.0)
        self.assertNotEqual(ch2.step(650.0, "10x", 0.05, target_sharp=700.0), 0.0)

        # Active track MUST update position, velocity, and world_hist cleanly during FOCUS/ZOOM without crashing!
        tr2 = MicrobeTracker(proc_width=640, min_area_px_full=40.0, diff_threshold=8)
        tr2.process(bg, 0.0)
        for k in range(1, 5):
            f = bg.copy()
            cv2.circle(f, (200 + k * 14, 180), 9, (250, 250, 250), -1)
            tracks_z, _ = tr2.process(f, k * 0.05)
        self.assertGreaterEqual(len(tracks_z), 1)
        f_z = bg.copy()
        cv2.circle(f_z, (200 + 5 * 14, 180), 9, (240, 240, 240), -1)
        tracks_after_z, m_fz = tr2.process(f_z, 0.25, xy_moving=False, z_moving=True, locked_id=tracks_z[0].track_id)
        self.assertEqual(m_fz["suppressed"], "FOCUS/ZOOM")
        self.assertGreaterEqual(len(tracks_after_z), 1)
        self.assertGreater(tracks_after_z[0].speed_px_s, 10.0)
        self.assertGreaterEqual(len(tracks_after_z[0].world_hist), 2)

    def test_recorder_high_speed_chase_scoring_and_tagging(self) -> None:
        """EncounterRecorder must credit active stage-pursuit frames and auto-tag high_speed_chase."""
        import tempfile
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            rec = EncounterRecorder(cat)
            frame = np.full((360, 640, 3), 24, dtype=np.uint8)
            cv2.circle(frame, (320, 180), 12, (245, 245, 245), -1)
            enc_id = rec.start((360, 640), fps=20.0, objective="10x", track_id=7, sharp_frame_thresh=700.0)
            for k in range(30):
                rec.write_frame(
                    frame,
                    {
                        "track_id": 7,
                        "bbox": [308, 168, 24, 24],
                        "focus_score": 4500.0,
                        "speed_um_s": 88.0,
                        "equiv_diam_um": 18.0,
                        "net_disp_um": 95.0,
                        "total_travel_um": 140.0,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "err_px": 45.0,
                        "frame_w": 640,
                    },
                    {"X": -50.0 + k * 0.14, "Y": -220.0 + k * 0.08, "Z": -3432.0},
                    scene_dict={"sharp_microbe_count": 2, "close_encounter": False, "turning_event": False},
                )
            res = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0)
            self.assertIsNotNone(res)
            self.assertFalse(res.get("discarded", False), f"Unexpected discard: {res}")
            self.assertIn("high_speed_chase", res.get("behavior_tags", []))
            self.assertIn("2x_in_focus", res.get("behavior_tags", []))
            self.assertGreaterEqual(res["quality_score"], 55.0)

    def test_autonomous_patrol_local_spiral_settle_and_z_preservation(self) -> None:
        """Autonomous patrol must NOT yank immediately, MUST wait for XY settle, start locally, and hold sharp Z."""
        from app.vision.autonomy import AutonomyController

        class _MockCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False, "fps": 25.0}

        class _MockStage:
            def get_status(self):
                return {
                    "connected": True,
                    "axes": [
                        {"name": "X", "online": True, "position_deg": -54.0, "min_deg": -117.6, "max_deg": -5.6},
                        {"name": "Y", "online": True, "position_deg": -220.0, "min_deg": -389.5, "max_deg": -93.9},
                        {"name": "Z", "online": True, "position_deg": -3431.5, "min_deg": -3858.0, "max_deg": -3280.0},
                    ],
                    "calibration": self.get_calibration(),
                }
            def get_calibration(self):
                return {
                    "active_objective": "10x",
                    "objectives": {
                        "10x": {
                            "um_per_px": 0.65,
                            "focus_band_deg": [-3523.8, -3379.5],
                        }
                    },
                }
            def get_positions_snapshot(self): return {"X": -54.0, "Y": -220.0, "Z": -3431.5}
            def set_pursuit_profiles(self, *a, **kw): pass

        class _MockRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            auto = AutonomyController(_MockCam(), _MockStage(), _MockRelay(), catalog=EncounterCatalog(Path(td)))
            auto.set_mode("autonomous", auto_record=True, z_chase_enabled=True)
            # First waypoint must be local (~9.5 deg hop from -54, -220), NOT 60 deg away at corner!
            self.assertGreater(len(auto._patrol_waypoints), 10)
            wx0, wy0 = auto._patrol_waypoints[0]
            self.assertLessEqual(abs(wx0 - (-54.0)), 12.0)
            self.assertLessEqual(abs(wy0 - (-220.0)), 12.0)
            # Must NOT fire immediately on frame 1 of entering autonomous!
            t0 = auto._last_patrol_step_mono
            self.assertIsNone(auto._step_autonomous_patrol_locked(t0 + 0.2, xy_moving=False, z_moving=False, frame_sharpness=1800.0))
            # Must NOT fire while stage is still moving!
            self.assertIsNone(auto._step_autonomous_patrol_locked(t0 + 10.0, xy_moving=True, z_moving=False, frame_sharpness=1800.0))
            # Must NOT fire until full stationary dwell AFTER _last_xy_moving_mono!
            auto._last_xy_moving_mono = t0 + 8.0
            self.assertIsNone(auto._step_autonomous_patrol_locked(t0 + 10.0, xy_moving=False, z_moving=False, frame_sharpness=1800.0))
            # Once settled past dwell on a sharp plane, returns (tx, ty, None) — NEVER blindly jumps Z into blur!
            cmd = auto._step_autonomous_patrol_locked(t0 + 13.0, xy_moving=False, z_moving=False, frame_sharpness=1800.0)
            self.assertIsNotNone(cmd)
            self.assertEqual(cmd[0], wx0)
            self.assertEqual(cmd[1], wy0)
            self.assertIsNone(cmd[2], f"Patrol must preserve sharp Z plane instead of blindly jumping to {cmd[2]}")
            auto.shutdown()

    def test_recorder_raw_bgr_preroll_and_unzoomed_still_crop(self) -> None:
        """EncounterRecorder must ingest raw HUD-free BGR pre-roll frames and preserve full-res still crop coords."""
        import time
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            rec = EncounterRecorder(cat)
            frame = np.full((360, 640, 3), 20, dtype=np.uint8)
            cv2.circle(frame, (320, 180), 14, (250, 250, 250), -1)
            preroll = [(time.time() - 0.1 * k, frame.copy()) for k in range(4)]
            # Video enhancer crops 2x (simulate digital zoom), while still enhancer stays full-res!
            rec.start(
                (360, 640),
                fps=20.0,
                objective="10x",
                track_id=9,
                preroll_frames=preroll,
                sharp_frame_thresh=700.0,
                enhance_fn=lambda img: img[90:270, 160:480],
                enhance_still_fn=lambda img: img,
            )
            for k in range(20):
                rec.write_frame(
                    frame,
                    {
                        "track_id": 9,
                        "bbox": [306, 166, 28, 28],
                        "focus_score": 5000.0,
                        "speed_um_s": 55.0,
                        "equiv_diam_um": 20.0,
                        "net_disp_um": 65.0,
                        "total_travel_um": 90.0,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                    },
                    {"X": -50.0, "Y": -220.0, "Z": -3431.0},
                )
            res = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0)
            self.assertIsNotNone(res)
            self.assertFalse(res.get("discarded", False))
            self.assertGreaterEqual(res["frame_count"], 24)
            crop = cv2.imread(res["best_crop_path"])
            self.assertIsNotNone(crop)
            self.assertGreater(int(np.max(crop)), 230)

    def test_recorder_stop_under_autonomy_lock_zero_deadlock(self) -> None:
        """Calling recorder.stop() while holding AutonomyController._lock MUST finish fast with valid WebM (no AB-BA deadlock!)."""
        import time
        from app.vision.autonomy import AutonomyController

        class _StubCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False, "fps": 20.0}

        class _StubStage:
            def get_status(self):
                return {"connected": False, "axes": [{"name": a, "online": False} for a in ("X", "Y", "Z")], "calibration": self.get_calibration()}
            def get_calibration(self):
                return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}}
            def get_positions_snapshot(self): return {"X": 0.0, "Y": 0.0, "Z": 0.0}

        class _StubRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            auto = AutonomyController(_StubCam(), _StubStage(), _StubRelay(), catalog=EncounterCatalog(Path(td)))
            auto._look_mode = "darkfield"
            auto._contrast_enhance = True
            frame = np.full((360, 640, 3), 24, dtype=np.uint8)
            cv2.circle(frame, (320, 180), 16, (250, 250, 250), -1)
            with auto._lock:
                auto.recorder.start(
                    (360, 640),
                    fps=20.0,
                    objective="10x",
                    track_id=12,
                    enhance_fn=auto._render_clip_frame_bgr,
                    enhance_still_fn=auto._enhance_clip_still_bgr,
                )
                for _ in range(18):
                    auto.recorder.write_frame(
                        frame,
                        {"track_id": 12, "bbox": [304, 164, 32, 32], "focus_score": 4000.0, "speed_um_s": 50.0, "equiv_diam_um": 20.0, "net_disp_um": 60.0, "total_travel_um": 80.0, "misses": 0, "suppressed": False, "border_clipped": False},
                        {"X": 0.0, "Y": 0.0, "Z": 0.0},
                    )
                t0 = time.monotonic()
                res = auto.recorder.stop(discard_if_poor=False)
                dt = time.monotonic() - t0
            self.assertLess(dt, 4.0, f"Deadlock detected! recorder.stop() took {dt:.2f}s under autonomy._lock")
            self.assertIsNotNone(res)
            cap = cv2.VideoCapture(res["video_path"])
            dec = 0
            while cap.read()[0]:
                dec += 1
            cap.release()
            self.assertEqual(dec, 18, f"WebM truncated! decoded {dec}/18 frames")

    def test_filmic_darkfield_zero_moat_and_tiny_speck_rejection(self) -> None:
        """Filmic darkfield must prevent 255 neon blowout & black moats, and recorder must reject <12um specks."""
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        # Bright glowing organism sitting on grey darkfield pedestal (140)
        raw = np.full((360, 640, 3), 140, dtype=np.uint8)
        cv2.circle(raw, (320, 180), 22, (250, 250, 250), -1)
        out = AutonomyController._enhance_frame_bgr(raw, look_mode="darkfield")
        # Zero highlight blowout (<248) AND no black moat ring around organism (annulus >= background floor - 3)
        self.assertLessEqual(int(out.max()), 248)
        ring_val = float(np.mean(out[145:155, 315:325]))
        far_val = float(np.mean(out[20:40, 20:40]))
        self.assertGreaterEqual(ring_val, far_val - 4.0, f"Black moat detected around bright organism: ring={ring_val:.1f} vs far={far_val:.1f}")

        # 6.7 um pinpoint speck MUST be discarded even at 25 um/s!
        with tempfile.TemporaryDirectory() as td:
            rec = EncounterRecorder(EncounterCatalog(data_dir=Path(td)))
            frame = np.full((360, 640, 3), 24, dtype=np.uint8)
            cv2.circle(frame, (320, 180), 4, (250, 250, 250), -1)
            rec.start((360, 640), fps=20.0, objective="10x", track_id=99, sharp_frame_thresh=700.0)
            for _ in range(30):
                rec.write_frame(
                    frame,
                    {"track_id": 99, "bbox": [316, 176, 8, 8], "focus_score": 15000.0, "speed_um_s": 25.0, "equiv_diam_um": 6.7, "net_disp_um": 60.0, "total_travel_um": 80.0, "misses": 0, "suppressed": False, "border_clipped": False},
                    {"X": 0.0, "Y": 0.0, "Z": 0.0},
                )
            res = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0)
            self.assertTrue(res.get("discarded"), f"Expected 6.7um pinpoint speck to be discarded, got: {res}")
            self.assertIn("tiny", str(res.get("reason", "")))

    def test_direct_1s_bg_subtraction_separates_static_debris_from_swimmer(self) -> None:
        """Direct 1s pixel-to-pixel rigid shift must mark oscillating debris is_static_bg=True and live swimmers False."""
        import math
        tr = MicrobeTracker(proc_width=640, min_area_px_full=35.0, diff_threshold=8)
        rng = np.random.default_rng(42)
        # Textured slide canvas with many rigid darkfield landmarks (larger than viewport for panning)
        canvas = np.full((520, 800, 3), 24, dtype=np.uint8)
        for _ in range(90):
            lx = int(rng.integers(30, 770))
            ly = int(rng.integers(30, 490))
            lr = int(rng.integers(3, 8))
            cv2.circle(canvas, (lx, ly), lr, (160, 165, 175), -1)
        # Prominent rigid debris piece at canvas (350, 260)
        cv2.ellipse(canvas, (350, 260), (14, 10), 20, 0, 360, (240, 240, 240), -1)

        # First 6 settled frames let the real swimmer acquire; then 22 frames of sinusoidal stage hunting (+/- 18px)!
        tracks = []
        lid = None
        for k in range(28):
            ts = k * 0.05
            ox = 80 if k < 6 else (80 + int(round(16.0 * math.sin((k - 6) * 0.35))))
            oy = 80 if k < 6 else (80 + int(round(18.0 * math.cos((k - 6) * 0.28) - 18.0)))
            frame = canvas[oy : oy + 360, ox : ox + 640].copy()
            # Real microbe swimming steadily (+7 px/frame right, +2 px/frame down in canvas world coords!)
            mx = 160 + k * 7 - ox
            my = 160 + k * 2 - oy
            cv2.circle(frame, (int(mx), int(my)), 10, (250, 248, 220), -1)
            tracks, _ = tr.process(frame, ts, xy_moving=(k >= 6), locked_id=lid)
            if lid is None and tracks:
                lid = tracks[0].track_id

        swimmers = [t for t in tracks if t.rel_disp_valid and not t.is_static_bg and t.rel_disp_1s_px >= 40.0]
        self.assertGreaterEqual(len(swimmers), 1, f"Real swimmer not detected with rel_disp_1s_px>=40: {[(t.track_id, t.rel_disp_1s_px, t.is_static_bg) for t in tracks]}")
        # Verify an injected rigid-debris track matching canvas (350, 260) gets flagged is_static_bg=True!
        from app.vision.tracker import TrackedMicrobe
        ox_end = 80 + int(round(16.0 * math.sin((27 - 6) * 0.35)))
        oy_end = 80 + int(round(18.0 * math.cos((27 - 6) * 0.28) - 18.0))
        debris_tr = TrackedMicrobe(track_id=999, bbox=(336 - ox_end, 250 - oy_end, 28, 20), cx=float(350 - ox_end), cy=float(260 - oy_end), area_px=440.0)
        for k in range(28):
            ox_k = 80 if k < 6 else (80 + int(round(16.0 * math.sin((k - 6) * 0.35))))
            oy_k = 80 if k < 6 else (80 + int(round(18.0 * math.cos((k - 6) * 0.28) - 18.0)))
            debris_tr.screen_hist.append((k * 0.05, float(350 - ox_k), float(260 - oy_k)))
        tr._tracks[999] = debris_tr
        tr._update_direct_bg_relative_motion(27 * 0.05, 640, 360)
        self.assertTrue(debris_tr.rel_disp_valid)
        self.assertTrue(debris_tr.is_static_bg, f"Rigid oscillating debris MUST be flagged static! rel_disp={debris_tr.rel_disp_1s_px:.1f}px")
        self.assertLess(debris_tr.rel_disp_1s_px, 6.0)

    def test_smoothness_grading_and_cinema_stabilizer_on_shaky_darkfield_webm(self) -> None:
        """Optical smoothness metric must penalize shaky footage, and cinema stabilizer must smooth it cleanly with zero black borders."""
        import math
        from app.vision.stabilizer import analyze_video_smoothness, stabilize_video_file

        rng = np.random.default_rng(123)
        # Rich darkfield slide canvas (textured landmarks + glowing microbe swimming smoothly)
        cw, ch = 900, 560
        w, h = 640, 360
        canvas = np.full((ch, cw, 3), 18, dtype=np.uint8)
        for _ in range(140):
            lx = int(rng.integers(25, cw - 25))
            ly = int(rng.integers(25, ch - 25))
            lr = int(rng.integers(2, 6))
            col = (int(rng.integers(90, 175)), int(rng.integers(100, 185)), int(rng.integers(110, 195)))
            cv2.circle(canvas, (lx, ly), lr, col, -1)

        with tempfile.TemporaryDirectory() as td:
            shaky_vp = Path(td) / "shaky.webm"
            smooth_vp = Path(td) / "smooth.webm"
            fourcc = cv2.VideoWriter_fourcc(*"VP80")
            ws = cv2.VideoWriter(str(shaky_vp), fourcc, 20.0, (w, h))
            wm = cv2.VideoWriter(str(smooth_vp), fourcc, 20.0, (w, h))
            n_frames = 44
            for k in range(n_frames):
                # Smooth steady pan vs jarring alternating stepper shake + backlash bounces!
                pan_x = 120.0 + k * 1.4
                pan_y = 95.0 + k * 0.6
                jitter_x = 16.0 * math.sin(k * 1.75) + (9.0 if (k % 2 == 0) else -9.0)
                jitter_y = 11.0 * math.cos(k * 1.55) + (-7.0 if (k % 3 == 0) else 5.0)
                sx = int(np.clip(round(pan_x + jitter_x), 0, cw - w))
                sy = int(np.clip(round(pan_y + jitter_y), 0, ch - h))
                mx = float(np.clip(pan_x, 0.0, cw - w))
                my = float(np.clip(pan_y, 0.0, ch - h))
                fr_s = canvas[sy : sy + h, sx : sx + w].copy()
                # Sub-pixel smooth pan simulates true smooth physical stage glide
                M_pan = np.array([[1.0, 0.0, -mx], [0.0, 1.0, -my]], dtype=np.float32)
                fr_m = cv2.warpAffine(canvas, M_pan, (w, h), flags=cv2.INTER_LINEAR)
                # Add bright swimming organism moving right in world space
                cv2.circle(fr_s, (int(220 + k * 4 - (sx - 120)), int(180 + k * 1 - (sy - 95))), 12, (245, 240, 210), -1)
                cv2.circle(fr_m, (int(220 + k * 4 - (mx - 120)), int(180 + k * 1 - (my - 95))), 12, (245, 240, 210), -1)
                ws.write(fr_s)
                wm.write(fr_m)
            ws.release()
            wm.release()

            m_smooth = analyze_video_smoothness(smooth_vp)
            m_shaky = analyze_video_smoothness(shaky_vp)
            self.assertGreaterEqual(m_smooth["smoothness_score"], 90.0, f"Smooth pan should score >=90, got {m_smooth}")
            self.assertLess(m_shaky["smoothness_score"], 60.0, f"Shaky clip should score <60, got {m_shaky}")

            st = stabilize_video_file(shaky_vp, smooth_sigma=8.0, max_crop_frac=0.075, trigger_below=86.0)
            self.assertTrue(st["stabilized"], f"Expected shaky clip to stabilize, got {st}")
            self.assertGreaterEqual(
                st["smoothness_after"],
                st["smoothness_before"] + 20.0,
                f"Expected >=+20 smoothness gain, got {st['smoothness_before']} -> {st['smoothness_after']}",
            )
            # Verify stabilized WebM decodes 100% of frames cleanly with zero black border bands
            cap = cv2.VideoCapture(str(shaky_vp))
            dec = 0
            border_mins = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                dec += 1
                border_mins.append(min(float(np.mean(fr[:6, :])), float(np.mean(fr[-6:, :])), float(np.mean(fr[:, :6])), float(np.mean(fr[:, -6:]))))
            cap.release()
            self.assertEqual(dec, n_frames, f"Stabilized WebM frame count mismatch: {dec}/{n_frames}")
            self.assertGreater(min(border_mins), 8.0, f"Black border artifact detected after stabilization: min border mean={min(border_mins):.1f}")

    def test_recorder_smoothness_penalty_and_fixed_zoom_during_recording(self) -> None:
        """Shaky clips must receive lower quality_score, catalog.stabilize_encounter must upgrade them, and zoom must stay locked while recording."""
        import math
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            rng = np.random.default_rng(7)
            canvas = np.full((520, 840, 3), 20, dtype=np.uint8)
            for _ in range(120):
                cv2.circle(canvas, (int(rng.integers(20, 820)), int(rng.integers(20, 500))), 4, (150, 160, 175), -1)

            def _record_one(shaky: bool) -> dict:
                rec = EncounterRecorder(cat)
                rec.start((360, 640), fps=20.0, objective="10x", track_id=5 if shaky else 6, sharp_frame_thresh=700.0)
                for k in range(32):
                    jx = (15.0 * math.sin(k * 1.8) + (10.0 if k % 2 == 0 else -10.0)) if shaky else 0.0
                    jy = (10.0 * math.cos(k * 1.6)) if shaky else 0.0
                    ox = int(np.clip(round(100 + k * 1.0 + jx), 0, 200))
                    oy = int(np.clip(round(80 + jy), 0, 160))
                    fr = canvas[oy : oy + 360, ox : ox + 640].copy()
                    cv2.circle(fr, (320, 180), 14, (245, 245, 225), -1)
                    rec.write_frame(
                        fr,
                        {
                            "track_id": 5 if shaky else 6,
                            "bbox": [306, 166, 28, 28],
                            "focus_score": 6000.0,
                            "speed_um_s": 40.0,
                            "equiv_diam_um": 22.0,
                            "net_disp_um": 55.0,
                            "total_travel_um": 80.0,
                            "misses": 0,
                            "suppressed": False,
                            "border_clipped": False,
                            "frame_w": 640,
                            "stage_shift_px": [jx, jy],
                        },
                        {"X": -50.0, "Y": -220.0, "Z": -3421.0},
                    )
                return rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0, auto_stabilize=False)

            r_smooth = _record_one(shaky=False)
            r_shaky = _record_one(shaky=True)
            self.assertFalse(r_smooth.get("discarded"))
            self.assertFalse(r_shaky.get("discarded"))
            self.assertGreater(r_smooth["smoothness_score"], r_shaky["smoothness_score"] + 25.0)
            self.assertGreater(r_smooth["quality_score"], r_shaky["quality_score"] + 10.0)

            # On-demand stabilization must improve smoothness_score, flip stabilized=True, and add "stabilized" tag
            st_res = cat.stabilize_encounter(r_shaky["id"], force=True)
            self.assertTrue(st_res["stabilizer"]["stabilized"])
            enc_after = st_res["encounter"]
            self.assertTrue(enc_after["stabilized"])
            self.assertGreater(enc_after["smoothness_score"], r_shaky["smoothness_score"] + 15.0)
            self.assertIn("stabilized", enc_after["behavior_tags"])

            # Verify _step_digital_zoom_rect freezes rock-solid during recording (zero zoom pumping!)
            class _MinCam:
                def set_overlay_renderer(self, fn): pass
                def get_status(self): return {"streaming": False}
            class _MinStage:
                def get_status(self): return {"connected": False, "axes": [], "calibration": {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}}}
                def get_calibration(self): return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}}
                def get_positions_snapshot(self): return {"X": 0.0, "Y": 0.0, "Z": 0.0}
            class _MinRelay:
                def get_status(self): return {"connected": False, "running": False}
            auto = AutonomyController(_MinCam(), _MinStage(), _MinRelay(), catalog=cat)
            auto._clip_locked_zoom = 1.50
            z1, x1, y1, cw1, ch1 = auto._step_digital_zoom_rect(1920, 1080, "auto", [], 1, None, recording=True)
            z2, x2, y2, cw2, ch2 = auto._step_digital_zoom_rect(1920, 1080, "auto", [], None, {"bbox": [100, 100, 60, 60]}, recording=True)
            self.assertAlmostEqual(z1, 1.50, places=3)
            self.assertEqual((z1, x1, y1, cw1, ch1), (z2, x2, y2, cw2, ch2))

    def test_habitat_aoi_camping_multiplane_and_dramatic_arrival_detector(self) -> None:
        """Habitat Watch must camp XY on debris habitats, step fine Z planes, skip empty water, and trigger on large dramatic arrivals."""
        import time
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog

        class _HabCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False}

        class _HabStage:
            def __init__(self):
                self.pos = {"X": -60.0, "Y": -206.0, "Z": -3427.0}
            def get_status(self):
                return {"connected": True, "axes": [{"name": a, "online": True, "position_deg": self.pos[a]} for a in ("X", "Y", "Z")], "calibration": self.get_calibration()}
            def get_calibration(self):
                return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}}
            def get_positions_snapshot(self): return dict(self.pos)

        class _HabRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            auto = AutonomyController(_HabCam(), _HabStage(), _HabRelay(), catalog=EncounterCatalog(Path(td)))
            auto.set_mission(preset="habitat")
            self.assertTrue(auto._mission.get("camp_xy"))

            # 1) Empty darkfield water -> NOT a rich AOI
            empty = np.full((360, 640, 3), 24, dtype=np.uint8)
            aoi_empty = auto._score_area_of_interest(empty, [], [], 0.65, "")
            self.assertFalse(aoi_empty["is_rich"], f"Empty water must not be rich AOI: {aoi_empty}")

            # 2) Sharp textured organic debris floc habitat -> RICH AOI!
            floc = empty.copy()
            cv2.circle(floc, (280, 175), 42, (145, 160, 175), -1)
            for dx, dy, r in [(-18, -10, 10), (14, 12, 12), (4, -18, 8), (-10, 16, 9)]:
                cv2.circle(floc, (280 + dx, 175 + dy), r, (220, 215, 195), 2)
            aoi_floc = auto._score_area_of_interest(floc, [], [], 0.65, "")
            self.assertTrue(aoi_floc["is_rich"], f"Focused debris floc MUST trigger rich AOI: {aoi_floc}")
            self.assertGreater(aoi_floc["score"], 30.0)

            # 3) Habitat Camp keeps XY parked (None, None) and steps fine Z plane (+5 deg) after 7.5s quiet!
            auto._patrol_waypoints = [(-50.0, -200.0), (-40.0, -200.0)]
            auto._patrol_anchor_z = -3427.0
            auto._aoi_info = aoi_floc
            t0 = time.monotonic()
            auto._last_patrol_step_mono = t0 - 10.0
            auto._last_xy_moving_mono = t0 - 10.0
            cmd0 = auto._step_autonomous_patrol_locked(t0, xy_moving=False, z_moving=False)
            self.assertIsNone(cmd0)
            self.assertEqual(auto._auto_state, "HABITAT-CAMP")
            cmd_z = auto._step_autonomous_patrol_locked(t0 + 8.0, xy_moving=False, z_moving=False)
            self.assertIsNotNone(cmd_z)
            self.assertIsNone(cmd_z[0], "Habitat Camp MUST keep X parked dead-still!")
            self.assertIsNone(cmd_z[1], "Habitat Camp MUST keep Y parked dead-still!")
            self.assertAlmostEqual(cmd_z[2], -3435.0, delta=0.2)

            # 4) Dramatic Large-Organism Arrival detector: warms up on parked floc (after Z-step settled >2.5s),
            #    rejects global light step, and fires cleanly when a large textured beast sweeps across the frame!
            auto._last_z_moving_mono = 0.0
            auto._camp_last_z_step_mono = 0.0
            for _ in range(14):
                ev = auto._update_dramatic_scene_change(floc, settled_frames=12, xy_moving=False, z_moving=False, suppressed="", um_per_px=0.65)
                self.assertFalse(ev["active"])
            # Global lamp brightness jump (+35 everywhere) must NOT false-trigger!
            bright_jump = np.clip(floc.astype(np.int16) + 35, 0, 255).astype(np.uint8)
            ev_jump = auto._update_dramatic_scene_change(bright_jump, settled_frames=12, xy_moving=False, z_moving=False, suppressed="", um_per_px=0.65)
            self.assertFalse(ev_jump["active"])
            # Re-warm baseline on floc, then introduce a large textured organism (~4% of screen)!
            for _ in range(14):
                auto._update_dramatic_scene_change(floc, settled_frames=12, xy_moving=False, z_moving=False, suppressed="", um_per_px=0.65)
            beast = floc.copy()
            cv2.ellipse(beast, (470, 210), (72, 34), 15, 0, 360, (225, 220, 190), -1)
            cv2.ellipse(beast, (470, 210), (54, 20), 15, 0, 360, (85, 95, 110), 3)
            ev_beast = auto._update_dramatic_scene_change(beast, settled_frames=12, xy_moving=False, z_moving=False, suppressed="", um_per_px=0.65)
            self.assertTrue(ev_beast["active"], f"Large dramatic organism arrival MUST trigger! got {ev_beast}")
            self.assertGreaterEqual(ev_beast["max_blob_pct"], 1.8)
            self.assertIsNotNone(ev_beast["bbox"])

    def test_body_diameter_displacement_gate_rejects_shimmering_static_floc(self) -> None:
        """A 45um static debris floc wobbling 35um (<1.65x body diameter) MUST be auto-discarded, while a real 22um swimmer moving 55um saves."""
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            frame = np.full((360, 640, 3), 24, dtype=np.uint8)
            cv2.circle(frame, (320, 180), 22, (210, 215, 220), -1)

            # 1) Shimmering 45um static floc: net_disp=35um (< 1.65*45 = 74.25um) -> MUST DISCARD!
            rec1 = EncounterRecorder(cat)
            rec1.start((360, 640), fps=20.0, objective="10x", track_id=175, sharp_frame_thresh=700.0)
            for _ in range(28):
                rec1.write_frame(
                    frame,
                    {
                        "track_id": 175, "bbox": [298, 158, 44, 44], "focus_score": 25000.0,
                        "speed_um_s": 55.0, "equiv_diam_um": 45.0, "net_disp_um": 35.0,
                        "total_travel_um": 140.0, "misses": 0, "suppressed": False, "border_clipped": False,
                    },
                    {"X": -60.5, "Y": -206.1, "Z": -3426.0},
                )
            res1 = rec1.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0)
            self.assertTrue(res1.get("discarded"), f"Shimmering 45um floc (disp=35um) MUST be discarded! got {res1}")

            # 2) Genuine 22um swimmer: net_disp=55um (>= 1.65*22 = 36.3um) -> MUST SAVE!
            rec2 = EncounterRecorder(cat)
            rec2.start((360, 640), fps=20.0, objective="10x", track_id=78, sharp_frame_thresh=700.0)
            for _ in range(28):
                rec2.write_frame(
                    frame,
                    {
                        "track_id": 78, "bbox": [309, 169, 22, 22], "focus_score": 12000.0,
                        "speed_um_s": 42.0, "equiv_diam_um": 22.0, "net_disp_um": 55.0,
                        "total_travel_um": 85.0, "misses": 0, "suppressed": False, "border_clipped": False,
                    },
                    {"X": -60.5, "Y": -206.1, "Z": -3426.0},
                )
            res2 = rec2.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0)
            self.assertFalse(res2.get("discarded"), f"Genuine 22um swimmer (disp=55um) MUST save! got {res2}")

    def test_grab_to_pan_xy_digital_zoom_backlash_and_limits(self) -> None:
        """Grab-to-Pan XY must map rotated screen drags + digital zoom + backlash take-up + soft-limit clamping accurately."""
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog

        class _PanCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True}

        class _PanStage:
            def __init__(self):
                self.pos = {"X": -60.0, "Y": -200.0, "Z": -3426.0}
                self.moves = []
            def get_status(self):
                return {
                    "connected": True,
                    "axes": [
                        {"name": "X", "online": True, "position_deg": self.pos["X"], "min_deg": -115.0, "max_deg": -5.0, "homed": True},
                        {"name": "Y", "online": True, "position_deg": self.pos["Y"], "min_deg": -380.0, "max_deg": -90.0, "homed": True},
                        {"name": "Z", "online": True, "position_deg": self.pos["Z"], "min_deg": -3800.0, "max_deg": -3200.0, "homed": True},
                    ],
                    "calibration": self.get_calibration(),
                }
            def get_calibration(self):
                return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65, "deg_per_px_matrix": [[0.0, -0.005], [0.005, 0.0]]}}}
            def get_positions_snapshot(self): return dict(self.pos)
            def move_abs(self, axis, target):
                self.pos[axis] = float(target)
                self.moves.append((axis, float(target)))

        class _PanRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            st = _PanStage()
            auto = AutonomyController(_PanCam(), st, _PanRelay(), catalog=EncounterCatalog(Path(td)))
            auto._last_frame_w = 1920
            auto._last_frame_h = 1080
            # At 2.0x digital zoom (vw = 960), dragging +0.25 screen right -> cam_dx_1280 = +0.25*960/1.5 = +160px
            # slide_delta = mat @ [-160, 0] -> dX = 0, dY = -0.80 deg!
            auto._last_view_rect = (480, 270, 960, 540)
            res = auto.pan_by_screen_delta(dx_norm=0.25, dy_norm=0.0, backlash_comp=False)
            self.assertTrue(res["moved"])
            self.assertAlmostEqual(res["dy_deg"], -0.80, places=2)
            self.assertAlmostEqual(res["dx_deg"], 0.0, places=2)
            # Soft-limit clamping: dragging hard toward X=-5 limit must never exceed -5.0
            st.pos["X"] = -6.0
            res_lim = auto.pan_by_screen_delta(dx_norm=0.0, dy_norm=1.0, backlash_comp=False)
            self.assertLessEqual(res_lim["target_x"], -5.0)

    def test_rotated_camera_ncc_stitch_hotspot_finder_and_dead_tail_trimmer(self) -> None:
        """Rotated-camera stitcher NCC must lock overlaps, hotspot finder must rank debris floc #1, and dead-tail trimmer must trim empty exit tails."""
        from app.vision.stabilizer import trim_dead_ends
        from app.vision.stitcher import SlideMosaicScanner, stitch_grid_tiles

        # 1) Rotated-camera 2x1 stitcher NCC alignment (nom_dy = -160 px camera rotation!)
        rng = np.random.default_rng(11)
        big = np.full((600, 1200, 3), 24, dtype=np.uint8)
        for _ in range(180):
            cv2.circle(big, (int(rng.integers(20, 1180)), int(rng.integers(20, 580))), int(rng.integers(3, 10)), (170, 185, 200), -1)
        t0 = big[200:560, 40:680].copy()
        # True placement of tile 1 is (+480, -140) -> add +18px encoder error so NCC must actually lock & correct it!
        t1 = big[60:420, 520:1160].copy()
        tiles = [
            {"image": t0, "grid_r": 0, "grid_c": 0, "nom_px_x": 0.0, "nom_px_y": 200.0, "x_deg": -60.0, "y_deg": -210.0, "z_deg": -3426.0, "sharpness": 500.0},
            {"image": t1, "grid_r": 0, "grid_c": 1, "nom_px_x": 498.0, "nom_px_y": 54.0, "x_deg": -60.0, "y_deg": -205.0, "z_deg": -3426.0, "sharpness": 500.0},
        ]
        _canvas, meta = stitch_grid_tiles(tiles, 640, 360, overlap_frac=0.25, refine_phase=True)
        self.assertGreaterEqual(meta["aligned_tiles"], 1, f"Rotated-camera NCC failed to lock overlap! meta={meta}")

        # 2) Fast tile habitat score ranks crisp floc tile far above empty darkfield water AND rejects darkfield air bubbles!
        empty = np.full((360, 640, 3), 55, dtype=np.uint8)
        floc = empty.copy()
        cv2.circle(floc, (320, 180), 40, (130, 150, 175), -1)
        cv2.circle(floc, (315, 175), 18, (185, 180, 165), 3)
        bubble = empty.copy()
        cv2.circle(bubble, (320, 180), 85, (6, 6, 6), 24)
        cv2.circle(bubble, (320, 180), 82, (245, 245, 240), 4)
        self.assertFalse(SlideMosaicScanner._is_bubble_contaminated(floc))
        self.assertTrue(SlideMosaicScanner._is_bubble_contaminated(bubble))
        aoi_e, _ce, _se = SlideMosaicScanner._fast_tile_habitat_score(empty)
        aoi_f, _cf, _sf = SlideMosaicScanner._fast_tile_habitat_score(floc)
        aoi_b, _cb, _sb = SlideMosaicScanner._fast_tile_habitat_score(bubble)
        self.assertLess(aoi_e, 5.0)
        self.assertGreater(aoi_f, 45.0)
        self.assertEqual(aoi_b, 0.0, f"Bubble-contaminated tile must score 0.0 AOI, got {aoi_b}")

        # 3) Dead-tail trimmer trims 25 empty trailing frames while preserving sharp active frames
        frames = [floc.copy() for _ in range(70)] + [empty.copy() for _ in range(25)]
        trimmed, h_t, t_t = trim_dead_ends(frames, fps=20.0, min_keep_s=2.5)
        self.assertEqual(h_t, 0)
        self.assertGreaterEqual(t_t, 15, f"Expected >=15 dead trailing frames trimmed, got {t_t}")
        self.assertGreaterEqual(len(trimmed), 65)

    def test_stitcher_v2_serpentine_parity_bubble_flatfield_and_upright_derotation(self) -> None:
        """Stitcher v2 must solve global serpentine even/odd row parity, avoid lifting bubble tiles into gray blocks, and upright-derotate tilted grids."""
        import math
        from app.vision.stitcher import stitch_grid_tiles

        # 1) Global serpentine parity test: 4 rows x 3 cols with +44px alternating odd-row horizontal backlash error!
        rng = np.random.default_rng(99)
        big = np.full((1200, 1800, 3), 56, dtype=np.uint8)
        for _ in range(420):
            cx, cy = int(rng.integers(30, 1770)), int(rng.integers(30, 1170))
            cv2.circle(big, (cx, cy), int(rng.integers(3, 9)), (150, 175, 195), -1)
        tw, th = 320, 180
        sx, sy = 240, 130
        tiles_serp = []
        for r in range(4):
            for c in range(3):
                true_x = 120 + c * sx
                true_y = 80 + r * sy
                # Inject +44px alternating odd-row nominal error (classic bidirectional sawtooth!)
                nom_x = float(true_x + (44 if (r % 2 == 1) else 0))
                nom_y = float(true_y)
                tiles_serp.append({
                    "image": big[true_y : true_y + th, true_x : true_x + tw].copy(),
                    "grid_r": r, "grid_c": c,
                    "nom_px_x": nom_x, "nom_px_y": nom_y,
                    "x_deg": float(r), "y_deg": float(c), "z_deg": -3410.0,
                })
        _cv_s, meta_s = stitch_grid_tiles(tiles_serp, tw, th, overlap_frac=0.25, refine_phase=True)
        par_x = float(meta_s["serpentine_parity_px"][0])
        self.assertAlmostEqual(abs(par_x), 44.0, delta=6.0, msg=f"Serpentine parity solver missed 44px sawtooth: {meta_s['serpentine_parity_px']}")

        # 2) Bubble-immune flat-field: tile with large dark bubble interior MUST NOT get lifted +24 gray levels!
        tiles_bub = []
        for r in range(3):
            for c in range(3):
                img = np.full((180, 320, 3), 56, dtype=np.uint8)
                if r == 1 and c == 1:
                    cv2.circle(img, (160, 90), 72, (6, 6, 6), -1)  # giant pitch-black bubble interior
                tiles_bub.append({
                    "image": img, "grid_r": r, "grid_c": c,
                    "nom_px_x": float(c * 240), "nom_px_y": float(r * 130),
                    "x_deg": float(r), "y_deg": float(c), "z_deg": -3410.0,
                })
        cv_b, _ = stitch_grid_tiles(tiles_bub, 320, 180, overlap_frac=0.25, refine_phase=False)
        # Corner of the bubble tile (outside bubble circle) must match clean water ~56 (NOT lifted to 80!)
        corner_of_bub_tile = float(np.mean(cv_b[145:165, 255:275]))
        clean_water = float(np.mean(cv_b[30:50, 30:50]))
        self.assertLess(abs(corner_of_bub_tile - clean_water), 4.0, f"Bubble tile lifted into gray block! bub={corner_of_bub_tile:.1f} vs water={clean_water:.1f}")

        # 3) Upright de-rotation: 10.5 deg tilted 3x3 grid must auto-derotate cleanly!
        ang = math.radians(-10.5)
        tiles_rot = []
        for r in range(3):
            for c in range(3):
                nx = c * 240 * math.cos(ang) - r * 130 * math.sin(ang)
                ny = c * 240 * math.sin(ang) + r * 130 * math.cos(ang)
                tiles_rot.append({
                    "image": np.full((180, 320, 3), 56, dtype=np.uint8),
                    "grid_r": r, "grid_c": c,
                    "nom_px_x": float(nx), "nom_px_y": float(ny),
                    "x_deg": float(r), "y_deg": float(c), "z_deg": -3410.0,
                })
        _cv_r, meta_r = stitch_grid_tiles(tiles_rot, 320, 180, overlap_frac=0.25, refine_phase=False)
        self.assertAlmostEqual(abs(meta_r["rotation_deg"]), 10.5, delta=0.5, msg=f"Expected ~10.5 deg de-rotation, got {meta_r['rotation_deg']}")

    def test_stitcher_v21_sparse_darkfield_parity_and_low_med_bubble_rejection(self) -> None:
        """Stitcher v2.1 sharpness-ranked parity solver must lock large shifts on sparse darkfield slides and reject low-pedestal darkfield bubbles."""
        from app.vision.stitcher import SlideMosaicScanner, stitch_grid_tiles

        # 1) Sparse darkfield slide (most tiles empty, only middle columns textured) with +136px alternating-row shift!
        rng = np.random.default_rng(77)
        big = np.full((1100, 3200, 3), 38, dtype=np.uint8)
        for _ in range(360):
            cx, cy = int(rng.integers(1100, 1950)), int(rng.integers(60, 1040))
            cv2.circle(big, (cx, cy), int(rng.integers(3, 11)), (165, 195, 220), -1)
        tw, th = 640, 360
        sx, sy = 480, 260
        tiles = []
        for r in range(4):
            for c in range(5):
                true_x = 180 + c * sx
                true_y = 40 + r * sy
                tile_im = big[true_y : true_y + th, true_x : true_x + tw].copy()
                # Inject +136px odd-row parity shift AND realistic per-tile sharpness metadata
                nom_x = float(true_x + (136 if (r % 2 == 1) else 0))
                sh = float(np.var(cv2.Laplacian(cv2.cvtColor(tile_im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)))
                tiles.append({
                    "image": tile_im,
                    "grid_r": r, "grid_c": c,
                    "nom_px_x": nom_x, "nom_px_y": float(true_y),
                    "x_deg": float(r), "y_deg": float(c), "z_deg": -3418.0,
                    "sharpness": sh,
                })
        _cv, meta = stitch_grid_tiles(tiles, tw, th, overlap_frac=0.25, refine_phase=True)
        par_x = float(meta["serpentine_parity_px"][0])
        self.assertAlmostEqual(abs(par_x), 136.0, delta=8.0, msg=f"Sparse darkfield parity solver missed 136px shift: {meta['serpentine_parity_px']}")

        # 2) Realistic physical darkfield (med=38): bubble with dark shadow (18) + rim glare (185) MUST reject, while floc passes!
        raw_df_floc = np.full((360, 640, 3), 38, dtype=np.uint8)
        cv2.circle(raw_df_floc, (320, 180), 34, (120, 138, 152), -1)
        cv2.circle(raw_df_floc, (315, 175), 14, (150, 160, 155), 2)
        raw_df_bub = np.full((360, 640, 3), 38, dtype=np.uint8)
        cv2.circle(raw_df_bub, (320, 180), 90, (16, 16, 16), 28)
        cv2.circle(raw_df_bub, (320, 180), 84, (195, 195, 185), 5)
        self.assertFalse(SlideMosaicScanner._is_bubble_contaminated(raw_df_floc))
        self.assertTrue(SlideMosaicScanner._is_bubble_contaminated(raw_df_bub))

        # 3) Halo-free darkfield post-filter: pitch-black air bubble MUST NOT create a glowing gray halo in adjacent water!
        from app.vision.autonomy import AutonomyController
        raw_scene = np.full((360, 640, 3), 38, dtype=np.uint8)
        cv2.circle(raw_scene, (320, 180), 65, (6, 6, 6), -1)  # pitch-black bubble
        df_out = AutonomyController._enhance_frame_bgr(raw_scene, look_mode="darkfield")
        ring_adjacent = float(np.mean(df_out[170:190, 392:412]))  # right next to dark bubble edge
        far_water = float(np.mean(df_out[20:40, 20:40]))          # far open water
        self.assertLess(abs(ring_adjacent - far_water), 4.0, f"Dark bubble caused gray halo! adj={ring_adjacent:.1f} vs far={far_water:.1f}")

    def test_stitcher_v5_ransac_focus_vollath_and_clean_mosaic_darkfield(self) -> None:
        """Stitcher v5 RANSAC focus surface must reject empty-water Z outliers, Vollath F4 must peak on sharp biology,
        and large-mosaic darkfield must erase open-water tile pedestal residuals while keeping organisms crisp."""
        from app.vision.autonomy import AutonomyController
        from app.vision.stitcher import compute_vollath_f4_bio, fit_ransac_focus_surface

        # 1) RANSAC focus plane: 8 true anchors on tilted slide Z = -0.32*X + 0.04*Y - 3380 + 3 corrupted outliers (+35/-40 deg)
        true_a, true_b, true_c = -0.32, 0.04, -3380.0
        anchors = []
        for x_v in (-95.0, -60.0, -25.0):
            for y_v in (-330.0, -240.0, -150.0):
                anchors.append((x_v, y_v, true_a * x_v + true_b * y_v + true_c))
        # Corrupt 3 anchors like empty-water/bubble Z hijacks (+28, -38, +42 deg)
        anchors[1] = (anchors[1][0], anchors[1][1], anchors[1][2] + 28.0)
        anchors[4] = (anchors[4][0], anchors[4][1], anchors[4][2] - 38.0)
        anchors[7] = (anchors[7][0], anchors[7][1], anchors[7][2] + 42.0)

        plane, inliers = fit_ransac_focus_surface(anchors, inlier_tol_deg=8.0)
        self.assertIsNotNone(plane)
        self.assertEqual(len(inliers), 6)
        self.assertNotIn(1, inliers)
        self.assertNotIn(4, inliers)
        self.assertNotIn(7, inliers)
        self.assertAlmostEqual(plane[0], true_a, delta=0.02)
        self.assertAlmostEqual(plane[1], true_b, delta=0.02)
        # Predict lower-slide Row 28 (-91, -289) within < 1.0 deg of ground truth!
        z_pred = plane[0] * (-91.0) + plane[1] * (-289.0) + plane[2]
        z_true = true_a * (-91.0) + true_b * (-289.0) + true_c
        self.assertAlmostEqual(z_pred, z_true, delta=1.0)

        # 2) Vollath F4 bio sharpness: sharp biological scene >> blurred scene >> flat noise!
        rng = np.random.default_rng(123)
        noise_bg = np.clip(40.0 + rng.normal(0.0, 1.8, (360, 640, 3)), 0, 255).astype(np.uint8)
        sharp_bio = noise_bg.copy()
        for cx, cy in ((200, 140), (310, 180), (420, 210), (260, 230), (360, 120)):
            cv2.circle(sharp_bio, (cx, cy), 4, (145, 165, 130), -1)
            cv2.circle(sharp_bio, (cx + 7, cy - 3), 2, (170, 175, 150), -1)
        blur_bio = cv2.GaussianBlur(sharp_bio, (15, 15), 4.0)
        f4_sharp = compute_vollath_f4_bio(sharp_bio)
        f4_blur = compute_vollath_f4_bio(blur_bio)
        f4_noise = compute_vollath_f4_bio(noise_bg)
        self.assertGreater(f4_sharp, f4_blur * 2.5, f"Vollath F4 did not separate sharp ({f4_sharp:.3f}) vs blur ({f4_blur:.3f})")
        self.assertGreater(f4_sharp, max(0.25, f4_noise * 4.0), f"Vollath F4 too weak over noise: {f4_sharp:.3f} vs {f4_noise:.3f}")

        # 3) Large stitched mosaic (>=2500 px) darkfield polish: subtle +/-2.5 gray-level tile checkerboard MUST vanish
        #    while glowing biological flocs stay crisp & vibrant!
        mosaic_raw = np.full((1400, 2600, 3), 40, dtype=np.uint8)
        # Inject faint +/-2.5 gray-level tile-boundary checkerboard typical of lower-right slide vignetting
        for r_b in range(0, 1400, 200):
            for c_b in range(0, 2600, 260):
                if ((r_b // 200) + (c_b // 260)) % 2 == 0:
                    mosaic_raw[r_b : r_b + 200, c_b : c_b + 260] = 43
                else:
                    mosaic_raw[r_b : r_b + 200, c_b : c_b + 260] = 38
        # Add a biological floc in the center
        cv2.circle(mosaic_raw, (1300, 700), 18, (140, 175, 150), -1)
        df_mosaic = AutonomyController._enhance_frame_bgr(mosaic_raw, look_mode="darkfield")
        open_water_std = float(np.std(df_mosaic[50:550, 50:750]))
        floc_peak = float(np.max(df_mosaic[680:720, 1280:1320]))
        self.assertLess(open_water_std, 1.5, f"Open-water darkfield checkerboard persisted! std={open_water_std:.2f}")
        self.assertGreater(floc_peak, 140.0, f"Biological floc dimmed too much in mosaic darkfield: peak={floc_peak:.1f}")

    def test_zdive_lucky_focus_and_motion_gated_edf_photo_mode(self) -> None:
        """Z-Dive Photo Mode must fuse multi-depth static organisms into all-in-focus EDF while motion-gating fast swimmers to zero ghost trails."""
        import json
        from app.vision.photo_capture import PhotoCapturer, fuse_motion_gated_edf

        # Synthesize a 7-slice Z-dive burst:
        # - Left diatom cluster sharp at slice 1 (z = -6 deg), blurred elsewhere
        # - Right algal floc sharp at slice 5 (z = +6 deg), blurred elsewhere
        # - Fast bright swimmer darts across the center ONLY in slice 2 (must NOT ghost into EDF!)
        z_degs = [-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0]
        frames = []
        base_left = np.full((240, 420, 3), 38, dtype=np.uint8)
        for dx, dy in ((-12, -8), (0, 0), (14, 6), (-6, 12), (8, -10)):
            cv2.circle(base_left, (105 + dx, 120 + dy), 4, (175, 205, 190), -1)
        base_right = np.full((240, 420, 3), 38, dtype=np.uint8)
        for dx, dy in ((-14, -6), (2, 4), (16, -8), (-4, 14), (10, 10)):
            cv2.circle(base_right, (315 + dx, 120 + dy), 4, (145, 195, 225), -1)

        for idx, zv in enumerate(z_degs):
            sig_l = max(0.01, abs(zv - (-6.0)) * 0.85)
            sig_r = max(0.01, abs(zv - 6.0) * 0.85)
            l_img = cv2.GaussianBlur(base_left, (0, 0), sig_l) if sig_l > 0.4 else base_left.copy()
            r_img = cv2.GaussianBlur(base_right, (0, 0), sig_r) if sig_r > 0.4 else base_right.copy()
            frm = np.clip(l_img.astype(np.int16) + r_img.astype(np.int16) - 38, 0, 255).astype(np.uint8)
            # Fast transient swimmer present ONLY at slice 2 in the middle (210, 120)
            if idx == 2:
                cv2.circle(frm, (210, 120), 7, (220, 230, 210), -1)
            frames.append(frm)

        best_raw, edf_raw, metrics = fuse_motion_gated_edf(frames, z_degs, objective="10x")
        self.assertEqual(metrics["n_frames"], 7)
        self.assertAlmostEqual(metrics["z_span_deg"], 18.0, delta=0.1)
        # EDF must keep BOTH left & right depth clusters sharper than the single Lucky frame!
        lap_edf_l = float(np.var(cv2.Laplacian(cv2.cvtColor(edf_raw[85:155, 65:145], cv2.COLOR_BGR2GRAY), cv2.CV_32F)))
        lap_edf_r = float(np.var(cv2.Laplacian(cv2.cvtColor(edf_raw[85:155, 275:355], cv2.COLOR_BGR2GRAY), cv2.CV_32F)))
        self.assertGreater(lap_edf_l, 80.0, f"Left depth cluster blurred in EDF: {lap_edf_l:.1f}")
        self.assertGreater(lap_edf_r, 80.0, f"Right depth cluster blurred in EDF: {lap_edf_r:.1f}")
        # Fast transient swimmer at (210, 120) from non-best slice 2 must be motion-gated away (no ghost blob!)
        swimmer_center_val = float(np.mean(edf_raw[116:124, 206:214]))
        self.assertLess(swimmer_center_val, 85.0, f"Transient fast swimmer ghosted into EDF! val={swimmer_center_val:.1f}")

        # Verify PhotoCapturer lazy post-filter rendering & clean delete
        with tempfile.TemporaryDirectory() as tmp:
            pc = PhotoCapturer(camera=None, stage=None, autonomy=None, photos_dir=Path(tmp))
            pid = "photo_test_001"
            pdir = Path(tmp) / pid
            pdir.mkdir(parents=True)
            cv2.imwrite(str(pdir / "photo_best_raw.jpg"), best_raw)
            cv2.imwrite(str(pdir / "photo_edf_raw.jpg"), edf_raw)
            (pdir / "meta.json").write_text(json.dumps({"id": pid, "default_look": "darkfield", **metrics}), encoding="utf-8")
            self.assertEqual(len(pc.list_photos()), 1)
            for look in ("raw", "darkfield", "dic"):
                p_img = pc.get_photo_image_path(pid, variant="edf", look=look)
                self.assertIsNotNone(p_img)
                self.assertTrue(p_img.exists())
            self.assertTrue(pc.delete_photo(pid))
            self.assertEqual(len(pc.list_photos()), 0)

    def test_stitcher_v6_basic_2comp_air_wave_flatfield(self) -> None:
        """Stitcher v6 BaSiC 2-component continuous projection must cancel same-median TIR air-bubble waves directly in RAW."""
        import math
        from app.vision.stitcher import stitch_grid_tiles

        tw, th = 240, 140
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        water_ramp = 39.0 + 2.5 * ((xx / tw) - 0.5) * 2.0
        # Strong dry-glass TIR puck-rib wave centered around the EXACT SAME median (39.0) as water!
        air_wave = 10.0 * np.sin(2.0 * math.pi * (yy / th)) * np.cos(math.pi * ((xx / tw) - 0.5))
        tiles = []
        step_x, step_y = tw * 0.78, th * 0.78
        for r in range(6):
            for c in range(6):
                # Center 3x3 block simulates an air-bubble interior (same median=39, strong TIR wave!)
                is_air = (1 <= r <= 3) and (2 <= c <= 4)
                img = np.clip(water_ramp + (air_wave if is_air else 0.0), 0, 255).astype(np.uint8)
                bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                tiles.append({
                    "image": bgr, "grid_r": r, "grid_c": c,
                    "nom_px_x": float(c * step_x), "nom_px_y": float(r * step_y),
                    "x_deg": float(r), "y_deg": float(c), "z_deg": -3320.0,
                })
        canvas, _meta = stitch_grid_tiles(tiles, tw, th, overlap_frac=0.22, refine_phase=False)
        # Interior of air-bubble region must be dramatically flattened (std < 2.2 vs ~6.5 unflattened wave!)
        air_region = canvas[int(step_y * 1.4):int(step_y * 3.4), int(step_x * 2.4):int(step_x * 4.4), 0].astype(np.float32)
        self.assertLess(float(np.std(air_region)), 2.2, f"Same-median air TIR wave leaked into RAW! std={float(np.std(air_region)):.2f}")

    def test_pre_save_rigid_alignment_rejects_z_shift_static_debris_and_keeps_swimmer(self) -> None:
        """verify_clip_living_motion must reject static glowing debris shifted rigidly by 4-5% while keeping real swimmers."""
        from app.vision.recorder import verify_clip_living_motion

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Static debris scene with a 24px (5%) rigid jump mid-clip (simulating 10x Z-step parallax!)
            p_static = Path(tmp) / "static_shift.mp4"
            wr = cv2.VideoWriter(str(p_static), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (480, 270))
            base = np.zeros((270, 480, 3), dtype=np.uint8)
            cv2.circle(base, (220, 135), 18, (140, 165, 200), -1)
            cv2.circle(base, (238, 128), 10, (190, 205, 220), -1)
            cv2.circle(base, (120, 95), 7, (120, 150, 170), -1)
            for k in range(24):
                dx = 22 if k >= 10 else 0
                M = np.float32([[1, 0, dx], [0, 1, 0]])
                wr.write(cv2.warpAffine(base, M, (480, 270)))
            wr.release()
            living_s, ncc_s, blob_s = verify_clip_living_motion(p_static)
            self.assertFalse(living_s, f"Static Z-shifted debris was NOT rejected! ncc={ncc_s}, blob={blob_s}")

            # 2) Real swimming ciliate moving across the exact same static debris + 5% rigid jump -> MUST KEEP!
            p_live = Path(tmp) / "live_swimmer.mp4"
            wr2 = cv2.VideoWriter(str(p_live), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (480, 270))
            for k in range(24):
                dx = 22 if k >= 10 else 0
                M = np.float32([[1, 0, dx], [0, 1, 0]])
                frm = cv2.warpAffine(base, M, (480, 270))
                # Swimming ciliate gliding 95px diagonally independent of background!
                cv2.ellipse(frm, (140 + k * 5 + dx, 185 - k * 3), (12, 6), -25, 0, 360, (215, 230, 240), -1)
                wr2.write(frm)
            wr2.release()
            living_l, ncc_l, blob_l = verify_clip_living_motion(p_live)
            self.assertTrue(living_l, f"Genuine swimming microbe was wrongly discarded! ncc={ncc_l}, blob={blob_l}")

            # 3) Fast transient swimmer that enters & exits before 82% (only visible at 50% midpoint) -> MUST KEEP!
            p_mid = Path(tmp) / "mid_pass.mp4"
            wr3 = cv2.VideoWriter(str(p_mid), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (480, 270))
            for k in range(30):
                frm = base.copy()
                if 10 <= k <= 20:
                    cv2.ellipse(frm, (180 + (k - 10) * 14, 170), (13, 6), 0, 0, 360, (220, 235, 245), -1)
                wr3.write(frm)
            wr3.release()
            living_m, ncc_m, blob_m = verify_clip_living_motion(p_mid)
            self.assertTrue(living_m, f"Fast midpoint-pass swimmer was wrongly rejected! ncc={ncc_m}, blob={blob_m}")

    def test_smoothness_penalizes_single_snap_jump_and_preserves_smooth_pan(self) -> None:
        """compute_smoothness_metrics must expose a single 45px Z-parallax snap jump (S < 75) while keeping constant pans >= 98."""
        from app.vision.stabilizer import compute_smoothness_metrics

        # Smooth constant-velocity cinema pan (6 px/frame every frame) -> near 100!
        pan_dx = np.full(80, 6.0, dtype=np.float64)
        pan_dy = np.full(80, -2.0, dtype=np.float64)
        m_pan = compute_smoothness_metrics(pan_dx, pan_dy, frame_w=1280)
        self.assertGreaterEqual(m_pan["smoothness_score"], 98.0, f"Smooth pan wrongly penalized: {m_pan}")

        # 149 dead-still frames + ONE single 45px sudden snap jump (classic Z-step parallax!)
        jump_dx = np.zeros(150, dtype=np.float64)
        jump_dy = np.zeros(150, dtype=np.float64)
        jump_dx[50] = 45.0
        m_jump = compute_smoothness_metrics(jump_dx, jump_dy, frame_w=1280)
        self.assertLess(m_jump["smoothness_score"], 75.0, f"Single 45px snap jump fooled smoothness metric! {m_jump}")
        self.assertGreaterEqual(m_jump["max_jerk_px"], 40.0)

    def test_clip_engine_v2_hd720_encoding_and_habitat_z_freeze(self) -> None:
        """Clip Engine v2 must encode 1080p inputs at crisp 1280x720 HD and freeze Habitat Z-steps when a mover is active."""
        import time
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        # 1) Verify 1080p -> 1280x720 HD clip encoding
        with tempfile.TemporaryDirectory() as td:
            rec = EncounterRecorder(EncounterCatalog(data_dir=Path(td)))
            frame1080 = np.full((1080, 1920, 3), 16, dtype=np.uint8)
            cv2.circle(frame1080, (960, 540), 28, (235, 225, 180), -1)
            rec.start((1080, 1920), fps=20.0, objective="10x", track_id=42, sharp_frame_thresh=700.0)
            for _ in range(16):
                rec.write_frame(
                    frame1080,
                    {"track_id": 42, "bbox": [932, 512, 56, 56], "focus_score": 5000.0, "speed_um_s": 50.0, "equiv_diam_um": 24.0, "net_disp_um": 65.0, "total_travel_um": 90.0, "misses": 0, "suppressed": False, "border_clipped": False},
                    {"X": -50.0, "Y": -220.0, "Z": -3325.0},
                )
            res = rec.stop(discard_if_poor=False, auto_stabilize=False)
            self.assertIsNotNone(res)
            cap = cv2.VideoCapture(res["video_path"])
            ok, fr = cap.read()
            cap.release()
            self.assertTrue(ok and fr is not None)
            self.assertEqual((fr.shape[1], fr.shape[0]), (1280, 720), f"Expected 1280x720 HD clip, got {fr.shape}")

        # 2) Verify Habitat Camp freezes Z-step whenever a living mover was recently seen (<6.0s)
        class _MockCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False, "fps": 20.0}

        class _MockStage:
            def get_status(self):
                return {
                    "connected": True,
                    "axes": [
                        {"name": "X", "online": True, "position_deg": -54.0, "min_deg": -117.6, "max_deg": -5.6},
                        {"name": "Y", "online": True, "position_deg": -220.0, "min_deg": -389.5, "max_deg": -93.9},
                        {"name": "Z", "online": True, "position_deg": -3325.0, "min_deg": -3858.0, "max_deg": -3280.0},
                    ],
                    "calibration": self.get_calibration(),
                }
            def get_calibration(self):
                return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65, "focus_band_deg": [-3400.0, -3290.0]}}}
            def get_positions_snapshot(self): return {"X": -54.0, "Y": -220.0, "Z": -3325.0}
            def set_pursuit_profiles(self, *a, **kw): pass

        class _MockRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            auto = AutonomyController(_MockCam(), _MockStage(), _MockRelay(), catalog=EncounterCatalog(Path(td)))
            auto.set_mission(preset="habitat", mode="autonomous")
            t0 = time.monotonic()
            auto._camp_started_mono = t0 - 12.0
            auto._camp_last_z_step_mono = t0 - 12.0
            auto._camp_last_activity_mono = t0 - 1.0
            auto._camp_last_mover_mono = t0 - 1.5  # Living mover active 1.5s ago!
            auto._patrol_anchor_z = -3325.0
            auto._aoi_info = {"score": 70.0, "is_rich": True, "clump_pct": 3.0, "structure_sharp": 50.0, "active_n": 1}
            # MUST NOT step Z while a living mover was active 1.5s ago!
            cmd_active = auto._step_autonomous_patrol_locked(t0, xy_moving=False, z_moving=False, frame_sharpness=1800.0)
            self.assertIsNone(cmd_active, f"Habitat Camp stepped Z while a live mover was active! cmd={cmd_active}")
            # Once quiet for >= 6.5s with >= 8.5s since last Z-step, stepping Z is allowed & updates _last_z_moving_mono!
            auto._camp_last_mover_mono = t0 - 7.0
            cmd_quiet = auto._step_autonomous_patrol_locked(t0, xy_moving=False, z_moving=False, frame_sharpness=1800.0)
            self.assertIsNotNone(cmd_quiet)
            self.assertIsNotNone(cmd_quiet[2])
            self.assertGreaterEqual(auto._last_z_moving_mono, t0)
            auto.shutdown()

    def test_ai_control_subscriber_overlay_and_fine_focus_polish(self) -> None:
        """AI control changes must notify SSE subscribers immediately, render live overlay banner in autonomous/focus, and fine_focus_polish must nail parabolic peak."""
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog

        class _MockCam:
            def __init__(self, stage_ref):
                self._stage = stage_ref
                self._seq = 0
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True, "fps": 25.0}
            def wait_for_bgr_frame(self, last_seq, timeout_s=0.35):
                self._seq += 1
                z = float(self._stage._z)
                # Sharp synthetic biological texture peaking sharply at Z = -3192.4 deg!
                dz = abs(z - (-3192.4))
                img = np.full((360, 640, 3), 18, dtype=np.uint8)
                for cx, cy, r in ((210, 140, 14), (320, 180, 18), (430, 210, 12), (280, 240, 10)):
                    cv2.circle(img, (cx, cy), r, (220, 200, 160), -1)
                    cv2.circle(img, (cx + 4, cy - 3), max(2, r // 3), (60, 90, 70), -1)
                if dz > 0.35:
                    sig = min(9.0, dz * 1.15)
                    img = cv2.GaussianBlur(img, (0, 0), sig)
                return self._seq, float(self._seq) * 0.04, img

        class _MockStage:
            def __init__(self):
                self._z = -3194.0
            def get_status(self):
                return {
                    "connected": True,
                    "axes": [
                        {"name": "X", "online": True, "moving": False, "position_deg": -20.0, "min_deg": -117.0, "max_deg": -5.0},
                        {"name": "Y", "online": True, "moving": False, "position_deg": -310.0, "min_deg": -389.0, "max_deg": -93.0},
                        {"name": "Z", "online": True, "moving": False, "position_deg": self._z, "min_deg": -3858.0, "max_deg": -2850.0},
                    ],
                    "calibration": self.get_calibration(),
                }
            def get_calibration(self):
                return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65, "focus_band_deg": [-3379.0, -3189.0]}}}
            def get_positions_snapshot(self): return {"X": -20.0, "Y": -310.0, "Z": self._z}
            def move_abs(self, axis, target_deg):
                if axis == "Z":
                    self._z = float(target_deg)
            def set_pursuit_profiles(self, *a, **kw): pass

        class _MockRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            st = _MockStage()
            cam = _MockCam(st)
            auto = AutonomyController(cam, st, _MockRelay(), catalog=EncounterCatalog(Path(td)))
            hits = []
            auto.subscribe(lambda: hits.append(1))
            auto.set_ai_control(True, "Test Task")
            auto.set_ai_control(False)
            self.assertGreaterEqual(len(hits), 2, "Autonomy subscriber must fire on set_ai_control toggle")

            # Live overlay banner MUST appear in autonomous mode even if ai_control.active is False!
            auto._mode = "autonomous"
            auto._ai_control_active = False
            auto._overlay_enabled = True
            auto._contrast_enhance = False
            auto._look_mode = "raw"
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            ov = auto._render_overlay_hook(blank)
            # Top-center banner region must be non-black!
            self.assertGreater(int(ov[8:34, 240:400].max()), 80, "AI IN CONTROL banner missing in autonomous overlay!")

            # Fine Focus Polish must converge within +-0.7 deg of true synthetic peak (-3192.4)
            res = auto.fine_focus_polish(span_deg=3.2, step_deg=0.8)
            self.assertTrue(res["ok"])
            self.assertAlmostEqual(res["z_deg"], -3192.4, delta=0.75, msg=f"Fine focus missed peak -3192.4: {res}")
            auto.shutdown()

    def test_sharp_swimmer_with_habitat_outro_not_discarded_as_blurry(self) -> None:
        """A razor-sharp fast swimmer (18/18 valid frames sharp, F=12000) followed by 35 peaceful outro frames MUST NOT be discarded as soft/blurry."""
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            rec = EncounterRecorder(EncounterCatalog(data_dir=Path(td)))
            base = np.full((270, 480, 3), 12, dtype=np.uint8)
            rec.start((270, 480), fps=20.0, objective="10x", track_id=77, sharp_frame_thresh=1400.0)
            for k in range(18):
                fr = base.copy()
                cv2.ellipse(fr, (120 + k * 14, 135), (14, 7), 0, 0, 360, (230, 225, 190), -1)
                rec.write_frame(
                    fr,
                    {
                        "track_id": 77,
                        "bbox": [106 + k * 14, 128, 28, 14],
                        "focus_score": 12000.0,
                        "speed_um_s": 140.0,
                        "equiv_diam_um": 22.0,
                        "net_disp_um": 85.0,
                        "total_travel_um": 95.0,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "is_static_bg": False,
                    },
                    {"X": -10.0, "Y": -340.0, "Z": -3199.0},
                    scene_dict={"sharp_microbe_count": 1, "habitat_camp": True},
                )
            # 12 peaceful habitat outro frames (0.6s) after swimmer exits (track_dict=None)
            for _ in range(12):
                rec.write_frame(base, None, {"X": -10.0, "Y": -340.0, "Z": -3199.0}, scene_dict={"sharp_microbe_count": 0, "habitat_camp": True})
            res = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=1800.0, min_med_focus=1050.0, auto_stabilize=False)
            self.assertIsNotNone(res)
            self.assertFalse(res.get("discarded", False), f"Razor-sharp swimmer with outro wrongly discarded: {res}")
            self.assertGreater(res.get("quality_score", 0.0), 40.0)

    def test_post_stabilize_violent_shake_reject_gate(self) -> None:
        """EncounterRecorder must auto-discard clips that remain violently shaky (maxStep > 26px / S < 52) after stabilization."""
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            rec = EncounterRecorder(EncounterCatalog(data_dir=Path(td)))
            bg = np.zeros((270, 480, 3), dtype=np.uint8)
            rng = np.random.default_rng(7)
            for _ in range(45):
                cv2.circle(bg, (int(rng.integers(30, 450)), int(rng.integers(25, 245))), int(rng.integers(4, 11)), (165, 175, 195), -1)
            rec.start((270, 480), fps=20.0, objective="10x", track_id=88, sharp_frame_thresh=700.0)
            for k in range(36):
                # Violent oscillating 55px earthquake stage shake every 3 frames!
                sx = 55 if ((k // 3) % 2 == 1) else -55
                M = np.float32([[1, 0, sx], [0, 1, 0]])
                fr = cv2.warpAffine(bg, M, (480, 270), borderMode=cv2.BORDER_WRAP)
                cv2.ellipse(fr, (160 + k * 4, 135), (12, 6), 0, 0, 360, (240, 235, 200), -1)
                rec.write_frame(
                    fr,
                    {
                        "track_id": 88,
                        "bbox": [148 + k * 4, 129, 24, 12],
                        "focus_score": 8000.0,
                        "speed_um_s": 90.0,
                        "equiv_diam_um": 24.0,
                        "net_disp_um": 85.0,
                        "total_travel_um": 110.0,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "is_static_bg": False,
                    },
                    {"X": -10.0 + (k * 0.1), "Y": -315.0, "Z": -3195.0},
                )
            res = rec.stop(discard_if_poor=True, min_duration_s=0.0, min_peak_focus=950.0, min_med_focus=540.0, auto_stabilize=True)
            self.assertIsNotNone(res)
            self.assertTrue(res.get("discarded", False), f"Violently shaking clip was NOT discarded: {res}")
            self.assertIn("shake", str(res.get("reason", "")))

    def test_subject_centered_frozen_telephoto_crop_centers_offaxis_organism(self) -> None:
        """_render_clip_frame_bgr with fixed_cx/fixed_cy must center an off-axis organism cleanly in 1280x720 with zero drift."""
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog

        class _StubCam:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": False, "fps": 20.0}
        class _StubStage:
            def get_status(self): return {"connected": False, "axes": [], "calibration": self.get_calibration()}
            def get_calibration(self): return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.65}}}
            def get_positions_snapshot(self): return {"X": 0.0, "Y": 0.0, "Z": 0.0}
        class _StubRelay:
            def get_status(self): return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            auto = AutonomyController(_StubCam(), _StubStage(), _StubRelay(), catalog=EncounterCatalog(Path(td)))
            # Bright organism sitting far right-bottom at (1540, 760) in 1920x1080 (would be CLIPPED by 0.5 center 1.5x crop!)
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            cv2.circle(img, (1540, 760), 28, (250, 240, 180), -1)
            out = auto._render_clip_frame_bgr(img, fixed_zoom=1.5, fixed_look="raw", fixed_cx=1540 / 1920.0, fixed_cy=760 / 1080.0)
            self.assertEqual((out.shape[1], out.shape[0]), (1280, 720))
            # Organism must be completely unclipped and bright inside the central interior of the 1280x720 output!
            ys, xs = np.where(out[:, :, 0] > 200)
            self.assertGreater(len(xs), 1500)
            self.assertGreater(float(np.min(xs)), 40.0)
            self.assertLess(float(np.max(xs)), 1240.0)
            self.assertGreater(float(np.min(ys)), 40.0)
            self.assertLess(float(np.max(ys)), 680.0)
            auto.shutdown()

    def test_verify_clip_living_motion_rejects_static_vp80_webm_and_accepts_swimmer(self) -> None:
        """Sequential VP80 WebM decoder must reject static debris flocs (no CAP_PROP_FRAME_COUNT fail-open) and accept real swimmers."""
        from app.vision.recorder import verify_clip_living_motion

        rng = np.random.default_rng(42)
        bg = np.full((360, 640, 3), 12, dtype=np.uint8)
        for _ in range(30):
            cv2.circle(bg, (int(rng.integers(50, 590)), int(rng.integers(50, 310))), int(rng.integers(6, 22)), (190, 200, 215), -1)

        with tempfile.TemporaryDirectory() as td:
            p_static = Path(td) / "static.webm"
            vw = cv2.VideoWriter(str(p_static), cv2.VideoWriter_fourcc(*"VP80"), 20.0, (640, 360))
            for k in range(50):
                # Tiny sub-pixel shimmer on static floc (like t810!)
                fr = bg.copy()
                if k % 2 == 0:
                    cv2.circle(fr, (320, 180), 2, (235, 240, 250), -1)
                vw.write(fr)
            vw.release()
            ok_s, ncc_s, blob_s = verify_clip_living_motion(p_static)
            self.assertFalse(ok_s, f"Static VP80 debris clip MUST be rejected: ncc={ncc_s}, blob={blob_s}")

            p_live = Path(td) / "live.webm"
            vw2 = cv2.VideoWriter(str(p_live), cv2.VideoWriter_fourcc(*"VP80"), 20.0, (640, 360))
            for k in range(50):
                fr = bg.copy()
                # Real 30um organism swimming smoothly across center
                cx = int(120 + k * 7)
                cy = int(180 + int(22 * np.sin(k * 0.25)))
                cv2.ellipse(fr, (cx, cy), (18, 9), 12, 0, 360, (245, 240, 210), -1)
                vw2.write(fr)
            vw2.release()
            ok_l, ncc_l, blob_l = verify_clip_living_motion(p_live)
            self.assertTrue(ok_l, f"Real living swimmer VP80 clip MUST be accepted: ncc={ncc_l}, blob={blob_l}")
            self.assertGreater(blob_l, 80)

    def test_cinema_polish_tripod_trims_reframes_and_rejects_static_tail(self) -> None:
        """Cinema Auto-Director must trim empty intro/frozen tail, center off-axis swimmer at 1.5-2.35x, and reject 1s fly-by+static debris."""
        from app.vision.stabilizer import cinema_polish_tripod_clip

        rng = np.random.default_rng(19)
        bg = np.full((1080, 1920, 3), 10, dtype=np.uint8)
        for _ in range(55):
            cv2.circle(bg, (int(rng.integers(60, 1860)), int(rng.integers(60, 1020))), int(rng.integers(4, 16)), (170, 178, 192), -1)

        with tempfile.TemporaryDirectory() as td:
            # Case 1: Off-axis swimmer in lower-right quadrant with 1.5s empty intro + 3.5s active sharp swim + 1.5s empty tail!
            raw_good = Path(td) / "raw_good.avi"
            out_good = Path(td) / "good.webm"
            bf_p = Path(td) / "best_frame.jpg"
            bc_p = Path(td) / "best_crop.jpg"
            vw = cv2.VideoWriter(str(raw_good), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(130):  # 6.5s raw (frames 0..29 empty, 30..99 active sharp swim, 100..129 empty)
                fr = bg.copy()
                if 30 <= k <= 99:
                    t = k - 30
                    cx = int(1260 + t * 4.5)
                    cy = int(680 + int(65 * np.sin(t * 0.08)))
                    cv2.ellipse(fr, (cx, cy), (34, 18), 18, 0, 360, (225, 220, 175), -1)
                    cv2.circle(fr, (cx - 8, cy), 6, (95, 110, 80), -1)  # internal vacuole detail!
                vw.write(fr)
            vw.release()

            res = cinema_polish_tripod_clip(raw_good, out_good, best_frame_path=bf_p, best_crop_path=bc_p, min_active_s=2.6)
            self.assertTrue(res.get("ok"), f"Good off-axis swimmer must pass cinema polish: {res}")
            self.assertTrue(out_good.exists() and out_good.stat().st_size > 1000)
            self.assertTrue(bf_p.exists() and bc_p.exists())
            # Must trim off the ~3.0s of empty head + tail (6.5s raw -> ~3.5s trimmed!)
            self.assertGreaterEqual(res["trimmed_duration_s"], 3.0)
            self.assertLessEqual(res["trimmed_duration_s"], 4.0)
            self.assertGreaterEqual(res["cinema_zoom"], 1.25)
            self.assertLessEqual(res["cinema_zoom"], 1.46)
            self.assertGreaterEqual(res["smoothness_after"], 95.0)
            self.assertGreaterEqual(res["active_frac"], 0.90)

            # Case 2: Classic static-debris dead-tail clip (1.0s brief fly-by + 4.5s frozen bright static debris -> MUST REJECT!)
            raw_bad = Path(td) / "raw_bad.avi"
            out_bad = Path(td) / "bad.webm"
            vw2 = cv2.VideoWriter(str(raw_bad), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(110):
                fr = bg.copy()
                if 15 <= k <= 34:  # only 1.0s fly-by
                    cv2.ellipse(fr, (700 + (k - 15) * 14, 520), (26, 14), 0, 0, 360, (235, 230, 190), -1)
                vw2.write(fr)
            vw2.release()

            res2 = cinema_polish_tripod_clip(raw_bad, out_bad, min_active_s=2.6)
            self.assertFalse(res2.get("ok"), f"1s fly-by + 4.5s static debris MUST be rejected: {res2}")

            # Case 3: Biofilm grazer lingering near one spot for 65% of the clip (p50 median would erase it, p15 MUST preserve it!)
            raw_graze = Path(td) / "raw_graze.avi"
            out_graze = Path(td) / "graze.webm"
            vw3 = cv2.VideoWriter(str(raw_graze), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(100):  # 5.0s: approaches 0..29, grazes gently 30..99 around (900, 520)
                fr = bg.copy()
                if k < 30:
                    cx, cy = int(680 + k * 7.2), int(480 + k * 1.3)
                else:
                    t = k - 30
                    cx = int(900 + int(12 * np.sin(t * 0.25)))
                    cy = int(520 + int(8 * np.cos(t * 0.22)))
                cv2.ellipse(fr, (cx, cy), (30, 16), 8, 0, 360, (220, 215, 165), -1)
                cv2.circle(fr, (cx - 6, cy), 5, (85, 95, 70), -1)
                vw3.write(fr)
            vw3.release()

            res3 = cinema_polish_tripod_clip(raw_graze, out_graze, min_active_s=2.6)
            self.assertTrue(res3.get("ok"), f"Biofilm grazer lingering 65% of clip MUST be preserved by p15 bg: {res3}")
            self.assertGreaterEqual(res3["trimmed_duration_s"], 4.0)

            # Case 4: Two competing organisms in opposite corners alternating in area (Wave 11 regression!)
            # MUST link single continuous subject and lock dead-still tripod_fixed (S=100.0, 0.0px drift, zero whip-pan!)
            raw_dual = Path(td) / "raw_dual.avi"
            out_dual = Path(td) / "dual.webm"
            vw4 = cv2.VideoWriter(str(raw_dual), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(85):  # 4.25s with 2 competing swimmers in opposite quadrants
                fr = bg.copy()
                # Organism A (top-left, size breathes gently)
                ax, ay = int(260 + k * 3.8), int(230 + int(30 * np.sin(k * 0.12)))
                ra = 34 if (k % 6) < 3 else 30
                cv2.ellipse(fr, (ax, ay), (ra, 18), 10, 0, 360, (170, 235, 165), -1)
                cv2.circle(fr, (ax - 6, ay), 6, (70, 125, 65), -1)
                # Organism B (bottom-right, size alternates oppositely!)
                bx, by = int(1360 + k * 3.4), int(790 - int(28 * np.cos(k * 0.11)))
                rb = 30 if (k % 6) < 3 else 35
                cv2.ellipse(fr, (bx, by), (rb, 17), -12, 0, 360, (235, 225, 175), -1)
                cv2.circle(fr, (bx + 5, by), 5, (90, 95, 70), -1)
                vw4.write(fr)
            vw4.release()

            res4 = cinema_polish_tripod_clip(raw_dual, out_dual, min_active_s=2.6)
            self.assertTrue(res4.get("ok"), f"Dual opposite-corner organisms must isolate 1 clean subject: {res4}")
            self.assertEqual(res4.get("cinema_mode"), "tripod_fixed")
            self.assertEqual(res4.get("smoothness_after"), 100.0)
            self.assertEqual(res4.get("max_step_px"), 0.0)
            self.assertGreaterEqual(res4.get("cinema_zoom", 0.0), 1.25)
            self.assertLessEqual(res4.get("cinema_zoom", 0.0), 1.46)
            self.assertGreaterEqual(res4.get("anchor_hits", 0), 5)

            # Case 5: Wave 12 regression — (a) wobbling stationary floc MUST be rejected (t1469),
            # and (b) dim/empty first half + brief flash MUST be rejected (t2405)!
            raw_wobble = Path(td) / "raw_wobble.avi"
            out_wobble = Path(td) / "wobble.webm"
            vw5 = cv2.VideoWriter(str(raw_wobble), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(85):
                fr = bg.copy()
                wx = int(920 + int(9 * np.sin(k * 0.4)))
                wy = int(520 + int(6 * np.cos(k * 0.35)))
                cv2.ellipse(fr, (wx, wy), (28, 18), 0, 0, 360, (165, 175, 160), -1)
                vw5.write(fr)
            vw5.release()
            res5 = cinema_polish_tripod_clip(raw_wobble, out_wobble, min_active_s=2.6)
            self.assertFalse(res5.get("ok"), f"Wobbling stationary floc MUST be rejected: {res5}")

            raw_flash = Path(td) / "raw_flash.avi"
            out_flash = Path(td) / "flash.webm"
            vw6 = cv2.VideoWriter(str(raw_flash), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(70):
                fr = bg.copy()
                # Dim out-of-focus smudge for frames 0..42, sharp flash only at 43..52 and 60..68!
                cx_f, cy_f = int(700 + k * 5), int(480 + k * 2)
                if k < 43:
                    cv2.circle(fr, (cx_f, cy_f), 20, (24, 26, 22), -1)
                elif 43 <= k <= 52 or 60 <= k <= 68:
                    cv2.ellipse(fr, (cx_f, cy_f), (32, 16), 0, 0, 360, (220, 230, 175), -1)
                vw6.write(fr)
            vw6.release()
            res6 = cinema_polish_tripod_clip(raw_flash, out_flash, min_active_s=2.6)
            self.assertFalse(res6.get("ok"), f"Empty/dim lead-in + Z-dropout flash MUST be rejected: {res6}")

    def test_unified_video_quality_regrader_and_catalog_regrade(self) -> None:
        """Verify grade_clip_video_quality ranks crisp darkfield/brightfield >> blurry >> static/empty and regrade_all preserves annotations."""
        from app.vision.stabilizer import grade_clip_video_quality

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Crisp moving darkfield multi-cell colony (1280x720, 60 frames = 3.0s)
            df_good = td_p / "df_good.avi"
            vw = cv2.VideoWriter(str(df_good), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1280, 720))
            for k in range(60):
                fr = np.full((720, 1280, 3), (3, 4, 3), dtype=np.uint8)
                cx = int(260 + k * 10.5)
                cy = int(340 + int(45 * np.sin(k * 0.14)))
                for dx_c, dy_c in [(-18, -14), (0, -18), (18, -12), (-16, 12), (2, 16), (18, 14), (0, 0)]:
                    cv2.circle(fr, (cx + dx_c, cy + dy_c), 11, (70, 215, 105), -1)
                    cv2.circle(fr, (cx + dx_c, cy + dy_c), 11, (165, 240, 175), 2)
                vw.write(fr)
            vw.release()

            # 2) Crisp clean brightfield swimmer (960x540, 60 frames = 3.0s)
            bf_good = td_p / "bf_good.avi"
            vw2 = cv2.VideoWriter(str(bf_good), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (960, 540))
            for k in range(60):
                fr = np.full((540, 960, 3), (204, 208, 204), dtype=np.uint8)
                cx = int(180 + k * 9.0)
                cy = int(270 + int(30 * np.cos(k * 0.12)))
                cv2.ellipse(fr, (cx, cy), (26, 12), 12, 0, 360, (115, 120, 110), -1)
                cv2.ellipse(fr, (cx, cy), (26, 12), 12, 0, 360, (52, 58, 52), 2)
                cv2.circle(fr, (cx - 6, cy), 4, (65, 70, 62), -1)
                vw2.write(fr)
            vw2.release()

            # 3) Blurry muddy gray blob (1280x720, 60 frames)
            blurry = td_p / "blurry.avi"
            vw3 = cv2.VideoWriter(str(blurry), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1280, 720))
            for k in range(60):
                fr = np.full((720, 1280, 3), (112, 115, 110), dtype=np.uint8)
                cx = int(320 + k * 7.0)
                cv2.circle(fr, (cx, 360), 16, (78, 82, 78), -1)
                fr = cv2.GaussianBlur(fr, (25, 25), 9.0)
                vw3.write(fr)
            vw3.release()

            # 4) Completely static debris scene (zero living motion)
            static_p = td_p / "static.avi"
            vw4 = cv2.VideoWriter(str(static_p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1280, 720))
            base_st = np.full((720, 1280, 3), (4, 5, 4), dtype=np.uint8)
            cv2.circle(base_st, (600, 360), 42, (170, 195, 180), -1)
            for _ in range(50):
                vw4.write(base_st)
            vw4.release()

            g_df = grade_clip_video_quality(df_good, is_tripod_hint=True)
            g_bf = grade_clip_video_quality(bf_good)
            g_bl = grade_clip_video_quality(blurry)
            g_st = grade_clip_video_quality(static_p)

            self.assertTrue(g_df["ok"] and g_df["living_ok"])
            self.assertTrue(g_bf["ok"] and g_bf["living_ok"])
            self.assertEqual(g_df["mode"], "darkfield")
            self.assertEqual(g_bf["mode"], "brightfield")
            self.assertGreaterEqual(g_df["quality_score"], 75.0, f"Crisp DF colony under-scored: {g_df}")
            self.assertGreaterEqual(g_bf["quality_score"], 65.0, f"Crisp BF swimmer under-scored: {g_bf}")
            self.assertGreater(g_df["quality_score"], g_bl["quality_score"] + 20.0, f"DF={g_df} vs blur={g_bl}")
            self.assertGreater(g_bf["quality_score"], g_bl["quality_score"] + 15.0, f"BF={g_bf} vs blur={g_bl}")
            self.assertLessEqual(g_st["quality_score"], 20.0, f"Static debris must cap <= 20: {g_st}")

            # Verify EncounterCatalog.regrade_all_encounters updates quality_score while preserving user stars & labels
            cat = EncounterCatalog(td_p / "data")
            cat.create_encounter("enc_df", "2026-12-17T07:00:00", "10x", 1, str(df_good), "", "", "")
            cat.finish_encounter("enc_df", "2026-12-17T07:00:03", 3.0, 60, 12000.0, 20.0, 45.0, 28.0)
            cat.annotate_encounter("enc_df", taxon_label="Gonium Colony", agent_notes="Keep this note")
            cat.star_encounter("enc_df", True)

            cat.create_encounter("enc_st", "2026-12-15T11:00:00", "10x", 2, str(static_p), "", "", "")
            cat.finish_encounter("enc_st", "2026-12-15T11:00:03", 2.5, 50, 900.0, 0.0, 12.0, 88.0)

            summary = cat.regrade_all_encounters()
            self.assertEqual(summary["regraded_count"], 2)
            enc_df = cat.get_encounter("enc_df")
            enc_st = cat.get_encounter("enc_st")
            self.assertGreaterEqual(enc_df["quality_score"], 75.0)
            self.assertLessEqual(enc_st["quality_score"], 20.0)
            self.assertTrue(enc_df["starred"])
            self.assertEqual(enc_df["taxon_label"], "Gonium Colony")
            self.assertEqual(enc_df["agent_notes"], "Keep this note")

    def test_public_internet_readonly_proxy_security(self) -> None:
        """Reverse proxies (Cloudflare Tunnel / ngrok) connecting from 127.0.0.1 must ALWAYS be treated as public read-only."""
        from app.server import _is_local_client, _is_public_safe_path, _sanitize_encounter_public

        class _MockClient:
            def __init__(self, host): self.host = host

        class _MockReq:
            def __init__(self, host, headers=None):
                self.client = _MockClient(host)
                self.headers = headers or {}

        # Direct localhost without proxy headers -> local admin allowed
        self.assertTrue(_is_local_client(_MockReq("127.0.0.1", {"host": "127.0.0.1:8000"})))
        self.assertTrue(_is_local_client(_MockReq("::1", {"host": "localhost:8000"})))

        # Cloudflare Tunnel / ngrok connecting from 127.0.0.1 MUST be read-only public!
        self.assertFalse(_is_local_client(_MockReq("127.0.0.1", {"host": "127.0.0.1:8000", "cf-connecting-ip": "203.0.113.5"})))
        self.assertFalse(_is_local_client(_MockReq("127.0.0.1", {"host": "127.0.0.1:8000", "x-forwarded-for": "203.0.113.5"})))
        self.assertFalse(_is_local_client(_MockReq("127.0.0.1", {"host": "pond.example.com"})))
        self.assertFalse(_is_local_client(_MockReq("192.168.1.42", {"host": "192.168.1.10:8000"})))

        # Public safe GET allowlist blocks hardware internals while permitting live/clips/photos/maps
        self.assertTrue(_is_public_safe_path("/"))
        self.assertTrue(_is_public_safe_path("/live"))
        self.assertTrue(_is_public_safe_path("/api/camera/stream"))
        self.assertTrue(_is_public_safe_path("/api/public/status"))
        self.assertTrue(_is_public_safe_path("/api/encounters"))
        self.assertTrue(_is_public_safe_path("/api/scans/status"))
        self.assertTrue(_is_public_safe_path("/api/scans/scan_1/image"))
        self.assertFalse(_is_public_safe_path("/api/ports"))
        self.assertFalse(_is_public_safe_path("/api/cameras"))
        self.assertFalse(_is_public_safe_path("/api/stage/status"))
        self.assertFalse(_is_public_safe_path("/api/agent/observe"))
        self.assertFalse(_is_public_safe_path("/api/scans/scan_1/hotspots"))

        # Public encounter sanitizer strips local OS disk paths
        clean = _sanitize_encounter_public({
            "id": "enc_1",
            "quality_score": 91.0,
            "video_path": r"C:\Engineering\AutoScope\observer\data\encounters\enc_1\clip.webm",
            "best_crop_path": r"C:\secret\crop.jpg",
        })
        self.assertNotIn("video_path", clean)
        self.assertNotIn("best_crop_path", clean)
        self.assertEqual(clean["quality_score"], 91.0)

    def test_dedicated_public_app_zero_control_routes_and_path_hygiene(self) -> None:
        """Dedicated public_app (port 8001) must register ZERO write/admin routes and reject path-traversal IDs."""
        from app.server import public_app
        from app.vision.photo_capture import PhotoCapturer
        from app.vision.stitcher import SlideMosaicScanner

        # 1) Structurally verify ZERO POST/PUT/DELETE/PATCH routes exist on public_app!
        for route in public_app.routes:
            methods = set(getattr(route, "methods", set()) or set())
            path = str(getattr(route, "path", ""))
            forbidden = methods & {"POST", "PUT", "DELETE", "PATCH"}
            self.assertFalse(forbidden, f"Public app MUST NOT register write route {forbidden} {path}")
            self.assertNotIn("/stage", path)
            self.assertNotIn("/pump", path)
            self.assertNotIn("/agent", path)
            self.assertNotIn("/ports", path)
        self.assertIsNone(public_app.docs_url)
        self.assertIsNone(public_app.openapi_url)

        # 2) Verify strict path-traversal rejection in SlideMosaicScanner & PhotoCapturer
        with tempfile.TemporaryDirectory() as td:
            sc = SlideMosaicScanner(camera=None, stage=None, autonomy=None, scans_dir=Path(td) / "scans")
            ph = PhotoCapturer(camera=None, stage=None, autonomy=None, photos_dir=Path(td) / "photos")
            for bad_id in ("../secret", "..\\secret", "scan/../../etc", "bad id!", ""):
                self.assertIsNone(sc.get_scan_image_path(bad_id))
                self.assertIsNone(ph.get_photo_image_path(bad_id))
                self.assertIsNone(ph.get_photo_meta(bad_id))

    def test_cinema_polish_ensemble_frames_interacting_pair_together(self) -> None:
        """When two sharp living organisms pass close by each other, cinema_polish_tripod_clip must frame BOTH together."""
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory() as td:
            raw_p = Path(td) / "raw_pair.avi"
            out_p = Path(td) / "pair.webm"
            vw = cv2.VideoWriter(str(raw_p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(72):  # 3.6s close crossing encounter in center of 1080p frame!
                fr = np.full((1080, 1920, 3), (3, 4, 3), dtype=np.uint8)
                # Static detritus clump on far right (must NOT inflate living track count!)
                cv2.circle(fr, (1700, 500), 28, (180, 160, 120), -1)
                # Organism A glides right-downward across center
                ax, ay = int(760 + k * 4.2), int(430 + k * 2.4)
                cv2.ellipse(fr, (ax, ay), (30, 16), 25, 0, 360, (85, 225, 115), -1)
                cv2.ellipse(fr, (ax, ay), (30, 16), 25, 0, 360, (175, 240, 180), 2)
                # Organism B glides left-upward passing within ~90px of Organism A!
                bx, by = int(1120 - k * 4.4), int(620 - k * 2.2)
                cv2.ellipse(fr, (bx, by), (28, 15), -20, 0, 360, (215, 220, 145), -1)
                cv2.ellipse(fr, (bx, by), (28, 15), -20, 0, 360, (235, 235, 185), 2)
                vw.write(fr)
            vw.release()

            res = cinema_polish_tripod_clip(raw_p, out_p, min_active_s=2.4)
            self.assertTrue(res.get("ok"), f"Interacting pair must pass cinema polish: {res}")
            self.assertTrue(res.get("cinema_ensemble"), f"Should select ensemble union framing: {res}")
            self.assertTrue(res.get("close_interaction"), f"Close crossing (<290px) must tag close_interaction: {res}")
            self.assertEqual(res.get("max_blobs"), 2, f"Must count exactly 2 living tracks (ignoring static clump): {res}")
            self.assertEqual(res.get("smoothness_after"), 100.0)

    def test_cinema_polish_v6_preserves_long_wide_and_uniform_1080p_upscale(self) -> None:
        """Cinema v6.0 must preserve full-length wide journeys (~8-9s uncut at 1.00x) and uniformly output 1920x1080 on both wide & zoomed clips."""
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory() as td:
            # 1) Long 9.0s full-field wide journey (x=180..1710) -> must NOT be chopped to 3.6s, must stay wide 1.00x @ 1920x1080!
            raw_wide = Path(td) / "raw_wide.avi"
            out_wide = Path(td) / "wide.webm"
            vw = cv2.VideoWriter(str(raw_wide), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(180):  # 9.0s @ 20fps
                fr = np.full((1080, 1920, 3), (3, 4, 3), dtype=np.uint8)
                cx = int(180 + k * 8.5)
                cy = int(540 + int(240 * np.sin(k * 0.045)))
                cv2.ellipse(fr, (cx, cy), (48, 28), 10, 0, 360, (85, 225, 115), -1)
                cv2.ellipse(fr, (cx, cy), (48, 28), 10, 0, 360, (180, 245, 190), 2)
                vw.write(fr)
            vw.release()

            res_w = cinema_polish_tripod_clip(raw_wide, out_wide, min_active_s=2.4)
            self.assertTrue(res_w.get("ok"), f"Long wide journey must pass: {res_w}")
            self.assertGreaterEqual(res_w["trimmed_duration_s"], 7.5, f"Must preserve full ~8-9s journey uncut, got {res_w}")
            self.assertLessEqual(res_w["cinema_zoom"], 1.15, f"Wide journey must stay wide (~1.00x), got {res_w}")
            self.assertEqual((res_w.get("output_width"), res_w.get("output_height")), (1920, 1080))
            cap_w = cv2.VideoCapture(str(out_wide))
            try:
                self.assertEqual((int(cap_w.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_w.get(cv2.CAP_PROP_FRAME_HEIGHT))), (1920, 1080))
            finally:
                cap_w.release()

            # 2) Localized zoomed macro clip (zoom ~2.2x) -> must upscale crisply back to exact 1920x1080!
            raw_macro = Path(td) / "raw_macro.avi"
            out_macro = Path(td) / "macro.webm"
            vw2 = cv2.VideoWriter(str(raw_macro), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (1920, 1080))
            for k in range(84):  # 4.2s localized swim in one quadrant
                fr = np.full((1080, 1920, 3), (3, 4, 3), dtype=np.uint8)
                cx = int(1180 + k * 2.6)
                cy = int(600 + int(45 * np.sin(k * 0.09)))
                cv2.ellipse(fr, (cx, cy), (26, 14), 15, 0, 360, (100, 230, 130), -1)
                cv2.ellipse(fr, (cx, cy), (26, 14), 15, 0, 360, (190, 248, 200), 2)
                vw2.write(fr)
            vw2.release()

            res_m = cinema_polish_tripod_clip(raw_macro, out_macro, min_active_s=2.4)
            self.assertTrue(res_m.get("ok"), f"Localized macro clip must pass: {res_m}")
            self.assertGreaterEqual(res_m["cinema_zoom"], 1.25, f"Localized swimmer should gently zoom (<=1.45x), got {res_m}")
            self.assertLessEqual(res_m["cinema_zoom"], 1.46, f"Must cap digital zoom <=1.45x to preserve crisp HD optics, got {res_m}")
            self.assertTrue(res_m.get("upscaled"), f"Zoomed clip must upscale to uniform 1080p: {res_m}")
            cap_m = cv2.VideoCapture(str(out_macro))
            try:
                self.assertEqual((int(cap_m.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_m.get(cv2.CAP_PROP_FRAME_HEIGHT))), (1920, 1080))
            finally:
                cap_m.release()

    def test_public_showcase_overlay_keeps_cv_boxes_without_orange_ai_bar(self) -> None:
        """Public viewing stream must draw pale-mint CV boxes with ZERO orange 'AI IN CONTROL' banner, while admin keeps it."""
        from collections import deque
        from types import SimpleNamespace
        from app.vision.tracker import draw_tracking_overlay

        base = np.full((720, 1280, 3), (4, 6, 5), dtype=np.uint8)
        tr = SimpleNamespace(
            track_id=7,
            bbox=(480, 300, 72, 48),
            cx=516.0,
            cy=324.0,
            vx_px_s=28.0,
            vy_px_s=-6.0,
            speed_px_s=29.0,
            area_px=1800.0,
            focus_score=2400.0,
            peak_focus_score=2400.0,
            motion_cue=1.0,
            age_frames=20,
            hits=20,
            misses=0,
            total_travel_px=95.0,
            interest_score=85.0,
            taxon_label="Ciliate",
            taxon_confidence=0.85,
            taxon_group="ciliate",
            confidence=0.92,
            trail=deque([(470.0, 330.0), (495.0, 327.0), (516.0, 324.0)], maxlen=22),
        )
        pub_img = draw_tracking_overlay(
            base, [tr], 7, "track_live", "HABITAT-CAMP", "=", True, 0.5,
            suppressed=None, species_summary=[("Ciliate", 4, 1)], public_showcase=True,
        )
        adm_img = draw_tracking_overlay(
            base, [tr], 7, "track_live", "HABITAT-CAMP", "=", True, 0.5,
            suppressed=None, species_summary=[("Ciliate", 4, 1)], public_showcase=False,
        )
        # Public showcase must keep top-left & top-center header band pure obsidian (no dev/orange bars!)
        self.assertLess(float(np.max(pub_img[6:32, 6:900])), 12.0, "Public showcase must NOT draw top dev/orange bars")
        # Admin view DOES draw top-left AUTOSCOPE HUD banner
        self.assertGreater(float(np.max(adm_img[6:32, 6:400])), 100.0, "Admin overlay should keep top-left HUD bar")
        # Public showcase DOES draw bright pale-mint CV brackets around the microbe!
        roi_box = pub_img[295:355, 475:560]
        self.assertGreater(float(np.max(roi_box[:, :, 1])), 180.0, "Public showcase must draw visible green/mint CV box")

        # Also test full _render_overlay_hook aliasing guard when admin HUD is OFF & AI IN CONTROL is ON!
        class _MiniCam:
            def __init__(self):
                self.pub_cv = None
                self.pub_clean = None
            def set_overlay_renderer(self, fn): pass
            def set_public_display_frames(self, cv_bgr, clean_bgr):
                self.pub_cv = cv_bgr
                self.pub_clean = clean_bgr
            def get_status(self): return {"streaming": True}

        class _MiniStage:
            def get_calibration(self): return {"active_objective": "10x", "objectives": {"10x": {"um_per_px": 0.5}}}
            def get_status(self): return {"connected": True, "axes": []}

        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog
        with tempfile.TemporaryDirectory() as td:
            mcam = _MiniCam()
            auto = AutonomyController(mcam, _MiniStage(), relay=None, catalog=EncounterCatalog(Path(td)))
            auto._overlay_enabled = False
            auto._ai_control_active = True
            auto._ai_control_task = "Alias Test"
            auto._look_mode = "raw"
            auto._contrast_enhance = False
            admin_out = auto._render_overlay_hook(base)
            # Admin MUST have orange banner; public_cv & public_clean MUST have ZERO orange banner pixels!
            adm_top = admin_out[4:38, 320:960]
            pub_top = mcam.pub_cv[4:38, 320:960]
            cln_top = mcam.pub_clean[4:38, 320:960]
            self.assertGreater(int(np.count_nonzero((adm_top[:, :, 2] > 180) & (adm_top[:, :, 0] < 90))), 100)
            self.assertEqual(int(np.count_nonzero((pub_top[:, :, 2] > 180) & (pub_top[:, :, 0] < 90))), 0)
            self.assertEqual(int(np.count_nonzero((cln_top[:, :, 2] > 180) & (cln_top[:, :, 0] < 90))), 0)

    def test_large_mosaic_darkfield_restores_green_and_suppresses_orange_without_bubble_glow(self) -> None:
        """Large (>=2500px) stitched maps must run Partial AWB + bubble-gated chlorophyll absorption
        recovery so raw purple-cast mosaics match emerald-green live darkfield instead of turning orange."""
        from app.vision.autonomy import AutonomyController

        h, w = 1200, 2600
        raw = np.empty((h, w, 3), dtype=np.uint8)
        raw[:, :, 0] = 67  # B
        raw[:, :, 1] = 36  # G (raw purple/magenta UVC cast!)
        raw[:, :, 2] = 57  # R

        # 1) Neutral scattering organism (equal +35 delta across BGR)
        cv2.circle(raw, (600, 600), 18, (102, 71, 92), -1)
        # 2) Dark chlorophyll-green algae blob (absorbs R & B while retaining G -> classic darkfield absorption!)
        cv2.circle(raw, (1100, 600), 22, (36, 34, 28), -1)
        # 3) Large air bubble with pitch-black refraction void (must NOT glow under absorption recovery!)
        cv2.circle(raw, (1950, 600), 140, (14, 10, 12), -1)
        cv2.circle(raw, (1950, 600), 110, (56, 30, 48), -1)

        out = AutonomyController._enhance_frame_bgr(raw, clip_limit=1.70, look_mode="darkfield")
        # Open-water background stays velvety obsidian
        bg_patch = out[100:260, 100:260]
        self.assertLessEqual(float(np.median(bg_patch)), 2.0)
        # Neutral organism has G >= R (eliminates amber/orange cast!)
        neu_bgr = np.mean(out[590:610, 590:610], axis=(0, 1))
        self.assertGreaterEqual(float(neu_bgr[1]), float(neu_bgr[2]) - 2.0, f"Neutral scatter skewed orange: {neu_bgr}")
        # Chlorophyll-green algae recovered via negative absorption as visible green (G > R)
        alg_bgr = np.mean(out[590:610, 1090:1110], axis=(0, 1))
        self.assertGreater(float(alg_bgr[1]), 18.0, f"Chlorophyll absorption not recovered: {alg_bgr}")
        self.assertGreater(float(alg_bgr[1]), float(alg_bgr[2]) + 4.0, f"Algae not green-dominant: {alg_bgr}")
        # Air bubble interior stays obsidian (no glowing void!)
        bub_int = out[560:640, 1910:1990]
        self.assertLessEqual(float(np.median(bub_int)), 5.0)

    def test_huge_unidirectional_grid_affine_step_drift_correction(self) -> None:
        """Pass 1.5 global affine step-vector correction must fix coherent yaw/scale drift across
        huge (>120 tile) unidirectional grids so circles never shear into rotating pinwheels."""
        from app.vision.stitcher import stitch_grid_tiles

        rng = np.random.default_rng(42)
        tw, th = 160, 120
        step_x, step_y = 120, 90
        rows, cols = 11, 12  # 132 tiles -> triggers is_huge_grid=True
        world_w = cols * step_x + tw + 120
        world_h = rows * step_y + th + 240
        world = np.full((world_h, world_w, 3), 48, dtype=np.uint8)
        # Rich biological dots scattered everywhere so NCC locks cleanly
        for _ in range(1400):
            px = int(rng.integers(20, world_w - 20))
            py = int(rng.integers(20, world_h - 20))
            rad = int(rng.integers(3, 9))
            val = int(rng.integers(90, 180))
            cv2.circle(world, (px, py), rad, (val, min(255, val + 20), val - 10), -1)

        # Inject a coherent +14 px vertical drift per column (simulating ~6.6 deg stale camera yaw!)
        drift_dy_per_col = 14.0
        tiles = []
        ox, oy = 40, 80
        for r in range(rows):
            for c in range(cols):
                true_x = ox + c * step_x
                true_y = oy + r * step_y
                img = world[true_y : true_y + th, true_x : true_x + tw].copy()
                tiles.append(
                    {
                        "image": img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(c * step_x),
                        "nom_px_y": float(r * step_y + c * drift_dy_per_col),
                        "x_deg": float(r),
                        "y_deg": float(c),
                        "z_deg": -3100.0,
                        "sharpness": 650.0,
                        "aoi_score": 40.0,
                    }
                )

        _canvas, meta = stitch_grid_tiles(
            tiles, tw, th, overlap_frac=0.25, max_canvas_dim=4000, refine_phase=True, unidirectional=True
        )
        # Measure recovered row-to-row slope across columns in placed tiles: should collapse from +14 px/col to < 2 px/col!
        self.assertGreater(meta["aligned_tiles"], 20, "Huge unidirectional grid must lock biological tile seams")
        by_rc = {(t["r"], t["c"]): t for t in meta["tiles"]}
        # Compare dy between col 0 and col 11 on middle row (before de-rotation or after: row itself must be flat!)
        p_left = by_rc[(5, 0)]
        p_right = by_rc[(5, 11)]
        per_col_dy = abs(float(p_right["cy_px"]) - float(p_left["cy_px"])) / 11.0
        self.assertLess(per_col_dy, 2.0, f"Global affine yaw drift was NOT corrected: {per_col_dy:.2f} px/col")

    def test_grade_clip_suppresses_shimmering_static_floc_and_caps_stage_pan(self) -> None:
        """True p50+IQR background must suppress shimmering static biofilm flocs (not fake 7x LIVE) and stage-pan clips must cap Q<=15."""
        from app.vision.stabilizer import grade_clip_video_quality

        with tempfile.TemporaryDirectory() as td:
            # 1) Shimmering static bright biofilm floc (+-12 luma noise) + ONLY 1 real moving swimmer -> living_count MUST be 1!
            floc_p = Path(td) / "floc_plus_one.avi"
            vw = cv2.VideoWriter(str(floc_p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (960, 540))
            rng = np.random.default_rng(7)
            for k in range(50):
                fr = np.full((540, 960, 3), (3, 4, 3), dtype=np.uint8)
                # Giant shimmering static biofilm floc in center (previously broke into 4-5 fake foreground blobs under p15!)
                shim = int(rng.integers(-11, 12))
                c_floc = int(np.clip(185 + shim, 0, 255))
                cv2.ellipse(fr, (480, 270), (110, 85), 25, 0, 360, (c_floc - 30, c_floc, c_floc - 15), -1)
                cv2.circle(fr, (450, 250), 22, (220, 230, 210), 2)
                # Single real moving organism cruising across the left side
                cx = int(120 + k * 4.2)
                cy = int(150 + int(35 * np.sin(k * 0.12)))
                cv2.ellipse(fr, (cx, cy), (18, 11), 10, 0, 360, (90, 225, 130), -1)
                vw.write(fr)
            vw.release()

            r_floc = grade_clip_video_quality(floc_p, is_tripod_hint=True)
            self.assertTrue(r_floc.get("ok"))
            self.assertEqual(r_floc.get("living_count"), 1, f"Static shimmering floc must NOT inflate living_count: {r_floc}")
            self.assertFalse(r_floc.get("stage_pan_detected"))

            # 2) Rigid stage pan on darkfield scene (90% black water + 40px jump at frame 15) -> MUST cap Q <= 15.0!
            pan_p = Path(td) / "stage_pan.avi"
            vw2 = cv2.VideoWriter(str(pan_p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (960, 540))
            pts = [(160, 120), (760, 110), (200, 420), (790, 430), (480, 270)]
            for k in range(45):
                fr = np.full((540, 960, 3), (3, 4, 3), dtype=np.uint8)
                dx = 0 if k < 15 else 42
                for px, py in pts:
                    cv2.circle(fr, (px + dx, py), 18, (140, 220, 160), -1)
                    cv2.circle(fr, (px + dx, py), 8, (235, 250, 235), -1)
                vw2.write(fr)
            vw2.release()

            r_pan = grade_clip_video_quality(pan_p, is_tripod_hint=True)
            self.assertTrue(r_pan.get("ok"))
            self.assertTrue(r_pan.get("stage_pan_detected"), f"42px rigid darkfield pan must be detected: {r_pan}")
            self.assertLessEqual(r_pan.get("quality_score", 100.0), 15.0, f"Stage-pan clip must cap Q<=15: {r_pan}")
            self.assertLessEqual(r_pan.get("smoothness_score", 100.0), 35.0)

    def test_cinema_polish_prefers_open_water_portrait_and_survives_preroll_step_pan(self) -> None:
        """Audit #32: early pre-roll step-pan (f0-f4) must NOT false-reject settled post-pan chapters via cumDrift,
        and best_crop selection must prefer clean open-water body frames over >1.4x bright-biofilm merges."""
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "preroll_pan_and_dock.avi"
            out_p = Path(td) / "polished.webm"
            crop_p = Path(td) / "best_crop.jpg"
            w, h = 960, 540
            vw = cv2.VideoWriter(str(src_p), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (w, h))
            # 105 frames (5.25s): frames 0..4 shift rigid background by 45px (pre-roll step-pan!),
            # frames 5..104 are dead-still studio tripod while a bold turquoise ciliate cruises smoothly
            # across clean darkfield open water (f10..f65) and then docks onto a bright static biofilm clump (f75..f104).
            stars = [(110, 95), (840, 105), (125, 445), (835, 435), (480, 90), (490, 455)]
            for k in range(105):
                fr = np.full((h, w, 3), (3, 4, 3), dtype=np.uint8)
                dx_pan = -45 if k < 5 else 0
                for sx, sy in stars:
                    cv2.circle(fr, (sx + dx_pan, sy), 14, (145, 195, 165), -1)
                    cv2.circle(fr, (sx + dx_pan, sy), 5, (235, 245, 235), -1)
                # Static bright biofilm clump on left side (x=230, y=270)
                cv2.ellipse(fr, (230 + dx_pan, 270), (55, 75), 0, 0, 360, (170, 210, 145), -1)
                cv2.circle(fr, (230 + dx_pan, 270), 28, (235, 248, 220), 2)
                if k >= 6:
                    t_norm = min(1.0, (k - 6) / 68.0)
                    cx = int(round(740 - 490 * t_norm))
                    cy = int(round(270 + 35 * np.sin(t_norm * np.pi)))
                    cv2.ellipse(fr, (cx, cy), (26, 20), 0, 0, 360, (130, 235, 190), -1)
                    cv2.circle(fr, (cx - 6, cy - 4), 6, (215, 255, 230), -1)
                    cv2.circle(fr, (cx + 7, cy + 5), 5, (190, 250, 210), -1)
                vw.write(fr)
            vw.release()

            res = cinema_polish_tripod_clip(
                src_p,
                out_p,
                best_crop_path=crop_p,
                out_size=(960, 540),
                min_active_s=1.8,
                min_fg_sharp=600.0,
            )
            self.assertTrue(res.get("ok"), f"Pre-roll step-pan must NOT false-reject settled chapter clip: {res}")
            self.assertTrue(crop_p.exists() and crop_p.stat().st_size > 200)


if __name__ == "__main__":
    unittest.main()
