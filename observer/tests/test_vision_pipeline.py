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


if __name__ == "__main__":
    unittest.main()
