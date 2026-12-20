import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.vision.autonomy import OBJECTIVE_VISION_PROFILES, AutonomyController, ZFocusChaser
from app.vision.recorder import EncounterCatalog


class _StubCam:
    def set_overlay_renderer(self, fn):
        self._r = fn

    def get_status(self):
        return {"streaming": True, "fps": 20.0, "width": 1920, "height": 1080}


class _StubRelay:
    def get_status(self):
        return {"connected": False, "running": False}


class _StubStage40x:
    def __init__(self, z_pos: float = -2378.0, z_up_sign: int = 1, z_ceil: float = -2139.3):
        self.z_pos = z_pos
        self.z_up_sign = z_up_sign
        self.z_crash_ceiling_deg = z_ceil
        self.stop_generation = 0

    def get_calibration(self):
        return {
            "active_objective": "40x",
            "z_up_sign": self.z_up_sign,
            "objectives": {
                "40x": {
                    "um_per_px": 0.16,
                    "z_ceiling_deg": self.z_crash_ceiling_deg,
                    "focus_band_deg": [-2419.5, -2355.8],
                    "deg_per_px_matrix": [[0.001, 0.0], [0.0, 0.001]],
                }
            },
        }

    def get_status(self):
        return {
            "connected": True,
            "calibration": self.get_calibration(),
            "axes": [
                {"name": "X", "online": True, "position_deg": -50.0, "min_deg": -100.0, "max_deg": 0.0},
                {"name": "Y", "online": True, "position_deg": -240.0, "min_deg": -300.0, "max_deg": -150.0},
                {"name": "Z", "online": True, "position_deg": self.z_pos, "min_deg": -2780.8, "max_deg": -2139.26},
            ],
        }

    def get_positions_snapshot(self):
        return {"X": -50.0, "Y": -240.0, "Z": self.z_pos}


class Test40xFineFocusController(unittest.TestCase):
    def test_40x_profile_fine_steps_and_gentle_ramp(self):
        p = OBJECTIVE_VISION_PROFILES["40x"]
        self.assertLessEqual(float(p["tiny_step_deg"]), 1.0)
        self.assertLessEqual(float(p["polish_step_deg"]), 1.0)
        self.assertLessEqual(float(p["probe_fine_deg"]), 1.0)
        self.assertLessEqual(int(p["ramp_vel"]), 12)

    def test_z_chaser_40x_reversal_clears_full_gear_backlash_no_ratchet(self):
        chaser = ZFocusChaser(probe_deg_40x=0.85, z_backlash_deg=5.0, min_probe_interval_s=0.40)
        t_now = [100.0]
        with patch("app.vision.autonomy.time.monotonic", side_effect=lambda: t_now[0]):
            # Establish sharp peak, then drop 3 consecutive frames to trigger probe
            chaser.step(1200.0, "40x", 0.05, target_sharp=520.0)
            dz = 0.0
            for _ in range(3):
                t_now[0] += 0.2
                dz = chaser.step(800.0, "40x", 0.05, target_sharp=520.0)
            self.assertGreater(dz, 0.5)
            self.assertFalse(chaser.last_was_reversal)

            # Focus drops sharply after +Z probe -> MUST reverse with full 0.90*5.0 backlash take-up!
            t_now[0] += 0.5
            dz_rev = chaser.step(600.0, "40x", 0.05, target_sharp=520.0)
            self.assertTrue(chaser.last_was_reversal)
            self.assertLess(dz_rev, -5.0, f"Expected full backlash reversal <= -5.0 deg, got {dz_rev}")

            # Immediately after returning to peak, ZFocusChaser MUST hold 0.0 during settle hold
            t_now[0] += 0.5
            dz_hold = chaser.step(820.0, "40x", 0.05, target_sharp=520.0)
            self.assertEqual(dz_hold, 0.0)

    def test_z_chaser_40x_halts_after_flat_non_improving_walk(self):
        chaser = ZFocusChaser(probe_deg_40x=0.85, z_backlash_deg=5.0, min_probe_interval_s=0.40)
        t_now = [200.0]
        with patch("app.vision.autonomy.time.monotonic", side_effect=lambda: t_now[0]):
            # Feed flat soft score (300 < 520 * 0.80) repeatedly -> must settle instead of drifting forever
            moves = 0
            settled = False
            for _ in range(20):
                t_now[0] += 0.5
                dz = chaser.step(300.0, "40x", 0.05, target_sharp=520.0)
                if abs(dz) > 0.0:
                    moves += 1
                elif moves >= 2 and chaser._settle_until_mono > t_now[0]:
                    settled = True
                    break
            self.assertTrue(settled, f"Expected 40x ZFocusChaser to halt & settle on flat soft blur (moves={moves})")
            self.assertLessEqual(moves, 4)

    def test_dual_plane_serpentine_focus_pull_patrol_and_ceiling_clamp(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-2378.0, z_up_sign=1, z_ceil=-2139.3)
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._patrol_waypoints = [(-47.0, -240.0), (-44.0, -240.0)]
            ac._patrol_idx = 0
            ac._patrol_active_surface = "upper"
            ac._patrol_planes_checked_here = 0
            ac._patrol_focus_pulled_here = False
            ac._mission["camp_xy"] = True
            ac._mission["z_strategy"] = "habitat_planes"
            ac._aoi_info = {"score": 52.0, "is_rich": True, "clump_pct": 14.0, "active_n": 0}

            # 1) On arrival, MUST request FOCUS_PULL on upper plane first (after >= 0.35s settle)
            ac._last_patrol_step_mono = 100.0
            act1 = ac._step_autonomous_patrol_locked(100.5, xy_moving=False, z_moving=False, frame_sharpness=2.0)
            self.assertEqual(act1, ("FOCUS_PULL", "upper", "40x"))

            # 2) Simulate focus pull completed on blurry water (sharp=2.0): MUST NOT lock fake Habitat Camp!
            ac._patrol_focus_pulled_here = True
            ac._patrol_surface_arrived_mono = 105.0
            ac._last_patrol_step_mono = 105.0
            act_dwell = ac._step_autonomous_patrol_locked(106.0, xy_moving=False, z_moving=False, frame_sharpness=2.0)
            self.assertIsNone(act_dwell)
            self.assertEqual(ac._camp_started_mono, 0.0, "Blurry frame must never trigger 18s Habitat Camp")

            # 3) After dwell on upper wall, MUST check LOWER floor at same XY (tx=None, ty=None, tz ~ -2243 = -2378 + 135)
            act_lower = ac._step_autonomous_patrol_locked(110.0, xy_moving=False, z_moving=False, frame_sharpness=2.0)
            self.assertIsNotNone(act_lower)
            tx, ty, tz = act_lower
            self.assertIsNone(tx)
            self.assertIsNone(ty)
            self.assertIsNotNone(tz)
            self.assertAlmostEqual(tz, -2243.0, delta=2.0)
            self.assertLessEqual(tz, -2139.3 - 18.0, "Lower floor target must stay >=18 deg safe below crash ceiling")
            self.assertEqual(ac._patrol_active_surface, "lower")
            self.assertEqual(ac._patrol_planes_checked_here, 1)
            self.assertFalse(ac._patrol_focus_pulled_here)

            # 4) Arriving on lower floor -> MUST pull focus on lower plane!
            st.z_pos = tz
            act_pull_lo = ac._step_autonomous_patrol_locked(111.0, xy_moving=False, z_moving=False, frame_sharpness=20.0)
            self.assertEqual(act_pull_lo, ("FOCUS_PULL", "lower", "40x"))

            # 5) After lower floor dwell, MUST hop to next XY waypoint staying on "lower" (serpentine efficiency!)
            ac._patrol_focus_pulled_here = True
            ac._patrol_lower_z = -2258.0
            ac._patrol_surface_arrived_mono = 115.0
            ac._last_patrol_step_mono = 115.0
            act_xy = ac._step_autonomous_patrol_locked(120.0, xy_moving=False, z_moving=False, frame_sharpness=10.0)
            self.assertIsNotNone(act_xy)
            self.assertEqual((act_xy[0], act_xy[1]), (-47.0, -240.0))
            self.assertEqual(ac._patrol_active_surface, "lower")
            self.assertEqual(ac._patrol_planes_checked_here, 0)
            self.assertFalse(ac._patrol_focus_pulled_here)

            # 6) At a tilted new XY stop (Z_lower=-2184), a stale far-corner _patrol_upper_z=-2386 MUST NOT
            # drag the flip 68 deg off the local wall; MUST use local channel depth (-2184 - 135 = -2319)!
            st.z_pos = -2184.0
            ac._patrol_upper_z = -2386.6
            ac._patrol_focus_pulled_here = True
            ac._patrol_surface_arrived_mono = 125.0
            ac._last_patrol_step_mono = 125.0
            act_back_up = ac._step_autonomous_patrol_locked(130.0, xy_moving=False, z_moving=False, frame_sharpness=10.0)
            self.assertEqual(act_back_up, (None, None, -2319.0))
            self.assertEqual(ac._patrol_active_surface, "upper")

    def test_tracker_concurrent_reset_and_process_thread_safety(self):
        import threading
        import numpy as np
        from app.vision.tracker import MicrobeTracker

        tr = MicrobeTracker()
        img = np.full((360, 640, 3), 160, dtype=np.uint8)
        errors = []

        def _proc_worker():
            try:
                for i in range(60):
                    tr.process(img, timestamp=100.0 + i * 0.04, z_moving=(i % 2 == 0))
            except Exception as exc:
                errors.append(exc)

        def _reset_worker():
            try:
                for _ in range(60):
                    tr.reset()
                    time.sleep(0.001)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_proc_worker)
        t2 = threading.Thread(target=_reset_worker)
        t1.start(); t2.start()
        t1.join(); t2.join()
        self.assertEqual(errors, [], f"Concurrent tracker.reset()/process() crashed: {errors}")

    def test_map_seeded_hotspot_patrol_and_tilt_z_hints(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            scans_dir = td_p / "scans" / "scan_20261218_100916"
            scans_dir.mkdir(parents=True, exist_ok=True)
            (scans_dir / "specimens.json").write_text(
                json.dumps(
                    [
                        {
                            "label": "Colonial Green Alga Spheres",
                            "verified": True,
                            "x_deg": -70.71,
                            "y_deg": -231.03,
                            "z_deg": -2467.96,
                        },
                        {
                            "label": "Forked Emerald Stalked Organism",
                            "verified": True,
                            "x_deg": -26.93,
                            "y_deg": -242.11,
                            "z_deg": -2439.72,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            st = _StubStage40x(z_pos=-2378.0, z_up_sign=1, z_ceil=-2139.3)
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=td_p))
            with ac._lock:
                ac._build_patrol_grid_locked()
            # First two patrol waypoints MUST be our verified map specimens (with -0.71, -1.93 40x parcentric offset)!
            self.assertGreaterEqual(len(ac._patrol_waypoints), 2)
            first_two = set(ac._patrol_waypoints[:2])
            self.assertIn((-71.42, -232.96), first_two)
            self.assertIn((-27.64, -244.04), first_two)
            self.assertIn((-71.42, -232.96), ac._patrol_waypoint_z_hints)

    def test_40x_quick_focus_preloads_pos_z_backlash_before_stage1_probes(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-2360.0, z_up_sign=1, z_ceil=-2139.3)
            moves = []
            st.read_axis_live = lambda ax: (st.z_pos, False, False)

            def _move_wait(ax, target, **kw):
                moves.append(round(float(target), 2))
                st.z_pos = float(target)
                return float(target)

            st.move_axis_and_wait = _move_wait
            st.record_focus_sample = lambda *a, **kw: None
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._z_backlash_deg = 5.0

            # Peak sits right at -2360.0 with sharp=950 -> Stage 1 MUST preload below -2365 before probing!
            def _fake_settled(target_z, bbox, vel=24, last_seq=-1):
                st.z_pos = float(target_z)
                dist = abs(float(target_z) - (-2360.0))
                s = 950.0 if dist < 0.8 else 420.0
                return float(target_z), s, last_seq + 1

            ac._measure_settled_sharpness = _fake_settled
            ac._fine_polish_z = lambda cz, obj, lo, hi, bbox=None: (cz, 980.0)
            res = ac.quick_focus(span_deg=24.0, full_range=False)
            self.assertEqual(res["stage"], "peak-lock")
            self.assertGreaterEqual(len(moves), 2)
            self.assertLessEqual(moves[0], -2366.0, f"Expected +Z preload dip <= -2366 deg before Stage 1, got {moves}")
            self.assertAlmostEqual(moves[1], -2360.0, delta=0.5)

    def test_cinema_polish_ensemble_preserves_full_documentary_arc(self):
        import cv2
        import numpy as np
        from app.vision.stabilizer import cinema_polish_tripod_clip

        with tempfile.TemporaryDirectory() as td:
            raw_p = Path(td) / "raw.mp4"
            out_p = Path(td) / "out.mp4"
            w, h, fps, n = 640, 360, 20.0, 180  # 9.0s brightfield clip
            rng = np.random.default_rng(42)
            base_bg = np.full((h, w, 3), 175, dtype=np.uint8)
            # Add static background micro-texture (diatom frustules / biofilm flocs) like real 40x brightfield
            for _ in range(85):
                sx, sy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
                cv2.circle(base_bg, (sx, sy), int(rng.integers(3, 8)), (95, 105, 110), -1)
            cv2.line(base_bg, (30, 60), (220, 75), (85, 95, 90), 3)
            cv2.line(base_bg, (420, 290), (610, 315), (85, 95, 90), 3)
            vw = cv2.VideoWriter(str(raw_p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for i in range(n):
                fr = base_bg.copy()
                # Swimmer A: frames 0..105 (5.25s) crossing left-to-right
                if i <= 105:
                    ax = int(80 + i * 3.8)
                    ay = 145
                    cv2.ellipse(fr, (ax, ay), (22, 11), 0, 0, 360, (65, 72, 68), -1)
                    cv2.circle(fr, (ax + 5, ay), 4, (30, 35, 30), -1)
                # Swimmer B: frames 75..179 (5.25s) crossing right-to-left (1.5s overlap at frames 75..105!)
                if i >= 75:
                    bx = int(560 - (i - 75) * 3.8)
                    by = 215
                    cv2.ellipse(fr, (bx, by), (22, 11), 0, 0, 360, (65, 72, 68), -1)
                    cv2.circle(fr, (bx - 5, by), 4, (30, 35, 30), -1)
                vw.write(fr)
            vw.release()
            res = cinema_polish_tripod_clip(raw_p, out_p, out_size=(w, h), min_active_s=2.0, min_fg_sharp=200.0)
            self.assertTrue(res.get("ok"), f"cinema_polish_tripod_clip failed: {res}")
            self.assertGreaterEqual(
                float(res.get("trimmed_duration_s", 0.0)),
                7.5,
                f"Ensemble clip must preserve full >=7.5s arc instead of chopping to 2s overlap: {res}",
            )

    def test_raw_wb_v2_brightfield_studio_levels_and_darkfield_neutral(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x()
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            # Brightfield oblique frame with pink cast & flat gray bg ~150, dark organism ~110
            bf = np.full((128, 128, 3), [140, 145, 165], dtype=np.uint8)
            bf[44:84, 44:84] = [100, 105, 120]
            out_bf = ac._enhance_frame_bgr(bf, look_mode="raw_wb")
            bg_med = float(np.median(out_bf[:20, :20]))
            fg_med = float(np.median(out_bf[54:74, 54:74]))
            self.assertGreaterEqual(bg_med, 185.0)
            self.assertLessEqual(bg_med, 212.0)
            self.assertGreater(bg_med - fg_med, 50.0, "Optical levels curve must expand specimen contrast cleanly")
            self.assertLessEqual(int(out_bf.max()), 252, "Highlight shoulder must prevent hard clipping")
            # Darkfield frame must keep obsidian background untouched (no brightfield lift!)
            df = np.full((128, 128, 3), [4, 5, 6], dtype=np.uint8)
            df[50:70, 50:70] = [40, 180, 90]
            out_df = ac._enhance_frame_bgr(df, look_mode="raw_wb")
            self.assertLessEqual(float(np.median(out_df[:20, :20])), 12.0)

    def test_patrol_opposite_surface_falls_back_to_verified_anchor_when_unfocused(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x()
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._patrol_upper_z = -2295.0
            ac._patrol_lower_z = -2165.0
            ac._patrol_channel_sep_deg = 130.0
            # Bogus mid-column haze Z=-2228.6 (cur_focus_ok=False): must return to verified upper -2295, NOT -2358!
            tz = ac._compute_opposite_surface_z(-2228.6, "upper", "40x", cur_focus_ok=False)
            self.assertIsNotNone(tz)
            self.assertAlmostEqual(tz, -2295.0, delta=0.5)
            # When current lower wall IS locked sharp (cur_focus_ok=True), steps across local channel thickness cleanly
            tz_ok = ac._compute_opposite_surface_z(-2165.0, "upper", "40x", cur_focus_ok=True)
            self.assertIsNotNone(tz_ok)
            self.assertAlmostEqual(tz_ok, -2295.0, delta=1.0)

    def test_patrol_xy_hop_uses_live_surface_anchor_not_stale_10x_offset(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x()
            st.z = -2295.0
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._mode = "autonomous"
            ac._mission = {"camp_xy": True, "z_strategy": "habitat_planes", "search_pace": "balanced"}
            ac._patrol_waypoints = [(-30.0, -200.0), (-25.0, -195.0)]
            # Stale pre-pump 10x hint would have computed -2448 + 106.5 = -2341.5 (46.5 deg off real glass -2295!)
            ac._patrol_waypoint_z_hints = {(-30.0, -200.0): -2448.0, (-25.0, -195.0): -2444.0}
            ac._patrol_upper_z = -2295.0
            ac._patrol_active_surface = "upper"
            ac._patrol_focus_pulled_here = True
            ac._patrol_planes_checked_here = 1  # both surfaces checked -> advance XY
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            ac._last_xy_moving_mono = 0.0
            ac._aoi_info = {"score": 0.0, "is_rich": False, "active_n": 0}
            # 1) Before live bias is calibrated, must NOT jump to stale -2341.5; stays at live surface anchor (-2295)!
            cmd = ac._step_autonomous_patrol_locked(now_mono=100.0, frame_sharpness=1750.0)
            self.assertIsNotNone(cmd)
            self.assertEqual((cmd[0], cmd[1]), (-30.0, -200.0))
            self.assertTrue(cmd[2] is None or abs(cmd[2] - (-2295.0)) <= 2.0, f"Unexpected stale Z jump: {cmd}")
            # 2) Once live bias is self-calibrated (+153.0 deg), next hop applies relative tilt cleanly (-2291.0)!
            ac._patrol_hint_z_bias_upper = 153.0
            ac._patrol_focus_pulled_here = True
            ac._patrol_planes_checked_here = 1
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            cmd2 = ac._step_autonomous_patrol_locked(now_mono=200.0, frame_sharpness=1750.0)
            self.assertIsNotNone(cmd2)
            self.assertEqual((cmd2[0], cmd2[1]), (-25.0, -195.0))
            self.assertAlmostEqual(cmd2[2], -2291.0, delta=0.5)

    def test_live_static_amoeba_clump_cannot_hijack_as_rare_on_40x(self):
        from types import SimpleNamespace
        from app.vision.recorder import is_rare_specimen

        # Static 0 um/s brightfield clump guessed "Amoeba / Grazer" MUST NOT trigger RARE
        clump = SimpleNamespace(
            hits=14, speed_px_s=0.0, net_disp_px=12.0, total_travel_px=16.0,
            area_px=1800.0, bbox=(200, 200, 48, 44), focus_score=1950.0,
            taxon_label="Amoeba / Grazer", taxon_group="amoeba",
            is_static_bg=False, rel_disp_valid=False,
            area_pulsation_ratio=0.05, extent_pulsation_ratio=0.05,
        )
        is_r, _why = is_rare_specimen(clump, objective="40x", um_per_px=0.25)
        self.assertFalse(is_r, f"Static 0 um/s clump should NOT trigger RARE: {_why}")

        # Genuinely crawling living amoeba (rel_disp_valid=True, 4 um/s, 14 um disp) SHOULD trigger RARE
        crawler = SimpleNamespace(
            hits=20, speed_px_s=16.0, net_disp_px=56.0, total_travel_px=72.0,
            area_px=2400.0, bbox=(200, 200, 56, 52), focus_score=2100.0,
            taxon_label="Amoeba / Grazer", taxon_group="amoeba",
            is_static_bg=False, rel_disp_valid=True,
            area_pulsation_ratio=0.10, extent_pulsation_ratio=0.10,
        )
        is_r2, why2 = is_rare_specimen(crawler, objective="40x", um_per_px=0.25)
        self.assertTrue(is_r2, f"Genuinely crawling amoeba should trigger RARE: {why2}")

    def test_patrol_golden_angle_multi_lap_40x_explores_fresh_fovs_within_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x()
            st.z = -2260.0
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._mode = "autonomous"
            ac._mission = {"camp_xy": True, "z_strategy": "habitat_planes", "search_pace": "balanced"}
            ac._patrol_waypoints = [(-60.0, -240.0)]
            ac._patrol_xy_bounds = (-100.0, -20.0, -340.0, -140.0)
            ac._patrol_upper_z = -2260.0
            ac._patrol_active_surface = "upper"
            ac._aoi_info = {"score": 0.0, "is_rich": False, "active_n": 0}
            seen = []
            for lap in range(4):
                ac._patrol_focus_pulled_here = True
                ac._patrol_planes_checked_here = 1
                ac._patrol_surface_arrived_mono = 0.0
                ac._last_patrol_step_mono = 0.0
                cmd = ac._step_autonomous_patrol_locked(now_mono=100.0 + lap * 50.0, frame_sharpness=600.0)
                self.assertIsNotNone(cmd)
                self.assertTrue(-100.0 <= cmd[0] <= -20.0 and -340.0 <= cmd[1] <= -140.0)
                seen.append((cmd[0], cmd[1]))
            # Lap 0 is exact (-60, -240); laps 1..3 must all visit distinct fresh coordinates!
            self.assertEqual(seen[0], (-60.0, -240.0))
            self.assertEqual(len(set(seen)), 4, f"Expected 4 distinct multi-lap FOVs, got {seen}")

    def test_opposite_surface_never_plunges_into_empty_air_on_unfocused_or_upper_band(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x()
            st.z = -2160.1
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._patrol_upper_z = -2150.3
            # Regression for Audit #79: cur_focus_ok=False with learned Upper Z already nearby MUST return None
            # instead of falling through and subtracting 135 deg into empty air (-2295 deg)!
            self.assertIsNone(
                ac._compute_opposite_surface_z(-2160.1, "upper", "40x", cur_focus_ok=False)
            )
            # Even if cur_focus_ok=True, if cur_z is already within 35 deg of _patrol_upper_z, NEVER subtract 135 deg!
            self.assertIsNone(
                ac._compute_opposite_surface_z(-2174.5, "upper", "40x", cur_focus_ok=True)
            )
            # Unfocused with NO learned anchor on 40x must also return None instead of blind +/-135 deg plunge!
            ac._patrol_upper_z = None
            ac._patrol_lower_z = None
            self.assertIsNone(
                ac._compute_opposite_surface_z(-2160.0, "upper", "40x", cur_focus_ok=False)
            )

    def test_dynamic_ceiling_clipped_xy_quarantine_skips_tilted_dead_zone(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x()
            st.z = -2155.0
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._mode = "autonomous"
            ac._mission = {"camp_xy": True, "z_strategy": "habitat_planes", "search_pace": "balanced"}
            ac._patrol_upper_z = -2152.0
            ac._patrol_active_surface = "upper"
            ac._patrol_xy_bounds = (-100.8, -22.4, -345.2, -138.2)
            # Simulate verified sharp left-half points vs ceiling-clipped right-half failures
            ac._patrol_sharp_pts = [(-95.0, -175.0), (-92.0, -180.0), (-86.0, -190.0)]
            ac._patrol_ceil_clipped_pts = [(-56.2, -243.3), (-51.3, -273.4)]
            self.assertTrue(ac._is_xy_ceiling_clipped(-50.0, -200.0))
            self.assertTrue(ac._is_xy_ceiling_clipped(-30.0, -150.0))
            self.assertFalse(ac._is_xy_ceiling_clipped(-95.0, -310.0))
            self.assertFalse(ac._is_xy_ceiling_clipped(-85.0, -150.0))
            # Step 5 must skip clipped right-half waypoints and pick the reachable left-half waypoint!
            ac._patrol_waypoints = [(-45.0, -210.0), (-30.0, -190.0), (-92.0, -260.0)]
            ac._patrol_idx = 0
            ac._patrol_focus_pulled_here = True
            ac._patrol_planes_checked_here = 1
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            ac._aoi_info = {"score": 0.0, "is_rich": False, "active_n": 0}
            cmd = ac._step_autonomous_patrol_locked(now_mono=100.0, frame_sharpness=600.0)
            self.assertIsNotNone(cmd)
            self.assertEqual((cmd[0], cmd[1]), (-92.0, -260.0))

    def test_quick_focus_clean_glass_peak_already_in_focus_not_rejected(self):
        import math
        # Regression for Audit #80: arriving ALREADY on top of a crisp clean-glass peak (s0=70.5 vs
        # bokeh floor 4.5 -> 15x contrast!) must lock via Stage 1 peak-lock or Stage 2 clean_glass_peak
        # instead of failing `peak >= s0 + 10` (68 < 78 -> false "no sharp plane")!
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-2169.0)
            st.read_axis_live = lambda ax: (st.z_pos, False, False)
            st.move_axis_and_wait = lambda ax, tgt, **kw: setattr(st, "z_pos", float(tgt)) or float(tgt)
            st.record_focus_sample = lambda *a, **kw: None
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))

            def _sharp_at(z_deg):
                return 4.5 + 66.0 * math.exp(-((float(z_deg) - (-2169.0)) / 3.2) ** 2)

            def _fake_measure(target_z, _roi, vel=24, last_seq=0):
                st.z_pos = float(target_z)
                return float(target_z), _sharp_at(target_z), last_seq + 1

            def _fake_polish(z_est, _obj, blo, bhi):
                return -2169.0, 70.5

            def _fake_glide(z_from, z_to, blo, bhi, obj_name, vel, **kw):
                n_s = 25
                samples = []
                for k in range(n_s):
                    zk = float(z_from) + (float(z_to) - float(z_from)) * (k / float(n_s - 1))
                    samples.append((zk, _sharp_at(zk)))
                st.z_pos = float(z_to)
                return samples, False

            ac._measure_settled_sharpness = _fake_measure
            ac._fine_polish_z = _fake_polish
            ac._watched_z_glide = _fake_glide
            res = ac.quick_focus(span_deg=52.0, full_range=False)
            self.assertTrue(res.get("found"), f"Expected clean-glass peak at s0=70.5 to lock, got {res}")
            self.assertAlmostEqual(float(res["z_deg"]), -2169.0, delta=1.0)
            self.assertGreaterEqual(float(res["sharpness"]), 65.0)

    def test_40x_boot_near_ceiling_defaults_to_upper_and_never_plunges_to_2302(self):
        # Regression for Audit #81: starting autonomous at Z=-2166 deg (27 deg below ceiling)
        # must initialize _patrol_active_surface="upper" so patrol NEVER misclassifies clean-glass
        # locks (sharp=102) as "lower" and plunges -135 deg into -2301 deg empty air!
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-2166.0)
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._patrol_upper_z = -2166.0
            ac._patrol_active_surface = "upper"
            # Attempting to flip to unreachable "lower" (+135 deg -> -2031 deg > ceiling + 35) returns None!
            self.assertIsNone(ac._compute_opposite_surface_z(-2166.0, "lower", "40x", cur_focus_ok=True))
            # Attempting to flip to "upper" from -2166 when _patrol_upper_z is -2166 also returns None!
            self.assertIsNone(ac._compute_opposite_surface_z(-2166.0, "upper", "40x", cur_focus_ok=True))

    def test_40x_low_torque_upward_preload_and_ceiling_exhausted_guard(self):
        # Verify 40x Stage 1 upward +Z preload uses gentle low acceleration (<=8) to reduce coupler slip
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-2169.0)
            up_accels = []

            def _move_wait(ax, tgt, **kw):
                prev = st.z_pos
                st.z_pos = float(tgt)
                if float(tgt) > prev:
                    up_accels.append(int(kw.get("profile_acceleration", 99)))
                return float(tgt)

            st.read_axis_live = lambda ax: (st.z_pos, False, False)
            st.move_axis_and_wait = _move_wait
            st.record_focus_sample = lambda *a, **kw: None
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._measure_settled_sharpness = lambda tz, _r, vel=24, last_seq=0: (float(tz), 80.0 if abs(tz + 2169.0) < 0.5 else 30.0, last_seq + 1)
            ac._fine_polish_z = lambda ze, _o, blo, bhi: (-2169.0, 82.0)
            res = ac.quick_focus(span_deg=52.0, full_range=False)
            self.assertTrue(res.get("found"))
            self.assertTrue(up_accels and max(up_accels) <= 8, f"Expected gentle upward accel <= 8, got {up_accels}")

    def test_live_2d_tilt_plane_prediction_and_clear_max_clears_objective_ceiling(self):
        # 1) Live 2D tilt plane Z(X,Y) accurately predicts a +0.9 deg/deg X-tilted slide
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-2160.0)
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            pts = [
                (-100.0, -180.0, -2175.0),
                (-90.0, -180.0, -2166.0),
                (-100.0, -240.0, -2174.0),
                (-85.0, -210.0, -2161.5),
            ]
            for x, y, z in pts:
                ac._record_patrol_plane_point_locked("upper", x, y, z)
            pred = ac._predict_patrol_surface_z_locked(-80.0, -200.0, "upper")
            self.assertIsNotNone(pred)
            self.assertAlmostEqual(float(pred), -2157.0, delta=2.5)

        # 2) Removing Z Max via set_limit("Z", "clear_max") MUST also clear active objective z_ceiling_deg!
        from app.hardware.dynamixel import DynamixelStageController

        with tempfile.TemporaryDirectory() as td:
            ctrl = DynamixelStageController(memory_path=Path(td) / "stage_mem.json")
            ctrl._calibration["active_objective"] = "40x"
            ctrl._calibration["z_up_sign"] = 1
            ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"] = -2139.32
            ax_z = ctrl._axes["Z"]
            ax_z.online = True
            ax_z.zero_raw = 0
            ax_z.session_raw_offset = 0
            ax_z.raw_position = ax_z.deg_to_logical_ticks(-2150.0)
            ax_z.max_pos_ticks = ax_z.deg_to_logical_ticks(-2139.26)
            ctrl._require_axis_online_locked = lambda name: ctrl._axes[name]
            ctrl._read_axis_telemetry_locked = lambda ax: None
            ctrl.set_limit("Z", "clear_max")
            self.assertIsNone(ax_z.max_pos_ticks)
            self.assertIsNone(ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"])
            z_stat = [a for a in ctrl.get_status()["axes"] if a["name"] == "Z"][0]
            self.assertIsNone(z_stat["effective_max_deg"], "Expected effective_max_deg to be None after clear_max!")
            # And setting Z Max MUST update z_ceiling_deg cleanly to the new position!
            ax_z.raw_position = ax_z.deg_to_logical_ticks(-2050.0)
            ctrl.set_limit("Z", "max")
            self.assertAlmostEqual(float(ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"]), -2050.0, delta=0.2)
            z_stat2 = [a for a in ctrl.get_status()["axes"] if a["name"] == "Z"][0]
            self.assertAlmostEqual(float(z_stat2["effective_max_deg"]), -2050.0, delta=0.2)

    def test_bio_plane_proactive_z_ceiling_rezero_rejects_air_glass_and_tracks_living_drift(self):
        from types import SimpleNamespace
        from app.hardware.dynamixel import DynamixelStageController

        with tempfile.TemporaryDirectory() as td:
            ctrl = DynamixelStageController(memory_path=Path(td) / "stage_mem.json")
            ctrl._calibration["active_objective"] = "40x"
            ctrl._calibration["z_up_sign"] = 1
            ax_z = ctrl._axes["Z"]
            ax_z.online = True
            ax_z.zero_raw = 0
            ax_z.session_raw_offset = 0
            ax_z.load_pct = 2.0
            ax_z.crash_guard_tripped = False
            ctrl._require_axis_online_locked = lambda name: ctrl._axes[name]
            ctrl._read_axis_telemetry_locked = lambda ax: None

            # User sets fresh Z Max at -1615.0 deg
            ax_z.raw_position = ax_z.deg_to_logical_ticks(-1615.0)
            ctrl.set_limit("Z", "max")
            self.assertAlmostEqual(float(ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"]), -1615.0, delta=0.2)

            ac = AutonomyController(_StubCam(), ctrl, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._last_xy_moving_mono = 0.0
            ac._last_z_moving_mono = 0.0
            ac._patrol_active_surface = "upper"

            # 1) Static air-side coverglass dust / scratches MUST be rejected (never calibrates or shifts ceiling!)
            ax_z.raw_position = ax_z.deg_to_logical_ticks(-1730.0)
            ctrl._refresh_snapshots_locked()
            air_dust = SimpleNamespace(
                is_static_bg=True, misses=0, hits=40, rel_disp_valid=False,
                focus_score=2200.0, speed_px_s=0.0, net_disp_px=0.5,
            )
            res_dust = ac._maybe_rezero_z_ceiling_from_bio_tracks(
                tracks=[air_dust], obj_name="40x", um_per_px=0.25, now_mono=10.0,
                xy_moving=False, z_moving=False, pump_running=False, on_frosted_diffuser=False,
            )
            self.assertIsNone(res_dust)
            self.assertIsNone(ctrl._calibration["objectives"]["40x"].get("z_bio_margin_upper_deg"))

            # 2) Verified living swimming microbe at Z=-1730 deg (headroom=115 deg) calibrates baseline margin=115 deg!
            swimmer = SimpleNamespace(
                is_static_bg=False, misses=0, hits=18, rel_disp_valid=True,
                focus_score=950.0, speed_px_s=60.0, net_disp_px=75.0,
            )
            res_cal = ac._maybe_rezero_z_ceiling_from_bio_tracks(
                tracks=[swimmer], obj_name="40x", um_per_px=0.25, now_mono=20.0,
                xy_moving=False, z_moving=False, pump_running=False, on_frosted_diffuser=False,
            )
            self.assertIsNotNone(res_cal)
            self.assertTrue(res_cal.get("calibrated"))
            self.assertAlmostEqual(float(res_cal["target_margin_deg"]), 115.0, delta=1.0)
            self.assertAlmostEqual(float(ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"]), -1615.0, delta=0.5)

            # 3) Later, Z coupler creeps +25 deg so living microbes now focus at Z=-1705 deg (headroom=90 < 115-15):
            # MUST proactively shift z_ceiling_deg +25 deg to -1590 deg (restoring full 115 deg clearance)!
            ax_z.raw_position = ax_z.deg_to_logical_ticks(-1705.0)
            ctrl._refresh_snapshots_locked()
            res_shift = ac._maybe_rezero_z_ceiling_from_bio_tracks(
                tracks=[swimmer], obj_name="40x", um_per_px=0.25, now_mono=120.0,
                xy_moving=False, z_moving=False, pump_running=False, on_frosted_diffuser=False,
            )
            self.assertIsNotNone(res_shift)
            self.assertTrue(res_shift.get("adjusted"))
            self.assertAlmostEqual(float(ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"]), -1590.0, delta=1.0)

            # 4) Elevated motor load (>=14%) MUST refuse any ceiling shift even with living microbes!
            ax_z.load_pct = 18.0
            ax_z.raw_position = ax_z.deg_to_logical_ticks(-1670.0)
            ctrl._refresh_snapshots_locked()
            res_load = ac._maybe_rezero_z_ceiling_from_bio_tracks(
                tracks=[swimmer], obj_name="40x", um_per_px=0.25, now_mono=250.0,
                xy_moving=False, z_moving=False, pump_running=False, on_frosted_diffuser=False,
            )
            self.assertIsNotNone(res_load)
            self.assertFalse(res_load.get("adjusted"))
            self.assertAlmostEqual(float(ctrl._calibration["objectives"]["40x"]["z_ceiling_deg"]), -1590.0, delta=1.0)

    def test_40x_recorder_displacement_gate_scales_to_40x_fov(self) -> None:
        """At 40x (~325 um FOV), a crisp ciliate moving 18 um (~106 px) must NOT be discarded as static,
        while a static 3.5 um speck MUST still be discarded."""
        import tempfile
        import cv2
        import numpy as np
        from app.vision.recorder import EncounterCatalog, EncounterRecorder

        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            rec = EncounterRecorder(cat)
            # 1) Moving 40x microbe: 18.5 um net displacement (~109 px at 40x), 11 um diameter, sharp
            eid_ok = rec.start(
                objective="40x",
                track_id=101,
                frame_shape=(360, 640),
                fps=20.0,
                cinema_tripod_1080p=False,
            )
            bg = np.full((360, 640, 3), 195, dtype=np.uint8)
            # Static background biofilm landmarks so rigid-alignment anchors on glass/biofilm
            cv2.rectangle(bg, (40, 40), (140, 110), (120, 125, 118), -1)
            cv2.circle(bg, (520, 270), 38, (110, 118, 112), -1)
            cv2.line(bg, (80, 290), (240, 320), (95, 105, 98), 4)
            for i in range(40):
                fr = bg.copy()
                cx = 160 + i * 3
                cv2.circle(fr, (cx, 180), 14, (45, 70, 55), -1)
                cv2.circle(fr, (cx - 4, 176), 4, (20, 30, 25), -1)
                rec.write_frame(
                    fr,
                    {
                        "track_id": 101,
                        "focus_score": 1400.0,
                        "speed_um_s": 8.2,
                        "equiv_diam_um": 11.0,
                        "net_disp_um": 0.48 * i,  # reaches 18.7 um (< old 24 um bug, > new 12.6 um scaled gate!)
                        "total_travel_um": 0.52 * i,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "is_static_bg": False,
                        "bbox": (cx - 16, 164, 32, 32),
                        "frame_w": 640,
                    },
                    {"X": 0.0, "Y": 0.0, "Z": -1940.0},
                )
            rec._started_mono -= 2.5
            res_ok = rec.stop(
                discard_if_poor=True,
                min_duration_s=1.0,
                min_peak_focus=300.0,
                auto_stabilize=False,
                async_finalize=False,
            )
            self.assertIsNotNone(res_ok)
            self.assertFalse(res_ok.get("discarded"), f"40x 18.7um swimmer falsely discarded: {res_ok}")

            # 2) Truly static 40x debris wobbling only 3.5 um MUST still be discarded
            eid_static = rec.start(
                objective="40x",
                track_id=102,
                frame_shape=(360, 640),
                fps=20.0,
                cinema_tripod_1080p=False,
            )
            for i in range(40):
                fr = bg.copy()
                cx = 300 + (1 if i % 2 == 0 else -1)
                cv2.circle(fr, (cx, 180), 14, (60, 60, 60), -1)
                rec.write_frame(
                    fr,
                    {
                        "track_id": 102,
                        "focus_score": 1400.0,
                        "speed_um_s": 1.2,
                        "equiv_diam_um": 11.0,
                        "net_disp_um": 3.5,
                        "total_travel_um": 4.0,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "is_static_bg": False,
                        "bbox": (cx - 16, 164, 32, 32),
                        "frame_w": 640,
                    },
                    {"X": 0.0, "Y": 0.0, "Z": -1940.0},
                )
            rec._started_mono -= 2.5
            res_st = rec.stop(
                discard_if_poor=True,
                min_duration_s=1.0,
                min_peak_focus=300.0,
                auto_stabilize=False,
                async_finalize=False,
            )
            self.assertIsNotNone(res_st)
            self.assertTrue(res_st.get("discarded"), f"Static 3.5um debris was NOT discarded: {res_st}")

    def test_40x_lower_plane_near_ceiling_never_traps_patrol_or_poisons_clip_streak(self):
        # Regression for 40x patrol lower-plane ceiling trap:
        # 1) When primary upper plane is at Z=-1689.0 (sharp=415) and Crash Guard ceiling is -1555.31,
        #    _compute_opposite_surface_z(-1689.0, "lower", "40x") must return None instead of clamping into
        #    unreachable ceiling air (-1573.3).
        # 2) If a lower-plane patrol pull DOES finish empty at -1573.0 (dist_cc=17.7 <= 28) while _patrol_upper_z=-1689.0
        #    has >=35 deg ceiling headroom, patrol must revert to "upper", set _patrol_skip_empty_lower=True, keep
        #    _patrol_ceil_clip_streak==0, and Step 5 must command tz ~= -1689.0 (not empty ceiling air).
        # 3) Step 5 defensive guard must also auto-revert stale active_surface="lower" when _patrol_lower_z is None.
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-1689.0, z_up_sign=1, z_ceil=-1555.31)
            orig_get_status = st.get_status

            def _status_live():
                d = orig_get_status()
                for ax in d["axes"]:
                    if ax["name"] == "Z":
                        ax["max_deg"] = -1555.31
                return d

            st.get_status = _status_live
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._mode = "autonomous"
            ac._mission["camp_xy"] = False
            ac._mission["z_strategy"] = "habitat_planes"
            ac._patrol_upper_z = -1689.0
            ac._patrol_lower_z = None
            ac._patrol_active_surface = "upper"

            # 1) Unreachable lower floor (-1689 + 135 = -1554 > cg_ceil - 6 = -1561.31) returns None
            self.assertIsNone(ac._compute_opposite_surface_z(-1689.0, "lower", "40x", cur_focus_ok=True))

            # 2) Lower pull failing near ceiling (-1573.0, sharp=2.0) while upper (-1689.0) is healthy
            st.z_pos = -1573.0
            ac._patrol_active_surface = "lower"
            ac._patrol_planes_checked_here = 1
            ac._patrol_focus_pulled_here = False
            ac.quick_focus = lambda span_deg=52.0, full_range=False: {
                "found": False,
                "z_deg": -1573.0,
                "sharpness": 2.0,
            }
            ac._launch_patrol_focus_pull("lower", "40x")
            t0 = time.monotonic()
            while ac._patrol_pull_inflight and (time.monotonic() - t0) < 3.0:
                time.sleep(0.02)
            self.assertFalse(ac._patrol_pull_inflight)
            self.assertEqual(ac._patrol_active_surface, "upper")
            self.assertTrue(ac._patrol_skip_empty_lower)
            self.assertEqual(ac._patrol_ceil_clip_streak, 0)
            self.assertEqual(len(ac._patrol_ceil_clipped_pts), 0)

            ac._patrol_waypoints = [(-66.36, -240.64), (-62.75, -243.19)]
            ac._patrol_idx = 0
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            ac._last_xy_moving_mono = 0.0
            ac._last_z_moving_mono = 0.0
            ac._aoi_info = {"score": 0.0, "is_rich": False, "active_n": 0}
            cmd = ac._step_autonomous_patrol_locked(now_mono=100.0, xy_moving=False, z_moving=False, frame_sharpness=2.0)
            self.assertIsNotNone(cmd)
            self.assertEqual((cmd[0], cmd[1]), (-66.36, -240.64))
            self.assertIsNotNone(cmd[2])
            self.assertAlmostEqual(float(cmd[2]), -1689.0, delta=0.5)

            # 3) Defensive guard in Step 5 when active_surface="lower" with _patrol_lower_z=None
            st.z_pos = -1573.0
            ac._patrol_active_surface = "lower"
            ac._patrol_lower_z = None
            ac._patrol_upper_z = -1689.0
            ac._patrol_focus_pulled_here = True
            ac._patrol_planes_checked_here = 1
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            cmd2 = ac._step_autonomous_patrol_locked(now_mono=200.0, xy_moving=False, z_moving=False, frame_sharpness=2.0)
            self.assertIsNotNone(cmd2)
            self.assertEqual(ac._patrol_active_surface, "upper")
            self.assertIsNotNone(cmd2[2])
            self.assertAlmostEqual(float(cmd2[2]), -1689.0, delta=0.5)

    def test_brightfield_40x_aoi_separates_focused_reef_from_vignetted_empty_water(self):
        import numpy as np

        self.assertEqual(float(OBJECTIVE_VISION_PROFILES["40x"]["clip_start_solo"]), 540.0)
        with tempfile.TemporaryDirectory() as td:
            ac = AutonomyController(_StubCam(), _StubStage40x(), _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            h, w = 360, 640
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w * 0.52) / (w * 0.48)) ** 2 + ((yy - h * 0.48) / (h * 0.52)) ** 2
            vignette = np.clip(218.0 - 43.0 * r2, 175.0, 218.0)
            empty_bf = np.repeat(vignette[:, :, None], 3, axis=2).astype(np.uint8)
            aoi_empty = ac._score_area_of_interest(empty_bf, [], [], 0.16, "")
            self.assertFalse(aoi_empty["is_rich"], f"Vignetted empty brightfield water must NOT trigger is_rich: {aoi_empty}")
            self.assertEqual(float(aoi_empty["score"]), 0.0)

            reef_bf = empty_bf.copy()
            # Realistic focused ~90x70 px brightfield biofilm/algal reef cluster with textured internal edges
            reef_bf[135:210, 260:355] = (128, 138, 122)
            for ry in range(140, 206, 8):
                reef_bf[ry : ry + 3, 266:350] = (92, 108, 88)
            for rx in range(268, 350, 10):
                reef_bf[142:204, rx : rx + 3] = (165, 174, 158)
            aoi_reef = ac._score_area_of_interest(reef_bf, [], [], 0.16, "")
            self.assertTrue(aoi_reef["is_rich"], f"Focused brightfield reef MUST trigger is_rich: {aoi_reef}")
            self.assertGreaterEqual(float(aoi_reef["score"]), 20.0)

    def test_cinema_tripod_1x_zoom_matches_auto_for_outro_and_budget(self):
        # Regression: 1.0x fixed Cinema Tripod must receive the exact same 4.2s outro bridge,
        # Cinema Tripod budget, and dramatic 1080p capture treatment as zoom="auto".
        import inspect
        import app.vision.autonomy as aut_mod

        src = inspect.getsource(aut_mod.AutonomyController)
        self.assertNotIn('self._zoom_setting == "auto" and w >= 1600', src)
        self.assertGreaterEqual(src.count('self._zoom_setting in ("auto", "1.0") and w >= 1600'), 4)
        self.assertGreaterEqual(src.count('self._zoom_setting in ("auto", "1.0")\n                                    and w >= 1600') + src.count('self._zoom_setting in ("auto", "1.0") and w >= 1600'), 4)

    def test_macro_40x_stays_on_upper_coverglass_and_tripod_blocks_xy_pan(self):
        # Regression: 1) macro_40x stays on sharp upper coverglass instead of wasting ~45% of runtime
        # flipping to dim lower glass on habitat_planes; 2) active _cinema_tripod_1080p blocks XY pans.
        import inspect
        import app.vision.autonomy as aut_mod

        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-1690.0, z_up_sign=1, z_ceil=-1555.31)
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._mode = "autonomous"
            ac._mission["preset"] = "macro_40x"
            ac._mission["camp_xy"] = True
            ac._mission["z_strategy"] = "habitat_planes"
            ac._patrol_upper_z = -1690.0
            ac._patrol_lower_z = -1580.0
            ac._patrol_active_surface = "upper"
            ac._patrol_planes_checked_here = 0
            ac._patrol_focus_pulled_here = True
            ac._patrol_waypoints = [(-60.0, -240.0), (-55.0, -240.0)]
            ac._patrol_idx = 0
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            ac._last_xy_moving_mono = 0.0
            ac._last_z_moving_mono = 0.0
            ac._aoi_info = {"score": 0.0, "is_rich": False, "active_n": 0}
            cmd = ac._step_autonomous_patrol_locked(now_mono=100.0, xy_moving=False, z_moving=False, frame_sharpness=1200.0)
            self.assertIsNotNone(cmd)
            self.assertEqual((cmd[0], cmd[1]), (-60.0, -240.0))
            self.assertEqual(ac._patrol_active_surface, "upper")

        src = inspect.getsource(aut_mod.AutonomyController)
        self.assertIn('bool(getattr(self.recorder, "_cinema_tripod_1080p", False))', src)
        self.assertIn("skip_40x_lower_macro", src)

    def test_40x_patrol_combines_native_and_10x_hotspots_and_insets_serpentine_corners(self):
        import json

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            scans_dir = td_p / "scans"
            s40 = scans_dir / "scan_20261219_155654"
            s40.mkdir(parents=True)
            (s40 / "meta.json").write_text(json.dumps({"objective": "40x", "tiles": []}), encoding="utf-8")
            (s40 / "specimens.json").write_text(
                json.dumps([{"label": "40x Biofilm Reef", "verified": True, "x_deg": -62.75, "y_deg": -243.19, "z_deg": -1692.66}]),
                encoding="utf-8",
            )
            s10 = scans_dir / "scan_20261218_100916"
            s10.mkdir(parents=True)
            (s10 / "meta.json").write_text(json.dumps({"objective": "10x", "tiles": []}), encoding="utf-8")
            (s10 / "specimens.json").write_text(
                json.dumps([{"label": "10x Central Oasis", "verified": True, "x_deg": -55.0, "y_deg": -240.0, "z_deg": -2457.0}]),
                encoding="utf-8",
            )

            st = _StubStage40x(z_pos=-1650.0, z_up_sign=1, z_ceil=-1485.94)
            orig_get_status = st.get_status

            def _status_full_bounds():
                d = orig_get_status()
                for ax in d["axes"]:
                    if ax["name"] == "X":
                        ax["min_deg"] = -117.6
                        ax["max_deg"] = -5.62
                        ax["effective_min_deg"] = -117.6
                        ax["effective_max_deg"] = -5.62
                        ax["position_deg"] = -62.0
                    elif ax["name"] == "Y":
                        ax["min_deg"] = -389.53
                        ax["max_deg"] = -93.87
                        ax["effective_min_deg"] = -389.53
                        ax["effective_max_deg"] = -93.87
                        ax["position_deg"] = -243.0
                return d

            st.get_status = _status_full_bounds
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=td_p))
            with ac._lock:
                ac._build_patrol_grid_locked()
            self.assertGreaterEqual(len(ac._patrol_waypoints), 4)
            # Native 40x point first, verified 10x parcentric point (-55-0.71, -240-1.93) second!
            self.assertEqual(ac._patrol_waypoints[0], (-62.75, -243.19))
            self.assertEqual(ac._patrol_waypoints[1], (-55.71, -241.93))
            # Blind 40x serpentine corners must use 22% inset (X>=-93.0, Y>=-324.5), avoiding (-100.8, -345.2)
            for wx, wy in ac._patrol_waypoints:
                self.assertGreaterEqual(wx, -93.1, f"Waypoint {wx},{wy} entered 15% outer plastic border")
                self.assertGreaterEqual(wy, -324.6, f"Waypoint {wx},{wy} entered 15% outer plastic border")

    def test_40x_native_z_hint_tracks_live_drift_and_never_jumps_80_deg_off_surface(self):
        with tempfile.TemporaryDirectory() as td:
            st = _StubStage40x(z_pos=-1608.0, z_up_sign=1, z_ceil=-1468.18)
            orig_get_status = st.get_status

            def _status_live_z():
                d = orig_get_status()
                for ax in d["axes"]:
                    if ax["name"] == "Z":
                        ax["max_deg"] = -1468.18
                return d

            st.get_status = _status_live_z
            ac = AutonomyController(_StubCam(), st, _StubRelay(), EncounterCatalog(data_dir=Path(td)))
            ac._mode = "autonomous"
            ac._mission["preset"] = "macro_40x"
            ac._mission["z_strategy"] = "habitat_planes"
            ac._patrol_active_surface = "upper"
            ac._patrol_upper_z = -1608.0
            ac._patrol_planes_checked_here = 1
            ac._patrol_focus_pulled_here = True
            ac._patrol_surface_arrived_mono = 0.0
            ac._last_patrol_step_mono = 0.0
            ac._last_xy_moving_mono = 0.0
            ac._last_z_moving_mono = 0.0
            ac._aoi_info = {"score": 0.0, "is_rich": False, "active_n": 0}
            ac._patrol_waypoints = [(-62.75, -243.19), (-59.06, -244.42)]
            ac._patrol_waypoint_z_hints = {(-62.75, -243.19): -1693.0, (-59.06, -244.42): -1693.0}
            ac._patrol_waypoint_z_hint_native = {(-62.75, -243.19), (-59.06, -244.42)}
            ac._patrol_idx = 0
            ac._patrol_hint_z_bias_native_upper = None

            cmd1 = ac._step_autonomous_patrol_locked(now_mono=100.0, xy_moving=False, z_moving=False, frame_sharpness=1200.0)
            self.assertIsNotNone(cmd1)
            self.assertIsNotNone(cmd1[2])
            self.assertAlmostEqual(float(cmd1[2]), -1608.0, delta=1.5)

            ac._patrol_focus_pulled_here = True
            ac._patrol_planes_checked_here = 1
            ac._patrol_hint_z_bias_native_upper = 82.0
            cmd2 = ac._step_autonomous_patrol_locked(now_mono=200.0, xy_moving=False, z_moving=False, frame_sharpness=1200.0)
            self.assertIsNotNone(cmd2)
            self.assertAlmostEqual(float(cmd2[2]), -1611.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
