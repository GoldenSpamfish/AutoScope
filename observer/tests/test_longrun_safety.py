"""Unit tests for 2-week unsupervised 10x darkfield safeguards & watchdog recovery."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app.hardware.relay import RelayRateLimitError, SHUR01AController
from app.vision.autonomy import AutonomyController
from app.vision.recorder import EncounterCatalog
import watchdog


class _StubCamera:
    def __init__(self, streaming: bool = True) -> None:
        self._streaming = streaming
        self._renderer = None

    def set_overlay_renderer(self, fn: Any) -> None:
        self._renderer = fn

    def get_status(self) -> dict:
        return {"streaming": self._streaming, "fps": 20.0, "width": 1920, "height": 1080, "frame_seq": 42}


class _StubStage:
    def __init__(self, objective: str = "10x", max_temp_c: float = 42.0) -> None:
        self._objective = objective
        self._max_temp_c = max_temp_c
        self.torque_calls: list[tuple[str | None, bool]] = []
        self.connected = True
        self.online_count = 3

    def get_calibration(self) -> dict:
        return {
            "active_objective": self._objective,
            "objectives": {
                "10x": {"um_per_px": 0.65, "deg_per_px_matrix": [[0.005, 0.0], [0.0, 0.005]]},
                "40x": {"um_per_px": 0.16, "deg_per_px_matrix": [[0.00125, 0.0], [0.0, 0.00125]]},
            },
        }

    def get_positions_snapshot(self) -> dict:
        return {"X": -50.0, "Y": -200.0, "Z": -2420.0}

    def get_motion_flags(self) -> dict:
        return {"X": False, "Y": False, "Z": False}

    def set_torque(self, axis_name: str | None, enable: bool) -> dict:
        self.torque_calls.append((axis_name, bool(enable)))
        return {"ok": True}

    def get_status(self) -> dict:
        return {
            "connected": self.connected,
            "online_count": self.online_count,
            "max_temp_c": self._max_temp_c,
            "calibration": self.get_calibration(),
            "axes": [
                {"name": "X", "online": True, "temp_c": self._max_temp_c, "position_deg": -50.0, "min_deg": -117.0, "max_deg": -5.0},
                {"name": "Y", "online": True, "temp_c": max(30.0, self._max_temp_c - 6.0), "position_deg": -200.0, "min_deg": -389.0, "max_deg": -94.0},
                {"name": "Z", "online": True, "temp_c": max(30.0, self._max_temp_c - 3.0), "position_deg": -1415.0, "min_deg": -1650.0, "max_deg": -1260.0},
            ],
        }


class _MockSerialPort:
    def __init__(self) -> None:
        self.is_open = True
        self._buf = bytearray()

    def reset_input_buffer(self) -> None:
        self._buf.clear()

    def write(self, data: bytes) -> None:
        cmd = data.decode("ascii", errors="ignore").strip()
        if cmd == "AT+CH1=1":
            self._buf.extend(b"OK+CH1=1\n")
        elif cmd == "AT+CH1=0":
            self._buf.extend(b"OK+CH1=0\n")
        else:
            self._buf.extend(b"OK\n")

    def flush(self) -> None:
        pass

    @property
    def in_waiting(self) -> int:
        return len(self._buf)

    def read(self, n: int = 1) -> bytes:
        chunk = bytes(self._buf[:n])
        del self._buf[:n]
        return chunk

    def close(self) -> None:
        self.is_open = False


class _StubScanner:
    def __init__(self) -> None:
        self.is_running = False
        self.calls: list[dict[str, Any]] = []

    def start_scan(
        self,
        cols: int = 4,
        rows: int = 3,
        overlap: float = 0.22,
        autofocus_mode: str = "fast",
        scope: str = "local",
        look_mode: str | None = None,
    ) -> dict:
        self.calls.append(
            {
                "cols": cols,
                "rows": rows,
                "overlap": overlap,
                "autofocus_mode": autofocus_mode,
                "scope": scope,
                "look_mode": look_mode,
            }
        )
        return {"status": "STARTED"}


class _CallableScanner:
    def __init__(self, running: bool = False) -> None:
        self._running = running
        self.calls: list[dict[str, Any]] = []

    def is_running(self) -> bool:
        return bool(self._running)

    def start_scan(
        self,
        cols: int = 4,
        rows: int = 3,
        overlap: float = 0.22,
        autofocus_mode: str = "fast",
        scope: str = "local",
        look_mode: str | None = None,
    ) -> dict:
        self.calls.append(
            {
                "cols": cols,
                "rows": rows,
                "overlap": overlap,
                "autofocus_mode": autofocus_mode,
                "scope": scope,
                "look_mode": look_mode,
            }
        )
        return {"status": "STARTED"}


class TestLongRunSafety(unittest.TestCase):
    def test_relay_daily_24h_cap_disable_and_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            hist = Path(td) / "pump_hist.json"
            wall = [1_700_000_000.0]
            ctrl = SHUR01AController(
                history_path=hist,
                max_clears_per_hour=3,
                max_clears_per_day=5,
                wall_time_fn=lambda: wall[0],
            )
            ctrl._ser = _MockSerialPort()
            ctrl._port = "COM_MOCK"

            # Perform 3 clears in hour 0 -> 2h gap -> 2 more clears (5/5 daily reached!)
            for _ in range(3):
                ctrl.start_slide_clear(1.0)
                ctrl.stop(quiet_if_idle=True)
                wall[0] += 120.0

            wall[0] += 7200.0  # 2h later: hourly resets to 0, daily still holds 3
            for _ in range(2):
                ctrl.start_slide_clear(1.0)
                ctrl.stop(quiet_if_idle=True)
                wall[0] += 120.0

            st = ctrl.get_status()
            self.assertEqual(st["clears_last_24h"], 5)
            self.assertEqual(st["max_clears_per_day"], 5)

            with self.assertRaises(RelayRateLimitError):
                ctrl.start_slide_clear(1.0)

            # Persistence across restart with 24h history retained
            ctrl2 = SHUR01AController(
                history_path=hist,
                max_clears_per_hour=3,
                max_clears_per_day=5,
                wall_time_fn=lambda: wall[0],
            )
            self.assertEqual(ctrl2.get_status()["clears_last_24h"], 5)

            # Advancing past 24h clears oldest slots cleanly
            wall[0] += 86400.0
            self.assertEqual(ctrl2.get_status()["clears_last_24h"], 0)

            # Zero disables pumping outright
            ctrl2._ser = _MockSerialPort()
            ctrl2.set_max_clears_per_day(0)
            with self.assertRaises(RelayRateLimitError):
                ctrl2.start_slide_clear(1.0)

    def test_unattended_low_q_prune_spares_protected_clips_and_reports_disk_health(self):
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            old_ts = (datetime.now() - timedelta(hours=10)).isoformat(timespec="seconds")
            recent_ts = (datetime.now() - timedelta(hours=1)).isoformat(timespec="seconds")

            def _add_enc(eid: str, ts: str, q: float, rc: float, starred: bool, tags: list[str]) -> None:
                ed = cat.encounters_dir / eid
                ed.mkdir(parents=True, exist_ok=True)
                vid = ed / "clip.webm"
                vid.write_bytes(b"\x00" * 4096)
                with cat._lock, cat._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO encounters (
                            id, started_at, ended_at, objective, track_id, duration_s, frame_count,
                            peak_focus, avg_speed_um_s, equiv_diam_um, quality_score, raw_craft_score,
                            uniqueness_score, taxon_label, taxon_confidence, behavior_tags, agent_notes,
                            video_path, best_frame_path, best_crop_path, telemetry_path,
                            sharp_frames, active_frames, starred, max_sharp_microbes, multi_frames,
                            interaction_events, smoothness_score, stabilized, visual_sig
                        ) VALUES (?, ?, ?, '10x', 1, 5.0, 100, 1500.0, 12.0, 15.0, ?, ?, 50.0, 'Specimen', 0.8, ?, '', ?, '', '', '', 80, 60, ?, 1, 0, 0, 100.0, 1, '{}')
                        """,
                        (eid, ts, ts, q, rc, json.dumps(tags), str(vid), 1 if starred else 0),
                    )
                    conn.commit()

            _add_enc("enc_old_junk_1", old_ts, 25.0, 20.0, False, ["1080p"])
            _add_enc("enc_old_junk_2", old_ts, 35.0, 22.0, False, ["1080p"])
            _add_enc("enc_old_starred", old_ts, 18.0, 20.0, True, ["1080p"])
            _add_enc("enc_old_predation", old_ts, 30.0, 21.0, False, ["predation", "1080p"])
            _add_enc("enc_old_flyby", old_ts, 32.0, 75.0, False, ["giant_flyby", "1080p"])
            _add_enc("enc_recent_lowq", recent_ts, 22.0, 20.0, False, ["1080p"])
            _add_enc("enc_old_good", old_ts, 68.0, 80.0, False, ["1080p"])

            res = cat.prune_unattended_low_quality(max_quality=40.0, min_age_hours=6.0)
            self.assertEqual(set(res["deleted_ids"]), {"enc_old_junk_1", "enc_old_junk_2"})
            self.assertEqual(res["deleted_count"], 2)

            remaining = {e["id"] for e in cat.list_encounters(limit=50)}
            self.assertIn("enc_old_starred", remaining)
            self.assertIn("enc_old_predation", remaining)
            self.assertIn("enc_old_flyby", remaining)
            self.assertIn("enc_recent_lowq", remaining)
            self.assertIn("enc_old_good", remaining)
            self.assertNotIn("enc_old_junk_1", remaining)

            dh = cat.get_disk_health(min_free_gb=15.0)
            self.assertGreater(dh["free_gb"], 0.0)
            self.assertIn("low_disk_guard_active", dh)

    def test_thermal_governor_anti_redundancy_and_longrun_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            stage = _StubStage(objective="10x", max_temp_c=42.0)
            cam = _StubCamera(streaming=True)
            relay = SHUR01AController(history_path=Path(td) / "p.json", max_clears_per_day=12)
            aut = AutonomyController(camera=cam, stage=stage, relay=relay, catalog=cat)

            # Defaults disabled cleanly so swap retract stays untouched on restart
            lr0 = aut.get_longrun_status()
            self.assertFalse(lr0["config"]["enabled"])
            self.assertEqual(lr0["config"]["pump_max_per_day"], 12)

            # Enable longrun + verify persistence across reload
            aut.configure_longrun(enabled=True, pump_pulse_s=6.0, pump_idle_min=75.0, pump_max_per_day=12)
            aut_reloaded = AutonomyController(camera=cam, stage=stage, relay=relay, catalog=cat)
            self.assertTrue(aut_reloaded.get_longrun_status()["config"]["enabled"])
            self.assertEqual(aut_reloaded._flush_duration_s, 6.0)
            self.assertEqual(aut_reloaded._idle_flush_timeout_s, 4500.0)

            # Thermal governor hysteresis: triggers pause at >=55C (including non-empty axes!), holds at 51C & <120s, resumes at <=48C & >=120s
            axes_55 = [{"name": "X", "online": True, "temp_c": 55.0}, {"name": "Y", "online": True, "temp_c": 40.0}]
            axes_46 = [{"name": "X", "online": True, "temp_c": 46.0}, {"name": "Y", "online": True, "temp_c": 38.0}]
            self.assertFalse(aut.check_thermal_guard({"max_temp_c": 52.0, "axes": stage.get_status()["axes"]}, now_mono=100.0))
            self.assertTrue(aut.check_thermal_guard({"max_temp_c": 55.0, "axes": axes_55}, now_mono=110.0))
            self.assertIn(("X", False), stage.torque_calls)
            self.assertIn(("Y", False), stage.torque_calls)
            self.assertTrue(aut.check_thermal_guard({"max_temp_c": 51.0, "axes": [{"name": "X", "online": True, "temp_c": 51.0}]}, now_mono=250.0))
            self.assertTrue(aut.check_thermal_guard({"max_temp_c": 46.0, "axes": axes_46}, now_mono=180.0))  # <120s dwell
            self.assertFalse(aut.check_thermal_guard({"max_temp_c": 46.0, "axes": axes_46}, now_mono=260.0))
            self.assertIn(("X", True), stage.torque_calls)
            self.assertIn(("Y", True), stage.torque_calls)

            # Anti-redundancy damping: blocks 3rd common solo within 8 deg / 30 min, spares rare / multi / >=1.35x size
            aut.record_spot_capture(-50.0, -200.0, "Oval Ciliate", 12.0, now_mono=500.0)
            aut.record_spot_capture(-51.5, -201.0, "Ovoid Ciliate", 13.0, now_mono=600.0)
            self.assertTrue(aut.is_redundant_spot_capture(-49.0, -200.5, "Oval Ciliate", 14.0, is_rare=False, org_count=1, now_mono=700.0))
            self.assertFalse(aut.is_redundant_spot_capture(-49.0, -200.5, "Rotifer", 14.0, is_rare=True, org_count=1, now_mono=700.0))
            self.assertFalse(aut.is_redundant_spot_capture(-49.0, -200.5, "Oval Ciliate", 14.0, is_rare=False, org_count=2, now_mono=700.0))
            self.assertFalse(aut.is_redundant_spot_capture(-49.0, -200.5, "Oval Ciliate", 22.0, is_rare=False, org_count=1, now_mono=700.0))
            self.assertFalse(aut.is_redundant_spot_capture(-25.0, -200.0, "Oval Ciliate", 14.0, is_rare=False, org_count=1, now_mono=700.0))

            # Scheduled maintenance step triggers initial daily 10x map + health digest JSONL cleanly
            scanner = _StubScanner()
            aut.attach_scanner(scanner)
            maint = aut.run_longrun_maintenance_step(
                now_wall=time.time(),
                stage_st=stage.get_status(),
                cam_st=cam.get_status(),
            )
            self.assertTrue(maint.get("auto_map_started"))
            self.assertEqual(len(scanner.calls), 1)
            self.assertEqual(scanner.calls[0]["autofocus_mode"], "tilt3")
            self.assertEqual(scanner.calls[0]["scope"], "full_slide")
            hist = aut.read_longrun_history(limit=10)
            self.assertGreaterEqual(len(hist), 1)
            self.assertEqual(hist[0]["online_count"], 3)

    def test_watchdog_health_tracker_and_cli_dry_run(self):
        trk = watchdog.WatchdogHealthTracker(max_http_failures=3, max_freeze_s=180.0)
        self.assertEqual(trk.evaluate(0.0, http_ok=True, frame_seq=10, streaming=True), (True, "healthy"))
        self.assertEqual(trk.evaluate(90.0, http_ok=True, frame_seq=10, streaming=True), (True, "healthy"))
        ok_frozen, reason_frozen = trk.evaluate(185.0, http_ok=True, frame_seq=10, streaming=True)
        self.assertFalse(ok_frozen)
        self.assertIn("frozen", reason_frozen)

        trk.reset()
        self.assertTrue(trk.evaluate(10.0, http_ok=False)[0])
        self.assertTrue(trk.evaluate(20.0, http_ok=False)[0])
        ok_http, reason_http = trk.evaluate(30.0, http_ok=False)
        self.assertFalse(ok_http)
        self.assertEqual(reason_http, "http_unreachable_3")

        with tempfile.TemporaryDirectory() as td:
            rc = watchdog.main(["--dry-run", "--log-path", str(Path(td) / "wd.log")])
            self.assertEqual(rc, 0)

    def test_callable_scanner_is_running_and_autoresume_contract_and_post_scan_restore(self):
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            stage = _StubStage(objective="10x", max_temp_c=40.0)
            cam = _StubCamera(streaming=True)
            relay = SHUR01AController(history_path=Path(td) / "p.json", max_clears_per_day=12)
            aut = AutonomyController(camera=cam, stage=stage, relay=relay, catalog=cat)
            aut.configure_longrun(enabled=True, auto_map_enabled=True, auto_prune_enabled=False, self_tune_enabled=False)

            # 1. Callable is_running() returning True must skip; returning False must trigger start_scan.
            busy_scanner = _CallableScanner(running=True)
            aut.attach_scanner(busy_scanner)
            res_busy = aut.run_longrun_maintenance_step(
                now_wall=time.time(),
                stage_st=stage.get_status(),
                cam_st=cam.get_status(),
            )
            self.assertFalse(bool(res_busy.get("auto_map_started")))
            self.assertEqual(len(busy_scanner.calls), 0)

            idle_scanner = _CallableScanner(running=False)
            aut.attach_scanner(idle_scanner)
            res_idle = aut.run_longrun_maintenance_step(
                now_wall=time.time(),
                stage_st=stage.get_status(),
                cam_st=cam.get_status(),
            )
            self.assertTrue(res_idle.get("auto_map_started"))
            self.assertEqual(len(idle_scanner.calls), 1)

        # 2. _delayed_longrun_autoresume must use valid AutonomyController APIs
        self.assertTrue(hasattr(AutonomyController, "set_optics_display"))
        self.assertTrue(hasattr(AutonomyController, "set_mission"))
        server_src = (Path(__file__).resolve().parent.parent / "app" / "server.py").read_text(encoding="utf-8")
        self.assertIn("autonomy.set_optics_display", server_src)
        self.assertNotIn("autonomy.set_optics(", server_src)

        # 3. _run_scan_worker finally must restore auto_record and z_chase_enabled
        from app.vision.stitcher import SlideMosaicScanner
        import inspect

        worker_src = inspect.getsource(SlideMosaicScanner._run_scan_worker)
        self.assertIn("prev_auto_record", worker_src)
        self.assertIn("prev_z_chase", worker_src)
        self.assertIn("auto_record=prev_auto_record", worker_src)
        self.assertIn("z_chase_enabled=prev_z_chase", worker_src)

    def test_10x_patrol_skips_empty_lower_plane_when_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            stage = _StubStage(objective="10x", max_temp_c=42.0)
            cam = _StubCamera(streaming=True)
            relay = SHUR01AController(history_path=Path(td) / "p.json", max_clears_per_day=12)
            aut = AutonomyController(camera=cam, stage=stage, relay=relay, catalog=cat)
            aut._patrol_skip_empty_lower = False
            opp = aut._compute_opposite_surface_z(-1415.0, "lower", "10x", cur_focus_ok=True)
            self.assertIsNotNone(opp)
            aut._patrol_skip_empty_lower = True
            self.assertIsNone(aut._compute_opposite_surface_z(-1415.0, "lower", "10x", cur_focus_ok=True))

    def test_10x_habitat_rejects_blurry_camp_and_holds_sharp_plane(self):
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            stage = _StubStage(objective="10x", max_temp_c=42.0)
            cam = _StubCamera(streaming=True)
            relay = SHUR01AController(history_path=Path(td) / "p.json", max_clears_per_day=12)
            aut = AutonomyController(camera=cam, stage=stage, relay=relay, catalog=cat)
            aut.set_mission(preset="habitat")
            aut._patrol_waypoints = [(-50.0, -200.0)]
            aut._patrol_anchor_z = -1180.0
            aut._patrol_focus_pulled_here = True
            aut._aoi_info = {"is_rich": True, "score": 25.0, "active_n": 0}

            # 1) Blurry 10x plane (sharpness=80 < min_camp_sharp 220) must NOT lock into Habitat Camp
            t0 = 100.0
            aut._last_patrol_step_mono = t0 - 1.0
            aut._last_xy_moving_mono = t0 - 1.0
            aut._patrol_surface_arrived_mono = t0 - 1.0
            aut._step_autonomous_patrol_locked(t0, xy_moving=False, z_moving=False, frame_sharpness=80.0)
            self.assertEqual(aut._camp_started_mono, 0.0)

            # 2) If already camped and plane drops into persistent blur (<140, active_n=0), bail early to re-focus
            aut._camp_started_mono = t0
            aut._camp_last_z_step_mono = t0
            aut._camp_last_activity_mono = t0
            aut._patrol_focus_pulled_here = True
            aut._step_autonomous_patrol_locked(t0 + 4.0, xy_moving=False, z_moving=False, frame_sharpness=80.0)
            self.assertEqual(aut._camp_started_mono, 0.0)
            self.assertFalse(aut._patrol_focus_pulled_here)

            # 3) Razor-sharp 10x plane (sharpness=1800 >= 900) must HOLD focus (zero detuning Z-step at +8.5s)
            t1 = 200.0
            aut._camp_cooldown_until = 0.0
            aut._camp_started_mono = 0.0
            aut._patrol_focus_pulled_here = True
            aut._last_patrol_step_mono = t1 - 1.0
            aut._last_xy_moving_mono = t1 - 1.0
            aut._patrol_surface_arrived_mono = t1 - 1.0
            aut._step_autonomous_patrol_locked(t1, xy_moving=False, z_moving=False, frame_sharpness=1800.0)
            self.assertGreater(aut._camp_started_mono, 0.0)
            aut._camp_last_mover_mono = t1 - 7.0
            cmd = aut._step_autonomous_patrol_locked(t1 + 8.5, xy_moving=False, z_moving=False, frame_sharpness=1800.0)
            self.assertIsNone(cmd)


if __name__ == "__main__":
    unittest.main()
