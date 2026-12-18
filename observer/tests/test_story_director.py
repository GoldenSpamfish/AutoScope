"""Offline unit tests for Step-and-Camp Documentary Chapter Follower, Story Stitcher,
Hardware Safety Watchdog, and Multi-Day Unsupervised Observatory Director.

Strictly offline: uses mock AutoScope REST clients & synthetic temporary video clips
with zero live hardware calls.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# Ensure `observer/` is on sys.path when invoked from workspace root or `observer/`
OBSERVER_ROOT = Path(__file__).resolve().parent.parent
if str(OBSERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(OBSERVER_ROOT))

from app.vision.story_director import (
    HardwareSafetyWatchdog,
    SafetyConfig,
    ShiftConfig,
    SpatialCooldownLedger,
    StepAndCampChapterFollower,
    UnsupervisedObservatoryDirector,
)
from app.vision.story_stitcher import assemble_story_documentary


class FakeClock:
    """Deterministic monotonic clock whose `sleep(dt)` advances virtual time instantaneously."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)
        self.slept_total = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        step = max(0.0, float(dt))
        self.now += step
        self.slept_total += step


class FakeDiskUsage:
    def __init__(self, free_gb: float = 120.0, total_gb: float = 500.0) -> None:
        self.free_gb = free_gb
        self.total_gb = total_gb

    def __call__(self, _path: Path):
        free = int(self.free_gb * (1024 ** 3))
        total = int(self.total_gb * (1024 ** 3))
        used = max(0, total - free)
        return (total, used, free)


def _make_synthetic_clip(
    path: Path,
    n_frames: int = 30,
    fps: float = 20.0,
    size: tuple[int, int] = (1920, 1080),
    tint_bgr: tuple[int, int, int] = (80, 210, 110),
    start_x: int = 360,
    vx: int = 12,
) -> Path:
    """Create a synthetic darkfield 1920x1080 VP80 WebM clip with a moving bright organism."""
    w, h = size
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open synthetic VP80 VideoWriter at {path}")
    try:
        for i in range(n_frames):
            frame = np.full((h, w, 3), (6, 9, 5), dtype=np.uint8)
            cx = int(min(w - 120, max(120, start_x + i * vx)))
            cy = h // 2 + int(round(30 * np.sin(i * 0.25)))
            cv2.ellipse(frame, (cx, cy), (46, 26), 12.0, 0, 360, tint_bgr, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 18, cy - 6), 10, (220, 248, 225), -1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return path


class MockAutoScopeClient:
    """Stateful in-memory mock implementing the exact `observer/app/server.py` contract."""

    def __init__(self, temp_dir: Optional[Path] = None) -> None:
        self.temp_dir = temp_dir
        self.calls: list[tuple[str, dict[str, Any]]] = []

        # Hardware telemetry defaults (healthy)
        self.connected = True
        self.online_count = 3
        self.bus_voltage_v: Optional[float] = 12.1
        self.max_temp_c: Optional[float] = 39.0
        self.axis_pos = {"X": -50.0, "Y": -180.0, "Z": -3300.0}
        self.axis_limits = {
            "X": (-120.0, 20.0),
            "Y": (-300.0, -40.0),
            "Z": (-3600.0, -3000.0),
        }
        self.axis_moving = {"X": False, "Y": False, "Z": False}
        self.axis_hw_errors: dict[str, list[str]] = {"X": [], "Y": [], "Z": []}
        self.camera_streaming = True
        self.camera_size = (1920, 1080)
        self.active_objective = "10x"
        self.deg_per_px_matrix: Optional[list[list[float]]] = None

        # Pump state
        self.pump_connected = True
        self.pump_running = False
        self.pump_polls_left = 0

        # Vision / tracking state
        self.vision_mode = "observe"
        self.auto_record = False
        self.look_mode = "darkfield"
        self.digital_zoom = "auto"
        self.mission: dict[str, Any] = {"preset": "balanced", "camp_xy": False}
        self.locked_track_id: Optional[int] = None
        self.recording = False
        self.frame_sharpness = 2400.0
        self.tracks: list[dict] = []
        self.vision_poll_hook: Optional[Any] = None

        # Pan behavior
        self.pan_sharpness_drop_once: Optional[float] = None
        self.pan_post_tracks_queue: list[list[dict]] = []
        self.pan_moving_polls: int = 0

        # Scan state
        self.scan_running = False
        self.scan_state = "IDLE"
        self.active_scan_id: Optional[str] = None
        self.latest_scan_id: Optional[str] = None
        self.scan_polls_until_done = 2
        self.hotspots_by_scan: dict[str, list[dict]] = {}

        # Encounters & annotations
        self.encounters: list[dict] = []
        self.annotations: dict[str, dict] = {}
        self.ai_control_active = False
        self.ai_control_task = ""
        self.regrade_count = 0

    def _rec(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))

    # --- Stage ---
    def get_stage_status(self) -> dict:
        if self.pan_moving_polls > 0:
            self.pan_moving_polls -= 1
            if self.pan_moving_polls == 0:
                self.axis_moving = {"X": False, "Y": False, "Z": False}
        axes = []
        for idx, name in enumerate(("X", "Y", "Z"), start=1):
            online = idx <= self.online_count
            lo, hi = self.axis_limits[name]
            axes.append(
                {
                    "name": name,
                    "servo_id": idx,
                    "online": online,
                    "position_deg": self.axis_pos[name],
                    "min_deg": lo,
                    "max_deg": hi,
                    "effective_min_deg": lo,
                    "effective_max_deg": hi,
                    "moving": self.axis_moving[name],
                    "temp_c": int(self.max_temp_c or 35),
                    "voltage_v": float(self.bus_voltage_v or 12.0),
                    "hw_error": 1 if self.axis_hw_errors[name] else 0,
                    "hw_errors": list(self.axis_hw_errors[name]),
                }
            )
        obj_entry: dict[str, Any] = {"um_per_px": 0.16 if self.active_objective == "40x" else 0.65}
        if self.deg_per_px_matrix is not None:
            obj_entry["deg_per_px_matrix"] = self.deg_per_px_matrix
        return {
            "connected": self.connected,
            "online_count": self.online_count,
            "total_axes": 3,
            "any_moving": any(self.axis_moving.values()),
            "bus_voltage_v": self.bus_voltage_v,
            "max_temp_c": self.max_temp_c,
            "axes": axes,
            "calibration": {"active_objective": self.active_objective, "objectives": {self.active_objective: obj_entry}},
        }

    def stop_stage(self, release_torque: bool = False) -> dict:
        self._rec("stop_stage", release_torque=release_torque)
        self.axis_moving = {"X": False, "Y": False, "Z": False}
        self.scan_running = False
        self.ai_control_active = False
        self.vision_mode = "observe"
        return self.get_stage_status()

    def move_stage(self, axis: str, target_deg: float) -> dict:
        self._rec("move_stage", axis=axis, target_deg=target_deg)
        self.axis_pos[axis.upper()] = float(target_deg)
        return self.get_stage_status()

    # --- Camera ---
    def get_camera_status(self) -> dict:
        return {
            "streaming": self.camera_streaming,
            "width": self.camera_size[0],
            "height": self.camera_size[1],
            "fps": 20.0,
            "frame_seq": 100,
        }

    # --- Pump ---
    def get_pump_status(self) -> dict:
        if self.pump_running:
            if self.pump_polls_left > 0:
                self.pump_polls_left -= 1
            else:
                self.pump_running = False
        return {
            "connected": self.pump_connected,
            "relay_on": self.pump_running,
            "running": self.pump_running,
            "duration_s": 12.0,
            "elapsed_s": 0.0,
            "remaining_s": 0.0,
        }

    def clear_pump(self, seconds: float) -> dict:
        self._rec("clear_pump", seconds=seconds)
        self.pump_running = True
        self.pump_polls_left = 1
        return self.get_pump_status()

    # --- Vision ---
    def _vision_snapshot(self) -> dict:
        return {
            "mode": self.vision_mode,
            "active_objective": self.active_objective,
            "auto_record": self.auto_record,
            "look_mode": self.look_mode,
            "digital_zoom": self.digital_zoom,
            "recording": self.recording,
            "locked_track_id": self.locked_track_id,
            "track_count": len(self.tracks),
            "tracks": [dict(t) for t in self.tracks],
            "frame_metrics": {"frame_sharpness": self.frame_sharpness},
            "focus": {"busy": False, "hold_enabled": False, "sharpness": self.frame_sharpness},
            "mission": dict(self.mission),
            "ai_control": {"active": self.ai_control_active, "task": self.ai_control_task},
        }

    def get_vision_status(self) -> dict:
        if callable(self.vision_poll_hook):
            self.vision_poll_hook(self)
        return self._vision_snapshot()

    def set_vision_mode(
        self,
        mode: str,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
        overlay_enabled: Optional[bool] = None,
    ) -> dict:
        self._rec("set_vision_mode", mode=mode, auto_record=auto_record)
        self.vision_mode = mode
        if auto_record is not None:
            self.auto_record = bool(auto_record)
        if not self.auto_record:
            self.recording = False
        return self._vision_snapshot()

    def lock_vision_target(self, track_id: Optional[int]) -> dict:
        self._rec("lock_vision_target", track_id=track_id)
        self.locked_track_id = track_id
        return self._vision_snapshot()

    def set_vision_mission(self, **kwargs: Any) -> dict:
        self._rec("set_vision_mission", **kwargs)
        for k in ("preset", "target_pref", "z_strategy", "search_pace", "min_size_um", "max_chase_s", "camp_xy"):
            if kwargs.get(k) is not None:
                self.mission[k] = kwargs[k]
        if kwargs.get("mode") is not None:
            self.vision_mode = str(kwargs["mode"])
        if kwargs.get("auto_record") is not None:
            self.auto_record = bool(kwargs["auto_record"])
        return self._vision_snapshot()

    def set_vision_optics(self, look_mode: Optional[str] = None, digital_zoom: Optional[str] = None) -> dict:
        self._rec("set_vision_optics", look_mode=look_mode, digital_zoom=digital_zoom)
        if look_mode is not None:
            self.look_mode = look_mode
        if digital_zoom is not None:
            self.digital_zoom = str(digital_zoom)
        return self._vision_snapshot()

    def pan_px(self, dx_norm: float, dy_norm: float, backlash_comp: bool = True, stream: bool = False) -> dict:
        self._rec("pan_px", dx_norm=dx_norm, dy_norm=dy_norm, backlash_comp=backlash_comp, stream=stream)
        # Apply a small stage position shift & simulate moving settle
        self.axis_pos["X"] = round(self.axis_pos["X"] - dx_norm * 8.0, 2)
        self.axis_pos["Y"] = round(self.axis_pos["Y"] - dy_norm * 6.0, 2)
        self.axis_moving = {"X": True, "Y": True, "Z": False}
        self.pan_moving_polls = 2
        if self.pan_sharpness_drop_once is not None:
            self.frame_sharpness = self.pan_sharpness_drop_once
            self.pan_sharpness_drop_once = None
        if self.pan_post_tracks_queue:
            self.tracks = self.pan_post_tracks_queue.pop(0)
        return {
            "moved": True,
            "dx_deg": round(-dx_norm * 8.0, 3),
            "dy_deg": round(-dy_norm * 6.0, 3),
            "target_x": self.axis_pos["X"],
            "target_y": self.axis_pos["Y"],
        }

    def fine_focus(self) -> dict:
        self._rec("fine_focus")
        self.frame_sharpness = 2650.0
        return {"ok": True, "z_deg": self.axis_pos["Z"], "sharpness": self.frame_sharpness}

    def quick_focus(self, span_deg: Optional[float] = 65.0, full_range: bool = False) -> dict:
        self._rec("quick_focus", span_deg=span_deg, full_range=full_range)
        self.axis_pos["Z"] += 24.0
        self.frame_sharpness = 680.0
        return {"stage": "local-bubble", "z_deg": self.axis_pos["Z"], "sharpness": self.frame_sharpness}

    def find_bio_plane(self) -> dict:
        self._rec("find_bio_plane")
        return {
            "stage": "bio-plane",
            "z_deg": self.axis_pos["Z"],
            "sharpness": 2450.0,
            "moving_organisms": 4,
            "confirmed_life": True,
            "found": True,
        }

    def set_agent_control(self, active: bool, task: str = "") -> dict:
        self._rec("set_agent_control", active=active, task=task)
        self.ai_control_active = bool(active)
        self.ai_control_task = task if active else ""
        return self._vision_snapshot()

    # --- Scans ---
    def start_scan(
        self,
        cols: int = 24,
        rows: int = 24,
        overlap: float = 0.22,
        autofocus_mode: str = "tilt3",
        scope: str = "full_slide",
        look_mode: Optional[str] = "raw",
    ) -> dict:
        self._rec(
            "start_scan",
            cols=cols,
            rows=rows,
            overlap=overlap,
            autofocus_mode=autofocus_mode,
            scope=scope,
            look_mode=look_mode,
        )
        self.scan_running = True
        self.scan_state = "SCANNING"
        self.active_scan_id = "scan_test_20261217_001"
        self.scan_polls_until_done = 2
        return self.get_scans_status()

    def get_scans_status(self) -> dict:
        if self.scan_running:
            if self.scan_polls_until_done > 0:
                self.scan_polls_until_done -= 1
            else:
                self.scan_running = False
                self.scan_state = "DONE"
                self.latest_scan_id = self.active_scan_id
                self.active_scan_id = None
        return {
            "running": self.scan_running,
            "state": self.scan_state,
            "active_scan_id": self.active_scan_id,
            "latest_scan_id": self.latest_scan_id,
            "tile_idx": 100 if self.scan_state == "DONE" else 50,
            "total_tiles": 100,
            "progress_pct": 100.0 if self.scan_state == "DONE" else 50.0,
            "eta_s": 0.0,
            "message": "Done" if self.scan_state == "DONE" else "Scanning",
        }

    def abort_scan(self) -> dict:
        self._rec("abort_scan")
        self.scan_running = False
        self.scan_state = "ABORTED"
        return self.get_scans_status()

    def get_scan_hotspots(self, scan_id: str, top_k: int = 8) -> dict:
        self._rec("get_scan_hotspots", scan_id=scan_id, top_k=top_k)
        return {"scan_id": scan_id, "hotspots": list(self.hotspots_by_scan.get(scan_id, []))[:top_k]}

    def goto_scan_point(self, scan_id: str, norm_x: float, norm_y: float, move_z: bool = True) -> dict:
        self._rec("goto_scan_point", scan_id=scan_id, norm_x=norm_x, norm_y=norm_y, move_z=move_z)
        # Match hotspot coordinates if known
        for hs in self.hotspots_by_scan.get(scan_id, []):
            if abs(hs["norm_x"] - norm_x) < 1e-3 and abs(hs["norm_y"] - norm_y) < 1e-3:
                self.axis_pos["X"] = float(hs["x_deg"])
                self.axis_pos["Y"] = float(hs["y_deg"])
                if move_z and "z_deg" in hs:
                    self.axis_pos["Z"] = float(hs["z_deg"])
                break
        return {"target": dict(self.axis_pos), "stage": self.get_stage_status()}

    # --- Encounters & Photos ---
    def list_encounters(self, limit: int = 100) -> dict:
        return {"encounters": [dict(e) for e in self.encounters[:limit]]}

    def annotate_encounter(
        self,
        enc_id: str,
        taxon_label: Optional[str] = None,
        taxon_confidence: Optional[float] = None,
        behavior_tags: Optional[list[str]] = None,
        agent_notes: Optional[str] = None,
    ) -> dict:
        self._rec(
            "annotate_encounter",
            enc_id=enc_id,
            taxon_label=taxon_label,
            behavior_tags=behavior_tags,
            agent_notes=agent_notes,
        )
        for enc in self.encounters:
            if enc["id"] == enc_id:
                if taxon_label is not None:
                    enc["taxon_label"] = taxon_label
                if behavior_tags is not None:
                    enc["behavior_tags"] = list(behavior_tags)
                if agent_notes is not None:
                    enc["agent_notes"] = agent_notes
                self.annotations[enc_id] = dict(enc)
                return dict(enc)
        return {}

    def regrade_encounters(self, enc_id: Optional[str] = None, enc_ids: Optional[list[str]] = None) -> dict:
        self._rec("regrade_encounters", enc_id=enc_id, enc_ids=enc_ids)
        self.regrade_count += 1
        return {"regraded_count": len(enc_ids) if enc_ids is not None else len(self.encounters), "skipped_count": 0, "results": []}

    def list_photos(self, limit: int = 60) -> dict:
        return {"photos": []}


# ---------------------------------------------------------------------------
# Test Suite 1: HardwareSafetyWatchdog
# ---------------------------------------------------------------------------
class TestHardwareSafetyWatchdog(unittest.TestCase):
    def test_healthy_telemetry_passes_without_halt(self) -> None:
        clock = FakeClock()
        client = MockAutoScopeClient()
        wd = HardwareSafetyWatchdog(
            client=client,
            disk_usage_fn=FakeDiskUsage(free_gb=95.0),
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
        )
        rep = wd.check(halt_on_breach=True)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.action, "ok")
        self.assertFalse(rep.halted)
        self.assertEqual(rep.reasons, [])
        self.assertEqual([c[0] for c in client.calls], [])

    def test_high_servo_temp_triggers_safe_halt_abort(self) -> None:
        clock = FakeClock()
        client = MockAutoScopeClient()
        client.max_temp_c = 58.0
        wd = HardwareSafetyWatchdog(
            client=client,
            disk_usage_fn=FakeDiskUsage(free_gb=95.0),
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
        )
        rep = wd.check(halt_on_breach=True)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.action, "abort")
        self.assertTrue(rep.halted)
        self.assertTrue(any("temp" in r.lower() for r in rep.reasons))
        stop_calls = [kw for name, kw in client.calls if name == "stop_stage"]
        self.assertEqual(len(stop_calls), 1)
        self.assertFalse(stop_calls[0]["release_torque"])
        self.assertFalse(client.ai_control_active)

    def test_thermal_cooldown_pauses_and_auto_resumes(self) -> None:
        clock = FakeClock()
        client = MockAutoScopeClient()
        client.max_temp_c = 56.0
        wd = HardwareSafetyWatchdog(
            client=client,
            config=SafetyConfig(temp_cooldown_c=55.0, max_temp_abort_c=58.0, temp_resume_c=50.0),
            disk_usage_fn=FakeDiskUsage(free_gb=95.0),
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
        )
        rep = wd.check(halt_on_breach=True)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.action, "cooldown")
        self.assertTrue(rep.halted)

        # Simulate cooling down over 2 polls (56 -> 52 -> 48 C)
        temps = [52.0, 48.0]
        orig_get = client.get_stage_status

        def _cooling_stage():
            if temps:
                client.max_temp_c = temps.pop(0)
            return orig_get()

        client.get_stage_status = _cooling_stage  # type: ignore[method-assign]
        resumed = wd.wait_for_thermal_cooldown(max_wait_s=120.0, poll_interval_s=10.0)
        self.assertTrue(resumed.ok)
        self.assertEqual(resumed.action, "ok")
        self.assertLessEqual(resumed.telemetry["max_temp_c"], 50.0)

    def test_low_bus_voltage_triggers_safe_halt(self) -> None:
        client = MockAutoScopeClient()
        client.bus_voltage_v = 10.3  # < 10.5 V and < 10.8 V
        wd = HardwareSafetyWatchdog(client=client, disk_usage_fn=FakeDiskUsage(free_gb=80.0))
        rep = wd.check(halt_on_breach=True)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.action, "abort")
        self.assertTrue(rep.halted)
        self.assertTrue(any("bus_voltage_v" in r for r in rep.reasons))
        self.assertIn(("stop_stage", {"release_torque": False}), client.calls)

    def test_low_disk_space_triggers_safe_halt(self) -> None:
        client = MockAutoScopeClient()
        wd = HardwareSafetyWatchdog(client=client, disk_usage_fn=FakeDiskUsage(free_gb=4.2))
        rep = wd.check(halt_on_breach=True)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.action, "abort")
        self.assertTrue(rep.halted)
        self.assertTrue(any("disk free" in r for r in rep.reasons))
        self.assertIn(("stop_stage", {"release_torque": False}), client.calls)

    def test_offline_axis_hw_error_and_camera_drop_abort(self) -> None:
        client = MockAutoScopeClient()
        client.online_count = 2
        client.axis_hw_errors["Z"] = ["Overload"]
        client.camera_streaming = False
        wd = HardwareSafetyWatchdog(client=client, disk_usage_fn=FakeDiskUsage(free_gb=50.0))
        rep = wd.check(halt_on_breach=True)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.action, "abort")
        self.assertTrue(any("online_count" in r for r in rep.reasons))
        self.assertTrue(any("hw_errors" in r for r in rep.reasons))
        self.assertTrue(any("camera streaming" in r for r in rep.reasons))


# ---------------------------------------------------------------------------
# Test Suite 2: StepAndCampChapterFollower & SpatialCooldownLedger
# ---------------------------------------------------------------------------
class TestStepAndCampChapterFollower(unittest.TestCase):
    def test_hero_selection_and_clamped_pan_math(self) -> None:
        tracks = [
            # Static background lump -> MUST reject
            {
                "track_id": 1, "cx": 960, "cy": 540, "equiv_diam_um": 90.0,
                "focus_score": 4500.0, "speed_um_s": 0.0, "confidence": 0.95, "is_static_bg": True,
            },
            # Tiny blurry speck -> MUST reject
            {
                "track_id": 2, "cx": 900, "cy": 500, "equiv_diam_um": 10.0,
                "focus_score": 900.0, "speed_um_s": 45.0, "confidence": 0.70, "is_static_bg": False,
            },
            # Bold sharp Rotifer -> MUST win!
            {
                "track_id": 7, "cx": 1536, "cy": 540, "vx_px_s": 240.0, "vy_px_s": 0.0,
                "equiv_diam_um": 64.0, "focus_score": 3200.0, "speed_um_s": 42.0,
                "net_disp_um": 35.0, "confidence": 0.91, "hits": 10,
                "taxon_label": "Bdelloid Rotifer", "taxon_group": "rotifer", "is_static_bg": False,
            },
        ]
        hero = StepAndCampChapterFollower.select_hero_subject(tracks, frame_size=(1920, 1080))
        self.assertIsNotNone(hero)
        assert hero is not None
        self.assertEqual(hero["track_id"], 7)

        # Organism at norm_x=0.80 moving right -> grab-to-pan dx_norm MUST be negative & clamped <= 0.35!
        dx, dy = StepAndCampChapterFollower.compute_pan_to_center(hero, frame_size=(1920, 1080), lead_s=0.45, max_pan_norm=0.35)
        self.assertLess(dx, 0.0)
        self.assertAlmostEqual(dy, 0.0, places=3)
        self.assertLessEqual((dx * dx + dy * dy) ** 0.5, 0.3501)

    def test_step_and_camp_centers_tags_follows_border_and_enforces_cooldown(self) -> None:
        clock = FakeClock(start=5000.0)
        client = MockAutoScopeClient()
        ledger = SpatialCooldownLedger(radius_deg=14.0, cooldown_s=900.0, monotonic_fn=clock.monotonic)
        wd = HardwareSafetyWatchdog(
            client=client,
            disk_usage_fn=FakeDiskUsage(free_gb=80.0),
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
        )

        # Off-axis hero Rotifer at norm_x=0.80 (outside 35%-65% safe box!)
        off_axis_hero = {
            "track_id": 11,
            "cx": 1536.0,
            "cy": 540.0,
            "vx_px_s": 120.0,
            "vy_px_s": 0.0,
            "equiv_diam_um": 58.0,
            "focus_score": 3100.0,
            "speed_um_s": 38.0,
            "net_disp_um": 24.0,
            "confidence": 0.92,
            "hits": 8,
            "misses": 0,
            "taxon_label": "Bdelloid Rotifer",
            "taxon_group": "rotifer",
            "is_static_bg": False,
        }
        # Centered after Pre-Chapter 1 pan
        ch1_centered = dict(off_axis_hero, track_id=12, cx=970.0, cy=540.0, vx_px_s=180.0)
        # Approaches right 18% border (norm_x = 0.85 > 0.82!) -> triggers Chapter 1 handoff -> Chapter 2
        ch1_edge = dict(ch1_centered, cx=1632.0, cy=540.0, vx_px_s=160.0)
        # Re-acquired centered after handoff pan into Chapter 2
        ch2_centered = dict(ch1_centered, track_id=13, cx=950.0, cy=535.0, vx_px_s=45.0)

        client.tracks = [off_axis_hero]
        # Pan #1 (pre-center Ch1): drops sharpness > 25% so fine_focus MUST trigger once!
        client.pan_sharpness_drop_once = 1200.0  # 2400 -> 1200 (-50%!)
        # Post-pan track sequences for Pan #1 (pre-center Ch1) and Pan #2 (handoff Ch1->Ch2)
        client.pan_post_tracks_queue = [[ch1_centered], [ch2_centered]]

        ch1_polls = 0
        ch2_polls = 0

        def _sim_hook(c: MockAutoScopeClient) -> None:
            nonlocal ch1_polls, ch2_polls
            if c.vision_mode != "track_live":
                return
            if c.locked_track_id == 12:
                ch1_polls += 1
                if ch1_polls == 1:
                    c.recording = True
                    c.tracks = [ch1_centered]
                elif ch1_polls >= 2:
                    # Hero nears 18% border -> closes Chapter 1 & saves enc_ch1!
                    c.tracks = [ch1_edge]
                    if not any(e["id"] == "enc_ch1" for e in c.encounters):
                        c.encounters.insert(
                            0,
                            {
                                "id": "enc_ch1",
                                "started_at": "2026-12-17T19:00:00",
                                "ended_at": "2026-12-17T19:00:08",
                                "duration_s": 8.0,
                                "quality_score": 91.2,
                                "taxon_label": "Bdelloid Rotifer",
                                "behavior_tags": ["cinema_tripod_fixed", "cinema_smooth"],
                                "video_path": "clip_ch1.webm",
                            },
                        )
            elif c.locked_track_id == 13:
                ch2_polls += 1
                if ch2_polls == 1:
                    c.recording = True
                    c.tracks = [ch2_centered]
                elif ch2_polls >= 2:
                    # Chapter 2 clip completes cleanly!
                    c.recording = False
                    if not any(e["id"] == "enc_ch2" for e in c.encounters):
                        c.encounters.insert(
                            0,
                            {
                                "id": "enc_ch2",
                                "started_at": "2026-12-17T19:00:14",
                                "ended_at": "2026-12-17T19:00:22",
                                "duration_s": 8.5,
                                "quality_score": 93.4,
                                "taxon_label": "Bdelloid Rotifer",
                                "behavior_tags": ["cinema_tripod_fixed"],
                                "video_path": "clip_ch2.webm",
                            },
                        )

        client.vision_poll_hook = _sim_hook

        follower = StepAndCampChapterFollower(
            client=client,
            watchdog=wd,
            cooldown_ledger=ledger,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
            story_id_fn=lambda: "story_20261217_hero1",
        )

        res = follower.follow_organism_story(
            initial_hero=off_axis_hero,
            max_chapters=2,
            chapter_dwell_s=20.0,
            settle_s=0.75,
            reacquire_timeout_s=5.0,
            poll_interval_s=0.25,
        )

        self.assertFalse(res.skipped_cooldown)
        self.assertEqual(res.story_id, "story_20261217_hero1")
        self.assertEqual(len(res.chapters), 2)
        self.assertEqual(res.chapters[0].encounter_id, "enc_ch1")
        self.assertEqual(res.chapters[0].exit_reason, "edge_approach")
        self.assertEqual(res.chapters[1].encounter_id, "enc_ch2")
        self.assertEqual(res.chapters[1].exit_reason, "clip_saved")

        # Verify pan-px was called twice (pre-center Ch1 + predictive handoff Ch1->Ch2) with backlash_comp=True
        pan_calls = [kw for name, kw in client.calls if name == "pan_px"]
        self.assertEqual(len(pan_calls), 2)
        for pkw in pan_calls:
            self.assertTrue(pkw["backlash_comp"])
            self.assertLess(pkw["dx_norm"], 0.0)
            self.assertLessEqual(abs(pkw["dx_norm"]), 0.35)

        # Verify fine_focus triggered ONLY once (when sharpness dropped > 25%, NOT on second pan!)
        ff_calls = [name for name, _ in client.calls if name == "fine_focus"]
        self.assertEqual(len(ff_calls), 1)

        # Verify dead-still tripod mission (track_live + camp_xy=True + auto_record=True) & darkfield/auto zoom
        mission_calls = [kw for name, kw in client.calls if name == "set_vision_mission"]
        self.assertGreaterEqual(len(mission_calls), 2)
        self.assertTrue(all(m.get("mode") == "track_live" and m.get("camp_xy") is True and m.get("auto_record") is True for m in mission_calls))
        optics_calls = [kw for name, kw in client.calls if name == "set_vision_optics"]
        self.assertTrue(any(o.get("look_mode") == "darkfield" and o.get("digital_zoom") == "auto" for o in optics_calls))

        # Verify catalog annotations tagged story_id, chapter_1/chapter_2, story_follow & kept existing tags!
        ann1 = client.annotations["enc_ch1"]
        ann2 = client.annotations["enc_ch2"]
        self.assertIn("story_20261217_hero1", ann1["behavior_tags"])
        self.assertIn("chapter_1", ann1["behavior_tags"])
        self.assertIn("story_follow", ann1["behavior_tags"])
        self.assertIn("cinema_tripod_fixed", ann1["behavior_tags"])
        self.assertIn("Chapter 1", ann1["agent_notes"])

        self.assertIn("story_20261217_hero1", ann2["behavior_tags"])
        self.assertIn("chapter_2", ann2["behavior_tags"])
        self.assertIn("story_follow", ann2["behavior_tags"])
        self.assertIn("Chapter 2", ann2["agent_notes"])

        # Verify SpatialCooldownLedger blocks a brand-new story immediately on the same patch!
        res_blocked = follower.follow_organism_story(initial_hero=ch2_centered, max_chapters=2)
        self.assertTrue(res_blocked.skipped_cooldown)
        self.assertEqual(res_blocked.stop_reason, "spatial_cooldown")
        self.assertEqual(len(res_blocked.chapters), 0)

        # After 15 min cooldown expires, same patch is eligible again!
        clock.sleep(905.0)
        self.assertFalse(ledger.is_on_cooldown(client.axis_pos["X"], client.axis_pos["Y"]))


# ---------------------------------------------------------------------------
# Test Suite 3: UnsupervisedObservatoryDirector
# ---------------------------------------------------------------------------
class TestUnsupervisedObservatoryDirector(unittest.TestCase):
    def test_complete_mixed_cycle_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            # Create 2 real small chapter clips on disk so real story_stitcher runs cleanly!
            clip1 = _make_synthetic_clip(data_dir / "encounters" / "enc_s1" / "clip.webm", n_frames=20, fps=20.0, size=(640, 360))
            clip2 = _make_synthetic_clip(data_dir / "encounters" / "enc_s2" / "clip.webm", n_frames=20, fps=20.0, size=(640, 360), tint_bgr=(180, 230, 90))

            clock = FakeClock(start=2000.0)
            client = MockAutoScopeClient(temp_dir=data_dir)
            # Put Z slightly outside soft limits to prove safe Z bounding clamps before bio-plane lock!
            client.axis_pos["Z"] = -3620.0

            client.hotspots_by_scan["scan_test_20261217_001"] = [
                {"scan_id": "scan_test_20261217_001", "norm_x": 0.30, "norm_y": 0.40, "x_deg": -70.0, "y_deg": -210.0, "z_deg": -3310.0, "rank_score": 92.0},
                {"scan_id": "scan_test_20261217_001", "norm_x": 0.72, "norm_y": 0.65, "x_deg": -30.0, "y_deg": -140.0, "z_deg": -3305.0, "rank_score": 88.0},
            ]

            rotifer_hero = {
                "track_id": 21, "cx": 960.0, "cy": 540.0, "vx_px_s": 50.0, "vy_px_s": 0.0,
                "equiv_diam_um": 65.0, "focus_score": 3400.0, "speed_um_s": 40.0,
                "net_disp_um": 28.0, "confidence": 0.93, "hits": 9, "misses": 0,
                "taxon_label": "Bdelloid Rotifer", "taxon_group": "rotifer", "is_static_bg": False,
            }
            crossroads_tracks = [
                dict(rotifer_hero, track_id=31, cx=600.0, cy=400.0, taxon_label="Oval Ciliate"),
                dict(rotifer_hero, track_id=32, cx=1100.0, cy=580.0, taxon_label="Micro-Flagellate", equiv_diam_um=18.0),
                dict(rotifer_hero, track_id=33, cx=920.0, cy=500.0, taxon_label="Fast Ciliate", equiv_diam_um=30.0),
            ]

            story_rec_step = 0

            def _cycle_hook(c: MockAutoScopeClient) -> None:
                nonlocal story_rec_step
                # Hotspot 1 (-70, -210): hero story follow!
                if abs(c.axis_pos["X"] - (-70.0)) < 15.0:
                    c.tracks = [rotifer_hero]
                    if c.vision_mode == "track_live" and c.auto_record:
                        story_rec_step += 1
                        if story_rec_step == 1:
                            c.recording = True
                        elif story_rec_step == 2:
                            c.recording = False
                            c.encounters.insert(0, {
                                "id": "enc_s1", "ended_at": "2026-12-17T20:01:00",
                                "duration_s": 6.5, "quality_score": 92.5,
                                "taxon_label": "Bdelloid Rotifer", "behavior_tags": ["cinema_tripod_fixed"],
                                "video_path": str(clip1),
                            })
                        elif story_rec_step == 3:
                            c.recording = True
                        elif story_rec_step >= 4:
                            c.recording = False
                            if not any(e["id"] == "enc_s2" for e in c.encounters):
                                c.encounters.insert(0, {
                                    "id": "enc_s2", "ended_at": "2026-12-17T20:01:20",
                                    "duration_s": 7.0, "quality_score": 94.0,
                                    "taxon_label": "Bdelloid Rotifer", "behavior_tags": ["cinema_tripod_fixed"],
                                    "video_path": str(clip2),
                                })
                else:
                    # Hotspot 2 (-30, -140): multi-organism crossroads!
                    c.tracks = list(crossroads_tracks)

            client.vision_poll_hook = _cycle_hook

            sr_extracted: list[str] = []

            def _mock_sr_extract(enc: dict, photos_dir: Path) -> dict:
                sr_extracted.append(str(enc["id"]))
                pdir = photos_dir / f"photo_sr_{enc['id']}"
                pdir.mkdir(parents=True, exist_ok=True)
                meta = {"id": pdir.name, "source_encounter_id": enc["id"], "width_px": 1920, "height_px": 1080}
                (pdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                return meta

            wd = HardwareSafetyWatchdog(
                client=client,
                disk_path=data_dir,
                disk_usage_fn=FakeDiskUsage(free_gb=150.0),
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            cfg = ShiftConfig(
                hours=48.0,
                max_cycles=1,
                pump_on_first_cycle=True,
                pump_seconds=12.0,
                pump_settle_s=18.0,
                map_on_first_cycle=True,
                scan_poll_interval_s=1.0,
                hunters_per_cycle=2,
                scout_dwell_s=0.5,
                crossroads_dwell_s=2.0,
                story_max_chapters=2,
                story_chapter_dwell_s=10.0,
                story_poll_interval_s=0.2,
                sr_min_quality=88.0,
                sr_min_duration_s=3.5,
                sr_max_per_cycle=1,
                data_dir=data_dir,
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=cfg,
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
                sr_extract_fn=_mock_sr_extract,
            )

            summary = director.run_shift(install_signal_handlers=False)

            self.assertEqual(summary["status"], "COMPLETED")
            self.assertEqual(summary["cycles_completed"], 1)
            self.assertEqual(summary["total_maps"], 1)
            self.assertEqual(summary["total_stories"], 1)
            self.assertEqual(summary["total_stitched_stories"], 1)
            self.assertEqual(summary["total_sr_photos"], 1)

            # Verify exact pump, bio-plane Z-clamping, and proven full-slide RAW map calls
            call_names = [n for n, _ in client.calls]
            self.assertIn("clear_pump", call_names)
            self.assertIn("find_bio_plane", call_names)
            z_moves = [kw for n, kw in client.calls if n == "move_stage" and kw.get("axis") == "Z"]
            self.assertTrue(any(-3599.0 <= m["target_deg"] <= -3001.0 for m in z_moves))

            scan_calls = [kw for n, kw in client.calls if n == "start_scan"]
            self.assertEqual(len(scan_calls), 1)
            self.assertEqual(scan_calls[0]["scope"], "full_slide")
            self.assertEqual(scan_calls[0]["look_mode"], "raw")
            self.assertEqual(scan_calls[0]["autofocus_mode"], "tilt3")

            # Verify Crossroads camping used preset="group_action" + camp_xy=True
            crossroads_missions = [
                kw for n, kw in client.calls
                if n == "set_vision_mission" and kw.get("preset") == "group_action" and kw.get("camp_xy") is True
            ]
            self.assertEqual(len(crossroads_missions), 1)

            # Verify auto-curation: regrade called, real stitched story WebM exists, and top clip SR extracted (max 1)!
            self.assertEqual(client.regrade_count, 1)
            stitched_webms = list((data_dir / "stories").glob("*.webm"))
            self.assertEqual(len(stitched_webms), 1)
            self.assertGreater(stitched_webms[0].stat().st_size, 1024)
            self.assertEqual(sr_extracted, ["enc_s2"])  # Highest Q (94.0 > 92.5), max 1 per cycle!

            # Verify graceful cleanup left microscope in observe + darkfield + AI control released + shift_log.json saved
            self.assertEqual(client.vision_mode, "observe")
            self.assertFalse(client.auto_record)
            self.assertFalse(client.ai_control_active)
            shift_log = json.loads((data_dir / "shift_log.json").read_text(encoding="utf-8"))
            self.assertEqual(shift_log["status"], "COMPLETED")
            self.assertEqual(len(shift_log["cycles"]), 1)

    def test_shift_aborts_cleanly_on_hardware_fault(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            clock = FakeClock()
            client = MockAutoScopeClient(temp_dir=data_dir)
            client.max_temp_c = 61.0  # Hard thermal abort!
            wd = HardwareSafetyWatchdog(
                client=client,
                disk_path=data_dir,
                disk_usage_fn=FakeDiskUsage(free_gb=100.0),
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(max_cycles=3, data_dir=data_dir),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            res = director.run_shift(install_signal_handlers=False)
            self.assertEqual(res["status"], "ABORTED_SAFETY")
            self.assertEqual(res["cycles_completed"], 0)
            self.assertIn("temp", (res.get("abort_reason") or "").lower())
            self.assertIn(("stop_stage", {"release_torque": False}), client.calls)
            self.assertFalse(client.ai_control_active)

    def test_two_consecutive_empty_scouts_trigger_fresh_pump_and_sr_extractor_works(self) -> None:
        from app.vision.story_director import extract_sr_photo_from_encounter

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            clock = FakeClock()
            client = MockAutoScopeClient(temp_dir=data_dir)
            client.tracks = []  # Empty slide -> 0 activity for 2 cycles -> Cycle 3 MUST auto-pump!

            wd = HardwareSafetyWatchdog(
                client=client,
                disk_path=data_dir,
                disk_usage_fn=FakeDiskUsage(free_gb=100.0),
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(
                    max_cycles=3,
                    pump_on_first_cycle=False,
                    pump_every_n_cycles=99,
                    pump_seconds=10.0,
                    pump_settle_s=5.0,
                    map_on_first_cycle=False,
                    map_every_n_cycles=99,
                    hunters_per_cycle=1,
                    scout_dwell_s=0.1,
                    data_dir=data_dir,
                ),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            res = director.run_shift(install_signal_handlers=False)
            self.assertEqual(res["status"], "COMPLETED")
            self.assertEqual(res["cycles_completed"], 3)
            pump_calls = [kw for n, kw in client.calls if n == "clear_pump"]
            self.assertEqual(len(pump_calls), 1)
            self.assertEqual(pump_calls[0]["seconds"], 10.0)
            self.assertEqual(res["cycles"][2]["pump"]["reason"], "two_empty_scouts")

            # Also verify real extract_sr_photo_from_encounter writes PhotoCapturer-compatible 1920x1080 files
            clip_p = _make_synthetic_clip(data_dir / "enc_sr" / "clip.webm", n_frames=14, fps=20.0, size=(640, 360))
            meta = extract_sr_photo_from_encounter(
                {
                    "id": "enc_sr_001",
                    "objective": "10x",
                    "taxon_label": "Bdelloid Rotifer",
                    "quality_score": 92.0,
                    "video_path": str(clip_p),
                },
                data_dir / "photos",
            )
            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual((meta["width_px"], meta["height_px"]), (1920, 1080))
            self.assertEqual(meta["source_encounter_id"], "enc_sr_001")
            pdir = data_dir / "photos" / meta["id"]
            self.assertTrue((pdir / "photo_edf_raw.jpg").exists())
            self.assertTrue((pdir / "photo_best_raw.jpg").exists())
            self.assertTrue((pdir / "meta.json").exists())


# ---------------------------------------------------------------------------
# Test Suite 4: Documentary Story Stitcher
# ---------------------------------------------------------------------------
class TestStoryStitcher(unittest.TestCase):
    def test_assemble_story_documentary_two_1080p_chapters_with_crossfade_and_pills(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fps = 20.0
            n1, n2 = 30, 30
            fade_s = 0.45
            expected_fade = int(round(fade_s * fps))  # 9 frames
            expected_total = n1 + n2 - expected_fade  # 51 frames

            ch1 = _make_synthetic_clip(
                root / "ch1.webm", n_frames=n1, fps=fps, size=(1920, 1080), tint_bgr=(60, 220, 110), start_x=300, vx=16
            )
            ch2 = _make_synthetic_clip(
                root / "ch2.webm", n_frames=n2, fps=fps, size=(1920, 1080), tint_bgr=(210, 170, 70), start_x=900, vx=-12
            )
            out_webm = root / "stitched_story.webm"

            meta = assemble_story_documentary(
                clip_paths=[ch1, ch2],
                out_webm_path=out_webm,
                title="Bdelloid Rotifer Story",
                chapter_labels=["Chapter 1 · Foraging", "Chapter 2 · Feeding Strike"],
                fade_s=fade_s,
                out_size=(1920, 1080),
            )

            self.assertTrue(meta["ok"])
            self.assertTrue(out_webm.exists())
            self.assertGreater(out_webm.stat().st_size, 4096)
            # Atomic write must not leave temp files behind
            self.assertEqual(list(root.glob("*.tmp.webm")), [])
            self.assertEqual(meta["fade_frames"], expected_fade)
            self.assertEqual(meta["total_frames"], expected_total)
            self.assertEqual(meta["width"], 1920)
            self.assertEqual(meta["height"], 1080)

            # Decode back sequentially and verify exact 1920x1080 dimensions, exact frame count, and visible pill!
            cap = cv2.VideoCapture(str(out_webm))
            self.assertTrue(cap.isOpened())
            decoded_count = 0
            first_pill_roi_mean = 0.0
            late_ch1_roi_mean = 0.0
            try:
                while True:
                    ok, frm = cap.read()
                    if not ok or frm is None:
                        break
                    self.assertEqual(frm.shape, (1080, 1920, 3))
                    if decoded_count == 8:
                        # t = 0.4s: bottom-left chapter subtitle pill is at full alpha -> brighter pale-mint pixels!
                        roi = frm[900:1060, 40:560]
                        first_pill_roi_mean = float(np.mean(roi[:, :, 1]))  # green channel of pale-mint pill
                    elif decoded_count == 20:
                        # t = 1.0s: still in pill window; check valid content
                        pass
                    decoded_count += 1
            finally:
                cap.release()

            self.assertEqual(decoded_count, expected_total)
            # Confirm pale-mint subtitle pill rendered clearly over the darkfield (6, 9, 5) background!
            self.assertGreater(first_pill_roi_mean, 12.0)

    def test_assemble_resizes_mixed_resolutions_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = _make_synthetic_clip(root / "c720.webm", n_frames=16, fps=20.0, size=(1280, 720))
            c2 = _make_synthetic_clip(root / "c1080.webm", n_frames=16, fps=20.0, size=(1920, 1080))
            out = root / "mixed.webm"
            meta = assemble_story_documentary(
                [c1, c2], out, title="Mixed Res", chapter_labels=["Chapter 1 · Entry", "Chapter 2 · Exit"], fade_s=0.3, out_size=(1920, 1080)
            )
            self.assertEqual(meta["total_frames"], 16 + 16 - 6)
            self.assertEqual((meta["width"], meta["height"]), (1920, 1080))

    def test_navigate_to_habitat_rescues_blurry_map_z_with_quick_and_fine_focus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = MockAutoScopeClient()
            client.frame_sharpness = 18.0  # Simulates arriving at blurry lower-wall map Z!
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(
                hours=0.1,
                max_cycles=1,
                map_on_first_cycle=False,
                pump_on_first_cycle=False,
                data_dir=Path(td),
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=cfg,
                watchdog=wd,
                sleep_fn=lambda _s: None,
            )
            z0 = client.axis_pos["Z"]
            xyz = director._navigate_to_habitat(
                {"scan_id": "scan_test", "norm_x": 0.4, "norm_y": 0.5, "x_deg": -45.0, "y_deg": -300.0, "z_deg": -3118.0}
            )
            call_names = [n for n, _ in client.calls]
            self.assertIn("quick_focus", call_names, "Blurry map arrival MUST trigger wide local quick_focus!")
            self.assertIn("fine_focus", call_names, "Habitat arrival MUST finish with fine_focus polish!")
            self.assertGreater(xyz["z_deg"], z0 + 15.0)

    def test_crossroads_camp_hero_handoff_is_not_blocked_by_own_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.frame_sharpness = 2600.0
            hero_track = {
                "track_id": 88, "cx": 960.0, "cy": 540.0, "vx_px_s": 30.0, "vy_px_s": 10.0,
                "equiv_diam_um": 38.0, "focus_score": 2800.0, "speed_um_s": 32.0,
                "net_disp_um": 35.0, "confidence": 0.90, "hits": 12,
                "taxon_label": "Bdelloid Rotifer", "taxon_group": "rotifer", "is_static_bg": False,
            }
            client.tracks = [hero_track]
            wd = HardwareSafetyWatchdog(
                client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            cfg = ShiftConfig(
                hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False,
                crossroads_dwell_s=4.0, story_max_chapters=1, story_chapter_dwell_s=2.0,
                story_poll_interval_s=0.2, data_dir=Path(td),
            )
            director = UnsupervisedObservatoryDirector(
                client=client, config=cfg, watchdog=wd, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            camp_res = director._run_crossroads_camp({"x_deg": -45.0, "y_deg": -300.0, "z_deg": -3090.0}, dwell_s=4.0)
            self.assertIsNotNone(camp_res["spotted_hero"], "Camp must spot the active hero")
            # Immediately handing off to follow_organism_story MUST NOT get skipped by own camp cooldown!
            story = director.chapter_follower.follow_organism_story(
                initial_hero=camp_res["spotted_hero"], max_chapters=1, chapter_dwell_s=2.0,
                poll_interval_s=0.2, ignore_cooldown=True,
            )
            self.assertFalse(story.skipped_cooldown)
            self.assertNotEqual(story.stop_reason, "spatial_cooldown")

    def test_transient_online_count_dip_recovers_without_aborting_shift(self) -> None:
        clock = FakeClock()
        client = MockAutoScopeClient()
        calls = {"n": 0}
        orig_get = client.get_stage_status

        def flaky_stage_status() -> dict:
            calls["n"] += 1
            st = orig_get()
            if calls["n"] == 1:
                st["online_count"] = 1  # Single transient RS-485 bus poll dip with zero hw_errors!
            return st

        client.get_stage_status = flaky_stage_status  # type: ignore[method-assign]
        wd = HardwareSafetyWatchdog(
            client=client, disk_usage_fn=FakeDiskUsage(free_gb=80.0),
            sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
        )
        rep = wd.check(halt_on_breach=True)
        self.assertTrue(rep.ok, f"Single transient online_count dip must recover, got: {rep.reasons}")
        self.assertFalse(rep.halted)
        self.assertGreaterEqual(calls["n"], 2)

    def test_learned_map_z_offset_pre_compensates_subsequent_habitats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = MockAutoScopeClient()
            client.axis_pos["Z"] = -3120.0
            client.frame_sharpness = 18.0
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=Path(td))
            director = UnsupervisedObservatoryDirector(client=client, config=cfg, watchdog=wd, sleep_fn=lambda _s: None)
            # Spot #1: arrives at -3120 (blurry), quick_focus shifts Z +24 deg -> -3096 (sharp=2650) -> learns +24 deg offset!
            director._navigate_to_habitat({"scan_id": "s1", "norm_x": 0.2, "norm_y": 0.3, "x_deg": -50.0, "y_deg": -300.0, "z_deg": -3120.0})
            self.assertGreater(director._map_z_offset_deg, 15.0)
            self.assertEqual(director._map_z_offset_samples, 1)
            # Spot #2: map says z=-3115, director MUST drive Z directly to ~-3091 with move_z=False on goto!
            client.calls.clear()
            director._navigate_to_habitat({"scan_id": "s1", "norm_x": 0.5, "norm_y": 0.6, "x_deg": -40.0, "y_deg": -250.0, "z_deg": -3115.0})
            goto_calls = [kw for n, kw in client.calls if n == "goto_scan_point"]
            self.assertEqual(len(goto_calls), 1)
            self.assertFalse(goto_calls[0]["move_z"], "Second habitat must use learned Z offset instead of stale map Z")
            z_moves = [kw["target_deg"] for n, kw in client.calls if n == "move_stage" and kw.get("axis") == "Z"]
            self.assertTrue(any(-3096.0 <= z <= -3086.0 for z in z_moves), f"Expected pre-compensated Z move ~-3091, got {z_moves}")

    def test_http_client_retries_transient_serial_422_and_incremental_regrade(self) -> None:
        import io
        import urllib.error
        from unittest.mock import patch
        from app.vision.story_director import HttpAutoScopeClient

        hc = HttpAutoScopeClient("http://127.0.0.1:8000")
        attempts = {"n": 0}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        def fake_urlopen(_req, timeout=15.0):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.HTTPError(
                    url="http://127.0.0.1:8000/api/scans/s1/goto",
                    code=422,
                    msg="Unprocessable Entity",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"detail":"ID 2 write4@116: [TxRxResult] There is no status packet!"}'),
                )
            return FakeResp()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep", return_value=None):
            res = hc.goto_scan_point("s1", 0.5, 0.5, move_z=False)
        self.assertTrue(res.get("ok"))
        self.assertEqual(attempts["n"], 2, "Transient TxRxResult HTTP 422 must retry and recover cleanly")

        # Also verify post-cycle curation regrades ONLY new cycle encounter IDs (not entire 50+ clip archive!)
        with tempfile.TemporaryDirectory() as td:
            client = MockAutoScopeClient()
            client.encounters = [
                {"id": "enc_old_01", "quality_score": 90.0, "duration_s": 5.0, "video_path": ""},
                {"id": "enc_new_01", "quality_score": 92.0, "duration_s": 6.0, "video_path": ""},
            ]
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=Path(td))
            director = UnsupervisedObservatoryDirector(client=client, config=cfg, watchdog=wd, sleep_fn=lambda _s: None)
            director._run_post_cycle_curation(pre_cycle_enc_ids={"enc_old_01"}, cycle_stories=[])
            regrade_calls = [kw for n, kw in client.calls if n == "regrade_encounters"]
            self.assertEqual(len(regrade_calls), 1)
            self.assertEqual(regrade_calls[0]["enc_ids"], ["enc_new_01"])

    def test_hero_selector_rejects_static_jitter_speck_and_z_offset_unclamped_past_95(self) -> None:
        # Static biofilm speck with 1.1um net displacement and 6.8um/s jitter must NOT hijack Crossroads Camp!
        jitter_speck = {
            "track_id": 4237, "cx": 960.0, "cy": 540.0, "equiv_diam_um": 24.0,
            "focus_score": 4500.0, "speed_um_s": 6.8, "net_disp_um": 1.1,
            "total_travel_um": 16.0, "rel_disp_1s_px": 4.2, "confidence": 0.92,
            "hits": 25, "taxon_label": "Micro-Organism", "is_static_bg": False,
        }
        picked = StepAndCampChapterFollower.select_hero_subject([jitter_speck])
        self.assertIsNone(picked, "Stationary jitter speck (net_disp=1.1um) must NEVER be picked as hero!")

        # Learned map Z-offset must learn +113 deg shift without clamping at +95 deg!
        with tempfile.TemporaryDirectory() as td:
            client = MockAutoScopeClient()
            client.axis_pos["Z"] = -3120.0
            client.frame_sharpness = 18.0
            orig_qf = client.quick_focus

            def big_shift_qf(span_deg=65.0, full_range=False):
                res = orig_qf(span_deg=span_deg, full_range=full_range)
                client.axis_pos["Z"] = -3007.0  # Real +113 deg shift!
                client.frame_sharpness = 4800.0
                return res

            client.quick_focus = big_shift_qf  # type: ignore[method-assign]
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=Path(td))
            director = UnsupervisedObservatoryDirector(client=client, config=cfg, watchdog=wd, sleep_fn=lambda _s: None)
            director._navigate_to_habitat({"scan_id": "s1", "norm_x": 0.2, "norm_y": 0.3, "x_deg": -50.0, "y_deg": -300.0, "z_deg": -3120.0})
            self.assertGreater(director._map_z_offset_deg, 108.0, "Map Z-offset must track >95 deg shift cleanly!")

    def test_habitat_arrival_always_polishes_shoulder_and_curation_blocks_old_duplicate_chapters(self) -> None:
        from app.vision.story_director import ChapterRecord, StoryResult

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Arriving at a 650-sharpness tilt shoulder (above 220, dog>=28!) MUST still run fine_focus + local 55-deg rescue if <1500!
            client = MockAutoScopeClient()
            client.frame_sharpness = 650.0
            orig_vis = client._vision_snapshot

            def shoulder_vis():
                snap = orig_vis()
                snap["frame_metrics"]["dog_contrast"] = 65.0
                return snap

            client._vision_snapshot = shoulder_vis  # type: ignore[method-assign]
            ff_calls = {"n": 0}

            def shoulder_ff():
                ff_calls["n"] += 1
                client._rec("fine_focus")
                if ff_calls["n"] == 1:
                    client.frame_sharpness = 780.0  # Still stuck on tilt shoulder <1500!
                    return {"sharpness": 780.0}
                client.frame_sharpness = 4800.0  # After local 55-deg quick_focus -> true summit!
                return {"sharpness": 4800.0}

            client.fine_focus = shoulder_ff  # type: ignore[method-assign]
            wd = HardwareSafetyWatchdog(client=client, disk_path=root, disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=root)
            director = UnsupervisedObservatoryDirector(client=client, config=cfg, watchdog=wd, sleep_fn=lambda _s: None)
            _xyz, landed = director._ensure_habitat_razor_focus(reason="shoulder test")
            self.assertGreaterEqual(landed, 4000.0)
            qf_calls = [kw for n, kw in client.calls if n == "quick_focus"]
            self.assertEqual(len(qf_calls), 1)
            self.assertAlmostEqual(float(qf_calls[0]["span_deg"]), 55.0, delta=0.5)

            # 2) Post-cycle curation MUST refuse to stitch duplicate or historical pre-cycle chapters!
            old_clip = _make_synthetic_clip(root / "old_dec15.webm", n_frames=12, fps=20.0, size=(640, 360))
            client.encounters = [
                {"id": "enc_old_dec15", "video_path": str(old_clip), "quality_score": 86.7, "duration_s": 8.9},
            ]
            bad_story = StoryResult(
                story_id="story_dup_bad",
                title="Dup Story",
                taxon_label="Large Ciliate",
                chapters=[
                    ChapterRecord(1, "story_dup_bad", "enc_old_dec15", str(old_clip), "Ch 1", "Large Ciliate", {}, [0, 0], "clip_saved", 8.9, 86.7),
                    ChapterRecord(2, "story_dup_bad", "enc_old_dec15", str(old_clip), "Ch 2", "Large Ciliate", {}, [0, 0], "clip_saved", 8.9, 86.7),
                ],
                stop_reason="max_chapters_reached",
            )
            cur = director._run_post_cycle_curation(cycle_stories=[bad_story], pre_cycle_enc_ids={"enc_old_dec15"})
            self.assertEqual(cur["stitched_stories"], [], "Old/duplicate chapters must NEVER be stitched into a story!")

    def test_watchdog_recovers_cable_flex_via_x_nudge_and_longer_scan_debounce(self) -> None:
        clock = FakeClock()
        client = MockAutoScopeClient()
        client.axis_pos["X"] = -72.0
        state = {"nudged": False, "polls": 0}
        orig_get = client.get_stage_status
        orig_move = client.move_stage

        def flex_stage():
            state["polls"] += 1
            st = orig_get()
            if not state["nudged"]:
                st["online_count"] = 1
                st["axes"][1]["online"] = False
                st["axes"][2]["online"] = False
            return st

        def flex_move(axis: str, target_deg: float):
            if axis == "X" and target_deg > -70.0:
                state["nudged"] = True
            return orig_move(axis, target_deg)

        client.get_stage_status = flex_stage  # type: ignore[method-assign]
        client.move_stage = flex_move  # type: ignore[method-assign]
        wd = HardwareSafetyWatchdog(
            client=client, disk_usage_fn=FakeDiskUsage(free_gb=80.0),
            sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
        )
        rep = wd.check(halt_on_breach=True, during_scan=False)
        self.assertTrue(rep.ok, f"Cable-flex X nudge must recover online_count to 3/3, got: {rep.reasons}")
        self.assertTrue(state["nudged"])

    def test_fast_oasis_scout_peeks_swim_lane_and_bails_early_on_dead_habitat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.frame_sharpness = 4500.0
            client.axis_pos["Z"] = -2930.0
            client.z_max = -2400.0
            orig_st = client.get_stage_status
            def _st_headroom():
                st = orig_st()
                for ax in st.get("axes", []):
                    if ax.get("name") == "Z":
                        ax["max_deg"] = -2400.0
                        ax["effective_max_deg"] = -2400.0
                return st
            client.get_stage_status = _st_headroom  # type: ignore[method-assign]
            client.tracks = [
                # Only a stationary glass-wall diatom -> zero living swimmers!
                {
                    "track_id": 4696, "cx": 960.0, "cy": 540.0, "equiv_diam_um": 32.0,
                    "focus_score": 11500.0, "speed_um_s": 0.1, "net_disp_um": 0.4,
                    "confidence": 1.0, "hits": 50, "taxon_label": "Amoeba / Crawler", "is_static_bg": True,
                }
            ]
            wd = HardwareSafetyWatchdog(
                client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=Path(td))
            director = UnsupervisedObservatoryDirector(
                client=client, config=cfg, watchdog=wd, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            t_start = clock.monotonic()
            res = director._run_crossroads_camp({"x_deg": -49.5, "y_deg": -263.0, "z_deg": -2930.0}, dwell_s=110.0)
            elapsed = clock.monotonic() - t_start
            self.assertTrue(res["ok"])
            self.assertTrue(res["swim_lane_checked"], "Quiet glass wall must trigger +22 deg liquid swim-lane peek!")
            self.assertEqual(res["bail_reason"], "quiet_habitat_fast_bail")
            self.assertLess(elapsed, 60.0, f"Dead habitat must bail fast (<60s), took {elapsed:.1f}s")
            z_moves = [kw["target_deg"] for n, kw in client.calls if n == "move_stage" and kw.get("axis") == "Z"]
            self.assertIn(-2920.0, z_moves, "Swim-lane step must preload -12 deg below target Z!")
            self.assertIn(-2908.0, z_moves, "Swim-lane peek must land upward at wall_z + 22 deg (into liquid channel)!")

    def test_live_activity_scout_finds_and_prioritizes_teeming_edge_swarm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = MockAutoScopeClient()
            client.axis_limits = {
                "X": (-117.0, -6.0),
                "Y": (-389.0, -94.0),
                "Z": (-3850.0, -1960.0),
            }
            # Override get_stage_status & get_vision_status so only the top-left corner (X<-90, Y>-160) has a bold swarm!
            orig_stage = client.get_stage_status
            def _stage_with_limits():
                st = orig_stage()
                for ax in st.get("axes", []):
                    lo, hi = client.axis_limits.get(ax["name"], (None, None))
                    ax["min_deg"] = lo
                    ax["max_deg"] = hi
                    ax["effective_min_deg"] = lo
                    ax["effective_max_deg"] = hi
                return st
            client.get_stage_status = _stage_with_limits  # type: ignore[method-assign]

            orig_vis = client.get_vision_status
            def _vis_by_xy():
                v = orig_vis()
                v["frame_metrics"] = {"frame_sharpness": 350.0}
                if client.axis_pos["X"] <= -90.0 and client.axis_pos["Y"] >= -160.0:
                    v["tracks"] = [
                        {"track_id": 1, "equiv_diam_um": 18.0, "speed_um_s": 65.0, "net_disp_um": 25.0, "is_static_bg": False},
                        {"track_id": 2, "equiv_diam_um": 21.0, "speed_um_s": 40.0, "net_disp_um": 18.0, "is_static_bg": False},
                    ]
                else:
                    v["tracks"] = []
                return v
            client.get_vision_status = _vis_by_xy  # type: ignore[method-assign]

            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(hours=0.1, max_cycles=1, data_dir=Path(td))
            director = UnsupervisedObservatoryDirector(client=client, config=cfg, watchdog=wd, sleep_fn=lambda _s: None)
            director._cached_hotspots = [{"x_deg": -50.0, "y_deg": -250.0, "z_deg": -2600.0, "aoi_score": 60.0}]
            res = director.run_live_activity_scout(grid_x=4, grid_y=3)
            self.assertTrue(res["ran"])
            self.assertEqual(res["active_zones"], 1)
            self.assertGreaterEqual(res["injected_targets"], 3)
            self.assertLessEqual(director._cached_hotspots[0]["x_deg"], -90.0)
            self.assertGreaterEqual(director._cached_hotspots[0]["y_deg"], -160.0)

    def test_curation_stitches_oasis_highlight_mini_doc_from_two_high_q_camp_clips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = _make_synthetic_clip(root / "camp1.webm", n_frames=16, fps=20.0, size=(640, 360))
            c2 = _make_synthetic_clip(root / "camp2.webm", n_frames=16, fps=20.0, size=(640, 360))
            client = MockAutoScopeClient()
            client.encounters = [
                {"id": "enc_new_a", "taxon_label": "Large Ciliate", "quality_score": 96.8, "duration_s": 11.2, "video_path": str(c1), "behavior_tags": ["habitat_camp"]},
                {"id": "enc_new_b", "taxon_label": "Paramecium-like", "quality_score": 89.4, "duration_s": 9.2, "video_path": str(c2), "behavior_tags": ["habitat_camp"]},
                {"id": "enc_flagged", "taxon_label": "Stage-Pan", "quality_score": 96.0, "duration_s": 4.0, "video_path": str(c1), "behavior_tags": ["audit_flagged_stage_pan"]},
            ]
            wd = HardwareSafetyWatchdog(client=client, disk_path=root, disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=root)
            director = UnsupervisedObservatoryDirector(client=client, config=cfg, watchdog=wd, sleep_fn=lambda _s: None)
            cur = director._run_post_cycle_curation(cycle_stories=[], pre_cycle_enc_ids=set())
            self.assertEqual(len(cur["stitched_stories"]), 1, "2+ high-Q camp clips must auto-stitch an Oasis Highlight Mini-Doc!")
            self.assertEqual(cur["stitched_stories"][0]["chapters"], 2, "Audit-flagged clip must be excluded from Oasis Highlight Reel!")

    def test_crossroads_camp_holds_grace_during_active_recording(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.frame_sharpness = 4500.0
            client.axis_pos["Z"] = -2900.0
            orig_vis = client.get_vision_status

            def _vis_with_late_rec():
                st = orig_vis()
                elapsed = clock.monotonic()
                # Recording starts right at t=108s and runs until t=118s (past 110s dwell, inside +22s grace!)
                st["recording"] = (108.0 <= elapsed < 118.0)
                st["tracks"] = [
                    {
                        "track_id": 77, "cx": 960.0, "cy": 540.0, "equiv_diam_um": 35.0,
                        "focus_score": 8000.0, "speed_um_s": 40.0, "net_disp_um": 55.0,
                        "confidence": 0.9, "hits": 20, "taxon_label": "Large Ciliate", "is_static_bg": False,
                    }
                ]
                return st

            client.get_vision_status = _vis_with_late_rec  # type: ignore[method-assign]
            wd = HardwareSafetyWatchdog(
                client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            cfg = ShiftConfig(hours=0.1, max_cycles=1, map_on_first_cycle=False, pump_on_first_cycle=False, data_dir=Path(td))
            director = UnsupervisedObservatoryDirector(
                client=client, config=cfg, watchdog=wd, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            # Short 40s camp (<45s so fast-scout extension stays at exact 40s) with recording running 38s..48s!
            t0 = clock.monotonic()

            def _vis_short_rec():
                st = orig_vis()
                elapsed = clock.monotonic() - t0
                st["recording"] = (38.0 <= elapsed < 48.0)
                st["tracks"] = []
                return st

            client.get_vision_status = _vis_short_rec  # type: ignore[method-assign]
            res = director._run_crossroads_camp({"x_deg": -30.0, "y_deg": -240.0, "z_deg": -2900.0}, dwell_s=40.0)
            dur = clock.monotonic() - t0
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(dur, 48.0, f"Camp must NOT chop active recording at 40s dwell; exited at {dur:.1f}s!")
            self.assertLess(dur, 52.0, f"Camp must exit promptly once recording finishes at 48s; ran {dur:.1f}s!")

    def test_habitat_focus_skips_redundant_quick_focus_when_dog_zero_and_sharp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.frame_sharpness = 950.0
            qf_calls: list[dict] = []

            def _mock_qf(span_deg=95.0, full_range=False):
                qf_calls.append({"span_deg": span_deg, "full_range": full_range})
                return {"sharpness": 3500.0}

            orig_vis = client.get_vision_status
            def _vis_dog_zero():
                st = orig_vis()
                st["frame_metrics"] = {"frame_sharpness": 950.0, "dog_contrast": 0.0}
                return st

            client.quick_focus = _mock_qf  # type: ignore[attr-defined]
            client.get_vision_status = _vis_dog_zero  # type: ignore[method-assign]
            client.fine_focus = lambda: {"sharpness": 4200.0}  # type: ignore[method-assign]
            wd = HardwareSafetyWatchdog(
                client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client, config=ShiftConfig(data_dir=Path(td)), watchdog=wd,
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            _xyz, landed_sh = director._ensure_habitat_razor_focus(reason="unit test")
            self.assertEqual(len(qf_calls), 0, "dog_contrast=0.0 (uninitialized) with sharp=950 must NOT trigger wasteful 95 deg quick_focus!")
            self.assertEqual(landed_sh, 4200.0)

    def test_cycle2_bio_plane_uses_local_focus_and_ceiling_clipped_camp_fast_peeks_swim_lane(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.axis_pos["Z"] = -2853.0
            qf_calls: list[dict] = []
            fbp_calls: list[int] = []

            orig_stage = client.get_stage_status

            def _stage_with_zmax():
                st = orig_stage()
                for ax in st["axes"]:
                    if ax["name"] == "Z":
                        ax["max_deg"] = -2850.64
                        ax["effective_max_deg"] = -2850.64
                return st

            client.get_stage_status = _stage_with_zmax  # type: ignore[method-assign]
            client.quick_focus = lambda span_deg=95.0, full_range=False: (qf_calls.append({"span": span_deg}) or {"sharpness": 3100.0})  # type: ignore[attr-defined]
            client.fine_focus = lambda: {"sharpness": 3400.0}  # type: ignore[method-assign]
            orig_fbp = client.find_bio_plane
            client.find_bio_plane = lambda: (fbp_calls.append(1) or orig_fbp())  # type: ignore[method-assign]

            wd = HardwareSafetyWatchdog(
                client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client, config=ShiftConfig(data_dir=Path(td)), watchdog=wd,
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            director._map_z_offset_samples = 5
            director._map_z_offset_deg = 98.0

            res_bp = director._lock_safe_bio_plane(cycle_idx=2)
            self.assertEqual(res_bp.get("method"), "local_quick_focus")
            self.assertEqual(len(qf_calls), 1, "Cycle >= 2 must use gentle local quick_focus instead of 1000-deg find_bio_plane!")
            self.assertEqual(len(fbp_calls), 0, "Cycle >= 2 must skip full-range find_bio_plane when local focus >= 220!")

            # Now test fast 4s swim-lane drop when habitat is clipped <=5 deg below z_max with soft sharp=314
            client.tracks = []
            director._last_landed_sharpness = 314.0
            t0 = clock.monotonic()
            camp_res = director._run_crossroads_camp({"x_deg": -28.0, "y_deg": -263.9, "z_deg": -2853.0}, dwell_s=110.0)
            elapsed = clock.monotonic() - t0
            self.assertTrue(camp_res["swim_lane_checked"])
            self.assertEqual(camp_res["bail_reason"], "quiet_habitat_fast_bail")
            # 4s wall + 18s swim lane ≈ 22-25s (instead of 44s!)
            self.assertLess(elapsed, 30.0, f"Ceiling-clipped habitat must peek swim lane in 4s & bail <30s, took {elapsed:.1f}s!")

    def test_bio_plane_seeds_map_z_offset_and_rejects_lower_wall_poison(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.axis_pos["Z"] = -3060.0
            fbp_calls: list[int] = []
            client.quick_focus = lambda span_deg=95.0, full_range=False: {"sharpness": 7200.0}  # type: ignore[attr-defined]
            client.fine_focus = lambda: {"sharpness": 7569.0}  # type: ignore[method-assign]
            client.find_bio_plane = lambda: (fbp_calls.append(1) or {"z_deg": -3100.0, "sharpness": 1000.0})  # type: ignore[method-assign]

            wd = HardwareSafetyWatchdog(
                client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client, config=ShiftConfig(data_dir=Path(td)), watchdog=wd,
                sleep_fn=clock.sleep, monotonic_fn=clock.monotonic,
            )
            director._cached_hotspots = [
                {"x_deg": -50.0, "y_deg": -260.0, "z_deg": -3165.0},
                {"x_deg": -45.0, "y_deg": -240.0, "z_deg": -3160.0},
                {"x_deg": -30.0, "y_deg": -220.0, "z_deg": -3150.0},
            ]
            # 1) Cycle 1 bio-plane lock at Z=-3060 (sharp=7569) must IMMEDIATELY seed offset = +100 deg!
            director._lock_safe_bio_plane(cycle_idx=1)
            self.assertEqual(director._map_z_offset_samples, 1)
            self.assertAlmostEqual(director._map_z_offset_deg, 100.0, delta=1.0)

            # 2) Weak lower-wall arrival (sharp=737, Z=-3204 -> obs=-44 deg) MUST NOT poison offset!
            client.axis_pos["Z"] = -3204.0
            client.frame_sharpness = 737.0
            client.fine_focus = lambda: {"sharpness": 737.0}  # type: ignore[method-assign]
            client.quick_focus = lambda span_deg=95.0, full_range=False: {"sharpness": 737.0}  # type: ignore[attr-defined]
            director._navigate_to_habitat({"x_deg": -50.0, "y_deg": -260.0, "z_deg": -3160.0})
            self.assertAlmostEqual(director._map_z_offset_deg, 100.0, delta=1.0, msg="Weak lower-wall lock poisoned _map_z_offset_deg!")

            # 3) Cycle 2 ending in soft swim lane (sharp=59) must STILL skip 1,000-deg find_bio_plane!
            client.quick_focus = lambda span_deg=95.0, full_range=False: {"sharpness": 59.0}  # type: ignore[attr-defined]
            client.fine_focus = lambda: {"sharpness": 47.0}  # type: ignore[method-assign]
            res2 = director._lock_safe_bio_plane(cycle_idx=2)
            self.assertEqual(res2.get("method"), "local_quick_focus")
            self.assertEqual(len(fbp_calls), 0, "Cycle 2 must NOT run 1000-deg find_bio_plane when offset is already verified!")

    def test_specimen_revisit_queue_prioritizes_rare_taxa_and_clears_on_pump(self) -> None:
        from app.vision.story_director import SpecimenRevisitQueue

        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            q = SpecimenRevisitQueue(Path(td) / "revisit.json", monotonic_fn=clock.monotonic)
            q.record_sighting(-40.0, -250.0, -2400.0, "Agile Flagellate", quality_score=84.0)
            q.record_sighting(-60.0, -175.0, -2410.0, "Gonium pectorale (16-Cell)", quality_score=93.8, multi_org=2)
            top = q.pick_next_target(cooldown_s=1800.0)
            self.assertIsNotNone(top)
            assert top is not None
            self.assertIn("Gonium", top["label"])
            self.assertTrue(top["is_revisit_specimen"])
            q.mark_visit(-60.0, -175.0, produced_activity=True)
            # Cooled down -> next pick returns the second habitat
            nxt = q.pick_next_target(cooldown_s=1800.0)
            self.assertIsNotNone(nxt)
            assert nxt is not None
            self.assertEqual(nxt["label"], "Agile Flagellate")
            # Fresh pond pump clears pre-pump specimen locations
            q.clear_on_pump()
            self.assertEqual(q.count, 0)
            self.assertIsNone(q.pick_next_target())

    def test_step_pan_tilt_feedforward_and_foreground_aware_focus_gate(self) -> None:
        clock = FakeClock()
        client = MockAutoScopeClient()
        client.axis_pos = {"X": -50.0, "Y": -250.0, "Z": -3150.0}
        client.frame_sharpness = 80.0
        # Pan simulates moving X by +6.0 deg -> on tilt_a = +0.62, focal plane rises +3.72 deg!
        orig_pan = client.pan_px

        def pan_and_shift(dx_norm: float, dy_norm: float, backlash_comp: bool = True, stream: bool = False) -> dict:
            res = orig_pan(dx_norm, dy_norm, backlash_comp=backlash_comp, stream=stream)
            client.axis_pos["X"] = -50.0 + 6.0
            client.axis_pos["Y"] = -250.0
            client.frame_sharpness = 42.0  # Global drops because bright debris left FOV
            # Active organism IS sharp (>=320 focus)!
            client.tracks = [{"track_id": 77, "is_static_bg": False, "misses": 0, "focus_score": 680.0}]
            return res

        client.pan_px = pan_and_shift  # type: ignore[method-assign]
        follower = StepAndCampChapterFollower(client=client, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)
        follower.set_tilt_plane(0.62, -0.19)

        _res, did_focus = follower._execute_step_pan(dx_norm=0.2, dy_norm=0.0, pan_focus_max_sharpness=75.0)
        self.assertFalse(did_focus, "Must NOT run 15s fine_focus when active foreground organism is sharp (focus=680)!")
        z_moves = [kw["target_deg"] for n, kw in client.calls if n == "move_stage" and kw.get("axis") == "Z"]
        self.assertEqual(len(z_moves), 1, f"Expected direct upward tilt Z feed-forward, got {z_moves}")
        self.assertAlmostEqual(z_moves[0], -3150.0 + 3.72, delta=0.1)

        # Downward pan (-6 deg X -> -3.72 deg Z) with NO sharp tracks MUST preload -10.5 deg & trigger fine_focus!
        client.calls.clear()
        client.axis_pos = {"X": -50.0, "Y": -250.0, "Z": -3150.0}
        client.frame_sharpness = 80.0

        def pan_down_blurry(dx_norm: float, dy_norm: float, backlash_comp: bool = True, stream: bool = False) -> dict:
            res = orig_pan(dx_norm, dy_norm, backlash_comp=backlash_comp, stream=stream)
            client.axis_pos["X"] = -50.0 - 6.0
            client.axis_pos["Y"] = -250.0
            client.frame_sharpness = 35.0
            client.tracks = [{"track_id": 77, "is_static_bg": False, "misses": 0, "focus_score": 110.0}]
            return res

        client.pan_px = pan_down_blurry  # type: ignore[method-assign]
        _res2, did_focus2 = follower._execute_step_pan(dx_norm=-0.2, dy_norm=0.0, pan_focus_max_sharpness=75.0)
        self.assertTrue(did_focus2, "Genuine post-pan blur (max_fg=110) must still trigger fine_focus")
        z_moves2 = [kw["target_deg"] for n, kw in client.calls if n == "move_stage" and kw.get("axis") == "Z"]
        self.assertEqual(len(z_moves2), 2, f"Downward tilt feed-forward must preload -10.5 deg before landing, got {z_moves2}")
        self.assertLess(z_moves2[0], z_moves2[1] - 9.0)
        self.assertAlmostEqual(z_moves2[1], -3150.0 - 3.72, delta=0.1)

    def test_seed_from_scan_loads_hotspots_map_specimens_and_tilt_plane(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.get_scan_hotspots = lambda scan_id, top_k=20: {  # type: ignore[method-assign]
                "hotspots": [{"scan_id": scan_id, "x_deg": -50.0, "y_deg": -240.0, "z_deg": -2750.0, "score": 95.0}]
            }
            client.get_scan_specimens = lambda scan_id: {  # type: ignore[attr-defined]
                "specimens": [
                    {"source": "map", "label": "Gonium 4-Cell Tetrad", "x_deg": -69.1, "y_deg": -233.0, "z_deg": -2773.8},
                    {"source": "live_clip", "label": "Ignored Clip", "x_deg": -40.0, "y_deg": -250.0, "z_deg": -2740.0},
                ]
            }
            client.get_scans_status = lambda: {  # type: ignore[method-assign]
                "scans": [
                    {"id": "scan_seed", "status": "DONE", "focus_surface": {"plane": [0.6185, -0.1889, -2780.4]}}
                ]
            }
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            director = UnsupervisedObservatoryDirector(
                client=client, config=ShiftConfig(data_dir=Path(td)), watchdog=wd, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
            )
            hs = director.seed_from_scan("scan_seed")
            self.assertGreater(len(hs), 0)
            self.assertEqual(director.revisit_queue.count, 1)
            self.assertIsNotNone(director.chapter_follower._tilt_plane_ab)
            assert director.chapter_follower._tilt_plane_ab is not None
            self.assertAlmostEqual(director.chapter_follower._tilt_plane_ab[0], 0.6185, places=4)
            self.assertAlmostEqual(director.chapter_follower._tilt_plane_ab[1], -0.1889, places=4)

    def test_quality_v2_auto_outputs_and_live_scout_dynamic_neighbor_z(self) -> None:
        """Quality v2 calibrated thresholds trigger Oasis Mini-Doc, SR photo, and Revisit Queue for Q=68-76 clips,
        and live_activity_scout omits stale z_deg_abs on soft stations & extrapolated neighbors."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.axis_pos = {"X": -50.0, "Y": -240.0, "Z": -2500.0}
            # Fake clip files + telemetry so oasis stitching, SR, and revisit queue all exercise full path
            c1 = td_p / "c1.webm"
            c2 = td_p / "c2.webm"
            c1.write_bytes(b"fake")
            c2.write_bytes(b"fake")
            tel = td_p / "t1.jsonl"
            tel.write_text(json.dumps({"stage": {"X": -29.1, "Y": -241.7, "Z": -2490.8}}) + "\n", encoding="utf-8")
            client.encounters = [
                {
                    "id": "enc_v2_a",
                    "quality_score": 74.0,
                    "uniqueness_score": 68.0,
                    "duration_s": 2.6,
                    "taxon_label": "Giant Turquoise Ciliate",
                    "behavior_tags": ["1080p", "cinema_tripod_fixed"],
                    "video_path": str(c1),
                    "telemetry_path": str(tel),
                    "max_sharp_microbes": 1,
                },
                {
                    "id": "enc_v2_b",
                    "quality_score": 67.5,
                    "uniqueness_score": 44.0,
                    "duration_s": 2.2,
                    "taxon_label": "Emerald Ciliate",
                    "behavior_tags": ["1080p", "cinema_tripod_fixed"],
                    "video_path": str(c2),
                    "telemetry_path": str(tel),
                    "max_sharp_microbes": 1,
                },
            ]
            stitched_calls = []
            sr_calls = []

            def fake_stitch(**kw):
                stitched_calls.append(kw)
                Path(kw["out_webm_path"]).write_bytes(b"stitched")
                return {"ok": True}

            def fake_sr(enc, pdir):
                sr_calls.append(enc["id"])
                return {"id": f"photo_{enc['id']}"}

            wd = HardwareSafetyWatchdog(client=client, disk_path=td_p, disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(data_dir=td_p),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
                stitch_fn=fake_stitch,
                sr_extract_fn=fake_sr,
            )
            post = director._run_post_cycle_curation(cycle_stories=[], pre_cycle_enc_ids=set())
            self.assertEqual(len(stitched_calls), 1, f"Expected Oasis Mini-Doc on Q=74/67.5 clips: {post}")
            self.assertEqual(sr_calls, ["enc_v2_a"], f"Expected SR photo on Q=74.0 / 2.6s clip: {post}")
            self.assertGreaterEqual(post["revisit_added"], 1, f"Expected Revisit Queue add on Q=74.0: {post}")

            # Verify live scout omits stale z_deg_abs on soft stations (sharp < 400) & neighbor spots
            client.frame_sharpness = 260.0  # Soft (<400) but above 250
            client.tracks = [
                {"track_id": 5, "is_static_bg": False, "hits": 10, "speed_um_s": 25.0, "net_disp_um": 30.0, "equiv_diam_um": 28.0}
            ]
            res_sc = director.run_live_activity_scout(grid_x=2, grid_y=2)
            self.assertTrue(res_sc["ran"])
            neighbors = [sp for sp in director._cached_hotspots if sp.get("source") == "live_swarm_neighbor"]
            self.assertGreater(len(neighbors), 0)
            self.assertTrue(all("z_deg_abs" not in sp for sp in neighbors), "Neighbors must track live learned Z offset")
            soft_direct = [sp for sp in director._cached_hotspots if sp.get("source") == "live_activity_scout"]
            self.assertTrue(all("z_deg_abs" not in sp for sp in soft_direct), "Soft scout stations must not pin stale z_deg_abs")

    def test_rotifer_and_odd_creature_smooth_cinema_follow(self) -> None:
        """Rotifers (including edge sightings) & odd/macro morphotypes must trigger Smooth Cinema Follow
        (preset='cinema_follow', camp_xy=False, zoom='1.0', lock_vision_target) and classify cleanly."""
        from app.vision.classifier import classify_track_morphology

        guess = classify_track_morphology(
            equiv_diam_um=42.0,
            bbox_w_px=140,
            bbox_h_px=62,
            speed_um_s=18.0,
            net_disp_um=45.0,
            total_travel_um=95.0,
            um_per_px=0.55,
        )
        self.assertEqual(guess.group, "rotifer", f"Elongated flexing 42um swimmer must classify as rotifer: {guess}")

        # Routine small oval ciliate should NOT trigger odd follow, while edge-sighted rotifer MUST!
        tracks = [
            {
                "track_id": 10, "is_static_bg": False, "misses": 0, "focus_score": 2400.0, "hits": 12,
                "equiv_diam_um": 18.0, "speed_um_s": 32.0, "net_disp_um": 40.0, "total_travel_um": 55.0,
                "bbox": [900, 500, 34, 30], "taxon_label": "Oval Ciliate", "taxon_group": "oval_ciliate",
            },
            {
                "track_id": 99, "is_static_bg": False, "misses": 0, "focus_score": 1800.0, "hits": 6,
                "equiv_diam_um": 44.0, "speed_um_s": 16.0, "net_disp_um": 24.0, "total_travel_um": 40.0,
                "bbox": [30, 520, 120, 52], "taxon_label": "Rotifer / Grazer", "taxon_group": "rotifer",
            },
        ]
        pick = StepAndCampChapterFollower.select_odd_follow_subject(tracks)
        self.assertIsNotNone(pick)
        assert pick is not None
        self.assertEqual(pick["track_id"], 99)
        self.assertTrue(pick["is_rotifer_priority"])

        # Routine small oval alone returns None (stays on clean tripod camp!)
        self.assertIsNone(StepAndCampChapterFollower.select_odd_follow_subject([tracks[0]]))

        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.tracks = [tracks[1]]
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            director = UnsupervisedObservatoryDirector(
                client=client, config=ShiftConfig(data_dir=Path(td)), watchdog=wd, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
            )
            res = director._run_smooth_creature_follow(pick, dwell_s=2.0)
            self.assertTrue(res["ok"])
            mission_calls = [kw for name, kw in client.calls if name == "set_vision_mission"]
            self.assertTrue(
                any(m.get("preset") == "cinema_follow" and m.get("camp_xy") is False for m in mission_calls),
                f"Expected cinema_follow camp_xy=False mission call, got {mission_calls}",
            )
            lock_calls = [kw for name, kw in client.calls if name == "lock_vision_target"]
            self.assertTrue(any(c.get("track_id") == 99 for c in lock_calls))

    def test_live_scout_canonical_map_z_never_double_adds_offset(self) -> None:
        """Audit #34: live_activity_scout must follow the 3D tilt plane and store canonical map-plane z_deg
        so learning +173 deg Z-offset later NEVER double-adds +173 deg into the glass ceiling."""
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.axis_pos = {"X": -40.0, "Y": -240.0, "Z": -2460.0}
            client.frame_sharpness = 260.0
            client.tracks = [
                {"track_id": 5, "is_static_bg": False, "hits": 10, "speed_um_s": 22.0, "net_disp_um": 28.0, "equiv_diam_um": 24.0}
            ]
            wd = HardwareSafetyWatchdog(client=client, disk_path=Path(td), disk_usage_fn=FakeDiskUsage(free_gb=80.0))
            director = UnsupervisedObservatoryDirector(
                client=client, config=ShiftConfig(data_dir=Path(td)), watchdog=wd, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
            )
            # Tilt plane from an hours-old map (offset ~ +173 deg below current Z=-2460)
            director._map_tilt_plane_abc = (0.55, -0.20, -2660.0)
            director._map_z_offset_deg = 0.0
            director._map_z_offset_samples = 0

            res = director.run_live_activity_scout(grid_x=2, grid_y=2)
            self.assertTrue(res["ran"])
            neighbors = [sp for sp in director._cached_hotspots if sp.get("source") == "live_swarm_neighbor"]
            self.assertGreater(len(neighbors), 0)
            nb = neighbors[0]
            expected_map_z = 0.55 * nb["x_deg"] - 0.20 * nb["y_deg"] - 2660.0
            self.assertAlmostEqual(nb["z_deg"], expected_map_z, delta=0.2)
            # Now simulate Visit #1 learning +173 deg offset: target_z = nb["z_deg"] + 173 MUST stay near -2460, NOT -2287!
            director._map_z_offset_deg = 173.0
            director._map_z_offset_samples = 1
            pred_target_z = nb["z_deg"] + director._map_z_offset_deg
            self.assertLess(abs(pred_target_z - (expected_map_z + 173.0)), 0.5)
            self.assertLess(pred_target_z, -2380.0, f"Must NEVER double-add offset into ceiling: {pred_target_z}")

    def test_objective_aware_filming_look_40x_raw_wb_vs_10x_darkfield(self) -> None:
        """40x / 100x oblique illumination must select look_mode='raw_wb' across all filming/scout/follow/camp
        paths (preserving digital_zoom='auto' on tripod camps and '1.0' on cinema_follow), while 10x stays
        'darkfield' and explicit ShiftConfig.filming_look_mode overrides work cleanly."""
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock()
            client = MockAutoScopeClient()
            client.active_objective = "40x"
            wd = HardwareSafetyWatchdog(
                client=client,
                disk_path=Path(td),
                disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(data_dir=Path(td)),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            self.assertEqual(director._preferred_filming_look(), "raw_wb")
            self.assertEqual(director.chapter_follower._preferred_filming_look(), "raw_wb")

            client.active_objective = "100x"
            self.assertEqual(director._preferred_filming_look(), "raw_wb")

            client.active_objective = "10x"
            self.assertEqual(director._preferred_filming_look(), "darkfield")
            self.assertEqual(director.chapter_follower._preferred_filming_look(), "darkfield")

            client.active_objective = "4x"
            self.assertEqual(director._preferred_filming_look(), "darkfield")

            # Explicit override in ShiftConfig wins even on 40x
            client.active_objective = "40x"
            dir_ov = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(data_dir=Path(td), filming_look_mode="darkfield"),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            self.assertEqual(dir_ov._preferred_filming_look(), "darkfield")
            self.assertEqual(dir_ov.chapter_follower._preferred_filming_look(), "darkfield")

            # Verify live 40x Crossroads Camp -> raw_wb + auto zoom
            client.calls.clear()
            client.tracks = []
            director._run_crossroads_camp({"x_deg": -50.0, "y_deg": -180.0, "z_deg": -3300.0}, dwell_s=2.0)
            optics_camp = [kw for n, kw in client.calls if n == "set_vision_optics"]
            self.assertTrue(
                any(o.get("look_mode") == "raw_wb" and o.get("digital_zoom") == "auto" for o in optics_camp),
                f"Expected raw_wb + auto on 40x crossroads camp, got {optics_camp}",
            )

            # Verify live 40x Smooth Cinema Follow -> raw_wb + zoom 1.0 during follow, raw_wb + auto on exit
            client.calls.clear()
            interior_rot = {
                "track_id": 55, "cx": 960.0, "cy": 540.0, "bbox": [900, 515, 120, 50],
                "equiv_diam_um": 44.0, "focus_score": 2100.0, "hits": 9, "speed_um_s": 18.0,
                "net_disp_um": 24.0, "total_travel_um": 35.0, "taxon_label": "Bdelloid Rotifer",
                "taxon_group": "rotifer", "is_static_bg": False,
            }
            client.tracks = [interior_rot]
            director._run_smooth_creature_follow(interior_rot, dwell_s=1.0)
            optics_fol = [kw for n, kw in client.calls if n == "set_vision_optics"]
            self.assertGreaterEqual(len(optics_fol), 2)
            self.assertEqual(optics_fol[0], {"look_mode": "raw_wb", "digital_zoom": "1.0"})
            self.assertEqual(optics_fol[-1], {"look_mode": "raw_wb", "digital_zoom": "auto"})

            # Verify live 40x Live Activity Scout -> raw_wb + auto
            client.calls.clear()
            director.run_live_activity_scout(grid_x=2, grid_y=2)
            optics_scout = [kw for n, kw in client.calls if n == "set_vision_optics"]
            self.assertTrue(
                any(o.get("look_mode") == "raw_wb" and o.get("digital_zoom") == "auto" for o in optics_scout),
                f"Expected raw_wb + auto on 40x live scout, got {optics_scout}",
            )

            # Verify live 40x StepAndCampChapterFollower -> raw_wb + auto
            client.calls.clear()
            director.chapter_follower.follow_organism_story(
                initial_hero=interior_rot, max_chapters=1, chapter_dwell_s=1.0, poll_interval_s=0.2, ignore_cooldown=True
            )
            optics_story = [kw for n, kw in client.calls if n == "set_vision_optics"]
            self.assertTrue(
                any(o.get("look_mode") == "raw_wb" and o.get("digital_zoom") == "auto" for o in optics_story),
                f"Expected raw_wb + auto on 40x chapter story, got {optics_story}",
            )

            # Switch back to 10x -> crossroads camp immediately returns to darkfield + auto
            client.active_objective = "10x"
            client.calls.clear()
            director._run_crossroads_camp({"x_deg": -50.0, "y_deg": -180.0, "z_deg": -3300.0}, dwell_s=2.0)
            optics_10x = [kw for n, kw in client.calls if n == "set_vision_optics"]
            self.assertTrue(
                any(o.get("look_mode") == "darkfield" and o.get("digital_zoom") == "auto" for o in optics_10x),
                f"Expected darkfield + auto on 10x crossroads camp, got {optics_10x}",
            )

    def test_track_pulsation_ratios_distinguish_telescoping_rotifer_from_static_debris(self) -> None:
        """TrackedMicrobe area_pulsation_ratio & extent_pulsation_ratio must cleanly separate an anchored
        telescoping rotifer (low centroid net_disp) from a rigid static debris speck at zero extra image cost."""
        from app.vision.tracker import Detection, TrackedMicrobe

        rot = TrackedMicrobe(
            track_id=1060,
            bbox=(930, 990, 60, 75),
            cx=960.0,
            cy=1027.0,
            area_px=2600.0,
            focus_score=2400.0,
            peak_focus_score=2400.0,
            motion_cue=16.0,
        )
        debris = TrackedMicrobe(
            track_id=2001,
            bbox=(930, 995, 62, 68),
            cx=961.0,
            cy=1029.0,
            area_px=2800.0,
            focus_score=2800.0,
            peak_focus_score=2800.0,
            motion_cue=8.0,
        )

        # Simulate 14 frames (~1.4s): rotifer rhythmically stretches & retracts while anchored near bottom border
        rot_cycle = [
            (60, 75, 2600.0), (64, 96, 3400.0), (68, 122, 4500.0), (72, 148, 5400.0),
            (72, 160, 5800.0), (70, 152, 5500.0), (66, 126, 4400.0), (62, 98, 3300.0),
            (60, 78, 2700.0), (62, 88, 3100.0), (68, 130, 4700.0), (72, 156, 5700.0),
            (68, 120, 4200.0), (60, 80, 2750.0),
        ]
        for idx, (rw, rh, r_area) in enumerate(rot_cycle, start=1):
            ts = 100.0 + idx * 0.1
            rot.predict(0.1, (0.0, 0.0), frame_shape=(1080, 1920))
            rot.update(
                Detection(
                    bbox=(960 - rw // 2, 1070 - rh, rw, rh),
                    cx=960.0,
                    cy=1027.0 - (idx % 3),  # tiny anchored centroid wobble (< 3 px!)
                    area_px=r_area,
                    focus_score=2400.0,
                    motion_cue=16.0,
                ),
                dt=0.1,
                timestamp=ts,
            )
            dw = 62 + (idx % 2)
            dh = 68 + ((idx + 1) % 2)
            debris.predict(0.1, (0.0, 0.0), frame_shape=(1080, 1920))
            debris.update(
                Detection(
                    bbox=(961 - dw // 2, 1068 - dh, dw, dh),
                    cx=961.0,
                    cy=1029.0,
                    area_px=2800.0 + (idx % 2) * 35.0,
                    focus_score=2800.0,
                    motion_cue=8.0,
                ),
                dt=0.1,
                timestamp=ts,
            )

        rot_d = rot.to_dict(um_per_px=0.65)
        deb_d = debris.to_dict(um_per_px=0.65)

        self.assertGreaterEqual(rot_d["area_pulsation_ratio"], 0.22, f"Expected rotifer area pulsation >=0.22: {rot_d}")
        self.assertGreaterEqual(rot_d["extent_pulsation_ratio"], 0.18, f"Expected rotifer extent pulsation >=0.18: {rot_d}")
        self.assertGreaterEqual(rot_d["major_um"], 60.0)
        self.assertLess(deb_d["area_pulsation_ratio"], 0.08, f"Static debris must have low area pulsation: {deb_d}")
        self.assertLess(deb_d["extent_pulsation_ratio"], 0.08, f"Static debris must have low extent pulsation: {deb_d}")

        # Verify select_odd_follow_subject rejects border debris and picks the border telescoping rotifer
        deb_d["border_clipped"] = True
        rot_d["border_clipped"] = True
        self.assertIsNone(
            StepAndCampChapterFollower.select_odd_follow_subject([deb_d]),
            "Static border debris with tiny pulsation & low net_disp must be rejected!",
        )
        picked = StepAndCampChapterFollower.select_odd_follow_subject([deb_d, rot_d])
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked["track_id"], 1060)
        self.assertTrue(picked["edge_telescoping"])
        self.assertEqual(picked.get("odd_follow_reason"), "edge_telescoping")

    def test_border_edge_telescoping_rotifer_centering_nudge_and_bounds_clamp(self) -> None:
        """Border-edge telescoping macro-organism must be flagged edge_telescoping and receive ONE gentle
        stage-bounds-clamped centering pan_px + 1.2s settle BEFORE locking & filming in cinema_follow."""
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock(start=3000.0)
            client = MockAutoScopeClient()
            client.active_objective = "40x"

            # Giant ~150 um anchored bdelloid rotifer at bottom-center border (low net_disp, unclassified taxon!)
            edge_rotifer = {
                "track_id": 1060,
                "bbox": [910, 955, 100, 120],
                "cx": 960.0,
                "cy": 1025.0,
                "vx_px_s": 0.0,
                "vy_px_s": -8.0,
                "equiv_diam_um": 52.0,
                "major_um": 150.0,
                "focus_score": 2400.0,
                "hits": 12,
                "misses": 0,
                "speed_um_s": 4.0,
                "net_disp_um": 3.5,
                "total_travel_um": 9.0,
                "area_pulsation_ratio": 0.42,
                "extent_pulsation_ratio": 0.36,
                "border_clipped": True,
                "taxon_label": "Micro-Organism",
                "taxon_group": "microbe",
                "is_static_bg": False,
            }
            centered_rotifer = dict(
                edge_rotifer,
                track_id=1065,
                bbox=[910, 500, 100, 120],
                cx=960.0,
                cy=560.0,
                border_clipped=False,
            )

            pick = StepAndCampChapterFollower.select_odd_follow_subject([edge_rotifer], frame_size=(1920, 1080))
            self.assertIsNotNone(pick)
            assert pick is not None
            self.assertEqual(pick["track_id"], 1060)
            self.assertTrue(pick["edge_telescoping"])
            self.assertEqual(pick["odd_follow_reason"], "edge_telescoping")

            client.tracks = [edge_rotifer]
            client.pan_post_tracks_queue = [[centered_rotifer]]
            pan_ts: dict[str, float] = {}
            orig_pan = client.pan_px
            orig_lock = client.lock_vision_target

            def _timed_pan(dx_norm: float, dy_norm: float, backlash_comp: bool = True, stream: bool = False) -> dict:
                pan_ts["pan"] = clock.monotonic()
                return orig_pan(dx_norm, dy_norm, backlash_comp=backlash_comp, stream=stream)

            def _timed_lock(track_id: Optional[int]) -> dict:
                pan_ts["lock"] = clock.monotonic()
                return orig_lock(track_id)

            client.pan_px = _timed_pan  # type: ignore[method-assign]
            client.lock_vision_target = _timed_lock  # type: ignore[method-assign]

            wd = HardwareSafetyWatchdog(
                client=client,
                disk_path=Path(td),
                disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(data_dir=Path(td)),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )

            res = director._run_smooth_creature_follow(pick, dwell_s=2.0)
            self.assertTrue(res["ok"])
            self.assertTrue(res["centered_from_edge"])

            # Verify ONE gentle pan_px pulled bottom-edge rotifer UP (dy_norm < 0) BEFORE cinema_follow & lock
            call_names = [n for n, _ in client.calls]
            pan_indices = [i for i, n in enumerate(call_names) if n == "pan_px"]
            mission_indices = [i for i, (n, kw) in enumerate(client.calls) if n == "set_vision_mission" and kw.get("preset") == "cinema_follow"]
            lock_indices = [i for i, n in enumerate(call_names) if n == "lock_vision_target"]
            self.assertEqual(len(pan_indices), 1, f"Expected exactly 1 centering pan_px call, got {pan_indices}")
            self.assertLess(pan_indices[0], mission_indices[0], "Centering nudge must happen BEFORE cinema_follow mission")
            self.assertLess(pan_indices[0], lock_indices[0], "Centering nudge must happen BEFORE lock_vision_target")

            pan_kw = client.calls[pan_indices[0]][1]
            self.assertTrue(pan_kw["backlash_comp"])
            self.assertLess(pan_kw["dy_norm"], -0.20, f"Bottom-edge rotifer must pan UP (dy_norm < -0.20): {pan_kw}")
            self.assertLess(abs(pan_kw["dx_norm"]), 0.05)
            self.assertLessEqual((pan_kw["dx_norm"] ** 2 + pan_kw["dy_norm"] ** 2) ** 0.5, 0.3801)
            # Verify >= 1.2s settle occurred between pan_px and lock_vision_target
            self.assertGreaterEqual(pan_ts["lock"] - pan_ts["pan"], 1.2)
            # Verify post-pan re-acquired centered track ID (1065) was locked
            lock_kw = client.calls[lock_indices[0]][1]
            self.assertEqual(lock_kw["track_id"], 1065)
            # Verify 40x look_mode='raw_wb' + zoom='1.0' used on cinema_follow
            optics_calls = [kw for n, kw in client.calls if n == "set_vision_optics"]
            self.assertEqual(optics_calls[0], {"look_mode": "raw_wb", "digital_zoom": "1.0"})

            # Verify stage-bounds clamping scales nudge safely near Y soft limit
            client.deg_per_px_matrix = [[0.005, 0.0], [0.0, 0.005]]
            client.axis_pos["Y"] = -40.8  # Only 0.8 deg below Y_max=-40.0 (0.6 deg with 0.2 deg safety margin!)
            st_tight = client.get_stage_status()
            dx_c, dy_c = StepAndCampChapterFollower.compute_edge_centering_pan(
                edge_rotifer, frame_size=(1920, 1080), stage_status=st_tight, max_pan_norm=0.38
            )
            self.assertAlmostEqual(dx_c, 0.0, places=3)
            self.assertLess(dy_c, 0.0)
            # Expected un-clamped dy_norm=-0.38 -> d_sy=+1.368 deg; clamped to 0.6 deg -> |dy_c| <= 0.17
            self.assertGreaterEqual(dy_c, -0.175, f"Stage-bounds clamp failed near Y_max: dy_c={dy_c}")

            # Verify interior candidate does NOT issue a redundant centering pan_px
            client.calls.clear()
            client.tracks = [centered_rotifer]
            res_int = director._run_smooth_creature_follow(centered_rotifer, dwell_s=1.0)
            self.assertFalse(res_int["centered_from_edge"])
            self.assertEqual([n for n, _ in client.calls if n == "pan_px"], [])


if __name__ == "__main__":
    unittest.main()
