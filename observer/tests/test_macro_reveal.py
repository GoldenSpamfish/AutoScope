"""Unit tests for Cinematic Macro Reveal Pan & Z-Glide recording, safety clamping, and cancellation."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from app.hardware.dynamixel import (
    ADDR_GOAL_POSITION,
    ADDR_GOAL_PWM,
    ADDR_PROFILE_ACCEL,
    ADDR_PROFILE_VEL,
    DEFAULT_BAUD,
    DynamixelStageController,
    to_signed32,
)
from app.mcp_server import mcp, record_macro_reveal as mcp_record_macro_reveal
from app.server import VisionMacroRevealRequest
from app.vision.autonomy import AutonomyController
from app.vision.recorder import EncounterCatalog, EncounterRecorder
from tests.test_dynamixel import FakeBus, FakePacketHandler, FakePortHandler, FakeXL430


class _DummyRelay:
    def get_status(self) -> dict:
        return {"connected": False, "running": False, "port": None}


class _InstrumentedStagePacketHandler(FakePacketHandler):
    """Records all XYZ goal positions, Z PWM writes, and glide profile writes."""

    def write2ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        res = super().write2ByteTxRx(ph, sid, addr, val)
        if sid == 3 and addr == ADDR_GOAL_PWM:
            log = getattr(ph.bus, "z_pwm_writes", None)
            if log is not None:
                log.append(int(val))
        return res

    def write4ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        res = super().write4ByteTxRx(ph, sid, addr, val)
        if addr == ADDR_GOAL_POSITION:
            raw_goal = to_signed32(val)
            log = getattr(ph.bus, "axis_raw_goals", None)
            if log is not None and sid in log:
                log[sid].append(raw_goal)
        elif addr == ADDR_PROFILE_VEL:
            vlog = getattr(ph.bus, "vel_writes", None)
            if vlog is not None and sid in vlog:
                vlog[sid].append(int(val))
        elif addr == ADDR_PROFILE_ACCEL:
            alog = getattr(ph.bus, "accel_writes", None)
            if alog is not None and sid in alog:
                alog[sid].append(int(val))
        return res


class _SyntheticMacroCamera:
    """Deterministic synthetic microscope camera rendering frames from live stage (X, Y, Z)."""

    def __init__(
        self,
        frame_fn: Callable[[float, float, float, int], np.ndarray],
        stage: DynamixelStageController,
        width: int = 1920,
        height: int = 1080,
    ) -> None:
        self._frame_fn = frame_fn
        self._stage = stage
        self._width = int(width)
        self._height = int(height)
        self._seq = 0
        self.streaming = True

    def get_status(self) -> dict:
        return {
            "streaming": self.streaming,
            "width": self._width,
            "height": self._height,
            "fps": 20.0,
        }

    def set_overlay_renderer(self, _hook) -> None:
        pass

    def _xyz(self) -> tuple[float, float, float]:
        with self._stage._lock:
            return (
                float(self._stage._axes["X"].position_deg),
                float(self._stage._axes["Y"].position_deg),
                float(self._stage._axes["Z"].position_deg),
            )

    def get_latest_bgr(self) -> tuple[int, float, Optional[np.ndarray]]:
        if not self.streaming:
            return self._seq, time.monotonic(), None
        self._seq += 1
        x, y, z = self._xyz()
        return self._seq, time.monotonic(), self._frame_fn(x, y, z, self._seq)

    def wait_for_bgr_frame(self, last_seq: int, timeout_s: float = 0.2) -> tuple[int, float, Optional[np.ndarray]]:
        return self.get_latest_bgr()


def _make_1080p_macro_filament_renderer() -> Callable[[float, float, float, int], np.ndarray]:
    """Build a crisp 1920x1080 synthetic 40x brightfield/raw_wb scene of a giant filamentous alga
    wider than a single 40x FOV, shifting smoothly with (X, Y) and varying focus with Z."""
    h, w = 1080, 1920
    canvas_h, canvas_w = h + 400, w + 800
    canvas = np.full((canvas_h, canvas_w, 3), (208, 214, 218), dtype=np.uint8)
    # Draw a long segmented green filamentous alga / giant desmid across >2400 px
    cy0 = canvas_h // 2
    for seg in range(18):
        cx = 220 + seg * 125
        cy = cy0 + int(round(55.0 * np.sin(seg * 0.45)))
        cv2.ellipse(canvas, (cx, cy), (58, 32), 12.0 * np.cos(seg * 0.4), 0, 360, (42, 132, 58), -1)
        cv2.ellipse(canvas, (cx, cy), (58, 32), 12.0 * np.cos(seg * 0.4), 0, 360, (22, 62, 28), 3)
        # Internal pyrenoids & chloroplast bands for rich high-frequency sharpness
        for k in (-22, 0, 22):
            cv2.circle(canvas, (cx + k, cy), 8, (18, 86, 32), -1)
            cv2.circle(canvas, (cx + k, cy), 4, (90, 195, 110), -1)

    def _render(x_deg: float, y_deg: float, z_deg: float, seq: int) -> np.ndarray:
        # Smoothly pan window across the oversized canvas based on (X, Y) stage motion + gentle seq drift
        ox = int(np.clip(400 + round((x_deg + 50.0) * 60.0) + (seq % 12) * 2, 0, canvas_w - w))
        oy = int(np.clip(200 + round((y_deg + 200.0) * 60.0), 0, canvas_h - h))
        return canvas[oy : oy + h, ox : ox + w].copy()

    return _render


def _make_z_focus_renderer(best_z: float, width: int = 640, height: int = 360) -> Callable[[float, float, float, int], np.ndarray]:
    """Synthetic specimen that peaks sharply at `best_z` and blurs progressively away from `best_z`."""
    base = np.full((height, width, 3), (205, 210, 212), dtype=np.uint8)
    cx, cy = width // 2, height // 2
    for dx in (-110, -55, 0, 55, 110):
        cv2.ellipse(base, (cx + dx, cy), (26, 18), 0, 0, 360, (36, 128, 52), -1)
        cv2.ellipse(base, (cx + dx, cy), (26, 18), 0, 0, 360, (16, 48, 22), 2)
        cv2.circle(base, (cx + dx, cy), 5, (140, 220, 150), -1)

    def _render(_x_deg: float, _y_deg: float, z_deg: float, _seq: int) -> np.ndarray:
        dz = abs(z_deg - best_z)
        if dz <= 1.0:
            return base.copy()
        sigma = min(12.0, 0.35 + 0.55 * dz)
        return cv2.GaussianBlur(base, (0, 0), sigma)

    return _render


class TestMacroReveal(unittest.TestCase):
    def _make_stage(
        self,
        mem_path: Path,
        x_deg: float = -50.0,
        y_deg: float = -200.0,
        z_deg: float = -2400.0,
        x_bounds: tuple[float, float] = (-110.0, -10.0),
        y_bounds: tuple[float, float] = (-350.0, -100.0),
        z_min_deg: float = -2500.0,
        z_max_deg: float = -2300.0,
        z_ceiling_deg: Optional[float] = -2320.0,
        z_up_sign: int = 1,
        active_objective: str = "40x",
    ) -> tuple[DynamixelStageController, FakeBus]:
        xy_tpd = 4096.0 / 360.0
        z_tpd = (4096.0 * 1.5) / 360.0
        s1 = FakeXL430(1, raw_pos=int(round(x_deg * xy_tpd)), mode=4, baud=DEFAULT_BAUD)
        s2 = FakeXL430(2, raw_pos=int(round(y_deg * xy_tpd)), mode=4, baud=DEFAULT_BAUD)
        s3 = FakeXL430(3, raw_pos=int(round(z_deg * z_tpd)), mode=4, baud=DEFAULT_BAUD)
        bus = FakeBus({1: s1, 2: s2, 3: s3})
        bus.z_pwm_writes = []  # type: ignore[attr-defined]
        bus.axis_raw_goals = {1: [], 2: [], 3: []}  # type: ignore[attr-defined]
        bus.vel_writes = {1: [], 2: [], 3: []}  # type: ignore[attr-defined]
        bus.accel_writes = {1: [], 2: [], 3: []}  # type: ignore[attr-defined]

        class BoundPort(FakePortHandler):
            pass

        BoundPort.bus = bus
        ctrl = DynamixelStageController(
            memory_path=mem_path,
            port_handler_cls=BoundPort,
            packet_handler_cls=_InstrumentedStagePacketHandler,
        )
        ctrl.connect(port="COM9")
        with ctrl._lock:
            for name, lo, hi in (("X", x_bounds[0], x_bounds[1]), ("Y", y_bounds[0], y_bounds[1])):
                ax = ctrl._axes[name]
                ax.zero_raw = 0
                ax.homed = True
                ax.recovery_status = "homed"
                ax.min_pos_ticks = ax.deg_to_logical_ticks(lo)
                ax.max_pos_ticks = ax.deg_to_logical_ticks(hi)

            ax_z = ctrl._axes["Z"]
            ax_z.zero_raw = 0
            ax_z.homed = True
            ax_z.recovery_status = "homed"
            ax_z.min_pos_ticks = ax_z.deg_to_logical_ticks(z_min_deg)
            ax_z.max_pos_ticks = ax_z.deg_to_logical_ticks(z_max_deg)

            ctrl._calibration["active_objective"] = active_objective
            ctrl._calibration["z_up_sign"] = int(z_up_sign)
            obj = ctrl._calibration["objectives"][active_objective]
            obj["z_min_deg"] = float(z_min_deg)
            obj["z_max_deg"] = float(z_max_deg)
            obj["z_ceiling_deg"] = float(z_ceiling_deg) if z_ceiling_deg is not None else None
            obj["parfocal_z_deg"] = float(z_deg)
            obj["calibrated"] = True
            ctrl._refresh_snapshots_locked()
            ctrl._save_memory_locked(force=True)

        bus.z_pwm_writes.clear()  # type: ignore[attr-defined]
        for k in bus.axis_raw_goals:  # type: ignore[attr-defined]
            bus.axis_raw_goals[k].clear()  # type: ignore[attr-defined]
        for k in bus.vel_writes:  # type: ignore[attr-defined]
            bus.vel_writes[k].clear()  # type: ignore[attr-defined]
        for k in bus.accel_writes:  # type: ignore[attr-defined]
            bus.accel_writes[k].clear()  # type: ignore[attr-defined]
        return ctrl, bus

    def test_xy_macro_reveal_pan_native_1080p_not_discarded_and_cataloged(self) -> None:
        """Smooth XY reveal pan (pan_dx=2.0, pan_dy=1.0) saves native 1920x1080 WebM + best_frame + 16:9 best_crop
        with 'macro_reveal' & 'slow_pan' tags in CatalogDB and is never discarded for cumDrift or too_static."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            stage, bus = self._make_stage(mem_path, x_deg=-50.0, y_deg=-200.0, z_deg=-2400.0)
            try:
                cam = _SyntheticMacroCamera(_make_1080p_macro_filament_renderer(), stage, width=1920, height=1080)
                cat = EncounterCatalog(Path(tmp) / "cat")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)
                auto.set_optics_display(look_mode="raw_wb")

                res = auto.record_macro_reveal(
                    pan_dx_deg=2.0,
                    pan_dy_deg=1.0,
                    z_sweep_deg=0.0,
                    centered=True,
                    duration_s=3.0,
                    settle_s=0.1,
                    pan_vel=8,
                    look_mode="raw_wb",
                    label="40x Giant Filament Macro Reveal",
                    return_to_start=True,
                )

                self.assertTrue(res["ok"], f"Macro reveal failed unexpectedly: {res}")
                self.assertFalse(res["cancelled"])
                self.assertEqual(res["video_width"], 1920)
                self.assertEqual(res["video_height"], 1080)
                self.assertGreaterEqual(res["duration_s"], 2.5)
                self.assertGreater(res["sharpness"], 50.0)

                # Verify actual travel closely matches requested (dx=2.0, dy=1.0, dz=0.0)
                self.assertAlmostEqual(res["travel_deg"]["dx"], 2.0, delta=0.25)
                self.assertAlmostEqual(res["travel_deg"]["dy"], 1.0, delta=0.25)
                self.assertAlmostEqual(res["travel_deg"]["dz"], 0.0, delta=0.25)

                # Verify files on disk: native 1920x1080 WebM + best_frame.jpg + 16:9 best_crop.jpg
                vp = Path(res["video_path"])
                bf = Path(res["best_frame_path"])
                bc = Path(res["best_crop_path"])
                self.assertTrue(vp.exists() and vp.stat().st_size > 1000)
                self.assertEqual(vp.suffix.lower(), ".webm")
                self.assertTrue(bf.exists() and bf.stat().st_size > 1000)
                self.assertTrue(bc.exists() and bc.stat().st_size > 1000)

                cap = cv2.VideoCapture(str(vp))
                self.assertTrue(cap.isOpened())
                vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                n_read = 0
                while True:
                    ok_f, fr = cap.read()
                    if not ok_f or fr is None:
                        break
                    n_read += 1
                cap.release()
                self.assertEqual((vw, vh), (1920, 1080))
                self.assertGreaterEqual(n_read, 15)

                bf_img = cv2.imread(str(bf))
                bc_img = cv2.imread(str(bc))
                self.assertIsNotNone(bf_img)
                self.assertIsNotNone(bc_img)
                self.assertEqual(bf_img.shape[:2], (1080, 1920))
                crop_aspect = bc_img.shape[1] / float(bc_img.shape[0])
                self.assertAlmostEqual(crop_aspect, 16.0 / 9.0, delta=0.03)

                # Verify SQLite CatalogDB persistence, tags, label, and regrade protection
                enc = cat.get_encounter(res["id"])
                self.assertIsNotNone(enc)
                tags = enc["behavior_tags"]
                self.assertIn("macro_reveal", tags)
                self.assertIn("slow_pan", tags)
                self.assertIn("1080p", tags)
                self.assertEqual(enc["taxon_label"], "40x Giant Filament Macro Reveal")
                self.assertGreater(float(enc["quality_score"]), 40.0)

                # Re-grading catalog MUST preserve macro_reveal quality (never crush to <= 20 as static/stage_pan)
                rg = cat.regrade_encounter(res["id"])
                self.assertIsNotNone(rg)
                self.assertGreater(float(rg["quality_after"]), 40.0)

                # Verify stage returned cleanly to start (-50.0, -200.0)
                x_end, _, _ = stage.read_axis_live("X")
                y_end, _, _ = stage.read_axis_live("Y")
                self.assertAlmostEqual(x_end, -50.0, delta=0.25)
                self.assertAlmostEqual(y_end, -200.0, delta=0.25)

                # Verify direct EncounterRecorder(capture_mode="macro_reveal") also bypasses discard_if_poor=True
                rec = EncounterRecorder(cat)
                frame_static = _make_1080p_macro_filament_renderer()(-50.0, -200.0, -2400.0, 1)
                eid2 = rec.start(
                    frame_shape=(1080, 1920),
                    fps=20.0,
                    objective="40x",
                    track_id=0,
                    capture_mode="macro_reveal",
                    reveal_tags=["slow_pan"],
                )
                for step in range(12):
                    shifted = np.roll(frame_static, shift=step * 18, axis=1)
                    rec.write_frame(shifted, None, {"X": -50.0 + step * 0.2, "Y": -200.0, "Z": -2400.0})
                done2 = rec.stop(discard_if_poor=True, async_finalize=False, auto_stabilize=True)
                self.assertIsNotNone(done2)
                self.assertFalse(done2.get("discarded", False))
                self.assertIn("macro_reveal", done2["behavior_tags"])
                self.assertIsNotNone(cat.get_encounter(eid2))
            finally:
                stage.shutdown()

    def test_z_focus_glide_clamps_to_limits_and_ceiling_for_both_z_up_signs(self) -> None:
        """Smooth Z-focus glide (z_sweep_deg=24.0) strictly clamps inside [z_min_deg, z_max_deg] and
        z_ceiling_deg for BOTH z_up_sign=+1 and z_up_sign=-1, and enforces goal_pwm <= _z_pwm_cap."""
        # Case A: z_up_sign = +1 (+Z moves UP toward lens; ceiling at -2320 is UPPER hard stop)
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory_pos.json"
            stage, bus = self._make_stage(
                mem_path,
                z_deg=-2326.0,         # 6 deg below coverslip ceiling -> centered 24 deg sweep would request -2314!
                z_min_deg=-2500.0,
                z_max_deg=-2300.0,
                z_ceiling_deg=-2320.0,
                z_up_sign=1,
            )
            try:
                cam = _SyntheticMacroCamera(_make_z_focus_renderer(best_z=-2330.0), stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_pos")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                res = auto.record_macro_reveal(
                    pan_dx_deg=0.0,
                    pan_dy_deg=0.0,
                    z_sweep_deg=24.0,
                    centered=True,
                    duration_s=3.0,
                    settle_s=0.05,
                    pan_vel=8,
                    return_to_start=True,
                )
                self.assertTrue(res["ok"], f"Z-glide (+1) failed: {res}")
                self.assertIn("macro_reveal", res["behavior_tags"])
                self.assertIn("z_glide", res["behavior_tags"])

                # Planned endpoints must be strictly clamped to [-2500, -2320]
                self.assertGreaterEqual(res["endpoints_deg"]["start"]["Z"], -2500.0)
                self.assertLessEqual(res["endpoints_deg"]["end"]["Z"], -2320.0)

                # Every single physical Z Goal Position written to servo ID 3 must stay strictly within limits!
                z_tpd = stage._axes["Z"].ticks_per_deg
                z_goals_deg = [g / z_tpd for g in bus.axis_raw_goals[3]]  # type: ignore[attr-defined]
                self.assertGreater(len(z_goals_deg), 0)
                for zg in z_goals_deg:
                    self.assertGreaterEqual(zg, -2500.15, f"Z goal {zg:.2f} violated z_min_deg=-2500")
                    self.assertLessEqual(zg, -2319.85, f"Z goal {zg:.2f} violated z_ceiling_deg=-2320 (+1)")

                # Every Z Goal PWM write must obey <= _z_pwm_cap
                z_pwms = bus.z_pwm_writes  # type: ignore[attr-defined]
                self.assertGreater(len(z_pwms), 0)
                for p in z_pwms:
                    self.assertLessEqual(p, stage._z_pwm_cap, f"Z Goal PWM {p} exceeded cap {stage._z_pwm_cap}")
            finally:
                stage.shutdown()

        # Case B: z_up_sign = -1 (-Z moves UP toward lens; ceiling at -2480 is LOWER hard stop!)
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory_neg.json"
            stage, bus = self._make_stage(
                mem_path,
                z_deg=-2474.0,         # 6 deg above coverslip ceiling (-2480) -> centered 24 deg sweep would request -2486!
                z_min_deg=-2500.0,
                z_max_deg=-2300.0,
                z_ceiling_deg=-2480.0,
                z_up_sign=-1,
            )
            try:
                cam = _SyntheticMacroCamera(_make_z_focus_renderer(best_z=-2470.0), stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_neg")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                res = auto.record_macro_reveal(
                    pan_dx_deg=0.0,
                    pan_dy_deg=0.0,
                    z_sweep_deg=24.0,
                    centered=True,
                    duration_s=3.0,
                    settle_s=0.05,
                    pan_vel=8,
                    return_to_start=True,
                )
                self.assertTrue(res["ok"], f"Z-glide (-1) failed: {res}")
                self.assertIn("macro_reveal", res["behavior_tags"])
                self.assertIn("z_glide", res["behavior_tags"])

                # Planned endpoints must be strictly clamped to [-2480, -2300] (NEVER < -2480!)
                self.assertGreaterEqual(res["endpoints_deg"]["start"]["Z"], -2480.0)
                self.assertLessEqual(res["endpoints_deg"]["end"]["Z"], -2300.0)

                # Every single physical Z Goal Position written (including backlash preload!) must obey >= -2480!
                z_tpd = stage._axes["Z"].ticks_per_deg
                z_goals_deg = [g / z_tpd for g in bus.axis_raw_goals[3]]  # type: ignore[attr-defined]
                self.assertGreater(len(z_goals_deg), 0)
                for zg in z_goals_deg:
                    self.assertGreaterEqual(zg, -2480.15, f"Z goal {zg:.2f} violated z_ceiling_deg=-2480 (-1)")
                    self.assertLessEqual(zg, -2299.85, f"Z goal {zg:.2f} violated z_max_deg=-2300 (-1)")

                for p in bus.z_pwm_writes:  # type: ignore[attr-defined]
                    self.assertLessEqual(p, stage._z_pwm_cap, f"Z Goal PWM {p} exceeded cap {stage._z_pwm_cap}")
            finally:
                stage.shutdown()

    def test_stop_all_cancellation_aborts_cleanly_and_restores_hold_focus_and_recorder(self) -> None:
        """Calling stage.stop_all() mid-reveal cancels promptly, closes recorder cleanly with zero
        orphaned encounters, and restores hold_focus & auto_record state."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory_cancel.json"
            stage, _bus = self._make_stage(mem_path, x_deg=-50.0, y_deg=-200.0, z_deg=-2400.0)
            try:
                cam = _SyntheticMacroCamera(_make_z_focus_renderer(best_z=-2400.0), stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_cancel")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                # Enable hold_focus and auto_record before reveal
                auto.set_hold_focus(True)
                with auto._lock:
                    auto._auto_record = True
                self.assertTrue(auto._hold_focus_enabled)

                result_holder: dict = {}

                def _worker() -> None:
                    result_holder["res"] = auto.record_macro_reveal(
                        pan_dx_deg=4.0,
                        pan_dy_deg=2.0,
                        z_sweep_deg=12.0,
                        centered=True,
                        duration_s=10.0,
                        settle_s=0.1,
                        pan_vel=6,
                        return_to_start=True,
                    )

                t0 = time.monotonic()
                th = threading.Thread(target=_worker, daemon=True)
                th.start()
                time.sleep(0.45)
                stage.stop_all(release_torque=False)
                th.join(timeout=4.0)
                elapsed = time.monotonic() - t0

                self.assertFalse(th.is_alive(), "record_macro_reveal hung after stop_all()")
                self.assertLess(elapsed, 3.0, f"Cancellation took too long ({elapsed:.2f}s)")

                res = result_holder.get("res") or {}
                self.assertFalse(res.get("ok"))
                self.assertTrue(res.get("cancelled"))
                self.assertFalse(auto.recorder.is_recording)
                self.assertFalse(auto._manual_direct_rec)
                self.assertFalse(auto._focus_busy)
                self.assertTrue(auto._hold_focus_enabled, "hold_focus was not restored in finally!")
                self.assertTrue(auto._auto_record, "auto_record was not restored in finally!")
                self.assertEqual(len(cat.list_encounters(limit=20)), 0, "Aborted reveal left orphan encounter in catalog")
            finally:
                try:
                    auto.set_hold_focus(False)
                except Exception:
                    pass
                stage.shutdown()

    def test_api_schema_and_mcp_tool_registration_and_safety_caps(self) -> None:
        """Verify VisionMacroRevealRequest defaults/bounds and MCP record_macro_reveal tool + safety caps."""
        req = VisionMacroRevealRequest()
        self.assertEqual(req.pan_dx_deg, 0.0)
        self.assertEqual(req.pan_dy_deg, 0.0)
        self.assertEqual(req.z_sweep_deg, 0.0)
        self.assertTrue(req.centered)
        self.assertEqual(req.duration_s, 8.0)
        self.assertEqual(req.settle_s, 0.8)
        self.assertEqual(req.pan_vel, 8)
        self.assertTrue(req.return_to_start)

        tools = asyncio.run(mcp.list_tools())
        names = {t.name for t in tools}
        self.assertIn("record_macro_reveal", names)

        with self.assertRaises(ValueError):
            mcp_record_macro_reveal(duration_s=1.0)
        with self.assertRaises(ValueError):
            mcp_record_macro_reveal(duration_s=60.0)
        with self.assertRaises(ValueError):
            mcp_record_macro_reveal(pan_vel=2)
        with self.assertRaises(ValueError):
            mcp_record_macro_reveal(pan_vel=40)
        with self.assertRaises(ValueError):
            mcp_record_macro_reveal(pan_dx_deg=200.0)
        with self.assertRaises(ValueError):
            mcp_record_macro_reveal(z_sweep_deg=400.0)

    def test_sub_min_velocity_timed_pacing_for_40x_slow_dolly(self) -> None:
        """Slow 40x XY dolly (1.8 deg over 4.0s -> req_vel ~0.55 < 1.0) streams smooth progressive
        S-curve waypoints at vel=1 instead of sprinting to the end in one jump."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory_slow.json"
            stage, bus = self._make_stage(mem_path, x_deg=-50.0, y_deg=-200.0, z_deg=-2400.0)
            try:
                cam = _SyntheticMacroCamera(_make_1080p_macro_filament_renderer(), stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_slow")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                t0 = time.monotonic()
                res = auto.record_macro_reveal(
                    pan_dx_deg=1.8,
                    pan_dy_deg=-0.9,
                    z_sweep_deg=0.0,
                    centered=True,
                    duration_s=4.0,
                    settle_s=0.05,
                    pan_vel=6,
                    look_mode="raw_wb",
                    label="40x Ultra-Slow Paced Dolly",
                    return_to_start=True,
                )
                elapsed = time.monotonic() - t0

                self.assertTrue(res["ok"], f"Slow paced dolly failed: {res}")
                self.assertGreaterEqual(elapsed, 3.2, f"Slow dolly sprinted too fast ({elapsed:.2f}s)")
                self.assertAlmostEqual(res["travel_deg"]["dx"], 1.8, delta=0.25)
                self.assertAlmostEqual(res["travel_deg"]["dy"], -0.9, delta=0.25)

                # Must have written multiple progressive X goal waypoints (>= 8 unique ticks)
                unique_x_goals = set(bus.axis_raw_goals[1])  # type: ignore[attr-defined]
                self.assertGreaterEqual(
                    len(unique_x_goals),
                    8,
                    f"Expected progressive S-curve waypoints, got only {len(unique_x_goals)} unique X goals",
                )
                # Vel=1 must have been commanded during paced glide
                self.assertIn(1, bus.vel_writes[1])  # type: ignore[attr-defined]
            finally:
                stage.shutdown()

    def test_centered_z_glide_uses_focal_center_dwell_curve(self) -> None:
        """Centered 3D Z-glide slows down sharply across the central focal volume (>= 60% of Z waypoints
        within the central +-25% of the Z sweep) rather than lingering in the blurry outer bokeh."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory_zdwell.json"
            stage, bus = self._make_stage(
                mem_path,
                x_deg=-50.0,
                y_deg=-200.0,
                z_deg=-2400.0,
                z_min_deg=-2500.0,
                z_max_deg=-2300.0,
                z_ceiling_deg=-2320.0,
                z_up_sign=1,
            )
            try:
                cam = _SyntheticMacroCamera(_make_z_focus_renderer(best_z=-2400.0), stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_zdwell")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                res = auto.record_macro_reveal(
                    pan_dx_deg=0.0,
                    pan_dy_deg=0.0,
                    z_sweep_deg=24.0,
                    centered=True,
                    duration_s=3.5,
                    settle_s=0.05,
                    pan_vel=8,
                    look_mode="raw_wb",
                    label="40x Focal-Center Dwell Z-Glide",
                    return_to_start=False,
                )
                self.assertTrue(res["ok"], f"Focal-dwell Z-glide failed: {res}")
                z_tpd = stage._axes["Z"].ticks_per_deg
                # Skip first 2 pre-position/backlash moves; inspect glide waypoints strictly inside [-2412, -2388]
                z_goals = [g / z_tpd for g in bus.axis_raw_goals[3]]  # type: ignore[attr-defined]
                glide_pts = [zg for zg in z_goals[2:] if -2412.2 <= zg <= -2387.8]
                self.assertGreaterEqual(len(glide_pts), 12, f"Expected paced Z waypoints, got {len(glide_pts)}")
                # Central sharp zone = +-6 deg around -2400 (which is 50% of total 24 deg span -> linear gives 50%,
                # Focal-Center Dwell curve puts ~76% of waypoints inside +-6 deg!)
                in_sharp_core = sum(1 for zg in glide_pts if abs(zg - (-2400.0)) <= 6.0)
                frac_core = in_sharp_core / float(len(glide_pts))
                self.assertGreaterEqual(
                    frac_core,
                    0.65,
                    f"Expected >= 65% of Z-glide waypoints inside sharp central core, got {frac_core:.2%}",
                )
            finally:
                stage.shutdown()


if __name__ == "__main__":
    unittest.main()
