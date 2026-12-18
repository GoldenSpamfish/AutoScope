"""Unit tests for guarded autonomous objective Z-discovery & soft-limit auto-calibration."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from dynamixel_sdk import COMM_SUCCESS

from app.hardware.dynamixel import (
    ADDR_GOAL_POSITION,
    ADDR_GOAL_PWM,
    ADDR_PRESENT_LOAD,
    ADDR_PRESENT_POSITION,
    DEFAULT_BAUD,
    DynamixelStageController,
    StageLimitError,
    to_signed32,
    to_unsigned32,
)
from app.mcp_server import discover_objective_planes as mcp_discover_objective_planes
from app.mcp_server import mcp
from app.server import VisionDiscoverObjectiveRequest
from app.vision.autonomy import AutonomyController, analyze_discovery_frame
from app.vision.recorder import EncounterCatalog
from tests.test_dynamixel import FakeBus, FakePacketHandler, FakePortHandler, FakeXL430


class _DummyRelay:
    def get_status(self) -> dict:
        return {"connected": False, "running": False, "port": None}


class _SyntheticOpticalCamera:
    """Deterministic synthetic microscope camera rendering frames from live stage Z position."""

    def __init__(self, frame_fn: Callable[[float], np.ndarray], stage: DynamixelStageController) -> None:
        self._frame_fn = frame_fn
        self._stage = stage
        self._seq = 0
        self.streaming = True

    def get_status(self) -> dict:
        return {"streaming": self.streaming, "width": 640, "height": 480, "fps": 30.0}

    def set_overlay_renderer(self, _hook) -> None:
        pass

    def _current_z(self) -> float:
        with self._stage._lock:
            return float(self._stage._axes["Z"].position_deg)

    def get_latest_bgr(self) -> tuple[int, float, Optional[np.ndarray]]:
        if not self.streaming:
            return self._seq, time.monotonic(), None
        self._seq += 1
        return self._seq, time.monotonic(), self._frame_fn(self._current_z())

    def wait_for_bgr_frame(self, last_seq: int, timeout_s: float = 0.5) -> tuple[int, float, Optional[np.ndarray]]:
        return self.get_latest_bgr()


class _InstrumentedPacketHandler(FakePacketHandler):
    """Records all Z Goal Position & Goal PWM writes and supports deterministic load-spike injection."""

    def __init__(self, proto: float) -> None:
        super().__init__(proto)

    def write2ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        res = super().write2ByteTxRx(ph, sid, addr, val)
        if sid == 3 and addr == ADDR_GOAL_PWM:
            log = getattr(ph.bus, "z_pwm_writes", None)
            if log is not None:
                log.append(int(val))
        return res

    def write4ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        res = super().write4ByteTxRx(ph, sid, addr, val)
        if sid == 3 and addr == ADDR_GOAL_POSITION:
            s = ph.bus.servos.get(sid)
            if s is not None:
                raw_goal = to_signed32(val)
                log = getattr(ph.bus, "z_raw_goals", None)
                if log is not None:
                    log.append(raw_goal)
                load_hook = getattr(ph.bus, "z_load_hook", None)
                if load_hook is not None:
                    load_tenths = int(round(float(load_hook(raw_goal)) * 10.0))
                    s.regs[ADDR_PRESENT_LOAD] = load_tenths & 0xFFFF
        return res


def _build_dual_wall_renderer(
    wall_1_z: float,
    wall_2_z: float,
    ramp_lo_z: float,
    ramp_hi_z: float,
    z_up_sign: int = 1,
    empty: bool = False,
    frosted: bool = False,
) -> Callable[[float], np.ndarray]:
    """Build a realistic 40x oblique-darkfield frame generator with mean=5 -> 175 ramp and razor-thin walls."""
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    oblique_grad = 0.88 + 0.24 * (xx / float(w))

    # Pre-render static sharp feature templates for both walls so tests run blazingly fast!
    def _make_wall_layer(seed: int, polarity: float, n_fine: int, n_macro: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        fine_layer = np.zeros((h, w), dtype=np.float32)
        macro_layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_fine):
            cx = int(rng.integers(75, w - 75))
            cy = int(rng.integers(60, h - 60))
            rx = int(rng.integers(3, 10))
            ry = int(rng.integers(2, 7))
            ang = float(rng.uniform(0.0, 180.0))
            cv2.ellipse(fine_layer, (cx, cy), (rx, ry), ang, 0, 360, polarity, -1)
        for _ in range(n_macro):
            cx = int(rng.integers(90, w - 90))
            cy = int(rng.integers(75, h - 75))
            rad = int(rng.integers(10, 18))
            cv2.circle(macro_layer, (cx, cy), rad, polarity * 0.65, -1)
        return fine_layer, macro_layer

    w1_fine, w1_macro = _make_wall_layer(101, 1.0, 48, 8)
    w2_fine, w2_macro = _make_wall_layer(202, -1.0, 36, 6)

    def _render(z_deg: float) -> np.ndarray:
        # Ramp illumination mean smoothly from 5 (far away from lens) to 175 (near lens)
        denom = float(z_up_sign) * (ramp_hi_z - ramp_lo_z)
        if abs(denom) < 1e-3:
            t = 0.5
        else:
            t = float(np.clip((float(z_up_sign) * (z_deg - ramp_lo_z)) / denom, 0.0, 1.0))
        mean_bg = 5.0 + 170.0 * t
        img = mean_bg * oblique_grad

        if not empty:
            for wall_z, fl, ml, amp_scale in (
                (wall_1_z, w1_fine, w1_macro, 1.15),
                (wall_2_z, w2_fine, w2_macro, 0.90),
            ):
                dz = abs(z_deg - wall_z)
                contrast = max(34.0, mean_bg * 0.52) * amp_scale
                # Razor-thin ~5 deg FWHM fine channel wall texture
                if dz <= 32.0:
                    s_fine = 0.35 + 0.85 * dz
                    img = img + cv2.GaussianBlur(fl * contrast, (0, 0), s_fine)
                # Broad oblique bokeh halo from macro wall debris/biofilm visible ~35 deg before wall
                if dz <= 48.0:
                    s_macro = 1.2 + 0.30 * dz
                    atten = float(np.exp(-0.5 * (dz / 26.0) ** 2))
                    img = img + cv2.GaussianBlur(ml * contrast * atten, (0, 0), s_macro)

        rng = np.random.default_rng(int(round(abs(z_deg) * 17.0)) % 99991 + 3)
        if frosted:
            img = img + rng.normal(0.0, 26.0, (h, w)).astype(np.float32)
        else:
            # Realistic camera read + Poisson-like shot noise that grows strongly with brightness!
            noise_std = 1.0 + 0.25 * float(np.sqrt(max(1.0, mean_bg)))
            img = img + rng.normal(0.0, noise_std, (h, w)).astype(np.float32)

        u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    return _render


class TestObjectiveDiscovery(unittest.TestCase):
    def _make_stage(
        self,
        mem_path: Path,
        z_start_deg: float = -2750.0,
        z_up_sign: int = 1,
        ref_10x_parfocal: float = -2550.0,
        obj_active: str = "40x",
        cal_10x_matrix: Optional[list[list[float]]] = None,
        cal_40x: bool = False,
        cal_40x_matrix: Optional[list[list[float]]] = None,
    ) -> tuple[DynamixelStageController, FakeBus, FakeXL430]:
        s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
        s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
        # Z gear_ratio = 1.5 -> ticks_per_deg = 4096 * 1.5 / 360 = 17.06667
        z_ticks_per_deg = (4096.0 * 1.5) / 360.0
        z_raw0 = int(round(z_start_deg * z_ticks_per_deg))
        s3 = FakeXL430(3, raw_pos=z_raw0, mode=4, baud=DEFAULT_BAUD)
        bus = FakeBus({1: s1, 2: s2, 3: s3})
        bus.z_pwm_writes = []  # type: ignore[attr-defined]
        bus.z_raw_goals = []   # type: ignore[attr-defined]
        bus.z_load_hook = None  # type: ignore[attr-defined]

        class BoundPort(FakePortHandler):
            pass

        BoundPort.bus = bus
        ctrl = DynamixelStageController(
            memory_path=mem_path,
            port_handler_cls=BoundPort,
            packet_handler_cls=_InstrumentedPacketHandler,
        )
        ctrl.connect(port="COM9")
        # Align logical Z=0 to raw 0 so raw_goal / ticks_per_deg == logical Z deg
        with ctrl._lock:
            ax_z = ctrl._axes["Z"]
            ax_z.zero_raw = 0
            ax_z.homed = True
            ax_z.recovery_status = "homed"
            ctrl._calibration["z_up_sign"] = int(z_up_sign)
            obj10 = ctrl._calibration["objectives"]["10x"]
            obj10["parfocal_z_deg"] = float(ref_10x_parfocal)
            obj10["deg_per_px_matrix"] = cal_10x_matrix or [
                [0.002946, -0.004266],
                [0.004090, 0.002825],
            ]
            obj10["calibrated"] = True
            obj40 = ctrl._calibration["objectives"]["40x"]
            obj40["parfocal_z_deg"] = None
            obj40["z_min_deg"] = None
            obj40["z_max_deg"] = None
            obj40["z_ceiling_deg"] = None
            obj40["calibrated"] = bool(cal_40x)
            if cal_40x_matrix is not None:
                obj40["deg_per_px_matrix"] = cal_40x_matrix
            ctrl._calibration["active_objective"] = obj_active
            ax_z.min_pos_ticks = None
            ax_z.max_pos_ticks = None
            ctrl._refresh_snapshots_locked()
            ctrl._save_memory_locked(force=True)
        # Clear connect-time setup writes so tests observe only discovery motion writes
        bus.z_pwm_writes.clear()  # type: ignore[attr-defined]
        bus.z_raw_goals.clear()   # type: ignore[attr-defined]
        return ctrl, bus, s3

    def _raw_goals_to_deg(self, stage: DynamixelStageController, raw_goals: list[int]) -> list[float]:
        tpd = stage._axes["Z"].ticks_per_deg
        return [g / tpd for g in raw_goals]

    def test_analyze_discovery_frame_immune_to_brightness_ramp_and_frosted_diffuser(self) -> None:
        """Lighting-normalized DoG must stay flat on mean=5->175 empty ramps & reject frosted grain while peaking on walls."""
        empty_fn = _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2100.0, empty=True)
        frosted_fn = _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2100.0, empty=True, frosted=True)
        walls_fn = _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2100.0, empty=False)

        # Empty ramp across mean=5 -> 175 stays near zero
        for z in (-2800.0, -2600.0, -2423.0, -2272.0, -2100.0):
            m = analyze_discovery_frame(empty_fn(z), objective="40x")
            self.assertLess(m["score"], 15.0, f"Empty ramp at Z={z} falsely spiked: {m}")
            self.assertLess(m["dog_norm_e"], 0.015)

        # Uniform frosted diffuser is cleanly rejected
        m_frost = analyze_discovery_frame(frosted_fn(-2423.0), objective="40x")
        self.assertEqual(m_frost["score"], 0.0)
        self.assertTrue(m_frost["uniform_noise_only"])

        # Both razor-thin walls peak dramatically above quiet mid-channel water
        m_w1 = analyze_discovery_frame(walls_fn(-2423.0), objective="40x")
        m_mid = analyze_discovery_frame(walls_fn(-2348.0), objective="40x")
        m_w2 = analyze_discovery_frame(walls_fn(-2272.0), objective="40x")
        self.assertGreater(m_w1["score"], 150.0)
        self.assertGreater(m_w2["score"], 150.0)
        self.assertLess(m_mid["score"], 25.0)
        self.assertGreater(m_w2["mean_luma"], m_w1["mean_luma"] + 20.0)

    def test_dual_wall_40x_discovery_under_brightness_ramp_and_atomic_limits(self) -> None:
        """Dual-wall 40x discovery under mean=5->175 ramp finds both ~151 deg walls, persists limits atomically, and enforces PWM<=200."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            stage, bus, s3 = self._make_stage(
                mem_path,
                z_start_deg=-2820.0,
                z_up_sign=1,
                ref_10x_parfocal=-2550.0,  # Hard ceiling = -2550 + 350 = -2200
                obj_active="40x",
            )
            try:
                # Simulate immediately following a fast lens-swap retract (tests _fast_slew_active PWM bug fix!)
                with stage._lock:
                    stage._axes["Z"]._fast_slew_active = True  # type: ignore[attr-defined]

                wall_1, wall_2 = -2423.0, -2272.0  # 151 deg apart!
                cam = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(wall_1, wall_2, ramp_lo_z=-2820.0, ramp_hi_z=-2150.0, z_up_sign=1),
                    stage,
                )
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cat"))

                res = auto.discover_objective_planes(
                    ref_objective="10x",
                    hard_ceiling_offset_deg=350.0,
                    ultra_fine=True,
                    goal_pwm=190,
                    max_load_pct=14.0,
                    apply_limits=True,
                    seed_xy_matrix=True,
                    settle_s=0.0,
                )

                self.assertTrue(res["found"], f"Expected dual walls found, got: {res}")
                self.assertFalse(res["aborted"])
                self.assertEqual(res["wall_count"], 2, f"Expected 2 distinct walls, got {res['walls_z_deg']}")
                self.assertAlmostEqual(res["walls_z_deg"][0], wall_1, delta=5.0)
                self.assertAlmostEqual(res["walls_z_deg"][1], wall_2, delta=5.0)
                self.assertAlmostEqual(res["wall_separation_deg"], 151.0, delta=8.0)

                # Conservative limits strictly respect z_up_sign=+1 and NEVER exceed verified contact-free Z or hard ceiling!
                self.assertTrue(res["limits_applied"])
                lim = res["applied_limits"]
                assert lim is not None
                self.assertLess(lim["z_min_deg"], wall_1)
                self.assertGreaterEqual(lim["z_max_deg"], wall_2 - 5.0)
                self.assertLessEqual(lim["z_max_deg"], res["max_verified_safe_z_deg"] + 0.01)
                self.assertLessEqual(lim["z_max_deg"], res["hard_ceiling_z_deg"] + 0.01)
                self.assertAlmostEqual(lim["z_ceiling_deg"], lim["z_max_deg"], delta=0.02)
                self.assertTrue(
                    abs(lim["parfocal_z_deg"] - wall_1) <= 5.0 or abs(lim["parfocal_z_deg"] - wall_2) <= 5.0,
                    f"Parfocal Z {lim['parfocal_z_deg']} not on a discovered wall",
                )

                # Verify atomic persistence in calibration + active Z axis limits
                st = stage.get_status()
                cal40 = st["calibration"]["objectives"]["40x"]
                self.assertAlmostEqual(cal40["z_min_deg"], lim["z_min_deg"], delta=0.1)
                self.assertAlmostEqual(cal40["z_max_deg"], lim["z_max_deg"], delta=0.1)
                self.assertAlmostEqual(cal40["z_ceiling_deg"], lim["z_ceiling_deg"], delta=0.1)
                self.assertAlmostEqual(cal40["parfocal_z_deg"], lim["parfocal_z_deg"], delta=0.1)

                # Verify hard safety stop actually blocks moving UP past z_ceiling_deg!
                with self.assertRaises(StageLimitError):
                    stage.move_abs("Z", lim["z_ceiling_deg"] + 40.0)

                # Verify low-torque PWM cap (<=200) was actually written during discovery and normal Z cap restored after
                pwm_writes = bus.z_pwm_writes  # type: ignore[attr-defined]
                self.assertIn(190, pwm_writes)
                self.assertEqual(s3.regs[ADDR_GOAL_PWM], stage._z_pwm_cap)

                # Verify EVERY commanded Z stayed <= hard_ceiling_z (-2200.0) with ZERO overshoot
                cmd_degs = self._raw_goals_to_deg(stage, bus.z_raw_goals)  # type: ignore[attr-defined]
                self.assertTrue(all(z <= -2200.0 + 0.25 for z in cmd_degs), f"Overshot hard ceiling: max={max(cmd_degs)}")
            finally:
                stage.shutdown()

    def test_empty_fov_aborts_cleanly_at_hard_geometric_ceiling_zero_overshoot(self) -> None:
        """Empty dark & bright-ramp featureless FOV must stop at ref_z + z_up_sign * 350 with zero overshoot and found=False."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            stage, bus, _s3 = self._make_stage(
                mem_path,
                z_start_deg=-2900.0,
                z_up_sign=1,
                ref_10x_parfocal=-2600.0,  # Hard ceiling = -2600 + 350 = -2250.0
                obj_active="40x",
            )
            try:
                cam = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, ramp_lo_z=-2900.0, ramp_hi_z=-2250.0, z_up_sign=1, empty=True),
                    stage,
                )
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cat"))

                res = auto.discover_objective_planes(
                    ref_objective="10x",
                    hard_ceiling_offset_deg=350.0,
                    settle_s=0.0,
                )

                self.assertFalse(res["found"])
                self.assertTrue(res["aborted"])
                self.assertEqual(res["abort_reason"], "hard_ceiling_reached")
                self.assertTrue(res["reached_hard_ceiling"])
                self.assertAlmostEqual(res["hard_ceiling_z_deg"], -2250.0, delta=0.1)
                self.assertLessEqual(res["max_verified_safe_z_deg"], -2250.0 + 0.15)
                self.assertFalse(res["limits_applied"])

                # ZERO overshoot across EVERY raw Z goal written to servo!
                cmd_degs = self._raw_goals_to_deg(stage, bus.z_raw_goals)  # type: ignore[attr-defined]
                self.assertGreater(len(cmd_degs), 3)
                self.assertLessEqual(max(cmd_degs), -2250.0 + 0.2, f"Overshot hard ceiling! max={max(cmd_degs)}")

                # Existing uncalibrated 40x fields remain untouched (no bogus limits persisted)
                cal40 = stage.get_calibration()["objectives"]["40x"]
                self.assertIsNone(cal40["z_max_deg"])
                self.assertIsNone(cal40["z_ceiling_deg"])
                self.assertIsNone(cal40["parfocal_z_deg"])
            finally:
                stage.shutdown()

    def test_load_spike_and_crash_guard_trigger_immediate_safety_retract(self) -> None:
        """Servo load > 14% OR crash_guard_tripped must abort immediately and retract -z_up_sign * 220 deg away from lens."""
        with tempfile.TemporaryDirectory() as tmp:
            # --- Subtest A: Servo load spike (17.5% > 14.0%) mid-crawl ---
            mem_a = Path(tmp) / "mem_a.json"
            stage_a, bus_a, s3_a = self._make_stage(
                mem_a, z_start_deg=-2800.0, z_up_sign=1, ref_10x_parfocal=-2550.0, obj_active="40x"
            )
            try:
                tpd = stage_a._axes["Z"].ticks_per_deg
                spike_z = -2600.0

                def _inject_load(raw_goal: int) -> float:
                    z_deg = raw_goal / tpd
                    # Simulate lens touching coverslip once Z reaches >= -2600 deg (load spikes to 17.5%)
                    return 17.5 if z_deg >= spike_z else 3.2

                bus_a.z_load_hook = _inject_load  # type: ignore[attr-defined]
                cam_a = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2150.0, z_up_sign=1),
                    stage_a,
                )
                auto_a = AutonomyController(camera=cam_a, stage=stage_a, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cat_a"))

                res_a = auto_a.discover_objective_planes(
                    ref_objective="10x",
                    hard_ceiling_offset_deg=350.0,
                    max_load_pct=14.0,
                    goal_pwm=185,
                    safety_retract_deg=220.0,
                    settle_s=0.0,
                )

                self.assertFalse(res_a["found"])
                self.assertTrue(res_a["aborted"])
                self.assertEqual(res_a["abort_reason"], "load_spike")
                self.assertTrue(res_a["retracted"])
                self.assertGreaterEqual(res_a["max_observed_load_pct"], 17.0)
                # Retracted 220 deg AWAY from lens (-Z for z_up_sign=+1)
                self.assertAlmostEqual(res_a["retract_z_deg"], -2560.0 - 220.0, delta=6.0)
                pos_final, _mov, _tr = stage_a.read_axis_live("Z")
                self.assertAlmostEqual(pos_final, res_a["retract_z_deg"], delta=2.0)
                self.assertFalse(res_a["limits_applied"])
                # Normal Z PWM cap cleanly restored after abort
                self.assertEqual(s3_a.regs[ADDR_GOAL_PWM], stage_a._z_pwm_cap)
            finally:
                stage_a.shutdown()

            # --- Subtest B: crash_guard_tripped mid-crawl ---
            mem_b = Path(tmp) / "mem_b.json"
            stage_b, _bus_b, _s3_b = self._make_stage(
                mem_b, z_start_deg=-2800.0, z_up_sign=1, ref_10x_parfocal=-2550.0, obj_active="40x"
            )
            try:
                orig_move = stage_b.move_axis_and_wait

                def _tripping_move(axis_name: str, target_deg: float, **kwargs) -> float:
                    landed = orig_move(axis_name, target_deg, **kwargs)
                    if axis_name == "Z" and target_deg >= -2660.0 and kwargs.get("max_load_pct") is not None:
                        with stage_b._lock:
                            stage_b._axes["Z"].crash_guard_tripped = True
                    return landed

                stage_b.move_axis_and_wait = _tripping_move  # type: ignore[method-assign]
                cam_b = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2150.0, z_up_sign=1),
                    stage_b,
                )
                auto_b = AutonomyController(camera=cam_b, stage=stage_b, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cat_b"))

                res_b = auto_b.discover_objective_planes(
                    ref_objective="10x",
                    hard_ceiling_offset_deg=350.0,
                    safety_retract_deg=220.0,
                    settle_s=0.0,
                )

                self.assertFalse(res_b["found"])
                self.assertTrue(res_b["aborted"])
                self.assertEqual(res_b["abort_reason"], "crash_guard")
                self.assertTrue(res_b["retracted"])
                self.assertAlmostEqual(res_b["retract_z_deg"], -2640.0 - 220.0, delta=6.0)
                self.assertFalse(res_b["limits_applied"])
            finally:
                stage_b.shutdown()

    def test_z_up_sign_negative_one_full_sign_invariance(self) -> None:
        """With z_up_sign=-1 (-Z moves UP toward lens, +Z moves DOWN away), crawl, ceiling, retract, and limits flip accurately."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Dual-wall discovery with z_up_sign=-1
            mem1 = Path(tmp) / "neg_walls.json"
            # Ref 10x parfocal = +2550 -> hard ceiling = 2550 + (-1)*350 = +2200.0 (more negative = toward lens!)
            # Start safely away from lens at +2820; walls at +2423 (away) and +2272 (lens)
            stage1, bus1, _s3 = self._make_stage(
                mem1, z_start_deg=2820.0, z_up_sign=-1, ref_10x_parfocal=2550.0, obj_active="40x"
            )
            try:
                wall_away, wall_lens = 2423.0, 2272.0
                cam1 = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(wall_away, wall_lens, ramp_lo_z=2820.0, ramp_hi_z=2150.0, z_up_sign=-1),
                    stage1,
                )
                auto1 = AutonomyController(camera=cam1, stage=stage1, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "c1"))

                res1 = auto1.discover_objective_planes(
                    ref_objective="10x",
                    hard_ceiling_offset_deg=350.0,
                    ultra_fine=True,
                    settle_s=0.0,
                )

                self.assertTrue(res1["found"], f"z_up_sign=-1 discovery failed: {res1}")
                self.assertEqual(res1["z_up_sign"], -1)
                self.assertAlmostEqual(res1["hard_ceiling_z_deg"], 2200.0, delta=0.1)
                self.assertEqual(res1["wall_count"], 2)
                # walls_z_deg is ordered away-from-lens -> closest-to-lens (+2423 -> +2272)
                self.assertAlmostEqual(res1["walls_z_deg"][0], wall_away, delta=5.0)
                self.assertAlmostEqual(res1["walls_z_deg"][1], wall_lens, delta=5.0)

                # Every commanded Z stayed >= +2200.0 (never overshot in -Z toward lens!)
                cmd_degs = self._raw_goals_to_deg(stage1, bus1.z_raw_goals)  # type: ignore[attr-defined]
                self.assertGreaterEqual(min(cmd_degs), 2200.0 - 0.25)

                # Limits flip cleanly: z_min_deg is the lens-side hard crash stop (== z_ceiling_deg), z_max_deg is away side!
                lim = res1["applied_limits"]
                assert lim is not None
                self.assertLess(lim["z_min_deg"], lim["z_max_deg"])
                self.assertAlmostEqual(lim["z_ceiling_deg"], lim["z_min_deg"], delta=0.02)
                self.assertGreaterEqual(lim["z_min_deg"], res1["max_verified_safe_z_deg"] - 0.01)
                self.assertGreaterEqual(lim["z_min_deg"], 2200.0 - 0.01)
                self.assertGreater(lim["z_max_deg"], wall_away)

                # Hard crash ceiling blocks moving further in -Z (toward lens), while +Z (away from lens) is allowed!
                with self.assertRaises(StageLimitError):
                    stage1.move_abs("Z", lim["z_min_deg"] - 40.0)
                stage1.move_abs("Z", lim["z_max_deg"] + 250.0)
            finally:
                stage1.shutdown()

            # 2. Empty FOV ceiling abort & load-spike +220 retract under z_up_sign=-1
            mem2 = Path(tmp) / "neg_empty.json"
            stage2, bus2, _s3_2 = self._make_stage(
                mem2, z_start_deg=2800.0, z_up_sign=-1, ref_10x_parfocal=2550.0, obj_active="40x"
            )
            try:
                cam2 = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(2423.0, 2272.0, 2800.0, 2200.0, z_up_sign=-1, empty=True),
                    stage2,
                )
                auto2 = AutonomyController(camera=cam2, stage=stage2, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "c2"))
                res_empty = auto2.discover_objective_planes(ref_objective="10x", hard_ceiling_offset_deg=350.0, settle_s=0.0)
                self.assertFalse(res_empty["found"])
                self.assertEqual(res_empty["abort_reason"], "hard_ceiling_reached")
                cmd_degs2 = self._raw_goals_to_deg(stage2, bus2.z_raw_goals)  # type: ignore[attr-defined]
                self.assertGreaterEqual(min(cmd_degs2), 2200.0 - 0.25)

                # Load spike under z_up_sign=-1 MUST retract +220 deg (+Z, AWAY from lens!)
                tpd = stage2._axes["Z"].ticks_per_deg
                bus2.z_load_hook = lambda raw_g: 18.0 if (raw_g / tpd) <= 2600.0 else 2.5  # type: ignore[attr-defined]
                res_load = auto2.discover_objective_planes(
                    ref_objective="10x", hard_ceiling_offset_deg=350.0, safety_retract_deg=220.0, settle_s=0.0
                )
                self.assertFalse(res_load["found"])
                self.assertEqual(res_load["abort_reason"], "load_spike")
                self.assertTrue(res_load["retracted"])
                self.assertAlmostEqual(res_load["retract_z_deg"], 2560.0 + 220.0, delta=6.0)
            finally:
                stage2.shutdown()

    def test_xy_matrix_seeding_preserves_calibrated_and_seeds_uncalibrated_40x(self) -> None:
        """Uncalibrated 40x auto-seeds deg_per_px_matrix from 10x / 4.0; already calibrated=True 40x is preserved."""
        mat_10x = [[0.002946, -0.004266], [0.004090, 0.002825]]
        custom_40x = [[0.000711, -0.001011], [0.001044, 0.000699]]

        with tempfile.TemporaryDirectory() as tmp:
            # Case A: Uncalibrated 40x -> auto-seeded from 10x / 4.0 (leaving calibrated=False)
            stage_a, _bus_a, _s3_a = self._make_stage(
                Path(tmp) / "xy_uncal.json",
                z_start_deg=-2780.0,
                z_up_sign=1,
                ref_10x_parfocal=-2550.0,
                obj_active="40x",
                cal_10x_matrix=mat_10x,
                cal_40x=False,
            )
            try:
                cam_a = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2150.0, z_up_sign=1),
                    stage_a,
                )
                auto_a = AutonomyController(camera=cam_a, stage=stage_a, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "ca"))
                res_a = auto_a.discover_objective_planes(seed_xy_matrix=True, settle_s=0.0)
                self.assertTrue(res_a["found"])
                self.assertTrue(res_a["xy_matrix_seeded"])
                self.assertEqual(res_a["xy_matrix_seed_source"], "10x")
                cal40_a = stage_a.get_calibration()["objectives"]["40x"]
                self.assertFalse(cal40_a["calibrated"], "Analytical seed must keep calibrated=False until NCC runs")
                for r in range(2):
                    for c in range(2):
                        self.assertAlmostEqual(cal40_a["deg_per_px_matrix"][r][c], mat_10x[r][c] / 4.0, delta=1e-5)
            finally:
                stage_a.shutdown()

            # Case B: Already calibrated=True 40x -> preserved verbatim unless force_seed_xy_matrix=True!
            stage_b, _bus_b, _s3_b = self._make_stage(
                Path(tmp) / "xy_cal.json",
                z_start_deg=-2780.0,
                z_up_sign=1,
                ref_10x_parfocal=-2550.0,
                obj_active="40x",
                cal_10x_matrix=mat_10x,
                cal_40x=True,
                cal_40x_matrix=custom_40x,
            )
            try:
                cam_b = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2150.0, z_up_sign=1),
                    stage_b,
                )
                auto_b = AutonomyController(camera=cam_b, stage=stage_b, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cb"))
                res_b = auto_b.discover_objective_planes(seed_xy_matrix=True, force_seed_xy_matrix=False, settle_s=0.0)
                self.assertTrue(res_b["found"])
                self.assertFalse(res_b["xy_matrix_seeded"])
                cal40_b = stage_b.get_calibration()["objectives"]["40x"]
                self.assertTrue(cal40_b["calibrated"])
                self.assertEqual(cal40_b["deg_per_px_matrix"], custom_40x)
            finally:
                stage_b.shutdown()

    def test_check_below_away_from_lens_discovers_walls_safely(self) -> None:
        """Optional check_below_deg > 0 scans AWAY from lens first and discovers walls located below start_z."""
        with tempfile.TemporaryDirectory() as tmp:
            stage, _bus, _s3 = self._make_stage(
                Path(tmp) / "below.json",
                z_start_deg=-2230.0,  # Started ABOVE both walls (still below hard ceiling -2200)
                z_up_sign=1,
                ref_10x_parfocal=-2550.0,
                obj_active="40x",
            )
            try:
                cam = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, -2800.0, -2150.0, z_up_sign=1),
                    stage,
                )
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cb2"))
                res = auto.discover_objective_planes(
                    ref_objective="10x",
                    hard_ceiling_offset_deg=350.0,
                    check_below_deg=320.0,
                    settle_s=0.0,
                )
                self.assertTrue(res["found"])
                self.assertEqual(res["wall_count"], 2)
                self.assertAlmostEqual(res["walls_z_deg"][0], -2423.0, delta=6.0)
                self.assertAlmostEqual(res["walls_z_deg"][1], -2272.0, delta=6.0)
            finally:
                stage.shutdown()

    def test_api_schema_validation_and_mcp_tool_registration(self) -> None:
        """Verify Pydantic request schema enforces goal_pwm <= 200 and MCP tool is registered with safety cap."""
        req_default = VisionDiscoverObjectiveRequest()
        self.assertEqual(req_default.ref_objective, "10x")
        self.assertEqual(req_default.hard_ceiling_offset_deg, 350.0)
        self.assertLessEqual(req_default.goal_pwm, 200)
        self.assertEqual(req_default.max_load_pct, 14.0)
        self.assertEqual(req_default.safety_retract_deg, 220.0)

        with self.assertRaises(Exception):
            VisionDiscoverObjectiveRequest(goal_pwm=350)

        tools = asyncio.run(mcp.list_tools())
        tool_names = {t.name for t in tools}
        self.assertIn("discover_objective_planes", tool_names)

        with self.assertRaises(ValueError):
            mcp_discover_objective_planes(goal_pwm=250)

    def test_set_objective_z_limits_validation_and_persistence_across_restart(self) -> None:
        """set_objective_z_limits validates min<=max, updates active ticks atomically, and survives restart."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "persist.json"
            stage, _bus, _s3 = self._make_stage(mem_path, z_start_deg=-2600.0, z_up_sign=1, obj_active="40x")
            try:
                with self.assertRaises(StageLimitError):
                    stage.set_objective_z_limits(z_min_deg=-2100.0, z_max_deg=-2500.0)

                st = stage.set_objective_z_limits(
                    z_min_deg=-2750.0,
                    z_max_deg=-2210.0,
                    z_ceiling_deg=-2210.0,
                    parfocal_z_deg=-2423.0,
                    focus_band_deg=[-2438.0, -2257.0],
                )
                ax_z = next(a for a in st["axes"] if a["name"] == "Z")
                self.assertAlmostEqual(ax_z["min_deg"], -2750.0, delta=0.5)
                self.assertAlmostEqual(ax_z["max_deg"], -2210.0, delta=0.5)
                cal40 = st["calibration"]["objectives"]["40x"]
                self.assertAlmostEqual(cal40["z_ceiling_deg"], -2210.0, delta=0.1)
                self.assertAlmostEqual(cal40["parfocal_z_deg"], -2423.0, delta=0.1)
                self.assertEqual(cal40["focus_band_deg"], [-2438.0, -2257.0])
            finally:
                stage.shutdown()

            # Reload from disk into fresh controller
            stage2 = DynamixelStageController(memory_path=mem_path)
            cal2 = stage2.get_calibration()["objectives"]["40x"]
            self.assertAlmostEqual(cal2["z_min_deg"], -2750.0, delta=0.1)
            self.assertAlmostEqual(cal2["z_max_deg"], -2210.0, delta=0.1)
            self.assertAlmostEqual(cal2["z_ceiling_deg"], -2210.0, delta=0.1)
            self.assertAlmostEqual(cal2["parfocal_z_deg"], -2423.0, delta=0.1)

    def test_stop_generation_cancels_discovery_immediately_without_retract(self) -> None:
        """Calling stop_all() mid-discovery must abort immediately with abort_reason='cancelled' and no further motion."""
        with tempfile.TemporaryDirectory() as tmp:
            stage, _bus, _s3 = self._make_stage(
                Path(tmp) / "cancel.json", z_start_deg=-2850.0, z_up_sign=1, ref_10x_parfocal=-2550.0, obj_active="40x"
            )
            try:
                orig_move = stage.move_axis_and_wait
                moves = {"n": 0}

                def _cancelling_move(axis_name: str, target_deg: float, **kwargs) -> float:
                    moves["n"] += 1
                    pos = orig_move(axis_name, target_deg, **kwargs)
                    if moves["n"] == 2:
                        stage.stop_all(release_torque=False)
                    return pos

                stage.move_axis_and_wait = _cancelling_move  # type: ignore[method-assign]
                cam = _SyntheticOpticalCamera(
                    _build_dual_wall_renderer(-2423.0, -2272.0, -2850.0, -2150.0, z_up_sign=1, empty=True),
                    stage,
                )
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=EncounterCatalog(Path(tmp) / "cc"))
                res = auto.discover_objective_planes(settle_s=0.0)
                self.assertFalse(res["found"])
                self.assertTrue(res["aborted"])
                self.assertEqual(res["abort_reason"], "cancelled")
                self.assertFalse(res["retracted"])
                self.assertEqual(moves["n"], 2)
            finally:
                stage.shutdown()


if __name__ == "__main__":
    unittest.main()
