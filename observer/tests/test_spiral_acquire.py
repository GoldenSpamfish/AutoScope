"""Unit tests for pure-CV macro scorer & spiral_acquire_macro_target acquisition, clamping, and cancellation."""

from __future__ import annotations

import asyncio
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from pydantic import ValidationError

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from app.hardware.dynamixel import (
    ADDR_GOAL_POSITION,
    ADDR_GOAL_PWM,
    DEFAULT_BAUD,
    DynamixelStageController,
    to_signed32,
)
from app.mcp_server import mcp, spiral_acquire_macro_target as mcp_spiral_acquire_macro_target
from app.server import VisionSpiralAcquireRequest, app as fastapi_app
from app.vision.autonomy import AutonomyController, score_macro_object_frame
from app.vision.recorder import EncounterCatalog
from tests.test_dynamixel import FakeBus, FakePacketHandler, FakePortHandler, FakeXL430


class _DummyRelay:
    def get_status(self) -> dict:
        return {"connected": False, "running": False, "port": None}


class _InstrumentedStagePacketHandler(FakePacketHandler):
    """Records all XYZ goal positions and Z Goal PWM writes for strict hardware-safety proofs."""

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
        return res


class _SyntheticSpiralCamera:
    """Deterministic synthetic 40x microscope camera rendering frames from live stage (X, Y, Z)."""

    def __init__(
        self,
        frame_fn: Callable[[float, float, float, int], np.ndarray],
        stage: DynamixelStageController,
        width: int = 1280,
        height: int = 720,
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
            "fps": 30.0,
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

    def wait_for_bgr_frame(self, last_seq: int, timeout_s: float = 0.35) -> tuple[int, float, Optional[np.ndarray]]:
        return self.get_latest_bgr()


def _make_giant_emerald_desmid_renderer(
    org_x: float,
    org_y: float,
    org_z: float,
    deg_per_px_matrix: list[list[float]],
    width: int = 1280,
    height: int = 720,
    include_organism: bool = True,
    tilt_dz_dx: float = 0.0,
    tilt_dz_dy: float = 0.0,
) -> Callable[[float, float, float, int], np.ndarray]:
    """Synthetic brightfield 40x camera with an oblique illumination ramp and an optional giant
    bilobed emerald desmid at (org_x, org_y, org_z), accurately projected via `deg_per_px_matrix`."""
    mat = np.array(deg_per_px_matrix, dtype=np.float64)
    inv_mat = np.linalg.inv(mat)
    res_scale = float(width) / 1280.0

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg_luma = 178.0 + 36.0 * (0.68 * xx / float(width) + 0.32 * yy / float(height))
    base_bg = np.stack([bg_luma * 0.96, bg_luma * 1.0, bg_luma * 0.98], axis=-1).astype(np.float32)
    rng = np.random.default_rng(1337)
    static_noise = rng.normal(0.0, 2.0, base_bg.shape).astype(np.float32)

    def _render(x_deg: float, y_deg: float, z_deg: float, _seq: int) -> np.ndarray:
        img = base_bg.copy()
        if include_organism:
            # Viewport coordinate of organism center: offset_px = inv(M) @ (org - stage) * res_scale
            d_deg = np.array([org_x - x_deg, org_y - y_deg], dtype=np.float64)
            off_1280 = inv_mat @ d_deg
            cx = int(round(width * 0.5 + off_1280[0] * res_scale))
            cy = int(round(height * 0.5 + off_1280[1] * res_scale))

            # Draw only when bounding box can intersect viewport (fast!)
            if -240 <= cx <= (width + 240) and -240 <= cy <= (height + 240):
                # Bilobed emerald desmid (~260x160 px @ 720p) with dark wall + internal pyrenoids
                cv2.ellipse(img, (cx - 58, cy), (62, 74), 0, 0, 360, (34, 118, 46), -1)
                cv2.ellipse(img, (cx + 58, cy), (62, 74), 0, 0, 360, (34, 118, 46), -1)
                cv2.rectangle(img, (cx - 24, cy - 28), (cx + 24, cy + 28), (26, 94, 38), -1)
                cv2.ellipse(img, (cx - 58, cy), (62, 74), 0, 0, 360, (16, 48, 20), 4)
                cv2.ellipse(img, (cx + 58, cy), (62, 74), 0, 0, 360, (16, 48, 20), 4)
                for ox, oy in ((-70, -24), (-46, 22), (46, -22), (70, 24), (-58, 0), (58, 0)):
                    cv2.circle(img, (cx + ox, cy + oy), 12, (14, 62, 22), -1)
                    cv2.circle(img, (cx + ox, cy + oy), 5, (118, 218, 132), -1)

                # Local slide focus depth (supports optional spatial tilt plane)
                local_focus_z = org_z + tilt_dz_dx * (x_deg - org_x) + tilt_dz_dy * (y_deg - org_y)
                dz = abs(z_deg - local_focus_z)
                if dz > 1.2:
                    sigma = min(15.0, 0.58 * dz)
                    img = cv2.GaussianBlur(img, (0, 0), sigma)

        return np.clip(img + static_noise, 0.0, 255.0).astype(np.uint8)

    return _render


class TestSpiralAcquire(unittest.TestCase):
    REAL_40X_MAT = [[0.000736, -0.001066], [0.001022, 0.000706]]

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
        deg_per_px_matrix: Optional[list[list[float]]] = None,
    ) -> tuple[DynamixelStageController, FakeBus]:
        xy_tpd = 4096.0 / 360.0
        z_tpd = (4096.0 * 1.5) / 360.0
        s1 = FakeXL430(1, raw_pos=int(round(x_deg * xy_tpd)), mode=4, baud=DEFAULT_BAUD)
        s2 = FakeXL430(2, raw_pos=int(round(y_deg * xy_tpd)), mode=4, baud=DEFAULT_BAUD)
        s3 = FakeXL430(3, raw_pos=int(round(z_deg * z_tpd)), mode=4, baud=DEFAULT_BAUD)
        bus = FakeBus({1: s1, 2: s2, 3: s3})
        bus.z_pwm_writes = []  # type: ignore[attr-defined]
        bus.axis_raw_goals = {1: [], 2: [], 3: []}  # type: ignore[attr-defined]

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
            obj["deg_per_px_matrix"] = deg_per_px_matrix or self.REAL_40X_MAT
            obj["calibrated"] = True
            ctrl._refresh_snapshots_locked()
            ctrl._save_memory_locked(force=True)

        bus.z_pwm_writes.clear()  # type: ignore[attr-defined]
        for k in bus.axis_raw_goals:  # type: ignore[attr-defined]
            bus.axis_raw_goals[k].clear()  # type: ignore[attr-defined]
        return ctrl, bus

    def test_score_macro_object_frame_filtering_and_focus_discrimination(self) -> None:
        """Pure-CV macro scorer ignores oblique ramps, tiny specks, and >55% vignettes while cleanly
        scoring sharp vs defocused giant bilobed organisms."""
        h, w = 720, 1280
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # 1) Strong oblique illumination ramp (35 -> 215): zero false detections
        ramp = 35.0 + 180.0 * (0.7 * xx / w + 0.3 * yy / h)
        ramp_bgr = np.stack([ramp, ramp, ramp], axis=-1).astype(np.uint8)
        m_ramp = score_macro_object_frame(ramp_bgr)
        self.assertFalse(m_ramp["has_macro_target"])
        self.assertEqual(m_ramp["full_area_px"], 0)
        self.assertLess(m_ramp["sharp_norm"], 5.0)

        # 2) Tiny speck: ignored
        speck_bgr = np.full((h, w, 3), 200, dtype=np.uint8)
        cv2.circle(speck_bgr, (w // 2, h // 2), 6, (20, 25, 20), -1)
        m_speck = score_macro_object_frame(speck_bgr)
        self.assertFalse(m_speck["has_macro_target"])
        self.assertEqual(m_speck["full_area_px"], 0)

        # 3) Giant >55% dark vignette region: ignored
        vig_bgr = np.full((h, w, 3), 200, dtype=np.uint8)
        vig_bgr[:, : int(w * 0.62)] = 20
        m_vig = score_macro_object_frame(vig_bgr)
        self.assertFalse(m_vig["has_macro_target"])
        self.assertEqual(m_vig["full_area_px"], 0)

        # 4) Sharp vs defocused giant bilobed emerald organism
        render = _make_giant_emerald_desmid_renderer(
            org_x=-48.7,
            org_y=-201.0,
            org_z=-2386.0,
            deg_per_px_matrix=self.REAL_40X_MAT,
            include_organism=True,
        )
        m_sharp = score_macro_object_frame(render(-48.7, -201.0, -2386.0, 1))
        m_defoc = score_macro_object_frame(render(-48.7, -201.0, -2400.0, 2))
        self.assertTrue(m_sharp["has_macro_target"])
        self.assertGreater(m_sharp["sharp_norm"], 50.0)
        self.assertGreater(m_sharp["full_dark_px"], 15000)
        self.assertGreater(m_sharp["full_area_px"], 20000)
        self.assertGreater(m_sharp["span_px"], 200.0)
        self.assertAlmostEqual(m_sharp["cx_n"], 0.5, delta=0.02)
        self.assertAlmostEqual(m_sharp["cy_n"], 0.5, delta=0.02)
        self.assertGreater(m_sharp["sharp_norm"], m_defoc["sharp_norm"] * 1.8)
        self.assertFalse(m_defoc["has_macro_target"])

    def test_spiral_acquires_locks_z_across_tilt_and_dead_centers_offset_giant_desmid(self) -> None:
        """Giant bilobed emerald organism offset by (dx=+1.3°, dy=-1.0°, dz=+14°) from the 10x map pin
        is actively Z-locked across tilt, found during the 40x spiral, and dead-centered (< 0.12 err)."""
        seed_x, seed_y, seed_z = -50.0, -200.0, -2400.0
        org_x, org_y, org_z = seed_x + 1.3, seed_y - 1.0, seed_z + 14.0

        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            stage, bus = self._make_stage(
                mem_path,
                x_deg=seed_x - 3.0,  # Start away from map pin to also verify map-pin jump!
                y_deg=seed_y + 2.0,
                z_deg=seed_z - 5.0,
                z_min_deg=-2500.0,
                z_max_deg=-2300.0,
                z_ceiling_deg=-2320.0,
                z_up_sign=1,
            )
            try:
                render = _make_giant_emerald_desmid_renderer(
                    org_x=org_x,
                    org_y=org_y,
                    org_z=org_z,
                    deg_per_px_matrix=self.REAL_40X_MAT,
                    include_organism=True,
                )
                cam = _SyntheticSpiralCamera(render, stage, width=1280, height=720)
                cat = EncounterCatalog(Path(tmp) / "cat")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                res = auto.spiral_acquire_macro_target(
                    target_x_deg=seed_x,
                    target_y_deg=seed_y,
                    target_z_deg=seed_z,
                    rings=2,
                    z_search_half_span_deg=24.0,
                    min_dark_px=8000,
                    min_area_px=16000,
                    min_sharp_norm=35.0,
                    center_target=True,
                )

                self.assertTrue(res["ok"], f"spiral_acquire_macro_target failed: {res}")
                self.assertTrue(res["found"], f"Expected to find offset giant desmid: {res}")
                self.assertFalse(res["cancelled"])
                self.assertTrue(res["centered"], f"Expected centered=True, got: {res}")
                self.assertGreater(res["steps_checked"], 1, "Giant was offset outside initial FOV; expected spiral search")

                metrics = res["metrics"]
                self.assertTrue(metrics["has_macro_target"])
                self.assertGreaterEqual(metrics["sharp_norm"], 35.0)
                self.assertGreaterEqual(metrics["full_dark_px"], 8000)
                self.assertGreaterEqual(metrics["full_area_px"], 16000)

                # Dead-centered within < 0.12 normalized error of (0.5, 0.5)
                center_err = math.hypot(float(metrics["cx_n"]) - 0.5, float(metrics["cy_n"]) - 0.5)
                self.assertLess(
                    center_err,
                    0.12,
                    f"Organism not dead-centered: ({metrics['cx_n']}, {metrics['cy_n']}), err={center_err:.3f}",
                )

                # Verify landed XYZ & offset_from_seed_deg match (+1.3, -1.0, +14.0)
                self.assertAlmostEqual(res["offset_from_seed_deg"]["dx"], 1.3, delta=0.25)
                self.assertAlmostEqual(res["offset_from_seed_deg"]["dy"], -1.0, delta=0.25)
                self.assertAlmostEqual(res["offset_from_seed_deg"]["dz"], 14.0, delta=3.0)
                self.assertAlmostEqual(res["landed_pos"]["X"], org_x, delta=0.25)
                self.assertAlmostEqual(res["landed_pos"]["Y"], org_y, delta=0.25)
                self.assertAlmostEqual(res["landed_pos"]["Z"], org_z, delta=3.0)

                # Every Z PWM write must respect <= _z_pwm_cap
                self.assertGreater(len(bus.z_pwm_writes), 0)  # type: ignore[attr-defined]
                for pwm in bus.z_pwm_writes:  # type: ignore[attr-defined]
                    self.assertLessEqual(pwm, stage._z_pwm_cap)
            finally:
                stage.shutdown()

    def test_empty_water_returns_found_false_cleanly(self) -> None:
        """Empty water scene completes full spiral without crashing, returns found=False, and restores seed XYZ."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory_empty.json"
            stage, _bus = self._make_stage(mem_path, x_deg=-50.0, y_deg=-200.0, z_deg=-2400.0)
            try:
                render = _make_giant_emerald_desmid_renderer(
                    org_x=-50.0,
                    org_y=-200.0,
                    org_z=-2400.0,
                    deg_per_px_matrix=self.REAL_40X_MAT,
                    include_organism=False,
                )
                cam = _SyntheticSpiralCamera(render, stage, width=1280, height=720)
                cat = EncounterCatalog(Path(tmp) / "cat_empty")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                # Omit target_x/y/z to also verify live-XYZ spiral default
                res = auto.spiral_acquire_macro_target(
                    rings=1,
                    z_search_half_span_deg=18.0,
                    center_target=True,
                )

                self.assertTrue(res["ok"])
                self.assertFalse(res["found"])
                self.assertFalse(res["cancelled"])
                self.assertFalse(res["centered"])
                self.assertEqual(res["steps_checked"], 9)
                self.assertFalse(res["metrics"]["has_macro_target"])
                self.assertAlmostEqual(res["landed_pos"]["X"], -50.0, delta=0.25)
                self.assertAlmostEqual(res["landed_pos"]["Y"], -200.0, delta=0.25)
                self.assertAlmostEqual(res["landed_pos"]["Z"], -2400.0, delta=0.5)
            finally:
                stage.shutdown()

    def test_z_limits_and_ceiling_clamping_for_both_z_up_signs_and_pwm_cap(self) -> None:
        """Strictly clamps every Z Goal Position inside [z_min_deg, z_max_deg] and z_ceiling_deg for
        BOTH z_up_sign=+1 and z_up_sign=-1, and caps every Z Goal PWM write <= _z_pwm_cap."""
        # Case A: z_up_sign = +1 (+Z moves toward lens; ceiling at -2320 is UPPER hard stop)
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_pos.json"
            stage, bus = self._make_stage(
                mem_path,
                x_deg=-50.0,
                y_deg=-200.0,
                z_deg=-2326.0,  # 6 deg below ceiling -> +-24 deg Z search would ask for -2302 without clamping!
                z_min_deg=-2500.0,
                z_max_deg=-2300.0,
                z_ceiling_deg=-2320.0,
                z_up_sign=1,
            )
            try:
                render = _make_giant_emerald_desmid_renderer(
                    org_x=-50.0,
                    org_y=-200.0,
                    org_z=-2324.0,
                    deg_per_px_matrix=self.REAL_40X_MAT,
                    include_organism=False,
                )
                cam = _SyntheticSpiralCamera(render, stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_pos")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                res = auto.spiral_acquire_macro_target(
                    target_x_deg=-50.0,
                    target_y_deg=-200.0,
                    target_z_deg=-2310.0,  # Intentionally past ceiling to test seed clamping too!
                    rings=1,
                    z_search_half_span_deg=24.0,
                )
                self.assertTrue(res["ok"])
                self.assertLessEqual(res["landed_pos"]["Z"], -2320.0)

                z_tpd = stage._axes["Z"].ticks_per_deg
                z_goals_deg = [g / z_tpd for g in bus.axis_raw_goals[3]]  # type: ignore[attr-defined]
                self.assertGreater(len(z_goals_deg), 0)
                for zg in z_goals_deg:
                    self.assertGreaterEqual(zg, -2500.15, f"Z goal {zg:.2f} violated z_min_deg=-2500 (+1)")
                    self.assertLessEqual(zg, -2319.85, f"Z goal {zg:.2f} violated z_ceiling_deg=-2320 (+1)")

                self.assertGreater(len(bus.z_pwm_writes), 0)  # type: ignore[attr-defined]
                for p in bus.z_pwm_writes:  # type: ignore[attr-defined]
                    self.assertLessEqual(p, stage._z_pwm_cap, f"Z PWM {p} exceeded _z_pwm_cap={stage._z_pwm_cap}")
            finally:
                stage.shutdown()

        # Case B: z_up_sign = -1 (-Z moves toward lens; ceiling at -2480 is LOWER hard stop!)
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_neg.json"
            stage, bus = self._make_stage(
                mem_path,
                x_deg=-50.0,
                y_deg=-200.0,
                z_deg=-2474.0,  # 6 deg from ceiling (-2480) -> +-24 deg Z search would ask for -2498 without clamping!
                z_min_deg=-2500.0,
                z_max_deg=-2300.0,
                z_ceiling_deg=-2480.0,
                z_up_sign=-1,
            )
            try:
                render = _make_giant_emerald_desmid_renderer(
                    org_x=-50.0,
                    org_y=-200.0,
                    org_z=-2476.0,
                    deg_per_px_matrix=self.REAL_40X_MAT,
                    include_organism=False,
                )
                cam = _SyntheticSpiralCamera(render, stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_neg")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                res = auto.spiral_acquire_macro_target(
                    target_x_deg=-50.0,
                    target_y_deg=-200.0,
                    target_z_deg=-2492.0,  # Intentionally past -1 ceiling to test seed clamping too!
                    rings=1,
                    z_search_half_span_deg=24.0,
                )
                self.assertTrue(res["ok"])
                self.assertGreaterEqual(res["landed_pos"]["Z"], -2480.0)

                z_tpd = stage._axes["Z"].ticks_per_deg
                z_goals_deg = [g / z_tpd for g in bus.axis_raw_goals[3]]  # type: ignore[attr-defined]
                self.assertGreater(len(z_goals_deg), 0)
                for zg in z_goals_deg:
                    self.assertGreaterEqual(zg, -2480.15, f"Z goal {zg:.2f} violated z_ceiling_deg=-2480 (-1)")
                    self.assertLessEqual(zg, -2299.85, f"Z goal {zg:.2f} violated z_max_deg=-2300 (-1)")

                self.assertGreater(len(bus.z_pwm_writes), 0)  # type: ignore[attr-defined]
                for p in bus.z_pwm_writes:  # type: ignore[attr-defined]
                    self.assertLessEqual(p, stage._z_pwm_cap, f"Z PWM {p} exceeded _z_pwm_cap={stage._z_pwm_cap}")
            finally:
                stage.shutdown()

    def test_mid_spiral_stop_all_cancellation_aborts_promptly_and_restores_state(self) -> None:
        """Calling stage.stop_all() mid-spiral aborts within < 2.5 s and cleanly restores hold_focus,
        auto_record, AI control, and focus/calibrating busy flags."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_cancel.json"
            stage, _bus = self._make_stage(mem_path, x_deg=-50.0, y_deg=-200.0, z_deg=-2400.0)
            auto: Optional[AutonomyController] = None
            try:
                render = _make_giant_emerald_desmid_renderer(
                    org_x=-50.0,
                    org_y=-200.0,
                    org_z=-2400.0,
                    deg_per_px_matrix=self.REAL_40X_MAT,
                    include_organism=False,
                )
                cam = _SyntheticSpiralCamera(render, stage, width=640, height=360)
                cat = EncounterCatalog(Path(tmp) / "cat_cancel")
                auto = AutonomyController(camera=cam, stage=stage, relay=_DummyRelay(), catalog=cat)

                auto.set_hold_focus(True)
                auto.set_ai_control(True, "Prior Operator Task")
                with auto._lock:
                    auto._auto_record = True
                self.assertTrue(auto._hold_focus_enabled)

                holder: dict = {}

                def _worker() -> None:
                    assert auto is not None
                    holder["res"] = auto.spiral_acquire_macro_target(
                        rings=4,
                        z_search_half_span_deg=24.0,
                    )

                t0 = time.monotonic()
                th = threading.Thread(target=_worker, daemon=True)
                th.start()
                time.sleep(0.35)
                stage.stop_all(release_torque=False)
                th.join(timeout=3.0)
                elapsed = time.monotonic() - t0

                self.assertFalse(th.is_alive(), "spiral_acquire_macro_target hung after stop_all()")
                self.assertLess(elapsed, 2.5, f"Cancellation took too long ({elapsed:.2f}s)")

                res = holder.get("res") or {}
                self.assertFalse(res.get("ok"))
                self.assertFalse(res.get("found"))
                self.assertTrue(res.get("cancelled"))
                self.assertLess(res.get("steps_checked", 999), 81)
                self.assertFalse(auto._focus_busy)
                self.assertFalse(auto._calibrating)
                self.assertTrue(auto._hold_focus_enabled, "hold_focus was not restored in finally!")
                self.assertTrue(auto._auto_record, "auto_record was not restored in finally!")
                self.assertTrue(auto._ai_control_active, "prior AI control active flag was not restored!")
                self.assertEqual(auto._ai_control_task, "Prior Operator Task")
            finally:
                if auto is not None:
                    try:
                        auto.set_hold_focus(False)
                    except Exception:
                        pass
                stage.shutdown()

    def test_api_schema_route_and_mcp_tool_registration(self) -> None:
        """Verify VisionSpiralAcquireRequest defaults/bounds, FastAPI route, and MCP tool + safety caps."""
        req = VisionSpiralAcquireRequest()
        self.assertIsNone(req.target_x_deg)
        self.assertIsNone(req.target_y_deg)
        self.assertIsNone(req.target_z_deg)
        self.assertEqual(req.rings, 2)
        self.assertIsNone(req.step_x_deg)
        self.assertIsNone(req.step_y_deg)
        self.assertEqual(req.z_search_half_span_deg, 24.0)
        self.assertEqual(req.min_dark_px, 8000)
        self.assertEqual(req.min_area_px, 16000)
        self.assertEqual(req.min_sharp_norm, 35.0)
        self.assertTrue(req.center_target)

        with self.assertRaises(ValidationError):
            VisionSpiralAcquireRequest(rings=0)
        with self.assertRaises(ValidationError):
            VisionSpiralAcquireRequest(rings=5)
        with self.assertRaises(ValidationError):
            VisionSpiralAcquireRequest(z_search_half_span_deg=-1.0)
        with self.assertRaises(ValidationError):
            VisionSpiralAcquireRequest(step_x_deg=0.01)

        route_paths = {getattr(r, "path", None) for r in fastapi_app.routes}
        self.assertIn("/api/vision/spiral-acquire", route_paths)

        tools = asyncio.run(mcp.list_tools())
        names = {t.name for t in tools}
        self.assertIn("spiral_acquire_macro_target", names)

        with self.assertRaises(ValueError):
            mcp_spiral_acquire_macro_target(rings=0)
        with self.assertRaises(ValueError):
            mcp_spiral_acquire_macro_target(rings=5)
        with self.assertRaises(ValueError):
            mcp_spiral_acquire_macro_target(z_search_half_span_deg=-5.0)
        with self.assertRaises(ValueError):
            mcp_spiral_acquire_macro_target(z_search_half_span_deg=250.0)
        with self.assertRaises(ValueError):
            mcp_spiral_acquire_macro_target(step_x_deg=0.02)
        with self.assertRaises(ValueError):
            mcp_spiral_acquire_macro_target(step_y_deg=60.0)


if __name__ == "__main__":
    unittest.main()
