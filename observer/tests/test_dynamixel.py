"""Unit tests for DynamixelStageController using an in-memory XL430 Protocol 2.0 bus."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from dynamixel_sdk import COMM_SUCCESS, COMM_TX_FAIL

from app.hardware.dynamixel import (
    ADDR_BAUD_RATE,
    ADDR_GOAL_POSITION,
    ADDR_HARDWARE_ERROR,
    ADDR_ID,
    ADDR_LED,
    ADDR_MOVING,
    ADDR_OPERATING_MODE,
    ADDR_PRESENT_LOAD,
    ADDR_PRESENT_POSITION,
    ADDR_PRESENT_TEMP,
    ADDR_PRESENT_VELOCITY,
    ADDR_PRESENT_VOLTAGE,
    ADDR_PROFILE_ACCEL,
    ADDR_PROFILE_VEL,
    ADDR_RETURN_DELAY,
    ADDR_TORQUE_ENABLE,
    BAUD_CODE_MAP,
    DEFAULT_BAUD,
    MODE_EXTENDED_POSITION,
    TICKS_PER_REV,
    DynamixelStageController,
    StageConfigError,
    StageConnectionError,
    StageLimitError,
    to_signed32,
    to_unsigned32,
)

CODE_TO_BAUD = {v: k for k, v in BAUD_CODE_MAP.items()}


class FakeXL430:
    def __init__(self, servo_id: int, raw_pos: int = 1000, mode: int = 3, baud: int = 57600) -> None:
        self.model = 1060
        self.baud = baud
        self.regs: dict[int, int] = {
            ADDR_ID: servo_id,
            ADDR_BAUD_RATE: BAUD_CODE_MAP.get(baud, 1),
            ADDR_RETURN_DELAY: 250,
            ADDR_OPERATING_MODE: mode,
            ADDR_TORQUE_ENABLE: 0,
            ADDR_LED: 0,
            ADDR_HARDWARE_ERROR: 0,
            ADDR_PROFILE_ACCEL: 0,
            ADDR_PROFILE_VEL: 0,
            ADDR_GOAL_POSITION: to_unsigned32(raw_pos),
            ADDR_MOVING: 0,
            ADDR_PRESENT_LOAD: 0,
            ADDR_PRESENT_VELOCITY: 0,
            ADDR_PRESENT_POSITION: to_unsigned32(raw_pos),
            ADDR_PRESENT_VOLTAGE: 121,
            ADDR_PRESENT_TEMP: 31,
        }

    def power_cycle(self, manual_shift_ticks: int = 0) -> None:
        """Simulate 12V power loss: XL430 loses multi-turn count and boots in [0, 4095]."""
        cur = to_signed32(self.regs[ADDR_PRESENT_POSITION]) + manual_shift_ticks
        single_turn = cur % TICKS_PER_REV
        self.regs[ADDR_PRESENT_POSITION] = to_unsigned32(single_turn)
        self.regs[ADDR_GOAL_POSITION] = to_unsigned32(single_turn)
        self.regs[ADDR_TORQUE_ENABLE] = 0
        self.regs[ADDR_MOVING] = 0


class FakeBus:
    def __init__(self, servos: dict[int, FakeXL430]) -> None:
        self.servos = servos
        self.opened = False
        self.baud = 57600


class FakePortHandler:
    bus: FakeBus = FakeBus({})

    def __init__(self, _port: str) -> None:
        self._port = _port
        self.is_using = False

    def openPort(self) -> bool:
        self.bus.opened = True
        return True

    def closePort(self) -> None:
        self.bus.opened = False

    def setBaudRate(self, baud: int) -> bool:
        self.bus.baud = baud
        return True

    def clearPort(self) -> None:
        pass


class FakePacketHandler:
    def __init__(self, _proto: float) -> None:
        pass

    def getTxRxResult(self, comm: int) -> str:
        return f"COMM({comm})"

    def ping(self, ph: FakePortHandler, sid: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return 0, COMM_TX_FAIL, 0
        return s.model, COMM_SUCCESS, 0

    def read1ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return 0, COMM_TX_FAIL, 0
        return s.regs.get(addr, 0) & 0xFF, COMM_SUCCESS, 0

    def read2ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return 0, COMM_TX_FAIL, 0
        return s.regs.get(addr, 0) & 0xFFFF, COMM_SUCCESS, 0

    def read4ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return 0, COMM_TX_FAIL, 0
        return s.regs.get(addr, 0) & 0xFFFFFFFF, COMM_SUCCESS, 0

    def readTxRx(self, ph: FakePortHandler, sid: int, addr: int, length: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return [], COMM_TX_FAIL, 0
        if getattr(s, "drop_reads", 0) > 0:
            s.drop_reads -= 1
            return [], COMM_TX_FAIL, 0
        # Build byte-accurate RAM image matching XL430 control table
        mem = bytearray(256)
        mem[ADDR_TORQUE_ENABLE] = s.regs.get(ADDR_TORQUE_ENABLE, 0) & 0xFF
        mem[ADDR_HARDWARE_ERROR] = s.regs.get(ADDR_HARDWARE_ERROR, 0) & 0xFF
        mem[ADDR_MOVING] = s.regs.get(ADDR_MOVING, 0) & 0xFF
        load = s.regs.get(ADDR_PRESENT_LOAD, 0) & 0xFFFF
        mem[ADDR_PRESENT_LOAD : ADDR_PRESENT_LOAD + 2] = load.to_bytes(2, "little")
        vel = s.regs.get(ADDR_PRESENT_VELOCITY, 0) & 0xFFFFFFFF
        mem[ADDR_PRESENT_VELOCITY : ADDR_PRESENT_VELOCITY + 4] = vel.to_bytes(4, "little")
        pos = s.regs.get(ADDR_PRESENT_POSITION, 0) & 0xFFFFFFFF
        mem[ADDR_PRESENT_POSITION : ADDR_PRESENT_POSITION + 4] = pos.to_bytes(4, "little")
        volt = s.regs.get(ADDR_PRESENT_VOLTAGE, 0) & 0xFFFF
        mem[ADDR_PRESENT_VOLTAGE : ADDR_PRESENT_VOLTAGE + 2] = volt.to_bytes(2, "little")
        mem[ADDR_PRESENT_TEMP] = s.regs.get(ADDR_PRESENT_TEMP, 0) & 0xFF
        err_byte = 0x80 if s.regs.get(ADDR_HARDWARE_ERROR, 0) else 0
        return list(mem[addr : addr + length]), COMM_SUCCESS, err_byte

    def write1ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return COMM_TX_FAIL, 0
        if addr == ADDR_ID:
            del ph.bus.servos[sid]
            s.regs[ADDR_ID] = val
            ph.bus.servos[val] = s
        elif addr == ADDR_BAUD_RATE:
            s.regs[ADDR_BAUD_RATE] = val & 0xFF
            s.baud = CODE_TO_BAUD.get(val & 0xFF, s.baud)
        else:
            s.regs[addr] = val & 0xFF
        return COMM_SUCCESS, 0

    def write2ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return COMM_TX_FAIL, 0
        s.regs[addr] = val & 0xFFFF
        return COMM_SUCCESS, 0

    def write4ByteTxRx(self, ph: FakePortHandler, sid: int, addr: int, val: int):
        s = ph.bus.servos.get(sid)
        if not s or s.baud != ph.bus.baud:
            return COMM_TX_FAIL, 0
        s.regs[addr] = val & 0xFFFFFFFF
        if addr == ADDR_GOAL_POSITION and s.regs.get(ADDR_TORQUE_ENABLE, 0) == 1:
            # Instantaneous arrival for deterministic unit testing
            s.regs[ADDR_PRESENT_POSITION] = val & 0xFFFFFFFF
            s.regs[ADDR_MOVING] = 0
        return COMM_SUCCESS, 0

    def reboot(self, ph: FakePortHandler, sid: int):
        s = ph.bus.servos.get(sid)
        if not s:
            return COMM_TX_FAIL, 0
        s.regs[ADDR_HARDWARE_ERROR] = 0
        return COMM_SUCCESS, 0


class TestDynamixelStageController(unittest.TestCase):
    def _make_controller(self, servos: dict[int, FakeXL430], mem_path: Path) -> DynamixelStageController:
        FakePortHandler.bus = FakeBus(servos)
        return DynamixelStageController(
            memory_path=mem_path,
            port_handler_cls=FakePortHandler,
            packet_handler_cls=FakePacketHandler,
        )

    def test_extended_mode_homing_limits_and_power_cycle_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2048, mode=3)
            s2 = FakeXL430(2, raw_pos=500, mode=4)
            s3 = FakeXL430(3, raw_pos=1200, mode=3)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                st = ctrl.connect(port="COM9", baudrate=57600)
                self.assertTrue(st["connected"])
                self.assertEqual(st["online_count"], 3)
                # Servos in mode 3 must auto-switch to Extended Position Mode (4)
                self.assertEqual(s1.regs[ADDR_OPERATING_MODE], MODE_EXTENDED_POSITION)
                self.assertEqual(s3.regs[ADDR_OPERATING_MODE], MODE_EXTENDED_POSITION)

                # Zero X at current position (raw 2048) and set soft limits [0, +1080 deg]
                ctrl.set_zero("X")
                ctrl.set_limit("X", "min")
                ctrl.move_abs("X", 1080.0)  # 3 full revolutions (+12288 ticks)
                ctrl.set_limit("X", "max")

                # Verify absolute move outside limits raises StageLimitError
                with self.assertRaises(StageLimitError):
                    ctrl.move_abs("X", 1100.0)
                with self.assertRaises(StageLimitError):
                    ctrl.move_abs("X", -10.0)

                # Verify jog clamps cleanly at limit boundary
                ctrl.jog("X", 50.0)
                st = ctrl.get_status()
                ax_x = next(a for a in st["axes"] if a["name"] == "X")
                self.assertAlmostEqual(ax_x["position_deg"], 1080.0, places=1)

                # Move to 950.0 deg (~2.64 revolutions) and verify Z gear ratio (1.5x)
                ctrl.move_abs("X", 950.0)
                ctrl.set_zero("Z")
                ctrl.move_abs("Z", 360.0)  # 1 knob rev = 1.5 motor revs = 6144 ticks
                self.assertEqual(to_signed32(s3.regs[ADDR_PRESENT_POSITION]), 1200 + 6144)

                ctrl.disconnect()
            finally:
                ctrl.shutdown()

            # Simulate 12V power cycle (loses multi-turn count, keeps single-turn angle!)
            s1.power_cycle(manual_shift_ticks=0)
            s3.power_cycle(manual_shift_ticks=1000)  # ~88 motor deg manual turn -> drift warning!

            # Reopen fresh controller instance reading persisted stage_memory.json
            ctrl2 = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                st2 = ctrl2.connect(port="COM9", baudrate=57600)
                ax_x2 = next(a for a in st2["axes"] if a["name"] == "X")
                ax_z2 = next(a for a in st2["axes"] if a["name"] == "Z")

                self.assertEqual(ax_x2["recovery_status"], "restored")
                self.assertAlmostEqual(ax_x2["position_deg"], 950.0, places=1)
                self.assertEqual(ax_z2["recovery_status"], "drift_warning")

                # Now command X back to 0.0 deg — must apply negative compensated raw goal!
                ctrl2.go_home("X")
                # Force an immediate telemetry read (poller runs async every 80-200ms)
                with ctrl2._lock:
                    ctrl2._read_axis_telemetry_locked(ctrl2._axes["X"])
                st3 = ctrl2.get_status()
                ax_x3 = next(a for a in st3["axes"] if a["name"] == "X")
                self.assertAlmostEqual(ax_x3["position_deg"], 0.0, places=1)
                self.assertEqual(ax_x3["goal_deg"], 0.0)
            finally:
                ctrl2.shutdown()

    def test_one_at_a_time_id_setup_and_collision_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s_factory = FakeXL430(1, raw_pos=300, mode=3)
            ctrl = self._make_controller({1: s_factory}, mem_path)
            try:
                ctrl.connect(port="COM9", baudrate=57600)
                scan = ctrl.scan_bus(max_id=5)
                self.assertEqual([d["id"] for d in scan["found"]], [1])

                # Assign factory ID 1 -> ID 2 for Y axis
                ctrl.assign_servo_id(current_id=1, new_id=2, target_axis="Y")
                self.assertIn(2, FakePortHandler.bus.servos)
                self.assertEqual(FakePortHandler.bus.servos[2].regs[ADDR_OPERATING_MODE], MODE_EXTENDED_POSITION)

                # Add another servo at ID 3 (at 1 Mbps) and verify collision guard refuses reassigning 2 -> 3
                FakePortHandler.bus.servos[3] = FakeXL430(3, raw_pos=0, mode=4, baud=DEFAULT_BAUD)
                with self.assertRaises(StageConfigError):
                    ctrl.assign_servo_id(current_id=2, new_id=3, target_axis="Z")
            finally:
                ctrl.shutdown()

    def test_auto_1mbps_upgrade_and_objective_safety_envelopes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            # All 3 servos start at factory 57600 baud
            s1 = FakeXL430(1, raw_pos=2000, mode=3, baud=57600)
            s2 = FakeXL430(2, raw_pos=2000, mode=3, baud=57600)
            s3 = FakeXL430(3, raw_pos=2000, mode=3, baud=57600)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                # Connect with default (None) -> auto-discovers 57600 & upgrades all 3 to 1 Mbps + Return Delay 0!
                st = ctrl.connect(port="COM9")
                self.assertEqual(st["baudrate"], DEFAULT_BAUD)
                self.assertEqual(st["online_count"], 3)
                for s in (s1, s2, s3):
                    self.assertEqual(s.baud, DEFAULT_BAUD)
                    self.assertEqual(s.regs[ADDR_RETURN_DELAY], 0)
                    self.assertEqual(s.regs[ADDR_OPERATING_MODE], MODE_EXTENDED_POSITION)

                # Master zero all axes
                for name in ("X", "Y", "Z"):
                    ctrl.set_zero(name)

                # Switch to 40x and set tight coverslip Z ceiling (+10 deg) & funnel X max (+20 deg)
                ctrl.switch_objective("40x")
                ctrl.move_abs("Z", 10.0)
                ctrl.set_z_channel_bound("ceiling")
                ctrl.memorize_objective_focus(include_parcentric_xy=False)
                ctrl.move_abs("X", 20.0)
                ctrl.set_objective_xy_bound("x_max")

                # Under 40x, exceeding Z ceiling (+15 deg) or funnel X max (+30 deg) MUST be blocked!
                with self.assertRaises(StageLimitError):
                    ctrl.move_abs("Z", 15.0)
                with self.assertRaises(StageLimitError):
                    ctrl.move_abs("X", 30.0)

                # Safe lens-swap retract drops Z cleanly in negative direction (away from lens)
                ctrl.retract_for_lens_swap()
                with ctrl._lock:
                    ctrl._read_axis_telemetry_locked(ctrl._axes["Z"])
                self.assertLess(ctrl._axes["Z"].position_deg, -1000.0)

                # Switch to 10x: wider envelope allows X=+30 deg and Z=+15 deg
                ctrl.switch_objective("10x")
                ctrl.move_abs("X", 30.0)
                ctrl.move_abs("Z", 15.0)

                # Shift Master Zero on Z while at +15 deg -> 40x ceiling, parfocal, AND z_min/z_max must shift by -15!
                ctrl.switch_objective("40x")
                ctrl.move_abs("Z", -50.0)
                ctrl.set_limit("Z", "min")
                ctrl.move_abs("Z", 10.0)
                ctrl.set_limit("Z", "max")
                ctrl.switch_objective("10x")
                ctrl.move_abs("Z", 15.0)
                ctrl.set_zero("Z")
                cal = ctrl.get_calibration()
                self.assertAlmostEqual(cal["objectives"]["40x"]["z_ceiling_deg"], -5.0, places=1)
                self.assertAlmostEqual(cal["objectives"]["40x"]["parfocal_z_deg"], -5.0, places=1)
                self.assertAlmostEqual(cal["objectives"]["40x"]["z_min_deg"], -65.0, places=1)
                self.assertAlmostEqual(cal["objectives"]["40x"]["z_max_deg"], -5.0, places=1)
                gen0 = ctrl.stop_generation
                ctrl.stop_all()
                self.assertEqual(ctrl.stop_generation, gen0 + 1)
            finally:
                ctrl.shutdown()

    def test_hold_jog_crash_guard_and_z_up_seek_interlock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                # Start hold-jog on Y and stop cleanly
                ctrl.hold_jog("Y", 1, speed="fast")
                self.assertIn("Y", ctrl._hold_jogs)
                ctrl.stop_hold_jog("Y")
                self.assertNotIn("Y", ctrl._hold_jogs)

                # Simulate Y hitting a hard stop during hold-jog (high load 46%, stalled vel=0)
                ctrl.hold_jog("Y", 1, speed="normal")
                with ctrl._lock:
                    ax_y = ctrl._axes["Y"]
                    ctrl._read_axis_telemetry_locked(ax_y)
                    pos_at_stop = ax_y.logical_ticks
                    ax_y.load_pct = 46.0
                    ax_y.present_velocity = 0
                    # 2 consecutive stall ticks trip Crash Guard, cancel hold-jog & back off cleanly
                    ctrl._check_crash_guard_locked()
                    tripped = ctrl._check_crash_guard_locked()
                    self.assertTrue(tripped)
                    self.assertTrue(ax_y.crash_guard_tripped)
                    self.assertNotIn("Y", ctrl._hold_jogs)
                    self.assertLess(ax_y.goal_logical_ticks, pos_at_stop)

                # Safety interlock: stall-seeking Z UP toward Willow Glass coverslip MUST be refused!
                with self.assertRaises(StageLimitError):
                    ctrl.seek_stop("Z", 1, auto_set_limit=True)

                # Safety interlock: +Z Crash Guard trip latches physical ceiling blocking further +Z motion!
                ctrl.set_torque("Z", True)
                with ctrl._lock:
                    ctrl._axes["Y"].load_pct = 0.0
                    ax_z = ctrl._axes["Z"]
                    ctrl._read_axis_telemetry_locked(ax_z)
                    ax_z.goal_logical_ticks = ax_z.logical_ticks + ax_z.deg_to_logical_ticks(120.0)
                    ax_z.moving = True
                    ax_z.load_pct = 28.0
                    ax_z.present_velocity = 0
                    ctrl._check_crash_guard_locked()
                    tripped_z = ctrl._check_crash_guard_locked()
                    self.assertTrue(tripped_z)
                    self.assertIsNotNone(ctrl.z_crash_ceiling_deg)
                    ceil_deg = float(ctrl.z_crash_ceiling_deg)
                with self.assertRaises(StageLimitError):
                    ctrl.move_abs("Z", ceil_deg + 80.0)
                ctrl.set_limit("Z", "clear")
                self.assertIsNone(ctrl.z_crash_ceiling_deg)
            finally:
                ctrl.shutdown()

    def test_transient_packet_drop_retry_keeps_axis_online(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=1500, mode=4)
            ctrl = self._make_controller({1: s1}, mem_path)
            try:
                ctrl.connect(port="COM9", baudrate=57600)
                # Drop 1 packet — single retry must transparently recover!
                s1.drop_reads = 1
                with ctrl._lock:
                    ctrl._read_axis_telemetry_locked(ctrl._axes["X"])
                self.assertTrue(ctrl._axes["X"].online)
                self.assertEqual(ctrl._axes["X"].comm_failures, 0)
            finally:
                ctrl.shutdown()

    def test_per_objective_z_limits_and_scaled_jog_feeds(self) -> None:
        """Verify Z soft limits & focus bands save/restore per objective while X stays shared, and feeds scale."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                ctrl.set_zero("X")
                ctrl.set_zero("Z")
                # Set shared X min and 10x Z min/max
                ctrl.move_abs("X", -50.0)
                ctrl.set_limit("X", "min")
                ctrl.move_abs("Z", -600.0)
                ctrl.set_limit("Z", "min")
                ctrl.move_abs("Z", 400.0)
                ctrl.set_limit("Z", "max")
                deg10_xy, vel10_xy, _ = ctrl._hold_jog_params("X", "normal")
                deg10_z, vel10_z, _ = ctrl._hold_jog_params("Z", "normal")

                # Switch to 4x: Z limits should start fresh (None) while X min stays -50 deg!
                st_4x = ctrl.switch_objective("4x")
                ax_map = {a["name"]: a for a in st_4x["axes"]}
                self.assertAlmostEqual(ax_map["X"]["min_deg"], -50.0, delta=0.5)
                self.assertIsNone(ax_map["Z"]["min_deg"])
                self.assertIsNone(ax_map["Z"]["max_deg"])

                # Set 4x Z limits around +3500..+7400
                ctrl.move_abs("Z", 3500.0)
                ctrl.set_limit("Z", "min")
                ctrl.move_abs("Z", 7400.0)
                ctrl.set_limit("Z", "max")
                deg4_xy, vel4_xy, _ = ctrl._hold_jog_params("X", "normal")
                deg4_z, vel4_z, _ = ctrl._hold_jog_params("Z", "normal")
                self.assertGreater(deg4_xy, deg10_xy * 1.5)
                self.assertGreater(deg4_z, deg10_z * 1.5)

                # Switch back to 10x: 10x Z limits (-600..+400) auto-restore while X stays -50!
                st_10x = ctrl.switch_objective("10x")
                ax_map10 = {a["name"]: a for a in st_10x["axes"]}
                self.assertAlmostEqual(ax_map10["X"]["min_deg"], -50.0, delta=0.5)
                self.assertAlmostEqual(ax_map10["Z"]["min_deg"], -600.0, delta=1.0)
                self.assertAlmostEqual(ax_map10["Z"]["max_deg"], 400.0, delta=1.0)

                # Switch to 40x: jog feeds must be much finer than 10x
                ctrl.switch_objective("40x")
                deg40_z, _, _ = ctrl._hold_jog_params("Z", "normal")
                self.assertLess(deg40_z, deg10_z * 0.5)
            finally:
                ctrl.shutdown()

    def test_z_down_non_blocking_and_swap_pos_moves_z_and_x(self) -> None:
        """Z-min (zoom out / lowering plate) must NOT hard-block manual lowering; Z-max still blocks; Swap Pos moves Z & X."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                ctrl.set_zero("X")
                ctrl.set_zero("Z")
                ctrl.move_abs("Z", -600.0)
                ctrl.set_limit("Z", "min")
                ctrl.move_abs("Z", 400.0)
                ctrl.set_limit("Z", "max")

                # Z UP past max (+450 > +400) MUST still hard-block (lens crash protection!)
                with self.assertRaises(StageLimitError):
                    ctrl.move_abs("Z", 450.0)

                # Z DOWN past min (-2000 < -600) MUST NOT block so user can lower stage freely!
                ctrl.move_abs("Z", -2000.0)
                with ctrl._lock:
                    ctrl._read_axis_telemetry_locked(ctrl._axes["Z"])
                self.assertAlmostEqual(ctrl._axes["Z"].position_deg, -2000.0, delta=1.0)

                # Configure Swap Pos (Z=-11800, Min X=-82) with X currently at -98 -> Go Swap Pos moves BOTH!
                ctrl.move_abs("X", -98.0)
                ctrl.set_swap_clearance(z_swap_retract_deg=-11800.0, x_swap_min_deg=-82.0)
                ctrl.retract_for_lens_swap()
                with ctrl._lock:
                    ctrl._read_axis_telemetry_locked(ctrl._axes["X"])
                    ctrl._read_axis_telemetry_locked(ctrl._axes["Z"])
                self.assertAlmostEqual(ctrl._axes["Z"].position_deg, -11800.0, delta=2.0)
                self.assertAlmostEqual(ctrl._axes["X"].position_deg, -82.0, delta=1.0)
                self.assertGreaterEqual(s3.regs[ADDR_PROFILE_VEL], 180)

                # Next normal move restores Z normal profile_velocity automatically
                ctrl.move_abs("Z", -11700.0)
                self.assertEqual(s3.regs[ADDR_PROFILE_VEL], ctrl._axes["Z"].profile_velocity)
            finally:
                ctrl.shutdown()

    def test_read4_recovers_from_truncated_packet_index_error_and_raises_connection_error(self) -> None:
        """Corrupt RS-485 packets causing dynamixel_sdk IndexError must retry cleanly and never leak raw IndexError."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2500, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=1800, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                pkt = ctrl._packet_handler
                assert pkt is not None
                orig_read4 = pkt.read4ByteTxRx
                calls = {"n": 0}

                # Transient IndexError on attempt 1 leaving port.is_using=True -> attempt 2 clears is_using & recovers!
                def flaky_read4(ph, sid, addr):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        ph.is_using = True
                        raise IndexError("list index out of range")
                    self.assertFalse(ph.is_using)
                    return orig_read4(ph, sid, addr)

                pkt.read4ByteTxRx = flaky_read4  # type: ignore[method-assign]
                with ctrl._lock:
                    val = ctrl._read4_locked(1, ADDR_PRESENT_POSITION)
                self.assertEqual(to_signed32(val), 2500)
                self.assertEqual(calls["n"], 2)

                # Persistent IndexError -> cleanly wrapped as StageConnectionError (not raw IndexError HTTP 500!)
                def always_corrupt_read4(_ph, _sid, _addr):
                    raise IndexError("list index out of range")

                pkt.read4ByteTxRx = always_corrupt_read4  # type: ignore[method-assign]
                with ctrl._lock, self.assertRaises(StageConnectionError):
                    ctrl._read4_locked(1, ADDR_PRESENT_POSITION)
            finally:
                ctrl.shutdown()

    def test_clear_single_limit_min_or_max_preserves_opposite_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                ctrl.set_zero("Z")
                ctrl.move_abs("Z", -500.0)
                ctrl.set_limit("Z", "min")
                ctrl.move_abs("Z", -100.0)
                st_both = ctrl.set_limit("Z", "max")
                ax_z = next(a for a in st_both["axes"] if a["name"] == "Z")
                self.assertIsNotNone(ax_z["min_deg"])
                self.assertIsNotNone(ax_z["max_deg"])

                # Remove ONLY max -> min MUST remain intact!
                st_no_max = ctrl.set_limit("Z", "clear_max")
                ax_z2 = next(a for a in st_no_max["axes"] if a["name"] == "Z")
                self.assertAlmostEqual(ax_z2["min_deg"], -500.0, delta=1.0)
                self.assertIsNone(ax_z2["max_deg"])
                self.assertIsNone(st_no_max["calibration"]["objectives"]["10x"]["z_max_deg"])
                self.assertIsNotNone(st_no_max["calibration"]["objectives"]["10x"]["z_min_deg"])

                # Re-set max and remove ONLY min -> max MUST remain intact!
                ctrl.move_abs("Z", -50.0)
                ctrl.set_limit("Z", "max")
                st_no_min = ctrl.set_limit("Z", "clear_min")
                ax_z3 = next(a for a in st_no_min["axes"] if a["name"] == "Z")
                self.assertIsNone(ax_z3["min_deg"])
                self.assertAlmostEqual(ax_z3["max_deg"], -50.0, delta=1.0)
            finally:
                ctrl.shutdown()

    def test_hold_jog_monotonic_and_halt_never_pulls_back_on_overshoot(self) -> None:
        """Hold-jog must never pull Goal backward on stale reads, and braking must never reverse on coast overshoot."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                ctrl.set_zero("Z")

                # 1. Start +Z hold-jog, then simulate stale ax.raw_position lagging behind the prior goal
                ctrl.hold_jog("Z", +1, speed="normal")
                with ctrl._lock:
                    ax_z = ctrl._axes["Z"]
                    goal_after_first = ax_z.goal_logical_ticks
                    assert goal_after_first is not None
                    ax_z.raw_position = 2000 - 300  # Stale telemetry behind true shaft position
                ctrl.hold_jog("Z", +1, speed="normal")
                with ctrl._lock:
                    self.assertGreaterEqual(ctrl._axes["Z"].goal_logical_ticks, goal_after_first)

                # 2. Simulate +Z moving fast upward & coasting +90 ticks forward while torque-cut braking
                with ctrl._lock:
                    ax_z = ctrl._axes["Z"]
                    s3.regs[ADDR_PRESENT_POSITION] = to_unsigned32(2500)
                    s3.regs[ADDR_PRESENT_VELOCITY] = to_unsigned32(70)
                    s3.regs[ADDR_MOVING] = 1
                    ax_z.raw_position = 2500
                    ax_z.present_velocity = 70
                    ax_z.moving = True
                    ax_z.goal_logical_ticks = 4000

                pkt = ctrl._packet_handler
                assert pkt is not None
                orig_write1 = pkt.write1ByteTxRx
                torque_seq: list[int] = []

                def coasting_write1(ph, sid, addr, val):
                    if sid == 3 and addr == ADDR_TORQUE_ENABLE:
                        torque_seq.append(val)
                        if val == 0:
                            # Gearbox friction coasts +90 ticks forward & halts cleanly at 2590
                            s3.regs[ADDR_PRESENT_POSITION] = to_unsigned32(2590)
                            s3.regs[ADDR_PRESENT_VELOCITY] = 0
                            s3.regs[ADDR_MOVING] = 0
                    return orig_write1(ph, sid, addr, val)

                pkt.write1ByteTxRx = coasting_write1  # type: ignore[method-assign]
                ctrl.stop_hold_jog("Z")

                # Must cut torque briefly (0 -> 1) to clear PID/trajectory windup, then lock Goal == landed 2590!
                self.assertEqual(torque_seq, [0, 1])
                self.assertTrue(ctrl._axes["Z"].torque_enabled)
                self.assertEqual(to_signed32(s3.regs[ADDR_GOAL_POSITION]), 2590)
                self.assertEqual(ctrl._axes["Z"].goal_logical_ticks, 2590 - ctrl._axes["Z"].zero_raw)
                self.assertEqual(s3.regs[ADDR_PROFILE_VEL], ctrl._axes["Z"].profile_velocity)
            finally:
                ctrl.shutdown()

    def test_retract_for_lens_swap_refuses_stale_upward_target(self) -> None:
        """Lens-swap retract must NEVER move Z upward toward the objective when z_swap_retract_deg is stale."""
        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "stage_memory.json"
            s1 = FakeXL430(1, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s2 = FakeXL430(2, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            s3 = FakeXL430(3, raw_pos=2000, mode=4, baud=DEFAULT_BAUD)
            ctrl = self._make_controller({1: s1, 2: s2, 3: s3}, mem_path)
            try:
                ctrl.connect(port="COM9")
                ctrl.set_zero("Z")
                # Simulate stale saved retract preset ABOVE current Z=0.0 (+350 deg upward toward lens!)
                with ctrl._lock:
                    ctrl._calibration["z_up_sign"] = 1
                    ctrl._calibration["z_swap_retract_deg"] = 350.0
                with self.assertRaises(StageLimitError):
                    ctrl.retract_for_lens_swap()
                # Safe downward retract (-800 deg) must still succeed cleanly
                with ctrl._lock:
                    ctrl._calibration["z_swap_retract_deg"] = -800.0
                st = ctrl.retract_for_lens_swap()
                z_ax = next(a for a in st["axes"] if a["name"] == "Z")
                self.assertLess(z_ax["goal_deg"], -790.0)
            finally:
                ctrl.shutdown()


if __name__ == "__main__":
    unittest.main()
