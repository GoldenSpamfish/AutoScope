"""ROBOTIS Dynamixel XL430-W250-T 3-Axis Stage & Focus controller over U2D2 (Protocol 2.0).

Features:
  - Auto-detection of FTDI U2D2 USB-to-TTL adapter (VID 0x0403), isolated from CP210x relay.
  - Extended Position Control Mode (Operating Mode 4, +/-256 rev, 4096 ticks/rev).
  - Persistent multi-turn position memory across server restarts and 12V power cycles
    (unwraps single-turn 12-bit magnetic encoder against last saved multi-turn tick count).
  - Manual Set-Zero homing + Soft Min/Max travel limits + per-axis gear ratio & direction.
  - One-at-a-time Factory ID Setup helper (bus scan, LED blink identify, safe ID assignment).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler

from app.hardware.relay import list_serial_ports

# ---------------------------------------------------------------------------
# XL430-W250-T Protocol 2.0 Control Table (verified against ROBOTIS e-Manual)
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = 2.0
DEFAULT_BAUD = 1000000
FACTORY_BAUD = 57600
SUPPORTED_BAUDS = (1000000, 57600, 115200, 9600)

ADDR_MODEL_NUMBER = 0       # 2B, R   (1060 = XL430-W250-T)
ADDR_ID = 7                 # 1B, RW  (EEPROM, 0..252, default 1)
ADDR_BAUD_RATE = 8          # 1B, RW  (EEPROM, 1 = 57600, 3 = 1M)
ADDR_RETURN_DELAY = 9       # 1B, RW  (EEPROM, 2 us/unit, default 250 = 500 us; 0 = instant)
ADDR_OPERATING_MODE = 11    # 1B, RW  (EEPROM, 4 = Extended Position)

BAUD_CODE_MAP = {
    9600: 0,
    57600: 1,
    115200: 2,
    1000000: 3,
}

OBJECTIVE_ORDER = ("4x", "10x", "40x", "100x")


def _default_objective_entry(
    label: str,
    barrel_mm: float,
    wd_mm: float,
    um_per_px: float,
    deg_per_px: float,
    parfocal_z: Optional[float] = None,
) -> dict:
    return {
        "label": label,
        "barrel_length_mm": barrel_mm,
        "working_distance_mm": wd_mm,
        "um_per_px": um_per_px,
        "deg_per_px_matrix": [[deg_per_px, 0.0], [0.0, deg_per_px]],
        "parfocal_z_deg": parfocal_z,
        "parcentric_xy_deg": [0.0, 0.0],
        "z_floor_deg": None,
        "z_ceiling_deg": None,
        "z_min_deg": None,
        "z_max_deg": None,
        "focus_history_z_deg": [],
        "focus_band_deg": None,
        "xy_bounds_deg": {"x_min": None, "x_max": None, "y_min": None, "y_max": None},
        "calibrated": False,
    }


DEFAULT_OPTICAL_CALIBRATION = {
    "active_objective": "10x",
    "z_up_sign": 1,  # +1: +Z deg moves stage UP toward objective; -1: -Z moves stage UP
    "z_swap_retract_deg": None,  # Memorized safe Z height for turret rotation
    "swap_drop_delta_deg": 4500.0,  # Fallback relative Z retract distance when z_swap_retract_deg is unset
    "x_swap_min_deg": None,  # Minimum safe X (deg) so the 40x objective clears the slide inlet tube during rotation
    "objectives": {
        "4x": _default_objective_entry("4x", 31.0, 18.0, 1.62, 0.030),
        "10x": _default_objective_entry("10x", 38.0, 6.0, 0.65, 0.012, parfocal_z=0.0),
        "40x": _default_objective_entry("40x", 45.5, 0.60, 0.16, 0.003),
        "100x": _default_objective_entry("100x", 46.5, 0.15, 0.065, 0.0012),
    },
}
ADDR_HOMING_OFFSET = 20     # 4B, RW  (EEPROM, int32)
ADDR_TORQUE_ENABLE = 64     # 1B, RW  (RAM, 0/1)
ADDR_LED = 65               # 1B, RW  (RAM, 0/1)
ADDR_HARDWARE_ERROR = 70    # 1B, R   (RAM, bitmask)
ADDR_POSITION_D_GAIN = 80   # 2B, RW  (RAM, 0..16383; factory 0)
ADDR_POSITION_I_GAIN = 82   # 2B, RW  (RAM, 0..16383; factory 0)
ADDR_POSITION_P_GAIN = 84   # 2B, RW  (RAM, 0..16383; factory 640)
ADDR_GOAL_PWM = 100         # 2B, RW  (RAM, 0..885; caps max torque in Extended Position Mode!)
ADDR_PROFILE_ACCEL = 108    # 4B, RW  (RAM, uint32)
ADDR_PROFILE_VEL = 112      # 4B, RW  (RAM, uint32)
ADDR_GOAL_POSITION = 116    # 4B, RW  (RAM, int32)
ADDR_MOVING = 122           # 1B, R   (RAM, 0/1)
ADDR_PRESENT_LOAD = 126     # 2B, R   (RAM, int16, 0.1%)
ADDR_PRESENT_VELOCITY = 128 # 4B, R   (RAM, int32)
ADDR_PRESENT_POSITION = 132 # 4B, R   (RAM, int32)
ADDR_PRESENT_VOLTAGE = 144  # 2B, R   (RAM, uint16, 0.1 V)
ADDR_PRESENT_TEMP = 146     # 1B, R   (RAM, uint8, deg C)

MODE_EXTENDED_POSITION = 4
TICKS_PER_REV = 4096
EXTENDED_POS_MIN = -1_048_575
EXTENDED_POS_MAX = 1_048_575

# Drift threshold (ticks) beyond which a power-cycle recovery raises a verification warning (~30 deg)
POWER_CYCLE_DRIFT_WARN_TICKS = 341
MAX_CONSECUTIVE_FAILURES = 15
OFFLINE_SILENCE_S = 1.8
OFFLINE_REPING_INTERVAL_S = 1.2
SERIAL_RX_TIMEOUT_FLOOR_MS = 85.0

# Contiguous RAM telemetry block: Addr 122 (Moving) .. Addr 146 (Present Temperature) = 25 bytes
TELEMETRY_BLOCK_START = ADDR_MOVING   # 122
TELEMETRY_BLOCK_LEN = (ADDR_PRESENT_TEMP - ADDR_MOVING) + 1  # 25 bytes
# Contiguous RAM status block: Addr 64 (Torque Enable) .. Addr 70 (Hardware Error) = 7 bytes
STATUS_BLOCK_START = ADDR_TORQUE_ENABLE  # 64
STATUS_BLOCK_LEN = (ADDR_HARDWARE_ERROR - ADDR_TORQUE_ENABLE) + 1  # 7 bytes

MODEL_NAMES = {
    1060: "XL430-W250-T",
    1020: "XM430-W350",
    1030: "XM430-W210",
    1070: "XC430-W150",
    1080: "XC430-W240",
    1160: "2XL430-W250",
    1190: "XL330-M077",
    1200: "XL330-M288",
}

HW_ERROR_FLAGS = (
    (0x01, "Input Voltage"),
    (0x04, "Overheating"),
    (0x08, "Motor Encoder"),
    (0x10, "Electrical Shock"),
    (0x20, "Overload"),
)

AXIS_ORDER = ("X", "Y", "Z")
DEFAULT_AXIS_SPECS = {
    "X": {"label": "X Stage", "servo_id": 1, "gear_ratio": 1.0, "profile_velocity": 14, "profile_acceleration": 10},
    "Y": {"label": "Y Stage", "servo_id": 2, "gear_ratio": 1.0, "profile_velocity": 14, "profile_acceleration": 10},
    "Z": {"label": "Z Focus", "servo_id": 3, "gear_ratio": 1.5, "profile_velocity": 45, "profile_acceleration": 15},
}

HOLD_JOG_PRESETS = {
    "XY": {
        # Profile Velocity sets exact smooth glide speed (1 unit = 1.374 deg/s); lookahead stays
        # >= 3 deg so the XL430 always applies clean breakaway torque past rack stiction!
        "fine": (2.75, 2, 6),      # ~2.7 deg/s (breaks stiction cleanly, smooth 10x framing)
        "normal": (6.87, 5, 10),   # ~6.9 deg/s (smooth slide scan)
        "fast": (19.2, 14, 18),    # ~19.2 deg/s (~4s across full X travel)
    },
    "Z": {
        "fine": (20.0, 20, 12),    # ~11 um/s (silky 10x fine focus, zero jerk)
        "normal": (110.0, 70, 30), # ~61 um/s
        "fast": (320.0, 180, 55),  # ~180 um/s
    },
}

# Per-objective jog feed multipliers (4x has 2.5x wider FOV & ~6x deeper DOF; 40x/100x need sub-micron finesse)
OBJECTIVE_JOG_SCALE = {
    "4x": {"XY": 1.85, "Z": 2.0},
    "10x": {"XY": 1.0, "Z": 1.0},
    "40x": {"XY": 0.48, "Z": 0.35},
    "100x": {"XY": 0.35, "Z": 0.20},
}

# XL430 kinematic unit conversions for zero-overshoot braking stop
XL430_VEL_TICKS_PER_S = (0.229 * TICKS_PER_REV) / 60.0       # 15.633 ticks/s per Present Velocity unit
XL430_ACCEL_TICKS_PER_S2 = (214.577 * TICKS_PER_REV) / 3600.0  # 244.14 ticks/s^2 per Profile Accel unit
BRAKE_PROFILE_ACCEL = 200  # 48,828 ticks/s^2 -> crisp <30 ms halt without reversal!

# Crash Guard & Gentle Stall-Seek Defaults (XL430 PWM scale: 0..885)
# Z fine-focus (~200 um/rev x 1.5:1 gear) has ~180x higher mechanical advantage than XY,
# so Z gets a much gentler PWM cap and tighter stall-load trip threshold!
DEFAULT_NORMAL_PWM_CAP = 460      # ~52% max torque for XY rack-and-pinion
DEFAULT_Z_PWM_CAP = 420           # ~47% max torque so Z Fast jog/sweep isn't speed-starved (Crash Guard still trips at 22%!)
DEFAULT_CRASH_LOAD_PCT = 38.0     # XY crash guard stall load trip
DEFAULT_Z_CRASH_LOAD_PCT = 22.0   # Z crash guard stall load trip (ultra-sensitive)
SEEK_PWM_CAP = {"XY": 280, "Z": 160}
SEEK_STALL_LOAD_PCT = {"XY": 26.0, "Z": 18.0}
SEEK_PROFILE_VEL = 16             # ~3.7 RPM slow gentle creep
SEEK_RATE_DEG_S = {"XY": 18.0, "Z": 80.0}
CRASH_BACKOFF_DEG = {"XY": 3.0, "Z": 12.0}

DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "stage_memory.json"


# ---------------------------------------------------------------------------
# Exceptions & pure math helpers
# ---------------------------------------------------------------------------
class StageConnectionError(RuntimeError):
    """Raised when the U2D2 bus cannot be opened or a servo cannot be reached."""


class StageLimitError(ValueError):
    """Raised when a commanded position violates soft or hardware travel limits."""


class StageConfigError(ValueError):
    """Raised on invalid axis/servo configuration or ID assignment conflict."""


def to_signed32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def to_unsigned32(val: int) -> int:
    return int(val) & 0xFFFFFFFF


def to_signed16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if val >= 0x8000 else val


def decode_hw_errors(mask: int) -> list[str]:
    return [name for bit, name in HW_ERROR_FLAGS if mask & bit]


def unwrap_multiturn_offset(raw_now: int, last_unwrapped_raw: int) -> tuple[int, int]:
    """Compute integer-revolution offset (k * 4096) reconciling raw_now to last_unwrapped_raw.

    Returns (session_raw_offset, residual_ticks) where:
      recovered_unwrapped = raw_now + session_raw_offset
      residual_ticks = recovered_unwrapped - last_unwrapped_raw  (in [-2048, +2048])
    """
    k = round((last_unwrapped_raw - raw_now) / float(TICKS_PER_REV))
    offset = int(k) * TICKS_PER_REV
    residual = (raw_now + offset) - last_unwrapped_raw
    return offset, int(residual)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class StageEvent:
    timestamp: str
    level: str  # "info" | "ok" | "warn" | "error"
    message: str

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "message": self.message,
        }


@dataclass
class AxisState:
    name: str
    label: str
    servo_id: int
    gear_ratio: float = 1.0
    invert: bool = False
    profile_velocity: int = 60
    profile_acceleration: int = 20
    backlash_ticks: int = 0

    # Persistent calibration & multi-turn memory
    homed: bool = False
    zero_raw: int = 0
    min_pos_ticks: Optional[int] = None
    max_pos_ticks: Optional[int] = None
    last_unwrapped_raw: Optional[int] = None

    # Session runtime state
    online: bool = False
    model_number: Optional[int] = None
    model_name: Optional[str] = None
    operating_mode: Optional[int] = None
    session_raw_offset: int = 0
    last_move_dir: int = 0
    recovery_status: str = "unhomed"  # "homed" | "restored" | "drift_warning" | "unhomed"
    recovery_residual_deg: float = 0.0

    raw_position: int = 0
    goal_logical_ticks: Optional[int] = None
    torque_enabled: bool = False
    moving: bool = False
    present_velocity: int = 0
    load_pct: float = 0.0
    voltage_v: float = 0.0
    temp_c: int = 0
    hw_error: int = 0
    comm_failures: int = 0
    last_ok_mono: float = 0.0
    stall_ticks: int = 0
    crash_guard_tripped: bool = False
    last_saved_raw: Optional[int] = None
    last_error: Optional[str] = None

    @property
    def ticks_per_deg(self) -> float:
        return (TICKS_PER_REV * max(0.05, float(self.gear_ratio))) / 360.0

    @property
    def dir_sign(self) -> int:
        return -1 if self.invert else 1

    @property
    def unwrapped_raw(self) -> int:
        return self.raw_position + self.session_raw_offset

    @property
    def logical_ticks(self) -> int:
        return self.dir_sign * (self.unwrapped_raw - self.zero_raw)

    @property
    def position_deg(self) -> float:
        return self.logical_ticks / self.ticks_per_deg

    def deg_to_logical_ticks(self, deg: float) -> int:
        return int(round(float(deg) * self.ticks_per_deg))

    def logical_ticks_to_deg(self, ticks: Optional[int]) -> Optional[float]:
        if ticks is None:
            return None
        return round(ticks / self.ticks_per_deg, 2)

    def logical_to_raw_goal(self, target_logical_ticks: int) -> int:
        target_unwrapped = self.zero_raw + self.dir_sign * int(target_logical_ticks)
        return int(target_unwrapped - self.session_raw_offset)

    def to_memory_dict(self) -> dict:
        return {
            "servo_id": self.servo_id,
            "gear_ratio": self.gear_ratio,
            "invert": self.invert,
            "profile_velocity": self.profile_velocity,
            "profile_acceleration": self.profile_acceleration,
            "backlash_ticks": self.backlash_ticks,
            "homed": self.homed,
            "zero_raw": self.zero_raw,
            "min_pos_ticks": self.min_pos_ticks,
            "max_pos_ticks": self.max_pos_ticks,
            "last_unwrapped_raw": self.last_unwrapped_raw,
        }

    def to_status_dict(self) -> dict:
        pos_deg = round(self.position_deg, 2) if self.online else (
            round(self.dir_sign * ((self.last_unwrapped_raw or 0) - self.zero_raw) / self.ticks_per_deg, 2)
            if self.last_unwrapped_raw is not None
            else None
        )
        return {
            "name": self.name,
            "label": self.label,
            "servo_id": self.servo_id,
            "online": self.online,
            "model_name": self.model_name or "XL430-W250-T",
            "operating_mode": self.operating_mode,
            "gear_ratio": self.gear_ratio,
            "invert": self.invert,
            "profile_velocity": self.profile_velocity,
            "profile_acceleration": self.profile_acceleration,
            "backlash_ticks": self.backlash_ticks,
            "homed": self.homed,
            "recovery_status": self.recovery_status,
            "recovery_residual_deg": round(self.recovery_residual_deg, 2),
            "position_deg": pos_deg,
            "position_ticks": self.logical_ticks if self.online else None,
            "raw_ticks": self.raw_position if self.online else None,
            "goal_deg": self.logical_ticks_to_deg(self.goal_logical_ticks),
            "min_deg": self.logical_ticks_to_deg(self.min_pos_ticks),
            "max_deg": self.logical_ticks_to_deg(self.max_pos_ticks),
            "torque_enabled": self.torque_enabled,
            "moving": self.moving,
            "present_velocity": self.present_velocity,
            "load_pct": round(self.load_pct, 1),
            "crash_guard_tripped": self.crash_guard_tripped,
            "voltage_v": round(self.voltage_v, 1),
            "temp_c": self.temp_c,
            "hw_error": self.hw_error,
            "hw_errors": decode_hw_errors(self.hw_error),
            "last_error": self.last_error,
        }


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
class DynamixelStageController:
    """Thread-safe U2D2 / XL430-W250-T 3-axis stage controller with persistent memory."""

    def __init__(
        self,
        memory_path: Optional[Path] = None,
        default_baud: int = DEFAULT_BAUD,
        port_handler_cls=PortHandler,
        packet_handler_cls=PacketHandler,
    ) -> None:
        self.memory_path = Path(memory_path) if memory_path else DEFAULT_MEMORY_PATH
        self._port_handler_cls = port_handler_cls
        self._packet_handler_cls = packet_handler_cls

        self._lock = threading.RLock()
        self._snap_lock = threading.Lock()
        self._snap_positions: dict[str, Optional[float]] = {n: None for n in AXIS_ORDER}
        self._snap_motion: dict[str, bool] = {n: False for n in AXIS_ORDER}
        self._snap_axis_ready: dict[str, dict] = {
            n: {"homed": False, "min_deg": None, "moving": False} for n in AXIS_ORDER
        }
        self._port_handler: Optional[PortHandler] = None
        self._packet_handler: Optional[PacketHandler] = None
        self._port: Optional[str] = None
        self._baudrate: int = default_baud
        self._connected: bool = False
        self._last_error: Optional[str] = None
        self._last_scan: list[dict] = []

        self._axes: dict[str, AxisState] = {
            name: AxisState(name=name, **spec) for name, spec in DEFAULT_AXIS_SPECS.items()
        }
        self._calibration: dict = json.loads(json.dumps(DEFAULT_OPTICAL_CALIBRATION))
        self._snap_calibration: dict = json.loads(json.dumps(self._calibration))
        self._snap_status: Optional[dict] = None
        self._sync_read: Optional[GroupSyncRead] = None
        self._sync_write_goal: Optional[GroupSyncWrite] = None
        self._use_group_sync: bool = (port_handler_cls is PortHandler and packet_handler_cls is PacketHandler)

        self._events: deque[StageEvent] = deque(maxlen=50)
        self._subscribers: set[Callable[[], None]] = set()

        self._stop_poll = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._last_disk_save_mono: float = 0.0
        self._dirty_memory: bool = False
        self._hold_jogs: dict[str, dict] = {}
        self._crash_guard_enabled: bool = True
        self._crash_load_pct: float = DEFAULT_CRASH_LOAD_PCT
        self._z_crash_load_pct: float = DEFAULT_Z_CRASH_LOAD_PCT
        self._normal_pwm_cap: int = DEFAULT_NORMAL_PWM_CAP
        self._z_pwm_cap: int = DEFAULT_Z_PWM_CAP
        self._seeking_axis: Optional[str] = None
        self._cancel_seek = threading.Event()
        self._stop_generation: int = 0
        self._z_crash_ceiling_deg: Optional[float] = None
        self._last_move_peak_load_pct: dict[str, float] = {n: 0.0 for n in AXIS_ORDER}

        self._load_memory()
        with self._lock:
            self._snap_status = self._build_status_locked()

    @property
    def stop_generation(self) -> int:
        return self._stop_generation

    @property
    def z_crash_ceiling_deg(self) -> Optional[float]:
        return self._z_crash_ceiling_deg

    # ------------------------------------------------------------------
    # Subscriptions & logging
    # ------------------------------------------------------------------
    def subscribe(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._subscribers.add(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._subscribers.discard(callback)

    def _notify(self) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb()
            except Exception:
                pass

    def _log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._events.appendleft(StageEvent(timestamp=ts, level=level, message=message))
            snap = self._build_status_locked()
        with self._snap_lock:
            self._snap_status = snap

    # ------------------------------------------------------------------
    # Persistent JSON memory (atomic writes)
    # ------------------------------------------------------------------
    def _load_memory(self) -> None:
        if not self.memory_path.exists():
            return
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._log("warn", f"Could not read stage memory file: {exc}")
            return

        saved_baud = data.get("baudrate")
        if isinstance(saved_baud, int) and saved_baud in SUPPORTED_BAUDS:
            self._baudrate = saved_baud

        saved_axes = data.get("axes", {})
        for name, ax in self._axes.items():
            cfg = saved_axes.get(name)
            if not isinstance(cfg, dict):
                continue
            if isinstance(cfg.get("servo_id"), int) and 0 <= cfg["servo_id"] <= 252:
                ax.servo_id = cfg["servo_id"]
            if isinstance(cfg.get("gear_ratio"), (int, float)) and cfg["gear_ratio"] > 0:
                ax.gear_ratio = float(cfg["gear_ratio"])
            if isinstance(cfg.get("invert"), bool):
                ax.invert = cfg["invert"]
            if isinstance(cfg.get("profile_velocity"), int) and cfg["profile_velocity"] > 0:
                ax.profile_velocity = cfg["profile_velocity"]
            if isinstance(cfg.get("profile_acceleration"), int) and cfg["profile_acceleration"] >= 0:
                ax.profile_acceleration = cfg["profile_acceleration"]
            if isinstance(cfg.get("backlash_ticks"), int) and 0 <= cfg["backlash_ticks"] <= 4096:
                ax.backlash_ticks = cfg["backlash_ticks"]
            if isinstance(cfg.get("homed"), bool):
                ax.homed = cfg["homed"]
            if isinstance(cfg.get("zero_raw"), int):
                ax.zero_raw = cfg["zero_raw"]
            if isinstance(cfg.get("min_pos_ticks"), int):
                ax.min_pos_ticks = cfg["min_pos_ticks"]
            if isinstance(cfg.get("max_pos_ticks"), int):
                ax.max_pos_ticks = cfg["max_pos_ticks"]
            if isinstance(cfg.get("last_unwrapped_raw"), int):
                ax.last_unwrapped_raw = cfg["last_unwrapped_raw"]
                ax.last_saved_raw = ax.last_unwrapped_raw

        saved_cal = data.get("calibration")
        if isinstance(saved_cal, dict):
            active = saved_cal.get("active_objective")
            if active in self._calibration["objectives"]:
                self._calibration["active_objective"] = active
            if saved_cal.get("z_up_sign") in (-1, 1):
                self._calibration["z_up_sign"] = int(saved_cal["z_up_sign"])
            if isinstance(saved_cal.get("z_swap_retract_deg"), (int, float)):
                self._calibration["z_swap_retract_deg"] = float(saved_cal["z_swap_retract_deg"])
            if isinstance(saved_cal.get("swap_drop_delta_deg"), (int, float)) and saved_cal["swap_drop_delta_deg"] > 0:
                self._calibration["swap_drop_delta_deg"] = float(saved_cal["swap_drop_delta_deg"])
            if isinstance(saved_cal.get("x_swap_min_deg"), (int, float)):
                self._calibration["x_swap_min_deg"] = float(saved_cal["x_swap_min_deg"])
            objs = saved_cal.get("objectives")
            if isinstance(objs, dict):
                for obj_key, obj_val in objs.items():
                    if obj_key in self._calibration["objectives"] and isinstance(obj_val, dict):
                        dst = self._calibration["objectives"][obj_key]
                        for k, v in obj_val.items():
                            if k == "xy_bounds_deg" and isinstance(v, dict):
                                dst["xy_bounds_deg"].update(v)
                            else:
                                dst[k] = v

    def _save_memory_locked(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (not self._dirty_memory or (now - self._last_disk_save_mono) < 1.0):
            return
        try:
            self.memory_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 2,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "baudrate": self._baudrate,
                "axes": {name: ax.to_memory_dict() for name, ax in self._axes.items()},
                "calibration": self._calibration,
            }
            tmp_path = self.memory_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.memory_path)
            self._last_disk_save_mono = now
            self._dirty_memory = False
            for ax in self._axes.values():
                if ax.online:
                    ax.last_saved_raw = ax.unwrapped_raw
        except Exception as exc:
            self._log("error", f"Failed to persist stage memory: {exc}")

    # ------------------------------------------------------------------
    # Low-level Dynamixel Protocol 2.0 I/O helpers (call with lock held)
    # ------------------------------------------------------------------
    @staticmethod
    def _reset_port_busy_locked(ph: Optional[PortHandler]) -> None:
        """Clear leaked dynamixel_sdk PortHandler.is_using flag (self._lock already serializes all COM3 I/O)."""
        if ph is not None and getattr(ph, "is_using", False):
            ph.is_using = False

    def _require_connected_locked(self) -> tuple[PortHandler, PacketHandler]:
        if not self._connected or self._port_handler is None or self._packet_handler is None:
            raise StageConnectionError("U2D2 stage controller is not connected.")
        self._reset_port_busy_locked(self._port_handler)
        return self._port_handler, self._packet_handler

    def _get_axis_locked(self, axis_name: str) -> AxisState:
        key = (axis_name or "").strip().upper()
        if key not in self._axes:
            raise StageConfigError(f"Unknown axis {axis_name!r}. Expected one of {AXIS_ORDER}.")
        return self._axes[key]

    def _ping_locked(self, servo_id: int) -> Optional[int]:
        ph, pkt = self._require_connected_locked()
        try:
            model, comm, _err = pkt.ping(ph, int(servo_id))
            if comm == COMM_SUCCESS:
                return int(model)
        except Exception:
            pass
        finally:
            self._reset_port_busy_locked(ph)
        return None

    def _read1_locked(self, servo_id: int, addr: int) -> int:
        ph, pkt = self._require_connected_locked()
        last_err_str = "truncated packet"
        for attempt, delay_s in enumerate((0.015, 0.04, 0.09, 0.0)):
            self._reset_port_busy_locked(ph)
            try:
                val, comm, err = pkt.read1ByteTxRx(ph, int(servo_id), addr)
                if comm == COMM_SUCCESS:
                    if err != 0 and addr != ADDR_HARDWARE_ERROR:
                        # Non-fatal hardware error flag may accompany valid data; still return val
                        pass
                    return int(val)
                last_err_str = pkt.getTxRxResult(comm)
            except (IndexError, TypeError) as exc:
                # dynamixel_sdk can raise IndexError when a noisy RS-485 bus returns a truncated status packet
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if delay_s > 0.0:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(delay_s)
        raise StageConnectionError(f"ID {servo_id} read1@{addr}: {last_err_str}")

    def _read2_locked(self, servo_id: int, addr: int) -> int:
        ph, pkt = self._require_connected_locked()
        last_err_str = "truncated packet"
        for attempt, delay_s in enumerate((0.015, 0.04, 0.09, 0.0)):
            self._reset_port_busy_locked(ph)
            try:
                val, comm, _err = pkt.read2ByteTxRx(ph, int(servo_id), addr)
                if comm == COMM_SUCCESS:
                    return int(val)
                last_err_str = pkt.getTxRxResult(comm)
            except (IndexError, TypeError) as exc:
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if delay_s > 0.0:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(delay_s)
        raise StageConnectionError(f"ID {servo_id} read2@{addr}: {last_err_str}")

    def _read4_locked(self, servo_id: int, addr: int) -> int:
        ph, pkt = self._require_connected_locked()
        last_err_str = "truncated packet"
        for attempt, delay_s in enumerate((0.015, 0.04, 0.09, 0.0)):
            self._reset_port_busy_locked(ph)
            try:
                val, comm, _err = pkt.read4ByteTxRx(ph, int(servo_id), addr)
                if comm == COMM_SUCCESS:
                    return int(val)
                last_err_str = pkt.getTxRxResult(comm)
            except (IndexError, TypeError) as exc:
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if delay_s > 0.0:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(delay_s)
        raise StageConnectionError(f"ID {servo_id} read4@{addr}: {last_err_str}")

    def _read_block_locked(self, servo_id: int, addr: int, length: int, retries: int = 1) -> tuple[list[int], int]:
        """Read a contiguous block of registers with automatic retry on transient RS-485 glitches."""
        ph, pkt = self._require_connected_locked()
        last_err_str = "truncated packet"
        for attempt in range(retries + 1):
            self._reset_port_busy_locked(ph)
            try:
                data, comm, err = pkt.readTxRx(ph, int(servo_id), addr, length)
                if comm == COMM_SUCCESS and len(data) == length:
                    return data, int(err)
                last_err_str = pkt.getTxRxResult(comm) if comm != COMM_SUCCESS else f"short read ({len(data)}/{length} bytes)"
            except (IndexError, TypeError) as exc:
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if attempt < retries:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(0.015)
        raise StageConnectionError(f"ID {servo_id} read[{addr}..{addr + length - 1}]: {last_err_str}")

    def _write1_locked(self, servo_id: int, addr: int, val: int) -> None:
        ph, pkt = self._require_connected_locked()
        last_err_str = "truncated packet"
        for delay_s in (0.015, 0.035, 0.075, 0.0):
            self._reset_port_busy_locked(ph)
            try:
                comm, _err = pkt.write1ByteTxRx(ph, int(servo_id), addr, int(val) & 0xFF)
                if comm == COMM_SUCCESS:
                    return
                last_err_str = pkt.getTxRxResult(comm)
            except (IndexError, TypeError) as exc:
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if delay_s > 0.0:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(delay_s)
        raise StageConnectionError(f"ID {servo_id} write1@{addr}: {last_err_str}")

    def _write2_locked(self, servo_id: int, addr: int, val: int) -> None:
        ph, pkt = self._require_connected_locked()
        u16 = int(val) & 0xFFFF
        last_err_str = "truncated packet"
        for delay_s in (0.015, 0.035, 0.075, 0.0):
            self._reset_port_busy_locked(ph)
            try:
                comm, _err = pkt.write2ByteTxRx(ph, int(servo_id), addr, u16)
                if comm == COMM_SUCCESS:
                    return
                last_err_str = pkt.getTxRxResult(comm)
            except (IndexError, TypeError) as exc:
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if delay_s > 0.0:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(delay_s)
        raise StageConnectionError(f"ID {servo_id} write2@{addr}: {last_err_str}")

    def _write4_locked(self, servo_id: int, addr: int, val: int) -> None:
        ph, pkt = self._require_connected_locked()
        u32 = to_unsigned32(val)
        last_err_str = "truncated packet"
        for delay_s in (0.015, 0.035, 0.075, 0.0):
            self._reset_port_busy_locked(ph)
            try:
                comm, _err = pkt.write4ByteTxRx(ph, int(servo_id), addr, u32)
                if comm == COMM_SUCCESS:
                    return
                last_err_str = pkt.getTxRxResult(comm)
            except (IndexError, TypeError) as exc:
                last_err_str = f"corrupt/truncated status packet ({exc})"
            finally:
                self._reset_port_busy_locked(ph)
            if delay_s > 0.0:
                try:
                    ph.clearPort()
                except Exception:
                    pass
                time.sleep(delay_s)
        raise StageConnectionError(f"ID {servo_id} write4@{addr}: {last_err_str}")

    # ------------------------------------------------------------------
    # Port auto-detection & connection lifecycle
    # ------------------------------------------------------------------
    def auto_detect_port(self, exclude_port: Optional[str] = None) -> Optional[str]:
        ports = list_serial_ports()
        for p in ports:
            if exclude_port and p["device"].upper() == exclude_port.upper():
                continue
            if p.get("is_ftdi"):
                return p["device"]
        return None

    def connect(
        self,
        port: Optional[str] = None,
        baudrate: Optional[int] = None,
        exclude_port: Optional[str] = None,
    ) -> dict:
        with self._lock:
            target = port or self.auto_detect_port(exclude_port=exclude_port)
            if not target:
                self._last_error = "No FTDI U2D2 adapter detected."
                self._log("warn", self._last_error)
                self._notify()
                raise StageConnectionError(self._last_error)

            self._disconnect_locked(log_event=False)

            # Default to 1 Mbps; if caller didn't pin a lower baud, auto-discover & upgrade any 57600 factory servos
            chosen_baud = int(baudrate) if baudrate else DEFAULT_BAUD
            ph = self._port_handler_cls(target)
            if not ph.openPort():
                self._last_error = f"Could not open U2D2 port {target}."
                self._log("error", self._last_error)
                self._notify()
                raise StageConnectionError(self._last_error)

            if not ph.setBaudRate(chosen_baud):
                ph.closePort()
                self._last_error = f"Could not set baud {chosen_baud} on {target}."
                self._log("error", self._last_error)
                self._notify()
                raise StageConnectionError(self._last_error)

            # Give Windows FTDI (16 ms default LatencyTimer) + busy Python GIL generous RX headroom:
            # zero latency added when packets arrive normally, prevents false COMM_RX_TIMEOUT dropouts!
            if hasattr(ph, "setPacketTimeout") and hasattr(ph, "packet_timeout"):
                _orig_set_timeout = ph.setPacketTimeout

                def _padded_set_timeout(packet_length: int) -> None:
                    _orig_set_timeout(packet_length)
                    ph.packet_timeout = max(float(getattr(ph, "packet_timeout", 0.0)), SERIAL_RX_TIMEOUT_FLOOR_MS)

                ph.setPacketTimeout = _padded_set_timeout

            self._port_handler = ph
            self._packet_handler = self._packet_handler_cls(PROTOCOL_VERSION)
            if self._use_group_sync:
                self._sync_read = GroupSyncRead(ph, self._packet_handler, TELEMETRY_BLOCK_START, TELEMETRY_BLOCK_LEN)
                self._sync_write_goal = GroupSyncWrite(ph, self._packet_handler, ADDR_GOAL_POSITION, 4)
            else:
                self._sync_read = None
                self._sync_write_goal = None
            self._port = target
            self._baudrate = chosen_baud
            self._connected = True
            self._last_error = None

            online_axes = self._sync_all_axes_on_connect_locked()

            # Auto-upgrade any remaining factory-57600 servos straight to 1 Mbps + Return Delay 0
            if baudrate is None and chosen_baud == DEFAULT_BAUD and len(online_axes) < len(AXIS_ORDER):
                upgraded = self._auto_upgrade_factory_servos_locked()
                if upgraded:
                    online_axes = self._sync_all_axes_on_connect_locked()

            self._save_memory_locked(force=True)

            if online_axes:
                self._log(
                    "ok",
                    f"U2D2 connected on {target} ({chosen_baud} baud) — online: {', '.join(online_axes)}",
                )
            else:
                self._log(
                    "warn",
                    f"U2D2 opened on {target} ({chosen_baud} baud) — 0 mapped servos responded (check 12V power or use ID Setup)",
                )

            self._refresh_snapshots_locked()
            self._start_poller_locked()

        self._notify()
        return self.get_status()

    def _auto_upgrade_factory_servos_locked(self) -> list[int]:
        """Probe factory 57600 baud for any offline mapped servos and upgrade them to 1 Mbps + Return Delay 0."""
        ph, _pkt = self._require_connected_locked()
        missing_ids = [self._axes[n].servo_id for n in AXIS_ORDER if not self._axes[n].online]
        if not missing_ids:
            return []

        if not ph.setBaudRate(FACTORY_BAUD):
            return []
        self._baudrate = FACTORY_BAUD
        upgraded: list[int] = []
        try:
            for sid in missing_ids:
                if self._ping_locked(sid) is None:
                    continue
                try:
                    self._write1_locked(sid, ADDR_TORQUE_ENABLE, 0)
                    self._write1_locked(sid, ADDR_RETURN_DELAY, 0)
                    self._write1_locked(sid, ADDR_OPERATING_MODE, MODE_EXTENDED_POSITION)
                    self._write1_locked(sid, ADDR_BAUD_RATE, BAUD_CODE_MAP[DEFAULT_BAUD])
                    upgraded.append(sid)
                except Exception as exc:
                    self._log("warn", f"Could not auto-upgrade ID {sid} from 57600 -> 1M: {exc}")
            if upgraded:
                time.sleep(0.15)
                self._log(
                    "ok",
                    f"Auto-upgraded factory 57600 servos {upgraded} → 1,000,000 baud (Return Delay=0)",
                )
        finally:
            ph.setBaudRate(DEFAULT_BAUD)
            self._baudrate = DEFAULT_BAUD
        return upgraded

    def _sync_single_axis_locked(self, ax: AxisState) -> bool:
        model = self._ping_locked(ax.servo_id)
        if model is None:
            ax.online = False
            ax.moving = False
            ax.torque_enabled = False
            return False

        ax.online = True
        ax.comm_failures = 0
        ax.last_ok_mono = time.monotonic()
        ax.model_number = model
        ax.model_name = MODEL_NAMES.get(model, f"DXL-{model}")
        ax.last_error = None

        # Ensure Extended Position Control Mode (4) for multi-turn microscope knobs
        op_mode = self._read1_locked(ax.servo_id, ADDR_OPERATING_MODE)
        if op_mode != MODE_EXTENDED_POSITION:
            self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 0)
            self._write1_locked(ax.servo_id, ADDR_OPERATING_MODE, MODE_EXTENDED_POSITION)
            op_mode = MODE_EXTENDED_POSITION
            self._log("info", f"{ax.name} (ID {ax.servo_id}): switched to Extended Position Mode (4)")
        ax.operating_mode = op_mode

        # Apply smooth safe motion profile, stiction-busting RAM Position PID & torque/PWM cap
        self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, ax.profile_acceleration))
        self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, ax.profile_velocity))
        try:
            pwm_cap = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
            self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, pwm_cap)
            # Tune XL430 RAM PID (factory P=640, I=0, D=0 leaves ~1.2-1.8 deg XY stiction deadband!)
            if ax.name == "Z":
                self._write2_locked(ax.servo_id, ADDR_POSITION_P_GAIN, 1000)
                self._write2_locked(ax.servo_id, ADDR_POSITION_I_GAIN, 250)
                self._write2_locked(ax.servo_id, ADDR_POSITION_D_GAIN, 120)
            else:
                self._write2_locked(ax.servo_id, ADDR_POSITION_P_GAIN, 1800)
                self._write2_locked(ax.servo_id, ADDR_POSITION_I_GAIN, 800)
                self._write2_locked(ax.servo_id, ADDR_POSITION_D_GAIN, 250)
        except Exception:
            pass

        # Read live encoder & telemetry WITHOUT overwriting saved last_unwrapped_raw yet
        self._read_axis_telemetry_locked(ax, update_memory=False, read_status_block=True)
        self._reconcile_multiturn_locked(ax)
        return True

    def _sync_all_axes_on_connect_locked(self) -> list[str]:
        online_axes: list[str] = []
        for name in AXIS_ORDER:
            ax = self._axes[name]
            try:
                if self._sync_single_axis_locked(ax):
                    online_axes.append(f"{ax.name}:ID{ax.servo_id}")
            except Exception as exc:
                ax.online = False
                ax.last_error = str(exc)
        return online_axes

    def _reconcile_multiturn_locked(self, ax: AxisState) -> None:
        raw_now = ax.raw_position
        if ax.homed and ax.last_unwrapped_raw is not None:
            offset, residual = unwrap_multiturn_offset(raw_now, ax.last_unwrapped_raw)
            ax.session_raw_offset = offset
            ax.recovery_residual_deg = residual / ax.ticks_per_deg
            if offset == 0 and abs(residual) <= 40:
                ax.recovery_status = "homed"
            elif abs(residual) <= POWER_CYCLE_DRIFT_WARN_TICKS:
                ax.recovery_status = "restored"
                self._log(
                    "ok",
                    f"{ax.name} multi-turn memory restored ({ax.position_deg:+.1f}°, Δ{ax.recovery_residual_deg:+.1f}°)",
                )
            else:
                ax.recovery_status = "drift_warning"
                self._log(
                    "warn",
                    f"{ax.name} moved {ax.recovery_residual_deg:+.1f}° while off — verify zero before moving",
                )
        else:
            ax.session_raw_offset = 0
            ax.recovery_residual_deg = 0.0
            has_limits = ax.min_pos_ticks is not None or ax.max_pos_ticks is not None
            if not ax.homed and not has_limits:
                ax.zero_raw = raw_now
                ax.recovery_status = "unhomed"
            else:
                if has_limits and not ax.homed:
                    ax.homed = True
                ax.recovery_status = "homed"

        ax.last_unwrapped_raw = ax.unwrapped_raw
        self._dirty_memory = True

    def _apply_telemetry_bytes_locked(self, ax: AxisState, buf: list[int], update_memory: bool = True) -> None:
        ax.moving = bool(buf[0])
        raw_load = buf[4] | (buf[5] << 8)
        raw_vel = buf[6] | (buf[7] << 8) | (buf[8] << 16) | (buf[9] << 24)
        raw_pos = buf[10] | (buf[11] << 8) | (buf[12] << 16) | (buf[13] << 24)
        raw_volt = buf[22] | (buf[23] << 8)
        raw_temp = buf[24]

        ax.load_pct = to_signed16(raw_load) * 0.1
        ax.present_velocity = to_signed32(raw_vel)
        ax.raw_position = to_signed32(raw_pos)
        ax.voltage_v = raw_volt * 0.1
        ax.temp_c = raw_temp
        ax.comm_failures = 0
        ax.last_ok_mono = time.monotonic()
        ax.last_error = None

        if update_memory:
            unwrapped = ax.unwrapped_raw
            ax.last_unwrapped_raw = unwrapped
            if ax.last_saved_raw is None or abs(unwrapped - ax.last_saved_raw) >= 4:
                self._dirty_memory = True

    def _sync_read_online_axes_locked(self) -> set[str]:
        """Attempt a single GroupSyncRead across all online axes; returns names updated."""
        updated: set[str] = set()
        if not self._use_group_sync or self._sync_read is None:
            return updated
        online_axes = [self._axes[n] for n in AXIS_ORDER if self._axes[n].online]
        if len(online_axes) < 2:
            return updated
        sr = self._sync_read
        self._reset_port_busy_locked(self._port_handler)
        sr.clearParam()
        for ax in online_axes:
            sr.addParam(ax.servo_id)
        try:
            comm = sr.txRxPacket()
        except Exception:
            self._reset_port_busy_locked(self._port_handler)
            if self._port_handler is not None:
                try:
                    self._port_handler.clearPort()
                except Exception:
                    pass
            return updated
        finally:
            self._reset_port_busy_locked(self._port_handler)
        # Harvest any axes whose CRC-verified 25-byte response arrived even if a later ID timed out!
        for ax in online_axes:
            buf = sr.data_dict.get(ax.servo_id)
            if buf is not None and len(buf) >= TELEMETRY_BLOCK_LEN:
                self._apply_telemetry_bytes_locked(ax, buf[:TELEMETRY_BLOCK_LEN], update_memory=True)
                updated.add(ax.name)
        return updated

    def _read_axis_telemetry_locked(
        self,
        ax: AxisState,
        update_memory: bool = True,
        read_status_block: bool = False,
        retries: int = 1,
    ) -> None:
        # 1 contiguous 25-byte read covers Moving (122), Load (126), Position (132), Voltage (144), Temp (146)
        buf, pkt_err = self._read_block_locked(ax.servo_id, TELEMETRY_BLOCK_START, TELEMETRY_BLOCK_LEN, retries=retries)
        self._apply_telemetry_bytes_locked(ax, buf, update_memory=update_memory)

        # Protocol 2.0 sets bit 7 (0x80 Alert) in every status packet if Hardware Error != 0
        alert_bit = bool(pkt_err & 0x80)
        if read_status_block or alert_bit or ax.hw_error != 0:
            sbuf, _serr = self._read_block_locked(ax.servo_id, STATUS_BLOCK_START, STATUS_BLOCK_LEN, retries=retries)
            ax.torque_enabled = bool(sbuf[0])
            ax.hw_error = int(sbuf[6])

    def _disconnect_locked(self, log_event: bool = True) -> None:
        self._stop_poll.set()
        worker = self._poll_thread
        self._poll_thread = None
        if worker is not None and worker is not threading.current_thread():
            self._lock.release()
            try:
                worker.join(timeout=1.5)
            finally:
                self._lock.acquire()

        if self._connected:
            # Capture final live encoder positions before persisting multi-turn memory
            for ax in self._axes.values():
                if ax.online:
                    try:
                        self._read_axis_telemetry_locked(ax)
                    except Exception:
                        pass
            self._save_memory_locked(force=True)

        port = self._port
        if self._port_handler is not None:
            try:
                self._port_handler.closePort()
            except Exception:
                pass
            self._port_handler = None
        self._packet_handler = None
        self._sync_read = None
        self._sync_write_goal = None
        self._hold_jogs.clear()
        self._connected = False
        for ax in self._axes.values():
            ax.online = False
            ax.moving = False
            ax.torque_enabled = False
        if log_event and port:
            self._log("info", f"Disconnected U2D2 ({port})")
        else:
            self._refresh_snapshots_locked()

    def disconnect(self) -> dict:
        with self._lock:
            self._disconnect_locked(log_event=True)
        self._notify()
        return self.get_status()

    def shutdown(self) -> None:
        try:
            with self._lock:
                self._save_memory_locked(force=True)
                self._disconnect_locked(log_event=False)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Background telemetry poller
    # ------------------------------------------------------------------
    def _start_poller_locked(self) -> None:
        self._stop_poll.clear()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            return
        t = threading.Thread(target=self._poll_loop, name="dxl-stage-poller", daemon=True)
        self._poll_thread = t
        t.start()

    def _poll_loop(self) -> None:
        poll_tick = 0
        last_reping_mono = time.monotonic()

        while not self._stop_poll.is_set():
            any_moving = False
            changed = False
            poll_tick += 1
            read_status = (poll_tick % 8) == 0
            now = time.monotonic()
            try_reping = (now - last_reping_mono) >= OFFLINE_REPING_INTERVAL_S
            if try_reping:
                last_reping_mono = now

            with self._lock:
                if not self._connected:
                    break
                prev_snap = {
                    n: (self._axes[n].raw_position, self._axes[n].moving, self._axes[n].torque_enabled, self._axes[n].hw_error)
                    for n in AXIS_ORDER
                }
                sync_updated = set() if read_status else self._sync_read_online_axes_locked()
                for name in AXIS_ORDER:
                    ax = self._axes[name]
                    if not ax.online:
                        if try_reping:
                            try:
                                if self._sync_single_axis_locked(ax):
                                    changed = True
                                    self._log("ok", f"{ax.name} (ID {ax.servo_id}) reconnected")
                            except Exception:
                                pass
                        continue
                    prev_pos, prev_mov, prev_trq, prev_err = prev_snap[name]
                    try:
                        if name not in sync_updated:
                            # Use retries=0 inside background poller so a single transient EMI glitch
                            # on Z startup NEVER holds self._lock for 1.4s blocking the 30 FPS vision loop!
                            self._read_axis_telemetry_locked(ax, read_status_block=read_status, retries=0)
                        if ax.moving:
                            any_moving = True
                        if (
                            ax.raw_position != prev_pos
                            or ax.moving != prev_mov
                            or ax.torque_enabled != prev_trq
                            or ax.hw_error != prev_err
                        ):
                            changed = True
                    except StageConnectionError as exc:
                        ax.comm_failures += 1
                        if ax.comm_failures in (3, 7, 11) and self._port_handler is not None:
                            try:
                                self._port_handler.clearPort()
                            except Exception:
                                pass
                        silence_s = time.monotonic() - ax.last_ok_mono if ax.last_ok_mono > 0.0 else OFFLINE_SILENCE_S
                        if ax.comm_failures >= MAX_CONSECUTIVE_FAILURES and silence_s >= OFFLINE_SILENCE_S:
                            ax.online = False
                            ax.moving = False
                            ax.last_error = str(exc)
                            changed = True
                            self._log("error", f"{ax.name} (ID {ax.servo_id}) lost communication")

                self._refresh_snapshots_locked()
                if self._dirty_memory and not any_moving:
                    self._save_memory_locked(force=False)

                # Drive any active hold-to-jog axes at 25 Hz (auto-halts on 0.45s deadman expiry)
                hold_active = self._step_hold_jogs_locked(time.monotonic())
                if hold_active:
                    any_moving = True

                # Real-time Crash Guard: monitor load + stalled velocity on moving/held axes
                if self._crash_guard_enabled and self._seeking_axis is None:
                    if self._check_crash_guard_locked():
                        changed = True

            if changed:
                self._notify()
            self._stop_poll.wait(0.032 if (hold_active or any_moving) else 0.12)

    # ------------------------------------------------------------------
    # Motion, Torque & Emergency Stop
    # ------------------------------------------------------------------
    def _require_axis_online_locked(self, axis_name: str) -> AxisState:
        self._require_connected_locked()
        ax = self._get_axis_locked(axis_name)
        if not ax.online:
            raise StageConnectionError(f"Axis {ax.name} (ID {ax.servo_id}) is offline.")
        if ax.hw_error != 0:
            errs = ", ".join(decode_hw_errors(ax.hw_error)) or hex(ax.hw_error)
            raise StageConnectionError(f"Axis {ax.name} hardware error ({errs}) — click Reboot to clear.")
        return ax

    def set_torque(self, axis_name: Optional[str], enable: bool) -> dict:
        with self._lock:
            self._require_connected_locked()
            targets = [self._require_axis_online_locked(axis_name)] if axis_name else [
                ax for ax in self._axes.values() if ax.online
            ]
            if not targets:
                raise StageConnectionError("No online servos available.")
            for ax in targets:
                if enable:
                    # Sync Goal = Present first to guarantee zero jump on torque enable
                    cur_raw = to_signed32(self._read4_locked(ax.servo_id, ADDR_PRESENT_POSITION))
                    ax.raw_position = cur_raw
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, cur_raw)
                self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 1 if enable else 0)
                ax.torque_enabled = enable
                if not enable:
                    ax.moving = False
            label = axis_name.upper() if axis_name else "ALL"
            self._log("info", f"Torque {'ON' if enable else 'OFF (freewheel)'} → {label}")
            self._save_memory_locked(force=True)
        self._notify()
        return self.get_status()

    def _effective_limits_locked(
        self,
        ax: AxisState,
        enforce_z_channel: bool = False,
    ) -> tuple[Optional[int], Optional[int], str, str]:
        """Intersect global machine soft limits with the active objective's 3D safety envelope.

        Returns (min_ticks, max_ticks, min_reason, max_reason).
        - For X/Y: intersects global min/max with active objective's funnel clearance xy_bounds_deg.
        - For Z: enforces active objective's z_ceiling_deg crash guard (respecting z_up_sign) on ALL moves,
          and optionally clamps to [z_floor_deg, z_ceiling_deg] during autonomous Z focus chasing.
        """
        eff_min = ax.min_pos_ticks
        eff_max = ax.max_pos_ticks
        min_reason = "soft min"
        max_reason = "soft max"

        obj_key = self._calibration["active_objective"]
        obj = self._calibration["objectives"][obj_key]
        z_up_sign = int(self._calibration.get("z_up_sign", 1))

        if ax.name in ("X", "Y"):
            xyb = obj.get("xy_bounds_deg") or {}
            k_min = "x_min" if ax.name == "X" else "y_min"
            k_max = "x_max" if ax.name == "X" else "y_max"
            if xyb.get(k_min) is not None:
                o_min = ax.deg_to_logical_ticks(float(xyb[k_min]))
                if eff_min is None or o_min > eff_min:
                    eff_min = o_min
                    min_reason = f"{obj_key} funnel min"
            if xyb.get(k_max) is not None:
                o_max = ax.deg_to_logical_ticks(float(xyb[k_max]))
                if eff_max is None or o_max < eff_max:
                    eff_max = o_max
                    max_reason = f"{obj_key} funnel max"
        elif ax.name == "Z":
            z_ceil = obj.get("z_ceiling_deg")
            z_floor = obj.get("z_floor_deg")
            # Z-DOWN (away from objective) is a soft search-range bound only — never hard-block manual
            # lowering so the user can always drop the stage freely to rotate objectives!
            # Z-UP (toward objective) ALWAYS remains a hard crash stop.
            if not enforce_z_channel:
                if z_up_sign >= 0:
                    eff_min = None
                else:
                    eff_max = None
            if self._z_crash_ceiling_deg is not None:
                cg_ticks = ax.deg_to_logical_ticks(float(self._z_crash_ceiling_deg))
                if z_up_sign >= 0:
                    if eff_max is None or cg_ticks < eff_max:
                        eff_max = cg_ticks
                        max_reason = "Z Crash Guard ceiling"
                else:
                    if eff_min is None or cg_ticks > eff_min:
                        eff_min = cg_ticks
                        min_reason = "Z Crash Guard ceiling"
            if z_ceil is not None:
                ceil_ticks = ax.deg_to_logical_ticks(float(z_ceil))
                if z_up_sign >= 0:
                    # +Z moves stage UP toward objective -> z_ceiling is an UPPER hard crash stop
                    if eff_max is None or ceil_ticks < eff_max:
                        eff_max = ceil_ticks
                        max_reason = f"{obj_key} coverslip crash ceiling"
                else:
                    # -Z moves stage UP toward objective -> z_ceiling is a LOWER hard crash stop
                    if eff_min is None or ceil_ticks > eff_min:
                        eff_min = ceil_ticks
                        min_reason = f"{obj_key} coverslip crash ceiling"
            if enforce_z_channel and z_floor is not None:
                floor_ticks = ax.deg_to_logical_ticks(float(z_floor))
                if z_up_sign >= 0:
                    if eff_min is None or floor_ticks > eff_min:
                        eff_min = floor_ticks
                        min_reason = f"{obj_key} channel floor"
                else:
                    if eff_max is None or floor_ticks < eff_max:
                        eff_max = floor_ticks
                        max_reason = f"{obj_key} channel floor"

        return eff_min, eff_max, min_reason, max_reason

    def _command_logical_ticks_locked(
        self,
        ax: AxisState,
        target_logical: int,
        clamp_limits: bool,
        enforce_objective_limits: bool = True,
        bypass_soft_limits: bool = False,
        fast_vel: Optional[int] = None,
        fast_acc: Optional[int] = None,
        fast_pwm: Optional[int] = None,
        fire_and_forget: bool = False,
    ) -> int:
        if bypass_soft_limits:
            eff_min, eff_max, min_reason, max_reason = None, None, "soft min", "soft max"
        elif enforce_objective_limits:
            eff_min, eff_max, min_reason, max_reason = self._effective_limits_locked(ax, enforce_z_channel=False)
        else:
            eff_min, eff_max, min_reason, max_reason = ax.min_pos_ticks, ax.max_pos_ticks, "soft min", "soft max"

        if eff_min is not None and target_logical < eff_min:
            if clamp_limits or (eff_min - target_logical) <= 2:
                target_logical = eff_min
            else:
                raise StageLimitError(
                    f"Blocked: {ax.name} target {ax.logical_ticks_to_deg(target_logical)}° violates {min_reason} ({ax.logical_ticks_to_deg(eff_min)}°)."
                )
        if eff_max is not None and target_logical > eff_max:
            if clamp_limits or (target_logical - eff_max) <= 2:
                target_logical = eff_max
            else:
                raise StageLimitError(
                    f"Blocked: {ax.name} target {ax.logical_ticks_to_deg(target_logical)}° violates {max_reason} ({ax.logical_ticks_to_deg(eff_max)}°)."
                )

        raw_goal = ax.logical_to_raw_goal(target_logical)
        # Optional software backlash take-up on direction reversal
        delta = target_logical - ax.logical_ticks
        if abs(delta) >= 2:
            new_dir = 1 if delta > 0 else -1
            if ax.backlash_ticks > 0 and ax.last_move_dir != 0 and new_dir != ax.last_move_dir:
                raw_goal += ax.dir_sign * new_dir * ax.backlash_ticks
            ax.last_move_dir = new_dir

        if raw_goal < EXTENDED_POS_MIN or raw_goal > EXTENDED_POS_MAX:
            raise StageLimitError(
                f"{ax.name} raw target {raw_goal} exceeds XL430 extended range (±256 rev)."
            )

        if not ax.torque_enabled:
            cur_raw = to_signed32(self._read4_locked(ax.servo_id, ADDR_PRESENT_POSITION))
            ax.raw_position = cur_raw
            self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, cur_raw)
            self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 1)
            ax.torque_enabled = True

        if fast_vel is not None or fast_acc is not None or fast_pwm is not None:
            if fast_pwm is not None:
                self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, max(120, min(885, int(fast_pwm))))
            if fast_acc is not None:
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, int(fast_acc)))
            if fast_vel is not None:
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, int(fast_vel)))
            ax._fast_slew_active = True
        elif getattr(ax, "_fast_slew_active", False):
            pwm_cap = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
            self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, pwm_cap)
            self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, ax.profile_acceleration))
            self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, ax.profile_velocity))
            ax._fast_slew_active = False

        if fire_and_forget and self._use_group_sync and self._sync_write_goal is not None:
            self._reset_port_busy_locked(self._port_handler)
            sw = self._sync_write_goal
            sw.clearParam()
            u32 = to_unsigned32(raw_goal)
            sw.addParam(ax.servo_id, [u32 & 0xFF, (u32 >> 8) & 0xFF, (u32 >> 16) & 0xFF, (u32 >> 24) & 0xFF])
            try:
                sw_comm = sw.txPacket()
            except Exception:
                sw_comm = -1
            finally:
                self._reset_port_busy_locked(self._port_handler)
            if sw_comm != COMM_SUCCESS:
                self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, raw_goal)
        else:
            self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, raw_goal)
        ax.goal_logical_ticks = target_logical
        ax.moving = True
        ax.crash_guard_tripped = False
        return target_logical

    def move_abs(self, axis_name: str, target_deg: float) -> dict:
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            target_logical = ax.deg_to_logical_ticks(target_deg)
            applied = self._command_logical_ticks_locked(ax, target_logical, clamp_limits=False)
            self._log("ok", f"{ax.name} → {ax.logical_ticks_to_deg(applied):+.2f}°")
        self._notify()
        return self.get_status()

    def start_synchronized_glide(
        self,
        targets_deg: dict[str, float],
        velocities: dict[str, int],
        accel: int = 12,
        z_goal_pwm: Optional[int] = None,
    ) -> dict[str, float]:
        """Start a smooth, straight-line multi-axis continuous glide with custom per-axis profile velocities."""
        applied_deg: dict[str, float] = {}
        with self._lock:
            for name, target_deg in targets_deg.items():
                ax = self._require_axis_online_locked(name)
                if getattr(ax, "_fast_slew_active", False):
                    orig_pwm = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
                    self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, orig_pwm)
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, int(ax.profile_acceleration)))
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, int(ax.profile_velocity)))
                    ax._fast_slew_active = False
                vel = max(1, min(300, int(velocities.get(name, ax.profile_velocity))))
                acc = max(1, min(80, int(accel)))
                if ax.name == "Z":
                    cap_hi = self._z_pwm_cap
                    pwm_val = cap_hi if z_goal_pwm is None else min(cap_hi, int(z_goal_pwm))
                    self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, max(120, pwm_val))
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, acc)
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, vel)
                target_logical = ax.deg_to_logical_ticks(float(target_deg))
                applied = self._command_logical_ticks_locked(ax, target_logical, clamp_limits=True)
                applied_deg[ax.name] = round(applied / ax.ticks_per_deg, 3)
        return applied_deg

    def restore_axis_profiles(self, axes: tuple[str, ...] = ("X", "Y")) -> None:
        """Restore saved profile_velocity, profile_acceleration, and Z Goal PWM cap after a temporary continuous glide."""
        with self._lock:
            if not self._connected:
                return
            for name in axes:
                ax = self._axes.get(name)
                if ax is None or not ax.online:
                    continue
                try:
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, int(ax.profile_velocity)))
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, int(ax.profile_acceleration)))
                    if ax.name == "Z":
                        self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, self._z_pwm_cap)
                except Exception:
                    pass

    def set_pursuit_profiles(self, enabled: bool, vel_xy: int = 13, acc_xy: int = 16) -> None:
        """Set smooth blur-free X & Y pursuit slew profiles (~18 deg/s = ~130 px/frame max, 7-10x faster than
        even a 350 um/s rocket ciliate without smearing camera frames!), restoring saved user profiles on exit."""
        if not enabled:
            self.restore_axis_profiles(("X", "Y"))
            return
        with self._lock:
            if not self._connected:
                return
            for name in ("X", "Y"):
                ax = self._axes.get(name)
                if ax is None or not ax.online:
                    continue
                try:
                    eff_v = max(6, int(vel_xy))
                    eff_a = max(8, int(acc_xy))
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, eff_a)
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, eff_v)
                except Exception:
                    pass

    def jog(self, axis_name: str, delta_deg: float) -> dict:
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            # Base jog off current goal while moving so rapid clicks accumulate smoothly
            base_ticks = ax.goal_logical_ticks if (ax.moving and ax.goal_logical_ticks is not None) else ax.logical_ticks
            requested = base_ticks + ax.deg_to_logical_ticks(delta_deg)
            applied = self._command_logical_ticks_locked(ax, requested, clamp_limits=True)
            clamped_note = " (clamped at limit)" if applied != requested else ""
            self._log("info", f"{ax.name} jog {delta_deg:+.2f}° → {ax.logical_ticks_to_deg(applied):+.2f}°{clamped_note}")
        self._notify()
        return self.get_status()

    def go_home(self, axis_name: Optional[str] = None) -> dict:
        with self._lock:
            self._require_connected_locked()
            targets = [self._require_axis_online_locked(axis_name)] if axis_name else [
                ax for ax in self._axes.values() if ax.online
            ]
            if not targets:
                raise StageConnectionError("No online servos to move to zero.")
            for ax in targets:
                self._command_logical_ticks_locked(ax, 0, clamp_limits=False)
            label = axis_name.upper() if axis_name else "ALL"
            self._log("ok", f"Go Home (0.0°) → {label}")
        self._notify()
        return self.get_status()

    def _hold_jog_params(self, axis_name: str, speed: str) -> tuple[float, int, int]:
        group = "Z" if axis_name == "Z" else "XY"
        deg_s, pvel, pacc = HOLD_JOG_PRESETS[group].get(speed, HOLD_JOG_PRESETS[group]["normal"])
        obj_name = self._calibration.get("active_objective", "10x")
        scale = float(OBJECTIVE_JOG_SCALE.get(obj_name, OBJECTIVE_JOG_SCALE["10x"]).get(group, 1.0))
        scaled_deg_s = deg_s * scale
        min_vel = 2 if group == "XY" else 4  # Keep XY >= 2 so rack-and-pinion breakaway stiction is always overcome
        max_vel = 40 if group == "XY" else 240
        scaled_pvel = max(min_vel, min(max_vel, int(round(pvel * scale))))
        scaled_pacc = max(5, min(90, int(round(pacc * max(0.6, min(1.5, scale))))))
        return scaled_deg_s, scaled_pvel, scaled_pacc

    def _halt_axis_locked(self, ax: AxisState) -> None:
        """Stop crisply with zero pullback/reversal: briefly cut H-bridge drive to reset XL430
        trajectory velocity & PID integral windup, let gearbox friction halt the shaft, then
        latch Goal = fresh Present Position and re-enable torque."""
        if not ax.online:
            return
        disabled_torque_for_brake = False
        try:
            self._read_axis_telemetry_locked(ax)
            if ax.torque_enabled:
                was_moving = bool(ax.moving or abs(ax.present_velocity) > 2)
                if was_moving:
                    # Cutting Torque Enable briefly (~30-80 ms) immediately kills forward drive AND
                    # resets the XL430 internal trajectory velocity + PID integrator (I=250/800) to
                    # zero — making reverse pullback physically impossible! Gearbox friction halts
                    # the shaft cleanly in ~20-35 ms with zero backdriving on microscope stages.
                    self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 0)
                    ax.torque_enabled = False
                    disabled_torque_for_brake = True
                    for _ in range(4):
                        time.sleep(0.025)
                        self._read_axis_telemetry_locked(ax)
                        if abs(ax.present_velocity) <= 2:
                            break
                    # Final crisp position sample after motion has come to a complete rest
                    self._read_axis_telemetry_locked(ax)

                stop_logical = ax.logical_ticks
                eff_min, eff_max, _rmin, _rmax = self._effective_limits_locked(ax, enforce_z_channel=False)
                if eff_min is not None:
                    stop_logical = max(eff_min, stop_logical)
                if eff_max is not None:
                    stop_logical = min(eff_max, stop_logical)
                stop_raw = max(EXTENDED_POS_MIN, min(EXTENDED_POS_MAX, ax.logical_to_raw_goal(stop_logical)))

                # Restore normal motion profile and lock Goal == Present BEFORE re-enabling torque
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, ax.profile_acceleration))
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, ax.profile_velocity))
                self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, stop_raw)
                if disabled_torque_for_brake:
                    self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 1)
                    ax.torque_enabled = True
                    disabled_torque_for_brake = False
                ax.goal_logical_ticks = stop_logical
            else:
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, ax.profile_acceleration))
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, ax.profile_velocity))

            if getattr(ax, "_fast_slew_active", False):
                pwm_cap = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
                self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, pwm_cap)
                ax._fast_slew_active = False
            ax.moving = False
            ax.present_velocity = 0
            ax.last_unwrapped_raw = ax.unwrapped_raw
            self._dirty_memory = True
            self._refresh_snapshots_locked()
        except Exception as exc:
            ax.last_error = str(exc)
            if disabled_torque_for_brake and not ax.torque_enabled:
                try:
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, ax.raw_position)
                    self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 1)
                    ax.torque_enabled = True
                except Exception:
                    pass

    def _hold_jog_runway_deg(self, axis_name: str, speed: str, direction: int) -> float:
        """Long continuous runway (>=1.6s ahead) so XL430 never hits a trapezoidal ramp-down knee mid-hold."""
        rate_deg_s, _pvel, _pacc = self._hold_jog_params(axis_name, speed)
        min_runway = 30.0 if axis_name == "Z" else 15.0
        return float(direction) * max(rate_deg_s * 1.6, min_runway)

    def _step_hold_jogs_locked(self, now_mono: float) -> bool:
        if not self._hold_jogs or not self._connected:
            return False
        expired: list[str] = []
        active_any = False
        for name, spec in list(self._hold_jogs.items()):
            ax = self._axes[name]
            if not ax.online or ax.hw_error != 0 or now_mono >= spec["expires_mono"]:
                expired.append(name)
                continue
            if ax.comm_failures > 0:
                active_any = True
                continue
            lead_deg = self._hold_jog_runway_deg(name, spec["speed"], int(spec["dir"]))
            lead_ticks = ax.deg_to_logical_ticks(lead_deg)
            # Only extend Goal Position when remaining runway drops below 55% (~0.9s left) —
            # prevents 30 Hz Goal-Position re-triggers so XL430 glides silkily at constant velocity!
            if ax.goal_logical_ticks is not None:
                rem_ticks = (ax.goal_logical_ticks - ax.logical_ticks) * int(spec["dir"])
                if rem_ticks >= int(abs(lead_ticks) * 0.55):
                    active_any = True
                    continue
            target_logical = ax.logical_ticks + lead_ticks
            if ax.goal_logical_ticks is not None:
                if spec["dir"] > 0:
                    target_logical = max(target_logical, ax.goal_logical_ticks)
                else:
                    target_logical = min(target_logical, ax.goal_logical_ticks)
            try:
                self._command_logical_ticks_locked(ax, target_logical, clamp_limits=True, fire_and_forget=True)
                active_any = True
            except Exception:
                expired.append(name)
        for name in expired:
            self._hold_jogs.pop(name, None)
            self._halt_axis_locked(self._axes[name])
            self._save_memory_locked(force=True)
        return active_any

    def hold_jog(
        self,
        axis_name: str,
        direction: int,
        speed: str = "normal",
        ttl_s: float = 0.85,
    ) -> dict:
        """Start or refresh a deadman-protected continuous hold-to-jog on an axis."""
        if direction not in (-1, 1):
            raise StageConfigError("Hold-jog direction must be -1 or +1.")
        if speed not in ("fine", "normal", "fast"):
            speed = "normal"

        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            _rate_deg_s, pvel, pacc = self._hold_jog_params(ax.name, speed)
            prev = self._hold_jogs.get(ax.name)
            same_dir = prev is not None and int(prev["dir"]) == int(direction)
            speed_changed = prev is None or prev["speed"] != speed
            if speed_changed:
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, pacc)
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, pvel)
            self._hold_jogs[ax.name] = {
                "dir": int(direction),
                "speed": speed,
                "expires_mono": time.monotonic() + max(0.25, min(2.0, float(ttl_s))),
            }
            # Refresh runway ONLY on initial start, direction/speed change, or when remaining runway < 55%.
            # Keeping a long continuous runway prevents trapezoidal deceleration stepping on Z fine!
            lead_deg = self._hold_jog_runway_deg(ax.name, speed, int(direction))
            lead_ticks = ax.deg_to_logical_ticks(lead_deg)
            need_extend = (not same_dir) or speed_changed or (ax.goal_logical_ticks is None)
            if not need_extend and ax.goal_logical_ticks is not None:
                rem_ticks = (ax.goal_logical_ticks - ax.logical_ticks) * int(direction)
                need_extend = rem_ticks < int(abs(lead_ticks) * 0.55)
            if need_extend:
                target_logical = ax.logical_ticks + lead_ticks
                if same_dir and ax.goal_logical_ticks is not None:
                    if direction > 0:
                        target_logical = max(target_logical, ax.goal_logical_ticks)
                    else:
                        target_logical = min(target_logical, ax.goal_logical_ticks)
                self._command_logical_ticks_locked(
                    ax, target_logical, clamp_limits=True, fire_and_forget=(same_dir and not speed_changed)
                )
            self._refresh_snapshots_locked()
        return self.get_status()

    def stop_hold_jog(self, axis_name: Optional[str] = None) -> dict:
        """Immediately halt continuous hold-to-jog at present encoder position (zero coast)."""
        with self._lock:
            if not self._connected:
                self._hold_jogs.clear()
                return self.get_status()
            names = [self._get_axis_locked(axis_name).name] if axis_name else list(self._hold_jogs.keys())
            for name in names:
                self._hold_jogs.pop(name, None)
                self._halt_axis_locked(self._axes[name])
            if names:
                self._save_memory_locked(force=True)
        self._notify()
        return self.get_status()

    def _check_crash_guard_locked(self) -> bool:
        """Trip immediately if an energized moving/stalled axis hits a mechanical hard stop."""
        tripped_any = False
        for name in AXIS_ORDER:
            ax = self._axes[name]
            if not ax.online or not ax.torque_enabled or ax.hw_error != 0:
                ax.stall_ticks = 0
                continue
            following_err = (
                abs(ax.goal_logical_ticks - ax.logical_ticks)
                if ax.goal_logical_ticks is not None
                else 0
            )
            load_limit = self._z_crash_load_pct if name == "Z" else self._crash_load_pct
            under_cmd = ax.moving or (name in self._hold_jogs) or following_err > 25
            high_load = abs(ax.load_pct) >= load_limit
            stalled = abs(ax.present_velocity) <= 2
            extreme_spike = abs(ax.load_pct) >= min(85.0, load_limit + 16.0)

            if under_cmd and ((high_load and stalled) or extreme_spike):
                ax.stall_ticks += 1
            else:
                ax.stall_ticks = 0

            if ax.stall_ticks >= 2 or extreme_spike:
                ax.stall_ticks = 0
                ax.crash_guard_tripped = True
                # Determine push direction so we back off cleanly away from the stop
                hold_spec = self._hold_jogs.pop(name, None)
                if hold_spec is not None:
                    push_dir = int(hold_spec["dir"])
                elif ax.goal_logical_ticks is not None and ax.goal_logical_ticks != ax.logical_ticks:
                    push_dir = 1 if ax.goal_logical_ticks > ax.logical_ticks else -1
                elif ax.load_pct != 0.0:
                    push_dir = 1 if (ax.load_pct * ax.dir_sign) > 0 else -1
                else:
                    push_dir = ax.last_move_dir or 1

                backoff_deg = CRASH_BACKOFF_DEG["Z" if name == "Z" else "XY"]
                try:
                    cur_raw = to_signed32(self._read4_locked(ax.servo_id, ADDR_PRESENT_POSITION))
                    ax.raw_position = cur_raw
                    backoff_logical = ax.logical_ticks - push_dir * ax.deg_to_logical_ticks(backoff_deg)
                    backoff_raw = ax.logical_to_raw_goal(backoff_logical)
                    backoff_raw = max(EXTENDED_POS_MIN, min(EXTENDED_POS_MAX, backoff_raw))
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, ax.profile_velocity))
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, backoff_raw)
                    ax.goal_logical_ticks = backoff_logical
                    ax.moving = False
                except Exception as exc:
                    ax.last_error = str(exc)

                self._log(
                    "warn",
                    f"CRASH GUARD: {name} hit stop (load {abs(ax.load_pct):.0f}%) — halted & backed off {backoff_deg:.0f}°",
                )
                if name == "Z":
                    z_up = int(self._calibration.get("z_up_sign", 1))
                    if (push_dir > 0 and z_up >= 0) or (push_dir < 0 and z_up < 0):
                        safe_ceil = round(ax.position_deg - (15.0 if z_up >= 0 else -15.0), 2)
                        self._z_crash_ceiling_deg = safe_ceil
                        self._log("warn", f"Z Crash Guard physical safety ceiling latched at {safe_ceil:+.1f}°")
                self._save_memory_locked(force=True)
                tripped_any = True
        return tripped_any

    def set_crash_guard(
        self,
        enabled: Optional[bool] = None,
        load_threshold_pct: Optional[float] = None,
        pwm_cap: Optional[int] = None,
    ) -> dict:
        with self._lock:
            if enabled is not None:
                self._crash_guard_enabled = bool(enabled)
            if load_threshold_pct is not None:
                self._crash_load_pct = max(15.0, min(85.0, float(load_threshold_pct)))
            if pwm_cap is not None:
                self._normal_pwm_cap = max(180, min(885, int(pwm_cap)))
                if self._connected:
                    for ax in self._axes.values():
                        if ax.online:
                            try:
                                cap = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
                                self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, cap)
                            except Exception:
                                pass
            self._log(
                "info",
                f"Crash Guard: {'ON' if self._crash_guard_enabled else 'OFF'} (XY≥{self._crash_load_pct:.0f}%/PWM {self._normal_pwm_cap} | Z≥{self._z_crash_load_pct:.0f}%/PWM {self._z_pwm_cap})",
            )
        self._notify()
        return self.get_status()

    def seek_stop(
        self,
        axis_name: str,
        direction: int,
        auto_set_limit: bool = True,
        timeout_s: float = 25.0,
    ) -> dict:
        """Gently creep an axis at low torque (Goal PWM=280) until kissing its physical end-stop,
        back off cleanly to relieve preload, and optionally memorize it as Soft MIN or Soft MAX.

        Safety interlock: Refuses upward Z stall-seeking toward the objective/Willow Glass coverslip!
        """
        if direction not in (-1, 1):
            raise StageConfigError("Seek direction must be -1 or +1.")

        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            if self._seeking_axis is not None:
                raise StageConfigError(f"Already seeking stop on {self._seeking_axis}.")
            if ax.name == "Z":
                z_up_sign = int(self._calibration.get("z_up_sign", 1))
                if direction == z_up_sign:
                    raise StageLimitError(
                        "Safety block: stall-seeking Z UP toward the objective/Willow Glass coverslip is disabled. "
                        "Focus manually and click Z Ceil instead."
                    )
            self._hold_jogs.clear()
            self._seeking_axis = ax.name
            self._cancel_seek.clear()
            orig_vel = max(1, ax.profile_velocity)
            group = "Z" if ax.name == "Z" else "XY"
            orig_pwm = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
            seek_pwm = SEEK_PWM_CAP[group]
            seek_load = SEEK_STALL_LOAD_PCT[group]
            rate_deg_s = SEEK_RATE_DEG_S[group]
            backoff_deg = CRASH_BACKOFF_DEG[group]

            # Configure gentle low-torque creep
            self._read_axis_telemetry_locked(ax)
            cur_raw = ax.raw_position
            self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, cur_raw)
            self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, seek_pwm)
            self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, SEEK_PROFILE_VEL)
            if not ax.torque_enabled:
                self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 1)
                ax.torque_enabled = True
            self._log(
                "info",
                f"Seeking {ax.name} {'MAX (+)' if direction > 0 else 'MIN (−)'} stop gently (PWM={seek_pwm}, load≥{seek_load:.0f}%)…",
            )
        self._notify()

        hit_stop = False
        cancelled = False
        stall_hits = 0
        deadline = time.monotonic() + max(3.0, min(60.0, float(timeout_s)))

        try:
            while time.monotonic() < deadline:
                if self._cancel_seek.is_set():
                    cancelled = True
                    break
                with self._lock:
                    if not self._connected or not ax.online:
                        raise StageConnectionError(f"{ax.name} went offline during limit seek.")
                    self._read_axis_telemetry_locked(ax)
                    if ax.hw_error != 0:
                        raise StageConnectionError(f"{ax.name} hardware fault during seek.")

                    # Detect gentle end-stop contact (load >= threshold while shaft velocity stalls)
                    if abs(ax.load_pct) >= seek_load and abs(ax.present_velocity) <= 2:
                        stall_hits += 1
                    else:
                        stall_hits = 0

                    if stall_hits >= 3:
                        hit_stop = True
                        break

                    # Creep lead target forward without enforcing the old limit being rediscovered
                    lead_ticks = ax.logical_ticks + ax.deg_to_logical_ticks(direction * rate_deg_s * 0.25)
                    raw_goal = max(EXTENDED_POS_MIN, min(EXTENDED_POS_MAX, ax.logical_to_raw_goal(lead_ticks)))
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, raw_goal)
                    ax.goal_logical_ticks = lead_ticks
                    ax.moving = True
                time.sleep(0.05)

            with self._lock:
                # Immediately stop and back off cleanly if end-stop was touched
                self._read_axis_telemetry_locked(ax)
                if hit_stop:
                    safe_logical = ax.logical_ticks - direction * ax.deg_to_logical_ticks(backoff_deg)
                    safe_raw = max(EXTENDED_POS_MIN, min(EXTENDED_POS_MAX, ax.logical_to_raw_goal(safe_logical)))
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, safe_raw)
                    ax.goal_logical_ticks = safe_logical
                    time.sleep(0.25)
                    self._read_axis_telemetry_locked(ax)
                    if auto_set_limit:
                        ax.homed = True
                        ax.recovery_status = "homed"
                        if direction < 0:
                            ax.min_pos_ticks = safe_logical
                            if ax.max_pos_ticks is not None and ax.max_pos_ticks < safe_logical:
                                ax.max_pos_ticks = None
                            lim_label = f"MIN={ax.logical_ticks_to_deg(safe_logical):+.1f}°"
                        else:
                            ax.max_pos_ticks = safe_logical
                            if ax.min_pos_ticks is not None and ax.min_pos_ticks > safe_logical:
                                ax.min_pos_ticks = None
                            lim_label = f"MAX={ax.logical_ticks_to_deg(safe_logical):+.1f}°"
                        self._log("ok", f"{ax.name} stop found & backed off {backoff_deg:.0f}° → {lim_label}")
                    else:
                        self._log("ok", f"{ax.name} stop found & backed off {backoff_deg:.0f}°")
                elif cancelled:
                    self._halt_axis_locked(ax)
                    self._log("warn", f"{ax.name} limit seek cancelled")
                else:
                    self._halt_axis_locked(ax)
                    self._log("warn", f"{ax.name} limit seek timed out ({timeout_s:.0f}s) without hitting stop")
                self._dirty_memory = True
                self._save_memory_locked(force=True)
        finally:
            with self._lock:
                self._seeking_axis = None
                if self._connected and ax.online:
                    try:
                        self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, orig_pwm)
                        self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, orig_vel)
                        ax.moving = False
                    except Exception:
                        pass
            self._notify()

        return self.get_status()

    def auto_home_axis_range(self, axis_name: str) -> dict:
        """For X or Y: gently find MIN stop, find MAX stop, move to exact midpoint, and Set Zero!"""
        key = (axis_name or "").strip().upper()
        if key not in ("X", "Y"):
            raise StageLimitError("Auto-Range Homing is only permitted on X and Y stages (never Z Focus).")
        self.seek_stop(key, -1, auto_set_limit=True)
        if self._cancel_seek.is_set():
            return self.get_status()
        self.seek_stop(key, 1, auto_set_limit=True)
        if self._cancel_seek.is_set():
            return self.get_status()
        with self._lock:
            ax = self._require_axis_online_locked(key)
            if ax.min_pos_ticks is not None and ax.max_pos_ticks is not None:
                mid_ticks = (ax.min_pos_ticks + ax.max_pos_ticks) // 2
                mid_deg = ax.logical_ticks_to_deg(mid_ticks)
                self._command_logical_ticks_locked(ax, mid_ticks, clamp_limits=True)
                self._log("ok", f"{key} auto-ranged [{ax.logical_ticks_to_deg(ax.min_pos_ticks):+.1f}°, {ax.logical_ticks_to_deg(ax.max_pos_ticks):+.1f}°] → centering at {mid_deg:+.1f}°")
        self._notify()
        return self.get_status()

    def stop_all(self, release_torque: bool = False) -> dict:
        """Immediately halt all axes at their present encoder position (and optionally cut torque)."""
        with self._lock:
            self._hold_jogs.clear()
            self._cancel_seek.set()
            self._stop_generation += 1
            if not self._connected:
                return self.get_status()
            stopped: list[str] = []
            for ax in self._axes.values():
                if not ax.online:
                    continue
                try:
                    cur_raw = to_signed32(self._read4_locked(ax.servo_id, ADDR_PRESENT_POSITION))
                    ax.raw_position = cur_raw
                    if ax.torque_enabled:
                        self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, cur_raw)
                    if release_torque:
                        self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 0)
                        ax.torque_enabled = False
                    ax.moving = False
                    ax.goal_logical_ticks = ax.logical_ticks
                    stopped.append(ax.name)
                except Exception as exc:
                    ax.last_error = str(exc)
            if stopped:
                mode = "E-STOP (torque OFF)" if release_torque else "Motion halted"
                self._log("warn", f"{mode} → {', '.join(stopped)}")
            self._save_memory_locked(force=True)
        self._notify()
        return self.get_status()

    def reboot_axis(self, axis_name: str) -> dict:
        with self._lock:
            ph, pkt = self._require_connected_locked()
            ax = self._get_axis_locked(axis_name)
            comm, _err = pkt.reboot(ph, ax.servo_id)
            if comm != COMM_SUCCESS:
                raise StageConnectionError(f"Reboot failed for {ax.name} (ID {ax.servo_id}): {pkt.getTxRxResult(comm)}")
            time.sleep(0.35)
            self._sync_all_axes_on_connect_locked()
            self._log("ok", f"Rebooted {ax.name} (ID {ax.servo_id})")
            self._save_memory_locked(force=True)
        self._notify()
        return self.get_status()

    # ------------------------------------------------------------------
    # Homing, Soft Limits & Axis Calibration
    # ------------------------------------------------------------------
    def set_zero(self, axis_name: str) -> dict:
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            self._read_axis_telemetry_locked(ax)
            old_logical = ax.logical_ticks
            ax.zero_raw = ax.unwrapped_raw
            ax.homed = True
            ax.recovery_status = "homed"
            ax.recovery_residual_deg = 0.0
            # Preserve physical stop positions & all objective profiles when shifting master zero
            old_deg = old_logical / ax.ticks_per_deg
            if ax.min_pos_ticks is not None:
                ax.min_pos_ticks -= old_logical
            if ax.max_pos_ticks is not None:
                ax.max_pos_ticks -= old_logical
            if ax.name == "Z":
                if self._z_crash_ceiling_deg is not None:
                    self._z_crash_ceiling_deg = round(self._z_crash_ceiling_deg - old_deg, 2)
                if self._calibration.get("z_swap_retract_deg") is not None:
                    self._calibration["z_swap_retract_deg"] = round(self._calibration["z_swap_retract_deg"] - old_deg, 3)
                for obj in self._calibration["objectives"].values():
                    for key in ("parfocal_z_deg", "z_floor_deg", "z_ceiling_deg", "z_min_deg", "z_max_deg"):
                        if obj.get(key) is not None:
                            obj[key] = round(float(obj[key]) - old_deg, 3)
                    if isinstance(obj.get("focus_history_z_deg"), list):
                        obj["focus_history_z_deg"] = [round(float(v) - old_deg, 2) for v in obj["focus_history_z_deg"]]
                    if isinstance(obj.get("focus_band_deg"), list) and len(obj["focus_band_deg"]) == 2:
                        obj["focus_band_deg"] = [
                            round(float(obj["focus_band_deg"][0]) - old_deg, 2),
                            round(float(obj["focus_band_deg"][1]) - old_deg, 2),
                        ]
            elif ax.name in ("X", "Y"):
                k_min = "x_min" if ax.name == "X" else "y_min"
                k_max = "x_max" if ax.name == "X" else "y_max"
                for obj in self._calibration["objectives"].values():
                    xyb = obj.get("xy_bounds_deg") or {}
                    for k in (k_min, k_max):
                        if xyb.get(k) is not None:
                            xyb[k] = round(float(xyb[k]) - old_deg, 3)
            ax.goal_logical_ticks = 0
            ax.last_unwrapped_raw = ax.unwrapped_raw
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log("ok", f"{ax.name} zeroed & memorized at raw {ax.unwrapped_raw}")
        self._notify()
        return self.get_status()

    def set_limit(self, axis_name: str, bound: str) -> dict:
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            self._read_axis_telemetry_locked(ax)
            cur = ax.logical_ticks
            if bound == "min":
                if ax.max_pos_ticks is not None and cur > ax.max_pos_ticks:
                    raise StageLimitError(
                        f"Cannot set {ax.name} Min ({ax.logical_ticks_to_deg(cur)}°) above Max ({ax.logical_ticks_to_deg(ax.max_pos_ticks)}°)."
                    )
                ax.min_pos_ticks = cur
                ax.homed = True
                ax.recovery_status = "homed"
                z_val = round(ax.logical_ticks_to_deg(cur), 2)
                if ax.name == "Z":
                    obj = self._calibration["objectives"][self._calibration["active_objective"]]
                    obj["z_min_deg"] = z_val
                    if int(self._calibration.get("z_up_sign", 1)) < 0:
                        obj["z_ceiling_deg"] = z_val
                        self._z_crash_ceiling_deg = None
                self._log("ok", f"{ax.name} soft MIN set to {z_val:+.2f}° ({self._calibration['active_objective'] if ax.name == 'Z' else 'shared'})")
            elif bound == "max":
                if ax.min_pos_ticks is not None and cur < ax.min_pos_ticks:
                    raise StageLimitError(
                        f"Cannot set {ax.name} Max ({ax.logical_ticks_to_deg(cur)}°) below Min ({ax.logical_ticks_to_deg(ax.min_pos_ticks)}°)."
                    )
                ax.max_pos_ticks = cur
                ax.homed = True
                ax.recovery_status = "homed"
                z_val = round(ax.logical_ticks_to_deg(cur), 2)
                if ax.name == "Z":
                    obj = self._calibration["objectives"][self._calibration["active_objective"]]
                    obj["z_max_deg"] = z_val
                    if int(self._calibration.get("z_up_sign", 1)) >= 0:
                        obj["z_ceiling_deg"] = z_val
                    obj["z_bio_margin_upper_deg"] = None
                    obj["z_bio_margin_lower_deg"] = None
                    self._z_crash_ceiling_deg = None
                self._log("ok", f"{ax.name} soft MAX set to {z_val:+.2f}° ({self._calibration['active_objective'] if ax.name == 'Z' else 'shared'})")
            elif bound == "clear_min":
                ax.min_pos_ticks = None
                if ax.name == "Z":
                    obj = self._calibration["objectives"][self._calibration["active_objective"]]
                    obj["z_min_deg"] = None
                    if int(self._calibration.get("z_up_sign", 1)) < 0:
                        obj["z_ceiling_deg"] = None
                        self._z_crash_ceiling_deg = None
                self._log("info", f"{ax.name} soft MIN cleared ({self._calibration['active_objective'] if ax.name == 'Z' else 'shared'})")
            elif bound == "clear_max":
                ax.max_pos_ticks = None
                if ax.name == "Z":
                    obj = self._calibration["objectives"][self._calibration["active_objective"]]
                    obj["z_max_deg"] = None
                    if int(self._calibration.get("z_up_sign", 1)) >= 0:
                        obj["z_ceiling_deg"] = None
                    obj["z_bio_margin_upper_deg"] = None
                    obj["z_bio_margin_lower_deg"] = None
                    self._z_crash_ceiling_deg = None
                self._log("info", f"{ax.name} soft MAX cleared ({self._calibration['active_objective'] if ax.name == 'Z' else 'shared'})")
            elif bound == "clear":
                ax.min_pos_ticks = None
                ax.max_pos_ticks = None
                if ax.name == "Z":
                    obj = self._calibration["objectives"][self._calibration["active_objective"]]
                    obj["z_min_deg"] = None
                    obj["z_max_deg"] = None
                    obj["z_ceiling_deg"] = None
                    obj["z_floor_deg"] = None
                    self._z_crash_ceiling_deg = None
                self._log("info", f"{ax.name} soft limits cleared")
            else:
                raise StageConfigError(f"Unknown bound {bound!r}.")
            self._dirty_memory = True
            self._save_memory_locked(force=True)
        self._notify()
        return self.get_status()

    def update_axis_config(
        self,
        axis_name: str,
        servo_id: Optional[int] = None,
        gear_ratio: Optional[float] = None,
        invert: Optional[bool] = None,
        profile_velocity: Optional[int] = None,
        profile_acceleration: Optional[int] = None,
        backlash_ticks: Optional[int] = None,
    ) -> dict:
        with self._lock:
            ax = self._get_axis_locked(axis_name)
            if servo_id is not None:
                if not (0 <= servo_id <= 252):
                    raise StageConfigError("Servo ID must be 0..252.")
                ax.servo_id = int(servo_id)
            if gear_ratio is not None:
                if gear_ratio <= 0 or gear_ratio > 100:
                    raise StageConfigError("Gear ratio must be > 0 and <= 100.")
                ax.gear_ratio = float(gear_ratio)
            if invert is not None and invert != ax.invert:
                ax.invert = bool(invert)
                # Flip stored limits to stay consistent with physical travel
                old_min, old_max = ax.min_pos_ticks, ax.max_pos_ticks
                ax.min_pos_ticks = -old_max if old_max is not None else None
                ax.max_pos_ticks = -old_min if old_min is not None else None
            if profile_velocity is not None:
                ax.profile_velocity = max(1, min(32767, int(profile_velocity)))
                if self._connected and ax.online:
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, ax.profile_velocity)
            if profile_acceleration is not None:
                ax.profile_acceleration = max(1, min(32767, int(profile_acceleration)))
                if self._connected and ax.online:
                    self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, ax.profile_acceleration)
            if backlash_ticks is not None:
                ax.backlash_ticks = max(0, min(4096, int(backlash_ticks)))

            if self._connected and servo_id is not None:
                self._sync_all_axes_on_connect_locked()

            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log(
                "info",
                f"Updated {ax.name} config (ID={ax.servo_id}, ratio={ax.gear_ratio}, inv={ax.invert}, vel={ax.profile_velocity})",
            )
        self._notify()
        return self.get_status()

    # ------------------------------------------------------------------
    # One-at-a-Time Factory ID Setup Helper
    # ------------------------------------------------------------------
    def scan_bus(self, max_id: int = 20, scan_all_bauds: bool = False) -> dict:
        with self._lock:
            ph, _pkt = self._require_connected_locked()
            found: list[dict] = []
            # Always check both 1 Mbps and factory 57600 so fresh factory servos are discovered automatically
            if scan_all_bauds:
                bauds_to_try = list(SUPPORTED_BAUDS)
            else:
                bauds_to_try = [self._baudrate]
                for b in (DEFAULT_BAUD, FACTORY_BAUD):
                    if b not in bauds_to_try:
                        bauds_to_try.append(b)
            orig_baud = self._baudrate

            for baud in bauds_to_try:
                if baud != self._baudrate:
                    if not ph.setBaudRate(baud):
                        continue
                    self._baudrate = baud
                for sid in range(1, max(1, min(252, int(max_id))) + 1):
                    model = self._ping_locked(sid)
                    if model is None:
                        continue
                    try:
                        pos = to_signed32(self._read4_locked(sid, ADDR_PRESENT_POSITION))
                        mode = self._read1_locked(sid, ADDR_OPERATING_MODE)
                        volt = round(self._read2_locked(sid, ADDR_PRESENT_VOLTAGE) * 0.1, 1)
                    except Exception:
                        pos, mode, volt = 0, -1, 0.0
                    found.append(
                        {
                            "id": sid,
                            "model_number": model,
                            "model_name": MODEL_NAMES.get(model, f"DXL-{model}"),
                            "baudrate": baud,
                            "present_position": pos,
                            "operating_mode": mode,
                            "voltage_v": volt,
                        }
                    )
                if found and not scan_all_bauds:
                    break

            if not found and self._baudrate != orig_baud:
                ph.setBaudRate(orig_baud)
                self._baudrate = orig_baud

            self._last_scan = found
            self._sync_all_axes_on_connect_locked()
            ids_str = ", ".join(f"{d['id']}@{d['baudrate']}" for d in found) if found else "none"
            self._log("info", f"Bus scan (IDs 1..{max_id}): found [{ids_str}]")
        self._notify()
        return {"found": found, "baudrate": self._baudrate, "status": self.get_status()}

    def blink_led(self, servo_id: int, flashes: int = 3) -> dict:
        with self._lock:
            self._require_connected_locked()
            sid = int(servo_id)
            if self._ping_locked(sid) is None:
                raise StageConnectionError(f"Servo ID {sid} did not respond.")
            for _ in range(max(1, min(5, int(flashes)))):
                self._write1_locked(sid, ADDR_LED, 1)
                time.sleep(0.10)
                self._write1_locked(sid, ADDR_LED, 0)
                time.sleep(0.10)
            self._log("info", f"Blinked LED on servo ID {sid}")
        self._notify()
        return self.get_status()

    def assign_servo_id(
        self,
        current_id: int,
        new_id: int,
        target_axis: Optional[str] = None,
    ) -> dict:
        """Safely reassign a single servo's EEPROM ID and set Extended Position Mode (4)."""
        with self._lock:
            self._require_connected_locked()
            cur_id = int(current_id)
            dst_id = int(new_id)
            if not (1 <= dst_id <= 252):
                raise StageConfigError("New servo ID must be between 1 and 252.")

            model = self._ping_locked(cur_id)
            if model is None:
                raise StageConnectionError(
                    f"No servo responded at ID {cur_id}. Ensure ONLY ONE servo is plugged in and powered with 12V."
                )

            if dst_id != cur_id:
                existing = self._ping_locked(dst_id)
                if existing is not None:
                    raise StageConfigError(
                        f"ID {dst_id} is already responding on the bus! Disconnect other servos before reassigning."
                    )

            # EEPROM writes require Torque OFF: also provision Return Delay = 0 & 1 Mbps default!
            ph, _pkt = self._require_connected_locked()
            self._write1_locked(cur_id, ADDR_TORQUE_ENABLE, 0)
            self._write1_locked(cur_id, ADDR_RETURN_DELAY, 0)
            self._write1_locked(cur_id, ADDR_OPERATING_MODE, MODE_EXTENDED_POSITION)
            if dst_id != cur_id:
                self._write1_locked(cur_id, ADDR_ID, dst_id)
                time.sleep(0.12)
            if self._baudrate != DEFAULT_BAUD:
                self._write1_locked(dst_id, ADDR_BAUD_RATE, BAUD_CODE_MAP[DEFAULT_BAUD])
                time.sleep(0.12)
                ph.setBaudRate(DEFAULT_BAUD)
                self._baudrate = DEFAULT_BAUD

            verified = self._ping_locked(dst_id)
            if verified is None:
                raise StageConnectionError(f"Servo did not respond at new ID {dst_id} (1 Mbps) after reassignment.")

            # Visual confirmation blink
            try:
                self._write1_locked(dst_id, ADDR_LED, 1)
                time.sleep(0.15)
                self._write1_locked(dst_id, ADDR_LED, 0)
            except Exception:
                pass

            if target_axis:
                ax = self._get_axis_locked(target_axis)
                ax.servo_id = dst_id

            self._sync_all_axes_on_connect_locked()
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            axis_note = f" → {target_axis.upper()}" if target_axis else ""
            self._log(
                "ok",
                f"Configured {MODEL_NAMES.get(verified, f'DXL-{verified}')}: ID {cur_id} → {dst_id} (Extended Pos){axis_note}",
            )
        self._notify()
        return self.get_status()

    # ------------------------------------------------------------------
    # High-Speed Visual Servoing, 1 Mbps Optimizer & Optical Calibration
    # ------------------------------------------------------------------
    def optimize_bus_speed(self, target_baud: int = 1000000) -> dict:
        """Set Return Delay Time = 0 and Baud Rate = target_baud (default 1 Mbps) on all online servos."""
        if target_baud not in BAUD_CODE_MAP:
            raise StageConfigError(f"Unsupported baud rate {target_baud}. Choose from {list(BAUD_CODE_MAP)}.")
        baud_code = BAUD_CODE_MAP[target_baud]

        with self._lock:
            ph, _pkt = self._require_connected_locked()
            online_axes = [self._axes[n] for n in AXIS_ORDER if self._axes[n].online]
            if not online_axes:
                raise StageConnectionError("No online servos to optimize.")

            # EEPROM writes require torque OFF; update Return Delay Time first, then Baud Rate
            for ax in online_axes:
                self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 0)
                ax.torque_enabled = False
                self._write1_locked(ax.servo_id, ADDR_RETURN_DELAY, 0)
            for ax in online_axes:
                self._write1_locked(ax.servo_id, ADDR_BAUD_RATE, baud_code)

            time.sleep(0.15)
            if not ph.setBaudRate(target_baud):
                raise StageConnectionError(f"Failed switching U2D2 port to {target_baud} baud.")
            self._baudrate = target_baud
            online_after = self._sync_all_axes_on_connect_locked()
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log(
                "ok",
                f"Bus optimized → {target_baud} baud, Return Delay=0 ({len(online_after)}/{len(online_axes)} verified)",
            )
        self._notify()
        return self.get_status()

    def read_axis_live(self, axis_name: str) -> tuple[float, bool, bool]:
        """Fast direct telemetry read for one axis -> (position_deg, moving, crash_guard_tripped)."""
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            self._read_axis_telemetry_locked(ax)
            return float(ax.position_deg), bool(ax.moving), bool(ax.crash_guard_tripped)

    def read_axis_telemetry(self, axis_name: str) -> dict:
        """Direct telemetry read for one axis including load_pct, velocity, hardware error, and crash guard state."""
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            self._read_axis_telemetry_locked(ax)
            return {
                "position_deg": float(ax.position_deg),
                "moving": bool(ax.moving),
                "load_pct": float(ax.load_pct),
                "present_velocity": int(ax.present_velocity),
                "crash_guard_tripped": bool(ax.crash_guard_tripped),
                "hw_error": int(ax.hw_error),
            }

    def get_last_move_peak_load_pct(self, axis_name: str) -> float:
        """Return peak absolute servo load (%) observed during the most recent move_axis_and_wait on axis_name."""
        key = (axis_name or "").strip().upper()
        with self._lock:
            return float(self._last_move_peak_load_pct.get(key, 0.0))

    def move_axis_and_wait(
        self,
        axis_name: str,
        target_deg: float,
        profile_velocity: Optional[int] = None,
        timeout_s: float = 10.0,
        tol_deg: float = 1.5,
        profile_acceleration: Optional[int] = None,
        goal_pwm: Optional[int] = None,
        max_load_pct: Optional[float] = None,
        on_tick: Optional[Callable[[float, float], bool]] = None,
    ) -> float:
        """Move a single axis cleanly to target_deg with optional temporary vel/accel/PWM & real-time load guard."""
        start_stop_gen = self._stop_generation
        with self._lock:
            ax = self._require_axis_online_locked(axis_name)
            orig_vel = max(1, ax.profile_velocity)
            orig_acc = max(1, ax.profile_acceleration)
            orig_pwm = self._z_pwm_cap if ax.name == "Z" else self._normal_pwm_cap
            self._last_move_peak_load_pct[ax.name] = 0.0
            # Clear any leftover fast-slew state BEFORE applying temporary move caps so
            # _command_logical_ticks_locked never clobbers a low-torque goal_pwm (e.g. after swap retract).
            if getattr(ax, "_fast_slew_active", False):
                self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, orig_pwm)
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, orig_acc)
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, orig_vel)
                ax._fast_slew_active = False
            if goal_pwm is not None:
                # Never allow temporary move PWM to exceed Z safety cap on Z axis!
                cap_hi = self._z_pwm_cap if ax.name == "Z" else 885
                self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, max(120, min(cap_hi, int(goal_pwm))))
            if profile_acceleration is not None:
                self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, max(1, int(profile_acceleration)))
            if profile_velocity is not None:
                self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, max(1, int(profile_velocity)))
            target_ticks = ax.deg_to_logical_ticks(target_deg)
            applied = self._command_logical_ticks_locked(ax, target_ticks, clamp_limits=True)
            applied_deg = applied / ax.ticks_per_deg

        peak_load = 0.0
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        try:
            while time.monotonic() < deadline:
                if self._stop_generation != start_stop_gen:
                    break
                should_break = False
                cur_pos_deg = 0.0
                cur_load = 0.0
                with self._lock:
                    if not self._connected or not ax.online:
                        break
                    self._read_axis_telemetry_locked(ax)
                    cur_pos_deg = float(ax.position_deg)
                    cur_load = abs(float(ax.load_pct))
                    if cur_load > peak_load:
                        peak_load = cur_load
                        self._last_move_peak_load_pct[ax.name] = peak_load
                    if max_load_pct is not None and cur_load > float(max_load_pct):
                        self._halt_axis_locked(ax)
                        ax.crash_guard_tripped = True
                        self._log(
                            "warn",
                            f"LOAD GUARD: {ax.name} load {cur_load:.1f}% > {float(max_load_pct):.1f}% — halted immediately",
                        )
                        should_break = True
                    elif ax.crash_guard_tripped or ax.hw_error != 0:
                        should_break = True
                    elif abs(cur_pos_deg - applied_deg) <= tol_deg and (not ax.moving or abs(ax.present_velocity) <= 1):
                        should_break = True
                if should_break:
                    break
                if on_tick is not None:
                    try:
                        if on_tick(cur_pos_deg, cur_load):
                            with self._lock:
                                if self._connected and ax.online:
                                    self._halt_axis_locked(ax)
                            break
                    except Exception:
                        pass
                time.sleep(0.02)
        finally:
            with self._lock:
                if self._connected and ax.online:
                    try:
                        if profile_velocity is not None:
                            self._write4_locked(ax.servo_id, ADDR_PROFILE_VEL, orig_vel)
                        if profile_acceleration is not None:
                            self._write4_locked(ax.servo_id, ADDR_PROFILE_ACCEL, orig_acc)
                        if goal_pwm is not None:
                            self._write2_locked(ax.servo_id, ADDR_GOAL_PWM, orig_pwm)
                    except Exception:
                        pass
        with self._lock:
            return round(ax.position_deg, 2)

    def _refresh_snapshots_locked(self) -> None:
        """Update atomic non-blocking state snapshots (call while holding self._lock)."""
        pos = {
            name: (round(ax.position_deg, 3) if ax.online else None)
            for name, ax in self._axes.items()
        }
        mot = {
            name: bool(ax.online and (ax.moving or name in self._hold_jogs or abs(ax.present_velocity) > 1))
            for name, ax in self._axes.items()
        }
        rdy = {
            name: {
                "homed": bool(ax.homed),
                "min_deg": ax.logical_ticks_to_deg(ax.min_pos_ticks) if ax.min_pos_ticks is not None else None,
                "moving": bool(mot[name]),
            }
            for name, ax in self._axes.items()
        }
        status_snap = self._build_status_locked()
        with self._snap_lock:
            self._snap_positions = pos
            self._snap_motion = mot
            self._snap_axis_ready = rdy
            self._snap_status = status_snap

    def get_calibration(self) -> dict:
        """Non-blocking snapshot of optical calibration (never stalls 30 FPS vision on serial I/O!)."""
        if self._lock.acquire(blocking=False):
            try:
                cal_copy = json.loads(json.dumps(self._calibration))
            finally:
                self._lock.release()
            with self._snap_lock:
                self._snap_calibration = cal_copy
            return cal_copy
        with self._snap_lock:
            return self._snap_calibration

    def get_positions_snapshot(self) -> dict[str, Optional[float]]:
        """Non-blocking snapshot of current X, Y, Z logical positions (never stalls on serial I/O!)."""
        if self._lock.acquire(blocking=False):
            try:
                self._refresh_snapshots_locked()
            finally:
                self._lock.release()
        with self._snap_lock:
            return dict(self._snap_positions)

    def get_motion_flags(self) -> dict[str, bool]:
        """Non-blocking snapshot of whether X, Y, Z are currently moving (never stalls on serial I/O!)."""
        if self._lock.acquire(blocking=False):
            try:
                self._refresh_snapshots_locked()
            finally:
                self._lock.release()
        with self._snap_lock:
            return dict(self._snap_motion)

    def get_axis_readiness_snapshot(self) -> dict[str, dict]:
        """Non-blocking snapshot of homed/min_deg/moving per axis for 30 FPS visual servoing."""
        if self._lock.acquire(blocking=False):
            try:
                self._refresh_snapshots_locked()
            finally:
                self._lock.release()
        with self._snap_lock:
            return {k: dict(v) for k, v in self._snap_axis_ready.items()}

    def update_calibration(
        self,
        active_objective: Optional[str] = None,
        um_per_px: Optional[float] = None,
        deg_per_px_matrix: Optional[list[list[float]]] = None,
        z_floor_deg: Optional[float] = None,
        z_ceiling_deg: Optional[float] = None,
        calibrated: Optional[bool] = None,
    ) -> dict:
        with self._lock:
            if active_objective is not None:
                if active_objective not in self._calibration["objectives"]:
                    raise StageConfigError(f"Unknown objective {active_objective!r}.")
                self._calibration["active_objective"] = active_objective
            obj = self._calibration["objectives"][self._calibration["active_objective"]]
            if um_per_px is not None:
                obj["um_per_px"] = float(um_per_px)
            if deg_per_px_matrix is not None:
                obj["deg_per_px_matrix"] = deg_per_px_matrix
            if z_floor_deg is not None:
                obj["z_floor_deg"] = float(z_floor_deg)
            if z_ceiling_deg is not None:
                obj["z_ceiling_deg"] = float(z_ceiling_deg)
            if calibrated is not None:
                obj["calibrated"] = bool(calibrated)
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log("ok", f"Updated optical calibration ({self._calibration['active_objective']})")
        self._notify()
        return self.get_calibration()

    def set_z_channel_bound(self, bound: str) -> dict:
        """Record current Z position as fluid channel floor (Quartz) or crash ceiling (Willow Glass)."""
        with self._lock:
            ax = self._require_axis_online_locked("Z")
            self._read_axis_telemetry_locked(ax)
            pos = round(ax.position_deg, 3)
            obj_name = self._calibration["active_objective"]
            obj = self._calibration["objectives"][obj_name]
            if bound == "floor":
                obj["z_floor_deg"] = pos
            elif bound == "ceiling":
                obj["z_ceiling_deg"] = pos
            elif bound == "clear":
                obj["z_floor_deg"] = None
                obj["z_ceiling_deg"] = None
                obj["focus_history_z_deg"] = []
                obj["focus_band_deg"] = None
            else:
                raise StageConfigError(f"Unknown Z channel bound {bound!r}.")
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log("ok", f"{obj_name} Z {bound} set to {pos:+.2f}°")
        self._notify()
        return self.get_status()

    def set_objective_z_limits(
        self,
        z_min_deg: Optional[float] = None,
        z_max_deg: Optional[float] = None,
        z_ceiling_deg: Optional[float] = None,
        parfocal_z_deg: Optional[float] = None,
        z_floor_deg: Optional[float] = None,
        focus_band_deg: Optional[list[float]] = None,
        objective: Optional[str] = None,
    ) -> dict:
        """Atomically persist per-objective Z soft limits, coverslip ceiling, and parfocal plane
        without requiring physical jogging to each endpoint."""
        with self._lock:
            obj_name = objective or self._calibration["active_objective"]
            if obj_name not in self._calibration["objectives"]:
                raise StageConfigError(f"Unknown objective {obj_name!r}. Expected one of {OBJECTIVE_ORDER}.")
            obj = self._calibration["objectives"][obj_name]
            z_up_sign = int(self._calibration.get("z_up_sign", 1))

            eff_min = float(z_min_deg) if z_min_deg is not None else obj.get("z_min_deg")
            eff_max = float(z_max_deg) if z_max_deg is not None else obj.get("z_max_deg")
            if eff_min is not None and eff_max is not None and float(eff_min) > float(eff_max):
                raise StageLimitError(
                    f"Cannot set {obj_name} Z min ({float(eff_min):+.2f}°) above Z max ({float(eff_max):+.2f}°)."
                )

            if z_min_deg is not None:
                obj["z_min_deg"] = round(float(z_min_deg), 2)
            if z_max_deg is not None:
                obj["z_max_deg"] = round(float(z_max_deg), 2)
            if z_ceiling_deg is not None:
                obj["z_ceiling_deg"] = round(float(z_ceiling_deg), 3)
            if z_floor_deg is not None:
                obj["z_floor_deg"] = round(float(z_floor_deg), 3)
            if parfocal_z_deg is not None:
                obj["parfocal_z_deg"] = round(float(parfocal_z_deg), 3)
            if focus_band_deg is not None and len(focus_band_deg) == 2:
                lo_b, hi_b = sorted((float(focus_band_deg[0]), float(focus_band_deg[1])))
                obj["focus_band_deg"] = [round(lo_b, 1), round(hi_b, 1)]

            if obj_name == self._calibration["active_objective"]:
                ax_z = self._axes["Z"]
                if z_min_deg is not None:
                    ax_z.min_pos_ticks = ax_z.deg_to_logical_ticks(float(z_min_deg))
                    ax_z.homed = True
                    ax_z.recovery_status = "homed"
                if z_max_deg is not None:
                    ax_z.max_pos_ticks = ax_z.deg_to_logical_ticks(float(z_max_deg))
                    ax_z.homed = True
                    ax_z.recovery_status = "homed"
                if (z_up_sign >= 0 and (z_max_deg is not None or z_ceiling_deg is not None)) or (
                    z_up_sign < 0 and (z_min_deg is not None or z_ceiling_deg is not None)
                ):
                    self._z_crash_ceiling_deg = None

            self._refresh_snapshots_locked()
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            parts = []
            if z_min_deg is not None:
                parts.append(f"min={float(z_min_deg):+.1f}°")
            if z_max_deg is not None:
                parts.append(f"max={float(z_max_deg):+.1f}°")
            if z_ceiling_deg is not None:
                parts.append(f"ceil={float(z_ceiling_deg):+.1f}°")
            if parfocal_z_deg is not None:
                parts.append(f"parfocal={float(parfocal_z_deg):+.1f}°")
            self._log("ok", f"{obj_name} Z limits updated atomically ({', '.join(parts) or 'unchanged'})")
        self._notify()
        return self.get_status()

    def proactive_rezero_z_ceiling(
        self,
        bio_z_deg: float,
        surface: str = "upper",
        *,
        max_step_deg: float = 40.0,
        proactive_drop_deg: float = 15.0,
        reason: str = "living bio plane",
    ) -> dict:
        """Proactively re-anchor the active objective's Z ceiling using a confirmed living biological plane.

        Because sharp optical focus on living microbes inside the slide physically guarantees exact objective
        working distance regardless of mechanical Z-coupler slip, preserving the user's calibrated safe margin
        above that living plane prevents multi-hour Z drift from locking out autonomous runs — while NEVER
        lowering a freshly set user ceiling, NEVER firing under elevated Z motor load, and NEVER exceeding
        the user's initial calibrated margin.
        """
        with self._lock:
            ax_z = self._axes["Z"]
            if not ax_z.online or ax_z.crash_guard_tripped or abs(float(ax_z.load_pct)) >= 14.0:
                return {"adjusted": False, "reason": "servo_load_or_offline"}
            obj_name = self._calibration["active_objective"]
            obj = self._calibration["objectives"][obj_name]
            z_up_sign = int(self._calibration.get("z_up_sign", 1))
            dir_up = 1.0 if z_up_sign >= 0 else -1.0

            cur_ceil = obj.get("z_ceiling_deg")
            if cur_ceil is None:
                cur_ceil = obj.get("z_max_deg") if z_up_sign >= 0 else obj.get("z_min_deg")
            if cur_ceil is None:
                return {"adjusted": False, "reason": "no_ceiling_set"}
            cur_ceil_f = float(cur_ceil)
            bio_z_f = float(bio_z_deg)
            cur_headroom = (cur_ceil_f - bio_z_f) * dir_up
            if cur_headroom < 2.0:
                return {"adjusted": False, "reason": "bio_beyond_ceiling"}

            surf_k = "lower" if str(surface).strip().lower() == "lower" else "upper"
            margin_key = "z_bio_margin_lower_deg" if surf_k == "lower" else "z_bio_margin_upper_deg"
            max_cap = 55.0 if surf_k == "lower" else 140.0
            saved_margin = obj.get(margin_key)

            # First verified living bio sighting after a user Set Max calibrates the safe working-distance margin
            if saved_margin is None:
                cal_margin = round(max(30.0, min(max_cap, cur_headroom)), 1)
                # Never exceed the actual clearance the user calibrated!
                cal_margin = round(min(cal_margin, cur_headroom), 1)
                obj[margin_key] = cal_margin
                self._dirty_memory = True
                self._save_memory_locked(force=True)
                self._log(
                    "ok",
                    f"{obj_name} bio-plane margin calibrated [{surf_k}]: bio Z={bio_z_f:+.1f}°, ceil={cur_ceil_f:+.1f}° (target headroom={cal_margin:.1f}°)",
                )
                return {"adjusted": False, "calibrated": True, "target_margin_deg": cal_margin, "headroom_deg": round(cur_headroom, 1)}

            target_margin = float(saved_margin)
            deficit = target_margin - cur_headroom
            if deficit < float(proactive_drop_deg):
                return {"adjusted": False, "reason": "headroom_sufficient", "headroom_deg": round(cur_headroom, 1), "target_margin_deg": target_margin}

            step = min(float(max_step_deg), deficit)
            new_ceil = round(cur_ceil_f + dir_up * step, 2)
            obj["z_ceiling_deg"] = new_ceil
            if z_up_sign >= 0:
                obj["z_max_deg"] = new_ceil
                ax_z.max_pos_ticks = ax_z.deg_to_logical_ticks(new_ceil)
            else:
                obj["z_min_deg"] = new_ceil
                ax_z.min_pos_ticks = ax_z.deg_to_logical_ticks(new_ceil)
            self._z_crash_ceiling_deg = None
            self._refresh_snapshots_locked()
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log(
                "ok",
                f"{obj_name} proactive bio-plane Z ceiling rezero [{surf_k}]: {cur_ceil_f:+.1f}° -> {new_ceil:+.1f}° ({dir_up * step:+.1f}°, bio Z={bio_z_f:+.1f}°, {reason})",
            )
        self._notify()
        return {
            "adjusted": True,
            "old_ceiling_deg": cur_ceil_f,
            "new_ceiling_deg": new_ceil,
            "delta_deg": round(dir_up * step, 2),
            "target_margin_deg": target_margin,
        }

    def set_z_up_sign(self, sign: int) -> dict:
        if sign not in (-1, 1):
            raise StageConfigError("z_up_sign must be +1 or -1.")
        with self._lock:
            self._calibration["z_up_sign"] = int(sign)
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            label = "+Z = Stage UP toward lens" if sign > 0 else "-Z = Stage UP toward lens"
            self._log("info", f"Z safety direction: {label}")
        self._notify()
        return self.get_status()

    def set_swap_retract_here(self) -> dict:
        """Memorize current Z position as the guaranteed safe turret-swap clearance height."""
        with self._lock:
            ax = self._require_axis_online_locked("Z")
            self._read_axis_telemetry_locked(ax)
            pos = round(ax.position_deg, 3)
            self._calibration["z_swap_retract_deg"] = pos
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log("ok", f"Safe lens-swap Z height memorized at {pos:+.2f}°")
        self._notify()
        return self.get_status()

    def set_swap_clearance(
        self,
        z_swap_retract_deg: Optional[float] = None,
        swap_drop_delta_deg: Optional[float] = None,
        clear_absolute: bool = False,
        x_swap_min_deg: Optional[float] = None,
        clear_x_min: bool = False,
        use_current_x: bool = False,
    ) -> dict:
        """Explicitly set Z clearance height, fallback Z drop delta, and minimum X clearance (for 40x inlet-tube clearance) during objective rotation."""
        with self._lock:
            if clear_absolute:
                self._calibration["z_swap_retract_deg"] = None
            elif z_swap_retract_deg is not None:
                self._calibration["z_swap_retract_deg"] = round(float(z_swap_retract_deg), 2)
            if swap_drop_delta_deg is not None:
                delta = float(swap_drop_delta_deg)
                if delta <= 0.0 or delta > 30000.0:
                    raise StageConfigError("swap_drop_delta_deg must be between 1 and 30000 deg.")
                self._calibration["swap_drop_delta_deg"] = round(delta, 1)
            if clear_x_min:
                self._calibration["x_swap_min_deg"] = None
            elif use_current_x:
                ax_x = self._require_axis_online_locked("X")
                self._read_axis_telemetry_locked(ax_x)
                self._calibration["x_swap_min_deg"] = round(ax_x.position_deg, 2)
            elif x_swap_min_deg is not None:
                self._calibration["x_swap_min_deg"] = round(float(x_swap_min_deg), 2)
            self._dirty_memory = True
            self._save_memory_locked(force=True)
            abs_z = self._calibration.get("z_swap_retract_deg")
            dlt = self._calibration.get("swap_drop_delta_deg", 4500.0)
            min_x = self._calibration.get("x_swap_min_deg")
            z_part = f"Z={abs_z:+.1f}°" if abs_z is not None else f"Z=auto(Δ{dlt:.0f}°)"
            x_part = f" · Min X≥{min_x:+.1f}°" if min_x is not None else " · Min X=off"
            self._log("ok", f"Rotation clearance updated: {z_part}{x_part}")
        self._notify()
        return self.get_status()

    def retract_for_lens_swap(self) -> dict:
        """Move Z to safe rotation clearance height and slide X >= x_swap_min_deg so the 40x objective clears the inlet tube."""
        with self._lock:
            ax_z = self._require_axis_online_locked("Z")
            self._read_axis_telemetry_locked(ax_z)
            z_up_sign = int(self._calibration.get("z_up_sign", 1))
            saved_retract = self._calibration.get("z_swap_retract_deg")
            if saved_retract is not None:
                target_z_deg = float(saved_retract)
            else:
                drop_deg = float(self._calibration.get("swap_drop_delta_deg", 4500.0))
                target_z_deg = ax_z.position_deg - z_up_sign * drop_deg
            # Hard physical direction guard: a lens-swap RETRACT must NEVER move the stage UPWARD toward
            # the objective lens (protects 0.20mm coverslips & 0.6mm WD 40x lenses from stale retract presets!).
            if z_up_sign * (target_z_deg - ax_z.position_deg) > 0.5:
                raise StageLimitError(
                    f"Refused Swap Retract: target Z ({target_z_deg:+.1f}°) is ABOVE current Z ({ax_z.position_deg:+.1f}°) "
                    f"and would move the stage UPWARD toward the objective! Clear stale z_swap_retract_deg or drop Z manually."
                )
            # Safety guard: never allow retract target to move past the active coverslip ceiling toward the lens
            obj_cfg = self._calibration["objectives"][self._calibration["active_objective"]]
            z_ceil = obj_cfg.get("z_ceiling_deg")
            if z_ceil is not None:
                if z_up_sign >= 0 and target_z_deg > float(z_ceil):
                    raise StageLimitError(
                        f"Refused Swap Retract: clearance Z ({target_z_deg:+.1f}°) is ABOVE coverslip ceiling ({float(z_ceil):+.1f}°)."
                    )
                if z_up_sign < 0 and target_z_deg < float(z_ceil):
                    raise StageLimitError(
                        f"Refused Swap Retract: clearance Z ({target_z_deg:+.1f}°) is ABOVE coverslip ceiling ({float(z_ceil):+.1f}°)."
                    )
            target_z_ticks = ax_z.deg_to_logical_ticks(target_z_deg)
            # Boost Z slew speed BEFORE sending Goal Position (safe downward move away from lens; auto-restores!)
            swap_vel = max(int(ax_z.profile_velocity), 240)
            swap_acc = max(int(ax_z.profile_acceleration), 65)
            applied_z = self._command_logical_ticks_locked(
                ax_z,
                target_z_ticks,
                clamp_limits=False,
                enforce_objective_limits=False,
                bypass_soft_limits=True,
                fast_vel=swap_vel,
                fast_acc=swap_acc,
                fast_pwm=700,
            )
            notes = [f"Z→{ax_z.logical_ticks_to_deg(applied_z):+.1f}° (fast)"]

            x_min_swap = self._calibration.get("x_swap_min_deg")
            if x_min_swap is not None and self._axes["X"].online:
                ax_x = self._axes["X"]
                self._read_axis_telemetry_locked(ax_x)
                req_x = float(x_min_swap)
                if ax_x.position_deg < req_x - 0.15:
                    target_x_ticks = ax_x.deg_to_logical_ticks(req_x)
                    applied_x = self._command_logical_ticks_locked(
                        ax_x,
                        target_x_ticks,
                        clamp_limits=True,
                        enforce_objective_limits=False,
                        fast_vel=max(int(ax_x.profile_velocity), 36),
                        fast_acc=max(int(ax_x.profile_acceleration), 18),
                    )
                    notes.append(f"X→{ax_x.logical_ticks_to_deg(applied_x):+.1f}° (inlet tube clear)")
                else:
                    notes.append(f"X={ax_x.position_deg:+.1f}° ≥ {req_x:+.1f}° (clear)")

            self._log("ok", f"Swap Retract: {', '.join(notes)}")
        self._notify()
        return self.get_status()

    def record_focus_sample(self, z_deg: float, reset: bool = False) -> Optional[list[float]]:
        """Learn & persist the active objective's valid Z focus band from successful focus locks."""
        with self._lock:
            obj_name = self._calibration["active_objective"]
            obj = self._calibration["objectives"][obj_name]
            hist = [] if reset else list(obj.get("focus_history_z_deg") or [])
            z_val = round(float(z_deg), 2)
            # Avoid cluttering history with identical duplicates; keep last 24 locks
            if not hist or abs(hist[-1] - z_val) >= 1.5:
                hist.append(z_val)
            hist = hist[-24:]
            obj["focus_history_z_deg"] = hist

            pad = 15.0 if obj_name in ("40x", "100x") else (120.0 if obj_name == "4x" else 36.0)
            max_half = 35.0 if obj_name in ("40x", "100x") else (220.0 if obj_name == "4x" else 95.0)
            # Robust median-centered window: prevents a stray top-coverslip mineral deposit or bottom-glass
            # lock from ever stretching the green focus band across hundreds of degrees!
            s_hist = sorted(hist)
            med = s_hist[len(s_hist) // 2]
            inliers = [z for z in s_hist if abs(z - med) <= max_half] or [med]
            lo = max(med - max_half, min(inliers) - pad)
            hi = min(med + max_half, max(inliers) + pad)
            ax_z = self._axes["Z"]
            if ax_z.min_pos_ticks is not None:
                lo = max(lo, ax_z.logical_ticks_to_deg(ax_z.min_pos_ticks))
            if ax_z.max_pos_ticks is not None:
                hi = min(hi, ax_z.logical_ticks_to_deg(ax_z.max_pos_ticks))
            z_ceil = obj.get("z_ceiling_deg")
            if z_ceil is not None:
                if int(self._calibration.get("z_up_sign", 1)) >= 0:
                    hi = min(hi, float(z_ceil))
                else:
                    lo = max(lo, float(z_ceil))
            band = [round(lo, 1), round(hi, 1)] if hi > lo + 2.0 else None
            obj["focus_band_deg"] = band
            self._dirty_memory = True
            self._save_memory_locked(force=bool(reset))
        self._notify()
        return band

    def memorize_objective_focus(self, include_parcentric_xy: bool = False) -> dict:
        """Memorize current Z as the active objective's parfocal focus plane (and optionally XY parcentric offset)."""
        with self._lock:
            ax_z = self._require_axis_online_locked("Z")
            self._read_axis_telemetry_locked(ax_z)
            obj_name = self._calibration["active_objective"]
            obj = self._calibration["objectives"][obj_name]
            z_pos = round(ax_z.position_deg, 3)
            obj["parfocal_z_deg"] = z_pos

            xy_note = ""
            if include_parcentric_xy:
                ax_x = self._require_axis_online_locked("X")
                ax_y = self._require_axis_online_locked("Y")
                self._read_axis_telemetry_locked(ax_x)
                self._read_axis_telemetry_locked(ax_y)
                obj["parcentric_xy_deg"] = [round(ax_x.position_deg, 3), round(ax_y.position_deg, 3)]
                xy_note = f", parcentric XY=({ax_x.position_deg:+.2f}°, {ax_y.position_deg:+.2f}°)"

            self._dirty_memory = True
            self._save_memory_locked(force=True)
            self._log("ok", f"Memorized {obj_name} focus Z={z_pos:+.2f}°{xy_note}")
        self.record_focus_sample(z_pos, reset=False)
        return self.get_status()

    def set_objective_xy_bound(self, bound: str) -> dict:
        """Set per-objective XY funnel clearance bound (x_min, x_max, y_min, y_max, or clear)."""
        with self._lock:
            obj_name = self._calibration["active_objective"]
            obj = self._calibration["objectives"][obj_name]
            xyb = obj.setdefault("xy_bounds_deg", {"x_min": None, "x_max": None, "y_min": None, "y_max": None})
            if bound == "clear":
                obj["xy_bounds_deg"] = {"x_min": None, "x_max": None, "y_min": None, "y_max": None}
                self._log("info", f"Cleared {obj_name} XY funnel bounds")
            elif bound in ("x_min", "x_max", "y_min", "y_max"):
                axis_name = "X" if bound.startswith("x") else "Y"
                ax = self._require_axis_online_locked(axis_name)
                self._read_axis_telemetry_locked(ax)
                pos = round(ax.position_deg, 3)
                xyb[bound] = pos
                self._log("ok", f"{obj_name} funnel {bound} set to {pos:+.2f}°")
            else:
                raise StageConfigError(f"Unknown XY funnel bound {bound!r}.")
            self._dirty_memory = True
            self._save_memory_locked(force=True)
        self._notify()
        return self.get_status()

    def switch_objective(
        self,
        target_objective: str,
        approach_focus: bool = False,
        apply_parcentric: bool = False,
    ) -> dict:
        """Switch active objective profile, immediately tightening XY/Z safety limits,
        and optionally approaching its memorized parfocal Z + parcentric XY center."""
        with self._lock:
            if target_objective not in self._calibration["objectives"]:
                raise StageConfigError(f"Unknown objective {target_objective!r}. Expected one of {OBJECTIVE_ORDER}.")
            prev_obj_name = self._calibration["active_objective"]
            prev_obj = self._calibration["objectives"][prev_obj_name]
            new_obj = self._calibration["objectives"][target_objective]

            # Persist outgoing objective's Z soft limits and restore incoming objective's Z soft limits!
            # (X and Y soft limits stay shared across all objectives.)
            ax_z = self._axes["Z"]
            if prev_obj_name != target_objective:
                if ax_z.min_pos_ticks is not None:
                    prev_obj["z_min_deg"] = round(ax_z.logical_ticks_to_deg(ax_z.min_pos_ticks), 2)
                if ax_z.max_pos_ticks is not None:
                    prev_obj["z_max_deg"] = round(ax_z.logical_ticks_to_deg(ax_z.max_pos_ticks), 2)
                new_zmin = new_obj.get("z_min_deg")
                new_zmax = new_obj.get("z_max_deg")
                ax_z.min_pos_ticks = ax_z.deg_to_logical_ticks(float(new_zmin)) if new_zmin is not None else None
                ax_z.max_pos_ticks = ax_z.deg_to_logical_ticks(float(new_zmax)) if new_zmax is not None else None

            self._calibration["active_objective"] = target_objective
            self._dirty_memory = True
            self._save_memory_locked(force=True)

            note_parts = [f"Active objective → {target_objective} (L={new_obj['barrel_length_mm']}mm, WD={new_obj['working_distance_mm']}mm)"]

            if apply_parcentric and self._connected:
                prev_xy = prev_obj.get("parcentric_xy_deg") or [0.0, 0.0]
                new_xy = new_obj.get("parcentric_xy_deg") or [0.0, 0.0]
                dx = float(new_xy[0]) - float(prev_xy[0])
                dy = float(new_xy[1]) - float(prev_xy[1])
                if abs(dx) > 0.01 and self._axes["X"].online:
                    ax_x = self._axes["X"]
                    self._command_logical_ticks_locked(ax_x, ax_x.logical_ticks + ax_x.deg_to_logical_ticks(dx), clamp_limits=True)
                if abs(dy) > 0.01 and self._axes["Y"].online:
                    ax_y = self._axes["Y"]
                    self._command_logical_ticks_locked(ax_y, ax_y.logical_ticks + ax_y.deg_to_logical_ticks(dy), clamp_limits=True)
                if abs(dx) > 0.01 or abs(dy) > 0.01:
                    note_parts.append(f"parcentric ΔXY=({dx:+.1f}°, {dy:+.1f}°)")

            if approach_focus:
                target_z = new_obj.get("parfocal_z_deg")
                if target_z is None:
                    raise StageConfigError(
                        f"Cannot auto-approach {target_objective} focus — no parfocal Z memorized yet (focus manually and click Memorize Focus first)."
                    )
                ax_z = self._require_axis_online_locked("Z")
                self._read_axis_telemetry_locked(ax_z)
                target_ticks = ax_z.deg_to_logical_ticks(float(target_z))
                far_travel = abs(float(target_z) - ax_z.position_deg) > 250.0
                applied = self._command_logical_ticks_locked(
                    ax_z,
                    target_ticks,
                    clamp_limits=False,
                    fast_vel=max(int(ax_z.profile_velocity), 180) if far_travel else None,
                    fast_acc=max(int(ax_z.profile_acceleration), 45) if far_travel else None,
                )
                note_parts.append(f"approaching Z={ax_z.logical_ticks_to_deg(applied):+.2f}°{' (fast)' if far_travel else ''}")

            self._log("ok", " · ".join(note_parts))
            x_min_swap = self._calibration.get("x_swap_min_deg")
            if (
                target_objective in ("40x", "100x")
                and x_min_swap is not None
                and self._connected
                and self._axes["X"].online
                and self._axes["X"].position_deg < float(x_min_swap) - 0.5
            ):
                self._log(
                    "warn",
                    f"X={self._axes['X'].position_deg:+.1f}° is below {target_objective} rotation min X ({float(x_min_swap):+.1f}°) — click Swap Retract before spinning turret!",
                )
        self._notify()
        return self.get_status()

    def stream_delta_deg(
        self,
        dx_deg: float = 0.0,
        dy_deg: float = 0.0,
        dz_deg: float = 0.0,
        allow_z_channel_clamp: bool = True,
    ) -> dict[str, bool]:
        """High-rate synchronized XYZ relative step for 30-60 Hz visual servoing.

        Uses GroupSyncWrite when available, strictly enforces global soft limits + active-objective
        XY funnel bounds + Z coverslip crash ceiling + Z fluid-channel bounds.
        """
        deltas = {"X": float(dx_deg), "Y": float(dy_deg), "Z": float(dz_deg)}
        sent: dict[str, bool] = {"X": False, "Y": False, "Z": False}

        with self._lock:
            if not self._connected:
                return sent

            raw_commands: list[tuple[AxisState, int, int]] = []
            for name in AXIS_ORDER:
                d_deg = deltas[name]
                if abs(d_deg) < 1e-4:
                    continue
                ax = self._axes[name]
                if not ax.online or ax.hw_error != 0:
                    continue
                target_logical = ax.logical_ticks + ax.deg_to_logical_ticks(d_deg)

                # Enforce intersection of global limits + active objective funnel / coverslip ceiling / Z channel
                eff_min, eff_max, _rmin, _rmax = self._effective_limits_locked(
                    ax, enforce_z_channel=(name == "Z" and allow_z_channel_clamp)
                )
                if eff_min is not None:
                    target_logical = max(eff_min, target_logical)
                if eff_max is not None:
                    target_logical = min(eff_max, target_logical)

                # Skip 0-tick no-op commands (sub-tick deltas or clamped at soft limit) so we NEVER
                # raise phantom `moving=True` / `XY-JOG` suppression on a stationary stage!
                if abs(target_logical - ax.logical_ticks) < 1:
                    continue

                raw_goal = ax.logical_to_raw_goal(target_logical)
                raw_goal = max(EXTENDED_POS_MIN, min(EXTENDED_POS_MAX, raw_goal))

                if not ax.torque_enabled:
                    cur_raw = to_signed32(self._read4_locked(ax.servo_id, ADDR_PRESENT_POSITION))
                    ax.raw_position = cur_raw
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, cur_raw)
                    self._write1_locked(ax.servo_id, ADDR_TORQUE_ENABLE, 1)
                    ax.torque_enabled = True

                raw_commands.append((ax, target_logical, raw_goal))

            if not raw_commands:
                return sent

            # ALWAYS prefer GroupSyncWrite.txPacket() for 1, 2, or 3 axes (0.3 ms fire-and-forget,
            # ZERO RX timeout wait — completely eliminates 1.44s single-axis Z-chase serial stalls!)
            if self._use_group_sync and self._sync_write_goal is not None and len(raw_commands) >= 1:
                self._reset_port_busy_locked(self._port_handler)
                sw = self._sync_write_goal
                sw.clearParam()
                for ax, target_logical, raw_goal in raw_commands:
                    u32 = to_unsigned32(raw_goal)
                    param = [u32 & 0xFF, (u32 >> 8) & 0xFF, (u32 >> 16) & 0xFF, (u32 >> 24) & 0xFF]
                    sw.addParam(ax.servo_id, param)
                try:
                    comm = sw.txPacket()
                except Exception:
                    comm = -1
                finally:
                    self._reset_port_busy_locked(self._port_handler)
                if comm == COMM_SUCCESS:
                    for ax, target_logical, _raw_goal in raw_commands:
                        ax.goal_logical_ticks = target_logical
                        ax.moving = True
                        sent[ax.name] = True
                    self._refresh_snapshots_locked()
                    return sent

            # Fallback / mock handler write
            for ax, target_logical, raw_goal in raw_commands:
                try:
                    self._write4_locked(ax.servo_id, ADDR_GOAL_POSITION, raw_goal)
                    ax.goal_logical_ticks = target_logical
                    ax.moving = True
                    sent[ax.name] = True
                except StageConnectionError:
                    pass
            self._refresh_snapshots_locked()
        return sent

    # ------------------------------------------------------------------
    # Status snapshot
    # ------------------------------------------------------------------
    def _build_status_locked(self) -> dict:
        axes_list = []
        for name in AXIS_ORDER:
            ax = self._axes[name]
            d = ax.to_status_dict()
            eff_min, eff_max, r_min, r_max = self._effective_limits_locked(ax, enforce_z_channel=False)
            d["effective_min_deg"] = ax.logical_ticks_to_deg(eff_min) if eff_min is not None else None
            d["effective_max_deg"] = ax.logical_ticks_to_deg(eff_max) if eff_max is not None else None
            d["objective_limited"] = bool(r_min != "soft min" or r_max != "soft max")
            axes_list.append(d)
        online_count = sum(1 for a in axes_list if a["online"])
        any_moving = any(a["moving"] for a in axes_list)
        any_torque = any(a["torque_enabled"] for a in axes_list)
        voltages = [a["voltage_v"] for a in axes_list if a["online"] and a["voltage_v"] > 0]
        temps = [a["temp_c"] for a in axes_list if a["online"] and a["temp_c"] > 0]

        return {
            "connected": self._connected,
            "port": self._port,
            "baudrate": self._baudrate,
            "supported_bauds": list(SUPPORTED_BAUDS),
            "online_count": online_count,
            "total_axes": len(AXIS_ORDER),
            "any_moving": any_moving,
            "any_torque": any_torque,
            "crash_guard": {
                "enabled": self._crash_guard_enabled,
                "load_threshold_pct": self._crash_load_pct,
                "z_load_threshold_pct": self._z_crash_load_pct,
                "pwm_cap": self._normal_pwm_cap,
                "z_pwm_cap": self._z_pwm_cap,
                "seeking_axis": self._seeking_axis,
            },
            "bus_voltage_v": round(sum(voltages) / len(voltages), 1) if voltages else None,
            "max_temp_c": max(temps) if temps else None,
            "axes": axes_list,
            "calibration": json.loads(json.dumps(self._calibration)),
            "last_scan": list(self._last_scan),
            "last_error": self._last_error,
            "events": [e.to_dict() for e in self._events],
        }

    def get_status(self) -> dict:
        """Non-blocking status snapshot — never freezes FastAPI's asyncio event loop during RS-485 I/O."""
        if self._lock.acquire(blocking=False):
            try:
                snap = self._build_status_locked()
            finally:
                self._lock.release()
            with self._snap_lock:
                self._snap_status = snap
            return snap
        with self._snap_lock:
            if self._snap_status is not None:
                return self._snap_status
        with self._lock:
            snap = self._build_status_locked()
        with self._snap_lock:
            self._snap_status = snap
        return snap
