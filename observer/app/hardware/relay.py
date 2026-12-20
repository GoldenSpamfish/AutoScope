"""DSD TECH SH-UR01A USB Relay driver & timed Slide Clear pump controller.

Protocol verified live on hardware (Silicon Labs CP2102N, 9600 8N1):
  TX: AT\\r\\n        -> RX: OK\\n
  TX: AT+CH1=?\\r\\n  -> RX: OK+CH1=0\\n | OK+CH1=1\\n
  TX: AT+CH1=1\\r\\n  -> RX: OK+CH1=1\\n  (relay energized / NO closed)
  TX: AT+CH1=0\\r\\n  -> RX: OK+CH1=0\\n  (relay de-energized / NO open)
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import serial
from serial.tools import list_ports

SILABS_VID = 0x10C4
CP210X_PID = 0xEA60
FTDI_VID = 0x0403
DEFAULT_BAUD = 9600
MIN_DURATION_S = 0.1
# Hard big-slide seal protection: never clear >10.0s per run, >3x/hr, and capped daily (default 12/24h)!
MAX_DURATION_S = 10.0
MAX_CLEARS_PER_HOUR = 3
CLEAR_RATE_WINDOW_S = 3600.0
CLEAR_DAILY_WINDOW_S = 86400.0
DEFAULT_MAX_CLEARS_PER_DAY = 12
DEFAULT_PUMP_HISTORY_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "pump_clear_history.json"


def list_serial_ports() -> list[dict]:
    """Return available serial ports, tagging CP210x (relay) and FTDI (U2D2) adapters."""
    results = []
    for p in list_ports.comports():
        desc_low = (p.description or "").lower()
        mfg_low = (getattr(p, "manufacturer", None) or "").lower()
        is_cp210x = (p.vid == SILABS_VID and p.pid == CP210X_PID) or ("cp210" in desc_low)
        is_ftdi = (p.vid == FTDI_VID) or ("ftdi" in mfg_low) or ("u2d2" in desc_low)
        results.append(
            {
                "device": p.device,
                "description": p.description or p.device,
                "hwid": p.hwid or "",
                "vid": f"{p.vid:04X}" if p.vid is not None else None,
                "pid": f"{p.pid:04X}" if p.pid is not None else None,
                "is_cp210x": is_cp210x,
                "is_ftdi": is_ftdi,
            }
        )
    results.sort(key=lambda item: (not item["is_cp210x"], not item["is_ftdi"], item["device"]))
    return results


@dataclass
class RelayEvent:
    timestamp: str
    level: str  # "info" | "ok" | "warn" | "error"
    message: str

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "message": self.message,
        }


class RelayBusyError(RuntimeError):
    """Raised when attempting to start a slide clear while one is already active."""


class RelayConnectionError(RuntimeError):
    """Raised when the USB relay cannot be reached or fails verification."""


class RelayRateLimitError(RuntimeError):
    """Raised when slide clearing would exceed the hourly leak-safety limit."""


class SHUR01AController:
    """Thread-safe controller for the DSD TECH SH-UR01A peristaltic pump relay."""

    def __init__(
        self,
        baudrate: int = DEFAULT_BAUD,
        history_path: Optional[Path] = DEFAULT_PUMP_HISTORY_PATH,
        max_clears_per_hour: int = MAX_CLEARS_PER_HOUR,
        max_clears_per_day: int = DEFAULT_MAX_CLEARS_PER_DAY,
        wall_time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.baudrate = baudrate
        self._lock = threading.RLock()
        self._ser: Optional[serial.Serial] = None
        self._port: Optional[str] = None
        self._relay_on: bool = False
        self._last_error: Optional[str] = None

        # Timed clear state & rolling hourly/daily slide-seal leak guard
        self._running: bool = False
        self._duration_s: float = 0.0
        self._started_mono: float = 0.0
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._history_path = history_path
        self._max_clears_per_hour = max(1, int(max_clears_per_hour))
        self._max_clears_per_day = max(0, min(24, int(max_clears_per_day)))
        self._wall_time = wall_time_fn
        self._clear_timestamps: list[float] = self._load_clear_history()

        # Event history & change subscribers
        self._events: deque[RelayEvent] = deque(maxlen=40)
        self._subscribers: set[Callable[[], None]] = set()

    # ------------------------------------------------------------------
    # Observer / event helpers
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
            self._events.appendleft(RelayEvent(timestamp=ts, level=level, message=message))

    # ------------------------------------------------------------------
    # Low-level serial communication
    # ------------------------------------------------------------------
    def _send_command_locked(self, cmd: str, timeout_s: float = 0.6) -> str:
        if self._ser is None or not self._ser.is_open:
            raise RelayConnectionError("USB relay is not connected.")

        try:
            self._ser.reset_input_buffer()
            self._ser.write(f"{cmd}\r\n".encode("ascii"))
            self._ser.flush()

            deadline = time.monotonic() + timeout_s
            buf = bytearray()
            while time.monotonic() < deadline:
                chunk = self._ser.read(self._ser.in_waiting or 1)
                if chunk:
                    buf.extend(chunk)
                    if b"\n" in buf:
                        break
                else:
                    if buf:
                        break
            return buf.decode("ascii", errors="replace").strip()
        except serial.SerialException as exc:
            self._handle_serial_drop_locked(str(exc))
            raise RelayConnectionError(f"Serial communication error: {exc}") from exc

    def _handle_serial_drop_locked(self, reason: str) -> None:
        self._last_error = reason
        self._relay_on = False
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        self._log("error", f"Connection lost: {reason}")

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def auto_detect_port(self) -> Optional[str]:
        ports = list_serial_ports()
        for p in ports:
            if p["is_cp210x"]:
                return p["device"]
        return None

    def connect(self, port: Optional[str] = None) -> dict:
        with self._lock:
            target = port or self.auto_detect_port()
            if not target:
                self._last_error = "No CP210x USB relay detected."
                self._log("warn", self._last_error)
                self._notify()
                raise RelayConnectionError(self._last_error)

            # Close any existing handle before reconnecting
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None

            try:
                ser = serial.Serial(
                    port=target,
                    baudrate=self.baudrate,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0.3,
                    write_timeout=0.5,
                    dsrdtr=False,
                    rtscts=False,
                )
            except serial.SerialException as exc:
                self._last_error = f"Could not open {target}: {exc}"
                self._log("error", self._last_error)
                self._notify()
                raise RelayConnectionError(self._last_error) from exc

            self._ser = ser
            self._port = target
            time.sleep(0.08)

            # Verify handshake
            ping = self._send_command_locked("AT")
            if "OK" not in ping:
                self._handle_serial_drop_locked(
                    f"Device on {target} did not respond to AT (got {ping!r})"
                )
                self._notify()
                raise RelayConnectionError(self._last_error or "Relay handshake failed.")

            # Query current channel state
            state_resp = self._send_command_locked("AT+CH1=?")
            if "OK+CH1=1" in state_resp:
                self._relay_on = True
            elif "OK+CH1=0" in state_resp:
                self._relay_on = False
            else:
                # Ensure known safe OFF state if query reply was unexpected
                self._send_command_locked("AT+CH1=0")
                self._relay_on = False

            self._last_error = None
            self._log(
                "ok",
                f"Connected to SH-UR01A on {target} ({self.baudrate} baud) — {state_resp or ping}",
            )

        self._notify()
        return self.get_status()

    def disconnect(self) -> dict:
        self.stop(quiet_if_idle=True)
        with self._lock:
            port = self._port
            if self._ser is not None:
                try:
                    if self._ser.is_open:
                        self._send_command_locked("AT+CH1=0")
                except Exception:
                    pass
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
            self._relay_on = False
            if port:
                self._log("info", f"Disconnected from {port}")
        self._notify()
        return self.get_status()

    # ------------------------------------------------------------------
    # Relay & timed Slide Clear operations
    # ------------------------------------------------------------------
    def _set_channel_locked(self, on: bool) -> str:
        expected = "OK+CH1=1" if on else "OK+CH1=0"
        cmd = "AT+CH1=1" if on else "AT+CH1=0"
        resp = self._send_command_locked(cmd)
        if expected not in resp:
            raise RelayConnectionError(f"Unexpected response to {cmd}: {resp!r}")
        self._relay_on = on
        self._last_error = None
        return resp

    def set_max_clears_per_day(self, n: int) -> int:
        """Configure the rolling 24-hour pump cap (clamped 0..24; 0 disables pumping)."""
        with self._lock:
            self._max_clears_per_day = max(0, min(24, int(n)))
            val = self._max_clears_per_day
            self._log("info", f"Pump daily cap updated -> {val}/24h")
        self._notify()
        return val

    def _load_clear_history(self) -> list[float]:
        if self._history_path is None:
            return []
        try:
            if self._history_path.exists():
                raw = json.loads(self._history_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    now_t = float(self._wall_time())
                    return [float(x) for x in raw if (now_t - float(x)) < CLEAR_DAILY_WINDOW_S]
        except Exception:
            pass
        return []

    def _save_clear_history_locked(self) -> None:
        if self._history_path is None:
            return
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            self._history_path.write_text(json.dumps(self._clear_timestamps, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _prune_clear_history_locked(self, now_t: float) -> list[float]:
        self._clear_timestamps = [t for t in self._clear_timestamps if (now_t - t) < CLEAR_DAILY_WINDOW_S]
        return [t for t in self._clear_timestamps if (now_t - t) < CLEAR_RATE_WINDOW_S]

    def start_slide_clear(self, duration_s: float) -> dict:
        if duration_s < MIN_DURATION_S or duration_s > MAX_DURATION_S:
            raise ValueError(
                f"Slide-seal safety limit: duration must be between {MIN_DURATION_S} and {MAX_DURATION_S} seconds."
            )

        with self._lock:
            if self._running:
                raise RelayBusyError("A slide clear cycle is already running.")

            now_t = float(self._wall_time())
            recent = self._prune_clear_history_locked(now_t)
            if len(recent) >= self._max_clears_per_hour:
                wait_s = max(1.0, CLEAR_RATE_WINDOW_S - (now_t - recent[0]))
                msg = (
                    f"Slide-seal leak guard: {len(recent)}/{self._max_clears_per_hour} clears already ran "
                    f"in the last 60 min — next clear allowed in {wait_s / 60.0:.1f} min."
                )
                self._log("warn", msg)
                raise RelayRateLimitError(msg)

            recent_day = self._clear_timestamps
            if len(recent_day) >= self._max_clears_per_day:
                if self._max_clears_per_day == 0:
                    msg = "Daily pump cap set to 0 (disabled)"
                else:
                    wait_s = max(1.0, CLEAR_DAILY_WINDOW_S - (now_t - recent_day[0]))
                    msg = (
                        f"Daily leak-safety cap reached: {len(recent_day)}/{self._max_clears_per_day} clears "
                        f"in last 24h — next clear allowed in {wait_s / 3600.0:.1f} h."
                    )
                self._log("warn", msg)
                raise RelayRateLimitError(msg)

            if self._ser is None or not self._ser.is_open:
                self.connect(self._port)

            resp = self._set_channel_locked(True)
            self._running = True
            self._duration_s = float(duration_s)
            self._started_mono = time.monotonic()
            self._cancel_event.clear()
            self._clear_timestamps.append(now_t)
            self._save_clear_history_locked()
            self._log(
                "ok",
                f"Slide clear started ({duration_s:.1f}s, {len(self._clear_timestamps)}/{self._max_clears_per_hour} this hr) → {resp}",
            )

            worker = threading.Thread(
                target=self._run_clear_timer,
                args=(self._duration_s, self._started_mono),
                name="slide-clear-timer",
                daemon=True,
            )
            self._worker = worker
            worker.start()

        self._notify()
        return self.get_status()

    def _run_clear_timer(self, duration_s: float, started_mono: float) -> None:
        target_end = started_mono + duration_s
        aborted = False
        try:
            while True:
                remaining = target_end - time.monotonic()
                if remaining <= 0:
                    break
                if self._cancel_event.wait(min(0.1, remaining)):
                    aborted = True
                    break
                self._notify()
        finally:
            elapsed = max(0.0, time.monotonic() - started_mono)
            with self._lock:
                self._running = False
                self._duration_s = 0.0
                self._started_mono = 0.0
                try:
                    if self._ser is not None and self._ser.is_open:
                        resp = self._set_channel_locked(False)
                        if aborted:
                            self._log(
                                "warn",
                                f"Slide clear stopped early after {elapsed:.1f}s → {resp}",
                            )
                        else:
                            self._log(
                                "ok",
                                f"Slide clear complete ({elapsed:.1f}s) → {resp}",
                            )
                    else:
                        self._relay_on = False
                except Exception as exc:
                    self._last_error = str(exc)
                    self._log("error", f"Failed to turn relay OFF: {exc}")
            self._notify()

    def stop(self, quiet_if_idle: bool = False) -> dict:
        """Immediately abort any active clear cycle and force relay OFF."""
        worker: Optional[threading.Thread] = None
        was_running = False
        with self._lock:
            was_running = self._running
            if was_running:
                self._cancel_event.set()
                worker = self._worker

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1.5)

        with self._lock:
            # Belt-and-suspenders: always issue explicit OFF when connected
            if self._ser is not None and self._ser.is_open:
                try:
                    resp = self._set_channel_locked(False)
                    if not was_running and not quiet_if_idle:
                        self._log("info", f"Manual pump OFF verified → {resp}")
                except Exception as exc:
                    self._last_error = str(exc)
                    self._log("error", f"Stop command failed: {exc}")
            elif not was_running and not quiet_if_idle:
                self._log("warn", "Stop requested while relay is disconnected.")

        self._notify()
        return self.get_status()

    def shutdown(self) -> None:
        """Failsafe cleanup on server exit: ensure relay is turned OFF."""
        try:
            self.disconnect()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Status snapshot
    # ------------------------------------------------------------------
    def get_status(self) -> dict:
        with self._lock:
            connected = self._ser is not None and self._ser.is_open
            running = self._running
            duration_s = self._duration_s
            if running and duration_s > 0:
                elapsed_s = min(duration_s, max(0.0, time.monotonic() - self._started_mono))
                remaining_s = max(0.0, duration_s - elapsed_s)
                progress = min(1.0, elapsed_s / duration_s)
            else:
                elapsed_s = 0.0
                remaining_s = 0.0
                progress = 0.0

            recent_clears = self._prune_clear_history_locked(float(self._wall_time()))
            return {
                "device_model": "DSD TECH SH-UR01A",
                "connected": connected,
                "port": self._port,
                "baudrate": self.baudrate,
                "relay_on": self._relay_on,
                "running": running,
                "duration_s": round(duration_s, 2),
                "elapsed_s": round(elapsed_s, 2),
                "remaining_s": round(remaining_s, 2),
                "progress": round(progress, 4),
                "max_duration_s": MAX_DURATION_S,
                "clears_last_hour": len(recent_clears),
                "max_clears_per_hour": self._max_clears_per_hour,
                "clears_last_24h": len(self._clear_timestamps),
                "max_clears_per_day": self._max_clears_per_day,
                "last_error": self._last_error,
                "events": [e.to_dict() for e in self._events],
            }
