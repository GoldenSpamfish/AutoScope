"""External watchdog supervisor for 2-week unattended AutoScope runs.

Launches `run.py`, polls live camera/stage/vision health endpoints on :8000, and
restarts the server cleanly on process exit, repeated HTTP unreachability, or a
frozen camera frame sequence (>180s).
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

OBSERVER_DIR = Path(__file__).resolve().parent
DATA_DIR = OBSERVER_DIR / "data"
DEFAULT_LOG_PATH = DATA_DIR / "watchdog.log"


class WatchdogHealthTracker:
    """Tracks HTTP availability and camera frame-sequence progression across poll intervals."""

    def __init__(self, *, max_http_failures: int = 3, max_freeze_s: float = 180.0) -> None:
        self.max_http_failures = max(1, int(max_http_failures))
        self.max_freeze_s = max(10.0, float(max_freeze_s))
        self.consec_http_failures: int = 0
        self.last_frame_seq: Optional[int] = None
        self.last_seq_change_mono: Optional[float] = None

    def reset(self) -> None:
        self.consec_http_failures = 0
        self.last_frame_seq = None
        self.last_seq_change_mono = None

    def evaluate(
        self,
        now_mono: float,
        *,
        http_ok: bool,
        frame_seq: Optional[int] = None,
        streaming: bool = False,
    ) -> tuple[bool, str]:
        if not http_ok:
            self.consec_http_failures += 1
            if self.consec_http_failures >= self.max_http_failures:
                return (False, f"http_unreachable_{self.consec_http_failures}")
            return (True, f"http_retry_{self.consec_http_failures}")

        self.consec_http_failures = 0
        if frame_seq is not None:
            seq_i = int(frame_seq)
            if self.last_frame_seq is None or seq_i != self.last_frame_seq:
                self.last_frame_seq = seq_i
                self.last_seq_change_mono = float(now_mono)
            elif streaming and self.last_seq_change_mono is not None:
                frozen_s = float(now_mono) - self.last_seq_change_mono
                if frozen_s >= self.max_freeze_s:
                    return (False, f"camera_frame_seq_frozen_{int(frozen_s)}s")
        return (True, "healthy")


def probe_server_health(base_url: str, timeout_s: float = 6.0) -> dict:
    """Query camera, stage, and vision endpoints cleanly; return compact snapshot."""
    def _get(path: str) -> dict:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}{path}", timeout=timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    cam = _get("/api/camera/status")
    st = _get("/api/stage/status")
    vis = _get("/api/vision/status")
    return {
        "http_ok": True,
        "streaming": bool(cam.get("streaming")),
        "frame_seq": cam.get("frame_seq"),
        "fps": cam.get("fps"),
        "online_count": st.get("online_count"),
        "max_temp_c": st.get("max_temp_c"),
        "mode": vis.get("mode"),
        "auto_state": vis.get("auto_state"),
        "longrun": vis.get("longrun"),
    }


def _configure_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("autoscope.watchdog")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    rfh = logging.handlers.RotatingFileHandler(str(log_path), maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    rfh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(rfh)
    logger.addHandler(sh)
    return logger


def _stop_child(proc: Optional[subprocess.Popen], logger: logging.Logger) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception as exc:
            logger.warning("Failed forcing child termination: %s", exc)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AutoScope 2-week process & hang watchdog supervisor")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--poll-s", type=float, default=45.0)
    ap.add_argument("--freeze-s", type=float, default=180.0)
    ap.add_argument("--max-http-fail", type=int, default=3)
    ap.add_argument("--log-path", default=str(DEFAULT_LOG_PATH))
    ap.add_argument("--check-once", action="store_true", help="Probe health once and exit cleanly")
    ap.add_argument("--dry-run", action="store_true", help="Validate config without launching run.py")
    args = ap.parse_args(argv)

    logger = _configure_logger(Path(args.log_path))
    try:
        if args.check_once:
            try:
                snap = probe_server_health(args.base_url)
                logger.info("Check-once OK: %s", json.dumps(snap))
                return 0
            except Exception as exc:
                logger.error("Check-once failed: %s", exc)
                return 1

        if args.dry_run:
            logger.info("Dry-run OK: observer=%s poll=%.1fs freeze=%.1fs", OBSERVER_DIR, args.poll_s, args.freeze_s)
            return 0

        venv_py = OBSERVER_DIR / ".venv" / "Scripts" / "python.exe"
        py_exe = str(venv_py if venv_py.exists() else Path(sys.executable))
        run_py = OBSERVER_DIR / "run.py"
        tracker = WatchdogHealthTracker(max_http_failures=args.max_http_fail, max_freeze_s=args.freeze_s)
        proc: Optional[subprocess.Popen] = None
        backoff_s = 5.0
        startup_grace_until = 0.0

        try:
            while True:
                if proc is None or proc.poll() is not None:
                    code = proc.poll() if proc is not None else None
                    if code is not None:
                        logger.warning("run.py exited with code %s — restarting in %.0fs", code, backoff_s)
                        time.sleep(backoff_s)
                        backoff_s = min(60.0, backoff_s * 2.0)
                    else:
                        logger.info("Starting AutoScope server: %s %s", py_exe, run_py)
                    tracker.reset()
                    proc = subprocess.Popen([py_exe, str(run_py)], cwd=str(OBSERVER_DIR))
                    startup_grace_until = time.monotonic() + 30.0

                time.sleep(max(5.0, float(args.poll_s)))
                now_m = time.monotonic()
                if proc.poll() is not None:
                    continue
                if now_m < startup_grace_until:
                    continue

                try:
                    snap = probe_server_health(args.base_url)
                    ok, reason = tracker.evaluate(
                        now_m,
                        http_ok=True,
                        frame_seq=snap.get("frame_seq"),
                        streaming=bool(snap.get("streaming")),
                    )
                    if ok:
                        backoff_s = 5.0
                        logger.info(
                            "OK frame_seq=%s online=%s/3 max_t=%s mode=%s state=%s",
                            snap.get("frame_seq"),
                            snap.get("online_count"),
                            snap.get("max_temp_c"),
                            snap.get("mode"),
                            snap.get("auto_state"),
                        )
                    else:
                        logger.error("Restarting hung server (%s)", reason)
                        _stop_child(proc, logger)
                        proc = None
                except Exception as exc:
                    ok, reason = tracker.evaluate(now_m, http_ok=False)
                    logger.warning("Health probe error (%s): %s", reason, exc)
                    if not ok:
                        logger.error("Restarting unresponsive server (%s)", reason)
                        _stop_child(proc, logger)
                        proc = None
        except KeyboardInterrupt:
            logger.info("Watchdog interrupted — shutting down child server cleanly.")
            _stop_child(proc, logger)
            return 0
    finally:
        for h in list(logger.handlers):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
            logger.removeHandler(h)


if __name__ == "__main__":
    raise SystemExit(main())
