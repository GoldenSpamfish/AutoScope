"""USB Microscope Camera capture & MJPEG streaming module (OpenCV + Windows enumeration)."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import cv2

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:  # pragma: no cover
    enumerate_cameras = None


INTEGRATED_KEYWORDS = ("integrated", "built-in", "facetime", "ir camera", "studio effects")


def _is_external_camera(name: str) -> bool:
    low = (name or "").lower()
    return not any(k in low for k in INTEGRATED_KEYWORDS)


def list_cameras() -> list[dict]:
    """Enumerate available cameras with friendly names, prioritizing external USB cameras."""
    cameras: list[dict] = []
    if enumerate_cameras is not None:
        try:
            seen_paths: set[str] = set()
            for info in enumerate_cameras(cv2.CAP_DSHOW):
                path = getattr(info, "path", "") or f"idx:{info.index}"
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                name = info.name or f"Camera {info.index}"
                cameras.append(
                    {
                        "index": int(info.index),
                        "name": name,
                        "vid": f"{info.vid:04X}" if getattr(info, "vid", None) else None,
                        "pid": f"{info.pid:04X}" if getattr(info, "pid", None) else None,
                        "is_external": _is_external_camera(name),
                    }
                )
        except Exception:
            pass

    if not cameras:
        # Fallback: report indices 0..2 if enumerator is unavailable
        for idx in range(3):
            cameras.append(
                {
                    "index": idx,
                    "name": f"Camera {idx}",
                    "vid": None,
                    "pid": None,
                    "is_external": idx > 0,
                }
            )

    cameras.sort(key=lambda c: (not c["is_external"], c["index"]))
    return cameras


class CameraController:
    """Thread-safe OpenCV camera capture with shared MJPEG frame buffer."""

    def __init__(self, jpeg_quality: int = 85) -> None:
        self.jpeg_quality = jpeg_quality
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)

        self._cap: Optional[cv2.VideoCapture] = None
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._streaming: bool = False
        self._index: Optional[int] = None
        self._name: Optional[str] = None
        self._backend_name: Optional[str] = None
        self._width: int = 0
        self._height: int = 0
        self._fps: float = 0.0
        self._frame_seq: int = 0
        self._latest_jpeg: Optional[bytes] = None
        self._last_error: Optional[str] = None

    def _pick_default_camera(self) -> tuple[int, str]:
        cams = list_cameras()
        if not cams:
            return 0, "Camera 0"
        return cams[0]["index"], cams[0]["name"]

    def _open_capture(
        self, index: int, width: Optional[int], height: Optional[int]
    ) -> tuple[Optional[cv2.VideoCapture], Optional[str]]:
        for backend_name, backend in (
            ("DSHOW", cv2.CAP_DSHOW),
            ("MSMF", cv2.CAP_MSMF),
            ("ANY", cv2.CAP_ANY),
        ):
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            # Prefer MJPG for higher USB webcam frame rates & resolutions
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # Verify we can actually read a frame
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                enc_ok, buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                )
                with self._lock:
                    self._width = int(w)
                    self._height = int(h)
                    if enc_ok:
                        self._latest_jpeg = buf.tobytes()
                        self._frame_seq += 1
                return cap, backend_name

            cap.release()
        return None, None

    def start(
        self,
        index: Optional[int] = None,
        width: Optional[int] = 1280,
        height: Optional[int] = 720,
    ) -> dict:
        self.stop()

        cams = list_cameras()
        if index is None:
            cam_index, cam_name = self._pick_default_camera()
        else:
            cam_index = int(index)
            match = next((c for c in cams if c["index"] == cam_index), None)
            cam_name = match["name"] if match else f"Camera {cam_index}"

        cap, backend_name = self._open_capture(cam_index, width, height)
        if cap is None:
            with self._lock:
                self._streaming = False
                self._index = cam_index
                self._name = cam_name
                self._last_error = (
                    f"Could not open '{cam_name}' (index {cam_index}) from Python OpenCV. "
                    "Windows may be blocking desktop-app camera access (E_ACCESSDENIED) or "
                    "another app is using it. Try 'Browser (Direct)' mode or check Windows "
                    "Settings → Privacy & security → Camera."
                )
            raise RuntimeError(self._last_error)

        with self._lock:
            self._cap = cap
            self._index = cam_index
            self._name = cam_name
            self._backend_name = backend_name
            self._streaming = True
            self._last_error = None
            self._stop_event.clear()

            worker = threading.Thread(
                target=self._capture_loop,
                name=f"camera-capture-{cam_index}",
                daemon=True,
            )
            self._worker = worker
            worker.start()

        return self.get_status()

    def _capture_loop(self) -> None:
        frame_times: deque[float] = deque(maxlen=24)
        consecutive_failures = 0

        try:
            while not self._stop_event.is_set():
                cap = self._cap
                if cap is None or not cap.isOpened():
                    break

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 15:
                        with self._lock:
                            self._last_error = "Camera stream interrupted (no frames received)."
                        break
                    time.sleep(0.03)
                    continue

                consecutive_failures = 0
                now = time.monotonic()
                frame_times.append(now)
                fps = 0.0
                if len(frame_times) >= 2:
                    dt = frame_times[-1] - frame_times[0]
                    if dt > 0:
                        fps = (len(frame_times) - 1) / dt

                h, w = frame.shape[:2]
                enc_ok, buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                )
                if enc_ok:
                    jpeg_bytes = buf.tobytes()
                    with self._frame_cond:
                        self._width = int(w)
                        self._height = int(h)
                        self._fps = fps
                        self._latest_jpeg = jpeg_bytes
                        self._frame_seq += 1
                        self._frame_cond.notify_all()
        finally:
            with self._frame_cond:
                self._streaming = False
                self._fps = 0.0
                if self._cap is not None:
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = None
                self._frame_cond.notify_all()

    def stop(self) -> dict:
        worker: Optional[threading.Thread] = None
        with self._lock:
            self._stop_event.set()
            worker = self._worker
            self._worker = None

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)

        with self._frame_cond:
            self._streaming = False
            self._fps = 0.0
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._frame_cond.notify_all()

        return self.get_status()

    def shutdown(self) -> None:
        try:
            self.stop()
        except Exception:
            pass

    def wait_for_frame(self, last_seq: int, timeout_s: float = 1.0) -> tuple[int, Optional[bytes]]:
        with self._frame_cond:
            if self._frame_seq == last_seq and self._streaming:
                self._frame_cond.wait(timeout=timeout_s)
            return self._frame_seq, self._latest_jpeg

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_status(self) -> dict:
        with self._lock:
            return {
                "streaming": self._streaming,
                "index": self._index,
                "name": self._name,
                "backend": self._backend_name,
                "width": self._width,
                "height": self._height,
                "fps": round(self._fps, 1),
                "frame_seq": self._frame_seq,
                "last_error": self._last_error,
            }
