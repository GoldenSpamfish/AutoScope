"""USB Microscope Camera capture, shared BGR ring buffer & MJPEG streaming module."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional

import cv2
import numpy as np

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:  # pragma: no cover
    enumerate_cameras = None

_dshow_lock = threading.Lock()
_cached_cameras: list[dict] = []
_cached_cameras_mono: float = 0.0


DEPRIORITIZED_KEYWORDS = (
    "integrated",
    "built-in",
    "facetime",
    "ir camera",
    "studio effects",
    "virtual",
    "obs ",
    "obs-",
    "snap camera",
)


def _is_external_camera(name: str) -> bool:
    low = (name or "").lower()
    return not any(k in low for k in DEPRIORITIZED_KEYWORDS)


def list_cameras() -> list[dict]:
    """Enumerate available cameras with friendly names, prioritizing physical external USB cameras."""
    global _cached_cameras, _cached_cameras_mono
    now = time.monotonic()
    with _dshow_lock:
        if _cached_cameras and (now - _cached_cameras_mono) < 3.0:
            return list(_cached_cameras)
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
                    has_usb_vid = bool(getattr(info, "vid", None))
                    cameras.append(
                        {
                            "index": int(info.index),
                            "name": name,
                            "vid": f"{info.vid:04X}" if has_usb_vid else None,
                            "pid": f"{info.pid:04X}" if getattr(info, "pid", None) else None,
                            "is_external": _is_external_camera(name) and (has_usb_vid or "virtual" not in name.lower()),
                        }
                    )
            except Exception:
                pass
        if cameras:
            _cached_cameras = list(cameras)
            _cached_cameras_mono = time.monotonic()

    if not cameras:
        for idx in range(3):
            cameras.append(
                {
                    "index": idx,
                    "name": f"Camera {idx}",
                    "vid": None,
                    "pid": None,
                    "is_external": idx == 0,
                }
            )

    cameras.sort(key=lambda c: (not c["is_external"], c["vid"] is None, c["index"]))
    return cameras


class CameraController:
    """Thread-safe OpenCV camera capture with shared BGR buffer, pre-roll ring, and overlay hook."""

    def __init__(self, jpeg_quality: int = 85, preroll_frames: int = 120) -> None:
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
        self._req_width: Optional[int] = None
        self._req_height: Optional[int] = None
        self._zero_frame_recoveries: int = 0
        self._width: int = 0
        self._height: int = 0
        self._fps: float = 0.0
        self._frame_seq: int = 0
        self._latest_ts: float = 0.0
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_overlay_jpeg: Optional[bytes] = None
        self._latest_public_cv_bgr: Optional[np.ndarray] = None
        self._latest_public_clean_bgr: Optional[np.ndarray] = None
        self._public_jpeg_cache: dict[bool, tuple[int, Optional[bytes]]] = {
            True: (-1, None),
            False: (-1, None),
        }
        self._preroll: deque[tuple[float, bytes]] = deque(maxlen=preroll_frames)
        self._preroll_bgr: deque[tuple[float, np.ndarray]] = deque(maxlen=min(75, max(24, preroll_frames)))
        self._overlay_renderer: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self._exposure_mode: str = "auto"
        self._pending_exposure_mode: Optional[str] = None
        self._last_error: Optional[str] = None

    def set_exposure_profile(self, mode: str) -> None:
        """Queue a thread-safe UVC hardware exposure profile ('darkfield' = -7 EV / 7.8ms, 'auto' = UVC AE)."""
        clean = "darkfield" if str(mode).strip().lower() == "darkfield" else "auto"
        with self._lock:
            self._exposure_mode = clean
            self._pending_exposure_mode = clean

    @staticmethod
    def _apply_exposure_profile(cap: cv2.VideoCapture, mode: str) -> None:
        try:
            if mode == "darkfield":
                # Manual -7 EV (~7.8 ms shutter): cuts darkfield grey fog from ~140 -> ~59,
                # eliminates 255 sensor highlight blowout, reveals internal organelles & freezes fast ciliates!
                # Hardware saturation 58 (down from brightfield 78) empirically eliminates purple vacuole
                # chroma artifacts (264 -> 0 px) and lowers shadow noise while preserving MSMF Auto-WB SNR.
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, -7.0)
                cap.set(cv2.CAP_PROP_SATURATION, 58.0)
            else:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                cap.set(cv2.CAP_PROP_SATURATION, 64.0)
        except Exception:
            pass

    def set_overlay_renderer(self, fn: Optional[Callable[[np.ndarray], np.ndarray]]) -> None:
        """Attach an optional fast overlay renderer (e.g. tracking HUD) for /api/camera/stream?overlay=1."""
        with self._lock:
            self._overlay_renderer = fn

    def set_public_display_frames(
        self,
        public_cv_bgr: Optional[np.ndarray],
        clean_styled_bgr: Optional[np.ndarray],
    ) -> None:
        """Store clean styled BGR frames for the public viewing site (CV boxes without orange bar, and pure clean darkfield)."""
        with self._lock:
            self._latest_public_cv_bgr = public_cv_bgr
            self._latest_public_clean_bgr = clean_styled_bgr

    def _pick_default_camera(self) -> tuple[int, str]:
        cams = list_cameras()
        if not cams:
            return 0, "Camera 0"
        return cams[0]["index"], cams[0]["name"]

    def _open_capture(
        self, index: int, width: Optional[int], height: Optional[int]
    ) -> tuple[Optional[cv2.VideoCapture], Optional[str]]:
        with _dshow_lock:
            return self._open_capture_locked(index, width, height)

    def _open_capture_locked(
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

            # On Windows CAP_DSHOW, set MJPG + W/H without a trailing CAP_PROP_FPS call
            # (setting FPS after FOURCC resets Sunplus/UVC pins back to monochrome YUY2 @ 10 fps).
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            # Gentle hardware UVC brightness/saturation polish for brightfield only
            # (darkfield applies -7 EV + sat=58 via _apply_exposure_profile to prevent chroma blowout)
            try:
                cur_bright = float(cap.get(cv2.CAP_PROP_BRIGHTNESS))
                if -64.0 <= cur_bright < -4.0:
                    cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.0)
                if self._exposure_mode != "darkfield":
                    cur_sat = float(cap.get(cv2.CAP_PROP_SATURATION))
                    if 10.0 <= cur_sat < 74.0:
                        cap.set(cv2.CAP_PROP_SATURATION, 78.0)
            except Exception:
                pass
            if self._exposure_mode == "darkfield":
                self._apply_exposure_profile(cap, "darkfield")

            # Read a couple warm-up frames so UVC color/exposure settles
            ok, frame = False, None
            for _ in range(3):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    break
            if ok and frame is not None and frame.size > 0:
                # If DSHOW silently fell back to monochrome YUY2 (R==G==B), skip to MSMF for full color
                if backend == cv2.CAP_DSHOW and frame.ndim == 3 and frame.shape[2] == 3:
                    fc = int(cap.get(cv2.CAP_PROP_FOURCC))
                    fc_s = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4))
                    b_ch, g_ch, r_ch = cv2.split(frame)
                    is_mono = int(np.max(np.abs(r_ch.astype(np.int16) - g_ch.astype(np.int16)))) == 0
                    if fc_s != "MJPG" and is_mono:
                        cap.release()
                        continue

                h, w = frame.shape[:2]
                enc_ok, buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                )
                now = time.time()
                with self._lock:
                    self._width = int(w)
                    self._height = int(h)
                    self._latest_bgr = frame
                    self._latest_ts = now
                    if enc_ok:
                        jpeg_bytes = buf.tobytes()
                        self._latest_jpeg = jpeg_bytes
                        self._latest_overlay_jpeg = jpeg_bytes
                        self._preroll.append((now, jpeg_bytes))
                        self._frame_seq += 1
                return cap, backend_name

            cap.release()
        return None, None

    def start(
        self,
        index: Optional[int] = None,
        width: Optional[int] = 1920,
        height: Optional[int] = 1080,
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
                    "Another app/browser tab may be using it, or Windows camera privacy is blocking desktop apps."
                )
            raise RuntimeError(self._last_error)

        with self._lock:
            self._cap = cap
            self._index = cam_index
            self._name = cam_name
            self._backend_name = backend_name
            self._req_width = width
            self._req_height = height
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
        zero_frame_streak = 0
        zero_frame_start_mono = 0.0
        last_zero_reopen_mono = 0.0

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    cap = self._cap
                    pending_exp = self._pending_exposure_mode
                    self._pending_exposure_mode = None
                if cap is None or not cap.isOpened():
                    break
                if pending_exp is not None:
                    self._apply_exposure_profile(cap, pending_exp)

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
                is_all_zero = (int(frame[::16, ::16].max()) == 0) and (int(frame.max()) == 0)
                if is_all_zero:
                    now_z = time.monotonic()
                    if zero_frame_streak == 0:
                        zero_frame_start_mono = now_z
                    zero_frame_streak += 1
                    if (
                        zero_frame_streak >= 8
                        and (now_z - zero_frame_start_mono) >= 4.0
                        and (now_z - last_zero_reopen_mono) >= 20.0
                    ):
                        with self._lock:
                            cam_idx = self._index
                            req_w = self._req_width
                            req_h = self._req_height
                            self._last_error = "Camera delivered all-zero frames; auto-reopening stream."
                        try:
                            cap.release()
                        except Exception:
                            pass
                        time.sleep(0.6)
                        if self._stop_event.is_set():
                            break
                        new_cap, new_backend = self._open_capture(
                            cam_idx if cam_idx is not None else 0,
                            req_w,
                            req_h,
                        )
                        last_zero_reopen_mono = time.monotonic()
                        if new_cap is not None:
                            with self._lock:
                                self._cap = new_cap
                                self._backend_name = new_backend
                                self._last_error = None
                                self._zero_frame_recoveries += 1
                            zero_frame_streak = 0
                            continue
                        break
                    time.sleep(0.05)
                    continue
                zero_frame_streak = 0
                now_mono = time.monotonic()
                now_wall = time.time()
                frame_times.append(now_mono)
                fps = 0.0
                if len(frame_times) >= 2:
                    dt = frame_times[-1] - frame_times[0]
                    if dt > 0:
                        fps = (len(frame_times) - 1) / dt

                h, w = frame.shape[:2]
                overlay_fn = self._overlay_renderer
                overlay_jpeg: Optional[bytes] = None
                raw_jpeg: Optional[bytes] = None
                if overlay_fn is not None:
                    try:
                        annotated = overlay_fn(frame)
                        disp = annotated if annotated is not None else frame
                    except Exception:
                        disp = frame
                    ov_ok, ov_buf = cv2.imencode(
                        ".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                    )
                    if ov_ok:
                        overlay_jpeg = ov_buf.tobytes()
                else:
                    enc_ok, buf = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                    )
                    if enc_ok:
                        raw_jpeg = buf.tobytes()
                        overlay_jpeg = raw_jpeg

                # Keep clean raw HUD-free pre-roll ring at HD (<=1280px wide) so recorded documentary clips
                # never suffer HUD box burn-in or double shader enhancement during their first second!
                if w > 1280:
                    pre_h = max(90, int(round(h * 1280.0 / float(w))) & ~1)
                    raw_pre = cv2.resize(frame, (1280, pre_h), interpolation=cv2.INTER_LINEAR)
                else:
                    raw_pre = frame.copy()

                with self._frame_cond:
                    self._width = int(w)
                    self._height = int(h)
                    self._fps = fps
                    self._latest_bgr = frame
                    self._latest_ts = now_wall
                    self._latest_jpeg = raw_jpeg
                    self._preroll_bgr.append((now_wall, raw_pre))
                    if overlay_jpeg is not None:
                        self._latest_overlay_jpeg = overlay_jpeg
                        self._preroll.append((now_wall, overlay_jpeg))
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

    def _encode_public_cached(self, seq: int, overlay: bool, bgr: Optional[np.ndarray]) -> Optional[bytes]:
        if bgr is None:
            return None
        with self._lock:
            c_seq, c_jpg = self._public_jpeg_cache.get(overlay, (-1, None))
            if c_seq == seq and c_jpg is not None:
                return c_jpg
        enc_ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not enc_ok:
            return None
        jpg = buf.tobytes()
        with self._lock:
            self._public_jpeg_cache[overlay] = (seq, jpg)
        return jpg

    def wait_for_frame(
        self,
        last_seq: int,
        timeout_s: float = 1.0,
        overlay: bool = False,
        public_view: bool = False,
    ) -> tuple[int, Optional[bytes]]:
        pub_bgr: Optional[np.ndarray] = None
        with self._frame_cond:
            if self._frame_seq == last_seq and self._streaming:
                self._frame_cond.wait(timeout=timeout_s)
            seq = self._frame_seq
            if public_view:
                c_seq, c_jpg = self._public_jpeg_cache.get(overlay, (-1, None))
                if c_seq == seq and c_jpg is not None:
                    return seq, c_jpg
                src = self._latest_public_cv_bgr if overlay else self._latest_public_clean_bgr
                if src is not None:
                    pub_bgr = src.copy()
                elif overlay and self._latest_overlay_jpeg is not None:
                    return seq, self._latest_overlay_jpeg
                elif self._latest_jpeg is not None:
                    return seq, self._latest_jpeg
                elif self._latest_bgr is not None:
                    pub_bgr = self._latest_bgr.copy()
            elif overlay:
                return seq, self._latest_overlay_jpeg
            elif self._latest_jpeg is not None:
                return seq, self._latest_jpeg
            else:
                pub_bgr = self._latest_bgr.copy() if self._latest_bgr is not None else None
        if public_view:
            return seq, self._encode_public_cached(seq, overlay, pub_bgr)
        if pub_bgr is None:
            return seq, None
        enc_ok, buf = cv2.imencode(".jpg", pub_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return seq, (buf.tobytes() if enc_ok else None)

    def wait_for_bgr_frame(
        self,
        last_seq: int,
        timeout_s: float = 0.5,
    ) -> tuple[int, float, Optional[np.ndarray]]:
        """Wait for the next raw BGR numpy frame (zero JPEG decode overhead for vision loop)."""
        with self._frame_cond:
            if self._frame_seq == last_seq and self._streaming:
                self._frame_cond.wait(timeout=timeout_s)
            frame = self._latest_bgr.copy() if self._latest_bgr is not None else None
            return self._frame_seq, self._latest_ts, frame

    def get_latest_bgr(self) -> tuple[int, float, Optional[np.ndarray]]:
        with self._lock:
            frame = self._latest_bgr.copy() if self._latest_bgr is not None else None
            return self._frame_seq, self._latest_ts, frame

    def get_preroll_jpegs(self, max_seconds: float = 5.0) -> list[tuple[float, bytes]]:
        with self._lock:
            if not self._preroll:
                return []
            cutoff = time.time() - max(0.0, float(max_seconds))
            return [(ts, jpg) for ts, jpg in self._preroll if ts >= cutoff]

    def get_preroll_frames(self, max_seconds: float = 1.5) -> list[tuple[float, np.ndarray]]:
        """Return clean raw (HUD-free, single-pass ready) BGR pre-roll frames for clip recording."""
        with self._lock:
            if not self._preroll_bgr:
                return []
            cutoff = time.time() - max(0.0, float(max_seconds))
            return [(ts, img.copy()) for ts, img in self._preroll_bgr if ts >= cutoff]

    def get_latest_jpeg(self, overlay: bool = False, public_view: bool = False) -> Optional[bytes]:
        bgr: Optional[np.ndarray] = None
        seq = 0
        with self._lock:
            seq = self._frame_seq
            if public_view:
                c_seq, c_jpg = self._public_jpeg_cache.get(overlay, (-1, None))
                if c_seq == seq and c_jpg is not None:
                    return c_jpg
                src = self._latest_public_cv_bgr if overlay else self._latest_public_clean_bgr
                if src is not None:
                    bgr = src.copy()
                elif overlay and self._latest_overlay_jpeg is not None:
                    return self._latest_overlay_jpeg
                elif self._latest_jpeg is not None:
                    return self._latest_jpeg
                elif self._latest_bgr is not None:
                    bgr = self._latest_bgr.copy()
            elif overlay:
                return self._latest_overlay_jpeg
            elif self._latest_jpeg is not None:
                return self._latest_jpeg
            else:
                bgr = self._latest_bgr.copy() if self._latest_bgr is not None else None
        if public_view:
            return self._encode_public_cached(seq, overlay, bgr)
        if bgr is None:
            return None
        enc_ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buf.tobytes() if enc_ok else None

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
                "zero_frame_recoveries": int(self._zero_frame_recoveries),
            }
