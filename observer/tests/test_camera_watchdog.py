"""Unit tests for CameraController DSHOW all-zero-frame watchdog recovery."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Optional

import numpy as np

from app.hardware.camera import CameraController


class _FakeVideoCapture:
    """Thread-safe fake cv2.VideoCapture for testing _capture_loop."""

    def __init__(self, frame_fn) -> None:
        self._frame_fn = frame_fn
        self._opened = True
        self.released = False
        self.idx = 0

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def get(self, _prop: int) -> float:
        return 0.0

    def read(self):
        if not self.isOpened():
            return False, None
        self.idx += 1
        time.sleep(0.03)
        return True, self._frame_fn(self.idx)

    def release(self) -> None:
        self.released = True
        self._opened = False


class TestCameraWatchdog(unittest.TestCase):
    def test_all_zero_frames_trigger_auto_reopen_and_recover(self) -> None:
        ctrl = CameraController(jpeg_quality=80, preroll_frames=12)
        lock = threading.Lock()
        caps: list[_FakeVideoCapture] = []

        def _cap1_frame(n: int) -> np.ndarray:
            if n <= 3:
                return np.full((120, 160, 3), 130, dtype=np.uint8)
            return np.zeros((120, 160, 3), dtype=np.uint8)

        def _cap2_frame(_n: int) -> np.ndarray:
            return np.full((120, 160, 3), 155, dtype=np.uint8)

        def _fake_open(_index: int, _width: Optional[int], _height: Optional[int]):
            with lock:
                n = len(caps)
                cap = _FakeVideoCapture(_cap1_frame if n == 0 else _cap2_frame)
                caps.append(cap)
                return cap, "DSHOW"

        ctrl._open_capture = _fake_open  # type: ignore[method-assign]
        try:
            ctrl.start(index=0, width=160, height=120)
            deadline = time.monotonic() + 8.5
            while time.monotonic() < deadline:
                st = ctrl.get_status()
                _seq, _ts, bgr = ctrl.get_latest_bgr()
                if st.get("zero_frame_recoveries", 0) >= 1 and bgr is not None and int(bgr.max()) == 155:
                    break
                time.sleep(0.1)

            st = ctrl.get_status()
            _seq, _ts, bgr = ctrl.get_latest_bgr()
            self.assertEqual(len(caps), 2, f"Expected exactly 1 reopen after initial open, got {len(caps)}")
            self.assertTrue(caps[0].released, "Stalled all-zero cap should be released on reopen")
            self.assertEqual(st.get("zero_frame_recoveries"), 1)
            self.assertIsNone(st.get("last_error"))
            self.assertIsNotNone(bgr)
            self.assertEqual(int(bgr.max()), 155)
        finally:
            ctrl.stop()

    def test_dim_darkfield_frames_never_trigger_false_reopen(self) -> None:
        ctrl = CameraController(jpeg_quality=80, preroll_frames=12)
        open_calls = 0

        def _dim_darkfield(_n: int) -> np.ndarray:
            fr = np.zeros((120, 160, 3), dtype=np.uint8)
            fr[56:64, 76:84] = (14, 22, 18)
            return fr

        def _fake_open(_index: int, _width: Optional[int], _height: Optional[int]):
            nonlocal open_calls
            open_calls += 1
            return _FakeVideoCapture(_dim_darkfield), "DSHOW"

        ctrl._open_capture = _fake_open  # type: ignore[method-assign]
        try:
            ctrl.start(index=0, width=160, height=120)
            time.sleep(4.6)
            st = ctrl.get_status()
            self.assertTrue(st.get("streaming"))
            self.assertEqual(open_calls, 1, f"Dim valid darkfield stream must not reopen (calls={open_calls})")
            self.assertEqual(st.get("zero_frame_recoveries"), 0)
        finally:
            ctrl.stop()

    def test_cooldown_prevents_repeated_reopen_thrashing(self) -> None:
        ctrl = CameraController(jpeg_quality=80, preroll_frames=12)
        open_calls = 0

        def _cap1_frame(n: int) -> np.ndarray:
            return np.full((120, 160, 3), 120, dtype=np.uint8) if n <= 2 else np.zeros((120, 160, 3), dtype=np.uint8)

        def _cap2_still_zero(_n: int) -> np.ndarray:
            return np.zeros((120, 160, 3), dtype=np.uint8)

        def _fake_open(_index: int, _width: Optional[int], _height: Optional[int]):
            nonlocal open_calls
            open_calls += 1
            return _FakeVideoCapture(_cap1_frame if open_calls == 1 else _cap2_still_zero), "DSHOW"

        ctrl._open_capture = _fake_open  # type: ignore[method-assign]
        try:
            ctrl.start(index=0, width=160, height=120)
            deadline = time.monotonic() + 7.5
            while time.monotonic() < deadline:
                if ctrl.get_status().get("zero_frame_recoveries", 0) >= 1:
                    break
                time.sleep(0.1)
            self.assertEqual(ctrl.get_status().get("zero_frame_recoveries"), 1)
            # Hold all-zero frames for >4.3s inside the 20s cooldown window -> no 2nd reopen!
            time.sleep(4.4)
            self.assertEqual(open_calls, 2, f"Expected cooldown to prevent reopen thrash, got open_calls={open_calls}")
            self.assertEqual(ctrl.get_status().get("zero_frame_recoveries"), 1)
        finally:
            ctrl.stop()


if __name__ == "__main__":
    unittest.main()
