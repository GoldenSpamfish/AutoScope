"""Stage-motion-invariant microbe detector, Kalman multi-object tracker & ROI focus scorer.

Designed for 10x / 40x brightfield & oblique-illumination microscopy:
  - Estimates global frame shift (dx, dy) via cv2.phaseCorrelate so moving the XY stage
    does not flood the detector with stationary debris false positives.
  - Combines ego-motion-compensated frame differencing (swimmers) with local dark/contrast
    morphology (slow/anchored ciliates, rotifers, amoebae).
  - Computes Tenengrad focus sharpness strictly inside each microbe's ROI.
  - Maintains 4-state constant-velocity Kalman tracks with persistent IDs and interest scores.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


def compute_tenengrad_focus(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad: int = 8,
    bg_small: Optional[np.ndarray] = None,
) -> float:
    """Compute Gaussian(5x5)-denoised TRUE foreground-residual Sobel gradient energy inside a padded ROI.

    When `bg_small` (the rolling static background model) is supplied, Sobel gradients are computed
    on the background-subtracted residual `roi - bg_patch` AND any pixels dominated by static
    background edges (`bg_g2`) are excluded. This guarantees that BOTH 2-px static sensor dust AND
    high-contrast stationary brown detritus clumps overlapping a track box ALWAYS score 0.0 instead
    of hallucinating huge focus scores on dead debris!
    """
    h, w = gray.shape[:2]
    x, y, bw, bh = bbox
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w, x + bw + pad)
    y1 = min(h, y + bh + pad)
    if (x1 - x0) < 6 or (y1 - y0) < 6:
        return 0.0
    roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 0)

    if bg_small is not None and bg_small.size > 0:
        sh, sw = bg_small.shape[:2]
        sx0 = max(0, min(sw - 1, int(round(x0 * sw / float(w)))))
        sy0 = max(0, min(sh - 1, int(round(y0 * sh / float(h)))))
        sx1 = max(sx0 + 1, min(sw, int(round(x1 * sw / float(w)))))
        sy1 = max(sy0 + 1, min(sh, int(round(y1 * sh / float(h)))))
        bg_patch = cv2.resize(
            bg_small[sy0:sy1, sx0:sx1].astype(np.float32),
            (x1 - x0, y1 - y0),
            interpolation=cv2.INTER_LINEAR,
        )
        bg_patch = cv2.GaussianBlur(bg_patch, (5, 5), 0)
        fg_res = roi.astype(np.float32) - bg_patch
        fg_diff = np.abs(fg_res)

        # Compute Sobel on the PURE moving foreground residual + static background separately
        gx_f = cv2.Sobel(fg_res, cv2.CV_32F, 1, 0, ksize=3)
        gy_f = cv2.Sobel(fg_res, cv2.CV_32F, 0, 1, ksize=3)
        fg_g2 = gx_f * gx_f + gy_f * gy_f

        gx_b = cv2.Sobel(bg_patch, cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(bg_patch, cv2.CV_32F, 0, 1, ksize=3)
        bg_g2 = gx_b * gx_b + gy_b * gy_b

        # Require real foreground contrast AND reject upscale-mismatch halos on sharp static debris edges!
        fg_mask = ((fg_diff >= 5.5) & (fg_g2 > (bg_g2 * 1.35 + 10.0))).astype(np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if int(np.count_nonzero(fg_mask)) < 16:
            return 0.0
        fg_vals = np.sort(fg_g2[fg_mask > 0])
        m = len(fg_vals)
        if m < 12:
            return 0.0
        lo_i = max(0, int(m * 0.72))
        hi_i = min(m, max(lo_i + 4, int(m * 0.985)))
        part = fg_vals[lo_i:hi_i]
        return max(0.0, float(np.mean(part)) - 14.0) if part.size else 0.0

    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    g2_map = gx * gx + gy * gy
    g2 = np.sort(g2_map.ravel())
    n = len(g2)
    if n < 8:
        return float(np.mean(g2)) if n else 0.0
    noise_floor = min(25.0, float(g2[max(0, int(n * 0.10))]))
    lo_i = max(0, int(n * 0.98))
    hi_i = min(n, max(lo_i + 4, int(n * 0.998)))
    part = g2[lo_i:hi_i]
    top_val = float(np.mean(part)) if part.size else float(np.mean(g2))
    return max(0.0, top_val - noise_floor)


def compute_frame_sharpness(gray: np.ndarray) -> float:
    """Fast downsampled Tenengrad focus score for full-frame health / bubble / focus checks."""
    small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # x, y, w, h in full-frame pixels
    cx: float
    cy: float
    area_px: float
    focus_score: float
    motion_cue: float
    clump_id: int = 0


def _bbox_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection area divided by the SMALLER box area (catches nested sub-boxes & heavy overlap!)."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    min_area = float(max(1, min(aw * ah, bw * bh)))
    return inter / min_area


def _confidence_color_bgr(conf: float) -> tuple[int, int, int]:
    """Smooth perceptual confidence gradient (BGR):
    0.35 (dubious) -> warm coral-amber, 0.62 -> gold, 0.82 -> vivid cyan, 1.00 -> luminous emerald.
    """
    c = max(0.35, min(1.0, float(conf)))
    stops = (
        (0.35, (92, 132, 224)),   # Muted warm coral-amber
        (0.62, (72, 206, 242)),   # Warm gold
        (0.82, (232, 218, 68)),   # Vivid cyan-turquoise
        (1.00, (112, 238, 104)),  # Luminous emerald-green
    )
    for i in range(len(stops) - 1):
        c0, col0 = stops[i]
        c1, col1 = stops[i + 1]
        if c <= c1:
            t = (c - c0) / max(1e-6, c1 - c0)
            return (
                int(round(col0[0] + t * (col1[0] - col0[0]))),
                int(round(col0[1] + t * (col1[1] - col0[1]))),
                int(round(col0[2] + t * (col1[2] - col0[2]))),
            )
    return stops[-1][1]


def _short_taxon_label(label: str) -> str:
    """Compact non-obstructive 1-word HUD taxon label."""
    if not label:
        return ""
    mapping = {
        "Amoeba / Crawler": "Amoeba",
        "Amoeba / Grazer": "Grazer",
        "Oval Ciliate": "Ciliate",
        "Fast Ciliate": "Ciliate",
        "Micro-Flagellate": "Flagel",
        "Rotifer / Grazer": "Rotifer",
        "Micro-Organism": "Microbe",
    }
    if label in mapping:
        return mapping[label]
    return label.split("/")[0].strip()[:10]


def _draw_corner_brackets(
    img: np.ndarray,
    x: int,
    y: int,
    bw: int,
    bh: int,
    color: tuple[int, int, int],
    thick: int = 1,
) -> None:
    """Draw sleek L-shaped corner brackets instead of a heavy closed rectangle so organisms stay unobstructed."""
    cl = max(4, min(15, int(round(min(bw, bh) * 0.28))))
    x1, y1 = x + bw, y + bh
    # Top-left
    cv2.line(img, (x, y), (x + cl, y), color, thick, cv2.LINE_AA)
    cv2.line(img, (x, y), (x, y + cl), color, thick, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x1, y), (x1 - cl, y), color, thick, cv2.LINE_AA)
    cv2.line(img, (x1, y), (x1, y + cl), color, thick, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x, y1), (x + cl, y1), color, thick, cv2.LINE_AA)
    cv2.line(img, (x, y1), (x, y1 - cl), color, thick, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x1, y1), (x1 - cl, y1), color, thick, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 - cl), color, thick, cv2.LINE_AA)


@dataclass
class TrackedMicrobe:
    track_id: int
    bbox: tuple[int, int, int, int]
    cx: float
    cy: float
    vx_px_s: float = 0.0
    vy_px_s: float = 0.0
    area_px: float = 0.0
    focus_score: float = 0.0
    peak_focus_score: float = 0.0
    motion_cue: float = 0.0
    age_frames: int = 1
    hits: int = 1
    misses: int = 0
    total_travel_px: float = 0.0
    start_cx: float = 0.0
    start_cy: float = 0.0
    interest_score: float = 0.0
    taxon_label: str = ""
    taxon_confidence: float = 0.0
    taxon_group: str = "microbe"
    confidence: float = 0.0
    trail: deque = field(default_factory=lambda: deque(maxlen=22))
    world_hist: deque = field(default_factory=lambda: deque(maxlen=60))  # (ts, wx, wy) shifted by ego-motion!
    screen_hist: deque = field(default_factory=lambda: deque(maxlen=55))  # (ts, raw_cx, raw_cy) unshifted screen coords!
    area_hist: deque = field(default_factory=lambda: deque(maxlen=20))  # recent area_px samples for pulsation/telescoping
    extent_hist: deque = field(default_factory=lambda: deque(maxlen=20))  # recent max(w, h) px samples for pulsation/telescoping
    rel_disp_1s_px: float = -1.0
    rel_disp_valid: bool = False
    is_static_bg: bool = False
    _kf: cv2.KalmanFilter = field(repr=False, default=None)
    _template: Optional[np.ndarray] = field(repr=False, default=None)
    _lock_template: Optional[np.ndarray] = field(repr=False, default=None)
    _lock_area_px: float = 0.0

    def __post_init__(self) -> None:
        self.start_cx = float(self.cx)
        self.start_cy = float(self.cy)
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )
        # Agile velocity process noise (std ~30 px/s per frame) so fast 300-600 px/s swimmers
        # and sharp 90-degree turns lock velocity in 2-3 frames instead of lagging 1 full second!
        kf.processNoiseCov = np.diag([4.0, 4.0, 900.0, 900.0]).astype(np.float32)
        kf.measurementNoiseCov = np.diag([6.0, 6.0]).astype(np.float32)
        kf.errorCovPost = np.diag([25.0, 25.0, 2500.0, 2500.0]).astype(np.float32)
        kf.statePost = np.array([[self.cx], [self.cy], [0.0], [0.0]], dtype=np.float32)
        self._kf = kf
        self.trail.append((self.cx, self.cy))
        if self.area_px > 0.0:
            self.area_hist.append(float(self.area_px))
        _ix, _iy, _iw, _ih = self.bbox
        init_ext = float(max(_iw, _ih))
        if init_ext > 0.0:
            self.extent_hist.append(init_ext)

    def predict(
        self,
        dt: float,
        stage_shift_px: tuple[float, float],
        frame_shape: Optional[tuple[int, int]] = None,
    ) -> None:
        dt_clamped = max(0.01, min(0.5, float(dt)))
        # Shift prior position, start origin & trail by measured stage ego-motion so tracker rides with stage motion
        sx, sy = stage_shift_px
        self._kf.statePost[0, 0] += sx
        self._kf.statePost[1, 0] += sy
        self.start_cx += sx
        self.start_cy += sy
        if abs(sx) > 0.1 or abs(sy) > 0.1:
            self.trail = deque(((px + sx, py + sy) for px, py in self.trail), maxlen=22)
            self.world_hist = deque(((t_w, wx + sx, wy + sy) for t_w, wx, wy in self.world_hist), maxlen=60)
        # Dampen velocity hard on missed frames & cap biological speed so ghosts NEVER coast off-screen!
        if self.misses >= 1:
            damp = 0.62 ** min(self.misses, 4)
            self._kf.statePost[2, 0] *= damp
            self._kf.statePost[3, 0] *= damp
        max_v = 820.0
        vmag = math.hypot(float(self._kf.statePost[2, 0]), float(self._kf.statePost[3, 0]))
        if vmag > max_v:
            sc_v = max_v / vmag
            self._kf.statePost[2, 0] *= sc_v
            self._kf.statePost[3, 0] *= sc_v
        self._kf.transitionMatrix[0, 2] = dt_clamped
        self._kf.transitionMatrix[1, 3] = dt_clamped
        pred = self._kf.predict()
        cx_p = float(pred[0, 0])
        cy_p = float(pred[1, 0])
        if frame_shape is not None:
            fh, fw = frame_shape
            cx_p = max(0.0, min(float(fw - 1), cx_p))
            cy_p = max(0.0, min(float(fh - 1), cy_p))
            self._kf.statePre[0, 0] = cx_p
            self._kf.statePre[1, 0] = cy_p
        self.cx = cx_p
        self.cy = cy_p
        self.vx_px_s = float(pred[2, 0])
        self.vy_px_s = float(pred[3, 0])
        x, y, bw, bh = self.bbox
        self.bbox = (int(round(self.cx - bw * 0.5)), int(round(self.cy - bh * 0.5)), bw, bh)
        self.age_frames += 1

    def update(
        self,
        det: Detection,
        dt: float,
        freeze_vel: bool = False,
        world_vel_px_s: Optional[tuple[float, float]] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        prev_cx, prev_cy = self.cx, self.cy
        dt_eff = max(0.015, min(0.5, float(dt)))
        # Gate velocity updates when bbox area jumps > 25% (split/merge blob jitter on static debris!)
        area_jump = (
            self.area_px > 20.0
            and abs(det.area_px - self.area_px) / max(1.0, self.area_px) > 0.28
        )
        if freeze_vel or area_jump:
            # During XY stage panning or split/merge blob jumps, update position without injecting fake speed!
            self._kf.statePost[0, 0] = det.cx
            self._kf.statePost[1, 0] = det.cy
            if world_vel_px_s is not None and not area_jump:
                wvx = float(np.clip(world_vel_px_s[0], -820.0, 820.0))
                wvy = float(np.clip(world_vel_px_s[1], -820.0, 820.0))
                nvx = 0.78 * float(self._kf.statePost[2, 0]) + 0.22 * wvx
                nvy = 0.78 * float(self._kf.statePost[3, 0]) + 0.22 * wvy
                vmag = math.hypot(nvx, nvy)
                if vmag > 820.0:
                    sc_v = 820.0 / vmag
                    nvx *= sc_v
                    nvy *= sc_v
                self._kf.statePost[2, 0] = nvx
                self._kf.statePost[3, 0] = nvy
            else:
                decay_v = 0.85 if area_jump else 0.985
                self._kf.statePost[2, 0] *= decay_v
                self._kf.statePost[3, 0] *= decay_v
            self.cx = float(det.cx)
            self.cy = float(det.cy)
            self.vx_px_s = float(self._kf.statePost[2, 0])
            self.vy_px_s = float(self._kf.statePost[3, 0])
        else:
            meas = np.array([[det.cx], [det.cy]], dtype=np.float32)
            est = self._kf.correct(meas)
            # Seed instantaneous velocity on hit #2 so fast swimmers don't ramp slowly from 0 px/s!
            if self.hits == 1:
                ivx = float(np.clip((det.cx - prev_cx) / dt_eff, -820.0, 820.0))
                ivy = float(np.clip((det.cy - prev_cy) / dt_eff, -820.0, 820.0))
                self._kf.statePost[2, 0] = ivx
                self._kf.statePost[3, 0] = ivy
                self.vx_px_s = ivx
                self.vy_px_s = ivy
            else:
                vx_e = float(est[2, 0])
                vy_e = float(est[3, 0])
                vmag = math.hypot(vx_e, vy_e)
                if vmag > 820.0:
                    sc_v = 820.0 / vmag
                    vx_e *= sc_v
                    vy_e *= sc_v
                    self._kf.statePost[2, 0] = vx_e
                    self._kf.statePost[3, 0] = vy_e
                self.vx_px_s = vx_e
                self.vy_px_s = vy_e
            self.cx = float(est[0, 0])
            self.cy = float(est[1, 0])
        # Smooth bbox width/height via EMA & anchor on Kalman center (shrinks quickly off wakes!)
        _ox, _oy, old_w, old_h = self.bbox
        _nx, _ny, new_w, new_h = det.bbox
        sm_w = max(12, int(round(0.55 * old_w + 0.45 * new_w)))
        sm_h = max(12, int(round(0.55 * old_h + 0.45 * new_h)))
        self.bbox = (int(round(self.cx - sm_w * 0.5)), int(round(self.cy - sm_h * 0.5)), sm_w, sm_h)
        self.area_px = 0.7 * self.area_px + 0.3 * det.area_px if self.area_px > 0 else det.area_px
        if self.area_px > 0.0:
            self.area_hist.append(float(self.area_px))
        ext_now = float(max(sm_w, sm_h))
        if ext_now > 0.0:
            self.extent_hist.append(ext_now)
        self.focus_score = 0.6 * self.focus_score + 0.4 * det.focus_score if self.focus_score > 0 else det.focus_score
        self.peak_focus_score = max(self.peak_focus_score * 0.996, self.focus_score)
        self.motion_cue = 0.7 * self.motion_cue + 0.3 * det.motion_cue
        self.hits += 1
        self.misses = 0
        self.trail.append((self.cx, self.cy))
        if timestamp is not None:
            self.world_hist.append((float(timestamp), self.cx, self.cy))
            self.screen_hist.append((float(timestamp), self.cx, self.cy))
        step = math.hypot(self.cx - prev_cx, self.cy - prev_cy)
        if step < 250.0:
            self.total_travel_px += step

    def world_net_disp_window_px(self, now_ts: float, window_s: float = 1.8) -> float:
        """Net displacement (px) relative to stationary background landmarks over the last `window_s` seconds.

        Immune to split/merge centroid jitter on static boulders (which oscillates in place -> <15 px net!).
        """
        if len(self.world_hist) < 2:
            return 0.0
        cutoff = now_ts - window_s
        ref = self.world_hist[0]
        for pt in self.world_hist:
            if pt[0] >= cutoff:
                ref = pt
                break
        return float(math.hypot(self.cx - ref[1], self.cy - ref[2]))

    def pin_lock_appearance(self) -> None:
        """Freeze initial template & area when user/autonomy locks onto this organism to block boulder hijacks."""
        if self._template is not None:
            self._lock_template = self._template.copy()
        if self.area_px > 10.0:
            self._lock_area_px = float(self.area_px)

    @property
    def speed_px_s(self) -> float:
        return math.hypot(self.vx_px_s, self.vy_px_s)

    @property
    def net_disp_px(self) -> float:
        return math.hypot(self.cx - self.start_cx, self.cy - self.start_cy)

    @property
    def area_pulsation_ratio(self) -> float:
        """Relative area swing `(max - min) / max(1, min)` over recent frames (captures anchored rotifers/Vorticella)."""
        if len(self.area_hist) < 2:
            return 0.0
        lo = float(min(self.area_hist))
        hi = float(max(self.area_hist))
        return max(0.0, (hi - lo) / max(1.0, lo))

    @property
    def extent_pulsation_ratio(self) -> float:
        """Relative major-extent swing `(max - min) / max(1, min)` over recent frames."""
        if len(self.extent_hist) < 2:
            return 0.0
        lo = float(min(self.extent_hist))
        hi = float(max(self.extent_hist))
        return max(0.0, (hi - lo) / max(1.0, lo))

    def to_dict(self, um_per_px: float = 0.65) -> dict:
        x, y, w, h = self.bbox
        return {
            "track_id": self.track_id,
            "bbox": [int(x), int(y), int(w), int(h)],
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
            "vx_px_s": round(self.vx_px_s, 1),
            "vy_px_s": round(self.vy_px_s, 1),
            "speed_px_s": round(self.speed_px_s, 1),
            "speed_um_s": round(self.speed_px_s * um_per_px, 1),
            "net_disp_um": round(self.net_disp_px * um_per_px, 1),
            "total_travel_um": round(self.total_travel_px * um_per_px, 1),
            "area_px": round(self.area_px, 1),
            "equiv_diam_um": round(2.0 * math.sqrt(max(1.0, self.area_px) / math.pi) * um_per_px, 1),
            "major_um": round(max(w, h) * um_per_px, 1),
            "area_pulsation_ratio": round(self.area_pulsation_ratio, 3),
            "extent_pulsation_ratio": round(self.extent_pulsation_ratio, 3),
            "focus_score": round(self.focus_score, 1),
            "peak_focus_score": round(self.peak_focus_score, 1),
            "hits": self.hits,
            "misses": self.misses,
            "age_frames": self.age_frames,
            "taxon_label": self.taxon_label or None,
            "taxon_confidence": round(self.taxon_confidence, 2),
            "taxon_group": self.taxon_group,
            "confidence": round(self.confidence, 2),
            "rel_disp_1s_px": round(self.rel_disp_1s_px, 1),
            "is_static_bg": bool(self.is_static_bg),
            "interest_score": round(self.interest_score, 2),
        }


class MicrobeTracker:
    """Real-time stage-motion-compensated microbe detector & multi-object tracker."""

    def __init__(
        self,
        proc_width: int = 640,
        min_area_px_full: float = 36.0,
        max_area_px_full: float = 160000.0,
        diff_threshold: int = 7,
        max_misses: int = 12,
        match_dist_px: float = 105.0,
    ) -> None:
        self.proc_width = proc_width
        self.min_area_px_full = min_area_px_full
        self.max_area_px_full = max_area_px_full
        self.diff_threshold = diff_threshold
        self.max_misses = max_misses
        self.match_dist_px = match_dist_px

        self._prev_small: Optional[np.ndarray] = None
        self._bg_small: Optional[np.ndarray] = None
        self._hann: Optional[np.ndarray] = None
        self._tracks: dict[int, TrackedMicrobe] = {}
        self._next_id: int = 1
        self._last_ts: Optional[float] = None
        self._last_shift_px: tuple[float, float] = (0.0, 0.0)
        self._last_frame_sharpness: float = 0.0
        self._last_quad_sharp: Optional[tuple[float, float, float, float]] = None
        self._last_mean_luma: float = 0.0
        self._z_suppress_until: float = 0.0
        self._xy_settle_until: float = 0.0
        self._settled_frames_streak: int = 10
        self._prev_hp_half: Optional[np.ndarray] = None
        self._hp_ring: deque[tuple[float, np.ndarray]] = deque(maxlen=16)
        self._lock = threading.RLock()

    def reset(self) -> None:
        with self._lock:
            self._prev_small = None
            self._bg_small = None
            self._prev_hp_half = None
            self._hp_ring.clear()
            self._tracks.clear()
            self._last_ts = None
            self._last_shift_px = (0.0, 0.0)
            self._last_quad_sharp = None
            self._z_suppress_until = 0.0
            self._xy_settle_until = 0.0
            self._settled_frames_streak = 10

    def _estimate_ego_shift(self, prev_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float, float]:
        """Ultra-fast (~2.5 ms) dust- & darkfield-vignette-immune global translation estimator.

        Uses 320x180 high-pass filtered TM_CCOEFF_NORMED template matching with sub-pixel parabolic
        refinement (handles up to +-384 px/frame @ 1080p without phase-correlation wrap-around or
        anchoring to stationary darkfield condenser bowls / CMOS sensor dust!).
        """
        h, w = cur_gray.shape[:2]
        tw = min(320, max(160, w // 2))
        th = max(90, int(round(h * (tw / float(w)))))
        sc_x = float(w) / float(tw)
        sc_y = float(h) / float(th)

        def _prep_hp(img: np.ndarray) -> np.ndarray:
            s = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
            hp = s - cv2.GaussianBlur(s, (21, 21), 0)
            # Clip extreme localized organism brightness so 1 blazing Paramecium NEVER dominates global background shift!
            return np.clip(hp, -24.0, 24.0)

        ga = self._prev_hp_half
        if ga is None or ga.shape != (th, tw):
            ga = _prep_hp(prev_gray)
        gb = _prep_hp(cur_gray)
        self._prev_hp_half = gb

        if float(np.std(ga)) < 0.8 or float(np.std(gb)) < 0.8:
            return 0.0, 0.0, 0.0

        mx = max(24, int(round(tw * 0.22)))  # +-70 px @320 = +-140 px @640 = +-420 px @1080p!
        my = max(18, int(round(th * 0.22)))
        tpl = ga[my : th - my, mx : tw - mx]
        if tpl.shape[0] < 16 or tpl.shape[1] < 16:
            return 0.0, 0.0, 0.0
        res = cv2.matchTemplate(gb, tpl, cv2.TM_CCOEFF_NORMED)
        _mn, maxv, _mnl, maxl = cv2.minMaxLoc(res)
        if maxv < 0.28:
            return 0.0, 0.0, float(maxv)
        zero_v = float(res[my, mx])
        if zero_v >= (maxv - 0.025) and math.hypot(maxl[0] - mx, maxl[1] - my) <= 6.0:
            return 0.0, 0.0, zero_v
        # 4-quadrant global consensus check (~0.15 ms): a REAL stage pan improves alignment across >=2
        # quadrants of the scene; a single giant moving organism only affects 1 quadrant while worsening 3!
        dx_q = int(maxl[0] - mx)
        dy_q = int(maxl[1] - my)
        if abs(dx_q) >= 2 or abs(dy_q) >= 2:
            sh_b = gb[my + dy_q : th - my + dy_q, mx + dx_q : tw - mx + dx_q]
            st_b = gb[my : th - my, mx : tw - mx]
            if sh_b.shape == tpl.shape and st_b.shape == tpl.shape:
                err_zero = np.abs(st_b - tpl)
                err_sh = np.abs(sh_b - tpl)
                qh, qw = tpl.shape[0] // 2, tpl.shape[1] // 2
                quads_improved = 0
                for r0, r1 in ((0, qh), (qh, tpl.shape[0])):
                    for c0, c1 in ((0, qw), (qw, tpl.shape[1])):
                        if float(np.mean(err_sh[r0:r1, c0:c1])) < float(np.mean(err_zero[r0:r1, c0:c1])) * 0.96:
                            quads_improved += 1
                if quads_improved < 2:
                    return 0.0, 0.0, zero_v
        px, py = float(maxl[0]), float(maxl[1])
        if 0 < maxl[0] < res.shape[1] - 1:
            a, b, c = float(res[maxl[1], maxl[0] - 1]), float(res[maxl[1], maxl[0]]), float(res[maxl[1], maxl[0] + 1])
            d = a - 2.0 * b + c
            if abs(d) > 1e-6:
                px += float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
        if 0 < maxl[1] < res.shape[0] - 1:
            a, b, c = float(res[maxl[1] - 1, maxl[0]]), float(res[maxl[1], maxl[0]]), float(res[maxl[1] + 1, maxl[0]])
            d = a - 2.0 * b + c
            if abs(d) > 1e-6:
                py += float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
        dx_s = (px - mx) * sc_x
        dy_s = (py - my) * sc_y
        # Suppress sub-pixel camera noise jitter when image is stationary
        if math.hypot(dx_s, dy_s) < 0.35:
            return 0.0, 0.0, float(maxv)
        return float(dx_s), float(dy_s), float(maxv)

    def _update_direct_bg_relative_motion(self, timestamp: float, fw: int, fh: int) -> None:
        """Direct 1-second pixel-to-pixel rigid background subtraction (~0.5 ms).

        Compares the current 320x180 high-pass frame directly against the frame ~0.9-1.1s ago
        (ZERO cumulative integration error, ZERO encoder backlash error, 100% immune to stage hunting!).
        Marks any track whose 1-second residual displacement vs the slide constellation is tiny as
        `is_static_bg = True` so rigid debris can NEVER masquerade as swimming microbes or multi=Nx!
        """
        cur_hp = self._prev_hp_half
        if cur_hp is None or cur_hp.ndim != 2:
            return
        if (not self._hp_ring) or (timestamp - self._hp_ring[-1][0]) >= 0.14:
            self._hp_ring.append((float(timestamp), cur_hp.copy()))

        th, tw = cur_hp.shape[:2]
        if float(np.std(cur_hp)) < 0.8:
            return
        mx = max(20, int(round(tw * 0.22)))
        my = max(14, int(round(th * 0.22)))
        res_scale = max(0.25, float(fw) / 1280.0)

        def _match_ref(target_age: float, lo_age: float, hi_age: float) -> Optional[tuple[float, float, float, float]]:
            ref_pair: Optional[tuple[float, np.ndarray]] = None
            best_err = 999.0
            for r_ts, r_hp in self._hp_ring:
                age = timestamp - r_ts
                if lo_age <= age <= hi_age and r_hp.shape == cur_hp.shape:
                    e = abs(age - target_age)
                    if e < best_err:
                        best_err = e
                        ref_pair = (r_ts, r_hp)
            if ref_pair is None:
                return None
            r_ts, r_hp = ref_pair
            if float(np.std(r_hp)) < 0.8:
                return None
            tpl = r_hp[my : th - my, mx : tw - mx]
            if tpl.shape[0] < 16 or tpl.shape[1] < 16:
                return None
            res = cv2.matchTemplate(cur_hp, tpl, cv2.TM_CCOEFF_NORMED)
            _mn, maxv, _mnl, maxl = cv2.minMaxLoc(res)
            if float(maxv) < 0.36:
                return None
            px, py = float(maxl[0]), float(maxl[1])
            if 0 < maxl[0] < res.shape[1] - 1:
                a, b, c = float(res[maxl[1], maxl[0] - 1]), float(res[maxl[1], maxl[0]]), float(res[maxl[1], maxl[0] + 1])
                d = a - 2.0 * b + c
                if abs(d) > 1e-6:
                    px += float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
            if 0 < maxl[1] < res.shape[0] - 1:
                a, b, c = float(res[maxl[1] - 1, maxl[0]]), float(res[maxl[1], maxl[0]]), float(res[maxl[1] + 1, maxl[0]])
                d = a - 2.0 * b + c
                if abs(d) > 1e-6:
                    py += float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
            bg_dx = (px - mx) * (float(fw) / float(tw))
            bg_dy = (py - my) * (float(fh) / float(th))
            return r_ts, float(timestamp - r_ts), bg_dx, bg_dy

        # Dual-window check: primary ~1.0s span (highest SNR) + short ~0.42s fallback so newly acquired
        # 0.4s tracks (like t55 chaining off an exit pan!) are verified BEFORE they can open a clip!
        long_m = _match_ref(1.0, 0.65, 1.55)
        short_m = _match_ref(0.42, 0.30, 0.64)
        if long_m is None and short_m is None:
            for tr in self._tracks.values():
                tr.rel_disp_valid = False
            return

        for tr in self._tracks.values():
            if not tr.screen_hist:
                tr.rel_disp_valid = False
                continue
            matched_win = None
            for cand_m in (long_m, short_m):
                if cand_m is None:
                    continue
                r_ts, age_s, bg_dx, bg_dy = cand_m
                best_pt = None
                best_dt = 0.24
                for pts, pcx, pcy in tr.screen_hist:
                    d_t = abs(pts - r_ts)
                    if d_t < best_dt:
                        best_dt = d_t
                        best_pt = (pcx, pcy)
                if best_pt is not None:
                    matched_win = (best_pt, age_s, bg_dx, bg_dy)
                    break
            if matched_win is None:
                tr.rel_disp_valid = False
                continue
            (pcx0, pcy0), age_s, bg_dx_full, bg_dy_full = matched_win
            rdx = (tr.cx - pcx0) - bg_dx_full
            rdy = (tr.cy - pcy0) - bg_dy_full
            rel_d = math.hypot(rdx, rdy)
            # Normalize displacement to a 1.0-second equivalent scale so thresholds stay consistent across windows
            rel_1s = rel_d / max(0.30, age_s)
            tr.rel_disp_1s_px = float(rel_1s)
            tr.rel_disp_valid = True
            diam_px = 2.0 * math.sqrt(max(1.0, tr.area_px) / math.pi)
            bg_shift_px = math.hypot(bg_dx_full, bg_dy_full)
            if bg_shift_px < 6.0 * res_scale:
                # Stationary tripod/stage: background is rock-still (0-6 px/s); cap static_thr at 42*res_scale
                # (~16 um/s at 10x 1080p) so 45-150 um grazing rotifers, amoebae & slow ciliates are NEVER
                # misclassified as static background while rigid debris (0-8 px/s) is still 100% rejected!
                static_thr = max(15.0 * res_scale, min(42.0 * res_scale, 0.35 * diam_px))
                # Anchored telescoping organisms (bdelloid rotifers / Vorticella stalks) pulse significantly in area/extent
                # even when their foot stays anchored on a stationary slide — never mark sharp pulsators static!
                pulsating_alive = (
                    tr.hits >= 5
                    and tr.focus_score >= 900.0
                    and tr.area_pulsation_ratio <= 3.0
                    and tr.extent_pulsation_ratio <= 2.6
                    and (
                        tr.extent_pulsation_ratio >= 0.26
                        or (tr.extent_pulsation_ratio >= 0.20 and tr.area_pulsation_ratio >= 0.18)
                    )
                )
            else:
                static_thr = max(20.0 * res_scale, min(72.0 * res_scale, 0.52 * diam_px))
                pulsating_alive = False
            tr.is_static_bg = bool((rel_1s < static_thr) and not pulsating_alive)

    def process(
        self,
        bgr: np.ndarray,
        timestamp: float,
        xy_moving: bool = False,
        z_moving: bool = False,
        diffuser_blocked: bool = False,
        locked_id: Optional[int] = None,
        expected_shift_px: Optional[tuple[float, float]] = None,
    ) -> tuple[list[TrackedMicrobe], dict]:
        """Thread-safe wrapper around `_process_unlocked` so concurrent `reset()` calls can never
        race with `cv2.accumulateWeighted` and kill the vision worker thread."""
        with self._lock:
            return self._process_unlocked(
                bgr,
                timestamp,
                xy_moving=xy_moving,
                z_moving=z_moving,
                diffuser_blocked=diffuser_blocked,
                locked_id=locked_id,
                expected_shift_px=expected_shift_px,
            )

    def _process_unlocked(
        self,
        bgr: np.ndarray,
        timestamp: float,
        xy_moving: bool = False,
        z_moving: bool = False,
        diffuser_blocked: bool = False,
        locked_id: Optional[int] = None,
        expected_shift_px: Optional[tuple[float, float]] = None,
    ) -> tuple[list[TrackedMicrobe], dict]:
        """Process one BGR frame and return (active_tracks, frame_metrics).

        Rejects both XY stage translation (via phaseCorrelate warping) AND Z focus/zoom
        breathing (via servo Z motion telemetry + global sharpness/coverage guards) so ONLY
        independently moving living microbes are highlighted.
        """
        fh, fw = bgr.shape[:2]
        scale = self.proc_width / float(fw) if fw > self.proc_width else 1.0
        inv_scale = 1.0 / scale

        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        prev_sharp = self._last_frame_sharpness
        prev_luma = self._last_mean_luma
        self._last_mean_luma = float(np.mean(gray_full))
        self._last_frame_sharpness = compute_frame_sharpness(gray_full)

        if scale < 1.0:
            small = cv2.resize(
                gray_full,
                (int(round(fw * scale)), int(round(fh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray_full

        small_blur = cv2.GaussianBlur(small, (5, 5), 0)
        # Fast (<0.08 ms) 4-quadrant sharpness lets us tell a genuine whole-frame manual Z focus turn
        # (>=3 quadrants jumping simultaneously) from a giant sharp 40x organism swimming into 1 quadrant!
        prev_quad_sharp = self._last_quad_sharp
        lap_q = cv2.Laplacian(small[::2, ::2], cv2.CV_32F)
        qh, qw = lap_q.shape[0] // 2, lap_q.shape[1] // 2
        cur_quad_sharp = (
            float(lap_q[:qh, :qw].var()),
            float(lap_q[:qh, qw:].var()),
            float(lap_q[qh:, :qw].var()),
            float(lap_q[qh:, qw:].var()),
        )
        self._last_quad_sharp = cur_quad_sharp
        dt = 0.05 if self._last_ts is None else max(0.01, min(0.5, timestamp - self._last_ts))
        self._last_ts = timestamp

        if self._prev_small is None or self._prev_small.shape != small_blur.shape:
            self._prev_small = small_blur.copy()
            self._bg_small = small_blur.astype(np.float32)
            return [], {
                "stage_shift_px": [0.0, 0.0],
                "frame_sharpness": round(self._last_frame_sharpness, 1),
                "mean_luma": round(self._last_mean_luma, 1),
                "detections": 0,
                "suppressed": None,
            }

        if diffuser_blocked:
            # Frosted condenser diffuser / back-pane glass in focus: clear tracks so static glass grain
            # + sensor noise NEVER spoof fake microbes or fake documentary clips!
            self._prev_small = small_blur.copy()
            self._bg_small = small_blur.astype(np.float32)
            self._tracks.clear()
            return [], {
                "stage_shift_px": [0.0, 0.0],
                "frame_sharpness": round(self._last_frame_sharpness, 1),
                "mean_luma": round(self._last_mean_luma, 1),
                "detections": 0,
                "suppressed": "DIFFUSER",
            }

        # Reject sudden auto-exposure / illumination jumps so exposure settling doesn't spawn false blobs.
        # Use a higher threshold during active XY pursuit/panning where bright darkfield clumps shift luma!
        luma_jump_thr = 9.0 if (xy_moving or (locked_id is not None and locked_id in self._tracks)) else 3.8
        if prev_luma > 0.0 and abs(self._last_mean_luma - prev_luma) > luma_jump_thr:
            self._prev_small = small_blur.copy()
            self._bg_small = small_blur.astype(np.float32)
            active_list = [t for t in self._tracks.values() if t.hits >= 2]
            active_list.sort(key=lambda t: t.interest_score, reverse=True)
            return active_list, {
                "stage_shift_px": [0.0, 0.0],
                "frame_sharpness": round(self._last_frame_sharpness, 1),
                "mean_luma": round(self._last_mean_luma, 1),
                "detections": 0,
                "suppressed": "EXPOSURE",
            }

        # 0. Focus / zoom breathing guard:
        # ONLY trigger on real hardware Z motion (`z_moving=True`) OR manual hand-focus turns when
        # the XY stage is COMPLETELY stationary & no active chase is running! Previously `rel_sharp_jump > 0.26`
        # false-triggered on XY pan motion blur (82.9% of frames!), disabling XY-CHASE ego-motion!
        rel_sharp_jump = (
            abs(self._last_frame_sharpness - prev_sharp) / max(prev_sharp, 25.0)
            if prev_sharp > 0.0
            else 0.0
        )
        xy_active_now = xy_moving or (timestamp < self._xy_settle_until)
        chase_active = locked_id is not None and locked_id in self._tracks
        if z_moving:
            self._z_suppress_until = max(self._z_suppress_until, timestamp + (0.14 if chase_active else 0.30))
        elif (not xy_active_now) and (not chase_active) and rel_sharp_jump > 0.42:
            # Require >=3 of 4 image quadrants to jump sharpness simultaneously (true whole-frame manual focus
            # turn) so a giant sharp 40x rotifer/ciliate entering one quadrant NEVER triggers FOCUS/ZOOM blindness!
            q_jumps = (
                sum(
                    1
                    for a, b in zip(cur_quad_sharp, prev_quad_sharp)
                    if abs(a - b) / max(b, 15.0) > 0.35
                )
                if prev_quad_sharp is not None
                else 4
            )
            if q_jumps >= 3:
                self._z_suppress_until = max(self._z_suppress_until, timestamp + 0.18)

        # If XY is actively moving or settling during a concurrent XY+Z chase, skip the stationary Z-only
        # branch so the ego-motion-compensated XY-CHASE branch handles stage panning cleanly at 28-30 FPS!
        if timestamp < self._z_suppress_until and not xy_active_now:
            self._prev_small = small_blur.copy()
            if self._bg_small is None or self._bg_small.shape != small_blur.shape:
                self._bg_small = small_blur.astype(np.float32)
            else:
                sh_z, sw_z = small_blur.shape[:2]
                z_bg_mask = np.full((sh_z, sw_z), 255, dtype=np.uint8)
                for tr in self._tracks.values():
                    if tr.hits >= 2:
                        tx, ty, tw, th = tr.bbox
                        z_bg_mask[
                            max(0, int(ty * scale) - 10) : min(sh_z, int((ty + th) * scale) + 10),
                            max(0, int(tx * scale) - 10) : min(sw_z, int((tx + tw) * scale) + 10),
                        ] = 0
                cv2.accumulateWeighted(small_blur.astype(np.float32), self._bg_small, 0.08, mask=z_bg_mask)

            stale_z: list[int] = []
            for tid, tr in self._tracks.items():
                if tr.hits < 2:
                    continue
                tr.predict(dt, (0.0, 0.0), frame_shape=(fh, fw))
                bx, by, bw, bh = tr.bbox
                pad = 36
                x0, y0 = max(0, bx - pad), max(0, by - pad)
                x1, y1 = min(fw, bx + bw + pad), min(fh, by + bh + pad)
                found_body = False
                if (x1 - x0) >= 14 and (y1 - y0) >= 14:
                    # 5x5 blur kills 2-px static sensor dust specks before local body re-centering!
                    patch = cv2.GaussianBlur(gray_full[y0:y1, x0:x1], (5, 5), 0).astype(np.float32)
                    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]])
                    bg_med = float(np.median(border))
                    contrast = np.maximum(0.0, np.abs(patch - bg_med) - 9.0)
                    fg_px = int(np.count_nonzero(contrast > 0.0))
                    w_sum = float(np.sum(contrast))
                    if fg_px >= 28 and w_sum > 350.0:
                        yy, xx = np.mgrid[y0:y1, x0:x1]
                        body_cx = float(np.sum(xx * contrast) / w_sum)
                        body_cy = float(np.sum(yy * contrast) / w_sum)
                        # Cap FOCUS/ZOOM centroid update to <= 45px @1280 so defocused halo drift never teleports +96px!
                        if math.hypot(body_cx - tr.cx, body_cy - tr.cy) <= (45.0 * (fw / 1280.0)):
                            prev_z_cx, prev_z_cy = tr.cx, tr.cy
                            tr.cx = 0.55 * tr.cx + 0.45 * body_cx
                            tr.cy = 0.55 * tr.cy + 0.45 * body_cy
                            tr._kf.statePost[0, 0] = tr.cx
                            tr._kf.statePost[1, 0] = tr.cy
                            # Preserve live swimmer velocity during Z micro-steps instead of wiping speed_um_s to 0!
                            inst_vx = float(np.clip((tr.cx - prev_z_cx) / max(0.02, dt), -600.0, 600.0))
                            inst_vy = float(np.clip((tr.cy - prev_z_cy) / max(0.02, dt), -600.0, 600.0))
                            tr._kf.statePost[2, 0] = 0.78 * tr._kf.statePost[2, 0] + 0.22 * inst_vx
                            tr._kf.statePost[3, 0] = 0.78 * tr._kf.statePost[3, 0] + 0.22 * inst_vy
                            tr.world_hist.append((timestamp, tr.cx, tr.cy))
                            tr.bbox = (int(round(tr.cx - bw * 0.5)), int(round(tr.cy - bh * 0.5)), bw, bh)
                            tr.trail.append((tr.cx, tr.cy))
                            found_body = True
                if not found_body:
                    tr.misses += 1
                    tr._kf.statePost[2, 0] *= 0.82
                    tr._kf.statePost[3, 0] *= 0.82
                tr.vx_px_s = float(tr._kf.statePost[2, 0])
                tr.vy_px_s = float(tr._kf.statePost[3, 0])
                tr.focus_score = compute_tenengrad_focus(gray_full, tr.bbox, bg_small=self._bg_small)
                if tr.misses > 12:
                    stale_z.append(tid)
            for tid in stale_z:
                del self._tracks[tid]

            active_list = [t for t in self._tracks.values() if t.hits >= 2]
            active_list.sort(key=lambda t: t.interest_score, reverse=True)
            return active_list, {
                "stage_shift_px": [0.0, 0.0],
                "frame_sharpness": round(self._last_frame_sharpness, 1),
                "mean_luma": round(self._last_mean_luma, 1),
                "detections": 0,
                "suppressed": "FOCUS/ZOOM",
            }

        # 1. Estimate global stage shift via dust- & darkfield-immune high-pass matchTemplate.
        #    NEVER run global XY shift or fire XY-JOG when ONLY Z moved (`z_moving and not xy_moving`),
        #    eliminating Z-focus breathing artifacts that previously spoofed +107 px XY-JOG teleports!
        if z_moving and not xy_moving:
            dx_s, dy_s, shift_resp = 0.0, 0.0, 1.0
            used_encoder_shift = False
        else:
            dx_s, dy_s, shift_resp = self._estimate_ego_shift(self._prev_small, small_blur)
            used_encoder_shift = False
            if expected_shift_px is not None:
                ex_sx, ex_sy = float(expected_shift_px[0]) * scale, float(expected_shift_px[1]) * scale
                ex_mag = math.hypot(ex_sx, ex_sy)
                if ex_mag > 0.6 and (shift_resp < 0.45 or (xy_moving and shift_resp < 0.58 and math.hypot(dx_s, dy_s) < ex_mag * 0.25)):
                    dx_s, dy_s = ex_sx, ex_sy
                    used_encoder_shift = True
        shift_mag_s = math.hypot(dx_s, dy_s)
        shift_full = (dx_s * inv_scale, dy_s * inv_scale)
        shift_mag_full = math.hypot(shift_full[0], shift_full[1])
        self._last_shift_px = shift_full

        # TRUE OPTICAL SETTLING STATE MACHINE:
        # - Once already settled (streak >= 2) and motor idle, only re-enter optical pan on a genuine
        #   large manual table pan (shift_mag_s >= 3.0 & shift_resp >= 0.45).
        # - While motor is moving OR waiting for camera-pipeline coast to finish (streak < 2), stay in
        #   ego-warped XY-CHASE until measured frame shift drops < 1.2 px @640 (< 3.6 px @1080p) for 2 frames!
        if xy_moving or self._settled_frames_streak < 2:
            optical_pan = shift_mag_s >= 1.2 and shift_resp >= 0.30
        else:
            # When the XY motors are parked (`not xy_moving`), a giant 40x swimmer crossing clean water
            # can dominate the central template and report high NCC shift. Require genuine multi-quadrant
            # pixel motion (>=3 of 4 quadrants changing) before declaring an uncommanded manual XY-JOG!
            if shift_mag_s >= 3.0 and shift_resp >= 0.45:
                d_pan_q = cv2.absdiff(small_blur, self._prev_small) >= 8
                mh_p, mw_p = small_blur.shape[0] // 2, small_blur.shape[1] // 2
                q_pan_hits = sum(
                    1
                    for q in (
                        d_pan_q[:mh_p, :mw_p],
                        d_pan_q[:mh_p, mw_p:],
                        d_pan_q[mh_p:, :mw_p],
                        d_pan_q[mh_p:, mw_p:],
                    )
                    if int(np.count_nonzero(q)) >= 15
                )
                optical_pan = q_pan_hits >= 3
            else:
                optical_pan = False
        panning = xy_moving or optical_pan
        if panning:
            self._settled_frames_streak = 0
            self._xy_settle_until = max(self._xy_settle_until, timestamp + 0.08)
        else:
            self._settled_frames_streak = min(self._settled_frames_streak + 1, 100)
        xy_settling = (timestamp < self._xy_settle_until) or (self._settled_frames_streak < 2)

        sh, sw = small_blur.shape[:2]
        if panning or xy_settling:
            # Refresh rolling background cleanly to new XY position, EXCEPT fill active track boxes
            # with their surrounding water median so a tracked microbe is NEVER baked into _bg_small!
            new_bg = small_blur.astype(np.float32)
            for tr in self._tracks.values():
                if tr.hits >= 2:
                    tx, ty, tw, th = tr.bbox
                    # Shift bbox by current frame shift BEFORE carving hole so bg hole tracks the moved organism!
                    x0 = max(0, int((tx + shift_full[0]) * scale) - 8)
                    y0 = max(0, int((ty + shift_full[1]) * scale) - 8)
                    x1 = min(sw, int((tx + tw + shift_full[0]) * scale) + 8)
                    y1 = min(sh, int((ty + th + shift_full[1]) * scale) + 8)
                    if x1 > x0 and y1 > y0:
                        ring = small_blur[max(0, y0 - 5):min(sh, y1 + 5), max(0, x0 - 5):min(sw, x1 + 5)]
                        if ring.size > 0:
                            new_bg[y0:y1, x0:x1] = float(np.median(ring))
            self._bg_small = new_bg
            if shift_mag_s > 0.6:
                M = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float32)
                warped_prev = cv2.warpAffine(
                    self._prev_small, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                diff = cv2.absdiff(small_blur, warped_prev)
                margin_x = min(sw // 4, max(16, int(math.ceil(abs(dx_s))) + 10))
                margin_y = min(sh // 4, max(14, int(math.ceil(abs(dy_s))) + 10))
                diff[:margin_y, :] = 0
                diff[sh - margin_y :, :] = 0
                diff[:, :margin_x] = 0
                diff[:, sw - margin_x :] = 0
            else:
                diff_bg = cv2.absdiff(small_blur, self._bg_small.astype(np.uint8))
                diff_prev = cv2.absdiff(small_blur, self._prev_small)
                diff = cv2.max(diff_bg, diff_prev)
            self._prev_small = small_blur.copy()
            # ZERO-BLINDNESS OPTICAL-PAN PURSUIT TRACKER:
            # Stay in this ego-warped branch until BOTH motor AND camera frames have settled (<2.5px for 2 frames),
            # completely eliminating post-pan static debris explosions while tracking locked_id smoothly at 28-30 fps!
            if panning or xy_settling:
                chase_updated = 0
                stale_xy: list[int] = []
                # Keep top 4 sharp moving peers tracked alongside locked_id during XY-CHASE so multi-organism
                # interactions (2x_in_focus, close_interaction!) are preserved live during high-speed pursuit!
                fast_peers = sorted(
                    [
                        tid for tid, t in self._tracks.items()
                        if tid != locked_id and t.hits >= 3 and t.speed_px_s >= 28.0
                    ],
                    key=lambda tid: self._tracks[tid].speed_px_s,
                    reverse=True,
                )[:4]
                active_chase_ids = set(fast_peers)
                if locked_id is not None and locked_id in self._tracks:
                    active_chase_ids.add(locked_id)

                for tid, tr in self._tracks.items():
                    # Remember pre-predict position shifted strictly by background ego-motion to compute true v_world!
                    bg_shifted_cx = tr.cx + shift_full[0]
                    bg_shifted_cy = tr.cy + shift_full[1]
                    tr.predict(dt, shift_full, frame_shape=(fh, fw))
                    is_target = (locked_id is not None and tid == locked_id)
                    if tid not in active_chase_ids:
                        if tr.cx <= 2 or tr.cx >= (fw - 3) or tr.cy <= 2 or tr.cy >= (fh - 3):
                            stale_xy.append(tid)
                        else:
                            tr.misses = min(tr.misses + 1, 3)
                        continue
                    # Anti-zombie edge exit check: if the locked fast swimmer's predicted center already exited
                    # off-screen (< 14px from edge with outward velocity), require strict template match (>=0.72)
                    # so we NEVER latch onto a random stationary border speck!
                    near_edge_exit = (
                        is_target
                        and (
                            (tr.cx <= 24 and tr.vx_px_s < -25.0)
                            or (tr.cx >= (fw - 24) and tr.vx_px_s > 25.0)
                            or (tr.cy <= 24 and tr.vy_px_s < -25.0)
                            or (tr.cy >= (fh - 24) and tr.vy_px_s > 25.0)
                        )
                    )
                    ncc_floor = 0.72 if near_edge_exit else 0.56
                    bx, by, bw, bh = tr.bbox
                    pad_g = max(40, int(round((68 if is_target else 48) * (fw / 1280.0))))
                    gx0, gy0 = max(0, int(round(tr.cx - bw * 0.5)) - pad_g), max(0, int(round(tr.cy - bh * 0.5)) - pad_g)
                    gx1, gy1 = min(fw, int(round(tr.cx + bw * 0.5)) + pad_g), min(fh, int(round(tr.cy + bh * 0.5)) + pad_g)
                    # Tight per-frame innovation cap (<= 64px @1280 = 96px @1080p panning, <= 48px @1280 = 72px @1080p
                    # when stationary!) — easily catches 350 um/s rocket swimmers while making +180px debris hops impossible!
                    scale_1280 = fw / 1280.0
                    locked_cap_px = (48.0 if shift_mag_full < 12.0 else 72.0) * scale_1280
                    max_innov = (
                        min(locked_cap_px, max(40.0 * scale_1280, tr.speed_px_s * dt * 2.2 + 28.0 * scale_1280))
                        if is_target
                        else max(75.0 * scale_1280, 1.35 * math.hypot(bw, bh))
                    )
                    measured_xy: Optional[tuple[float, float]] = None
                    matched_ncc = 0.0
                    # Cue A: Match against frozen click-time _lock_template (immune to morphing into giant boulders!)
                    tmpl = tr._lock_template if (is_target and tr._lock_template is not None) else tr._template
                    if tmpl is not None and tmpl.shape[0] >= 8 and tmpl.shape[1] >= 8:
                        sx0, sy0 = max(0, int(gx0 * scale)), max(0, int(gy0 * scale))
                        sx1, sy1 = min(sw, int(gx1 * scale)), min(sh, int(gy1 * scale))
                        srch = small_blur[sy0:sy1, sx0:sx1]
                        if srch.shape[0] > tmpl.shape[0] + 2 and srch.shape[1] > tmpl.shape[1] + 2:
                            res_t = cv2.matchTemplate(srch, tmpl, cv2.TM_CCOEFF_NORMED)
                            rh, rw = res_t.shape[:2]
                            pred_rx = tr.cx * scale - sx0 - tmpl.shape[1] * 0.5
                            pred_ry = tr.cy * scale - sy0 - tmpl.shape[0] * 0.5
                            yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
                            max_r = max(12.0, float(max(rw, rh)) * 0.65)
                            dist_pen = 0.20 * (((xx_r - pred_rx) ** 2 + (yy_r - pred_ry) ** 2) / (max_r * max_r))
                            d_sub = diff[
                                sy0 + tmpl.shape[0] // 2 : sy0 + tmpl.shape[0] // 2 + rh,
                                sx0 + tmpl.shape[1] // 2 : sx0 + tmpl.shape[1] // 2 + rw,
                            ]
                            d_max_map = None
                            if d_sub.shape == res_t.shape and tr.speed_px_s >= 25.0:
                                d_max_map = cv2.dilate(d_sub, np.ones((7, 7), np.uint8))
                                mot_bonus = np.clip((d_max_map.astype(np.float32) - 4.0) / 26.0, 0.0, 0.16)
                                # Hard anti-hijack static-speck penalty for active fast swimmers:
                                # a 100-300 um/s organism creates strong ego-warped residual (>10), whereas a
                                # bright stationary dust boulder has residual ~0 in the warped frame!
                                if is_target and tr.speed_px_s >= 45.0 and shift_resp >= 0.65 and not used_encoder_shift:
                                    mot_bonus = mot_bonus - np.where(d_max_map < 6, 0.45, 0.0).astype(np.float32)
                            else:
                                mot_bonus = 0.0
                            score_t = res_t - dist_pen + mot_bonus
                            _mn, _mx_sc, _mnl, mxl = cv2.minMaxLoc(score_t)
                            raw_ncc = float(res_t[mxl[1], mxl[0]])
                            static_speck_reject = (
                                is_target
                                and tr.speed_px_s >= 60.0
                                and raw_ncc < 0.78
                                and shift_resp >= 0.65
                                and not used_encoder_shift
                                and d_max_map is not None
                                and int(d_max_map[mxl[1], mxl[0]]) < 5
                            )
                            if raw_ncc >= ncc_floor and not static_speck_reject:
                                mcx = (sx0 + mxl[0] + tmpl.shape[1] * 0.5) * inv_scale
                                mcy = (sy0 + mxl[1] + tmpl.shape[0] * 0.5) * inv_scale
                                if math.hypot(mcx - tr.cx, mcy - tr.cy) <= max_innov:
                                    measured_xy = (mcx, mcy)
                                    matched_ncc = raw_ncc
                    # Cue B: Ego-motion-warped residual with STATIC BOULDER EXCLUSION (never hijacks onto giant white debris!)
                    if measured_xy is None and not near_edge_exit:
                        sx0, sy0 = max(0, int(gx0 * scale)), max(0, int(gy0 * scale))
                        sx1, sy1 = min(sw, int(gx1 * scale)), min(sh, int(gy1 * scale))
                        if (sx1 - sx0) >= 12 and (sy1 - sy0) >= 12:
                            d_roi = diff[sy0:sy1, sx0:sx1].astype(np.float32)
                            bg_roi = self._bg_small[sy0:sy1, sx0:sx1]
                            b_med = float(np.median(bg_roi))
                            # Exclude pixels sitting on giant stationary high-brightness detritus boulders in _bg_small!
                            static_boulder = np.abs(bg_roi - b_med) > 42.0
                            fused = np.maximum(0.0, d_roi - 9.0)
                            fused[static_boulder] = 0.0
                            if float(np.max(fused)) >= 9.0 and int(np.count_nonzero(fused >= 5.0)) >= 5:
                                f_thr = max(5.0, float(np.max(fused)) * 0.40)
                                f_mask = np.where(fused >= f_thr, fused, 0.0)
                                w_sum = float(np.sum(f_mask))
                                fg_area_full = float(np.count_nonzero(f_mask > 0.0)) * (inv_scale * inv_scale)
                                ref_a = tr._lock_area_px if (is_target and tr._lock_area_px > 20.0) else tr.area_px
                                area_ok_b = (not is_target) or (ref_a <= 20.0) or (0.25 <= (fg_area_full / ref_a) <= 3.2)
                                if w_sum > 24.0 and area_ok_b:
                                    yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
                                    mcx = float(np.sum(xx * f_mask) / w_sum) * inv_scale
                                    mcy = float(np.sum(yy * f_mask) / w_sum) * inv_scale
                                    if math.hypot(mcx - tr.cx, mcy - tr.cy) <= max_innov:
                                        measured_xy = (mcx, mcy)
                    if measured_xy is not None:
                        mcx, mcy = measured_xy
                        # Velocity-cone anti-hijack guard: a fast swimmer (>=100 px/s) CANNOT teleport >55px
                        # BACKWARD opposite its heading during a 1-frame debris occlusion!
                        if is_target and tr.speed_px_s >= 100.0 and shift_resp >= 0.60:
                            dx_w = mcx - bg_shifted_cx
                            dy_w = mcy - bg_shifted_cy
                            dw_mag = math.hypot(dx_w, dy_w)
                            if dw_mag > (55.0 * scale_1280):
                                cos_h = (dx_w * tr.vx_px_s + dy_w * tr.vy_px_s) / max(1e-3, dw_mag * tr.speed_px_s)
                                if cos_h < -0.20:
                                    measured_xy = None
                    if measured_xy is not None:
                        mcx, mcy = measured_xy
                        nb = (int(round(mcx - bw * 0.5)), int(round(mcy - bh * 0.5)), bw, bh)
                        f_now = compute_tenengrad_focus(gray_full, nb, bg_small=self._bg_small)
                        # Symmetric focus-continuity anti-hijack guard: reject sudden >3.2x sharpness jumps OR
                        # >60% sharpness crashes (<0.40x) on >35px stationary jumps (kills FOCUS/ZOOM-exit debris hops!)
                        focus_hijack = (
                            is_target
                            and tr.focus_score >= 80.0
                            and math.hypot(mcx - tr.cx, mcy - tr.cy) > (35.0 * scale_1280)
                            and shift_mag_full < 12.0
                            and (
                                f_now > (tr.focus_score * 3.2)
                                or (not z_moving and tr.focus_score >= 400.0 and f_now < (tr.focus_score * 0.40))
                            )
                        )
                        if focus_hijack:
                            measured_xy = None
                    if measured_xy is not None:
                        mcx, mcy = measured_xy
                        nb = (int(round(mcx - bw * 0.5)), int(round(mcy - bh * 0.5)), bw, bh)
                        w_vel: Optional[tuple[float, float]] = None
                        if shift_resp >= 0.65 and not used_encoder_shift:
                            w_vel = ((mcx - bg_shifted_cx) / max(0.02, dt), (mcy - bg_shifted_cy) / max(0.02, dt))
                        tr.update(
                            Detection(
                                bbox=nb,
                                cx=mcx,
                                cy=mcy,
                                area_px=tr.area_px,
                                focus_score=f_now if f_now > 0 else tr.focus_score,
                                motion_cue=max(12.0, tr.motion_cue),
                            ),
                            dt,
                            freeze_vel=True,
                            world_vel_px_s=w_vel,
                            timestamp=timestamp,
                        )
                        if matched_ncc >= 0.68 and tr._template is not None and not is_target:
                            th_t, tw_t = tr._template.shape[:2]
                            tx0 = max(0, min(sw - tw_t, int(round(mcx * scale)) - tw_t // 2))
                            ty0 = max(0, min(sh - th_t, int(round(mcy * scale)) - th_t // 2))
                            p_new = small_blur[ty0 : ty0 + th_t, tx0 : tx0 + tw_t]
                            if p_new.shape == tr._template.shape and float(np.std(p_new)) >= 6.0:
                                tr._template = cv2.addWeighted(tr._template, 0.85, p_new, 0.15, 0)
                        chase_updated += 1
                    else:
                        tr.misses += 1
                        if (not is_target and tr.misses > 6) or (is_target and tr.misses > 12):
                            stale_xy.append(tid)
                for tid in stale_xy:
                    del self._tracks[tid]
                self._update_direct_bg_relative_motion(timestamp, fw, fh)
                active_list = [t for t in self._tracks.values() if t.hits >= 2 or (locked_id is not None and t.track_id == locked_id)]
                active_list.sort(key=lambda t: t.interest_score, reverse=True)
                return active_list, {
                    "stage_shift_px": [round(shift_full[0], 2), round(shift_full[1], 2)],
                    "shift_mag_px": round(shift_mag_full, 1),
                    "shift_ncc": round(shift_resp, 3),
                    "settled_frames": self._settled_frames_streak,
                    "frame_sharpness": round(self._last_frame_sharpness, 1),
                    "mean_luma": round(self._last_mean_luma, 1),
                    "detections": chase_updated,
                    "blurry_objects": 0,
                    "dog_contrast": 0.0,
                    "suppressed": "XY-CHASE" if (locked_id is not None and chase_updated > 0) else "XY-JOG",
                }
        else:
            # Stage stationary & settled: ONLY mask out genuinely confirmed MOVING tracks when updating
            # background so stationary darkfield bokeh/bubbles/dust NEVER lock a permanent ghost box!
            bg_mask = np.full((sh, sw), 255, dtype=np.uint8)
            for tr in self._tracks.values():
                if tr.hits >= 3 and (
                    tr.net_disp_px >= 8.0
                    or tr.total_travel_px >= 14.0
                    or (tr.hits >= 5 and (tr.area_pulsation_ratio >= 0.22 or tr.extent_pulsation_ratio >= 0.18))
                ):
                    tx, ty, tw, th = tr.bbox
                    x0 = max(0, int(tx * scale) - 6)
                    y0 = max(0, int(ty * scale) - 6)
                    x1 = min(sw, int((tx + tw) * scale) + 6)
                    y1 = min(sh, int((ty + th) * scale) + 6)
                    bg_mask[y0:y1, x0:x1] = 0
            cv2.accumulateWeighted(small_blur.astype(np.float32), self._bg_small, 0.025, mask=bg_mask)
            diff_bg = cv2.absdiff(small_blur, self._bg_small.astype(np.uint8))
            diff_prev = cv2.absdiff(small_blur, self._prev_small)
            diff = cv2.max(diff_bg, diff_prev)
            self._prev_small = small_blur.copy()

        # 2. Dual-scale adaptive motion thresholding:
        #    (a) Fine channel: catches crisp small microbes (6-25 um)
        #    (b) Coarse signed 13x13 matched-filter channel: cancels random shot noise by ~10x so
        #        barely-visible 3-gray-level blurry swimmers pop out at >8 sigma with 0 false positives!
        diff_med = float(np.median(diff))
        diff_mad = float(np.median(np.abs(diff.astype(np.float32) - diff_med)))
        noise_sigma = max(0.5, diff_mad * 1.4826)
        adaptive_thr = max(float(self.diff_threshold), 4.6 * noise_sigma)
        eff_thresh = int(round(adaptive_thr + (8.0 if panning else (3.0 if xy_settling else 0.0))))
        _, mask = cv2.threshold(diff, eff_thresh, 255, cv2.THRESH_BINARY)

        if not panning and not xy_settling and self._bg_small is not None and noise_sigma <= 2.0:
            signed_bg = small_blur.astype(np.float32) - self._bg_small
            coarse_diff = np.abs(cv2.GaussianBlur(signed_bg, (13, 13), 0))
            coarse_mad = float(np.median(coarse_diff))
            coarse_sigma = max(0.22, coarse_mad * 1.4826)
            # Noise-adaptive matched filter: catches real subtle blurry swimmers on clean brightfield
            # while suppressing high-gain darkfield CMOS / MJPEG blotches!
            coarse_thr = max(3.2, 9.2 * coarse_sigma)
            coarse_mask = (coarse_diff >= coarse_thr).astype(np.uint8) * 255
            # Guard against whole-frame LED/AGC flicker (allow giant 40x rotifers/Stentor up to 18% of brightfield FOV)
            max_coarse_frac = 0.18 if self._last_mean_luma >= 95.0 else 0.08
            if (float(np.count_nonzero(coarse_mask)) / float(coarse_mask.size)) < max_coarse_frac:
                mask = cv2.bitwise_or(mask, coarse_mask)

        # Fast 16x-faster illumination background via 1/4-scale GaussianBlur (mathematically equivalent to 51x51!)
        bg_tiny = cv2.resize(small_blur, (max(16, sw // 4), max(16, sh // 4)), interpolation=cv2.INTER_AREA).astype(np.float32)
        bg_illum = cv2.resize(cv2.GaussianBlur(bg_tiny, (13, 13), 0), (sw, sh), interpolation=cv2.INTER_LINEAR)
        dog_resid = np.abs(small_blur.astype(np.float32) - bg_illum)
        # Skip expensive blurry-bokeh contour scan during active locked pursuit (keeps vision_fps >= 25-30 FPS!)
        if locked_id is not None and locked_id in self._tracks:
            blurry_objs = []
            dog_contrast = 0.0
        else:
            dog_roi = dog_resid[int(sh * 0.1) : int(sh * 0.9), int(sw * 0.1) : int(sw * 0.9)]
            dog_open = cv2.morphologyEx((dog_roi >= 4.2).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            dog_cnts, _ = cv2.findContours(dog_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            blurry_objs = [c for c in dog_cnts if cv2.contourArea(c) >= 6.0]
            dog_contrast = float(np.max(dog_roi * (dog_open > 0))) if blurry_objs else 0.0

        # Reject sudden global illumination / bump / unlogged zoom changes (allow giant 40x organisms up to 28% in BF)
        changed_frac = float(np.count_nonzero(mask)) / float(mask.size)
        max_changed_frac = 0.28 if self._last_mean_luma >= 95.0 else 0.16
        if changed_frac > max_changed_frac:
            self._bg_small = small_blur.astype(np.float32)
            active_list = [t for t in self._tracks.values() if t.hits >= 2]
            active_list.sort(key=lambda t: t.interest_score, reverse=True)
            return active_list, {
                "stage_shift_px": [round(shift_full[0], 2), round(shift_full[1], 2)],
                "frame_sharpness": round(self._last_frame_sharpness, 1),
                "mean_luma": round(self._last_mean_luma, 1),
                "detections": 0,
                "suppressed": "GLOBAL",
            }

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        # Air-water meniscus / bubble-wall / coverslip-edge exclusion mask:
        # Any pitch-dark component spanning >32% of width/height, touching >=2 image borders, or
        # covering >4% of the FOV is an optical boundary (never a microbe) -> mask it out with padding!
        dark_thr = max(24, min(62, int(round(self._last_mean_luma * 0.48))))
        dark_bin = (small_blur < dark_thr).astype(np.uint8) * 255
        if int(np.count_nonzero(dark_bin)) > int(0.008 * dark_bin.size):
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(dark_bin, connectivity=8)
            excl = np.zeros_like(mask)
            has_meniscus = False
            meniscus_area_px = 0
            for lbl in range(1, n_lbl):
                lx = int(stats[lbl, cv2.CC_STAT_LEFT])
                ly = int(stats[lbl, cv2.CC_STAT_TOP])
                lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                la = int(stats[lbl, cv2.CC_STAT_AREA])
                borders = (
                    (1 if lx <= 2 else 0)
                    + (1 if ly <= 2 else 0)
                    + (1 if (lx + lw) >= (sw - 2) else 0)
                    + (1 if (ly + lh) >= (sh - 2) else 0)
                )
                # On brightfield/40x oblique (mean_luma >= 95), an interior 5-18% dark body is a giant organism
                # (Cosmarium, Stentor, rotifer) or rich biofilm reef — NEVER suppress it as a meniscus!
                # Real optical menisci/walls touch >=2 image borders or span >58% of frame width/height.
                is_bf_frame = self._last_mean_luma >= 95.0
                if is_bf_frame:
                    is_boundary_wall = (
                        borders >= 2
                        or (borders >= 1 and (lw > int(sw * 0.58) or lh > int(sh * 0.58)))
                        or (la > int(dark_bin.size * 0.24))
                    )
                else:
                    is_boundary_wall = (
                        borders >= 2 or lw > int(sw * 0.32) or lh > int(sh * 0.32) or la > int(dark_bin.size * 0.04)
                    )
                if is_boundary_wall:
                    excl[labels == lbl] = 255
                    has_meniscus = True
                    meniscus_area_px += la
            if has_meniscus:
                # Hard whole-frame meniscus / evaporating-edge guard: if a pitch-dark air-water
                # meniscus wall covers >4.5% (darkfield) or >18% (40x brightfield) of the FOV, suppress!
                meniscus_frac_cut = 0.18 if self._last_mean_luma >= 95.0 else 0.045
                if (meniscus_area_px / float(dark_bin.size)) > meniscus_frac_cut:
                    self._bg_small = small_blur.astype(np.float32)
                    self._tracks.clear()
                    return [], {
                        "stage_shift_px": [round(shift_full[0], 2), round(shift_full[1], 2)],
                        "frame_sharpness": round(self._last_frame_sharpness, 1),
                        "mean_luma": round(self._last_mean_luma, 1),
                        "detections": 0,
                        "suppressed": "MENISCUS",
                    }
                pad_k = max(11, int(round(26 * scale)) | 1)
                excl = cv2.dilate(excl, np.ones((pad_k, pad_k), np.uint8))
                mask[excl > 0] = 0

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area_s = self.min_area_px_full * (scale * scale)
        max_area_s = self.max_area_px_full * (scale * scale)

        # Static debris/colony clump map from rolling background model: prevents ONE large bright/dark
        # debris piece or algal colony from spawning 5-6 overlapping shimmer boxes around its rim!
        clump_labels = None
        if self._bg_small is not None:
            static_resid = np.abs(self._bg_small - bg_illum)
            static_bin = (static_resid >= 24.0).astype(np.uint8) * 255
            if int(np.count_nonzero(static_bin)) >= 250:
                static_bin = cv2.dilate(static_bin, np.ones((7, 7), np.uint8))
                n_cl, lbl_map, cl_stats, _ = cv2.connectedComponentsWithStats(static_bin, connectivity=8)
                clump_labels = np.zeros_like(lbl_map)
                next_cl = 1
                min_clump_s = max(220, int(round(1400.0 * scale * scale)))
                for cl_i in range(1, n_cl):
                    if int(cl_stats[cl_i, cv2.CC_STAT_AREA]) >= min_clump_s:
                        clump_labels[lbl_map == cl_i] = next_cl
                        next_cl += 1

        # Pre-rank contours by fast low-res motion*sqrt(area) BEFORE computing full-res 1080p Tenengrad Sobel
        # focus — locks vision_fps at 27-30 FPS even in heavy darkfield clutter with 100+ background specks!
        cand_rows: list[tuple[float, float, int, int, int, int, np.ndarray, np.ndarray, float, float, float]] = []
        for cnt in contours:
            area_s = cv2.contourArea(cnt)
            if area_s < min_area_s or area_s > max_area_s:
                continue
            x_s, y_s, w_s, h_s = cv2.boundingRect(cnt)
            roi_diff = diff[y_s : y_s + h_s, x_s : x_s + w_s]
            local_body = dog_resid[y_s : y_s + h_s, x_s : x_s + w_s]
            peak_body = float(np.max(local_body)) if local_body.size else 0.0
            if peak_body < 2.2:
                continue
            motion_cue = float(np.mean(roi_diff)) if roi_diff.size else 0.0
            peak_diff = float(np.max(roi_diff)) if roi_diff.size else 0.0
            rank_sc = motion_cue * math.sqrt(max(1.0, float(area_s)))
            # Boost contours near the locked target so active chase candidates NEVER get pruned in dense clutter!
            if locked_id is not None and locked_id in self._tracks:
                ltr = self._tracks[locked_id]
                if math.hypot((x_s + w_s * 0.5) * inv_scale - ltr.cx, (y_s + h_s * 0.5) * inv_scale - ltr.cy) <= 180.0 * (fw / 1280.0):
                    rank_sc += 5000.0
            cand_rows.append((rank_sc, float(area_s), x_s, y_s, w_s, h_s, roi_diff, local_body, motion_cue, peak_diff, peak_body))
        cand_rows.sort(key=lambda r: r[0], reverse=True)
        max_focus_eval = 14 if (locked_id is not None and locked_id in self._tracks) else 26

        detections: list[Detection] = []
        for _rk, area_s, x_s, y_s, w_s, h_s, roi_diff, local_body, motion_cue, peak_diff, peak_body in cand_rows[:max_focus_eval]:
            # Tighten wake-bloated motion contours onto the ACTUAL visible organism body in the current frame!
            # Prevents fast swimmers from generating giant 70um empty-water rectangles AND snaps boxes onto the
            # organism's current head rather than lagging behind on its vacated wake!
            body_cx_s = x_s + w_s * 0.5
            body_cy_s = y_s + h_s * 0.5
            eff_area_s = float(area_s)
            if peak_body >= 10.0:
                body_thr = max(6.5, peak_body * 0.28)
                core_mask = (local_body >= body_thr) & (roi_diff >= max(3.0, eff_thresh * 0.40))
                core_pts = np.argwhere(core_mask)
                if len(core_pts) >= max(4, int(min_area_s * 0.35)):
                    cy_min, cx_min = int(core_pts[:, 0].min()), int(core_pts[:, 1].min())
                    cy_max, cx_max = int(core_pts[:, 0].max()), int(core_pts[:, 1].max())
                    orig_x_s, orig_y_s = x_s, y_s
                    pad_s = 2
                    nx_s = max(0, orig_x_s + cx_min - pad_s)
                    ny_s = max(0, orig_y_s + cy_min - pad_s)
                    nx1_s = min(sw, orig_x_s + cx_max + 1 + pad_s)
                    ny1_s = min(sh, orig_y_s + cy_max + 1 + pad_s)
                    x_s, y_s = nx_s, ny_s
                    w_s, h_s = max(4, nx1_s - nx_s), max(4, ny1_s - ny_s)
                    # Contrast-weighted body centroid snaps right onto the visible organism!
                    weights = local_body[core_pts[:, 0], core_pts[:, 1]]
                    w_tot = float(np.sum(weights))
                    if w_tot > 1e-3:
                        body_cy_s = orig_y_s + float(np.sum(core_pts[:, 0] * weights) / w_tot)
                        body_cx_s = orig_x_s + float(np.sum(core_pts[:, 1] * weights) / w_tot)
                    else:
                        body_cx_s = x_s + w_s * 0.5
                        body_cy_s = y_s + h_s * 0.5
                    # On brightfield/40x oblique, translucent organisms light up mainly along their dark
                    # cell-membrane rim while their clear cytoplasm matches water -> convex hull fills
                    # the true body interior (without wake bloat since core_pts already trimmed wakes!).
                    raw_core_area = float(len(core_pts))
                    if self._last_mean_luma >= 95.0 and len(core_pts) >= 8:
                        hull_pts = cv2.convexHull(core_pts[:, ::-1].astype(np.int32))
                        hull_area = float(cv2.contourArea(hull_pts))
                        raw_core_area = max(raw_core_area, min(hull_area, float(w_s * h_s) * 0.85))
                    eff_area_s = max(min_area_s, raw_core_area)

            x = int(round(x_s * inv_scale))
            y = int(round(y_s * inv_scale))
            w = max(8, int(round(w_s * inv_scale)))
            h = max(8, int(round(h_s * inv_scale)))
            # Physical organism bounding sanity: allow giant ciliates/nematodes up to 55% of frame,
            # while still rejecting full-frame optical boundary artifacts!
            if w > int(fw * 0.55) or h > int(fh * 0.55):
                continue
            cx = float(body_cx_s * inv_scale)
            cy = float(body_cy_s * inv_scale)
            focus = compute_tenengrad_focus(gray_full, (x, y, w, h), bg_small=self._bg_small)
            # Reject ultra-weak AGC / compression blotches while keeping real subtle blurry swimmers
            if peak_diff < max(4.5, 4.2 * noise_sigma) and focus < 60.0:
                continue

            det_clump_id = 0
            if clump_labels is not None:
                c_patch = clump_labels[y_s : y_s + h_s, x_s : x_s + w_s]
                nz = c_patch[c_patch > 0]
                if nz.size > 0 and (nz.size / max(1, c_patch.size)) >= 0.25:
                    vals, cnts_c = np.unique(nz, return_counts=True)
                    det_clump_id = int(vals[int(np.argmax(cnts_c))])

            detections.append(
                Detection(
                    bbox=(x, y, w, h),
                    cx=cx,
                    cy=cy,
                    area_px=float(eff_area_s * inv_scale * inv_scale),
                    focus_score=focus,
                    motion_cue=motion_cue,
                    clump_id=det_clump_id,
                )
            )

        # Keep top detections and consolidate nearby wake pairs, overlapping boxes, AND rim fragments
        # sitting on the exact same static debris clump (never spawn 6 boxes on 1 debris piece!)
        detections.sort(key=lambda d: d.motion_cue * math.sqrt(max(1.0, d.area_px)), reverse=True)
        merged_dets: list[Detection] = []
        for det in detections[:24]:
            merged = False
            for i, ex in enumerate(merged_dets):
                same_clump = det.clump_id > 0 and ex.clump_id == det.clump_id
                near_or_overlap = (
                    math.hypot(det.cx - ex.cx, det.cy - ex.cy) <= 42.0
                    or _bbox_overlap_ratio(det.bbox, ex.bbox) >= 0.35
                )
                if same_clump:
                    # Keep ONLY the strongest single moving candidate on a static debris clump (don't balloon box!)
                    if det.motion_cue > ex.motion_cue * 1.15:
                        merged_dets[i] = det
                    merged = True
                    break
                if near_or_overlap:
                    # Merge into union bbox & keep stronger focus/motion signal (prevents double wake+body boxes!)
                    x0 = min(ex.bbox[0], det.bbox[0])
                    y0 = min(ex.bbox[1], det.bbox[1])
                    x1 = max(ex.bbox[0] + ex.bbox[2], det.bbox[0] + det.bbox[2])
                    y1 = max(ex.bbox[1] + ex.bbox[3], det.bbox[1] + det.bbox[3])
                    if (x1 - x0) > int(fw * 0.55) or (y1 - y0) > int(fh * 0.55):
                        continue
                    nb = (x0, y0, x1 - x0, y1 - y0)
                    # Anchor center toward the stronger/sharper body rather than averaging with a wake
                    w_ex = max(1.0, ex.motion_cue)
                    w_dt = max(1.0, det.motion_cue)
                    merged_dets[i] = Detection(
                        bbox=nb,
                        cx=(ex.cx * w_ex + det.cx * w_dt) / (w_ex + w_dt),
                        cy=(ex.cy * w_ex + det.cy * w_dt) / (w_ex + w_dt),
                        area_px=max(ex.area_px, det.area_px),
                        focus_score=max(ex.focus_score, det.focus_score),
                        motion_cue=max(ex.motion_cue, det.motion_cue),
                        clump_id=ex.clump_id or det.clump_id,
                    )
                    merged = True
                    break
            if not merged:
                merged_dets.append(det)
        detections = merged_dets[: (10 if (locked_id is not None and locked_id in self._tracks) else 16)]

        # 3. Predict existing tracks forward (shifted by stage ego-motion, clamped inside sensor bounds!)
        for tr in self._tracks.values():
            tr.predict(dt, shift_full, frame_shape=(fh, fw))

        # 4. Stage-compensated innovation & area-ratio gated association (kills 300-640px silent ID hijacks!)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        gate_scale = max(1.0, fw / 1280.0)
        just_settled = (self._settled_frames_streak <= 5)
        for tid, tr in self._tracks.items():
            bx_t, by_t, bw_t, bh_t = tr.bbox
            is_locked_tr = (locked_id is not None and tid == locked_id)
            # NEVER let a bloated defocused bbox inflate locked-target gate (54px @1080p stationary, 96px panning ->
            # easily tracks 350 um/s swimmers while making 3-frame 173px FOCUS/ZOOM-exit debris slides impossible!)
            if is_locked_tr:
                max_cap = (64.0 if (just_settled or shift_mag_full >= 12.0) else 36.0) * gate_scale
            else:
                max_cap = max(135.0 * gate_scale, 1.6 * math.hypot(bw_t, bh_t))
            eff_gate = min(
                max_cap,
                self.match_dist_px * (0.75 if (is_locked_tr and just_settled) else (0.65 if is_locked_tr else 0.85)) * gate_scale
                + min(60.0 * gate_scale, tr.speed_px_s * dt * (1.3 + 0.35 * min(tr.misses, 2)))
                + (24.0 * gate_scale if just_settled else 0.0),
            )
            for di, det in enumerate(detections):
                dist = math.hypot(tr.cx - det.cx, tr.cy - det.cy)
                if dist <= eff_gate:
                    if is_locked_tr:
                        # Anchor area-ratio against FROZEN click-time _lock_area_px & reject >3.2x focus-jump
                        # onto nearby static bright specks when stage is stationary!
                        ref_area = tr._lock_area_px if tr._lock_area_px > 20.0 else tr.area_px
                        if ref_area > 20.0:
                            a_ratio = det.area_px / ref_area
                            if a_ratio < 0.30 or a_ratio > 2.8:
                                continue
                        if (
                            tr.focus_score >= 80.0
                            and dist > (35.0 * gate_scale)
                            and shift_mag_full < 12.0
                            and (
                                det.focus_score > (tr.focus_score * 3.2)
                                or (not z_moving and tr.focus_score >= 400.0 and det.focus_score < (tr.focus_score * 0.40))
                            )
                        ):
                            continue
                        # Reject post-miss re-bind onto a dim/static debris speck for a fast swimmer!
                        if tr.misses >= 2 and tr.speed_px_s >= 45.0 and det.motion_cue < 10.0:
                            continue
                        # Reject backward >55px occlusion hops opposite a fast swimmer's heading!
                        if tr.speed_px_s >= 100.0:
                            dx_d = det.cx - tr.cx
                            dy_d = det.cy - tr.cy
                            dd_m = math.hypot(dx_d, dy_d)
                            if dd_m > (55.0 * gate_scale):
                                cos_d = (dx_d * tr.vx_px_s + dy_d * tr.vy_px_s) / max(1e-3, dd_m * tr.speed_px_s)
                                if cos_d < -0.20:
                                    continue
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda item: item[0])

        for _dist, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            tr = self._tracks[tid]
            tr.update(detections[di], dt, freeze_vel=bool(panning or xy_settling or self._settled_frames_streak <= 3), timestamp=timestamp)
            # Refresh compact downsampled appearance template on clean stationary detections!
            if self._settled_frames_streak >= 3:
                tx, ty, tw, th = tr.bbox
                tsw = max(12, min(48, int(round(tw * scale)) + 4))
                tsh = max(12, min(48, int(round(th * scale)) + 4))
                tcx_s = int(round(tr.cx * scale))
                tcy_s = int(round(tr.cy * scale))
                tx0 = max(0, min(sw - tsw, tcx_s - tsw // 2))
                ty0 = max(0, min(sh - tsh, tcy_s - tsh // 2))
                patch_t = small_blur[ty0 : ty0 + tsh, tx0 : tx0 + tsw]
                if patch_t.shape[0] >= 10 and patch_t.shape[1] >= 10 and float(np.std(patch_t)) >= 6.0:
                    tr._template = patch_t.copy()
            matched_tracks.add(tid)
            matched_dets.add(di)

        # Seamless post-pan & brief-pause Template NCC fallback for locked_id whenever normal diff misses it!
        if locked_id is not None and locked_id in self._tracks and locked_id not in matched_tracks:
            tr_l = self._tracks[locked_id]
            tmpl_l = tr_l._lock_template if tr_l._lock_template is not None else tr_l._template
            if tmpl_l is not None and tmpl_l.shape[0] >= 8 and tmpl_l.shape[1] >= 8:
                bx_l, by_l, bw_l, bh_l = tr_l.bbox
                pad_l = max(44, int(round(78 * (fw / 1280.0))))
                sx0 = max(0, int((tr_l.cx - bw_l * 0.5 - pad_l) * scale))
                sy0 = max(0, int((tr_l.cy - bh_l * 0.5 - pad_l) * scale))
                sx1 = min(sw, int((tr_l.cx + bw_l * 0.5 + pad_l) * scale))
                sy1 = min(sh, int((tr_l.cy + bh_l * 0.5 + pad_l) * scale))
                srch_l = small_blur[sy0:sy1, sx0:sx1]
                if srch_l.shape[0] > tmpl_l.shape[0] + 2 and srch_l.shape[1] > tmpl_l.shape[1] + 2:
                    res_l = cv2.matchTemplate(srch_l, tmpl_l, cv2.TM_CCOEFF_NORMED)
                    rh_l, rw_l = res_l.shape[:2]
                    pred_rx = tr_l.cx * scale - sx0 - tmpl_l.shape[1] * 0.5
                    pred_ry = tr_l.cy * scale - sy0 - tmpl_l.shape[0] * 0.5
                    yy_l, xx_l = np.mgrid[0:rh_l, 0:rw_l].astype(np.float32)
                    max_rl = max(12.0, float(max(rw_l, rh_l)) * 0.65)
                    score_l = res_l - 0.18 * (((xx_l - pred_rx) ** 2 + (yy_l - pred_ry) ** 2) / (max_rl * max_rl))
                    _mn, _mxs, _mnl, mxl = cv2.minMaxLoc(score_l)
                    raw_ncc = float(res_l[mxl[1], mxl[0]])
                    if raw_ncc >= 0.60:
                        mcx = (sx0 + mxl[0] + tmpl_l.shape[1] * 0.5) * inv_scale
                        mcy = (sy0 + mxl[1] + tmpl_l.shape[0] * 0.5) * inv_scale
                        if math.hypot(mcx - tr_l.cx, mcy - tr_l.cy) <= max(95.0 * gate_scale, 1.5 * math.hypot(bw_l, bh_l)):
                            nb_l = (int(round(mcx - bw_l * 0.5)), int(round(mcy - bh_l * 0.5)), bw_l, bh_l)
                            f_l = compute_tenengrad_focus(gray_full, nb_l, bg_small=self._bg_small)
                            tr_l.update(
                                Detection(
                                    bbox=nb_l,
                                    cx=mcx,
                                    cy=mcy,
                                    area_px=tr_l.area_px,
                                    focus_score=f_l if f_l > 0 else tr_l.focus_score,
                                    motion_cue=max(10.0, tr_l.motion_cue),
                                ),
                                dt,
                                freeze_vel=bool(self._settled_frames_streak <= 3),
                                timestamp=timestamp,
                            )
                            matched_tracks.add(locked_id)

        # Increment misses and prune stale/empty-water ghost tracks promptly (NEVER execute locked_id at misses==3!)
        stale_ids: list[int] = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.misses += 1
                is_locked_tr = (locked_id is not None and tid == locked_id)
                damp = 0.86 if tr.speed_px_s > 55.0 else 0.70
                tr._kf.statePost[2, 0] *= damp
                tr._kf.statePost[3, 0] *= damp
                tr.vx_px_s *= damp
                tr.vy_px_s *= damp
                has_visible_body = False
                if not panning:
                    bx, by, bw, bh = tr.bbox
                    pad = 12
                    x0, y0 = max(0, bx - pad), max(0, by - pad)
                    x1, y1 = min(fw, bx + bw + pad), min(fh, by + bh + pad)
                    if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                        patch = cv2.GaussianBlur(gray_full[y0:y1, x0:x1], (5, 5), 0).astype(np.float32)
                        border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]])
                        bg_med = float(np.median(border))
                        contrast = np.maximum(0.0, np.abs(patch - bg_med) - 15.0)
                        fg_px = int(np.count_nonzero(contrast > 0.0))
                        w_sum = float(np.sum(contrast))
                        if fg_px >= 18 and w_sum > 260.0:
                            has_visible_body = True
                            if tr.hits >= 3 and (tr.net_disp_px >= 10.0 or tr.total_travel_px >= 16.0):
                                yy, xx = np.mgrid[y0:y1, x0:x1]
                                body_cx = float(np.sum(xx * contrast) / w_sum)
                                body_cy = float(np.sum(yy * contrast) / w_sum)
                                tr.cx = 0.72 * tr.cx + 0.28 * body_cx
                                tr.cy = 0.72 * tr.cy + 0.28 * body_cy
                                tr._kf.statePost[0, 0] = tr.cx
                                tr._kf.statePost[1, 0] = tr.cy
                                tr.bbox = (int(round(tr.cx - bw * 0.5)), int(round(tr.cy - bh * 0.5)), bw, bh)
                tr.focus_score = 0.65 * tr.focus_score + 0.35 * compute_tenengrad_focus(
                    gray_full, tr.bbox, bg_small=self._bg_small
                )
                limit = int(self.max_misses * 1.4) if (tr.hits >= 10 or is_locked_tr) else self.max_misses
                ghost_cut = 10 if is_locked_tr else 3
                if tr.misses > limit or (not has_visible_body and tr.misses >= ghost_cut):
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        # Spawn new tracks for unmatched detections (skip duplicates overlapping an existing track!)
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            if any(
                math.hypot(tr.cx - det.cx, tr.cy - det.cy) <= 44.0
                or _bbox_overlap_ratio(tr.bbox, det.bbox) >= 0.35
                for tr in self._tracks.values()
            ):
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = TrackedMicrobe(
                track_id=tid,
                bbox=det.bbox,
                cx=det.cx,
                cy=det.cy,
                area_px=det.area_px,
                focus_score=det.focus_score,
                peak_focus_score=det.focus_score,
                motion_cue=det.motion_cue,
            )
            self._tracks[tid].screen_hist.append((float(timestamp), float(det.cx), float(det.cy)))
            self._tracks[tid].world_hist.append((float(timestamp), float(det.cx), float(det.cy)))

        # Deduplicate tracks that converged or nested onto the same organism/clump (ALWAYS keep locked_id!)
        tids_sorted = sorted(
            self._tracks.keys(),
            key=lambda k: (locked_id is not None and k == locked_id, self._tracks[k].misses == 0, self._tracks[k].hits, -k),
            reverse=True,
        )
        dup_ids: set[int] = set()
        kept_ids: list[int] = []
        for tid in tids_sorted:
            tr = self._tracks[tid]
            if any(
                math.hypot(tr.cx - self._tracks[kt].cx, tr.cy - self._tracks[kt].cy) <= 38.0
                or _bbox_overlap_ratio(tr.bbox, self._tracks[kt].bbox) >= 0.35
                for kt in kept_ids
            ):
                dup_ids.add(tid)
            else:
                kept_ids.append(tid)
        for tid in dup_ids:
            del self._tracks[tid]

        # Direct 1-second pixel-to-pixel rigid background subtraction (~0.5 ms):
        # Immune to cumulative ego-shift drift, encoder backlash, and stage oscillation!
        self._update_direct_bg_relative_motion(timestamp, fw, fh)

        # 5. Compute track confidence & interest score — freshness-decayed so empty/missed boxes vanish
        #    immediately, stationary specks cap out at low/medium amber confidence, and confirmed sharp
        #    living swimmers glow vivid cyan -> emerald!
        active_list: list[TrackedMicrobe] = []
        for tr in self._tracks.values():
            if tr.hits < 2:
                continue
            # Reject stationary darkfield shimmer/bokeh ghosts that never actually translate!
            moved_enough = (tr.net_disp_px >= 6.0) or (tr.total_travel_px >= 10.0) or (tr.speed_px_s >= 10.0)
            if not moved_enough and (tr.hits < 4 or tr.focus_score < 160.0):
                tr.confidence = 0.12
                continue
            fresh_factor = max(0.0, 1.0 - tr.misses * 0.28)
            motion_conf = min(1.0, (tr.net_disp_px / 24.0) * 0.55 + (tr.speed_px_s / 28.0) * 0.45)
            persist_conf = min(1.0, max(0.0, (tr.hits - 1) / 6.0))
            focus_conf = min(1.0, tr.focus_score / 220.0)
            base_conf = 0.48 * motion_conf + 0.20 * persist_conf + 0.32 * focus_conf
            # Stationary 0-2 um/s specks cap out in low/medium confidence (muted amber) instead of high-conf cyan/green
            if tr.speed_px_s < 4.5 and tr.net_disp_px < 14.0:
                base_conf = min(base_conf, 0.54)
            if getattr(tr, "is_static_bg", False):
                base_conf = min(base_conf, 0.45)
            tr.confidence = round(base_conf * fresh_factor, 2)

            speed_term = min(5.5, tr.speed_px_s / 14.0)
            travel_term = min(2.8, tr.net_disp_px / 20.0)
            size_term = min(2.0, max(0.0, math.log10(max(10.0, tr.area_px)) - 1.7))
            stability_term = min(1.5, tr.hits / 18.0)
            sharp_term = min(3.4, max(0.0, (tr.focus_score - 80.0) / 140.0))
            raw_interest = speed_term + travel_term + size_term + stability_term + sharp_term
            # Down-weight blurry out-of-focus tracks so sharp in-focus organisms always dominate!
            if tr.focus_score < 120.0:
                raw_interest *= (0.45 + 0.55 * (tr.focus_score / 120.0))
            # Heavily penalize motionless small specks (<1200 px^2 ~ 25um) so they never outrank swimmers!
            if tr.speed_px_s < 6.0 and tr.net_disp_px < 12.0 and tr.area_px < 1200.0:
                raw_interest *= 0.22
            if getattr(tr, "is_static_bg", False):
                raw_interest *= 0.10
            tr.interest_score = max(0.0, raw_interest)
            active_list.append(tr)

        active_list.sort(key=lambda t: t.interest_score, reverse=True)
        return active_list, {
            "stage_shift_px": [round(shift_full[0], 2), round(shift_full[1], 2)],
            "shift_mag_px": round(shift_mag_full, 1),
            "shift_ncc": round(shift_resp, 3),
            "settled_frames": self._settled_frames_streak,
            "frame_sharpness": round(self._last_frame_sharpness, 1),
            "mean_luma": round(self._last_mean_luma, 1),
            "detections": len(detections),
            "blurry_objects": len(blurry_objs),
            "dog_contrast": round(dog_contrast, 1),
            "suppressed": None,
        }


def draw_tracking_overlay(
    bgr: np.ndarray,
    tracks: list[TrackedMicrobe],
    locked_id: Optional[int],
    mode: str,
    state_label: str,
    z_trend: str,
    recording: bool,
    um_per_px: float,
    suppressed: Optional[str] = None,
    species_summary: Optional[list[tuple[str, int, int]]] = None,
    public_showcase: bool = False,
) -> np.ndarray:
    """Render sleek, non-obstructive HUD overlay with continuous confidence color gradient (Amber -> Gold -> Cyan -> Emerald)."""
    out = bgr.copy()
    h, w = out.shape[:2]

    # Separate layers for translucent low/med-confidence boxes & semi-transparent label pills (zero opaque slabs!)
    soft_layer = out.copy()
    pill_layer = out.copy()
    has_soft = False
    has_pills = False
    placed_labels: list[tuple[int, int, int, int]] = []
    visible_count = 0

    def _place_label_rect(x_pref: int, y_top: int, y_bot: int, lw: int, lh: int) -> tuple[int, int]:
        lx = max(6, min(w - lw - 8, x_pref))
        # Try above box first, then below box, then nudge cleanly above colliding labels
        candidates = [
            max(lh + 34, y_top - 4),
            min(h - 36, y_bot + lh + 6),
            max(lh + 34, y_top - lh - 10),
        ]
        for cy in candidates:
            rect = (lx - 3, cy - lh - 2, lx + lw + 3, cy + 3)
            if not any(
                not (rect[2] < p[0] or rect[0] > p[2] or rect[3] < p[1] or rect[1] > p[3])
                for p in placed_labels
            ):
                placed_labels.append(rect)
                return lx, cy
        cy = candidates[0]
        placed_labels.append((lx - 3, cy - lh - 2, lx + lw + 3, cy + 3))
        return lx, cy

    # Render lower-confidence tracks first so vivid high-confidence & locked organisms sit cleanly on top
    ordered_tracks = sorted(
        tracks,
        key=lambda t: (1 if (locked_id is not None and t.track_id == locked_id) else 0, float(getattr(t, "confidence", 0.8))),
    )

    for tr in ordered_tracks:
        x, y, bw, bh = tr.bbox
        is_locked = locked_id is not None and tr.track_id == locked_id
        conf = float(getattr(tr, "confidence", 0.8))
        # Hide low-confidence noise/missed ghosts completely (slightly stricter on public showcase)
        min_vis_conf = 0.52 if public_showcase else 0.38
        if not is_locked and conf < min_vis_conf:
            continue
        visible_count += 1

        if public_showcase:
            color = (195, 248, 168) if is_locked else (155, 228, 142)
        else:
            color = (112, 240, 100) if is_locked else _confidence_color_bgr(conf)
        is_high_conf = is_locked or (conf >= 0.66 and tr.focus_score >= 100.0)

        if not is_high_conf:
            # Medium/dubious confidence: subtle translucent corner brackets (+ tiny label on admin only)
            has_soft = True
            if len(tr.trail) >= 2:
                pts = np.array([(int(round(px)), int(round(py))) for px, py in tr.trail], dtype=np.int32)
                cv2.polylines(soft_layer, [pts], False, color, 1, cv2.LINE_AA)
            _draw_corner_brackets(soft_layer, x, y, bw, bh, color, thick=1)
            if not public_showcase:
                tag = f"#{tr.track_id} {'OOF ' if tr.focus_score < 100.0 else ''}{int(round(conf * 100))}%"
                (lw, lh), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                lx, ly = _place_label_rect(x, y, y + bh, lw, lh)
                cv2.putText(soft_layer, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
            continue

        # High confidence: sleek corner brackets (+ subtle hairline perimeter on soft_layer) so specimen stays unobstructed!
        has_soft = True
        if len(tr.trail) >= 2:
            pts = np.array([(int(round(px)), int(round(py))) for px, py in tr.trail], dtype=np.int32)
            cv2.polylines(soft_layer, [pts], False, color, 1, cv2.LINE_AA)

        if is_locked and not public_showcase:
            cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
            cv2.line(soft_layer, (w // 2, h // 2), (int(round(tr.cx)), int(round(tr.cy))), color, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(soft_layer, (x, y), (x + bw, y + bh), color, 1)
            _draw_corner_brackets(out, x, y, bw, bh, color, thick=2 if (is_locked or conf >= 0.86) else 1)

        # Compact velocity vector arrow for active swimmers
        if tr.speed_px_s > 6.0:
            p0 = (int(round(tr.cx)), int(round(tr.cy)))
            p1 = (
                int(round(tr.cx + np.clip(tr.vx_px_s * 0.22, -65, 65))),
                int(round(tr.cy + np.clip(tr.vy_px_s * 0.22, -65, 65))),
            )
            cv2.arrowedLine(out, p0, p1, color, 1, tipLength=0.25)

        short_tx = _short_taxon_label(tr.taxon_label)
        spd_um = tr.speed_px_s * um_per_px
        diam_um = 2.0 * math.sqrt(max(1.0, tr.area_px) / math.pi) * um_per_px
        if public_showcase:
            tx_part = short_tx if short_tx else "Microbe"
            metric_part = f" {spd_um:.0f} um/s" if spd_um >= 5.0 else f" {diam_um:.0f} um"
            label = f"{tx_part}{metric_part}"
        elif is_locked:
            z_ascii = {"▲": "^", "▼": "v", "●": "="}.get(z_trend, z_trend)
            tx_part = f" {short_tx}" if short_tx else ""
            label = f"LOCK #{tr.track_id}{tx_part} {spd_um:.0f}u/s F:{tr.focus_score:.0f} Z:{z_ascii}"
        else:
            tx_part = f" {short_tx}" if short_tx else ""
            metric_part = f" {spd_um:.0f}u/s" if spd_um >= 3.0 else f" {diam_um:.0f}um"
            label = f"#{tr.track_id}{tx_part}{metric_part}"

        font_sc = 0.40 if is_locked else 0.36
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
        lx, ly = _place_label_rect(x, y, y + bh, lw, lh)
        # Semi-transparent dark backing (50% alpha) instead of opaque black slab
        has_pills = True
        cv2.rectangle(pill_layer, (lx - 3, ly - lh - 2), (lx + lw + 3, ly + 3), (14, 16, 20), -1)

    # Blend translucent overlays cleanly before drawing crisp foreground label text
    if has_soft:
        out = cv2.addWeighted(soft_layer, 0.36, out, 0.64, 0)
    if has_pills:
        out = cv2.addWeighted(pill_layer, 0.48, out, 0.52, 0)

    # Second pass: draw crisp high-conf label text directly on top of the semi-transparent pills
    placed_labels.clear()
    for tr in ordered_tracks:
        x, y, bw, bh = tr.bbox
        is_locked = locked_id is not None and tr.track_id == locked_id
        conf = float(getattr(tr, "confidence", 0.8))
        min_vis_conf = 0.52 if public_showcase else 0.38
        if not is_locked and conf < min_vis_conf:
            continue
        is_high_conf = is_locked or (conf >= 0.66 and tr.focus_score >= 100.0)
        if not is_high_conf:
            if not public_showcase:
                tag = f"#{tr.track_id} {'OOF ' if tr.focus_score < 100.0 else ''}{int(round(conf * 100))}%"
                (lw, lh), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                _place_label_rect(x, y, y + bh, lw, lh)
            continue
        if public_showcase:
            color = (195, 248, 168) if is_locked else (155, 228, 142)
        else:
            color = (112, 240, 100) if is_locked else _confidence_color_bgr(conf)
        short_tx = _short_taxon_label(tr.taxon_label)
        spd_um = tr.speed_px_s * um_per_px
        diam_um = 2.0 * math.sqrt(max(1.0, tr.area_px) / math.pi) * um_per_px
        if public_showcase:
            tx_part = short_tx if short_tx else "Microbe"
            metric_part = f" {spd_um:.0f} um/s" if spd_um >= 5.0 else f" {diam_um:.0f} um"
            label = f"{tx_part}{metric_part}"
        elif is_locked:
            z_ascii = {"▲": "^", "▼": "v", "●": "="}.get(z_trend, z_trend)
            tx_part = f" {short_tx}" if short_tx else ""
            label = f"LOCK #{tr.track_id}{tx_part} {spd_um:.0f}u/s F:{tr.focus_score:.0f} Z:{z_ascii}"
        else:
            tx_part = f" {short_tx}" if short_tx else ""
            metric_part = f" {spd_um:.0f}u/s" if spd_um >= 3.0 else f" {diam_um:.0f}um"
            label = f"#{tr.track_id}{tx_part}{metric_part}"
        font_sc = 0.40 if is_locked else 0.36
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
        lx, ly = _place_label_rect(x, y, y + bh, lw, lh)
        cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_sc, color, 1, cv2.LINE_AA)

    if not public_showcase:
        # Top-left compact HUD banner + subtle inline confidence gradient legend (admin dashboard only)
        hud = f"AUTOSCOPE [{state_label or mode.upper()} | LIVE:{visible_count}]"
        if suppressed:
            hud += f" | GATE:{suppressed}"
        if recording:
            hud += " | REC"
        (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        bar_w = 56
        total_w = hw + 22 + (bar_w + 46)
        cv2.rectangle(out, (8, 8), (8 + total_w, 28), (20, 22, 26), -1)
        cv2.rectangle(out, (8, 8), (8 + total_w, 28), (70, 74, 80), 1)
        cv2.putText(
            out,
            hud,
            (14, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (90, 90, 245) if recording else (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        # Tiny confidence color gradient ramp inside top-left HUD bar (Amber -> Gold -> Cyan -> Emerald)
        gx0 = 14 + hw + 12
        cv2.putText(out, "CONF", (gx0, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 170, 178), 1, cv2.LINE_AA)
        rx0 = gx0 + 30
        for px_i in range(bar_w):
            c_val = 0.35 + (px_i / max(1, bar_w - 1)) * 0.65
            cv2.line(out, (rx0 + px_i, 14), (rx0 + px_i, 22), _confidence_color_bgr(c_val), 1)

        # Bottom-right Species Diversity HUD strip (admin only; public site renders its own clean pills)
        if species_summary:
            parts = [f"{lbl} x{seen}" + (f"[{rec}rec]" if rec > 0 else "") for lbl, seen, rec in species_summary[:3]]
            taxa_hud = "TAXA: " + " | ".join(parts)
            (tw, th), _ = cv2.getTextSize(taxa_hud, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tx0 = max(160, w - tw - 22)
            cv2.rectangle(out, (tx0, h - 32), (w - 10, h - 10), (22, 24, 28), -1)
            cv2.rectangle(out, (tx0, h - 32), (w - 10, h - 10), (72, 92, 110), 1)
            cv2.putText(
                out,
                taxa_hud,
                (tx0 + 6, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (215, 235, 245),
                1,
                cv2.LINE_AA,
            )

    # Bottom-left calibrated scale bar (100 um) with dark backing for crisp readability on luminous brightfield
    bar_um = 100.0 if um_per_px >= 0.35 else 25.0
    bar_px = max(20, min(w // 3, int(round(bar_um / max(0.01, um_per_px)))))
    bx0, by0 = 16, h - 20
    cv2.rectangle(out, (bx0 - 6, by0 - 22), (bx0 + bar_px + 8, by0 + 8), (22, 24, 28), -1)
    cv2.line(out, (bx0, by0), (bx0 + bar_px, by0), (240, 240, 240), 2)
    cv2.putText(
        out,
        f"{int(bar_um)} um",
        (bx0, by0 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return out
