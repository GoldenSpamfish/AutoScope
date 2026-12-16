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
    _kf: cv2.KalmanFilter = field(repr=False, default=None)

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
        kf.processNoiseCov = np.diag([4.0, 4.0, 25.0, 25.0]).astype(np.float32)
        kf.measurementNoiseCov = np.diag([9.0, 9.0]).astype(np.float32)
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 50.0
        kf.statePost = np.array([[self.cx], [self.cy], [0.0], [0.0]], dtype=np.float32)
        self._kf = kf
        self.trail.append((self.cx, self.cy))

    def predict(self, dt: float, stage_shift_px: tuple[float, float]) -> None:
        dt_clamped = max(0.01, min(0.5, float(dt)))
        # Shift prior position & trail by measured stage ego-motion so tracker rides with stage motion
        sx, sy = stage_shift_px
        self._kf.statePost[0, 0] += sx
        self._kf.statePost[1, 0] += sy
        if abs(sx) > 0.1 or abs(sy) > 0.1:
            self.trail = deque(((px + sx, py + sy) for px, py in self.trail), maxlen=22)
        self._kf.transitionMatrix[0, 2] = dt_clamped
        self._kf.transitionMatrix[1, 3] = dt_clamped
        pred = self._kf.predict()
        self.cx = float(pred[0, 0])
        self.cy = float(pred[1, 0])
        self.vx_px_s = float(pred[2, 0])
        self.vy_px_s = float(pred[3, 0])
        x, y, bw, bh = self.bbox
        self.bbox = (int(round(self.cx - bw * 0.5)), int(round(self.cy - bh * 0.5)), bw, bh)
        self.age_frames += 1

    def update(self, det: Detection, dt: float) -> None:
        prev_cx, prev_cy = self.cx, self.cy
        meas = np.array([[det.cx], [det.cy]], dtype=np.float32)
        est = self._kf.correct(meas)
        self.cx = float(est[0, 0])
        self.cy = float(est[1, 0])
        self.vx_px_s = float(est[2, 0])
        self.vy_px_s = float(est[3, 0])
        # Smooth bbox width/height via EMA & anchor on Kalman center to eliminate box flutter!
        _ox, _oy, old_w, old_h = self.bbox
        _nx, _ny, new_w, new_h = det.bbox
        sm_w = max(12, int(round(0.72 * old_w + 0.28 * new_w)))
        sm_h = max(12, int(round(0.72 * old_h + 0.28 * new_h)))
        self.bbox = (int(round(self.cx - sm_w * 0.5)), int(round(self.cy - sm_h * 0.5)), sm_w, sm_h)
        self.area_px = 0.7 * self.area_px + 0.3 * det.area_px if self.area_px > 0 else det.area_px
        self.focus_score = 0.6 * self.focus_score + 0.4 * det.focus_score if self.focus_score > 0 else det.focus_score
        self.peak_focus_score = max(self.peak_focus_score * 0.996, self.focus_score)
        self.motion_cue = 0.7 * self.motion_cue + 0.3 * det.motion_cue
        self.hits += 1
        self.misses = 0
        self.trail.append((self.cx, self.cy))
        step = math.hypot(self.cx - prev_cx, self.cy - prev_cy)
        if step < 250.0:
            self.total_travel_px += step

    @property
    def speed_px_s(self) -> float:
        return math.hypot(self.vx_px_s, self.vy_px_s)

    @property
    def net_disp_px(self) -> float:
        return math.hypot(self.cx - self.start_cx, self.cy - self.start_cy)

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
            "focus_score": round(self.focus_score, 1),
            "peak_focus_score": round(self.peak_focus_score, 1),
            "hits": self.hits,
            "misses": self.misses,
            "age_frames": self.age_frames,
            "taxon_label": self.taxon_label or None,
            "taxon_confidence": round(self.taxon_confidence, 2),
            "taxon_group": self.taxon_group,
            "confidence": round(self.confidence, 2),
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
        max_misses: int = 45,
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
        self._last_mean_luma: float = 0.0
        self._z_suppress_until: float = 0.0
        self._xy_settle_until: float = 0.0

    def reset(self) -> None:
        self._prev_small = None
        self._bg_small = None
        self._tracks.clear()
        self._last_ts = None
        self._last_shift_px = (0.0, 0.0)
        self._z_suppress_until = 0.0
        self._xy_settle_until = 0.0

    def _estimate_ego_shift(self, prev_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float, float]:
        h, w = cur_gray.shape[:2]
        if self._hann is None or self._hann.shape != (h, w):
            self._hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(
            prev_gray.astype(np.float32), cur_gray.astype(np.float32), self._hann
        )
        # Only trust phase correlation if peak response is clear and shift is plausible
        if response < 0.08 or abs(dx) > w * 0.25 or abs(dy) > h * 0.25:
            return 0.0, 0.0, float(response)
        return float(dx), float(dy), float(response)

    def process(
        self,
        bgr: np.ndarray,
        timestamp: float,
        xy_moving: bool = False,
        z_moving: bool = False,
        diffuser_blocked: bool = False,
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

        # Reject sudden auto-exposure / illumination jumps (>3.5 luma step) so exposure settling
        # after stage moves never spawns giant shadow false positives!
        if prev_luma > 0.0 and abs(self._last_mean_luma - prev_luma) > 3.5:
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

        # 0. Focus / zoom breathing guard (both hardware Z motion AND manual hand-focus/turret detection)
        rel_sharp_jump = (
            abs(self._last_frame_sharpness - prev_sharp) / max(prev_sharp, 25.0)
            if prev_sharp > 0.0
            else 0.0
        )
        if z_moving or rel_sharp_jump > 0.26:
            self._z_suppress_until = max(self._z_suppress_until, timestamp + (0.35 if z_moving else 0.22))

        if timestamp < self._z_suppress_until:
            self._prev_small = small_blur.copy()
            # Keep background model masked around existing confirmed tracks so a swimmer never gets baked
            # into _bg_small during a focus tweak, AND keep existing tracks actively predicted & body-tracked
            # (never frozen in place!) while suppressing spawning of new defocus-ring false detections!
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
                tr.predict(dt, (0.0, 0.0))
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
                        tr.cx = 0.55 * tr.cx + 0.45 * body_cx
                        tr.cy = 0.55 * tr.cy + 0.45 * body_cy
                        tr._kf.statePost[0, 0] = tr.cx
                        tr._kf.statePost[1, 0] = tr.cy
                        tr.bbox = (int(round(tr.cx - bw * 0.5)), int(round(tr.cy - bh * 0.5)), bw, bh)
                        tr.trail.append((tr.cx, tr.cy))
                        found_body = True
                if not found_body:
                    tr.misses += 1
                    tr.vx_px_s *= 0.85
                    tr.vy_px_s *= 0.85
                tr.focus_score = compute_tenengrad_focus(gray_full, tr.bbox, bg_small=self._bg_small)
                if tr.misses > 18:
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

        # 1. Estimate global stage shift via phase correlation
        dx_s, dy_s, shift_resp = self._estimate_ego_shift(self._prev_small, small_blur)
        shift_mag_s = math.hypot(dx_s, dy_s)
        shift_full = (dx_s * inv_scale, dy_s * inv_scale)
        self._last_shift_px = shift_full
        # Only treat as global table pan when XY servo is moving OR phaseCorrelate sees a genuine large
        # manual table pan (>3.0 px half-res = >6 px full-res & strong correlation >= 0.38).
        # Prevents a single moving microbe in clean brightfield water from spoofing phantom XY-JOG!
        panning = xy_moving or (shift_mag_s > 3.0 and shift_resp >= 0.38)
        if panning:
            self._xy_settle_until = max(self._xy_settle_until, timestamp + 0.25)
        xy_settling = timestamp < self._xy_settle_until

        sh, sw = small_blur.shape[:2]
        if xy_moving or xy_settling:
            # Refresh rolling background cleanly to new XY position, EXCEPT fill active track boxes
            # with their surrounding water median so a tracked microbe is NEVER baked into _bg_small
            # during a live chase recenter glide!
            new_bg = small_blur.astype(np.float32)
            for tr in self._tracks.values():
                if tr.hits >= 3:
                    tx, ty, tw, th = tr.bbox
                    x0 = max(0, int(tx * scale) - 5)
                    y0 = max(0, int(ty * scale) - 5)
                    x1 = min(sw, int((tx + tw) * scale) + 5)
                    y1 = min(sh, int((ty + th) * scale) + 5)
                    if x1 > x0 and y1 > y0:
                        ring = small_blur[max(0, y0 - 4):min(sh, y1 + 4), max(0, x0 - 4):min(sw, x1 + 4)]
                        if ring.size > 0:
                            new_bg[y0:y1, x0:x1] = float(np.median(ring))
            self._bg_small = new_bg
            if shift_mag_s > 0.6:
                M = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float32)
                warped_prev = cv2.warpAffine(
                    self._prev_small, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                diff = cv2.absdiff(small_blur, warped_prev)
                margin_x = min(sw // 4, max(20, int(math.ceil(abs(dx_s))) + 12))
                margin_y = min(sh // 4, max(16, int(math.ceil(abs(dy_s))) + 12))
                diff[:margin_y, :] = 0
                diff[sh - margin_y :, :] = 0
                diff[:, :margin_x] = 0
                diff[:, sw - margin_x :] = 0
            else:
                diff_bg = cv2.absdiff(small_blur, self._bg_small.astype(np.uint8))
                diff_prev = cv2.absdiff(small_blur, self._prev_small)
                diff = cv2.max(diff_bg, diff_prev)
            self._prev_small = small_blur.copy()
            # During active XY servo jog (when hardware reports XY moving), suppress spawning false debris tracks
            # while preserving active track locks cleanly across the glide!
            if xy_moving:
                for tr in self._tracks.values():
                    tr.predict(dt, shift_full)
                    tr.misses = min(tr.misses, 2)
                active_list = [t for t in self._tracks.values() if t.hits >= 2]
                active_list.sort(key=lambda t: t.interest_score, reverse=True)
                return active_list, {
                    "stage_shift_px": [round(shift_full[0], 2), round(shift_full[1], 2)],
                    "frame_sharpness": round(self._last_frame_sharpness, 1),
                    "mean_luma": round(self._last_mean_luma, 1),
                    "detections": 0,
                    "blurry_objects": 0,
                    "dog_contrast": 0.0,
                    "suppressed": "XY-JOG",
                }
        else:
            # Stage stationary & settled: ONLY mask out genuinely confirmed MOVING tracks when updating
            # background so stationary darkfield bokeh/bubbles/dust NEVER lock a permanent ghost box!
            bg_mask = np.full((sh, sw), 255, dtype=np.uint8)
            for tr in self._tracks.values():
                if tr.hits >= 3 and (tr.net_disp_px >= 8.0 or tr.total_travel_px >= 14.0):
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
            # Guard against whole-frame LED/AGC flicker (only accept localized swimmers < 8% of FOV)
            if (float(np.count_nonzero(coarse_mask)) / float(coarse_mask.size)) < 0.08:
                mask = cv2.bitwise_or(mask, coarse_mask)

        # Spatial DoG presence check: detects blurry/slow translucent objects even before they sharpen!
        bg_illum = cv2.GaussianBlur(small_blur.astype(np.float32), (51, 51), 0)
        dog_resid = np.abs(small_blur.astype(np.float32) - bg_illum)
        # Ignore 10% border & trim top 2-px sensor dust with 3x3 open
        dog_roi = dog_resid[int(sh * 0.1) : int(sh * 0.9), int(sw * 0.1) : int(sw * 0.9)]
        dog_open = cv2.morphologyEx((dog_roi >= 4.2).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dog_cnts, _ = cv2.findContours(dog_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blurry_objs = [c for c in dog_cnts if cv2.contourArea(c) >= 6.0]
        dog_contrast = float(np.max(dog_roi * (dog_open > 0))) if blurry_objs else 0.0

        # Reject sudden global illumination / bump / unlogged zoom changes (>16% of whole frame moving at once)
        changed_frac = float(np.count_nonzero(mask)) / float(mask.size)
        if changed_frac > 0.16:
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
                if borders >= 2 or lw > int(sw * 0.32) or lh > int(sh * 0.32) or la > int(dark_bin.size * 0.04):
                    excl[labels == lbl] = 255
                    has_meniscus = True
                    meniscus_area_px += la
            if has_meniscus:
                # Hard whole-frame meniscus / evaporating-edge guard: if a pitch-dark air-water
                # meniscus wall covers >4.5% of the FOV, suppress the whole frame & clear tracks so
                # drying puddle rims / static condensation droplets NEVER spoof fake "5x in focus" clips!
                if (meniscus_area_px / float(dark_bin.size)) > 0.045:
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

        detections: list[Detection] = []
        for cnt in contours:
            area_s = cv2.contourArea(cnt)
            if area_s < min_area_s or area_s > max_area_s:
                continue
            x_s, y_s, w_s, h_s = cv2.boundingRect(cnt)
            x = int(round(x_s * inv_scale))
            y = int(round(y_s * inv_scale))
            w = max(8, int(round(w_s * inv_scale)))
            h = max(8, int(round(h_s * inv_scale)))
            # Physical organism bounding sanity: allow giant ciliates/nematodes up to 55% of frame,
            # while still rejecting full-frame optical boundary artifacts!
            if w > int(fw * 0.55) or h > int(fh * 0.55):
                continue
            cx = x + w * 0.5
            cy = y + h * 0.5
            focus = compute_tenengrad_focus(gray_full, (x, y, w, h), bg_small=self._bg_small)
            roi_diff = diff[y_s : y_s + h_s, x_s : x_s + w_s]
            motion_cue = float(np.mean(roi_diff)) if roi_diff.size else 0.0
            peak_diff = float(np.max(roi_diff)) if roi_diff.size else 0.0
            # Reject ultra-weak AGC / compression blotches while keeping real subtle blurry swimmers
            if peak_diff < max(4.5, 4.2 * noise_sigma) and focus < 60.0:
                continue
            detections.append(
                Detection(
                    bbox=(x, y, w, h),
                    cx=cx,
                    cy=cy,
                    area_px=float(area_s * inv_scale * inv_scale),
                    focus_score=focus,
                    motion_cue=motion_cue,
                )
            )

        # Keep top 20 largest/strongest detections and merge nearby head/wake pairs from the same organism
        detections.sort(key=lambda d: d.area_px * max(1.0, d.motion_cue), reverse=True)
        merged_dets: list[Detection] = []
        for det in detections[:24]:
            merged = False
            for i, ex in enumerate(merged_dets):
                if math.hypot(det.cx - ex.cx, det.cy - ex.cy) <= 42.0:
                    # Merge into union bbox & keep stronger focus/motion signal (prevents double wake+body boxes!)
                    x0 = min(ex.bbox[0], det.bbox[0])
                    y0 = min(ex.bbox[1], det.bbox[1])
                    x1 = max(ex.bbox[0] + ex.bbox[2], det.bbox[0] + det.bbox[2])
                    y1 = max(ex.bbox[1] + ex.bbox[3], det.bbox[1] + det.bbox[3])
                    if (x1 - x0) > int(fw * 0.55) or (y1 - y0) > int(fh * 0.55):
                        continue
                    nb = (x0, y0, x1 - x0, y1 - y0)
                    merged_dets[i] = Detection(
                        bbox=nb,
                        cx=x0 + (x1 - x0) * 0.5,
                        cy=y0 + (y1 - y0) * 0.5,
                        area_px=ex.area_px + det.area_px,
                        focus_score=max(ex.focus_score, det.focus_score),
                        motion_cue=max(ex.motion_cue, det.motion_cue),
                    )
                    merged = True
                    break
            if not merged:
                merged_dets.append(det)
        detections = merged_dets[:16]

        # 3. Predict existing tracks forward (shifted by stage ego-motion)
        for tr in self._tracks.values():
            tr.predict(dt, shift_full)

        # 4. Velocity-scaled nearest-centroid association (holds lock on fast 100-250 um/s swimmers across turns/glides!)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self._tracks.items():
            eff_gate = min(
                240.0,
                self.match_dist_px
                + tr.speed_px_s * dt * (1.2 + 0.65 * tr.misses)
                + (48.0 if panning else 0.0),
            )
            for di, det in enumerate(detections):
                dist = math.hypot(tr.cx - det.cx, tr.cy - det.cy)
                if dist <= eff_gate:
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda item: item[0])

        for _dist, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            self._tracks[tid].update(detections[di], dt)
            matched_tracks.add(tid)
            matched_dets.add(di)

        # Increment misses and prune stale tracks (confirmed tracks get extra permanence through pauses)
        stale_ids: list[int] = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.misses += 1
                # Retain velocity on fast swimmers (>55 px/s) so Kalman coasts cleanly across 1-3 missed frames;
                # damp gently on slow/paused microbes so box doesn't drift off a resting organism!
                damp = 0.93 if tr.speed_px_s > 55.0 else 0.80
                tr._kf.statePost[2, 0] *= damp
                tr._kf.statePost[3, 0] *= damp
                tr.vx_px_s *= damp
                tr.vy_px_s *= damp
                # Gently re-center paused confirmed MOVING track onto the local organism body
                # (never latch onto static debris/bokeh that never actually moved!)
                if tr.hits >= 3 and (tr.net_disp_px >= 8.0 or tr.total_travel_px >= 14.0) and not panning:
                    bx, by, bw, bh = tr.bbox
                    pad = 14
                    x0, y0 = max(0, bx - pad), max(0, by - pad)
                    x1, y1 = min(fw, bx + bw + pad), min(fh, by + bh + pad)
                    if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                        patch = gray_full[y0:y1, x0:x1].astype(np.float32)
                        # Local brightfield background from patch border median
                        border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]])
                        bg_med = float(np.median(border))
                        contrast = np.maximum(0.0, np.abs(patch - bg_med) - 12.0)
                        w_sum = float(np.sum(contrast))
                        if w_sum > 200.0:
                            yy, xx = np.mgrid[y0:y1, x0:x1]
                            body_cx = float(np.sum(xx * contrast) / w_sum)
                            body_cy = float(np.sum(yy * contrast) / w_sum)
                            # Blend smoothly toward true organism body centroid
                            tr.cx = 0.72 * tr.cx + 0.28 * body_cx
                            tr.cy = 0.72 * tr.cy + 0.28 * body_cy
                            tr._kf.statePost[0, 0] = tr.cx
                            tr._kf.statePost[1, 0] = tr.cy
                            tr.bbox = (int(round(tr.cx - bw * 0.5)), int(round(tr.cy - bh * 0.5)), bw, bh)
                # Refresh foreground-masked ROI focus score (0.0 on empty water / static dust!)
                tr.focus_score = 0.65 * tr.focus_score + 0.35 * compute_tenengrad_focus(
                    gray_full, tr.bbox, bg_small=self._bg_small
                )
                limit = int(self.max_misses * 1.8) if tr.hits >= 10 else self.max_misses
                if tr.misses > limit:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        # Spawn new tracks for unmatched detections (skip duplicates right on top of an existing track!)
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            if any(math.hypot(tr.cx - det.cx, tr.cy - det.cy) <= 48.0 for tr in self._tracks.values()):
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

        # Deduplicate any two tracks that converged onto the same organism (keep older/higher-hits track)
        tids_sorted = sorted(self._tracks.keys(), key=lambda k: (self._tracks[k].hits, -k), reverse=True)
        dup_ids: set[int] = set()
        kept_ids: list[int] = []
        for tid in tids_sorted:
            tr = self._tracks[tid]
            if any(math.hypot(tr.cx - self._tracks[kt].cx, tr.cy - self._tracks[kt].cy) <= 36.0 for kt in kept_ids):
                dup_ids.add(tid)
            else:
                kept_ids.append(tid)
        for tid in dup_ids:
            del self._tracks[tid]

        # 5. Compute track confidence & interest score — strongly favor confirmed, sharp, moving
        #    organisms over blurry out-of-focus blobs and reject stationary flickering noise!
        active_list: list[TrackedMicrobe] = []
        for tr in self._tracks.values():
            if tr.hits < 2:
                continue
            # Reject stationary darkfield shimmer/bokeh ghosts that never actually translate!
            moved_enough = (tr.net_disp_px >= 5.0) or (tr.total_travel_px >= 9.0) or (tr.speed_px_s >= 10.0)
            if not moved_enough and (tr.hits < 4 or tr.focus_score < 160.0):
                tr.confidence = 0.12
                continue
            motion_conf = min(1.0, (tr.net_disp_px / 18.0) * 0.55 + (tr.speed_px_s / 24.0) * 0.45)
            persist_conf = min(1.0, max(0.0, (tr.hits - 1) / 5.0))
            focus_conf = min(1.0, tr.focus_score / 180.0)
            tr.confidence = round(0.42 * motion_conf + 0.23 * persist_conf + 0.35 * focus_conf, 2)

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
            tr.interest_score = max(0.0, raw_interest)
            active_list.append(tr)

        active_list.sort(key=lambda t: t.interest_score, reverse=True)
        return active_list, {
            "stage_shift_px": [round(shift_full[0], 2), round(shift_full[1], 2)],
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
) -> np.ndarray:
    """Render clean MATLAB-dark-compatible HUD overlay onto a copy of the frame."""
    out = bgr.copy()
    h, w = out.shape[:2]

    soft_layer: Optional[np.ndarray] = None
    has_soft = False

    for tr in tracks:
        x, y, bw, bh = tr.bbox
        is_locked = locked_id is not None and tr.track_id == locked_id
        conf = float(getattr(tr, "confidence", 0.8))
        # High confidence (sharp + confirmed moving) or locked target -> full-opacity crisp box!
        # Medium confidence (e.g. out-of-focus real mover) -> subtle 28% translucent hint box!
        # Low confidence (<0.36, unconfirmed noise/shimmer) -> hidden completely!
        if not is_locked and conf < 0.36:
            continue

        is_high_conf = is_locked or (conf >= 0.62 and tr.focus_score >= 100.0)
        if not is_high_conf:
            if soft_layer is None:
                soft_layer = out.copy()
            has_soft = True
            soft_col = (210, 175, 110)  # Muted translucent steel-blue for out-of-focus/low-conf movers
            if len(tr.trail) >= 2:
                pts = np.array([(int(round(px)), int(round(py))) for px, py in tr.trail], dtype=np.int32)
                cv2.polylines(soft_layer, [pts], False, soft_col, 1, cv2.LINE_AA)
            cv2.rectangle(soft_layer, (x, y), (x + bw, y + bh), soft_col, 1)
            oof_tag = f"#{tr.track_id} OOF {int(round(conf * 100))}%"
            cv2.putText(
                soft_layer,
                oof_tag,
                (max(4, x), max(14, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                soft_col,
                1,
                cv2.LINE_AA,
            )
            continue

        color = (112, 225, 90) if is_locked else (255, 210, 65)  # BGR: bright green vs vivid cyan-gold
        thick = 2 if is_locked else 1

        # Draw faint motion trail pinned to water coordinates so live microbes pop instantly to the eye
        if len(tr.trail) >= 2:
            pts = np.array([(int(round(px)), int(round(py))) for px, py in tr.trail], dtype=np.int32)
            cv2.polylines(out, [pts], False, color, 1, cv2.LINE_AA)

        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thick)

        # Velocity vector arrow
        if tr.speed_px_s > 4.0:
            p0 = (int(round(tr.cx)), int(round(tr.cy)))
            p1 = (
                int(round(tr.cx + np.clip(tr.vx_px_s * 0.25, -80, 80))),
                int(round(tr.cy + np.clip(tr.vy_px_s * 0.25, -80, 80))),
            )
            cv2.arrowedLine(out, p0, p1, color, 1, tipLength=0.25)

        taxon_txt = f" {tr.taxon_label}" if tr.taxon_label else ""
        if is_locked:
            # Target error line to optical center
            cv2.line(out, (w // 2, h // 2), (int(round(tr.cx)), int(round(tr.cy))), color, 1)
            z_ascii = {"▲": "^", "▼": "v", "●": "="}.get(z_trend, z_trend)
            conf_txt = f" ({int(round(tr.taxon_confidence * 100))}%)" if tr.taxon_label and tr.taxon_confidence > 0 else ""
            label = f"LOCK #{tr.track_id}{taxon_txt}{conf_txt} | {tr.speed_px_s * um_per_px:.0f} um/s | F:{tr.focus_score:.0f} Z:{z_ascii}"
        else:
            diam_um = 2.0 * math.sqrt(max(1.0, tr.area_px) / math.pi) * um_per_px
            label = f"#{tr.track_id}{taxon_txt} | {diam_um:.0f} um | {tr.speed_px_s * um_per_px:.0f} um/s"
        font_sc = 0.45 if is_locked else 0.41
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
        lx = max(4, min(w - lw - 8, x))
        ly = max(lh + 8, y - 6)
        cv2.rectangle(out, (lx - 3, ly - lh - 3), (lx + lw + 4, ly + 4), (20, 22, 26), -1)
        cv2.putText(
            out,
            label,
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_sc,
            color,
            1,
            cv2.LINE_AA,
        )

    if has_soft and soft_layer is not None:
        out = cv2.addWeighted(soft_layer, 0.28, out, 0.72, 0)

    # Top-left compact HUD banner (strictly ASCII for cv2.putText)
    hud = f"AUTOSCOPE [{state_label or mode.upper()} | LIVE:{len(tracks)}]"
    if suppressed:
        hud += f" | GATE:{suppressed}"
    if recording:
        hud += " | REC"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.rectangle(out, (8, 8), (22 + hw, 30), (24, 24, 24), -1)
    cv2.rectangle(out, (8, 8), (22 + hw, 30), (80, 80, 80), 1)
    cv2.putText(
        out,
        hud,
        (14, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (90, 90, 245) if recording else (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # Bottom-right Species Diversity HUD strip (shows live classified morphotypes seen & filmed!)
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
