"""Microscopy-grade optical smoothness metric & automatic cinema trajectory image stabilizer.

Designed specifically for darkfield & brightfield microscopy footage where traditional feature
detectors (ORB/SIFT) miss dark water or latch onto swimming microbes:
  - Estimates rigid background translation `(dx, dy)` via high-pass clipped `TM_CCOEFF_NORMED`
    with sub-pixel parabolic refinement (organisms clipped to +-24 so background landmarks rule).
  - Grades optical smoothness (0-100) from translational jerk (2nd derivative), high-frequency
    trajectory RMS deviation, and direction-reversal rate — rewarding smooth tracking pans while
    penalizing motor-step shake and backlash hunting.
  - Smooths camera trajectory with a reflect-padded Gaussian low-pass filter, soft-clamps warps
    with `tanh`, crops symmetrically (preserving aspect ratio, zero black borders), and verifies
    true pixel-space smoothness improvement before atomically replacing `clip.webm`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def _prep_highpass(bgr: np.ndarray, tw: int, th: int) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    small = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = small - cv2.GaussianBlur(small, (21, 21), 0)
    # Clip extreme organism brightness so 1 blazing ciliate never hijacks global stage shift!
    return np.clip(hp, -24.0, 24.0)


def _match_pair_hp(ga: np.ndarray, gb: np.ndarray) -> tuple[float, float, float]:
    th, tw = ga.shape[:2]
    if float(np.std(ga)) < 0.7 or float(np.std(gb)) < 0.7:
        return 0.0, 0.0, 0.0
    mx = max(18, int(round(tw * 0.20)))
    my = max(12, int(round(th * 0.20)))
    tpl = ga[my : th - my, mx : tw - mx]
    if tpl.shape[0] < 16 or tpl.shape[1] < 16:
        return 0.0, 0.0, 0.0
    res = cv2.matchTemplate(gb, tpl, cv2.TM_CCOEFF_NORMED)
    _mn, maxv, _mnl, maxl = cv2.minMaxLoc(res)
    if float(maxv) < 0.26:
        return 0.0, 0.0, float(maxv)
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
    dx = px - mx
    dy = py - my
    if math.hypot(dx, dy) < 0.12:
        return 0.0, 0.0, float(maxv)
    return float(dx), float(dy), float(maxv)


def _gaussian_smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    n = len(arr)
    if n < 5 or sigma <= 0.2:
        return arr.copy()
    radius = max(2, min(int(round(sigma * 3.0)), n - 1))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (xs / max(0.5, sigma)) ** 2)
    ker /= np.sum(ker)
    # Odd (point-symmetric) boundary extension preserves straight constant-velocity camera pans with 0.00px edge kink!
    a = arr.astype(np.float64)
    left = 2.0 * a[0] - a[radius:0:-1]
    right = 2.0 * a[-1] - a[-2 : -radius - 2 : -1]
    padded = np.concatenate([left, a, right])
    return np.convolve(padded, ker, mode="valid")


def measure_frame_shifts(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return full-resolution frame-to-frame background shifts (dx, dy, ncc) of length N-1."""
    n = len(frames)
    if n < 2:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z
    h, w = frames[0].shape[:2]
    tw = min(320, max(160, w // 2))
    th = max(90, int(round(h * (tw / float(w)))))
    sc_x = float(w) / float(tw)
    sc_y = float(h) / float(th)

    dxs = np.zeros(n - 1, dtype=np.float64)
    dys = np.zeros(n - 1, dtype=np.float64)
    nccs = np.zeros(n - 1, dtype=np.float64)
    prev_hp = _prep_highpass(frames[0], tw, th)
    for i in range(1, n):
        cur_hp = _prep_highpass(frames[i], tw, th)
        dx_s, dy_s, resp = _match_pair_hp(prev_hp, cur_hp)
        dxs[i - 1] = dx_s * sc_x
        dys[i - 1] = dy_s * sc_y
        nccs[i - 1] = resp
        prev_hp = cur_hp
    return dxs, dys, nccs


def compute_smoothness_metrics(
    dx: np.ndarray,
    dy: np.ndarray,
    frame_w: int,
    ncc: Optional[np.ndarray] = None,
    smooth_sigma: float = 7.0,
) -> dict:
    """Compute honest 0-100 optical camera smoothness score from frame-to-frame shifts.

    Smooth constant-velocity tracking pans score ~92-100; jerky stepper bursts, backlash bounces,
    and micro-vibrations score 20-75 and automatically qualify for cinema stabilization.
    """
    if len(dx) < 3:
        return {
            "smoothness_score": 100.0,
            "mean_jerk_px": 0.0,
            "p90_jerk_px": 0.0,
            "hf_rms_px": 0.0,
            "reversal_rate": 0.0,
            "max_step_px": 0.0,
        }
    sc = 1280.0 / float(max(1, frame_w))
    dx_n = np.asarray(dx, dtype=np.float64) * sc
    dy_n = np.asarray(dy, dtype=np.float64) * sc
    blur_drop_frac = 0.0
    if ncc is not None and len(ncc) == len(dx_n):
        ncc_arr = np.asarray(ncc, dtype=np.float64)
        valid = ncc_arr >= 0.28
        # Count correlation breakdowns (violent motion blur streaks or >20% jump teleports)
        # ONLY when at least some frames in the clip had real texture (max_ncc >= 0.35).
        if float(np.max(ncc_arr)) >= 0.35:
            blur_drop_frac = float(np.mean(~valid))
        dx_eff = np.where(valid, dx_n, 0.0)
        dy_eff = np.where(valid, dy_n, 0.0)
    else:
        dx_eff, dy_eff = dx_n, dy_n

    # 1) Frame-to-frame acceleration / translational jerk (canonical 1280px coordinates)
    jx = np.diff(dx_eff)
    jy = np.diff(dy_eff)
    jerk = np.hypot(jx, jy)
    mean_jerk = float(np.mean(jerk)) if len(jerk) else 0.0
    p90_jerk = float(np.percentile(jerk, 90)) if len(jerk) else 0.0
    max_jerk = float(np.max(jerk)) if len(jerk) else 0.0

    # 2) High-frequency trajectory deviation vs smooth cinema Gaussian path
    tx = np.concatenate([[0.0], np.cumsum(dx_eff)])
    ty = np.concatenate([[0.0], np.cumsum(dy_eff)])
    tx_s = _gaussian_smooth_1d(tx, sigma=smooth_sigma)
    ty_s = _gaussian_smooth_1d(ty, sigma=smooth_sigma)
    hf_err = np.hypot(tx - tx_s, ty - ty_s)
    hf_rms = float(np.sqrt(np.mean(hf_err * hf_err))) if len(hf_err) else 0.0
    max_hf = float(np.max(hf_err)) if len(hf_err) else 0.0

    # 3) Sharp direction-reversal rate (classic backlash / stepper hunting signature)
    mags = np.hypot(dx_eff, dy_eff)
    rev_count = 0
    for i in range(1, len(dx_eff)):
        if mags[i - 1] >= 4.5 and mags[i] >= 4.5:
            dot = dx_eff[i - 1] * dx_eff[i] + dy_eff[i - 1] * dy_eff[i]
            if dot < -0.25 * mags[i - 1] * mags[i]:
                rev_count += 1
    rev_rate = rev_count / float(max(1, len(dx_eff) - 1))

    # 4) Discrete snap/step-jump penalty (catches sudden Z-parallax kicks or single backlash jumps
    # that would otherwise be diluted to S~95 by 140 quiet frames!) + motion-blur/jump correlation loss!
    snap_pen = min(
        40.0,
        max(0.0, max_jerk - 8.0) * 0.85 + max(0.0, max_hf - 5.5) * 0.65,
    )
    blur_pen = min(65.0, blur_drop_frac * 180.0)

    score = 100.0 - 1.55 * mean_jerk - 0.55 * p90_jerk - 1.45 * hf_rms - 24.0 * rev_rate - snap_pen - blur_pen
    score = float(np.clip(score, 0.0, 100.0))
    return {
        "smoothness_score": round(score, 1),
        "mean_jerk_px": round(mean_jerk, 2),
        "p90_jerk_px": round(p90_jerk, 2),
        "max_jerk_px": round(max_jerk, 2),
        "hf_rms_px": round(hf_rms, 2),
        "max_hf_px": round(max_hf, 2),
        "blur_drop_frac": round(blur_drop_frac, 3),
        "reversal_rate": round(rev_rate, 3),
        "max_step_px": round(float(np.max(mags)) if len(mags) else 0.0, 1),
    }


def stabilize_frames(
    frames: list[np.ndarray],
    smooth_sigma: float = 8.0,
    max_crop_frac: float = 0.075,
) -> tuple[list[np.ndarray], dict, dict, float]:
    """Stabilize a BGR frame list via Gaussian trajectory smoothing + aspect-preserving zero-border crop.

    Returns `(stabilized_frames, before_metrics, after_metrics, crop_pct)`.
    """
    n = len(frames)
    if n < 6:
        m = compute_smoothness_metrics(np.zeros(0), np.zeros(0), frames[0].shape[1] if frames else 1280)
        return frames, m, m, 0.0

    h, w = frames[0].shape[:2]
    dxs, dys, nccs = measure_frame_shifts(frames)
    before = compute_smoothness_metrics(dxs, dys, w, ncc=nccs)

    # Zero out unreliable correlations before integrating camera path
    valid = nccs >= 0.28
    dx_v = np.where(valid, dxs, 0.0)
    dy_v = np.where(valid, dys, 0.0)
    tx = np.concatenate([[0.0], np.cumsum(dx_v)])
    ty = np.concatenate([[0.0], np.cumsum(dy_v)])

    eff_sigma = min(float(smooth_sigma), max(2.0, n / 6.0))
    tx_s = _gaussian_smooth_1d(tx, sigma=eff_sigma)
    ty_s = _gaussian_smooth_1d(ty, sigma=eff_sigma)

    # Correction warp needed to pull raw image onto the smooth cinema trajectory
    # Note: raw image feature shifts by +dx when camera moves; to cancel (tx - tx_s), warp image by (tx_s - tx)!
    raw_cx = tx_s - tx
    raw_cy = ty_s - ty

    # Soft tanh clamp inside max_crop_frac so large bursts smooth gracefully without hard hits or black edges
    lim_x = max(8.0, float(w) * float(max_crop_frac))
    lim_y = max(6.0, float(h) * float(max_crop_frac))
    corr_x = lim_x * np.tanh(raw_cx / lim_x)
    corr_y = lim_y * np.tanh(raw_cy / lim_y)

    # Adaptive aspect-preserving crop margin: only trims as much border as the actual max warp requires!
    req_frac = max(
        float(np.max(np.abs(corr_x))) / float(max(1, w)),
        float(np.max(np.abs(corr_y))) / float(max(1, h)),
    )
    req_frac = min(float(max_crop_frac), max(0.0, req_frac))
    crop_x = int(math.ceil(req_frac * w))
    crop_y = int(math.ceil(req_frac * h))
    # Keep minimum safe inner dimensions
    crop_x = min(crop_x, w // 10)
    crop_y = min(crop_y, h // 10)

    out_frames: list[np.ndarray] = []
    for i, fr in enumerate(frames):
        M = np.array([[1.0, 0.0, float(corr_x[i])], [0.0, 1.0, float(corr_y[i])]], dtype=np.float32)
        warped = cv2.warpAffine(
            fr,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if crop_x >= 2 or crop_y >= 2:
            cropped = warped[crop_y : h - crop_y, crop_x : w - crop_x]
            warped = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        out_frames.append(warped)

    a_dx, a_dy, a_ncc = measure_frame_shifts(out_frames)
    after = compute_smoothness_metrics(a_dx, a_dy, w, ncc=a_ncc)
    crop_pct = round(req_frac * 200.0, 1)  # total border trim % across width/height
    return out_frames, before, after, crop_pct


def analyze_video_smoothness(video_path: Path) -> dict:
    """Measure exact pixel-space smoothness of an existing WebM/MP4 encounter clip."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"smoothness_score": 100.0, "frame_count": 0, "fps": 20.0}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    if len(frames) < 4:
        return {"smoothness_score": 100.0, "frame_count": len(frames), "fps": round(fps, 2)}
    dxs, dys, nccs = measure_frame_shifts(frames)
    metrics = compute_smoothness_metrics(dxs, dys, frames[0].shape[1], ncc=nccs)
    metrics["frame_count"] = len(frames)
    metrics["fps"] = round(fps, 2)
    return metrics


def trim_dead_ends(
    frames: list[np.ndarray],
    fps: float = 20.0,
    min_keep_s: float = 2.5,
) -> tuple[list[np.ndarray], int, int]:
    """Safely trim severely defocused or empty leading/trailing tails (e.g., after a fast swimmer exits FOV).

    Conservative by design: never trims below `min_keep_s` or below 55% of original length, and ONLY trims
    contiguous head/tail frames whose foreground gradient energy collapses below 26% of the clip's 85th percentile.
    """
    n = len(frames)
    min_keep = max(int(round(min_keep_s * max(5.0, fps))), int(math.ceil(n * 0.55)))
    if n <= min_keep + 6:
        return frames, 0, 0
    energies = np.zeros(n, dtype=np.float64)
    for i, fr in enumerate(frames):
        g = cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        flat = (gx * gx + gy * gy).ravel()
        # Mean of top-64 sharpest pixels (~0.45% of FOV) captures single crisp 20um ciliates cleanly!
        top_k = min(64, len(flat))
        energies[i] = float(np.mean(np.partition(flat, -top_k)[-top_k:]))
    ref_e = float(np.percentile(energies, 85))
    if ref_e < 60.0:
        return frames, 0, 0
    thr = ref_e * 0.26
    good = energies >= thr
    if not np.any(good):
        return frames, 0, 0
    first_good = int(np.argmax(good))
    last_good = n - 1 - int(np.argmax(good[::-1]))
    # Keep a subtle 4-frame (~0.2s) cinema breathing pad around the active range
    start_i = max(0, first_good - 4)
    end_i = min(n, last_good + 5)
    # Only trim if tail/head dead span is meaningful (>=8 frames) and remaining clip respects min_keep
    if start_i < 8:
        start_i = 0
    if (n - end_i) < 8:
        end_i = n
    if (end_i - start_i) < min_keep:
        return frames, 0, 0
    if start_i == 0 and end_i == n:
        return frames, 0, 0
    return frames[start_i:end_i], start_i, n - end_i


def stabilize_video_file(
    video_path: Path,
    smooth_sigma: float = 8.0,
    max_crop_frac: float = 0.075,
    trigger_below: float = 91.0,
    force: bool = False,
    auto_trim: bool = True,
) -> dict:
    """Measure clip smoothness and automatically stabilize WebM/MP4 in-place when shaky.

    Atomic write via `.stab.tmp.webm` guarantees the original clip is NEVER damaged if anything fails,
    and only replaces the file when stabilization delivers a genuine measured smoothness improvement.
    """
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video file not found: {vp}")
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for stabilization: {vp}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if fps < 4.0 or fps > 60.0:
        fps = 20.0
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()

    n = len(frames)
    if n < 8:
        return {
            "stabilized": False,
            "skipped_reason": "too_short",
            "smoothness_before": 100.0,
            "smoothness_after": 100.0,
            "frame_count": n,
            "fps": round(fps, 2),
        }

    h, w = frames[0].shape[:2]
    trim_head = 0
    trim_tail = 0
    if auto_trim and n >= 40:
        frames, trim_head, trim_tail = trim_dead_ends(frames, fps=fps, min_keep_s=2.6)
        n = len(frames)

    dxs, dys, nccs = measure_frame_shifts(frames)
    before = compute_smoothness_metrics(dxs, dys, w, ncc=nccs)
    did_trim = (trim_head + trim_tail) > 0
    has_snap_jump = (
        float(before.get("max_step_px", 0.0)) >= 10.0
        and float(before.get("max_jerk_px", 0.0)) >= 8.0
    )
    if (not force) and (not did_trim) and (not has_snap_jump) and before["smoothness_score"] >= trigger_below:
        return {
            "stabilized": False,
            "skipped_reason": "already_smooth",
            "smoothness_before": before["smoothness_score"],
            "smoothness_after": before["smoothness_score"],
            "before_metrics": before,
            "after_metrics": before,
            "crop_pct": 0.0,
            "trimmed_frames": 0,
            "frame_count": n,
            "fps": round(fps, 2),
        }

    if (not force) and did_trim and (not has_snap_jump) and before["smoothness_score"] >= trigger_below:
        stab_frames, after, crop_pct, gain = frames, before, 0.0, 0.0
    else:
        stab_frames, before, after, crop_pct = stabilize_frames(
            frames,
            smooth_sigma=smooth_sigma,
            max_crop_frac=max_crop_frac,
        )
        gain = after["smoothness_score"] - before["smoothness_score"]
        if (not force and not did_trim and gain < 2.0) or (force and not did_trim and gain < -1.0):
            return {
                "stabilized": False,
                "skipped_reason": "no_gain",
                "smoothness_before": before["smoothness_score"],
                "smoothness_after": before["smoothness_score"],
                "before_metrics": before,
                "after_metrics": after,
                "crop_pct": 0.0,
                "trimmed_frames": 0,
                "frame_count": n,
                "fps": round(fps, 2),
            }
        if did_trim and gain < 2.0:
            # Keep trimmed frames cleanly even if trajectory was already smooth
            stab_frames, after, crop_pct = frames, before, 0.0

    is_webm = vp.suffix.lower() == ".webm"
    fourcc = cv2.VideoWriter_fourcc(*("VP80" if is_webm else "mp4v"))
    tmp_path = vp.with_name(f".{vp.stem}.stab.tmp{vp.suffix}")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open stabilizer VideoWriter at {tmp_path}")
    try:
        for fr in stab_frames:
            writer.write(fr)
    finally:
        writer.release()

    if not tmp_path.exists() or tmp_path.stat().st_size < 256:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError("Stabilized video encoding produced an empty file.")

    last_err: Optional[Exception] = None
    for _attempt in range(6):
        try:
            tmp_path.replace(vp)
            last_err = None
            break
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.15)
    if last_err is not None:
        tmp_path.unlink(missing_ok=True)
        raise last_err
    return {
        "stabilized": True,
        "smoothness_before": before["smoothness_score"],
        "smoothness_after": after["smoothness_score"],
        "gain": round(gain, 1),
        "before_metrics": before,
        "after_metrics": after,
        "crop_pct": crop_pct,
        "trimmed_frames": trim_head + trim_tail,
        "frame_count": n,
        "fps": round(fps, 2),
    }
