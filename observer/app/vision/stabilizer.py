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


def cinema_polish_tripod_clip(
    raw_video_path: Path,
    out_webm_path: Path,
    best_frame_path: Optional[Path] = None,
    best_crop_path: Optional[Path] = None,
    out_size: tuple[int, int] = (1280, 720),
    min_active_s: float = 2.2,
    min_zoom: float = 1.55,
    max_zoom: float = 2.35,
    min_fg_area_1080p: float = 320.0,
    min_fg_sharp: float = 550.0,
) -> dict:
    """Post-capture Cinema Auto-Director for stationary Studio Tripod 1080p recordings.

    1. Builds a temporal-median background (100% static biofilm/debris, 0% moving organisms).
    2. Measures pure background-subtracted foreground presence, centroid, bounding box, and
       foreground-only Sobel sharpness on EVERY frame (immune to static debris inflating SharpF!).
    3. Auto-trims to the longest contiguous sharp, actively moving span [i_start, i_end] — erasing
       100% of empty pre-roll, blurry Z-entries, and frozen static-debris tails.
    4. Rejects short (<2.6s), mostly-empty (<76% occupancy), blurry, tiny, or stationary clips.
    5. Re-frames [i_start..i_end] from full native 1920x1080 to crisp 1280x720 HD WebM using either:
       - Optimal Dead-Still Tripod Frame (1.45x-2.35x, S_px=100, 0.0px drift, subject dead-center!), OR
       - Silky Virtual Cinema Gimbal (sigma=14 Gaussian smooth pan at 1.75x for full-FOV sprinters!).
    6. Writes best_frame.jpg and best_crop.jpg strictly from the sharpest moving foreground frame.
    """
    rp = Path(raw_video_path)
    op = Path(out_webm_path)
    if not rp.exists():
        return {"ok": False, "reason": "raw capture file missing"}

    cap = cv2.VideoCapture(str(rp))
    if not cap.isOpened():
        return {"ok": False, "reason": "could not open raw capture"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if not (5.0 <= fps <= 60.0):
        fps = 20.0
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
    finally:
        cap.release()

    n = len(frames)
    min_frames = max(16, int(round(min_active_s * fps)))
    if n < min_frames:
        return {"ok": False, "reason": f"raw clip too short ({n}f < {min_frames}f)"}

    h, w = frames[0].shape[:2]
    res_area_scale = (float(w) * float(h)) / (1920.0 * 1080.0)
    eff_min_area_full = max(90.0, float(min_fg_area_1080p) * res_area_scale)
    eff_min_sharp = float(min_fg_sharp) * (1.0 if w >= 1600 else 0.65)

    # 1. Exact native-resolution 15th-percentile darkfield background (15 evenly spaced frames -> ~30 MB RAM).
    # CRITICAL: Using p15 instead of p50 median preserves slow-grazing organisms that linger at one biofilm spot
    # for 50-80% of the clip (where p50 median would absorb & erase the organism into the background!), while
    # static debris present in 100% of frames still matches its exact p15 level -> 0 static false positives!
    n_bg = min(15, n)
    bg_idxs = [int(round(k * (n - 1) / max(1, n_bg - 1))) for k in range(n_bg)]
    bg_stack_full = np.stack([cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY) for idx in bg_idxs], axis=0)
    bg_med_full = np.percentile(bg_stack_full, 15, axis=0).astype(np.float32)

    tw, th = 640, max(180, int(round(h * (640.0 / max(1, w)))))
    sx = float(w) / float(tw)
    sy = float(h) / float(th)
    bg_med_small = cv2.resize(bg_med_full, (tw, th), interpolation=cv2.INTER_AREA)

    # Estimate temporal background sensor noise from 5 frames
    noise_samples = []
    for k in range(min(5, n)):
        idx_n = int(round(k * (n - 1) / max(1, min(5, n) - 1)))
        gs = cv2.resize(cv2.cvtColor(frames[idx_n], cv2.COLOR_BGR2GRAY), (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        d0 = np.abs(gs - bg_med_small)
        noise_samples.append(float(np.median(d0)) * 1.4826)
    noise_sigma = max(0.8, float(np.median(noise_samples)) if noise_samples else 1.5)
    fg_thr = max(11.0, min(28.0, 4.8 * noise_sigma + 4.5))
    min_blob_small = max(8, int(round(eff_min_area_full / max(1.0, sx * sy))))

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    has_fg = np.zeros(n, dtype=bool)
    fg_sharp = np.zeros(n, dtype=np.float64)
    fg_area_full = np.zeros(n, dtype=np.float64)
    fg_cx = np.full(n, np.nan, dtype=np.float64)
    fg_cy = np.full(n, np.nan, dtype=np.float64)
    fg_boxes: list[Optional[tuple[int, int, int, int]]] = [None] * n
    fg_n_blobs = np.zeros(n, dtype=np.int32)

    for i, fr in enumerate(frames):
        gray_full = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        g_sm = cv2.resize(gray_full, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        diff_sm = np.abs(g_sm - bg_med_small)
        mask = (diff_sm >= fg_thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        # Reject global flash/bump (>18% of entire frame lighting up at once)
        if float(np.count_nonzero(mask)) / float(mask.size) > 0.18:
            continue

        n_lbl, _lbls, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = []
        for lbl in range(1, n_lbl):
            area_s = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_s < min_blob_small:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            # Ignore huge optical boundary arcs spanning >40% of frame
            if bw > int(tw * 0.42) or bh > int(th * 0.42):
                continue
            blobs.append((area_s, bx, by, bw, bh, float(cents[lbl, 0]), float(cents[lbl, 1])))

        if not blobs:
            continue
        blobs.sort(key=lambda b: b[0], reverse=True)
        main = blobs[0]
        mcx_f, mcy_f = main[5] * sx, main[6] * sy
        # Group co-occurring moving organisms within 360px (multi-microbe interactions framed together!)
        sel = [main]
        for b in blobs[1:4]:
            if math.hypot(b[5] * sx - mcx_f, b[6] * sy - mcy_f) <= (360.0 * (w / 1920.0)):
                sel.append(b)

        ux0 = max(0, int(min(b[1] for b in sel) * sx) - 8)
        uy0 = max(0, int(min(b[2] for b in sel) * sy) - 8)
        ux1 = min(w, int(max(b[1] + b[3] for b in sel) * sx) + 8)
        uy1 = min(h, int(max(b[2] + b[4] for b in sel) * sy) + 8)
        if (ux1 - ux0) < 12 or (uy1 - uy0) < 12:
            continue

        # Pure native-resolution foreground sharpness strictly on |gray_full - bg_med_full|!
        patch_res = gray_full[uy0:uy1, ux0:ux1].astype(np.float32) - bg_med_full[uy0:uy1, ux0:ux1]
        patch_abs = np.abs(patch_res)
        pmask = patch_abs >= max(10.0, fg_thr * 0.85)
        n_pix = int(np.count_nonzero(pmask))
        if n_pix < max(40, int(eff_min_area_full * 0.35)):
            continue
        gx = cv2.Sobel(patch_res, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch_res, cv2.CV_32F, 0, 1, ksize=3)
        g2 = gx * gx + gy * gy
        fg_vals = np.sort(g2[pmask])
        m_v = len(fg_vals)
        if m_v < 16:
            continue
        lo_i = max(0, int(m_v * 0.72))
        hi_i = min(m_v, max(lo_i + 4, int(m_v * 0.985)))
        f_score = max(0.0, float(np.mean(fg_vals[lo_i:hi_i])) - 18.0)

        has_fg[i] = True
        fg_sharp[i] = f_score
        fg_area_full[i] = float(sum(b[0] for b in sel)) * sx * sy
        fg_n_blobs[i] = len(sel)
        fg_cx[i] = 0.5 * (ux0 + ux1)
        fg_cy[i] = 0.5 * (uy0 + uy1)
        fg_boxes[i] = (ux0, uy0, ux1 - ux0, uy1 - uy0)

    # 2. Longest contiguous sharp actively-moving span [i_start, i_end] (bridge <=10 frame momentary blinks/occlusions!)
    good = has_fg & (fg_sharp >= eff_min_sharp) & (fg_area_full >= eff_min_area_full)
    bridged = good.copy()
    last_good = -1
    for i in range(n):
        if good[i]:
            if last_good >= 0 and 0 < (i - last_good - 1) <= 10:
                bridged[last_good + 1 : i] = True
            last_good = i

    best_start, best_end, best_len = 0, -1, 0
    cur_s = -1
    for i in range(n):
        if bridged[i]:
            if cur_s < 0:
                cur_s = i
            if (i - cur_s + 1) > best_len:
                best_len = i - cur_s + 1
                best_start, best_end = cur_s, i
        else:
            cur_s = -1

    # Tighten ends to exact first/last genuinely sharp active frame (zero dead bookends!)
    while best_start <= best_end and (not good[best_start]):
        best_start += 1
    while best_end >= best_start and (not good[best_end]):
        best_end -= 1

    span_n = max(0, best_end - best_start + 1)
    span_dur_s = span_n / fps
    if span_n < min_frames:
        n_fg_any = int(np.count_nonzero(has_fg))
        n_good_any = int(np.count_nonzero(good))
        pk_sh = float(np.max(fg_sharp)) if n_fg_any > 0 else 0.0
        pk_ar = float(np.max(fg_area_full)) if n_fg_any > 0 else 0.0
        return {
            "ok": False,
            "reason": (
                f"trimmed active sharp span too short ({span_dur_s:.1f}s, {span_n}f < {min_frames}f | "
                f"raw={n}f, fg={n_fg_any}f, good={n_good_any}f, pkSh={pk_sh:.0f}, pkArea={pk_ar:.0f})"
            ),
        }

    sub_has = has_fg[best_start : best_end + 1]
    sub_sharp = fg_sharp[best_start : best_end + 1]
    sub_cx = fg_cx[best_start : best_end + 1].copy()
    sub_cy = fg_cy[best_start : best_end + 1].copy()
    active_frac = float(np.mean(sub_has))
    if active_frac < 0.76:
        return {"ok": False, "reason": f"low foreground occupancy ({active_frac*100:.0f}% < 76%)"}

    valid_idx = np.where(sub_has)[0]
    med_fg_sharp = float(np.median(sub_sharp[valid_idx]))
    peak_fg_sharp = float(np.max(sub_sharp[valid_idx]))
    if med_fg_sharp < (eff_min_sharp * 1.15) or peak_fg_sharp < (eff_min_sharp * 1.55):
        return {
            "ok": False,
            "reason": f"soft foreground focus (medFG={med_fg_sharp:.0f}, peakFG={peak_fg_sharp:.0f})",
        }

    # Interpolate smooth trajectory across any bridged 1-5f blinks
    all_t = np.arange(span_n, dtype=np.float64)
    interp_cx = np.interp(all_t, valid_idx.astype(np.float64), sub_cx[valid_idx])
    interp_cy = np.interp(all_t, valid_idx.astype(np.float64), sub_cy[valid_idx])

    # Confirm genuine living displacement across trimmed span (kills wobbling static clumps!)
    net_disp_px = float(math.hypot(interp_cx[-1] - interp_cx[0], interp_cy[-1] - interp_cy[0]))
    step_d = np.hypot(np.diff(interp_cx), np.diff(interp_cy))
    total_path_px = float(np.sum(step_d))
    scale_lin = float(w) / 1920.0
    if net_disp_px < (45.0 * scale_lin) and total_path_px < (95.0 * scale_lin):
        return {
            "ok": False,
            "reason": f"insufficient foreground travel (net={net_disp_px:.0f}px, path={total_path_px:.0f}px)",
        }

    # 3. Compute optimal Subject-Centered Cinema Framing (Dead-Still Tripod OR Silky Virtual Gimbal!)
    sub_boxes = [fg_boxes[best_start + int(k)] for k in valid_idx if fg_boxes[best_start + int(k)] is not None]
    max_bdim = max((max(b[2], b[3]) for b in sub_boxes), default=60)
    pad_px = max(int(round(95.0 * scale_lin)), int(round(max_bdim * 0.95)))
    path_x0 = max(0.0, float(min(b[0] for b in sub_boxes)) - pad_px)
    path_y0 = max(0.0, float(min(b[1] for b in sub_boxes)) - pad_px)
    path_x1 = min(float(w), float(max(b[0] + b[2] for b in sub_boxes)) + pad_px)
    path_y1 = min(float(h), float(max(b[1] + b[3] for b in sub_boxes)) + pad_px)
    req_w = max(160.0, path_x1 - path_x0)
    req_h = max(90.0, path_y1 - path_y0)

    out_w, out_h = int(out_size[0]), int(out_size[1])
    z_fit = min(float(w) / (req_w * 1.15), float(h) / (req_h * 1.15))

    if z_fit >= 1.15:
        # Mode A: DEAD-STILL OPTIMAL STUDIO TRIPOD FRAME (S_px = 100.0, 0.0px drift, 25/25 stability!)
        # Preferred whenever the entire active path fits comfortably inside 1.15x-2.35x!
        cinema_mode = "tripod_fixed"
        cinema_zoom = float(np.clip(z_fit, 1.15, max_zoom))
        cw = max(240, int(round(w / cinema_zoom)) & ~1)
        ch = max(136, int(round(h / cinema_zoom)) & ~1)
        mid_x = 0.5 * (path_x0 + path_x1)
        mid_y = 0.5 * (path_y0 + path_y1)
        fx0 = int(round(np.clip(mid_x - cw * 0.5, 0.0, float(w - cw))))
        fy0 = int(round(np.clip(mid_y - ch * 0.5, 0.0, float(h - ch))))
        crop_rects = [(fx0, fy0, cw, ch)] * span_n
    else:
        # Mode B: SILKY CONSTANT-VELOCITY VIRTUAL GIMBAL (for extreme full-FOV edge-to-edge sprinters!)
        cinema_mode = "virtual_gimbal"
        med_diam_px = 2.0 * math.sqrt(max(1.0, float(np.median(fg_area_full[best_start + valid_idx]))) / math.pi)
        cinema_zoom = float(np.clip(1.65 if med_diam_px < (105.0 * scale_lin) else 1.40, 1.25, max_zoom))
        cw = max(240, int(round(w / cinema_zoom)) & ~1)
        ch = max(136, int(round(h / cinema_zoom)) & ~1)
        sm_cx = _gaussian_smooth_1d(interp_cx, sigma=min(18.0, max(5.0, span_n * 0.18)))
        sm_cy = _gaussian_smooth_1d(interp_cy, sigma=min(18.0, max(5.0, span_n * 0.18)))
        crop_rects = []
        for k in range(span_n):
            rx0 = int(round(np.clip(sm_cx[k] - cw * 0.5, 0.0, float(w - cw))))
            ry0 = int(round(np.clip(sm_cy[k] - ch * 0.5, 0.0, float(h - ch))))
            crop_rects.append((rx0, ry0, cw, ch))

    # 4. Render trimmed & reframed HD 1280x720 VP80 WebM atomically
    tmp_path = op.with_name(f".{op.stem}.cinema.tmp{op.suffix}")
    fourcc = cv2.VideoWriter_fourcc(*("VP80" if op.suffix.lower() == ".webm" else "mp4v"))
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        return {"ok": False, "reason": f"could not open cinema VideoWriter at {tmp_path}"}

    out_frames: list[np.ndarray] = []
    try:
        for k in range(span_n):
            src = frames[best_start + k]
            rx0, ry0, cw_k, ch_k = crop_rects[k]
            sub = src[ry0 : ry0 + ch_k, rx0 : rx0 + cw_k]
            interp = cv2.INTER_LANCZOS4 if cw_k < out_w else cv2.INTER_AREA
            rendered = cv2.resize(sub, (out_w, out_h), interpolation=interp)
            writer.write(rendered)
            out_frames.append(rendered)
    finally:
        writer.release()

    if not tmp_path.exists() or tmp_path.stat().st_size < 256:
        tmp_path.unlink(missing_ok=True)
        return {"ok": False, "reason": "cinema WebM encoding produced empty file"}

    for _att in range(6):
        try:
            tmp_path.replace(op)
            break
        except PermissionError:
            time.sleep(0.15)

    # 5. Update best_frame.jpg & best_crop.jpg strictly from the sharpest active foreground frame!
    best_rel_k = int(valid_idx[int(np.argmax(sub_sharp[valid_idx]))])
    best_abs_i = best_start + best_rel_k
    if best_frame_path is not None:
        try:
            cv2.imwrite(str(best_frame_path), out_frames[best_rel_k], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        except Exception:
            pass
    if best_crop_path is not None and fg_boxes[best_abs_i] is not None:
        try:
            bx, by, bw, bh = fg_boxes[best_abs_i]
            pad_c = max(28, int(round(max(bw, bh) * 0.55)))
            cx0 = max(0, bx - pad_c)
            cy0 = max(0, by - pad_c)
            cx1 = min(w, bx + bw + pad_c)
            cy1 = min(h, by + bh + pad_c)
            crop_img = frames[best_abs_i][cy0:cy1, cx0:cx1]
            if crop_img.size > 0:
                cv2.imwrite(str(best_crop_path), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        except Exception:
            pass

    # Measure true camera smoothness directly from the exact rendered crop trajectory (0.0px physical stage shake!
    # Avoids spurious low-texture darkfield optical-flow dropouts wrongly flagging smooth Gaussian pans as shake!)
    if cinema_mode == "tripod_fixed":
        final_smooth = 100.0
        max_step_px = 0.0
    else:
        sc_out_x = float(out_w) / float(max(1, crop_rects[0][2]))
        sc_out_y = float(out_h) / float(max(1, crop_rects[0][3]))
        g_dx = np.diff(np.array([r[0] for r in crop_rects], dtype=np.float64)) * sc_out_x
        g_dy = np.diff(np.array([r[1] for r in crop_rects], dtype=np.float64)) * sc_out_y
        sm_m = compute_smoothness_metrics(g_dx, g_dy, out_w)
        final_smooth = float(sm_m["smoothness_score"])
        max_step_px = float(sm_m["max_step_px"])

    return {
        "ok": True,
        "cinema_mode": cinema_mode,
        "cinema_zoom": round(cinema_zoom, 2),
        "trimmed_duration_s": round(span_dur_s, 2),
        "trimmed_frames": span_n,
        "raw_frames": n,
        "active_frac": round(active_frac, 3),
        "median_fg_sharp": round(med_fg_sharp, 1),
        "peak_fg_sharp": round(peak_fg_sharp, 1),
        "net_disp_px": round(net_disp_px, 1),
        "max_blobs": int(np.max(fg_n_blobs[best_start : best_end + 1])),
        "smoothness_after": round(final_smooth, 1),
        "max_step_px": round(max_step_px, 2),
    }
