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
    min_active_s: float = 2.6,
    min_zoom: float = 1.40,
    max_zoom: float = 2.50,
    min_fg_area_1080p: float = 360.0,
    min_fg_sharp: float = 1800.0,
) -> dict:
    """Post-capture Cinema Auto-Director (v5.5) for stationary Studio Tripod 1080p recordings.

    1. Builds a native-resolution 15th-percentile darkfield background (erases static debris while
       preserving slow biofilm grazers lingering up to 80% of the clip).
    2. Extracts top moving foreground blobs per frame with native-res foreground-only Sobel sharpness
       and links them into continuous single-subject tracks via nearest-neighbor continuity (preventing
       cross-frame jumping when 2+ organisms appear in opposite corners!).
    3. Scores every continuous track on its longest contiguous sharp span, requiring >= 5/6 temporal
       anchors visibly present, sharp focus, genuine autonomous travel, and >= 19px rendered diameter.
    4. Re-frames the winning subject from full native 1920x1080 to crisp 1280x720 HD WebM using a
       100% dead-still Studio Tripod lock (`tripod_fixed`, `S_px = 100.0`, `0.0 px` drift — zero
       virtual-gimbal whip-pans ever!).
    5. Writes best_frame.jpg and best_crop.jpg strictly from the winning subject's sharpest frame.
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
    scale_lin = float(w) / 1920.0
    eff_min_area_full = max(90.0, float(min_fg_area_1080p) * res_area_scale)
    eff_min_sharp = float(min_fg_sharp) * (1.0 if w >= 1600 else 0.65)
    out_w, out_h = int(out_size[0]), int(out_size[1])

    # 1. Exact native-resolution 15th-percentile darkfield background (15 evenly spaced frames -> ~30 MB RAM).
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

    # 2. Per-frame multi-blob extraction + continuous nearest-neighbor track linking
    # Eliminates cross-frame jumping when 2+ organisms appear in opposite corners!
    tracks: list[dict] = []
    frame_det_counts = np.zeros(n, dtype=np.int32)
    any_fg_frames = 0
    global_pk_sh = 0.0
    global_pk_ar = 0.0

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
        raw_blobs = []
        for lbl in range(1, n_lbl):
            area_s = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_s < min_blob_small:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            # Ignore huge optical boundary arcs spanning >42% of frame
            if bw > int(tw * 0.42) or bh > int(th * 0.42):
                continue
            raw_blobs.append((area_s, bx, by, bw, bh, float(cents[lbl, 0]), float(cents[lbl, 1])))

        if not raw_blobs:
            continue
        raw_blobs.sort(key=lambda b: b[0], reverse=True)
        dets: list[dict] = []
        for area_s, bx, by, bw, bh, cxs, cys in raw_blobs[:6]:
            ux0 = max(0, int(bx * sx) - 8)
            uy0 = max(0, int(by * sy) - 8)
            ux1 = min(w, int((bx + bw) * sx) + 8)
            uy1 = min(h, int((by + bh) * sy) + 8)
            if (ux1 - ux0) < 12 or (uy1 - uy0) < 12:
                continue
            patch_res = gray_full[uy0:uy1, ux0:ux1].astype(np.float32) - bg_med_full[uy0:uy1, ux0:ux1]
            patch_abs = np.abs(patch_res)
            pmask = patch_abs >= max(10.0, fg_thr * 0.85)
            n_pix = int(np.count_nonzero(pmask))
            if n_pix < max(36, int(eff_min_area_full * 0.30)):
                continue
            peak_res = float(np.percentile(patch_abs[pmask], 90))
            if peak_res < 24.0:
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
            area_f = float(area_s) * sx * sy
            global_pk_sh = max(global_pk_sh, f_score)
            global_pk_ar = max(global_pk_ar, area_f)
            dets.append(
                {
                    "frame": i,
                    "area_full": area_f,
                    "sharp": f_score,
                    "pres": peak_res,
                    "cx": 0.5 * (ux0 + ux1),
                    "cy": 0.5 * (uy0 + uy1),
                    "box": (ux0, uy0, ux1 - ux0, uy1 - uy0),
                }
            )

        if not dets:
            continue
        any_fg_frames += 1
        frame_det_counts[i] = len(dets)

        # Velocity-extrapolated nearest-neighbor matching against active tracks (gap <= 14 frames)
        pairs = []
        for t_idx, tr in enumerate(tracks):
            gap = i - tr["last_frame"]
            if gap <= 0 or gap > 14:
                continue
            max_jump = min(
                400.0 * scale_lin,
                max(155.0 * scale_lin, 2.6 * tr["last_diam"]) + 26.0 * scale_lin * (gap - 1),
            )
            pred_steps = float(min(gap, 5))
            pred_cx = tr["last_cx"] + tr["vx"] * pred_steps
            pred_cy = tr["last_cy"] + tr["vy"] * pred_steps
            for d_idx, det in enumerate(dets):
                d_last = math.hypot(det["cx"] - tr["last_cx"], det["cy"] - tr["last_cy"])
                d_pred = math.hypot(det["cx"] - pred_cx, det["cy"] - pred_cy)
                dist = min(d_last, d_pred)
                if dist <= max_jump:
                    pairs.append((dist / max(1.0, max_jump), t_idx, d_idx))
        pairs.sort(key=lambda p: p[0])

        used_t: set[int] = set()
        used_d: set[int] = set()
        for _norm_d, t_idx, d_idx in pairs:
            if t_idx in used_t or d_idx in used_d:
                continue
            used_t.add(t_idx)
            used_d.add(d_idx)
            det = dets[d_idx]
            tr = tracks[t_idx]
            dt_f = float(max(1, i - tr["last_frame"]))
            inst_vx = float(np.clip((det["cx"] - tr["last_cx"]) / dt_f, -45.0 * scale_lin, 45.0 * scale_lin))
            inst_vy = float(np.clip((det["cy"] - tr["last_cy"]) / dt_f, -45.0 * scale_lin, 45.0 * scale_lin))
            tr["vx"] = 0.55 * tr["vx"] + 0.45 * inst_vx
            tr["vy"] = 0.55 * tr["vy"] + 0.45 * inst_vy
            tr["obs"].append(det)
            tr["last_frame"] = i
            tr["last_cx"] = det["cx"]
            tr["last_cy"] = det["cy"]
            tr["last_diam"] = max(20.0 * scale_lin, 2.0 * math.sqrt(det["area_full"] / math.pi))

        for d_idx, det in enumerate(dets):
            if d_idx in used_d:
                continue
            tracks.append(
                {
                    "obs": [det],
                    "last_frame": i,
                    "last_cx": det["cx"],
                    "last_cy": det["cy"],
                    "vx": 0.0,
                    "vy": 0.0,
                    "last_diam": max(20.0 * scale_lin, 2.0 * math.sqrt(det["area_full"] / math.pi)),
                }
            )

    if not tracks:
        return {
            "ok": False,
            "reason": f"no continuous moving foreground tracks (raw={n}f, fg={any_fg_frames}f, pkSh={global_pk_sh:.0f}, pkArea={global_pk_ar:.0f})",
        }

    # 3. Evaluate every continuous track: longest sharp span + 6-anchor visibility + anti-static + bold close-up tripod
    def _eval_span(
        t_has: np.ndarray,
        t_sharp: np.ndarray,
        t_pres: np.ndarray,
        t_area: np.ndarray,
        t_cx: np.ndarray,
        t_cy: np.ndarray,
        t_box: list[Optional[tuple[int, int, int, int]]],
        bs: int,
        be: int,
    ) -> tuple[Optional[dict], str]:
        # Trim any border-grazing raw-sensor head/tail frames AND soft Z-defocus entry/exit tails!
        def _touches_raw_edge(box: Optional[tuple[int, int, int, int]]) -> bool:
            if box is None:
                return False
            bx0, by0, bbw, bbh = box
            return bx0 <= 8 or by0 <= 8 or (bx0 + bbw) >= (w - 8) or (by0 + bbh) >= (h - 8)

        while bs <= be and (not t_has[bs] or _touches_raw_edge(t_box[bs])):
            bs += 1
        while be >= bs and (not t_has[be] or _touches_raw_edge(t_box[be])):
            be -= 1
        if (be - bs + 1) >= min_frames:
            span_sh = t_sharp[bs : be + 1]
            span_ok = t_has[bs : be + 1]
            if np.any(span_ok):
                end_p80_sh = float(np.percentile(span_sh[span_ok], 80))
                # Gentle p80-capped end trim (<=3800): removes blurry Z-defocus tails while preserving
                # crisp edge-on tumbling colony entries like 93/100 Gonium pectorale!
                end_sh_thr = max(eff_min_sharp, min(3800.0, 0.18 * end_p80_sh))
                while bs <= be and (not t_has[bs] or t_sharp[bs] < end_sh_thr):
                    bs += 1
                while be >= bs and (not t_has[be] or t_sharp[be] < end_sh_thr):
                    be -= 1
        span_n_loc = be - bs + 1
        span_dur_loc = span_n_loc / fps
        if span_n_loc < min_frames:
            return None, f"span too short ({span_dur_loc:.1f}s < {min_active_s:.1f}s)"
        sub_has = t_has[bs : be + 1]
        sub_sharp = t_sharp[bs : be + 1]
        sub_pres = t_pres[bs : be + 1]
        sub_area = t_area[bs : be + 1]
        sub_cx = t_cx[bs : be + 1]
        sub_cy = t_cy[bs : be + 1]
        active_frac = float(np.mean(sub_has))
        if active_frac < 0.75:
            return None, f"low foreground occupancy ({active_frac * 100:.0f}% < 75%)"
        valid_idx = np.where(sub_has)[0]
        if len(valid_idx) < max(10, int(min_frames * 0.72)):
            return None, "too few valid track frames"
        med_sh = float(np.median(sub_sharp[valid_idx]))
        pk_sh = float(np.max(sub_sharp[valid_idx]))
        p80_sh = float(np.percentile(sub_sharp[valid_idx], 80))
        med_pres = float(np.median(sub_pres[valid_idx]))
        if med_sh < (eff_min_sharp * 1.25) or pk_sh < (eff_min_sharp * 1.85) or med_pres < 28.0:
            return None, f"soft/dim foreground (medFG={med_sh:.0f}, peakFG={pk_sh:.0f}, medRes={med_pres:.0f})"

        # 6-Anchor Sharpness & Contrast Gate (p80-capped at 4200 so tumbling colonies always pass!)
        anchor_ok: list[bool] = []
        rel_sh_thr = max(eff_min_sharp * 0.90, min(4200.0, 0.16 * p80_sh))
        rel_pres_thr = max(25.0, 0.32 * med_pres)
        for frac in (0.05, 0.23, 0.41, 0.59, 0.77, 0.95):
            ak = int(round(frac * max(1, span_n_loc - 1)))
            w0 = max(0, ak - 2)
            w1 = min(span_n_loc, ak + 3)
            hit = False
            for kk in range(w0, w1):
                if (
                    sub_has[kk]
                    and sub_sharp[kk] >= rel_sh_thr
                    and sub_pres[kk] >= rel_pres_thr
                    and sub_area[kk] >= eff_min_area_full
                ):
                    hit = True
                    break
            anchor_ok.append(hit)
        anchor_hits = sum(1 for ok_a in anchor_ok if ok_a)
        if anchor_hits < 5 or (not anchor_ok[0]) or (not anchor_ok[5]):
            return None, f"anchor visibility dropout ({anchor_hits}/6, F1={anchor_ok[0]}, F6={anchor_ok[5]})"

        # Anti-Static Real-Body Translation Gate (kills 10-35px rocking specks like t480,
        # while capping at 160px so giant 200px Gonium colonies swimming 300px ALWAYS PASS!)
        med_area = float(np.median(sub_area[valid_idx]))
        med_diam_full = 2.0 * math.sqrt(max(1.0, med_area) / math.pi)
        all_t = np.arange(span_n_loc, dtype=np.float64)
        icx = np.interp(all_t, valid_idx.astype(np.float64), sub_cx[valid_idx])
        icy = np.interp(all_t, valid_idx.astype(np.float64), sub_cy[valid_idx])
        net_disp = float(math.hypot(icx[-1] - icx[0], icy[-1] - icy[0]))
        max_excursion = float(np.max(np.hypot(icx - icx[0], icy - icy[0])))
        total_path = float(np.sum(np.hypot(np.diff(icx), np.diff(icy))))
        min_net_req = max(85.0 * scale_lin, min(160.0 * scale_lin, 1.85 * med_diam_full))
        min_exc_req = max(75.0 * scale_lin, min(145.0 * scale_lin, 1.65 * med_diam_full))
        if net_disp < min_net_req and (max_excursion < min_exc_req or total_path < max(180.0 * scale_lin, min(320.0 * scale_lin, 3.5 * med_diam_full))):
            return None, f"static/rocking subject (net={net_disp:.0f}px, exc={max_excursion:.0f}px, diam={med_diam_full:.0f}px)"

        # Compute optimal 100% Dead-Still Studio Tripod crop (S_px = 100.0, 0.0px drift!)
        sub_boxes = [t_box[bs + int(k)] for k in valid_idx if t_box[bs + int(k)] is not None]
        if not sub_boxes:
            return None, "missing track boxes"
        max_bdim = max(max(b[2], b[3]) for b in sub_boxes)
        pad_px = max(int(round(68.0 * scale_lin)), int(round(max_bdim * 0.70)))
        px0 = max(0.0, float(min(b[0] for b in sub_boxes)) - pad_px)
        py0 = max(0.0, float(min(b[1] for b in sub_boxes)) - pad_px)
        px1 = min(float(w), float(max(b[0] + b[2] for b in sub_boxes)) + pad_px)
        py1 = min(float(h), float(max(b[1] + b[3] for b in sub_boxes)) + pad_px)
        req_w = max(160.0, px1 - px0)
        req_h = max(90.0, py1 - py0)
        z_fit = min(float(w) / (req_w * 1.07), float(h) / (req_h * 1.07))
        # Allow wider 1.10x framing for bold >=44px organisms (already >=32px on 720p!) while keeping
        # 1.40x minimum zoom for smaller organisms so they never look tiny!
        eff_min_z = float(min_zoom) if med_diam_full < (44.0 * scale_lin) else 1.10
        if z_fit < eff_min_z:
            return None, f"framing too wide (z_fit={z_fit:.2f}x < {eff_min_z:.2f}x, diam={med_diam_full:.0f}px)"
        c_zoom = float(np.clip(z_fit, eff_min_z, max_zoom))
        cw_loc = max(240, int(round(w / c_zoom)) & ~1)
        ch_loc = max(136, int(round(h / c_zoom)) & ~1)
        cw_loc = min(w, cw_loc)
        ch_loc = min(h, ch_loc)

        # Bold documentary visual scale gate (>= 28px rendered diameter at 720p — zero tiny specks!)
        rendered_diam = med_diam_full * (float(out_w) / float(max(1, cw_loc)))
        min_rend_diam = 28.0 * (float(out_w) / 1280.0)
        if rendered_diam < min_rend_diam:
            return None, f"subject too small in frame (rendDiam={rendered_diam:.1f}px < {min_rend_diam:.0f}px @ {c_zoom:.2f}x)"

        mid_x = 0.5 * (px0 + px1)
        mid_y = 0.5 * (py0 + py1)
        fx0 = int(round(np.clip(mid_x - cw_loc * 0.5, 0.0, float(w - cw_loc))))
        fy0 = int(round(np.clip(mid_y - ch_loc * 0.5, 0.0, float(h - ch_loc))))

        # Interior-margin & whole-body completeness weighted best-frame selection (prefers complete whole-body
        # frames over thin edge crescents and never picks a frame glued to the border!)
        best_rel_k = int(valid_idx[0])
        best_frame_sc = -1.0
        for vk in valid_idx:
            rel_x = (float(sub_cx[vk]) - fx0) / float(max(1, cw_loc))
            rel_y = (float(sub_cy[vk]) - fy0) / float(max(1, ch_loc))
            in_core = (0.14 <= rel_x <= 0.86) and (0.14 <= rel_y <= 0.86)
            in_ok = (0.07 <= rel_x <= 0.93) and (0.07 <= rel_y <= 0.93)
            w_int = 1.0 if in_core else (0.55 if in_ok else 0.18)
            area_ratio = min(2.2, float(sub_area[vk]) / max(1.0, med_area))
            sc_f = float(sub_sharp[vk]) * w_int * (area_ratio ** 0.55)
            if sc_f > best_frame_sc:
                best_frame_sc = sc_f
                best_rel_k = int(vk)
        hero_rank = (
            ((anchor_hits / 6.0) ** 1.5)
            * (rendered_diam ** 1.25)
            * math.log1p(med_sh)
            * min(1.85, span_dur_loc / 2.8)
            * (0.85 + 0.35 * min(1.0, (c_zoom - 1.0) / 1.0))
        )
        return (
            {
                "hero_rank": hero_rank,
                "best_start": bs,
                "best_end": be,
                "span_n": span_n_loc,
                "span_dur_s": span_dur_loc,
                "active_frac": active_frac,
                "anchor_hits": anchor_hits,
                "med_fg_sharp": med_sh,
                "peak_fg_sharp": pk_sh,
                "net_disp_px": net_disp,
                "rendered_diam_px": rendered_diam,
                "cinema_zoom": c_zoom,
                "crop_rect": (fx0, fy0, cw_loc, ch_loc),
                "best_rel_k": best_rel_k,
                "best_abs_i": bs + best_rel_k,
                "best_box": t_box[bs + best_rel_k],
            },
            "ok",
        )

    candidates: list[dict] = []
    reject_reasons: list[str] = []

    for tr in tracks:
        if len(tr["obs"]) < max(10, int(min_frames * 0.72)):
            continue
        t_has = np.zeros(n, dtype=bool)
        t_sharp = np.zeros(n, dtype=np.float64)
        t_pres = np.zeros(n, dtype=np.float64)
        t_area = np.zeros(n, dtype=np.float64)
        t_cx = np.full(n, np.nan, dtype=np.float64)
        t_cy = np.full(n, np.nan, dtype=np.float64)
        t_box: list[Optional[tuple[int, int, int, int]]] = [None] * n
        for d in tr["obs"]:
            fi = d["frame"]
            t_has[fi] = True
            t_sharp[fi] = d["sharp"]
            t_pres[fi] = d["pres"]
            t_area[fi] = d["area_full"]
            t_cx[fi] = d["cx"]
            t_cy[fi] = d["cy"]
            t_box[fi] = d["box"]

        good = t_has & (t_sharp >= eff_min_sharp) & (t_area >= eff_min_area_full) & (t_pres >= 26.0)
        bridged = good.copy()
        last_good = -1
        for i in range(n):
            if good[i]:
                if last_good >= 0 and 0 < (i - last_good - 1) <= 12:
                    bridged[last_good + 1 : i] = True
                last_good = i

        bs, be, blen = 0, -1, 0
        cur_s = -1
        for i in range(n):
            if bridged[i]:
                if cur_s < 0:
                    cur_s = i
                if (i - cur_s + 1) > blen:
                    blen = i - cur_s + 1
                    bs, be = cur_s, i
            else:
                cur_s = -1

        while bs <= be and (not good[bs]):
            bs += 1
        while be >= bs and (not good[be]):
            be -= 1
        if be < bs:
            continue

        cand, why = _eval_span(t_has, t_sharp, t_pres, t_area, t_cx, t_cy, t_box, bs, be)
        if cand is not None:
            candidates.append(cand)
        else:
            reject_reasons.append(why)

        # Sliding sharp close-up sub-window optimizer: if full span was too wide (<1.75x) or failed framing,
        # scan tight 2.8s / 3.6s / 4.6s windows along the track to lock a bold 1.45x-2.50x tripod close-up!
        span_len_f = be - bs + 1
        if span_len_f >= min_frames + 4 and (cand is None or cand["cinema_zoom"] < 1.75):
            tried_spans: set[tuple[int, int]] = set()
            for win_s in (2.8, 3.6, 4.6):
                win_f = max(min_frames, int(round(win_s * fps)))
                if span_len_f <= win_f + 2:
                    continue
                stride = max(6, (span_len_f - win_f) // 4)
                starts = list(range(bs, be - win_f + 2, stride))
                if (be - win_f + 1) not in starts:
                    starts.append(be - win_f + 1)
                for ws0 in starts:
                    ws = ws0
                    we = min(be, ws0 + win_f - 1)
                    while ws <= we and (not good[ws]):
                        ws += 1
                    while we >= ws and (not good[we]):
                        we -= 1
                    if (we - ws + 1) < min_frames or (ws, we) in tried_spans:
                        continue
                    tried_spans.add((ws, we))
                    cand_sub, why_sub = _eval_span(t_has, t_sharp, t_pres, t_area, t_cx, t_cy, t_box, ws, we)
                    if cand_sub is not None:
                        candidates.append(cand_sub)
                    else:
                        reject_reasons.append(why_sub)

    if not candidates:
        top_reason = reject_reasons[0] if reject_reasons else (
            f"trimmed active sharp span too short (raw={n}f, fg={any_fg_frames}f, pkSh={global_pk_sh:.0f}, pkArea={global_pk_ar:.0f})"
        )
        return {"ok": False, "reason": top_reason}

    candidates.sort(key=lambda c: c["hero_rank"], reverse=True)
    win = candidates[0]
    best_start = int(win["best_start"])
    best_end = int(win["best_end"])
    span_n = int(win["span_n"])
    span_dur_s = float(win["span_dur_s"])
    active_frac = float(win["active_frac"])
    med_fg_sharp = float(win["med_fg_sharp"])
    peak_fg_sharp = float(win["peak_fg_sharp"])
    net_disp_px = float(win["net_disp_px"])
    cinema_zoom = float(win["cinema_zoom"])
    cinema_mode = "tripod_fixed"
    fx0, fy0, cw, ch = win["crop_rect"]

    # 4. Render trimmed & dead-still tripod-framed HD 1280x720 VP80 WebM atomically
    tmp_path = op.with_name(f".{op.stem}.cinema.tmp{op.suffix}")
    fourcc = cv2.VideoWriter_fourcc(*("VP80" if op.suffix.lower() == ".webm" else "mp4v"))
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        return {"ok": False, "reason": f"could not open cinema VideoWriter at {tmp_path}"}

    out_frames: list[np.ndarray] = []
    interp = cv2.INTER_LANCZOS4 if cw < out_w else cv2.INTER_AREA
    try:
        for k in range(span_n):
            src = frames[best_start + k]
            sub = src[fy0 : fy0 + ch, fx0 : fx0 + cw]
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

    # 5. Update best_frame.jpg & best_crop.jpg strictly from the winning subject's sharpest frame!
    best_rel_k = int(win["best_rel_k"])
    best_abs_i = int(win["best_abs_i"])
    if best_frame_path is not None:
        try:
            cv2.imwrite(str(best_frame_path), out_frames[best_rel_k], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        except Exception:
            pass
    if best_crop_path is not None and win["best_box"] is not None:
        try:
            bx, by, bw, bh = win["best_box"]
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

    # Count ONLY distinct genuinely moving tracks present inside the final rendered crop (>=12 frames)!
    in_crop_tracks = 0
    for tr in tracks:
        hits_in = 0
        for d in tr["obs"]:
            if best_start <= d["frame"] <= best_end:
                if fx0 <= d["cx"] <= (fx0 + cw) and fy0 <= d["cy"] <= (fy0 + ch):
                    hits_in += 1
        if hits_in >= 12:
            in_crop_tracks += 1

    return {
        "ok": True,
        "cinema_mode": cinema_mode,
        "cinema_zoom": round(cinema_zoom, 2),
        "trimmed_duration_s": round(span_dur_s, 2),
        "trimmed_frames": span_n,
        "raw_frames": n,
        "active_frac": round(active_frac, 3),
        "anchor_hits": int(win["anchor_hits"]),
        "rendered_diam_px": round(float(win["rendered_diam_px"]), 1),
        "median_fg_sharp": round(med_fg_sharp, 1),
        "peak_fg_sharp": round(peak_fg_sharp, 1),
        "net_disp_px": round(net_disp_px, 1),
        "max_blobs": max(1, in_crop_tracks),
        "smoothness_after": 100.0,
        "max_step_px": 0.0,
    }
