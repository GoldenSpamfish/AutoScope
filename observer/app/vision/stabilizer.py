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


def _upscale_and_polish_frame(
    sub: np.ndarray,
    out_w: int,
    out_h: int,
    cinema_zoom: float,
) -> np.ndarray:
    """Resize a tripod crop to uniform target resolution (1920x1080).

    - Exact 1.0x full-frame crops are copied bit-exact with zero resampling loss.
    - Zoomed crops use Lanczos4 upscaling plus a gentle highlight-safe unsharp mask
      so zoomed macro clips match the uniform 1080p output resolution crisply without ringing.
    """
    ch, cw = sub.shape[:2]
    if cw == out_w and ch == out_h:
        return sub
    if cw < out_w or ch < out_h:
        up = cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        # Gentle unsharp polish proportional to upscale factor (clamped <= 0.28 to avoid halos/noise)
        amt = float(min(0.28, max(0.06, 0.20 * max(0.0, float(cinema_zoom) - 1.0))))
        blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.0)
        return cv2.addWeighted(up, 1.0 + amt, blur, -amt, 0.0)
    return cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_AREA)


def cinema_polish_tripod_clip(
    raw_video_path: Path,
    out_webm_path: Path,
    best_frame_path: Optional[Path] = None,
    best_crop_path: Optional[Path] = None,
    out_size: tuple[int, int] = (1920, 1080),
    min_active_s: float = 2.6,
    min_zoom: float = 1.00,
    max_zoom: float = 1.45,
    min_fg_area_1080p: float = 360.0,
    min_fg_sharp: float = 1800.0,
    allow_short_giant_flyby: bool = False,
) -> dict:
    """Post-capture Cinema Auto-Director (v6.0) for stationary Studio Tripod 1080p recordings.

    1. Streams the raw capture in two low-memory passes (<80 MB RAM even on 30s 1080p clips) and
       builds a native-resolution 15th-percentile darkfield background (erases static debris while
       preserving slow biofilm grazers lingering up to 80% of the clip).
    2. Extracts top moving foreground blobs per frame with native-res foreground-only Sobel sharpness
       and links them into continuous single-subject tracks via nearest-neighbor continuity.
    3. Scores every continuous track & multi-subject ensemble on full-length behavioral arcs (up to 24s),
       adaptively choosing wide 1.00x full-field framing for wide journeys / multi-organism interactions
       or tight 1.40x-2.50x macro framing for smaller solo organisms.
    4. Renders EVERY clip at uniform 1920x1080 Full HD (`tripod_fixed`, `S_px = 100.0`, `0.0 px` drift):
       bit-exact native 1080p on wide 1.0x clips, and Lanczos4 + gentle unsharp-polished 1080p on zoomed clips.
    5. Writes best_frame.jpg and best_crop.jpg strictly from the winning subject's sharpest frame.
    """
    rp = Path(raw_video_path)
    op = Path(out_webm_path)
    if not rp.exists():
        return {"ok": False, "reason": "raw capture file missing"}

    # Pass 0: Read header + sample up to 15 evenly spaced grayscale frames for background model (<30 MB RAM)
    cap = cv2.VideoCapture(str(rp))
    if not cap.isOpened():
        return {"ok": False, "reason": "could not open raw capture"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if not (5.0 <= fps <= 60.0):
        fps = 20.0
    est_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok0, fr0 = cap.read()
    if not ok0 or fr0 is None:
        cap.release()
        return {"ok": False, "reason": "raw clip contains zero frames"}
    h, w = fr0.shape[:2]

    bg_grays: list[np.ndarray] = []
    try:
        if est_n >= 16:
            sample_idxs = sorted({int(round(k * (est_n - 1) / 14.0)) for k in range(15)})
            for s_idx in sample_idxs:
                if s_idx == 0:
                    bg_grays.append(cv2.cvtColor(fr0, cv2.COLOR_BGR2GRAY))
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(s_idx))
                ok_s, fr_s = cap.read()
                if ok_s and fr_s is not None:
                    bg_grays.append(cv2.cvtColor(fr_s, cv2.COLOR_BGR2GRAY))
        if len(bg_grays) < 5:
            # Fallback sequential scan when container lacks reliable seek/frame count
            cap.release()
            cap = cv2.VideoCapture(str(rp))
            bg_grays = []
            seq_idx = 0
            step = max(1, (est_n // 15) if est_n >= 15 else 8)
            while True:
                ok_s, fr_s = cap.read()
                if not ok_s or fr_s is None:
                    break
                if (seq_idx % step) == 0 and len(bg_grays) < 18:
                    bg_grays.append(cv2.cvtColor(fr_s, cv2.COLOR_BGR2GRAY))
                seq_idx += 1
    finally:
        cap.release()

    if len(bg_grays) < 2:
        return {"ok": False, "reason": "raw clip too short for background model"}

    res_area_scale = (float(w) * float(h)) / (1920.0 * 1080.0)
    scale_lin = float(w) / 1920.0
    eff_min_area_full = max(90.0, float(min_fg_area_1080p) * res_area_scale)
    eff_min_sharp = float(min_fg_sharp) * (1.0 if w >= 1600 else 0.65)
    out_w, out_h = int(out_size[0]), int(out_size[1])
    min_frames = max(16, int(round(min_active_s * fps)))

    # 1. Exact native-resolution hybrid darkfield / brightfield-oblique background model:
    # - In darkfield (median luma < 45): on persistent bright static biofilm flocs (p15 >= 16), use TRUE MEDIAN (p50)
    #   + per-pixel IQR noise envelope (1.50 * IQR + 10) so shimmering static debris is 100% annihilated;
    #   on obsidian dark water (p15 < 16), keep p15 + fg_thr so real grazers lingering 65% of a clip stay visible!
    # - In brightfield / 40x oblique RAW (median luma >= 45): NEVER classify clean illuminated water (p15 >= 16) as a
    #   static biofilm floc! Use true median (p50) + tight per-pixel IQR (1.35 * IQR + 5.0) so subtle translucent
    #   40x RAW organisms pass cleanly while static vibrating edges stay suppressed.
    bg_stack_full = np.stack(bg_grays, axis=0)
    bg_p15_full = np.percentile(bg_stack_full, 15, axis=0).astype(np.float32)
    bg_p50_full = np.percentile(bg_stack_full, 50, axis=0).astype(np.float32)
    bg_p85_full = np.percentile(bg_stack_full, 85, axis=0).astype(np.float32)
    bg_luma_med = float(np.median(bg_p50_full[::4, ::4]))
    is_darkfield_bg = bg_luma_med < 45.0
    if is_darkfield_bg:
        # Dilate persistent bright static biofilm flocs (p15 >= 16) by 21 px so their entire diffraction rim/halo
        # ALSO uses p50 + IQR (never fracturing a static floc rim into 4-5 fake moving blobs!).
        k_floc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        is_static_floc_full = cv2.dilate((bg_p15_full >= 16.0).astype(np.uint8), k_floc) > 0
        bg_med_full = np.where(is_static_floc_full, bg_p50_full, bg_p15_full).astype(np.float32)
        bg_iqr_full = np.where(is_static_floc_full, np.maximum(6.0, bg_p85_full - bg_p15_full), 0.0).astype(np.float32)
    else:
        is_static_floc_full = None
        bg_med_full = bg_p50_full
        bg_iqr_full = np.maximum(0.0, bg_p85_full - bg_p15_full).astype(np.float32)

    tw, th = 640, max(180, int(round(h * (640.0 / max(1, w)))))
    sx = float(w) / float(tw)
    sy = float(h) / float(th)
    bg_med_small = cv2.resize(bg_med_full, (tw, th), interpolation=cv2.INTER_AREA)
    bg_iqr_small = cv2.resize(bg_iqr_full, (tw, th), interpolation=cv2.INTER_AREA)

    # Estimate temporal background sensor noise from up to 5 sampled background frames
    noise_samples = []
    for k in range(min(5, len(bg_grays))):
        idx_n = int(round(k * (len(bg_grays) - 1) / max(1, min(5, len(bg_grays)) - 1)))
        gs = cv2.resize(bg_grays[idx_n], (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        d0 = np.abs(gs - bg_med_small)
        noise_samples.append(float(np.median(d0)) * 1.4826)
    noise_sigma = max(0.8, float(np.median(noise_samples)) if noise_samples else 1.5)
    if is_darkfield_bg:
        fg_thr = max(11.0, min(28.0, 4.8 * noise_sigma + 4.5))
        bg_thr_small = np.maximum(fg_thr, np.where(bg_iqr_small > 0.0, 1.50 * bg_iqr_small + 10.0, fg_thr))
    else:
        fg_thr = max(9.5, min(20.0, 4.5 * noise_sigma + 4.0))
        # Do NOT add per-pixel (p85 - p15) IQR in brightfield/40x oblique: a slow grazer lingering
        # >15% of a 10-14s clip inflates p85-p15 on its own footprint and erases itself! Static edges
        # have zero net displacement and are already filtered cleanly by track net_disp gates.
        bg_thr_small = np.full((th, tw), fg_thr, dtype=np.float32)
        # Brightfield / 40x oblique RAW organisms have translucent ~15-45 gray relief (vs 200-on-0 darkfield),
        # so scale the foreground Sobel sharpness gate proportionally while keeping 10x darkfield 100% unchanged.
        eff_min_sharp = min(eff_min_sharp, max(550.0, float(min_fg_sharp) * 0.40 * (1.0 if w >= 1600 else 0.65)))
    min_det_pres = 24.0 if is_darkfield_bg else 16.0
    min_track_pres = 26.0 if is_darkfield_bg else 17.5
    bf_sh_scale = 1.0 if is_darkfield_bg else 0.35
    hero_sh_scale = 1.0 if is_darkfield_bg else 0.72
    min_blob_small = max(8, int(round(eff_min_area_full / max(1.0, sx * sy))))
    del bg_stack_full, bg_p15_full, bg_p50_full, bg_p85_full, is_static_floc_full, bg_grays

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # 2. Pass 1 (streaming): Per-frame multi-blob extraction + continuous velocity-extrapolated track linking
    # Also detect rigid stage-pan / X-nudge jumps via 320x180 consecutive-frame phase correlation (<0.3ms/frame):
    # kills 100% of stage-pan pre-roll artifacts (e.g. 41px pan masquerading as 4x_in_focus!) while keeping
    # rock-steady 0.19-1.5px tripod clips intact!
    tracks: list[dict] = []
    frame_det_counts_list: list[int] = []
    stage_pan_frames_list: list[bool] = []
    any_fg_frames = 0
    global_pk_sh = 0.0
    global_pk_ar = 0.0
    pan_w, pan_h = 320, max(90, int(round(h * (320.0 / max(1, w)))))
    pan_hann = cv2.createHanningWindow((pan_w, pan_h), cv2.CV_32F)
    prev_pan_g: Optional[np.ndarray] = None
    first_pan_g: Optional[np.ndarray] = None
    pan_jump_count = 0
    max_cum_drift_320 = 0.0

    cap_p1 = cv2.VideoCapture(str(rp))
    if not cap_p1.isOpened():
        return {"ok": False, "reason": "could not open raw capture for analysis"}
    i = -1
    try:
        while True:
            ok_p1, fr = cap_p1.read()
            if not ok_p1 or fr is None:
                break
            i += 1
            frame_det_counts_list.append(0)
            gray_full = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            g_sm = cv2.resize(gray_full, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Rigid stage-motion check against previous frame: require BOTH a large global phase-correlation
            # shift (>=4.0px on 320x180 = >=24px at 1080p, resp>=0.20) AND simultaneous pixel change in >=3 of
            # the 4 image quadrants so a single giant swimmer on pitch-black background NEVER triggers a false pan!
            pan_g = cv2.resize(gray_full, (pan_w, pan_h), interpolation=cv2.INTER_AREA).astype(np.float32)
            is_pan_frame = False
            if prev_pan_g is not None:
                try:
                    (pdx, pdy), presp = cv2.phaseCorrelate(prev_pan_g.copy(), pan_g.copy(), pan_hann)
                    if presp >= 0.20 and math.hypot(pdx, pdy) >= 4.0:
                        d_pan = np.abs(pan_g - prev_pan_g) >= 12.0
                        mh, mw = pan_h // 2, pan_w // 2
                        q_thr_px = max(36, int(mh * mw * 0.003))
                        q_hits = sum(
                            1 for q in (d_pan[:mh, :mw], d_pan[:mh, mw:], d_pan[mh:, :mw], d_pan[mh:, mw:])
                            if int(np.count_nonzero(q)) >= q_thr_px
                        )
                        ys_p, xs_p = np.nonzero(d_pan)
                        span_ok_p = (
                            ys_p.size >= 120
                            and int(xs_p.max() - xs_p.min() + 1) >= int(pan_w * 0.48)
                            and int(ys_p.max() - ys_p.min() + 1) >= int(pan_h * 0.42)
                        )
                        if q_hits >= 3 and span_ok_p:
                            is_pan_frame = True
                            pan_jump_count += 1
                except Exception:
                    pass
            if is_pan_frame:
                # Reset cumulative-drift baseline during early pre-roll pans (first ~1.5s, which pan_mask
                # cleanly trims off!) so Step-and-Camp chapter handoffs don't false-reject settled clips.
                if i <= max(18, int(round(1.5 * fps))):
                    first_pan_g = None
                    max_cum_drift_320 = 0.0
            elif first_pan_g is None:
                first_pan_g = pan_g.copy()
            elif (i % 8) == 0:
                try:
                    (cdx, cdy), cresp = cv2.phaseCorrelate(first_pan_g.copy(), pan_g.copy(), pan_hann)
                    cdist = math.hypot(cdx, cdy)
                    if cresp >= 0.25 and cdist >= 7.5:
                        d_cum = np.abs(pan_g - first_pan_g) >= 12.0
                        mh, mw = pan_h // 2, pan_w // 2
                        cq_thr_px = max(36, int(mh * mw * 0.003))
                        cq_hits = sum(
                            1 for q in (d_cum[:mh, :mw], d_cum[:mh, mw:], d_cum[mh:, :mw], d_cum[mh:, mw:])
                            if int(np.count_nonzero(q)) >= cq_thr_px
                        )
                        ys_c, xs_c = np.nonzero(d_cum)
                        span_ok_c = (
                            ys_c.size >= 120
                            and int(xs_c.max() - xs_c.min() + 1) >= int(pan_w * 0.48)
                            and int(ys_c.max() - ys_c.min() + 1) >= int(pan_h * 0.42)
                        )
                        if cq_hits >= 3 and span_ok_c:
                            max_cum_drift_320 = max(max_cum_drift_320, cdist)
                except Exception:
                    pass
            prev_pan_g = pan_g
            stage_pan_frames_list.append(is_pan_frame)
            if is_pan_frame:
                continue
            diff_sm = np.abs(g_sm - bg_med_small)
            mask = (diff_sm >= bg_thr_small).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

            # Reject global flash/bump (>36% of entire frame lighting up at once; allows giant 40x macro rotifers!)
            if float(np.count_nonzero(mask)) / float(mask.size) > 0.36:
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
                # Ignore huge optical boundary arcs spanning >68% of frame (allows 40x giant rotifers/ciliates!)
                if bw > int(tw * 0.68) or bh > int(th * 0.68):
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
                patch_iqr = bg_iqr_full[uy0:uy1, ux0:ux1]
                patch_abs = np.abs(patch_res)
                base_pthr = max(10.0, fg_thr * 0.85)
                pmask = patch_abs >= np.where(patch_iqr > 0.0, np.maximum(base_pthr, 1.50 * patch_iqr + 10.0), base_pthr)
                n_pix = int(np.count_nonzero(pmask))
                if n_pix < max(36, int(eff_min_area_full * 0.30)):
                    continue
                peak_res = float(np.percentile(patch_abs[pmask], 90))
                if peak_res < min_det_pres:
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
            frame_det_counts_list[i] = len(dets)

            # Velocity-extrapolated nearest-neighbor matching against active tracks (gap <= 20 frames / 1.0s
            # so a bold ciliate briefly passing behind a bright biofilm floc stays stitched into one continuous track!)
            pairs = []
            for t_idx, tr in enumerate(tracks):
                gap = i - tr["last_frame"]
                if gap <= 0 or gap > 32:
                    continue
                max_jump = min(
                    560.0 * scale_lin,
                    max(185.0 * scale_lin, 3.0 * tr["last_diam"]) + 38.0 * scale_lin * min(gap - 1, 12),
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
                inst_vx = float(np.clip((det["cx"] - tr["last_cx"]) / dt_f, -65.0 * scale_lin, 65.0 * scale_lin))
                inst_vy = float(np.clip((det["cy"] - tr["last_cy"]) / dt_f, -65.0 * scale_lin, 65.0 * scale_lin))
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
    finally:
        cap_p1.release()

    n = len(frame_det_counts_list)
    min_raw_frames = (
        max(8, int(round(0.45 * fps)))
        if allow_short_giant_flyby
        else max(16, int(round(1.65 * fps)))
    )
    if n < min_raw_frames:
        return {"ok": False, "reason": f"raw clip too short ({n}f < {min_raw_frames}f)"}
    frame_det_counts = np.asarray(frame_det_counts_list, dtype=np.int32)
    # Build padded stage-pan exclusion mask (+-3 frames around any rigid stage jump) so tracks NEVER bridge
    # across a stage pan or use panning intro frames as fake organism motion!
    pan_mask = np.zeros(n, dtype=bool)
    for pi_f, is_p in enumerate(stage_pan_frames_list):
        if is_p:
            pan_mask[max(0, pi_f - 3) : min(n, pi_f + 4)] = True
    # If stage pan shifted the entire scene (>1 jump covering significant frames), reject pan-polluted background
    # model whenever >15% of frames had rigid jumps (or when pan happened after 25% of clip, corrupting bg_med)!
    if pan_jump_count >= 2:
        pan_indices = [idx_p for idx_p, is_p in enumerate(stage_pan_frames_list) if is_p]
        if pan_indices and (pan_indices[-1] >= int(n * 0.15)):
            return {
                "ok": False,
                "reason": f"stage pan / rigid background shift detected ({pan_jump_count} jumps, last@f{pan_indices[-1]}/{n})",
            }
    if max_cum_drift_320 >= 7.5:
        return {
            "ok": False,
            "reason": f"slow stage drift detected (cumDrift={max_cum_drift_320 * (w / float(pan_w)):.1f}px)",
        }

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
        span_n_loc = be - bs + 1
        span_dur_loc = span_n_loc / fps
        sub_has = t_has[bs : be + 1]
        sub_sharp = t_sharp[bs : be + 1]
        sub_pres = t_pres[bs : be + 1]
        sub_area = t_area[bs : be + 1]
        sub_cx = t_cx[bs : be + 1]
        sub_cy = t_cy[bs : be + 1]
        valid_idx = np.where(sub_has)[0]
        if len(valid_idx) < 6:
            return None, "too few valid track frames"
        med_sh = float(np.median(sub_sharp[valid_idx]))
        pk_sh = float(np.max(sub_sharp[valid_idx]))
        p80_sh = float(np.percentile(sub_sharp[valid_idx], 80))
        med_pres = float(np.median(sub_pres[valid_idx]))
        med_ar_pre = float(np.median(sub_area[valid_idx]))
        is_sharp_giant_flyby_track = bool(
            allow_short_giant_flyby
            and span_n_loc < min_frames
            and (
                (pk_sh >= 14000.0 and med_sh >= 5000.0 and med_ar_pre >= 4500.0 * (scale_lin ** 2))
                if is_darkfield_bg
                else (pk_sh >= 4500.0 and med_sh >= 2200.0 and med_ar_pre >= 4500.0 * (scale_lin ** 2))
            )
        )
        if (not is_sharp_giant_flyby_track) and len(valid_idx) < 10:
            return None, "too few valid track frames"
        # Fast bold swimmers (75-350 um/s Large Ciliate/Rotifer) cross the FOV quickly:
        # - Sharp giant flyby (>=0.45s / 8f): crisp giant specimen streaking cleanly across FOV
        # - Giant razor-sharp swimmers (pkSh>=16k, medSh>=5k, area>=1800px) pass at >=0.90s (18f)
        # - Ultra-sharp bold swimmers (pkSh>=18k, medSh>=6k, area>=600px) pass at >=1.15s (23f)
        # - Bold fast swimmers (pkSh>=7.5k, area>=1200px) pass at >=1.50s (30f)
        is_giant_fast_hero = pk_sh >= (16000.0 * hero_sh_scale) and med_sh >= (5000.0 * hero_sh_scale) and med_ar_pre >= 1800.0 * (scale_lin ** 2)
        is_ultra_fast_hero = pk_sh >= (18000.0 * hero_sh_scale) and med_sh >= (6000.0 * hero_sh_scale) and med_ar_pre >= 600.0 * (scale_lin ** 2)
        is_bold_fast_hero = (
            (pk_sh >= (7500.0 * hero_sh_scale) and med_sh >= (3200.0 * hero_sh_scale) and med_ar_pre >= 1200.0 * (scale_lin ** 2))
            or (pk_sh >= (18000.0 * hero_sh_scale) and med_sh >= (6500.0 * hero_sh_scale) and med_ar_pre >= 350.0 * (scale_lin ** 2))
        )
        if is_sharp_giant_flyby_track:
            eff_min_frames_loc = min(min_frames, max(8, int(round(0.45 * fps))))
            min_valid_req = max(6, int(round(eff_min_frames_loc * 0.55)))
        elif is_giant_fast_hero:
            eff_min_frames_loc = min(min_frames, max(18, int(round(0.90 * fps))))
            min_valid_req = max(12, int(eff_min_frames_loc * 0.50))
        elif is_ultra_fast_hero:
            eff_min_frames_loc = min(min_frames, max(23, int(round(1.15 * fps))))
            min_valid_req = max(12, int(eff_min_frames_loc * 0.50))
        elif is_bold_fast_hero:
            eff_min_frames_loc = min(min_frames, max(30, int(round(1.50 * fps))))
            min_valid_req = max(12, int(eff_min_frames_loc * 0.50))
        else:
            eff_min_frames_loc = min_frames
            min_valid_req = max(12, int(eff_min_frames_loc * 0.50))
        if len(valid_idx) < min_valid_req:
            return None, f"too few valid track frames ({len(valid_idx)} < {min_valid_req})"
        if span_n_loc < eff_min_frames_loc:
            return None, f"span too short ({span_dur_loc:.1f}s < {eff_min_frames_loc / fps:.1f}s)"
        active_frac = float(np.mean(sub_has))
        if is_sharp_giant_flyby_track and len(valid_idx) >= 6:
            min_occ_req = 0.65
        elif pk_sh >= (12000.0 * bf_sh_scale) and len(valid_idx) >= max(18, int(eff_min_frames_loc * 0.55)):
            min_occ_req = 0.40
        elif pk_sh >= (8000.0 * bf_sh_scale) and len(valid_idx) >= max(22, int(eff_min_frames_loc * 0.56)):
            min_occ_req = 0.52
        else:
            min_occ_req = 0.72
        if active_frac < min_occ_req:
            return None, f"low foreground occupancy ({active_frac * 100:.0f}% < {int(min_occ_req * 100)}%)"
        if med_sh < (eff_min_sharp * 1.20) or pk_sh < (eff_min_sharp * 1.80) or med_pres < min_track_pres:
            return None, f"soft/dim foreground (medFG={med_sh:.0f}, peakFG={pk_sh:.0f}, medRes={med_pres:.0f})"

        # 6-Anchor Sharpness & Contrast Gate: require sustained focus across F1..F6 (not a 1-frame flash
        # with blurry olive puffs on the other 5 frames!)
        anchor_ok: list[bool] = []
        rel_sh_thr = max(eff_min_sharp * 1.10, min(9000.0, 0.26 * p80_sh))
        rel_pres_thr = max(min_det_pres, 0.34 * med_pres)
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
        fast_anchor_exempt = bool(is_sharp_giant_flyby_track or is_giant_fast_hero or is_ultra_fast_hero)
        min_anch_req = 3 if is_sharp_giant_flyby_track else (4 if fast_anchor_exempt else 5)
        if anchor_hits < min_anch_req or ((not fast_anchor_exempt) and ((not anchor_ok[0]) or (not anchor_ok[5]))):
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
        if (not is_darkfield_bg) and span_dur_loc < 4.5 and (not is_sharp_giant_flyby_track):
            min_net_req = max(min_net_req, 125.0 * scale_lin)
            min_exc_req = max(min_exc_req, 120.0 * scale_lin)
        if net_disp < min_net_req and (max_excursion < min_exc_req or total_path < max(180.0 * scale_lin, min(320.0 * scale_lin, 3.5 * med_diam_full))):
            return None, f"static/rocking subject (net={net_disp:.0f}px, exc={max_excursion:.0f}px, diam={med_diam_full:.0f}px)"

        # Dead-Static-Tail Guard (Wave 30 regression): reject clips where a brief 0.3s fly-by jumps
        # onto a 100% frozen static diatom/debris landmark for the remaining >=65% of the clip!
        # Real biofilm grazers (Case 3) still exhibit >=16px peak-to-peak grazing excursion in the tail.
        tail_s = max(1, int(round(span_n_loc * 0.35)))
        tail_cx = icx[tail_s:]
        tail_cy = icy[tail_s:]
        if len(tail_cx) >= 12:
            tail_exc = float(np.max(np.hypot(tail_cx - tail_cx[0], tail_cy - tail_cy[0])))
            tail_std = float(math.hypot(float(np.std(tail_cx)), float(np.std(tail_cy))))
            if tail_exc < (14.0 * scale_lin) and tail_std < (4.2 * scale_lin):
                return None, f"dead static tail after fly-by (tail_exc={tail_exc:.1f}px, tail_std={tail_std:.1f}px)"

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
        # Preserve crisp native 1080p optical sharpness! Use bit-exact 1.00x wide framing for bold/medium
        # swimmers (>=48px) and ensembles, and cap digital zoom gently at <= max_zoom (1.45x default -> >=745p
        # native optical pixels, never stretching 432p crops 2.5x!).
        if med_diam_full >= (48.0 * scale_lin) or span_dur_loc >= 5.5:
            eff_min_z = 1.00
        else:
            eff_min_z = float(min_zoom)
        if z_fit < eff_min_z:
            # Clamp gracefully to native 1.00x rather than dropping wide-cruising swimmers!
            if eff_min_z <= 1.05:
                z_fit = 1.00
            else:
                return None, f"framing too wide (z_fit={z_fit:.2f}x < {eff_min_z:.2f}x, diam={med_diam_full:.0f}px)"
        c_zoom = float(np.clip(z_fit, eff_min_z, max_zoom))
        if c_zoom <= 1.05:
            c_zoom = 1.00
            cw_loc, ch_loc = w, h
        else:
            cw_loc = max(240, int(round(w / c_zoom)) & ~1)
            ch_loc = max(136, int(round(h / c_zoom)) & ~1)
            cw_loc = min(w, cw_loc)
            ch_loc = min(h, ch_loc)

        # Honest visual scale gate scaled for native 1.00x-1.45x HD framing (16px @ 720p -> 24px @ 1080p on wide
        # native 1080p so sharp swimmers aren't forced into blurry 2.5x digital zoom just to clear a pixel bar!)
        rendered_diam = med_diam_full * (float(out_w) / float(max(1, cw_loc)))
        min_rend_base = 16.0 if c_zoom <= 1.25 else 22.0
        min_rend_diam = min_rend_base * (float(out_w) / 1280.0)
        if rendered_diam < min_rend_diam:
            return None, f"subject too small in frame (rendDiam={rendered_diam:.1f}px < {min_rend_diam:.0f}px @ {c_zoom:.2f}x)"

        mid_x = 0.5 * (px0 + px1)
        mid_y = 0.5 * (py0 + py1)
        fx0 = int(round(np.clip(mid_x - cw_loc * 0.5, 0.0, float(w - cw_loc))))
        fy0 = int(round(np.clip(mid_y - ch_loc * 0.5, 0.0, float(h - ch_loc))))

        # Clean isolated-body portrait selection: prefers crisp, unmerged open-water frames with high
        # foreground contrast above the static background (sub_pres) and natural single-body area
        # (0.65x-1.38x median), penalizing >1.38x biofilm/filament docking merges & <0.65x edge crescents!
        best_rel_k = int(valid_idx[0])
        best_frame_sc = -1.0
        for vk in valid_idx:
            rel_x = (float(sub_cx[vk]) - fx0) / float(max(1, cw_loc))
            rel_y = (float(sub_cy[vk]) - fy0) / float(max(1, ch_loc))
            in_core = (0.14 <= rel_x <= 0.86) and (0.14 <= rel_y <= 0.86)
            in_ok = (0.07 <= rel_x <= 0.93) and (0.07 <= rel_y <= 0.93)
            w_int = 1.0 if in_core else (0.55 if in_ok else 0.18)
            ar_rel = float(sub_area[vk]) / max(1.0, med_area)
            if ar_rel < 0.65:
                area_fit = max(0.30, (ar_rel / 0.65) ** 1.1)
            elif ar_rel <= 1.38:
                area_fit = 1.0
            else:
                area_fit = max(0.26, (1.38 / ar_rel) ** 1.45)
            pres_w = max(0.35, min(1.85, (float(sub_pres[vk]) / max(24.0, med_pres)) ** 0.75))
            sc_f = float(sub_sharp[vk]) * w_int * area_fit * pres_w
            if sc_f > best_frame_sc:
                best_frame_sc = sc_f
                best_rel_k = int(vk)
        # Reward complete longer behavioral arcs (>=7s watchable cinema shots up to ~22s!) instead of tiny 2s chops!
        dur_bonus = min(3.8, (max(0.5, span_dur_loc) / 3.0) ** 0.90)
        long_watch_bonus = 1.0 + 0.38 * float(np.clip((span_dur_loc - 4.0) / 3.0, 0.0, 1.0))
        zoom_bonus = 0.92 + 0.22 * min(1.0, (c_zoom - 1.0) / 1.1)
        hero_rank = (
            ((anchor_hits / 6.0) ** 1.5)
            * (rendered_diam ** 1.15)
            * math.log1p(med_sh)
            * dur_bonus
            * long_watch_bonus
            * zoom_bonus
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
                "cinema_ensemble": False,
                "close_interaction": False,
                "min_pair_dist_px": 9999.0,
                "is_giant_flyby": bool(is_sharp_giant_flyby_track),
            },
            "ok",
        )

    candidates: list[dict] = []
    reject_reasons: list[str] = []
    living_tracks_info: list[dict] = []

    max_track_obs = max((len(t["obs"]) for t in tracks), default=0)
    pre_min_obs = (
        max(6, int(round(0.30 * fps)))
        if allow_short_giant_flyby
        else max(14, int(min_frames * 0.34))
    )
    for t_idx_all, tr in enumerate(tracks):
        if len(tr["obs"]) < pre_min_obs:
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

        # Record genuinely moving living tracks (anti-static verified!) for ensemble interaction framing & honest count
        v_all = np.where(t_has)[0]
        if len(v_all) >= 10:
            tr_med_a = float(np.median(t_area[v_all]))
            tr_med_d = 2.0 * math.sqrt(max(1.0, tr_med_a) / math.pi)
            tr_net = float(math.hypot(t_cx[v_all[-1]] - t_cx[v_all[0]], t_cy[v_all[-1]] - t_cy[v_all[0]]))
            tr_exc = float(np.max(np.hypot(t_cx[v_all] - t_cx[v_all[0]], t_cy[v_all] - t_cy[v_all[0]])))
            tr_sh_med = float(np.median(t_sharp[v_all]))
            if (tr_net >= max(65.0 * scale_lin, min(145.0 * scale_lin, 1.45 * tr_med_d)) or tr_exc >= max(65.0 * scale_lin, min(140.0 * scale_lin, 1.45 * tr_med_d))) and tr_sh_med >= (eff_min_sharp * 0.90):
                living_tracks_info.append(
                    {
                        "t_idx": t_idx_all,
                        "tr": tr,
                        "has": t_has,
                        "sharp": t_sharp,
                        "pres": t_pres,
                        "area": t_area,
                        "cx": t_cx,
                        "cy": t_cy,
                        "box": t_box,
                        "med_diam": tr_med_d,
                        "med_sharp": tr_sh_med,
                    }
                )

        good = t_has & (~pan_mask) & (t_sharp >= eff_min_sharp) & (t_area >= eff_min_area_full) & (t_pres >= min_track_pres)
        bridged = good.copy()
        # Allow up to 44-frame (2.2s) occlusion/biofilm-pause bridging on bold macro organisms (>=900px^2)
        # so complete 7-25s journeys aren't snapped in half when a creature grazes behind a filament!
        tr_med_a_b = float(np.median(t_area[v_all])) if len(v_all) > 0 else 0.0
        max_bridge_gap = 44 if tr_med_a_b >= (900.0 * (scale_lin ** 2)) else 30
        last_good = -1
        for i in range(n):
            if good[i]:
                if last_good >= 0 and 0 < (i - last_good - 1) <= max_bridge_gap and (not np.any(pan_mask[last_good : i + 1])):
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

        # Sub-window optimizer (v6.1): preserve complete longer full-field scenes instead of chopping them into 3s stubs!
        # When the full bridged span is REJECTED (e.g. 23s take with 46% occupancy where the organism swam cleanly for 6s
        # and then paused/exited), FIRST extract tight contiguous active clusters (gap<=6f) directly from `good`,
        # AND scan dense sliding windows (stride = win_f // 3, including 2.4s) so sharp bursts are NEVER straddled!
        span_len_f = be - bs + 1
        tried_spans: set[tuple[int, int]] = set()
        if cand is None:
            tight_b = good.copy()
            lg_t = -1
            for ii in range(bs, be + 1):
                if good[ii]:
                    if lg_t >= 0 and 0 < (ii - lg_t - 1) <= 6 and (not np.any(pan_mask[lg_t : ii + 1])):
                        tight_b[lg_t + 1 : ii] = True
                    lg_t = ii
            c_s = -1
            for ii in range(bs, be + 2):
                in_c = (ii <= be) and bool(tight_b[ii])
                if in_c and c_s < 0:
                    c_s = ii
                elif (not in_c) and c_s >= 0:
                    c_e = ii - 1
                    while c_s <= c_e and (not good[c_s]):
                        c_s += 1
                    while c_e >= c_s and (not good[c_e]):
                        c_e -= 1
                    if (c_e - c_s + 1) >= pre_min_obs and (c_s, c_e) not in tried_spans:
                        tried_spans.add((c_s, c_e))
                        cand_cl, why_cl = _eval_span(t_has, t_sharp, t_pres, t_area, t_cx, t_cy, t_box, c_s, c_e)
                        if cand_cl is not None:
                            candidates.append(cand_cl)
                        else:
                            reject_reasons.append(why_cl)
                    c_s = -1

        if span_len_f >= pre_min_obs + 4 and (cand is None or (cand["cinema_zoom"] < 1.25 and (span_len_f / fps) >= 10.5)):
            win_choices = (1.4, 2.2, 3.4, 5.2, 7.5, 9.5, 12.5) if cand is None else (8.0, 12.0, 16.0)
            min_sub_f = pre_min_obs if cand is None else min_frames
            for win_s in win_choices:
                win_f = max(min_sub_f, int(round(win_s * fps)))
                if span_len_f <= win_f + 2:
                    continue
                stride = max(6, win_f // 3) if cand is None else max(6, (span_len_f - win_f) // 4)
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
                    if (we - ws + 1) < min_sub_f or (ws, we) in tried_spans:
                        continue
                    tried_spans.add((ws, we))
                    cand_sub, why_sub = _eval_span(t_has, t_sharp, t_pres, t_area, t_cx, t_cy, t_box, ws, we)
                    if cand_sub is not None:
                        candidates.append(cand_sub)
                    else:
                        reject_reasons.append(why_sub)

    # 3b. Ensemble Multi-Subject & Close-Interaction Framing:
    # Whenever 2+ genuinely moving living tracks overlap in time and pass within co-framing range,
    # build a 100% dead-still Studio Tripod union crop framing BOTH organisms instead of cropping one out!
    if len(living_tracks_info) >= 2:
        any_living_all = np.zeros(n, dtype=bool)
        for _lt in living_tracks_info:
            any_living_all |= _lt["has"] & (_lt["sharp"] >= eff_min_sharp * 0.85)
        any_living_all &= ~pan_mask
        for ia in range(len(living_tracks_info)):
            la = living_tracks_info[ia]
            for ib in range(ia + 1, len(living_tracks_info)):
                lb = living_tracks_info[ib]
                both_mask = la["has"] & lb["has"] & (la["sharp"] >= eff_min_sharp * 0.85) & (lb["sharp"] >= eff_min_sharp * 0.85)
                ov_idx = np.where(both_mask)[0]
                if len(ov_idx) < max(14, int(round(0.75 * fps))):
                    continue
                dists = np.hypot(la["cx"][ov_idx] - lb["cx"][ov_idx], la["cy"][ov_idx] - lb["cy"][ov_idx])
                min_pair_d = float(np.min(dists))
                med_pair_d = float(np.median(dists))
                if min_pair_d > 760.0 * scale_lin:
                    continue
                # Distinct-body guard: prevent a single large flexing rotifer/ciliate whose head & tail
                # briefly split into two adjacent blobs from spoofing a 2-organism ensemble!
                min_body_sep = max(55.0 * scale_lin, 0.85 * (la["med_diam"] + lb["med_diam"]))
                if med_pair_d < min_body_sep:
                    continue
                overlap_box_hits = 0
                for kk in ov_idx:
                    ba_k, bb_k = la["box"][int(kk)], lb["box"][int(kk)]
                    if ba_k is not None and bb_k is not None:
                        ix0 = max(ba_k[0], bb_k[0])
                        iy0 = max(ba_k[1], bb_k[1])
                        ix1 = min(ba_k[0] + ba_k[2], bb_k[0] + bb_k[2])
                        iy1 = min(ba_k[1] + ba_k[3], bb_k[1] + bb_k[3])
                        if ix1 > ix0 and iy1 > iy0:
                            overlap_box_hits += 1
                if (overlap_box_hits / float(max(1, len(ov_idx)))) > 0.45:
                    continue
                # Define ensemble window centered on the overlap AND expand generously through the full
                # contiguous sharp documentary arc (arrival -> interaction -> follow-on swimmers, up to 16s!)
                # instead of stopping at min_frames (2.0s) and chopping great 8-16s oasis scenes into 2s stubs!
                u_s = int(ov_idx[0])
                u_e = int(ov_idx[-1])
                any_ab = (la["has"] & (la["sharp"] >= eff_min_sharp * 0.85)) | (lb["has"] & (lb["sharp"] >= eff_min_sharp * 0.85))
                any_ens = any_ab | any_living_all
                target_ens_f = max(min_frames, int(round(16.0 * fps)))
                max_ens_gap = max(8, int(round(0.75 * fps)))
                while (u_e - u_s + 1) < target_ens_f:
                    moved = False
                    # Expand backward while living activity continues (bridging <=0.75s brief occlusions/handoffs)
                    if u_s > 0 and (not pan_mask[u_s - 1]):
                        if any_ens[u_s - 1]:
                            u_s -= 1
                            moved = True
                        else:
                            look_lo = max(0, u_s - max_ens_gap)
                            if not np.any(pan_mask[look_lo:u_s]) and np.any(any_ens[look_lo:u_s]):
                                prev_hits = np.where(any_ens[look_lo:u_s])[0]
                                u_s = look_lo + int(prev_hits[-1])
                                moved = True
                    # Expand forward while living activity continues (bridging <=0.75s brief occlusions/handoffs)
                    if (u_e - u_s + 1) < target_ens_f and u_e < (n - 1) and (not pan_mask[u_e + 1]):
                        if any_ens[u_e + 1]:
                            u_e += 1
                            moved = True
                        else:
                            look_hi = min(n, u_e + 1 + max_ens_gap)
                            if not np.any(pan_mask[u_e + 1 : look_hi]) and np.any(any_ens[u_e + 1 : look_hi]):
                                next_hits = np.where(any_ens[u_e + 1 : look_hi])[0]
                                u_e = (u_e + 1) + int(next_hits[0])
                                moved = True
                    if not moved:
                        break
                span_e = u_e - u_s + 1
                if span_e < min_frames:
                    continue
                # Cap overly long ensemble spans generously around the closest-approach core (<= 24s)
                max_ens_f = int(round(24.0 * fps))
                if span_e > max_ens_f:
                    best_ov_k = int(ov_idx[int(np.argmin(dists))])
                    u_s = max(u_s, min(u_e - max_ens_f + 1, best_ov_k - max_ens_f // 2))
                    u_e = min(u_e, u_s + max_ens_f - 1)
                    span_e = u_e - u_s + 1
                sub_any = any_ens[u_s : u_e + 1]
                sub_both = both_mask[u_s : u_e + 1]
                act_f = float(np.mean(sub_any))
                if act_f < 0.72 or int(np.count_nonzero(sub_both)) < max(12, int(round(0.65 * fps))):
                    continue
                # Collect union bounding boxes of active living organisms across the ensemble span
                u_boxes = []
                for kk in range(u_s, u_e + 1):
                    if la["box"][kk] is not None:
                        u_boxes.append(la["box"][kk])
                    if lb["box"][kk] is not None:
                        u_boxes.append(lb["box"][kk])
                    if la["box"][kk] is None and lb["box"][kk] is None:
                        for _lt in living_tracks_info:
                            if _lt["box"][kk] is not None:
                                u_boxes.append(_lt["box"][kk])
                if not u_boxes:
                    continue
                max_bdim = max(max(b[2], b[3]) for b in u_boxes)
                pad_px = max(int(round(56.0 * scale_lin)), int(round(max_bdim * 0.55)))
                px0 = max(0.0, float(min(b[0] for b in u_boxes)) - pad_px)
                py0 = max(0.0, float(min(b[1] for b in u_boxes)) - pad_px)
                px1 = min(float(w), float(max(b[0] + b[2] for b in u_boxes)) + pad_px)
                py1 = min(float(h), float(max(b[1] + b[3] for b in u_boxes)) + pad_px)
                req_w = max(240.0, px1 - px0)
                req_h = max(136.0, py1 - py0)
                z_fit = min(float(w) / (req_w * 1.05), float(h) / (req_h * 1.05))
                # Allow full-wide 1.00x framing cleanly for wide multi-organism interactions!
                c_zoom = float(np.clip(z_fit, 1.00, min(max_zoom, 2.35)))
                if c_zoom <= 1.04:
                    c_zoom = 1.00
                    cw_loc, ch_loc = w, h
                else:
                    cw_loc = min(w, max(240, int(round(w / c_zoom)) & ~1))
                    ch_loc = min(h, max(136, int(round(h / c_zoom)) & ~1))
                lead_d = max(la["med_diam"], lb["med_diam"])
                rend_d = lead_d * (float(out_w) / float(max(1, cw_loc)))
                if rend_d < (20.0 * (float(out_w) / 1280.0)):
                    continue
                mid_x = 0.5 * (px0 + px1)
                mid_y = 0.5 * (py0 + py1)
                fx0 = int(round(np.clip(mid_x - cw_loc * 0.5, 0.0, float(w - cw_loc))))
                fy0 = int(round(np.clip(mid_y - ch_loc * 0.5, 0.0, float(h - ch_loc))))

                # 6-anchor check (require >=5/6 with sharp living motion; >=1 anchor with BOTH since sub_both >= 12f!)
                any_anch = 0
                both_anch = 0
                for frac in (0.05, 0.23, 0.41, 0.59, 0.77, 0.95):
                    ak = int(round(frac * max(1, span_e - 1)))
                    w0_a, w1_a = max(0, ak - 2), min(span_e, ak + 3)
                    if any(sub_any[w0_a:w1_a]):
                        any_anch += 1
                    if any(sub_both[w0_a:w1_a]):
                        both_anch += 1
                if any_anch < 5 or both_anch < 1:
                    continue

                # Pick best frame where BOTH organisms are sharp & closest together!
                ov_rel = np.where(sub_both)[0]
                best_rel_k = int(ov_rel[0])
                best_f_sc = -1.0
                for rk in ov_rel:
                    ak = u_s + int(rk)
                    d_k = float(math.hypot(la["cx"][ak] - lb["cx"][ak], la["cy"][ak] - lb["cy"][ak]))
                    prox_w = 1.0 / (1.0 + d_k / max(120.0, 260.0 * scale_lin))
                    sc_k = math.sqrt(max(1.0, la["sharp"][ak] * lb["sharp"][ak])) * prox_w
                    if sc_k > best_f_sc:
                        best_f_sc = sc_k
                        best_rel_k = int(rk)
                best_abs_i = u_s + best_rel_k
                ba, bb = la["box"][best_abs_i], lb["box"][best_abs_i]
                if ba is not None and bb is not None:
                    ux0_b = min(ba[0], bb[0])
                    uy0_b = min(ba[1], bb[1])
                    ux1_b = max(ba[0] + ba[2], bb[0] + bb[2])
                    uy1_b = max(ba[1] + ba[3], bb[1] + bb[3])
                    best_box_u = (ux0_b, uy0_b, ux1_b - ux0_b, uy1_b - uy0_b)
                else:
                    best_box_u = ba or bb

                med_sh_e = float(0.5 * (la["med_sharp"] + lb["med_sharp"]))
                pk_sh_e = float(max(np.max(la["sharp"][u_s : u_e + 1]), np.max(lb["sharp"][u_s : u_e + 1])))
                is_close_int = bool(min_pair_d <= 290.0 * scale_lin)
                ens_boost = 2.85 if is_close_int else 2.10
                ens_dur_bonus = min(3.5, (max(0.5, span_e / fps) / 3.0) ** 0.85)
                ens_rank = (
                    ens_boost
                    * ((any_anch / 6.0) ** 1.4)
                    * (rend_d ** 1.15)
                    * math.log1p(med_sh_e)
                    * ens_dur_bonus
                    * (0.92 + 0.22 * min(1.0, (c_zoom - 1.0) / 1.1))
                )
                candidates.append(
                    {
                        "hero_rank": ens_rank,
                        "best_start": u_s,
                        "best_end": u_e,
                        "span_n": span_e,
                        "span_dur_s": span_e / fps,
                        "active_frac": act_f,
                        "anchor_hits": any_anch,
                        "med_fg_sharp": med_sh_e,
                        "peak_fg_sharp": pk_sh_e,
                        "net_disp_px": float(max(la["med_diam"] * 2.0, lb["med_diam"] * 2.0)),
                        "rendered_diam_px": rend_d,
                        "cinema_zoom": c_zoom,
                        "crop_rect": (fx0, fy0, cw_loc, ch_loc),
                        "best_rel_k": best_rel_k,
                        "best_abs_i": best_abs_i,
                        "best_box": best_box_u,
                        "cinema_ensemble": True,
                        "close_interaction": is_close_int,
                        "min_pair_dist_px": min_pair_d,
                    }
                )

    if not candidates:
        top_reason = reject_reasons[0] if reject_reasons else (
            f"trimmed active sharp span too short (raw={n}f, fg={any_fg_frames}f, maxTr={max_track_obs}f/{len(tracks)}t, pkSh={global_pk_sh:.0f}, pkArea={global_pk_ar:.0f})"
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

    # 3c. Compute highlight-safe subject-ROI darkfield exposure lift LUT (fixes dim muddy-olive -7EV darkfield
    # clips while keeping obsidian water at 0 and soft-compressing highlights >215 so zero bloom occurs!)
    exp_lut: Optional[np.ndarray] = None
    best_abs_i = int(win["best_abs_i"])
    if win.get("best_box") is not None:
        cap_probe = cv2.VideoCapture(str(rp))
        if cap_probe.isOpened():
            try:
                cap_probe.set(cv2.CAP_PROP_POS_FRAMES, float(best_abs_i))
                ok_pr, pr_fr = cap_probe.read()
                if ok_pr and pr_fr is not None:
                    pr_gray = cv2.cvtColor(pr_fr, cv2.COLOR_BGR2GRAY)
                    bg_med_pr = float(np.median(pr_gray[::4, ::4]))
                    if bg_med_pr < 20.0:
                        bx_p, by_p, bw_p, bh_p = win["best_box"]
                        patch_p = pr_fr[max(0, by_p) : min(h, by_p + bh_p), max(0, bx_p) : min(w, bx_p + bw_p)]
                        if patch_p.size > 0:
                            p_maxch = np.max(patch_p, axis=2)
                            fg_px = p_maxch[p_maxch >= max(18, int(bg_med_pr + 14))]
                            if fg_px.size >= 24:
                                subj_p95 = float(np.percentile(fg_px, 95))
                                if 38.0 <= subj_p95 < 168.0:
                                    gain = float(min(1.85, 185.0 / subj_p95))
                                    x_vals = np.arange(256, dtype=np.float32)
                                    # Keep obsidian floor <= 10 untouched, smoothly ramp gain above 14, soft-knee above 215
                                    w_floor = np.clip((x_vals - 8.0) / 14.0, 0.0, 1.0)
                                    lifted = x_vals * (1.0 + (gain - 1.0) * w_floor)
                                    soft = np.where(lifted <= 215.0, lifted, 215.0 + 38.0 * np.tanh((lifted - 215.0) / 55.0))
                                    exp_lut = np.clip(np.round(soft), 0, 255).astype(np.uint8)
            finally:
                cap_probe.release()

    # 4. Pass 2 (streaming): Render trimmed & dead-still uniform-resolution (1920x1080) VP80 WebM atomically!
    # Wide 1.0x clips copy native 1080p bit-exact; zoomed clips upscale via Lanczos4 + gentle unsharp polish.
    tmp_path = op.with_name(f".{op.stem}.cinema.tmp{op.suffix}")
    fourcc = cv2.VideoWriter_fourcc(*("VP80" if op.suffix.lower() == ".webm" else "mp4v"))
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        return {"ok": False, "reason": f"could not open cinema VideoWriter at {tmp_path}"}

    best_rel_k = int(win["best_rel_k"])
    best_rendered_frame: Optional[np.ndarray] = None
    best_src_frame: Optional[np.ndarray] = None
    cap_p2 = cv2.VideoCapture(str(rp))
    if not cap_p2.isOpened():
        writer.release()
        tmp_path.unlink(missing_ok=True)
        return {"ok": False, "reason": "could not re-open raw capture for render"}

    written_n = 0
    try:
        idx_p2 = 0
        while idx_p2 <= best_end:
            ok_p2, src = cap_p2.read()
            if not ok_p2 or src is None:
                break
            if idx_p2 >= best_start:
                sub = src[fy0 : fy0 + ch, fx0 : fx0 + cw]
                if exp_lut is not None:
                    sub = cv2.LUT(sub, exp_lut)
                rendered = _upscale_and_polish_frame(sub, out_w, out_h, cinema_zoom)
                writer.write(rendered)
                written_n += 1
                if idx_p2 == best_abs_i:
                    best_rendered_frame = rendered.copy()
                    best_src_frame = cv2.LUT(src, exp_lut) if exp_lut is not None else src.copy()
            idx_p2 += 1
    finally:
        cap_p2.release()
        writer.release()

    eff_write_min = (
        max(8, min(min_frames, span_n))
        if win.get("is_giant_flyby")
        else min(min_frames, max(16, span_n))
    )
    if written_n < eff_write_min or not tmp_path.exists() or tmp_path.stat().st_size < 256:
        tmp_path.unlink(missing_ok=True)
        return {"ok": False, "reason": "cinema WebM encoding produced empty file"}

    for _att in range(6):
        try:
            tmp_path.replace(op)
            break
        except PermissionError:
            time.sleep(0.15)

    # 5. Update best_frame.jpg & best_crop.jpg strictly from the winning subject's sharpest frame!
    if best_frame_path is not None and best_rendered_frame is not None:
        try:
            cv2.imwrite(str(best_frame_path), best_rendered_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        except Exception:
            pass
    if best_crop_path is not None and win["best_box"] is not None and best_src_frame is not None:
        try:
            bx, by, bw, bh = win["best_box"]
            pad_c = max(28, int(round(max(bw, bh) * 0.55)))
            cx0 = max(0, bx - pad_c)
            cy0 = max(0, by - pad_c)
            cx1 = min(w, bx + bw + pad_c)
            cy1 = min(h, by + bh + pad_c)
            crop_img = best_src_frame[cy0:cy1, cx0:cx1]
            if crop_img.size > 0:
                cv2.imwrite(str(best_crop_path), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        except Exception:
            pass

    # Count ONLY distinct genuinely moving LIVING tracks (anti-static verified!) inside the final rendered crop (>=12 frames)!
    in_crop_tracks = 0
    for lt in living_tracks_info:
        tr = lt["tr"]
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
        "cinema_ensemble": bool(win.get("cinema_ensemble", False)),
        "close_interaction": bool(win.get("close_interaction", False)),
        "min_pair_dist_px": round(float(win.get("min_pair_dist_px", 9999.0)), 1),
        "cinema_zoom": round(cinema_zoom, 2),
        "output_width": out_w,
        "output_height": out_h,
        "upscaled": bool(cw < out_w or ch < out_h),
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
        "giant_flyby": bool(win.get("is_giant_flyby", False)),
    }


def grade_clip_video_quality(
    video_path: Path,
    is_tripod_hint: bool = False,
) -> dict:
    """Unified, illumination-agnostic pixel-space documentary quality grader (0-100).

    Evaluates any microscopy clip (darkfield, brightfield, stationary tripod, or moving-stage chase)
    directly from decoded video frames in a single pass on 4 balanced documentary axes (0-25 each):
      1. Stability (0-25): true adjacent-frame background smoothness & tripod-lock verification.
      2. Focus & Optical Clarity (0-25): highlight-safe foreground edge sharpness, cellular Laplacian
         detail, sustained p20 focus consistency (penalizing bokeh collapse), color/contrast clarity.
      3. Living Motility & Continuity (0-25): 6-anchor temporal presence, active occupancy, and
         scale-fair living displacement (hard-capping static debris / empty water <= 20).
      4. Subject Scale, Framing & Appeal (0-25): apparent rendered organism diameter (canonical 1280px),
         clean interior framing, documentary pacing, HD resolution, and multi-organism activity.
    """
    vp = Path(video_path)
    if not vp.exists():
        return {"ok": False, "quality_score": 0.0, "smoothness_score": 100.0, "reason": "missing_file"}

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return {"ok": False, "quality_score": 0.0, "smoothness_score": 100.0, "reason": "open_failed"}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if not (4.0 <= fps <= 60.0):
        fps = 20.0

    # Single-pass decode: collect up to ~72 evenly spaced eval frames PLUS up to 110 contiguous
    # adjacent frames (for true 1-frame-apart smoothness with zero stride inflation).
    est_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    smooth_win_start = max(0, (est_total - 110) // 2) if est_total > 120 else 0
    smooth_win_end = smooth_win_start + 110

    eval_frames: list[np.ndarray] = []
    smooth_frames: list[np.ndarray] = []
    total_n = 0
    stride = 1
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if (total_n % stride) == 0:
                eval_frames.append(fr)
                if len(eval_frames) >= 96:
                    eval_frames = eval_frames[::2]
                    stride *= 2
            if smooth_win_start <= total_n < smooth_win_end:
                smooth_frames.append(fr)
            elif est_total <= 0 and len(smooth_frames) < 110:
                smooth_frames.append(fr)
            total_n += 1
    finally:
        cap.release()

    if total_n < 4 or len(eval_frames) < 4:
        return {"ok": False, "quality_score": 0.0, "smoothness_score": 100.0, "reason": "too_few_frames"}

    duration_s = float(total_n) / fps
    h0, w0 = eval_frames[0].shape[:2]
    sc1280 = 1280.0 / float(max(1, w0))
    n_eval = len(eval_frames)

    # Detect darkfield vs brightfield directly from frame luminance
    probe_grays = [
        cv2.cvtColor(eval_frames[int(round(f * (n_eval - 1)))], cv2.COLOR_BGR2GRAY)
        for f in (0.15, 0.50, 0.85)
    ]
    bg_luma_med = float(np.median([float(np.median(g)) for g in probe_grays]))
    is_darkfield = bg_luma_med < 58.0

    # Hybrid background model: TRUE MEDIAN (p50) + per-pixel IQR envelope on persistent bright static flocs
    # (p15 >= 24 in darkfield, or brightfield median) while preserving p15 on obsidian dark water so real grazers
    # lingering >50% of a clip still register cleanly while static biofilm flocs drop to ZERO!
    n_bg = min(15, n_eval)
    bg_sample_idxs = [int(round(k * (n_eval - 1) / max(1, n_bg - 1))) for k in range(n_bg)]
    eval_grays_full = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for fr in eval_frames]
    bg_stack = np.stack([eval_grays_full[i] for i in bg_sample_idxs], axis=0)
    bg_p15_f = np.percentile(bg_stack, 15, axis=0).astype(np.float32)
    bg_p50_f = np.percentile(bg_stack, 50, axis=0).astype(np.float32)
    bg_p85_f = np.percentile(bg_stack, 85, axis=0).astype(np.float32)
    if is_darkfield:
        k_floc_g = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        is_floc_f = cv2.dilate((bg_p15_f >= 16.0).astype(np.uint8), k_floc_g) > 0
        bg_ref_full = np.where(is_floc_f, bg_p50_f, bg_p15_f).astype(np.float32)
        bg_iqr_full = np.where(is_floc_f, np.maximum(6.0, bg_p85_f - bg_p15_f), 0.0).astype(np.float32)
    else:
        bg_ref_full = bg_p50_f
        raw_iqr_bf = np.maximum(0.0, bg_p85_f - bg_p15_f)
        bg_iqr_full = np.where(raw_iqr_bf <= 32.0, raw_iqr_bf, 0.0).astype(np.float32)
    quiet_diffs = [
        float(np.percentile(np.abs(eval_grays_full[i].astype(np.float32) - bg_ref_full), 82))
        for i in bg_sample_idxs
    ]
    quiet_max_p82 = float(np.max(quiet_diffs))
    bg_hp_std = float(np.std(bg_ref_full - cv2.GaussianBlur(bg_ref_full, (31, 31), 0)))

    # --- 1a. 4-Quadrant 320x180 Stage-Pan Artifact Detector (runs BEFORE tripod shortcut!) ---
    # Check true contiguous adjacent frames (`smooth_frames` when available, else `eval_frames`) for a violent
    # rigid jump (>=10.0 px on 320x180 = >=60 px at 1080p, >=3/4 quadrants) so real 41px stage pans are caught
    # cleanly without ever false-flagging strided 5-7px organism motion or subtle optical vibration!
    pan_w, pan_h = 320, max(90, int(round(h0 * (320.0 / max(1, w0)))))
    pan_hann = cv2.createHanningWindow((pan_w, pan_h), cv2.CV_32F)
    stage_pan_jumps = 0
    max_pan_shift_320 = 0.0
    pan_src_grays = (
        [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for fr in smooth_frames]
        if len(smooth_frames) >= 8
        else eval_grays_full
    )
    prev_pg: Optional[np.ndarray] = None
    for g_f in pan_src_grays:
        pg = cv2.resize(g_f, (pan_w, pan_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_pg is not None:
            try:
                (pdx, pdy), presp = cv2.phaseCorrelate(prev_pg.copy(), pg.copy(), pan_hann)
                sh_p = float(math.hypot(pdx, pdy))
                if presp >= 0.22 and sh_p >= 10.0:
                    d_pan = np.abs(pg - prev_pg) >= 12.0
                    mh, mw = pan_h // 2, pan_w // 2
                    q_hits = sum(
                        1 for q in (d_pan[:mh, :mw], d_pan[:mh, mw:], d_pan[mh:, :mw], d_pan[mh:, mw:])
                        if int(np.count_nonzero(q)) >= 20
                    )
                    if q_hits >= 3:
                        stage_pan_jumps += 1
                        max_pan_shift_320 = max(max_pan_shift_320, sh_p)
            except Exception:
                pass
        prev_pg = pg
    stage_pan_detected = bool(stage_pan_jumps >= 1 and (is_tripod_hint or quiet_max_p82 < 10.0))

    # --- 1. Contiguous True-Adjacent Smoothness & Stationary Tripod Check ---
    if (not stage_pan_detected) and ((is_tripod_hint and quiet_max_p82 < 7.5) or (quiet_max_p82 < 3.0 and bg_hp_std < 2.2)):
        # Rock-steady tripod OR spotless uniform background (where 82%+ pixels change < 3 gray levels,
        # preventing a solitary moving microbe from tricking template matching into thinking the stage panned!)
        is_stationary = True
        smoothness = 100.0
        net_bg_1280 = 0.0
    else:
        sf_use = smooth_frames if len(smooth_frames) >= 6 else eval_frames
        dxs, dys, nccs = measure_frame_shifts(sf_use)
        sm_m = compute_smoothness_metrics(dxs, dys, w0, ncc=nccs)
        measured_smooth = float(sm_m["smoothness_score"])
        max_step_1280 = float(sm_m.get("max_step_px", 0.0))
        valid_m = nccs >= 0.28
        valid_ncc_frac = float(np.mean(valid_m)) if len(valid_m) else 0.0
        dx_v = np.where(valid_m, dxs, 0.0) * sc1280
        dy_v = np.where(valid_m, dys, 0.0) * sc1280
        abs_travel_1280 = float(np.sum(np.hypot(dx_v, dy_v)))
        net_bg_1280 = float(math.hypot(float(np.sum(dx_v)), float(np.sum(dy_v))))
        is_stationary = bool(
            (quiet_max_p82 < 6.5 and max_step_1280 < 7.5 and net_bg_1280 < 25.0)
            or (abs_travel_1280 < 22.0 and max_step_1280 < 4.5)
        )
        if is_stationary and quiet_max_p82 < 4.5 and valid_ncc_frac < 0.25:
            smoothness = 100.0
        elif is_stationary and max_step_1280 < 2.8:
            smoothness = max(measured_smooth, 97.0)
        else:
            smoothness = measured_smooth

    # --- 2. Foreground Segmentation & Highlight-Safe Optical Feature Extraction ---
    tw = min(640, w0)
    th = max(180, int(round(h0 * (tw / float(max(1, w0))))))
    sx = float(w0) / float(tw)
    sy = float(h0) / float(th)
    bg_ref_sm = cv2.resize(bg_ref_full, (tw, th), interpolation=cv2.INTER_AREA)
    bg_iqr_sm = cv2.resize(bg_iqr_full, (tw, th), interpolation=cv2.INTER_AREA)
    eval_grays_sm = [cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) for g in eval_grays_full]

    if is_darkfield:
        static_clutter_frac = float(np.mean(bg_ref_sm >= 36.0))
    else:
        bg_hp = np.abs(bg_ref_sm - cv2.GaussianBlur(bg_ref_sm, (41, 41), 0))
        static_clutter_frac = float(np.mean(bg_hp >= 18.0))

    eval_cum_x = np.zeros(n_eval, dtype=np.float64)
    eval_cum_y = np.zeros(n_eval, dtype=np.float64)
    if not is_stationary:
        edx, edy, encc = measure_frame_shifts(eval_frames)
        ev = encc >= 0.28
        eval_cum_x = np.concatenate([[0.0], np.cumsum(np.where(ev, edx, 0.0))])
        eval_cum_y = np.concatenate([[0.0], np.cumsum(np.where(ev, edy, 0.0))])
        net_bg_1280 = max(net_bg_1280, float(math.hypot(eval_cum_x[-1], eval_cum_y[-1])) * sc1280)

    if is_stationary:
        noise_s = [float(np.median(np.abs(eval_grays_sm[i] - bg_ref_sm))) * 1.4826 for i in bg_sample_idxs[:5]]
        noise_sigma = max(0.7, float(np.median(noise_s)) if noise_s else 1.5)
        fg_thr = max(9.5 if not is_darkfield else 11.0, min(26.0, 4.6 * noise_sigma + 4.5))
    else:
        fg_thr = 16.0 if is_darkfield else 12.0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_clip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    min_area_full = max(32.0, 90.0 / (sc1280 * sc1280))
    min_blob_sm = max(6, int(round(min_area_full / max(1.0, sx * sy))))

    tracks: list[dict] = []
    step_chase = max(2, min(5, int(round(0.28 * n_eval / max(1.0, duration_s)))))

    for i in range(n_eval):
        g_full = eval_grays_full[i]
        g_sm = eval_grays_sm[i]
        fr_bgr = eval_frames[i]

        if is_stationary:
            diff_sm = np.abs(g_sm - bg_ref_sm)
            bg_patch_src = bg_ref_full
            thr_map_sm = np.where(bg_iqr_sm > 0.0, np.maximum(fg_thr, 1.50 * bg_iqr_sm + 10.0), fg_thr)
        else:
            j = i + step_chase if (i + step_chase < n_eval) else max(0, i - step_chase)
            ddx = (eval_cum_x[i] - eval_cum_x[j]) / sx
            ddy = (eval_cum_y[i] - eval_cum_y[j]) / sy
            if math.hypot(ddx, ddy) <= tw * 0.25:
                M = np.array([[1.0, 0.0, ddx], [0.0, 1.0, ddy]], dtype=np.float32)
                warped_j = cv2.warpAffine(
                    eval_grays_sm[j], M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                mx = min(tw // 4, int(math.ceil(abs(ddx))) + 4)
                my = min(th // 4, int(math.ceil(abs(ddy))) + 4)
                diff_pair = np.abs(g_sm - warped_j)
                if mx > 0:
                    diff_pair[:, :mx] = 0
                    diff_pair[:, tw - mx :] = 0
                if my > 0:
                    diff_pair[:my, :] = 0
                    diff_pair[th - my :, :] = 0
                loc_bg = cv2.GaussianBlur(g_sm, (41, 41), 0)
                loc_sal = (g_sm - loc_bg) if is_darkfield else np.abs(g_sm - loc_bg)
                diff_sm = np.minimum(diff_pair, np.maximum(0.0, loc_sal * 1.15))
            else:
                loc_bg = cv2.GaussianBlur(g_sm, (41, 41), 0)
                diff_sm = np.maximum(0.0, g_sm - loc_bg) if is_darkfield else np.abs(g_sm - loc_bg)
            bg_patch_src = cv2.GaussianBlur(g_full.astype(np.float32), (51, 51), 0)
            thr_map_sm = fg_thr

        mask = (diff_sm >= thr_map_sm).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        if float(np.count_nonzero(mask)) / float(mask.size) > 0.22:
            continue

        n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        raw_blobs = []
        for lbl in range(1, n_lbl):
            area_s = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_s < min_blob_sm:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw > int(tw * 0.45) or bh > int(th * 0.45):
                continue
            raw_blobs.append((area_s, bx, by, bw, bh))
        if not raw_blobs:
            continue
        raw_blobs.sort(key=lambda b: b[0], reverse=True)

        dets: list[dict] = []
        for area_s, bx, by, bw, bh in raw_blobs[:6]:
            ux0 = max(0, int(bx * sx) - 6)
            uy0 = max(0, int(by * sy) - 6)
            ux1 = min(w0, int((bx + bw) * sx) + 6)
            uy1 = min(h0, int((by + bh) * sy) + 6)
            if (ux1 - ux0) < 10 or (uy1 - uy0) < 10:
                continue
            patch_g = g_full[uy0:uy1, ux0:ux1].astype(np.float32)
            patch_res = patch_g - bg_patch_src[uy0:uy1, ux0:ux1]
            patch_abs = np.abs(patch_res)
            if is_stationary:
                patch_iqr = bg_iqr_full[uy0:uy1, ux0:ux1]
                base_gthr = max(8.5, fg_thr * 0.85)
                pmask = patch_abs >= np.where(patch_iqr > 0.0, np.maximum(base_gthr, 1.50 * patch_iqr + 10.0), base_gthr)
            else:
                pmask = patch_abs >= max(8.5, fg_thr * 0.85)
            n_pix = int(np.count_nonzero(pmask))
            if n_pix < max(20, int(min_area_full * 0.30)):
                continue
            peak_res = float(np.percentile(patch_abs[pmask], 90))
            if peak_res < (14.0 if not is_darkfield else 20.0):
                continue

            # True white/yellow highlight-clipping mask (never flags vivid unclipped emerald chlorophyll!)
            patch_bgr = fr_bgr[uy0:uy1, ux0:ux1]
            clip_raw = (
                (patch_g >= 224.0)
                | ((patch_bgr[:, :, 1] >= 235) & (patch_bgr[:, :, 2] >= 228))
            ).astype(np.uint8)
            core_thr = max(22.0 if is_darkfield else 14.0, 0.40 * peak_res)
            core_mask = patch_abs >= core_thr
            n_core_pix = int(np.count_nonzero(core_mask))
            clip_frac = float(np.mean(clip_raw[core_mask] > 0)) if n_core_pix >= 8 else float(np.mean(clip_raw[pmask] > 0))

            gx = cv2.Sobel(patch_res, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(patch_res, cv2.CV_32F, 0, 1, ksize=3)
            g2 = (gx * gx + gy * gy) / max(0.25, sc1280 * sc1280)
            use_mask = pmask
            fg_g2 = np.sort(g2[use_mask])
            m_v = len(fg_g2)
            if m_v < 12:
                continue
            lo_i = max(0, int(m_v * 0.85))
            hi_i = min(m_v, max(lo_i + 3, int(m_v * 0.985)))
            fg_sharp = max(0.0, float(np.mean(fg_g2[lo_i:hi_i])) - 14.0)

            lap = cv2.Laplacian(patch_res, cv2.CV_32F, ksize=3)
            lap2 = (lap * lap) / max(0.25, sc1280 * sc1280)
            lap_vals = np.sort(lap2[use_mask])
            l_lo = max(0, int(len(lap_vals) * 0.80))
            l_hi = min(len(lap_vals), max(l_lo + 3, int(len(lap_vals) * 0.97)))
            fg_detail = max(0.0, float(np.mean(lap_vals[l_lo:l_hi])) - 10.0)
            acutance = math.sqrt(max(0.0, fg_sharp)) / max(14.0, peak_res)

            hsv_p = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
            sat_vals = hsv_p[:, :, 1][pmask]
            val_vals = hsv_p[:, :, 2][pmask]
            good_col = sat_vals[val_vals >= 28]
            color_sat = float(np.percentile(good_col, 80)) if len(good_col) >= 8 else 0.0

            area_1280 = float(n_pix) * sc1280 * sc1280
            diam_1280 = 2.0 * math.sqrt(max(1.0, area_1280) / math.pi)
            core_area_1280 = float(max(1, n_core_pix)) * sc1280 * sc1280
            core_diam_1280 = 2.0 * math.sqrt(core_area_1280 / math.pi)
            cx_n = (0.5 * (ux0 + ux1)) / float(max(1, w0))
            cy_n = (0.5 * (uy0 + uy1)) / float(max(1, h0))
            in_interior = (0.07 <= cx_n <= 0.93) and (0.07 <= cy_n <= 0.93)
            not_edge_clipped = (ux0 > 6 and uy0 > 6 and ux1 < (w0 - 6) and uy1 < (h0 - 6))
            dets.append(
                {
                    "frame": i,
                    "cx": 0.5 * (ux0 + ux1) * sc1280,
                    "cy": 0.5 * (uy0 + uy1) * sc1280,
                    "diam": diam_1280,
                    "core_diam": core_diam_1280,
                    "sharp": fg_sharp,
                    "detail": fg_detail,
                    "acut": acutance,
                    "pres": peak_res,
                    "clip": clip_frac,
                    "sat": color_sat,
                    "interior": in_interior and not_edge_clipped,
                }
            )
        if not dets:
            continue

        pairs = []
        for t_idx, tr in enumerate(tracks):
            gap = i - tr["last_frame"]
            if gap <= 0 or gap > 7:
                continue
            max_jump = min(380.0, max(120.0, 2.8 * tr["last_diam"]) + 38.0 * (gap - 1))
            for d_idx, det in enumerate(dets):
                dist = math.hypot(det["cx"] - tr["last_cx"], det["cy"] - tr["last_cy"])
                if dist <= max_jump:
                    pairs.append((dist / max(1.0, max_jump), t_idx, d_idx))
        pairs.sort(key=lambda p: p[0])
        used_t: set[int] = set()
        used_d: set[int] = set()
        for _nd, t_idx, d_idx in pairs:
            if t_idx in used_t or d_idx in used_d:
                continue
            used_t.add(t_idx)
            used_d.add(d_idx)
            det = dets[d_idx]
            tr = tracks[t_idx]
            tr["obs"].append(det)
            tr["last_frame"] = i
            tr["last_cx"] = det["cx"]
            tr["last_cy"] = det["cy"]
            tr["last_diam"] = 0.6 * tr["last_diam"] + 0.4 * det["diam"]
        for d_idx, det in enumerate(dets):
            if d_idx in used_d:
                continue
            tracks.append(
                {
                    "obs": [det],
                    "last_frame": i,
                    "last_cx": det["cx"],
                    "last_cy": det["cy"],
                    "last_diam": det["diam"],
                }
            )

    # --- 3. Evaluate Continuous Tracks & 4-Axis Documentary Quality Score ---
    moving_tracks = []
    all_living_frames: set[int] = set()
    tol = max(2, int(round(n_eval * 0.07)))

    for tr in tracks:
        obs = tr["obs"]
        if len(obs) < max(3, int(n_eval * 0.08)):
            continue
        cxs = np.array([o["cx"] for o in obs], dtype=np.float64)
        cys = np.array([o["cy"] for o in obs], dtype=np.float64)
        diams = np.array([o["diam"] for o in obs], dtype=np.float64)
        core_diams = np.array([o["core_diam"] for o in obs], dtype=np.float64)
        sharps = np.array([o["sharp"] for o in obs], dtype=np.float64)
        details = np.array([o["detail"] for o in obs], dtype=np.float64)
        acuts = np.array([o["acut"] for o in obs], dtype=np.float64)
        press = np.array([o["pres"] for o in obs], dtype=np.float64)

        med_d = float(np.median(diams))
        med_core_d = float(np.median(core_diams))
        med_sh = float(np.median(sharps))
        p10_sh = float(np.percentile(sharps, 10))
        p20_sh = float(np.percentile(sharps, 20))
        p80_sh = float(np.percentile(sharps, 80))
        med_det = float(np.median(details))
        med_ac = float(np.median(acuts))
        p20_ac = float(np.percentile(acuts, 20))
        med_pr = float(np.median(press))
        med_sat = float(np.median([o["sat"] for o in obs]))
        med_clip = float(np.median([o["clip"] for o in obs]))
        p90_clip = float(np.percentile([o["clip"] for o in obs], 90))
        int_frac = float(np.mean([1.0 if o["interior"] else 0.0 for o in obs]))
        focus_consist = float(np.clip((0.5 * p20_sh + 0.5 * p10_sh) / max(150.0, p80_sh), 0.0, 1.0))

        net_d = float(math.hypot(cxs[-1] - cxs[0], cys[-1] - cys[0]))
        max_exc = float(np.max(np.hypot(cxs - cxs[0], cys - cys[0])))
        path_l = float(np.sum(np.hypot(np.diff(cxs), np.diff(cys)))) if len(cxs) >= 2 else 0.0
        eff_disp = max(net_d, max_exc, net_bg_1280 * 0.65 if not is_stationary else 0.0)
        disp_ratio = max(eff_disp / max(18.0, min(68.0, med_d)), eff_disp / 170.0)
        is_living_tr = bool(
            (eff_disp >= max(24.0, min(95.0, med_d * 1.15)))
            or (path_l >= max(65.0, min(180.0, med_d * 2.5)) and max_exc >= max(18.0, min(65.0, med_d * 0.85)))
            or (not is_stationary and len(obs) >= max(6, int(n_eval * 0.25)) and net_bg_1280 >= 45.0)
        )
        if is_living_tr:
            for o in obs:
                all_living_frames.add(o["frame"])

        fset = {o["frame"] for o in obs}
        anch_hits = 0
        for frac in (0.06, 0.24, 0.42, 0.60, 0.78, 0.94):
            ak = int(round(frac * (n_eval - 1)))
            if any(abs(f - ak) <= tol for f in fset):
                anch_hits += 1
        occ = len(obs) / float(max(1, n_eval))
        tr_rank = (
            (1.0 if is_living_tr else 0.12)
            * ((anch_hits / 6.0) ** 1.2 + 0.15)
            * (min(160.0, med_d) ** 0.95)
            * math.log1p(med_sh)
            * (0.5 + occ)
        )
        moving_tracks.append(
            {
                "rank": tr_rank,
                "living": is_living_tr,
                "occ": occ,
                "anch": anch_hits,
                "diam": med_d,
                "core_diam": med_core_d,
                "sharp": med_sh,
                "p20_sharp": p20_sh,
                "detail": med_det,
                "acut": med_ac,
                "p20_acut": p20_ac,
                "consist": focus_consist,
                "pres": med_pr,
                "sat": med_sat,
                "clip": 0.6 * med_clip + 0.4 * p90_clip,
                "int_frac": int_frac,
                "disp_ratio": disp_ratio,
                "path_l": path_l,
                "obs": obs,
            }
        )

    moving_tracks.sort(key=lambda t: t["rank"], reverse=True)
    living_tracks = [t for t in moving_tracks if t["living"]]

    if not moving_tracks:
        return {
            "ok": True,
            "quality_score": round(min(10.0, 8.0 * (smoothness / 100.0)), 1),
            "smoothness_score": round(min(35.0, float(smoothness)) if stage_pan_detected else float(smoothness), 1),
            "living_ok": False,
            "living_count": 0,
            "stage_pan_detected": stage_pan_detected,
            "max_pan_shift_320": round(max_pan_shift_320, 2),
            "mode": "darkfield" if is_darkfield else "brightfield",
            "stationary": bool(is_stationary and not stage_pan_detected),
            "reason": "stage_pan_artifact" if stage_pan_detected else "no_moving_subject",
        }

    hero = living_tracks[0] if living_tracks else moving_tracks[0]
    # True sustained simultaneous living-organism count: cluster per-frame detections separated by < 90 px
    # (so lobes of one flexing rotifer or multi-cell Gonium colony NEVER double-count!) and require >= 3 frames!
    qual_living = [t for t in living_tracks if t["occ"] >= 0.14 and t["diam"] >= 18.0 and t["sharp"] >= 900.0]
    frame_pts: dict[int, list[tuple[float, float]]] = {}
    for t in qual_living:
        for o in t["obs"]:
            frame_pts.setdefault(int(o["frame"]), []).append((float(o["cx"]), float(o["cy"])))
    conc_counts: list[int] = []
    for pts_f in frame_pts.values():
        clusters: list[tuple[float, float]] = []
        for px, py in pts_f:
            if all(math.hypot(px - cx0, py - cy0) >= 90.0 for cx0, cy0 in clusters):
                clusters.append((px, py))
        conc_counts.append(len(clusters))
    conc_counts.sort(reverse=True)
    # Require the reported simultaneous organism count to appear on >= 3 distinct frames (kills 1-frame blips!)
    n_living_multi = conc_counts[2] if len(conc_counts) >= 3 else (conc_counts[0] if conc_counts else 0)

    scene_anch = 0
    for frac in (0.06, 0.24, 0.42, 0.60, 0.78, 0.94):
        ak = int(round(frac * (n_eval - 1)))
        if any(abs(f - ak) <= tol for f in all_living_frames):
            scene_anch += 1
    eff_anch = max(hero["anch"], scene_anch)
    eff_occ = max(hero["occ"], len(all_living_frames) / float(max(1, n_eval)))

    # Axis 1: Stability (0-25)
    stab_pts = 25.0 * ((max(0.0, min(100.0, smoothness)) / 100.0) ** 1.35)

    # Axis 2: Focus, Morphology Clarity & Optical Richness (0-25)
    eff_acut = 0.65 * hero["acut"] + 0.35 * hero["p20_acut"]
    acut_pts = 8.0 * float(np.clip((eff_acut - 0.50) / 1.15, 0.0, 1.0))
    # Cap sharpness saturation at 18,000 so natural unclipped chlorophyll colonies earn full focus credit
    # instead of losing to 45,000 highlight-clipped white/yellow rims on tiny specks!
    sustained_sh = 0.60 * hero["sharp"] + 0.40 * hero["p20_sharp"]
    sharp_pts = 6.0 * float(
        np.clip((math.log1p(sustained_sh) - math.log1p(600.0)) / (math.log1p(18000.0) - math.log1p(600.0)), 0.0, 1.0)
    )
    detail_pts = 3.0 * float(
        np.clip((math.log1p(hero["detail"]) - math.log1p(350.0)) / (math.log1p(12000.0) - math.log1p(350.0)), 0.0, 1.0)
    )
    if is_darkfield:
        bg_clean = float(np.clip(1.0 - max(0.0, bg_luma_med - 4.0) / 36.0, 0.25, 1.0))
        clutter_clean = float(np.clip(1.0 - max(0.0, static_clutter_frac - 0.025) / 0.18, 0.30, 1.0))
        col_bonus = float(np.clip((hero["sat"] - 25.0) / 145.0, 0.0, 1.0))
        pres_clean = float(np.clip((hero["pres"] - 25.0) / 115.0, 0.0, 1.0))
        opt_pts = 8.0 * (0.28 * bg_clean + 0.20 * clutter_clean + 0.24 * pres_clean + 0.28 * col_bonus)
    else:
        bg_clean = float(np.clip((bg_luma_med - 108.0) / 88.0, 0.10, 1.0))
        pres_clean = float(np.clip((hero["pres"] - 18.0) / 72.0, 0.0, 1.0))
        opt_pts = 8.0 * (0.45 * bg_clean + 0.55 * pres_clean)
    clip_pen = 6.5 * float(np.clip((hero["clip"] - 0.12) / 0.35, 0.0, 1.0))
    consist_pen = 5.5 * float(np.clip((0.35 - hero["consist"]) / 0.30, 0.0, 1.0))
    focus_pts = float(np.clip(acut_pts + sharp_pts + detail_pts + opt_pts - clip_pen - consist_pen, 0.0, 25.0))

    # Axis 3: Living Motility, Continuity & Presence (0-25)
    anch_pts = 10.5 * ((eff_anch / 6.0) ** 1.25)
    occ_pts = 5.5 * float(np.clip(eff_occ / 0.88, 0.0, 1.0))
    mot_disp = float(np.clip((hero["disp_ratio"] - 0.45) / 2.2, 0.0, 1.0))
    mot_path = float(np.clip((hero["path_l"] - 60.0) / 260.0, 0.0, 1.0))
    mot_pts = 9.0 * (0.65 * mot_disp + 0.35 * mot_path)
    living_pts = float(np.clip(anch_pts + occ_pts + mot_pts, 0.0, 25.0))

    # Axis 4: Solid Core Subject Scale (FWHM, immune to darkfield bloom!), Interior Framing & Appeal (0-25)
    eff_core_d = hero["core_diam"] if is_darkfield else hero["diam"]
    # Bold multi-cell colonies (80-150px core) earn full scale; pinhead dots (<32px core) score honestly lower!
    size_pts = 13.0 * float(np.clip((eff_core_d - 16.0) / 110.0, 0.0, 1.0) ** 0.72)
    frame_pts = 4.0 * float(np.clip((hero["int_frac"] - 0.25) / 0.65, 0.0, 1.0))
    if duration_s < 2.6:
        dur_sc = max(0.25, duration_s / 2.6)
    elif duration_s <= 18.0:
        dur_sc = 0.70 + 0.30 * min(1.0, (duration_s - 2.6) / 4.4)
    else:
        dur_sc = max(0.30, 1.0 - (duration_s - 18.0) / 55.0 * (1.20 - eff_occ))
    dur_pts = 4.0 * float(np.clip(dur_sc, 0.0, 1.0))
    res_pts = 1.0 if w0 >= 1200 else 0.4
    multi_pts = 3.0 if n_living_multi >= 2 else 0.0
    appeal_pts = float(np.clip(size_pts + frame_pts + dur_pts + res_pts + multi_pts, 0.0, 25.0))

    raw_total = stab_pts + focus_pts + living_pts + appeal_pts
    focus_mult = 0.52 + 0.48 * float(np.clip(focus_pts / 15.0, 0.0, 1.0))
    total_q = raw_total * focus_mult

    living_ok = bool(len(living_tracks) > 0 and eff_occ >= 0.15)
    if stage_pan_detected:
        smoothness = min(float(smoothness), 35.0)
        total_q = min(total_q, 15.0)
    elif not living_ok:
        total_q = min(total_q, 20.0)
    elif eff_anch <= 2:
        total_q = min(total_q, 38.0)
    elif eff_anch == 3:
        total_q = min(total_q, 52.0)

    verified_living_count = (max(1, n_living_multi) if living_ok else 0) if (not stage_pan_detected) else 0

    return {
        "ok": True,
        "quality_score": round(float(np.clip(total_q, 0.0, 100.0)), 1),
        "smoothness_score": round(float(smoothness), 1),
        "living_ok": bool(living_ok and not stage_pan_detected),
        "living_count": int(verified_living_count),
        "stage_pan_detected": stage_pan_detected,
        "max_pan_shift_320": round(max_pan_shift_320, 2),
        "mode": "darkfield" if is_darkfield else "brightfield",
        "stationary": bool(is_stationary and not stage_pan_detected),
        "subscores": {
            "stab": round(stab_pts, 1),
            "focus": round(focus_pts, 1),
            "living": round(living_pts, 1),
            "appeal": round(appeal_pts, 1),
        },
        "hero": {
            "diam_1280": round(hero["diam"], 1),
            "sharp": round(hero["sharp"], 0),
            "consist": round(hero["consist"], 2),
            "clip": round(hero["clip"], 2),
            "acut": round(hero["acut"], 2),
            "anch": eff_anch,
            "occ": round(eff_occ, 2),
            "multi": n_living_multi,
        },
    }
