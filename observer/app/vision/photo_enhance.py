"""Publication-Grade Microscope Photo Scoring, Multi-Frame Super-Resolution & Look Rendering.

Provides:
  1. `score_biological_frame`: foreground-aware optical sharpness scorer with background noise-floor
     gating, specular saturation-clipping guard, diffuser rejection, and automatic biological
     subject ROI detection (works on both darkfield and brightfield microscopy).
  2. `detect_primary_subject_bbox`: colony-aware biological subject detector (optionally using a
     video temporal-median reference to suppress 100% of static sensor dust & vignetting).
  3. `super_resolve_burst`: sub-pixel ECC/phaseCorrelate multi-frame shift-and-add super-resolution
     onto a 2x-3x high-resolution grid with motion-gated Tukey/Huber fusion (zero ghost trails on
     independently moving companions!), constrained Iterative Back-Projection (IBP) PSF restoration,
     YCrCb chroma denoising, and velvety obsidian-darkfield / pure alabaster-brightfield cleanup.
  4. `compose_gallery_still`: intentional 16:9 composition framing at uniform >=1920x1080 respecting
     optical magnification ceilings so specimens fill a balanced visual fraction without soft
     over-magnification.
  5. `upscale_clean_photo`: clean edge-preserving upscaler for live Z-dive stills or pinned ROIs.
  6. `render_photo_look`: darkfield-native-safe optical look renderer (`darkfield`, `raw`, `dic`,
     `rheinberg`, `brightfield`) that never double-darkfields or explodes noise on already-rendered
     obsidian darkfield stills.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def is_already_darkfield(bgr: np.ndarray) -> bool:
    """Detect whether an image is already rendered in obsidian darkfield (black water floor)."""
    if bgr is None or bgr.size == 0:
        return False
    small = bgr[::4, ::4] if min(bgr.shape[:2]) >= 64 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    p15 = float(np.percentile(gray, 15))
    return med < 18.0 and p15 < 7.0


def _compute_local_vollath_f4(gray_f: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> float:
    """Noise-immune Vollath F4 autocorrelation on a native-resolution ROI (glare-masked)."""
    h, w = gray_f.shape[:2]
    if h < 8 or w < 8:
        return 0.0
    work = gray_f.copy()
    if valid_mask is not None and np.any(valid_mask):
        med = float(np.median(work[valid_mask]))
        bad = ~valid_mask
        if np.any(bad):
            work[bad] = med
    f4_x = float(np.mean(work[:, :-2] * (work[:, 1:-1] - work[:, 2:])))
    f4_y = float(np.mean(work[:-2, :] * (work[1:-1, :] - work[2:, :])))
    return max(0.0, 0.5 * (f4_x + f4_y))


def detect_primary_subject_bbox(
    bgr: np.ndarray,
    bg_ref: Optional[np.ndarray] = None,
    prefer_center: Optional[tuple[float, float]] = None,
    min_area_px: int = 120,
) -> Optional[tuple[int, int, int, int]]:
    """Detect the primary biological specimen (or multi-cell colony) bounding box `(x, y, w, h)`.

    When `bg_ref` (temporal median of a video) is provided, static slide/sensor dust and uneven
    vignetting are cleanly subtracted so only true living organisms are selected.
    """
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med = float(np.median(gray))
    is_df = med < 72.0

    if bg_ref is not None and bg_ref.shape[:2] == bgr.shape[:2]:
        bg_gray = cv2.cvtColor(bg_ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if is_df:
            # Darkfield: foreground is brighter than background median (also keep static vivid colonies
            # that barely moved by taking max of temporal diff and spatial excess above obsidian floor)
            b_c, g_c, r_c = cv2.split(bgr.astype(np.float32))
            lum = 0.25 * r_c + 0.55 * g_c + 0.20 * b_c
            fg_spatial = np.maximum(0.0, lum - med)
            fg_temp = np.maximum(0.0, gray - bg_gray)
            # Use spatial if colony barely moved; boost moving regions
            fg = np.maximum(fg_spatial * 0.85, fg_temp * 1.15)
        else:
            # Brightfield: temporal diff cleanly eliminates 100% of stationary sensor dust specks!
            fg = np.abs(gray - bg_gray)
    else:
        if is_df:
            b_c, g_c, r_c = cv2.split(bgr.astype(np.float32))
            lum = 0.25 * r_c + 0.55 * g_c + 0.20 * b_c
            fg = np.maximum(0.0, lum - med)
        else:
            bg_sm = cv2.GaussianBlur(gray, (51, 51), 0)
            fg = np.abs(gray - bg_sm)

    mad = float(np.median(np.abs(fg - float(np.median(fg))))) * 1.4826
    thr = max(16.0 if is_df else 11.0, mad * (4.6 if is_df else 5.2))
    bw = (fg > thr).astype(np.uint8) * 255

    # Ignore 2% outermost sensor border artifacts
    my, mx = max(2, int(h * 0.02)), max(2, int(w * 0.02))
    bw[:my, :] = 0
    bw[-my:, :] = 0
    bw[:, :mx] = 0
    bw[:, -mx:] = 0

    # Clean tiny 1-2px noise, then close gaps inside multi-cell colonies (e.g. Gonium 16-cell plate)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    close_k = max(9, int(round(min(h, w) * 0.024)) | 1)
    bw_cl = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))

    n_lab, labels, stats, centroids = cv2.connectedComponentsWithStats(bw_cl, connectivity=8)
    if n_lab <= 1:
        return None

    g_sm = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_sm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    max_ch = np.max(bgr, axis=2)

    candidates: list[tuple[float, tuple[int, int, int, int], float, float]] = []
    for k in range(1, n_lab):
        x, y, cw, ch, area = (int(stats[k, i]) for i in range(5))
        if area < min_area_px or cw < 12 or ch < 12:
            continue
        if cw > w * 0.72 or ch > h * 0.72:
            continue
        roi_m = labels[y : y + ch, x : x + cw] == k
        roi_grad = gmag[y : y + ch, x : x + cw][roi_m]
        roi_fg = fg[y : y + ch, x : x + cw][roi_m]
        roi_max = max_ch[y : y + ch, x : x + cw][roi_m]
        if roi_grad.size < 36:
            continue

        # Saturation clipping penalty: reject blown-out specular glare bubbles/hot spots
        sat_frac = float(np.mean(roi_max >= 248))
        sat_pen = float(np.exp(-3.5 * max(0.0, sat_frac - 0.05)))

        # Edge-clipping penalty: prefer fully-visible organisms cleanly away from frame border
        margin = min(x, y, w - (x + cw), h - (y + ch))
        edge_pen = 1.0 if margin >= 24 else (0.45 if margin >= 8 else 0.12)

        sharp = float(np.percentile(roi_grad, 85))
        contrast = float(np.percentile(roi_fg, 85))
        area_w = float(np.sqrt(min(float(area), 75000.0)))

        # Temporal mobility weight when bg_ref is supplied: static debris lumps barely differ from
        # the video temporal median, whereas living moving/tumbling organisms show strong mobility!
        mob_w = 1.0
        if bg_ref is not None and bg_ref.shape[:2] == bgr.shape[:2]:
            bg_g_roi = cv2.cvtColor(bg_ref[y : y + ch, x : x + cw], cv2.COLOR_BGR2GRAY).astype(np.float32)
            cur_g_roi = gray[y : y + ch, x : x + cw]
            temp_diff = float(np.percentile(np.abs(cur_g_roi - bg_g_roi)[roi_m], 80))
            sig_base = max(18.0, float(np.percentile(roi_fg, 80)))
            mob_ratio = temp_diff / sig_base
            if is_df:
                # Reject completely frozen static debris lumps (mob_ratio < 0.14) strongly
                mob_w = 0.12 if mob_ratio < 0.14 else float(np.clip(0.45 + 0.75 * mob_ratio, 0.45, 1.35))
            else:
                mob_w = 0.08 if mob_ratio < 0.25 else 1.15

        cx, cy = float(centroids[k][0]), float(centroids[k][1])
        if prefer_center is not None:
            dist = float(np.hypot((cx - prefer_center[0]) / max(1.0, w * 0.35), (cy - prefer_center[1]) / max(1.0, h * 0.35)))
            loc_w = float(np.exp(-0.65 * dist * dist))
        else:
            dist_c = float(np.hypot((cx - w * 0.5) / max(1.0, w * 0.5), (cy - h * 0.5) / max(1.0, h * 0.5)))
            loc_w = max(0.55, 1.0 - 0.28 * dist_c)

        # Biological color weight in darkfield: vivid emerald chlorophyll / golden amber microbes
        # beat dull reddish-brown inorganic detritus clumps
        chroma_w = 1.0
        if is_df:
            roi_bgr = bgr[y : y + ch, x : x + cw][roi_m].astype(np.float32)
            g_excess = float(np.mean(np.maximum(0.0, roi_bgr[:, 1] - 0.5 * (roi_bgr[:, 0] + roi_bgr[:, 2]))))
            r_only = float(np.mean(np.maximum(0.0, roi_bgr[:, 2] - roi_bgr[:, 1] - 12.0)))
            chroma_w = (1.0 + min(0.65, g_excess / 34.0)) * float(np.clip(1.0 - r_only / 65.0, 0.45, 1.0))

        sc = sharp * area_w * min(2.0, contrast / 35.0) * sat_pen * edge_pen * loc_w * chroma_w * mob_w
        candidates.append((sc, (x, y, cw, ch), cx, cy))

    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda item: item[0])
    top_sc, (bx, by, bw_box, bh_box), tcx, tcy = candidates[0]

    # Merge immediate close companion parts belonging to the same colony/tandem pair
    # (within 0.75 * max_dim of primary box and >= 18% of top score)
    x0, y0, x1, y1 = bx, by, bx + bw_box, by + bh_box
    merge_rad = max(36.0, max(bw_box, bh_box) * 0.80)
    for sc, (cx0, cy0, ccw, cch), ccx, ccy in candidates[1:6]:
        if sc < top_sc * 0.18:
            continue
        dist = float(np.hypot(ccx - tcx, ccy - tcy))
        if dist <= merge_rad:
            nx0, ny0 = min(x0, cx0), min(y0, cy0)
            nx1, ny1 = max(x1, cx0 + ccw), max(y1, cy0 + cch)
            if (nx1 - nx0) <= w * 0.65 and (ny1 - ny0) <= h * 0.65:
                x0, y0, x1, y1 = nx0, ny0, nx1, ny1

    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def score_biological_frame(
    bgr: np.ndarray,
    objective: str = "10x",
    roi_norm: Optional[tuple[float, float, float, float]] = None,
    bg_ref: Optional[np.ndarray] = None,
) -> dict:
    """Compute foreground biological sharpness, glare guard, noise floor & auto-subject ROI.

    Designed for both live Z-Dive Lucky-Focus peak picking and video encounter peak scanning:
      - Scores high-resolution foreground structure (<= 960px long edge, NEVER 320x180!).
      - Estimates background noise sigma via MAD and subtracts noise floor from gradient/Laplacian
        energy so darkfield high-ISO shot noise never beats true optical focus.
      - Explicitly penalizes specular saturation clipping (>= 246) and uniform diffuser grain.
      - Auto-detects the biological subject region when `roi_norm` is None.
    """
    if bgr is None or bgr.size == 0:
        return {
            "combined_score": 0.0,
            "vollath_f4": 0.0,
            "focus_score": 0.0,
            "fg_sharpness": 0.0,
            "fg_sat_frac": 0.0,
            "fg_area_frac": 0.0,
            "noise_sigma": 0.0,
            "subject_bbox": None,
            "is_darkfield": False,
        }

    ih, iw = bgr.shape[:2]
    subject_bbox: Optional[tuple[int, int, int, int]] = None

    if roi_norm is not None and len(roi_norm) == 4:
        x0 = max(0, min(iw - 24, int(round(float(roi_norm[0]) * iw))))
        y0 = max(0, min(ih - 24, int(round(float(roi_norm[1]) * ih))))
        x1 = max(x0 + 24, min(iw, int(round(float(roi_norm[2]) * iw))))
        y1 = max(y0 + 24, min(ih, int(round(float(roi_norm[3]) * ih))))
        crop = bgr[y0:y1, x0:x1]
        subject_bbox = (x0, y0, x1 - x0, y1 - y0)
    else:
        subject_bbox = detect_primary_subject_bbox(bgr, bg_ref=bg_ref)
        if subject_bbox is not None:
            bx, by, bw, bh = subject_bbox
            pad = max(24, int(round(max(bw, bh) * 0.35)))
            x0 = max(0, bx - pad)
            y0 = max(0, by - pad)
            x1 = min(iw, bx + bw + pad)
            y1 = min(ih, by + bh + pad)
            crop = bgr[y0:y1, x0:x1]
        else:
            # Fallback to inner 80% safe ROI when no salient organism exceeds threshold
            mx, my = int(iw * 0.10), int(ih * 0.10)
            crop = bgr[my : ih - my, mx : iw - mx] if (iw > 40 and ih > 40) else bgr

    ch, cw = crop.shape[:2]
    # Keep high optical resolution (only downscale if > 960px wide)
    if max(cw, ch) > 960:
        sc_w = 960.0 / max(cw, ch)
        work = cv2.resize(crop, (max(16, int(round(cw * sc_w))), max(16, int(round(ch * sc_w)))), interpolation=cv2.INTER_AREA)
    else:
        work = crop

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med = float(np.median(gray))
    is_df = med < 72.0

    # Estimate per-pixel background noise sigma via robust MAD of high-pass residual on quiet water
    hp = gray - cv2.GaussianBlur(gray, (3, 3), 0)
    quiet_ref = gray < (med + 22.0) if is_df else (np.abs(gray - med) < 22.0)
    if int(np.count_nonzero(quiet_ref)) >= 64:
        hp_q = hp[quiet_ref]
    else:
        hp_q = hp.ravel()
    noise_sigma = float(np.median(np.abs(hp_q - float(np.median(hp_q))))) * 1.4826 * 1.35

    # Identify clipped specular glare / hot pixels so saturated blowouts never hijack focus!
    max_ch = np.max(work, axis=2)
    sat_raw = (max_ch >= 246) | (gray >= 244.0)
    sat_mask = cv2.dilate(sat_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    # Foreground biological signal mask
    if is_df:
        fg_dev = np.maximum(0.0, gray - med)
    else:
        bg_sm = cv2.GaussianBlur(gray, (31, 31), 0)
        fg_dev = np.abs(gray - bg_sm)
    fg_thr = max(12.0 if is_df else 9.0, noise_sigma * 3.8)
    fg_mask = fg_dev > fg_thr

    fg_count = int(np.count_nonzero(fg_mask))
    total_px = max(1, gray.size)
    fg_area_frac = float(fg_count) / float(total_px)

    # Measure specular clipping strictly within foreground
    if fg_count >= 16:
        fg_sat_frac = float(np.mean(sat_raw[fg_mask]))
    else:
        fg_sat_frac = float(np.mean(sat_raw))

    # Lightly denoised luma suppresses 1px white CMOS sensor noise while preserving real edges
    g_den = cv2.GaussianBlur(gray, (3, 3), 0.65)
    gx = cv2.Sobel(g_den, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_den, cv2.CV_32F, 0, 1, ksize=3)
    grad2 = gx * gx + gy * gy
    lap = cv2.Laplacian(g_den, cv2.CV_32F, ksize=3)
    lap2 = lap * lap

    # Subtract background noise floor from gradient/Laplacian energy
    noise_g2 = (noise_sigma * 3.2) ** 2
    noise_l2 = (noise_sigma * 4.0) ** 2
    grad2_clean = np.maximum(0.0, grad2 - noise_g2)
    lap2_clean = np.maximum(0.0, lap2 - noise_l2)

    # Reject uniform frosted-glass / pure-noise frames where 5x5 blur kills >78% of all gradient energy
    g_macro = cv2.GaussianBlur(gray, (5, 5), 0)
    mx_g = cv2.Sobel(g_macro, cv2.CV_32F, 1, 0, ksize=3)
    my_g = cv2.Sobel(g_macro, cv2.CV_32F, 0, 1, ksize=3)
    macro_ratio = float(np.mean(mx_g * mx_g + my_g * my_g)) / max(1.0, float(np.mean(grad2)))
    is_uniform_noise = (fg_area_frac > 0.65 and macro_ratio < 0.24) or (noise_sigma > 14.0 and fg_count < 64)

    # Valid non-glare foreground mask (also include a 3px dilated border around foreground to capture crisp rims)
    fg_eval = (cv2.dilate(fg_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~sat_mask)
    if int(np.count_nonzero(fg_eval)) < 24:
        fg_eval = ~sat_mask

    eval_g2 = grad2_clean[fg_eval]
    eval_l2 = lap2_clean[fg_eval]
    if eval_g2.size == 0 or is_uniform_noise:
        return {
            "combined_score": 0.0,
            "vollath_f4": 0.0,
            "focus_score": 0.0,
            "fg_sharpness": 0.0,
            "fg_sat_frac": round(fg_sat_frac, 4),
            "fg_area_frac": round(fg_area_frac, 4),
            "noise_sigma": round(noise_sigma, 2),
            "subject_bbox": subject_bbox,
            "is_darkfield": is_df,
        }

    # Combine top-quartile non-glare foreground Tenengrad + Laplacian detail energy
    tenengrad_fg = float(np.percentile(eval_g2, 88))
    lap_fg = float(np.percentile(eval_l2, 88))
    fg_sharpness = float(np.sqrt(tenengrad_fg) * 0.72 + np.sqrt(lap_fg) * 0.28)

    # Native-resolution glare-masked Vollath F4 on the subject crop
    vf4_raw = _compute_local_vollath_f4(g_den, valid_mask=(~sat_mask))
    # Normalize Vollath F4 into a well-scaled 0..25 biological range
    vf4 = float(vf4_raw / 12.0)

    # Foreground presence factor (keeps tiny 4px specks from beating a crisp full organism,
    # while still scoring lone 40px microbes generously and rewarding lush colonies!)
    presence_w = float(np.clip(np.sqrt(max(fg_count, 1) / 380.0), 0.22, 2.65))
    if subject_bbox is None and roi_norm is None:
        presence_w *= 0.45

    # Saturation-clipping penalty: sharply downweights blown-out glare/bubbles
    sat_pen = float(np.exp(-4.2 * max(0.0, fg_sat_frac - 0.04)))
    # Overall frame saturation guard (e.g. bright condenser flare wiping out >8% of crop)
    crop_sat = float(np.mean(sat_raw))
    sat_pen *= float(np.exp(-6.0 * max(0.0, crop_sat - 0.06)))

    # Edge-clipping guard if auto-detected subject is cut off against image border
    edge_pen = 1.0
    if subject_bbox is not None and roi_norm is None:
        bx, by, bw_b, bh_b = subject_bbox
        margin = min(bx, by, iw - (bx + bw_b), ih - (by + bh_b))
        if margin < 6:
            edge_pen = 0.55
        elif margin < 16:
            edge_pen = 0.82

    # Temporal mobility guard when a video temporal-median bg_ref is supplied:
    # completely frozen static slide debris/clumps get strongly suppressed vs living organisms!
    mob_pen = 1.0
    if bg_ref is not None and bg_ref.shape[:2] == bgr.shape[:2] and subject_bbox is not None:
        bx, by, bw_b, bh_b = subject_bbox
        s_cur = cv2.cvtColor(bgr[by : by + bh_b, bx : bx + bw_b], cv2.COLOR_BGR2GRAY).astype(np.float32)
        s_bg = cv2.cvtColor(bg_ref[by : by + bh_b, bx : bx + bw_b], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if s_cur.size >= 32:
            td = float(np.percentile(np.abs(s_cur - s_bg), 85))
            base_sig = max(18.0, float(np.percentile(np.abs(s_cur - float(np.median(gray))), 85)))
            m_rat = td / base_sig
            if m_rat < 0.16:
                mob_pen = 0.08
            elif m_rat < 0.32:
                mob_pen = 0.45 + 1.7 * (m_rat - 0.16)

    # Objective scale factor (40x has naturally slightly softer PSF gradient than 4x/10x)
    obj_gain = 1.15 if str(objective).lower() in ("40x", "100x") else 1.0

    focus_score = float(tenengrad_fg * 0.085 + lap_fg * 0.035) * presence_w * sat_pen * edge_pen * mob_pen * obj_gain
    combined = float(focus_score * (1.0 + 0.65 * min(12.0, vf4)))

    return {
        "combined_score": combined,
        "vollath_f4": vf4,
        "focus_score": focus_score,
        "fg_sharpness": fg_sharpness,
        "fg_sat_frac": round(fg_sat_frac, 4),
        "fg_area_frac": round(fg_area_frac, 4),
        "noise_sigma": round(noise_sigma, 2),
        "subject_bbox": subject_bbox,
        "is_darkfield": is_df,
    }


def _flatfield_brightfield(bgr: np.ndarray, bg_ref: np.ndarray, target_l: float = 224.0) -> np.ndarray:
    """Exact temporal-median flat-field correction for brightfield frames (erases dust & vignetting)."""
    f = bgr.astype(np.float32)
    b = np.maximum(bg_ref.astype(np.float32), 28.0)
    # Channel-wise division neutralizes both vignetting AND any color cast in one pass
    out = f * (target_l / b)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _register_patch_ecc(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    max_shift_px: float = 26.0,
    allow_rotation: bool = True,
    init_shift: tuple[float, float] = (0.0, 0.0),
) -> tuple[Optional[np.ndarray], float, float]:
    """Sub-pixel register `mov_gray` -> `ref_gray` via optional init_shift + phaseCorrelate + ECC.

    Returns `(warp_2x3, ncc_score, shift_mag_px)` where `warp_2x3` maps coordinates from `ref` -> `mov`
    (ready for `cv2.warpAffine(..., flags=INTER_LANCZOS4 | WARP_INVERSE_MAP)`).
    """
    h, w = ref_gray.shape[:2]
    if h < 20 or w < 20:
        return None, 0.0, 0.0

    ix, iy = float(init_shift[0]), float(init_shift[1])
    # Pre-shift mov_gray by integer init_shift so phaseCorrelate/ECC only see a small residual!
    if abs(ix) >= 0.5 or abs(iy) >= 0.5:
        M_init = np.array([[1.0, 0.0, ix], [0.0, 1.0, iy]], dtype=np.float32)
        mov_pre = cv2.warpAffine(mov_gray, M_init, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
    else:
        mov_pre = mov_gray
        ix, iy = 0.0, 0.0

    r_hp = ref_gray - cv2.GaussianBlur(ref_gray, (15, 15), 0)
    m_hp = mov_pre - cv2.GaussianBlur(mov_pre, (15, 15), 0)
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx_c, dy_c), _resp = cv2.phaseCorrelate(m_hp * hann, r_hp * hann)

    best_dx, best_dy, best_ncc = ix, iy, -1.0
    for rdx, rdy in ((0.0, 0.0), (dx_c, dy_c), (-dx_c, -dy_c)):
        sx, sy = ix + float(rdx), iy + float(rdy)
        if np.hypot(sx, sy) > max_shift_px:
            continue
        M_try = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float32)
        warped = cv2.warpAffine(mov_gray, M_try, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
        my, mx = max(2, h // 8), max(2, w // 8)
        a = ref_gray[my : h - my, mx : w - mx]
        b = warped[my : h - my, mx : w - mx]
        a0 = a - float(np.mean(a))
        b0 = b - float(np.mean(b))
        den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))) + 1e-6
        ncc = float(np.sum(a0 * b0)) / den
        if ncc > best_ncc:
            best_ncc = ncc
            best_dx, best_dy = sx, sy

    warp = np.array([[1.0, 0.0, best_dx], [0.0, 1.0, best_dy]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)

    motion_modes = [cv2.MOTION_EUCLIDEAN, cv2.MOTION_TRANSLATION] if allow_rotation else [cv2.MOTION_TRANSLATION]
    final_warp = warp.copy()
    final_ncc = best_ncc
    for mode in motion_modes:
        w_try = warp.copy()
        try:
            cc, w_out = cv2.findTransformECC(
                ref_gray,
                mov_gray,
                w_try,
                mode,
                criteria,
                None,
                5,
            )
            ang_deg = float(np.degrees(np.arctan2(w_out[1, 0], w_out[0, 0])))
            sh_mag = float(np.hypot(w_out[0, 2], w_out[1, 2]))
            if abs(ang_deg) <= 8.0 and sh_mag <= max_shift_px and float(cc) > final_ncc:
                final_warp = w_out
                final_ncc = float(cc)
                break
        except cv2.error:
            continue

    shift_mag = float(np.hypot(final_warp[0, 2], final_warp[1, 2]))
    return final_warp, final_ncc, shift_mag


def _constrain_ibp_sharpen(
    hr_bgr: np.ndarray,
    ref_lr_bgr: np.ndarray,
    scale: float,
    iterations: int = 3,
    step: float = 0.28,
    clamp_err: float = 11.0,
) -> np.ndarray:
    """Gentle PSF-aware Iterative Back-Projection (IBP) restoration without ringing halos."""
    lh, lw = ref_lr_bgr.shape[:2]
    hh, hw = hr_bgr.shape[:2]
    cur = hr_bgr.astype(np.float32)
    obs = ref_lr_bgr.astype(np.float32)
    psf_sigma = max(0.55, 0.42 * float(scale))

    for _ in range(iterations):
        # Forward optical + sensor integration model: PSF blur -> area downsample to LR grid
        sim_blur = cv2.GaussianBlur(cur, (0, 0), psf_sigma)
        sim_lr = cv2.resize(sim_blur, (lw, lh), interpolation=cv2.INTER_AREA)
        err_lr = np.clip(obs - sim_lr, -clamp_err, clamp_err)
        err_hr = cv2.resize(err_lr, (hw, hh), interpolation=cv2.INTER_CUBIC)
        err_hr = cv2.GaussianBlur(err_hr, (0, 0), psf_sigma * 0.75)
        cur = np.clip(cur + step * err_hr, 0.0, 255.0)
    return cur.astype(np.uint8)


def _polish_microscope_still(
    bgr: np.ndarray,
    is_darkfield: bool,
    chroma_blur_k: int = 5,
    unsharp_amt: float = 0.16,
) -> np.ndarray:
    """Clean YCrCb chroma denoise + natural floor polish + subtle ringing-free micro-contrast."""
    # 1) Chroma-only denoising in YCrCb erases CMOS shadow color snow & VP8 4:2:0 color blocks
    #    while keeping 100% of full-resolution Y luminance crisp!
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[:, :, 0].astype(np.float32)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    ck = chroma_blur_k if (chroma_blur_k % 2 == 1) else (chroma_blur_k + 1)
    cr_sm = cv2.GaussianBlur(cr, (ck, ck), 0).astype(np.float32)
    cb_sm = cv2.GaussianBlur(cb, (ck, ck), 0).astype(np.float32)

    if is_darkfield:
        # Smooth obsidian darkfield floor: gently roll sub-noise dark haze toward velvety obsidian
        # without hard clipping soft translucent cilia or organism rims!
        bg_p25 = float(np.percentile(y_ch, 25))
        bg_med = float(np.median(y_ch))
        floor_cut = min(14.0, max(1.5, bg_p25 + 1.5))
        if bg_med < 24.0:
            # Soft smoothstep rolloff from 0..floor_cut*2.2 (zero hard contour cliff!)
            t = np.clip((y_ch - floor_cut * 0.45) / max(4.0, floor_cut * 2.0), 0.0, 1.0)
            smooth_gate = t * t * (3.0 - 2.0 * t)
            # Preserve subtle 0..2 velvet floor while removing dim mottled gray/green fog patches
            y_clean = y_ch * (0.15 + 0.85 * smooth_gate)
            # Also desaturate near-black shadows so no magenta/green blotches linger in void
            cr_sm = 128.0 + (cr_sm - 128.0) * (0.20 + 0.80 * smooth_gate)
            cb_sm = 128.0 + (cb_sm - 128.0) * (0.20 + 0.80 * smooth_gate)
        else:
            y_clean = y_ch

        # Highlight soft-shoulder protection (keeps specular tips crisp <= 244, never harsh clipped!)
        y_norm = y_clean / 255.0
        y_filmic = np.where(y_norm > 0.82, 0.82 + 0.14 * np.tanh((y_norm - 0.82) / 0.18), y_norm) * 255.0
        y_clean = y_filmic

        # Gentle lateral chromatic-fringe rolloff on ultra-bright specular rims & outer red/blue halos
        # (suppresses objective purple/red fringe on bright white-green edges while keeping crimson stigma intact!)
        gx_y = cv2.Sobel(y_clean, cv2.CV_32F, 1, 0, ksize=3)
        gy_y = cv2.Sobel(y_clean, cv2.CV_32F, 0, 1, ksize=3)
        edge_hi = np.clip((cv2.magnitude(gx_y, gy_y) - 35.0) / 80.0, 0.0, 1.0)
        hi_rim = np.clip((y_clean - 165.0) / 65.0, 0.0, 1.0) * 0.45 + edge_hi * np.clip((y_clean - 95.0) / 90.0, 0.0, 1.0) * 0.25
        hi_rim = np.clip(hi_rim, 0.0, 0.55)
        # Only pull back spurious high-Cr (red) / high-Cb (blue) rim fringe when green isn't deeply suppressed
        cr_sm = 128.0 + (cr_sm - 128.0) * (1.0 - hi_rim * 0.65)
        cb_sm = 128.0 + (cb_sm - 128.0) * (1.0 - hi_rim * 0.75)
    else:
        # Brightfield: preserve crisp translucent interior, lightly smooth flat bright background
        y_med = float(np.median(y_ch))
        fg_w = np.clip((np.abs(y_ch - y_med) - 5.0) / 14.0, 0.0, 1.0)
        y_bg = cv2.GaussianBlur(y_ch, (5, 5), 0)
        y_clean = y_bg * (1.0 - fg_w) + y_ch * fg_w
        # Gentle contrast stretch on brightfield specimen so vacuoles & membranes pop cleanly
        deficit = np.maximum(0.0, y_med - y_clean)
        y_clean = np.clip(y_med - deficit * 1.18 + np.maximum(0.0, y_clean - y_med) * 0.75, 0.0, 250.0)

    # 2) Subtle ringing-free micro-contrast (clamped high-pass detail strictly on real organism edges!)
    if unsharp_amt > 0.0:
        y_blur = cv2.GaussianBlur(y_clean, (0, 0), 1.05)
        detail = np.clip(y_clean - y_blur, -14.0, 14.0)
        # Gate micro-contrast strictly away from quiet darkfield background so obsidian stays silky smooth!
        if is_darkfield:
            edge_gate = np.clip((y_clean - 20.0) / 24.0, 0.0, 1.0)
        else:
            edge_gate = np.clip((np.abs(y_clean - float(np.median(y_clean))) - 5.0) / 14.0, 0.0, 1.0)
        y_out = np.clip(y_clean + unsharp_amt * detail * edge_gate, 0.0, 255.0)
    else:
        y_out = np.clip(y_clean, 0.0, 255.0)

    ycrcb[:, :, 0] = y_out.astype(np.uint8)
    ycrcb[:, :, 1] = np.clip(cr_sm, 0.0, 255.0).astype(np.uint8)
    ycrcb[:, :, 2] = np.clip(cb_sm, 0.0, 255.0).astype(np.uint8)
    out_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    # 3) Tiny isolated red/hot CMOS pixel killer (darkfield)
    if is_darkfield:
        r_c = out_bgr[:, :, 2]
        r_med = cv2.medianBlur(r_c, 3)
        hot = (cv2.subtract(r_c, r_med) > 28) & (cv2.subtract(r_c, out_bgr[:, :, 1]) > 24)
        if np.any(hot):
            out_bgr[:, :, 2] = np.where(hot, r_med, r_c)

    return out_bgr


def super_resolve_burst(
    frames_bgr: list[np.ndarray],
    peak_idx: int,
    subject_bbox: tuple[int, int, int, int],
    scale: float = 2.5,
    max_neighbors: int = 8,
    roi_pad_mult: float = 1.65,
    is_darkfield: Optional[bool] = None,
    bg_ref: Optional[np.ndarray] = None,
    allow_rotation: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int], dict]:
    """Sub-pixel multi-frame shift-and-add super-resolution & motion-gated denoising.

    Registers the sharpest consecutive frames around `peak_idx` directly onto the moving organism,
    fuses them onto a `scale`x high-resolution grid via Tukey/Huber motion-gated robust weights
    (eliminating VP8 blockiness & shot noise without ghosting independently swimming companions!),
    and applies constrained PSF-aware Iterative Back-Projection (IBP).

    Returns `(sr_roi_bgr, subject_box_in_sr_roi, metrics)`.
    """
    if not frames_bgr:
        raise ValueError("frames_bgr cannot be empty.")
    n_total = len(frames_bgr)
    peak_idx = int(np.clip(peak_idx, 0, n_total - 1))
    ref_full = frames_bgr[peak_idx]
    fh, fw = ref_full.shape[:2]

    if is_darkfield is None:
        is_darkfield = float(np.median(cv2.cvtColor(ref_full, cv2.COLOR_BGR2GRAY))) < 72.0

    bx, by, bw, bh = subject_bbox
    # Build generous 16:9-friendly ROI around subject so framing never runs out of scene
    pad_x = max(72, int(round(max(bw, bh) * roi_pad_mult)))
    pad_y = max(48, int(round(max(bw, bh) * roi_pad_mult * 0.85)))
    rx0 = max(0, bx - pad_x)
    ry0 = max(0, by - pad_y)
    rx1 = min(fw, bx + bw + pad_x)
    ry1 = min(fh, by + bh + pad_y)
    rw, rh = rx1 - rx0, ry1 - ry0

    # Inner tight patch for ECC registration (locks strictly onto the hero organism, NOT background!)
    inner_pad = max(18, int(round(max(bw, bh) * 0.28)))
    ix0 = max(rx0, bx - inner_pad) - rx0
    iy0 = max(ry0, by - inner_pad) - ry0
    ix1 = min(rx1, bx + bw + inner_pad) - rx0
    iy1 = min(ry1, by + bh + inner_pad) - ry0

    def prep_roi(frame: np.ndarray) -> np.ndarray:
        if (not is_darkfield) and bg_ref is not None and bg_ref.shape[:2] == frame.shape[:2]:
            return _flatfield_brightfield(frame[ry0:ry1, rx0:rx1], bg_ref[ry0:ry1, rx0:rx1])
        return frame[ry0:ry1, rx0:rx1]

    ref_roi = prep_roi(ref_full)
    ref_gray_full = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref_inner = ref_gray_full[iy0:iy1, ix0:ix1]

    # Select candidate neighbor indices symmetrically around peak_idx (wider window so we can skip
    # exact CFR duplicate frames and still fuse up to max_neighbors distinct optical frames!)
    half_win = max(4, max_neighbors + 4)
    cand_indices = [
        idx
        for idx in range(max(0, peak_idx - half_win), min(n_total, peak_idx + half_win + 1))
        if idx != peak_idx
    ]
    cand_indices.sort(key=lambda idx: abs(idx - peak_idx))

    hr_w = max(32, int(round(rw * scale)))
    hr_h = max(32, int(round(rh * scale)))
    ref_hr = cv2.resize(ref_roi, (hr_w, hr_h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    # Softly blurred reference for motion-gating residual comparison (ignores VP8/shot noise!)
    ref_hr_sm = cv2.GaussianBlur(cv2.cvtColor(ref_hr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), (7, 7), 0)

    # Accumulate weighted HR shift-and-add fusion
    # Peak frame starts with weight 1.40 (anchor for crisp optical sharpness)
    w_sum = np.full((hr_h, hr_w), 1.40, dtype=np.float32)
    acc_hr = ref_hr * 1.40
    acc_lr = ref_roi.astype(np.float32) * 1.40
    w_lr_sum = np.full((rh, rw), 1.40, dtype=np.float32)

    fused_count = 1
    ncc_list: list[float] = []
    shifts_px: list[tuple[float, float]] = [(0.0, 0.0)]

    gate_tau = 20.0 if is_darkfield else 16.0
    ih_in, iw_in = ref_inner.shape[:2]
    accepted_grays: list[np.ndarray] = [ref_inner]

    for idx in cand_indices:
        if fused_count >= max_neighbors + 1:
            break
        mov_roi = prep_roi(frames_bgr[idx])
        mov_gray_full = cv2.cvtColor(mov_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Skip exact CFR duplicate frames (mean abs diff < 0.45) so every fused frame contributes
        # genuine independent sensor noise cancellation & sub-pixel spatial sampling!
        raw_inner_same = mov_gray_full[iy0 : iy0 + ih_in, ix0 : ix0 + iw_in]
        if raw_inner_same.shape == ref_inner.shape:
            if any(float(np.mean(np.abs(raw_inner_same - prev_g))) < 0.45 for prev_g in accepted_grays):
                continue

        # Coarse template search inside full ROI first so fast-swimming flagellates moving
        # 15-80 px across neighboring frames stay dead-centered before sub-pixel ECC!
        init_dx, init_dy = 0.0, 0.0
        if rh > ih_in + 8 and rw > iw_in + 8:
            try:
                res_tm = cv2.matchTemplate(mov_gray_full, ref_inner, cv2.TM_CCOEFF_NORMED)
                _minv, maxv, _minl, maxl = cv2.minMaxLoc(res_tm)
                if maxv >= 0.56:
                    cand_dx = float(maxl[0] - ix0)
                    cand_dy = float(maxl[1] - iy0)
                    if np.hypot(cand_dx, cand_dy) <= max(90.0, max(bw, bh) * 1.65):
                        init_dx, init_dy = cand_dx, cand_dy
            except cv2.error:
                pass

        mx0 = int(np.clip(round(ix0 + init_dx), 0, max(0, rw - iw_in)))
        my0 = int(np.clip(round(iy0 + init_dy), 0, max(0, rh - ih_in)))
        act_dx = float(mx0 - ix0)
        act_dy = float(my0 - iy0)
        mov_inner = mov_gray_full[my0 : my0 + ih_in, mx0 : mx0 + iw_in]
        if mov_inner.shape != ref_inner.shape:
            continue

        warp_local, ncc, _shift_local = _register_patch_ecc(
            ref_inner,
            mov_inner,
            max_shift_px=min(28.0, max(14.0, max(bw, bh) * 0.35)),
            allow_rotation=allow_rotation,
        )
        # Coherence gate (>= 0.78) accepts genuine moving/gently-turning frames while Tukey biweight
        # rejects any local deformation or independent background motion!
        if warp_local is None or ncc < 0.78:
            continue
        accepted_grays.append(mov_inner)

        # Compose local inner warp with coarse template translation (act_dx, act_dy) -> full-ROI warp!
        # p_mov_full = (A * (p_ref_full - off_ref) + t_local) + off_mov
        #            = A * p_ref_full + (t_local + off_mov - A * off_ref)
        A = warp_local[:, :2]
        t_loc = warp_local[:, 2]
        off_ref = np.array([float(ix0), float(iy0)], dtype=np.float32)
        off_mov = np.array([float(mx0), float(my0)], dtype=np.float32)
        t_roi = t_loc + off_mov - A @ off_ref
        M_roi = np.hstack([A, t_roi.reshape(2, 1)]).astype(np.float32)

        # Single-step warp directly from native LR mov_roi -> HR super-resolved grid!
        M_hr_to_mov = M_roi.copy()
        M_hr_to_mov[:, :2] = M_roi[:, :2] / float(scale)
        warped_hr = cv2.warpAffine(
            mov_roi,
            M_hr_to_mov,
            (hr_w, hr_h),
            flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        ).astype(np.float32)

        warped_lr = cv2.warpAffine(
            mov_roi,
            M_roi,
            (rw, rh),
            flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        ).astype(np.float32)

        # Per-pixel Tukey biweight motion-gating (zero ghosting on independently moving companions!)
        w_gray_sm = cv2.GaussianBlur(
            cv2.cvtColor(np.clip(warped_hr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32),
            (7, 7),
            0,
        )
        diff = np.abs(w_gray_sm - ref_hr_sm)
        u = np.minimum(1.0, diff / gate_tau)
        ncc_w = float(np.clip(((ncc - 0.72) / 0.26) ** 1.5, 0.20, 1.0))
        tukey_w = ((1.0 - u * u) ** 2) * ncc_w

        acc_hr += warped_hr * tukey_w[:, :, None]
        w_sum += tukey_w

        tukey_lr = cv2.resize(tukey_w, (rw, rh), interpolation=cv2.INTER_AREA)
        acc_lr += warped_lr * tukey_lr[:, :, None]
        w_lr_sum += tukey_lr

        fused_count += 1
        ncc_list.append(ncc)
        shifts_px.append((float(act_dx + warp_local[0, 2]), float(act_dy + warp_local[1, 2])))

    fused_hr = np.clip(acc_hr / np.maximum(w_sum[:, :, None], 1e-5), 0.0, 255.0).astype(np.uint8)
    fused_lr = np.clip(acc_lr / np.maximum(w_lr_sum[:, :, None], 1e-5), 0.0, 255.0).astype(np.uint8)

    # Gentle constrained IBP PSF restoration (recovers crisp optical detail with zero ringing!)
    ibp_iters = 3 if fused_count >= 3 else 2
    sr_restored = _constrain_ibp_sharpen(
        fused_hr,
        fused_lr,
        scale=scale,
        iterations=ibp_iters,
        step=0.34 if fused_count >= 3 else 0.22,
        clamp_err=12.0,
    )

    # Final clean chroma denoise + obsidian/alabaster floor polish + micro-contrast bite
    sr_clean = _polish_microscope_still(
        sr_restored,
        is_darkfield=is_darkfield,
        chroma_blur_k=5 if scale >= 2.0 else 3,
        unsharp_amt=0.22,
    )

    # Compute subject box inside SR ROI coordinates
    sb_sr = (
        int(round((bx - rx0) * scale)),
        int(round((by - ry0) * scale)),
        int(round(bw * scale)),
        int(round(bh * scale)),
    )

    # Honest SNR & sharpness gain measurement on BOTH darkfield & brightfield
    single_hr_g = cv2.cvtColor(ref_hr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    fused_hr_g = cv2.cvtColor(sr_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sx, sy, sw_b, sh_b = sb_sr
    sx0, sy0 = max(0, sx), max(0, sy)
    sx1, sy1 = min(hr_w, sx + sw_b), min(hr_h, sy + sh_b)
    bg_mask = np.ones((hr_h, hr_w), dtype=bool)
    pad_m = max(12, int(round(max(sw_b, sh_b) * 0.20)))
    bg_mask[max(0, sy0 - pad_m) : min(hr_h, sy1 + pad_m), max(0, sx0 - pad_m) : min(hr_w, sx1 + pad_m)] = False
    if is_darkfield:
        # Measure background noise floor on quiet dark water (excluding bright companion objects)
        quiet = bg_mask & (single_hr_g < 18.0)
        q_sel = quiet if int(np.count_nonzero(quiet)) >= 64 else bg_mask
        noise_before = float(np.std(single_hr_g[q_sel])) if int(np.count_nonzero(q_sel)) > 32 else 1.0
        noise_after = float(np.std(fused_hr_g[q_sel])) if int(np.count_nonzero(q_sel)) > 32 else 1.0
    else:
        q_sel = bg_mask & (np.abs(single_hr_g - float(np.median(single_hr_g))) <= 16.0)
        if int(np.count_nonzero(q_sel)) < 64:
            q_sel = bg_mask
        noise_before = float(np.std(single_hr_g[q_sel])) if int(np.count_nonzero(q_sel)) > 32 else 1.0
        noise_after = float(np.std(fused_hr_g[q_sel])) if int(np.count_nonzero(q_sel)) > 32 else 1.0

    def _ten(g: np.ndarray) -> float:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.sqrt(np.mean(gx * gx + gy * gy)))
    sharp_before = _ten(single_hr_g[sy0:sy1, sx0:sx1]) if (sx1 > sx0 + 4 and sy1 > sy0 + 4) else _ten(single_hr_g)
    sharp_after = _ten(fused_hr_g[sy0:sy1, sx0:sx1]) if (sx1 > sx0 + 4 and sy1 > sy0 + 4) else _ten(fused_hr_g)

    frac_shifts = [np.hypot(dx - round(dx), dy - round(dy)) for dx, dy in shifts_px[1:]]
    metrics = {
        "frames_fused": fused_count,
        "sr_scale": round(float(scale), 2),
        "mean_ncc": round(float(np.mean(ncc_list)), 4) if ncc_list else 1.0,
        "mean_subpixel_offset": round(float(np.mean(frac_shifts)), 3) if frac_shifts else 0.0,
        "bg_noise_before": round(noise_before, 3),
        "bg_noise_after": round(noise_after, 3),
        "snr_gain_x": round(noise_before / max(0.05, noise_after), 2),
        "subject_sharp_before": round(sharp_before, 2),
        "subject_sharp_after": round(sharp_after, 2),
    }
    return sr_clean, sb_sr, metrics


def compose_gallery_still(
    sr_roi: np.ndarray,
    subject_box_in_roi: tuple[int, int, int, int],
    out_size: tuple[int, int] = (1920, 1080),
    target_height_frac: float = 0.36,
    max_total_upscale: float = 4.8,
    native_scale_already: float = 2.5,
    is_darkfield: bool = True,
) -> np.ndarray:
    """Compose a super-resolved ROI onto a uniform `out_size` (e.g. 1920x1080) publication canvas.

    Centers the biological specimen cleanly inside the 16:10 thumbnail safe zone while strictly
    obeying `max_total_upscale` so small microbes are never stretched past optical sharpness.
    """
    out_w, out_h = int(out_size[0]), int(out_size[1])
    rh, rw = sr_roi.shape[:2]
    sx, sy, sw, sh = subject_box_in_roi
    scx = sx + sw * 0.5
    scy = sy + sh * 0.5

    # Desired crop height in SR-ROI pixels so specimen occupies `target_height_frac` of output height
    # Also ensure wide horizontal organisms never exceed 62% of output width!
    subj_h_eff = max(float(sh), float(sw) * (float(out_h) / float(out_w)) * 0.85)
    desired_crop_h = subj_h_eff / max(0.15, min(0.75, float(target_height_frac)))

    # Enforce optical magnification ceiling: total_zoom = native_scale_already * (out_h / crop_h) <= max_total_upscale
    min_crop_h_optical = (float(out_h) * float(native_scale_already)) / max(1.0, float(max_total_upscale))
    crop_h = max(desired_crop_h, min_crop_h_optical)
    crop_w = crop_h * (float(out_w) / float(out_h))

    # Clamp crop box to available SR ROI (pad smoothly with clean background only if near an edge)
    cw_i = max(32, int(round(crop_w)))
    ch_i = max(32, int(round(crop_h)))

    x0 = int(round(scx - cw_i * 0.5))
    y0 = int(round(scy - ch_i * 0.5))
    x1 = x0 + cw_i
    y1 = y0 + ch_i

    # If crop fits inside ROI, shift gently so we stay 100% inside real pixels without clipping subject
    if cw_i <= rw:
        if x0 < 0:
            shift = -x0
            if (sx - (x0 + shift)) >= cw_i * 0.12:
                x0 += shift
                x1 += shift
        if x1 > rw:
            shift = x1 - rw
            if ((x1 - shift) - (sx + sw)) >= cw_i * 0.12:
                x0 -= shift
                x1 -= shift
    if ch_i <= rh:
        if y0 < 0:
            shift = -y0
            if (sy - (y0 + shift)) >= ch_i * 0.12:
                y0 += shift
                y1 += shift
        if y1 > rh:
            shift = y1 - rh
            if ((y1 - shift) - (sy + sh)) >= ch_i * 0.12:
                y0 -= shift
                y1 -= shift

    # Extract with clean background padding only where strictly outside SR ROI bounds
    if x0 >= 0 and y0 >= 0 and x1 <= rw and y1 <= rh:
        crop = sr_roi[y0:y1, x0:x1]
    else:
        if is_darkfield:
            bg_col = np.percentile(sr_roi[::4, ::4].reshape(-1, 3), 10, axis=0).astype(np.uint8)
        else:
            bg_col = np.median(sr_roi[::4, ::4].reshape(-1, 3), axis=0).astype(np.uint8)
        canvas = np.empty((ch_i, cw_i, 3), dtype=np.uint8)
        canvas[:, :] = bg_col[None, None, :]
        src_x0, src_y0 = max(0, x0), max(0, y0)
        src_x1, src_y1 = min(rw, x1), min(rh, y1)
        dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
        if src_x1 > src_x0 and src_y1 > src_y0:
            canvas[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = sr_roi[src_y0:src_y1, src_x0:src_x1]
        crop = canvas

    interp = cv2.INTER_AREA if (crop.shape[1] >= out_w and crop.shape[0] >= out_h) else cv2.INTER_LANCZOS4
    out = cv2.resize(crop, (out_w, out_h), interpolation=interp)

    # Very light post-resize touch so downsampled or mildly upscaled 1080p edges stay crisp
    if interp == cv2.INTER_LANCZOS4 and (out_w / max(1, crop.shape[1])) > 1.15:
        out = _polish_microscope_still(out, is_darkfield=is_darkfield, chroma_blur_k=3, unsharp_amt=0.10)
    return out


def upscale_clean_photo(
    bgr: np.ndarray,
    min_width: int = 1920,
    min_height: int = 1080,
    is_darkfield: Optional[bool] = None,
) -> np.ndarray:
    """Cleanly upscale a microscope photo/ROI to at least `(min_width, min_height)` with zero ringing."""
    h, w = bgr.shape[:2]
    if w >= min_width and h >= min_height:
        return bgr
    if is_darkfield is None:
        is_darkfield = float(np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))) < 72.0
    scale = max(float(min_width) / max(1, w), float(min_height) / max(1, h))
    new_w = max(min_width, int(round(w * scale)) & ~1)
    new_h = max(min_height, int(round(h * scale)) & ~1)
    up = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    up = _constrain_ibp_sharpen(up, bgr, scale=scale, iterations=2, step=0.22, clamp_err=9.0)
    return _polish_microscope_still(up, is_darkfield=is_darkfield, chroma_blur_k=5, unsharp_amt=0.12)


def render_photo_look(
    bgr: np.ndarray,
    look_mode: str,
    source_is_darkfield: Optional[bool] = None,
) -> np.ndarray:
    """Render an optical photo look safely for BOTH raw-camera and darkfield-native masters.

    Fixes the severe double-darkfielding & DIC illumination-division explosion that previously
    corrupted already-obsidian darkfield stills when toggling look pills in the Photos tab.
    """
    mode = (look_mode or "darkfield").strip().lower()
    if mode == "raw":
        return bgr

    if source_is_darkfield is None:
        source_is_darkfield = is_already_darkfield(bgr)

    if not source_is_darkfield:
        # True camera-raw / brightfield master: use AutoScope's standard optical contrast renderer
        from app.vision.autonomy import AutonomyController

        return AutonomyController._enhance_frame_bgr(bgr, clip_limit=1.70, look_mode=mode)

    # --- Darkfield-Native Safe Optical Look Renderers (never divide by 0 or double-subtract!) ---
    if mode == "darkfield":
        # Already clean obsidian darkfield! Return untouched (zero double-darkfield crushing!)
        return bgr

    b_c, g_c, r_c = cv2.split(bgr.astype(np.float32))
    lum = 0.22 * r_c + 0.62 * g_c + 0.16 * b_c
    # Smooth noise-suppressed luminance for clean optical gradients
    lum_sm = cv2.GaussianBlur(lum, (5, 5), 0.9)
    # Foreground presence mask (0 in obsidian water, 1 on luminous organism)
    fg = np.clip((lum_sm - 8.0) / 34.0, 0.0, 1.0)
    fg_smooth = cv2.GaussianBlur(fg, (7, 7), 0)

    if mode == "dic":
        # Sculpted Zeiss Nomarski Pseudo-DIC 3D Relief over clean neutral slate backdrop!
        gx = cv2.Sobel(lum_sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum_sm, cv2.CV_32F, 0, 1, ksize=3)
        # Directional 45-degree grazing illumination relief
        relief = np.clip((gx + gy) * 0.42, -78.0, 78.0) * np.clip((lum_sm - 5.0) / 18.0, 0.0, 1.0)
        base_slate = 44.0
        # Translucent body + 3D relief + subtle preserved biological chlorophyll tint
        body_l = base_slate + lum_sm * 0.58 + relief
        # Warm golden lit facets / cool slate shadowed facets
        r_out = np.clip(body_l + relief * 0.22 + (r_c - lum) * fg_smooth * 0.48, 0.0, 252.0)
        g_out = np.clip(body_l + relief * 0.12 + (g_c - lum) * fg_smooth * 0.60, 0.0, 252.0)
        b_out = np.clip(body_l - relief * 0.20 + (b_c - lum) * fg_smooth * 0.48 + 4.0 * (1.0 - fg_smooth), 0.0, 252.0)
        return cv2.merge((b_out.astype(np.uint8), g_out.astype(np.uint8), r_out.astype(np.uint8)))

    if mode == "rheinberg":
        # Optical Rheinberg Darkfield: deep royal sapphire water + golden-amber rims + preserved emerald chlorophyll!
        gx = cv2.Sobel(lum_sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum_sm, cv2.CV_32F, 0, 1, ksize=3)
        rim = np.clip(cv2.magnitude(gx, gy) / 140.0, 0.0, 1.0)
        glow = np.clip(lum / 220.0, 0.0, 1.0) ** 0.85

        # Chlorophyll green indicator (keeps Gonium / Euglena chloroplasts authentically emerald!)
        green_pig = np.clip((g_c - 0.5 * (r_c + b_c) - 6.0) / 55.0, 0.0, 1.0) * fg_smooth

        # Velvety royal sapphire background (BGR: 56, 20, 7)
        bg_b, bg_g, bg_r = 58.0, 22.0, 8.0
        # Golden-amber Rheinberg organism scatter + emerald chloroplast preservation
        org_r = np.clip(glow * 245.0 + rim * 55.0 - green_pig * 95.0, 0.0, 250.0)
        org_g = np.clip(glow * 208.0 + rim * 42.0 + green_pig * 48.0, 0.0, 250.0)
        org_b = np.clip(glow * 68.0 + rim * 24.0 + green_pig * 12.0, 0.0, 250.0)

        w_org = np.clip(fg_smooth * 1.15, 0.0, 1.0)
        r_out = np.clip(bg_r * (1.0 - w_org) + org_r * w_org, 0.0, 252.0)
        g_out = np.clip(bg_g * (1.0 - w_org) + org_g * w_org, 0.0, 252.0)
        b_out = np.clip(bg_b * (1.0 - w_org) + org_b * w_org, 0.0, 252.0)
        return cv2.merge((b_out.astype(np.uint8), g_out.astype(np.uint8), r_out.astype(np.uint8)))

    if mode == "brightfield":
        # Clean optical-absorbance brightfield inversion from obsidian darkfield
        inv = np.clip(236.0 - lum * 0.82, 22.0, 238.0)
        green_pig = np.clip((g_c - 0.5 * (r_c + b_c)) / 90.0, 0.0, 1.0) * fg_smooth
        r_out = np.clip(inv - green_pig * 42.0, 18.0, 240.0)
        g_out = np.clip(inv + green_pig * 12.0, 20.0, 240.0)
        b_out = np.clip(inv - green_pig * 36.0, 18.0, 240.0)
        return cv2.merge((b_out.astype(np.uint8), g_out.astype(np.uint8), r_out.astype(np.uint8)))

    return bgr


def _compute_video_temporal_median(frames: list[np.ndarray], max_samples: int = 17) -> np.ndarray:
    """Compute robust temporal-median background reference across evenly-spaced video frames."""
    n = len(frames)
    if n <= 1:
        return frames[0].copy()
    if n > max_samples:
        idxs = np.linspace(0, n - 1, max_samples).round().astype(int).tolist()
    else:
        idxs = list(range(n))
    stack = np.stack([frames[i] for i in idxs], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def _prepare_guide_templates(guide_bgr: np.ndarray, work_scale: float = 0.35) -> list[tuple[float, np.ndarray]]:
    """Precompute multi-scale downsampled grayscale templates once per video for <1ms frame matching."""
    gh, gw = guide_bgr.shape[:2]
    my, mx = max(2, int(gh * 0.14)), max(2, int(gw * 0.14))
    g_core = guide_bgr[my : gh - my, mx : gw - mx] if (gh > 40 and gw > 40) else guide_bgr
    gg = cv2.cvtColor(g_core, cv2.COLOR_BGR2GRAY)
    out: list[tuple[float, np.ndarray]] = []
    for sc in (0.667, 0.75, 1.0, 1.25, 1.5):
        tw = int(round(gg.shape[1] * sc * work_scale))
        th = int(round(gg.shape[0] * sc * work_scale))
        if tw < 12 or th < 12:
            continue
        tpl = cv2.resize(gg, (tw, th), interpolation=cv2.INTER_AREA if (sc * work_scale) < 1.0 else cv2.INTER_CUBIC)
        out.append((sc, tpl))
    return out


def _match_guide_templates_fast(
    frame_bgr: np.ndarray,
    templates: list[tuple[float, np.ndarray]],
    work_scale: float = 0.35,
) -> Optional[tuple[float, tuple[int, int, int, int]]]:
    """Locate the hero organism shown in precomputed templates in <1ms via downsampled matchTemplate."""
    if not templates:
        return None
    fh, fw = frame_bgr.shape[:2]
    sw, sh = max(32, int(round(fw * work_scale))), max(32, int(round(fh * work_scale)))
    fg = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    best_r = -1.0
    best_box: Optional[tuple[int, int, int, int]] = None
    for _sc, tpl in templates:
        th, tw = tpl.shape[:2]
        if tw >= sw - 4 or th >= sh - 4:
            continue
        res = cv2.matchTemplate(fg, tpl, cv2.TM_CCOEFF_NORMED)
        _mn, mx_v, _mnl, mxl = cv2.minMaxLoc(res)
        if mx_v > best_r:
            best_r = float(mx_v)
            inv = 1.0 / work_scale
            best_box = (
                int(round(mxl[0] * inv)),
                int(round(mxl[1] * inv)),
                int(round(tw * inv)),
                int(round(th * inv)),
            )
    if best_box is None or best_r < 0.42:
        return None
    return best_r, best_box


def extract_super_resolved_encounter_still(
    video_path: Path,
    out_size: tuple[int, int] = (1920, 1080),
    edf_height_frac: float = 0.30,
    best_height_frac: float = 0.44,
    max_total_upscale_edf: float = 3.5,
    max_total_upscale_best: float = 4.4,
    sr_scale: float = 2.5,
    max_neighbors: int = 8,
    objective: str = "10x",
    frame_idx_override: Optional[int] = None,
    prefer_moving: bool = True,
    guide_crop_path: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Scan every frame of an encounter video, pick the peak sharp biological moment, and synthesize
    BOTH a contextual hero (`edf`) and a tight macro portrait (`best`) via sub-pixel multi-frame SR.

    When `guide_crop_path` (e.g., sibling `best_crop.jpg`) exists, uses multi-scale template
    guidance + temporal mobility so static background debris clumps or unrelated passing organisms
    never hijack the encounter's primary hero specimen while still scanning ALL video frames for
    the absolute sharpest, cleanest moment!
    """
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            frames.append(frm)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Could not decode any frames from {video_path}")

    n_frames = len(frames)
    fh, fw = frames[0].shape[:2]
    bg_ref = _compute_video_temporal_median(frames, max_samples=17) if n_frames >= 5 else None
    is_df = float(np.median(cv2.cvtColor(frames[n_frames // 2], cv2.COLOR_BGR2GRAY))) < 72.0

    guide_templates: list[tuple[float, np.ndarray]] = []
    if guide_crop_path is None:
        sib = Path(video_path).parent / "best_crop.jpg"
        if sib.exists():
            guide_crop_path = sib
    if guide_crop_path is not None and Path(guide_crop_path).exists():
        g_im = cv2.imread(str(guide_crop_path))
        if g_im is not None:
            guide_templates = _prepare_guide_templates(g_im, work_scale=0.35)

    use_bg_for_detect = bg_ref if ((not is_df) or prefer_moving) else None

    if frame_idx_override is not None and 0 <= frame_idx_override < n_frames:
        peak_idx = int(frame_idx_override)
        peak_info = score_biological_frame(frames[peak_idx], objective=objective, bg_ref=use_bg_for_detect)
        subject_bbox = peak_info.get("subject_bbox")
    else:
        i_start = 2 if n_frames >= 12 else 0
        i_end = (n_frames - 2) if n_frames >= 12 else n_frames
        best_score = -1.0
        peak_idx = n_frames // 2
        peak_info = None
        subject_bbox = None

        for idx in range(i_start, i_end):
            frm = frames[idx]
            guide_box = None
            guide_r = 0.0
            if guide_templates:
                gm = _match_guide_templates_fast(frm, guide_templates, work_scale=0.35)
                if gm is not None:
                    guide_r, guide_box = gm

            # If guide strongly identifies the hero organism in this frame, refine tight subject bbox
            # around the guide center so static background debris can NEVER steal the peak!
            if guide_box is not None and guide_r >= 0.56:
                gx, gy, gw_b, gh_b = guide_box
                gcx, gcy = gx + gw_b * 0.5, gy + gh_b * 0.5
                det_box = detect_primary_subject_bbox(frm, bg_ref=use_bg_for_detect, prefer_center=(gcx, gcy))
                # Ensure det_box overlaps/stays near the guide box
                if det_box is not None:
                    dx0, dy0, dw0, dh0 = det_box
                    dcx, dcy = dx0 + dw0 * 0.5, dy0 + dh0 * 0.5
                    if np.hypot(dcx - gcx, dcy - gcy) <= max(gw_b, gh_b) * 0.85:
                        cand_box = det_box
                    else:
                        cand_box = guide_box
                else:
                    cand_box = guide_box
                bx, by, bw_b, bh_b = cand_box
                roi_n = (
                    max(0.0, (bx - 24) / fw),
                    max(0.0, (by - 24) / fh),
                    min(1.0, (bx + bw_b + 24) / fw),
                    min(1.0, (by + bh_b + 24) / fh),
                )
                info = score_biological_frame(frm, objective=objective, roi_norm=roi_n, bg_ref=use_bg_for_detect)
                info["subject_bbox"] = cand_box
                sc = float(info["combined_score"]) * (0.65 + 0.70 * guide_r)
            else:
                info = score_biological_frame(frm, objective=objective, bg_ref=use_bg_for_detect)
                cand_box = info.get("subject_bbox")
                sc = float(info["combined_score"]) * (0.40 if guide_templates else 1.0)

            if cand_box is not None:
                bx, by, bw_b, bh_b = cand_box
                margin = min(bx, by, fw - (bx + bw_b), fh - (by + bh_b))
                if margin < 14:
                    sc *= 0.25
                elif margin < 32:
                    sc *= 0.72
                area_bonus = float(np.clip(np.sqrt((bw_b * bh_b) / 4500.0), 0.75, 1.50))
                sc *= area_bonus
            if sc > best_score:
                best_score = sc
                peak_idx = idx
                peak_info = info
                subject_bbox = cand_box

    if peak_info is None:
        peak_info = score_biological_frame(frames[peak_idx], objective=objective, bg_ref=use_bg_for_detect)
    if subject_bbox is None:
        subject_bbox = peak_info.get("subject_bbox") or detect_primary_subject_bbox(frames[peak_idx], bg_ref=None)
    if subject_bbox is None:
        subject_bbox = (fw // 4, fh // 4, fw // 2, fh // 2)

    sr_roi, sb_sr, sr_metrics = super_resolve_burst(
        frames,
        peak_idx=peak_idx,
        subject_bbox=subject_bbox,
        scale=sr_scale,
        max_neighbors=max_neighbors,
        roi_pad_mult=2.5,
        is_darkfield=is_df,
        bg_ref=bg_ref if (not is_df) else None,
        allow_rotation=True,
    )

    edf_1080p = compose_gallery_still(
        sr_roi,
        sb_sr,
        out_size=out_size,
        target_height_frac=edf_height_frac,
        max_total_upscale=max_total_upscale_edf,
        native_scale_already=sr_scale,
        is_darkfield=is_df,
    )
    best_1080p = compose_gallery_still(
        sr_roi,
        sb_sr,
        out_size=out_size,
        target_height_frac=best_height_frac,
        max_total_upscale=max_total_upscale_best,
        native_scale_already=sr_scale,
        is_darkfield=is_df,
    )

    out_info = score_biological_frame(edf_1080p, objective=objective)
    metrics = {
        "n_frames": n_frames,
        "peak_frame_idx": peak_idx,
        "source_width_px": fw,
        "source_height_px": fh,
        "subject_bbox_src": list(subject_bbox),
        "is_darkfield": is_df,
        "peak_vollath_f4": round(float(peak_info["vollath_f4"]), 3),
        "peak_focus": round(float(peak_info["focus_score"]), 1),
        "fg_sharpness_src": round(float(peak_info["fg_sharpness"]), 2),
        "fg_sat_frac": float(peak_info["fg_sat_frac"]),
        "out_fg_sharpness": round(float(out_info["fg_sharpness"]), 2),
        **sr_metrics,
    }
    return edf_1080p, best_1080p, metrics
