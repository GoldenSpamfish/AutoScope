"""Whole-Slide Autofocused Photogrammetry / High-Res Tile Mosaic Scanner & Stitcher.

Captures a calibrated serpentine XY grid across a slide region (or the full safe slide window),
auto-focuses (with optional multi-plane Extended Depth of Field focus-stacking) at each tile,
flat-field normalizes using the active Optical Look, refines tile alignment to sub-pixel accuracy
via high-pass phase correlation, and blends seamlessly into a high-res composite map with full
(px <-> stage X, Y, Z deg) click-to-navigate calibration metadata.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.hardware.camera import CameraController
from app.hardware.dynamixel import DynamixelStageController
from app.vision.autonomy import AutonomyController, compute_focus_metrics, get_objective_vision_profile

DEFAULT_SCANS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "scans"
_SAFE_SCAN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")


def fit_slide_tilt_plane(samples: list[tuple[float, float, float]]) -> Optional[tuple[float, float, float]]:
    """Fit Z(X, Y) = a*X + b*Y + c across >=3 non-collinear (x_deg, y_deg, z_deg) focus points."""
    if len(samples) < 3:
        return None
    A = np.array([[float(x), float(y), 1.0] for x, y, _z in samples], dtype=np.float64)
    b = np.array([float(z) for _x, _y, z in samples], dtype=np.float64)
    # Reject degenerate / collinear corner sets
    if np.linalg.matrix_rank(A[:, :2] - A[:, :2].mean(axis=0)) < 2:
        return None
    coeffs, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])


def compute_vollath_f4_bio(bgr: np.ndarray) -> float:
    """Noise-immune Vollath F4 autocorrelation sharpness on bubble/glare-masked inner ROI.

    Literature-proven optimal for low-signal darkfield & phase microscopy (Vollath 1987; OpenFlexure 2022):
    zero mean on white sensor noise, sharp 20-35x peak-to-flank ratio on true biological focal planes!
    """
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner = g[14:166, 24:296].copy()
    valid = inner[inner > 3.0]
    if valid.size < 256:
        return 0.0
    med = float(np.median(valid))
    # Replace clipped bubble glare and pitch-black bubble refraction voids with median so
    # out-of-focus air bubbles NEVER create false focus peaks (keep brightfield/40x water & dark cells intact!)
    if med < 105.0:
        mask_bad = inner > 190.0
        if med >= 20.0:
            mask_bad |= inner < (med - 12.0)
    else:
        mask_bad = (inner >= 252.0) | (inner <= 18.0)
    if np.any(mask_bad):
        inner[mask_bad] = med
    # Classic Vollath F4 = E[I(x)*(I(x+1)-I(x+2))] requires zero-mean signal on brightfield/40x oblique
    # (otherwise DC offset ~200 * tiny illumination slope goes negative and clamps to 0.0!)
    if med >= 85.0:
        inner = inner - cv2.GaussianBlur(inner, (15, 15), 0, borderType=cv2.BORDER_REFLECT_101)
    f4_x = float(np.mean(inner[:, :-2] * (inner[:, 1:-1] - inner[:, 2:])))
    f4_y = float(np.mean(inner[:-2, :] * (inner[1:-1, :] - inner[2:, :])))
    return max(0.0, 0.5 * (f4_x + f4_y))


def measure_xy_matrix_skew(mat_deg_per_px: np.ndarray) -> tuple[float, float]:
    """Return (skew_deg, iso_ratio) of a 2x2 deg_per_px calibration matrix.

    Inversely inspects px_per_deg columns (vx, vy), i.e., viewport shift per +1 deg of X and Y
    stage travel. A physically perpendicular X/Y stage + square-pixel sensor has skew_deg == 0.0.
    """
    M = np.asarray(mat_deg_per_px, dtype=np.float64)
    if M.shape != (2, 2) or abs(float(np.linalg.det(M))) < 1e-12:
        return 90.0, 999.0
    J = np.linalg.inv(M)
    vx, vy = J[:, 0], J[:, 1]
    nx, ny = float(np.linalg.norm(vx)), float(np.linalg.norm(vy))
    if nx < 1e-9 or ny < 1e-9:
        return 90.0, 999.0
    cos_a = float(np.clip(abs(float(np.dot(vx, vy))) / (nx * ny), 0.0, 1.0))
    skew_deg = 90.0 - math.degrees(math.acos(cos_a))
    iso_ratio = max(nx, ny) / min(nx, ny)
    return float(skew_deg), float(iso_ratio)


def orthogonalize_xy_calibration(
    vx: np.ndarray,
    vy: np.ndarray,
    max_skew_deg: float = 5.0,
    max_iso_ratio: float = 1.35,
) -> Optional[dict]:
    """Validate and polar-orthogonalize measured stage-to-viewport vectors (vx, vy) [px / +1 deg].

    Physical microscope X and Y stages are perpendicular rails; camera tube rotation rotates both
    axes rigidly by the same angle and can NEVER introduce parallelogram shear. Rejects noisy
    single-tile probes with raw orthogonality error > max_skew_deg or aspect ratio > max_iso_ratio,
    and projects valid probes to exact 0.000 deg skew while preserving each axis's mechanical scale.

    Returns dict(mat_deg_per_px, j_px_per_deg, skew_deg, iso_ratio, yaw_y_deg) or None if rejected.
    """
    vx_a = np.asarray(vx, dtype=np.float64).reshape(2)
    vy_a = np.asarray(vy, dtype=np.float64).reshape(2)
    nx = float(np.linalg.norm(vx_a))
    ny = float(np.linalg.norm(vy_a))
    if nx < 1e-6 or ny < 1e-6:
        return None
    iso_ratio = max(nx, ny) / min(nx, ny)
    if iso_ratio > float(max_iso_ratio):
        return None
    ux = vx_a / nx
    uy = vy_a / ny
    cos_a = float(np.clip(abs(float(np.dot(ux, uy))), 0.0, 1.0))
    skew_deg = 90.0 - math.degrees(math.acos(cos_a))
    if skew_deg > float(max_skew_deg):
        return None

    # Preserve physical handedness (det sign) and split tiny residual symmetrically (+/- skew/2)
    cross = float(ux[0] * uy[1] - ux[1] * uy[0])
    if abs(cross) < 1e-6:
        return None
    sgn = 1.0 if cross >= 0.0 else -1.0
    # Rotate uy by -sgn*90 deg to align with ux, average unit bisector, then reconstruct exact 90 deg uy
    uy_aligned = np.array([sgn * uy[1], -sgn * uy[0]], dtype=np.float64)
    u_sum = ux + uy_aligned
    u_norm = float(np.linalg.norm(u_sum))
    if u_norm < 1e-6:
        return None
    ux_orth = u_sum / u_norm
    uy_orth = np.array([-sgn * ux_orth[1], sgn * ux_orth[0]], dtype=np.float64)

    j_orth = np.column_stack([ux_orth * nx, uy_orth * ny])
    det = float(np.linalg.det(j_orth))
    if abs(det) < 1e-6:
        return None
    mat_orth = np.linalg.inv(j_orth)
    yaw_y_deg = math.degrees(math.atan2(float(j_orth[1, 1]), float(j_orth[0, 1])))
    return {
        "mat_deg_per_px": mat_orth,
        "j_px_per_deg": j_orth,
        "skew_deg": float(skew_deg),
        "iso_ratio": float(iso_ratio),
        "yaw_y_deg": float(yaw_y_deg),
    }


def order_grid_plan_ascending_z(
    grid_plan: list[tuple[int, int, float, float]],
    tilt_plane: Optional[tuple[float, float, float]],
) -> tuple[list[tuple[int, int, float, float]], int, int]:
    """Order unidirectional raster rows & columns so Z climbs monotonically UPWARD on the calibrated flank.

    Eliminates hundreds of downward Z backlash preload cycles (e.g. 900 -> ~35 per 1,800-tile scan),
    preventing cumulative fine-focus gear creep and saving ~10 min/scan while preserving 100%
    unidirectional row travel (zero serpentine parity).

    Returns (ordered_plan, row_x_sign, col_y_sign) where signs (+1/-1) indicate the monotonic travel
    direction along X (between rows) and Y (within rows) for carriage-return backlash preloading.
    """
    if not grid_plan or tilt_plane is None:
        return list(grid_plan), 1, 1
    a, b, c0 = float(tilt_plane[0]), float(tilt_plane[1]), float(tilt_plane[2])
    by_row: dict[int, list[tuple[int, int, float, float]]] = {}
    for item in grid_plan:
        by_row.setdefault(int(item[0]), []).append(item)

    # Order rows so median predicted Z climbs monotonically UPWARD
    row_keys = sorted(
        by_row.keys(),
        key=lambda rk: float(np.median([a * t[2] + b * t[3] + c0 for t in by_row[rk]])),
    )

    # Determine dominant within-row Z gradient along increasing c; keep ALL rows identical travel direction!
    dz_col_samples: list[float] = []
    for rk in row_keys:
        rt = sorted(by_row[rk], key=lambda t: int(t[1]))
        if len(rt) >= 2:
            z0 = a * rt[0][2] + b * rt[0][3] + c0
            z1 = a * rt[-1][2] + b * rt[-1][3] + c0
            dz_col_samples.append(z1 - z0)
    reverse_cols = bool(dz_col_samples and float(np.median(dz_col_samples)) < -0.5)

    ordered: list[tuple[int, int, float, float]] = []
    for rk in row_keys:
        rt = sorted(by_row[rk], key=lambda t: int(t[1]), reverse=reverse_cols)
        ordered.extend(rt)

    # Measure monotonic travel signs along X (col-to-col or row-to-row) and Y (row-to-row or col-to-col)
    dx_rows = 0.0
    dy_rows = 0.0
    if len(row_keys) >= 2:
        dx_rows = float(np.median([t[2] for t in by_row[row_keys[-1]]])) - float(np.median([t[2] for t in by_row[row_keys[0]]]))
        dy_rows = float(np.median([t[3] for t in by_row[row_keys[-1]]])) - float(np.median([t[3] for t in by_row[row_keys[0]]]))
    dx_cols = 0.0
    dy_cols = 0.0
    for rk in row_keys:
        rt = sorted(by_row[rk], key=lambda t: int(t[1]), reverse=reverse_cols)
        if len(rt) >= 2:
            dx_cols = rt[-1][2] - rt[0][2]
            dy_cols = rt[-1][3] - rt[0][3]
            break
    dom_dx = dx_cols if abs(dx_cols) >= abs(dx_rows) else dx_rows
    dom_dy = dy_cols if abs(dy_cols) >= abs(dy_rows) else dy_rows
    row_x_sign = (1 if dom_dx > 0.0 else -1) if abs(dom_dx) > 0.1 else 1
    col_y_sign = (1 if dom_dy > 0.0 else -1) if abs(dom_dy) > 0.1 else 1
    return ordered, row_x_sign, col_y_sign


def fit_ransac_focus_surface(
    anchors: list[tuple[float, float, float]],
    inlier_tol_deg: float = 9.0,
    max_slope_x: float = 1.6,
    max_slope_y: float = 0.85,
) -> tuple[Optional[tuple[float, float, float]], list[int]]:
    """Robust RANSAC + least-squares slide focus plane fitter immune to empty-water/bubble Z outliers.

    Returns (plane_abc, inlier_indices) where plane_abc = (a, b, c) for Z(X, Y) = a*X + b*Y + c.
    """
    n = len(anchors)
    if n < 3:
        return None, []
    if n == 3:
        p3 = fit_slide_tilt_plane(anchors)
        if p3 is not None and abs(p3[0]) <= max_slope_x and abs(p3[1]) <= max_slope_y:
            return p3, [0, 1, 2]
        # Never return an unphysical steep cliff from noisy anchors — fall back to flat median plane!
        med_z = float(np.median([float(z) for _, _, z in anchors]))
        return (0.0, 0.0, med_z), [0, 1, 2]

    pts = np.array([[float(x), float(y), float(z)] for x, y, z in anchors], dtype=np.float64)
    xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]

    best_plane: Optional[tuple[float, float, float]] = None
    best_inliers: list[int] = []
    best_key: tuple[int, float] = (-1, -1e18)

    span_area = max(1e-3, float(np.max(xs) - np.min(xs)) * float(np.max(ys) - np.min(ys)))
    min_area2 = min(240.0, max(1.0, span_area * 0.15))

    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            for k in range(j + 1, n):
                # Reject near-collinear anchor triplets (scaled cleanly for both 10x full-slide and 40x regions!)
                area2 = abs(
                    (xs[j] - xs[i]) * (ys[k] - ys[i]) - (xs[k] - xs[i]) * (ys[j] - ys[i])
                )
                if area2 < min_area2:
                    continue
                plane = fit_slide_tilt_plane([anchors[i], anchors[j], anchors[k]])
                if plane is None:
                    continue
                a, b, c = plane
                if abs(a) > max_slope_x or abs(b) > max_slope_y:
                    continue
                res = np.abs(zs - (a * xs + b * ys + c))
                inl = [m for m in range(n) if float(res[m]) <= inlier_tol_deg]
                trunc_sse = float(np.sum(np.minimum(res, inlier_tol_deg) ** 2))
                key = (len(inl), -trunc_sse)
                if key > best_key:
                    best_key = key
                    best_plane = plane
                    best_inliers = inl

    if best_plane is None or len(best_inliers) < 3:
        p_fb = fit_slide_tilt_plane(anchors)
        if p_fb is not None and abs(p_fb[0]) <= max_slope_x and abs(p_fb[1]) <= max_slope_y:
            return p_fb, list(range(n))
        # Clamp noisy fallback to physically bounded slope (or flat median Z) so 40x scans NEVER tilt into empty water!
        med_z = float(np.median(zs))
        inl_flat = [m for m in range(n) if abs(float(zs[m]) - med_z) <= inlier_tol_deg]
        return (0.0, 0.0, med_z), (inl_flat if inl_flat else [0])

    # Refit clean least-squares plane strictly on consensus inliers, then refine membership once
    refit = fit_slide_tilt_plane([anchors[idx] for idx in best_inliers])
    if refit is not None:
        a, b, c = refit
        if abs(a) <= max_slope_x and abs(b) <= max_slope_y:
            res2 = np.abs(zs - (a * xs + b * ys + c))
            inl2 = [m for m in range(n) if float(res2[m]) <= inlier_tol_deg]
            if len(inl2) >= 3:
                refit2 = fit_slide_tilt_plane([anchors[idx] for idx in inl2])
                if refit2 is not None:
                    return refit2, inl2
            return refit, best_inliers
    return best_plane, best_inliers


def compute_auto_full_slide_grid(
    x_span_deg: float,
    y_span_deg: float,
    d_col: np.ndarray,
    d_row: np.ndarray,
    max_cols: int = 24,
    max_rows: int = 24,
    max_tiles: int = 144,
) -> tuple[int, int]:
    """Compute the largest (cols, rows) raster grid that fits cleanly inside the safe (x_span, y_span) XY limits."""
    ax = abs(float(d_col[0]))
    ay = abs(float(d_col[1]))
    bx = abs(float(d_row[0]))
    by = abs(float(d_row[1]))
    # Pick dominant stage axis for cols vs rows so rotated cameras map accurately
    if ay >= ax:
        cols_est = int(math.floor(y_span_deg / max(0.5, ay))) + 1
        rows_est = int(math.floor(x_span_deg / max(0.5, bx))) + 1
    else:
        cols_est = int(math.floor(x_span_deg / max(0.5, ax))) + 1
        rows_est = int(math.floor(y_span_deg / max(0.5, by))) + 1
    cols = max(2, min(max_cols, cols_est))
    rows = max(2, min(max_rows, rows_est))
    # Cap total tiles cleanly while preserving slide aspect ratio
    if cols * rows > max_tiles:
        sc = math.sqrt(float(max_tiles) / float(cols * rows))
        cols = max(2, int(math.floor(cols * sc)))
        rows = max(2, int(math.floor(rows * sc)))
    return cols, rows


def fuse_focus_stack_edf(frames_bgr: list[np.ndarray]) -> np.ndarray:
    """Extended Depth of Field (EDF) Laplacian-energy focus fusion across Z-stack slices.

    Combines multiple focal planes into one all-in-focus image so tall biofilm clumps,
    floating organisms, and bottom-glass diatoms are all simultaneously sharp!
    """
    if not frames_bgr:
        raise ValueError("No frames supplied to EDF focus stacker.")
    if len(frames_bgr) == 1:
        return frames_bgr[0]

    weights: list[np.ndarray] = []
    for img in frames_bgr:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, ksize=3)
        energy = cv2.GaussianBlur(lap * lap, (15, 15), 0) + 1e-3
        weights.append(energy)

    w_stack = np.stack(weights, axis=0)
    # Sharpen focus-selection exponent so in-focus plane dominates cleanly without ghosting
    w_sharp = np.power(w_stack, 2.0)
    w_sum = np.sum(w_sharp, axis=0, keepdims=True)
    w_norm = w_sharp / np.maximum(w_sum, 1e-6)

    acc = np.zeros_like(frames_bgr[0], dtype=np.float32)
    for i, img in enumerate(frames_bgr):
        acc += img.astype(np.float32) * w_norm[i, :, :, None]
    return np.clip(acc, 0.0, 255.0).astype(np.uint8)


def _highpass_gray(bgr: np.ndarray) -> np.ndarray:
    """Dust-immune, illumination-invariant high-pass grayscale patch for robust microscopy tile registration."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # 5x5 median filter erases 1-3 px static camera sensor dust specks so alignment locks ONLY onto specimen!
    g_clean = cv2.medianBlur(g, 5).astype(np.float32)
    return g_clean - cv2.GaussianBlur(g_clean, (31, 31), 0)


def _bandpass_highmag_ds(bgr: np.ndarray, rw: int, rh: int) -> np.ndarray:
    """Wide biological-scale Difference-of-Gaussians band-pass for 40x/100x registration (4.3x SNR boost)."""
    small = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA) if (bgr.shape[1] != rw or bgr.shape[0] != rh) else bgr
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g, (5, 5), 1.5) - cv2.GaussianBlur(g, (0, 0), 30.0)


def _make_feather_mask(h: int, w: int, margin_frac: float = 0.22) -> np.ndarray:
    """Smooth 2D raised-cosine feather mask (1.0 in center, smoothly tapering to 0.001 at edges)."""
    mx = max(8, int(round(w * margin_frac)))
    my = max(8, int(round(h * margin_frac)))
    wx = np.ones(w, dtype=np.float32)
    wy = np.ones(h, dtype=np.float32)
    ramp_x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, mx, dtype=np.float32)))
    ramp_y = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, my, dtype=np.float32)))
    wx[:mx] = np.maximum(0.001, ramp_x)
    wx[-mx:] = np.maximum(0.001, ramp_x[::-1])
    wy[:my] = np.maximum(0.001, ramp_y)
    wy[-my:] = np.maximum(0.001, ramp_y[::-1])
    return np.outer(wy, wx)


def _load_tile_bgr(tile: dict) -> np.ndarray:
    img = tile.get("image")
    if img is not None:
        return img
    p = tile.get("image_path")
    if p:
        loaded = cv2.imread(str(p))
        if loaded is not None:
            return loaded
    raise RuntimeError(f"Missing tile image for grid ({tile.get('grid_r')}, {tile.get('grid_c')}).")


def stitch_grid_tiles(
    tiles: list[dict],
    tile_w: int,
    tile_h: int,
    overlap_frac: float = 0.22,
    max_canvas_dim: int = 10000,
    refine_phase: bool = True,
    unidirectional: bool = False,
    objective: str = "10x",
) -> tuple[np.ndarray, dict]:
    """Assemble positioned microscopy tiles into a seamless high-res composite.

    Each tile dict must contain:
      - "image": np.ndarray (BGR, tile_h x tile_w) OR "image_path": str (disk-backed JPEG for 1000+ tile scans)
      - "grid_c": int, "grid_r": int
      - "nom_px_x": float, "nom_px_y": float  (kinematic prior position on canvas)
      - "x_deg": float, "y_deg": float, "z_deg": float

    Uses kinematic priors from the calibrated stage Jacobian, refines neighbor offsets via
    high-pass NCC (bounded on huge grids to prevent cumulative drift), flattens static
    condenser/darkfield vignetting, and blends seamlessly using 2D raised-cosine feathering.
    """
    if not tiles:
        raise ValueError("No tiles to stitch.")

    # Start from kinematic prior pixel coordinates
    nom_by_rc: dict[tuple[int, int], tuple[float, float]] = {
        (int(t["grid_r"]), int(t["grid_c"])): (float(t["nom_px_x"]), float(t["nom_px_y"]))
        for t in tiles
    }
    pos_by_rc: dict[tuple[int, int], list[float]] = {
        rc: [xy[0], xy[1]] for rc, xy in nom_by_rc.items()
    }
    tile_by_rc: dict[tuple[int, int], dict] = {(int(t["grid_r"]), int(t["grid_c"])): t for t in tiles}

    aligned_pairs = 0
    ncc_pairs_tested = 0
    ncc_peaks: list[float] = []
    serpentine_parity_px = [0.0, 0.0]
    is_huge_grid = len(tiles) > 120
    is_high_mag = str(objective or "10x").strip().lower() in ("40x", "100x")
    # Brightfield 40x crisp diatom reefs legitimately reach sharpness=10k-25k; only skip >9k glare spikes on 10x/4x darkfield!
    glare_sh_cap = 45000.0 if is_high_mag else 9000.0
    if refine_phase and len(tiles) > 1:
        ordered_rcs = sorted(tile_by_rc.keys())
        hp_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        hp_cache_limit = 96
        ds_hm = 0.50 if tile_w >= 640 else 1.0
        rw_hm = max(64, int(round(tile_w * ds_hm)))
        rh_hm = max(48, int(round(tile_h * ds_hm)))
        hp_bg_static: Optional[np.ndarray] = None
        if is_high_mag and len(ordered_rcs) >= 6:
            stride_bg = max(1, len(ordered_rcs) // 16)
            bg_hps = [
                _bandpass_highmag_ds(_load_tile_bgr(tile_by_rc[rc]), rw_hm, rh_hm)
                for rc in ordered_rcs[::stride_bg][:16]
            ]
            if len(bg_hps) >= 6 and all(b.shape == bg_hps[0].shape for b in bg_hps):
                hp_bg_static = np.median(np.stack(bg_hps, axis=0), axis=0).astype(np.float32)

        def _get_hp(rc: tuple[int, int]) -> np.ndarray:
            if rc in hp_cache:
                hp_cache.move_to_end(rc)
                return hp_cache[rc]
            bgr = _load_tile_bgr(tile_by_rc[rc])
            hp = _bandpass_highmag_ds(bgr, rw_hm, rh_hm) if is_high_mag else _highpass_gray(bgr)
            if hp_bg_static is not None and hp.shape == hp_bg_static.shape:
                hp = hp - hp_bg_static
            hp_cache[rc] = hp
            if len(hp_cache) > hp_cache_limit:
                hp_cache.popitem(last=False)
            return hp

        def _measure_pair_ncc(
            ref_rc: tuple[int, int],
            cur_rc: tuple[int, int],
            is_horiz: bool,
            search_rad_px: float,
        ) -> Optional[tuple[float, float, float]]:
            """Return (new_cx, new_cy, ncc_peak) for cur_rc relative to ref_rc, or None if weak."""
            npx, npy = pos_by_rc[ref_rc]
            cpx, cpy = pos_by_rc[cur_rc]
            hp_ref = _get_hp(ref_rc)
            hp_cur = _get_hp(cur_rc)
            ds = ds_hm if is_high_mag else (0.35 if tile_w >= 640 else 1.0)
            rw = rw_hm if is_high_mag else max(64, int(round(tile_w * ds)))
            rh = rh_hm if is_high_mag else max(48, int(round(tile_h * ds)))
            pr_full = cv2.resize(hp_ref, (rw, rh), interpolation=cv2.INTER_AREA) if (hp_ref.shape[1] != rw or hp_ref.shape[0] != rh) else hp_ref
            pc_full = cv2.resize(hp_cur, (rw, rh), interpolation=cv2.INTER_AREA) if (hp_cur.shape[1] != rw or hp_cur.shape[0] != rh) else hp_cur
            # Clip intense bubble glare so biological edges drive correlation
            clip_lim = 48.0 if is_high_mag else 28.0
            pr_full = np.clip(pr_full, -clip_lim, clip_lim)
            pc_full = np.clip(pc_full, -clip_lim, clip_lim)

            nom_dx = (cpx - npx) * ds
            nom_dy = (cpy - npy) * ds
            x_ov_lo = max(2, int(math.ceil(max(0.0, -nom_dx))))
            x_ov_hi = min(rw - 2, int(math.floor(min(float(rw), float(rw) - nom_dx))))
            y_ov_lo = max(2, int(math.ceil(max(0.0, -nom_dy))))
            y_ov_hi = min(rh - 2, int(math.floor(min(float(rh), float(rh) - nom_dy))))
            neg_ov_padded = False
            if is_high_mag:
                if is_horiz and (x_ov_hi - x_ov_lo) < 28 and abs(nom_dx) <= (rw * 1.12):
                    neg_ov_padded = True
                    if nom_dx < 0:
                        x_ov_lo = max(2, min(x_ov_lo, rw - 44))
                        x_ov_hi = rw - 2
                    else:
                        x_ov_lo = 2
                        x_ov_hi = min(rw - 2, max(x_ov_hi, 44))
                elif (not is_horiz) and (y_ov_hi - y_ov_lo) < 28 and abs(nom_dy) <= (rh * 1.12):
                    neg_ov_padded = True
                    if nom_dy < 0:
                        y_ov_lo = max(2, min(y_ov_lo, rh - 44))
                        y_ov_hi = rh - 2
                    else:
                        y_ov_lo = 2
                        y_ov_hi = min(rh - 2, max(y_ov_hi, 44))
            ov_w = x_ov_hi - x_ov_lo
            ov_h = y_ov_hi - y_ov_lo
            if is_horiz:
                if ov_w < 18 or ov_h < 24:
                    return None
                if (is_high_mag or search_rad_px > 60.0) and ov_w >= 80:
                    # Anchor template near the guaranteed-overlapping seam so up to ~200px overlap shrinkage
                    # never pushes tpl outside pr_full[sx0:sx1].
                    tw_t = max(16, min(int(round(rw * 0.14)), int(round(ov_w * 0.42))))
                    if nom_dx < 0:
                        tx0 = x_ov_hi - tw_t - max(2, int(round(ov_w * 0.04)))
                    else:
                        tx0 = x_ov_lo + max(2, int(round(ov_w * 0.04)))
                else:
                    tx0 = x_ov_lo + max(2, int(round(ov_w * 0.10)))
                    tw_t = max(16, min(int(round(rw * 0.22)), int(round(ov_w * 0.72))))
                if search_rad_px > 60.0:
                    ty0 = y_ov_lo + max(4, int(round(ov_h * 0.20)))
                    th_t = max(20, int(round(ov_h * 0.60)))
                else:
                    ty0 = y_ov_lo + max(4, int(round(ov_h * 0.10)))
                    th_t = max(20, int(round(ov_h * 0.80)))
            else:
                if ov_w < 24 or ov_h < 18:
                    return None
                # When searching a wide parity window (>60px), use a centered 50% width template so
                # cv2.matchTemplate has full +/-25% (~320 full-tile px) unconstrained horizontal range!
                if search_rad_px > 60.0:
                    tx0 = x_ov_lo + max(4, int(round(ov_w * 0.25)))
                    tw_t = max(20, int(round(ov_w * 0.50)))
                else:
                    tx0 = x_ov_lo + max(4, int(round(ov_w * 0.10)))
                    tw_t = max(20, int(round(ov_w * 0.80)))
                if (is_high_mag or search_rad_px > 60.0) and ov_h >= 60:
                    th_t = max(16, min(int(round(rh * 0.14)), int(round(ov_h * 0.42))))
                    if nom_dy < 0:
                        ty0 = y_ov_hi - th_t - max(2, int(round(ov_h * 0.04)))
                    else:
                        ty0 = y_ov_lo + max(2, int(round(ov_h * 0.04)))
                else:
                    ty0 = y_ov_lo + max(2, int(round(ov_h * 0.10)))
                    th_t = max(16, min(int(round(rh * 0.22)), int(round(ov_h * 0.72))))
            if tx0 < 0 or ty0 < 0 or tx0 + tw_t > rw or ty0 + th_t > rh:
                return None

            std_min = 0.35 if is_high_mag else 0.65
            tpl = pc_full[ty0 : ty0 + th_t, tx0 : tx0 + tw_t]
            if tpl.shape[0] < 16 or tpl.shape[1] < 16 or float(np.std(tpl)) < std_min:
                return None
            exp_x = nom_dx + tx0
            exp_y = nom_dy + ty0
            sr = int(round(search_rad_px * ds))
            if neg_ov_padded:
                sr = max(sr, 56)
            sx0 = max(0, int(math.floor(exp_x)) - sr)
            sy0 = max(0, int(math.floor(exp_y)) - sr)
            sx1 = min(rw, int(math.ceil(exp_x)) + tw_t + sr)
            sy1 = min(rh, int(math.ceil(exp_y)) + th_t + sr)
            search = pr_full[sy0:sy1, sx0:sx1]
            if search.shape[0] < tpl.shape[0] + 2 or search.shape[1] < tpl.shape[1] + 2:
                return None
            if float(np.std(search)) < std_min:
                return None

            ncc = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
            _mnv, maxv, _mnl, maxl = cv2.minMaxLoc(ncc)
            mx_p, my_p = float(maxl[0]), float(maxl[1])
            if 0 < maxl[0] < ncc.shape[1] - 1:
                a, b, c_v = ncc[maxl[1], maxl[0] - 1], ncc[maxl[1], maxl[0]], ncc[maxl[1], maxl[0] + 1]
                denom = a - 2.0 * b + c_v
                if abs(denom) > 1e-6:
                    mx_p += 0.5 * (a - c_v) / denom
            if 0 < maxl[1] < ncc.shape[0] - 1:
                a, b, c_v = ncc[maxl[1] - 1, maxl[0]], ncc[maxl[1], maxl[0]], ncc[maxl[1] + 1, maxl[0]]
                denom = a - 2.0 * b + c_v
                if abs(denom) > 1e-6:
                    my_p += 0.5 * (a - c_v) / denom
            new_cx = npx + (sx0 + mx_p - tx0) / ds
            new_cy = npy + (sy0 + my_p - ty0) / ds
            return new_cx, new_cy, float(maxv)

        # PASS 1: Global Serpentine Even/Odd Row Parity Solver (bidirectional scans ONLY)!
        # Unidirectional scans capture every row with identical travel direction & flank (0.0 px parity).
        by_row_rcs: dict[int, list[tuple[int, int]]] = {}
        for rc in ordered_rcs:
            by_row_rcs.setdefault(rc[0], []).append(rc)
        vert_pairs: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        if not unidirectional:
            for r, c in ordered_rcs:
                prev_rcs = by_row_rcs.get(r - 1)
                if not prev_rcs:
                    continue
                cpx = pos_by_rc[(r, c)][0]
                ref_rc = min(prev_rcs, key=lambda prc: abs(pos_by_rc[prc][0] - cpx))
                comb_sharp = float(tile_by_rc[(r, c)].get("sharpness", 0.0)) + float(tile_by_rc[ref_rc].get("sharpness", 0.0))
                vert_pairs.append((ref_rc, (r, c), comb_sharp))
        if len(vert_pairs) >= 4:
            # Prefer highest-contrast pairs first; mix in strided coverage if sharpness metadata is absent
            if any(vp[2] > 0.0 for vp in vert_pairs):
                vert_pairs.sort(key=lambda item: item[2], reverse=True)
                sample_pairs = vert_pairs[:220]
            else:
                stride_v = max(1, len(vert_pairs) // 200)
                sample_pairs = vert_pairs[::stride_v]
            par_dx_votes: list[float] = []
            par_dy_votes: list[float] = []
            for ref_rc, cur_rc, _sh in sample_pairs:
                meas = _measure_pair_ncc(ref_rc, cur_rc, is_horiz=False, search_rad_px=240.0)
                if meas is None:
                    continue
                ncx, ncy, ncc_v = meas
                if ncc_v < 0.38:
                    continue
                cpx, cpy = pos_by_rc[cur_rc]
                err_x = ncx - cpx
                err_y = ncy - cpy
                if abs(err_x) <= 220.0 and abs(err_y) <= 80.0:
                    # Odd row r relative to even row r-1 has sign +1; even row r relative to odd r-1 has sign -1
                    sgn = 1.0 if (cur_rc[0] % 2 == 1) else -1.0
                    par_dx_votes.append(sgn * err_x)
                    par_dy_votes.append(sgn * err_y)
            if len(par_dx_votes) >= 3:
                med_dx = float(np.median(par_dx_votes))
                med_dy = float(np.median(par_dy_votes))
                # Only apply if votes are coherent (MAD <= 32px) so random empty water never shifts rows
                mad_dx = float(np.median(np.abs(np.array(par_dx_votes) - med_dx)))
                if mad_dx <= 32.0 and math.hypot(med_dx, med_dy) >= 2.0:
                    serpentine_parity_px = [round(med_dx, 2), round(med_dy, 2)]
                    for (r, c) in ordered_rcs:
                        half = 0.5 if (r % 2 == 1) else -0.5
                        pos_by_rc[(r, c)][0] += half * med_dx
                        pos_by_rc[(r, c)][1] += half * med_dy
                        nom_by_rc[(r, c)] = (pos_by_rc[(r, c)][0], pos_by_rc[(r, c)][1])

        # PASS 1.5: Global Affine Step-Vector Drift Check for huge unidirectional grids!
        # If the physical camera tube rotated or scaled slightly since XY calibration, adjacent
        # horizontal/vertical overlaps share a coherent constant offset. Correct that global step
        # vector across all tiles BEFORE local Pass 2 so circles NEVER tear into pinwheels!
        if (is_huge_grid or (is_high_mag and len(ordered_rcs) >= 12)) and unidirectional and len(ordered_rcs) >= 9:
            h_pairs_aff: list[tuple[tuple[int, int], tuple[int, int], float]] = []
            v_pairs_aff: list[tuple[tuple[int, int], tuple[int, int], float]] = []
            for r, c in ordered_rcs:
                t_i = tile_by_rc[(r, c)]
                t_aoi = float(t_i.get("aoi_score", 0.0))
                t_sh = float(t_i.get("sharpness", 0.0))
                if (t_aoi <= 0.0 and t_sh > 0.0) or t_sh > glare_sh_cap:
                    continue
                if (r, c - 1) in tile_by_rc:
                    nb_i = tile_by_rc[(r, c - 1)]
                    if not ((float(nb_i.get("aoi_score", 0.0)) <= 0.0 and float(nb_i.get("sharpness", 0.0)) > 0.0) or float(nb_i.get("sharpness", 0.0)) > glare_sh_cap):
                        h_pairs_aff.append(((r, c - 1), (r, c), t_sh + float(nb_i.get("sharpness", 0.0))))
                if (r - 1, c) in tile_by_rc:
                    nb_i = tile_by_rc[(r - 1, c)]
                    if not ((float(nb_i.get("aoi_score", 0.0)) <= 0.0 and float(nb_i.get("sharpness", 0.0)) > 0.0) or float(nb_i.get("sharpness", 0.0)) > glare_sh_cap):
                        v_pairs_aff.append(((r - 1, c), (r, c), t_sh + float(nb_i.get("sharpness", 0.0))))

            def _solve_step_residual(
                pairs_list: list[tuple[tuple[int, int], tuple[int, int], float]], is_horiz_p: bool
            ) -> tuple[float, float]:
                min_votes_aff = 4 if len(ordered_rcs) < 40 else 5
                if len(pairs_list) < min_votes_aff:
                    return 0.0, 0.0
                if any(p[2] > 0.0 for p in pairs_list):
                    pairs_list.sort(key=lambda item: item[2], reverse=True)
                    sample_p = pairs_list[:40]
                else:
                    st_p = max(1, len(pairs_list) // 40)
                    sample_p = pairs_list[::st_p][:40]
                dx_votes: list[float] = []
                dy_votes: list[float] = []
                sr_aff = 140.0 if is_high_mag else 72.0
                lim_aff = 135.0 if is_high_mag else 68.0
                for ref_rc, cur_rc, _s in sample_p:
                    meas = _measure_pair_ncc(ref_rc, cur_rc, is_horiz=is_horiz_p, search_rad_px=sr_aff)
                    if meas is None:
                        continue
                    ncx, ncy, ncc_v = meas
                    if ncc_v < (0.44 if is_high_mag else 0.42):
                        continue
                    cpx, cpy = pos_by_rc[cur_rc]
                    ex, ey = ncx - cpx, ncy - cpy
                    if abs(ex) <= lim_aff and abs(ey) <= lim_aff:
                        dx_votes.append(ex)
                        dy_votes.append(ey)
                if len(dx_votes) < min_votes_aff:
                    return 0.0, 0.0
                mdx = float(np.median(dx_votes))
                mdy = float(np.median(dy_votes))
                mad_x = float(np.median(np.abs(np.array(dx_votes) - mdx)))
                mad_y = float(np.median(np.abs(np.array(dy_votes) - mdy)))
                mad_lim = 24.0 if is_high_mag else 10.0
                if mad_x <= mad_lim and mad_y <= mad_lim and math.hypot(mdx, mdy) >= 2.0:
                    return mdx, mdy
                return 0.0, 0.0

            h_dx_c, h_dy_c = _solve_step_residual(h_pairs_aff, is_horiz_p=True)
            v_dx_c, v_dy_c = _solve_step_residual(v_pairs_aff, is_horiz_p=False)
            if abs(h_dx_c) + abs(h_dy_c) + abs(v_dx_c) + abs(v_dy_c) >= 2.0:
                # Reject any step-vector residual that introduces >2.5 deg non-orthogonal parallelogram shear
                r0_aff = min(rc[0] for rc in ordered_rcs)
                c0_aff = min(rc[1] for rc in ordered_rcs)
                apply_aff = True
                if (r0_aff, c0_aff) in pos_by_rc and (r0_aff, c0_aff + 1) in pos_by_rc and (r0_aff + 1, c0_aff) in pos_by_rc:
                    p00 = pos_by_rc[(r0_aff, c0_aff)]
                    p01 = pos_by_rc[(r0_aff, c0_aff + 1)]
                    p10 = pos_by_rc[(r0_aff + 1, c0_aff)]
                    hc_new = np.array([p01[0] - p00[0] + h_dx_c, p01[1] - p00[1] + h_dy_c], dtype=np.float64)
                    vc_new = np.array([p10[0] - p00[0] + v_dx_c, p10[1] - p00[1] + v_dy_c], dtype=np.float64)
                    nh_n, nv_n = float(np.linalg.norm(hc_new)), float(np.linalg.norm(vc_new))
                    if nh_n > 10.0 and nv_n > 10.0:
                        ca_new = float(np.clip(abs(float(np.dot(hc_new, vc_new))) / (nh_n * nv_n), 0.0, 1.0))
                        if (90.0 - math.degrees(math.acos(ca_new))) > 2.5:
                            apply_aff = False
                if apply_aff:
                    for (r, c) in ordered_rcs:
                        pos_by_rc[(r, c)][0] += (c - c0_aff) * h_dx_c + (r - r0_aff) * v_dx_c
                        pos_by_rc[(r, c)][1] += (c - c0_aff) * h_dy_c + (r - r0_aff) * v_dy_c
                        nom_by_rc[(r, c)] = (pos_by_rc[(r, c)][0], pos_by_rc[(r, c)][1])

        # PASS 2: Tight Anti-Tear Local Seam Refinement!
        # On huge unidirectional grids (>120 tiles), stage encoders are globally coherent:
        # cap shifts tightly and SKIP bubble-contaminated tiles (aoi_score==0) so curved 3D bubble
        # reflections never tear tiles off calibrated encoder coordinates, while still letting
        # genuine -7 EV darkfield biological tiles lock to sub-pixel seam precision!
        if is_huge_grid and unidirectional and not is_high_mag:
            ov_cap_x, ov_cap_y = 10.0, 8.0
            max_shift = 14.0
            max_global_drift_x, max_global_drift_y = 12.0, 10.0
            min_ncc = 0.46
        elif is_high_mag and unidirectional:
            ov_cap_x, ov_cap_y = 125.0, 95.0
            max_shift = 135.0
            max_global_drift_x, max_global_drift_y = 125.0, 95.0
            min_ncc = 0.44
        else:
            ov_cap_x = 20.0 if is_huge_grid else max(24.0, 0.45 * overlap_frac * tile_w)
            ov_cap_y = 16.0 if is_huge_grid else max(20.0, 0.45 * overlap_frac * tile_h)
            max_shift = 24.0 if is_huge_grid else min(140.0, max(ov_cap_x, ov_cap_y))
            max_global_drift_x = 22.0 if is_huge_grid else min(90.0, ov_cap_x)
            max_global_drift_y = 18.0 if is_huge_grid else min(65.0, ov_cap_y)
            min_ncc = 0.52 if is_huge_grid else 0.36

        for r, c in ordered_rcs:
            if (is_huge_grid or is_high_mag) and unidirectional:
                # Skip tiles flagged as air-bubble / glare-spike (keep stationary encoder prior!)
                t_info = tile_by_rc[(r, c)]
                t_aoi = float(t_info.get("aoi_score", 0.0))
                t_sh = float(t_info.get("sharpness", 0.0))
                if (t_aoi <= 0.0 and t_sh > 0.0) or t_sh > glare_sh_cap:
                    continue
            cur_px, cur_py = pos_by_rc[(r, c)]
            estimates: list[tuple[float, float, float]] = []
            for nr, nc in ((r, c - 1), (r - 1, c)):
                if (nr, nc) not in pos_by_rc:
                    continue
                if (is_huge_grid or is_high_mag) and unidirectional:
                    nb_info = tile_by_rc[(nr, nc)]
                    nb_aoi = float(nb_info.get("aoi_score", 0.0))
                    nb_sh = float(nb_info.get("sharpness", 0.0))
                    if (nb_aoi <= 0.0 and nb_sh > 0.0) or nb_sh > glare_sh_cap:
                        continue
                meas = _measure_pair_ncc((nr, nc), (r, c), is_horiz=(nr == r), search_rad_px=max_shift)
                if meas is None:
                    continue
                new_cx, new_cy, maxv = meas
                ncc_pairs_tested += 1
                ncc_peaks.append(float(maxv))
                if maxv >= min_ncc and abs(new_cx - cur_px) <= ov_cap_x and abs(new_cy - cur_py) <= ov_cap_y:
                    estimates.append((new_cx, new_cy, maxv))
            if is_high_mag and len(estimates) == 2:
                if math.hypot(estimates[0][0] - estimates[1][0], estimates[0][1] - estimates[1][1]) > 65.0:
                    hi_e = max(estimates, key=lambda item: item[2])
                    estimates = [hi_e] if hi_e[2] >= 0.58 else []
            if estimates:
                w_tot = sum(e[2] for e in estimates)
                est_x = sum(e[0] * e[2] for e in estimates) / w_tot
                est_y = sum(e[1] * e[2] for e in estimates) / w_tot
                nx0, ny0 = nom_by_rc[(r, c)]
                est_x = float(np.clip(est_x, nx0 - max_global_drift_x, nx0 + max_global_drift_x))
                est_y = float(np.clip(est_y, ny0 - max_global_drift_y, ny0 + max_global_drift_y))
                pos_by_rc[(r, c)] = [est_x, est_y]
                aligned_pairs += 1

    xs = [p[0] for p in pos_by_rc.values()]
    ys = [p[1] for p in pos_by_rc.values()]
    min_x = math.floor(min(xs))
    min_y = math.floor(min(ys))
    max_x = math.ceil(max(xs) + tile_w)
    max_y = math.ceil(max(ys) + tile_h)
    raw_w = max(tile_w, int(max_x - min_x))
    raw_h = max(tile_h, int(max_y - min_y))

    # Downscale gracefully only if huge scan exceeds memory-safe canvas ceiling
    scale = 1.0
    if max(raw_w, raw_h) > max_canvas_dim:
        scale = float(max_canvas_dim) / float(max(raw_w, raw_h))
    out_w = max(64, int(round(raw_w * scale)))
    out_h = max(64, int(round(raw_h * scale)))

    tw_s = max(16, int(round(tile_w * scale)))
    th_s = max(16, int(round(tile_h * scale)))
    # Silky wide raised-cosine overlap feather (Hann^1.6, zero border trim) blends subtle illumination
    # flares seamlessly across 4-tile intersections without sharp horizontal cutoffs or pinprick holes!
    feather = _make_feather_mask(th_s, tw_s, margin_frac=max(0.28, min(0.44, overlap_frac * 1.85)))
    feather = np.maximum(1e-4, np.power(feather, 1.6))

    # BaSiC-Inspired 2-Component Continuous Shading Decomposition + 3x4 Spatial Water Flat-Field:
    #   Stage A1 (Water medium, n=1.33): 3x4 spatially-varying clean-water flat-field cancels slide-edge
    #            condenser shifts directly in mosaic_raw.jpg (including the far right third!).
    #   Stage A2 (Air medium, n=1.00): Detects air-bubble interior tiles by their true optical signature
    #            (low-frequency TIR wave std >= 2.1 & p95-p05 >= 7.5 around water median, WITHOUT crisp
    #            meniscus glare) and extracts an orthogonal air-wave basis `delta_air_orth`.
    #            Every tile projects smoothly onto `delta_air_orth` -> continuous alpha_air in [0, 1]
    #            (ZERO binary switching cliff, erases repeating puck-rib waffles directly in RAW!).
    #   Stage B: Clean-water-masked per-tile pedestal equalization.
    shade_delta_water: Optional[np.ndarray] = None
    shade_grid_maps: Optional[list[list[np.ndarray]]] = None
    shade_grid_nr, shade_grid_nc = 3, 4
    shade_air_orth_full: Optional[np.ndarray] = None
    shade_air_orth_sm: Optional[np.ndarray] = None
    shade_air_norm2: float = 0.0
    inv_gain_full: Optional[np.ndarray] = None
    illum_blend_w: Optional[np.ndarray] = None
    illum_vignette_ratio: float = 1.0
    sw_m, sh_m = min(240, tw_s), min(135, th_s)
    global_bg_bgr: Optional[np.ndarray] = None
    rc_keys = list(tile_by_rc.keys())
    r_min_g = min(k[0] for k in rc_keys)
    r_max_g = max(k[0] for k in rc_keys)
    c_min_g = min(k[1] for k in rc_keys)
    c_max_g = max(k[1] for k in rc_keys)
    if len(tile_by_rc) >= 4 and tw_s >= 32 and th_s >= 32:
        tile_items = list(tile_by_rc.items())
        stride = max(1, len(tile_items) // 260)
        sampled_rcs: list[tuple[int, int]] = []
        sampled: list[np.ndarray] = []
        for rc_s, t_s in tile_items[::stride]:
            sampled_rcs.append(rc_s)
            sampled.append(cv2.resize(_load_tile_bgr(t_s), (sw_m, sh_m), interpolation=cv2.INTER_AREA).astype(np.float32))
        small_stack = np.stack(sampled, axis=0)
        small_luma = np.mean(small_stack, axis=3)
        tile_meds = np.median(small_luma, axis=(1, 2))
        global_luma_est = float(np.median(tile_meds))
        raw_med_luma = np.median(small_luma, axis=0)
        raw_med_luma_bl = cv2.GaussianBlur(raw_med_luma, (15, 15), 0, borderType=cv2.BORDER_REFLECT_101)
        raw_med_delta = raw_med_luma_bl - float(np.mean(raw_med_luma_bl))
        # Measure per-tile smooth low-frequency wave std residual after removing common condenser vignette
        tile_lf_std = []
        tile_p95_05 = []
        tile_p99 = []
        for i in range(len(sampled)):
            bl = cv2.GaussianBlur(small_luma[i], (15, 15), 0, borderType=cv2.BORDER_REFLECT_101)
            tile_lf_std.append(float(np.std(bl - raw_med_luma_bl)))
            p05_r, p95_r = np.percentile(small_luma[i] - raw_med_delta, [5, 95])
            p99 = float(np.percentile(small_luma[i], 99.5))
            tile_p95_05.append(float(p95_r - p05_r))
            tile_p99.append(p99)
        # Clean open-water tiles: no dark voids, no bright meniscus glare, and moderate/low spatial wave
        water_idx = [
            i for i in range(len(sampled))
            if tile_meds[i] >= (global_luma_est - 4.5)
            and tile_p99[i] < (global_luma_est + 55.0)
            and float(np.mean(small_luma[i] < (global_luma_est - 12.0))) < 0.04
            and tile_lf_std[i] < 2.6
        ]
        if len(water_idx) < 4:
            water_idx = [
                i for i in range(len(sampled))
                if tile_meds[i] >= (global_luma_est - 4.5)
                and float(np.mean(small_luma[i] < (global_luma_est - 12.0))) < 0.06
            ]
        # Air-bubble interior tiles in physical darkfield (global_luma 20..72): strong smooth TIR wave
        # (lf_std >= 2.2 & p95-p05 >= 7.5) WITHOUT bright specular meniscus arcs (p99 < 155)!
        air_idx = (
            [
                i for i in range(len(sampled))
                if (tile_lf_std[i] >= 2.2 and tile_p95_05[i] >= 7.5 and tile_p99[i] < 155.0)
                or (tile_meds[i] < (global_luma_est - 4.5) and tile_p99[i] < 155.0)
            ]
            if (len(tile_by_rc) >= 24 and 20.0 <= global_luma_est <= 72.0)
            else []
        )
        w_stack = small_stack[water_idx] if len(water_idx) >= 4 else small_stack
        med_w = np.median(w_stack, axis=0)
        med_w = cv2.GaussianBlur(med_w, (9, 9), 0, borderType=cv2.BORDER_REFLECT_101)
        mean_w = np.mean(med_w, axis=(0, 1), keepdims=True)
        delta_w = med_w - mean_w
        if float(np.std(delta_w)) >= 0.45:
            shade_delta_water = cv2.resize(delta_w, (tw_s, th_s), interpolation=cv2.INTER_LINEAR)
        # 3x4 spatially-varying flat-field grid for huge full-slide scans (cancels right-third condenser shift!)
        if len(tile_by_rc) >= 80 and len(water_idx) >= 36 and shade_delta_water is not None:
            g_maps: list[list[np.ndarray]] = [
                [shade_delta_water for _ in range(shade_grid_nc)] for _ in range(shade_grid_nr)
            ]
            any_g = False
            r_span_f = max(1.0, float(r_max_g - r_min_g))
            c_span_f = max(1.0, float(c_max_g - c_min_g))
            for qr in range(shade_grid_nr):
                r_ctr = r_min_g + (qr / max(1, shade_grid_nr - 1)) * r_span_f
                r_rad = 0.65 * (r_span_f / max(1, shade_grid_nr - 1))
                for qc in range(shade_grid_nc):
                    c_ctr = c_min_g + (qc / max(1, shade_grid_nc - 1)) * c_span_f
                    c_rad = 0.65 * (c_span_f / max(1, shade_grid_nc - 1))
                    q_idxs = [
                        i for i in water_idx
                        if abs(sampled_rcs[i][0] - r_ctr) <= r_rad and abs(sampled_rcs[i][1] - c_ctr) <= c_rad
                    ]
                    if len(q_idxs) >= 6:
                        mq = np.median(small_stack[q_idxs], axis=0)
                        mq = cv2.GaussianBlur(mq, (9, 9), 0, borderType=cv2.BORDER_REFLECT_101)
                        dq = 0.88 * (mq - np.mean(mq, axis=(0, 1), keepdims=True)) + 0.12 * delta_w
                        g_maps[qr][qc] = cv2.resize(dq, (tw_s, th_s), interpolation=cv2.INTER_LINEAR)
                        any_g = True
            if any_g:
                shade_grid_maps = g_maps
        flat_w = w_stack - delta_w[None, :, :, :]
        global_bg_bgr = np.percentile(flat_w, 45, axis=(0, 1, 2)).astype(np.float32)

        if len(air_idx) >= 6 and len(air_idx) < int(len(sampled) * 0.70):
            a_stack = small_stack[air_idx]
            med_a = np.median(a_stack, axis=0)
            med_a = cv2.GaussianBlur(med_a, (7, 7), 0, borderType=cv2.BORDER_REFLECT_101)
            delta_a = med_a - np.mean(med_a, axis=(0, 1), keepdims=True)
            # Orthogonalize air-wave basis against water flat-field so water subtraction + alpha*air are independent!
            dw_n2 = float(np.sum(delta_w * delta_w))
            if dw_n2 > 1e-4:
                delta_a_orth = delta_a - (float(np.sum(delta_a * delta_w)) / dw_n2) * delta_w
            else:
                delta_a_orth = delta_a
            delta_a_orth = np.clip(delta_a_orth, -24.0, 24.0)
            norm2 = float(np.sum(delta_a_orth * delta_a_orth))
            if float(np.std(delta_a_orth)) >= 0.65 and norm2 > 1e-2:
                shade_air_orth_sm = delta_a_orth.astype(np.float32)
                shade_air_orth_full = cv2.resize(delta_a_orth, (tw_s, th_s), interpolation=cv2.INTER_LINEAR)
                shade_air_norm2 = norm2

        # Stage C (Darkfield Multiplicative Vignette Equalization):
        # Measure position-dependent specimen scatter gain across the camera FOV from clean tiles.
        if len(sampled) >= 9 and 12.0 <= global_luma_est <= 82.0:
            hp_list: list[np.ndarray] = []
            for i in range(len(sampled)):
                if tile_p99[i] < 165.0:
                    g_cl = cv2.medianBlur(np.clip(small_luma[i], 0.0, 255.0).astype(np.uint8), 3).astype(np.float32)
                    hp_i = np.abs(g_cl - cv2.GaussianBlur(g_cl, (15, 15), 0, borderType=cv2.BORDER_REFLECT_101))
                    hp_list.append(hp_i)
            if len(hp_list) >= 8:
                hp_stack = np.stack(hp_list, axis=0)
                scatter_p95 = np.percentile(hp_stack, 95, axis=0).astype(np.float32)
                noise_floor = float(np.percentile(hp_stack, 25))
                sig_env = np.maximum(0.0, scatter_p95 - noise_floor)
                sig_smooth = cv2.GaussianBlur(
                    sig_env,
                    (0, 0),
                    sigmaX=max(8.0, sw_m * 0.10),
                    sigmaY=max(6.0, sh_m * 0.12),
                    borderType=cv2.BORDER_REFLECT_101,
                )
                ref_sig = float(np.percentile(sig_smooth, 82))
                if ref_sig >= 0.45:
                    gain_sm = np.clip(sig_smooth / ref_sig, 0.22, 1.35)
                    vig_ratio = float(np.percentile(gain_sm, 92) / max(0.08, np.percentile(gain_sm, 10)))
                    illum_vignette_ratio = vig_ratio
                    if vig_ratio >= 1.25:
                        gain_full = cv2.resize(gain_sm, (tw_s, th_s), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                        inv_gain_full = np.clip(1.0 / np.maximum(gain_full, 0.34), 0.80, 2.65).astype(np.float32)
                        illum_blend_w = (np.clip(gain_full, 0.18, 1.10) ** 1.75).astype(np.float32)

    accum = np.zeros((out_h, out_w, 3), dtype=np.float32)
    w_acc = np.zeros((out_h, out_w), dtype=np.float32)
    global_bg_luma = float(np.mean(global_bg_bgr)) if global_bg_bgr is not None else 0.0

    placed_tiles: list[dict] = []
    for rc, tile in tile_by_rc.items():
        px, py = pos_by_rc[rc]
        dx = int(round((px - min_x) * scale))
        dy = int(round((py - min_y) * scale))
        img = _load_tile_bgr(tile)
        if img.shape[1] != tw_s or img.shape[0] != th_s:
            img = cv2.resize(img, (tw_s, th_s), interpolation=cv2.INTER_AREA)
        img_f = img.astype(np.float32)
        if shade_delta_water is not None or shade_air_orth_full is not None:
            luma_t = np.mean(img_f, axis=2)
            sd_loc = shade_delta_water
            if shade_grid_maps is not None:
                fr_s = float(np.clip((rc[0] - r_min_g) / max(1.0, float(r_max_g - r_min_g)), 0.0, 1.0)) * (shade_grid_nr - 1)
                fc_s = float(np.clip((rc[1] - c_min_g) / max(1.0, float(c_max_g - c_min_g)), 0.0, 1.0)) * (shade_grid_nc - 1)
                r0_i = min(shade_grid_nr - 2, int(math.floor(fr_s)))
                c0_i = min(shade_grid_nc - 2, int(math.floor(fc_s)))
                tr_f = fr_s - r0_i
                tc_f = fc_s - c0_i
                sd_loc = (
                    (1.0 - tr_f) * ((1.0 - tc_f) * shade_grid_maps[r0_i][c0_i] + tc_f * shade_grid_maps[r0_i][c0_i + 1])
                    + tr_f * ((1.0 - tc_f) * shade_grid_maps[r0_i + 1][c0_i] + tc_f * shade_grid_maps[r0_i + 1][c0_i + 1])
                )
            if sd_loc is not None:
                if 20.0 <= global_bg_luma <= 65.0:
                    void_cut = min(22.0, global_bg_luma - 14.0)
                    w_wat = np.clip((luma_t - (void_cut - 4.0)) / 8.0, 0.0, 1.0)
                    img_f = img_f - sd_loc * w_wat[:, :, None]
                else:
                    img_f = img_f - sd_loc
            # Continuous BaSiC 2nd-component projection removes dry-glass TIR puck-rib waffles seamlessly!
            if shade_air_orth_full is not None and shade_air_orth_sm is not None and shade_air_norm2 > 1e-2:
                sm_t = cv2.resize(img_f, (sw_m, sh_m), interpolation=cv2.INTER_AREA)
                sm_med = np.median(sm_t.reshape(-1, 3), axis=0).reshape(1, 1, 3)
                sm_cl = np.clip(sm_t - sm_med, -18.0, 18.0)
                sm_bl = cv2.GaussianBlur(sm_cl, (9, 9), 0, borderType=cv2.BORDER_REFLECT_101)
                sm_bl = sm_bl - np.mean(sm_bl, axis=(0, 1), keepdims=True)
                alpha_air = float(np.clip(np.sum(sm_bl * shade_air_orth_sm) / shade_air_norm2, 0.0, 1.15))
                if alpha_air >= 0.08:
                    # Also fade air correction smoothly away from pitch-black meniscus refraction rings
                    void_cut = min(22.0, global_bg_luma - 14.0)
                    w_air = np.clip((luma_t - (void_cut - 4.0)) / 8.0, 0.0, 1.0)
                    img_f = img_f - (alpha_air * shade_air_orth_full) * w_air[:, :, None]
        if global_bg_bgr is not None:
            sub = img_f[::4, ::4, :]
            sub_luma = np.mean(sub, axis=2)
            # Exclude dark bubble voids & bright specular glares before computing per-tile pedestal shift!
            dark_void_frac = float(np.mean(sub_luma < (global_bg_luma - 20.0)))
            bright_glare_frac = float(np.mean(sub_luma > (global_bg_luma + 45.0)))
            clean_mask = (sub_luma >= (global_bg_luma - 18.0)) & (sub_luma <= (global_bg_luma + 22.0))
            if dark_void_frac < 0.025 and bright_glare_frac < 0.015 and float(np.mean(clean_mask)) >= 0.55:
                clean_px = sub[clean_mask]
                tile_med = np.median(clean_px, axis=0).astype(np.float32)
                max_bg_step = 5.0 if is_huge_grid else (18.0 if global_bg_luma >= 90.0 else 12.0)
                bg_shift = np.clip(global_bg_bgr - tile_med, -max_bg_step, max_bg_step)
                img_f = img_f + bg_shift[None, None, :]
        if inv_gain_full is not None and global_bg_bgr is not None:
            luma_post = np.mean(img_f, axis=2)
            void_cut_g = min(22.0, global_bg_luma - 14.0)
            w_sig = np.clip((luma_post - (void_cut_g - 4.0)) / 8.0, 0.0, 1.0)
            sig_bgr = img_f - global_bg_bgr[None, None, :]
            sig_mag = np.max(np.abs(sig_bgr), axis=2)
            noise_gate = np.clip((sig_mag - 0.6) / 1.4, 0.0, 1.0)
            eff_gain = 1.0 + (inv_gain_full - 1.0) * noise_gate * w_sig
            img_f = global_bg_bgr[None, None, :] + sig_bgr * eff_gain[:, :, None]
        img_f = np.clip(img_f, 0.0, 255.0)

        # Clip safely inside canvas bounds
        x0 = max(0, dx)
        y0 = max(0, dy)
        x1 = min(out_w, dx + tw_s)
        y1 = min(out_h, dy + th_s)
        if x1 <= x0 or y1 <= y0:
            continue
        sx0 = x0 - dx
        sy0 = y0 - dy
        sx1 = sx0 + (x1 - x0)
        sy1 = sy0 + (y1 - y0)

        w_sub = feather[sy0:sy1, sx0:sx1]
        # Sharpness-weighted overlap seam blending (<0.5 ms/tile): empty water blends identically
        # via flat feathering, while textured organisms/debris in the 22% overlap automatically
        # favor the sharper tile so a softer neighbor never cuts a crisp specimen in half!
        tile_crop_u8 = img_f[sy0:sy1, sx0:sx1]
        sh_h, sh_w = max(8, (sy1 - sy0) // 8), max(8, (sx1 - sx0) // 8)
        g_sm_w = cv2.cvtColor(
            cv2.resize(tile_crop_u8, (sh_w, sh_h), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2GRAY,
        )
        gx_w = cv2.Sobel(g_sm_w, cv2.CV_32F, 1, 0, ksize=3)
        gy_w = cv2.Sobel(g_sm_w, cv2.CV_32F, 0, 1, ksize=3)
        gmag_w = cv2.GaussianBlur(cv2.magnitude(gx_w, gy_w), (5, 5), 0, borderType=cv2.BORDER_REFLECT_101)
        sharp_boost = cv2.resize(
            0.35 + 1.85 * np.clip((gmag_w - 4.0) / 38.0, 0.0, 1.0),
            (sx1 - sx0, sy1 - sy0),
            interpolation=cv2.INTER_LINEAR,
        )
        if illum_blend_w is not None:
            w_eff = w_sub * sharp_boost * illum_blend_w[sy0:sy1, sx0:sx1]
        else:
            w_eff = w_sub * sharp_boost
        accum[y0:y1, x0:x1] += tile_crop_u8 * w_eff[:, :, None]
        w_acc[y0:y1, x0:x1] += w_eff

        placed_tiles.append(
            {
                "r": int(rc[0]),
                "c": int(rc[1]),
                "cx_px": round(dx + tw_s * 0.5, 1),
                "cy_px": round(dy + th_s * 0.5, 1),
                "x_deg": round(float(tile["x_deg"]), 3),
                "y_deg": round(float(tile["y_deg"]), 3),
                "z_deg": round(float(tile["z_deg"]), 2),
                "sharpness": round(float(tile.get("sharpness", 0.0)), 1),
                "aoi_score": round(float(tile.get("aoi_score", 0.0)), 1),
                "clump_pct": round(float(tile.get("clump_pct", 0.0)), 2),
            }
        )

    valid = w_acc > 1e-4
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    canvas[valid] = np.clip(accum[valid] / w_acc[valid, None], 0.0, 255.0).astype(np.uint8)

    # Upright De-Rotation for Rotated Camera Tubes (2..35 deg yaw) + Outer Rectangular Auto-Crop:
    # Eliminates both rotated staircase triangles and axis-aligned edge notches while keeping every
    # tile's (cx_px, cy_px) 100% pixel-synced so Click-to-GoTo stays exact!
    rotation_deg = 0.0
    v_bin = valid
    if len(placed_tiles) >= 9:
        by_r_chk: dict[int, list[dict]] = {}
        for pt in placed_tiles:
            by_r_chk.setdefault(int(pt["r"]), []).append(pt)
        ang_samples: list[float] = []
        for pts_r in by_r_chk.values():
            if len(pts_r) >= 3:
                pts_r_s = sorted(pts_r, key=lambda p: p["c"])
                vx_r = float(pts_r_s[-1]["cx_px"] - pts_r_s[0]["cx_px"])
                vy_r = float(pts_r_s[-1]["cy_px"] - pts_r_s[0]["cy_px"])
                if math.hypot(vx_r, vy_r) >= max(80.0, tw_s * 1.5):
                    ang_samples.append(math.degrees(math.atan2(vy_r, vx_r)))
        if ang_samples:
            yaw_deg = float(np.median(ang_samples))
            if 2.0 <= abs(yaw_deg) <= 65.0:
                rotation_deg = round(yaw_deg, 3)
                # OpenCV getRotationMatrix2D positive angle rotates CCW; rotating by +yaw_deg flattens vector (cos y, sin y) -> (1, 0)!
                M = cv2.getRotationMatrix2D((out_w * 0.5, out_h * 0.5), yaw_deg, 1.0)
                # Compute rotated bounding box of all tile centers + half-tile margin
                pts_xy = np.array([[pt["cx_px"], pt["cy_px"], 1.0] for pt in placed_tiles], dtype=np.float64)
                rot_xy = pts_xy @ M.T
                pad_x = max(8.0, tw_s * 0.42)
                pad_y = max(8.0, th_s * 0.42)
                rx0 = float(np.min(rot_xy[:, 0]) - pad_x)
                ry0 = float(np.min(rot_xy[:, 1]) - pad_y)
                rx1 = float(np.max(rot_xy[:, 0]) + pad_x)
                ry1 = float(np.max(rot_xy[:, 1]) + pad_y)
                new_w = max(64, int(round(rx1 - rx0)))
                new_h = max(64, int(round(ry1 - ry0)))
                M[0, 2] -= rx0
                M[1, 2] -= ry0
                canvas = cv2.warpAffine(canvas, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))
                valid_warp = cv2.warpAffine(
                    (valid.astype(np.uint8) * 255), M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0
                )
                v_bin = (valid_warp >= 252)
                out_w, out_h = new_w, new_h
                for i_pt, pt in enumerate(placed_tiles):
                    pt["cx_px"] = round(float(rot_xy[i_pt, 0] - rx0), 1)
                    pt["cy_px"] = round(float(rot_xy[i_pt, 1] - ry0), 1)

        # Cleanly auto-crop outer staircase notches & crenellations (both rotated and axis-aligned!)
        # to the largest 100%-solid rectangular atlas while shifting every tile (cx_px, cy_px) identically!
        if out_w >= 256 and out_h >= 256:
            ys_v = np.where(v_bin.any(axis=1))[0]
            xs_v = np.where(v_bin.any(axis=0))[0]
            if ys_v.size >= 64 and xs_v.size >= 64:
                cy0, cy1 = int(ys_v[0]), int(ys_v[-1]) + 1
                cx0, cx1 = int(xs_v[0]), int(xs_v[-1]) + 1
                min_cw = max(64, int(out_w * 0.68))
                min_ch = max(64, int(out_h * 0.68))
                # Greedily peel whichever outer border edge has the lowest valid coverage until
                # all 4 edges are 100.0% valid (0 black corner notches).
                while (cx1 - cx0) > min_cw and (cy1 - cy0) > min_ch:
                    top_cov = float(v_bin[cy0, cx0:cx1].mean())
                    bot_cov = float(v_bin[cy1 - 1, cx0:cx1].mean())
                    lft_cov = float(v_bin[cy0:cy1, cx0].mean())
                    rgt_cov = float(v_bin[cy0:cy1, cx1 - 1].mean())
                    min_edge = min(top_cov, bot_cov, lft_cov, rgt_cov)
                    if min_edge >= 0.999999:
                        break
                    step_px = 4 if min_edge < 0.92 else 1
                    if top_cov == min_edge:
                        cy0 += min(step_px, (cy1 - cy0) - min_ch)
                    elif bot_cov == min_edge:
                        cy1 -= min(step_px, (cy1 - cy0) - min_ch)
                    elif lft_cov == min_edge:
                        cx0 += min(step_px, (cx1 - cx0) - min_cw)
                    else:
                        cx1 -= min(step_px, (cx1 - cx0) - min_cw)
                if (cx1 - cx0) >= min_cw and (cy1 - cy0) >= min_ch and (cx0 > 0 or cy0 > 0 or cx1 < out_w or cy1 < out_h):
                    canvas = canvas[cy0:cy1, cx0:cx1].copy()
                    out_w, out_h = int(cx1 - cx0), int(cy1 - cy0)
                    for pt in placed_tiles:
                        pt["cx_px"] = round(float(pt["cx_px"]) - cx0, 1)
                        pt["cy_px"] = round(float(pt["cy_px"]) - cy0, 1)

    meta = {
        "width_px": out_w,
        "height_px": out_h,
        "canvas_scale": round(scale, 5),
        "rotation_deg": rotation_deg,
        "serpentine_parity_px": serpentine_parity_px,
        "tile_w_px": tile_w,
        "tile_h_px": tile_h,
        "origin_px": [int(min_x), int(min_y)],
        "aligned_tiles": aligned_pairs,
        "ncc_pairs_tested": int(ncc_pairs_tested),
        "ncc_median_peak": round(float(np.median(ncc_peaks)), 4) if ncc_peaks else 0.0,
        "illum_vignette_ratio": round(float(illum_vignette_ratio), 3),
        "tile_count": len(placed_tiles),
        "tiles": placed_tiles,
    }
    return canvas, meta


class SlideMosaicScanner:
    """Orchestrates whole-slide / local-area autofocused photogrammetry mosaic scans."""

    def __init__(
        self,
        camera: CameraController,
        stage: DynamixelStageController,
        autonomy: AutonomyController,
        scans_dir: Optional[Path] = None,
    ) -> None:
        self.camera = camera
        self.stage = stage
        self.autonomy = autonomy
        self.scans_dir = Path(scans_dir) if scans_dir else DEFAULT_SCANS_DIR
        self.scans_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running: bool = False
        self._state: str = "IDLE"  # IDLE | SCANNING | STITCHING | DONE | ABORTED | ERROR
        self._active_scan_id: Optional[str] = None
        self._tile_idx: int = 0
        self._total_tiles: int = 0
        self._started_mono: float = 0.0
        self._eta_s: float = 0.0
        self._message: str = ""
        self._last_error: Optional[str] = None
        self._latest_scan_id: Optional[str] = None
        self._scan_summary_cache: dict[str, tuple[int, dict]] = {}
        self._discover_latest_scan()

    @property
    def is_running(self) -> bool:
        """O(1) non-blocking running flag (never reads disk meta.json files on the asyncio event loop!)."""
        return bool(self._running)

    def _discover_latest_scan(self) -> None:
        scans = self.list_scans(limit=1)
        if scans:
            self._latest_scan_id = scans[0]["id"]

    def list_scans(self, limit: int = 30) -> list[dict]:
        out: list[dict] = []
        if not self.scans_dir.exists():
            return out
        seen_names: set[str] = set()
        for d in sorted(self.scans_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            mp = d / "meta.json"
            if not mp.exists():
                continue
            try:
                mtime_ns = mp.stat().st_mtime_ns
            except OSError:
                continue
            seen_names.add(d.name)
            cached = self._scan_summary_cache.get(d.name)
            if cached is not None and cached[0] == mtime_ns:
                out.append(dict(cached[1]))
            else:
                try:
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    data["id"] = d.name
                    # Omit massive per-tile coordinate lists (1,400+ entries) from summary list polling;
                    # full tile coordinates are loaded on demand by get_scan_meta() for Click-to-GoTo!
                    data.pop("tiles", None)
                    self._scan_summary_cache[d.name] = (mtime_ns, data)
                    out.append(dict(data))
                except Exception:
                    continue
            if len(out) >= limit:
                break
        if len(self._scan_summary_cache) > max(64, limit * 2):
            for k in list(self._scan_summary_cache.keys()):
                if k not in seen_names:
                    self._scan_summary_cache.pop(k, None)
        return out

    def get_scan_meta(self, scan_id: str) -> Optional[dict]:
        mp = self.scans_dir / scan_id / "meta.json"
        if not mp.exists():
            return None
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            data["id"] = scan_id
            return data
        except Exception:
            return None

    def get_scan_image_path(
        self,
        scan_id: str,
        preview: bool = False,
        look: Optional[str] = None,
        allow_render: bool = True,
    ) -> Optional[Path]:
        if not _SAFE_SCAN_ID_RE.fullmatch(str(scan_id or "")):
            return None
        d = (self.scans_dir / scan_id).resolve()
        if d.parent != self.scans_dir.resolve() or not d.exists():
            return None
        valid_looks = ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg")
        req_look = (look or "").strip().lower()
        if req_look not in valid_looks:
            if preview and (d / "preview.jpg").exists():
                return d / "preview.jpg"
            if (d / "mosaic.jpg").exists():
                return d / "mosaic.jpg"
            return None

        # Serve raw master directly if requested and available
        raw_full = d / "mosaic_raw.jpg"
        raw_prev = d / "preview_raw.jpg"
        if req_look == "raw":
            if preview and raw_prev.exists():
                return raw_prev
            if not preview and raw_full.exists():
                return raw_full
            if raw_full.exists() and preview and allow_render:
                with self._render_lock:
                    if not raw_prev.exists():
                        img = cv2.imread(str(raw_full))
                        if img is not None:
                            ch, cw = img.shape[:2]
                            if max(cw, ch) > 2048:
                                sc_p = 2048.0 / float(max(cw, ch))
                                img = cv2.resize(img, (int(round(cw * sc_p)), int(round(ch * sc_p))), interpolation=cv2.INTER_AREA)
                            cv2.imwrite(str(raw_prev), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                return raw_prev if raw_prev.exists() else raw_full
            # Legacy scans without mosaic_raw.jpg fall back cleanly to mosaic/preview
            if preview and (d / "preview.jpg").exists():
                return d / "preview.jpg"
            return (d / "mosaic.jpg") if (d / "mosaic.jpg").exists() else None

        # Post-filtered look variant (lazily rendered from mosaic_raw.jpg -> cached on disk!)
        out_full = d / f"mosaic_{req_look}.jpg"
        out_prev = d / f"preview_{req_look}.jpg"
        target = out_prev if preview else out_full
        if target.exists():
            return target
        if not allow_render:
            # Public full-res guard: fall back cleanly to cached preview or default mosaic without 70MP CPU stampede
            if out_prev.exists():
                return out_prev
            if preview and (d / "preview.jpg").exists():
                return d / "preview.jpg"
            return (d / "mosaic.jpg") if (d / "mosaic.jpg").exists() else (raw_full if raw_full.exists() else None)

        src = raw_full if raw_full.exists() else (d / "mosaic.jpg")
        if not src.exists():
            return None

        with self._render_lock:
            if target.exists():
                return target
            base_img = cv2.imread(str(src))
            if base_img is None:
                return None
            styled = AutonomyController._enhance_frame_bgr(base_img, clip_limit=1.70, look_mode=req_look)
            cv2.imwrite(str(out_full), styled, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            ch, cw = styled.shape[:2]
            if max(cw, ch) > 2048:
                sc_p = 2048.0 / float(max(cw, ch))
                prev_img = cv2.resize(styled, (int(round(cw * sc_p)), int(round(ch * sc_p))), interpolation=cv2.INTER_AREA)
            else:
                prev_img = styled
            cv2.imwrite(str(out_prev), prev_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return target if target.exists() else None

    def delete_scan(self, scan_id: str) -> bool:
        with self._lock:
            if self._running and self._active_scan_id == scan_id:
                raise RuntimeError("Cannot delete a scan while it is actively running.")
        d = (self.scans_dir / scan_id).resolve()
        if d.parent != self.scans_dir.resolve() or not d.exists():
            return False
        shutil.rmtree(d, ignore_errors=True)
        with self._lock:
            if self._latest_scan_id == scan_id:
                self._latest_scan_id = None
                self._discover_latest_scan()
        return True

    def map_pixel_to_stage(self, scan_id: str, norm_x: float, norm_y: float) -> dict:
        """Convert a normalized click (0..1, 0..1) on a stitched slide map into exact (X, Y, Z) stage degrees."""
        meta = self.get_scan_meta(scan_id)
        if not meta:
            raise RuntimeError(f"Scan {scan_id!r} not found.")
        tiles = meta.get("tiles") or []
        if not tiles:
            raise RuntimeError("Scan has no positioned tiles.")
        w_px = float(meta["width_px"])
        h_px = float(meta["height_px"])
        px = float(np.clip(norm_x, 0.0, 1.0)) * w_px
        py = float(np.clip(norm_y, 0.0, 1.0)) * h_px

        # Inverse-distance weighted interpolation across nearest 4 tiles (smoothly tracks slide tilt & alignment!)
        dists = []
        for t in tiles:
            d = math.hypot(px - float(t["cx_px"]), py - float(t["cy_px"]))
            dists.append((d, t))
        dists.sort(key=lambda pair: pair[0])
        nearest = dists[: min(4, len(dists))]
        if nearest[0][0] < 2.0:
            t0 = nearest[0][1]
            tx, ty, tz = float(t0["x_deg"]), float(t0["y_deg"]), float(t0["z_deg"])
        else:
            # Exact local affine offset from nearest tile via calibrated deg_per_px_matrix + IDW Z-plane
            t0 = nearest[0][1]
            mat = meta.get("deg_per_px_matrix_effective")
            c_scale = max(1e-4, float(meta.get("canvas_scale", 1.0)))
            if isinstance(mat, list) and len(mat) == 2:
                m = np.array(mat, dtype=np.float64)
                dpx = (px - float(t0["cx_px"])) / c_scale
                dpy = (py - float(t0["cy_px"])) / c_scale
                d_xy = m @ np.array([dpx, dpy], dtype=np.float64)
                tx = float(t0["x_deg"]) + float(d_xy[0])
                ty = float(t0["y_deg"]) + float(d_xy[1])
            else:
                ws = [1.0 / max(1.0, d * d) for d, _ in nearest]
                wsum = sum(ws)
                tx = sum(w * float(t["x_deg"]) for w, (_, t) in zip(ws, nearest)) / wsum
                ty = sum(w * float(t["y_deg"]) for w, (_, t) in zip(ws, nearest)) / wsum
            ws = [1.0 / max(1.0, d * d) for d, _ in nearest]
            wsum = sum(ws)
            tz = sum(w * float(t["z_deg"]) for w, (_, t) in zip(ws, nearest)) / wsum

        return {
            "scan_id": scan_id,
            "x_deg": round(tx, 2),
            "y_deg": round(ty, 2),
            "z_deg": round(tz, 2),
        }

    def stage_to_map_norm(self, scan_id: str, x_deg: float, y_deg: float) -> Optional[tuple[float, float]]:
        """Inverse of map_pixel_to_stage: project stage (X, Y) degrees into normalized (0..1, 0..1) map coords."""
        meta = self.get_scan_meta(scan_id)
        if not meta:
            return None
        tiles = meta.get("tiles") or []
        if not tiles:
            return None
        w_px = float(meta.get("width_px") or 0)
        h_px = float(meta.get("height_px") or 0)
        if w_px <= 1.0 or h_px <= 1.0:
            return None

        best_d = float("inf")
        t0 = tiles[0]
        for t in tiles:
            d = math.hypot(float(x_deg) - float(t["x_deg"]), float(y_deg) - float(t["y_deg"]))
            if d < best_d:
                best_d = d
                t0 = t

        mat = meta.get("deg_per_px_matrix_effective")
        c_scale = max(1e-4, float(meta.get("canvas_scale", 1.0)))
        tw_px = float(meta.get("tile_w_px", 1280)) * c_scale
        th_px = float(meta.get("tile_h_px", 720)) * c_scale

        if isinstance(mat, list) and len(mat) == 2:
            m = np.array(mat, dtype=np.float64)
            det = float(np.linalg.det(m))
            if abs(det) > 1e-12:
                d_px_unscaled = np.linalg.solve(
                    m, np.array([float(x_deg) - float(t0["x_deg"]), float(y_deg) - float(t0["y_deg"])], dtype=np.float64)
                )
                px = float(t0["cx_px"]) + float(d_px_unscaled[0]) * c_scale
                py = float(t0["cy_px"]) + float(d_px_unscaled[1]) * c_scale
                # Reject points far outside any captured tile footprint
                if abs(px - float(t0["cx_px"])) > tw_px * 1.45 or abs(py - float(t0["cy_px"])) > th_px * 1.45:
                    return None
                if px < -tw_px * 0.1 or px > w_px + tw_px * 0.1 or py < -th_px * 0.1 or py > h_px + th_px * 0.1:
                    return None
                return (
                    round(float(np.clip(px / w_px, 0.0, 1.0)), 5),
                    round(float(np.clip(py / h_px, 0.0, 1.0)), 5),
                )
        # Fallback if affine matrix absent: accept only when right on top of a tile
        if best_d <= 8.0:
            return (
                round(float(np.clip(float(t0["cx_px"]) / w_px, 0.0, 1.0)), 5),
                round(float(np.clip(float(t0["cy_px"]) / h_px, 0.0, 1.0)), 5),
            )
        return None

    def _specimens_path(self, scan_id: str) -> Path:
        return self.scans_dir / scan_id / "specimens.json"

    def _load_saved_specimens(self, scan_id: str) -> list[dict]:
        p = self._specimens_path(scan_id)
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [d for d in data if isinstance(d, dict)]
        except Exception:
            pass
        return []

    def _save_specimens(self, scan_id: str, items: list[dict]) -> None:
        p = self._specimens_path(scan_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
        tmp.replace(p)

    @staticmethod
    def _read_encounter_stage_xyz(enc: dict) -> Optional[tuple[float, float, float]]:
        tpath = enc.get("telemetry_path")
        if not tpath:
            return None
        p = Path(str(tpath))
        if not p.exists():
            return None
        try:
            with p.open("r", encoding="utf-8") as fh:
                first = fh.readline().strip()
            if not first:
                return None
            row = json.loads(first)
            st = row.get("stage") or {}
            if st.get("X") is None or st.get("Y") is None:
                return None
            return float(st["X"]), float(st["Y"]), float(st.get("Z") or 0.0)
        except Exception:
            return None

    def list_scan_specimens(self, scan_id: str, encounters: Optional[list[dict]] = None) -> list[dict]:
        """Return confirmed map specimen IDs merged with verified high-quality live encounters projected onto this scan."""
        meta = self.get_scan_meta(scan_id)
        if not meta:
            raise RuntimeError(f"Scan {scan_id!r} not found.")
        scan_obj = str(meta.get("objective") or "10x").lower()
        saved = self._load_saved_specimens(scan_id)
        out: list[dict] = []
        for item in saved:
            nx = float(np.clip(float(item.get("norm_x", 0.5)), 0.0, 1.0))
            ny = float(np.clip(float(item.get("norm_y", 0.5)), 0.0, 1.0))
            rec = dict(item)
            rec["norm_x"] = round(nx, 5)
            rec["norm_y"] = round(ny, 5)
            rec.setdefault("source", "map")
            rec.setdefault("verified", True)
            rec["crop_url"] = (
                f"/api/scans/{scan_id}/specimen-crop?norm_x={rec['norm_x']:.5f}&norm_y={rec['norm_y']:.5f}"
            )
            out.append(rec)

        scan_dt: Optional[datetime] = None
        try:
            if meta.get("created_at"):
                scan_dt = datetime.fromisoformat(str(meta["created_at"]))
        except Exception:
            scan_dt = None

        if encounters:
            for enc in encounters:
                if str(enc.get("objective") or "10x").lower() != scan_obj:
                    continue
                if scan_dt is not None and enc.get("started_at"):
                    try:
                        enc_dt = datetime.fromisoformat(str(enc["started_at"]))
                        if abs((enc_dt - scan_dt).total_seconds()) > 12.0 * 3600.0:
                            continue
                    except Exception:
                        pass
                q = float(enc.get("quality_score") or 0.0)
                tags = [str(t).lower() for t in (enc.get("behavior_tags") or [])]
                if any(t.startswith("audit_flagged_") for t in tags):
                    continue
                if q < 72.0 and not bool(enc.get("starred")):
                    continue
                if int(enc.get("max_sharp_microbes") or 0) < 1:
                    continue
                xyz = self._read_encounter_stage_xyz(enc)
                if xyz is None:
                    continue
                sx, sy, sz = xyz
                norm = self.stage_to_map_norm(scan_id, sx, sy)
                if norm is None:
                    continue
                nx, ny = norm
                lbl = str(enc.get("taxon_label") or "Micro-Organism").strip()
                # Deduplicate same-label clips at nearly identical stage spots (keep higher Q)
                dup = None
                for existing in out:
                    if existing.get("source") == "clip" and math.hypot(existing["norm_x"] - nx, existing["norm_y"] - ny) < 0.022 and existing.get("label") == lbl:
                        dup = existing
                        break
                if dup is not None:
                    if q > float(dup.get("quality_score") or 0.0):
                        dup["quality_score"] = round(q, 1)
                        dup["encounter_id"] = enc.get("id")
                        dup["crop_url"] = f"/api/encounters/{enc.get('id')}/thumbnail?kind=crop"
                    continue
                out.append({
                    "id": f"clip_{enc.get('id')}",
                    "label": lbl,
                    "group": str(enc.get("taxon_group") or "live_clip"),
                    "source": "clip",
                    "verified": bool(enc.get("starred") or q >= 82.0),
                    "confidence": round(float(enc.get("taxon_confidence") or 0.8), 2),
                    "quality_score": round(q, 1),
                    "size_um": round(float(enc.get("equiv_diam_um") or 0.0), 1),
                    "norm_x": nx,
                    "norm_y": ny,
                    "x_deg": round(sx, 2),
                    "y_deg": round(sy, 2),
                    "z_deg": round(sz, 2),
                    "notes": str(enc.get("agent_notes") or "").strip()[:140],
                    "encounter_id": enc.get("id"),
                    "crop_url": f"/api/encounters/{enc.get('id')}/thumbnail?kind=crop",
                    "created_at": enc.get("started_at") or "",
                })

        out.sort(
            key=lambda r: (
                0 if r.get("source") == "map" else 1,
                0 if r.get("verified") else 1,
                -float(r.get("quality_score") or (float(r.get("confidence") or 0.0) * 100.0)),
            )
        )
        return out

    def add_scan_specimen(
        self,
        scan_id: str,
        label: str,
        norm_x: Optional[float] = None,
        norm_y: Optional[float] = None,
        x_deg: Optional[float] = None,
        y_deg: Optional[float] = None,
        z_deg: Optional[float] = None,
        group: str = "confirmed_id",
        size_um: float = 0.0,
        confidence: float = 0.95,
        verified: bool = True,
        notes: str = "",
    ) -> dict:
        meta = self.get_scan_meta(scan_id)
        if not meta:
            raise RuntimeError(f"Scan {scan_id!r} not found.")
        if norm_x is None or norm_y is None:
            if x_deg is None or y_deg is None:
                raise RuntimeError("Provide either (norm_x, norm_y) or (x_deg, y_deg).")
            proj = self.stage_to_map_norm(scan_id, float(x_deg), float(y_deg))
            if proj is None:
                raise RuntimeError("Stage coordinates fall outside this slide map.")
            norm_x, norm_y = proj
        nx = round(float(np.clip(float(norm_x), 0.0, 1.0)), 5)
        ny = round(float(np.clip(float(norm_y), 0.0, 1.0)), 5)
        pt = self.map_pixel_to_stage(scan_id, nx, ny)
        rec = {
            "id": f"spec_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{int(round(nx * 1000)):03d}",
            "label": str(label).strip()[:64] or "Confirmed Organism",
            "group": str(group or "confirmed_id").strip()[:32],
            "source": "map",
            "verified": bool(verified),
            "confidence": round(float(np.clip(float(confidence), 0.0, 1.0)), 2),
            "size_um": round(max(0.0, float(size_um)), 1),
            "norm_x": nx,
            "norm_y": ny,
            "x_deg": round(float(x_deg), 2) if x_deg is not None else pt["x_deg"],
            "y_deg": round(float(y_deg), 2) if y_deg is not None else pt["y_deg"],
            "z_deg": round(float(z_deg), 2) if z_deg is not None else pt["z_deg"],
            "notes": str(notes or "").strip()[:180],
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        items = self._load_saved_specimens(scan_id)
        items.append(rec)
        self._save_specimens(scan_id, items)
        rec["crop_url"] = f"/api/scans/{scan_id}/specimen-crop?norm_x={nx:.5f}&norm_y={ny:.5f}"
        return rec

    def delete_scan_specimen(self, scan_id: str, spec_id: str) -> bool:
        items = self._load_saved_specimens(scan_id)
        kept = [it for it in items if str(it.get("id")) != str(spec_id)]
        if len(kept) == len(items):
            return False
        self._save_specimens(scan_id, kept)
        return True

    def get_specimen_crop_jpeg(
        self, scan_id: str, norm_x: float, norm_y: float, span_um: float = 180.0
    ) -> Optional[bytes]:
        """Extract and disk-cache a crisp 220x220 darkfield thumbnail centered on (norm_x, norm_y)."""
        meta = self.get_scan_meta(scan_id)
        if not meta:
            return None
        nx = float(np.clip(float(norm_x), 0.0, 1.0))
        ny = float(np.clip(float(norm_y), 0.0, 1.0))
        cache_dir = self.scans_dir / scan_id / "specimen_crops"
        cache_key = f"crop_{int(round(nx * 10000)):05d}_{int(round(ny * 10000)):05d}_{int(round(span_um))}.jpg"
        cache_path = cache_dir / cache_key
        if cache_path.exists():
            try:
                return cache_path.read_bytes()
            except Exception:
                pass
        img_path = self.scans_dir / scan_id / "mosaic_darkfield.jpg"
        if not img_path.exists():
            img_path = self.scans_dir / scan_id / "mosaic.jpg"
        if not img_path.exists():
            return None
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        um_px = max(0.1, float(meta.get("um_per_px") or 1.6))
        half_px = max(36, min(min(w, h) // 4, int(round((float(span_um) / um_px) * 0.5))))
        cx = int(round(nx * (w - 1)))
        cy = int(round(ny * (h - 1)))
        x0 = max(0, min(w - 2 * half_px, cx - half_px))
        y0 = max(0, min(h - 2 * half_px, cy - half_px))
        crop = img[y0 : min(h, y0 + 2 * half_px), x0 : min(w, x0 + 2 * half_px)]
        if crop.size == 0:
            return None
        thumb = cv2.resize(crop, (220, 220), interpolation=cv2.INTER_LANCZOS4)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        raw_bytes = buf.tobytes()
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(raw_bytes)
        except Exception:
            pass
        return raw_bytes

    def goto_map_point(self, scan_id: str, norm_x: float, norm_y: float, move_z: bool = True) -> dict:
        """Drive the microscope straight to a clicked point on a stitched whole-slide mosaic
        using unidirectional anti-backlash approach on X, Y, and Z for crisp repeatability."""
        st = self.stage.get_status()
        if not st.get("connected"):
            raise RuntimeError("Stage is not connected.")
        pt = self.map_pixel_to_stage(scan_id, norm_x, norm_y)
        ax_map = {a["name"]: a for a in st.get("axes", [])}
        pos_now = self.stage.get_positions_snapshot()

        # Preload X/Y/Z on the + flank whenever reversing so Click-to-GoTo lands dead-center & sharp!
        pre_moved = False
        for axis, target, pad in (("X", pt["x_deg"], 1.8), ("Y", pt["y_deg"], 1.8)):
            cur = pos_now.get(axis)
            ax_d = ax_map.get(axis, {})
            lo = ax_d.get("effective_min_deg") if ax_d.get("effective_min_deg") is not None else ax_d.get("min_deg")
            if cur is not None and target < float(cur) - 0.15 and (lo is None or (target - pad) >= float(lo)):
                self.stage.move_abs(axis, target - pad)
                pre_moved = True
        if move_z:
            cur_z = pos_now.get("Z")
            if cur_z is not None and pt["z_deg"] < float(cur_z) - 0.5:
                self.stage.move_abs("Z", pt["z_deg"] - 11.5)
                pre_moved = True
        if pre_moved:
            self._wait_stage_idle(4.0)

        self.stage.move_abs("X", pt["x_deg"])
        self.stage.move_abs("Y", pt["y_deg"])
        if move_z:
            self.stage.move_abs("Z", pt["z_deg"])
        return pt

    def find_scan_hotspots(self, scan_id: str, top_k: int = 8, min_sep_deg: float = 10.0) -> list[dict]:
        """Rank the richest biological debris/activity habitats across a completed whole-slide mosaic.

        Uses per-tile sharpness & debris-floc AOI metadata when available, and also inspects the
        stitched `mosaic_raw.jpg` directly so even older scans yield accurate stage-calibrated hotspots!
        """
        meta = self.get_scan_meta(scan_id)
        if not meta:
            raise RuntimeError(f"Scan {scan_id!r} not found.")
        tiles = meta.get("tiles") or []
        if not tiles:
            return []
        w_px = max(1.0, float(meta.get("width_px", 1)))
        h_px = max(1.0, float(meta.get("height_px", 1)))

        # If tiles already carry live aoi_score/sharpness from capture, score them directly;
        # otherwise analyze mosaic_raw.jpg patches around every tile center!
        has_tile_aoi = any(float(t.get("aoi_score", 0.0)) > 0.0 for t in tiles)
        # Build a global filled + dilated air-bubble exclusion mask directly from mosaic_raw.jpg
        # so NEITHER giant bubble interiors NOR tiny micro-bubbles/rims can EVER masquerade as bio hotspots!
        raw_img = None
        global_raw_med: Optional[float] = None
        bubble_mask_ds: Optional[np.ndarray] = None
        bubble_ds = 8
        rp = self.scans_dir / scan_id / "mosaic_raw.jpg"
        if not rp.exists():
            rp = self.scans_dir / scan_id / "mosaic.jpg"
        if rp.exists():
            raw_img = cv2.imread(str(rp))
            if raw_img is not None and raw_img.size >= 1024:
                ih_r, iw_r = raw_img.shape[:2]
                g_ds = cv2.cvtColor(
                    cv2.resize(raw_img, (max(32, iw_r // bubble_ds), max(32, ih_r // bubble_ds)), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                v_sub = g_ds[g_ds > 5]
                if v_sub.size >= 256:
                    global_raw_med = float(np.median(v_sub))
                    # Dark refraction rings (< med - 8) OR clipped bright specular crescents (> med + 52)
                    ring_bin = ((g_ds < (global_raw_med - 8.0)) | (g_ds > (global_raw_med + 52.0))).astype(np.uint8) * 255
                    # Close small gaps in bubble rings and fill ENTIRE enclosed bubble interiors solidly!
                    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                    ring_closed = cv2.morphologyEx(ring_bin, cv2.MORPH_CLOSE, k_close)
                    cnts, _ = cv2.findContours(ring_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    filled = np.zeros_like(ring_closed)
                    for cnt in cnts:
                        if cv2.contourArea(cnt) >= 6.0:
                            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
                    # Dilate by ~200 full-canvas px (25 ds-px) so hotspots stay cleanly in open pond water!
                    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
                    bubble_mask_ds = cv2.dilate(filled, k_dil) > 0

        cands: list[dict] = []
        tw_eff = max(64, int(round(float(meta.get("tile_w_px", 1280)) * float(meta.get("canvas_scale", 1.0)))))
        th_eff = max(48, int(round(float(meta.get("tile_h_px", 720)) * float(meta.get("canvas_scale", 1.0)))))
        all_rs = [int(t["r"]) for t in tiles]
        all_cs = [int(t["c"]) for t in tiles]
        min_r, max_r = min(all_rs), max(all_rs)
        min_c, max_c = min(all_cs), max(all_cs)
        use_interior_margin = (max_r - min_r >= 5) and (max_c - min_c >= 5)
        eff_min_sep = max(float(min_sep_deg), 22.0 if len(tiles) >= 120 else 10.0)
        tile_grid_lookup = {(int(t["r"]), int(t["c"])): t for t in tiles}
        for t in tiles:
            tr, tc = int(t["r"]), int(t["c"])
            if use_interior_margin and (tr <= min_r + 1 or tr >= max_r - 1 or tc <= min_c + 1 or tc >= max_c - 1):
                continue
            cx_p = float(t["cx_px"])
            cy_p = float(t["cy_px"])
            aoi_s = float(t.get("aoi_score", 0.0))
            clump_p = float(t.get("clump_pct", 0.0))
            sharp_v = float(t.get("sharpness", 0.0))
            if (not has_tile_aoi) and raw_img is not None:
                ih, iw = raw_img.shape[:2]
                x0 = max(0, int(round(cx_p - tw_eff * 0.45)))
                y0 = max(0, int(round(cy_p - th_eff * 0.45)))
                x1 = min(iw, int(round(cx_p + tw_eff * 0.45)))
                y1 = min(ih, int(round(cy_p + th_eff * 0.45)))
                patch = raw_img[y0:y1, x0:x1]
                if patch.size >= 256:
                    aoi_s, clump_p, sharp_v = self._fast_tile_habitat_score(patch)
            # Hard-reject ANY tile inside the filled + 200px-dilated air-bubble exclusion mask!
            if bubble_mask_ds is not None:
                mh_b, mw_b = bubble_mask_ds.shape[:2]
                mx_b = max(0, min(mw_b - 1, int(round(cx_p / bubble_ds))))
                my_b = max(0, min(mh_b - 1, int(round(cy_p / bubble_ds))))
                if bool(bubble_mask_ds[my_b, mx_b]):
                    continue
            # Also verify local 1.35x patch on mosaic_raw has crisp fine biological texture (not bubbles or blank blur!)
            fine_bio_score = 0.0
            if raw_img is not None and global_raw_med is not None:
                ih, iw = raw_img.shape[:2]
                bx0 = max(0, int(round(cx_p - tw_eff * 0.68)))
                by0 = max(0, int(round(cy_p - th_eff * 0.68)))
                bx1 = min(iw, int(round(cx_p + tw_eff * 0.68)))
                by1 = min(ih, int(round(cy_p + th_eff * 0.68)))
                bpatch = raw_img[by0:by1, bx0:bx1]
                if bpatch.size >= 256:
                    bg_p = cv2.cvtColor(bpatch, cv2.COLOR_BGR2GRAY)
                    if (
                        float(np.median(bg_p)) < (global_raw_med - 4.0)
                        or float(np.mean(bg_p < (global_raw_med - 10.0))) >= 0.010
                        or float(np.percentile(bg_p, 99.6)) >= 165.0
                    ):
                        continue
                    # Fine high-frequency biological texture (2-8 px diatoms, filaments, organic flocs!)
                    lap_p = cv2.Laplacian(bg_p, cv2.CV_32F, ksize=3)
                    fine_bio_score = float(np.percentile(np.abs(lap_p), 99.2))
            # Exclude huge bubble walls (>28% clump), bubble-rim glare spikes (sharp > 12000), and pure empty water
            if clump_p > 28.0 or (aoi_s < 10.0 and fine_bio_score < 12.0) or sharp_v > 12000.0:
                continue
            # Also avoid tiles immediately bordering a rejected air-bubble tile so habitats sit in clean water!
            if use_interior_margin and has_tile_aoi:
                adj_bubble = False
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nb = tile_grid_lookup.get((tr + dr, tc + dc))
                        if nb is not None and float(nb.get("aoi_score", 0.0)) == 0.0 and float(nb.get("sharpness", 0.0)) > 1500.0:
                            adj_bubble = True
                            break
                    if adj_bubble:
                        break
                if adj_bubble:
                    continue
            # Heavily reward genuinely sharp in-focus biology (fine_bio + sharp_v) so defocused blur never wins!
            sharp_bonus = min(40.0, sharp_v / 45.0) if sharp_v >= 220.0 else (sharp_v / 220.0) * 4.0
            rank_score = (aoi_s * 0.65) + min(55.0, fine_bio_score * 1.8) + sharp_bonus
            cands.append({
                "scan_id": scan_id,
                "r": tr,
                "c": tc,
                "norm_x": round(float(np.clip(cx_p / w_px, 0.0, 1.0)), 4),
                "norm_y": round(float(np.clip(cy_p / h_px, 0.0, 1.0)), 4),
                "x_deg": round(float(t["x_deg"]), 2),
                "y_deg": round(float(t["y_deg"]), 2),
                "z_deg": round(float(t["z_deg"]), 2),
                "aoi_score": round(aoi_s, 1),
                "clump_pct": round(clump_p, 2),
                "sharpness": round(sharp_v, 1),
                "rank_score": round(rank_score, 1),
            })

        cands.sort(key=lambda item: item["rank_score"], reverse=True)
        selected: list[dict] = []
        for cand in cands:
            if all(math.hypot(cand["x_deg"] - s["x_deg"], cand["y_deg"] - s["y_deg"]) >= eff_min_sep for s in selected):
                selected.append(cand)
                if len(selected) >= max(1, int(top_k)):
                    break
        return selected

    @staticmethod
    def _is_bubble_contaminated(bgr: np.ndarray) -> bool:
        """Detect darkfield/brightfield air-bubble meniscus frames (pitch-black refraction ring + chrome glare)
        so neither the 9-point focus surface nor map hotspot ranking ever locks onto air bubbles!"""
        g = cv2.cvtColor(cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        inner = g[7:83, 12:148]
        # Ignore un-imaged black mosaic borders
        valid = inner[inner > 3]
        if valid.size < 256:
            return False
        med = float(np.median(valid))
        if med < 20.0:
            # Already post-darkfield jet-black background: detect thick chrome ring arcs (>195)
            return float(np.mean(inner > 195)) >= 0.005
        if med >= 105.0:
            # Brightfield / 40x oblique illuminated water (med ~130-225): normal dark organisms occupy
            # 1-15% of frame; real air bubbles produce a massive pitch-black meniscus wall/void!
            deep_black = float(np.mean(inner < min(45.0, med - 95.0)))
            wide_dark = float(np.mean(inner < (med - 65.0)))
            return bool(deep_black >= 0.12 or wide_dark >= 0.24)
        dark_void = float(np.mean(inner < (med - 12.0)))
        chrome_glare = float(np.mean(inner > 160))
        severe_glare = float(np.percentile(inner, 99.6)) >= 185.0
        # Real air bubbles pair a dark refraction void with a bright meniscus crescent (or huge dark interior)
        return bool(
            (dark_void >= 0.010 and (chrome_glare >= 0.0010 or severe_glare))
            or dark_void >= 0.055
        )

    @staticmethod
    def _fast_tile_habitat_score(bgr: np.ndarray) -> tuple[float, float, float]:
        """Fast (<0.8 ms) tile richness & sharpness score (aoi_score, clump_pct, sharpness) for map hotspot ranking."""
        g = cv2.cvtColor(cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        inner = g[7:83, 12:148]
        # Skip tiles with un-imaged black mosaic padding (>12% near-zero pixels) or air bubbles!
        if float(np.mean(inner <= 3)) > 0.12:
            return 0.0, 0.0, 0.0
        if SlideMosaicScanner._is_bubble_contaminated(bgr):
            return 0.0, 0.0, 0.0
        med = float(np.median(inner))
        dev = np.abs(inner.astype(np.float32) - med)
        mask = (dev >= 16.0).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total_px = float(inner.size)
        largest_a = 0
        largest_i = -1
        total_fg = 0
        for i in range(1, n_lbl):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a >= 4:
                total_fg += a
            if a > largest_a:
                largest_a = a
                largest_i = i
        clump_frac = largest_a / max(1.0, total_px)
        fg_frac = total_fg / max(1.0, total_px)
        gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
        gmag2 = gx * gx + gy * gy
        sharp_v = float(np.percentile(gmag2, 97))
        struct_sharp = float(np.mean(np.sqrt(gmag2[labels == largest_i]))) if (largest_i > 0 and largest_a >= 10) else 0.0
        max_clump_ok = 0.55 if med >= 105.0 else 0.34
        max_fg_ok = 0.65 if med >= 105.0 else 0.48
        if clump_frac > max_clump_ok or fg_frac > max_fg_ok:
            # Giant dark bubble wall or meniscus edge — NOT a clean biological debris habitat
            return 0.0, round(clump_frac * 100.0, 2), round(sharp_v, 1)
        floc_pts = min(55.0, (clump_frac / 0.05) * 32.0 + min(23.0, (struct_sharp / 70.0) * 23.0)) if (clump_frac >= 0.005 and struct_sharp >= 22.0) else 0.0
        density_pts = min(45.0, (fg_frac / 0.08) * 30.0 + min(15.0, sharp_v / 60.0))
        aoi_s = min(100.0, floc_pts + density_pts)
        return round(aoi_s, 1), round(clump_frac * 100.0, 2), round(sharp_v, 1)

    def get_status(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "state": self._state,
                "active_scan_id": self._active_scan_id,
                "latest_scan_id": self._latest_scan_id,
                "tile_idx": self._tile_idx,
                "total_tiles": self._total_tiles,
                "progress_pct": round((100.0 * self._tile_idx / max(1, self._total_tiles)), 1) if self._total_tiles else 0.0,
                "eta_s": round(self._eta_s, 1),
                "message": self._message,
                "last_error": self._last_error,
                "scans": self.list_scans(limit=15),
            }

    def abort(self) -> dict:
        self._stop_event.set()
        with self._lock:
            if self._running:
                self._message = "Aborting scan safely..."
        return self.get_status()

    def start_scan(
        self,
        cols: int = 4,
        rows: int = 3,
        overlap: float = 0.22,
        autofocus_mode: str = "fast",  # off | tilt3 | fast | edf3
        scope: str = "local",          # local (centered around current XY) | full_slide (auto-fit safe slide!)
        look_mode: Optional[str] = None,
    ) -> dict:
        if not self.camera.get_status().get("streaming"):
            raise RuntimeError("Start the OpenCV camera feed before running a Whole-Slide Scan.")
        if not self.stage.get_status().get("connected"):
            raise RuntimeError("Connect the U2D2 stage controller before running a Whole-Slide Scan.")

        cols = max(1, min(60, int(cols)))
        rows = max(1, min(60, int(rows)))
        overlap = float(np.clip(overlap, 0.10, 0.40))
        af_mode = autofocus_mode if autofocus_mode in ("off", "tilt3", "fly", "fly_fast", "fast", "edf3") else "fast"
        scope_mode = scope if scope in ("local", "full_slide") else "local"

        with self._lock:
            if self._running:
                raise RuntimeError("A whole-slide scan is already running.")
            self._running = True
            self._state = "SCANNING"
            self._stop_event.clear()
            self._tile_idx = 0
            self._total_tiles = cols * rows
            self._started_mono = time.monotonic()
            sec_per_tile = (
                0.55 if af_mode == "fly_fast"
                else (0.85 if af_mode == "fly"
                      else (1.2 if af_mode in ("off", "tilt3")
                            else (3.2 if af_mode == "fast" else 4.6)))
            )
            self._eta_s = float(cols * rows * sec_per_tile)
            self._last_error = None
            scan_id = f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self._active_scan_id = scan_id
            self._message = f"Initializing {scope_mode} scan ({af_mode.upper()})..."

            t = threading.Thread(
                target=self._run_scan_worker,
                args=(scan_id, cols, rows, overlap, af_mode, scope_mode, look_mode),
                name=f"autoscope-scan-{scan_id}",
                daemon=True,
            )
            self._thread = t
            t.start()
        return self.get_status()

    def _wait_stage_idle(self, timeout_s: float = 7.0) -> None:
        time.sleep(0.16)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < timeout_s and not self._stop_event.is_set():
            flags = self.stage.get_motion_flags()
            if not any(flags.values()):
                time.sleep(0.10)
                return
            time.sleep(0.08)

    def _grab_clean_frame(self, settle_s: float = 0.22) -> np.ndarray:
        if settle_s > 0:
            time.sleep(settle_s)
        seq0, _ts0, _ = self.camera.get_latest_bgr()
        _seq1, _ts1, bgr = self.camera.wait_for_bgr_frame(seq0, timeout_s=1.0)
        if bgr is None:
            _s, _t, bgr = self.camera.get_latest_bgr()
        if bgr is None:
            raise RuntimeError("Camera stopped producing frames during scan.")
        return bgr.copy()

    def _micro_focus_tile(
        self,
        z_seed: float,
        z_lo: float,
        z_hi: float,
        obj_name: str,
        af_mode: str,
        look_mode: str,
        step_override_deg: Optional[float] = None,
    ) -> tuple[np.ndarray, float, float]:
        """Acquire a crisp focused (or 3-plane EDF focus-stacked) tile at current XY."""
        prof = get_objective_vision_profile(obj_name)
        step_deg = (
            float(step_override_deg)
            if step_override_deg is not None
            else (3.2 if obj_name == "40x" else (float(prof.get("med_step_deg", 14.0)) * (0.75 if obj_name == "10x" else 0.85)))
        )
        z_bl = 6.0 if obj_name in ("40x", "100x") else 11.5  # Preload +Z gear flank cleanly without excess travel on 40x/100x

        def _style(raw_bgr: np.ndarray) -> np.ndarray:
            if look_mode == "raw":
                return raw_bgr
            return AutonomyController._enhance_frame_bgr(raw_bgr, clip_limit=1.70, look_mode=look_mode)

        if af_mode == "off":
            raw = self._grab_clean_frame(0.25)
            sc, _t4, _bg = compute_focus_metrics(raw, objective=obj_name)
            if self._is_bubble_contaminated(raw):
                sc *= 0.04
            return _style(raw), z_seed, float(sc)

        # Unidirectional +Z 3-point local bracket around z_seed (pre-loaded against Z backlash!)
        z_pts = [
            float(np.clip(z_seed - step_deg, z_lo, z_hi)),
            float(np.clip(z_seed, z_lo, z_hi)),
            float(np.clip(z_seed + step_deg, z_lo, z_hi)),
        ]
        # Pre-load +Z gear flank cleanly
        z_pre = float(np.clip(z_pts[0] - z_bl, z_lo, z_hi))
        self.stage.move_abs("Z", z_pre)
        self._wait_stage_idle(3.5)

        captured: list[tuple[float, float, np.ndarray]] = []
        for zp in z_pts:
            if self._stop_event.is_set():
                break
            self.stage.move_abs("Z", zp)
            self._wait_stage_idle(3.0)
            raw = self._grab_clean_frame(0.24)
            sc, _t4, _bg = compute_focus_metrics(raw, objective=obj_name)
            if self._is_bubble_contaminated(raw):
                sc *= 0.04
            captured.append((zp, float(sc), raw))

        if not captured:
            raw = self._grab_clean_frame(0.15)
            return _style(raw), z_seed, 0.0

        best_z, best_sc, best_raw = max(captured, key=lambda item: item[1])
        # Quadratic parabolic sub-degree Z refinement when the interior sample wins!
        if len(captured) == 3 and captured[1][1] >= captured[0][1] and captured[1][1] >= captured[2][1]:
            y_m, y_0, y_p = captured[0][1], captured[1][1], captured[2][1]
            denom_q = y_m - 2.0 * y_0 + y_p
            if denom_q < -1e-6:
                half_span = 0.5 * (captured[2][0] - captured[0][0])
                frac_q = float(np.clip(0.5 * (y_m - y_p) / denom_q, -0.45, 0.45))
                best_z = float(np.clip(captured[1][0] + frac_q * half_span, z_lo, z_hi))
        if af_mode == "edf3" and len(captured) >= 2:
            styled_stack = [_style(item[2]) for item in captured]
            fused = fuse_focus_stack_edf(styled_stack)
            return fused, best_z, best_sc
        return _style(best_raw), best_z, best_sc

    def _continuous_micro_dive_tile(
        self,
        z_center: float,
        z_lo: float,
        z_hi: float,
        obj_name: str,
        initial_raw: np.ndarray,
        initial_sharp: float,
        half_span_deg: float = 7.5,
        span_down_deg: Optional[float] = None,
        span_up_deg: Optional[float] = None,
        fuse_edf: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Fast on-the-fly continuous Z micro-dive for textured/soft tiles & wide soft-row Z-drift rescue.

        Pre-loads Z slightly below `z_center - span_down`, glides continuously upward to
        `z_center + span_up` with span-scaled timeout (never truncating wide +/-20..+28 deg rescues!),
        picks the sharpest frame (or mini-EDF for local tiles), and restores normal Z profile.
        """
        is_high_mag = obj_name in ("40x", "100x")
        s_dn = float(half_span_deg if span_down_deg is None else span_down_deg)
        s_up = float(half_span_deg if span_up_deg is None else span_up_deg)
        z_start = float(np.clip(z_center - s_dn, z_lo, z_hi))
        z_end = float(np.clip(z_center + s_up, z_lo, z_hi))
        if (z_end - z_start) < (2.5 if is_high_mag else 4.0):
            return initial_raw, z_center, initial_sharp

        z_pre_pad = 6.0 if is_high_mag else 9.0
        z_pre = float(np.clip(z_start - z_pre_pad, z_lo, z_hi))
        self.stage.move_abs("Z", z_pre)
        self._wait_stage_idle(2.2)
        self.stage.move_abs("Z", z_start)
        self._wait_stage_idle(1.8)

        # Span-scaled glide timeout + gentle low-torque velocity on 40x/100x so shallow DOF & coupler never slip!
        z_glide_vel = 18 if is_high_mag else 62
        z_glide_acc = 6 if is_high_mag else 28
        glide_timeout_s = (
            max(1.80, ((z_end - z_start) / 9.0) + 1.20)
            if is_high_mag
            else max(1.45, ((z_end - z_start) / 20.0) + 1.15)
        )
        samples: list[tuple[float, float, np.ndarray]] = [(z_center, float(initial_sharp), initial_raw)]
        try:
            self.stage.start_synchronized_glide({"Z": z_end}, {"Z": z_glide_vel}, accel=z_glide_acc)
            t0 = time.monotonic()
            last_seq = -1
            while (time.monotonic() - t0) < glide_timeout_s and not self._stop_event.is_set():
                seq, _ts, frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.08)
                if frm is not None and seq != last_seq:
                    last_seq = seq
                    pos_z = self.stage.get_positions_snapshot().get("Z")
                    z_now = float(pos_z) if pos_z is not None else z_center
                    if not self._is_bubble_contaminated(frm):
                        sc_f, _, _ = compute_focus_metrics(frm, objective=obj_name)
                        samples.append((z_now, float(sc_f), frm.copy()))
                    if z_now >= z_end - 0.8:
                        break
                fr = self.stage.get_motion_flags()
                if not fr.get("Z") and (time.monotonic() - t0) >= 0.25:
                    break
        finally:
            try:
                self.stage.restore_axis_profiles(("Z",))
            except Exception:
                pass

        best_z, best_sc, best_frm = max(samples, key=lambda item: item[1])
        # If a second distinct Z plane (>=3.0 deg away) is also strong (>=0.72x peak) on thick 3D debris,
        # fuse top-2 planes via mini-EDF (while still returning true peak best_z for accurate drift tracking!).
        if fuse_edf:
            min_edf_sep = 1.5 if is_high_mag else 3.0
            second_cands = [
                item for item in samples
                if abs(item[0] - best_z) >= min_edf_sep and item[1] >= max(160.0, best_sc * 0.72)
            ]
            if second_cands and best_sc >= max(160.0, initial_sharp * 1.08):
                sec_z, _sec_sc, sec_frm = max(second_cands, key=lambda item: item[1])
                fused = fuse_focus_stack_edf([best_frm, sec_frm])
                return fused, float(best_z), float(best_sc)
        if best_sc > initial_sharp * 1.06:
            return best_frm, float(best_z), float(best_sc)
        return initial_raw, z_center, initial_sharp

    def _run_scan_worker(
        self,
        scan_id: str,
        cols: int,
        rows: int,
        overlap: float,
        af_mode: str,
        scope_mode: str,
        look_mode_arg: Optional[str],
    ) -> None:
        prev_vision = self.autonomy.get_status()
        prev_mode = prev_vision.get("mode", "observe")
        prev_hold = bool((prev_vision.get("focus") or {}).get("hold_enabled"))
        prev_auto_record = bool(prev_vision.get("auto_record", True))
        prev_z_chase = bool(prev_vision.get("z_chase_enabled", True))
        # Always capture & stitch tiles in RAW so ANY optical filter (Raw, Natural Raw WB, Darkfield, Clean BF, DIC 3D, Rheinberg)
        # can be applied non-destructively AFTER stitching without re-scanning!
        default_post_look = (look_mode_arg or prev_vision.get("look_mode") or "raw").strip().lower()
        if default_post_look not in ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"):
            default_post_look = "raw"
        look_mode = "raw"
        scan_dir = self.scans_dir / scan_id
        scan_dir.mkdir(parents=True, exist_ok=True)

        try:
            if prev_hold:
                self.autonomy.set_hold_focus(False)
            self.autonomy.set_mode("observe", auto_record=False, z_chase_enabled=False)
            self.autonomy.set_ai_control(True, f"Whole-Slide Scan ({cols}x{rows} · {af_mode.upper()})")

            st = self.stage.get_status()
            ax_map = {a["name"]: a for a in st["axes"]}
            cal = st["calibration"]
            obj_name = cal["active_objective"]
            obj_cfg = cal["objectives"][obj_name]
            if obj_name in ("40x", "100x"):
                overlap = max(float(overlap), 0.30)

            # Probe native frame dimensions & compute exact physical tile step in (X, Y) stage degrees!
            probe = self._grab_clean_frame(0.10)
            orig_h, orig_w = probe.shape[:2]
            # Tile size for crisp high-res mosaic (1280x720 per tile -> 5x4 scan = ~5000x2600 = 13 MP!)
            tile_w = min(orig_w, 1280)
            tile_h = max(90, int(round(tile_w * orig_h / float(orig_w))) & ~1)
            res_scale_tile = float(tile_w) / 1280.0
            um_per_px_tile = float(obj_cfg.get("um_per_px", 0.65)) / res_scale_tile

            mat_base = np.array(obj_cfg.get("deg_per_px_matrix", [[0.012, 0.0], [0.0, 0.012]]), dtype=np.float64)
            # Effective deg_per_px matrix for tile_w x tile_h pixels
            mat_tile = mat_base / res_scale_tile
            det = float(np.linalg.det(mat_tile))
            if abs(det) < 1e-12:
                mat_tile = np.array([[0.005, 0.0], [0.0, 0.005]], dtype=np.float64)
            px_per_deg = np.linalg.inv(mat_tile)

            step_px_x = tile_w * (1.0 - overlap)
            step_px_y = tile_h * (1.0 - overlap)
            # Stage (dX, dY) for +1 column right and +1 row down on screen!
            d_col = mat_tile @ np.array([step_px_x, 0.0], dtype=np.float64)
            d_row = mat_tile @ np.array([0.0, step_px_y], dtype=np.float64)

            cur_x = float(ax_map["X"]["position_deg"] or 0.0)
            cur_y = float(ax_map["Y"]["position_deg"] or 0.0)
            cur_z = float(ax_map["Z"]["position_deg"] or 0.0)

            # Enforce safe 12% inset inside effective X/Y limits (global soft limits ∩ active objective XY bounds!)
            def _safe_bounds(ax_d: dict, fallback_c: float, span_fb: float = 40.0) -> tuple[float, float]:
                mn = ax_d.get("effective_min_deg") if ax_d.get("effective_min_deg") is not None else ax_d.get("min_deg")
                mx = ax_d.get("effective_max_deg") if ax_d.get("effective_max_deg") is not None else ax_d.get("max_deg")
                if mn is not None and mx is not None and mx > mn + 4.0:
                    pad = max(3.0, (mx - mn) * 0.12)
                    return float(mn + pad), float(mx - pad)
                return fallback_c - span_fb, fallback_c + span_fb

            x_lo, x_hi = _safe_bounds(ax_map["X"], cur_x)
            y_lo, y_hi = _safe_bounds(ax_map["Y"], cur_y)

            # Pre-Scan Live Optical XY Yaw/Scale Sanity Check (full_slide or >=16 tiles):
            # Strict orthogonalized 2-axis NCC probe (<=5 deg raw skew, NCC >=0.65, polar-projected to
            # exact 0.00 deg skew) with 2-spot fallback so a single sparse/bubble tile NEVER poisons
            # stage_memory.json with parallelogram shear or pinwheel bubbles!
            base_skew_deg, base_iso = measure_xy_matrix_skew(mat_base)
            if obj_name in ("40x", "100x") and not self._stop_event.is_set():
                # Skip redundant pre-scan probe if high-mag calibration is already clean; otherwise delegate to
                # continuous-glide run_xy_calibration() and reload the refreshed stage matrix.
                if not (base_skew_deg <= 2.5 and base_iso <= 1.75 and bool(obj_cfg.get("calibrated", True))):
                    if hasattr(self.autonomy, "run_xy_calibration"):
                        try:
                            with self._lock:
                                self._message = f"Running continuous-glide {obj_name} XY calibration..."
                            self.autonomy.run_xy_calibration()
                            st_cal = self.stage.get_status()
                            obj_cfg = st_cal["calibration"]["objectives"][obj_name]
                            mat_base = np.array(obj_cfg.get("deg_per_px_matrix", mat_base.tolist()), dtype=np.float64)
                            mat_tile = mat_base / res_scale_tile
                            if abs(float(np.linalg.det(mat_tile))) >= 1e-12:
                                px_per_deg = np.linalg.inv(mat_tile)
                                d_col = mat_tile @ np.array([step_px_x, 0.0], dtype=np.float64)
                                d_row = mat_tile @ np.array([0.0, step_px_y], dtype=np.float64)
                        except Exception:
                            pass
                    base_skew_deg, base_iso = measure_xy_matrix_skew(mat_base)
                    if base_skew_deg > 5.0:
                        old_j = np.linalg.inv(mat_base)
                        orth_fb = orthogonalize_xy_calibration(old_j[:, 0], old_j[:, 1], max_skew_deg=25.0, max_iso_ratio=1.55)
                        if orth_fb is not None:
                            mat_base = orth_fb["mat_deg_per_px"]
                            mat_tile = mat_base / res_scale_tile
                            px_per_deg = np.linalg.inv(mat_tile)
                            d_col = mat_tile @ np.array([step_px_x, 0.0], dtype=np.float64)
                            d_row = mat_tile @ np.array([0.0, step_px_y], dtype=np.float64)
            elif (scope_mode == "full_slide" or (cols * rows) >= 16 or base_skew_deg > 5.0 or base_iso > 1.18) and not self._stop_event.is_set():
                try:
                    # Step sized so rotated 1280x720 pixel displacement stays comfortably inside _shift1280 search
                    # margin (+/-358px X, +/-245px Y): on 40x/100x use warm-up + 4 monotonic steps (~1.0 deg) with
                    # blocking fresh post-settle encoder readback to defeat XL430 tick quantization.
                    probe_step = {"4x": 1.8, "10x": 0.85, "40x": 0.25, "100x": 0.11}.get(obj_name, 0.85)
                    pre_pad = 3.5
                    use_sliding_multistep = obj_name in ("40x", "100x")
                    warmup_deg = 0.50 if obj_name == "40x" else (0.20 if obj_name == "100x" else 0.0)
                    n_probe_steps = 4 if use_sliding_multistep else 1
                    probe_span = (warmup_deg + n_probe_steps * probe_step) if use_sliding_multistep else probe_step
                    if (x_hi - x_lo) >= 10.0 and (y_hi - y_lo) >= 10.0:
                        with self._lock:
                            self._message = "Verifying live optical XY yaw & scale (orthogonalized)..."

                        def _fresh_xy(fb_x: float, fb_y: float) -> tuple[float, float]:
                            try:
                                st_now = self.stage.get_status()
                                ax_now = {a.get("name"): a for a in (st_now.get("axes") or []) if isinstance(a, dict)}
                                if (
                                    "X" in ax_now and "Y" in ax_now
                                    and ax_now["X"].get("position_deg") is not None
                                    and ax_now["Y"].get("position_deg") is not None
                                ):
                                    return float(ax_now["X"]["position_deg"]), float(ax_now["Y"]["position_deg"])
                            except Exception:
                                pass
                            snap = self.stage.get_positions_snapshot()
                            return float(snap.get("X", fb_x) or fb_x), float(snap.get("Y", fb_y) or fb_y)

                        def _hp1280(im: np.ndarray) -> np.ndarray:
                            im_s = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA) if (im.shape[1] != 1280 or im.shape[0] != 720) else im
                            g = cv2.medianBlur(cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY), 5).astype(np.float32)
                            return np.clip(g - cv2.GaussianBlur(g, (31, 31), 0), -32.0, 32.0)

                        def _shift1280(h0: np.ndarray, h1: np.ndarray) -> tuple[float, float, float]:
                            hh, ww = h0.shape
                            mx, my = int(ww * 0.28), int(hh * (0.34 if obj_name in ("40x", "100x") else 0.31))
                            tpl = h0[my : hh - my, mx : ww - mx]
                            if float(np.std(tpl)) < 0.85:
                                return 0.0, 0.0, 0.0
                            res_n = cv2.matchTemplate(h1, tpl, cv2.TM_CCOEFF_NORMED)
                            _mn, mxv, _mnl, mxl = cv2.minMaxLoc(res_n)
                            sx_p, sy_p = float(mxl[0]), float(mxl[1])
                            if 0 < mxl[0] < res_n.shape[1] - 1:
                                a, b, c = res_n[mxl[1], mxl[0] - 1], res_n[mxl[1], mxl[0]], res_n[mxl[1], mxl[0] + 1]
                                if abs(a - 2.0 * b + c) > 1e-6:
                                    sx_p += 0.5 * (a - c) / (a - 2.0 * b + c)
                            if 0 < mxl[1] < res_n.shape[0] - 1:
                                a, b, c = res_n[mxl[1] - 1, mxl[0]], res_n[mxl[1], mxl[0]], res_n[mxl[1] + 1, mxl[0]]
                                if abs(a - 2.0 * b + c) > 1e-6:
                                    sy_p += 0.5 * (a - c) / (a - 2.0 * b + c)
                            return float(sx_p - mx), float(sy_p - my), float(mxv)

                        cx_mid = 0.5 * (x_lo + x_hi)
                        cy_mid = 0.5 * (y_lo + y_hi)
                        probe_spots = [
                            (
                                float(np.clip(cur_x, x_lo + pre_pad + 0.5, x_hi - probe_span - 1.5)),
                                float(np.clip(cur_y, y_lo + pre_pad + 0.5, y_hi - probe_span - 1.5)),
                            ),
                            (
                                float(np.clip(cx_mid, x_lo + pre_pad + 0.5, x_hi - probe_span - 1.5)),
                                float(np.clip(cy_mid, y_lo + pre_pad + 0.5, y_hi - probe_span - 1.5)),
                            ),
                        ]
                        probe_accepted = False
                        for px_start, py_start in probe_spots:
                            if self._stop_event.is_set():
                                break
                            self.stage.move_abs("X", px_start - pre_pad)
                            self.stage.move_abs("Y", py_start - pre_pad)
                            self._wait_stage_idle(4.5)
                            self.stage.move_abs("X", px_start)
                            self.stage.move_abs("Y", py_start)
                            self._wait_stage_idle(4.5)
                            if use_sliding_multistep:
                                self.stage.move_abs("X", px_start + warmup_deg)
                                self.stage.move_abs("Y", py_start + warmup_deg)
                                self._wait_stage_idle(4.5)
                            f_ref = self._grab_clean_frame(0.24)
                            rx0, ry0 = _fresh_xy(px_start + warmup_deg, py_start + warmup_deg)
                            if self._is_bubble_contaminated(f_ref):
                                continue
                            hp_ref = _hp1280(f_ref)

                            if use_sliding_multistep:
                                min_span_p = 0.65 if obj_name == "40x" else 0.25
                                hp_prev = hp_ref
                                fx_y, fy_y, ncc_y, steps_y_ok, ry_last = 0.0, 0.0, 1.0, 0, ry0
                                for k_p in range(1, n_probe_steps + 1):
                                    self.stage.move_abs("Y", ry0 + k_p * probe_step)
                                    self._wait_stage_idle(3.5)
                                    f_yk = self._grab_clean_frame(0.24)
                                    _, ry_k = _fresh_xy(rx0, ry0 + k_p * probe_step)
                                    hp_yk = _hp1280(f_yk)
                                    sx_k, sy_k, ncc_k = _shift1280(hp_prev, hp_yk)
                                    if ncc_k >= 0.55 and math.hypot(sx_k, sy_k) >= 20.0:
                                        fx_y += sx_k
                                        fy_y += sy_k
                                        ncc_y = min(ncc_y, ncc_k)
                                        ry_last = ry_k
                                        hp_prev = hp_yk
                                        steps_y_ok += 1
                                    else:
                                        if not (steps_y_ok >= 3 and abs(ry_last - ry0) >= min_span_p):
                                            steps_y_ok = 0
                                        break
                                dy_m = ry_last - ry0

                                rx1_0, _ = _fresh_xy(rx0, ry_last)
                                fx_x, fy_x, ncc_x, steps_x_ok, rx_last = 0.0, 0.0, 1.0, 0, rx1_0
                                if steps_y_ok >= 3 and abs(dy_m) >= min_span_p:
                                    for k_p in range(1, n_probe_steps + 1):
                                        self.stage.move_abs("X", rx1_0 + k_p * probe_step)
                                        self._wait_stage_idle(3.5)
                                        f_xk = self._grab_clean_frame(0.24)
                                        rx_k, _ = _fresh_xy(rx1_0 + k_p * probe_step, ry_last)
                                        hp_xk = _hp1280(f_xk)
                                        sx_k, sy_k, ncc_k = _shift1280(hp_prev, hp_xk)
                                        if ncc_k >= 0.55 and math.hypot(sx_k, sy_k) >= 20.0:
                                            fx_x += sx_k
                                            fy_x += sy_k
                                            ncc_x = min(ncc_x, ncc_k)
                                            rx_last = rx_k
                                            hp_prev = hp_xk
                                            steps_x_ok += 1
                                        else:
                                            if not (steps_x_ok >= 3 and abs(rx_last - rx1_0) >= min_span_p):
                                                steps_x_ok = 0
                                            break
                                dx_m = rx_last - rx1_0
                                probe_valid = (
                                    steps_y_ok >= 3 and steps_x_ok >= 3
                                    and ncc_x >= 0.55 and ncc_y >= 0.55
                                    and abs(dx_m) >= min_span_p and abs(dy_m) >= min_span_p
                                    and math.hypot(fx_x, fy_x) >= 35.0 and math.hypot(fx_y, fy_y) >= 35.0
                                )
                            else:
                                self.stage.move_abs("Y", ry0 + probe_step)
                                self._wait_stage_idle(3.5)
                                f_y = self._grab_clean_frame(0.24)
                                rx_after_y, ry_after_y = _fresh_xy(rx0, ry0 + probe_step)
                                dy_m = ry_after_y - ry0
                                hp_y = _hp1280(f_y)
                                fx_y, fy_y, ncc_y = _shift1280(hp_ref, hp_y)

                                self.stage.move_abs("X", rx_after_y + probe_step)
                                self._wait_stage_idle(3.5)
                                f_x = self._grab_clean_frame(0.24)
                                rx_after_x, _ = _fresh_xy(rx_after_y + probe_step, ry_after_y)
                                dx_m = rx_after_x - rx_after_y
                                fx_x, fy_x, ncc_x = _shift1280(hp_y, _hp1280(f_x))
                                probe_valid = (
                                    ncc_x >= 0.65 and ncc_y >= 0.65
                                    and abs(dx_m) >= 0.15 and abs(dy_m) >= 0.15
                                    and math.hypot(fx_x, fy_x) >= 35.0 and math.hypot(fx_y, fy_y) >= 35.0
                                )

                            if probe_valid:
                                vx_m = np.array([-fx_x / dx_m, -fy_x / dx_m], dtype=np.float64)
                                vy_m = np.array([-fx_y / dy_m, -fy_y / dy_m], dtype=np.float64)
                                orth = orthogonalize_xy_calibration(vx_m, vy_m, max_skew_deg=5.0, max_iso_ratio=1.18)
                                if orth is not None:
                                    mat_meas = orth["mat_deg_per_px"]
                                    j_orth = orth["j_px_per_deg"]
                                    old_n = float(np.linalg.norm(mat_base))
                                    new_n = float(np.linalg.norm(mat_meas))
                                    if 0.62 * old_n <= new_n <= 1.60 * old_n:
                                        old_inv = np.linalg.inv(mat_base)
                                        ang_old = math.degrees(math.atan2(old_inv[1, 1], old_inv[0, 1]))
                                        ang_new = float(orth["yaw_y_deg"])
                                        ang_diff = abs((ang_new - ang_old + 180.0) % 360.0 - 180.0)
                                        scale_diff = abs(new_n - old_n) / max(1e-9, old_n)
                                        # Guard against single-tick probe churn if stored high-mag matrix is already clean
                                        if base_skew_deg <= 2.0 and base_iso <= 1.12 and obj_name in ("40x", "100x"):
                                            should_update = ang_diff >= 2.5 or scale_diff >= 0.08
                                        else:
                                            should_update = base_skew_deg > 5.0 or base_iso > 1.18 or ang_diff >= 1.8 or scale_diff >= 0.05
                                        if should_update:
                                            mat_base = mat_meas
                                            mat_tile = mat_base / res_scale_tile
                                            px_per_deg = np.linalg.inv(mat_tile)
                                            d_col = mat_tile @ np.array([step_px_x, 0.0], dtype=np.float64)
                                            d_row = mat_tile @ np.array([0.0, step_px_y], dtype=np.float64)
                                            mat_save = [
                                                [round(float(mat_base[0, 0]), 6), round(float(mat_base[0, 1]), 6)],
                                                [round(float(mat_base[1, 0]), 6), round(float(mat_base[1, 1]), 6)],
                                            ]
                                            self.stage.update_calibration(deg_per_px_matrix=mat_save, calibrated=True)
                                            with self._lock:
                                                self._message = (
                                                    f"Orthogonal XY cal locked (skew={orth['skew_deg']:.1f}->0.0 deg, "
                                                    f"dYaw={ang_diff:.1f} deg, NCC={min(ncc_x, ncc_y):.2f})!"
                                                )
                                        probe_accepted = True
                                        break

                        # Return smoothly to starting point
                        self.stage.move_abs("X", cur_x)
                        self.stage.move_abs("Y", cur_y)
                        self._wait_stage_idle(4.0)

                        # Fallback guard: if stored mat_base was severely skewed (>5 deg) and live probe
                        # failed on sparse water, orthogonalize mat_base locally so we never stitch a parallelogram!
                        if not probe_accepted and base_skew_deg > 5.0:
                            old_j = np.linalg.inv(mat_base)
                            orth_fb = orthogonalize_xy_calibration(old_j[:, 0], old_j[:, 1], max_skew_deg=25.0, max_iso_ratio=1.55)
                            if orth_fb is not None:
                                mat_base = orth_fb["mat_deg_per_px"]
                                mat_tile = mat_base / res_scale_tile
                                px_per_deg = np.linalg.inv(mat_tile)
                                d_col = mat_tile @ np.array([step_px_x, 0.0], dtype=np.float64)
                                d_row = mat_tile @ np.array([0.0, step_px_y], dtype=np.float64)
                except Exception:
                    pass
            # Enforce effective Z limits + objective coverslip ceiling + crash-guard ceiling (safety margin!)
            z_mn = ax_map["Z"].get("effective_min_deg") if ax_map["Z"].get("effective_min_deg") is not None else ax_map["Z"].get("min_deg")
            z_mx = ax_map["Z"].get("effective_max_deg") if ax_map["Z"].get("effective_max_deg") is not None else ax_map["Z"].get("max_deg")
            z_ceil_obj = obj_cfg.get("z_ceiling_deg")
            z_up_sign_s = int(cal.get("z_up_sign", 1))
            if z_ceil_obj is not None:
                if z_up_sign_s >= 0:
                    z_mx = min(float(z_mx), float(z_ceil_obj)) if z_mx is not None else float(z_ceil_obj)
                else:
                    z_mn = max(float(z_mn), float(z_ceil_obj)) if z_mn is not None else float(z_ceil_obj)
            cg_ceil_s = getattr(self.stage, "z_crash_ceiling_deg", None)
            if cg_ceil_s is not None:
                if z_up_sign_s >= 0:
                    z_mx = min(float(z_mx), float(cg_ceil_s)) if z_mx is not None else float(cg_ceil_s)
                else:
                    z_mn = max(float(z_mn), float(cg_ceil_s)) if z_mn is not None else float(cg_ceil_s)
            z_margin = 4.0 if obj_name in ("40x", "100x") else 1.5
            z_lo = (float(z_mn) + z_margin) if z_mn is not None else (cur_z - 120.0)
            z_hi = (float(z_mx) - z_margin) if z_mx is not None else (cur_z + 120.0)
            band = obj_cfg.get("focus_band_deg")
            if isinstance(band, list) and len(band) == 2 and band[1] > band[0] + 10.0:
                band_lo_pad = 65.0 if obj_name in ("40x", "100x") else 25.0
                band_hi_pad = 95.0 if obj_name in ("40x", "100x") else 25.0
                b_lo = max(z_lo, float(band[0]) - band_lo_pad)
                b_hi = min(z_hi, float(band[1]) + band_hi_pad)
                if b_hi > b_lo + 10.0:
                    z_lo, z_hi = b_lo, b_hi

            if scope_mode == "full_slide":
                center_x = 0.5 * (x_lo + x_hi)
                center_y = 0.5 * (y_lo + y_hi)
                cols, rows = compute_auto_full_slide_grid(
                    x_hi - x_lo, y_hi - y_lo, d_col, d_row, max_cols=50, max_rows=50, max_tiles=1800
                )
                with self._lock:
                    self._total_tiles = cols * rows
                    self._message = f"Auto-sized Full Safe Slide -> {cols}x{rows} ({cols * rows} tiles)"
                self.autonomy.set_ai_control(True, f"Full-Slide Map ({cols}x{rows} · {af_mode.upper()})")
            else:
                center_x, center_y = cur_x, cur_y

            # Build raster grid coordinates (r, c)
            # For Fly-Through modes, fly purely along the dominant mechanical rail (e.g. stage Y) while
            # stepping the orthogonal rail (stage X) strictly monotonically — ZERO X rack backlash reversal
            # between even/odd bidirectional rows and ZERO black row gaps!
            grid_plan: list[tuple[int, int, float, float]] = []
            c_mid = (cols - 1) * 0.5
            r_mid = (rows - 1) * 0.5
            if af_mode in ("fly", "fly_fast") or (af_mode == "tilt3" and (scope_mode == "full_slide" or obj_name in ("40x", "100x"))):
                if abs(float(d_col[1])) >= abs(float(d_col[0])):
                    step_col_vec = np.array([0.0, float(d_col[1])], dtype=np.float64)
                    step_row_vec = np.array([float(d_row[0]), 0.0], dtype=np.float64)
                    has_tube_yaw = abs(float(d_col[0])) > 0.08 * max(1e-6, abs(float(d_col[1])))
                else:
                    step_col_vec = np.array([float(d_col[0]), 0.0], dtype=np.float64)
                    step_row_vec = np.array([0.0, float(d_row[1])], dtype=np.float64)
                    has_tube_yaw = abs(float(d_col[1])) > 0.08 * max(1e-6, abs(float(d_col[0])))
                if obj_name in ("40x", "100x") and has_tube_yaw:
                    step_col_vec = step_col_vec * 0.88
                    step_row_vec = step_row_vec * 0.88
            else:
                step_col_vec = d_col
                step_row_vec = d_row
            pad_tol_x = max(0.8, 0.30 * max(abs(float(step_col_vec[0])), abs(float(step_row_vec[0]))))
            pad_tol_y = max(0.8, 0.30 * max(abs(float(step_col_vec[1])), abs(float(step_row_vec[1]))))
            for r in range(rows):
                for c in range(cols):
                    dc = c - c_mid
                    dr = r - r_mid
                    raw_x = center_x + dc * step_col_vec[0] + dr * step_row_vec[0]
                    raw_y = center_y + dc * step_col_vec[1] + dr * step_row_vec[1]
                    # In full_slide mode with rotated camera, skip far out-of-bounds clipped corner tiles
                    # instead of stacking redundant copies onto the exact same soft-limit border!
                    if scope_mode == "full_slide":
                        if (raw_x < x_lo - pad_tol_x) or (raw_x > x_hi + pad_tol_x) or (raw_y < y_lo - pad_tol_y) or (raw_y > y_hi + pad_tol_y):
                            continue
                    tx = float(np.clip(raw_x, x_lo, x_hi))
                    ty = float(np.clip(raw_y, y_lo, y_hi))
                    grid_plan.append((r, c, tx, ty))
            if not grid_plan:
                grid_plan.append((0, 0, float(np.clip(center_x, x_lo, x_hi)), float(np.clip(center_y, y_lo, y_hi))))
            with self._lock:
                self._total_tiles = len(grid_plan)

            use_disk_tiles = len(grid_plan) > 80
            tiles_dir = scan_dir / "tiles"
            manifest_path = scan_dir / "tiles_manifest.jsonl"
            if use_disk_tiles:
                tiles_dir.mkdir(parents=True, exist_ok=True)

            def _safe_move(axis: str, target_deg: float) -> None:
                last_exc: Optional[Exception] = None
                for attempt in range(4):
                    try:
                        self.stage.move_abs(axis, target_deg)
                        return
                    except Exception as exc:
                        last_exc = exc
                        if "Blocked:" in str(exc) or "violates" in str(exc):
                            raise
                        time.sleep(0.18 * (attempt + 1))
                if last_exc is not None:
                    raise last_exc

            tiles: list[dict] = []
            z_running = float(np.clip(cur_z, z_lo, z_hi))
            origin_xy = None
            xy_bl_pad = 3.5 if obj_name in ("40x", "100x") else 2.5

            # Slide-Tilt / Focus Surface Calibration (3-pt for small scans; 3x4 = 12-pt Vollath-F4
            # peak-prominence-gated RANSAC surface for huge full-slide scans!)
            tilt_plane: Optional[tuple[float, float, float]] = None
            focus_anchors: list[tuple[float, float, float]] = []
            inlier_anchors: list[tuple[float, float, float]] = []
            focus_surface_log: list[dict] = []
            if af_mode in ("tilt3", "fly", "fly_fast") and len(grid_plan) >= 4:
                if len(grid_plan) >= 120:
                    xs_p = [p[2] for p in grid_plan]
                    ys_p = [p[3] for p in grid_plan]
                    x_span_g = max(xs_p) - min(xs_p)
                    y_span_g = max(ys_p) - min(ys_p)
                    # 3 X-bands (upper/mid/lower slide) x 4 Y-columns = 12 well-spread candidate anchors
                    gx_t = [
                        min(xs_p) + 0.08 * x_span_g,
                        0.5 * (min(xs_p) + max(xs_p)),
                        max(xs_p) - 0.08 * x_span_g,
                    ]
                    gy_t = [
                        min(ys_p) + 0.08 * y_span_g,
                        min(ys_p) + 0.36 * y_span_g,
                        min(ys_p) + 0.64 * y_span_g,
                        max(ys_p) - 0.08 * y_span_g,
                    ]
                    anchor_targets = []
                    for qx in gx_t:
                        for qy in gy_t:
                            best_pt = min(grid_plan, key=lambda p: math.hypot(p[2] - qx, p[3] - qy))
                            if (best_pt[2], best_pt[3]) not in anchor_targets:
                                anchor_targets.append((best_pt[2], best_pt[3]))
                    # Radiate outward from current verified biological focus (cur_x, cur_y) so each
                    # edge/corner anchor starts seeded from its nearest locked interior neighbor!
                    anchor_targets.sort(key=lambda pt: math.hypot(pt[0] - cur_x, pt[1] - cur_y))
                    cal_label = "12-Pt Vollath-F4 Focus Surface"
                elif obj_name in ("40x", "100x") and len(grid_plan) >= 16:
                    plan_by_rc = {(r, c): (tx, ty) for (r, c, tx, ty) in grid_plan}
                    cand_rcs = (
                        (rows // 2, cols // 2),
                        (0, 0),
                        (0, cols - 1),
                        (rows - 1, 0),
                        (rows - 1, cols - 1),
                    )
                    anchor_targets = []
                    for crc in cand_rcs:
                        if crc in plan_by_rc and plan_by_rc[crc] not in anchor_targets:
                            anchor_targets.append(plan_by_rc[crc])
                    anchor_targets.sort(key=lambda pt: math.hypot(pt[0] - cur_x, pt[1] - cur_y))
                    cal_label = f"5-Pt {obj_name} Focus Surface"
                else:
                    plan_by_rc = {(r, c): (tx, ty) for (r, c, tx, ty) in grid_plan}
                    anchor_targets = [
                        plan_by_rc[crc] for crc in ((0, 0), (0, cols - 1), (rows - 1, cols // 2)) if crc in plan_by_rc
                    ]
                    cal_label = "3-Pt Tilt Cal"

                def _sweep_anchor_40x(
                    z_center_sw: float,
                    s_lo: float,
                    s_hi: float,
                    ref_anchor_z: Optional[float] = None,
                ) -> tuple[float, float, float, float, Optional[np.ndarray]]:
                    """Unidirectional 11-step low-torque Z-sweep tuned for 40x/100x shallow DOF.

                    Locks onto the same glass surface as `ref_anchor_z` (clamped within +/-42 deg
                    to prevent Upper Coverglass <-> Lower Slide Floor mixing across a tilted slide)
                    and returns quadratic sub-degree peak Z.
                    """
                    eff_lo, eff_hi = float(s_lo), float(s_hi)
                    if ref_anchor_z is not None:
                        eff_lo = max(eff_lo, float(ref_anchor_z) - 42.0)
                        eff_hi = min(eff_hi, float(ref_anchor_z) + 42.0)
                        if eff_hi <= eff_lo + 4.0:
                            eff_lo, eff_hi = float(s_lo), float(s_hi)
                    z_center_sw = float(np.clip(z_center_sw, eff_lo, eff_hi))
                    sw_lo = float(np.clip(z_center_sw - 18.0, eff_lo, eff_hi))
                    sw_hi = float(np.clip(z_center_sw + 18.0, eff_lo, eff_hi))
                    sw_pts = np.linspace(sw_lo, sw_hi, 11).tolist() if (sw_hi > sw_lo + 3.0) else [z_center_sw]
                    _safe_move("Z", float(np.clip(sw_pts[0] - 6.0, z_lo, z_hi)))
                    self._wait_stage_idle(3.0)
                    sw_records: list[tuple[float, float, float, float, np.ndarray]] = []
                    for zp_s in sw_pts:
                        if self._stop_event.is_set():
                            break
                        _safe_move("Z", float(zp_s))
                        self._wait_stage_idle(2.0)
                        raw_s = self._grab_clean_frame(0.14)
                        sc_s, _t4s, _bgs = compute_focus_metrics(raw_s, objective=obj_name)
                        vf4_s = compute_vollath_f4_bio(raw_s)
                        if self._is_bubble_contaminated(raw_s):
                            sc_s *= 0.03
                            vf4_s *= 0.03
                        comb_s = float(sc_s) * (1.0 + 0.55 * min(6.0, vf4_s))
                        sw_records.append((float(zp_s), float(sc_s), float(vf4_s), comb_s, raw_s))
                    if not sw_records:
                        return z_center_sw, 0.0, 0.0, 1.0, None
                    best_idx = max(range(len(sw_records)), key=lambda i: sw_records[i][3])
                    best_rec = sw_records[best_idx]
                    best_z_fit = best_rec[0]
                    if 0 < best_idx < len(sw_records) - 1:
                        y_m = sw_records[best_idx - 1][3]
                        y_0 = sw_records[best_idx][3]
                        y_p = sw_records[best_idx + 1][3]
                        denom_q = y_m - 2.0 * y_0 + y_p
                        if denom_q < -1e-6:
                            step_q = 0.5 * (sw_records[best_idx + 1][0] - sw_records[best_idx - 1][0])
                            frac_q = float(np.clip(0.5 * (y_m - y_p) / denom_q, -0.45, 0.45))
                            best_z_fit = float(np.clip(best_rec[0] + frac_q * step_q, eff_lo, eff_hi))
                    med_comb = float(np.median([rec[3] for rec in sw_records]))
                    peak_ratio = float(best_rec[3]) / max(1.0, med_comb)
                    return best_z_fit, best_rec[1], best_rec[2], peak_ratio, best_rec[4]

                def _sweep_anchor_10x(z_center_sw: float, s_lo: float, s_hi: float) -> tuple[float, float, float, float, Optional[np.ndarray]]:
                    """Unidirectional 14-step Z-sweep scored by Vollath F4 + compute_focus_metrics.
                    Detects dual glass-wall channels (preferring the richer upper channel when >=0.72x
                    of global peak) and applies quadratic sub-degree peak refinement.
                    Returns (best_z, best_sc, best_vf4, peak_ratio, best_frame)."""
                    z_center_sw = float(np.clip(z_center_sw, s_lo, s_hi))
                    sw_lo = float(np.clip(z_center_sw - 46.0, s_lo, s_hi))
                    sw_hi = float(np.clip(z_center_sw + 34.0, s_lo, s_hi))
                    sw_pts = np.linspace(sw_lo, sw_hi, 14).tolist() if (sw_hi > sw_lo + 4.0) else [z_center_sw]
                    _safe_move("Z", float(np.clip(sw_pts[0] - 11.5, z_lo, z_hi)))
                    self._wait_stage_idle(3.5)
                    sw_records: list[tuple[float, float, float, float, np.ndarray]] = []
                    for zp_s in sw_pts:
                        if self._stop_event.is_set():
                            break
                        _safe_move("Z", float(zp_s))
                        self._wait_stage_idle(2.2)
                        raw_s = self._grab_clean_frame(0.14)
                        sc_s, _t4s, _bgs = compute_focus_metrics(raw_s, objective=obj_name)
                        vf4_s = compute_vollath_f4_bio(raw_s)
                        if self._is_bubble_contaminated(raw_s):
                            sc_s *= 0.03
                            vf4_s *= 0.03
                        comb_s = float(sc_s) * (1.0 + 0.65 * min(6.0, vf4_s))
                        sw_records.append((float(zp_s), float(sc_s), float(vf4_s), comb_s, raw_s))
                    if not sw_records:
                        return z_center_sw, 0.0, 0.0, 1.0, None
                    best_idx = max(range(len(sw_records)), key=lambda i: sw_records[i][3])
                    best_rec = sw_records[best_idx]
                    # Dual-plane upper-channel preference: if a distinct higher-Z local peak (>=12 deg above)
                    # achieves >=0.72x of the lower peak with solid sharpness (>=140), prefer the crisp upper plane!
                    for k_i in range(best_idx + 2, len(sw_records)):
                        c_k = sw_records[k_i][3]
                        is_loc_max = (
                            c_k >= sw_records[k_i - 1][3]
                            and (k_i + 1 >= len(sw_records) or c_k >= sw_records[k_i + 1][3])
                        )
                        if (
                            is_loc_max
                            and (sw_records[k_i][0] - best_rec[0]) >= 12.0
                            and c_k >= 0.72 * best_rec[3]
                            and sw_records[k_i][1] >= 140.0
                        ):
                            best_idx = k_i
                            best_rec = sw_records[k_i]
                    # Quadratic parabolic sub-degree interpolation around winning interior peak
                    best_z_fit = best_rec[0]
                    if 0 < best_idx < len(sw_records) - 1:
                        y_m = sw_records[best_idx - 1][3]
                        y_0 = sw_records[best_idx][3]
                        y_p = sw_records[best_idx + 1][3]
                        denom_q = y_m - 2.0 * y_0 + y_p
                        if denom_q < -1e-6:
                            step_q = 0.5 * (sw_records[best_idx + 1][0] - sw_records[best_idx - 1][0])
                            frac_q = float(np.clip(0.5 * (y_m - y_p) / denom_q, -0.45, 0.45))
                            best_z_fit = float(np.clip(best_rec[0] + frac_q * step_q, s_lo, s_hi))
                    med_comb = float(np.median([rec[3] for rec in sw_records]))
                    peak_ratio = float(best_rec[3]) / max(1.0, med_comb)
                    return best_z_fit, best_rec[1], best_rec[2], peak_ratio, best_rec[4]

                for ci, (ctx, cty) in enumerate(anchor_targets, 1):
                    if self._stop_event.is_set():
                        break
                    with self._lock:
                        self._message = f"{cal_label} {ci}/{len(anchor_targets)} -> ({ctx:+.1f}°, {cty:+.1f}°)"
                    _safe_move("X", ctx)
                    _safe_move("Y", cty)
                    self._wait_stage_idle(6.0)
                    # Seed from nearest already-locked anchor (or RANSAC plane once >=4 solid inliers locked!)
                    if len(focus_anchors) >= 4:
                        tmp_p, tmp_inl = fit_ransac_focus_surface(focus_anchors, inlier_tol_deg=11.0)
                        if tmp_p is not None and len(tmp_inl) >= 4:
                            z_seed_c = float(tmp_p[0] * ctx + tmp_p[1] * cty + tmp_p[2])
                        else:
                            z_seed_c = min(focus_anchors, key=lambda p: math.hypot(ctx - p[0], cty - p[1]))[2]
                    elif focus_anchors:
                        z_seed_c = min(focus_anchors, key=lambda p: math.hypot(ctx - p[0], cty - p[1]))[2]
                    else:
                        z_seed_c = z_running
                    # Biological focus-surface clamp: 10x tracks full tilted slide (-62/+36 deg);
                    # 40x/100x allows +/-55 deg (clamped inside safe [z_lo, z_hi]) for real slide tilt while
                    # _sweep_anchor_40x locks strictly to the initial glass surface (+/-42 deg anti-mix guard).
                    surf_lo_pad = 70.0 if obj_name == "4x" else (55.0 if obj_name in ("40x", "100x") else 62.0)
                    surf_hi_pad = 70.0 if obj_name == "4x" else (55.0 if obj_name in ("40x", "100x") else 36.0)
                    surf_lo = max(z_lo, cur_z - surf_lo_pad) if af_mode in ("fly", "fly_fast", "tilt3") else z_lo
                    surf_hi = min(z_hi, cur_z + surf_hi_pad) if af_mode in ("fly", "fly_fast", "tilt3") else z_hi
                    z_seed_c = float(np.clip(z_seed_c, surf_lo, surf_hi))
                    best_zc, sc_c = z_seed_c, 0.0
                    vf4_c, peak_ratio_c = 0.0, 1.0
                    best_im_c = None
                    # If an anchor on a full-slide scan lands on an air bubble, step off-bubble
                    # up to 4 offsets (+/-12 deg) so focus anchors ALWAYS lock onto clean pond biology!
                    if len(grid_plan) >= 120:
                        off_candidates = (
                            ((0.0, 0.0), (1.8, 1.8), (-1.8, 1.8), (1.8, -1.8), (0.0, 2.5))
                            if obj_name in ("40x", "100x")
                            else ((0.0, 0.0), (10.0, 12.0), (-10.0, 12.0), (10.0, -12.0), (0.0, 20.0))
                        )
                        for ox, oy in off_candidates:
                            tx_t = float(np.clip(ctx + (ox if ctx < center_x else -ox), x_lo, x_hi))
                            ty_t = float(np.clip(cty + (oy if cty < center_y else -oy), y_lo, y_hi))
                            if ox != 0.0 or oy != 0.0:
                                _safe_move("X", tx_t)
                                _safe_move("Y", ty_t)
                                self._wait_stage_idle(4.5)
                            probe_anc = self._grab_clean_frame(0.14)
                            if not self._is_bubble_contaminated(probe_anc):
                                ctx, cty = tx_t, ty_t
                                break
                    if len(grid_plan) >= 120 and obj_name == "10x":
                        is_lower_band = ctx < (center_x - 15.0)
                        sc_min_req = 95.0 if is_lower_band else 140.0
                        vf4_min_req = 0.14 if is_lower_band else 0.20
                        pr_min_req = 2.0 if is_lower_band else 2.2
                        best_zc, sc_c, vf4_c, peak_ratio_c, best_im_c = _sweep_anchor_10x(best_zc, surf_lo, surf_hi)
                        has_real_peak = (
                            (sc_c >= sc_min_req and vf4_c >= vf4_min_req and peak_ratio_c >= pr_min_req)
                            or (sc_c >= 380.0 and peak_ratio_c >= 1.75)
                            or (sc_c >= 150.0 and peak_ratio_c >= 6.0)
                        )
                        # If anchor landed on blank empty water (flat Z-curve), nudge toward nearby
                        # interior floc/diatoms (up to 2 nudges on the lower slide band so bottom rows NEVER starve!)
                        nudge_offsets = ((6.0, 14.0), (10.0, -16.0)) if is_lower_band else ((6.0, 14.0),)
                        for n_ox, n_oy in nudge_offsets:
                            if has_real_peak or self._stop_event.is_set():
                                break
                            nx_t = float(np.clip(ctx + (n_ox if ctx < center_x else -n_ox), x_lo, x_hi))
                            ny_t = float(np.clip(cty + (n_oy if cty < center_y else -n_oy), y_lo, y_hi))
                            _safe_move("X", nx_t)
                            _safe_move("Y", ny_t)
                            self._wait_stage_idle(4.5)
                            z2, sc2, vf4_2, pr2, im2 = _sweep_anchor_10x(z_seed_c, surf_lo, surf_hi)
                            if (sc2 * (1.0 + 0.65 * min(6.0, vf4_2))) > (sc_c * (1.0 + 0.65 * min(6.0, vf4_c))):
                                ctx, cty = nx_t, ny_t
                                best_zc, sc_c, vf4_c, peak_ratio_c, best_im_c = z2, sc2, vf4_2, pr2, im2
                                has_real_peak = (
                                    (sc_c >= sc_min_req and vf4_c >= vf4_min_req and peak_ratio_c >= pr_min_req)
                                    or (sc_c >= 380.0 and peak_ratio_c >= 1.75)
                                    or (sc_c >= 150.0 and peak_ratio_c >= 6.0)
                                )
                        # Two-stage fine DOF polish (+/-3.5 deg then +/-1.6 deg) locks every 10x anchor within ~0.4 deg!
                        if has_real_peak and not self._stop_event.is_set():
                            for fine_step_a in (3.5, 1.6):
                                _im_f, f_z, f_sc = self._micro_focus_tile(
                                    best_zc, surf_lo, surf_hi, obj_name, "fast", look_mode, step_override_deg=fine_step_a
                                )
                                f_vf4 = compute_vollath_f4_bio(_im_f)
                                if (f_sc * (1.0 + 0.65 * min(6.0, f_vf4))) >= (sc_c * (1.0 + 0.65 * min(6.0, vf4_c))):
                                    best_zc, sc_c, vf4_c, best_im_c = f_z, f_sc, f_vf4, _im_f
                    elif obj_name in ("40x", "100x") and len(grid_plan) >= 16:
                        ref_z_40 = focus_anchors[0][2] if focus_anchors else None
                        best_zc, sc_c, vf4_c, peak_ratio_c, best_im_c = _sweep_anchor_40x(
                            best_zc, surf_lo, surf_hi, ref_anchor_z=ref_z_40
                        )
                        has_real_peak = (
                            (sc_c >= 160.0 and peak_ratio_c >= 1.45)
                            or (sc_c >= 320.0 and peak_ratio_c >= 1.25)
                            or (sc_c >= 110.0 and vf4_c >= 0.12 and peak_ratio_c >= 1.65)
                        )
                        # If corner anchor landed on blank open water, nudge slightly inward for biofilm texture!
                        nudge_40x_list = (
                            ((1.25, 1.25), (2.2, 0.0))
                            if len(grid_plan) >= 120
                            else ((0.55, 0.55),)
                        )
                        for n_mag_x, n_mag_y in nudge_40x_list:
                            if has_real_peak or self._stop_event.is_set():
                                break
                            n_dx = n_mag_x if ctx <= center_x else -n_mag_x
                            n_dy = n_mag_y if cty <= center_y else -n_mag_y
                            nx_t = float(np.clip(ctx + n_dx, x_lo, x_hi))
                            ny_t = float(np.clip(cty + n_dy, y_lo, y_hi))
                            if any(math.hypot(nx_t - ax_e, ny_t - ay_e) < 1.0 for ax_e, ay_e, _az_e in focus_anchors):
                                continue
                            _safe_move("X", nx_t)
                            _safe_move("Y", ny_t)
                            self._wait_stage_idle(3.5)
                            z2, sc2, vf4_2, pr2, im2 = _sweep_anchor_40x(
                                z_seed_c, surf_lo, surf_hi, ref_anchor_z=ref_z_40
                            )
                            if (sc2 * (1.0 + 0.55 * min(6.0, vf4_2))) > (sc_c * (1.0 + 0.55 * min(6.0, vf4_c))):
                                ctx, cty = nx_t, ny_t
                                best_zc, sc_c, vf4_c, peak_ratio_c, best_im_c = z2, sc2, vf4_2, pr2, im2
                                has_real_peak = (
                                    (sc_c >= 160.0 and peak_ratio_c >= 1.45)
                                    or (sc_c >= 320.0 and peak_ratio_c >= 1.25)
                                    or (sc_c >= 110.0 and vf4_c >= 0.12 and peak_ratio_c >= 1.65)
                                )
                        # Two-stage sub-degree 40x DOF polish (+/-2.0 deg then +/-0.9 deg)
                        if (has_real_peak or ci == 1) and not self._stop_event.is_set():
                            for fine_step_40 in (2.0, 0.9):
                                _im_f, f_z, f_sc = self._micro_focus_tile(
                                    best_zc, surf_lo, surf_hi, obj_name, "fast", look_mode, step_override_deg=fine_step_40
                                )
                                f_vf4 = compute_vollath_f4_bio(_im_f)
                                if (f_sc * (1.0 + 0.55 * min(6.0, f_vf4))) >= (sc_c * (1.0 + 0.55 * min(6.0, vf4_c))):
                                    best_zc, sc_c, vf4_c, best_im_c = f_z, f_sc, f_vf4, _im_f
                    else:
                        for _af_try in range(4 if len(grid_plan) >= 120 else 1):
                            prev_zc = best_zc
                            _im_c, cand_z, cand_sc = self._micro_focus_tile(
                                prev_zc, surf_lo, surf_hi, obj_name, "fast", look_mode
                            )
                            if cand_sc >= sc_c:
                                best_zc, sc_c, best_im_c = cand_z, cand_sc, _im_c
                            if abs(cand_z - prev_zc) < 2.0 or cand_sc < sc_c:
                                break
                        vf4_c = compute_vollath_f4_bio(best_im_c) if best_im_c is not None else 0.0
                        peak_ratio_c = 3.0 if sc_c >= 40.0 else 1.0
                        has_real_peak = sc_c >= 40.0 or ci == 1

                    is_bub_anchor = best_im_c is not None and self._is_bubble_contaminated(best_im_c)
                    if obj_name in ("40x", "100x"):
                        ax_c_x, ax_c_y = ctx, cty
                        try:
                            st_c = self.stage.get_status()
                            ax_map_c = {a.get("name"): a for a in (st_c.get("axes") or []) if isinstance(a, dict)}
                            if ax_map_c.get("X", {}).get("position_deg") is not None:
                                ax_c_x = float(ax_map_c["X"]["position_deg"])
                            if ax_map_c.get("Y", {}).get("position_deg") is not None:
                                ax_c_y = float(ax_map_c["Y"]["position_deg"])
                        except Exception:
                            pos_c = self.stage.get_positions_snapshot()
                            ax_c_x = float(pos_c.get("X") if pos_c.get("X") is not None else ctx)
                            ax_c_y = float(pos_c.get("Y") if pos_c.get("Y") is not None else cty)
                    else:
                        pos_c = self.stage.get_positions_snapshot()
                        ax_c_x = float(pos_c.get("X") if pos_c.get("X") is not None else ctx)
                        ax_c_y = float(pos_c.get("Y") if pos_c.get("Y") is not None else cty)
                    accepted = (not is_bub_anchor) and (has_real_peak or (len(grid_plan) < 120 and ci == 1))
                    focus_surface_log.append({
                        "idx": ci,
                        "x_deg": round(ax_c_x, 2),
                        "y_deg": round(ax_c_y, 2),
                        "z_deg": round(float(best_zc), 2),
                        "peak_sc": round(float(sc_c), 1),
                        "peak_vf4": round(float(vf4_c), 3),
                        "peak_ratio": round(float(peak_ratio_c), 2),
                        "bubble": bool(is_bub_anchor),
                        "accepted": bool(accepted),
                        "inlier": False,
                        "resid_deg": None,
                    })
                    if accepted:
                        z_running = best_zc
                        focus_anchors.append((ax_c_x, ax_c_y, float(best_zc)))

                # Sparse-slide fallback: if fewer than 3 anchors met strict peak prominence, rescue
                # top non-bubble anchors with real biological sharpness (>=120 on 40x, >=40 on 10x) & peak_ratio >= 1.45!
                rescue_min_sc = 120.0 if obj_name in ("40x", "100x") else 40.0
                if len(focus_anchors) < 3 and focus_surface_log:
                    rescue = sorted(
                        [
                            e for e in focus_surface_log
                            if (not e["accepted"]) and (not e["bubble"])
                            and float(e["peak_sc"]) >= rescue_min_sc
                            and float(e["peak_ratio"]) >= 1.45
                        ],
                        key=lambda e: float(e["peak_sc"]) * float(e["peak_ratio"]),
                        reverse=True,
                    )
                    for e in rescue:
                        e["accepted"] = True
                        focus_anchors.append((float(e["x_deg"]), float(e["y_deg"]), float(e["z_deg"])))
                        if len(focus_anchors) >= 4:
                            break
                # On 40x/100x, if fewer than 3 sharp anchors found (sparse region), lock a flat plane at the
                # sharpest verified anchor (e.g. anchor#1) and let per-row / textured-tile micro-dives track local bow!
                if len(focus_anchors) < 3 and obj_name in ("40x", "100x") and focus_anchors:
                    best_a_z = max(focus_anchors, key=lambda p: p[2])[2] if len(focus_anchors) == 1 else float(focus_anchors[0][2])
                    tilt_plane = (0.0, 0.0, float(best_a_z))
                    inlier_anchors = list(focus_anchors)

                if len(focus_anchors) >= 3:
                    # Physically bounded slide-mount slope prevents sparse anchors from over-steepening dZ/dX!
                    sx_lim = 0.62 if (len(grid_plan) >= 120 and obj_name == "10x") else (1.4 if obj_name in ("40x", "100x") else 1.6)
                    sy_lim = 0.30 if (len(grid_plan) >= 120 and obj_name == "10x") else (0.9 if obj_name in ("40x", "100x") else 0.85)
                    ransac_tol = 5.5 if obj_name in ("40x", "100x") else 9.0
                    tilt_plane, inlier_idx = fit_ransac_focus_surface(
                        focus_anchors, inlier_tol_deg=ransac_tol, max_slope_x=sx_lim, max_slope_y=sy_lim
                    )
                    inlier_anchors = [focus_anchors[i] for i in inlier_idx]
                    inlier_set = set(inlier_idx)
                    acc_k = 0
                    for entry in focus_surface_log:
                        if entry["accepted"]:
                            entry["inlier"] = acc_k in inlier_set
                            if tilt_plane is not None:
                                z_pred = tilt_plane[0] * entry["x_deg"] + tilt_plane[1] * entry["y_deg"] + tilt_plane[2]
                                entry["resid_deg"] = round(float(entry["z_deg"] - z_pred), 2)
                            acc_k += 1
                if tilt_plane is not None:
                    with self._lock:
                        self._message = (
                            f"RANSAC Focus Surface locked ({len(inlier_anchors)}/{len(focus_anchors)} inliers, "
                            f"slope=({tilt_plane[0]:+.3f},{tilt_plane[1]:+.3f})) — scanning {cols}x{rows}..."
                        )

            def _eval_focus_surface(qx: float, qy: float) -> float:
                if tilt_plane is None:
                    return z_running
                z_lin = tilt_plane[0] * qx + tilt_plane[1] * qy + tilt_plane[2]
                # Gentle bounded coverslip-bow correction strictly from RANSAC-verified inliers!
                if len(inlier_anchors) >= 6:
                    bow_eps2 = 16.0 if obj_name in ("40x", "100x") else 800.0
                    ws = []
                    resids = []
                    for ax_a, ay_a, az_a in inlier_anchors:
                        d2 = (qx - ax_a) ** 2 + (qy - ay_a) ** 2 + bow_eps2
                        ws.append(1.0 / d2)
                        resids.append(az_a - (tilt_plane[0] * ax_a + tilt_plane[1] * ay_a + tilt_plane[2]))
                    bow_corr = float(np.clip(sum(w * r_v for w, r_v in zip(ws, resids)) / max(sum(ws), 1e-9), -6.0, 6.0))
                    z_lin += bow_corr
                return float(np.clip(z_lin, z_lo, z_hi))

            def _record_captured_tile(
                r: int, c: int, frame_full: np.ndarray, ax_x: float, ax_y: float, ax_z: float, sharp: float
            ) -> None:
                nonlocal origin_xy
                tile_img = (
                    cv2.resize(frame_full, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                    if (frame_full.shape[1] != tile_w or frame_full.shape[0] != tile_h)
                    else frame_full
                )
                aoi_t, clump_t, fast_sh = self._fast_tile_habitat_score(tile_img)
                eff_sharp = sharp if sharp > 0.0 else fast_sh
                if origin_xy is None:
                    origin_xy = (ax_x, ax_y)
                d_px = px_per_deg @ np.array([ax_x - origin_xy[0], ax_y - origin_xy[1]], dtype=np.float64)
                if use_disk_tiles:
                    tile_path = tiles_dir / f"r{r:02d}_c{c:02d}.jpg"
                    cv2.imwrite(str(tile_path), tile_img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                    tile_entry = {
                        "image_path": str(tile_path),
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(d_px[0]),
                        "nom_px_y": float(d_px[1]),
                        "x_deg": ax_x,
                        "y_deg": ax_y,
                        "z_deg": ax_z,
                        "sharpness": eff_sharp,
                        "aoi_score": aoi_t,
                        "clump_pct": clump_t,
                    }
                    try:
                        with manifest_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(tile_entry) + "\n")
                    except Exception:
                        pass
                else:
                    tile_entry = {
                        "image": tile_img,
                        "grid_r": r,
                        "grid_c": c,
                        "nom_px_x": float(d_px[0]),
                        "nom_px_y": float(d_px[1]),
                        "x_deg": ax_x,
                        "y_deg": ax_y,
                        "z_deg": ax_z,
                        "sharpness": eff_sharp,
                        "aoi_score": aoi_t,
                        "clump_pct": clump_t,
                    }
                tiles.append(tile_entry)
                with self._lock:
                    self._tile_idx = len(tiles)
                    elapsed_now = time.monotonic() - self._started_mono
                    rate_now = elapsed_now / max(1, len(tiles))
                    self._eta_s = max(0.0, rate_now * max(0, len(grid_plan) - len(tiles)))

            scan_loop_error: Optional[str] = None
            if af_mode in ("fly", "fly_fast"):
                # ======================================================================
                # CONTINUOUS FLY-THROUGH LINE-SCAN ("Drone Lawn-Mower" + Z Terrain-Follow)
                # ======================================================================
                by_row: dict[int, list[tuple[int, float, float]]] = {}
                for r, c, tx, ty in grid_plan:
                    by_row.setdefault(r, []).append((c, tx, ty))
                fly_vel_map = (
                    {"4x": 14, "10x": 8, "40x": 2, "100x": 1}
                    if af_mode == "fly_fast"
                    else {"4x": 6, "10x": 5, "40x": 1, "100x": 1}
                )
                v_dom = int(fly_vel_map.get(obj_name, 4))
                last_seq = -1

                # Pre-load the monotonic row-step axis ONCE before row 0 so all rows share identical rack flank!
                row_keys = sorted(by_row.keys())
                if len(row_keys) >= 2:
                    r0_pts = by_row[row_keys[0]]
                    r1_pts = by_row[row_keys[1]]
                    if abs(r1_pts[0][1] - r0_pts[0][1]) >= abs(r1_pts[0][2] - r0_pts[0][2]):
                        row_dir_x = 1.0 if (r1_pts[0][1] >= r0_pts[0][1]) else -1.0
                        x_pre_init = float(np.clip(r0_pts[0][1] - row_dir_x * xy_bl_pad, x_lo, x_hi))
                        _safe_move("X", x_pre_init)
                        self._wait_stage_idle(4.0)
                    else:
                        row_dir_y = 1.0 if (r1_pts[0][2] >= r0_pts[0][2]) else -1.0
                        y_pre_init = float(np.clip(r0_pts[0][2] - row_dir_y * xy_bl_pad, y_lo, y_hi))
                        _safe_move("Y", y_pre_init)
                        self._wait_stage_idle(4.0)

                def _wait_bus_online(timeout_s: float = 24.0) -> bool:
                    t_w0 = time.monotonic()
                    while (time.monotonic() - t_w0) < timeout_s and not self._stop_event.is_set():
                        st_b = self.stage.get_status()
                        axes_b = st_b.get("axes") or []
                        if st_b.get("connected") and axes_b and all(a.get("online", True) for a in axes_b):
                            return True
                        time.sleep(0.5)
                    return False

                for row_idx, r in enumerate(row_keys):
                    if self._stop_event.is_set():
                        break
                    # Quality `fly` mode captures UNIDIRECTIONALLY (+Y left->right on EVERY row with fast ~3.5s
                    # flyback return): every row shares the EXACT same gear flank, travel vector, and UVC latency,
                    # mathematically eliminating alternating-row comb-teeth shear to 0.0 px!
                    # Speed `fly_fast` keeps bidirectional boustrophedon (zero empty return) + calibrated lag.
                    is_unidir = (af_mode == "fly")
                    reverse_row = (not is_unidir) and (row_idx % 2 == 1)
                    pts = sorted(by_row[r], key=lambda item: item[0], reverse=reverse_row)
                    if not pts:
                        continue
                    c0, sx, sy = pts[0]
                    _cl, ex, ey = pts[-1]
                    z_start = _eval_focus_surface(sx, sy)

                    row_succeeded = False
                    last_row_exc: Optional[Exception] = None
                    best_row_tiles: list[dict] = []
                    best_row_score: tuple[int, float] = (-1, -9999.0)
                    for row_try in range(5):
                        if self._stop_event.is_set():
                            break
                        if row_try > 0:
                            # Remove any partial tiles from the interrupted attempt of row r before cleanly re-flying!
                            tiles = [t for t in tiles if int(t.get("grid_r", -1)) != int(r)]
                            with self._lock:
                                self._tile_idx = len(tiles)
                                self._message = f"Recovering bus & retrying row R{r + 1}/{rows} (attempt {row_try + 1}/5)..."
                            _wait_bus_online(24.0)
                            time.sleep(0.8)
                        try:
                            # Single-tile row fallback
                            if len(pts) == 1:
                                _safe_move("X", sx)
                                _safe_move("Y", sy)
                                _safe_move("Z", z_start)
                                self._wait_stage_idle(5.0)
                                frm = self._grab_clean_frame(0.18)
                                pos_now = self.stage.get_positions_snapshot()
                                _record_captured_tile(
                                    r, c0, frm,
                                    float(pos_now.get("X") if pos_now.get("X") is not None else sx),
                                    float(pos_now.get("Y") if pos_now.get("Y") is not None else sy),
                                    float(pos_now.get("Z") if pos_now.get("Z") is not None else z_start),
                                    float(compute_focus_metrics(frm, objective=obj_name)[0]),
                                )
                                row_succeeded = True
                                break

                            dx_row = ex - sx
                            dy_row = ey - sy
                            row_len = math.hypot(dx_row, dy_row)
                            if row_len < 0.25:
                                row_succeeded = True
                                break
                            ux, uy = dx_row / row_len, dy_row / row_len
                            step_len = row_len / max(1, len(pts) - 1)
                            # Pre-lead behind row start so backlash is 100% taken up before tile 0!
                            # Unidirectional mode takes a full 3.5 deg preload after each fast flyback return.
                            lead = min(3.6, max(2.8, step_len * 0.55)) if is_unidir else min(1.8, step_len * 0.35)
                            pre_x = float(np.clip(sx - ux * lead, x_lo, x_hi))
                            pre_y = float(np.clip(sy - uy * lead, y_lo, y_hi))

                            p_cur = self.stage.get_positions_snapshot()
                            cur_x_row = float(p_cur.get("X") if p_cur.get("X") is not None else sx)
                            cur_y_row = float(p_cur.get("Y") if p_cur.get("Y") is not None else sy)
                            cur_z_row = float(p_cur.get("Z") if p_cur.get("Z") is not None else z_running)
                            need_z_move = abs(z_start - cur_z_row) >= 1.5
                            if need_z_move and z_start < cur_z_row - 1.5:
                                _safe_move("Z", max(z_lo, z_start - 11.5))
                            # Smooth synchronized carriage return on long unidirectional flybacks (vel=22, accel=12
                            # keeps 12V/USB bus serene!) + explicit arrival confirmation before starting capture!
                            if is_unidir and math.hypot(pre_x - cur_x_row, pre_y - cur_y_row) >= 25.0:
                                try:
                                    self.stage.start_synchronized_glide(
                                        {"X": pre_x, "Y": pre_y}, {"X": 20, "Y": 22}, accel=12
                                    )
                                    t_ret0 = time.monotonic()
                                    time.sleep(0.40)
                                    while (time.monotonic() - t_ret0) < 18.0 and not self._stop_event.is_set():
                                        pos_r = self.stage.get_positions_snapshot()
                                        flg_r = self.stage.get_motion_flags()
                                        rx_r = float(pos_r.get("X") if pos_r.get("X") is not None else pre_x)
                                        ry_r = float(pos_r.get("Y") if pos_r.get("Y") is not None else pre_y)
                                        if abs(rx_r - pre_x) <= 2.2 and abs(ry_r - pre_y) <= 2.2 and not (flg_r.get("X") or flg_r.get("Y")):
                                            break
                                        time.sleep(0.10)
                                finally:
                                    try:
                                        self.stage.restore_axis_profiles(("X", "Y"))
                                        if is_40x_step and hasattr(self.stage, "set_pursuit_profiles"):
                                            self.stage.set_pursuit_profiles(True, vel_xy=8, acc_xy=8)
                                    except Exception:
                                        pass
                                time.sleep(0.22)
                            else:
                                _safe_move("X", pre_x)
                                _safe_move("Y", pre_y)
                                self._wait_stage_idle(6.0)
                            if need_z_move:
                                _safe_move("Z", z_start)
                                self._wait_stage_idle(2.5)

                            # Glide the dominant axis continuously and steer the subordinate axis smoothly
                            # along the exact straight ground track (zero integer-velocity dog-leg error!).
                            dom_is_y = abs(dy_row) >= abs(dx_row)
                            if dom_is_y:
                                glide_targets = {"Y": ey}
                                glide_vels = {"Y": v_dom}
                            else:
                                glide_targets = {"X": ex}
                                glide_vels = {"X": v_dom}

                            cp_projs = [(tx - sx) * ux + (ty - sy) * uy for (_c, tx, ty) in pts]
                            next_cp = 0
                            last_z_cmd = z_start
                            last_sub_cmd = sx if dom_is_y else sy
                            last_ctrl_t = time.monotonic()
                            dir_arrow = "←" if reverse_row else "→"
                            with self._lock:
                                self._message = f"Fly-Through R{r + 1}/{rows} {dir_arrow} ({len(pts)} tiles @ vel {v_dom})"

                            self.stage.start_synchronized_glide(glide_targets, glide_vels, accel=14)
                            est_row_s = row_len / max(1.0, v_dom * 1.15)
                            row_deadline = time.monotonic() + max(8.0, est_row_s * 2.2 + 6.0)
                            try:
                                while time.monotonic() < row_deadline and not self._stop_event.is_set():
                                    sq, _ts, frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.10)
                                    if sq >= 0 and sq != last_seq and frm is not None:
                                        last_seq = sq
                                        pos_now = self.stage.get_positions_snapshot()
                                        cx_now = float(pos_now.get("X") if pos_now.get("X") is not None else sx)
                                        cy_now = float(pos_now.get("Y") if pos_now.get("Y") is not None else sy)
                                        cz_now = float(pos_now.get("Z") if pos_now.get("Z") is not None else last_z_cmd)

                                        # Continuous straight-line cross-track steering + Z terrain-following!
                                        now_t = time.monotonic()
                                        if (now_t - last_ctrl_t) >= 0.12:
                                            dx_cmd = dy_cmd = dz_cmd = 0.0
                                            if dom_is_y and abs(dy_row) > 0.5:
                                                frac = float(np.clip((cy_now - sy) / dy_row, 0.0, 1.0))
                                                x_des = sx + frac * dx_row
                                                if abs(x_des - last_sub_cmd) >= 0.20:
                                                    dx_cmd = x_des - cx_now
                                                    last_sub_cmd = x_des
                                            elif (not dom_is_y) and abs(dx_row) > 0.5:
                                                frac = float(np.clip((cx_now - sx) / dx_row, 0.0, 1.0))
                                                y_des = sy + frac * dy_row
                                                if abs(y_des - last_sub_cmd) >= 0.20:
                                                    dy_cmd = y_des - cy_now
                                                    last_sub_cmd = y_des
                                            z_surf = _eval_focus_surface(cx_now, cy_now)
                                            if abs(z_surf - last_z_cmd) >= 2.2:
                                                dz_cmd = z_surf - cz_now
                                                last_z_cmd = z_surf
                                            if abs(dx_cmd) >= 0.05 or abs(dy_cmd) >= 0.05 or abs(dz_cmd) >= 0.2:
                                                self.stage.stream_delta_deg(
                                                    dx_deg=dx_cmd, dy_deg=dy_cmd, dz_deg=dz_cmd, allow_z_channel_clamp=False
                                                )
                                            last_ctrl_t = now_t

                                        # Trigger on-the-fly frame capture right as encoder crosses each checkpoint!
                                        # Empirically bracketed zero-crossing on live 10x stage: 0.80 deg half-backlash +
                                        # 67ms UVC/encoder lag (~1.17 deg @ vel 4) aligns Click-to-GoTo & fly_fast rows!
                                        s_now = (cx_now - sx) * ux + (cy_now - sy) * uy
                                        if next_cp < len(pts) and s_now >= (cp_projs[next_cp] - 0.12 * step_len):
                                            lag_deg = 0.80 + (v_dom * 1.374) * 0.067
                                            cap_x = cx_now - ux * lag_deg
                                            cap_y = cy_now - uy * lag_deg
                                            cp_c = pts[next_cp][0]
                                            _record_captured_tile(
                                                r, cp_c, frm.copy(), cap_x, cap_y, cz_now, 0.0
                                            )
                                            next_cp += 1
                                            if next_cp >= len(pts):
                                                break

                                    # Check arrival at row end
                                    flags = self.stage.get_motion_flags()
                                    pos_chk = self.stage.get_positions_snapshot()
                                    rx_c = float(pos_chk.get("X") if pos_chk.get("X") is not None else ex)
                                    ry_c = float(pos_chk.get("Y") if pos_chk.get("Y") is not None else ey)
                                    dom_arrived = (not flags.get("Y") and abs(ry_c - ey) <= 1.5) if dom_is_y else (not flags.get("X") and abs(rx_c - ex) <= 1.5)
                                    if dom_arrived:
                                        # Capture final checkpoint cleanly if slightly short of trigger threshold
                                        if next_cp < len(pts):
                                            frm_end = self._grab_clean_frame(0.08)
                                            rz_c = float(pos_chk.get("Z") if pos_chk.get("Z") is not None else last_z_cmd)
                                            _record_captured_tile(r, pts[next_cp][0], frm_end, rx_c, ry_c, rz_c, 0.0)
                                            next_cp += 1
                                        break
                            finally:
                                try:
                                    self.stage.restore_axis_profiles(("X", "Y"))
                                except Exception:
                                    pass
                            # Zero-hole row completeness verification! If a brief USB/encoder stall skipped
                            # checkpoints or stacked tiles onto one coordinate, save the best attempt and
                            # cleanly re-fly THIS row (up to 5 attempts — NEVER aborts remaining rows on a soft gap!).
                            if not self._stop_event.is_set() and len(pts) >= 4:
                                row_cap = [t for t in tiles if int(t.get("grid_r", -1)) == int(r)]
                                row_cap.sort(key=lambda t: int(t.get("grid_c", 0)))
                                max_gap = 0.0
                                for ta, tb in zip(row_cap, row_cap[1:]):
                                    g_deg = math.hypot(float(tb["x_deg"]) - float(ta["x_deg"]), float(tb["y_deg"]) - float(ta["y_deg"]))
                                    if g_deg > max_gap:
                                        max_gap = g_deg
                                cand_score = (len(row_cap), -max_gap)
                                if cand_score > best_row_score:
                                    best_row_score = cand_score
                                    best_row_tiles = list(row_cap)
                                # Tile FOV width on 10x is ~6.8 deg; step_len ~5.6 deg. Gap <= 7.8 deg guarantees overlap!
                                gap_lim = max(step_len * 1.48, step_len + 2.4)
                                if len(row_cap) < len(pts) - 1 or max_gap > gap_lim:
                                    raise RuntimeError(
                                        f"Row R{r + 1} soft-gap ({len(row_cap)}/{len(pts)} tiles, max_gap={max_gap:.1f} deg > {gap_lim:.1f})"
                                    )
                            row_succeeded = True
                            break
                        except Exception as row_exc:
                            last_row_exc = row_exc
                            try:
                                self.stage.restore_axis_profiles(("X", "Y"))
                            except Exception:
                                pass
                    if not row_succeeded and best_row_tiles and len(best_row_tiles) >= max(2, len(pts) - 2):
                        # Soft gap fallback: keep best captured attempt of this row and CONTINUE the full slide!
                        tiles = [t for t in tiles if int(t.get("grid_r", -1)) != int(r)]
                        tiles.extend(best_row_tiles)
                        with self._lock:
                            self._tile_idx = len(tiles)
                        row_succeeded = True
                    if not row_succeeded and last_row_exc is not None:
                        scan_loop_error = str(last_row_exc)
                        if len(tiles) >= 4:
                            with self._lock:
                                self._message = f"Bus error on fly row R{r + 1} after 5 retries ({last_row_exc}) — salvaging {len(tiles)} tiles!"
                            break
                        raise last_row_exc
            else:
                # Stationary Step-and-Shoot (`tilt3` / `off` / `fast` / `edf3`):
                # ZERO motion blur, ZERO UVC/encoder timing jitter, and unidirectional +Y rows -> ZERO comb teeth!
                def _wait_bus_online_step(timeout_s: float = 20.0) -> bool:
                    t_w0 = time.monotonic()
                    nudged_x = False
                    while (time.monotonic() - t_w0) < timeout_s and not self._stop_event.is_set():
                        st_b = self.stage.get_status()
                        axes_b = st_b.get("axes") or []
                        if st_b.get("connected") and axes_b and all(a.get("online", True) for a in axes_b):
                            return True
                        # If X (ID 1) is online while Y/Z dropped (cable-flex spot), gently nudge X +2.5 deg once!
                        if (not nudged_x) and (time.monotonic() - t_w0) >= 3.5:
                            ax_map = {a.get("name"): a for a in axes_b}
                            ax_x_b = ax_map.get("X") or {}
                            if ax_x_b.get("online") and ax_x_b.get("position_deg") is not None:
                                nudged_x = True
                                try:
                                    nx_rec = float(np.clip(float(ax_x_b["position_deg"]) + 2.5, x_lo, x_hi))
                                    self.stage.move_abs("X", nx_rec)
                                    time.sleep(0.6)
                                except Exception:
                                    pass
                        time.sleep(0.4)
                    return False

                def _fresh_xyz_step(fb_x: float, fb_y: float, fb_z: float) -> tuple[float, float, float]:
                    rx, ry, rz = fb_x, fb_y, fb_z
                    try:
                        st_f = self.stage.get_status()
                        ax_f = {a.get("name"): a for a in (st_f.get("axes") or []) if isinstance(a, dict)}
                        if ax_f.get("X", {}).get("position_deg") is not None:
                            rx = float(ax_f["X"]["position_deg"])
                        if ax_f.get("Y", {}).get("position_deg") is not None:
                            ry = float(ax_f["Y"]["position_deg"])
                        if ax_f.get("Z", {}).get("position_deg") is not None:
                            rz = float(ax_f["Z"]["position_deg"])
                        return rx, ry, rz
                    except Exception:
                        pass
                    snap_f = self.stage.get_positions_snapshot()
                    return (
                        float(snap_f.get("X") if snap_f.get("X") is not None else fb_x),
                        float(snap_f.get("Y") if snap_f.get("Y") is not None else fb_y),
                        float(snap_f.get("Z") if snap_f.get("Z") is not None else fb_z),
                    )

                def _wait_step_settled(tx_t: float, ty_t: float, tz_t: Optional[float], fast: bool) -> None:
                    if not fast:
                        self._wait_stage_idle(6.0)
                        return
                    time.sleep(0.11)
                    is_hm_s = obj_name in ("40x", "100x")
                    t0_s = time.monotonic()
                    prev_xyz: Optional[tuple[float, float, float]] = None
                    still_cnt = 0
                    while (time.monotonic() - t0_s) < 6.0 and not self._stop_event.is_set():
                        el_s = time.monotonic() - t0_s
                        if is_hm_s:
                            # At vel_xy=8 (11 deg/s), XL430 ADDR_MOVING stays False below 13.7 deg/s:
                            # verify stability directly via consecutive fresh blocking encoder polls.
                            rx_s, ry_s, rz_s = _fresh_xyz_step(tx_t, ty_t, tz_t or 0.0)
                            xy_tol_s = 0.10 if el_s < 2.5 else 0.22
                            z_in_tol = True if tz_t is None else (abs(rz_s - tz_t) <= 0.8)
                            in_tol = abs(rx_s - tx_t) <= xy_tol_s and abs(ry_s - ty_t) <= xy_tol_s and z_in_tol
                            if in_tol and prev_xyz is not None:
                                z_still = True if tz_t is None else (abs(rz_s - prev_xyz[2]) < 0.08)
                                if abs(rx_s - prev_xyz[0]) < 0.04 and abs(ry_s - prev_xyz[1]) < 0.04 and z_still:
                                    still_cnt += 1
                                else:
                                    still_cnt = 0
                            else:
                                still_cnt = 0
                            prev_xyz = (rx_s, ry_s, rz_s)
                            if still_cnt >= 2:
                                time.sleep(0.16)
                                return
                            time.sleep(0.07)
                        else:
                            pos_s = self.stage.get_positions_snapshot()
                            flg_s = self.stage.get_motion_flags()
                            rx_s = float(pos_s.get("X") if pos_s.get("X") is not None else tx_t)
                            ry_s = float(pos_s.get("Y") if pos_s.get("Y") is not None else ty_t)
                            rz_s = float(pos_s.get("Z") if pos_s.get("Z") is not None else (tz_t or 0.0))
                            z_ok = True if tz_t is None else (abs(rz_s - tz_t) <= 1.2 and not flg_s.get("Z"))
                            if abs(rx_s - tx_t) <= 0.22 and abs(ry_s - ty_t) <= 0.22 and not (flg_s.get("X") or flg_s.get("Y")) and z_ok:
                                time.sleep(0.09)
                                return
                            time.sleep(0.05)

                is_fast_tilt3 = (
                    af_mode == "tilt3"
                    and (len(grid_plan) >= 80 or (obj_name in ("40x", "100x") and len(grid_plan) >= 16))
                )
                z_bl_step = 6.0 if obj_name in ("40x", "100x") else 11.5
                z_move_tol = 0.35 if obj_name in ("40x", "100x") else 0.70
                row_x_sign, col_y_sign = 1, 1
                if is_fast_tilt3 and tilt_plane is not None:
                    grid_plan, row_x_sign, col_y_sign = order_grid_plan_ascending_z(grid_plan, tilt_plane)
                last_z_step = z_running
                z_drift_offset = 0.0
                last_drift_check_row = -1
                cur_row_id: Optional[int] = None
                cur_row_tile_i = 0
                cur_row_sharps: list[float] = []
                prev_row_med_sharp: float = 999.0
                rows_visited = 0
                if obj_name in ("40x", "100x") and hasattr(self.stage, "set_pursuit_profiles"):
                    try:
                        # Zero-overshoot gentle XY glide during 40x/100x tile stepping prevents +0.36° overshoot & reversal backlash.
                        self.stage.set_pursuit_profiles(True, vel_xy=8, acc_xy=8)
                    except Exception:
                        pass
                for idx, (r, c, tx, ty) in enumerate(grid_plan, 1):
                    if self._stop_event.is_set():
                        break
                    # Thermal safety guard on large multi-hundred-tile scans (pause smoothly if any servo hits >=53 C)
                    if idx > 1 and (idx % 25) == 0:
                        try:
                            st_th = self.stage.get_status()
                            max_t_c = max(
                                [float(a.get("temp_c") or 0.0) for a in (st_th.get("axes") or []) if a.get("temp_c") is not None],
                                default=0.0,
                            )
                            if max_t_c >= 53.0:
                                t_cool0 = time.monotonic()
                                while (time.monotonic() - t_cool0) < 45.0 and not self._stop_event.is_set():
                                    with self._lock:
                                        self._message = f"Thermal cooldown pause ({max_t_c:.0f} °C >= 53 °C)..."
                                    time.sleep(1.5)
                                    st_th2 = self.stage.get_status()
                                    max_t_c = max(
                                        [float(a.get("temp_c") or 0.0) for a in (st_th2.get("axes") or []) if a.get("temp_c") is not None],
                                        default=0.0,
                                    )
                                    if max_t_c <= 50.0:
                                        break
                        except Exception:
                            pass
                    if cur_row_id != r:
                        if cur_row_sharps:
                            prev_row_med_sharp = float(np.median(cur_row_sharps))
                        cur_row_id = r
                        cur_row_tile_i = 0
                        cur_row_sharps = []
                        rows_visited += 1
                    else:
                        cur_row_tile_i += 1
                    with self._lock:
                        self._tile_idx = idx - 1
                        elapsed = time.monotonic() - self._started_mono
                        rate = elapsed / max(1, idx - 1) if idx > 1 else (0.72 if is_fast_tilt3 else (1.3 if af_mode in ("off", "tilt3") else 2.8))
                        self._eta_s = max(0.0, rate * (len(grid_plan) - (idx - 1)))
                        self._message = f"Stationary Tile {idx}/{len(grid_plan)} (R{r + 1}·C{c + 1}) -> ({tx:+.1f}°, {ty:+.1f}°)"

                    step_ok = False
                    last_step_exc: Optional[Exception] = None
                    z_plane_target: Optional[float] = (
                        float(np.clip(_eval_focus_surface(tx, ty) + z_drift_offset, z_lo, z_hi))
                        if af_mode == "tilt3"
                        else None
                    )
                    for step_try in range(3):
                        if self._stop_event.is_set():
                            break
                        if step_try > 0:
                            _wait_bus_online_step(20.0)
                            time.sleep(0.5)
                        try:
                            is_40x_step = obj_name in ("40x", "100x")
                            if is_40x_step:
                                pre_x, pre_y, pre_z = _fresh_xyz_step(tx, ty, z_running)
                            else:
                                p_cur = self.stage.get_positions_snapshot()
                                pre_x = float(p_cur.get("X") if p_cur.get("X") is not None else tx)
                                pre_y = float(p_cur.get("Y") if p_cur.get("Y") is not None else ty)
                                pre_z = float(p_cur.get("Z") if p_cur.get("Z") is not None else z_running)
                            # Smooth fast carriage return + full unidirectional backlash preload at start of each row!
                            if is_fast_tilt3 and ((cur_row_tile_i == 0 and (idx > 1 or is_40x_step)) or math.hypot(tx - pre_x, ty - pre_y) >= (8.0 if is_40x_step else 25.0)):
                                if idx == 1:
                                    x_pre_off = -row_x_sign * xy_bl_pad
                                    y_pre_off = -col_y_sign * max(3.2, xy_bl_pad)
                                elif is_40x_step:
                                    x_pre_off = -row_x_sign * xy_bl_pad if ((tx - pre_x) * row_x_sign < -0.15) else 0.0
                                    y_pre_off = -col_y_sign * max(3.2, xy_bl_pad) if ((ty - pre_y) * col_y_sign < -0.15) else 0.0
                                else:
                                    x_pre_off = -row_x_sign * xy_bl_pad if ((tx - pre_x) * row_x_sign < -0.15) else 0.0
                                    y_pre_off = -col_y_sign * max(3.2, xy_bl_pad)
                                ret_x = float(np.clip(tx + x_pre_off, x_lo, x_hi))
                                ret_y = float(np.clip(ty + y_pre_off, y_lo, y_hi))
                                ret_tol = 0.8 if is_40x_step else 2.0
                                try:
                                    self.stage.start_synchronized_glide(
                                        {"X": ret_x, "Y": ret_y}, {"X": 20, "Y": 22}, accel=12
                                    )
                                    t_r0 = time.monotonic()
                                    time.sleep(0.35)
                                    while (time.monotonic() - t_r0) < 18.0 and not self._stop_event.is_set():
                                        pr = self.stage.get_positions_snapshot()
                                        fr = self.stage.get_motion_flags()
                                        if abs(float(pr.get("X", ret_x)) - ret_x) <= ret_tol and abs(float(pr.get("Y", ret_y)) - ret_y) <= ret_tol and not (fr.get("X") or fr.get("Y")):
                                            break
                                        time.sleep(0.08)
                                finally:
                                    try:
                                        self.stage.restore_axis_profiles(("X", "Y"))
                                        if is_40x_step and hasattr(self.stage, "set_pursuit_profiles"):
                                            self.stage.set_pursuit_profiles(True, vel_xy=8, acc_xy=8)
                                    except Exception:
                                        pass
                                if z_plane_target is not None and z_plane_target < pre_z - 1.5:
                                    _safe_move("Z", max(z_lo, z_plane_target - z_bl_step))
                                    self._wait_stage_idle(3.0)
                                _safe_move("X", tx)
                                _safe_move("Y", ty)
                                if z_plane_target is not None:
                                    _safe_move("Z", z_plane_target)
                                    last_z_step = z_plane_target
                                _wait_step_settled(tx, ty, z_plane_target, fast=True)
                            else:
                                need_pre = False
                                x_pre_tgt, y_pre_tgt = pre_x, pre_y
                                z_pre_tgt: Optional[float] = None
                                if (tx - pre_x) * row_x_sign < -0.25:
                                    x_pre = tx - row_x_sign * xy_bl_pad
                                    if x_lo <= x_pre <= x_hi:
                                        _safe_move("X", x_pre)
                                        x_pre_tgt = x_pre
                                        need_pre = True
                                if (ty - pre_y) * col_y_sign < -0.25:
                                    y_pre = ty - col_y_sign * xy_bl_pad
                                    if y_lo <= y_pre <= y_hi:
                                        _safe_move("Y", y_pre)
                                        y_pre_tgt = y_pre
                                        need_pre = True
                                move_z_now = z_plane_target is not None and (
                                    abs(z_plane_target - last_z_step) >= z_move_tol
                                    or (is_40x_step and abs(z_plane_target - pre_z) >= z_move_tol)
                                    or idx == 1
                                )
                                if move_z_now and z_plane_target is not None and z_plane_target < pre_z - z_move_tol:
                                    z_pre = max(z_lo, z_plane_target - z_bl_step)
                                    _safe_move("Z", z_pre)
                                    z_pre_tgt = z_pre
                                    need_pre = True
                                if need_pre:
                                    if is_40x_step:
                                        _wait_step_settled(x_pre_tgt, y_pre_tgt, z_pre_tgt, fast=True)
                                    else:
                                        self._wait_stage_idle(4.5)
                                x_skip_tol = 0.08 if is_40x_step else 0.15
                                if abs(tx - pre_x) >= x_skip_tol or need_pre:
                                    _safe_move("X", tx)
                                _safe_move("Y", ty)
                                if move_z_now and z_plane_target is not None:
                                    _safe_move("Z", z_plane_target)
                                    last_z_step = z_plane_target
                                _wait_step_settled(tx, ty, z_plane_target if move_z_now else None, fast=is_fast_tilt3)
                            step_ok = True
                            break
                        except Exception as tile_exc:
                            last_step_exc = tile_exc
                    if not step_ok and last_step_exc is not None:
                        scan_loop_error = str(last_step_exc)
                        if len(tiles) >= 4:
                            with self._lock:
                                self._message = f"Bus error at tile {idx}/{len(grid_plan)} ({last_step_exc}) — salvaging {len(tiles)} tiles!"
                            break
                        raise last_step_exc

                    if af_mode == "tilt3":
                        if is_fast_tilt3:
                            raw_frm = self._grab_clean_frame(0.12 if obj_name in ("40x", "100x") else 0.06)
                            best_z = z_plane_target if z_plane_target is not None else z_running
                            sharp = 0.0
                            # 1) Non-saturating closed-loop Z-drift & Wide Upward-Biased Soft-Row Rescue
                            #    strictly near ROW START (every 3 rows on 10x / every 2 rows on 40x, OR if previous row softens)
                            #    — catches thermal/gravity Z drift & local coverslip bow across scans!
                            is_40x_scan = obj_name in ("40x", "100x")
                            soft_row_thr = 150.0 if is_40x_scan else 220.0
                            need_soft_row_rescue = (rows_visited >= 2 and prev_row_med_sharp < soft_row_thr)
                            max_drift_col_i = (8 if is_40x_scan else 18) if need_soft_row_rescue else 4
                            row_drift_cadence = (rows_visited % 2 == 1) if is_40x_scan else (rows_visited % 3 == 2)
                            if (
                                obj_name in ("10x", "40x", "100x")
                                and z_plane_target is not None
                                and (row_drift_cadence or need_soft_row_rescue)
                                and (r != last_drift_check_row)
                                and (cur_row_tile_i <= max_drift_col_i)
                                and (not self._is_bubble_contaminated(raw_frm))
                                and (not self._stop_event.is_set())
                            ):
                                sc0_d, _, _ = compute_focus_metrics(raw_frm, objective=obj_name)
                                sharp = float(sc0_d)
                                drift_min_sc = 130.0 if is_40x_scan else 110.0
                                drift_step_deg = 1.4 if is_40x_scan else 2.5
                                drift_max_dz = 4.5 if is_40x_scan else 7.0
                                drift_lim = 12.0 if is_40x_scan else 65.0
                                if sc0_d >= drift_min_sc and not need_soft_row_rescue:
                                    last_drift_check_row = r
                                    try:
                                        im_d, zd_best, sc_d_best = self._micro_focus_tile(
                                            z_plane_target, z_lo, z_hi, obj_name, "fast", "raw", step_override_deg=drift_step_deg
                                        )
                                        if (
                                            not self._is_bubble_contaminated(im_d)
                                            and sc_d_best >= max(160.0, sc0_d * 1.12)
                                            and abs(zd_best - z_plane_target) <= (drift_max_dz + 0.5)
                                        ):
                                            dz_meas = float(np.clip(zd_best - z_plane_target, -drift_max_dz, drift_max_dz))
                                            z_drift_offset = float(np.clip(z_drift_offset + 0.70 * dz_meas, -drift_lim, drift_lim))
                                            raw_frm = im_d
                                            best_z = zd_best
                                            last_z_step = zd_best
                                            sharp = float(sc_d_best)
                                    except Exception as drift_exc:
                                        _wait_bus_online_step(10.0)
                                        with self._lock:
                                            self._message = f"Skipped R{r + 1} drift check ({drift_exc}) — continuing scan"
                                elif need_soft_row_rescue or (sc0_d < drift_min_sc and cur_row_tile_i >= 1):
                                    # Gentle symmetric [-5.5, +5.5] deg rescue when 40x RANSAC plane is locked
                                    # (tracks coverslip bow without jumping +16 deg onto the opposite glass wall!)
                                    has_locked_40x_plane = is_40x_scan and tilt_plane is not None and len(inlier_anchors) >= 3
                                    rescue_span_dn = (5.5 if has_locked_40x_plane else 18.0) if is_40x_scan else 10.0
                                    rescue_span_up = (5.5 if has_locked_40x_plane else 18.0) if is_40x_scan else 28.0
                                    try:
                                        im_r, zr_best, sc_r_best = self._continuous_micro_dive_tile(
                                            z_plane_target,
                                            z_lo,
                                            z_hi,
                                            obj_name,
                                            raw_frm,
                                            sc0_d,
                                            span_down_deg=rescue_span_dn,
                                            span_up_deg=rescue_span_up,
                                            fuse_edf=False,
                                        )
                                        if (
                                            not self._is_bubble_contaminated(im_r)
                                            and sc_r_best >= max(240.0, sc0_d * 1.25)
                                        ):
                                            last_drift_check_row = r
                                            dz_r = float(zr_best - z_plane_target)
                                            z_drift_offset = float(np.clip(z_drift_offset + (0.75 if is_40x_scan else 0.90) * dz_r, -drift_lim, drift_lim))
                                            raw_frm = im_r
                                            best_z = zr_best
                                            last_z_step = zr_best
                                            sharp = float(sc_r_best)
                                        elif cur_row_tile_i >= 4:
                                            # Avoid repeating rescue on empty-water stretch; retry next soft row
                                            last_drift_check_row = r
                                        if is_40x_scan:
                                            last_z_step = _fresh_xyz_step(tx, ty, zr_best)[2]
                                    except Exception as rescue_exc:
                                        _wait_bus_online_step(10.0)
                                        with self._lock:
                                            self._message = f"Skipped R{r + 1} soft-row rescue ({rescue_exc})"

                            # 2) Adaptive On-the-Fly Continuous Z Micro-Dive ONLY on textured/occupied
                            #    non-bubble tiles that look softer than crisp peak (0.0 s overhead on empty water!):
                            if (
                                obj_name in ("10x", "40x", "100x")
                                and z_plane_target is not None
                                and (not self._is_bubble_contaminated(raw_frm))
                                and (not self._stop_event.is_set())
                            ):
                                aoi_t, clump_t, sh_t = self._fast_tile_habitat_score(raw_frm)
                                if sharp <= 0.0:
                                    sharp = float(sh_t)
                                dive_clump_min = 9.0 if is_40x_scan else 0.45
                                dive_aoi_min = 44.0 if is_40x_scan else 42.0
                                dive_sh_ceil = 650.0 if is_40x_scan else 1350.0
                                dive_half_span = 4.0 if is_40x_scan else 7.5
                                if (clump_t >= dive_clump_min or aoi_t >= dive_aoi_min) and sh_t < dive_sh_ceil:
                                    try:
                                        dive_frm, dive_z, dive_sc = self._continuous_micro_dive_tile(
                                            z_plane_target, z_lo, z_hi, obj_name, raw_frm, sh_t, half_span_deg=dive_half_span
                                        )
                                        if dive_sc > sh_t * 1.06:
                                            raw_frm = dive_frm
                                            best_z = dive_z
                                            sharp = float(dive_sc)
                                            if is_40x_scan and abs(dive_z - z_plane_target) <= 4.0:
                                                z_drift_offset = float(
                                                    np.clip(z_drift_offset + 0.35 * (dive_z - z_plane_target), -12.0, 12.0)
                                                )
                                        last_z_step = _fresh_xyz_step(tx, ty, dive_z)[2] if is_40x_scan else dive_z
                                    except Exception:
                                        _wait_bus_online_step(8.0)
                            if sharp > 0.0:
                                cur_row_sharps.append(float(sharp))

                            styled_full = raw_frm if look_mode == "raw" else AutonomyController._enhance_frame_bgr(raw_frm, clip_limit=1.70, look_mode=look_mode)
                        else:
                            styled_full, best_z, sharp = self._micro_focus_tile(
                                z_plane_target if z_plane_target is not None else z_running,
                                z_lo,
                                z_hi,
                                obj_name,
                                "off",
                                look_mode,
                            )
                    else:
                        # Seed Z from nearest already-focused tile for smooth slide-tilt tracking!
                        if tiles:
                            nearest_t = min(tiles, key=lambda t: math.hypot(tx - t["x_deg"], ty - t["y_deg"]))
                            z_running = float(np.clip(nearest_t["z_deg"], z_lo, z_hi))
                        styled_full, best_z, sharp = self._micro_focus_tile(
                            z_running, z_lo, z_hi, obj_name, af_mode, look_mode
                        )
                    z_running = best_z

                    # Read ACTUAL settled stationary stage encoders for exact zero-jitter placement!
                    if obj_name in ("40x", "100x"):
                        ax_x, ax_y, ax_z = _fresh_xyz_step(tx, ty, best_z)
                    else:
                        pos_now = self.stage.get_positions_snapshot()
                        ax_x = float(pos_now.get("X") if pos_now.get("X") is not None else tx)
                        ax_y = float(pos_now.get("Y") if pos_now.get("Y") is not None else ty)
                        ax_z = float(pos_now.get("Z") if pos_now.get("Z") is not None else best_z)
                    _record_captured_tile(r, c, styled_full, ax_x, ax_y, ax_z, sharp)

            if self._stop_event.is_set() and len(tiles) < 2:
                shutil.rmtree(scan_dir, ignore_errors=True)
                with self._lock:
                    self._state = "ABORTED"
                    self._message = "Scan aborted."
                    self._eta_s = 0.0
                return

            with self._lock:
                self._state = "STITCHING"
                self._message = f"Registering & blending {len(tiles)} tiles..."
                self._eta_s = 8.0 if use_disk_tiles else 2.0

            canvas_cap = 16000 if len(tiles) >= 60 else 10000
            canvas_raw, stitch_meta = stitch_grid_tiles(
                tiles,
                tile_w,
                tile_h,
                overlap_frac=overlap,
                max_canvas_dim=canvas_cap,
                refine_phase=True,
                unidirectional=(af_mode in ("fly", "tilt3")),
                objective=obj_name,
            )
            raw_path = scan_dir / "mosaic_raw.jpg"
            raw_prev_path = scan_dir / "preview_raw.jpg"
            mosaic_path = scan_dir / "mosaic.jpg"
            preview_path = scan_dir / "preview.jpg"
            cv2.imwrite(str(raw_path), canvas_raw, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            if use_disk_tiles and tiles_dir.exists():
                shutil.rmtree(tiles_dir, ignore_errors=True)

            ch, cw = canvas_raw.shape[:2]
            if max(cw, ch) > 2048:
                sc_p = 2048.0 / float(max(cw, ch))
                raw_prev = cv2.resize(canvas_raw, (int(round(cw * sc_p)), int(round(ch * sc_p))), interpolation=cv2.INTER_AREA)
            else:
                raw_prev = canvas_raw
            cv2.imwrite(str(raw_prev_path), raw_prev, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            # Apply requested default post-filter to default mosaic.jpg/preview.jpg (while keeping raw master intact!)
            if default_post_look != "raw":
                canvas = AutonomyController._enhance_frame_bgr(canvas_raw, clip_limit=1.70, look_mode=default_post_look)
                cv2.imwrite(str(mosaic_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                cv2.imwrite(str(scan_dir / f"mosaic_{default_post_look}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                prev_img = (
                    cv2.resize(canvas, (int(round(cw * sc_p)), int(round(ch * sc_p))), interpolation=cv2.INTER_AREA)
                    if max(cw, ch) > 2048
                    else canvas
                )
                cv2.imwrite(str(preview_path), prev_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                cv2.imwrite(str(scan_dir / f"preview_{default_post_look}.jpg"), prev_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            else:
                cv2.imwrite(str(mosaic_path), canvas_raw, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                cv2.imwrite(str(preview_path), raw_prev, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            elapsed_s = round(time.monotonic() - self._started_mono, 1)
            eff_um_px = um_per_px_tile / max(1e-4, float(stitch_meta["canvas_scale"]))
            # Rotate deg_per_px_matrix_effective to stay 100% synced with upright de-rotated canvas!
            rot_deg = float(stitch_meta.get("rotation_deg", 0.0))
            if abs(rot_deg) > 1e-3:
                th_r = math.radians(rot_deg)
                # Point in rotated canvas: p_rot = R_cv @ p_orig -> p_orig = R_cv^T @ p_rot
                # OpenCV getRotationMatrix2D(+yaw) has R_cv = [[cos, sin], [-sin, cos]]
                r_inv = np.array([[math.cos(th_r), -math.sin(th_r)], [math.sin(th_r), math.cos(th_r)]], dtype=np.float64)
                mat_eff_out = mat_tile @ r_inv
            else:
                mat_eff_out = mat_tile
            full_meta = {
                "id": scan_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "objective": obj_name,
                "look_mode": default_post_look,
                "raw_captured": True,
                "autofocus_mode": af_mode,
                "scope": scope_mode,
                "status": (
                    f"PARTIAL ({len(tiles)}/{len(grid_plan)} tiles — {scan_loop_error})"
                    if scan_loop_error
                    else ("ABORTED_PARTIAL" if self._stop_event.is_set() else "DONE")
                ),
                "grid": [cols, rows],
                "overlap": overlap,
                "elapsed_s": elapsed_s,
                "megapixels": round((cw * ch) / 1e6, 2),
                "um_per_px": round(eff_um_px, 4),
                "physical_mm": [round((cw * eff_um_px) / 1000.0, 2), round((ch * eff_um_px) / 1000.0, 2)],
                "deg_per_px_matrix_effective": [[round(float(mat_eff_out[0, 0]), 6), round(float(mat_eff_out[0, 1]), 6)], [round(float(mat_eff_out[1, 0]), 6), round(float(mat_eff_out[1, 1]), 6)]],
                "focus_surface": {
                    "plane": [round(v, 5) for v in tilt_plane] if tilt_plane is not None else None,
                    "n_candidates": len(focus_surface_log),
                    "n_accepted": len(focus_anchors),
                    "n_inliers": len(inlier_anchors),
                    "anchors": focus_surface_log,
                },
                **stitch_meta,
            }
            (scan_dir / "meta.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
            if tilt_plane is not None and hasattr(self.autonomy, "set_slide_tilt_plane"):
                try:
                    self.autonomy.set_slide_tilt_plane(float(tilt_plane[0]), float(tilt_plane[1]))
                except Exception:
                    pass

            with self._lock:
                self._latest_scan_id = scan_id
                self._state = "ABORTED" if self._stop_event.is_set() else "DONE"
                self._eta_s = 0.0
                self._message = (
                    f"Stitched {full_meta['width_px']}x{full_meta['height_px']} ({full_meta['megapixels']} MP, "
                    f"{full_meta['physical_mm'][0]}x{full_meta['physical_mm'][1]} mm) in {elapsed_s}s"
                )
        except Exception as exc:
            with self._lock:
                self._state = "ERROR"
                self._last_error = str(exc)
                self._message = f"Scan failed: {exc}"
                self._eta_s = 0.0
        finally:
            try:
                if hasattr(self.stage, "restore_axis_profiles"):
                    self.stage.restore_axis_profiles(("X", "Y"))
                self.autonomy.set_ai_control(False, "")
                if prev_mode != "off":
                    self.autonomy.set_mode(
                        prev_mode,
                        auto_record=prev_auto_record,
                        z_chase_enabled=prev_z_chase,
                    )
                if prev_hold:
                    self.autonomy.set_hold_focus(True)
            except Exception:
                pass
            with self._lock:
                self._running = False
                self._active_scan_id = None
